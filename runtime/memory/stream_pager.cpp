#include "memory/stream_pager.h"

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/switches.h"
#include "d3d12/vk/device_state.h"
#include "memory/stream_pager_allocator.h"
#include "memory/xmem_gpu.h"
#include "platform/dstorage_memory.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>

namespace rt::memory::stream_pager {
namespace {

using Allocator = StreamPagerAllocator;
using Domain = Allocator::Domain;
constexpr auto page = Allocator::page_bytes;
constexpr auto slot = Allocator::slot_bytes;
constexpr std::size_t lock_rva = 0x71bfad8;
constexpr std::size_t used_rva = 0x98d26d8, budget_rva = 0x9c3e060, starved_rva = 0x98d26d0, peak_rva = 0x75ddb98;
constexpr std::size_t window_a_rva = 0x9e1dac0, window_size_rva = 0x9e1dac8, window_b_rva = 0x9e1dad0;
constexpr std::size_t reserved_rva = 0x71bf970, reserved_size_rva = 0x71bf980, pool_size_rva = 0x71bfac8;

struct Chunk {
    std::uint64_t source, destination, bytes;
};
struct Map {
    std::uint8_t cpu, gpu;
    std::uint16_t kept;
    std::uint32_t flags;
    std::uint64_t base;
};
static_assert(sizeof(Map) == 16 && sizeof(Chunk) == 24);

struct State {
    std::uint8_t* image = nullptr;
    std::optional<Allocator> cpu, gpu;
    std::uint64_t gpu_base = 0;

    Allocator& owner(std::uint64_t address) { return address < gpu_base ? *cpu : *gpu; }
    std::uint64_t used() const { return cpu->committed_bytes() + gpu->committed_bytes(); }
};

State& state() {
    static State* pager = new State;
    return *pager;
}

template<class T>
T& global(std::size_t rva) {
    return *reinterpret_cast<T*>(state().image + rva);
}

struct TitleLock {
    using Function = void (WINAPI*)(void*);
    TitleLock() { call(0x4b40); }
    ~TitleLock() { call(0x4d9dab0); }
    static void call(std::size_t rva) {
        auto* image = state().image;
        reinterpret_cast<Function>(image + rva)(image + lock_rva);
    }
};

auto* context() {
    auto* device = rt::d3d12::g_arena_state;
    return device ? device->context.get() : nullptr;
}

void collect(State& pager, std::uint64_t completed) {
    pager.cpu->collect(completed, rt::dstorage::memory_in_use);
    pager.gpu->collect(completed, rt::dstorage::memory_in_use);
}

void note_used(std::uint64_t before, std::uint64_t after) {
    auto& used = global<std::uint64_t>(used_rva);
    used = used - std::min(before, used) + after;
    auto& peak = global<std::uint64_t>(peak_rva);
    peak = std::max(peak, used);
}

std::uint64_t WINAPI init(std::uint64_t requested, std::uint64_t pool_size) {
    if (global<std::uint64_t>(window_a_rva)) return 0;
    auto* device = rt::d3d12::g_arena_state;
    const auto pre = global<std::uint64_t>(reserved_rva);
    const auto pre_size = global<std::uint64_t>(reserved_size_rva);
    const auto size = pre && pre_size ? pre_size : requested;
    const auto cpu_bytes = (size / 2) & ~(std::uint64_t(page) - 1);
    const auto window_bytes = device && device->window.size ? device->window.size
                            : std::uint64_t(bootytrap::sw::get(bootytrap::sw::WINDOW_GB)) << 30;
    void* arena = nullptr;
    if (cpu_bytes && size > cpu_bytes && size % page == 0) {
        MEMORY_BASIC_INFORMATION region{};
        auto* reserved = reinterpret_cast<void*>(pre);
        if (pre >= (1ull << 32) && pre % page == 0 && pre < window_bytes && size <= window_bytes - pre &&
            VirtualQuery(reserved, &region, sizeof(region)) && region.BaseAddress == reserved &&
            region.AllocationBase == reserved && region.State == MEM_RESERVE && region.RegionSize >= size)
            arena = reserved;
        else
            arena = rt::xmem::reserve_stream_arena(size, window_bytes);
    }
    if (!arena) {
        BT_ERROR("stream pager", "could not reserve %llu MiB of shared stream address space in the GPU window\n",
                 static_cast<unsigned long long>(size >> 20));
        return 0;
    }
    const auto base = reinterpret_cast<std::uint64_t>(arena);
    auto& pager = state();
    pager.gpu_base = base + cpu_bytes;
    pager.cpu.emplace(base, cpu_bytes);
    pager.gpu.emplace(pager.gpu_base, size - cpu_bytes);
    rt::dstorage::track_memory_range(base, size);
    global<std::uint64_t>(pool_size_rva) = pool_size;
    global<std::uint64_t>(window_size_rva) = size;
    global<std::uint64_t>(window_a_rva) = base;
    global<std::uint64_t>(window_b_rva) = base;
    BT_INFO("stream pager", "shared CPU/GPU stream arena 0x%llx + %llu MiB\n",
            static_cast<unsigned long long>(base), static_cast<unsigned long long>(size >> 20));
    return 1;
}

std::uint64_t WINAPI allocate_map(void*, Map* map) {
    auto* ctx = context();
    const auto completed = ctx ? ctx->completed_retire_ticket() : 0;
    const TitleLock lock;
    auto& pager = state();
    if (!pager.cpu || !map) return 0;
    const auto before_collect = pager.used();
    collect(pager, completed);
    const auto before = pager.used();
    note_used(before_collect, before);

    auto* chunks = reinterpret_cast<Chunk*>(map + 1);
    const unsigned count = unsigned(map->cpu) + map->gpu;
    std::array<Allocator::Allocation, 510> pending{};
    unsigned done = 0;
    const auto used = global<std::uint64_t>(used_rva);
    const auto budget = global<std::uint64_t>(budget_rva);
    bool starved = false;
    for (; done < count; ++done) {
        const auto domain = done < map->cpu ? Domain::cpu : Domain::gpu;
        auto& allocator = domain == Domain::cpu ? *pager.cpu : *pager.gpu;
        auto allocation = allocator.allocate(chunks[done].bytes, domain);
        if (!allocation) break;
        pending[done] = *allocation;
        const auto increase = pager.used() - before;
        if (increase && (used >= budget || increase > budget - used)) {
            starved = true;
            ++done;
            break;
        }
    }

    bool backed = done == count && !starved;
    for (unsigned i = 0; backed && i < done; ++i) {
        const auto& a = pending[i];
        const auto start = a.address & ~(std::uint64_t(page) - 1);
        const auto end = (a.address + std::max<std::size_t>(a.bytes, slot) + page - 1) & ~(std::uint64_t(page) - 1);
        const auto placement = i < map->cpu ? rt::xmem::SlabPlacement::gtt : rt::xmem::SlabPlacement::vram;
        backed = rt::xmem::back_stream_arena(start, end - start, placement);
    }
    if (!backed) {
        for (unsigned i = 0; i < done; ++i) pager.owner(pending[i].address).release(pending[i], 0);
        collect(pager, completed);
        note_used(before, pager.used());
        if (starved) global<std::uint8_t>(starved_rva) = 1;
        return 0;
    }

    for (unsigned i = 0; i < done; ++i) {
        const auto alignment = pending[i].bytes >= Allocator::big_threshold ? page : slot;
        const auto bytes = (std::max<std::size_t>(pending[i].bytes, 1) + alignment - 1) & ~(alignment - 1);
        std::memset(reinterpret_cast<void*>(pending[i].address), 0, bytes);
        chunks[i].destination = pending[i].address;
    }
    BT_INFO_FIRST(3, "stream pager", "allocated resource map with %u CPU and %u GPU chunks (%llu KiB live)\n",
                  unsigned(map->cpu), unsigned(map->gpu), static_cast<unsigned long long>(pager.used() >> 10));
    if (count) map->base = chunks[0].destination;
    note_used(before, pager.used());
    return 1;
}

void WINAPI free_map(void*, Map* map) {
    auto* ctx = context();
    const auto ticket = ctx ? ctx->submitted_retire_ticket() + 1 : 0;
    const TitleLock lock;
    auto& pager = state();
    if (!pager.cpu || !map) return;
    auto* chunks = reinterpret_cast<Chunk*>(map + 1);
    const unsigned count = unsigned(map->cpu) + map->gpu;
    for (unsigned i = 0; i < count; ++i) {
        const auto& chunk = chunks[i];
        auto& allocator = pager.owner(chunk.destination);
        const bool released = map->kept && i + 1 == map->cpu
                                  ? allocator.trim_range(chunk.destination, map->kept, ticket)
                                  : allocator.release_range(chunk.destination, chunk.bytes, ticket);
        if (!released)
            BT_WARN_FIRST(30, "stream pager", "unmatched release at 0x%llx + 0x%llx (%u retained slots)\n",
                          static_cast<unsigned long long>(chunk.destination),
                          static_cast<unsigned long long>(chunk.bytes), unsigned(map->kept));
    }
}

std::uint64_t WINAPI span_encode(std::uint64_t, std::uint64_t) { return 0; }

// The stream heap and a few render-resource paths allocate whole pages outside resource maps.
std::uint64_t WINAPI allocate_pages(std::uint64_t bytes) {
    if (!bytes || bytes > UINT64_MAX - (page - 1)) return 0;
    struct SingleMap { Map map; Chunk chunk; };
    static_assert(offsetof(SingleMap, chunk) == sizeof(Map));
    SingleMap one{{0, 1, 0, 0, 0}, {0, 0, (bytes + page - 1) & ~(std::uint64_t(page) - 1)}};
    return allocate_map(nullptr, &one.map) ? one.chunk.destination : 0;
}

bool in_arena(std::uint64_t va, std::uint64_t bytes) {
    const auto first = global<std::uint64_t>(window_a_rva);
    const auto size = global<std::uint64_t>(window_size_rva);
    return first && va >= first && va - first < size && bytes <= size - (va - first);
}

const void* original_free_pages = nullptr;
const void* original_page_command = nullptr;

void WINAPI free_pages(std::uint64_t va, std::uint64_t bytes) {
    if (!in_arena(va, 0)) {
        reinterpret_cast<void (WINAPI*)(std::uint64_t, std::uint64_t)>(
            const_cast<void*>(original_free_pages))(va, bytes);
        return;
    }
    auto* ctx = context();
    const auto ticket = ctx ? ctx->submitted_retire_ticket() + 1 : 0;
    const TitleLock lock;
    if (!state().owner(va).release_range(va, bytes, ticket))
        BT_WARN_FIRST(30, "stream pager", "unmatched whole-page release at 0x%llx + 0x%llx\n",
                      static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
}

void WINAPI page_command(std::uint32_t kind, std::uint64_t va, std::uint64_t bytes) {
    if (in_arena(va, bytes)) return;
    reinterpret_cast<void (WINAPI*)(std::uint32_t, std::uint64_t, std::uint64_t)>(
        const_cast<void*>(original_page_command))(kind, va, bytes);
}

struct Hook {
    std::size_t rva;
    std::array<std::uint8_t, 8> entry;
    std::size_t len;
    const void* replacement;
    const void** original = nullptr;
};

}  // namespace

bool install(std::uint8_t* image, std::size_t image_bytes) {
    if (!bootytrap::sw::get(bootytrap::sw::STREAM_PAGER)) return true;
    const std::array hooks{
        Hook{0x1e6c110, {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54}, 8, reinterpret_cast<void*>(&init)},
        Hook{0x14c640, {0x41, 0x56, 0x56, 0x57, 0x53}, 5, reinterpret_cast<void*>(&allocate_map)},
        Hook{0x4f8ed40, {0x41, 0x57, 0x41, 0x56, 0x41, 0x55}, 6, reinterpret_cast<void*>(&free_map)},
        Hook{0x4ffd920, {0x41, 0x56, 0x56, 0x57, 0x53}, 5, reinterpret_cast<void*>(&span_encode)},
        Hook{0x221b9e0, {0x56, 0x57, 0x48, 0x83, 0xec, 0x28}, 6, reinterpret_cast<void*>(&allocate_pages)},
        Hook{0x4f8f330, {0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20}, 7, reinterpret_cast<void*>(&free_pages),
             &original_free_pages},
        Hook{0x28cb9b0, {0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30}, 7, reinterpret_cast<void*>(&page_command),
             &original_page_command},
    };
    if (image_bytes < window_b_rva + sizeof(std::uint64_t)) return false;
    for (const auto& hook : hooks)
        if (std::memcmp(image + hook.rva, hook.entry.data(), hook.len) != 0) {
            BT_ERROR("stream pager", "unsupported title entry at RVA 0x%zx\n", hook.rva);
            return false;
        }
    std::array<DWORD, hooks.size()> protection{};
    std::array<std::uint8_t*, hooks.size()> thunks{};
    std::array<std::uint8_t*, hooks.size()> originals{};
    const auto restore = [&](std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            DWORD ignored = 0;
            VirtualProtect(image + hooks[i].rva, hooks[i].len, protection[i], &ignored);
        }
    };
    for (std::size_t i = 0; i < hooks.size(); ++i) {
        const auto& hook = hooks[i];
        auto* entry = image + hook.rva;
        thunks[i] = bootytrap::hooks::make_jump_thunk(entry, hook.replacement);
        bool original_ready = true;
        if (hook.original) {
            // The verified entry bytes are pushes and a stack adjustment. They can run
            // from a trampoline without relocating any instructions.
            auto* original = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, 4096, MEM_RESERVE | MEM_COMMIT,
                                                                     PAGE_EXECUTE_READWRITE));
            originals[i] = original;
            original_ready = original != nullptr;
            if (original) {
                std::memcpy(original, hook.entry.data(), hook.len);
                const std::uint8_t jump[] = {0xff, 0x25, 0, 0, 0, 0};
                std::memcpy(original + hook.len, jump, sizeof(jump));
                const void* resume = entry + hook.len;
                std::memcpy(original + hook.len + sizeof(jump), &resume, sizeof(resume));
                DWORD old = 0;
                original_ready = VirtualProtect(original, 4096, PAGE_EXECUTE_READ, &old) != FALSE;
                FlushInstructionCache(GetCurrentProcess(), original, hook.len + sizeof(jump) + sizeof(resume));
            }
        }
        if (!thunks[i] || !original_ready ||
            !VirtualProtect(entry, hook.len, PAGE_EXECUTE_READWRITE, &protection[i])) {
            restore(i);
            for (auto* thunk : thunks) if (thunk) VirtualFree(thunk, 0, MEM_RELEASE);
            for (auto* original : originals) if (original) VirtualFree(original, 0, MEM_RELEASE);
            return false;
        }
    }
    state().image = image;
    for (std::size_t i = 0; i < hooks.size(); ++i) {
        if (hooks[i].original) *hooks[i].original = originals[i];
        auto* at = image + hooks[i].rva;
        const auto delta = std::int32_t(reinterpret_cast<std::intptr_t>(thunks[i]) - reinterpret_cast<std::intptr_t>(at + 5));
        at[0] = 0xe9;
        std::memcpy(at + 1, &delta, sizeof(delta));
        std::memset(at + 5, 0x90, hooks[i].len - 5);
        FlushInstructionCache(GetCurrentProcess(), at, hooks[i].len);
    }
    restore(hooks.size());
    return true;
}

}  // namespace rt::memory::stream_pager
