#include "os/vm.h"
#include "memory/stream_pager.h"

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/switches.h"
#include "d3d12/vk/device_state.h"
#include "memory/pool_roles.h"
#include "memory/stream_pager_allocator.h"
#include "memory/xmem_gpu.h"
#include "platform/dstorage_memory.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <deque>
#include <optional>
#include <vector>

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

    std::uint64_t maps = 0, map_frees = 0, pages = 0, page_frees = 0, refused = 0, unmatched = 0;
    std::chrono::steady_clock::time_point reported{};

    // Per 64 KiB page of the arena: backed (and in VRAM), mapped by a kind-2 page command, the live resource-map
    // chunks on it. A backed page neither mapped nor used is cache: it stays backed for the next use until trimmed.
    std::uint64_t base = 0;
    std::vector<std::uint8_t> flags;
    std::vector<std::uint16_t> users;
    std::deque<std::pair<std::uint32_t, std::uint64_t>> cache;  // page, ticket when it became cache
    std::uint64_t cached = 0, backings = 0, hits = 0, trimmed = 0;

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

constexpr std::uint8_t kBacked = 1, kVram = 2, kMapped = 4, kCached = 8;

bool in_use(const State& pager, std::size_t i) { return (pager.flags[i] & kMapped) || pager.users[i]; }

// A page a kind-5 command unmaps while backed becomes cache, to be trimmed once the GPU is past `ticket`. Only pages
// the title maps and unmaps itself: a freed resource map's pages keep their backing (the title still reads objects
// in freed CPU segments: 0x144ec90ea faulted on one trimmed after its map's free).
void to_cache(State& pager, std::size_t i, std::uint64_t ticket) {
    auto& f = pager.flags[i];
    if (!(f & kBacked) || (f & kCached) || in_use(pager, i)) return;
    f |= kCached;
    ++pager.cached;
    pager.cache.emplace_back(std::uint32_t(i), ticket);
}

// Backs the pages of [first, last) not backed yet, in runs; a cached page taken again is no longer cache
bool back(State& pager, std::size_t first, std::size_t last, rt::xmem::SlabPlacement wanted) {
    static const std::uint64_t vram_cap = bootytrap::sw::get(bootytrap::sw::STREAM_PAGER_VRAM_MB) << 20;
    for (std::size_t i = first; i < last;) {
        if (pager.flags[i] & kBacked) {
            if (pager.flags[i] & kCached) {
                pager.flags[i] &= ~kCached;
                --pager.cached;
                ++pager.hits;
            }
            ++i;
            continue;
        }
        std::size_t end = i;
        while (end < last && !(pager.flags[end] & kBacked)) ++end;
        std::uint64_t vram = 0, gtt = 0;
        rt::xmem::stream_arena_backed(vram, gtt);
        const auto placement = wanted == rt::xmem::SlabPlacement::vram && vram_cap && vram >= vram_cap
                                   ? rt::xmem::SlabPlacement::gtt
                                   : wanted;
        if (!rt::xmem::back_stream_arena(pager.base + i * page, (end - i) * page, placement)) return false;
        ++pager.backings;
        for (; i < end; ++i)
            pager.flags[i] = kBacked | (placement == rt::xmem::SlabPlacement::vram ? kVram : 0);
    }
    return true;
}

// Gives the oldest cache back to the slabs, past STREAM_PAGER_CACHE_MB, down to half of it: pages the GPU is done with
// and no DirectStorage read writes, adjacent ones of one placement together
void trim(State& pager, std::uint64_t completed) {
    static const std::uint64_t limit = bootytrap::sw::get(bootytrap::sw::STREAM_PAGER_CACHE_MB) << 20;
    if (pager.cached * page <= limit) return;
    std::vector<std::uint32_t> batch;
    while (!pager.cache.empty() && (pager.cached - batch.size()) * page > limit / 2) {
        const auto [i, ticket] = pager.cache.front();
        if (ticket > completed) break;
        pager.cache.pop_front();
        if (!(pager.flags[i] & kCached) || in_use(pager, i)) continue;  // taken again, or already given back
        if (rt::dstorage::memory_in_use(pager.base + std::uint64_t(i) * page, page)) {
            pager.cache.emplace_back(i, ticket);
            break;
        }
        batch.push_back(i);
        pager.flags[i] &= ~kCached;  // out of the cache while batched
    }
    std::sort(batch.begin(), batch.end());
    for (std::size_t k = 0; k < batch.size();) {
        const auto first = batch[k];
        const bool vram = pager.flags[first] & kVram;
        std::size_t n = 1;
        while (k + n < batch.size() && batch[k + n] == first + n && bool(pager.flags[first + n] & kVram) == vram) ++n;
        const auto placement = vram ? rt::xmem::SlabPlacement::vram : rt::xmem::SlabPlacement::gtt;
        const bool done = rt::xmem::unback_stream_arena(pager.base + std::uint64_t(first) * page, n * page, placement);
        if (done) {
            for (std::size_t j = 0; j < n; ++j) pager.flags[first + j] = 0;
            pager.cached -= n;
            pager.trimmed += n;
        } else {
            for (std::size_t j = 0; j < n; ++j) {
                pager.flags[first + j] |= kCached;
                pager.cache.emplace_back(std::uint32_t(first + j), 0);
            }
        }
        k += n;
    }
}

// The stream pool's use as the stock pager counts it: a resource map's segments only (Stream_AllocResourcePages adds,
// Stream_FreeResourcePages takes back), whole-page ones at 64 KiB granularity, small ones here at their slot. Pages
// from the block allocator (allocate_pages) are counted by their callers (the mip streamer, FUN_14221c130).
std::uint64_t cost(std::uint64_t bytes) {
    return bytes >= Allocator::big_threshold ? (bytes + page - 1) & ~std::uint64_t(page - 1)
                                             : (std::max<std::uint64_t>(bytes, 1) + slot - 1) & ~std::uint64_t(slot - 1);
}

void add_used(std::uint64_t bytes) {
    auto& used = global<std::uint64_t>(used_rva);
    used += bytes;
    auto& peak = global<std::uint64_t>(peak_rva);
    peak = std::max(peak, used);
}

void take_used(std::uint64_t bytes) {
    auto& used = global<std::uint64_t>(used_rva);
    used -= std::min(bytes, used);
}

// Every 2 s, under the title's pager lock: what the arena holds, has backed and keeps as cache
void report(State& pager) {
    const auto now = std::chrono::steady_clock::now();
    if (now - pager.reported < std::chrono::seconds(2)) return;
    pager.reported = now;
    std::uint64_t vram = 0, gtt = 0;
    rt::xmem::stream_arena_backed(vram, gtt);
    BT_INFO("stream pager", "backed %llu MiB VRAM, %llu MiB GTT; live CPU %llu MiB, GPU %llu MiB; retired %zu (%llu MiB); "
            "pool used %llu of %llu MiB; maps %llu/%llu freed, pages %llu/%llu freed, %llu refused, %llu unmatched\n",
            (unsigned long long)(vram >> 20), (unsigned long long)(gtt >> 20),
            (unsigned long long)(pager.cpu->committed_bytes() >> 20), (unsigned long long)(pager.gpu->committed_bytes() >> 20),
            pager.cpu->retired_count() + pager.gpu->retired_count(),
            (unsigned long long)((pager.cpu->retired_bytes() + pager.gpu->retired_bytes()) >> 20),
            (unsigned long long)(global<std::uint64_t>(used_rva) >> 20), (unsigned long long)(global<std::uint64_t>(budget_rva) >> 20),
            (unsigned long long)pager.maps, (unsigned long long)pager.map_frees, (unsigned long long)pager.pages,
            (unsigned long long)pager.page_frees, (unsigned long long)pager.refused, (unsigned long long)pager.unmatched);
    BT_INFO("stream pager", "cache %llu MiB (%zu entries); %llu backings, %llu cache hits, %llu MiB trimmed\n",
            (unsigned long long)(pager.cached * page >> 20), pager.cache.size(), (unsigned long long)pager.backings,
            (unsigned long long)pager.hits, (unsigned long long)(pager.trimmed * page >> 20));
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
        auto* reserved = reinterpret_cast<void*>(pre);
        const auto region = pre >= (1ull << 32) && pre % page == 0 && pre < window_bytes && size <= window_bytes - pre
                                ? rt::os::vm::query(reserved)
                                : std::nullopt;
        if (region && region->base == pre && region->allocation_base == pre &&
            region->state == rt::os::vm::State::reserved && region->size >= size)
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
    pager.base = base;
    pager.flags.assign(size / page, 0);
    pager.users.assign(size / page, 0);
    pager.cpu.emplace(base, cpu_bytes);
    pager.gpu.emplace(pager.gpu_base, size - cpu_bytes);
    rt::dstorage::track_memory_range(base, size);
    rt::xmem::set_stream_arena(base, size);
    global<std::uint64_t>(pool_size_rva) = pool_size;
    global<std::uint64_t>(window_size_rva) = size;
    global<std::uint64_t>(window_a_rva) = base;
    global<std::uint64_t>(window_b_rva) = base;
    BT_INFO("stream pager", "shared CPU/GPU stream arena 0x%llx + %llu MiB\n",
            static_cast<unsigned long long>(base), static_cast<unsigned long long>(size >> 20));
    return 1;
}

std::uint64_t allocate(Map* map, bool gpu_only) {
    auto* ctx = context();
    const auto completed = ctx ? ctx->completed_retire_ticket() : 0;
    const TitleLock lock;
    auto& pager = state();
    if (!pager.cpu || !map) return 0;
    collect(pager, completed);

    auto* chunks = reinterpret_cast<Chunk*>(map + 1);
    const unsigned count = unsigned(map->cpu) + map->gpu;
    std::uint64_t total = 0;
    for (unsigned i = 0; i < count; ++i) total += cost(chunks[i].bytes);
    // as the stock allocation: refused whole, with the starved flag, when the pool would pass its budget
    const auto used = global<std::uint64_t>(used_rva);
    const auto budget = global<std::uint64_t>(budget_rva);
    if (!gpu_only && total && (used >= budget || total > budget - used)) {
        global<std::uint8_t>(starved_rva) = 1;
        ++pager.refused;
        return 0;
    }
    std::array<Allocator::Allocation, 510> pending{};
    unsigned done = 0;
    for (; done < count; ++done) {
        const auto domain = done < map->cpu ? Domain::cpu : Domain::gpu;
        auto& allocator = domain == Domain::cpu ? *pager.cpu : *pager.gpu;
        auto allocation = allocator.allocate(chunks[done].bytes, domain);
        if (!allocation) break;
        pending[done] = *allocation;
    }

    // Block-allocator ranges are address space only, as the stock pager's: their pages are backed when a kind-2 page
    // command maps them (page_command). A resource map's chunks get no page commands, so they are backed now.
    bool backed = done == count;
    for (unsigned i = 0; backed && !gpu_only && i < done; ++i) {
        const auto& a = pending[i];
        const auto first = (a.address - pager.base) / page;
        const auto last = (a.address - pager.base + std::max<std::size_t>(a.bytes, slot) + page - 1) / page;
        // A resource map's segments are all CPU-mapped (kind 1 CPU only, kind 0 CPU and GPU), so GTT as with
        // POOL_SLABS=roles: Bink reads its reference frames back from its physical segments, 1-2 fps from VRAM
        const bool vram = i >= map->cpu && bootytrap::pool_roles::both_in_vram();
        backed = back(pager, first, last, vram ? rt::xmem::SlabPlacement::vram : rt::xmem::SlabPlacement::gtt);
        for (auto p = first; backed && p < last; ++p) ++pager.users[p];
    }
    if (!backed) {
        for (unsigned i = 0; i < done; ++i) pager.owner(pending[i].address).release(pending[i], 0);
        collect(pager, completed);
        return 0;
    }

    for (unsigned i = 0; i < done; ++i) {
        const auto alignment = pending[i].bytes >= Allocator::big_threshold ? page : slot;
        const auto bytes = (std::max<std::size_t>(pending[i].bytes, 1) + alignment - 1) & ~(alignment - 1);
        if (!gpu_only) std::memset(reinterpret_cast<void*>(pending[i].address), 0, bytes);
        chunks[i].destination = pending[i].address;
    }
    BT_INFO_FIRST(3, "stream pager", "allocated resource map with %u CPU and %u GPU chunks (%llu KiB live)\n",
                  unsigned(map->cpu), unsigned(map->gpu), static_cast<unsigned long long>(pager.used() >> 10));
    if (count) map->base = chunks[0].destination;
    if (!gpu_only) add_used(total);
    ++(gpu_only ? pager.pages : pager.maps);
    trim(pager, completed);
    report(pager);
    return 1;
}

std::uint64_t WINAPI allocate_map(void*, Map* map) { return allocate(map, false); }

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
        const bool trim = map->kept && i + 1 == map->cpu;
        // a trimmed chunk keeps its first `kept` 4 KiB pages: only the rest is given back
        const auto kept_cost = trim ? cost(std::uint64_t(map->kept) * 0x1000) : 0;
        take_used(cost(chunk.bytes) - std::min(kept_cost, cost(chunk.bytes)));
        const bool released = trim ? allocator.trim_range(chunk.destination, map->kept, ticket)
                                   : allocator.release_range(chunk.destination, chunk.bytes, ticket);
        if (released && !trim) {
            const auto first = (chunk.destination - pager.base) / page;
            const auto last = (chunk.destination - pager.base + std::max<std::uint64_t>(chunk.bytes, slot) + page - 1) / page;
            for (auto p = first; p < last; ++p)
                if (pager.users[p]) --pager.users[p];
        }
        if (!released) ++pager.unmatched;
        if (!released)
            BT_WARN_FIRST(30, "stream pager", "unmatched release at 0x%llx + 0x%llx (%u retained slots)\n",
                          static_cast<unsigned long long>(chunk.destination),
                          static_cast<unsigned long long>(chunk.bytes), unsigned(map->kept));
    }
    ++pager.map_frees;
    report(pager);
}

std::uint64_t WINAPI span_encode(std::uint64_t, std::uint64_t) { return 0; }

// The stream heap allocates whole pages outside resource maps, GPU-only (it queues them as kind 2).
std::uint64_t WINAPI allocate_pages(std::uint64_t bytes) {
    if (!bytes || bytes > UINT64_MAX - (page - 1)) return 0;
    struct SingleMap { Map map; Chunk chunk; };
    static_assert(offsetof(SingleMap, chunk) == sizeof(Map));
    SingleMap one{{0, 1, 0, 0, 0}, {0, 0, (bytes + page - 1) & ~(std::uint64_t(page) - 1)}};
    return allocate(&one.map, true) ? one.chunk.destination : 0;
}

// Range alloc (0x43c4830): the block allocator's pages at their window-B address, for the stream heap and the mip
// streamer. Windows A and B are one here, so the address is the allocation's.
std::uint64_t WINAPI range_alloc(std::uint64_t bytes) { return allocate_pages(bytes); }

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
    auto& pager = state();
    ++pager.page_frees;
    if (!pager.owner(va).release_range(va, bytes, ticket)) {
        ++pager.unmatched;
        BT_WARN_FIRST(30, "stream pager", "unmatched whole-page release at 0x%llx + 0x%llx\n",
                      static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
    }
}

// The title's page commands for the block allocator's ranges (TexStream_QueuePages): kind 2 maps them for the GPU
// (the stream heap's blocks, the mip levels a texture streams in), kind 5 unmaps them. The stock pager gives them
// physical pages; here a mapped range is backed (or found backed in the cache) and an unmapped one becomes cache.
void WINAPI page_command(std::uint32_t kind, std::uint64_t va, std::uint64_t bytes) {
    if (in_arena(va, bytes)) {
        if (kind != 2 && kind != 5) {
            BT_WARN_FIRST(8, "stream pager", "page command kind %u at 0x%llx + 0x%llx not handled\n", kind,
                          static_cast<unsigned long long>(va), static_cast<unsigned long long>(bytes));
            return;
        }
        auto* ctx = context();
        const auto completed = ctx ? ctx->completed_retire_ticket() : 0;
        const auto ticket = ctx ? ctx->submitted_retire_ticket() + 1 : 0;
        const TitleLock lock;
        auto& pager = state();
        if (!pager.cpu || !bytes) return;
        const auto first = (va - pager.base) / page;
        const auto last = (va - pager.base + bytes + page - 1) / page;
        if (kind == 2) {
            if (!back(pager, first, last, rt::xmem::SlabPlacement::vram))
                BT_ERROR("stream pager", "could not back 0x%llx + 0x%llx\n", static_cast<unsigned long long>(va),
                         static_cast<unsigned long long>(bytes));
            for (auto p = first; p < last; ++p) pager.flags[p] |= kMapped;
        } else {
            for (auto p = first; p < last; ++p) {
                pager.flags[p] &= ~kMapped;
                to_cache(pager, p, ticket);
            }
            trim(pager, completed);
        }
        report(pager);
        return;
    }
    reinterpret_cast<void (WINAPI*)(std::uint32_t, std::uint64_t, std::uint64_t)>(
        const_cast<void*>(original_page_command))(kind, va, bytes);
}

// The mip streamer's "does a read still land in this range" question: the stock answer reads per-page in-flight
// counts through the page table the stock init makes (null here). Those counts are raised only by page lists, and the
// page-list probe answers 0 without the stock pool handle, so the stock answer would be false too.
bool WINAPI range_busy(std::uint64_t, std::uint64_t) { return false; }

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
        Hook{0x4fd2870, {0x41, 0x56, 0x56, 0x57, 0x53}, 5, reinterpret_cast<void*>(&range_busy)},
        Hook{0x43c4830, {0x48, 0x83, 0xec, 0x28, 0xe8}, 5, reinterpret_cast<void*>(&range_alloc)},
    };
    if (image_bytes < window_b_rva + sizeof(std::uint64_t)) return false;
    for (const auto& hook : hooks)
        if (std::memcmp(image + hook.rva, hook.entry.data(), hook.len) != 0) {
            BT_ERROR("stream pager", "unsupported title entry at RVA 0x%zx\n", hook.rva);
            return false;
        }
    std::array<rt::os::vm::Protect, hooks.size()> protection{};
    std::array<std::uint8_t*, hooks.size()> thunks{};
    std::array<std::uint8_t*, hooks.size()> originals{};
    const auto restore = [&](std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            rt::os::vm::protect(image + hooks[i].rva, hooks[i].len, protection[i]);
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
            auto* original =
                static_cast<std::uint8_t*>(rt::os::vm::allocate(nullptr, 4096, rt::os::vm::kReadWriteExecute));
            originals[i] = original;
            original_ready = original != nullptr;
            if (original) {
                std::memcpy(original, hook.entry.data(), hook.len);
                const std::uint8_t jump[] = {0xff, 0x25, 0, 0, 0, 0};
                std::memcpy(original + hook.len, jump, sizeof(jump));
                const void* resume = entry + hook.len;
                std::memcpy(original + hook.len + sizeof(jump), &resume, sizeof(resume));
                original_ready = rt::os::vm::protect(original, 4096, rt::os::vm::kReadExecute);
                rt::os::vm::flush_code(original, hook.len + sizeof(jump) + sizeof(resume));
            }
        }
        if (!thunks[i] || !original_ready ||
            !rt::os::vm::protect(entry, hook.len, rt::os::vm::kReadWriteExecute, &protection[i])) {
            restore(i);
            for (auto* thunk : thunks) if (thunk) rt::os::vm::release(thunk);
            for (auto* original : originals) if (original) rt::os::vm::release(original);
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
        rt::os::vm::flush_code(at, hooks[i].len);
    }
    restore(hooks.size());
    return true;
}

}  // namespace rt::memory::stream_pager
