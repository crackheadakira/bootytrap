// DEBUG: what the title's pool-2 GPU heap holds (BOOTYTRAP_POOL2_CENSUS=1). The heap (mem_pool2_allocator, 2,200 MiB
// in a VRAM slab, XMemVirtualAlloc at 0x141e1d4d6) and the ray-tracing sub-heap carved from it share the vtable
// 0x1461883a0, whose slots 0 (alloc low), 2 (free) and 39 (alloc high) are the only allocation paths (they alone take
// g_MemPool2Lock). Those slots go through wrappers that count live bytes per heap and per caller; every 5 s a line.
#include "diag/pool2_census.h"

#include "core/log.h"
#include "core/switches.h"
#include "os/vm.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace bootytrap::pool2_census {
namespace {

constexpr std::size_t kVtableRva = 0x61883a0;
constexpr std::size_t kPool2Rva = 0x71c2808, kRtSubheapRva = 0x8420808;
constexpr std::size_t kAllocLowSlot = 0, kFreeSlot = 2, kAllocHighSlot = 39;
constexpr std::size_t kAllocLowRva = 0x221a620, kFreeRva = 0x53ea000, kAllocHighRva = 0x221a6e0;
// The title's generic allocate (FUN_144fac3c0, 305 call sites) reaches slot 0 through FUN_140104070's jump: its return
// point 0x144fac3d7 is our return address, and its own caller's return address sits 0x50 above that slot (four
// pushes and 0x28 of frame)
constexpr std::size_t kGenericReturnRva = 0x4fac3d7, kGenericFrame = 0x50;

using Alloc = std::uint64_t(WINAPI*)(void* heap, std::uint64_t bytes, std::uint64_t alignment);
using Free = void(WINAPI*)(void* heap, std::uint64_t address);

std::uint8_t* g_image = nullptr;
Alloc g_alloc_low = nullptr, g_alloc_high = nullptr;
Free g_free = nullptr;

struct Live {
    std::uint64_t bytes, caller;
    void* heap;
};
struct HeapCount {
    std::uint64_t live = 0, peak = 0, allocations = 0;
};

std::mutex g_mutex;
std::unordered_map<std::uint64_t, Live> g_live;
std::unordered_map<void*, HeapCount> g_heaps;
std::unordered_map<std::uint64_t, std::uint64_t> g_by_caller;
std::chrono::steady_clock::time_point g_reported{};

const char* heap_name(void* heap) {
    if (heap == g_image + kPool2Rva) {
        return "pool2";
    }

    if (heap == g_image + kRtSubheapRva) {
        return "rt subheap";
    }

    return "other";
}

void report_locked() {
    const auto now = std::chrono::steady_clock::now();

    if (now - g_reported < std::chrono::seconds(5)) {
        return;
    }

    g_reported = now;
    for (const auto& [heap, c] : g_heaps)
        BT_INFO("pool2", "%s %p: %llu MiB live (peak %llu MiB), %llu allocations so far\n", heap_name(heap), heap,
                (unsigned long long)(c.live >> 20), (unsigned long long)(c.peak >> 20),
                (unsigned long long)c.allocations);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> top(g_by_caller.begin(), g_by_caller.end());
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string line;
    for (std::size_t i = 0; i < top.size() && i < 12 && top[i].second >= (1u << 20); ++i) {
        char item[64];
        std::snprintf(item, sizeof item, " +0x%llx %llu MiB", (unsigned long long)top[i].first,
                      (unsigned long long)(top[i].second >> 20));
        line += item;
    }

    BT_INFO("pool2", "live by caller:%s\n", line.c_str());
}

// The caller worth naming: past the generic allocate, its caller, from the stack above this frame
[[gnu::noinline]] std::uint64_t named_caller(std::uint64_t inner) {
    const auto base = reinterpret_cast<std::uint64_t>(g_image);

    if (inner != base + kGenericReturnRva) {
        return inner - base;
    }

    volatile std::uint64_t marker = 0;
    const auto* stack = reinterpret_cast<const std::uint64_t*>(const_cast<std::uint64_t*>(&marker));
    // a copy of `inner` in this runtime's own frames does not count: the slot above must be a return address, the
    // instruction before it a call (E8 rel32, FF 15 disp32, FF /2 through a register, with or without disp8). 27 of
    // the generic allocate's 305 sites reach it by a wrapper's tail jump: then this names the wrapper's caller.
    for (int i = 0; i < 512; ++i) {
        if (stack[i] != inner) {
            continue;
        }

        const auto outer = stack[i + kGenericFrame / 8];

        if (outer < base + 0x1000 || outer > base + 0x6000000) {
            continue;
        }

        const auto* at = reinterpret_cast<const std::uint8_t*>(outer);
        const bool call = at[-5] == 0xE8 || (at[-6] == 0xFF && at[-5] == 0x15) ||
                          (at[-2] == 0xFF && (at[-1] & 0xF8) == 0xD0) ||
                          (at[-3] == 0xFF && (at[-2] & 0xF8) == 0x50) || (at[-3] == 0x41 && at[-2] == 0xFF);
        if (call) {
            return outer - base;
        }
    }

    return inner - base;
}

void note_alloc(void* heap, std::uint64_t address, std::uint64_t bytes, void* return_address) {
    if (!address) {
        return;
    }

    const auto caller = named_caller(reinterpret_cast<std::uint64_t>(return_address));
    std::lock_guard lock(g_mutex);
    g_live[address] = {bytes, caller, heap};
    auto& c = g_heaps[heap];
    c.live += bytes;
    c.peak = std::max(c.peak, c.live);
    ++c.allocations;
    g_by_caller[caller] += bytes;
    report_locked();
}

std::uint64_t WINAPI alloc_low(void* heap, std::uint64_t bytes, std::uint64_t alignment) {
    const auto address = g_alloc_low(heap, bytes, alignment);
    note_alloc(heap, address, bytes, __builtin_return_address(0));
    return address;
}

std::uint64_t WINAPI alloc_high(void* heap, std::uint64_t bytes, std::uint64_t alignment) {
    const auto address = g_alloc_high(heap, bytes, alignment);
    note_alloc(heap, address, bytes, __builtin_return_address(0));
    return address;
}

void WINAPI free_block(void* heap, std::uint64_t address) {
    if (address) {
        std::lock_guard lock(g_mutex);

        if (const auto it = g_live.find(address); it != g_live.end()) {
            auto& c = g_heaps[it->second.heap];
            c.live -= std::min(c.live, it->second.bytes);
            auto& by = g_by_caller[it->second.caller];
            by -= std::min(by, it->second.bytes);
            g_live.erase(it);
        }
    }

    g_free(heap, address);
}

}  // namespace

void install(std::uint8_t* image) {
    if (!sw::get(sw::POOL2_CENSUS)) {
        return;
    }

    auto* slots = reinterpret_cast<std::uint64_t*>(image + kVtableRva);
    const auto base = reinterpret_cast<std::uint64_t>(image);

    if (slots[kAllocLowSlot] != base + kAllocLowRva || slots[kFreeSlot] != base + kFreeRva ||
        slots[kAllocHighSlot] != base + kAllocHighRva) {
        BT_WARN("pool2", "the pool-2 vtable does not hold the expected functions: census off\n");
        return;
    }

    g_image = image;
    g_alloc_low = reinterpret_cast<Alloc>(slots[kAllocLowSlot]);
    g_alloc_high = reinterpret_cast<Alloc>(slots[kAllocHighSlot]);
    g_free = reinterpret_cast<Free>(slots[kFreeSlot]);
    rt::os::vm::Protect old{};
    const auto bytes = (kAllocHighSlot + 1) * sizeof(std::uint64_t);

    if (!rt::os::vm::protect(slots, bytes, rt::os::vm::kReadWrite, &old)) {
        BT_WARN("pool2", "could not write the pool-2 vtable: census off\n");
        return;
    }

    slots[kAllocLowSlot] = reinterpret_cast<std::uint64_t>(&alloc_low);
    slots[kAllocHighSlot] = reinterpret_cast<std::uint64_t>(&alloc_high);
    slots[kFreeSlot] = reinterpret_cast<std::uint64_t>(&free_block);
    rt::os::vm::protect(slots, bytes, old);
    BT_INFO("pool2", "census on: the pool-2 heap's alloc and free go through counting wrappers\n");
}

}  // namespace bootytrap::pool2_census
