#pragma once

// One rule for "can the CPU read the title's memory here". It replaces five checks that disagreed (all regions, any
// region, the page start, commit only), so a page could be mirrored by one path and refused by another. Inside XMem's
// reservations its records answer: VirtualQuery there walks the whole reservation in Wine (run prof3, 13% of the menu's
// CPU time). Elsewhere VirtualQuery, region by region.

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iterator>
#include <map>

namespace rt::memory {

// XMem's answer for [va, va + size): 1 all mapped, 0 not all, -1 outside its reservations (rt::xmem::range_mapped)
using MappedQuery = int (*)(std::uint64_t va, std::uint64_t size);

inline std::atomic<MappedQuery> g_mapped_query{nullptr};
inline void set_mapped_query(MappedQuery query) { g_mapped_query.store(query, std::memory_order_release); }
inline int query_mapped(std::uint64_t va, std::uint64_t size) {
    const MappedQuery query = g_mapped_query.load(std::memory_order_acquire);
    return query ? query(va, size) : -1;
}

// Bumped by every call of the title that may change commit state (its VirtualAlloc and VirtualFree; it imports no
// VirtualProtect): readability cached at one value holds until the next
inline std::atomic<std::uint64_t> g_commit_epoch{0};
inline void commit_changed() { g_commit_epoch.fetch_add(1, std::memory_order_acq_rel); }

// Who made a range of the title's memory
enum class Owner : std::uint8_t {
    none,           // nothing recorded: not given to the title by any path below
    title_virtual,  // the title's VirtualAlloc (any of its modules)
    xmem_virtual,   // XMemVirtualAlloc
    slab,           // XMem GPU memory on a slab
    xmem_heap,      // XMemAlloc / XMemAllocDefault blocks (recorded while a diagnostic asks)
    physical,       // XMem physical pages (xmem's own records, query_mapped)
    image,          // the game executable's image
    layer,          // memory this layer gives the title as GPU memory (console list upload memory)
    layer_mapped,   // a buffer's Vulkan memory this layer maps for the title's Map()
    device,         // a Vulkan device address the layer gave the title (an acceleration structure), not host memory
};
constexpr int kOwners = 10;
inline const char* owner_name(Owner o) {
    static const char* const names[kOwners] = {"unrecorded", "VirtualAlloc", "XMemVirtualAlloc", "XMem slab",
                                               "XMemAlloc", "physical pages", "game image", "layer",
                                               "layer Map()", "acceleration structure"};
    return names[int(o)];
}

// Whether the console's GPU page tables would hold an owner's memory (GDK graphics-memory-overview.md: only
// XMEM_GRAPHICS commits and graphics XMemAlloc types are mapped for the GPU; VirtualAlloc is stock Win32). The XMem
// owners are decided per allocation by their attributes
constexpr bool owner_gpu_default(Owner o) {
    return o == Owner::slab || o == Owner::layer || o == Owner::layer_mapped || o == Owner::device;
}

// XALLOC_ATTRIBUTES.MemoryType (xmem.h: bits 29-32): 0 is HEAP_CACHEABLE, CPU memory; the rest graphics or physical
constexpr bool xalloc_gpu(std::uint64_t attributes) { return ((attributes >> 29) & 0xF) != 0; }
// XMemVirtualAlloc's XMEM_GRAPHICS (0x3) and XMEM_GRAPHICS_32BIT_ADDRESS (0x7) both hold bit 1; XMEM_CPU is 0x1
constexpr bool xmem_virtual_gpu(std::uint64_t attributes) { return (attributes & 0x2) != 0; }

// Host allocations the title made (not freed except XMemAlloc blocks: a range stays listed)
struct TitleAllocations {
    struct Range {
        std::uintptr_t end;
        Owner owner;
        bool gpu;               // in the console GPU's page tables (owner_gpu_default, or the XMem attributes)
        std::uintptr_t caller;  // the return address of the allocating call
    };
    SRWLOCK lock = SRWLOCK_INIT;
    std::map<std::uintptr_t, Range> ranges;  // begin -> range
};

inline TitleAllocations& title_allocations() {
    static TitleAllocations* a = new TitleAllocations;
    return *a;
}

// `gpu` -1: the owner's default
inline void note_title_allocation(const void* base, std::uint64_t size, Owner owner, const void* caller = nullptr,
                                  int gpu = -1) {
    if (!base || !size) return;
    TitleAllocations& a = title_allocations();
    const auto begin = reinterpret_cast<std::uintptr_t>(base);
    const bool visible = gpu < 0 ? owner_gpu_default(owner) : gpu != 0;
    AcquireSRWLockExclusive(&a.lock);
    auto [it, fresh] = a.ranges.try_emplace(begin, TitleAllocations::Range{begin + size, owner, visible,
                                                                          reinterpret_cast<std::uintptr_t>(caller)});
    if (!fresh) {
        it->second.end = std::max<std::uintptr_t>(it->second.end, begin + size);
        it->second.owner = owner;
        it->second.gpu = visible;
        if (caller) it->second.caller = reinterpret_cast<std::uintptr_t>(caller);
    }
    ReleaseSRWLockExclusive(&a.lock);
}

// Drops the range recorded at `base`, only one of `owner` when given
inline void forget_title_allocation(const void* base, Owner owner = Owner::none) {
    if (!base) return;
    TitleAllocations& a = title_allocations();
    AcquireSRWLockExclusive(&a.lock);
    const auto it = a.ranges.find(reinterpret_cast<std::uintptr_t>(base));
    if (it != a.ranges.end() && (owner == Owner::none || it->second.owner == owner)) a.ranges.erase(it);
    ReleaseSRWLockExclusive(&a.lock);
}

// Vulkan device addresses the title was given (GetGPUVirtualAddress of an acceleration structure): a separate address
// space, which a host lookup of the same number must not answer
struct DeviceAddresses {
    SRWLOCK lock = SRWLOCK_INIT;
    std::map<std::uint64_t, std::uint64_t> ranges;  // begin -> end
};

inline DeviceAddresses& device_addresses() {
    static DeviceAddresses* d = new DeviceAddresses;
    return *d;
}

inline void note_device_address(std::uint64_t va, std::uint64_t size) {
    if (!va || !size) return;
    DeviceAddresses& d = device_addresses();
    AcquireSRWLockExclusive(&d.lock);
    d.ranges[va] = va + size;
    ReleaseSRWLockExclusive(&d.lock);
}

inline void forget_device_address(std::uint64_t va) {
    DeviceAddresses& d = device_addresses();
    AcquireSRWLockExclusive(&d.lock);
    d.ranges.erase(va);
    ReleaseSRWLockExclusive(&d.lock);
}

inline bool device_address(std::uint64_t va) {
    DeviceAddresses& d = device_addresses();
    AcquireSRWLockShared(&d.lock);
    auto it = d.ranges.upper_bound(va);
    const bool inside = it != d.ranges.begin() && std::prev(it)->second > va;
    ReleaseSRWLockShared(&d.lock);
    return inside;
}

struct OwnerInfo {
    Owner owner = Owner::none;
    std::uintptr_t base = 0, end = 0, caller = 0;
    bool gpu = false;
};

// The recorded allocation holding `va`, or XMem's physical pages
inline OwnerInfo title_owner(std::uint64_t va) {
    OwnerInfo info;
    if (device_address(va)) {
        info.owner = Owner::device;
        return info;
    }
    TitleAllocations& a = title_allocations();
    AcquireSRWLockShared(&a.lock);
    auto it = a.ranges.upper_bound(std::uintptr_t(va));
    if (it != a.ranges.begin() && std::prev(it)->second.end > va) {
        const auto& [begin, r] = *std::prev(it);
        info = {r.owner, begin, r.end, r.caller, r.gpu};
    }
    ReleaseSRWLockShared(&a.lock);
    if (info.owner == Owner::none && query_mapped(va, 1) == 1) {
        info.owner = Owner::physical;
        info.gpu = true;  // XMem's mapped pages outside any recorded reservation: kept, nothing tells otherwise
    }
    return info;
}

// Whether the console's GPU could read at `va` (GDK: only graphics memory is in its page tables), and how far from
// `va` that holds within `cap`: 0 when the GPU could not read there, so a guessed GPU read of it is junk
inline std::uint64_t gpu_visible_extent(std::uint64_t va, std::uint64_t cap) {
    if (!va || !cap) return 0;
    if (device_address(va)) return cap;
    TitleAllocations& a = title_allocations();
    AcquireSRWLockShared(&a.lock);
    auto it = a.ranges.upper_bound(std::uintptr_t(va));
    std::uint64_t extent = 0;
    bool recorded = false;
    if (it != a.ranges.begin() && std::prev(it)->second.end > va) {
        recorded = true;
        const auto& r = std::prev(it)->second;
        if (r.gpu) extent = std::min<std::uint64_t>(cap, r.end - va);
    }
    ReleaseSRWLockShared(&a.lock);
    if (recorded) return extent;
    return query_mapped(va, 1) == 1 ? cap : 0;
}

// The end of the recorded allocation holding `va`, 0 if none does
inline std::uint64_t title_allocation_end(std::uint64_t va) {
    TitleAllocations& a = title_allocations();
    AcquireSRWLockShared(&a.lock);
    auto it = a.ranges.upper_bound(std::uintptr_t(va));
    const std::uint64_t end = it != a.ranges.begin() && std::prev(it)->second.end > va ? std::prev(it)->second.end : 0;
    ReleaseSRWLockShared(&a.lock);
    return end;
}

// Whether [va, va + n) lies in one allocation the title made itself or in XMem's physical pages
inline bool title_allocated(std::uint64_t va, std::uint64_t n) {
    if (query_mapped(va, n) == 1) return true;
    TitleAllocations& a = title_allocations();
    AcquireSRWLockShared(&a.lock);
    auto it = a.ranges.upper_bound(std::uintptr_t(va));
    const bool inside = it != a.ranges.begin() && std::prev(it)->second.end >= va + n;
    ReleaseSRWLockShared(&a.lock);
    return inside;
}

// How much of [va, va + cap) from `va` on is the title's memory: XMem's mapped pages, or one noted allocation (cut at
// its end). 0 when `va` is in neither.
inline std::uint64_t title_extent(std::uint64_t va, std::uint64_t cap) {
    if (!va || !cap) return 0;
    if (query_mapped(va, cap) == 1) return cap;
    if (const std::uint64_t end = title_allocation_end(va)) return std::min(cap, end - va);
    constexpr std::uint64_t kPage = 64 * 1024;
    std::uint64_t at = va;
    while (at < va + cap) {
        const std::uint64_t next = std::min(va + cap, (at / kPage + 1) * kPage);
        if (query_mapped(at, next - at) != 1) break;
        at = next;
    }
    return at - va;
}

inline bool region_readable(const MEMORY_BASIC_INFORMATION& m) {
    return m.State == MEM_COMMIT && m.Protect && !(m.Protect & (PAGE_NOACCESS | PAGE_GUARD));
}

enum class Need : std::uint8_t { all, any };

// Whether all (or any) of [va, va + n) is readable title memory
inline bool readable(std::uint64_t va, std::uint64_t n, Need need = Need::all) {
    if (!n) return need == Need::all;
    constexpr std::uint64_t kPage = 64 * 1024;
    const std::uint64_t to = va + n;
    const int mapped = query_mapped(va, n);
    if (mapped == 1) return true;
    if (mapped == 0) {
        for (std::uint64_t at = va; at < to;) {
            const std::uint64_t end = std::min(to, (at / kPage + 1) * kPage);
            const bool ok = query_mapped(at, end - at) == 1;
            if (ok && need == Need::any) return true;
            if (!ok && need == Need::all) return false;
            at = end;
        }
        return need == Need::all;
    }
    for (std::uint64_t at = va; at < to;) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(at), &mbi, sizeof(mbi))) return false;
        const std::uint64_t end = reinterpret_cast<std::uint64_t>(mbi.BaseAddress) + mbi.RegionSize;
        if (end <= at) return false;
        const bool ok = region_readable(mbi);
        if (ok && need == Need::any) return true;
        if (!ok && need == Need::all) return false;
        at = end;
    }
    return need == Need::all;
}

}  // namespace rt::memory
