#pragma once

// One rule for "can the CPU read the title's memory here". It replaces five checks that disagreed (all regions, any
// region, the page start, commit only), so a page could be mirrored by one path and refused by another. Inside XMem's
// reservations its records answer: VirtualQuery there walks the whole reservation in Wine (run prof3, 13% of the menu's
// CPU time). Elsewhere VirtualQuery, region by region.

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace rt::memory {

// XMem's answer for [va, va + size): 1 all mapped, 0 not all, -1 outside its reservations (rt::xmem::range_mapped)
using MappedQuery = int (*)(std::uint64_t va, std::uint64_t size);

inline std::atomic<MappedQuery> g_mapped_query{nullptr};
inline void set_mapped_query(MappedQuery query) { g_mapped_query.store(query, std::memory_order_release); }
inline int query_mapped(std::uint64_t va, std::uint64_t size) {
    const MappedQuery query = g_mapped_query.load(std::memory_order_acquire);
    return query ? query(va, size) : -1;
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
