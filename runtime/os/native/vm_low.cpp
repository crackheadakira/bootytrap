// Lowest-first placement for address-less reservations natively (os/native/larp.h, VirtualAlloc2Low). larp's
// VirtualAlloc2 searches bottom-up inside the bounds it is given, hopping over the regions in its own table, but steps a
// granule at a time over mappings it does not know (the title's images, mapped by larp-loader), with a failed mmap per
// step. So each request is tried gap by gap, the gaps being what lies between those foreign mappings below kLimit.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

#include "os/native/larp.h"

namespace rt::os::larp {
namespace {

// Bottom-up placements stay below this; the title's GPU-visible memory is in the first 76 GiB (the GPU window)
constexpr std::uintptr_t kLowest = 0x10000;
constexpr std::uintptr_t kLimit = std::uintptr_t(1) << 40;

struct Gap {
    std::uintptr_t begin, end;
};

std::mutex g_mutex;
std::vector<Gap> g_gaps;
bool g_fresh = false;

// The gaps between mappings below kLimit that larp's table does not hold (/proc/self/maps; larp's VirtualQuery says
// MEM_FREE at their start)
std::vector<Gap> find_gaps() {
    std::vector<Gap> foreign;
    if (std::FILE* f = std::fopen("/proc/self/maps", "r")) {
        char line[512];
        while (std::fgets(line, sizeof line, f)) {
            unsigned long long begin = 0, end = 0;
            if (std::sscanf(line, "%llx-%llx", &begin, &end) != 2 || begin >= kLimit) continue;
            MEMORY_BASIC_INFORMATION m{};
            if (VirtualQuery(reinterpret_cast<void*>(begin), &m, sizeof m) && m.State != MEM_FREE) continue;
            if (!foreign.empty() && foreign.back().end >= begin)
                foreign.back().end = std::max<std::uintptr_t>(end, foreign.back().end);
            else foreign.push_back({std::uintptr_t(begin), std::uintptr_t(end)});
        }
        std::fclose(f);
    }
    std::vector<Gap> gaps;
    std::uintptr_t at = kLowest;
    for (const Gap& f : foreign) {
        if (f.begin > at) gaps.push_back({at, f.begin});
        at = std::max(at, f.end);
    }
    if (at < kLimit) gaps.push_back({at, kLimit});
    return gaps;
}

std::vector<Gap> gaps(bool refresh) {
    std::lock_guard lock(g_mutex);
    if (refresh || !g_fresh) {
        g_gaps = find_gaps();
        g_fresh = true;
    }
    return g_gaps;
}

VirtualAlloc2Fn host_virtual_alloc2() {
    static const auto fn = function<VirtualAlloc2Fn>("kernel32.dll", "VirtualAlloc2");
    return fn;
}

}  // namespace

void note_images_mapped() {
    std::lock_guard lock(g_mutex);
    g_fresh = false;
}

PVOID __attribute__((ms_abi)) VirtualAlloc2Low(HANDLE process, PVOID at, SIZE_T size, ULONG type, ULONG protect,
                                               MEM_EXTENDED_PARAMETER* parameters, ULONG count) {
    const auto host = host_virtual_alloc2();
    if (!host) return nullptr;
    if (!process) process = GetCurrentProcess();
    const bool reserving = (type & (MEM_RESERVE | MEM_RESERVE_PLACEHOLDER)) != 0;
    MEM_ADDRESS_REQUIREMENTS* asked = nullptr;
    for (ULONG i = 0; i < count; ++i)
        if (parameters[i].Type == MemExtendedParameterAddressRequirements)
            asked = static_cast<MEM_ADDRESS_REQUIREMENTS*>(parameters[i].Pointer);
    if (at || !reserving || (type & MEM_TOP_DOWN) ||
        (asked && (asked->LowestStartingAddress || asked->HighestEndingAddress)))
        return host(process, at, size, type, protect, parameters, count);

    // The caller's parameters with the address requirement replaced (or added): the gap's bounds, its alignment
    std::vector<MEM_EXTENDED_PARAMETER> with(parameters, parameters + count);
    MEM_ADDRESS_REQUIREMENTS bounds{};
    bounds.Alignment = asked ? asked->Alignment : 0;
    MEM_EXTENDED_PARAMETER* slot = nullptr;
    for (auto& p : with)
        if (p.Type == MemExtendedParameterAddressRequirements) slot = &p;
    if (!slot) {
        with.push_back({});
        slot = &with.back();
        slot->Type = MemExtendedParameterAddressRequirements;
    }
    slot->Pointer = &bounds;
    for (const bool refresh : {false, true}) {
        for (const Gap& g : gaps(refresh)) {
            if (g.end - g.begin < size) continue;
            bounds.LowestStartingAddress = reinterpret_cast<void*>(g.begin);
            bounds.HighestEndingAddress = reinterpret_cast<void*>(g.end);  // larp's bound is exclusive
            if (void* p = host(process, nullptr, size, type, protect, with.data(), ULONG(with.size()))) return p;
        }
    }
    static bool warned = false;
    if (!warned) {
        warned = true;
        std::fprintf(stderr, "[os] no low range for %zu bytes: placed where the system chooses\n", std::size_t(size));
    }
    return host(process, nullptr, size, type, protect, parameters, count);
}

}  // namespace rt::os::larp
