#pragma once
// DEBUG (crash A, BOOTYTRAP_BVH_SNAPSHOT=1): who wrote a LeafRehydration Source before it ran. DirectStorage's
// memory-destination writes and the bvh/ passes' root UAV ranges, with times, for bvh_snapshot_report to match
// against the Source range.

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

#include "overlay_stats.h"

namespace bootytrap::bvh_probe {

struct Write {
    std::uint64_t lo = 0, hi = 0;
    std::int64_t ns = 0;
    std::uint32_t list = 0;  // the d3d12_xs list id of a bvh/ pass; 0 for DirectStorage
    std::uint32_t param = 0;
    std::string what;        // "dstorage" or the bvh/ pipeline's name
    void* section = nullptr; // set for a physical-page write: lo/hi are offsets in this section
};

struct State {
    std::mutex mutex;
    std::vector<Write> ring;
    std::size_t next = 0;
};

inline State& state() {
    static State* s = new State;
    return *s;
}

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("BOOTYTRAP_BVH_SNAPSHOT");
        return e && *e && *e != '0';
    }();
    return v;
}

constexpr std::size_t kRing = 1u << 18;

// The title's image, for gfx::Bvh_RehydrateDehydrated's stream view globals (g_stream_gpu_view etc.)
inline const std::uint8_t*& image() {
    static const std::uint8_t* base = nullptr;
    return base;
}

inline void note(std::uint64_t lo, std::uint64_t bytes, const char* what, std::uint32_t list = 0,
                 std::uint32_t param = 0) {
    if (!on() || !bytes) return;
    Write w{lo, lo + bytes, stats::now_ns(), list, param, what};
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (s.ring.size() < kRing) {
        s.ring.push_back(std::move(w));
    } else {
        s.ring[s.next] = std::move(w);
    }
    s.next = (s.next + 1) % kRing;
}

// A write into physical memory: DirectStorage's physical-page destinations, by section and offset
inline void note_physical(void* section, std::uint64_t offset, std::uint64_t bytes, const char* what) {
    if (!on() || !bytes) return;
    Write w{offset, offset + bytes, stats::now_ns(), 0, 0, what, section};
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (s.ring.size() < kRing) {
        s.ring.push_back(std::move(w));
    } else {
        s.ring[s.next] = std::move(w);
    }
    s.next = (s.next + 1) % kRing;
}

// The last `max` physical writes overlapping [lo, hi) of `section`, newest first
inline std::vector<Write> overlapping_physical(void* section, std::uint64_t lo, std::uint64_t hi, std::size_t max) {
    std::vector<Write> out;
    State& s = state();
    std::lock_guard lock(s.mutex);
    const std::size_t n = s.ring.size();
    for (std::size_t k = 0; k < n && out.size() < max; ++k) {
        const Write& w = s.ring[(s.next + n - 1 - k) % n];
        if (w.section == section && w.lo < hi && lo < w.hi) out.push_back(w);
    }
    return out;
}

// The last `max` writes overlapping [lo, hi), newest first
inline std::vector<Write> overlapping(std::uint64_t lo, std::uint64_t hi, std::size_t max) {
    std::vector<Write> out;
    State& s = state();
    std::lock_guard lock(s.mutex);
    const std::size_t n = s.ring.size();
    for (std::size_t k = 0; k < n && out.size() < max; ++k) {
        const Write& w = s.ring[(s.next + n - 1 - k) % n];
        if (!w.section && w.lo < hi && lo < w.hi) out.push_back(w);
    }
    return out;
}

}  // namespace bootytrap::bvh_probe
