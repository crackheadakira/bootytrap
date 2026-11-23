// Live counters for the debug overlay (debug_overlay.h). Header-only: the shims in gta6rt and the D3D12 layer's library
// update the same inline objects, and the overlay reads them once per present.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace leonida::stats {

inline std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct Counter {
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::int64_t> last_ns{0};
    void hit(std::uint64_t n = 1) {
        count.fetch_add(n, std::memory_order_relaxed);
        last_ns.store(now_ns(), std::memory_order_relaxed);
    }
};

inline Counter draws, mesh_draws, indirect_draws, dispatches, indirect_dispatches;
inline Counter execute_lists, present_x, fence_signals, dstorage_requests, dstorage_bytes;
inline std::atomic<std::uint32_t> present_x_last_hr{0};
inline std::atomic<std::uint64_t> fence_last_value{0};

struct Call {
    const char* method = nullptr;
    const char* outcome = nullptr;
    std::int64_t ns = 0;
};

struct MethodCount {
    std::uint64_t calls = 0;
    std::uint64_t failed = 0;
    std::uint64_t unsupported = 0;
};

// Every D3D12 call the shims record (d3d12_trace::record): per-method counts and the most recent calls. Method and
// outcome names are string literals, so their pointers are stable keys.
struct Calls {
    std::mutex mutex;
    std::unordered_map<const char*, MethodCount> methods;
    std::array<Call, 64> recent{};
    std::uint64_t total = 0;
};

inline Calls& calls() {
    static Calls c;
    return c;
}

inline void note_call(const char* method, const char* outcome) {
    Calls& c = calls();
    const std::int64_t t = now_ns();
    std::lock_guard lock(c.mutex);
    MethodCount& m = c.methods[method];
    ++m.calls;
    if (outcome && outcome[0] == 'f') ++m.failed;
    if (outcome && outcome[0] == 'u') ++m.unsupported;
    c.recent[c.total % c.recent.size()] = {method, outcome, t};
    ++c.total;
}

}  // namespace leonida::stats
