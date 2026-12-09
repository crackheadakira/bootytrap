#pragma once

#include "os/win32_types.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

#include "core/log.h"
#include "core/overlay_stats.h"

namespace rt::d3d12_trace {

inline std::atomic<bool> tracing{false};

inline void set_enabled(bool enable) noexcept {
    tracing.store(enable, std::memory_order_relaxed);
}

inline bool enabled() noexcept {
    return tracing.load(std::memory_order_relaxed);
}

// The overlay's failures, in the log too: the first 4 of each method and outcome, then each time the count doubles.
// Keyed by the literals' addresses, as callers pass fixed strings
inline void note_failure(const char* method, const char* outcome) noexcept {
    static std::mutex mutex;
    static std::map<std::pair<const char*, const char*>, unsigned long long> counts;
    unsigned long long n = 0;
    try {
        const std::lock_guard lock(mutex);
        n = ++counts[{method, outcome}];
    } catch (...) {
        return;
    }
    if (n <= 4 || (n & (n - 1)) == 0) BT_WARN("d3d12", "%s %s (%llu so far)\n", method, outcome, n);
}

// Callers supply fixed method names and outcomes only. Keep one ordered record per call across threads.
inline void record(const char* method, const char* outcome = "called") noexcept {
    bootytrap::stats::note_call(method, outcome);
    if (!std::strcmp(outcome, "failed") || !std::strcmp(outcome, "unsupported")) note_failure(method, outcome);
    if (!enabled()) return;
    static std::mutex mutex;
    static unsigned long long sequence = 0;
    const std::lock_guard lock(mutex);
    std::fprintf(stderr, "[d3d12-trace] #%llu %s %s\n", ++sequence, method, outcome);
    std::fflush(stderr);
}

inline HRESULT result(const char* method, HRESULT code) noexcept {
    record(method, code == E_NOTIMPL ? "unsupported" : FAILED(code) ? "failed" : "ok");
    return code;
}

}  // namespace rt::d3d12_trace
