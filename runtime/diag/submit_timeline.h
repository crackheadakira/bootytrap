// BOOTYTRAP_GPU_TIME=timeline: one line per command buffer, present and clock calibration in
// <CAPTURE_DIR>/timeline.tsv, for tools/profiling/submit_timeline.py. CPU times are steady_clock ns; GPU times are
// device ticks, mapped onto steady_clock by the "cal" lines (calibrated timestamps, DEVICE + the host clock).
//
//   cb   <queue> <kind> <call_ns> <record_ns> <submit_ns> <reason> <lists> <gpu_begin> <gpu_end>
//   present <present_ns>
//   cal  <gpu_ticks> <qpc_ticks> <qpc_frequency> <steady_ns> <ns_per_tick>
//
// call: when the title's ExecuteCommandLists (or the hold of its batch) began; record: when this queue started
// recording the command buffer; submit: just before vkQueueSubmit. reason: why the work waited between call and
// record: 0 none, 1 a label wait, 2 pipeline compiles, 3 queue order or an unsubmitted fence wait.
#pragma once
#include "core/log.h"
#include "core/switches.h"
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

namespace bootytrap::submit_timeline {

enum Reason : std::uint8_t { none = 0, label = 1, compile = 2, order = 3 };

inline bool on() {
    static const bool v = sw::get(sw::GPU_TIME) == "timeline";
    return v;
}

// The per-command-buffer times are kept for the timeline, or for the performance overlay's idle causes (gpu_idle.h)
inline bool collect() {
    static const bool v = on() || sw::get(sw::PERF_OVERLAY);
    return v;
}

inline std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The call time and wait reason of the work this thread is recording now (VulkanQueue::execute / run)
inline thread_local std::int64_t t_call_ns = 0;
inline thread_local std::uint8_t t_reason = none;

inline std::FILE* file() {
    static std::FILE* f = [] {
        const std::string dir = sw::is_set(sw::CAPTURE_DIR) ? sw::get(sw::CAPTURE_DIR) : std::string(".");
        std::FILE* out = std::fopen((dir + bootytrap::log::kSeparator + "timeline.tsv").c_str(), "w");
        if (!out) out = std::fopen("timeline.tsv", "w");
        return out;
    }();
    return f;
}

inline std::mutex& mutex() {
    static std::mutex m;
    return m;
}

inline void line(const char* format, ...) {
    std::FILE* f = file();
    if (!f) return;
    std::lock_guard lock(mutex());
    va_list args;
    va_start(args, format);
    std::vfprintf(f, format, args);
    va_end(args);
    static unsigned lines = 0;
    if (++lines % 256 == 0) std::fflush(f);
}

}  // namespace bootytrap::submit_timeline
