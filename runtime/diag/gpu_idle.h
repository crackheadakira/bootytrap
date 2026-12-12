// What the GPU waited for while idle, for the performance overlay (diag/perf_overlay.cpp): the rules of
// tools/profiling/submit_timeline.py, run in memory over a trailing window instead of over a GPU_TIME=timeline file.
//
// Each finished command buffer (its GPU begin and end, mapped onto steady_clock with a calibration pair; the title's
// call, our record and submit times; why it was held) comes in from VulkanQueue::read_timing, our ExecuteCommandLists
// spans from stats::SubmitTimer, the hazard binds from DeviceState::flush_window. Each present, analyze() takes the
// stretch up to 250 ms ago (all of its work read back by then), finds where no queue had work, and gives each idle
// stretch to the command buffer that ended it:
//   remap   it was submitted before the stretch began and a slot-31 remap bound after all earlier work just before it
//   other   submitted before the stretch began, waiting on something else (semaphores, queue order); also held for a
//           label write or queue order
//   game    the title had not called ExecuteCommandLists for it yet, and no call of ours was running
//   submit  ours: our ExecuteCommandLists was running, or we were recording it or compiling for it
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

#include "core/switches.h"

namespace bootytrap::gpu_idle {

enum Cause { remap, submit, game, other, kCount };

// idle nanoseconds per cause over the run
inline std::atomic<std::int64_t> ns[kCount]{};

inline bool on() {
    static const bool v = sw::get(sw::PERF_OVERLAY);
    return v;
}

namespace detail {
struct Cb {
    std::int64_t b, e;                    // on the GPU, steady ns
    std::int64_t call, record, submit;    // steady ns
    std::uint8_t reason;                  // submit_timeline::Reason: 0 none, 1 label, 2 compile, 3 order
};
struct State {
    std::mutex mutex;
    std::vector<Cb> cbs;
    std::deque<std::pair<std::int64_t, std::int64_t>> ecls;  // our ExecuteCommandLists, enter and exit
    std::deque<std::int64_t> binds;                          // hazard binds
    std::int64_t done = 0;                                   // analysed up to here
    // GPU ticks to steady ns: the latest calibration pair
    std::uint64_t cal_ticks = 0;
    std::int64_t cal_ns = 0;
    double period = 0;
};
inline State& state() {
    static State s;
    return s;
}
}  // namespace detail

// Whether a calibration pair is due (about once a second)
inline bool calibration_due(std::int64_t now) {
    auto& s = detail::state();
    std::lock_guard lock(s.mutex);
    return !s.period || now - s.cal_ns > 1'000'000'000;
}
inline void calibrate(std::uint64_t ticks, std::int64_t steady, double ns_per_tick) {
    auto& s = detail::state();
    std::lock_guard lock(s.mutex);
    s.cal_ticks = ticks, s.cal_ns = steady, s.period = ns_per_tick;
}

inline void command_buffer(std::uint64_t g0, std::uint64_t g1, std::int64_t call, std::int64_t record,
                           std::int64_t submit, std::uint8_t reason) {
    auto& s = detail::state();
    std::lock_guard lock(s.mutex);
    if (!s.period || g1 < g0) return;
    const auto to_ns = [&](std::uint64_t t) {
        return s.cal_ns + std::int64_t((double(t) - double(s.cal_ticks)) * s.period);
    };
    s.cbs.push_back({to_ns(g0), to_ns(g1), call, record, submit, reason});
}

inline void ecl(std::int64_t enter, std::int64_t exit) {
    auto& s = detail::state();
    std::lock_guard lock(s.mutex);
    s.ecls.emplace_back(enter, exit);
}

inline void hazard_bind(std::int64_t at) {
    auto& s = detail::state();
    std::lock_guard lock(s.mutex);
    s.binds.push_back(at);
}

// Once a present: the idle stretches up to `now` - 250 ms into ns[]
inline void analyze(std::int64_t now) {
    auto& s = detail::state();
    std::lock_guard lock(s.mutex);
    const std::int64_t until = now - 250'000'000;
    if (!s.done) s.done = until;
    if (until <= s.done || s.cbs.empty()) return;
    std::sort(s.cbs.begin(), s.cbs.end(), [](const detail::Cb& a, const detail::Cb& b) { return a.b < b.b; });
    const auto in_ecl = [&](std::int64_t t) {
        for (const auto& [enter, exit] : s.ecls)
            if (enter <= t && t < exit) return true;
        return false;
    };
    const auto cause = [&](std::int64_t gap_start, std::int64_t gap_end) -> int {
        const auto it = std::lower_bound(s.cbs.begin(), s.cbs.end(), gap_end - 1000,
                                         [](const detail::Cb& c, std::int64_t t) { return c.b < t; });
        if (it == s.cbs.end()) return -1;
        const detail::Cb& c = *it;
        if (c.submit <= gap_start) {
            for (const std::int64_t b : s.binds)
                if (b >= c.submit - 1'000'000 && b <= gap_end) return remap;
            return other;
        }
        if (c.call > gap_start) return in_ecl(gap_start) ? submit : game;
        if (c.reason && c.record - c.call > 100'000) return c.reason == 2 ? submit : other;
        return submit;
    };
    // the union of the command buffers' GPU time from `done` on; each gap before `until` goes to its cause
    std::int64_t at = s.done, busy_end = s.done;
    for (const detail::Cb& c : s.cbs) {
        if (c.e <= at) continue;
        if (c.b >= until) break;
        if (c.b > busy_end) {
            const std::int64_t gap = c.b - busy_end;
            if (gap >= 50'000) {
                const int k = cause(busy_end, c.b);
                ns[k < 0 ? other : k].fetch_add(gap, std::memory_order_relaxed);
            } else {
                ns[other].fetch_add(gap, std::memory_order_relaxed);
            }
        }
        busy_end = std::max(busy_end, c.e);
    }
    // a trailing gap whose end is not in yet stays for the next pass
    s.done = std::min(until, std::max(at, busy_end));
    // keep a second behind for the next passes' look-ups
    const std::int64_t keep = s.done - 1'000'000'000;
    std::erase_if(s.cbs, [&](const detail::Cb& c) { return c.e < keep; });
    while (!s.ecls.empty() && s.ecls.front().second < keep) s.ecls.pop_front();
    while (!s.binds.empty() && s.binds.front() < keep) s.binds.pop_front();
}

}  // namespace bootytrap::gpu_idle
