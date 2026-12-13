// Live counters for the debug overlay (debug_overlay.h). Header-only: the shims in bootytrap and the D3D12 layer's library
// update the same inline objects, and the overlay reads them once per present.
#pragma once

#if !defined(_WIN32)
#include <sys/resource.h>
#endif
#include <array>
#include <cwchar>
#include <atomic>
#include <deque>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_map>

#include "diag/gpu_idle.h"
#include "os/wide.h"

namespace bootytrap::stats {

inline std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// DEBUG: the boot timeline (sp50: the first UI came 20-30 s after the last DirectStorage request): when the process
// started, and the first DirectStorage request.
inline const std::int64_t process_start_ns = now_ns();
inline std::atomic<std::int64_t> dstorage_first_ns{0};

struct Counter {
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::int64_t> last_ns{0};
    void hit(std::uint64_t n = 1) { count.fetch_add(n, std::memory_order_relaxed); }
    // With the time, for the counters whose last_ns is read (presents, DirectStorage requests): a clock read per call
    void hit_timed(std::uint64_t n = 1) {
        count.fetch_add(n, std::memory_order_relaxed);
        last_ns.store(now_ns(), std::memory_order_relaxed);
    }
};

// Counters by name for the run summary (run_report.h), registered on first use: a call site keeps the reference,
// `static auto& held = named("label.held"); held.fetch_add(1);`. Never removed, so references stay valid.
struct Named {
    const char* name;
    std::atomic<std::int64_t> value{0};
    explicit Named(const char* n) : name(n) {}
};

struct NamedList {
    std::mutex mutex;
    std::deque<Named> list;
};

inline NamedList& named_list() {
    static NamedList n;
    return n;
}

inline std::atomic<std::int64_t>& named(const char* name) {
    NamedList& n = named_list();
    std::lock_guard lock(n.mutex);
    for (Named& c : n.list)
        if (!std::strcmp(c.name, name)) return c.value;
    return n.list.emplace_back(name).value;
}

// Frame intervals between presents, 0.25 ms buckets up to 250 ms and one bucket above, for the run summary's
// percentiles. add() is a relaxed increment.
struct FrameHistogram {
    static constexpr int kBuckets = 1001;
    std::array<std::atomic<std::uint32_t>, kBuckets> buckets{};
    std::atomic<std::int64_t> max_ns{0}, total_ns{0};
    std::atomic<std::uint64_t> frames{0}, hitches{0};  // hitches: frames over 50 ms
    // Frames presented in each 10 s since the process started (the first hour), for the run summary's timeline
    static constexpr int kWindows = 360;
    std::array<std::atomic<std::uint32_t>, kWindows> windows{};
    void add(std::int64_t ns, std::int64_t at_ns) {
        const std::int64_t window = (at_ns - process_start_ns) / 10'000'000'000ll;
        if (window >= 0 && window < kWindows) windows[std::size_t(window)].fetch_add(1, std::memory_order_relaxed);
        if (ns <= 0) return;
        const std::int64_t bucket = ns / 250000;
        buckets[std::size_t(bucket < kBuckets - 1 ? bucket : kBuckets - 1)].fetch_add(1, std::memory_order_relaxed);
        total_ns.fetch_add(ns, std::memory_order_relaxed);
        frames.fetch_add(1, std::memory_order_relaxed);
        if (ns > 50'000'000) hitches.fetch_add(1, std::memory_order_relaxed);
        for (std::int64_t m = max_ns.load(std::memory_order_relaxed); ns > m;)
            if (max_ns.compare_exchange_weak(m, ns, std::memory_order_relaxed)) break;
    }
    // The interval below which `fraction` of the frames are, in ms (the bucket's upper edge)
    double percentile(double fraction) const {
        const std::uint64_t n = frames.load(std::memory_order_relaxed);
        if (!n) return 0;
        const std::uint64_t want = std::uint64_t(double(n) * fraction);
        std::uint64_t seen = 0;
        for (int i = 0; i < kBuckets; ++i) {
            seen += buckets[std::size_t(i)].load(std::memory_order_relaxed);
            if (seen > want) return (i + 1) * 0.25;
        }
        return double(max_ns.load(std::memory_order_relaxed)) / 1e6;
    }
};

inline FrameHistogram& frame_histogram() {
    static FrameHistogram h;
    return h;
}

inline Counter draws, mesh_draws, indirect_draws, dispatches, indirect_dispatches;
inline Counter execute_lists, present_x, fence_signals, dstorage_requests, dstorage_bytes;
// The title's page remaps (queue slot 31) that changed a mapping (d3d12/xs/gpu_pages.cpp)
inline Counter remaps;
inline std::atomic<std::uint32_t> present_x_thread{0};  // the thread that presented last (main.cpp's hitch watch)
// Time inside the layer's ExecuteCommandLists (recording and submitting the title's lists), and the thread that
// called it last, for the performance overlay's "our submission" row (diag/perf_overlay.cpp)
inline std::atomic<std::int64_t> submit_ns{0};
inline std::atomic<std::uint32_t> submit_thread{0};
// Inside our ExecuteCommandLists, from the kernel's counters for the calling thread (the perf line's "in submit"):
// CPU time, page faults (minor, major) and context switches (voluntary: it blocked; involuntary: preempted)
inline std::atomic<std::int64_t> submit_cpu_ns{0}, submit_minflt{0}, submit_majflt{0}, submit_nvcsw{0},
    submit_nivcsw{0};

struct SubmitTimer {
    std::int64_t start = now_ns();
#if !defined(_WIN32)
    rusage before = usage();
    static rusage usage() {
        rusage r{};
        getrusage(RUSAGE_THREAD, &r);
        return r;
    }
#endif
    ~SubmitTimer() {
        const std::int64_t end = now_ns();
        submit_ns.fetch_add(end - start, std::memory_order_relaxed);
        if (gpu_idle::on()) gpu_idle::ecl(start, end);  // the idle causes' "ours" (diag/gpu_idle.h)
#if !defined(_WIN32)
        const rusage after = usage();
        const auto us = [](const timeval& t) { return std::int64_t(t.tv_sec) * 1'000'000 + t.tv_usec; };
        const std::int64_t cpu = (us(after.ru_utime) - us(before.ru_utime)) + (us(after.ru_stime) - us(before.ru_stime));
        submit_cpu_ns.fetch_add(cpu * 1000, std::memory_order_relaxed);
        submit_minflt.fetch_add(after.ru_minflt - before.ru_minflt, std::memory_order_relaxed);
        submit_majflt.fetch_add(after.ru_majflt - before.ru_majflt, std::memory_order_relaxed);
        submit_nvcsw.fetch_add(after.ru_nvcsw - before.ru_nvcsw, std::memory_order_relaxed);
        submit_nivcsw.fetch_add(after.ru_nivcsw - before.ru_nivcsw, std::memory_order_relaxed);
#endif
    }
};

// Pipelines (d3d12_vulkan_device.cpp): pipeline state objects alive, the compute ones the last sweep saw described and
// compiled, evictions, and the compiles a dispatch had to wait for (on first use or after an eviction).
inline std::atomic<std::int64_t> pipelines_alive{0};
inline std::atomic<std::int64_t> compute_described{0}, compute_compiled{0};
inline Counter compute_evictions, compile_waits;
inline std::atomic<std::uint64_t> compile_wait_ns{0};


// Textures filled from title memory: filled, and waiting for their pages to be mapped (d3d12_xs_device.cpp).
inline std::atomic<std::int64_t> title_textures_ready{0}, title_textures_waiting{0};

// The title memory slabs' bytes (title_memory.h), which the layer's memory report does not count
inline std::atomic<std::uint64_t> slab_vram_bytes{0}, slab_gtt_bytes{0};

// Compute pipeline compiles (the overlay's Compiles section): the ones running now, the last slow ones, and the
// compile pass a submission makes before it takes its queue lock (VulkanContext::compile_pipelines_for)
struct CompileEvent {
    std::uint64_t id = 0;
    char name[128] = {};
    std::int64_t start_ns = 0;
    double ms = 0;
};
struct Compiles {
    std::mutex mutex;
    std::deque<CompileEvent> running;
    std::array<CompileEvent, 8> slow{};
    std::uint64_t slow_total = 0, next_id = 1;
    std::uint64_t pass_count = 0, pass_running = 0;  // pipelines in the last pass, and in the one running now
    double pass_ms = 0;
    std::int64_t pass_at_ns = 0, pass_start_ns = 0;
};
inline Compiles& compiles() {
    static Compiles c;
    return c;
}
// The last compile start or finish (now_ns): progress for the freeze watch while a batch waits for compiles
inline std::atomic<std::int64_t> compile_last_event_ns{0};
// The compile pool's backlog (d3d12_vulkan_device.cpp CompilePool): tasks waiting, and those for held batches
inline std::atomic<std::int64_t> compile_queued{0}, compile_queued_urgent{0};
inline std::uint64_t compile_started(const char* name) {
    Compiles& c = compiles();
    std::lock_guard lock(c.mutex);
    CompileEvent e;
    e.id = c.next_id++;
    std::snprintf(e.name, sizeof e.name, "%s", name ? name : "?");
    e.start_ns = now_ns();
    c.running.push_back(e);
    compile_last_event_ns.store(e.start_ns, std::memory_order_relaxed);
    return e.id;
}
// Slow ones (500 ms or more) are kept for the list
inline void compile_finished(std::uint64_t id) {
    Compiles& c = compiles();
    std::lock_guard lock(c.mutex);
    compile_last_event_ns.store(now_ns(), std::memory_order_relaxed);
    for (auto it = c.running.begin(); it != c.running.end(); ++it) {
        if (it->id != id) continue;
        CompileEvent e = *it;
        e.ms = double(now_ns() - e.start_ns) / 1e6;
        c.running.erase(it);
        if (e.ms >= 500) c.slow[c.slow_total++ % c.slow.size()] = e;
        return;
    }
}
// Pipelines compiling now, and the compile pool's backlog: what the presenter's holding frames wait out
// (vulkan_present.h hold_frame) and name in their banner
struct CompileActivity {
    std::size_t running = 0;
    std::int64_t queued = 0;
    bool any() const { return running || queued > 0; }
};
inline CompileActivity compile_activity() {
    Compiles& c = compiles();
    CompileActivity a;
    {
        std::lock_guard lock(c.mutex);
        a.running = c.running.size() + std::size_t(c.pass_running);
    }
    a.queued = compile_queued.load(std::memory_order_relaxed);
    return a;
}
inline void compile_pass_begin(std::uint64_t count) {
    Compiles& c = compiles();
    std::lock_guard lock(c.mutex);
    c.pass_running = count;
    c.pass_start_ns = now_ns();
}
inline void compile_pass_end() {
    Compiles& c = compiles();
    std::lock_guard lock(c.mutex);
    c.pass_count = c.pass_running;
    c.pass_ms = double(now_ns() - c.pass_start_ns) / 1e6;
    c.pass_at_ns = now_ns();
    c.pass_running = 0;
    c.pass_start_ns = 0;
}

// Queue operations held for their compute pipelines to compile, by hold sequence number (pipeline.cpp reads them)
struct CompileHold {
    std::uint64_t seq = 0;
    std::int64_t since_ns = 0;
    std::uint32_t pipelines = 0;
    char names[96] = {};
};
struct CompileHolds {
    std::mutex mutex;
    std::deque<CompileHold> held;
};
inline CompileHolds& compile_holds() {
    static CompileHolds h;
    return h;
}
inline void compile_hold_begin(std::uint64_t seq, std::uint32_t pipelines, const std::string& names) {
    CompileHolds& h = compile_holds();
    std::lock_guard lock(h.mutex);
    CompileHold c{seq, now_ns(), pipelines, {}};
    std::snprintf(c.names, sizeof c.names, "%s", names.c_str());
    h.held.push_back(c);
}
inline void compile_hold_end(std::uint64_t seq) {
    CompileHolds& h = compile_holds();
    std::lock_guard lock(h.mutex);
    for (auto it = h.held.begin(); it != h.held.end(); ++it)
        if (it->seq == seq) {
            h.held.erase(it);
            return;
        }
}

// Text published by a report for the overlay to show as it is (the title texture breakdown, every 5 s)
struct TextBlock {
    std::mutex mutex;
    std::string text;
    std::int64_t at_ns = 0;
};
inline TextBlock& texture_summary() {
    static TextBlock t;
    return t;
}

}  // namespace bootytrap::stats
