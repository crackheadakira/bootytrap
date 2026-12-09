// Live counters for the debug overlay (debug_overlay.h). Header-only: the shims in bootytrap and the D3D12 layer's library
// update the same inline objects, and the overlay reads them once per present.
#pragma once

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
    void hit(std::uint64_t n = 1) {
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
inline std::atomic<std::uint32_t> present_x_last_hr{0};
inline std::atomic<std::uint32_t> present_x_thread{0};  // the thread that presented last (main.cpp's hitch watch)
inline std::atomic<std::uint64_t> fence_last_value{0};

// Pipelines (d3d12_vulkan_device.cpp): pipeline state objects alive, the compute ones the last sweep saw described and
// compiled, evictions, and the compiles a dispatch had to wait for (on first use or after an eviction).
inline std::atomic<std::int64_t> pipelines_alive{0};
inline std::atomic<std::int64_t> compute_described{0}, compute_compiled{0};
inline Counter compute_evictions, compile_waits;
inline std::atomic<std::uint64_t> compile_wait_ns{0};

// DirectStorage requests by kind, and the ones that failed or are not implemented (dstorage.cpp).
inline Counter ds_plain, ds_zlib, ds_bcpack, ds_pages, ds_unimplemented, ds_failed;

// Textures filled from title memory: filled, and waiting for their pages to be mapped (d3d12_xs_device.cpp).
inline std::atomic<std::int64_t> title_textures_ready{0}, title_textures_waiting{0};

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
    std::array<Call, 16> failures{};  // the most recent failed or unsupported calls
    std::uint64_t failure_total = 0;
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
    if (outcome && (outcome[0] == 'f' || outcome[0] == 'u')) c.failures[c.failure_total++ % c.failures.size()] = {method, outcome, t};
}

// The files the title opened (file_system.cpp) and DirectStorage read from (dstorage.cpp), newest last: reads of the
// file the newest entry already reads add to its count.
struct FileEvent {
    char path[160] = {};
    unsigned long error = 0;  // 0: opened
    std::int64_t ns = 0;
    bool read = false;         // a DirectStorage read, not an open
    std::uint64_t reads = 0;   // reads folded into this entry
};
struct Files {
    std::mutex mutex;
    std::array<FileEvent, 16> recent{};
    std::uint64_t total = 0;
    std::uint64_t reads = 0;   // DirectStorage requests in all
};

inline Files& files() {
    static Files f;
    return f;
}

inline void copy_path(char (&to)[160], const rt::os::wchar* path) {
    std::size_t i = 0;
    const std::size_t len = std::char_traits<rt::os::wchar>::length(path);
    const rt::os::wchar* from = len > 150 ? path + (len - 150) : path;  // keep the end: the file name matters most
    for (; from[i] && i + 1 < sizeof(to); ++i) to[i] = from[i] < 128 ? char(from[i]) : '?';
    to[i] = 0;
}

inline void note_file_open(const rt::os::wchar* path, unsigned long error) {
    if (!path) return;
    Files& f = files();
    std::lock_guard lock(f.mutex);
    FileEvent& e = f.recent[f.total % f.recent.size()];
    copy_path(e.path, path);
    e.error = error;
    e.ns = now_ns();
    e.read = false;
    e.reads = 0;
    ++f.total;
}

inline void note_file_read(const rt::os::wchar* path) {
    if (!path) return;
    Files& f = files();
    std::lock_guard lock(f.mutex);
    ++f.reads;
    char name[160];
    copy_path(name, path);
    if (f.total) {
        FileEvent& newest = f.recent[(f.total - 1) % f.recent.size()];
        if (newest.read && std::strcmp(newest.path, name) == 0) {
            newest.ns = now_ns();
            ++newest.reads;
            return;
        }
    }
    FileEvent& e = f.recent[f.total % f.recent.size()];
    std::memcpy(e.path, name, sizeof(name));
    e.error = 0;
    e.ns = now_ns();
    e.read = true;
    e.reads = 1;
    ++f.total;
}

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

// Queue operations held for a console label (the overlay's Queue holds section), by hold sequence number
struct LabelHold {
    std::uint64_t seq = 0, address = 0, reference = 0;
    std::int64_t since_ns = 0;
};
struct LabelHolds {
    std::mutex mutex;
    std::deque<LabelHold> held;
    std::atomic<std::int64_t> operations{0};  // held operations of any kind
};
inline LabelHolds& label_holds() {
    static LabelHolds h;
    return h;
}
inline void label_hold_begin(std::uint64_t seq, std::uint64_t address, std::uint64_t reference) {
    LabelHolds& h = label_holds();
    std::lock_guard lock(h.mutex);
    h.held.push_back({seq, address, reference, now_ns()});
}
// Batches held until their compute pipelines are compiled (the overlay's Queues section), by hold sequence number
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
inline void label_hold_end(std::uint64_t seq) {
    LabelHolds& h = label_holds();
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
