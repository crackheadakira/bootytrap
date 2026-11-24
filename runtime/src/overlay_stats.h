// Live counters for the debug overlay (debug_overlay.h). Header-only: the shims in gta6rt and the D3D12 layer's library
// update the same inline objects, and the overlay reads them once per present.
#pragma once

#include <array>
#include <cwchar>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace bootytrap::stats {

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

// The files the title opened most recently (file_system.cpp), and the file DirectStorage last read from (dstorage.cpp).
struct FileEvent {
    char path[160] = {};
    unsigned long error = 0;  // 0: opened
    std::int64_t ns = 0;
};
struct Files {
    std::mutex mutex;
    std::array<FileEvent, 12> recent{};
    std::uint64_t total = 0;
    FileEvent last_read;
    std::uint64_t reads = 0;
};

inline Files& files() {
    static Files f;
    return f;
}

inline void copy_path(char (&to)[160], const wchar_t* path) {
    std::size_t i = 0;
    const std::size_t len = std::wcslen(path);
    const wchar_t* from = len > 150 ? path + (len - 150) : path;  // keep the end: the file name matters most
    for (; from[i] && i + 1 < sizeof(to); ++i) to[i] = from[i] < 128 ? char(from[i]) : '?';
    to[i] = 0;
}

inline void note_file_open(const wchar_t* path, unsigned long error) {
    if (!path) return;
    Files& f = files();
    std::lock_guard lock(f.mutex);
    FileEvent& e = f.recent[f.total % f.recent.size()];
    copy_path(e.path, path);
    e.error = error;
    e.ns = now_ns();
    ++f.total;
}

inline void note_file_read(const wchar_t* path) {
    if (!path) return;
    Files& f = files();
    std::lock_guard lock(f.mutex);
    copy_path(f.last_read.path, path);
    f.last_read.ns = now_ns();
    ++f.reads;
}

}  // namespace bootytrap::stats
