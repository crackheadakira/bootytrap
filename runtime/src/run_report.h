#pragma once

// What a run leaves behind for diagnosis, without a probe added for the question at hand.
//
// State reporters: parts of the runtime register a function that prints their state (queues and what they hold,
// label waits, the label poller). They run only when a package is written, on a freeze (main.cpp's freeze watch), a
// device loss (gpu_markers.h) or at exit, so they cost nothing meanwhile. A reporter may run while other threads are
// stuck: it must not block on a lock (try-lock, and say so when the lock is held).
//
// The summary (summary.json): build, the run's BOOTYTRAP_* switches, frame-time percentiles, the counters of
// overlay_stats.h (named ones too), the CPU sections of prof.h, and the D3D12 methods that failed. Written into every
// package, and every 60 s as summary.partial.json, so a run that dies without a package still leaves one.
// tools/run_summary.py prints one or compares two.

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "log.h"
#include "overlay_stats.h"
#include "prof.h"

namespace bootytrap::run_report {

// The commit the runtime was built from; main.cpp sets it from the generated build_id.h
inline const char*& build_id() {
    static const char* id = "unknown";
    return id;
}

using Reporter = std::function<void(std::FILE*)>;

struct Entry {
    std::uint64_t id;
    std::string name;
    Reporter fn;
};

struct Registry {
    std::mutex mutex;
    std::vector<Entry> list;
    std::uint64_t next = 1;
};

inline Registry& registry() {
    static Registry r;
    return r;
}

// Returns a token for remove(), which an object calls before it goes away.
inline std::uint64_t add(std::string name, Reporter fn) {
    Registry& r = registry();
    std::lock_guard lock(r.mutex);
    r.list.push_back({r.next, std::move(name), std::move(fn)});
    return r.next++;
}

inline void remove(std::uint64_t id) {
    Registry& r = registry();
    std::lock_guard lock(r.mutex);
    std::erase_if(r.list, [&](const Entry& e) { return e.id == id; });
}

inline void write_state(std::FILE* f) {
    std::vector<Entry> list;
    {
        Registry& r = registry();
        std::unique_lock lock(r.mutex, std::try_to_lock);
        if (!lock) {
            std::fprintf(f, "reporter registry locked: no state\n");
            return;
        }
        list = r.list;
    }
    for (const Entry& e : list) {
        std::fprintf(f, "== %s\n", e.name.c_str());
        e.fn(f);
        std::fprintf(f, "\n");
        std::fflush(f);
    }
}

#ifdef _WIN32
// <BOOTYTRAP_CAPTURE_DIR>, or empty
inline std::string capture_dir() {
    char dir[MAX_PATH] = {};
    const DWORD n = GetEnvironmentVariableA("BOOTYTRAP_CAPTURE_DIR", dir, sizeof(dir));
    return n && n < sizeof(dir) ? std::string(dir) : std::string();
}

inline void json_string(std::FILE* f, const char* s) {
    std::fputc('"', f);
    for (; s && *s; ++s) {
        const unsigned char c = static_cast<unsigned char>(*s);
        if (c == '"' || c == '\\') std::fprintf(f, "\\%c", c);
        else if (c < 0x20) std::fprintf(f, "\\u%04x", c);
        else std::fputc(c, f);
    }
    std::fputc('"', f);
}

inline void write_summary(const std::string& path, const char* reason) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return;
    namespace st = bootytrap::stats;
    const st::FrameHistogram& h = st::frame_histogram();
    const std::uint64_t frames = h.frames.load();
    std::fprintf(f, "{\n  \"reason\": ");
    json_string(f, reason);
    std::fprintf(f, ",\n  \"build\": ");
    json_string(f, build_id());
    std::fprintf(f, ",\n  \"uptime_s\": %.1f,\n", double(st::now_ns() - st::process_start_ns) / 1e9);
    std::fprintf(f, "  \"frames\": {\"count\": %llu, \"avg_ms\": %.2f, \"p50_ms\": %.2f, \"p95_ms\": %.2f, "
                 "\"p99_ms\": %.2f, \"max_ms\": %.2f, \"over_50ms\": %llu},\n",
                 (unsigned long long)frames, frames ? double(h.total_ns.load()) / 1e6 / double(frames) : 0.0,
                 h.percentile(0.5), h.percentile(0.95), h.percentile(0.99), double(h.max_ns.load()) / 1e6,
                 (unsigned long long)h.hitches.load());
    // Frames per second in each 10 s since the process started, up to the last window with a frame
    {
        int last = -1;
        for (int i = 0; i < st::FrameHistogram::kWindows; ++i)
            if (h.windows[std::size_t(i)].load()) last = i;
        std::fprintf(f, "  \"fps_per_10s\": [");
        for (int i = 0; i <= last; ++i)
            std::fprintf(f, "%s%.1f", i ? ", " : "", double(h.windows[std::size_t(i)].load()) / 10.0);
        std::fprintf(f, "],\n");
    }
    // Errors, warnings and refusals by kind (src/log.h); their first lines are in errors.log
    std::fprintf(f, "  \"errors\": ");
    bootytrap::errors::write_json(f, json_string);
    std::fprintf(f, ",\n");
    // The run's switches
    std::fprintf(f, "  \"env\": {");
    bool first = true;
    if (LPWCH block = GetEnvironmentStringsW()) {
        for (const wchar_t* w = block; *w; w += std::wcslen(w) + 1) {
            std::string e;
            for (const wchar_t* c = w; *c; ++c) e += *c < 128 ? char(*c) : '?';
            if (e.compare(0, 10, "BOOTYTRAP_")) continue;
            const std::size_t eq = e.find('=');
            if (eq == std::string::npos) continue;
            std::fprintf(f, "%s\n    ", first ? "" : ",");
            json_string(f, e.substr(0, eq).c_str());
            std::fprintf(f, ": ");
            json_string(f, e.c_str() + eq + 1);
            first = false;
        }
        FreeEnvironmentStringsW(block);
    }
    std::fprintf(f, "\n  },\n  \"counters\": {");
    first = true;
    const auto counter = [&](const char* name, std::int64_t value) {
        std::fprintf(f, "%s\n    ", first ? "" : ",");
        json_string(f, name);
        std::fprintf(f, ": %lld", (long long)value);
        first = false;
    };
    counter("draws", st::draws.count.load());
    counter("mesh_draws", st::mesh_draws.count.load());
    counter("indirect_draws", st::indirect_draws.count.load());
    counter("dispatches", st::dispatches.count.load());
    counter("indirect_dispatches", st::indirect_dispatches.count.load());
    counter("execute_lists", st::execute_lists.count.load());
    counter("presents", st::present_x.count.load());
    counter("fence_signals", st::fence_signals.count.load());
    counter("dstorage_requests", st::dstorage_requests.count.load());
    counter("dstorage_bytes", st::dstorage_bytes.count.load());
    counter("pipelines_alive", st::pipelines_alive.load());
    counter("compile_waits", st::compile_waits.count.load());
    counter("compile_wait_ms", st::compile_wait_ns.load() / 1000000);
    counter("title_textures_ready", st::title_textures_ready.load());
    counter("title_textures_waiting", st::title_textures_waiting.load());
    {
        st::NamedList& n = st::named_list();
        std::unique_lock lock(n.mutex, std::try_to_lock);
        if (lock)
            for (const st::Named& c : n.list) counter(c.name, c.value.load());
    }
    std::fprintf(f, "\n  },\n  \"sections\": {");
    first = true;
    {
        prof::SectionList& s = prof::sections();
        std::unique_lock lock(s.mutex, std::try_to_lock);
        if (lock)
            for (const prof::Section& x : s.list) {
                const std::uint64_t count = x.count.load();
                std::fprintf(f, "%s\n    ", first ? "" : ",");
                json_string(f, x.name);
                std::fprintf(f, ": {\"count\": %llu, \"total_ms\": %.1f, \"avg_us\": %.1f, \"max_ms\": %.2f}",
                             (unsigned long long)count, double(x.ns.load()) / 1e6,
                             count ? double(x.ns.load()) / 1e3 / double(count) : 0.0, double(x.max_ns.load()) / 1e6);
                first = false;
            }
    }
    std::fprintf(f, "\n  },\n  \"failures\": {");
    first = true;
    {
        st::Calls& c = st::calls();
        std::unique_lock lock(c.mutex, std::try_to_lock);
        if (lock)
            for (const auto& [method, m] : c.methods) {
                if (!m.failed && !m.unsupported) continue;
                std::fprintf(f, "%s\n    ", first ? "" : ",");
                json_string(f, method);
                std::fprintf(f, ": {\"calls\": %llu, \"failed\": %llu, \"unsupported\": %llu}",
                             (unsigned long long)m.calls, (unsigned long long)m.failed,
                             (unsigned long long)m.unsupported);
                first = false;
            }
    }
    std::fprintf(f, "\n  }\n}\n");
    std::fclose(f);
}

// Writes <capture dir>\<sub>\state.txt and summary.json; the folder, or empty without a capture dir.
inline std::string write_package(const char* sub, const char* reason) {
    const std::string base = capture_dir();
    if (base.empty()) return {};
    CreateDirectoryA(base.c_str(), nullptr);
    const std::string dir = base + "\\" + sub;
    CreateDirectoryA(dir.c_str(), nullptr);
    if (std::FILE* f = std::fopen((dir + "\\state.txt").c_str(), "w")) {
        std::fprintf(f, "%s\n\n", reason);
        write_state(f);
        std::fclose(f);
    }
    write_summary(dir + "\\summary.json", reason);
    return dir;
}

// Every thread's stack into a file (set by main.cpp: its thread walker is there).
inline void (*stacks_writer)(const std::string& path) = nullptr;

// Once per name: <capture dir>\<sub>\stacks.txt, then the package, on a thread of its own (the caller may hold a lock
// a reporter wants). For a moment worth seeing the threads at; with BOOTYTRAP_STOP_AT=<sub> the run then ends with
// exit 0x53544F50 ("STOP"), as BOOTYTRAP_STOP_AT=bvh does.
inline void write_stacks_package(const char* sub, const char* reason) {
    static std::mutex m;
    static std::vector<std::string> done;
    {
        std::lock_guard lock(m);
        if (std::find(done.begin(), done.end(), sub) != done.end()) return;
        done.push_back(sub);
    }
    struct Args {
        std::string sub, reason;
    };
    auto* args = new Args{sub, reason};
    const auto run = [](void* p) -> DWORD {
        auto* a = static_cast<Args*>(p);
        const std::string base = capture_dir();
        if (!base.empty()) {
            CreateDirectoryA(base.c_str(), nullptr);
            const std::string dir = base + "\\" + a->sub;
            CreateDirectoryA(dir.c_str(), nullptr);
            if (stacks_writer) stacks_writer(dir + "\\stacks.txt");
            write_package(a->sub.c_str(), a->reason.c_str());
        }
        if (const char* stop = std::getenv("BOOTYTRAP_STOP_AT"); stop && a->sub == stop) {
            BT_ERROR("run", "%s package written; ending the run (BOOTYTRAP_STOP_AT=%s)\n", a->sub.c_str(), stop);
            std::fflush(stdout);
            std::fflush(stderr);
            TerminateProcess(GetCurrentProcess(), 0x53544F50);
        }
        delete a;
        return 0;
    };
    if (HANDLE t = CreateThread(nullptr, 0, run, args, 0, nullptr)) CloseHandle(t);
    else delete args;
}

// summary.partial.json in the capture dir, for a run that ends without a package
inline void write_partial_summary() {
    const std::string base = capture_dir();
    if (base.empty()) return;
    CreateDirectoryA(base.c_str(), nullptr);
    write_summary(base + "\\summary.partial.json", "partial");
}

#endif  // _WIN32

}  // namespace bootytrap::run_report
