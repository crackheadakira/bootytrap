#pragma once

// The diagnostic run's log (BOOTYTRAP_DIAG_DIR): one file, diag.log, that the game-flow and graphics probes write to.
// BOOTYTRAP_DIAG_FRAMES lists the presented-frame numbers whose command lists are logged call by call and whose render
// targets are dumped (default 300,600,900). Off unless BOOTYTRAP_DIAG_DIR is set.
// A capture (begin_capture, the F11 key in the Xbox present path) does the same for the next two frames at any time:
// into <BOOTYTRAP_CAPTURE_DIR>\cap-<frame>, with its own diag.log, closed again once their dumps are written.

#include "overlay_stats.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

struct _GUID;

namespace bootytrap::diag {

struct State {
    bool on = false;
    std::string dir;
    std::vector<std::uint64_t> frames;
    std::FILE* file = nullptr;
    std::mutex mutex;
    std::string capture_root;     // BOOTYTRAP_CAPTURE_DIR
    std::uint64_t capture_end = 0;  // the frame a capture closes at, 0 when none is open
};

inline State& state() {
    static State* s = [] {
        auto* st = new State;
        if (const char* root = std::getenv("BOOTYTRAP_CAPTURE_DIR"); root && *root) st->capture_root = root;
        if (const char* dir = std::getenv("BOOTYTRAP_DIAG_DIR"); dir && *dir) {
            st->dir = dir;
            st->file = std::fopen((st->dir + "\\diag.log").c_str(), "w");
            st->on = st->file != nullptr;
            const char* frames = std::getenv("BOOTYTRAP_DIAG_FRAMES");
            std::string list = frames && *frames ? frames : "300,600,900";
            for (std::size_t at = 0; at < list.size();) {
                const std::size_t comma = list.find(',', at);
                st->frames.push_back(std::strtoull(list.substr(at, comma - at).c_str(), nullptr, 10));
                at = comma == std::string::npos ? list.size() : comma + 1;
            }
        }
        return st;
    }();
    return *s;
}

inline bool on() { return state().on; }

// Frames presented so far: the frame whose lists are being recorded now.
inline std::uint64_t frame() { return stats::present_x.count.load(std::memory_order_relaxed); }

inline bool selected(std::uint64_t f) {
    for (const std::uint64_t s : state().frames)
        if (s == f) return true;
    return false;
}

// Whether the lists recorded now belong to a selected frame.
inline bool frame_active() { return on() && selected(frame()); }

inline void log(const char* format, ...) {
    State& s = state();
    if (!s.on) return;
    std::lock_guard lock(s.mutex);
    if (!s.file) return;
    std::fprintf(s.file, "[f%llu] ", static_cast<unsigned long long>(frame()));
    va_list args;
    va_start(args, format);
    std::vfprintf(s.file, format, args);
    va_end(args);
    std::fputc('\n', s.file);
    std::fflush(s.file);
}

inline std::string path(const std::string& name) { return state().dir + "\\" + name; }

// Captures frames `first` and `first + 1`: in a diagnostic run they join its selected frames, otherwise a new capture
// folder is opened. False when neither can be done (no BOOTYTRAP_CAPTURE_DIR, or a capture still open).
inline bool begin_capture(std::uint64_t first) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (s.on && !s.capture_end) {
        s.frames.push_back(first);
        s.frames.push_back(first + 1);
        return true;
    }
    if (s.on || s.capture_root.empty()) return false;
    s.dir = s.capture_root + "\\cap-" + std::to_string(first);
    std::error_code error;
    std::filesystem::create_directories(s.dir, error);
    s.file = std::fopen((s.dir + "\\diag.log").c_str(), "w");
    if (!s.file) return false;
    // BOOTYTRAP_CAPTURE_FRAMES=1: one frame (a capture with step inputs needs the memory, sp326)
    static const bool one = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_FRAMES");
        return v && *v == '1';
    }();
    s.frames = one ? std::vector<std::uint64_t>{first} : std::vector<std::uint64_t>{first, first + 1};
    s.capture_end = first + (one ? 5 : 6);  // the dumps of a selected frame are read back three frames later
    s.on = true;
    return true;
}

// Closes an open capture once its frames are past and no dump is still being written (`dumps_pending`). True when
// this call closed it.
inline bool end_capture_if_done(bool dumps_pending) {
    State& s = state();
    if (!s.capture_end || frame() < s.capture_end || dumps_pending) return false;
    std::lock_guard lock(s.mutex);
    if (!s.capture_end) return false;
    s.on = false;
    if (s.file) std::fclose(s.file);
    s.file = nullptr;
    s.frames.clear();
    s.capture_end = 0;
    return true;
}

// src/diag_flow.cpp
void install_bink_hooks(std::uint8_t* image_base);
// DEBUG (crash A, BOOTYTRAP_BVH_OVERLAP=1): XboxBvhBuilder's build, prebuild and rehydrate imports wrapped; each
// rehydrate Source checked against what builds recorded on the same list just before wrote (Dest, scratch)
void install_bvh_overlap_hooks(std::uint8_t* image_base);
void* wrap_api(const ::_GUID& class_id, void* inner);
void note_open(const wchar_t* path, const void* caller);
void note_file(const char* api, const wchar_t* path, unsigned long error, const void* caller);

}  // namespace bootytrap::diag
