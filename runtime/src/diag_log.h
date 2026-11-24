#pragma once

// The diagnostic run's log (LEONIDA_DIAG_DIR): one file, diag.log, that the game-flow and graphics probes write to.
// LEONIDA_DIAG_FRAMES lists the presented-frame numbers whose command lists are logged call by call and whose render
// targets are dumped (default 300,600,900). Off unless LEONIDA_DIAG_DIR is set.

#include "overlay_stats.h"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

struct _GUID;

namespace leonida::diag {

struct State {
    bool on = false;
    std::string dir;
    std::vector<std::uint64_t> frames;
    std::FILE* file = nullptr;
    std::mutex mutex;
};

inline State& state() {
    static State* s = [] {
        auto* st = new State;
        if (const char* dir = std::getenv("LEONIDA_DIAG_DIR"); dir && *dir) {
            st->dir = dir;
            st->file = std::fopen((st->dir + "\\diag.log").c_str(), "w");
            st->on = st->file != nullptr;
            const char* frames = std::getenv("LEONIDA_DIAG_FRAMES");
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
    std::fprintf(s.file, "[f%llu] ", static_cast<unsigned long long>(frame()));
    va_list args;
    va_start(args, format);
    std::vfprintf(s.file, format, args);
    va_end(args);
    std::fputc('\n', s.file);
    std::fflush(s.file);
}

inline std::string path(const std::string& name) { return state().dir + "\\" + name; }

// src/diag_flow.cpp
void install_bink_hooks(std::uint8_t* image_base);
void* wrap_api(const ::_GUID& class_id, void* inner);
void note_open(const wchar_t* path, const void* caller);
void note_file(const char* api, const wchar_t* path, unsigned long error, const void* caller);

}  // namespace leonida::diag
