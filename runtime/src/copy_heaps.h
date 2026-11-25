#pragma once

// DEBUG: BOOTYTRAP_COPY_HEAPS=1 sorts the title memory copied for the GPU on each submit (the arena copies of
// sync_title_arena, the window's mirror pages) by the game's heap it lies in, and logs the totals every 5 s.
// game_scarlett_master.exe 1.0.2.1: FUN_141e1cf60 stores nine heaps as {base, size} at DAT_1471c13a8 and two
// reservations at DAT_1471bf970 / DAT_1471bf978 of DAT_1471bf980 bytes each.

#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "log.h"

namespace bootytrap::copy_heaps {

constexpr std::uint32_t kHeapTableRva = 0x71c13a8;
constexpr std::uint32_t kReserveARva = 0x71bf970;
constexpr std::uint32_t kReserveBRva = 0x71bf978;
constexpr std::uint32_t kReserveSizeRva = 0x71bf980;
constexpr int kHeaps = 9;
constexpr int kRegions = kHeaps + 3;  // + reservation A, reservation B, elsewhere

enum Kind { kArena, kMirrorChecked, kMirrorCopied, kKinds };

struct Region {
    std::uint64_t base = 0;
    std::uint64_t size = 0;
};

struct State {
    std::mutex mutex;
    const std::uint8_t* image = nullptr;
    std::uint64_t bytes[kRegions][kKinds] = {};
    std::uint64_t executes = 0;
    std::uint64_t last_report = 0;
};

inline bool on() {
    static const bool enabled = [] {
        const char* v = std::getenv("BOOTYTRAP_COPY_HEAPS");
        return v && v[0] == '1';
    }();
    return enabled;
}

inline State& state() {
    static State s;
    return s;
}

inline void set_image_base(const std::uint8_t* base) {
    if (on()) state().image = base;
}

inline std::uint64_t read_u64(const std::uint8_t* at) {
    std::uint64_t v = 0;
    std::memcpy(&v, at, sizeof(v));
    return v;
}

inline void regions(const State& s, Region (&out)[kRegions]) {
    for (int i = 0; i < kHeaps; ++i) {
        out[i].base = read_u64(s.image + kHeapTableRva + i * 16);
        out[i].size = read_u64(s.image + kHeapTableRva + i * 16 + 8);
    }
    const std::uint64_t reserve = read_u64(s.image + kReserveSizeRva);
    out[kHeaps] = {read_u64(s.image + kReserveARva), reserve};
    out[kHeaps + 1] = {read_u64(s.image + kReserveBRva), reserve};
    out[kHeaps + 2] = {};
}

inline int classify(const Region (&r)[kRegions], std::uint64_t va) {
    for (int i = 0; i < kRegions - 1; ++i)
        if (r[i].size && va >= r[i].base && va < r[i].base + r[i].size) return i;
    return kRegions - 1;
}

inline void report_locked(State& s, const Region (&r)[kRegions], std::uint64_t now) {
    const double seconds = double(now - s.last_report) / 1000.0;
    const double mib = 1.0 / double(1 << 20);
    BT_INFO("copy-heaps", "%.1f s, %llu executes: title memory copied for the GPU, MiB (per execute)\n", seconds,
            static_cast<unsigned long long>(s.executes));
    const double per = s.executes ? 1.0 / double(s.executes) : 0.0;
    for (int i = 0; i < kRegions; ++i) {
        const std::uint64_t* b = s.bytes[i];
        if (!b[kArena] && !b[kMirrorChecked]) continue;
        char name[48];
        if (i < kHeaps) std::snprintf(name, sizeof(name), "heap %d", i);
        else if (i == kHeaps) std::snprintf(name, sizeof(name), "reservation A");
        else if (i == kHeaps + 1) std::snprintf(name, sizeof(name), "reservation B");
        else std::snprintf(name, sizeof(name), "elsewhere");
        BT_INFO("copy-heaps", "  %-13s [0x%llx +0x%llx]: arena %.1f (%.2f), mirror pages read %.1f (%.2f), "
                "copied %.1f (%.2f)\n", name, static_cast<unsigned long long>(r[i].base),
                static_cast<unsigned long long>(r[i].size), double(b[kArena]) * mib, double(b[kArena]) * mib * per,
                double(b[kMirrorChecked]) * mib, double(b[kMirrorChecked]) * mib * per,
                double(b[kMirrorCopied]) * mib, double(b[kMirrorCopied]) * mib * per);
    }
    std::memset(s.bytes, 0, sizeof(s.bytes));
    s.executes = 0;
    s.last_report = now;
}

inline void maybe_report_locked(State& s, const Region (&r)[kRegions]) {
    const std::uint64_t now = GetTickCount64();
    if (!s.last_report) s.last_report = now;
    if (now - s.last_report >= 5000) report_locked(s, r, now);
}

inline void note(Kind kind, std::uint64_t va, std::uint64_t bytes) {
    if (!on()) return;
    State& s = state();
    if (!s.image) return;
    std::lock_guard lock(s.mutex);
    Region r[kRegions];
    regions(s, r);
    s.bytes[classify(r, va)][kind] += bytes;
    maybe_report_locked(s, r);
}

inline void note_execute() {
    if (!on()) return;
    State& s = state();
    if (!s.image) return;
    std::lock_guard lock(s.mutex);
    ++s.executes;
    Region r[kRegions];
    regions(s, r);
    maybe_report_locked(s, r);
}

}  // namespace bootytrap::copy_heaps
