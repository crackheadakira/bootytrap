#pragma once

// DEBUG, uncommitted: where the bytes at an address came from. With BOOTYTRAP_FSPX_DUMP set, every DirectStorage request
// is recorded (file, offset, sizes, options, destination range, or the source address of a memory request), so the
// slot-67 dump can name the file and offset each native program was loaded from.

#include <windows.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace bootytrap::dstorage_trace {

struct Record {
    std::uintptr_t dest = 0, dest_end = 0;
    std::wstring file;            // empty for a memory request
    std::uint64_t offset = 0;     // file offset
    std::uint32_t source_size = 0;
    std::uint64_t options = 0;
    std::uintptr_t source = 0;    // a memory request's source address
};

struct State {
    std::mutex mutex;
    std::vector<Record> records;
};

inline State& state() {
    static State* s = new State;
    return *s;
}

inline bool on() {
    static const bool enabled = GetEnvironmentVariableW(L"BOOTYTRAP_FSPX_DUMP", nullptr, 0) > 0;
    return enabled;
}

inline void note(Record r) {
    if (!on()) return;
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (s.records.size() < (4u << 20)) s.records.push_back(std::move(r));
}

// The latest request whose destination holds `address`.
inline bool find(std::uintptr_t address, Record& out) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    for (auto it = s.records.rbegin(); it != s.records.rend(); ++it)
        if (it->dest <= address && address < it->dest_end) {
            out = *it;
            return true;
        }
    return false;
}

}  // namespace bootytrap::dstorage_trace
