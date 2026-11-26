#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

namespace bootytrap {

// The console list's Wait32BitValueX/Wait64BitValueX: work after it runs once (*address & mask) compares true with
// the reference (`comparison` is a D3D12_COMPARISON_FUNC). The address is title CPU memory (a label)
struct LabelWait {
    std::uint64_t address = 0;
    std::uint64_t reference = 0;
    std::uint64_t mask = ~std::uint64_t(0);
    std::uint32_t comparison = 0;
    std::uint32_t bytes = 8;
};

inline bool label_compares(std::uint64_t value, std::uint32_t comparison, std::uint64_t reference) {
    switch (comparison) {
    case 1: return false;               // NEVER
    case 2: return value < reference;   // LESS
    case 3: return value == reference;  // EQUAL
    case 4: return value <= reference;  // LESS_EQUAL
    case 5: return value > reference;   // GREATER
    case 6: return value != reference;  // NOT_EQUAL
    case 7: return value >= reference;  // GREATER_EQUAL
    default: return true;               // ALWAYS, and anything else
    }
}

inline std::uint64_t label_value(const LabelWait& w) {
    return w.bytes == 4 ? *reinterpret_cast<const volatile std::uint32_t*>(w.address)
                        : *reinterpret_cast<const volatile std::uint64_t*>(w.address);
}

inline bool label_met(const LabelWait& w) {
    return !w.address || label_compares(label_value(w) & w.mask, w.comparison, w.reference & w.mask);
}

// DEBUG (BOOTYTRAP_LABEL_TRACE=1): per label address, the last write recorded into a list (value, caller), how often
// one was submitted (and on which queue) and written by the CPU, for the log line of a wait that is not met in time
struct LabelTrace {
    std::uint64_t recorded_value = 0, written_value = 0;
    const void* caller = nullptr;
    const void* queue = nullptr;
    unsigned recorded = 0, submitted = 0, written = 0;
};

inline bool label_trace_on() {
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_LABEL_TRACE");
        return v && v[0] == '1';
    }();
    return on;
}

inline std::mutex& label_trace_mutex() {
    static std::mutex m;
    return m;
}

inline std::unordered_map<std::uint64_t, LabelTrace>& label_traces() {
    static std::unordered_map<std::uint64_t, LabelTrace> t;
    return t;
}

inline void label_trace_recorded(std::uint64_t address, std::uint64_t value, const void* caller) {
    if (!label_trace_on()) return;
    std::lock_guard lock(label_trace_mutex());
    LabelTrace& t = label_traces()[address];
    t.recorded_value = value;
    t.caller = caller;
    ++t.recorded;
}

inline void label_trace_submitted(std::uint64_t address, const void* queue) {
    if (!label_trace_on()) return;
    std::lock_guard lock(label_trace_mutex());
    LabelTrace& t = label_traces()[address];
    t.queue = queue;
    ++t.submitted;
}

inline void label_trace_written(std::uint64_t address, std::uint64_t value) {
    if (!label_trace_on()) return;
    std::lock_guard lock(label_trace_mutex());
    LabelTrace& t = label_traces()[address];
    t.written_value = value;
    ++t.written;
}

inline std::string label_trace_describe(std::uint64_t address) {
    if (!label_trace_on()) return "label trace off (BOOTYTRAP_LABEL_TRACE=1)";
    std::lock_guard lock(label_trace_mutex());
    const auto it = label_traces().find(address);
    if (it == label_traces().end()) return "no write to it was ever recorded";
    const LabelTrace& t = it->second;
    char text[256];
    std::snprintf(text, sizeof(text), "writes recorded %u (last 0x%llx from %p), submitted %u (last on queue %p), "
                  "written by the CPU %u (last 0x%llx)", t.recorded, (unsigned long long)t.recorded_value, t.caller,
                  t.submitted, t.queue, t.written, (unsigned long long)t.written_value);
    return text;
}

}  // namespace bootytrap
