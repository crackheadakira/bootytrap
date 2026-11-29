#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>

#include "log.h"

#ifdef _WIN32
#include <windows.h>
#endif

namespace bootytrap {

// The console's labels: words of title CPU memory that its queues write and wait on (fork/join between the graphics
// and async compute queues, written with the frame counter; docs/d3d12_vulkan.md section 4.4, "Console labels"). Each
// label has a timeline semaphore (VulkanContext::label_semaphore): a write signals it from the submission it is in, a
// wait is a GPU wait on it, held on the CPU like a D3D12 fence wait until a write that meets it has been submitted.

// The console list's Wait32BitValueX/Wait64BitValueX: work after it runs once (*address & mask) compares true with
// the reference (`comparison` is a D3D12_COMPARISON_FUNC). The address is title CPU memory (a label)
struct LabelWait {
    std::uint64_t address = 0;
    std::uint64_t reference = 0;
    std::uint64_t mask = ~std::uint64_t(0);
    std::uint32_t comparison = 0;
    std::uint32_t bytes = 8;
};

// The console list's Write32BitValueX/Write64BitValueX: `value` (`bytes` 4 or 8) at `address` once the GPU has done the
// list's work before it. A timestamp write stores the CPU's QueryPerformanceCounter then, the title's clock.
struct LabelWrite {
    std::uint64_t address = 0;
    std::uint64_t value = 0;
    std::uint32_t bytes = 8;
    bool timestamp = false;
};

constexpr std::uint32_t kLabelGreaterEqual = 7, kLabelAlways = 8;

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

// A wait a timeline semaphore can stand for: GREATER_EQUAL on the whole word. The title's waits all are (runs d1-d7);
// others are held until title memory meets them.
inline bool label_wait_on_semaphore(const LabelWait& w) {
    const std::uint64_t word = w.bytes == 4 ? 0xffffffffull : ~std::uint64_t(0);
    return w.comparison == kLabelGreaterEqual && (w.mask & word) == word;
}

// DEBUG (BOOTYTRAP_LABEL_TRACE=1): per label address, the last write recorded into a list (value, caller), how often
// one was submitted (and on which queue) and written by the CPU, for the state report of a held wait
struct LabelTrace {
    std::uint64_t recorded_value = 0, written_value = 0;
    const void* caller = nullptr;
    const void* queue = nullptr;
    unsigned recorded = 0, submitted = 0, written = 0;
    unsigned list = 0, list_type = 0;  // the console list the last write was recorded in, and its type
    unsigned thread = 0;                // the OS thread that recorded it
    long long at_ms = 0;                // when (label_trace_ms)
};

inline long long label_trace_ms() {
    static const auto start = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
}

// BOOTYTRAP_LABEL_TRACE=1: every list's label writes as it closes and executes, and the held batches; =held only the
// held batches and the label records, which cost little (sp220: the per-list lines, ~100 a second, changed timing
// enough for the game to crash in its own threading in the menus)
inline bool label_trace_on() {
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_LABEL_TRACE");
        return v && (v[0] == '1' || std::string_view(v) == "held");
    }();
    return on;
}
inline bool label_trace_lists() {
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

inline void label_trace_recorded(std::uint64_t address, std::uint64_t value, const void* caller, unsigned list,
                                 unsigned list_type, unsigned thread) {
    if (!label_trace_on()) return;
    std::lock_guard lock(label_trace_mutex());
    LabelTrace& t = label_traces()[address];
    t.recorded_value = value;
    t.caller = caller;
    t.list = list;
    t.list_type = list_type;
    t.thread = thread;
    t.at_ms = label_trace_ms();
    ++t.recorded;
}

// Label addresses a held operation waits for: their writes are logged as they are submitted
inline std::unordered_map<std::uint64_t, unsigned>& label_trace_awaited() {
    static std::unordered_map<std::uint64_t, unsigned> a;
    return a;
}
inline void label_trace_await(std::uint64_t address, bool on) {
    if (!label_trace_on()) return;
    std::lock_guard lock(label_trace_mutex());
    auto& a = label_trace_awaited();
    if (on) ++a[address];
    else if (auto it = a.find(address); it != a.end() && !--it->second) a.erase(it);
}

inline void label_trace_submitted(std::uint64_t address, const void* queue) {
    if (!label_trace_on()) return;
    std::lock_guard lock(label_trace_mutex());
    LabelTrace& t = label_traces()[address];
    t.queue = queue;
    ++t.submitted;
    if (label_trace_awaited().count(address))
        BT_INFO("label trace", "awaited label 0x%llx written (0x%llx) by a list submitted on queue %p at %lld ms\n",
                (unsigned long long)address, (unsigned long long)t.recorded_value, queue, label_trace_ms());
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
    char text[320];
    std::snprintf(text, sizeof(text), "writes recorded %u (last 0x%llx from %p in list %u, type %u, thread %u, at %lld "
                  "ms; now %lld ms), submitted %u (last on queue %p), written by the CPU %u (last 0x%llx)", t.recorded,
                  (unsigned long long)t.recorded_value, t.caller, t.list, t.list_type, t.thread, t.at_ms,
                  label_trace_ms(), t.submitted, t.queue, t.written, (unsigned long long)t.written_value);
    return text;
}

// Stores a write in title memory, for the title's CPU and for waits that are not on a semaphore
inline void label_write_memory(const LabelWrite& w) {
    std::uint64_t value = w.value;
    if (w.timestamp) {
#ifdef _WIN32
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        value = static_cast<std::uint64_t>(now.QuadPart);
#else
        value = std::uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
    }
    if (w.bytes == 4) *reinterpret_cast<volatile std::uint32_t*>(w.address) = static_cast<std::uint32_t>(value);
    else *reinterpret_cast<volatile std::uint64_t*>(w.address) = value;
    if (!w.timestamp) label_trace_written(w.address, value);
}

}  // namespace bootytrap
