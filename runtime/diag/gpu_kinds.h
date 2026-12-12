// GPU time by kind of work, for the performance overlay's frame columns and GPU rows (diag/perf_overlay.cpp): a
// timestamp wherever the kind changes inside a command buffer (replay_emit.h), read when the buffer is recycled
// (vulkan_queue_submit.h), the time between two of them going to the kind that ran there. Runs of one kind cost two
// timestamps however many commands they hold. On while the performance overlay is (BOOTYTRAP_PERF_OVERLAY).
//
// The totals are summed over every queue, so with queues overlapping on the GPU they can pass wall time; the overlay
// uses them for the shares of each kind and the GPU's own busy figure for how much of a frame was work.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <string>
#include <vector>

#include "core/switches.h"

namespace bootytrap::gpu_kinds {

enum Kind : std::uint8_t { compute, ray_tracing, raster, other, kCount, kNone = 0xff };

// nanoseconds per kind over the run (all queues)
inline std::atomic<std::int64_t> ns[kCount]{};

// Whether the performance overlay's numbers are collected now: set every present (vulkan_present.h), on with
// BOOTYTRAP_PERF_STATS (the default) or while the overlay is drawn
inline std::atomic<bool> active{false};

inline bool on() { return active.load(std::memory_order_relaxed); }

// A compute shader's kind from its names (the FSPX program's label, or a bvh/ builder entry): ray tracing when it
// traces rays or builds acceleration structures
inline Kind classify(const std::string& name, const std::string& label) {
    std::string n = name + "|" + label;
    std::transform(n.begin(), n.end(), n.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    for (const char* token : {"bvh", "trace", "raytrac", "raybinning", "rtdirectional", "rtshadow", "light_probes",
                              "screenprobes"})
        if (n.find(token) != std::string::npos) return ray_tracing;
    return compute;
}

// The command buffer this thread records: its query pool and each timestamp's kind
struct Times {
    PFN_vkCmdWriteTimestamp write = nullptr;
    VkQueryPool pool = VK_NULL_HANDLE;
    std::uint32_t capacity = 0;
    std::vector<std::uint8_t> kinds;  // the kind that runs from each timestamp to the next (kNone after the last)
    std::uint8_t current = kNone;
};
inline thread_local Times* times = nullptr;

// Before a command of kind `k`: a timestamp where the kind changes
inline void mark(VkCommandBuffer cb, std::uint8_t k) {
    Times* t = times;
    if (!t || k == t->current || t->kinds.size() + 1 >= t->capacity) return;
    t->write(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, t->pool, std::uint32_t(t->kinds.size()));
    t->kinds.push_back(k);
    t->current = k;
}

// After the buffer's last command
inline void finish(VkCommandBuffer cb, Times& t) {
    if (t.kinds.empty()) return;
    t.write(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, t.pool, std::uint32_t(t.kinds.size()));
    t.kinds.push_back(kNone);
}

// The finished buffer's timestamps (one per kinds entry) into the totals
inline void note(const Times& t, const std::vector<std::uint64_t>& ticks, double ns_per_tick) {
    std::int64_t add[kCount]{};
    for (std::size_t i = 0; i + 1 < ticks.size() && i + 1 < t.kinds.size(); ++i) {
        if (t.kinds[i] >= kCount || ticks[i + 1] < ticks[i]) continue;
        add[t.kinds[i]] += std::int64_t(double(ticks[i + 1] - ticks[i]) * ns_per_tick);
    }
    for (int k = 0; k < kCount; ++k)
        if (add[k]) ns[k].fetch_add(add[k], std::memory_order_relaxed);
}

}  // namespace bootytrap::gpu_kinds
