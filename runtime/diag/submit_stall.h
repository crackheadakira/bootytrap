// DEBUG (BOOTYTRAP_SUBMIT_STALL=1): a stall watch per submission, for runs without GPU markers, whose per-list
// bookkeeping hides the markers-off hang (sp476/sp477). A submission whose semaphore waits are met and that is the
// oldest unfinished one of its queue, still not done after SUBMIT_STALL_MS, is logged once with the stall watch's
// words ("has not finished, at command"), on which run-game.sh dumps the waves with umr before the kernel's reset.
// The submitting thread only appends a record; a thread of its own polls the timelines.
#pragma once
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/switches.h"
#include "diag/gpu_markers.h"
#include "os/thread.h"

namespace bootytrap::submit_stall {

using Clock = std::chrono::steady_clock;

// A dispatch recorded into the command buffer being built on this thread: its pipeline and user SGPRs, to match a
// stalled wave's SGPRs from umr to it
struct Recorded {
    std::uintptr_t pipeline = 0;
    std::array<std::uint32_t, 32> s{};
};
inline thread_local std::vector<Recorded> t_recorded;

struct Entry {
    const void* queue = nullptr;
    VkSemaphore progress = VK_NULL_HANDLE;
    std::uint64_t value = 0;
    std::vector<std::pair<VkSemaphore, std::uint64_t>> waits;
    Clock::time_point submitted{};
    Clock::time_point running_since{};  // when it was first seen with its waits met and nothing older on its queue
    bool running = false;
    std::vector<Recorded> dispatches;
};

inline std::mutex mutex;
inline std::deque<Entry> pending;
inline VkDevice device = VK_NULL_HANDLE;
inline PFN_vkGetSemaphoreCounterValue counter = nullptr;

inline bool on() {
    static const bool value = sw::get(sw::SUBMIT_STALL);
    return value;
}

inline void dispatched(std::uintptr_t pipeline, const std::uint32_t* sgprs) {
    if (!on()) return;
    Recorded r{pipeline};
    std::copy(sgprs, sgprs + 32, r.s.begin());
    t_recorded.push_back(r);
}

// The stalled submissions' dispatches, in recording order, into <CAPTURE_DIR>/submit-stall.txt; their pipelines in
// the log. mutex held.
inline void write_report(const Entry& stuck) {
    std::map<std::uintptr_t, unsigned> uses;
    for (const Recorded& d : stuck.dispatches) ++uses[d.pipeline];
    for (const auto& [pipeline, count] : uses)
        BT_WARN("submit stall", "  %u x %p %s\n", count, reinterpret_cast<void*>(pipeline),
                gpu_markers::pipeline_name(pipeline).c_str());
    if (!sw::is_set(sw::CAPTURE_DIR)) return;
    const std::string path = sw::get(sw::CAPTURE_DIR) + bootytrap::log::kSeparator + "submit-stall.txt";
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return;
    for (const Entry& e : pending) {
        if (!e.running) continue;
        std::fprintf(f, "queue %p submission %llu%s, %zu dispatches\n", e.queue, (unsigned long long)e.value,
                     &e == &stuck ? " (reported)" : "", e.dispatches.size());
        for (std::size_t i = 0; i < e.dispatches.size(); ++i) {
            const Recorded& d = e.dispatches[i];
            std::fprintf(f, "  %zu %p %s\n   ", i, reinterpret_cast<void*>(d.pipeline),
                         gpu_markers::pipeline_name(d.pipeline).c_str());
            for (std::size_t k = 0; k < d.s.size(); ++k) std::fprintf(f, " %08x", d.s[k]);
            std::fprintf(f, "\n");
        }
    }
    std::fclose(f);
    BT_WARN("submit stall", "dispatches with their user SGPRs in %s\n", path.c_str());
}

inline void watch() {
    const auto limit = std::chrono::milliseconds(std::max<std::uint64_t>(100, sw::get(sw::SUBMIT_STALL_MS)));
    std::size_t most = 0;
    auto period = Clock::now();
    bool reported = false;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto now = Clock::now();
        std::lock_guard lock(mutex);
        std::vector<VkSemaphore> seen;  // queues with an older unfinished submission
        for (auto it = pending.begin(); it != pending.end();) {
            std::uint64_t done = 0;
            if (counter(device, it->progress, &done) != VK_SUCCESS) return;  // device lost
            if (done >= it->value) {
                it = pending.erase(it);
                continue;
            }
            const bool oldest = std::find(seen.begin(), seen.end(), it->progress) == seen.end();
            seen.push_back(it->progress);
            bool met = oldest;
            for (const auto& [semaphore, value] : it->waits) {
                if (!met) break;
                std::uint64_t at = 0;
                met = counter(device, semaphore, &at) == VK_SUCCESS && at >= value;
            }
            if (met && !it->running) {
                it->running = true;
                it->running_since = now;
            }
            if (it->running && !reported && now - it->running_since >= limit) {
                reported = true;
                BT_WARN("submit stall",
                        "queue %p submission %llu has not finished, at command 0 of 0 (%lld ms with its %zu waits met, "
                        "%lld ms since it was submitted, %zu submissions in flight)\n",
                        it->queue, (unsigned long long)it->value,
                        (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - it->running_since).count(),
                        it->waits.size(),
                        (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - it->submitted).count(),
                        pending.size());
                write_report(*it);
            }
            ++it;
        }
        most = std::max(most, pending.size());
        if (now - period >= std::chrono::seconds(10)) {
            BT_INFO("submit stall", "up to %zu submissions in flight in the last 10 s\n", most);
            most = 0;
            period = now;
        }
    }
}

// After a successful vkQueueSubmit: `progress` reaches `value` when it is done
inline void note(VkDevice dev, PFN_vkGetSemaphoreCounterValue get, const void* queue, VkSemaphore progress,
                 std::uint64_t value, std::span<const VkSemaphore> waits, std::span<const std::uint64_t> values) {
    if (!on() || !progress || !get) return;
    Entry entry{queue, progress, value, {}, Clock::now()};
    entry.dispatches.swap(t_recorded);
    t_recorded.clear();
    for (std::size_t i = 0; i < waits.size() && i < values.size(); ++i) entry.waits.emplace_back(waits[i], values[i]);
    std::lock_guard lock(mutex);
    if (!counter) {
        device = dev;
        counter = get;
        std::thread(rt::os::named("bt-submit-stall", watch)).detach();
        BT_INFO("submit stall", "on: a submission running %llu ms is reported\n",
                (unsigned long long)sw::get(sw::SUBMIT_STALL_MS));
    }
    pending.push_back(std::move(entry));
}

}  // namespace bootytrap::submit_stall
