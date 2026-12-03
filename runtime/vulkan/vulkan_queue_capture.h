// VulkanQueue diagnostics: the run report, GPU timing and the dispatch probe and capture switches.
#pragma once

#include "vulkan/vulkan_queue.h"
#include "core/log.h"
#include "core/switches.h"
#include "core/overlay_stats.h"
#include "core/run_report.h"
#include "diag/gpu_markers.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace bootytrap {

inline void VulkanQueue::report(std::FILE* f) {
    std::unique_lock state(state_mutex_, std::defer_lock);
    for (int i = 0; i < 20 && !state.try_lock(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    static const char* const queue_kinds[] = {"direct", "compute", "copy"};
    std::fprintf(f, "queue %p (%s, VkQueue %p, family %u): device lost %d, completed ticket %llu%s\n",
                 static_cast<void*>(this), queue_kinds[std::min(2, int(kind_))], static_cast<void*>(queue_), family_,
                 int(context_.is_device_lost()), (unsigned long long)completed(),
                 state.owns_lock() ? "" : "; its state lock is held by another thread for over 200 ms");
    if (!state.owns_lock()) return;
    std::fprintf(f, "  submitted ticket %llu, %zu held operation(s), %zu pending wait(s) for the next call\n",
                 (unsigned long long)submitted_, held_.size(), waits_.size());
    const auto now = std::chrono::steady_clock::now();
    std::size_t i = 0;
    for (const Deferred& op : held_) {
        if (i++ >= 32) {
            std::fprintf(f, "  ... %zu more\n", held_.size() - 32);
            break;
        }
        static const char* const kinds[] = {"batch", "signal", "marker"};
        std::fprintf(f, "  held %zu: %s, seq %llu, %zu list(s), held %lld ms", i - 1,
                     kinds[static_cast<int>(op.kind)], (unsigned long long)op.seq, op.lists.size(),
                     op.held_at.time_since_epoch().count()
                         ? (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - op.held_at).count()
                         : -1ll);
        if (op.kind == Deferred::Kind::signal)
            std::fprintf(f, ", signals %p to %llu", static_cast<void*>(op.fence), (unsigned long long)op.value);
        std::fprintf(f, "\n");
        if (!op.compiles.empty()) {
            std::size_t pending = 0;
            std::string names;
            for (const auto& d : op.compiles)
                if (!d->is_done()) {
                    if (pending++ < 8) names += " " + d->name;
                }
            std::fprintf(f, "    waits for %zu of %zu pipeline compile(s):%s (compile pool: %lld queued, %lld for held "
                         "batches)\n", pending, op.compiles.size(), names.c_str(),
                         (long long)stats::compile_queued.load(), (long long)stats::compile_queued_urgent.load());
        }
        if (op.label_wait) {
            const LabelWait& w = *op.label_wait;
            std::fprintf(f, "    label wait 0x%llx (%u bytes) func %u reference 0x%llx: value now 0x%llx, %s; ",
                         (unsigned long long)w.address, w.bytes, w.comparison, (unsigned long long)w.reference,
                         (unsigned long long)label_value(w), label_met(w) ? "MET" : "not met");
            if (op.label_semaphore)
                std::fprintf(f, "semaphore %p, highest write submitted 0x%llx\n", static_cast<void*>(op.label_semaphore),
                             (unsigned long long)context_.holds().signaled_value(op.label_semaphore));
            else
                std::fprintf(f, "no semaphore (waits for title memory)\n");
            std::fprintf(f, "    %s\n", label_trace_describe(w.address).c_str());
        }
        for (std::size_t k = 0; k < op.waits.size(); ++k)
            std::fprintf(f, "    fence wait %p >= %llu: highest submitted Signal %llu%s\n",
                         static_cast<void*>(op.waits[k]), (unsigned long long)op.wait_values[k],
                         (unsigned long long)context_.holds().signaled_value(op.waits[k]),
                         context_.holds().pending(op.waits[k], op.wait_values[k]) ? " (PENDING)" : "");
    }
}

inline void VulkanQueue::report_labels() {
    LabelStats& st = label_stats_;
    const auto now = std::chrono::steady_clock::now();
    if (!st.held || now - st.last_report < std::chrono::seconds(5)) return;
    BT_INFO("d3d12", "queue %p label waits: %llu met when reached, %llu GPU waits, %llu held (%llu released), held "
            "%.1f ms in all, %.2f ms at most\n", static_cast<void*>(this), (unsigned long long)st.met,
            (unsigned long long)st.gpu_waits, (unsigned long long)st.held, (unsigned long long)st.released,
            st.hold_ms, st.max_hold_ms);
    st = {};
    st.last_report = now;
}

inline const VulkanQueue::CaptureSpec& VulkanQueue::capture_spec() {
    static const CaptureSpec spec = [] {
        CaptureSpec c;
        c.prefix = sw::get(sw::CAPTURE_DISPATCH);
        if (const auto at = c.prefix.find('@'); at != std::string::npos) {
            c.occurrence = std::max<std::uint64_t>(1, std::strtoull(c.prefix.c_str() + at + 1, nullptr, 10));
            c.prefix.resize(at);
        }
        return c;
    }();
    return spec;
}

inline bool VulkanQueue::probes_pipeline(std::uintptr_t pipeline) {
    const std::string& prefix = sw::get(sw::PROBE_DISPATCH);
    if (prefix.empty() || !gpu_markers::probe_inputs) return false;
    if (gpu_markers::pipeline_name(pipeline).rfind(prefix, 0) != 0) return false;
    // BOOTYTRAP_PROBE_ALL=1: every such dispatch, not only the first 32
    static const bool all = sw::get(sw::PROBE_ALL);
    static std::atomic<unsigned> seen{0};
    return all || seen.fetch_add(1, std::memory_order_relaxed) < 32;
}

inline void VulkanQueue::serve_capture() {
    if (!sw::get(sw::CAPTURE_SERVE) || !sw::is_set(sw::CAPTURE_DIR) || !gpu_markers::save_pages) return;
    const std::string dir = sw::get(sw::CAPTURE_DIR) + "\\dispatch-capture";
    const std::string need = dir + "\\need.txt";
    BT_WARN("capture", "serving pages to the replay: %s\n", need.c_str());
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        std::FILE* f = std::fopen(need.c_str(), "r");
        if (!f) continue;
        std::vector<std::uint64_t> pages;
        std::vector<std::uint32_t> images;
        char word[64];
        while (std::fscanf(f, "%63s", word) == 1) {
            if (std::strcmp(word, "image") == 0) {
                unsigned value = 0;
                if (std::fscanf(f, "%x", &value) == 1) images.push_back(value);
            } else {
                pages.push_back(std::strtoull(word, nullptr, 16) & ~0xffffull);
            }
        }
        std::fclose(f);
        if (pages.empty() && images.empty()) {
            std::remove(need.c_str());
            return;
        }
        if (!pages.empty()) gpu_markers::save_pages(dir, pages);
        if (!images.empty() && gpu_markers::serve_images) gpu_markers::serve_images(dir, images);
        BT_WARN("capture", "%zu page(s) and %zu image(s) saved for the replay\n", pages.size(), images.size());
        std::remove(need.c_str());
    }
}

[[noreturn]] inline void VulkanQueue::capture_and_stop(const Dispatch& d) {
    gpu_markers::dispatch_capture_open.store(true);
    const std::string name = gpu_markers::pipeline_name(d.pipeline);
    BT_WARN("capture", "dispatch %s (%u x %u x %u), recorded from the title's call at %p: waiting for the queue\n",
            name.c_str(), d.x, d.y, d.z, d.call_site);
    VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    info.semaphoreCount = 1;
    info.pSemaphores = &progress_;
    info.pValues = &submitted_;
    const VkResult waited = context_.vk.vkWaitSemaphores(context_.device(), &info, 30'000'000'000ull);
    std::array<std::uint32_t, 35> data{};
    std::copy(d.user_data.begin(), d.user_data.end(), data.begin());
    data[32] = d.x;
    data[33] = d.y;
    data[34] = d.z;
    if (gpu_markers::probe_inputs) gpu_markers::probe_inputs(data, d.pipeline);
    // BOOTYTRAP_CAPTURE_LIGHT=1: the probe's log lines only, no page files
    if (gpu_markers::dump_inputs && !sw::get(sw::CAPTURE_LIGHT)) {
        gpu_markers::dump_folder = "dispatch-capture";
        gpu_markers::dump_inputs(data, d.pipeline);
    }
    char reason[256];
    std::snprintf(reason, sizeof(reason), "dispatch %s captured before it ran (queue wait %d); title call site %p",
                  name.c_str(), int(waited), d.call_site);
    run_report::write_package("dispatch-capture", reason);
    serve_capture();
    BT_ERROR("capture", "%s; ending the run (BOOTYTRAP_CAPTURE_DISPATCH)\n", reason);
    std::fflush(stdout);
    std::fflush(stderr);
#ifdef _WIN32
    TerminateProcess(GetCurrentProcess(), 0x53544F50);
#endif
    std::abort();
}

inline bool VulkanQueue::gpu_time_on() {
    static const bool on = [] {
        const std::string& v = sw::get(sw::GPU_TIME);
        return v.starts_with('1') || v == "draws" || v == "timeline";
    }();
    return on;
}

inline void VulkanQueue::read_timing(CommandSlot& slot) {
    if (!slot.timed) return;
    slot.timed = false;
    std::uint64_t t[2] = {};
    if (!context_.vk.vkGetQueryPoolResults ||
        context_.vk.vkGetQueryPoolResults(context_.device(), slot.timing, 0, 2, sizeof(t), t, sizeof(t[0]),
                                          VK_QUERY_RESULT_64_BIT) != VK_SUCCESS || t[1] < t[0])
        return;
    if (submit_timeline::on()) {
        namespace tl = submit_timeline;
        // GPU ticks onto CPU time: a calibration pair about once a second (vkGetCalibratedTimestamps)
        static std::atomic<std::int64_t> last_cal{0};
        const std::int64_t now = tl::now_ns();
        if (context_.calibrated_timestamps && now - last_cal.load(std::memory_order_relaxed) > 1'000'000'000) {
            last_cal.store(now, std::memory_order_relaxed);
            VkCalibratedTimestampInfoKHR domains[2]{{VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR},
                                                    {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR}};
            domains[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
            domains[1].timeDomain = VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR;
            std::uint64_t stamps[2]{}, deviation = 0;
            if (context_.calibrated_timestamps(context_.device(), 2, domains, stamps, &deviation) == VK_SUCCESS) {
                const std::int64_t steady = tl::now_ns();
                std::uint64_t frequency = 0;
#ifdef _WIN32
                LARGE_INTEGER f{};
                QueryPerformanceFrequency(&f);
                frequency = std::uint64_t(f.QuadPart);
#endif
                tl::line("cal\t%llu\t%llu\t%llu\t%lld\t%.6f\n", (unsigned long long)stamps[0],
                         (unsigned long long)stamps[1], (unsigned long long)frequency, (long long)steady,
                         context_.timestamp_period());
            }
        }
        tl::line("cb\t%p\t%d\t%lld\t%lld\t%lld\t%u\t%u\t%llu\t%llu\n", static_cast<const void*>(this), int(kind_),
                 (long long)slot.tl_call, (long long)slot.tl_record, (long long)slot.tl_submit, unsigned(slot.tl_reason),
                 unsigned(slot.tl_lists), (unsigned long long)t[0], (unsigned long long)t[1]);
    }
    static auto& busy = stats::named("gpu.command_buffer_us");
    static auto& count = stats::named("gpu.command_buffers");
    const double us = double(t[1] - t[0]) * context_.timestamp_period() / 1000.0;
    busy.fetch_add(std::int64_t(us), std::memory_order_relaxed);
    count.fetch_add(1, std::memory_order_relaxed);
    // GPU_TIME=draws: every command's time into the per-pipeline totals (vk_census.h reports them)
    const auto& bt = slot.boundary_times;
    std::vector<std::uint64_t> ticks;
    if (slot.boundary && !bt.tags.empty()) {
        ticks.resize(bt.tags.size());
        if (context_.vk.vkGetQueryPoolResults(context_.device(), slot.boundary, 0, std::uint32_t(ticks.size()),
                                              ticks.size() * sizeof(ticks[0]), ticks.data(), sizeof(ticks[0]),
                                              VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
            gpu_markers::note_command_times(bt, ticks, context_.timestamp_period());
        else
            ticks.clear();
    }
    // BOOTYTRAP_GPU_TIME_LOG_MS (default 50): command buffers that ran at least this long on the GPU, with their lists
    static const double log_ms = sw::get(sw::GPU_TIME_LOG_MS);
    if (us / 1000.0 < log_ms) return;
    std::vector<std::string> slowest;
    if (!ticks.empty()) slowest = gpu_markers::slowest_commands(bt, ticks, context_.timestamp_period(), 12);
    BT_INFO("gpu time", "queue %p command buffer ran %.1f ms on the GPU: %s\n", static_cast<const void*>(this),
            us / 1000.0, gpu_markers::list_summary(slot.serials).c_str());
    for (const std::string& line : slowest) BT_INFO("gpu time", "%s\n", line.c_str());
}

} // namespace bootytrap
