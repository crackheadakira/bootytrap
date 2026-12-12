// Query pools and the pipeline objects replay binds: deferred compiles, compute and graphics pipelines, user data.
#pragma once

#include <vulkan/vulkan.h>
#include "core/overlay_stats.h"
#include "core/log.h"
#include "core/switches.h"
#include "diag/tracy.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bootytrap {

// Each physical slot records one non-overlapping interval. Logical queries can share slots.
struct OcclusionSegmentPool {
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkDestroyQueryPool destroy = nullptr;
    VkQueryPool pool = VK_NULL_HANDLE;
    // Pipeline-statistics segments only: a second pool with the counters a mesh draw allows (D3D-291), and for each
    // segment index whether it runs there. Empty when no segment of the submission holds a mesh draw.
    VkQueryPool mesh_pool = VK_NULL_HANDLE;
    std::vector<std::uint8_t> mesh;

    OcclusionSegmentPool() = default;
    OcclusionSegmentPool(const OcclusionSegmentPool&) = delete;
    OcclusionSegmentPool& operator=(const OcclusionSegmentPool&) = delete;
    ~OcclusionSegmentPool() {
        if (pool) destroy(device, pool, nullptr);
        if (mesh_pool) destroy(device, mesh_pool, nullptr);
    }
};

struct OcclusionResult {
    std::shared_ptr<const OcclusionSegmentPool> segments;
    std::uint32_t first = 0;
    std::uint32_t count = 0;
};

// A D3D12 query heap on Vulkan. The host tracks which queries hold a result. A resolve of a query that
// was never ended writes zeros instead of waiting on it.
struct QueryPool {
    // Null for a stream-output statistics heap: the layer has no stream output (PSOs with StreamOutput entries are
    // refused), so every SO_STATISTICS_STREAMn query counts 0 written and 0 needed, and a resolve fills zeros.
    VkQueryPool pool = VK_NULL_HANDLE;
    std::uint32_t heap_type = 0;  // d3d12_query_heap
    std::uint32_t count = 0;
    bool precise = false;         // occlusionQueryPrecise: D3D12_QUERY_TYPE_OCCLUSION counts exact samples
    std::vector<bool> ended;
    std::unordered_map<std::uint32_t, OcclusionResult> occlusion;
};

// A compute pipeline as replay needs it. code_base is the console VA of the shader's FSSM blob (push-constant
// dwords 34-35), 0 when the shader does not read it.
// A compute pipeline still being compiled (PipelineState::create_compute compiles in the background, so the title's
// creating thread is not held for the driver's compile): its handle once done.
struct DeferredCompile {
    std::mutex mutex;
    std::condition_variable ready;
    bool done = false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    // The compile, which calls finish(). It runs once: on a compile-pool worker, or on the first thread that waits for
    // the pipeline before a worker took it, so a pipeline a dispatch needs never waits behind the rest of the queue.
    std::function<void()> job;
    bool started = false;
    // The job again, so an evicted pipeline can be compiled anew when a dispatch needs it (evict_if_idle), and when the
    // pipeline was last needed (acquire), in steady_clock milliseconds.
    std::function<void()> recipe;
    std::int64_t last_used_ms = 0;
    // Posted to the compile pool already (prefetch), so dispatches recording it again don't post it twice; urgent: also
    // posted ahead of the pool's other work, for a batch held until it is done
    std::atomic<bool> queued{false};
    std::atomic<bool> urgent_queued{false};
    std::string name;  // the shader's, for the state report of a batch held for it
    std::string label;  // the FSPX program's name where it has one (Tracy's dispatch zones, diag/tracy_gpu.h)
    // Set once at startup: the compile pool's front (d3d12_vulkan_device.cpp), and the queue holds' pump, called when a
    // compile finishes so a batch held for it runs (VulkanQueue::execute)
    static inline void (*post)(std::function<void()>, bool urgent) = nullptr;
    static inline void (*on_finish)(void*) = nullptr;
    static inline void* on_finish_context = nullptr;

    static std::int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    // The pipeline for a dispatch: compiled now if it is not (on first use, or after an eviction).
    VkPipeline acquire() {
        {
            std::lock_guard lock(mutex);
            last_used_ms = now_ms();
            if (done) return pipeline;
        }
        return wait();
    }

    // An idle compiled pipeline is taken out (returned, for the caller to destroy) and the job made ready to run again.
    // Only a pipeline no dispatch has asked for in `idle_ms`, so no command buffer still in flight uses it.
    VkPipeline evict_if_idle(std::int64_t now, std::int64_t idle_ms) {
        std::lock_guard lock(mutex);
        if (!done || !pipeline || !recipe || now - last_used_ms < idle_ms) return VK_NULL_HANDLE;
        const VkPipeline evicted = pipeline;
        pipeline = VK_NULL_HANDLE;
        done = false;
        started = false;
        queued.store(false, std::memory_order_relaxed);
        urgent_queued.store(false, std::memory_order_relaxed);
        job = recipe;
        return evicted;
    }

    // Starts the compile ahead of the first dispatch, on a compile-pool worker in the order lists set pipelines; urgent
    // (a batch is held until it is done) also ahead of that queue. Marks the pipeline used, so it is not evicted before
    // the dispatch that needs it runs. True while it is not done yet.
    static bool prefetch(const std::shared_ptr<DeferredCompile>& d, bool urgent = false) {
        {
            std::lock_guard lock(d->mutex);
            d->last_used_ms = now_ms();
            if (d->done) return false;
            if (d->started) return true;
            if (!d->job) return false;
        }
        if (!post) return true;
        if (!d->queued.exchange(true, std::memory_order_acq_rel)) post([d] { d->run_if_unclaimed(); }, false);
        if (urgent && !d->urgent_queued.exchange(true, std::memory_order_acq_rel))
            post([d] { d->run_if_unclaimed(); }, true);
        return true;
    }

    bool is_done() {
        std::lock_guard lock(mutex);
        return done;
    }

    // Runs the job unless it already ran or is running. True when this call ran it.
    bool run_if_unclaimed() {
        std::function<void()> run;
        {
            std::lock_guard lock(mutex);
            if (started || !job) return false;
            started = true;
            run = std::move(job);
        }
        run();
        return true;
    }
    // For a pipeline that is going away: a compile not started yet is dropped (null result), a started one waited for.
    VkPipeline cancel_or_wait() {
        std::function<void()> dropped;  // destroyed outside the lock: it holds a reference to this object
        {
            std::lock_guard lock(mutex);
            if (!started) {
                started = true;
                dropped = std::move(job);
                done = true;
                pipeline = VK_NULL_HANDLE;
            }
        }
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return done; });
        return pipeline;
    }
    VkPipeline wait() {
        ZoneScopedN("compile wait");
        // DEBUG: how long replay waits for compiles (logged every 2 s while waits happen).
        struct WaitStats {
            std::atomic<std::uint64_t> waits{0}, waited_ns{0}, inline_runs{0}, inline_ns{0};
            std::atomic<std::int64_t> last_report{0};
        };
        static WaitStats stats;
        {
            std::lock_guard lock(mutex);
            if (done) return pipeline;
        }
        const auto start = std::chrono::steady_clock::now();
        const bool ran = run_if_unclaimed();
        const auto after_run = std::chrono::steady_clock::now();
        VkPipeline result;
        {
            std::unique_lock lock(mutex);
            ready.wait(lock, [&] { return done; });
            result = pipeline;
        }
        const auto end = std::chrono::steady_clock::now();
        const auto ns = [](auto d) { return std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count()); };
        ++stats.waits;
        stats.waited_ns += ns(end - start);
        bootytrap::stats::compile_waits.hit_timed();
        bootytrap::stats::compile_wait_ns += ns(end - start);
        if (ran) {
            ++stats.inline_runs;
            stats.inline_ns += ns(after_run - start);
        }
        const std::int64_t now_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(end.time_since_epoch()).count();
        std::int64_t last = stats.last_report.load();
        if (bootytrap::sw::get(bootytrap::sw::REPORTS) && now_ms - last >= 2000 &&
            stats.last_report.compare_exchange_strong(last, now_ms))
            BT_DEBUG("compile waits", "%llu waits, %.0f ms waited; %llu compiled inline, %.0f ms\n",
                         (unsigned long long)stats.waits.load(), double(stats.waited_ns.load()) / 1e6,
                         (unsigned long long)stats.inline_runs.load(), double(stats.inline_ns.load()) / 1e6);
        return result;
    }
    void finish(VkPipeline result) {
        {
            std::lock_guard lock(mutex);
            pipeline = result;
            done = true;
        }
        ready.notify_all();
        if (on_finish) on_finish(on_finish_context);
    }
};

struct ComputePipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;  // null while `deferred` compiles
    std::shared_ptr<DeferredCompile> deferred;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::uint64_t code_base = 0;
    VkDescriptorSet bindless_set = VK_NULL_HANDLE;  // set 0 of the layout, bound at every dispatch; null: none
    std::uint32_t push_bytes = 144;                 // the layout's push-constant range (kUserDataBytes, ...)
    std::uint8_t gpu_kind = 0;  // diag/gpu_kinds.h: compute or ray tracing, for the performance overlay
};

// A graphics pipeline as replay needs it: the formats its attachments must have and which vertex-input slots it
// reads. code_base: as for compute (one per pipeline; two stages that both read theirs are refused, question 14).
struct GraphicsPipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkShaderStageFlags push_stages = 0;   // the layout's push-constant range; vkCmdPushConstants must name the same
    std::uint64_t code_base = 0;
    VkDescriptorSet bindless_set = VK_NULL_HANDLE;  // set 0 of the layout, bound at every draw; null: none
    std::vector<VkFormat> color_formats;  // by render-target slot
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags depth_aspects = 0;
    std::uint32_t vertex_slots = 0;       // bit per input slot the input layout uses
    std::uint32_t zero_step_slots = 0;    // per-instance slots with InstanceDataStepRate 0: stride 0 at draw time
    std::uint32_t strip_cut = 0;          // D3D12_INDEX_BUFFER_STRIP_CUT_VALUE (0: off, 1: 0xFFFF, 2: 0xFFFFFFFF)
    bool mesh = false;                    // a mesh shader instead of a vertex shader: drawn by DispatchMesh only
    // The same pipeline with some attachment formats VK_FORMAT_UNDEFINED, for a draw that leaves those slots
    // unbound (D3D12 allows it; dynamic rendering needs the formats to agree). Bit i: colour slot i, bit 8: depth
    // and stencil. Null when it cannot be built.
    static constexpr std::uint32_t unbound_depth = 1u << 8;
    std::function<VkPipeline(std::uint32_t unbound)> variant;
    // A console pipeline (device slot 57) names no attachment formats: every draw takes the formats of the targets
    // it binds, through format_variant (colours by slot, VK_FORMAT_UNDEFINED where unbound; depth and its aspects).
    bool formats_from_targets = false;
    bool depth_bounds = false;  // tests the depth bounds, dynamic state set from each draw's Draw::depth_bounds
    // Xbox derived depth/stencil options can replace the dynamic stencil reference independently per face.
    bool xbox_stencil_reference_override = false;
    std::uint32_t xbox_stencil_reference_front = 0;
    std::uint32_t xbox_stencil_reference_back = 0;
    // quad_mask: the draw has an OMSetSampleMaskX mask, so its pixel shader is specialized to apply it
    // rect: a RECTLIST draw, whose vertex shader is followed by a geometry shader that completes each rectangle
    std::function<VkPipeline(const std::vector<VkFormat>& colors, VkFormat depth, VkImageAspectFlags aspects,
                             bool quad_mask, bool rect)>
        format_variant;
    std::uint32_t samples = 1;  // rasterizationSamples; every bound attachment must have this count
};

// The 144-byte push-constant block every translated shader declares: s0..s31, heap base, code base.
struct ShaderUserData {
    std::uint32_t s[32];
    std::uint64_t heap_base;
    std::uint64_t code_base;
    // Dwords 36..38: a dispatch's thread counts (0: none) for a module translated with --thread-limit, whose lanes past
    // them start inactive, as the console's partial thread groups do (Dispatch::thread_limit)
    std::uint32_t thread_limit[3];
    std::uint32_t pad;
};
static_assert(sizeof(ShaderUserData) == 160);
// The push-constant bytes of a pipeline layout: s0..s31 and the tail (144), or with the thread counts for a module
// translated with --thread-limit (160). Only those pipelines get the larger layout, so every other pipeline keeps the
// layout, and the driver's cached compile, it had before (h21: one layout for all recompiled every pipeline).
inline constexpr std::uint32_t kUserDataBytes = 144;
inline constexpr std::uint32_t kThreadLimitUserDataBytes = sizeof(ShaderUserData);

} // namespace bootytrap
