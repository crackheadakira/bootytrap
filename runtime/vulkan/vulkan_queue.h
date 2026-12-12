// One D3D12 command queue on one VkQueue. Member functions are defined in the vulkan_queue_*.h headers.
#pragma once

#include "diag/gpu_kinds.h"
#include "diag/tracy_gpu.h"
#include "vulkan/vulkan_device_functions.h"
#include "vulkan/occlusion_resolve.h"
#include "vulkan/sparse_tiles.h"
#include "vulkan/vulkan_context.h"
#include "core/log.h"
#include "core/prof.h"
#include "core/switches.h"
#include "core/overlay_stats.h"
#include "core/run_report.h"
#include "diag/gpu_markers.h"
#include "diag/submit_timeline.h"
#include "vulkan/queue_holds.h"
#include "vulkan/vulkan_depth24.h"
#include "vulkan/vulkan_indirect_dispatch_count.h"
#include "vulkan/vulkan_scratch.h"
#include "vulkan/vulkan_replay.h"
#include "vulkan/resource_tiling.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace bootytrap {


// A CPU-written Vulkan-address instance pointer array, kept until the submission that builds with it completes.
// Completed stages are pooled per queue and reused, so a per-frame TLAS build does not allocate memory each frame.
struct KhrInstanceStage {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    std::uint64_t size = 0;  // bytes available in buffer, so a larger later list can be refused for a new stage
};

// One D3D12 command queue on one VkQueue. D3D12 lets one thread use a queue at a time per call and the COM wrapper
// serialises its calls; state_mutex_ additionally serialises them against the thread that releases a held batch
// (Wait-before-Signal, queue_holds.h), the only other thread that touches a queue.
//
// A Wait on a fence value no Signal has been submitted for yet holds the next batch (ExecuteCommandLists or Signal)
// on the CPU, with everything the queue is asked to do after it, instead of replaying it against layouts from before
// the work it waits for: Vulkan itself would accept the wait (timeline semaphores allow wait-before-signal), but the
// layout tracker follows replay order. Holding on the CPU also keeps a Wait and the Signal that satisfies it from
// landing on one VkQueue in the wrong order, which would never make progress on the GPU.
// Texture uploads the layer makes for the batch this thread is about to execute (title texture refreshes inside
// ExecuteCommandLists): VulkanQueue::execute runs their lists first in that batch, so the copies are ordered before
// the lists that read them and the CPU never waits for the GPU (sp217: each upload waited for the graphics ring to go
// idle, a fifth of the submit thread). `keep` holds the staging buffer until the GPU is past the batch.
struct PendingUpload {
    CommandList list;
    std::shared_ptr<void> keep;
};
inline thread_local std::vector<PendingUpload>* pending_uploads = nullptr;
// Set by the Xbox layer (title_textures.cpp): refills the CPU-written title textures whose pages were written since
// their last fill, their uploads going to pending_uploads. The queue calls it where a label wait is found met
// (BOOTYTRAP_CPU_TEXTURE_LABEL_REFRESH), so a texture the CPU finished after ExecuteCommandLists took its fills (the
// title's occlusion buffer, written while the GPU waits on its label) reaches the commands after that wait, as on the
// console, where the GPU reads the memory in place.
inline void (*refresh_cpu_textures_at_label)(std::uint64_t label) = nullptr;

class VulkanQueue : private QueueHolds<VkSemaphore>::Holder {
public:
    enum class QueueKind : std::uint8_t { direct, compute, copy };

    // The most command buffers a queue holds at once. At that many, a caller that outruns the GPU waits for the oldest
    // submitted one to finish (before taking any context lock, see wait_for_room) instead of allocating without bound. The
    // cap holds while the GPU is slow too: a wait that times out is retried, in kQueuedWaitNs slices so a device lost
    // meanwhile ends it, and a device lost makes execute() submit nothing.
    static constexpr std::size_t kMaxQueuedCommandBuffers = 64;
    static constexpr std::uint64_t kQueuedWaitNs = 5'000'000'000;

    static constexpr VkPipelineStageFlags2 queue_supported_stages(QueueKind kind) noexcept {
        switch (kind) {
        case QueueKind::copy:
            return VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        case QueueKind::compute:
            return VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        case QueueKind::direct:
        default:
            return VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
        }
    }

    VulkanQueue(VulkanContext& context, VkQueue queue, std::uint32_t family, QueueKind kind = QueueKind::direct);

    ~VulkanQueue();

    VulkanQueue(const VulkanQueue&) = delete;
    VulkanQueue& operator=(const VulkanQueue&) = delete;

    bool ok() const { return ok_; }

    // Entries kept between executions. Execute only uses the first lists.size(); a larger count is retained storage,
    // not work the next submission will replay (vk_queue_test checks both halves of that contract).
    std::size_t prepared_entries() const { return prepared_.size(); }

    template<typename GetHeap>
    bool update_tiles(ResourceId id, std::span<const TileRegion> regions,
                      std::span<const TileRange> ranges, GetHeap&& get_heap) {
        std::lock_guard state(state_mutex_);  // outermost: held batches are released from other threads
        std::unique_lock lock(context_.resource_mutex_);
        const auto it = context_.sparse_resources_.find(id);
        if (it == context_.sparse_resources_.end()) return false;
        const auto& sparse = it->second;
        for (const auto& region : regions)
            if (!valid_tiles(*sparse, region)) return false;
        const auto heap = get_heap(sparse->image != VK_NULL_HANDLE, sparse->memory_types);

        std::map<std::uint64_t, TileMapping> changes;
        std::size_t region_index = 0;
        std::uint64_t consumed = 0;
        for (const auto& range : ranges) {
            const bool backed = range.mode == TileRangeMode::sequential || range.mode == TileRangeMode::reuse;
            const std::uint64_t heap_count = heap ? heap->size / tile_size_in_bytes : 0;
            const std::uint64_t required = range.mode == TileRangeMode::reuse ? 1 : range.count;
            if (backed && (!heap || range.first > heap_count || required > heap_count - range.first)) return false;
            for (std::uint64_t i = 0; i < range.count;) {
                if (region_index == regions.size()) return false;
                const auto& region = regions[region_index];
                const auto count = std::min(range.count - i, region.count - consumed);
                const auto first = region.first + consumed;
                if (range.mode == TileRangeMode::unmap) {
                    const auto end = first + count;
                    for (auto old = sparse->mapped.lower_bound(first); old != sparse->mapped.end() && old->first < end; ++old)
                        changes[old->first] = {};
                    for (auto change = changes.lower_bound(first); change != changes.end() && change->first < end; ++change)
                        change->second = {};
                } else if (backed) {
                    for (std::uint64_t j = 0; j < count; ++j) {
                        const auto page = range.first + (range.mode == TileRangeMode::sequential ? i + j : 0);
                        changes[first + j] = {heap, heap->offset + page * tile_size_in_bytes};
                    }
                }
                i += count;
                consumed += count;
                if (consumed == region.count) {
                    ++region_index;
                    consumed = 0;
                }
            }
        }
        return region_index == regions.size() && bind_tiles(id, sparse, changes);
    }

    // Title-texture tiles (docs/sparse_gpu_va.md section 6): binds or unbinds tiles of a sparse resource to memory the
    // caller allocated, as UpdateTileMappings does with a heap's.
    bool bind_title_tiles(ResourceId id, std::map<std::uint64_t, TileMapping>& changes);

    bool copy_tile_mappings(ResourceId dst, std::span<const TileRegion> dst_regions, ResourceId src,
                            std::span<const TileRegion> src_regions);

    // ExecuteCommandLists: every list is checked before any is written, so a failure submits nothing and leaves
    // the layout tracker as it was. Pending Wait()s are attached to this submission. When one of them (or an
    // earlier held operation) waits for a fence value no Signal has been submitted for, the lists are copied and
    // held instead, and the call succeeds: the batch is replayed by the thread that submits the Signal (or the CPU
    // Signal), which is also where its errors are reported (stderr, and take_held_failure()).
    //
    // `pin`, called only when the batch is held, returns what has to stay alive until the batch has run: the COM layer
    // passes the pipeline states and root signatures the lists named (the application may release them and Reset
    // the lists as soon as the call returns).
    using PinFn = std::function<std::shared_ptr<void>()>;

    // DEBUG (BOOTYTRAP_LABEL_TRACE=1): a held batch's label waits (R, address >= reference) and writes (W, address = value)
    // in stream order, with the queue, to tell a fork/join inside one submission from a write another queue lost
    void trace_held_labels(const char* what, const std::vector<std::shared_ptr<const CommandList>>& lists) const;

    // `owners`, when given, holds lists.size() owners of the lists: a held batch keeps those instead of copies.
    ReplayResult execute(std::span<const CommandList* const> lists, const PinFn& pin = {},
                         const std::shared_ptr<const CommandList>* owners = nullptr);

    // ASYNC_SUBMIT (the COM queues): every ExecuteCommandLists is held and recorded and submitted by the holds' submit
    // thread, in call order, so the caller returns once its lists are queued
    void set_async(bool on) { async_ = on; }

    // ID3D12CommandQueue::Signal: the fence reaches `value` after all work submitted so far. Held behind earlier
    // held operations, so the fence does not run ahead of the work it follows. `pin` (called only when the Signal is
    // held) keeps the fence object alive until it has been submitted, as D3D12 does.
    bool signal(VkSemaphore fence, std::uint64_t value, const PinFn& pin = {});

    // ID3D12CommandQueue::Wait: later submissions wait for the fence. A wait in a Vulkan batch only holds back that
    // batch, so it is kept and attached to the next submission (held on the CPU if no Signal reaches it yet).
    // `pin` returns what keeps the fence object alive until then (a D3D12 queue holds its fences).
    void wait(VkSemaphore fence, std::uint64_t value, const PinFn& pin = {});

    // The first failure of a held ExecuteCommandLists since the last call (what the call would have returned had it
    // not been held), or success. A Signal behind a failed batch still signals, as when the failure is not held: the
    // work did not run, the application is told here and on stderr, and nothing waits forever.
    ReplayResult take_held_failure() {
        return static_cast<ReplayResult>(held_failure_.exchange(static_cast<int>(ReplayResult::success)));
    }

    // ID3D12CommandQueue::SetMarker/BeginEvent/EndEvent: queue labels, between the submissions around them. An end
    // with no begin open on this queue is dropped, as Vulkan requires a matching begin. No-ops without the extension.
    void marker(DebugMarker::Kind kind, const char* label);

    bool idle() {
        std::lock_guard lock(context_.submit_mutex());
        return context_.vk.vkQueueWaitIdle(queue_) == VK_SUCCESS;
    }

private:
    // Completed stages, reused by later ARRAY_OF_POINTERS builds. Only execute_now() touches the pool, and it holds
    // state_mutex_ (including the deferred/held release paths), so no extra lock is needed.
    std::vector<KhrInstanceStage> khr_stage_pool_;

    void destroy_khr_stages(std::vector<KhrInstanceStage>& stages);

    // A stage returns to the pool only after its submission has completed, so rewriting it cannot race the GPU.
    void recycle_khr_stages(std::vector<KhrInstanceStage>& stages) {
        for (auto& stage : stages) khr_stage_pool_.push_back(std::move(stage));
        stages.clear();
    }

    // A KHR TLAS built with D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS holds console VAs in its pointer list; Vulkan
    // reads those 8-byte entries as device addresses. Stage a translated copy in our own host-visible buffer instead
    // of editing the guest's input. The caller keeps the stage until the submission that builds with it completes.
    ReplayResult stage_khr_instances(const ReplayFunctions& vk, const BuildAccelerationStructure& build,
                                     std::vector<KhrInstanceStage>& stages, VkDeviceAddress& address);

    ReplayResult execute_now(std::span<const CommandList* const> lists);

    void marker_now(DebugMarker::Kind kind, const char* label);

    // ---- Wait-before-Signal: operations held on the CPU (queue_holds.h) ----

    // One held operation, with the waits that were pending when it was asked for.
    struct Deferred {
        // Declared, so std::optional<Deferred> (used inside this class, before these members' initialisers are
        // parsed) sees a default constructor: otherwise clang with libstdc++ caches "not default-constructible".
        Deferred() noexcept {}
        enum class Kind : std::uint8_t { batch, signal, marker };
        Kind kind = Kind::batch;
        std::uint64_t seq = 0;  // QueueHolds::next_seq(): the order operations were held in, across queues
        std::vector<VkSemaphore> waits;
        std::vector<std::uint64_t> wait_values;
        // batch: the recorded lists, shared with the COM lists (a Reset then records into a new one) or copies
        std::vector<std::shared_ptr<const CommandList>> lists;
        std::uint64_t window_stage = 0;  // async: VulkanContext::stage_window when it was held (0: bind all)
        VkSemaphore fence = VK_NULL_HANDLE;  // signal
        std::uint64_t value = 0;
        DebugMarker::Kind marker_kind = DebugMarker::Kind::set;  // marker
        std::string label;
        // Alive until the operation has run: the fences it waits on and signals, the pipeline states and root
        // signatures of the lists (the application may release them right after the call).
        std::vector<std::shared_ptr<void>> pins;
        std::vector<std::shared_ptr<void>> wait_pins;  // the fences of `waits`
        // A batch cut at a label wait no submitted write meets yet (execute_split): it runs once one is submitted
        // (the GPU then waits on `label_semaphore`), or once title memory meets the wait (the title's CPU wrote it).
        std::optional<LabelWait> label_wait;
        VkSemaphore label_semaphore = VK_NULL_HANDLE;  // null: the wait is not one a semaphore stands for
        std::chrono::steady_clock::time_point held_at{};
        std::uint8_t hold_reason = 0;  // submit_timeline::Reason, set when it is released
        // A batch whose compute pipelines are still compiling (VulkanContext::pending_compiles): it runs once all are
        // done, on the thread whose compile finished last (DeferredCompile::on_finish pumps the holds)
        std::vector<std::shared_ptr<DeferredCompile>> compiles;
    };

    // Label waits (the console list's Wait32/64BitValueX), per queue, logged every 5 s when one was held
    struct LabelStats {
        std::uint64_t met = 0, gpu_waits = 0, held = 0, released = 0;
        double hold_ms = 0, max_hold_ms = 0;
        std::chrono::steady_clock::time_point last_report{};
    };
    LabelStats label_stats_;  // under state_mutex_
    // Batches held for their pipeline compiles (execute), under state_mutex_
    struct CompileStats {
        std::uint64_t held = 0, released = 0;
        double hold_ms = 0, max_hold_ms = 0;
    };
    CompileStats compile_stats_;

    // State reporter (run_report.h): what this queue holds and why. The state lock is only tried, for 200 ms: on a
    // freeze its holder may be the stuck thread, which is then said instead
    void report(std::FILE* f);

    void report_labels();

    // Executes `input` up to its first label wait that cannot be submitted yet, and returns the rest of the batch from
    // that wait on (its lists copied) in `rest`, to be held. A wait title memory already meets costs a memory read. A
    // wait a submitted label write meets cuts the batch there: the rest is submitted with a GPU wait on the label's
    // semaphore, as the console's queue stalls at that point. Called with state_mutex_.
    ReplayResult execute_split(std::span<const CommandList* const> input, std::optional<Deferred>& rest);

    // DEBUG (BOOTYTRAP_CAPTURE_DISPATCH=<pipeline name prefix>, e.g. fspx/519dbd1b): the first dispatch of such a
    // pipeline is not run. What comes before it is, the queue is waited for, and the dispatch's inputs are saved as the
    // GPU would read them (<capture dir>\dispatch-capture, as a hang dump, for tools/gpu_hang_replay.py), then the run
    // ends (exit 0x53544F50). A dispatch that hangs the GPU is captured this way without the hang: the GPU reset that
    // follows one can take the X server, and the process with it, before a hang dump is written (run e3).
    // `<prefix>@<n>` takes the n-th such dispatch the device submits (from 1), not the first: a BVH list builds
    // hundreds of structures with the same pipeline, and one of them faults (f1: LeafRehydration #73)
    // A comma list takes each once, in any order: every capture but the last saves its inputs to
    // dispatch-capture-<k> (k from 1, the list's order) and the batch goes on with the dispatch; the last one ends the
    // run as above. One prefix alone keeps the folder name dispatch-capture. BOOTYTRAP_CAPTURE_DISPATCH_KEY=1: the
    // list is taken in order, each entry armed by an F8 press, and @n counts from the press.
    struct CaptureSpec {
        std::string prefix;
        std::uint64_t occurrence = 1;
        mutable std::atomic<std::uint64_t> seen{0};
        mutable std::atomic<bool> done{false};
    };
    static const std::vector<std::unique_ptr<CaptureSpec>>& capture_specs();
    // The entry `d` completes (its index), or -1
    static int captures(const Dispatch& d);
    // DEBUG: BOOTYTRAP_PROBE_DISPATCH=<pipeline name prefix>: the first 32 such dispatches are logged by
    // gpu_markers::probe_inputs as they are submitted, and the run goes on
    static bool probes(const Dispatch& d) { return probes_pipeline(d.pipeline); }
    static bool probes_pipeline(std::uintptr_t pipeline);
    // BOOTYTRAP_CAPTURE_SERVE=1: the captured process stays, the GPU's memory as the dispatch would have read it, and
    // answers a replay that found pages missing (tools/gpu_hang_replay.py --serve): it writes the console VA pages,
    // one hex number a line, to <dump>\\need.txt, and the pages are saved and need.txt removed. An empty need.txt
    // ends the run. The replay's addresses change from run to run, so only the same process can answer them.
    void serve_capture(const std::string& folder);

    // Saves entry `k`'s inputs (the queue waited for first); true when it was the last entry, and the run then ends
    bool capture_dispatch(const Dispatch& d, int k);
    [[noreturn]] void end_after_capture(const char* reason);

    void unheld(const Deferred& op);

    bool waits_pending(const std::vector<VkSemaphore>& semaphores, const std::vector<std::uint64_t>& values) const {
        for (std::size_t i = 0; i < semaphores.size(); ++i)
            if (context_.holds().pending(semaphores[i], values[i])) return true;
        return false;
    }

    // The next batch or Signal has to be held: something is held ahead of it (queue order), or a Wait it carries
    // has no submitted Signal yet. Called with state_mutex_ held.
    bool must_hold() const { return !held_.empty() || waits_pending(waits_, wait_values_); }

    // The waits are consumed: submitted as `ticket` (0: dropped on device loss). What the application may release
    // (the fences they named) is kept until that submission has completed on the GPU, as a D3D12 queue does:
    // destroying a semaphore a pending submission uses is a validation error. Retired pins are destroyed by the
    // caller after state_mutex_ is released (drain_pins): the last release of a fence waits for a running release,
    // which must not be waiting for this lock.
    void clear_waits(std::uint64_t ticket = 0) {
        waits_.clear();
        wait_values_.clear();
        retire_pins(wait_pins_, ticket);
    }

    void retire_pins(std::vector<std::shared_ptr<void>>& pins, std::uint64_t ticket);

    // Moves the pins whose submission has completed (and the ones retired outright) to `out`. state_mutex_ held.
    void drain_pins(std::vector<std::shared_ptr<void>>& out);

    // Appends `op`, which takes the pending waits with it (a marker has none). Called with state_mutex_ held.
    // `counted`: an operation from the async inbox, whose seq and held count enqueue() already took.
    void hold(Deferred&& op, bool front = false, bool counted = false);

    // ASYNC_SUBMIT: the caller's side. An operation (or a Wait) goes into the inbox under inbox_mutex_ only, never
    // state_mutex_, which the submit thread holds while it records a batch; its seq is taken here, so a present asked
    // for after it (QueueHolds::after_held) waits for it. The submit thread moves the inbox into held_ (take_inbox).
    struct Inbound {
        std::optional<Deferred> op;
        VkSemaphore wait = VK_NULL_HANDLE;
        std::uint64_t wait_value = 0;
        std::shared_ptr<void> wait_pin;
    };
    void enqueue(Inbound&& item) {
        if (item.op) {
            item.op->seq = context_.holds().next_seq();
            item.op->held_at = std::chrono::steady_clock::now();
            context_.holds().held_changed(1);
        }
        {
            std::lock_guard lock(inbox_mutex_);
            inbox_.push_back(std::move(item));
        }
        context_.holds().wake_submitter();
    }
    // Called with state_mutex_ held
    void take_inbox() {
        std::deque<Inbound> in;
        {
            std::lock_guard lock(inbox_mutex_);
            in.swap(inbox_);
        }
        for (Inbound& item : in) {
            if (item.op) {
                if (!item.op->compiles.empty()) ++compile_stats_.held;
                hold(std::move(*item.op), false, true);
            } else {
                waits_.push_back(item.wait);
                wait_values_.push_back(item.wait_value);
                if (item.wait_pin) wait_pins_.push_back(std::move(item.wait_pin));
            }
        }
    }

    // Runs one held operation as the call would have, with its own waits and none of the ones queued since.
    // A submission that fails leaves its waits for the next one, as when the call is not held (a transient
    // vkQueueSubmit failure is retried by the application's next call), ahead of the waits asked for since.
    std::optional<Deferred> run(Deferred& op);

    bool ready(const Deferred& op) const;

    // Holder: called by the thread whose Signal made a held operation ready (never with a queue lock held).
    bool release_ready() override;

    // Holder: the fence is released, so what waits on it can never run.
    void discard_waiting_on(VkSemaphore semaphore) override;

    // Holder: the sequence number of the oldest held operation.
    std::uint64_t oldest_held_seq() override {
        std::lock_guard state(state_mutex_);
        if (!held_.empty()) return held_.front().seq;
        std::lock_guard lock(inbox_mutex_);
        for (const Inbound& item : inbox_)
            if (item.op) return item.op->seq;
        return 0;
    }

    // A queue destroyed with held work. Reported, not waited for: nothing was submitted for it, so the VkQueue is
    // idle and the destructor goes on. The fences of held Signals will never reach their values, so what is waiting
    // for them on the CPU (SetEventOnCompletion, as a released fence completes them) is woken, and the batches
    // that wait for them on other queues stay held (and are reported when those queues are destroyed).
    void report_held_at_teardown();
    void start_driver_submit_thread();

    struct CommandSlot {
        VkCommandBuffer buffer;
        std::uint64_t ticket;
        std::vector<std::shared_ptr<const OcclusionSegmentPool>> segments;
        std::vector<VkEvent> events;  // order_timestamp_copy's, reset and reused once the slot completes
        std::unique_ptr<PredicatedBufferCopier::Batch> predicated_copy;
        std::unique_ptr<IndirectDispatchCounter::Batch> counted_dispatch;
        std::unique_ptr<PredicateReducer::Batch> predicate; // retained until this slot completes
        std::vector<KhrInstanceStage> khr_instances;  // KHR ARRAY_OF_POINTERS staging, same lifetime
        // BOOTYTRAP_GPU_TIME=1: timestamps at the start and end of this command buffer, read when it is recycled
        VkQueryPool timing = VK_NULL_HANDLE;
        bool timed = false;
        std::vector<std::uint64_t> serials;  // the marked lists in it, named when it runs long
        // GPU_TIME=timeline: the title's call, our record and submit times (steady ns), the hold reason, lists
        std::int64_t tl_call = 0, tl_record = 0, tl_submit = 0;
        std::uint8_t tl_reason = 0;
        std::uint32_t tl_lists = 0;
        VkQueryPool boundary = VK_NULL_HANDLE;  // BOOTYTRAP_GPU_TIME=draws: a timestamp per command boundary
        gpu_markers::BoundaryTimes boundary_times;
        gpu_kinds::Times kind_times;  // the performance overlay's GPU time by kind (diag/gpu_kinds.h)
    };

    static bool gpu_time_on();

    static bool gpu_time_draws() {
        static const bool on = sw::get(sw::GPU_TIME) == "draws";
        return on;
    }

    // The GPU time of a finished command buffer, summed into the run summary (over all queues, so it can pass
    // wall time when queues overlap)
    void read_timing(CommandSlot& slot);

    struct PendingBindings {
        std::uint64_t ticket = 0;
        // Vulkan needs the resource until the bind completes and the previous allocation until it is unmapped.
        std::vector<std::shared_ptr<const TileHeapAllocation>> old_heaps;
        std::shared_ptr<SparseResource> resource;
    };

    static bool valid_tiles(const SparseResource& resource, TileRegion region) {
        return region.count && region.first < resource.tile_count && region.count <= resource.tile_count - region.first;
    }

    bool initialize_sparse_image_layout(ResourceId id);

    bool bind_tiles(ResourceId id, const std::shared_ptr<SparseResource>& resource,
                    std::map<std::uint64_t, TileMapping>& changes);

    std::uint64_t completed() const;

    void collect_bindings(std::uint64_t done) {
        while (!pending_bindings_.empty() && pending_bindings_.front().ticket <= done)
            pending_bindings_.pop_front();
        if (last_sparse_ <= done) last_sparse_ = 0;
    }

    // Releases what every finished command buffer holds; the first of them, or null when none has finished.
    CommandSlot* recycle_finished();

    // A queue at the cap with nothing finished waits here for its oldest submission. execute_now() calls it before it
    // takes resource_mutex_ or tracker_mutex_: the submission waited for may itself wait on another queue's work, and
    // that queue needs those locks to submit it. One execute runs at a time on a queue, so buffers_ is this caller's.
    // A timeout only means the GPU is slow: wait again rather than allocate past the cap. False when the device is lost
    // (now or while waiting), so the caller submits nothing.
    bool wait_for_room();

    // Waits up to kQueuedWaitNs for the oldest submitted command buffer. VK_INCOMPLETE when none is submitted yet.
    VkResult wait_oldest_submitted();

    CommandSlot* acquire();

    // An unsignaled event for order_timestamp_copy, or null. MoltenVK decides when the command buffer is submitted
    // whether a set or wait does anything, from the event's state then, so each use gets an event of its own.
    VkEvent take_event();

    bool submit(VkCommandBuffer command_buffer, VkSemaphore fence, std::uint64_t value);

    // The title-memory side of label writes: stored once the submission they are in has completed, in submission
    // order (several tickets can complete in one wake of the fence dispatcher, which calls in any order)
    struct LabelMemoryWrites {
        std::mutex mutex;
        std::deque<std::pair<std::uint64_t, std::vector<LabelWrite>>> pending;  // ticket, writes
        void complete(std::uint64_t ticket);
    };

    VulkanContext& context_;
    VkQueue queue_;
    QueueKind kind_ = QueueKind::direct;
#if defined(TRACY_ENABLE)
    // Tracy's GPU context for this queue (diag/tracy_gpu.h), made on its first recording; collects one at a time
    tracy::VkCtx* tracy_ctx_ = nullptr;
    bool tracy_tried_ = false;
    std::mutex tracy_mutex_;
#endif
    std::vector<LabelWrite> label_writes_;  // of the submission execute_now is making
    bool labels_signaled_ = false;          // a submission signalled labels: the holds are pumped (execute(), run())
    std::shared_ptr<LabelMemoryWrites> label_memory_ = std::make_shared<LabelMemoryWrites>();
    std::uint32_t family_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkSemaphore progress_ = VK_NULL_HANDLE;  // our own timeline: which command buffers are done
    std::uint64_t submitted_ = 0;
    std::vector<CommandSlot> buffers_;
    std::vector<VkEvent> free_events_;  // unsignaled, for order_timestamp_copy
    std::unique_ptr<OcclusionResolve> occlusion_resolve_;
    std::uint64_t storage_init_seen_ = 0;  // the storage_init_version_ this queue has waited for
    std::uint64_t bindless_upload_seen_ = 0;  // the bindless_upload_version_ this queue has waited for
    std::uint64_t last_sparse_ = 0;
    std::deque<PendingBindings> pending_bindings_;
    std::vector<VkSemaphore> waits_;
    std::vector<std::uint64_t> wait_values_;
    // execute's working storage. Per queue like buffers_: one execute at a time on a queue, as acquire() and
    // submit() already assume; other queues prepare concurrently with their own.
    std::vector<PreparedList> prepared_;
    std::uint32_t open_labels_ = 0;  // queue labels begun and not ended
    bool ok_ = false;
    bool async_ = false;  // set_async, before the first call
    // Wait-before-Signal. state_mutex_ is outermost (before resource_mutex_ -> tracker_mutex_ -> submit_mutex_) and
    // guards the members above that execute, signal, wait and marker touch.
    std::mutex state_mutex_;
    std::deque<Deferred> held_;
    std::mutex inbox_mutex_;  // leaf
    std::deque<Inbound> inbox_;
    std::uint64_t report_token_ = 0;
    std::vector<std::shared_ptr<void>> wait_pins_;     // keep the fences of waits_ alive
    std::vector<std::shared_ptr<void>> retired_pins_;  // released by the caller once state_mutex_ is dropped
    struct TicketedPin {
        std::uint64_t ticket;
        std::shared_ptr<void> pin;
    };
    std::deque<TicketedPin> pin_queue_;  // released once progress_ reaches the ticket
    std::atomic<int> held_failure_{0};                 // a ReplayResult: the first held batch that failed
};

} // namespace bootytrap

#include "vulkan/vulkan_queue_submit.h"
#include "vulkan/vulkan_queue_tiles.h"
#include "vulkan/vulkan_queue_execute.h"
#include "vulkan/vulkan_queue_holds.h"
#include "vulkan/vulkan_queue_capture.h"
