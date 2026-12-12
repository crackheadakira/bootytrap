// VulkanQueue: ExecuteCommandLists, Signal and Wait, markers, and the replay of a batch into command buffers.
#pragma once

#include "vulkan/vulkan_queue.h"
#include "core/log.h"
#include "core/prof.h"
#include "core/overlay_stats.h"
#include "diag/gpu_markers.h"
#include "vulkan/vulkan_depth24.h"
#include "vulkan/vulkan_indirect_dispatch_count.h"
#include "vulkan/vulkan_scratch.h"
#include "vulkan/vulkan_replay.h"
#include "vulkan/vulkan_memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace bootytrap {

inline void VulkanQueue::trace_held_labels(const char* what,
                                           const std::vector<std::shared_ptr<const CommandList>>& lists) const {
    if (!label_trace_on()) return;
    std::string order;
    unsigned shown = 0, lists_with = 0;
    for (const auto& owned : lists) {
        const CommandList& list = *owned;
        bool any = false;
        for (const Command& c : list.commands()) {
            char item[64] = {};
            if (const auto* w = std::get_if<LabelWait>(&c))
                std::snprintf(item, sizeof(item), " R%llx>=%llx", (unsigned long long)w->address,
                              (unsigned long long)w->reference);
            else if (const auto* w = std::get_if<LabelWrite>(&c); w && !w->timestamp)
                std::snprintf(item, sizeof(item), " W%llx=%llx", (unsigned long long)w->address,
                              (unsigned long long)w->value);
            if (!item[0]) continue;
            any = true;
            if (shown++ < 24) order += item;
        }
        if (any) {
            ++lists_with;
            order += " |";
        }
    }
    BT_INFO_FIRST(20000, "label trace", "queue %p holds %s of %zu list(s) at %lld ms; label ops in %u:%s\n",
                  static_cast<const void*>(this), what, lists.size(), label_trace_ms(), lists_with, order.c_str());
}

// DEBUG (BOOTYTRAP_ORDER_TRACE=<pipeline name parts, comma list>): the order the queues are handed work, from the
// first frame: per submission (a global sequence number, the queue, the presents so far), each draw, dispatch and
// ExecuteIndirect whose pipeline name holds a part, with its render targets; every clear, in any submission; and the
// label waits and writes of submissions that hold a matching command. BOOTYTRAP_ORDER_TRACE_MAX lines in all.
inline void order_trace(const void* queue, std::span<const CommandList* const> lists) {
    static const std::vector<std::string> parts = [] {
        std::vector<std::string> out;
        const std::string& all = sw::get(sw::ORDER_TRACE);
        for (std::size_t at = 0; at < all.size();) {
            std::size_t end = all.find(',', at);
            if (end == std::string::npos) end = all.size();
            if (end > at) out.push_back(all.substr(at, end - at));
            at = end + 1;
        }
        return out;
    }();
    if (parts.empty()) return;
    static std::atomic<std::int64_t> budget{std::int64_t(sw::get(sw::ORDER_TRACE_MAX))};
    static std::atomic<std::uint64_t> sequence{0};
    if (budget.load(std::memory_order_relaxed) <= 0) return;
    const auto named = [&](std::uintptr_t pipeline, std::string& name) {
        name = gpu_markers::pipeline_name(pipeline);
        for (const std::string& p : parts)
            if (name.find(p) != std::string::npos) return true;
        return false;
    };
    // Clears count from the first matching pipeline on (the boot clears would use up the lines)
    static std::atomic<bool> started{false};
    bool matching = false, clears = false;
    std::string name;
    for (const CommandList* list : lists)
        for (const Command& c : list->commands()) {
            if (const auto* d = std::get_if<Dispatch>(&c); d && named(d->pipeline, name)) matching = true;
            if (const auto* d = std::get_if<Draw>(&c); d && named(d->pipeline, name)) matching = true;
            if (const auto* e = std::get_if<ExecuteIndirect>(&c); e && e->pipeline && named(e->pipeline, name))
                matching = true;
            if (std::holds_alternative<ClearRenderTarget>(c) || std::holds_alternative<ClearUnorderedAccess>(c) ||
                std::holds_alternative<ClearDepthStencil>(c))
                clears = true;
        }
    if (matching) started.store(true, std::memory_order_relaxed);
    if (!matching && !(clears && started.load(std::memory_order_relaxed))) return;
    const std::uint64_t s = sequence.fetch_add(1, std::memory_order_relaxed);
    const unsigned long long frame = stats::present_x.count.load(std::memory_order_relaxed);
    const auto say = [&](const char* format, auto... args) {
        if (budget.fetch_sub(1, std::memory_order_relaxed) <= 0) return;
        char line[384];
        std::snprintf(line, sizeof line, format, args...);
        BT_INFO("order", "s%llu q%p f%llu %s\n", (unsigned long long)s, queue, frame, line);
    };
    for (std::size_t li = 0; li < lists.size(); ++li) {
        const auto commands = lists[li]->commands();
        for (std::size_t ci = 0; ci < commands.size(); ++ci) {
            const Command& c = commands[ci];
            if (const auto* d = std::get_if<Dispatch>(&c); d && named(d->pipeline, name)) {
                say("L%zu c%zu dispatch %ux%ux%u %s", li, ci, d->x, d->y, d->z, name.substr(0, 150).c_str());
            } else if (const auto* d = std::get_if<Draw>(&c); d && named(d->pipeline, name)) {
                std::string rts;
                if (d->views)
                    for (std::uint32_t r = 0; r < d->views->render_target_count && r < 8; ++r)
                        if (const auto& t = d->views->render_targets[r]; t.resource) {
                            char one[64];
                            std::snprintf(one, sizeof one, " rt%u=%llx/m%u/l%u+%u", r, (unsigned long long)t.resource,
                                          t.mip, t.first_layer, t.layer_count);
                            rts += one;
                        }
                say("L%zu c%zu draw %u x%u %s%s", li, ci, d->count, d->instances, name.substr(0, 150).c_str(),
                    rts.c_str());
            } else if (const auto* e = std::get_if<ExecuteIndirect>(&c); e && e->pipeline && named(e->pipeline, name)) {
                say("L%zu c%zu indirect %s", li, ci, name.substr(0, 150).c_str());
            } else if (const auto* r = std::get_if<ClearRenderTarget>(&c)) {
                say("L%zu c%zu clear rt %llx/m%u/l%u+%u to %g %g %g %g", li, ci, (unsigned long long)r->target.resource,
                    r->target.mip, r->target.first_layer, r->target.layer_count, double(r->color[0]),
                    double(r->color[1]), double(r->color[2]), double(r->color[3]));
            } else if (const auto* u = std::get_if<ClearUnorderedAccess>(&c)) {
                say("L%zu c%zu clear uav %llx%s to %08x %08x %08x %08x", li, ci, (unsigned long long)u->view.resource,
                    u->view.buffer ? " (buffer)" : "", u->values[0], u->values[1], u->values[2], u->values[3]);
            } else if (const auto* z = std::get_if<ClearDepthStencil>(&c)) {
                say("L%zu c%zu clear ds %llx to %g", li, ci, (unsigned long long)z->target.resource, double(z->depth));
            } else if (const auto* w = std::get_if<LabelWait>(&c)) {
                say("L%zu c%zu wait label %llx >= %llx", li, ci, (unsigned long long)w->address,
                    (unsigned long long)w->reference);
            } else if (const auto* w = std::get_if<LabelWrite>(&c)) {
                say("L%zu c%zu write label %llx = %llx", li, ci, (unsigned long long)w->address,
                    (unsigned long long)w->value);
            }
        }
    }
}

inline ReplayResult VulkanQueue::execute(std::span<const CommandList* const> lists, const PinFn& pin,
                                         const std::shared_ptr<const CommandList>* owners) {
    ZoneScopedN("queue execute");
    order_trace(this, lists);
    if (submit_timeline::collect()) {
        submit_timeline::t_call_ns = submit_timeline::now_ns();
        submit_timeline::t_reason = submit_timeline::none;
    }
    if (pending_uploads && !pending_uploads->empty()) {
        std::vector<PendingUpload> uploads;
        uploads.swap(*pending_uploads);
        std::vector<const CommandList*> all;
        std::vector<std::shared_ptr<const CommandList>> all_owners;
        auto keeps = std::make_shared<std::vector<std::shared_ptr<void>>>();
        for (PendingUpload& u : uploads) {
            all_owners.push_back(std::make_shared<const CommandList>(std::move(u.list)));
            all.push_back(all_owners.back().get());
            keeps->push_back(u.keep);
        }
        all.insert(all.end(), lists.begin(), lists.end());
        for (std::size_t i = 0; i < lists.size(); ++i)
            all_owners.push_back(owners ? owners[i] : std::shared_ptr<const CommandList>());
        const PinFn with_uploads = [&pin, keeps]() -> std::shared_ptr<void> {
            return std::make_shared<std::pair<std::shared_ptr<void>, decltype(keeps)>>(pin ? pin() : nullptr, keeps);
        };
        const ReplayResult result = execute(std::span<const CommandList* const>(all), with_uploads, all_owners.data());
        context_.defer_call([keeps]() {});  // the staging buffers go once the GPU is past this submission
        return result;
    }
    // Outside state_mutex_; started on the compile pool, not compiled here (the batch is held until they are done)
    std::vector<std::shared_ptr<DeferredCompile>> compiles = context_.pending_compiles(lists);
    if (async_) {
        if (context_.is_device_lost()) return unsupported_because("the device is lost");
        Inbound item;
        Deferred& op = item.op.emplace();
        op.kind = Deferred::Kind::batch;
        op.lists.reserve(lists.size());
        for (std::size_t i = 0; i < lists.size(); ++i)
            op.lists.push_back(owners && owners[i] ? owners[i] : std::make_shared<const CommandList>(*lists[i]));
        if (pin) op.pins.push_back(pin());
        op.compiles = std::move(compiles);
        op.window_stage = context_.stage_window();
        trace_held_labels("a whole batch (async)", op.lists);
        enqueue(std::move(item));
        return ReplayResult::success;
    }
    ReplayResult result = ReplayResult::success;
    bool held = false;
    std::vector<std::shared_ptr<void>> retired;  // destroyed after state_mutex_ is released
    {
        std::lock_guard state(state_mutex_);
        if (!must_hold() && compiles.empty()) {
            std::optional<Deferred> rest;
            result = execute_split(lists, rest);
            if (rest) {
                if (pin) rest->pins.push_back(pin());
                trace_held_labels("the rest of a batch", rest->lists);
                hold(std::move(*rest));
                held = true;
            }
            report_labels();
        } else if (context_.is_device_lost()) {
            result = unsupported_because("the device is lost");
        } else {
            Deferred op;
            op.kind = Deferred::Kind::batch;
            op.lists.reserve(lists.size());
            for (std::size_t i = 0; i < lists.size(); ++i)
                op.lists.push_back(owners && owners[i] ? owners[i] : std::make_shared<const CommandList>(*lists[i]));
            if (pin) op.pins.push_back(pin());
            trace_held_labels(compiles.empty() ? "a whole batch (queue already holding)"
                                               : "a whole batch (its pipelines compiling)",
                              op.lists);
            if (!compiles.empty()) {
                ++compile_stats_.held;
                op.compiles = std::move(compiles);
            }
            hold(std::move(op));
            held = true;
        }
        if (labels_signaled_) {
            labels_signaled_ = false;
            held = true;  // label writes were submitted: what another queue holds for them may run now
        }
        drain_pins(retired);
    }
    retired.clear();
    if (held) context_.holds().pump_ready();  // a Signal may have been submitted since the check
    return result;
}

inline bool VulkanQueue::signal(VkSemaphore fence, std::uint64_t value, const PinFn& pin) {
    if (async_) {  // behind the batches in the inbox; a failure is reported when it is released
        Inbound item;
        Deferred& op = item.op.emplace();
        op.kind = Deferred::Kind::signal;
        op.fence = fence;
        op.value = value;
        if (pin) op.pins.push_back(pin());
        op.window_stage = context_.stage_window();
        enqueue(std::move(item));
        return true;
    }
    bool ok = true;
    std::vector<std::shared_ptr<void>> retired;
    {
        std::lock_guard state(state_mutex_);
        if (must_hold()) {
            Deferred op;
            op.kind = Deferred::Kind::signal;
            op.fence = fence;
            op.value = value;
            if (pin) op.pins.push_back(pin());
            hold(std::move(op));
        } else {
            ok = submit(VK_NULL_HANDLE, fence, value);
        }
        drain_pins(retired);
    }
    retired.clear();
    context_.holds().pump_ready();  // this Signal, or the hold above, may have made a held batch ready
    return ok;
}

inline void VulkanQueue::wait(VkSemaphore fence, std::uint64_t value, const PinFn& pin) {
    if (async_) {
        Inbound item;
        item.wait = fence;
        item.wait_value = value;
        if (pin) item.wait_pin = pin();
        enqueue(std::move(item));
        return;
    }
    std::vector<std::shared_ptr<void>> retired;  // fences whose submission has completed: released unlocked
    {
        std::lock_guard state(state_mutex_);
        waits_.push_back(fence);
        wait_values_.push_back(value);
        if (pin) wait_pins_.push_back(pin());
        drain_pins(retired);
    }
}

inline void VulkanQueue::marker(DebugMarker::Kind kind, const char* label) {
    if (async_) {
        Inbound item;
        Deferred& op = item.op.emplace();
        op.kind = Deferred::Kind::marker;
        op.marker_kind = kind;
        op.label = label ? label : "";
        enqueue(std::move(item));
        return;
    }
    std::vector<std::shared_ptr<void>> retired;
    std::lock_guard state(state_mutex_);
    drain_pins(retired);  // destroyed after the lock (reverse declaration order)
    if (!held_.empty()) {  // behind the held work, so behind it in the queue's labels too
        Deferred op;
        op.kind = Deferred::Kind::marker;
        op.marker_kind = kind;
        op.label = label ? label : "";
        hold(std::move(op));
        return;
    }
    marker_now(kind, label);
}

inline void VulkanQueue::destroy_khr_stages(std::vector<KhrInstanceStage>& stages) {
    for (const auto& stage : stages) {
        if (stage.memory) context_.vk.vkFreeMemory(context_.device(), stage.memory, nullptr);
        if (stage.buffer) context_.vk.vkDestroyBuffer(context_.device(), stage.buffer, nullptr);
    }
    stages.clear();
}

inline ReplayResult VulkanQueue::stage_khr_instances(const ReplayFunctions& vk, const BuildAccelerationStructure& build,
                                                     std::vector<KhrInstanceStage>& stages, VkDeviceAddress& address) {
    const auto& funcs = context_.vk;
    if (!funcs.vkCreateBuffer || !funcs.vkDestroyBuffer || !funcs.vkGetBufferMemoryRequirements ||
        !funcs.vkAllocateMemory || !funcs.vkFreeMemory || !funcs.vkBindBufferMemory || !funcs.vkMapMemory ||
        !funcs.vkUnmapMemory || !funcs.vkGetBufferDeviceAddress || !vk.host_at || !vk.buffer_at ||
        !build.instance_count)
        return BOOTYTRAP_UNSUPPORTED();
    const std::uint64_t bytes = 8ull * build.instance_count;
    const std::uint8_t* guest = nullptr;
    const HostReadStatus status = vk.host_at(build.instances_va, bytes, guest);
    if (status == HostReadStatus::not_cpu_written) return BOOTYTRAP_UNSUPPORTED();
    if (status != HostReadStatus::ok) return ReplayResult::invalid_copy;

    KhrInstanceStage stage{};
    const auto discard = [&] {
        if (stage.memory) funcs.vkFreeMemory(context_.device(), stage.memory, nullptr);
        if (stage.buffer) funcs.vkDestroyBuffer(context_.device(), stage.buffer, nullptr);
    };
    // Reuse a completed stage that is already large enough. A per-frame TLAS rebuild then reuses the same buffer
    // and memory instead of making a new vkAllocateMemory call every frame.
    for (auto it = khr_stage_pool_.begin(); it != khr_stage_pool_.end(); ++it) {
        if (it->size >= bytes) {
            stage = std::move(*it);
            khr_stage_pool_.erase(it);
            break;
        }
    }
    if (!stage.buffer) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                     VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        if (funcs.vkCreateBuffer(context_.device(), &info, nullptr, &stage.buffer) != VK_SUCCESS)
            return BOOTYTRAP_UNSUPPORTED();
        VkMemoryRequirements requirements{};
        funcs.vkGetBufferMemoryRequirements(context_.device(), stage.buffer, &requirements);
        const auto& memory = context_.occlusion_resolve_memory_;
        constexpr VkMemoryPropertyFlags host_flags =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const std::uint32_t type = first_memory_type(memory, requirements.memoryTypeBits, host_flags);
        if (type == UINT32_MAX) {
            discard();
            return BOOTYTRAP_UNSUPPORTED();
        }
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = type;
        if (funcs.vkAllocateMemory(context_.device(), &allocation, nullptr, &stage.memory) != VK_SUCCESS ||
            funcs.vkBindBufferMemory(context_.device(), stage.buffer, stage.memory, 0) != VK_SUCCESS) {
            discard();
            return BOOTYTRAP_UNSUPPORTED();
        }
        stage.size = bytes;
    }

    void* mapped = nullptr;
    if (funcs.vkMapMemory(context_.device(), stage.memory, 0, bytes, 0, &mapped) != VK_SUCCESS) {
        discard();
        return BOOTYTRAP_UNSUPPORTED();
    }
    // Validate and translate in one pass straight into the staging buffer; no second vector of addresses.
    for (std::uint32_t i = 0; i < build.instance_count; ++i) {
        std::uint64_t va = 0;
        std::memcpy(&va, guest + 8ull * i, sizeof(va));
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        std::uint64_t room = 64;  // one D3D12_RAYTRACING_INSTANCE_DESC
        if (!va || !vk.buffer_at(va, room, buffer, offset) || room < 64 || va > UINT64_MAX - vk.heap_base) {
            funcs.vkUnmapMemory(context_.device(), stage.memory);
            discard();
            return ReplayResult::invalid_copy;
        }
        const std::uint64_t device_address = vk.heap_base + va;
        std::memcpy(static_cast<std::uint8_t*>(mapped) + 8ull * i, &device_address, sizeof(device_address));
    }
    funcs.vkUnmapMemory(context_.device(), stage.memory);
    VkBufferDeviceAddressInfo device_address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    device_address.buffer = stage.buffer;
    stage.address = funcs.vkGetBufferDeviceAddress(context_.device(), &device_address);
    if (!stage.address) {
        discard();
        return BOOTYTRAP_UNSUPPORTED();
    }
    stages.push_back(std::move(stage));
    address = stages.back().address;
    return ReplayResult::success;
}

inline ReplayResult VulkanQueue::execute_now(std::span<const CommandList* const> lists) {
    ZoneScopedN("execute_now");
    BT_SECTION("queue.execute_now (replay, record, submit)");
    const std::int64_t record_ns = submit_timeline::on() ? submit_timeline::now_ns() : 0;
    if (context_.is_device_lost()) return unsupported_because("the device is lost");
    {
        ZoneScopedN("wait for room");
        if (!wait_for_room()) return BOOTYTRAP_UNSUPPORTED();
    }
    if (kind_ != QueueKind::direct)
        for (const auto* list : lists)
            for (const auto& command : list->commands())
                if (std::holds_alternative<ClearRenderTarget>(command) ||
                    std::holds_alternative<ClearDepthStencil>(command))
                    return BOOTYTRAP_UNSUPPORTED();
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    struct KhrGuard {
        VulkanQueue* queue;
        std::vector<KhrInstanceStage> stages;
        ~KhrGuard() { queue->recycle_khr_stages(stages); }
    } khr_guard{this};
    std::function<void(bool)> bindless_commit;
    // Lock hierarchy: resource_mutex_ -> tracker_mutex_ -> submit_mutex_.
    // Shared read-lock allows concurrent prepare() across queues; tracker_mutex_ is acquired lazily during
    // prepare() only if a list actually converts a depth24_as_float copy, and otherwise right before
    // bindless_prepare_/emit() through submit() so bindless flushes, layout emits, and submissions stay in order.
    std::shared_lock resource_lock(context_.resource_mutex_, std::defer_lock);
    {
        ZoneScopedN("resource lock wait");
        resource_lock.lock();
    }
    std::unique_lock tracker_lock(context_.tracker_mutex_, std::defer_lock);
    // Declared after tracker_lock so any early return after depth24_->prepare() retires uncommitted scratch/pools
    // with ticket 0 while tracker_lock is still held.
    struct Depth24Guard {
        Depth24Converter* d24 = nullptr;
        VkSemaphore progress = VK_NULL_HANDLE;
        bool active = false;
        ~Depth24Guard() {
            if (active && d24) d24->retire(progress, 0);
        }
    } depth24_guard{context_.depth24_.get(), progress_, false};
    struct ScratchGuard {  // the same for the copy scratch
        ScratchBuffers* scratch = nullptr;
        VkSemaphore progress = VK_NULL_HANDLE;
        bool active = false;
        ~ScratchGuard() {
            if (active && scratch) scratch->retire(progress, 0);
        }
    } scratch_guard{context_.scratch_.get(), progress_, false};
    const bool transfer_only = family_ == context_.transfer_only_family_;
    if (!transfer_only) bindless_commit = context_.bindless_commit_;
    // Kept between executions: prepare refills each list's entries in the storage the last execution left, where
    // making them fresh for every command was about half the layer's CPU cost per command (replay_cpu_bench).
    auto& prepared = prepared_;
    // Keep the storage from a larger batch. resize() down would destroy the unused entries and their vectors, so
    // a queue that sees 8 lists and then 1 in every frame would rebuild them on each execution. The loops below
    // use only the first lists.size() entries, so stale entries are never prepared, queried or emitted.
    if (prepared.size() < lists.size()) prepared.resize(lists.size());
    ReplayFunctions replay = context_.replay_;
    replay.queue_stages = kind_ == QueueKind::copy      ? detail::queue_stages_copy
                          : kind_ == QueueKind::compute ? detail::queue_stages_compute
                                                        : 0;
    replay.prepare_khr_instances = [this, &replay, &khr_guard](const BuildAccelerationStructure& build,
                                                               VkDeviceAddress& address) {
        return stage_khr_instances(replay, build, khr_guard.stages, address);
    };
    std::uint64_t captures = 0;
    for (const auto* list : lists)
        for (const auto& command : list->commands())
            if (const auto* p = std::get_if<Predication>(&command); p && p->buffer) ++captures;
    std::unique_ptr<PredicateReducer::Batch> batch;
    std::unique_ptr<PredicatedBufferCopier::Batch> copy_batch;
    std::unique_ptr<IndirectDispatchCounter::Batch> counted_batch;
    if (captures) {
        if (kind_ == QueueKind::copy || !context_.predicate_reducer_ || family_ != context_.predicate_family_)
            return BOOTYTRAP_UNSUPPORTED();
        // The helper's lazy pipeline is shared by queues. Serialize preparation with the tracker lock,
        // retaining main's resource -> tracker -> submit lock order through emit and submission.
        if (!tracker_lock.owns_lock()) { ZoneScopedN("tracker lock wait"); tracker_lock.lock(); }
        batch = context_.predicate_reducer_->batch(captures);
        if (!batch) return BOOTYTRAP_UNSUPPORTED();
        replay.prepare_predicate = [&](VkBuffer buffer, VkDeviceSize offset, PredicateCapture& out) {
            return batch->prepare(buffer, offset, out);
        };
        replay.capture_predicate = [&](VkCommandBuffer cb, const PredicateCapture& p) {
            context_.predicate_reducer_->capture(cb, p);
        };
        if (context_.predicated_copier_) {
            copy_batch = context_.predicated_copier_->batch();
            replay.prepare_predicated_copy = [&](VkBuffer source, VkBuffer destination, VkDeviceSize src,
                                                 VkDeviceSize dst, VkDeviceSize size,
                                                 std::vector<PredicatedCopyDispatch>& out) {
                return copy_batch->prepare(source, destination, src, dst, size, out);
            };
            replay.emit_predicated_copy = [&](VkCommandBuffer cb, const std::vector<PredicatedCopyDispatch>& jobs) {
                context_.predicated_copier_->emit(cb, jobs);
            };
        }
    }
    if (context_.scratch_) {
        replay.copy_scratch = [this, &tracker_lock, &scratch_guard](VkDeviceSize bytes, VkBuffer& buffer,
                                                                    VkDeviceSize& offset) {
            if (!tracker_lock.owns_lock()) { ZoneScopedN("tracker lock wait"); tracker_lock.lock(); }
            if (!scratch_guard.active) {
                context_.scratch_->collect();
                scratch_guard.active = true;
            }
            return context_.scratch_->get(bytes, buffer, offset);
        };
    }
    if (kind_ != QueueKind::copy && context_.counted_dispatch_) {
        replay.prepare_counted_dispatch = [this, &tracker_lock, &counted_batch](
            VkBuffer args, VkDeviceSize args_offset, VkBuffer count, VkDeviceSize count_offset,
            std::uint32_t stride, std::uint32_t maximum, CountedDispatch& out) {
            // Pipeline creation is lazy and shared across queues; serialize it with other replay preparation.
            if (!tracker_lock.owns_lock()) { ZoneScopedN("tracker lock wait"); tracker_lock.lock(); }
            if (!counted_batch) counted_batch = context_.counted_dispatch_->batch();
            return counted_batch->prepare(args, args_offset, count, count_offset, stride, maximum, out);
        };
        replay.emit_counted_dispatch = [this](VkCommandBuffer cb, const CountedDispatch& job) {
            context_.counted_dispatch_->emit(cb, job);
        };
    }
    if (kind_ != QueueKind::copy && context_.title_detile_) {
        replay.emit_detile = [this, base = replay.heap_base](VkCommandBuffer cb, VkBuffer buffer, VkDeviceSize offset,
                                                             const DetileToBuffer& d) {
            context_.title_detile_->emit(cb, base, buffer, offset, d);
        };
    }
    if (context_.depth24_ && !transfer_only) {
        replay.depth24_prepare = [this, &tracker_lock, &depth24_guard](Depth24Job& job,
                                                                       std::vector<Depth24Job>& parts) {
            if (!tracker_lock.owns_lock()) { ZoneScopedN("tracker lock wait"); tracker_lock.lock(); }
            ZoneScopedN("depth24 prepare");
            if (!depth24_guard.active) {
                context_.depth24_->collect();
                depth24_guard.active = true;
            }
            return context_.depth24_->prepare(job, parts);
        };
    }
    const auto& occlusion_memory = context_.occlusion_resolve_memory_;
    const bool can_resolve_occlusion = occlusion_memory.memoryTypeCount != 0;
    if (can_resolve_occlusion) {
        replay.sum_occlusion = [this](VkCommandBuffer cb, VkQueryPool pool, std::uint32_t first,
                                      std::uint32_t count, VkBuffer dst, VkDeviceSize offset) {
            occlusion_resolve_->sum(cb, pool, first, count, dst, offset);
        };
        replay.resolve_binary_occlusion = [this](VkCommandBuffer cb, VkQueryPool pool, std::uint32_t first,
                                                  std::uint32_t count, VkBuffer dst, VkDeviceSize offset) {
            occlusion_resolve_->normalize(cb, pool, first, count, dst, offset);
        };
        replay.sum_statistics = [this](VkCommandBuffer cb, VkQueryPool pool, VkQueryPool mesh_pool,
                                       const std::uint8_t* mesh, std::uint32_t first, std::uint32_t count,
                                       VkBuffer dst, VkDeviceSize offset) {
            occlusion_resolve_->sum_statistics(cb, pool, mesh_pool, mesh, first, count, dst, offset);
        };
        replay.sum_binary_occlusion = [this](VkCommandBuffer cb, VkQueryPool pool, std::uint32_t first,
                                             std::uint32_t count, VkBuffer dst, VkDeviceSize offset) {
            occlusion_resolve_->sum_binary(cb, pool, first, count, dst, offset);
        };
    }
    const auto resolve = [this](ResourceId id) { return context_.resolve(id); };
    std::uint32_t segments = 0, statistics_segments = 0;
    bool has_queries = false;
    for (std::size_t i = 0; i < lists.size(); ++i) {
        ZoneScopedN("prepare list");
        const auto result = prepare(*lists[i], resolve, replay, prepared[i], can_resolve_occlusion);
        if (result != ReplayResult::success) return result;
        if (prepared[i].segment_count > UINT32_MAX - segments ||
            prepared[i].statistics_segment_count > UINT32_MAX - statistics_segments)
            return BOOTYTRAP_UNSUPPORTED();
        segments += prepared[i].segment_count;
        statistics_segments += prepared[i].statistics_segment_count;
        has_queries = has_queries || !prepared[i].queries.empty();
    }
    const auto segment_pool = [this](VkQueryType type, std::uint32_t count,
                                     std::shared_ptr<OcclusionSegmentPool>& out) {
        const auto& vk = context_.vk;
        if (!vk.vkCreateQueryPool || !vk.vkDestroyQueryPool) return false;
        out = std::make_shared<OcclusionSegmentPool>();
        out->device = context_.device();
        out->destroy = vk.vkDestroyQueryPool;
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = type;
        info.queryCount = count;
        // The counters of a D3D12 pipeline-statistics heap, in D3D12_QUERY_DATA_PIPELINE_STATISTICS order.
        if (type == VK_QUERY_TYPE_PIPELINE_STATISTICS) info.pipelineStatistics = 0x7ff;
        return vk.vkCreateQueryPool(out->device, &info, nullptr, &out->pool) == VK_SUCCESS;
    };
    std::shared_ptr<OcclusionSegmentPool> physical, statistics;
    if (segments && !segment_pool(VK_QUERY_TYPE_OCCLUSION, segments, physical)) return BOOTYTRAP_UNSUPPORTED();
    // Without the compute helper a split query could not be summed: leave statistics queries whole, as before
    // (QueryReplay::plan refuses a list whose statistics query holds a mesh draw then).
    if (statistics_segments && can_resolve_occlusion) {
        if (!segment_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS, statistics_segments, statistics))
            return BOOTYTRAP_UNSUPPORTED();
        for (const auto& list : prepared)
            statistics->mesh.insert(statistics->mesh.end(), list.statistics_mesh.begin(),
                                    list.statistics_mesh.end());
        if (std::find(statistics->mesh.begin(), statistics->mesh.end(), 1) == statistics->mesh.end()) {
            statistics->mesh.clear();
        } else {
            // The counters a mesh draw allows (VUID-vkCmdDrawMeshTasksEXT-pipelineStatistics-07076): clipping
            // invocations and primitives, fragment and compute invocations (D3D-291).
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
            info.queryCount = statistics_segments;
            info.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
            if (context_.vk.vkCreateQueryPool(statistics->device, &info, nullptr, &statistics->mesh_pool) !=
                VK_SUCCESS)
                return BOOTYTRAP_UNSUPPORTED();
        }
    }
    // QueryReplay::plan() reads QueryPool::ended / occlusion and QueryReplay::commit() writes them after
    // resource_lock is unlocked. Hold tracker_mutex_ across plan -> emit -> submit -> commit so concurrent queues
    // see submission-order query state and remove_query_pool() waits until commit finishes.
    if (has_queries && !tracker_lock.owns_lock()) { ZoneScopedN("tracker lock wait"); tracker_lock.lock(); }
    QueryReplay queries;
    std::uint32_t base = 0, statistics_base = 0;
    {
        ZoneScopedN("query plan");
        for (std::size_t i = 0; i < lists.size(); ++i) {
            auto& list = prepared[i];
            const auto result = queries.plan(list, physical, base, can_resolve_occlusion, statistics, statistics_base);
            if (result != ReplayResult::success) return result;
            base += list.segment_count;
            statistics_base += list.statistics_segment_count;
        }
    }
    if (queries.needs_sum || queries.needs_binary || queries.needs_statistics_sum || queries.needs_sum_binary) {
        if (!occlusion_resolve_) {
            auto helper = std::make_unique<OcclusionResolve>(context_.vk, context_.device());
            if (!helper->initialize(occlusion_memory)) return BOOTYTRAP_UNSUPPORTED();
            occlusion_resolve_ = std::move(helper);
        }
        if (!occlusion_resolve_->prepare(queries.needs_sum, queries.needs_binary, queries.needs_statistics_sum,
                                         queries.needs_sum_binary))
            return BOOTYTRAP_UNSUPPORTED();
    }

    CommandSlot* slot;
    {
        ZoneScopedN("acquire command buffer");
        slot = acquire();
    }
    if (!slot) return BOOTYTRAP_UNSUPPORTED();
    slot->khr_instances = std::move(khr_guard.stages);  // freed when this slot is reused
    khr_guard.stages.clear();
    command_buffer = slot->buffer;
    // MoltenVK writes a timestamp at the end of a Metal encoder and resolves it with a blit that nothing orders
    // after that write, so a copy in the same or the next command buffer reads the old value (docs section 4.6).
    // An event set and waited for in this command buffer orders it after this submission's timestamps; a wait for
    // this queue's previous submission orders it after earlier ones still running.
    bool ordered_timestamps = false;
    const auto& events = context_.vk;
    if (context_.order_timestamp_copies() && events.vkCreateEvent && events.vkDestroyEvent && events.vkResetEvent &&
        events.vkCmdSetEvent && events.vkCmdWaitEvents)
        replay.order_timestamp_copy = [this, slot, &ordered_timestamps](VkCommandBuffer cb) {
            const VkEvent event = take_event();
            if (!event) return;
            slot->events.push_back(event);
            const auto& vk = context_.vk;
            vk.vkCmdSetEvent(cb, event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            vk.vkCmdWaitEvents(cb, 1, &event, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, nullptr, 0, nullptr, 0, nullptr);
            ordered_timestamps = true;
        };
    const auto discard = [&] {
        if (context_.vk.vkResetCommandBuffer(command_buffer, 0) == VK_SUCCESS) slot->ticket = 0;
    };
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (context_.vk.vkBeginCommandBuffer(command_buffer, &begin) != VK_SUCCESS) {
        discard();
        return BOOTYTRAP_UNSUPPORTED();
    }
#if defined(TRACY_ENABLE)
    {  // Tracy's GPU zones for this command buffer (diag/tracy_gpu.h): earlier results in, this thread's context set
        std::lock_guard lock(tracy_mutex_);
        if (!tracy_tried_) {
            tracy_tried_ = true;
            static std::atomic<int> made{0};
            const char* kinds[] = {"direct", "compute", "copy"};
            char name[48];
            std::snprintf(name, sizeof(name), "%s queue %d", kinds[int(kind_)], made.fetch_add(1));
            tracy_ctx_ = tracy_gpu::make(name);
        }
        if (tracy_ctx_) TracyVkCollect(tracy_ctx_, command_buffer);
    }
    tracy_gpu::ctx = tracy_ctx_;
    tracy_gpu::cmd = command_buffer;
    struct TracyRecording {
        ~TracyRecording() {
            tracy_gpu::end_kinds();
            tracy_gpu::ctx = nullptr;
        }
    } tracy_recording;
#endif
    slot->timed = false;
    if (gpu_time_on() && context_.timestamp_period() > 0) {
        if (!slot->timing) {
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = 2;
            if (context_.vk.vkCreateQueryPool(context_.device(), &info, nullptr, &slot->timing) != VK_SUCCESS)
                slot->timing = VK_NULL_HANDLE;
        }
        if (slot->timing) {
            context_.vk.vkCmdResetQueryPool(command_buffer, slot->timing, 0, 2);
            context_.vk.vkCmdWriteTimestamp(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slot->timing, 0);
        }
    }
    if (!tracker_lock.owns_lock()) { ZoneScopedN("tracker lock wait"); tracker_lock.lock(); }
    bool bindless_ready = true;
    if (!transfer_only && context_.bindless_prepare_) {
        ZoneScopedN("bindless prepare");
        bindless_ready = context_.bindless_prepare_(command_buffer);
    }
    if (!bindless_ready) {
        const bool ended = context_.vk.vkEndCommandBuffer(command_buffer) == VK_SUCCESS;
        resource_lock.unlock();
        const bool submitted = ended && submit(command_buffer, VK_NULL_HANDLE, 0);
        if (!submitted) discard();
        if (depth24_guard.active) {
            context_.depth24_->retire(progress_, 0);
            depth24_guard.active = false;
        }
        if (scratch_guard.active) {
            context_.scratch_->retire(progress_, 0);
            scratch_guard.active = false;
        }
        if (bindless_commit) bindless_commit(submitted);
        tracker_lock.unlock();
        return BOOTYTRAP_UNSUPPORTED();
    }
    replay.bindless_set = context_.bindless_current_ ? context_.bindless_current_() : VK_NULL_HANDLE;
    const bool bindless_uploaded = std::exchange(context_.bindless_upload_pending_, false);
    // The live tracker, rolled back if the submit fails: a copy per execute costs O(images) and title texture
    // refreshes execute once per texture (sp83: 9 s frames at ~14k images)
    LayoutTracker& next_tracker = context_.tracker_;
    {
        ZoneScopedN("tracker begin");
        next_tracker.begin();
    }
    // Bindless images that may already be visible to shaders are initialized on a submission that runs shaders.
    // initialize() zeroes committed storage images and only transitions sparse images.
    bool runs_shaders = false;
    for (const CommandList* list : lists)
        for (const auto& command : list->commands())
            runs_shaders |= std::holds_alternative<Dispatch>(command) || std::holds_alternative<Draw>(command) ||
                            std::holds_alternative<ExecuteIndirect>(command);
    std::vector<ResourceId> storage_images;
    std::vector<VulkanContext::PendingZero> zero_buffers;
    {
        std::lock_guard lock(context_.storage_mutex_);
        if (context_.storage_init_semaphore_ && context_.storage_init_semaphore_ != progress_ &&
            context_.storage_init_version_ != storage_init_seen_) {
            waits_.push_back(context_.storage_init_semaphore_);
            wait_values_.push_back(context_.storage_init_value_);
            storage_init_seen_ = context_.storage_init_version_;
        }
        // The set this submission binds may be a new generation whose table another queue's submission uploads:
        // wait for that one, as for the storage images (the table's buffers are used by one queue family only:
        // every D3D12 queue of the device is made in info.queue_family).
        if (context_.bindless_upload_semaphore_ && context_.bindless_upload_semaphore_ != progress_ &&
            context_.bindless_upload_version_ != bindless_upload_seen_) {
            waits_.push_back(context_.bindless_upload_semaphore_);
            wait_values_.push_back(context_.bindless_upload_value_);
        }
        bindless_upload_seen_ = context_.bindless_upload_version_;
        if (kind_ != QueueKind::copy && runs_shaders)
            storage_images.assign(context_.storage_pending_.begin(), context_.storage_pending_.end());
        if (!storage_images.empty()) context_.storage_pending_.clear();
        zero_buffers.swap(context_.zero_pending_);  // any queue can fill a buffer
    }
    for (const auto& zero : zero_buffers)
        context_.vk.vkCmdFillBuffer(command_buffer, zero.buffer, 0, VK_WHOLE_SIZE, 0);
    if (!zero_buffers.empty()) {
        VkMemoryBarrier filled{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        filled.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        filled.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        context_.vk.vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &filled, 0, nullptr, 0, nullptr);
    }
    for (const ResourceId id : storage_images) {
        const ResourceBinding* image = context_.resolve(id);
        if (!image || !image->image) continue;
        const VkImageSubresourceRange range{image->aspects, 0, image->mip_levels, 0, image->array_layers};
        auto pieces = detail::current(&next_tracker, id, range, VK_IMAGE_LAYOUT_UNDEFINED);
        detail::initialize(replay, command_buffer, *image, id, pieces, VK_IMAGE_LAYOUT_GENERAL, &next_tracker);
    }
    bool wrote_readback = false;
    VkPipelineStageFlags2 readback_stages = 0;
    std::uint32_t open_labels = 0;  // events may span the lists of one ExecuteCommandLists
    slot->serials.clear();
    if (gpu_time_on()) gpu_markers::emitted = &slot->serials;
    slot->boundary_times.tags.clear();
    if (gpu_time_draws() && gpu_markers::on() && context_.timestamp_period() > 0) {
        std::uint32_t need = 0;
        for (const CommandList* list : lists) need += std::uint32_t(list->commands().size()) + 1;
        auto& bt = slot->boundary_times;
        if (need > bt.capacity && slot->boundary) {
            context_.vk.vkDestroyQueryPool(context_.device(), slot->boundary, nullptr);
            slot->boundary = VK_NULL_HANDLE;
        }
        if (!slot->boundary) {
            std::uint32_t capacity = 256;
            while (capacity < need) capacity *= 2;
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = capacity;
            bt.capacity = context_.vk.vkCreateQueryPool(context_.device(), &info, nullptr, &slot->boundary) == VK_SUCCESS
                              ? capacity
                              : 0;
            if (!bt.capacity) slot->boundary = VK_NULL_HANDLE;
        }
        if (slot->boundary) {
            context_.vk.vkCmdResetQueryPool(command_buffer, slot->boundary, 0, bt.capacity);
            bt.pool = slot->boundary;
            bt.write_timestamp = context_.vk.vkCmdWriteTimestamp;
            gpu_markers::boundary_times = &bt;
        }
    }
    // The performance overlay's GPU time by kind: a pool big enough for a timestamp at every command and the end
    slot->kind_times.kinds.clear();
    slot->kind_times.current = gpu_kinds::kNone;
    if (gpu_kinds::on() && context_.timestamp_period() > 0) {
        std::uint32_t need = 2;
        for (const CommandList* list : lists) need += std::uint32_t(list->commands().size());
        auto& kt = slot->kind_times;
        if (need > kt.capacity && kt.pool) {
            context_.vk.vkDestroyQueryPool(context_.device(), kt.pool, nullptr);
            kt.pool = VK_NULL_HANDLE;
            kt.capacity = 0;
        }
        if (!kt.pool) {
            std::uint32_t capacity = 64;
            while (capacity < need) capacity *= 2;
            VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = capacity;
            if (context_.vk.vkCreateQueryPool(context_.device(), &info, nullptr, &kt.pool) == VK_SUCCESS)
                kt.capacity = capacity;
            else
                kt.pool = VK_NULL_HANDLE;
        }
        if (kt.pool) {
            context_.vk.vkCmdResetQueryPool(command_buffer, kt.pool, 0, kt.capacity);
            kt.write = context_.vk.vkCmdWriteTimestamp;
            gpu_kinds::times = &kt;
        }
    }
    std::vector<std::function<void()>> tree_completed;
    gpu_markers::tree_completed = &tree_completed;
    for (std::size_t i = 0; i < lists.size(); ++i) {
        const auto& list = prepared[i];
        gpu_markers::recording_queue = this;
        {
            ZoneScopedN("record list");
            BT_TRACY_GPU_ZONE("command list");
            emit(list, command_buffer, replay, &next_tracker, &open_labels);
            tracy_gpu::end_kinds();
        }
        gpu_markers::recording_queue = nullptr;
        wrote_readback |= list.wrote_readback;
        readback_stages |= list.readback_src_stages;
    }
    gpu_markers::tree_completed = nullptr;
    gpu_markers::emitted = nullptr;
    gpu_markers::boundary_times = nullptr;
    if (gpu_kinds::times) {
        gpu_kinds::finish(command_buffer, *gpu_kinds::times);
        gpu_kinds::times = nullptr;
    }
    close_labels(command_buffer, replay, open_labels);
    // Only flush GPU writes to the host domain when this batch actually wrote to a readback buffer.
    if (wrote_readback) {
        const VkPipelineStageFlags2 allowed = queue_supported_stages(kind_);
        VkPipelineStageFlags2 src_stages = readback_stages & allowed;
        if (!src_stages) src_stages = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        const bool copy_only =
            (src_stages & ~(VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT)) == 0;
        const VkAccessFlags2 src_access =
            copy_only ? VK_ACCESS_2_TRANSFER_WRITE_BIT : VK_ACCESS_2_MEMORY_WRITE_BIT;

        if (context_.vk.vkCmdPipelineBarrier2) {
            VkMemoryBarrier2 host{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            host.srcStageMask = src_stages;
            host.srcAccessMask = src_access;
            host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &host;
            context_.vk.vkCmdPipelineBarrier2(command_buffer, &dep);
        } else {
            const VkPipelineStageFlags legacy_src =
                copy_only ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            host.srcAccessMask = copy_only ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_MEMORY_WRITE_BIT;
            host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            context_.vk.vkCmdPipelineBarrier(command_buffer, legacy_src, VK_PIPELINE_STAGE_HOST_BIT,
                                             0, 1, &host, 0, nullptr, 0, nullptr);
        }
    }
    if (slot->timing && gpu_time_on() && context_.timestamp_period() > 0) {
        context_.vk.vkCmdWriteTimestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, slot->timing, 1);
        slot->timed = true;
    }
    const bool ended = context_.vk.vkEndCommandBuffer(command_buffer) == VK_SUCCESS;
    resource_lock.unlock();  // release resource_mutex_ before vkQueueSubmit while keeping tracker_lock held
    const bool wait_previous = ordered_timestamps && submitted_;
    if (wait_previous) {
        waits_.push_back(progress_);
        wait_values_.push_back(submitted_);
    }
    for (const CommandList* list : lists)
        for (const Command& command : list->commands())
            if (const auto* write = std::get_if<LabelWrite>(&command)) label_writes_.push_back(*write);
    if (submit_timeline::collect()) {
        slot->tl_call = submit_timeline::t_call_ns ? submit_timeline::t_call_ns : record_ns;
        slot->tl_record = record_ns;
        slot->tl_submit = submit_timeline::now_ns();
        slot->tl_reason = submit_timeline::t_reason;
        slot->tl_lists = std::uint32_t(lists.size());
    }
    bool submitted;
    {
        ZoneScopedN("submit");
        submitted = ended && submit(command_buffer, VK_NULL_HANDLE, 0);
    }
    label_writes_.clear();
    if (submitted)
        for (auto& completed : tree_completed) context_.defer_call(std::move(completed));
    if (!submitted && (!storage_images.empty() || !zero_buffers.empty())) {
        // not initialized after all: try again with the next submission
        std::lock_guard lock(context_.storage_mutex_);
        context_.storage_pending_.insert(storage_images.begin(), storage_images.end());
        context_.zero_pending_.insert(context_.zero_pending_.end(), zero_buffers.begin(), zero_buffers.end());
    }
    if (submitted && (!storage_images.empty() || !zero_buffers.empty())) {
        std::lock_guard lock(context_.storage_mutex_);
        context_.storage_init_semaphore_ = progress_;
        context_.storage_init_value_ = submitted_;
        ++context_.storage_init_version_;
        storage_init_seen_ = context_.storage_init_version_;
    }
    if (submitted && bindless_uploaded) {
        std::lock_guard lock(context_.storage_mutex_);
        context_.bindless_upload_semaphore_ = progress_;
        context_.bindless_upload_value_ = submitted_;
        ++context_.bindless_upload_version_;
        bindless_upload_seen_ = context_.bindless_upload_version_;
    }
    if (wait_previous && !submitted && !waits_.empty()) {  // a failed submit keeps the waits for the next one
        waits_.pop_back();
        wait_values_.pop_back();
    }
    ZoneNamedN(after_submit_zone, "after submit (commits, retires)", true);
    if (submitted) {
        next_tracker.commit();
        slot->predicate = std::move(batch);
        slot->predicated_copy = std::move(copy_batch);
        slot->counted_dispatch = std::move(counted_batch);
        queries.commit();
        slot->segments = std::move(queries.retained);
    } else {
        next_tracker.rollback();
        discard();
    }
    if (depth24_guard.active) {
        context_.depth24_->retire(progress_, submitted ? submitted_ : 0);
        depth24_guard.active = false;
    }
    if (scratch_guard.active) {
        context_.scratch_->retire(progress_, submitted ? submitted_ : 0);
        scratch_guard.active = false;
    }
    // Under tracker_mutex_, so no other flush comes between this submit and the set's note of whether it reached
    // the queue (it keeps a single upload obligation).
    if (bindless_commit) bindless_commit(submitted);
    tracker_lock.unlock();
    if (!submitted)
        return unsupported_because(context_.is_device_lost() ? "the device is lost" : "the queue submit failed");
    return ReplayResult::success;
}

inline void VulkanQueue::marker_now(DebugMarker::Kind kind, const char* label) {
    const DebugLabelFunctions& f = context_.labels_;
    if (!f.complete()) return;
    if (kind == DebugMarker::Kind::end && !open_labels_) return;
    VkDebugUtilsLabelEXT info{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    info.pLabelName = label ? label : "";
    std::lock_guard lock(context_.submit_mutex());
    if (kind == DebugMarker::Kind::set) {
        f.queue_insert(queue_, &info);
    } else if (kind == DebugMarker::Kind::begin) {
        f.queue_begin(queue_, &info);
        ++open_labels_;
    } else {
        f.queue_end(queue_);
        --open_labels_;
    }
}

inline ReplayResult VulkanQueue::execute_split(std::span<const CommandList* const> input, std::optional<Deferred>& rest) {
    std::deque<CommandList> tails;  // the parts after a GPU wait, alive until submitted
    std::vector<const CommandList*> lists(input.begin(), input.end());
    ReplayResult result = ReplayResult::success;
    const auto note = [&](ReplayResult r) {
        if (result == ReplayResult::success) result = r;
    };
    std::size_t skip = 0;  // label waits at the head of lists[0] whose GPU wait is already attached
    for (bool cut = true; cut;) {
        cut = false;
        for (std::size_t li = 0; li < lists.size() && !cut; ++li) {
            const auto commands = lists[li]->commands();
            for (std::size_t ci = 0; ci < commands.size(); ++ci) {
                if (const auto* e = std::get_if<ExecuteIndirect>(&commands[ci]);
                    e && e->kind == IndirectKind::dispatch && e->pipeline && probes_pipeline(e->pipeline)) {
                    std::array<std::uint32_t, 35> data{};
                    std::copy(e->user_data.begin(), e->user_data.end(), data.begin());
                    BT_WARN_FIRST(32, "probe", "ExecuteIndirect %s (up to %u dispatches)\n",
                                  gpu_markers::pipeline_name(e->pipeline).c_str(), e->max_count);
                    gpu_markers::probe_inputs(data, e->pipeline);
                }
                if (const auto* d = std::get_if<Dispatch>(&commands[ci]); d && probes(*d)) {
                    std::array<std::uint32_t, 35> data{};
                    std::copy(d->user_data.begin(), d->user_data.end(), data.begin());
                    data[32] = d->x;
                    data[33] = d->y;
                    data[34] = d->z;
                    BT_WARN_FIRST(32, "probe", "dispatch %s (%u x %u x %u), recorded from the title's call at %p\n",
                                  gpu_markers::pipeline_name(d->pipeline).c_str(), d->x, d->y, d->z, d->call_site);
                    gpu_markers::probe_inputs(data, d->pipeline);
                }
                // a dispatch, or an indirect one as the hang dump takes it: its arguments' address in x, y and z = ~0
                std::optional<Dispatch> as_dispatch;
                if (capture_specs().empty()) {
                } else if (const auto* d = std::get_if<Dispatch>(&commands[ci])) {
                    as_dispatch = *d;
                } else if (const auto* e = std::get_if<ExecuteIndirect>(&commands[ci]);
                           e && e->kind == IndirectKind::dispatch && e->pipeline) {
                    as_dispatch = Dispatch{e->pipeline, e->user_data, std::uint32_t(e->argument_va),
                                           std::uint32_t(e->argument_va >> 32), ~0u};
                }
                if (const Dispatch* d = as_dispatch ? &*as_dispatch : nullptr) {
                    if (const int k = captures(*d); k >= 0) {
                        CommandList prefix, tail;
                        lists[li]->split(ci, prefix, tail);
                        std::vector<const CommandList*> now(lists.begin(), lists.begin() + std::ptrdiff_t(li));
                        if (!prefix.commands().empty()) now.push_back(&prefix);
                        if (!now.empty()) note(execute_now(now));
                        const Dispatch captured = *d;
                        capture_dispatch(captured, k);  // returns only when other entries are still to come
                        // the batch goes on from the captured dispatch, which now runs
                        tails.push_back(std::move(tail));
                        std::vector<const CommandList*> next{&tails.back()};
                        next.insert(next.end(), lists.begin() + std::ptrdiff_t(li) + 1, lists.end());
                        lists = std::move(next);
                        skip = 0;
                        cut = true;
                        break;
                    }
                }
                const auto* wait = std::get_if<LabelWait>(&commands[ci]);
                if (!wait) continue;
                if (skip) {
                    --skip;
                    continue;
                }
                if (wait->comparison == kLabelAlways || label_met(*wait)) {
                    ++label_stats_.met;
                    static auto& met = stats::named("label_waits.met_when_reached");
                    met.fetch_add(1, std::memory_order_relaxed);
                    // CPU-written title textures written since the batch's fills, refilled here: the batch's own
                    // uploads run first in it, before this wait, while the GPU commands after it read them
                    static const bool refresh = sw::get(sw::CPU_TEXTURE_LABEL_REFRESH);
                    if (refresh && wait->comparison != kLabelAlways && refresh_cpu_textures_at_label) {
                        std::vector<PendingUpload> ups;
                        auto* const saved = pending_uploads;
                        pending_uploads = &ups;
                        refresh_cpu_textures_at_label(wait->address);
                        pending_uploads = saved;
                        if (!ups.empty()) {
                            CommandList prefix, tail;
                            const std::size_t at = lists[li]->split(ci, prefix, tail);
                            std::size_t waits_before = 0;  // already passed: the rescan of the tail skips them
                            for (std::size_t k = at; k < ci; ++k)
                                waits_before += std::holds_alternative<LabelWait>(commands[k]);
                            std::vector<const CommandList*> now(lists.begin(), lists.begin() + std::ptrdiff_t(li));
                            if (!prefix.commands().empty()) now.push_back(&prefix);
                            auto keeps = std::make_shared<std::vector<std::shared_ptr<void>>>();
                            for (PendingUpload& u : ups) {
                                now.push_back(&u.list);
                                keeps->push_back(u.keep);
                            }
                            note(execute_now(now));
                            context_.defer_call([keeps]() {});  // the staging goes once the GPU is past it
                            tails.push_back(std::move(tail));
                            std::vector<const CommandList*> next{&tails.back()};
                            next.insert(next.end(), lists.begin() + std::ptrdiff_t(li) + 1, lists.end());
                            lists = std::move(next);
                            skip = waits_before;
                            cut = true;
                            break;
                        }
                    }
                    continue;
                }
                const VkSemaphore semaphore =
                    label_wait_on_semaphore(*wait) ? context_.label_semaphore(wait->address) : VK_NULL_HANDLE;
                CommandList prefix, tail;
                const std::size_t at = lists[li]->split(ci, prefix, tail);
                std::vector<const CommandList*> now(lists.begin(), lists.begin() + std::ptrdiff_t(li));
                if (!prefix.commands().empty()) now.push_back(&prefix);
                if (!now.empty()) note(execute_now(now));
                if (semaphore && !context_.holds().pending(semaphore, wait->reference)) {
                    note_label_wait_on_high(*wait, context_.holds().signaled_value(semaphore));
                    waits_.push_back(semaphore);
                    wait_values_.push_back(wait->reference);
                    ++label_stats_.gpu_waits;
                    static auto& gpu = stats::named("label_waits.gpu");
                    gpu.fetch_add(1, std::memory_order_relaxed);
                    tails.push_back(std::move(tail));
                    std::vector<const CommandList*> next{&tails.back()};
                    next.insert(next.end(), lists.begin() + std::ptrdiff_t(li) + 1, lists.end());
                    lists = std::move(next);
                    // This wait and the met ones a query moved the cut back over are at the tail's head
                    skip = 1;
                    for (std::size_t k = at; k < ci; ++k) skip += std::holds_alternative<LabelWait>(commands[k]);
                    cut = true;
                    break;
                }
                if (!semaphore) {
                    static auto& memory = stats::named("label_waits.memory_only");
                    memory.fetch_add(1, std::memory_order_relaxed);
                }
                Deferred op;
                op.kind = Deferred::Kind::batch;
                op.lists.push_back(std::make_shared<const CommandList>(std::move(tail)));
                for (std::size_t lj = li + 1; lj < lists.size(); ++lj)
                    op.lists.push_back(std::make_shared<const CommandList>(*lists[lj]));
                op.label_wait = *wait;
                op.label_semaphore = semaphore;
                op.held_at = std::chrono::steady_clock::now();
                ++label_stats_.held;
                static auto& held = stats::named("label_waits.held");
                held.fetch_add(1, std::memory_order_relaxed);
                rest = std::move(op);
                return result;
            }
        }
    }
    if (!lists.empty()) note(execute_now(lists));
    return result;
}

} // namespace bootytrap
