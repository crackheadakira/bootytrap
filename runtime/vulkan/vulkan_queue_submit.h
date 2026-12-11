// VulkanQueue: construction and teardown, command buffer slots, and submission.
#pragma once

#include "vulkan/vulkan_queue.h"
#include "core/prof.h"
#include "core/run_report.h"
#include "diag/submit_stall.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace bootytrap {

inline VulkanQueue::VulkanQueue(VulkanContext& context, VkQueue queue, std::uint32_t family, QueueKind kind)
    : context_(context), queue_(queue), kind_(kind), family_(family) {
    auto& vk = context.vk;
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = family;
    ok_ = vk.vkCreateCommandPool(context.device(), &pool, nullptr, &pool_) == VK_SUCCESS;
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
    ok_ = ok_ && vk.vkCreateSemaphore(context.device(), &info, nullptr, &progress_) == VK_SUCCESS;
    if (ok_ && sw::get(sw::DRIVER_SUBMIT_THREAD)) start_driver_submit_thread();
    context_.holds().attach(this);
    report_token_ = run_report::add("queue", [this](std::FILE* f) { report(f); });
}

// Mesa's vk_queue submits on the caller's thread until one submit waits on a timeline value nothing has signalled
// yet; from then on the queue has its own submit thread and vkQueueSubmit only hands the work over (vk_queue.c,
// THREADED_ON_DEMAND). Whether a run got there was down to timing (sp567: ~0.005 ms a submit; sp570/sp571: 0.07 ms,
// the kernel submission on the title's submit thread). One such wait, met by a host signal, starts it every time.
inline void VulkanQueue::start_driver_submit_thread() {
    auto& vk = context_.vk;
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
    VkSemaphore gate = VK_NULL_HANDLE;
    if (vk.vkCreateSemaphore(context_.device(), &info, nullptr, &gate) != VK_SUCCESS) return;
    const std::uint64_t one = 1;
    VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    timeline.waitSemaphoreValueCount = 1;
    timeline.pWaitSemaphoreValues = &one;
    const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, &timeline};
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &gate;
    submit.pWaitDstStageMask = &stage;
    VkResult res;
    {
        std::lock_guard lock(context_.submit_mutex());
        res = vk.vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE);
    }
    VkSemaphoreSignalInfo signal{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
    signal.semaphore = gate;
    signal.value = 1;
    vk.vkSignalSemaphore(context_.device(), &signal);
    if (res == VK_SUCCESS) {
        std::lock_guard lock(context_.submit_mutex());
        vk.vkQueueWaitIdle(queue_);
    }
    vk.vkDestroySemaphore(context_.device(), gate, nullptr);
}

inline VulkanQueue::~VulkanQueue() {
    auto& vk = context_.vk;
    run_report::remove(report_token_);
    context_.holds().detach(this);  // no thread releases into this queue from here on
    {
        std::lock_guard state(state_mutex_);
        take_inbox();  // reported with the rest of the held work
    }
    report_held_at_teardown();
    context_.holds().pump_ready();  // presents queued behind what was just dropped can run
    if (queue_) {
        std::lock_guard lock(context_.submit_mutex());
        for (; open_labels_; --open_labels_) context_.labels_.queue_end(queue_);
        const VkResult idle_result = vk.vkQueueWaitIdle(queue_);
        if (idle_result == VK_SUCCESS) {
            if (progress_) context_.retire_queue_idle_locked(progress_);
        } else {
            context_.mark_device_lost();
        }
    }
    if (progress_) {
        std::lock_guard lock(context_.tracker_mutex_);
        if (context_.depth24_) context_.depth24_->forget(progress_);  // its scratch is idle now
        if (context_.scratch_) context_.scratch_->forget(progress_);
    }
    if (progress_) {
        // This queue is idle, so whatever initialisation it published (storage images, zero-filled buffers) has
        // finished: the next submission on another queue must not wait on a semaphore that is about to go.
        std::lock_guard lock(context_.storage_mutex_);
        if (context_.storage_init_semaphore_ == progress_) context_.storage_init_semaphore_ = VK_NULL_HANDLE;
    }
    if (pool_) vk.vkDestroyCommandPool(context_.device(), pool_, nullptr);
    if (progress_) vk.vkDestroySemaphore(context_.device(), progress_, nullptr);
    destroy_khr_stages(khr_stage_pool_);
    for (auto& slot : buffers_) {
        destroy_khr_stages(slot.khr_instances);
        free_events_.insert(free_events_.end(), slot.events.begin(), slot.events.end());
        if (slot.timing) vk.vkDestroyQueryPool(context_.device(), slot.timing, nullptr);
        if (slot.boundary) vk.vkDestroyQueryPool(context_.device(), slot.boundary, nullptr);
        if (slot.kind_times.pool) vk.vkDestroyQueryPool(context_.device(), slot.kind_times.pool, nullptr);
    }
    for (VkEvent event : free_events_) vk.vkDestroyEvent(context_.device(), event, nullptr);
}

inline std::uint64_t VulkanQueue::completed() const {
    if (context_.is_device_lost()) return 0;
    std::uint64_t done = 0;
    const VkResult result = context_.vk.vkGetSemaphoreCounterValue(context_.device(), progress_, &done);
    if (result == VK_ERROR_DEVICE_LOST) context_.mark_device_lost();
    // A failed timeline query cannot be used as a resource-retirement or command-buffer reuse ticket.
    return result == VK_SUCCESS ? done : 0;
}

inline VulkanQueue::CommandSlot* VulkanQueue::recycle_finished() {
    const auto done = completed();
    if (context_.is_device_lost()) return nullptr;
    collect_bindings(done);
    CommandSlot* reuse = nullptr;
    for (auto& slot : buffers_) {
        if (slot.ticket > done) continue;
        read_timing(slot);
        if (auto& kt = slot.kind_times; kt.pool && !kt.kinds.empty() && context_.vk.vkGetQueryPoolResults) {
            std::vector<std::uint64_t> ticks(kt.kinds.size());
            if (context_.vk.vkGetQueryPoolResults(context_.device(), kt.pool, 0, std::uint32_t(ticks.size()),
                                                  ticks.size() * sizeof(ticks[0]), ticks.data(), sizeof(ticks[0]),
                                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
                gpu_kinds::note(kt, ticks, context_.timestamp_period());
            kt.kinds.clear();
        }
        slot.segments.clear();
        recycle_khr_stages(slot.khr_instances);
        for (VkEvent event : slot.events)
            if (context_.vk.vkResetEvent(context_.device(), event) == VK_SUCCESS) free_events_.push_back(event);
            else context_.vk.vkDestroyEvent(context_.device(), event, nullptr);
        slot.events.clear();
        if (!reuse) reuse = &slot;
    }
    return reuse;
}

inline bool VulkanQueue::wait_for_room() {
    for (;;) {
        if (context_.is_device_lost()) return false;
        if (buffers_.size() < kMaxQueuedCommandBuffers) return true;
        const auto done = completed();
        for (const auto& slot : buffers_)
            if (slot.ticket <= done) return true;
        switch (wait_oldest_submitted()) {
        case VK_SUCCESS:
            return true;
        case VK_TIMEOUT:
            continue;
        case VK_ERROR_DEVICE_LOST:
            context_.mark_device_lost();
            return false;
        default:
            return true;  // nothing submitted to wait for (or a host error): no wait can make room, allocate
        }
    }
}

inline VkResult VulkanQueue::wait_oldest_submitted() {
    std::uint64_t oldest = UINT64_MAX;
    for (const auto& slot : buffers_)
        if (slot.ticket < oldest) oldest = slot.ticket;
    if (oldest == UINT64_MAX) return VK_INCOMPLETE;  // all still being recorded
    VkSemaphoreWaitInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    info.semaphoreCount = 1;
    info.pSemaphores = &progress_;
    info.pValues = &oldest;
    return context_.vk.vkWaitSemaphores(context_.device(), &info, kQueuedWaitNs);
}

inline VulkanQueue::CommandSlot* VulkanQueue::acquire() {
    if (context_.is_device_lost()) return nullptr;
    context_.drain_deleted_resources(context_.completed_retire_ticket());
    CommandSlot* reuse = recycle_finished();
    if (reuse) {
        if (context_.vk.vkResetCommandBuffer(reuse->buffer, 0) != VK_SUCCESS) return nullptr;
        reuse->predicate.reset();
        reuse->predicated_copy.reset();
        reuse->counted_dispatch.reset();
        reuse->ticket = UINT64_MAX;  // in use until submitted
        return reuse;
    }
    VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    info.commandPool = pool_;
    info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    info.commandBufferCount = 1;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    if (context_.vk.vkAllocateCommandBuffers(context_.device(), &info, &command_buffer) != VK_SUCCESS)
        return nullptr;
    buffers_.push_back({command_buffer, UINT64_MAX});
    return &buffers_.back();
}

inline VkEvent VulkanQueue::take_event() {
    if (!free_events_.empty()) {
        const VkEvent event = free_events_.back();
        free_events_.pop_back();
        return event;
    }
    VkEventCreateInfo info{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
    VkEvent event = VK_NULL_HANDLE;
    if (context_.vk.vkCreateEvent(context_.device(), &info, nullptr, &event) != VK_SUCCESS) return VK_NULL_HANDLE;
    return event;
}

inline bool VulkanQueue::submit(VkCommandBuffer command_buffer, VkSemaphore fence, std::uint64_t value) {
    BT_SECTION("queue.submit");
    census::submits.fetch_add(1, std::memory_order_relaxed);
    if (!command_buffer) census::empty_submits.fetch_add(1, std::memory_order_relaxed);
    if (context_.is_device_lost()) return false;
    const std::uint64_t ticket = submitted_ + 1;
    if (last_sparse_) {
        collect_bindings(completed());
        if (context_.is_device_lost()) return false;
    }
    std::span<const VkSemaphore> semaphores = waits_;
    std::span<const std::uint64_t> values = wait_values_;
    std::vector<VkSemaphore> sparse_waits;
    std::vector<std::uint64_t> sparse_values;
    if (last_sparse_) {
        sparse_waits = waits_;
        sparse_values = wait_values_;
        sparse_waits.push_back(progress_);
        sparse_values.push_back(last_sparse_);
        semaphores = sparse_waits;
        values = sparse_values;
    }
    std::vector<std::tuple<VkSemaphore, std::uint64_t, std::uint64_t>> label_signals;  // semaphore, value, label
    if (command_buffer)
        for (const LabelWrite& write : label_writes_) {
            if (write.timestamp) continue;
            note_label_submitted(write.address, write.value);
            const VkSemaphore semaphore = context_.label_semaphore(write.address);
            if (!semaphore) continue;
            label_trace_submitted(write.address, this);
            const auto it = std::find_if(label_signals.begin(), label_signals.end(),
                                         [&](const auto& s) { return std::get<0>(s) == semaphore; });
            if (it == label_signals.end()) {
                label_signals.push_back({semaphore, write.value, write.address});
            } else {
                if (write.value < std::get<1>(*it))
                    note_label_lowered(write.address, std::get<1>(*it), write.value, "in one submission");
                std::get<1>(*it) = std::max(std::get<1>(*it), write.value);
            }
        }
    VkResult res = VK_SUCCESS;
    {
        std::lock_guard lock(context_.submit_mutex());
        // Page changes in the sparse GPU window since the last submit are bound first; this work waits for them.
        std::vector<VkSemaphore> window_waits;
        std::vector<std::uint64_t> window_values;
        if (const std::uint64_t window = context_.flush_window_locked(queue_)) {
            window_waits.assign(semaphores.begin(), semaphores.end());
            window_values.assign(values.begin(), values.end());
            window_waits.push_back(context_.window_progress());
            window_values.push_back(window);
            semaphores = window_waits;
            values = window_values;
        }
        const std::vector<VkPipelineStageFlags> stages(semaphores.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        std::vector<VkSemaphore> signals{progress_};
        std::vector<std::uint64_t> signal_values{ticket};
        // Decided under the submit lock, so the order of the checks is the order of the submissions. A Signal
        // that is not above what was already submitted for this fence (a held Signal(F, 2) released after an
        // unheld Signal(F, 3)) leaves the Vulkan signal out: the timeline cannot go down, and waits for 2 pass.
        // The value counts as submitted only after the submit succeeded (below).
        const bool signals_fence = fence && context_.holds().would_signal(fence, value);
        if (signals_fence) {
            signals.push_back(fence);
            signal_values.push_back(value);
        }
        // The label writes in this submission, each label to the highest value written, as the timeline
        // semaphore's rules ask (the title's waited labels only go up; a lower value is a breadcrumb no one waits on)
        const std::size_t first_label = signals.size();
        for (const auto& [semaphore, written, address] : label_signals)
            if (context_.holds().would_signal(semaphore, written)) {
                signals.push_back(semaphore);
                signal_values.push_back(written);
            } else if (const std::uint64_t high = context_.holds().signaled_value(semaphore); high != ~std::uint64_t(0) &&
                       written < high) {
                note_label_lowered(address, high, written, "below what was submitted");
            }
        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timeline.waitSemaphoreValueCount = std::uint32_t(values.size());
        timeline.pWaitSemaphoreValues = values.data();
        timeline.signalSemaphoreValueCount = std::uint32_t(signal_values.size());
        timeline.pSignalSemaphoreValues = signal_values.data();
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, &timeline};
        submit.waitSemaphoreCount = std::uint32_t(semaphores.size());
        submit.pWaitSemaphores = semaphores.data();
        submit.pWaitDstStageMask = stages.data();
        submit.commandBufferCount = command_buffer ? 1 : 0;
        submit.pCommandBuffers = &command_buffer;
        submit.signalSemaphoreCount = std::uint32_t(signals.size());
        submit.pSignalSemaphores = signals.data();
        const auto submit_start = std::chrono::steady_clock::now();
        res = context_.vk.vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE);
        census::note_submit(!command_buffer, std::chrono::steady_clock::now() - submit_start);
        if (res == VK_SUCCESS) {
            context_.record_submit_locked(progress_, ticket);
            submit_stall::note(context_.device(), context_.vk.vkGetSemaphoreCounterValue, this, progress_, ticket,
                               semaphores, values);
            if (signals_fence) context_.holds().signaled(fence, value);
            for (std::size_t i = first_label; i < signals.size(); ++i)
                context_.holds().signaled(signals[i], signal_values[i]);
            if (signals.size() > first_label) labels_signaled_ = true;
        }
    }
    if (res == VK_ERROR_DEVICE_LOST) {
        context_.mark_device_lost();
        clear_waits();
        return false;
    }
    const bool ok = (res == VK_SUCCESS);
    if (ok && command_buffer && !label_writes_.empty()) {
        {
            std::lock_guard lock(label_memory_->mutex);
            label_memory_->pending.push_back({ticket, label_writes_});
        }
        context_.enqueue_fence_callback(progress_, ticket, [memory = label_memory_, ticket] { memory->complete(ticket); });
    }
    if (ok) {
        submitted_ = ticket;
        clear_waits(ticket);
        for (auto& slot : buffers_)
            if (slot.buffer == command_buffer) slot.ticket = ticket;
    }
    return ok;
}

inline void VulkanQueue::LabelMemoryWrites::complete(std::uint64_t ticket) {
    std::lock_guard lock(mutex);
    while (!pending.empty() && pending.front().first <= ticket) {
        for (const LabelWrite& write : pending.front().second) label_write_memory(write);
        pending.pop_front();
    }
}

} // namespace bootytrap
