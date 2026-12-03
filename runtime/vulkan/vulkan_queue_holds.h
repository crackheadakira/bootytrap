// VulkanQueue: batches held on the CPU behind a Wait for a fence value no Signal has been submitted for.
#pragma once

#include "vulkan/vulkan_queue.h"
#include "core/log.h"
#include "core/overlay_stats.h"
#include "vulkan/vulkan_replay.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace bootytrap {

inline void VulkanQueue::unheld(const Deferred& op) {
    context_.holds().held_changed(-1);
    if (op.label_wait) {
        context_.holds().label_holds_changed(-1);
        stats::label_hold_end(op.seq);
    }
    if (!op.compiles.empty()) stats::compile_hold_end(op.seq);
    --stats::label_holds().operations;
}

inline void VulkanQueue::retire_pins(std::vector<std::shared_ptr<void>>& pins, std::uint64_t ticket) {
    for (auto& pin : pins) {
        if (ticket) pin_queue_.push_back({ticket, std::move(pin)});
        else retired_pins_.push_back(std::move(pin));
    }
    pins.clear();
}

inline void VulkanQueue::drain_pins(std::vector<std::shared_ptr<void>>& out) {
    out.swap(retired_pins_);
    if (pin_queue_.empty()) return;
    const std::uint64_t done = completed();
    while (!pin_queue_.empty() && pin_queue_.front().ticket <= done) {
        out.push_back(std::move(pin_queue_.front().pin));
        pin_queue_.pop_front();
    }
}

inline void VulkanQueue::hold(Deferred&& op, bool front, bool counted) {
    if (!counted && (!op.seq || !front)) op.seq = context_.holds().next_seq();
    if (!op.held_at.time_since_epoch().count()) op.held_at = std::chrono::steady_clock::now();
    if (label_trace_on()) {
        static const char* const kinds[] = {"batch", "signal", "marker"};
        std::string why;
        char t[96];
        for (std::size_t k = 0; k < op.waits.size() && k < 4; ++k) {
            std::snprintf(t, sizeof t, " wait %p>=%llu", static_cast<void*>(op.waits[k]),
                          (unsigned long long)op.wait_values[k]);
            why += t;
        }
        if (op.kind == Deferred::Kind::signal) {
            std::snprintf(t, sizeof t, " signals %p=%llu", static_cast<void*>(op.fence), (unsigned long long)op.value);
            why += t;
        }
        if (op.label_wait) {
            std::snprintf(t, sizeof t, " label 0x%llx>=0x%llx", (unsigned long long)op.label_wait->address,
                          (unsigned long long)op.label_wait->reference);
            why += t;
        }
        if (!op.compiles.empty()) why += " compiles " + std::to_string(op.compiles.size());
        if (!held_.empty()) why += " behind " + std::to_string(held_.size()) + " held";
        BT_INFO("label trace", "queue %p holds %s seq %llu%s at %lld ms:%s\n", static_cast<void*>(this),
                kinds[static_cast<int>(op.kind)], (unsigned long long)op.seq, front ? " (front)" : "",
                label_trace_ms(), why.c_str());
    }
    if (op.label_wait) {
        label_trace_await(op.label_wait->address, true);
        context_.holds().label_holds_changed(1);
        stats::label_hold_begin(op.seq, op.label_wait->address, op.label_wait->reference);
    }
    if (!op.compiles.empty() && !front) {
        std::string names;
        for (const auto& d : op.compiles) {
            if (names.size() > 80) break;
            names += names.empty() ? "" : " ";
            names += d->name.substr(0, 24);
        }
        stats::compile_hold_begin(op.seq, std::uint32_t(op.compiles.size()), names);
    }
    ++stats::label_holds().operations;
    if (front) {  // the rest of a released batch: ahead of what was held behind it, with the waits left to it
        held_.push_front(std::move(op));
        context_.holds().held_changed(1);
        return;
    }
    const bool count = !counted;
    if (op.kind != Deferred::Kind::marker) {
        op.waits = std::move(waits_);
        op.wait_values = std::move(wait_values_);
        op.wait_pins = std::move(wait_pins_);
        waits_.clear();
        wait_values_.clear();
        wait_pins_.clear();
    }
    held_.push_back(std::move(op));
    if (count) context_.holds().held_changed(1);
}

inline std::optional<VulkanQueue::Deferred> VulkanQueue::run(Deferred& op) {
    std::optional<Deferred> rest;
    auto later_waits = std::move(waits_);
    auto later_values = std::move(wait_values_);
    auto later_pins = std::move(wait_pins_);
    waits_ = std::move(op.waits);
    wait_values_ = std::move(op.wait_values);
    wait_pins_ = std::move(op.wait_pins);  // the fences stay alive until the submission has consumed their waits
    struct StageLimit {
        std::uint64_t before = window_stage_limit;
        ~StageLimit() { window_stage_limit = before; }
    } stage_limit;
    window_stage_limit = op.window_stage;
    struct TimelineCall {
        std::int64_t call = submit_timeline::t_call_ns;
        std::uint8_t reason = submit_timeline::t_reason;
        ~TimelineCall() {
            submit_timeline::t_call_ns = call;
            submit_timeline::t_reason = reason;
        }
    } timeline_call;
    if (submit_timeline::on()) {
        submit_timeline::t_call_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         op.held_at.time_since_epoch()).count();
        submit_timeline::t_reason = op.hold_reason;
    }
    switch (op.kind) {
    case Deferred::Kind::batch: {
        if (op.label_wait) label_trace_await(op.label_wait->address, false);
        if (label_trace_on())
            BT_INFO("label trace", "queue %p releases held batch seq %llu (%zu list(s)) at %lld ms, held %lld ms\n",
                    static_cast<void*>(this), (unsigned long long)op.seq, op.lists.size(), label_trace_ms(),
                    (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - op.held_at).count());
        std::vector<const CommandList*> lists;
        for (const auto& list : op.lists) lists.push_back(list.get());
        // The pipeline states and root signatures of the lists are in op.pins (see execute()): they live until
        // the batch has been recorded and then, with the fences, until its submission has completed (below).
        const ReplayResult result = execute_split(lists, rest);
        if (labels_signaled_) {  // in the pump: it takes another pass
            labels_signaled_ = false;
            context_.holds().pump_ready();
        }
        if (rest) {
            rest->seq = op.seq;
            rest->window_stage = op.window_stage;
            rest->pins = op.pins;  // copies: the part run now keeps its own until its submission completes
            rest->waits = std::move(waits_);  // the waits not consumed by a submission go on with the rest
            rest->wait_values = std::move(wait_values_);
            rest->wait_pins = std::move(wait_pins_);
            waits_.clear();
            wait_values_.clear();
            wait_pins_.clear();
        }
        if (result != ReplayResult::success) {
            int none = static_cast<int>(ReplayResult::success);
            held_failure_.compare_exchange_strong(none, static_cast<int>(result));
            BT_WARN("d3d12", "a held ExecuteCommandLists failed when it was released (result %d); "
                                 "nothing was submitted for it, and a Signal behind it still signals\n",
                         static_cast<int>(result));
        }
        break;
    }
    case Deferred::Kind::signal:
        if (label_trace_on())
            BT_INFO("label trace", "queue %p releases held signal seq %llu (%p=%llu) at %lld ms, held %lld ms\n",
                    static_cast<void*>(this), (unsigned long long)op.seq, static_cast<void*>(op.fence),
                    (unsigned long long)op.value, label_trace_ms(),
                    (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - op.held_at).count());
        if (!submit(VK_NULL_HANDLE, op.fence, op.value))
            BT_WARN("d3d12", "a held Signal failed when it was released\n");
        break;
    case Deferred::Kind::marker:
        marker_now(op.marker_kind, op.label.c_str());
        break;
    }
    retire_pins(op.pins, submitted_);  // the fence it signals, the pipeline states: until its submission is done
    waits_.insert(waits_.end(), later_waits.begin(), later_waits.end());
    wait_values_.insert(wait_values_.end(), later_values.begin(), later_values.end());
    for (auto& pin : later_pins) wait_pins_.push_back(std::move(pin));
    return rest;
}

inline bool VulkanQueue::ready(const Deferred& op) const {
    for (const auto& d : op.compiles)
        if (DeferredCompile::prefetch(d, true)) return false;  // still compiling (an evicted one is started again)
    if (waits_pending(op.waits, op.wait_values)) return false;
    if (!op.label_wait || label_met(*op.label_wait)) return true;
    return op.label_semaphore && !context_.holds().pending(op.label_semaphore, op.label_wait->reference);
}

inline bool VulkanQueue::release_ready() {
    std::vector<std::shared_ptr<void>> retired;
    bool released = false;
    {
        // Tried, not waited for: this queue may be recording a batch under its lock for hundreds of ms, and a pump
        // that waited here kept every other queue's ready holds behind it (sp223: label writes submitted, the
        // compute batches waiting for them released 510 ms later). Its turn comes with the next pump.
        std::unique_lock state(state_mutex_, std::try_to_lock);
        if (!state) {
            context_.holds().request_pump();
            return false;
        }
        take_inbox();
        while (!held_.empty() && (context_.is_device_lost() || ready(held_.front()))) {
            Deferred op = std::move(held_.front());
            held_.pop_front();
            // Still counted while it runs: a present asked for meanwhile (async: on the title's thread) must wait
            // for this batch's submission, not see nothing held
            context_.holds().held_changed(1);
            struct Running {
                VulkanQueue& q;
                ~Running() { q.context_.holds().held_changed(-1); }
            } running{*this};
            unheld(op);
            op.hold_reason = op.label_wait ? submit_timeline::label
                             : !op.compiles.empty() ? submit_timeline::compile
                                                    : submit_timeline::order;
            if (op.label_wait) {
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - op.held_at).count();
                label_stats_.hold_ms += ms;
                label_stats_.max_hold_ms = std::max(label_stats_.max_hold_ms, ms);
                ++label_stats_.released;
            }
            if (!op.compiles.empty()) {
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - op.held_at).count();
                compile_stats_.hold_ms += ms;
                compile_stats_.max_hold_ms = std::max(compile_stats_.max_hold_ms, ms);
                ++compile_stats_.released;
                if (ms > 500)
                    BT_INFO_FIRST(256, "d3d12", "queue %p ran a batch held %.0f ms for %zu pipeline compile(s) "
                                  "(%llu compile holds, %.0f ms at most)\n", static_cast<void*>(this), ms,
                                  op.compiles.size(), (unsigned long long)compile_stats_.held,
                                  compile_stats_.max_hold_ms);
                op.compiles.clear();
            }
            if (!context_.is_device_lost())
                if (std::optional<Deferred> rest = run(op)) hold(std::move(*rest), true);
            released = true;
        }
        report_labels();
        drain_pins(retired);
    }
    return released;
}

inline void VulkanQueue::discard_waiting_on(VkSemaphore semaphore) {
    std::vector<Deferred> dropped;
    {
        std::lock_guard state(state_mutex_);
        for (auto it = held_.begin(); it != held_.end();) {
            if (std::find(it->waits.begin(), it->waits.end(), semaphore) == it->waits.end() &&
                !(it->kind == Deferred::Kind::signal && it->fence == semaphore)) {
                ++it;
                continue;
            }
            BT_INFO("d3d12", "a fence was released while a queue still held work that names it; "
                                 "that work is dropped\n");
            unheld(*it);
            dropped.push_back(std::move(*it));
            it = held_.erase(it);
        }
    }
}

inline void VulkanQueue::report_held_at_teardown() {
    std::deque<Deferred> dropped;
    {
        std::lock_guard state(state_mutex_);
        if (held_.empty()) return;
        std::uint64_t value = 0;
        for (const Deferred& op : held_)
            for (std::size_t i = 0; i < op.waits.size() && !value; ++i)
                if (context_.holds().pending(op.waits[i], op.wait_values[i])) value = op.wait_values[i];
        std::size_t signals = 0;
        for (const Deferred& op : held_) signals += op.kind == Deferred::Kind::signal;
        BT_INFO("d3d12", "queue destroyed with %zu held operation(s) never submitted: waits for a "
                             "fence value (%llu) that no Signal reached; the fence was never signaled%s\n",
                     held_.size(), static_cast<unsigned long long>(value),
                     signals ? "; CPU waits on the fences of its held Signals are completed" : "");
        for (const Deferred& op : held_)
            if (op.kind == Deferred::Kind::signal) context_.cancel_fence_waits(op.fence);
        context_.holds().held_changed(-static_cast<std::int64_t>(held_.size()));
        stats::label_holds().operations -= static_cast<std::int64_t>(held_.size());
        for (const Deferred& op : held_) {
            if (op.label_wait) {
                context_.holds().label_holds_changed(-1);
                stats::label_hold_end(op.seq);
            }
            if (!op.compiles.empty()) stats::compile_hold_end(op.seq);
        }
        dropped.swap(held_);
    }
    // The pins (fences, pipeline states) are released here, outside the lock.
}

} // namespace bootytrap
