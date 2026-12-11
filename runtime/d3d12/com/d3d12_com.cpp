#include "core/overlay_stats.h"
#include "os/process.h"
#include "os/handle.h"
#include "d3d12/com/com_internal.h"
#include "os/clock.h"
#include "vulkan/host_time_domain.h"

namespace rt::d3d12 {

void stub(const char* method) {
    // Generated API stubs pass a bare method name; explanatory diagnostics are not separate calls.
    if (!std::strchr(method, '(')) d3d12_trace::record(method, "unsupported");
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::lock_guard lock(mutex);
    if (seen.insert(method).second) BT_INFO("d3d12", "unimplemented %s\n", method);
}

namespace {

const char* name(bootytrap::ReplayResult result) {
    switch (result) {
    case bootytrap::ReplayResult::success: return "success";
    case bootytrap::ReplayResult::list_open: return "a list is not closed";
    case bootytrap::ReplayResult::unresolved_resource: return "unknown resource";
    case bootytrap::ReplayResult::invalid_subresource: return "invalid subresource";
    case bootytrap::ReplayResult::invalid_clear: return "invalid clear";
    case bootytrap::ReplayResult::invalid_copy: return "invalid copy or resolve";
    case bootytrap::ReplayResult::invalid_query: return "invalid query";
    case bootytrap::ReplayResult::invalid_indirect_arguments: return "invalid indirect argument or count buffer range";
    case bootytrap::ReplayResult::invalid_predication: return "invalid predication buffer range";
    case bootytrap::ReplayResult::invalid_draw: return "draw kind does not match the pipeline (mesh or vertex)";
    case bootytrap::ReplayResult::unsupported: return "unsupported";
    }
    return "?";
}

class CommandSignature final
    : public Child<CommandSignature, ID3D12CommandSignatureStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                   ID3D12CommandSignature> {
public:
    // {9a4e1c2b-55d8-4f7a-b012-3c8e7a1f6d90}
    static constexpr GUID kTag{0x9a4e1c2b, 0x55d8, 0x4f7a, {0xb0, 0x12, 0x3c, 0x8e, 0x7a, 0x1f, 0x6d, 0x90}};

    CommandSignature(bootytrap::IndirectKind kind, UINT byte_stride) : kind_(kind), stride_(byte_stride) {}

    bootytrap::IndirectKind kind() const { return kind_; }
    UINT stride() const { return stride_; }
    static CommandSignature* from(IUnknown* object) { return Child::from<CommandSignature>(object); }

private:
    bootytrap::IndirectKind kind_;
    UINT stride_;
};

class Fence final
    : public Child<Fence, ID3D12Fence1Stubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable, ID3D12Fence,
                    ID3D12Fence1> {
public:
    // {b4c39e02-6f71-4d8a-b25e-3e9d0f6c1a88}
    static constexpr GUID kTag{0xb4c39e02, 0x6f71, 0x4d8a, {0xb2, 0x5e, 0x3e, 0x9d, 0x0f, 0x6c, 0x1a, 0x88}};

    Fence(bootytrap::VulkanContext& context, UINT64 initial, D3D12_FENCE_FLAGS flags)
        : context_(context), fence_(context, initial), flags_(flags), highest_(initial) {}

    // As in D3D12, releasing the fence completes the waits still pending on it (ALL counts it as one fence).
    ~Fence() override { context_.cancel_fence_waits(fence_.semaphore()); }

    bool ok() const { return fence_.semaphore() != VK_NULL_HANDLE; }
    VkSemaphore semaphore() const { return fence_.semaphore(); }

    // A Vulkan timeline only increases; D3D12 allows setting a fence lower. Such a signal is reported and dropped.
    // A queue's claim also records the value as one the GPU will signal, which a later CPU signal must not overtake.
    bool claim(UINT64 value, bool queue = false) {
        std::lock_guard lock(claim_mutex_);
        return claim_locked(value, queue);
    }

    UINT64 STDMETHODCALLTYPE GetCompletedValue() override {
        return context_.is_device_lost() ? UINT64_MAX : fence_.completed();
    }
    D3D12_FENCE_FLAGS STDMETHODCALLTYPE GetCreationFlags() override { return flags_; }

    // vkSignalSemaphore must stay below every signal still pending on the GPU
    // (VUID-VkSemaphoreSignalInfo-value-03259). A CPU signal above a queue signal the GPU has not reached yet, or
    // made while an earlier one is held, is held: the fence dispatcher applies it once the GPU passes that queue
    // value, in the order the signals were made. Until then GetCompletedValue reads the GPU's progress, where D3D12
    // would already read `value`.
    HRESULT STDMETHODCALLTYPE Signal(UINT64 value) override {
        std::lock_guard lock(claim_mutex_);
        if (!claim_locked(value, false)) return S_OK;
        const UINT64 queued = queued_;
        if (held_->load() == 0 && fence_.completed() >= queued) return fence_.signal(value) ? S_OK : E_FAIL;
        held_->fetch_add(1);
        // The callback must not touch the fence, which may be released first. Released (cancel) or device lost,
        // the queue value may not be reached, and signalling then would break the same rule: the signal is dropped.
        bootytrap::VulkanContext* context = &context_;
        const VkSemaphore semaphore = fence_.semaphore();
        context_.enqueue_fence_callback(semaphore, queued, [context, semaphore, queued, value, held = held_] {
            std::uint64_t now = 0;
            bool signaled = false;
            if (context->vk.vkGetSemaphoreCounterValue(context->device(), semaphore, &now) == VK_SUCCESS &&
                now >= queued && now < value) {
                VkSemaphoreSignalInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
                info.semaphore = semaphore;
                info.value = value;
                signaled = context->vk.vkSignalSemaphore(context->device(), &info) == VK_SUCCESS;
            }
            held->fetch_sub(1);
            if (signaled) {
                context->holds().signaled(semaphore, value);
                context->holds().pump_ready();
            }
        });
        return S_OK;
    }

    // A null event blocks until the value is reached, as D3D12 does.
    HRESULT STDMETHODCALLTYPE SetEventOnCompletion(UINT64 value, HANDLE event) override {
        if (context_.is_device_lost() || fence_.completed() >= value) {
            if (event) rt::os::handle::set_event(event);
            return S_OK;
        }
        if (!event) return fence_.wait(value, UINT64_MAX) ? S_OK : E_FAIL;
        context_.enqueue_fence_wait(fence_.semaphore(), value, event);
        return S_OK;
    }

    // Counts `waiter` down once this fence reaches `value`: now if it has, else via the centralized dispatcher.
    void notify(UINT64 value, std::shared_ptr<FenceWaiter> waiter) {
        if (context_.is_device_lost() || fence_.completed() >= value) {
            waiter->hit();
            return;
        }
        context_.enqueue_fence_callback(fence_.semaphore(), value, [w = std::move(waiter)] { w->hit(); });
    }

    static Fence* from(IUnknown* object) { return Child::from<Fence>(object); }

private:
    bool claim_locked(UINT64 value, bool queue) {
        if (value <= highest_) {
            BT_WARN("d3d12", "fence signal %llu is not above %llu; Vulkan timelines cannot go back\n",
                         static_cast<unsigned long long>(value), static_cast<unsigned long long>(highest_));
            return false;
        }
        highest_ = value;
        if (queue) queued_ = value;
        return true;
    }

    bootytrap::VulkanContext& context_;
    bootytrap::VulkanFence fence_;
    D3D12_FENCE_FLAGS flags_;
    std::mutex claim_mutex_;
    UINT64 highest_;     // the highest value claimed, from either side
    UINT64 queued_ = 0;  // the highest value a queue will signal
    std::shared_ptr<std::atomic<int>> held_ = std::make_shared<std::atomic<int>>(0);  // CPU signals not applied yet
};

class CommandQueue final
    : public Child<CommandQueue, ID3D12CommandQueueStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                    ID3D12CommandQueue> {
public:
    // {e1a85d76-0b3f-4c29-a7d4-58f2c6e0b913}
    static constexpr GUID kTag{0xe1a85d76, 0x0b3f, 0x4c29, {0xa7, 0xd4, 0x58, 0xf2, 0xc6, 0xe0, 0xb9, 0x13}};

    // What a held batch (queue_holds.h) keeps alive until it has run: the pipeline states and root signatures its
    // lists name, which the application may release and Reset away as soon as ExecuteCommandLists returns. Resources
    // are not held (a D3D12 application keeps them until the fence it signals; the docs, section 4.4, list this).
    static std::shared_ptr<void> pin_lists(const std::vector<const GraphicsCommandList*>& lists) {
        auto objects = std::shared_ptr<std::vector<IUnknown*>>(new std::vector<IUnknown*>, [](auto* held) {
            for (IUnknown* object : *held) object->Release();
            delete held;
        });
        for (const GraphicsCommandList* list : lists)
            for (IUnknown* object : list->pinned()) {
                object->AddRef();
                objects->push_back(object);
            }
        return objects;
    }

    // A D3D12 queue holds the fences it waits on and signals until the work has been submitted.
    static bootytrap::VulkanQueue::PinFn fence_pin(ID3D12Fence* fence) {
        return [fence]() -> std::shared_ptr<void> {
            fence->AddRef();
            return std::shared_ptr<void>(fence, [](void* held) { static_cast<ID3D12Fence*>(held)->Release(); });
        };
    }

    static bootytrap::VulkanQueue::QueueKind queue_kind_for(D3D12_COMMAND_LIST_TYPE type) {
        if (type == D3D12_COMMAND_LIST_TYPE_COPY) return bootytrap::VulkanQueue::QueueKind::copy;
        if (type == D3D12_COMMAND_LIST_TYPE_COMPUTE) return bootytrap::VulkanQueue::QueueKind::compute;
        return bootytrap::VulkanQueue::QueueKind::direct;
    }

    CommandQueue(bootytrap::VulkanContext& context, VkQueue queue, std::uint32_t family,
                 const D3D12_COMMAND_QUEUE_DESC& desc, const QueueClock& clock, std::shared_ptr<void> queue_lease)
        : desc_(desc), context_(context), queue_lease_(std::move(queue_lease)),
          queue_(context, queue, family, queue_kind_for(desc.Type)),
          vk_queue_(queue), family_(family), clock_(clock) {
        queue_.set_async(context.holds().async());
    }

    ~CommandQueue() override {
        if (!stamp_.pool) return;
        const VkDevice device = context_.device();
        stamp_.destroy_query_pool(device, stamp_.queries, nullptr);
        context_.vk.vkDestroyCommandPool(device, stamp_.pool, nullptr);
    }

    bool ok() const { return queue_.ok(); }
    bootytrap::ReplayResult last_result() {
        // A batch the queue held fails when it is released, after the call returned: the failure is the result.
        if (const auto held = queue_.take_held_failure(); held != bootytrap::ReplayResult::success) last_result_ = held;
        return last_result_;
    }

    RT_STRUCT_METHOD(D3D12_COMMAND_QUEUE_DESC, GetDesc, (), ()) {
        d3d12_trace::record("ID3D12CommandQueue::GetDesc");
        D3D12_COMMAND_QUEUE_DESC desc = desc_;
        if (!desc.NodeMask) desc.NodeMask = 1;  // node mask 0 reads back as the one node, as on the host
        return desc;
    }

    void STDMETHODCALLTYPE ExecuteCommandLists(UINT count, ID3D12CommandList* const* lists) override {
        constexpr auto method = "ID3D12CommandQueue::ExecuteCommandLists";
        const bootytrap::stats::SubmitTimer timed;
        bootytrap::stats::submit_thread.store(rt::os::thread_id(), std::memory_order_relaxed);
        std::lock_guard lock(mutex_);
        std::vector<const bootytrap::CommandList*> recorded;
        std::vector<const GraphicsCommandList*> graphics;
        std::vector<std::shared_ptr<const bootytrap::CommandList>> owners;
        for (UINT i = 0; i < count; ++i) {
            const GraphicsCommandList* list = GraphicsCommandList::from(lists[i]);
            if (!list || list->type() == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
                BT_INFO("d3d12", "ExecuteCommandLists: list %u is not a direct command list\n", i);
                last_result_ = bootytrap::ReplayResult::unsupported;
                d3d12_trace::record(method, "failed");
                return;
            }
            // A list runs only on a queue of its own type (the debug layer's EXECUTECOMMANDLISTS_COMMANDLISTMISMATCH,
            // message 836): a DIRECT list's draws would otherwise be recorded for a COPY queue's transfer-only
            // Vulkan family. The whole batch is refused, as for the other checks here.
            if (list->type() != desc_.Type) {
                BT_INFO("d3d12", "ExecuteCommandLists: list %u has type %d, the queue type %d\n", i,
                             int(list->type()), int(desc_.Type));
                last_result_ = bootytrap::ReplayResult::unsupported;
                d3d12_trace::record(method, "failed");
                return;
            }
            if (!timestamps_fit(*list)) {
                last_result_ = bootytrap::ReplayResult::invalid_query;
                d3d12_trace::record(method, "failed");
                return;
            }
            recorded.push_back(&list->commands());
            owners.push_back(list->shared_commands());
            graphics.push_back(list);
        }
        if (title_sync_now())
            for (const GraphicsCommandList* list : graphics)
                for (const std::uint64_t block : list->argument_blocks())
                    sync_title_mirror(block, CommandAllocator::kArgumentBlock);
        bootytrap::unresolved_what().clear();  // an empty reason: an exit not named yet
        last_result_ = queue_.execute(recorded, [&graphics] { return pin_lists(graphics); }, owners.data());
        d3d12_trace::record(method, last_result_ == bootytrap::ReplayResult::success ? "ok" : "failed");
        if (last_result_ != bootytrap::ReplayResult::success)
            BT_WARN("d3d12", "ExecuteCommandLists failed: %s%s%s (at command %zu, Command kind %zu); "
                         "nothing was submitted\n",
                         name(last_result_),
                         last_result_ == bootytrap::ReplayResult::unresolved_resource ||
                                 last_result_ == bootytrap::ReplayResult::unsupported ? ": " : "",
                         last_result_ == bootytrap::ReplayResult::unresolved_resource ||
                                 last_result_ == bootytrap::ReplayResult::unsupported
                             ? bootytrap::unresolved_what().c_str() : "",
                         bootytrap::replay_position().command, bootytrap::replay_position().kind);
    }

    // A copy list's timestamps go to COPY_QUEUE_TIMESTAMP heaps and every other list's to TIMESTAMP heaps.
    bool timestamps_fit(const GraphicsCommandList& list) {
        namespace h = bootytrap::d3d12_query_heap;
        const auto other = list.type() == D3D12_COMMAND_LIST_TYPE_COPY ? h::timestamp : h::copy_queue_timestamp;
        for (const auto& command : list.commands().commands()) {
            const auto range = bootytrap::query_range(command);
            if (range.count && range.type == bootytrap::d3d12_query::timestamp &&
                context_.query_heap_type(range.heap) == other)
                return false;
        }
        return true;
    }

    void STDMETHODCALLTYPE UpdateTileMappings(ID3D12Resource* resource, UINT region_count,
                                              const D3D12_TILED_RESOURCE_COORDINATE* starts,
                                              const D3D12_TILE_REGION_SIZE* sizes, ID3D12Heap* heap, UINT range_count,
                                              const D3D12_TILE_RANGE_FLAGS* flags, const UINT* offsets,
                                              const UINT* counts, D3D12_TILE_MAPPING_FLAGS mapping_flags) override {
        constexpr auto method = "ID3D12CommandQueue::UpdateTileMappings";
        if (!update_tiles(resource, region_count, starts, sizes, heap, range_count, flags, offsets, counts,
                          mapping_flags)) {
            d3d12_trace::record(method, "refused");
            note_once("ID3D12CommandQueue::UpdateTileMappings: invalid mapping or sparse residency unavailable");
        } else {
            d3d12_trace::record(method, "ok");
        }
    }

    void STDMETHODCALLTYPE CopyTileMappings(ID3D12Resource* dst, const D3D12_TILED_RESOURCE_COORDINATE* dst_start,
                                            ID3D12Resource* src, const D3D12_TILED_RESOURCE_COORDINATE* src_start,
                                            const D3D12_TILE_REGION_SIZE* size, D3D12_TILE_MAPPING_FLAGS flags) override {
        constexpr auto method = "ID3D12CommandQueue::CopyTileMappings";
        std::lock_guard lock(mutex_);
        std::vector<bootytrap::TileRegion> from, to;
        if ((flags & ~D3D12_TILE_MAPPING_FLAG_NO_HAZARD) || !dst_start || !src_start || !size ||
            !append_tile_regions(src_start, size, tile_grid(src), from) ||
            !append_tile_regions(dst_start, size, tile_grid(dst), to) ||
            !queue_.copy_tile_mappings(resource_id(dst), to, resource_id(src), from)) {
            d3d12_trace::record(method, "refused");
            note_once("ID3D12CommandQueue::CopyTileMappings: invalid mapping or sparse residency unavailable");
        } else {
            d3d12_trace::record(method, "ok");
        }
    }

    HRESULT STDMETHODCALLTYPE Signal(ID3D12Fence* fence, UINT64 value) override {
        constexpr auto method = "ID3D12CommandQueue::Signal";
        Fence* f = Fence::from(fence);
        if (!f) return d3d12_trace::result(method, E_INVALIDARG);
        std::lock_guard lock(mutex_);
        if (!f->claim(value, true)) return d3d12_trace::result(method, S_OK);
        return d3d12_trace::result(method, queue_.signal(f->semaphore(), value, fence_pin(fence)) ? S_OK : E_FAIL);
    }

    HRESULT STDMETHODCALLTYPE Wait(ID3D12Fence* fence, UINT64 value) override {
        constexpr auto method = "ID3D12CommandQueue::Wait";
        Fence* f = Fence::from(fence);
        if (!f) return d3d12_trace::result(method, E_INVALIDARG);
        std::lock_guard lock(mutex_);
        queue_.wait(f->semaphore(), value, fence_pin(fence));
        return d3d12_trace::result(method, S_OK);
    }

    // Ticks per second of the timestamps EndQuery writes: one tick is timestampPeriod nanoseconds. Every D3D12
    // queue of the device shares one VkQueue, so they share one frequency. E_FAIL when that queue has no
    // timestamps (timestampValidBits 0), as D3D12 reports for a queue that does not support them.
    HRESULT STDMETHODCALLTYPE GetTimestampFrequency(UINT64* frequency) override {
        if (!frequency) return E_INVALIDARG;
        const double period = context_.timestamp_period();
        if (!(period > 0)) return E_FAIL;
        *frequency = static_cast<UINT64>(1e9 / period + 0.5);
        return S_OK;
    }

    // Queue labels, in order with the submissions around them.
    void STDMETHODCALLTYPE SetMarker(UINT metadata, const void* data, UINT size) override {
        d3d12_trace::record("ID3D12CommandQueue::SetMarker");
        marker(bootytrap::DebugMarker::Kind::set, metadata, data, size);
    }
    void STDMETHODCALLTYPE BeginEvent(UINT metadata, const void* data, UINT size) override {
        d3d12_trace::record("ID3D12CommandQueue::BeginEvent");
        marker(bootytrap::DebugMarker::Kind::begin, metadata, data, size);
    }
    void STDMETHODCALLTYPE EndEvent() override {
        d3d12_trace::record("ID3D12CommandQueue::EndEvent");
        marker(bootytrap::DebugMarker::Kind::end, 0, nullptr, 0);
    }

    // The GPU timestamp is in device ticks (what GetTimestampFrequency counts: 1e9 / timestampPeriod per second)
    // and the CPU one is QueryPerformanceCounter's (vulkan/host_time_domain.h), both read at about the same moment.
    HRESULT STDMETHODCALLTYPE GetClockCalibration(UINT64* gpu, UINT64* cpu) override {
        if (!gpu || !cpu) return E_INVALIDARG;
        if (clock_.calibrated) {
            VkCalibratedTimestampInfoKHR domains[2]{{VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR},
                                                    {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR}};
            domains[0].timeDomain = VK_TIME_DOMAIN_DEVICE_KHR;
            domains[1].timeDomain = rt::vulkan::kHostTimeDomain;
            std::uint64_t stamps[2]{}, deviation = 0;
            const std::int64_t before = rt::os::qpc();
            if (clock_.calibrated(context_.device(), 2, domains, stamps, &deviation) == VK_SUCCESS) {
                stamps[1] = rt::vulkan::qpc_from_host_domain(stamps[1]);
                const std::int64_t after = rt::os::qpc();
                // Wine can expose a host monotonic clock that differs from its Win32 QPC clock.
                // Keep the GPU and CPU samples paired by taking a fresh GPU sample on fallback.
                if (stamps[1] >= UINT64(before) && stamps[1] <= UINT64(after)) {
                    *gpu = stamps[0];
                    *cpu = stamps[1];
                    return S_OK;
                }
            }
        }
        return submitted_calibration(*gpu, *cpu);
    }

    bool uses_calibrated_timestamps() const { return clock_.calibrated != nullptr; }
    VkSemaphore progress() const { return queue_.progress(); }

    static CommandQueue* from(IUnknown* object) { return Child::from<CommandQueue>(object); }

private:
    // The fallback without calibrated timestamps: wait for the queue to go idle, then submit a timestamp write and
    // wait for it, with QueryPerformanceCounter read just before the submission and just after it completes. The
    // GPU timestamp falls between the two; the midpoint is the answer, off by at most half the round trip (tens of
    // microseconds). It stalls the queue, which is acceptable for a call profilers make once per capture.
    HRESULT submitted_calibration(UINT64& gpu, UINT64& cpu) {
        std::lock_guard lock(mutex_);
        if (!clock_.timestamp_valid_bits || !clock_.get_device_proc || !create_stamp()) return E_FAIL;
        auto& vk = context_.vk;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk.vkBeginCommandBuffer(stamp_.commands, &begin) != VK_SUCCESS) return E_FAIL;
        stamp_.reset_query_pool(stamp_.commands, stamp_.queries, 0, 1);
        stamp_.write_timestamp(stamp_.commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, stamp_.queries, 0);
        if (vk.vkEndCommandBuffer(stamp_.commands) != VK_SUCCESS) return E_FAIL;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &stamp_.commands;
        std::int64_t before = 0, after = 0;
        {
            std::lock_guard submit_lock(context_.submit_mutex());
            if (vk.vkQueueWaitIdle(vk_queue_) != VK_SUCCESS) return E_FAIL;
            before = rt::os::qpc();
            if (vk.vkQueueSubmit(vk_queue_, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS ||
                vk.vkQueueWaitIdle(vk_queue_) != VK_SUCCESS)
                return E_FAIL;
            after = rt::os::qpc();
        }
        std::uint64_t stamp = 0;
        if (stamp_.get_query_pool_results(context_.device(), stamp_.queries, 0, 1, sizeof(stamp), &stamp,
                                          sizeof(stamp), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
            return E_FAIL;
        if (clock_.timestamp_valid_bits < 64) stamp &= (std::uint64_t(1) << clock_.timestamp_valid_bits) - 1;
        gpu = stamp;
        cpu = UINT64(before) + UINT64(after - before) / 2;
        return S_OK;
    }

    // The fallback's command buffer and one-query timestamp pool, made on first use. Called with mutex_ held.
    bool create_stamp() {
        if (stamp_.pool) return true;
        const VkDevice device = context_.device();
        const auto get = clock_.get_device_proc;
        stamp_.create_query_pool = reinterpret_cast<PFN_vkCreateQueryPool>(get(device, "vkCreateQueryPool"));
        stamp_.destroy_query_pool = reinterpret_cast<PFN_vkDestroyQueryPool>(get(device, "vkDestroyQueryPool"));
        stamp_.reset_query_pool = reinterpret_cast<PFN_vkCmdResetQueryPool>(get(device, "vkCmdResetQueryPool"));
        stamp_.write_timestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(get(device, "vkCmdWriteTimestamp"));
        stamp_.get_query_pool_results =
            reinterpret_cast<PFN_vkGetQueryPoolResults>(get(device, "vkGetQueryPoolResults"));
        if (!stamp_.create_query_pool || !stamp_.destroy_query_pool || !stamp_.reset_query_pool ||
            !stamp_.write_timestamp || !stamp_.get_query_pool_results)
            return false;
        auto& vk = context_.vk;
        VkQueryPoolCreateInfo queries{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queries.queryCount = 1;
        if (stamp_.create_query_pool(device, &queries, nullptr, &stamp_.queries) != VK_SUCCESS) return false;
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = family_;
        VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        if (vk.vkCreateCommandPool(device, &pool, nullptr, &stamp_.pool) == VK_SUCCESS) {
            allocate.commandPool = stamp_.pool;
            if (vk.vkAllocateCommandBuffers(device, &allocate, &stamp_.commands) == VK_SUCCESS) return true;
            vk.vkDestroyCommandPool(device, stamp_.pool, nullptr);
            stamp_.pool = VK_NULL_HANDLE;
        }
        stamp_.destroy_query_pool(device, stamp_.queries, nullptr);
        stamp_.queries = VK_NULL_HANDLE;
        return false;
    }

    void marker(bootytrap::DebugMarker::Kind kind, UINT metadata, const void* data, UINT size) {
        const std::string label = event_label(metadata, data, size);
        std::lock_guard lock(mutex_);
        queue_.marker(kind, label.c_str());
    }

    bool update_tiles(ID3D12Resource* resource, UINT region_count, const D3D12_TILED_RESOURCE_COORDINATE* starts,
                      const D3D12_TILE_REGION_SIZE* sizes, ID3D12Heap* heap, UINT range_count,
                      const D3D12_TILE_RANGE_FLAGS* flags, const UINT* offsets, const UINT* counts,
                      D3D12_TILE_MAPPING_FLAGS mapping_flags) {
        if (!region_count || !range_count || (!starts && region_count != 1) ||
            (mapping_flags & ~D3D12_TILE_MAPPING_FLAG_NO_HAZARD)) return false;
        const auto grid = tile_grid(resource);
        std::vector<bootytrap::TileRegion> regions;
        regions.reserve(region_count);
        for (UINT i = 0; i < region_count; ++i) {
            if (!append_tile_regions(starts ? starts + i : nullptr, sizes ? sizes + i : nullptr, grid, regions))
                return false;
        }
        std::uint64_t total = 0;
        for (const auto& region : regions) {
            if (region.count > UINT64_MAX - total) return false;
            total += region.count;
        }

        std::vector<bootytrap::TileRange> ranges;
        ranges.reserve(range_count);
        std::uint64_t remaining = total, heap_tiles_required = 0;
        for (UINT i = 0; i < range_count; ++i) {
            const auto count = counts ? counts[i] : (range_count == 1 ? total : 1);
            if (!count) continue;
            if (count > remaining) return false;
            remaining -= count;
            using bootytrap::TileRangeMode;
            const auto flag = flags ? flags[i] : D3D12_TILE_RANGE_FLAG_NONE;
            switch (flag) {
            case D3D12_TILE_RANGE_FLAG_NONE:
            case D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE: {
                if (!offsets) return false;
                const auto used = flag == D3D12_TILE_RANGE_FLAG_NONE ? count : 1;
                if (used > UINT64_MAX - offsets[i]) return false;
                heap_tiles_required = std::max(heap_tiles_required, offsets[i] + used);
                ranges.push_back({flag == D3D12_TILE_RANGE_FLAG_NONE ? TileRangeMode::sequential : TileRangeMode::reuse,
                                  offsets[i], count});
                break;
            }
            case D3D12_TILE_RANGE_FLAG_NULL:
                ranges.push_back({TileRangeMode::unmap, 0, count});
                break;
            case D3D12_TILE_RANGE_FLAG_SKIP:
                ranges.push_back({TileRangeMode::skip, 0, count});
                break;
            default:
                return false;
            }
        }
        if (remaining || (heap_tiles_required &&
            (!heap || heap_tiles_required > heap->GetDesc().SizeInBytes / bootytrap::tile_size_in_bytes))) return false;
        std::lock_guard lock(mutex_);
        return queue_.update_tiles(resource_id(resource), regions, ranges,
                                   [&](bool image, std::uint32_t types) {
                                       return heap_tiles_required ? tile_heap(heap, context_, image, types) : nullptr;
                                   });
    }

    D3D12_COMMAND_QUEUE_DESC desc_;
    bootytrap::VulkanContext& context_;
    std::mutex mutex_;
    // Destroyed after queue_ has waited idle, so the handle cannot be reused prematurely.
    std::shared_ptr<void> queue_lease_;
    bootytrap::VulkanQueue queue_;
    bootytrap::ReplayResult last_result_ = bootytrap::ReplayResult::success;
    VkQueue vk_queue_;
    std::uint32_t family_;
    QueueClock clock_;
    struct {
        PFN_vkCreateQueryPool create_query_pool = nullptr;
        PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
        PFN_vkCmdResetQueryPool reset_query_pool = nullptr;
        PFN_vkCmdWriteTimestamp write_timestamp = nullptr;
        PFN_vkGetQueryPoolResults get_query_pool_results = nullptr;
        VkQueryPool queries = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer commands = VK_NULL_HANDLE;
    } stamp_;
};

}  // namespace

bool retire_upload_blocks(ID3D12CommandAllocator* allocator, void* block, std::size_t bytes) {
    CommandAllocator* a = allocator ? CommandAllocator::from(allocator) : nullptr;
    if (!a) return false;
    a->retire_upload(block, bytes);
    return true;
}

HRESULT create_command_queue(bootytrap::VulkanContext& context, VkQueue queue, std::uint32_t queue_family,
                             const D3D12_COMMAND_QUEUE_DESC& desc, REFIID riid, void** out, IUnknown* device,
                             const QueueClock& clock, std::shared_ptr<void> queue_lease) {
    if (!out) return E_POINTER;
    *out = nullptr;
    auto* object = new CommandQueue(context, queue, queue_family, desc, clock, std::move(queue_lease));
    if (!object->ok()) {
        object->Release();
        return E_FAIL;
    }
    object->attach_device(device);
    return hand_out(object, riid, out);
}

HRESULT create_command_allocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** out, IUnknown* device) {
    // The host runtime's order (d3d12_vulkan_device_test, compare_invalid_arguments "command allocator:"): a type
    // past VIDEO_ENCODE is E_INVALIDARG, then a null output is E_UNEXPECTED.
    if (out) *out = nullptr;
    if (UINT(type) > UINT(D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE)) return E_INVALIDARG;
    if (!out) return E_UNEXPECTED;
    auto* object = new CommandAllocator(type);
    object->attach_device(device);
    return hand_out(object, riid, out);
}

HRESULT create_command_list(D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* allocator, REFIID riid,
                            void** out, IUnknown* device, ID3D12PipelineState* initial_state) {
    if (out) *out = nullptr;
    CommandAllocator* command_allocator = CommandAllocator::from(allocator);
    if (!command_allocator || command_allocator->type() != type) return E_INVALIDARG;
    // A list is created open, so the allocator must be free: E_INVALIDARG as on the PC runtime (D3D-51).
    if (command_allocator->recording()) return E_INVALIDARG;
    // A null output only after the arguments, as the host runtime answers ("command list:" cases).
    if (!out) return E_UNEXPECTED;
    if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_BUNDLE &&
        type != D3D12_COMMAND_LIST_TYPE_COMPUTE && type != D3D12_COMMAND_LIST_TYPE_COPY)
        stub("create_command_list(non-direct type)");
    auto* object = new GraphicsCommandList(type);  // created open, as D3D12 does
    object->record_into(command_allocator);
    object->attach_device(device);
    const HRESULT hr = hand_out(object, riid, out);  // releases the creation reference, so a failure frees the list
    // The initial pipeline state only once the list exists for the caller, as SetPipelineState on it would be.
    if (SUCCEEDED(hr) && initial_state)
        if (GraphicsCommandList* list = GraphicsCommandList::from(static_cast<IUnknown*>(*out)))
            list->set_initial_pipeline(initial_state);
    return hr;
}

HRESULT create_fence(bootytrap::VulkanContext& context, UINT64 initial_value, D3D12_FENCE_FLAGS flags, REFIID riid,
                     void** out, IUnknown* device) {
    if (!out) return E_POINTER;
    *out = nullptr;
    context.set_signal_event_fn([](void* h) { rt::os::handle::set_event(static_cast<HANDLE>(h)); });
    auto* object = new Fence(context, initial_value, flags);
    if (!object->ok()) {
        object->Release();
        return E_FAIL;
    }
    object->attach_device(device);
    return hand_out(object, riid, out);
}

HRESULT set_event_on_multiple_fence_completion(bootytrap::VulkanContext& context, ID3D12Fence* const* fences,
                                               const UINT64* values, UINT count,
                                               D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags, HANDLE event) {
    if (flags != D3D12_MULTIPLE_FENCE_WAIT_FLAG_ALL && flags != D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY)
        return E_INVALIDARG;
    if (!count || !fences || !values) return E_INVALIDARG;  // no fences is refused, as on the host runtime
    std::vector<Fence*> objects(count);
    for (UINT i = 0; i < count; ++i)
        if (!(objects[i] = Fence::from(fences[i]))) return E_INVALIDARG;
    const bool any = flags == D3D12_MULTIPLE_FENCE_WAIT_FLAG_ANY;
    if (!event) {
        // One vkWaitSemaphores call: VK_SEMAPHORE_WAIT_ANY_BIT is the ANY flag, no flag is ALL.
        std::vector<VkSemaphore> semaphores(count);
        for (UINT i = 0; i < count; ++i) semaphores[i] = objects[i]->semaphore();
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.flags = any ? VK_SEMAPHORE_WAIT_ANY_BIT : 0;
        wait.semaphoreCount = count;
        wait.pSemaphores = semaphores.data();
        wait.pValues = values;
        const VkResult result = context.vk.vkWaitSemaphores(context.device(), &wait, UINT64_MAX);
        // Unlike a single fence's blocking SetEventOnCompletion, this path invokes Vulkan directly.
        // A lost device must wake its other registered fence waiters and reject later submissions.
        if (result == VK_ERROR_DEVICE_LOST) context.mark_device_lost();
        return result == VK_SUCCESS ? S_OK : E_FAIL;
    }
    // Each fence's own waiter thread counts the shared waiter down; no thread of its own.
    const auto waiter = std::make_shared<FenceWaiter>(event, any ? 1u : count);
    for (UINT i = 0; i < count && !waiter->done(); ++i) objects[i]->notify(values[i], waiter);
    return S_OK;
}

VkSemaphore queue_progress(const void* queue) {
    auto* q = static_cast<ID3D12CommandQueue*>(const_cast<void*>(queue));
    if (ID3D12CommandQueue* real = d3d12_xs::queue_proxy_real_queue(q)) q = real;  // the Xbox-ABI proxy
    const CommandQueue* cq = CommandQueue::from(q);
    return cq ? cq->progress() : VK_NULL_HANDLE;
}

bool queue_uses_calibrated_timestamps(ID3D12CommandQueue* queue) {
    if (ID3D12CommandQueue* real = d3d12_xs::queue_proxy_real_queue(queue)) queue = real;  // the Xbox-ABI proxy
    const CommandQueue* q = CommandQueue::from(queue);
    return q && q->uses_calibrated_timestamps();
}

HRESULT create_command_signature(bootytrap::IndirectKind kind, UINT byte_stride, REFIID riid, void** out,
                                 IUnknown* device) {
    if (!out) return E_POINTER;
    *out = nullptr;
    auto* sig = new CommandSignature(kind, byte_stride);
    sig->attach_device(device);
    return hand_out(sig, riid, out);
}

bool command_signature_info(ID3D12CommandSignature* signature, bootytrap::IndirectKind& kind, UINT& byte_stride) {
    const CommandSignature* s = CommandSignature::from(signature);
    if (!s) return false;
    kind = s->kind();
    byte_stride = s->stride();
    return true;
}

bootytrap::ReplayResult last_execute_result(ID3D12CommandQueue* queue) {
    if (ID3D12CommandQueue* real = d3d12_xs::queue_proxy_real_queue(queue)) queue = real;  // the Xbox-ABI proxy
    CommandQueue* q = CommandQueue::from(queue);
    return q ? q->last_result() : bootytrap::ReplayResult::unsupported;
}

bool front_back_stencil_ref(ID3D12GraphicsCommandList8* list, UINT& front, UINT& back) {
    const GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    front = l->front_stencil_ref();
    back = l->back_stencil_ref();
    return true;
}

bool label_wait(ID3D12GraphicsCommandList* list, const bootytrap::LabelWait& wait) {
    GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    l->label_wait(wait);
    return true;
}

bool label_write(ID3D12GraphicsCommandList* list, const bootytrap::LabelWrite& write) {
    GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    l->label_write(write);
    return true;
}

bool dispatch_threads(ID3D12GraphicsCommandList* list, std::array<UINT, 3> groups, std::array<std::uint32_t, 3> threads) {
    GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    l->dispatch_threads(groups, threads);
    return true;
}

bool copy_memory(ID3D12GraphicsCommandList* list, std::uint64_t dst_va, std::uint64_t src_va, std::uint64_t size) {
    GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    l->copy_memory(dst_va, src_va, size);
    return true;
}

bool set_depth_bounds(ID3D12GraphicsCommandList* list, float min, float max) {
    GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    l->OMSetDepthBounds(min, max);
    return true;
}

bool set_quad_sample_mask(ID3D12GraphicsCommandList* list, std::uint64_t mask) {
    GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    l->set_quad_sample_mask(mask);
    return true;
}

bool recorded_commands(ID3D12GraphicsCommandList* list, std::vector<bootytrap::Command>& commands) {
    const GraphicsCommandList* l = GraphicsCommandList::from(list);
    if (!l) return false;
    const auto recorded = l->commands().commands();
    commands.assign(recorded.begin(), recorded.end());
    return true;
}

}  // namespace rt::d3d12

namespace rt::d3d12 {
// DEBUG (label trace): the VkSemaphore behind one of this layer's fences, as held Signals name it; null otherwise
const void* fence_semaphore_of(ID3D12Fence* fence) {
    const Fence* f = fence ? Fence::from(fence) : nullptr;
    return f ? static_cast<const void*>(f->semaphore()) : nullptr;
}
}  // namespace rt::d3d12
