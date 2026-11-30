// The device slot table: forwarding, the Xbox device methods, child and heap creation, the slot thunks.
#include "d3d12/xs/proxy.h"

namespace rt::d3d12_xs {
namespace xsd {
// The console device's methods by slot (its function tables in order, after IUnknown and ID3D12Object) and the PC
// device's slot of the method with that name, -1 where the PC has none (the console's own methods)
struct XboxDeviceMethod {
    const char* name;
    int pc;
};
constexpr XboxDeviceMethod kXboxDeviceMethods[] = {
    {"QueryInterface", 0},
    {"AddRef", 1},
    {"Release", 2},
    {"GetPrivateData", 3},
    {"SetPrivateData", 4},
    {"SetPrivateDataInterface", 5},
    {"SetName", 6},
    {"GetNodeCount", 7},
    {"CreateCommandQueue", 8},
    {"CreateCommandAllocator", 9},
    {"CreateGraphicsPipelineState", 10},
    {"CreateComputePipelineState", 11},
    {"CreateCommandList", 12},
    {"CheckFeatureSupport", 13},
    {"CreateDescriptorHeap", 14},
    {"GetDescriptorHandleIncrementSize", 15},
    {"CreateRootSignature", 16},
    {"CreateConstantBufferView", 17},
    {"CreateShaderResourceView", 18},
    {"CreateUnorderedAccessView", 19},
    {"CreateRenderTargetView", 20},
    {"CreateDepthStencilView", 21},
    {"CreateSampler", 22},
    {"CopyDescriptors", 23},
    {"CopyDescriptorsSimple", 24},
    {"GetResourceAllocationInfo", 25},
    {"GetCustomHeapProperties", 26},
    {"CreateCommittedResource", 27},
    {"CreateHeap", 28},
    {"CreatePlacedResource", 29},
    {"CreateReservedResource", 30},
    {"CreateSharedHandle", 31},
    {"OpenSharedHandle", 32},
    {"OpenSharedHandleByName", 33},
    {"MakeResident", 34},
    {"Evict", 35},
    {"CreateFence", 36},
    {"GetDeviceRemovedReason", 37},
    {"GetCopyableFootprints", 38},
    {"CreateQueryHeap", 39},
    {"SetStablePowerState", 40},
    {"CreateCommandSignature", 41},
    {"GetResourceTiling", 42},
    {"GetAdapterLuid", 43},
    {"CreatePlacedResourceX", -1},
    {"CreateComponentPlacedResourceX", -1},
    {"CreatePlacedShaderResourceViewX", -1},
    {"CreatePlacedUnorderedAccessViewX", -1},
    {"CreateCommandQueueX", -1},
    {"SetDriverHintX", -1},
    {"SetHangCallbacksX", -1},
    {"ReportGpuHangX", -1},
    {"SetDebugFlagsX", -1},
    {"GetDebugFlagsX", -1},
    {"SetDebugCallbackX", -1},
    {"CreateDerivedGraphicsPipelineStateX", -1},
    {"SerializeGraphicsPipelineStateX", -1},
    {"DeserializeGraphicsPipelineStateX", -1},
    {"EnableManualGraphicsTLBInvalidationX", -1},
    {"GetDefaultMSAAParametersX", -1},
    {"CreateGraphicsPipelineStateX", -1},
    {"CreateSamplerX", -1},
    {"CreateComputePipelineStateX", -1},
    {"CreateDerivedComputePipelineStateX", -1},
    {"RegisterCustomFenceLocationX", -1},
    {"UnregisterCustomFenceLocationX", -1},
    {"SerializeComputePipelineStateX", -1},
    {"DeserializeComputePipelineStateX", -1},
    {"GetGpuHardwareConfigurationX", -1},
    {"SetDebugErrorFilterX", -1},
    {"CreatePlacedRawShaderResourceViewX", -1},
    {"CreatePlacedRawUnorderedAccessViewX", -1},
    {"SetGpuMemoryPriorityX", -1},
    {"CreateCommandListX", -1},
    {"RegisterPagePoolX", -1},
    {"UnregisterPagePoolX", -1},
    {"CreateCommittedResourceX", -1},
    {"CreateComponentPlacedResourceX1", -1},
    {"SetFrameIntervalX", -1},
    {"ScheduleFrameEventX", -1},
    {"WaitFrameEventX", -1},
    {"GetFrameStatisticsX", -1},
    {"CreateCounterSetX", -1},
    {"CreatePipelineLibrary", 44},
    {"SetEventOnMultipleFenceCompletion", 45},
    {"SetResidencyPriority", 46},
    {"CreatePipelineState", 47},
    {"OpenExistingHeapFromAddress", 48},
    {"OpenExistingHeapFromFileMapping", 49},
    {"EnqueueMakeResident", 50},
    {"CreateCommandList1", 51},
    {"CreateProtectedResourceSession", 52},
    {"CreateCommittedResource1", 53},
    {"CreateHeap1", 54},
    {"CreateReservedResource1", 55},
    {"GetResourceAllocationInfo1", 56},
    {"CreateLifetimeTracker", 57},
    {"RemoveDevice", 58},
    {"EnumerateMetaCommands", 59},
    {"EnumerateMetaCommandParameters", 60},
    {"CreateMetaCommand", 61},
    {"CreateStateObject", 62},
    {"GetRaytracingAccelerationStructurePrebuildInfo", 63},
    {"CheckDriverMatchingIdentifier", 64},
    {"StoreDXRStateObjectDescX_DeprecatedUnused", -1},
    {"SetBackgroundProcessingMode", 65},
    {"GetResourceAllocationInfo2", 68},
    {"CreateCommittedResource2", 69},
    {"CreatePlacedResource1", 70},
    {"CreateSamplerFeedbackUnorderedAccessViewX", -1},
    {"GetCopyableFootprints1", 72},
    {"CreateMinMipShaderResourceViewX", -1},
    {"GetRaytracingAccelerationStructurePrebuildInfoX", -1},
    {"GetShaderResourceViewPRTLODIndexX", -1},
    {"SetShaderResourceViewPRTLODIndexX", -1},
    {"AddBlobToGpuHangDumpX", -1},
    {"RegisterPagePool2X", -1},
    {"SetShaderRecompileCallbackX", -1},
    {"SetCompileTimeShaderPdbPathX", -1},
    {"XboxReserved1", -1},
};

int xbox_device_pc_slot(unsigned slot) {
    return slot < std::size(kXboxDeviceMethods) ? kXboxDeviceMethods[slot].pc : -1;
}

// A device slot this layer does not forward: never silent. The first call of each, with its arguments, goes to the
// log and errors.log (its own kind there), every call to the error counts.
void note_device_unforwarded(unsigned slot, const char* why, std::uint64_t a1, std::uint64_t a2) {
    const char* name = slot < std::size(kXboxDeviceMethods) ? kXboxDeviceMethods[slot].name : "unknown";
    char key[112], line[320];
    std::snprintf(key, sizeof(key), "device slot %u (%s) not forwarded", slot, name);
    std::snprintf(line, sizeof(line), "[rt] d3d12_xs: %s: %s; first args 0x%llx 0x%llx", key, why,
                  (unsigned long long)a1, (unsigned long long)a2);
    if (bootytrap::errors::note("d3d12_xs", key, line)) BT_INFO("d3d12_xs", "%s\n", line + 15);
}

// A device slot past the PC device's vtable (the real device predates the interface): E_NOTIMPL, logged once per
// slot. The generic thunk and the slots the proxy handles itself (31/34/35/45/46/50, 75) log the same line.
HRESULT refuse_beyond_device(unsigned slot, unsigned slot_count) {
    bool expected = false;
    if (slot < kMaxSlots && g_beyond_warned[slot].compare_exchange_strong(expected, true, std::memory_order_relaxed))
        BT_INFO("d3d12_xs", "device slot %u (%s) is beyond the PC device vtable (%u slots); returning "
                     "E_NOTIMPL\n",
                     slot, slot_name(slot), slot_count);
    return E_NOTIMPL;
}

// Device slot 8: CreateCommandQueue(desc, riid, out). Without an output it is the device's own capability answer
// (S_FALSE for a valid description on the PC), as #558 does for slot 14.
HRESULT proxy_create_command_queue(DeviceProxy* self, const D3D12_COMMAND_QUEUE_DESC* desc, const IID* riid,
                                   void** out) {
    note_slot(8);
    if (out) *out = nullptr;  // _COM_Outptr_: NULL on every failure, as slots 14/62/76
    if (!riid) return E_POINTER;
    // The caller's null output goes to the real device on purpose: its answer (S_FALSE, E_UNEXPECTED, ...) is the
    // one to give, although the SDK annotates the parameter as required.
#pragma warning(suppress : 6387)
    if (!out) return self->real->CreateCommandQueue(desc, *riid, nullptr);
    // Console queue flags beyond the PC's one (DISABLE_GPU_TIMEOUT, 0x1): the retail executable asks for a compute
    // queue with flags 0x2 through slot 48 (RVA 0x2478853). ASSUMPTION: a console scheduling hint with no PC
    // counterpart; the PC runtime refuses unknown flags with E_INVALIDARG, so they are dropped (logged once per value).
    D3D12_COMMAND_QUEUE_DESC pc_desc{};
    if (desc) {
        pc_desc = *desc;
        const auto console_flags = static_cast<unsigned>(desc->Flags) &
                                   ~static_cast<unsigned>(D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT);
        if (console_flags) {
            static std::atomic<unsigned> logged{0};
            if ((logged.fetch_or(console_flags, std::memory_order_relaxed) & console_flags) != console_flags) {
                BT_INFO("d3d12_xs", "CreateCommandQueue: dropping console queue flags 0x%x (type %d)\n",
                             console_flags, static_cast<int>(desc->Type));
            }
            pc_desc.Flags = static_cast<D3D12_COMMAND_QUEUE_FLAGS>(static_cast<unsigned>(desc->Flags) & ~console_flags);
        }
        desc = &pc_desc;
    }
    void* created = nullptr;
    const HRESULT hr = self->real->CreateCommandQueue(desc, __uuidof(ID3D12CommandQueue), &created);
    if (FAILED(hr)) return hr;
    return wrap_child<ChildKind::queue>(static_cast<IUnknown*>(created), self, riid, out);
}

// Xbox device slot 78 (public HLE): SetFrameIntervalX(output, interval_us, latency, flags). The output and flags are
// not used before a presenter exists. The period is a vblank period in microseconds in the public samples (16667 for
// 60 Hz), and latency is the allowed frames in flight. S_OK even for 0: a boot must not abort here, and nothing paces.
HRESULT proxy_set_frame_interval_x(DeviceProxy* self, std::uint64_t output, std::uint64_t interval_us,
                                   std::uint64_t latency, std::uint64_t flags) {
    (void)output;
    (void)flags;
    self->frame_interval_us.store(static_cast<std::uint32_t>(interval_us), std::memory_order_relaxed);
    self->frame_latency.store(static_cast<std::uint32_t>(latency ? latency : 1), std::memory_order_relaxed);
    return S_OK;
}

// Xbox device slot 79 (public HLE): ScheduleFrameEventX(event, offset_us, pEvent, flags); our pacer has only the origin.
HRESULT proxy_schedule_frame_event_x(DeviceProxy* self, std::uint64_t event, std::uint64_t offset_us,
                                     std::uint64_t flags) {
    (void)event;
    (void)offset_us;
    (void)flags;
    self->frame_event_scheduled.store(true, std::memory_order_relaxed);
    return S_OK;
}

// Xbox device slot 80: WaitFrameEventX(event, timeout_ms, reserved, flags, &token). The retail executable calls it in
// its present function (FUN_142481e90) twice: right after PresentX for the next frame's token, as (0 = the origin
// event, timeout 0, 0, flags 2, &token) with an int3 on a failed HRESULT (RVA 0x2482448); and on another path as
// (2, INFINITE, 0, 0, &local) (RVA 0x2482405). So the origin call must succeed, and it is where the frame is paced: it
// waits on the device pacer (SetFrameIntervalX's period, 33333 us from the title, so 30 frames a second) for the next
// origin and hands out that token. Without an interval yet, or for any other event, it returns at once with a fresh
// token as before. A null token pointer is E_POINTER, as a _Out_ parameter.
HRESULT proxy_wait_frame_event_x(DeviceProxy* self, std::uint64_t event, std::uint64_t timeout_ms,
                                 std::uint64_t flags, std::uint64_t token_word) {
    (void)timeout_ms;
    auto* token = reinterpret_cast<std::uint64_t*>(token_word);
    if (!token) return E_POINTER;
    {   // which waits the title makes, by (event, flags): logged at 1, 2, 4, ... calls of each
        static std::mutex mutex;
        static std::map<std::uint64_t, std::uint64_t> calls;
        std::lock_guard lock(mutex);
        const std::uint64_t n = ++calls[(event << 32) | (flags & 0xffffffffu)];
        if ((n & (n - 1)) == 0)
            BT_INFO("d3d12_xs", "WaitFrameEventX event %llu flags 0x%llx timeout %llu: call %llu\n",
                         static_cast<unsigned long long>(event), static_cast<unsigned long long>(flags),
                         static_cast<unsigned long long>(timeout_ms), static_cast<unsigned long long>(n));
    }
    if (event == bootytrap::frame_event_origin && device_pacer().registered()) {
        std::uint64_t paced = 0;
        if (device_pacer().wait_frame_event(bootytrap::frame_event_origin, bootytrap::infinite_timeout_ms,
                                            static_cast<std::uint32_t>(flags), &paced) == bootytrap::pacer_hr::ok) {
            *token = paced;
            return S_OK;
        }
    }
    std::uint64_t value = self->frame_next_token.fetch_add(1, std::memory_order_relaxed);
    if (value == 0) value = self->frame_next_token.fetch_add(1, std::memory_order_relaxed);  // skip the null token
    *token = value;
    return S_OK;
}

// Xbox device slot 73 (public HLE): CreateCommandListX(desc, allocator, initial_state, riid, out). The console call is
// not the PC six-argument form: the type is the first word of D3D12XBOX_COMMAND_LIST_DESC and there is no node mask
// (the HLE passes 0). The second desc word is logged, not interpreted: its public layout is not established.
HRESULT proxy_create_command_list_x(DeviceProxy* self, std::uint64_t desc_word, std::uint64_t allocator_word,
                                    std::uint64_t initial_state_word, const IID* riid, void** out) {
    if (out) *out = nullptr;
    if (!desc_word || !allocator_word) return E_INVALIDARG;
    if (!riid) return E_POINTER;
    if (!out) return E_POINTER;

    std::uint32_t words[2] = {};
    std::memcpy(words, reinterpret_cast<const void*>(desc_word), sizeof(words));
    auto type = static_cast<D3D12_COMMAND_LIST_TYPE>(words[0]);
    if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_BUNDLE &&
        type != D3D12_COMMAND_LIST_TYPE_COMPUTE && type != D3D12_COMMAND_LIST_TYPE_COPY)
        type = D3D12_COMMAND_LIST_TYPE_DIRECT;  // as the public HLE does

    BT_INFO_FIRST(1, "d3d12_xs", "slot 73 CreateCommandListX desc words 0x%08x 0x%08x -> node mask 0, type %d\n",
                 words[0], words[1], static_cast<int>(type));

    // Bootytrap wraps its Vulkan allocators; a PC allocator comes back unwrapped and is passed as it is. Pipeline states
    // are not wrapped by this proxy, so initial_state is already the real object (a proxy there is passed through too).
    auto* allocator = allocator_proxy_real_allocator(reinterpret_cast<void*>(allocator_word));
    if (!allocator) allocator = reinterpret_cast<ID3D12CommandAllocator*>(allocator_word);
    auto* initial_state = reinterpret_cast<ID3D12PipelineState*>(initial_state_word);
    return self->real->CreateCommandList(0, type, allocator, initial_state, *riid, out);
}

// Device slot 36: CreateFence(initial_value, flags, riid, out).
HRESULT proxy_create_fence(DeviceProxy* self, std::uint64_t initial_value, std::uint64_t flags, const IID* riid,
                           void** out) {
    note_slot(36);
    if (out) *out = nullptr;  // as slot 8
    if (!riid) return E_POINTER;
    const auto fence_flags = static_cast<D3D12_FENCE_FLAGS>(static_cast<std::uint32_t>(flags));
#pragma warning(suppress : 6387)  // the caller's null output, on purpose (see slot 8)
    if (!out) return self->real->CreateFence(initial_value, fence_flags, *riid, nullptr);
    void* created = nullptr;
    const HRESULT hr = self->real->CreateFence(initial_value, fence_flags, __uuidof(ID3D12Fence), &created);
    if (FAILED(hr)) return hr;
    return wrap_child<ChildKind::fence>(static_cast<IUnknown*>(created), self, riid, out);
}

// True when `allocator` is one whose consumers resolve allocator proxies: Bootytrap's own Vulkan-layer allocator,
// whose lists (CreateCommandList, Reset) find the real allocator through allocator_proxy_real_allocator. A PC
// runtime allocator does not answer the tag, and its lists would take a proxy for their own allocator.
bool resolves_allocator_proxies(IUnknown* allocator) {
    void* found = nullptr;
    // The tag query adds no reference (d3d12_com_object.h, Object::QueryInterface): nothing to release
    return SUCCEEDED(allocator->QueryInterface(kBootytrapCommandAllocatorTag, &found)) && found;
}

// Device slot 9: CreateCommandAllocator(type, riid, out). An allocator proxy where the list side resolves it (see
// resolves_allocator_proxies); any other allocator goes back unchanged, logged once, so the host runtime's lists
// never see a proxy. Null output and null IID as slot 8.
HRESULT proxy_create_command_allocator(DeviceProxy* self, std::uint64_t type, const IID* riid, void** out) {
    note_slot(9);
    if (out) *out = nullptr;  // as slot 8
    if (!riid) return E_POINTER;
    const auto list_type = static_cast<D3D12_COMMAND_LIST_TYPE>(static_cast<std::uint32_t>(type));
#pragma warning(suppress : 6387)  // the caller's null output, on purpose (see slot 8)
    if (!out) return self->real->CreateCommandAllocator(list_type, *riid, nullptr);
    void* created = nullptr;
    const HRESULT hr = self->real->CreateCommandAllocator(list_type, __uuidof(ID3D12CommandAllocator), &created);
    if (FAILED(hr)) return hr;
    if (!created) return E_FAIL;
    auto* allocator = static_cast<IUnknown*>(created);
    if (!resolves_allocator_proxies(allocator)) {
        BT_INFO_FIRST(1, "d3d12_xs", "allocators of this device are not wrapped: its command lists "
                             "cannot resolve an allocator proxy\n");
        const HRESULT asked = allocator->QueryInterface(*riid, out);
        allocator->Release();
        return asked;
    }
    return wrap_child<ChildKind::allocator>(allocator, self, riid, out);
}

// Device slot 32: OpenSharedHandle(handle, riid, out). The object is opened as asked; when it is a fence (whatever
// interface was asked for, IUnknown included) the title gets a fence proxy, anything else (heaps, resources) is
// returned unchanged.
HRESULT proxy_open_shared_handle(DeviceProxy* self, std::uint64_t handle, const IID* riid, void** out) {
    note_slot(32);
    if (out) *out = nullptr;  // as slot 8
    if (!riid) return E_POINTER;
    const auto shared = reinterpret_cast<HANDLE>(handle);
    if (!out) return self->real->OpenSharedHandle(shared, *riid, nullptr);
    void* opened = nullptr;
    HRESULT hr = self->real->OpenSharedHandle(shared, *riid, &opened);
    if (FAILED(hr) || !opened) return FAILED(hr) ? hr : E_FAIL;
    void* fence = nullptr;
    if (FAILED(static_cast<IUnknown*>(opened)->QueryInterface(__uuidof(ID3D12Fence), &fence)) || !fence) {
        *out = opened;  // not a fence
        return hr;
    }
    static_cast<IUnknown*>(opened)->Release();
    return wrap_child<ChildKind::fence>(static_cast<IUnknown*>(fence), self, riid, out);
}

// Device slots that take heap, queue or fence objects: the real runtime gets the real objects.
//   31 CreateSharedHandle(object, attributes, access, name, handle)
//   34 MakeResident(count, objects)      35 Evict(count, objects)
//   45 SetEventOnMultipleFenceCompletion(fences, values, count, flags, event)            (ID3D12Device1)
//   46 SetResidencyPriority(count, objects, priorities)                                  (ID3D12Device1)
//   50 EnqueueMakeResident(flags, count, objects, fence, value)                          (ID3D12Device3)
template <unsigned Slot>
HRESULT proxy_unwrapping_call(DeviceProxy* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                              std::uint64_t a4, std::uint64_t a5) {
    note_slot(Slot);
    if (Slot >= self->slot_count) return refuse_beyond_device(Slot, self->slot_count);  // predates the interface
    UnwrappedArray objects;
    std::uint64_t r1 = a1, r2 = a2, r3 = a3, r4 = a4;
    if constexpr (Slot == 31) {
        r1 = unwrap_object(a1);
    } else if constexpr (Slot == 34 || Slot == 35 || Slot == 46) {
        if (!objects.fill(a2, a1)) return E_OUTOFMEMORY;
        if (objects.data()) r2 = objects.data();
    } else if constexpr (Slot == 45) {
        if (!objects.fill(a1, a3)) return E_OUTOFMEMORY;
        if (objects.data()) r1 = objects.data();
    } else if constexpr (Slot == 50) {
        if (!objects.fill(a3, a2)) return E_OUTOFMEMORY;
        if (objects.data()) r3 = objects.data();
        r4 = unwrap_object(a4);
    }
    // r1-r4 differ from a1-a4 only in a position the method takes, so the title's frame has that word.
    return static_cast<HRESULT>(static_cast<std::uint32_t>(forward_device<Slot>(self, r1, r2, r3, r4, a5)));
}

HRESULT proxy_create_descriptor_heap(DeviceProxy* self, const D3D12_DESCRIPTOR_HEAP_DESC* desc, const IID* riid,
                                     void** out) {
    note_slot(14);
    if (out) *out = nullptr;  // _COM_Outptr_: NULL on every failure, as the PC device does
    if (!riid) return E_POINTER;
    // No output: a capability check, answered by the device (S_FALSE, as on the PC).
    if (!out) return self->real->CreateDescriptorHeap(desc, *riid, nullptr);

    void* created = nullptr;
    HRESULT hr = self->real->CreateDescriptorHeap(desc, __uuidof(ID3D12DescriptorHeap), &created);
    if (FAILED(hr) || !created) return FAILED(hr) ? hr : E_FAIL;

    ID3D12DescriptorHeap* heap = static_cast<ID3D12DescriptorHeap*>(created);
    hr = create_heap_proxy(heap, self, *riid, out);
    if (FAILED(hr)) heap->Release();
    return hr;
}

// The Xbox slot 62 takes two more words between the description and the IID: (desc, w2, w3, riid, out). Measured
// on the package's XboxBvhBuilder.dll (its constructor passes w2 = w3 = 0 and IID_ID3D12PipelineState in the fourth
// argument), as the prior art had recorded. Their meaning is unknown; non-zero values are logged once.
HRESULT proxy_create_compute_pipeline_state(DeviceProxy* self, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                            std::uint64_t w2, std::uint64_t w3, const IID* riid, void** out) {
    note_slot(62);
    if (w2 || w3) {
        BT_INFO_FIRST(1, "d3d12_xs", "slot 62 extra words 0x%llx 0x%llx (ignored)\n",
                     static_cast<unsigned long long>(w2), static_cast<unsigned long long>(w3));
    }
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!riid) return E_POINTER;
    return self->real->CreateComputePipelineState(desc, *riid, out);
}

template <unsigned Slot>
std::uint64_t WINAPI proxy_slot(DeviceProxy* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                                std::uint64_t a4, std::uint64_t a5, std::uint64_t a6, std::uint64_t a7,
                                std::uint64_t a8, std::uint64_t a9, std::uint64_t a10, std::uint64_t a11,
                                std::uint64_t a12, std::uint64_t a13, std::uint64_t a14) {
    if constexpr (Slot == 0) {
        return hr_to_u64(proxy_query_interface(self, reinterpret_cast<const IID*>(a1),
                                               reinterpret_cast<void**>(a2)));
    } else if constexpr (Slot == 1) {
        return proxy_add_ref(self);
    } else if constexpr (Slot == 2) {
        return proxy_release(self);
    } else if constexpr (Slot == 8) {
        return hr_to_u64(proxy_create_command_queue(self, reinterpret_cast<const D3D12_COMMAND_QUEUE_DESC*>(a1),
                                                    reinterpret_cast<const IID*>(a2), reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 48) {
        // On the PC slot 48 is ID3D12Device3::OpenExistingHeapFromAddress(address, riid, out). The retail executable
        // calls it right after slot 8 with the same shape as slot 8 (RVA 0x2478813): RDX points at a 16-byte
        // D3D12_COMMAND_QUEUE_DESC {Type 2 (compute), Priority 0, Flags 1 (DISABLE_GPU_TIMEOUT), NodeMask 0},
        // R8 at IID_ID3D12CommandQueue and R9 at the output, and breaks unless the result is a success. So on the
        // console's device this slot creates a command queue too. ASSUMPTION: it is CreateCommandQueue with the same
        // description (the console vtable differs from the PC one here, as at slots 62 and 76). Any other IID still
        // goes to the PC method.
        const auto* const riid = reinterpret_cast<const IID*>(a2);
        if (riid && *riid == __uuidof(ID3D12CommandQueue) && a1 != 0) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                const auto* desc = reinterpret_cast<const D3D12_COMMAND_QUEUE_DESC*>(a1);
                BT_INFO("d3d12_xs", "device slot 48 with IID_ID3D12CommandQueue: creating a queue "
                             "(type %d, priority %d, flags 0x%x, node mask 0x%x)\n",
                             static_cast<int>(desc->Type), desc->Priority, static_cast<unsigned>(desc->Flags),
                             desc->NodeMask);
            }
            return hr_to_u64(proxy_create_command_queue(self, reinterpret_cast<const D3D12_COMMAND_QUEUE_DESC*>(a1),
                                                        riid, reinterpret_cast<void**>(a3)));
        }
        note_slot(Slot);
        if (Slot >= self->slot_count) return hr_to_u64(refuse_beyond_device(Slot, self->slot_count));
        using ForwardFn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t);
        return reinterpret_cast<ForwardFn>(self->real_vtable[Slot])(self->real, a1, a2, a3, a4, a5);
    } else if constexpr (Slot == 78) {
        note_slot(Slot);
        return hr_to_u64(xs_set_frame_interval(a1, static_cast<std::uint32_t>(a2), static_cast<std::uint32_t>(a3),
                                               static_cast<std::uint32_t>(a4)));
    } else if constexpr (Slot == 79) {
        note_slot(Slot);
        return hr_to_u64(xs_schedule_frame_event(static_cast<std::uint32_t>(a1), static_cast<std::uint32_t>(a2), a3,
                                                 static_cast<std::uint32_t>(a4)));
    } else if constexpr (Slot == 73) {
        // The console command list (see list_probe): RDX desc, R8 allocator, R9 0, then riid and out on the stack.
        const auto* const riid = reinterpret_cast<const IID*>(a4);
        // The executable asks for two interfaces here: the console list IID and IID_ID3D12GraphicsCommandList
        // (RVA 0x17f6d3b). On the console both are the console-ordered list, so both get a probe.
        if (list_probe::mode() != list_probe::Mode::off && riid &&
            (*riid == list_probe::kConsoleListIid || *riid == __uuidof(ID3D12GraphicsCommandList))) {
            note_slot(73);
            return hr_to_u64(list_probe::create(reinterpret_cast<const std::uint32_t*>(a1), *riid,
                                                reinterpret_cast<void**>(a5), self->real,
                                                reinterpret_cast<void*>(a2)));
        }
        {
            char where[48];
            list_probe::format_caller(_ReturnAddress(), where, sizeof(where));
            BT_INFO("list-probe", "device slot 73 not a console list, from %s, args 0x%llx 0x%llx "
                         "0x%llx 0x%llx 0x%llx 0x%llx: forwarded\n", where,
                         static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2),
                         static_cast<unsigned long long>(a3), static_cast<unsigned long long>(a4),
                         static_cast<unsigned long long>(a5), static_cast<unsigned long long>(a6));
            if (riid && !IsBadReadPtr(riid, sizeof(IID))) {
                BT_INFO("list-probe", "  a4 as IID {%08lx-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x}\n",
                             riid->Data1, riid->Data2, riid->Data3, riid->Data4[0], riid->Data4[1], riid->Data4[2],
                             riid->Data4[3], riid->Data4[4], riid->Data4[5], riid->Data4[6], riid->Data4[7]);
            }
        }
        note_slot(Slot);
        if (Slot >= self->slot_count) return hr_to_u64(refuse_beyond_device(Slot, self->slot_count));
        using ForwardFn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t);
        return reinterpret_cast<ForwardFn>(self->real_vtable[Slot])(self->real, a1, a2, a3, a4, a5, a6);
    } else if constexpr (Slot == 9) {
        return hr_to_u64(proxy_create_command_allocator(self, a1, reinterpret_cast<const IID*>(a2),
                                                        reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 36) {
        return hr_to_u64(proxy_create_fence(self, a1, a2, reinterpret_cast<const IID*>(a3),
                                            reinterpret_cast<void**>(a4)));
    } else if constexpr (Slot == 32) {
        return hr_to_u64(proxy_open_shared_handle(self, a1, reinterpret_cast<const IID*>(a2),
                                                  reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 26) {
        note_slot(26);
        void* ret = nullptr;
        std::uint64_t args[3] = {};
        bool xbox_order = false;
        DeviceProxy* const device = struct_return_call(self, a1, {a2, a3, a4, a5}, &ret, args, xbox_order);
        if (!device || !ret) return 0;
        note_struct_return_order(26, xbox_order);
        *static_cast<D3D12_HEAP_PROPERTIES*>(ret) = device->real->GetCustomHeapProperties(
            static_cast<UINT>(args[0]), static_cast<D3D12_HEAP_TYPE>(static_cast<std::uint32_t>(args[1])));
        return reinterpret_cast<std::uint64_t>(ret);
    } else if constexpr (Slot == 25) {
        // GetResourceAllocationInfo(visibleMask, numResourceDescs, pResourceDescs). The descriptions are Xbox ones:
        // their layout word is not a PC value (see slot 76), so each is copied with the PC layout slot 76 uses.
        // ASSUMPTION: the array stride is sizeof(D3D12_RESOURCE_DESC) (56); only the 56-byte prefix is measured.
        note_slot(25);
        void* ret = nullptr;
        std::uint64_t args[3] = {};
        bool xbox_order = false;
        DeviceProxy* const device = struct_return_call(self, a1, {a2, a3, a4, a5}, &ret, args, xbox_order);
        if (!device || !ret) return 0;
        note_struct_return_order(25, xbox_order);
        const auto count = static_cast<UINT>(args[1]);
        const auto* const xbox_descs = reinterpret_cast<const D3D12_RESOURCE_DESC*>(args[2]);
        auto* const info = static_cast<D3D12_RESOURCE_ALLOCATION_INFO*>(ret);
        if (count == 0 || !xbox_descs) {
            *info = {0, 0};
            return reinterpret_cast<std::uint64_t>(ret);
        }
        std::unique_ptr<D3D12_RESOURCE_DESC[]> pc_descs(new (std::nothrow) D3D12_RESOURCE_DESC[count]);
        if (!pc_descs) {
            *info = {~0ull, 0};
            return reinterpret_cast<std::uint64_t>(ret);
        }
        for (UINT i = 0; i < count; ++i) {
            pc_descs[i] = xbox_descs[i];
            pc_descs[i].Layout = pc_descs[i].Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                                     ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                     : D3D12_TEXTURE_LAYOUT_UNKNOWN;
            // Console flag bits above the PC's (0x100000, 0x200000, ... as slot 127 sees) are not PC flags.
            pc_descs[i].Flags =
                pc_resource_flags(static_cast<std::uint32_t>(pc_descs[i].Flags));
        }
        *info = device->real->GetResourceAllocationInfo(static_cast<UINT>(args[0]), count, pc_descs.get());
        if (info->SizeInBytes == ~0ull) {
            // A console texture format the PC device cannot make a UAV of (B5G5R5A1 on NVIDIA): ask without UAV, as
            // the layer cannot make such a texture with storage usage either.
            bool any = false;
            for (UINT i = 0; i < count; ++i)
                if (pc_descs[i].Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
                    (pc_descs[i].Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
                    pc_descs[i].Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                    any = true;
                }
            if (any) *info = device->real->GetResourceAllocationInfo(static_cast<UINT>(args[0]), count, pc_descs.get());
        }
        // One texture with a console layout (word 0, which the streamer's 4 KiB textures carry, or 0x100 | mode): the
        // console's size. The streamer reads such a texture whole, this many bytes (FUN_140343e80 via
        // TexStream_RegisterTexture path B), from a chunk the archive compressed whole. sp32/sp33: the PC's linear
        // size read one page of a four-page chunk (game+0x4ffd879).
        // Only plain textures: render targets, depth and UAV textures are the layer's own, made at the PC size
        // (sp34: 3840x2160 targets got a smaller console size than the PC image needs).
        constexpr auto kTargetFlags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (count == 1 && xbox_descs[0].Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
            !(pc_descs[0].Flags & kTargetFlags)) {
            const auto word = static_cast<std::uint32_t>(xbox_descs[0].Layout);
            const std::uint32_t mode = word == 0 ? 5 : title_swizzle(xbox_descs[0]);
            D3D12_RESOURCE_DESC desc = xbox_descs[0];
            desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            if (const std::uint64_t size = mode ? rt::xg::tiled_size(desc, mode) : 0) {
                const std::uint64_t alignment = mode == 5 ? 4096 : 65536;
                BT_INFO_FIRST(16, "d3d12_xs",
                        "slot 25: %llux%ux%u format %u mips %u layout 0x%x: 0x%llx console, 0x%llx PC\n",
                        (unsigned long long)desc.Width, desc.Height, unsigned(desc.DepthOrArraySize),
                        unsigned(desc.Format), unsigned(desc.MipLevels), word, (unsigned long long)size,
                        (unsigned long long)info->SizeInBytes);
                *info = {size, alignment};
            }
        }
        if (info->SizeInBytes == ~0ull) {
            BT_INFO_FIRST(8, "d3d12_xs", "slot 25 refused: dimension %d %llux%ux%u mips %u format %u samples %u "
                                 "xbox layout 0x%x xbox flags 0x%x\n",
                         static_cast<int>(xbox_descs[0].Dimension),
                         static_cast<unsigned long long>(xbox_descs[0].Width), xbox_descs[0].Height,
                         static_cast<unsigned>(xbox_descs[0].DepthOrArraySize),
                         static_cast<unsigned>(xbox_descs[0].MipLevels),
                         static_cast<unsigned>(xbox_descs[0].Format), xbox_descs[0].SampleDesc.Count,
                         static_cast<unsigned>(xbox_descs[0].Layout),
                         static_cast<unsigned>(xbox_descs[0].Flags));
        }
        return reinterpret_cast<std::uint64_t>(ret);
    } else if constexpr (Slot == 108) {
        // ID3D12Device8::GetResourceAllocationInfo2(visibleMask, numResourceDescs, pResourceDescs,
        // pResourceAllocationInfo1), a struct return in the Xbox order (measured at the retail executable's RVA
        // 0xabfda9/0xabfe07: RCX = a 16-byte return, RDX = the device, R8 = 1, R9 = 1, then the descriptions and a
        // D3D12_RESOURCE_ALLOCATION_INFO1 out). The title first asks with Alignment 0x1000 and asks again with 0 when
        // the answer is not 4 KiB aligned. The descriptions are D3D12_RESOURCE_DESC1, 72 bytes each (the 0x38-byte
        // description, then a sampler-feedback mip region), as VIctory's device method 0x360 has them: read at that
        // stride, a second description was garbage and the size came back invalid (the title's int3 at RVA 0xabfe1b).
        // Each description's first 0x38 bytes are converted as slot 25 does.
        note_slot(108);
        void* ret = nullptr;
        std::uint64_t args[3] = {};
        bool xbox_order = false;
        DeviceProxy* const device = struct_return_call(self, a1, {a2, a3, a4, a5}, &ret, args, xbox_order);
        if (!device || !ret) return 0;
        auto* const each = reinterpret_cast<D3D12_RESOURCE_ALLOCATION_INFO1*>(a5);
        const auto count = static_cast<UINT>(args[1]);
        const auto* const xbox_descs = reinterpret_cast<const D3D12_RESOURCE_DESC*>(args[2]);
        auto* const info = static_cast<D3D12_RESOURCE_ALLOCATION_INFO*>(ret);
        if (count == 0 || !xbox_descs || count > 4096) {
            *info = {0, 0};
            return reinterpret_cast<std::uint64_t>(ret);
        }
        constexpr std::size_t kDesc1Size = 72;  // sizeof(D3D12_RESOURCE_DESC1)
        std::vector<D3D12_RESOURCE_DESC> pc_descs(count);
        for (UINT i = 0; i < count; ++i)
            std::memcpy(&pc_descs[i], reinterpret_cast<const std::uint8_t*>(xbox_descs) + kDesc1Size * i,
                        sizeof(D3D12_RESOURCE_DESC));
        for (auto& d : pc_descs) {
            d.Layout = d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                                                      : D3D12_TEXTURE_LAYOUT_UNKNOWN;
            d.Flags = pc_resource_flags(static_cast<std::uint32_t>(d.Flags));
        }
        ID3D12Device4* device4 = nullptr;
        if (FAILED(device->real->QueryInterface(IID_PPV_ARGS(&device4))) || !device4) {
            *info = device->real->GetResourceAllocationInfo(static_cast<UINT>(args[0]), count, pc_descs.data());
        } else {
            *info = device4->GetResourceAllocationInfo1(static_cast<UINT>(args[0]), count, pc_descs.data(), each);
            if (info->SizeInBytes == ~0ull) {
                // As slot 25: a console texture format the device cannot make a UAV of is asked for again without UAV.
                bool any = false;
                for (auto& d : pc_descs)
                    if (d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
                        d.Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                        any = true;
                    }
                if (any) *info = device4->GetResourceAllocationInfo1(static_cast<UINT>(args[0]), count, pc_descs.data(), each);
            }
            device4->Release();
        }
        if (info->SizeInBytes == ~0ull) {
            BT_INFO_FIRST(8, "d3d12_xs", "slot 108 refused: dimension %d %llux%ux%u mips %u format %u samples %u "
                                 "flags 0x%x\n",
                         static_cast<int>(xbox_descs[0].Dimension),
                         static_cast<unsigned long long>(xbox_descs[0].Width), xbox_descs[0].Height,
                         static_cast<unsigned>(xbox_descs[0].DepthOrArraySize),
                         static_cast<unsigned>(xbox_descs[0].MipLevels), static_cast<unsigned>(xbox_descs[0].Format),
                         xbox_descs[0].SampleDesc.Count, static_cast<unsigned>(xbox_descs[0].Flags));
        }
        BT_INFO_FIRST(4, "d3d12_xs", "slot 108 GetResourceAllocationInfo1 (%s order): %u desc(s), first "
                             "dimension %d width %llu alignment 0x%llx -> %llu bytes, alignment 0x%llx\n",
                     xbox_order ? "Xbox" : "PC", count, static_cast<int>(xbox_descs[0].Dimension),
                     static_cast<unsigned long long>(xbox_descs[0].Width),
                     static_cast<unsigned long long>(xbox_descs[0].Alignment),
                     static_cast<unsigned long long>(info->SizeInBytes),
                     static_cast<unsigned long long>(info->Alignment));
        return reinterpret_cast<std::uint64_t>(ret);
    } else if constexpr (Slot == 31 || Slot == 34 || Slot == 35) {
        return hr_to_u64(proxy_unwrapping_call<Slot>(self, a1, a2, a3, a4, a5));
    } else if constexpr (Slot == 84 || Slot == 85 || Slot == 89) {
        // SetEventOnMultipleFenceCompletion, SetResidencyPriority, EnqueueMakeResident: the PC's slots 45, 46 and 50
        // (the console's Device1+ methods come after its own 44-82)
        return hr_to_u64(proxy_unwrapping_call<Slot == 84 ? 45u : Slot == 85 ? 46u : 50u>(self, a1, a2, a3, a4, a5));
    } else if constexpr (Slot == 81) {
        note_slot(Slot);
        return hr_to_u64(xs_get_frame_statistics(a1, std::uint32_t(a2), reinterpret_cast<UINT*>(a3),
                                                 reinterpret_cast<std::uint8_t*>(a4)));
    } else if constexpr (Slot == 14) {
        return hr_to_u64(proxy_create_descriptor_heap(
            self, reinterpret_cast<const D3D12_DESCRIPTOR_HEAP_DESC*>(a1),
            reinterpret_cast<const IID*>(a2), reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 62) {
        return hr_to_u64(proxy_create_compute_pipeline_state(
            self, reinterpret_cast<const D3D12_COMPUTE_PIPELINE_STATE_DESC*>(a1), a2, a3,
            reinterpret_cast<const IID*>(a4), reinterpret_cast<void**>(a5)));
    } else if constexpr (Slot == 67) {
        return hr_to_u64(proxy_create_compute_pipeline_from_native_code(
            self, reinterpret_cast<const void*>(a1), reinterpret_cast<const IID*>(a2),
            reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 74) {
        return hr_to_u64(proxy_register_page_pool(self, a1, static_cast<std::uint32_t>(a2),
                                                  reinterpret_cast<std::uint64_t*>(a3)));
    } else if constexpr (Slot == 61) {
        proxy_create_sampler_x(self, reinterpret_cast<const std::uint8_t*>(a1), D3D12_CPU_DESCRIPTOR_HANDLE{a2});
        return 0;
    } else if constexpr (Slot == 41) {
        return hr_to_u64(proxy_create_command_signature(self, reinterpret_cast<const D3D12_COMMAND_SIGNATURE_DESC*>(a1),
                                                        reinterpret_cast<ID3D12RootSignature*>(a2),
                                                        reinterpret_cast<const IID*>(a3), reinterpret_cast<void**>(a4)));
    } else if constexpr (Slot == 127) {
        return hr_to_u64(proxy_create_committed_resource3(
            self, reinterpret_cast<const D3D12_HEAP_PROPERTIES*>(a1), static_cast<std::uint32_t>(a2),
            reinterpret_cast<const D3D12_RESOURCE_DESC*>(a3), static_cast<std::uint32_t>(a4),
            reinterpret_cast<const D3D12_CLEAR_VALUE*>(a5), a6, static_cast<std::uint32_t>(a7),
            reinterpret_cast<const DXGI_FORMAT*>(a8), reinterpret_cast<const IID*>(a9), reinterpret_cast<void**>(a10)));
    } else if constexpr (Slot == 55) {
        return hr_to_u64(proxy_create_derived_pipeline(self, reinterpret_cast<void*>(a1), static_cast<std::uint32_t>(a2),
                                                       reinterpret_cast<const std::uint8_t*>(a3),
                                                       reinterpret_cast<const IID*>(a4), reinterpret_cast<void**>(a5)));
    } else if constexpr (Slot == 57) {
        return hr_to_u64(proxy_create_console_graphics_pipeline(self, reinterpret_cast<const void*>(a1),
                                                                reinterpret_cast<const IID*>(a2),
                                                                reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 71) {
        // Console slot 71: a buffer UAV straight from a GPU VA, no resource (FUN_14511f160 at RVA 0x511f267):
        // (D3D12_RESOURCE_DESC* of the buffer, D3D12_UNORDERED_ACCESS_VIEW_DESC* with the VA at +0x28, destination
        // CPU handle). Forwarded, it reached the PC device's CreateSamplerFeedbackUnorderedAccessView and wrote
        // nothing (sp70: 372 calls), so the descriptors held whatever the slot had before.
        note_slot(Slot);
        const auto* resource = reinterpret_cast<const D3D12_RESOURCE_DESC*>(a1);
        const auto* view = reinterpret_cast<const D3D12_UNORDERED_ACCESS_VIEW_DESC*>(a2);
        const std::uint64_t va = view ? *reinterpret_cast<const std::uint64_t*>(reinterpret_cast<const std::uint8_t*>(view) + 0x28) : 0;
        const bool ok = view && d3d12::write_buffer_uav_at(*view, va, resource ? resource->Width : 0,
                                                           D3D12_CPU_DESCRIPTOR_HANDLE{std::size_t(a3)});
        static std::atomic<int> logged{0}, failed{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 3 || (!ok && failed.fetch_add(1, std::memory_order_relaxed) < 8))
            BT_INFO("d3d12_xs", "device slot 71 (buffer UAV at a VA): format %d, %u elements of %u bytes, flags 0x%x, VA "
                    "0x%llx, buffer of %llu bytes, flags 0x%x -> %s\n", view ? int(view->Format) : -1,
                    view ? view->Buffer.NumElements : 0u, view ? view->Buffer.StructureByteStride : 0u,
                    view ? unsigned(view->Buffer.Flags) : 0u, (unsigned long long)va,
                    resource ? (unsigned long long)resource->Width : 0ull, resource ? unsigned(resource->Flags) : 0u,
                    ok ? "written" : "NOT written");
        return 0;
    } else if constexpr (Slot == 86) {
        // Console slot 86 is CreatePipelineState(stream desc, riid, out): the retail title's graphics pipeline compile
        // (RVA 0x2479a7f) passes a {size, pointer} stream. Forwarded to PC slot 86 it reached an unrelated method and
        // every graphics pipeline failed, so no draw was ever issued.
        note_slot(Slot);
        constexpr unsigned kPcCreatePipelineState = 47;  // ID3D12Device2
        using CreateFn = HRESULT(STDMETHODCALLTYPE*)(void*, const void*, const IID*, void**);
        // A stream the layer refused is refused again without another attempt: the title asks for the same pipelines
        // every frame until they exist.
        std::uint64_t key = 0xcbf29ce484222325ull;
        if (a1) {
            const auto* d = reinterpret_cast<const std::uint64_t*>(a1);
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(d[1]);
            for (std::uint64_t i = 0; bytes && i < d[0]; ++i) key = (key ^ bytes[i]) * 0x100000001b3ull;
        }
        static std::mutex refused_mutex;
        static std::unordered_map<std::uint64_t, HRESULT> refused;
        {
            std::lock_guard lock(refused_mutex);
            if (const auto it = refused.find(key); it != refused.end()) {
                if (a3) *reinterpret_cast<void**>(a3) = nullptr;
                return hr_to_u64(it->second);
            }
        }
        const HRESULT hr = reinterpret_cast<CreateFn>(self->real_vtable[kPcCreatePipelineState])(
            self->real, reinterpret_cast<const void*>(a1), reinterpret_cast<const IID*>(a2), reinterpret_cast<void**>(a3));
        if (SUCCEEDED(hr) && a1 && a3 && *reinterpret_cast<void**>(a3)) {
            // Its input layout, for RECTLIST draws with it (draw_rects), as slots 57/55 keep theirs.
            std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
            std::vector<std::string> names;
            if (d3d12::stream_input_layout(*reinterpret_cast<const D3D12_PIPELINE_STATE_STREAM_DESC*>(a1), elements,
                                           names) && !elements.empty())
                save_pipeline(*reinterpret_cast<void**>(a3), D3D12_GRAPHICS_PIPELINE_STATE_DESC{}, elements, names,
                              "slot 86 stream");
        }
        if (FAILED(hr)) {
            std::lock_guard lock(refused_mutex);
            refused.emplace(key, hr);
            // DEBUG: the first refused streams' bytes (sp70: one with a topology type 19, which D3D12 does not have:
            // a console value or a subobject the parse does not know).
            static int dumped = 0;
            if (a1 && dumped++ < 2) {
                const auto* d = reinterpret_cast<const std::uint64_t*>(a1);
                const auto* words = reinterpret_cast<const std::uint32_t*>(d[1]);
                std::string text;
                for (std::uint64_t i = 0; words && i < d[0] / 4; ++i) {
                    char w[12];
                    std::snprintf(w, sizeof(w), "%s%08x", i % 8 ? " " : "\n    ", words[i]);
                    text += w;
                }
                BT_INFO("d3d12_xs", "refused pipeline stream (%llu bytes):%s\n", (unsigned long long)d[0], text.c_str());
            }
        }
        static std::atomic<int> logged{0}, failed{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 3 ||
            (FAILED(hr) && failed.fetch_add(1, std::memory_order_relaxed) < 10))
            BT_INFO("d3d12_xs", "device slot 86 CreatePipelineState (stream of %llu bytes) -> 0x%08lx\n",
                         a1 ? static_cast<unsigned long long>(*reinterpret_cast<const std::uint64_t*>(a1)) : 0ull,
                         static_cast<unsigned long>(hr));
        return hr_to_u64(d3d12_trace::result("Xbox CreatePipelineState (device slot 86)", hr));
    } else if constexpr (Slot == 70) {
        proxy_buffer_view_at_address(self, reinterpret_cast<const D3D12_RESOURCE_DESC*>(a1),
                                     reinterpret_cast<const std::uint8_t*>(a2), a3);
        return 0;
    } else if constexpr (Slot == 133) {
        return hr_to_u64(proxy_create_placed_resource_x(self, reinterpret_cast<void*>(a1),
                                                        reinterpret_cast<const D3D12_RESOURCE_DESC*>(a2),
                                                        static_cast<std::uint32_t>(a3), reinterpret_cast<const IID*>(a5),
                                                        reinterpret_cast<void**>(a6)));
    } else if constexpr (Slot == 76) {
        return hr_to_u64(proxy_create_resource(
            self, reinterpret_cast<const D3D12_HEAP_PROPERTIES*>(a1),
            static_cast<D3D12_HEAP_FLAGS>(static_cast<std::uint32_t>(a2)),
            reinterpret_cast<const D3D12_RESOURCE_DESC*>(a3),
            static_cast<D3D12_RESOURCE_STATES>(static_cast<std::uint32_t>(a4)),
            reinterpret_cast<const D3D12_CLEAR_VALUE*>(a5), reinterpret_cast<const IID*>(a6),
            reinterpret_cast<void**>(a7)));
    } else {
        note_slot(Slot);
        {
            // First call of a generically forwarded slot: its argument words and caller, so a console slot that
            // lands on the wrong PC method can be told apart from the right one.
            static std::atomic<bool> shown{false};
            if (!shown.exchange(true, std::memory_order_relaxed)) {
                char where[48];
                list_probe::format_caller(_ReturnAddress(), where, sizeof(where));
                BT_INFO("d3d12_xs", "device slot %u forwarded, from %s, rcx %p args 0x%llx 0x%llx "
                             "0x%llx | stack 0x%llx 0x%llx 0x%llx 0x%llx\n", Slot, where, static_cast<void*>(self),
                             static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2),
                             static_cast<unsigned long long>(a3), static_cast<unsigned long long>(a4),
                             static_cast<unsigned long long>(a5), static_cast<unsigned long long>(a6),
                             static_cast<unsigned long long>(a7));
            }
        }
        // Xbox device slots, before the PC vtable is indexed: the public HLE's 78/79/80 would otherwise reach
        // CreateReservedResource2/CreateSampler2 or fall past an 80-slot table, and 48/73 would reach unrelated PC
        // methods. The check is before the slot-count refusal because slot 80 is outside a PC ID3D12Device11 table.
        const XboxDeviceSlotRoutes& routes = xbox_device_slot_routes();
        if (Slot == routes.frame_interval) {
            log_xbox_route_once(Slot, "SetFrameIntervalX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_set_frame_interval_x(self, a1, a2, a3, a4));
        }
        if (Slot == routes.schedule_event) {
            log_xbox_route_once(Slot, "ScheduleFrameEventX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_schedule_frame_event_x(self, a1, a2, a4));
        }
        if (Slot == routes.wait_event) {
            log_xbox_route_once(Slot, "WaitFrameEventX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_wait_frame_event_x(self, a1, a2, a4, a5));
        }
        if (Slot == routes.queue_x) {
            log_xbox_route_once(Slot, "CreateCommandQueueX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_create_command_queue(self, reinterpret_cast<const D3D12_COMMAND_QUEUE_DESC*>(a1),
                                                        reinterpret_cast<const IID*>(a2),
                                                        reinterpret_cast<void**>(a3)));
        }
        if (Slot == routes.list_x) {
            log_xbox_route_once(Slot, "CreateCommandListX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_create_command_list_x(self, a1, a2, a3, reinterpret_cast<const IID*>(a4),
                                                         reinterpret_cast<void**>(a5)));
        }
        // The PC method of the same name: the console's own methods (44-82) have none, and its Device1+ methods sit 39
        // slots later than on the PC. Forwarding by index called unrelated PC methods (slot 81, GetFrameStatisticsX,
        // went to OpenExistingHeapFromAddress1).
        const int pc = xbox_device_pc_slot(Slot);
        if (pc < 0) {
            note_device_unforwarded(Slot, "no PC method of this name", a1, a2);
            return hr_to_u64(E_NOTIMPL);
        }
        if (unsigned(pc) >= self->slot_count) return hr_to_u64(refuse_beyond_device(Slot, self->slot_count));

        // The PC vtable entry, called with the PC device as `this`. Integer/pointer arguments, the hidden
        // struct-return pointer and any stack arguments keep their positions; XMM registers are untouched.
        using ForwardFn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t);
        auto fn = reinterpret_cast<ForwardFn>(self->real_vtable[pc]);
        return fn(self->real, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14);
    }
}

void** get_vtable() {
    static void** vtable = [] {
        static void* storage[kMaxSlots];
        fill_slots<kMaxSlots>(storage, [](auto i) { return reinterpret_cast<void*>(&proxy_slot<decltype(i)::value>); });
        return storage;
    }();
    return vtable;
}

bool supports(ID3D12Device* real, REFIID iid) {
    void* found = nullptr;
    const HRESULT hr = real->QueryInterface(iid, &found);
    if (FAILED(hr) || !found) return false;
    static_cast<IUnknown*>(found)->Release();
    return true;
}

// Highest device interface the PC runtime exposes; its cumulative slot count (from d3d12.h) bounds forwarding.
// Windows SDK 10.0.26100 defines ID3D12Device through ID3D12Device14 only; there is no Device15/Device16 header.
unsigned detect_slot_count(ID3D12Device* real) {
#define XS_DETECT_DEVICE(iface, slots) if (supports(real, __uuidof(iface))) return slots;
    XS_DEVICE_VERSIONS(XS_DETECT_DEVICE)
#undef XS_DETECT_DEVICE
    return 44;
}
}  // namespace xsd
}  // namespace rt::d3d12_xs
