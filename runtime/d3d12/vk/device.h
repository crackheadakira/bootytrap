// The Vulkan-backed ID3D12Device class.
#pragma once

#include "os/vm.h"
#include "d3d12/vk/objects.h"

namespace rt::d3d12 {
namespace vkd {
class Device final
    : public Object<Device, ID3D12Device11Stubs, ID3D12Object, ID3D12Device, ID3D12Device1, ID3D12Device2,
                    ID3D12Device3, ID3D12Device4, ID3D12Device5, ID3D12Device6, ID3D12Device7, ID3D12Device8,
                    ID3D12Device9, ID3D12Device10, ID3D12Device11> {
public:
    // {c58e1d27-3a96-4b4f-9e72-6d0a8b5f3c61}
    static constexpr GUID kTag{0xc58e1d27, 0x3a96, 0x4b4f, {0x9e, 0x72, 0x6d, 0x0a, 0x8b, 0x5f, 0x3c, 0x61}};

    explicit Device(const VulkanDeviceInfo& info);

    // Set 0 of every translated shader that declares bindings: images, samplers and the descriptor hash table
    // (docs section 3.4). Each ExecuteCommandLists brings it up to date before its commands are written.
    bool create_bindless(PFN_vkGetDeviceProcAddr get_device);

    // BOOTYTRAP_ARENA_MB sets its size (default 4095, at most 4095, and no more than the device's maxBufferSize and
    // maxMemoryAllocationSize allow: memory/arena_size.h): it holds every default-heap buffer, shader-visible
    // descriptor heap and shader program. M0-M3 keep it host-visible (section 3.3, memory type policy).
    bool create_window();

    // The arena moves into the window: its memory bound at [0, its size) by the first flush, its buffer replaced by
    // the window's first, heap_base the window's base. Then title pages are bound as XMem and queue slot 31 map them.
    bool attach_window();

    bool create_arena();

    ~Device() override;

    bool ok() const { return state_.context && state_.context->loaded(); }
    const VulkanDeviceInfo& info() const { return state_.info; }
    // Acceleration-structure resources work: KHR builds, or the XDXR records (which need the GPU address arena).
    bool acceleration_structures() const {
        return state_.info.ray_tracing || (state_.info.xdxr_acceleration_structures && state_.info.buffer_device_address);
    }
    bool upload_in_vram() const { return state_.upload_in_vram; }
    bootytrap::VulkanContext& context() { return *state_.context; }
    const bootytrap::BindlessSet* bindless() const { return state_.bindless.get(); }
    const DeviceState& state() const { return state_; }
    IUnknown* holder() { return identity(); }
    bool bind_sampler(const bootytrap::gfx10::SamplerWords& words) { return state_.bind_sampler(words); }
    void own(const OwnedRuntime& owned) { owned_ = owned; }
    void set_outer(IUnknown* outer) { outer_ = outer; }

    UINT STDMETHODCALLTYPE GetNodeCount() override { return 1; }

    // The Vulkan physical device's LUID, which is the DXGI adapter's on Windows. Zero (logged) when the driver has
    // none to report (deviceLUIDValid false).
    RT_STRUCT_METHOD(LUID, GetAdapterLuid, (), ()) { return state_.luid; }

    // The CUSTOM equivalent of a standard heap type, from the D3D12 documentation's table for a NUMA adapter
    // (D3D12_FEATURE_ARCHITECTURE answers UMA = FALSE): DEFAULT is GPU-only memory in L1, UPLOAD write-combined
    // and READBACK write-back system memory in L0, GPU_UPLOAD write-combined L1. CUSTOM and unknown types have
    // no equivalent and get an all-zero answer (D3D12 reports them through the debug layer), with node 0 in both node
    // masks as the host runtime gives it (d3d12_fence_timing_test compares CUSTOM, an unknown type and node mask 2).
    RT_STRUCT_METHOD(D3D12_HEAP_PROPERTIES, GetCustomHeapProperties, (UINT node_mask, D3D12_HEAP_TYPE type),
                     (node_mask, type));

    HRESULT STDMETHODCALLTYPE SetEventOnMultipleFenceCompletion(ID3D12Fence* const* fences, const UINT64* values,
                                                                UINT count, D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags,
                                                                HANDLE event) override {
        return set_event_on_multiple_fence_completion(*state_.context, fences, values, count, flags, event);
    }
    HRESULT STDMETHODCALLTYPE GetDeviceRemovedReason() override {
        if (removed_.load(std::memory_order_acquire)) return DXGI_ERROR_DEVICE_REMOVED;
        if (!state_.context || !state_.context->is_device_lost()) return S_OK;
        // The title answers a removed device with a debug break (FUN_144e9b660 -> game+0x2474606): the device-loss
        // report (running or not yet started) finishes first, or its hang dump is cut off (test8)
        bootytrap::gpu_markers::report();
        return DXGI_ERROR_DEVICE_REMOVED;
    }

    // Residency and power (D3D-33, docs/d3d12_vulkan.md section 4.1). Vulkan has no residency API: memory from
    // vkAllocateMemory stays usable by the device until vkFreeMemory, and paging under pressure is the kernel
    // driver's job (WDDM on Windows), invisible to the application. So every pageable object of this device is
    // always resident, MakeResident has nothing to do and Evict, which D3D12 documents as a hint the runtime may
    // defer, can be dropped. Only the arguments are checked; the objects themselves are not touched.
    HRESULT STDMETHODCALLTYPE MakeResident(UINT count, ID3D12Pageable* const* objects) override {
        return count && !objects ? E_INVALIDARG : S_OK;
    }

    HRESULT STDMETHODCALLTYPE Evict(UINT count, ID3D12Pageable* const* objects) override {
        return count && !objects ? E_INVALIDARG : S_OK;
    }

    // Device1: priorities only order what the OS evicts first under memory pressure. VK_EXT_pageable_device_local_memory
    // could pass them on, but it is optional and changes no result, so they are accepted and dropped. Any UINT is a
    // valid priority (the D3D12_RESIDENCY_PRIORITY values are named points, the low 24 bits a refinement). As on the
    // host runtime (d3d12_residency_test, RTX 3060 / 610.88), only objects that own their memory take one: committed
    // resources and heaps. A placed resource (a reserved one too, by the same rule; not measured), a descriptor heap, a query heap or a fence is E_INVALIDARG.
    // The host also removes its device then (DXGI_ERROR_INVALID_CALL); the layer doesn't, since a console title that
    // sets priorities on its placed resources would lose its device over a hint.
    HRESULT STDMETHODCALLTYPE SetResidencyPriority(UINT count, ID3D12Pageable* const* objects,
                                                   const D3D12_RESIDENCY_PRIORITY* priorities) override;

    // Device3: the asynchronous MakeResident. The objects are already resident, so the work is complete at once
    // and the fence is signalled from the CPU now. The caller's queue Wait on it must not hang, which is why the
    // signal is kept although the residency part is a no-op. DENY_OVERBUDGET cannot fail: nothing is paged in. A
    // null fence is accepted, as the host runtime does: there is nothing to signal.
    HRESULT STDMETHODCALLTYPE EnqueueMakeResident(D3D12_RESIDENCY_FLAGS flags, UINT count,
                                                  ID3D12Pageable* const* objects, ID3D12Fence* fence,
                                                  UINT64 value) override {
        if ((count && !objects) || (flags & ~D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET)) return E_INVALIDARG;
        return fence ? fence->Signal(value) : S_OK;
    }

    // Stable power state pins GPU clocks for profiling, a developer-mode feature on Windows. Vulkan has no clock
    // control (vendor tools do it outside the API), and the game's frame does not depend on the clocks, so the
    // request is accepted. Success is what D3D12 returns on a machine where the call is allowed.
    HRESULT STDMETHODCALLTYPE SetStablePowerState(BOOL) override { return S_OK; }

    // Device6: lets the driver run background shader recompilation and profiling-guided optimisation. Vulkan
    // drivers do that, if at all, without an API to steer it, so there is nothing to start or stop. The completion
    // event is set at once, since no measurement is running, and no further measurements are wanted.
    HRESULT STDMETHODCALLTYPE SetBackgroundProcessingMode(D3D12_BACKGROUND_PROCESSING_MODE mode,
                                                          D3D12_MEASUREMENTS_ACTION action, HANDLE event,
                                                          BOOL* further_measurements) override;

    // STUB
    HRESULT STDMETHODCALLTYPE EnumerateMetaCommands(UINT* count, D3D12_META_COMMAND_DESC*) override {
        if (!count) return E_INVALIDARG;
        *count = 0;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE EnumerateMetaCommandParameters(REFGUID, D3D12_META_COMMAND_PARAMETER_STAGE, UINT*,
                                                             UINT*, D3D12_META_COMMAND_PARAMETER_DESC*) override {
        return E_INVALIDARG;
    }

    HRESULT STDMETHODCALLTYPE CreateMetaCommand(REFGUID, UINT, const void*, SIZE_T, REFIID, void** out) override {
        if (out) *out = nullptr;
        return E_INVALIDARG;
    }

    // STUB
    D3D12_DRIVER_MATCHING_IDENTIFIER_STATUS STDMETHODCALLTYPE CheckDriverMatchingIdentifier(
        D3D12_SERIALIZED_DATA_TYPE type, const D3D12_SERIALIZED_DATA_DRIVER_MATCHING_IDENTIFIER*) override {
        return type == D3D12_SERIALIZED_DATA_RAYTRACING_ACCELERATION_STRUCTURE
                   ? D3D12_DRIVER_MATCHING_IDENTIFIER_UNRECOGNIZED
                   : D3D12_DRIVER_MATCHING_IDENTIFIER_UNSUPPORTED_TYPE;
    }

    // STUB
    void STDMETHODCALLTYPE RemoveDevice() override { removed_.store(true, std::memory_order_release); }

    HRESULT STDMETHODCALLTYPE CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID riid,
                                                 void** out) override;

    HRESULT STDMETHODCALLTYPE CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device::CreateCommandAllocator";
        return d3d12_trace::result(method, create_command_allocator(type, riid, out, identity()));
    }

    HRESULT STDMETHODCALLTYPE CreateCommandList(UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
                                                ID3D12CommandAllocator* allocator, ID3D12PipelineState* state,
                                                REFIID riid, void** out) override;

    // Device4: a list created closed, without an allocator.
    HRESULT STDMETHODCALLTYPE CreateCommandList1(UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
                                                 D3D12_COMMAND_LIST_FLAGS, REFIID riid, void** out) override;

    HRESULT STDMETHODCALLTYPE CreateFence(UINT64 initial, D3D12_FENCE_FLAGS flags, REFIID riid, void** out) override;

    HRESULT STDMETHODCALLTYPE CreateCommandSignature(const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                                     ID3D12RootSignature* root_signature, REFIID riid,
                                                     void** out) override;

    void STDMETHODCALLTYPE GetRaytracingAccelerationStructurePrebuildInfo(
        const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS* desc,
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO* out) override;

    HRESULT STDMETHODCALLTYPE CreateDescriptorHeap(const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid,
                                                   void** out) override;

    HRESULT STDMETHODCALLTYPE CreateQueryHeap(const D3D12_QUERY_HEAP_DESC* desc, REFIID riid, void** out) override;

    HRESULT STDMETHODCALLTYPE CreateRootSignature(UINT node_mask, const void* blob, SIZE_T size, REFIID riid,
                                                  void** out) override;

    // PC slot 11; the Xbox ABI reaches it through device slots 62 and 67 (the proxy forwards).
    HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid,
                                                         void** out) override;

    HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc, REFIID riid,
                                                          void** out) override;

    // Device1: in-memory pipeline library (docs/d3d12_vulkan.md sections 3.6 and 4).
    HRESULT STDMETHODCALLTYPE CreatePipelineLibrary(const void* blob, SIZE_T size, REFIID riid, void** out) override;

    // Device9: process-wide shader cache sessions (in-memory and disk-backed) and control (D3D-34).
    HRESULT STDMETHODCALLTYPE CreateShaderCacheSession(const D3D12_SHADER_CACHE_SESSION_DESC* desc, REFIID riid,
                                                       void** out) override;

    HRESULT STDMETHODCALLTYPE ShaderCacheControl(D3D12_SHADER_CACHE_KIND_FLAGS kinds,
                                                 D3D12_SHADER_CACHE_CONTROL_FLAGS control) override;

    // ID3D12Device2: a PSO from a pipeline state stream. A CS makes a compute PSO, an MS a mesh PSO, a VS the same
    // graphics PSO CreateGraphicsPipelineState makes (parse_pipeline_stream).
    HRESULT STDMETHODCALLTYPE CreatePipelineState(const D3D12_PIPELINE_STATE_STREAM_DESC* desc, REFIID riid,
                                                  void** out) override;

    UINT STDMETHODCALLTYPE GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE type) override {
        return descriptor_stride(type);
    }

    void STDMETHODCALLTYPE CreateRenderTargetView(ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                                                  D3D12_CPU_DESCRIPTOR_HANDLE destination) override;

    void STDMETHODCALLTYPE CreateDepthStencilView(ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                                                  D3D12_CPU_DESCRIPTOR_HANDLE destination) override;

    // A descriptor is its slot's bytes (a TargetView in RTV and DSV heaps, otherwise what the shader loads), so a
    // copy is a byte copy. D3D12 walks the destination and source ranges together, one descriptor at a time; a
    // null size array means every range holds one descriptor. Whichever side runs out first ends the copy.
    void STDMETHODCALLTYPE CopyDescriptors(UINT destination_ranges, const D3D12_CPU_DESCRIPTOR_HANDLE* destinations,
                                           const UINT* destination_sizes, UINT source_ranges,
                                           const D3D12_CPU_DESCRIPTOR_HANDLE* sources, const UINT* source_sizes,
                                           D3D12_DESCRIPTOR_HEAP_TYPE) override;

    void STDMETHODCALLTYPE CopyDescriptorsSimple(UINT count, D3D12_CPU_DESCRIPTOR_HANDLE destination,
                                                 D3D12_CPU_DESCRIPTOR_HANDLE source,
                                                 D3D12_DESCRIPTOR_HEAP_TYPE type) override {
        if (!destination.ptr || !source.ptr) return;
        const std::size_t bytes = std::size_t(count) * descriptor_stride(type);
        std::memmove(reinterpret_cast<void*>(destination.ptr), reinterpret_cast<const void*>(source.ptr), bytes);
        if (state_.info.raw_descriptors && type != D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
            state_.raw_copy(destination.ptr, source.ptr, count);
        mirror_placed(destination.ptr, bytes);
    }

    // A constant-buffer view is a 16-byte GFX10 raw buffer V# in the first half of the slot (zeros in the rest).
    // A null description, zero address, or zero size leaves the whole slot zeroed (null V#: reads return 0).
    void STDMETHODCALLTYPE CreateConstantBufferView(const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc,
                                                    D3D12_CPU_DESCRIPTOR_HANDLE destination) override;

    // A shader-resource view of a texture is a T# in the slot (docs section 3.4): the shader loads those eight
    // dwords through its descriptor table and finds the image by them. A buffer SRV writes a 16-byte GFX10 V# in the
    // first half of the slot (raw, structured, or typed). A slot left as zeros is a null descriptor.
    void STDMETHODCALLTYPE CreateShaderResourceView(ID3D12Resource* resource,
                                                    const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                                                    D3D12_CPU_DESCRIPTOR_HANDLE destination) override;

    // An unordered-access view of a buffer is a V# in the slot (docs section 3.4): the shader loads those four dwords
    // through its descriptor table and reaches the bytes by the console VA in them. A structured view (format
    // UNKNOWN and a stride) is `stride` and a record count, a raw one (R32_TYPELESS with the RAW flag) is a byte count,
    // a typed one (any other format) is the format's GFX10_FORMAT code with the element size as the stride and an
    // element count: the V# a buffer_load_format / buffer_store_format / buffer_atomic reads (OOB_SELECT 1, so the
    // index is checked against NUM_RECORDS, docs/buffer_bounds.md). A slot left as zeros is a null descriptor.
    // A UAV counter (docs section 3.4, "UAV counters") is a second, raw V# of 4 bytes in the slot's upper 16 bytes: the
    // counter resource's address plus CounterOffsetInBytes. Append and consume are atomics a shader does on it.
    void write_buffer_uav(ID3D12Resource* resource, ID3D12Resource* counter, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                          D3D12_CPU_DESCRIPTOR_HANDLE destination);

    // A UAV of one plane of a depth texture, as a view of that plane's colour twin (Resource::twin): the console
    // decompresses depth for compute, no GPU here stores to a depth format. The title's barriers copy between the
    // two (sync_depth_twins in the xs layer).
    void depth_plane_uav(const Resource& r, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                         D3D12_CPU_DESCRIPTOR_HANDLE destination);

    // An unordered-access view of a texture is a T# too, of one mip; set 0 also holds it as a storage image.
    void STDMETHODCALLTYPE CreateUnorderedAccessView(ID3D12Resource* resource, ID3D12Resource* counter,
                                                     const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                                                     D3D12_CPU_DESCRIPTOR_HANDLE destination) override;

    // A sampler is an S# in the first 16 bytes of the slot; the shader finds the sampler by those four dwords.
    void STDMETHODCALLTYPE CreateSampler(const D3D12_SAMPLER_DESC* desc,
                                         D3D12_CPU_DESCRIPTOR_HANDLE destination) override;

    // CreateSampler with a UINT border colour and non-normalized coordinates (D3D-28). A description the PC runtime
    // refuses leaves the slot as it was, as the runtime itself does (without the debug layer) on an RTX 4090 and
    // on WARP: docs/d3d12_vulkan.md section 3.2.
    void STDMETHODCALLTYPE CreateSampler2(const D3D12_SAMPLER_DESC2* desc,
                                          D3D12_CPU_DESCRIPTOR_HANDLE destination) override;

    // The S# of a D3D12_SAMPLER_DESC2 that sampler2_refusal accepts.
    bootytrap::gfx10::SamplerWords sampler2_words(const D3D12_SAMPLER_DESC2& desc);

    // A root signature's static samplers take no root argument: a shader that uses one holds its S# by value
    // (docs/d3d12_vulkan.md section 3.5). So each gets a sampler in set 0 and a key in the hash table here, as
    // CreateSampler gives a heap slot's S#; without them the shader's lookup misses and it samples through the
    // fallback sampler. A static sampler is a D3D12_SAMPLER_DESC2 whose border colour is one of five named ones
    // (D3D12_STATIC_BORDER_COLOR; the two UINT ones can be in a blob of any version, the flags only in 1.2).
    void register_static_samplers(const rt::rootsig::RootSignature& signature);

    // Why the PC runtime refuses a D3D12_SAMPLER_DESC2, or null. The non-normalized rules are its debug layer's
    // messages, which match Vulkan's for unnormalizedCoordinates; AddressW is free in both.
    static const char* sampler2_refusal(const D3D12_SAMPLER_DESC2& desc);

    HRESULT STDMETHODCALLTYPE CreateCommittedResource(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                      const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                      const D3D12_CLEAR_VALUE* clear, REFIID riid,
                                                      void** out) override {
        return create_committed_validated("ID3D12Device::CreateCommittedResource", heap, heap_flags, desc, state, clear,
                                          0, nullptr, riid, out);
    }

    // Reserved buffers use sparse binding where available. Textures and fallback buffers are fully backed.
    // The description rules are D3D12's: buffers are ROW_MAJOR, textures 64KB_UNDEFINED_SWIZZLE with a tile shape
    // (64KB_STANDARD_SWIZZLE needs StandardSwizzle64KBSupported, which CheckFeatureSupport reports as FALSE). The
    // Xbox tiled layout word 0x101 (slot 76, section 4.2) is accepted as 64KB_UNDEFINED_SWIZZLE; that the console
    // uses it for reserved resources too is an assumption.
    HRESULT STDMETHODCALLTYPE CreateReservedResource(const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                     const D3D12_CLEAR_VALUE* clear, REFIID riid,
                                                     void** out) override {
        return create_reserved("ID3D12Device::CreateReservedResource", desc, state, clear, 0, nullptr, riid, out);
    }

    // Device4. Protected sessions are not supported.
    HRESULT STDMETHODCALLTYPE CreateReservedResource1(const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                      const D3D12_CLEAR_VALUE* clear,
                                                      ID3D12ProtectedResourceSession* session, REFIID riid,
                                                      void** out) override;

    // Device10: an initial layout instead of a state (resources start in their first use's layout here anyway), and a
    // castable-format list forwarded to the backing texture.
    HRESULT STDMETHODCALLTYPE CreateReservedResource2(const D3D12_RESOURCE_DESC* desc, D3D12_BARRIER_LAYOUT layout,
                                                      const D3D12_CLEAR_VALUE* clear,
                                                      ID3D12ProtectedResourceSession* session,
                                                      UINT32 castable_formats, const DXGI_FORMAT* castable, REFIID riid,
                                                      void** out) override;

    // Tiling of a reserved resource or a tiled (64KB_UNDEFINED_SWIZZLE) texture (vulkan/resource_tiling.h). Anything
    // else, as on the PC runtime, has no tiles: every output is zero and no subresource tiling is written.
    void STDMETHODCALLTYPE GetResourceTiling(ID3D12Resource* resource, UINT* total, D3D12_PACKED_MIP_INFO* packed,
                                             D3D12_TILE_SHAPE* shape, UINT* count, UINT first,
                                             D3D12_SUBRESOURCE_TILING* tilings) override;

    // The 1/2/3 variants (D3D-28) are the same calls with newer arguments, answered as the PC runtime answers them
    // (probed on an RTX 4090; docs/d3d12_vulkan.md section 3.2 has the table). The initial state or layout is not
    // used: new textures are tracked as UNDEFINED and moved on first use, and buffers have no layout.
    HRESULT STDMETHODCALLTYPE CreateCommittedResource1(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                       const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                       const D3D12_CLEAR_VALUE* clear,
                                                       ID3D12ProtectedResourceSession* session, REFIID riid,
                                                       void** out) override {
        if (out) *out = nullptr;
        if (session) return refuse_protected_session("CreateCommittedResource1");
        return CreateCommittedResource(heap, heap_flags, desc, state, clear, riid, out);
    }

    HRESULT STDMETHODCALLTYPE CreateCommittedResource2(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                       const D3D12_RESOURCE_DESC1* desc, D3D12_RESOURCE_STATES state,
                                                       const D3D12_CLEAR_VALUE* clear,
                                                       ID3D12ProtectedResourceSession* session, REFIID riid,
                                                       void** out) override;

    HRESULT STDMETHODCALLTYPE CreateCommittedResource3(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                       const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT layout,
                                                       const D3D12_CLEAR_VALUE* clear,
                                                       ID3D12ProtectedResourceSession* session, UINT32 castable_count,
                                                       const DXGI_FORMAT* castable, REFIID riid, void** out) override;

    // Device9. The creator ID only groups queues for tools; one creator is as good as another here.
    HRESULT STDMETHODCALLTYPE CreateCommandQueue1(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID, REFIID riid,
                                                  void** out) override {
        return CreateCommandQueue(desc, riid, out);
    }

    // Device8. A texture with a mip region gets the failure answer (every output all ones), as on the PC runtime;
    // a buffer's mip region is ignored.
    void STDMETHODCALLTYPE GetCopyableFootprints1(const D3D12_RESOURCE_DESC1* desc, UINT first, UINT count,
                                                  UINT64 base, D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows,
                                                  UINT64* row_sizes, UINT64* total) override {
        const D3D12_RESOURCE_DESC base_desc = desc ? resource_desc(*desc) : D3D12_RESOURCE_DESC{};
        const bool usable = desc && !texture_mip_region(*desc);
        GetCopyableFootprints(usable ? &base_desc : nullptr, first, count, base, layouts, rows, row_sizes, total);
    }

    // Heaps and placed resources (section 3.3). A heap reserves its size in the arena, so a buffer placed at a
    // 64 KiB-aligned offset is simply that offset into the arena, and its console VA is the heap's place plus it.
    // Existing-memory heaps and lifetime trackers. The host refuses a null address, a file mapping that is not a
    // handle and a null lifetime owner with E_INVALIDARG on WARP, NVIDIA and Intel (d3d12_existing_heap_test). Docs:
    // https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device3-openexistingheapfromaddress
    //
    // OpenExistingHeapFromAddress answers as the host runtime does on an RTX 4090 and WARP (d3d12_existing_heap_test
    // open_cases): the address must be the base of a VirtualAlloc allocation that is committed read-write over its
    // whole size; an address inside it, a partly committed or reserved-only allocation, a read-only one and an
    // uncached one are E_INVALIDARG. The heap is the allocation's size, 64 KiB aligned, CUSTOM / L0 with WRITE_BACK
    // (WRITE_COMBINE for a PAGE_WRITECOMBINE range), flags SHARED |
    // SHARED_CROSS_ADAPTER | ALLOW_SHADER_ATOMICS. Its backing is that memory itself, imported with
    // VK_EXT_external_memory_host, so the GPU sees the caller's writes. Without the extension, or when the range is
    // not aligned to minImportedHostPointerAlignment or no memory type takes it, the call stays E_NOTIMPL, and
    // CheckFeatureSupport(EXISTING_HEAPS) reports the extension's absence. The console title opens the 64 KiB
    // graphics region it has just committed with XMemVirtualAlloc this way, right after its first queue and fence.
    HRESULT STDMETHODCALLTYPE OpenExistingHeapFromAddress(const void* address, REFIID riid, void** out) override;

    // The size of the VirtualAlloc allocation `address` starts, and its protection, when the whole of it is committed
    // PAGE_READWRITE, or PAGE_READWRITE | PAGE_WRITECOMBINE: what the host runtime accepts (a write-combined range
    // opens as a WRITE_COMBINE heap). False for an address inside an allocation, a reserved or free page, another
    // protection (read-only, PAGE_NOCACHE), or two protections in one allocation.
    static bool existing_allocation_size(const void* address, std::size_t& size, rt::os::vm::Protect& protect);

    // create_buffer_at_host_address (Xbox device slot 133). The heap the resource reports is CUSTOM / WRITE_BACK / L0,
    // what OpenExistingHeapFromAddress gives the same pages, since the CPU keeps writing them.
    HRESULT create_at_host_address(void* address, const D3D12_RESOURCE_DESC& desc, REFIID riid, void** out);
    HRESULT create_in_place_texture(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint64_t va,
                                    REFIID riid, void** out, std::uint64_t linear_pitch = 0,
                                    std::uint64_t console_size = 0);

    HRESULT STDMETHODCALLTYPE OpenExistingHeapFromFileMapping(HANDLE file_mapping, REFIID, void** out) override;

    HRESULT STDMETHODCALLTYPE CreateLifetimeTracker(ID3D12LifetimeOwner* owner, REFIID, void** out) override;

    HRESULT STDMETHODCALLTYPE CreateHeap(const D3D12_HEAP_DESC* desc, REFIID riid, void** out) override;

    HRESULT STDMETHODCALLTYPE CreatePlacedResource(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                   const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                   const D3D12_CLEAR_VALUE* clear, REFIID riid, void** out) override {
        return create_placed("ID3D12Device::CreatePlacedResource", heap_interface, heap_offset, desc, state, clear, 0,
                             nullptr, riid, out);
    }

    // Device8: the DESC1 placed variant without a castable list. A texture with a mip region gets the failure
    // answer, as on the PC runtime; a buffer's mip region is ignored.
    HRESULT STDMETHODCALLTYPE CreatePlacedResource1(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                    const D3D12_RESOURCE_DESC1* desc, D3D12_RESOURCE_STATES state,
                                                    const D3D12_CLEAR_VALUE* clear, REFIID riid, void** out) override;

    // Device10: an initial layout instead of a state, and the castable-format list, which the placed texture's
    // Vulkan image takes exactly as the committed path's does. A count with a null array is no list (as on the
    // PC runtime); the layer reports RelaxedFormatCastingSupported, so a real list is passed through.
    HRESULT STDMETHODCALLTYPE CreatePlacedResource2(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                    const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT layout,
                                                    const D3D12_CLEAR_VALUE* clear, UINT32 castable_count,
                                                    const DXGI_FORMAT* castable, REFIID riid, void** out) override;

    // The placed path every CreatePlacedResource variant shares. A castable-format list reaches the placed
    // texture's Vulkan image as the committed path's does (create_committed): a buffer with a list is
    // E_INVALIDARG, and so is a format with no Vulkan mapping.
    // The arguments are answered as the host runtime answers them (d3d12_vulkan_device_test's
    // compare_placed_reserved, RTX 3060 / 610.88): the description, initial state and clear value rules
    // CreateCommittedResource has, then the placement: a buffer at a 64 KiB-aligned offset, a texture at a
    // multiple of its GetResourceAllocationInfo alignment (4 KiB for a small texture), in a heap aligned at least
    // as much, and the whole resource inside the heap. Only then is a null output E_UNEXPECTED, with nothing made.
    HRESULT create_placed(const char* method, ID3D12Heap* heap_interface, UINT64 heap_offset,
                          const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear,
                          UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out);

    // Footprints for copies through a buffer: rows padded to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (512 for planar
    // depth-stencil), subresources placed at D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, block-compressed sizes rounded up to whole blocks, depth-stencil
    // formats as two planes. d3d12_vulkan_device_test compares every output with the PC runtime's.
    void STDMETHODCALLTYPE GetCopyableFootprints(const D3D12_RESOURCE_DESC* desc, UINT first, UINT count, UINT64 base,
                                                 D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows,
                                                 UINT64* row_sizes, UINT64* total) override;

    // How much heap memory resources need and how to align them, for applications that suballocate heaps (section
    // 4.1). Buffers follow D3D12's fixed rule. A texture's size is what the Vulkan image it becomes needs, rounded up
    // to D3D12's alignment for it; the alignment itself is D3D12's, since placed textures bind their own memory
    // (section 4.2). Several resources are laid out one after another, each at its own alignment. An invalid
    // description gives SizeInBytes = UINT64_MAX, as on D3D12. d3d12_vulkan_device_test compares with the PC runtime.
    // A visible mask above 1 names a node the single-node adapter lacks: the same invalid answer, also for no
    // resources at all, and the per-resource array is left untouched (host runtime and WARP, measured).
    RT_STRUCT_METHOD(D3D12_RESOURCE_ALLOCATION_INFO, GetResourceAllocationInfo,
                     (UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC* descs), (visible_mask, count, descs)) {
        if (visible_mask > 1) return kInvalidAllocation;
        return place(count, descs, [&](UINT i) { return descs[i]; }, nullptr);
    }
    RT_STRUCT_METHOD(D3D12_RESOURCE_ALLOCATION_INFO, GetResourceAllocationInfo1,
                     (UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC* descs,
                      D3D12_RESOURCE_ALLOCATION_INFO1* each),
                     (visible_mask, count, descs, each)) {
        if (visible_mask > 1) return kInvalidAllocation;
        return place(count, descs, [&](UINT i) { return descs[i]; }, each);
    }
    RT_STRUCT_METHOD(D3D12_RESOURCE_ALLOCATION_INFO, GetResourceAllocationInfo2,
                     (UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC1* descs,
                      D3D12_RESOURCE_ALLOCATION_INFO1* each),
                     (visible_mask, count, descs, each));

    template <typename FeatureData>
    static HRESULT write_supported_feature(const char* method, void* data, UINT size, BOOL supported) {
        if (size != sizeof(FeatureData)) return d3d12_trace::result(method, E_INVALIDARG);
        static_cast<FeatureData*>(data)->Supported = supported;
        return d3d12_trace::result(method, S_OK);
    }

    HRESULT STDMETHODCALLTYPE CheckFeatureSupport(D3D12_FEATURE feature, void* data, UINT size) override;

private:
    IUnknown* identity() { return outer_ ? outer_ : static_cast<ID3D12Device*>(this); }

    static constexpr D3D12_RESOURCE_ALLOCATION_INFO kInvalidAllocation{UINT64_MAX,
                                                                       D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT};
    // Saturates at the last multiple of `to` instead of wrapping, as the PC runtime's totals do.
    static UINT64 align_up(UINT64 value, UINT64 to) {
        return value > UINT64_MAX - (to - 1) ? UINT64_MAX / to * to : (value + to - 1) / to * to;
    }

    // Lays `count` resources out one after another; `each` (optional) gets every resource's offset, size and
    // alignment. As on the PC runtime, the total is rounded up to the largest alignment (1 for no resources) and
    // saturates near 2^64 rather than wrapping.
    template<class Desc, class Get>
    D3D12_RESOURCE_ALLOCATION_INFO place(UINT count, const Desc* descs, Get get,
                                         D3D12_RESOURCE_ALLOCATION_INFO1* each) {
        D3D12_RESOURCE_ALLOCATION_INFO total{0, 1};
        bool failed = count && !descs;
        for (UINT i = 0; i < count; ++i) {
            const D3D12_RESOURCE_ALLOCATION_INFO one = failed ? kInvalidAllocation : allocation(get(i));
            failed = failed || one.SizeInBytes == UINT64_MAX;
            if (failed) {
                if (each) each[i] = {UINT64_MAX, one.Alignment, UINT64_MAX};
                continue;
            }
            const UINT64 offset = align_up(total.SizeInBytes, one.Alignment);
            if (each) each[i] = {offset, one.Alignment, one.SizeInBytes};
            total = {one.SizeInBytes > UINT64_MAX - offset ? UINT64_MAX : offset + one.SizeInBytes,
                     std::max(total.Alignment, one.Alignment)};
        }
        return failed ? kInvalidAllocation
                      : D3D12_RESOURCE_ALLOCATION_INFO{align_up(total.SizeInBytes, total.Alignment), total.Alignment};
    }

    // One resource's size and alignment, or kInvalidAllocation for a description D3D12 (or this device) rejects.
    D3D12_RESOURCE_ALLOCATION_INFO allocation(const D3D12_RESOURCE_DESC& desc) const;

    // Whether 16 tiles of 4 KiB (bootytrap::small_tile_shape; 4096 bytes of a row for 1D) cover the top mip of one
    // array slice, the PC runtime's test for D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT.
    static bool small_tiles_fit(const D3D12_RESOURCE_DESC& desc, const Format& format, VkDeviceSize vulkan_size);

    // Strict lower bound on the heap bytes a non-tiled single-sample texture needs: sums uncompressed texel/block
    // payload across subresources and rounds to `alignment`, capped at `fallback` (Vulkan allocation size). Avoids
    // rejecting host-valid placed textures when Vulkan driver padding exceeds D3D12's GetResourceAllocationInfo.
    static UINT64 min_placed_texture_bytes(const D3D12_RESOURCE_DESC& desc, const Format& format, UINT64 alignment,
                                           UINT64 fallback);

    // Writes the view's T# into the slot and makes sure set 0 and the hash table know it. A view that cannot be
    // shown leaves the slot a null descriptor.
    // BOOTYTRAP_RAW_DESCRIPTORS: RADV's S# for the sampler `words` names, over the synthetic one just written
    void write_raw_sampler(const bootytrap::gfx10::SamplerWords& words, D3D12_CPU_DESCRIPTOR_HANDLE destination);
    void write_image_descriptor(const Resource& resource, const TextureView& view,
                                D3D12_CPU_DESCRIPTOR_HANDLE destination, bool storage);

    // Validation shared by CreateCommittedResource and CreateCommittedResource3; internal callers pass null `method`
    // to skip trace recording.
    HRESULT create_committed_validated(const char* method, const D3D12_HEAP_PROPERTIES* heap,
                                       D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC* desc,
                                       D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear,
                                       UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out);

    // Shared by CreateCommittedResource, CreateCommittedResource3 and CreateReservedResource*. A castable-format list
    // is only meaningful on textures; the layer reports RelaxedFormatCastingSupported, so each format is mapped and
    // handed to Vulkan as a VkImageFormatListCreateInfo. A nonzero count with a null list is no list, as on the PC
    // runtime.
    HRESULT create_committed(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                             const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES initial_state,
                             UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out);

    // GetAdapterLuid's answer, and how queues read the clocks: calibrated timestamps when the caller enabled the
    // extension and the GPU calibrates its DEVICE domain against QueryPerformanceCounter, else the queue family's
    // timestamp queries.
    void query_luid_and_clock(PFN_vkGetDeviceProcAddr get_device);

    // D3D12's layout rules for reserved resources. Use sparse backing for buffers and compatible color textures.
    // The arguments are answered as the host runtime answers them (d3d12_vulkan_device_test's
    // compare_placed_reserved, RTX 3060 / 610.88): the description, initial state and clear value rules of a
    // committed resource on a default heap, the reserved layouts below, and only then E_UNEXPECTED for a null
    // output, with nothing made.
    HRESULT create_reserved(const char* method, const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                            const D3D12_CLEAR_VALUE* clear, UINT32 castable_count, const DXGI_FORMAT* castable,
                            REFIID riid, void** out);

    // The tiling of a reserved resource's description; false for formats without a tile shape (three- and
    // twelve-byte texels, two-plane depth-stencil).
    static bool resource_tiling(const D3D12_RESOURCE_DESC& desc, bootytrap::ResourceTiling& out);

    // Host image copies are used only on images in GENERAL (D3D12's COMMON), so GENERAL must be a layout the
    // device copies from and to on the host. Vulkan requires it to be; check rather than assume.
    void load_host_image_copy(PFN_vkGetDeviceProcAddr get_device);

    // The layer reports no protected-session support, so a session is refused, as D3D12 refuses one on a device
    // without D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_SUPPORT.
    static HRESULT refuse_protected_session(const char* method) {
        log_once((std::string("protected resource session refused (not supported) by ") + method + ':').c_str(), 1);
        return E_INVALIDARG;
    }

    // D3D12_RESOURCE_DESC1 is D3D12_RESOURCE_DESC plus SamplerFeedbackMipRegion.
    static D3D12_RESOURCE_DESC resource_desc(const D3D12_RESOURCE_DESC1& desc) {
        return {desc.Dimension, desc.Alignment, desc.Width,      desc.Height, desc.DepthOrArraySize,
                desc.MipLevels, desc.Format,    desc.SampleDesc, desc.Layout, desc.Flags};
    }

    // A sampler-feedback mip region on a texture, which needs a DXGI_FORMAT_SAMPLER_FEEDBACK_* resource the layer
    // does not have. The PC runtime ignores the region on a buffer.
    static bool texture_mip_region(const D3D12_RESOURCE_DESC1& desc) {
        const D3D12_MIP_REGION& region = desc.SamplerFeedbackMipRegion;
        return desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && (region.Width || region.Height || region.Depth);
    }

    std::mutex queue_mutex_;
    // Live D3D12 queues per VkQueue of info.command_queues, compute_queues and copy_queues (pick_queue_slot).
    std::vector<std::uint32_t> queue_users_;
    std::vector<std::uint32_t> compute_users_;
    std::vector<std::uint32_t> copy_users_;
    DeviceState state_;
    // Reads the translated shader index (26k entries in the retail corpus) and pipeline_cache.bin off the title's
    // thread: done on the first pipeline instead, a cold read can outlast the retail watchdog (about 30 s).
    std::thread library_preload_;
    std::atomic<bool> removed_{false};
    OwnedRuntime owned_;
    IUnknown* outer_ = nullptr;  // the Xbox-ABI proxy, which owns a reference to this device
};
void init_slabs(const VulkanDeviceInfo& info);
}  // namespace vkd
}  // namespace rt::d3d12
