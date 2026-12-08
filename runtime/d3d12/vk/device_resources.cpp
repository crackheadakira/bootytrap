// Device resource creation: committed, placed and reserved resources, heaps, footprints, allocation info.
#include "os/vm.h"
#include "d3d12/vk/device.h"

namespace rt::d3d12 {
namespace vkd {
HRESULT STDMETHODCALLTYPE Device::CreateReservedResource1(const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                          const D3D12_CLEAR_VALUE* clear,
                                                          ID3D12ProtectedResourceSession* session, REFIID riid,
                                                          void** out) {
    constexpr auto method = "ID3D12Device4::CreateReservedResource1";
    if (out) *out = nullptr;
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    if (session) return d3d12_trace::result(method, refuse_protected_session("CreateReservedResource1"));
    return create_reserved(method, desc, state, clear, 0, nullptr, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateReservedResource2(const D3D12_RESOURCE_DESC* desc, D3D12_BARRIER_LAYOUT layout,
                                                          const D3D12_CLEAR_VALUE* clear,
                                                          ID3D12ProtectedResourceSession* session,
                                                          UINT32 castable_formats, const DXGI_FORMAT* castable, REFIID riid,
                                                          void** out) {
    constexpr auto method = "ID3D12Device10::CreateReservedResource2";
    if (out) *out = nullptr;
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    if (session) return d3d12_trace::result(method, refuse_protected_session("CreateReservedResource2"));
    if (const char* why = barrier_layout_refusal(*desc, layout)) {
        log_once((std::string(method) + " refused (" + why + "), layout").c_str(), int(layout));
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    return create_reserved(method, desc, D3D12_RESOURCE_STATE_COMMON, clear, castable_formats, castable, riid, out);
}

void STDMETHODCALLTYPE Device::GetResourceTiling(ID3D12Resource* resource, UINT* total, D3D12_PACKED_MIP_INFO* packed,
                                                 D3D12_TILE_SHAPE* shape, UINT* count, UINT first,
                                                 D3D12_SUBRESOURCE_TILING* tilings) {
    bootytrap::ResourceTiling tiling;
    Resource* r = Resource::from<Resource>(resource);
    const bool ok = r && (r->reserved() || is_tiled_layout(r->GetDesc().Layout)) &&
                    resource_tiling(r->GetDesc(), tiling);
    if (total) *total = ok ? tiling.total_tiles : 0;
    if (packed)
        *packed = ok ? D3D12_PACKED_MIP_INFO{UINT8(tiling.standard_mips), UINT8(tiling.packed_mips),
                                             tiling.packed_tiles, tiling.packed_start}
                     : D3D12_PACKED_MIP_INFO{};
    if (shape)
        *shape = ok ? D3D12_TILE_SHAPE{tiling.shape.width, tiling.shape.height, tiling.shape.depth}
                    : D3D12_TILE_SHAPE{};
    if (!count) return;
    const UINT available = ok && first < tiling.subresources.size() ? UINT(tiling.subresources.size() - first) : 0;
    const UINT n = tilings ? std::min(*count, available) : 0;
    for (UINT i = 0; i < n; ++i) {
        const bootytrap::SubresourceTiling& s = tiling.subresources[first + i];
        tilings[i] = {s.width, UINT16(s.height), UINT16(s.depth), s.start};
    }
    *count = n;
}

HRESULT STDMETHODCALLTYPE Device::CreateCommittedResource2(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                           const D3D12_RESOURCE_DESC1* desc, D3D12_RESOURCE_STATES state,
                                                           const D3D12_CLEAR_VALUE* clear,
                                                           ID3D12ProtectedResourceSession* session, REFIID riid,
                                                           void** out) {
    if (out) *out = nullptr;
    if (!desc) return E_INVALIDARG;
    if (session) return refuse_protected_session("CreateCommittedResource2");
    if (texture_mip_region(*desc)) return E_INVALIDARG;
    const D3D12_RESOURCE_DESC base = resource_desc(*desc);
    return CreateCommittedResource(heap, heap_flags, &base, state, clear, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateCommittedResource3(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                           const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT layout,
                                                           const D3D12_CLEAR_VALUE* clear,
                                                           ID3D12ProtectedResourceSession* session, UINT32 castable_count,
                                                           const DXGI_FORMAT* castable, REFIID riid, void** out) {
    constexpr auto method = "ID3D12Device10::CreateCommittedResource3";
    if (out) *out = nullptr;
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    if (session) return d3d12_trace::result(method, refuse_protected_session("CreateCommittedResource3"));
    if (texture_mip_region(*desc)) return d3d12_trace::result(method, E_INVALIDARG);
    // A count with a null array is no list (as on the PC runtime). The layer reports relaxed format casting, so
    // a real list is passed through; only buffers are refused.
    const D3D12_RESOURCE_DESC base = resource_desc(*desc);
    if (const char* why = barrier_layout_refusal(base, layout)) {
        log_once((std::string(method) + " refused (" + why + "), layout").c_str(), int(layout));
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    // D3D12_BARRIER_LAYOUT has no acceleration-structure value; an AS buffer's state comes through the
    // legacy CreateCommittedResource path. Buffers here start COMMON, as before.
    return create_committed_validated(method, heap, heap_flags, &base, D3D12_RESOURCE_STATE_COMMON, clear,
                                      castable_count, castable, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::OpenExistingHeapFromAddress(const void* address, REFIID riid, void** out) {
    constexpr auto method = "ID3D12Device3::OpenExistingHeapFromAddress";
    if (out) *out = nullptr;
    if (!address || !out) return d3d12_trace::result(method, E_INVALIDARG);
    std::size_t size = 0;
    rt::os::vm::Protect protect;
    if (!existing_allocation_size(address, size, protect)) return d3d12_trace::result(method, E_INVALIDARG);
    if (!state_.get_host_pointer_properties) {
        log_once("OpenExistingHeapFromAddress (no VK_EXT_external_memory_host; existing heaps are not supported)", 0);
        return d3d12_trace::result(method, E_NOTIMPL);
    }
    const VkDeviceSize alignment = state_.info.host_pointer_alignment;
    if ((reinterpret_cast<std::uintptr_t>(address) | size) & (alignment - 1)) {
        log_once("OpenExistingHeapFromAddress: range not aligned to minImportedHostPointerAlignment; alignment",
                 int(alignment));
        return d3d12_trace::result(method, E_NOTIMPL);
    }
    VkMemoryHostPointerPropertiesEXT host{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (state_.get_host_pointer_properties(state_.info.device,
                                           VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, address,
                                           &host) != VK_SUCCESS ||
        !host.memoryTypeBits) {
        log_once("OpenExistingHeapFromAddress: no memory type imports this host range", 0);
        return d3d12_trace::result(method, E_NOTIMPL);
    }
    VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import.pHostPointer = const_cast<void*>(address);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    std::uint32_t memory_type = 0;
    // Host-visible and coherent first, as the caller's pages are; then any type the driver offers.
    for (const VkMemoryPropertyFlags want :
         {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
          VkMemoryPropertyFlags(0)}) {
        for (std::uint32_t i = 0; i < state_.memory.memoryTypeCount && !memory; ++i) {
            if (!(host.memoryTypeBits & (1u << i)) ||
                (state_.memory.memoryTypes[i].propertyFlags & want) != want)
                continue;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
            allocate.allocationSize = size;
            allocate.memoryTypeIndex = i;
            const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::host_import);
            if (state_.context->vk.vkAllocateMemory(state_.info.device, &allocate, nullptr, &memory) ==
                VK_SUCCESS)
                memory_type = i;
            else
                memory = VK_NULL_HANDLE;
        }
        if (memory) break;
    }
    if (!memory) {
        log_once("OpenExistingHeapFromAddress: importing the host range failed; size in KiB", int(size / 1024));
        return d3d12_trace::result(method, E_OUTOFMEMORY);
    }
    bootytrap::write_tracker::exclude(address, std::size_t(size));  // the GPU now has these pages
    D3D12_HEAP_DESC desc{};
    desc.SizeInBytes = size;
    desc.Properties.Type = D3D12_HEAP_TYPE_CUSTOM;
    desc.Properties.CPUPageProperty =
        protect.write_combine ? D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE : D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    desc.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    desc.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    desc.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER |
                 D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS;
    auto* heap = new Heap(state_, desc, memory, memory_type, address);
    heap->attach_device(identity());
    return d3d12_trace::result(method, hand_out(heap, riid, out));
}

bool Device::existing_allocation_size(const void* address, std::size_t& size, rt::os::vm::Protect& protect) {
    namespace vm = rt::os::vm;
    const auto first = vm::query(address);
    const auto base = reinterpret_cast<std::uintptr_t>(address);
    if (!first || first->allocation_base != base) return false;
    protect = first->protect;
    if (protect.access != vm::Access::read_write || protect.guard || protect.no_cache) return false;
    size = 0;
    const char* at = static_cast<const char*>(address);
    for (auto region = vm::query(at); region && region->allocation_base == base; region = vm::query(at + size)) {
        if (region->state != vm::State::committed || region->protect != protect) return false;
        size += region->size;
    }
    return size != 0;
}

HRESULT Device::create_in_place_texture(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint64_t va,
                                        REFIID riid, void** out, std::uint64_t linear_pitch,
                                        std::uint64_t console_size) {
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D &&
        !(swizzle == 0 && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D))
        return E_NOTIMPL;
    if (desc.SampleDesc.Count > 1 || !desc.MipLevels || !desc.Width || !desc.Height) return E_NOTIMPL;
    D3D12_RESOURCE_DESC backing = desc;
    backing.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    backing.Alignment = 0;
    backing.Flags = D3D12_RESOURCE_FLAG_NONE;
    const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
    auto* resource = new Resource(state_, backing, heap, D3D12_HEAP_FLAG_NONE);
    resource->attach_device(identity());
    const HRESULT hr = resource->create_in_place_image(swizzle, va, linear_pitch, console_size);
    if (FAILED(hr)) {
        resource->Release();
        return hr;
    }
    resource->set_title_va(va);
    const HRESULT got = resource->QueryInterface(riid, out);
    resource->Release();
    return got;
}

HRESULT Device::create_at_host_address(void* address, const D3D12_RESOURCE_DESC& desc, REFIID riid, void** out) {
    constexpr auto method = "Xbox CreatePlacedResourceX (device slot 133)";
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        // A texture cannot take the title's pages as its memory: the title writes them in its own layout (through
        // xg_xs, linear here) and an image's memory is in the driver's. It is a texture of the same description,
        // filled from `address` by the caller.
        // One the GPU only reads is CPU-writable, so device slot 133's caller can fill it from the title's bytes
        // (refresh_title_textures in d3d12_xs_device.cpp); one the GPU writes stays in DEFAULT.
        constexpr auto gpu_written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
        if (!(desc.Flags & gpu_written)) {
            heap.Type = D3D12_HEAP_TYPE_CUSTOM;
            heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
            heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        }
        // A GPU-written texture on slab pages shares them (bind_shared_target); BOOTYTRAP_SHARED_TARGETS=0: own
        // memory, as before (h34: 1,175 targets shared, the layer's textures 5.2 -> 2.3 GB, picture correct)
        static const bool shared_targets = sw::get(sw::SHARED_TARGETS);
        const auto va = reinterpret_cast<std::uint64_t>(address);
        if (shared_targets && (desc.Flags & gpu_written) && rt::d3d12_xs::title_slab_backed(va, 0x10000))
            t_shared_target_va = va;
        t_placed_at_title = true;
        const HRESULT made = create_committed(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, 0,
                                              nullptr, riid, out);
        t_placed_at_title = false;
        // DEBUG (BOOTYTRAP_LOG_TITLE_TARGETS=1): each GPU-written texture placed at title memory, and whether it is
        // a shared target (on slab pages, no first-use zero fill), to tie a probe's T# address to its creation
        static const bool log_targets = sw::get(sw::LOG_TITLE_TARGETS);
        if (log_targets && (desc.Flags & gpu_written)) {
            const Resource* made_r =
                SUCCEEDED(made) && out && *out ? Resource::from<Resource>(static_cast<ID3D12Resource*>(*out)) : nullptr;
            BT_INFO("title targets", "0x%llx %llux%u x%u mips %u format %d flags 0x%x, image 0x%llx: %s%s\n",
                    (unsigned long long)va, (unsigned long long)desc.Width, desc.Height, desc.DepthOrArraySize,
                    desc.MipLevels, int(desc.Format), unsigned(desc.Flags),
                    (unsigned long long)(made_r ? made_r->image_address() : 0),
                    t_shared_target_va ? (shared_target_zero() ? "shared target (zeroed on first use: experiment)"
                                                                : "shared target (no zero fill)")
                                       : "own memory (zeroed on first use)",
                    SUCCEEDED(made) ? "" : ", creation failed");
        }
        t_shared_target_va = 0;
        if (SUCCEEDED(made) && out && *out)
            if (auto* r = Resource::from<Resource>(static_cast<ID3D12Resource*>(*out)))
                r->set_title_va(reinterpret_cast<std::uint64_t>(address));
        return d3d12_trace::result(method, made);
    }
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_CUSTOM;
    heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
    auto* resource = new Resource(state_, desc, heap, D3D12_HEAP_FLAG_NONE);
    resource->attach_device(identity());
    // Mirrored unless BOOTYTRAP_HOST_IMPORT=1: an imported user-pointer allocation costs a walk of all its pages at
    // every submission (amdgpu validates them), and with the patched libdrm XMem's pages import too: 18 fps menus
    // in run prof3, 30 mirrored (prof4).
    static const bool import_pages = sw::get(sw::HOST_IMPORT);
    const HRESULT hr = import_pages ? resource->create_host_buffer(address) : E_NOTIMPL;
    if (hr == E_INVALIDARG) {
        resource->Release();
        return d3d12_trace::result(method, hr);
    }
    if (FAILED(hr)) {
        resource->Release();
        resource = new Resource(state_, desc, heap, D3D12_HEAP_FLAG_NONE);
        resource->attach_device(identity());
        if (SUCCEEDED(resource->create_mirror_buffer(address))) {
            log_once("a title-placed buffer (device slot 133) could not import its pages; it is mirrored, the ranges "
                     "the GPU reads copied in as they are bound; HRESULT",
                     int(hr));
            return d3d12_trace::result(method, hand_out(resource, riid, out));
        }
    }
    if (FAILED(hr)) {
        // The driver would not import these pages: RADV refuses a view of a pagefile-backed section, the form
        // xmem's physical pages take (found in review on an RX 9070 XT under Wine), and a device without
        // VK_EXT_external_memory_host has no import at all. The boot goes on with an ordinary DEFAULT buffer
        // of the same description, as #6915's stand-in did: the title gets a resource, but its writes at
        // `address` do not reach it.
        resource->Release();
        log_once("a title-placed buffer (device slot 133) could not import its pages, so it is an ordinary buffer "
                 "the title's writes do not reach; HRESULT",
                 int(hr));
        const D3D12_HEAP_PROPERTIES fallback{D3D12_HEAP_TYPE_DEFAULT};
        return d3d12_trace::result(method, create_committed(&fallback, D3D12_HEAP_FLAG_NONE, &desc,
                                                            D3D12_RESOURCE_STATE_COMMON, 0, nullptr, riid, out));
    }
    return d3d12_trace::result(method, hand_out(resource, riid, out));
}

HRESULT STDMETHODCALLTYPE Device::OpenExistingHeapFromFileMapping(HANDLE file_mapping, REFIID, void** out) {
    constexpr auto method = "ID3D12Device3::OpenExistingHeapFromFileMapping";
    if (out) *out = nullptr;
    DWORD flags = 0;
    if (!file_mapping || !out || !GetHandleInformation(file_mapping, &flags))
        return d3d12_trace::result(method, E_INVALIDARG);
    log_once("OpenExistingHeapFromFileMapping (existing heaps are not supported)", 0);
    return d3d12_trace::result(method, E_NOTIMPL);
}

HRESULT STDMETHODCALLTYPE Device::CreateLifetimeTracker(ID3D12LifetimeOwner* owner, REFIID, void** out) {
    constexpr auto method = "ID3D12Device5::CreateLifetimeTracker";
    if (out) *out = nullptr;
    if (!owner || !out) return d3d12_trace::result(method, E_INVALIDARG);
    log_once("CreateLifetimeTracker (not supported)", 0);
    return d3d12_trace::result(method, E_NOTIMPL);
}

HRESULT STDMETHODCALLTYPE Device::CreateHeap(const D3D12_HEAP_DESC* desc, REFIID riid, void** out) {
    if (out) *out = nullptr;
    if (!desc) return E_INVALIDARG;
    if (const char* why = heap_desc_refusal(*desc)) {
        log_once((std::string("CreateHeap refused (") + why + "), heap type").c_str(), int(desc->Properties.Type));
        return E_INVALIDARG;
    }
    if (!state_.arena.mapped) {
        log_once("heaps need the GPU address arena (bufferDeviceAddress); heap size in KiB:",
                 int(desc->SizeInBytes / 1024));
        return E_NOTIMPL;
    }
    auto* heap = new Heap(state_, *desc);
    heap->attach_device(identity());
    if (!heap->reserved()) {
        log_once("GPU address arena full (raise BOOTYTRAP_ARENA_MB); heap size in KiB:", int(desc->SizeInBytes / 1024));
        heap->Release();
        return E_OUTOFMEMORY;
    }
    if (!out) {
        heap->Release();
        return S_FALSE;
    }
    return hand_out(heap, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreatePlacedResource1(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                        const D3D12_RESOURCE_DESC1* desc, D3D12_RESOURCE_STATES state,
                                                        const D3D12_CLEAR_VALUE* clear, REFIID riid, void** out) {
    constexpr auto method = "ID3D12Device8::CreatePlacedResource1";
    if (out) *out = nullptr;
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    if (texture_mip_region(*desc)) return d3d12_trace::result(method, E_INVALIDARG);
    const D3D12_RESOURCE_DESC base = resource_desc(*desc);
    return create_placed(method, heap_interface, heap_offset, &base, state, clear, 0, nullptr, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreatePlacedResource2(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                        const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT layout,
                                                        const D3D12_CLEAR_VALUE* clear, UINT32 castable_count,
                                                        const DXGI_FORMAT* castable, REFIID riid, void** out) {
    constexpr auto method = "ID3D12Device10::CreatePlacedResource2";
    if (out) *out = nullptr;
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    if (texture_mip_region(*desc)) return d3d12_trace::result(method, E_INVALIDARG);
    const D3D12_RESOURCE_DESC base = resource_desc(*desc);
    if (const char* why = barrier_layout_refusal(base, layout)) {
        log_once((std::string(method) + " refused (" + why + "), layout").c_str(), int(layout));
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    // An initial layout replaces the state, so the state rules are not this call's.
    return create_placed(method, heap_interface, heap_offset, &base, D3D12_RESOURCE_STATE_COMMON, clear,
                         castable_count, castable, riid, out);
}

HRESULT Device::create_placed(const char* method, ID3D12Heap* heap_interface, UINT64 heap_offset,
                              const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear,
                              UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out) {
    if (out) *out = nullptr;
    auto* heap = Heap::from<Heap>(heap_interface);
    if (!heap || !desc) return d3d12_trace::result(method, E_INVALIDARG);
    if (heap->host_address()) {
        // An existing heap is not an arena range, and the placed path addresses resources by arena offset.
        log_once("a placed resource in an existing heap (OpenExistingHeapFromAddress) is not supported yet; "
                 "dimension",
                 int(desc->Dimension));
        return d3d12_trace::result(method, E_NOTIMPL);
    }
    if (castable_count && castable && desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        log_once("castable formats on a placed buffer are invalid; count", int(castable_count));
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    // The description, state and clear value rules of a committed resource, but on a default heap: the heap's
    // DENY flags are checked against the resource below, and the host takes any initial state for a buffer in
    // an upload or readback heap (COPY_DEST in an upload heap, GENERIC_READ in a readback heap), where a
    // committed buffer must start in GENERIC_READ or COPY_DEST. UAV access is refused there all the same.
    const D3D12_HEAP_PROPERTIES default_heap{D3D12_HEAP_TYPE_DEFAULT};
    const char* why = committed_resource_refusal(default_heap, D3D12_HEAP_FLAG_NONE, *desc, state, clear,
                                                 acceleration_structures());
    const D3D12_HEAP_TYPE heap_type = heap->properties().Type;
    if (!why && (heap_type == D3D12_HEAP_TYPE_UPLOAD || heap_type == D3D12_HEAP_TYPE_READBACK) &&
        (desc->Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
        why = "UAV access in an upload or readback heap";
    if (why) {
        log_once((std::string(method) + " refused (" + why + "), dimension").c_str(), int(desc->Dimension));
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    const bool tiled = is_tiled_layout(desc->Layout);
    const bool msaa = desc->SampleDesc.Count > 1;
    if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        if (heap->flags() & D3D12_HEAP_FLAG_DENY_BUFFERS) return d3d12_trace::result(method, E_INVALIDARG);
        if (heap_offset % D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) {
            log_once("placed buffer offset not 64 KiB aligned:", int(heap_offset));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        if (desc->Width > heap->bytes() || heap_offset > heap->bytes() - desc->Width)
            return d3d12_trace::result(method, E_INVALIDARG);
    } else {
        if (heap->properties().Type == D3D12_HEAP_TYPE_UPLOAD ||
            heap->properties().Type == D3D12_HEAP_TYPE_READBACK)
            return d3d12_trace::result(method, E_INVALIDARG);
        const bool rt_ds = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                          D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
        if (rt_ds && (heap->flags() & D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES))
            return d3d12_trace::result(method, E_INVALIDARG);
        if (!rt_ds && (heap->flags() & D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES))
            return d3d12_trace::result(method, E_INVALIDARG);
        if (tiled && desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
            desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D)
            return d3d12_trace::result(method, E_INVALIDARG);
        if (msaa && desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D)
            return d3d12_trace::result(method, E_INVALIDARG);
        // Extents, mips, samples, layout and alignment, as GetResourceAllocationInfo answers them (the sample
        // quality is the description rules' above, as in CreateCommittedResource).
        D3D12_RESOURCE_DESC checked = *desc;
        checked.SampleDesc.Quality = 0;
        const D3D12_RESOURCE_ALLOCATION_INFO alloc = allocation(checked);
        if (alloc.SizeInBytes == UINT64_MAX || heap->alignment() < alloc.Alignment ||
            heap_offset % alloc.Alignment) {
            log_once("placed texture refused (size, alignment or room in the heap), dimension",
                     int(desc->Dimension));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        const UINT64 fit_bytes =
            (tiled || msaa)
                ? alloc.SizeInBytes
                : min_placed_texture_bytes(checked, state_.texture_format(checked), alloc.Alignment,
                                           alloc.SizeInBytes);
        if (fit_bytes > heap->bytes() || heap_offset > heap->bytes() - fit_bytes) {
            log_once("placed texture refused (size, alignment or room in the heap), dimension",
                     int(desc->Dimension));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        if (tiled && static_cast<UINT>(desc->Layout) == kXboxTiledLayout) {
            log_once("placed resource with the Xbox tiled layout, as 64KB_UNDEFINED_SWIZZLE; dimension",
                     int(desc->Dimension));
        }
    }
    if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
    const bool buffer = desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    if (buffer && !heap->use_as_placed_resource(true)) {
        log_once("placed buffer refused: heap uses a separate allocation for sparse tiles", 1);
        return d3d12_trace::result(method, E_NOTIMPL);
    }
    // Only buffers are addressable, as in D3D12: a placed texture keeps a null VA and its own Vulkan image, which
    // create_texture makes for 1D, 2D and 3D alike (arrays and mips included), as for a committed texture.
    const VkDeviceSize placed_va = desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? heap->offset() + heap_offset : 0;
    auto* resource = new Resource(state_, *desc, heap->properties(), heap->flags(), placed_va);
    resource->attach_device(identity());
    HRESULT hr = E_NOTIMPL;
    if (buffer) {
        hr = resource->create_placed_buffer();
    } else {
        hr = S_OK;
        const Format format = state_.texture_format(*desc);
        if (format.format == VK_FORMAT_UNDEFINED) {
            hr = E_INVALIDARG;
        } else {
            std::vector<VkFormat> cast_formats;
            hr = castable_view_formats(format, castable_count, castable, cast_formats);
            if (SUCCEEDED(hr)) hr = resource->create_texture(format, cast_formats);
            if (SUCCEEDED(hr)) resource->keep_castable_formats(castable_count, castable);
        }
    }
    if (SUCCEEDED(hr) && !buffer && !heap->use_as_placed_resource(false)) {
        log_once("placed resource refused: heap uses a separate allocation for sparse tiles", 1);
        hr = E_NOTIMPL;
    }
    if (FAILED(hr)) {
        resource->Release();
        return d3d12_trace::result(method, hr);
    }
    return d3d12_trace::result(method, hand_out(resource, riid, out));
}

void STDMETHODCALLTYPE Device::GetCopyableFootprints(const D3D12_RESOURCE_DESC* desc, UINT first, UINT count, UINT64 base,
                                                     D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows,
                                                     UINT64* row_sizes, UINT64* total) {
    const auto fail = [&] {
        for (UINT i = 0; i < count; ++i) {
            if (layouts) std::memset(&layouts[i], 0xff, sizeof(layouts[i]));
            if (rows) rows[i] = ~0u;
            if (row_sizes) row_sizes[i] = ~0ull;
        }
        if (total) *total = ~0ull;
    };
    if (!desc || !xr_bias_compatible(*desc) || rgb96_refused(*desc)) return fail();
    const auto align = [](UINT64 value, UINT64 to) { return (value + to - 1) / to * to; };
    if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        // The PC runtime refuses any buffer field that isn't its one valid value (all measured on WARP, Width,
        // Height, Format, MipLevels 0, Layout and Count 0 also on an NVIDIA GPU). It doesn't look at Flags, so a
        // buffer with the render-target flag still gets its footprint (D3D-122).
        if (first != 0 || count != 1 || !desc->Width || desc->Height != 1 || desc->DepthOrArraySize != 1 ||
            desc->MipLevels != 1 || desc->Format != DXGI_FORMAT_UNKNOWN ||
            desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR || desc->SampleDesc.Count != 1 ||
            desc->SampleDesc.Quality != 0 ||
            (desc->Alignment && desc->Alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT))
            return fail();
        if (layouts) layouts[0] = {base, {DXGI_FORMAT_UNKNOWN, UINT(desc->Width), 1, 1,
                                          UINT(align(desc->Width, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT))}};
        if (rows) rows[0] = 1;
        if (row_sizes) row_sizes[0] = desc->Width;
        if (total) *total = desc->Width;
        return;
    }
    const bool volume = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const bool one_d = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    if (!volume && !one_d && desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
        log_once("GetCopyableFootprints dimension not supported:", desc->Dimension);
        return fail();
    }
    if (one_d && desc->Height != 1) return fail();
    // Structural checks only, as measured on the PC runtime (D3D-122). Not allocation()'s: the footprint path
    // accepts extra mips, 2D ROW_MAJOR and Quality > 0 at one sample, and extent limits, alignment and
    // multisample quality differ between adapters, so those stay unchecked.
    const UINT samples = desc->SampleDesc.Count;
    const bool multisample_ok = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc->MipLevels == 1 &&
                                desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR && !(samples & (samples - 1)) &&
                                (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL));
    if (!desc->Width || !desc->Height || !desc->DepthOrArraySize || !samples || (samples > 1 && !multisample_ok))
        return fail();
    const Format format = texture_storage_format(desc->Format, true);  // typeless depth families are planar either way
    UINT mips = desc->MipLevels;
    const UINT depth = volume ? desc->DepthOrArraySize : 1;
    if (!mips)
        for (UINT64 size = std::max<UINT64>({desc->Width, desc->Height, depth}); size; size >>= 1) ++mips;
    const UINT planes = (format.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? 2 : 1;
    const UINT per_plane = mips * (volume ? 1 : desc->DepthOrArraySize);
    if (!format.format || UINT64(first) + count > UINT64(per_plane) * planes) return fail();

    UINT64 offset = base, end = base;
    for (UINT i = 0; i < count; ++i) {
        const UINT index = first + i, plane = index / per_plane, mip = index % mips;
        const VkImageAspectFlags aspect =
            planes == 2 ? (plane ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT) : format.aspects;
        const bootytrap::BlockFormat block = footprint_block(format, aspect);
        if (!block.bytes) return fail();
        // D3D12 takes any MipLevels, and the PC runtime's own shifts wrap past the type's width: a 16x16 texture
        // with 40 mips reports subresource 32 as 1x16 and 33 as 1x8, a volume's depth likewise (measured on an
        // RTX 5060 Ti, compare_footprints). The masks give the same answers without shifting a 32-bit (or the
        // 64-bit Width) value by its width or more, which C++ leaves undefined.
        const UINT width = std::max<UINT>(1, UINT(desc->Width >> (mip & 63)));
        const UINT height = one_d ? 1 : std::max<UINT>(1, desc->Height >> (mip & 31));
        const UINT blocks_wide = (width + block.block - 1) / block.block;
        const UINT blocks_high = (height + block.block - 1) / block.block;
        const UINT64 row_size = UINT64(blocks_wide) * block.bytes;
        // Measured against the PC runtime (d3d12_vulkan_device_test): planar depth-stencil rows are padded to
        // 512 bytes, every other format's to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (256).
        const UINT pitch = UINT(align(row_size, planes == 2 ? 2 * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
                                                            : D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
        offset = align(offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        DXGI_FORMAT footprint_format = desc->Format;
        if (planes == 2) footprint_format = plane ? DXGI_FORMAT_R8_TYPELESS : DXGI_FORMAT_R32_TYPELESS;
        const UINT slices = std::max(1u, depth >> (mip & 31));
        if (layouts)
            layouts[i] = {offset, {footprint_format, blocks_wide * block.block, blocks_high * block.block, slices, pitch}};
        if (rows) rows[i] = blocks_high;
        if (row_sizes) row_sizes[i] = row_size;
        const UINT64 total_rows = UINT64(blocks_high) * slices;
        end = offset + (total_rows - 1) * pitch + row_size;
        offset += total_rows * pitch;
    }
    if (total) *total = end - base;
}

D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE Device::GetResourceAllocationInfo2(
            UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC1* descs,
            D3D12_RESOURCE_ALLOCATION_INFO1* each) {
    if (visible_mask > 1) return kInvalidAllocation;
    return place(count, descs, [&](UINT i) {
        const D3D12_RESOURCE_DESC1& d = descs[i];
        if (d.SamplerFeedbackMipRegion.Width || d.SamplerFeedbackMipRegion.Height ||
            d.SamplerFeedbackMipRegion.Depth) {
            log_once("GetResourceAllocationInfo2 sampler feedback not supported, format", d.Format);
            return D3D12_RESOURCE_DESC{};  // an unknown dimension: invalid
        }
        return D3D12_RESOURCE_DESC{d.Dimension, d.Alignment, d.Width, d.Height, d.DepthOrArraySize,
                                   d.MipLevels, d.Format, d.SampleDesc, d.Layout, d.Flags};
    }, each);
}

D3D12_RESOURCE_ALLOCATION_INFO Device::allocation(const D3D12_RESOURCE_DESC& desc) const {
    constexpr UINT64 align_4k = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
                     align_64k = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
                     align_msaa_64k = D3D12_SMALL_MSAA_RESOURCE_PLACEMENT_ALIGNMENT,
                     align_msaa_4m = D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT;
    constexpr D3D12_RESOURCE_FLAGS attachment =
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        // Host D3D12 accepts ALLOW_RENDER_TARGET, ALLOW_CROSS_ADAPTER, UAV, DENY_SHADER_RESOURCE,
        // RAYTRACING_ACCELERATION_STRUCTURE and 0x400 on buffers; refuses ALLOW_DEPTH_STENCIL,
        // ALLOW_SIMULTANEOUS_ACCESS, VIDEO_DECODE_REFERENCE_ONLY and other flags (D3D-467).
        constexpr UINT buffer_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS |
                                      D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE |
                                      D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER |
                                      D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE | 0x400;
        if (!desc.Width || desc.Width > UINT64_MAX - align_64k || desc.Height != 1 || desc.DepthOrArraySize != 1 ||
            desc.MipLevels != 1 || desc.Format != DXGI_FORMAT_UNKNOWN || desc.SampleDesc.Count != 1 ||
            desc.SampleDesc.Quality != 0 || desc.Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR ||
            (desc.Alignment && desc.Alignment != align_64k) || (UINT(desc.Flags) & ~buffer_flags))
            return kInvalidAllocation;
        return {align_up(desc.Width, align_64k), align_64k};
    }
    const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const bool one_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    if (!volume && !one_d && desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_UNKNOWN)
            log_once("GetResourceAllocationInfo dimension not supported:", desc.Dimension);
        return kInvalidAllocation;
    }
    if (one_d && desc.Height != 1) return kInvalidAllocation;
    const UINT samples = desc.SampleDesc.Count, depth = volume ? desc.DepthOrArraySize : 1;
    const UINT64 max_extent =
        volume ? D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION : D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
    const UINT max_layers =
        volume ? D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION : D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION;
    if (!desc.Width || !desc.Height || !desc.DepthOrArraySize || desc.Width > max_extent ||
        desc.Height > max_extent || desc.DepthOrArraySize > max_layers || !samples || samples > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT ||
        (samples & (samples - 1)) || (samples > 1 && desc.SampleDesc.Quality != 0) ||
        desc.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR)
        return kInvalidAllocation;
    const UINT16 full = full_mips(desc.Width, desc.Height, depth);
    D3D12_RESOURCE_DESC resolved = desc;
    if (!resolved.MipLevels) resolved.MipLevels = full;
    if (resolved.MipLevels > full) return kInvalidAllocation;
    const bool depth_stencil = desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    if ((desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) && !depth_stencil)
        return kInvalidAllocation;
    if (samples > 1 && (volume || one_d || resolved.MipLevels != 1 || !(desc.Flags & attachment) ||
                        (desc.Flags & attachment) == attachment ||
                        (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)))
        return kInvalidAllocation;
    // The PC runtime: simultaneous access only single-sampled and without depth-stencil, and no volume depth.
    if (((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS) && (depth_stencil || samples > 1)) ||
        (volume && depth_stencil))
        return kInvalidAllocation;
    const bool tiled = is_tiled_layout(desc.Layout);
    if (tiled) {
        if (one_d || (samples > 1 && samples != 4)) return kInvalidAllocation;
        if (desc.Alignment && desc.Alignment != align_64k) return kInvalidAllocation;
    } else if (desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN) {
        log_once("GetResourceAllocationInfo layout as UNKNOWN:", desc.Layout);
    }

    const Format format = state_.texture_format(desc);
    if (!format.format) {
        log_once("GetResourceAllocationInfo format not supported yet:", desc.Format);
        return kInvalidAllocation;
    }
    VkMemoryRequirements need{};
    const TextureCreateInfo create(resolved, format, state_.color_attachment_usable(format.format));
    if (!state_.memory_requirements(create.info, need)) return kInvalidAllocation;
    if (tiled) {
        bootytrap::ResourceTiling tiling;
        if (!resource_tiling(resolved, tiling)) return kInvalidAllocation;
        return {UINT64(tiling.total_tiles) * bootytrap::tile_size_in_bytes, align_64k};
    }

    // D3D12's alignment: 64 KiB, or 4 MiB with MSAA, unless the description asks for a small one (4 KiB, 64 KiB
    // with MSAA). 4 KiB needs the top mip of one array slice to fit in 16 tiles of 4 KiB and the resource not to
    // be a render target or depth buffer; mips and array slices don't count. If it doesn't qualify, the PC
    // runtime calls the description invalid rather than answering with 64 KiB. The MSAA 64 KiB alignment has no
    // size limit there. Both measured in d3d12_vulkan_device_test.
    UINT64 alignment = 0;
    if (samples > 1) {
        if (desc.Alignment && desc.Alignment != align_msaa_64k && desc.Alignment != align_msaa_4m)
            return kInvalidAllocation;
        alignment = desc.Alignment ? desc.Alignment : align_msaa_4m;
    } else {
        if (desc.Alignment && desc.Alignment != align_4k && desc.Alignment != align_64k) return kInvalidAllocation;
        if (desc.Alignment == align_4k && ((desc.Flags & attachment) || !small_tiles_fit(desc, format, need.size)))
            return kInvalidAllocation;
        alignment = desc.Alignment ? desc.Alignment : align_64k;
    }
    return {align_up(need.size, alignment), alignment};
}

bool Device::small_tiles_fit(const D3D12_RESOURCE_DESC& desc, const Format& format, VkDeviceSize vulkan_size) {
    const bootytrap::BlockFormat block = bootytrap::block_format(format.format, VK_IMAGE_ASPECT_COLOR_BIT);
    const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    bootytrap::TileShape shape = bootytrap::small_tile_shape(volume, block.bytes);
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && shape.width) shape = {4096 / block.bytes, 1, 1};
    // shortcut: untileable element sizes (3- and 12-byte formats) keep the whole-resource 64 KiB test; measure
    // them on the PC runtime if a game asks for one.
    if (!shape.width) return vulkan_size <= D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    const auto tiles = [](UINT64 texels, UINT64 per_block, UINT64 per_tile) {
        return ((texels + per_block - 1) / per_block + per_tile - 1) / per_tile;
    };
    return tiles(desc.Width, block.block, shape.width) * tiles(desc.Height, block.block, shape.height) *
               tiles(volume ? desc.DepthOrArraySize : 1, 1, shape.depth) <= 16;
}

UINT64 Device::min_placed_texture_bytes(const D3D12_RESOURCE_DESC& desc, const Format& format, UINT64 alignment,
                                        UINT64 fallback) {
    const VkImageAspectFlags aspect =
        (format.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : format.aspects;
    const bootytrap::BlockFormat block = footprint_block(format, aspect);
    if (!block.bytes || !alignment) return fallback;
    const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const bool one_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    const UINT depth = volume ? desc.DepthOrArraySize : 1;
    const UINT slices = volume ? 1 : desc.DepthOrArraySize;
    const UINT mips = desc.MipLevels ? desc.MipLevels : full_mips(desc.Width, desc.Height, depth);
    UINT64 per_slice = 0;
    for (UINT m = 0; m < mips; ++m) {
        const UINT64 w = std::max<UINT64>(1, desc.Width >> m);
        const UINT64 h = one_d ? 1 : std::max<UINT64>(1, desc.Height >> m);
        const UINT64 d = volume ? std::max<UINT64>(1, depth >> m) : 1;
        const UINT64 bw = (w + block.block - 1) / block.block;
        const UINT64 bh = (h + block.block - 1) / block.block;
        if (bw > UINT64_MAX / bh) return fallback;
        const UINT64 blocks = bw * bh;
        if (blocks > UINT64_MAX / d) return fallback;
        const UINT64 count = blocks * d;
        if (count > UINT64_MAX / block.bytes) return fallback;
        const UINT64 mip_bytes = count * block.bytes;
        if (per_slice > UINT64_MAX - mip_bytes) return fallback;
        per_slice += mip_bytes;
    }
    if (slices && per_slice > UINT64_MAX / slices) return fallback;
    const UINT64 total = per_slice * slices;
    if (total > UINT64_MAX - (alignment - 1)) return fallback;
    return std::min(fallback, align_up(total, alignment));
}

HRESULT Device::create_committed_validated(const char* method, const D3D12_HEAP_PROPERTIES* heap,
                                           D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC* desc,
                                           D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear,
                                           UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out) {
    const auto finish = [&](HRESULT hr) { return method ? d3d12_trace::result(method, hr) : hr; };
    if (out) *out = nullptr;
    if (!heap || !desc) return finish(E_INVALIDARG);
    if (const char* why = committed_resource_refusal(*heap, heap_flags, *desc, state, clear,
                                                     acceleration_structures())) {
        log_once((std::string(method ? method : "CreateCommittedResource") + " refused (" + why + "), dimension")
                     .c_str(),
                 int(desc->Dimension));
        return finish(E_INVALIDARG);
    }
    // The sample quality is checked above as the host does it here: CreateCommittedResource accepts a quality on a
    // 1x texture while GetResourceAllocationInfo requires 0; the other texture checks stay shared with allocation.
    D3D12_RESOURCE_DESC checked = *desc;
    if (checked.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) checked.SampleDesc.Quality = 0;
    if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && allocation(checked).SizeInBytes == UINT64_MAX) {
        log_once((std::string(method ? method : "CreateCommittedResource") +
                  " refused (texture size, mips, samples or alignment), dimension")
                     .c_str(),
                 int(desc->Dimension));
        return finish(E_INVALIDARG);
    }
    return finish(create_committed(heap, heap_flags, desc, state, castable_count, castable, riid, out));
}

HRESULT Device::create_committed(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                 const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES initial_state,
                                 UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out) {
    if (out) *out = nullptr;
    if (!heap || !desc) return E_INVALIDARG;
    if (castable_count && castable && desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        log_once("castable formats on a buffer are invalid; count", int(castable_count));
        return E_INVALIDARG;
    }
    auto* resource = new Resource(state_, *desc, *heap, heap_flags);
    resource->attach_device(identity());
    HRESULT hr = E_NOTIMPL;
    if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        hr = desc->SampleDesc.Count == 1 && desc->SampleDesc.Quality == 0
                 ? resource->create_buffer(initial_state)
                 : E_INVALIDARG;
    } else if (desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D &&
               desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
               desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
        log_once("committed resource dimension not supported:", desc->Dimension);
    } else if (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && desc->Height != 1) {
        log_once("1D texture height must be 1:", int(desc->Height));
        hr = E_INVALIDARG;
    } else if (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D &&
               (desc->Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) {
        log_once("volume depth-stencil resources not supported, flags:", int(desc->Flags));
    } else if (heap->Type == D3D12_HEAP_TYPE_UPLOAD || heap->Type == D3D12_HEAP_TYPE_READBACK) {
        hr = E_INVALIDARG;  // D3D12 places textures on default heaps unless they are row-major
    } else if (const UINT samples = desc->SampleDesc.Count;
               !samples || samples > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT ||
               (samples > 1 && desc->SampleDesc.Quality &&
                desc->SampleDesc.Quality != DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN &&
                desc->SampleDesc.Quality != DXGI_CENTER_MULTISAMPLE_QUALITY_PATTERN) ||
               (samples > 1 && ((samples & (samples - 1)) || desc->MipLevels != 1 ||
                                desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
                                !(desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                 D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))))) {
        hr = E_INVALIDARG;  // D3D12: nonzero power-of-two sample count up to 32; MSAA needs a single-mip 2D attachment
    } else {
        hr = S_OK;
        const Format format = state_.texture_format(*desc);
        if (format.format == VK_FORMAT_UNDEFINED) {
            log_once("texture format not supported yet:", desc->Format);
            hr = E_INVALIDARG;
        } else {
            std::vector<VkFormat> cast_formats;
            hr = castable_view_formats(format, castable_count, castable, cast_formats);
            if (SUCCEEDED(hr)) hr = resource->create_texture(format, cast_formats);
            if (SUCCEEDED(hr)) resource->keep_castable_formats(castable_count, castable);
        }
    }
    if (FAILED(hr)) {
        resource->Release();
        return hr;
    }
    if (!out) {  // a capability check: D3D12 allows a null output
        resource->Release();
        return S_FALSE;
    }
    return hand_out(resource, riid, out);
}

HRESULT Device::create_reserved(const char* method, const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                const D3D12_CLEAR_VALUE* clear, UINT32 castable_count, const DXGI_FORMAT* castable,
                                REFIID riid, void** out) {
    if (out) *out = nullptr;
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    if (castable_count && castable && desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        log_once("castable formats on a reserved buffer are invalid; count", int(castable_count));
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    D3D12_RESOURCE_DESC backing = *desc;
    const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
    if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        if (desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR) return d3d12_trace::result(method, E_INVALIDARG);
    } else {
        if (static_cast<UINT>(desc->Layout) == kXboxTiledLayout) {
            log_once("reserved resource with the Xbox tiled layout, as 64KB_UNDEFINED_SWIZZLE; dimension",
                     desc->Dimension);
        } else if (desc->Layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE) {
            return d3d12_trace::result(method, E_INVALIDARG);  // 64KB_STANDARD_SWIZZLE too: CheckFeatureSupport reports it unsupported
        }
        backing.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        bootytrap::ResourceTiling tiling;
        backing.MipLevels = std::max<UINT16>(desc->MipLevels, 1);  // any count: only the format is checked here
        if (!resource_tiling(backing, tiling)) {
            log_once("reserved texture format has no tile shape:", desc->Format);
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        backing.MipLevels = desc->MipLevels;
    }
    if (const char* why = committed_resource_refusal(heap, D3D12_HEAP_FLAG_NONE, backing, state, clear,
                                                     acceleration_structures())) {
        log_once((std::string(method) + " refused (" + why + "), dimension").c_str(), int(desc->Dimension));
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        // Extents, mips and samples, as the committed backing below checks them (GetResourceAllocationInfo).
        D3D12_RESOURCE_DESC checked = backing;
        checked.SampleDesc.Quality = 0;
        if (allocation(checked).SizeInBytes == UINT64_MAX) return d3d12_trace::result(method, E_INVALIDARG);
    }
    if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
    ID3D12Resource* resource = nullptr;
    HRESULT hr = S_OK;
    if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && state_.sparse_buffer_memory_types) {
        auto* sparse = new Resource(state_, backing, heap, D3D12_HEAP_FLAG_NONE);
        sparse->attach_device(identity());
        hr = sparse->create_sparse_buffer();
        if (FAILED(hr)) {
            sparse->Release();
            return d3d12_trace::result(method, hr);
        }
        resource = sparse;
    } else if (bootytrap::ResourceTiling tiling;
               state_.sparse_image_tiles && backing.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
               backing.Width && backing.Width <= UINT32_MAX && backing.Height && backing.DepthOrArraySize == 1 &&
               backing.MipLevels && backing.SampleDesc.Count == 1 && !backing.SampleDesc.Quality &&
               backing.Flags == D3D12_RESOURCE_FLAG_NONE && !clear && !castable_count &&
               resource_tiling(backing, tiling)) {
        auto* sparse = new Resource(state_, backing, heap, D3D12_HEAP_FLAG_NONE);
        sparse->attach_device(identity());
        hr = sparse->create_sparse_image(tiling);
        if (SUCCEEDED(hr)) resource = sparse;
        else {
            sparse->Release();
            if (hr != E_NOTIMPL) return d3d12_trace::result(method, hr);
        }
    }
    if (!resource) {
        hr = create_committed_validated(nullptr, &heap, D3D12_HEAP_FLAG_NONE, &backing, D3D12_RESOURCE_STATE_COMMON,
                                        clear, castable_count, castable, IID_PPV_ARGS(&resource));
    }
    if (FAILED(hr)) return d3d12_trace::result(method, hr);
    Resource::from<Resource>(resource)->make_reserved(desc->Layout);
    hr = resource->QueryInterface(riid, out);
    resource->Release();
    return d3d12_trace::result(method, hr);
}

bool Device::resource_tiling(const D3D12_RESOURCE_DESC& desc, bootytrap::ResourceTiling& out) {
    bootytrap::TilingDesc tiling{};
    tiling.width = desc.Width;
    tiling.height = desc.Height;
    tiling.depth_or_layers = desc.DepthOrArraySize;
    tiling.mips = desc.MipLevels;
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        tiling.kind = bootytrap::TiledKind::buffer;
        return bootytrap::resource_tiling(tiling, out);
    }
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D)
        return false;
    tiling.kind = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? bootytrap::TiledKind::texture3d
                                                                       : bootytrap::TiledKind::texture2d;
    const Format format = texture_storage_format(desc.Format, false);  // A8 is stored as R8
    if (!format.format || (format.aspects & VK_IMAGE_ASPECT_STENCIL_BIT)) return false;
    if (format.rgb96) return false;  // the tile shape of a 12-byte texel is not measured
    const bootytrap::BlockFormat block = bootytrap::block_format(format.format, format.aspects);
    tiling.element_bytes = block.bytes;
    tiling.block = block.block;
    tiling.samples = desc.SampleDesc.Count;
    return bootytrap::resource_tiling(tiling, out);
}

void Device::load_host_image_copy(PFN_vkGetDeviceProcAddr get_device) {
    const VkDevice dev = state_.info.device;
    const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceProperties2"));
    state_.format_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties2>(
        state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceFormatProperties2"));
    const auto to_image = reinterpret_cast<PFN_vkCopyMemoryToImageEXT>(get_device(dev, "vkCopyMemoryToImageEXT"));
    const auto to_memory = reinterpret_cast<PFN_vkCopyImageToMemoryEXT>(get_device(dev, "vkCopyImageToMemoryEXT"));
    const auto transition =
        reinterpret_cast<PFN_vkTransitionImageLayoutEXT>(get_device(dev, "vkTransitionImageLayoutEXT"));
    if (!properties2 || !state_.format_properties2 || !to_image || !to_memory || !transition) {
        BT_INFO("d3d12", "VK_EXT_host_image_copy entry points missing; using staging copies\n");
        return;
    }
    VkPhysicalDeviceHostImageCopyPropertiesEXT host{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &host};
    properties2(state_.info.physical, &properties);
    std::vector<VkImageLayout> src(host.copySrcLayoutCount), dst(host.copyDstLayoutCount);
    host.pCopySrcLayouts = src.data();
    host.pCopyDstLayouts = dst.data();
    properties2(state_.info.physical, &properties);
    const auto general = [](const std::vector<VkImageLayout>& layouts) {
        return std::find(layouts.begin(), layouts.end(), VK_IMAGE_LAYOUT_GENERAL) != layouts.end();
    };
    if (!general(src) || !general(dst)) {
        BT_INFO("d3d12", "host image copies do not accept GENERAL; using staging copies\n");
        return;
    }
    state_.copy_memory_to_image = to_image;
    state_.copy_image_to_memory = to_memory;
    state_.transition_image_layout = transition;
}
}  // namespace vkd
}  // namespace rt::d3d12
