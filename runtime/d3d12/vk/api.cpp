// The rt::d3d12 functions the rest of the runtime reaches the Vulkan device through (d3d12_com.h).
#include "os/window.h"
#include "d3d12/vk/device.h"

namespace rt::d3d12 {
HRESULT create_vulkan_device(const VulkanDeviceInfo& info, REFIID riid, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    auto* device = new Device(info);
    if (!device->ok()) {
        device->Release();
        return E_FAIL;
    }
    return hand_out(device, riid, out);
}

std::shared_ptr<const bootytrap::TileHeapAllocation> tile_heap(ID3D12Heap* heap, const bootytrap::VulkanContext& context,
                                                           bool image, std::uint32_t memory_types) {
    auto* object = Heap::from<Heap>(heap);
    return object ? object->tiles(context, image, memory_types) : nullptr;
}

ID3D12Resource* depth_twin(ID3D12Resource* resource, UINT plane) {
    const auto* object = Resource::from<Resource>(resource);
    return object ? object->twin(plane) : nullptr;
}

bool is_sparse_image(ID3D12Resource* resource) {
    const auto* object = Resource::from<Resource>(resource);
    return object && object->sparse_image();
}

void set_device_outer(ID3D12Device* device, IUnknown* outer) {
    Device* d = Device::from<Device>(device);
    if (!d) return;
    // A caller passes what create_device_proxy returned, which is the proxy's DXGI pointer when the title asked
    // for IDXGIDevice1: the device's outer identity is the proxy itself either way.
    if (void* proxy = rt::d3d12_xs::device_proxy_primary(outer)) outer = static_cast<IUnknown*>(proxy);
    d->set_outer(outer);
    // Second job, for an outer that is the Xbox-ABI proxy: its IDXGIDevice1::GetAdapter (d3d12_xs_device.h) hands
    // out this layer's adapter, the one create_dxgi_factory enumerates, so a title on the Vulkan device never gets
    // a host DXGI object from it.
    if (!rt::d3d12_xs::is_device_proxy(outer)) return;
    rt::d3d12_xs::set_device_adapter_provider(outer, [](ID3D12Device* real, REFIID riid, void** out) {
        IDXGIFactory1* factory = nullptr;
        HRESULT hr = create_dxgi_factory(real, __uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory));
        if (FAILED(hr)) return hr;
        IDXGIAdapter* adapter = nullptr;
        hr = factory->EnumAdapters(0, &adapter);
        factory->Release();
        if (FAILED(hr)) return hr;
        hr = adapter->QueryInterface(riid, out);
        adapter->Release();
        return hr;
    });
}

const RootArgumentLayout* root_signature_layout(ID3D12RootSignature* signature) {
    const RootSignature* s = RootSignature::from<RootSignature>(signature);
    return s ? &s->layout() : nullptr;
}

bool root_view_parameter(ID3D12RootSignature* signature, unsigned parameter) {
    const RootArgumentLayout* layout = signature ? root_signature_layout(signature) : nullptr;
    if (!layout) return true;
    return parameter < layout->parameters.size() &&
           layout->parameters[parameter].type == rt::rootsig::ParamType::Descriptor;
}

std::uint32_t root_table_descriptors(ID3D12RootSignature* signature, unsigned parameter) {
    const RootArgumentLayout* layout = signature ? root_signature_layout(signature) : nullptr;
    if (!layout || parameter >= layout->parameters.size()) return 0;
    const RootArgumentLayout::Parameter& p = layout->parameters[parameter];
    return p.type == rt::rootsig::ParamType::Table ? p.table_descriptors : 0;
}

bool stream_input_layout(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, std::vector<D3D12_INPUT_ELEMENT_DESC>& elements,
                         std::vector<std::string>& names) {
    PipelineStream stream;
    if (FAILED(parse_pipeline_stream(desc, stream)) || stream.has_cs) return false;
    const D3D12_INPUT_LAYOUT_DESC& layout = stream.graphics.InputLayout;
    elements.assign(layout.pInputElementDescs, layout.pInputElementDescs + layout.NumElements);
    names.clear();
    for (const auto& e : elements) names.emplace_back(e.SemanticName ? e.SemanticName : "");
    return true;
}

std::string root_signature_summary(ID3D12RootSignature* signature, bool compute) {
    const RootArgumentLayout* layout = signature ? root_signature_layout(signature) : nullptr;
    if (!layout) return "no layout";
    std::string out = std::to_string(layout->parameters.size()) + " params:";
    for (std::size_t i = 0; i < layout->parameters.size(); ++i) {
        const auto& p = layout->parameters[i];
        const std::uint32_t at = compute ? p.compute_offset : p.user_offset;
        const char* kind = p.type == rt::rootsig::ParamType::Table ? "table"
                         : p.type == rt::rootsig::ParamType::Constants ? "constants" : "view";
        char part[96];
        std::snprintf(part, sizeof(part), " p%zu %s%s@%s%u", i, kind,
                      p.type == rt::rootsig::ParamType::Constants ? ("x" + std::to_string(p.constant_count)).c_str() : "",
                      at == rt::rootsig::kNoSgpr ? "spilled" : "s", at == rt::rootsig::kNoSgpr ? 0u : at);
        out += part;
    }
    return out;
}

std::uint32_t root_heap_user_sgpr(ID3D12RootSignature* signature, bool compute) {
    const RootArgumentLayout* layout = signature ? root_signature_layout(signature) : nullptr;
    if (!layout) return ~0u;
    const std::uint32_t at = compute ? layout->compute_end : layout->graphics_end;
    return at == rt::rootsig::kNoSgpr ? ~0u : at;
}

std::uint32_t root_parameter_user_sgpr(ID3D12RootSignature* signature, unsigned parameter, bool compute) {
    const RootArgumentLayout* layout = signature ? root_signature_layout(signature) : nullptr;
    if (!layout || parameter >= layout->parameters.size()) return ~0u;
    const RootArgumentLayout::Parameter& p = layout->parameters[parameter];
    return compute ? p.compute_offset : p.user_offset;
}

std::uint32_t root_table_user_sgpr(ID3D12RootSignature* signature, unsigned parameter, bool compute) {
    const RootArgumentLayout* layout = signature ? root_signature_layout(signature) : nullptr;
    if (!layout || parameter >= layout->parameters.size()) return ~0u;
    const RootArgumentLayout::Parameter& p = layout->parameters[parameter];
    if (p.type != rt::rootsig::ParamType::Table) return ~0u;
    return compute ? p.compute_offset : p.user_offset;
}

namespace vkd {
std::mutex g_table_extents_mutex;
std::unordered_map<std::uintptr_t, std::array<std::int32_t, 32>> g_table_extents;  // by pipeline id
std::unordered_map<std::uintptr_t, std::uint32_t> g_sgprs_read;  // by pipeline id: what any stage reads
std::unordered_map<std::uintptr_t, std::shared_ptr<const PipelineTableBuffers>> g_table_buffers;  // by pipeline id
}  // namespace vkd

// What a pipeline's stages read of each user SGPR's table (ShaderEntry::table_bytes), merged: dynamic in any stage
// is dynamic, else the furthest. Not recorded when a present stage has no library entry or its index predates the
// field, so the console list keeps its fallback for that pipeline.
void note_table_extents(std::uintptr_t id, const std::vector<const bootytrap::ShaderEntry*>& entries) {
    {
        std::uint32_t read = 0;
        bool known = !entries.empty();
        for (const bootytrap::ShaderEntry* e : entries) {
            if (!e || !e->user_sgprs_read_known) known = false;
            else read |= e->user_sgprs_read;
        }
        std::lock_guard lock(g_table_extents_mutex);
        if (known) g_sgprs_read[id] = read;
        else g_sgprs_read.erase(id);
    }
    {
        auto buffers = std::make_shared<PipelineTableBuffers>();
        for (const bootytrap::ShaderEntry* e : entries) {
            if (!e || !e->table_buffers_known) {
                buffers->all = ~0u;
                break;
            }
            buffers->all |= e->table_buffers_dynamic;
            for (std::size_t r = 0; r < buffers->offsets.size(); ++r)
                buffers->offsets[r].insert(buffers->offsets[r].end(), e->table_buffer_offsets[r].begin(),
                                           e->table_buffer_offsets[r].end());
        }
        if (entries.empty()) buffers->all = ~0u;
        for (auto& o : buffers->offsets) {
            std::sort(o.begin(), o.end());
            o.erase(std::unique(o.begin(), o.end()), o.end());
        }
        std::lock_guard lock(g_table_extents_mutex);
        g_table_buffers[id] = std::move(buffers);
    }
    std::array<std::int32_t, 32> merged{};
    for (const bootytrap::ShaderEntry* e : entries) {
        if (!e || !e->table_extents_known) return;
        for (std::size_t r = 0; r < merged.size(); ++r) {
            const std::int32_t v = e->table_bytes[r];
            if (merged[r] == bootytrap::ShaderEntry::kTableDynamic || v == bootytrap::ShaderEntry::kTableDynamic)
                merged[r] = bootytrap::ShaderEntry::kTableDynamic;
            else
                merged[r] = std::max(merged[r], v);
        }
    }
    std::lock_guard lock(g_table_extents_mutex);
    g_table_extents[id] = merged;
}

struct LocalSize {
    std::array<std::uint32_t, 3> size;
    bool thread_limit;
};
std::unordered_map<std::uintptr_t, LocalSize> g_local_sizes;  // by pipeline id, under the same mutex

void note_local_size(std::uintptr_t id, const std::array<std::uint32_t, 3>& size, bool thread_limit) {
    std::lock_guard lock(g_table_extents_mutex);
    g_local_sizes[id] = {size, thread_limit};
}

bool pipeline_pixel_side_effects(void* pipeline) {
    const PipelineState* ps = PipelineState::from<PipelineState>(static_cast<IUnknown*>(pipeline));
    return !ps || ps->pixel_side_effects();
}

std::string pipeline_depth_summary(void* pipeline) {
    const PipelineState* ps = PipelineState::from<PipelineState>(static_cast<IUnknown*>(pipeline));
    return ps ? ps->depth_summary() : std::string();
}

std::string pipeline_stage_names(void* pipeline) {
    const PipelineState* ps = PipelineState::from<PipelineState>(static_cast<IUnknown*>(pipeline));
    return ps ? ps->stage_names() : std::string();
}

bool pipeline_local_size(const void* pipeline, std::array<std::uint32_t, 3>& out, bool* thread_limit) {
    std::lock_guard lock(g_table_extents_mutex);
    const auto it = g_local_sizes.find(reinterpret_cast<std::uintptr_t>(pipeline));
    if (it == g_local_sizes.end()) return false;
    out = it->second.size;
    if (thread_limit) *thread_limit = it->second.thread_limit;
    return true;
}

void forget_table_extents(std::uintptr_t id) {
    std::lock_guard lock(g_table_extents_mutex);
    g_table_extents.erase(id);
    g_sgprs_read.erase(id);
    g_table_buffers.erase(id);
    g_local_sizes.erase(id);
}

std::shared_ptr<const PipelineTableBuffers> pipeline_table_buffers(const void* pipeline) {
    std::lock_guard lock(g_table_extents_mutex);
    const auto it = g_table_buffers.find(reinterpret_cast<std::uintptr_t>(pipeline));
    return it == g_table_buffers.end() ? nullptr : it->second;
}

bool pipeline_user_sgprs_read(const void* pipeline, std::uint32_t& mask) {
    std::lock_guard lock(g_table_extents_mutex);
    const auto it = g_sgprs_read.find(reinterpret_cast<std::uintptr_t>(pipeline));
    if (it == g_sgprs_read.end()) return false;
    mask = it->second;
    return true;
}

bool pipeline_table_extents(const void* pipeline, std::array<std::int32_t, 32>& out) {
    std::lock_guard lock(g_table_extents_mutex);
    const auto it = g_table_extents.find(reinterpret_cast<std::uintptr_t>(pipeline));
    if (it == g_table_extents.end()) return false;
    out = it->second;
    return true;
}

std::uintptr_t compute_pipeline_id(ID3D12PipelineState* pipeline) {
    const PipelineState* p = PipelineState::from<PipelineState>(pipeline);
    return p && p->compute() ? p->id() : 0;
}

void prefetch_compute_pipeline(ID3D12PipelineState* pipeline) {
    if (const PipelineState* p = PipelineState::from<PipelineState>(pipeline)) p->prefetch_compute();
}

std::uintptr_t graphics_pipeline_id(ID3D12PipelineState* pipeline) {
    const PipelineState* p = PipelineState::from<PipelineState>(pipeline);
    return p && p->graphics() ? p->id() : 0;
}

const std::vector<bootytrap::SubgroupRequest>* pipeline_subgroup_requests(ID3D12PipelineState* pipeline) {
    const PipelineState* p = PipelineState::from<PipelineState>(pipeline);
    return p && (p->compute() || p->graphics()) ? &p->subgroup_requests() : nullptr;
}

VkImage vulkan_image(ID3D12Resource* resource) {
    const Resource* r = Resource::from<Resource>(resource);
    return r ? r->image() : VK_NULL_HANDLE;
}

VkMemoryPropertyFlags vulkan_memory_flags(ID3D12Resource* resource) {
    const Resource* r = Resource::from<Resource>(resource);
    return r ? r->memory_flags() : 0;
}

VkBuffer vulkan_buffer(ID3D12Resource* resource) {
    const Resource* r = Resource::from<Resource>(resource);
    return r ? r->buffer() : VK_NULL_HANDLE;
}

const VulkanDeviceInfo* vulkan_device_info(ID3D12Device* device) {
    if (!device) return nullptr;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (auto* d = Device::from<Device>(real ? real : device)) return &d->state().info;
    return nullptr;
}

HRESULT create_buffer_at_host_address(ID3D12Device* device, void* address, const D3D12_RESOURCE_DESC& desc,
                                      REFIID riid, void** out) {
    if (out) *out = nullptr;
    if (!device || !out) return E_POINTER;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    auto* d = Device::from<Device>(real ? real : device);
    if (!d) return E_NOTIMPL;
    return d->create_at_host_address(address, desc, riid, out);
}

HRESULT create_in_place_texture(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle,
                                std::uint64_t va, REFIID riid, void** out, std::uint64_t linear_pitch,
                                std::uint64_t console_size) {
    if (out) *out = nullptr;
    if (!device || !out) return E_POINTER;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    auto* d = Device::from<Device>(real ? real : device);
    if (!d) return E_NOTIMPL;
    return d->create_in_place_texture(desc, swizzle, va, riid, out, linear_pitch, console_size);
}

// A layer texture's console address (Resource::set_title_va), for device slot 127's committed textures.
void set_resource_title_va(ID3D12Resource* resource, std::uint64_t va) {
    if (auto* r = Resource::from<Resource>(resource)) r->set_title_va(va);
}

bool device_supports_ray_tracing(ID3D12Device* device) {
    if (!device) return false;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (auto* d = Device::from<Device>(real ? real : device)) return d->context().ray_tracing_supported();
    return false;
}

VkAccelerationStructureKHR vulkan_acceleration_structure(ID3D12Device* device, D3D12_GPU_VIRTUAL_ADDRESS va) {
    if (!device || !va) return VK_NULL_HANDLE;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (auto* d = Device::from<Device>(real ? real : device))
        return d->context().resolve_acceleration_structure(va);
    return VK_NULL_HANDLE;
}

bool color_resolve_format_is_integer(DXGI_FORMAT format) {
    return DeviceState::numeric_class(vulkan_format(format, false).format) != 0;
}

bool color_resolve_format_matches(DXGI_FORMAT format, ID3D12Resource* dst, ID3D12Resource* src) {
    if (!dst || !src) return false;
    const Format requested = vulkan_format(format, false);
    if (requested.typeless || requested.rgb96 || requested.aspects != VK_IMAGE_ASPECT_COLOR_BIT) return false;
    if (DeviceState::numeric_class(requested.format) != 0) return false;  // D3D12 resolves no integer format
    const auto matches = [&](ID3D12Resource* resource) {
        const D3D12_RESOURCE_DESC desc = resource->GetDesc();
        return vulkan_format(desc.Format, desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).format ==
               requested.format;
    };
    return matches(dst) && matches(src);
}

bool depth_stencil_resolve_supported(DXGI_FORMAT format, ID3D12Resource* dst, UINT dst_subresource, UINT x, UINT y,
                                     ID3D12Resource* src, UINT src_subresource, const D3D12_RECT* rect,
                                     D3D12_RESOLVE_MODE mode) {
    const Resource* d = Resource::from<Resource>(dst);
    const Resource* s = Resource::from<Resource>(src);
    if (!d || !s) return false;
    // The format names the depth format, or one plane by its shader-resource format. Measured on the PC runtime
    // (RTX 5070 and WARP): Close fails for AVERAGE with the depth format or a stencil plane; the depth plane's
    // own format (R32_FLOAT, R24_UNORM_X8_TYPELESS) takes AVERAGE as well as MIN and MAX.
    DXGI_FORMAT family = format;
    int named_plane = -1;  // -1: any plane of the depth format
    switch (format) {
    case DXGI_FORMAT_R32_FLOAT: family = DXGI_FORMAT_D32_FLOAT, named_plane = 0; break;
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: family = DXGI_FORMAT_D24_UNORM_S8_UINT, named_plane = 0; break;
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT: family = DXGI_FORMAT_D24_UNORM_S8_UINT, named_plane = 1; break;
    case kXboxR16X8: family = kXboxD16S8, named_plane = 0; break;
    case kXboxX16G8: family = kXboxD16S8, named_plane = 1; break;
    case kXboxD16S8: family = kXboxD16S8; break;
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: family = DXGI_FORMAT_D32_FLOAT_S8X24_UINT, named_plane = 0; break;
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: family = DXGI_FORMAT_D32_FLOAT_S8X24_UINT, named_plane = 1; break;
    default: break;
    }
    const Format requested = vulkan_format(family, true);
    if (requested.typeless || !(requested.aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) return false;
    // The plane a subresource index names (0 depth, 1 stencil), or -1.
    const auto plane = [&](const Resource* r, UINT subresource) {
        const D3D12_RESOURCE_DESC& desc = r->desc();
        if (!(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            vulkan_format(desc.Format, true).format != requested.format)
            return -1;
        const UINT planes = (requested.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? 2 : 1;
        const UINT per_plane = UINT(desc.MipLevels) * desc.DepthOrArraySize;
        return per_plane && subresource / per_plane < planes ? int(subresource / per_plane) : -1;
    };
    const int resolved = plane(d, dst_subresource);
    if (resolved < 0 || resolved != plane(s, src_subresource) || (named_plane >= 0 && resolved != named_plane) ||
        s->desc().SampleDesc.Count <= 1 || d->desc().SampleDesc.Count != 1)
        return false;
    VkResolveModeFlagBits wanted = VK_RESOLVE_MODE_MIN_BIT;
    if (mode == D3D12_RESOLVE_MODE_MAX) wanted = VK_RESOLVE_MODE_MAX_BIT;
    else if (mode == D3D12_RESOLVE_MODE_AVERAGE && named_plane == 0) wanted = VK_RESOLVE_MODE_AVERAGE_BIT;
    else if (mode != D3D12_RESOLVE_MODE_MIN) return false;
    // The rendering scope that replays it resolves pixels in place (vulkan_replay.h).
    if (rect ? (LONG(x) != rect->left || LONG(y) != rect->top) : (x || y)) return false;
    const DeviceState& state = d->device_state();
    return (resolved ? state.stencil_resolve_modes : state.depth_resolve_modes) & wanted;
}

std::uint32_t device_max_push_constants_size(ID3D12Device* device) {
    if (!device) return 0;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    if (auto* d = Device::from<Device>(real)) return d->info().max_push_constants_size;
    return 0;
}

bool device_push_constants_need_fallback(ID3D12Device* device) {
    if (!device) return false;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    if (auto* d = Device::from<Device>(real)) return d->info().push_constants_need_fallback;
    return false;
}

bool device_upload_in_vram(ID3D12Device* device) {
    if (!device) return false;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    if (auto* d = Device::from<Device>(real)) return d->upload_in_vram();
    return false;
}

bool device_sparse_buffer_tiles(ID3D12Device* device) {
    const Device* d = Device::from<Device>(device);
    return d && d->state().sparse_buffer_memory_types != 0;
}

std::uint64_t device_arena_size(ID3D12Device* device) {
    if (!device) return 0;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    const Device* d = Device::from<Device>(real);
    return d ? d->state().arena.size : 0;
}

namespace vkd {
const bootytrap::BindlessSet* bindless_of(ID3D12Device* device) {
    if (!device) return nullptr;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    const Device* d = Device::from<Device>(real ? real : device);
    return d ? d->bindless() : nullptr;
}
}  // namespace vkd

VkDescriptorSet bindless_set(ID3D12Device* device) {
    const bootytrap::BindlessSet* set = bindless_of(device);
    return set ? set->set() : VK_NULL_HANDLE;
}

BindlessStats bindless_stats(ID3D12Device* device) {
    BindlessStats stats;
    if (!device) return stats;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    const Device* d = Device::from<Device>(real ? real : device);
    if (!d || !d->bindless()) return stats;
    stats.generations_made = d->bindless()->generations_made();
    stats.retired_pending = d->bindless()->retired_count();
    stats.device_idle_waits = d->state().bindless_idle_waits.load(std::memory_order_relaxed);
    return stats;
}

VkDescriptorSetLayout bindless_set_layout(ID3D12Device* device) {
    const bootytrap::BindlessSet* set = bindless_of(device);
    return set ? set->layout() : VK_NULL_HANDLE;
}

std::uint32_t bindless_hash_lookup(ID3D12Device* device, const std::uint32_t (&key)[8]) {
    const bootytrap::BindlessSet* set = bindless_of(device);
    return set ? set->table().lookup(key) : 0;
}

BindlessRoom bindless_room(ID3D12Device* device) {
    const bootytrap::BindlessSet* set = bindless_of(device);
    if (!set) return {};
    return {set->free_images(bootytrap::ImageDimension::dim_2d), set->free_samplers()};
}

WindowPresenter::WindowPresenter(IUnknown* device, std::unique_ptr<bootytrap::VulkanPresenter> presenter)
    : device_(device), presenter_(std::move(presenter)) {
    device_->AddRef();
}

WindowPresenter::~WindowPresenter() {
    presenter_.reset();  // before the device it runs on
    device_->Release();
}

namespace vkd {
HRESULT present_result(VkResult result) {
    if (result == VK_SUCCESS) return S_OK;
    BT_WARN("d3d12", "present failed (VkResult %d)\n", int(result));
    if (result == VK_ERROR_DEVICE_LOST) return DXGI_ERROR_DEVICE_REMOVED;
    if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) return DXGI_ERROR_UNSUPPORTED;
    return E_FAIL;
}
}  // namespace vkd

HRESULT WindowPresenter::present(ID3D12Resource* back_buffer, UINT sync_interval, const D3D12_RECT* src_rect,
                                 bool tear) {
    if (!back_buffer) return E_INVALIDARG;
    const bootytrap::PresentRect rect = src_rect ? bootytrap::PresentRect{src_rect->left, src_rect->top, src_rect->right,
                                                                       src_rect->bottom}
                                               : bootytrap::PresentRect{};
    return present_result(presenter_->present(resource_id(back_buffer), sync_interval > 0, src_rect ? &rect : nullptr,
                                              tear));
}

bool WindowPresenter::tear_supported() const { return presenter_->tear_supported(); }
bool WindowPresenter::last_present_tore() const { return presenter_->last_present_tore(); }
std::uint64_t WindowPresenter::tear_presents() const { return presenter_->tear_presents(); }

HRESULT WindowPresenter::present_blank(UINT sync_interval) {
    return present_result(presenter_->present_blank(sync_interval > 0));
}

HRESULT WindowPresenter::present_planes(const bootytrap::PresentPlanes& planes, UINT sync_interval, bool tear) {
    return present_result(presenter_->present_planes(planes, sync_interval > 0, tear));
}

bool WindowPresenter::hdr_active() const { return presenter_->hdr_active(); }
void WindowPresenter::force_hdr_encoding(bool on) { presenter_->force_hdr_encoding(on); }
std::uint64_t WindowPresenter::composed_presents() const { return presenter_->composed_presents(); }

// DISPLAYCONFIG_SDR_WHITE_LEVEL.SDRWhiteLevel is the white level in units of 80/1000 nits: 1000 is 80 nits (the scRGB 1.0),
// 2500 is 200 nits (MS Learn, DISPLAYCONFIG_SDR_WHITE_LEVEL). Zero is not a level.
float sdr_white_nits_from_level(unsigned long level) { return float(level) / 1000.0f * 80.0f; }

float WindowPresenter::display_sdr_white_nits() const {
    if (!window_) return 0.0f;
    // The GDI name of the monitor the window is on, matched to a display path's source, whose target has the setting.
    MONITORINFOEXW monitor{};
    monitor.cbSize = sizeof(monitor);
    if (!GetMonitorInfoW(MonitorFromWindow(window_, MONITOR_DEFAULTTONEAREST), &monitor)) return 0.0f;
    // The active configuration can change between the size query and the read (a hot-plug): ERROR_INSUFFICIENT_BUFFER asks
    // for the sizes again (the pattern Microsoft documents for QueryDisplayConfig).
    UINT32 path_count = 0, mode_count = 0;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths;
    std::vector<DISPLAYCONFIG_MODE_INFO> modes;
    LONG status = ERROR_INSUFFICIENT_BUFFER;
    for (int attempt = 0; attempt < 8 && status == ERROR_INSUFFICIENT_BUFFER; ++attempt) {
        if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &path_count, &mode_count) != ERROR_SUCCESS) return 0.0f;
        paths.assign(path_count, {});
        modes.assign(mode_count, {});
        status = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &path_count, paths.data(), &mode_count, modes.data(), nullptr);
    }
    if (status != ERROR_SUCCESS) return 0.0f;  // the caller keeps the last good value
    for (UINT32 i = 0; i < path_count; ++i) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
        source.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, sizeof(source), paths[i].sourceInfo.adapterId,
                        paths[i].sourceInfo.id};
        if (DisplayConfigGetDeviceInfo(&source.header) != ERROR_SUCCESS ||
            std::wcscmp(source.viewGdiDeviceName, monitor.szDevice) != 0)
            continue;
        DISPLAYCONFIG_SDR_WHITE_LEVEL level{};
        level.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, sizeof(level), paths[i].targetInfo.adapterId,
                        paths[i].targetInfo.id};
        if (DisplayConfigGetDeviceInfo(&level.header) != ERROR_SUCCESS || level.SDRWhiteLevel == 0) return 0.0f;
        return sdr_white_nits_from_level(level.SDRWhiteLevel);
    }
    return 0.0f;
}

bool WindowPresenter::enable_capture() { return presenter_->enable_capture(); }

void WindowPresenter::set_abort(std::function<bool()> abort) { presenter_->set_abort(std::move(abort)); }

bool WindowPresenter::read_back(std::vector<std::uint8_t>& pixels, VkExtent2D* extent, VkFormat* format) {
    return presenter_->read_back(pixels, extent, format);
}

VkExtent2D WindowPresenter::extent() const { return presenter_->extent(); }
std::uint64_t WindowPresenter::presented() const { return presenter_->presented(); }

bool device_has_swapchain_colorspace(ID3D12Device* device) {
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    return d && d->state().info.swapchain_colorspace;
}

std::unique_ptr<WindowPresenter> create_window_presenter(ID3D12Device* device, HWND window) {
    // A title holds the Xbox-ABI proxy, not the layer's device: look behind it, as the helpers above do.
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    if (device && !d)
        BT_INFO("d3d12", "create_window_presenter: %p is neither the Xbox device proxy nor a device of "
                             "this layer; no presenter\n",
                     static_cast<void*>(device));
    if (!d || !window) return nullptr;
    const VulkanDeviceInfo& info = d->state().info;
    if (!info.presentation) {
        BT_INFO("d3d12", "the Vulkan device was created without presentation support\n");
        return nullptr;
    }
    const auto create_surface = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
        info.get_instance_proc(info.instance, "vkCreateWin32SurfaceKHR"));
    if (!create_surface) return nullptr;
    VkWin32SurfaceCreateInfoKHR surface_info{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    surface_info.hinstance = GetModuleHandleW(nullptr);
    surface_info.hwnd = window;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (create_surface(info.instance, &surface_info, nullptr, &surface) != VK_SUCCESS) return nullptr;
    // BOOTYTRAP_PRESENT_NO_TEAR=1 keeps the swapchain FIFO-only (ImmediateThresholdPercent then does nothing).
    // Read per presenter: xbox_present_test sets it between them.
    const bool tear_allowed = !sw::read(sw::PRESENT_NO_TEAR);
    auto presenter = std::make_unique<bootytrap::VulkanPresenter>(*d->state().context, info.get_instance_proc,
                                                                info.instance, info.physical, info.queue,
                                                                info.queue_family, surface,  // owns the surface
                                                                info.swapchain_maintenance1 && tear_allowed,
                                                                [window]() -> VkExtent2D {
                                                                    std::uint32_t w = 0, h = 0;
                                                                    if (window == rt::os::window::title_window() &&
                                                                        rt::os::window::client_size(w, h))
                                                                        return {w, h};
                                                                    RECT r{};  // a test's own window
                                                                    if (GetClientRect(window, &r)) {
                                                                        return {static_cast<uint32_t>(r.right - r.left),
                                                                                static_cast<uint32_t>(r.bottom - r.top)};
                                                                    }
                                                                    return {0, 0};
                                                                },
                                                                [create_surface, hinstance = GetModuleHandleW(nullptr),
                                                                 hwnd = window, instance = info.instance]() -> VkSurfaceKHR {
                                                                    // A lost surface (display gone) is remade for the
                                                                    // same window; VulkanSwapchain never retained the
                                                                    // hwnd, this callback does.
                                                                    VkWin32SurfaceCreateInfoKHR surface_info{
                                                                        VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
                                                                    surface_info.hinstance = hinstance;
                                                                    surface_info.hwnd = hwnd;
                                                                    VkSurfaceKHR made = VK_NULL_HANDLE;
                                                                    if (create_surface(instance, &surface_info, nullptr,
                                                                                       &made) != VK_SUCCESS)
                                                                        return VK_NULL_HANDLE;
                                                                    return made;
                                                                });
    if (!presenter->ok()) {
        BT_WARN("d3d12", "cannot present to this window from the device's queue family\n");
        return nullptr;
    }
    auto window_presenter = std::make_unique<WindowPresenter>(d->holder(), std::move(presenter));
    window_presenter->set_window(window);
    return window_presenter;
}

HRESULT register_samplers(ID3D12Device* device, std::span<const bootytrap::gfx10::SamplerWords> samplers) {
    if (!device) return E_INVALIDARG;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    if (!d) return E_INVALIDARG;
    bool all = true;
    for (const bootytrap::gfx10::SamplerWords& words : samplers) all = d->bind_sampler(words) && all;
    return all ? S_OK : E_FAIL;
}

HRESULT create_dxgi_factory(ID3D12Device* device, REFIID riid, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!device) return E_INVALIDARG;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    if (!d) return E_INVALIDARG;
    const auto& i = d->info();
    const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(i.get_instance_proc(i.instance, "vkGetDeviceProcAddr"));
    if (!gdpa) return E_FAIL;
    return rt::dxgi::create_factory(d->context(), i.get_instance_proc, i.instance, i.physical, gdpa, i.queue,
                                    i.queue_family, riid, out);
}

// Whether `resource` is a sparse image of this layer (a reserved 2D texture the driver tiles as D3D12 does).
bool sparse_texture(ID3D12Resource* resource) {
    Resource* r = resource ? Resource::from<Resource>(resource) : nullptr;
    return r && r->sparse_image();
}

// Binds `map` tiles of a sparse title texture to pool tiles and unbinds `unmap` tiles, on the staging queue, so a
// WriteToSubresource that follows fills them in order (docs/sparse_gpu_va.md section 6). False when the resource is
// not a sparse image or the pool cannot grow.
bool write_texture_regions(ID3D12Resource* resource, const TextureWrite* writes, std::size_t count) {
    Resource* r = resource ? Resource::from<Resource>(resource) : nullptr;
    return r && SUCCEEDED(r->write_regions(writes, count));
}

bool detile_texture_regions(ID3D12Resource* resource, const TextureDetile* detiles, std::size_t count) {
    Resource* r = resource ? Resource::from<Resource>(resource) : nullptr;
    return r && SUCCEEDED(r->detile_regions(detiles, count));
}
}  // namespace rt::d3d12
