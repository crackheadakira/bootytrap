// Views at console addresses, page pools, samplers, command signatures, committed and placed resources.
#include "d3d12/xs/proxy.h"
#include <cstdio>
#include <mutex>
#include <set>
#include <string>

namespace rt::d3d12_xs {
namespace xsd {
HRESULT proxy_create_resource(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap_properties,
                              D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                              D3D12_RESOURCE_STATES initial_state, const D3D12_CLEAR_VALUE* clear_value,
                              const IID* riid, void** out) {
    note_slot(76);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!xbox_desc) return E_POINTER;
    if (!riid) return E_POINTER;

    // The measured description is 56 bytes plus Xbox extension words; D3D12_RESOURCE_DESC is exactly 56 bytes.
    // The Xbox layout word is 0x101 (tiled) or 0x1 (row-major buffer), and is not a PC layout value. Committed
    // resources take ROW_MAJOR for buffers and UNKNOWN for everything else, so the word is ignored and replaced.
    D3D12_RESOURCE_DESC pc_desc = *xbox_desc;
    const auto xbox_layout = static_cast<std::uint32_t>(pc_desc.Layout);
    pc_desc.Layout = pc_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                                                         : D3D12_TEXTURE_LAYOUT_UNKNOWN;

    BT_INFO_FIRST(1, "d3d12_xs", "slot 76 resource: dimension=%d xbox layout=0x%x -> PC layout=0x%x\n",
                 static_cast<int>(pc_desc.Dimension), xbox_layout, static_cast<unsigned>(pc_desc.Layout));
    return self->real->CreateCommittedResource(heap_properties, heap_flags, &pc_desc, initial_state, clear_value,
                                               *riid, out);
}

// Title VA ranges made by slot 133 and the layer resource that stands for each (held: the title may release its
// reference, the range stays valid for views made from addresses in it).
struct PlacedRange {
    std::uint64_t base;
    std::uint64_t size;
    ID3D12Resource* resource;
};
std::mutex g_placed_ranges_mutex;
std::vector<PlacedRange> g_placed_ranges;

bool find_placed_range(std::uint64_t va, PlacedRange& out) {
    std::lock_guard lock(g_placed_ranges_mutex);
    for (const PlacedRange& r : g_placed_ranges) {
        if (va >= r.base && va - r.base < r.size) {
            out = r;
            return true;
        }
    }
    return false;
}

// Bytes per element of a buffer view: the stride for structured views, 4 for raw (R32_TYPELESS) views, else the
// format's size for the formats a typed buffer view commonly uses; 0 when unknown.
std::uint32_t buffer_view_element_size(const D3D12_SHADER_RESOURCE_VIEW_DESC& v) {
    if (v.Buffer.StructureByteStride) return v.Buffer.StructureByteStride;
    switch (v.Format) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32A32_SINT: return 16;
    case DXGI_FORMAT_R32G32B32_TYPELESS: case DXGI_FORMAT_R32G32B32_FLOAT: case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32_SINT: return 12;
    case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT: case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32_SINT: case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM: case DXGI_FORMAT_R16G16B16A16_UINT: case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R16G16B16A16_SINT: return 8;
    case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R8G8B8A8_SNORM: case DXGI_FORMAT_R8G8B8A8_SINT: case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16G16_UINT: case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R10G10B10A2_UINT: case DXGI_FORMAT_R11G11B10_FLOAT: return 4;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_UINT: case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_R8G8_UNORM: case DXGI_FORMAT_R8G8_UINT: return 2;
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_R8_UINT: case DXGI_FORMAT_R8_SINT: return 1;
    default: return 0;
    }
}

// Device slot 70: a shader-resource view of a buffer named by address, with no resource object (measured: the retail
// executable's wrapper at RVA 0x4ecc800, called from 0x5bdba67 and five other sites, passes RCX = a buffer
// D3D12_RESOURCE_DESC {BUFFER, width = stride * count}, RDX = a 0x40-byte view description that is a
// D3D12_SHADER_RESOURCE_VIEW_DESC (copied field by field by 0x4ecc890; format R32_TYPELESS, BUFFER, mapping 0x1688 at
// that site) followed at +0x28 by the buffer's GPU address, and R8 = the destination CPU descriptor handle).
// An address inside a slot-133 range is made a view of that range's resource, FirstElement moved by the offset; any
// other address gets a null view (logged), since the layer has no buffer there.
void proxy_buffer_view_at_address(DeviceProxy* self, const D3D12_RESOURCE_DESC* resource_desc,
                                  const std::uint8_t* view, std::uint64_t handle) {
    note_slot(70);
    if (!view || !handle) return;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    std::memcpy(&srv, view, sizeof(srv));
    std::uint64_t va = 0;
    std::memcpy(&va, view + 0x28, sizeof(va));
    static std::atomic<unsigned> logged{0};
    const bool log = logged.fetch_add(1, std::memory_order_relaxed) < 12;
    // An acceleration structure is a GPU VA with no resource: its view is written from the address (the null view
    // below would clear Location, which shares the union with Buffer.FirstElement)
    if (srv.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE) {
        if (va) srv.RaytracingAccelerationStructure.Location = va;
        BT_INFO_FIRST(4, "d3d12_xs", "slot 70 acceleration-structure view at 0x%llx\n",
                      static_cast<unsigned long long>(srv.RaytracingAccelerationStructure.Location));
        self->real->CreateShaderResourceView(nullptr, &srv, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
        return;
    }
    if (srv.ViewDimension != D3D12_SRV_DIMENSION_BUFFER && resource_desc && va &&
        texture_view_at_address(self, *resource_desc, srv, va, handle))
        return;
    PlacedRange range{};
    const std::uint32_t element = buffer_view_element_size(srv);
    if (srv.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && va && find_placed_range(va, range) && element &&
        (va - range.base) % element == 0) {
        srv.Buffer.FirstElement += (va - range.base) / element;
        self->real->CreateShaderResourceView(range.resource, &srv, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
        if (log)
            BT_INFO("d3d12_xs", "slot 70 buffer view at 0x%llx (+0x%llx in a slot-133 range), format "
                         "%u, %u elements of %u bytes\n", static_cast<unsigned long long>(va),
                         static_cast<unsigned long long>(va - range.base), static_cast<unsigned>(srv.Format),
                         srv.Buffer.NumElements, element);
        return;
    }
    // A buffer view of memory no placed resource covers (stream pool pages slot 31 maps, upload memory): the console
    // views any GPU VA, so the V# is written from the VA itself, as slot 71's UAVs are
    if (srv.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && va) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = srv.Format;
        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uav.Buffer.FirstElement = srv.Buffer.FirstElement;
        uav.Buffer.NumElements = srv.Buffer.NumElements;
        uav.Buffer.StructureByteStride = srv.Buffer.StructureByteStride;
        uav.Buffer.Flags = (srv.Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) ? D3D12_BUFFER_UAV_FLAG_RAW
                                                                          : D3D12_BUFFER_UAV_FLAG_NONE;
        const bool written = d3d12::write_buffer_uav_at(uav, va, resource_desc ? resource_desc->Width : 0,
                                                        D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
        static std::atomic<std::uint64_t> at_va{0}, refused{0};
        const std::uint64_t n = (written ? at_va : refused).fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n & (n - 1)) == 0)
            BT_INFO("d3d12_xs", "slot 70 buffer views outside the placed resources: %llu written from the VA, %llu "
                    "refused (this one 0x%llx, format %u, %u elements, stride %u -> %s)\n",
                    (unsigned long long)at_va.load(), (unsigned long long)refused.load(), (unsigned long long)va,
                    unsigned(srv.Format), srv.Buffer.NumElements, srv.Buffer.StructureByteStride,
                    written ? "written" : "refused");
        if (written) return;
    }
    // Not a buffer the layer has: a null view of the same kind keeps the slot defined.
    D3D12_SHADER_RESOURCE_VIEW_DESC null_desc = srv;
    null_desc.Buffer.FirstElement = 0;
    if (null_desc.Format == DXGI_FORMAT_UNKNOWN && !null_desc.Buffer.StructureByteStride)
        null_desc.Format = DXGI_FORMAT_R32_UINT;
    self->real->CreateShaderResourceView(nullptr, &null_desc, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
    if (log)
        BT_INFO("d3d12_xs", "slot 70 view at 0x%llx (dimension %u, format %u, width %llu): not in a "
                     "slot-133 range, null view written\n", static_cast<unsigned long long>(va),
                     static_cast<unsigned>(srv.ViewDimension), static_cast<unsigned>(srv.Format),
                     resource_desc ? static_cast<unsigned long long>(resource_desc->Width) : 0ull);
}

// Device slot 74: (base VA, page count, out). Measured at the retail executable's RVA 0x1e6c2bb: the title allocates
// 99,776 physical pages (XMemAllocatePhysicalPages attributes 0x380), reserves a large-page range for them
// (XMemVirtualAlloc 0x20402000), maps them (XMemMapPhysicalPages) and passes the range here with the page count and a
// global that nothing else reads; a failure stops the title (int3 at 0x1e6c2c5).
// ASSUMPTION: it registers the mapped range as a pool the GPU may take pages from (as a page pool for tiled
// resources). The pages are already mapped on the host, so the range is recorded and an opaque 8-byte cookie (the
// base address) is written. Unmeasured: what the console writes there and the page size of the count.
struct PagePool {
    std::uint64_t va;
    std::uint64_t pages;
};
std::mutex g_page_pools_mutex;
std::vector<PagePool> g_page_pools;

HRESULT proxy_register_page_pool(DeviceProxy* /*self*/, std::uint64_t va, std::uint64_t pages, std::uint64_t* out) {
    note_slot(74);
    if (!va || !pages) return E_INVALIDARG;
    {
        std::lock_guard lock(g_page_pools_mutex);
        g_page_pools.push_back({va, pages});
    }
    if (out) *out = va;
    {
        std::lock_guard lock(g_gpu_pages_mutex);
        g_gpu_unbound_ranges.push_back({va, va + pages * 0x10000});
        if (g_gpu_pages_listening)  // in case a flush took the pool's mapping before this call
            for (std::uint64_t page = 0; page < pages; ++page) g_gpu_view_events.push_back({va + page * 0x10000, nullptr, 0});
    }
    BT_INFO("d3d12_xs", "slot 74 page pool at 0x%llx, %llu pages, recorded\n",
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(pages));
    return S_OK;
}

// Device slot 61: CreateSamplerX (desc, CPU descriptor handle) with a D3D12XBOX_SAMPLER_DESC (GDK d3d12_xs.h). The
// retail title fills its first 0x54 bytes (RVA 0x12b96b0, called through 0x12b9800), through BorderColor:
//   +0x00 Flags, +0x04 FilterMag, +0x08 FilterMin (D3D12XBOX_TEXTURE_XY_FILTER: 0 point, 1 bilinear, 2 aniso point,
//   3 aniso bilinear), +0x0c FilterMip (0 none, 1 point, 2 linear), +0x10 FilterZ, +0x14 FilterMode (0 lerp, 1 min,
//   2 max), +0x18/+0x1c/+0x20 AddressU/V/W (1..5 as on the PC, 6 HALF_BORDER, 7 MIRROR_ONCE_BORDER,
//   8 MIRROR_ONCE_HALF_BORDER), +0x24 MinLOD, +0x28 MaxLOD, +0x2c MipLODBias, +0x30 MipLODBiasSecondary,
//   +0x34 MaxAnisotropy, +0x38 AnisotropyBias, +0x3c AnisotropyThreshold, +0x40 ComparisonFunc, +0x44 BorderColor.
// Read before 12-04 as 1 = point, 2 = linear and +0x14 as a reduction with 1 = comparison: every bilinear sampler was
// point-filtered (the blocky skin masks and hair, sp603) and comparison samplers compared with NEVER.
// A comparison sampler has no flag of its own here: it is one whose ComparisonFunc is not NEVER.
HRESULT proxy_create_sampler_x(DeviceProxy* self, const std::uint8_t* x, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    note_slot(61);
    if (!x || !handle.ptr) return E_INVALIDARG;
    auto u32 = [&](std::size_t o) { std::uint32_t v; std::memcpy(&v, x + o, 4); return v; };
    auto f32 = [&](std::size_t o) { float v; std::memcpy(&v, x + o, 4); return v; };
    const std::uint32_t mag = u32(0x04), min = u32(0x08), mip = u32(0x0c), mode = u32(0x14), cmp = u32(0x40);
    auto xy = [](std::uint32_t v) { return v & 1 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT; };
    auto address = [](std::uint32_t v) {
        return v >= 1 && v <= 8 ? static_cast<D3D12_TEXTURE_ADDRESS_MODE>(v) : D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    };
    D3D12_SAMPLER_DESC desc{};
    desc.ComparisonFunc = cmp >= 1 && cmp <= 8 ? static_cast<D3D12_COMPARISON_FUNC>(cmp) : D3D12_COMPARISON_FUNC_NEVER;
    const D3D12_FILTER_REDUCTION_TYPE reduction =
        mode == 1   ? D3D12_FILTER_REDUCTION_TYPE_MINIMUM
        : mode == 2 ? D3D12_FILTER_REDUCTION_TYPE_MAXIMUM
        : desc.ComparisonFunc != D3D12_COMPARISON_FUNC_NEVER ? D3D12_FILTER_REDUCTION_TYPE_COMPARISON
                                                             : D3D12_FILTER_REDUCTION_TYPE_STANDARD;
    desc.MaxAnisotropy = std::clamp<UINT>(u32(0x34), 1, 16);
    const bool aniso = (mag >= 2 || min >= 2) && desc.MaxAnisotropy > 1;
    desc.Filter = aniso ? D3D12_ENCODE_ANISOTROPIC_FILTER(reduction)
                        : D3D12_ENCODE_BASIC_FILTER(xy(min), xy(mag),
                                                    mip == 2 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT,
                                                    reduction);
    desc.AddressU = address(u32(0x18));
    desc.AddressV = address(u32(0x1c));
    desc.AddressW = address(u32(0x20));
    desc.MipLODBias = std::isfinite(f32(0x2c)) ? std::clamp(f32(0x2c), -16.0f, 15.99f) : 0.0f;
    for (int i = 0; i < 4; ++i) desc.BorderColor[i] = f32(0x44 + 4 * i);
    desc.MinLOD = std::isfinite(f32(0x24)) ? f32(0x24) : 0.0f;
    desc.MaxLOD = std::isnan(f32(0x28)) ? D3D12_FLOAT32_MAX : f32(0x28);
    if (mip == 0) desc.MaxLOD = desc.MinLOD;  // FilterMip NONE: the base level only
    if (desc.MaxLOD < desc.MinLOD) desc.MaxLOD = desc.MinLOD;
    self->real->CreateSampler(&desc, handle);
    // DEBUG: each distinct description once (up to 64), to check the decode against what the title asks for
    static std::mutex seen_mutex;
    static std::set<std::string> seen;
    char line[320];
    std::snprintf(line, sizeof(line), "flags 0x%x mag %u min %u mip %u z %u mode %u address %u/%u/%u lod %g..%g bias %g "
                  "aniso %u cmp %u border %g %g %g %g -> filter 0x%x", u32(0x00), mag, min, mip, u32(0x10), mode,
                  u32(0x18), u32(0x1c), u32(0x20), f32(0x24), f32(0x28), f32(0x2c), u32(0x34), cmp, f32(0x44),
                  f32(0x48), f32(0x4c), f32(0x50), static_cast<unsigned>(desc.Filter));
    std::lock_guard lock(seen_mutex);
    if (seen.size() < 64 && seen.insert(line).second) BT_INFO("d3d12_xs", "slot 61 sampler: %s\n", line);
    return S_OK;
}

// Device slot 41: CreateCommandSignature (desc, root signature, riid, out), as on the PC. The retail renderer's init
// (RVA 0x2479430) makes five: DRAW (stride 16), DRAW_INDEXED (20), an argument of type 0x69 (stride 12), DISPATCH
// (12) and DISPATCH_MESH (12), and stops at the first failure. Type 0x69 is not a PC type.
// ASSUMPTION: type 0x69 is a console dispatch whose 12 argument bytes are a D3D12_DISPATCH_ARGUMENTS (its stride is
// exactly that); it is created as DISPATCH. Not measured against a command list that executes it.
constexpr UINT kXboxIndirectDispatch69 = 0x69;

HRESULT proxy_create_command_signature(DeviceProxy* self, const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                       ID3D12RootSignature* root, const IID* riid, void** out) {
    note_slot(41);
    if (!desc || !riid) return E_INVALIDARG;
    std::vector<D3D12_INDIRECT_ARGUMENT_DESC> args;
    if (desc->pArgumentDescs && desc->NumArgumentDescs <= 64)
        args.assign(desc->pArgumentDescs, desc->pArgumentDescs + desc->NumArgumentDescs);
    std::string types;
    for (auto& arg : args) {
        if (!types.empty()) types += ",";
        types += std::to_string(static_cast<unsigned>(arg.Type));
        if (static_cast<UINT>(arg.Type) == kXboxIndirectDispatch69) arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    }
    D3D12_COMMAND_SIGNATURE_DESC pc = *desc;
    pc.pArgumentDescs = args.empty() ? desc->pArgumentDescs : args.data();
    const HRESULT hr = self->real->CreateCommandSignature(&pc, root, *riid, out);
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16 || FAILED(hr))
        BT_INFO("d3d12_xs", "slot 41 CreateCommandSignature: stride %u types [%s] -> 0x%08lx %p\n",
                     desc->ByteStride, types.c_str(), static_cast<unsigned long>(hr), out ? *out : nullptr);
    return hr;
}

// Device slot 127: CreateCommittedResource3 with the console's argument order (measured: the retail executable's
// RVA 0x193e1b4: RDX = D3D12_HEAP_PROPERTIES {DEFAULT, 0, 0, 1, 1}, R8 = heap flags 8, R9 = the resource description,
// then on the stack the initial barrier layout (0 or 0x1c), a D3D12_CLEAR_VALUE, null, 0, null, IID_ID3D12Resource and
// the out pointer: ten arguments, as ID3D12Device10::CreateCommittedResource3). The description is the console's
// 56-byte one (as slot 76's), copied into a D3D12_RESOURCE_DESC1 with no sampler-feedback region and the layout word
// made ROW_MAJOR for buffers and UNKNOWN otherwise; Xbox resource flag bits above the PC ones are dropped.
std::atomic<PlacedAtVaHandler> g_placed_at_va{nullptr};
std::atomic<TitleVaHandler> g_title_va{nullptr};

HRESULT proxy_create_committed_resource3(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap,
                                         std::uint32_t heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                                         std::uint32_t layout, const D3D12_CLEAR_VALUE* clear, std::uint64_t session,
                                         std::uint32_t castable_count, const DXGI_FORMAT* castable, const IID* riid,
                                         void** out) {
    note_slot(127);
    if (!out || !xbox_desc || !riid || !heap) return E_POINTER;
    *out = nullptr;
    D3D12_RESOURCE_DESC1 desc{};
    std::memcpy(&desc, xbox_desc, sizeof(D3D12_RESOURCE_DESC));
    const auto xbox_layout = static_cast<std::uint32_t>(desc.Layout);
    desc.Layout = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                                                     : D3D12_TEXTURE_LAYOUT_UNKNOWN;
    const auto xbox_flags = static_cast<std::uint32_t>(desc.Flags);
    desc.Flags = pc_resource_flags(xbox_flags);
    // A texture's memory on the console is the block the title's XMemAlloc hook hands out (below), and the title uses
    // that address: GetGPUVirtualAddress is a CPU pointer to it there. One the GPU only reads is made at the block the
    // way device slot 133 makes a texture at a title address (filled from the block's bytes whenever the title writes
    // them); one the GPU writes is made as before and only reports the block as its address.
    constexpr std::uint32_t kGpuWritten = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const bool texture = desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
    const auto title_alloc = g_title_xmem_alloc.load(std::memory_order_acquire);
    const auto account = [&]() -> void* {
        if (!title_alloc) return nullptr;
        D3D12_RESOURCE_DESC pc{};
        std::memcpy(&pc, &desc, sizeof(pc));
        UINT64 size = console_render_target_size(pc);
        // DEBUG, uncommitted: BOOTYTRAP_ACCOUNT_DOUBLE=1 takes twice the PC size and 64 KiB more (render targets keep
        // their console size: the title's budget check counts them), to test whether the title writes a texture's
        // console layout past a block sized by the PC (the heap assert at game+0x187fb).
        const bool doubled = sw::get(sw::ACCOUNT_DOUBLE);
        if (!size) {
            size = self->real->GetResourceAllocationInfo(0, 1, &pc).SizeInBytes;
            if (doubled && size != ~0ull) size = size * 2 + 0x10000;
        }
        if (size == ~0ull) return nullptr;
        size = (size + 0xffff) & ~UINT64{0xffff};
        void* const block = title_alloc(static_cast<std::size_t>(size), (std::uint64_t{0x80} << 16) | 0x8000);
        BT_DEBUG_FIRST(8, "d3d12_xs", "slot 127 accounted %llu bytes through the title's XMemAlloc "
                     "hook -> %p\n", static_cast<unsigned long long>(size), block);
        return block;
    };
    const PlacedAtVaHandler placed = g_placed_at_va.load(std::memory_order_acquire);
    if (texture && placed && title_alloc && !(static_cast<std::uint32_t>(desc.Flags) & kGpuWritten)) {
        if (void* const block = account()) {
            D3D12_RESOURCE_DESC pc{};
            std::memcpy(&pc, &desc, sizeof(pc));
            const HRESULT at = placed(self->real, block, pc, *riid, out);
            if (SUCCEEDED(at) && *out) {
                track_title_texture(reinterpret_cast<std::uint64_t>(block), pc, static_cast<ID3D12Resource*>(*out));
                return at;
            }
        }
    }
    ID3D12Device10* device10 = nullptr;
    if (FAILED(self->real->QueryInterface(IID_PPV_ARGS(&device10))) || !device10) return E_NOTIMPL;
    HRESULT hr = device10->CreateCommittedResource3(heap, static_cast<D3D12_HEAP_FLAGS>(heap_flags), &desc,
                                                    static_cast<D3D12_BARRIER_LAYOUT>(layout), clear,
                                                    reinterpret_cast<ID3D12ProtectedResourceSession*>(session),
                                                    castable_count, castable, *riid, out);
    if (FAILED(hr) && layout != 0) {
        // A layout the PC refuses for this resource: start it in COMMON rather than stop the title.
        hr = device10->CreateCommittedResource3(heap, static_cast<D3D12_HEAP_FLAGS>(heap_flags), &desc,
                                                D3D12_BARRIER_LAYOUT_COMMON, clear,
                                                reinterpret_cast<ID3D12ProtectedResourceSession*>(session),
                                                castable_count, castable, *riid, out);
    }
    // On the console the runtime takes a committed resource's memory from XMemAlloc with allocator id 0x80 and the
    // memory bits 0x8000 (bits 14..15), and the retail title hooks that to sub-allocate its first full-screen targets
    // from a fixed budget, asserting when more than 2 MiB is left (hook at RVA 0x56a2a60, registered at 0x247ad64, check
    // at 0x247af25). The layer's resource has its own memory, so the hook is called for the accounting only, with the
    // console's size (d3d12_xs_alloc_size.h; the PC size when that rule does not apply), and the block is not used.
    // ASSUMPTION: attribute bits other than the id and 0x8000 are unknown and passed as 0.
    if (SUCCEEDED(hr)) {
        void* const block = account();
        if (block && texture && *out) {
            if (const TitleVaHandler set_va = g_title_va.load(std::memory_order_acquire))
                set_va(static_cast<ID3D12Resource*>(*out), reinterpret_cast<std::uint64_t>(block));
            register_gpu_texture(reinterpret_cast<std::uint64_t>(block), static_cast<ID3D12Resource*>(*out));
        }
    }
    device10->Release();
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8 || FAILED(hr)) {
        BT_DEBUG("d3d12_xs", "slot 127 CreateCommittedResource3: heap %d flags 0x%x dimension %d %llux%ux%u "
                     "format %u mips %u xbox layout 0x%x xbox flags 0x%x barrier layout 0x%x -> 0x%08lx\n",
                     static_cast<int>(heap->Type), heap_flags, static_cast<int>(desc.Dimension),
                     static_cast<unsigned long long>(desc.Width), desc.Height, static_cast<unsigned>(desc.DepthOrArraySize),
                     static_cast<unsigned>(desc.Format), static_cast<unsigned>(desc.MipLevels), xbox_layout, xbox_flags,
                     layout, static_cast<unsigned long>(hr));
    }
    return hr;
}

// Device methods that return a struct larger than 8 bytes (slot 25 GetResourceAllocationInfo, 16 bytes; slot 26
// GetCustomHeapProperties, 20 bytes). The PC/MSVC member-function ABI passes `this` in RCX and the hidden return
// pointer in RDX. The Xbox headers declare the methods as free functions with an explicit `This`, so the title passes
// the return pointer in RCX and `this` in RDX, then the method's arguments from R8 (measured: the retail executable's
// slot 26 calls at RVAs 0x247870d and 0x2478731 load RCX = a stack buffer, RDX = the device, R8 = 1 (node mask),
// R9 = 1 or 2 (heap type), the heap-handle thunk's RAX return is the same ABI for 8-byte structs). Which register
// holds the proxy tells the two apart: its first word is the proxy vtable. Returns the device and the return pointer
// and shifts the method's arguments into `args` (PC order), or null when neither register is a device proxy.
DeviceProxy* struct_return_call(DeviceProxy* rcx, std::uint64_t rdx, const std::uint64_t (&words)[4], void** ret,
                                std::uint64_t (&args)[3], bool& xbox_order) {
    void** const vtable = get_vtable();
    if (rcx && *reinterpret_cast<void***>(rcx) == vtable) {  // PC order: this, ret, a2, a3, a4
        *ret = reinterpret_cast<void*>(rdx);
        args[0] = words[0];
        args[1] = words[1];
        args[2] = words[2];
        xbox_order = false;
        return rcx;
    }
    auto* const device = reinterpret_cast<DeviceProxy*>(rdx);
    if (device && *reinterpret_cast<void***>(device) == vtable) {  // Xbox order: ret, this, a2, a3, a4
        *ret = rcx;
        args[0] = words[0];
        args[1] = words[1];
        args[2] = words[2];
        xbox_order = true;
        return device;
    }
    return nullptr;
}

void note_struct_return_order(unsigned slot, bool xbox_order) {
    static std::atomic<bool> logged[2][2];
    const unsigned which = slot == 25 ? 0 : 1;
    if (!logged[which][xbox_order ? 1 : 0].exchange(true, std::memory_order_relaxed)) {
        BT_INFO("d3d12_xs", "device slot %u called in %s struct-return order\n", slot,
                     xbox_order ? "the Xbox (RCX = return, RDX = this)" : "the PC (RCX = this, RDX = return)");
    }
}

// Device slot 133 is the console's CreatePlacedResourceX: (va, desc, state, clear, riid, out), measured on the retail
// executable (docs/retail_boot_chain.md, section 3.4). `va` is the start of a physical-page range the title has just
// mapped, `desc` a 56-byte description with Xbox bits above the PC resource flags and an Xbox layout word, and
// `state` is 0xFFFFFFFF, which is no PC state. The resource is a buffer on those pages, made by the handler the
// device behind the proxy registered (set_placed_at_va_handler), with the PC flags kept and the layout made
// ROW_MAJOR, as slot 76 does.

HRESULT proxy_create_placed_resource_x(DeviceProxy* self, void* va, const D3D12_RESOURCE_DESC* xbox_desc,
                                       std::uint32_t state, const IID* riid, void** out) {
    note_slot(133);
    if (out) *out = nullptr;
    // Without a handler (a PC device behind the proxy, or none registered) the slot refuses like any slot past the
    // PC vtable, whatever its arguments.
    const PlacedAtVaHandler handler = g_placed_at_va.load(std::memory_order_acquire);
    if (!handler) return E_NOTIMPL;
    if (!out || !xbox_desc || !riid) return E_POINTER;
    D3D12_RESOURCE_DESC pc_desc = *xbox_desc;
    const auto xbox_flags = static_cast<std::uint32_t>(pc_desc.Flags);
    pc_desc.Flags = pc_resource_flags(xbox_flags);
    if (pc_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) pc_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    BT_INFO_FIRST(1, "d3d12_xs", "slot 133 CreatePlacedResourceX: va=%p dimension=%d width=%llu xbox flags=0x%x "
                 "state=0x%x -> a buffer on the title's pages\n",
                 va, static_cast<int>(pc_desc.Dimension), static_cast<unsigned long long>(pc_desc.Width),
                 xbox_flags, state);
    if (pc_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
        SUCCEEDED(create_in_place_title_texture(self->real, pc_desc, reinterpret_cast<std::uint64_t>(va), *riid, out)) &&
        *out) {
        track_title_texture(reinterpret_cast<std::uint64_t>(va), pc_desc, static_cast<ID3D12Resource*>(*out), true);
        return S_OK;
    }
    if (pc_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
        SUCCEEDED(create_sparse_title_texture(self->real, pc_desc, reinterpret_cast<std::uint64_t>(va), *riid, out)) && *out) {
        track_title_texture(reinterpret_cast<std::uint64_t>(va), pc_desc, static_cast<ID3D12Resource*>(*out));
        return S_OK;
    }
    const HRESULT hr = handler(self->real, va, pc_desc, *riid, out);
    if (FAILED(hr)) {
        BT_WARN_FIRST(8, "d3d12_xs", "slot 133 failed 0x%08lx: va=%p dimension %d %llux%ux%u mips %u format %u "
                     "samples %u xbox layout 0x%x xbox flags 0x%x\n",
                     static_cast<unsigned long>(hr), va, static_cast<int>(pc_desc.Dimension),
                     static_cast<unsigned long long>(pc_desc.Width), pc_desc.Height,
                     static_cast<unsigned>(pc_desc.DepthOrArraySize), static_cast<unsigned>(pc_desc.MipLevels),
                     static_cast<unsigned>(pc_desc.Format), pc_desc.SampleDesc.Count,
                     static_cast<unsigned>(xbox_desc->Layout), xbox_flags);
    }
    // A texture the GPU only reads is filled from the title's bytes now and whenever they change (TitleTexture):
    // movie frames, streamed textures and glyph atlases the title writes itself.
    constexpr std::uint32_t kGpuWritten = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (SUCCEEDED(hr) && *out && pc_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        if (static_cast<std::uint32_t>(pc_desc.Flags) & kGpuWritten)
            register_gpu_texture(reinterpret_cast<std::uint64_t>(va), static_cast<ID3D12Resource*>(*out));
        else
            track_title_texture(reinterpret_cast<std::uint64_t>(va), pc_desc, static_cast<ID3D12Resource*>(*out));
    }
    // Slot 70 makes buffer views from addresses in this range (proxy_buffer_view_at_address).
    if (SUCCEEDED(hr) && *out && pc_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        auto* const resource = static_cast<ID3D12Resource*>(*out);  // riid is IID_ID3D12Resource
        resource->AddRef();
        std::lock_guard lock(g_placed_ranges_mutex);
        g_placed_ranges.push_back({reinterpret_cast<std::uint64_t>(va), pc_desc.Width, resource});
    }
    return hr;
}
}  // namespace xsd
}  // namespace rt::d3d12_xs
