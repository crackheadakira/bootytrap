// xg_xs.dll: the console's texture layout library (XGCreateTextureComputer, XGSuggestSwizzleMode).
//
// What the retail executable (1.0.2.1) shows, measured from its call sites:
//   * The description it passes is a D3D12_RESOURCE_DESC (0x38 bytes) built at RVA 0x4ecc7f0: Dimension (2 = 1D,
//     3 = 2D, 4 = 3D), Alignment 0, Width, Height, DepthOrArraySize, MipLevels, DXGI format, SampleDesc, Layout (+0x2c,
//     filled by XGSuggestSwizzleMode(desc, 0, &desc.Layout) or set to 0x100 | mode by the title) and Flags (+0x30).
//   * XGCreateTextureComputer(desc, &computer) returns an object whose table the title calls at
//     +0x08 (Release, after every use), +0x10 (GetResourceLayout(layout*), RVA 0x979c9f and 0x5121a84),
//     +0x40 (CopyIntoSubresource(base, plane, subresource, linear data, row pitch, slice pitch), RVA 0x16f71fb) and
//     +0x50 (the arguments of ID3D12Device::GetResourceTiling, RVA 0x344283, only for reserved resources), and
//     +0x30 (GetTexelElementOffsetBytes, when the streamer places textures; first seen in sp18).
//   * The layout it reads: a 0x18-byte header, then up to four planes of 0x6c8 bytes (copied whole at RVA 0x5121aa9),
//     each a 0x38-byte header and fifteen 0x70-byte mip records; the title reads a mip's +0x00 (size), +0x10 (2D
//     slice size) and +0x1c (row pitch) (RVA 0x979ca5).
//
// What this is: a LINEAR layout. Every resource this runtime makes is read back by this runtime's own D3D12 layer, so
// the layout only has to agree with itself; XGSuggestSwizzleMode suggests mode 0 (0x100 | SW_LINEAR) to say so.
// Rows are padded to 256 bytes and subresources to 512 (D3D12's placed-footprint rules), mips follow each other and
// a mip holds all its array slices. ASSUMPTION: the field names of the 0x38-byte plane header and of the mip record
// past +0x1c follow the Xbox One XDK's XG_PLANE_LAYOUT / XG_MIPLEVEL_LAYOUT order; the title is not seen reading them.
// Methods the title is not seen calling log their slot and return E_NOTIMPL. GetResourceTiling, the sizes and
// GetTexelElementOffsetBytes of a texture whose layout word names a console tile mode answer in the console's tiled
// layout instead: the title streams those textures' bytes in it and reads their texels on the CPU from it.
#include "os/win32_types.h"
#include <d3d12.h>

#include <algorithm>
#include <cstddef>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <span>
#include <vector>

#include "core/shims.h"
#include "d3d12/xs/gfx10_tiling.h"
#include "core/log.h"

namespace rt::xg {
// The console's 64 KiB tiles of a texture as its GetResourceTiling reports them: one slice's compact mip chain
// (console_layout: the mip tail first, at tile 0, then the standard mips from the smallest), the slices after it.
struct ConsoleTiles {
    std::uint32_t mips = 0, standard_mips = 0, slices = 0, total = 0;
    std::uint32_t width[15] = {}, height[15] = {};       // standard mips' size in tiles
    std::uint32_t start[15] = {}, slice_stride[15] = {};  // their first tile, and from one slice to the next
    std::uint32_t tail_stride = 0;                        // tiles from one slice's tail to the next one's
};
bool console_tiles(const D3D12_RESOURCE_DESC& desc, ConsoleTiles& out);
std::uint64_t tiled_size(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle);
// As d3d12/xs/internal.h declares it
struct GpuDetile {
    std::uint64_t offset = 0;
    std::uint32_t width = 0, height = 0, origin_x = 0, origin_y = 0, tiles_x = 0, log_bytes = 0;
    bool four_k = false;
    bool linear = false;
};
// A texel rectangle of one detiled page (detile_page), in elements: `offset` into its storage, `row_pitch` bytes.
struct PageRect {
    std::uint32_t mip, x, y, width, height;
    std::size_t offset;
    std::uint32_t row_pitch;
};
bool detile_page(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t page, const std::uint8_t* bytes,
                 std::vector<PageRect>& rects, std::vector<std::uint8_t>& storage, bool& tail, std::uint32_t& mip,
                 std::uint32_t& tile_x, std::uint32_t& tile_y);
// Element (x, y) of mip `mip` and array slice or depth `z` of a texture in the console layout of `swizzle`: its byte
// offset, and the texture's extent there (`mips`, the mip's `width`/`height` in elements, `depth` slices). False with
// the extent filled when the element is outside it; false with `mips` 0 when there is no console layout here.
struct ElementExtent {
    std::uint32_t mips = 0, width = 0, height = 0, depth = 0;
};
bool console_element_offset(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t mip, std::uint32_t x,
                            std::uint32_t y, std::uint32_t z, std::uint64_t& offset, ElementExtent& extent);
}  // namespace rt::xg

namespace {

struct FormatShape {
    std::uint32_t block_bytes;  // bytes per element (a pixel, or a 4x4 block)
    std::uint32_t block_dim;    // 1, or 4 for block-compressed formats
};

FormatShape format_shape(std::uint32_t f) {
    if (f >= 1 && f <= 4) return {16, 1};
    if (f >= 5 && f <= 8) return {12, 1};
    if (f >= 9 && f <= 22) return {8, 1};
    if (f >= 23 && f <= 47) return {4, 1};
    if (f >= 48 && f <= 59) return {2, 1};
    if (f >= 60 && f <= 66) return {1, 1};
    if (f >= 67 && f <= 69) return {4, 1};
    if ((f >= 70 && f <= 72) || (f >= 79 && f <= 81)) return {8, 4};             // BC1, BC4
    if ((f >= 73 && f <= 78) || (f >= 82 && f <= 84) || (f >= 94 && f <= 99)) return {16, 4};  // BC2/3/5/6H/7
    if (f == 85 || f == 86 || f == 115) return {2, 1};
    if (f >= 87 && f <= 93) return {4, 1};
    return {4, 1};
}

constexpr std::uint64_t kRowAlign = 256;          // D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
constexpr std::uint64_t kSubresourceAlign = 512;  // D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT
constexpr std::uint64_t kResourceAlign = 64 * 1024;
constexpr std::uint32_t kMaxMips = 15;

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

#pragma pack(push, 1)
struct MipRecord {  // 0x70 bytes
    std::uint64_t size_bytes;          // +0x00 (all slices)
    std::uint64_t offset_bytes;        // +0x08
    std::uint64_t slice2d_size_bytes;  // +0x10
    std::uint32_t pitch_pixels;        // +0x18
    std::uint32_t pitch_bytes;         // +0x1c
    std::uint32_t alignment_bytes;     // +0x20
    std::uint32_t padded_width;        // +0x24
    std::uint32_t padded_height;       // +0x28
    std::uint32_t padded_depth;        // +0x2c
    std::uint32_t width_elements;      // +0x30
    std::uint32_t height_elements;     // +0x34
    std::uint32_t depth_or_array;      // +0x38
    std::uint32_t sample_count;        // +0x3c
    std::uint32_t tile_mode;           // +0x40
    std::uint8_t rest[0x70 - 0x44];
};
struct PlaneLayout {  // 0x6c8 bytes
    std::uint32_t usage;                 // +0x00
    std::uint32_t pad0;
    std::uint64_t size_bytes;            // +0x08
    std::uint64_t base_offset_bytes;     // +0x10
    std::uint64_t base_alignment_bytes;  // +0x18
    std::uint32_t bytes_per_element;     // +0x20
    std::uint8_t rest[0x38 - 0x24];
    MipRecord mip[kMaxMips];
};
struct ResourceLayout {  // what GetResourceLayout writes: 0x18 + 4 planes (+ a dimension word)
    std::uint64_t size_bytes;
    std::uint64_t base_alignment_bytes;
    std::uint32_t mip_levels;
    std::uint32_t planes;
    PlaneLayout plane[4];
    std::uint32_t dimension;
};
#pragma pack(pop)
static_assert(sizeof(MipRecord) == 0x70);
static_assert(sizeof(PlaneLayout) == 0x6c8);
static_assert(offsetof(ResourceLayout, plane) == 0x18);

struct Computer;
using Slot = std::uintptr_t (*)(Computer*, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                std::uintptr_t, std::uintptr_t);

struct Computer {
    void* const* vtable;
    std::atomic<std::int32_t> refs{1};
    D3D12_RESOURCE_DESC desc{};
    ResourceLayout layout{};
    std::uint32_t array_slices = 1;  // slices that are subresources (1 for 3D)
};

void build_layout(Computer& c) {
    const D3D12_RESOURCE_DESC& d = c.desc;
    const FormatShape shape = format_shape(static_cast<std::uint32_t>(d.Format));
    std::uint32_t mips = d.MipLevels;
    const std::uint64_t largest = std::max<std::uint64_t>({d.Width, d.Height, d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? d.DepthOrArraySize : 1u});
    std::uint32_t full = 1;
    while ((largest >> full) > 0) ++full;
    if (!mips || mips > full) mips = full;
    mips = std::min(mips, kMaxMips);
    const bool is3d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    c.array_slices = is3d ? 1u : std::max<std::uint32_t>(d.DepthOrArraySize, 1);
    ResourceLayout& L = c.layout;
    L = {};
    L.mip_levels = mips;
    L.planes = 1;
    L.base_alignment_bytes = kResourceAlign;
    L.dimension = static_cast<std::uint32_t>(d.Dimension);
    PlaneLayout& P = L.plane[0];
    P.base_alignment_bytes = kResourceAlign;
    P.bytes_per_element = shape.block_bytes;
    const std::uint32_t samples = std::max<std::uint32_t>(d.SampleDesc.Count, 1);
    std::uint64_t offset = 0;
    for (std::uint32_t m = 0; m < mips; ++m) {
        const std::uint64_t w = std::max<std::uint64_t>(d.Width >> m, 1);
        const std::uint32_t h = std::max<std::uint32_t>(d.Height >> m, 1);
        const std::uint32_t z = is3d ? std::max<std::uint32_t>(d.DepthOrArraySize >> m, 1) : c.array_slices;
        const std::uint32_t we = static_cast<std::uint32_t>((w + shape.block_dim - 1) / shape.block_dim);
        const std::uint32_t he = (h + shape.block_dim - 1) / shape.block_dim;
        const std::uint64_t pitch = align_up(std::uint64_t{we} * shape.block_bytes * samples, kRowAlign);
        const std::uint64_t slice = align_up(pitch * he, kSubresourceAlign);
        MipRecord& r = P.mip[m];
        r.offset_bytes = offset;
        r.slice2d_size_bytes = slice;
        r.size_bytes = slice * z;
        r.pitch_bytes = static_cast<std::uint32_t>(pitch);
        r.pitch_pixels = static_cast<std::uint32_t>(pitch / shape.block_bytes / samples * shape.block_dim);
        r.alignment_bytes = static_cast<std::uint32_t>(kSubresourceAlign);
        r.padded_width = static_cast<std::uint32_t>(pitch / shape.block_bytes / samples);
        r.padded_height = he;
        r.padded_depth = z;
        r.width_elements = we;
        r.height_elements = he;
        r.depth_or_array = z;
        r.sample_count = samples;
        r.tile_mode = 0;  // linear
        offset += r.size_bytes;
    }
    P.size_bytes = align_up(offset, kResourceAlign);
    L.size_bytes = P.size_bytes;
}

std::uintptr_t RT_CALLBACK xg_addref(Computer* c, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                     std::uintptr_t, std::uintptr_t) {
    return static_cast<std::uintptr_t>(++c->refs);
}

std::uintptr_t RT_CALLBACK xg_release(Computer* c, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                      std::uintptr_t, std::uintptr_t) {
    const long left = --c->refs;
    if (!left) delete c;
    return static_cast<std::uintptr_t>(left);
}

std::uintptr_t hr(HRESULT h) { return static_cast<std::uintptr_t>(static_cast<std::uint32_t>(h)); }

// +0x10: GetResourceLayout(layout*).
std::uintptr_t RT_CALLBACK xg_get_resource_layout(Computer* c, std::uintptr_t out, std::uintptr_t, std::uintptr_t,
                                                  std::uintptr_t, std::uintptr_t, std::uintptr_t) {
    if (!out) return hr(E_POINTER);
    std::memcpy(reinterpret_cast<void*>(out), &c->layout, sizeof(c->layout));
    return hr(S_OK);
}

// Copies one subresource between the layout at `tiled` and linear rows (`row_pitch`, `slice_pitch` apart).
HRESULT copy_subresource(Computer* c, std::uint8_t* tiled, std::uint32_t plane, std::uint32_t subresource,
                         std::uint8_t* linear, std::uint32_t row_pitch, std::uint32_t slice_pitch, bool into) {
    if (!tiled || !linear || plane != 0) return E_INVALIDARG;
    const std::uint32_t mips = c->layout.mip_levels;
    const std::uint32_t mip = subresource % mips;
    const std::uint32_t slice = subresource / mips;
    if (slice >= c->array_slices) return E_INVALIDARG;
    const MipRecord& r = c->layout.plane[0].mip[mip];
    const bool is3d = c->desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const std::uint32_t depth = is3d ? r.depth_or_array : 1;
    const std::uint64_t row_bytes = std::uint64_t{r.width_elements} * c->layout.plane[0].bytes_per_element *
                                    std::max<std::uint32_t>(r.sample_count, 1);
    const std::uint64_t copy = std::min<std::uint64_t>(row_bytes, row_pitch ? row_pitch : row_bytes);
    std::uint8_t* base = tiled + r.offset_bytes + (is3d ? 0 : std::uint64_t{slice} * r.slice2d_size_bytes);
    for (std::uint32_t z = 0; z < depth; ++z) {
        for (std::uint32_t y = 0; y < r.height_elements; ++y) {
            std::uint8_t* t = base + std::uint64_t{z} * r.slice2d_size_bytes + std::uint64_t{y} * r.pitch_bytes;
            std::uint8_t* l = linear + std::uint64_t{z} * slice_pitch + std::uint64_t{y} * row_pitch;
            if (into) std::memcpy(t, l, copy);
            else std::memcpy(l, t, copy);
        }
    }
    return S_OK;
}

// +0x40: CopyIntoSubresource(tiled base, plane, subresource, linear data, row pitch, slice pitch).
std::uintptr_t RT_CALLBACK xg_copy_into(Computer* c, std::uintptr_t base, std::uintptr_t plane, std::uintptr_t sub,
                            std::uintptr_t linear, std::uintptr_t row_pitch, std::uintptr_t slice_pitch) {
    return hr(copy_subresource(c, reinterpret_cast<std::uint8_t*>(base), static_cast<std::uint32_t>(plane),
                               static_cast<std::uint32_t>(sub), reinterpret_cast<std::uint8_t*>(linear),
                               static_cast<std::uint32_t>(row_pitch), static_cast<std::uint32_t>(slice_pitch), true));
}

// +0x48: CopyFromSubresource(linear data, plane, subresource, tiled base, row pitch, slice pitch). ASSUMPTION: the
// mirror of +0x40 (not seen called).
std::uintptr_t RT_CALLBACK xg_copy_from(Computer* c, std::uintptr_t linear, std::uintptr_t plane, std::uintptr_t sub,
                            std::uintptr_t base, std::uintptr_t row_pitch, std::uintptr_t slice_pitch) {
    BT_INFO("xg_xs", "texture computer slot 9 (CopyFromSubresource?) called\n");
    return hr(copy_subresource(c, reinterpret_cast<std::uint8_t*>(base), static_cast<std::uint32_t>(plane),
                               static_cast<std::uint32_t>(sub), reinterpret_cast<std::uint8_t*>(linear),
                               static_cast<std::uint32_t>(row_pitch), static_cast<std::uint32_t>(slice_pitch), false));
}

// The console's 64 KiB tiling of a 2D texture (single-sample, array or not): the D3D12 standard tile shapes, which are
// RDNA2's 64 KiB block, laid out as the compact mip chain (tail first; sp21/sp25: mip 0 first and a tail that began
// one mip early put every read off the archive's chunks). The retail streamer reads a texture from its archive by these numbers
// (FUN_1403441f0 -> FUN_1451fb680: a mip is WidthInTiles * HeightInTiles tiles at StartTileIndex, the packed mips one
// tile after the standard ones), and the archive's compressed chunks were cut by the console's XG: a size from any
// other layout ended a read inside a chunk, and the streamer asserted (game+0x4ffd879, the intro after A).
struct Tiling {
    bool standard = false;          // a standard tile shape exists (else every mip is reported packed)
    std::uint32_t tile_w = 0, tile_h = 0;  // elements (pixels, or 4x4 blocks) per 64 KiB tile
    std::uint32_t standard_mips = 0;
    std::uint32_t tiles_per_slice = 0;     // standard mips' tiles plus one for the tail
    rt::xg::ConsoleTiles tiles;
};

Tiling console_tiling(const Computer& c) {
    Tiling t;
    const D3D12_RESOURCE_DESC& d = c.desc;
    rt::xg::ConsoleTiles tiles;
    if (!rt::xg::console_tiles(d, tiles)) return t;
    const FormatShape shape = format_shape(static_cast<std::uint32_t>(d.Format));
    switch (shape.block_bytes) {
    case 1: t.tile_w = 256, t.tile_h = 256; break;
    case 2: t.tile_w = 256, t.tile_h = 128; break;
    case 4: t.tile_w = 128, t.tile_h = 128; break;
    case 8: t.tile_w = 128, t.tile_h = 64; break;
    case 16: t.tile_w = 64, t.tile_h = 64; break;
    default: return t;
    }
    t.standard = true;
    t.standard_mips = tiles.standard_mips;
    t.tiles_per_slice = tiles.total;  // all of them: the slices are interleaved by mip
    t.tiles = tiles;
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8 || (d.MipLevels > 1 && logged.load() < 40))
        BT_INFO("xg_xs", "tiling of %llux%u format %d, %u mips, %u slices: %u standard mips, tile %ux%u "
                     "elements, %u tiles, mip 0 at tile %u\n", (unsigned long long)d.Width, d.Height, int(d.Format),
                     tiles.mips, tiles.slices, t.standard_mips, t.tile_w, t.tile_h, tiles.total, tiles.start[0]);
    return t;
}

// +0x50: the arguments of ID3D12Device::GetResourceTiling: (UINT* tiles, D3D12_PACKED_MIP_INFO*, D3D12_TILE_SHAPE*,
// UINT* subresource count (in/out), UINT first, D3D12_SUBRESOURCE_TILING*), from console_tiling. A texture without a
// standard tile shape (3D, multisampled, 12-byte formats) is reported packed whole into its 64 KiB tiles.
std::uintptr_t RT_CALLBACK xg_get_resource_tiling(Computer* c, std::uintptr_t tiles, std::uintptr_t packed,
                                                  std::uintptr_t shape,
                                                  std::uintptr_t count, std::uintptr_t first, std::uintptr_t out) {
    const Tiling t = console_tiling(*c);
    const std::uint32_t mips = c->layout.mip_levels, slices = c->array_slices;
    const auto whole = static_cast<UINT>(c->layout.size_bytes / kResourceAlign);
    if (!t.standard) {
        BT_INFO_FIRST(1, "xg_xs", "GetResourceTiling of a texture without a standard tile shape (dimension %d, "
                              "format %d): reported packed whole\n", int(c->desc.Dimension), int(c->desc.Format));
    }
    if (tiles) *reinterpret_cast<UINT*>(tiles) = t.standard ? t.tiles_per_slice : whole;
    if (packed) {
        auto* p = reinterpret_cast<D3D12_PACKED_MIP_INFO*>(packed);
        p->NumStandardMips = static_cast<UINT8>(t.standard ? t.standard_mips : 0);
        p->NumPackedMips = static_cast<UINT8>(mips - (t.standard ? t.standard_mips : 0));
        p->NumTilesForPackedMips = t.standard ? (p->NumPackedMips ? 1u : 0u) : whole;
        p->StartTileIndexInOverallResource = 0;  // the tail comes first
    }
    if (shape) {
        const FormatShape f = format_shape(static_cast<std::uint32_t>(c->desc.Format));
        *reinterpret_cast<D3D12_TILE_SHAPE*>(shape) =
            t.standard ? D3D12_TILE_SHAPE{t.tile_w * f.block_dim, t.tile_h * f.block_dim, 1} : D3D12_TILE_SHAPE{0, 0, 0};
    }
    if (count) {
        auto& n = *reinterpret_cast<UINT*>(count);
        const UINT subresources = mips * slices;
        const UINT start = static_cast<UINT>(first);
        const UINT available = start < subresources ? subresources - start : 0;
        n = std::min(n, available);
        auto* tilings = reinterpret_cast<D3D12_SUBRESOURCE_TILING*>(out);
        for (UINT i = 0; tilings && i < n; ++i) {
            const UINT sub = start + i, mip = sub % mips, slice = sub / mips;
            if (!t.standard || mip >= t.standard_mips)
                tilings[i] = {0, 0, 0, D3D12_PACKED_TILE};
            else
                tilings[i] = {t.tiles.width[mip], static_cast<UINT16>(t.tiles.height[mip]), 1,
                              t.tiles.start[mip] + slice * t.tiles.slice_stride[mip]};
        }
    }
    return hr(S_OK);
}

// Slots 3-7 follow the Xbox One XDK's XGTextureAddressComputer order, which the slots the title is seen calling
// match (2 GetResourceLayout, 8/9 CopyInto/FromSubresource, 10 GetResourceTiling). They answer from the same linear
// layout GetResourceLayout reports. +0x18: GetResourceSizeBytes().
// The console's size of a streamed texture. The retail streamer reads a texture without chunk codes whole, as many
// bytes as this says (TexStream_RegisterTexture path B, FUN_1451fbd80), and the archive holds it compressed whole in
// the console's layout. That path is taken for the textures whose descriptor names a 4 KiB tile mode, and builds the
// description with layout word 0, so the console's XG chose SW_4KB_S there (path A, the 64 KiB textures, names 0x109).
// sp32: the linear size read one page of a four-page chunk (game+0x4ffd879).
std::uint64_t console_size(const Computer& c, std::uint64_t& alignment) {
    const auto word = static_cast<std::uint32_t>(c.desc.Layout);
    std::uint32_t mode = 0;
    if (word == 0) mode = 5;
    else if ((word & ~0xFFu) == 0x100) mode = word & 0xFF;
    if (!mode || c.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) return 0;
    const std::uint64_t size = rt::xg::tiled_size(c.desc, mode);
    alignment = mode == 5 ? 4096 : 65536;
    BT_INFO_FIRST(16, "xg_xs", "size of %llux%ux%u format %d mips %u, layout 0x%x: 0x%llx console, 0x%llx linear\n",
                      (unsigned long long)c.desc.Width, c.desc.Height, unsigned(c.desc.DepthOrArraySize),
                      int(c.desc.Format), c.desc.MipLevels, word, (unsigned long long)size,
                      (unsigned long long)c.layout.size_bytes);
    return size;
}

std::uintptr_t RT_CALLBACK xg_size(Computer* c, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                   std::uintptr_t, std::uintptr_t) {
    std::uint64_t alignment = 0;
    if (const std::uint64_t size = console_size(*c, alignment)) return static_cast<std::uintptr_t>(size);
    return static_cast<std::uintptr_t>(c->layout.size_bytes);
}

// +0x20: GetResourceBaseAlignmentBytes().
std::uintptr_t RT_CALLBACK xg_alignment(Computer* c, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                            std::uintptr_t, std::uintptr_t) {
    std::uint64_t alignment = 0;
    if (console_size(*c, alignment)) return static_cast<std::uintptr_t>(alignment);
    return static_cast<std::uintptr_t>(c->layout.base_alignment_bytes);
}

constexpr std::uintptr_t kNoOffset = ~std::uintptr_t{0};

// +0x28: GetMipLevelOffsetBytes(plane, mip).
std::uintptr_t RT_CALLBACK xg_mip_offset(Computer* c, std::uintptr_t plane, std::uintptr_t mip, std::uintptr_t,
                                         std::uintptr_t, std::uintptr_t, std::uintptr_t) {
    if (plane != 0 || mip >= c->layout.mip_levels) return kNoOffset;
    return static_cast<std::uintptr_t>(c->layout.plane[0].mip[mip].offset_bytes);
}

// +0x30: GetTexelElementOffsetBytes(plane, mip, x, y, z or array slice, sample): the byte offset of one element
// (a 4x4 block for block-compressed formats) in the layout. The title calls it when its streamer places textures (sp18:
// the E_NOTIMPL this slot returned before was taken as the offset 0x80004001).
//
// The answer is in the layout the texture's bytes are in. A streamed texture (layout word 0x100 | 5, 9 or 10, or 0
// for SW_4KB_S, as console_size reads it) holds the console's tiled layout, which its archive chunks are cut in; the
// title's CPU texel reads (FUN_145151c90 -> FUN_145151ff0: base + this offset, a BC7 block decoded on the CPU) take
// it from here. Others (0x100, XGSuggestSwizzleMode's answer) are in the linear layout of GetResourceLayout, which
// CopyIntoSubresource writes.
// The title uses the offset unchecked (sp69: ~0 for an argument outside the layout became base - 1, an access
// violation on an unaligned, unmapped address): such an argument is logged and clamped to the nearest element.
std::uintptr_t RT_CALLBACK xg_texel_offset(Computer* c, std::uintptr_t plane, std::uintptr_t mip, std::uintptr_t x,
                               std::uintptr_t y, std::uintptr_t z, std::uintptr_t sample) {
    void* const from = __builtin_return_address(0);
    BT_INFO_FIRST(8, "xg_xs", "GetTexelElementOffsetBytes(plane %llu, mip %llu, x %llu, y %llu, z %llu, sample %llu) "
                  "from %p, %llux%u format %u, layout 0x%x\n",
                  (unsigned long long)plane, (unsigned long long)mip, (unsigned long long)x, (unsigned long long)y,
                  (unsigned long long)z, (unsigned long long)sample, from, (unsigned long long)c->desc.Width,
                  c->desc.Height, unsigned(c->desc.Format), unsigned(c->desc.Layout));
    const auto report = [&](const char* layout, std::uint32_t mips, std::uint32_t w, std::uint32_t h, std::uint32_t d) {
        BT_WARN_FIRST(64, "xg_xs", "GetTexelElementOffsetBytes outside the %s layout, clamped: plane %llu mip %llu x "
                      "%llu y %llu z %llu sample %llu; %llux%ux%u format %u, %u mips (desc %u), layout 0x%x; mip "
                      "extent %ux%u, %u slices; from %p\n", layout, (unsigned long long)plane, (unsigned long long)mip,
                      (unsigned long long)x, (unsigned long long)y, (unsigned long long)z, (unsigned long long)sample,
                      (unsigned long long)c->desc.Width, c->desc.Height, unsigned(c->desc.DepthOrArraySize),
                      unsigned(c->desc.Format), mips, unsigned(c->desc.MipLevels), unsigned(c->desc.Layout), w, h, d,
                      from);
    };
    const auto word = static_cast<std::uint32_t>(c->desc.Layout);
    const std::uint32_t mode = word == 0 ? 5 : (word & ~0xFFu) == 0x100 ? (word & 0xFF) : 0;
    if (mode) {
        std::uint64_t offset = 0;
        rt::xg::ElementExtent e;
        if (rt::xg::console_element_offset(c->desc, mode, std::uint32_t(mip), std::uint32_t(x), std::uint32_t(y),
                                           std::uint32_t(z), offset, e))
            return static_cast<std::uintptr_t>(offset);
        if (e.mips) {
            const std::uint32_t m = std::uint32_t(std::min<std::uintptr_t>(mip, e.mips - 1));
            rt::xg::console_element_offset(c->desc, mode, m, 0, 0, 0, offset, e);  // the extent of mip m
            report("console", e.mips, e.width, e.height, e.depth);
            if (rt::xg::console_element_offset(c->desc, mode, m, std::uint32_t(std::min<std::uintptr_t>(x, e.width - 1)),
                                               std::uint32_t(std::min<std::uintptr_t>(y, e.height - 1)),
                                               std::uint32_t(std::min<std::uintptr_t>(z, e.depth - 1)), offset, e))
                return static_cast<std::uintptr_t>(offset);
            return 0;
        }
    }
    const std::uint32_t mips = c->layout.mip_levels;
    if (!mips) return 0;
    const std::uint32_t m = std::uint32_t(std::min<std::uintptr_t>(mip, mips - 1));
    const MipRecord& r = c->layout.plane[0].mip[m];
    const std::uint32_t samples = std::max<std::uint32_t>(r.sample_count, 1);
    if (plane != 0 || m != mip || x >= r.width_elements || y >= r.height_elements || z >= r.depth_or_array ||
        sample >= samples) {
        report("linear", mips, r.width_elements, r.height_elements, r.depth_or_array);
        x = std::min<std::uintptr_t>(x, r.width_elements - 1);
        y = std::min<std::uintptr_t>(y, r.height_elements - 1);
        z = std::min<std::uintptr_t>(z, r.depth_or_array - 1);
        sample = std::min<std::uintptr_t>(sample, samples - 1);
    }
    const std::uint64_t element = c->layout.plane[0].bytes_per_element;
    return static_cast<std::uintptr_t>(r.offset_bytes + std::uint64_t{z} * r.slice2d_size_bytes +
                                       std::uint64_t{y} * r.pitch_bytes + (std::uint64_t{x} * samples + sample) * element);
}

template <int N>
std::uintptr_t RT_CALLBACK xg_unknown(Computer*, std::uintptr_t, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                      std::uintptr_t, std::uintptr_t) {
    BT_INFO_FIRST(1, "xg_xs", "texture computer slot %d (+0x%x) is not implemented; E_NOTIMPL\n", N, N * 8);
    return hr(E_NOTIMPL);
}

// The title calls these through the vtable with the Win64 convention: the table's type says so, so natively a method
// without RT_CALLBACK does not compile (it did, as void*, and step6c9n4's Release read its object from the wrong
// register).
using ComputerMethod = std::uintptr_t(RT_CALLBACK*)(Computer*, std::uintptr_t, std::uintptr_t, std::uintptr_t,
                                                    std::uintptr_t, std::uintptr_t, std::uintptr_t);
const ComputerMethod kComputerMethods[] = {
    &xg_addref,         &xg_release,     &xg_get_resource_layout, &xg_size,         &xg_alignment,
    &xg_mip_offset,     &xg_texel_offset, &xg_unknown<7>,         &xg_copy_into,    &xg_copy_from,
    &xg_get_resource_tiling, &xg_unknown<11>, &xg_unknown<12>, &xg_unknown<13>, &xg_unknown<14>,
    &xg_unknown<15>,
};
void* const* const kComputerVtable = reinterpret_cast<void* const*>(kComputerMethods);

HRESULT __stdcall XGCreateTextureComputer(const D3D12_RESOURCE_DESC* desc, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!desc) return E_INVALIDARG;
    if (desc->Dimension < D3D12_RESOURCE_DIMENSION_TEXTURE1D || desc->Dimension > D3D12_RESOURCE_DIMENSION_TEXTURE3D ||
        !desc->Width)
        return E_INVALIDARG;
    auto* c = new (std::nothrow) Computer{kComputerVtable};
    if (!c) return E_OUTOFMEMORY;
    c->desc = *desc;
    build_layout(*c);
    BT_INFO_FIRST(6, "xg_xs", "texture computer: dimension %d %llux%ux%u mips %u format %u -> %llu bytes "
                                  "(linear)\n",
                          static_cast<int>(desc->Dimension), static_cast<unsigned long long>(desc->Width), desc->Height,
                          static_cast<unsigned>(desc->DepthOrArraySize), c->layout.mip_levels,
                          static_cast<unsigned>(desc->Format), static_cast<unsigned long long>(c->layout.size_bytes));
    *out = c;
    return S_OK;
}

// XGSuggestSwizzleMode(desc, 0, UINT* layout) (RVA 0x4eccca2 passes &desc->Layout). Linear: 0x100 | 0.
HRESULT __stdcall XGSuggestSwizzleMode(const D3D12_RESOURCE_DESC* /*desc*/, std::uintptr_t /*reserved*/,
                                       std::uint32_t* layout) {
    if (!layout) return E_POINTER;
    *layout = 0x100;
    return S_OK;
}

}  // namespace

namespace rt::xg {

// Where subresource `sub` of a texture described by `desc` lies in the layout the texture computer reports: the
// title writes its texels there, so device slot 70 reads them from there.
bool linear_subresource(const D3D12_RESOURCE_DESC& desc, std::uint32_t sub, std::uint64_t& offset,
                        std::uint32_t& row_pitch, std::uint32_t& slice_pitch, std::uint64_t& total) {
    Computer c{};
    c.desc = desc;
    build_layout(c);
    const std::uint32_t mips = c.layout.mip_levels;
    if (!mips || sub >= mips * c.array_slices) return false;
    const MipRecord& r = c.layout.plane[0].mip[sub % mips];
    offset = r.offset_bytes + std::uint64_t{sub / mips} * r.slice2d_size_bytes;
    row_pitch = r.pitch_bytes;
    slice_pitch = static_cast<std::uint32_t>(r.slice2d_size_bytes);
    total = c.layout.size_bytes;
    return true;
}

bool gpu_linear(const D3D12_RESOURCE_DESC& desc, std::uint32_t sub, std::uint64_t size, GpuDetile& out) {
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) return false;
    Computer c{};
    c.desc = desc;
    build_layout(c);
    const std::uint32_t mips = c.layout.mip_levels;
    const std::uint32_t element = c.layout.plane[0].bytes_per_element;
    if (!mips || sub >= mips * c.array_slices || !element || element > 16 || (element & (element - 1))) return false;
    const MipRecord& r = c.layout.plane[0].mip[sub % mips];
    out = {};
    out.offset = r.offset_bytes + std::uint64_t{sub / mips} * r.slice2d_size_bytes;
    out.width = r.width_elements;
    out.height = r.height_elements;
    out.tiles_x = r.pitch_bytes;
    out.log_bytes = std::uint32_t(std::countr_zero(element));
    out.linear = true;
    // whole words for the shader's reads, and inside the texture's bytes
    return out.width && out.height && out.offset % 4 == 0 && out.tiles_x % 4 == 0 &&
           out.offset + std::uint64_t{out.tiles_x} * (out.height - 1) + (std::uint64_t{out.width} << out.log_bytes) <= size;
}

// The title packs small linear textures closer than the 64 KiB a resource's size is rounded to (sp431: its 1x1
// default textures sit 4 KiB apart), so the range a texture covers at its address ends with its last subresource.
std::uint64_t linear_extent(const D3D12_RESOURCE_DESC& desc) {
    Computer c{};
    c.desc = desc;
    build_layout(c);
    std::uint64_t end = 0;
    for (std::uint32_t m = 0; m < c.layout.mip_levels && m < kMaxMips; ++m) {
        const MipRecord& r = c.layout.plane[0].mip[m];
        end = std::max(end, r.offset_bytes + r.size_bytes);
    }
    return end;
}

// ---- The console layout of textures the title streams into its own memory ---------------------------------------
//
// Streamed texture data lands in the texture's memory in the console's own layout (DirectStorage writes each archive
// chunk at its offset in the allocation): the AMD Gfx10 compact mip chain of tools/tex_headers.py
// (compact_surface_layout), validated byte-exact against all 57 retail pools in docs/textures.md. Mips are padded to
// whole tiles and stored smallest first; the mips that fit half a tile's width and one tile's height, among the last 8
// (4 KiB tiles) or 12 (64 KiB), share one tile at offset 0. Each mip is tiled with the RDNA2 patterns of
// d3d12/xs/gfx10_tiling.h. The swizzle mode is the low byte of the title's layout word (0x100 | mode, FUN_144ecc940):
// 5 SW_4KB_S, 9 and 10 the 64 KiB block (SW_64KB_D in addrlib's naming, the pattern the pools were validated with).
// Arrays (docs/textures_arrays.md): 64 KiB ones are mip-major (the tail tile of every slice first, then each mip from
// the smallest with its slices back to back), 4 KiB ones slice-major (each slice a whole chain, as the cubemaps).
// One mip is the same either way. Volumes are volume_layout's.

struct ConsoleMip {
    std::uint32_t blocks_w = 0, blocks_h = 0;  // elements (pixels, or 4x4 blocks)
    std::uint64_t offset = 0;                  // of its tiles, or of the tail tile
    bool in_tail = false;
    std::uint32_t tile_x = 0, tile_y = 0;      // its origin inside the tail tile, in elements
    std::uint64_t slice_stride = 0;            // from one array slice's bytes of this mip to the next one's
};

struct ConsoleLayout {
    bootytrap::gfx10::TileMode mode{};
    std::uint32_t element_bytes = 0, tile_bytes = 0, block_w = 0, block_h = 0;
    std::uint64_t size = 0;
    std::vector<ConsoleMip> mips;
};

bool console_layout(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, ConsoleLayout& out) {
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || !desc.DepthOrArraySize || desc.SampleDesc.Count > 1)
        return false;
    const bool four_k = swizzle == 5;
    if (!four_k && swizzle != 9 && swizzle != 10) return false;
    const FormatShape shape = format_shape(static_cast<std::uint32_t>(desc.Format));
    unsigned log = 0;
    switch (shape.block_bytes) {
    case 1: log = 0; break;
    case 2: log = 1; break;
    case 4: log = 2; break;
    case 8: log = 3; break;
    case 16: log = 4; break;
    default: return false;
    }
    const std::uint64_t width = desc.Width, height = desc.Height;
    unsigned levels = 0;
    while ((std::max(width, height) >> levels) > 0) ++levels;
    const unsigned mips = desc.MipLevels ? desc.MipLevels : levels;
    if (!width || !height || mips > levels) return false;
    static constexpr std::uint32_t kOrigin[5][2] = {{16, 16}, {16, 8}, {8, 8}, {8, 4}, {4, 4}};
    const unsigned half_bits = four_k ? 6 : 8, max_tail = four_k ? 8 : 12;
    out = {};
    out.mode = four_k ? bootytrap::gfx10::TileMode::sw_4kb_s : bootytrap::gfx10::TileMode::sw_64kb_d;
    out.element_bytes = shape.block_bytes;
    out.tile_bytes = four_k ? 4096 : 65536;
    out.block_w = 1u << (half_bits - log / 2);
    out.block_h = 1u << (half_bits - (log + 1) / 2);
    const std::uint64_t ew = (width + shape.block_dim - 1) / shape.block_dim;
    const std::uint64_t eh = (height + shape.block_dim - 1) / shape.block_dim;
    unsigned tail = mips;
    std::vector<std::uint64_t> sizes;
    for (unsigned i = 0; i < mips; ++i) {
        const std::uint64_t wc = std::max<std::uint64_t>(1, (ew + (std::uint64_t{1} << i) - 1) >> i);
        const std::uint64_t hc = std::max<std::uint64_t>(1, (eh + (std::uint64_t{1} << i) - 1) >> i);
        if (mips > 1 && wc <= out.block_w / 2 && hc <= out.block_h && mips - i <= max_tail) {
            tail = i;
            break;
        }
        const std::uint64_t pw = (wc + out.block_w - 1) / out.block_w * out.block_w;
        const std::uint64_t ph = (hc + out.block_h - 1) / out.block_h * out.block_h;
        sizes.push_back(pw * ph * shape.block_bytes);
        out.mips.push_back({std::uint32_t(wc), std::uint32_t(hc)});
    }
    std::uint64_t at = tail < mips ? out.tile_bytes : 0;
    for (unsigned i = tail; i-- > 0;) {
        out.mips[i].offset = at;
        at += sizes[i];
    }
    for (unsigned i = tail; i < mips; ++i) {
        const unsigned entry = max_tail - 1 - (i - tail);
        const std::uint32_t moff = entry > 6 ? (16u << entry) : (entry << 8);
        std::uint32_t x = 0, y = 0;
        for (unsigned bit = 0; bit < 6; ++bit) {
            x |= ((moff >> (9 + 2 * bit)) & 1) << bit;
            y |= ((moff >> (8 + 2 * bit)) & 1) << bit;
        }
        ConsoleMip m;
        m.blocks_w = std::uint32_t(std::max<std::uint64_t>(1, (ew + (std::uint64_t{1} << i) - 1) >> i));
        m.blocks_h = std::uint32_t(std::max<std::uint64_t>(1, (eh + (std::uint64_t{1} << i) - 1) >> i));
        m.in_tail = true;
        m.tile_x = x * kOrigin[log][0];
        m.tile_y = y * kOrigin[log][1];
        out.mips.push_back(m);
    }
    out.size = at;
    const std::uint64_t slices = desc.DepthOrArraySize;
    if (slices > 1 && four_k) {
        for (auto& m : out.mips) m.slice_stride = at;
        out.size = at * slices;
    } else if (slices > 1) {
        at = tail < mips ? slices * out.tile_bytes : 0;
        for (unsigned i = tail; i < mips; ++i) out.mips[i].slice_stride = out.tile_bytes;
        for (unsigned i = tail; i-- > 0;) {
            out.mips[i].offset = at;
            out.mips[i].slice_stride = sizes[i];
            at += slices * sizes[i];
        }
        out.size = at;
    }
    return true;
}

// Volumes in SW_4KB_S: 4 KiB blocks of the 3D pattern (addrlib GFX10_SW_4K_S3_PATINFO; sp23: the 17x17x17
// colour-grading LUTs came out smooth with it). A mipmapped volume is an array of mip chains, one per slab of
// block_d depth slices (addrlib Gfx10Lib::ComputeSurfaceInfoMacroTiled for thick modes): each chain holds, from offset
// 0, a 4 KiB tail block when there is a tail (the mips no wider than the block and no taller than half of it, among
// the last 5), then the other mips from the smallest, each padded to whole blocks one slab deep. A mip's slab k is in
// chain k; mips shallower than the volume leave the later chains' blocks for them empty. Tail mips sit in the tail
// block at the origin addrlib's GetMipOrigin gives their 256-byte offset. sp291: the 32x32x32 R8 6-mip volume's bytes
// had exactly this shape (tail, mip 1, mip 0's first slab; then an empty tail and mip-1 block, mip 0's second slab).
struct VolumeMip {
    std::uint32_t width = 0, height = 0, depth = 0;  // elements (pixels, or 4x4 blocks), depth slices
    bool in_tail = false;
    std::uint32_t blocks_x = 0;                       // a standard mip's padded width in blocks
    std::uint64_t offset = 0;                         // in each chain: its blocks, or 0 (the tail block)
    std::uint32_t tail_x = 0, tail_y = 0;             // a tail mip's origin in the tail block, in elements
};

struct VolumeLayout {
    std::uint32_t element_bytes = 0, log = 0, block_w = 0, block_h = 0, block_d = 0;
    std::uint64_t chain = 0;  // one slab's chain
    std::uint64_t size = 0;   // all chains
    std::vector<VolumeMip> mips;
};

// Per byte-address bit of a 4 KiB tile: 0 none, 1..: x bit n-1, -1..: y bit -n-1, 101..: z bit n-101.
constexpr std::int8_t kVolumePattern4K[5][12] = {
    {1, 2, 101, -1, 102, -2, 3, 103, -3, 4, 104, -4},
    {0, 1, 101, -1, 102, -2, 2, 103, -3, 3, 104, -4},
    {0, 0, 1, -1, 101, -2, 2, 102, -3, 3, 103, -4},
    {0, 0, 0, 1, 101, -1, 2, 102, -2, 3, 103, -3},
    {0, 0, 0, 0, 101, -1, 1, 102, -2, 2, 103, -3},
};
constexpr std::uint32_t kVolumeTile4K[5][3] = {{16, 16, 16}, {8, 16, 16}, {8, 16, 8}, {8, 8, 8}, {4, 8, 8}};
// addrlib Block256_3d: the 256-byte block a tail mip's origin is counted in
constexpr std::uint32_t kVolume256[5][2] = {{8, 4}, {4, 4}, {4, 4}, {4, 2}, {2, 2}};

bool volume_layout(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, VolumeLayout& out) {
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D || swizzle != 5 || !desc.Width || !desc.Height)
        return false;
    const FormatShape shape = format_shape(static_cast<std::uint32_t>(desc.Format));
    out = {};
    switch (shape.block_bytes) {
    case 1: out.log = 0; break;
    case 2: out.log = 1; break;
    case 4: out.log = 2; break;
    case 8: out.log = 3; break;
    case 16: out.log = 4; break;
    default: return false;
    }
    out.element_bytes = shape.block_bytes;
    out.block_w = kVolumeTile4K[out.log][0];
    out.block_h = kVolumeTile4K[out.log][1];
    out.block_d = kVolumeTile4K[out.log][2];
    const std::uint64_t width = desc.Width, height = desc.Height, depth = std::max<UINT>(desc.DepthOrArraySize, 1);
    unsigned levels = 0;
    while ((std::max({width, height, depth}) >> levels) > 0) ++levels;
    const unsigned mips = desc.MipLevels ? desc.MipLevels : levels;
    if (mips > levels) return false;
    constexpr unsigned kMaxTail = 5;  // GetMaxNumMipsInTail for a 4 KiB thick block
    const std::uint32_t tail_w = out.block_w, tail_h = out.block_h / 2;  // GetMipTailDim: 4 KiB thick halves h
    unsigned first_tail = mips;
    std::vector<std::uint64_t> sizes;
    for (unsigned i = 0; i < mips; ++i) {
        VolumeMip m;
        const std::uint64_t pw = std::max<std::uint64_t>(1, width >> i), ph = std::max<std::uint64_t>(1, height >> i);
        m.width = std::uint32_t((pw + shape.block_dim - 1) / shape.block_dim);
        m.height = std::uint32_t((ph + shape.block_dim - 1) / shape.block_dim);
        m.depth = std::uint32_t(std::max<std::uint64_t>(1, depth >> i));
        if (mips > 1 && first_tail == mips && m.width <= tail_w && m.height <= tail_h && mips - i <= kMaxTail)
            first_tail = i;
        if (i >= first_tail) {
            m.in_tail = true;
            const unsigned entry = kMaxTail - 1 - (i - first_tail);
            const std::uint32_t moff = entry > 6 ? (16u << entry) : (entry << 8);
            std::uint32_t x = 0, y = 0;
            for (unsigned bit = 0; bit < 6; ++bit) {
                x |= ((moff >> (9 + 2 * bit)) & 1) << bit;
                y |= ((moff >> (8 + 2 * bit)) & 1) << bit;
            }
            m.tail_x = x * kVolume256[out.log][0];
            m.tail_y = y * kVolume256[out.log][1];
            sizes.push_back(0);
        } else {
            m.blocks_x = (m.width + out.block_w - 1) / out.block_w;
            const std::uint32_t blocks_y = (m.height + out.block_h - 1) / out.block_h;
            sizes.push_back(std::uint64_t{m.blocks_x} * blocks_y * 4096);
        }
        out.mips.push_back(m);
    }
    std::uint64_t at = first_tail < mips ? 4096 : 0;
    for (unsigned i = first_tail; i-- > 0;) {
        out.mips[i].offset = at;
        at += sizes[i];
    }
    out.chain = at;
    out.size = at * ((depth + out.block_d - 1) / out.block_d);
    return true;
}

// Element (x, y, z) of mip `m`: its byte offset in the volume
std::uint64_t volume_element_offset(const VolumeLayout& v, const VolumeMip& m, std::uint32_t x, std::uint32_t y,
                                    std::uint32_t z) {
    const auto& pattern = kVolumePattern4K[v.log];
    const std::uint32_t tx = x + m.tail_x, ty = y + m.tail_y;
    std::uint64_t in_block = 0;
    for (int bit = 0; bit < 12; ++bit) {
        const int s = pattern[bit];
        const std::uint32_t value = s > 0 && s < 100 ? (tx >> (s - 1)) & 1 : s < 0 ? (ty >> (-s - 1)) & 1
                                  : s >= 101 ? (z >> (s - 101)) & 1 : 0;
        in_block |= std::uint64_t(value) << bit;
    }
    const std::uint64_t slab = std::uint64_t{z / v.block_d} * v.chain;
    if (m.in_tail) return slab + in_block;
    return slab + m.offset + (std::uint64_t{y / v.block_h} * m.blocks_x + x / v.block_w) * 4096 + in_block;
}

// Mip `mip` of a volume as linear rows of elements, slices after each other
bool detile_volume(const VolumeLayout& v, std::uint32_t mip, const std::uint8_t* base, std::uint64_t size,
                   std::vector<std::uint8_t>& linear, std::uint32_t& row_pitch, std::uint32_t& slice_pitch) {
    if (mip >= v.mips.size() || size < v.size) return false;
    const VolumeMip& m = v.mips[mip];
    const std::size_t eb = v.element_bytes;
    row_pitch = std::uint32_t(m.width * eb);
    slice_pitch = row_pitch * m.height;
    linear.assign(std::size_t(slice_pitch) * m.depth, std::uint8_t{0});
    for (std::uint32_t z = 0; z < m.depth; ++z)
        for (std::uint32_t y = 0; y < m.height; ++y) {
            std::uint8_t* out = linear.data() + std::size_t(z) * slice_pitch + std::size_t(y) * row_pitch;
            for (std::uint32_t x = 0; x < m.width; ++x)
                std::memcpy(out + x * eb, base + volume_element_offset(v, m, x, y, z), eb);
        }
    return true;
}

// The retail streamer takes these as one slice's chain (TexStream_MipTilesFromXG, FUN_1403441f0): mip m of slice s is
// read from the archive at start[m] + s * total / slices tiles, and written at slices * start[m] tiles in memory with
// its slices after each other (FUN_144ed31e0), which is the mip-major array console_layout detiles. sp31: offsets of
// the whole array's chain read the tail of an 8-slice BC5 array from inside its compressed chunk (game+0x4ffd868).
bool console_tiles(const D3D12_RESOURCE_DESC& desc, ConsoleTiles& out) {
    D3D12_RESOURCE_DESC one = desc;
    one.DepthOrArraySize = 1;
    ConsoleLayout layout;
    if (!console_layout(one, 9, layout) || layout.mips.size() > 15) return false;  // 9: a 64 KiB mode
    out = {};
    out.mips = std::uint32_t(layout.mips.size());
    out.slices = std::max<UINT>(desc.DepthOrArraySize, 1);
    const std::uint32_t per_slice = std::uint32_t(layout.size / layout.tile_bytes);
    out.total = per_slice * out.slices;
    out.tail_stride = per_slice;
    for (std::uint32_t m = 0; m < out.mips; ++m) {
        const ConsoleMip& mip = layout.mips[m];
        if (mip.in_tail) break;
        out.standard_mips = m + 1;
        out.width[m] = (mip.blocks_w + layout.block_w - 1) / layout.block_w;
        out.height[m] = (mip.blocks_h + layout.block_h - 1) / layout.block_h;
        out.start[m] = std::uint32_t(mip.offset / layout.tile_bytes);
        out.slice_stride[m] = per_slice;
    }
    return true;
}

// One 64 KiB page of a single-slice 2D texture in a 64 KiB console layout (modes 9 and 10), detiled on its own (tiles
// are independent and row-major in a mip, checked against whole-mip detiling for every element size): the texel
// rectangles it holds, in elements, as one tile of a standard mip or every mip of the tail. `tail` says which; for a
// standard tile, `mip`, `tile_x` and `tile_y` place it. Rectangles point into `storage` (row pitch block_w * element).
// docs/sparse_gpu_va.md section 6.
bool detile_page(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t page, const std::uint8_t* bytes,
                 std::vector<PageRect>& rects, std::vector<std::uint8_t>& storage, bool& tail, std::uint32_t& mip,
                 std::uint32_t& tile_x, std::uint32_t& tile_y) {
    rects.clear();
    if ((swizzle != 9 && swizzle != 10) || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.DepthOrArraySize != 1)
        return false;
    ConsoleLayout layout;
    if (!console_layout(desc, swizzle, layout) || layout.tile_bytes != 65536) return false;
    const std::uint64_t at = std::uint64_t(page) * layout.tile_bytes;
    const std::size_t eb = layout.element_bytes;
    bootytrap::gfx10::TiledSurface2D surface;
    if (!bootytrap::gfx10::TiledSurface2D::make(layout.mode, eb, layout.block_w, layout.block_h, surface) ||
        surface.tiled_size() != layout.tile_bytes)
        return false;
    storage.assign(std::size_t(layout.block_w) * layout.block_h * eb, 0);
    const std::uint32_t pitch = std::uint32_t(layout.block_w * eb);
    if (!surface.detile(std::as_bytes(std::span(bytes, layout.tile_bytes)), std::as_writable_bytes(std::span(storage)), pitch))
        return false;
    const bool has_tail = std::any_of(layout.mips.begin(), layout.mips.end(), [](const ConsoleMip& m) { return m.in_tail; });
    if (has_tail && at == 0) {
        tail = true;
        for (std::uint32_t m = 0; m < layout.mips.size(); ++m) {
            const ConsoleMip& c = layout.mips[m];
            if (!c.in_tail) continue;
            rects.push_back({m, 0, 0, c.blocks_w, c.blocks_h, (std::size_t(c.tile_y) * layout.block_w + c.tile_x) * eb, pitch});
        }
        return true;
    }
    tail = false;
    for (std::uint32_t m = 0; m < layout.mips.size(); ++m) {
        const ConsoleMip& c = layout.mips[m];
        if (c.in_tail) continue;
        const std::uint32_t tiles_x = (c.blocks_w + layout.block_w - 1) / layout.block_w;
        const std::uint32_t tiles_y = (c.blocks_h + layout.block_h - 1) / layout.block_h;
        const std::uint64_t bytes_in_mip = std::uint64_t(tiles_x) * tiles_y * layout.tile_bytes;
        if (at < c.offset || at >= c.offset + bytes_in_mip) continue;
        const std::uint32_t local = std::uint32_t((at - c.offset) / layout.tile_bytes);
        mip = m;
        tile_x = local % tiles_x;
        tile_y = local / tiles_x;
        const std::uint32_t x0 = tile_x * layout.block_w, y0 = tile_y * layout.block_h;
        rects.push_back({m, x0, y0, std::min(layout.block_w, c.blocks_w - x0), std::min(layout.block_h, c.blocks_h - y0), 0, pitch});
        return true;
    }
    return false;  // past the texture's tiles
}

// The bytes from a texture's address that hold its mips from `first_mip` on. console_layout stores the chain tail first
// and the standard mips from the smallest, so a streamed texture whose view starts at `first_mip` (TexStream_MipTilesFromXG,
// the more detailed mips not streamed in yet) ends where mip first_mip - 1 would begin. 0 when there is no such layout.
std::uint64_t resident_size(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t first_mip) {
    ConsoleLayout layout;
    if (!console_layout(desc, swizzle, layout)) return 0;
    if (first_mip == 0 || first_mip > layout.mips.size() || desc.DepthOrArraySize > 1) return layout.size;
    const ConsoleMip& next = layout.mips[first_mip - 1];
    return next.in_tail || next.offset == 0 ? layout.size : next.offset;
}

// The bytes a texture with this layout word takes in title memory: the console layout's size, or 0 when it has none.
std::uint64_t tiled_size(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle) {
    if (VolumeLayout volume; volume_layout(desc, swizzle, volume)) return volume.size;
    ConsoleLayout layout;
    return console_layout(desc, swizzle, layout) ? layout.size : 0;
}

// Mip `sub` of a tiled texture at `base` (`size` bytes) as linear rows of elements into `linear`. False when the
// texture has no console layout here (the caller copies it as linear rows).
bool tiled_subresource(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t sub,
                       const std::uint8_t* base, std::uint64_t size, std::vector<std::uint8_t>& linear,
                       std::uint32_t& row_pitch, std::uint32_t& slice_pitch) {
    if (VolumeLayout volume; volume_layout(desc, swizzle, volume))
        return detile_volume(volume, sub, base, size, linear, row_pitch, slice_pitch);
    ConsoleLayout layout;
    if (!console_layout(desc, swizzle, layout) || size < layout.size) return false;
    const std::size_t mips = layout.mips.size();
    if (!mips || sub >= mips * desc.DepthOrArraySize) return false;
    const ConsoleMip& m = layout.mips[sub % mips];
    base += (sub / mips) * m.slice_stride;
    size -= (sub / mips) * m.slice_stride;
    const std::size_t eb = layout.element_bytes;
    row_pitch = std::uint32_t(m.blocks_w * eb);
    slice_pitch = row_pitch * m.blocks_h;
    linear.assign(std::size_t(slice_pitch), std::uint8_t{0});
    bootytrap::gfx10::TiledSurface2D surface;
    if (!m.in_tail) {
        if (!bootytrap::gfx10::TiledSurface2D::make(layout.mode, eb, m.blocks_w, m.blocks_h, surface) ||
            surface.tile_width() != layout.block_w || surface.tile_height() != layout.block_h ||
            m.offset + surface.tiled_size() > size)
            return false;
        return surface.detile(std::as_bytes(std::span(base + m.offset, surface.tiled_size())),
                              std::as_writable_bytes(std::span(linear)), row_pitch);
    }
    // A tail mip: the whole tail tile detiled, then the mip's rectangle taken from its origin.
    if (!bootytrap::gfx10::TiledSurface2D::make(layout.mode, eb, layout.block_w, layout.block_h, surface) ||
        surface.tiled_size() != layout.tile_bytes || m.tile_x + m.blocks_w > layout.block_w ||
        m.tile_y + m.blocks_h > layout.block_h)
        return false;
    std::vector<std::uint8_t> tile(std::size_t(layout.block_w) * layout.block_h * eb);
    if (!surface.detile(std::as_bytes(std::span(base, layout.tile_bytes)), std::as_writable_bytes(std::span(tile)),
                        layout.block_w * eb))
        return false;
    for (std::uint32_t y = 0; y < m.blocks_h; ++y)
        std::memcpy(linear.data() + std::size_t(y) * row_pitch,
                    tile.data() + (std::size_t(m.tile_y + y) * layout.block_w + m.tile_x) * eb, row_pitch);
    return true;
}

bool gpu_detile(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t sub, std::uint64_t size,
                GpuDetile& out) {
    if (VolumeLayout volume; volume_layout(desc, swizzle, volume)) return false;
    ConsoleLayout layout;
    if (!console_layout(desc, swizzle, layout) || size < layout.size) return false;
    const std::size_t mips = layout.mips.size();
    if (!mips || sub >= mips * desc.DepthOrArraySize) return false;
    const ConsoleMip& m = layout.mips[sub % mips];
    out = {};
    out.offset = (sub / mips) * m.slice_stride + m.offset;
    out.width = m.blocks_w;
    out.height = m.blocks_h;
    out.log_bytes = std::uint32_t(std::countr_zero(layout.element_bytes));
    out.four_k = layout.mode == bootytrap::gfx10::TileMode::sw_4kb_s;
    bootytrap::gfx10::TiledSurface2D surface;
    if (!m.in_tail) {
        if (!bootytrap::gfx10::TiledSurface2D::make(layout.mode, layout.element_bytes, m.blocks_w, m.blocks_h, surface) ||
            surface.tile_width() != layout.block_w || surface.tile_height() != layout.block_h ||
            out.offset + surface.tiled_size() > size)
            return false;
        out.tiles_x = (m.blocks_w + layout.block_w - 1) / layout.block_w;
        return true;
    }
    if (m.tile_x + m.blocks_w > layout.block_w || m.tile_y + m.blocks_h > layout.block_h ||
        out.offset + layout.tile_bytes > size)
        return false;
    out.tiles_x = 1;
    out.origin_x = m.tile_x;
    out.origin_y = m.tile_y;
    return true;
}

bool console_element_offset(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t mip, std::uint32_t x,
                            std::uint32_t y, std::uint32_t z, std::uint64_t& offset, ElementExtent& extent) {
    extent = {};
    if (VolumeLayout v; volume_layout(desc, swizzle, v)) {
        if (mip >= v.mips.size()) return false;
        const VolumeMip& m = v.mips[mip];
        extent = {std::uint32_t(v.mips.size()), m.width, m.height, m.depth};
        if (x >= m.width || y >= m.height || z >= m.depth) return false;
        offset = volume_element_offset(v, m, x, y, z);
        return true;
    }
    ConsoleLayout layout;
    if (!console_layout(desc, swizzle, layout) || layout.mips.empty()) return false;
    extent.mips = std::uint32_t(layout.mips.size());
    extent.depth = std::max<UINT>(desc.DepthOrArraySize, 1);
    if (mip >= extent.mips) return false;
    const ConsoleMip& m = layout.mips[mip];
    extent.width = m.blocks_w;
    extent.height = m.blocks_h;
    if (x >= m.blocks_w || y >= m.blocks_h || z >= extent.depth) return false;
    bootytrap::gfx10::TiledSurface2D surface;
    std::size_t in = 0;
    if (!m.in_tail) {
        if (!bootytrap::gfx10::TiledSurface2D::make(layout.mode, layout.element_bytes, m.blocks_w, m.blocks_h, surface) ||
            !surface.element_offset(x, y, in))
            return false;
    } else if (!bootytrap::gfx10::TiledSurface2D::make(layout.mode, layout.element_bytes, layout.block_w, layout.block_h,
                                                       surface) ||
               !surface.element_offset(m.tile_x + x, m.tile_y + y, in)) {
        return false;
    }
    offset = m.offset + std::uint64_t{z} * m.slice_stride + in;
    return true;
}

}  // namespace rt::xg

SHIM_TABLE(xg_xs,
    {"xg_xs.dll", "XGCreateTextureComputer", reinterpret_cast<void*>(&XGCreateTextureComputer)},
    {"xg_xs.dll", "XGSuggestSwizzleMode", reinterpret_cast<void*>(&XGSuggestSwizzleMode)},
);
