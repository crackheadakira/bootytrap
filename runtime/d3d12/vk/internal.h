// Shared internals of the Vulkan-backed device and its sibling files: includes, small types, and the helpers and
// globals more than one file uses.
#pragma once
#include "os/win32_types.h"
#if defined(_WIN32) && !defined(VK_USE_PLATFORM_WIN32_KHR)
#define VK_USE_PLATFORM_WIN32_KHR  // natively vulkan.h would include <windows.h> for it: vulkan_win32.h is named below
#endif
#include "d3d12/com/d3d12_com.h"
#include "d3d12/vk/d3d12_feature_compat.h"

#include "d3d12_stubs.h"  // generated
#include "d3d12/com/d3d12_com_object.h"
#include "d3d12/com/d3d12_trace.h"
#include "d3d12/xs/d3d12_xs_device.h"
#include "platform/dxgi_com.h"
#include "diag/copy_heaps.h"
#include "memory/arena_size.h"
#include "memory/write_tracker.h"
#include "d3d12/com/gfx10_descriptors.h"
#include "d3d12/vk/depth24_fragment.h"
#include "d3d12/vk/dual_source_fragment.h"
#include "vulkan/uav_clear.h"
#include "vulkan/vulkan_bindless.h"
#include "vulkan/vulkan_unique_handle.h"
#include "vulkan/vulkan_memory.h"
#include "vulkan/resource_tiling.h"
#include "d3d12/vk/cached_pso.h"
#include "d3d12/vk/conservative_raster.h"
#include "memory/memory_report.h"
#include "d3d12/vk/resource_detile.h"
#include "shaders/shader_library.h"
#include "shaders/spirv_f16_halves.h"
#include "shaders/spirv_stores.h"
#include "vulkan/vulkan_present.h"
#include "vulkan/vulkan_device_filter.h"
#include "vulkan/vulkan13_features.h"

#include <vulkan/vulkan_win32.h>
#include "memory/title_memory.h"
#include "memory/descriptor_read.h"
#include "memory/initial_contents.h"
#include "diag/bvh_probe.h"
#include "core/switches.h"
#ifdef _MSC_VER
#pragma comment(lib, "advapi32.lib")
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <mutex>
#include <chrono>
#include <functional>
#include <condition_variable>
#include <deque>
#include <set>
#include <unordered_set>
#include <string>
#include <string_view>
#include <type_traits>
#include <cwchar>
#include <shared_mutex>
#include <thread>
#include <vector>
#include "core/log.h"
#include "os/clock.h"

namespace sw = bootytrap::sw;

namespace rt::d3d12 {
namespace vkd {
std::optional<bootytrap::title_memory::Placement> slab_placement(VkDeviceMemory memory);
std::FILE* texture_backing_trace();

// Title-placed buffers whose pages could not be imported (Resource::create_mirror_buffer): the title's range, the
// mirror the GPU reads, and the copy between them.
struct TitleMirror {
    std::uint64_t va;
    std::uint64_t size;
    const std::uint8_t* title;
    std::uint8_t* mirror;
};
extern std::shared_mutex g_mirrors_mutex;
extern std::map<std::uint64_t, TitleMirror> g_mirrors;  // by VA: the newest mirror at an address replaces the last
// The mirror holding `va` (the caller holds g_mirrors_mutex), or null
const TitleMirror* find_title_mirror(std::uint64_t va);
}  // namespace vkd
using namespace vkd;
extern std::atomic<std::uint64_t> g_texture_bytes[5], g_texture_count[5];
extern thread_local bool t_placed_at_title;
extern thread_local std::uint64_t t_shared_target_va;
bool shared_target_zero();
rt::memory::Rules zero_rules();  // BOOTYTRAP_ZERO_RULES
void register_title_mirror(std::uint64_t va, std::uint64_t size, const std::uint8_t* title, std::uint8_t* mirror);
// A destroyed buffer's mirror leaves the registry, unless a newer one took its address
void forget_title_mirror(std::uint64_t va, const std::uint8_t* mirror);

bool sync_title_arena(std::uint64_t va, std::uint64_t size);
bool mirror_in_arena(const std::uint8_t* mirror);
void copy_readable(std::uint8_t* destination, std::uint64_t source, std::uint64_t size);
bool title_readable(std::uint64_t source, std::uint64_t size);
extern std::mutex g_referenced_mutex;
extern std::unordered_set<std::uint64_t> g_referenced_pages;
void take_pending_references(std::vector<std::uint64_t>& out);

namespace vkd {
bool title_written(std::uint64_t va, std::uint64_t size);
bool watch_path(unsigned bit);

// Every descriptor slot is this many bytes; an RTV or DSV slot holds a bootytrap::TargetView. The console's own
// increments are open question 4 in docs/d3d12_vulkan.md; the application reads them from the device, as it must.
constexpr UINT kDescriptorSize = descriptor_size;
// The console's sampler slots are 16 bytes apart (one S#): the title steps its sampler handles by 16 and the shaders
// index the sampler heap base at 16-byte offsets (the index's table_slots), whatever GetDescriptorHandleIncrementSize says.
constexpr UINT kSamplerDescriptorSize = 16;
inline UINT descriptor_stride(D3D12_DESCRIPTOR_HEAP_TYPE type) {
    return type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER ? kSamplerDescriptorSize : kDescriptorSize;
}
// The first 64 KiB of the GPU address arena are never handed out: VA 0 stays invalid, and the page is kept zero
// for unbound vertex and index buffers to read (D3D12 reads zeros there).
constexpr VkDeviceSize kArenaReserved = 64 * 1024;

// The shader model and root signature version this layer can honour. Nothing in the runtime compiles DXIL: the
// game's shaders arrive as SPIR-V from the offline translator, and the only DXIL path (the BVH builder) is lowered
// to standard DXIL, whose baseline is 6.0. Answering the driver's own maximum would tell the game it can hand this
// layer shaders it has no front end for, which section 4.1 of docs/d3d12_vulkan.md calls worse than a false
// "unsupported" at boot. Raise these when a front end for the higher version lands.
constexpr D3D_SHADER_MODEL kHighestShaderModel = D3D_SHADER_MODEL_6_0;
constexpr D3D_ROOT_SIGNATURE_VERSION kHighestRootSignatureVersion = D3D_ROOT_SIGNATURE_VERSION_1_1;

// DEBUG: every distinct kind of view the title makes (view kind, dimension and format; resource dimension, format,
// flags and samples; no description), once, in <BOOTYTRAP_CAPTURE_DIR>/views.log; errors.log says which were refused
template <typename Desc>
void view_census(const char* kind, ID3D12Resource* resource, const Desc* desc) {
    if (!resource) return;
    const D3D12_RESOURCE_DESC rd = resource->GetDesc();
    char key[200];
    if (desc)
        std::snprintf(key, sizeof(key), "%s dimension %d format %d | resource dimension %d format %d flags 0x%x samples %u",
                      kind, int(desc->ViewDimension), int(desc->Format), int(rd.Dimension), int(rd.Format),
                      unsigned(rd.Flags), unsigned(rd.SampleDesc.Count));
    else
        std::snprintf(key, sizeof(key), "%s no description | resource dimension %d format %d flags 0x%x samples %u",
                      kind, int(rd.Dimension), int(rd.Format), unsigned(rd.Flags), unsigned(rd.SampleDesc.Count));
    static std::mutex mutex;
    static std::set<std::string> seen;
    static std::FILE* file =
        sw::is_set(sw::CAPTURE_DIR)
            ? std::fopen((sw::get(sw::CAPTURE_DIR) + bootytrap::log::kSeparator + "views.log").c_str(), "a")
            : nullptr;
    std::lock_guard lock(mutex);
    if (!file || !seen.insert(key).second) return;
    std::fprintf(file, "%s\n", key);
    std::fflush(file);
}
void log_once(const char* what, int value);
void report_subgroup_unavailable(const bootytrap::ShaderEntry& entry, const bootytrap::SubgroupRequest& request,
                                 const bootytrap::SubgroupSizeCaps& caps);
struct FragmentSpecialization {
    VkSpecializationMapEntry entries[9]{};
    VkBool32 values[9]{};
    VkSpecializationInfo info{};
};
// The pixel stage's specialization: the quad mask and the targets written with 32-bit exports; null for neither
const VkSpecializationInfo* fragment_specialization(FragmentSpecialization& s, bool quad_mask,
                                                    std::uint32_t wide_targets);
bool wide_export_format(VkFormat format);
bool spirv_side_effects(const std::vector<std::uint32_t>& words);
void post_idle_compile(std::function<void()> task);
bool rect_geometry_shader(const std::vector<std::uint32_t>& vs, std::vector<std::uint32_t>& out, std::string& why);

struct Format {
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspects = 0;
    bool typeless = false;  // created with MUTABLE_FORMAT so typed views can reinterpret it
    bool d24_as_float = false;  // D24_UNORM_S8_UINT stored as D32_SFLOAT_S8_UINT (no D24 on the GPU)
    bool d24 = false;           // a D24_UNORM_S8_UINT family format, native or stored as D32
    bool r9g9b9e5_as_r32_uint = false;  // R9G9B9E5_SHAREDEXP UAV stored as mutable R32_UINT (no E5B9G9R9 storage)
    // A 96-bit R32G32B32 format, held in the R32G32B32A32 image `format` names (ResourceBinding::rgb96).
    bool rgb96 = false;
};

// The console's own depth-stencil family (Xbox One/Series DXGI values past the PC ones): 16-bit depth with 8-bit
// stencil, its depth plane as a shader resource and its stencil plane. PC D3D12 has no such format; the layer stores
// it as D16_UNORM_S8_UINT (RADV has it on RDNA2), as D32_SFLOAT_S8_UINT where that is not usable. Its views and casts
// follow the D24S8 family's rules (R24_UNORM_X8_TYPELESS, X24_TYPELESS_G8_UINT).
constexpr DXGI_FORMAT kXboxD16S8 = DXGI_FORMAT(118), kXboxR16X8 = DXGI_FORMAT(119), kXboxX16G8 = DXGI_FORMAT(120);
Format vulkan_format(DXGI_FORMAT format, bool depth);
Format texture_storage_format(DXGI_FORMAT format, bool depth);
VkFormat rgb96_named_format(VkFormat image_view_format);
VkFormat rgb96_view_format(VkFormat image_format, std::uint32_t gfx10_format);
bootytrap::BlockFormat footprint_block(const Format& format, VkImageAspectFlags aspect);
bool rgb96_refused(const D3D12_RESOURCE_DESC& desc);
bool alpha_unused(DXGI_FORMAT format);
bool rgba8_any_order(DXGI_FORMAT format);
UINT16 full_mips(UINT64 width, UINT height, UINT depth);
bool xr_bias_compatible(const D3D12_RESOURCE_DESC& desc);

// The Xbox tiled layout word (slot 76, docs/d3d12_vulkan.md section 4.2) is outside D3D12_TEXTURE_LAYOUT's
// enumerators, so compare as an integer.
constexpr UINT kXboxTiledLayout = 0x101;
bool is_tiled_layout(D3D12_TEXTURE_LAYOUT layout);
bootytrap::TargetView volume_rtv(bootytrap::ResourceId id, const D3D12_RESOURCE_DESC& resource,
                               const D3D12_RENDER_TARGET_VIEW_DESC* view);
bootytrap::TargetView line_target_view(bootytrap::ResourceId id, const D3D12_RESOURCE_DESC& resource,
                                     UINT mip, UINT first_layer, UINT layer_count);
UINT view_slices(const D3D12_RESOURCE_DESC& resource, UINT first_layer, UINT layer_count);

// Per distinct shader bytecode the engine passes (an SGD5 record, a DXBC container or a bare FSSM blob): what pipeline
// creation reads from it, worked out once. The title describes ~70,000 pipelines at boot over far fewer shaders, and each
// stage cost two inflations (SGD5 record, then XBCH) and a SHA-256 of the program, ~0.35 ms, on every pipeline.
struct ShaderInfo {
    std::size_t container_size = 0;   // the unpacked container's bytes, as the cached-PSO key counts them
    bool keyed_by_checksum = false;   // a DXBC container with a checksum at bytes 4..19 (key_shader)
    std::array<std::uint8_t, 16> checksum{};
    std::uint64_t fnv = 0;            // FNV-1a of the container when it has no checksum
    int program_kind = -1;            // dxil_program_kind of the container
    std::string fssm_sha256;          // empty: the bytecode holds no FSSM program
    mutable std::mutex fssm_mutex;
    mutable std::shared_ptr<const std::vector<std::uint8_t>> fssm;  // made on first use: shaders reading their code
};
extern std::atomic<std::uint64_t> g_shader_info_lookups, g_shader_info_made;
const ShaderInfo* shader_info(const D3D12_SHADER_BYTECODE& code);
std::shared_ptr<const std::vector<std::uint8_t>> shader_fssm(const ShaderInfo& info, const D3D12_SHADER_BYTECODE& code);

// DEBUG: pipeline creation cost at boot (sp70: ~70,000 PSOs before the first UI). One line every 5,000 creations.
struct PsoTimer {
    const int kind;  // 0 graphics, 1 compute
    const bool on = sw::get(sw::REPORTS);
    const ULONGLONG start = rt::os::tick_ms();
    std::int64_t t0 = 0;
    explicit PsoTimer(int k) : kind(k) {
        if (on) t0 = rt::os::qpc();
    }
    ~PsoTimer() {
        if (!on) return;
        static std::atomic<std::uint64_t> count[2]{}, ns[2]{};
        ns[kind] += std::uint64_t(rt::os::qpc_seconds(rt::os::qpc() - t0) * 1e9);
        const std::uint64_t n = ++count[kind];
        if ((count[0] + count[1]) % 5000 == 0)
            BT_INFO("d3d12", "pipelines created: %llu graphics (mean %.0f us), %llu compute (mean %.0f us); shader "
                    "records %llu made of %llu looked up\n", (unsigned long long)count[0].load(),
                    count[0] ? double(ns[0]) / 1e3 / double(count[0]) : 0.0, (unsigned long long)count[1].load(),
                    count[1] ? double(ns[1]) / 1e3 / double(count[1]) : 0.0,
                    (unsigned long long)g_shader_info_made.load(), (unsigned long long)g_shader_info_lookups.load());
        (void)n;
    }
};
VkPipelineLayout shared_pipeline_layout(VkDevice device, PFN_vkCreatePipelineLayout create, VkShaderStageFlags push_stages,
                                        VkDescriptorSetLayout set0,
                                        std::uint32_t push_bytes = bootytrap::kUserDataBytes);

// What graphics pipeline creation checks in a library module, read once per module instead of copying its words on
// every pipeline (~450 KiB a module, two stages a pipeline, ~70,000 pipelines at boot).
struct ModuleFacts {
    bool loaded = false;
    bootytrap::conservative_raster::InnerCoverageRequirements inner{};
    bool writable_storage = false;
};
ModuleFacts module_facts(const bootytrap::ShaderLibrary& library, const bootytrap::ShaderEntry& entry);

// The UNORM twin of an 8-bit sRGB format, the format its storage views take (no GPU stores to sRGB, and D3D12 names
// the UNORM format for a UAV of an sRGB texture); any other format is its own.
constexpr VkFormat srgb_storage_format(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default: return format;
    }
}
extern std::atomic<bool> a_unorm_attachments;
extern std::atomic<bool> r64_atomic_views;
extern std::atomic<bool> r32_uint_e5_views;
extern thread_local bool creating_depth_twin;
bool lists_e5_views(const D3D12_RESOURCE_DESC& desc);
bool lists_srgb_twin(const D3D12_RESOURCE_DESC& desc, VkFormat format);

// ClearUnorderedAccessView* with rectangles clears through an attachment (vkCmdClearAttachments).
struct TextureCreateInfo {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    VkImageFormatListCreateInfo format_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    std::array<VkFormat, 2> view_formats{};

    TextureCreateInfo(const D3D12_RESOURCE_DESC& desc, const Format& format, bool attachment_usable) {
        const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const bool one_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        info.flags = format.typeless ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        if (volume && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
            info.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        info.imageType = volume ? VK_IMAGE_TYPE_3D : one_d ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D;
        info.format = format.format;
        info.extent = {std::uint32_t(desc.Width), one_d ? 1u : desc.Height,
                       volume ? UINT(desc.DepthOrArraySize) : 1u};
        info.mipLevels = desc.MipLevels;
        info.arrayLayers = volume ? 1 : desc.DepthOrArraySize;
        info.samples = VkSampleCountFlagBits(std::max(1u, desc.SampleDesc.Count));
        info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) info.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        // No B8G8R8X8 view is ever a UAV, so its typeless family needs no storage usage (not every GPU has it for BGRA8).
        if ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && !alpha_unused(desc.Format)) {
            info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            if (!volume && info.samples == VK_SAMPLE_COUNT_1_BIT && attachment_usable)
                info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        if (!(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        // The image keeps its sRGB format everywhere but in its storage and UNORM render-target views.
        if (lists_srgb_twin(desc, format.format) && !format.r9g9b9e5_as_r32_uint) {
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            view_formats = {format.format, srgb_storage_format(format.format)};
            format_list.viewFormatCount = 2;
            format_list.pViewFormats = view_formats.data();
            info.pNext = &format_list;
        }
        // No format list: RADV then keeps the image uncompressed. With {R8, A8} listed it compressed it (DCC), and the
        // 16x16 blocks an A8 view drew whole read back as zero through R8 (sp26-sp29: Scaleform's gradient mask kept
        // only the blocks its quad half covered, a hollow frame, and the legal text was cut to it).
        if (desc.Format == DXGI_FORMAT_A8_UNORM && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
            a_unorm_attachments.load(std::memory_order_relaxed))
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        // A 2D R32G32_UINT UAV may take 64-bit image atomics (D3D12 SM 6.6): mutable with R64_UINT, its r64ui view
        if ((info.usage & VK_IMAGE_USAGE_STORAGE_BIT) && format.format == VK_FORMAT_R32G32_UINT && !volume && !one_d &&
            info.samples == VK_SAMPLE_COUNT_1_BIT && r64_atomic_views.load(std::memory_order_relaxed)) {
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            view_formats = {VK_FORMAT_R32G32_UINT, VK_FORMAT_R64_UINT};
            format_list.viewFormatCount = 2;
            format_list.pViewFormats = view_formats.data();
            info.pNext = &format_list;
        }
        if (format.r9g9b9e5_as_r32_uint) {
            // R32_UINT owns storage and attachment usages; E5B9G9R9 views restrict usage to SAMPLED_BIT.
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            view_formats = {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
            format_list.viewFormatCount = 2;
            format_list.pViewFormats = view_formats.data();
            info.pNext = &format_list;
        }
        if (lists_e5_views(desc)) {
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            view_formats = {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
            format_list.viewFormatCount = 2;
            format_list.pViewFormats = view_formats.data();
            info.pNext = &format_list;
        }
    }

    TextureCreateInfo(const TextureCreateInfo&) = delete;
    TextureCreateInfo& operator=(const TextureCreateInfo&) = delete;
};
}  // namespace vkd
}  // namespace rt::d3d12
