// Replay internals: prepared commands, clear colours, view ranges, barriers, copies, resolves and UAV clears.
#pragma once

#include "vulkan/replay_barriers.h"
#include "vulkan/replay_pipelines.h"
#include "vulkan/replay_functions.h"
#include "vulkan/command_list.h"
#include "vulkan/depth24.h"
#include "vulkan/uav_clear.h"
#include "vulkan/vulkan_predicate.h"
#include "vulkan/vulkan_predicated_copy.h"
#include "vulkan/vulkan_indirect_dispatch_count.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace bootytrap {

namespace detail {

struct QueryResolveRun {
    VkQueryPool pool = VK_NULL_HANDLE;    // null: zero fill for queries that were never ended
    std::uint32_t first = 0;
    std::uint32_t count = 0;
    VkDeviceSize offset = 0;
    bool sum = false;
    // Statistics segments: the mesh-compatible pool and the kind of each segment (OcclusionSegmentPool::mesh).
    VkQueryPool mesh_pool = VK_NULL_HANDLE;
    const std::uint8_t* mesh = nullptr;
};

struct PreparedQuery {
    static constexpr std::uint32_t no_segment = UINT32_MAX;
    std::size_t command = 0;
    QueryPool* heap = nullptr;
    bool statistics_active = false;
    std::uint32_t begin_segment = no_segment;
    std::uint32_t end_segment = no_segment;
    std::uint32_t first_result = 0;
    std::uint32_t result_count = 0;
    // A pipeline-statistics query split around the helpers it contains (plan_statistics_segments): the physical
    // statistics segment this command ends or begins, and for its EndQuery the segments that hold its result.
    std::uint32_t statistics_end = no_segment;
    std::uint32_t statistics_begin = no_segment;
    std::uint32_t statistics_first = 0;
    std::uint32_t statistics_count = 0;
    std::vector<QueryResolveRun> resolves;
};

struct Prepared {
    // Helper commands split the active statistics query just like query resolves, and so does a draw whose kind (mesh
    // or vertex) differs from the draws before it in the current segment (plan_statistics_segments, D3D-291).
    std::uint32_t statistics_end = PreparedQuery::no_segment;
    std::uint32_t statistics_begin = PreparedQuery::no_segment;
    PredicateCapture predicate;
    std::vector<PredicatedCopyDispatch> predicated_copy;
    CountedDispatch counted_dispatch;
    ResourceBinding binding;
    VkImageSubresourceRange range{};  // the barrier range, or the cleared view (cleared aspects only)
    VkImageView view = VK_NULL_HANDLE;
    VkFormat clear_format = VK_FORMAT_UNDEFINED; // The clear view format (RTV or reinterpreted UAV), without changing the resource binding.
    std::vector<VkClearRect> rects;   // rectangle clears, clipped to the mip
    bool skip = false;                // every rectangle was empty
    ResourceBinding source;                   // copies: the source resource
    VkImageSubresourceRange source_range{};   // copies: the source subresources (range: the destination's)
    std::vector<VkBufferCopy> buffer_copies;
    std::vector<VkBufferImageCopy> buffer_image_copies;  // one direction, given by which side is an image
    VkBuffer tile_scratch = VK_NULL_HANDLE;            // CopyTiles with a byte-unaligned linear buffer offset
    std::vector<VkBufferCopy> tile_rows;
    std::vector<VkImageCopy> image_copies;
    bool same_copy_subresource = false;
    VkImageResolve resolve{};  // resolves
    // Depth or stencil resolves: the mode, and the destination view (`view` is the source's).
    VkResolveModeFlagBits resolve_mode = VK_RESOLVE_MODE_NONE;
    VkImageView resolve_view = VK_NULL_HANDLE;
    // Set: the resolve runs in this render pass and framebuffer instead of a dynamic-rendering scope.
    VkRenderPass resolve_pass = VK_NULL_HANDLE;
    VkFramebuffer resolve_framebuffer = VK_NULL_HANDLE;
    bool has_depth24 = false;  // a depth plane copy of a depth24_as_float texture: convert through depth24
                               // (or a copy of an rgb96 texture: repacked by the same pass)
    std::uint32_t rgb96_row_words = 0;    // an rgb96 footprint: words between its rows and between its slices
    std::uint32_t rgb96_slice_words = 0;
    Depth24Job depth24;                    // the whole copy: where its scratch floats are
    std::vector<Depth24Job> depth24_parts;  // the dispatches that convert it
    // A depth <-> colour copy: the source into `staged` (image to buffer), then `staged` into the destination.
    VkBuffer staged = VK_NULL_HANDLE;
    std::vector<VkBufferImageCopy> staged_reads, staged_writes;
    std::vector<VkImageSubresourceRange> discards;  // DiscardResource: the subresources to discard
    VkBuffer write_buffer = VK_NULL_HANDLE;          // WriteBufferImmediate: where the address lands
    VkDeviceSize write_offset = 0;
    uav_clear::Element element;                      // unordered-access clears: one element of the view's format
    VkClearColorValue clear_color{};                 // ... the value that writes it into the image
    std::vector<std::array<VkDeviceSize, 2>> fills;  // ... buffer byte ranges, offset and size
    VkBuffer fill_scratch = VK_NULL_HANDLE;         // short buffer clears: one repeated 8-byte pattern
    VkDeviceSize fill_scratch_offset = 0;
    QueryPool* queries = nullptr;  // query commands: the heap
    ComputePipeline pipeline;  // dispatches
    std::uint32_t draw = 0;    // draws: its PreparedDraw in PreparedList::draws
    VkAccelerationStructureKHR accel_dst = VK_NULL_HANDLE;
    VkDeviceAddress khr_instances = 0;  // staged ARRAY_OF_POINTERS instance list for a KHR TLAS; 0: use the VA directly
    std::uint64_t xdxr_bytes = 0;     // CopyAccelerationStructure: the most bytes the copy may write
    VkBuffer memory_src = VK_NULL_HANDLE, memory_dst = VK_NULL_HANDLE;  // CopyMemory: where its VAs land
    VkDeviceSize memory_src_offset = 0, memory_dst_offset = 0;
    VkAccelerationStructureKHR accel_src = VK_NULL_HANDLE;

    // Back to a default entry, keeping the vectors' storage: prepare refills every command's entry on every
    // ExecuteCommandLists, and destroying and copying them was a share of its time (sp650). A vector member not
    // listed here is still reset, only without its storage kept.
    void reset() {
        auto v0 = std::move(predicated_copy);
        auto v1 = std::move(rects);
        auto v2 = std::move(buffer_copies);
        auto v3 = std::move(buffer_image_copies);
        auto v4 = std::move(tile_rows);
        auto v5 = std::move(image_copies);
        auto v6 = std::move(depth24_parts);
        auto v7 = std::move(staged_reads);
        auto v8 = std::move(staged_writes);
        auto v9 = std::move(discards);
        auto v10 = std::move(fills);
        *this = Prepared{};
        const auto keep = [](auto& member, auto& storage) {
            storage.clear();
            member = std::move(storage);
        };
        keep(predicated_copy, v0);
        keep(rects, v1);
        keep(buffer_copies, v2);
        keep(buffer_image_copies, v3);
        keep(tile_rows, v4);
        keep(image_copies, v5);
        keep(depth24_parts, v6);
        keep(staged_reads, v7);
        keep(staged_writes, v8);
        keep(discards, v9);
        keep(fills, v10);
    }
};

inline constexpr std::size_t max_render_targets = 8;  // D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT

// What a draw needs beyond Prepared, kept apart in PreparedList::draws: every command's entry is refilled on every
// ExecuteCommandLists, and most commands are not draws.
struct PreparedDraw {
    struct Attachment {
        ResourceBinding binding;
        ResourceId id = 0;
        VkImageSubresourceRange range{};
        VkImageView view = VK_NULL_HANDLE;
    };
    // The context's pipeline: alive while the list is prepared and emitted (VulkanQueue::execute holds the resource
    // lock across both), so it is not copied.
    const GraphicsPipeline* graphics = nullptr;
    VkPipeline pipeline = VK_NULL_HANDLE;  // graphics->pipeline, or its variant for the slots the draw leaves unbound
    std::vector<Attachment> colors;  // by slot; id 0 = unbound
    Attachment depth;
    std::vector<VkBuffer> vertex_buffers;
    std::vector<VkDeviceSize> vertex_offsets, vertex_sizes, vertex_strides;
    VkBuffer index_buffer = VK_NULL_HANDLE;
    VkDeviceSize index_offset = 0;
    VkIndexType index_type = VK_INDEX_TYPE_UINT16;
    VkExtent2D area{};
    std::uint32_t layers = 1;  // the fewest layers any bound attachment view has

    // Back to a new draw's state, keeping the vectors' storage.
    void reset() {
        graphics = nullptr;
        pipeline = VK_NULL_HANDLE;
        colors.clear();
        depth = {};
        vertex_buffers.clear();
        vertex_offsets.clear();
        vertex_sizes.clear();
        vertex_strides.clear();
        index_buffer = VK_NULL_HANDLE;
        index_offset = 0;
        index_type = VK_INDEX_TYPE_UINT16;
        area = {};
        layers = 1;
    }
};

// D3D converts a float clear value to a normalised format by rounding to nearest even, so an exact tie goes to the
// even neighbour (0.5 on 8 bits is 128). Vulkan leaves the rounding of ties to the GPU, and NVIDIA writes 127, one
// step below WARP and AMD. The value is rounded here and handed over as the exact fraction, which no GPU rounds
// differently. NaN is 0 and values outside 0..1 clamp, as in D3D.
//
// Ties go to even whatever the thread's floating-point rounding mode: std::nearbyint follows it, so a game that
// changes the mode would round differently. floor() does not depend on it, and x + 0.5 is exact here (x is at most
// a float times 65535, well inside a double's 53 bits).
inline double round_half_even(double x) {
    const double r = std::floor(x + 0.5);
    return r - x == 0.5 && std::fmod(r, 2.0) != 0.0 ? r - 1.0 : r;
}

inline float quantize_unorm(float value, double maximum) {
    if (!(value > 0.0f)) return 0.0f;
    if (value >= 1.0f) return 1.0f;
    return static_cast<float>(round_half_even(double(value) * maximum) / maximum);
}

// The same for a signed normalised format: -1..1 on a scale of 127 (8 bits) or 32767 (16 bits), where D3D writes -1.0
// as -127 and ties go to the even neighbour.
inline float quantize_snorm(float value, double maximum) {
    if (!(value > -1.0f)) return value != value ? 0.0f : -1.0f;
    if (value >= 1.0f) return 1.0f;
    return static_cast<float>(round_half_even(double(value) * maximum) / maximum);
}

// ClearRenderTargetView takes FLOATs even for integer RTVs. Windows D3D12 (WARP and AMD) clamps to the
// component range and truncates fractions. Vulkan instead interprets the matching union member as an integer
// already; copying float bits changes the value without a validation error. The normalised formats are rounded like
// D3D (quantize_unorm, quantize_snorm).
inline VkClearColorValue render_target_clear_color(VkFormat format, const ClearColor& input) {
    // Integer formats convert the float numerically: NaN maps to zero, values below the range clamp to the low
    // end, positive overflow (and +infinity) to the high end, and fractions truncate toward zero. Unsigned uses
    // uint32, signed int32. A2B10G10R10 clamps RGB to 10 bits and alpha (channel 3) to 2 bits.
    constexpr double u32_max = 4294967295.0, s32_min = -2147483648.0, s32_max = 2147483647.0;
    double low = 0, high = 0, alpha_high = 0;
    bool is_integer = true, is_signed = false;
    std::array<double, 4> unorm{};  // the largest value of each normalised channel; 0 leaves the channel to the GPU
    double snorm = 0;               // the largest value of a signed normalised format
    switch (format) {
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8B8A8_UINT: high = 255; break;
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16B16A16_UINT: high = 65535; break;
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32B32A32_UINT: high = u32_max; break;
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: high = 1023; alpha_high = 3; break;
    case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R8G8B8A8_SINT: low = -128; high = 127; is_signed = true; break;
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16B16A16_SINT: low = -32768; high = 32767; is_signed = true; break;
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32B32A32_SINT: low = s32_min; high = s32_max; is_signed = true; break;
    case VK_FORMAT_R8_SNORM:
    case VK_FORMAT_R8G8_SNORM:
    case VK_FORMAT_R8G8B8A8_SNORM: is_integer = false; snorm = 127; break;
    case VK_FORMAT_R16_SNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16B16A16_SNORM: is_integer = false; snorm = 32767; break;
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_UNORM: is_integer = false; unorm = {255, 255, 255, 255}; break;
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_SRGB:  // the colour channels go through the sRGB curve on the GPU
        is_integer = false;
        unorm = {0, 0, 0, 255};
        break;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: is_integer = false; unorm = {1023, 1023, 1023, 3}; break;
    case VK_FORMAT_R16_UNORM:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16B16A16_UNORM: is_integer = false; unorm = {65535, 65535, 65535, 65535}; break;
    default: is_integer = false; break;
    }
    if (format != VK_FORMAT_A2B10G10R10_UINT_PACK32) alpha_high = high;
    VkClearColorValue value{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (!is_integer) {
            if (snorm != 0) value.float32[i] = quantize_snorm(input[i], snorm);
            else value.float32[i] = unorm[i] != 0.0 ? quantize_unorm(input[i], unorm[i]) : input[i];
            continue;
        }
        const double maximum = i == 3 ? alpha_high : high;
        const double v = double(input[i]);
        // In range the cast truncates toward zero; out-of-range values never reach a float-to-int cast.
        const double clamped = v != v ? 0.0 : v <= low ? low : v >= maximum ? maximum : v;
        if (is_signed) value.int32[i] = static_cast<std::int32_t>(clamped);
        else value.uint32[i] = static_cast<std::uint32_t>(clamped);
    }
    return value;
}

// The DXGI typeless family a color view format belongs to, by the Vulkan formats the layer maps its members to: the
// same nonzero number for formats one typeless resource can be viewed as, 0 for a format of no such family.
inline int typeless_view_family(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT: return 1;
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB: return 2;
    case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT: return 3;
    case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: return 4;
    case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT: return 5;
    case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: return 6;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 7;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT: return 8;
    case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: return 9;
    case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16_SINT: return 10;
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: return 11;
    default: return 0;
    }
}

// The RGBA8 and BGRA8 UNORM and SRGB formats: a castable-format list may cross between the two channel orders.
inline bool rgba8_any_order(VkFormat format) {
    return format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_R8G8B8A8_SRGB ||
           format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
}

// The format a color view clears or renders in. A view of the resource's own format keeps it (a typeless resource
// has none, so it needs an explicit one). A typeless resource, or one created with a castable-format list (its image
// is mutable and lists the view formats), may be viewed in another format of its family: the image is mutable, so
// the view reinterprets its bits (D3D-275; before it only the RGBA8 family was). A castable RGBA8 or BGRA8 image may
// also be viewed in the other channel order, which the device let through only when the list names it. A volume
// keeps its own format.
inline VkFormat color_view_format(const ResourceBinding& resource, const TargetView& target) {
    if (target.format == ColorViewFormat::resource)
        return resource.typeless ? VK_FORMAT_UNDEFINED : resource.format;
    const auto format = static_cast<VkFormat>(target.format);
    const int family = typeless_view_family(format);
    if (!family) return VK_FORMAT_UNDEFINED;
    if (format == resource.unorm_twin) return format;
    if (!resource.typeless && !resource.castable_view_formats)
        return format == resource.format ? format : VK_FORMAT_UNDEFINED;
    const bool other_order = resource.castable_view_formats && rgba8_any_order(format) &&
                             rgba8_any_order(resource.format);
    if ((family != typeless_view_family(resource.format) && !other_order) || resource.volume || resource.depth != 1)
        return VK_FORMAT_UNDEFINED;
    return format;
}

inline bool view_range(const ResourceBinding& resource, const TargetView& view, VkImageAspectFlags aspects,
                       VkImageSubresourceRange& out) {
    if (view.mip >= resource.mip_levels) return false;
    if (resource.volume) {
        const auto depth = std::max(1u, resource.depth >> view.mip);
        if (aspects != VK_IMAGE_ASPECT_COLOR_BIT || view.first_layer >= depth ||
            !view.layer_count || view.layer_count > depth - view.first_layer) return false;
        // Layouts and transfers address one array layer for the whole 3D mip.
        out = {aspects, view.mip, 1, 0, 1};
        return true;
    }
    if (view.first_layer >= resource.array_layers || view.layer_count > resource.array_layers - view.first_layer)
        return false;
    out = {aspects, view.mip, 1, view.first_layer, view.layer_count};
    return true;
}

// Without separate depth/stencil layouts both planes of a combined image move together.
inline VkImageSubresourceRange planes_for_layout(const ResourceBinding& resource, VkImageSubresourceRange range,
                                                 bool separate) {
    if (two_planes(resource) && !separate) range.aspectMask = depth_stencil_aspects;
    return range;
}

inline VkExtent2D mip_extent(const ResourceBinding& resource, std::uint32_t mip) {
    return {std::max(1u, resource.width >> mip), std::max(1u, resource.height >> mip)};
}

// Into `out`, replacing what it held: a kept PreparedList entry reuses the vector's storage.
inline void clip(std::span<const Rect> rects, VkExtent2D extent, std::uint32_t layers, std::vector<VkClearRect>& out) {
    out.clear();
    for (const Rect& r : rects) {
        const std::int64_t left = std::max<std::int64_t>(r.left, 0), top = std::max<std::int64_t>(r.top, 0);
        const std::int64_t right = std::min<std::int64_t>(r.right, extent.width);
        const std::int64_t bottom = std::min<std::int64_t>(r.bottom, extent.height);
        if (right <= left || bottom <= top) continue;
        out.push_back({{{std::int32_t(left), std::int32_t(top)}, {std::uint32_t(right - left), std::uint32_t(bottom - top)}},
                       0, layers});
    }
}

inline constexpr VkPipelineStageFlags2 queue_stages_copy =
    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT |
    VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
inline constexpr VkPipelineStageFlags2 queue_stages_compute =
    queue_stages_copy | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
    VK_PIPELINE_STAGE_2_CLEAR_BIT;

inline void restrict_to_queue(const ReplayFunctions& vk, VkPipelineStageFlags2& stages, VkAccessFlags2& access) {
    if (!vk.queue_stages) return;
    VkAccessFlags2 allowed = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT |
                             VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT |
                             VK_ACCESS_2_HOST_WRITE_BIT;
    if (vk.queue_stages & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
        allowed |= VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_UNIFORM_READ_BIT |
                   VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    stages &= vk.queue_stages;
    if (!stages) stages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    access &= allowed;
}

inline void restrict_to_queue(const ReplayFunctions& vk, VkPipelineStageFlags& stages, VkAccessFlags& access) {
    if (!vk.queue_stages) return;
    VkPipelineStageFlags2 s2 = stages;
    VkAccessFlags2 a2 = access;
    restrict_to_queue(vk, s2, a2);
    stages = static_cast<VkPipelineStageFlags>(s2 & 0xFFFFFFFFull);
    access = static_cast<VkAccessFlags>(a2 & 0xFFFFFFFFull);
}

// A D3D12 barrier on a volume mip covers every W slice, including on devices with maintenance9.
inline VkImageSubresourceRange layout_range(const ResourceBinding& resource, VkImageSubresourceRange range) {
    if (resource.volume) range.layerCount = VK_REMAINING_ARRAY_LAYERS;
    return range;
}

inline void image_barrier(const ReplayFunctions& vk, VkCommandBuffer command_buffer, const ResourceBinding& resource,
                          const VkImageSubresourceRange& range, VkImageLayout old_layout, VkImageLayout new_layout,
                          VkAccessFlags src_access, VkPipelineStageFlags src_stages, VkAccessFlags dst_access,
                          VkPipelineStageFlags dst_stages) {
    restrict_to_queue(vk, src_stages, src_access);
    restrict_to_queue(vk, dst_stages, dst_access);
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = resource.image;
    barrier.subresourceRange = layout_range(resource, range);
    vk.pipeline_barrier(command_buffer, src_stages, dst_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

inline void memory_barrier(const ReplayFunctions& vk, VkCommandBuffer command_buffer, VkAccessFlags src_access,
                           VkPipelineStageFlags src_stages, VkAccessFlags dst_access, VkPipelineStageFlags dst_stages) {
    restrict_to_queue(vk, src_stages, src_access);
    restrict_to_queue(vk, dst_stages, dst_access);
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    vk.pipeline_barrier(command_buffer, src_stages, dst_stages, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

// The current layouts of a range: from the tracker, or `assumed` for an untracked image.
inline LayoutPieces current(const LayoutTracker* tracker, ResourceId id, const VkImageSubresourceRange& range,
                            VkImageLayout assumed) {
    LayoutPieces out;
    if (!tracker || !tracker->pieces(id, range, out)) {
        out.clear();
        out.push_back({range, assumed});
    }
    return out;
}

// Zero-fills a block-compressed image range via vkCmdCopyBufferToImage from either the device's zero page
// (`vk.zero_buffer`) or a zeroed transfer-scratch chunk (`vk.copy_scratch` + `vk.fill_buffer`). Vulkan forbids
// vkCmdClearColorImage on BC formats, yet D3D12 committed resources start zeroed unless CREATE_NOT_ZEROED is set
// (D3D-220).
inline bool zero_compressed_image(const ReplayFunctions& vk, VkCommandBuffer command_buffer,
                                  const ResourceBinding& resource, const VkImageSubresourceRange& range,
                                  VkImageLayout dst_layout) {
    const BlockFormat fmt = block_format(resource.format, VK_IMAGE_ASPECT_COLOR_BIT);
    if (fmt.block < 1 || !fmt.bytes || !vk.copy_buffer_to_image) return false;
    const std::uint32_t mip_begin = range.baseMipLevel;
    const std::uint32_t mip_end =
        range.levelCount == VK_REMAINING_MIP_LEVELS ? resource.mip_levels
                                                    : std::min(resource.mip_levels, mip_begin + range.levelCount);
    const std::uint32_t layer_begin = range.baseArrayLayer;
    const std::uint32_t layer_end =
        range.layerCount == VK_REMAINING_ARRAY_LAYERS ? resource.array_layers
                                                      : std::min(resource.array_layers, layer_begin + range.layerCount);
    if (mip_begin >= mip_end || layer_begin >= layer_end) return true;

    constexpr VkDeviceSize kMaxChunk = 64u * 1024u;
    const std::uint32_t layer_count = layer_end - layer_begin;
    VkDeviceSize needed = 0;
    for (std::uint32_t mip = mip_begin; mip < mip_end; ++mip) {
        const VkExtent2D ext = mip_extent(resource, mip);
        const std::uint64_t bx = (std::uint64_t(ext.width) + fmt.block - 1) / fmt.block;
        const std::uint64_t by = (std::uint64_t(ext.height) + fmt.block - 1) / fmt.block;
        const std::uint64_t mip_d = std::max(1u, resource.depth >> mip);
        const std::uint64_t slice_bytes = bx * by * fmt.bytes;
        if (slice_bytes >= kMaxChunk || mip_d > kMaxChunk / slice_bytes ||
            layer_count > kMaxChunk / (slice_bytes * mip_d)) {
            needed = kMaxChunk;
            break;
        }
        needed = std::max<VkDeviceSize>(needed, slice_bytes * mip_d * layer_count);
    }
    if (!needed) return true;

    VkBuffer zero_buf = VK_NULL_HANDLE;
    VkDeviceSize zero_off = 0;
    VkDeviceSize zero_cap = 0;
    if (vk.zero_buffer && vk.zero_size >= fmt.bytes) {
        const VkDeviceSize align = fmt.bytes;
        const VkDeviceSize pad = (align - (vk.zero_offset % align)) % align;
        if (vk.zero_size >= pad + fmt.bytes) {
            zero_buf = vk.zero_buffer;
            zero_off = vk.zero_offset + pad;
            zero_cap = vk.zero_size - pad;
        }
    }
    if (!zero_buf && vk.copy_scratch && vk.fill_buffer) {
        // Round up to a multiple of fmt.bytes (8 or 16, always a multiple of 4 for vkCmdFillBuffer).
        const VkDeviceSize fill_bytes = ((needed + fmt.bytes - 1) / fmt.bytes) * fmt.bytes;
        VkBuffer scratch = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        if (vk.copy_scratch(fill_bytes, scratch, offset)) {
            const VkDeviceSize align = fmt.bytes;
            const VkDeviceSize pad = (align - (offset % align)) % align;
            if (fill_bytes >= pad + fmt.bytes) {
                vk.fill_buffer(command_buffer, scratch, offset + pad, fill_bytes - pad, 0);
                memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                zero_buf = scratch;
                zero_off = offset + pad;
                zero_cap = fill_bytes - pad;
            }
        }
    }
    if (!zero_buf || zero_cap < fmt.bytes) return false;

    std::vector<VkBufferImageCopy> regions;
    for (std::uint32_t mip = mip_begin; mip < mip_end; ++mip) {
        const VkExtent2D ext = mip_extent(resource, mip);
        const std::uint32_t mip_d = std::max(1u, resource.depth >> mip);
        const std::uint64_t bx_total = (std::uint64_t(ext.width) + fmt.block - 1) / fmt.block;
        const std::uint64_t by_total = (std::uint64_t(ext.height) + fmt.block - 1) / fmt.block;
        const std::uint64_t slice_bytes = bx_total * by_total * fmt.bytes;
        if (slice_bytes && slice_bytes <= zero_cap && mip_d <= zero_cap / slice_bytes &&
            layer_count <= zero_cap / (slice_bytes * mip_d)) {
            VkBufferImageCopy r{};
            r.bufferOffset = zero_off;
            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer_begin, layer_count};
            r.imageExtent = {ext.width, ext.height, mip_d};
            regions.push_back(r);
            continue;
        }
        const std::uint64_t row_bytes = bx_total * fmt.bytes;
        for (std::uint32_t layer = layer_begin; layer < layer_end; ++layer) {
            if (slice_bytes <= zero_cap) {
                const std::uint32_t slices_per_copy =
                    std::max<std::uint32_t>(1u, std::uint32_t(std::min<std::uint64_t>(mip_d, zero_cap / slice_bytes)));
                for (std::uint32_t z = 0; z < mip_d; z += slices_per_copy) {
                    VkBufferImageCopy r{};
                    r.bufferOffset = zero_off;
                    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
                    r.imageOffset = {0, 0, std::int32_t(z)};
                    r.imageExtent = {ext.width, ext.height, std::min(slices_per_copy, mip_d - z)};
                    regions.push_back(r);
                }
            } else if (row_bytes <= zero_cap) {
                const std::uint32_t rows_per_copy =
                    std::max<std::uint32_t>(1u, std::uint32_t(std::min<std::uint64_t>(by_total, zero_cap / row_bytes)));
                for (std::uint32_t z = 0; z < mip_d; ++z) {
                    for (std::uint64_t y_blk = 0; y_blk < by_total; y_blk += rows_per_copy) {
                        const std::uint32_t oy = std::uint32_t(y_blk * fmt.block);
                        const std::uint32_t eh = std::min<std::uint32_t>(rows_per_copy * fmt.block, ext.height - oy);
                        VkBufferImageCopy r{};
                        r.bufferOffset = zero_off;
                        r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
                        r.imageOffset = {0, std::int32_t(oy), std::int32_t(z)};
                        r.imageExtent = {ext.width, eh, 1};
                        regions.push_back(r);
                    }
                }
            } else {
                const std::uint32_t cols_per_copy =
                    std::max<std::uint32_t>(1u, std::uint32_t(std::min<std::uint64_t>(bx_total, zero_cap / fmt.bytes)));
                for (std::uint32_t z = 0; z < mip_d; ++z) {
                    for (std::uint64_t y_blk = 0; y_blk < by_total; ++y_blk) {
                        const std::uint32_t oy = std::uint32_t(y_blk * fmt.block);
                        const std::uint32_t eh = std::min<std::uint32_t>(fmt.block, ext.height - oy);
                        for (std::uint64_t x_blk = 0; x_blk < bx_total; x_blk += cols_per_copy) {
                            const std::uint32_t ox = std::uint32_t(x_blk * fmt.block);
                            const std::uint32_t ew =
                                std::min<std::uint32_t>(cols_per_copy * fmt.block, ext.width - ox);
                            VkBufferImageCopy r{};
                            r.bufferOffset = zero_off;
                            r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1};
                            r.imageOffset = {std::int32_t(ox), std::int32_t(oy), std::int32_t(z)};
                            r.imageExtent = {ew, eh, 1};
                            regions.push_back(r);
                        }
                    }
                }
            }
        }
    }
    if (!regions.empty())
        vk.copy_buffer_to_image(command_buffer, zero_buf, resource.image, dst_layout,
                                std::uint32_t(regions.size()), regions.data());
    return true;
}

// Images registered with the tracker in UNDEFINED have never been used. D3D12 committed resources start zeroed,
// so each such piece is zero-filled (clear for uncompressed images, zero-buffer copy for block-compressed formats
// when a zero page or transfer scratch is available) and moved to `layout`, the layout the operation about to run
// expects; with not_zeroed, it is only moved. The tracker records it.
inline void initialize(const ReplayFunctions& vk, VkCommandBuffer command_buffer, const ResourceBinding& resource,
                       ResourceId id, LayoutPieces& pieces, VkImageLayout layout, LayoutTracker* tracker) {
    constexpr VkAccessFlags any_memory = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    for (auto& piece : pieces) {
        if (piece.layout != VK_IMAGE_LAYOUT_UNDEFINED) continue;
        const BlockFormat fmt = block_format(resource.format, VK_IMAGE_ASPECT_COLOR_BIT);
        const bool color = piece.range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT;
        const bool can_clear = !vk.queue_stages || ((vk.queue_stages & VK_PIPELINE_STAGE_2_CLEAR_BIT) && color);
        const bool compressed = fmt.block > 1 || (!can_clear && color);
        if (resource.not_zeroed || (!can_clear && !color)) {
            if (!resource.not_zeroed)
                BT_WARN_FIRST(1, "replay", "first use: depth/stencil image not zeroed (queue cannot clear)\n");
            image_barrier(vk, command_buffer, resource, piece.range, VK_IMAGE_LAYOUT_UNDEFINED, layout, 0,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, any_memory, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        } else if (compressed) {
            const bool can_zero =
                vk.copy_buffer_to_image &&
                ((vk.zero_buffer && vk.zero_size >= fmt.bytes) || (vk.copy_scratch && vk.fill_buffer));
            if (can_zero) {
                const VkImageLayout dst = image_layout(resource, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                image_barrier(vk, command_buffer, resource, piece.range, VK_IMAGE_LAYOUT_UNDEFINED, dst, 0,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT);
                const bool zeroed = zero_compressed_image(vk, command_buffer, resource, piece.range, dst);
                image_barrier(vk, command_buffer, resource, piece.range, dst, layout,
                              zeroed ? VK_ACCESS_TRANSFER_WRITE_BIT : 0,
                              zeroed ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, any_memory,
                              VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            } else {
                BT_WARN_FIRST(1, "replay", "first use: compressed image not zeroed (no zero buffer or scratch)\n");
                image_barrier(vk, command_buffer, resource, piece.range, VK_IMAGE_LAYOUT_UNDEFINED, layout, 0,
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, any_memory, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            }
        } else {
            const VkImageLayout dst = image_layout(resource, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            image_barrier(vk, command_buffer, resource, piece.range, VK_IMAGE_LAYOUT_UNDEFINED, dst, 0,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT);
            if (piece.range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) {
                const VkClearColorValue zero{};
                vk.clear_color_image(command_buffer, resource.image, dst, &zero, 1, &piece.range);
            } else {
                const VkClearDepthStencilValue zero{};
                vk.clear_depth_stencil_image(command_buffer, resource.image, dst, &zero, 1, &piece.range);
            }
            image_barrier(vk, command_buffer, resource, piece.range, dst, layout, VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, any_memory, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }
        piece.layout = layout;
        if (tracker) tracker->set(id, piece.range, layout);
    }
}

inline bool within(std::uint64_t offset, std::uint64_t size, std::uint64_t total) {
    return offset <= total && size <= total - offset;
}

inline VkDeviceSize indirect_record_size(IndirectKind kind) {
    switch (kind) {
    case IndirectKind::draw: return sizeof(VkDrawIndirectCommand);
    case IndirectKind::draw_indexed: return sizeof(VkDrawIndexedIndirectCommand);
    case IndirectKind::dispatch: return sizeof(VkDispatchIndirectCommand);
    case IndirectKind::dispatch_mesh: return sizeof(VkDrawMeshTasksIndirectCommandEXT);
    }
    return 0;
}

inline bool indirect_range(const ResourceBinding& binding, VkDeviceSize offset, VkDeviceSize bytes) {
    return (binding.buffer_offset | offset) % sizeof(std::uint32_t) == 0 &&
           within(offset, bytes, binding.size) &&
           within(binding.buffer_offset, offset + bytes, UINT64_MAX);
}

// The bytes of a buffer UAV clear, and whether the transfer commands can write them. Elements of up to 4 bytes
// repeat in every aligned word, so vkCmdFillBuffer writes the aligned middle and copies from it the unaligned ends
// (vkCmdCopyBuffer has no alignment rule); ranges without that word use transfer scratch. Wider elements are written
// with vkCmdUpdateBuffer and doubled with copies, which needs a word-aligned range.
inline bool buffer_fill_needs_scratch(const uav_clear::Element& element, VkDeviceSize offset, VkDeviceSize size) {
    const VkDeviceSize prefix = (4 - offset % 4) % 4;
    return element.size <= 4 && size && size < prefix + 4;
}

inline ReplayResult prepare_buffer_uav_clear(const ClearUnorderedAccess& clear, Prepared& p) {
    const UavView& view = clear.view;
    if (!p.binding.buffer || p.binding.image) return ReplayResult::invalid_clear;
    if (view.offset >= p.binding.size) return ReplayResult::invalid_subresource;
    // A V# may reach past the end of the buffer (the hardware bounds-checks it); the clear stops at the end.
    const std::uint64_t size = std::min(view.size, p.binding.size - view.offset);
    if (view.format) {
        if (!uav_clear::encode(VkFormat(view.format), clear.is_float, clear.values, p.element))
            return BOOTYTRAP_UNSUPPORTED();
        if (view.element_size != p.element.size) return ReplayResult::invalid_clear;
    } else {
        p.element = uav_clear::raw_element(clear.values);
    }
    const std::uint32_t e = p.element.size;
    const auto add = [&](std::uint64_t offset, std::uint64_t bytes) {
        if (!bytes) return ReplayResult::success;
        if (offset % std::min(e, 4u)) return ReplayResult::invalid_clear;
        if (offset > UINT64_MAX - p.binding.buffer_offset ||
            bytes > UINT64_MAX - (p.binding.buffer_offset + offset)) return ReplayResult::invalid_clear;
        offset += p.binding.buffer_offset;  // the view is relative to the resource, which starts at buffer_offset
        if (e > 4 && bytes % 4) {
            return BOOTYTRAP_UNSUPPORTED();
        }
        p.fills.push_back({offset, bytes});
        return ReplayResult::success;
    };
    if (clear.rects.empty()) return add(view.offset, size);
    const std::uint64_t elements = size / view.element_size;
    for (const Rect& r : clear.rects) {
        if (r.top > 0 || r.bottom <= 0) continue;  // a buffer has one row
        const std::uint64_t left = std::uint64_t(std::max<std::int64_t>(r.left, 0));
        const std::uint64_t right = std::min<std::uint64_t>(std::uint64_t(std::max<std::int64_t>(r.right, 0)), elements);
        if (right <= left) continue;
        if (const auto result = add(view.offset + left * view.element_size, (right - left) * view.element_size);
            result != ReplayResult::success)
            return result;
    }
    if (p.fills.empty()) p.skip = true;
    return ReplayResult::success;
}

// Writes one prepared range; the caller has made the buffer writable by transfers.
inline void emit_buffer_fill(const ReplayFunctions& vk, VkCommandBuffer command_buffer, VkBuffer buffer,
                             const uav_clear::Element& element, VkDeviceSize offset, VkDeviceSize size,
                             VkBuffer scratch = VK_NULL_HANDLE, VkDeviceSize scratch_offset = 0) {
    const auto transfer_barrier = [&] {
        memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    };
    if (element.size <= 4) {
        std::uint32_t word = 0;
        for (unsigned i = 0; i < 4; ++i) word |= std::uint32_t(element.bytes[i % element.size]) << (8 * i);
        if (buffer_fill_needs_scratch(element, offset, size)) {
            // At most six bytes lack a complete aligned word. Fill eight scratch bytes, then copy just the
            // requested range: never borrow a word from the application's neighbouring bytes.
            vk.fill_buffer(command_buffer, scratch, scratch_offset, 8, word);
            transfer_barrier();
            const VkBufferCopy region{scratch_offset, offset, size};
            vk.copy_buffer(command_buffer, scratch, buffer, 1, &region);
            return;
        }
        const VkDeviceSize a0 = (offset + 3) / 4 * 4, a1 = (offset + size) / 4 * 4;
        if (a1 > a0) vk.fill_buffer(command_buffer, buffer, a0, a1 - a0, word);
        VkBufferCopy ends[2]{};
        std::uint32_t count = 0;
        if (a0 > offset) ends[count++] = {offset + 4, offset, a0 - offset};
        if (a1 < offset + size) ends[count++] = {a1 - 4, a1, offset + size - a1};
        if (count) {
            transfer_barrier();
            vk.copy_buffer(command_buffer, buffer, buffer, count, ends);
        }
        return;
    }
    constexpr VkDeviceSize update_limit = 65536;  // vkCmdUpdateBuffer's, a multiple of every element size
    const VkDeviceSize first = std::min(size, update_limit);
    std::vector<std::uint8_t> data(static_cast<std::size_t>(first));
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = element.bytes[i % element.size];
    vk.update_buffer(command_buffer, buffer, offset, first, data.data());
    for (VkDeviceSize filled = first; filled < size;) {
        const VkDeviceSize step = std::min(filled, size - filled);
        transfer_barrier();
        const VkBufferCopy copy{offset, offset + filled, step};
        vk.copy_buffer(command_buffer, buffer, buffer, 1, &copy);
        filled += step;
    }
}

// The one plane of one subresource a texture copy location names.
inline bool copy_subresource(const ResourceBinding& resource, std::uint32_t subresource, VkImageSubresourceRange& out) {
    return resource.image && subresource != all_subresources && image_range(resource, subresource, out);
}

// CopyTextureRegion: texture to texture, footprint to texture (upload) or texture to footprint (readback).
// Block-compressed footprints are padded to whole blocks; the Vulkan extent stops at the mip edge.
inline ReplayResult prepare_texture_copy(const CopyTexture& copy, Prepared& p) {
    if (!copy.dst.footprint && !copy.src.footprint) {
        VkImageSubresourceRange dst{}, src{};
        if (!copy_subresource(p.binding, copy.dst.subresource, dst) ||
            !copy_subresource(p.source, copy.src.subresource, src))
            return ReplayResult::invalid_subresource;
        if ((dst.aspectMask != src.aspectMask && !depth_colour_pair(p.binding, p.source)) ||
            p.binding.volume != p.source.volume || p.binding.samples != p.source.samples ||
            p.binding.rgb96 != p.source.rgb96)
            return ReplayResult::invalid_copy;
        p.same_copy_subresource = p.source.image == p.binding.image && src.aspectMask == dst.aspectMask &&
                                  src.baseMipLevel == dst.baseMipLevel && src.baseArrayLayer == dst.baseArrayLayer;
        const VkExtent2D from = mip_extent(p.source, src.baseMipLevel), to = mip_extent(p.binding, dst.baseMipLevel);
        const auto from_depth = std::max(1u, p.source.depth >> src.baseMipLevel);
        const auto to_depth = std::max(1u, p.binding.depth >> dst.baseMipLevel);
        const CopyBox box = copy.has_box ? copy.box : CopyBox{0, 0, 0, from.width, from.height, from_depth};
        // A block-compressed box is in whole blocks and may run to the block-padded edge of the mip (the host runtime
        // accepts it); Vulkan wants the extent to stop at the mip edge, as with a footprint.
        const std::uint32_t block = block_format(p.source.format, src.aspectMask).block;
        const auto padded = [block](std::uint32_t size) { return (size + block - 1) / block * block; };
        if (box.right > padded(from.width) || box.bottom > padded(from.height) || box.back > from_depth)
            return ReplayResult::invalid_copy;
        if (const std::uint32_t dst_block = block_format(p.binding.format, dst.aspectMask).block; dst_block != block) {
            // A BC format and its uncompressed equivalent ("Format Conversion using Direct3D 10.1"): one texel of the
            // uncompressed side is one block of the other. The box is in source texels, the offset in destination
            // texels, and Vulkan takes the extent in source texels, cut at the source's mip edge.
            const auto blocks = [](std::uint32_t size, std::uint32_t b) { return (size + b - 1) / b; };
            const bool same_bytes =
                block_format(p.binding.format, dst.aspectMask).bytes == block_format(p.source.format, src.aspectMask).bytes;
            if (!same_bytes || (box.left | box.top) % block || (copy.x | copy.y) % dst_block || box.left >= from.width ||
                box.top >= from.height || !within(copy.z, box.back - box.front, to_depth) ||
                copy.x / dst_block + blocks(box.right - box.left, block) > blocks(to.width, dst_block) ||
                copy.y / dst_block + blocks(box.bottom - box.top, block) > blocks(to.height, dst_block))
                return ReplayResult::invalid_copy;
            const std::uint32_t w = std::min(padded(box.right - box.left), from.width - box.left);
            const std::uint32_t h = std::min(padded(box.bottom - box.top), from.height - box.top);
            const VkImageCopy region{{src.aspectMask, src.baseMipLevel, src.baseArrayLayer, 1},
                                     {std::int32_t(box.left), std::int32_t(box.top), std::int32_t(box.front)},
                                     {dst.aspectMask, dst.baseMipLevel, dst.baseArrayLayer, 1},
                                     {std::int32_t(copy.x), std::int32_t(copy.y), std::int32_t(copy.z)},
                                     {w, h, box.back - box.front}};
            const std::uint32_t dst_w = w * dst_block, dst_h = h * dst_block;
            if (dst_block > 1 && (copy.x + dst_w > to.width || copy.y + dst_h > to.height)) {
                // Each uncompressed texel supplies a whole BC block. Keep the same scratch row and slice strides
                // in bytes on both sides, with a destination extent clipped to the actual mip.
                const VkBufferImageCopy read{0, w, h, region.srcSubresource, region.srcOffset, region.extent};
                const VkBufferImageCopy write{0, dst_w, dst_h, region.dstSubresource, region.dstOffset,
                    {std::min(dst_w, to.width - copy.x), std::min(dst_h, to.height - copy.y), region.extent.depth}};
                p.staged_reads.push_back(read);
                p.staged_writes.push_back(write);
            } else {
                p.image_copies.push_back(region);
            }
            p.range = dst;
            p.source_range = src;
            return ReplayResult::success;
        }
        std::uint32_t w = box.right - box.left, h = box.bottom - box.top;
        const std::uint32_t d = box.back - box.front;
        if (p.same_copy_subresource) {
            const auto intersects = [](std::uint32_t a, std::uint32_t b, std::uint32_t size) {
                return (a < b ? b - a : a - b) < size;
            };
            if (intersects(box.left, copy.x, padded(w)) && intersects(box.top, copy.y, padded(h)) &&
                intersects(box.front, copy.z, d))
                return ReplayResult::invalid_copy;
        }
        if (block > 1) {
            // D3D12 copies whole blocks: the box is rounded up to blocks and must fit the destination's padded mip.
            // Vulkan takes an extent that is a block multiple or reaches the edge of each image separately, so the
            // extent is cut where it reaches an edge, and a copy that cannot satisfy both images is staged (below).
            if ((box.left | box.top | copy.x | copy.y) % block || box.left >= from.width || box.top >= from.height ||
                copy.x >= padded(to.width) || copy.y >= padded(to.height))
                return ReplayResult::invalid_copy;
            w = padded(w);
            h = padded(h);
            if (w > padded(to.width) - copy.x || h > padded(to.height) - copy.y) return ReplayResult::invalid_copy;
            // Each image's own extent: the whole blocks, cut where they reach that image's edge.
            const std::uint32_t src_w = std::min(w, from.width - box.left), src_h = std::min(h, from.height - box.top);
            const std::uint32_t dst_w = std::min(w, to.width - copy.x), dst_h = std::min(h, to.height - copy.y);
            const std::uint32_t blocks_w = w, blocks_h = h;
            w = std::min(src_w, dst_w);
            h = std::min(src_h, dst_h);
            const auto fits = [block](std::uint32_t offset, std::uint32_t extent, std::uint32_t size) {
                return extent % block == 0 || offset + extent == size;
            };
            if (!fits(box.left, w, from.width) || !fits(copy.x, w, to.width) || !fits(box.top, h, from.height) ||
                !fits(copy.y, h, to.height)) {
                // No one extent does for both images: a mip edge inside a block on one side only (a 4x4 box into a
                // 3x3 mip, a 6x6 mip into a 12x12 one). The source's blocks go into transfer scratch with its own
                // cut extent and from there into the destination with the destination's (`staged_reads` and
                // `staged_writes`, offsets from the start of the scratch; prepare allocates it). The box fits the
                // source's padded mip, so the scratch holds every block the destination reads.
                if (!within(copy.z, d, to_depth)) return ReplayResult::invalid_copy;
                VkBufferImageCopy read{};
                read.bufferRowLength = blocks_w;
                read.bufferImageHeight = blocks_h;
                read.imageSubresource = {src.aspectMask, src.baseMipLevel, src.baseArrayLayer, 1};
                read.imageOffset = {std::int32_t(box.left), std::int32_t(box.top), std::int32_t(box.front)};
                read.imageExtent = {src_w, src_h, d};
                VkBufferImageCopy write = read;
                write.imageSubresource = {dst.aspectMask, dst.baseMipLevel, dst.baseArrayLayer, 1};
                write.imageOffset = {std::int32_t(copy.x), std::int32_t(copy.y), std::int32_t(copy.z)};
                write.imageExtent = {dst_w, dst_h, d};
                p.staged_reads.push_back(read);
                p.staged_writes.push_back(write);
                p.range = dst;
                p.source_range = src;
                return ReplayResult::success;
            }
        }
        if (!within(copy.x, w, to.width) || !within(copy.y, h, to.height) || !within(copy.z, d, to_depth))
            return ReplayResult::invalid_copy;
        p.image_copies.push_back({{src.aspectMask, src.baseMipLevel, src.baseArrayLayer, 1},
                                  {std::int32_t(box.left), std::int32_t(box.top), std::int32_t(box.front)},
                                  {dst.aspectMask, dst.baseMipLevel, dst.baseArrayLayer, 1},
                                  {std::int32_t(copy.x), std::int32_t(copy.y), std::int32_t(copy.z)},
                                  {w, h, d}});
        p.range = dst;
        p.source_range = src;
        return ReplayResult::success;
    }

    const bool upload = copy.src.footprint;
    const ResourceBinding& image = upload ? p.binding : p.source;
    const ResourceBinding& buffer = upload ? p.source : p.binding;
    const CopyLocation& texture = upload ? copy.dst : copy.src;
    const CopyLocation& placed = upload ? copy.src : copy.dst;
    if (!buffer.buffer) return ReplayResult::invalid_copy;
    VkImageSubresourceRange range{};
    if (!copy_subresource(image, texture.subresource, range)) return ReplayResult::invalid_subresource;
    if (image.samples != 1) return ReplayResult::invalid_copy;  // multisampled textures have no footprint
    const BlockFormat format = copy_block_format(image, range.aspectMask);
    // A 12-byte texel does not divide D3D12's 256-byte pitches; an rgb96 copy hands Vulkan the scratch buffer of
    // the repack, never this pitch, and the pass reads the footprint in words.
    if (!format.bytes || placed.row_pitch % (image.rgb96 ? 4 : format.bytes)) return BOOTYTRAP_UNSUPPORTED();
    const VkExtent2D mip = mip_extent(image, range.baseMipLevel);
    const auto mip_depth = std::max(1u, image.depth >> range.baseMipLevel);
    // The box is in the source's coordinates: the footprint for an upload, the texture for a readback.
    const CopyBox box = copy.has_box ? copy.box
                        : upload     ? CopyBox{0, 0, 0, placed.width, placed.height, placed.depth}
                                     : CopyBox{0, 0, 0, mip.width, mip.height, mip_depth};
    const std::uint32_t texture_x = upload ? copy.x : box.left, texture_y = upload ? copy.y : box.top;
    const std::uint32_t placed_x = upload ? box.left : copy.x, placed_y = upload ? box.top : copy.y;
    std::uint32_t w = box.right - box.left, h = box.bottom - box.top;
    const auto texture_z = upload ? copy.z : box.front, placed_z = upload ? box.front : copy.z;
    const auto depth = box.back - box.front;
    if (!depth || !within(placed_z, depth, placed.depth) || !within(texture_z, depth, mip_depth) ||
        !within(placed_x, w, placed.width) || !within(placed_y, h, placed.height)) return ReplayResult::invalid_copy;
    if (texture_x >= mip.width || texture_y >= mip.height) return ReplayResult::invalid_copy;
    if (format.block > 1) {
        w = std::min(w, mip.width - texture_x);
        h = std::min(h, mip.height - texture_y);
    }
    if (!within(texture_x, w, mip.width) || !within(texture_y, h, mip.height)) return ReplayResult::invalid_copy;
    if ((placed_x | placed_y | texture_x | texture_y) % format.block) return ReplayResult::invalid_copy;
    const auto slice_rows = (std::uint64_t(placed.height) + format.block - 1) / format.block;
    const std::uint64_t slice_pitch = slice_rows * placed.row_pitch;
    if (!slice_pitch || placed.offset > buffer.size || placed_z > (buffer.size - placed.offset) / slice_pitch)
        return ReplayResult::invalid_copy;
    const auto slice_start = placed.offset + placed_z * slice_pitch;
    const auto in_slice = std::uint64_t(placed_y / format.block) * placed.row_pitch +
                          std::uint64_t(placed_x / format.block) * format.bytes;
    if (!within(slice_start, in_slice, buffer.size)) return ReplayResult::invalid_copy;
    const auto offset = slice_start + in_slice;
    // Vulkan wants a buffer offset that is a multiple of the texel size (VUID-vkCmdCopyBufferToImage-dstImage-07975),
    // which D3D12's 512-byte placement does not give a 12-byte texel: one more reason an rgb96 copy is repacked.
    const std::uint32_t alignment = (range.aspectMask & depth_stencil_aspects) || image.rgb96 ? 4 : format.bytes;
    if (offset % alignment && !copy.tile_footprint) return BOOTYTRAP_UNSUPPORTED();
    const std::uint64_t rows = (std::uint64_t(h) + format.block - 1) / format.block;
    const std::uint64_t row_bytes = (std::uint64_t(w) + format.block - 1) / format.block * format.bytes;
    if (!rows || !row_bytes || !within(std::uint64_t(placed_x / format.block) * format.bytes, row_bytes, placed.row_pitch) ||
        depth - 1 > (buffer.size - offset) / slice_pitch ||
        !within(offset + (depth - 1) * slice_pitch, (rows - 1) * placed.row_pitch + row_bytes, buffer.size))
        return ReplayResult::invalid_copy;
    if (buffer.size > UINT64_MAX - buffer.buffer_offset) return ReplayResult::invalid_copy;
    const VkDeviceSize backing_offset = buffer.buffer_offset + offset;
    if (backing_offset % alignment && !copy.tile_footprint) return BOOTYTRAP_UNSUPPORTED();
    VkBufferImageCopy region{};
    region.bufferOffset = backing_offset;
    region.bufferRowLength = placed.row_pitch / format.bytes * format.block;
    region.bufferImageHeight = depth > 1 ? std::uint32_t(slice_rows * format.block) : 0;
    region.imageSubresource = {range.aspectMask, range.baseMipLevel, range.baseArrayLayer, 1};
    region.imageOffset = {std::int32_t(texture_x), std::int32_t(texture_y), std::int32_t(texture_z)};
    region.imageExtent = {w, h, depth};
    if (image.rgb96) {  // the repack's scratch replaces this buffer in the copy; these are for the pass
        if (placed.row_pitch / 4 > UINT32_MAX || slice_pitch / 4 > UINT32_MAX) return BOOTYTRAP_UNSUPPORTED();
        p.rgb96_row_words = std::uint32_t(placed.row_pitch / 4);
        p.rgb96_slice_words = std::uint32_t(slice_pitch / 4);
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
    }
    p.buffer_image_copies.push_back(region);
    (upload ? p.range : p.source_range) = range;
    return ReplayResult::success;
}

// RGBA8 CopyTiles accepts arbitrary byte offsets into its linear buffer, while VkBufferImageCopy requires texel
// alignment. Stage only the occupied texels through aligned transfer scratch; leave partial-tile padding alone.
inline bool stage_unaligned_tile(const ReplayFunctions& vk, Prepared& p, bool upload) {
    auto& region = p.buffer_image_copies.front();
    const VkDeviceSize row_bytes = VkDeviceSize(region.imageExtent.width) * 4;
    const VkDeviceSize pitch = VkDeviceSize(region.bufferRowLength) * 4;
    const auto rows = region.imageExtent.height;
    VkDeviceSize scratch_offset = 0;
    if (!vk.copy_scratch || !vk.copy_scratch(row_bytes * rows, p.tile_scratch, scratch_offset)) return false;
    const auto app_offset = region.bufferOffset;
    const auto add_copy = [&](VkDeviceSize linear, VkDeviceSize scratch, VkDeviceSize bytes) {
        p.tile_rows.push_back(upload ? VkBufferCopy{linear, scratch, bytes} : VkBufferCopy{scratch, linear, bytes});
    };
    if (row_bytes == pitch) {
        add_copy(app_offset, scratch_offset, row_bytes * rows);
    } else {
        for (std::uint32_t row = 0; row < rows; ++row)
            add_copy(app_offset + row * pitch, scratch_offset + row * row_bytes, row_bytes);
    }
    region.bufferOffset = scratch_offset;
    region.bufferRowLength = 0;
    return true;
}

// CopyResource: the whole buffer, or every subresource of two textures of the same shape.
inline ReplayResult prepare_resource_copy(Prepared& p) {
    if (p.binding.buffer && p.source.buffer) {
        if (p.binding.size != p.source.size || !p.source.size) return ReplayResult::invalid_copy;
        if (p.source.size > UINT64_MAX - p.source.buffer_offset ||
            p.binding.size > UINT64_MAX - p.binding.buffer_offset)
            return ReplayResult::invalid_copy;
        const VkDeviceSize src = p.source.buffer_offset;
        const VkDeviceSize dst = p.binding.buffer_offset;
        if (p.source.buffer == p.binding.buffer && src < dst + p.source.size && dst < src + p.source.size)
            return ReplayResult::invalid_copy;
        p.buffer_copies.push_back({src, dst, p.source.size});
        return ReplayResult::success;
    }
    const ResourceBinding &dst = p.binding, &src = p.source;
    // A BC texture and one of its uncompressed equivalent match block for texel ("Format Conversion using
    // Direct3D 10.1"); the Vulkan extent is in source texels.
    const std::uint32_t sb = block_format(src.format, VK_IMAGE_ASPECT_COLOR_BIT).block;
    const std::uint32_t db = block_format(dst.format, VK_IMAGE_ASPECT_COLOR_BIT).block;
    const auto blocks = [](std::uint32_t size, std::uint32_t b) { return (size + b - 1) / b; };
    const bool same_shape = sb == db ? dst.width == src.width && dst.height == src.height
                                     : blocks(dst.width, db) == blocks(src.width, sb) &&
                                           blocks(dst.height, db) == blocks(src.height, sb);
    if (!dst.image || !src.image || !same_shape ||
        dst.depth != src.depth || dst.volume != src.volume || dst.mip_levels != src.mip_levels ||
        dst.array_layers != src.array_layers || (dst.aspects != src.aspects && !depth_colour_pair(dst, src)) ||
        dst.samples != src.samples || dst.rgb96 != src.rgb96 ||
        block_format(dst.format, VK_IMAGE_ASPECT_COLOR_BIT).bytes != block_format(src.format, VK_IMAGE_ASPECT_COLOR_BIT).bytes)
        return ReplayResult::invalid_copy;
    // A depth <-> colour pair has one aspect on each side; the copies name each side's own (staged by the caller).
    const bool cross = dst.aspects != src.aspects;
    for (const VkImageAspectFlags aspect : {VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT}) {
        if (!(dst.aspects & aspect)) continue;
        const VkImageAspectFlags src_aspect = cross ? src.aspects : aspect;
        for (std::uint32_t mip = 0; mip < dst.mip_levels; ++mip) {
            const VkExtent2D extent = mip_extent(src, mip), to = mip_extent(dst, mip);
            // Lower mips can differ in blocks (BC 12x8 mip 1 is 2x1 blocks, R32G32 3x2 mip 1 is 1x1): more source
            // blocks than the destination holds is refused, as by WARP. shortcut: a BC destination mip with a partial
            // edge block cannot take a whole uncompressed texel per block in one vkCmdCopyImage; refused until such
            // a copy is staged through a buffer.
            if (sb != db && (blocks(extent.width, sb) * db > to.width || blocks(extent.height, sb) * db > to.height))
                return ReplayResult::invalid_copy;
            p.image_copies.push_back({{src_aspect, mip, 0, dst.array_layers}, {0, 0, 0}, {aspect, mip, 0, dst.array_layers},
                                      {0, 0, 0}, {extent.width, extent.height, std::max(1u, src.depth >> mip)}});
        }
    }
    p.range = {dst.aspects, 0, dst.mip_levels, 0, dst.array_layers};
    p.source_range = {src.aspects, 0, src.mip_levels, 0, src.array_layers};
    return ReplayResult::success;
}

// Resolve a multisampled colour image into a single-sampled image of the same format, or (a region) one plane of a
// depth/stencil image into the same plane of another: MIN or MAX, or AVERAGE of depth.
inline ReplayResult prepare_resolve(const ResolveSubresource& resolve, Prepared& p) {
    VkImageSubresourceRange dst{}, src{};
    if (!copy_subresource(p.binding, resolve.dst_subresource, dst) ||
        !copy_subresource(p.source, resolve.src_subresource, src))
        return ReplayResult::invalid_subresource;
    if (p.source.samples <= 1 || p.binding.samples != 1 || p.binding.volume) return ReplayResult::invalid_copy;
    const VkExtent2D from = mip_extent(p.source, src.baseMipLevel), to = mip_extent(p.binding, dst.baseMipLevel);
    VkOffset3D src_offset{}, dst_offset{};
    VkExtent3D extent{from.width, from.height, 1};
    if (const auto& region = resolve.region) {
        dst_offset = {std::int32_t(region->dst_x), std::int32_t(region->dst_y), 0};
        if (const auto& r = region->src_rect) {
            if (std::uint32_t(r->right) > from.width || std::uint32_t(r->bottom) > from.height)
                return ReplayResult::invalid_copy;
            src_offset = {r->left, r->top, 0};
            extent = {std::uint32_t(r->right - r->left), std::uint32_t(r->bottom - r->top), 1};
        }
        if (!within(region->dst_x, extent.width, to.width) || !within(region->dst_y, extent.height, to.height))
            return ReplayResult::invalid_copy;
    } else if (from.width != to.width || from.height != to.height) {
        return ReplayResult::invalid_copy;
    }
    if (src.aspectMask != dst.aspectMask || p.source.format != p.binding.format) return BOOTYTRAP_UNSUPPORTED();
    const auto& region = resolve.region;
    if (src.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
        if (region && region->mode != d3d12_resolve_mode::average) return BOOTYTRAP_UNSUPPORTED();
    } else {
        // A rendering scope resolves each pixel in place, so the destination offset must be the source's.
        if (!region || dst_offset.x != src_offset.x || dst_offset.y != src_offset.y ||
            (region->mode == d3d12_resolve_mode::average && src.aspectMask != VK_IMAGE_ASPECT_DEPTH_BIT))
            return BOOTYTRAP_UNSUPPORTED();
        p.resolve_mode = region->mode == d3d12_resolve_mode::minimum   ? VK_RESOLVE_MODE_MIN_BIT
                       : region->mode == d3d12_resolve_mode::maximum   ? VK_RESOLVE_MODE_MAX_BIT
                                                                       : VK_RESOLVE_MODE_AVERAGE_BIT;
    }
    p.resolve = {{src.aspectMask, src.baseMipLevel, src.baseArrayLayer, 1}, src_offset,
                 {dst.aspectMask, dst.baseMipLevel, dst.baseArrayLayer, 1}, dst_offset, extent};
    p.range = dst;
    p.source_range = src;
    return ReplayResult::success;
}

// A depth or stencil resolve of a rectangle runs in a rendering scope whose render area is the rectangle, and Vulkan
// resolves only inside it. MoltenVK resolves the whole destination subresource instead: the resolve is Metal's
// store action, which has no render area (measured on MoltenVK 1.4.2 and 1.4.3, docs/d3d12_vulkan.md). No Vulkan
// property tells, so on every GPU the texels around the rectangle go into `staged` before the resolve and come back
// after it, in up to four bands (`staged_reads`, one region per band, used in both directions).
inline ReplayResult keep_around_resolve(const ReplayFunctions& vk, Prepared& p) {
    const VkExtent2D to = mip_extent(p.binding, p.range.baseMipLevel);
    const auto x0 = std::uint32_t(p.resolve.dstOffset.x), y0 = std::uint32_t(p.resolve.dstOffset.y);
    const std::uint32_t x1 = x0 + p.resolve.extent.width, y1 = y0 + p.resolve.extent.height;
    const VkRect2D bands[4] = {
        {{0, 0}, {to.width, y0}},                                         // above
        {{0, std::int32_t(y1)}, {to.width, to.height - y1}},              // below
        {{0, std::int32_t(y0)}, {x0, y1 - y0}},                           // left
        {{std::int32_t(x1), std::int32_t(y0)}, {to.width - x1, y1 - y0}}, // right
    };
    // Depth aspects want 4-byte buffer offsets; 16 covers every texel size here.
    const std::uint32_t texel = block_format(p.binding.format, p.range.aspectMask).bytes;
    VkDeviceSize total = 0;
    for (const VkRect2D& band : bands) {
        if (!band.extent.width || !band.extent.height) continue;
        VkBufferImageCopy region{};
        region.bufferOffset = total;
        region.imageSubresource = p.resolve.dstSubresource;
        region.imageOffset = {band.offset.x, band.offset.y, 0};
        region.imageExtent = {band.extent.width, band.extent.height, 1};
        p.staged_reads.push_back(region);
        total += (VkDeviceSize(band.extent.width) * band.extent.height * texel + 15) / 16 * 16;
    }
    if (p.staged_reads.empty()) return ReplayResult::success;  // the rectangle is the whole subresource
    VkDeviceSize base = 0;
    if (!texel || !vk.copy_image_to_buffer || !vk.copy_buffer_to_image || !vk.copy_scratch ||
        !vk.copy_scratch(total, p.staged, base))
        return BOOTYTRAP_UNSUPPORTED();
    for (VkBufferImageCopy& region : p.staged_reads) region.bufferOffset += base;
    return ReplayResult::success;
}

// The layout a copy uses for a range: D3D12 requires copy_dest/copy_source, or common (GENERAL), where an implicit
// promotion lets the copy run in place. Anything else is moved to `wanted` and tracked.
inline VkImageLayout copy_layout(const ReplayFunctions& vk, VkCommandBuffer command_buffer,
                                 const ResourceBinding& resource, ResourceId id, const VkImageSubresourceRange& range,
                                 VkImageLayout wanted, VkAccessFlags access, LayoutTracker* tracker) {
    const VkImageLayout target = image_layout(resource, wanted);
    auto pieces = current(tracker, id, range, target);
    initialize(vk, command_buffer, resource, id, pieces, target, tracker);
    // D3D12 orders back-to-back copies and resolves on a resource that stays in COPY_DEST or COPY_SOURCE without a
    // barrier from the application; Vulkan does not. A piece already in the transfer layout gets no layout
    // transition, so an earlier transfer write to it is ordered here instead (write-after-write and read-after-write,
    // which synchronization validation reports otherwise).
    const auto after_transfer_writes = [&] {
        memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, access,
                       VK_PIPELINE_STAGE_TRANSFER_BIT);
    };
    if (pieces.size() == 1 && (pieces[0].layout == target || pieces[0].layout == VK_IMAGE_LAYOUT_GENERAL)) {
        after_transfer_writes();
        return pieces[0].layout;
    }
    bool ordered = false;
    for (const auto& piece : pieces) {
        if (piece.layout == target) {
            if (!ordered) after_transfer_writes();
            ordered = true;
            continue;
        }
        image_barrier(vk, command_buffer, resource, piece.range, piece.layout, target,
                      VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, access,
                      VK_PIPELINE_STAGE_TRANSFER_BIT);
    }
    if (tracker) tracker->set(id, range, target);
    return target;
}

// Moves every piece to `target` (src: the D3D12 state the operation requires), runs `body`, and moves the pieces
// back to where they were. Pieces already in `target` need no transition.
template<typename Body>
void round_trip(const ReplayFunctions& vk, VkCommandBuffer command_buffer, const ResourceBinding& resource,
                const LayoutPieces& pieces, VkImageLayout target, const VulkanAccess& state,
                VkAccessFlags target_access, VkPipelineStageFlags target_stages, Body&& body) {
    for (const auto& piece : pieces) {
        if (piece.layout == target) {
            memory_barrier(vk, command_buffer, state.access, state.stages, target_access, target_stages);
            continue;
        }
        image_barrier(vk, command_buffer, resource, piece.range, piece.layout, target, state.access, state.stages,
                      target_access, target_stages);
    }
    body();
    for (const auto& piece : pieces) {
        if (piece.layout == target) {
            memory_barrier(vk, command_buffer, target_access, target_stages, state.access, state.stages);
            continue;
        }
        image_barrier(vk, command_buffer, resource, piece.range, target, piece.layout, target_access, target_stages,
                      state.access, state.stages);
    }
}

} // namespace detail

} // namespace bootytrap
