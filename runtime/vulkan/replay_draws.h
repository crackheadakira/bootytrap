// Replay internals for draws: preparing a draw and moving its targets to attachment layouts.
#pragma once

#include "vulkan/replay_barriers.h"
#include "vulkan/replay_pipelines.h"
#include "vulkan/replay_functions.h"
#include "vulkan/replay_detail.h"
#include "core/overlay_stats.h"
#include "vulkan/command_list.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <variant>
#include <vector>

namespace bootytrap {

namespace detail {

// Resolves a draw's pipeline, attachments and buffers. Attachment views take the pipeline's formats, so a
// typeless texture is viewed as the format the pipeline renders.
// A draw's state: a Draw, or an indirect draw's recorded with it
template <typename Command>
const Draw* draw_state(const Command& c) {
    if (const auto* d = std::get_if<Draw>(&c)) return d;
    if (const auto* e = std::get_if<ExecuteIndirect>(&c); e && e->kind != IndirectKind::dispatch) return e->draw.get();
    return nullptr;
}

template<typename Resolve>
ReplayResult prepare_draw(const Draw& draw, Resolve&& resolve, const ReplayFunctions& vk, PreparedDraw& p) {
    if (!vk.graphics_pipeline || !vk.buffer_at || !vk.image_view || !vk.begin_rendering || !vk.end_rendering ||
        !vk.bind_vertex_buffers2 || !vk.bind_index_buffer || !vk.set_viewport || !vk.set_scissor ||
        !vk.set_primitive_topology || !vk.set_primitive_restart_enable || !vk.set_stencil_reference ||
        !vk.set_blend_constants || !vk.draw ||
        !vk.draw_indexed || !vk.bind_pipeline || !vk.push_constants)
        return unsupported_because("draw: the device lacks a draw entry point");
    const GraphicsPipeline* pipeline = vk.graphics_pipeline(draw.pipeline);
    // A console pipeline has no base pipeline: format_variant below builds the one this draw uses.
    if (!pipeline || (!pipeline->pipeline && !pipeline->formats_from_targets)) {
        unresolved_what() = pipeline ? "draw with a graphics pipeline that was never built" : "draw with an unknown graphics pipeline";
        return ReplayResult::unresolved_resource;
    }
    if (pipeline->mesh != draw.mesh) return ReplayResult::invalid_draw;
    if (draw.mesh && !vk.draw_mesh_tasks) return unsupported_because("draw: a mesh draw without vkCmdDrawMeshTasks");
    if (pipeline->bindless_set && !vk.bind_descriptor_sets) return unsupported_because("draw: a bindless pipeline without vkCmdBindDescriptorSets");
    if (pipeline->color_formats.size() > max_render_targets) return unsupported_because("draw: more render targets than the replay holds");
    p.graphics = pipeline;
    p.pipeline = pipeline->pipeline;
    p.area = {UINT32_MAX, UINT32_MAX};
    std::uint32_t layers = UINT32_MAX;
    const auto shrink = [&](const ResourceBinding& b, const TargetView& view, const VkImageSubresourceRange& range) {
        const VkExtent2D e = mip_extent(b, view.mip);
        p.area = {std::min(p.area.width, e.width), std::min(p.area.height, e.height)};
        layers = std::min(layers, range.layerCount);
    };

    p.colors.assign(pipeline->color_formats.size(), {});
    // A console pipeline takes its formats from the views it draws to: an RTV's own format where it names one
    // (sp25: an A8_UNORM target's A8_UNORM_KHR view on R8_UNORM storage, Scaleform's gradient mask).
    // Per-thread scratch, refilled per draw: a fresh vector here and below was an allocation per draw (sp650)
    static thread_local std::vector<VkFormat> target_formats, variant_colors;
    target_formats.assign(p.colors.size(), VK_FORMAT_UNDEFINED);
    const std::uint32_t render_target_count = draw.views ? draw.views->render_target_count : 0;
    for (std::size_t slot = 0; slot < render_target_count && slot < p.colors.size(); ++slot) {
        const TargetView& target = draw.views->render_targets[slot];
        if (!target.resource) continue;
        const ResourceBinding* binding = resolve(target.resource);
        if (!binding) {
            unresolved_what() = "draw's render target " + std::to_string(slot) + " is not a known resource";
            return ReplayResult::unresolved_resource;
        }
        auto& a = p.colors[slot];
        a.binding = *binding;
        a.id = target.resource;
        if (!a.binding.image || a.binding.aspects != VK_IMAGE_ASPECT_COLOR_BIT) return ReplayResult::invalid_clear;
        // D3D12 requires the PSO's SampleDesc on every bound target (a mismatch is undefined); Vulkan's dynamic
        // rendering requires the counts to agree, so the list fails here instead of in the driver.
        if (a.binding.samples != pipeline->samples) return ReplayResult::invalid_subresource;
        if (!view_range(a.binding, target, VK_IMAGE_ASPECT_COLOR_BIT, a.range)) return ReplayResult::invalid_subresource;
        ResourceBinding viewed = a.binding;
        if (pipeline->color_formats[slot] != VK_FORMAT_UNDEFINED && !pipeline->formats_from_targets)
            viewed.format = pipeline->color_formats[slot];
        if (pipeline->formats_from_targets && target.format != ColorViewFormat::resource)
            viewed.format = static_cast<VkFormat>(target.format);
        target_formats[slot] = viewed.format;
        a.view = vk.image_view(viewed, a.range);
        if (!a.view) return unsupported_because("draw: no image view for a render target");
        shrink(a.binding, target, a.range);
    }
    if (draw.depth.resource && (pipeline->depth_format != VK_FORMAT_UNDEFINED || pipeline->formats_from_targets)) {
        const ResourceBinding* binding = resolve(draw.depth.resource);
        if (!binding) {
            unresolved_what() = "draw's depth target is not a known resource";
            return ReplayResult::unresolved_resource;
        }
        auto& a = p.depth;
        a.binding = *binding;
        a.id = draw.depth.resource;
        if (!a.binding.image || !(a.binding.aspects & depth_stencil_aspects)) return ReplayResult::invalid_clear;
        if (a.binding.samples != pipeline->samples) return ReplayResult::invalid_subresource;
        if (!view_range(a.binding, draw.depth, a.binding.aspects, a.range)) return ReplayResult::invalid_subresource;
        ResourceBinding viewed = a.binding;
        if (!pipeline->formats_from_targets) viewed.format = pipeline->depth_format;
        a.view = vk.image_view(viewed, a.range);
        if (!a.view) return unsupported_because("draw: no image view for the depth target");
        shrink(a.binding, draw.depth, a.range);
    }
    if (p.area.width == UINT32_MAX) {  // no attachment: the viewport bounds the rendering
        p.area = {std::uint32_t(std::max(0.0f, draw.viewport.x + draw.viewport.width)),
                  std::uint32_t(std::max(0.0f, draw.viewport.y + draw.viewport.height))};
    }
    p.layers = layers == UINT32_MAX ? 1 : std::max(1u, layers);

    // Slots the pipeline has a format for but the draw leaves unbound take a variant whose format there is
    // VK_FORMAT_UNDEFINED: D3D12 discards those writes, Vulkan wants the formats to match the attachments.
    if (pipeline->formats_from_targets) {
        std::vector<VkFormat>& colors = variant_colors;
        colors.assign(p.colors.size(), VK_FORMAT_UNDEFINED);
        for (std::size_t slot = 0; slot < p.colors.size(); ++slot)
            if (p.colors[slot].id) colors[slot] = target_formats[slot];
        const VkFormat depth = p.depth.id ? p.depth.binding.format : VK_FORMAT_UNDEFINED;
        const VkImageAspectFlags aspects = p.depth.id ? p.depth.binding.aspects : 0;
        const bool quad_mask = draw.user_data[30] != ~0u || draw.user_data[31] != ~0u;  // the list's quad sample mask
        if (quad_mask) {
            static auto& masked = bootytrap::stats::named("draws.quad_mask");
            masked.fetch_add(1, std::memory_order_relaxed);
        }
        const bool rect = !draw.mesh && draw.topology == kRectListTopology;
        if (rect) {
            static auto& rects = bootytrap::stats::named("draws.rect_list");
            rects.fetch_add(1, std::memory_order_relaxed);
        }
        p.pipeline = pipeline->format_variant ? pipeline->format_variant(colors, depth, aspects, quad_mask, rect)
                                              : VK_NULL_HANDLE;
        if (!p.pipeline) return unsupported_because("draw: the pipeline could not be built for the bound formats");
    }
    std::uint32_t unbound = 0;
    for (std::size_t slot = 0; slot < p.colors.size() && !pipeline->formats_from_targets; ++slot)
        if (pipeline->color_formats[slot] != VK_FORMAT_UNDEFINED && !p.colors[slot].id) unbound |= 1u << slot;
    if (pipeline->depth_format != VK_FORMAT_UNDEFINED && !p.depth.id && !pipeline->formats_from_targets)
        unbound |= GraphicsPipeline::unbound_depth;
    if (!pipeline->formats_from_targets && !draw.mesh && draw.topology == kRectListTopology) {
        // A RECTLIST draw on a pipeline with its own formats: its formats, unbound slots undefined, with the rectangle
        // geometry shader (format_variant)
        std::vector<VkFormat>& colors = variant_colors;
        colors.assign(pipeline->color_formats.begin(), pipeline->color_formats.end());
        for (std::size_t slot = 0; slot < colors.size() && slot < p.colors.size(); ++slot)
            if (!p.colors[slot].id) colors[slot] = VK_FORMAT_UNDEFINED;
        const bool depth = pipeline->depth_format != VK_FORMAT_UNDEFINED && p.depth.id;
        p.pipeline = pipeline->format_variant
                         ? pipeline->format_variant(colors, depth ? pipeline->depth_format : VK_FORMAT_UNDEFINED,
                                                    depth ? pipeline->depth_aspects : 0, false, true)
                         : VK_NULL_HANDLE;
        if (!p.pipeline) return unsupported_because("draw: no RECTLIST pipeline");
        static auto& rects = bootytrap::stats::named("draws.rect_list");
        rects.fetch_add(1, std::memory_order_relaxed);
    } else if (unbound) {
        p.pipeline = pipeline->variant ? pipeline->variant(unbound) : VK_NULL_HANDLE;
        if (!p.pipeline) return unsupported_because("draw: no pipeline variant for the unbound attachments");
    }

    // An unbound vertex-buffer slot reads zeros, as in D3D12: the zero page with stride 0. Per-instance slots with
    // step rate 0 also take stride 0, so every instance reads element 0.
    for (std::uint32_t slot = 0; slot < 32; ++slot) {
        if (!(pipeline->vertex_slots & (1u << slot))) continue;
        p.vertex_buffers.resize(slot + 1, VK_NULL_HANDLE);
        p.vertex_offsets.resize(slot + 1, 0);
        p.vertex_sizes.resize(slot + 1, VK_WHOLE_SIZE);
        p.vertex_strides.resize(slot + 1, 0);
        const bool bound = draw.views && slot < draw.views->vertex_buffers.size() &&
                           draw.views->vertex_buffers[slot].va;
        if (!bound) {
            if (!vk.zero_buffer) return ReplayResult::unresolved_resource;
            p.vertex_buffers[slot] = vk.zero_buffer;
            p.vertex_offsets[slot] = vk.zero_offset;
            p.vertex_sizes[slot] = vk.zero_size;
            p.vertex_strides[slot] = 0;
            continue;
        }
        const VertexBufferView& view = draw.views->vertex_buffers[slot];
        std::uint64_t size = view.size;
        if (!vk.buffer_at(view.va, size, p.vertex_buffers[slot], p.vertex_offsets[slot])) {
            char what[96];
            std::snprintf(what, sizeof(what), "vertex buffer %u at VA 0x%llx (+0x%llx) is in no buffer", slot,
                          static_cast<unsigned long long>(view.va), static_cast<unsigned long long>(view.size));
            unresolved_what() = what;
            return ReplayResult::unresolved_resource;
        }
        p.vertex_sizes[slot] = size;
        p.vertex_strides[slot] = (pipeline->zero_step_slots & (1u << slot)) ? 0 : view.stride;
    }
    if (draw.indexed) {
        if (draw.index.format == 57) p.index_type = VK_INDEX_TYPE_UINT16;
        else if (draw.index.format == 42) p.index_type = VK_INDEX_TYPE_UINT32;
        else if (draw.index.va) return unsupported_because("draw: an index buffer at a VA no resource holds");
        if (!draw.index.va) {  // no index buffer: every index reads 0
            if (!vk.zero_buffer) return ReplayResult::unresolved_resource;
            p.index_buffer = vk.zero_buffer;
            p.index_offset = vk.zero_offset;
        } else {
            std::uint64_t size = draw.index.size;
            if (!vk.buffer_at(draw.index.va, size, p.index_buffer, p.index_offset)) {
                char what[96];
                std::snprintf(what, sizeof(what), "index buffer at VA 0x%llx (+0x%llx) is in no buffer",
                              static_cast<unsigned long long>(draw.index.va), static_cast<unsigned long long>(draw.index.size));
                unresolved_what() = what;
                return ReplayResult::unresolved_resource;
            }
        }
    }
    return ReplayResult::success;
}

inline bool strip_topology(VkPrimitiveTopology topology) {
    return topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP || topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
           topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ||
           topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
}

// D3D_PRIMITIVE_TOPOLOGY -> VkPrimitiveTopology (patch lists are not modelled).
inline VkPrimitiveTopology vulkan_topology(std::uint32_t topology) {
    switch (topology) {
    case 1: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case 2: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case 3: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case 5: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    case 10: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
    case 11: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    case 12: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
    case 13: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
    default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
}

// Moves an attachment's tracked pieces to `layout` before rendering (first use zero-fills, as everywhere).
inline void to_attachment(const ReplayFunctions& vk, VkCommandBuffer command_buffer, const PreparedDraw::Attachment& a,
                          VkImageLayout layout, VkAccessFlags access, VkPipelineStageFlags stages,
                          LayoutTracker* tracker, bool separate) {
    const VkImageSubresourceRange range = planes_for_layout(a.binding, a.range, separate);
    auto pieces = current(tracker, a.id, range, layout);
    initialize(vk, command_buffer, a.binding, a.id, pieces, layout, tracker);
    for (const auto& piece : pieces) {
        if (piece.layout == layout) {
            // Attachment writes of an earlier rendering scope are not ordered with this one without a barrier.
            memory_barrier(vk, command_buffer, access, stages, access, stages);
            continue;
        }
        image_barrier(vk, command_buffer, a.binding, piece.range, piece.layout, layout,
                      VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, access, stages);
    }
    if (tracker) tracker->set(a.id, range, layout);
}

} // namespace detail

} // namespace bootytrap
