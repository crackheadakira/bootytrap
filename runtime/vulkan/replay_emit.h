// emit(): writes a PreparedList into a command buffer, and replay(), prepare() and emit() together.
#pragma once

#include "diag/gpu_kinds.h"
#include "diag/tracy_gpu.h"
#include "vulkan/replay_barriers.h"
#include "vulkan/replay_pipelines.h"
#include "vulkan/replay_functions.h"
#include "vulkan/replay_detail.h"
#include "vulkan/replay_draws.h"
#include "vulkan/replay_prepare.h"
#include "vulkan/replay_queries.h"
#include "core/overlay_stats.h"
#include "vulkan/command_list.h"
#include "vulkan/label_wait.h"
#include "diag/submit_stall.h"
#include "diag/gpu_markers.h"
#include "vulkan/depth24.h"
#include "core/log.h"
#include "core/switches.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

namespace bootytrap {

// Ends the debug labels a submission left open, so every command buffer is balanced as Vulkan requires.
inline void close_labels(VkCommandBuffer command_buffer, const ReplayFunctions& vk, std::uint32_t& open_labels) {
    for (; open_labels && vk.end_label; --open_labels) vk.end_label(command_buffer);
    open_labels = 0;
}

// The graphics dynamic state a list's draws last set: each setter says whether `value` differs (and records it).
// Compared bitwise; empty until the list's first draw sets it, so state other code left behind is never trusted.
class DynamicStateCache {
public:
    bool viewport(const VkViewport& v) { return differs(viewport_, v); }
    bool scissor(const VkRect2D& s) { return differs(scissor_, s); }
    bool topology(VkPrimitiveTopology t) { return differs(topology_, t); }
    bool restart(bool r) { return differs(restart_, r); }
    bool stencil(std::uint32_t front, std::uint32_t back) { return differs(stencil_, std::array{front, back}); }
    bool depth_bounds(float min, float max) { return differs(depth_bounds_, std::array{min, max}); }
    bool blend(const float* c) { return differs(blend_, std::array{c[0], c[1], c[2], c[3]}); }
    void forget_input_assembly() { topology_.reset(), restart_.reset(); }
    void forget_depth_bounds() { depth_bounds_.reset(); }

private:
    template <class T>
    static bool differs(std::optional<T>& last, const T& value) {
        if (last && std::memcmp(&*last, &value, sizeof(T)) == 0) return false;
        last = value;
        return true;
    }
    std::optional<VkViewport> viewport_;
    std::optional<VkRect2D> scissor_;
    std::optional<VkPrimitiveTopology> topology_;
    std::optional<bool> restart_;
    std::optional<std::array<std::uint32_t, 2>> stencil_;
    std::optional<std::array<float, 2>> depth_bounds_;
    std::optional<std::array<float, 4>> blend_;
};

// Writes a prepared list. With a tracker, barriers start from the tracked layouts and update them.
// `open_labels` counts the debug labels begun and not yet ended in this command buffer: an EndEvent with none open
// is dropped (Vulkan requires a matching begin), and the caller ends what is still open before it ends the buffer
// (close_labels). Without it, the list's own events are balanced at its end.
// DEBUG (BOOTYTRAP_SKIP_DISPATCH=<text>[,<text>...]): dispatches of pipelines whose name ("fspx/<hash> <shader>")
// contains any of the texts are not recorded (their bindings and markers are): whether a stall or a picture fault
// needs that dispatch
inline bool skip_dispatch(std::uintptr_t pipeline) {
    const std::string& list = sw::get(sw::SKIP_DISPATCH);
    if (list.empty() || !pipeline) return false;
    static std::mutex mutex;
    static std::unordered_map<std::uintptr_t, bool> known;
    std::lock_guard lock(mutex);
    const auto it = known.find(pipeline);
    if (it != known.end()) return it->second;
    const std::string name = gpu_markers::pipeline_name(pipeline);
    bool skip = false;
    for (std::size_t at = 0; at <= list.size() && !skip;) {
        const std::size_t end = std::min(list.find(',', at), list.size());
        if (end > at && name.find(list.substr(at, end - at)) != std::string::npos) skip = true;
        at = end + 1;
    }
    if (skip) BT_INFO("replay", "BOOTYTRAP_SKIP_DISPATCH: dispatches of %s are skipped\n",
                      gpu_markers::pipeline_name(pipeline).c_str());
    known.emplace(pipeline, skip);
    return skip;
}

inline void emit(const PreparedList& prepared, VkCommandBuffer command_buffer, const ReplayFunctions& vk,
                 LayoutTracker* tracker = nullptr, std::uint32_t* open_labels = nullptr) {
    std::uint32_t own_labels = 0;
    std::uint32_t& labels = open_labels ? *open_labels : own_labels;
    const auto commands = prepared.list->commands();
    const bool separate = vk.separate_depth_stencil_layouts;
    const VulkanAccess transfer_dst = vulkan_access(d3d12_state::copy_dest, false);
    // The extension is enabled: barriers into and out of PREDICATION also cover conditional rendering's read.
    const bool predicates = vk.begin_conditional_rendering != nullptr;
    VkConditionalRenderingBeginInfoEXT predicate{VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT};
    std::size_t next_query = 0;
    // A dispatch honours conditional rendering and a copy does not (the layer runs copies unpredicated), so the
    // conversion around a copy must run whatever the predicate says: end it for the dispatch and begin it again.
    const auto run_depth24 = [&](const Depth24Job& job) {
        if (predicate.buffer) vk.end_conditional_rendering(command_buffer);
        vk.depth24_run(command_buffer, job);
        if (predicate.buffer) vk.begin_conditional_rendering(command_buffer, &predicate);
    };

    const std::uint32_t marker_slot = gpu_markers::begin(command_buffer, commands, [](const Command& c) -> std::uintptr_t {
        if (const auto* d = std::get_if<Dispatch>(&c)) return d->pipeline;
        if (const auto* d = std::get_if<Draw>(&c)) return d->pipeline;
        if (const auto* d = std::get_if<ExecuteIndirect>(&c))
            return d->draw ? std::uintptr_t(d->draw->pipeline) : std::uintptr_t(d->pipeline);
        return 0;
    }, [](const Command& c) {
        std::array<std::uint32_t, 35> out{};
        if (const auto* d = std::get_if<Dispatch>(&c)) {
            std::copy(d->user_data.begin(), d->user_data.end(), out.begin());
            out[32] = d->x;
            out[33] = d->y;
            out[34] = d->z;
        } else if (const auto* e = std::get_if<ExecuteIndirect>(&c); e && e->kind == IndirectKind::dispatch) {
            // an indirect dispatch: its group counts are in GPU memory; their address, and z = ~0 to tell it apart
            std::copy(e->user_data.begin(), e->user_data.end(), out.begin());
            out[32] = std::uint32_t(e->argument_va);
            out[33] = std::uint32_t(e->argument_va >> 32);
            out[34] = ~0u;
        } else if (const Draw* d = detail::draw_state(c)) {
            // a draw's root arguments (an indirect draw's recorded state): what its shaders read from s8..
            std::copy(d->user_data.begin(), d->user_data.begin() + std::min<std::size_t>(32, d->user_data.size()),
                      out.begin());
        } else if (const auto* w = std::get_if<LabelWait>(&c)) {
            out[0] = std::uint32_t(w->address);
            out[1] = std::uint32_t(w->address >> 32);
            out[2] = std::uint32_t(w->reference);
            out[3] = std::uint32_t(w->reference >> 32);
            out[4] = w->comparison;
        } else if (const auto* w = std::get_if<LabelWrite>(&c)) {
            out[0] = std::uint32_t(w->address);
            out[1] = std::uint32_t(w->address >> 32);
            out[2] = std::uint32_t(w->value);
            out[3] = std::uint32_t(w->value >> 32);
            out[4] = w->timestamp;
        }
        return out;
    });
    // RADV writes the viewport registers on every vkCmdSetViewport, equal or not, and each write rolls the context
    // (RGP sp543: one roll per draw, 97-99% redundant viewport state). Only this list's draws set graphics state.
    DynamicStateCache dynamic;
    // One rendering scope for consecutive draws to the same attachments (views, area, layers), as one D3D12 pass:
    // within a scope Vulkan keeps the draws' attachment writes in order, so the barrier a new scope needs between
    // them (to_attachment) and the begin/end per draw go away (RGP sp543: ~44k cache flushes a frame, a drain per
    // draw). Any command that records outside rendering closes it first; diagnostics that copy or query around a
    // single draw keep one scope per draw.
    const bool batch_draws = !prepared.statistics_segment_count && !gpu_markers::draw_probe &&
                             !gpu_markers::draw_arg_words && !gpu_markers::draw_stat_pool &&
                             !gpu_markers::args_capture_on();
    struct OpenScope {
        bool active = false;
        std::array<VkImageView, detail::max_render_targets> colors{};
        std::size_t color_count = 0;
        VkImageView depth = VK_NULL_HANDLE;
        bool depth_on = false, stencil_on = false;
        VkExtent2D area{};
        std::uint32_t layers = 0;
    } open;
    const auto close_scope = [&] {
        if (!open.active) return;
        vk.end_rendering(command_buffer);
        open.active = false;
    };
    // Consecutive memory-only barriers (UAV, aliasing, global, buffer, a buffer's transition) as one: the union of
    // their scopes is never weaker than the run, as nothing runs between them (sp576: ~780 aliasing barriers a frame,
    // each a drain of its own)
    struct PendingBarrier {
        VkPipelineStageFlags2 src = 0, dst = 0;
        VkAccessFlags2 src_access = 0, dst_access = 0;
        bool any = false;
    } pending;
    const bool coalesce = vk.pipeline_barrier2 != nullptr;
    const auto flush_barrier = [&] {
        if (!pending.any) return;
        VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        barrier.srcStageMask = pending.src;
        barrier.dstStageMask = pending.dst;
        barrier.srcAccessMask = pending.src_access;
        barrier.dstAccessMask = pending.dst_access;
        VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dependency.memoryBarrierCount = 1;
        dependency.pMemoryBarriers = &barrier;
        vk.pipeline_barrier2(command_buffer, &dependency);
        pending = {};
    };
    // a legacy-flag barrier into the run, or recorded at once without coalescing
    const auto memory_barrier = [&](VkAccessFlags src_access, VkPipelineStageFlags src_stages, VkAccessFlags dst_access,
                                    VkPipelineStageFlags dst_stages) {
        if (!coalesce) return detail::memory_barrier(vk, command_buffer, src_access, src_stages, dst_access, dst_stages);
        detail::restrict_to_queue(vk, src_stages, src_access);
        detail::restrict_to_queue(vk, dst_stages, dst_access);
        pending.src |= src_stages;
        pending.dst |= dst_stages;
        pending.src_access |= src_access;
        pending.dst_access |= dst_access;
        pending.any = true;
    };
    tracy_cpu::Runs cpu_runs;  // Tracy: a CPU zone per run of one command type (diag/tracy.h)
    for (std::size_t i = 0; i < commands.size(); ++i) {
        const auto& command = commands[i];
        const auto& p = prepared.commands[i];
        cpu_runs.at(command.index(), gpu_markers::kind_name(std::uint8_t(command.index())));
        // Commands that record nothing here (label waits and writes are cuts between submissions) keep the scope
        if (open.active && !detail::draw_state(command) && !std::holds_alternative<LabelWait>(command) &&
            !std::holds_alternative<LabelWrite>(command))
            close_scope();
        const bool memory_only =
            std::holds_alternative<UavBarrier>(command) || std::holds_alternative<AliasingBarrier>(command) ||
            std::holds_alternative<GlobalBarrier>(command) || std::holds_alternative<BufferBarrier>(command) ||
            std::holds_alternative<LabelWait>(command) || std::holds_alternative<LabelWrite>(command) ||
            (std::holds_alternative<TransitionBarrier>(command) && !p.binding.image);
        if (!memory_only) {
#if defined(TRACY_ENABLE)
            if (pending.any && tracy_gpu::connected()) {
                tracy_gpu::end_command();
                BT_TRACY_GPU_ZONE("barriers");
                flush_barrier();
            } else {
                flush_barrier();
            }
#else
            flush_barrier();
#endif
        }
        gpu_markers::reached(command_buffer, marker_slot, std::uint32_t(i));
        if (gpu_kinds::times) {  // the performance overlay's GPU time by kind: a timestamp where the kind changes
            std::uint8_t kind = gpu_kinds::kNone;
            if (std::holds_alternative<Dispatch>(command)) kind = p.pipeline.gpu_kind;
            else if (const auto* e = std::get_if<ExecuteIndirect>(&command))
                kind = e->kind == IndirectKind::dispatch ? p.pipeline.gpu_kind : gpu_kinds::raster;
            else if (std::holds_alternative<Draw>(command)) kind = gpu_kinds::raster;
            else if (std::holds_alternative<BuildAccelerationStructure>(command) ||
                     std::holds_alternative<CopyAccelerationStructure>(command) ||
                     std::holds_alternative<AccelerationStructurePostbuild>(command))
                kind = gpu_kinds::ray_tracing;
            else if (!memory_only && !std::holds_alternative<DebugMarker>(command) &&
                     !std::holds_alternative<Predication>(command))
                kind = gpu_kinds::other;
            if (kind != gpu_kinds::kNone) gpu_kinds::mark(command_buffer, kind);
        }
#if defined(TRACY_ENABLE)
        if (tracy_gpu::connected()) {  // Tracy's GPU zone per run of one kind of work (diag/tracy_gpu.h)
            static thread_local std::uint8_t tracy_kind = 0xff;
            static thread_local VkCommandBuffer tracy_cb = VK_NULL_HANDLE;
            std::uint8_t kind = 0xff;
            if (std::holds_alternative<Dispatch>(command)) kind = p.pipeline.gpu_kind;
            else if (const auto* e = std::get_if<ExecuteIndirect>(&command))
                kind = e->kind == IndirectKind::dispatch ? p.pipeline.gpu_kind : gpu_kinds::raster;
            else if (std::holds_alternative<Draw>(command)) kind = gpu_kinds::raster;
            if (kind != 0xff && (kind != tracy_kind || tracy_cb != command_buffer || i == 0)) {
                tracy_gpu::kind(kind);
                tracy_kind = kind;
                tracy_cb = command_buffer;
            }
        }
        // Tracy's GPU zone for this command, named by its pipeline's shader or its type; consecutive draws with one
        // pipeline share one (diag/tracy_gpu.h)
        if (!memory_only && tracy_gpu::connected()) {
            std::uintptr_t pipeline = 0, merge = 0;
            if (const auto* d = std::get_if<Dispatch>(&command)) pipeline = d->pipeline;
            else if (const auto* d = std::get_if<Draw>(&command)) pipeline = merge = d->pipeline;
            else if (const auto* d = std::get_if<ExecuteIndirect>(&command)) {
                pipeline = d->draw ? std::uintptr_t(d->draw->pipeline) : std::uintptr_t(d->pipeline);
                if (d->draw) merge = pipeline;
            }
            tracy_gpu::command(merge, tracy_gpu::name_for(pipeline, gpu_markers::kind_name(std::uint8_t(command.index())),
                                                          &gpu_markers::pipeline_name));
        }
#endif
        if (next_query < prepared.queries.size() && prepared.queries[next_query].command == i) {
            emit_query(prepared, prepared.queries[next_query++], command_buffer, vk, predicate);
            continue;
        }
        // Helpers run outside the per-command rendering scopes; both segment endpoints stay outside too.
        const auto end_statistics = [&] {
            detail::end_statistics_segment(prepared, p.statistics_end, command_buffer, vk);
        };
        const auto begin_statistics = [&] {
            detail::begin_statistics_segment(prepared, p.statistics_begin, command_buffer, vk);
        };
        // A draw of the other kind inside a statistics query starts a segment in its pool (D3D-291), before the
        // draw's own rendering scope begins.
        if (std::holds_alternative<Draw>(command) || std::holds_alternative<ExecuteIndirect>(command)) {
            end_statistics();
            begin_statistics();
        }
        if (const auto* predication = std::get_if<Predication>(&command)) {
            // Conditional rendering cannot nest, so a new predicate ends the previous one first.
            if (predicate.buffer) vk.end_conditional_rendering(command_buffer);
            predicate.buffer = predication->buffer ? p.predicate.scratch : VK_NULL_HANDLE;
            if (predicate.buffer) {
                end_statistics();
                vk.capture_predicate(command_buffer, p.predicate);
                begin_statistics();
                predicate.offset = p.predicate.offset + 8;
                // Vulkan discards the commands when the word is 0, which is EQUAL_ZERO; INVERTED gives NOT_EQUAL_ZERO.
                predicate.flags = predication->op == d3d12_predication::not_equal_zero
                                      ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT
                                      : 0;
                vk.begin_conditional_rendering(command_buffer, &predicate);
            }
            continue;
        }
        const ResourceId id = std::visit(
            [](const auto& c) -> ResourceId {
                using T = std::decay_t<decltype(c)>;
                if constexpr (std::is_same_v<T, ClearRenderTarget> || std::is_same_v<T, ClearDepthStencil>)
                    return c.target.resource;
                else if constexpr (std::is_same_v<T, ClearUnorderedAccess>)
                    return c.view.resource;
                else if constexpr (requires { c.resource; })
                    return c.resource;
                else
                    return 0;
            },
            command);

        // The common commands first: draws (direct and indirect), indirect dispatches and dispatches are most of a
        // list, and each one used to fail every other type test below first (test104: ~20% of the submission thread)
        if (const Draw* draw = detail::draw_state(command)) {
            const detail::PreparedDraw& d = prepared.draws[p.draw];
            constexpr VkAccessFlags color_access =
                VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            constexpr VkAccessFlags depth_access =
                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            constexpr VkPipelineStageFlags depth_stages =
                VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            const GraphicsPipeline& graphics = *d.graphics;
            // A console pipeline is built for the target it draws to (format_variant), so the target's aspects count:
            // its description names a placeholder D32S8, and a D16 shadow map bound as a stencil attachment too was
            // never written (sp275-sp279: shadow maps and depth passes kept their clear values)
            const VkImageAspectFlags depth_aspects =
                graphics.formats_from_targets ? d.depth.binding.aspects : graphics.depth_aspects;
            const bool depth_on = d.depth.id && (depth_aspects & VK_IMAGE_ASPECT_DEPTH_BIT);
            const bool stencil_on = d.depth.id && (depth_aspects & VK_IMAGE_ASPECT_STENCIL_BIT);
            bool same_scope = batch_draws && open.active && open.color_count == d.colors.size() &&
                              open.depth == (d.depth.id ? d.depth.view : VK_NULL_HANDLE) &&
                              open.depth_on == depth_on && open.stencil_on == stencil_on &&
                              open.area.width == d.area.width && open.area.height == d.area.height &&
                              open.layers == d.layers;
            for (std::size_t slot = 0; same_scope && slot < d.colors.size(); ++slot)
                same_scope = open.colors[slot] == (d.colors[slot].id ? d.colors[slot].view : VK_NULL_HANDLE);
            if (!same_scope) close_scope();
            std::array<VkRenderingAttachmentInfo, detail::max_render_targets> colors;
            colors.fill({VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO});
            for (std::size_t slot = 0; slot < d.colors.size(); ++slot) {
                const auto& a = d.colors[slot];
                if (!a.id) continue;  // an unbound slot: no image view, writes are dropped
                const VkImageLayout layout = image_layout(a.binding, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                if (!same_scope)
                    detail::to_attachment(vk, command_buffer, a, layout, color_access,
                                          VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, tracker, separate);
                colors[slot].imageView = a.view;
                colors[slot].imageLayout = layout;
                colors[slot].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                colors[slot].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            if (d.depth.id) {
                const VkImageLayout layout = image_layout(d.depth.binding, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                if (!same_scope)
                    detail::to_attachment(vk, command_buffer, d.depth, layout, depth_access, depth_stages, tracker,
                                          separate);
                depth.imageView = d.depth.view;
                depth.imageLayout = layout;
                depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            }
            VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
            rendering.renderArea = {{0, 0}, d.area};
            rendering.layerCount = d.layers;  // array views: SV_RenderTargetArrayIndex picks the layer
            rendering.colorAttachmentCount = std::uint32_t(d.colors.size());
            rendering.pColorAttachments = colors.data();
            if (depth_on) rendering.pDepthAttachment = &depth;
            if (stencil_on) rendering.pStencilAttachment = &depth;
            const std::uint64_t capture_address =
                gpu_markers::draw_probe
                    ? gpu_markers::draw_probe(command_buffer, std::uintptr_t(draw->pipeline), draw->user_data.data())
                    : 0;
            const auto* stat_indirect = std::get_if<ExecuteIndirect>(&command);
            const std::uint32_t stat_slot =
                gpu_markers::draw_stat_pool && !prepared.statistics_segment_count && vk.begin_query && vk.end_query
                    ? gpu_markers::draw_stats_reset(command_buffer, vk.reset_query_pool, std::uintptr_t(draw->pipeline),
                                                    stat_indirect ? stat_indirect->kind == IndirectKind::dispatch_mesh
                                                                  : draw->mesh)
                    : gpu_markers::kDrawStatSlots;
            // An indirect mesh draw's group counts (its draw count when counted) for the hang report, copied before
            // the render pass opens (no copies inside one)
            if (!same_scope && stat_indirect && stat_indirect->kind == IndirectKind::dispatch_mesh)
                gpu_markers::capture_args(
                    command_buffer, stat_indirect->count_buffer ? p.source.buffer : p.binding.buffer,
                    stat_indirect->count_buffer ? p.source.buffer_offset + stat_indirect->count_offset
                                                : p.binding.buffer_offset + stat_indirect->argument_offset,
                    marker_slot, std::uint32_t(i));
            if (!same_scope) {
                vk.begin_rendering(command_buffer, &rendering);
                if (batch_draws) {
                    open.active = true;
                    open.color_count = d.colors.size();
                    for (std::size_t slot = 0; slot < d.colors.size(); ++slot)
                        open.colors[slot] = d.colors[slot].id ? d.colors[slot].view : VK_NULL_HANDLE;
                    open.depth = d.depth.id ? d.depth.view : VK_NULL_HANDLE;
                    open.depth_on = depth_on;
                    open.stencil_on = stencil_on;
                    open.area = d.area;
                    open.layers = d.layers;
                }
            }
            if (stat_slot < gpu_markers::kDrawStatSlots)
                vk.begin_query(command_buffer, gpu_markers::draw_stat_pool, stat_slot, 0);

            ShaderUserData data{};
            std::copy(draw->user_data.begin(), draw->user_data.end(), data.s);
            data.heap_base = vk.heap_base;
            data.code_base = graphics.code_base;
            // BOOTYTRAP_MESH_CAPTURE: the address in slots 30-31; other mesh draws get 0 there, so a capture-built mesh
            // shader writes nothing (the slots also carry the quad sample mask, ~0 by default: sp300 faulted on it)
            const bool mesh = stat_indirect ? stat_indirect->kind == IndirectKind::dispatch_mesh : draw->mesh;
            if (capture_address || (mesh && gpu_markers::draw_probe)) {
                data.s[30] = std::uint32_t(capture_address);
                data.s[31] = std::uint32_t(capture_address >> 32);
            }
            vk.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, d.pipeline);
            if (graphics.bindless_set) {
                const VkDescriptorSet set0 = vk.bindless_set ? vk.bindless_set : graphics.bindless_set;
                vk.bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.layout, 0, 1,
                                        &set0, 0, nullptr);
            }
            vk.push_constants(command_buffer, graphics.layout, graphics.push_stages, 0, kUserDataBytes, &data);
            // Translated vertex shaders write D3D clip coordinates (y up); a negative-height viewport keeps the
            // image upright, and winding as D3D12 sees it.
            const Viewport& v = draw->viewport;
            const VkViewport viewport{v.x, v.y + v.height, v.width, -v.height, v.min_depth, v.max_depth};
            if (dynamic.viewport(viewport)) vk.set_viewport(command_buffer, 0, 1, &viewport);
            const Rect& s = draw->scissor;
            const VkRect2D scissor{{std::max(0, s.left), std::max(0, s.top)},
                                   {std::uint32_t(std::max(0, s.right - std::max(0, s.left))),
                                    std::uint32_t(std::max(0, s.bottom - std::max(0, s.top)))}};
            if (dynamic.scissor(scissor)) vk.set_scissor(command_buffer, 0, 1, &scissor);
            // A mesh pipeline has no input assembly: its topology comes from the shader, and neither the topology
            // nor primitive restart is dynamic state there (VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065).
            // Binding it leaves both undefined for the next draw.
            if (!draw->mesh) {
                const VkPrimitiveTopology topology = detail::vulkan_topology(draw->topology);
                const bool restart = draw->indexed && detail::strip_topology(topology) &&
                                     ((graphics.strip_cut == 1 && d.index_type == VK_INDEX_TYPE_UINT16) ||
                                      (graphics.strip_cut == 2 && d.index_type == VK_INDEX_TYPE_UINT32));
                if (dynamic.topology(topology)) vk.set_primitive_topology(command_buffer, topology);
                if (dynamic.restart(restart)) vk.set_primitive_restart_enable(command_buffer, restart ? VK_TRUE : VK_FALSE);
            } else {
                dynamic.forget_input_assembly();
            }
            const std::uint32_t stencil_front = graphics.xbox_stencil_reference_override
                                                     ? graphics.xbox_stencil_reference_front
                                                     : draw->stencil_front;
            const std::uint32_t stencil_back = graphics.xbox_stencil_reference_override
                                                    ? graphics.xbox_stencil_reference_back
                                                    : draw->stencil_back;
            if (dynamic.stencil(stencil_front, stencil_back)) {
                vk.set_stencil_reference(command_buffer, VK_STENCIL_FACE_FRONT_BIT, stencil_front);
                vk.set_stencil_reference(command_buffer, VK_STENCIL_FACE_BACK_BIT, stencil_back);
            }
            // Depth bounds are dynamic only in pipelines that test them: any other pipeline leaves them undefined
            if (graphics.depth_bounds && vk.set_depth_bounds) {
                if (dynamic.depth_bounds(draw->depth_bounds[0], draw->depth_bounds[1]))
                    vk.set_depth_bounds(command_buffer, draw->depth_bounds[0], draw->depth_bounds[1]);
            } else {
                dynamic.forget_depth_bounds();
            }
            if (dynamic.blend(draw->blend_factor.data())) vk.set_blend_constants(command_buffer, draw->blend_factor.data());
            for (std::uint32_t slot = 0; slot < d.vertex_buffers.size(); ++slot) {
                if (!d.vertex_buffers[slot]) continue;
                vk.bind_vertex_buffers2(command_buffer, slot, 1, &d.vertex_buffers[slot], &d.vertex_offsets[slot],
                                        &d.vertex_sizes[slot], &d.vertex_strides[slot]);
            }
            if (const auto* ind = std::get_if<ExecuteIndirect>(&command)) {
                const VkDeviceSize arguments = p.binding.buffer_offset + ind->argument_offset;
                const VkDeviceSize count = p.source.buffer_offset + ind->count_offset;
                bootytrap::stats::indirect_draws.hit();
                if (ind->kind == IndirectKind::draw_indexed)
                    vk.bind_index_buffer(command_buffer, d.index_buffer, d.index_offset, d.index_type);
                if (ind->count_buffer) {
                    if (ind->kind == IndirectKind::draw)
                        vk.draw_indirect_count(command_buffer, p.binding.buffer, arguments, p.source.buffer, count,
                                               ind->max_count, ind->stride);
                    else if (ind->kind == IndirectKind::draw_indexed)
                        vk.draw_indexed_indirect_count(command_buffer, p.binding.buffer, arguments, p.source.buffer,
                                                       count, ind->max_count, ind->stride);
                    else
                        vk.draw_mesh_tasks_indirect_count(command_buffer, p.binding.buffer, arguments, p.source.buffer,
                                                          count, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::draw) {
                    vk.draw_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::draw_indexed) {
                    vk.draw_indexed_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count, ind->stride);
                } else {
                    vk.draw_mesh_tasks_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count,
                                                ind->stride);
                }
            } else if (draw->mesh) {
                bootytrap::stats::mesh_draws.hit();
                vk.draw_mesh_tasks(command_buffer, draw->count, draw->instances, draw->first);
            } else if (draw->indexed) {
                vk.bind_index_buffer(command_buffer, d.index_buffer, d.index_offset, d.index_type);
                bootytrap::stats::draws.hit();
                vk.draw_indexed(command_buffer, draw->count, draw->instances, draw->first, draw->base_vertex,
                                draw->first_instance);
            } else {
                bootytrap::stats::draws.hit();
                vk.draw(command_buffer, draw->count, draw->instances, draw->first, draw->first_instance);
            }
            if (stat_slot < gpu_markers::kDrawStatSlots)
                vk.end_query(command_buffer, gpu_markers::draw_stat_pool, stat_slot);
            if (!batch_draws) vk.end_rendering(command_buffer);
            if (const auto* ind = std::get_if<ExecuteIndirect>(&command); ind && gpu_markers::draw_arg_words)
                gpu_markers::capture_draw_args(command_buffer, p.binding.buffer,
                                               p.binding.buffer_offset + ind->argument_offset,
                                               ind->count_buffer ? p.source.buffer : VK_NULL_HANDLE,
                                               p.source.buffer_offset + ind->count_offset,
                                               std::uintptr_t(draw->pipeline), ind->kind == IndirectKind::dispatch_mesh);
        } else if (const auto* ind = std::get_if<ExecuteIndirect>(&command);
                   ind && (ind->kind == IndirectKind::dispatch || !ind->draw)) {
            const VkDeviceSize arguments = p.binding.buffer_offset + ind->argument_offset;
            if (ind->count_buffer && ind->kind != IndirectKind::dispatch) {
                const VkDeviceSize count = p.source.buffer_offset + ind->count_offset;
                if (ind->kind == IndirectKind::draw) {
                    bootytrap::stats::indirect_draws.hit();
                    vk.draw_indirect_count(command_buffer, p.binding.buffer, arguments, p.source.buffer,
                                           count, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::draw_indexed) {
                    bootytrap::stats::indirect_draws.hit();
                    vk.draw_indexed_indirect_count(command_buffer, p.binding.buffer, arguments,
                                                   p.source.buffer, count, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::dispatch_mesh) {
                    bootytrap::stats::indirect_draws.hit();
                    vk.draw_mesh_tasks_indirect_count(command_buffer, p.binding.buffer, arguments, p.source.buffer,
                                                      count, ind->max_count, ind->stride);
                }
            } else {
                if (ind->kind == IndirectKind::draw) {
                    bootytrap::stats::indirect_draws.hit();
                    vk.draw_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::draw_indexed) {
                    bootytrap::stats::indirect_draws.hit();
                    vk.draw_indexed_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count, ind->stride);
                } else if (ind->kind == IndirectKind::dispatch_mesh) {
                    bootytrap::stats::indirect_draws.hit();
                    vk.draw_mesh_tasks_indirect(command_buffer, p.binding.buffer, arguments, ind->max_count,
                                                ind->stride);
                } else if (ind->kind == IndirectKind::dispatch) {
                    if (ind->count_buffer) {
                        // No D3D12 query must count this internal compute pass as an application dispatch.
                        end_statistics();
                        vk.emit_counted_dispatch(command_buffer, p.counted_dispatch);
                        begin_statistics();
                    }
                    if (ind->pipeline) {
                        ShaderUserData data{};
                        std::copy(ind->user_data.begin(), ind->user_data.end(), data.s);
                        data.heap_base = vk.heap_base;
                        data.code_base = p.pipeline.code_base;
                        vk.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline.pipeline);
                        if (p.pipeline.bindless_set) {
                            const VkDescriptorSet set0 = vk.bindless_set ? vk.bindless_set : p.pipeline.bindless_set;
                            vk.bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline.layout, 0,
                                                    1, &set0, 0, nullptr);
                        }
                        vk.push_constants(command_buffer, p.pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                          p.pipeline.push_bytes, &data);
                        submit_stall::dispatched(std::uintptr_t(ind->pipeline), data.s);
                        if (gpu_markers::bvh_snapshot)
                            gpu_markers::bvh_snapshot(command_buffer, std::uintptr_t(ind->pipeline), data.s, marker_slot,
                                                      std::uint32_t(i));
                        if (gpu_markers::table_snapshot)
                            gpu_markers::table_snapshot(command_buffer, std::uintptr_t(ind->pipeline), data.s,
                                                        marker_slot, std::uint32_t(i));
                    }
                    const std::uint32_t copied = gpu_markers::capture_args(
                        command_buffer, ind->count_buffer ? p.counted_dispatch.indirect : p.binding.buffer,
                        ind->count_buffer ? p.counted_dispatch.offset : arguments, marker_slot, std::uint32_t(i));
                    static auto& via_copy = bootytrap::stats::named("indirect.dispatch_from_copy");
                    static auto& counted = bootytrap::stats::named("indirect.dispatch_counted");
                    static auto& several = bootytrap::stats::named("indirect.dispatch_several");
                    if (ind->count_buffer) counted.fetch_add(1, std::memory_order_relaxed);
                    else if (ind->max_count > 1) several.fetch_add(1, std::memory_order_relaxed);
                    if (gpu_markers::args_copy_on() && copied < gpu_markers::kArgSlots && !ind->count_buffer &&
                        ind->max_count == 1 && !skip_dispatch(std::uintptr_t(ind->pipeline))) {
                        via_copy.fetch_add(1, std::memory_order_relaxed);
                        bootytrap::stats::indirect_dispatches.hit();
                        gpu_markers::args_ready(command_buffer);
                        vk.dispatch_indirect(command_buffer, gpu_markers::arg_buffer, VkDeviceSize(copied) * 16);
                    } else {
                        for (std::uint32_t k = 0; k < ind->max_count && !skip_dispatch(std::uintptr_t(ind->pipeline));
                             ++k) {
                            bootytrap::stats::indirect_dispatches.hit();
                            vk.dispatch_indirect(command_buffer,
                                ind->count_buffer ? p.counted_dispatch.indirect : p.binding.buffer,
                                (ind->count_buffer ? p.counted_dispatch.offset + VkDeviceSize(k) * 12
                                                   : arguments + VkDeviceSize(k) * ind->stride));
                        }
                    }
                }
            }
        } else if (const auto* dispatch = std::get_if<Dispatch>(&command)) {
            ShaderUserData data{};
            std::copy(dispatch->user_data.begin(), dispatch->user_data.end(), data.s);
            data.heap_base = vk.heap_base;
            data.code_base = p.pipeline.code_base;
            std::copy(dispatch->thread_limit.begin(), dispatch->thread_limit.end(), data.thread_limit);
            vk.bind_pipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline.pipeline);
            if (p.pipeline.bindless_set) {
                const VkDescriptorSet set0 = vk.bindless_set ? vk.bindless_set : p.pipeline.bindless_set;
                vk.bind_descriptor_sets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline.layout, 0, 1,
                                        &set0, 0, nullptr);
            }
            vk.push_constants(command_buffer, p.pipeline.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.pipeline.push_bytes,
                              &data);
            submit_stall::dispatched(std::uintptr_t(dispatch->pipeline), data.s);
            bootytrap::stats::dispatches.hit();
            if (gpu_markers::bvh_snapshot)
                gpu_markers::bvh_snapshot(command_buffer, std::uintptr_t(dispatch->pipeline), data.s, marker_slot,
                                          std::uint32_t(i));
            if (gpu_markers::table_snapshot)
                gpu_markers::table_snapshot(command_buffer, std::uintptr_t(dispatch->pipeline), data.s, marker_slot,
                                            std::uint32_t(i));
            if (!skip_dispatch(std::uintptr_t(dispatch->pipeline))) {
                vk.dispatch(command_buffer, dispatch->x, dispatch->y, dispatch->z);
                if (gpu_markers::tree_readback)
                    gpu_markers::tree_readback(command_buffer, dispatch->pipeline, data.s);
            }
        } else if (const auto* transition = std::get_if<TransitionBarrier>(&command)) {
            const VulkanAccess from = vulkan_access(transition->before, p.binding.presentable, predicates);
            const VulkanAccess to = vulkan_access(transition->after, p.binding.presentable, predicates);
            if (!p.binding.image) {
                memory_barrier(from.access, from.stages, to.access, to.stages);
                continue;
            }
            const auto range = detail::planes_for_layout(p.binding, p.range, separate);
            const VkImageLayout new_layout = image_layout(p.binding, to.layout);
            auto pieces = detail::current(tracker, id, range, image_layout(p.binding, from.layout));
            detail::initialize(vk, command_buffer, p.binding, id, pieces, image_layout(p.binding, from.layout), tracker);
            for (const auto& piece : pieces)
                detail::image_barrier(vk, command_buffer, p.binding, piece.range, piece.layout, new_layout,
                                      from.access, from.stages, to.access, to.stages);
            if (tracker) tracker->set(id, range, new_layout);
        } else if (std::holds_alternative<UavBarrier>(command)) {
            const VulkanAccess uav = vulkan_access(d3d12_state::unordered_access, false);
            VkAccessFlags src_access = VK_ACCESS_SHADER_WRITE_BIT;
            VkAccessFlags dst_access = uav.access;
            VkPipelineStageFlags stages = uav.stages;
            if (vk.build_acceleration_structures) {
                src_access |= VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                dst_access |= VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                              VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
                stages |= VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            }
            memory_barrier(src_access, stages, dst_access, stages);
        } else if (std::holds_alternative<AliasingBarrier>(command)) {
            memory_barrier(VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        } else if (std::holds_alternative<GlobalBarrier>(command) || std::holds_alternative<BufferBarrier>(command)) {
            const auto [sync_before, sync_after, access_before, access_after] = std::visit(
                [](const auto& c) -> std::array<std::uint32_t, 4> {
                    if constexpr (requires { c.sync_before; })
                        return {c.sync_before, c.sync_after, c.access_before, c.access_after};
                    else
                        return {};
                },
                command);
            const BarrierScope src = vulkan_barrier_scope(sync_before, access_before, predicates);
            const BarrierScope dst = vulkan_barrier_scope(sync_after, access_after, predicates);
            VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            barrier.srcStageMask = src.stages;
            barrier.dstStageMask = dst.stages;
            barrier.srcAccessMask = src.access;
            barrier.dstAccessMask = dst.access;
            if (barrier.srcStageMask) detail::restrict_to_queue(vk, barrier.srcStageMask, barrier.srcAccessMask);
            if (barrier.dstStageMask) detail::restrict_to_queue(vk, barrier.dstStageMask, barrier.dstAccessMask);
            pending.src |= barrier.srcStageMask;
            pending.dst |= barrier.dstStageMask;
            pending.src_access |= barrier.srcAccessMask;
            pending.dst_access |= barrier.dstAccessMask;
            pending.any = true;
        } else if (const auto* texture = std::get_if<TextureBarrier>(&command)) {
            const auto range = detail::planes_for_layout(p.binding, p.range, separate);
            const bool discard = (texture->flags & texture_barrier_discard) ||
                                 texture->layout_before == d3d12_layout::undefined;
            const VkImageLayout new_layout =
                image_layout(p.binding, vulkan_layout(texture->layout_after, p.binding.presentable));
            LayoutPieces pieces;
            if (discard)
                pieces.push_back({range, VK_IMAGE_LAYOUT_UNDEFINED});
            else {
                const VkImageLayout before =
                    image_layout(p.binding, vulkan_layout(texture->layout_before, p.binding.presentable));
                pieces = detail::current(tracker, id, range, before);
                detail::initialize(vk, command_buffer, p.binding, id, pieces, before, tracker);
            }
            const BarrierScope src = vulkan_barrier_scope(texture->sync_before, texture->access_before, predicates);
            const BarrierScope dst = vulkan_barrier_scope(texture->sync_after, texture->access_after, predicates);
            // One barrier for each piece: nearly always one or two (LayoutPieces), which stay on the stack.
            std::array<VkImageMemoryBarrier2, 2> few;
            std::vector<VkImageMemoryBarrier2> many;
            if (pieces.size() > few.size()) many.resize(pieces.size());
            VkImageMemoryBarrier2* const barriers = many.empty() ? few.data() : many.data();
            std::uint32_t barrier_count = 0;
            for (const auto& piece : pieces) {
                VkImageMemoryBarrier2& b = barriers[barrier_count++];
                b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = src.stages;
                b.dstStageMask = dst.stages;
                b.srcAccessMask = src.access;
                b.dstAccessMask = dst.access;
                b.oldLayout = piece.layout;
                b.newLayout = new_layout;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = p.binding.image;
                b.subresourceRange = detail::layout_range(p.binding, piece.range);
                if (b.srcStageMask) detail::restrict_to_queue(vk, b.srcStageMask, b.srcAccessMask);
                if (b.dstStageMask) detail::restrict_to_queue(vk, b.dstStageMask, b.dstAccessMask);
            }
            VkDependencyInfo dependency{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dependency.imageMemoryBarrierCount = barrier_count;
            dependency.pImageMemoryBarriers = barriers;
            vk.pipeline_barrier2(command_buffer, &dependency);
            if (tracker) tracker->set(id, range, new_layout);
        } else if (const auto* color_clear = std::get_if<ClearRenderTarget>(&command)) {
            if (p.skip) continue;
            const VulkanAccess state = vulkan_access(d3d12_state::render_target, false);
            auto pieces = detail::current(tracker, id, p.range, image_layout(p.binding, state.layout));
            detail::initialize(vk, command_buffer, p.binding, id, pieces, image_layout(p.binding, state.layout), tracker);
            const VkClearColorValue color = detail::render_target_clear_color(p.clear_format, color_clear->color);
            if (p.rects.empty()) {
                detail::round_trip(vk, command_buffer, p.binding, pieces, image_layout(p.binding, transfer_dst.layout),
                                   state, transfer_dst.access, transfer_dst.stages, [&] {
                    vk.clear_color_image(command_buffer, p.binding.image, image_layout(p.binding, transfer_dst.layout),
                                         &color, 1, &p.range);
                });
                continue;
            }
            const VkImageLayout attachment = image_layout(p.binding, state.layout);
            detail::round_trip(vk, command_buffer, p.binding, pieces, attachment, state, state.access,
                               state.stages, [&] {
                VkRenderingAttachmentInfo info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                info.imageView = p.view;
                info.imageLayout = attachment;
                info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                rendering.renderArea = {{0, 0}, detail::mip_extent(p.binding, color_clear->target.mip)};
                rendering.layerCount = color_clear->target.layer_count;
                rendering.colorAttachmentCount = 1;
                rendering.pColorAttachments = &info;
                vk.begin_rendering(command_buffer, &rendering);
                VkClearAttachment attachment_clear{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
                attachment_clear.clearValue.color = color;
                vk.clear_attachments(command_buffer, 1, &attachment_clear, std::uint32_t(p.rects.size()), p.rects.data());
                vk.end_rendering(command_buffer);
            });
        } else if (const auto* depth_clear = std::get_if<ClearDepthStencil>(&command)) {
            if (p.skip) continue;
            // With separate layouts only the cleared planes move; otherwise both do.
            const auto range = detail::planes_for_layout(p.binding, p.range, separate);
            const VulkanAccess state = vulkan_access(d3d12_state::depth_write, false);
            auto pieces = detail::current(tracker, id, range, image_layout(p.binding, state.layout));
            detail::initialize(vk, command_buffer, p.binding, id, pieces, image_layout(p.binding, state.layout), tracker);
            const float depth = p.binding.depth24 ? depth24_clear_value(depth_clear->depth)  // see depth24.h
                                : p.binding.format == VK_FORMAT_D16_UNORM
                                    ? detail::quantize_unorm(depth_clear->depth, 65535.0)  // see quantize_unorm
                                    : depth_clear->depth;
            const VkClearDepthStencilValue value{depth, depth_clear->stencil};
            if (p.rects.empty()) {
                detail::round_trip(vk, command_buffer, p.binding, pieces, image_layout(p.binding, transfer_dst.layout),
                                   state, transfer_dst.access, transfer_dst.stages, [&] {
                    vk.clear_depth_stencil_image(command_buffer, p.binding.image,
                                                 image_layout(p.binding, transfer_dst.layout), &value, 1, &p.range);
                });
                continue;
            }
            const VkImageLayout attachment = image_layout(p.binding, state.layout);
            detail::round_trip(vk, command_buffer, p.binding, pieces, attachment, state, state.access,
                               state.stages, [&] {
                VkRenderingAttachmentInfo info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                info.imageView = p.view;
                info.imageLayout = attachment;
                info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                rendering.renderArea = {{0, 0}, detail::mip_extent(p.binding, depth_clear->target.mip)};
                rendering.layerCount = depth_clear->target.layer_count;
                if (p.range.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) rendering.pDepthAttachment = &info;
                if (p.range.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) rendering.pStencilAttachment = &info;
                vk.begin_rendering(command_buffer, &rendering);
                VkClearAttachment attachment_clear{p.range.aspectMask, 0, {}};
                attachment_clear.clearValue.depthStencil = value;
                vk.clear_attachments(command_buffer, 1, &attachment_clear, std::uint32_t(p.rects.size()), p.rects.data());
                vk.end_rendering(command_buffer);
            });
        } else if (const auto* uav = std::get_if<ClearUnorderedAccess>(&command)) {
            if (p.skip) continue;
            // The UAV state, widened to transfers: a later barrier from SYNC_CLEAR_UNORDERED_ACCESS_VIEW names the
            // clear stage, which is a transfer stage in the legacy masks.
            VulkanAccess state = vulkan_access(d3d12_state::unordered_access, false);
            state.access |= VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            state.stages |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            if (uav->view.buffer) {
                constexpr VkAccessFlags transfer = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                detail::memory_barrier(vk, command_buffer, state.access, state.stages, transfer,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
                for (std::size_t f = 0; f < p.fills.size(); ++f) {
                    if (f)  // rectangles may overlap
                        detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                               VK_PIPELINE_STAGE_TRANSFER_BIT, transfer, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    detail::emit_buffer_fill(vk, command_buffer, p.binding.buffer, p.element, p.fills[f][0],
                                             p.fills[f][1], p.fill_scratch, p.fill_scratch_offset);
                }
                detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       state.access, state.stages);
                continue;
            }
            // Cleared in place in GENERAL, the UAV layout, which transfer clears and attachments both accept.
            const VkImageLayout layout = image_layout(p.binding, state.layout);
            auto pieces = detail::current(tracker, id, p.range, layout);
            detail::initialize(vk, command_buffer, p.binding, id, pieces, layout, tracker);
            if (p.rects.empty()) {
                detail::round_trip(vk, command_buffer, p.binding, pieces, layout, state,
                                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, [&] {
                    vk.clear_color_image(command_buffer, p.binding.image, layout, &p.clear_color, 1, &p.range);
                });
                continue;
            }
            detail::round_trip(vk, command_buffer, p.binding, pieces, layout, state,
                               VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                               VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, [&] {
                VkRenderingAttachmentInfo info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                info.imageView = p.view;
                info.imageLayout = layout;
                info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                info.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                rendering.renderArea = {{0, 0}, detail::mip_extent(p.binding, uav->view.mip)};
                rendering.layerCount = uav->view.layer_count;
                rendering.colorAttachmentCount = 1;
                rendering.pColorAttachments = &info;
                vk.begin_rendering(command_buffer, &rendering);
                VkClearAttachment attachment_clear{VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
                attachment_clear.clearValue.color = p.clear_color;
                vk.clear_attachments(command_buffer, 1, &attachment_clear, std::uint32_t(p.rects.size()), p.rects.data());
                vk.end_rendering(command_buffer);
            });
        } else if (std::holds_alternative<CopyBuffer>(command) || std::holds_alternative<CopyTexture>(command) ||
                   std::holds_alternative<CopyResource>(command)) {
            const auto [dst_id, src_id] = copy_ids(command);
            if (!p.predicated_copy.empty()) {
                end_statistics();
                vk.emit_predicated_copy(command_buffer, p.predicated_copy);
                begin_statistics();
            } else if (!p.buffer_copies.empty()) {
                if (gpu_markers::copy_snapshot && p.source.va && p.binding.va)
                    for (const VkBufferCopy& r : p.buffer_copies)
                        if (r.srcOffset >= p.source.buffer_offset && r.dstOffset >= p.binding.buffer_offset)
                            gpu_markers::copy_snapshot(p.source.va + (r.srcOffset - p.source.buffer_offset),
                                                       p.binding.va + (r.dstOffset - p.binding.buffer_offset), r.size,
                                                       marker_slot, std::uint32_t(i));
                vk.copy_buffer(command_buffer, p.source.buffer, p.binding.buffer, std::uint32_t(p.buffer_copies.size()),
                               p.buffer_copies.data());
            } else if (p.staged) {
                // Depth <-> colour, or a block-compressed copy no one extent fits: the source into the scratch, then
                // the scratch into the destination. The destination's copy_layout comes after the scratch write, so
                // its barrier orders every earlier transfer write before the destination's (#860, Vonsek's
                // synchronization-validation run).
                const VkImageLayout src_layout = detail::copy_layout(
                    vk, command_buffer, p.source, src_id, detail::planes_for_layout(p.source, p.source_range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT, tracker);
                vk.copy_image_to_buffer(command_buffer, p.source.image, src_layout, p.staged,
                                        std::uint32_t(p.staged_reads.size()), p.staged_reads.data());
                detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                const VkImageLayout dst_layout = detail::copy_layout(
                    vk, command_buffer, p.binding, dst_id, detail::planes_for_layout(p.binding, p.range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, tracker);
                vk.copy_buffer_to_image(command_buffer, p.staged, p.binding.image, dst_layout,
                                        std::uint32_t(p.staged_writes.size()), p.staged_writes.data());
            } else if (!p.image_copies.empty()) {
                // A subresource can be both the source and destination only in a shared layout.
                const bool self = p.same_copy_subresource;
                const VkImageLayout src_layout = detail::copy_layout(
                    vk, command_buffer, p.source, src_id, detail::planes_for_layout(p.source, p.source_range, separate),
                    self ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    self ? VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT,
                    tracker);
                const VkImageLayout dst_layout = self ? src_layout : detail::copy_layout(
                    vk, command_buffer, p.binding, dst_id, detail::planes_for_layout(p.binding, p.range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, tracker);
                const auto count = std::uint32_t(p.image_copies.size());
                const auto depth_stencil = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
                if (std::holds_alternative<CopyResource>(command) &&
                    (p.binding.aspects & depth_stencil) == depth_stencil) {
                    // prepare_resource_copy groups regions by aspect. On RX 5700 XT (Windows driver
                    // 32.0.21045.5002), copying both groups in one command corrupts stencil in multi-mip
                    // arrays, even with validation clean. Order the aspect writes explicitly; a barrier
                    // before or after the bulk copy does not fix it. Keep all mips/layers batched per aspect.
                    const auto depth_count = p.source.mip_levels;
                    vk.copy_image(command_buffer, p.source.image, src_layout, p.binding.image, dst_layout,
                                  depth_count, p.image_copies.data());
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT);
                    vk.copy_image(command_buffer, p.source.image, src_layout, p.binding.image, dst_layout,
                                  count - depth_count, p.image_copies.data() + depth_count);
                } else {
                    vk.copy_image(command_buffer, p.source.image, src_layout, p.binding.image, dst_layout,
                                  count, p.image_copies.data());
                }
            } else if (p.binding.image) {
                VkBuffer source = p.source.buffer;
                std::vector<VkBufferImageCopy> converted;
                const std::vector<VkBufferImageCopy>* regions = &p.buffer_image_copies;
                if (p.tile_scratch) {
                    vk.copy_buffer(command_buffer, source, p.tile_scratch, std::uint32_t(p.tile_rows.size()),
                                   p.tile_rows.data());
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    source = p.tile_scratch;
                } else if (p.has_depth24) {
                    // The words become floats in the scratch buffer, which the copy then reads (tightly packed).
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    end_statistics();
                    for (const auto& part : p.depth24_parts) run_depth24(part);
                    begin_statistics();
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                           VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
                    converted = p.buffer_image_copies;
                    converted[0].bufferOffset = p.depth24.scratch_offset;
                    converted[0].bufferRowLength = 0;
                    converted[0].bufferImageHeight = 0;
                    regions = &converted;
                    source = p.depth24.scratch;
                }
                const VkImageLayout dst_layout = detail::copy_layout(
                    vk, command_buffer, p.binding, dst_id, detail::planes_for_layout(p.binding, p.range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, tracker);
                vk.copy_buffer_to_image(command_buffer, source, p.binding.image, dst_layout,
                                        std::uint32_t(regions->size()), regions->data());
            } else {
                const VkImageLayout src_layout = detail::copy_layout(
                    vk, command_buffer, p.source, src_id, detail::planes_for_layout(p.source, p.source_range, separate),
                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT, tracker);
                if (!p.has_depth24) {
                    const auto target = p.tile_scratch ? p.tile_scratch : p.binding.buffer;
                    vk.copy_image_to_buffer(command_buffer, p.source.image, src_layout, target,
                                            std::uint32_t(p.buffer_image_copies.size()), p.buffer_image_copies.data());
                    if (p.tile_scratch) {
                        detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT,
                                               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                               VK_PIPELINE_STAGE_TRANSFER_BIT);
                        vk.copy_buffer(command_buffer, p.tile_scratch, p.binding.buffer,
                                       std::uint32_t(p.tile_rows.size()), p.tile_rows.data());
                    }
                } else {
                    // The floats land tightly packed in the scratch buffer; the pass turns them into the footprint's words.
                    VkBufferImageCopy region = p.buffer_image_copies[0];
                    region.bufferOffset = p.depth24.scratch_offset;
                    region.bufferRowLength = 0;
                    region.bufferImageHeight = 0;
                    vk.copy_image_to_buffer(command_buffer, p.source.image, src_layout, p.depth24.scratch, 1, &region);
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
                    end_statistics();
                    for (const auto& part : p.depth24_parts) run_depth24(part);
                    begin_statistics();
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                           VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                           VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
                }
            }
        } else if (std::holds_alternative<ResolveSubresource>(command)) {
            // resolve_source and resolve_dest are the transfer layouts, as copy_source and copy_dest are.
            const auto [dst_id, src_id] = copy_ids(command);
            if (p.resolve_mode != VK_RESOLVE_MODE_NONE) {
                // A rendering scope of its own, with no draws: the source plane as the attachment, the destination
                // as its resolve target. Both go to the attachment layout and back. Resolves run in the colour
                // attachment output stage with colour attachment accesses, depth and stencil ones included.
                constexpr VkAccessFlags attachment_access =
                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                    VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                constexpr VkPipelineStageFlags attachment_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                                                   VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                const VulkanAccess source_state = vulkan_access(d3d12_state::resolve_source, false);
                const VulkanAccess dest_state = vulkan_access(d3d12_state::resolve_dest, false);
                const VkImageLayout source_layout = image_layout(p.source, source_state.layout);
                const VkImageLayout dest_layout = image_layout(p.binding, dest_state.layout);
                auto source_pieces = detail::current(
                    tracker, src_id, detail::planes_for_layout(p.source, p.source_range, separate), source_layout);
                detail::initialize(vk, command_buffer, p.source, src_id, source_pieces, source_layout, tracker);
                auto dest_pieces = detail::current(
                    tracker, dst_id, detail::planes_for_layout(p.binding, p.range, separate), dest_layout);
                detail::initialize(vk, command_buffer, p.binding, dst_id, dest_pieces, dest_layout, tracker);
                // The texels around the rectangle, kept in `staged` across the resolve (keep_around_resolve).
                const auto keep = [&](VkImageLayout wanted, VkAccessFlags access, auto&& copy) {
                    const VkImageLayout layout = image_layout(p.binding, wanted);
                    detail::round_trip(vk, command_buffer, p.binding, dest_pieces, layout, dest_state, access,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, [&] { copy(layout); });
                };
                const auto bands = std::uint32_t(p.staged_reads.size());
                if (p.staged) {
                    keep(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT, [&](VkImageLayout layout) {
                        vk.copy_image_to_buffer(command_buffer, p.binding.image, layout, p.staged, bands,
                                                p.staged_reads.data());
                    });
                    detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                           VK_PIPELINE_STAGE_TRANSFER_BIT);
                }
                const VkImageLayout source_attachment =
                    image_layout(p.source, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                const VkImageLayout dest_attachment =
                    image_layout(p.binding, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                detail::round_trip(vk, command_buffer, p.source, source_pieces, source_attachment, source_state,
                                   attachment_access, attachment_stages, [&] {
                    detail::round_trip(vk, command_buffer, p.binding, dest_pieces, dest_attachment, dest_state,
                                       attachment_access, attachment_stages, [&] {
                        if (p.resolve_framebuffer) {  // D3D-417 (prepare): the same resolve as a render pass
                            VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
                            begin.renderPass = p.resolve_pass;
                            begin.framebuffer = p.resolve_framebuffer;
                            begin.renderArea = {{p.resolve.srcOffset.x, p.resolve.srcOffset.y},
                                                {p.resolve.extent.width, p.resolve.extent.height}};
                            vk.begin_render_pass(command_buffer, &begin, VK_SUBPASS_CONTENTS_INLINE);
                            vk.end_render_pass(command_buffer);
                            return;
                        }
                        VkRenderingAttachmentInfo info{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
                        info.imageView = p.view;
                        info.imageLayout = source_attachment;
                        info.resolveMode = p.resolve_mode;
                        info.resolveImageView = p.resolve_view;
                        info.resolveImageLayout = dest_attachment;
                        info.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                        info.storeOp = VK_ATTACHMENT_STORE_OP_NONE;  // the source is only read
                        VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
                        rendering.renderArea = {{p.resolve.srcOffset.x, p.resolve.srcOffset.y},
                                                {p.resolve.extent.width, p.resolve.extent.height}};
                        rendering.layerCount = 1;
                        // One plane only, so independentResolve(None) never applies.
                        if (p.range.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) rendering.pDepthAttachment = &info;
                        else rendering.pStencilAttachment = &info;
                        vk.begin_rendering(command_buffer, &rendering);
                        vk.end_rendering(command_buffer);
                    });
                });
                if (p.staged) {
                    keep(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, [&](VkImageLayout layout) {
                        vk.copy_buffer_to_image(command_buffer, p.staged, p.binding.image, layout, bands,
                                                p.staged_reads.data());
                    });
                }
                continue;
            }
            const VkImageLayout src_layout = detail::copy_layout(
                vk, command_buffer, p.source, src_id, detail::planes_for_layout(p.source, p.source_range, separate),
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_TRANSFER_READ_BIT, tracker);
            const VkImageLayout dst_layout = detail::copy_layout(
                vk, command_buffer, p.binding, dst_id, detail::planes_for_layout(p.binding, p.range, separate),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, tracker);
            vk.resolve_image(command_buffer, p.source.image, src_layout, p.binding.image, dst_layout, 1, &p.resolve);
        } else if (const auto* marker = std::get_if<DebugMarker>(&command)) {
            if (!vk.insert_label || !vk.begin_label || !vk.end_label) continue;
            VkDebugUtilsLabelEXT label{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
            label.pLabelName = marker->label.c_str();
            if (marker->kind == DebugMarker::Kind::set) {
                vk.insert_label(command_buffer, &label);
            } else if (marker->kind == DebugMarker::Kind::begin) {
                vk.begin_label(command_buffer, &label);
                ++labels;
            } else if (labels) {
                vk.end_label(command_buffer);
                --labels;
            }
        } else if (std::holds_alternative<DiscardResource>(command)) {
            // oldLayout = UNDEFINED tells the driver the contents may go; the image stays in the layout the tracker
            // has for it, so later commands see no change. Without a tracker the layout is unknown, and a part
            // never used yet is still to be zero-filled: both are left alone. Without separate depth/stencil
            // layouts, discarding one plane would also discard the other, so that is left alone too.
            constexpr VkAccessFlags any_memory = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            for (const auto& range : p.discards) {
                if (!tracker || detail::planes_for_layout(p.binding, range, separate).aspectMask != range.aspectMask)
                    continue;
                LayoutPieces pieces;
                if (!tracker->pieces(id, range, pieces)) continue;
                for (const auto& piece : pieces)
                    if (piece.layout != VK_IMAGE_LAYOUT_UNDEFINED)
                        detail::image_barrier(vk, command_buffer, p.binding, piece.range, VK_IMAGE_LAYOUT_UNDEFINED,
                                              piece.layout, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                              any_memory, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
            }
        } else if (const auto* write = std::get_if<WriteImmediate>(&command)) {
            // vkCmdUpdateBuffer runs in the transfer stage. MARKER_OUT waits for every earlier command to finish
            // and sees its writes. MARKER_IN only needs them started, which Vulkan cannot express (TOP_OF_PIPE in a
            // first scope is no stage at all), so it waits for them to finish too, without their writes. DEFAULT is
            // ordered like any copy, by the application's barriers.
            if (write->mode == write_immediate_mode::marker_out)
                detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                       VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            else if (write->mode == write_immediate_mode::marker_in)
                detail::memory_barrier(vk, command_buffer, 0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT);
            // WriteBufferImmediate is unconditional on hardware D3D12 (measured on Intel and NVIDIA D3D12; not in
            // SetPredication's predicated list). Suspend conditional rendering around vkCmdUpdateBuffer because
            // Intel's Windows Vulkan driver suppresses it after PredicateReducer::capture's compute dispatch.
            if (predicate.buffer) vk.end_conditional_rendering(command_buffer);
            vk.update_buffer(command_buffer, p.write_buffer, p.write_offset, 4, &write->value);
            if (predicate.buffer) vk.begin_conditional_rendering(command_buffer, &predicate);
        } else if (std::holds_alternative<AtomicCopyBuffer>(command)) {
            // Every earlier write, to the dependent resources among others, finishes and is visible before the copy.
            // Vulkan promises no atomicity for a transfer; that a naturally aligned 4- or 8-byte copy is one write
            // is an assumption about the hardware (docs/d3d12_vulkan.md, section 4.2).
            detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
            vk.copy_buffer(command_buffer, p.source.buffer, p.binding.buffer, 1, p.buffer_copies.data());
        } else if (const auto* xdxr_build = std::get_if<BuildAccelerationStructure>(&command);
                   xdxr_build && vk.xdxr_record) {
            vk.xdxr_record(command_buffer, *xdxr_build);
        } else if (const auto* copy = std::get_if<CopyAccelerationStructure>(&command)) {
            vk.xdxr_copy(command_buffer, copy->src_va, copy->dst_va, p.xdxr_bytes);
        } else if (std::holds_alternative<LabelWait>(command) || std::holds_alternative<LabelWrite>(command)) {
        } else if (const auto* detile = std::get_if<DetileToBuffer>(&command)) {
            vk.emit_detile(command_buffer, p.binding.buffer, p.binding.buffer_offset + detile->dst_offset, *detile);
        } else if (const auto* memory = std::get_if<CopyMemory>(&command)) {
            // In list order, as the console's copy: every earlier write visible to it, and it to every later access
            detail::memory_barrier(vk, command_buffer, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT);
            const VkBufferCopy region{p.memory_src_offset, p.memory_dst_offset, memory->size};
            if (gpu_markers::copy_snapshot)
                gpu_markers::copy_snapshot(memory->src_va, memory->dst_va, memory->size, marker_slot, std::uint32_t(i));
            vk.copy_buffer(command_buffer, p.memory_src, p.memory_dst, 1, &region);
            detail::memory_barrier(vk, command_buffer, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        } else if (const auto* postbuild = std::get_if<AccelerationStructurePostbuild>(&command);
                   postbuild && !p.skip) {
            for (std::size_t s = 0; s < postbuild->sources.size(); ++s)
                vk.xdxr_postbuild(command_buffer, postbuild->sources[s], postbuild->dest_va + 8 * s);
        } else if (const auto* build = std::get_if<BuildAccelerationStructure>(&command)) {
            // The build's addresses are console VAs into the GPU address arena (heap_base is its device address).
            // A null VA (no index buffer, no transform) stays null: heap_base + 0 would name the arena's zero page.
            const VkDeviceSize heap_base = vk.heap_base;
            const auto addr = [&](std::uint64_t va) -> VkDeviceAddress { return va ? heap_base + va : 0; };
            std::vector<VkAccelerationStructureGeometryKHR> geoms;
            std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
            if (build->is_tlas) {
                VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
                g.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
                g.geometry.instances.arrayOfPointers = p.khr_instances ? VK_TRUE : VK_FALSE;
                g.geometry.instances.data.deviceAddress =
                    p.khr_instances ? p.khr_instances : addr(build->instances_va);
                geoms.push_back(g);
                ranges.push_back({build->instance_count, 0, 0, 0});
            } else {
                geoms.reserve(build->triangles.size());
                ranges.reserve(build->triangles.size());
                for (const auto& t : build->triangles) {
                    VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
                    g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
                    g.flags = t.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0u;
                    auto& tr = g.geometry.triangles;
                    tr.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
                    tr.vertexFormat = static_cast<VkFormat>(t.vertex_format);
                    tr.vertexData.deviceAddress = addr(t.vertex_va);
                    tr.vertexStride = t.vertex_stride;
                    tr.maxVertex = t.vertex_count ? (t.vertex_count - 1u) : 0u;
                    tr.indexType = (t.index_type == 1)
                                       ? VK_INDEX_TYPE_UINT16
                                       : ((t.index_type == 2) ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_NONE_KHR);
                    tr.indexData.deviceAddress = addr(t.index_va);
                    tr.transformData.deviceAddress = addr(t.transform_va);
                    geoms.push_back(g);
                    const std::uint32_t prim_count =
                        (t.index_type != 0 && t.index_count >= 3) ? (t.index_count / 3u) : (t.vertex_count / 3u);
                    ranges.push_back({prim_count, 0, 0, 0});
                }
            }
            VkAccelerationStructureBuildGeometryInfoKHR info{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
            info.type = build->is_tlas ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                                       : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            info.flags = build->build_flags;
            info.mode = build->update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                                      : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            info.srcAccelerationStructure = build->update ? p.accel_src : VK_NULL_HANDLE;
            info.dstAccelerationStructure = p.accel_dst;
            info.geometryCount = static_cast<std::uint32_t>(geoms.size());
            info.pGeometries = geoms.data();
            info.scratchData.deviceAddress = addr(build->scratch_va);
            const VkAccelerationStructureBuildRangeInfoKHR* range_ptr = ranges.data();
            vk.build_acceleration_structures(command_buffer, 1, &info, &range_ptr);
        }
    }
    flush_barrier();
    close_scope();
    gpu_markers::reached(command_buffer, marker_slot, std::uint32_t(commands.size()));
    // Predication does not carry over to the next command list.
    if (predicate.buffer) vk.end_conditional_rendering(command_buffer);
    if (!open_labels) close_labels(command_buffer, vk, own_labels);
}

// prepare + emit for one list. A failed replay leaves the command buffer and the tracker untouched.
// With `keep` and vk.create_segment_pool (and the sum helpers) set, overlapping occlusion or statistics queries get
// segment pools as in the batched path; the caller holds `keep` until the command buffer has completed.
template<typename Resolve>
ReplayResult replay(const CommandList& list, VkCommandBuffer command_buffer, Resolve&& resolve,
                    const ReplayFunctions& vk, LayoutTracker* tracker = nullptr,
                    std::vector<std::shared_ptr<const OcclusionSegmentPool>>* keep = nullptr) {
    if (tracker && tracker->separate_depth_stencil_layouts() != vk.separate_depth_stencil_layouts)
        return BOOTYTRAP_UNSUPPORTED();
    const bool pools = keep && vk.create_segment_pool && vk.sum_occlusion && vk.resolve_binary_occlusion &&
                       vk.sum_statistics && vk.sum_binary_occlusion;
    PreparedList prepared;
    if (const auto result = prepare(list, resolve, vk, prepared, pools); result != ReplayResult::success)
        return result;
    if (tracker && zero_clear_unavailable(prepared, vk, *tracker)) return BOOTYTRAP_UNSUPPORTED();
    std::shared_ptr<const OcclusionSegmentPool> physical, statistics;
    if (pools && prepared.segment_count &&
        !(physical = vk.create_segment_pool(VK_QUERY_TYPE_OCCLUSION, prepared.segment_count)))
        return BOOTYTRAP_UNSUPPORTED();
    if (pools && prepared.statistics_segment_count &&
        !(statistics = vk.create_segment_pool(VK_QUERY_TYPE_PIPELINE_STATISTICS, prepared.statistics_segment_count)))
        return BOOTYTRAP_UNSUPPORTED();
    QueryReplay queries;
    if (const auto result = queries.plan(prepared, physical, 0, pools, statistics, 0); result != ReplayResult::success)
        return result;
    emit(prepared, command_buffer, vk, tracker);
    queries.commit();  // the caller owns submission of the legacy command buffer
    if (keep) keep->insert(keep->end(), queries.retained.begin(), queries.retained.end());
    return ReplayResult::success;
}

} // namespace bootytrap
