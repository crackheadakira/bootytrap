// The PreparedList, query segment planning, and prepare(): every command checked and resolved before any is written.
#pragma once

#include "vulkan/replay_barriers.h"
#include "vulkan/replay_pipelines.h"
#include "vulkan/replay_functions.h"
#include "vulkan/replay_detail.h"
#include "vulkan/replay_draws.h"
#include "vulkan/command_list.h"
#include "vulkan/label_wait.h"
#include "diag/gpu_markers.h"
#include "diag/tracy.h"
#include "vulkan/depth24.h"
#include "vulkan/uav_clear.h"
#include "vulkan/resource_tiling.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace bootytrap {

// Destination and source of a copy or resolve command.
inline std::pair<ResourceId, ResourceId> copy_ids(const Command& command) {
    if (const auto* c = std::get_if<CopyBuffer>(&command)) return {c->dst, c->src};
    if (const auto* c = std::get_if<CopyTexture>(&command)) return {c->dst.resource, c->src.resource};
    if (const auto* c = std::get_if<CopyResource>(&command)) return {c->dst, c->src};
    if (const auto* c = std::get_if<ResolveSubresource>(&command)) return {c->dst, c->src};
    return {0, 0};
}

// The heap, type and query range of a query command; count 0 for any other command.
struct QueryRange {
    QueryHeapId heap = 0;
    std::uint32_t type = 0;
    std::uint32_t first = 0;
    std::uint32_t count = 0;
};

inline QueryRange query_range(const Command& command) {
    if (const auto* q = std::get_if<BeginQuery>(&command)) return {q->heap, q->type, q->index, 1};
    if (const auto* q = std::get_if<EndQuery>(&command)) return {q->heap, q->type, q->index, 1};
    if (const auto* q = std::get_if<ResolveQueries>(&command)) return {q->heap, q->type, q->first, q->count};
    return {};
}

// A list checked against the current resources, ready to emit.
class PreparedList {
public:
    const CommandList* list = nullptr;
    std::vector<detail::Prepared> commands;
    // Entries a shorter list left over, kept for the next longer one: resizing down and up destroyed and rebuilt them
    // when lists of different lengths took turns in this slot (sp651)
    std::vector<detail::Prepared> spare_commands;
    // The draws' own data, by Prepared::draw. Kept from one execution to the next like the PreparedList itself: the
    // first draw_count entries are this list's, and the rest keep their vectors' storage for later draws.
    std::vector<detail::PreparedDraw> draws;
    std::size_t draw_count = 0;
    std::vector<detail::PreparedQuery> queries;
    VkQueryPool segment_pool = VK_NULL_HANDLE;
    std::uint32_t segment_base = 0;
    std::uint32_t segment_count = 0;
    bool precise_segments = false;
    // Physical pipeline-statistics segments (plan_statistics_segments), in a pool of their own.
    VkQueryPool statistics_pool = VK_NULL_HANDLE;
    std::uint32_t statistics_base = 0;
    std::uint32_t statistics_segment_count = 0;
    // The list's statistics queries overlap (D3D-252): without a statistics pool they cannot run whole, because
    // two Vulkan queries of one type may not be active at once; QueryReplay::plan refuses such a list.
    bool statistics_overlaps = false;
    // For each of those segments, whether it holds mesh draws and so runs in statistics_mesh_pool (D3D-291).
    std::vector<std::uint8_t> statistics_mesh;
    VkQueryPool statistics_mesh_pool = VK_NULL_HANDLE;
    // Copies, resolves and UAV clears that run as transfers, recorded while a predicate was set. D3D12 skips them
    // when the predicate says so, but Vulkan's conditional rendering does not cover transfer commands, so they run
    // unconditionally (docs/d3d12_vulkan.md section 4.7). Counted so the caller can report it.
    std::size_t unpredicated_copies = 0;
    // Set when any command writes to a host_readable (READBACK) buffer so VulkanQueue only flushes to HOST_BIT when needed.
    bool wrote_readback = false;
    VkPipelineStageFlags2 readback_src_stages = 0;
};

inline ReplayResult plan_occlusion_segments(PreparedList& out) {
    // Active logical queries cover a contiguous range of physical slots. A Begin or End closes the old
    // slot and opens a new one if any query remains active. Each shared interval is recorded only once.
    std::map<std::pair<QueryHeapId, std::uint32_t>, std::uint32_t> active;
    std::uint32_t current = detail::PreparedQuery::no_segment;
    for (auto& query : out.queries) {
        const Command& command = out.list->commands()[query.command];
        if (std::holds_alternative<ResolveQueries>(command)) continue;
        const auto range = query_range(command);
        // Binary occlusion is virtualized alongside the ordinary kind (D3D-252): both are VK_QUERY_TYPE_OCCLUSION,
        // so one physical query is open at a time and a binary resolve normalizes the summed counts (0 or 1).
        if (range.type != d3d12_query::occlusion && range.type != d3d12_query::binary_occlusion) continue;
        const auto key = std::pair{range.heap, range.first};
        query.end_segment = current;
        if (std::holds_alternative<BeginQuery>(command)) {
            // A flattened bundle can reuse a slot already active in the parent list.
            if (!active.emplace(key, out.segment_count).second) return ReplayResult::invalid_query;
            out.precise_segments |= query.heap->precise;
        } else {
            const auto start = active.find(key);
            if (start == active.end()) return ReplayResult::invalid_query;
            query.first_result = start->second;
            query.result_count = out.segment_count - start->second;
            active.erase(start);
        }
        current = active.empty() ? detail::PreparedQuery::no_segment : out.segment_count++;
        query.begin_segment = current;
    }
    return active.empty() ? ReplayResult::success : ReplayResult::invalid_query;
}

// Helper dispatches must not contribute to the application's CSInvocations (D3D-162). Query resolves and
// ordinary helper commands share one sequence of physical statistics segments. Resolve dispatch requirements
// depend on heap state at planning time, so every non-timestamp resolve splits conservatively.
// A mesh draw cannot run while a query with the input-assembly, vertex, geometry or tessellation counters is active
// (VUID-vkCmdDrawMeshTasksEXT-pipelineStatistics-07076), though D3D12 allows it and reads those fields as 0. A query
// that holds a mesh draw is split as well (D3D-291): a segment's first draw decides whether it runs in the full pool
// or in the mesh one (statistics_mesh), and a later draw of the other kind ends it and begins one of its own kind.
// Dispatches and segments without draws use the full pool; ExecuteIndirect draws count as vertex draws. Each draw
// has its own rendering scope, so a split before one stays outside rendering, as a helper's does.
inline void plan_statistics_segments(PreparedList& out) {
    detail::PreparedQuery* begin = nullptr;
    // A split point (a helper or a resolve), or a draw: kind 0 vertex, 1 mesh.
    struct Event { std::uint32_t* end; std::uint32_t* begin; int kind; };
    std::vector<Event> inner;
    bool splits = false, mesh = false;
    std::size_t next_query = 0;
    const auto commands = out.list->commands();
    for (std::size_t i = 0; i < out.commands.size(); ++i) {
        auto& p = out.commands[i];
        if (begin && (p.predicate.scratch || !p.predicated_copy.empty() || p.has_depth24 ||
                      p.counted_dispatch.indirect)) {
            inner.push_back({&p.statistics_end, &p.statistics_begin, -1});
            splits = true;
        }
        if (begin) {
            int kind = -1;
            if (const auto* draw = std::get_if<Draw>(&commands[i])) kind = draw->mesh ? 1 : 0;
            else if (const auto* indirect = std::get_if<ExecuteIndirect>(&commands[i]))
                kind = indirect->kind == IndirectKind::dispatch ? -1 : 0;
            if (kind >= 0) inner.push_back({&p.statistics_end, &p.statistics_begin, kind});
            mesh |= kind == 1;
        }
        if (next_query == out.queries.size() || out.queries[next_query].command != i) continue;
        auto& query = out.queries[next_query++];
        const Command& command = commands[i];
        const auto range = query_range(command);
        if (std::holds_alternative<ResolveQueries>(command)) {
            // A stream-output resolve only fills zeros (no dispatch), so it needs no split.
            if (begin && range.type != d3d12_query::timestamp && !is_so_statistics(range.type)) {
                inner.push_back({&query.statistics_end, &query.statistics_begin, -1});
                splits = true;
            }
        } else if (range.type == d3d12_query::pipeline_statistics) {
            if (std::holds_alternative<BeginQuery>(command)) {
                begin = &query;
                inner.clear();
                splits = mesh = false;
            } else if (begin) {
                if (splits || mesh) {
                    const std::uint32_t first = out.statistics_segment_count;
                    const auto open = [&] {
                        out.statistics_mesh.push_back(0);
                        return out.statistics_segment_count++;
                    };
                    std::uint32_t current = begin->statistics_begin = open();
                    int kind = -1;  // of the current segment's draws, -1 before its first
                    for (const auto& event : inner) {
                        if (event.kind < 0) {
                            *event.end = current;
                            current = *event.begin = open();
                            kind = -1;
                            continue;
                        }
                        if (kind >= 0 && event.kind != kind) {
                            *event.end = current;
                            current = *event.begin = open();
                        }
                        kind = event.kind;
                        out.statistics_mesh[current] = std::uint8_t(kind);
                    }
                    query.statistics_end = current;
                    query.statistics_first = first;
                    query.statistics_count = out.statistics_segment_count - first;
                }
                begin = nullptr;
                inner.clear();
            }
        }
    }
}

// Overlapping pipeline-statistics queries (D3D-252): the same physical-segment layout the occlusion planner
// builds, in the statistics pool. Each Begin and End of a statistics query — and every non-timestamp resolve
// while one runs, because its helper dispatch would be counted — closes the one open physical query and opens
// a new one, so each logical query keeps a contiguous slot range and its result is the sum of that range
// (statistics_sum.comp). A Begin or End of another query kind leaves the segments alone.
inline ReplayResult plan_overlapping_statistics_segments(PreparedList& out) {
    std::map<std::pair<QueryHeapId, std::uint32_t>, std::uint32_t> active;
    std::uint32_t current = detail::PreparedQuery::no_segment;
    std::size_t next_query = 0;
    // Each physical segment's draw kind (D3D-291): -1 before its first draw, 0 vertex, 1 mesh.
    int kind = -1;
    const auto open = [&] {
        out.statistics_mesh.push_back(0);
        kind = -1;
        return out.statistics_segment_count++;
    };
    const auto commands = out.list->commands();
    for (std::size_t i = 0; i < out.commands.size(); ++i) {
        auto& p = out.commands[i];
        detail::PreparedQuery* query = nullptr;
        if (next_query != out.queries.size() && out.queries[next_query].command == i)
            query = &out.queries[next_query++];
        if (!query) {
            // A helper dispatch while a query runs would be counted into it (D3D-162): close the shared physical
            // segment before it and open a new one after, the way resolves do.
            if (!active.empty() && (p.predicate.scratch || !p.predicated_copy.empty() || p.has_depth24 ||
                                    p.counted_dispatch.indirect)) {
                p.statistics_end = current;
                current = open();
                p.statistics_begin = current;
                continue;
            }
            // A draw of the other kind than the open segment's starts a segment in its own pool (D3D-291).
            int draw = -1;
            if (const auto* d = std::get_if<Draw>(&commands[i])) draw = d->mesh ? 1 : 0;
            else if (const auto* indirect = std::get_if<ExecuteIndirect>(&commands[i]))
                draw = indirect->kind == IndirectKind::dispatch ? -1 : 0;
            if (!active.empty() && draw >= 0) {
                if (kind >= 0 && draw != kind) {
                    p.statistics_end = current;
                    current = open();
                    p.statistics_begin = current;
                }
                kind = draw;
                out.statistics_mesh[current] = std::uint8_t(draw);
            }
            continue;
        }
        const Command& command = out.list->commands()[i];
        const auto range = query_range(command);
        if (!std::holds_alternative<ResolveQueries>(command)) {
            // A Begin or End of another query kind leaves the shared segment alone.
            if (range.type != d3d12_query::pipeline_statistics) continue;
            query->statistics_end = current;
            const auto key = std::pair{range.heap, range.first};
            if (std::holds_alternative<BeginQuery>(command)) {
                // A flattened bundle can reuse a slot already active in the parent list.
                if (!active.emplace(key, out.statistics_segment_count).second) return ReplayResult::invalid_query;
            } else {
                const auto start = active.find(key);
                if (start == active.end()) return ReplayResult::invalid_query;
                query->statistics_first = start->second;
                query->statistics_count = out.statistics_segment_count - start->second;
                active.erase(start);
            }
        } else {
            if (current == detail::PreparedQuery::no_segment || range.type == d3d12_query::timestamp) continue;
            query->statistics_end = current;
            current = open();
            query->statistics_begin = current;
            continue;
        }
        current = active.empty() ? detail::PreparedQuery::no_segment : open();
        query->statistics_begin = current;
    }
    return active.empty() ? ReplayResult::success : ReplayResult::invalid_query;
}

// detail::initialize zero-clears an image piece the tracker holds in UNDEFINED (D3D12 committed resources start
// zeroed) the first time a command touches it, with vkCmdClearColorImage or vkCmdClearDepthStencilImage. True when
// a command of the list would need one of those and it is unset; replay() then refuses the list as unsupported, as
// prepare() does for every other optional function, rather than emit calling a null pointer.
inline bool zero_clear_unavailable(const PreparedList& prepared, const ReplayFunctions& vk,
                                   const LayoutTracker& tracker) {
    if (vk.clear_color_image && vk.clear_depth_stencil_image) return false;
    std::vector<LayoutPiece> pieces;
    const auto missing = [&](ResourceId id, const ResourceBinding& resource, const VkImageSubresourceRange& range) {
        if (!id || !resource.image || resource.not_zeroed ||
            block_format(resource.format, VK_IMAGE_ASPECT_COLOR_BIT).block > 1)   // only moved, never cleared
            return false;
        pieces.clear();
        if (!tracker.pieces(id, range, pieces)) return false;
        for (const auto& piece : pieces)
            if (piece.layout == VK_IMAGE_LAYOUT_UNDEFINED &&
                ((piece.range.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) ? !vk.clear_color_image
                                                                      : !vk.clear_depth_stencil_image))
                return true;
        return false;
    };
    const auto commands = prepared.list->commands();
    for (std::size_t i = 0; i < commands.size(); ++i) {
        const auto& command = commands[i];
        const auto& p = prepared.commands[i];
        if (p.skip) continue;
        if (const auto [dst, src] = copy_ids(command); dst || src) {
            if (missing(dst, p.binding, p.range) || missing(src, p.source, p.source_range)) return true;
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
        if (missing(id, p.binding, p.range)) return true;
    }
    return false;
}

// Resolves and checks every command. Nothing is written to a command buffer.
// Resolve maps a ResourceId to a const ResourceBinding* (nullptr: unknown).
// statistics_helpers promises a statistics segment pool at QueryReplay::plan(). Keep the default for replay()
// and callers without a summation helper: reject before allocating any helper scratch.
template<typename Resolve>
ReplayResult prepare(const CommandList& list, Resolve&& resolve, const ReplayFunctions& vk, PreparedList& out,
                     bool statistics_helpers = false) {
    if (!list.closed()) return ReplayResult::list_open;
    if (list.queries_open()) return ReplayResult::invalid_query;  // a Vulkan query must end in its command buffer
    const auto commands = list.commands();
    out.list = &list;
    // Each entry reset in place (Prepared::reset keeps its vectors' storage): assign(n, {}) destroyed and copied them all
    while (out.commands.size() > commands.size()) {
        out.spare_commands.push_back(std::move(out.commands.back()));
        out.commands.pop_back();
    }
    if (out.commands.capacity() < commands.size()) out.commands.reserve(commands.size());
    while (out.commands.size() < commands.size() && !out.spare_commands.empty()) {
        out.commands.push_back(std::move(out.spare_commands.back()));
        out.spare_commands.pop_back();
    }
    for (auto& entry : out.commands) entry.reset();
    out.commands.resize(commands.size());
    out.draw_count = 0;
    out.queries.clear();
    out.segment_pool = VK_NULL_HANDLE;
    out.segment_base = out.segment_count = 0;
    out.precise_segments = false;
    out.statistics_pool = out.statistics_mesh_pool = VK_NULL_HANDLE;
    out.statistics_base = out.statistics_segment_count = 0;
    out.statistics_mesh.clear();
    const bool rendering = vk.begin_rendering && vk.end_rendering && vk.clear_attachments && vk.image_view;
    const bool copies = vk.copy_buffer && vk.copy_buffer_to_image && vk.copy_image_to_buffer && vk.copy_image;
    const bool conditional = vk.begin_conditional_rendering && vk.end_conditional_rendering;
    // While a predicate is set, a whole-view clear is replayed as one rectangle over the view: vkCmdClearColorImage
    // and vkCmdClearDepthStencilImage ignore conditional rendering, vkCmdClearAttachments does not.
    bool predicated = false;
    constexpr Rect whole_view{0, 0, INT32_MAX, INT32_MAX};
    const auto clear_rects = [&](std::span<const Rect> rects) {
        return predicated && rects.empty() ? std::span<const Rect>(&whole_view, 1) : rects;
    };
    out.unpredicated_copies = 0;
    const bool queries = vk.reset_query_pool && vk.begin_query && vk.end_query && vk.write_timestamp &&
                         vk.copy_query_pool_results && vk.fill_buffer && vk.query_pool;
    // Vulkan allows one active query per type. Overlapping ordinary and binary occlusion share one physical
    // segment pool, and overlapping statistics split into the statistics pool (D3D-252); a physical query of a
    // type is still open at most once at any point, because each event closes the one open slot and opens a new
    // one. The occlusion kinds share their D3D12 heap, statistics have their own, so their states are separate.
    std::size_t ordinary_active = 0, binary_active = 0, statistics_active_count = 0;
    bool overlaps = false, statistics_overlaps = false, statistics_active = false;
    out.wrote_readback = false;
    out.readback_src_stages = 0;

    tracy_cpu::Runs cpu_runs;  // Tracy: a CPU zone per run of one command type (diag/tracy.h)
    for (std::size_t i = 0; i < commands.size(); ++i) {
        const auto& command = commands[i];
        auto& p = out.commands[i];
        cpu_runs.at(command.index(), gpu_markers::kind_name(std::uint8_t(command.index())));
        replay_position() = {i, command.index()};
        const auto bind = [&](ResourceId id) {
            const ResourceBinding* binding = resolve(id);
            if (binding) p.binding = *binding;
            else unresolved_what() = "resource id " + std::to_string(id) + " in a list command";
            return binding != nullptr;
        };
        const auto rect_view = [&](std::span<const Rect> rects, const TargetView& target, VkImageAspectFlags view_aspects) {
            if (rects.empty()) return ReplayResult::success;
            if (!rendering) return BOOTYTRAP_UNSUPPORTED();
            detail::clip(rects, detail::mip_extent(p.binding, target.mip), target.layer_count, p.rects);
            if (p.rects.empty()) {
                p.skip = true;
                return ReplayResult::success;
            }
            VkImageSubresourceRange range = p.range;
            range.aspectMask = view_aspects;
            if (p.binding.volume) {
                // A 2D-array attachment view of a 3D image selects W slices here.
                range.baseArrayLayer = target.first_layer;
                range.layerCount = target.layer_count;
            }
            ResourceBinding view_binding = p.binding;
            if (p.clear_format != VK_FORMAT_UNDEFINED) view_binding.format = p.clear_format;
            p.view = vk.image_view(view_binding, range);
            return p.view ? ReplayResult::success : ReplayResult::unsupported;
        };

        // The common commands first: draws, indirect commands and dispatches are most of a list, and each one used to
        // fail every other type test below first (test104: ~20% of the submission thread)
        if (const auto* draw = std::get_if<Draw>(&command)) {
            if (out.draw_count == out.draws.size()) out.draws.emplace_back();
            auto& prepared_draw = out.draws[out.draw_count];
            prepared_draw.reset();
            p.draw = std::uint32_t(out.draw_count++);
            if (const auto r = detail::prepare_draw(*draw, resolve, vk, prepared_draw); r != ReplayResult::success)
                return r;
        } else if (const auto* ind = std::get_if<ExecuteIndirect>(&command)) {
            if (!bind(ind->argument_buffer) || !p.binding.buffer) return ReplayResult::unresolved_resource;
            const VkDeviceSize record_size = detail::indirect_record_size(ind->kind);
            if (!record_size || ind->stride < record_size || ind->stride % sizeof(std::uint32_t))
                return ReplayResult::invalid_indirect_arguments;
            const VkDeviceSize bytes = VkDeviceSize(ind->max_count - 1) * ind->stride + record_size;
            if (!detail::indirect_range(p.binding, ind->argument_offset, bytes))
                return ReplayResult::invalid_indirect_arguments;
            if (ind->count_buffer) {
                const ResourceBinding* cnt = resolve(ind->count_buffer);
                if (!cnt || !cnt->buffer) return ReplayResult::unresolved_resource;
                if (!detail::indirect_range(*cnt, ind->count_offset, sizeof(std::uint32_t)))
                    return ReplayResult::invalid_indirect_arguments;
                p.source = *cnt;
                if (ind->kind == IndirectKind::dispatch) {
                    // Vulkan lacks vkCmdDispatchIndirectCount. Copy the GPU-visible commands to private scratch
                    // and replace commands past min(count, max_count) with zero-group dispatches.
                    if (!ind->pipeline || !vk.dispatch_indirect || !vk.prepare_counted_dispatch ||
                        !vk.emit_counted_dispatch || (statistics_active && !statistics_helpers) ||
                        !vk.prepare_counted_dispatch(p.binding.buffer, p.binding.buffer_offset + ind->argument_offset,
                                                     p.source.buffer, p.source.buffer_offset + ind->count_offset,
                                                     ind->stride, ind->max_count, p.counted_dispatch))
                        return BOOTYTRAP_UNSUPPORTED();
                } else if ((ind->kind == IndirectKind::draw && !vk.draw_indirect_count) ||
                           (ind->kind == IndirectKind::draw_indexed && !vk.draw_indexed_indirect_count) ||
                           (ind->kind == IndirectKind::dispatch_mesh && !vk.draw_mesh_tasks_indirect_count)) {
                    return BOOTYTRAP_UNSUPPORTED();
                }
            } else {
                if ((ind->kind == IndirectKind::draw && !vk.draw_indirect) ||
                    (ind->kind == IndirectKind::draw_indexed && !vk.draw_indexed_indirect) ||
                    (ind->kind == IndirectKind::dispatch && !vk.dispatch_indirect) ||
                    (ind->kind == IndirectKind::dispatch_mesh && !vk.draw_mesh_tasks_indirect))
                    return BOOTYTRAP_UNSUPPORTED();
            }
            if (ind->kind == IndirectKind::dispatch && ind->pipeline) {  // the pipeline and root arguments it was recorded
                if (!vk.bind_pipeline || !vk.push_constants || !vk.compute_pipeline) return BOOTYTRAP_UNSUPPORTED();
                const ComputePipeline* pipeline = vk.compute_pipeline(ind->pipeline);
                if (!pipeline || !pipeline->pipeline) return ReplayResult::unresolved_resource;
                if (pipeline->bindless_set && !vk.bind_descriptor_sets) return BOOTYTRAP_UNSUPPORTED();
                p.pipeline = *pipeline;
            }
            if (ind->kind != IndirectKind::dispatch && ind->draw) {  // the draw state it was recorded with, as a Draw's
                if (out.draw_count == out.draws.size()) out.draws.emplace_back();
                auto& prepared_draw = out.draws[out.draw_count];
                prepared_draw.reset();
                p.draw = std::uint32_t(out.draw_count++);
                if (const auto r = detail::prepare_draw(*ind->draw, resolve, vk, prepared_draw); r != ReplayResult::success)
                    return r;
            }
        } else if (const auto* dispatch = std::get_if<Dispatch>(&command)) {
            if (!vk.bind_pipeline || !vk.push_constants || !vk.dispatch || !vk.compute_pipeline)
                return unsupported_because("dispatch: the device lacks a dispatch entry point");
            const ComputePipeline* pipeline = vk.compute_pipeline(dispatch->pipeline);
            if (!pipeline || !pipeline->pipeline) {
                unresolved_what() = pipeline ? "dispatch with a compute pipeline that was never built"
                                             : "dispatch with an unknown compute pipeline";
                return ReplayResult::unresolved_resource;
            }
            if (pipeline->bindless_set && !vk.bind_descriptor_sets)
                return unsupported_because("dispatch: a bindless pipeline without vkCmdBindDescriptorSets");
            p.pipeline = *pipeline;
        } else if (const auto* transition = std::get_if<TransitionBarrier>(&command)) {
            if (!bind(transition->resource)) return ReplayResult::unresolved_resource;
            if (p.binding.image == VK_NULL_HANDLE) {
                if (transition->subresource != 0 && transition->subresource != all_subresources)
                    return ReplayResult::invalid_subresource;
            } else if (!image_range(p.binding, transition->subresource, p.range)) {
                return ReplayResult::invalid_subresource;
            }
        } else if (std::holds_alternative<GlobalBarrier>(command) || std::holds_alternative<BufferBarrier>(command)) {
            if (!vk.pipeline_barrier2) return BOOTYTRAP_UNSUPPORTED();
            if (const auto* buffer_barrier = std::get_if<BufferBarrier>(&command))
                if (!bind(buffer_barrier->resource)) return ReplayResult::unresolved_resource;
        } else if (const auto* texture = std::get_if<TextureBarrier>(&command)) {
            if (!vk.pipeline_barrier2) return BOOTYTRAP_UNSUPPORTED();
            if (!bind(texture->resource)) return ReplayResult::unresolved_resource;
            if (!p.binding.image || !barrier_range(p.binding, texture->range, p.range))
                return ReplayResult::invalid_subresource;
        } else if (const auto* color_clear = std::get_if<ClearRenderTarget>(&command)) {
            if (!bind(color_clear->target.resource)) return ReplayResult::unresolved_resource;
            if (!p.binding.image || p.binding.aspects != VK_IMAGE_ASPECT_COLOR_BIT) return ReplayResult::invalid_clear;
            if (!detail::view_range(p.binding, color_clear->target, VK_IMAGE_ASPECT_COLOR_BIT, p.range))
                return ReplayResult::invalid_subresource;
            p.clear_format = detail::color_view_format(p.binding, color_clear->target);
            // Older ownerless replay callers omit the resource format for float-only clears. Preserve
            // that path; an explicit format or a typeless resource must still resolve a concrete RTV.
            if (p.clear_format == VK_FORMAT_UNDEFINED &&
                (p.binding.typeless || color_clear->target.format != ColorViewFormat::resource))
                return ReplayResult::invalid_clear;
            const bool partial_volume = p.binding.volume &&
                color_clear->target.layer_count != std::max(1u, p.binding.depth >> color_clear->target.mip);
            if ((p.clear_format != p.binding.format || partial_volume) && color_clear->rects.empty()) {
                // vkCmdClearColorImage can neither reinterpret the format nor select W slices of a mip.
                const auto extent = detail::mip_extent(p.binding, color_clear->target.mip);
                const Rect full{0, 0, std::int32_t(extent.width), std::int32_t(extent.height)};
                if (const auto r = rect_view(std::span<const Rect>(&full, 1), color_clear->target,
                                            VK_IMAGE_ASPECT_COLOR_BIT); r != ReplayResult::success) return r;
            } else if (const auto r = rect_view(clear_rects(color_clear->rects), color_clear->target, VK_IMAGE_ASPECT_COLOR_BIT);
                       r != ReplayResult::success) return r;
            if (!p.skip && p.rects.empty() && !vk.clear_color_image) return BOOTYTRAP_UNSUPPORTED();
        } else if (const auto* depth_clear = std::get_if<ClearDepthStencil>(&command)) {
            if (!bind(depth_clear->target.resource)) return ReplayResult::unresolved_resource;
            VkImageAspectFlags aspects = 0;
            if (depth_clear->flags & clear_depth) aspects |= VK_IMAGE_ASPECT_DEPTH_BIT;
            if (depth_clear->flags & clear_stencil) aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
            const VkImageAspectFlags available = p.binding.aspects & depth_stencil_aspects;
            if (!p.binding.image || !available || (p.binding.aspects & ~depth_stencil_aspects))
                return ReplayResult::invalid_clear;
            // A flag for a plane the view's format doesn't have is ignored, as the PC D3D12 runtime (WARP) and native
            // drivers do: STENCIL on a D32_FLOAT view clears nothing, DEPTH | STENCIL clears the depth plane. Until
            // 2026-11-23 it returned invalid_clear here and the whole list was dropped (D3D-437).
            aspects &= available;
            if (!detail::view_range(p.binding, depth_clear->target, aspects, p.range))
                return ReplayResult::invalid_subresource;
            if (!aspects) p.skip = true;
            if (const auto r = rect_view(clear_rects(depth_clear->rects), depth_clear->target, p.binding.aspects);
                r != ReplayResult::success)
                return r;
            if (!p.skip && p.rects.empty() && !vk.clear_depth_stencil_image) return BOOTYTRAP_UNSUPPORTED();
        } else if (const auto* uav = std::get_if<ClearUnorderedAccess>(&command)) {
            const UavView& view = uav->view;
            if (!bind(view.resource)) return ReplayResult::unresolved_resource;
            if (view.buffer) {
                if (!vk.fill_buffer || !vk.update_buffer || !vk.copy_buffer) return BOOTYTRAP_UNSUPPORTED();
                if (predicated) ++out.unpredicated_copies;  // fills and copies are transfer commands
                if (const auto r = detail::prepare_buffer_uav_clear(*uav, p); r != ReplayResult::success) return r;
                const bool short_fill = std::any_of(p.fills.begin(), p.fills.end(), [&](const auto& fill) {
                    return detail::buffer_fill_needs_scratch(p.element, fill[0], fill[1]);
                });
                if (short_fill && (!vk.copy_scratch ||
                    !vk.copy_scratch(8, p.fill_scratch, p.fill_scratch_offset) || !p.fill_scratch ||
                    p.fill_scratch_offset % 4 || p.fill_scratch_offset > UINT64_MAX - 8))
                    return BOOTYTRAP_UNSUPPORTED();
                if (!p.skip && !p.fills.empty() && p.binding.host_readable) {
                    out.wrote_readback = true;
                    out.readback_src_stages |= VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                }
                continue;
            }
            if (!p.binding.image || p.binding.aspects != VK_IMAGE_ASPECT_COLOR_BIT) return ReplayResult::invalid_clear;
            const TargetView target{view.resource, view.mip, view.first_layer, view.layer_count};
            if (!detail::view_range(p.binding, target, VK_IMAGE_ASPECT_COLOR_BIT, p.range))
                return ReplayResult::invalid_subresource;
            // The view's format turns the values into bytes. When the view format differs from the image's backing
            // format (a typeless or castable texture) and can be cleared as a color attachment, clear through a view of
            // view_format instead of decoding into the backing format (which turns non-float bit patterns like
            // R16G16_UNORM 1.0 = 0xffff or R32_UINT 0x7f800001 into SFLOAT NaNs that vkCmdClearColorImage quiets).
            // Emulated R9G9B9E5_SHAREDEXP images (backed by R32_UINT) lack COLOR_ATTACHMENT on E5B9G9R9 and keep the
            // bit-exact R32_UINT backing path.
            const VkFormat view_format = view.format ? VkFormat(view.format) : p.binding.format;
            if (!uav_clear::encode(view_format, uav->is_float, uav->values, p.element))
                return BOOTYTRAP_UNSUPPORTED();
            const auto* image_layout = uav_clear::layout(p.binding.format);
            if (!image_layout || image_layout->bytes != p.element.size)
                return BOOTYTRAP_UNSUPPORTED();
            const bool attachment = p.binding.color_attachment && !p.binding.volume;
            const bool view_attachable = vk.color_attachment_format
                                             ? vk.color_attachment_format(view_format)
                                             : view_format != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
            const bool reinterpret = view_format != p.binding.format && attachment && view_attachable;
            const VkFormat clear_format = reinterpret ? view_format : p.binding.format;
            if (!uav_clear::decode(clear_format, p.element, p.clear_color))
                return BOOTYTRAP_UNSUPPORTED();
            if (reinterpret) p.clear_format = view_format;
            if (!uav->rects.empty() && !attachment)
                return BOOTYTRAP_UNSUPPORTED();
            // Under a predicate a whole view is cleared as one rectangle where the image can be an attachment, as
            // render targets are; otherwise vkCmdClearColorImage runs unconditionally and is counted.
            if (predicated && uav->rects.empty() && !attachment) ++out.unpredicated_copies;
            const auto rects = (reinterpret && uav->rects.empty())
                                   ? std::span<const Rect>(&whole_view, 1)
                                   : attachment ? clear_rects(uav->rects) : std::span<const Rect>(uav->rects);
            if (const auto r = rect_view(rects, target, VK_IMAGE_ASPECT_COLOR_BIT); r != ReplayResult::success)
                return r;
            if (!p.skip && p.rects.empty() && !vk.clear_color_image) return BOOTYTRAP_UNSUPPORTED();
        } else if (std::holds_alternative<CopyBuffer>(command) || std::holds_alternative<CopyTexture>(command) ||
                   std::holds_alternative<CopyResource>(command)) {
            if (!copies) return BOOTYTRAP_UNSUPPORTED();
            if (predicated && !std::holds_alternative<CopyBuffer>(command)) ++out.unpredicated_copies;
            const auto [dst_id, src_id] = copy_ids(command);
            const ResourceBinding* source = resolve(src_id);
            if (!bind(dst_id) || !source) return ReplayResult::unresolved_resource;
            p.source = *source;
            ReplayResult result = ReplayResult::success;
            if (const auto* buffer_copy = std::get_if<CopyBuffer>(&command)) {
                const auto size = [&](const ResourceBinding& binding, ResourceId id) {
                    if (buffer_copy->tiled_resource != id) return binding.size;
                    if (!binding.sparse_buffer) return VkDeviceSize(0);
                    return (binding.size + tile_size_in_bytes - 1) / tile_size_in_bytes * tile_size_in_bytes;
                };
                if (!p.binding.buffer || !p.source.buffer ||
                    !detail::within(buffer_copy->dst_offset, buffer_copy->size, size(p.binding, dst_id)) ||
                    !detail::within(buffer_copy->src_offset, buffer_copy->size, size(p.source, src_id)))
                    return ReplayResult::invalid_copy;
                if (buffer_copy->src_offset > UINT64_MAX - p.source.buffer_offset ||
                    buffer_copy->dst_offset > UINT64_MAX - p.binding.buffer_offset) return ReplayResult::invalid_copy;
                const VkDeviceSize src = p.source.buffer_offset + buffer_copy->src_offset;
                const VkDeviceSize dst = p.binding.buffer_offset + buffer_copy->dst_offset;
                if (buffer_copy->size > UINT64_MAX - src || buffer_copy->size > UINT64_MAX - dst)
                    return ReplayResult::invalid_copy;
                if (p.source.buffer == p.binding.buffer && src < dst + buffer_copy->size && dst < src + buffer_copy->size)
                    return ReplayResult::invalid_copy;
                if (predicated) {
                    if ((statistics_active && !statistics_helpers) || !vk.prepare_predicated_copy || !vk.emit_predicated_copy ||
                        !vk.prepare_predicated_copy(p.source.buffer, p.binding.buffer, src, dst, buffer_copy->size, p.predicated_copy))
                        return BOOTYTRAP_UNSUPPORTED();
                } else p.buffer_copies.push_back({src, dst, buffer_copy->size});
            } else if (const auto* texture_copy = std::get_if<CopyTexture>(&command)) {
                result = detail::prepare_texture_copy(*texture_copy, p);
                if (result == ReplayResult::success && !p.staged_reads.empty()) {
                    // A block-compressed copy staged through transfer scratch (prepare_texture_copy): whole blocks of
                    // the read's row length and height, one region a copy.
                    const VkBufferImageCopy& read = p.staged_reads[0];
                    const BlockFormat f = block_format(p.source.format, read.imageSubresource.aspectMask);
                    const VkDeviceSize bytes = VkDeviceSize(read.bufferRowLength / f.block) *
                                               (read.bufferImageHeight / f.block) * read.imageExtent.depth * f.bytes;
                    VkDeviceSize base = 0;
                    if (!f.bytes || !vk.copy_image_to_buffer || !vk.copy_buffer_to_image || !vk.copy_scratch ||
                        !vk.copy_scratch(bytes, p.staged, base))
                        return ReplayResult::invalid_copy;  // refused as before this path existed
                    p.staged_reads[0].bufferOffset += base;
                    p.staged_writes[0].bufferOffset += base;
                }
                // A depth plane footprint of a D24 texture stored as D32: words of 24-bit UNORM, floats in the image.
                const bool upload = texture_copy->src.footprint;
                const ResourceBinding& image = upload ? p.binding : p.source;
                if (result == ReplayResult::success && texture_copy->tile_footprint && !p.buffer_image_copies.empty() &&
                    p.buffer_image_copies.front().bufferOffset % 4 && !detail::stage_unaligned_tile(vk, p, upload))
                    return BOOTYTRAP_UNSUPPORTED();
                const bool depth24_footprint = result == ReplayResult::success && image.depth24_as_float &&
                    !p.buffer_image_copies.empty() &&
                    p.buffer_image_copies[0].imageSubresource.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT;
                const bool rgb96_footprint = result == ReplayResult::success && image.rgb96 &&
                    !p.buffer_image_copies.empty();
                // Without a segment pool, refuse before allocating conversion scratch/descriptors.
                if (statistics_active && !statistics_helpers && (depth24_footprint || rgb96_footprint)) return BOOTYTRAP_UNSUPPORTED();
                if (depth24_footprint) {
                    const VkBufferImageCopy& region = p.buffer_image_copies[0];
                    const ResourceBinding& buffer = upload ? p.source : p.binding;
                    Depth24Job& job = p.depth24;
                    job.to_float = upload;
                    job.app = buffer.buffer;
                    job.app_offset = region.bufferOffset;
                    job.app_size = buffer.buffer_offset + buffer.size;
                    job.width = region.imageExtent.width;
                    job.height = region.imageExtent.height;
                    job.slices = region.imageExtent.depth;
                    job.app_row_words = region.bufferRowLength ? region.bufferRowLength : job.width;
                    job.app_slice_words = job.app_row_words * (region.bufferImageHeight ? region.bufferImageHeight : job.height);
                    if (!vk.depth24_prepare || !vk.depth24_run || !vk.depth24_prepare(job, p.depth24_parts)) return BOOTYTRAP_UNSUPPORTED();
                    p.has_depth24 = true;
                } else if (rgb96_footprint) {
                    // A footprint of a 96-bit texture: 12-byte texels, 16 in the image. The same pass and scratch.
                    const VkBufferImageCopy& region = p.buffer_image_copies[0];
                    const ResourceBinding& buffer = upload ? p.source : p.binding;
                    Depth24Job& job = p.depth24;
                    job.rgb96 = true;
                    job.to_float = upload;
                    job.app = buffer.buffer;
                    job.app_offset = region.bufferOffset;
                    job.app_size = buffer.buffer_offset + buffer.size;
                    job.width = region.imageExtent.width;
                    job.height = region.imageExtent.height;
                    job.slices = region.imageExtent.depth;
                    job.app_row_words = p.rgb96_row_words;
                    job.app_slice_words = p.rgb96_slice_words;
                    if (!vk.depth24_prepare || !vk.depth24_run || !vk.depth24_prepare(job, p.depth24_parts)) return BOOTYTRAP_UNSUPPORTED();
                    p.has_depth24 = true;
                }
            } else {
                result = detail::prepare_resource_copy(p);
            }
            if (result == ReplayResult::success && !p.image_copies.empty() &&
                p.image_copies[0].srcSubresource.aspectMask != p.image_copies[0].dstSubresource.aspectMask) {
                // Depth <-> colour: vkCmdCopyImage cannot mix aspects, so each region goes image -> scratch -> image,
                // tightly packed. Depth aspects want 4-byte buffer offsets; 16 covers every texel size here.
                const std::uint32_t texel =
                    block_format(p.source.format, p.image_copies[0].srcSubresource.aspectMask).bytes;
                VkDeviceSize total = 0;
                std::vector<VkDeviceSize> offsets;
                for (const VkImageCopy& c : p.image_copies) {
                    offsets.push_back(total);
                    total += (VkDeviceSize(c.extent.width) * c.extent.height * c.extent.depth *
                                  c.srcSubresource.layerCount * texel + 15) / 16 * 16;
                }
                VkDeviceSize base = 0;
                if (!texel || !vk.copy_scratch || !vk.copy_scratch(total, p.staged, base))
                    return BOOTYTRAP_UNSUPPORTED();
                for (std::size_t r = 0; r < p.image_copies.size(); ++r) {
                    const VkImageCopy& c = p.image_copies[r];
                    VkBufferImageCopy region{};
                    region.bufferOffset = base + offsets[r];
                    region.imageSubresource = c.srcSubresource;
                    region.imageOffset = c.srcOffset;
                    region.imageExtent = c.extent;
                    p.staged_reads.push_back(region);
                    region.imageSubresource = c.dstSubresource;
                    region.imageOffset = c.dstOffset;
                    p.staged_writes.push_back(region);
                }
                p.image_copies.clear();
            }
            if (result != ReplayResult::success) return result;
            if (p.binding.host_readable) {
                out.wrote_readback = true;
                const bool compute_write =
                    (predicated && std::holds_alternative<CopyBuffer>(command)) || (p.has_depth24 && !p.binding.image);
                out.readback_src_stages |= compute_write
                    ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_COPY_BIT;
            }
        } else if (const auto* resolve_command = std::get_if<ResolveSubresource>(&command)) {
            if (!vk.resolve_image) return BOOTYTRAP_UNSUPPORTED();
            if (predicated) ++out.unpredicated_copies;  // a transfer command, like the copies
            const ResourceBinding* source = resolve(resolve_command->src);
            if (!bind(resolve_command->dst) || !source) return ReplayResult::unresolved_resource;
            p.source = *source;
            if (const auto result = detail::prepare_resolve(*resolve_command, p); result != ReplayResult::success)
                return result;
            if (p.resolve_mode != VK_RESOLVE_MODE_NONE) {
                if (!vk.begin_rendering || !vk.end_rendering || !vk.image_view) return BOOTYTRAP_UNSUPPORTED();
                p.view = vk.image_view(p.source, p.source_range);
                p.resolve_view = vk.image_view(p.binding, p.range);
                if (!p.view || !p.resolve_view) return BOOTYTRAP_UNSUPPORTED();
                if (const auto result = detail::keep_around_resolve(vk, p); result != ReplayResult::success)
                    return result;
                // D3D-417, a driver workaround: AMD's Windows driver (32.0.21042.62, Radeon RDNA2 iGPU) resolves a
                // dynamic-rendering depth attachment from layer 0 of the image when the multisampled view starts at
                // another layer (the resolve view's first layer it honours). The same two views in a framebuffer
                // of a render pass resolve the right layer there, and on NVIDIA both ways do
                // (docs/d3d12_vulkan.md). So a depth-only source above layer 0 goes through a render pass, on
                // every GPU. A depth-stencil source does not: its planes can be in different layouts here.
                if (p.source_range.baseArrayLayer && p.source.aspects == VK_IMAGE_ASPECT_DEPTH_BIT &&
                    vk.depth_resolve_framebuffer && vk.begin_render_pass && vk.end_render_pass) {
                    const VkExtent2D from = detail::mip_extent(p.source, p.source_range.baseMipLevel);
                    const VkExtent2D to = detail::mip_extent(p.binding, p.range.baseMipLevel);
                    p.resolve_framebuffer = vk.depth_resolve_framebuffer(
                        p.source, p.view, image_layout(p.source, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                        p.binding, p.resolve_view,
                        image_layout(p.binding, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL), p.resolve_mode,
                        {std::min(from.width, to.width), std::min(from.height, to.height)}, p.resolve_pass);
                    if (!p.resolve_framebuffer) return BOOTYTRAP_UNSUPPORTED();
                }
            }
        } else if (const auto* discard = std::get_if<DiscardResource>(&command)) {
            // Buffers and partial (rectangle) discards keep their contents, which "undefined" allows.
            if (!bind(discard->resource)) return ReplayResult::unresolved_resource;
            const std::uint64_t end = std::uint64_t(discard->first_subresource) + discard->count;
            if (!p.binding.image) {
                if (!discard->whole && end > 1) return ReplayResult::invalid_subresource;
            } else if (discard->whole) {
                VkImageSubresourceRange range{};
                if (!image_range(p.binding, all_subresources, range)) return ReplayResult::invalid_subresource;
                if (!discard->partial) p.discards.push_back(range);
            } else {
                for (std::uint64_t sub = discard->first_subresource; sub < end; ++sub) {
                    const auto s = static_cast<std::uint32_t>(sub);
                    VkImageSubresourceRange range{};
                    if (!image_range(p.binding, s, range)) return ReplayResult::invalid_subresource;
                    if (!discard->partial) p.discards.push_back(range);
                }
            }
        } else if (const auto* write = std::get_if<WriteImmediate>(&command)) {
            if (!vk.update_buffer || !vk.buffer_at) return BOOTYTRAP_UNSUPPORTED();
            std::uint64_t bytes = 4;
            if (!vk.buffer_at(write->address, bytes, p.write_buffer, p.write_offset) || bytes < 4)
                return ReplayResult::unresolved_resource;
            if (p.write_offset % 4) return ReplayResult::invalid_copy;
            // WriteBufferImmediate resolves by VA and may target a readback buffer in COPY_DEST.
            out.wrote_readback = true;
            out.readback_src_stages |= VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        } else if (const auto* atomic = std::get_if<AtomicCopyBuffer>(&command)) {
            if (!vk.copy_buffer) return BOOTYTRAP_UNSUPPORTED();
            if (predicated) ++out.unpredicated_copies;  // a transfer command, like the copies
            const ResourceBinding* source = resolve(atomic->src);
            if (!bind(atomic->dst) || !source) return ReplayResult::unresolved_resource;
            p.source = *source;
            if (!p.binding.buffer || !p.source.buffer || !detail::within(atomic->dst_offset, atomic->bytes, p.binding.size) ||
                !detail::within(atomic->src_offset, atomic->bytes, p.source.size))
                return ReplayResult::invalid_copy;
            for (const auto& d : atomic->dependencies) {
                const ResourceBinding* dependent = resolve(d.resource);
                if (!dependent) return ReplayResult::unresolved_resource;
                if (!dependent->image && (d.subresource != 0 || d.begin > d.end || d.end > dependent->size))
                    return ReplayResult::invalid_copy;
            }
            p.buffer_copies.push_back({p.source.buffer_offset + atomic->src_offset,
                                       p.binding.buffer_offset + atomic->dst_offset, atomic->bytes});
            if (p.binding.host_readable) {
                out.wrote_readback = true;
                out.readback_src_stages |= VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            }
        } else if (const auto* predication = std::get_if<Predication>(&command)) {
            predicated = predication->buffer != 0;
            if (!predicated) continue;
            if (!conditional) return BOOTYTRAP_UNSUPPORTED();
            // Without physical segments the capture dispatch would pollute CSInvocations.
            if (statistics_active && !statistics_helpers) return BOOTYTRAP_UNSUPPORTED();
            if (!bind(predication->buffer)) return ReplayResult::unresolved_resource;
            if (!p.binding.buffer || !detail::within(predication->offset, 8, p.binding.size) ||
                predication->offset > UINT64_MAX - p.binding.buffer_offset)
                return ReplayResult::invalid_predication;
            if (!vk.prepare_predicate || !vk.capture_predicate ||
                !vk.prepare_predicate(p.binding.buffer, p.binding.buffer_offset + predication->offset, p.predicate))
                return BOOTYTRAP_UNSUPPORTED();
        } else if (const QueryRange range = query_range(command); range.count) {
            // BeginQuery, EndQuery and ResolveQueryData are not among D3D12's predicated calls, so a predicate does
            // not suppress them (emit_query suspends conditional rendering around ResolveQueryData).
            if (!queries) return BOOTYTRAP_UNSUPPORTED();
            QueryPool* heap = vk.query_pool(range.heap);
            if (!heap) return ReplayResult::unresolved_resource;
            if (!query_fits_heap(heap->heap_type, range.type)) return ReplayResult::invalid_query;
            if (range.first >= heap->count || range.count > heap->count - range.first)
                return ReplayResult::invalid_query;
            if (!query_result_size(range.type)) return BOOTYTRAP_UNSUPPORTED();
            if (range.type != d3d12_query::timestamp && !std::holds_alternative<ResolveQueries>(command)) {
                const bool begin = std::holds_alternative<BeginQuery>(command);
                if (range.type == d3d12_query::occlusion) {
                    overlaps |= begin && (ordinary_active || binary_active);
                    if (begin) ++ordinary_active; else --ordinary_active;
                } else if (range.type == d3d12_query::binary_occlusion) {
                    overlaps |= begin && (ordinary_active || binary_active);
                    if (begin) ++binary_active; else --binary_active;
                } else if (is_so_statistics(range.type)) {
                    // No Vulkan query runs for it (QueryPool::pool is null), so it overlaps nothing.
                } else {
                    statistics_overlaps |= begin && statistics_active_count;
                    if (begin) ++statistics_active_count; else --statistics_active_count;
                    statistics_active = statistics_active_count != 0;
                }
            }
            if (const auto* resolve_queries = std::get_if<ResolveQueries>(&command)) {
                // The destination is a buffer, as D3D12 requires, large enough for every result.
                if (!bind(resolve_queries->dst)) return ReplayResult::unresolved_resource;
                const std::uint64_t bytes = std::uint64_t(range.count) * query_result_size(range.type);
                if (!p.binding.buffer || p.binding.buffer_offset % 8 ||
                    !detail::within(resolve_queries->offset, bytes, p.binding.size) ||
                    !detail::within(p.binding.buffer_offset, resolve_queries->offset + bytes,
                                    std::numeric_limits<VkDeviceSize>::max()))
                    return ReplayResult::invalid_query;
                // Inside a pipeline-statistics query, QueryReplay::plan checks that the helper dispatch is kept out
                // of the application's counters.
                if (range.type == d3d12_query::binary_occlusion && !vk.resolve_binary_occlusion)
                    return BOOTYTRAP_UNSUPPORTED();
                if (p.binding.host_readable) {
                    out.wrote_readback = true;
                    out.readback_src_stages |= VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                }
            }
            out.queries.push_back({i, heap, statistics_active});
        } else if (const auto* build = std::get_if<BuildAccelerationStructure>(&command)) {
            p.khr_instances = 0;
            if (vk.xdxr_check) {
                if (!vk.xdxr_check(*build)) return BOOTYTRAP_UNSUPPORTED();
            } else {
                if (!vk.build_acceleration_structures || !vk.resolve_acceleration_structure)
                    return BOOTYTRAP_UNSUPPORTED();
                p.accel_dst = vk.resolve_acceleration_structure(build->dst_va);
                if (!p.accel_dst) return ReplayResult::unresolved_resource;
                if (build->update && build->src_va) {
                    p.accel_src = vk.resolve_acceleration_structure(build->src_va);
                    if (!p.accel_src) return ReplayResult::unresolved_resource;
                }
                if (build->is_tlas && build->instance_pointers && build->instance_count) {
                    if (!vk.prepare_khr_instances || !vk.host_at || !vk.buffer_at) return BOOTYTRAP_UNSUPPORTED();
                    return vk.prepare_khr_instances(*build, p.khr_instances);
                }
            }
        } else if (const auto* copy = std::get_if<CopyAccelerationStructure>(&command)) {
            // XDXR only (a KHR copy needs VkAccelerationStructureKHR handles and vkCmdCopyAccelerationStructureKHR);
            // the destination's room bounds the copy, as the size is only known to the GPU.
            if (!vk.xdxr_copy || !vk.buffer_at || copy->mode > 1) return BOOTYTRAP_UNSUPPORTED();
            std::uint64_t room = ~std::uint64_t(0);
            VkBuffer buffer = VK_NULL_HANDLE;
            VkDeviceSize offset = 0;
            if (!vk.buffer_at(copy->dst_va, room, buffer, offset)) return ReplayResult::unresolved_resource;
            std::uint64_t source = ~std::uint64_t(0);
            if (!vk.buffer_at(copy->src_va, source, buffer, offset)) return ReplayResult::unresolved_resource;
            p.xdxr_bytes = std::min(room, source);
        } else if (std::holds_alternative<LabelWait>(command) || std::holds_alternative<LabelWrite>(command)) {
            p.skip = true;  // the queue's submissions wait on and signal the label (VulkanQueue); nothing to record
        } else if (const auto* detile = std::get_if<DetileToBuffer>(&command)) {
            if (!vk.emit_detile) return unsupported_because("detile: no GPU detiler");
            if (!bind(detile->resource)) return ReplayResult::unresolved_resource;
            if (!p.binding.buffer ||
                !detail::within(detile->dst_offset, std::uint64_t(detile->row_words) * 4 * detile->height, p.binding.size))
                return ReplayResult::invalid_copy;
        } else if (const auto* memory = std::get_if<CopyMemory>(&command)) {
            if (!vk.copy_buffer || !vk.buffer_at) return BOOTYTRAP_UNSUPPORTED();
            std::uint64_t src_room = memory->size, dst_room = memory->size;
            if (!vk.buffer_at(memory->src_va, src_room, p.memory_src, p.memory_src_offset) ||
                !vk.buffer_at(memory->dst_va, dst_room, p.memory_dst, p.memory_dst_offset))
                return ReplayResult::unresolved_resource;
            if (src_room < memory->size || dst_room < memory->size) return ReplayResult::invalid_copy;
            if (p.memory_src == p.memory_dst && p.memory_src_offset < p.memory_dst_offset + memory->size &&
                p.memory_dst_offset < p.memory_src_offset + memory->size)
                return ReplayResult::invalid_copy;
        } else if (const auto* info = std::get_if<AccelerationStructurePostbuild>(&command)) {
            // The KHR path never wrote postbuild values; it keeps skipping them rather than failing the list.
            if (!vk.xdxr_postbuild) {
                p.skip = true;
            } else {
                if (!vk.buffer_at || (info->type != 0 && info->type != 3)) return BOOTYTRAP_UNSUPPORTED();
                std::uint64_t room = 8 * info->sources.size();
                VkBuffer buffer = VK_NULL_HANDLE;
                VkDeviceSize offset = 0;
                if (!vk.buffer_at(info->dest_va, room, buffer, offset)) return ReplayResult::unresolved_resource;
                if (room < 8 * info->sources.size()) return ReplayResult::invalid_copy;
            }
        }
    }
    if (ordinary_active || binary_active) return ReplayResult::invalid_query;
    out.statistics_overlaps = statistics_overlaps;
    if (statistics_overlaps) {
        const auto result = plan_overlapping_statistics_segments(out);
        if (result != ReplayResult::success) return result;
    } else {
        plan_statistics_segments(out);
    }
    if (overlaps) {
        if (!vk.sum_occlusion || out.queries.size() >= detail::PreparedQuery::no_segment)
            return BOOTYTRAP_UNSUPPORTED();
        return plan_occlusion_segments(out);
    }
    return ReplayResult::success;
}

} // namespace bootytrap
