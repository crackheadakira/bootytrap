// QueryReplay, query planning across a submission, and the emission of query commands.
#pragma once

#include "vulkan/replay_pipelines.h"
#include "vulkan/replay_functions.h"
#include "vulkan/replay_detail.h"
#include "vulkan/replay_prepare.h"
#include "vulkan/command_list.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace bootytrap {

// A submission is planned against the currently published query state plus its own earlier lists.
// Keep every physical pool referenced by the recorded batch alive until that batch completes.
class QueryReplay {
public:
    // `statistics_pool` holds the list's pipeline-statistics segments (plan_statistics_segments). Without one, the
    // list's statistics queries are not split: ordinary helper commands are refused, as are resolves that dispatch.
    ReplayResult plan(PreparedList& list, const std::shared_ptr<const OcclusionSegmentPool>& pool = {},
                      std::uint32_t base = 0, bool can_sum = false,
                      const std::shared_ptr<const OcclusionSegmentPool>& statistics_pool = {},
                      std::uint32_t statistics_base = 0) {
        if (list.segment_count) {
            if (!pool) return BOOTYTRAP_UNSUPPORTED();
            retain(pool);
            list.segment_pool = pool->pool;
            list.segment_base = base;
        }
        if (list.statistics_segment_count) {
            const bool mesh = std::find(list.statistics_mesh.begin(), list.statistics_mesh.end(), 1) !=
                              list.statistics_mesh.end();
            if (statistics_pool && (!mesh || statistics_pool->mesh_pool)) {
                retain(statistics_pool);
                list.statistics_pool = statistics_pool->pool;
                list.statistics_mesh_pool = statistics_pool->mesh_pool;
                list.statistics_base = statistics_base;
            } else if (mesh) {
                // Unsplit, the query would be active around a mesh draw with counters Vulkan forbids there.
                return BOOTYTRAP_UNSUPPORTED();
            } else if (list.statistics_overlaps) {
                // Whole queries on the heap pool would keep two pipeline-statistics queries active at once.
                return BOOTYTRAP_UNSUPPORTED();
            } else {
                for (const auto& command : list.commands)
                    if (command.statistics_end != detail::PreparedQuery::no_segment)
                        return BOOTYTRAP_UNSUPPORTED();
                for (auto& query : list.queries) {
                    query.statistics_end = query.statistics_begin = detail::PreparedQuery::no_segment;
                    query.statistics_count = 0;
                }
                list.statistics_segment_count = 0;
            }
        }
        for (auto& query : list.queries) {
            const Command& command = list.list->commands()[query.command];
            if (const auto* begin = std::get_if<BeginQuery>(&command)) {
                pending_[{query.heap, begin->index}] = {};
            } else if (const auto* end = std::get_if<EndQuery>(&command)) {
                Value result{true, {}};
                if (query.result_count) result.occlusion = {pool, base + query.first_result, query.result_count};
                if (query.statistics_count)
                    result.occlusion = {statistics_pool, statistics_base + query.statistics_first,
                                        query.statistics_count};
                pending_[{query.heap, end->index}] = std::move(result);
            } else {
                const auto& resolve = std::get<ResolveQueries>(command);
                const bool binary = resolve.type == d3d12_query::binary_occlusion;
                const bool statistics = resolve.type == d3d12_query::pipeline_statistics;
                // A helper dispatch inside an unsplit statistics query would count in the application's
                // CSInvocations.
                const bool uncounted = !query.statistics_active ||
                                       query.statistics_end != detail::PreparedQuery::no_segment;
                const std::uint32_t size = query_result_size(resolve.type);
                const auto offset = list.commands[query.command].binding.buffer_offset + resolve.offset;
                for (std::uint32_t i = 0; i < resolve.count; ++i) {
                    const auto index = resolve.first + i;
                    const auto value = lookup(*query.heap, index);
                    if (binary && value.ended && !uncounted) return BOOTYTRAP_UNSUPPORTED();
                    needs_binary |= binary && value.ended;
                    detail::QueryResolveRun run{value.ended ? query.heap->pool : VK_NULL_HANDLE,
                                                index, 1, offset + VkDeviceSize(i) * size};
                    if (value.occlusion.segments) {
                        if (resolve.type != d3d12_query::occlusion && !binary && !statistics)
                            return ReplayResult::invalid_query;
                        const auto& saved = value.occlusion;
                        const std::uint8_t* kinds = saved.segments->mesh.empty() ? nullptr
                                                                                 : saved.segments->mesh.data();
                        // A mesh segment's four counters go through the sum to land in their D3D12 fields.
                        const bool any_mesh = kinds && std::find(kinds + saved.first, kinds + saved.first + saved.count,
                                                                 std::uint8_t(1)) != kinds + saved.first + saved.count;
                        run = {saved.segments->pool, saved.first, saved.count, run.offset,
                               saved.count > 1 || any_mesh, saved.segments->mesh_pool, kinds};
                        if (any_mesh && !statistics) return ReplayResult::invalid_query;
                        if (!can_sum || (run.sum && !uncounted)) return BOOTYTRAP_UNSUPPORTED();
                        if (statistics) needs_statistics_sum |= run.sum;
                        else if (binary) (run.sum ? needs_sum_binary : needs_binary) = true;
                        else needs_sum |= run.sum;
                        retain(saved.segments);
                    }
                    if (!query.resolves.empty() && !run.sum && run.count == 1) {
                        auto& last = query.resolves.back();
                        if (!last.sum && last.pool == run.pool && last.first + last.count == run.first) {
                            ++last.count;
                            continue;
                        }
                    }
                    query.resolves.push_back(run);
                }
            }
        }
        return ReplayResult::success;
    }

    void commit() {
        for (auto& [key, result] : pending_) {
            const auto [heap, index] = key;
            heap->ended[index] = result.ended;
            if (result.occlusion.segments) heap->occlusion[index] = std::move(result.occlusion);
            else heap->occlusion.erase(index);
        }
    }

    bool needs_sum = false;
    bool needs_binary = false;
    bool needs_statistics_sum = false;
    bool needs_sum_binary = false;  // a binary query whose segments must be summed before the 0/1 normalize
    std::vector<std::shared_ptr<const OcclusionSegmentPool>> retained;

private:
    struct Value {
        bool ended = false;
        OcclusionResult occlusion;
    };

    Value lookup(QueryPool& heap, std::uint32_t index) const {
        if (const auto it = pending_.find({&heap, index}); it != pending_.end()) return it->second;
        if (const auto it = heap.occlusion.find(index); it != heap.occlusion.end()) return {true, it->second};
        return {heap.ended[index], {}};
    }

    void retain(const std::shared_ptr<const OcclusionSegmentPool>& pool) {
        if (std::find(retained.begin(), retained.end(), pool) == retained.end()) retained.push_back(pool);
    }

    std::map<std::pair<QueryPool*, std::uint32_t>, Value> pending_;
};

namespace detail {

// A physical pipeline-statistics segment (plan_statistics_segments), in the pool its kind needs.
inline VkQueryPool statistics_segment_pool(const PreparedList& list, std::uint32_t segment) {
    return list.statistics_mesh[segment] ? list.statistics_mesh_pool : list.statistics_pool;
}

inline void end_statistics_segment(const PreparedList& list, std::uint32_t segment, VkCommandBuffer cb,
                                   const ReplayFunctions& vk) {
    if (segment == PreparedQuery::no_segment) return;
    vk.end_query(cb, statistics_segment_pool(list, segment), list.statistics_base + segment);
}

inline void begin_statistics_segment(const PreparedList& list, std::uint32_t segment, VkCommandBuffer cb,
                                     const ReplayFunctions& vk) {
    if (segment == PreparedQuery::no_segment) return;
    const auto pool = statistics_segment_pool(list, segment);
    vk.reset_query_pool(cb, pool, list.statistics_base + segment, 1);
    vk.begin_query(cb, pool, list.statistics_base + segment, 0);
}

}  // namespace detail

inline void emit_query(const PreparedList& list, const detail::PreparedQuery& query, VkCommandBuffer cb,
                       const ReplayFunctions& vk, const VkConditionalRenderingBeginInfoEXT& predicate) {
    constexpr auto none = detail::PreparedQuery::no_segment;
    if (query.end_segment != none || query.begin_segment != none) {
        if (query.end_segment != none) vk.end_query(cb, list.segment_pool, list.segment_base + query.end_segment);
        if (query.begin_segment != none) {
            const auto index = list.segment_base + query.begin_segment;
            vk.reset_query_pool(cb, list.segment_pool, index, 1);
            vk.begin_query(cb, list.segment_pool, index, list.precise_segments ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
        }
        return;
    }
    // A split pipeline-statistics query (plan_statistics_segments): its counters run in the physical segments.
    const auto end_statistics = [&] { detail::end_statistics_segment(list, query.statistics_end, cb, vk); };
    const auto begin_statistics = [&] { detail::begin_statistics_segment(list, query.statistics_begin, cb, vk); };
    const auto& command = list.list->commands()[query.command];
    const QueryPool& heap = *query.heap;
    if (!std::holds_alternative<ResolveQueries>(command) &&
        (query.statistics_begin != none || query.statistics_end != none)) {
        end_statistics();
        begin_statistics();
        return;
    }
    // A heap without a Vulkan pool (stream-output statistics: the layer has no stream output) runs nothing for
    // BeginQuery and EndQuery; its resolves were planned as zero fills.
    if (!heap.pool && !std::holds_alternative<ResolveQueries>(command)) return;
    if (const auto* begin = std::get_if<BeginQuery>(&command)) {
        vk.reset_query_pool(cb, heap.pool, begin->index, 1);
        const bool precise = begin->type == d3d12_query::occlusion && heap.precise;
        vk.begin_query(cb, heap.pool, begin->index, precise ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
    } else if (const auto* end = std::get_if<EndQuery>(&command)) {
        if (end->type == d3d12_query::timestamp) {
            vk.reset_query_pool(cb, heap.pool, end->index, 1);
            vk.write_timestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, heap.pool, end->index);
        } else {
            vk.end_query(cb, heap.pool, end->index);
        }
    } else {
        const auto& resolve = std::get<ResolveQueries>(command);
        const bool binary = resolve.type == d3d12_query::binary_occlusion;
        const auto size = query_result_size(resolve.type);
        const auto dst = list.commands[query.command].binding.buffer;
        // ResolveQueryData is unconditional in D3D12. Suspend conditional rendering for the whole resolve rather
        // than only before helper dispatches: on Intel's Windows Vulkan driver, vkCmdFillBuffer (used for un-ended
        // queries) is suppressed inside an active conditional rendering scope after PredicateReducer::capture's
        // compute dispatch (D3D-148).
        const bool suspend = predicate.buffer && !query.resolves.empty();
        end_statistics();
        if (suspend) vk.end_conditional_rendering(cb);
        if (resolve.type == d3d12_query::timestamp && vk.order_timestamp_copy &&
            std::any_of(query.resolves.begin(), query.resolves.end(), [](const auto& run) { return run.pool; }))
            vk.order_timestamp_copy(cb);
        for (const auto& run : query.resolves) {
            if (!run.pool) {
                vk.fill_buffer(cb, dst, run.offset, VkDeviceSize(run.count) * size, 0);
            } else if (run.sum && resolve.type == d3d12_query::pipeline_statistics) {
                vk.sum_statistics(cb, run.pool, run.mesh_pool, run.mesh, run.first, run.count, dst, run.offset);
            } else if (run.sum && binary) {
                vk.sum_binary_occlusion(cb, run.pool, run.first, run.count, dst, run.offset);
            } else if (run.sum || binary) {
                const auto& resolve_occlusion = run.sum ? vk.sum_occlusion : vk.resolve_binary_occlusion;
                resolve_occlusion(cb, run.pool, run.first, run.count, dst, run.offset);
            } else {
                vk.copy_query_pool_results(cb, run.pool, run.first, run.count, dst, run.offset, size,
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            }
        }
        if (suspend) vk.begin_conditional_rendering(cb, &predicate);
        begin_statistics();
    }
}

} // namespace bootytrap
