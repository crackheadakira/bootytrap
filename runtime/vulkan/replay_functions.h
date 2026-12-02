// ReplayResult and the functions and callbacks replay needs from the device (ReplayFunctions).
#pragma once

#include "vulkan/replay_barriers.h"
#include "vulkan/replay_pipelines.h"
#include "vulkan/command_list.h"
#include "vulkan/depth24.h"
#include "vulkan/vulkan_predicate.h"
#include "vulkan/vulkan_predicated_copy.h"
#include "vulkan/vulkan_indirect_dispatch_count.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace bootytrap {

// A host read of a small CPU-written input either succeeds, names no VA, or names GPU-written memory. The last is a
// capability limit, not bad contents: DEFAULT and READBACK bytes may still be stale while replay prepares a command.
enum class HostReadStatus { ok, absent, not_cpu_written };

// What the last ReplayResult::unresolved_resource on this thread was about, for the error message.
inline std::string& unresolved_what() {
    thread_local std::string what;
    return what;
}

// The command a list's preparation was at on this thread (index in the list, Command variant index), for the error
// message of any failure: an unsupported command does not say which it was otherwise.
struct ReplayPosition {
    std::size_t command = 0;
    std::size_t kind = 0;
};
inline ReplayPosition& replay_position() {
    thread_local ReplayPosition position;
    return position;
}

enum class ReplayResult {
    success,
    list_open,
    unresolved_resource,  // unresolved_what() names it
    invalid_subresource,
    invalid_clear,
    invalid_copy,
    invalid_predication,
    invalid_query,
    invalid_indirect_arguments,
    invalid_draw,  // DispatchMesh with a pipeline that has no mesh shader, or a vertex draw with one that has
    unsupported
};

// An unsupported result with the reason the failure log prints (unresolved_what).
inline ReplayResult unsupported_because(const char* why) {
    unresolved_what() = why;
    return ReplayResult::unsupported;
}

// An unsupported exit not named yet: its source line (sp54: a dispatch submission refused with no reason).
#define BOOTYTRAP_STR2(x) #x
#define BOOTYTRAP_STR(x) BOOTYTRAP_STR2(x)
#define BOOTYTRAP_UNSUPPORTED() ::bootytrap::unsupported_because(__FILE__ ":" BOOTYTRAP_STR(__LINE__))

struct ReplayFunctions {
    // Set 0 for the pipelines that declare one (their own `bindless_set` is only the marker): the device's current
    // generation of it, which a flush may have replaced since the pipeline was made. Null: the pipeline's.
    VkDescriptorSet bindless_set = VK_NULL_HANDLE;
    PFN_vkCmdPipelineBarrier pipeline_barrier = nullptr;
    PFN_vkCmdClearColorImage clear_color_image = nullptr;
    PFN_vkCmdClearDepthStencilImage clear_depth_stencil_image = nullptr;
    // Optional; a list that needs a missing one is rejected with ReplayResult::unsupported.
    PFN_vkCmdPipelineBarrier2 pipeline_barrier2 = nullptr;  // enhanced barriers
    VkPipelineStageFlags2 queue_stages = 0;
    PFN_vkCmdBeginRendering begin_rendering = nullptr;      // rectangle clears
    PFN_vkCmdEndRendering end_rendering = nullptr;
    PFN_vkCmdClearAttachments clear_attachments = nullptr;
    PFN_vkCmdCopyBuffer copy_buffer = nullptr;                  // copies
    PFN_vkCmdCopyBufferToImage copy_buffer_to_image = nullptr;
    PFN_vkCmdCopyImageToBuffer copy_image_to_buffer = nullptr;
    PFN_vkCmdCopyImage copy_image = nullptr;
    PFN_vkCmdResolveImage resolve_image = nullptr;              // resolves
    PFN_vkCmdFillBuffer fill_buffer = nullptr;                  // unordered-access buffer clears, with copy_buffer
    PFN_vkCmdUpdateBuffer update_buffer = nullptr;              // WriteBufferImmediate, unordered-access clears
    // VK_EXT_conditional_rendering: SetPredication. The predicate buffer must have been created with
    // VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT.
    PFN_vkCmdBeginConditionalRenderingEXT begin_conditional_rendering = nullptr;
    PFN_vkCmdEndConditionalRenderingEXT end_conditional_rendering = nullptr;
    PFN_vkCmdResetQueryPool reset_query_pool = nullptr;  // queries, with fill_buffer for unavailable results
    PFN_vkCmdBeginQuery begin_query = nullptr;
    PFN_vkCmdEndQuery end_query = nullptr;
    PFN_vkCmdWriteTimestamp write_timestamp = nullptr;
    PFN_vkCmdCopyQueryPoolResults copy_query_pool_results = nullptr;
    // Set only where a copy of timestamp results is not ordered after the timestamps written before it (MoltenVK on
    // Apple GPUs, docs/d3d12_vulkan.md section 4.6): records what orders them, before each timestamp resolve.
    std::function<void(VkCommandBuffer)> order_timestamp_copy;
    std::function<void(VkCommandBuffer, VkQueryPool, std::uint32_t, std::uint32_t, VkBuffer, VkDeviceSize)>
        sum_occlusion;
    // Creates a query pool of `count` queries of that type for the single-list replay()'s occlusion and
    // pipeline-statistics segments (D3D-399); the batched path creates its own. Unset, or with any sum helper unset,
    // replay() refuses a list whose queries overlap, as before.
    std::function<std::shared_ptr<const OcclusionSegmentPool>(VkQueryType, std::uint32_t count)> create_segment_pool;
    PFN_vkCmdBindPipeline bind_pipeline = nullptr;              // dispatches
    PFN_vkCmdPushConstants push_constants = nullptr;
    PFN_vkCmdBindDescriptorSets bind_descriptor_sets = nullptr;  // set 0 of pipelines that declare bindings
    PFN_vkCmdDispatch dispatch = nullptr;
    std::function<const ComputePipeline*(std::uintptr_t)> compute_pipeline;
    PFN_vkCmdBindVertexBuffers2 bind_vertex_buffers2 = nullptr;  // draws
    PFN_vkCmdBindIndexBuffer bind_index_buffer = nullptr;
    PFN_vkCmdSetViewport set_viewport = nullptr;
    PFN_vkCmdSetScissor set_scissor = nullptr;
    PFN_vkCmdSetPrimitiveTopology set_primitive_topology = nullptr;
    PFN_vkCmdSetPrimitiveRestartEnable set_primitive_restart_enable = nullptr;
    PFN_vkCmdSetStencilReference set_stencil_reference = nullptr;
    PFN_vkCmdSetDepthBounds set_depth_bounds = nullptr;
    PFN_vkCmdSetBlendConstants set_blend_constants = nullptr;
    PFN_vkCmdDraw draw = nullptr;
    PFN_vkCmdDrawMeshTasksEXT draw_mesh_tasks = nullptr;  // VK_EXT_mesh_shader; null: mesh draws are unsupported
    PFN_vkCmdDrawMeshTasksIndirectEXT draw_mesh_tasks_indirect = nullptr;  // null: indirect mesh draws unsupported
    PFN_vkCmdDrawMeshTasksIndirectCountEXT draw_mesh_tasks_indirect_count = nullptr;
    PFN_vkCmdDrawIndexed draw_indexed = nullptr;
    std::function<const GraphicsPipeline*(std::uintptr_t)> graphics_pipeline;
    // The buffer and offset a console VA range starts in (from ResourceBinding::va), false when none does. `size` is
    // cut to what the buffer holds from there: vertex and index views use what fits, WriteBufferImmediate needs all
    // of it.
    std::function<bool(std::uint64_t va, std::uint64_t& size, VkBuffer&, VkDeviceSize&)> buffer_at;
    // The GPU address arena (set_arena): what buffer_at answers for a console VA no buffer holds, as shaders read
    // every VA there (heap_base + VA) and title memory the GPU reads is mirrored into it at its own VA.
    VkBuffer arena_buffer = VK_NULL_HANDLE;
    VkDeviceSize arena_size = 0;
    // The GPU window's buffers past the arena (set_window_buffers): a VA above the arena that no buffer holds is
    // answered from the window buffer holding it, where the title's pages are bound as submissions reference them
    // (sp70: vertex and index data in title CPU memory dropped whole submissions as "in no buffer").
    std::vector<VkBuffer> window_buffers;
    VkDeviceSize window_buffer_bytes = 0;
    // Host bytes for a whole console VA range; `not_cpu_written` when it names GPU-writable memory. For small
    // CPU-written inputs, such as the pointer list of an ARRAY_OF_POINTERS TLAS build.
    std::function<HostReadStatus(std::uint64_t va, std::uint64_t bytes, const std::uint8_t*&)> host_at;
    // Zeroed memory that unbound vertex-buffer slots and an unbound index buffer read (D3D12 reads zeros there).
    VkBuffer zero_buffer = VK_NULL_HANDLE;
    VkDeviceSize zero_offset = 0;
    VkDeviceSize zero_size = 0;
    std::uint64_t heap_base = 0;  // device address of the GPU address arena (push-constant dwords 32-33)
    // Resolves available binary-occlusion queries to 64-bit 0/1 values, outside conditional rendering.
    std::function<void(VkCommandBuffer, VkQueryPool, std::uint32_t first, std::uint32_t count,
                       VkBuffer dst, VkDeviceSize offset)> resolve_binary_occlusion;
    // Adds `count` pipeline-statistics results into one D3D12_QUERY_DATA_PIPELINE_STATISTICS, outside conditional
    // rendering: the segments of a statistics query split around resolves (D3D-162) and mesh draws (D3D-291).
    // Segment i is in the second pool when mesh[i] is set (mesh may be null: none is).
    std::function<void(VkCommandBuffer, VkQueryPool, VkQueryPool mesh_pool, const std::uint8_t* mesh,
                       std::uint32_t first, std::uint32_t count, VkBuffer dst, VkDeviceSize offset)>
        sum_statistics;
    // Sums `count` binary-occlusion segments and normalizes the total to a 64-bit 0 or 1, outside conditional
    // rendering: a binary query split over physical segments because it overlaps other occlusion queries (D3D-252).
    std::function<void(VkCommandBuffer, VkQueryPool, std::uint32_t first, std::uint32_t count,
                       VkBuffer dst, VkDeviceSize offset)> sum_binary_occlusion;
    // VK_EXT_debug_utils, set only when the instance enabled it; debug markers are skipped without them.
    PFN_vkCmdInsertDebugUtilsLabelEXT insert_label = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT begin_label = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT end_label = nullptr;
    // ExecuteIndirect (Vulkan 1.0/1.2 core).
    PFN_vkCmdDrawIndirect draw_indirect = nullptr;
    PFN_vkCmdDrawIndexedIndirect draw_indexed_indirect = nullptr;
    PFN_vkCmdDrawIndirectCount draw_indirect_count = nullptr;
    PFN_vkCmdDrawIndexedIndirectCount draw_indexed_indirect_count = nullptr;
    PFN_vkCmdDispatchIndirect dispatch_indirect = nullptr;
    // A DISPATCH-only ExecuteIndirect signature with a GPU count buffer needs a compute prepass to clamp
    // the number of commands. The resulting scratch buffer is owned by the queue's timeline-retained batch.
    std::function<bool(VkBuffer, VkDeviceSize, VkBuffer, VkDeviceSize, std::uint32_t, std::uint32_t,
                       CountedDispatch&)> prepare_counted_dispatch;
    std::function<void(VkCommandBuffer, const CountedDispatch&)> emit_counted_dispatch;
    // DetileToBuffer: the console-tiled mip at device address heap_base + src_va into linear rows of `buffer`
    std::function<void(VkCommandBuffer, VkBuffer, VkDeviceSize, const DetileToBuffer&)> emit_detile;
    // Optional VK_KHR_acceleration_structure: BuildRaytracingAccelerationStructure.
    PFN_vkCmdBuildAccelerationStructuresKHR build_acceleration_structures = nullptr;
    // A KHR TLAS built from D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS needs a pointer array whose entries are Vulkan
    // device addresses, not console VAs. This stages one that stays alive until the submission completes and returns
    // its device address. A GPU-written list is refused as unsupported; a bad entry is invalid_copy.
    std::function<ReplayResult(const BuildAccelerationStructure&, VkDeviceAddress&)> prepare_khr_instances;
    // XDXR BVH4 builds (xdxr_build.h), used instead of the KHR ones when set: `xdxr_check` refuses inputs the builder
    // cannot read while the list is prepared, `xdxr_record` records the build.
    std::function<bool(const BuildAccelerationStructure&)> xdxr_check;
    std::function<void(VkCommandBuffer, const BuildAccelerationStructure&)> xdxr_record;
    // CopyRaytracingAccelerationStructure (CLONE, COMPACT) of XDXR structures: `bytes` is the room the destination
    // resource has; and one postbuild value (COMPACTED_SIZE, CURRENT_SIZE) of the structure at `src` to `dest`.
    std::function<void(VkCommandBuffer, std::uint64_t src_va, std::uint64_t dst_va, std::uint64_t bytes)> xdxr_copy;
    std::function<void(VkCommandBuffer, std::uint64_t src_va, std::uint64_t dest_va)> xdxr_postbuild;
    std::function<VkAccelerationStructureKHR(std::uint64_t)> resolve_acceleration_structure;
    // Preparation only allocates a slot; capture records the GPU snapshot at the SetPredication command.
    std::function<bool(VkBuffer, VkDeviceSize, PredicateCapture&)> prepare_predicate;
    std::function<void(VkCommandBuffer, const PredicateCapture&)> capture_predicate;
    std::function<bool(VkBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, VkDeviceSize,
                       std::vector<PredicatedCopyDispatch>&)> prepare_predicated_copy;
    std::function<void(VkCommandBuffer, const std::vector<PredicatedCopyDispatch>&)> emit_predicated_copy;
    // Returns a 2D-array view of the range (caller-owned, alive until execution completes); rectangle clears.
    std::function<VkImageView(const ResourceBinding&, const VkImageSubresourceRange&)> image_view;
    // Optional. The framebuffer, and through the last argument the render pass, that resolve the depth of the
    // source's one-layer view into the destination's (both from image_view, each image in the layout after its
    // view); alive until execution completes. Null: not available. For the resolves prepare names (D3D-417).
    std::function<VkFramebuffer(const ResourceBinding&, VkImageView, VkImageLayout, const ResourceBinding&, VkImageView,
                                VkImageLayout, VkResolveModeFlagBits, VkExtent2D, VkRenderPass&)>
        depth_resolve_framebuffer;
    PFN_vkCmdBeginRenderPass begin_render_pass = nullptr;
    PFN_vkCmdEndRenderPass end_render_pass = nullptr;
    // Optional format check for color-attachment reinterpretation on mutable UAV clears; unset assumes every format
    // except E5B9G9R9_UFLOAT_PACK32 supports COLOR_ATTACHMENT.
    std::function<bool(VkFormat)> color_attachment_format;
    // Footprint copies of a depth24_as_float texture (depth24.h): `depth24_prepare` makes the scratch and descriptors
    // for a job while the list is checked, `depth24_run` records its dispatch. Without them such a copy is unsupported.
    std::function<bool(Depth24Job&, std::vector<Depth24Job>&)> depth24_prepare;  // whole copy in, dispatches out
    std::function<void(VkCommandBuffer, const Depth24Job&)> depth24_run;
    // `bytes` of transfer scratch that stays alive until the submission completes (vulkan_scratch.h): depth <-> colour
    // copies go through it, image to buffer to image. Without it such a copy is unsupported.
    std::function<bool(VkDeviceSize bytes, VkBuffer&, VkDeviceSize&)> copy_scratch;
    // Returns the query heap with that ID, or nullptr; it stays valid while the lists that use it run.
    std::function<QueryPool*(QueryHeapId)> query_pool;
    bool separate_depth_stencil_layouts = false;  // must match the LayoutTracker, if one is used
};

} // namespace bootytrap
