#pragma once

#include "core/overlay_stats.h"
#include "vulkan/resource_tiling.h"

// Replays a closed CommandList (command_list.h) into a Vulkan command buffer.
//
// Layouts. With a LayoutTracker, every image's current Vulkan layout is known per subresource, and barriers and
// clears start from it rather than from what the application claims. That is how D3D12's implicit state promotion
// and decay are honoured: a texture in `common` sits in GENERAL, which every promotable access (shader read, copy)
// can use directly, so a later barrier whose `before` names the promoted state still starts from GENERAL; decay
// back to `common` changes no layout. Buffers have no layouts, and simultaneous-access textures stay in GENERAL
// for their whole life, so their decay is free too. Without a tracker, `before` is trusted as the D3D12 runtime
// trusts it.
//
// Depth/stencil planes. With separate_depth_stencil_layouts (Vulkan 1.2 separateDepthStencilLayouts, enabled on
// the device), each plane has its own layout, so a transition or clear of one plane leaves the other alone. Without
// it, both planes always move together.
//
// Requirements on the device and images:
// - a queue with graphics support (the stage masks use ALL_GRAPHICS);
// - images cleared without rectangles have TRANSFER_DST usage; images cleared with rectangles have attachment usage
//   and image_view must return views for them (dynamicRendering, Vulkan 1.3); reinterpreted whole-view clears
//   use the same attachment path because vkCmdClearColorImage has no view-format argument;
// - enhanced barriers need pipeline_barrier2 (synchronization2, Vulkan 1.3);
// - unordered-access clears need fill_buffer, update_buffer and copy_buffer for buffers; texture views cleared with
//   rectangles need color_attachment usage on the image (ResourceBinding::color_attachment);
// - query commands need the query functions, fill_buffer and query_pool; resolve destinations have TRANSFER_DST
//   usage and binary occlusion resolves need resolve_binary_occlusion.
// - predicated buffer copies need the byte-copy helper and buffers with STORAGE_BUFFER usage; helper descriptors
//   must remain alive through submission completion (VulkanQueue owns them).
// A list that needs a missing function fails with ReplayResult::unsupported before anything is written.

#include "vulkan/command_list.h"
#include "diag/gpu_markers.h"
#include "vulkan/depth24.h"
#include "vulkan/uav_clear.h"

#include <vulkan/vulkan.h>
#include "vulkan/vulkan_predicate.h"
#include "vulkan/vulkan_predicated_copy.h"
#include "vulkan/vulkan_indirect_dispatch_count.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <cstdio>
#include <chrono>
#include <atomic>
#include <string>
#include <condition_variable>
#include <limits>
#include <map>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include "core/log.h"
#include "core/switches.h"

#include "vulkan/replay_barriers.h"
#include "vulkan/replay_pipelines.h"
#include "vulkan/replay_functions.h"
#include "vulkan/replay_detail.h"
#include "vulkan/replay_draws.h"
#include "vulkan/replay_prepare.h"
#include "vulkan/replay_queries.h"
#include "vulkan/replay_emit.h"
