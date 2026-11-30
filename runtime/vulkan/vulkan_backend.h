#pragma once

// The execution side of the D3D12 layer, without COM: the per-device Vulkan context (resources, layout tracker,
// image views), queues that execute command lists, and timeline-semaphore fences. The COM objects in
// d3d12/com/d3d12_com.cpp are thin wrappers over these. Needs Vulkan 1.2 timeline semaphores; rectangle clears and
// enhanced barriers need the Vulkan 1.3 functions (dynamicRendering, synchronization2) to be enabled, as core
// features or through their KHR extensions on a 1.2 device (vulkan13_features.h).

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "shaders/builtin/binary_occlusion_spirv.h"
#include "memory/buffer_va_index.h"
#include "shaders/builtin/occlusion_sum_spirv.h"
#include "vulkan/queue_holds.h"
#include "core/run_report.h"
#include "vulkan/retire_tickets.h"
#include "shaders/builtin/statistics_sum_spirv.h"
#include "vulkan/vulkan13_features.h"
#include "vulkan/vulkan_depth24.h"
#include "vulkan/vulkan_indirect_dispatch_count.h"
#include "vulkan/vulkan_memory.h"
#include "vulkan/vulkan_scratch.h"
#include "vulkan/vulkan_replay.h"
#include "vulkan/queue_families.h"
#include "vulkan/resource_tiling.h"
#include "vulkan/xdxr_build.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>
#include "core/log.h"
#include "core/switches.h"

#include "vulkan/vulkan_device_functions.h"
#include "vulkan/occlusion_resolve.h"
#include "vulkan/deferred_deletion.h"
#include "vulkan/fence_wait_dispatcher.h"
#include "vulkan/sparse_tiles.h"
#include "vulkan/vulkan_context.h"
#include "vulkan/vulkan_fence.h"
#include "vulkan/vulkan_queue.h"
