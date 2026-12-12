// Tracy GPU zones (diag/tracy.h): a Tracy Vulkan context per VulkanQueue, made on its first recording, host-calibrated
// (hostQueryReset and calibrated timestamps: no queue work to make it), and zones per command list, per run of one
// kind of work (diag/gpu_kinds.h) and per dispatch, written by the thread recording the command buffer. Timestamps go
// in only while tracy-profiler is connected.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstring>
#include <optional>
#include <string>
#include <unordered_map>

#include "diag/tracy.h"

#if defined(TRACY_ENABLE)
#define TRACY_VK_USE_SYMBOL_TABLE
#include <tracy/TracyVulkan.hpp>
#endif

namespace bootytrap::tracy_gpu {

#if defined(TRACY_ENABLE)

struct Device {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr instance_proc = nullptr;
    PFN_vkGetDeviceProcAddr device_proc = nullptr;
    bool usable = false;
};
inline Device g;

// Tracy asks for the EXT names of the calibration functions; the device enables the KHR extension (d3d12/vk/core.cpp)
inline PFN_vkVoidFunction VKAPI_PTR instance_lookup(VkInstance instance, const char* name) {
    if (std::strcmp(name, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT") == 0)
        if (const auto f = g.instance_proc(instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR")) return f;
    return g.instance_proc(instance, name);
}
inline PFN_vkVoidFunction VKAPI_PTR device_lookup(VkDevice device, const char* name) {
    if (std::strcmp(name, "vkGetCalibratedTimestampsEXT") == 0)
        if (const auto f = g.device_proc(device, "vkGetCalibratedTimestampsKHR")) return f;
    return g.device_proc(device, name);
}

// At device creation (d3d12/vk/d3d12_vulkan_device.cpp): without both features no context is made
inline void setup(VkInstance instance, VkPhysicalDevice physical, VkDevice device, PFN_vkGetInstanceProcAddr gipa,
                  PFN_vkGetDeviceProcAddr gdpa, bool host_query_reset, bool calibrated) {
    g = {instance, physical, device, gipa, gdpa, host_query_reset && calibrated && gipa && gdpa};
}

inline tracy::VkCtx* make(const char* name) {
    if (!g.usable) return nullptr;
    tracy::VkCtx* c = tracy::CreateVkContext(g.instance, g.physical, g.device, instance_lookup, device_lookup);
    if (c && name) c->Name(name, std::uint16_t(std::strlen(name)));
    return c;
}

// The command buffer this thread records and its queue's context (VulkanQueue::record), for replay_emit.h's zones
inline thread_local tracy::VkCtx* ctx = nullptr;
inline thread_local VkCommandBuffer cmd = VK_NULL_HANDLE;
// The open zone of the current kind of work, ended where the kind changes and at the end of the command buffer
inline thread_local std::optional<tracy::VkCtxScope> kind_zone;

// The open zone of the current command; consecutive draws with one pipeline share it (merge key), so a frame's
// thousands of draws stay within the context's query ring
inline thread_local std::optional<tracy::VkCtxScope> command_zone;
inline thread_local std::uintptr_t command_key = 0;
inline void end_command() {
    command_zone.reset();
    command_key = 0;
}

// A run of one kind of work starts (gpu_kinds::Kind order: compute, ray tracing, raster, other)
inline void kind(std::uint8_t k) {
    if (!ctx) return;
    end_command();
    static constexpr const char* names[] = {"compute", "ray tracing", "raster", "other"};
    kind_zone.reset();
    if (k >= 4) return;
    const char* n = names[k];
    kind_zone.emplace(ctx, std::uint32_t(__LINE__), __FILE__, std::strlen(__FILE__), "kind", 4, n, std::strlen(n),
                      cmd, true);
}
inline void end_kinds() {
    end_command();
    kind_zone.reset();
}

// Whether zones are being sent now (a profiler is connected and this thread records for a queue with a context)
inline bool connected() { return ctx && tracy::GetProfiler().IsConnected(); }

// A command's zone name: its pipeline's shader, looked up once per pipeline, else the command's type
inline const char* name_for(std::uintptr_t pipeline, const char* type, std::string (*lookup)(std::uintptr_t)) {
    if (!pipeline) return type;
    static thread_local std::unordered_map<std::uintptr_t, std::string> names;
    auto it = names.find(pipeline);
    if (it == names.end()) {
        std::string n = lookup(pipeline);
        it = names.emplace(pipeline, n.empty() ? std::string(type) : std::move(n)).first;
    }
    return it->second.c_str();
}

// A command's zone; merge_key 0: its own, else kept open for the next command with the same key
inline void command(std::uintptr_t merge_key, const char* name) {
    if (merge_key && command_zone && merge_key == command_key) return;
    command_zone.reset();
    command_key = merge_key;
    command_zone.emplace(ctx, std::uint32_t(__LINE__), __FILE__, std::strlen(__FILE__), "command", 7, name,
                         std::strlen(name), cmd, true);
}

#define BT_TRACY_GPU_ZONE(name)                                                                                     \
    std::optional<tracy::VkCtxScope> bt_tracy_gpu_zone_;                                                            \
    if (bootytrap::tracy_gpu::ctx)                                                                                  \
        bt_tracy_gpu_zone_.emplace(bootytrap::tracy_gpu::ctx, std::uint32_t(__LINE__), __FILE__,                   \
                                   std::strlen(__FILE__), __func__, std::strlen(__func__), (name), std::strlen(name), \
                                   bootytrap::tracy_gpu::cmd, true)

#else

inline void kind(std::uint8_t) {}
inline void end_kinds() {}
inline void end_command() {}
#define BT_TRACY_GPU_ZONE(name)

#endif

}  // namespace bootytrap::tracy_gpu
