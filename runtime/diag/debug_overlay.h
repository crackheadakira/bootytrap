// A Dear ImGui window drawn into each presented swapchain image (vulkan_present.h, finish_image): frame timing, GPU
// work, D3D12 calls by method and the most recent ones, from overlay_stats.h. Display only, no input.
// BOOTYTRAP_OVERLAY=0 turns it off; F1 (platform/keys.h) hides it and shows it again.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>

namespace bootytrap {

struct OverlayDevice {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::uint32_t queue_family = 0;
    VkQueue queue = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr get_instance_proc = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc = nullptr;
    std::mutex* submit_mutex = nullptr;  // held for the one-time font upload, which submits on `queue`
};

struct OverlayFrame {
    VkImage image = VK_NULL_HANDLE;  // in TRANSFER_DST_OPTIMAL before and after draw()
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    std::uint32_t image_count = 0;
    std::uint64_t presented = 0;
    bool hdr = false;
    std::uint64_t swapchain = 0;  // which swapchain `image` belongs to; changes when the presenter replaces it
};

class DebugOverlay {
public:
    static bool enabled();
    // Not hidden with F1; call once a present, as it takes the key's latched presses
    static bool shown();
    void draw(const OverlayDevice& device, VkCommandBuffer commands, const OverlayFrame& frame);

private:
    struct State;
    State* state_ = nullptr;
};

}  // namespace bootytrap
