// Dear ImGui drawn into each presented swapchain image (vulkan_present.h, finish_image): the debug window (the
// layer's CPU sections, pipelines and compiles, memory; hidden at boot, F1 shows it, BOOTYTRAP_OVERLAY=0 turns it
// off) and the performance overlay (diag/perf_overlay.cpp), which share its ImGui context.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstdint>
#include <mutex>

namespace rt::os { struct MemoryUse; }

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
    // A line shown at the top centre whether or not the overlays are (a holding frame: the game waits for compiles)
    const char* banner = nullptr;
};

class DebugOverlay {
public:
    static bool enabled();
    // Shown with F1 (hidden at boot); call once a present, as it takes the key's latched presses
    static bool shown();
    // F6 pressed since the last call: a numbered mark on the Tracy timeline and in the log, at presented frame `frame`.
    // Call once a present, as shown().
    static void poll_mark(std::uint64_t frame);
    // `debug`: the debug window; `perf`: the performance overlay
    void draw(const OverlayDevice& device, VkCommandBuffer commands, const OverlayFrame& frame, bool debug, bool perf);

private:
    struct State;
    State* state_ = nullptr;
    static void draw_debug_window(const OverlayFrame& frame, std::int64_t now, const rt::os::MemoryUse& memory);
    static void record(State& s, VkCommandBuffer commands, const OverlayFrame& frame, VkImageView view);
};

}  // namespace bootytrap
