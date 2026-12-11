// The performance overlay: frame rate, a frame-time graph, GPU and CPU load, memory and the build, in one compact
// panel drawn by the debug overlay's ImGui frame (debug_overlay.cpp) into each presented image. On by default
// (BOOTYTRAP_PERF_OVERLAY=0 turns it off), F2 hides and shows it; BOOTYTRAP_PERF_OVERLAY_POSITION / _SCALE / _OPACITY
// place it. Display only. The design: ~/Games/leonida-work/overlay-designs.html.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

struct ImFontAtlas;

namespace bootytrap {
struct OverlayFrame;

namespace perf_overlay {

bool enabled();
// Not hidden with F2; call once a present, as it takes the key's latched presses
bool shown();
// Its fonts, into the overlay's atlas before the atlas is built
void add_fonts(ImFontAtlas& atlas);
// The GPU and driver names for the footer, once
void set_device(VkInstance instance, VkPhysicalDevice physical, PFN_vkGetInstanceProcAddr get_instance_proc);
// Inside the overlay's ImGui frame, once a present
void draw(const OverlayFrame& frame);

}  // namespace perf_overlay
}  // namespace bootytrap
