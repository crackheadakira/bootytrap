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
// BOOTYTRAP_PERF_STATS (on by default): its numbers every frame and a 'perf' log line every 10 s, drawn or not
bool stats_on();
// Once a present while the numbers are collected (stats_on, or the overlay is drawn): this frame into the graph
// and the numbers, and the log line when one is due
void update();
// Inside the overlay's ImGui frame, once a present, after update
void draw(const OverlayFrame& frame);

// Its settings, as the Settings screen's Video tab shows them (core/settings_menu.cpp): mode 0 off, 1 full, 2 compact;
// position 0-8 row by row; scale and opacity in percent. Loaded from settings.toml's [overlay] table, else the
// BOOTYTRAP_PERF_OVERLAY_* switches; set_settings applies a change at once and writes [overlay].
struct Settings {
    int mode = 1, position = 2, scale = 100, opacity = 92;
};
Settings settings();
void set_settings(const Settings& s);

}  // namespace perf_overlay
}  // namespace bootytrap
