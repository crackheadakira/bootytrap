#pragma once

// The title's own settings from settings.toml's [game] table (docs/title_settings.md): every key is a member of the
// title's settings block by its dotted path without "system." (graphics.taa, video.frameRateLimit; profile.* for the
// profile part). They go into the boot's settings apply (frame_settings_mgr_apply's first call) only; afterwards the
// game owns the values, and every change it makes (settings_mgr_set) is written back into [game], so the file always
// holds the current settings. video.uiOverlay and video.uiResolution are no settings: every apply sets the
// title's UI plane (ui_plane()). Natively only (the hooks go through the host's verified detour).

#include <cstddef>
#include <cstdint>

namespace rt::title_settings {

// Reads [game] and hooks frame_settings_mgr_apply and (when there is a settings file location) settings_mgr_set,
// before any title code runs.
void install(std::uint8_t* base);

// Whether the title draws its interface into a plane of its own (video.uiOverlay, which the runtime sets): the presenter
// then stretches the present's second plane over the picture
bool ui_plane();

// The game's frame pacing settings as it holds them now: video.frameRateLimit (frames per second, 0 Auto) and
// video.vSync (0 off, 1 on, 2 half refresh rate); 0 before the first settings apply
std::uint32_t frame_rate_limit();
std::uint32_t vsync();

}  // namespace rt::title_settings
