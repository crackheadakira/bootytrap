#pragma once

// The title's own settings from settings.toml's [game] table (docs/title_settings.md): every key is a member of the
// title's settings block by its dotted path without "system." (graphics.taa, video.frameRateLimit; profile.* for the
// profile part). They go into the boot's settings apply (frame_settings_mgr_apply's first call) only; afterwards the
// game owns the values, and every change it makes (settings_mgr_set) is written back into [game], so the file always
// holds the current settings. video.uiResolution is no setting: every apply sets it to video.resolutionFullscreen.
// Natively only (the hooks go through the host's verified detour).

#include <cstddef>
#include <cstdint>

namespace rt::title_settings {

// Reads [game] and hooks frame_settings_mgr_apply and (when there is a settings file location) settings_mgr_set,
// before any title code runs.
void install(std::uint8_t* base);

}  // namespace rt::title_settings
