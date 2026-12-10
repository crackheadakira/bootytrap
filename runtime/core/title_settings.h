#pragma once

// The title's own settings from settings.toml's [game] table (docs/title_settings.md): every key is a member of the
// title's settings block by its dotted path without "system." (graphics.taa, video.frameRateLimit; profile.* for the
// profile part), and frame_settings_mgr_apply writes them into every block it makes current. Natively only (the hook
// goes through the host's verified detour).

#include <cstddef>
#include <cstdint>

namespace rt::title_settings {

// Reads [game] and hooks frame_settings_mgr_apply, before any title code runs. Nothing when [game] sets nothing.
void install(std::uint8_t* base);

}  // namespace rt::title_settings
