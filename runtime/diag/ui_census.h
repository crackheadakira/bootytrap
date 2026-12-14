#pragma once

#include <cstdint>

namespace bootytrap::ui_census {

// DEBUG: BOOTYTRAP_UI_CENSUS=1 logs which render target each Scaleform HAL scene draws into
bool on();
void install(std::uint8_t* image);

}  // namespace bootytrap::ui_census
