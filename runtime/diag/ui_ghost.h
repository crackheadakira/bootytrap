#pragma once

#include <cstdint>

namespace bootytrap::ui_ghost {

// TEST: BOOTYTRAP_UI_GHOST=1 draws each Scaleform movie a second time at the half step between its last two captures
void install(std::uint8_t* image);

}  // namespace bootytrap::ui_ghost
