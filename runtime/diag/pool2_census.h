#pragma once

#include <cstdint>

namespace bootytrap::pool2_census {

// DEBUG: BOOTYTRAP_POOL2_CENSUS=1 counts what the title's pool-2 GPU heap holds, per heap and per caller
void install(std::uint8_t* image);

}  // namespace bootytrap::pool2_census
