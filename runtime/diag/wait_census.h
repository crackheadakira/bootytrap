// DEBUG (BOOTYTRAP_WAIT_CENSUS=1): see wait_census.cpp.
#pragma once

#include <cstdint>

namespace bootytrap::wait_census {

// Times the title's scene draw-list builder (scene_BuildViewDrawLists, RVA 0x3261fd0) at its one direct call. Runs
// before any image code; does nothing unless the census is on.
void install(std::uint8_t* base);

}  // namespace bootytrap::wait_census
