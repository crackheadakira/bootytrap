#pragma once

#include <cstdint>

namespace bootytrap::settings_tables {

// DEBUG: BOOTYTRAP_SETTINGS_TABLES=1 logs the per-level tables graphics settings index, which the title fills at runtime
void install(std::uint8_t* image);

}  // namespace bootytrap::settings_tables
