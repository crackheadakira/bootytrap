#pragma once

// The title's Settings screen gets two tabs before its own (docs/title_settings.md, "Settings screen"): Video (ours)
// and Graphics (the title's, which the console build never adds). Their rows are the title's own: when a tab opens,
// the title walks the settings block's members and makes a row for each member whose attributes name the tab, of the
// kind the member's type gives (switch, choice, slider). settings_menu answers those attributes for the members it
// places: the tab and section, and a range where a member has none. Only members the title's code reads are placed,
// and the Graphics tab's members that nothing reads are taken off it. Natively only.

#include <cstdint>

namespace rt::settings_menu {

// Hooks the Settings screen's tab adder and its row walk, before any title code runs.
void install(std::uint8_t* base);

// Called on the presenting thread once per present (a title thread holding no UI lock): diagnostics due later
void poll();

}  // namespace rt::settings_menu
