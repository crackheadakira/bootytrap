#pragma once
// The runtime's hooks in the title's code, installed after the executable is mapped and bound and before any of its
// code runs; shared by both mains (main.cpp under Wine, main_native.cpp natively).
#include <cstddef>
#include <cstdint>

namespace rt::title_hooks {

// File and RPF replacement, pad output, the stream pool's roles, writes and pager, the copy ledger, game patches, the
// streamer and wait census hooks. False when a hook the run cannot do without (the stream pager) failed.
bool install(std::uint8_t* base, std::size_t size);

// At the end of the run: the copy ledger's totals.
void report();

}  // namespace rt::title_hooks
