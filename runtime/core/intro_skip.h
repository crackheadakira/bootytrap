// The movies the title opens, by name, and BOOTYTRAP_INTRO_SKIP: one of them (the intro after the start screen) ended
// through the title's own developer skip and no other.
//
// game_scarlett_master 1.0.2.1: movie_open (FUN_14199ef20) takes the movie and its descriptor: the name at +0 and the
// device prefixed to a name without one ("common:/") at +0x100 (FUN_14188ec10 joins them for Bink).
// The title's -skipToIIS sets g_skipToIIS (0x1474fc238, parse_command_line_skipToIIS); MovieTask_update
// (FUN_142348ed0) reads it every frame and seeks each movie its task marks skippable (+0x7c bit 0) to its last frame
// (movie_seek_percent, 100%). Set for the whole run it would end every such movie: here it is set while the named
// movie is the one last opened, and cleared when any other opens.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/switches.h"
#include "os/fault.h"

namespace bootytrap::intro_skip {

inline constexpr std::uint32_t kMovieOpenRva = 0x199ef20;
inline constexpr std::uint32_t kSkipFlagRva = 0x74fc238;
inline constexpr std::uint32_t kPrefixOffset = 0x100;

inline std::uint8_t* g_base = nullptr;

inline void RT_CALLBACK on_movie_open(std::uint64_t, std::uint64_t descriptor) {
    char name[256] = {}, prefix[64] = {};
    if (!descriptor || !rt::os::fault::copy(name, reinterpret_cast<const void*>(descriptor), sizeof(name) - 1) ||
        !rt::os::fault::copy(prefix, reinterpret_cast<const void*>(descriptor + kPrefixOffset), sizeof(prefix) - 1))
        return;
    name[sizeof(name) - 1] = 0, prefix[sizeof(prefix) - 1] = 0;
    static const std::string wanted = bootytrap::sw::get(bootytrap::sw::INTRO_SKIP);
    const bool skip = !wanted.empty() && std::strstr(name, wanted.c_str());
    if (g_base) g_base[kSkipFlagRva] = skip ? 1 : 0;
    BT_INFO_FIRST(64, "movie", "the title opens movie \"%s%s\"%s\n", std::strchr(name, ':') ? "" : prefix, name,
                  skip ? ": skipped (INTRO_SKIP)" : "");
}

// Before any image code runs
inline void install(std::uint8_t* base) {
    const auto r = bootytrap::hooks::hook_image_observe(base, kMovieOpenRva, &on_movie_open);
    if (!r.ok) {
        BT_WARN("movie", "movie_open at RVA 0x%X not observed: %s\n", kMovieOpenRva, r.error);
        return;
    }
    g_base = base;
    BT_INFO("movie", "movie_open observed (%zu direct calls)\n", r.redirected);
}

}  // namespace bootytrap::intro_skip
