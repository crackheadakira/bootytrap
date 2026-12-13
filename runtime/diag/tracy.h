// Tracy (runtime/CMakeLists.txt BOOTYTRAP_TRACY, on in the native build): CPU zones and a frame mark per present,
// sent only while tracy-profiler is connected (TRACY_ON_DEMAND, localhost only); without Tracy the macros are empty.
// GPU zones: diag/tracy_gpu.h.
#pragma once

#include <cstddef>
#include <algorithm>
#include <cstdio>
#include <cstdarg>
#include <cstdint>
#include <cstring>
#include <optional>

#if defined(TRACY_ENABLE)
#include <tracy/Tracy.hpp>

namespace bootytrap::tracy_cpu {
// A loop over a command list's commands: one zone per run of one command type, opened where the type changes
// (named by it) and closed by end() or at the end of the scope
struct Runs {
    std::optional<tracy::ScopedZone> zone;
    std::size_t type = SIZE_MAX;
    void at(std::size_t t, const char* name) {
        if (t == type) return;
        zone.reset();
        type = t;
        if (tracy::GetProfiler().IsConnected())
            zone.emplace(std::uint32_t(__LINE__), __FILE__, std::strlen(__FILE__), "commands", 8, name,
                         std::strlen(name), -1, true);
    }
    void end() {
        zone.reset();
        type = SIZE_MAX;
    }
    ~Runs() { end(); }
};
// A message on the trace's timeline (printf-style), only while the profiler is connected
#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
inline void message(const char* format, ...) {
    if (!tracy::GetProfiler().IsConnected()) return;
    char text[512];
    va_list args;
    va_start(args, format);
    const int n = std::vsnprintf(text, sizeof text, format, args);
    va_end(args);
    if (n > 0) TracyMessage(text, std::size_t(std::min(n, int(sizeof text) - 1)));
}
}  // namespace bootytrap::tracy_cpu
#else
namespace bootytrap::tracy_cpu {
struct Runs {
    void at(std::size_t, const char*) {}
    void end() {}
};
inline void message(const char*, ...) {}
}  // namespace bootytrap::tracy_cpu

#define ZoneScoped
#define ZoneScopedN(name)
#define ZoneNamedN(var, name, active)
#define ZoneTextF(...)
#define ZoneText(text, size)
#define ZoneName(text, size)
#define FrameMark
#endif
