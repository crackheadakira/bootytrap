// Tracy (runtime/CMakeLists.txt BOOTYTRAP_TRACY, on in the native build): CPU zones and a frame mark per present,
// sent only while tracy-profiler is connected (TRACY_ON_DEMAND, localhost only); without Tracy the macros are empty.
// GPU zones: diag/tracy_gpu.h.
#pragma once

#if defined(TRACY_ENABLE)
#include <tracy/Tracy.hpp>
#else
#define ZoneScoped
#define ZoneScopedN(name)
#define ZoneText(text, size)
#define ZoneName(text, size)
#define FrameMark
#endif
