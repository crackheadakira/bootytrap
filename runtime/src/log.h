#pragma once

// The runtime's log: one line per call on stderr, "[rt] <tag>: <message>".
//
// BT_ERROR / BT_WARN / BT_INFO / BT_DEBUG (tag, format, ...) log at their level. BOOTYTRAP_LOG_LEVEL (CMake: error,
// warn, info or debug; default debug) sets the lowest level compiled in: calls below it are discarded by `if constexpr`,
// so their arguments are never evaluated but still compile. BT_DEBUG_ON gates whole diagnostic blocks the same way.
// BOOTYTRAP_LOG=<level> (environment) quiets a build further at run time.
// The *_FIRST(n, ...) forms log only the first n times their call site is reached.

#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef BOOTYTRAP_LOG_MIN
#define BOOTYTRAP_LOG_MIN 3  // 0 error, 1 warn, 2 info, 3 debug
#endif

namespace bootytrap::log {

enum class Level : int { error = 0, warn = 1, info = 2, debug = 3 };

constexpr bool compiled(Level level) { return static_cast<int>(level) <= BOOTYTRAP_LOG_MIN; }

inline constexpr bool kDebug = compiled(Level::debug);

inline int runtime_floor() {
    static const int floor = [] {
        const char* v = std::getenv("BOOTYTRAP_LOG");
        if (!v || !*v) return 3;
        if (!std::strcmp(v, "error")) return 0;
        if (!std::strcmp(v, "warn")) return 1;
        if (!std::strcmp(v, "info")) return 2;
        return 3;
    }();
    return floor;
}

inline bool enabled(Level level) { return static_cast<int>(level) <= runtime_floor(); }

// One fwrite per line, so lines from several threads do not interleave.
#if defined(__clang__) || defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
inline void write(const char* tag, const char* format, ...) {
    char line[2048];
    int n = std::snprintf(line, sizeof(line), "[rt] %s: ", tag);
    if (n < 0) return;
    va_list args;
    va_start(args, format);
    const int m = std::vsnprintf(line + n, sizeof(line) - std::size_t(n), format, args);
    va_end(args);
    if (m < 0) return;
    std::size_t length = std::strlen(line);
    if (length == sizeof(line) - 1) length = sizeof(line) - 2;  // truncated: keep room for the newline
    if (!length || line[length - 1] != '\n') line[length++] = '\n';
    std::fwrite(line, 1, length, stderr);
}

}  // namespace bootytrap::log

#define BT_DEBUG_ON (::bootytrap::log::kDebug)

#define BT_LOG_AT(level, tag, ...)                                                                    \
    do {                                                                                              \
        if constexpr (::bootytrap::log::compiled(level))                                              \
            if (::bootytrap::log::enabled(level)) ::bootytrap::log::write(tag, __VA_ARGS__);         \
    } while (0)

#define BT_LOG_FIRST_AT(level, count, tag, ...)                                                       \
    do {                                                                                              \
        if constexpr (::bootytrap::log::compiled(level)) {                                            \
            static std::atomic<int> bt_log_seen_{0};                                                  \
            if (::bootytrap::log::enabled(level) &&                                                   \
                bt_log_seen_.fetch_add(1, std::memory_order_relaxed) < (count))                       \
                ::bootytrap::log::write(tag, __VA_ARGS__);                                            \
        }                                                                                             \
    } while (0)

#define BT_ERROR(tag, ...) BT_LOG_AT(::bootytrap::log::Level::error, tag, __VA_ARGS__)
#define BT_WARN(tag, ...) BT_LOG_AT(::bootytrap::log::Level::warn, tag, __VA_ARGS__)
#define BT_INFO(tag, ...) BT_LOG_AT(::bootytrap::log::Level::info, tag, __VA_ARGS__)
#define BT_DEBUG(tag, ...) BT_LOG_AT(::bootytrap::log::Level::debug, tag, __VA_ARGS__)

#define BT_ERROR_FIRST(count, tag, ...) BT_LOG_FIRST_AT(::bootytrap::log::Level::error, count, tag, __VA_ARGS__)
#define BT_WARN_FIRST(count, tag, ...) BT_LOG_FIRST_AT(::bootytrap::log::Level::warn, count, tag, __VA_ARGS__)
#define BT_INFO_FIRST(count, tag, ...) BT_LOG_FIRST_AT(::bootytrap::log::Level::info, count, tag, __VA_ARGS__)
#define BT_DEBUG_FIRST(count, tag, ...) BT_LOG_FIRST_AT(::bootytrap::log::Level::debug, count, tag, __VA_ARGS__)
