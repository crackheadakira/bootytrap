#pragma once

// The runtime's log: one line per call on stderr, "<seconds since start> [rt] <tag>: <message>".
//
// BT_ERROR / BT_WARN / BT_INFO / BT_DEBUG (tag, format, ...) log at their level. BOOTYTRAP_LOG_LEVEL (CMake: error,
// warn, info or debug; default debug) sets the lowest level compiled in: calls below it are discarded by `if constexpr`,
// so their arguments are never evaluated but still compile. BT_DEBUG_ON gates whole diagnostic blocks the same way.
// BOOTYTRAP_LOG=<level> (environment) quiets a build further at run time. BOOTYTRAP_LOG_FILE=<path> (environment)
// also writes every line to that file, flushed per line so a crash loses none: the terminal keeps the live log.
// The *_FIRST(n, ...) forms log only the first n times their call site is reached.
//
// Errors: every BT_ERROR / BT_WARN line, and every bootytrap::errors::note (the layers' refusals), is counted per
// kind (tag + format, or tag + key). The first line of each kind is appended at once to <BOOTYTRAP_CAPTURE_DIR>\errors.log
// with the time since start, so it survives a crash; the counts go into the run summary (bootytrap::errors::write_json).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef BOOTYTRAP_LOG_MIN
#define BOOTYTRAP_LOG_MIN 3  // 0 error, 1 warn, 2 info, 3 debug
#endif

namespace bootytrap::log {

// The capture folder's separator: a Windows path under Wine, a Unix one natively.
#if defined(_WIN32)
inline constexpr char kSeparator = '\\';
#else
inline constexpr char kSeparator = '/';
#endif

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

}  // namespace bootytrap::log

namespace bootytrap::errors {

struct Kind {
    std::string tag;
    std::string first;  // the first line of this kind, as logged
    std::uint64_t count = 0;
    double first_s = 0;
};

struct Book {
    std::mutex mutex;
    std::unordered_map<std::string, Kind> kinds;
    std::vector<std::string> order;  // keys in the order they first came
    std::FILE* file = nullptr;
    bool opened = false;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};

inline Book& book() {
    static Book* b = new Book;  // never destroyed: errors can come from exit handlers
    return *b;
}

// One more of this kind; its first `line` (no trailing newline needed) goes to errors.log. True for the first.
inline bool note(const char* tag, const std::string& key, const char* line) {
    Book& b = book();
    std::lock_guard lock(b.mutex);
    auto [it, fresh] = b.kinds.try_emplace(std::string(tag) + '\x1f' + key);
    Kind& k = it->second;
    ++k.count;
    if (!fresh) return false;
    k.tag = tag;
    k.first = line;
    while (!k.first.empty() && k.first.back() == '\n') k.first.pop_back();
    k.first_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - b.start).count();
    b.order.push_back(it->first);
    if (!b.opened) {
        b.opened = true;
        if (const char* dir = std::getenv("BOOTYTRAP_CAPTURE_DIR"); dir && *dir)
            b.file = std::fopen((std::string(dir) + log::kSeparator + "errors.log").c_str(), "a");
    }
    if (b.file) {
        std::fprintf(b.file, "%9.3f s  %s\n", k.first_s, k.first.c_str());
        std::fflush(b.file);
    }
    return true;
}

// The kinds so far, in the order they first came (the overlay's Errors section)
inline std::vector<Kind> snapshot() {
    Book& b = book();
    std::vector<Kind> kinds;
    std::lock_guard lock(b.mutex);
    kinds.reserve(b.order.size());
    for (const std::string& key : b.order) kinds.push_back(b.kinds.at(key));
    return kinds;
}

// The kinds as a JSON array, most frequent first, for the run summary; `quote` writes a JSON string
template <typename Quote>
void write_json(std::FILE* f, Quote&& quote) {
    Book& b = book();
    std::vector<Kind> kinds;
    {
        std::lock_guard lock(b.mutex);
        for (const std::string& key : b.order) kinds.push_back(b.kinds.at(key));
    }
    std::stable_sort(kinds.begin(), kinds.end(), [](const Kind& a, const Kind& c) { return a.count > c.count; });
    std::fprintf(f, "[");
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        std::fprintf(f, "%s\n    {\"count\": %llu, \"first_s\": %.3f, \"tag\": ", i ? "," : "",
                     (unsigned long long)kinds[i].count, kinds[i].first_s);
        quote(f, kinds[i].tag.c_str());
        std::fprintf(f, ", \"first\": ");
        quote(f, kinds[i].first.c_str());
        std::fprintf(f, "}");
    }
    std::fprintf(f, "%s]", kinds.empty() ? "" : "\n  ");
}

}  // namespace bootytrap::errors

namespace bootytrap::log {

// Seconds since the log's first use (early in boot), for each line: the same clock as the run's profile and trace
inline double seconds() {
    static const auto start = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// BOOTYTRAP_LOG_FILE's file, opened (truncated) at the first line; null without one. Read from the environment, not
// the switch table, so lines logged before the switches load reach it too
inline std::FILE* file() {
    static std::FILE* const f = [] {
        const char* path = std::getenv("BOOTYTRAP_LOG_FILE");
        return path && *path ? std::fopen(path, "w") : nullptr;
    }();
    return f;
}

// One fwrite per line, so lines from several threads do not interleave. Errors and warnings are also counted, by tag
// and format (bootytrap::errors).
#if defined(__clang__) || defined(__GNUC__)
__attribute__((format(printf, 3, 4)))
#endif
inline void write_at(Level level, const char* tag, const char* format, ...) {
    char line[2048];
    int n = std::snprintf(line, sizeof(line), "%9.3f [rt] %s: ", seconds(), tag);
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
    if (std::FILE* f = file()) {
        std::fwrite(line, 1, length, f);
        std::fflush(f);
    }
    if (level <= Level::warn) {
        line[length - 1] = 0;
        errors::note(tag, format, line);
    }
}

}  // namespace bootytrap::log

namespace bootytrap::log {

// `line` at info level the first time `key` comes for `tag`. With `counted`, every call is also one more of its kind in
// the run's error counts (a refusal or approximation the summary should show), and the line goes to errors.log.
inline void once(const char* tag, const std::string& key, const std::string& line, bool counted = false) {
    if (counted) {
        if (errors::note(tag, key, ("[rt] " + std::string(tag) + ": " + line).c_str()))
            if (compiled(Level::info) && enabled(Level::info)) write_at(Level::info, tag, "%s\n", line.c_str());
        return;
    }
    static auto* mutex = new std::mutex;
    static auto* seen = new std::unordered_map<std::string, bool>;
    {
        std::lock_guard lock(*mutex);
        if (!seen->try_emplace(std::string(tag) + '\x1f' + key, true).second) return;
    }
    if (compiled(Level::info) && enabled(Level::info)) write_at(Level::info, tag, "%s\n", line.c_str());
}

}  // namespace bootytrap::log

#define BT_DEBUG_ON (::bootytrap::log::kDebug)

#define BT_LOG_AT(level, tag, ...)                                                                    \
    do {                                                                                              \
        if constexpr (::bootytrap::log::compiled(level))                                              \
            if (::bootytrap::log::enabled(level)) ::bootytrap::log::write_at(level, tag, __VA_ARGS__); \
    } while (0)

#define BT_LOG_FIRST_AT(level, count, tag, ...)                                                       \
    do {                                                                                              \
        if constexpr (::bootytrap::log::compiled(level)) {                                            \
            static std::atomic<int> bt_log_seen_{0};                                                  \
            if (::bootytrap::log::enabled(level) &&                                                   \
                bt_log_seen_.fetch_add(1, std::memory_order_relaxed) < (count))                       \
                ::bootytrap::log::write_at(level, tag, __VA_ARGS__);                                  \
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
