#pragma once

// Bootytrap's settings file (docs/switches.md, "Settings file"): ~/.config/bootytrap/settings.toml ($XDG_CONFIG_HOME
// when set; %APPDATA%\Bootytrap on Windows), or the file BOOTYTRAP_SETTINGS names ("none": no file). Read once, at the
// first switch lookup.
//
//   # every switch, by its name without BOOTYTRAP_, in lower case
//   gameinput_merge = true
//   ds_triggers = "game"
//   [game]            # the title's own settings (core/title_settings.h)
//   motion_blur = "off"
//
// A TOML subset: comments, [table] headers and dotted keys ([game.graphics], graphics.taa = ...), and key = value where the value is true/false, an integer (decimal or
// 0x hex), a float, or a "double-quoted string" with \" \\ \n \t escapes. A line outside it is reported with its
// number and skipped, so one typo never costs the rest of the file. An environment variable always wins over the file
// (core/switches.h environment()).

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "core/log.h"

namespace bootytrap::settings_file {

// The file's location: BOOTYTRAP_SETTINGS (read from the environment only: the file cannot name itself), else the
// platform's config folder. Nothing for BOOTYTRAP_SETTINGS=none or no home folder.
inline std::optional<std::filesystem::path> location() {
    if (const char* p = std::getenv("BOOTYTRAP_SETTINGS"); p && *p) {
        if (std::string_view(p) == "none") return std::nullopt;
        return std::filesystem::path(p);
    }
#ifdef _WIN32
    if (const char* a = std::getenv("APPDATA"); a && *a) return std::filesystem::path(a) / "Bootytrap" / "settings.toml";
#else
    if (const char* x = std::getenv("XDG_CONFIG_HOME"); x && *x) return std::filesystem::path(x) / "bootytrap" / "settings.toml";
    if (const char* h = std::getenv("HOME"); h && *h) return std::filesystem::path(h) / ".config" / "bootytrap" / "settings.toml";
#endif
    return std::nullopt;
}

// Every key the file sets, as "<table>.<key>" ("" table for the top level), with the value as the switch text it
// stands for: booleans "1"/"0", numbers as written, strings unquoted
struct Contents {
    std::filesystem::path path;
    bool found = false;
    std::map<std::string, std::string, std::less<>> values;
};

namespace detail {

inline std::string_view trim(std::string_view s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

// A key or table name: bare parts ([A-Za-z0-9_-]+) joined by dots (TOML dotted keys)
inline bool bare_key(std::string_view k) {
    if (k.empty() || k.front() == '.' || k.back() == '.' || k.find("..") != std::string_view::npos) return false;
    for (char c : k)
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-' && c != '.') return false;
    return true;
}

// A value and what follows it (only a comment may): the switch text, or nothing when the value is not of the subset
inline std::optional<std::string> parse_value(std::string_view v) {
    v = trim(v);
    if (v.empty()) return std::nullopt;
    if (v.front() == '"') {
        std::string out;
        std::size_t i = 1;
        for (; i < v.size() && v[i] != '"'; ++i) {
            if (v[i] != '\\') {
                out += v[i];
                continue;
            }
            if (++i == v.size()) return std::nullopt;
            switch (v[i]) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                default: return std::nullopt;
            }
        }
        if (i == v.size()) return std::nullopt;  // no closing quote
        const std::string_view rest = trim(v.substr(i + 1));
        if (!rest.empty() && rest.front() != '#') return std::nullopt;
        return out;
    }
    if (const std::size_t hash = v.find('#'); hash != std::string_view::npos) v = trim(v.substr(0, hash));
    if (v == "true") return std::string("1");
    if (v == "false") return std::string("0");
    // a number: digits, sign, '.', exponent, 0x hex and '_' separators (dropped)
    std::string number;
    for (char c : v) {
        if (c == '_') continue;
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '+' && c != '-' && c != '.') return std::nullopt;
        number += c;
    }
    char* end = nullptr;
    const bool hex = number.size() > 2 && number[0] == '0' && (number[1] == 'x' || number[1] == 'X');
    if (hex) (void)std::strtoull(number.c_str() + 2, &end, 16);
    else (void)std::strtod(number.c_str(), &end);
    if (!end || *end) return std::nullopt;
    return number;
}

}  // namespace detail

inline Contents parse(std::string_view text, const std::filesystem::path& path) {
    Contents c;
    c.path = path;
    c.found = true;
    std::string table;
    std::size_t line_no = 0;
    while (!text.empty()) {
        ++line_no;
        const std::size_t nl = text.find('\n');
        std::string_view line = detail::trim(text.substr(0, nl));
        text = nl == std::string_view::npos ? std::string_view() : text.substr(nl + 1);
        if (line.empty() || line.front() == '#') continue;
        const auto bad = [&](const char* why) {
            BT_WARN("settings", "%s:%zu: %s, line skipped: %.*s\n", path.string().c_str(), line_no, why,
                    static_cast<int>(line.size()), line.data());
        };
        if (line.front() == '[') {
            const std::size_t close = line.find(']');
            const std::string_view name = close == std::string_view::npos ? std::string_view() : detail::trim(line.substr(1, close - 1));
            const std::string_view rest = close == std::string_view::npos ? std::string_view() : detail::trim(line.substr(close + 1));
            if (!detail::bare_key(name) || (!rest.empty() && rest.front() != '#')) {
                bad("not a [table] header");
                continue;
            }
            table = name;
            continue;
        }
        const std::size_t eq = line.find('=');
        if (eq == std::string_view::npos) {
            bad("no '='");
            continue;
        }
        const std::string_view key = detail::trim(line.substr(0, eq));
        if (!detail::bare_key(key)) {
            bad("not a plain key");
            continue;
        }
        std::optional<std::string> value = detail::parse_value(line.substr(eq + 1));
        if (!value) {
            bad("not a boolean, number or \"string\"");
            continue;
        }
        std::string full = table.empty() ? std::string(key) : table + "." + std::string(key);
        for (char& ch : full) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        c.values[full] = std::move(*value);
    }
    return c;
}

inline Contents read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        Contents c;
        c.path = path;
        return c;
    }
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse(text, path);
}

// The process's file, read at the first use
inline const Contents& contents() {
    static const Contents* c = [] {
        auto* loaded = new Contents;
        if (const std::optional<std::filesystem::path> p = location()) *loaded = read_file(*p);
        return loaded;
    }();
    return *c;
}

// The text the file gives "<table>.<key>" (or a top-level key), or nothing
inline std::optional<std::string> value(std::string_view key) {
    const Contents& c = contents();
    const auto it = c.values.find(key);
    if (it == c.values.end()) return std::nullopt;
    return it->second;
}

}  // namespace bootytrap::settings_file
