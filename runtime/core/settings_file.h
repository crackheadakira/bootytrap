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
#include <utility>
#include <vector>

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

namespace detail {

inline std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

}  // namespace detail

// Sets keys of one table in the file's text, keeping everything else (comments, order, other tables): a key found in
// the table, or in one of its [table.sub] tables as the rest of its path, gets the new value on its line; any other is
// appended to the table, which is added at the end when the file has none. `values` holds keys relative to the table
// as they should be written (graphics.taa) and values as TOML text (60, true, "High").
inline std::string with_values(std::string_view text, std::string_view table,
                               const std::vector<std::pair<std::string, std::string>>& values) {
    std::vector<std::string> lines;
    for (std::size_t at = 0; at <= text.size();) {
        const std::size_t nl = text.find('\n', at);
        if (nl == std::string_view::npos) {
            if (at < text.size()) lines.emplace_back(text.substr(at));
            break;
        }
        lines.emplace_back(text.substr(at, nl - at));
        at = nl + 1;
    }
    const std::string t = detail::lower(table);
    std::vector<bool> done(values.size(), false);
    std::string current;
    std::ptrdiff_t table_end = -1;  // the line after the last one of [table]
    for (std::size_t i = 0; i < lines.size(); ++i) {
        const std::string_view line = detail::trim(lines[i]);
        if (line.empty() || line.front() == '#') continue;
        if (line.front() == '[') {
            const std::size_t close = line.find(']');
            current = close == std::string_view::npos ? "" : detail::lower(detail::trim(line.substr(1, close - 1)));
            if (current == t) table_end = static_cast<std::ptrdiff_t>(i) + 1;
            continue;
        }
        if (current == t) table_end = static_cast<std::ptrdiff_t>(i) + 1;
        const std::size_t eq = line.find('=');
        if (eq == std::string_view::npos) continue;
        const std::string full = (current.empty() ? "" : current + ".") + detail::lower(detail::trim(line.substr(0, eq)));
        for (std::size_t v = 0; v < values.size(); ++v) {
            if (done[v] || full != t + "." + detail::lower(values[v].first)) continue;
            const std::string_view raw = lines[i];
            const std::size_t at = raw.find('=');
            // a comment after the old value stays (a '#' inside a quoted value is not one)
            std::string_view rest = raw.substr(at + 1);
            std::size_t from = 0;
            if (const std::size_t q = rest.find_first_not_of(" \t"); q != std::string_view::npos && rest[q] == '"') {
                from = q + 1;
                while (from < rest.size() && rest[from] != '"') from += rest[from] == '\\' ? 2 : 1;
                ++from;
            }
            const std::size_t hash = from < rest.size() ? rest.find('#', from) : std::string_view::npos;
            const std::string comment = hash == std::string_view::npos ? "" : "   " + std::string(rest.substr(hash));
            lines[i] = std::string(raw.substr(0, at)) + "= " + values[v].second + comment;
            done[v] = true;
        }
    }
    std::vector<std::string> added;
    for (std::size_t v = 0; v < values.size(); ++v)
        if (!done[v]) added.push_back(values[v].first + " = " + values[v].second);
    if (!added.empty()) {
        if (table_end < 0) {
            if (!lines.empty() && !detail::trim(lines.back()).empty()) lines.emplace_back();
            lines.push_back("[" + std::string(table) + "]");
            table_end = static_cast<std::ptrdiff_t>(lines.size());
        }
        lines.insert(lines.begin() + table_end, added.begin(), added.end());
    }
    std::string out;
    for (const std::string& l : lines) out += l + "\n";
    return out;
}

// with_values on the process's file, written through a temporary file and a rename; false (and a warning) when there
// is no file location or the write fails
inline bool write_values(std::string_view table, const std::vector<std::pair<std::string, std::string>>& values) {
    const std::optional<std::filesystem::path> p = location();
    if (!p) return false;
    std::string text;
    if (std::ifstream in(*p, std::ios::binary); in)
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    const std::string out = with_values(text, table, values);
    std::error_code ec;
    std::filesystem::create_directories(p->parent_path(), ec);
    std::filesystem::path tmp = *p;
    tmp += ".tmp";
    {
        std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
        if (!o || !o.write(out.data(), static_cast<std::streamsize>(out.size()))) {
            BT_WARN("settings", "%s: cannot write\n", tmp.string().c_str());
            return false;
        }
    }
    std::filesystem::rename(tmp, *p, ec);
    if (ec) {
        BT_WARN("settings", "%s: cannot replace (%s)\n", p->string().c_str(), ec.message().c_str());
        return false;
    }
    return true;
}

}  // namespace bootytrap::settings_file
