#pragma once

// Every BOOTYTRAP_* switch the runtime reads is defined once, in switches.def: name, type, default, category and a
// one-line description (docs/switches.md is generated from it by tools/gen_switch_docs.py).
//
// sw::get(sw::NAME) parses the value on first use and keeps it; sw::read(sw::NAME) reads the environment every call,
// for the few switches that may change while the process runs. A name without a definition does not compile.
// sw::lookup("BOOTYTRAP_NAME") serves helpers that get a switch's name as a parameter, and warns once about a name
// switches.def lacks. sw::report_environment() logs the switches a run sets and warns about BOOTYTRAP_* variables
// that are set but not defined (a typo in a run command).
//
// One meaning of "on" for flags: set to anything but "", "0", "false" or "off". An empty value counts as unset, so the
// default applies.

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <iterator>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#ifdef _WIN32
#include <windows.h>
#endif

#include "core/log.h"
#include "core/settings_file.h"
#include "os/process.h"

namespace bootytrap::sw {

enum class Type { flag, u64, f64, hex, str };

struct Def {
    const char* name;  // with the BOOTYTRAP_ prefix
    Type type;
    const char* fallback;
    const char* category;
    const char* description;
    // SWITCH_CHOICE: the values it takes, "a|b|c", each with any aliases after a slash ("off/0"); else nothing
    const char* choices = nullptr;
};

// SWITCH_CHOICE(name, fallback, category, choices, description): a str switch that takes one of `choices`
enum class Id : unsigned {
#define SWITCH(name, type, fallback, category, description) name,
#define SWITCH_CHOICE(name, fallback, category, choices, description) name,
#include "core/switches.def"
#undef SWITCH
#undef SWITCH_CHOICE
    count
};

inline constexpr Def kDefs[] = {
#define SWITCH(name, type, fallback, category, description) \
    {"BOOTYTRAP_" #name, Type::type, fallback, #category, description},
#define SWITCH_CHOICE(name, fallback, category, choices, description) \
    {"BOOTYTRAP_" #name, Type::str, fallback, #category, description, choices},
#include "core/switches.def"
#undef SWITCH
#undef SWITCH_CHOICE
};
static_assert(std::size(kDefs) == std::size_t(Id::count));

template <Type T>
struct Key {
    Id id;
};

#define SWITCH(name, type, fallback, category, description) inline constexpr Key<Type::type> name{Id::name};
#define SWITCH_CHOICE(name, fallback, category, choices, description) inline constexpr Key<Type::str> name{Id::name};
#include "core/switches.def"
#undef SWITCH
#undef SWITCH_CHOICE

inline const Def& def(Id id) { return kDefs[std::size_t(id)]; }

inline const Def* find(std::string_view name) {
    for (const Def& d : kDefs)
        if (name == d.name) return &d;
    return nullptr;
}

// The variable's text now, or nothing when it is unset or empty: the process environment only
inline std::optional<std::string> process_environment(const char* name) {
#ifdef _WIN32
    char buffer[256];
    ::DWORD n = GetEnvironmentVariableA(name, buffer, sizeof(buffer));
    if (n == 0) return std::nullopt;
    if (n < sizeof(buffer)) return std::string(buffer, n);
    std::string text(n, '\0');
    n = GetEnvironmentVariableA(name, text.data(), n);
    text.resize(n);
    if (text.empty()) return std::nullopt;
    return text;
#else
    const char* v = std::getenv(name);
    if (!v || !*v) return std::nullopt;
    return std::string(v);
#endif
}

// A switch's settings-file key: its name without BOOTYTRAP_, lower case ("" for another name)
inline std::string file_key(std::string_view name) {
    if (name.substr(0, 10) != "BOOTYTRAP_") return {};
    std::string key(name.substr(10));
    for (char& c : key) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    return key;
}

// The switch's text: the environment variable when set, else the settings file's key (core/settings_file.h), else
// nothing
inline std::optional<std::string> environment(const char* name) {
    if (std::optional<std::string> v = process_environment(name)) return v;
    const std::string key = file_key(name);
    if (key.empty()) return std::nullopt;
    std::optional<std::string> v = settings_file::value(key);
    if (v && v->empty()) return std::nullopt;  // an empty string is unset, as in the environment
    return v;
}

namespace detail {

inline bool iequal(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if ((a[i] | 0x20) != (b[i] | 0x20)) return false;
    return true;
}

// A SWITCH_CHOICE value: one of its choices or their aliases, any case
inline bool choice_ok(const char* choices, std::string_view v) {
    std::string_view rest = choices;
    while (!rest.empty()) {
        const std::size_t end = rest.find_first_of("|/");
        if (iequal(rest.substr(0, end), v)) return true;
        if (end == std::string_view::npos) break;
        rest.remove_prefix(end + 1);
    }
    return false;
}

inline bool flag_text(std::string_view v) {
    return !v.empty() && v != "0" && !iequal(v, "false") && !iequal(v, "off");
}

inline void bad_value(const Def& d, const std::string& text) {
    BT_WARN("switches", "%s=%s is not a valid %s; using the default %s\n", d.name, text.c_str(),
            d.type == Type::f64 ? "number" : d.type == Type::hex ? "hex number" : "whole number", d.fallback);
}

// u64 switches are decimal, or hex with a 0x prefix; hex switches are base 16 with or without it
inline std::uint64_t parse_number(const char* s, int base, bool& ok) {
    if ((s[0] == '0') && (s[1] == 'x' || s[1] == 'X')) {
        s += 2;
        base = 16;
    }
    char* end = nullptr;
    const std::uint64_t v = std::strtoull(s, &end, base);
    ok = end && *end == 0 && end != s;
    return v;
}

inline std::uint64_t number_text(const Def& d, const std::optional<std::string>& text, int base) {
    bool ok = false;
    if (text) {
        const std::uint64_t v = parse_number(text->c_str(), base, ok);
        if (ok) return v;
        bad_value(d, *text);
    }
    const std::uint64_t v = parse_number(d.fallback, base, ok);
    return ok ? v : 0;
}

inline double real_text(const Def& d, const std::optional<std::string>& text) {
    const std::string& t = text ? *text : std::string(d.fallback);
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end && *end == 0 && end != t.c_str()) return v;
    if (text) bad_value(d, t);
    return std::strtod(d.fallback, nullptr);
}

struct Value {
    std::once_flag once;
    bool set = false;
    bool flag = false;
    std::uint64_t number = 0;
    double real = 0;
    std::string text;
};

inline Value& value(Id id) {
    static std::array<Value, std::size_t(Id::count)> values;
    Value& v = values[std::size_t(id)];
    std::call_once(v.once, [&] {
        const Def& d = def(id);
        const std::optional<std::string> text = environment(d.name);
        v.set = text.has_value();
        v.text = text ? *text : std::string(d.fallback);
        switch (d.type) {
            case Type::flag: v.flag = flag_text(v.text); break;
            case Type::u64: v.number = number_text(d, text, 10); break;
            case Type::hex: v.number = number_text(d, text, 16); break;
            case Type::f64: v.real = real_text(d, text); break;
            case Type::str:
                if (d.choices && text && !text->empty() && !choice_ok(d.choices, *text))
                    BT_WARN("switches", "%s=%s is not one of %s; the runtime may ignore it\n", d.name, text->c_str(),
                            d.choices);
                break;
        }
    });
    return v;
}

}  // namespace detail

// Cached: parsed on first use
inline bool get(Key<Type::flag> k) { return detail::value(k.id).flag; }
inline std::uint64_t get(Key<Type::u64> k) { return detail::value(k.id).number; }
inline std::uint64_t get(Key<Type::hex> k) { return detail::value(k.id).number; }
inline double get(Key<Type::f64> k) { return detail::value(k.id).real; }
inline const std::string& get(Key<Type::str> k) { return detail::value(k.id).text; }
template <Type T>
bool is_set(Key<T> k) {
    return detail::value(k.id).set;
}

// Fresh: read and parsed every call
inline bool read(Key<Type::flag> k) {
    const auto text = environment(def(k.id).name);
    return detail::flag_text(text ? *text : std::string(def(k.id).fallback));
}
inline std::uint64_t read(Key<Type::u64> k) { return detail::number_text(def(k.id), environment(def(k.id).name), 10); }
inline std::uint64_t read(Key<Type::hex> k) { return detail::number_text(def(k.id), environment(def(k.id).name), 16); }
inline double read(Key<Type::f64> k) { return detail::real_text(def(k.id), environment(def(k.id).name)); }
inline std::string read(Key<Type::str> k) {
    const auto text = environment(def(k.id).name);
    return text ? *text : std::string(def(k.id).fallback);
}
template <Type T>
bool read_is_set(Key<T> k) {
    return environment(def(k.id).name).has_value();
}

// A path switch, read now; nothing when unset or empty. On Windows read as UTF-16, so a folder named outside the ANSI
// code page arrives intact; natively the environment's bytes are the path.
inline std::optional<std::filesystem::path> path(Key<Type::str> k) {
#ifdef _WIN32
    std::wstring name;
    for (const char* c = def(k.id).name; *c; ++c) name += wchar_t(*c);
    ::DWORD n = GetEnvironmentVariableW(name.c_str(), nullptr, 0);
    if (n <= 1) return std::nullopt;
    std::wstring text(n, L'\0');
    n = GetEnvironmentVariableW(name.c_str(), text.data(), n);
    text.resize(n);
    if (text.empty()) return std::nullopt;
    return std::filesystem::path(text);
#else
    const auto text = environment(def(k.id).name);
    if (!text || text->empty()) return std::nullopt;
    return std::filesystem::path(*text);
#endif
}

// Parses every switch now, so no later first use allocates (an exception handler reads some)
inline void load_all() {
    for (std::size_t i = 0; i < std::size_t(Id::count); ++i) detail::value(Id(i));
}

// A switch named at run time: its text now, or nothing when unset. Warns once per name switches.def lacks.
inline std::optional<std::string> lookup(const char* name) {
    if (!find(name)) {
        static std::mutex mutex;
        static std::string warned;
        std::lock_guard lock(mutex);
        const std::string key = std::string(name) + '\n';
        if (warned.find(key) == std::string::npos) {
            warned += key;
            BT_WARN("switches", "%s is read but not in switches.def\n", name);
        }
    }
    return environment(name);
}

// Once, early in main: the switches this run sets, with the values they parse to, and a warning for every BOOTYTRAP_*
// variable switches.def does not define
inline void report_environment() {
    load_all();
    // The settings file: where it is, what it sets, and keys that name no switch (a typo in the file)
    const settings_file::Contents& file = settings_file::contents();
    if (file.found) {
        BT_INFO("switches", "settings file %s: %zu key(s)\n", file.path.string().c_str(), file.values.size());
        for (const auto& [key, text] : file.values) {
            if (key.find('.') != std::string::npos) continue;  // a table's key: not a switch
            std::string name = "BOOTYTRAP_" + key;
            for (char& c : name) c = static_cast<char>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c);
            if (!find(name)) {
                BT_WARN("switches", "settings file: %s is not a switch (a typo?)\n", key.c_str());
                continue;
            }
            if (process_environment(name.c_str()))
                BT_INFO("switches", "settings file: %s = %s, overridden by %s\n", key.c_str(), text.c_str(), name.c_str());
            else
                BT_INFO("switches", "settings file: %s = %s\n", key.c_str(), text.c_str());
        }
    } else if (const auto where = settings_file::location()) {
        BT_INFO("switches", "no settings file at %s: defaults and the environment\n", where->string().c_str());
    }
    for (const auto& [name, text] : rt::os::environment_variables()) {
        if (name.compare(0, 10, "BOOTYTRAP_")) continue;
        const Def* d = find(name);
        if (!d) {
            BT_WARN("switches", "%s=%s is set but not defined in switches.def (a typo?)\n", name.c_str(), text.c_str());
            continue;
        }
        const Id id = Id(d - kDefs);
        const detail::Value& v = detail::value(id);
        switch (d->type) {
            case Type::flag: BT_INFO("switches", "%s=%s: %s\n", name.c_str(), text.c_str(), v.flag ? "on" : "off"); break;
            case Type::u64: BT_INFO("switches", "%s=%s: %llu\n", name.c_str(), text.c_str(), (unsigned long long)v.number); break;
            case Type::hex: BT_INFO("switches", "%s=%s: 0x%llx\n", name.c_str(), text.c_str(), (unsigned long long)v.number); break;
            case Type::f64: BT_INFO("switches", "%s=%s: %g\n", name.c_str(), text.c_str(), v.real); break;
            case Type::str: BT_INFO("switches", "%s=%s\n", name.c_str(), text.c_str()); break;
        }
    }
}

}  // namespace bootytrap::sw
