#pragma once
// Ending the process at once, for the paths that must not wait for anything (a stop switch, a freeze package): no
// atexit handlers, no static destructors, no other thread joined.

#include <cstdlib>
#include <cwchar>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
extern char** environ;
#endif

namespace rt::os {

[[noreturn]] inline void terminate_process(unsigned code) {
#if defined(_WIN32)
    TerminateProcess(GetCurrentProcess(), code);
#endif
    std::_Exit(int(code));
}

// Every environment variable as (name, value). Names and values outside ASCII come out with '?' for those characters:
// the callers only report the BOOTYTRAP_* switches.
inline std::vector<std::pair<std::string, std::string>> environment_variables() {
    std::vector<std::pair<std::string, std::string>> out;
    const auto add = [&](const std::string& entry) {
        const std::size_t eq = entry.find('=', 1);  // a leading '=' belongs to the name (Windows' per-drive paths)
        if (eq != std::string::npos) out.emplace_back(entry.substr(0, eq), entry.substr(eq + 1));
    };
#if defined(_WIN32)
    LPWCH block = GetEnvironmentStringsW();
    if (!block) return out;
    for (const wchar_t* w = block; *w; w += std::wcslen(w) + 1) {
        std::string e;
        for (const wchar_t* c = w; *c; ++c) e += *c < 128 ? char(*c) : '?';
        add(e);
    }
    FreeEnvironmentStringsW(block);
#else
    for (char** e = environ; e && *e; ++e) add(*e);
#endif
    return out;
}

}  // namespace rt::os
