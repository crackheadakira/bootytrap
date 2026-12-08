#pragma once
// Ending the process at once, for the paths that must not wait for anything (a stop switch, a freeze package): no
// atexit handlers, no static destructors, no other thread joined.

#include <cstdint>
#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>

#include "os/native/larp.h"
extern char** environ;
#endif

namespace rt::os {

[[noreturn]] inline void terminate_process(unsigned code) {
#if defined(_WIN32)
    TerminateProcess(GetCurrentProcess(), code);
#endif
    std::_Exit(int(code));
}

// Ends the process the ordinary way: atexit handlers and static destructors run.
[[noreturn]] inline void exit_process(unsigned code) {
#if defined(_WIN32)
    ExitProcess(code);
#endif
    std::exit(int(code));
}

// Ids as the title sees them: Windows' under Wine, larp's natively (its thread ids are the title threads' too).
inline std::uint32_t process_id() {
#if defined(_WIN32)
    return GetCurrentProcessId();
#else
    return rt::os::larp::GetCurrentProcessId();
#endif
}

inline std::uint32_t thread_id() {
#if defined(_WIN32)
    return GetCurrentThreadId();
#else
    return rt::os::larp::GetCurrentThreadId();
#endif
}

// The calling thread's last Win32 error, for messages after a failed os/ call (larp's natively).
inline std::uint32_t last_error() {
#if defined(_WIN32)
    return GetLastError();
#else
    return rt::os::larp::GetLastError();
#endif
}

// The runtime's own executable (bootytrap.exe under Wine, the native bootytrap ELF); empty when unknown.
inline std::filesystem::path executable_path() {
#if defined(_WIN32)
    std::wstring path(32768, L'\0');
    const DWORD n = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
    if (!n || n >= path.size()) return {};
    path.resize(n);
    return path;
#else
    std::error_code ec;
    return std::filesystem::read_symlink("/proc/self/exe", ec);
#endif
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
