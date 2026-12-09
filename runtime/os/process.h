#pragma once
// Ending the process at once, for the paths that must not wait for anything (a stop switch, a freeze package): no
// atexit handlers, no static destructors, no other thread joined.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cwchar>
#include <filesystem>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>

#include <fstream>
#include <sstream>

#include "os/native/larp.h"
extern char** environ;
extern "C" char __executable_start;  // the linker's bounds of the runtime's own code
extern "C" char etext;
#endif

namespace rt::os {

[[noreturn]] inline void terminate_process(unsigned code) {
#if defined(_WIN32)
    TerminateProcess(GetCurrentProcess(), code);
#endif
    std::_Exit(int(code));
}

// Ends the process the ordinary way: atexit handlers and static destructors run.
// Ends the process now, as ExitProcess does: no static destructors or atexit handlers, which would run while the
// title's and the runtime's threads still use those objects (step6c12n3: the label poller in a destroyed deque, a
// segfault and a 939 MB core on closing the window). Output is flushed first.
[[noreturn]] inline void exit_process(unsigned code) {
#if defined(_WIN32)
    ExitProcess(code);
#endif
    std::fflush(nullptr);
    std::_Exit(int(code));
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
// Whether a debugger is attached (natively: a tracer, /proc/self/status TracerPid), and a breakpoint for it.
inline bool debugger_present() {
#if defined(_WIN32)
    return IsDebuggerPresent() != FALSE;
#else
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);)
        if (line.rfind("TracerPid:", 0) == 0) return std::strtol(line.c_str() + 10, nullptr, 10) != 0;
    return false;
#endif
}
inline void debug_break() {
#if defined(_WIN32)
    __debugbreak();
#else
    __builtin_debugtrap();
#endif
}

// The calling thread's last error as the title sees it (natively larp's, which the title's GetLastError reads).
inline void set_last_error(std::uint32_t code) {
#if defined(_WIN32)
    SetLastError(code);
#else
    rt::os::larp::SetLastError(code);
#endif
}

// Heap blocks at an alignment (a power of two), freed with aligned_free.
inline void* aligned_alloc(std::size_t size, std::size_t alignment) {
#if defined(_WIN32)
    return _aligned_malloc(size, alignment);
#else
    void* p = nullptr;
    return posix_memalign(&p, alignment, size) == 0 ? p : nullptr;
#endif
}
inline void aligned_free(void* p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

inline std::uint32_t last_error() {
#if defined(_WIN32)
    return GetLastError();
#else
    return rt::os::larp::GetLastError();
#endif
}

// Where the runtime's own code is: fault handlers tell its frames from the title's by this range.
struct CodeRange {
    std::uintptr_t begin = 0, end = 0;
};
inline CodeRange own_code() {
#if defined(_WIN32)
    const auto base = reinterpret_cast<std::uintptr_t>(GetModuleHandleW(nullptr));
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    return {base, base + nt->OptionalHeader.SizeOfImage};
#else
    return {reinterpret_cast<std::uintptr_t>(&__executable_start), reinterpret_cast<std::uintptr_t>(&etext)};
#endif
}

// The process's memory: resident (Windows' working set) and private bytes (committed memory no one shares).
struct MemoryUse {
    std::uint64_t resident = 0, private_bytes = 0;
};
inline MemoryUse memory_use() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX m{};
    m.cb = sizeof(m);
    const auto counters = reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&m);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), counters, sizeof(m))) return {};
    return {m.WorkingSetSize, m.PrivateUsage};
#else
    std::ifstream status("/proc/self/status");
    MemoryUse use;
    for (std::string line; std::getline(status, line);) {
        std::istringstream fields(line);
        std::string key;
        std::uint64_t kib = 0;
        fields >> key >> kib;
        if (key == "VmRSS:") use.resident = kib << 10;
        else if (key == "RssAnon:") use.private_bytes = kib << 10;
    }
    return use;
#endif
}

// Seconds since the process started (the title's boot clock starts then too).
inline double seconds_since_start() {
#if defined(_WIN32)
    FILETIME created{}, exited{}, kernel{}, user{}, now{};
    GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
    GetSystemTimeAsFileTime(&now);
    const auto ticks = [](const FILETIME& t) { return (std::uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
    return double(ticks(now) - ticks(created)) / 1e7;
#else
    // /proc/self/stat field 22 is the start time in clock ticks since boot; /proc/uptime the seconds since boot
    std::ifstream stat("/proc/self/stat"), uptime("/proc/uptime");
    std::string text((std::istreambuf_iterator<char>(stat)), std::istreambuf_iterator<char>());
    const std::size_t close = text.rfind(')');  // the command name may hold spaces
    if (close == std::string::npos) return 0;
    std::istringstream fields(text.substr(close + 2));
    std::string field;
    for (int i = 3; i < 22 && fields >> field; ++i) {}
    unsigned long long start_ticks = 0;
    double up = 0;
    if (!(fields >> start_ticks) || !(uptime >> up)) return 0;
    return up - double(start_ticks) / double(sysconf(_SC_CLK_TCK));
#endif
}

// The user's per-application data folder: %LOCALAPPDATA% on Windows (under Wine, the prefix's), natively
// $XDG_DATA_HOME or ~/.local/share. Empty when it cannot be found.
inline std::filesystem::path user_data_dir() {
#if defined(_WIN32)
    wchar_t buffer[MAX_PATH * 2];
    const DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buffer, static_cast<DWORD>(std::size(buffer)));
    if (n > 0 && n < std::size(buffer)) return std::filesystem::path(buffer);
    return {};
#else
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg == '/') return xdg;
    if (const char* home = std::getenv("HOME"); home && *home) return std::filesystem::path(home) / ".local" / "share";
    return {};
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
