// Process-level imports of a mapped executable: its command line and its way out.
//
// `bootytrap --run` calls a mapped EXE's entry point inside the bootytrap process. The EXE's CRT startup asks for its
// arguments and finally calls exit(); both go through the EXE's own import table, so they can be answered here:
//   - argv/argc and the command line are the game's (set by run_entry), not bootytrap's;
//   - exit(), _exit(), quick_exit(), ExitProcess() and abort() from the game end the game's run, not the host:
//     the exit code is recorded, the run is signalled as finished and the calling thread waits for the host to
//     exit;
//   - the game's atexit registrations (_crt_atexit, which MSVC's atexit and static destructors reach; msvcrt's
//     atexit and _onexit) go to a table of the run's own instead of the CRT's process-wide one, which the game
//     shares with bootytrap. exit() runs it newest first, as the CRT does, before the run ends; _exit(), _Exit(),
//     quick_exit(), ExitProcess() and abort() do not. _cexit() runs it and returns, _c_exit() returns. A second
//     thread that calls exit(), _exit(), _Exit() or quick_exit() while the first is leaving waits, as with the
//     CRT's exit lock. Not covered yet: at_quick_exit() handlers (quick_exit() runs none) and the thread-local
//     destructor callback (_register_thread_local_exe_atexit_callback); both still reach the host CRT.
// Covered CRTs: the Universal CRT (api-ms-win-crt-runtime-l1-1-0.dll / ucrtbase.dll, what MSVC links; ucrtbased.dll in Debug) and
// msvcrt.dll (MinGW). Calls made inside host DLLs, not through the game's imports, are not seen here.
// The loader matches imports by exact DLL name, so GetCommandLineA/W and ExitProcess are served under every name a
// title can import them by: kernel32.dll (the classic import libraries), kernelbase.dll, and the API sets that the
// umbrella libraries a GDK title links (OneCore_apiset.lib, mincore.lib) bind them to. The retail package's own DLLs
// import ExitProcess from api-ms-win-core-processthreads-l1-1-0.dll.
#include "os/win32_types.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

#include "core/process_shim.h"
#include "core/shims.h"
#include "core/log.h"
#include "os/clock.h"
#include "os/handle.h"
#include "os/process.h"
#include "os/text.h"

namespace rt::process {
namespace {

std::vector<std::string> g_args;
std::vector<rt::os::wstring> g_wargs;  // the title's wide strings: UTF-16 on both platforms (os/wide.h)
std::vector<char*> g_argv;
std::vector<rt::os::wchar*> g_wargv;
std::string g_cmdline;
rt::os::wstring g_wcmdline;
int g_argc = 0;
char** g_argv_ptr = nullptr;
rt::os::wchar** g_wargv_ptr = nullptr;

std::atomic<bool> g_running{false};
std::atomic<bool> g_exited{false};
std::atomic<int> g_exit_code{0};
HANDLE g_done = nullptr;

rt::os::wstring quote(const rt::os::wstring& a) {
    if (!a.empty() && a.find_first_of(RT_W(" \t\"")) == rt::os::wstring::npos) return a;
    rt::os::wstring out = RT_W("\"");
    size_t slashes = 0;  // CommandLineToArgvW: backslashes are literal unless they precede a quote
    for (rt::os::wchar c : a) {
        if (c == RT_W('\\')) {
            ++slashes;
        } else {
            if (c == RT_W('"')) out.append(slashes + 1, RT_W('\\'));
            slashes = 0;
        }
        out += c;
    }
    return out.append(slashes, RT_W('\\')) + RT_W("\"");  // a trailing run is doubled before the closing quote
}

// The narrow arguments are ANSI code page text, like the CRT's narrow argv; under a UTF-8 activeCodePage CP_ACP is
// UTF-8 anyway. A character the code page has no mapping for becomes the code page's default character (or a
// best-fit one), as in the CRT, instead of failing: std::filesystem::path::string() throws there (RT-84).
std::string narrow(const rt::os::wstring& w) {
    return rt::os::ansi(rt::os::wstring_view(w.c_str()));
}

// `how` and `caller` name the way out in the log (the title's exit(), ExitProcess, ...; its return address).
[[noreturn]] void end_run(int code, const char* how = "the run ended", const void* caller = nullptr) {
    BT_INFO_FIRST(1, "process", "%s with code %d%s%s\n", how, code, caller ? ", called from " : "",
                  caller ? rt::shims::module_offset(reinterpret_cast<std::uint64_t>(caller)).c_str() : "");
    // Read before signalling: once g_done is set, run_entry can return and clear g_running while the host is still
    // finishing the run (main.cpp's "game exited" line and cleanup), which this thread must not cut short.
    const bool running = g_running;
    bool expected = false;
    if (g_exited.compare_exchange_strong(expected, true)) {
        g_exit_code = code;
        if (g_done) rt::os::handle::set_event(g_done);
    }
    // Park until the host's ExitProcess, not ExitThread: Wine < 11.2 can exit 0 if the two race (4a9bc42a).
    if (running) rt::os::sleep_forever();
    // The run is already over: this is game code running during host shutdown (an atexit handler the game
    // registered with the shared CRT calling exit again). Finish the process with the game's exit code; ending
    // just this thread here would make the host's last thread, and so the process, exit with `code` instead.
    // Natively nothing runs the entry point for us (larp does), so this is every exit: the same way out.
    std::fflush(nullptr);
    rt::os::exit_process(static_cast<unsigned>(g_exit_code.load()));
}

// ---- the game's atexit table
// The title's functions, so the title's calling convention (RT_CALLBACK: Win64; natively ms_abi)
using AtexitFn = void(RT_CALLBACK*)();
using OnexitFn = int(RT_CALLBACK*)();
std::mutex g_atexit_lock;
std::vector<AtexitFn> g_atexit;
std::atomic<DWORD> g_exiting_thread{0};

bool register_atexit(AtexitFn fn) {
    std::lock_guard<std::mutex> lock(g_atexit_lock);
    try {
        g_atexit.push_back(fn);
    } catch (const std::bad_alloc&) {
        return false;  // the CRT reports a full table as a failed registration
    }
    return true;
}

// Newest first. A handler registered while the handlers run goes on the end and so runs next, as in the UCRT.
void run_atexit_handlers() {
    for (;;) {
        AtexitFn fn;
        {
            std::lock_guard<std::mutex> lock(g_atexit_lock);
            if (g_atexit.empty()) return;
            fn = g_atexit.back();
            g_atexit.pop_back();
        }
        fn();
    }
}

// UCRT: int _crt_atexit(_PVFV), 0 on success. MSVC's atexit() and the static destructors of an EXE reach it.
int RT_CALLBACK game_crt_atexit(AtexitFn fn) {
    return fn && register_atexit(fn) ? 0 : -1;
}
// msvcrt.dll (MinGW): int atexit(void (*)(void)) and _onexit_t _onexit(_onexit_t).
int RT_CALLBACK game_msvcrt_atexit(AtexitFn fn) { return game_crt_atexit(fn); }
OnexitFn RT_CALLBACK game_onexit(OnexitFn fn) {
    // its int result is ignored, as the CRT ignores it
    return fn && register_atexit(reinterpret_cast<AtexitFn>(fn)) ? fn : nullptr;
}

// ---- the way out
// The CRT's exit lock, which exit(), _exit(), _Exit() and quick_exit() all take: the first thread to leave owns it
// and ends the run; any other thread that tries to leave waits forever. The owner may leave again from a handler
// (undefined in C): that ends the run with the new code and skips the remaining handlers.
bool take_exit_lock() {
    const DWORD self = rt::os::thread_id();
    DWORD owner = 0;
    if (g_exiting_thread.compare_exchange_strong(owner, self)) return true;
    if (owner != self) {
        rt::os::sleep_forever();
    }
    return false;
}
// exit(): the game's handlers and static destructors, then the end of the run.
void RT_CALLBACK game_exit(int code) {
    if (take_exit_lock()) run_atexit_handlers();
    end_run(code, "the title called exit()", _ReturnAddress());
}
// _exit(), _Exit(), quick_exit(): the end of the run without the atexit handlers.
void RT_CALLBACK game_quick_exit(int code) {
    take_exit_lock();
    end_run(code, "the title called _exit()/quick_exit()", _ReturnAddress());
}
// _cexit() runs the handlers and flushes the streams, then returns; _c_exit() only returns.
void RT_CALLBACK game_cexit() {
    run_atexit_handlers();
    std::fflush(nullptr);
}
void RT_CALLBACK game_c_exit() {}
void __stdcall game_exit_process(UINT code) {
    end_run(static_cast<int>(code), "the title called ExitProcess", _ReturnAddress());
}
void RT_CALLBACK game_abort() {
    BT_INFO("process", "the game called abort()\n");
    // The game's signal() import is not shimmed: its handler goes into the host CRT's process-wide table, which
    // std::signal here reads too. UCRT's abort() raises SIGABRT before it terminates; do the same only when a
    // handler is installed, because raising it with the default action would terminate the host process. A handler
    // that exits ends the run itself; one that returns falls through to the CRT's abort code below.
#if defined(_WIN32)  // natively the title's signal() is larp's CRT's, a table std::signal here does not read
    const auto previous = std::signal(SIGABRT, SIG_DFL);
    if (previous != SIG_ERR) {
        std::signal(SIGABRT, previous);
        if (previous != SIG_DFL && previous != SIG_IGN) std::raise(SIGABRT);
    }
#endif
    end_run(3, "the title called abort()", _ReturnAddress());  // the CRT's abort exit code
}

// ---- arguments
int* RT_CALLBACK game_p_argc() { return &g_argc; }
char*** RT_CALLBACK game_p_argv() { return &g_argv_ptr; }
rt::os::wchar*** RT_CALLBACK game_p_wargv() { return &g_wargv_ptr; }
int RT_CALLBACK game_configure_argv(int) { return 0; }  // already parsed: run_entry set them
LPSTR __stdcall game_get_command_line_a() { return g_cmdline.data(); }
LPWSTR __stdcall game_get_command_line_w() { return g_wcmdline.data(); }
char** RT_CALLBACK game_p_acmdln_storage() {
    static char* p = nullptr;
    p = g_cmdline.data();
    return &p;
}
rt::os::wchar** RT_CALLBACK game_p_wcmdln_storage() {
    static rt::os::wchar* p = nullptr;
    p = g_wcmdline.data();
    return &p;
}

// What the UCRT's _get_narrow/_get_wide_winmain_command_line return, and the CRT's WinMain startup passes as
// lpCmdLine: the command line after the program name and the blanks that follow it. The program name ends at the
// first character up to ' ' outside quotes, the UCRT's own scan. The comparison is unsigned, so a non-ASCII byte of
// the narrow line is part of the name; a DBCS trail byte is never '"' or a blank, so it needs no lead-byte step.
template <typename C>
C* after_program_name(C* p) {
    using U = std::make_unsigned_t<C>;
    bool quoted = false;
    while (U(*p) > U(' ') || (*p && quoted)) {
        if (*p == C('"')) quoted = !quoted;
        ++p;
    }
    while (*p && U(*p) <= U(' ')) ++p;
    return p;
}
char* RT_CALLBACK game_get_narrow_winmain_command_line() { return after_program_name(g_cmdline.data()); }
rt::os::wchar* RT_CALLBACK game_get_wide_winmain_command_line() { return after_program_name(g_wcmdline.data()); }

// The host CRT's environment tables, read when the game asks (RT-136). _environ and _wenviron are not stable: the host
// CRT builds the wide table only when a wide environment function first runs (a host started through main() has
// none until then), and _putenv/_wputenv reallocate both, so a pointer taken in set_command_line would be null or
// dangling by the time a wide-character startup calls __wgetmainargs. A lookup of a name no one sets makes the CRT
// create the table if it does not exist yet (from the other table or the OS block) without changing it.
// Like the msvcrt.dll original, the returned table is the CRT's own and is only valid until the next _putenv: a CRT
// startup reads it once, before the game has other threads, and a host that edits its environment concurrently with
// a game's startup is not covered.
#if defined(_WIN32)
char** current_environment() {
    if (!_environ) {
        size_t size = 0;
        (void)getenv_s(&size, nullptr, 0, "BOOTYTRAP_RT_ENV_INIT");
    }
    return _environ;
}
wchar_t** current_wide_environment() {
    if (!_wenviron) {
        size_t size = 0;
        (void)_wgetenv_s(&size, nullptr, 0, L"BOOTYTRAP_RT_ENV_INIT");
    }
    return _wenviron;
}
#else
// Natively the title's CRT is larp's, which reads the process environment: the same table, and a wide copy of it made
// once (UTF-16, as the title reads it).
char** current_environment() { return environ; }
rt::os::wchar** current_wide_environment() {
    static const std::vector<rt::os::wstring> strings = [] {
        std::vector<rt::os::wstring> out;
        for (char** e = environ; e && *e; ++e) out.push_back(rt::os::wide(*e));
        return out;
    }();
    static std::vector<rt::os::wchar*> table = [] {
        std::vector<rt::os::wchar*> out;
        for (const rt::os::wstring& entry : strings) out.push_back(const_cast<rt::os::wchar*>(entry.c_str()));
        out.push_back(nullptr);
        return out;
    }();
    return table.data();
}
#endif

// msvcrt.dll: int __getmainargs(int* argc, char*** argv, char*** env, int expand, void* startinfo)
int RT_CALLBACK game_getmainargs(int* argc, char*** argv, char*** env, int, void*) {
    *argc = g_argc;
    *argv = g_argv_ptr;
    if (env) *env = current_environment();
    return 0;
}
int RT_CALLBACK game_wgetmainargs(int* argc, rt::os::wchar*** argv, rt::os::wchar*** env, int, void*) {
    *argc = g_argc;
    *argv = g_wargv_ptr;
    if (env) *env = current_wide_environment();
    return 0;
}

#if defined(_WIN32)  // under Wine the runtime runs the entry point; natively larp-loader does (runtime/host)
struct EntryCall {
    void* entry;
};

DWORD WINAPI game_thread(void* p) {
    auto* call = static_cast<EntryCall*>(p);
    // An EXE entry point (mainCRTStartup and friends) takes the PEB pointer and returns the process exit code.
    auto entry = reinterpret_cast<DWORD(WINAPI*)(void*)>(call->entry);
    const DWORD code = entry(nullptr);
    end_run(static_cast<int>(code));  // returning from the entry point is an exit too
}
#endif

}  // namespace

void set_command_line(const rt::os::wstring& program, const std::vector<rt::os::wstring>& args) {
    g_wargs.clear();
    g_wargs.push_back(program);
    g_wargs.insert(g_wargs.end(), args.begin(), args.end());
    g_args.clear();
    g_wcmdline.clear();
    for (auto& a : g_wargs) {
        g_args.push_back(narrow(a));
        if (!g_wcmdline.empty()) g_wcmdline += RT_W(' ');
        g_wcmdline += quote(a);
    }
    g_cmdline = narrow(g_wcmdline);
    g_argv.clear();
    g_wargv.clear();
    for (auto& a : g_args) g_argv.push_back(a.data());
    for (auto& a : g_wargs) g_wargv.push_back(a.data());
    g_argv.push_back(nullptr);
    g_wargv.push_back(nullptr);
    g_argc = static_cast<int>(g_args.size());
    g_argv_ptr = g_argv.data();
    g_wargv_ptr = g_wargv.data();
}

#if defined(_WIN32)
int run_entry(void* entry, size_t stack_bytes) {
    {
        std::lock_guard<std::mutex> lock(g_atexit_lock);
        g_atexit.clear();  // a run never sees the handlers of an earlier one
    }
    g_exiting_thread = 0;
    g_exited = false;
    g_exit_code = 0;
    g_done = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!g_done) return -1;
    g_running = true;
    EntryCall call{entry};
    HANDLE thread = CreateThread(nullptr, stack_bytes, game_thread, &call, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (!thread) {
        g_running = false;
        CloseHandle(g_done);
        g_done = nullptr;
        return -1;
    }
    // The run ends when any game thread exits the process (exit/ExitProcess/abort) or the entry point returns.
    HANDLE waits[] = {g_done, thread};
    WaitForMultipleObjects(2, waits, FALSE, INFINITE);
    bool expected = false;
    if (g_exited.compare_exchange_strong(expected, true)) {
        // The entry thread exited without calling end_run (e.g. ExitThread); claim g_exited so no worker thread can
        // touch g_done while we close it, and preserve the thread's exit code.
        DWORD thread_code = 0;
        if (GetExitCodeThread(thread, &thread_code)) g_exit_code = static_cast<int>(thread_code);
    } else {
        // Another thread already won g_exited and is publishing g_exit_code + SetEvent(g_done); wait until it finishes
        // so we never close g_done or return before g_exit_code is published.
        WaitForSingleObject(g_done, INFINITE);
    }
    CloseHandle(thread);
    CloseHandle(g_done);
    g_done = nullptr;
    g_running = false;
    return g_exit_code.load();
}
#endif

void exit_run(int code) { end_run(code, "the runtime ended the run", _ReturnAddress()); }

}  // namespace rt::process

namespace {
using namespace rt::process;
#define UCRT(dll) \
    {dll, "exit", reinterpret_cast<void*>(&game_exit)}, {dll, "_exit", reinterpret_cast<void*>(&game_quick_exit)}, \
    {dll, "_Exit", reinterpret_cast<void*>(&game_quick_exit)}, \
    {dll, "quick_exit", reinterpret_cast<void*>(&game_quick_exit)}, \
    {dll, "_crt_atexit", reinterpret_cast<void*>(&game_crt_atexit)}, \
    {dll, "_cexit", reinterpret_cast<void*>(&game_cexit)}, {dll, "_c_exit", reinterpret_cast<void*>(&game_c_exit)}, \
    {dll, "abort", reinterpret_cast<void*>(&game_abort)}, {dll, "__p___argc", reinterpret_cast<void*>(&game_p_argc)}, \
    {dll, "__p___argv", reinterpret_cast<void*>(&game_p_argv)}, \
    {dll, "__p___wargv", reinterpret_cast<void*>(&game_p_wargv)}, \
    {dll, "_configure_narrow_argv", reinterpret_cast<void*>(&game_configure_argv)}, \
    {dll, "_configure_wide_argv", reinterpret_cast<void*>(&game_configure_argv)}, \
    {dll, "__p__acmdln", reinterpret_cast<void*>(&game_p_acmdln_storage)}, \
    {dll, "__p__wcmdln", reinterpret_cast<void*>(&game_p_wcmdln_storage)}, \
    {dll, "_get_narrow_winmain_command_line", reinterpret_cast<void*>(&game_get_narrow_winmain_command_line)}, \
    {dll, "_get_wide_winmain_command_line", reinterpret_cast<void*>(&game_get_wide_winmain_command_line)}
#define EXIT_PROCESS(dll) {dll, "ExitProcess", reinterpret_cast<void*>(&game_exit_process)}
#define COMMAND_LINE(dll) \
    {dll, "GetCommandLineA", reinterpret_cast<void*>(&game_get_command_line_a)}, \
    {dll, "GetCommandLineW", reinterpret_cast<void*>(&game_get_command_line_w)}
}  // namespace

SHIM_TABLE(process,
    UCRT("api-ms-win-crt-runtime-l1-1-0.dll"),
    UCRT("ucrtbase.dll"),
    UCRT("ucrtbased.dll"),  // the Debug UCRT: a Debug build of the stand-in game (run_tiny_game) links it
    {"msvcrt.dll", "exit", reinterpret_cast<void*>(&game_exit)},
    {"msvcrt.dll", "_exit", reinterpret_cast<void*>(&game_quick_exit)},
    {"msvcrt.dll", "atexit", reinterpret_cast<void*>(&game_msvcrt_atexit)},
    {"msvcrt.dll", "_onexit", reinterpret_cast<void*>(&game_onexit)},
    {"msvcrt.dll", "_cexit", reinterpret_cast<void*>(&game_cexit)},
    {"msvcrt.dll", "_c_exit", reinterpret_cast<void*>(&game_c_exit)},
    {"msvcrt.dll", "abort", reinterpret_cast<void*>(&game_abort)},
    {"msvcrt.dll", "__getmainargs", reinterpret_cast<void*>(&game_getmainargs)},
    {"msvcrt.dll", "__wgetmainargs", reinterpret_cast<void*>(&game_wgetmainargs)},
    EXIT_PROCESS("kernel32.dll"),
    EXIT_PROCESS("kernelbase.dll"),
    EXIT_PROCESS("api-ms-win-core-processthreads-l1-1-0.dll"),
    COMMAND_LINE("kernel32.dll"),
    COMMAND_LINE("kernelbase.dll"),
    COMMAND_LINE("api-ms-win-core-processenvironment-l1-1-0.dll"),
);
