// Opt-in startup trace: bootytrap --trace FILE.
//
// One JSON object per line, flushed per event so the file survives a crash. Off by default; every entry point is a
// single relaxed load when it is off. Events:
//   {"seq":1,"t":0.000,"kind":"trace_open"}
//   {"seq":2,"t":0.001,"kind":"tls_index0","owner":"bootytrap.exe","moved_to":4}   (first executable mapped, once)
//   {"seq":3,"t":0.001,"kind":"map","module":"a.dll","base":"0x...","size":"0x2000","relocated":false}
//   {"seq":4,"t":0.002,"kind":"tls_callback","module":"a.dll","at":"a.dll+0x1200","reason":1}
//   {"seq":5,"t":0.002,"kind":"dllmain","module":"a.dll","result":1}
//   {"seq":6,"t":0.010,"kind":"unimplemented_call","import":"x.dll!Foo","caller":"a.dll+0x3f10"}   (first call only)
//   {"seq":7,"t":0.011,"kind":"debug_string","text":"..."}
//   {"seq":8,"t":0.020,"kind":"exception","code":"0xc0000005","at":"a.dll+0x4a00","access":"read","address":"0x0",
//        "stack":["a.dll+0x4a00","a.dll+0x2210"]}
//   {"seq":9,"t":0.030,"kind":"exit","code":0}
//
// The exception handler is vectored, logs and returns EXCEPTION_CONTINUE_SEARCH: it never changes what the process
// does (except BOOTYTRAP_SKIP_INT3, below).
// OutputDebugStringA/W raise DBG_PRINTEXCEPTION_C / DBG_PRINTEXCEPTION_WIDE_C when no debugger is attached, so the
// same handler records their text without a shim.
//
// The file can quote whatever the game prints: it stays on the player's machine (AGENTS.md, "No game data").
#pragma once

#include <windows.h>
#include <tlhelp32.h>
#include <set>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "core/shims.h"
#include "core/switches.h"

namespace rt::startup_trace {

namespace detail {
inline std::atomic<bool> on{false};
// Intentionally immortal: vectored exception handlers or late teardown paths can still run after normal statics would
// have been destroyed.
inline std::mutex& mutex() {
    static auto* m = new std::mutex;
    return *m;
}
inline FILE* file = nullptr;
inline unsigned long long seq = 0;
inline std::chrono::steady_clock::time_point start;
inline void* veh = nullptr;
inline thread_local bool in_handler = false;
// With nothing to handle it, OutputDebugStringW's DBG_PRINTEXCEPTION_WIDE_C falls back to OutputDebugStringA on its
// own ANSI copy (ExceptionInformation[3]), a second, lossy exception for the same text. Every debug string on the
// thread resets this, so only the exception right after the wide one, with that same pointer, is skipped.
inline thread_local ULONG_PTR wide_fallback = 0;

inline void append_escaped(std::string& out, const char* s, size_t n) {
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out += hex[c >> 4];
                    out += hex[c & 15];
                } else {
                    out += static_cast<char>(c);  // UTF-8 passes through
                }
        }
    }
}
}  // namespace detail

inline bool enabled() noexcept { return detail::on.load(std::memory_order_acquire); }

// A JSON string literal, quotes included.
inline std::string quote(const std::string& s) {
    std::string out = "\"";
    detail::append_escaped(out, s.data(), s.size());
    out += '"';
    return out;
}

inline std::string hex(uint64_t v) {
    char b[24];
    std::snprintf(b, sizeof b, "0x%llx", static_cast<unsigned long long>(v));
    return b;
}

// "module+0xRVA" for a mapped image or a host module, else the bare address.
inline std::string where(uint64_t address) { return shims::module_offset(address); }

// `fields` is the rest of the object, already JSON: `"module":"a.dll","result":1`. Empty is allowed.
inline void event(const char* kind, const std::string& fields = {}) {
    if (!enabled()) return;
    const std::lock_guard lock(detail::mutex());
    if (!detail::file) return;
    const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - detail::start).count();
    std::fprintf(detail::file, "{\"seq\":%llu,\"t\":%.6f,\"kind\":\"%s\"%s%s}\n", ++detail::seq, t, kind,
                 fields.empty() ? "" : ",", fields.c_str());
    std::fflush(detail::file);
}

namespace detail {
constexpr DWORD kDbgPrint = 0x40010006;      // DBG_PRINTEXCEPTION_C
constexpr DWORD kDbgPrintWide = 0x4001000A;  // DBG_PRINTEXCEPTION_WIDE_C
constexpr DWORD kCppException = 0xE06D7363;  // MSVC throw: logged with its address, never its payload
constexpr int kMaxFrames = 16;

inline std::string stack_from(const CONTEXT& start_context) {
    CONTEXT c = start_context;
    std::string out = "[";
    for (int i = 0; i < kMaxFrames && c.Rip; ++i) {
        if (i) out += ',';
        out += quote(where(c.Rip));
        DWORD64 image_base = 0;
        PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(c.Rip, &image_base, nullptr);
        if (!fn) {  // a leaf function: the return address is at [rsp]
            if (!c.Rsp || IsBadReadPtr(reinterpret_cast<void*>(c.Rsp), 8)) break;
            c.Rip = *reinterpret_cast<DWORD64*>(c.Rsp);
            c.Rsp += 8;
            continue;
        }
        void* handler_data = nullptr;
        DWORD64 frame = 0;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, c.Rip, fn, &c, &handler_data, &frame, nullptr);
    }
    return out + "]";
}

// An exception raised in Unix code (a host library under Wine: the Vulkan driver, a layer; glibc's abort arrives as
// 0x80000101) has no PE frames to unwind. Logs the words of the stack from rsp that point into executable Unix
// mappings (Z:\proc\self\maps) as file+offset, for addr2line: sp601 aborted in "realloc(): invalid old size" with
// the RenderDoc layer loaded and nothing else to go on.
inline void log_native_stack(uint64_t rsp) {
    struct Map { uint64_t start, end, offset; std::string path; };
    std::vector<Map> maps;
    if (FILE* m = std::fopen("Z:\\proc\\self\\maps", "rb")) {
        char line[1024];
        while (std::fgets(line, sizeof(line), m)) {
            unsigned long long start = 0, end = 0, offset = 0;
            char perms[8] = {};
            int path_at = 0;
            if (std::sscanf(line, "%llx-%llx %7s %llx %*s %*s %n", &start, &end, perms, &offset, &path_at) < 4) continue;
            if (perms[2] != 'x' || !path_at || line[path_at] != '/') continue;
            std::string path(line + path_at);
            while (!path.empty() && (path.back() == '\n' || path.back() == ' ')) path.pop_back();
            maps.push_back({start, end, offset, path});
        }
        std::fclose(m);
    }
    std::string frames = "[";
    int found = 0;
    for (uint64_t at = rsp & ~7ull; found < 64 && at < (rsp & ~7ull) + 0x10000; at += 0x1000 - (at & 0xfff)) {
        uint64_t words[512];
        SIZE_T got = 0;
        const SIZE_T want = 0x1000 - (at & 0xfff);
        if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(at), words, want, &got) || !got) break;
        for (SIZE_T i = 0; i < got / 8 && found < 64; ++i)
            for (const Map& m : maps)
                if (words[i] >= m.start && words[i] < m.end) {
                    const std::size_t slash = m.path.rfind('/');
                    frames += std::string(found++ ? "," : "") +
                              quote(m.path.substr(slash + 1) + "+" + hex(words[i] - m.start + m.offset));
                    break;
                }
    }
    event("native_stack", "\"maps\":" + std::to_string(maps.size()) + ",\"frames\":" + frames + "]");
}

inline std::string utf8_from_wide(const wchar_t* w, int len) {
    const int bytes = len > 0 ? WideCharToMultiByte(CP_UTF8, 0, w, len, nullptr, 0, nullptr, nullptr) : 0;
    std::string s(bytes > 0 ? bytes : 0, '\0');
    if (bytes > 0) WideCharToMultiByte(CP_UTF8, 0, w, len, s.data(), bytes, nullptr, nullptr);
    return s;
}

// OutputDebugStringA text is in the ANSI code page, not UTF-8: convert it, or a byte such as 0xE9 would land in the
// file as is and break the JSON lines for a strict UTF-8 reader.
inline std::string utf8_from_ansi(const char* a, int len) {
    const int chars = len > 0 ? MultiByteToWideChar(CP_ACP, 0, a, len, nullptr, 0) : 0;
    if (chars <= 0) return {};
    std::wstring w(static_cast<size_t>(chars), L'\0');
    MultiByteToWideChar(CP_ACP, 0, a, len, w.data(), chars);
    return utf8_from_wide(w.data(), chars);
}

inline std::string debug_text(const EXCEPTION_RECORD& r) {
    // Parameters: [0] length in characters including the terminator, [1] the string.
    if (r.NumberParameters < 2 || !r.ExceptionInformation[1]) return {};
    const size_t n = static_cast<size_t>(r.ExceptionInformation[0]);
    if (r.ExceptionCode == kDbgPrintWide) {
        const auto* w = reinterpret_cast<const wchar_t*>(r.ExceptionInformation[1]);
        return utf8_from_wide(w, static_cast<int>(n ? n - 1 : wcslen(w)));
    }
    const auto* a = reinterpret_cast<const char*>(r.ExceptionInformation[1]);
    return utf8_from_ansi(a, static_cast<int>(n ? n - 1 : strlen(a)));
}

// One "thread" event per other thread of this process: its id and stack, read while it is suspended.
inline void log_all_threads() {
    const DWORD self = GetCurrentThreadId();
    const DWORD pid = GetCurrentProcessId();
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    THREADENTRY32 entry{};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Thread32First(snap, &entry); more; more = Thread32Next(snap, &entry)) {
        if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == self) continue;
        HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                              entry.th32ThreadID);
        if (!t) continue;
        if (SuspendThread(t) != static_cast<DWORD>(-1)) {
            CONTEXT c{};
            c.ContextFlags = CONTEXT_FULL;
            std::string stack = GetThreadContext(t, &c) ? stack_from(c) : std::string("[]");
            ResumeThread(t);
            event("thread", "\"id\":" + std::to_string(entry.th32ThreadID) + ",\"stack\":" + stack);
        }
        CloseHandle(t);
    }
    CloseHandle(snap);
}

inline void log_exception(const EXCEPTION_POINTERS& info) {
    const EXCEPTION_RECORD& r = *info.ExceptionRecord;
    try {
        if (r.ExceptionCode == kDbgPrint || r.ExceptionCode == kDbgPrintWide) {
            const ULONG_PTR fallback = wide_fallback;
            const bool wide = r.ExceptionCode == kDbgPrintWide;
            wide_fallback = wide && r.NumberParameters >= 4 ? r.ExceptionInformation[3] : 0;
            if (!wide && fallback && r.NumberParameters >= 2 && r.ExceptionInformation[1] == fallback) return;
            std::string text = debug_text(r);
            while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
            event("debug_string", "\"text\":" + quote(text));
        } else {
            std::string f = "\"code\":" + quote(hex(r.ExceptionCode)) +
                            ",\"at\":" + quote(where(reinterpret_cast<uint64_t>(r.ExceptionAddress)));
            if (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r.NumberParameters >= 2) {
                const auto op = r.ExceptionInformation[0];
                f += ",\"access\":" + quote(op == 0 ? "read" : op == 1 ? "write" : "execute") +
                     ",\"address\":" + quote(hex(r.ExceptionInformation[1]));
                // What the faulting address is: committed or not, its protection now and at allocation, the kind of
                // memory (image, mapped view, private) and the allocation it belongs to.
                MEMORY_BASIC_INFORMATION m{};
                if (VirtualQuery(reinterpret_cast<const void*>(r.ExceptionInformation[1]), &m, sizeof(m)))
                    f += ",\"memory\":" + quote("state=" + hex(m.State) + " protect=" + hex(m.Protect) + " type=" +
                                                 hex(m.Type) + " base=" + hex(reinterpret_cast<uint64_t>(m.BaseAddress)) +
                                                 " size=" + hex(m.RegionSize) + " allocation=" +
                                                 hex(reinterpret_cast<uint64_t>(m.AllocationBase)) +
                                                 " allocation_protect=" + hex(m.AllocationProtect));
                // A call through a null or bad pointer leaves no frame to unwind from; the return address is the
                // word at RSP, which names the call site.
                if (op == 8 && info.ContextRecord) {
                    uint64_t ret = 0;
                    SIZE_T got = 0;
                    if (ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(info.ContextRecord->Rsp),
                                          &ret, sizeof(ret), &got) && got == sizeof(ret)) {
                        f += ",\"return_to\":" + quote(where(ret));
                    }
                }
            }
            if (r.ExceptionCode == kCppException) f += ",\"cpp\":true";
            if (info.ContextRecord) {
                const CONTEXT& c = *info.ContextRecord;
                f += ",\"regs\":" + quote("rax=" + hex(c.Rax) + " rbx=" + hex(c.Rbx) + " rcx=" + hex(c.Rcx) +
                                          " rdx=" + hex(c.Rdx) + " rsi=" + hex(c.Rsi) + " rdi=" + hex(c.Rdi) +
                                          " rbp=" + hex(c.Rbp) + " r8=" + hex(c.R8) + " r9=" + hex(c.R9) +
                                          " r10=" + hex(c.R10) + " r11=" + hex(c.R11) + " r12=" + hex(c.R12) +
                                          " r13=" + hex(c.R13) + " r14=" + hex(c.R14) + " r15=" + hex(c.R15) +
                                          " rsp=" + hex(c.Rsp));
                // A null-pointer read or write (address under 64 KiB): what each register points to, 256 bytes from
                // it, so the object whose field was null is in the record (sp256-sp262: a model's +0x10)
                if (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r.NumberParameters >= 2 &&
                    r.ExceptionInformation[0] != 8 && r.ExceptionInformation[1] < 0x10000) {
                    const std::pair<const char*, DWORD64> regs[] = {
                        {"rax", c.Rax}, {"rbx", c.Rbx}, {"rcx", c.Rcx}, {"rdx", c.Rdx}, {"rsi", c.Rsi},
                        {"rdi", c.Rdi}, {"rbp", c.Rbp}, {"r8", c.R8},   {"r9", c.R9},   {"r10", c.R10},
                        {"r11", c.R11}, {"r12", c.R12}, {"r13", c.R13}, {"r14", c.R14}, {"r15", c.R15}};
                    for (const auto& [name, value] : regs) {
                        MEMORY_BASIC_INFORMATION m{};
                        if (value < 0x10000 || !VirtualQuery(reinterpret_cast<const void*>(value), &m, sizeof(m)) ||
                            m.State != MEM_COMMIT || (m.Protect & (PAGE_NOACCESS | PAGE_GUARD)) || !m.Protect)
                            continue;
                        std::uint8_t bytes[256];
                        SIZE_T got = 0;
                        if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(value), bytes,
                                               sizeof(bytes), &got) || !got)
                            continue;
                        std::string words;
                        for (SIZE_T i = 0; i + 8 <= got; i += 8) {
                            std::uint64_t w = 0;
                            std::memcpy(&w, bytes + i, 8);
                            if (!words.empty()) words += " ";
                            words += hex(w);
                        }
                        event("pointee", "\"reg\":" + quote(name) + ",\"value\":" + quote(hex(value)) +
                                             ",\"memory\":" + quote("type=" + hex(m.Type) + " protect=" +
                                                                    hex(m.Protect) + " base=" +
                                                                    hex(reinterpret_cast<uint64_t>(m.AllocationBase))) +
                                             ",\"words\":" + quote(words));
                    }
                }
            }
            if (info.ContextRecord) f += ",\"stack\":" + stack_from(*info.ContextRecord);
            event("exception", f);
            if (info.ContextRecord && where(reinterpret_cast<uint64_t>(r.ExceptionAddress)).rfind("0x", 0) == 0)
                log_native_stack(info.ContextRecord->Rsp);
            // A write to address 0 is how the title's watchdog stops the process when a thread stops making progress
            // (RVA 0x2215c35). The faulting thread's stack names only the watchdog, so log every other thread's.
            if (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r.NumberParameters >= 2 &&
                r.ExceptionInformation[0] == 1 && r.ExceptionInformation[1] == 0) {
                log_all_threads();
                // The retail watchdog (1.0.2.1: the store at RVA 0x2215c35) scans 64 records of 0x48 bytes at RVA
                // 0x6844a20: a word, a count at +4 and up to 8 QPC start times at +8. Log the busy ones.
                const auto at = reinterpret_cast<std::uint64_t>(r.ExceptionAddress);
                if (where(at).find("+0x2215c35") != std::string::npos) {
                    const auto* table = reinterpret_cast<const std::uint8_t*>(at - 0x2215c35 + 0x6844a20);
                    LARGE_INTEGER now{}, freq{};
                    QueryPerformanceCounter(&now);
                    QueryPerformanceFrequency(&freq);
                    for (int i = 0; i < 64; ++i) {
                        std::uint8_t rec[0x48];
                        SIZE_T got = 0;
                        if (!ReadProcessMemory(GetCurrentProcess(), table + i * 0x48, rec, sizeof(rec), &got) ||
                            got != sizeof(rec))
                            break;
                        std::uint32_t word = 0, count = 0;
                        std::memcpy(&word, rec, 4);
                        std::memcpy(&count, rec + 4, 4);
                        if (!count) continue;
                        std::string ages;
                        for (std::uint32_t k = 0; k < count && k < 8; ++k) {
                            std::int64_t ts = 0;
                            std::memcpy(&ts, rec + 8 + k * 8, 8);
                            if (!ages.empty()) ages += ",";
                            ages += ts ? std::to_string((now.QuadPart - ts) * 1000 / freq.QuadPart) : "0";
                        }
                        event("watchdog", "\"record\":" + std::to_string(i) + ",\"word\":" + quote(hex(word)) +
                                              ",\"count\":" + std::to_string(count) + ",\"age_ms\":[" + ages + "]");
                    }
                }
            }
        }
    } catch (...) {
        // Out of memory while formatting: drop the event rather than disturb the process.
    }
}

// BOOTYTRAP_SKIP_INT3 (diagnostic, with --trace): an int3 in guest code is logged once per address and stepped over,
// so a boot can be followed past the title's soft asserts (an int3 followed by code that carries on). Off by default:
// a console title never reaches one in a correct run, so each skipped address is a finding, not a fix.
inline bool skip_int3(EXCEPTION_POINTERS* info) {
    static const bool skip = bootytrap::sw::get(bootytrap::sw::SKIP_INT3);
    if (!skip || info->ExceptionRecord->ExceptionCode != EXCEPTION_BREAKPOINT || !info->ContextRecord) return false;
    const auto* at = static_cast<const unsigned char*>(info->ExceptionRecord->ExceptionAddress);
    if (!at || *at != 0xCC || info->ContextRecord->Rip != reinterpret_cast<DWORD64>(at)) return false;
    static std::mutex m;
    static std::set<const void*> seen;
    bool first = false;
    {
        const std::lock_guard lock(m);
        first = seen.insert(at).second;
    }
    if (first) event("int3_skipped", "\"at\":" + quote(where(reinterpret_cast<uint64_t>(at))));
    info->ContextRecord->Rip += 1;
    return true;
}

inline LONG CALLBACK handler(EXCEPTION_POINTERS* info) {
    if (!enabled() || in_handler || !info || !info->ExceptionRecord) return EXCEPTION_CONTINUE_SEARCH;
    if (skip_int3(info)) return EXCEPTION_CONTINUE_EXECUTION;
    in_handler = true;
#ifdef _MSC_VER
    // Under /EHsc, catch(...) does not catch SEH faults (e.g. a bad DBG_PRINTEXCEPTION_C pointer or corrupt unwind).
    // Keep the __try frame free of C++ destructors so in_handler is always reset and the exception still propagates.
    __try {
        log_exception(*info);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
#else
    struct Reset {
        ~Reset() { in_handler = false; }
    } reset;
    log_exception(*info);
#endif
    in_handler = false;
    return EXCEPTION_CONTINUE_SEARCH;
}
}  // namespace detail

inline void close();

// Creates the trace file and installs the exception handler. The file must not exist yet ("x" mode): the trace is
// opened before the loader reads anything, so overwriting would let `--trace` destroy an input, such as the image
// itself. Returns false if the file exists or cannot be created; `error`, when given, receives the errno.
inline bool open(const wchar_t* path, int* error = nullptr) {
    {
        const std::lock_guard lock(detail::mutex());
        if (detail::file) return true;
        const errno_t e = _wfopen_s(&detail::file, path, L"wxb");
        if (e != 0 || !detail::file) {
            detail::file = nullptr;
            if (error) *error = e ? e : EINVAL;
            return false;
        }
        detail::start = std::chrono::steady_clock::now();
        detail::seq = 0;
        static const int atexit_registered = std::atexit(&close);
        (void)atexit_registered;
    }
    detail::veh = AddVectoredExceptionHandler(1, &detail::handler);
    detail::on.store(true, std::memory_order_release);
    event("trace_open", "\"pid\":" + std::to_string(GetCurrentProcessId()));
    return true;
}

// Removes the handler and closes the file (tests and process exit via atexit).
inline void close() {
    detail::on.store(false, std::memory_order_release);
    if (detail::veh) RemoveVectoredExceptionHandler(detail::veh);
    detail::veh = nullptr;
    const std::lock_guard lock(detail::mutex());
    if (detail::file) std::fclose(detail::file);
    detail::file = nullptr;
}

}  // namespace rt::startup_trace
