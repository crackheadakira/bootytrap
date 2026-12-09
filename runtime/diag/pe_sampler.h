#pragma once

// PE stack sampler (BOOTYTRAP_PE_SAMPLE_HZ=N; run-game.sh PROFILE=1 sets it): N times a second every thread is
// suspended and unwound over the .pdata of the module each frame is in, the game's own image included (this loader
// maps it, so no profiler finds it). A thread whose last sample sat in a wait syscall is sampled only every
// kWaitStride-th tick, with that weight, so blocked time keeps its share at a fraction of the cost (sp123: CPU-time
// filtering through GetThreadTimes cost 35 us a thread under Wine and missed most threads at 10 ms resolution). Samply records the same run from the Linux side but
// cannot cross from Wine's Unix stack back into the PE code that called it; these stacks are that half.
// tools/profile_merge.py adds them, and the frame markers, to samply's profile.
//
// While a thread is suspended nothing here allocates, logs or takes a lock the thread might hold: the unwind looks up
// functions in tables cached beforehand (RtlLookupFunctionEntry can take the loader or function-table lock) and
// RtlVirtualUnwind reads only the stack, checked against the thread's stack bounds.
//
// Written to <BOOTYTRAP_CAPTURE_DIR>\profile\: pe-samples.bin (per sample: u32 tid, u32 depth, i64 QPC,
// u64 weight in ticks, then depth u64 return addresses, leaf first), threads.tsv, modules.tsv,
// frames.tsv (frame, QPC at its present) and clock.tsv (the QPC frequency, then one line per sync).
// samply's sample times are CLOCK_MONOTONIC ms, which Wine's QPC is not (MONOTONIC_RAW or the TSC: they drift apart by
// up to a second a day). Every 5 s the sampler maps a small executable file named bootytrap-sync-<QPC before>-<QPC
// after>.bin from /tmp: samply records the mapping with its own time, and the merge pairs the two.

#if !defined(_WIN32)
// Natively there is no sampler yet (step 8 of docs/native_linux.md: signals or perf instead of suspending threads):
// the two calls the runtime makes are no-ops.
#include <cstdint>

namespace bootytrap::pe_sampler {
inline void note_frame(std::uint64_t) {}
inline void start() {}
}  // namespace bootytrap::pe_sampler
#else
#include <windows.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/log.h"
#include "core/overlay_stats.h"
#include "core/pe_loader.h"
#include "core/prof.h"
#include "core/run_report.h"
#include "core/switches.h"

namespace bootytrap::pe_sampler {

constexpr int kMaxFrames = 96;
constexpr unsigned kWaitStride = 16;

inline int rate() {
    static const int hz = int(std::min<std::uint64_t>(sw::get(sw::PE_SAMPLE_HZ), INT_MAX));
    return hz;
}

// Present-time frame marks, drained by the sampler thread
struct Frames {
    std::mutex mutex;
    std::vector<std::pair<std::uint64_t, std::int64_t>> pending;
};

inline Frames& frames() {
    static Frames f;
    return f;
}

inline void note_frame(std::uint64_t frame) {
    if (!rate()) return;
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    Frames& f = frames();
    std::lock_guard lock(f.mutex);
    if (f.pending.size() < 65536) f.pending.push_back({frame, now.QuadPart});
}

struct Module {
    std::uint64_t base = 0, end = 0;
    const RUNTIME_FUNCTION* table = nullptr;
    std::uint32_t count = 0;
};

class Sampler {
public:
    void run() {
        const std::string dir = run_report::capture_dir();
        if (dir.empty()) {
            BT_WARN("pe sampler", "BOOTYTRAP_PE_SAMPLE_HZ set but no BOOTYTRAP_CAPTURE_DIR: not sampling\n");
            return;
        }
        CreateDirectoryA(dir.c_str(), nullptr);
        out_dir_ = dir + bootytrap::log::kSeparator + "profile";
        CreateDirectoryA(out_dir_.c_str(), nullptr);
        samples_ = open("pe-samples.bin", "wb");
        threads_ = open("threads.tsv", "w");
        modules_ = open("modules.tsv", "w");
        frames_ = open("frames.tsv", "w");
        clock_ = open("clock.tsv", "w");
        if (!samples_ || !threads_ || !modules_ || !frames_ || !clock_) {
            BT_WARN("pe sampler", "cannot write to %s: not sampling\n", out_dir_.c_str());
            return;
        }
        static char buffer[1 << 20];
        std::setvbuf(samples_, buffer, _IOFBF, sizeof(buffer));
        LARGE_INTEGER frequency{};
        QueryPerformanceFrequency(&frequency);
        std::fprintf(clock_, "frequency\t%lld\n", (long long)frequency.QuadPart);
        self_ = GetCurrentThreadId();
        resolve_waits();
        const int hz = rate();
        BT_INFO("pe sampler", "%d Hz into %s\n", hz, out_dir_.c_str());
        LARGE_INTEGER next{}, tick_length{};
        QueryPerformanceCounter(&next);
        tick_length.QuadPart = frequency.QuadPart / hz;
        std::int64_t last_modules = 0, last_threads = 0, last_clock = 0, last_sync = 0;
        static auto& samples_taken = stats::named("pe_sampler.samples");
        static auto& ticks = stats::named("pe_sampler.ticks");
        for (;;) {
            next.QuadPart += tick_length.QuadPart;
            LARGE_INTEGER now{};
            QueryPerformanceCounter(&now);
            if (next.QuadPart > now.QuadPart) {
                const auto wait_ms = (next.QuadPart - now.QuadPart) * 1000 / frequency.QuadPart;
                Sleep(DWORD(wait_ms));
            } else if (now.QuadPart - next.QuadPart > frequency.QuadPart) {
                next = now;  // fell behind by over a second: do not try to catch up
            }
            QueryPerformanceCounter(&now);
            BT_SECTION("pe sampler tick");
            ticks.fetch_add(1, std::memory_order_relaxed);
            if (now.QuadPart - last_modules > frequency.QuadPart) {
                last_modules = now.QuadPart;
                refresh_modules();
            }
            if (now.QuadPart - last_threads > frequency.QuadPart / 10) {
                last_threads = now.QuadPart;
                refresh_threads();
            }
            if (now.QuadPart - last_clock > frequency.QuadPart) {
                if (now.QuadPart - last_sync > 5 * frequency.QuadPart) {
                    last_sync = now.QuadPart;
                    write_clock();
                }
                last_clock = now.QuadPart;
                drain_frames();
                std::fflush(samples_);
                std::fflush(threads_);
                std::fflush(modules_);
            }
            ++tick_;
            for (Thread& t : threads_list_) {
                // Waiting at its last sample: only every kWaitStride-th tick, staggered by thread
                const std::uint64_t weight = t.waiting ? kWaitStride : 1;
                if (t.waiting && (tick_ + t.id) % kWaitStride) continue;
                std::uint64_t pcs[kMaxFrames];
                LARGE_INTEGER when{};
                const int depth = unwind(t, pcs, when);
                if (depth <= 0) continue;
                t.waiting = in_wait(pcs[0]);
                const std::uint32_t head[2] = {t.id, std::uint32_t(depth)};
                std::fwrite(head, sizeof(head), 1, samples_);
                std::fwrite(&when.QuadPart, sizeof(when.QuadPart), 1, samples_);
                std::fwrite(&weight, sizeof(weight), 1, samples_);
                std::fwrite(pcs, sizeof(pcs[0]), std::size_t(depth), samples_);
                samples_taken.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

private:
    struct Thread {
        DWORD id = 0;
        HANDLE handle = nullptr;
        std::uint64_t stack_low = 0, stack_high = 0;
        bool waiting = false;
        bool seen = false;
    };

    // The leaf of a thread blocked in one of these syscalls is inside its ntdll/win32u stub (the stub's few bytes)
    void resolve_waits() {
        static const char* const names[] = {"NtWaitForSingleObject", "NtWaitForMultipleObjects", "NtDelayExecution",
                                            "NtRemoveIoCompletion", "NtRemoveIoCompletionEx", "NtWaitForAlertByThreadId",
                                            "NtWaitForKeyedEvent", "NtSignalAndWaitForSingleObject",
                                            "NtWaitForWorkViaWorkerFactory", "NtReplyWaitReceivePort"};
        if (const HMODULE ntdll = GetModuleHandleW(L"ntdll.dll"))
            for (const char* n : names)
                if (const auto p = reinterpret_cast<std::uint64_t>(GetProcAddress(ntdll, n))) waits_.push_back(p);
        if (const HMODULE win32u = GetModuleHandleW(L"win32u.dll"))
            if (const auto p = reinterpret_cast<std::uint64_t>(GetProcAddress(win32u, "NtUserMsgWaitForMultipleObjectsEx")))
                waits_.push_back(p);
    }

    bool in_wait(std::uint64_t pc) const {
        for (const std::uint64_t w : waits_)
            if (pc >= w && pc < w + 0x20) return true;
        return false;
    }

    std::FILE* open(const char* name, const char* mode) {
        return std::fopen((out_dir_ + bootytrap::log::kSeparator + name).c_str(), mode);
    }

    // A file mapping samply records with its clock, named after ours (see the top of this file)
    void write_clock() {
        static unsigned n = 0;
        wchar_t path[96];
        swprintf(path, 96, L"Z:\\tmp\\bootytrap-sync-%u-%lu.tmp", n++, GetCurrentProcessId());
        const HANDLE file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE | GENERIC_EXECUTE, 0, nullptr, CREATE_ALWAYS,
                                        FILE_ATTRIBUTE_TEMPORARY, nullptr);
        if (file == INVALID_HANDLE_VALUE) return;
        static const char page[4096] = {};
        DWORD written = 0;
        WriteFile(file, page, sizeof(page), &written, nullptr);
        CloseHandle(file);
        LARGE_INTEGER before{}, after{};
        wchar_t named[160];
        QueryPerformanceCounter(&before);
        // The name holds the time it is mapped at: renamed first, so the mapping's path carries it
        swprintf(named, 160, L"Z:\\tmp\\bootytrap-sync-%lld.bin", (long long)before.QuadPart);
        if (!MoveFileExW(path, named, MOVEFILE_REPLACE_EXISTING)) {
            DeleteFileW(path);
            return;
        }
        const HANDLE f = CreateFileW(named, GENERIC_READ | GENERIC_EXECUTE, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                                     OPEN_EXISTING, 0, nullptr);
        if (f != INVALID_HANDLE_VALUE) {
            const HANDLE map = CreateFileMappingW(f, nullptr, PAGE_EXECUTE_READ, 0, 0, nullptr);
            if (map) {
                QueryPerformanceCounter(&before);
                void* view = MapViewOfFile(map, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, 0);
                QueryPerformanceCounter(&after);
                if (view) UnmapViewOfFile(view);
                CloseHandle(map);
                if (view)
                    std::fprintf(clock_, "sync\t%ls\t%lld\t%lld\n", named, (long long)before.QuadPart,
                                 (long long)after.QuadPart);
            }
            CloseHandle(f);
        }
        DeleteFileW(named);
        std::fflush(clock_);
    }

    void drain_frames() {
        std::vector<std::pair<std::uint64_t, std::int64_t>> taken;
        {
            Frames& f = frames();
            std::lock_guard lock(f.mutex);
            taken.swap(f.pending);
        }
        for (const auto& [frame, qpc] : taken) std::fprintf(frames_, "%llu\t%lld\n", (unsigned long long)frame, (long long)qpc);
        std::fflush(frames_);
    }

    // The exception directory of an image in memory; false when it has none
    static bool image_table(const std::uint8_t* base, std::uint32_t size, Module& m) {
        __try {
            const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
            if (dos->e_magic != IMAGE_DOS_SIGNATURE || std::uint32_t(dos->e_lfanew) + sizeof(IMAGE_NT_HEADERS64) > size)
                return false;
            const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
            if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC ||
                nt->OptionalHeader.NumberOfRvaAndSizes <= IMAGE_DIRECTORY_ENTRY_EXCEPTION)
                return false;
            const IMAGE_DATA_DIRECTORY dir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXCEPTION];
            if (!dir.VirtualAddress || !dir.Size || std::uint64_t(dir.VirtualAddress) + dir.Size > size) return false;
            m.base = reinterpret_cast<std::uint64_t>(base);
            m.end = m.base + size;
            m.table = reinterpret_cast<const RUNTIME_FUNCTION*>(base + dir.VirtualAddress);
            m.count = dir.Size / sizeof(RUNTIME_FUNCTION);
            return m.count != 0;
        } __except (EXCEPTION_EXECUTE_HANDLER) {
            return false;
        }
    }

    void add_module(const std::string& name, const std::string& path, std::uint8_t* base, std::uint32_t size,
                    std::vector<Module>& into) {
        Module m;
        const bool unwindable = image_table(base, size, m);
        const std::uint64_t b = reinterpret_cast<std::uint64_t>(base);
        if (known_modules_.insert(b).second)
            std::fprintf(modules_, "%llx\t%x\t%s\t%s\t%s\n", (unsigned long long)b, size, name.c_str(), path.c_str(),
                         unwindable ? "pdata" : "no-pdata");
        if (unwindable) into.push_back(m);
    }

    // Between ticks, with no thread suspended
    void refresh_modules() {
        std::vector<Module> next;
        {
            std::lock_guard lock(rt::mapped_images_mutex());
            for (const rt::MappedImage& i : rt::mapped_images()) add_module(i.name, i.path, i.base, i.size, next);
        }
        const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
        if (snap != INVALID_HANDLE_VALUE) {
            MODULEENTRY32W me{sizeof(me)};
            for (BOOL ok = Module32FirstW(snap, &me); ok; ok = Module32NextW(snap, &me)) {
                char name[260], path[520];
                WideCharToMultiByte(CP_UTF8, 0, me.szModule, -1, name, sizeof(name), nullptr, nullptr);
                WideCharToMultiByte(CP_UTF8, 0, me.szExePath, -1, path, sizeof(path), nullptr, nullptr);
                add_module(name, path, me.modBaseAddr, me.modBaseSize, next);
            }
            CloseHandle(snap);
        }
        std::sort(next.begin(), next.end(), [](const Module& a, const Module& b) { return a.base < b.base; });
        next.erase(std::unique(next.begin(), next.end(), [](const Module& a, const Module& b) { return a.base == b.base; }),
                   next.end());
        modules_list_.swap(next);
        std::fflush(modules_);
    }

    void refresh_threads() {
        const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if (snap == INVALID_HANDLE_VALUE) return;
        for (Thread& t : threads_list_) t.seen = false;
        THREADENTRY32 te{sizeof(te)};
        const DWORD pid = GetCurrentProcessId();
        for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
            if (te.th32OwnerProcessID != pid || te.th32ThreadID == self_) continue;
            auto it = std::find_if(threads_list_.begin(), threads_list_.end(),
                                   [&](const Thread& t) { return t.id == te.th32ThreadID; });
            if (it != threads_list_.end()) {
                it->seen = true;
                continue;
            }
            const HANDLE h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
                                        te.th32ThreadID);
            if (!h) continue;
            Thread t;
            t.id = te.th32ThreadID;
            t.handle = h;
            t.seen = true;
            stack_bounds(t);
            threads_list_.push_back(t);
            write_thread_name(t);
        }
        CloseHandle(snap);
        for (auto it = threads_list_.begin(); it != threads_list_.end();) {
            if (it->seen) {
                ++it;
                continue;
            }
            CloseHandle(it->handle);
            it = threads_list_.erase(it);
        }
    }

    void write_thread_name(const Thread& t) {
        PWSTR description = nullptr;
        char name[256] = "";
        if (SUCCEEDED(GetThreadDescription(t.handle, &description)) && description) {
            WideCharToMultiByte(CP_UTF8, 0, description, -1, name, sizeof(name), nullptr, nullptr);
            LocalFree(description);
        }
        std::fprintf(threads_, "%lu\t%s\n", t.id, name);
        std::fflush(threads_);
    }

    // The thread's stack range from its TEB (NT_TIB StackBase, and DeallocationStack as the lowest address)
    static void stack_bounds(Thread& t) {
        struct BasicInformation {  // THREAD_BASIC_INFORMATION (ThreadBasicInformation, class 0)
            LONG exit_status;
            PVOID TebBaseAddress;
            HANDLE process, thread;
            ULONG_PTR affinity;
            LONG priority, base_priority;
        } info{};
        using Query = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
        static const auto query = reinterpret_cast<Query>(
            GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationThread"));
        if (!query || query(t.handle, 0, &info, sizeof(info), nullptr) != 0 || !info.TebBaseAddress) return;
        __try {
            const auto* tib = reinterpret_cast<const NT_TIB*>(info.TebBaseAddress);
            t.stack_high = reinterpret_cast<std::uint64_t>(tib->StackBase);
            const std::uint64_t deallocation =
                *reinterpret_cast<const std::uint64_t*>(static_cast<const std::uint8_t*>(info.TebBaseAddress) + 0x1478);
            t.stack_low = deallocation ? deallocation : reinterpret_cast<std::uint64_t>(tib->StackLimit);
        } __except (EXCEPTION_EXECUTE_HANDLER) {
            t.stack_low = t.stack_high = 0;
        }
    }

    const RUNTIME_FUNCTION* lookup(std::uint64_t pc, std::uint64_t& image) const {
        auto it = std::upper_bound(modules_list_.begin(), modules_list_.end(), pc,
                                   [](std::uint64_t v, const Module& m) { return v < m.base; });
        if (it == modules_list_.begin()) return nullptr;
        const Module& m = *--it;
        if (pc >= m.end) return nullptr;
        image = m.base;
        const std::uint32_t rva = std::uint32_t(pc - m.base);
        std::uint32_t lo = 0, hi = m.count;
        while (lo < hi) {
            const std::uint32_t mid = (lo + hi) / 2;
            const RUNTIME_FUNCTION& f = m.table[mid];
            if (rva < f.BeginAddress) hi = mid;
            else if (rva >= f.EndAddress) lo = mid + 1;
            else return &f;
        }
        return reinterpret_cast<const RUNTIME_FUNCTION*>(1);  // in a module, no entry: a leaf
    }

    bool in_module(std::uint64_t pc) const {
        std::uint64_t image = 0;
        return lookup(pc, image) != nullptr;
    }

    // Suspends, unwinds into pcs, resumes. No allocation, logging or lock in between.
    int unwind(const Thread& t, std::uint64_t (&pcs)[kMaxFrames], LARGE_INTEGER& when) {
        if (SuspendThread(t.handle) == DWORD(-1)) return 0;
        QueryPerformanceCounter(&when);
        int depth = 0;
        CONTEXT c{};
        c.ContextFlags = CONTEXT_FULL;
        if (GetThreadContext(t.handle, &c)) depth = walk(t, c, pcs);
        ResumeThread(t.handle);
        return depth;
    }

    // The unwind proper, guarded: a stack that is not what its unwind data says ends the walk, not the process
    int walk(const Thread& t, CONTEXT& c, std::uint64_t (&pcs)[kMaxFrames]) const {
        int depth = 0;
        __try {
            const bool bounded = t.stack_high > t.stack_low;
            for (; depth < kMaxFrames && c.Rip; ) {
                pcs[depth++] = c.Rip;
                if (bounded && (c.Rsp < t.stack_low || c.Rsp + 8 > t.stack_high)) break;
                std::uint64_t image = 0;
                const RUNTIME_FUNCTION* fn = lookup(c.Rip, image);
                if (!fn) break;  // not in a known image: no way to unwind further
                if (fn == reinterpret_cast<const RUNTIME_FUNCTION*>(1)) {  // a leaf: the return address is at RSP
                    c.Rip = *reinterpret_cast<const std::uint64_t*>(c.Rsp);
                    c.Rsp += 8;
                    continue;
                }
                void* handler_data = nullptr;
                DWORD64 establisher = 0;
                const std::uint64_t rsp = c.Rsp;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, c.Rip, const_cast<PRUNTIME_FUNCTION>(fn), &c, &handler_data,
                                 &establisher, nullptr);
                if (c.Rsp <= rsp) break;  // no progress: a broken frame
            }
        } __except (EXCEPTION_EXECUTE_HANDLER) {
        }
        return depth;
    }

    std::string out_dir_;
    std::FILE* samples_ = nullptr;
    std::FILE* threads_ = nullptr;
    std::FILE* modules_ = nullptr;
    std::FILE* frames_ = nullptr;
    std::FILE* clock_ = nullptr;
    DWORD self_ = 0;
    std::vector<Module> modules_list_;
    std::unordered_set<std::uint64_t> known_modules_;
    std::vector<Thread> threads_list_;
    std::vector<std::uint64_t> waits_;
    std::uint64_t tick_ = 0;
};

inline DWORD WINAPI thread_main(void*) {
    static Sampler sampler;
    sampler.run();
    return 0;
}

// From main(): starts the sampler when BOOTYTRAP_PE_SAMPLE_HZ is set
inline void start() {
    if (rate() > 0) CloseHandle(CreateThread(nullptr, 0, thread_main, nullptr, 0, nullptr));
}

}  // namespace bootytrap::pe_sampler
#endif  // _WIN32
