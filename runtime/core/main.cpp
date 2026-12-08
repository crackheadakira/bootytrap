// bootytrap: native runtime for the Xbox Series build.
//
//   bootytrap --dry-run <image> [--game-dir DIR] [--overlay DIR]
//       Maps the image and its bundled modules, applies relocations, binds every import, installs static TLS for
//       this thread and prints a report. No code from the mapped images
//       runs. TLS needs the runtime's own bootytrap_tls_host.dll, which reserves the module TLS index; system DLLs are
//       loaded to resolve host imports, as before.
//
//   bootytrap --init <image> [--game-dir DIR] [--overlay DIR]
//       The same mapping, then each loaded DLL's TLS callbacks and DllMain(DLL_PROCESS_ATTACH) are run.
//
//   bootytrap --run <exe> [--game-dir DIR] [--overlay DIR] [--trace-d3d12] [--trace FILE] [-- game arguments...]
//       The same, then the EXE's own TLS callbacks and its entry point, on a game thread. The game's argv and
//       command line are <exe name> plus the arguments after "--"; exit/ExitProcess from the game end the run
//       (core/process.cpp). bootytrap prints the binding report first and returns the game's exit code.
//
// --game-dir is also where a title's GAME: paths read from; anything it writes or deletes goes to the overlay
// (--overlay, default <game-dir>/overlay) so the package is never modified (platform/file_system.cpp).
#include <windows.h>
#include <climits>
#include <cstdint>

#include <cstdio>
#include <cstring>
#include <intrin.h>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <initializer_list>
#include <algorithm>
#include <map>
#include <typeinfo>
#include <atomic>
#include <unordered_map>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include "core/base_reservation.h"
#include "core/code_hooks.h"
#include "diag/copy_heaps.h"
#include "diag/bvh_probe.h"
#include "diag/file_watch.h"
#include "diag/wait_census.h"
#include "core/window_close.h"
#include "diag/copy_ledger.h"
#include "diag/pool_access.h"
#include "memory/stream_pager.h"
#include "memory/pool_roles.h"
#include "memory/pool_writes.h"
#include "platform/gameinput.h"
#include "platform/pad_output.h"
#include "platform/rpf_replace.h"
#include "core/game_patches.h"
#include "core/mods.h"
#include "core/pe_loader.h"
#include "d3d12/com/d3d12_trace.h"
#include "diag/diag_log.h"
#include "platform/file_system.h"
#include "core/process_shim.h"
#include "core/shims.h"
#include "diag/startup_trace.h"
#ifdef BOOTYTRAP_VULKAN_DEVICE
#include "d3d12/com/d3d12_com.h"
#include "d3d12/xs/d3d12_xs_device.h"
#endif

namespace {

const char* binding_name(rt::Binding b) {
    switch (b) {
        case rt::Binding::Shim: return "shim";
        case rt::Binding::Host: return "host";
        case rt::Binding::Module: return "module";
        default: return "UNIMPLEMENTED";
    }
}

// Module TLS index 0 for the game's executable (rt::reserve_tls_index0), from the CRT's initializer table: .CRT$XCT
// runs after the C runtime is set up and before every C++ dynamic initializer of bootytrap (.CRT$XCU), so before any of
// bootytrap's code can have started a thread. The frames above it (wmainCRTStartup, __scrt_common_main_seh, _initterm)
// hold no TLS slot address. The result is read again where an image is run.
void __cdecl reserve_tls_index0_at_start() { rt::reserve_tls_index0(); }
#pragma section(".CRT$XCT", read)
extern "C" __declspec(allocate(".CRT$XCT")) void(__cdecl* const bootytrap_reserve_tls_index0)() =
    reserve_tls_index0_at_start;
#pragma comment(linker, "/INCLUDE:bootytrap_reserve_tls_index0")

int usage() {
    std::fprintf(stderr,
                 "usage: bootytrap --dry-run <image> [--game-dir DIR] [--overlay DIR] [--mods DIR] [--archetype-lookup RVA[,ARG]] [--view-mode-getter RVA] [--trace FILE]\n"
                 "       bootytrap --init <image> [--game-dir DIR] [--overlay DIR] [--mods DIR] [--archetype-lookup RVA[,ARG]] [--view-mode-getter RVA] [--trace-d3d12] [--trace FILE]\n"
                 "       bootytrap --run <exe> [--game-dir DIR] [--overlay DIR] [--mods DIR] [--archetype-lookup RVA[,ARG]] [--view-mode-getter RVA] [--trace-d3d12] [--trace FILE] [-- game arguments...]\n");
    return 2;
}

}  // namespace


// Xbox titles may hook XMemAlloc through an exported table, __XMemAllocationHooks__ ({alloc, free, ...}; the retail
// executable exports it at RVA 0x6844380). The console's D3D12 takes a shader-visible descriptor heap's memory from
// XMemAlloc, and the title uses its hook to place the heap at an address of its own (registered per thread right
// before CreateDescriptorHeap, matched by allocator id 0x80 in attribute bits 16..23, object type 4 in bits 0..13 and
// the size), then checks that GetCPUDescriptorHandleForHeapStart returns that address. ASSUMPTION: the remaining
// attribute bits the console's D3D12 sets are unknown and passed as 0; the hook reads only these.
#ifdef BOOTYTRAP_VULKAN_DEVICE
namespace {
using TitleXMemAlloc = void*(__stdcall*)(SIZE_T, unsigned long long);
TitleXMemAlloc g_title_xmem_alloc = nullptr;

void* place_descriptor_heap(std::size_t bytes) {
    constexpr unsigned long long kD3dHeapAttributes = (0x80ull << 16) | 4;
    void* const p = g_title_xmem_alloc(bytes, kD3dHeapAttributes);
    static int logged = 0;
    if (logged < 8) {
        ++logged;
        BT_INFO("d3d12", "shader-visible descriptor heap of %zu bytes placed by the title's XMemAlloc "
                     "hook at %p\n", bytes, p);
    }
    return p;
}
}  // namespace
#endif

// CLZERO (0F 01 FC) is an AMD instruction (the console's Zen 2 has it); the retail executable zeroes memory with it in
// eleven places (1.0.2.1: RVA 0x4c81c97 and ten in the memset at 0x4e8aa70..0x4e8abb4). On a CPU without it (CPUID
// 0x80000008 EBX bit 0) each one raises STATUS_ILLEGAL_INSTRUCTION; this handler does what the instruction does --
// zero the 64-byte line RAX points into -- and steps over it.
LONG CALLBACK emulate_clzero(EXCEPTION_POINTERS* info) {
    if (!info || !info->ExceptionRecord || !info->ContextRecord ||
        info->ExceptionRecord->ExceptionCode != STATUS_ILLEGAL_INSTRUCTION)
        return EXCEPTION_CONTINUE_SEARCH;
    CONTEXT& c = *info->ContextRecord;
    const auto* ip = reinterpret_cast<const unsigned char*>(c.Rip);
    if (ip[0] != 0x0f || ip[1] != 0x01 || ip[2] != 0xfc) return EXCEPTION_CONTINUE_SEARCH;
    std::memset(reinterpret_cast<void*>(c.Rax & ~std::uint64_t{63}), 0, 64);
    c.Rip += 3;
    return EXCEPTION_CONTINUE_EXECUTION;
}

void install_clzero_emulation() {
    int regs[4] = {};
    __cpuid(regs, static_cast<int>(0x80000000));
    if (static_cast<unsigned>(regs[0]) >= 0x80000008u) {
        __cpuid(regs, static_cast<int>(0x80000008));
        if (regs[1] & 1) return;  // the CPU has CLZERO
    }
    AddVectoredExceptionHandler(1, &emulate_clzero);
    BT_INFO("cpu", "this CPU has no CLZERO; the title's CLZERO instructions are emulated");
}

void install_title_heap_placement(const rt::Module& module) {
#ifdef BOOTYTRAP_VULKAN_DEVICE
    const auto it = module.exports.find("__XMemAllocationHooks__");
    if (it == module.exports.end() || !it->second) return;
    auto* const table = static_cast<void* const*>(it->second);
    if (!table[0]) return;
    g_title_xmem_alloc = reinterpret_cast<TitleXMemAlloc>(table[0]);
    rt::d3d12::set_descriptor_heap_placement(&place_descriptor_heap);
    rt::d3d12_xs::set_title_xmem_alloc([](std::size_t size, std::uint64_t attributes) -> void* {
        return g_title_xmem_alloc(size, attributes);
    });
    BT_INFO("d3d12", "%s exports __XMemAllocationHooks__; shader-visible descriptor heaps take their "
                 "memory from its XMemAlloc hook\n", module.name.c_str());
#else
    (void)module;
#endif
}

// DEBUG, uncommitted: BOOTYTRAP_STACKS=60,120,180 prints every thread's unwound stack at those seconds after launch (as
// VIctory's VICTORY_STACKS does). Each thread is unwound while suspended (RtlVirtualUnwind over the registered .pdata
// tables) into fixed arrays; nothing is printed until it is resumed.
#include <tlhelp32.h>
#include "core/log.h"
#include "core/switches.h"

namespace sw = bootytrap::sw;

// Walks `c` into `frames` from `depth` on (at most 32); the frame count. A __try frame, no C++ objects: a thread
// stopped in a Wine syscall or with a corrupt stack gives a context the unwind faults on (sp593: a null read in
// RtlVirtualUnwind took the game down during a stall report), and the walk then stops there.
static int walk_frames(CONTEXT* c, std::uint64_t* frames, int depth) {
    __try {
        for (int f = depth; f < 32 && c->Rip; ++f) {
            frames[depth++] = c->Rip;
            DWORD64 image = 0;
            PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(c->Rip, &image, nullptr);
            if (!fn) {  // a leaf: the return address is at RSP
                c->Rip = *reinterpret_cast<const DWORD64*>(c->Rsp);
                c->Rsp += 8;
                continue;
            }
            void* handler_data = nullptr;
            DWORD64 establisher = 0;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, c->Rip, fn, c, &handler_data, &establisher, nullptr);
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
    }
    return depth;
}

// Unwinds thread `id` while it is suspended into `frames` (at most 32); the frame count.
static int unwind_thread(DWORD id, std::uint64_t* frames) {
    int depth = 0;
    HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, id);
    if (!t) return 0;
    if (SuspendThread(t) != DWORD(-1)) {
        CONTEXT c{};
        c.ContextFlags = CONTEXT_FULL;
        if (GetThreadContext(t, &c)) depth = walk_frames(&c, frames, 0);
        ResumeThread(t);
    }
    CloseHandle(t);
    return depth;
}

static bool in_runtime(std::uint64_t r) { return r >= 0x10000000000ull && r < 0x10100000000ull; }

// " game+X rt+Y Z": a stack's return addresses, the game's and the runtime's relative to their images.
static std::string frame_list(const std::uint64_t* frames, int depth) {
    std::string out;
    char word[32];
    for (int f = 0; f < depth; ++f) {
        const std::uint64_t r = frames[f];
        if (r >= 0x140000000ull && r < 0x14b06d000ull) std::snprintf(word, sizeof(word), " game+%llx", (unsigned long long)(r - 0x140000000ull));
        else if (in_runtime(r)) std::snprintf(word, sizeof(word), " rt+%llx", (unsigned long long)(r - 0x10000000000ull));
        else std::snprintf(word, sizeof(word), " %llx", (unsigned long long)r);
        out += word;
    }
    return out;
}

static void print_stack(const char* tag, DWORD id, const std::uint64_t* frames, int depth) {
    BT_INFO(tag, "tid %lu:%s", id, frame_list(frames, depth).c_str());
}

static int process_threads(DWORD* ids, int max) {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return 0;
    THREADENTRY32 te{sizeof(te)};
    const DWORD self = GetCurrentThreadId(), pid = GetCurrentProcessId();
    int n = 0;
    for (BOOL ok = Thread32First(snap, &te); ok && n < max; ok = Thread32Next(snap, &te))
        if (te.th32OwnerProcessID == pid && te.th32ThreadID != self) ids[n++] = te.th32ThreadID;
    CloseHandle(snap);
    return n;
}

// DEBUG, uncommitted: BOOTYTRAP_STACKS=60,120,180 prints every thread's unwound stack at those seconds after launch (as
// VIctory's VICTORY_STACKS does). Each thread is unwound while suspended (RtlVirtualUnwind over the registered .pdata
// tables) into fixed arrays; nothing is printed until it is resumed.
static DWORD WINAPI debug_stacks(void* list) {
    static DWORD ids[1024];
    static std::uint64_t frames[1024][32];
    static int depth[1024];
    std::string spec = static_cast<const char*>(list);
    const ULONGLONG start = GetTickCount64();
    for (std::size_t at = 0; at < spec.size();) {
        const std::size_t comma = spec.find(',', at);
        const ULONGLONG when = std::strtoull(spec.substr(at, comma - at).c_str(), nullptr, 10) * 1000;
        at = comma == std::string::npos ? spec.size() : comma + 1;
        const ULONGLONG now = GetTickCount64() - start;
        if (when > now) Sleep(DWORD(when - now));
        const int n = process_threads(ids, 1024);
        for (int i = 0; i < n; ++i) depth[i] = unwind_thread(ids[i], frames[i]);
        BT_DEBUG("STACKS", "at %llus: %d threads", (unsigned long long)((GetTickCount64() - start) / 1000), n);
        for (int i = 0; i < n; ++i) print_stack("STACK", ids[i], frames[i], depth[i]);
    }
    return 0;
}

// DEBUG, uncommitted: BOOTYTRAP_HITCH_MS=N. When no frame has been presented for N ms, the presenting thread's stack and
// those of the threads inside the runtime are printed (again at 3N), and the gap's length once the frame comes.
static DWORD WINAPI hitch_watch(void* threshold) {
    static DWORD ids[1024];
    static std::uint64_t frames[1024][32];
    static int depth[1024];
    const std::int64_t limit = std::int64_t(reinterpret_cast<std::uintptr_t>(threshold)) * 1000000;
    std::int64_t hitch_last = 0;  // present_x.last_ns of the frame a hitch started after
    int samples = 0, reports = 0;
    for (;;) {
        Sleep(5);
        std::int64_t last = bootytrap::stats::present_x.last_ns.load(std::memory_order_relaxed);
        // Before the first present the boot is one long wait: sampled every 5 s, at most 12 times (sp50: the first UI
        // came 20-30 s after the last DirectStorage request).
        static int boot_samples = 0;
        if (!last) {
            static std::int64_t boot_sampled = bootytrap::stats::process_start_ns;
            const std::int64_t now = bootytrap::stats::now_ns();
            if (boot_samples >= 12 || now - boot_sampled < 5'000'000'000ll) continue;
            boot_sampled = now;
            ++boot_samples;
            const int n = process_threads(ids, 1024);
            for (int i = 0; i < n; ++i) depth[i] = unwind_thread(ids[i], frames[i]);
            BT_DEBUG("HITCH boot", "%.0f s, no present yet (sample %d)",
                     double(now - bootytrap::stats::process_start_ns) / 1e9, boot_samples);
            for (int i = 0; i < n; ++i) {
                bool runtime = false;
                for (int f = 0; f < depth[i] && !runtime; ++f) runtime = in_runtime(frames[i][f]);
                if (runtime || depth[i]) print_stack(runtime ? "HITCH boot thread" : "HITCH boot game", ids[i], frames[i],
                                                     depth[i]);
            }
            continue;
        }
        const std::int64_t now = bootytrap::stats::now_ns();
        if (hitch_last && last != hitch_last) {
            BT_DEBUG("HITCH end", "frame %llu came %.0f ms after the one before\n",
                         (unsigned long long)bootytrap::stats::present_x.count.load(), double(last - hitch_last) / 1e6);
            hitch_last = 0;
        }
        if (now - last < limit * (samples ? 3 : 1) || reports >= 400) continue;
        if (last != hitch_last) {
            hitch_last = last;
            samples = 0;
        }
        if (samples >= 2) continue;
        ++samples;
        ++reports;
        const DWORD presenter = bootytrap::stats::present_x_thread.load(std::memory_order_relaxed);
        const int n = process_threads(ids, 1024);
        for (int i = 0; i < n; ++i) depth[i] = unwind_thread(ids[i], frames[i]);
        BT_DEBUG("HITCH", "after frame %llu: %.0f ms without a present (sample %d)",
                     (unsigned long long)bootytrap::stats::present_x.count.load(), double(now - last) / 1e6, samples);
        for (int i = 0; i < n; ++i) {
            bool runtime = ids[i] == presenter;
            for (int f = 0; f < depth[i] && !runtime; ++f) runtime = in_runtime(frames[i][f]);
            if (runtime) print_stack(ids[i] == presenter ? "HITCH presenter" : "HITCH thread", ids[i], frames[i], depth[i]);
        }
    }
}

// The freeze watch (BOOTYTRAP_FREEZE_MS, default 30000; 0 turns it off): once frames are being presented, a gap of that
// long writes <BOOTYTRAP_CAPTURE_DIR>\freeze\ (stacks.txt: every thread unwound; state.txt: the runtime's state
// reporters; summary.json) and ends the process with exit code 0x46525A ("FRZ"), so a stuck run never waits for a GPU
// reset (BOOTYTRAP_FREEZE_EXIT=0 keeps it running). Every 60 s it also writes summary.partial.json.
#include "core/run_report.h"
#include "build_id.h"
#include "diag/pe_sampler.h"
#include "memory/readable.h"
static void write_stacks(const std::string& path) {
    static DWORD ids[1024];
    static std::uint64_t frames[1024][32];
    static int depth[1024];
    const DWORD presenter = bootytrap::stats::present_x_thread.load(std::memory_order_relaxed);
    const int n = process_threads(ids, 1024);
    for (int i = 0; i < n; ++i) depth[i] = unwind_thread(ids[i], frames[i]);  // all suspended and resumed first
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return;
    std::fprintf(f, "%d threads; game = game_scarlett_master.exe RVA, rt = bootytrap.exe RVA (tools/symbolize.py)\n", n);
    for (int i = 0; i < n; ++i)
        std::fprintf(f, "tid %lu%s:%s\n", ids[i], ids[i] == presenter ? " (presenter)" : "",
                     frame_list(frames[i], depth[i]).c_str());
    std::fclose(f);
}

static const bool g_stacks_writer_set = (bootytrap::run_report::stacks_writer = &write_stacks, true);

static DWORD WINAPI write_freeze_state(void* reason) {
    bootytrap::run_report::write_package("freeze", static_cast<const char*>(reason));
    return 0;
}

static DWORD WINAPI freeze_watch(void*) {
    const std::int64_t limit = std::int64_t(std::min<std::uint64_t>(sw::get(sw::FREEZE_MS), INT_MAX)) * 1000000;
    const bool exit_on_freeze = sw::get(sw::FREEZE_EXIT);
    std::int64_t partial = bootytrap::stats::now_ns(), frozen_after = 0;
    for (;;) {
        Sleep(100);
        const std::int64_t now = bootytrap::stats::now_ns();
        if (now - partial >= 60'000'000'000ll) {
            partial = now;
            bootytrap::run_report::write_partial_summary();
        }
        const std::int64_t last = bootytrap::stats::present_x.last_ns.load(std::memory_order_relaxed);
        if (!limit || !last || last == frozen_after || now - last < limit) continue;
        // Pipeline compiles a held batch waits for (VulkanQueue::execute) are progress: the frames stop until they finish
        if (const std::int64_t compiled = bootytrap::stats::compile_last_event_ns.load(std::memory_order_relaxed);
            now - compiled < limit) {
            static std::int64_t told_for = 0;
            if (told_for != last) {
                told_for = last;
                BT_INFO("freeze", "no present for %.1f s, but pipelines are compiling (last start or finish %.1f s ago): "
                        "waiting\n", double(now - last) / 1e9, double(now - compiled) / 1e9);
            }
            continue;
        }
        // An open F11 capture is progress too: its frames record every step's inputs and run for a long time (sp324);
        // so is a dispatch capture saving and serving its inputs (sp417)
        if (bootytrap::diag::state().capture_end || bootytrap::gpu_markers::dispatch_capture_open.load()) {
            static std::int64_t told_capture = 0;
            if (told_capture != last) {
                told_capture = last;
                BT_INFO("freeze", "no present for %.1f s, but a capture is open: waiting\n", double(now - last) / 1e9);
            }
            continue;
        }
        frozen_after = last;  // one package per freeze
        const std::string base = bootytrap::run_report::capture_dir();
        if (base.empty()) {
            BT_ERROR("freeze", "no present for %.1f s, but no BOOTYTRAP_CAPTURE_DIR to write the package to\n",
                     double(now - last) / 1e9);
            continue;
        }
        CreateDirectoryA(base.c_str(), nullptr);
        const std::string dir = base + "\\freeze";
        CreateDirectoryA(dir.c_str(), nullptr);
        write_stacks(dir + "\\stacks.txt");
        static char reason[160];
        std::snprintf(reason, sizeof(reason), "freeze: no present for %.1f s after frame %llu", double(now - last) / 1e9,
                      (unsigned long long)bootytrap::stats::present_x.count.load());
        // The reporters run on their own thread: one blocked on a stuck lock must not keep the run from ending
        if (HANDLE t = CreateThread(nullptr, 0, write_freeze_state, reason, 0, nullptr)) {
            if (WaitForSingleObject(t, 5000) == WAIT_TIMEOUT)
                BT_ERROR("freeze", "the state reporters did not finish in 5 s; state.txt is incomplete\n");
            CloseHandle(t);
        }
        BT_ERROR("freeze", "%s; package in %s%s\n", reason, dir.c_str(), exit_on_freeze ? "; ending the run" : "");
        if (exit_on_freeze) {
            std::fflush(stdout);
            std::fflush(stderr);
            TerminateProcess(GetCurrentProcess(), 0x46525A);
        }
    }
}

// The title's hang watchdog (FUN_142215a60 in 1.0.2.1) writes to address 0 (`mov dword [0], 0; int3`) on either of two
// checks, which pipeline compiles of many seconds trip here: a thread slot past its time limit (the `je` past that
// check at RVA 0x2215bd6 becomes a `jmp`), and a main-loop heartbeat unchanged for 30 one-second rounds (the `je` at
// RVA 0x2215c70 taken when the count runs out becomes two NOPs). Each only when its bytes are as expected; set
// BOOTYTRAP_HANG_WATCHDOG=1 to keep both.
static void patch_code(std::uint8_t* base, std::uint32_t rva, std::initializer_list<std::uint8_t> expect,
                       std::initializer_list<std::uint8_t> with, const char* what) {
    std::uint8_t* at = base + rva;
    if (!std::equal(expect.begin(), expect.end(), at)) {
        BT_WARN("hang watchdog", "unexpected bytes at RVA 0x%x, %s left as is\n", rva, what);
        return;
    }
    DWORD old = 0;
    if (!VirtualProtect(at, with.size(), PAGE_EXECUTE_READWRITE, &old)) return;
    std::copy(with.begin(), with.end(), at);
    VirtualProtect(at, with.size(), old, &old);
    FlushInstructionCache(GetCurrentProcess(), at, with.size());
    BT_INFO("hang watchdog", "%s disabled (BOOTYTRAP_HANG_WATCHDOG=1 keeps it)\n", what);
}

// DEBUG, uncommitted: BOOTYTRAP_WATCH_IMAGES=1 watches the title's CPU image objects (vtable at RVA 0x6631b10, made by
// FUN_1445594f0 for the texture loader FUN_141335a20): a Release on an object that is no longer one (its first qword
// is not the image vtable: destroyed, or on the allocator's free list) is logged with its stack and the stack of the
// destructor that ended it. Tracks the double release behind the heap asserts at game+0x187fb / 0x538d738.
namespace image_watch {
constexpr std::uint32_t kVtableRva = 0x6631b10;
using DtorFn = void* (*)(void*, int);
using ReleaseFn = std::uint64_t (*)(void*);
std::uintptr_t g_vtable = 0;
DtorFn g_dtor = nullptr;
ReleaseFn g_release = nullptr;
std::mutex g_mutex;
struct Death {
    std::uint64_t frames[24];
    int depth;
    DWORD thread;
};
std::unordered_map<std::uintptr_t, Death> g_deaths;  // object -> who destroyed it last
std::atomic<int> g_reports{0};

void print_frames(const char* tag, const std::uint64_t* frames, int depth) {
    BT_DEBUG("image watch", "%s:%s", tag, frame_list(frames, depth).c_str());
}

void* dtor_hook(void* object, int flags) {
    Death d{};
    d.depth = RtlCaptureStackBackTrace(1, 24, reinterpret_cast<void**>(d.frames), nullptr);
    d.thread = GetCurrentThreadId();
    {
        std::lock_guard lock(g_mutex);
        g_deaths[reinterpret_cast<std::uintptr_t>(object)] = d;
    }
    return g_dtor(object, flags);
}

std::uint64_t release_hook(void* object) {
    const std::uint64_t first = object ? *static_cast<const std::uint64_t*>(object) : 0;
    const std::int32_t refs = object ? *reinterpret_cast<const std::int32_t*>(static_cast<const std::uint8_t*>(object) + 8) : 0;
    if (object && (first != g_vtable || refs <= 0) && g_reports.fetch_add(1) < 16) {
        std::uint64_t frames[24];
        const int depth = RtlCaptureStackBackTrace(1, 24, reinterpret_cast<void**>(frames), nullptr);
        BT_DEBUG("image watch", "Release of %p on thread %lu, which is no longer a live image: first "
                     "qword 0x%llx (image vtable 0x%llx), refcount %d\n", object, GetCurrentThreadId(),
                     (unsigned long long)first, (unsigned long long)g_vtable, refs);
        print_frames("this release", frames, depth);
        std::lock_guard lock(g_mutex);
        if (const auto it = g_deaths.find(reinterpret_cast<std::uintptr_t>(object)); it != g_deaths.end()) {
            BT_DEBUG("image watch", "destroyed before on thread %lu\n", it->second.thread);
            print_frames("destroyed by", it->second.frames, it->second.depth);
        }
    }
    return g_release(object);
}

void install(std::uint8_t* base) {
    if (!base || !sw::get(sw::WATCH_IMAGES)) return;
    auto* vtable = reinterpret_cast<std::uint64_t*>(base + kVtableRva);
    if (vtable[0] != reinterpret_cast<std::uintptr_t>(base) + 0x455a6b0 ||
        vtable[2] != reinterpret_cast<std::uintptr_t>(base) + 0x183930) {
        BT_DEBUG("image watch", "unexpected vtable at RVA 0x%x, not installed\n", kVtableRva);
        return;
    }
    g_vtable = reinterpret_cast<std::uintptr_t>(vtable);
    g_dtor = reinterpret_cast<DtorFn>(vtable[0]);
    g_release = reinterpret_cast<ReleaseFn>(vtable[2]);
    DWORD old = 0;
    if (!VirtualProtect(vtable, 3 * sizeof(std::uint64_t), PAGE_READWRITE, &old)) return;
    vtable[0] = reinterpret_cast<std::uintptr_t>(&dtor_hook);
    vtable[2] = reinterpret_cast<std::uintptr_t>(&release_hook);
    VirtualProtect(vtable, 3 * sizeof(std::uint64_t), old, &old);
    BT_INFO("image watch", "installed on the image vtable at %p\n", static_cast<void*>(vtable));
}
}  // namespace image_watch

// DEBUG, uncommitted: BOOTYTRAP_WRITE_WATCH=<hex base>:<hex size> makes those pages read-only; each write to them is
// single-stepped, and a write that leaves 0x3f8000003f800000 (two 1.0f) in its qword is logged with the instruction,
// the address and the stack. Hunts the writer over the texture objects near 0x84139000 (crash at game+0x13360a3).
namespace write_watch {
std::uintptr_t g_begin = 0, g_end = 0;
std::uintptr_t g_nan_begin = 0, g_nan_end = 0;
constexpr std::uint64_t kPattern = 0x3f8000003f800000ull;
struct Pending {
    std::uintptr_t page = 0, address = 0;
    std::uint64_t rip = 0, before = 0;
    std::uint64_t frames[20];
    int depth = 0;
};
thread_local Pending t_pending;
std::atomic<int> g_reports{0};
std::atomic<std::uint64_t> g_writes{0};

void protect_all() {
    for (std::uintptr_t p = g_begin; p < g_end; p += 4096) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(p), &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT) continue;
        if (mbi.Protect != PAGE_READWRITE) continue;
        DWORD old = 0;
        VirtualProtect(reinterpret_cast<void*>(p), 4096, PAGE_READONLY, &old);
    }
}

LONG CALLBACK handler(EXCEPTION_POINTERS* info) {
    EXCEPTION_RECORD* r = info->ExceptionRecord;
    CONTEXT* c = info->ContextRecord;
    if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2 && r->ExceptionInformation[0] == 1) {
        const std::uintptr_t address = r->ExceptionInformation[1];
        if (address < g_begin || address >= g_end) return EXCEPTION_CONTINUE_SEARCH;
        Pending& p = t_pending;
        p.page = address & ~std::uintptr_t(4095);
        p.address = address;
        p.rip = c->Rip;
        p.depth = 0;
        p.before = *reinterpret_cast<const std::uint64_t*>(address & ~std::uintptr_t(7));
        DWORD old = 0;
        VirtualProtect(reinterpret_cast<void*>(p.page), 4096, PAGE_READWRITE, &old);
        c->EFlags |= 0x100;  // trap after the write
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (r->ExceptionCode == EXCEPTION_SINGLE_STEP && t_pending.page) {
        Pending& p = t_pending;
        ++g_writes;
        const std::uint64_t value = *reinterpret_cast<const std::uint64_t*>(p.address & ~std::uintptr_t(7));
        // Only a vtable pointer (into the image's read-only data, RVA 0x6000000 on) replaced by the pattern.
        const bool was_vtable = p.before >= 0x146000000ull && p.before < 0x14b06d000ull;
        // BOOTYTRAP_WRITE_WATCH_NAN=<hex base>:<hex size>: instead, writes into that range that leave a NaN float in
        // the 16 bytes around them (and the first 8 writes there at all, to name the writer)
        bool nan_hit = false, nan_range = false;
        if (g_nan_end) {
            nan_range = p.address >= g_nan_begin && p.address < g_nan_end;
            const auto* f = reinterpret_cast<const std::uint32_t*>(p.address & ~std::uintptr_t(15));
            for (int k = 0; k < 4 && nan_range; ++k) nan_hit |= (f[k] & 0x7f800000u) == 0x7f800000u && (f[k] & 0x7fffffu);
        }
        static std::atomic<int> plain{0};
        const bool report = g_nan_end ? nan_range && (nan_hit || plain.fetch_add(1) < 8)
                                      : value == kPattern && was_vtable;
        if (report && g_reports.fetch_add(1) < 32) {
            std::uint64_t frames[24];
            CONTEXT copy = *c;
            int depth = 0;
            frames[depth++] = p.rip;
            for (int f = 1; f < 24 && copy.Rip; ++f) {
                DWORD64 image = 0;
                PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(copy.Rip, &image, nullptr);
                if (!fn) {
                    copy.Rip = *reinterpret_cast<const DWORD64*>(copy.Rsp);
                    copy.Rsp += 8;
                } else {
                    void* handler_data = nullptr;
                    DWORD64 establisher = 0;
                    RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, copy.Rip, fn, &copy, &handler_data, &establisher, nullptr);
                }
                if (f > 1 || copy.Rip != p.rip) frames[depth++] = copy.Rip;
            }
            if (g_nan_end) {
                const auto* f = reinterpret_cast<const std::uint32_t*>(p.address & ~std::uintptr_t(15));
                BT_INFO("write watch", "%s write at %p (16 bytes now %08x %08x %08x %08x) by thread %lu:%s",
                        nan_hit ? "NaN" : "a", reinterpret_cast<void*>(p.address), f[0], f[1], f[2], f[3],
                        GetCurrentThreadId(), frame_list(frames, depth).c_str());
            } else {
                BT_INFO("write watch", "vtable 0x%llx overwritten with 0x%llx at %p by thread %lu:%s",
                        (unsigned long long)p.before, (unsigned long long)value, reinterpret_cast<void*>(p.address),
                        GetCurrentThreadId(), frame_list(frames, depth).c_str());
            }
        }
        DWORD old = 0;
        VirtualProtect(reinterpret_cast<void*>(p.page), 4096, PAGE_READONLY, &old);
        p.page = 0;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    return EXCEPTION_CONTINUE_SEARCH;
}

DWORD WINAPI keeper(void*) {
    for (;;) {
        protect_all();
        Sleep(50);
    }
}

void install() {
    if (!sw::is_set(sw::WRITE_WATCH)) return;
    const char* spec = sw::get(sw::WRITE_WATCH).c_str();
    char* colon = nullptr;
    g_begin = std::strtoull(spec, &colon, 16) & ~std::uintptr_t(4095);
    g_end = g_begin + ((colon && *colon == ':') ? std::strtoull(colon + 1, nullptr, 16) : 0x10000);
    if (sw::is_set(sw::WRITE_WATCH_NAN)) {
        const char* nan = sw::get(sw::WRITE_WATCH_NAN).c_str();
        char* c = nullptr;
        g_nan_begin = std::strtoull(nan, &c, 16);
        g_nan_end = g_nan_begin + ((c && *c == ':') ? std::strtoull(c + 1, nullptr, 16) : 0x10);
    }
    AddVectoredExceptionHandler(1, &handler);
    CloseHandle(CreateThread(nullptr, 0, keeper, nullptr, 0, nullptr));
    BT_INFO("write watch", "%p..%p read-only, writes of 0x%llx logged\n",
                 reinterpret_cast<void*>(g_begin), reinterpret_cast<void*>(g_end), (unsigned long long)kPattern);
}
}  // namespace write_watch

// DEBUG, uncommitted: BOOTYTRAP_WATCH_GEN=1 logs each call of the title's procedural texture generator FUN_14550e2d0
// (vtable entry at RVA 0x66314f0), which writes rows of width * 16 bytes (RGBA32F) into mip 0 of the image the loader
// FUN_141335a20 allocated: its own size and mode next to the destination's description, to see what overflows.
namespace gen_watch {
constexpr std::uint32_t kSlotRva = 0x66314f0;
using GenFn = std::uint64_t (*)(void*, void*, void*, void*);
GenFn g_gen = nullptr;
std::atomic<int> g_logged{0};

std::uint64_t gen_hook(void* source, void* desc, void* a3, void* a4) {
    if (g_logged.fetch_add(1) < 64) {
        const auto* s = static_cast<const std::uint8_t*>(source);
        const auto* d = static_cast<const std::uint8_t*>(desc);
        std::uint32_t width = 0, height = 0, extra = 0, format = 0;
        std::uint64_t mode_ptr = 0;
        std::memcpy(&mode_ptr, s + 0x30, 8);
        std::memcpy(&width, s + 0x38, 4);
        std::memcpy(&height, s + 0x3c, 4);
        std::memcpy(&extra, s + 0x40, 4);
        std::memcpy(&format, d, 4);
        std::uint16_t mips = 0;
        std::memcpy(&mips, d + 10, 2);
        std::uint64_t entries = 0;
        std::memcpy(&entries, d + 0x10, 8);
        std::uint32_t mw = 0, mh = 0;
        std::uint64_t pitch = 0, size = 0, data = 0;
        if (entries) {
            const auto* e = reinterpret_cast<const std::uint8_t*>(entries);
            std::memcpy(&mw, e, 4);
            std::memcpy(&mh, e + 4, 4);
            std::memcpy(&pitch, e + 8, 8);
            std::memcpy(&size, e + 0x10, 8);
            std::memcpy(&data, e + 0x18, 8);
        }
        BT_DEBUG("gen watch", "source %p %ux%u mode %p extra %u -> desc format 0x%x mips %u mip0 %ux%u "
                     "pitch %llu size %llu data 0x%llx; rows*width*16 = %llu%s\n", source, width, height,
                     reinterpret_cast<void*>(mode_ptr), extra, format, mips, mw, mh, (unsigned long long)pitch,
                     (unsigned long long)size, (unsigned long long)data,
                     (unsigned long long)height * width * 16,
                     std::uint64_t(height) * width * 16 > size ? "  <- MORE THAN THE BUFFER" : "");
    }
    return g_gen(source, desc, a3, a4);
}

void install(std::uint8_t* base) {
    if (!base || !sw::get(sw::WATCH_GEN)) return;
    auto* slot = reinterpret_cast<std::uint64_t*>(base + kSlotRva);
    if (*slot != reinterpret_cast<std::uintptr_t>(base) + 0x550e2d0) {
        BT_DEBUG("gen watch", "unexpected entry at RVA 0x%x, not installed\n", kSlotRva);
        return;
    }
    g_gen = reinterpret_cast<GenFn>(*slot);
    DWORD old = 0;
    if (!VirtualProtect(slot, 8, PAGE_READWRITE, &old)) return;
    *slot = reinterpret_cast<std::uintptr_t>(&gen_hook);
    VirtualProtect(slot, 8, old, &old);
    BT_DEBUG("gen watch", "installed\n");
}
}  // namespace gen_watch

// DEBUG, uncommitted: BOOTYTRAP_WATCH_LOADER=1 redirects the direct call of the texture loader FUN_141335a20 at RVA
// 0x18641f through a logging hook: the texture object, the object at +0x58 whose vtable[1] gives the format the
// loader allocates its image with (game format 0x0a has no size: the generator then overflows), and that vtable.
namespace loader_watch {
using LoaderFn = std::uint64_t (*)(void*);
LoaderFn g_loader = nullptr;
std::atomic<int> g_logged{0};

const char* where(std::uint64_t a) {
    if (a >= 0x140000000ull && a < 0x14b06d000ull) return "game";
    if (a >= 0x10000000000ull && a < 0x10100000000ull) return "runtime";
    return "other";
}

std::uint64_t loader_hook(void* texture) {
    if (texture && g_logged.fetch_add(1) < 48) {
        const auto* t = static_cast<const std::uint64_t*>(texture);
        const std::uint64_t vt = t[0], sub = t[0x58 / 8];
        std::uint64_t sub_vt = 0, slot1 = 0, words[4] = {};
        if (sub) {
            const auto* o = reinterpret_cast<const std::uint64_t*>(sub);
            sub_vt = o[0];
            std::memcpy(words, o, sizeof(words));
            if (sub_vt) slot1 = reinterpret_cast<const std::uint64_t*>(sub_vt)[1];
        }
        // The texture manager the loader asks (+0x28 -> +0x10): its vtable and the slots +0xb0 / +0xb8 it calls.
        std::uint64_t mgr = 0, mgr_vt = 0, b0 = 0, b8 = 0, field10 = t[0x50 / 8];
        if (t[0x28 / 8]) mgr = reinterpret_cast<const std::uint64_t*>(t[0x28 / 8])[0x10 / 8];
        if (mgr) {
            mgr_vt = reinterpret_cast<const std::uint64_t*>(mgr)[0];
            b0 = reinterpret_cast<const std::uint64_t*>(mgr_vt)[0xb0 / 8];
            b8 = reinterpret_cast<const std::uint64_t*>(mgr_vt)[0xb8 / 8];
        }
        BT_DEBUG("loader watch", "manager %p vtable 0x%llx, +0xb0 0x%llx, +0xb8 0x%llx; texture +0x50 "
                     "0x%llx, +0x58 format word 0x%llx\n", reinterpret_cast<void*>(mgr), (unsigned long long)mgr_vt,
                     (unsigned long long)b0, (unsigned long long)b8, (unsigned long long)field10,
                     (unsigned long long)words[1]);
        BT_DEBUG("loader watch", "texture %p vtable 0x%llx (%s); +0x58 %p vtable 0x%llx (%s), vtable[1] "
                     "0x%llx (%s); +0x58 words %llx %llx %llx %llx\n", texture, (unsigned long long)vt, where(vt),
                     reinterpret_cast<void*>(sub), (unsigned long long)sub_vt, where(sub_vt), (unsigned long long)slot1,
                     where(slot1), (unsigned long long)words[0], (unsigned long long)words[1],
                     (unsigned long long)words[2], (unsigned long long)words[3]);
    }
    return g_loader(texture);
}

void install(std::uint8_t* base) {
    if (!base || !sw::get(sw::WATCH_LOADER)) return;
    std::uint8_t* call = base + 0x18641f;
    std::int32_t rel = 0;
    std::memcpy(&rel, call + 1, 4);
    if (call[0] != 0xe8 || call + 5 + rel != base + 0x1335a20) {
        BT_DEBUG("loader watch", "unexpected call at RVA 0x18641f, not installed\n");
        return;
    }
    g_loader = reinterpret_cast<LoaderFn>(base + 0x1335a20);
    std::uint8_t* thunk = bootytrap::hooks::alloc_near(call, 16);
    if (!thunk) return;
    const std::uint64_t target = reinterpret_cast<std::uintptr_t>(&loader_hook);
    thunk[0] = 0x48;
    thunk[1] = 0xb8;  // mov rax, imm64
    std::memcpy(thunk + 2, &target, 8);
    thunk[10] = 0xff;
    thunk[11] = 0xe0;  // jmp rax
    FlushInstructionCache(GetCurrentProcess(), thunk, 12);
    const std::int32_t to_thunk = std::int32_t(thunk - (call + 5));
    DWORD old = 0;
    if (!VirtualProtect(call, 5, PAGE_EXECUTE_READWRITE, &old)) return;
    std::memcpy(call + 1, &to_thunk, 4);
    VirtualProtect(call, 5, old, &old);
    FlushInstructionCache(GetCurrentProcess(), call, 5);
    BT_INFO("loader watch", "installed\n");
}
}  // namespace loader_watch

static void disable_hang_watchdog(std::uint8_t* base) {
    if (!base || sw::get(sw::HANG_WATCHDOG)) return;
    patch_code(base, 0x2215bd6, {0x74, 0x06}, {0xEB}, "thread time limit");
    patch_code(base, 0x2215c70, {0x74, 0x04}, {0x66, 0x90}, "main-loop heartbeat");
}

// A C++ exception that escapes one of the runtime's own threads ends the run through std::terminate, which exits with
// code 3 and no message (run menu1): say what it was and where.
static void log_terminate() {
    const char* what = "no exception";
    std::string text;
    if (const std::exception_ptr e = std::current_exception()) {
        try {
            std::rethrow_exception(e);
        } catch (const std::exception& x) {
            text = std::string(typeid(x).name()) + ": " + x.what();
            what = text.c_str();
        } catch (...) {
            what = "a non-std exception";
        }
    }
    std::uint64_t frames[32];
    const int depth = RtlCaptureStackBackTrace(0, 32, reinterpret_cast<void**>(frames), nullptr);
    BT_ERROR("std", "terminate on thread %lu (%s)", GetCurrentThreadId(), what);
    print_stack("terminate", GetCurrentThreadId(), frames, depth);
    std::fflush(stderr);
    std::abort();
}

namespace rt::xmem {
int range_mapped(std::uint64_t va, std::uint64_t size);
bool title_written(std::uint64_t va, std::uint64_t size);
bool pages_io(const ULONG_PTR* pages, std::size_t offset, void* data, std::size_t size, bool write);
void note_va_written(std::uint64_t va, std::size_t size);
}
namespace rt::dstorage {
using PagesIo = bool (*)(const ULONG_PTR* pages, std::size_t offset, void* data, std::size_t size, bool write);
void set_pages_io(PagesIo io);
using VaWritten = void (*)(std::uint64_t va, std::size_t size);
void set_va_written(VaWritten written);
}

namespace {
class GameSleepInhibitor {
public:
    explicit GameSleepInhibitor(bool running) {
        if (!running) return;
        if (!GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version")) {
            previous_ = SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
            if (!previous_) BT_WARN("power", "Could not inhibit system sleep\n");
            return;
        }
        // Wine's SetThreadExecutionState does not talk to the Linux power manager.
        // Wine launches the native helper detached. A file deleted on handle close
        // gives it a lifetime signal even when the game process is terminated.
        wchar_t token[MAX_PATH]{};
        if (!GetTempFileNameW(LR"(\\?\unix\tmp)", L"bti", 0, token)) {
            BT_WARN("power", "Could not create the sleep inhibitor token (%lu)\n", GetLastError());
            return;
        }
        token_ = CreateFileW(token, DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (token_ == INVALID_HANDLE_VALUE) {
            const DWORD error = GetLastError();
            DeleteFileW(token);
            BT_WARN("power", "Could not open the sleep inhibitor token (%lu)\n", error);
            return;
        }
        const std::wstring name = std::filesystem::path(token).filename().wstring();
        std::wstring command =
            LR"(systemd-inhibit --what=idle:sleep --mode=block --who=Bootytrap "--why=Game is running" /bin/sh -c "while [ -e \"$1\" ]; do /bin/sleep 1; done" sh /tmp/)" + name;
        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION process{};
        if (!CreateProcessW(LR"(\\?\unix\usr\bin\systemd-inhibit)", command.data(), nullptr, nullptr,
                            FALSE, 0, nullptr, nullptr, &startup, &process)) {
            BT_WARN("power", "Could not launch systemd-inhibit (%lu)\n", GetLastError());
        }
        if (process.hThread) CloseHandle(process.hThread);
        if (process.hProcess) CloseHandle(process.hProcess);
    }

    ~GameSleepInhibitor() {
        if (token_ != INVALID_HANDLE_VALUE) CloseHandle(token_);
        if (previous_) SetThreadExecutionState(previous_ | ES_CONTINUOUS);
    }

private:
    HANDLE token_ = INVALID_HANDLE_VALUE;
    EXECUTION_STATE previous_ = 0;
};
}  // namespace

int wmain(int argc, wchar_t** argv) {
    std::set_terminate(&log_terminate);
    sw::report_environment();
    rt::memory::set_mapped_query(&rt::xmem::range_mapped);
    rt::d3d12::set_written_query(&rt::xmem::title_written);
    rt::dstorage::set_pages_io(&rt::xmem::pages_io);
    rt::dstorage::set_va_written(&rt::xmem::note_va_written);
    rt::d3d12_xs::set_gpu_pages({&rt::xmem::take_gpu_events, &rt::xmem::section_view, &rt::xmem::backing,
                                    &rt::xmem::take_gpu_written, &rt::xmem::slab_backed, &rt::xmem::pool_gpu_map,
                                    &rt::xmem::pool_gpu_unmap, &rt::xmem::move_slab_run_to_gtt});
    if (sw::is_set(sw::STACKS))
        CloseHandle(CreateThread(nullptr, 0, debug_stacks, const_cast<char*>(sw::get(sw::STACKS).c_str()), 0, nullptr));
    bootytrap::run_report::build_id() = BOOTYTRAP_BUILD_ID;
    CloseHandle(CreateThread(nullptr, 0, freeze_watch, nullptr, 0, nullptr));
    bootytrap::pe_sampler::start();
    if (const std::uint64_t hitch = std::min<std::uint64_t>(sw::get(sw::HITCH_MS), INT_MAX); hitch > 0)
        CloseHandle(CreateThread(nullptr, 0, hitch_watch, reinterpret_cast<void*>(std::uintptr_t(hitch)), 0, nullptr));
    std::filesystem::path image, game_dir, overlay_dir, mods_dir;
    uint32_t archetype_lookup_rva = 0;  // --archetype-lookup RVA[,ARG]: the game's archetype lookup by hash
    int archetype_lookup_arg = 0;
    uint32_t view_mode_getter_rva = 0;  // --view-mode-getter RVA: the game's view mode of a camera context
    bool dry_run = false, init = false, run = false, trace_d3d12 = false;
    std::vector<std::wstring> game_args;  // wide: path::string() throws on a character the code page lacks (RT-84)
    std::wstring trace_file;
    for (int i = 1; i < argc; ++i) {
        std::wstring a = argv[i];
        if (a == L"--") {
            for (++i; i < argc; ++i) game_args.push_back(argv[i]);
            break;
        }
        if (a == L"--dry-run") dry_run = true;
        else if (a == L"--init") init = true;
        else if (a == L"--run") run = true;
        else if (a == L"--trace-d3d12") trace_d3d12 = true;
        else if (a == L"--trace" && i + 1 < argc) trace_file = argv[++i];
        else if (a == L"--game-dir" && i + 1 < argc) game_dir = argv[++i];
        else if (a == L"--overlay" && i + 1 < argc) overlay_dir = argv[++i];
        else if (a == L"--mods" && i + 1 < argc) mods_dir = argv[++i];
        else if (a == L"--view-mode-getter" && i + 1 < argc) {
            wchar_t* end = nullptr;
            const unsigned long rva = std::wcstoul(argv[++i], &end, 16);
            if (!end || *end || rva == 0) return usage();
            view_mode_getter_rva = static_cast<uint32_t>(rva);
        }
        else if (a == L"--archetype-lookup" && i + 1 < argc) {
            const std::wstring v = argv[++i];
            const auto comma = v.find(L',');
            wchar_t* end = nullptr;
            const unsigned long rva = std::wcstoul(v.substr(0, comma).c_str(), &end, 16);
            if (!end || *end || rva == 0) return usage();
            archetype_lookup_rva = static_cast<uint32_t>(rva);
            if (comma != std::wstring::npos) archetype_lookup_arg = v.substr(comma + 1) == L"1" ? 1 : 0;
        }
        else if (image.empty()) image = a;
        else return usage();
    }
    if (image.empty()) return usage();
    // Exactly one mode: --dry-run --run would otherwise initialise the modules and call the entry point.
    if (dry_run + init + run != 1) return usage();
    const GameSleepInhibitor sleep_inhibitor(run);
    // The console folders are fixed once, as absolute paths. A bare image name (`bootytrap --run game.exe` from the
    // game folder) has an empty parent path, which left GAME: with no root; and a relative --game-dir or --overlay
    // would follow the title's later SetCurrentDirectory. If absolute() fails the path stays as given.
    const auto absolute_or_same = [](const std::filesystem::path& p) {
        std::error_code ec;
        std::filesystem::path a = std::filesystem::absolute(p, ec);
        return ec ? p : a;
    };
    game_dir = game_dir.empty() ? absolute_or_same(image).parent_path() : absolute_or_same(game_dir);
    if (!overlay_dir.empty()) overlay_dir = absolute_or_same(overlay_dir);
    // An image without relocations whose range this process already uses (arm64 Wine on macOS) runs in a new
    // process that has the range reserved from the start (base_reservation.h); that process does not do this again.
    if (!rt::base_reservation::inherited())
        if (const auto range = rt::base_reservation::needed(image)) return rt::base_reservation::relaunch(*range);
    // GAME: paths read under --game-dir; whatever a title writes lands in the overlay, never in the package.
    if (overlay_dir.empty()) overlay_dir = game_dir / "overlay";
    rt::fs::configure(game_dir, overlay_dir);
    // Mods (docs/modding.md): <folder of bootytrap.exe>\mods unless --mods names another. Loaded and reported here;
    // the archetype swaps take effect once the game's archetype lookup is hooked for this executable version.
    if (mods_dir.empty()) {
        std::wstring self(32768, L'\0');
        const DWORD n = GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size()));
        if (n && n < self.size()) mods_dir = std::filesystem::path(self.substr(0, n)).parent_path() / L"mods";
    }
    {
        const bootytrap::mods::LoadResult mods = bootytrap::mods::load_mods(mods_dir);
        for (const std::string& e : mods.errors) BT_INFO("mods", "skipped %s\n", e.c_str());
        for (const auto& m : mods.mods) {
            BT_INFO("mods", "%s%s\n", m.name.c_str(), m.enabled ? "" : " (disabled)");
            for (const auto& sw : m.archetype_swaps)
                BT_INFO("mods", "  archetype %s (0x%08X) -> %s (0x%08X)\n", sw.from_name.c_str(),
                             sw.from, sw.to_name.c_str(), sw.to);
        }
        bootytrap::mods::set_active(bootytrap::mods::ArchetypeSwaps(mods.mods));
        const bootytrap::mods::CameraView camera = bootytrap::mods::camera_of(mods.mods);
        bootytrap::mods::set_active_camera(camera);
        if (camera.first_person)
            BT_INFO("mods", "first-person view (value %u) for %s%s\n", camera.first_person_value,
                         camera.contexts.empty() ? "every context" : "the listed contexts",
                         view_mode_getter_rva ? "" : "; not applied: no --view-mode-getter RVA for this executable");
        if (bootytrap::mods::active().size())
            BT_INFO("mods", "%zu archetype swap(s) loaded%s", bootytrap::mods::active().size(),
                    archetype_lookup_rva ? "" : "; not applied: no --archetype-lookup RVA for this executable (docs/modding.md)");
    }
    rt::d3d12_trace::set_enabled(trace_d3d12);
    if (int trace_error = 0; !trace_file.empty() && !rt::startup_trace::open(trace_file.c_str(), &trace_error)) {
        std::fprintf(stderr, trace_error == EEXIST ? "error: the trace file already exists; --trace only creates a new file\n"
                                                   : "error: cannot create the trace file\n");
        return 2;
    }

    try {
        rt::Loader loader(game_dir);
        rt::Module& main_module = loader.load(image);  // maps, binds and installs TLS; runs no image code
        install_title_heap_placement(main_module);
        install_clzero_emulation();
        // An executable with TLS that did not get index 0: its /GA code would read and write the TLS in slot 0, which
        // is bootytrap's own (or another executable's), so no code of it may run.
        const auto* main_nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(
            main_module.base + reinterpret_cast<const IMAGE_DOS_HEADER*>(main_module.base)->e_lfanew);
        const bool main_is_exe = (main_nt->FileHeader.Characteristics & IMAGE_FILE_DLL) == 0;
        if ((init || run) && main_is_exe && main_module.tls_slot != rt::kNoTlsIndex && main_module.tls_index != 0) {
            std::string why;
            if (rt::reserve_tls_index0(&why)) why = "another mapped executable holds it";
            std::fprintf(stderr,
                         "error: %s cannot have module TLS index 0 (%s); code built with /GA would read and write "
                         "another module's TLS through slot 0, so it is not run\n",
                         main_module.name.c_str(), why.c_str());
            return 1;
        }
        // The mods' archetype swaps (docs/modding.md): hooked here, before any image code runs, when the lookup's RVA
        // for this executable is given. The count of redirected calls shows whether the RVA is the real lookup.
        if (view_mode_getter_rva) {
            const auto r = bootytrap::hooks::hook_image_results(main_module.base, view_mode_getter_rva,
                                                              &bootytrap::mods::override_view_mode);
            if (r.ok)
                BT_INFO("mods", "view-mode getter at RVA 0x%X hooked: %zu direct call(s) redirected\n",
                             view_mode_getter_rva, r.redirected);
            else
                BT_INFO("mods", "view-mode getter at RVA 0x%X not hooked: %s\n", view_mode_getter_rva,
                             r.error);
        }
        if (archetype_lookup_rva) {
            const auto r = bootytrap::hooks::hook_image_calls(
                main_module.base, archetype_lookup_rva,
                [](uint32_t hash) { return bootytrap::mods::active().remap(hash); }, archetype_lookup_arg);
            if (r.ok)
                BT_INFO("mods", "archetype lookup at RVA 0x%X hooked (argument %d): %zu direct "
                                     "call(s) redirected\n", archetype_lookup_rva, archetype_lookup_arg, r.redirected);
            else
                BT_INFO("mods", "archetype lookup at RVA 0x%X not hooked: %s\n", archetype_lookup_rva,
                             r.error);
        }
        bootytrap::file_watch::install(main_module.base);
        bootytrap::rpf_replace::install(main_module.base);
        bootytrap::pad_output::install(main_module.base);
        bootytrap::copy_ledger::install(main_module.base);
        bootytrap::pool_access::install(main_module.base);
        bootytrap::pool_writes::install(main_module.base);
        if (!rt::memory::stream_pager::install(main_module.base, main_module.size)) {
            BT_ERROR("stream pager", "the experimental title hooks could not be installed\n");
            return 1;
        }
        bootytrap::pool_roles::install(main_module.base);
        rt::memory::note_title_allocation(main_module.base, main_module.size, rt::memory::Owner::image);
        if (run) bootytrap::window_close::install();
        bootytrap::game_patches::install(main_module.base);
        rt::d3d12_xs::install_streamer_hooks(main_module.base);
        bootytrap::wait_census::install(main_module.base);
        bootytrap::copy_heaps::set_image_base(main_module.base);
        bootytrap::bvh_probe::image() = main_module.base;
        if (run) rt::process::set_command_line(image.filename().wstring(), game_args);
        std::exception_ptr init_failure;
        if (init || run) {
            try {
                loader.initialise();  // TLS callbacks, then DllMain(DLL_PROCESS_ATTACH) for DLLs
                std::printf("%zu module(s) initialised\n", loader.modules().size());
            } catch (const std::exception&) {
                // Keep the mapped modules available for the binding report on an attach failure.
                init_failure = std::current_exception();
            }
        }
        int unimplemented = 0, unimplemented_hresult = 0;
        for (auto* m : loader.modules()) {
            std::map<rt::Binding, int> counts;
            for (auto& r : m->imports) counts[r.binding]++;
            std::printf("%-36s base=%p%s size=%u entry=+%#x  shim=%d host=%d module=%d unimplemented=%d\n",
                        m->name.c_str(), m->base, m->relocated ? " (relocated)" : "", m->size, m->entry_rva,
                        counts[rt::Binding::Shim], counts[rt::Binding::Host], counts[rt::Binding::Module],
                        counts[rt::Binding::Unimplemented]);
            for (auto& r : m->imports)
                if (r.binding == rt::Binding::Unimplemented || r.binding == rt::Binding::Shim) {
                    const bool missing = r.binding == rt::Binding::Unimplemented;
                    const bool hresult =
                        missing && rt::shims::classify_import(r.dll, r.name) == rt::shims::ReturnClass::HResult;
                    std::printf("    %-13s %s!%s%s\n", binding_name(r.binding), r.dll.c_str(), r.name.c_str(),
                                hresult ? "  [returns HRESULT]" : "");
                    unimplemented += missing;
                    unimplemented_hresult += hresult;
                }
        }
        std::printf("%zu module(s) mapped, %d unimplemented import(s)\n", loader.modules().size(), unimplemented);
        std::printf("unimplemented by return policy: hresult=%d other=%d\n", unimplemented_hresult,
                    unimplemented - unimplemented_hresult);
        if (init_failure) {
            std::fflush(stdout);
            std::rethrow_exception(init_failure);
        }
        if (!run) {
            rt::startup_trace::event("exit", "\"code\":0");
            return 0;
        }
        if (!main_module.entry_rva) {
            std::fprintf(stderr, "error: %s has no entry point\n", main_module.name.c_str());
            return 1;
        }
        const std::wstring paths = L"console paths: GAME: -> " + game_dir.native() + L", writes -> " + overlay_dir.native();
        const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
        DWORD mode;
        bool printed = false;
        if (GetConsoleMode(out, &mode)) {
            std::fflush(stdout);
            const std::wstring line = paths + L"\r\n";
            DWORD written;
            printed = WriteConsoleW(out, line.data(), static_cast<DWORD>(line.size()), &written, nullptr) != FALSE;
        }
        if (!printed) {
            const auto game = game_dir.u8string();
            const auto overlay = overlay_dir.u8string();
            std::printf("console paths: GAME: -> %s, writes -> %s\n",
                        reinterpret_cast<const char*>(game.c_str()), reinterpret_cast<const char*>(overlay.c_str()));
        }
        std::printf("running %s\n", main_module.name.c_str());
        std::fflush(stdout);
        bootytrap::diag::install_bink_hooks(main_module.base);
        bootytrap::diag::install_bvh_overlap_hooks(main_module.base);
        disable_hang_watchdog(main_module.base);
        image_watch::install(main_module.base);
        write_watch::install();
        gen_watch::install(main_module.base);
        loader_watch::install(main_module.base);
#ifdef BOOTYTRAP_VULKAN_DEVICE
        // The title commits GPU-visible memory before it creates its device: the Vulkan device it will get is made
        // now, so title memory can live in GPU memory slabs from the first allocation (docs/sparse_gpu_va.md)
        if (sw::get(sw::D3D12) == "vulkan") {
            if (FAILED(rt::d3d12::create_vulkan_core(rt::d3d12::QueueTestSettings::apply)))
                std::fprintf(stderr, "warning: the Vulkan device could not be made at startup\n");
            else if (const rt::xmem::TitleSlabs slabs = rt::d3d12::title_slab_api(); slabs.allocate)
                rt::xmem::set_title_slabs(slabs);
        }
#endif
        const int code = rt::process::run_entry(main_module.base + main_module.entry_rva);
        std::fflush(stdout);
        std::printf("game exited with code %d\n", code);
        rt::shims::report_called_unimplemented();
        rt::startup_trace::event("exit", "\"code\":" + std::to_string(code));
        std::fflush(stdout);
        std::fflush(stderr);
        // Not `return`: a normal host exit runs the CRT's atexit table, which the game shares with bootytrap (its
        // handlers would run against a game that has stopped) and whose last word decides the exit status.
        // ExitProcess also skips atexit, so the TLS clone cleanup registered there is run here instead.
        rt::cleanup_tls_clones();
        rt::gameinput::quiet_outputs();
        bootytrap::copy_ledger::report();
        ExitProcess(static_cast<UINT>(code));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        rt::startup_trace::event("error", "\"what\":" + rt::startup_trace::quote(e.what()));
        return 1;
    }
}
