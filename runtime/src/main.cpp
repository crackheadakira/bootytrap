// gta6rt: native runtime for the Xbox Series build.
//
//   gta6rt --dry-run <image> [--game-dir DIR] [--overlay DIR]
//       Maps the image and its bundled modules, applies relocations, binds every import, installs static TLS for
//       this thread and prints a report. No code from the mapped images
//       runs. TLS needs the runtime's own gta6rt_tls_host.dll, which reserves the module TLS index; system DLLs are
//       loaded to resolve host imports, as before.
//
//   gta6rt --init <image> [--game-dir DIR] [--overlay DIR]
//       The same mapping, then each loaded DLL's TLS callbacks and DllMain(DLL_PROCESS_ATTACH) are run.
//
//   gta6rt --run <exe> [--game-dir DIR] [--overlay DIR] [--trace-d3d12] [--trace FILE] [-- game arguments...]
//       The same, then the EXE's own TLS callbacks and its entry point, on a game thread. The game's argv and
//       command line are <exe name> plus the arguments after "--"; exit/ExitProcess from the game end the run
//       (shims/process.cpp). gta6rt prints the binding report first and returns the game's exit code.
//
// --game-dir is also where a title's GAME: paths read from; anything it writes or deletes goes to the overlay
// (--overlay, default <game-dir>/overlay) so the package is never modified (shims/file_system.cpp).
#include <windows.h>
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
#include <string>
#include <system_error>
#include <vector>

#include "base_reservation.h"
#include "code_hooks.h"
#include "mods.h"
#include "pe_loader.h"
#include "../shims/d3d12_trace.h"
#include "diag_log.h"
#include "../shims/file_system.h"
#include "../shims/process_shim.h"
#include "../shims/shims.h"
#include "../shims/startup_trace.h"
#ifdef LEONIDA_VULKAN_DEVICE
#include "../shims/d3d12_com.h"
#include "../shims/d3d12_xs_device.h"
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
// runs after the C runtime is set up and before every C++ dynamic initializer of gta6rt (.CRT$XCU), so before any of
// gta6rt's code can have started a thread. The frames above it (wmainCRTStartup, __scrt_common_main_seh, _initterm)
// hold no TLS slot address. The result is read again where an image is run.
void __cdecl reserve_tls_index0_at_start() { rt::reserve_tls_index0(); }
#pragma section(".CRT$XCT", read)
extern "C" __declspec(allocate(".CRT$XCT")) void(__cdecl* const gta6rt_reserve_tls_index0)() =
    reserve_tls_index0_at_start;
#pragma comment(linker, "/INCLUDE:gta6rt_reserve_tls_index0")

int usage() {
    std::fprintf(stderr,
                 "usage: gta6rt --dry-run <image> [--game-dir DIR] [--overlay DIR] [--mods DIR] [--archetype-lookup RVA[,ARG]] [--view-mode-getter RVA] [--trace FILE]\n"
                 "       gta6rt --init <image> [--game-dir DIR] [--overlay DIR] [--mods DIR] [--archetype-lookup RVA[,ARG]] [--view-mode-getter RVA] [--trace-d3d12] [--trace FILE]\n"
                 "       gta6rt --run <exe> [--game-dir DIR] [--overlay DIR] [--mods DIR] [--archetype-lookup RVA[,ARG]] [--view-mode-getter RVA] [--trace-d3d12] [--trace FILE] [-- game arguments...]\n");
    return 2;
}

}  // namespace


// Xbox titles may hook XMemAlloc through an exported table, __XMemAllocationHooks__ ({alloc, free, ...}; the retail
// executable exports it at RVA 0x6844380). The console's D3D12 takes a shader-visible descriptor heap's memory from
// XMemAlloc, and the title uses its hook to place the heap at an address of its own (registered per thread right
// before CreateDescriptorHeap, matched by allocator id 0x80 in attribute bits 16..23, object type 4 in bits 0..13 and
// the size), then checks that GetCPUDescriptorHandleForHeapStart returns that address. ASSUMPTION: the remaining
// attribute bits the console's D3D12 sets are unknown and passed as 0; the hook reads only these.
#ifdef LEONIDA_VULKAN_DEVICE
namespace {
using TitleXMemAlloc = void*(__stdcall*)(SIZE_T, unsigned long long);
TitleXMemAlloc g_title_xmem_alloc = nullptr;

void* place_descriptor_heap(std::size_t bytes) {
    constexpr unsigned long long kD3dHeapAttributes = (0x80ull << 16) | 4;
    void* const p = g_title_xmem_alloc(bytes, kD3dHeapAttributes);
    static int logged = 0;
    if (logged < 8) {
        ++logged;
        std::fprintf(stderr, "[rt] d3d12: shader-visible descriptor heap of %zu bytes placed by the title's XMemAlloc "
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
    std::fprintf(stderr, "[rt] this CPU has no CLZERO; the title's CLZERO instructions are emulated\n");
}

void install_title_heap_placement(const rt::Module& module) {
#ifdef LEONIDA_VULKAN_DEVICE
    const auto it = module.exports.find("__XMemAllocationHooks__");
    if (it == module.exports.end() || !it->second) return;
    auto* const table = static_cast<void* const*>(it->second);
    if (!table[0]) return;
    g_title_xmem_alloc = reinterpret_cast<TitleXMemAlloc>(table[0]);
    rt::d3d12::set_descriptor_heap_placement(&place_descriptor_heap);
    rt::d3d12_xs::set_title_xmem_alloc([](std::size_t size, std::uint64_t attributes) -> void* {
        return g_title_xmem_alloc(size, attributes);
    });
    std::fprintf(stderr, "[rt] d3d12: %s exports __XMemAllocationHooks__; shader-visible descriptor heaps take their "
                 "memory from its XMemAlloc hook\n", module.name.c_str());
#else
    (void)module;
#endif
}

// DEBUG, uncommitted: LEONIDA_STACKS=60,120,180 prints every thread's unwound stack at those seconds after launch (as
// VIctory's VICTORY_STACKS does). Each thread is unwound while suspended (RtlVirtualUnwind over the registered .pdata
// tables) into fixed arrays; nothing is printed until it is resumed.
#include <tlhelp32.h>
// Unwinds thread `id` while it is suspended into `frames` (at most 32); the frame count.
static int unwind_thread(DWORD id, std::uint64_t* frames) {
    int depth = 0;
    HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, id);
    if (!t) return 0;
    if (SuspendThread(t) != DWORD(-1)) {
        CONTEXT c{};
        c.ContextFlags = CONTEXT_FULL;
        if (GetThreadContext(t, &c)) {
            for (int f = 0; f < 32 && c.Rip; ++f) {
                frames[depth++] = c.Rip;
                DWORD64 image = 0;
                PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(c.Rip, &image, nullptr);
                if (!fn) {  // a leaf: the return address is at RSP
                    c.Rip = *reinterpret_cast<const DWORD64*>(c.Rsp);
                    c.Rsp += 8;
                    continue;
                }
                void* handler_data = nullptr;
                DWORD64 establisher = 0;
                RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, c.Rip, fn, &c, &handler_data, &establisher, nullptr);
            }
        }
        ResumeThread(t);
    }
    CloseHandle(t);
    return depth;
}

static bool in_runtime(std::uint64_t r) { return r >= 0x10000000000ull && r < 0x10100000000ull; }

static void print_stack(const char* tag, DWORD id, const std::uint64_t* frames, int depth) {
    std::fprintf(stderr, "[rt] %s tid %lu:", tag, id);
    for (int f = 0; f < depth; ++f) {
        const std::uint64_t r = frames[f];
        if (r >= 0x140000000ull && r < 0x14b06d000ull) std::fprintf(stderr, " game+%llx", (unsigned long long)(r - 0x140000000ull));
        else if (in_runtime(r)) std::fprintf(stderr, " rt+%llx", (unsigned long long)(r - 0x10000000000ull));
        else std::fprintf(stderr, " %llx", (unsigned long long)r);
    }
    std::fprintf(stderr, "\n");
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

// DEBUG, uncommitted: LEONIDA_STACKS=60,120,180 prints every thread's unwound stack at those seconds after launch (as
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
        std::fprintf(stderr, "[rt] STACKS at %llus: %d threads\n", (unsigned long long)((GetTickCount64() - start) / 1000), n);
        for (int i = 0; i < n; ++i) print_stack("STACK", ids[i], frames[i], depth[i]);
    }
    return 0;
}

// DEBUG, uncommitted: LEONIDA_HITCH_MS=N. When no frame has been presented for N ms, the presenting thread's stack and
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
        const std::int64_t last = leonida::stats::present_x.last_ns.load(std::memory_order_relaxed);
        if (!last) continue;
        const std::int64_t now = leonida::stats::now_ns();
        if (hitch_last && last != hitch_last) {
            std::fprintf(stderr, "[rt] HITCH end: frame %llu came %.0f ms after the one before\n",
                         (unsigned long long)leonida::stats::present_x.count.load(), double(last - hitch_last) / 1e6);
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
        const DWORD presenter = leonida::stats::present_x_thread.load(std::memory_order_relaxed);
        const int n = process_threads(ids, 1024);
        for (int i = 0; i < n; ++i) depth[i] = unwind_thread(ids[i], frames[i]);
        std::fprintf(stderr, "[rt] HITCH after frame %llu: %.0f ms without a present (sample %d)\n",
                     (unsigned long long)leonida::stats::present_x.count.load(), double(now - last) / 1e6, samples);
        for (int i = 0; i < n; ++i) {
            bool runtime = ids[i] == presenter;
            for (int f = 0; f < depth[i] && !runtime; ++f) runtime = in_runtime(frames[i][f]);
            if (runtime) print_stack(ids[i] == presenter ? "HITCH presenter" : "HITCH thread", ids[i], frames[i], depth[i]);
        }
    }
}

// The title's hang watchdog (FUN_142215a60 in 1.0.2.1) writes to address 0 (`mov dword [0], 0; int3`) on either of two
// checks, which pipeline compiles of many seconds trip here: a thread slot past its time limit (the `je` past that
// check at RVA 0x2215bd6 becomes a `jmp`), and a main-loop heartbeat unchanged for 30 one-second rounds (the `je` at
// RVA 0x2215c70 taken when the count runs out becomes two NOPs). Each only when its bytes are as expected; set
// LEONIDA_HANG_WATCHDOG=1 to keep both.
static void patch_code(std::uint8_t* base, std::uint32_t rva, std::initializer_list<std::uint8_t> expect,
                       std::initializer_list<std::uint8_t> with, const char* what) {
    std::uint8_t* at = base + rva;
    if (!std::equal(expect.begin(), expect.end(), at)) {
        std::fprintf(stderr, "[rt] hang watchdog: unexpected bytes at RVA 0x%x, %s left as is\n", rva, what);
        return;
    }
    DWORD old = 0;
    if (!VirtualProtect(at, with.size(), PAGE_EXECUTE_READWRITE, &old)) return;
    std::copy(with.begin(), with.end(), at);
    VirtualProtect(at, with.size(), old, &old);
    FlushInstructionCache(GetCurrentProcess(), at, with.size());
    std::fprintf(stderr, "[rt] hang watchdog: %s disabled (LEONIDA_HANG_WATCHDOG=1 keeps it)\n", what);
}

static void disable_hang_watchdog(std::uint8_t* base) {
    if (!base || std::getenv("LEONIDA_HANG_WATCHDOG")) return;
    patch_code(base, 0x2215bd6, {0x74, 0x06}, {0xEB}, "thread time limit");
    patch_code(base, 0x2215c70, {0x74, 0x04}, {0x66, 0x90}, "main-loop heartbeat");
}

int wmain(int argc, wchar_t** argv) {
    if (const char* stacks = std::getenv("LEONIDA_STACKS"))
        CloseHandle(CreateThread(nullptr, 0, debug_stacks, const_cast<char*>(stacks), 0, nullptr));
    if (const char* hitch = std::getenv("LEONIDA_HITCH_MS"); hitch && std::atoi(hitch) > 0)
        CloseHandle(CreateThread(nullptr, 0, hitch_watch, reinterpret_cast<void*>(std::uintptr_t(std::atoi(hitch))), 0,
                                 nullptr));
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
    // The console folders are fixed once, as absolute paths. A bare image name (`gta6rt --run game.exe` from the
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
    // Mods (docs/modding.md): <folder of gta6rt.exe>\mods unless --mods names another. Loaded and reported here;
    // the archetype swaps take effect once the game's archetype lookup is hooked for this executable version.
    if (mods_dir.empty()) {
        std::wstring self(32768, L'\0');
        const DWORD n = GetModuleFileNameW(nullptr, self.data(), static_cast<DWORD>(self.size()));
        if (n && n < self.size()) mods_dir = std::filesystem::path(self.substr(0, n)).parent_path() / L"mods";
    }
    {
        const leonida::mods::LoadResult mods = leonida::mods::load_mods(mods_dir);
        for (const std::string& e : mods.errors) std::fprintf(stderr, "[rt] mods: skipped %s\n", e.c_str());
        for (const auto& m : mods.mods) {
            std::fprintf(stderr, "[rt] mods: %s%s\n", m.name.c_str(), m.enabled ? "" : " (disabled)");
            for (const auto& sw : m.archetype_swaps)
                std::fprintf(stderr, "[rt] mods:   archetype %s (0x%08X) -> %s (0x%08X)\n", sw.from_name.c_str(),
                             sw.from, sw.to_name.c_str(), sw.to);
        }
        leonida::mods::set_active(leonida::mods::ArchetypeSwaps(mods.mods));
        const leonida::mods::CameraView camera = leonida::mods::camera_of(mods.mods);
        leonida::mods::set_active_camera(camera);
        if (camera.first_person)
            std::fprintf(stderr, "[rt] mods: first-person view (value %u) for %s%s\n", camera.first_person_value,
                         camera.contexts.empty() ? "every context" : "the listed contexts",
                         view_mode_getter_rva ? "" : "; not applied: no --view-mode-getter RVA for this executable");
        if (leonida::mods::active().size())
            std::fprintf(stderr, archetype_lookup_rva ? "[rt] mods: %zu archetype swap(s) loaded\n"
                                 : "[rt] mods: %zu archetype swap(s) loaded; not applied: no --archetype-lookup RVA for "
                                   "this executable (docs/modding.md)\n", leonida::mods::active().size());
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
        // is gta6rt's own (or another executable's), so no code of it may run.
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
            const auto r = leonida::hooks::hook_image_results(main_module.base, view_mode_getter_rva,
                                                              &leonida::mods::override_view_mode);
            if (r.ok)
                std::fprintf(stderr, "[rt] mods: view-mode getter at RVA 0x%X hooked: %zu direct call(s) redirected\n",
                             view_mode_getter_rva, r.redirected);
            else
                std::fprintf(stderr, "[rt] mods: view-mode getter at RVA 0x%X not hooked: %s\n", view_mode_getter_rva,
                             r.error);
        }
        if (archetype_lookup_rva) {
            const auto r = leonida::hooks::hook_image_calls(
                main_module.base, archetype_lookup_rva,
                [](uint32_t hash) { return leonida::mods::active().remap(hash); }, archetype_lookup_arg);
            if (r.ok)
                std::fprintf(stderr, "[rt] mods: archetype lookup at RVA 0x%X hooked (argument %d): %zu direct "
                                     "call(s) redirected\n", archetype_lookup_rva, archetype_lookup_arg, r.redirected);
            else
                std::fprintf(stderr, "[rt] mods: archetype lookup at RVA 0x%X not hooked: %s\n", archetype_lookup_rva,
                             r.error);
        }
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
        leonida::diag::install_bink_hooks(main_module.base);
        disable_hang_watchdog(main_module.base);
        const int code = rt::process::run_entry(main_module.base + main_module.entry_rva);
        std::fflush(stdout);
        std::printf("game exited with code %d\n", code);
        rt::shims::report_called_unimplemented();
        rt::startup_trace::event("exit", "\"code\":" + std::to_string(code));
        std::fflush(stdout);
        std::fflush(stderr);
        // Not `return`: a normal host exit runs the CRT's atexit table, which the game shares with gta6rt (its
        // handlers would run against a game that has stopped) and whose last word decides the exit status.
        // ExitProcess also skips atexit, so the TLS clone cleanup registered there is run here instead.
        rt::cleanup_tls_clones();
        ExitProcess(static_cast<UINT>(code));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        rt::startup_trace::event("error", "\"what\":" + rt::startup_trace::quote(e.what()));
        return 1;
    }
}
