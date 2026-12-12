# Native Linux: Win32 inventory and porting order

**Status 2026-12-09: the native build is the default** (`launcher runtime` builds `runtime/build/linux/bootytrap`,
`--wine` the legacy Windows build). It runs GTA VI in-game: every import served, the title hooks on, title memory on
dma-buf slabs, loading and frame rates as under Wine or better. Not ported, by choice: the Wine-era diagnostics (freeze
watchdog and packages, hitch stacks, the PE sampler), as gdb, samply and perf work on the native process directly;
and write watch, which only gates copy fallbacks the slabs leave unused. The notes below are the porting record.

## Why

Bootytrap is a Windows PE (`bootytrap.exe`, clang-cl + xwin) run under patched Proton. The goal is a native Linux
build, taken the "slower" way:
- port our runtime's own Win32 use to std/POSIX step by step, with every step still building and running under Wine;
- then link vesuvite's `larp-win32-linux` for what the title itself imports.

This note is the inventory that order is built from (measured 2026-12-08).

**Sources:**
- `llvm-readobj --coff-imports` on `runtime/build/windows/bootytrap.exe`, with each import grepped back to the runtime
  sources that call it (tests and `xma_decoder` excluded);
- the game modules' import tables;
- a read of `vesuvite/crates/larp-win32-linux`.

## A. What our runtime calls directly (≈180 distinct functions)

`kernel32` 130, `user32` 35, `advapi32` 7, `ntdll` 5. The other imports (105 kernel32, 23 user32, plus gdi32, ole32,
ws2_32, setupapi, winmm and the rest) come only from statically linked SDL3, mimalloc, the STL and the Rust audio
crate, and go away with their Linux builds.

| # | Group | Main calls (sites) | Where | Native replacement |
|---|---|---|---|---|
| 1 | Time | GetTickCount64 45, QueryPerformanceCounter/Frequency 29, Sleep 22 | 14+ files, everywhere | `std::chrono::steady_clock`, `std::this_thread::sleep_for` (mechanical) |
| 2 | Strings | WideCharToMultiByte 25, MultiByteToWideChar 9; `wchar_t`/`L""` in 39 files | file_system, pe_sampler, xgameruntime, com_internal | utf8⇄utf16 helpers; strings the title sees become `char16_t` (`wchar_t` is 4 bytes on Linux) |
| 3 | Threads and synchronisation | SRW locks ~60, CreateThread 9, events (Create/Set/Reset) 16, semaphores 4, WaitFor* 12, critical sections, InitOnce, waitable timers (gameinput) | readable.h, copy_ledger.h, crt_timed_wait, process.cpp, dstorage, gameinput, dxgi_com, wait_census | `std::shared_mutex`/`std::thread`/`std::call_once`, plus a small `rt::os::Event`; title-visible handles keep a handle table |
| 4 | Virtual memory | VirtualProtect 52, VirtualQuery 35, VirtualAlloc 28, VirtualFree 27, MapViewOfFile/CreateFileMapping 8, Get/ResetWriteWatch 3, FlushInstructionCache 15, GetSystemInfo, GlobalMemoryStatusEx | xmem.cpp, title_memory.cpp, pe_loader.cpp, code_hooks.h, write_tracker.h, stream_pager.cpp | `rt::os::vm` (reserve/commit/protect/query/map-shared) over mmap/mprotect/memfd; our own region table instead of VirtualQuery; write watch via mprotect + fault or userfaultfd-wp |
| 5 | Files | CreateFileW/ReadFile/WriteFile, FindFirst/Next 12, MoveFileEx 10, CopyFile 8, DeleteFile 14, directories, attributes | **platform/file_system.cpp** (serves the title's file API), dstorage, gamesave, pipeline/shader cache, diag dirs | runtime's own files → `std::filesystem`/fd; file_system.cpp keeps its Win32 semantics, implemented on POSIX |
| 6 | Exceptions and unwind | AddVectoredExceptionHandler 9, RtlVirtualUnwind/LookupFunctionEntry 11, RtlAdd/DeleteFunctionTable 3, RtlCaptureStackBackTrace 4; SEH `__try` 19 sites in 7 files; CONTEXT in 9 files | main.cpp, pe_loader, copy_ledger, pool_access, startup_trace | `rt::os::fault` (vectored handler ⇄ `sigaction` + ucontext→CONTEXT); a PE unwinder for the title's `.pdata` (the title uses SEH itself) |
| 7 | Loader, process and TLS | LoadLibrary*/GetProcAddress/GetModuleHandle*/FreeLibrary ~60; `bootytrap_tls_host.dll` clones; base_reservation relaunch (CreateProcessW to keep 0x140000000 free); toolhelp/Suspend/Resume/GetThreadContext; TEB/`gs` in 10 files; `.CRT$XCT` + `#pragma comment` | pe_loader.cpp, library_loader.cpp, tls_host.cpp, base_reservation.h, main.cpp | native only: our PE loader maps everything; TLS through our own TEB on `gs`; reserve the image range with `MAP_FIXED_NOREPLACE` at start (no relaunch); static-init order through a normal constructor |
| 8 | Window, display, input | 35 user32: raw-input window, message loop, cursor clip (gameinput.cpp); window and display enumeration (dxgi_com.cpp); QueryDisplayConfig (vk/api.cpp); window_close.h; debug_overlay; keys.h | listed | SDL3 throughout (already linked; it serves pads today) |
| 9 | Misc | registry (locale) 3, token privileges (lock-pages check) 4, environment 10, console 3, SetThreadExecutionState | xgameruntime.cpp, vk/core.cpp, switches.h, run_report.h, main.cpp | getenv / SDL locale / drop |
| 10 | Diagnostics | ReadProcessMemory, toolhelp, thread suspend + context, IsBadReadPtr | pe_sampler.h, startup_trace.h, wait_census, copy_ledger, pool_access | last; the PE sampler becomes a signal-based sampler or samply/perf |

**Spread:**
- Win32 types (`HANDLE`, `DWORD`, `BOOL`, `HRESULT`…) appear in 86 of 207 source files.
- COM vtables in 35 files: fine natively, provided title-called methods are `ms_abi`.

## B. What the title imports from the host (served by Wine's DLLs today)

**Count:** the executable binds 417 host imports; the four package DLLs add libHttpClient 170, Bink 55, BVH builder 51
and the FidelityFX loader 16.

**By DLL:**
- CRT: `msvcp140` 113, `api-ms-win-crt-*` ≈150, `vcruntime140` 23;
- `api-ms-win-core-*`: file 22, synch 17, processthreads 12, libraryloader 8, com 7…;
- `ws2_32` 25, and `xaudio2_9` (Bink);
- libHttpClient's `kernel32` 56, `advapi32` 8 and `crypt32` 4.

**What's already ours:** our shims sit in front and win for xmem, d3d12_xs, DirectStorage, GameInput, XGameRuntime,
the library loader, the process calls, `winhttp` (offline) and the guest file system.

**vesuvite's `larp-win32-linux` covers the rest natively:**
- 30.9k lines of Rust, about 1,093 named exports (CRT math/string/stdio/runtime, msvcp, vcruntime, kernel
  fs/mem/sync/thread/misc, network stubs, audio);
- one entry point: `resolve(dll, &larp_pe::ImportSymbol) -> Option<usize>`;
- depends on `larp-core`, `larp-pe` and `larp-loader`, so those come along as a Rust staticlib.

## C. Build and ABI

- The runtime is a PE today. A native ELF build needs `__attribute__((ms_abi))` on every function the title calls.
  That's the shim exports, the COM vtables and the callbacks.
- It also needs a small `win32_types.h` for the types and constants we keep, and `char16_t` wherever the title sees a
  wide string.
- Under Wine nothing changes: `ms_abi` is the default there.

## Porting order (each step builds and runs under Wine, one run to check)

1. **Portable primitives (A1–A3)**, done 2026-12-08 in `runtime/os/` (`clock.h`, `text.h`, `lock.h`,
   `thread.h`); the PE sampler, the title-import hooks and the handles the title sees stay on Win32:
   - time → chrono; string helpers; locks, threads and `call_once` → std.
   - `rt::os::Event` with a Win32 backend.
   - Mechanical, wide, no behaviour change.
2. **Runtime-own files (A5, not file_system.cpp)** → `std::filesystem`: caches, logs, capture and diag dirs. Done
   2026-12-08 (`runtime/os/file.h`); the TLS-helper clones, the PE sampler, xmem sections, DirectStorage's title
   handles and the Wine sleep-inhibitor token wait for their own steps.
3. **Window, display, input (A8)** → SDL3: the raw-input window, display enumeration, cursor clip, window close. Done
   2026-12-08: an SDL window actor (`runtime/os/window.{h,cpp}`) owns the game window and serves the title's seven
   window imports (`platform/window_shim.cpp`), keys, relative mouse, displays and the HDR white level (built, not
   yet run in HDR). user32 is left only for windows the runtime did not make (a test's HWND, DXGI's probe window).
4. **`rt::os::vm` (A4):** done 2026-12-08 (`runtime/os/vm.h`, Windows backend). The runtime's own memory, code
   patching (`patch_code`), queries (`query` → `Region`), xmem's placeholders and sections, and the four fault trackers
   use the portable calls; the title's own `VirtualAlloc`/`VirtualFree`/`XMemVirtualQuery`/write-watch calls keep
   their Win32 words through `vm::win32`, which natively becomes larp-win32-linux's functions of the same names.
   Left: `core/base_reservation.h` (step 6) and the PE sampler (step 8).
5. **`rt::os::fault` (A6):** done 2026-12-08 (`runtime/os/fault.h`, Windows backend). Handlers keep the Win64
   vectored shape, since larp-loader dispatches signals the same way and the title's handlers share the chain; their
   registration, the `__try` probes (`fault::guarded`, `fault::copy`) and unwinding (`unwind::step`, `capture`,
   function tables) go through `os/`. Natively `guarded` needs a recovery point the handler resumes at (step 7).
   Left: the PE sampler (step 8).
6. **Native target (A7 + B + C):** in progress. Decided 2026-12-08: larp-loader drives the process natively (maps the
   images, TEB/TLS, threads, signal dispatch, entry point); wide strings through an `os::wchar` alias (`wchar_t` on
   Windows, `char16_t` natively); DirectX-Headers plus our own `os/win32_types.h` for the headers.
   - 6a, done 2026-12-09: `runtime/host` (Rust staticlib on vesuvite `efb6587`, pinned git dependency;
     `larp-win32-linux` is carried in `runtime/host/larp-win32-linux` with our changes, its manifest lists them) and
     `core/main_native.cpp`; `launcher runtime --native` builds `runtime/build/linux/bootytrap`, run with
     `runs/run-native.sh`. The game's own `msvcp140`/`vcruntime140` copies are not mapped: larp serves them (its host
     allow list). Bind report with no Bootytrap shim yet: the executable 477 imports from larp, 72 from the game's
     DLLs, 38 missing; the DLLs 4 more. All 42 are Bootytrap's console shims: `xmem` 18, `AcpHal` 9, `xapu` 5,
     `chad` 5, `d3d12_xs` 5, `xg_xs` 2, `XCRDAPI!DStorageGetFactory`, `GameInput!#1`. Executed, the CRT start-up and
     the game's initialisation run natively up to the first console call, `d3d12_xs!D3D12ConfigureVirtualMemoryX`.
   - 6b, done 2026-12-09: the shim registry's table is portable (`core/shims.cpp`) and the native host asks it first.
     Native headers: DirectX-Headers v1.721.2 for D3D12 (fetched, pinned by hash); DXGI generated at build time with
     `widl` from Wine's `dxgi*.idl`; both over `os/native/include`, DirectX-Headers' Linux stubs with `basetsd.h`
     changed so COM/`WINAPI`/`__stdcall` are ms_abi and `WCHAR` is 2 bytes. `os/win32_types.h` and `os/wide.h`
     (`rt::os::wchar`, `RT_W`); `os/text.h` converts over the alias.
   - 6c (the D3D12 layer, `d3d12_xs` first: `D3D12ConfigureVirtualMemoryX` is the first console call). Measured
     2026-12-09 by compiling its 35 sources natively: 457 unique error sites, grouped into Windows-only diagnostics
     (187), Win32 names left in the layer (92), the os/ native backends (76), DXGI PC emulation (46), the hooks and
     trackers (27) and small one-offs (29).
     - 6c-1, done: Win64 exception and PE types in `os/win32_types.h` (CONTEXT pinned to larp's Win64Context), the
       `rpc.h` stub pulling in IUnknown, portable run report and environment walk (`os/process.h`). 457 → 307.
     - 6c-2, done: the os/ backends natively on larp-win32-linux (`os/native/larp.h`, looked up by name through the
       host); `fault::guarded` as a recovery point (`os/native/fault.cpp`); `unwind::capture` through `backtrace()`;
       write watch reads as unwatched until larp has one. `bootytrap --self-test-os` checks them without the game
       (19 checks). Native build on clang. 307 → 220.
     - 6c-3, done: the Win32 names left in the layer. `os/handle.h` (the title-visible events, on larp's handle table
       natively), `os/library.h` (the Vulkan loader: `libvulkan.so.1` natively), `os/process.h` ids, last error,
       exit and executable path; host-D3D12/DXGI loading, the realtime-privilege check and the Win32 surface compiled
       out natively (no native presenter until 6c-5); self-reads through `fault::copy`; wide-string sites on the
       alias. 220 → 143, all in the Windows-only diagnostics and `dxgi_com` (6c-4).
     - 6c-4, done: the layer compiles natively, 143 → 0. Title-visible COM reference counts are 32-bit on both ABIs
       (`long` had moved `Probe::title_fields`); the PE sampler is a no-op natively (step 8); `os/process.h` has
       `memory_use`, `seconds_since_start` and `own_code` for the overlay and the ledgers; `dxgi_com` keeps the
       adapter/output/factory on both sides, while the HWND swap chain, tearing probe, D3DKMT version and DwmFlush
       are Windows-only.
     - 6c-5, done: the layer, XMem, `xg_xs` and the shim registry's runtime half (`registry.cpp`) link into the native
       `bootytrap`; the Vulkan device is the only one natively. Headers include `os/win32_types.h` instead of
       `<windows.h>`; `os/native/include/d3d12.h` adds DirectX-Headers' `dxguids.h` (the IIDs). `core/title_device`
       (heap placement through `__XMemAllocationHooks__`, the device before the entry point) is shared by both mains;
       `bt_host_export` reads the title's export. XMem's last error goes through larp, which the title reads. 42 → 22
       missing. The native run makes the device and serves the first XMem calls, then the title's GDK start-up
       fail-fasts (int3 at 0x145a91c21): its `LoadLibraryExW` of the game runtime finds nothing, which under Wine
       `library_loader` answers. Next: XGameRuntime and `library_loader`. Open: title memory slabs natively
       (`VK_KHR_external_memory_win32` there, `external_memory_fd` + mmap here), the window shim and the SDL surface
       (with GameInput).
     - 6c-6, done: XGameRuntime, `library_loader`, `diag_flow` and XTaskQueue natively. The task queue keeps its Win32
       paths (`XTQ_WIN32`), on larp's kernel32 thread pool: its workers are larp threads, which can run title
       callbacks, and `XTaskQueueRegisterWaiter` works on the title's event handles. `os/win32_host.h` is the host's
       kernel32/advapi32 for shims that pass calls on (Windows' there, larp's natively); `RT_CALLBACK` marks lambdas
       the title or XAsync calls (ms_abi natively). The game/overlay folders live in `platform/game_paths.cpp`. The
       native run loads the runtime through the shims (`InitializeApiImplEx2`), then stops at the first call to
       `GameInput.dll!#1` (GameInputCreate). Next: GameInput, the window shim and the SDL surface.
     - 6c-7, done: GameInput, the window shim, `os/window.cpp` and the CRT start-up/exit shims (`process.cpp`) natively.
       Native windows are `SDL_WINDOW_VULKAN`; `os::window` names the surface's instance extensions (SDL's Wayland/X11
       list natively, win32 under Wine) and makes the surface (`SDL_Vulkan_CreateSurface`). GameInput's poll thread
       delivers title callbacks, so it starts through `os::start_title_thread` (larp's TEB first, `bt_host_thread_teb`).
       The CRT shims were `__cdecl` (System V natively): now `RT_CALLBACK`, with UTF-16 argv/environment; Wine's
       `run_entry` is Windows-only, natively the title's exit ends the process. 22 → 21 missing; the native run starts
       SDL video (Wayland), loads the runtime, then stops at `XCRDAPI.dll!DStorageGetFactory`. Next: DirectStorage and
       the file system shim.
     - 6c-8, done: the file system shim and DirectStorage natively, with a native read path.
       - File system: host calls through `os::host` (larp's natively; copies and `CreateDirectoryExW`, which larp
         lacks, on std::filesystem); `join` spells each existing component as on disk (`os::existing_case`, the
         package's listings read once), so larp gets exact paths and never runs its per-component directory search.
       - DirectStorage opens its archives as `os::Reader`s on `rt::fs::resolve_read`'s path: natively an fd read with
         pread, no larp handle (larp's ReadFile takes a lock per handle, which would serialise the 24 readers).
         Compressed sources and decoded results come from a buffer pool instead of a fresh allocation per request.
       - `BOOTYTRAP_DSTORAGE_IO=uring`: reads through io_uring (`os/io_ring.h`, liburing; up to
         `BOOTYTRAP_DSTORAGE_IO_DEPTH` in flight), the pool threads only decode; anything unusual or a failed/short
         read takes the synchronous path. `BOOTYTRAP_DSTORAGE_RANDOM_READS=1`: `posix_fadvise(RANDOM)` on the archives.
       - `--self-test-os` checks the Reader, 200 concurrent io_uring reads, an EFAULT read, and the case lookup.
       - Native run: 21 → 20 missing; the title makes its DirectStorage factory and files, its D3D12 device, heaps and
         first resources, then stops: `D3D12SerializeVersionedRootSignature` went to the host's d3d12.dll under Wine
         (vkd3d-proton), and natively there is none. Next: our own RTS0 serializer.
     - 6c-9, done: our own root-signature serializer (`rt::d3d12_xs::serialize_root_signature`): a DXBC container with
       one RTS0 chunk in the PC serializer's layout and checksum, versions 1.0/1.1/1.2. Without a host d3d12.dll
       (natively) the title gets ours; `BOOTYTRAP_ROOTSIG_CHECK=1` under Wine serializes with both and logs any
       difference: step6c9 compared 64+ signatures, all byte-identical. The title never asked for a deserializer.
       `--self-test-os` round-trips a 1.2 signature through our writer and the parser the Vulkan device reads with.
       The native run then creates ~580 command lists and sets its frame interval, then goes quiet at 0.2 s
       (`runs/run-native.sh` now ends a hung run with SIGABRT, so it leaves a core with every thread's stack).
     - Native fixes after 6c-9, found run by run (step6c9n2..n8, step6c9g2):
       - `run-native.sh` gives native runs what `run-game.sh` gives Wine runs: the patched RADV and libdrm,
         `RADV_DEBUG=nofmask`, the game's Mesa cache, the switches (shaders, capture folder, ...), the shared overlay,
         the memory cap and the VRAM guard (its match pattern is now `GUARD_MATCH`).
       - Hand-built vtables the title calls (the XG texture computer, `diag_flow`'s wrappers) had no Win64 convention:
         `RT_CALLBACK`, and the XG vtable is a typed array so natively a method without it does not compile. Eight
         more such functions are in the title hooks (pad output, RPF replace, file watch, wait census): fixed with them.
       - Struct-returning COM methods: the MSVC-compiled title passes `this` then a hidden return pointer (every
         struct, 8-byte ones too); clang outside Windows takes the pointer first, so `Resource::GetDesc` wrote its
         description over the resource (caught with a hardware watchpoint, `runs/gdb-native.sh`). d3d12.h is copied
         at build time with its explicit `T* Name(T* RetVal, ...)` form selected (`tools/patch_d3d12_struct_returns.py`,
         `RT_EXPLICIT_STRUCT_RETURNS`) plus by-value wrappers; our implementations use `RT_STRUCT_METHOD`.
       - The runtime's `operator new` is on mimalloc natively too, as under Wine: the title's XMemAlloc blocks and
         the runtime's objects no longer share glibc's heap.
       - `XPersistentLocalStorageGetPath` ends with a separator (the title appends its folder names straight after
         it; also wrong under Wine); the exit shims log who ended the run; `errors.log` joins with the platform's
         separator.
       - step6c9n8: two swapchains on the Wayland window, three frames presented, the first submits, then
         `AcpHal.dll!ApuCreateHeap` (audio) stops the run. It also faulted the GPU once (SQC data, a gfx ring reset):
         natively title memory reaches the GPU by copies, without slabs; to look at once audio is in.
   - 6c-10 audio: the AcpHal/xapu/chad shims and the Rust audio crate natively. The crate's exports are
     `extern "win64"` on both builds (they were `"system"`, which is System V on Linux); XApu's result event comes from
     `src/host.rs`: windows-sys under Wine, natively larp's kernel32 through the lookup `main_native.cpp` hands over
     (`bt_audio_set_win32`), so the title's own waits see it. CMake builds the crate for the host target natively.
     step6c10n: past audio to 5.5 s, then a GPU fault (SQC data at 0x7f496308f000, a ring reset): natively XMem's
     reservations land at 0x7f... (larp's top-down mmap), outside the 76 GiB GPU window, there are no slabs (they
     need Wine's alias patch) and the native main never registers XMem's GPU page source, so the GPU reads title
     addresses nothing maps. Next step: title memory natively.
   - 6c-11 title memory natively:
     - XMem's readers (mapped/written queries, DirectStorage page I/O, the GPU page source) are connected by
       `title_device::connect_title_memory`, which both mains call; natively nobody did, so the window had no XMem
       page source.
     - Address-less reservations without `MEM_TOP_DOWN` go lowest first, as Wine places them
       (`os/native/vm_low.cpp`, behind larp.h's `VirtualAlloc` and the `VirtualAlloc2` os/vm.h uses): larp's
       `VirtualAlloc2` bounds, tried gap by gap between the mappings larp's table does not know (the title's images,
       found in /proc/self/maps after `bt_host_load`). Title memory lands in the GPU window as under Wine.
     - Slabs export a dma-buf (`VK_KHR_external_memory_fd` + `VK_EXT_external_memory_dma_buf`), one fd per slab kept
       for the process; a CPU alias is the range committed through larp (so its VirtualQuery agrees) and the dma-buf
       mapped shared over it (`os::vm::map_file_over`), unmapped by private pages back and a decommit: what Wine's
       patch 0002 does, without Wine. `bootytrap --self-test-slabs` checks it on the device (GTT and VRAM, two
       aliases of one run) without submitting work.
     - step6c11n: no GPU fault, but the title's lowest-first allocations filled the arena's first 4 GiB before the
       device reserved its layer range (1 MiB left), the 38 MiB shader-visible descriptor heap was refused and the
       title crashed on its uninitialised allocator (game+0x156c251). The layer range ([0xdfc00000, 0xffc00000), where
       Wine runs had it by chance) is now reserved before the entry point on both builds and adopted by the arena.
     - step6c11n2: no GPU fault; the 38 MiB descriptor heap on title slabs at its GPU address; save, store licence,
       intro and into the loading screen (title textures in place) when the 60 s limit ended it.
   - 6c-12 title hooks natively and two fixes from step6c12n:
     - The hooks main.cpp installed before the entry point are `rt::title_hooks::install` (core/title_hooks.cpp),
       which both mains call: file and RPF replacement, pad output, the copy ledger, the pool access/writes/roles hooks,
       the stream pager, game patches, the streamer and wait census hooks. step6c12n showed what their absence cost:
       without pool roles, stream pool pages the CPU detiles from were not placed in cached memory, and loading took
       ~4x Wine's time (32768 title textures at 169 s against 44 s), one thread copying flat out.
     - Win64 convention where the title calls in or is called: the hooks' title-function types and replacements
       (file watch, RPF replace, pad output, wait census, the streamer's texture address), and code_hooks' thunk
       callbacks (RemapFn/ObserveFn/ResultFn are RT_CALLBACK: the thunks pass rcx/rdx and keep only Win64's volatile
       registers, so an untyped observer no longer compiles natively).
     - The wait census's shims of the title's sync imports forward through `os::host` (larp's natively); the system's
       zlib for RPF entry compression; the overlay's VRAM numbers from /sys natively.
     - The presenter remakes its swapchain when the window's pixel size changes where the surface leaves the size to
       the application (Wayland never reports a resize): a window moved to another monitor was stretched.
     - step6c12n2 crashed in the title's first TLS callback: patching code restores the protection VirtualProtect
       reported, and larp reports PAGE_READWRITE for memory outside its region table (the title's images), so patched
       code pages lost execute. Natively `VirtualProtect` (os/native/vm_low.cpp) reports the real previous protection
       from /proc/self/maps there.
     - step6c12n3: in-game natively. Presets and PS5 icons replaced, pool roles on, 32768 title textures at 36 s (Wine
       44 s, step6c12n 169 s), 524-599 frames per 10 s like Wine, the swapchain remade at 2560x1404 when the window
       moved monitors. Closing the window crashed on the way out: `exit_process` was `std::exit`, whose static
       destructors ran under live threads (the label poller in a destroyed deque). Natively it is now `_Exit` after a
       flush, as ExitProcess skips the executable's destructors, and native main ends through it too.
7. **The POSIX backends** for steps 4–5; file_system.cpp on POSIX (A5).
8. **Diagnostics (A10)** last.
