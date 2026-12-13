// xmem.dll: the GDK's tracked allocator. Mapped onto the CRT's aligned heap and VirtualQueryEx.
//
// The measured ABI (docs from the clean-room spec) shows four imports:
//   XMemAlloc(size, attributes)
//   XMemFree(ptr, attributes)
//   XMemVirtualQuery(process, address, out64)
//   XMemGetWorkingSetStatistics(kind, out)   (kind 0x20000001 at all seven FSR call sites)
//
// ASSUMPTION: the attribute word is not decoded by the measured call sites (one passes 0x5e50000). Until a call
// site shows the alignment/type fields, every block is 64-byte aligned (covers cache lines and SIMD) and a size of
// zero is rounded up to one byte so the result is a stable, non-null pointer that XMemFree can release.
#include "os/fault.h"
#include "os/vm.h"
#include "diag/bvh_probe.h"
#include "diag/diag_log.h"
#include "diag/pool_access.h"
#include "memory/pool_roles.h"
#include "memory/pool_writes.h"
#include "os/win32_types.h"

#include <atomic>
#include <immintrin.h>
#include <source_location>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <iterator>
#include <set>
#include <shared_mutex>
#include <thread>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/shims.h"
#include "diag/startup_trace.h"
#include "memory/readable.h"
#include "memory/xmem_gpu.h"
#include "core/log.h"
#include "core/prof.h"
#include "core/switches.h"
#include "os/clock.h"
#include "os/process.h"
#include "os/thread.h"

namespace {

constexpr size_t kAlign = 64;
constexpr size_t kNoSize = static_cast<size_t>(-1);  // XMemFree has no size field

// bootytrap --trace FILE: the first XMemAlloc, XMemFree and XMemVirtualAlloc call for each distinct raw attribute word go to the
// startup trace as an "xmem_attributes" event (api, the word, the size for an allocation, the caller as module+RVA). The
// bits of the attribute word are not known yet; this records them from a real run without logging every allocation,
// which would fill the file. Off: one relaxed load per call.
void note_attributes(const char* api, uint64_t attributes, size_t size, const void* caller) {
    if (!rt::startup_trace::enabled()) return;
    static std::mutex mutex;
    static std::set<std::pair<std::string, uint64_t>> seen;
    {
        const std::lock_guard lock(mutex);
        if (!seen.insert({api, attributes}).second) return;
    }
    std::string fields = std::string("\"api\":\"") + api +
                         "\",\"attributes\":" + rt::startup_trace::quote(rt::startup_trace::hex(attributes));
    if (size != kNoSize) fields += ",\"size\":" + std::to_string(size);
    fields += ",\"caller\":" +
              rt::startup_trace::quote(rt::startup_trace::where(reinterpret_cast<uint64_t>(caller)));
    rt::startup_trace::event("xmem_attributes", fields);
}

// DEBUG: BOOTYTRAP_XMEM_LOG=<bytes>: every XMemAlloc/XMemAllocDefault of at least that size, and its free, as a log
// line with the block, the attributes and the caller (the FSPX hang's item array lay in memory that later held program
// code: which allocation owned it, and when it was freed)
size_t xmem_log_min() {
    static const size_t min = size_t(bootytrap::sw::get(bootytrap::sw::XMEM_LOG));
    return min;
}
std::mutex xmem_log_mutex;
std::unordered_map<void*, size_t> xmem_logged;

void* log_alloc(const char* api, void* p, size_t size, uint64_t attributes, const void* caller) {
    const size_t min = xmem_log_min();
    if (!min || size < min || !p) return p;
    {
        const std::lock_guard lock(xmem_log_mutex);
        xmem_logged[p] = size;
    }
    BT_INFO("xmem", "%s %p + 0x%zx attributes 0x%llx caller %p t %llu\n", api, p, size, (unsigned long long)attributes,
            caller, (unsigned long long)rt::os::tick_ms());
    return p;
}

void log_free(const char* api, void* p, const void* caller) {
    if (!xmem_log_min() || !p) return;
    size_t size = 0;
    {
        const std::lock_guard lock(xmem_log_mutex);
        const auto it = xmem_logged.find(p);
        if (it == xmem_logged.end()) return;
        size = it->second;
        xmem_logged.erase(it);
    }
    BT_INFO("xmem", "%s %p + 0x%zx caller %p t %llu\n", api, p, size, caller, (unsigned long long)rt::os::tick_ms());
}

// XMemAlloc blocks noted as the title's memory (rt::memory::note_title_allocation), for the switches that ask what is
// the title's: ROOT_VIEW_CLIP and COPY_LEDGER
static bool track_blocks() {
    static const bool on = bootytrap::sw::get(bootytrap::sw::ROOT_VIEW_CLIP) ||
                           !bootytrap::sw::get(bootytrap::sw::COPY_LEDGER).empty();
    return on;
}

// Blocks of a graphics memory type are always noted (the GPU-visible memory, rt::memory::gpu_visible_extent); CPU heap
// blocks only for those switches. Each memory type once in the log, with its first caller
static void* heap_alloc(size_t size, uint64_t attributes, const void* caller) {
    void* p = rt::os::aligned_alloc(size ? size : 1, kAlign);
    const bool gpu = rt::memory::xalloc_gpu(attributes);
    if (gpu || track_blocks())
        rt::memory::note_title_allocation(p, size ? size : 1, rt::memory::Owner::xmem_heap, caller, gpu);
    static std::atomic<std::uint32_t> told{0};
    const std::uint32_t type = std::uint32_t(attributes >> 29) & 0xF;
    if (!(told.fetch_or(1u << type, std::memory_order_relaxed) & (1u << type)))
        BT_INFO("xmem", "XMemAlloc memory type %u (attributes 0x%llx, %zu bytes) first from %s\n", type,
                (unsigned long long)attributes, size,
                rt::shims::module_offset(reinterpret_cast<std::uint64_t>(caller)).c_str());
    return p;
}

static void heap_free(void* p, uint64_t attributes) {
    if (rt::memory::xalloc_gpu(attributes) || track_blocks()) rt::memory::forget_title_allocation(p);
    rt::os::aligned_free(p);
}

void* __stdcall XMemAlloc(size_t size, uint64_t attributes) {
    note_attributes("XMemAlloc", attributes, size, _ReturnAddress());
    return log_alloc("XMemAlloc", heap_alloc(size, attributes, _ReturnAddress()), size, attributes, _ReturnAddress());
}

void __stdcall XMemFree(void* p, uint64_t attributes) {
    note_attributes("XMemFree", attributes, kNoSize, _ReturnAddress());
    log_free("XMemFree", p, _ReturnAddress());
    heap_free(p, attributes);
}

// XMemAllocDefault / XMemFreeDefault: the GDK's own allocator, which a title's allocation hooks (the executable's
// __XMemAllocationHooks__ export) fall back to. The retail executable's default hook node for every allocator id
// tail-calls XMemAllocDefault (RVA 0x4deb540 -> import thunk 0x5f3fd40). Same block as XMemAlloc.
void* __stdcall XMemAllocDefault(size_t size, uint64_t attributes) {
    note_attributes("XMemAllocDefault", attributes, size, _ReturnAddress());
    return log_alloc("XMemAllocDefault", heap_alloc(size, attributes, _ReturnAddress()), size, attributes, _ReturnAddress());
}

void __stdcall XMemFreeDefault(void* p, uint64_t attributes) {
    note_attributes("XMemFreeDefault", attributes, kNoSize, _ReturnAddress());
    log_free("XMemFreeDefault", p, _ReturnAddress());
    heap_free(p, attributes);
}

// Measured call sites pass a zeroed 64-byte structure. Only the MEMORY_BASIC_INFORMATION-compatible prefix is
// known: callers read at least the base and size fields. Fill that prefix from VirtualQueryEx and zero the rest.
constexpr size_t kVirtualQueryOutSize = 64;
static_assert(sizeof(MEMORY_BASIC_INFORMATION) <= kVirtualQueryOutSize,
              "the 64-byte XMemVirtualQuery output must hold MEMORY_BASIC_INFORMATION");

// Returns the number of bytes written (the VirtualQuery convention) or 0 on failure. The exact return type and the
// meaning of every output field are not fully known; callers in the package only test for success.
SIZE_T __stdcall XMemVirtualQuery(HANDLE process, const void* address, void* out) {
    if (!out) return 0;
    std::memset(out, 0, kVirtualQueryOutSize);
    if (!address) return 0;

    BT_INFO_FIRST(1, "xmem", "XMemVirtualQuery: fields after MEMORY_BASIC_INFORMATION are unknown; "
                          "the 64-byte output is zero-filled there\n");

    // A null handle means the current process.
    MEMORY_BASIC_INFORMATION info{};
    const SIZE_T written = rt::os::vm::win32::virtual_query(process, address, info);
    if (!written) return 0;

    std::memcpy(out, &info, written < kVirtualQueryOutSize ? written : kVirtualQueryOutSize);
    return written;
}

// BOOL XMemGetWorkingSetStatistics(UINT32 kind, XMEM_WORKING_SET_STATISTICS* stats). Measured at all seven call sites
// in amd_fidelityfx_upscaler_xbox.dll (1.0.2.1; calls at RVAs 0x26b3, 0x2ea1, 0x39a9, 0x7452, 0x74d2, 0x7568,
// 0x75b1): ECX is the constant 0x20000001 (its meaning is not known) and RDX points at a stack buffer (0x80 bytes
// where the frame shows it). The caller reads a 64-bit size at +8 and treats a zero return as "no data". Taking the
// pointer from the first argument wrote to address 0x20000001.
// The measured FSR sites establish argument shape, kind and the 64-bit working-set read at +8; +0's title-total memory
// limit interpretation is inferred from other Series implementations (xcl, xbox-emulator) and title engine telemetry
// sizing memory pools (RT-220). Note that if GlobalMemoryStatusEx reports 0 physical memory, XMem falls back to the
// 12 GiB title limit, whereas XSystemGetAppMemoryUsageLimit remains 0.
BOOL __stdcall XMemGetWorkingSetStatistics(uint32_t /*kind*/, void* stats) {
    if (!stats) {
        BT_INFO_FIRST(1, "xmem", "XMemGetWorkingSetStatistics(nullptr) -> FALSE\n");
        return FALSE;
    }

    const rt::os::MemoryUse use = rt::os::memory_use();
    if (!use.resident) return FALSE;

    uint64_t total_memory = 12ULL * 1024 * 1024 * 1024;
    if (const uint64_t total = rt::os::vm::memory_status().total_physical) total_memory = total;

    uint8_t* bytes = static_cast<uint8_t*>(stats);
    std::memset(bytes, 0, 16);
    std::memcpy(bytes + 0, &total_memory, sizeof(total_memory));
    uint64_t working_set = use.resident;
    std::memcpy(bytes + 8, &working_set, sizeof(working_set));
    return TRUE;
}

// The console's allocation type selects the page size with bits the host reads differently, so they are never
// forwarded as Win32 flags:
//   MEM_LARGE_PAGES (0x20000000) alone                        2 MiB pages
//   MEM_LARGE_PAGES | MEM_PHYSICAL (0x20400000)               64 KiB pages
//   MEM_4MB_PAGES (0x80000000), with or without MEM_LARGE_PAGES  4 MiB pages
// Values: the GDK's names as read in OpenScarlett (include/openscarlett/kernel/kernelx_abi.h, MIT) and xbox-emulator
// (crates/compat/xmem/src/virt.rs, GPL-3.0-or-later), which also picked this approach: on the host, MEM_LARGE_PAGES
// needs SeLockMemoryPrivilege and MEM_4MB_PAGES is rejected outright, so the shim serves every page size from
// ordinary pages and keeps what a title can see of the page size: the base is aligned to it and the region is a
// whole number of pages. The host still pages 4 KiB at a time underneath, which a title cannot observe except through
// TLB timing. Any other combination of these bits fails with ERROR_INVALID_PARAMETER.
constexpr DWORD kXmemLargePages = 0x20000000;
constexpr DWORD kXmemPhysical = 0x00400000;
constexpr DWORD kXmem64kPages = kXmemLargePages | kXmemPhysical;
constexpr DWORD kXmem4MbPages = 0x80000000;
constexpr DWORD kXmemPageModeMask = kXmem64kPages | kXmem4MbPages;
constexpr SIZE_T kXmemPageSize64k = 0x10000;
constexpr SIZE_T kXmemPageSize2M = 0x200000;
constexpr SIZE_T kXmemPageSize4M = 0x400000;
constexpr DWORD kVirtualAllocOperations = MEM_COMMIT | MEM_RESERVE | MEM_RESET | MEM_RESET_UNDO;
constexpr DWORD kXmemHostAllocationTypeMask = kVirtualAllocOperations | MEM_TOP_DOWN | MEM_WRITE_WATCH;
// Console-only allocation annotations (#3390). Preserve the caller's ordinary Win32 protection bits.
constexpr DWORD kConsoleAllocationTags = 0x10000000 | 0x40000000;  // MEM_GRAPHICS | MEM_TITLE
constexpr DWORD kConsoleProtectionTag = 0x04000000;
// The Win32 placeholder bits, as the retail executable uses them (measured, RVA 0x1e86440, the descriptor-heap pool):
//   XMemVirtualAlloc(null, 185 MiB, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER (0x42000), attributes 0x7, PAGE_NOACCESS);
//   VirtualFree(part, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER (0x8002)) four times: split into five placeholders;
//   XMemVirtualAlloc(part, size, MEM_RESERVE | MEM_REPLACE_PLACEHOLDER (0x4000) | 64 KiB pages, 0x27, 0x1004 ...);
//   XMemAllocatePhysicalPages + XMemMapPhysicalPages into the parts.
// VirtualFree is the host's, so the split is real; the reservation that replaces a placeholder is left a placeholder
// here (the physical-page mapper maps its views over placeholders). MEM_REPLACE_PLACEHOLDER outside a placeholder made
// by this shim is dropped, as before: the mapper converts a reserve-only range on first use.
constexpr DWORD kConsoleReserveHint = MEM_REPLACE_PLACEHOLDER;
// PAGE_GRAPHICS_NOACCESS (0x800) through PAGE_GRAPHICS_NOCACHE (0x40000): the GPU half of a console protection word.
constexpr DWORD kGraphicsProtectionMask = 0x0007F800;
constexpr DWORD kCpuProtectionMask = 0xFF;  // PAGE_NOACCESS .. PAGE_EXECUTE_WRITECOPY

// The guest page size the allocation type asks for, or 0 for the host's own pages. False for a combination that names
// no page size.
bool guest_page_size(DWORD allocation_type, SIZE_T& page) {
    switch (allocation_type & kXmemPageModeMask) {
        case 0: page = 0; return true;
        case kXmem64kPages: page = kXmemPageSize64k; return true;
        case kXmemLargePages: page = kXmemPageSize2M; return true;
        case kXmem4MbPages:
        case kXmem4MbPages | kXmemLargePages: page = kXmemPageSize4M; return true;
        default: return false;
    }
}

bool round_up_size(SIZE_T value, SIZE_T alignment, SIZE_T& rounded) {
    const SIZE_T max = (std::numeric_limits<SIZE_T>::max)();
    if (alignment == 0 || (alignment & (alignment - 1)) != 0 || value > max - (alignment - 1)) return false;
    rounded = (value + alignment - 1) & ~(alignment - 1);
    return true;
}

// A console protection word as the host reads it: the console tag and the GPU half (PAGE_GRAPHICS_*) are dropped,
// the CPU half and its modifiers (PAGE_GUARD, PAGE_NOCACHE, PAGE_WRITECOMBINE) are kept. Measured words: 0x801
// (graphics no-access, CPU no-access), 0x2004, 0x2404, 0x22004. A word with a GPU half and no CPU half gets
// PAGE_NOACCESS, or PAGE_READWRITE when the GPU may write: the D3D12 layer reads GPU memory from the CPU side.
DWORD host_protection(DWORD protect) {
    const DWORD graphics = protect & kGraphicsProtectionMask;
    DWORD host = protect & ~(kGraphicsProtectionMask | kConsoleProtectionTag);
    if (graphics != 0 && (host & kCpuProtectionMask) == 0) {
        const DWORD gpu_writes = PAGE_GRAPHICS_READWRITE | PAGE_GRAPHICS_EXECUTE_READWRITE;
        host |= (graphics & gpu_writes) ? PAGE_READWRITE : PAGE_NOACCESS;
    }
    return host;
}

// BOOTYTRAP_XMEM_NO_VIRTUALALLOC2 (any value) makes the aligned reservation behave as if VirtualAlloc2 were missing,
// so the test suite runs the fallback below as well (xmem_probe). The physical-page mapper's placeholders have no
// fallback and use it regardless.
bool aligned_reservations() {
    static const bool on =
        !bootytrap::sw::get(bootytrap::sw::XMEM_NO_VIRTUALALLOC2) && rt::os::vm::win32::has_virtual_alloc2();
    return on;
}

// A new region of `size` bytes (a multiple of `alignment`) whose base is a multiple of `alignment`, which is larger than
// the host's 64 KiB allocation granularity. Without VirtualAlloc2, or when it refuses the alignment parameter, reserve
// `size + alignment` to find a free range, release it and reserve the aligned part of it; another thread can take
// that range in between, so try again a bounded number of times (the method of xbox-emulator's reserve_aligned in
// crates/compat/xmem/src/sys.rs). Each region is a single host allocation, so VirtualFree(base, 0, MEM_RELEASE) and
// VirtualQuery see exactly what was returned.
void* reserve_aligned(SIZE_T size, SIZE_T alignment, DWORD host_type, DWORD protect) {
    if (aligned_reservations()) {
        if (void* p = rt::os::vm::win32::virtual_alloc_aligned(size, alignment, host_type | MEM_RESERVE, protect))
            return p;
        // Only a refused parameter can mean an older host without alignment support; anything else is final.
        if (rt::os::last_error() != ERROR_INVALID_PARAMETER) return nullptr;
    }

    if (size > (std::numeric_limits<SIZE_T>::max)() - alignment) {
        rt::os::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return nullptr;
    }
    const SIZE_T probe_size = size + alignment;
    for (int attempt = 0; attempt < 64; ++attempt) {
        void* const probe = rt::os::vm::reserve(nullptr, probe_size, {.top_down = (host_type & MEM_TOP_DOWN) != 0});
        if (!probe) return nullptr;
        const uintptr_t start = reinterpret_cast<uintptr_t>(probe);
        uintptr_t aligned = (start + alignment - 1) & ~(static_cast<uintptr_t>(alignment) - 1);
        // Top-down: take the highest aligned base inside the probe, as the host would have.
        if (host_type & MEM_TOP_DOWN) aligned = (start + alignment) & ~(static_cast<uintptr_t>(alignment) - 1);
        rt::os::vm::release(probe);
        if (void* p = rt::os::vm::win32::virtual_alloc(reinterpret_cast<void*>(aligned), size, host_type | MEM_RESERVE,
                                                       protect))
            return p;
        const DWORD error = rt::os::last_error();
        if (error != ERROR_INVALID_ADDRESS) return nullptr;  // anything but losing the race is final
    }
    rt::os::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
    return nullptr;
}

// XMemVirtualAlloc's and a title's VirtualAlloc's common part. `default_operation`: no MEM_RESERVE/MEM_COMMIT/MEM_RESET
// bit means reserve and commit (XMemVirtualAlloc); a title's VirtualAlloc requires an operation, as on Win32.
// `protect` is already in host form (host_protection).
void* console_virtual_alloc(void* address, SIZE_T size, DWORD allocation_type, DWORD protect, bool default_operation,
                            rt::memory::Owner owner, const void* caller, int gpu = -1) {
    if (size == 0) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    allocation_type &= ~kConsoleAllocationTags;
    if ((allocation_type & kConsoleReserveHint) && (allocation_type & MEM_RESERVE) &&
        ((allocation_type & kXmemPageModeMask) || !(allocation_type & MEM_COMMIT))) {
        allocation_type &= ~kConsoleReserveHint;
    }
    SIZE_T guest_page = 0;
    if (!guest_page_size(allocation_type, guest_page)) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return nullptr;
    }

    const DWORD unsupported = allocation_type & ~(kXmemHostAllocationTypeMask | kXmemPageModeMask);
    if (unsupported != 0) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return nullptr;
    }

    DWORD host_type = allocation_type & kXmemHostAllocationTypeMask;
    if ((host_type & kVirtualAllocOperations) == 0) {
        if (!default_operation) {
            rt::os::set_last_error(ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        host_type |= MEM_RESERVE | MEM_COMMIT;
    }

    const SIZE_T host_page = rt::os::vm::page_size(), host_granularity = rt::os::vm::granularity();
    const SIZE_T page_granularity = guest_page ? guest_page : host_page;
    const SIZE_T base_granularity =
        guest_page ? guest_page : ((host_type & MEM_RESERVE) ? host_granularity : host_page);
    if (page_granularity == 0 || (page_granularity & (page_granularity - 1)) != 0 || base_granularity == 0 ||
        (base_granularity & (base_granularity - 1)) != 0) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return nullptr;
    }

    if (address != nullptr) {
        // Round the range out to whole guest pages: a commit inside a 2 MiB reservation commits that whole page. The
        // page size comes from this call's bits; nothing remembers the page size a region was reserved with.
        const uintptr_t requested = reinterpret_cast<uintptr_t>(address);
        const uintptr_t max = (std::numeric_limits<uintptr_t>::max)();
        if (size > max - requested) {
            rt::os::set_last_error(ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        const uintptr_t requested_end = requested + size;
        const uintptr_t base = requested & ~(static_cast<uintptr_t>(base_granularity) - 1);
        if (requested_end > max - (static_cast<uintptr_t>(page_granularity) - 1)) {
            rt::os::set_last_error(ERROR_INVALID_PARAMETER);
            return nullptr;
        }
        const uintptr_t end = (requested_end + static_cast<uintptr_t>(page_granularity) - 1) &
                              ~(static_cast<uintptr_t>(page_granularity) - 1);
        address = reinterpret_cast<void*>(base);
        size = static_cast<SIZE_T>(end - base);
    } else if (guest_page != 0 && !round_up_size(size, page_granularity, size)) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return nullptr;
    }

    // A new region with pages coarser than the host's 64 KiB allocation granularity needs an aligned reservation.
    // (MEM_COMMIT without MEM_RESERVE and no address also makes a new region on Win32.) MEM_RESET with no address is
    // left to the host to refuse.
    if (address == nullptr && guest_page > host_granularity &&
        (host_type & (MEM_RESERVE | MEM_COMMIT))) {
        void* p = reserve_aligned(size, guest_page, host_type, protect);
        rt::memory::note_title_allocation(p, size, owner, caller, gpu);
        return p;
    }
    void* p = rt::os::vm::win32::virtual_alloc(address, size, host_type, protect);
    if (host_type & MEM_RESERVE) rt::memory::note_title_allocation(p, size, owner, caller, gpu);
    return p;
}

// bootytrap --trace FILE / stderr: the first XMemVirtualAlloc for each distinct (attributes, type, protect) word, so a
// run records what the shim was asked for without logging every call.
void note_virtual_alloc(ULONGLONG attributes, DWORD allocation_type, DWORD protect, SIZE_T size, const void* caller) {
    static std::mutex mutex;
    static std::set<std::tuple<ULONGLONG, DWORD, DWORD>> seen;
    {
        const std::lock_guard lock(mutex);
        if (!seen.insert({attributes, allocation_type, protect}).second) return;
    }
    BT_INFO("xmem", "XMemVirtualAlloc attributes 0x%llx type 0x%lx protect 0x%lx (%zu bytes)\n",
                 static_cast<unsigned long long>(attributes), static_cast<unsigned long>(allocation_type),
                 static_cast<unsigned long>(protect), static_cast<size_t>(size));
    if (!rt::startup_trace::enabled()) return;
    rt::startup_trace::event(
        "xmem_attributes",
        std::string("\"api\":\"XMemVirtualAlloc\",\"attributes\":") +
            rt::startup_trace::quote(rt::startup_trace::hex(attributes)) +
            ",\"type\":" + rt::startup_trace::quote(rt::startup_trace::hex(allocation_type)) +
            ",\"protect\":" + rt::startup_trace::quote(rt::startup_trace::hex(protect)) +
            ",\"size\":" + std::to_string(static_cast<uint64_t>(size)) + ",\"caller\":" +
            rt::startup_trace::quote(rt::startup_trace::where(reinterpret_cast<uint64_t>(caller))));
}

// The CPU protection of each range the title reserves for physical pages (XMemVirtualAlloc with MEM_PHYSICAL):
// BOOTYTRAP_SLAB_PHYSICAL=regions places a page by the region it is first mapped into
std::mutex g_physical_regions_mutex;
std::map<uintptr_t, std::pair<uintptr_t, DWORD>> g_physical_regions;  // base -> (end, protect)

void note_physical_region(void* p, SIZE_T size, DWORD protect) {
    const auto base = reinterpret_cast<uintptr_t>(p);
    std::lock_guard lock(g_physical_regions_mutex);
    g_physical_regions[base] = {base + size, protect};
}

DWORD physical_region_protect(uintptr_t va) {
    std::lock_guard lock(g_physical_regions_mutex);
    auto it = g_physical_regions.upper_bound(va);
    if (it == g_physical_regions.begin()) return 0;
    --it;
    return va < it->second.first ? it->second.second : 0;
}

namespace physical {
void* reserve_placeholder(void* address, SIZE_T size, DWORD allocation_type);
bool inside_placeholder(uintptr_t va, SIZE_T size);
void* slab_virtual_alloc(SIZE_T size, DWORD allocation_type, DWORD protect);
}  // namespace physical
bool slabs_on();

// Title allocations given a write watch the title did not ask for: the GPU copy paths (rt::xmem::title_written) read
// and reset it to copy only what the title wrote since. The title's own XMemGetWriteWatch never meets these, since an
// allocation that asked for MEM_WRITE_WATCH is left alone. BOOTYTRAP_NO_WRITE_WATCH=1 turns them off.
std::shared_mutex g_watch_mutex;
std::map<uintptr_t, SIZE_T> g_watched;  // base -> size

bool add_watches() {
    static const bool on = !bootytrap::sw::get(bootytrap::sw::NO_WRITE_WATCH);
    return on;
}

// Runs outside the physical-page regions as VirtualQuery reported them, for range_mapped: Wine computes a run's
// RegionSize by scanning every page of it, and the GPU-side reservation at 0x7800e0000 is about 23 GB (sp124: 584
// render-thread samples in VirtualQuery during loading, plus wineserver's view walks). A reserved run answers "not
// mapped" from here: a title reservation is committed only through the title's VirtualAlloc or XMemVirtualAlloc, both
// shims here, whose every call clears the cache (ReservedRuns::changed). Any other run only answers "ask the system"
// (-1), which is always right, as the title can decommit through calls that are not ours.
struct ReservedRuns {
    std::shared_mutex mutex;
    struct Run {
        uintptr_t end = 0;  // 0: nothing cached
        bool reserved = false;
    };
    std::map<uintptr_t, Run> runs;  // base -> run
    std::uint64_t seen = 0;               // the epoch `runs` belong to
    std::atomic<std::uint64_t> epoch{1};

    static ReservedRuns& get() {
        static ReservedRuns r;
        return r;
    }
    void changed() { epoch.fetch_add(1, std::memory_order_acq_rel); }
    // The cached run holding `va`; end 0 when there is none
    Run lookup(uintptr_t va) {
        std::shared_lock lock(mutex);
        if (seen != epoch.load(std::memory_order_acquire)) return {};
        auto it = runs.upper_bound(va);
        if (it == runs.begin()) return {};
        --it;
        return va < it->second.end ? it->second : Run{};
    }
    void add(uintptr_t base, uintptr_t end, bool is_reserved, std::uint64_t at_epoch) {
        std::unique_lock lock(mutex);
        const std::uint64_t now = epoch.load(std::memory_order_acquire);
        if (now != at_epoch) return;  // memory changed while VirtualQuery ran: the answer may be stale
        if (seen != now) {
            runs.clear();
            seen = now;
        }
        runs[base] = {end, is_reserved};
    }
};

// Clears the cache once the call that may change commit state has done so
struct CommitStateChange {
    CommitStateChange() { rt::memory::commit_changed(); }
    ~CommitStateChange() {
        ReservedRuns::get().changed();
        rt::memory::commit_changed();
    }
};

void* xmem_virtual_alloc(void* address, SIZE_T size, DWORD allocation_type, ULONGLONG attributes, DWORD protect,
                         const void* caller) {
    const CommitStateChange commit_state_change;
    // Host-backed support covers ordinary, 64 KiB, 2 MiB and 4 MiB guest pages (#4531). The attribute word (memory
    // type, GPU access; measured 0x3, 0x21, 0x23, 0x27, 0x181, 0x183, 0x283) has no host meaning: the host has one
    // memory pool, so it is recorded once per value and not otherwise used. #6709 accepted only its two reserve-only
    // pairs; the retail executable's static initializers also commit 2 MiB pools with the other words (#6824).
    if (size == 0) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    note_virtual_alloc(attributes, allocation_type, protect, size, caller);
    const DWORD operation = allocation_type & ~(kConsoleAllocationTags | kXmemPageModeMask);
    const int gpu = rt::memory::xmem_virtual_gpu(attributes);
    if ((operation & MEM_RESERVE_PLACEHOLDER) && (operation & MEM_RESERVE) && !(operation & MEM_COMMIT)) {
        void* p = physical::reserve_placeholder(address, size, allocation_type);
        rt::memory::note_title_allocation(p, size, rt::memory::Owner::xmem_virtual, caller, gpu);
        return p;
    }
    if ((operation & MEM_REPLACE_PLACEHOLDER) && (operation & MEM_RESERVE) && !(operation & MEM_COMMIT) && address &&
        physical::inside_placeholder(reinterpret_cast<uintptr_t>(address), size)) {
        // A reservation that replaces (part of) a placeholder: the range stays a placeholder, which is what the
        // physical-page views are mapped over.
        return address;
    }
    if (!address && (operation & MEM_RESERVE) && (operation & MEM_COMMIT) && slabs_on())
        if (void* p = physical::slab_virtual_alloc(size, allocation_type, protect)) {
            rt::memory::note_title_allocation(p, size, rt::memory::Owner::slab, caller);
            return p;
        }
    // 64 KiB guest pages are left out: the physical-page mapper maps its views over those ranges
    const bool watch = add_watches() && !address && (operation & MEM_RESERVE) && (operation & MEM_COMMIT) &&
                       !(operation & MEM_WRITE_WATCH) && (allocation_type & kXmemPageModeMask) != kXmem64kPages;
    if (watch) {
        if (void* p = console_virtual_alloc(address, size, allocation_type | MEM_WRITE_WATCH, host_protection(protect),
                                            true, rt::memory::Owner::xmem_virtual, caller, gpu)) {
            std::unique_lock lock(g_watch_mutex);
            g_watched[reinterpret_cast<uintptr_t>(p)] = size;
            return p;
        }
    }
    return console_virtual_alloc(address, size, allocation_type, host_protection(protect), true,
                                 rt::memory::Owner::xmem_virtual, caller, gpu);
}

// DEBUG: BOOTYTRAP_XMEM_BUDGET=1: every 10 s, the bytes committed in the title's GPU-visible XMemVirtualAlloc
// reservations (a PAGE_GRAPHICS_* half), by protection word and by private or mapped (physical) pages, and the
// physical pages allocated by attribute word: the budget of backing title memory with GPU memory (Phase 0.2 of the
// title-memory plan)
struct BudgetRegion {
    uintptr_t base;
    SIZE_T size;
    DWORD protect;
};
std::mutex g_budget_mutex;
std::vector<BudgetRegion> g_budget_regions;
std::map<ULONG64, ULONG64> g_budget_physical;  // attribute word -> pages

bool budget_on() {
    return bootytrap::sw::get(bootytrap::sw::XMEM_BUDGET);
}

void budget_report() {
    std::vector<BudgetRegion> regions;
    std::map<ULONG64, ULONG64> physical_pages;
    {
        std::lock_guard lock(g_budget_mutex);
        regions = g_budget_regions;
        physical_pages = g_budget_physical;
    }
    std::map<DWORD, std::pair<ULONG64, ULONG64>> by_protect;  // protect -> (private, mapped) committed bytes
    for (const BudgetRegion& r : regions) {
        for (uintptr_t at = r.base; at < r.base + r.size;) {
            const auto region = rt::os::vm::query(reinterpret_cast<void*>(at));
            if (!region) break;
            const uintptr_t end = std::min<uintptr_t>(region->base + region->size, r.base + r.size);
            if (end <= at) break;
            if (region->state == rt::os::vm::State::committed) {
                auto& slot = by_protect[r.protect];
                (region->type == rt::os::vm::Type::mapped ? slot.second : slot.first) += end - at;
            }
            at = end;
        }
    }
    std::string text;
    for (const auto& [protect, bytes] : by_protect) {
        char one[96];
        std::snprintf(one, sizeof one, " 0x%lx: %llu MiB private + %llu MiB mapped;",
                      static_cast<unsigned long>(protect),
                      (unsigned long long)(bytes.first >> 20), (unsigned long long)(bytes.second >> 20));
        text += one;
    }
    std::string phys;
    for (const auto& [attributes, pages] : physical_pages) {
        char one[64];
        std::snprintf(one, sizeof one, " 0x%llx: %llu MiB;", (unsigned long long)attributes,
                      (unsigned long long)(pages * kXmemPageSize64k >> 20));
        phys += one;
    }
    BT_INFO("xmem", "budget: GPU-visible reservations %zu, committed by protection:%s physical pages:%s\n",
            regions.size(), text.c_str(), phys.c_str());
}

void budget_note_region(void* p, SIZE_T size, DWORD protect) {
    if (!budget_on() || !p || !(protect & kGraphicsProtectionMask)) return;
    static std::once_flag started;
    {
        std::lock_guard lock(g_budget_mutex);
        g_budget_regions.push_back({reinterpret_cast<uintptr_t>(p), size, protect});
    }
    std::call_once(started, [] {
        std::thread([] { rt::os::name_this_thread("bt-xmem");
            for (;;) {
                rt::os::sleep_ms(10000);
                budget_report();
            }
        }).detach();
    });
}

void* WINAPI XMemVirtualAlloc(void* address, SIZE_T size, DWORD allocation_type, ULONGLONG attributes, DWORD protect) {
    void* p = xmem_virtual_alloc(address, size, allocation_type, attributes, protect, _ReturnAddress());
    if (!address) budget_note_region(p, size, protect);
    if (p && (allocation_type & kXmemPhysical)) note_physical_region(p, size, protect);
    if (xmem_log_min()) {
        bool watched = false;
        {
            std::shared_lock lock(g_watch_mutex);
            watched = p && g_watched.count(reinterpret_cast<uintptr_t>(p));
        }
        BT_INFO("xmem", "XMemVirtualAlloc %p + 0x%zx type 0x%lx attributes 0x%llx protect 0x%lx -> %p%s caller %p t %llu\n",
                address, size, static_cast<unsigned long>(allocation_type), (unsigned long long)attributes,
                static_cast<unsigned long>(protect), p,
                watched ? " (write watch)" : "", _ReturnAddress(), (unsigned long long)rt::os::tick_ms());
    }
    return p;
}

UINT WINAPI XMemGetWriteWatch(DWORD flags, void* base_address, SIZE_T region_size, void** addresses, ULONG_PTR* count,
                              ULONG* granularity) {
    return rt::os::vm::win32::get_write_watch(flags, base_address, region_size, addresses, count, granularity);
}

// BOOL XMemIsToolsMemAvailable(): whether the devkit's tools memory pool exists (XMEM_HEAP_TOOL). A retail console
// has none, so the title's tooling allocations take the title heap, as the GDK's example falls back to
// XMEM_HEAP_DEFAULT (features/console/memory/system-memory-tooling.md).
BOOL WINAPI XMemIsToolsMemAvailable() { return FALSE; }

UINT WINAPI XMemResetWriteWatch(void* base_address, SIZE_T region_size) {
    return rt::os::vm::win32::reset_write_watch(base_address, region_size);
}

// BOOL XMemTransferMemory(XMEM_TRANSFER_TYPE type, SIZE_T size). Its reference page and the XMEM_TRANSFER_TYPE enum
// page (gaming/gdk/docs/reference/system/xmem/{functions/xmemtransfermemory,enums/xmem_transfer_type}) are NDA
// topics on Microsoft Learn, so the shape comes from public code built against the GDK's xmem.h: Microsoft's
// XBOX-MonoGame-NetRumble sample (console/NetRumble.Bootstrap/Main.cpp) and FNA-XNA/NativeAOT-Xbox (Bootstrap/Main.cpp)
// both call `if (!XMemTransferMemory(XMemTransferTitleToSystem, additionalKernelPoolMemory))` with a `const size_t`,
// commented "Transfer additional memory to kernel pool" and "Must be multiples of 2MB sizes". So: two arguments, the
// enum (32 bits) in ECX and the size in RDX, and a zero return is failure. The public XLaunchNewGame page adds that
// "Memory transferred to the system using XMemTransferMemory (NDA topic) is persisted", and the game-save debugging
// page suggests it for E_OUTOFMEMORY "to transfer some memory to the system partition".
//
// On the console it moves budget between the title's partition and the system's. A PC has one pool and no budget
// split, so there is nothing to move: every direction and size returns TRUE and nothing is allocated or reserved. Not
// known (the pages are NDA): the numeric XMEM_TRANSFER_TYPE values, and whether the console refuses or rounds a size
// that is not a multiple of 2 MiB. Refusing would stop a title at startup (both samples return -1), while succeeding
// changes nothing here. TRUE is 1 in EAX, so it also reads as true if the real return type is a one-byte bool.
//
// bootytrap --trace FILE: the first call for each distinct (type, size) pair goes to the startup trace as an
// "xmem_transfer" event with the caller as module+RVA, so a run with the executable records the values it passes.
BOOL WINAPI XMemTransferMemory(uint32_t type, SIZE_T size) {
    BT_INFO_FIRST(1, "xmem", "XMemTransferMemory(type %u, %zu bytes): a PC has no title/system memory partition; "
                          "returning TRUE without moving anything (logged once)\n",
                          type, static_cast<size_t>(size));
    if (rt::startup_trace::enabled()) {
        static std::mutex mutex;
        static std::set<std::pair<uint32_t, uint64_t>> seen;
        bool first = false;
        {
            const std::lock_guard lock(mutex);
            first = seen.insert({type, static_cast<uint64_t>(size)}).second;
        }
        if (first) {
            rt::startup_trace::event(
                "xmem_transfer",
                "\"api\":\"XMemTransferMemory\",\"type\":" + std::to_string(type) +
                    ",\"size\":" + std::to_string(static_cast<uint64_t>(size)) + ",\"caller\":" +
                    rt::startup_trace::quote(
                        rt::startup_trace::where(reinterpret_cast<uint64_t>(_ReturnAddress()))));
        }
    }
    return TRUE;
}

// ---- Physical pages ---------------------------------------------------------------------------------------------
//
// The retail executable (1.0.2.1) imports four physical-page exports. Their shapes, read from the call sites (static
// look; nothing executed), are those of Win32's AWE functions with 64 KiB pages and no process handle:
//
//   BOOL  XMemAllocatePhysicalPages(ULONG64 attributes, ULONG_PTR* count, ULONG_PTR* pages)
//         ECX 0x180, 0x280 or 0x380 (the same family of words XMemVirtualAlloc gets); RDX points at the page count
//         (a size >> 16); R8 at an array of `count` ULONG_PTRs. Every caller requires EAX == 1 and the count unchanged,
//         and breaks (int3) otherwise (RVAs 0x1e6c22d, 0x1e866e4, 0x2216493, 0x5eb27a7).
//   PVOID XMemMapPhysicalPages(PVOID address, ULONG_PTR count, const ULONG_PTR* pages)
//         maps `count` pages at `address`, a range reserved by XMemVirtualAlloc just before (attributes 0x23 / 0x27,
//         protection 0x2004); a null `pages` unmaps (RVA 0x24730e9 and the two after it). The callers test RAX for
//         non-null (RVAs 0x1e6c295, 0x1e86738, ...).
//   BOOL  XMemMapPhysicalPagesScatter(PVOID* addresses, ULONG_PTR count, const ULONG_PTR* pages)
//         one address per page; a null `pages` unmaps them all (RVA 0xb18dde). Callers test EAX for nonzero.
//   BOOL  XMemFreePhysicalPages(ULONG_PTR count, const ULONG_PTR* pages)
//         count by value, unlike Win32's FreeUserPhysicalPages (RVAs 0x1e6c32d, 0x1e868e2, 0x2473133). The return
//         value is not tested.
//
// Host model: a physical page is a 64 KiB slice of a pagefile-backed section (one section per allocation call, so
// the pages of one call are contiguous in it), and its page number is an index into a table of those slices. Mapping
// a page puts a view of its slice at the title's address. Win32 can only map a view into a placeholder, and the
// title reserves the range with an ordinary XMemVirtualAlloc, so the first map into a reserve-only region releases it
// and reserves the same range again as one placeholder; each page then splits a 64 KiB placeholder off and replaces
// it with a view. A page can be mapped at several addresses at once, as on the console. Unmapping restores the
// placeholder.
//
// Page numbers count 4 KiB frames, as on the console: a 64 KiB page's number is a multiple of 16. The retail title
// relies on it, storing page >> 4 in 21 bits and mapping (stored << 4) (RVA 0xf2cb10..0xf2cc43); consecutive numbers
// collapsed 16 pages into one there. GPU physical addresses are not modelled.
//
// ASSUMPTIONS: the attribute word (cacheability, GPU access) has no host meaning and is ignored; pages are
// zeroed when allocated, as AllocateUserPhysicalPages does; a mapping is always PAGE_READWRITE for the CPU. Not done:
// releasing a region that holds views (VirtualFree on it fails while views remain) and committing ordinary pages into
// a region that was converted to placeholders.
// The title memory slabs (rt::xmem::set_title_slabs); none until main registers them. BOOTYTRAP_TITLE_SLABS=0 keeps
// all title memory in sections and private pages, as before.
rt::xmem::TitleSlabs g_slabs{};
bool slabs_on() {
    return bootytrap::sw::get(bootytrap::sw::TITLE_SLABS) && g_slabs.allocate;
}

std::atomic<bool> g_unslabbed_gpu{false};  // rt::xmem::note_unslabbed_gpu_memory

namespace physical {

constexpr SIZE_T kPage = kXmemPageSize64k;
constexpr ULONG_PTR kFirstPageNumber = 0x100;  // so that 0 is never a valid page
constexpr unsigned kFrameShift = 4;            // 64 KiB page = 16 frames of 4 KiB

constexpr ULONG_PTR page_number(size_t index) { return (kFirstPageNumber + index) << kFrameShift; }

struct Frame {
    HANDLE section = nullptr;  // for a slab page, its VkDeviceMemory
    ULONG64 offset = 0;
    uint32_t mappings = 0;  // views of this page that are currently mapped
    bool allocated = false;
    bool slab = false;  // a page of a GPU memory slab (title_memory.h), mapped as aliases of it
    // A streaming pool page (BOOTYTRAP_POOL_SLABS): a slab page with no memory (null section) until the title maps it,
    // its memory given back when its last CPU and GPU mapping goes
    bool pool = false;
    bool vram = false;
    std::uint32_t gpu_maps = 0;  // slot 31's mappings of it
    // A non-pool slab page untouched since it was allocated or zeroed: its memory can be swapped for another zeroed
    // page with no copy (BOOTYTRAP_SLAB_PHYSICAL=regions, on its first mapping)
    bool fresh = false;
};

struct State {
    std::mutex mutex;
    std::vector<Frame> frames;                   // (page number >> kFrameShift) - kFirstPageNumber
    std::vector<ULONG_PTR> free_pages;           // freed pages with no mapping, reused (zeroed) first
    std::map<uintptr_t, uintptr_t> regions;      // placeholder regions: base -> end
    std::unordered_map<uintptr_t, ULONG_PTR> views;  // mapped address -> page number (every page of every run)
    // Views map runs of pages: consecutive addresses showing consecutive pages of one section, one view each (a view
    // per page made Wine's address-space bookkeeping slower with every mapping: 4,136 pages took 20 s late in boot).
    std::map<uintptr_t, uintptr_t> runs;    // view base -> end
    std::map<uintptr_t, uintptr_t> pieces;  // unmapped placeholder pieces: base -> end
    std::atomic<DWORD> owner{0};            // the thread holding `mutex` (Locked), for remap_fault

    // For the D3D12 layer's sparse GPU window (rt::xmem::take_gpu_events): every section's size and a view of all of
    // it, mapped on first request and kept, which the layer imports; and the mapping changes since its last call,
    // recorded once it has asked.
    struct Section {
        ULONG64 size = 0;
        void* view = nullptr;
    };
    std::unordered_map<HANDLE, Section> sections;  // slabs too, keyed by their memory, with a view of all of each

    // Slab pages are aliases (patches/wine/0002), not views: they go into ordinary reservations, `alias_regions`
    // (base -> end and the pages aliased there now), never into placeholders. A placeholder region holding no view is
    // made an ordinary reservation when a slab page is first mapped into it, and the other way round.
    struct AliasRegion {
        uintptr_t end = 0;
        size_t pages = 0;
    };
    std::map<uintptr_t, AliasRegion> alias_regions;
    std::vector<ULONG_PTR> free_slab_pages;
    // GPU-visible XMemVirtualAlloc commits in slabs (slab_virtual_alloc): base -> its run
    std::map<uintptr_t, rt::xmem::SlabRun> private_runs;
    // The pool's own mapping (Stream_InitPhysicalPool maps every pool page at g_stream_pool_map, which the title never
    // reads and slot 31 names pool pages by): address -> page, recorded only, nothing mapped there
    std::unordered_map<uintptr_t, ULONG_PTR> pool_dir;
    std::uint64_t pool_backed[2] = {0, 0};  // pool pages with memory now: VRAM, GTT

    bool gpu_listening = false;
    std::vector<rt::xmem::GpuPageEvent> gpu_events;
    std::vector<rt::xmem::GpuPageEvent> gpu_written;  // pages pages_io wrote (va 0)
};

LONG CALLBACK remap_fault(EXCEPTION_POINTERS* info);

State& state() {
    static State* s = [] {
        auto* created = new State;  // never destroyed: remap_fault may run during process exit
        rt::os::fault::add_handler(&remap_fault);
        return created;
    }();
    return *s;
}

// The state mutex's use per call site (its line in this file): acquisitions, time waited for it, time held and the
// longest hold, for the census line every 10 s (lock_census)
struct LockSite {
    std::atomic<std::int64_t> n{0}, wait_ns{0}, hold_ns{0}, max_ns{0};
};
inline constexpr std::size_t kLockSites = 8192;
inline LockSite* lock_sites() {
    static LockSite* sites = new LockSite[kLockSites];  // never destroyed: locks may be taken during process exit
    return sites;
}
inline std::int64_t lock_clock() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The state mutex, with its owner recorded for remap_fault.
class Locked {
public:
    explicit Locked(State& s, std::source_location at = std::source_location::current())
        : s_(s), site_(at.line() % kLockSites) {
        const std::int64_t t0 = lock_clock();
        s_.mutex.lock();
        held_from_ = lock_clock();
        LockSite& site = lock_sites()[site_];
        site.n.fetch_add(1, std::memory_order_relaxed);
        site.wait_ns.fetch_add(held_from_ - t0, std::memory_order_relaxed);
        s_.owner.store(rt::os::thread_id(), std::memory_order_release);
    }
    ~Locked() {
        const std::int64_t held = lock_clock() - held_from_;
        LockSite& site = lock_sites()[site_];
        site.hold_ns.fetch_add(held, std::memory_order_relaxed);
        if (held > site.max_ns.load(std::memory_order_relaxed)) site.max_ns.store(held, std::memory_order_relaxed);
        s_.owner.store(0, std::memory_order_release);
        s_.mutex.unlock();
    }
    Locked(const Locked&) = delete;
    Locked& operator=(const Locked&) = delete;

private:
    State& s_;
    std::size_t site_;
    std::int64_t held_from_ = 0;
};

// Lock-free lookups for DirectStorage's writes (rt::xmem::va_write, pages_io), so they do not queue for the state
// mutex behind the title's remaps (XMemMapPhysicalPagesScatter held it up to 80 ms; test117: 1.6 s of the writers'
// time per 10 s went to waiting). Written only under the mutex; a reader finding nothing takes the locked path.
//
// fast_va: a title address (64 KiB page) -> its frame index + 1, with kFastAnnounce when it is a view (not the stream
// pool's directory, whose writes are not announced). Two levels: 1 GiB pieces, allocated on first use, never freed.
// fast_frames: a frame's backing as the writers need it, the host address of its bytes in the section's (or slab's)
// view kept for the life of the process, and the section and offset for the written-page events. Published by the
// locked path once it has resolved the frame, cleared wherever the backing changes; a sequence count (odd while it
// changes) lets a reader take a consistent copy. A fresh slab page is never published: its memory may still be
// swapped on its first mapping. The title does not remap a page while a DirectStorage request into it is in flight
// (on the console that would be a DMA into an unmapped page), so a request's lookups stay true for it.
inline constexpr std::uint32_t kFastAnnounce = 1u << 31;
inline constexpr std::size_t kFastPieceShift = 30, kFastPieces = std::size_t(1) << (47 - kFastPieceShift),
                             kFastPiecePages = std::size_t(1) << (kFastPieceShift - 16);
inline std::atomic<std::atomic<std::uint32_t>*>* fast_va() {
    static auto* top = new std::atomic<std::atomic<std::uint32_t>*>[kFastPieces]();  // never destroyed
    return top;
}
inline void fast_va_set(uintptr_t va, ULONG_PTR page, bool announce) {
    const std::size_t piece = va >> kFastPieceShift;
    if (piece >= kFastPieces) return;
    std::atomic<std::uint32_t>* leaf = fast_va()[piece].load(std::memory_order_acquire);
    if (!leaf) {
        leaf = new std::atomic<std::uint32_t>[kFastPiecePages]();
        fast_va()[piece].store(leaf, std::memory_order_release);
    }
    const ULONG_PTR index = (page >> kFrameShift) - kFirstPageNumber;
    leaf[(va >> 16) & (kFastPiecePages - 1)].store(
        index + 1 < kFastAnnounce ? std::uint32_t(index + 1) | (announce ? kFastAnnounce : 0) : 0,
        std::memory_order_release);
}
inline void fast_va_clear(uintptr_t va) {
    const std::size_t piece = va >> kFastPieceShift;
    if (piece >= kFastPieces) return;
    if (std::atomic<std::uint32_t>* leaf = fast_va()[piece].load(std::memory_order_acquire))
        leaf[(va >> 16) & (kFastPiecePages - 1)].store(0, std::memory_order_release);
}
// Frame index + 1 with kFastAnnounce, or 0
inline std::uint32_t fast_va_get(uintptr_t va) {
    const std::size_t piece = va >> kFastPieceShift;
    if (piece >= kFastPieces) return 0;
    const std::atomic<std::uint32_t>* leaf = fast_va()[piece].load(std::memory_order_acquire);
    return leaf ? leaf[(va >> 16) & (kFastPiecePages - 1)].load(std::memory_order_acquire) : 0;
}

struct FastFrame {
    std::atomic<std::uint32_t> seq{0};
    std::atomic<bool> announce{false};  // its writes are announced (not a non-pool slab page)
    std::atomic<std::uint8_t*> host{nullptr};
    std::atomic<HANDLE> section{nullptr};
    std::atomic<std::uint64_t> offset{0};
};
inline constexpr std::size_t kFastFrames = std::size_t(1) << 19;  // 32 GiB of 64 KiB pages
inline FastFrame* fast_frames() {
    static auto* frames = new FastFrame[kFastFrames];  // never destroyed
    return frames;
}
inline void fast_frame_store(std::size_t index, std::uint8_t* host, HANDLE section, std::uint64_t offset, bool announce) {
    if (index >= kFastFrames) return;
    FastFrame& f = fast_frames()[index];
    f.seq.fetch_add(1, std::memory_order_acq_rel);
    std::atomic_thread_fence(std::memory_order_release);
    f.host.store(host, std::memory_order_relaxed);
    f.section.store(section, std::memory_order_relaxed);
    f.offset.store(offset, std::memory_order_relaxed);
    f.announce.store(announce, std::memory_order_relaxed);
    f.seq.fetch_add(1, std::memory_order_release);
}
inline void fast_frame_clear(std::size_t index) { fast_frame_store(index, nullptr, nullptr, 0, false); }
struct FastBacking {
    std::uint8_t* host;
    HANDLE section;
    std::uint64_t offset;
    bool announce;
};
inline bool fast_frame_get(std::size_t index, FastBacking& out) {
    if (index >= kFastFrames) return false;
    const FastFrame& f = fast_frames()[index];
    const std::uint32_t before = f.seq.load(std::memory_order_acquire);
    if (before & 1) return false;
    out = {f.host.load(std::memory_order_relaxed), f.section.load(std::memory_order_relaxed),
           f.offset.load(std::memory_order_relaxed), f.announce.load(std::memory_order_relaxed)};
    std::atomic_thread_fence(std::memory_order_acquire);
    return out.host && f.seq.load(std::memory_order_relaxed) == before;
}
inline std::atomic<bool> g_gpu_listening{false};  // State::gpu_listening, for the lock-free writers

// A grace period for the lock-free writers (RCU-like): each counts itself in the epoch it started in. Before memory
// behind published frames is copied away or given back, the mutex holder clears their entries, moves the epoch on and
// waits out the writers of the old one (a copy of at most a request each). Writers starting later find no entry and
// take the locked path.
inline std::atomic<std::uint32_t> g_fast_epoch{0};
inline std::atomic<std::int32_t> g_fast_inflight[2];
struct FastPin {
    unsigned e;
    FastPin() {
        for (;;) {
            e = g_fast_epoch.load() & 1;
            g_fast_inflight[e].fetch_add(1);
            if ((g_fast_epoch.load() & 1) == e) break;
            g_fast_inflight[e].fetch_sub(1);
        }
    }
    ~FastPin() { g_fast_inflight[e].fetch_sub(1); }
    FastPin(const FastPin&) = delete;
    FastPin& operator=(const FastPin&) = delete;
};
// After fast_frame_clear of the frames concerned; the caller holds the mutex
inline void fast_quiesce() {
    const unsigned old = g_fast_epoch.fetch_add(1) & 1;
    while (g_fast_inflight[old].load() != 0) _mm_pause();
}

// Changing part of a run unmaps the run's whole view and maps the parts that stay again (unmap_range): a view cannot
// be unmapped in part, and a view per page made Wine slow. For that moment pages whose mapping does not change are
// gone, and another thread touching one (a DirectStorage worker inflating into its destination, run rd3) faults. On the
// console those pages never leave, so such a fault waits for the remap to finish and retries when the page is mapped.
LONG CALLBACK remap_fault(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info ? info->ExceptionRecord : nullptr;
    if (!r || r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
    const uintptr_t address = r->ExceptionInformation[1];
    State& s = state();
    if (s.owner.load(std::memory_order_acquire) == rt::os::thread_id()) return EXCEPTION_CONTINUE_SEARCH;
    const Locked lock(s);
    auto region = s.regions.upper_bound(address);
    if (region == s.regions.begin() || std::prev(region)->second <= address) return EXCEPTION_CONTINUE_SEARCH;
    if (!s.views.count(address & ~(uintptr_t(kPage) - 1))) return EXCEPTION_CONTINUE_SEARCH;
    BT_INFO_FIRST(8, "xmem", "a %s at %p met a page being remapped; retried after the remap\n",
                          r->ExceptionInformation[0] == 1 ? "write" : "read", reinterpret_cast<void*>(address));
    return EXCEPTION_CONTINUE_EXECUTION;
}

Frame* frame(State& s, ULONG_PTR page) {
    if ((page & ((ULONG_PTR{1} << kFrameShift) - 1)) != 0 || (page >> kFrameShift) < kFirstPageNumber) return nullptr;
    const ULONG_PTR index = (page >> kFrameShift) - kFirstPageNumber;
    if (index >= s.frames.size()) return nullptr;
    Frame& f = s.frames[index];
    return f.allocated ? &f : nullptr;
}

// A page with no mapping left that is not allocated goes back to its free list
void page_released(State& s, const Frame& f, ULONG_PTR page) {
    if (!f.allocated && f.mappings == 0 && f.section) (f.slab ? s.free_slab_pages : s.free_pages).push_back(page);
}

bool zero_frame(State& s, const Frame& f) {
    if (f.slab) {
        const auto it = s.sections.find(f.section);
        if (it == s.sections.end() || !it->second.view) return false;
        std::memset(static_cast<std::uint8_t*>(it->second.view) + f.offset, 0, kPage);
        return true;
    }
    void* view = rt::os::vm::map_view({f.section}, f.offset, kPage);
    if (!view) return false;
    std::memset(view, 0, kPage);
    rt::os::vm::unmap_view(view);
    return true;
}

void* slab_view(State& s, std::uint64_t memory);

// A pool page's memory, taken when it is first mapped: false when no slab has room
bool pool_back(State& s, Frame& f, rt::xmem::SlabPlacement placement) {
    if (f.section) return true;
    rt::xmem::SlabRun run;
    if (!g_slabs.allocate(placement, kPage, run) &&
        (placement == rt::xmem::SlabPlacement::gtt || !g_slabs.allocate(placement = rt::xmem::SlabPlacement::gtt, kPage, run))) {
        BT_WARN_FIRST(8, "xmem", "no slab page for a stream pool page\n");
        return false;
    }
    if (!slab_view(s, run.memory)) {
        g_slabs.free(run);
        return false;
    }
    f.section = reinterpret_cast<HANDLE>(run.memory);
    f.offset = run.offset;
    fast_frame_clear(std::size_t(&f - s.frames.data()));
    f.vram = placement == rt::xmem::SlabPlacement::vram;
    ++s.pool_backed[f.vram ? 0 : 1];
    return true;
}

// A pool page no view shows any more gives its memory back. The title only unmaps a page it has returned to its free
// list, and fills it again when it takes it
void pool_release(State& s, Frame& f) {
    if (!f.pool || !f.section || f.mappings || f.gpu_maps) return;
    fast_frame_clear(std::size_t(&f - s.frames.data()));
    fast_quiesce();
    g_slabs.free({reinterpret_cast<std::uint64_t>(f.section), f.offset, kPage});
    --s.pool_backed[f.vram ? 0 : 1];
    f.section = nullptr;
    f.offset = 0;
}

// The placeholder region holding [va, va + kPage), converting the ordinary reservation there on first use.
bool ensure_placeholder(State& s, uintptr_t va) {
    auto it = s.regions.upper_bound(va);
    if (it != s.regions.begin()) {
        --it;
        if (va >= it->first && va + kPage <= it->second) return true;
    }
    if (auto a = s.alias_regions.upper_bound(va); a != s.alias_regions.begin() && std::prev(a)->second.end > va) {
        --a;
        if (a->second.pages) {
            BT_WARN("xmem", "a section page mapped at 0x%llx, in a region holding slab pages\n",
                    static_cast<unsigned long long>(va));
            rt::os::set_last_error(ERROR_INVALID_ADDRESS);
            return false;
        }
        s.alias_regions.erase(a);
    }
    if (!rt::os::vm::has_placeholders()) {
        rt::os::set_last_error(ERROR_NOT_SUPPORTED);
        return false;
    }
    const auto info = rt::os::vm::query(reinterpret_cast<void*>(va));
    if (!info || info->state != rt::os::vm::State::reserved) {
        // Free address space, or committed pages that a release would destroy.
        rt::os::set_last_error(ERROR_INVALID_ADDRESS);
        return false;
    }
    // Walk the whole host allocation: every part must be reserve-only.
    const uintptr_t base = info->allocation_base;
    uintptr_t end = base;
    for (;;) {
        const auto part = rt::os::vm::query(reinterpret_cast<void*>(end));
        if (!part || part->allocation_base != base) break;
        if (part->state != rt::os::vm::State::reserved) {
            rt::os::set_last_error(ERROR_INVALID_ADDRESS);
            return false;
        }
        end = part->base + part->size;
    }
    if (!rt::os::vm::release(reinterpret_cast<void*>(base))) return false;
    void* const p = rt::os::vm::reserve_placeholder(reinterpret_cast<void*>(base), end - base);
    if (p != reinterpret_cast<void*>(base)) {
        // Another thread took the range in the gap; nothing can be done about it here.
        BT_WARN("xmem", "could not re-reserve 0x%llx..0x%llx as a placeholder (error %lu)\n",
                     static_cast<unsigned long long>(base), static_cast<unsigned long long>(end),
                     static_cast<unsigned long>(rt::os::last_error()));
        if (p) rt::os::vm::release(p);
        rt::os::set_last_error(ERROR_INVALID_ADDRESS);
        return false;
    }
    s.regions[base] = end;
    s.pieces[base] = end;
    return true;
}

bool unmap_page(State& s, uintptr_t va) {
    auto it = s.views.find(va);
    if (it == s.views.end()) return true;
    if (!rt::os::vm::unmap_to_placeholder(reinterpret_cast<void*>(va))) return false;
    const ULONG_PTR index = (it->second >> kFrameShift) - kFirstPageNumber;
    if (index < s.frames.size()) {
        Frame& f = s.frames[index];
        if (f.mappings) --f.mappings;
        // A page freed while it was mapped becomes reusable when its last view goes.
        page_released(s, f, it->second);
    }
    fast_va_clear(it->first);
    s.views.erase(it);
    return true;
}

// Maps `page` at `va` (or unmaps `va` when `page` is 0). The caller holds the lock.
bool map_page(State& s, uintptr_t va, ULONG_PTR page) {
    if (va == 0 || (va & (kPage - 1)) != 0) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return false;
    }
    Frame* f = nullptr;
    if (page != 0) {
        f = frame(s, page);
        if (!f) {
            rt::os::set_last_error(ERROR_INVALID_PARAMETER);
            return false;
        }
    }
    if (!ensure_placeholder(s, va)) return false;
    if (!unmap_page(s, va)) return false;
    if (!f) return true;

    // Split this page off its placeholder. It fails when the placeholder is exactly this page, which is fine.
    rt::os::vm::split_placeholder(reinterpret_cast<void*>(va), kPage);
    void* const view = rt::os::vm::map_into_placeholder({f->section}, f->offset, reinterpret_cast<void*>(va), kPage);
    if (view != reinterpret_cast<void*>(va)) {
        if (view) rt::os::vm::unmap_view(view);
        return false;
    }
    ++f->mappings;
    s.views[va] = page;
    fast_va_set(va, page, true);
    return true;
}

void note_physical(const char* api, ULONG64 attributes, ULONG_PTR count, const void* caller) {
    static std::mutex mutex;
    static std::set<std::pair<std::string, ULONG64>> seen;
    {
        const std::lock_guard lock(mutex);
        if (!seen.insert({api, attributes}).second) return;
    }
    BT_INFO("xmem", "%s attributes 0x%llx, %llu pages (logged once per value)\n", api,
                 static_cast<unsigned long long>(attributes), static_cast<unsigned long long>(count));
    if (!rt::startup_trace::enabled()) return;
    rt::startup_trace::event(
        "xmem_physical",
        std::string("\"api\":\"") + api + "\",\"attributes\":" +
            rt::startup_trace::quote(rt::startup_trace::hex(attributes)) +
            ",\"count\":" + std::to_string(static_cast<uint64_t>(count)) + ",\"caller\":" +
            rt::startup_trace::quote(rt::startup_trace::where(reinterpret_cast<uint64_t>(caller))));
}

// XMemVirtualAlloc(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER): a real placeholder, aligned to 64 KiB (the host's
// allocation granularity), recorded as a region so mapping into it needs no conversion.
void* reserve_placeholder(void* address, SIZE_T size, DWORD allocation_type) {
    if (!rt::os::vm::has_placeholders()) {
        rt::os::set_last_error(ERROR_NOT_SUPPORTED);
        return nullptr;
    }
    if ((reinterpret_cast<uintptr_t>(address) & (kPage - 1)) != 0) {
        rt::os::set_last_error(ERROR_INVALID_ADDRESS);
        return nullptr;
    }
    const SIZE_T rounded = (size + kPage - 1) & ~(kPage - 1);
    void* const p = rt::os::vm::reserve_placeholder(address, rounded, (allocation_type & MEM_TOP_DOWN) != 0);
    if (!p) return nullptr;
    State& s = state();
    const Locked lock(s);
    s.regions[reinterpret_cast<uintptr_t>(p)] = reinterpret_cast<uintptr_t>(p) + rounded;
    s.pieces[reinterpret_cast<uintptr_t>(p)] = reinterpret_cast<uintptr_t>(p) + rounded;
    return p;
}

bool inside_placeholder(uintptr_t va, SIZE_T size) {
    State& s = state();
    const Locked lock(s);
    if (auto a = s.alias_regions.upper_bound(va); a != s.alias_regions.begin()) {  // was a placeholder (ensure_alias_region)
        --a;
        if (va >= a->first && va + size <= a->second.end) return true;
    }
    auto it = s.regions.upper_bound(va);
    if (it == s.regions.begin()) return false;
    --it;
    return va >= it->first && va + size <= it->second;
}

void* slab_view(State& s, std::uint64_t memory);

}  // namespace physical

BOOL WINAPI XMemAllocatePhysicalPages(ULONG64 attributes, ULONG_PTR* count, ULONG_PTR* pages) {
    if (!count || (*count != 0 && !pages)) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    const ULONG_PTR wanted = *count;
    physical::note_physical("XMemAllocatePhysicalPages", attributes, wanted, _ReturnAddress());
    if (wanted == 0) return TRUE;

    physical::State& s = physical::state();
    const physical::Locked lock(s);
    // Pages the GPU reads live in a VRAM slab (docs/sparse_gpu_va.md, "Title memory slabs"), but the 6.2 GB streaming
    // pool (0x380): the GPU reads it through slot 31 alone, as textures
    const bool slab = slabs_on() && attributes != 0x380;
    if (attributes == 0x380 && slabs_on() && bootytrap::pool_roles::on()) {
        // The streaming pool: pages without memory until mapped (pool_back)
        for (ULONG_PTR i = 0; i < wanted; ++i) {
            physical::Frame f;
            f.allocated = true;
            f.slab = true;
            f.pool = true;
            s.frames.push_back(f);
            pages[i] = physical::page_number(s.frames.size() - 1);
        }
        BT_INFO("xmem", "stream pool: %llu pages, backed when the title maps them (BOOTYTRAP_POOL_SLABS)\n",
                static_cast<unsigned long long>(wanted));
        return TRUE;
    }
    std::vector<ULONG_PTR>& free_list = slab ? s.free_slab_pages : s.free_pages;
    ULONG_PTR got = 0;
    // Freed pages first, zeroed as fresh ones are.
    while (got < wanted && !free_list.empty()) {
        const ULONG_PTR page = free_list.back();
        free_list.pop_back();
        physical::Frame& f = s.frames[(page >> physical::kFrameShift) - physical::kFirstPageNumber];
        if (f.allocated || f.mappings) continue;
        if (!physical::zero_frame(s, f)) continue;
        f.allocated = true;
        f.fresh = f.slab && !f.pool;
        pages[got++] = page;
    }
    const ULONG_PTR rest = wanted - got;
    if (rest != 0) {
        if (rest > (std::numeric_limits<ULONG64>::max)() / physical::kPage) {
            *count = got;
            rt::os::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return got != 0;
        }
        const ULONG64 bytes = static_cast<ULONG64>(rest) * physical::kPage;
        rt::xmem::SlabRun run;
        // BOOTYTRAP_SLAB_PHYSICAL=gtt: in GTT, where the CPU reads them at RAM speed (VRAM: ~25 MiB/s over the BAR)
        static const bool physical_gtt = bootytrap::sw::get(bootytrap::sw::SLAB_PHYSICAL) == "gtt";
        const auto placement = physical_gtt ? rt::xmem::SlabPlacement::gtt : rt::xmem::SlabPlacement::vram;
        if (slab && g_slabs.allocate(placement, bytes, run)) {
            if (auto* view = static_cast<std::uint8_t*>(physical::slab_view(s, run.memory))) {
                std::memset(view + run.offset, 0, bytes);
                for (ULONG_PTR i = 0; i < rest; ++i) {
                    physical::Frame f;
                    f.section = reinterpret_cast<HANDLE>(run.memory);
                    f.offset = run.offset + static_cast<ULONG64>(i) * physical::kPage;
                    f.allocated = true;
                    f.slab = true;
                    f.fresh = true;
                    s.frames.push_back(f);
                    pages[got++] = physical::page_number(s.frames.size() - 1);
                }
                *count = got;
                if (budget_on()) {
                    std::lock_guard budget(g_budget_mutex);
                    g_budget_physical[attributes] += got;
                }
                return TRUE;
            }
            g_slabs.free(run);
        }
        if (slab) {
            BT_WARN_FIRST(8, "xmem", "no slab for %llu physical pages (attributes 0x%llx): a section instead\n",
                             static_cast<unsigned long long>(rest), static_cast<unsigned long long>(attributes));
        }
        if (slabs_on()) rt::xmem::note_unslabbed_gpu_memory("physical pages in a section");
        HANDLE section = static_cast<HANDLE>(rt::os::vm::create_section(bytes).handle);
        if (!section) {
            BT_WARN("xmem", "XMemAllocatePhysicalPages: no section for %llu pages (error %lu)\n",
                         static_cast<unsigned long long>(rest), static_cast<unsigned long>(rt::os::last_error()));
            *count = got;
            rt::os::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return got != 0;
        }
        // The section stays open for the life of the process: its pages are reused after XMemFreePhysicalPages.
        s.sections[section].size = bytes;
        for (ULONG_PTR i = 0; i < rest; ++i) {
            physical::Frame f;
            f.section = section;
            f.offset = static_cast<ULONG64>(i) * physical::kPage;
            f.allocated = true;
            s.frames.push_back(f);
            pages[got++] = physical::page_number(s.frames.size() - 1);
        }
    }
    *count = got;
    if (budget_on()) {
        std::lock_guard budget(g_budget_mutex);
        g_budget_physical[attributes] += got;
    }
    return TRUE;
}

BOOL WINAPI XMemFreePhysicalPages(ULONG_PTR count, const ULONG_PTR* pages) {
    if (count != 0 && !pages) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    BOOL ok = TRUE;
    for (ULONG_PTR i = 0; i < count; ++i) {
        physical::Frame* f = physical::frame(s, pages[i]);
        if (!f) {
            ok = FALSE;
            continue;
        }
        f->allocated = false;
        physical::page_released(s, *f, pages[i]);
    }
    if (!ok) rt::os::set_last_error(ERROR_INVALID_PARAMETER);
    return ok;
}

// DEBUG: how long a mapping call takes (the boot waited minutes between two steps that map pages; sp49: the game's
// thread sat in map_run for seconds while the frame waited). Views made counts MapViewOfFile3 calls, one per run of
// consecutive pages.
inline thread_local std::uint64_t t_views_made = 0;
struct MapTimer {
    const char* what;
    ULONG_PTR count;
    ULONGLONG start = rt::os::tick_ms();
    std::uint64_t views_before = t_views_made;
    ~MapTimer() {
        if (!bootytrap::sw::get(bootytrap::sw::REPORTS)) return;
        const ULONGLONG ms = rt::os::tick_ms() - start;
        static std::atomic<ULONGLONG> total_ms{0}, calls{0};
        total_ms += ms;
        const ULONGLONG n = ++calls;
        if (ms >= 50 || n % 200 == 0)
            bootytrap::diag::log("XMEM %s %llu pages: %llu ms (%llu calls, %llu ms in all)", what,
                               static_cast<unsigned long long>(count), ms, n, total_ms.load());
        if (ms >= 200)
            BT_INFO_FIRST(64, "xmem", "%s of %llu pages took %llu ms, %llu views\n", what,
                          static_cast<unsigned long long>(count), static_cast<unsigned long long>(ms),
                          static_cast<unsigned long long>(t_views_made - views_before));
    }
};

namespace physical {

// Unmaps every run that overlaps [begin, end); the parts of those runs outside it are mapped again. Each unmapped run
// leaves a placeholder piece of its own size.
bool map_run(State& s, uintptr_t va, const ULONG_PTR* pages, size_t n);

bool unmap_range(State& s, uintptr_t begin, uintptr_t end) {
    for (;;) {
        auto it = s.runs.upper_bound(begin);
        if (it != s.runs.begin() && std::prev(it)->second > begin) --it;
        if (it == s.runs.end() || it->first >= end) return true;
        const uintptr_t run_begin = it->first, run_end = it->second;
        std::vector<ULONG_PTR> keep_before, keep_after;
        for (uintptr_t a = run_begin; a < run_end; a += kPage) {
            const ULONG_PTR page = s.views[a];
            if (a < begin) keep_before.push_back(page);
            else if (a >= end) keep_after.push_back(page);
        }
        if (!rt::os::vm::unmap_to_placeholder(reinterpret_cast<void*>(run_begin))) return false;
        for (uintptr_t a = run_begin; a < run_end; a += kPage) {
            const auto v = s.views.find(a);
            const ULONG_PTR index = (v->second >> kFrameShift) - kFirstPageNumber;
            if (index < s.frames.size()) {
                Frame& f = s.frames[index];
                if (f.mappings) --f.mappings;
                page_released(s, f, v->second);
            }
            fast_va_clear(v->first);
            s.views.erase(v);
        }
        s.runs.erase(it);
        s.pieces[run_begin] = run_end;
        if (!keep_before.empty() && !map_run(s, run_begin, keep_before.data(), keep_before.size())) return false;
        if (!keep_after.empty() && !map_run(s, end, keep_after.data(), keep_after.size())) return false;
    }
}

// Maps pages[0..n) at va, va + kPage, ... as few views as the sections and placeholder pieces allow. The range must
// be unmapped (unmap_range) and inside a placeholder region.
bool map_run(State& s, uintptr_t va, const ULONG_PTR* pages, size_t n) {
    size_t done = 0;
    while (done < n) {
        const uintptr_t at = va + done * kPage;
        Frame* first = frame(s, pages[done]);
        if (!first) {
            rt::os::set_last_error(ERROR_INVALID_PARAMETER);
            return false;
        }
        auto piece = s.pieces.upper_bound(at);
        if (piece == s.pieces.begin() || std::prev(piece)->second <= at) {
            rt::os::set_last_error(ERROR_INVALID_ADDRESS);
            return false;
        }
        --piece;
        const uintptr_t piece_begin = piece->first, piece_end = piece->second;
        // The longest stretch of consecutive offsets in one section, inside this piece.
        size_t m = 1;
        while (done + m < n && at + m * kPage < piece_end) {
            Frame* f = frame(s, pages[done + m]);
            if (!f || f->section != first->section || f->offset != first->offset + m * kPage) break;
            ++m;
        }
        const uintptr_t run_end = at + m * kPage;
        ++t_views_made;
        if (at != piece_begin || run_end != piece_end)
            rt::os::vm::split_placeholder(reinterpret_cast<void*>(at), run_end - at);
        void* const view = rt::os::vm::map_into_placeholder({first->section}, first->offset,
                                                            reinterpret_cast<void*>(at), run_end - at);
        if (view != reinterpret_cast<void*>(at)) {
            if (view) rt::os::vm::unmap_view(view);
            return false;
        }
        s.pieces.erase(piece);
        if (piece_begin < at) s.pieces[piece_begin] = at;
        if (run_end < piece_end) s.pieces[run_end] = piece_end;
        s.runs[at] = run_end;
        for (size_t i = 0; i < m; ++i) {
            ++frame(s, pages[done + i])->mappings;
            s.views[at + i * kPage] = pages[done + i];
            fast_va_set(at + i * kPage, pages[done + i], true);
        }
        done += m;
    }
    return true;
}

// DEBUG: how many requested pages change anything (logged every 2 s while the title maps pages).
struct MapStats {
    uint64_t calls = 0, pages = 0, unchanged = 0, ns = 0;
    ULONGLONG last_report = 0;
};
MapStats g_map_stats;

// The frame behind a view, allocated or not
const Frame* view_frame(const State& s, ULONG_PTR page) {
    const ULONG_PTR index = (page >> kFrameShift) - kFirstPageNumber;
    return index < s.frames.size() ? &s.frames[index] : nullptr;
}

// A view of all of the slab `memory`, kept for the life of the process: what pages_io, zeroing and the D3D12 layer
// (section_view) read and write its pages through. Top-down, far above the GPU window and the title's VAs: h27's view
// landed under 4 GiB next to a thread stack, and a GPU range over that stack had the arena copy 710 MB of BAR-mapped
// VRAM from it every frame.
void* slab_view(State& s, std::uint64_t memory) {
    State::Section& section = s.sections[reinterpret_cast<HANDLE>(memory)];
    if (section.view) return section.view;
    const std::uint64_t size = g_slabs.size(memory);
    void* const at = size ? rt::os::vm::reserve(nullptr, size, {.top_down = true}) : nullptr;
    if (!at || !g_slabs.map({memory, 0, size}, at)) {
        BT_WARN("xmem", "no CPU view of a slab of %llu MiB\n", static_cast<unsigned long long>(size >> 20));
        if (at) rt::os::vm::release(at);
        s.sections.erase(reinterpret_cast<HANDLE>(memory));
        return nullptr;
    }
    section.size = size;
    section.view = at;
    return at;
}

State::AliasRegion* alias_region(State& s, uintptr_t begin, uintptr_t end) {
    auto it = s.alias_regions.upper_bound(begin);
    if (it == s.alias_regions.begin()) return nullptr;
    --it;
    return begin >= it->first && end <= it->second.end ? &it->second : nullptr;
}

// The ordinary reservation holding [begin, end) for slab aliases: recorded as an alias region on first use. A
// placeholder region there (the title reserves some as placeholders: FUN_141e86440's 185 MB) is released, holding no
// view, and reserved again as one ordinary range.
bool ensure_alias_region(State& s, uintptr_t begin, uintptr_t end) {
    if (alias_region(s, begin, end)) return true;
    if (auto r = s.regions.upper_bound(begin); r != s.regions.begin() && std::prev(r)->second > begin) {
        --r;
        const uintptr_t base = r->first, limit = r->second;
        if (end > limit) {
            rt::os::set_last_error(ERROR_INVALID_ADDRESS);
            return false;
        }
        if (auto run = s.runs.lower_bound(base); run != s.runs.end() && run->first < limit) {
            BT_WARN("xmem", "slab pages mapped at 0x%llx, in a placeholder region holding section views\n",
                    static_cast<unsigned long long>(begin));
            rt::os::set_last_error(ERROR_INVALID_ADDRESS);
            return false;
        }
        for (uintptr_t at = base; at < limit;) {
            const auto m = rt::os::vm::query(reinterpret_cast<void*>(at));
            if (!m) return false;
            if (m->state == rt::os::vm::State::free) {
                at = m->base + m->size;
                continue;
            }
            if (m->state != rt::os::vm::State::reserved ||
                !rt::os::vm::release(reinterpret_cast<void*>(m->allocation_base))) {
                BT_WARN("xmem", "could not release the placeholder at 0x%llx for slab pages (%s, error %lu)\n",
                        static_cast<unsigned long long>(at), rt::os::vm::name(m->state),
                        static_cast<unsigned long>(rt::os::last_error()));
                return false;
            }
        }
        if (rt::os::vm::reserve(reinterpret_cast<void*>(base), limit - base) != reinterpret_cast<void*>(base)) {
            BT_WARN("xmem", "could not reserve 0x%llx..0x%llx again for slab pages (error %lu)\n",
                    static_cast<unsigned long long>(base), static_cast<unsigned long long>(limit),
                    static_cast<unsigned long>(rt::os::last_error()));
            rt::os::set_last_error(ERROR_INVALID_ADDRESS);
            return false;
        }
        s.regions.erase(r);
        for (auto piece = s.pieces.lower_bound(base); piece != s.pieces.end() && piece->first < limit;)
            piece = s.pieces.erase(piece);
        s.alias_regions[base] = {limit, 0};
        return true;
    }
    const auto info = rt::os::vm::query(reinterpret_cast<void*>(begin));
    if (!info || info->state == rt::os::vm::State::free) {
        rt::os::set_last_error(ERROR_INVALID_ADDRESS);
        return false;
    }
    const uintptr_t base = info->allocation_base;
    uintptr_t limit = base;
    for (;;) {
        const auto part = rt::os::vm::query(reinterpret_cast<void*>(limit));
        if (!part || part->allocation_base != base) break;
        limit = part->base + part->size;
    }
    if (end > limit) {
        rt::os::set_last_error(ERROR_INVALID_ADDRESS);
        return false;
    }
    s.alias_regions[base] = {limit, 0};
    return true;
}

// Ends the slab aliases in [begin, end) (an alias region), in runs of consecutive aliased pages
bool alias_unmap(State& s, uintptr_t begin, uintptr_t end) {
    State::AliasRegion* region = alias_region(s, begin, end);
    for (uintptr_t a = begin; a < end;) {
        const auto v = s.views.find(a);
        if (v == s.views.end()) {
            a += kPage;
            continue;
        }
        const Frame* first = view_frame(s, v->second);
        // A run of one slab's consecutive pages (pool pages come from any slab, in any order)
        uintptr_t stop = a + kPage;
        for (;;) {
            const auto w = stop < end ? s.views.find(stop) : s.views.end();
            const Frame* f = w == s.views.end() ? nullptr : view_frame(s, w->second);
            if (!f || !first || f->section != first->section || f->offset != first->offset + (stop - a)) break;
            stop += kPage;
        }
        if (!first || !g_slabs.unmap(reinterpret_cast<std::uint64_t>(first->section), reinterpret_cast<void*>(a),
                                     stop - a))
            return false;
        for (; a < stop; a += kPage) {
            const auto w = s.views.find(a);
            const ULONG_PTR index = (w->second >> kFrameShift) - kFirstPageNumber;
            fast_va_clear(w->first);
            s.views.erase(w);
            if (region && region->pages) --region->pages;
            if (index < s.frames.size()) {
                Frame& f = s.frames[index];
                if (f.mappings) --f.mappings;
                page_released(s, f, (kFirstPageNumber + index) << kFrameShift);
                pool_release(s, f);
            }
        }
    }
    return true;
}

// Aliases slab pages[0..n) at va, va + kPage, ... (inside an alias region), one map per run of consecutive offsets of
// one slab. What was aliased there is replaced.
// BOOTYTRAP_SLAB_PHYSICAL=regions: physical pages outside the stream pool are allocated in VRAM, and on their first
// mapping the region's protection decides. The title maps them into regions it reserved with a CPU protection; a
// cached one (no PAGE_WRITECOMBINE) is memory it reads on the CPU, as the 100 MiB 0x2004 part of its descriptor-heap
// pool (FUN_141e86440) that the draw-list builder walks every frame: those pages move to GTT, where the CPU reads at
// RAM speed (VRAM over the BAR: ~25 MiB/s; sp642 IBS ~17.8k cycles a load). Write-combined regions (the 2.2 GB
// transient memory, the 47 MiB 0x2404 part) stay in VRAM, for the GPU: all of them in GTT quadrupled GPU time (sp644).
// Only fresh pages move (zero, never mapped or written), so nothing is copied; those mapped in one call share one run.
bool rehome_fresh_pages(State& s, const uintptr_t* vas, const ULONG_PTR* pages, size_t n) {
    static const bool on = bootytrap::sw::get(bootytrap::sw::SLAB_PHYSICAL) == "regions";
    if (!on) return true;
    std::vector<Frame*> move;
    for (size_t k = 0; k < n; ++k) {
        Frame* f = frame(s, pages[k]);
        if (!f || !f->slab || f->pool || !f->fresh) continue;
        f->fresh = false;
        const DWORD protect = physical_region_protect(vas[k]);
        // GPU-read-only cached parts (0x1004) are descriptor-heap pages the layer moves to GTT itself, with a copy,
        // once the title places the heap (move_slab_frames_to_gtt): left to that
        constexpr DWORD kGraphicsReadOnly = 0x1000;
        if (protect && !(protect & PAGE_WRITECOMBINE) && !(protect & kGraphicsReadOnly) &&
            (protect & 0xFF) != PAGE_NOACCESS)
            move.push_back(f);
    }
    if (move.empty()) return true;
    rt::xmem::SlabRun run;
    if (!g_slabs.allocate(rt::xmem::SlabPlacement::gtt, move.size() * kPage, run)) {
        BT_WARN_FIRST(8, "xmem", "no GTT for %zu physical pages of a cached region: they stay in VRAM\n", move.size());
        return true;
    }
    auto* view = static_cast<std::uint8_t*>(slab_view(s, run.memory));
    if (!view) {
        g_slabs.free(run);
        return true;
    }
    std::memset(view + run.offset, 0, move.size() * kPage);
    for (size_t k = 0; k < move.size(); ++k) {
        g_slabs.free({reinterpret_cast<std::uint64_t>(move[k]->section), move[k]->offset, kPage});
        move[k]->section = reinterpret_cast<HANDLE>(run.memory);
        move[k]->offset = run.offset + k * kPage;
        fast_frame_clear(std::size_t(move[k] - s.frames.data()));
    }
    static std::atomic<std::uint64_t> moved{0};
    const std::uint64_t total = moved.fetch_add(move.size(), std::memory_order_relaxed) + move.size();
    BT_INFO_FIRST(64, "xmem", "physical pages at 0x%llx (+%zu in this map, protect 0x%lx) in GTT: a CPU-cached "
                  "region; %llu MiB so far\n", static_cast<unsigned long long>(vas[0]), move.size(),
                  static_cast<unsigned long>(physical_region_protect(vas[0])),
                  static_cast<unsigned long long>(total >> 4));
    return true;
}

bool alias_map_run(State& s, uintptr_t va, const ULONG_PTR* pages, size_t n) {
    State::AliasRegion* region = alias_region(s, va, va + n * kPage);
    if (!region) {
        rt::os::set_last_error(ERROR_INVALID_ADDRESS);
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        const auto v = s.views.find(va + i * kPage);
        if (v == s.views.end()) continue;
        const ULONG_PTR page = v->second;
        fast_va_clear(v->first);
        s.views.erase(v);
        if (region->pages) --region->pages;
        const ULONG_PTR index = (page >> kFrameShift) - kFirstPageNumber;
        if (index < s.frames.size()) {
            Frame& f = s.frames[index];
            if (f.mappings) --f.mappings;
            page_released(s, f, page);
            // Its memory may serve a page mapped below: the alias there is replaced before anything reads it
            if (f.pool && f.mappings == 0 && f.gpu_maps == 0) {
                bool mapped_again = false;
                for (size_t k = 0; k < n && !mapped_again; ++k) mapped_again = pages[k] == page;
                if (!mapped_again) pool_release(s, f);
            }
        }
    }
    for (size_t done = 0; done < n;) {
        const Frame* first = frame(s, pages[done]);
        if (!first || !first->slab) {
            rt::os::set_last_error(ERROR_INVALID_PARAMETER);
            return false;
        }
        size_t m = 1;
        while (done + m < n) {
            const Frame* f = frame(s, pages[done + m]);
            if (!f || f->section != first->section || f->offset != first->offset + m * kPage) break;
            ++m;
        }
        const uintptr_t at = va + done * kPage;
        if (!g_slabs.map({reinterpret_cast<std::uint64_t>(first->section), first->offset, m * kPage},
                         reinterpret_cast<void*>(at))) {
            BT_WARN("xmem", "alias map of %zu slab pages at 0x%llx failed\n", m, static_cast<unsigned long long>(at));
            rt::os::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return false;
        }
        for (size_t i = 0; i < m; ++i) {
            ++frame(s, pages[done + i])->mappings;
            s.views[at + i * kPage] = pages[done + i];
            fast_va_set(at + i * kPage, pages[done + i], true);
            ++region->pages;
        }
        done += m;
    }
    return true;
}

// XMemVirtualAlloc(null, MEM_RESERVE | MEM_COMMIT) of memory the GPU reads or writes (a PAGE_GRAPHICS_* access bit),
// in a slab: reserved as before, then all of it aliased to a zeroed slab run, which the window binds at the same VAs.
// Coherent memory (PAGE_GRAPHICS_COHERENT) goes to GTT, the rest to VRAM. Measured (h24): 0x2404 2.2 GB and 0x22004
// 2.3 GB, a few calls, made once. Null when the protection has no GPU access or no slab can take it (the caller then
// allocates as before). Not done: the title freeing them (VirtualFree is the host's), which would leave the run in
// use and bound.
void* slab_virtual_alloc(SIZE_T size, DWORD allocation_type, DWORD protect) {
    constexpr DWORD kGpuAccess = 0x1000 | 0x2000 | 0x4000 | 0x8000 | 0x10000;  // PAGE_GRAPHICS_READONLY ..
    constexpr DWORD kGpuCoherent = 0x20000;                                      // PAGE_GRAPHICS_COHERENT
    if (!(protect & kGpuAccess)) return nullptr;
    SIZE_T guest_page = 0;
    if (!guest_page_size(allocation_type, guest_page)) return nullptr;
    SIZE_T bytes = 0;
    if (!round_up_size(size, std::max<SIZE_T>(guest_page, kPage), bytes)) return nullptr;
    // BOOTYTRAP_SLAB_HEAPS=gtt: all of them in GTT (while the copy paths still hold VRAM)
    static const bool all_gtt = bootytrap::sw::get(bootytrap::sw::SLAB_HEAPS) == "gtt";
    const auto placement =
        (all_gtt || (protect & kGpuCoherent)) ? rt::xmem::SlabPlacement::gtt : rt::xmem::SlabPlacement::vram;
    rt::xmem::SlabRun run;
    if (!g_slabs.allocate(placement, bytes, run)) {
        BT_WARN("xmem", "no slab for %zu MiB of GPU memory (protect 0x%lx)\n", bytes >> 20,
                static_cast<unsigned long>(protect));
        rt::xmem::note_unslabbed_gpu_memory("a GPU heap without a slab");
        return nullptr;
    }
    void* const p = console_virtual_alloc(nullptr, bytes, allocation_type & ~MEM_COMMIT, PAGE_READWRITE, true,
                                          rt::memory::Owner::slab, nullptr);
    if (!p || !g_slabs.map(run, p)) {
        BT_WARN("xmem", "could not alias %zu MiB of GPU memory (protect 0x%lx) at %p\n", bytes >> 20,
                static_cast<unsigned long>(protect), p);
        rt::xmem::note_unslabbed_gpu_memory("a GPU heap not aliased to its slab");
        if (p) rt::os::vm::release(p);
        g_slabs.free(run);
        return nullptr;
    }
    std::memset(p, 0, bytes);
    State& s = state();
    const Locked lock(s);
    s.private_runs[reinterpret_cast<uintptr_t>(p)] = run;
    if (s.gpu_listening)
        for (std::uint64_t at = 0; at < bytes; at += kPage)
            s.gpu_events.push_back(
                {reinterpret_cast<uintptr_t>(p) + at, reinterpret_cast<void*>(run.memory), run.offset + at, true});
    BT_INFO("xmem", "GPU memory %p + %zu MiB (protect 0x%lx) in a %s slab\n", p, bytes >> 20,
            static_cast<unsigned long>(protect),
            placement == rt::xmem::SlabPlacement::gtt ? "GTT" : "VRAM");
    return p;
}

// Maps (or, where pages[i] is 0, unmaps) each pages[i] at vas[i], grouping consecutive addresses into runs.
bool map_pages(State& s, const uintptr_t* vas, const ULONG_PTR* pages, size_t count) {
    const bool reports = bootytrap::sw::get(bootytrap::sw::REPORTS);
    if (reports) {
        MapStats& m = g_map_stats;
        ++m.calls;
        m.pages += count;
        for (size_t i = 0; i < count; ++i) {
            const auto v = s.views.find(vas[i]);
            const ULONG_PTR want = pages ? pages[i] : 0;
            if (want ? (v != s.views.end() && v->second == want) : v == s.views.end()) ++m.unchanged;
        }
        const ULONGLONG now = rt::os::tick_ms();
        if (now - m.last_report >= 2000) {
            m.last_report = now;
            BT_DEBUG("xmem map stats", "%llu calls, %llu pages, %llu unchanged (%.0f%%), %.0f ms in all; "
                         "%zu views\n",
                         (unsigned long long)m.calls, (unsigned long long)m.pages, (unsigned long long)m.unchanged,
                         m.pages ? 100.0 * double(m.unchanged) / double(m.pages) : 0.0, double(m.ns) / 1e6,
                         s.runs.size());
        }
    }
    const std::int64_t t0 = reports ? rt::os::qpc() : 0;
    struct Done {
        std::int64_t t0;
        bool on;
        ~Done() {
            if (!on) return;
            g_map_stats.ns += uint64_t(rt::os::qpc_seconds(rt::os::qpc() - t0) * 1e9);
        }
    } done_timer{t0, reports};
    enum class Kind { unmap, section, slab };
    const auto kind_of = [&](size_t k) {
        if (!pages || pages[k] == 0) return Kind::unmap;
        const Frame* f = frame(s, pages[k]);
        return f && f->slab ? Kind::slab : Kind::section;
    };
    std::vector<bool> was_slab;
    // A stream pool page's CPU-view mapping is not bound into the window: the GPU reads pool pages through the GPU
    // view (slot 31) only, and each bind is a page-table update (sp520: binds 6.7 ms a frame)
    std::vector<bool> was_pool;
    for (size_t i = 0; i < count;) {
        size_t j = i + 1;
        const Kind kind = kind_of(i);
        while (j < count && vas[j] == vas[j - 1] + kPage && kind_of(j) == kind) ++j;
        const uintptr_t begin = vas[i], end = vas[j - 1] + kPage;
        if (begin == 0 || (begin & (kPage - 1)) != 0) {
            rt::os::set_last_error(ERROR_INVALID_PARAMETER);
            return false;
        }
        if (s.gpu_listening) {
            was_slab.assign(j - i, false);
            was_pool.assign(j - i, false);
            for (size_t k = i; k < j; ++k)
                if (const auto v = s.views.find(vas[k]); v != s.views.end())
                    if (const Frame* f = view_frame(s, v->second); f && f->slab) {
                        was_slab[k - i] = true;
                        was_pool[k - i] = f->pool;
                    }
        }
        if (kind == Kind::slab) {
            rehome_fresh_pages(s, vas + i, pages + i, j - i);
            for (size_t k = i; k < j; ++k) {
                Frame* f = frame(s, pages[k]);
                if (f->pool && !f->section &&
                    !pool_back(s, *f, bootytrap::pool_roles::placement_for_cpu(vas[k]))) {
                    rt::os::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
                    return false;
                }
            }
            if (!ensure_alias_region(s, begin, end) || !alias_map_run(s, begin, pages + i, j - i)) return false;
        } else if (kind == Kind::unmap && alias_region(s, begin, end)) {
            if (!alias_unmap(s, begin, end)) return false;
        } else {
            for (uintptr_t a = begin; a < end; a += kPage)
                if (!ensure_placeholder(s, a)) return false;
            if (!unmap_range(s, begin, end)) return false;
            if (kind == Kind::section && !map_run(s, begin, pages + i, j - i)) return false;
        }
        if (s.gpu_listening) {
            for (size_t k = i; k < j; ++k) {
                const Frame* f = kind == Kind::unmap ? nullptr : frame(s, pages[k]);
                if (kind == Kind::slab && f->pool) continue;
                if (kind == Kind::slab) s.gpu_events.push_back({vas[k], f->section, f->offset, true});
                else if (was_slab[k - i] && was_pool[k - i]) continue;
                else if (was_slab[k - i]) s.gpu_events.push_back({vas[k], nullptr, 0, true});
                else s.gpu_events.push_back({vas[k], f ? f->section : nullptr, f ? f->offset : 0});
            }
        }
        i = j;
    }
    return true;
}

}  // namespace physical

PVOID WINAPI XMemMapPhysicalPages(PVOID address, ULONG_PTR count, const ULONG_PTR* pages) {
    const MapTimer timer{"MapPhysicalPages", count};
    const uintptr_t base = reinterpret_cast<uintptr_t>(address);
    if (!address || count > ((std::numeric_limits<uintptr_t>::max)() - base) / physical::kPage) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return nullptr;
    }
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    if (pages && count) {
        // The pool's own mapping at g_stream_pool_map: recorded, not mapped (its pages get memory where the title
        // maps them for use)
        const physical::Frame* first = physical::frame(s, pages[0]);
        if (first && first->pool) {
            for (ULONG_PTR i = 0; i < count; ++i) {
                s.pool_dir[base + i * physical::kPage] = pages[i];
                physical::fast_va_set(base + i * physical::kPage, pages[i], false);
            }
            BT_INFO("xmem", "stream pool pages recorded at %p (%llu), not mapped there\n", address,
                    static_cast<unsigned long long>(count));
            return address;
        }
    }
    std::vector<uintptr_t> vas(count);
    for (ULONG_PTR i = 0; i < count; ++i) vas[i] = base + i * physical::kPage;
    if (!physical::map_pages(s, vas.data(), pages, count)) {
        const DWORD error = rt::os::last_error();
        BT_DEBUG("xmem", "XMemMapPhysicalPages(0x%llx, %llu) failed (error %lu)\n",
                     static_cast<unsigned long long>(base), static_cast<unsigned long long>(count),
                     static_cast<unsigned long>(error));
        rt::os::set_last_error(error);
        return nullptr;
    }
    return address;
}

BOOL WINAPI XMemMapPhysicalPagesScatter(PVOID* addresses, ULONG_PTR count, const ULONG_PTR* pages) {
    const MapTimer timer{"MapPhysicalPagesScatter", count};
    if (count != 0 && !addresses) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return FALSE;
    }
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    if (!physical::map_pages(s, reinterpret_cast<const uintptr_t*>(addresses), pages, count)) {
        const DWORD error = rt::os::last_error();
        BT_DEBUG("xmem", "XMemMapPhysicalPagesScatter(%llu pages) failed (error %lu)\n",
                     static_cast<unsigned long long>(count), static_cast<unsigned long>(error));
        rt::os::set_last_error(error);
        return FALSE;
    }
    if (bootytrap::pool_access::on())  // DEBUG: BOOTYTRAP_POOL_ACCESS
        for (ULONG_PTR i = 0; i < count; ++i)
            bootytrap::pool_access::note(true, reinterpret_cast<std::uintptr_t>(addresses[i]), pages && pages[i] != 0);
    if (bootytrap::pool_writes::on())
        for (ULONG_PTR i = 0; i < count; ++i)
            bootytrap::pool_writes::note(true, reinterpret_cast<std::uintptr_t>(addresses[i]), pages && pages[i] != 0);
    return TRUE;
}

// kernel32!VirtualAlloc as a title calls it. The console's allocation type has two bits of its own, MEM_GRAPHICS
// (0x10000000, memory the GPU reads) and MEM_TITLE (0x40000000, the title's own heap). On a PC the host rejects both
// with ERROR_INVALID_PARAMETER (measured on Windows 11 26200: VirtualAlloc(NULL, 64 KiB, MEM_COMMIT | MEM_RESERVE |
// 0x10000000, PAGE_READWRITE) returns NULL; so does 0x40000000), so an engine allocating its heaps this way gets
// NULL at boot. Both are hints about where the memory lives; the host has no such split, so they are dropped and
// the rest is passed through, as are the console protection tag (0x04000000) and the PAGE_GRAPHICS_* half of the
// protection. A page-size request (MEM_LARGE_PAGES or MEM_4MB_PAGES, see above) is the console's, not the host's
// MEM_LARGE_PAGES, which needs SeLockMemoryPrivilege: it goes through XMemVirtualAlloc's page handling, keeping
// Win32's rule that an operation is required. MEM_PHYSICAL without MEM_LARGE_PAGES is passed through. Not done:
// whether graphics memory has to come from an arena the D3D12 layer can see (#313).
LPVOID WINAPI TitleVirtualAlloc(LPVOID address, SIZE_T size, DWORD allocation_type, DWORD protect) {
    const CommitStateChange commit_state_change;
    const DWORD console_type = allocation_type, console_protect = protect;
    {  // DEBUG: each combination of the console bits the title asks for, once (first 32)
        static std::mutex mutex;
        static std::set<std::pair<DWORD, DWORD>> seen;
        std::lock_guard lock(mutex);
        if (seen.size() < 32 && seen.insert({console_type, console_protect}).second)
            BT_INFO("xmem", "VirtualAlloc from the title: type 0x%lx protect 0x%lx, %zu KiB, from %s\n",
                    static_cast<unsigned long>(console_type),
                    static_cast<unsigned long>(console_protect), size >> 10,
                    rt::shims::module_offset(reinterpret_cast<std::uint64_t>(_ReturnAddress())).c_str());
    }
    allocation_type &= ~kConsoleAllocationTags;
    protect = host_protection(protect);
    // BOOTYTRAP_VIRTUALALLOC_SLABS: memory the title marks for the GPU (MEM_GRAPHICS, or a PAGE_GRAPHICS_*
    // protection) in a slab, as XMemVirtualAlloc's: the window binds it, no copies (sp517: 1 MiB allocations at
    // 0x100000000.. copied ~95 MB/s). MEM_GRAPHICS alone is memory the CPU writes for the GPU: GTT
    static const bool graphics_slabs = bootytrap::sw::get(bootytrap::sw::VIRTUALALLOC_SLABS);
    if (graphics_slabs && slabs_on() && !address &&
        (allocation_type & (MEM_RESERVE | MEM_COMMIT)) == (MEM_RESERVE | MEM_COMMIT) &&
        !(allocation_type & (kXmemLargePages | kXmem4MbPages)) &&
        ((console_type & 0x10000000) || (console_protect & kGraphicsProtectionMask))) {
        DWORD gpu = console_protect;
        if (!(gpu & kGraphicsProtectionMask)) gpu |= 0x2000 | 0x20000;  // PAGE_GRAPHICS_READWRITE | COHERENT
        if (void* p = physical::slab_virtual_alloc(size, allocation_type, gpu)) return p;
    }
    if (allocation_type & (kXmemLargePages | kXmem4MbPages)) {
        return console_virtual_alloc(address, size, allocation_type, protect, false, rt::memory::Owner::title_virtual,
                                     _ReturnAddress());
    }
    void* p = rt::os::vm::win32::virtual_alloc(address, size, allocation_type, protect);
    if (allocation_type & MEM_RESERVE)
        rt::memory::note_title_allocation(p, size, rt::memory::Owner::title_virtual, _ReturnAddress());
    return p;
}

// kernel32!VirtualFree as a title calls it: the host's, with the commit-state caches told (copy_readable's
// readable ranges, ReservedRuns) and a released allocation of the title's VirtualAlloc forgotten
BOOL WINAPI TitleVirtualFree(LPVOID address, SIZE_T size, DWORD free_type) {
    const CommitStateChange commit_state_change;
    const BOOL ok = rt::os::vm::win32::virtual_free(address, size, free_type);
    if (ok && (free_type & MEM_RELEASE)) rt::memory::forget_title_allocation(address, rt::memory::Owner::title_virtual);
    return ok;
}

}  // namespace

namespace rt::xmem {

// Whether the title may have written [va, va + size) since the last call for it, resetting the watch on the 4 KiB
// pages it reports. True for memory without a watch of this shim, so callers copy as they always did
bool title_written(std::uint64_t va, std::uint64_t size) {
    BT_SECTION("title_written");
    {
        std::shared_lock lock(g_watch_mutex);
        auto it = g_watched.upper_bound(static_cast<uintptr_t>(va));
        if (it == g_watched.begin()) return true;
        --it;
        if (va + size > it->first + it->second) return true;
    }
    void* pages[256];
    std::size_t count = std::size(pages);
    if (!rt::os::vm::written_pages(reinterpret_cast<void*>(va), static_cast<std::size_t>(size), true, pages, count))
        return true;
    return count != 0;
}

// 1: every page of [va, va + size) is mapped (committed); 0: one is not. Inside the title's physical page regions from
// the shim's own records, elsewhere from the system's commit state (reserved runs cached, ReservedRuns): VirtualQuery
// on a large reservation walks all of it in Wine (get_vprot_range_size, 3 fps in run checkbox3 when asked at every
// submit).
int range_mapped(std::uint64_t va, std::uint64_t size) {
    {
        physical::State& s = physical::state();
        const physical::Locked lock(s);
        const auto inside = [&](uintptr_t& end) {
            if (auto r = s.regions.upper_bound(uintptr_t(va)); r != s.regions.begin() && std::prev(r)->second > va) {
                end = std::prev(r)->second;
                return true;
            }
            if (auto a = s.alias_regions.upper_bound(uintptr_t(va));
                a != s.alias_regions.begin() && std::prev(a)->second.end > va) {
                end = std::prev(a)->second.end;
                return true;
            }
            return false;
        };
        if (uintptr_t region_end = 0; inside(region_end)) {
            if (va + size <= region_end) {
                for (uintptr_t page = uintptr_t(va) & ~(uintptr_t(physical::kPage) - 1); page < va + size;
                     page += physical::kPage)
                    if (!s.views.count(page)) return 0;
                return 1;
            }
        }
    }
    // Not inside one physical-page region. A range wholly inside a reserved run is not mapped (0); anything else is
    // the caller's to check (-1), as before. Runs VirtualQuery reported are cached per epoch (ReservedRuns): the
    // reserved ones answer 0 without asking again, the others answer -1 without a query of ours
    static auto& queries = bootytrap::stats::named("range_mapped.virtual_queries");
    static auto& cached = bootytrap::stats::named("range_mapped.cached");
    ReservedRuns& reserved = ReservedRuns::get();
    if (const auto run = reserved.lookup(uintptr_t(va)); run.end) {
        cached.fetch_add(1, std::memory_order_relaxed);
        return run.reserved && va + size <= run.end ? 0 : -1;
    }
    const std::uint64_t epoch = reserved.epoch.load(std::memory_order_acquire);
    queries.fetch_add(1, std::memory_order_relaxed);
    const auto region = rt::os::vm::query(reinterpret_cast<void*>(va));
    if (!region) return -1;
    const uintptr_t base = region->base;
    const uintptr_t next = base + region->size;
    if (next <= base) return -1;
    const bool is_reserved = region->state == rt::os::vm::State::reserved;
    reserved.add(base, next, is_reserved, epoch);
    return is_reserved && va + size <= next ? 0 : -1;
}

// Copies `size` bytes between `data` and the physical pages `pages` (64 KiB each, as XMemAllocatePhysicalPages numbers
// them), starting `offset` bytes into the first: DirectStorage requests whose destination or source is a page array.
// False for a page that is not allocated.
void take_gpu_events(std::vector<GpuPageEvent>& out) {
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    if (!s.gpu_listening) {
        s.gpu_listening = true;
        physical::g_gpu_listening.store(true, std::memory_order_release);
        for (const auto& [va, page] : s.views) {
            const physical::Frame* f = physical::frame(s, page);
            if (!f) {
                // Freed while mapped: the view still shows the page.
                const ULONG_PTR index = (page >> physical::kFrameShift) - physical::kFirstPageNumber;
                if (index >= s.frames.size()) continue;
                f = &s.frames[index];
            }
            if (f->pool) continue;  // CPU-view pool pages: not bound (map_pages)
            out.push_back({va, f->section, f->offset, f->slab});
        }
        for (const auto& [base, run] : s.private_runs)
            for (std::uint64_t at = 0; at < run.bytes; at += physical::kPage)
                out.push_back({base + at, reinterpret_cast<void*>(run.memory), run.offset + at, true});
        return;
    }
    out.insert(out.end(), s.gpu_events.begin(), s.gpu_events.end());
    s.gpu_events.clear();
}

void note_unslabbed_gpu_memory(const char* why) {
    if (!g_unslabbed_gpu.exchange(true, std::memory_order_acq_rel))
        BT_WARN("xmem", "GPU-visible title memory outside the slabs (%s): title memory syncs run at every submit "
                "from now on\n", why);
}

bool unslabbed_gpu_memory() { return g_unslabbed_gpu.load(std::memory_order_acquire); }

bool slabs_active() { return slabs_on(); }

// The stream pager's arena (memory/stream_pager.cpp): its pages are bound as the title maps them and unbound
// otherwise (the window follows through the page events), so none of it is ever copied, backed now or not
std::atomic<std::uint64_t> g_stream_arena_first{0}, g_stream_arena_end{0};

void set_stream_arena(std::uint64_t va, std::uint64_t bytes) {
    g_stream_arena_first.store(va, std::memory_order_relaxed);
    g_stream_arena_end.store(va + bytes, std::memory_order_release);
}

bool slab_backed(std::uint64_t va, std::uint64_t size) {
    if (!size || !g_slabs.allocate) return false;
    if (size > UINT64_MAX - va) return false;
    const auto arena_end = g_stream_arena_end.load(std::memory_order_acquire);
    if (arena_end && va >= g_stream_arena_first.load(std::memory_order_relaxed) && va + size <= arena_end) return true;
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    const auto end = va + size;
    for (uintptr_t page = uintptr_t(va) & ~(uintptr_t(physical::kPage) - 1); page < end;) {
        if (auto r = s.private_runs.upper_bound(page); r != s.private_runs.begin()) {
            --r;
            const auto next = r->first + r->second.bytes;
            if (page < next) {
                page = next;
                continue;
            }
        }
        const auto v = s.views.find(page);
        if (v == s.views.end()) return false;
        const physical::Frame* f = physical::view_frame(s, v->second);
        if (!f || !f->slab) return false;
        page += physical::kPage;
    }
    return true;
}

void set_title_slabs(const TitleSlabs& slabs) {
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    g_slabs = slabs;
    BT_INFO("xmem", "title memory slabs %s\n", slabs_on() ? "on" : "off (BOOTYTRAP_TITLE_SLABS=0)");
}

namespace {
// Written-page events from the lock-free writers (va_write_fast, pages_io_fast), merged by take_gpu_written: their own
// lock, not the state mutex
std::mutex g_fast_written_mutex;
std::vector<GpuPageEvent> g_fast_written;
}  // namespace

// Every 10 s, from the GPU side's flush: the state mutex's busiest call sites (lines of this file) by time held, with
// the time others waited at each. Each figure is since the last line; the longest hold is the site's longest so far.
static void lock_census() {
    static std::atomic<std::int64_t> next{0};
    const std::int64_t now = physical::lock_clock();
    std::int64_t due = next.load(std::memory_order_relaxed);
    if (now < due || !next.compare_exchange_strong(due, now + 10'000'000'000ll)) return;
    if (due == 0) return;  // the first call only starts the clock
    struct Row {
        std::size_t line;
        std::int64_t n, wait, hold, max;
    };
    static std::int64_t last[physical::kLockSites][3];
    std::vector<Row> rows;
    std::int64_t all_wait = 0, all_hold = 0;
    for (std::size_t i = 0; i < physical::kLockSites; ++i) {
        physical::LockSite& site = physical::lock_sites()[i];
        const std::int64_t n = site.n.load(std::memory_order_relaxed), w = site.wait_ns.load(std::memory_order_relaxed),
                           h = site.hold_ns.load(std::memory_order_relaxed);
        const Row r{i, n - last[i][0], w - last[i][1], h - last[i][2], site.max_ns.load(std::memory_order_relaxed)};
        last[i][0] = n, last[i][1] = w, last[i][2] = h;
        if (r.n == 0) continue;
        all_wait += r.wait, all_hold += r.hold;
        rows.push_back(r);
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.hold + a.wait > b.hold + b.wait; });
    std::string top;
    for (std::size_t k = 0; k < rows.size() && k < 8; ++k) {
        char one[160];
        std::snprintf(one, sizeof(one), " line %zu: %lld times, held %.1f ms (longest %.2f ms), waited %.1f ms;", rows[k].line,
                      (long long)rows[k].n, double(rows[k].hold) / 1e6, double(rows[k].max) / 1e6, double(rows[k].wait) / 1e6);
        top += one;
    }
    BT_INFO("census", "xmem lock over 10 s: held %.1f ms, waited %.1f ms; by site (xmem.cpp line):%s\n",
            double(all_hold) / 1e6, double(all_wait) / 1e6, top.c_str());
}

void take_gpu_written(std::vector<GpuPageEvent>& out) {
    lock_census();
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    out.insert(out.end(), s.gpu_written.begin(), s.gpu_written.end());
    s.gpu_written.clear();
    std::lock_guard fast(g_fast_written_mutex);
    out.insert(out.end(), g_fast_written.begin(), g_fast_written.end());
    g_fast_written.clear();
}

void note_va_written(std::uint64_t va, std::size_t size) {
    if (!size) return;
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    if (!s.gpu_listening) return;
    for (uintptr_t page = uintptr_t(va) & ~(uintptr_t(physical::kPage) - 1); page < va + size; page += physical::kPage) {
        const auto v = s.views.find(page);
        if (v == s.views.end()) continue;
        const physical::Frame* f = physical::view_frame(s, v->second);
        if (!f || (f->slab && !f->pool) || !f->section) continue;
        const std::uint64_t lo = std::max<std::uint64_t>(va, page), hi = std::min<std::uint64_t>(va + size, page + physical::kPage);
        s.gpu_written.push_back({0, f->section, f->offset, false, std::uint32_t(lo - page), std::uint32_t(hi - page)});
    }
}

namespace {
struct FastSpan {
    std::uint8_t* at;
    std::size_t n;
};

void fast_announce(const std::vector<GpuPageEvent>& written) {
    if (written.empty() || !physical::g_gpu_listening.load(std::memory_order_acquire)) return;
    std::lock_guard lock(g_fast_written_mutex);
    g_fast_written.insert(g_fast_written.end(), written.begin(), written.end());
}

// The locked path's resolution of a frame, published for the lock-free one (never a fresh slab page)
void fast_publish(physical::State& s, const physical::Frame* f, const std::uint8_t* view) {
    if (!f || f->fresh || !f->section || !view) return;
    physical::fast_frame_store(std::size_t(f - s.frames.data()), const_cast<std::uint8_t*>(view) + f->offset,
                               f->section, f->offset, !(f->slab && !f->pool));
}

// va_write with no lock: every page's frame published; false when one is not (nothing written then)
bool va_write_fast(std::uint64_t va, const void* data, std::size_t size) {
    const physical::FastPin pin;
    thread_local std::vector<FastSpan> spans;
    thread_local std::vector<GpuPageEvent> written;
    spans.clear(), written.clear();
    for (std::uint64_t at = va; at < va + size;) {
        const uintptr_t page = uintptr_t(at) & ~(uintptr_t(physical::kPage) - 1);
        const std::size_t n = std::min<std::uint64_t>(page + physical::kPage, va + size) - at;
        const std::uint32_t entry = physical::fast_va_get(page);
        physical::FastBacking b;
        if (!entry || !physical::fast_frame_get((entry & ~physical::kFastAnnounce) - 1, b)) return false;
        spans.push_back({b.host + (at - page), n});
        if ((entry & physical::kFastAnnounce) && b.announce)
            written.push_back({0, b.section, b.offset, false, std::uint32_t(at - page), std::uint32_t(at - page + n)});
        at += n;
    }
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    for (const FastSpan& span : spans) {
        std::memcpy(span.at, bytes, span.n);
        bytes += span.n;
    }
    fast_announce(written);
    return true;
}

// pages_io with no lock, as va_write_fast
bool pages_io_fast(const ULONG_PTR* pages, std::size_t offset, void* data, std::size_t size, bool write) {
    const physical::FastPin pin;
    thread_local std::vector<FastSpan> spans;
    thread_local std::vector<GpuPageEvent> written;
    spans.clear(), written.clear();
    for (std::size_t i = offset / physical::kPage, at = offset % physical::kPage, done = 0; done < size; ++i, at = 0) {
        if ((pages[i] >> physical::kFrameShift) < physical::kFirstPageNumber) return false;
        physical::FastBacking b;
        if (!physical::fast_frame_get((pages[i] >> physical::kFrameShift) - physical::kFirstPageNumber, b)) return false;
        const std::size_t n = std::min<std::size_t>(physical::kPage - at, size - done);
        spans.push_back({b.host + at, n});
        if (write) bootytrap::bvh_probe::note_physical(b.section, b.offset + at, n, "dstorage physical pages");
        if (write && b.announce) written.push_back({0, b.section, b.offset, false, std::uint32_t(at), std::uint32_t(at + n)});
        done += n;
    }
    auto* bytes = static_cast<std::uint8_t*>(data);
    for (const FastSpan& span : spans) {
        if (write) std::memcpy(span.at, bytes, span.n);
        else std::memcpy(bytes, span.at, span.n);
        bytes += span.n;
    }
    fast_announce(written);
    return true;
}
}  // namespace

bool va_write(std::uint64_t va, const void* data, std::size_t size) {
    if (!size) return true;
    if (va_write_fast(va, data, size)) return true;
    physical::State& s = physical::state();
    struct Span {
        std::uint8_t* at;
        std::size_t n;
    };
    std::vector<Span> spans;
    std::vector<GpuPageEvent> written;
    {
        const physical::Locked lock(s);
        for (std::uint64_t at = va; at < va + size;) {
            const uintptr_t page = uintptr_t(at) & ~(uintptr_t(physical::kPage) - 1);
            const std::size_t n = std::min<std::uint64_t>(page + physical::kPage, va + size) - at;
            const auto v = s.views.find(page);
            const auto d = v == s.views.end() ? s.pool_dir.find(page) : s.pool_dir.end();
            if (v == s.views.end() && d == s.pool_dir.end()) return false;
            const physical::Frame* f = physical::view_frame(s, v != s.views.end() ? v->second : d->second);
            if (!f || !f->section) return false;
            const auto it = s.sections.find(static_cast<HANDLE>(f->section));
            if (it == s.sections.end()) return false;
            if (!it->second.view) it->second.view = rt::os::vm::map_view({it->first}, 0, 0);
            if (!it->second.view) return false;
            spans.push_back({static_cast<std::uint8_t*>(it->second.view) + f->offset + (at - page), n});
            fast_publish(s, f, static_cast<const std::uint8_t*>(it->second.view));
            if (v != s.views.end() && !(f->slab && !f->pool))
                written.push_back({0, f->section, f->offset, false, std::uint32_t(at - page), std::uint32_t(at - page + n)});
            at += n;
        }
    }
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    for (const Span& span : spans) {
        std::memcpy(span.at, bytes, span.n);
        bytes += span.n;
    }
    if (!written.empty()) {
        const physical::Locked lock(s);
        if (s.gpu_listening) s.gpu_written.insert(s.gpu_written.end(), written.begin(), written.end());
    }
    return true;
}

void* section_view(void* section, std::uint64_t& size) {
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    const auto it = s.sections.find(static_cast<HANDLE>(section));
    if (it == s.sections.end()) return nullptr;
    if (!it->second.view) it->second.view = rt::os::vm::map_view({it->first}, 0, 0);
    size = it->second.size;
    return it->second.view;
}

bool backing(std::uint64_t va, void*& section, std::uint64_t& offset) {
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    const auto v = s.views.find(uintptr_t(va));
    if (const auto d = v == s.views.end() ? s.pool_dir.find(uintptr_t(va)) : s.pool_dir.end(); d != s.pool_dir.end()) {
        const physical::Frame* f = physical::view_frame(s, d->second);
        if (!f || !f->section) return false;
        section = f->section;
        offset = f->offset;
        return true;
    }
    if (v == s.views.end()) {
        // A GPU-visible commit in a slab (slab_virtual_alloc): the slab memory and the page's offset in it
        auto r = s.private_runs.upper_bound(uintptr_t(va));
        if (r == s.private_runs.begin()) return false;
        --r;
        if (va < r->first || va >= r->first + r->second.bytes) return false;
        section = reinterpret_cast<void*>(r->second.memory);
        offset = r->second.offset + (va - r->first);
        return true;
    }
    const ULONG_PTR index = (v->second >> physical::kFrameShift) - physical::kFirstPageNumber;
    if (index >= s.frames.size()) return false;
    section = s.frames[index].section;
    offset = s.frames[index].offset;
    return true;
}

bool pool_gpu_map(std::uint64_t dir_va, std::uint64_t gpu_va, void*& section, std::uint64_t& offset, bool& slab) {
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    slab = false;
    const auto d = s.pool_dir.find(uintptr_t(dir_va));
    if (d == s.pool_dir.end()) {
        const auto v = s.views.find(uintptr_t(dir_va));
        if (v == s.views.end()) return false;
        const physical::Frame* f = physical::view_frame(s, v->second);
        if (!f) return false;
        section = f->section;
        offset = f->offset;
        return section != nullptr;
    }
    physical::Frame* f = physical::frame(s, d->second);
    if (!f || (!f->section && !physical::pool_back(s, *f, bootytrap::pool_roles::placement_for_gpu(gpu_va)))) return false;
    ++f->gpu_maps;
    section = f->section;
    offset = f->offset;
    slab = true;
    return true;
}

void pool_gpu_unmap(std::uint64_t dir_va) {
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    const auto d = s.pool_dir.find(uintptr_t(dir_va));
    if (d == s.pool_dir.end()) return;
    physical::Frame* f = physical::frame(s, d->second);
    if (!f || !f->gpu_maps) return;
    --f->gpu_maps;
    physical::pool_release(s, *f);
}

// A GPU-visible XMemVirtualAlloc run (slab_virtual_alloc) in VRAM that the CPU reads back (the layer's shadow of a
// descriptor heap the title places there): its bytes copied once into a GTT run, the CPU alias and the window's
// binds moved to it. Before the title uses the memory: a write between the copy and the alias would be lost
// Physical slab pages aliased at [va, va + size), each at that address only: one GTT run takes their bytes, the CPU
// alias and the window's binds move to it, the frames point at it. The old VRAM pages stay allocated, unused.
bool move_slab_frames_to_gtt(physical::State& s, std::uint64_t va, std::uint64_t size) {
    const uintptr_t first = uintptr_t(va) & ~(uintptr_t(physical::kPage) - 1);
    const uintptr_t last = (uintptr_t(va + size) + physical::kPage - 1) & ~(uintptr_t(physical::kPage) - 1);
    std::vector<physical::Frame*> frames;
    for (uintptr_t at = first; at < last; at += physical::kPage) {
        const auto v = s.views.find(at);
        physical::Frame* f = v == s.views.end() ? nullptr : physical::frame(s, v->second);
        if (!f || !f->slab || f->pool || f->mappings != 1) return false;
        frames.push_back(f);
    }
    rt::xmem::SlabRun run;
    if (frames.empty() || !g_slabs.allocate(rt::xmem::SlabPlacement::gtt, last - first, run)) return false;
    auto* to = static_cast<std::uint8_t*>(physical::slab_view(s, run.memory));
    if (!to) {
        g_slabs.free(run);
        return false;
    }
    for (physical::Frame* f : frames) physical::fast_frame_clear(std::size_t(f - s.frames.data()));
    physical::fast_quiesce();
    const auto start = rt::os::tick_ms();
    std::memcpy(to + run.offset, reinterpret_cast<const void*>(first), last - first);
    if (!g_slabs.map(run, reinterpret_cast<void*>(first))) {
        g_slabs.free(run);
        return false;
    }
    for (std::size_t i = 0; i < frames.size(); ++i) {
        frames[i]->section = reinterpret_cast<HANDLE>(run.memory);
        frames[i]->offset = run.offset + i * physical::kPage;
        if (s.gpu_listening)
            s.gpu_events.push_back({first + i * physical::kPage, frames[i]->section, frames[i]->offset, true});
    }
    BT_INFO("xmem", "title pages %p + %llu MiB moved to GTT (the CPU reads them back), %llu ms\n",
            reinterpret_cast<void*>(first), (unsigned long long)((last - first) >> 20),
            (unsigned long long)(rt::os::tick_ms() - start));
    return true;
}

bool move_slab_run_to_gtt(std::uint64_t va, std::uint64_t size) {
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    auto r = s.private_runs.upper_bound(uintptr_t(va));
    if (r == s.private_runs.begin()) return move_slab_frames_to_gtt(s, va, size);
    --r;
    if (va < r->first || va + size > r->first + r->second.bytes) return move_slab_frames_to_gtt(s, va, size);
    const uintptr_t base = r->first;
    rt::xmem::SlabRun old = r->second;
    if (va < base || va + size > base + old.bytes) return false;
    rt::xmem::SlabRun run;
    if (!g_slabs.allocate(rt::xmem::SlabPlacement::gtt, old.bytes, run)) return false;
    auto* to = static_cast<std::uint8_t*>(physical::slab_view(s, run.memory));
    if (!to) {
        g_slabs.free(run);
        return false;
    }
    const auto start = rt::os::tick_ms();
    std::memcpy(to + run.offset, reinterpret_cast<const void*>(base), old.bytes);
    if (!g_slabs.map(run, reinterpret_cast<void*>(base))) {
        g_slabs.free(run);
        return false;
    }
    r->second = run;
    if (s.gpu_listening)
        for (std::uint64_t at = 0; at < run.bytes; at += physical::kPage)
            s.gpu_events.push_back({base + at, reinterpret_cast<void*>(run.memory), run.offset + at, true});
    g_slabs.free(old);
    BT_INFO("xmem", "GPU memory %p + %llu MiB moved to GTT (the CPU reads it back), %llu ms\n",
            reinterpret_cast<void*>(base), (unsigned long long)(old.bytes >> 20),
            (unsigned long long)(rt::os::tick_ms() - start));
    return true;
}

void* gpu_coherent_alloc(std::size_t bytes) {
    if (!slabs_on()) return nullptr;
    return physical::slab_virtual_alloc(bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE | 0x2000 | 0x20000);
}

void* reserve_stream_arena(std::size_t bytes, std::uint64_t window_size) {
    constexpr std::uint64_t first = 1ull << 32;
    if (!aligned_reservations() || !bytes || window_size <= first || bytes > window_size - first ||
        bytes % physical::kPage)
        return nullptr;
    void* arena = rt::os::vm::reserve_in(bytes, first, window_size - 1, physical::kPage);
    rt::memory::note_title_allocation(arena, bytes, rt::memory::Owner::slab, nullptr, 1);
    return arena;
}

std::atomic<std::uint64_t> g_stream_backed[2]{};

void stream_arena_backed(std::uint64_t& vram, std::uint64_t& gtt) {
    vram = g_stream_backed[0].load(std::memory_order_relaxed);
    gtt = g_stream_backed[1].load(std::memory_order_relaxed);
}

bool back_stream_arena(std::uint64_t va, std::size_t bytes, SlabPlacement placement) {
    if (!slabs_on() || !bytes || va % physical::kPage || bytes % physical::kPage || bytes > UINT64_MAX - va)
        return false;
    const CommitStateChange commit_state_change;
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    const auto end = va + bytes;
    for (auto at = va; at < end;) {
        const auto next = s.private_runs.upper_bound(at);
        if (next != s.private_runs.begin()) {
            const auto prev = std::prev(next);
            const auto backed_end = prev->first + prev->second.bytes;
            if (at < backed_end) {
                at = backed_end;
                continue;
            }
        }
        const auto gap_end = next == s.private_runs.end() ? end : std::min<std::uint64_t>(end, next->first);
        SlabRun run;
        if (!g_slabs.allocate(placement, gap_end - at, run)) return false;
        void* const address = reinterpret_cast<void*>(at);
        if (!g_slabs.map(run, address)) {
            g_slabs.free(run);
            return false;
        }
        std::memset(address, 0, gap_end - at);
        g_stream_backed[placement == SlabPlacement::vram ? 0 : 1].fetch_add(gap_end - at, std::memory_order_relaxed);
        s.private_runs.emplace(at, run);
        if (s.gpu_listening)
            for (std::uint64_t off = 0; off < run.bytes; off += physical::kPage)
                s.gpu_events.push_back({at + off, reinterpret_cast<void*>(run.memory), run.offset + off, true});
        at = gap_end;
    }
    return true;
}

bool unback_stream_arena(std::uint64_t va, std::size_t bytes, SlabPlacement placement) {
    if (!slabs_on() || !bytes || va % physical::kPage || bytes % physical::kPage || bytes > UINT64_MAX - va)
        return false;
    const CommitStateChange commit_state_change;
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    const auto end = va + bytes;
    auto r = s.private_runs.upper_bound(va);
    if (r != s.private_runs.begin()) --r;
    std::uint64_t freed = 0;
    while (r != s.private_runs.end() && r->first < end) {
        const std::uint64_t base = r->first;
        const SlabRun run = r->second;
        const std::uint64_t run_end = base + run.bytes;
        if (run_end <= va) {
            ++r;
            continue;
        }
        const auto from = std::max<std::uint64_t>(base, va), to = std::min<std::uint64_t>(run_end, end);
        if (!g_slabs.unmap(run.memory, reinterpret_cast<void*>(from), to - from)) return false;
        g_slabs.free({run.memory, run.offset + (from - base), to - from});
        if (s.gpu_listening)
            for (auto at = from; at < to; at += physical::kPage) s.gpu_events.push_back({at, nullptr, 0, true});
        r = s.private_runs.erase(r);
        if (from > base) s.private_runs.emplace(base, SlabRun{run.memory, run.offset, from - base});
        if (run_end > to) r = s.private_runs.emplace(to, SlabRun{run.memory, run.offset + (to - base), run_end - to}).first;
        freed += to - from;
    }
    auto& counter = g_stream_backed[placement == SlabPlacement::vram ? 0 : 1];
    counter.fetch_sub(std::min(freed, counter.load(std::memory_order_relaxed)), std::memory_order_relaxed);
    return true;
}

void pool_backed_pages(std::uint64_t& vram, std::uint64_t& gtt) {
    physical::State& s = physical::state();
    const physical::Locked lock(s);
    vram = s.pool_backed[0];
    gtt = s.pool_backed[1];
}

// Reads or writes title pages through each section's one persistent view (section_view). The pages are looked up
// under the lock and copied outside it (sp51: eight DirectStorage workers queued on the lock while each mapped and
// unmapped a view per 64 KiB page inside it, and the frame waited behind them for seconds).
bool pages_io(const ULONG_PTR* pages, std::size_t offset, void* data, std::size_t size, bool write) {
    if (size && pages_io_fast(pages, offset, data, size, write)) return true;
    physical::State& s = physical::state();
    struct Span {
        std::uint8_t* at;
        std::size_t n;
    };
    std::vector<Span> spans;
    std::vector<GpuPageEvent> written;  // announced once the bytes are there
    {
        const physical::Locked lock(s);
        for (std::size_t i = offset / physical::kPage, at = offset % physical::kPage, done = 0; done < size;
             ++i, at = 0) {
            physical::Frame* f = physical::frame(s, pages[i]);
            if (!f) return false;
            // A pool page read or written before the title maps it anywhere
            if (f->pool && !f->section && !physical::pool_back(s, *f, rt::xmem::SlabPlacement::gtt)) return false;
            const auto it = s.sections.find(static_cast<HANDLE>(f->section));
            if (it == s.sections.end()) return false;
            if (!it->second.view) it->second.view = rt::os::vm::map_view({it->first}, 0, 0);
            if (!it->second.view) return false;
            const std::size_t n = std::min<std::size_t>(physical::kPage - at, size - done);
            spans.push_back({static_cast<std::uint8_t*>(it->second.view) + f->offset + at, n});
            if (write) bootytrap::bvh_probe::note_physical(f->section, f->offset + at, n, "dstorage physical pages");
            if (write) f->fresh = false;
            fast_publish(s, f, static_cast<const std::uint8_t*>(it->second.view));
            if (write && (!f->slab || f->pool))
                written.push_back({0, f->section, f->offset, false, std::uint32_t(at), std::uint32_t(at + n)});
            done += n;
        }
    }
    auto* bytes = static_cast<std::uint8_t*>(data);
    for (const Span& span : spans) {
        if (write) std::memcpy(span.at, bytes, span.n);
        else std::memcpy(bytes, span.at, span.n);
        bytes += span.n;
    }
    if (!written.empty()) {
        const physical::Locked lock(s);
        if (s.gpu_listening) s.gpu_written.insert(s.gpu_written.end(), written.begin(), written.end());
    }
    return true;
}

}  // namespace rt::xmem

#define TITLE_VIRTUAL_ALLOC(dll) {dll, "VirtualAlloc", reinterpret_cast<void*>(&TitleVirtualAlloc)}, \
                                 {dll, "VirtualFree", reinterpret_cast<void*>(&TitleVirtualFree)}

// The classic libraries and the memory api sets a title's imports name.
SHIM_TABLE(title_memory,
    TITLE_VIRTUAL_ALLOC("kernel32.dll"),
    TITLE_VIRTUAL_ALLOC("kernelbase.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-0.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-1.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-2.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-3.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-4.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-5.dll"),
    TITLE_VIRTUAL_ALLOC("api-ms-win-core-memory-l1-1-6.dll"),
);

SHIM_TABLE(xmem,
    {"xmem.dll", "XMemAlloc", reinterpret_cast<void*>(&XMemAlloc)},
    {"xmem.dll", "XMemFree", reinterpret_cast<void*>(&XMemFree)},
    {"xmem.dll", "XMemAllocDefault", reinterpret_cast<void*>(&XMemAllocDefault)},
    {"xmem.dll", "XMemFreeDefault", reinterpret_cast<void*>(&XMemFreeDefault)},
    {"xmem.dll", "XMemVirtualQuery", reinterpret_cast<void*>(&XMemVirtualQuery)},
    {"xmem.dll", "XMemGetWorkingSetStatistics", reinterpret_cast<void*>(&XMemGetWorkingSetStatistics)},
    {"xmem.dll", "XMemVirtualAlloc", reinterpret_cast<void*>(&XMemVirtualAlloc)},
    {"xmem.dll", "XMemGetWriteWatch", reinterpret_cast<void*>(&XMemGetWriteWatch)},
    {"xmem.dll", "XMemResetWriteWatch", reinterpret_cast<void*>(&XMemResetWriteWatch)},
    {"xmem.dll", "XMemIsToolsMemAvailable", reinterpret_cast<void*>(&XMemIsToolsMemAvailable)},
    {"xmem.dll", "XMemTransferMemory", reinterpret_cast<void*>(&XMemTransferMemory)},
    {"xmem.dll", "XMemAllocatePhysicalPages", reinterpret_cast<void*>(&XMemAllocatePhysicalPages)},
    {"xmem.dll", "XMemFreePhysicalPages", reinterpret_cast<void*>(&XMemFreePhysicalPages)},
    {"xmem.dll", "XMemMapPhysicalPages", reinterpret_cast<void*>(&XMemMapPhysicalPages)},
    {"xmem.dll", "XMemMapPhysicalPagesScatter", reinterpret_cast<void*>(&XMemMapPhysicalPagesScatter)},
);
