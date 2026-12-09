#pragma once
// Virtual memory for the runtime: its own allocations, patching the title's code, questions about the title's memory,
// sections and placeholders for the physical-page mapper, and write watch. The backend below is written against the
// Win32 calls the runtime made before: under Wine they are Windows', natively larp-win32-linux's kernel_mem
// (os/native/larp.h), which also serves the title's own VirtualAlloc, so the runtime and the title see one set of
// regions. larp has no write watch yet: natively a range reads as unwatched, so callers copy it every time.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>

#include "os/native/larp.h"
#endif

namespace rt::os::vm {

#if !defined(_WIN32)
using namespace ::rt::os::larp;
#endif

enum class Access : std::uint8_t {
    none,
    read,
    read_write,
    write_copy,
    execute,
    read_execute,
    read_write_execute,
    execute_write_copy,
};

struct Protect {
    Access access = Access::none;
    bool guard = false;          // the first touch faults once (Windows)
    bool no_cache = false;       // Windows only
    bool write_combine = false;  // Windows only; natively write-combining comes from Vulkan memory
    friend bool operator==(const Protect&, const Protect&) = default;
};

inline constexpr Protect kNoAccess{Access::none};
inline constexpr Protect kRead{Access::read};
inline constexpr Protect kReadWrite{Access::read_write};
inline constexpr Protect kReadExecute{Access::read_execute};
inline constexpr Protect kReadWriteExecute{Access::read_write_execute};

enum class State : std::uint8_t { free, reserved, committed };
enum class Type : std::uint8_t { none, private_memory, mapped, image };

// One run of pages with the same state and protection, as VirtualQuery describes it.
struct Region {
    std::uintptr_t base = 0;             // the run's first page
    std::uintptr_t allocation_base = 0;  // where the reservation it belongs to starts
    std::size_t size = 0;                // the run's bytes from `base`
    State state = State::free;
    Protect protect;             // committed pages only
    Protect allocation_protect;  // what the reservation was made with
    Type type = Type::none;
    bool readable() const {
        return state == State::committed && protect.access != Access::none && !protect.guard;
    }
};

inline const char* name(Access a) {
    switch (a) {
    case Access::none: return "none";
    case Access::read: return "r";
    case Access::read_write: return "rw";
    case Access::write_copy: return "wc";
    case Access::execute: return "x";
    case Access::read_execute: return "rx";
    case Access::read_write_execute: return "rwx";
    case Access::execute_write_copy: return "xwc";
    }
    return "?";
}

inline std::string name(const Protect& p) {
    std::string s = name(p.access);
    if (p.guard) s += "+guard";
    if (p.no_cache) s += "+nocache";
    if (p.write_combine) s += "+writecombine";
    return s;
}

inline const char* name(State s) {
    return s == State::committed ? "committed" : s == State::reserved ? "reserved" : "free";
}

inline const char* name(Type t) {
    return t == Type::image ? "image" : t == Type::mapped ? "mapped" : t == Type::private_memory ? "private" : "none";
}

// "allocation 0x.., region 0x.. + 0x.., committed rw (allocated rw), private": for logs.
inline std::string describe(const Region& r) {
    char text[200];
    std::snprintf(text, sizeof(text), "allocation 0x%llx, region 0x%llx + 0x%llx, %s %s (allocated %s), %s",
                  (unsigned long long)r.allocation_base, (unsigned long long)r.base, (unsigned long long)r.size,
                  name(r.state), name(r.protect).c_str(), name(r.allocation_protect).c_str(), name(r.type));
    return text;
}

struct Flags {
    bool top_down = false;     // from the top of the address space
    bool write_watch = false;  // written_pages works on it
};

namespace detail {

inline DWORD to_win32(Protect p) {
    DWORD v = PAGE_NOACCESS;
    switch (p.access) {
    case Access::none: v = PAGE_NOACCESS; break;
    case Access::read: v = PAGE_READONLY; break;
    case Access::read_write: v = PAGE_READWRITE; break;
    case Access::write_copy: v = PAGE_WRITECOPY; break;
    case Access::execute: v = PAGE_EXECUTE; break;
    case Access::read_execute: v = PAGE_EXECUTE_READ; break;
    case Access::read_write_execute: v = PAGE_EXECUTE_READWRITE; break;
    case Access::execute_write_copy: v = PAGE_EXECUTE_WRITECOPY; break;
    }
    if (p.guard) v |= PAGE_GUARD;
    if (p.no_cache) v |= PAGE_NOCACHE;
    if (p.write_combine) v |= PAGE_WRITECOMBINE;
    return v;
}

inline Protect from_win32(DWORD v) {
    Protect p;
    p.guard = (v & PAGE_GUARD) != 0;
    p.no_cache = (v & PAGE_NOCACHE) != 0;
    p.write_combine = (v & PAGE_WRITECOMBINE) != 0;
    switch (v & 0xFF) {
    case PAGE_READONLY: p.access = Access::read; break;
    case PAGE_READWRITE: p.access = Access::read_write; break;
    case PAGE_WRITECOPY: p.access = Access::write_copy; break;
    case PAGE_EXECUTE: p.access = Access::execute; break;
    case PAGE_EXECUTE_READ: p.access = Access::read_execute; break;
    case PAGE_EXECUTE_READWRITE: p.access = Access::read_write_execute; break;
    case PAGE_EXECUTE_WRITECOPY: p.access = Access::execute_write_copy; break;
    default: p.access = Access::none; break;
    }
    return p;
}

inline DWORD alloc_flags(const Flags& f) {
    return (f.top_down ? MEM_TOP_DOWN : 0u) | (f.write_watch ? MEM_WRITE_WATCH : 0u);
}

inline FARPROC kernelbase(const char* name) {
#if defined(_WIN32)
    HMODULE m = GetModuleHandleW(L"kernelbase.dll");
    return m ? GetProcAddress(m, name) : nullptr;
#else
    return reinterpret_cast<FARPROC>(bt_host_win32("kernel32.dll", name));
#endif
}

using VirtualAlloc2Fn = PVOID(WINAPI*)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, MEM_EXTENDED_PARAMETER*, ULONG);
using MapViewOfFile3Fn = PVOID(WINAPI*)(HANDLE, HANDLE, PVOID, ULONG64, SIZE_T, ULONG, ULONG,
                                        MEM_EXTENDED_PARAMETER*, ULONG);
using UnmapViewOfFile2Fn = BOOL(WINAPI*)(HANDLE, PVOID, ULONG);

// VirtualAlloc2, MapViewOfFile3 and UnmapViewOfFile2 are Windows 10 1803 and later (Wine has them): looked up, so the
// runtime still starts where they are missing and the callers fall back.
inline VirtualAlloc2Fn virtual_alloc2() {
#if !defined(_WIN32)
    return &::rt::os::larp::VirtualAlloc2Low;  // lowest first when no address or bounds are given, as Wine places
#endif
    static const auto fn = reinterpret_cast<VirtualAlloc2Fn>(reinterpret_cast<void*>(kernelbase("VirtualAlloc2")));
    return fn;
}
inline MapViewOfFile3Fn map_view_of_file3() {
    static const auto fn = reinterpret_cast<MapViewOfFile3Fn>(reinterpret_cast<void*>(kernelbase("MapViewOfFile3")));
    return fn;
}
inline UnmapViewOfFile2Fn unmap_view_of_file2() {
    static const auto fn =
        reinterpret_cast<UnmapViewOfFile2Fn>(reinterpret_cast<void*>(kernelbase("UnmapViewOfFile2")));
    return fn;
}

inline DWORD view_access(Access a) {
    switch (a) {
    case Access::read: return PAGE_READONLY;
    case Access::read_execute: return PAGE_EXECUTE_READ;
    case Access::read_write_execute: return PAGE_EXECUTE_READWRITE;
    default: return PAGE_READWRITE;
    }
}

}  // namespace detail

inline std::size_t page_size() {
    static const std::size_t v = [] {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return std::size_t(si.dwPageSize);
    }();
    return v;
}

inline std::size_t granularity() {
    static const std::size_t v = [] {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return std::size_t(si.dwAllocationGranularity);
    }();
    return v;
}

// Address space only; `at` null lets the system choose.
inline void* reserve(void* at, std::size_t size, Flags flags = {}) {
    return VirtualAlloc(at, size, MEM_RESERVE | detail::alloc_flags(flags), PAGE_NOACCESS);
}

inline bool commit(void* at, std::size_t size, Protect protect) {
    return VirtualAlloc(at, size, MEM_COMMIT, detail::to_win32(protect)) != nullptr;
}

// Reserved and committed in one call.
inline void* allocate(void* at, std::size_t size, Protect protect, Flags flags = {}) {
    return VirtualAlloc(at, size, MEM_RESERVE | MEM_COMMIT | detail::alloc_flags(flags), detail::to_win32(protect));
}

// Reserved inside [lowest, highest_end] at a multiple of `alignment` (0: the granularity); null when it does not fit or
// the system cannot place a reservation (no VirtualAlloc2).
inline void* reserve_in(std::size_t size, std::uintptr_t lowest, std::uintptr_t highest_end,
                        std::size_t alignment = 0) {
    const auto alloc2 = detail::virtual_alloc2();
    if (!alloc2) return nullptr;
    MEM_ADDRESS_REQUIREMENTS bounds{};
    bounds.LowestStartingAddress = reinterpret_cast<void*>(lowest);
    bounds.HighestEndingAddress = reinterpret_cast<void*>(highest_end);
    bounds.Alignment = alignment;
    MEM_EXTENDED_PARAMETER parameter{};
    parameter.Type = MemExtendedParameterAddressRequirements;
    parameter.Pointer = &bounds;
    return alloc2(GetCurrentProcess(), nullptr, size, MEM_RESERVE, PAGE_READWRITE, &parameter, 1);
}

// Reserved at a multiple of `alignment` (a power of two of at least the granularity); null when the system cannot
// align a reservation (no VirtualAlloc2), so the caller can over-reserve instead.
inline void* reserve_aligned(std::size_t size, std::size_t alignment, Protect protect, Flags flags = {}) {
    const auto alloc2 = detail::virtual_alloc2();
    if (!alloc2) return nullptr;
    MEM_ADDRESS_REQUIREMENTS requirements{};
    requirements.Alignment = alignment;
    MEM_EXTENDED_PARAMETER parameter{};
    parameter.Type = MemExtendedParameterAddressRequirements;
    parameter.Pointer = &requirements;
    return alloc2(GetCurrentProcess(), nullptr, size, MEM_RESERVE | detail::alloc_flags(flags),
                  detail::to_win32(protect), &parameter, 1);
}

inline bool decommit(void* at, std::size_t size) { return VirtualFree(at, size, MEM_DECOMMIT) != 0; }

#if !defined(_WIN32)
// Natively: [offset, offset + size) of a file (a title memory slab's dma-buf) mapped shared at `at`, inside one of our
// reservations, any number of times: committed through larp first so its region table (VirtualQuery) agrees, then the
// file over it, as patches/wine/0002 does inside Wine. Null when it fails.
inline void* map_file_over(int fd, std::uint64_t offset, void* at, std::size_t size) {
    if (!at || !size || VirtualAlloc(at, size, MEM_COMMIT, PAGE_READWRITE) != at) return nullptr;
    void* const mapped = ::mmap(at, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, off_t(offset));
    if (mapped == at) return at;
    VirtualFree(at, size, MEM_DECOMMIT);
    return nullptr;
}

// Ends such a map: private zero pages back, then decommitted, so the range stays reserved
inline bool unmap_file_over(void* at, std::size_t size) {
    if (::mmap(at, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != at) return false;
    return VirtualFree(at, size, MEM_DECOMMIT) != 0;
}
#endif

// The whole reservation that starts at `base`.
inline bool release(void* base) { return VirtualFree(base, 0, MEM_RELEASE) != 0; }

inline bool protect(void* at, std::size_t size, Protect protect, Protect* old = nullptr) {
    DWORD was = 0;
    const bool ok = VirtualProtect(at, size, detail::to_win32(protect), &was) != 0;
    if (ok && old) *old = detail::from_win32(was);
    return ok;
}

inline std::optional<Region> query(const void* at) {
    MEMORY_BASIC_INFORMATION m{};
    if (!VirtualQuery(at, &m, sizeof(m))) return std::nullopt;
    Region r;
    r.base = reinterpret_cast<std::uintptr_t>(m.BaseAddress);
    r.allocation_base = reinterpret_cast<std::uintptr_t>(m.AllocationBase);
    r.size = m.RegionSize;
    r.state = m.State == MEM_COMMIT ? State::committed : m.State == MEM_RESERVE ? State::reserved : State::free;
    r.protect = detail::from_win32(m.Protect);
    r.allocation_protect = detail::from_win32(m.AllocationProtect);
    r.type = m.Type == MEM_IMAGE ? Type::image : m.Type == MEM_MAPPED ? Type::mapped
             : m.Type == MEM_PRIVATE ? Type::private_memory : Type::none;
    return r;
}

// After writing instructions.
inline void flush_code(const void* at, std::size_t size) { FlushInstructionCache(GetCurrentProcess(), at, size); }

// Writes `size` bytes over code (or a read-only table): made writable, written, its protection put back and the
// instruction cache flushed. False when the protection could not be changed; nothing is written then.
inline bool patch_code(void* at, const void* bytes, std::size_t size) {
    DWORD was = 0;
    if (!VirtualProtect(at, size, PAGE_EXECUTE_READWRITE, &was)) return false;
    std::memcpy(at, bytes, size);
    DWORD ignored = 0;
    VirtualProtect(at, size, was, &ignored);
    FlushInstructionCache(GetCurrentProcess(), at, size);
    return true;
}

// Sections: memory that can be mapped at several addresses at once (the console's physical pages).
struct Section {
    void* handle = nullptr;  // a section (file mapping) handle
    explicit operator bool() const { return handle != nullptr; }
};

// Committed, zero-filled, `size` bytes.
inline Section create_section(std::uint64_t size) {
    return {CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE | SEC_COMMIT, DWORD(size >> 32),
                               DWORD(size), nullptr)};
}

inline void close_section(Section s) {
    if (s.handle) CloseHandle(s.handle);
}

// A view of `size` bytes from `offset` (0: to the section's end); `at` null lets the system choose.
inline void* map_view(Section s, std::uint64_t offset, std::size_t size, void* at = nullptr,
                      Access access = Access::read_write) {
    const DWORD desired = access == Access::read ? FILE_MAP_READ : FILE_MAP_WRITE;
    return MapViewOfFileEx(s.handle, desired, DWORD(offset >> 32), DWORD(offset), size, at);
}

inline bool unmap_view(void* at) { return UnmapViewOfFile(at) != 0; }

// Placeholders: reserved address space that views and allocations can replace piece by piece and give back, without
// another thread taking the range in between. False/null where the system has no placeholders.
inline bool has_placeholders() {
    return detail::virtual_alloc2() && detail::map_view_of_file3() && detail::unmap_view_of_file2();
}

inline void* reserve_placeholder(void* at, std::size_t size, bool top_down = false) {
    const auto alloc2 = detail::virtual_alloc2();
    if (!alloc2) return nullptr;
    return alloc2(GetCurrentProcess(), at, size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER | (top_down ? MEM_TOP_DOWN : 0u),
                  PAGE_NOACCESS, nullptr, 0);
}

// Splits [at, at + size) off the placeholder it is part of.
inline bool split_placeholder(void* at, std::size_t size) {
    return VirtualFree(at, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0;
}

// Maps a view over the whole placeholder at `at` (exactly `size` bytes).
inline void* map_into_placeholder(Section s, std::uint64_t offset, void* at, std::size_t size,
                                  Access access = Access::read_write) {
    const auto map3 = detail::map_view_of_file3();
    if (!map3) return nullptr;
    return map3(s.handle, GetCurrentProcess(), at, offset, size, MEM_REPLACE_PLACEHOLDER, detail::view_access(access),
                nullptr, 0);
}

// Unmaps the view at `at`, leaving a placeholder where it was.
inline bool unmap_to_placeholder(void* at) {
    const auto unmap2 = detail::unmap_view_of_file2();
    return unmap2 && unmap2(GetCurrentProcess(), at, MEM_PRESERVE_PLACEHOLDER) != 0;
}

// Committed private memory over the whole placeholder at `at`.
inline void* commit_into_placeholder(void* at, std::size_t size, Protect protect) {
    const auto alloc2 = detail::virtual_alloc2();
    if (!alloc2) return nullptr;
    return alloc2(GetCurrentProcess(), at, size, MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                  detail::to_win32(protect), nullptr, 0);
}

// The pages of a Flags::write_watch allocation written since it was made or last reset (`reset` resets them now).
// `pages` gets up to `count` addresses and `count` how many there were; false when the range is not watched.
inline bool written_pages(void* base, std::size_t size, bool reset, void** pages, std::size_t& count,
                          std::size_t* page = nullptr) {
    ULONG_PTR n = count;
    ULONG granule = 0;
    if (GetWriteWatch(reset ? WRITE_WATCH_FLAG_RESET : 0, base, size, pages, &n, &granule) != 0) return false;
    count = n;
    if (page) *page = granule;
    return true;
}

inline bool reset_written(void* base, std::size_t size) { return ResetWriteWatch(base, size) == 0; }

struct MemoryStatus {
    std::uint64_t total_physical = 0, available_physical = 0;
};

inline MemoryStatus memory_status() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof(m);
    if (!GlobalMemoryStatusEx(&m)) return {};
    return {m.ullTotalPhys, m.ullAvailPhys};
}

// The title's own memory calls, with its Win32 words, for the shims that serve them (memory/xmem.cpp): a title asks
// with VirtualAlloc's flags and expects VirtualAlloc's answers and last errors, so these stay Win32-shaped. Natively
// they are larp-win32-linux's functions of the same names, which also serve the title's direct imports.
namespace win32 {

inline void* virtual_alloc(void* at, std::size_t size, std::uint32_t type, std::uint32_t protect) {
    return VirtualAlloc(at, size, type, protect);
}

inline bool has_virtual_alloc2() { return detail::virtual_alloc2() != nullptr; }

// VirtualAlloc2 with an alignment requirement; null with the last error set when it fails.
inline void* virtual_alloc_aligned(std::size_t size, std::size_t alignment, std::uint32_t type, std::uint32_t protect) {
    const auto alloc2 = detail::virtual_alloc2();
    if (!alloc2) {
        SetLastError(ERROR_NOT_SUPPORTED);
        return nullptr;
    }
    MEM_ADDRESS_REQUIREMENTS requirements{};
    requirements.Alignment = alignment;
    MEM_EXTENDED_PARAMETER parameter{};
    parameter.Type = MemExtendedParameterAddressRequirements;
    parameter.Pointer = &requirements;
    return alloc2(GetCurrentProcess(), nullptr, size, type, protect, &parameter, 1);
}

inline bool virtual_free(void* at, std::size_t size, std::uint32_t type) { return VirtualFree(at, size, type) != 0; }

// VirtualQueryEx into a MEMORY_BASIC_INFORMATION; bytes written, 0 on failure.
inline std::size_t virtual_query(void* process, const void* at, MEMORY_BASIC_INFORMATION& out) {
    return VirtualQueryEx(process ? process : GetCurrentProcess(), at, &out, sizeof(out));
}

inline std::uint32_t get_write_watch(std::uint32_t flags, void* base, std::size_t size, void** addresses,
                                     ULONG_PTR* count, ULONG* granularity) {
    return GetWriteWatch(flags, base, size, addresses, count, granularity);
}

inline std::uint32_t reset_write_watch(void* base, std::size_t size) { return ResetWriteWatch(base, size); }

}  // namespace win32

}  // namespace rt::os::vm
