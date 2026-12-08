// The runtime's operator new/delete, on mimalloc (BOOTYTRAP_MIMALLOC, default on). bootytrap.exe only: the title keeps
// its own heap, and nothing else frees what this new returns (the Rust parts use the system allocator).
//
// sp649: the submit thread spent 8.4 ms a frame in operator new -> ucrtbase malloc, most of it waiting: Wine's process
// heap has one lock, and the submit thread and the five recording workers allocate small objects all the time
// (hash-map nodes, vectors, std::function). mimalloc keeps a heap per thread.
//
// Address space: mimalloc would reserve 1 GiB arenas wherever the OS puts them, and Wine hands out low addresses
// first, where the title's 32-bit-address memory and the GPU window's arena range ([0, 4 GiB)) live. So it gets one
// region reserved top-down here, before its first allocation, and may not take memory from the OS anywhere else
// (mi_option_disallow_os_alloc). Its own small per-thread records still come from the OS.
//
// The choice is made once, at the first allocation, from the environment (no switch lookup: that allocates), and holds
// for the life of the process, so every delete matches its new.
#include <windows.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

#include <mimalloc.h>

namespace {

constexpr std::size_t kReserve = std::size_t(32) << 30;  // address space only; committed as used
constexpr std::size_t kAlign = std::size_t(64) << 20;    // mimalloc's arena block

enum class Mode : int { unknown, mimalloc, crt };
std::atomic<Mode> g_mode{Mode::unknown};

Mode setup() {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    static Mode chosen = Mode::crt;
    InitOnceExecuteOnce(
        &once,
        [](PINIT_ONCE, PVOID, PVOID*) -> BOOL {
            char value[8] = {};
            const DWORD n = GetEnvironmentVariableA("BOOTYTRAP_MIMALLOC", value, sizeof(value));
            if (n && value[0] == '0') return TRUE;
            void* region = VirtualAlloc(nullptr, kReserve + kAlign, MEM_RESERVE | MEM_TOP_DOWN, PAGE_READWRITE);
            if (!region) return TRUE;
            const auto start = (reinterpret_cast<std::uintptr_t>(region) + kAlign - 1) & ~(kAlign - 1);
            mi_option_set(mi_option_arena_reserve, 0);
            mi_option_disable(mi_option_allow_large_os_pages);
            if (!mi_manage_os_memory_ex(reinterpret_cast<void*>(start), kReserve, false, false, true, -1, false,
                                        nullptr)) {
                VirtualFree(region, 0, MEM_RELEASE);
                return TRUE;
            }
            mi_option_enable(mi_option_disallow_os_alloc);
            chosen = Mode::mimalloc;
            return TRUE;
        },
        nullptr, nullptr);
    g_mode.store(chosen, std::memory_order_release);
    return chosen;
}

inline Mode mode() {
    const Mode m = g_mode.load(std::memory_order_acquire);
    return m == Mode::unknown ? setup() : m;
}

inline void* allocate(std::size_t n) {
    return mode() == Mode::mimalloc ? mi_malloc(n ? n : 1) : std::malloc(n ? n : 1);
}

inline void* allocate_aligned(std::size_t n, std::size_t align) {
    return mode() == Mode::mimalloc ? mi_malloc_aligned(n ? n : 1, align) : _aligned_malloc(n ? n : 1, align);
}

inline void release(void* p) noexcept {
    if (!p) return;
    if (mode() == Mode::mimalloc) mi_free(p);
    else std::free(p);
}

inline void release_aligned(void* p) noexcept {
    if (!p) return;
    if (mode() == Mode::mimalloc) mi_free(p);
    else _aligned_free(p);
}

}  // namespace

void* operator new(std::size_t n) {
    if (void* p = allocate(n)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) {
    if (void* p = allocate(n)) return p;
    throw std::bad_alloc();
}
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return allocate(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    if (void* p = allocate_aligned(n, std::size_t(a))) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) {
    if (void* p = allocate_aligned(n, std::size_t(a))) return p;
    throw std::bad_alloc();
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return allocate_aligned(n, std::size_t(a));
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return allocate_aligned(n, std::size_t(a));
}

void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }
void operator delete[](void* p, std::size_t) noexcept { release(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { release(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { release(p); }
void operator delete(void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_aligned(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { release_aligned(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { release_aligned(p); }
