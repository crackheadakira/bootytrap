// The runtime's operator new/delete, on mimalloc (BOOTYTRAP_MIMALLOC, default on), on both platforms: the title keeps
// its own heap (XMemAlloc: the CRT's under Wine, glibc's natively), and nothing else frees what this new returns (the
// Rust parts use the system allocator).
//
// Natively this also keeps the title's heap blocks away from the runtime's objects: with both on glibc's heap, a title
// write past one of its blocks landed in a vkd::Resource next to it (step6c9n5/n6: its vtable overwritten with the
// title's own record, a crash at the next GetDesc). Under Wine the CRT heap and mimalloc were apart all along.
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
#include "os/win32_types.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <new>

#include "os/process.h"
#include "os/vm.h"
#include <mimalloc.h>

namespace {

constexpr std::size_t kReserve = std::size_t(32) << 30;  // address space only; committed as used
constexpr std::size_t kAlign = std::size_t(64) << 20;    // mimalloc's arena block

enum class Mode : int { unknown, mimalloc, crt };
std::atomic<Mode> g_mode{Mode::unknown};

Mode setup() {
    static std::once_flag once;
    static Mode chosen = Mode::crt;
    std::call_once(once, [] {
        const char* value = std::getenv("BOOTYTRAP_MIMALLOC");  // the C runtime's, never this operator new
        if (value && value[0] == '0') return;
        void* region = rt::os::vm::reserve(nullptr, kReserve + kAlign, {.top_down = true});
        if (!region) return;
        const auto start = (reinterpret_cast<std::uintptr_t>(region) + kAlign - 1) & ~(kAlign - 1);
        mi_option_set(mi_option_arena_reserve, 0);
        mi_option_disable(mi_option_allow_large_os_pages);
        if (!mi_manage_os_memory_ex(reinterpret_cast<void*>(start), kReserve, false, false, true, -1, false,
                                    nullptr)) {
            rt::os::vm::release(region);
            return;
        }
        mi_option_enable(mi_option_disallow_os_alloc);
        chosen = Mode::mimalloc;
    });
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
    return mode() == Mode::mimalloc ? mi_malloc_aligned(n ? n : 1, align) : rt::os::aligned_alloc(n ? n : 1, align);
}

inline void release(void* p) noexcept {
    if (!p) return;
    if (mode() == Mode::mimalloc) mi_free(p);
    else std::free(p);
}

inline void release_aligned(void* p) noexcept {
    if (!p) return;
    if (mode() == Mode::mimalloc) mi_free(p);
    else rt::os::aligned_free(p);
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
