#pragma once
// Faults, probes and stack walks. The runtime's fault handlers keep the Win64 vectored-handler shape
// (EXCEPTION_POINTERS with a CONTEXT): under Wine they are Windows' vectored handlers, and natively larp-loader turns
// signals into the same dispatch (ucontext to CONTEXT and back) and implements the unwinder, with the title's own
// handlers in the same chain, so ours keep their order with them. The Windows backend below makes the calls the
// runtime made before.

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#endif

namespace rt::os::fault {

#if defined(_WIN32)

using Handler = LONG(CALLBACK*)(EXCEPTION_POINTERS*);

enum class Order { first, last };

// Null when it could not be added.
inline void* add_handler(Handler handler, Order order = Order::first) {
    return AddVectoredExceptionHandler(order == Order::first ? 1 : 0, handler);
}

inline bool remove_handler(void* handle) { return handle && RemoveVectoredExceptionHandler(handle) != 0; }

enum class Catch { access_violation, any };

// Runs fn(); false when it raised a fault of the kind `what` names, which ends it there. Nothing is unwound in
// between, so fn must leave no objects that need destructors: the probes of memory that can go away under the
// runtime (a released title page, another thread's TEB, a corrupt stack).
template <class Fn>
bool guarded(Fn&& fn, Catch what = Catch::access_violation) {
    __try {
        fn();
        return true;
    } __except (what == Catch::any || GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                                      : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

// memmove whose access violation is false instead of a crash.
inline bool copy(void* destination, const void* source, std::size_t size) {
    return guarded([&] { std::memmove(destination, source, size); });
}

#endif  // _WIN32

}  // namespace rt::os::fault

namespace rt::os::unwind {

#if defined(_WIN32)

// The unwind entry (.pdata) of the function holding `rip`, and its image base; null for a leaf function or code
// without a table.
inline const void* function_entry(std::uint64_t rip, std::uint64_t& image_base) {
    DWORD64 base = 0;
    const PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(rip, &base, nullptr);
    image_base = base;
    return fn;
}

// One frame up: `c` becomes the caller's context. A leaf's return address is read at RSP, only when [RSP, RSP + 8)
// is inside [stack_lo, stack_hi); false when it is not (nothing changed then). `leaf` says which kind of frame it was.
inline bool step(CONTEXT& c, std::uintptr_t stack_lo = 0, std::uintptr_t stack_hi = UINTPTR_MAX,
                 bool* leaf = nullptr) {
    std::uint64_t image = 0;
    const void* fn = function_entry(c.Rip, image);
    if (leaf) *leaf = !fn;
    if (!fn) {
        if (c.Rsp < stack_lo || c.Rsp > stack_hi - 8) return false;
        c.Rip = *reinterpret_cast<const DWORD64*>(c.Rsp);
        c.Rsp += 8;
        return true;
    }
    void* handler_data = nullptr;
    DWORD64 establisher = 0;
    auto* entry = const_cast<PRUNTIME_FUNCTION>(static_cast<const RUNTIME_FUNCTION*>(fn));
    RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, c.Rip, entry, &c, &handler_data, &establisher, nullptr);
    return true;
}

// The calling thread's return addresses, skipping `skip` frames; how many were written.
inline int capture(int skip, void** frames, int count) {
    return RtlCaptureStackBackTrace(DWORD(skip), DWORD(count), frames, nullptr);
}

// Makes an image's or a stub's .pdata known to the unwinder (and so to exception dispatch).
inline bool add_function_table(void* entries, std::uint32_t count, std::uint64_t image_base) {
    return RtlAddFunctionTable(static_cast<PRUNTIME_FUNCTION>(entries), count, image_base) != 0;
}

inline void delete_function_table(void* entries) {
    if (entries) RtlDeleteFunctionTable(static_cast<PRUNTIME_FUNCTION>(entries));
}

#endif  // _WIN32

}  // namespace rt::os::unwind
