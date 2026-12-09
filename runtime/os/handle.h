#pragma once
// Event handles the title sees: the events it passes to SetEventOnCompletion and waits on itself, and the ones the
// runtime creates for it (a fence's completion event, DirectStorage's error event). They must work with the title's
// own waits, so they stay Win32 handles: Windows' under Wine, larp-win32-linux's natively (os/native/larp.h), the
// same handle table the title's WaitForSingleObject reads.

#include <cstdint>

#if defined(_WIN32)
#include <windows.h>
#else
#include "os/native/larp.h"
#endif

namespace rt::os::handle {

#if !defined(_WIN32)
using namespace ::rt::os::larp;
#endif

// Null when it could not be made.
inline HANDLE create_event(bool manual_reset, bool initially_set) {
    return CreateEventW(nullptr, manual_reset ? 1 : 0, initially_set ? 1 : 0, nullptr);
}

inline bool set_event(HANDLE event) { return SetEvent(event) != 0; }

inline bool reset_event(HANDLE event) { return ResetEvent(event) != 0; }

// WAIT_OBJECT_0 when signalled, WAIT_TIMEOUT, or WAIT_FAILED.
inline std::uint32_t wait(HANDLE handle, std::uint32_t milliseconds) { return WaitForSingleObject(handle, milliseconds); }

// A second handle to the same object (DuplicateHandle in this process, same access); null on failure.
inline HANDLE duplicate(HANDLE handle) {
    HANDLE out = nullptr;
    return DuplicateHandle(GetCurrentProcess(), handle, GetCurrentProcess(), &out, 0, FALSE, DUPLICATE_SAME_ACCESS)
               ? out
               : nullptr;
}

inline bool close(HANDLE handle) { return handle && CloseHandle(handle) != 0; }

// Whether `handle` names an open handle. Natively larp has no GetHandleInformation: only null and
// INVALID_HANDLE_VALUE are refused there.
inline bool valid(HANDLE handle) {
#if defined(_WIN32)
    DWORD flags = 0;
    return handle && GetHandleInformation(handle, &flags) != 0;
#else
    return handle && handle != INVALID_HANDLE_VALUE;
#endif
}

}  // namespace rt::os::handle
