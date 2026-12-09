#pragma once
// Natively, the Win32 functions the os/ backends are written against (os/vm.h, os/fault.h), served by
// larp-win32-linux: the same implementation the title's own imports of them bind to, so the runtime and the title see
// one set of regions, one handler chain and one unwinder. The host crate looks them up by name (bt_host_win32,
// runtime/host). Only the os/ backends and the vendored task queue (platform/xtaskqueue/pch.h, whose pool threads
// must be larp threads to run title callbacks) pull this namespace in; the rest of the runtime calls os/.

#include "os/win32_types.h"

extern "C" void* bt_host_win32(const char* dll, const char* name);

namespace rt::os::larp {

template <class Fn>
Fn function(const char* dll, const char* name) {
    return reinterpret_cast<Fn>(bt_host_win32(dll, name));
}

// A forwarding function for kernel32/ntdll `name` with Win64 signature `Ret(Args...)`; `failed` is returned when larp
// has no such function (only write watch, today).
#define RT_LARP_FN(dll, Ret, name, failed, Params, Args)                                                               \
    inline Ret name Params {                                                                                           \
        using Fn = Ret(__attribute__((ms_abi)) *) Params;                                                              \
        static const Fn larp_fn_ = function<Fn>(dll, #name);                                                           \
        if (!larp_fn_) return failed;                                                                                  \
        return larp_fn_ Args;                                                                                          \
    }

// larp's own VirtualAlloc; the os/ backends call VirtualAlloc below, which places lowest first
inline LPVOID HostVirtualAlloc(LPVOID a, SIZE_T s, DWORD t, DWORD p) {
    using Fn = LPVOID(__attribute__((ms_abi)) *)(LPVOID, SIZE_T, DWORD, DWORD);
    static const Fn fn = function<Fn>("kernel32.dll", "VirtualAlloc");
    return fn ? fn(a, s, t, p) : nullptr;
}
RT_LARP_FN("kernel32.dll", BOOL, VirtualFree, 0, (LPVOID a, SIZE_T s, DWORD t), (a, s, t))
RT_LARP_FN("kernel32.dll", SIZE_T, VirtualQuery, 0, (LPCVOID a, PMEMORY_BASIC_INFORMATION m, SIZE_T n), (a, m, n))
RT_LARP_FN("kernel32.dll", SIZE_T, VirtualQueryEx, 0, (HANDLE h, LPCVOID a, PMEMORY_BASIC_INFORMATION m, SIZE_T n),
           (h, a, m, n))
RT_LARP_FN("kernel32.dll", BOOL, FlushInstructionCache, 0, (HANDLE h, LPCVOID a, SIZE_T n), (h, a, n))
RT_LARP_FN("kernel32.dll", HANDLE, GetCurrentProcess, nullptr, (), ())
RT_LARP_FN("kernel32.dll", BOOL, CloseHandle, 0, (HANDLE h), (h))
RT_LARP_FN("kernel32.dll", HANDLE, CreateFileMappingW, nullptr,
           (HANDLE f, SECURITY_ATTRIBUTES* a, DWORD p, DWORD hi, DWORD lo, LPCWSTR n), (f, a, p, hi, lo, n))
RT_LARP_FN("kernel32.dll", LPVOID, MapViewOfFileEx, nullptr, (HANDLE m, DWORD a, DWORD hi, DWORD lo, SIZE_T n, LPVOID at),
           (m, a, hi, lo, n, at))
RT_LARP_FN("kernel32.dll", BOOL, UnmapViewOfFile, 0, (LPCVOID a), (a))
RT_LARP_FN("kernel32.dll", UINT, GetWriteWatch, 1u,
           (DWORD f, PVOID a, SIZE_T n, PVOID* out, ULONG_PTR* count, ULONG* granularity),
           (f, a, n, out, count, granularity))
RT_LARP_FN("kernel32.dll", UINT, ResetWriteWatch, 1u, (LPVOID a, SIZE_T n), (a, n))
RT_LARP_FN("kernel32.dll", void, GetSystemInfo, , (LPSYSTEM_INFO i), (i))
RT_LARP_FN("kernel32.dll", BOOL, GlobalMemoryStatusEx, 0, (LPMEMORYSTATUSEX m), (m))
RT_LARP_FN("kernel32.dll", void, SetLastError, , (DWORD e), (e))
RT_LARP_FN("kernel32.dll", DWORD, GetCurrentThreadId, 0, (), ())
RT_LARP_FN("kernel32.dll", DWORD, GetCurrentProcessId, 0, (), ())
RT_LARP_FN("kernel32.dll", HANDLE, CreateEventW, nullptr,
           (SECURITY_ATTRIBUTES* a, BOOL manual, BOOL initial, LPCWSTR n), (a, manual, initial, n))
RT_LARP_FN("kernel32.dll", BOOL, SetEvent, 0, (HANDLE h), (h))
RT_LARP_FN("kernel32.dll", BOOL, ResetEvent, 0, (HANDLE h), (h))
RT_LARP_FN("kernel32.dll", DWORD, WaitForSingleObject, WAIT_FAILED, (HANDLE h, DWORD ms), (h, ms))
RT_LARP_FN("kernel32.dll", DWORD, WaitForSingleObjectEx, WAIT_FAILED, (HANDLE h, DWORD ms, BOOL a), (h, ms, a))
RT_LARP_FN("kernel32.dll", void, Sleep, , (DWORD ms), (ms))
RT_LARP_FN("kernel32.dll", BOOL, ReleaseSemaphore, 0, (HANDLE h, LONG n, LPLONG previous), (h, n, previous))
RT_LARP_FN("kernel32.dll", void, EnterCriticalSection, , (LPCRITICAL_SECTION cs), (cs))
RT_LARP_FN("kernel32.dll", BOOL, TryEnterCriticalSection, 0, (LPCRITICAL_SECTION cs), (cs))
RT_LARP_FN("kernel32.dll", void, AcquireSRWLockExclusive, , (PSRWLOCK l), (l))
RT_LARP_FN("kernel32.dll", BOOLEAN, TryAcquireSRWLockExclusive, 0, (PSRWLOCK l), (l))
RT_LARP_FN("kernel32.dll", DWORD, GetLastError, 0, (), ())
RT_LARP_FN("kernel32.dll", PVOID, AddVectoredExceptionHandler, nullptr,
           (ULONG first, LONG(__attribute__((ms_abi)) * h)(EXCEPTION_POINTERS*)), (first, h))
RT_LARP_FN("kernel32.dll", ULONG, RemoveVectoredExceptionHandler, 0, (PVOID h), (h))
RT_LARP_FN("kernel32.dll", PRUNTIME_FUNCTION, RtlLookupFunctionEntry, nullptr, (DWORD64 pc, PDWORD64 base, void* t),
           (pc, base, t))
RT_LARP_FN("kernel32.dll", void*, RtlVirtualUnwind, nullptr,
           (DWORD type, DWORD64 base, DWORD64 pc, PRUNTIME_FUNCTION fn, PCONTEXT c, PVOID* data, PDWORD64 frame,
            void* pointers),
           (type, base, pc, fn, c, data, frame, pointers))
RT_LARP_FN("kernel32.dll", BOOL, RtlAddFunctionTable, 0, (PRUNTIME_FUNCTION t, DWORD n, DWORD64 base), (t, n, base))
RT_LARP_FN("kernel32.dll", BOOL, RtlDeleteFunctionTable, 0, (PRUNTIME_FUNCTION t), (t))
RT_LARP_FN("kernel32.dll", WORD, RtlCaptureStackBackTrace, 0, (DWORD skip, DWORD n, PVOID* out, PDWORD hash),
           (skip, n, out, hash))

// The task queue (third_party/xtaskqueue): thread pool, handles and waits
RT_LARP_FN("kernel32.dll", BOOL, DuplicateHandle, 0,
           (HANDLE sp, HANDLE h, HANDLE tp, HANDLE* out, DWORD access, BOOL inherit, DWORD options),
           (sp, h, tp, out, access, inherit, options))
RT_LARP_FN("kernel32.dll", void, GetCurrentThreadStackLimits, , (PULONG_PTR low, PULONG_PTR high), (low, high))
RT_LARP_FN("kernel32.dll", ULONGLONG, GetTickCount64, 0, (), ())
RT_LARP_FN("kernel32.dll", DWORD, WaitForMultipleObjects, WAIT_FAILED,
           (DWORD n, const HANDLE* handles, BOOL all, DWORD ms), (n, handles, all, ms))
RT_LARP_FN("kernel32.dll", PTP_WORK, CreateThreadpoolWork, nullptr,
           (PTP_WORK_CALLBACK fn, PVOID context, PTP_CALLBACK_ENVIRON env), (fn, context, env))
RT_LARP_FN("kernel32.dll", void, SubmitThreadpoolWork, , (PTP_WORK w), (w))
RT_LARP_FN("kernel32.dll", void, WaitForThreadpoolWorkCallbacks, , (PTP_WORK w, BOOL cancel), (w, cancel))
RT_LARP_FN("kernel32.dll", void, CloseThreadpoolWork, , (PTP_WORK w), (w))
RT_LARP_FN("kernel32.dll", PTP_TIMER, CreateThreadpoolTimer, nullptr,
           (PTP_TIMER_CALLBACK fn, PVOID context, PTP_CALLBACK_ENVIRON env), (fn, context, env))
RT_LARP_FN("kernel32.dll", void, SetThreadpoolTimer, , (PTP_TIMER t, PFILETIME due, DWORD period, DWORD window),
           (t, due, period, window))
RT_LARP_FN("kernel32.dll", void, WaitForThreadpoolTimerCallbacks, , (PTP_TIMER t, BOOL cancel), (t, cancel))
RT_LARP_FN("kernel32.dll", void, CloseThreadpoolTimer, , (PTP_TIMER t), (t))
RT_LARP_FN("kernel32.dll", PTP_WAIT, CreateThreadpoolWait, nullptr,
           (PTP_WAIT_CALLBACK fn, PVOID context, PTP_CALLBACK_ENVIRON env), (fn, context, env))
RT_LARP_FN("kernel32.dll", void, SetThreadpoolWait, , (PTP_WAIT w, HANDLE h, PFILETIME timeout), (w, h, timeout))
RT_LARP_FN("kernel32.dll", void, WaitForThreadpoolWaitCallbacks, , (PTP_WAIT w, BOOL cancel), (w, cancel))
RT_LARP_FN("kernel32.dll", void, CloseThreadpoolWait, , (PTP_WAIT w), (w))
RT_LARP_FN("kernel32.dll", void, DisassociateCurrentThreadFromCallback, , (PTP_CALLBACK_INSTANCE i), (i))
RT_LARP_FN("kernel32.dll", BOOL, CallbackMayRunLong, 0, (PTP_CALLBACK_INSTANCE i), (i))

// The run-time loader and the registry the shims forward to (os/win32_host.h)
RT_LARP_FN("kernel32.dll", HMODULE, LoadLibraryA, nullptr, (LPCSTR name), (name))
RT_LARP_FN("kernel32.dll", HMODULE, LoadLibraryW, nullptr, (LPCWSTR name), (name))
RT_LARP_FN("kernel32.dll", HMODULE, LoadLibraryExA, nullptr, (LPCSTR name, HANDLE file, DWORD flags),
           (name, file, flags))
RT_LARP_FN("kernel32.dll", HMODULE, LoadLibraryExW, nullptr, (LPCWSTR name, HANDLE file, DWORD flags),
           (name, file, flags))
RT_LARP_FN("kernel32.dll", HMODULE, GetModuleHandleA, nullptr, (LPCSTR name), (name))
RT_LARP_FN("kernel32.dll", HMODULE, GetModuleHandleW, nullptr, (LPCWSTR name), (name))
RT_LARP_FN("kernel32.dll", FARPROC, GetProcAddress, nullptr, (HMODULE module, LPCSTR name), (module, name))
RT_LARP_FN("kernel32.dll", BOOL, FreeLibrary, 0, (HMODULE module), (module))
RT_LARP_FN("kernel32.dll", BOOL, DisableThreadLibraryCalls, 0, (HMODULE module), (module))
RT_LARP_FN("kernel32.dll", DWORD, GetModuleFileNameW, 0, (HMODULE module, LPWSTR path, DWORD size),
           (module, path, size))
RT_LARP_FN("advapi32.dll", LSTATUS, RegOpenKeyW, ERROR_FILE_NOT_FOUND, (HKEY root, LPCWSTR subkey, PHKEY out),
           (root, subkey, out))
RT_LARP_FN("advapi32.dll", LSTATUS, RegQueryValueExW, ERROR_FILE_NOT_FOUND,
           (HKEY key, LPCWSTR name, LPDWORD reserved, LPDWORD type, LPBYTE data, LPDWORD size),
           (key, name, reserved, type, data, size))
RT_LARP_FN("advapi32.dll", LSTATUS, RegCloseKey, ERROR_INVALID_PARAMETER, (HKEY key), (key))

// The title's file API, which platform/file_system.cpp passes on after mapping its paths (os/win32_host.h)
RT_LARP_FN("kernel32.dll", HANDLE, CreateFileW, INVALID_HANDLE_VALUE,
           (LPCWSTR n, DWORD a, DWORD s, LPSECURITY_ATTRIBUTES sa, DWORD d, DWORD f, HANDLE t), (n, a, s, sa, d, f, t))
RT_LARP_FN("kernel32.dll", HANDLE, CreateFile2, INVALID_HANDLE_VALUE,
           (LPCWSTR n, DWORD a, DWORD s, DWORD d, LPCREATEFILE2_EXTENDED_PARAMETERS p), (n, a, s, d, p))
RT_LARP_FN("kernel32.dll", BOOL, ReadFile, 0, (HANDLE h, LPVOID b, DWORD n, LPDWORD got, LPOVERLAPPED o),
           (h, b, n, got, o))
RT_LARP_FN("kernel32.dll", BOOL, FlushFileBuffers, 0, (HANDLE h), (h))
RT_LARP_FN("kernel32.dll", DWORD, GetFileAttributesW, INVALID_FILE_ATTRIBUTES, (LPCWSTR n), (n))
RT_LARP_FN("kernel32.dll", BOOL, GetFileAttributesExW, 0, (LPCWSTR n, GET_FILEEX_INFO_LEVELS l, LPVOID i), (n, l, i))
RT_LARP_FN("kernel32.dll", HANDLE, FindFirstFileW, INVALID_HANDLE_VALUE, (LPCWSTR p, LPWIN32_FIND_DATAW d), (p, d))
RT_LARP_FN("kernel32.dll", HANDLE, FindFirstFileExW, INVALID_HANDLE_VALUE,
           (LPCWSTR p, FINDEX_INFO_LEVELS l, LPVOID d, FINDEX_SEARCH_OPS o, LPVOID f, DWORD x), (p, l, d, o, f, x))
RT_LARP_FN("kernel32.dll", BOOL, FindNextFileW, 0, (HANDLE h, LPWIN32_FIND_DATAW d), (h, d))
RT_LARP_FN("kernel32.dll", BOOL, FindClose, 0, (HANDLE h), (h))
RT_LARP_FN("kernel32.dll", BOOL, DeleteFileW, 0, (LPCWSTR n), (n))
RT_LARP_FN("kernel32.dll", BOOL, CreateDirectoryW, 0, (LPCWSTR n, LPSECURITY_ATTRIBUTES s), (n, s))
RT_LARP_FN("kernel32.dll", BOOL, RemoveDirectoryW, 0, (LPCWSTR n), (n))
RT_LARP_FN("kernel32.dll", BOOL, MoveFileExW, 0, (LPCWSTR from, LPCWSTR to, DWORD f), (from, to, f))
RT_LARP_FN("kernel32.dll", BOOL, SetFileAttributesW, 0, (LPCWSTR n, DWORD a), (n, a))

#undef RT_LARP_FN

// Wine's placement natively (os/native/vm_low.cpp). Windows and Wine give an address-less reservation without
// MEM_TOP_DOWN the lowest free range; larp gives Linux's mmap choice, at the top (0x7f...). Title memory the GPU reads
// must lie in the GPU window (console VA 0 up, d3d12/vk/device_state.h Window), so these place lowest first, as Wine
// does, through larp's VirtualAlloc2 bounds, gap by gap between the mappings larp does not know (the title's images).
// Everything else (a given address, MEM_TOP_DOWN, explicit bounds) is larp's as asked.
using VirtualAlloc2Fn = PVOID(__attribute__((ms_abi)) *)(HANDLE, PVOID, SIZE_T, ULONG, ULONG, MEM_EXTENDED_PARAMETER*,
                                                         ULONG);
PVOID __attribute__((ms_abi)) VirtualAlloc2Low(HANDLE process, PVOID at, SIZE_T size, ULONG type, ULONG protect,
                                               MEM_EXTENDED_PARAMETER* parameters, ULONG count);
// The title's images are mapped (larp-loader, outside larp's region table): the gaps are found again on the next call
void note_images_mapped();
// VirtualProtect with the real previous protection: larp's reports PAGE_READWRITE for memory outside its region table
// (the title's images, which larp-loader maps), so restoring "the old protection" after patching code took execute
// from the title's code pages (step6c12n2). There the old one is read from /proc/self/maps (os/native/vm_low.cpp).
BOOL VirtualProtect(LPVOID at, SIZE_T size, DWORD protect, PDWORD old);

inline LPVOID VirtualAlloc(LPVOID at, SIZE_T size, DWORD type, DWORD protect) {
    if (!at && (type & MEM_RESERVE) && !(type & MEM_TOP_DOWN))
        return VirtualAlloc2Low(nullptr, nullptr, size, type, protect, nullptr, 0);
    return HostVirtualAlloc(at, size, type, protect);
}

}  // namespace rt::os::larp
