#pragma once
// Natively, the Win32 functions the os/ backends are written against (os/vm.h, os/fault.h), served by
// larp-win32-linux: the same implementation the title's own imports of them bind to, so the runtime and the title see
// one set of regions, one handler chain and one unwinder. The host crate looks them up by name (bt_host_win32,
// runtime/host). Only the os/ backends pull this namespace in; the rest of the runtime calls os/, never these.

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

RT_LARP_FN("kernel32.dll", LPVOID, VirtualAlloc, nullptr, (LPVOID a, SIZE_T s, DWORD t, DWORD p), (a, s, t, p))
RT_LARP_FN("kernel32.dll", BOOL, VirtualFree, 0, (LPVOID a, SIZE_T s, DWORD t), (a, s, t))
RT_LARP_FN("kernel32.dll", BOOL, VirtualProtect, 0, (LPVOID a, SIZE_T s, DWORD p, PDWORD old), (a, s, p, old))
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

#undef RT_LARP_FN

}  // namespace rt::os::larp
