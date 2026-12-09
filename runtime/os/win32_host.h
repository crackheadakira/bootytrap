#pragma once
// The host's own Win32 functions, for shims of title imports that answer some calls themselves and pass the rest on
// (the run-time loader, the registry): Windows' (under Wine, Wine's) there, natively larp-win32-linux's, which is what
// the title's other imports of the same DLLs bind to. Call them as rt::os::host::Name.

#include "os/win32_types.h"

#if !defined(_WIN32)
#include "os/file.h"
#include "os/native/larp.h"
#endif

namespace rt::os::host {

#if defined(_WIN32)
using ::CloseHandle;
using ::CopyFileExW;
using ::CopyFileW;
using ::CreateDirectoryExW;
using ::CreateDirectoryW;
using ::CreateFile2;
using ::CreateFileW;
using ::DeleteFileW;
using ::FindClose;
using ::FindFirstFileExW;
using ::FindFirstFileW;
using ::FindNextFileW;
using ::FlushFileBuffers;
using ::GetFileAttributesExW;
using ::GetFileAttributesW;
using ::MoveFileExW;
using ::ReadFile;
using ::RemoveDirectoryW;
using ::SetFileAttributesW;
using ::DisableThreadLibraryCalls;
using ::FreeLibrary;
using ::GetModuleFileNameW;
using ::GetModuleHandleA;
using ::GetModuleHandleW;
using ::GetProcAddress;
using ::LoadLibraryA;
using ::LoadLibraryExA;
using ::LoadLibraryExW;
using ::LoadLibraryW;
using ::RegCloseKey;
using ::RegOpenKeyW;
using ::RegQueryValueExW;
#else
using namespace rt::os::larp;

// What larp-win32-linux has no export for: copies (std::filesystem's copy_file_range underneath), and a folder made
// from a template folder, which natively has nothing to take from it (attributes, streams) and is just made.
inline BOOL CopyFileW(LPCWSTR from, LPCWSTR to, BOOL fail_if_exists) {
    const std::uint32_t error = rt::os::copy_file(rt::os::path_of(from), rt::os::path_of(to), fail_if_exists != 0);
    if (error) SetLastError(error);
    return error == 0;
}
// The progress routine is never called: a GDK title's copies are small and the console gives no progress either way.
inline BOOL CopyFileExW(LPCWSTR from, LPCWSTR to, LPPROGRESS_ROUTINE, LPVOID, LPBOOL cancel, DWORD flags) {
    if (cancel && *cancel) {
        SetLastError(ERROR_REQUEST_ABORTED);
        return FALSE;
    }
    return CopyFileW(from, to, (flags & COPY_FILE_FAIL_IF_EXISTS) != 0);
}
inline BOOL CreateDirectoryExW(LPCWSTR, LPCWSTR name, LPSECURITY_ATTRIBUTES security) {
    return CreateDirectoryW(name, security);
}
#endif

}  // namespace rt::os::host
