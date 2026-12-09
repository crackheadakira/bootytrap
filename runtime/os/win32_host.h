#pragma once
// The host's own Win32 functions, for shims of title imports that answer some calls themselves and pass the rest on
// (the run-time loader, the registry): Windows' (under Wine, Wine's) there, natively larp-win32-linux's, which is what
// the title's other imports of the same DLLs bind to. Call them as rt::os::host::Name.

#include "os/win32_types.h"

#if !defined(_WIN32)
#include "os/native/larp.h"
#endif

namespace rt::os::host {

#if defined(_WIN32)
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
#endif

}  // namespace rt::os::host
