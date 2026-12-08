#pragma once
// Host libraries loaded at run time (the Vulkan loader; under Wine also the host's D3D12/DXGI): a name per platform,
// since there is no common one ("vulkan-1.dll" on Windows, "libvulkan.so.1" natively).

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace rt::os {

// Null when it is not there.
inline void* open_library(const char* name) {
#if defined(_WIN32)
    return LoadLibraryA(name);
#else
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

inline void* library_symbol(void* library, const char* name) {
    if (!library) return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
    return dlsym(library, name);
#endif
}

}  // namespace rt::os
