#pragma once
// Host libraries loaded at run time (the Vulkan loader; under Wine also the host's D3D12/DXGI): a name per platform,
// since there is no common one ("vulkan-1.dll" on Windows, "libvulkan.so.1" natively).

#include <cstdint>
#include <optional>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#include "os/text.h"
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

// The host module (a DLL under Wine, a shared object or the executable natively) whose image holds `address`: its
// base and file name without the folder. Nothing for the title's own images, which the loader maps itself.
struct HostModule {
    std::uintptr_t base = 0;
    std::string name;
};
inline std::optional<HostModule> host_module_at(std::uintptr_t address) {
#if defined(_WIN32)
    HMODULE module = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(address), &module) || !module)
        return std::nullopt;
    wchar_t path[MAX_PATH] = {};
    const DWORD length = GetModuleFileNameW(module, path, MAX_PATH);
    std::wstring_view file(path, length);
    if (const std::size_t slash = file.find_last_of(L"\\/"); slash != std::wstring_view::npos)
        file.remove_prefix(slash + 1);
    return HostModule{reinterpret_cast<std::uintptr_t>(module), rt::os::utf8(file)};
#else
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void*>(address), &info) || !info.dli_fbase) return std::nullopt;
    std::string file = info.dli_fname ? info.dli_fname : "";
    if (const std::size_t slash = file.rfind('/'); slash != std::string::npos) file.erase(0, slash + 1);
    return HostModule{reinterpret_cast<std::uintptr_t>(info.dli_fbase), std::move(file)};
#endif
}

}  // namespace rt::os
