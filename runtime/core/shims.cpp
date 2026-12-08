// The shim registry's table: which address serves `dll!name`. Portable: the native build asks it first for every
// import (host/src/lib.rs); the Windows-only unimplemented-import thunks are in platform/registry.cpp.
#include "core/shims.h"

#include <map>
#include <string>

namespace rt::shims {
namespace {

std::map<std::string, void*>& table() {
    static std::map<std::string, void*> t;  // "dll!name"
    return t;
}

std::string lower(std::string s) {
    for (auto& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
    return s;
}

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

}  // namespace

Table::Table(const Entry* entries, size_t count) {
    for (size_t i = 0; i < count; ++i) table()[lower(entries[i].dll) + "!" + entries[i].name] = entries[i].fn;
}

void* find(const std::string& dll_lower, const std::string& name) {
    auto it = table().find(dll_lower + "!" + name);
    return it == table().end() ? nullptr : it->second;
}

bool owns_dll(const std::string& dll_lower) {
    static const char* const host[] = {"kernel32.dll", "kernelbase.dll", "msvcrt.dll", "ucrtbase.dll", "ucrtbased.dll",
                                       "vulkan-1.dll", "ntdll.dll", "user32.dll", "advapi32.dll"};
    if (starts_with(dll_lower, "api-ms-") || starts_with(dll_lower, "ext-ms-")) return false;
    for (const char* h : host)
        if (dll_lower == h) return false;
    const std::string prefix = dll_lower + "!";
    auto it = table().lower_bound(prefix);
    return it != table().end() && it->first.compare(0, prefix.size(), prefix) == 0;
}

}  // namespace rt::shims
