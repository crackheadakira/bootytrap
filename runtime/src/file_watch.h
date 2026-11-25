// BOOTYTRAP_FILE_WATCH=<substring>: logs every RPF9 path lookup whose path contains it, with the archive and the
// entry's data offset. BOOTYTRAP_FILE_DUMP=<substring>: writes every file the game opens whose path contains it, as
// the game's own stream reads it, into BOOTYTRAP_FILE_DUMP_DIR (default: the working directory).
// BOOTYTRAP_FILE_REPLACE=<game path>=<host file>[;...]: the game reads the host file instead, through RAGE's memory
// device (memory:$<pointer>,<size>,0:<name>), e.g. platform:/data/settings/presets.zmt=Z:\home\me\presets.xml
// For game_scarlett_master.exe 1.0.2.1 (the RVAs below are checked before anything is patched)
#pragma once

#include <windows.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "code_hooks.h"
#include "log.h"

namespace bootytrap::file_watch {

constexpr uint32_t kFindEntryByPathRva = 0x5305880;
constexpr uint32_t kOpenEntryByPathRva = 0x28cd2e0;
constexpr uint32_t kGetEntryOffsetRva = 0xc6950;
constexpr uint32_t kFindSlotRva = 0x62fd728;
constexpr uint32_t kOpenSlotRva = 0x62fd4a8;
constexpr uint8_t kFindPrologue[] = {0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x53};
constexpr uint8_t kOpenPrologue[] = {0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x4C, 0x89, 0xC7};
constexpr uint32_t kStreamOpenRva = 0x1972d70;
constexpr uint32_t kStreamReadRva = 0x51d2260;
constexpr uint32_t kStreamCloseRva = 0x48b50;
constexpr uint8_t kStreamOpenPrologue[] = {0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x89, 0xD3, 0x48, 0x89, 0xCF};
constexpr uint8_t kStreamReadPrologue[] = {0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x44, 0x8B, 0x49, 0x20};
constexpr uint8_t kStreamClosePrologue[] = {0x56, 0x48, 0x83, 0xEC, 0x20, 0x83, 0x79, 0x24, 0x00, 0x48, 0x89, 0xCE};

using FindFn = uint32_t (*)(void* packfile, const char* path);
using OpenFn = uint64_t (*)(void* packfile, const char* path, uint64_t* out_offset);
using OffsetFn = uint64_t (*)(void* packfile, uint32_t handle);

inline FindFn g_find = nullptr;
inline OpenFn g_open = nullptr;
using StreamOpenFn = void* (*)(const char* path, int read_only);
using StreamReadFn = int (*)(void* stream, void* buffer, int size);
using StreamCloseFn = void (*)(void* stream);

inline OffsetFn g_entry_offset = nullptr;
inline StreamOpenFn g_stream_open = nullptr;
inline StreamReadFn g_stream_read = nullptr;
inline StreamCloseFn g_stream_close = nullptr;
inline const char* g_filter = nullptr;
inline const char* g_dump_filter = nullptr;
inline std::atomic<bool> g_dumping{false};

struct Replacement {
    std::string game_path;
    std::string host_path;
    std::vector<char> data;
    std::string memory_path;
};

inline std::vector<Replacement>& replacements() {
    static std::vector<Replacement> list;
    return list;
}

inline bool matches(const char* path) { return g_filter && path && std::strstr(path, g_filter); }

// rage string: inline when bit 7 of byte 15 is set (length in its low bits), else char* at +0
inline const char* rage_string(const uint8_t* s, char* buf, std::size_t cap) {
    if (s[15] & 0x80) {
        std::size_t n = s[15] & 0x7f;
        if (n >= cap) n = cap - 1;
        std::memcpy(buf, s, n);
        buf[n] = 0;
        return buf;
    }
    const char* p;
    std::memcpy(&p, s, sizeof(p));
    return p ? p : "";
}

inline void log_device(const void* packfile) {
    const auto* device = *reinterpret_cast<const uint8_t* const*>(static_cast<const uint8_t*>(packfile) + 0x8);
    if (!device) return;
    char name[32];
    HANDLE handle = *reinterpret_cast<HANDLE const*>(device + 0x18);
    char path[MAX_PATH] = "?";
    if (!GetFinalPathNameByHandleA(handle, path, sizeof(path), FILE_NAME_NORMALIZED)) path[0] = '?', path[1] = 0;
    BT_INFO("file-watch", "  device %p name '%s' handle %p (%s) base 0x%llx size 0x%llx\n",
            static_cast<const void*>(device), rage_string(device + 0x38, name, sizeof(name)), handle, path,
            *reinterpret_cast<const unsigned long long*>(device + 0x20),
            *reinterpret_cast<const unsigned long long*>(device + 0x28));
}

inline uint32_t find_entry(void* packfile, const char* path) {
    const uint32_t r = g_find(packfile, path);
    if (matches(path)) {
        if ((r & 0xffff) == 0xffff) return r;
        // Packfile_OpenEntryByPath's handle: entry index | (vtable +0x3d0)() << 16
        using IdFn = int (*)(void*);
        const auto id = (*reinterpret_cast<IdFn const*>(*static_cast<uint8_t**>(packfile) + 0x3d0))(packfile);
        const uint32_t handle = (r & 0xffff) | (static_cast<uint32_t>(id) << 16);
        const uint64_t offset = g_entry_offset(packfile, handle);
        BT_INFO("file-watch", "find '%s' packfile %p -> 0x%x handle 0x%x offset 0x%llx\n", path, packfile, r,
                handle, static_cast<unsigned long long>(offset));
        log_device(packfile);
    }
    return r;
}

inline uint64_t open_entry(void* packfile, const char* path, uint64_t* out_offset) {
    const uint64_t r = g_open(packfile, path, out_offset);
    if (matches(path)) {
        BT_INFO("file-watch", "open '%s' packfile %p -> 0x%llx offset 0x%llx\n", path, packfile,
                static_cast<unsigned long long>(r),
                static_cast<unsigned long long>(r == ~0ull ? 0 : *out_offset));
        log_device(packfile);
    }
    return r;
}

inline void dump_file(const char* path) {
    void* stream = g_stream_open(path, 1);
    if (!stream) {
        BT_WARN("file-dump", "'%s': the second open failed\n", path);
        return;
    }
    std::vector<char> data;
    char chunk[1 << 16];
    for (int n; (n = g_stream_read(stream, chunk, sizeof(chunk))) > 0;) data.insert(data.end(), chunk, chunk + n);
    g_stream_close(stream);
    std::string name = path;
    for (char& c : name)
        if (c == ':' || c == '/' || c == '\\') c = '_';
    const char* dir = std::getenv("BOOTYTRAP_FILE_DUMP_DIR");
    const std::string out = dir && *dir ? std::string(dir) + "\\" + name : name;
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) {
        BT_WARN("file-dump", "'%s': cannot create %s\n", path, out.c_str());
        return;
    }
    std::fwrite(data.data(), 1, data.size(), f);
    std::fclose(f);
    BT_INFO("file-dump", "'%s': %zu bytes -> %s\n", path, data.size(), out.c_str());
}

inline void* stream_open(const char* path, int read_only) {
    if (path)
        for (const Replacement& r : replacements())
            if (!_stricmp(path, r.game_path.c_str())) {
                void* stream = g_stream_open(r.memory_path.c_str(), read_only);
                BT_INFO("file-replace", "'%s' -> %s (%zu bytes)%s\n", path, r.host_path.c_str(), r.data.size(),
                        stream ? "" : ": the memory open failed");
                if (stream) return stream;
            }
    void* stream = g_stream_open(path, read_only);
    if (stream && g_dump_filter && path && std::strstr(path, g_dump_filter) && !g_dumping.exchange(true)) {
        dump_file(path);
        g_dumping = false;
    }
    return stream;
}

inline uint8_t* make_jump_thunk(const void* close_to, const void* to) {
    uint8_t* t = hooks::alloc_near(close_to, 4096);
    if (!t) return nullptr;
    t[0] = 0x48;
    t[1] = 0xB8;
    const auto v = reinterpret_cast<uint64_t>(to);
    std::memcpy(t + 2, &v, 8);
    t[10] = 0xFF;
    t[11] = 0xE0;
    DWORD old = 0;
    VirtualProtect(t, 4096, PAGE_EXECUTE_READ, &old);
    FlushInstructionCache(GetCurrentProcess(), t, 12);
    return t;
}

inline bool patch_slot(uint8_t* base, uint32_t slot_rva, const void* expect, const void* with) {
    auto* slot = reinterpret_cast<const void**>(base + slot_rva);
    if (*slot != expect) return false;
    DWORD old = 0;
    if (!VirtualProtect(slot, sizeof(*slot), PAGE_READWRITE, &old)) return false;
    *slot = with;
    DWORD ignored = 0;
    VirtualProtect(slot, sizeof(*slot), old, &ignored);
    return true;
}

inline void load_replacements() {
    const char* spec = std::getenv("BOOTYTRAP_FILE_REPLACE");
    if (!spec) return;
    std::string all = spec;
    for (std::size_t start = 0; start < all.size();) {
        std::size_t end = all.find(';', start);
        if (end == std::string::npos) end = all.size();
        const std::string item = all.substr(start, end - start);
        start = end + 1;
        const std::size_t eq = item.find('=');
        if (eq == std::string::npos) continue;
        Replacement r;
        r.game_path = item.substr(0, eq);
        r.host_path = item.substr(eq + 1);
        FILE* f = std::fopen(r.host_path.c_str(), "rb");
        if (!f) {
            BT_WARN("file-replace", "cannot read %s\n", r.host_path.c_str());
            continue;
        }
        char chunk[1 << 16];
        for (std::size_t n; (n = std::fread(chunk, 1, sizeof(chunk), f)) > 0;) r.data.insert(r.data.end(), chunk, chunk + n);
        std::fclose(f);
        char memory[96];
        std::snprintf(memory, sizeof(memory), "memory:$%016llX,%d,0:replace",
                      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(r.data.data())),
                      static_cast<int>(r.data.size()));
        r.memory_path = memory;
        BT_INFO("file-replace", "'%s' <- %s (%zu bytes)\n", r.game_path.c_str(), r.host_path.c_str(), r.data.size());
        replacements().push_back(std::move(r));
    }
}

inline void install_stream(uint8_t* base) {
    g_dump_filter = std::getenv("BOOTYTRAP_FILE_DUMP");
    if (g_dump_filter && !*g_dump_filter) g_dump_filter = nullptr;
    load_replacements();
    if (!g_dump_filter && replacements().empty()) return;
    uint8_t* open = base + kStreamOpenRva;
    uint8_t* read = base + kStreamReadRva;
    uint8_t* close = base + kStreamCloseRva;
    if (std::memcmp(open, kStreamOpenPrologue, sizeof(kStreamOpenPrologue)) ||
        std::memcmp(read, kStreamReadPrologue, sizeof(kStreamReadPrologue)) ||
        std::memcmp(close, kStreamClosePrologue, sizeof(kStreamClosePrologue))) {
        BT_WARN("file-dump", "not installed: the stream functions differ from 1.0.2.1\n");
        g_dump_filter = nullptr;
        replacements().clear();
        return;
    }
    g_stream_open = reinterpret_cast<StreamOpenFn>(open);
    g_stream_read = reinterpret_cast<StreamReadFn>(read);
    g_stream_close = reinterpret_cast<StreamCloseFn>(close);
    const auto r = hooks::redirect_image_calls(base, kStreamOpenRva, [](uint8_t* target) {
        return make_jump_thunk(target, reinterpret_cast<const void*>(&stream_open));
    });
    BT_INFO("file-dump", "stream open %s, %zu direct call(s): dump '%s', %zu replacement(s)\n",
            r.ok ? "hooked" : r.error, r.redirected, g_dump_filter ? g_dump_filter : "", replacements().size());
}

inline void install_watch(uint8_t* base) {
    g_filter = std::getenv("BOOTYTRAP_FILE_WATCH");
    if (!g_filter || !*g_filter) {
        g_filter = nullptr;
        return;
    }
    uint8_t* find = base + kFindEntryByPathRva;
    uint8_t* open = base + kOpenEntryByPathRva;
    if (std::memcmp(find, kFindPrologue, sizeof(kFindPrologue)) ||
        std::memcmp(open, kOpenPrologue, sizeof(kOpenPrologue))) {
        BT_WARN("file-watch", "not installed: the lookup functions differ from 1.0.2.1\n");
        g_filter = nullptr;
        return;
    }
    g_find = reinterpret_cast<FindFn>(find);
    g_open = reinterpret_cast<OpenFn>(open);
    g_entry_offset = reinterpret_cast<OffsetFn>(base + kGetEntryOffsetRva);
    const auto r = hooks::redirect_image_calls(base, kFindEntryByPathRva, [](uint8_t* target) {
        return make_jump_thunk(target, reinterpret_cast<const void*>(&find_entry));
    });
    const bool find_slot = patch_slot(base, kFindSlotRva, find, reinterpret_cast<const void*>(&find_entry));
    const bool open_slot = patch_slot(base, kOpenSlotRva, open, reinterpret_cast<const void*>(&open_entry));
    BT_INFO("file-watch", "filter '%s': find %s, %zu direct call(s), vtable slots find %d open %d\n", g_filter,
            r.ok ? "hooked" : r.error, r.redirected, find_slot, open_slot);
}

// Before any image code runs
inline void install(uint8_t* base) {
    install_watch(base);
    install_stream(base);
}

}  // namespace bootytrap::file_watch
