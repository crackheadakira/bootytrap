// BOOTYTRAP_RPF_REPLACE=<path hash>=<host file>[;...]: the game gets the host file in place of an RPF9 archive entry,
// whatever its size. <path hash> is the entry's 32-bit (0x + 8 digits) or 64-bit (0x + 16 digits) path hash, as
// rpf9-path-index/matches.jsonl and the TOC dumps list them, e.g. 0x280bcc4a=Z:\home\me\input_icons_ps5.gfx
//
// Every per-entry fact the game reads goes through the packfile's attribute getter (vtable +0x3F8). For a replaced
// entry it answers two cells with our own: the locator (0x33F7...: offset, stored size, size) points at a virtual
// offset past the end of any file (platform/virtual_reads.h, served by the DirectStorage shim), and the chunk table
// (0xE0C1...) describes the host file zlib-compressed in 64 KiB chunks, chunk kind 3:
//   cell: u32 offset of the words from the cell, u16 chunk count, u8 (8 in every row seen), u8 kind
//   word: bits 0-15 0x10000 - size, 16-31 0x10000 - compressed size (low nibble = padding to 16),
//         32-55 stored offset / 16, 56-63 compression type << 4
// For game_scarlett_master.exe 1.0.2.1 (the RVAs below are checked before anything is patched)
#pragma once

#include "os/win32_types.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/switches.h"
#include "platform/virtual_reads.h"
#include "zlib.h"

namespace bootytrap::rpf_replace {

constexpr uint32_t kGetAttributeRva = 0x28ce0b0;
constexpr uint32_t kHasAttributeRva = 0x28ce0a0;
constexpr uint32_t kGetAttributeSlotRva = 0x62fd878;  // Rpf9Packfile vtable 0x1462fd480 + 0x3F8
constexpr uint32_t kHasAttributeSlotRva = 0x62fd870;  // + 0x3F0
constexpr uint8_t kThunkPrologue[] = {0x48, 0x83, 0xC1, 0x28, 0x45, 0x0F, 0xB7, 0xC0};  // add rcx,0x28; movzx r8d,r8w

constexpr uint64_t kLocator = 0x33F70DFAF2C50989;
constexpr uint64_t kChunks = 0xE0C12D7A5D4884C5;
constexpr uint64_t kPathHash32 = 0xB7076B6245D35FB5;
constexpr uint64_t kPathHash64 = 0x73BCB72DCE74F11F;
constexpr uint32_t kChunkSize = 0x10000;
constexpr uint8_t kChunkKind = 3;
constexpr uint8_t kZlibType = 0x30;
constexpr uint64_t kMask40 = (1ull << 40) - 1;
constexpr uint64_t kMask44 = (1ull << 44) - 1;

using GetFn = const uint8_t*(RT_CALLBACK*)(void* packfile, uint64_t attribute, uint32_t handle);  // title, Win64
using HasFn = bool(RT_CALLBACK*)(void* packfile, uint64_t attribute, uint32_t handle);

inline GetFn g_get = nullptr;
inline HasFn g_has = nullptr;

struct Compressed {
    std::vector<uint8_t> stored;
    std::vector<uint64_t> words;  // without the type byte
};

struct Entry {
    uint64_t hash = 0;
    bool wide = false;
    std::string host_path;
    uint64_t size = 0;
    uint64_t stored_size = 0;
    uint64_t virtual_offset = 0;
    Compressed compressed;
    std::mutex mutex;
    std::atomic<bool> ready{false};
    std::atomic<bool> refused{false};
    uint64_t device_base = 0;
    std::array<uint8_t, 24> locator{};
    std::vector<uint8_t> chunk_cell;
};

inline std::vector<std::unique_ptr<Entry>>& entries() {
    static std::vector<std::unique_ptr<Entry>> list;
    return list;
}

inline uint64_t load(const uint8_t* p, int bytes) {
    uint64_t v = 0;
    std::memcpy(&v, p, bytes);
    return v;
}

inline void store(uint8_t* p, uint64_t value, uint64_t mask) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    v = (v & ~mask) | (value & mask);
    std::memcpy(p, &v, 8);
}

inline bool compress_chunks(const std::vector<uint8_t>& data, Compressed& out, std::string& error) {
    for (std::size_t at = 0; at < data.size(); at += kChunkSize) {
        const uLong plain = static_cast<uLong>(std::min<std::size_t>(kChunkSize, data.size() - at));
        uLongf packed = compressBound(plain);
        std::vector<uint8_t> z(packed);
        if (compress2(z.data(), &packed, data.data() + at, plain, 9) != Z_OK) return error = "zlib failed", false;
        if (packed > kChunkSize) return error = "a 64 KiB chunk does not compress below 64 KiB", false;
        const uint64_t offset_units = out.stored.size() >> 4;
        if (offset_units >> 24) return error = "over 256 MiB compressed", false;
        out.words.push_back(offset_units << 32 | uint64_t((0x10000 - packed) & 0xffff) << 16 |
                            ((0x10000 - plain) & 0xffff));
        out.stored.insert(out.stored.end(), z.begin(), z.begin() + packed);
        out.stored.resize((out.stored.size() + 15) & ~std::size_t{15}, 0);
    }
    return true;
}

inline Entry* match(void* packfile, uint32_t handle) {
    const uint8_t* h32 = g_get(packfile, kPathHash32, handle);
    const uint8_t* h64 = g_get(packfile, kPathHash64, handle);
    for (const auto& e : entries())
        if (e->wide ? h64 && load(h64, 8) == e->hash : h32 && load(h32, 4) == e->hash) return e.get();
    return nullptr;
}

// The cells for this entry, built from the originals on the first query. False when the entry cannot be replaced in
// this packfile (logged once)
inline bool prepare(Entry& e, void* packfile, uint32_t handle) {
    const auto* device = *reinterpret_cast<const uint8_t* const*>(static_cast<const uint8_t*>(packfile) + 0x8);
    const uint64_t base = device ? load(device + 0x20, 8) : 0;
    if (e.ready.load(std::memory_order_acquire)) return e.device_base == base;
    if (e.refused.load(std::memory_order_acquire)) return false;
    std::lock_guard lock(e.mutex);
    if (e.ready.load()) return e.device_base == base;
    auto refuse = [&](const char* why) {
        if (!e.refused.exchange(true))
            BT_WARN("rpf-replace", "0x%llx in packfile %p row %u: %s, not replaced\n",
                    static_cast<unsigned long long>(e.hash), packfile, handle & 0xffff, why);
        return false;
    };
    if (!device) return refuse("no device");
    const uint8_t* locator = g_get(packfile, kLocator, handle);
    if (!locator) return refuse("no 0x33F7 locator (another locator kind)");
    if (e.virtual_offset < base) return refuse("the device starts past the virtual offsets");
    const uint8_t* chunks = g_get(packfile, kChunks, handle);
    uint8_t chunk_flags = 8, type = kZlibType;
    if (chunks) {
        if (chunks[7] != kChunkKind) return refuse("its chunk table is not kind 3");
        chunk_flags = chunks[6];
        type = static_cast<uint8_t>(load(chunks + load(chunks, 4) + 7, 1));
    }
    std::memcpy(e.locator.data(), locator, e.locator.size());
    store(e.locator.data(), (e.virtual_offset - base) >> 4, kMask40);
    store(e.locator.data() + 8, e.stored_size >> 4, kMask40);
    store(e.locator.data() + 16, e.size, kMask44);
    const uint16_t count = static_cast<uint16_t>(e.compressed.words.size());
    e.chunk_cell.assign(8 + 8 * count, 0);
    const uint32_t words_at = 8;
    std::memcpy(e.chunk_cell.data(), &words_at, 4);
    std::memcpy(e.chunk_cell.data() + 4, &count, 2);
    e.chunk_cell[6] = chunk_flags;
    e.chunk_cell[7] = kChunkKind;
    for (uint16_t i = 0; i < count; ++i) {
        const uint64_t w = e.compressed.words[i] | uint64_t(type) << 56;
        std::memcpy(e.chunk_cell.data() + 8 + 8 * i, &w, 8);
    }
    e.device_base = base;
    BT_INFO("rpf-replace", "0x%llx: packfile %p row %u (device base 0x%llx), was offset 0x%llx stored 0x%llx size "
                           "0x%llx%s -> %s: virtual 0x%llx stored 0x%llx size 0x%llx, %u chunk(s)\n",
            static_cast<unsigned long long>(e.hash), packfile, handle & 0xffff, static_cast<unsigned long long>(base),
            static_cast<unsigned long long>((load(locator, 8) & kMask40) << 4),
            static_cast<unsigned long long>((load(locator + 8, 8) & kMask40) << 4),
            static_cast<unsigned long long>(load(locator + 16, 8) & kMask44), chunks ? "" : " uncompressed",
            e.host_path.c_str(), static_cast<unsigned long long>(e.virtual_offset),
            static_cast<unsigned long long>(e.stored_size), static_cast<unsigned long long>(e.size), count);
    e.ready.store(true, std::memory_order_release);
    return true;
}

inline const uint8_t* RT_CALLBACK get_attribute(void* packfile, uint64_t attribute, uint32_t handle) {
    if (attribute != kLocator && attribute != kChunks) return g_get(packfile, attribute, handle);
    Entry* e = match(packfile, handle);
    if (!e || !prepare(*e, packfile, handle)) return g_get(packfile, attribute, handle);
    return attribute == kLocator ? e->locator.data() : e->chunk_cell.data();
}

inline bool RT_CALLBACK has_attribute(void* packfile, uint64_t attribute, uint32_t handle) {
    if (attribute == kChunks)
        if (Entry* e = match(packfile, handle); e && prepare(*e, packfile, handle)) return true;
    return g_has(packfile, attribute, handle);
}

inline void load_entries() {
    const std::string& all = sw::get(sw::RPF_REPLACE);
    for (std::size_t start = 0; start < all.size();) {
        std::size_t end = all.find(';', start);
        if (end == std::string::npos) end = all.size();
        const std::string item = all.substr(start, end - start);
        start = end + 1;
        const std::size_t eq = item.find('=');
        const std::string key = item.substr(0, eq);
        char* stop = nullptr;
        const uint64_t hash = std::strtoull(key.c_str(), &stop, 16);
        const std::size_t digits = key.size() - (key.rfind("0x", 0) == 0 ? 2 : 0);
        if (eq == std::string::npos || !stop || *stop || (digits != 8 && digits != 16)) {
            BT_WARN("rpf-replace", "'%s': expected <8 or 16 hex digit path hash>=<host file>\n", item.c_str());
            continue;
        }
        auto e = std::make_unique<Entry>();
        e->hash = hash;
        e->wide = digits == 16;
        e->host_path = item.substr(eq + 1);
        std::vector<uint8_t> data;
        if (FILE* f = std::fopen(e->host_path.c_str(), "rb")) {
            uint8_t chunk[1 << 16];
            for (std::size_t n; (n = std::fread(chunk, 1, sizeof(chunk), f)) > 0;)
                data.insert(data.end(), chunk, chunk + n);
            std::fclose(f);
        } else {
            BT_WARN("rpf-replace", "cannot read %s\n", e->host_path.c_str());
            continue;
        }
        std::string error = data.empty() ? "the file is empty" : "";
        if (data.empty() || !compress_chunks(data, e->compressed, error)) {
            BT_WARN("rpf-replace", "%s: %s\n", e->host_path.c_str(), error.c_str());
            continue;
        }
        e->size = data.size();
        e->stored_size = e->compressed.stored.size();
        e->virtual_offset = virtual_reads::add(std::move(e->compressed.stored), e->host_path);
        BT_INFO("rpf-replace", "0x%llx <- %s (%zu bytes, %llu stored)\n", static_cast<unsigned long long>(hash),
                e->host_path.c_str(), data.size(), static_cast<unsigned long long>(e->stored_size));
        entries().push_back(std::move(e));
    }
}

// Before any image code runs
inline void install(uint8_t* base) {
    if (!sw::is_set(sw::RPF_REPLACE)) return;
    load_entries();
    if (entries().empty()) return;
    uint8_t* get = base + kGetAttributeRva;
    uint8_t* has = base + kHasAttributeRva;
    if (std::memcmp(get, kThunkPrologue, sizeof(kThunkPrologue)) ||
        std::memcmp(has, kThunkPrologue, sizeof(kThunkPrologue))) {
        BT_WARN("rpf-replace", "not installed: the attribute getters differ from 1.0.2.1\n");
        entries().clear();
        return;
    }
    g_get = reinterpret_cast<GetFn>(get);
    g_has = reinterpret_cast<HasFn>(has);
    const bool get_slot = hooks::patch_slot(base, kGetAttributeSlotRva, get, reinterpret_cast<const void*>(&get_attribute));
    const bool has_slot = hooks::patch_slot(base, kHasAttributeSlotRva, has, reinterpret_cast<const void*>(&has_attribute));
    const auto get_calls = hooks::redirect_image_calls(base, kGetAttributeRva, [](uint8_t* target) {
        return hooks::make_jump_thunk(target, reinterpret_cast<const void*>(&get_attribute));
    });
    const auto has_calls = hooks::redirect_image_calls(base, kHasAttributeRva, [](uint8_t* target) {
        return hooks::make_jump_thunk(target, reinterpret_cast<const void*>(&has_attribute));
    });
    BT_INFO("rpf-replace", "%zu entr%s: vtable slots get %d has %d, direct calls get %zu has %zu\n", entries().size(),
            entries().size() == 1 ? "y" : "ies", get_slot, has_slot, get_calls.redirected, has_calls.redirected);
}

}  // namespace bootytrap::rpf_replace
