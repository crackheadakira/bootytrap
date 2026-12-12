#pragma once

// DEBUG: where the layer's device memory goes (sp35: the driver ran out of VRAM once textures streamed, and the
// desktop stalled with it). The context's vkAllocateMemory/vkFreeMemory are wrapped; each allocation is counted under
// the tag of the scope that made it, as device-local or not, and a periodic line sums them next to amdgpu's own count.

#include "os/win32_types.h"
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "core/log.h"
#include "core/switches.h"
#include "os/clock.h"
#include "os/thread.h"

namespace bootytrap::memory_report {

enum Tag : std::uint8_t { other, gpu_window, resource, mirror, host_import, buffer, texture, staging, heap, arena, device, kTags };

inline const char* tag_name(Tag t) {
    switch (t) {
    case gpu_window: return "GPU window";
    case resource: return "resources";
    case mirror: return "title mirrors";
    case buffer: return "buffers";
    case texture: return "textures";
    case staging: return "staging";
    case heap: return "heaps";
    case arena: return "arena";
    case device: return "device";
    case host_import: return "host imports";
    default: return "other";
    }
}

inline thread_local Tag current = other;

struct Scope {
    Tag previous;
    explicit Scope(Tag t) : previous(current) { current = t; }
    ~Scope() { current = previous; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

struct Allocation {
    VkDeviceSize size;
    Tag tag;
    bool device_local;
};

inline PFN_vkAllocateMemory real_allocate = nullptr;
inline PFN_vkFreeMemory real_free = nullptr;
inline std::uint32_t device_local_types = 0;
inline std::mutex live_mutex;
inline std::unordered_map<VkDeviceMemory, Allocation> live;
inline std::atomic<std::uint64_t> bytes[kTags][2] = {};
inline std::atomic<std::uint64_t> count[kTags][2] = {};

inline VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice device, const VkMemoryAllocateInfo* info,
                                               const VkAllocationCallbacks* callbacks, VkDeviceMemory* memory) {
    const VkResult result = real_allocate(device, info, callbacks, memory);
    if (result == VK_SUCCESS && info && memory && *memory) {
        const bool local = (device_local_types >> info->memoryTypeIndex) & 1;
        const Tag tag = current;
        bytes[tag][local] += info->allocationSize;
        ++count[tag][local];
        std::lock_guard lock(live_mutex);
        live[*memory] = {info->allocationSize, tag, local};
    }
    return result;
}

inline VKAPI_ATTR void VKAPI_CALL free(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* callbacks) {
    if (memory) {
        std::lock_guard lock(live_mutex);
        if (const auto it = live.find(memory); it != live.end()) {
            bytes[it->second.tag][it->second.device_local] -= it->second.size;
            --count[it->second.tag][it->second.device_local];
            live.erase(it);
        }
    }
    real_free(device, memory, callbacks);
}

inline void start_gtt_watch();

// Wraps the table's two entry points (once: the device's context is the one table that allocates the bulk).
inline void install(PFN_vkAllocateMemory& allocate_fn, PFN_vkFreeMemory& free_fn,
                    const VkPhysicalDeviceMemoryProperties& memory) {
    if (!allocate_fn || !free_fn || real_allocate) return;
    for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i)
        if (memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) device_local_types |= 1u << i;
    real_allocate = allocate_fn;
    real_free = free_fn;
    allocate_fn = &allocate;
    free_fn = &free;
    start_gtt_watch();
}

// amdgpu's VRAM and GTT use, read through Wine's Z: drive (sysfs); -1 when not found.
inline long long sysfs_mib(const char* file) {
    for (int card = 0; card < 4; ++card) {
        char path[96];
#if defined(_WIN32)  // under Wine, sysfs through its Z: drive
        std::snprintf(path, sizeof(path), "Z:\\sys\\class\\drm\\card%d\\device\\%s", card, file);
#else
        std::snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/%s", card, file);
#endif
        if (FILE* f = std::fopen(path, "r")) {
            unsigned long long v = 0;
            const bool ok = std::fscanf(f, "%llu", &v) == 1;
            std::fclose(f);
            if (ok) return static_cast<long long>(v >> 20);
        }
    }
    return -1;
}

// DEBUG: a thread that samples amdgpu's VRAM and GTT every 250 ms and logs a GTT jump of more than 256 MiB with what
// each tag of the layer allocated in the same interval (sp47/sp48: GTT rose by 1.9 GiB within seconds while about
// 2 GiB of VRAM was still free, and the guard ended the run).
inline void start_gtt_watch() {
    if (!sw::get(sw::REPORTS)) return;
    static std::atomic<bool> started{false};
    if (started.exchange(true)) return;
    std::thread([] { rt::os::name_this_thread("bt-mem-report");
        long long last_gtt = sysfs_mib("mem_info_gtt_used"), last_vram = sysfs_mib("mem_info_vram_used");
        if (last_gtt < 0) return;
        std::uint64_t last[kTags][2] = {};
        for (int t = 0; t < kTags; ++t)
            for (int l = 0; l < 2; ++l) last[t][l] = bytes[t][l].load();
        for (;;) {
            rt::os::sleep_ms(250);
            const long long gtt = sysfs_mib("mem_info_gtt_used"), vram = sysfs_mib("mem_info_vram_used");
            std::uint64_t now[kTags][2];
            for (int t = 0; t < kTags; ++t)
                for (int l = 0; l < 2; ++l) now[t][l] = bytes[t][l].load();
            static long long logged_gtt = last_gtt;
            if (gtt - last_gtt > 64 || gtt - logged_gtt > 256) {
                logged_gtt = gtt;
                std::string text;
                for (int t = 0; t < kTags; ++t)
                    for (int l = 0; l < 2; ++l) {
                        const long long delta = (long long)(now[t][l] >> 20) - (long long)(last[t][l] >> 20);
                        if (!delta) continue;
                        char part[96];
                        std::snprintf(part, sizeof(part), "; %s %s %+lld MiB", tag_name(Tag(t)), l ? "VRAM" : "host", delta);
                        text += part;
                    }
                BT_INFO("memory", "GTT rise: %lld -> %lld MiB (VRAM %lld -> %lld MiB) in 250 ms; the layer%s\n", last_gtt,
                        gtt, last_vram, vram, text.empty() ? ": no change" : text.c_str());
            }
            last_gtt = gtt;
            last_vram = vram;
            std::memcpy(last, now, sizeof(last));
        }
    }).detach();
}

// Memory the report's hook does not see, as text for its line (the title memory slabs, allocated before it is installed)
inline std::string (*extra_text)() = nullptr;

inline void report() {
    if (!real_allocate) return;
    std::string text;
    std::uint64_t local = 0, host = 0;
    for (int t = 0; t < kTags; ++t) {
        const std::uint64_t l = bytes[t][1].load(), h = bytes[t][0].load();
        local += l;
        host += h;
        if (!l && !h) continue;
        char part[128];
        std::snprintf(part, sizeof(part), "; %s %llu MiB VRAM (%llu) + %llu MiB host (%llu)", tag_name(Tag(t)),
                      (unsigned long long)(l >> 20), (unsigned long long)count[t][1].load(),
                      (unsigned long long)(h >> 20), (unsigned long long)count[t][0].load());
        text += part;
    }
    if (extra_text) text += extra_text();
    BT_INFO("memory", "layer %llu MiB VRAM + %llu MiB host%s | amdgpu VRAM %lld of %lld MiB, GTT %lld MiB\n",
            (unsigned long long)(local >> 20), (unsigned long long)(host >> 20), text.c_str(),
            sysfs_mib("mem_info_vram_used"), sysfs_mib("mem_info_vram_total"), sysfs_mib("mem_info_gtt_used"));
}

}  // namespace bootytrap::memory_report
