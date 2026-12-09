// Title memory slabs (docs/sparse_gpu_va.md, "Title memory slabs"): title memory the GPU reads lives in exportable
// Vulkan memory, bound into the GPU window at every console VA the title maps a page to for the GPU and mapped at
// every CPU address it maps it to, through patches/wine/0002's alias maps. One copy of the bytes, no syncing.
//
// A slab is one exportable VkDeviceMemory of kSlabBytes (a larger run gets its own); runs of 64 KiB pages are handed
// out from per-slab free lists. Placement follows the console memory type: write-combined and GPU-mostly memory in
// host-visible VRAM (the CPU writes it through the BAR, as the console's WC memory), coherent memory in cached system
// memory (GTT).
#pragma once

#include "os/win32_types.h"  // what vulkan_win32.h names (HANDLE, SECURITY_ATTRIBUTES), natively too
#if defined(_WIN32) && !defined(VK_USE_PLATFORM_WIN32_KHR)
#define VK_USE_PLATFORM_WIN32_KHR  // natively vulkan.h would include <windows.h> for it: vulkan_win32.h is named below
#endif
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_win32.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

#include "core/overlay_stats.h"
#include "os/vm.h"

namespace bootytrap::title_memory {

constexpr VkDeviceSize kPage = 0x10000;
constexpr VkDeviceSize kSlabBytes = VkDeviceSize(256) << 20;

// Under Wine, patches/wine/0002: chained to VkMemoryMapInfoKHR / VkMemoryUnmapInfoKHR, maps [offset, offset + size)
// of exportable memory at `address` (any number of times) or unmaps the alias there. Natively the slab's dma-buf is
// mapped directly (os::vm::map_file_over).
constexpr VkStructureType kAliasInfoType = static_cast<VkStructureType>(0x42545401);
struct AliasInfo {
    VkStructureType sType = kAliasInfoType;
    const void* pNext = nullptr;
    void* address = nullptr;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
};

enum class Placement { vram, gtt };

// A run of pages: [offset, offset + bytes) of `memory`
struct Pages {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize bytes = 0;
    Placement placement = Placement::gtt;
};

class Slabs {
public:
    // `bindable`: the memory types a sparse window buffer accepts (only those can be bound into the window)
    bool init(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceMemoryProperties& memory,
              std::uint32_t bindable) {
        device_ = device;
#define BOOTYTRAP_SLAB_FN(name) name##_ = reinterpret_cast<PFN_##name>(get(device, #name))
        BOOTYTRAP_SLAB_FN(vkAllocateMemory);
        BOOTYTRAP_SLAB_FN(vkFreeMemory);
#if defined(_WIN32)
        BOOTYTRAP_SLAB_FN(vkMapMemory2KHR);
        BOOTYTRAP_SLAB_FN(vkUnmapMemory2KHR);
        if (!vkMapMemory2KHR_ || !vkUnmapMemory2KHR_) return false;
#else
        BOOTYTRAP_SLAB_FN(vkGetMemoryFdKHR);
        if (!vkGetMemoryFdKHR_) return false;
#endif
#undef BOOTYTRAP_SLAB_FN
        if (!vkAllocateMemory_ || !vkFreeMemory_) return false;
        const auto find = [&](VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
            for (std::uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
                const VkMemoryPropertyFlags f = memory.memoryTypes[i].propertyFlags;
                if ((bindable >> i & 1) && (f & want) == want && !(f & avoid)) return i;
            }
            return ~0u;
        };
        type_[int(Placement::vram)] = find(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        type_[int(Placement::gtt)] = find(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                              VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        return type_[0] != ~0u && type_[1] != ~0u;
    }

    std::uint32_t memory_type(Placement p) const { return type_[int(p)]; }

    std::optional<Placement> placement_of(VkDeviceMemory memory) const {
        std::lock_guard lock(mutex_);
        for (const auto& slab : slabs_) {
            if (slab.memory == memory) return slab.placement;
        }
        return std::nullopt;
    }

    // `bytes` rounded up to whole pages, contiguous in one slab
    std::optional<Pages> allocate(Placement placement, VkDeviceSize bytes) {
        bytes = (bytes + kPage - 1) & ~(kPage - 1);
        if (!bytes) return std::nullopt;
        std::lock_guard lock(mutex_);
        for (Slab& s : slabs_) {
            if (s.placement != placement) continue;
            for (auto it = s.free.begin(); it != s.free.end(); ++it) {
                if (it->second < bytes) continue;
                const VkDeviceSize at = it->first, left = it->second - bytes;
                s.free.erase(it);
                if (left) s.free[at + bytes] = left;
                return Pages{s.memory, at, bytes, placement};
            }
        }
        const VkDeviceSize size = bytes > kSlabBytes ? bytes : kSlabBytes;
        VkExportMemoryAllocateInfo exportable{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
#if defined(_WIN32)
        exportable.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT;
#else
        exportable.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
#endif
        VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exportable};
        info.allocationSize = size;
        info.memoryTypeIndex = type_[int(placement)];
        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (vkAllocateMemory_(device_, &info, nullptr, &memory) != VK_SUCCESS) return std::nullopt;
        Slab s{memory, size, placement, {}};
#if !defined(_WIN32)
        // Natively the slab's dma-buf, kept for the process: every CPU alias is a shared map of it (map below)
        VkMemoryGetFdInfoKHR get{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
        get.memory = memory;
        get.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
        if (vkGetMemoryFdKHR_(device_, &get, &s.fd) != VK_SUCCESS) {
            vkFreeMemory_(device_, memory, nullptr);
            return std::nullopt;
        }
#endif
        if (size > bytes) s.free[bytes] = size - bytes;
        slabs_.push_back(std::move(s));
        allocated_[int(placement)] += size;
        (placement == Placement::vram ? stats::slab_vram_bytes : stats::slab_gtt_bytes) += size;
        return Pages{memory, 0, bytes, placement};
    }

    void free(const Pages& pages) {
        std::lock_guard lock(mutex_);
        for (Slab& s : slabs_) {
            if (s.memory != pages.memory) continue;
            auto it = s.free.emplace(pages.offset, pages.bytes).first;
            if (auto next = std::next(it); next != s.free.end() && it->first + it->second == next->first) {
                it->second += next->second;
                s.free.erase(next);
            }
            if (it != s.free.begin())
                if (auto prev = std::prev(it); prev->first + prev->second == it->first) {
                    prev->second += it->second;
                    s.free.erase(it);
                }
            return;
        }
    }

    // CPU alias of [offset, offset + bytes) of the run at `address` (64 KiB aligned): null when it fails
    void* map(const Pages& pages, VkDeviceSize offset, VkDeviceSize bytes, void* address) const {
#if !defined(_WIN32)
        const int fd = fd_of(pages.memory);
        return fd < 0 ? nullptr : rt::os::vm::map_file_over(fd, pages.offset + offset, address, bytes);
#endif
        AliasInfo alias;
        alias.address = address;
        alias.offset = pages.offset + offset;
        alias.size = bytes;
        VkMemoryMapInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &alias};
        info.memory = pages.memory;
        info.size = bytes;
        void* mapped = nullptr;
        return vkMapMemory2KHR_(device_, &info, &mapped) == VK_SUCCESS ? mapped : nullptr;
    }

    // Ends the alias at `address`; the range stays reserved
    bool unmap(VkDeviceMemory memory, void* address, VkDeviceSize bytes) const {
#if !defined(_WIN32)
        (void)memory;
        return rt::os::vm::unmap_file_over(address, bytes);
#endif
        AliasInfo alias;
        alias.address = address;
        alias.size = bytes;
        VkMemoryUnmapInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR, &alias};
        info.memory = memory;
        return vkUnmapMemory2KHR_(device_, &info) == VK_SUCCESS;
    }

    VkDeviceSize size(VkDeviceMemory memory) const {
        std::lock_guard lock(mutex_);
        for (const Slab& s : slabs_)
            if (s.memory == memory) return s.size;
        return 0;
    }

    VkDeviceSize allocated(Placement p) const {
        std::lock_guard lock(mutex_);
        return allocated_[int(p)];
    }

private:
    struct Slab {
        VkDeviceMemory memory;
        VkDeviceSize size;
        Placement placement;
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> bytes
        int fd = -1;                                // natively: the slab's dma-buf
    };

    int fd_of(VkDeviceMemory memory) const {
        std::lock_guard lock(mutex_);
        for (const Slab& s : slabs_)
            if (s.memory == memory) return s.fd;
        return -1;
    }
    VkDevice device_ = VK_NULL_HANDLE;
    PFN_vkAllocateMemory vkAllocateMemory_ = nullptr;
    PFN_vkFreeMemory vkFreeMemory_ = nullptr;
    PFN_vkMapMemory2KHR vkMapMemory2KHR_ = nullptr;
    PFN_vkUnmapMemory2KHR vkUnmapMemory2KHR_ = nullptr;
#if !defined(_WIN32)
    PFN_vkGetMemoryFdKHR vkGetMemoryFdKHR_ = nullptr;
#endif
    std::uint32_t type_[2] = {~0u, ~0u};
    mutable std::mutex mutex_;
    std::vector<Slab> slabs_;
    VkDeviceSize allocated_[2] = {0, 0};
};

}  // namespace bootytrap::title_memory
