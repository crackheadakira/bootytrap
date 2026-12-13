// VulkanQueue: tile mappings of sparse resources (UpdateTileMappings, CopyTileMappings, title-texture tiles).
#pragma once

#include "diag/tracy.h"
#include "vulkan/vulkan_queue.h"
#include "vulkan/vulkan_replay.h"
#include "vulkan/resource_tiling.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

namespace bootytrap {

inline bool VulkanQueue::bind_title_tiles(ResourceId id, std::map<std::uint64_t, TileMapping>& changes) {
    std::lock_guard state(state_mutex_);
    std::unique_lock lock(context_.resource_mutex_);
    const auto it = context_.sparse_resources_.find(id);
    if (it == context_.sparse_resources_.end()) return false;
    return bind_tiles(id, it->second, changes);
}

inline bool VulkanQueue::copy_tile_mappings(ResourceId dst, std::span<const TileRegion> dst_regions, ResourceId src,
                                            std::span<const TileRegion> src_regions) {
    std::lock_guard state(state_mutex_);
    std::unique_lock lock(context_.resource_mutex_);
    const auto source = context_.sparse_resources_.find(src), target = context_.sparse_resources_.find(dst);
    if (source == context_.sparse_resources_.end() || target == context_.sparse_resources_.end() ||
        bool(source->second->image) != bool(target->second->image) || src_regions.size() != dst_regions.size())
        return false;
    // Read the complete source mapping before changing any destination slot, including copies within one resource.
    std::map<std::uint64_t, TileMapping> changes;
    for (std::size_t row = 0; row < src_regions.size(); ++row) {
        const auto from = src_regions[row], to = dst_regions[row];
        if (!valid_tiles(*source->second, from) || !valid_tiles(*target->second, to) || from.count != to.count)
            return false;
        for (std::uint64_t i = 0; i < from.count; ++i) {
            const auto page = source->second->mapped.find(from.first + i);
            changes.emplace(to.first + i, page == source->second->mapped.end() ? TileMapping{} : page->second);
        }
    }
    return bind_tiles(dst, target->second, changes);
}

inline bool VulkanQueue::initialize_sparse_image_layout(ResourceId id) {
    std::lock_guard lock(context_.tracker_mutex_);
    if (context_.tracker_.layout(id, 0) != VK_IMAGE_LAYOUT_UNDEFINED) return true;
    auto* slot = acquire();
    if (!slot) return false;
    const VkCommandBuffer command_buffer = slot->buffer;
    auto& vk = context_.vk;
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk.vkBeginCommandBuffer(command_buffer, &begin) != VK_SUCCESS) {
        slot->ticket = 0;
        return false;
    }
    // Transition while the image is still unbound. Doing this after binding could discard another image's
    // contents in an aliased page. Subsequent uses keep the image in GENERAL.
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, context_.resources_.at(id).mip_levels, 0, 1};
    detail::image_barrier(context_.replay_, command_buffer, context_.resources_.at(id), range,
                          VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                          VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                          VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    if (vk.vkEndCommandBuffer(command_buffer) != VK_SUCCESS || !submit(command_buffer, VK_NULL_HANDLE, 0)) {
        slot->ticket = 0;
        return false;
    }
    context_.tracker_.set(id, range, VK_IMAGE_LAYOUT_GENERAL);
    return true;
}

inline bool VulkanQueue::bind_tiles(ResourceId id, const std::shared_ptr<SparseResource>& resource,
                                    std::map<std::uint64_t, TileMapping>& changes) {
    auto& vk = context_.vk;
    if (!vk.vkQueueBindSparse || context_.is_device_lost()) return false;
    PendingBindings pending{0, {}, resource};
    std::vector<VkSparseMemoryBind> binds;
    std::vector<VkSparseImageMemoryBind> image_binds;
    std::vector<VkSparseMemoryBind> tail_binds;  // an image's packed tail, bound opaquely
    for (const auto& [index, page] : changes) {
        const auto old = resource->mapped.find(index);
        if (old != resource->mapped.end()) {
            if (old->second == page) continue;
            pending.old_heaps.push_back(old->second.heap);
        } else if (!page.heap) {
            continue;
        }
        if (page.heap && !(resource->memory_types & (1u << page.heap->memory_type))) return false;
        const VkDeviceMemory memory = page.heap ? page.heap->memory : VK_NULL_HANDLE;
        if (resource->image) {
            const ResourceTiling& t = resource->tiling;
            if (t.packed_tiles && index >= t.packed_start && index < std::uint64_t(t.packed_start) + t.packed_tiles) {
                tail_binds.push_back({resource->tail_offset + (index - t.packed_start) * tile_size_in_bytes,
                                      tile_size_in_bytes, memory, page.offset, 0});
                continue;
            }
            const auto shape = t.shape;
            const auto extent = resource->image_extent;
            for (std::uint32_t mip = 0; mip < t.standard_mips && mip < t.subresources.size(); ++mip) {
                const SubresourceTiling& sub = t.subresources[mip];
                const std::uint64_t tiles = std::uint64_t(sub.width) * sub.height;
                if (index < sub.start || index >= sub.start + tiles) continue;
                const std::uint64_t local = index - sub.start;
                const auto x = std::uint32_t(local % sub.width) * shape.width;
                const auto y = std::uint32_t(local / sub.width) * shape.height;
                const std::uint32_t mip_w = std::max(1u, extent.width >> mip), mip_h = std::max(1u, extent.height >> mip);
                image_binds.push_back({
                    {VK_IMAGE_ASPECT_COLOR_BIT, mip, 0}, {std::int32_t(x), std::int32_t(y), 0},
                    {std::min(shape.width, mip_w - x), std::min(shape.height, mip_h - y), 1},
                    memory, page.offset, 0});
                break;
            }
            continue;
        }
        const VkDeviceSize resource_offset = index * tile_size_in_bytes;
        if (!binds.empty()) {
            auto& previous = binds.back();
            if (previous.resourceOffset + previous.size == resource_offset && previous.memory == memory &&
                (!memory || previous.memoryOffset + previous.size == page.offset)) {
                previous.size += tile_size_in_bytes;
                continue;
            }
        }
        binds.push_back({resource_offset, tile_size_in_bytes, memory, page.offset, 0});
    }
    if (binds.empty() && image_binds.empty() && tail_binds.empty()) return true;
    if ((!image_binds.empty() || !tail_binds.empty()) && !initialize_sparse_image_layout(id)) return false;
    const auto ticket = submitted_ + 1;
    pending.ticket = ticket;
    collect_bindings(completed());
    auto semaphores = waits_;
    auto values = wait_values_;
    // Sparse binds are not ordered against work on the same Vulkan queue by submission order alone.
    if (submitted_) {
        semaphores.push_back(progress_);
        values.push_back(submitted_);
    }
    VkTimelineSemaphoreSubmitInfo tickets{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    tickets.waitSemaphoreValueCount = std::uint32_t(values.size());
    tickets.pWaitSemaphoreValues = values.data();
    tickets.signalSemaphoreValueCount = 1;
    tickets.pSignalSemaphoreValues = &ticket;
    const VkSparseBufferMemoryBindInfo buffer_bind{resource->buffer, std::uint32_t(binds.size()), binds.data()};
    const VkSparseImageMemoryBindInfo image_bind{
        resource->image, std::uint32_t(image_binds.size()), image_binds.data()};
    VkBindSparseInfo info{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, &tickets};
    info.waitSemaphoreCount = std::uint32_t(semaphores.size());
    info.pWaitSemaphores = semaphores.data();
    if (!binds.empty()) {
        info.bufferBindCount = 1;
        info.pBufferBinds = &buffer_bind;
    }
    if (!image_binds.empty()) {
        info.imageBindCount = 1;
        info.pImageBinds = &image_bind;
    }
    const VkSparseImageOpaqueMemoryBindInfo tail_bind{
        resource->image, std::uint32_t(tail_binds.size()), tail_binds.data()};
    if (!tail_binds.empty()) {
        info.imageOpaqueBindCount = 1;
        info.pImageOpaqueBinds = &tail_bind;
    }
    info.signalSemaphoreCount = 1;
    info.pSignalSemaphores = &progress_;
    pending_bindings_.push_back(std::move(pending));
    {
        ZoneScopedN("tile bind");
        std::lock_guard lock(context_.submit_mutex());
        const auto result = vk.vkQueueBindSparse(queue_, 1, &info, VK_NULL_HANDLE);
        if (result != VK_SUCCESS) {
            if (result == VK_ERROR_DEVICE_LOST) context_.mark_device_lost();
            pending_bindings_.pop_back();
            return false;
        }
        context_.record_submit_locked(progress_, ticket);
    }
    submitted_ = last_sparse_ = ticket;
    clear_waits(ticket);
    for (auto it = changes.begin(); it != changes.end();) {
        resource->mapped.erase(it->first);
        if (it->second.heap) ++it;
        else it = changes.erase(it);
    }
    resource->mapped.merge(changes);
    return true;
}

} // namespace bootytrap
