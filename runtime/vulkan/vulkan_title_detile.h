// The GPU detiler for console-tiled title textures (shaders/builtin/title_detile.comp): the title's tiled bytes are
// already GPU memory at heap_base + VA (slab pages bound in the window, other pages mirrored there), so a mip is
// detiled there into linear rows of an upload buffer, which the list then copies into the image. sp460: the CPU detile
// and upload were 16% of the submitting thread in game.
#pragma once
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdint>

#include "shaders/builtin/title_detile_spv.h"
#include "vulkan/command_list.h"

namespace bootytrap {

class TitleDetiler {
public:
    TitleDetiler(PFN_vkGetDeviceProcAddr get, VkDevice device, std::uint32_t max_groups_y)
        : get_(get), device_(device), max_groups_y_(max_groups_y) {
        ready_ = make_pipeline();
    }
    ~TitleDetiler() {
        if (pipeline_) fn<PFN_vkDestroyPipeline>("vkDestroyPipeline")(device_, pipeline_, nullptr);
        if (layout_) fn<PFN_vkDestroyPipelineLayout>("vkDestroyPipelineLayout")(device_, layout_, nullptr);
    }
    TitleDetiler(const TitleDetiler&) = delete;
    TitleDetiler& operator=(const TitleDetiler&) = delete;

    bool ready() const { return ready_; }

    void emit(VkCommandBuffer cb, std::uint64_t heap_base, VkBuffer buffer, VkDeviceSize offset,
              const DetileToBuffer& d) const {
        const auto barrier = fn<PFN_vkCmdPipelineBarrier>("vkCmdPipelineBarrier");
        VkBufferDeviceAddressInfo info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        info.buffer = buffer;
        const VkDeviceAddress destination = fn<PFN_vkGetBufferDeviceAddress>("vkGetBufferDeviceAddress")(device_, &info);
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &before, 0, nullptr,
                0, nullptr);
        fn<PFN_vkCmdBindPipeline>("vkCmdBindPipeline")(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
        struct Push {
            VkDeviceAddress source, destination;
            std::uint32_t width, height, origin_x, origin_y, tiles_x, log_bytes, four_k, row_words;
        };
        static_assert(sizeof(Push) == 48);
        for (std::uint32_t first = 0; first < d.height; first += max_groups_y_) {
            const std::uint32_t rows = std::min(max_groups_y_, d.height - first);
            const Push push{heap_base + d.src_va, destination + offset + VkDeviceSize(first) * d.row_words * 4,
                            d.width, rows, d.origin_x, d.origin_y + first, d.tiles_x, d.log_bytes, d.four_k,
                            d.row_words};
            fn<PFN_vkCmdPushConstants>("vkCmdPushConstants")(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push),
                                                             &push);
            fn<PFN_vkCmdDispatch>("vkCmdDispatch")(cb, (d.row_words + 63) / 64, rows, 1);
        }
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        after.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_MEMORY_READ_BIT;
        barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &after, 0, nullptr,
                0, nullptr);
    }

private:
    template <typename T>
    T fn(const char* name) const {
        return reinterpret_cast<T>(get_(device_, name));
    }

    bool make_pipeline() {
        for (const char* name : {"vkGetBufferDeviceAddress", "vkCreateShaderModule", "vkDestroyShaderModule",
                                 "vkCreatePipelineLayout", "vkDestroyPipelineLayout", "vkCreateComputePipelines",
                                 "vkDestroyPipeline", "vkCmdPipelineBarrier", "vkCmdBindPipeline", "vkCmdPushConstants",
                                 "vkCmdDispatch"})
            if (!get_(device_, name)) return false;
        VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader.codeSize = sizeof(title_detile_spirv);
        shader.pCode = title_detile_spirv;
        VkShaderModule module = VK_NULL_HANDLE;
        bool ok = fn<PFN_vkCreateShaderModule>("vkCreateShaderModule")(device_, &shader, nullptr, &module) == VK_SUCCESS;
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &range;
        ok = ok && fn<PFN_vkCreatePipelineLayout>("vkCreatePipelineLayout")(device_, &layout_info, nullptr, &layout_) ==
                       VK_SUCCESS;
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.layout = layout_;
        ok = ok && fn<PFN_vkCreateComputePipelines>("vkCreateComputePipelines")(device_, VK_NULL_HANDLE, 1, &info,
                                                                                nullptr, &pipeline_) == VK_SUCCESS;
        if (module) fn<PFN_vkDestroyShaderModule>("vkDestroyShaderModule")(device_, module, nullptr);
        return ok;
    }

    PFN_vkGetDeviceProcAddr get_;
    VkDevice device_;
    std::uint32_t max_groups_y_;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    bool ready_ = false;
};

}  // namespace bootytrap
