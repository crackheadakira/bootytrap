#pragma once

// DEBUG: BOOTYTRAP_PIPELINE_STATS=<name parts, |-separated>: pipelines whose shader names hold one of the parts are
// created with VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR, and the driver's statistics of each of their
// executables (registers, spills, instructions, waves per SIMD on RADV) are logged once per pipeline name

#include <vulkan/vulkan.h>

#include <cstdio>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/switches.h"

namespace bootytrap::pipeline_stats {

inline const std::vector<std::string>& parts() {
    static const std::vector<std::string> out = [] {
        std::vector<std::string> v;
        const std::string& s = sw::get(sw::PIPELINE_STATS);
        for (std::size_t at = 0; at < s.size();) {
            const std::size_t end = std::min(s.find('|', at), s.size());
            if (end > at) v.push_back(s.substr(at, end - at));
            at = end + 1;
        }
        return v;
    }();
    return out;
}

inline bool requested() { return !parts().empty(); }

inline PFN_vkGetPipelineExecutablePropertiesKHR g_properties = nullptr;
inline PFN_vkGetPipelineExecutableStatisticsKHR g_statistics = nullptr;

inline void init(VkDevice device, PFN_vkGetDeviceProcAddr get) {
    g_properties = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        get(device, "vkGetPipelineExecutablePropertiesKHR"));
    g_statistics = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        get(device, "vkGetPipelineExecutableStatisticsKHR"));
    BT_INFO("pipeline stats", "capturing statistics for %zu name part(s)%s\n", parts().size(),
            g_properties && g_statistics ? "" : " (the device has no pipeline executable properties: none)");
}

// Whether `name` is one to capture: adds the capture flag to `flags`
inline bool want(const std::string& name, VkPipelineCreateFlags& flags) {
    if (!g_properties || !g_statistics) return false;
    for (const std::string& p : parts())
        if (name.find(p) != std::string::npos) {
            flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
            return true;
        }
    return false;
}

inline void report(VkDevice device, VkPipeline pipeline, const std::string& name) {
    if (!pipeline || !g_properties || !g_statistics) return;
    {
        static std::mutex mutex;
        static std::set<std::string> told;
        std::lock_guard lock(mutex);
        if (!told.insert(name).second) return;
    }
    VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    info.pipeline = pipeline;
    std::uint32_t count = 0;
    if (g_properties(device, &info, &count, nullptr) != VK_SUCCESS || !count) return;
    std::vector<VkPipelineExecutablePropertiesKHR> executables(count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (g_properties(device, &info, &count, executables.data()) != VK_SUCCESS) return;
    for (std::uint32_t i = 0; i < count; ++i) {
        VkPipelineExecutableInfoKHR which{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        which.pipeline = pipeline;
        which.executableIndex = i;
        std::uint32_t n = 0;
        if (g_statistics(device, &which, &n, nullptr) != VK_SUCCESS) continue;
        std::vector<VkPipelineExecutableStatisticKHR> stats(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        if (g_statistics(device, &which, &n, stats.data()) != VK_SUCCESS) continue;
        std::string text;
        char one[96];
        for (const auto& s : stats) {
            switch (s.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                std::snprintf(one, sizeof(one), " %s=%u;", s.name, unsigned(s.value.b32));
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                std::snprintf(one, sizeof(one), " %s=%lld;", s.name, (long long)s.value.i64);
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                std::snprintf(one, sizeof(one), " %s=%llu;", s.name, (unsigned long long)s.value.u64);
                break;
            default:
                std::snprintf(one, sizeof(one), " %s=%.2f;", s.name, s.value.f64);
                break;
            }
            text += one;
        }
        BT_INFO("pipeline stats", "%s [%s, subgroup %u]:%s\n", name.c_str(), executables[i].name,
                executables[i].subgroupSize, text.c_str());
    }
}

}  // namespace bootytrap::pipeline_stats
