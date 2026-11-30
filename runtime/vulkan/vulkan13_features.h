#pragma once

// The Vulkan 1.3 core features the D3D12 layer needs: dynamicRendering, synchronization2 and
// shaderDemoteToHelperInvocation (a pixel's discard, which keeps the lane a helper for derivatives), all required by
// Vulkan 1.3, plus the optional subgroupSizeControl and computeFullSubgroups. Graphics pipelines also use the 1.3 core
// dynamic states. A device older than 1.3 never qualifies: the translators emit SPIR-V 1.6.
//
//   bootytrap::Vulkan13Features v13;
//   v13.query(physical, props.apiVersion, get_features2);   // per candidate
//   if (!v13.usable()) continue;
//   enable12.pNext = v13.enable(chain);       // chain: what came after VkPhysicalDeviceVulkan13Features
//   ... v13.next() is where later feature structs go

#include <vulkan/vulkan.h>

#include <cstdint>
#include <string>

namespace bootytrap {

class Vulkan13Features {
public:
    Vulkan13Features() = default;
    Vulkan13Features(const Vulkan13Features&) = delete;  // enable() links pointers into this object
    Vulkan13Features& operator=(const Vulkan13Features&) = delete;

    bool dynamic_rendering = false;
    bool synchronization2 = false;
    bool demote_to_helper = false;
    bool subgroup_size_control = false;
    bool compute_full_subgroups = false;

    bool usable() const { return dynamic_rendering && synchronization2 && demote_to_helper; }

    // Fills the flags above for one physical device.
    void query(VkPhysicalDevice physical, std::uint32_t api_version, PFN_vkGetPhysicalDeviceFeatures2 features2) {
        dynamic_rendering = synchronization2 = demote_to_helper = subgroup_size_control = compute_full_subgroups = false;
        if (!features2 || api_version < VK_API_VERSION_1_3) return;
        VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f13};
        features2(physical, &query);
        dynamic_rendering = f13.dynamicRendering == VK_TRUE;
        synchronization2 = f13.synchronization2 == VK_TRUE;
        demote_to_helper = f13.shaderDemoteToHelperInvocation == VK_TRUE;
        subgroup_size_control = f13.subgroupSizeControl == VK_TRUE;
        compute_full_subgroups = f13.computeFullSubgroups == VK_TRUE;
    }

    // Copies the flags of the device query() chose (a later query() for another candidate overwrites them).
    void choose(const Vulkan13Features& from) {
        dynamic_rendering = from.dynamic_rendering;
        synchronization2 = from.synchronization2;
        demote_to_helper = from.demote_to_helper;
        subgroup_size_control = from.subgroup_size_control;
        compute_full_subgroups = from.compute_full_subgroups;
    }

    // The struct that enables the features, ahead of `chain`; returns it for VkPhysicalDeviceVulkan12Features'
    // pNext. Call once, after query() or choose().
    void* enable(void* chain) {
        enable13_.pNext = chain;
        enable13_.dynamicRendering = VK_TRUE;
        enable13_.synchronization2 = VK_TRUE;
        enable13_.shaderDemoteToHelperInvocation = VK_TRUE;
        enable13_.subgroupSizeControl = subgroup_size_control ? VK_TRUE : VK_FALSE;
        enable13_.computeFullSubgroups = compute_full_subgroups ? VK_TRUE : VK_FALSE;
        return &enable13_;
    }

    // Where a feature struct goes to follow these: insert with `s.pNext = *next(); *next() = &s;`.
    void** next() { return &enable13_.pNext; }

private:
    VkPhysicalDeviceVulkan13Features enable13_{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
};

// A device function by its core name, or else by its KHR or EXT name (an extension function not promoted to core on
// the device's version).
inline PFN_vkVoidFunction device_proc_or_khr(PFN_vkGetDeviceProcAddr get, VkDevice device, const char* name) {
    if (const PFN_vkVoidFunction function = get(device, name)) return function;
    if (const PFN_vkVoidFunction function = get(device, (std::string(name) + "KHR").c_str())) return function;
    return get(device, (std::string(name) + "EXT").c_str());
}

} // namespace bootytrap
