// Unit tests for Vulkan13Features and device_proc_or_khr (runtime/vulkan/vulkan13_features.h). CPU-only, no Vulkan
// instance and no GPU: synthetic callbacks exercise the pre-1.3 rejection and the 1.3 core path.
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include "vulkan/vulkan13_features.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#define EXPECT(condition) do { \
    if (!(condition)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); return 1; } \
} while (0)

using bootytrap::Vulkan13Features;
using bootytrap::device_proc_or_khr;

namespace {

struct FakeDevice {
    VkBool32 dynamic_rendering = VK_TRUE;
    VkBool32 synchronization2 = VK_TRUE;
    VkBool32 demote = VK_TRUE;
    VkBool32 subgroup_size_control = VK_FALSE;
    VkBool32 compute_full_subgroups = VK_FALSE;
    int features2_calls = 0;
    std::vector<VkStructureType> queried_types;
};

FakeDevice* g_device = nullptr;

VKAPI_ATTR void VKAPI_CALL fake_get_features2(VkPhysicalDevice, VkPhysicalDeviceFeatures2* features) {
    ++g_device->features2_calls;
    g_device->queried_types.clear();
    for (auto* node = static_cast<VkBaseOutStructure*>(features->pNext); node; node = node->pNext) {
        g_device->queried_types.push_back(node->sType);
        if (node->sType != VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES) continue;
        auto* f = reinterpret_cast<VkPhysicalDeviceVulkan13Features*>(node);
        f->dynamicRendering = g_device->dynamic_rendering;
        f->synchronization2 = g_device->synchronization2;
        f->shaderDemoteToHelperInvocation = g_device->demote;
        f->subgroupSizeControl = g_device->subgroup_size_control;
        f->computeFullSubgroups = g_device->compute_full_subgroups;
    }
}

// Not inlined: GCC 16 at -O2 dropped the stores to a stack struct whose address went only into the chain it walks
[[gnu::noinline]] std::vector<VkStructureType> chain_types(const void* head) {
    std::vector<VkStructureType> types;
    for (const void* node = head; node;) {
        VkBaseInStructure base;
        std::memcpy(&base, node, sizeof(base));
        types.push_back(base.sType);
        node = base.pNext;
    }
    return types;
}

VKAPI_ATTR void VKAPI_CALL stub_core() {}
VKAPI_ATTR void VKAPI_CALL stub_khr() {}
VKAPI_ATTR void VKAPI_CALL stub_ext() {}

struct ProcLookup {
    const char* core_name = nullptr;
    const char* khr_name = nullptr;
    const char* ext_name = nullptr;
    std::vector<std::string> queries;
};

ProcLookup* g_proc = nullptr;

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL fake_get_device_proc(VkDevice, const char* name) {
    g_proc->queries.emplace_back(name);
    if (g_proc->core_name && std::strcmp(name, g_proc->core_name) == 0) return stub_core;
    if (g_proc->khr_name && std::strcmp(name, g_proc->khr_name) == 0) return stub_khr;
    if (g_proc->ext_name && std::strcmp(name, g_proc->ext_name) == 0) return stub_ext;
    return nullptr;
}

}  // namespace

int main() {
    // Vulkan 1.3: one features2 query of VkPhysicalDeviceVulkan13Features, and the enable chain.
    {
        FakeDevice dev;
        dev.subgroup_size_control = VK_TRUE;
        g_device = &dev;

        Vulkan13Features v13;
        v13.query(VK_NULL_HANDLE, VK_API_VERSION_1_3, fake_get_features2);
        EXPECT(dev.features2_calls == 1);
        EXPECT(dev.queried_types.size() == 1 &&
               dev.queried_types[0] == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
        EXPECT(v13.usable() && v13.dynamic_rendering && v13.synchronization2 && v13.demote_to_helper);
        EXPECT(v13.subgroup_size_control && !v13.compute_full_subgroups);

        VkBaseOutStructure tail{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, nullptr};
        void* head = v13.enable(&tail);
        const auto* enable13 = static_cast<const VkPhysicalDeviceVulkan13Features*>(head);
        EXPECT(enable13->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
        EXPECT(enable13->dynamicRendering == VK_TRUE && enable13->synchronization2 == VK_TRUE);
        EXPECT(enable13->shaderDemoteToHelperInvocation == VK_TRUE);
        EXPECT(enable13->subgroupSizeControl == VK_TRUE && enable13->computeFullSubgroups == VK_FALSE);
        EXPECT(enable13->pNext == &tail);

        // A later feature struct inserted through next() goes between enable13 and tail.
        VkBaseOutStructure extra{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, nullptr};
        extra.pNext = static_cast<VkBaseOutStructure*>(*v13.next());
        *v13.next() = &extra;
        const auto types = chain_types(head);
        EXPECT(types.size() == 3);
        EXPECT(types[0] == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
        EXPECT(types[1] == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
        EXPECT(types[2] == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    }

    // Missing any required feature is not usable; Vulkan 1.4 takes the same path.
    {
        FakeDevice dev;
        g_device = &dev;
        Vulkan13Features v13;
        dev.synchronization2 = VK_FALSE;
        v13.query(VK_NULL_HANDLE, VK_MAKE_API_VERSION(0, 1, 4, 0), fake_get_features2);
        EXPECT(v13.dynamic_rendering && !v13.synchronization2 && !v13.usable());
        dev.synchronization2 = VK_TRUE;
        dev.dynamic_rendering = VK_FALSE;
        v13.query(VK_NULL_HANDLE, VK_API_VERSION_1_3, fake_get_features2);
        EXPECT(!v13.dynamic_rendering && !v13.usable());
        dev.dynamic_rendering = VK_TRUE;
        dev.demote = VK_FALSE;
        v13.query(VK_NULL_HANDLE, VK_API_VERSION_1_3, fake_get_features2);
        EXPECT(!v13.demote_to_helper && !v13.usable());
    }

    // Before 1.3, and with no callback, nothing qualifies, no query runs, and an earlier query's flags are reset.
    {
        FakeDevice dev;
        dev.subgroup_size_control = VK_TRUE;
        g_device = &dev;
        Vulkan13Features v13;
        v13.query(VK_NULL_HANDLE, VK_API_VERSION_1_3, fake_get_features2);
        EXPECT(v13.usable() && v13.subgroup_size_control);
        dev.features2_calls = 0;
        v13.query(VK_NULL_HANDLE, VK_API_VERSION_1_2, fake_get_features2);
        EXPECT(!v13.usable() && !v13.subgroup_size_control && dev.features2_calls == 0);
        v13.query(VK_NULL_HANDLE, VK_API_VERSION_1_3, nullptr);
        EXPECT(!v13.usable());
    }

    // choose() keeps the chosen device's flags when the candidate is queried again.
    {
        FakeDevice dev;
        dev.subgroup_size_control = VK_TRUE;
        dev.compute_full_subgroups = VK_TRUE;
        g_device = &dev;
        Vulkan13Features candidate, chosen;
        candidate.query(VK_NULL_HANDLE, VK_API_VERSION_1_3, fake_get_features2);
        chosen.choose(candidate);
        candidate.query(VK_NULL_HANDLE, VK_API_VERSION_1_1, fake_get_features2);
        EXPECT(!candidate.usable());
        EXPECT(chosen.usable() && chosen.subgroup_size_control && chosen.compute_full_subgroups);
        VkBaseOutStructure tail{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, nullptr};
        const auto* enable13 = static_cast<const VkPhysicalDeviceVulkan13Features*>(chosen.enable(&tail));
        EXPECT(enable13->subgroupSizeControl == VK_TRUE && enable13->computeFullSubgroups == VK_TRUE);
        EXPECT(enable13->shaderDemoteToHelperInvocation == VK_TRUE && enable13->pNext == &tail);
    }

    // device_proc_or_khr resolves core first, then KHR, then EXT, else null.
    {
        ProcLookup lookup;
        g_proc = &lookup;

        lookup.core_name = "vkCmdPipelineBarrier2";
        lookup.khr_name = "vkCmdPipelineBarrier2KHR";
        lookup.ext_name = "vkCmdPipelineBarrier2EXT";
        EXPECT(device_proc_or_khr(fake_get_device_proc, VK_NULL_HANDLE, "vkCmdPipelineBarrier2") == stub_core);
        EXPECT(lookup.queries.size() == 1 && lookup.queries[0] == "vkCmdPipelineBarrier2");

        lookup.queries.clear();
        lookup.core_name = nullptr;
        EXPECT(device_proc_or_khr(fake_get_device_proc, VK_NULL_HANDLE, "vkCmdPipelineBarrier2") == stub_khr);
        EXPECT(lookup.queries.size() == 2 && lookup.queries[1] == "vkCmdPipelineBarrier2KHR");

        lookup.queries.clear();
        lookup.khr_name = nullptr;
        lookup.ext_name = "vkCmdSetPrimitiveTopologyEXT";
        EXPECT(device_proc_or_khr(fake_get_device_proc, VK_NULL_HANDLE, "vkCmdSetPrimitiveTopology") == stub_ext);
        EXPECT(lookup.queries.size() == 3 && lookup.queries[2] == "vkCmdSetPrimitiveTopologyEXT");

        lookup.queries.clear();
        lookup.ext_name = nullptr;
        EXPECT(device_proc_or_khr(fake_get_device_proc, VK_NULL_HANDLE, "vkCmdBeginRendering") == nullptr);
        EXPECT(lookup.queries.size() == 3);
    }

    std::printf("vulkan13_features: all checks passed\n");
    return 0;
}
