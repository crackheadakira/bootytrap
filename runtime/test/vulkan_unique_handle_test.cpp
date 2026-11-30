#include "vulkan/vulkan_unique_handle.h"

#include <cstdint>
#include <type_traits>

namespace {
using View = bootytrap::UniqueVkDeviceHandle<VkImageView>;
static_assert(!std::is_copy_constructible_v<View>);
static_assert(!std::is_copy_assignable_v<View>);
static_assert(std::is_nothrow_move_assignable_v<View>);

template <class Handle>
Handle fake(std::uintptr_t value) {
    if constexpr (std::is_pointer_v<Handle>) return reinterpret_cast<Handle>(value);
    else return static_cast<Handle>(value);
}

VkDevice last_device = VK_NULL_HANDLE;
VkImageView destroyed[3]{};
unsigned count = 0;

VKAPI_ATTR void VKAPI_CALL destroy_view(VkDevice device, VkImageView view, const VkAllocationCallbacks*) {
    last_device = device;
    if (count < 3) destroyed[count] = view;
    ++count;
}
unsigned destroy_order = 0;

VKAPI_ATTR void VKAPI_CALL destroy_buffer(VkDevice, VkBuffer, const VkAllocationCallbacks*) {
    destroy_order = 1;
}

VKAPI_ATTR void VKAPI_CALL free_memory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
    destroy_order = destroy_order == 1 ? 2 : 3;
}
}  // namespace

int main() {
    const auto device = fake<VkDevice>(1);
    const auto sampled = fake<VkImageView>(2);
    const auto storage = fake<VkImageView>(3);
    const auto transferred = fake<VkImageView>(4);
    {
        View first(device, destroy_view, sampled);
        View moved(std::move(first));
        if (first || moved.get() != sampled || count != 0) return 1;

        View second(device, destroy_view, storage);
        second = std::move(moved);
        if (moved || second.get() != sampled || count != 1 || destroyed[0] != storage) return 2;

        View published(device, destroy_view, transferred);
        if (published.release() != transferred || published) return 3;
        published.reset();
    }
    if (count != 2 || destroyed[1] != sampled || last_device != device) return 4;

    struct StagingOwners {
        bootytrap::UniqueVkDeviceHandle<VkDeviceMemory> memory;
        bootytrap::UniqueVkDeviceHandle<VkBuffer> buffer;
    };
    {
        StagingOwners staging{
            {device, free_memory, fake<VkDeviceMemory>(5)},
            {device, destroy_buffer, fake<VkBuffer>(6)},
        };
    }
    if (destroy_order != 2) return 5;
}
