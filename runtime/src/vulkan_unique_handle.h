#pragma once

#include <utility>
#include <vulkan/vulkan.h>

namespace bootytrap {

// Owns a device object that can be destroyed immediately. Once published to GPU
// work, transfer it to the owner's GPU retirement path with release().
template <class Handle>
class UniqueVkDeviceHandle {
public:
    using Destroy = void(VKAPI_PTR *)(VkDevice, Handle, const VkAllocationCallbacks*);

    UniqueVkDeviceHandle() = default;
    UniqueVkDeviceHandle(VkDevice device, Destroy destroy, Handle handle) noexcept
        : device_(device), destroy_(destroy), handle_(handle) {}

    UniqueVkDeviceHandle(const UniqueVkDeviceHandle&) = delete;
    UniqueVkDeviceHandle& operator=(const UniqueVkDeviceHandle&) = delete;

    UniqueVkDeviceHandle(UniqueVkDeviceHandle&& other) noexcept
        : device_(other.device_), destroy_(other.destroy_), handle_(other.release()) {}

    UniqueVkDeviceHandle& operator=(UniqueVkDeviceHandle&& other) noexcept {
        if (this != &other) {
            reset();
            device_ = other.device_;
            destroy_ = other.destroy_;
            handle_ = other.release();
        }
        return *this;
    }

    ~UniqueVkDeviceHandle() { reset(); }

    Handle get() const noexcept { return handle_; }
    explicit operator bool() const noexcept { return handle_ != VK_NULL_HANDLE; }
    [[nodiscard]] Handle release() noexcept { return std::exchange(handle_, VK_NULL_HANDLE); }

    void reset() noexcept {
        if (const Handle handle = release()) destroy_(device_, handle, nullptr);
    }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    Destroy destroy_ = nullptr;
    Handle handle_ = VK_NULL_HANDLE;
};

}  // namespace bootytrap
