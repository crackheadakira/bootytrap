#pragma once
// The CPU clock calibrated timestamps are paired with: the one the title's QueryPerformanceCounter counts on.
// Under Wine that is the QUERY_PERFORMANCE_COUNTER domain; natively larp-win32-linux and os::qpc() count
// CLOCK_MONOTONIC in 100 ns ticks, so the domain is CLOCK_MONOTONIC (ns) divided by 100.
#include <cstdint>

#include "vulkan/vulkan_device_functions.h"

namespace rt::vulkan {

#if defined(_WIN32)
inline constexpr VkTimeDomainKHR kHostTimeDomain = VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR;
inline std::uint64_t qpc_from_host_domain(std::uint64_t stamp) { return stamp; }
#else
inline constexpr VkTimeDomainKHR kHostTimeDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
inline std::uint64_t qpc_from_host_domain(std::uint64_t stamp) { return stamp / 100; }
#endif

}  // namespace rt::vulkan
