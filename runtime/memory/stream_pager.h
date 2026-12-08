#pragma once

#include <cstddef>
#include <cstdint>

namespace rt::memory::stream_pager {

// Install the experimental pager for the verified title build, before it starts running.
bool install(std::uint8_t* image, std::size_t image_bytes);

}  // namespace rt::memory::stream_pager
