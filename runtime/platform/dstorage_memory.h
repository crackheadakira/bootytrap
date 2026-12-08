#pragma once

#include <cstddef>
#include <cstdint>

namespace rt::dstorage {

// The streaming pager owns this range for the process lifetime. Call before the title submits reads into it.
void track_memory_range(std::uint64_t va, std::size_t bytes);
// True until every enqueued request that overlaps this range has finished or been cancelled.
bool memory_in_use(std::uint64_t va, std::size_t bytes);

}  // namespace rt::dstorage
