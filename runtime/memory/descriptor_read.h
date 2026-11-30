#pragma once

// A descriptor table's bytes, from the side the caller names (va_view.h): the title's (truth), what the GPU reads
// from the arena now (gpu_now), or the submit path's cheap copy (fast).

#include "memory/va_view.h"

namespace rt::memory {

enum class TableSide : std::uint8_t {
    // A placed heap's title bytes; any other table the title's memory at its VA, a descriptor at a time up to the
    // first one that cannot be read
    truth,
    // truth for a table in a placed heap only; nothing for any other
    placed_title,
    // The arena at the table's VA
    gpu_now,
    // A placed heap's shadow where the GPU reads its title memory directly, else its title bytes; any other table
    // the readable parts of the title's memory
    fast,
};

// The placed heap a table read found: its arena range and title memory
struct PlacedHeapRange {
    std::uint64_t va = 0, bytes = 0;
    const void* title = nullptr;
};

inline ReadResult read_table(std::uint64_t table_va, void* out, std::size_t n, TableSide side,
                             PlacedHeapRange* heap = nullptr) {
    const VaResolver* r = va_resolver();
    return r ? r->read_table(table_va, out, n, side, heap) : ReadResult{};
}

}  // namespace rt::memory
