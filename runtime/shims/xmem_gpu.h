#pragma once

#include <cstdint>
#include <vector>

namespace rt::xmem {

// A change to the title's physical-page mappings, for the D3D12 layer's sparse GPU window (docs/sparse_gpu_va.md):
// the 64 KiB page at `va` now shows the page `offset` bytes into `section` (a section handle), or nothing when
// `section` is null.
struct GpuPageEvent {
    std::uint64_t va;
    void* section;
    std::uint64_t offset;
};

// What XMem gives the window; main registers it with the D3D12 layer (rt::d3d12_xs::set_gpu_pages).
struct GpuPages {
    // Appends the changes since the last call to `out`, in order; the first call gives every current mapping.
    void (*take)(std::vector<GpuPageEvent>& out);
    // A view of all of `section`, mapped on first use and kept, and the section's size: what the window imports.
    void* (*section_view)(void* section, std::uint64_t& size);
    // The page mapped at `va` (64 KiB aligned): false when none is.
    bool (*backing)(std::uint64_t va, void*& section, std::uint64_t& offset);
    // Appends the pages DirectStorage wrote (pages_io) since the last call, as (section, offset) with va 0.
    void (*take_written)(std::vector<GpuPageEvent>& out);
};

void take_gpu_events(std::vector<GpuPageEvent>& out);
void* section_view(void* section, std::uint64_t& size);
bool backing(std::uint64_t va, void*& section, std::uint64_t& offset);
void take_gpu_written(std::vector<GpuPageEvent>& out);

}  // namespace rt::xmem
