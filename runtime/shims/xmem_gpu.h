#pragma once

#include <cstdint>
#include <vector>

namespace rt::xmem {

// A change to the title's physical-page mappings, for the D3D12 layer's sparse GPU window (docs/sparse_gpu_va.md):
// the 64 KiB page at `va` now shows the page `offset` bytes into `section` (a section handle), or nothing when
// `section` is null. `slab`: title memory in a GPU memory slab (title_memory.h), `section` being its VkDeviceMemory,
// which the window binds at `va` itself; a null `section` ends the slab page there.
struct GpuPageEvent {
    std::uint64_t va;
    void* section;
    std::uint64_t offset;
    bool slab = false;
};

// The title memory slabs (runtime/src/title_memory.h) as XMem uses them, without Vulkan: `memory` is a VkDeviceMemory.
// main registers them once the startup device has them (set_title_slabs).
struct SlabRun {
    std::uint64_t memory = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};
enum class SlabPlacement { vram, gtt };
struct TitleSlabs {
    bool (*allocate)(SlabPlacement placement, std::uint64_t bytes, SlabRun& out);
    void (*free)(const SlabRun& run);
    // A CPU alias of all of `run` at `address`, a reserved or committed 64 KiB-aligned range
    bool (*map)(const SlabRun& run, void* address);
    // Ends the alias at [address, address + bytes); the range stays reserved
    bool (*unmap)(std::uint64_t memory, void* address, std::uint64_t bytes);
    // All of the slab `memory`'s bytes
    std::uint64_t (*size)(std::uint64_t memory);
};
void set_title_slabs(const TitleSlabs& slabs);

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
    // Whether every page of [va, va + size) is title memory in a slab: what the GPU reads there is the title's bytes
    bool (*slab_backed)(std::uint64_t va, std::uint64_t size);
};

void take_gpu_events(std::vector<GpuPageEvent>& out);
void* section_view(void* section, std::uint64_t& size);
bool backing(std::uint64_t va, void*& section, std::uint64_t& offset);
void take_gpu_written(std::vector<GpuPageEvent>& out);
bool slab_backed(std::uint64_t va, std::uint64_t size);

}  // namespace rt::xmem
