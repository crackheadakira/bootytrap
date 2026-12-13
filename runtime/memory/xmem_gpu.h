#pragma once

#include <cstddef>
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
    // A written page's bytes written, [begin, end) in the page: the window copies only those, so what the GPU wrote
    // to the rest of the page in place stays (XboxBvhBuilder rehydrates BVHs inside streamed pool pages)
    std::uint32_t begin = 0;
    std::uint32_t end = 0x10000;
    // Queue slot 31 without D3D12XBOX_PAGE_MAPPING_FLAG_NO_HAZARD: the console idles the GPU before the mapping
    // changes, so the bind waits for all work submitted before it
    bool hazard = false;
};

// The title memory slabs (runtime/memory/title_memory.h) as XMem uses them, without Vulkan: `memory` is a VkDeviceMemory.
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
    // Slot 31 maps the pool page the title maps at `dir_va` (g_stream_pool_map + index * 64 KiB): its memory, and
    // `slab` when it is a pool page in a slab (BOOTYTRAP_POOL_SLABS), counted as mapped until pool_gpu_unmap
    bool (*pool_gpu_map)(std::uint64_t dir_va, std::uint64_t gpu_va, void*& section, std::uint64_t& offset, bool& slab);
    void (*pool_gpu_unmap)(std::uint64_t dir_va);
    // The VRAM slab run holding [va, va + size) moved to GTT: memory the CPU reads back (move_slab_run_to_gtt)
    bool (*move_to_gtt)(std::uint64_t va, std::uint64_t size);
};

void take_gpu_events(std::vector<GpuPageEvent>& out);
void* section_view(void* section, std::uint64_t& size);
bool backing(std::uint64_t va, void*& section, std::uint64_t& offset);
void take_gpu_written(std::vector<GpuPageEvent>& out);
// Records the section pages under [va, va + size) as written, as pages_io's writes are: a DirectStorage request with a
// memory destination writes title VAs directly, and the window's copies of those pages must follow (crash A, sp126:
// a BVH streamed into a pool page whose window copy still held an older, rehydrated structure)
void note_va_written(std::uint64_t va, std::size_t size);
// Writes title memory through XMem's own long-lived view of the pages behind `va` (a section's or slab's whole view)
// and announces the written pages as note_va_written does: no fault in the title's views, which XMem maps and unmaps
// as the title streams (each first touch of a fresh view faulted, ~200 us waiting on the kernel's mapping lock while
// aiming, test113). False, with nothing written, when a page has no such backing.
bool va_write(std::uint64_t va, const void* data, std::size_t size);
bool slab_backed(std::uint64_t va, std::uint64_t size);
// GPU-visible title memory was made outside the slabs (a slab was full: a section or a plain allocation instead), so the
// copy paths have work to do; d3d12::title_sync_now keeps them on from then on
bool slabs_active();  // title memory slabs registered and on
void note_unslabbed_gpu_memory(const char* why);
bool unslabbed_gpu_memory();
bool pool_gpu_map(std::uint64_t dir_va, std::uint64_t gpu_va, void*& section, std::uint64_t& offset, bool& slab);
void pool_gpu_unmap(std::uint64_t dir_va);
bool move_slab_run_to_gtt(std::uint64_t va, std::uint64_t size);
// Zeroed GPU-coherent memory in a GTT slab (null when slabs are off or full): the CPU writes it, the window binds it
void* gpu_coherent_alloc(std::size_t bytes);
// Reserve an arena inside the GPU window and give its 64 KiB-aligned subranges
// persistent CPU/GPU slab backing. Callers keep CPU and GPU allocation regions separate.
void* reserve_stream_arena(std::size_t bytes, std::uint64_t window_size);
bool back_stream_arena(std::uint64_t va, std::size_t bytes, SlabPlacement placement);
// Bytes back_stream_arena has backed so far, by placement (backing is kept for reuse, never given back)
void stream_arena_backed(std::uint64_t& vram, std::uint64_t& gtt);
// Gives back the backing of [va, va + bytes) (64 KiB aligned): the CPU alias ends, the slab pages are free for the next
// backing, the window unbinds them. `placement` is the one they were backed with (its counter goes down).
bool unback_stream_arena(std::uint64_t va, std::size_t bytes, SlabPlacement placement);
// The pager's arena: slab_backed counts all of it as slab memory, as its pages are bound only while the title maps them
void set_stream_arena(std::uint64_t va, std::uint64_t bytes);
// Pool pages with memory now (BOOTYTRAP_POOL_SLABS), in 64 KiB pages
void pool_backed_pages(std::uint64_t& vram, std::uint64_t& gtt);

}  // namespace rt::xmem
