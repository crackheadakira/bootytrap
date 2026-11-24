# Sparse GPU address space (replacing the GPU address arena)

Status: design, 2026-11-24. Nothing below is implemented yet except the two proofs of concept in "What is proven".

## Why the arena goes

The D3D12 layer gives the GPU the console's address space through the **GPU address arena**
(`DeviceState::Arena`, docs/d3d12_vulkan.md section 3.3): one host-visible, device-addressable `VkBuffer` of at most
4 GiB. A console VA is an offset in it, and `heap_base` (push-constant dwords 32–33) is its device address. Title
memory reaches the GPU by being **copied** into it: `sync_title_arena` copies the pages the write tracker saw written
before each submit, title textures are filled from title memory by `refresh_title_textures`, and descriptor tables
are copied out of the title-placed heaps (`sync_table_descriptors`).

That design has run out of road:

- **4 GiB.** The title reserves far more: two 24 GiB physical ranges (0x1800E0000 and 0x7800E0000), a 6.2 GiB page
  pool at 0xE09A00000 and a 3.4 GiB range above it, reaching about 0x1100000000 (68 GiB). Anything above 4 GiB has no
  GPU address at all.
- **GPU-only mappings.** The UI textures (the brightness screen's logo among them: 512×512 BC3, 960×128 BC3/BC7,
  256×256 BC7, …) live in the 24 GiB range at 0x7800E0000, which the title never maps on the CPU. DirectStorage fills
  physical pages (destination page arrays), and the title then maps those pages for the GPU only (most likely queue
  slot 31, which is stubbed to return S_OK). A copy-from-CPU design can never see them: 419 such textures wait
  forever for pages that never appear on the CPU side (run logo4).
- **Copies and their bugs.** Every byte the GPU reads from title memory is a second copy kept fresh by write tracking:
  regions widened to whole pages and shared between textures (a hang), render targets aliasing CPU-written pages (a
  1.4 GiB/2 s re-upload loop), and stale data where a write goes unseen (likely the checkbox that never redraws).

## What is proven

Throwaway programs in the job scratch folder (`tmp/sparse/poc.cpp` native, `tmp/sparse/poc_win.cpp` under Proton 11),
RX 6750 XT, Mesa 26.2.7 RADV:

| Fact | Value |
|---|---|
| `maxBufferSize` / `maxMemoryAllocationSize` | 0xFFFFFFFC (4 GiB): one buffer cannot span the console range |
| `sparseAddressSpaceSize` | 0x800000000000 (128 TiB) |
| sparse buffer block size | 64 KiB, the console's physical page size |
| buffers at chosen device addresses | `VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT` + `VkBufferOpaqueCaptureAddressCreateInfo`, honoured when the address is 4 MiB aligned and inside RADV's replay range (top-down from about 0xFFFFFFFEFFC00000) |
| contiguous window | 18 sparse buffers of 0xFFC00000 bytes placed back to back from 0xFFFFFFEE04000000: 71.9 GiB, under Proton |
| one pointer across buffers | a compute shader writing through one `buffer_reference` pointer across the boundary between two of them: 16 of 16 words land in the pages bound on either side |
| placed CPU mapping | `VK_EXT_map_memory_placed`: `memoryMapPlaced`, `memoryUnmapReserve`, 4 KiB alignment (whole allocations only: no `memoryMapRangePlaced`) |
| host memory import | `VK_EXT_external_memory_host`, 4 KiB alignment |
| placed mapping under Wine | hidden by stock Wine (`UNEXPOSED_EXTENSIONS`, `VK_ERROR_EXTENSION_NOT_PRESENT` when requested); with patches/wine/0001 Vulkan memory maps at a `VirtualAlloc(MEM_RESERVE)`d address, Wine keeps the range reserved, and GPU writes through the sparse window appear there |
| host import under Wine | `VirtualAlloc`'d memory imports and works in the window; a file-mapping view does not (`VK_ERROR_OUT_OF_HOST_MEMORY`) |

## Design

### 1. One window for the console's whole address space

At device creation the layer reserves a run of sparse buffers, each `kWindowBuffer = 0xFFC00000` bytes, at
consecutive device addresses chosen top-down in RADV's replay range, covering console VA 0 up to the highest range
the title can use (about 72 GiB: 18 buffers). Console VA `v` lives at `window_base + v` in buffer
`v / kWindowBuffer`, offset `v % kWindowBuffer`.

- Shaders keep their arithmetic: `heap_base` becomes `window_base`, and a console address is still added to it.
- The 32-bit descriptor-table pointers some shaders use keep working: the window starts at console VA 0, as the arena
  did, and the title's descriptor heaps sit below 4 GiB.
- Nothing is resident until bound. With `residencyNonResidentStrict`, a read of an unbound page returns zero and a
  write is dropped, as the arena's unused ranges behaved.

### 2. Title memory is shared, not copied

Every physical page the title allocates (`XMemAllocatePhysicalPages`) becomes Vulkan memory that both sides use:

- **GPU:** the page's memory is bound into the window at every console VA the title maps it to
  (`XMemMapPhysicalPages`, `...Scatter`, and the GPU-only mapping calls below), with `vkQueueBindSparse`.
- **CPU:** the same memory is mapped at the title's VA, so the title's own writes are the GPU's data.

Two ways were considered; placed mapping is the one (2026-11-24): host import refuses file-mapping views, which XMem
needs for aliasing and remaps, and placed mapping works with a one-line Wine patch (patches/wine).

1. **Allocate in Vulkan, map placed.** XMem allocates each physical page (or run of pages) as `VkDeviceMemory` from a
   host-visible type and maps it with `vkMapMemory2` + `VkMemoryMapPlacedInfoEXT` at the title VA. Whole-allocation
   mapping only, so one allocation per page or per run the title maps contiguously; remapping a page elsewhere means
   unmapping (`memoryUnmapReserve` keeps the range reserved) and mapping again.
2. **Import the existing sections.** XMem keeps its file-mapping sections; each page's CPU view is imported with
   `VkImportMemoryHostPointerInfoEXT` and the imported memory bound into the window. Fewer changes to xmem.cpp, but
   the import must point at a view that outlives every binding, and the GPU then reads system memory.

Either way, `sync_title_arena`, the write tracker's GPU role, `create_mirror_buffer` and the title-texture uploads go
away for memory that has physical pages behind it.

### 3. GPU-only mappings are binds

Queue slot 31 `(count, ?, base VA, pages)` and slot 74 (the page pool) are to be decoded in Ghidra. If slot 31 maps
pool pages at a VA for the GPU, it becomes a `vkQueueBindSparse` of those pages into the window, ordered on the queue
it was called on. The UI textures at 0x7800E0000 then read the pages DirectStorage filled, with no CPU mapping
involved.

### 4. Textures

Title textures today are separate `VkImage`s filled from title memory, detiled on the way
(`rt::xg::tiled_subresource`). With the window they can read their bytes straight from it:

- linear textures: views over buffer memory are not images; keep an image, but fill it by a GPU copy from the window
  (`vkCmdCopyBufferToImage` from the window range) instead of a CPU upload, issued when the backing pages change
  (binds, or the title's writes where it has CPU mappings);
- tiled textures: a compute detile from the window into the image, the same Gfx10 rules as `tiled_subresource`.

Sampling console-tiled memory directly is out of reach (Vulkan has no Gfx10-swizzled image over a buffer), so a copy
into an image stays, but on the GPU and only when the data changed.

### 5. The layer's own memory

The arena's runtime blocks (`reserve_runtime_blocks`) hold the layer's buffers, shader-visible descriptor heaps and
shader code (`arena_shader`). They move to a part of the window above anything the title reserves, backed by layer
allocations bound on creation. `arena_allocate`'s free list becomes the window's allocator for that part.

## Migration

Each step keeps the arena for whatever has not moved, so the game runs after every step.

1. Window creation next to the arena (behind `BOOTYTRAP_WINDOW=1`), `heap_base` still the arena's.
2. ~~Placed mapping or host import under Wine.~~ Done: placed mapping, with patches/wine/0001 (Proton copy built
   per patches/wine/README.md).
3. Decode queue slot 31 and slot 74 in Ghidra; log every slot 31 call with its range.
4. XMem physical pages backed by Vulkan memory and bound into the window; `heap_base` switches to the window when
   `BOOTYTRAP_WINDOW=1`; the arena keeps only the layer's own ranges.
5. Slot 31 as sparse binds; title textures filled by GPU copies from the window. The logo is the first check.
6. Descriptor heaps and the layer's buffers into the window; the arena removed.

## Arena uses to move

From a survey of the D3D12 layer (2026-11-24), by function:

| Area | Functions | Becomes |
|---|---|---|
| the arena itself | `create_arena`, `arena_allocate`, `arena_release`, `arena_reserve`, `reserve_runtime_blocks`, `report_arena` | window creation and the layer-range allocator |
| buffers | `create_buffer`, `create_placed_buffer`, `create_mirror_buffer` | placed buffers: a range of the window; mirrors: gone |
| heaps | `Heap`, `CreateHeap` | memory bound into the window at the heap's VA |
| shader-visible descriptor heaps | `DescriptorHeap`, `set_descriptor_heap_placement`, `GetGPUDescriptorHandleForHeapStart` | title-placed heaps are title pages (shared); the layer's own in its window part |
| title memory sync | `sync_title_arena`, `sync_table_descriptors`, `sync_table_buffers` | gone for title memory with physical pages |
| shader code | `create_compute` (`arena_shader`, the code base) | the layer's window part |
| replay | `vulkan_backend.h` `set_heap_base`, `heap_base`, `set_arena`; `vulkan_replay.h` | the window's base |
| diagnostics | `diag_read_arena`, `diag_describe_va`, `diag_tables` | reads through the window's CPU mappings |

## Open questions

- Fallback on an unpatched Wine: the window with copies for CPU-used memory, or refuse to run.
- What slot 31 and slot 74 do exactly, and whether other calls map pages for the GPU.
- Where the title's VA ranges can collide with RADV's replay range: the window's device addresses are RADV's, the
  console VAs are offsets in it, so they cannot, but the window's size must cover the highest console VA the title
  reserves (to be logged at `XMemVirtualAlloc`).
- Memory type: host-visible GTT for pages the CPU writes; whether GPU-only pages (the UI and streamed textures) should
  be device-local, which the shared-page design would have to allow per page.
