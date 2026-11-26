# Sparse GPU address space (replacing the GPU address arena)

Status: 2026-11-24. Steps 1-3 done; step 4 (title pages imported and bound, the arena inside the window) implemented
behind `BOOTYTRAP_WINDOW=1`, first run pending.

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
| why file views fail | libdrm's `amdgpu_create_bo_from_user_mem` (called by RADV) passes `AMDGPU_GEM_USERPTR_ANONONLY`; the kernel accepts memfd and file-backed `MAP_SHARED` memory without that flag (`tmp/hostimp/u.cpp`) |
| file views with libdrm patched | the flag removed (libdrm 2.4.134): a 1 GiB section's whole view imports as one `VkDeviceMemory`, a page of it bound into the window, and GPU writes there are seen through a second 64 KiB view of the same section elsewhere (`tmp/sparse/poc7_win.cpp`) |
| aliasing by export + import | `VK_KHR_external_memory_win32`: one exportable page imported twice, each mapped placed at its own address: CPU writes cross both ways and GPU writes show (`tmp/sparse/poc6_win.cpp`) |
| cost of exportable memory | 20,000 exportable 64 KiB allocations: an empty submit + wait goes from 0.04 ms to 24 ms (RADV lists every shareable BO in every submit); 20,000 plain ones cost nothing |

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

Two ways were considered. Placed mapping was chosen first (2026-11-24), but it cannot alias a page at two addresses,
which the title does all the time (section 3a); importing the sections works once libdrm stops refusing file-backed
memory.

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

Decoded in Ghidra (2026-11-24) from the title's streaming page allocator, game+0xF2C470 (calls slot 31 at +0xF2CC86),
and its setup, game+0x1E6C110:

- **Setup.** The title allocates the whole pool in one `XMemAllocatePhysicalPages` call (0x185C0 pages, 6.1 GiB),
  maps it contiguously for the CPU at `pool_va` = 0xE09A00000 with `XMemMapPhysicalPages`, and registers it with
  **device slot 74** (vtable +0x250): `(pool_va, UINT pool_pages, UINT64* handle_out)`. Pool page *i* is the physical
  page the CPU sees at `pool_va + i * 64 KiB`. It also reserves two equal VA ranges: a CPU view (0x1800E0000,
  `PAGE_READWRITE`) and a GPU view (0x7800E0000).
- **Queue slot 31** (vtable +0xF8): `(UINT batch_count, const Batch* batches, UINT64 pool_va, UINT pool_pages, UINT
  flags = 0)`. `Batch` (24 bytes) = `{UINT64 va; UINT32 range_count; UINT32 pad; const Range* ranges}`; `Range`
  (12 bytes) = `{UINT32 kind; UINT32 pool_page; UINT32 count}`. The ranges cover consecutive 64 KiB pages from `va`:
  kind 1 maps `count` pool pages from `pool_page` (the title always passes 1), kind 2 unmaps `count` pages. The
  logged calls (`0x53, ptr, 0xE09A00000, 0x185C0`) match; the 4th argument's high 32 bits are stack garbage.
- **The allocator's ops** (`op >> 29`): 0 maps a run of virtual pages in both views, 1 in the CPU view only, 2 in the
  GPU view only, 3/4/5 unmap likewise; virtual page = `(op >> 8) & 0x1FFFFF`, count = `(op & 0xFF) + 1`, each page
  taking a pool page off a free list. The CPU view is mapped with `XMemMapPhysicalPagesScatter` (the pool's physical
  pages), the GPU view with slot 31 (pool page indices). A resource sits at the same offset in both views.

So slot 31 becomes a `vkQueueBindSparse` of window `[va, va + n * 64 KiB)` to the memory behind pool pages, ordered
on the queue it was called on, and the UI textures at 0x7800E0000 read the pages DirectStorage filled.

### 3a. Aliasing decides the memory design

The same physical page is mapped at several CPU addresses at once: every pool page at `pool_va`, and again in the
CPU view (ops 0 and 1). Placed mapping maps a whole `VkDeviceMemory` once, at one address, so it can only back a
page with one CPU address. Aliasing it needs one exportable allocation per page, imported once per extra address,
and RADV puts every shareable allocation in every submit: 20,000 of them made a submit cost 24 ms. Placed mapping
(section 2, option 1) is therefore out for title pages.

Import (section 2, option 2) keeps XMem's sections, which already alias, and gives the GPU each section through one
host-pointer import of a view the layer keeps: a page is `(section's import, offset)`, bound into the window at
every VA the title maps it to for the GPU. It needs libdrm without `AMDGPU_GEM_USERPTR_ANONONLY` (a one-line patch,
loaded for the game only with `LD_LIBRARY_PATH`); the Wine patch is then not needed. To keep the number of imports
small, the window imports a section a slice at a time,
when a page of the slice first gets a GPU mapping (an import faults in every page of the view).

Chosen 2026-11-24 (patches/libdrm). Risks: imported pages are system memory (GTT), so the GPU reads title memory over PCIe; and GPU writes to an
imported shmem page do not mark it dirty, so a page that was swapped out, read back, written by the GPU and then
reclaimed again could lose the GPU's write. The UI textures and streamed data are read-only for the GPU.

**Measured 2026-11-24 (runs prof2-prof4): imports do not scale.** amdgpu validates every page of every user-pointer
allocation at each command submission (`hmm_range_fault`; RADV lists them all in every submission), and that took 85%
of the game's CPU time in the kernel once the pool's slices were imported. So the window binds copies instead: plain
host-visible memory in 64 MiB slices (VRAM where it is host-visible), a page copied in when slot 31 binds it and again
when DirectStorage writes it. XMem's CPU mappings are not bound (the arena keeps copying them below 4 GiB), and slot 133
buffers on XMem pages are mirrored again unless `BOOTYTRAP_HOST_IMPORT=1`. Not covered: the title's CPU writes through
the pool's CPU view (allocator ops 0 and 1) to pages the GPU reads through slot 31's. The libdrm patch is no longer
needed by the default path.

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

### 6. Residency: one GPU copy per page, only where the GPU reads it

Measured 2026-11-25 (runs sp35-sp44, the memory report and the overlay's Memory section): once textures streamed, the
layer needed more than the RX 6750 XT's 12 GiB, and VRAM exhaustion stalled the whole desktop. At the spinner, with the
lazy arena (64 MiB chunks backed on use) and the texture lifetime fixes in place:

| What | VRAM | What it duplicates |
|---|---|---|
| GPU window slices | 2.1 GiB | the title's sections in system memory: every page slot 31 or XMem maps for the GPU is copied in, texture-only pages included |
| title mirrors | 0.86 GiB | title-placed buffers whose pages could not be imported, copied whole (one is 182 MiB) |
| arena | 1.5 GiB | the layer's own blocks, and copies of CPU-written title pages below 4 GiB |
| textures | 4.4-5.6 GiB | the title's render targets at 3840x2160 (its own working set), and the detiled copies of title textures (the one GPU copy those need) |

The Series S device type (`BOOTYTRAP_DEVICE_TYPE=6`) does not change the title's render size: no shortcut there. The
target is the Series X settings in 12 GiB of VRAM and 16 GiB of system memory.

The rule: a title page has at most one GPU-resident copy, and only when the GPU reads it as memory. Texture pages reach
the GPU only as the detiled images (they are detiled on the CPU from the section views).

- **Bind on reference.** A map event (slot 31, XMem) only records where a page lives. A window page gets memory (and
  its copy) when a submission reads it as memory: a buffer descriptor in a bound table (`sync_table_buffers`), a root
  CBV/SRV, a vertex, index or indirect buffer. Pages that only back textures are never bound.
- **Mirrors go.** Title-placed buffers are window ranges, backed where they are referenced.
- **The arena keeps the layer's own blocks only**; its copies of CPU-written title pages move to the window too (step
  6 below).
- **Release.** Pages the title unmaps give their memory back; slice memory gets a page allocator instead of 64 MiB per
  section slice.
- **A check mode** binds every mapped page as now, so a missed reference (an unbound page reads zeros) shows as a
  difference between the two.

First a measurement: how much of the window's bound memory is texture-only, and how much of the mirrors is ever
referenced (the `residency:` log line, every 10 s).

Measured (sp45, sp46): of 802 MiB bound in the window, 472 MiB lay only under textures, 0 MiB was read as buffers, 329
MiB neither; the slices held 2.1 GiB for them. Of 1,036 MiB of mirrors, 33 MiB was referenced. GPU-written textures at
console addresses: 4,161 MiB allocated for a 3,963 MiB footprint, so aliasing would save about 5% (not pursued).

Done: the window binds on reference (`flush_window`: map events fill `mapped`; referenced mapped pages get a 64 KiB slot
in 64 MiB blocks, one per title page whatever VAs map it, copied from the section view; slots freed on unmap after 256
flushes). Mirrors above the arena are window ranges too (`create_mirror_buffer`): no memory of their own, their
referenced pages copied from the title's memory at each reference, as `sync_title_mirror` did, and unbound when the
buffer goes. Next: the arena's copies of CPU-written title pages.

Title textures are the rest (sp52: streamed textures 4,181 MiB allocated, 647 MiB of their pages mapped; view
textures 1,139 MiB, 350 MiB of mips viewed). RADV's sparse 2D images use the standard block shapes, the console's
64 KiB tiles (64x64 blocks for BC7, 128x64 for BC1, 128x128 for RGBA8), and its mip tail is one 64 KiB tile from the
same mip as the console's packed tail (AMD's rule on both), so a console page of a 64 KiB-swizzled texture is exactly
one sparse tile or the tail. Built (`create_sparse_title_texture`, `sync_sparse_texture`):

- Reserved 2D textures are sparse images in any tileable format, with mips and the packed tail (`create_sparse_image`
  checks the driver's tiling against the D3D12 one; `bind_tiles` binds standard tiles by mip and the tail opaquely).
- A slot 133 or slot 70 texture in a 64 KiB layout whose pages are not CPU-mapped is made such a reserved resource
  (`BOOTYTRAP_SPARSE_TEXTURES=0`: as before).
- Page by page as slot 31 maps, moves or DirectStorage writes it: the page is detiled on its own
  (`rt::xg::detile_page`; tiles are independent, checked against whole-mip detiling), its tile bound to a device-local
  tile pool (`title_tiles`, on the staging queue so the following WriteToSubresource is ordered after the bind) and
  filled; an unmapped page's tile is unbound and returns to the pool after a quarantine.
- Not sparse: 4 KiB-swizzled textures (path B: a page holds pieces of several mips), arrays, volumes, CPU-mapped ones.

## Title memory slabs (2026-11-26)

The copies are what keep breaking: crash B was a sync cap of 16 descriptors a table, crash C (fspx/dfc40c19) a 174 MiB
title buffer reached through the heap pointer, synced at most 4 MiB and not at all on that path. Title memory the GPU
reads becomes **shared memory** instead: exportable `VkDeviceMemory` slabs, bound into the window at every GPU VA and
mapped at every CPU VA the title maps a page to.

### Phase 0 results

**Alias maps (patches/wine/0002).** win32u's `vkMapMemory2KHR`/`vkUnmapMemory2KHR` take a private struct
(`VK_STRUCTURE_TYPE_BOOTYTRAP_MEMORY_ALIAS_INFO` = 0x42545401: address, offset, size) and map that range of exportable
memory there through its dma-buf, any number of times. Checked with the job scratch `poc8_win.cpp` under
`~/Games/leonida-work/proton-11-alias`, RX 6750 XT:

| Check | GTT slab (cached) | VRAM slab (host-visible) |
|---|---|---|
| CPU write at one alias, read at the other (both ways) | pass | pass |
| GPU writes through the window seen at both aliases | 16/16 | 16/16 |
| `VirtualQuery` on an alias | MEM_COMMIT, PAGE_READWRITE, MEM_PRIVATE | same |
| `VirtualProtect` on an alias | succeeds | succeeds |
| unmap one alias: the other unchanged, the range reserved again; remap shows the data | pass | pass |

Submit + wait: 0.046 ms with 2 exportable slabs, 0.069 ms with 52 (exportable memory costs by count).

**What the title maps (Ghidra).** Physical pages are mapped at several CPU addresses: the pool (attributes 0x380) at
`pool_va` and in the CPU view, the transient resources' 0x280 pages at each resource that shares them
(`FUN_142473e20` / `FUN_142474660`). The CPU never reads through `pool_va` (`DAT_1471bfaa8`: tested for null, passed to
slot 31). The callers of `XMemMapPhysicalPages` are 0x141e6c110, 0x142474660, 0x142216940, 0x141e86440, 0x142473090;
of `XMemMapPhysicalPagesScatter` 0x140f2c470 and 0x140b18dc0.

**Budget (run h24, `BOOTYTRAP_XMEM_BUDGET=1`).** GPU-visible title memory, unique bytes:

| What | MiB | Placement |
|---|---|---|
| physical 0x380 (the streaming pool) | 6,236 | stays on sections: its pages reach the GPU as detiled textures (sp45: 0 MiB of window pages read as buffers); a GPU memory read of one is logged |
| physical 0x280 (transient, aliased 2.4x: 2,162 MiB of mappings) | 895 | VRAM slab |
| private 0x2404 (GPU read-write, write-combined) | 2,199 | VRAM slab |
| private 0x22004 (GPU read-write, coherent) | 2,331 | GTT slab |
| private 0x2004 | 42 | VRAM slab |

VRAM: about 3.1 GiB of slabs against about 5.9 GiB free after textures (5 GiB) and the desktop; the window and arena
copies (1.9 + 2.2 GiB in h23) go. GTT: 2.3 of 7.9 GiB.

**Order.** The title commits 3.5 GB of GPU-visible memory and allocates 710 MB of physical pages before
`D3D12XboxCreateDevice`, so the runtime creates its Vulkan device at startup and the D3D12 device adopts it
(`create_vulkan_device_standalone` splits into a cached core and the device object).

## Migration

Each step keeps the arena for whatever has not moved, so the game runs after every step.

1. ~~Window creation next to the arena (behind `BOOTYTRAP_WINDOW=1`).~~ Done.
2. ~~Placed mapping or host import under Wine.~~ Host import of XMem's sections, with patches/libdrm (section 3a).
3. ~~Decode queue slot 31 and slot 74 in Ghidra.~~ Done: section 3.
4. With `BOOTYTRAP_WINDOW=1` (implemented, first run pending):
   - the arena is capped at one window buffer, its memory bound at `[0, arena size)` and its buffer replaced by the
     window's first, so every `arena.buffer + offset` use and every `heap_base + VA` reach the same pages;
     `heap_base` is the window's base;
   - XMem reports every mapping change (`rt::xmem::take_gpu_events`), queue slot 31 its GPU-only ones; before each
     submit, under the submit lock, the layer binds them (`DeviceState::flush_window`), importing each section in
     64 MiB slices on first use (an import commits every page of its slice); slot 74's pool range itself is not
     bound, its pages reach the GPU through slot 31's view, and the submit waits for the binds' timeline value;
   - title textures in slot 31's view read their bytes through the section views and are filled again when
     DirectStorage writes one of their pages (`pages_io`) or slot 31 remaps one. The logo is the first check.
5. Title textures filled by GPU copies from the window; `sync_title_arena` and the write tracker's GPU role dropped
   for pages the window binds.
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

- Fallback without the libdrm patch: the window with copies for CPU-used memory, or refuse to run.
- Ordering: binds are made before the next submit on whichever queue submits, and unbinds do not wait for earlier GPU
  work that may still read the page; the console's slot 31 is ordered on its queue.
- Whether calls other than slot 31 map pages for the GPU only.
- Where the title's VA ranges can collide with RADV's replay range: the window's device addresses are RADV's, the
  console VAs are offsets in it, so they cannot, but the window's size must cover the highest console VA the title
  reserves (to be logged at `XMemVirtualAlloc`).
- Memory type: host-visible GTT for pages the CPU writes; whether GPU-only pages (the UI and streamed textures) should
  be device-local, which the shared-page design would have to allow per page.
