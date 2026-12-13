# larp's memory management: what it does and what Bootytrap could take

Notes from reading larp (`AINB/larp-hdr`, a VIctory fork that runs the same title on Windows D3D12), 2026-12-06.
Facts from its code and module docs; Bootytrap does not build on it (own approach), it is a reference.

## Summary

larp keeps **host copies** of title memory (per buffer, plus 4 MiB windows elsewhere) and syncs them on the CPU.
Bootytrap's base model is stronger: the GPU window maps title VAs straight onto the same physical memory as the
title's CPU views (title memory slabs), so the GPU reads the title's bytes in place. Not worth copying: larp's RT
shaders need a per-page directory and lose accesses to pages not copied yet (`larp-gpu/src/memory.rs`).

Worth taking, in order of value:

1. **Replace the title's streaming pager** (`larp-gpu/src/pager.rs`): no page mapping at all for streamed memory.
2. **A card memory budget** with an order of what to give up (`cardmem.rs`, `hostmem.rs`).
3. **Persistent heaps** for buffers made and freed every frame (`heaps.rs`).
4. **Alias pool packing** (`poolheap.rs`): probably already covered by our slabs, to check.

## 1. The streaming pager (the big one)

### What the title does

The title's pager hands streamed resources address ranges in two windows, A for the CPU and B for the GPU, and maps
pool pages under them. On our side (Ghidra, `bootytrap-texture-zero-copy` notes): `StreamPages_Flush`
(0x140f2c470, only entry `StreamPages_FlushIfQueued`) runs 64 KiB page commands into `g_stream_gpu_view`
(0x149e1dad0): pages from a free list, mapped on the CPU at `g_stream_cpu_view` (0x149e1dac0) + page * 64 KiB with
`XMemMapPhysicalPagesScatter`, and on the GPU through queue slot 31's page mapping. Command kinds: 0 maps a view page
for both, 1 for the CPU only, 2 for the GPU only (`runtime/memory/pool_roles.h`). `StreamHeap_Alloc` (0x14034bc70)
sub-allocates small blocks in the CPU view.

### What larp does

larp replaces the pager's entry points whole (`apps/larp` `hooks::stream_pager` -> `pager.rs`):

- **One arena** of ordinary title memory, reserved like the title's plain reservations, published as both windows
  (`xmem_pager_init`), so every address the title derives (B to A and back) is the arena address itself. The title's
  own windows stay reserved and idle. **Nothing is mapped or unmapped**: pages are committed where the title's pager
  would have mapped pool pages and decommitted where it would have unmapped them, so a use after release still
  faults, as on the console after its unmap.
- **Shapes as the title's pager hands them out**: a chunk over 61441 bytes gets its own block (64 KiB pages, a power
  of two of them, aligned to the block size) from a buddy allocator, lowest free address first; a smaller chunk gets
  4 KiB slots in a 64 KiB small page; CPU (virtual) and GPU (physical) chunks never share a small page; a map with a
  page count (`small_pages`) keeps only its first slots.
- **The title's budget kept exactly**: `g_mem_stream_pool_used` under the title's own lock (`g_xmem_pager_lock`),
  `g_mem_stream_pool_budget` refusals setting `g_mem_stream_starved`, the peak kept, so the title's streaming logic
  sees the same numbers it would see from its own pager.
- **Reads in flight**: a block that a storage read still writes rests until the read is done before it is handed out
  again (the title's pager counts a block's users the same way).
- **Checks**: hand-outs only from free space (no overlap), every release checked against what is live there, and a
  mismatch refused loudly (`breach`).
- **GPU side** (larp-specific): the arena is not on the card; buffers in it get host copies (`pieces.rs`), textures
  go to the card under handles at the place (`streamed.rs`, `mips.rs`), RT structures named in it end with it
  (`rt::released`).

### What we do now

- Pool pages get memory when the title takes them (`BOOTYTRAP_POOL_SLABS`, default `roles`: GPU-only pages in VRAM,
  CPU-mapped ones in GTT), bound into the GPU window directly (`runtime/memory/pool_roles.h`, `memory/xmem.cpp`).
- Slot 31's page mapping is emulated: every map and unmap is a window remap (census `window.events_remap`, hundreds per
  frame in-world), plus Wine section-view remaps on the CPU side (`bootytrap-remap-zero-window`: remaps once exposed
  zero pages to live readers, fixed with patches/wine/0003).
- Pages the GPU writes in place get special handling (`runtime/d3d12/xs/gpu_pages.cpp`): XboxBvhBuilder rehydrates and
  copies BVHs **in place in slot 31's pages** and the title reads their headers on the CPU, so those pages are bound
  to the title's own memory (`bvh_coherent_bind`, imports), and DirectStorage writes into such pages re-copy the
  window copies over what the GPU wrote.
- Costs seen before: per-submit import validation (`bootytrap-gpu-detile-imports-slow`, loading 50 s -> 100 s),
  remap stalls, and the DirectStorage batch latency that gates all streaming (`bootytrap-dstorage-game-side`).

### How larp's design would map onto Bootytrap

The goal: the title's streamed memory becomes a fixed arena of title memory **backed by slabs and bound into the GPU
window once**. Hand-outs and releases become bookkeeping only.

1. Hook the pager's entry points (the functions `StreamPages_Flush` and the hand-out/release paths sit under; find
   them in Ghidra as larp's `hooks::stream_pager` names them) and serve them from an arena allocator with the title's
   shapes (buddy blocks for large chunks, 4 KiB slots in small pages, CPU and GPU chunks apart).
2. Publish the arena as both `g_stream_cpu_view` and `g_stream_gpu_view`, so CPU and GPU addresses are the same VA:
   no view translation, no slot 31 page commands.
3. Back the arena with slabs at start (or in large chunks as it fills) and bind them into the GPU window once. The
   pool is 6.2 GB (pool 0x380) and its pages are cached, so it stays backed (`bootytrap-texture-zero-copy` budget
   note); placement by role still matters (GPU-only data in VRAM, CPU-read data in GTT), so the arena may be two
   regions by kind, as the title's kinds 1 and 2 already tell us.
4. Keep the title's counters (`g_mem_stream_pool_used`, budget, starved) exactly as larp does.
5. Keep releases honest: decommit CPU pages on release (use after release faults), and hold a block that a
   DirectStorage read still writes until the read lands.

What it should remove: the window remaps and their stalls, the slot 31 emulation, imports for in-place GPU writes
(BVH rehydration and copies would write the same memory the CPU reads, no window copy to keep coherent), and the
DirectStorage re-copies over GPU writes.

**RT relevance (2026-12-06).** larp: "Prebuilt structures (a rehydrate's: the console builder's output inside a
drawable's streamed resource) are ... named by a title address, an address of streamed memory", ending when that
streamed memory is taken back. Our per-object BVHs that live in slot 31's pages go through the window copies and
re-copies above; a stale or overwritten copy there is a candidate cause for the native RT faults (scattered addresses
on the first traversals). One arena with no copies would make the BVH bytes the GPU reads the same bytes the title
wrote.

Open questions before building it:

- Textures in place: our `TEXTURES_IN_PLACE` samples console tiling where the title put it; with one arena the
  textures still sit at their pages, so this should carry over, but the GPU-only (kind 2) placement in VRAM must be
  kept.
- The title's own windows: larp keeps them reserved and idle; check nothing else of the title maps there.
- The pool size versus VRAM: the whole pool backed at once costs 6.2 GB; GTT cannot take it (7.9 GB, 2.3 GB already
  coherent heaps), so VRAM placement by kind is needed, as now.

## 2. Card memory budget (`cardmem.rs`, `hostmem.rs`)

- Account what each pool of the layer holds, by place (card or system memory).
- Ask the system's video memory budget and use once a frame and hold the figures; aim at budget minus a margin (the
  budget moves by hundreds of MB while the title runs).
- When use nears the target: drop caches first, then place what can live in system memory there, leave the title's
  own demand to its stream budget (lowering that budget at runtime made the title retry refused loads tens of
  thousands of times a frame), never refuse what is required.
- larp's reason: past the budget, the system moves memory to the PC, the card reads it from there, frames take
  seconds, then device removal (two runs on a 7.1 GB budget card died at 11.8 and 13.6 GB).
- For Bootytrap on a 12 GB card: insurance, cheap to add (VK_EXT_memory_budget gives the figures).

## 3. Persistent heaps for per-frame buffers (`heaps.rs`)

Buffers a frame makes and lets go are cut from heaps that stay (64 KiB pieces, fullest heap first so others empty,
one spare heap per kind kept), instead of committed allocations made and freed by the hundred, which "keep the card
at paging work". Only for buffers whose user writes every byte before reading (upload, read-back, scratch, RT build
inputs, indirect arguments); host copies of title memory stay committed (zeroed). A piece is reused only after the
submissions naming it finished. Check our runtime's own per-frame buffers (staging, detile, RT scratch) for this.

## 4. Alias pool packing (`poolheap.rs`)

The title's render targets and pass-lifetime buffers share physical pages in one reservation (a run had 1,739 MiB of
addresses over 360 MiB of pages). larp packs host copies into one heap, overlapping only where the title shares a
page, relying on the title's own discard barriers as D3D12's aliasing rules: 1,072 MiB -> 387 MiB. With our slabs the
GPU window already maps the title's pages as they are, so we should get this for free; to check how the alias pool's
images are backed (one memory per image would lose it).

## Bootytrap prototype

`BOOTYTRAP_STREAM_PAGER=1` (off by default) replaces the title's streaming pager for the verified 1.0.2.1 build. Its
point is frame time: the stock path's slot-31 page maps are window remaps (`idle remap` in the perf line, ~16% of the
GPU's time in the city on 12-12). Both title windows publish one arena (24 GiB, the title's prereserved window);
the CPU half holds resource maps' virtual segments, the GPU half their physical segments and the block allocator's
ranges. 64 KiB buddy blocks, 4 KiB slots, retired ranges held until their GPU ticket and DirectStorage are done.

Hooks (`memory/stream_pager.cpp`): init, alloc/free resource map, span encode (0: no page lists), the block
allocator and block free, range alloc (0x43c4830), the page command (`TexStream_QueuePages`, 0x28cb9b0) and range
busy (0x4fd2870, false). A static audit against PengVIn's set (12-13) found every reader of the stock pager's state
hooked, reached only from hooked code, or behind the page-list probe and span encode both answering 0. The tiny
slab needs no hooks here: it takes its 4 KiB pages through alloc map and gives them back through free map
(PengVIn hooks it only because it replaces the slab's own allocation call).

What it has to match:

- **Memory.** The stock block allocator hands out address space; pages come only with kind-2 page commands (the
  mip streamer maps exactly the levels it loads) and go with kind 5. So block ranges are not backed at allocation:
  kind 2 backs them (VRAM up to `STREAM_PAGER_VRAM_MB`, default 2048, then GTT), kind 5 makes them cache, and the
  oldest cache goes back to the slabs past `STREAM_PAGER_CACHE_MB` (default 512). Resource maps get no page
  commands and are backed (and zeroed) at allocation. A freed map's pages are never trimmed: the title still reads
  objects in freed CPU segments (a trimmed one faulted at 0x144ec90ea).
- **Placement.** Both groups of a resource map are CPU-mapped (kind 1, kind 0), so GTT as with `POOL_SLABS=roles`:
  Bink reads its reference frames back from its physical segments (1-2 fps from VRAM).
- **Accounting.** Pool use counts resource maps only (the stock `Stream_AllocResourcePages` adds, free subtracts);
  the block allocator neither counts nor refuses, its callers count themselves (`FUN_14221c130`). Refusing a mip page
  made `residency_update` map address 0 (a trap in `record_mapping`).
- **The window.** Arena pages are bound while mapped and unbound otherwise, so `xmem::slab_backed` counts the whole
  arena as slab memory: a partly backed texture range otherwise switched every submit to title-memory syncs.

Same spot, 60 s holding still (12-14): 52-53 ms against 54 ms without it, `idle remap` 0, GPU 96-97% busy; stream
memory 1.8 GiB VRAM + 2.9 GiB GTT against 1.2 + 2.5 GiB. A city A/B (where remaps cost most) is next.

## Next steps

1. RT first (current work). If the native faults trace back to streamed BVH pages, the pager replacement moves up.
2. Ghidra: find the pager's entry points larp hooks (`hooks::stream_pager` in `apps/larp`), and map them to our
   `StreamPages_Flush` / `StreamHeap_Alloc` names.
3. Measure the prototype’s loading time, in-world frame time and census remap counts against `POOL_SLABS=roles`.
