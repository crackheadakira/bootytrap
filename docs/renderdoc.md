# RenderDoc with Bootytrap

Use RenderDoc to capture a frame of the game as our runtime records it in Vulkan, and to look at it afterwards. You
can open the capture in the RenderDoc viewer, or read it offline with `rdc_frame`, which needs no GPU replay.

Stock RenderDoc 1.46 cannot capture the game. This repository carries a patch for it (`patches/renderdoc/`). This page
covers building it, capturing, opening and exporting a capture, and the problems we have hit.

## Why a patched RenderDoc

The runtime depends on two Vulkan extensions and two private structures that stock RenderDoc 1.46 hides from the
application:

- **`VK_EXT_map_memory_placed`.** The title memory slabs map GPU memory at the title's own CPU addresses
  (`docs/sparse_gpu_va.md`, "Title memory slabs").
  - Without it, the runtime runs without slabs and backs the whole 4 GiB arena instead.
  - Capturing then copied the arena (+4.1 GB GTT) and lost the device (sp424).
- **`VK_EXT_external_memory_host`.** Title pages the GPU writes are host-pointer imports.
  - Without it, the BVH builder read garbage and the GPU reset (sp426).
- **The patched RADV's console-layout image structures** (`patches/mesa/0001`): `sType` 0x42545402 on
  `VkImageCreateInfo` (the swizzle mode) and 0x42545403 on `VkBindImageMemoryInfo` (the image bound at a buffer's
  address). These are how title textures are sampled in place.
  - Without them, the layer dropped the structures and the driver refused every in-place texture.
  - Every streamed texture then became a CPU-filled copy, and loading crawled: 0 frames in 10 s at 153 s (sp582).

`patches/renderdoc/bootytrap-renderdoc.patch` (against RenderDoc tag `v1.46`) changes this:

| change | why |
|---|---|
| exposes `VK_EXT_map_memory_placed`: features and properties copied and serialised, a replay feature check, `UnmapMemory2` flags cleared on replay | the slabs work under capture |
| exposes `VK_EXT_external_memory_host`: hooks `GetMemoryHostPointerPropertiesEXT`, tracks host imports as persistent coherent maps; the import struct is capture-only | GPU writes into imported title pages reach the capture |
| diffs persistent coherent maps by a hash per 4 KiB page instead of keeping a full reference copy | the runtime flushes buffer-device-address memory at every submit, and a reference copy doubled RAM use |
| sends a coherent map's changed pages as runs (gaps up to 16 pages merged), one flush each, instead of one range from the first changed page to the last; seeds the page hashes from the initial contents copied on the CPU, so the first flush of the frame sends only what changed since (that memory is then always marked read, keeping its initial contents) | the title's multi-GB slabs change in scattered pages: the single range sent most of each slab at every submit, held uncompressed in RAM until the capture was written (test128: OOM while writing) |
| on capture, copies the initial contents of a memory of 16 MiB or more that the application keeps mapped whole and coherent on the CPU into system memory, instead of a readback buffer as big as itself (counted against the soft memory limit) | readback blocks are reused, never freed, until the capture ends: the 1.2 GB GTT slab sat in GTT twice and the next submission failed for memory (`VK_ERROR_DEVICE_LOST` after the capture, run rt 12-05) |
| on replay, packs large initial contents LZ4-compressed in system memory instead of upload buffers (`RDOC_INIT_CACHE`, `RDOC_INIT_REPORT`) | a game-sized capture replays within RAM and VRAM |
| replays imported memory as ordinary memory, and opaque (binding-only) images the same way they were captured | imports cannot be repeated on replay |
| copies, unwraps (the buffer handle) and serialises the two console-layout image structures; on replay, an image bound at a buffer's address skips the size check against its placeholder memory | in-place title textures are created, captured and replayed as in a normal run; replay needs the patched RADV |
| on replay, an image whose captured descriptor address is taken is created at another address, and a descriptor whose bit pattern changed is a warning (both patterns name the image) | the capture opens; raw descriptors the title wrote for a moved image do not follow it |
| names the image, its size, flags and capture address when creating it fails | replay failures say which resource |
| when converting to XML, drops large buffers from the structured export (`RDOC_SD_BUFFER_MAX`, `RDOC_SD_BUFFER_KEEP`) | `rdc_frame` reads small buffers from the XML+ZIP export without a multi-gigabyte file |

## Building

This needs a Linux toolchain, CMake, Ninja and the Vulkan headers. The viewer (`qrenderdoc`) is not built: the
system's 1.46 viewer runs on the patched library (see Opening a capture).

```sh
git clone https://github.com/baldurk/renderdoc.git && cd renderdoc
git checkout v1.46
git apply <repo>/patches/renderdoc/bootytrap-renderdoc.patch
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_QRENDERDOC=OFF -DENABLE_PYRENDERDOC=OFF
ninja -C build
mkdir -p layer && cp <repo>/patches/renderdoc/renderdoc_capture.json layer/
```

This produces:
- `build/lib/librenderdoc.so` (the capture layer and the replay library);
- `build/bin/renderdoccmd`.

The layer manifest names the library as `../build/lib/librenderdoc.so`, relative to the manifest. Keep it in
`<tree>/layer/` or adjust the path.

The local copy used so far is `~/Games/leonida-work/renderdoc`: the patch applied to `v1.46`, built in `build/`.

## Capturing a frame

The game runs under Wine/Proton, so the capture tool must hook Wine's child processes, and the patched layer must
replace the system one. What `runs/run-wine.sh <name> … ` (the Wine build) does with `RENDERDOC=1`:

```sh
export VK_ADD_IMPLICIT_LAYER_PATH=<tree>/layer          # the patched layer manifest
export DISABLE_VULKAN_RENDERDOC_CAPTURE_1_46=1          # the system RenderDoc layer off (its disable_environment)
export BOOTYTRAP_FREEZE_MS=0                            # a capture stalls presents longer than the freeze watch allows
export BOOTYTRAP_GUARD_GTT=10000                        # RenderDoc stages initial states in GTT (~8 GB in sp457)
<tree>/build/bin/renderdoccmd capture -w -d <repo> --opt-hook-children \
    --opt-soft-memory-limit 1000 -c <captures>/<name>/rdc/frame  <the usual game command line>
```

Then:
- Press **F12** in the game for a capture. Each capture is an `.rdc` file in `captures/<name>/rdc/`, named from the
  `frame` prefix. RenderDoc's own log is in `/tmp/RenderDoc/`.
- `RDOC_MEM=<MiB>` changes the soft memory limit (default 1000).
- Use the run's usual switches. Only the RenderDoc settings above change.

Before capturing:
- **The shader cache is shared with normal runs.** The layer does not change RADV's pipeline cache keys: a
  `RENDERDOC=1 runs/warm-fspx.sh` right after normal runs compiled all 2,713 FSPX pipelines in 10 s with 0 failed, all
  from the cache (sp583w). After a shaders or RADV rebuild, warm as for any run.
- **`renderdoccmd capture` needs `-w`.** Without `--wait-for-exit` it returns as soon as the game is launched.
  - The runner then takes the run as over: it stops the GTT guard, the timeout and the log watchers at once (the
    shell prints `Terminated` for each watcher), while the game keeps running unguarded.
  - The exit code it prints is the low byte of RenderDoc's target-control port (38920 = 0x9808, so `exit=8`).
  - `run-wine.sh` passes `-w` since 2026-12-04.
- **Keep the capture short.** One F12 in the scene you want. Each capture writes every touched resource's initial
  contents, which is gigabytes for an in-world frame.
- **Use `RDOC_MEM=256`.** RenderDoc stages each batch of initial contents in GTT, next to the ~4 GB the game keeps
  there.
  - With the default 1000 MB batches, sp583 ran out of GTT right after the capture: `Not enough memory for command
    submission!` in the kernel log, then a lost device and an unfinished `.rdc`.
  - With 256 MB batches, sp584's in-world cutscene capture finished in about 200 s: a 5.5 GB `.rdc` (16.5 GB before
    compression).
  - It needs about 20 GB of free disk while writing: the batches go to `rdoc_*.bin` files beside the capture first.
- **Keep the GTT guard up.** If the guard kills the run during a capture, the capture is lost.
  `BOOTYTRAP_GUARD_GTT=10000` is the setting that worked.

## Opening a capture

```sh
patches/renderdoc/qrenderdoc.sh captures/<name>/rdc/<capture>.rdc
```

This runs the system `qrenderdoc` (1.46, the same ABI) with `LD_LIBRARY_PATH` pointing at the patched library, on the
patched RADV the game runs on, with the same `RADV_DEBUG=nofmask` (`VK_ICD_FILENAMES` and `RADV_DEBUG`, as
`runs/run-wine.sh` sets them; without `nofmask` MSAA images grow by their FMASK and their binds no longer fit). The stock library cannot load our
captures: it does not know the placed-map and host-import chunks. The system Mesa cannot replay them: it sizes the
in-place title textures in its own layout ("Trying to bind 2D image … the reported size … won't fit").

`RENDERDOC_TREE` names the patched tree if it is not `~/Games/leonida-work/renderdoc`.

Replay switches (environment, read by the patched library):

| variable | effect |
|---|---|
| `RDOC_INIT_CACHE=<file>` | keep the packed initial contents in that file instead of RAM, read back by range when applied; `qrenderdoc.sh` sets it to `<capture>.initcache` (a few GB of disk) unless it is set already |
| `RDOC_INIT_REPORT=1` | log which initial contents were packed and their sizes |

## Reading a capture offline: `rdc_frame`

`rdc_frame` (`rdna2spirv/src/bin/rdc_frame`) reads a capture's XML+ZIP export without replaying it on the GPU. It can
also run single dispatches and draws in the SPIR-V interpreter from the captured state.

**Export first.** Keep only small buffers, or name the large ones you need:

```sh
RDOC_SD_BUFFER_MAX=1048576 <tree>/build/bin/renderdoccmd convert \
    -f <capture>.rdc -o frame.zip.xml -c zip.xml
# RDOC_SD_BUFFER_KEEP=12,345 keeps those buffer indices whatever their size
```

**Build:**

```sh
cargo build --release --bin rdc_frame                    # in rdna2spirv/
cargo build --release --bin rdc_frame --features gpu     # also: --gpu, --gpu-carry, --gpu-replay
```

**Commands:**

| command | what it does |
|---|---|
| `rdc_frame events <frame.zip.xml> <work>/shaders <out.tsv>` | the frame's commands in recorded order, each pipeline named after the translated shader its module hashes to |
| `rdc_frame replay <frame.zip.xml> <chunk>[,<chunk>…] [--groups A-B] [--wave 32\|64] [--trace ID,ID] [--max-steps N] [--save STATE] [--load STATE]` | runs the dispatches and draws at those chunk indices in the interpreter, in order, from the frame's state |
| `rdc_frame peek <frame.zip.xml> <chunk> <console VA hex> [descriptors]` | 32-byte descriptors at a console VA as of a chunk, each looked up in the descriptor hash table |
| `rdc_frame dump <frame.zip.xml> <chunk> <GPU address hex> [dwords]` | memory at a GPU address as of a chunk (capture contents and CPU writes; no replayed GPU writes) |
| `rdc_frame dump-list <frame.zip.xml> <list>` | the same for many places in one load: list lines `<chunk> <GPU address hex> <dwords>`; each output line names the backing memory, and snapshots dropped from the export are listed at the end |

More on `replay`:
- `--save` / `--load` hand the replayed memory to a later run.
- `--gpu` runs each dispatch on the GPU as well and compares what both wrote; `--gpu-carry` continues from the GPU's
  result.
- `--oracle <shaders dir>` runs the console's own program of each FSPX dispatch on the GPU through
  `hw_replay_drm` (built from `tools/hw_oracle/hw_replay_drm.c`) and compares.
  - `RDC_ORACLE_BIN` and `RDC_DRM_NODE` (default `/dev/dri/renderD128`) choose the binary and device.
  - The oracle maps capture pages at heap-relative addresses and at raw descriptor aliases, all backed by the same
    memory. `RDC_ORACLE_MAP_DRY=1` checks those mappings without submitting a shader.
- `RDC_THREADS` sets the interpreter's worker threads (default: every core).
- Raw descriptors (`--raw-descriptors` builds): the `Bootytrap.AMD` buffer ops read memory through the V#, and a raw
  T# resolves to the captured image bound at its base address (`vkBindImageMemory2`, including the in-place buffer
  binds); a raw S# is decoded into filters and address modes. `RDC_RAW_DEBUG=1` prints each T#/S# and what it
  resolved to. A T# with no image at its address reads as unbound (zero) and is listed under "not modelled".
- Image snapshots larger than `RDOC_SD_BUFFER_MAX` read as zero; the replay names the buffer indices to keep.

**Workflow.**
1. Capture.
2. `events` to find the chunk of the draw or dispatch in question.
3. `peek` or `dump` its inputs.
4. `replay` it alone with `--trace` on the lanes of interest.

## Problems we have hit

| symptom | cause | what to do |
|---|---|---|
| device lost or +4 GB GTT at F12, `title memory slabs off` in the log | the stock layer was loaded: no `VK_EXT_map_memory_placed`, so no slabs | check `VK_LOADER_DEBUG=layer` for the layer's path; set `DISABLE_VULKAN_RENDERDOC_CAPTURE_1_46=1` |
| GPU reset in the BVH build, only under RenderDoc | `VK_EXT_external_memory_host` hidden | run `vulkaninfo` through the layer and without it, and compare the extension lists |
| run killed during the capture, or `Not enough memory for command submission!` and a lost device right after it | GTT full: initial states staged in GTT beside the game's ~4 GB | `RDOC_MEM=256` (worked in sp584); `BOOTYTRAP_GUARD_GTT=10000` |
| freeze report during the capture | the freeze watch | `BOOTYTRAP_FREEZE_MS=0` (`RENDERDOC=1` sets it) |
| qrenderdoc cannot open the capture | the stock library | open it through `patches/renderdoc/qrenderdoc.sh` |
| an XML export of many GB | every buffer exported | `RDOC_SD_BUFFER_MAX` / `RDOC_SD_BUFFER_KEEP` |
| `in-place title textures refused by the driver` only under RenderDoc, loading crawls | a layer built before the console-layout image structures were added | rebuild the layer from the current patch; `BOOTYTRAP_TEXTURES_IN_PLACE=0` is the fallback (copies) |
| qrenderdoc replay of an in-world capture crawls (sp584: one thread busy for minutes, ~100 MB of 5.5 GB read) | 97% in `GPUAddressRangeTracker::AddRangeAtIndex`: every in-place image's descriptor-lookup address was its placeholder memory + offset, so ~23k images shared one address and the overlap lists grew quadratically | fixed in the patch (in-place images use their buffer's address + offset); `RDOC_INIT_CACHE` keeps RAM down |
| a problem that does not show under RenderDoc, or only under it | capturing changes the timing of submissions | compare with a normal run of the same build before chasing it |
