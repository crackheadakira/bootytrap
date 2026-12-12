# Runtime switches

Generated from `runtime/core/switches.def` by `python -I tools/switches.py docs`; edit the definitions, not this page.

Flags are on when set to anything but empty, `0`, `false` or `off`; an empty value counts as unset. Numbers are decimal unless the type is `hex`.

## Settings file

Every switch can also be set in `~/.config/bootytrap/settings.toml` (`$XDG_CONFIG_HOME` when set; `BOOTYTRAP_SETTINGS` names another file, `none` for no file), by its name without `BOOTYTRAP_` in lower case: `gameinput_merge = true`, `ds_triggers = "game"`. An environment variable wins over the file. The file is a TOML subset: comments, `[table]` headers, booleans, integers (decimal or `0x` hex), floats and "double-quoted strings"; a line outside it is reported and skipped. The `[game]` table holds the title's own settings. The log's own switches (`LOG`, `LOG_FILE`, `CAPTURE_DIR`), `SETTINGS` and the allocator's are read from the environment only.

## capture

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_CAPTURE_AT` | f64 | unset | Seconds after the first present to take one capture, as if F11 were pressed |
| `BOOTYTRAP_CAPTURE_BUFFERS_MB` | u64 | `256` | MiB cap on the buffer bytes a capture's step inputs write to files |
| `BOOTYTRAP_CAPTURE_DIR` | str | unset | Root folder for captures, run packages, errors.log and hang/stall dumps |
| `BOOTYTRAP_CAPTURE_DISPATCH` | str | unset | <pipeline prefix>[@N][,...]: Nth such dispatch not run, its inputs saved, then the run ends; a comma list takes each once (dispatch-capture-<k>) and ends after the last |
| `BOOTYTRAP_CAPTURE_DISPATCH_KEY` | flag | `0` | CAPTURE_DISPATCH entries taken in list order, each armed by an F8 press (@N counts from the press) |
| `BOOTYTRAP_CAPTURE_DRAW_MB` | u64 | `768` | MiB of readback memory one capture's per-draw target snapshots may take (0 off) |
| `BOOTYTRAP_CAPTURE_DRAW_RT` | str | `0` | Render-target indices (0-7, comma list) snapshotted after each captured draw |
| `BOOTYTRAP_CAPTURE_EXACT_STEPS` | u64 | `8` | Steps after a capture-only match that get exact inputs |
| `BOOTYTRAP_CAPTURE_EXIT` | flag | `0` | End the process once the first capture is complete |
| `BOOTYTRAP_CAPTURE_FOLLOW_ARGS` | flag | `0` | Capture-only filter also matches V#s covering watched indirect arguments |
| `BOOTYTRAP_CAPTURE_FRAMES` | flag | `0` | Capture one frame instead of two (frees memory for step inputs) |
| `BOOTYTRAP_CAPTURE_HOLD_S` | f64 | `0` | Seconds the present thread holds after a capture's last frame before writing the rest |
| `BOOTYTRAP_CAPTURE_INPUTS` | flag | `1` | Log and snapshot what each captured draw/dispatch reads (descriptors, images, buffers) |
| `BOOTYTRAP_CAPTURE_INPUTS_MB` | u64 | `4096` | MiB of readback memory a capture's step-input snapshots may take |
| `BOOTYTRAP_CAPTURE_LIGHT` | flag | `0` | Dispatch capture/probe writes its log lines only, no page files |
| `BOOTYTRAP_CAPTURE_MB` | u64 | `1024` | MiB of readback memory one capture's texture dumps (and separately target snapshots) take |
| `BOOTYTRAP_CAPTURE_ONLY` | str | unset | Pipeline-name parts (comma list): image snapshots only in lists where one runs |
| `BOOTYTRAP_CAPTURE_POOL_MB` | u64 | `1024` | MiB size of the capture pool's readback buffer |
| `BOOTYTRAP_CAPTURE_POOL_WAIT_S` | f64 | `10` | Seconds a snapshot waits for room in the capture pool before it is skipped |
| `BOOTYTRAP_CAPTURE_RECT` | str | unset | x,y,w,h crop of per-draw target snapshots (default the whole target) |
| `BOOTYTRAP_CAPTURE_SERVE` | flag | `0` | After a dispatch capture, stay and serve pages a replay asks for in need.txt |
| `BOOTYTRAP_CAPTURE_STEPS` | str | unset | Pipeline-name parts (comma list): snapshot every step from such a pipeline on |
| `BOOTYTRAP_CAPTURE_STEPS_PER_LIST` | u64 | `24` | Most step snapshots per list with CAPTURE_STEPS |
| `BOOTYTRAP_CAPTURE_TEXTURES` | u64 | `0` | A capture also dumps the N largest live title textures (1: 256; 0 off) |
| `BOOTYTRAP_PSO_RECORD` | flag | `0` | Record every console pipeline description (slots 57/55) and each graphics format variant built, under CAPTURE_DIR/pso (diag/pso_record.h) |
| `BOOTYTRAP_SNAPSHOT_FIRST` | str | unset | Pipeline-name parts (comma list): target snapshots in the first lists using one |
| `BOOTYTRAP_SNAPSHOT_LISTS` | u64 | `3` | How many lists SNAPSHOT_FIRST snapshots |

## diag

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_ADDR_CHECK` | flag | `0` | Reserve the debug page at console 0xffbf0000 that shaders translated with RDNA2SPIRV_ADDR_CHECK=1 record out-of-window accesses in (instruction offset, VA, kind); reported in the census and the hang dump |
| `BOOTYTRAP_BCPACK_DUMP` | u64 | `0` | Dump the first N BCPack requests per BC format (packed + decoded) under CAPTURE_DIR/bcpack |
| `BOOTYTRAP_COPY_HEAPS` | flag | `0` | Sort title memory copied per submit by game heap and log totals every 5 s |
| `BOOTYTRAP_COPY_LEDGER` | str | unset | owners: copied bytes by who allocated their title memory; touch: also guard title pages copied for the GPU until the title touches them (diag/copy_ledger.h; system calls into them fail) |
| `BOOTYTRAP_DIAG_DIR` | str | unset | Folder for the diagnostic run's diag.log; turns the diag log and probes on |
| `BOOTYTRAP_DIAG_FRAMES` | str | `300,600,900` | Frame numbers (comma list) logged call by call with targets dumped, under DIAG_DIR |
| `BOOTYTRAP_FILE_DUMP` | str | unset | Path substring: write every file the game opens whose path contains it |
| `BOOTYTRAP_FILE_DUMP_DIR` | str | unset | Folder for FILE_DUMP output (default the working directory) |
| `BOOTYTRAP_FILE_WATCH` | str | unset | Path substring: log every RPF9 path lookup containing it, with archive and offset |
| `BOOTYTRAP_FREEZE_EXIT` | flag | `1` | End the run after writing a freeze package (0 keeps it running) |
| `BOOTYTRAP_FREEZE_MS` | u64 | `30000` | Milliseconds without a present before a freeze package is written (0 off) |
| `BOOTYTRAP_GPU_MARKERS` | flag | `0` | Breadcrumb markers in every replayed list; on device loss, report unfinished lists |
| `BOOTYTRAP_GPU_MARKERS_ARGS` | flag | `1` | With GPU markers, copy each indirect dispatch's group counts behind a wait for all earlier GPU work (0: no copy, no wait; the markers then leave indirect dispatch ordering as without them) |
| `BOOTYTRAP_GPU_MARKERS_LISTS` | flag | `0` | GPU markers only at the start and end of each list, none per command: the device-lost report names the lists each queue had started (for faults the per-command writes hide) |
| `BOOTYTRAP_GPU_MARKERS_TOP` | flag | `0` | GPU markers written when each command is issued (top of pipe), not when it finishes: breadcrumbs without an end-of-pipe event per command; the device-lost report then names issued commands |
| `BOOTYTRAP_GPU_MARKERS_WRITES` | flag | `1` | With GPU markers, write the breadcrumbs on the GPU (0: all marker bookkeeping and watch threads on the CPU, no GPU writes; the device-lost report then knows nothing) |
| `BOOTYTRAP_GPU_TIME` | str | unset | GPU timestamps: 1 = per command buffer, draws = also at every command boundary (needs GPU_MARKERS=1; for timing set GPU_MARKERS_WRITES=0 GPU_MARKERS_ARGS=0 so no breadcrumb writes or indirect-argument waits skew it), timeline = per command buffer with the title's call, record and submit times, hold reasons and presents in CAPTURE_DIR\timeline.tsv (tools/profiling/submit_timeline.py) |
| `BOOTYTRAP_GPU_TIME_LOG_MS` | f64 | `50` | With GPU_TIME, log command buffers that ran at least this many ms on the GPU |
| `BOOTYTRAP_HEAP_DIFF` | flag | `0` | Every 300th submit, log the placed-heap descriptor slots whose title bytes differ from the arena mirror (free-list links counted apart) |
| `BOOTYTRAP_HITCH_MS` | u64 | `0` | Print thread stacks when no frame was presented for this many ms (0 off) |
| `BOOTYTRAP_LABEL_TRACE` | str | unset | Label trace: 1 = every list's label writes and held batches, held = held batches only |
| `BOOTYTRAP_LIST_TRACE` | str | unset | <first>,<count>: log every list call whose global sequence number is in that window |
| `BOOTYTRAP_LOG` | str | `debug` | Runtime log floor: error, warn, info or debug |
| `BOOTYTRAP_LOG_FILE` | str | unset | Also write every runtime log line to this file, flushed per line (the terminal keeps the live log) |
| `BOOTYTRAP_LOG_NAN_SEEDS` | flag | `0` | Log each 3D float texture at creation: placement, zeroing and NaN values in its starting memory |
| `BOOTYTRAP_LOG_TITLE_TARGETS` | flag | `0` | Log each GPU-written texture placed at title memory and whether it is shared |
| `BOOTYTRAP_ORDER_TRACE` | str | unset | Pipeline-name parts (comma list): log the order draws, dispatches, clears and label waits/writes reach the queues |
| `BOOTYTRAP_ORDER_TRACE_MAX` | u64 | `4000` | Most lines ORDER_TRACE writes |
| `BOOTYTRAP_PE_SAMPLE_HZ` | u64 | `0` | PE stack sampler rate in samples per second (0 off) |
| `BOOTYTRAP_PIPELINE_STATS` | str | unset | Pipeline name parts, \|-separated: those pipelines are created with statistics capture and the driver's per-executable statistics (registers, spills, instructions, waves) logged once each (diag/pipeline_stats.h) |
| `BOOTYTRAP_POOL_ACCESS` | flag | `0` | Guard the streaming pool pages the title maps for both the CPU and the GPU and log which code touches them (diag/pool_access.h); a diagnostic mode only |
| `BOOTYTRAP_POOL_ACCESS_ARM_MS` | u64 | `5000` | With POOL_ACCESS, milliseconds a page is mapped in both views before it is guarded (its loading done) |
| `BOOTYTRAP_RAW_IMAGE_TRACE` | u64 | `0` | Log the first N raw T# to RADV image descriptor writes; missing views and metadata mismatches are warned |
| `BOOTYTRAP_RAW_SAMPLER_TRACE` | u64 | `0` | Log the first N raw S# to RADV sampler descriptor writes; a missing mapping is always warned |
| `BOOTYTRAP_REPORTS` | flag | `0` | Periodic diagnostic reports: boot timeline, memory/VRAM sampler, texture and window breakdowns, compile waits, pad output histogram |
| `BOOTYTRAP_RESIDENCY_REPORT` | flag | `0` | Log the layer's residency report every 10 s |
| `BOOTYTRAP_SETTINGS` | str | unset | The settings file (default ~/.config/bootytrap/settings.toml; none: no file); read from the environment only |
| `BOOTYTRAP_SKIP_INT3` | flag | `0` | With --trace: log each guest int3 once per address and step over it |
| `BOOTYTRAP_STACKS` | str | unset | Seconds after launch (comma list) to print every thread's unwound stack |
| `BOOTYTRAP_STALL_MS` | u64 | `2000` | Milliseconds the oldest unfinished GPU list may stand still before a stall dump (min 50) |
| `BOOTYTRAP_STOP_AT` | str | unset | End the run at a package: bvh (before the first bvh/ list) or a package name (label-hold) |
| `BOOTYTRAP_SUBMIT_STALL` | flag | `0` | A stall watch per submission without GPU markers: a submission with its waits met and still running after SUBMIT_STALL_MS is logged once with the words run-wine.sh dumps waves on; also how many submissions are in flight |
| `BOOTYTRAP_SUBMIT_STALL_MS` | u64 | `1000` | With SUBMIT_STALL, milliseconds a running submission may take before it is reported (min 100) |
| `BOOTYTRAP_TABLE_EXTENTS_CHECK` | str | unset | With TABLE_EXTENTS_EXACT: pipeline name parts, \|-separated (e.g. Bink\|TexTG): at every draw of a matching pipeline, log the title buffers between each table's exact size and the 64-descriptor floor, which the floor copied and the exact size leaves out |
| `BOOTYTRAP_TEXDUMP` | str | `0` | Debug builds: 1 = first 512x512 GPU-view textures detiled, 2 = first 64 fills of any |
| `BOOTYTRAP_TEXTURE_BACKING` | str | unset | File to trace title-placed buffers whose pages could not be imported |
| `BOOTYTRAP_XMEM_BUDGET` | flag | `0` | Every 10 s, log committed GPU-visible title memory by protection and attributes |
| `BOOTYTRAP_XMEM_LOG` | u64 | `0` | Log every XMemAlloc of at least this many bytes and its free (0 off) |

## probe

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_ACCOUNT_DOUBLE` | flag | `0` | Texture accounting takes twice the PC size plus 64 KiB (heap overrun test) |
| `BOOTYTRAP_ARGS_COPY` | flag | `0` | Indirect dispatches read group counts from the capture copy, not title memory |
| `BOOTYTRAP_BVH_OVERLAP` | flag | `0` | Hook BVH rehydrate/build calls and log overlapping source/dest ranges |
| `BOOTYTRAP_BVH_SNAPSHOT` | flag | `0` | Copy LeafRehydration inputs before each dispatch to find who wrote its source |
| `BOOTYTRAP_BVH_WATCH` | flag | `0` | Watch XboxBvhBuilder's in-place passes as their lists are recorded |
| `BOOTYTRAP_CLEAR_ALPHA_REFLECTION_RADIANCE` | flag | `0` | Clear the alpha reflection radiance UAV before the sky fallback dispatch |
| `BOOTYTRAP_DRAW_ARGS` | flag | `0` | Copy each indirect draw's arguments into a ring, tallied per pipeline |
| `BOOTYTRAP_DRAW_PROBE` | str | unset | Pipeline-name parts (comma list): log user SGPRs and the ranges they point at |
| `BOOTYTRAP_DRAW_PROBE_BYTES` | u64 | `256` | Bytes each DRAW_PROBE range covers (multiple of 16, 256..65536) |
| `BOOTYTRAP_DRAW_PROBE_DUMP` | str | unset | Dump probed draws' ranges and textures under CAPTURE_DIR/drawprobe: 1 = first, all |
| `BOOTYTRAP_DRAW_STATS` | flag | `0` | Pipeline-statistics query around each draw, tallied per pipeline |
| `BOOTYTRAP_DUMP_PSO` | str | unset | Comma list of VS/PS name substrings: log the register block of console pipelines using them, once each |
| `BOOTYTRAP_FIND_VA` | hex | unset | Hex address: log draws/dispatches/targets whose bindings cover it |
| `BOOTYTRAP_MESH_CAPTURE` | flag | `0` | Give probed mesh draws a capture buffer address in user-data slots 30-31 |
| `BOOTYTRAP_PIPE_CULL_NONE` | str | unset | Shader-name parts (comma list): matching pipelines cull no faces |
| `BOOTYTRAP_PIPE_DEPTH_ALWAYS` | str | unset | Shader-name parts (comma list): matching pipelines pass every depth/stencil test |
| `BOOTYTRAP_PIPE_NO_WRITES` | str | unset | Shader-name parts (comma list): matching pipelines write no colour, depth or stencil (their draws leave nothing) |
| `BOOTYTRAP_PROBE_ALL` | flag | `0` | PROBE_DISPATCH logs every matching dispatch, not only the first 32 |
| `BOOTYTRAP_PROBE_DISPATCH` | str | unset | Pipeline-name prefix: log the inputs of the first 32 such dispatches |
| `BOOTYTRAP_PROBE_FSPX_ALONE` | str | unset | <fspx prefix>[@x,y,z]: dispatch that pipeline alone (default 79,1,1), then exit |
| `BOOTYTRAP_PROBE_SPIN` | str | unset | SPIR-V file of a spinning compute shader dispatched to test wave dumps, then exit |
| `BOOTYTRAP_RECOPY_CHECK` | flag | `0` | Hash every window page copy to tell GPU writes a recopy overwrites (slow) |
| `BOOTYTRAP_SHARED_TARGET_ZERO` | flag | `0` | Zero shared render targets' memory at creation (may wipe aliased data) |
| `BOOTYTRAP_SKIP_DISPATCH` | str | unset | Comma list of pipeline-name substrings: such dispatches are not recorded |
| `BOOTYTRAP_SLAB_SELFTEST` | flag | `0` | Alias one slab page per placement at two addresses and check reads match writes |
| `BOOTYTRAP_TABLE_SNAPSHOT` | str | unset | Shader prefixes or ~substrings (comma list): copy bound tables before each matching dispatch |
| `BOOTYTRAP_TREE_PROBE` | flag | `0` | Log bounded tree culler inputs and prior output bytes across frames |
| `BOOTYTRAP_WAIT_CENSUS` | flag | `0` | Time the title's waits by call site and log every 10 s which waited longest and which title code woke them, its contended locks with their last taker, and the scene draw-list builder's time per call |
| `BOOTYTRAP_WATCH_DESCRIPTOR` | u64 | `0` | Console VA of a descriptor slot (base 0, 0x ok): log every layer write to it |
| `BOOTYTRAP_WATCH_GEN` | flag | `0` | Log each call of the title's procedural texture generator |
| `BOOTYTRAP_WATCH_IMAGES` | flag | `0` | Log Releases of the title's CPU image objects that are no longer alive |
| `BOOTYTRAP_WATCH_LOADER` | flag | `0` | Hook the title's texture loader call and log its texture objects |
| `BOOTYTRAP_WRITE_WATCH` | str | unset | <hex base>[:<hex size>]: pages made read-only, writes of two 1.0f logged (size 0x10000) |
| `BOOTYTRAP_WRITE_WATCH_NAN` | str | unset | <hex base>[:<hex size>]: with WRITE_WATCH, log writes leaving a NaN there (size 0x10) |
| `BOOTYTRAP_WRITE_WATCH_PATHS` | u64 | `3` | Write watch mask: 1 = arena copies, 2 = window mirror pages, 3 = both |

## memory

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_ARENA_LAZY` | flag | `1` | Back the GPU address arena in 64 MiB chunks as it is used (0: all up front) |
| `BOOTYTRAP_ARENA_LOG` | flag | `0` | Log one line per arena VA handed out |
| `BOOTYTRAP_ARENA_MB` | u64 | `256` | GPU address arena size in MiB (16..4095, capped by device limits) |
| `BOOTYTRAP_BVH_COHERENT` | flag | `1` | bvh/ root UAV pages over slot 31 bound to title memory, not copied (0 keeps copies) |
| `BOOTYTRAP_GPU_VISIBLE_ONLY` | flag | `1` | Sync a guessed GPU read (table buffer, root view, referenced CPU page) only from memory the console GPU could see: XMEM_GRAPHICS reservations, graphics XMemAlloc types, the layer's own memory (GDK: VirtualAlloc, CPU heap and the image are not in the GPU page tables) |
| `BOOTYTRAP_HEAP_DIRECT` | flag | `1` | Bind placed heaps' arena pages to their title slab pages, nothing copied (0 off) |
| `BOOTYTRAP_HEAP_SHADOW_TRACK` | flag | `1` | Direct heaps' shadows take the title's own descriptor writes (write tracker); 0: layer writes only |
| `BOOTYTRAP_HOST_IMPORT` | flag | `0` | Import title pages as host-pointer buffers instead of mirroring them |
| `BOOTYTRAP_MIMALLOC` | flag | `1` | The runtime's operator new/delete on mimalloc, in one region reserved top-down (core/runtime_allocator.cpp; read from the environment at the first allocation): 0 = the CRT heap (sp649: 8.4 ms a frame in malloc on the submit thread, mostly Wine's heap lock) |
| `BOOTYTRAP_NO_WRITE_WATCH` | flag | `0` | Do not add write watches to title allocations (copy paths copy whole ranges) |
| `BOOTYTRAP_PAGE_HAZARD` | flag | `1` | Slot-31 page maps without NO_HAZARD wait for prior GPU work before binding |
| `BOOTYTRAP_PAGE_HAZARD_ALL` | flag | `0` | With PAGE_HAZARD: every page of such a map waits, not only the pages that replace or remove an existing mapping |
| `BOOTYTRAP_POOL_CPU_WRITES` | flag | `1` | Watch the title's CPU writes to streaming pool pages the GPU also reads (read-only guards on the CPU view), so the window copies and GPU-view title textures follow them (Bink's movie frames; memory/pool_writes.h) |
| `BOOTYTRAP_POOL_SLABS` | str | `roles` | Streaming pool pages in GPU memory slabs, backed when the title takes them and bound into the window directly (memory/pool_roles.h): gtt = all in GTT, roles = every page the CPU maps in GTT, GPU-only pages in VRAM, roles-vram = roles with CPU+GPU pages in VRAM (DEBUG: Bink reads them back slowly); off: one RAM section, copied for the GPU |
| `BOOTYTRAP_RAW_DESCRIPTORS` | flag | `1` | Write RADV's own hardware descriptors (VK_EXT_descriptor_buffer's vkGetDescriptorEXT) into the game's descriptor heap slots for image views and samplers, instead of synthetic T#/S# (old-ABI shaders then miss them in the hash table: use with a --shader-profile raw corpus); shaders translated with --raw-descriptors read them as the console does (needs the patched RADV, Bootytrap.AMD opcodes 2/3, and RADV_DEBUG=nofmask) |
| `BOOTYTRAP_RETIRED_KEYS_ALIAS` | flag | `0` | A title texture replaced at its address keeps its T# keys, pointed at the replacement (the console T# reads what is there now) |
| `BOOTYTRAP_ROOT_VIEW_CLIP` | flag | `0` | Copy for a root view or a table's buffer descriptor only the title memory at its VA (cut at the allocation's end), not a flat 64 KiB / 4 MiB |
| `BOOTYTRAP_ROOT_VIEW_DEFER` | flag | `1` | Sync a root CBV/SRV/UAV at the next draw or dispatch, only when the root signature bound then declares it, not when it is set |
| `BOOTYTRAP_SHARED_TARGETS` | flag | `1` | GPU-written textures on slab pages share them (0: own memory) |
| `BOOTYTRAP_SLAB_HEAPS` | str | unset | gtt: put every title memory slab in GTT (default: coherent in GTT, rest in VRAM) |
| `BOOTYTRAP_SLAB_PHYSICAL` | str | `regions` | Physical pages outside the streaming pool (0x280): regions = by the region they are first mapped into, CPU-cached GPU-writable regions (no PAGE_WRITECOMBINE, no GPU read-only) in GTT, the rest in VRAM (sp648: late cutscene 170 -> 57 ms); vram = all in VRAM; gtt = all in GTT (sp644: GPU time x4) |
| `BOOTYTRAP_SPARSE_TEXTURES` | flag | `1` | Make qualifying title textures sparse images bound page by page |
| `BOOTYTRAP_STREAM_PAGER` | flag | `0` | Experimental fixed-address streaming allocator for the supported title build |
| `BOOTYTRAP_TABLE_BUFFERS_EXACT` | flag | `1` | With TABLE_EXTENTS_EXACT: decode a table's buffer descriptors only at the offsets its pipelines load as V#s (index table_buffers); every slot where that is unknown |
| `BOOTYTRAP_TABLE_EXTENTS_EXACT` | flag | `1` | Copy a bound descriptor table as far as the shaders that use it read (index table_extents), the 64-descriptor floor only where that is unknown |
| `BOOTYTRAP_TEXTURES_IN_PLACE` | flag | `1` | Sample title textures in the console's own tiling where the title put them, with no copy (needs BOOTYTRAP_POOL_SLABS or title memory slabs under them, patches/mesa/0001 and, under Wine, patches/wine/0004); refused shapes and formats are copied as before |
| `BOOTYTRAP_TEXTURES_IN_PLACE_MIPS` | flag | `1` | With TEXTURES_IN_PLACE: mipmapped title textures in place too; 0 copies them (tests the console mip-tail layout against RADV's) |
| `BOOTYTRAP_TEXTURES_IN_PLACE_SIZE_CHECK` | flag | `1` | With TEXTURES_IN_PLACE: a tiled title texture whose driver size differs from the console's is copied, not sampled in place (its mips would be read from other places) |
| `BOOTYTRAP_TITLE_COPIES` | flag | `0` | Ignore title memory slabs for copies: keep every copy path as before the slabs |
| `BOOTYTRAP_TITLE_KEEP_LIVE_ALIASES` | flag | `0` | Keep a slot 70 texture another one is placed into while a live texture object holds its block (aliases: VRAM grows) |
| `BOOTYTRAP_TITLE_RESIDENT_OVERLAP` | flag | `1` | Slot 70 title textures overlap others only by their view's resident mips (tail-first chain), not the whole chain |
| `BOOTYTRAP_TITLE_SLABS` | flag | `1` | Put GPU-visible title memory in GPU memory slabs (0: sections and private pages) |
| `BOOTYTRAP_TITLE_STREAMER_RETIRE` | flag | `1` | Retire slot 70 title textures when the game's texture streamer swaps, releases or destroys their block (hooks on FUN_145454ca0 / FUN_144fb03f0) |
| `BOOTYTRAP_TITLE_SYNC` | str | `auto` | auto: while all GPU-visible title memory is in the slabs, the per-submit title memory syncs (table buffer scans, root views, argument blocks, referenced pages) run only every 16th submit, as a check; any copy they find keeps them on. always: at every submit |
| `BOOTYTRAP_TITLE_VIEW_MIPS` | flag | `1` | A dense slot 70 title texture viewed from mip m > 0 gets an image of mips m.. only (the console holds only those), the view rebased |
| `BOOTYTRAP_UPLOAD_SYSMEM` | flag | `0` | Upload heaps in system memory even with Resizable BAR |
| `BOOTYTRAP_VIRTUALALLOC_SLABS` | flag | `0` | Memory the title VirtualAllocs for the GPU (MEM_GRAPHICS or PAGE_GRAPHICS_*) in title memory slabs, bound by the window with no copies; MEM_GRAPHICS alone goes to GTT |
| `BOOTYTRAP_WINDOW` | flag | `0` | Create the sparse GPU window covering the console's GPU address space |
| `BOOTYTRAP_WINDOW_BIND_ALL` | flag | `0` | GPU window binds every mapped page, not only pages a submission reads |
| `BOOTYTRAP_WINDOW_GB` | u64 | `72` | GPU window size in GiB |
| `BOOTYTRAP_WRITE_TRACK` | flag | `1` | Track title writes so syncs copy only written pages (0: copy whole ranges) |
| `BOOTYTRAP_XMEM_NO_VIRTUALALLOC2` | flag | `0` | Behave as if VirtualAlloc2 were missing (test the fallback path) |
| `BOOTYTRAP_ZERO_RULES` | str | `d3d12` | Initial contents of new resources: d3d12 (heaps zeroed unless NOT_ZEROED, placed buffers keep aliased data, tails and arena chunks zeroed) or legacy |

## pipeline

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_BARRIERS_PRECISE` | flag | `0` | Each title barrier (Barrier, ResourceBarrier, SyncTopOfPipeX/SyncBottomOfPipeX) as one global barrier with the title's own stages and accesses (0: each a full barrier, every write before every later access). Measured 12-09 (bar1/bar0): no frame-time difference |
| `BOOTYTRAP_COMPILE_BUDGET_MB` | u64 | `6` | MiB of SPIR-V compiled at once (0 no limit) |
| `BOOTYTRAP_COMPILE_HOLD` | flag | `1` | Hold a batch on the compile pool until its pipelines compile (0: compile inline) |
| `BOOTYTRAP_COMPILE_THREADS` | u64 | `0` | Pipeline compile threads (0: a quarter of the hardware threads, at least 1) |
| `BOOTYTRAP_COMPUTE_EAGER` | flag | `0` | Compile each compute pipeline in the background at creation, not on first use |
| `BOOTYTRAP_GPL` | flag | `1` | Use graphics pipeline libraries when the device has them (0: whole pipelines) |
| `BOOTYTRAP_GPL_OPTIMIZE` | u64 | `200` | With GPL: once a console pipeline has been drawn this many times, each of its format variants is built again as a whole, optimised pipeline on an idle compile thread and replaces its fast link (0: fast links only) |
| `BOOTYTRAP_PIPELINE_CACHE` | str | unset | file: one pipeline cache seeded from and saved to pipeline_cache.bin |
| `BOOTYTRAP_PIPELINE_CACHE_SAVE` | flag | `1` | Save the pipeline cache to pipeline_cache.bin once a minute while it grows |
| `BOOTYTRAP_PIPELINE_EVICT_S` | u64 | `180` | Seconds an unused on-demand compute pipeline lives before eviction (0 off) |
| `BOOTYTRAP_PRECOMPILE` | flag | `1` | Compile a submission's missing compute pipelines before taking the queue lock |
| `BOOTYTRAP_RT_AS` | str | unset | khr: KHR acceleration-structure builds instead of XDXR BVH4 records |
| `BOOTYTRAP_WARM` | str | unset | fspx: compile every FSPX compute pipeline once before the title gets its device |
| `BOOTYTRAP_WARM_BUDGET_MB` | u64 | `16` | MiB of SPIR-V in flight during WARM (0: no limit) |
| `BOOTYTRAP_WARM_EXIT` | flag | `0` | End the process after WARM (after 15 s for the shader cache) |
| `BOOTYTRAP_WARM_RESERVE_MB` | u64 | `3072` | MiB of free memory WARM keeps before starting another compile (0: none) |
| `BOOTYTRAP_WARM_THREADS` | u64 | unset | WARM worker threads (unset: every hardware thread) |

## shaders

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_FSPX_DUMP` | str | unset | Folder: write each distinct FSPX payload as <sha256>.fspx, plus the native store |
| `BOOTYTRAP_FSSM` | str | unset | FSSM folder (default <SHADERS>/../dxbc/fssm) |
| `BOOTYTRAP_SHADERS` | str | unset | Translated shader folder (default from shader_path.txt next to the exe) |

## queue

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_ASYNC_SUBMIT` | flag | `0` | ExecuteCommandLists, Signal and Wait only queue their work and return; one submit thread records and submits it in call order (the title's submit thread no longer waits for our replay) |
| `BOOTYTRAP_BINDLESS_IDLE_WAIT` | flag | `0` | Restore the vkDeviceWaitIdle when the bindless set changes (comparison) |
| `BOOTYTRAP_CPU_TEXTURE_LABEL_REFRESH` | flag | `1` | Refill CPU-written title textures written since ExecuteCommandLists where a batch's label wait is met, before the commands after it (0: only at ExecuteCommandLists) |
| `BOOTYTRAP_DRIVER_SUBMIT_THREAD` | flag | `1` | Start Mesa's submit thread on every queue at creation (one wait on an unsignalled timeline value, then a host signal): vkQueueSubmit only queues the work, instead of making the kernel submission on the calling thread until some submit happens to wait before its signal |
| `BOOTYTRAP_DSTORAGE_CACHE_MB` | u64 | `3072` | DirectStorage: inflated zlib requests kept in memory (MiB, least recently used out; 0: off). The title loads the same assets again and again (aiming: 98% repeats, test109); a repeat is copied instead of read and inflated |
| `BOOTYTRAP_DSTORAGE_IO` | str | `pread` | Native only: how DirectStorage reads files: pread (on the reader threads) or uring (io_uring, reads in flight without a thread each; the threads only decode) |
| `BOOTYTRAP_DSTORAGE_IO_DEPTH` | u64 | `256` | Native, DSTORAGE_IO=uring: reads in flight at most (16-4096) |
| `BOOTYTRAP_DSTORAGE_NICE` | u64 | `0` | DirectStorage reader threads' nice value (0-19, native Linux; 0: as the title's threads). Their decode bursts then yield the cores to the title's threads, as the console's hardware decompression never competes with them |
| `BOOTYTRAP_DSTORAGE_RANDOM_READS` | flag | `0` | Native only: the title's archives are opened for scattered reads (posix_fadvise RANDOM: no readahead) |
| `BOOTYTRAP_DSTORAGE_READERS` | u64 | `24` | DirectStorage reader threads (1-64): they read and decode the title's requests (24: sp632 halved the title's batch waits against 8) |
| `BOOTYTRAP_FILL_CHECK` | flag | `0` | log title texture fills made while some of the texture's pages were not resident (read as zero), every fill of an array, array pages that change with no write event or remap, and title GPU copies into arrays (d3d12/xs/title_textures.cpp, fill check) |
| `BOOTYTRAP_GAME_ARGS` | str | unset | Arguments for the title's argv, space-separated (native build). -skipToIIS: the title's own developer skip, every movie its script marks skippable jumps to its last frame (INTRO_SKIP leaves out only the stinger) (game_scarlett_master 1.0.2.1: main FUN_14221edc0 -> FUN_142216220 sets 0x1474fc238; movie task FUN_142348ed0 seeks it to 100%) |
| `BOOTYTRAP_GPU_DETILE` | flag | `1` | Detile console-tiled 2D title textures on the GPU (vulkan_title_detile.h) instead of on the CPU; 0: the CPU detile |
| `BOOTYTRAP_INTRO_SKIP` | flag | `1` | Leave out the Rockstar stinger after the start screen's A press: its flow goes straight to the loading screen, the movie never plays (core/intro_skip.h) |
| `BOOTYTRAP_SPIRV_CACHE_MB` | u64 | `0` | SPIR-V modules kept in memory, MiB (0: follow the memory limit and what is available, shaders/shader_library.h cache_limit). run-game.sh RENDERDOC=1 sets 1024 |
| `BOOTYTRAP_SYNC_TEXTURE_FILL` | flag | `0` | Fill new title textures on the creating thread instead of workers |
| `BOOTYTRAP_SYNC_UPLOADS` | flag | `0` | Run uploads in line instead of deferring them into the submission |
| `BOOTYTRAP_VK_GRAPHICS_FAMILY_ONLY` | flag | `0` | Test: every D3D12 queue in the graphics family |
| `BOOTYTRAP_VK_MAX_QUEUES_PER_FAMILY` | u64 | `16` | Test: at most N Vulkan queues per family (1..16) |

## present

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_HDR` | flag | `0` | Report HDR as enabled to the title |
| `BOOTYTRAP_NO_FRAME_STATS` | flag | `0` | GetFrameStatisticsX answers none (S_FALSE) |
| `BOOTYTRAP_OVERLAY` | flag | `1` | Debug overlay drawn into each presented image (0 off); hidden at boot, F1 shows it |
| `BOOTYTRAP_PERF_OVERLAY` | flag | `1` | Performance overlay drawn into each presented image (0 off); F2 hides and shows it |
| `BOOTYTRAP_PERF_OVERLAY_MODE` | str | `full` | Performance overlay at start: full, or compact (one row: frame rate, 1% low, CPU and GPU busy); F2 steps full, compact, hidden |
| `BOOTYTRAP_PERF_OVERLAY_OPACITY` | u64 | `92` | Performance overlay background opacity in percent |
| `BOOTYTRAP_PERF_OVERLAY_POSITION` | u64 | `2` | Performance overlay corner or edge, 0-8 row by row: 0 top left, 2 top right, 6 bottom left, 8 bottom right |
| `BOOTYTRAP_PERF_OVERLAY_SCALE` | u64 | `100` | Performance overlay size in percent of its 1440p size (it follows the window height) |
| `BOOTYTRAP_PERF_STATS` | flag | `1` | Performance overlay numbers every frame and a 'perf' log line every 10 s, shown or not; 0: only while the overlay is drawn, no log line |
| `BOOTYTRAP_PRESENT_NO_TEAR` | flag | `0` | Keep the swapchain FIFO-only, no tearing |
| `BOOTYTRAP_SDR_EOTF` | str | `srgb` | SDR decode: srgb (piecewise) or gamma22 / 2.2 (pure power), any case |

## platform

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_ANALYTICS_FORM` | str | unset | Form factor string XSystemGetAnalyticsInfo reports (default Xbox Series X) |
| `BOOTYTRAP_CONTENT_PACKAGES` | str | unset | Installed content packages: id1=path1;id2=path2 |
| `BOOTYTRAP_D3D12` | str | unset | vulkan: the Vulkan-backed device instead of the host's D3D12 |
| `BOOTYTRAP_DEVICE_TYPE` | u64 | `7` | XSystemGetDeviceType value 0..8 (default 7, Series X) |
| `BOOTYTRAP_FILE_REPLACE` | str | unset | <game path>=<host file>[;...]: the game reads the host file instead |
| `BOOTYTRAP_GAMERTAG` | str | `Player` | Offline user's gamertag (printable ASCII, at most 15 characters) |
| `BOOTYTRAP_GAME_DIR` | str | unset | Game folder for MicrosoftGame.Config (default --game-dir) |
| `BOOTYTRAP_HANG_WATCHDOG` | flag | `0` | Keep the title's hang watchdog (default: its two checks patched out) |
| `BOOTYTRAP_LIST_PROBE` | str | `on` | Xbox command-list probe at slot 73: on (no per-call logging), log (count and log calls), stop (exit at a new slot) or off |
| `BOOTYTRAP_LOG_GAME_EVENTS` | flag | `0` | Log every XGameEventWrite |
| `BOOTYTRAP_PACKAGED` | flag | `1` | XPackageIsPackagedProcess answer (0 = false) |
| `BOOTYTRAP_PACKAGE_ID` | str | unset | Package identifier of the running game (default the built-in one) |
| `BOOTYTRAP_PAD_TEST` | str | unset | <type>,<target>,<byte>,...[;...]: pad output commands forwarded every frame (pad_output.h) |
| `BOOTYTRAP_ROOTSIG_CHECK` | flag | `0` | Under Wine: serialize each root signature with Bootytrap's own writer as well and log where it differs from the host d3d12.dll's (the title still gets the host's) |
| `BOOTYTRAP_RPF_REPLACE` | str | unset | <path hash>=<host file>[;...]: the host file replaces that RPF9 entry, any size |
| `BOOTYTRAP_SAVE_DIR` | str | unset | Save folder (default %LOCALAPPDATA%/Bootytrap/saves) |
| `BOOTYTRAP_UNIMPLEMENTED` | str | `log` | Unimplemented import policy: log, fail or stop |
| `BOOTYTRAP_VK_DEVICE` | str | unset | Part of the Vulkan device name to use, any case (no match fails) |
| `BOOTYTRAP_VK_VALIDATION` | flag | `0` | Enable the Vulkan validation layer with sync validation |
| `BOOTYTRAP_XSTORE_OWNED_DURABLES` | str | `9PN4LLBR8RCH,9PLVSSH8849X` | Offline durable-license product IDs (default: Ultimate Edition Upgrade and Vintage Vice City Pack) |
| `BOOTYTRAP_XS_FRAME_INTERVAL_SLOT` | u64 | `78` | Xbox device slot for SetFrameIntervalX (3..127) |
| `BOOTYTRAP_XS_LIST_X_SLOT` | u64 | `73` | Xbox device slot for CreateCommandListX (3..127) |
| `BOOTYTRAP_XS_QUEUE_X_SLOT` | u64 | `48` | Xbox device slot for CreateCommandQueueX (3..127) |
| `BOOTYTRAP_XS_SCHEDULE_EVENT_SLOT` | u64 | `79` | Xbox device slot for ScheduleFrameEventX (3..127) |
| `BOOTYTRAP_XS_WAIT_EVENT_SLOT` | u64 | `80` | Xbox device slot for WaitFrameEventX (3..127) |

## input

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_AUTO_PRESS` | str | unset | Scripted presses BUTTON@seconds (comma list; A B X Y START BACK), 200 ms each |
| `BOOTYTRAP_DS_LIGHTBAR` | str | unset | DualSense light bar: RRGGBB or off (unset keeps SDL's player colour) |
| `BOOTYTRAP_DS_TRIGGERS` | str | `game` | DualSense adaptive triggers: game (its own effects, else rumble), rumble, resistance or off (0) |
| `BOOTYTRAP_DS_TRIGGER_FREQ` | u64 | `30` | DualSense trigger rumble frequency in Hz (1..255) |
| `BOOTYTRAP_DS_TRIGGER_GAIN` | f64 | `1` | DualSense trigger effect strength scale (0..4) |
| `BOOTYTRAP_GAMEINPUT_MERGE` | flag | `1` | Every controller and the keyboard pad as one gamepad for the game, so a pad connected later drives it too (0: each its own device) |
| `BOOTYTRAP_GAMEINPUT_THREAD` | flag | `1` | Poll input on a background thread (0: only from poll()) |
| `BOOTYTRAP_KEYBOARD_PAD` | str | unset | Keyboard as a pad: 1/on/focus (focused), always, or 0/off |
| `BOOTYTRAP_MOUSE_SENSITIVITY` | f64 | `1` | Mouse movement scale (0.1..10) |
| `BOOTYTRAP_PROMPTS` | str | `auto` | Button prompts: auto, xbox, playstation/ps5, ps4, ps3, nintendo/switch, keyboard |
| `BOOTYTRAP_PROMPTS_SWITCH_MS` | u64 | `300` | Shortest ms between two prompt-family changes (0..2000) |
| `BOOTYTRAP_RUMBLE` | flag | `1` | Controller rumble (0 turns all rumble off) |

## internal

| Switch | Type | Default | What it does |
|---|---|---|---|
| `BOOTYTRAP_BASE_RESERVED` | str | unset | Set by bootytrap for its relaunched child: <hex base>:<hex size> of the reserved image range |
| `BOOTYTRAP_RT_ENV_INIT` | str | unset | Never set: looked up only to make the CRT build its environment tables |
