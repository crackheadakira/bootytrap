# Oracle diff: the console's own ISA against our translation, per dispatch, across a frame

Status: in progress. Capture sweep: first slice implemented ("Current implementation"). Capture-free mode (`rdc_frame synth`): working for 55% of FSPX shaders, 2026-12-05.

## Why

Most of GTA VI's remaining picture faults are translation faults that show up far from their cause: a wrong value in
one compute pass turns into speckles, black lighting or blocky skin several passes later. So far each was found by
working backwards from the symptom through a RenderDoc capture, hours to days per bug:

- the VCC join bug (`rdna2spirv/src/emit/joins.rs`, 0cd4387e3): VCC was treated per lane, so `GenerateRayBins`
  (`fspx/c882086d`) queued rays it had rejected and `SpatialFilter_Std` spread their radiance as reflection shimmer;
- the padding EXEC bug (12-02): padded lanes ran unguarded code, so the scene light mixers wrote only their last group
  and every light list came out empty.

Both would have shown up directly as "this dispatch writes different bytes than the console's code does on the same
inputs". The oracle diff makes that check for every compute dispatch in a captured frame and reports the first one
that differs, so we fix causes in capture order instead of hunting symptoms.

## What exists

- **`tools/hw_oracle/hw_replay_drm.c`**: replays one recorded compute dispatch of the game's own RDNA2 code on the
  RDNA2 GPU through libdrm, with the pages it touches mapped at their console addresses, the console's user SGPRs,
  RSRC1/RSRC2, wave size and group counts. Job directory: `code.bin`, `job.txt`, `pages.bin`; writes
  `pages_out.bin`. It waits 120 s by default for completion (`RDC_ORACLE_TIMEOUT_MS` can set 1–600000 ms); the kernel
  driver can reset independently if a dispatch faults or hangs. Captured pages are also mapped at their raw 48-bit
  descriptor addresses and bit-46-cleared aliases, backed by the same BO page. `RDC_ORACLE_MAP_DRY=1` validates those
  VA reservations and mappings without submitting the shader.
- **`rdc_frame replay --oracle <shaders dir>`** (`rdna2spirv/src/bin/rdc_frame/run.rs`, `compare_with_console`): for
  an FSPX dispatch in a RenderDoc capture, builds the job from the captured memory, runs it on the GPU and compares
  with the translated SPIR-V's result (interpreter, or the GPU with `--gpu`). It only runs when the interpreter ran
  every group of the dispatch (`whole`), because pages known only from a sample of groups leave the console code's
  other reads unmapped.
- **`rdc_frame micro`** (`micro.rs`): a hand-written program checked three ways on zeroed memory: console code on
  the GPU, translation in the interpreter, translation on the GPU.
- **Instruction-family fuzzers and the pixel-shader oracle** of the Python translator era (`shader_diff.py`,
  `wave_diff.py`, `ps_oracle.py` ...) are archived (`attic/tools`, `attic/docs/shader_validation.md`).

## What is missing

1. **A sweep.** Today the comparison is one dispatch at a time, chosen by hand. Needed: every compute dispatch of a
   capture in submission order, each with its own inputs (the capture's memory as it was before that dispatch), and
   a table at the end: dispatch, program name and hash, matches or not, the first differing dword (address, which
   resource it belongs to, thread and group it maps to), and how many bytes differ.
2. **Speed on the translated side.** The interpreter is slow on big passes (the TAA trace crawled). The translated
   side should run on the GPU wherever it can, and the interpreter only for the dispatches the GPU path refuses.
3. **Raw-descriptor captures on the translated GPU.** `rdc_frame --gpu` still cannot use T#/V# descriptors naming
   the game session's GPU addresses on a fresh device. The console replay maps captured pages at those addresses;
   for canonical 48-bit addresses, libdrm needs the VA sign-extended and allocated from `AMDGPU_VA_RANGE_HIGH`.
   The translated side needs equivalent address handling: run it through DRM with the expected window/heap base, or
   rewrite descriptor addresses into the replay device's mapping.
4. **Whole-dispatch page coverage.** The console job needs every page the dispatch reads. Running the interpreter
   over all groups to learn them is the slow part; a cheaper superset is the capture's resources bound to the
   dispatch, or the whole frame's memory mapped once and shared by every job. Current descriptor scanning accepts
   48-bit buffer and image addresses, but genuinely sparse image pages missing from the capture still need a policy.
5. **Graphics stages.** Vertex, pixel and mesh shaders need a draw. Two routes, later: extend `ps_oracle`'s patched
   pipeline binary to the game's programs, or a PM4 draw in `hw_replay_drm` (more work, full control). Compute
   first: most lighting, RT and post passes are compute (FSPX), and both bugs above were compute.

## Current implementation

`rdc_frame sweep <capture.xml> --oracle <shaders dir>` now walks compute dispatches and recorded draws in chunk order,
runs the existing replay/oracle comparison for each supported FSPX shader, and prints its differing-dword count.
Replaying draws reconstructs their translated image outputs for later compute inputs. Oracle output values are carried
into replay memory for addresses changed by either the console or translated run.
Pass `--gpu` to compare against translated SPIR-V on Vulkan where the existing GPU path supports that dispatch; without
it, the comparison uses the interpreter.

This is an initial diagnostic sweep, not yet the full-frame report described below. The native mapper now handles
canonical 48-bit console VAs (sign extension plus the high VA range); a standalone dispatch touching the formerly
failing `0x9574...` range mapped and produced output. A capture prefix through chunk 206669 completed without a GPU
reset on the native-console path and ran 30 oracle comparisons through chunk 206669. A separate VA manager is needed
because libdrm's default manager reserves part of the high range. The first texture pass reports a repeatable output
difference, but image writes are not yet folded back into the console-tiled memory comparison, so that result is not
yet attributable to a translation bug. The custom RADV GPU path then faulted at an unmapped raw texture address
(`0xfff36cc94000`) and reset the GPU; `rdc_frame` now skips GPU dispatches whose image accesses were not bound to Vulkan
images. Raw-descriptor GPU replay and image-state comparison are the next gaps to close.
The custom RADV patches already provide raw T#/S# descriptor support and console-layout images over sparse buffers;
they are a route for translated-side texture reads. The sweep still runs the interpreter over all groups to establish
read coverage and interpreter output. Console carry-forward currently covers replayed memory
pages; image-store state is separate and is not yet synchronized from the console result. Raw-descriptor support on the
translated GPU side, durable per-dispatch diff files, writer attribution, timeout recovery, and graphics stages remain
open work. A capture with unsupported/non-FSPX modules can therefore contain dispatches the console oracle skips.

A focused run of `GenerateRayBins` (chunk 244564) on 2026-12-05 executed the captured console ISA on the RX 6750 XT
and compared its writes with the current translated interpreter. The console changed no dwords in the mapped pages;
four dwords differed from the interpreter, including three ray-bin entries left at `0xffffffff` by the console. This
is preliminary because only 49 of 507 mapped pages had captured bytes, and the rest were zero-filled.

The first translated GPU attempt was stopped before submission by RADV rejecting a low-address capture-replay buffer.
RADV was patched to reserve exact low/high replay VAs and disable its bit-46 sparse alias for explicitly replayable
buffers; that fix is in `patches/mesa/bootytrap-capture-replay-low-va.patch`. The later page fault at
`0xbfec9d25a000` came from the **native console ISA oracle**, which had mapped captured pages only at heap-relative
addresses while a raw descriptor read them through the bit-46-cleared VA alias. The oracle now maps both raw 48-bit
aliases to the same BO page, keeping reads and writes coherent. A map-only preflight accepted all 507 pages and 978
aliases without submitting a shader.

With that fix, chunk 244564 completed the full three-way run on the RX 6750 XT with the custom RADV and no GPU reset.
The console ISA changed no dwords and the translated GPU matched it on all four dwords where the interpreter differed:
one tiny value written only by the interpreter and three ray-bin entries left at `0xffffffff` by both GPU executions.
This is the first usable console-versus-translated-GPU result for the dispatch. It remains preliminary because only 49
of 507 pages had captured bytes; the others were zero-filled, so this run does not yet establish the result for complete
real inputs.

A later attempt to get a three-way result on the smaller `Tiling_Clear` dispatch (chunk 244502) disabled descriptor
backing pages to bypass that preflight rejection. That was unsafe: the translated shader faulted at raw VA
`0xbfeb80747000`, while the console replay had its canonical page (`0xffffbfeb80747000`) mapped, and the kernel reset
the GPU. The translated output from that run is invalid and must not be used. Descriptor pages are mandatory; the
temporary bypass has been removed. That failure was on the translated path and is distinct from the console-oracle
alias fault fixed above.

Example:

```sh
cargo build --release --manifest-path rdna2spirv/Cargo.toml --bin rdc_frame --features gpu
rdna2spirv/target/release/rdc_frame sweep <capture.zip.xml> --oracle <shaders-dir> --gpu
```

For a focused check, add `--through <chunk>` to sweep a capture prefix, or `--dispatches <chunk>[,<chunk>...]` for
selected dispatches. A selected-dispatch run does not replay earlier GPU work, so use it only when the required inputs
are present in the capture state; use a prefix or the full sweep for state produced by earlier passes.

## Capture-free mode: `rdc_frame synth` (working, 2026-12-05)

`rdc_frame synth` runs one FSPX compute shader on **synthesized inputs**, without a capture or a game session: the
console's own ISA on the GPU (`hw_replay_drm`) against the translated SPIR-V on the GPU, many seeds each, the same
memory on both sides. Source: `rdna2spirv/src/bin/rdc_frame/synth.rs`; the metadata it reads comes from
`rdna2spirv/src/meta.rs` (`table_slots`).

### Running it

```sh
# once: the translator with table_slots, the oracle replay, rdc_frame with the GPU path
cargo build --release --manifest-path rdna2spirv/Cargo.toml --bin rdna2spirv2 --bin rdc_frame --features gpu
gcc -O1 tools/hw_oracle/hw_replay_drm.c -o hw_replay_drm $(pkg-config --cflags --libs libdrm_amdgpu)
# the index with table_slots (metadata only, ~2 min for FSPX; the game's shaders are not touched)
rdna2spirv/target/release/rdna2spirv2 <work>/shaders/fspx/disasm --out <scratch>/fspx --index-only

export VK_ICD_FILENAMES=<work>/radv/mesa-26.2.7/build/src/amd/vulkan/radeon_devenv_icd.x86_64.json RADV_DEBUG=nofmask
export RDC_ORACLE_BIN=<path>/hw_replay_drm RDC_ORACLE_TIMEOUT_MS=5000
rdna2spirv/target/release/rdc_frame synth <work>/shaders <fspx hash> --index <scratch>/fspx/index.json --seeds 4
```

- Timing (12-12): each seed also prints `GPU time console X us, translated Y us`. Ours is timestamps around the
  dispatch; the console's is a second submit of the same IB on the restored input, submit to fence, so it carries a
  floor of about 150 us (kernel submit and fence wakeup): compare shaders that take milliseconds. Both sides do the
  same work, so the ratio holds, though synthesized inputs are not the game's. `RDC_SYNTH_STEPS` raises the gate's
  300k step limit for serial shaders (the 20 s wall limit stays); a shader whose loops follow memory (DefragHeap)
  can run unbounded on random data and needs captured inputs.
- The build-tree RADV is required, not the installed one (12-05, before the low-VA patch: the translated side then
  fails with ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS at 0x40000000). The patched RADV is required: the translated side places its buffers at exact low VAs (capture-replay addresses,
  `patches/mesa/bootytrap-capture-replay-low-va.patch`) and reads raw descriptors.
- Options: `--seeds N` (default 4), `--seed S` (first seed, default 1), `--groups G` (workgroups, default 2),
  `--dry` (the CPU gate only, nothing submitted to the GPU), `--index` (the index with `table_slots`).
  `RDC_SYNTH_TIME=1` prints build and gate times per seed.
- Per seed the result is one of: `match (N dwords written)`; `D of N written dwords differ; first at <VA> (<which
  allocation>): input, console, translated`; `unsafe, not submitted: <why>`; `fault (console N, translated M ...)`;
  `skipped: <why>` for a shader synth cannot build inputs for.
- Sweeps: a shader list through `synth` with `xargs -P 4` works (four at a time took 12 s for 20 shaders); faults are
  attributed per process (below), so parallel runs do not blame each other.

### How a seed builds its inputs

From the shader's metadata (`user_sgpr_reads`, `table_extents`, `table_slots`), with a seeded xorshift:

- **Addresses.** Everything lives below 4 GiB from `0x40000000` (32-bit table pointers need that), 64 KiB pages,
  a guard page between allocations. The translated side runs with **heap base 0**, so a console VA, a descriptor's
  base and the translation's access address are the same number everywhere, and each page is mapped once.
- **Tables** for every user SGPR the shader reads as a table pointer (`ptr32_lo`, `ptr64_lo`), sized from
  `table_extents` (64 KiB when dynamic), filled with data, then descriptors written over the slots.
- **V#** (RDNA2 layout, Mesa `registers/gfx10-rsrc.json`): a 256 KiB buffer of data, stride 16, NUM_RECORDS
  **in records** (bytes / stride: a shader that turns the V# raw multiplies NUM_RECORDS by the stride, so either use
  stays inside the buffer), OOB_SELECT 3, a format from a menu for typed loads.
- **T#**: an image of the instruction's dimension (from the MIMG `dim` in `table_slots`), 64 KiB swizzle (linear for
  1D), memory sized generously, filled with **one texel** of a format that holds the chosen value exactly (k/16 floats,
  0 or 1 UNORM8, small integers; integer formats only for loads). One texel everywhere means tiling, filtering and
  coordinates cannot change what is read, so the CPU gate sees exactly what the texture unit returns. Cost: wrong
  sampling coordinates in a translation do not show yet; image stores and everything else do.
- **S#**: wrap or clamp, point or linear, no mips; a depth compare when the instruction is a `_c` sample.
- **Dynamic descriptor arrays** (`kind: dynamic`): a pool of 8 descriptors of the array's kind repeated over it.
- **Data**: 45% small integers (0-15), 35% floats in [0, 1), 15% floats in [-8, 8], a few edge values (0, +-1, 0.5,
  2). No all-ones words.

### What it skips

A shader is skipped when a descriptor could be read from random words, which would hand both GPUs a random address
(both then fault alike, and the CPU gate does not model garbage descriptors bit for bit):

- `table_buffers_complete: false`: a descriptor read through memory (a V# out of a buffer), 714 FSPX shaders;
- a descriptor in user SGPRs;
- a dynamic array mixing T#s and V#s (497);
- unclassified words in a table that holds descriptors (16), or a slot used as two kinds.

With the 12-05 metadata that leaves **1,486 of 2,713 FSPX shaders (55%)** synthesizable.

### Safety: no stray access may fault

On this RX 6750 XT a GPU page fault stalls the wave, the compute ring times out after ~2 s, and when the ring reset
fails the kernel does a **full MODE1 reset** (black screen, desktop applications restart). It happened repeatedly
during the first runs. Three layers prevent it:

1. **The skip rule** above.
2. **The CPU gate.** Every seed first runs every workgroup of the translated SPIR-V in the interpreter on the same
   memory and images (the one-texel images make it exact), with every read and write logged. A read or write outside
   the synthesized pages, a read of unmapped memory, the step limit (300k) or 20 s of wall time: the seed is
   `unsafe` and never submitted. The gate only sees the translation, not the console ISA, so it cannot be the whole
   guarantee.
3. **PRT everywhere else, on both sides.** Every address in [4 MiB, 64 GiB) that is not a synthesized page is a PRT
   mapping: reads return 0, writes are dropped, nothing faults.
   - Console: `hw_replay_drm` job line `prt <lo> <hi>`, mapped with `AMDGPU_VM_PAGE_PRT` straight through the kernel
     (libdrm's VA manager is not involved; ranges never cross 4 GiB, where libdrm splits its managers; a range must
     not overlap another mapping or the kernel answers EINVAL).
   - Translated: `Gpu::prt` makes `dispatch` cover the gaps between its 4 MiB page chunks with unbound sparse
     buffers (RADV maps an unbound sparse range as PRT), 1 GiB pieces that never cross 4 GiB.
   - Verified 12-05: a hand-written console program wrote to and read from `0x137290000` (a PRT gap): no fault, the
     read gave 0. The ReduceStd shader whose stray accesses had caused a full reset then ran 2 of 2 seeds to a match
     with no fault and no ring timeout.

A fault that still happens is reported per seed, never as a result: amdgpu logs `Process <name> pid <pid>` after
each fault, and synth counts those lines for its own pid (translated) and the `hw_replay_drm` child's pid (console).

### Results so far (12-05)

- 20 random synthesizable shaders, 2 seeds, 4 in parallel: 15 match on every seed, 4 had seeds refused by the gate,
  1 faulted (ReduceStd; before PRT). No translation mismatch among them.
- Earlier single runs: `meshlet_tessellation_CS_InitCounts`, `weathering_CS_ESMGaussianBlurVertical9`,
  `im_CS_Texture2DMipmap1_RGB`, the TAA scene-color resolve, `tiled_lighting_CS_ShadowRevealTilesInitial` match.
- `prefilter_env_map_CS_PrefilterEnvMap2_Ultra` differed on every seed (cube `sample_l` + stores), from the first
  version with random image contents: re-check it with one-texel images before calling it a translation bug.
- Hardware fact found on the way: with OOB_SELECT 3 the RDNA2 buffer unit checks only the offset, not
  index x stride (all 32 lanes of an indexed `buffer_atomic_add` past NUM_RECORDS landed); the translator's
  emulated bound (`emit/buffer.rs`, `access`) matches that.
- The CPU gate over all FSPX shaders (12-05, 2 seeds): 1,070 safe, 411 with a seed refused, 1,227 skipped; the step
  limit, writes past a buffer through large indices, and unmapped reads are the refusal reasons.

### Metadata it relies on (`meta.rs`, `table_slots`)

Per shader, every table slot's use: `{sgpr, offset, kind: vsharp|tsharp|ssharp|ptr32|ptr64, dwords, ops, dims, d16,
a16, conflict}`, loaded dwords no descriptor covers (`kind: data`), and the kinds read at run-time offsets
(`kind: dynamic`). Two analysis details matter:

- **In-place descriptor edits.** Shaders turn a structured V# raw (`s_bfe` the stride out of word 1, `s_and` it away,
  `s_mul` NUM_RECORDS by it, `s_or` OOB_SELECT 3) before using it. An ALU op into the same SGPR keeps the slot's tag
  (`DescMod`); without that 622 shaders had "unclassified" descriptor words.
- **Joins** keep the set of possible slot offsets (`DescSet`, up to 64) instead of collapsing to dynamic.
- Neither changes the fields the runtime reads (`table_extents`, `table_buffers`, `table_buffers_complete`,
  `user_sgpr_reads`, `descriptor_strides`, `literal_samplers`): they stayed byte-identical on all 2,713 FSPX shaders.

### Next

1. The full sweep of the 1,486 synthesizable shaders, then each mismatch checked: a harness artifact (an input the
   console could not see, atomic order) or a translation error, traced to the first diverging instruction.
2. Coverage: descriptors read through memory (714), mixed arrays (497); real image contents (a linear-layout image
   model in the interpreter) so sampling coordinates are tested too; data shaping for the gate's refusals.
3. FSSM compute shaders, then graphics stages.

## Remaining work

1. **Complete `rdc_frame sweep`**: walk the capture's dispatches in order, with the memory
   state before each one (the replay already tracks it), and for each dispatch:
   - writes the console job (all pages bound or read, plus the code) and runs `hw_replay_drm`;
   - runs the translated program on the same inputs (GPU first, interpreter as the fallback);
   - diffs the written pages, ignoring bytes neither side wrote.
   It carries the **console's** output forward as the next dispatch's input, so one wrong pass does not make every
   later pass differ; then each mismatch is the program's own fault.
2. **The report**: one line per dispatch, mismatches first. For a mismatch: the first differing address, the resource
   and its format, the thread/group that wrote it (from the interpreter's store trace or the address arithmetic),
   both values, and a count of differing dwords. Write the full diff to a file per dispatch for follow-up.
3. **Triage tie-in**: for a mismatching dispatch, rerun it alone in the interpreter with the store trace on to name
   the instruction that wrote the first wrong value (the CPU fuzzers already report "the instruction that last wrote
   the value"; the same idea for the game's program).
4. **Raw-descriptor support on the translated GPU side** (gap 3).
5. Later: graphics stages (gap 5).

## Expected differences (not bugs)

The diff needs rules for these, or every pass will report noise:

- **Atomics and append order**: counters end the same but list order can differ between runs and implementations.
  Compare such buffers as multisets, or compare only the counter.
- **Floating point**: the console's `v_fma`/denormal/rounding modes against ours. The native-calibration work
  (12-03 native calibration: `hw_oracle` reference, ACO precise patch) settled most of it; allow an ulp tolerance only where a test shows
  a real difference, and log it.
- **NaN payloads**: compare NaN as NaN.
- **Uninitialised memory**: bytes the program never writes but the capture shows as stale; diff only written bytes.
- **Timing-dependent work**: anything that reads the GPU clock or a label another queue writes.

## Risks and limits

- GPU resets: a translated or console program that hangs resets the GPU (5 s). Accepted by the user; the sweep must
  record which dispatch it was on and continue from the next one.
- Captures are large (sp603's `.initcache` is 13.7 GB) and the disk is nearly full: one capture at a time.
- The oracle runs the console code on an RX 6750 XT (gfx1031), not the console's GPU. Differences between the two
  RDNA2 parts (cache, scheduling) do not change results for correct programs, but anything relying on timing or
  undefined behaviour can differ.

## Order of use once built

1. Sweep the sp603 capture (the hand-up scene with the known skin, hair and grid faults) and fix the mismatches in
   submission order, re-sweeping after each fix.
2. Map the open picture issues (`~/Games/leonida-work/open-rendering-issues-2026-12-02.md`, groups "shader
   translation" and "lighting chain") to the passes the sweep flags.
3. Add a capture of a dark playable interior (issue 23, intermittent) and diff its RT passes.

## The hardware oracle (`tools/hw_oracle`) and native calibration

The reference side of every comparison above: console RDNA2 code run on the GPU itself, with nothing between the
instructions and the hardware.

- **`hw_oracle_drm.c`** submits a hand-written kernel as a raw compute dispatch through the kernel driver
  (`libdrm_amdgpu`), no ROCm. **`hw_replay_drm.c`** replays one recorded compute dispatch of the game's own code
  (rdc_frame's `RDC_ORACLE_BIN`). `asm.py` assembles kernel text for GFX10/11; `runner.py` builds the launcher and
  runs kernels; `tsharp.py` writes image T# words.
- **GPU:** GFX10 only (RDNA1/RDNA2). Name the render node: `BOOTYTRAP_HW_DRM_NODE=/dev/dri/renderD129`
  (`ls -l /dev/dri/by-path` maps nodes to PCI devices); there is no default, so a raw command stream never reaches a
  GPU by accident. A node with a display attached is refused unless `BOOTYTRAP_HW_DRM_ALLOW_DISPLAY=1`: a hanging
  kernel resets that GPU (and the desktop on it).
- **Tools:** `clang` with the amdgcn target (`BOOTYTRAP_AMD_CLANG` overrides), `gcc` and the libdrm headers. The
  launchers are built once into the temp folder; by hand:
  `gcc -O1 tools/hw_oracle/hw_replay_drm.c -o hw_replay_drm $(pkg-config --cflags --libs libdrm_amdgpu)`.
- **Access:** your user must open the render node (`render` or `video` group). A missing piece makes the oracle exit
  77 (unavailable) instead of failing.
- **Command stream:** libdrm's own GFX10 compute dispatch (`amdgpu_test_dispatch_memset`) with the kernel's entry
  point, group size and descriptor put in; `COMPUTE_PGM_RSRC1/2` and the wave size come from the assembled object's
  `.amdhsa_*` directives.

`tools/native_calibrate.py --out native_ops.json` uses it to decide which console ops the host GPU computes exactly
with its own instruction (the translator's `--native-ops`): each feature is a wave64 micro-shader translated twice
(exact and native), run by `vk_compute_test` on the same edge-case and random inputs, and compared bit for bit with
the console instruction run by the oracle under the game's MODE (IEEE off, f32 denormals flushed, f16 kept). A feature
is native only when every lane of every test matches. Needs `rdna2spirv2`, `vk_compute_test` (runtime build), `llvm-mc`
and the oracle's setup above.
