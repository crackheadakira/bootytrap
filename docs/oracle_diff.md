# Oracle diff: the console's own ISA against our translation, per dispatch, across a frame

Status: in progress (2026-12-04). The first compute-sweep slice is implemented; see "Current implementation" below.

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
- **CPU and GPU fuzzers** for instruction families (`docs/shader_validation.md`: `shader_diff.py`, `wave_diff.py`,
  `wint_diff.py`, `mem_diff.py`, `vint_diff.py`, LDS and image fuzzers with `--oracle hw`). They check instructions
  in isolation, not the game's programs.
- **`tools/ps_oracle.py`**: hand-written pixel-shader ISA on the GPU through a patched Vulkan pipeline binary
  (VK_KHR_pipeline_binary). Not wired to captures.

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
buffers; that fix is in `tools/radv/bootytrap-capture-replay-low-va.patch`. The later page fault at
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

## Capture-free mode: every shader on synthesized inputs (planned)

The capture sweep only tests what one frame happens to run, on whatever bytes the export kept. The goal is wider: run
**every** translated compute shader (FSPX 2,713, plus the FSSM compute stages) against its console ISA without a
game session, on synthesized inputs, many seeds each. The console side stays `hw_replay_drm`; the translated side is
the interpreter or the GPU with raw descriptors; both get the same memory.

### What the translator already records (spirv/index.json, `meta.rs::collect`)

- `user_sgprs`, `user_sgpr_reads`: which user SGPRs a shader reads, and which are table pointers (`ptr32_lo` pairs;
  `truncates_table_ptr_high`: tables live below 4 GiB);
- `table_extents`: the bytes of each table it reads; `table_buffers` (+ `table_buffers_complete`): the table offsets
  that hold buffer descriptors (V#); `descriptor_strides`; `literal_samplers`; `local_size`, `wave64`, `lds_bytes`.

Example: `Autofocus_CS_AutofocusSceneDepthScanFinalReduction` reads s5 as a 32-bit table pointer, 80 bytes of that
table, with a V# at offset 64.

### What is missing: the type of every table slot

The rest of each table is unknown: image descriptors (T#, 8 or 4 dwords), samplers (S#, 4 dwords), plain constants, or
pointers. `meta.rs` already tags every scalar load by (table, offset) (`table_load`); the use of the loaded registers
says what they are:

- the rsrc operand of a buffer instruction or the base of an `s_buffer_load`: a V#;
- the rsrc operand of an image instruction: a T# (its `dim` and `a16`/`d16` bits give the dimension and data width);
- the sampler operand of an image sample: an S#;
- an address operand of a flat/global/scalar load or store: a pointer, with the access size;
- anything else: data.

Export these as `table_slots: [{sgpr, offset, kind, size, dim?, access?}]`, plus the same for descriptors reached
through a second level (a V# or pointer loaded from a table, then dereferenced). Dynamic offsets (`"dynamic": true`)
get a whole descriptor array of the recorded stride.

### Building one dispatch's environment from a seed

1. **Tables** at addresses below 4 GiB, each user-SGPR pointer set to its table.
2. **Descriptors** in the slots `table_slots` names, all pointing at memory this run maps:
   - V#: a buffer of random size within a bound, stride from the instruction or the V# kind;
   - T#: a small image (16–256 per side, a few mips/layers as the dim allows) in a format from a menu matching the
     instruction's data width (UNORM8, FLOAT16, FLOAT32, UINT32, R11G11B10 ...), console tiling as the game uses;
   - S#: a valid sampler from a menu (point/linear, clamp/wrap, comparison for Dref samples) or the shader's literal
     samplers.
3. **Contents**: seeded, format-aware. Images: valid texels of the format. Buffers and constants: finite floats in
   a moderate range and small integers, with a few percent edge values (0, 1, -1, very small/large, and a separate
   seed class with NaN/Inf). Pointers: valid addresses into mapped scratch buffers. Never random bits in a
   descriptor or a pointer: either side would fault and reset the GPU.
4. **Dispatch**: 1–4 groups of the shader's `local_size`; user SGPRs that are not pointers get random small values.
5. **Both runs, then the diff**: every byte either side wrote, with the rules in "Expected differences".

### Running it

- Per shader, N seeds (say 16), seed printed with each result so a mismatch reruns exactly.
- A timeout (data-dependent loops can spin on random counts) marks the seed as "hung", not as a mismatch, and the
  sweep goes on; clamp integer data used as loop bounds where the slot analysis can see it.
- Report: shader, seeds run, seeds matching, first mismatch (seed, address, resource and slot, values), hung seeds.
  Mismatches sorted by how many shaders share the first differing instruction (from the interpreter's store trace),
  so one translator bug behind many shaders shows up once.
- Coverage: the interpreter can count the instructions each seed executed; seeds that leave most of a shader
  unexecuted get re-drawn with other value classes.

### Order

1. Export `table_slots` from `meta.rs` (translator only, no GPU) and check it on the corpus: every table byte
   `table_extents` covers should be classified; count the unclassified ones.
2. The environment builder and a `rdc_frame synth <shader> --seeds N` runner on one shader end to end
   (Autofocus above: one table, one V#).
3. All FSPX compute shaders, then FSSM compute; graphics stages later (gap 5).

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
