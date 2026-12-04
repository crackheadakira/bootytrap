# Oracle diff: the console's own ISA against our translation, per dispatch, across a frame

Status: planned (2026-12-04). This note keeps the plan; nothing in the "To build" section exists yet.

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
  `pages_out.bin`. A dispatch that does not finish in 5 s resets the GPU. The user accepts GPU resets from this work
  (the desktop flashes black, nothing worse).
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
3. **Raw-descriptor captures on the GPU.** `rdc_frame --gpu` page-faults the display GPU on captures made with raw
   descriptors (sp603, 12-04): the shaders read T#/V# words naming the game session's GPU addresses, which are not
   mapped on a fresh device. The console side does not have this problem (hw_replay_drm maps the pages at their own
   addresses). The translated side needs the same: run it through the DRM path with the window/heap base placed
   where the descriptors expect, or rewrite the descriptor addresses into the replay device's mapping.
4. **Whole-dispatch page coverage.** The console job needs every page the dispatch reads. Running the interpreter
   over all groups to learn them is the slow part; a cheaper superset is the capture's resources bound to the
   dispatch, or the whole frame's memory mapped once and shared by every job.
5. **Graphics stages.** Vertex, pixel and mesh shaders need a draw. Two routes, later: extend `ps_oracle`'s patched
   pipeline binary to the game's programs, or a PM4 draw in `hw_replay_drm` (more work, full control). Compute
   first: most lighting, RT and post passes are compute (FSPX), and both bugs above were compute.

## To build

1. **`rdc_frame sweep <capture> --oracle <shaders dir>`**: walks the capture's dispatches in order, with the memory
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
