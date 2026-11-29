# rdna2spirv in Rust

## New architecture (2026-11-26): on VIctory's IR

The parity port below is superseded. Byte-for-byte parity with the Python translator is no longer the goal: the
Python design itself is what makes RADV slow, and the Rust translator is built for speed on VIctory's shader IR.

**Why.** The slowest FSPX pipeline in run h34, `fspx/f01d477f` (9.5 s in game), compiles in 7.8-10.2 s alone
(native `vk_pipeline_check`, Mesa 26.2.7, shader cache off).
- The translated module is about 8x the RDNA2 program: 20,217 machine instructions become 162k SPIR-V instructions
  with 38,210 phis and 3,873 conditional branches. The Python's SSA passes (fae459fa9) removed the register arrays
  but not the predication.
- A perf profile of the compile puts 54% in NIR's passes and IR walks, 15% in hash tables and 8% in ACO, with no
  single hot spot.
- The same module translated with no predication at all (semantically wrong, an upper bound) compiles in 2.9-4.1 s.
  The `%active` design (about 1,675 `if (active)` runs plus per-write selects) costs about 5 s.

VIctory's shader crate removes EXEC instead of carrying it.
- Its SSA IR has one instruction per machine instruction. Lane masks become per-lane booleans and wave-wide mask
  branches become per-lane branches. A path-sensitive pass proves where EXEC holds, and only the rest keeps a
  per-lane guard. Whole-wave sections are lowered to wave operations.
- On `f01d477f` it leaves 833 of 14,930 vector instructions guarded (5.6%) and translates in 0.33 s; Python takes 10.5 s.
- Over all 2,713 FSPX programs it builds and structures 2,712 (one 80-byte stub refused), with 6.2% of 12.37M
  vector instructions guarded, in 75 s on 12 threads.
- The Belobug AMD fork's older shader core did worse: 33 programs refused, 6.7% guarded.

**Layers.**
1. `rdna2spirv/vendor/victory-shader`: VIctory's crate at `63bcca4`, vendored (`UPSTREAM.md`) and kept close to upstream
   so later revisions can be merged. It provides the GFX10 decoder, `ir::build`, `structure::structure` and
   `range::build`. Its DXIL emitter (`emit/`) stays as the reference for each instruction's semantics.
2. `rdna2spirv`: everything specific to us.
   - **SPIR-V structuring.** DXIL only needs a reducible graph; SPIR-V needs structured control flow (a merge block
     for every selection and loop). The per-lane graph VIctory leaves gets merge blocks here.
   - **The SPIR-V emitter.** SSA values become ids. Guards become a per-lane `if` around each guarded run, and
     whole-wave sections become `GroupNonUniform` operations.
   - **The runtime contract.** Push constants (144 bytes, 160 with the thread limit), `heap_base` and the
     descriptor-table pointers, user SGPRs, FSSM `code_base`, wave32/64, the thread limit, and the `index.json`
     metadata the runtime reads (table extents, descriptor access, ...). The current `shader_meta`, prelude and
     contexts code carries this knowledge.
   - The CLI that `make_game.py` calls, and the C ABI for the runtime.

**Checked by behaviour, not bytes.** `spirv-val` on every module; the shader test suite against the Python
translator's results; compile times on a fixed sample of the slowest FSPX programs (repeated, since single
compiles vary by about 25%); then game runs.

**Order.**
1. Compute programs (FSPX first: that is where the compile time goes).
2. Graphics stages (FSSM vertex and pixel shaders).
3. Ray tracing / BVH programs.
4. Full-corpus translation and the switch in `make_game.py`.
5. The C ABI in the runtime.

The phase 3 `_insn` dispatch below is retired. Phases 1-2 stay as the source of the runtime contract.

**Progress.**
- M0 (`89b183cc3`): `rdna2spirv2 <listings>` builds and structures every program through the vendored crate, with
  code read from the FSSM/FSPX blob at the listing header's range (listings drop undecodable words). FSPX: 2,704 of
  2,713, the 8 the Python refuses too plus 1 decode refusal. GPU test listings: 266 of 268 (2 VOP3 `v_interp`).
- M1: `--cf <dir>` writes control-flow-only modules, and every one passes `spirv-val` (FSPX 2,704, tests 266).
  - Dead per-lane edges are pruned first, as VIctory's DXIL emitter does (`reach` and `Bools::meet`): the then
    part's skip of its else is no edge.
  - Then each program is structured one of two ways. Natural SPIR-V constructs (`src/structurize.rs`) are used where
    they express it (807 FSPX programs, 256 tests). The rest use the block-number form (`src/cfg_structure.rs`, the
    Python's scheme; 1,897 FSPX programs).
  - What the natural form cannot take is mostly the compiler's short-circuit conditions: one block reached from
    branches at different depths (`if (!a || !b) X`).
  - Consequence for M2: values that cross blocks live in scalar Function variables, one per register dword, not in
    phis. The no-predication measurement on `f01d477f` (2.9-4.1 s) was made with exactly that form. Natural
    structuring for more programs, and phis where it applies, are later optimisations, judged by compile time.
- M2 so far: SALU/VALU (f32, int, f16, SDWA, class, cube), SMEM, raw buffers, spills, typed images and the T#/S#
  lookup. 371 FSPX programs translate, all `spirv-val` clean, all 371 compute pipelines build on RADV.
- Early compile check on those 371 (RX 6750 XT, RADV Mesa 26.2.7, shader cache off, each pipeline alone):
  - compile time 6.0 s against 6.4 s for the Python output, median ratio 1.00. These are the simplest programs,
    where the Python predicates little; the gain is expected on the large ones, not measurable until they translate.
  - ISA: instructions -5%, VGPRs -8%, VALU -18%, SMEM -10%, branches -11%.
  - ACO's "Latency" and "Inverse Throughput" come out 1.5x higher. That is the estimate's weighting, not slower
    code: `aco_statistics.cpp` scales a block by 0.5 per enclosing uniform if and 0.75 per divergent if, and the
    Python wraps its code in uniform "any lane" ifs nested up to 18 deep. The final assembly of the worst case has
    the same loads, waits and EXEC writes. Not comparable between the two translators.
- Two fixes from it:
  - Values known before a selection opened inside one instruction (format branches, bounds checks, guards) stay
    cached after it. Each image op had repeated the descriptor probe: 512 calls in one program, the Python 2.
  - Every SGPR and SCC read is a `OpGroupNonUniformBroadcastFirst`. After a per-lane join the compiler can't prove
    a scalar uniform and turned scalar work (the descriptor probe loop) into vector work. It is exact because the
    scalar registers are made uniform at per-lane joins (below).
- 2026-11-27: 2,539 of 2,704 FSPX programs translate (93.9%), every module `spirv-val` clean. Added since: typed
  buffer formats (the Python's decoder and encoder as module functions), buffer/global/image/DS atomics, LDS and
  barriers, whole-wave sections as subgroup reduce/scan (VIctory `emit/wave.rs`, made public) with values over
  per-lane sets folded by shuffles, DPP and permlane outside sections, f16 with MODE.FP_ROUND and the Python's exact
  rounding helpers, `NoContraction` on every float op, d16/a16 image forms, `s_getpc`. Left: 82 programs with section
  lanes VIctory's simulation leaves unknown, 64 BVH (M5), 32 `image_gather4_l(_o)`, a few one-offs.
- Scalar registers at per-lane joins (2026-11-27). The console runs scalar instructions for the whole wave even in a
  block only some lanes are in, so after `if (some lanes) { s82 = ... }` every lane sees the new value whenever any
  lane went in. A per-lane join, ours and VIctory's DXIL phis alike, gives the lanes that skipped the old value. A
  census found such joins (different scalar values on the forward edges, the value read afterwards, the branch not
  on SCC or on a compare of scalars) in about 1,100 FSPX programs. Many are the compiler rematerialising one constant
  load, equal in practice but not provably so. They now get the console's semantics: each lane records the block it
  ran last, and at the join every lane takes the value along the latest predecessor in code order that any lane came
  through (`emit/joins.rs`, `console_merge`). Loop headers' back edges are left alone: lanes come back together, at
  the same count. In the block-number form lanes reach a join together only when the same pass takes them there.
  VIctory's own check (`dead_on_edge`, "a join of mismatched values") is about the kinds of the joined values (SCC
  against SGPR data, masks against data, missing values); those cases are masks for us, made by the Bools.
- M3, 2026-11-27 (RX 6750 XT, RADV Mesa 26.2.7):
  - GPU tests: `BOOTYTRAP_TRANSLATOR=rust runtime/test/shaders/build.py` replaces each compute test's module with
    the Rust translator's where it translates one (92 of 112; the rest keep the Python's). `check.py`: 103 of 104
    compute tests pass. The one left, `cs_w64x_branch` cases A and B, puts VCC in one lane and branches on it with
    `s_cbranch_vccnz`: the console's wave branches as a whole, VIctory's per-lane form sends only that lane (its
    stated assumption, structure.rs: compiled code tests a mask only where each lane can decide alone). The Python
    output passes all 104.
  - `vk_store_test` now requests the wave size the index records (`VKC_SUBGROUP_SIZE`, passed by `check.py`), as
    `vk_compute_test` and the runtime's PSOs do: a wave32 test ran 64 wide on RADV.
  - Fixes the tests found: an opaque mask whose high dword is written by a later instruction (separate `s_mov` of
    the EXEC halves) now takes it; `v_readfirstlane` with EXEC = 0 reads lane 0; tbuffer loads use the identity
    selectors of their own format, not the V#'s DST_SEL.
  - `spirv-val`: all 2,539 FSPX modules.
  - Compile time, the 8 of h34's 10 slowest FSPX pipelines that translate (each alone, 3 runs, shader cache off,
    native `vk_pipeline_check`): 9.81 s against 17.10 s for the Python output (median of 3 each), every one 0.50 to
    0.61 of the Python's. `f01d477f`, 9.5 s in the game: 5.9 s against 9.6 s.
  - What that took: guards, branch conditions and mask operands are read from the mask data (the lane's EXEC, VCC
    or mask register bit) at run time, not as VIctory's Bools over atoms. A guard deep in nested ifs is a formula over
    every enclosing condition's atom, each kept alive as a lane mask (an SGPR pair in wave64) where the console keeps
    one EXEC: `f01d477f` had 3,900 such variables, 46,856 SGPR spills and compiled in 16.1 s; now 498 variables,
    3,180 spills, 5.9 s. The Bools stay for every static decision (structuring, pruning, joins) and for whole-wave
    section masks.
  - Not measured yet: the 2 slow pipelines (`b04d38ea`, `4313990a`), translated in console mode since 2026-11-27.
  - 2026-11-27: FSPX 2,705 of 2,705 (one more than the Python's 2,704: the `s_sethalt` program), game compute 2,560
    of 2,568, all spirv-val clean; all 112 compute GPU tests on the Rust modules, 103 of 104 passing (per-lane
    `cs_w64x_branch`; console mode passes all 104). `cargo test` has its own fixtures and SPIR-V interpreter
    (`rdna2spirv/tests`). 64-bit image atomics (dmask 0x3), done on the low dword by the Python, are 64-bit since the same day: an R64ui
    view at set 0 binding 26 (`Int64ImageEXT`), which the runtime binds for 2D R32G32_UINT UAVs (mutable with
    R64_UINT) on devices with VK_EXT_shader_image_atomic_int64; GPU test `cs_imgatomic64`.
  - Game run h39 (2026-11-27): the Python's `spirv` folder hardlinked to `spirv-rust` with the 2,539 Rust FSPX
    modules linked in (`fspx/rust_modules.txt`), the Python's index entries unchanged (every Rust module reading
    `code_base` has `uses_code_base`). It stopped at the black screen right after loading (frame 1941, a label
    hold), as h34-h37 did, so it never went in-game: 1 FSPX compile over 2 s against 7 in h36/h37 says nothing, as
    the pipelines that stalled there may never have been created. Not a measurement of the stalls.
- M4, graphics stages (2026-11-27). Every game program translates and passes `spirv-val`: PS 12,101, MS 9,282, VS
  2,236, GS 195 (censuses 26 s, 16 s, 7 s, 5 s on 12 threads; `rdna2spirv2 <listings> --stage <s> --emit <dir>`).
  GPU tests: `scripts/run_gpu_tests.py` and `build.py` take the switch (`BOOTYTRAP_TRANSLATOR=rust`) for every stage;
  all 246 test modules are the Rust translator's and 223 of 240 pass, against 222 with the Python's (the Rust
  translator fails only `cs_w64x_branch`; the Python fails `cs_imgatomic64`, which it refuses, and
  `ms_wave_info_s3`). The interface names and locations are the Python's, so its index entries stay valid.
  - Pixel (`emit/pixel.rs`): v0-v1 the barycentrics (BaryCoordKHR .y/.z where read raw), then the SV_Position
    components ISG1 reads, then front face; `in_attrN` per FSSM table position, Flat unless read by p1/p2.
    `v_interp_p1/p2_f32` of the hardware pair both write the interpolated attribute. An attribute read through an f16
    form, a p10/p20 mov, both ways, or with a computed i/j is a PerVertexKHR input: p1 = P0 + I(P1 - P0), p2 = D +
    J(P2 - P0) with the registers' I and J, as the hardware computes them. VOP3 interp forms (clamp, omod) were
    added to VIctory's decoder (`UPSTREAM.md`). Exports: `mrtK` the K-th SV_Target, `mrtz` x the depth; a pixel is
    written when its lane was in EXEC at the last `vm` and color export (the Python's rule), a lane with no export
    at all is killed (VIctory's); VIctory's discards become `OpDemoteToHelperInvocation`, which needs a Vulkan 1.3
    device (the runtime requires one since 81567b5ba). Implicit-LOD samples (Grad from derivatives taken before the
    per-format branch for typed 2D), `_cl`/`_d`/`_o`, `image_get_lod`, POPS as a fragment-shader interlock.
  - A wave32 graphics program may run in either half of a 64-wide subgroup (RADV can't require a fragment size):
    lanes, ballots, shuffles and broadcasts map into the wave's half, reductions are 32-lane clustered, scans are
    refused there.
  - Vertex (`emit/vertex.rs`): v0/v3 the zero-based vertex and instance ids, v(4 + 4r + c) the fetch program's
    input r (`vin{r}`), `s_swappc_b64` a no-op; `out_pos`, `out_param{n}`, clip/cull distances and the misc
    vector's layer and viewport (`pos_export_layout`).
  - Geometry (`emit/geometry.rs`): the Python's LDS-ring model (inputs at dword 64 i, a staged output slot per
    emit, `GS_OP_EMIT`/`CUT`).
  - Mesh (`emit/mesh.rs`): PSV0 limits, v5 and s3 from the group and local index, exports staged per invocation
    and written after `OpSetMeshOutputsEXT` with the GS_ALLOC_REQ counts, the culled flag on either side of a
    branch (SHADER-575).
  - Not compiled or run in game yet; the index entries are still the Python's (M6).

## Translator switches dropped with the Python translator (2026-11-27)

Only `--wave64-emulate` is ported to Rust (see below): it decides whether the game's wave64 compute and mesh shaders
can run on 32-wide subgroups at all (NVIDIA, Intel). `--fma glsl|khr|exact` is ported. The rest were workarounds for
devices the runtime no longer targets: it requires Vulkan 1.3 with `shaderDemoteToHelperInvocation`, and MoltenVK
gives way to KosmicKrisp (Vulkan 1.4). The Rust translator never had them and they go with `tools/rdna2spirv.py`; they are removed from
`make_game.py` (arguments, GPU probes,
`translator_flags.txt` is now always empty and a folder that recorded flags is translated again),
`runtime/test/shaders/build.py`, `check.py`, `scripts/run_gpu_tests.py`, the CI workflow and the tests.

| Switch | What it did | For |
|---|---|---|
| `--bary-fallback` | raw barycentrics from an interpolated input fed by a pass-through GS (`tools/bary_fallback_gs.py`) | no `VK_KHR_fragment_shader_barycentric` (NVIDIA Pascal) |
| `--texel-offset-fallback` | `image_sample*_o`'s run-time offset folded into the coordinate | no `VK_KHR_maintenance8` (Pascal) |
| `--f16-interp-fallback` | f16 interpolants exported decoded to f32, read as ordinary inputs | no `PerVertexKHR` (MoltenVK) |
| `--pc-tail-ubo` | s0..s31 in 128 push-constant bytes, heap and code base in a set-1 uniform block | `maxPushConstantsSize` < 144 |
| `--mesh-compute` | mesh shaders as compute writing a buffer, drawn by a generated VS (`tools/mesh_compute_vs.py`) | no `VK_EXT_mesh_shader`; also RDNA1 on the AMD Windows driver, where native mesh modules can't run |
| `--no-float-controls` | no `SignedZeroInfNanPreserve`/`DenormPreserve` execution modes | drivers without those float controls |

Such a device now fails pipeline creation or skips the shader instead. Left in the runtime, inert without the
metadata: the readers of `f16_halves`, `bary_fallback_input`, `pc_tail` and `mesh_compute` index fields and the test
harness paths behind `VKH_GS`, `VKH_MESH_COMPUTE` and `vk_pc_tail.h`.

## --wave64-emulate in Rust (2026-11-27)

`rdna2spirv/src/emit/emulate.rs`. A wave64 compute or mesh program is translated with no subgroup operation, exact on
any subgroup size, the way the Python did it (`Gen.x_round`), without its planner (`wave64_emulate_opt.py`).
- The program runs in console form (control flow from the mask data, every vector instruction predicated on EXEC)
  as a flat switch over *parts* of its blocks, inside a round loop that every invocation of the group takes together,
  with one workgroup barrier per round. Block b's first part is numbered b, the rest from the block count up.
- A cross-lane operation (ballot, shuffle, broadcast, readlane, readfirstlane, DPP, permlane, ds_swizzle/bpermute,
  ds_append) is an exchange through `x_buf` in workgroup memory. Its pass sends, a store or an atomic OR of the lane's
  bit, and ends the part. After the barrier the next part replays the instruction, which reads what was sent. The rest
  of the sending pass is emitted under a never-taken branch, so the lowering code needs no change. An instruction with
  several exchanges keeps the earlier ones' results in Function variables.
- Two rules make the replay exact, and a program that breaks them is refused by name:
  - no write before an exchange in the same instruction (`write_mask_after` ballots the carry of `v_add_co*` and
    `v_mad_*64` before their results);
  - no exchange inside a selection.
  An instruction's own effect that must happen once (`ds_append`'s atomic) is skipped on replay (`emu_replaying`).
- A ballot of mask data (the EXEC guard) or of a constant needs no exchange: it is the mask's existing lanes.
- `s_barrier` makes the wave wait from the next round until every running invocation waits; ended waves don't count.
- `x_buf` holds `data[2][waves*64]` by round parity, then `masks[3][waves][2]`, `live[3]` and `arrive[3]` by round
  mod 3 (a slot is reset two rounds after it is written).
- The index entry has `wave64_exchange: "workgroup"`, `subgroup_size: null`, `wave64_emulated: true`,
  `control_flow: "emulated wave64 rounds"`, and `lds_bytes` including `x_buf`.

Coverage: with the switch, all 26,503 game programs (2,689 wave64 compute and 9,282 mesh among them) and all 2,713
FSPX programs translate and pass spirv-val. A program of more than 8,192 parts dispatches through a switch on
`pc >> 13` around one inner switch per group (spirv-val takes 16,383 cases at most; two game programs have 21k parts).
On the RX 6750 XT with pipelines pinned to 32-wide subgroups (`VKC_SUBGROUP_SIZE=32`, `VKH_SUBGROUP_SIZE=32`), the
GPU suite passes 224/240 with the switch (16 skipped, run by other harnesses), as it does without it. It is a correctness fallback:
a barrier per exchange round, about one per compare, as the Python's without its planner. Coalescing independent
exchanges into one round is the lever when it is too slow.

## The parity port (superseded 2026-11-26, removed 2026-11-27)

Removed 2026-11-27 (git history keeps it): `src/codegen/`, `src/ir.rs`, `src/prelude.rs`, `src/shader_meta.rs`,
`src/pystr.rs`, `src/lane_masks.rs`, `src/synth.rs` and the `rdna2spirv` binary (`src/main.rs`). The index metadata
they produced comes from `src/meta.rs`, an SGPR dataflow over VIctory's decoded program (no second listing parse);
the sidecar readers moved to `src/sidecar.rs`. Against the old output: identical on the game corpus but for 3 extra
descriptor strides; on FSPX the 8 programs the old parser refused get fields, and the rest differ where the new pass
sees more (VCC used as a spill slot, the decoded register effects instead of operand positions): larger table extents,
extra literal samplers, and `ptr64_lo` for waterfall pointers whose high dword is a carry. The table below and the
phases are the history of that port.

Status at the time: in progress. Ported and identical to the Python (2026-11-24/25):

| Stage | Python | Rust | Checked on |
|---|---|---|---|
| SPIR-V assembler | `spirv_asm.py` + tables | `src/spirv/` | 800 corpus modules, 20,079 literal edge cases |
| Disassembly → IR | `shader_ir.py` | `src/ir.rs` | all 26,503 game + 29 FSPX listings (`ir`) |
| FSSM readers | `fssm_header.py` (the parts the translator reads) | `src/fssm.rs` | through the prelude |
| `translate()` up to `Gen` | `rdna2spirv.py` | `src/prelude.rs` | all 26,503 + 29 listings (`prelude`) |
| `lane_masks` | `lane_masks.py` | `src/lane_masks.rs` | all 26,503 listings as one block each (`masks`) |
| Basic blocks, `cfg_structure` | `rdna2spirv.py`, `cfg_structure.py` | `src/prelude.rs`, `src/cfg_structure.rs` | all 26,503 (`cfg`) |
| `Gen` foundation, `assemble` + finishing passes, CS set-up, straight-line `translate()` | `rdna2spirv.py` | `src/codegen/` | 4,608 synthetic no-op CS programs (`module`, phase 1) |
| Stage set-up (PS/VS/GS/MS/CS), DXBC readers | `rdna2spirv.py` | `src/codegen/{translate,setup}.rs`, `src/dxbc.rs` | all 26,503 + 29 contexts with an empty body (`ctx`) |
| `shader_meta` | `shader_meta.py` | `src/shader_meta.rs` | all 26,503 + 29 (`meta`) |

Parked 2026-11-25 (user: fix the remaining shader failures in Python first, then the R* logo). Phase 3 state:
`src/codegen/insn.rs` has all 190 `_insn` conditions in chain order (`branch()`); 17 bodies are ported (B1, B8-B12,
B144/B145/B154/B155 compares without f16/f64, B169-B172, B181, B182, B188). On `rdna2spirv synth ... --per-form 3`
(12,999 programs) 6,408 are identical, 6,224 Python-accepted ones are still "not ported", 0 failures. Largest
remaining: v_fma_mix (B132), images (B19/B33), v_mad/v_mac (B134), v_mul_legacy (B114), SDWA/DPP, scalar memory
(B119), buffer loads (B63). Fixes made to the Python meanwhile must be ported too (the synth/corpus parity shows them).

Next (when resumed): phase 3, the `_insn` chain in chain order (its families are interleaved and the first match wins), chunk by
chunk, each checked on `rdna2spirv synth <disasm> <out> [--per-form N]` programs with `compare.sh module`.

Phase 1 notes: the generator lives in `src/codegen/` (`gen` is a reserved word in Rust 2024). `assemble` still
refuses, as not ported, the barrier rounds (phase 4) and the buffer-format tables (`uses_fmt_size`, typed store views,
int fetch, d16 images: families 5 and 7, with `GFX10_FORMATS`); `s_setreg*`, `s_round_mode` and `s_denorm_mode` go
with family 1. `module` parity compares the SHA-256 of the module text; the `.spv` follows from the assembler's own
parity, and a sample is run through spirv-as + spirv-val. `parity/synth_noop.py <out>` writes the phase 1 programs.

Scope first: the configuration the build uses (`shards.json`: `wave64_emulate: false`, no fallback flags,
`STRUCTURED` on, `--opt` off). `--wave64-emulate` (`wave64_emulate_opt.py`, the generator's `x_*` methods), the
fallback flags (`--bary-fallback`, `--f16-interp-fallback`, `--no-float-controls`, `--pc-tail-ubo`), `--dispatch-loop`
and `--opt` come after parity on that configuration; until then the Rust side refuses them as not ported.

Checks: `rdna2spirv/parity/compare.sh <ir|prelude|masks|cfg|module|ctx|meta> <dir of .s> [scratch]` runs `rdna2spirv <what>-digest` and the
Python reference (`parity/py_<what>_digest.py`, which runs the tools' own code) and prints how many programs
differ. The Python scripts there live only as long as the port does.

The RDNA2 → SPIR-V translator (`tools/rdna2spirv.py` and the modules it imports, 27,264 lines of Python) moves to
a Rust crate, `rdna2spirv/`, with two faces:

- a **CLI** that replaces `python3 -I tools/rdna2spirv.py` in `make_game.py`, with the same arguments, output layout
  (`<name>.spv`, `index.json`, shards) and messages;
- a **C ABI** (`staticlib`, one `extern "C"` entry point plus a header) the runtime can link, so a program that is not
  in the corpus can be translated in-process later.

Proven (job scratch, 2026-11-24): `cargo build --target x86_64-pc-windows-msvc` builds a `staticlib` that clang-cl
links (`/MD`, with `ws2_32 ntdll userenv bcrypt advapi32`) into a PE that runs under Proton 11.

## What is ported

| Python | Lines | Role |
|---|---:|---|
| `rdna2spirv.py` | 18,287 | the translator: parse the disassembly, emit SPIR-V assembly, assemble, validate, index |
| `wave64_emulate_opt.py`, `wave64_halves.py` | 3,569 | wave64 programs on 32-wide subgroups |
| `spirv_asm.py`, `spirv_asm_tables.py` | 1,679 | the SPIR-V assembler (`--assembler python`) |
| `spirv_opt.py` | 1,147 | module clean-up passes |
| `shader_meta.py` | 758 | index metadata (keys, bindings, capabilities) |
| `fssm_header.py` | 406 | FSSM header fields (dispatch state, interfaces) |
| `cfg_structure.py`, `lane_masks.py`, `shader_ir.py`, `spirv_stubs.py`, `report_paths.py`, `replace_retry.py` | 1,418 | structuring, lane-mask analysis, the IR, stubs, helpers |

Inputs stay as they are: the `llvm-mc` disassembly text the unpack tools write. `spirv-val` stays the validator. An
own RDNA2 decoder (`tools/rdna2_decode.py` exists) is a later step, needed only for in-process translation.

## How it is checked

The port is exact, not "equivalent": for every program the Rust CLI must write **byte-identical** output to the
Python translator at the commit it was ported from: the SPIR-V assembly text, the `.spv` binary and the program's
index entry. The CLI has a `compare` subcommand that runs both over a corpus and reports the first difference per
program; nothing counts as ported until it is clean on the whole corpus: the game's 26,503 programs, the 2,713 FSPX
programs and the executable's embedded containers. Known Python bugs are fixed in Python first (or recorded as
deliberate differences), so parity is never weakened to hide them.

## Facts that shape the plan (from the survey)

- **Production configuration** (`shards.json`, `translator_flags.txt`, `make_game.py`): `--shard i/6 --no-asm`, every
  other flag default: no `--wave64-emulate`, no fallback flags, structured CFG, `spirv-as` assembles, `spirv-val`
  validates, `--wave64-graphics warn` (so `wave64_halves` runs for wave64 VS/PS/GS).
- **Instruction coverage is all-or-nothing**: 390 distinct instructions in the corpus; 280 must be ported before 50%
  of programs can be translated whole, 345 for 90%, 390 for 100%. Porting "common ops first, compare whole programs"
  gives almost nothing to compare until `_insn` is nearly done.
- **`_insn` is one ordered `if/elif` chain** (~200 branches, first match wins, guards on stage/wave size), 4,889 lines,
  delegating to ~260 `Gen` methods (images 450+300+138, buffers 352+224+197, LDS 345, DPP 256, scalar loads 200,
  exports 149, compares 142+138, …). The Rust dispatch keeps the branch order exactly.
- **Order-sensitive Python behaviour** to reproduce: dict insertion order (`consts`, `reg_ptrs`, `inputs`, `outputs`
  decide declaration order) → `IndexMap`; any unsorted iteration of a `set` that reaches output must be checked when
  ported (so far none did); per-instruction keys use positions instead of `id(ins)`.
- **What is left** (production scope): generator spine (`Gen` state/helpers, stage set-up, `assemble`, dedupe,
  branching emission) ~5,000; `_insn` + families ~13,000; `shader_meta` 758; `wave64_halves` 1,757; `spirv_opt`
  only with `--opt` (off); `spirv_stubs` 316; CLI/shards/index/merge ~700. Out of the first scope: `--wave64-emulate`
  (`wave64_emulate_opt.py` 1,812 + `x_*` paths), fallback flags, `--dispatch-loop`, `--mesh-compute`, `--opt`.

## How the generator gets checked early: synthetic one-instruction programs

Whole programs can't be compared until ~300 instructions are ported, so the families are checked on **synthetic
programs built from the corpus**: for each distinct instruction form in the corpus (op + operand kinds/modifiers,
up to N samples each), a listing with just that instruction and `s_endpgm`, run in a fixed **CS context** (a synthetic
FSSM sidecar with the wave flag, RSRC2 with 32 user SGPRs and full LDS; no header code range, so no encoding check).
Python translates each; whatever it accepts, Rust must emit byte-identically (`.spvasm` text and `.spv`). That covers
every stage-independent instruction from the first family on, on real operand shapes. Stage-specific instructions
(`exp`, `v_interp_*`, GS/MS `s_sendmsg`, PS kill/discard) are checked at whole-program level in phase 5.

A new subcommand `rdna2spirv synth <disasm> <out> --per-form N` writes these programs (one batch folder per sample
round, names unique, `index.json` stage = cs). Python harness: `parity/py_module_digest.py` runs `translate()` +
`assemble_spirv` (spirv-as) per listing and prints name, SHA-256 of the `.spvasm`, SHA-256 of the `.spv` (or the
refusal); `rdna2spirv module-digest` prints the same from Rust. `compare.sh module <dir>` diffs them, with progress.

## Phases

Each phase ends with its check at 0 differences and a commit; no phase starts before the previous one's check is
clean. Long runs print progress (see memory: plan-before-runs).

### Phase 1 — generator foundation + `assemble` (first modules)
- `src/codegen/mod.rs`: `Gen` struct (all ~150 fields of `Gen.__init__`, typed; `IndexMap` where Python dicts feed
  output order), `tmp`, `cu`, `emit` (with its wave32 `%vcc` side effect), `reg_ptr`/register load-store helpers,
  `active_b`, the `insns` driver (active runs, `lane_local`, `check_lane_local`), `insn` (SDWA wrapping),
  `park_masks` (reuse `src/lane_masks.rs`), `fit_shared_memory`, `may_write_exec`.
- `src/codegen/assemble.rs`: `assemble(gen)` (`rdna2spirv.py:14590-15616`) for the production configuration; emulate,
  mesh-compute and fallback branches return `Unsupported("not ported: …")`. Plus `dedupe_types`,
  `insert_late_constants`, `no_contraction`, `split_big_switch`.
- `_insn` skeleton: the full branch order with every branch body `Unsupported("not ported: <op>")`, then the trivial
  ops (`NOOPS`, `s_waitcnt`, `s_endpgm`, `s_nop`, `s_setreg*`, `s_round_mode`, `s_denorm_mode`).
- Check: synthetic CS programs with only no-op instructions + `s_endpgm`, wave32 and wave64: module parity.

### Phase 2 — stage set-up, `shader_meta`, all contexts
- Port `translate()`'s stage set-up: CS (dispatch state, LDS sizing), PS (system VGPR layout, `read_before_write_vgprs`,
  `interp_copy_sources`, `interp_ij_analysis`, FSSM pixel inputs, `check_read_methods`, MRT targets), VS (fetch
  mapping, `pos_export_layout`, vertex inputs), GS (signatures, emit count), MS (`mesh_psv`), `exec_changes_after_vm`,
  `needs_barrier_rounds`, and `shader_meta.collect` (`src/shader_meta.rs`).
- Check: (a) `meta-digest`: `shader_meta.collect` per corpus program, 0 differences; (b) module parity of every corpus
  program's **context with an empty body** (its sidecars, its stage set-up, `s_endpgm` only): validates the interface
  and declarations `assemble` writes for all 26,503 real contexts.

### Phase 3 — `_insn` families, in the chain's order, checked on synthetic programs
Port branch bodies family by family, with their `Gen` methods; after each family, the synthetic check for its forms:
1. scalar ALU, moves, `s_cselect`/`s_cmov`, bit ops, `s_bfe`/`s_bfm`, `s_lshl*_add`, `s_getpc`, `s_memtime`
2. lane-mask and EXEC ops: `v_cmp*` (`compare`, `cmp_class*`), `*_saveexec`, `*_wrexec`, `s_*_b64` logic,
   `s_bcnt`, `s_ff*`, `s_flbit`, `v_mbcnt`, `v_readlane`/`writelane`/`readfirstlane`, `s_wqm`, quadmask/bitreplicate
3. VALU f32 (`F1`/`F2`, fma/mad, legacy, div/frexp/ldexp, cvt), integer VALU (`U2`/`S2`, shifts, bfe/bfi, mad, sad,
   dot4), `v_cndmask`, `v_perm`, align
4. scalar memory: `scalar_load` (`s_load*`, `s_buffer_load*`) and the descriptor lookup function
5. buffer/tbuffer/global loads, stores, atomics, formats (`buffer_address`, `buffer_load_format`, `decode_format`,
   `format_*_call` functions)
6. LDS (`lds_op`, `ds_permute`/`bpermute`/`swizzle`), `s_barrier`
7. images (`image_op`, `image_misc`, `image_store`, `image_read_typed`, gather, atomics, `image_bvh`)
8. 16-bit and packed (`f16_*`, `v_pk_*`, `v_fma_mix*`, `cvt_pk*`), f64 (`*_f64`, `compare_f64*`)
9. DPP/SDWA/permlane, `v_movrel*`, `s_movrels`, remaining rare ops
- Check per family: synthetic programs of that family's forms (Python-accepted ones), 0 differences. A failing form
  is fixed before the next family.

### Phase 4 — branching emission
- The structured path (`cfg_structure.structure` tree → loops/guards with `%pc`), the folded-region code, branch
  conditions (`branch_condition`), the dispatch-loop fallback for trees past `--max-structured-depth`, the
  straight-line path's tail, `wave64_halves.analyse` (`src/wave64_halves.rs`) and `halves_analysis`.
- Check: whole-program module parity on the corpus programs that are fully covered (all their ops ported), growing
  to the whole corpus.

### Phase 5 — whole corpus
- Stage-specific instructions (`export`, `ms_export`, `attribute`/interp, GS emit, PS kill) in real contexts.
- Check: `compare.sh module` on all 26,503 + 29 FSPX programs: identical `.spvasm` and `.spv` for every program
  Python translates, the same refusal message for every program it refuses. Iterate to 0.

### Phase 6 — driver, index, build switch, C ABI
- CLI as `rdna2spirv.py`'s (`src`, `--out`, `--shard i/n`, `--limit`, `--no-asm`, `--merge`, `--no-validate`, the
  defaults of the other flags; unported modes refused clearly), `shader_meta`/`write_index`, `index.part*.json`,
  shard markers and `merge_shard_parts`, stubs (`spirv_stubs.py`), `spirv-val` invocation, in-process assembly
  (Rust assembler; checked against spirv-as by the module parity), parallelism inside one process.
- `make_game.py`: `--translator rust|python` (default python until the check below passes, then rust).
- C ABI: `rdna2spirv_translate(listing bytes, sidecars, options) → status + SPIR-V + index JSON`, header
  `rdna2spirv/rdna2spirv.h` in `runtime/xma_decoder`'s style (status codes, PANIC, catch_unwind).
- Check: a full `make_game.py` shaders stage with `--translator rust` produces an `index.json` and every `.spv`
  byte-identical to the Python build (the 6-shard run), and its wall time is recorded.

### Phase 7 — optional modes (user decision, 2026-11-25: port after production)
`--wave64-emulate`, fallback flags, `--dispatch-loop`, `--mesh-compute`, `--opt`, `--texel-offset-fallback`,
`--fma`, `--shader-clock`: each ported after phase 6, checked with the same module parity on the corpus run with
that flag. Until then the Rust translator refuses them with a clear "not ported" message.

### Rust-only work after parity (not part of these checks)
Python stops being the reference; Rust-only work: the 276 refused FSPX programs (TG_SIZE SGPR, vcc as s_load
operand, ds_append, bitreplicate/flbit on lane masks, undecodable words), the embedded `PS_ClearMulti*` shaders,
then optimization of the translator and its output, checked by spirv-val, the semantic tests and the game.

## After parity

Once the whole corpus matches and `make_game.py` uses the crate, the Python stops being the reference: output no
longer has to match it, only be correct. From then on the translator and the SPIR-V it writes can be optimized freely
(fewer instructions and registers through memory, better control flow, faster translation), checked by `spirv-val`,
the semantic tests and the game itself instead of by byte comparison. Until then nothing is "improved" in the port:
a change that alters output is a parity failure, however good it is.

## To optimize later: console mode (2026-11-27)

A program with a whole-wave section VIctory's simulation can't express (`wave-section:unsimulated`, 82 FSPX
programs, among them the slow `b04d38ea` and `4313990a`) is translated in console mode (`emit::translate_built`,
`Lower::console`). Every invocation takes the console wave's blocks in code order, branches as the wave does
(`wave_branch`: execz, vccz, scc over the whole mask) and predicates vector instructions on the EXEC data, so the
sections run as written. That is the Python translator's model, with its cost: predicated code, so likely slower
compiles and more GPU work than the per-lane form. Measure those programs (compile time, `vk_pipeline_check`) and
narrow console mode to the region that needs it: from the per-lane branch before the section to where the lanes
rejoin, the rest of the program per lane. The cause is structural, not the simulator alone: after a per-lane branch
only some invocations are present, and a section reads lanes that went elsewhere.

Measured 2026-11-27 (`vk_pipeline_check`, shader cache off, 3 compiles each, RX 6750 XT): `4313990a` 5.24-5.76 s
against the Python's 3.91-4.20 s, `b04d38ea` 5.51-6.17 s against 4.51-5.45 s; the modules are 4.1 / 4.5 MB against
2.3 / 2.6 MB. Console mode is 20-35% slower than the Python here: the region-only form is what these need.

Done 2026-11-27: console mode covers only the region around each section that not every lane reaches (from the
nearest dominator every lane reaches to a post-dominator past the section, widened until single entry and exit),
blocks every lane reaches keep VIctory's guards, and a lane's mask bit is computed once per mask value
(`Lower::bit_cache`). Also fixed: a console block's branch was taken from VIctory's per-lane exit first. Same
measurement: `4313990a` 4.10-4.24 s (Python 3.91-4.20), `b04d38ea` 4.93-5.20 s (Python 4.51-5.45); modules 2.8 / 3.1
MB. Their regions are still 648 of 657 and 697 of 708 blocks: their sections are spread through the program. The
8-pipeline sample is 0.51-0.71 s each against the Python's 0.90-1.25 (f01d477f 6.6-6.9 s against 9.6; it was 5.9 s
before the v_mad/v_mac denormal flush).

## Translation profile (2026-11-27)

`samply record` of the census (release + debuginfo, 12 threads): FSPX 2,705 programs in 128 s, game compute 2,568 in
135 s. Inclusive, FSPX / game:
- VIctory's structuring (`structure_as`) 45 / 53%, nearly all of it the Bools BDD: `Bools::ite` 43 / 52%, `Bools::mk`
  27 / 33% (22 / 30% self), its unique and memo hash maps about 10% self.
- Listing parsing (`front::load`) 29 / 23%: `ir::parse_text` 26 / 20%, `fancy_regex` 15 / 12%, `prelude` 15 / 12%,
  although the code bytes come from the blob.
- Our structurizer 13%: `violations`, `dominators`, `rpo`.
- Emission (`compute_module`) 4 / 3%.
Targets: the BDD's tables (hasher, layout; a vendored change, UPSTREAM.md), the listing parser (no regex, or only
what the blob doesn't give), the structurizer's per-node recomputation.

Done the same day, outputs byte-identical (every module hash compared):
- VIctory's BDD: a direct-mapped `ite` table (the map cleared itself when full) and a node-free `implies`.
- `src/listing.rs`: the Rust pipeline reads listings with string scanning, no regex, and `front::load` no longer runs
  the parity port's `prelude` (a second full parse) for the stage and wave size.
- FSPX census 110.5 s -> 44.1 s, game compute 118.9 s -> 53.6 s (12 threads). FSPX now 2,713 of 2,713: the 8
  `amd_fidelityfx_upscaler_xbox_*` shaders the prelude refused ("fall-through into undecodable words") use
  `v_dot4_i32_i8`, which llvm-mc decodes for no desktop target; the code comes from the blob, so they translate.

Later the same day (87ea26eb2, 169c078b9 and the parity-port removal), outputs checked as above: the structurizer
computes its dominator trees once instead of per branch and checks violations from dominator-tree ranges, the
metadata pass runs on the decoded program, and spirv-val stays the largest remaining cost (54% of a validated run).
FSPX without validation 74 s -> 32.5 s, game set 86 s (12 threads).

## FSPX refusals fixed in the Python (2026-11-25), to port

The 276 FSPX compute programs the title's pipelines failed on (run sp17), and the commits that fixed them in the
Python; all 276 now translate and pass spirv-val:

| Programs | Reason | Fix |
|---:|---|---|
| 91 | `CS thread-group-size SGPR` (RSRC2 TG_SIZE_EN) | `acb0e01b0`: the SGPR after the workgroup ids = wave index << 6 \| waves per group |
| 79 | `s_load_dwordx4` / `x8` with `vcc` as the pointer | `4d58a23bd`: VCC is an SGPR pair in wave32 |
| 28 | `ds_append` | `63282162c`: one wave-level LDS atomic, result shuffled from the first active lane |
| 26 + 3 | `s_bitreplicate_b64_b32` into EXEC, `s_flbit_i32_b64` of a mask | `4e0bf8158`: constant mask, the wave's real bits |
| 46 | undecodable words | `078d3b961` (fspx_unpack): 24-byte prologue, gfx1013 decode, code runs to the s_code_end padding |
| 3 | VOPC with DPP / DPP8 (`v_cmp_*_dpp`), which llvm-mc's gfx10 decoder lacks | shader_disasm decodes it; dpp_insn takes a compare when every lane writes |

### RDNA compute profile

The offline translator accepts `--shader-profile portable|rdna`. The default is
`portable`. For a controlled comparison, use separate output directories for
the same input listings. The RDNA profile applies to native-wave compute
modules. It elects one scalar-join source with a subgroup unsigned maximum and
omits scalar reload broadcasts only when reaching-value analysis proves that all
paths carry the same literal or immutable entry value.

`make_game.py --shader-profile rdna` checks that the selected device is RDNA2 on
RADV with compute subgroup arithmetic and native wave32 and wave64. The
`auto` setting selects the portable profile until the validation and cold RADV
timing gates pass. A profile change refreshes translated modules using the
existing shader listings where the input fingerprints match.
