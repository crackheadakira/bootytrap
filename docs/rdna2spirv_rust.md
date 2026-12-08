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
   - The batch library the launcher calls (`rdna2spirv::batch`), and the C ABI for the runtime.

**Checked by behaviour, not bytes.** `spirv-val` on every module; the shader test suite against the Python
translator's results; compile times on a fixed sample of the slowest FSPX programs (repeated, since single
compiles vary by about 25%); then game runs.

**Order.**
1. Compute programs (FSPX first: that is where the compile time goes).
2. Graphics stages (FSSM vertex and pixel shaders).
3. Ray tracing / BVH programs.
4. Full-corpus translation, called by the launcher (done 2026-12-08).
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
  GPU tests: `attic/scripts/run_gpu_tests.py` and `build.py` take the switch (`BOOTYTRAP_TRANSLATOR=rust`) for every stage;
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
gives way to KosmicKrisp (Vulkan 1.4). The Rust translator never had them and they go with `tools/rdna2spirv.py` (archived); they were removed from the build, `runtime/test/shaders/build.py` and `check.py`.

| Switch | What it did | For |
|---|---|---|
| `--bary-fallback` | raw barycentrics from an interpolated input fed by a pass-through GS (`tools/bary_fallback_gs.py` (archived)) | no `VK_KHR_fragment_shader_barycentric` (NVIDIA Pascal) |
| `--texel-offset-fallback` | `image_sample*_o`'s run-time offset folded into the coordinate | no `VK_KHR_maintenance8` (Pascal) |
| `--f16-interp-fallback` | f16 interpolants exported decoded to f32, read as ordinary inputs | no `PerVertexKHR` (MoltenVK) |
| `--pc-tail-ubo` | s0..s31 in 128 push-constant bytes, heap and code base in a set-1 uniform block | `maxPushConstantsSize` < 144 |
| `--mesh-compute` | mesh shaders as compute writing a buffer, drawn by a generated VS (`tools/mesh_compute_vs.py` (archived)) | no `VK_EXT_mesh_shader`; also RDNA1 on the AMD Windows driver, where native mesh modules can't run |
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
