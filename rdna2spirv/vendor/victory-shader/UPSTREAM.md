# victory-shader (vendored)

The shader crate of [VIctory](https://github.com/Marvisak/VIctory) (GPL-3.0-or-later, `LICENSE` here), copied from
`crates/victory-shader` at revision `63bcca4` (2026-11-26). It is a member of rdna2spirv's workspace
(`rdna2spirv/vendor/`), where `../../Cargo.lock` is rdna2spirv's lock file as it is VIctory's in theirs. rdna2spirv
builds on its decoder, SSA IR, EXEC structurisation and register-range bounds (docs/rdna2spirv_rust.md); its DXIL
emitter (`emit/`) is kept as the reference for each instruction's semantics.

Kept as close to upstream as we can, so later upstream revisions can be merged in. Our changes:

- `Cargo.toml`: the workspace-inherited fields and dependency versions written out (VIctory's workspace values at
  `63bcca4`), the workspace lints copied in.
- `src/emit/lower.rs`: three tests' DXIL validation (the Windows-only `emit::validator`) marked `#[cfg(windows)]`, so
  the crate's tests build on Linux.
- `src/emit/wave.rs` and its module: `sections`, `Section`, `Shape`, `Op` and `Sym` public (they were
  `pub(crate)`), for rdna2spirv's lowering of whole-wave sections.
- `src/emit/wave.rs`: `Section` also carries the simulated per-lane and scalar symbols (`lanes`, `uniform`), and
  `simulate` returns those maps (`shapes` is called on them in `sections`), for values whose lanes no single shape
  covers.
- `src/structure.rs` (2026-11-27, speed, results unchanged): the `ite` memo is a direct-mapped computed table of
  `MAX_MEMO` slots (a collision overwrites; the map cleared itself when full and recomputed), and `implies` walks the
  two BDDs for a lane with `a` and not `b` instead of building `a & !b`. The 2,705 FSPX modules are byte-identical;
  rdna2spirv's FSPX census 110.5 s -> 70.6 s.
- `src/gfx10/fields.rs` (2026-11-27, correctness): `image_addr_dwords` keeps an a16 sample's derivatives a dword
  each (they were counted as f16 pairs); without G16 only the coordinates and LOD/clamp are packed (LLVM AMDGPU
  `getAddrSizeMIMGOp`, llvm-mc's gfx1013 operand check).
- `src/gfx10/opcodes.rs`, `src/gfx10/fields.rs` (2026-11-27): the VOP3 forms of `v_interp_p1_f32`, `v_interp_p2_f32`
  and `v_interp_mov_f32` (0x200-0x202, which carry clamp and omod), decoded like the f16 interpolations: source 0
  the attribute, source 1 the i/j VGPR, or for `v_interp_mov_f32` its vertex select as `Operand::Const`.
- `src/gfx10/opcodes.rs` (2026-11-27): VOP3P 0x018 `v_dot8_i32_i4` was missing from the table (gfx1011+, LLVM
  `VOP3PInstructions.td`).
- `src/ir.rs` (2026-11-27): `s_atc_probe` and `s_atc_probe_buffer` (address-translation prefetches) build as no-ops
  instead of being refused.
- `src/ir.rs` (2026-11-27): `s_movrels_b32/b64` build: they read M0 and s0..s107 (the emitter selects SGPR[S0 + M0]);
  the unsupported-op test uses `s_movreld_b32` instead.
- `src/structure.rs` (2026-12-11, correctness): a branch on the SCC of `s_andn2 X, X, exec` (whether a lane outside
  EXEC is still in X) is a uniform condition, the SCC data, instead of the running lane's own bit (always 0), except
  a pixel's discard exit. The lane's bit dropped the console wave's arm (lane_terms), so no lane followed its path
  (GatherVBuffer_WithFar, the test73-76 GPU faults: 42,442 -> 21,493 differing dwords on the test76 dispatch).
