# rdna2spirv in Rust

Status: in progress. Ported and identical to the Python (2026-11-24):

| Stage | Python | Rust | Checked on |
|---|---|---|---|
| SPIR-V assembler | `spirv_asm.py` + tables | `src/spirv/` | 800 corpus modules, 20,079 literal edge cases |
| Disassembly → IR | `shader_ir.py` | `src/ir.rs` | all 26,503 game + 29 FSPX listings (`ir`) |
| FSSM readers | `fssm_header.py` (the parts the translator reads) | `src/fssm.rs` | through the prelude |
| `translate()` up to `Gen` | `rdna2spirv.py` | `src/prelude.rs` | all 26,503 + 29 listings (`prelude`) |

Next: the generator's spine. Straight-line programs first (3,249 of the corpus: `park_masks`, `shader_meta.collect`,
`Gen.insns`, `assemble`), then the branching path (basic blocks, `cfg_structure`, the dispatch loop), then the
instruction families; a program the Rust side cannot translate yet is refused as "not ported", every other one is
compared module for module.

Scope first: the configuration the build uses (`shards.json`: `wave64_emulate: false`, no fallback flags,
`STRUCTURED` on, `--opt` off). `--wave64-emulate` (`wave64_emulate_opt.py`, the generator's `x_*` methods), the
fallback flags (`--bary-fallback`, `--f16-interp-fallback`, `--no-float-controls`, `--pc-tail-ubo`), `--dispatch-loop`
and `--opt` come after parity on that configuration; until then the Rust side refuses them as not ported.

Checks: `rdna2spirv/parity/compare.sh <ir|prelude> <dir of .s> [scratch]` runs `rdna2spirv <what>-digest` and the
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

## Order

1. Crate skeleton: CLI argument parsing identical to the Python's, the C ABI stub, the build in `make_game.py` behind
   a switch. Then the SPIR-V assembler (self-contained: assemble the Python's text, compare binaries).
2. The IR and the disassembly parser (`shader_ir`, the parsing half of `rdna2spirv.py`), `fssm_header`.
3. The generator, instruction family by family, compared on the corpus subsets that use each family.
4. `cfg_structure`, `lane_masks`, the wave64 passes, `spirv_opt`, stubs.
5. `shader_meta` and the index; shards; parallelism.
6. Whole-corpus parity, then `make_game.py` switches to the crate and the Python stays only as the reference.
7. New work happens in Rust only: first the 276 compute programs the title refuses today (below).

## After parity

Once the whole corpus matches and `make_game.py` uses the crate, the Python stops being the reference: output no
longer has to match it, only be correct. From then on the translator and the SPIR-V it writes can be optimized freely
(fewer instructions and registers through memory, better control flow, faster translation), checked by `spirv-val`,
the semantic tests and the game itself instead of by byte comparison. Until then nothing is "improved" in the port:
a change that alters output is a parity failure, however good it is.

## Refusals waiting for the port (2026-11-24)

The 276 FSPX compute programs the title's pipelines fail on (run sp8), translated alone with the Python:

| Programs | Reason |
|---:|---|
| 91 | `CS thread-group-size SGPR`: RSRC2 TG_SIZE_EN; the SGPR after the workgroup ids holds waves per group in [5:0] and the wave's index in [11:6] (Mesa `ac_unpack_param(tg_size, 0, 6)` / `(6, 6)`) |
| 79 | `s_load_dwordx4` / `x8` with `vcc` as an operand |
| 48 | fall-through into words `llvm-mc` does not decode |
| 28 | `ds_append` |
| 26 | `s_bitreplicate_b64_b32` on a lane mask |
| 3 | `s_flbit_i32_b64` of a lane mask |
| 1 | a reachable instruction with a normalized encoding |
