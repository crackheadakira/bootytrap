"""RDNA2 (gfx10) shader listing -> SPIR-V, through the Rust translator (rdna2spirv/src/bin/rdna2spirv2.rs).

The Python translator this file held until 2026-11-27 is gone (docs/rdna2spirv_rust.md). What stays is the interface
the tests and tools use: translate(path) returns the module as spirv-dis text, raises Unsupported for a program the
translator refuses and InvalidSpirv for a module spirv-val rejects; translate.last_gen holds the index entry. A
hand-written listing without encodings, or with made-up ones, is assembled by llvm-mc first.

Flags the callers set: FMA_KHR / FMA_EXACT (--fma), WAVE64_EMULATE (--wave64-emulate).

Command line, forwarded to rdna2spirv2:
    python3 -I rdna2spirv.py <disasm dir> --out DIR [--no-validate] [--limit N] [--fma glsl|khr|exact] [--wave64-emulate]
"""
import json as _json
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(__file__))

WAVE64_EMULATE = False   # --wave64-emulate: wave64 compute/mesh programs exact on any subgroup size
FMA_KHR = False          # --fma khr: OpFmaKHR (VK_KHR_shader_fma)
FMA_EXACT = False        # --fma exact: single-rounded FMA from f32 operations


class Unsupported(Exception):
    pass

# GFX10 buffer format codes (Mesa src/amd/registers/gfx10-rsrc.json, enum GFX10_FORMAT)
with open(os.path.join(os.path.dirname(__file__), "gfx10_formats.json"), encoding="utf-8") as _f:
    GFX10_FORMATS = {int(k): v for k, v in _json.load(_f).items()}

# The typed buffer formats the translator decodes (rdna2spirv/src/emit/format_tables.rs): code -> (bytes, kind,
# channel widths)
FORMATS = {22: (4, "f32", (32,)), 64: (8, "f32", (32, 32)), 74: (12, "f32", (32, 32, 32)),
           77: (16, "f32", (32, 32, 32, 32)), 20: (4, "u32", (32,)), 62: (8, "u32", (32, 32)),
           72: (12, "u32", (32, 32, 32)), 75: (16, "u32", (32, 32, 32, 32)),
           21: (4, "i32", (32,)), 63: (8, "i32", (32, 32)), 73: (12, "i32", (32, 32, 32)),
           76: (16, "i32", (32, 32, 32, 32)), 13: (2, "f16", (16,)), 29: (4, "f16", (16, 16)),
           71: (8, "f16", (16, 16, 16, 16)), 1: (1, "unorm", (8,)), 5: (1, "uint", (8,)), 14: (2, "unorm", (8, 8)),
           56: (4, "unorm", (8, 8, 8, 8)), 57: (4, "snorm", (8, 8, 8, 8)), 60: (4, "uint", (8, 8, 8, 8)),
           7: (2, "unorm", (16,)), 23: (4, "unorm", (16, 16)), 24: (4, "snorm", (16, 16)),
           65: (8, "unorm", (16, 16, 16, 16)), 66: (8, "snorm", (16, 16, 16, 16)),
           44: (4, "unorm", (2, 10, 10, 10)), 50: (4, "unorm", (10, 10, 10, 2)),
           69: (8, "uint", (16, 16, 16, 16)), 27: (4, "uint", (16, 16)),
           2: (1, "snorm", (8,)), 8: (2, "snorm", (16,)), 15: (2, "snorm", (8, 8)),
           # Narrow integer formats, measured natively on gfx1036 (wave32 and wave64): UINT loads zero-extend
           # and stores saturate to the channel; SINT loads sign-extend and stores clamp the 32-bit signed value
           # to [-2^(w-1), 2^(w-1) - 1].
           3: (1, "uscaled", (8,)), 4: (1, "sscaled", (8,)), 5: (1, "uint", (8,)), 6: (1, "sint", (8,)),
           9: (2, "uscaled", (16,)), 10: (2, "sscaled", (16,)), 11: (2, "uint", (16,)), 12: (2, "sint", (16,)),
           16: (2, "uscaled", (8, 8)), 17: (2, "sscaled", (8, 8)), 18: (2, "uint", (8, 8)),
           19: (2, "sint", (8, 8)), 25: (4, "uscaled", (16, 16)), 26: (4, "sscaled", (16, 16)),
           28: (4, "sint", (16, 16)), 36: (4, "ufloat", (11, 11, 10)), 43: (4, "ufloat", (10, 11, 11)),
           45: (4, "snorm", (2, 10, 10, 10)), 46: (4, "uscaled", (2, 10, 10, 10)),
           47: (4, "sscaled", (2, 10, 10, 10)), 48: (4, "uint", (2, 10, 10, 10)), 49: (4, "sint", (2, 10, 10, 10)),
           51: (4, "snorm", (10, 10, 10, 2)), 52: (4, "uscaled", (10, 10, 10, 2)),
           53: (4, "sscaled", (10, 10, 10, 2)), 54: (4, "uint", (10, 10, 10, 2)), 55: (4, "sint", (10, 10, 10, 2)),
           58: (4, "uscaled", (8, 8, 8, 8)), 59: (4, "sscaled", (8, 8, 8, 8)), 61: (4, "sint", (8, 8, 8, 8)),
           67: (8, "uscaled", (16, 16, 16, 16)), 68: (8, "sscaled", (16, 16, 16, 16)),
           70: (8, "sint", (16, 16, 16, 16)),
           # 10_11_11 (x 11 bits, y 11, z 10) and 11_11_10 (x 10, y 11, z 11) with the other numeric formats: GFX11 has none
           # of them, a real RDNA2 (gfx1036, @AwkGrep256, #2022) validated the layout and conversions of all twelve.
           30: (4, "unorm", (11, 11, 10)), 31: (4, "snorm", (11, 11, 10)), 32: (4, "uscaled", (11, 11, 10)),
           33: (4, "sscaled", (11, 11, 10)), 34: (4, "uint", (11, 11, 10)), 35: (4, "sint", (11, 11, 10)),
           37: (4, "unorm", (10, 11, 11)), 38: (4, "snorm", (10, 11, 11)), 39: (4, "uscaled", (10, 11, 11)),
           40: (4, "sscaled", (10, 11, 11)), 41: (4, "uint", (10, 11, 11)), 42: (4, "sint", (10, 11, 11))}



class Gen:
    """What tools still read off the old generator: its format table."""
    FORMATS = FORMATS



def rust_translator():
    """RDNA2SPIRV2, or the release build of rdna2spirv2."""
    return os.environ.get("RDNA2SPIRV2") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rdna2spirv", "target", "release", "rdna2spirv2")


def _assemble_promoting(mc_command, text, mattr):
    """llvm-mc's listing of `text`, or None. A line it refuses in a VOP1/VOP2/VOPC form (a constant or SGPR as
    source 1, which only the VOP3 encoding holds: v_cndmask_b32_e32 v0, 0, 1, vcc_lo) is the same instruction in
    the _e64 form, which the hand-written tests mean; such lines are promoted, a few rounds at most."""
    # llvm-mc takes clamp before the output multiplier only (v_fract_f32_e64 v0, v1 clamp mul:2)
    lines = [re.sub(r"\b((?:mul|div):\d)\s+clamp\b", r"clamp \1", ln) for ln in text.splitlines()]
    # a 32-bit scalar op on exec or vcc means their low dword (llvm-mc wants exec_lo / vcc_lo)
    lines = [re.sub(r"\b(exec|vcc)\b(?!_)", r"\1_lo", ln) if re.match(r"^\s*s_\w+_b32\b", ln) else ln
             for ln in lines]
    # lg is the old name of ne on integer compares
    lines = [re.sub(r"^(\s*v_cmpx?_)lg(_[iu](?:16|32|64))(?![0-9])", r"\1ne\2", ln) for ln in lines]
    # gfx10's v_cmpx writes EXEC only: a vcc destination is the tests' old spelling
    lines = [re.sub(r"^(\s*v_cmpx_\w+\s+)vcc(?:_lo)?,\s*", r"\1", ln) for ln in lines]
    opsel = {}      # line -> OPSEL bits llvm-mc has no operand for (op_sel on the VOP3 form of a VOP1/VOP2 f16 op)
    mcpu = "gfx1013"
    for _ in range(7):
        r = mc_command.run(mc_command.mc_command() + ["-triple=amdgcn--amdpal", "-mcpu=" + mcpu, "-show-encoding"]
                           + mattr, input="\n".join(lines) + "\n", capture_output=True, text=True)
        if r.returncode == 0 and "error:" not in r.stderr:
            out = [ln for ln in r.stdout.splitlines(keepends=True) if not ln.lstrip().startswith(".")]
            out = _resolve_branch_fixups(out)
            return _patch_opsel(lines, out, opsel) if opsel else "".join(out)
        if mcpu == "gfx1013" and "not supported on this GPU" in r.stderr:
            mcpu = "gfx1030"        # the v_dot ops, which gfx1013 lacks and the measured gfx1036 has
            continue
        bad = {int(m.group(1)) - 1 for m in re.finditer(r"<stdin>:(\d+):\d+: error", r.stderr)}
        changed = False
        for i in sorted(bad):
            if i >= len(lines):
                continue
            # llvm-mc has no op_sel operands on v_dot4/v_dot8; their defaults are what it encodes
            if lines[i].lstrip().startswith("v_dot"):
                kept = re.sub(r"\s+op_sel:\[0(?:,\s*0)*\]|\s+op_sel_hi:\[1(?:,\s*1)*\]", "", lines[i])
                if kept != lines[i]:
                    lines[i] = kept
                    changed = True
                continue
            # RDNA2's VOP3 encoding has OPSEL [14:11] for every op: entries are the sources, the last the destination
            sel = re.search(r"\s+op_sel:\[([01,\s]+)\]", lines[i])
            if sel and i not in opsel:
                bits = [int(b) for b in sel.group(1).split(",")]
                if lines[i].lstrip().startswith("v_cmp"):
                    val = sum(b << k for k, b in enumerate(bits))      # a compare's entries are its sources only
                else:
                    val = sum(b << k for k, b in enumerate(bits[:-1])) | (bits[-1] << 3)
                opsel[i] = val
                lines[i] = lines[i][:sel.start()] + lines[i][sel.end():]
                # op_sel is in the VOP3 encoding only
                lines[i] = re.sub(r"^(\s*v_\w+?)(?:_e32)?(\s|$)",
                                  lambda k: k.group(1) + ("" if k.group(1).endswith("_e64") else "_e64") + k.group(2),
                                  lines[i], count=1)
                changed = True
                continue
            m = re.match(r"(\s*)(v_\w+?)(_e32)?(\s.*)?$", lines[i])
            if not m or m.group(2).endswith(("_e64", "_sdwa", "_dpp")):
                continue
            lines[i] = f"{m.group(1)}{m.group(2)}_e64{m.group(4) or ''}"
            changed = True
        if not changed:
            err = r.stderr.splitlines()
            at = next((i for i, ln in enumerate(err) if "error:" in ln), None)
            _assemble_promoting.last_error = "" if at is None else (
                err[at] + (" | " + err[at + 1].strip() if at + 1 < len(err) else ""))
            return None
    return None


def _branches_to_labels(text):
    """`text` with each numeric branch offset turned into a label at its target, by the layout the placeholder
    encodings give: llvm-mc may encode an instruction in another size (a VOPC with an SGPR in VOP3), and the label
    keeps the branch on the instruction the test meant."""
    lines = text.splitlines()
    at, pcs = 0, {}
    for k, ln in enumerate(lines):
        m = re.search(r"; encoding: \[([^\]]*)\]", ln)
        if m and ln.split(";", 1)[0].strip():
            pcs[k] = at
            at += len(m.group(1).split(","))
    by_pc = {pc: k for k, pc in pcs.items()}
    labels = {}
    for k, pc in pcs.items():
        m = re.match(r"^(\s*)(s_branch|s_cbranch_\w+)\s+(-?\d+)\s*(;.*)?$", lines[k])
        if not m:
            continue
        size = len(re.search(r"\[([^\]]*)\]", lines[k]).group(1).split(","))
        target = pc + size + 4 * int(m.group(3))
        if target not in by_pc:
            continue
        name = labels.setdefault(by_pc[target], f"_b{target}")
        lines[k] = f"{m.group(1)}{m.group(2)} {name} ; encoding: [{','.join(['0x00'] * size)}]"
    for k in sorted(labels, reverse=True):
        lines.insert(k, labels[k] + ":")
    return "\n".join(lines) + "\n"


def _resolve_branch_fixups(out):
    """llvm-mc's listing with each branch to a label resolved: -show-encoding leaves the SOPP offset as fixup bytes
    (`A`), here the dword offset from the next instruction to the label."""
    labels, at, pcs = {}, 0, []
    for k, ln in enumerate(out):
        t = ln.split(";", 1)[0].strip()
        m = re.search(r"encoding: \[([^\]]*)\]", ln)
        if t.endswith(":") and not m:
            labels[t[:-1]] = at
        if m and t:
            pcs.append((k, at))
            at += len(m.group(1).split(","))
    for k, pc in pcs:
        ln = out[k]
        m = re.search(r"encoding: \[([^\]]*)\]", ln)
        if "A" not in m.group(1):
            continue
        target = ln.split(";", 1)[0].split()[-1]
        if target not in labels:
            continue
        rel = ((labels[target] - (pc + 4)) // 4) & 0xFFFF
        b = m.group(1).split(",")
        b[0], b[1] = f"0x{rel & 0xFF:02x}", f"0x{rel >> 8:02x}"
        out[k] = ln[:m.start(1)] + ",".join(b) + ln[m.end(1):]
    return out


def _patch_opsel(lines, out, opsel):
    """llvm-mc's listing `out` of `lines`, with OPSEL [14:11] set in the VOP3 words of the lines in `opsel`."""
    def is_insn(ln):
        t = ln.strip()
        return bool(t) and not t.startswith((";", ".")) and not t.endswith(":")
    which = [i for i, ln in enumerate(lines) if is_insn(ln)]
    printed = [k for k, ln in enumerate(out) if "; encoding:" in ln]
    for n, k in enumerate(printed):
        if n < len(which) and which[n] in opsel:
            m = re.search(r"encoding: \[([^\]]*)\]", out[k])
            b = [int(x, 16) for x in m.group(1).split(",")]
            b[1] |= opsel[which[n]] << 3
            out[k] = out[k][:m.start(1)] + ",".join(f"0x{x:02x}" for x in b) + out[k][m.end(1):]
    return "".join(out)


def _encodings_as_form_hints(text):
    """`text` without its encoding comments, a line whose bytes are VOP3 (8 bytes, bits [31:26] 0x35) spelled _e64
    so llvm-mc picks the same form."""
    out = []
    for ln in text.splitlines():
        m = re.search(r"\s*; encoding: \[([^\]]*)\]", ln)
        if m:
            b = [int(x, 16) for x in m.group(1).replace(" ", "").split(",") if x]
            ln = ln[:m.start()] + ln[m.end():]
            if len(b) == 8 and (b[3] >> 2) == 0x35:
                ln = re.sub(r"^(\s*v_\w+?)(?:_e32)?(\s|$)", lambda k: k.group(1) + ("" if k.group(1).endswith("_e64") else "_e64") + k.group(2), ln, count=1)
        out.append(ln)
    return "\n".join(out) + "\n"


def _text_over_encodings(mc_command, text, encodings):
    """`text` with each instruction's bytes replaced by llvm-mc's for its text, when they differ but keep their sizes:
    hand-written tests copy encodings from other lines, and the text is what they mean (the Python translator reads
    only the text). A listing that does not assemble line for line keeps its bytes."""
    stripped = re.sub(r"\s*; encoding: \[[^\]]*\]", "", text)
    named = re.search(r"^\s*;\s*mattr:\s*(\S+)", text, re.M)
    for mattr in ([["-mattr=" + named.group(1)]] if named else [[], ["-mattr=+wavefrontsize64"]]):
        code = _assemble_promoting(mc_command, stripped, mattr)
        if code is None:
            continue
        got = re.findall(r"; encoding: \[([^\]]*)\]", code)
        if len(got) != len(encodings):
            return text
        norm = lambda e: [int(x, 16) for x in e.replace(" ", "").split(",") if x]
        if any(len(norm(a)) != len(norm(b)) for a, b in zip(got, encodings)):
            # made-up bytes of another size: the text, its branches kept on their targets (None: assemble it)
            return None
        it = iter(got)
        return re.sub(r"; encoding: \[[^\]]*\]", lambda m: "; encoding: [" + next(it) + "]", text)
    return text


class InvalidSpirv(AssertionError):
    """The Rust translator's module failed spirv-val: a translator bug, never an expected refusal."""


class RustGen:
    """translate.last_gen for a Rust translation: its index entry, which shader_meta returns, and the fields of it
    tests read off the Python translator's generator."""
    def __init__(self, meta):
        self.meta = meta
        self.wave64 = bool(meta.get("wave64"))
        self.control_flow = meta.get("control_flow")


def rust_translate(path):
    """The Rust translator (rdna2spirv/src/bin/rdna2spirv2.rs, RDNA2SPIRV2 or its release
    build) translates the listing instead, and translate() returns its module as spirv-dis text. A listing without
    encodings (hand-written tests) is assembled by llvm-mc first, as wave64 when it only assembles so; the sidecars
    the listing has (<root>/<name>.dxbc, fssm/, fspx/) go along. A program it refuses raises Unsupported."""
    import shutil
    import mc_command
    name = os.path.splitext(os.path.basename(path))[0]
    root = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    with open(path, encoding="utf-8") as f:
        text = f.read()
    with tempfile.TemporaryDirectory() as tmp:
        os.mkdir(os.path.join(tmp, "disasm"))
        for side in (name + ".dxbc", os.path.join("fssm", name + ".fssm"), os.path.join("fspx", name + ".code"),
                     os.path.join("fspx", name + ".json"), os.path.join("fspx", name + ".state")):
            if os.path.isfile(os.path.join(root, side)):
                os.makedirs(os.path.dirname(os.path.join(tmp, side)), exist_ok=True)
                shutil.copyfile(os.path.join(root, side), os.path.join(tmp, side))
        encodings = re.findall(r"; encoding: \[([^\]]*)\]", text)
        insns = [ln for ln in text.splitlines() if (t := ln.strip()) and not t.startswith((";", ".")) and not t.endswith(":")]
        if encodings and len(encodings) < len(insns):
            # bytes on some lines only: form hints (VOP2 or VOP3) for the text, which is assembled
            text = _encodings_as_form_hints(text)
            encodings = []
        if encodings and not all(set(e.replace("0x", "").replace(",", "").strip()) <= {"0"} for e in encodings):
            over = _text_over_encodings(mc_command, text, encodings)
            if over is None:
                text = re.sub(r"; encoding: \[([^\]]*)\]",
                              lambda m: "; encoding: [" + ",".join(["0x00"] * len(m.group(1).split(","))) + "]", text)
                encodings = re.findall(r"; encoding: \[([^\]]*)\]", text)
            else:
                text = over
        if not encodings or all(set(e.replace("0x", "").replace(",", "").strip()) <= {"0"} for e in encodings):
            # no encodings, or the placeholder zeros of synthetic tests: assembled from the text
            if encodings:
                text = _branches_to_labels(text)
            text = re.sub(r"\s*; encoding: \[[^\]]*\]", "", text)
            if not re.search(r"^\s*s_endpgm\b", text, re.M):
                text += "\n\ts_endpgm\n"       # the listing's end is the program's end, as parse_file reads it
            header = next((ln for ln in text.splitlines() if ln.strip().startswith(";")), "; " + name)
            named = re.search(r"^\s*;\s*mattr:\s*(\S+)", text, re.M)
            code = None
            for mattr in ([["-mattr=" + named.group(1)]] if named else [[], ["-mattr=+wavefrontsize64"]]):
                code = _assemble_promoting(mc_command, text, mattr)
                if code is not None:
                    break
            if code is None:
                why = getattr(_assemble_promoting, "last_error", "")
                raise Unsupported("rust: llvm-mc could not assemble the listing" + (": " + why if why else ""))
            text = header + "\n" + code
        with open(os.path.join(tmp, "disasm", name + ".s"), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        exe = os.environ.get("RDNA2SPIRV2") or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rdna2spirv", "target", "release", "rdna2spirv2")
        out = os.path.join(tmp, "rust")
        fma = ["--fma", "khr" if FMA_KHR else "exact"] if FMA_KHR or FMA_EXACT else []
        if WAVE64_EMULATE:
            fma.append("--wave64-emulate")
        # the production run (module and index entry); the census run only for why a program is refused
        prod = subprocess.run([exe, os.path.join(tmp, "disasm"), "--out", out] + fma, capture_output=True, text=True)
        spv = os.path.join(out, name + ".spv")
        invalid = [ln.strip() for ln in prod.stdout.splitlines() if "INVALID" in ln]
        if invalid:
            raise InvalidSpirv("rust: " + invalid[0])
        if not os.path.isfile(spv):
            run = subprocess.run([exe, os.path.join(tmp, "disasm"), "--emit", os.path.join(tmp, "why"), "--why"] + fma,
                                 capture_output=True, text=True)
            lines = run.stdout.splitlines()
            missing = [m.group(1) for m in (re.match(r"^\s+\d+\s+\d+\s+(\S+)$", ln) for ln in lines) if m]
            why = [ln for ln in lines if ln.startswith(name + ":")]
            raise Unsupported("rust: " + (" ".join(missing) if missing else why[0] if why else "no module"))
        with open(os.path.join(out, "index.json"), encoding="utf-8") as f:
            translate.last_gen = RustGen(_json.load(f).get(name, {}))
        text = subprocess.run(["spirv-dis", "--no-header", spv], capture_output=True, text=True, check=True).stdout
        # the interpreters know the GLSL.std.450 import by the name this translator gives it
        m = re.search(r'^\s*(%\w+) = OpExtInstImport "GLSL.std.450"', text, re.M)
        return re.sub(re.escape(m.group(1)) + r"\b", "%glsl", text) if m else text


def translate(path):
    return rust_translate(path)


def shader_meta(g, asm=None, src_path=None, fssm_path=None):
    """The index entry of a translation (translate.last_gen)."""
    return g.meta


def main():
    args = sys.argv[1:]
    if "--out" not in args or not args or args[0].startswith("-"):
        print(__doc__)
        return 2
    allowed = {"--out", "--no-validate", "--limit", "--fma", "--wave64-emulate", "--index-only"}
    flags = [a for a in args[1:] if a.startswith("--")]
    bad = [a for a in flags if a not in allowed]
    if bad:
        print(f"rdna2spirv.py: {' '.join(bad)}: not a translator option (the Python-only ones were dropped)",
              file=sys.stderr)
        return 2
    return subprocess.run([rust_translator(), *args]).returncode


if __name__ == "__main__":
    sys.exit(main())
