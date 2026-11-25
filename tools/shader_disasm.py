"""Disassemble the native RDNA2 code in unpacked FSSM shader blobs with LLVM's AMDGPU disassembler.

FSSM header (little-endian qwords at 0x00..): 'FSSM' 01 01, blob size, ..., then a table where the
code range appears as (offset, size) = qword[6], qword[7] in every blob checked so far (e.g. 0x2f8, 0x100).
The code ends with s_endpgm (0xBF810000). If the header guess doesn't hold for a blob, the tool falls back to
scanning back from the first s_endpgm to the start that decodes with no invalid instructions.

Usage:
    python -I shader_disasm.py <fssm dir or file> [--unpack-index FILE] [--out DIR] [--mcpu gfx1013] [--limit N] [--skip-existing]
Writes <out>/<name>.s and prints a summary (decoded cleanly / with invalid words / failed).
Set LLVM_MC to llvm-mc's path, or to a whole command such as
'wsl -d Ubuntu -e /usr/lib/llvm-21/bin/llvm-mc' when the tool is not on PATH.
"""
import argparse
import os
import re
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mc_command import mc_command  # noqa: E402
from report_paths import path_key, same_report_path  # noqa: E402
from shader_stage_manifest import shader_stems  # noqa: E402
import rdna2_decode  # noqa: E402
import fssm_header  # noqa: E402

TRIPLE = "amdgcn--amdpal"
ENDPGM = b"\x00\x00\x81\xbf"
PROBE = "0x00 0x00 0x81 0xbf"  # s_endpgm: the one instruction every shader ends with
FAILED = []                    # (path, first stderr line) for shaders that produced no disassembly


MC = mc_command()

# Bumped when the same llvm-mc gives different listings, so make_game.py disassembles again. 2: wave64 programs are
# decoded as wave64 (sp64: as wave32, a VOP3 lane mask such as v_cmp_*_e64's SGPR pair printed as one SGPR, and the
# translator wrote only its low half).
DECODE_VERSION = 2
WAVE64_ATTR = "-mattr=+wavefrontsize64,-wavefrontsize32"


def fail(msg: str) -> "None":
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def output_path(path: str, out: str) -> str:
    return os.path.join(out, os.path.splitext(os.path.basename(path))[0] + ".s")


def validate_output(out: str, files: list) -> None:
    """Refuse a planned <out>/<stem>.s that is a folder or names an input, before probing llvm-mc or creating --out.
    A single `foo.s` given with --out at its own folder (or the default ../disasm of a file already in disasm/) was
    replaced by its own listing; on Windows and macOS `FOO.S` is the same file as the `FOO.s` written for it."""
    inputs = {path_key(p): p for p in files}
    for src in files:
        dst = output_path(src, out)
        if os.path.isdir(dst):
            fail(f"cannot write {dst}: destination is a folder, not a file")
        hit = inputs.get(path_key(dst))
        if hit is None and same_report_path(src, dst):  # a hard link or another spelling the name rules missed
            hit = src
        if hit is not None:
            fail(f"output {dst} would overwrite input {hit}")


def positive_int(text: str) -> int:
    """--jobs 0 made ThreadPoolExecutor raise, and --limit -1 silently dropped the last file."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def probe(mcpu: str) -> None:
    """Disassemble one s_endpgm first, so a missing tool or AMDGPU target fails now and not per shader."""
    try:
        p = subprocess.run(MC + ["--disassemble", f"-triple={TRIPLE}", f"-mcpu={mcpu}"],
                           input=PROBE, capture_output=True, text=True, errors="replace",
                           creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    except OSError as e:
        fail(f"'{MC[0]}' could not be started: {e}. Put llvm-mc on PATH or set LLVM_MC to it (on Windows,\n"
             f"scripts\\build_llvm_mc.ps1 builds one and sets it), e.g.\n"
             f"  LLVM_MC=wsl -d Ubuntu -e /usr/lib/llvm-21/bin/llvm-mc")
    if p.returncode != 0 or "s_endpgm" not in p.stdout:
        why = (p.stderr.strip().splitlines() or [f"exit code {p.returncode}"])[0]
        fail(f"'{' '.join(MC)}' did not disassemble an s_endpgm: {why}\n"
             f"The disassembler needs LLVM 21+ with the AMDGPU target. The official Windows LLVM build has no\n"
             f"AMDGPU target: build a native one with scripts\\build_llvm_mc.ps1, or run it from WSL\n"
             f"(docs/design.md, 'Disassembling shaders'), e.g.\n"
             f"  LLVM_MC=wsl -d Ubuntu -e /usr/lib/llvm-21/bin/llvm-mc")


def disasm(code: bytes, mcpu: str, backend: str = "llvm-mc", wave32: bool = True):
    """The listing of `code`. `wave32` is the program's wave size: llvm-mc's gfx10 default is wave32, and a wave64
    program decoded that way shows every VOP3 lane-mask operand (v_cmp_*_e64 SDST, v_cndmask_b32_e64's selector,
    carry in and out) as one SGPR instead of its pair."""
    if backend == "python":
        asm, bad = rdna2_decode.disasm_bytes(code, mcpu=mcpu, wave32=wave32)
        return asm, bad, ""
    asm, bad, err = _llvm_disasm(code, mcpu, wave32)
    if not bad or not asm:
        return asm, bad, err
    # VOPC with a DPP or DPP8 source (v_cmp_*_dpp): RDNA2 runs it and the FidelityFX-style store programs use it,
    # but llvm-mc's gfx10 decoder has none, so both dwords come out invalid. The first one llvm-mc rejects is decoded
    # here, and llvm-mc decodes the code before and after it on its own (the DPP dword must not be read as an
    # instruction).
    for o in _invalid_offsets(err):
        line = _vopc_dpp(code, o, mcpu, wave32)
        if line is None:
            continue
        head, hbad, herr = disasm(code[:o], mcpu, wave32=wave32)
        tail, tbad, terr = disasm(code[o + 8:], mcpu, wave32=wave32)
        return head.rstrip("\n") + "\n" + line + "\n" + tail, hbad + tbad, (herr + terr)
    return asm, bad, err


def _llvm_disasm(code: bytes, mcpu: str, wave32: bool = True):
    # One dword per line: llvm-mc's diagnostic for an invalid word echoes its whole input line, and a program on one
    # line made every invalid word print the program again (115 MB of stderr and 15 s for one 54 KB FSPX program).
    # The disassembly is the same either way.
    text = "\n".join(" ".join(f"0x{b:02x}" for b in code[i:i + 4]) for i in range(0, len(code), 4))
    try:
        p = subprocess.run(MC + ["--disassemble", f"-triple={TRIPLE}", f"-mcpu={mcpu}", "-show-encoding"]
                           + ([] if wave32 else [WAVE64_ATTR]),
                           input=text, capture_output=True, text=True, errors="replace",
                           creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    except OSError as e:
        return "", 0, str(e)
    bad = p.stderr.count("invalid instruction encoding")
    if p.returncode != 0:
        return "", bad, p.stderr.strip() or f"llvm-mc exited with code {p.returncode}"
    return p.stdout, bad, p.stderr


_INVALID_AT = re.compile(r"<stdin>:(\d+):\d+: warning: invalid instruction encoding")
_DPP_ROWS = ((0x101, "row_shl"), (0x111, "row_shr"), (0x121, "row_ror"), (0x150, "row_share"), (0x160, "row_xmask"))


def _invalid_offsets(err: str):
    """Byte offsets of the words llvm-mc rejected, in order (one dword per input line)."""
    return [4 * (int(m.group(1)) - 1) for m in _INVALID_AT.finditer(err)]


def _vopc_dpp(code: bytes, o: int, mcpu: str, wave32: bool = True):
    """The listing line for a VOPC-with-DPP instruction at byte o (VOPC word with SRC0 = 0xFA DPP16 or 0xE9/0xEA
    DPP8, then the DPP dword), or None. llvm-mc names the compare from the same VOPC word with the source VGPR in
    SRC0; the DPP fields follow the GFX10 encoding: DPP16 = SRC0[7:0], DPP_CTRL[16:8], FI[18], BOUND_CTRL[19],
    SRC0/SRC1 NEG/ABS[23:20], BANK_MASK[27:24], ROW_MASK[31:28]; DPP8 = SRC0[7:0], then eight 3-bit lane selects,
    FI when SRC0 is 0xEA. Source modifiers and unknown controls are left undecoded."""
    if o + 8 > len(code):
        return None
    w0, w1 = struct.unpack_from("<II", code, o)
    marker = w0 & 0x1FF
    if w0 >> 25 != 0x3E or marker not in (0xFA, 0xE9, 0xEA):
        return None
    vgpr = w1 & 0xFF
    plain, _, _ = _llvm_disasm(struct.pack("<I", (w0 & ~0x1FF) | 0x100 | vgpr), mcpu, wave32)
    text = next((l.split(";")[0].strip() for l in plain.splitlines() if "_e32 " in l), None)
    if text is None or not text.startswith("v_cmp"):
        return None
    text = text.replace("_e32 ", "_dpp ", 1)
    if marker == 0xFA:
        ctrl, fi, bound = (w1 >> 8) & 0x1FF, (w1 >> 18) & 1, (w1 >> 19) & 1
        if (w1 >> 20) & 0xF:
            return None
        if ctrl <= 0xFF:
            control = "quad_perm:[" + ",".join(str((ctrl >> (2 * i)) & 3) for i in range(4)) + "]"
        elif ctrl == 0x140:
            control = "row_mirror"
        elif ctrl == 0x141:
            control = "row_half_mirror"
        else:
            base = next(((b, n) for b, n in _DPP_ROWS
                         if b <= ctrl < b + (16 if n in ("row_share", "row_xmask") else 15)), None)
            if base is None:
                return None
            control = f"{base[1]}:{ctrl - base[0] + (0 if base[1] in ('row_share', 'row_xmask') else 1)}"
        mods = f"{control} row_mask:0x{(w1 >> 28) & 0xF:x} bank_mask:0x{(w1 >> 24) & 0xF:x}"
        mods += " bound_ctrl:1" * bound + " fi:1" * fi
    else:
        mods = "dpp8:[" + ",".join(str((w1 >> (8 + 3 * i)) & 7) for i in range(8)) + "]" + " fi:1" * (marker == 0xEA)
    encoding = ",".join(f"0x{b:02x}" for b in code[o:o + 8])
    return f"\t{text} {mods} ; encoding: [{encoding}]"


MAX_DATA_DWORDS = 1 << 16


def data_block_start(b: bytes, start: int, end: int) -> int:
    """Where a constant-data block begins at the end of the code range [start, end), or `end` if there is none.

    Some blobs carry, after the last real s_endpgm, a block laid out as: s_endpgm, a dword count N, N dwords
    of data, then one more s_endpgm (the one the range ends on) and s_code_end padding. The data is not code:
    llvm-mc reports its words as invalid (and reads a 0xBF810000 inside it as a second program end). The
    block is recognised only when the count N matches the distance to the closing s_endpgm and the dword
    before the count is itself an s_endpgm, so ordinary code is not cut."""
    last = end - 4
    for n in range(min(MAX_DATA_DWORDS, (last - start) // 4 - 1) + 1):
        count = last - 4 * (n + 1)
        if count - 4 < start:
            break
        if struct.unpack_from("<I", b, count)[0] == n and b[count - 4:count] == ENDPGM:
            return count
    return end


def code_range(b: bytes):
    """The code section offset is the u32 at 0xC0; instructions start 0x28 bytes into it and run to the last
    4-byte-aligned s_endpgm in the blob (some blobs hold several programs), minus a trailing constant-data
    block (see data_block_start). Found by correlating against clean decodes of 154 random shaders."""
    # A blob too short to hold the offset goes to the scan like any other header miss; reading it anyway raised
    # struct.error, which stopped the whole run (and make_game.py at the same blob on every rerun).
    off = struct.unpack_from("<I", b, 0xC0)[0] if len(b) >= 0xC4 else 0
    start = off + 0x28
    if 0 < off and start < len(b):
        last = b.rfind(ENDPGM, start)
        while last >= 0 and (last - start) % 4:
            last = b.rfind(ENDPGM, start, last)
        if last >= 0:
            return start, data_block_start(b, start, last + 4), "header"
    end = b.find(ENDPGM)
    # Fallback instructions are dword-aligned in the blob. A matching byte sequence can straddle metadata words.
    while end >= 0 and end % 4:
        end = b.find(ENDPGM, end + 1)
    return None, end + 4 if end >= 0 else None, "scan"


def one(path, out, mcpu, backend="llvm-mc"):
    with open(path, "rb") as f:
        b = f.read()
    start, end, how = code_range(b)
    if end is None:
        return "no s_endpgm"
    # The FSSM header's wave size, as rdna2spirv.py reads it (u32[0xD4] bit 5); wave32 without a header.
    wave32 = fssm_header.wave_size(b) != 64
    if start is None:
        # Walk back in 4-byte steps from the end and keep the longest clean decode.
        start, best = end - 4, None
        for s in range(end - 4, max(0x100, end - 0x4000) - 1, -4):
            _, bad, _ = disasm(b[s:end], mcpu, backend=backend, wave32=wave32)
            if bad == 0:
                best = s
        if best is None:
            return "scan failed"
        start = best
    asm, bad, err = disasm(b[start:end], mcpu, backend=backend, wave32=wave32)
    if not asm.strip():  # a broken toolchain, not a shader: never report this as "clean"
        reason = (err.strip().splitlines() or ["no output"])[0]
        FAILED.append((path, reason))
        return "failed"
    name = os.path.splitext(os.path.basename(path))[0]
    # Only a published listing can be reused after an interruption.
    listing = tempfile.NamedTemporaryFile(mode="w", dir=out, prefix=".disasm-", suffix=".tmp",
                                          encoding="utf-8", newline="\n", delete=False)
    try:
        with listing:
            listing.write(f"; {name}  code 0x{start:x}..0x{end:x} ({how}), {mcpu}, {bad} invalid words"
                          f"{'' if wave32 else ', decoded as wave64'}\n")
            listing.write(asm)
            if err.strip():
                listing.write("\n; --- llvm-mc messages ---\n; " + err.strip().replace("\n", "\n; ") + "\n")
        os.replace(listing.name, output_path(path, out))
    finally:
        if os.path.exists(listing.name):
            os.unlink(listing.name)
    return "clean" if bad == 0 else "invalid words"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--unpack-index", help="disassemble only the FSSMs listed in this unpack index")
    ap.add_argument("--out")
    ap.add_argument("--skip-existing", action="store_true", help="reuse complete listings from a matching run")
    ap.add_argument("--mcpu", default="gfx1013")
    ap.add_argument("--backend", choices=("llvm-mc", "python"), default="llvm-mc",
                    help="disassembler backend: llvm-mc (default) or pure-Python RDNA2 decoder (#1901)")
    ap.add_argument("--limit", type=positive_int)
    ap.add_argument("--jobs", type=positive_int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    if os.path.isfile(a.src):
        if a.unpack_index:
            ap.error("--unpack-index requires an FSSM directory")
        files = [a.src]
    elif os.path.isdir(a.src):
        try:
            if a.unpack_index:
                names = shader_stems(a.unpack_index, "name")
                files = sorted(os.path.join(a.src, name + ".fssm") for name in names)
                for path in files:
                    if not os.path.isfile(path):
                        raise ValueError(f"{a.unpack_index}: declared FSSM file is missing: {path}")
            else:
                with os.scandir(a.src) as entries:
                    files = sorted(entry.path for entry in entries
                                   if entry.name.endswith(".fssm") and entry.is_file())
        except (OSError, ValueError) as e:
            fail(f"cannot list shaders in {a.src}: {e}")
    elif not os.path.exists(a.src):
        print(f"ERROR: {a.src}: does not exist", file=sys.stderr)
        return 2
    else:
        fail(f"{a.src} is not a file or folder")
    if not files:
        fail(f"no .fssm files in {a.src}")
    files = files[: a.limit] if a.limit else files
    out = a.out or os.path.join(os.path.dirname(files[0]), "..", "disasm")
    validate_output(out, files)
    try:
        os.makedirs(out, exist_ok=True)
    except OSError as e:
        fail(f"cannot create the output folder {out}: {e.strerror or e}")
    from collections import Counter
    res = Counter()
    total = len(files)
    every_stem = {os.path.splitext(os.path.basename(p))[0] for p in files}   # before --skip-existing narrows files
    if a.skip_existing:
        pending = []
        for path in files:
            listing = output_path(path, out)
            if not os.path.islink(listing) and os.path.isfile(listing) and os.path.getsize(listing) > 0:
                res["reused"] += 1
            else:
                pending.append(path)
        files = pending
    if files:
        if a.backend == "llvm-mc":
            probe(a.mcpu)
        with ThreadPoolExecutor(a.jobs) as ex:
            res.update(ex.map(lambda p: one(p, out, a.mcpu, backend=a.backend), files))
    print(f"{total} shaders -> {os.path.abspath(out)}: {dict(res)}")
    if FAILED:
        path, reason = FAILED[0]
        fail(f"{len(FAILED)} shader(s) produced no disassembly, first {path}: {reason}")
    if not (res["clean"] or res["invalid words"] or res["reused"]):
        fail(f"no disassembly produced for {a.src}")
    if os.path.isdir(a.src) and not a.limit:
        # A shader dropped by a re-carve must not keep its old listing: the translator reads every .s in this folder,
        # so a stale one would still be translated and indexed even though the corpus no longer has it. Prune only
        # after a successful decode, so a missing llvm-mc or a failed shader never deletes a usable listing. --limit
        # is a partial run on purpose and leaves the rest of the folder alone.
        # Every input's stem, not just this run's `files`: --skip-existing leaves the reused listings out of `files`,
        # and pruning against that list deleted every listing a resumed run had just reused.
        stems = every_stem
        stale = []
        try:
            with os.scandir(out) as entries:
                stale = sorted(e.path for e in entries
                               if e.name.endswith(".s") and e.is_file() and e.name[:-2] not in stems)
            for path in stale:
                os.remove(path)
        except OSError as e:
            fail(f"cannot prune stale .s files in {out}: {e.strerror or e}")
        if stale:
            print(f"removed {len(stale)} stale .s file(s) that no .fssm in {a.src} names")
    return 0


if __name__ == "__main__":
    try:  # a redirected stdout is strict ANSI code page under -I; write '?' for what it cannot encode
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError, OSError):
        pass
    sys.exit(main())
