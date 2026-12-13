"""Which console ops the host GPU computes exactly with its own instruction: native_ops.json for rdna2spirv2 --native-ops.

    python -I tools/native_calibrate.py --out native_ops.json [--work DIR] [--lanes N] [--only feature,..]
        [--translator EXE] [--vk-compute EXE] [--llvm-mc CMD]

The translator rebuilds each console op's exact result in portable SPIR-V (rdna2spirv/src/emit). On RDNA2 with RADV
many of those ops compile to the very instruction the console ran, so the plain SPIR-V op gives the same bits for
less code (rdna2spirv/src/emit/mod.rs `Native`). Whether it does is measured here, per feature, on this GPU and
driver: every test is a wave64 compute micro-shader translated twice, exact (`--native-ops ""`) and native
(`--native-ops <feature>`), run by vk_compute_test on the same lanes of inputs (edge values crossed with each other,
then random bits and random plausible floats), and both compared bit for bit with the reference: the console
instruction itself, run natively by the hardware oracle (tools/hw_oracle, a raw dispatch through the kernel driver)
under the game's MODE (IEEE off, f32 denormals flushed, f16 denormals kept). A feature is native only when its native
form matches the hardware on every lane of every test. Where the exact lowering differs from the hardware, that is
reported too: it is a translator bug (`--reference exact` compares native with the exact lowering instead, without
the hardware oracle).

Tests are single ops and short compositions (a conversion feeding an FMA feeding a conversion), so the driver's own
rewrites between ops (fusion, folding) are exercised as in real shaders. The destination register starts as the
lane's fourth input word, so a 16-bit result that must keep the other half of its register is checked too.

Needs: rdna2spirv2 (cargo build --release), vk_compute_test (runtime build), llvm-mc, the hardware oracle's
clang/lld and render node (BOOTYTRAP_HW_DRM_NODE, docs/oracle_diff.md), and the Vulkan driver the game uses (VK_ICD_FILENAMES; the patched RADV, patches/mesa, for --native-buffers). Exit 0 with the JSON written, 1 when a
test could not be built or run (that feature then counts as not native).
"""
import argparse
import struct
import re
import array
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_dxbc(chunks):
    """A minimal DXBC container from (fourcc, payload) pairs (formerly scripts/run_gpu_tests.py)"""
    n = len(chunks)
    hdr_size = 32 + 4 * n
    offsets = []
    body = bytearray()
    for tag, payload in chunks:
        offsets.append(hdr_size + len(body))
        body += tag + struct.pack("<I", len(payload)) + payload
    hdr = bytearray(b"DXBC") + bytes(16) + struct.pack("<III", 1, hdr_size + len(body), n)
    for off in offsets:
        hdr += struct.pack("<I", off)
    return bytes(hdr) + bytes(body)


def assemble_to_s(llvm_mc, asm_path, s_path, name):
    """Raw RDNA2 assembly as a listing the translator reads: llvm-mc -show-encoding, the encoding lines kept
    (formerly scripts/run_gpu_tests.py)"""
    with open(asm_path, encoding="utf-8") as source:
        raw = source.read()
    cmd = [llvm_mc, "-triple=amdgcn--amdpal", "-mcpu=gfx1013"]
    for ln in raw.splitlines():
        t = ln.strip()
        if not t:
            continue
        if not t.startswith(";"):
            break
        m = re.match(r";\s*mattr:\s*(\S+)", t)
        if m:
            cmd.append(f"-mattr={m.group(1)}")
            break
    cmd.append("-show-encoding")
    p = subprocess.run(cmd, input=raw, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"llvm-mc failed on {name}:\n{p.stderr}")
    lines = [f"; {name}  code 0x0..0x0 (synthetic), gfx1013, 0 invalid words"]
    for ln in p.stdout.splitlines():
        if ln.startswith("\t.") or ln.strip().startswith("."):
            continue
        if ln.startswith("\t"):
            lines.append(ln)
    with open(s_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, os.path.dirname(path))
    spec.loader.exec_module(m)
    return m


# Each feature: tests, each a list of instructions over v1..v4 (the lane's inputs) leaving the result in v5 (which
# starts as v4). Registers v6.. are free. Kinds pick the input set: f32 operands, f16 halves, or both.
# Scalar temporaries are s10 and up: s[0:5] hold the kernels' buffer and data pointers (writing them faulted the
# GPU, 12-03).
FEATURES = {
    "f16_fma": [
        ("v_fma_f16", ["v_fma_f16 v5, v1, v2, v3"], "f16"),
        ("v_fma_f16 mods", ["v_fma_f16 v5, -v1, |v2|, v3 op_sel:[1,0,1,0]"], "f16"),
        ("v_fmac_f16", ["v_fmac_f16_e32 v5, v1, v2"], "f16"),
    ],
    "f16_convert": [
        ("v_cvt_f32_f16", ["v_cvt_f32_f16_e32 v5, v1"], "f16"),
        ("v_cvt_f32_f16 sdwa hi", ["v_cvt_f32_f16_sdwa v5, -v2 src0_sel:WORD_1"], "f16"),
        ("v_cvt_f16_f32", ["v_cvt_f16_f32_e32 v5, v1"], "f32"),
        ("v_cvt_f16_f32 sdwa hi", ["v_cvt_f16_f32_sdwa v5, |v2| dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE"], "f32"),
        ("v_fma_mix_f32", ["v_fma_mix_f32 v5, v1, v2, v3 op_sel_hi:[1,1,0]"], "mix"),
        ("v_fma_mix_f32 sel", ["v_fma_mix_f32 v5, -v1, v2, v3 op_sel:[1,0,0] op_sel_hi:[1,0,1]"], "mix"),
        ("v_fma_mixlo_f16", ["v_fma_mixlo_f16 v5, v1, v2, v3 op_sel_hi:[1,1,0]"], "mix"),
        ("v_fma_mixhi_f16", ["v_fma_mixhi_f16 v5, v1, v2, v3 op_sel_hi:[0,1,1]"], "mix"),
        ("v_add_f16", ["v_add_f16_e32 v5, v1, v2"], "f16"),
        ("v_mul_f16", ["v_mul_f16_e32 v5, v1, v2"], "f16"),
        ("v_pk_add_f16", ["v_pk_add_f16 v5, v1, v2"], "f16"),
        ("v_pk_mul_f16", ["v_pk_mul_f16 v5, v1, v2"], "f16"),
        ("cvt -> fma -> cvt", ["v_cvt_f32_f16_e32 v6, v1", "v_fma_f32 v7, v6, v2, v3", "v_cvt_f16_f32_e32 v5, v7"],
         "mix"),
    ],
    "float_round": [
        ("v_fract_f32", ["v_fract_f32_e32 v5, v1"], "f32"),
        ("v_floor_f32", ["v_floor_f32_e32 v5, v1"], "f32"),
        ("v_ceil_f32", ["v_ceil_f32_e32 v5, v1"], "f32"),
        ("fract -> mul", ["v_fract_f32_e32 v6, v1", "v_mul_f32_e32 v5, v6, v2"], "f32"),
    ],
    "float_to_int": [
        ("v_cvt_u32_f32", ["v_cvt_u32_f32_e32 v5, v1"], "f32"),
        ("v_cvt_i32_f32", ["v_cvt_i32_f32_e32 v5, v1"], "f32"),
        ("mul -> cvt_u32", ["v_mul_f32_e32 v6, v1, v2", "v_cvt_u32_f32_e32 v5, v6"], "f32"),
    ],
    "float_minmax": [
        ("v_max_f32", ["v_max_f32_e32 v5, v1, v2"], "f32"),
        ("v_min_f32", ["v_min_f32_e32 v5, v1, v2"], "f32"),
        ("v_max3_f32", ["v_max3_f32 v5, v1, v2, v3"], "f32"),
        ("v_min3_f32", ["v_min3_f32 v5, v1, v2, v3"], "f32"),
        ("max -> min", ["v_max_f32_e32 v6, v1, v2", "v_min_f32_e32 v5, v6, v3"], "f32"),
    ],
    "float_clamp": [
        ("v_add_f32 clamp", ["v_add_f32_e64 v5, v1, v2 clamp"], "f32"),
        ("v_mul_f32 clamp", ["v_mul_f32_e64 v5, v1, v2 clamp"], "f32"),
        ("v_fma_f32 clamp", ["v_fma_f32 v5, v1, v2, v3 clamp"], "f32"),
        ("v_mul_legacy_f32 clamp", ["v_mul_legacy_f32_e64 v5, v1, v2 clamp"], "f32"),
        ("v_max_f32 clamp", ["v_max_f32_e64 v5, v1, v2 clamp"], "f32"),
        ("v_mul_f32 omod clamp", ["v_mul_f32_e64 v5, v1, v2 clamp mul:2"], "f32"),
        ("clamp -> add", ["v_mul_f32_e64 v6, v1, v2 clamp", "v_add_f32_e32 v5, v6, v3"], "f32"),
    ],
    "f16_pack": [
        ("v_cvt_pkrtz_f16_f32", ["v_cvt_pkrtz_f16_f32_e64 v5, v1, v2"], "f32"),
        ("v_cvt_pkrtz_f16_f32 mods", ["v_cvt_pkrtz_f16_f32_e64 v5, -v1, |v2|"], "f32"),
        ("mul -> pkrtz", ["v_mul_f32_e32 v6, v1, v2", "v_cvt_pkrtz_f16_f32_e64 v5, v6, v3"], "f32"),
    ],
    "lane_count": [
        ("v_mbcnt_lo sgpr", ["v_readfirstlane_b32 s10, v1", "v_mbcnt_lo_u32_b32 v5, s10, v2"], "f32"),
        ("v_mbcnt_hi sgpr", ["v_readfirstlane_b32 s10, v1", "v_mbcnt_hi_u32_b32 v5, s10, v2"], "f32"),
        ("lo -> hi", ["v_readfirstlane_b32 s10, v1", "v_readfirstlane_b32 s11, v3",
                      "v_mbcnt_lo_u32_b32 v6, s10, 0", "v_mbcnt_hi_u32_b32 v5, s11, v6"], "f32"),
        ("v_mbcnt_lo -1", ["v_mbcnt_lo_u32_b32 v5, -1, v2"], "f32"),
    ],
}

F32_EDGE = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x807FFFFF, 0x00800000, 0x80800000,
            0x3F800000, 0xBF800000, 0x3F7FFFFF, 0x3F800001, 0x3F000000, 0xBF000000, 0x3EFFFFFF, 0x7F7FFFFF,
            0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, 0x7FBFFFFF, 0x7FC00123,
            0xFF812345, 0x4F000000, 0x4EFFFFFF, 0xCF000000, 0xCF000001, 0x4F800000, 0x4F7FFFFF, 0x477FE000,
            0x477FF000, 0x477FEFFF, 0x38800000, 0x387FFFFF, 0x33800000, 0x33000000, 0x40490FDB, 0xC2F7FFFF,
            0x4B000000, 0x4B7FFFFF, 0xCB000001, 0x3FC00000, 0xBFC00000, 0x40200000]
F16_EDGE = [0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x8400, 0x3C00, 0xBC00, 0x3BFF, 0x3C01,
            0x3800, 0xB800, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01, 0x7DFF, 0x7E55, 0xFD23,
            0x4248, 0x5BFF, 0x1400, 0x0200, 0x8200, 0x6400]


def plausible_f32(rng):
    e = rng.randint(127 - 30, 127 + 30)
    return (rng.getrandbits(1) << 31) | (e << 23) | rng.getrandbits(23)


def plausible_f16(rng):
    e = rng.randint(15 - 12, 15 + 12)
    return (rng.getrandbits(1) << 15) | (e << 10) | rng.getrandbits(10)


def inputs(kind, lanes, seed):
    """lanes x 4 words for one input kind: crossed edge values first, then random bits and plausible values"""
    rng = random.Random(seed)
    words = array.array("I")
    if kind == "f32":
        edge = F32_EDGE
        word = lambda: plausible_f32(rng) if rng.random() < 0.6 else rng.getrandbits(32)
    else:
        h = lambda: rng.choice(F16_EDGE) if rng.random() < 0.3 else (
            plausible_f16(rng) if rng.random() < 0.7 else rng.getrandbits(16))
        edge = [lo | (hi << 16) for lo in F16_EDGE for hi in F16_EDGE[::5]]
        if kind == "f16":
            word = lambda: h() | (h() << 16)
        else:  # mix: f16 halves or f32, whichever the op reads
            word = lambda: (h() | (h() << 16)) if rng.random() < 0.5 else plausible_f32(rng)
    n = 0
    for a in edge:   # every pair of edge values in the first two operands
        for b in edge:
            if n >= lanes // 2:
                break
            words.extend([a, b, rng.choice(edge), rng.getrandbits(32)])
            n += 1
    while n < lanes:
        words.extend([word(), word(), word(), rng.getrandbits(32)])
        n += 1
    return words


def program(body, out_offset):
    lines = ["; mattr: +wavefrontsize64,-wavefrontsize32", "; group: 64, 1, 1",
             "v_mbcnt_lo_u32_b32 v10, -1, 0", "v_mbcnt_hi_u32_b32 v10, -1, v10", "v_lshl_add_u32 v11, s4, 6, v10",
             "v_lshlrev_b32_e32 v12, 4, v11", "buffer_load_dwordx4 v[1:4], v12, s[0:3], 0 offen",
             "s_waitcnt vmcnt(0)", "v_mov_b32_e32 v5, v4"]
    lines += body
    lines += ["v_lshlrev_b32_e32 v13, 2, v11", f"v_add_nc_u32_e32 v13, 0x{out_offset:x}, v13",
              "buffer_store_dword v5, v13, s[0:3], 0 offen", "s_endpgm"]
    return "\n".join(lines) + "\n"


def nan32(w):
    return (w & 0x7F800000) == 0x7F800000 and (w & 0x7FFFFF) != 0


def nan16(w):
    """Either half of the word a NaN (16-bit results land in one half, the other is the preset)"""
    return any((h & 0x7C00) == 0x7C00 and (h & 0x3FF) != 0 for h in (w & 0xFFFF, w >> 16)) or nan32(w)


# The game's float MODE (docs/design.md; tools/f16_trans_sweep.py "keep16"): IEEE off, DX10 clamp, f32 denormals
# flushed, f16/f64 denormals kept, round to nearest even
GAME_MODE = {"ieee": 0, "dx10_clamp": 1, "denorm32": 0, "denorm16_64": 3}
HW_THREADS = 1024


def hw_kernel_lines(body, words, tag):
    """A raw oracle kernel: thread t loads its 4 input words from the data after s_endpgm, presets v5 from the
    fourth, runs `body` and stores v5 at out[t]"""
    lines = ["s_getpc_b64 s[4:5]", f".Lpc_{tag}:", f"s_add_u32 s4, s4, .Ldata_{tag}-.Lpc_{tag}", "s_addc_u32 s5, s5, 0",
             "v_lshlrev_b32 v6, 4, v0", "global_load_dwordx4 v[1:4], v6, s[4:5]", "s_waitcnt vmcnt(0)",
             "v_mov_b32 v5, v4", *body, "s_nop 7", "v_lshlrev_b32 v7, 2, v0", "global_store_dword v7, v5, s[2:3]",
             "s_endpgm", ".p2align 4", f".Ldata_{tag}:"]
    for k in range(0, len(words), 8):
        lines.append(".long " + ",".join(f"0x{w:08x}" for w in words[k:k + 8]))
    return lines


def hw_reference(oracle, asm, body, inp, lanes, tag):
    """The hardware's v5 for every lane, or a str saying why not"""
    kernels = []
    for j in range(lanes // HW_THREADS):
        words = inp[4 * HW_THREADS * j: 4 * HW_THREADS * (j + 1)]
        kernels.append(asm.Kernel(hw_kernel_lines(body, words, f"{tag}_{j}"), 64, HW_THREADS, HW_THREADS, raw=True,
                                  mode=GAME_MODE, vgprs=32))
    got = oracle.run(kernels, words=HW_THREADS)
    out = array.array("I")
    for j, w in enumerate(got):
        if isinstance(w, str) or len(w) != HW_THREADS:
            return f"kernel {j}: {w if isinstance(w, str) else len(w)}"
        out.extend(w)
    return out


def check_game_mode(oracle, asm):
    body = ["s_getreg_b32 s4, hwreg(HW_REG_MODE, 0, 32)", "v_mov_b32 v1, s4", "v_mov_b32 v20, 0",
            "global_store_dword v20, v1, s[2:3]", "s_endpgm"]
    got = oracle.run([asm.Kernel(body, 64, 1, 1, raw=True, mode=GAME_MODE)], words=1)[0]
    want = (GAME_MODE["denorm32"] << 4 | GAME_MODE["denorm16_64"] << 6 | GAME_MODE["dx10_clamp"] << 8 |
            GAME_MODE["ieee"] << 9)
    if isinstance(got, str) or got[0] & 0x3FF != want:
        raise RuntimeError(f"the oracle kernel reads MODE {got!r}, expected 0x{want:x}: the game's MODE was not applied")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=os.path.join(ROOT, "build", "native_calibrate"))
    ap.add_argument("--lanes", type=int, default=1 << 16)
    ap.add_argument("--allow-nan-bits", action="store_true",
                    help="native may differ from the hardware where exact is right, if both results are NaN")
    ap.add_argument("--reference", choices=("hw", "exact"), default="hw",
                    help="hw: the console instruction on the hardware oracle (default); exact: the exact lowering")
    ap.add_argument("--only", default="", help="comma list of features (default: all)")
    ap.add_argument("--translator", default=os.path.join(ROOT, "rdna2spirv", "target", "release", "rdna2spirv2"))
    ap.add_argument("--vk-compute", default=os.path.join(ROOT, "runtime", "build", "native", "vk_compute_test"))
    ap.add_argument("--llvm-mc", default=os.environ.get("LLVM_MC", "llvm-mc"))
    ap.add_argument("--flags", default="--native-buffers", help="translator flags of the profile being calibrated")
    a = ap.parse_args()
    cf = load("compute_fixture", os.path.join(ROOT, "runtime", "test", "shaders", "compute_fixture.py"))
    lanes = max(a.lanes // HW_THREADS, 1) * HW_THREADS
    out_offset = lanes * 16
    features = [f for f in FEATURES if not a.only or f in a.only.split(",")]
    shutil.rmtree(a.work, ignore_errors=True)
    os.makedirs(a.work)
    # 1. The programs, assembled and laid out as the translator reads them, once per variant
    tests = []
    for feat in features:
        for k, (label, body, kind) in enumerate(FEATURES[feat]):
            tests.append((feat, label, kind, f"cs_nc_{feat}_{k}", body))
    variants = {"exact": ""}
    variants.update({feat: feat for feat in features})
    for vname in variants:
        base = os.path.join(a.work, vname)
        for d in ("disasm", "fssm", "asm"):
            os.makedirs(os.path.join(base, d))
    built = {}
    for feat, label, kind, name, body in tests:
        asm = os.path.join(a.work, "exact", "asm", name + ".asm")
        with open(asm, "w") as f:
            f.write(program(body, out_offset))
        try:
            assemble_to_s(a.llvm_mc, asm, os.path.join(a.work, "exact", "disasm", name + ".s"), name)
        except Exception as e:
            print(f"{feat}: {label}: does not assemble: {str(e).strip().splitlines()[-1]}", file=sys.stderr)
            continue
        for vname in ("exact", feat):
            base = os.path.join(a.work, vname)
            if vname != "exact":
                shutil.copyfile(os.path.join(a.work, "exact", "disasm", name + ".s"), os.path.join(base, "disasm", name + ".s"))
            with open(os.path.join(base, name + ".dxbc"), "wb") as f:
                f.write(make_dxbc([]))
            with open(os.path.join(base, "fssm", name + ".fssm"), "wb") as f:
                f.write(cf.compute_header(asm))
        built[name] = (feat, label, kind)
    # 2. Translated: exact, and each feature with only itself native
    for vname, ops in variants.items():
        base = os.path.join(a.work, vname)
        if not os.listdir(os.path.join(base, "disasm")):
            continue
        cmd = [a.translator, os.path.join(base, "disasm"), "--out", os.path.join(base, "spirv"), *a.flags.split(),
               "--native-ops", ops]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            print(f"translator failed for {vname}:\n{p.stdout[-2000:]}{p.stderr[-2000:]}", file=sys.stderr)
    # 3. Run each pair on the same inputs and compare
    input_files = {}
    for kind in ("f32", "f16", "mix"):
        path = os.path.join(a.work, f"inputs_{kind}.bin")
        with open(path, "wb") as f:
            inputs(kind, lanes, seed={"f32": 32, "f16": 16, "mix": 48}[kind]).tofile(f)
        input_files[kind] = path
    oracle = hw_asm = None
    if a.reference == "hw":
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        from hw_oracle import asm as hw_asm, runner
        try:
            oracle = runner.open_oracle()
        except runner.Unavailable as e:
            print(f"the hardware oracle is unavailable ({e}); use --reference exact", file=sys.stderr)
            return 1
        check_game_mode(oracle, hw_asm)
    env = dict(os.environ, VKC_OUT_WORDS=str(lanes * 5))
    device = ""
    result = {f: {"native": True, "tests": {}} for f in features}
    failed_runs = False

    def run(spv, inp, dump):
        e = dict(env, VKC_HEAP_INIT=inp, VKC_DUMP=dump)
        p = subprocess.run([a.vk_compute, spv, str(lanes // 64), "dump", "--require-wave64"], env=e,
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    for name, (feat, label, kind) in built.items():
        outs = {}
        for vname in ("exact", feat):
            spv = os.path.join(a.work, vname, "spirv", name + ".spv")
            dump = os.path.join(a.work, vname, name + ".out")
            if not os.path.isfile(spv):
                outs[vname] = None
                continue
            rc, msg = run(spv, input_files[kind], dump)
            for ln in msg.splitlines():
                if ln.startswith("device:") and not device:
                    device = ln.split(":", 1)[1].strip()
            if rc != 0 or not os.path.isfile(dump):
                print(f"{feat}: {label}: {vname} run failed (rc {rc}): {msg.strip().splitlines()[-1:]}", file=sys.stderr)
                outs[vname] = None
                continue
            words = array.array("I")
            with open(dump, "rb") as f:
                words.frombytes(f.read())
            outs[vname] = words[lanes * 4: lanes * 5]
        entry = {"lanes": lanes}
        inp = array.array("I")
        with open(input_files[kind], "rb") as f:
            inp.frombytes(f.read())
        ref = outs.get("exact")
        if oracle is not None:
            ref = hw_reference(oracle, hw_asm, FEATURES[feat][int(name.rsplit("_", 1)[1])][1], inp, lanes,
                               name.replace("cs_nc_", ""))
        if outs.get(feat) is None or ref is None or isinstance(ref, str):
            entry["error"] = ref if isinstance(ref, str) else "not built or not run"
            result[feat]["native"] = False
            failed_runs = True
        else:
            def diff(got, who):
                bad = [i for i in range(lanes) if got[i] != ref[i]]
                entry[f"{who}_mismatches"] = len(bad)
                entry[f"{who}_examples"] = [{"inputs": [f"0x{inp[4 * i + j]:08x}" for j in range(4)],
                                             "reference": f"0x{ref[i]:08x}", who: f"0x{got[i]:08x}"} for i in bad[:6]]
                return len(bad)
            diff(outs[feat], "native")
            if oracle is not None and outs.get("exact") is not None:
                diff(outs["exact"], "exact")
                # The decision: native may not be wrong where exact is right. Those lanes are split into differences
                # only in a NaN's bits (both results NaN: payload, sign, quieting) and real ones.
                na, ex = outs[feat], outs["exact"]
                nan_of = nan16 if kind != "f32" else nan32
                worse = [i for i in range(lanes) if na[i] != ref[i] and ex[i] == ref[i]]
                real = [i for i in worse if not (nan_of(na[i]) and nan_of(ref[i]))]
                entry["native_worse"] = len(worse)
                entry["native_worse_not_nan"] = len(real)
                entry["native_better"] = sum(1 for i in range(lanes) if na[i] == ref[i] and ex[i] != ref[i])
                entry["worse_examples"] = [{"inputs": [f"0x{inp[4 * i + j]:08x}" for j in range(4)],
                                            "reference": f"0x{ref[i]:08x}", "native": f"0x{na[i]:08x}",
                                            "exact": f"0x{ex[i]:08x}"} for i in real[:6]]
                bad = real if a.allow_nan_bits else worse
                if bad:
                    result[feat]["native"] = False
            elif entry["native_mismatches"]:
                result[feat]["native"] = False
        result[feat]["tests"][label] = entry
        if "error" in entry:
            state = entry["error"]
        else:
            state = f"native {entry['native_mismatches']} of {lanes} lanes differ"
            if "exact_mismatches" in entry:
                state += (f", exact {entry['exact_mismatches']}; native worse on {entry['native_worse']} "
                          f"({entry['native_worse_not_nan']} not NaN-only), better on {entry['native_better']}")
        print(f"{feat:13s} {label:22s} {state}")
    native = [f for f in features if result[f]["native"]]
    report = {"device": device, "reference": a.reference, "mode": GAME_MODE if oracle else None, "icd": os.environ.get("VK_ICD_FILENAMES", ""), "translator_flags": a.flags,
              "lanes": lanes, "native_ops": ",".join(native), "features": result}
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(f"native: {', '.join(native) or 'none'}; written to {a.out}")
    return 1 if failed_runs else 0


if __name__ == "__main__":
    sys.exit(main())
