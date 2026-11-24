"""synth_noop.py <out>: phase 1's synthetic compute programs. Bodies of no-op instructions only, over wave32/wave64
and COMPUTE_PGM_RSRC2 variants (user SGPRs, workgroup-id enables, thread-id components, LDS size) and group sizes.
Writes <out>/disasm/*.s, <out>/fssm/*.fssm (a header: magic, wave flag, RSRC2, group size) and <out>/index.json."""
import itertools, json, os, struct, sys
out = sys.argv[1]
for d in ("disasm", "fssm"):
    os.makedirs(os.path.join(out, d), exist_ok=True)
BODIES = [["s_endpgm"],
          ["s_nop 0", "s_waitcnt lgkmcnt(0)", "s_waitcnt_vscnt null, 0x0", "s_endpgm"],
          ["s_inst_prefetch 0x3", "s_setprio 2", "s_endpgm", "s_code_end", "s_code_end"]]
index = []
for n, (wave, tgid, tid, user, lds, size, body) in enumerate(itertools.product(
        (32, 64), range(8), range(3), (0, 2, 16, 31), (0, 1, 64, 128), ((64, 1, 1), (8, 8, 2)), range(len(BODIES)))):
    name = f"cs_noop_{n:05d}"
    rsrc2 = user << 1 | tgid << 7 | tid << 11 | lds << 15
    hdr = bytearray(0x148)
    hdr[0:4] = b"FSSM"
    struct.pack_into("<I", hdr, 0xD4, 0x20 if wave == 32 else 0)
    struct.pack_into("<4I", hdr, 0x138, rsrc2, *size)
    with open(os.path.join(out, "fssm", name + ".fssm"), "wb") as f:
        f.write(hdr)
    with open(os.path.join(out, "disasm", name + ".s"), "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(f"\t{l}\n" for l in BODIES[body]))
    index.append({"name": name, "file": name + ".dxbc", "stage": "cs"})
with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as f:
    json.dump(index, f)
print(f"{len(index)} programs in {out}")
