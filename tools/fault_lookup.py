"""Place an amdgpu page fault in a bootytrap GPU-hang dump.

    python3 -I tools/fault_lookup.py <amdgpu coredump> <capture dir or its gpu-hang dir>

The coredump (copied by root from /sys/class/drm/card*/device/devcoredump/data) names the faulting page as a GPU
address. The hung dispatch's dispatch.txt (BOOTYTRAP_GPU_MARKERS) holds heap_base, the GPU address of console VA 0,
so the fault is turned into a console VA, then placed among the ranges the dump saved, and the saved data is searched
for 64-bit values pointing near it (where the shader may have read the address from). A VA outside every mapping,
such as 0xffff_ffff_f000 or tebibytes in, means the shader computed the address from bad data.
"""
import argparse
import glob
import os
import re
import struct
import sys

MASK48 = (1 << 48) - 1


def read_coredump(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    fault = re.search(r"Faulty page starting at address:\s*0x([0-9a-fA-F]+)", text)
    ring = re.search(r"Ring Name:\s*(\S+)", text)
    status = re.search(r"Protection fault status register:\s*0x([0-9a-fA-F]+)", text)
    process = re.search(r"process_name:\s*(.+)", text)
    return (int(fault.group(1), 16) if fault else None, ring.group(1) if ring else None,
            status.group(1) if status else None, process.group(1).strip() if process else None)


def read_dispatch(directory):
    path = os.path.join(directory, "dispatch.txt")
    info = {"ranges": []}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            if parts[0] in ("shader", "heap_base", "code_base"):
                info[parts[0]] = parts[1]
            elif parts[0] == "range" and len(parts) >= 4:
                info["ranges"].append((int(parts[1], 16), int(parts[2], 16), parts[3], " ".join(parts[4:])))
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("coredump")
    ap.add_argument("capture")
    ap.add_argument("--near", type=lambda v: int(v, 0), default=0x10000,
                    help="how far from the fault a saved pointer may point (default 0x10000)")
    args = ap.parse_args()
    directory = args.capture
    if os.path.isdir(os.path.join(directory, "gpu-hang")):
        directory = os.path.join(directory, "gpu-hang")
    fault, ring, status, process = read_coredump(args.coredump)
    if fault is None:
        sys.exit("no 'Faulty page' in %s: a ring timeout without a page fault" % args.coredump)
    info = read_dispatch(directory)
    print("process %s, ring %s, protection fault status 0x%s" % (process, ring, status))
    print("hung shader %s" % info.get("shader", "?"))
    print("faulting GPU page 0x%x" % fault)
    if "heap_base" not in info:
        sys.exit("dispatch.txt has no heap_base")
    heap_base = int(info["heap_base"], 16)
    va = (fault - heap_base) & MASK48
    signed = va - (1 << 48) if va >> 47 else va
    print("console VA 0x%x%s" % (va, " (= %d: below VA 0)" % signed if signed < 0 else ""))
    inside = [r for r in info["ranges"] if r[0] <= va < r[0] + r[1]]
    for start, size, name, where in inside:
        print("  inside saved range 0x%x +0x%x (%s): %s" % (start, size, name, where))
    if not inside:
        nearest = sorted(info["ranges"], key=lambda r: min(abs(va - r[0]), abs(va - (r[0] + r[1]))))[:3]
        print("  in no saved range; nearest:")
        for start, size, name, where in nearest:
            print("    0x%x +0x%x (%s) %s" % (start, size, name, where[:100]))
    if abs(signed) < 0x100000:
        print("the address is a null base %s 0x%x: the shader used a zero (or -1) where an address belongs; "
              "saved values are not searched, every small integer would match" % ("-" if signed < 0 else "+",
                                                                                   abs(signed)))
        return
    hits = []
    for path in sorted(glob.glob(os.path.join(directory, "*.bin"))):
        try:
            base = int(os.path.basename(path)[:-4], 16)
        except ValueError:
            continue
        with open(path, "rb") as f:
            data = f.read()
        for at in range(0, len(data) - 7, 4):
            value = struct.unpack_from("<Q", data, at)[0]
            if not value or value >> 48:  # not a 48-bit GPU address
                continue
            distance = (value - va) & MASK48  # the GPU wraps at 48 bits: -0x1000 is 0xffff_ffff_f000
            if distance <= args.near or distance >= (1 << 48) - args.near:
                hits.append((base + at, value, os.path.basename(path)))
    print("saved 64-bit values within 0x%x of it: %d" % (args.near, len(hits)))
    for where, value, name in hits[:20]:
        print("  at 0x%x (%s): 0x%x" % (where, name, value))


if __name__ == "__main__":
    main()
