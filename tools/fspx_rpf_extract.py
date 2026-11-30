"""Extract the title's native compute programs from shaders.rpf as FSPX payloads, the same ones the title passes to
device slot 67 (docs/fspx.md), so tools/fspx_unpack.py and tools/rdna2spirv.py can translate them offline.

After the DXIL shader entries that tools/shader_carve.py carves, shaders.rpf ends with a run of zlib streams, each at a
16-byte boundary and each inflating to 64 KiB (the last to less). Inflated back to back they make one store file,
which the title reads through DirectStorage zlib requests and keeps as a std::unordered_map from a 64-bit key to a
slot-67 description (built after FUN_14248f400 checks the header; looked up by FUN_142480050):

    0x00   "PS\\0\\x09", then the store's name and version strings and an 8-byte hash (the header is 0x80 bytes)
    0x50   u32 pipeline records (0x70 bytes each, from 0x80)
    0x54   u32 compute programs
    0x58   u32 metadata parts, numbered in stream order
    0x5c   u32 programs in the code region
    0x60   u32 metadata bytes
    0x64   u32 code bytes; the code region ends the file and the metadata region ends where it starts
    then   24-byte program entries up to the metadata: u64 key, u32 f0, f1, f2, f3

A compute entry has f3 == f1 + 1: its kind-1 part and its kind-7 part follow each other. f0 is the part number of its
kind-0 entry (dispatch state) and f3 that of its kind-7 entry. Parts of each kind appear in the metadata in part-number
order, so among the compute entries the n-th distinct f0 is the n-th kind-0 entry in the metadata (28 bytes,
first word 0x4005CF00, each stored once and shared) and the n-th distinct f3 the n-th kind-7 entry (first word 0x403,
second word its size less 20, third word the program's size in dwords), whose kind-1 entry is the 20 bytes before it
({u32, 3, 0, 0, 0}). The program (kind 6) is the code-region entry, at a 256-byte boundary, whose prologue carries the
shader hash the kind-7 entry carries: words 2 and 5 of the prologue equal hash words 1 and 3. Programs with the same
hash have the same bytes.

Matched against the title's own store, walked in memory for 1.0.2.1 (all 2,693 keys, 2,684 distinct payloads): every
part identical. The counts are checked here, so a store laid out differently stops the run instead of pairing wrongly.

Usage:
    python -I fspx_rpf_extract.py <shaders.rpf> --out DIR [--check DIR2]
Writes DIR/<sha256 of the payload>.fspx per distinct payload and DIR/keys.tsv (key, payload name). --check DIR2
compares with payloads dumped from the title (BOOTYTRAP_FSPX_DUMP): every .fspx there must be among the extracted ones.
"""

import argparse
import hashlib
import os
import struct
import sys
import zlib

MAGIC = b"PS\x00\x09"
CHUNK = 65536
KIND0_FIRST = 0x4005CF00
KIND7_FIRST = 0x403


def u32(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


def store_start(rpf: bytes) -> int:
    """Offset of the first zlib stream that inflates to the start of the store (the "PS" header)."""
    pos = rpf.find(b"\x78", 0)
    while pos >= 0:
        if pos % 16 == 0 and (rpf[pos] * 256 + rpf[pos + 1]) % 31 == 0:
            z = zlib.decompressobj()
            try:
                head = z.decompress(rpf[pos:pos + 4096], 4)
            except zlib.error:
                head = b""
            if head == MAGIC:
                return pos
        pos = rpf.find(b"\x78", pos + 1)
    raise SystemExit("ERROR: no native program store (a zlib stream inflating to 'PS\\0\\x09') in the archive")


def inflate_store(rpf: bytes, start: int) -> bytes:
    """The store: the zlib streams from `start`, each at a 16-byte boundary, inflated back to back."""
    out, pos = [], start
    while pos < len(rpf):
        z = zlib.decompressobj()
        try:
            data = z.decompress(rpf[pos:pos + 2 * CHUNK + 4096])
        except zlib.error:
            break
        if not z.eof:
            break
        out.append(data)
        used = min(len(rpf) - pos, 2 * CHUNK + 4096) - len(z.unused_data)
        pos = (pos + used + 15) & ~15
        if len(data) < CHUNK:
            break
    return b"".join(out)


def payload(parts) -> bytes:
    """An FSPX payload in the layout runtime/shaders/shader_library.h's fspx_payload_from_parts builds: header, one
    directory entry per part, the parts at 16-byte boundaries."""
    align = lambda v: (v + 15) & ~15
    at = align(16 + 16 * len(parts))
    offsets = []
    for _, data in parts:
        offsets.append(at)
        at = align(at + len(data))
    out = bytearray(at)
    out[0:4] = b"FSPX"
    struct.pack_into("<III", out, 4, 1, len(parts), at)
    for i, ((kind, data), off) in enumerate(zip(parts, offsets)):
        struct.pack_into("<III", out, 16 + 16 * i, kind, off, len(data))
        out[off:off + len(data)] = data
    return bytes(out)


def extract(store: bytes):
    """[(key, kind0, kind1, kind6, kind7)] for every compute program entry of the store."""
    if store[:4] != MAGIC or len(store) < 0x80:
        raise SystemExit("ERROR: the store does not start with the 'PS\\0\\x09' header")
    records, compute, parts, programs = (u32(store, o) for o in (0x50, 0x54, 0x58, 0x5C))
    code0 = len(store) - u32(store, 0x64)
    meta0 = code0 - u32(store, 0x60)
    table0 = 0x80 + records * 0x70
    if not 0x80 <= table0 <= meta0 <= code0 or (meta0 - table0) % 24:
        raise SystemExit(f"ERROR: store regions do not fit: table {table0}, metadata {meta0}, code {code0}")
    entries = [struct.unpack_from("<QIIII", store, o) for o in range(table0, meta0, 24)]
    entries = [e for e in entries if e[4] == e[2] + 1]
    if len(entries) != compute:
        raise SystemExit(f"ERROR: {len(entries)} compute entries, the header says {compute}")

    kind0 = [o for o in range(meta0, code0 - 28, 4) if u32(store, o) == KIND0_FIRST]
    kind7 = [o for o in range(meta0 + 20, code0 - 12, 4)
             if u32(store, o) == KIND7_FIRST and u32(store, o - 16) == 3 and store[o - 12:o] == bytes(12)]
    rank0 = {v: i for i, v in enumerate(sorted({e[1] for e in entries}))}
    rank7 = {v: i for i, v in enumerate(sorted({e[4] for e in entries}))}
    if len(rank0) != len(kind0) or len(rank7) != len(kind7):
        raise SystemExit(f"ERROR: {len(rank0)} kind-0 and {len(rank7)} kind-7 part numbers, but {len(kind0)} kind-0 "
                         f"and {len(kind7)} kind-7 entries in the metadata")

    code = {}
    for o in range(code0, len(store), 256):
        if store[o + 2:o + 4] == b"\x80\xd5" and store[o + 14:o + 16] == b"\x80\xd5":
            code.setdefault((u32(store, o + 8), u32(store, o + 20)), []).append(o)

    out = []
    for key, f0, f1, _f2, f3 in entries:
        o0, o7 = kind0[rank0[f0]], kind7[rank7[f3]]
        k7 = store[o7:o7 + u32(store, o7 + 4) + 20]
        size = 4 * u32(k7, 8)
        programs_found = None
        for j in range(0, len(k7) - 16, 4):
            starts = code.get((u32(k7, j + 4), u32(k7, j + 12)))
            if starts:
                programs_found = {store[s:s + size] for s in starts}
                break
        if not programs_found or len(programs_found) != 1:
            raise SystemExit(f"ERROR: key {key:016x}: no single program carries its kind-7 entry's hash")
        out.append((key, store[o0:o0 + 28], store[o7 - 20:o7], programs_found.pop(), k7))
    print(f"store: {records} pipeline records, {programs} programs, {parts} parts; {len(out)} compute programs "
          f"({len(kind0)} dispatch states)", file=sys.stderr)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Extract the native compute programs from shaders.rpf as FSPX payloads.")
    ap.add_argument("rpf", help="the shaders.rpf archive")
    ap.add_argument("--out", required=True, help="folder for the .fspx payloads and keys.tsv")
    ap.add_argument("--check", help="folder of payloads dumped from the title (BOOTYTRAP_FSPX_DUMP) to compare with")
    a = ap.parse_args(argv)
    with open(a.rpf, "rb") as f:
        rpf = f.read()
    start = store_start(rpf)
    store = inflate_store(rpf, start)
    print(f"store at archive offset {start}: {len(store)} bytes inflated", file=sys.stderr)
    programs = extract(store)
    os.makedirs(a.out, exist_ok=True)
    names = {}
    with open(os.path.join(a.out, "keys.tsv"), "w", encoding="utf-8", newline="\n") as keys:
        for key, k0, k1, k6, k7 in programs:
            data = payload([(0, k0), (1, k1), (6, k6), (7, k7)])
            name = hashlib.sha256(data).hexdigest()
            if name not in names:
                names[name] = data
                with open(os.path.join(a.out, name + ".fspx"), "wb") as f:
                    f.write(data)
            keys.write(f"{key:016x}\t{name}\n")
    print(f"{len(names)} distinct payloads written to {a.out}", file=sys.stderr)
    if a.check:
        dumped = [n[:-5] for n in os.listdir(a.check) if n.endswith(".fspx")]
        missing = [n for n in dumped if n not in names or open(os.path.join(a.check, n + ".fspx"), "rb").read() != names[n]]
        print(f"check: {len(dumped) - len(missing)} of {len(dumped)} dumped payloads extracted identically",
              file=sys.stderr)
        if missing:
            print("ERROR: not extracted: " + ", ".join(missing[:10]), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
