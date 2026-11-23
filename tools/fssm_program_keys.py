"""Key every FSSM program by the 128-bit shader hash its code starts with, for device slot 57.

A console pipeline (device slot 57) carries its VS and PS as the programs the game loaded to GPU memory. Those are
other compiles of the same shaders than the FSSM blobs the translator read, but both start with the same two VOP3
words (opcode 0x180, a literal each) that encode the shader's 128-bit hash. The first 24 bytes of the code are the
key: 25,734 FSSM blobs of 1.0.2.1 give 25,321 keys, and blobs sharing a key are byte-identical.

The code starts 0x10 bytes after the u64 at FSSM offset 0xC0.

Usage:
    python -I fssm_program_keys.py <fssm_dir>
    (writes <fssm_dir>/program_keys.tsv: "<48 hex digits>\t<name without .fssm>" per key, the first name wins)
"""
import argparse
import os
import struct


def program_key(blob):
    if len(blob) < 0xC8 or blob[:4] != b"FSSM":
        return None
    start = struct.unpack_from("<Q", blob, 0xC0)[0] + 0x10
    if start + 24 > len(blob):
        return None
    w = struct.unpack_from("<6I", blob, start)
    if w[0] >> 16 != 0xD580 or w[3] >> 16 != 0xD580:
        return None
    return blob[start:start + 24]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fssm_dir")
    args = parser.parse_args()
    keys = {}
    skipped = 0
    for name in sorted(os.listdir(args.fssm_dir)):
        if not name.endswith(".fssm"):
            continue
        with open(os.path.join(args.fssm_dir, name), "rb") as f:
            key = program_key(f.read())
        if key is None:
            skipped += 1
            continue
        keys.setdefault(key, name[:-5])
    out = os.path.join(args.fssm_dir, "program_keys.tsv")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for key, name in keys.items():
            f.write(f"{key.hex()}\t{name}\n")
    print(f"{len(keys)} keys, {skipped} blobs without the hash prologue -> {out}")


if __name__ == "__main__":
    main()
