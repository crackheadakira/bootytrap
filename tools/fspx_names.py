"""Name the title's FSPX programs after the shaders they were compiled from.

shaders.rpf holds each compute shader twice: as an FSSM blob among the carved DXIL entries (named, e.g.
deferred_lighting_CS_TiledLighting_<hash>_Wrapped) and as a native FSPX program in the program store
(tools/fspx_rpf_extract.py, named by the SHA-256 of its payload). The two are compiled for different targets, so their
code differs, but the FSPX program's prologue carries the shader hash (docs/fspx.md: words 2 and 5 equal hash words 1
and 3), and the FSSM blob carries the same two words 8 bytes apart. Matched on that pair, 2,680 of the 2,713
programs of 1.0.2.1 get a name. The FidelityFX DLL's programs (29) have no FSSM twin and are named after the DLL and
their offset in it; the rest are listed.

Usage:
    python -I fspx_names.py <work>/shaders
Reads <shaders>/fspx/fspx/*.code and <shaders>/dxbc/*.dxbc, writes <shaders>/spirv/fspx/names.tsv: one line per
named program, its payload name, a tab, and its shader names joined by "|".
"""

import json
import os
import struct
import sys


def prologue_hash(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if len(head) < 24:
        return None
    words = struct.unpack_from("<6I", head, 0)
    return words[2], words[5]


def main(argv):
    if len(argv) != 1:
        print(__doc__.strip().splitlines()[-4], file=sys.stderr)
        return 2
    shaders = argv[0]
    programs = os.path.join(shaders, "fspx", "fspx")
    carved = os.path.join(shaders, "dxbc")
    out_dir = os.path.join(shaders, "spirv", "fspx")
    if not os.path.isdir(programs) or not os.path.isdir(carved) or not os.path.isdir(out_dir):
        print(f"fspx_names: {programs}, {carved} or {out_dir} is missing", file=sys.stderr)
        return 1
    by_first = {}
    total = 0
    for name in os.listdir(programs):
        if not name.endswith(".code"):
            continue
        key = prologue_hash(os.path.join(programs, name))
        if key:
            by_first.setdefault(key[0], []).append((name[:-5], key[1]))
            total += 1
    names = {}
    for name in os.listdir(carved):
        if not name.endswith(".dxbc"):
            continue
        with open(os.path.join(carved, name), "rb") as f:
            blob = f.read()
        words = struct.unpack_from(f"<{len(blob) // 4}I", blob, 0)
        for i, word in enumerate(words[:-2]):
            for payload, second in by_first.get(word, ()):
                if words[i + 2] == second:
                    names.setdefault(payload, set()).add(name[:-5])
    unnamed = []
    for name in os.listdir(programs):
        if not name.endswith(".json") or name[:-5] in names:
            continue
        try:
            with open(os.path.join(programs, name), encoding="utf-8") as f:
                source = json.load(f).get("source", {})
        except (OSError, ValueError):
            source = {}
        file = str(source.get("file", ""))
        if file.lower().endswith(".dll"):
            names[name[:-5]] = {f"{file[:-4]}@{int(source.get('offset', 0)):#x}"}
        else:
            unnamed.append(name[:-5])
    with open(os.path.join(out_dir, "names.tsv"), "w", encoding="utf-8", newline="\n") as f:
        for payload in sorted(names):
            f.write(payload + "\t" + "|".join(sorted(names[payload])) + "\n")
    print(f"fspx_names: {len(names)} of {total} FSPX programs named")
    for payload in sorted(unnamed):
        print(f"fspx_names: no name for {payload}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
