"""Name the return addresses in a bootytrap stack dump or log.

    python3 -I tools/symbolize.py <file> [--runtime build/windows/bootytrap.exe] [--game <game_scarlett_master.exe>]
                                         [--names <names.tsv>] [-o out]

Rewrites `rt+X` (bootytrap.exe RVA, as main.cpp's freeze watch and hitch watch print them) and `game+X`
(game_scarlett_master.exe RVA), and the `host:bootytrap.exe+0x..` / `game_scarlett_master.exe+0x..` frames of the
trace's exception events, appending the function each falls in:

- runtime: llvm-symbolizer over bootytrap.exe and its PDB, at the image base + RVA, the innermost inlined function
  first, `<-` the functions it was inlined into;
- game: the function from the executable's own .pdata table (every x64 function with unwind data), named
  `FUN_<va>` as Ghidra does, or by `--names`: a TSV of `<va or rva> <tab> <name>` lines (e.g. exported from the
  Ghidra project) for functions that have been named.

The game executable is the user's own copy and is only read; nothing from it is written except the names in the
output.
"""
import argparse
import bisect
import os
import re
import struct
import subprocess
import sys

RT_BASE = 0x10000000000
GAME_BASE = 0x140000000
DEFAULT_GAME = os.path.expanduser("~/Games/leonida-work/exe/game_scarlett_master.exe")
DEFAULT_NAMES = os.path.expanduser("~/Games/leonida-work/ghidra/names.tsv")
DEFAULT_RUNTIME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "build", "windows",
                               "bootytrap.exe")

TOKEN = re.compile(r"\b(rt|game)\+([0-9a-fA-F]+)\b|host:bootytrap\.exe\+0x([0-9a-fA-F]+)|"
                   r"game_scarlett_master\.exe\+0x([0-9a-fA-F]+)")


def pdata_functions(path):
    """Sorted (start rva, end rva) of every function in a PE's exception directory."""
    with open(path, "rb") as f:
        data = f.read()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    sections = struct.unpack_from("<H", data, pe + 6)[0]
    optional_size = struct.unpack_from("<H", data, pe + 20)[0]
    optional = pe + 24
    exception_rva, exception_size = struct.unpack_from("<II", data, optional + 112 + 3 * 8)
    table = []
    for i in range(sections):
        s = pe + 24 + optional_size + i * 40
        vsize, va, raw_size, raw = struct.unpack_from("<IIII", data, s + 8)
        table.append((va, max(vsize, raw_size), raw))

    def offset(rva):
        for va, size, raw in table:
            if va <= rva < va + size:
                return raw + rva - va
        return None

    at = offset(exception_rva)
    functions = []
    if at is not None:
        for i in range(exception_size // 12):
            start, end, _ = struct.unpack_from("<III", data, at + i * 12)
            if start and end > start:
                functions.append((start, end))
    functions.sort()
    return functions


def load_names(path):
    names = {}
    if not path or not os.path.exists(path):
        return names
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            try:
                address = int(parts[0], 16)
            except ValueError:
                continue
            names[address - GAME_BASE if address >= GAME_BASE else address] = parts[1]
    return names


class Game:
    def __init__(self, exe, names):
        self.functions = pdata_functions(exe) if exe and os.path.exists(exe) else []
        self.starts = [s for s, _ in self.functions]
        self.names = load_names(names)

    def name(self, rva):
        i = bisect.bisect_right(self.starts, rva) - 1
        if i < 0 or rva >= self.functions[i][1]:
            # A return address can be one past a function's last byte (a call ending it)
            if i >= 0 and rva == self.functions[i][1]:
                pass
            else:
                return None
        start = self.functions[i][0]
        name = self.names.get(start, "FUN_%x" % (GAME_BASE + start))
        return "%s+0x%x" % (name, rva - start)


class Runtime:
    def __init__(self, exe):
        self.exe = exe
        self.cache = {}

    def names(self, rvas):
        todo = [r for r in rvas if r not in self.cache]
        if todo and self.exe and os.path.exists(self.exe):
            # A return address points after the call: look up the byte before it
            out = subprocess.run(["llvm-symbolizer", "--obj=" + self.exe, "--functions=linkage", "--demangle"] +
                                 ["0x%x" % (RT_BASE + r - 1) for r in todo],
                                 capture_output=True, text=True).stdout
            blocks = out.strip("\n").split("\n\n")
            for r, block in zip(todo, blocks):
                lines = block.splitlines()
                functions = [shorten(lines[i]) for i in range(0, len(lines), 2)]
                where = lines[1] if len(lines) > 1 else ""
                where = re.sub(r"^.*/(runtime/)", r"\1", where)
                self.cache[r] = " <- ".join(functions) + (" (%s)" % where if where else "")
        for r in todo:
            self.cache.setdefault(r, None)
        return {r: self.cache[r] for r in rvas}


def shorten(name):
    """Template arguments make standard-library names unreadable: keep the outer shape."""
    out, depth = [], 0
    for c in name:
        if c == "<":
            if depth == 0:
                out.append("<...>")
            depth += 1
        elif c == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(c)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file")
    ap.add_argument("--runtime", default=DEFAULT_RUNTIME)
    ap.add_argument("--game", default=DEFAULT_GAME)
    ap.add_argument("--names", default=DEFAULT_NAMES)
    ap.add_argument("-o", "--out")
    args = ap.parse_args()
    with open(args.file, encoding="utf-8", errors="replace") as f:
        text = f.read()
    game = Game(args.game, args.names)
    runtime = Runtime(args.runtime)
    rt_rvas = set()
    for m in TOKEN.finditer(text):
        if m.group(1) == "rt":
            rt_rvas.add(int(m.group(2), 16))
        elif m.group(3):
            rt_rvas.add(int(m.group(3), 16))
    rt_names = runtime.names(sorted(rt_rvas))

    def replace(m):
        if m.group(1) == "rt" or m.group(3):
            rva = int(m.group(2) or m.group(3), 16)
            name = rt_names.get(rva)
        else:
            rva = int(m.group(2) or m.group(4), 16)
            name = game.name(rva) or game.name(rva - 1)
        return "%s [%s]" % (m.group(0), name) if name else m.group(0)

    # One frame per line reads better for the space-separated stacks of stacks.txt and the log
    out = TOKEN.sub(replace, text)
    out = re.sub(r"\] (?=(rt|game)\+)", "]\n    ", out)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
