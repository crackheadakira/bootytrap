"""Report a perf recording of a bootytrap run (launcher play --profile perf, or run-wine.sh PROFILE=perf).

    python3 -I tools/profiling/perf_report.py <name.perf.data> [--top 40] [--thread TID] [--runtime bootytrap.exe] [--game exe]

perf cannot read PE symbols, so the frames of `perf script` are named here: game_scarlett_master.exe addresses
from the executable's .pdata function table (FUN_<va>, or names from ~/Games/leonida-work/ghidra/names.tsv),
bootytrap.exe addresses through llvm-symbolizer and its PDB, everything else (Wine, drivers, the kernel) as perf names
it. Prints the hottest functions by self time and by inclusive time, the modules, and the threads. Stacks come from
frame pointers: the runtime keeps them (BOOTYTRAP_FRAME_POINTERS); the game's code and Wine's may break a chain early,
which shortens inclusive times but never self times.
"""
import argparse
import collections
import importlib.util
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("symbolize", os.path.join(HERE, "..", "symbolize.py"))
symbolize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(symbolize)

GAME_LO, GAME_HI = 0x140000000, 0x14B06D000
RT_LO, RT_HI = 0x10000000000, 0x10100000000
FRAME = re.compile(r"^\s+([0-9a-f]+)\s+(.*?)\s+\((.*)\)\s*$")
HEADER = re.compile(r"^\s*\S.*?\s(\d+)\s+[\d.]+:")


def samples(path, thread):
    proc = subprocess.Popen(["perf", "script", "--no-inline", "-i", path, "-F", "comm,tid,time,ip,sym,dso"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace")
    tid, chain = None, []
    for line in proc.stdout:
        if not line.strip():
            if chain and (thread is None or tid == thread):
                yield tid, chain
            tid, chain = None, []
            continue
        m = FRAME.match(line)
        if m:
            chain.append((int(m.group(1), 16), m.group(2), os.path.basename(m.group(3))))
            continue
        h = HEADER.match(line)
        if h:
            tid = int(h.group(1))
    if chain and (thread is None or tid == thread):
        yield tid, chain


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--thread", type=int)
    ap.add_argument("--runtime", default=symbolize.DEFAULT_RUNTIME)
    ap.add_argument("--game", default=symbolize.DEFAULT_GAME)
    ap.add_argument("--names", default=symbolize.DEFAULT_NAMES)
    args = ap.parse_args()

    all_samples = list(samples(args.data, args.thread))
    if not all_samples:
        sys.exit("no samples in %s" % args.data)
    game = symbolize.Game(args.game, args.names)
    runtime = symbolize.Runtime(args.runtime)
    rt_addresses = sorted({a - RT_LO for _, chain in all_samples for a, _, _ in chain if RT_LO <= a < RT_HI})
    rt_names = runtime.names([a + 1 for a in rt_addresses])  # names() looks up the byte before a return address

    def name(address, sym, dso, leaf):
        if GAME_LO <= address < GAME_HI:
            n = game.name(address - GAME_LO) if leaf else (game.name(address - GAME_LO - 1) or game.name(address - GAME_LO))
            return "game", (n.split("+")[0] if n else "game+%x" % (address - GAME_LO))
        if RT_LO <= address < RT_HI:
            n = rt_names.get(address - RT_LO + 1)
            if n:
                n = n.split(" (")[0].split(" <- ")[-1]  # the outermost function: inlined code counts towards it
            return "bootytrap", n or "rt+%x" % (address - RT_LO)
        if sym in ("[unknown]", ""):
            return dso, "%s+?" % dso
        return dso, re.sub(r"\+0x[0-9a-f]+$", "", sym)

    self_time, inclusive, modules, threads = (collections.Counter() for _ in range(4))
    for tid, chain in all_samples:
        threads[tid] += 1
        seen = set()
        for i, (address, sym, dso) in enumerate(chain):
            module, function = name(address, sym, dso, i == 0)
            key = "%s  [%s]" % (function, module)
            if i == 0:
                self_time[key] += 1
                modules[module] += 1
            if key not in seen:
                inclusive[key] += 1
                seen.add(key)
    total = len(all_samples)

    def show(title, counter, limit):
        print(title)
        for key, n in counter.most_common(limit):
            print("  %6.2f%%  %7d  %s" % (100.0 * n / total, n, key))

    print("%d samples%s" % (total, " on thread %d" % args.thread if args.thread else ""))
    show("modules (self)", modules, 20)
    show("functions by self time", self_time, args.top)
    show("functions by inclusive time", inclusive, args.top)
    show("threads", threads, 16)


if __name__ == "__main__":
    main()
