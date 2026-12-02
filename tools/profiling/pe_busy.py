"""Which threads work in a profile window: running (not waiting) samples a second per thread and where they are.

    python3 -I tools/profiling/pe_busy.py <capture dir> [start s] [--end s] [--top 14]

A thread running all the time shows the sampler's rate. The label is the first frame that is not in Wine's or the
CRT's DLLs.
"""
import argparse
import collections
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "pe_profile", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pe_profile.py"))
pe_profile = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe_profile)

SYSTEM = ("ntdll", "ucrtbase", "kernel", "winevulkan", "MSVCP", "win32u")


def main():
    ap = argparse.ArgumentParser()
    pe_profile.window_args(ap)
    ap.add_argument("--top", type=int, default=14)
    args = ap.parse_args()
    p = pe_profile.Profile(args)
    p.prepare(p.samples, depth=12)
    by = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    for s in p.samples:
        if not s[3]:
            continue
        stack = p.names.name(s[3][0], True)[0]
        entry = by[s[0]]
        entry[0] += s[2]
        if any(k in stack for k in pe_profile.WAITS):
            continue
        entry[1] += s[2]
        frames = [p.names.name(pc, i == 0)[0] for i, pc in enumerate(s[3][:12])]
        entry[2][next((f for f in frames if not f.startswith(SYSTEM)), frames[0])[:70]] += 1
    print(p.header())
    for tid, (n, busy, top) in sorted(by.items(), key=lambda kv: -kv[1][1])[:args.top]:
        where = "; ".join(f"{k} {100 * v // max(busy, 1)}%" for k, v in top.most_common(3))
        print(f"tid {tid:5d} {p.thread_names.get(tid, '')[:18]:18s} running {busy / p.seconds:6.1f}/s  "
              f"sampled {n / p.seconds:6.1f}/s  {where}")


if __name__ == "__main__":
    main()
