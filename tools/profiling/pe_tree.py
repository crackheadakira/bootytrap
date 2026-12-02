"""What a function spends its time on, on one thread: its callees one level down and the leaves under it.

    python3 -I tools/profiling/pe_tree.py <capture dir> <start s> <tid> <function text>... [--end s]

Percentages and ms are of the thread's samples in the window; the outermost frame matching the text is the root.
"""
import argparse
import collections
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "pe_profile", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pe_profile.py"))
pe_profile = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe_profile)


def main():
    ap = argparse.ArgumentParser()
    pe_profile.window_args(ap, tid=True)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--children", type=int, default=12)
    ap.add_argument("--leaves", type=int, default=8)
    args = ap.parse_args()
    p = pe_profile.Profile(args)
    mine = p.thread(args.tid)
    p.prepare(mine)
    total = max(pe_profile.weight(mine), 1)
    print(p.header())
    for root in args.roots:
        children, leaves, hits = collections.Counter(), collections.Counter(), 0
        for s in mine:
            stack = p.stack(s)
            at = next((i for i in range(len(stack) - 1, -1, -1) if root in stack[i]), None)
            if at is None:
                continue
            hits += s[2]
            children[stack[at - 1] if at > 0 else "(self)"] += s[2]
            leaves[stack[0]] += s[2]
        print(f"\n## {root}: {p.ms(hits):.1f} ms/frame, {100 * hits / total:.1f}% of the thread")
        for name, n in children.most_common(args.children):
            print(f"   child {p.ms(n):7.1f} ms {100 * n / total:5.1f}%  {name[:120]}")
        for name, n in leaves.most_common(args.leaves):
            print(f"   leaf  {p.ms(n):7.1f} ms {100 * n / total:5.1f}%  {name[:120]}")


if __name__ == "__main__":
    main()
