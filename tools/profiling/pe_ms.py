"""Milliseconds per frame one thread spends in named paths (any frame of the stack containing the text).

    python3 -I tools/profiling/pe_ms.py <capture dir> <start s> <tid> <path text>... [--end s]

The thread's time not sampled (Wine's and the driver's Unix side, which the PE sampler cannot see) is printed too.
"""
import argparse
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "pe_profile", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pe_profile.py"))
pe_profile = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe_profile)


def main():
    ap = argparse.ArgumentParser()
    pe_profile.window_args(ap, tid=True)
    ap.add_argument("paths", nargs="*")
    args = ap.parse_args()
    p = pe_profile.Profile(args)
    mine = p.thread(args.tid)
    p.prepare(mine)
    total = pe_profile.weight(mine)
    waits = sum(s[2] for s in mine if pe_profile.waiting(p.stack(s)))
    print(p.header())
    print(f"thread {args.tid}: sampled {p.ms(total):.0f} ms/frame (running {p.ms(total - waits):.0f}, "
          f"waiting {p.ms(waits):.0f}), not sampled {max(0.0, p.frame_ms - p.ms(total)):.0f} ms/frame")
    for path in args.paths:
        n = sum(s[2] for s in mine if any(path in f for f in p.stack(s)))
        print(f"  {p.ms(n):7.1f} ms/frame  {100 * n / max(total, 1):5.1f}%  {path}")


if __name__ == "__main__":
    main()
