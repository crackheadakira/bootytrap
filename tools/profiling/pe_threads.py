"""The busiest threads of a profile window, each with its top functions (self and inclusive).

    python3 -I tools/profiling/pe_threads.py <capture dir> [start s] [--end s] [--top 8] [--self 10] [--incl 22]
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
    pe_profile.window_args(ap)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--self", dest="nself", type=int, default=10)
    ap.add_argument("--incl", dest="nincl", type=int, default=22)
    args = ap.parse_args()
    p = pe_profile.Profile(args)
    by = collections.defaultdict(list)
    for s in p.samples:
        if s[3]:
            by[s[0]].append(s)
    print(p.header())
    for tid, samples in sorted(by.items(), key=lambda kv: -sum(s[2] for s in kv[1]))[:args.top]:
        p.prepare(samples)
        weight = sum(s[2] for s in samples)
        selfs, incl = collections.Counter(), collections.Counter()
        for s in samples:
            stack = p.stack(s)
            selfs[stack[0]] += s[2]
            for name in set(stack):
                incl[name] += s[2]
        running = sum(s[2] for s in samples if not pe_profile.waiting(p.stack(s)))
        print(f"\n== tid {tid} {p.thread_names.get(tid, '')}: sampled {p.ms(weight):.0f} ms per frame, running "
              f"{p.ms(running):.0f} ({100 * running / p.rate / p.seconds:.0f}% of a core)")
        for name, w in selfs.most_common(args.nself):
            print(f"  self {100 * w / weight:5.1f}%  {name[:110]}")
        for name, w in incl.most_common(args.nincl):
            print(f"  incl {100 * w / weight:5.1f}%  {name[:110]}")


if __name__ == "__main__":
    main()
