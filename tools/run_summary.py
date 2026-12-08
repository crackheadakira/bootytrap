"""Print a bootytrap run summary, or compare two.

    python3 -I tools/run_summary.py <run> [<run to compare with>]

A run is a summary.json, a folder holding one, or a run name looked up in the capture folders
(~/Games/leonida-work/captures/<name>): the freeze or device-loss package's summary first, then
summary.partial.json (written every 60 s by the runtime, core/run_report.h). With two runs every value is shown
side by side with the change; counters and sections only one run has are marked.
"""
import argparse
import json
import os
import sys

CAPTURES = os.path.expanduser("~/Games/leonida-work/captures")


def find(run):
    if os.path.isfile(run):
        return run
    folders = [run] if os.path.isdir(run) else [os.path.join(CAPTURES, run)]
    for folder in folders:
        for sub in ("stop/summary.json", "freeze/summary.json", "gpu-hang/summary.json", "summary.json",
                    "summary.partial.json"):
            path = os.path.join(folder, sub)
            if os.path.isfile(path):
                return path
    sys.exit("no summary for %s" % run)


def load(run):
    path = find(run)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    data["_path"] = path
    return data


def number(v):
    if isinstance(v, float):
        return "%.2f" % v
    return str(v)


def change(a, b):
    if a is None or b is None:
        return "only one run"
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        d = b - a
        if not a:
            return "%+g" % d if d else ""
        return "%+g (%+.1f%%)" % (d, 100.0 * d / a) if d else ""
    return "" if a == b else "changed"


def table(rows, two):
    width = max([len(r[0]) for r in rows] + [10])
    for row in rows:
        if two:
            print("  %-*s %16s %16s  %s" % (width, row[0], number(row[1]) if row[1] is not None else "-",
                                           number(row[2]) if row[2] is not None else "-", change(row[1], row[2])))
        else:
            print("  %-*s %16s" % (width, row[0], number(row[1])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("other", nargs="?")
    args = ap.parse_args()
    a = load(args.run)
    b = load(args.other) if args.other else None
    runs = [a] + ([b] if b else [])
    for r in runs:
        print("%s: %s, build %s, %.0f s" % (r["_path"], r.get("reason"), r.get("build"), r.get("uptime_s", 0)))
    two = b is not None
    get = lambda r, *keys: (lambda d: d)(  # noqa: E731
        __import__("functools").reduce(lambda d, k: d.get(k) if isinstance(d, dict) else None, keys, r))

    print("frames")
    table([(k, get(a, "frames", k), get(b, "frames", k) if two else None)
           for k in ("count", "avg_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "over_50ms")], two)

    print("fps per 10 s window")
    ta, tb = a.get("fps_per_10s", []), (b.get("fps_per_10s", []) if two else [])
    for i in range(max(len(ta), len(tb))):
        va = ta[i] if i < len(ta) else None
        vb = tb[i] if i < len(tb) else None
        if two:
            print("  %4d s %8s %8s  %s" % (i * 10, number(va) if va is not None else "-",
                                         number(vb) if vb is not None else "-", change(va, vb)))
        else:
            print("  %4d s %8s" % (i * 10, number(va)))

    print("CPU sections (total ms; avg us; max ms)")
    names = list(dict.fromkeys(list(a.get("sections", {})) + (list(b.get("sections", {})) if two else [])))
    rows = []
    for n in names:
        for field in ("total_ms", "avg_us", "max_ms"):
            rows.append(("%s %s" % (n, field), get(a, "sections", n, field), get(b, "sections", n, field) if two else None))
    table(rows, two)

    print("counters")
    names = list(dict.fromkeys(list(a.get("counters", {})) + (list(b.get("counters", {})) if two else [])))
    table([(n, get(a, "counters", n), get(b, "counters", n) if two else None) for n in names], two)

    print("failed or unsupported D3D12 calls")
    names = list(dict.fromkeys(list(a.get("failures", {})) + (list(b.get("failures", {})) if two else [])))
    rows = []
    for n in names:
        fa, fb = get(a, "failures", n), get(b, "failures", n) if two else None
        total = lambda f: (f["failed"] + f["unsupported"]) if f else None  # noqa: E731
        rows.append((n, total(fa), total(fb) if two else None))
    table(rows, two) if rows else print("  none")

    print("switches")
    names = list(dict.fromkeys(list(a.get("env", {})) + (list(b.get("env", {})) if two else [])))
    for n in names:
        va, vb = get(a, "env", n), get(b, "env", n) if two else None
        if two and va != vb:
            print("  %s: %s -> %s" % (n, va, vb))
        elif not two:
            print("  %s=%s" % (n, va))


if __name__ == "__main__":
    main()
