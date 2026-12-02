"""Frame times over a run, in steps: where loading ends and play starts, for the start second of the other reports.

    python3 -I tools/profiling/pe_frames.py <capture dir> [--step 10]

Per step: presents, median and worst frame time. Only frames.tsv is read, so it is instant.
"""
import argparse
import importlib.util
import os
import statistics

_spec = importlib.util.spec_from_file_location(
    "pe_profile", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pe_profile.py"))
pe_profile = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe_profile)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", help="capture folder or its profile folder")
    ap.add_argument("--step", type=float, default=10.0, help="seconds per line")
    args = ap.parse_args()
    folder = args.profile
    if os.path.isdir(os.path.join(folder, "profile")):
        folder = os.path.join(folder, "profile")
    presents = [int(r[1]) for r in pe_profile.pm.read_tsv(os.path.join(folder, "frames.tsv"))]
    if len(presents) < 2:
        raise SystemExit(f"{folder}: fewer than two presents in frames.tsv")
    first = presents[0]
    steps = {}
    for a, b in zip(presents, presents[1:]):
        steps.setdefault(int((a - first) / pe_profile.QPC // args.step), []).append((b - a) / pe_profile.QPC * 1000)
    print(f"{len(presents)} presents over {(presents[-1] - first) / pe_profile.QPC:.0f} s")
    for k in sorted(steps):
        ms = steps[k]
        print(f"{k * args.step:6.0f} s  {len(ms):5d} frames  median {statistics.median(ms):7.1f} ms  "
              f"worst {max(ms):7.1f} ms")


if __name__ == "__main__":
    main()
