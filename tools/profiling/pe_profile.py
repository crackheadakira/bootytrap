"""Load a bootytrap PE-sampler profile (BOOTYTRAP_PE_SAMPLE_HZ) for the pe_*.py reports.

A profile is <capture dir>/profile: frames.tsv (presents, QPC), pe-samples.bin (tid, QPC, weight = the samples a
record stands for, return addresses), threads.tsv, modules.tsv. The window
starts `start` seconds after the first present (the in-game part: frame times drop once the game is in) and ends
`end` seconds after it, or at the last present. QPC runs at 10 MHz under Wine.
"""
import argparse
import collections
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("profile_merge", os.path.join(HERE, "profile_merge.py"))
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)

QPC = 1e7
WAITS = ("Wait", "DelayExecution", "RemoveIoCompletion", "Yield", "Sleep")


def window_args(ap, tid=False):
    ap.add_argument("profile", help="capture folder or its profile folder")
    ap.add_argument("start", type=float, nargs="?", default=0.0, help="seconds after the first present")
    if tid:
        ap.add_argument("tid", type=int, help="Windows thread id (threads.tsv; pe_busy.py lists the busy ones)")
    ap.add_argument("--end", type=float, default=None, help="seconds after the first present (default: last)")
    ap.add_argument("--runtime", default=pm.symbolize.DEFAULT_RUNTIME)
    ap.add_argument("--game", default=pm.symbolize.DEFAULT_GAME)
    ap.add_argument("--names", default=pm.symbolize.DEFAULT_NAMES)
    ap.add_argument("--prefix", default=pm.DEFAULT_PREFIX)


class Profile:
    def __init__(self, args):
        folder = args.profile
        if os.path.isdir(os.path.join(folder, "profile")):
            folder = os.path.join(folder, "profile")
        modules = [{"base": int(r[0], 16), "size": int(r[1], 16), "name": r[2], "path": r[3]}
                   for r in pm.read_tsv(os.path.join(folder, "modules.tsv")) if len(r) >= 4]
        # The runtime the run used: run-game.sh keeps a copy next to a profiled run's capture; the build's current
        # binary names a later build's code wrongly
        runtime = args.runtime
        kept = os.path.join(os.path.dirname(os.path.abspath(folder)), "runtime", "bootytrap.exe")
        if runtime == pm.symbolize.DEFAULT_RUNTIME:
            if os.path.isfile(kept):
                runtime = kept
            elif os.path.isfile(runtime) and os.path.getmtime(runtime) > os.path.getmtime(os.path.join(folder, "frames.tsv")):
                print(f"warning: {runtime} is newer than this profile; its symbols may not match the run",
                      file=sys.stderr)
        self.names = pm.Names(modules, argparse.Namespace(runtime=runtime, game=args.game, names=args.names,
                                                          prefix=args.prefix))
        presents = [int(r[1]) for r in pm.read_tsv(os.path.join(folder, "frames.tsv"))]
        if len(presents) < 2:
            raise SystemExit(f"{folder}: fewer than two presents in frames.tsv")
        lo = presents[0] + args.start * QPC
        hi = presents[0] + args.end * QPC if args.end is not None else presents[-1]
        self.presents = [q for q in presents if lo <= q <= hi]
        if len(self.presents) < 2:
            raise SystemExit(f"fewer than two presents between {args.start} s and the window's end")
        self.frames = len(self.presents) - 1
        first, last = self.presents[0], self.presents[-1]
        self.seconds = (last - first) / QPC
        self.frame_ms = self.seconds / self.frames * 1000
        self.samples = [s for s in pm.read_samples(os.path.join(folder, "pe-samples.bin")) if first <= s[1] <= last]
        counts = collections.Counter()
        for s in self.samples:
            counts[s[0]] += s[2]
        # samples a second of a thread that is always there: the sampler's rate
        self.rate = max(counts.values()) / self.seconds if counts else 1.0
        self.thread_names = {int(r[0]): (r[1] if len(r) > 1 else "")
                             for r in pm.read_tsv(os.path.join(folder, "threads.tsv"))}
        self._stacks = {}

    def thread(self, tid):
        return [s for s in self.samples if s[0] == tid and s[3]]

    def stack(self, sample):
        """Frame names, leaf first."""
        key = id(sample)
        if key not in self._stacks:
            self._stacks[key] = [self.names.name(pc, i == 0)[0] for i, pc in enumerate(sample[3])]
        return self._stacks[key]

    def prepare(self, samples, depth=None):
        self.names.prepare([pc for s in samples for pc in (s[3][:depth] if depth else s[3])])

    def ms(self, count):
        """Samples of one thread (weights summed) as milliseconds per frame."""
        return count / self.rate / self.frames * 1000

    def header(self):
        return (f"window {self.seconds:.0f} s, {self.frames} frames, {self.frame_ms:.0f} ms per frame; "
                f"sampler {self.rate:.0f}/s")


def weight(samples):
    return sum(s[2] for s in samples)


def waiting(stack):
    return bool(stack) and any(k in stack[0] for k in WAITS)
