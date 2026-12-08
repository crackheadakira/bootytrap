"""submit_timeline.py <timeline.tsv> [start] [--end E] [--min-gap MS] [--worst N]: what the GPU waits on.

Reads the file BOOTYTRAP_GPU_TIME=timeline writes into the capture folder (runtime/diag/submit_timeline.h): one line per
command buffer (the title's call, our record start and submit, the hold reason, GPU begin and end) and per present.
Times are seconds after the first present; the window defaults to all of it.

Per frame (present to present) it measures how long no queue had work on the GPU, and names the cause of each idle
stretch from the command buffer that ended it:
  title       the title had not called ExecuteCommandLists for it yet, split (with "ecl" lines) into
                ours:ecl      the title's submit thread was inside an earlier ExecuteCommandLists of ours
                title:lists   its lists were still being recorded (closed after the gap began)
                title:submit  its lists were closed, the title had not submitted them yet
  held:label  called, then held for a label wait until another queue's write was submitted
  held:compile, held:order   held for pipeline compiles / queue order or a fence wait
  recording   called and not held: our replay was recording it
  queued      submitted before the gap began, still waiting (semaphore, sparse bind, driver queue);
              queued:hazard when a slot-31 remap bound after all earlier GPU work came just before it
It also prints per-queue latencies (call to record, record to submit, submit to GPU start, GPU time) and the worst
frames with their idle breakdown.
"""
import argparse
import bisect
import collections
import statistics

REASON = {0: "recording", 1: "held:label", 2: "held:compile", 3: "held:order"}
KIND = {0: "direct", 1: "compute", 2: "copy"}


def load(path):
    cbs, presents, cals, ecls, binds = [], [], [], [], []
    for line in open(path, errors="replace"):
        f = line.rstrip("\n").split("\t")
        if f[0] == "cb" and len(f) == 10:
            cbs.append(dict(queue=f[1], kind=int(f[2]), call=int(f[3]), record=int(f[4]), submit=int(f[5]),
                            reason=int(f[6]), lists=int(f[7]), g0=int(f[8]), g1=int(f[9])))
        elif f[0] == "ecl" and len(f) == 7:
            ecls.append(dict(queue=f[1], enter=int(f[2]), exit=int(f[3]), lists=int(f[4]), first_close=int(f[5]),
                             last_close=int(f[6])))
        elif f[0] == "bind" and len(f) == 5:
            binds.append((int(f[1]), int(f[2]), int(f[3]), int(f[4])))
        elif f[0] == "present" and len(f) == 2:
            presents.append(int(f[1]))
        elif f[0] == "cal" and len(f) == 6:
            gpu, qpc, freq, steady, period = int(f[1]), int(f[2]), int(f[3]), int(f[4]), float(f[5])
            if freq:
                cals.append((gpu, qpc * 1e9 / freq, steady, period))
    return cbs, sorted(presents), cals, sorted(ecls, key=lambda e: e["enter"]), sorted(binds)


def gpu_mapper(cals):
    """GPU ticks to steady ns, from the calibration pair before (or nearest to) the ticks"""
    if not cals:
        raise SystemExit("no calibration lines: the device has no calibrated timestamps with the QPC domain")
    # each pair: the GPU ticks and the steady_clock time read right after them (MSVC's steady_clock counts QPC)
    pairs = sorted((gpu, steady, period) for gpu, _, steady, period in cals)
    keys = [p[0] for p in pairs]

    def to_ns(ticks):
        i = max(0, bisect.bisect_right(keys, ticks) - 1)
        gpu, ns, period = pairs[i]
        return ns + (ticks - gpu) * period
    return to_ns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("timeline")
    ap.add_argument("start", nargs="?", type=float, default=0.0, help="seconds after the first present")
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--min-gap", type=float, default=0.05, help="ms; shorter idle stretches are counted as 'short'")
    ap.add_argument("--worst", type=int, default=10)
    a = ap.parse_args()
    cbs, presents, cals, ecls, binds = load(a.timeline)
    ecl_enters = [e["enter"] for e in ecls]
    hazard_binds = [b[0] for b in binds if b[1]]

    def ecl_at(t):
        """the ExecuteCommandLists of ours running at t, if any (the title calls them from one thread)"""
        i = bisect.bisect_right(ecl_enters, t) - 1
        return ecls[i] if i >= 0 and ecls[i]["enter"] <= t < ecls[i]["exit"] else None
    if not presents or not cbs:
        raise SystemExit("no presents or command buffers in the file")
    to_ns = gpu_mapper(cals)
    for c in cbs:
        c["b"], c["e"] = to_ns(c["g0"]), to_ns(c["g1"])
    t0 = presents[0]
    lo, hi = t0 + a.start * 1e9, t0 + a.end * 1e9
    frames = [(p, q) for p, q in zip(presents, presents[1:]) if p >= lo and q <= hi]
    if not frames:
        raise SystemExit("no frames in the window")
    cbs = [c for c in cbs if c["e"] >= frames[0][0] - 0.5e9 and c["b"] <= frames[-1][1] + 0.5e9]
    cbs.sort(key=lambda c: c["b"])
    starts = [c["b"] for c in cbs]

    # GPU busy intervals: the union over all queues
    busy = []
    for c in cbs:
        if busy and c["b"] <= busy[-1][1]:
            busy[-1][1] = max(busy[-1][1], c["e"])
        else:
            busy.append([c["b"], c["e"]])

    def cause(gap_start, gap_end):
        """the command buffer that ended the gap, and why it had not started earlier"""
        i = bisect.bisect_left(starts, gap_end - 1)
        if i >= len(cbs):
            return "end", None
        c = cbs[i]
        if c["submit"] <= gap_start:
            j = bisect.bisect_left(hazard_binds, c["submit"] - 1e6)
            return ("queued:hazard" if j < len(hazard_binds) and hazard_binds[j] <= gap_end else "queued"), c
        if c["call"] > gap_start:
            if not ecls:
                return "title", c
            if ecl_at(gap_start):
                return "ours:ecl", c
            own = ecl_at(c["call"])
            if own and own["last_close"] > gap_start:
                return "title:lists", c
            return "title:submit", c
        if c["reason"] and c["record"] - c["call"] > 0.1e6:
            return REASON.get(c["reason"], "held:?"), c
        return "recording", c

    busy_ends = [e for _, e in busy]
    per_frame = []
    for p, q in frames:
        idle = collections.Counter()
        gpu = 0.0
        prev_end = p
        for i in range(bisect.bisect_right(busy_ends, p), len(busy)):
            s, e = busy[i]
            if s >= q:
                break
            s, e = max(s, p), min(e, q)
            gpu += e - s
            if s > prev_end:
                gap = (s - prev_end) / 1e6
                idle["short" if gap < a.min_gap else cause(prev_end, s)[0]] += gap
            prev_end = max(prev_end, e)
        if q > prev_end:
            idle[cause(prev_end, q)[0] if (q - prev_end) / 1e6 >= a.min_gap else "short"] += (q - prev_end) / 1e6
        per_frame.append(((q - p) / 1e6, gpu / 1e6, idle))

    n = len(per_frame)
    ft = sorted(f[0] for f in per_frame)
    print(f"{n} frames, {(frames[-1][1] - frames[0][0]) / 1e9:.1f} s: frame mean {statistics.mean(ft):.1f} ms, "
          f"p50 {ft[n // 2]:.1f}, p95 {ft[int(n * .95)]:.1f}, p99 {ft[min(n - 1, int(n * .99))]:.1f}, max {ft[-1]:.1f}")
    print(f"GPU busy (any queue): {statistics.mean(f[1] for f in per_frame):.1f} ms/frame; idle "
          f"{statistics.mean(f[0] - f[1] for f in per_frame):.1f} ms/frame, by what ended the idle stretch:")
    total = collections.Counter()
    for f in per_frame:
        total.update(f[2])
    for k, v in total.most_common():
        print(f"  {v / n:6.2f} ms/frame  {k}")

    print("\nper queue (ms, median / p95): call->record, record->submit, submit->GPU start, GPU time; cbs/frame")
    by_queue = collections.defaultdict(list)
    for c in cbs:
        if frames[0][0] <= c["b"] <= frames[-1][1]:
            by_queue[(c["queue"], c["kind"])].append(c)

    def mp(xs):
        xs = sorted(xs)
        return f"{xs[len(xs) // 2]:6.2f} / {xs[int(len(xs) * .95)]:6.2f}" if xs else "-"
    for (queue, kind), cs in sorted(by_queue.items(), key=lambda x: -len(x[1])):
        print(f"  {queue} {KIND.get(kind, kind):7s} {len(cs) / n:5.1f}/frame  "
              f"hold {mp([(c['record'] - c['call']) / 1e6 for c in cs])}  "
              f"replay {mp([(c['submit'] - c['record']) / 1e6 for c in cs])}  "
              f"queued {mp([(c['b'] - c['submit']) / 1e6 for c in cs])}  "
              f"gpu {mp([(c['e'] - c['b']) / 1e6 for c in cs])}")
        held = collections.Counter(REASON.get(c["reason"], "?") for c in cs if c["reason"])
        if held:
            print("        held: " + ", ".join(f"{k} {v / n:.1f}/frame" for k, v in held.most_common()))

    if ecls:
        inside = [e for e in ecls if frames[0][0] <= e["enter"] <= frames[-1][1]]
        busy_ms = sum(e["exit"] - e["enter"] for e in inside) / 1e6 / n
        waits = sorted((e["enter"] - e["last_close"]) / 1e6 for e in inside if e["last_close"])
        print(f"\nExecuteCommandLists: {len(inside) / n:.1f}/frame, {busy_ms:.1f} ms/frame inside ours; last list closed "
              f"to the call: median {waits[len(waits) // 2]:.2f} ms, p95 {waits[int(len(waits) * .95)]:.2f} ms" if waits else "")
    if binds:
        inside = [b for b in binds if frames[0][0] <= b[0] <= frames[-1][1]]
        print(f"sparse binds: {len(inside) / n:.1f}/frame, {sum(b[1] for b in inside) / n:.2f}/frame after all "
              f"earlier GPU work (hazard)")

    print(f"\nthe {a.worst} slowest frames: frame ms, GPU busy ms, idle by cause")
    for frame_ms, gpu_ms, idle in sorted(per_frame, key=lambda f: -f[0])[:a.worst]:
        print(f"  {frame_ms:7.1f}  {gpu_ms:6.1f}  " + ", ".join(f"{k} {v:.1f}" for k, v in idle.most_common(4)))


if __name__ == "__main__":
    main()
