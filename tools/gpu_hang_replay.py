"""Replays one workgroup of a translated compute shader on the CPU from a GPU hang dump.

    python3 -I tools/gpu_hang_replay.py <shader.spv | shader.spvasm> <dump dir> [--group N] [--wave 32|64]
                                        [--max-steps N]

The dump is what gta6rt writes with BOOTYTRAP_GPU_MARKERS=1 when the device is lost (captures/<run>/gpu-hang:
dispatch.txt and one .bin per memory range the hung dispatch reads). Memory comes from those ranges; the user SGPRs,
heap base and code base become the push constants the translated shader reads. Every wave of the workgroup runs
through tools/spirv_workgroup_interp.py, taking turns at barriers. The report: steps and hottest blocks per wave (a
loop that never ends reaches --max-steps with its blocks on top) and every access outside the dumped ranges.
A .spv is disassembled with spirv-dis --no-header --raw-id, the form the interpreter parses.
"""
import argparse
import os
import struct
import subprocess
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spirv_workgroup_interp as wave2  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("shader", help="the translated shader: .spv or spirv-dis --raw-id text")
ap.add_argument("dump", help="the gpu-hang directory")
ap.add_argument("--group", type=int, default=0, help="the workgroup to replay along X (default 0)")
ap.add_argument("--wave", type=int, default=64, choices=(32, 64), help="the shader's wave size (default 64)")
ap.add_argument("--max-steps", type=int, default=50_000_000, help="per wave (default 50,000,000)")
ap.add_argument("--trace", default="", help="comma-separated ids for the interpreter to trace")
ap.add_argument("--values", default="", help="comma-separated result ids whose first values to print (lowest lane)")
ap.add_argument("--count", type=int, default=6, help="how many values of each traced id to print (default 6)")
args = ap.parse_args()
wave2.TRACE.update(x for x in args.trace.split(",") if x)
wave2.VALUES.update((x, 0) for x in args.values.split(",") if x)
wave2.TRACE_N = args.count
dump, max_steps = args.dump, args.max_steps

info = {}
ranges = []
for line in open(f"{dump}/dispatch.txt"):
    k, _, rest = line.strip().partition(" ")
    if k == "range":
        va, size, name = rest.split()[:3]
        ranges.append((int(va, 16), int(size, 16), name))
    else:
        info[k] = rest
heap_base = int(info["heap_base"], 16)
code_base = int(info["code_base"], 16)
sgprs = [int(x, 16) for x in info["user_sgprs"].split()]
groups = [int(x) for x in info["groups"].split()]

memory = {}
for va, size, name in dict.fromkeys(ranges):
    data = open(f"{dump}/{name}", "rb").read()
    if va % 4:
        continue  # a garbage descriptor's base (unaligned): nothing to load
    base = heap_base + va
    for i, (w,) in enumerate(struct.iter_unpack("<I", data[: len(data) // 4 * 4])):
        if w:
            memory[(base + 4 * i) & 0xFFFFFFFFFFFFFFFF] = w
print(f"{len(memory)} nonzero words loaded from {len(set(ranges))} ranges", flush=True)

spans = sorted((heap_base + va, heap_base + va + size) for va, size, _ in set(ranges))
wave2.WATCH = lambda addr: any(lo <= addr < hi for lo, hi in spans)
push = sgprs + [heap_base & 0xFFFFFFFF, heap_base >> 32, code_base & 0xFFFFFFFF, code_base >> 32]
if args.shader.endswith(".spv"):
    text = subprocess.run(["spirv-dis", "--no-header", "--raw-id", args.shader], check=True, capture_output=True,
                          text=True).stdout
else:
    text = open(args.shader).read()
mod = wave2._Module(text)
local = [int(x) for x in __import__("re").search(r"LocalSize (\d+) (\d+) (\d+)", text).groups()]
threads = local[0] * local[1] * local[2]
WAVE = args.wave
waves = threads // WAVE

# Waves take turns: one runs at a time, and a barrier hands over to the next one waiting.
cond = threading.Condition()
state = {"turn": 0, "arrived": 0, "generation": 0, "live": waves, "barriers": 0}


def take_turn(i):
    with cond:
        cond.wait_for(lambda: state["turn"] == i)


finished = set()


def next_turn(i):
    # the next wave in order that has not finished
    for k in range(1, waves + 1):
        j = (i + k) % waves
        if j not in finished:
            state["turn"] = j
            break
    cond.notify_all()


def barrier(w, members):
    with cond:
        gen = state["generation"]
        state["arrived"] += 1
        if state["arrived"] == state["live"]:
            state["arrived"] = 0
            state["generation"] += 1
            state["barriers"] += 1
        next_turn(w.index)
        cond.wait_for(lambda: state["generation"] != gen and state["turn"] == w.index)


results = [None] * waves
errors = [None] * waves
shared = {}


def run(i):
    take_turn(i)
    w = wave2._Wave(mod, WAVE, push, max_steps, builtins={
        "LocalInvocationId": lambda lane, i=i: (i * WAVE + lane, 0, 0),
        "WorkgroupId": lambda lane: (args.group, 0, 0),
    }, memory=memory, shared=shared, barrier=barrier)
    w.index = i
    results[i] = w
    try:
        w.run()
    except Exception as e:  # noqa: BLE001
        errors[i] = e
        import traceback
        traceback.print_exc()
    with cond:
        finished.add(i)
        state["live"] -= 1
        if state["arrived"] and state["arrived"] == state["live"]:
            state["arrived"] = 0
            state["generation"] += 1
        next_turn(i)


ts = [threading.Thread(target=run, args=(i,)) for i in range(waves)]
for t in ts:
    t.start()
for t in ts:
    t.join()

for i, w in enumerate(results):
    print(f"wave {i}: {w.steps} steps, error: {errors[i]!r}")
    top = sorted(w.block_counts.items(), key=lambda kv: -kv[1])[:8]
    print("  hottest blocks:", top)
print("barriers:", state["barriers"])


def words(va, n):
    return [memory.get(heap_base + va + 4 * k, 0) for k in range(n)]


for va, size, name in dict.fromkeys(ranges):
    if size <= 0x400:
        print(f"{va:011x}: {' '.join(f'{x:08x}' for x in words(va, min(size // 4, 16)))}")

from collections import Counter
seen = Counter()
for kind, rid, addr, lane in wave2.UNKNOWN:
    seen[(kind, rid, ((addr - heap_base) & 0xFFFFFFFFFFFFFFFF) >> 16 << 16)] += 1
print(len(wave2.UNKNOWN), "accesses outside the dumped ranges; by (kind, id, console VA page):")
for k, n in seen.most_common(20):
    print(" ", k[0], k[1], hex(k[2]), n)
