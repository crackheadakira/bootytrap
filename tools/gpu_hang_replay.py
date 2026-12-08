"""Replays one workgroup of a translated compute shader on the CPU from a GPU hang dump.

    python3 -I tools/gpu_hang_replay.py <shader.spv | shader.spvasm> <dump dir> [--group N] [--wave 32|64]
                                        [--max-steps N]

The dump is what bootytrap writes with BOOTYTRAP_GPU_MARKERS=1 when the device is lost (captures/<run>/gpu-hang:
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
import replay_images  # noqa: E402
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
ap.add_argument("--serve", action="store_true",
                help="a live capture (BOOTYTRAP_CAPTURE_SERVE=1): ask the waiting game for the missing pages, replay again")
ap.add_argument("--release", action="store_true", help="with --serve: end the waiting game once nothing is missing")
args = ap.parse_args()
wave2.TRACE.update(x for x in args.trace.split(",") if x)
wave2.VALUES.update((x, 0) for x in args.values.split(",") if x)
wave2.TRACE_N = args.count
dump, max_steps = args.dump, args.max_steps

info = {}
ranges = []
buffers = []
for line in open(f"{dump}/dispatch.txt"):
    k, _, rest = line.strip().partition(" ")
    if k == "buffer":
        s_, b_, name = rest.split()[:3]
        buffers.append(((int(s_), int(b_)), name))
    elif k == "range":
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

# Descriptor variables: the buffers dispatch.txt names (the hash table at set 0, binding 2), and the bindless image
# and sampler arrays over the capture's images (tools/replay_images.py)
images = replay_images.Capture(dump)
descriptors = {}
for key, name in buffers:
    data = open(f"{dump}/{name}", "rb").read()
    descriptors[key] = [list(struct.unpack(f"<{len(data) // 4}I", data[: len(data) // 4 * 4]))]
for vid, cls, pointee, _ in mod.globals:
    key = tuple(mod.bindings.get(vid, ()))
    if not key or key in descriptors or cls != "UniformConstant":
        continue
    k = mod.types.get(pointee, ("",))
    if k[0] not in ("rarr", "arr"):
        continue
    e = mod.types.get(k[1], ("",))
    if e[0] != "opaque":
        continue
    if e[1] == "OpTypeSampler":
        array = replay_images.Bindless(images, key[1], "sampler")
    elif e[1] == "OpTypeImage":
        array = replay_images.Bindless(images, key[1], "image", e[2][1], e[2][3] == "1")
    else:
        continue
    array.type_id = k[1]
    descriptors[key] = array
print(f"{len(images.images)} images and {len(images.samplers)} samplers in the capture; "
      f"{len(descriptors)} descriptor variables bound", flush=True)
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
    }, memory=memory, shared=shared, barrier=barrier, descriptors=descriptors, images=images)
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
# What the waves wrote to images (OpImageWrite): the first texels of each lane's writes, as values
writes = [x for w in results if w for x in w.image_writes]
print(len(writes), "image writes")
for lane, ref, coord, value in writes[:args.count * 8]:
    print(f"  lane {lane:2} {ref} at {coord}: {' '.join(f'{v:.6g}' if isinstance(v, float) else f'{v:#x}' for v in value)}")
if images.missing:
    print(f"{len(images.missing)} images the shader read that the capture lacks (table values):",
          " ".join(f"{v:#x}" for v in sorted(images.missing)[:20]))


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
pages = Counter()
for (kind, rid, page), n in seen.items():
    pages[(kind, page)] += n
print(len(pages), "pages outside the dumped ranges; by (kind, console VA page):")
for (kind, page), n in pages.most_common(40):
    print(" ", kind, hex(page), n)

# A live capture: the missing pages are asked of the game that captured the dispatch, and the replay runs again with
# them (up to 8 rounds). An empty need.txt (--release) lets that game end.
if args.serve:
    import os
    import time
    need = f"{dump}/need.txt"
    missing = sorted({page for (_, page) in pages})
    wanted = sorted(images.missing)
    round_ = int(os.environ.get("GPU_HANG_REPLAY_ROUND", "1"))
    if (not missing and not wanted) or round_ >= 8:
        if args.release:
            open(need, "w").close()
        print("nothing missing" if not missing else "8 rounds: stopping", flush=True)
    else:
        with open(need, "w") as f:
            f.write("".join(f"{page:x}\n" for page in missing) + "".join(f"image {v:x}\n" for v in wanted))
        print(f"round {round_}: asked for {len(missing)} page(s) and {len(wanted)} image(s)", flush=True)
        for _ in range(3000):
            if not os.path.exists(need):
                break
            time.sleep(0.2)
        else:
            sys.exit("the captured game did not answer in 10 minutes")
        os.environ["GPU_HANG_REPLAY_ROUND"] = str(round_ + 1)
        os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)
