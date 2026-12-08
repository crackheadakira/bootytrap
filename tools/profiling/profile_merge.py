"""Merge bootytrap's PE stack samples and frame marks into a samply profile.

    python3 -I tools/profiling/profile_merge.py <samply profile.json.gz> <capture dir or its profile dir> -o <merged.json.gz>
                                      [--runtime bootytrap.exe] [--game exe] [--names names.tsv] [--prefix wineprefix]

samply (run-game.sh PROFILE=1) records the Linux side of the run; bootytrap's PE sampler (diag/pe_sampler.h,
BOOTYTRAP_PE_SAMPLE_HZ) records PE stacks that samply cannot unwind into. This adds:

- one thread per sampled Windows thread, "<name> (PE tid N)", its frames already named: the game from its .pdata
  table (FUN_<va>, or ~/Games/leonida-work/ghidra/names.tsv), bootytrap through llvm-symbolizer and its PDB, Wine's PE
  DLLs by their nearest export;
- a "Frames" thread whose markers are the presented frames (frame number, duration), and "Slow frames" for those over
  50 ms: selecting one in the Firefox Profiler selects that time in every thread;
- names for samply's own frames that fall in the game image (samply cannot see that image: our loader maps it).

The two clocks are paired through the sync files the sampler maps (bootytrap-sync-<QPC>.bin): samply records each
mapping at its own time. Open the result with `samply load <merged.json.gz>`.
"""
import argparse
import bisect
import gzip
import importlib.util
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("symbolize", os.path.join(HERE, "..", "symbolize.py"))
symbolize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(symbolize)

SYNC = re.compile(r"bootytrap-sync-(-?\d+)\.bin")
DEFAULT_PREFIX = os.path.expanduser("~/.local/share/bootytrap-proton/pfx")
DEFAULT_PROTON = os.path.expanduser("~/Games/leonida-work/proton-11-placed")


def read_tsv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return [line.rstrip("\n").split("\t") for line in f if line.strip()]


def read_samples(path):
    # Records: u32 tid, u32 depth, i64 QPC, u64 weight (ticks the sample stands for), depth u64 return addresses
    samples = []
    with open(path, "rb") as f:
        data = f.read()
    at = 0
    while at + 24 <= len(data):
        tid, depth = struct.unpack_from("<II", data, at)
        qpc, cpu = struct.unpack_from("<qQ", data, at + 8)
        at += 24
        if depth > 256 or at + 8 * depth > len(data):
            break
        pcs = struct.unpack_from("<%dQ" % depth, data, at)
        at += 8 * depth
        samples.append((tid, qpc, cpu, pcs))
    return samples


def linux_path(wine_path, prefix):
    p = wine_path.replace("\\", "/")
    if len(p) > 1 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:]
        if drive == "z":
            return rest
        return os.path.join(prefix, "drive_%s" % drive) + rest
    return p


def pe_exports(path):
    """Sorted (rva, name) of a PE file's named exports; [] when it has none or is unreadable."""
    try:
        with open(path, "rb") as f:
            data = f.read()
        pe = struct.unpack_from("<I", data, 0x3C)[0]
        if data[pe:pe + 4] != b"PE\0\0":
            return []
        sections = struct.unpack_from("<H", data, pe + 6)[0]
        optional_size = struct.unpack_from("<H", data, pe + 20)[0]
        optional = pe + 24
        magic = struct.unpack_from("<H", data, optional)[0]
        dirs = optional + (112 if magic == 0x20B else 96)
        export_rva, export_size = struct.unpack_from("<II", data, dirs)
        table = []
        for i in range(sections):
            s = optional + optional_size + i * 40
            vsize, va, raw_size, raw = struct.unpack_from("<IIII", data, s + 8)
            table.append((va, max(vsize, raw_size), raw))

        def off(rva):
            for va, size, raw in table:
                if va <= rva < va + size:
                    return raw + rva - va
            return None

        e = off(export_rva)
        if not export_rva or e is None:
            return []
        n_functions, n_names, functions, names, ordinals = struct.unpack_from("<IIIII", data, e + 20)
        out = []
        for i in range(n_names):
            name_rva = struct.unpack_from("<I", data, off(names) + 4 * i)[0]
            ordinal = struct.unpack_from("<H", data, off(ordinals) + 2 * i)[0]
            rva = struct.unpack_from("<I", data, off(functions) + 4 * ordinal)[0]
            if export_rva <= rva < export_rva + export_size:
                continue  # a forwarder
            o = off(name_rva)
            end = data.index(b"\0", o)
            out.append((rva, data[o:end].decode("ascii", "replace")))
        out.sort()
        return out
    except (OSError, struct.error, ValueError, TypeError):
        return []


class Names:
    """Names return addresses of the PE samples, module by module."""

    def __init__(self, modules, args):
        self.modules = sorted(modules, key=lambda m: m["base"])
        self.bases = [m["base"] for m in self.modules]
        self.game = symbolize.Game(args.game, args.names)
        self.runtime = symbolize.Runtime(args.runtime)
        self.prefix = args.prefix
        self.exports = {}
        self.cache = {}

    def module(self, pc):
        i = bisect.bisect_right(self.bases, pc) - 1
        if i >= 0 and pc < self.modules[i]["base"] + self.modules[i]["size"]:
            return self.modules[i]
        return None

    def prepare(self, pcs):
        """Batch the bootytrap lookups (one llvm-symbolizer run)."""
        rt = set()
        for pc in pcs:
            m = self.module(pc)
            if m and m["name"].lower() == "bootytrap.exe":
                rt.add(pc - m["base"])      # a leaf, looked up as is
                rt.add(pc - 1 - m["base"])  # a return address, looked up one byte back
        self.rt_names = self.runtime.names(sorted(r + 1 for r in rt))  # names() looks up key - 1

    def name(self, pc, leaf):
        key = (pc, leaf)
        if key in self.cache:
            return self.cache[key]
        m = self.module(pc)
        lookup = pc if leaf else pc - 1  # a return address points after its call
        if not m:
            result = ("0x%x" % pc, "?")
        else:
            rva = lookup - m["base"]
            lname = m["name"].lower()
            if lname == "game_scarlett_master.exe":
                n = self.game.name(rva)
                result = ((n.split("+")[0] if n else "game+%x" % rva), "game")
            elif lname == "bootytrap.exe":
                n = self.rt_names.get(rva + 1)
                result = ((n.split(" (")[0].split(" <- ")[-1] if n else "rt+%x" % rva), "bootytrap")
            else:
                if m["name"] not in self.exports:
                    path = linux_path(m["path"], self.prefix)
                    if not os.path.exists(path):
                        alt = os.path.join(DEFAULT_PROTON, "files/lib/wine/x86_64-windows", m["name"].lower())
                        path = alt if os.path.exists(alt) else path
                    self.exports[m["name"]] = pe_exports(path)
                ex = self.exports[m["name"]]
                i = bisect.bisect_right(ex, (rva, "￿")) - 1
                # Far from the export below it, the address is in a function the DLL does not export: "~" marks the
                # export name as only the nearest one, not the function
                if i >= 0:
                    far = rva - ex[i][0] > 0x400
                    text = "%s!%s%s+0x%x" % (m["name"], "~" if far else "", ex[i][1], rva - ex[i][0])
                else:
                    text = "%s+0x%x" % (m["name"], rva)
                result = (text, m["name"])
        self.cache[key] = result
        return result


class Clock:
    """QPC -> samply's time (ms), from the sync mappings."""

    def __init__(self, clock_rows, profile):
        self.frequency = None
        qpc_mid = {}
        for row in clock_rows:
            if row[0] == "frequency":
                self.frequency = int(row[1])
            elif row[0] == "sync" and len(row) >= 4:
                m = SYNC.search(row[1])
                if m:
                    qpc_mid[m.group(1)] = (int(row[2]) + int(row[3])) / 2.0
        pairs = []
        for t in profile["threads"]:
            mk, strings = t.get("markers", {}), t.get("stringArray", [])
            for i in range(mk.get("length", 0)):
                data = mk["data"][i]
                if not isinstance(data, dict) or data.get("type") != "mmap":
                    continue
                name = data.get("name")
                text = strings[name] if isinstance(name, int) and name < len(strings) else str(name)
                m = SYNC.search(text or "")
                if m and m.group(1) in qpc_mid:
                    pairs.append((qpc_mid[m.group(1)], mk["startTime"][i]))
        self.pairs = sorted(set(pairs))
        self.qpcs = [p[0] for p in self.pairs]

    def ok(self):
        return self.frequency and self.pairs

    def ms(self, qpc):
        i = max(0, min(len(self.pairs) - 1, bisect.bisect_right(self.qpcs, qpc) - 1))
        q0, t0 = self.pairs[i]
        return t0 + (qpc - q0) * 1000.0 / self.frequency


class ThreadBuilder:
    """A thread in the processed profile format (preprocessedProfileVersion 49) with named frames."""

    def __init__(self, template, name, tid, category):
        self.t = {k: template[k] for k in ("pid", "processName", "processType", "processStartupTime",
                                             "processShutdownTime", "registerTime", "unregisterTime")}
        self.t.update({"name": name, "tid": tid, "isMainThread": False, "pausedRanges": [],
                       "showMarkersInTimeline": True})
        self.category = category
        self.strings, self.string_index = [], {}
        self.funcs, self.func_index = [], {}
        self.resources, self.resource_index = [], {}
        self.stacks, self.stack_index = [], {}
        self.samples = {"stack": [], "time": [], "weight": [], "threadCPUDelta": []}
        self.markers = {"name": [], "startTime": [], "endTime": [], "phase": [], "category": [], "data": []}

    def string(self, s):
        if s not in self.string_index:
            self.string_index[s] = len(self.strings)
            self.strings.append(s)
        return self.string_index[s]

    def resource(self, name):
        if name not in self.resource_index:
            self.resource_index[name] = len(self.resources)
            self.resources.append(self.string(name))
        return self.resource_index[name]

    def func(self, name, module):
        key = (name, module)
        if key not in self.func_index:
            self.func_index[key] = len(self.funcs)
            self.funcs.append((self.string(name), self.resource(module)))
        return self.func_index[key]

    def stack(self, frames):
        """frames: outermost first. Returns the stack index (frame index == func index here)."""
        prefix = None
        for f in frames:
            key = (prefix, f)
            if key not in self.stack_index:
                self.stack_index[key] = len(self.stacks)
                self.stacks.append(key)
            prefix = self.stack_index[key]
        return prefix

    def sample(self, frames, time, weight):
        self.samples["stack"].append(self.stack(frames))
        self.samples["time"].append(time)
        self.samples["weight"].append(int(weight) or 1)
        self.samples["threadCPUDelta"].append(None)

    def marker(self, name, start, end, data=None):
        self.markers["name"].append(self.string(name))
        self.markers["startTime"].append(start)
        self.markers["endTime"].append(end)
        self.markers["phase"].append(1)  # interval
        self.markers["category"].append(self.category)
        self.markers["data"].append(data)

    def build(self):
        n_funcs = len(self.funcs)
        order = sorted(range(len(self.samples["time"])), key=lambda i: self.samples["time"][i])
        self.t["samples"] = {"length": len(order), "weightType": "samples",
                             "stack": [self.samples["stack"][i] for i in order],
                             "time": [self.samples["time"][i] for i in order],
                             "weight": [self.samples["weight"][i] for i in order],
                             "threadCPUDelta": [self.samples["threadCPUDelta"][i] for i in order]}
        self.t["stackTable"] = {"length": len(self.stacks), "prefix": [s[0] for s in self.stacks],
                                "frame": [s[1] for s in self.stacks], "category": [self.category] * len(self.stacks),
                                "subcategory": [0] * len(self.stacks)}
        self.t["frameTable"] = {"length": n_funcs, "address": [-1] * n_funcs, "inlineDepth": [0] * n_funcs,
                                "category": [self.category] * n_funcs, "subcategory": [0] * n_funcs,
                                "func": list(range(n_funcs)), "nativeSymbol": [None] * n_funcs,
                                "innerWindowID": [None] * n_funcs, "implementation": [None] * n_funcs,
                                "line": [None] * n_funcs, "column": [None] * n_funcs}
        self.t["funcTable"] = {"length": n_funcs, "name": [f[0] for f in self.funcs], "isJS": [False] * n_funcs,
                               "relevantForJS": [False] * n_funcs, "resource": [f[1] for f in self.funcs],
                               "fileName": [None] * n_funcs, "lineNumber": [None] * n_funcs,
                               "columnNumber": [None] * n_funcs}
        n_res = len(self.resources)
        self.t["resourceTable"] = {"length": n_res, "lib": [None] * n_res, "name": self.resources,
                                   "host": [None] * n_res, "type": [0] * n_res}
        self.t["nativeSymbols"] = {"length": 0, "address": [], "functionSize": [], "libIndex": [], "name": []}
        m = self.markers
        self.t["markers"] = dict(m, length=len(m["name"]))
        self.t["stringArray"] = self.strings
        return self.t


def name_samply_game_frames(profile, names):
    """samply's frames in the game image have no library: their function names are bare addresses."""
    game = [m for m in names.modules if m["name"].lower() == "game_scarlett_master.exe"]
    if not game:
        return 0
    lo, hi = game[0]["base"], game[0]["base"] + game[0]["size"]
    renamed = 0
    for t in profile["threads"]:
        strings, ff = t["stringArray"], t["funcTable"]
        for i in range(ff["length"]):
            if ff["resource"][i] not in (-1, None):
                continue
            text = strings[ff["name"][i]]
            if not re.fullmatch(r"0x[0-9a-fA-F]+", text or ""):
                continue
            pc = int(text, 16)
            if lo <= pc < hi:
                strings.append("%s (game)" % names.name(pc, False)[0])
                ff["name"][i] = len(strings) - 1
                renamed += 1
    return renamed


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("profile")
    ap.add_argument("capture")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--runtime", default=symbolize.DEFAULT_RUNTIME)
    ap.add_argument("--game", default=symbolize.DEFAULT_GAME)
    ap.add_argument("--names", default=symbolize.DEFAULT_NAMES)
    ap.add_argument("--prefix", default=DEFAULT_PREFIX)
    args = ap.parse_args()

    with gzip.open(args.profile, "rt", encoding="utf-8") as f:
        profile = json.load(f)
    folder = args.capture
    if os.path.isdir(os.path.join(folder, "profile")):
        folder = os.path.join(folder, "profile")

    modules = [{"base": int(r[0], 16), "size": int(r[1], 16), "name": r[2], "path": r[3]}
               for r in read_tsv(os.path.join(folder, "modules.tsv")) if len(r) >= 4]
    names = Names(modules, args)
    samples = read_samples(os.path.join(folder, "pe-samples.bin")) if os.path.exists(
        os.path.join(folder, "pe-samples.bin")) else []
    clock = Clock(read_tsv(os.path.join(folder, "clock.tsv")), profile)
    print("%d PE samples, %d modules, %d clock syncs" % (len(samples), len(modules), len(clock.pairs)))

    renamed = name_samply_game_frames(profile, names)
    print("named %d of samply's game frames" % renamed)

    if samples and not clock.ok():
        sys.exit("no clock syncs matched: the PE samples cannot be placed on samply's timeline")
    if samples:
        main_thread = next((t for t in profile["threads"] if t.get("processName", "").lower().startswith("bootytrap")),
                           profile["threads"][0])
        categories = [c["name"] for c in profile["meta"]["categories"]]
        category = categories.index("User") if "User" in categories else 0
        thread_names = {int(r[0]): (r[1] if len(r) > 1 else "") for r in read_tsv(os.path.join(folder, "threads.tsv"))}
        names.prepare([pc for s in samples for pc in s[3]])
        builders = {}
        for tid, qpc, cpu, pcs in samples:
            b = builders.get(tid)
            if b is None:
                label = "%s (PE tid %d)" % (thread_names.get(tid) or "thread", tid)
                b = builders[tid] = ThreadBuilder(main_thread, label, "pe-%d" % tid, category)
            frames = []
            for depth, pc in enumerate(reversed(pcs)):  # outermost first
                n, module = names.name(pc, depth == len(pcs) - 1)
                frames.append(b.func(n, module))
            b.sample(frames, clock.ms(qpc), cpu)  # the record's weight: ticks this sample stands for
        frames_thread = ThreadBuilder(main_thread, "Frames", "frames", category)
        marks = [(int(r[0]), int(r[1])) for r in read_tsv(os.path.join(folder, "frames.tsv")) if len(r) >= 2]
        for (frame, qpc), (_, next_qpc) in zip(marks, marks[1:]):
            start, end = clock.ms(qpc), clock.ms(next_qpc)
            frames_thread.marker("Frame %d" % (frame + 1), start, end)
            if end - start > 50:
                frames_thread.marker("Slow frame %d (%.0f ms)" % (frame + 1, end - start), start, end)
        profile["threads"].extend(b.build() for b in sorted(builders.values(), key=lambda b: -len(b.samples["time"])))
        profile["threads"].append(frames_thread.build())
        print("added %d PE threads and %d frame markers" % (len(builders), max(0, len(marks) - 1)))

    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(profile, f)
    print("wrote %s: open with `samply load %s`" % (args.out, args.out))


if __name__ == "__main__":
    main()
