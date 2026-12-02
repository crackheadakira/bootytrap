"""A thread's frame time split into exclusive buckets, largest first, in ms per frame: the top-N list.

    python3 -I tools/profiling/pe_top.py <capture dir> <start s> <tid> [--end s]

Each sample goes to the bucket of its innermost frame that matches one (BUCKETS: function-name texts as the
symbolizer prints them); the rest is "rest of the thread". "not sampled" is the frame time the PE sampler did not see
on this thread: its time on Wine's and the driver's Unix side (vkQueueSubmit's kernel work, syscalls).
"""
import argparse
import collections
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "pe_profile", os.path.join(os.path.dirname(os.path.abspath(__file__)), "pe_profile.py"))
pe_profile = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pe_profile)

# For the thread that calls ExecuteCommandLists (in sp460-sp462 the game's render thread): extend it as the runtime
# changes; a name no frame has costs nothing
BUCKETS = [
    ("vkQueueSubmit (driver)", ["vkGetPrivateData+0xbe"]),
    ("pipeline library builds (driver)", ["vkCreateComputePipelines", "link_formats"]),
    ("VirtualQuery syscalls", ["ZwQueryVirtualMemory"]),
    ("descriptor heap shadow refresh", ["read_placed_title"]),
    ("texture detile+upload (whole textures)", ["upload_title_texture"]),
    ("streamed texture pages (sparse)", ["sync_sparse_texture"]),
    ("window page copies + hashing", ["copy_window_page", "page_hash", "acquire_page"]),
    ("referenced-page bookkeeping", ["take_pending_references", "note_referenced", "_Hash<"]),
    ("title arena copies", ["sync_title_arena"]),
    ("title mirror copies", ["sync_title_mirror"]),
    ("table scan + merge", ["collect_table_buffers", "sync_tables_buffers"]),
    ("window flush (other)", ["flush_window"]),
    ("replay prepare", ["bootytrap::prepare<"]),
    ("replay emit (recording)", ["bootytrap::emit("]),
    ("held batches / compile waits", ["pump_ready", "release_ready", "pending_compiles", "uncompiled"]),
    ("texture refresh (other)", ["refresh_title_textures"]),
    ("waiting (locks, events)", ["ZwWaitFor", "RtlWaitOnAddress", "ZwDelayExecution"]),
    ("other ExecuteCommandLists", ["ExecuteCommandLists"]),
]


def main():
    ap = argparse.ArgumentParser()
    pe_profile.window_args(ap, tid=True)
    args = ap.parse_args()
    p = pe_profile.Profile(args)
    mine = p.thread(args.tid)
    p.prepare(mine)
    buckets = collections.Counter()
    for s in mine:
        label = "rest of the thread"
        for frame in p.stack(s):
            hit = next((name for name, keys in BUCKETS if any(k in frame for k in keys)), None)
            if hit:
                label = hit
                break
        buckets[label] += s[2]
    rows = [(p.ms(n), name) for name, n in buckets.items()]
    rows.append((max(0.0, p.frame_ms - p.ms(pe_profile.weight(mine))), "not sampled (Wine/driver Unix side)"))
    print(p.header())
    for i, (ms, name) in enumerate(sorted(rows, reverse=True)):
        print(f"{i + 1:2d}. {ms:7.1f} ms  {name}")


if __name__ == "__main__":
    main()
