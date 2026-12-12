# Profiling a run

How to record where a bootytrap run spends its frame time, and how to read the result. Everything here runs on the Linux
host the game runs on (Proton, RADV).

## What records what

A run is profiled from two sides at once:

- **samply** records the Linux side: Wine's Unix code, winevulkan, RADV, the kernel. It cannot unwind from Wine's Unix
  stack back into the PE code that called it, and it does not see the game image (our loader maps it).
- **The PE sampler** (`runtime/diag/pe_sampler.h`, `BOOTYTRAP_PE_SAMPLE_HZ`) runs inside bootytrap and records the PE
  stacks: the game, bootytrap and Wine's PE DLLs, unwound over each module's `.pdata`. It writes
  `captures/<run>/profile/`:
  - `pe-samples.bin`: per sample the thread, the QPC time, a weight and the return addresses, leaf first. The weight
    is the sampler ticks the sample stands for: a waiting thread is sampled only every few ticks with that weight, and a
    thread that could not be stopped in time (Wine defers suspending a thread that is on the Unix side) is sampled when
    it can be, with the ticks it missed;
  - `frames.tsv` (each present and its QPC), `threads.tsv`, `modules.tsv`, `clock.tsv`.

`tools/profiling/profile_merge.py` merges both into one samply profile. The `pe_*.py` reports read the PE side only and
answer most questions without opening a profiler.

## Recording

The runtime must be the frame pointer build (`BOOTYTRAP_FRAME_POINTERS`, on by default in `runtime/CMakeLists.txt`).
Then:

```sh
PROFILE=1 runs/run-wine.sh <name>
```

`PROFILE=1` makes `runs/run-wine.sh` (the Wine build; natively `launcher play --profile samply` is plain samply,
which sees the title's frames directly):

- run the game under `samply record` (1000 Hz);
- turn GPU markers off (they cost frame time); GPU timing (`BOOTYTRAP_GPU_TIME=1`) only with `GPU_TIME=1`, since its
  per-command-buffer query reads took 10-20% of the submit thread (sp519);
- set `BOOTYTRAP_PE_SAMPLE_HZ` to `PE_HZ` (default 100);
- after the run, write `runs/<name>.profile.json.gz` with `profile_merge.py`.

`PROFILE=perf` (natively `launcher play --profile perf`) records with `perf record` instead; `tools/profiling/perf_report.py` reads that.

The run must end with the game exiting or being killed, not samply: samply writes its file only when its child is gone.
The launcher's VRAM guard, `runs/vram-guard.sh` and the no-window check in `run-wine.sh` kill only the game's processes for this reason (sp485: a
`pkill` of everything naming `bootytrap.exe` killed samply too, and the run left no profile).

Warm the shader cache first (`runs/warm-fspx.sh`): pipeline compiles in the first minutes otherwise dominate what is
recorded.

## Reading

Open the merged profile in the Firefox Profiler:

```sh
samply load runs/<name>.profile.json.gz
```

Each sampled Windows thread is a track named `<name> (PE tid N)`. The `Frames` track has a marker per present, and
`Slow frames` one per frame over 50 ms; selecting a marker selects that time in every track.

### The reports

All take the capture folder (`~/Games/leonida-work/captures/<name>`) and a window: `start` seconds after the first
present, to `--end` or the last present. Times are milliseconds per frame over the window, the number to compare frame
time against; percentages are of the thread.

1. **Find the window.** `pe_frames.py` prints frame times in steps. The boot runs at display rate; play starts where
   the median frame time jumps:

   ```sh
   python3 -I tools/profiling/pe_frames.py <capture> --step 10
   ```

2. **Find the threads.** `pe_busy.py` lists threads by how often they are running rather than waiting, with where they
   are. `pe_threads.py` gives the busiest threads' top functions, self and inclusive:

   ```sh
   python3 -I tools/profiling/pe_busy.py <capture> <start>
   python3 -I tools/profiling/pe_threads.py <capture> <start> --top 4
   ```

   The thread that calls `ExecuteCommandLists` (incl. `CommandQueue::ExecuteCommandLists`) is usually the one that sets
   the frame time.

3. **The top list.** `pe_top.py` splits one thread's frame into exclusive buckets, largest first:

   ```sh
   python3 -I tools/profiling/pe_top.py <capture> <start> <tid>
   ```

   A sample goes to the bucket of its innermost frame that matches one (`BUCKETS` in the script, function-name texts
   as the reports print them). Add buckets as the runtime changes; "rest of the thread" is what none matched.

4. **Drill down.** `pe_tree.py` shows what a function spends its time on (callees one level down, leaves under it);
   `pe_ms.py` the time of any set of names:

   ```sh
   python3 -I tools/profiling/pe_tree.py <capture> <start> <tid> flush_window
   python3 -I tools/profiling/pe_ms.py <capture> <start> <tid> read_placed_title upload_title_texture
   ```

### Names

The reports name frames as `profile_merge.py` does: bootytrap through llvm-symbolizer and its PDB, the game from its
`.pdata` (`FUN_<va>`, or the names in `~/Games/leonida-work/ghidra/names.tsv`), Wine's PE DLLs by the nearest export.
A Wine export name is only the nearest one, not the function: `winevulkan.dll!vkGetPrivateData+0xbe` is the return
from winevulkan's Unix call, where the Vulkan calls' driver time lands (`vkQueueSubmit` above all); in the same way
`ntdll.dll!ZwQueryVirtualMemory+0x14` is VirtualQuery's syscall. Search for those, not for the Vulkan function name.
