// Replays one workgroup of a translated compute shader from a GPU hang dump (bootytrap with BOOTYTRAP_GPU_MARKERS=1
// writes captures/<run>/gpu-hang: dispatch.txt and one .bin per memory range the hung dispatch reads).
//
//     gpu_hang_replay <shader.spv> <dump dir> [--group N] [--wave 32|64] [--max-steps N] [--find HEX,HEX]
//
// The ranges are loaded at heap base + console VA, the user SGPRs, heap base and code base become the push block,
// and the whole workgroup runs in the SPIR-V interpreter. The report: steps per wave, the hottest blocks (a loop
// that never ends tops them), and every read outside the dumped ranges by console VA page.

use std::collections::BTreeMap;
use victory_shader::hash::HashMap;
use std::process::ExitCode;

use rdna2spirv::interp::{Config, Module, Run};

struct Dump {
    heap_base: u64,
    code_base: u64,
    sgprs: Vec<u32>,
    groups: [u32; 3],
    ranges: Vec<(u64, u64, String)>,
    // descriptor-bound storage buffers (set, binding, file): the bindless descriptor hash table
    buffers: Vec<(u32, u32, String)>,
}

fn hex(s: &str) -> Result<u64, String> {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|e| format!("{s}: {e}"))
}

fn read_dump(dir: &str) -> Result<Dump, String> {
    let text = std::fs::read_to_string(format!("{dir}/dispatch.txt"))
        .map_err(|e| format!("dispatch.txt: {e}"))?;
    let mut info: HashMap<&str, &str> = HashMap::default();
    let mut ranges = Vec::new();
    let mut buffers = Vec::new();
    for line in text.lines() {
        let (k, rest) = line.trim().split_once(' ').unwrap_or((line, ""));
        if k == "buffer" {
            let f: Vec<&str> = rest.split_whitespace().collect();
            if let [set, binding, name, ..] = f.as_slice()
                && let (Ok(set), Ok(binding)) = (set.parse(), binding.parse())
            {
                buffers.push((set, binding, name.to_string()));
            }
        } else if k == "range" {
            let mut f = rest.split_whitespace();
            let (va, size, name) = (f.next(), f.next(), f.next());
            if let (Some(va), Some(size), Some(name)) = (va, size, name) {
                ranges.push((hex(va)?, hex(size)?, name.to_string()));
            }
        } else {
            info.insert(k, rest);
        }
    }
    let field = |k: &str| {
        info.get(k)
            .copied()
            .ok_or(format!("dispatch.txt has no {k}"))
    };
    let sgprs = field("user_sgprs")?
        .split_whitespace()
        .map(|x| hex(x).map(|v| v as u32))
        .collect::<Result<_, _>>()?;
    let g: Vec<u32> = field("groups")?
        .split_whitespace()
        .filter_map(|x| x.parse().ok())
        .collect();
    ranges.sort();
    ranges.dedup();
    Ok(Dump {
        heap_base: hex(field("heap_base")?)?,
        code_base: hex(field("code_base")?)?,
        sgprs,
        groups: [
            g.first().copied().unwrap_or(1),
            g.get(1).copied().unwrap_or(1),
            g.get(2).copied().unwrap_or(1),
        ],
        ranges,
        buffers,
    })
}

// The entry point's LocalSize execution mode
fn local_size(words: &[u32]) -> Option<[u32; 3]> {
    let mut i = 5;
    while i < words.len() {
        let (n, op) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        if n == 0 {
            return None;
        }
        if op == 16 && n >= 6 && words[i + 2] == 17 {
            return Some([words[i + 3], words[i + 4], words[i + 5]]);
        }
        i += n;
    }
    None
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() < 3 {
        eprintln!(
            "usage: gpu_hang_replay <shader.spv> <dump dir> [--group N] [--wave 32|64] [--max-steps N] [--find HEX,HEX] [--trace ID,ID]"
        );
        return ExitCode::from(2);
    }
    let opt = |name: &str, default: u64| {
        argv.iter()
            .position(|a| a == name)
            .and_then(|i| argv.get(i + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (group, wave, max_steps) = (
        opt("--group", 0) as u32,
        opt("--wave", 64) as u32,
        opt("--max-steps", 50_000_000),
    );
    // --find: dword values whose loads are listed with their console VA (where a bad pointer came from)
    let find: Vec<u32> = argv
        .iter()
        .position(|a| a == "--find")
        .and_then(|i| argv.get(i + 1))
        .map(|v| {
            v.split(',')
                .filter_map(|x| u32::from_str_radix(x.trim_start_matches("0x"), 16).ok())
                .collect()
        })
        .unwrap_or_default();
    // --trace: SPIR-V result ids whose values lane 0 gets are printed (decimal ids, as spirv-dis --raw-id shows them)
    let trace: Vec<u32> = argv
        .iter()
        .position(|a| a == "--trace")
        .and_then(|i| argv.get(i + 1))
        .map(|v| {
            v.split(',')
                .filter_map(|x| x.trim_start_matches('%').parse().ok())
                .collect()
        })
        .unwrap_or_default();
    match replay(&argv[1], &argv[2], group, wave, max_steps, find, trace) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gpu_hang_replay: {e}");
            ExitCode::FAILURE
        }
    }
}

fn replay(
    shader: &str,
    dir: &str,
    group: u32,
    wave: u32,
    max_steps: u64,
    find: Vec<u32>,
    trace: Vec<u32>,
) -> Result<(), String> {
    let dump = read_dump(dir)?;
    let bytes = std::fs::read(shader).map_err(|e| format!("{shader}: {e}"))?;
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let module = Module::parse(&words)?;
    let size = local_size(&words).ok_or("no LocalSize")?;
    let threads = size[0] * size[1] * size[2];

    let mut memory = HashMap::default();
    for (va, _, name) in &dump.ranges {
        if va % 4 != 0 {
            continue;
        }
        let data = std::fs::read(format!("{dir}/{name}")).map_err(|e| format!("{name}: {e}"))?;
        let base = dump.heap_base.wrapping_add(*va);
        for (k, c) in data.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes(c.try_into().unwrap());
            if w != 0 {
                memory.insert(base.wrapping_add(4 * k as u64), w);
            }
        }
    }
    println!(
        "{} nonzero words loaded from {} ranges",
        memory.len(),
        dump.ranges.len()
    );

    let mut cfg = Config::new(threads, wave);
    cfg.group = size;
    cfg.workgroup_id = [group, 0, 0];
    cfg.num_workgroups = dump.groups;
    cfg.max_steps = max_steps;
    cfg.unmapped_zero = true;
    // Each bound storage buffer at an address of its own, far from the heap
    for (k, (set, binding, name)) in dump.buffers.iter().enumerate() {
        let data = std::fs::read(format!("{dir}/{name}")).map_err(|e| format!("{name}: {e}"))?;
        let base = 0x7f00_0000_0000u64 + ((k as u64) << 36);
        for (i, c) in data.chunks_exact(4).enumerate() {
            let w = u32::from_le_bytes(c.try_into().unwrap());
            if w != 0 {
                memory.insert(base + 4 * i as u64, w);
            }
        }
        cfg.buffers.insert((*set, *binding), base);
        println!(
            "set {set} binding {binding}: {} bytes from {name}",
            data.len()
        );
    }
    cfg.memory = memory;
    cfg.find = find;
    cfg.trace = trace;
    cfg.stub_images = true; // the dump has no image contents: image reads give zero
    println!("image reads give zero (the dump has no image contents)");
    for (k, &s) in dump.sgprs.iter().take(32).enumerate() {
        cfg.push[k] = s;
    }
    cfg.push[32] = dump.heap_base as u32;
    cfg.push[33] = (dump.heap_base >> 32) as u32;
    cfg.push[34] = dump.code_base as u32;
    cfg.push[35] = (dump.code_base >> 32) as u32;

    let started = std::time::Instant::now();
    let mut run = Run::new(&module, cfg);
    let result = run.run();
    println!(
        "{threads} threads ({}x{}x{}) in waves of {wave}: {} group steps in {:.1} s, {}",
        size[0],
        size[1],
        size[2],
        run.steps,
        started.elapsed().as_secs_f64(),
        match &result {
            Ok(()) => "finished".to_string(),
            Err(e) => format!("stopped: {e}"),
        }
    );
    for (w, s) in run.wave_steps.iter().enumerate() {
        println!("wave {w}: {s} steps");
    }
    let mut hot: Vec<_> = run.block_steps.iter().collect();
    hot.sort_by(|a, b| b.1.cmp(a.1));
    println!("hottest blocks (function, label: lane steps):");
    for ((f, label), n) in hot.iter().take(12) {
        println!("  %{f} %{label}: {n}");
    }

    for (binding, (max, n)) in run.descriptor_indices.borrow().iter() {
        println!("descriptor binding {binding}: {n} accesses, highest index {max} (0x{max:x})");
    }
    for (id, v) in run.traced.borrow().iter() {
        println!("  %{id} = {v}");
    }
    if !run.found.borrow().is_empty() {
        println!("loads of the --find values (console VA, value, lane, block):");
        for &(addr, w, lane, _, label) in run.found.borrow().iter() {
            println!(
                "  {:#013x}: {w:08x} (lane {lane}, block %{label})",
                addr.wrapping_sub(dump.heap_base)
            );
        }
    }
    let spans: Vec<(u64, u64)> = dump
        .ranges
        .iter()
        .map(|(va, size, _)| {
            let lo = dump.heap_base.wrapping_add(*va);
            (lo, lo.wrapping_add(*size))
        })
        .collect();
    let mut pages: BTreeMap<u64, (u64, u32, u32)> = BTreeMap::new();
    for (&addr, &(lane, _, label)) in run.unmapped.borrow().iter() {
        if spans.iter().any(|&(lo, hi)| lo <= addr && addr < hi) {
            continue;
        }
        let page = addr.wrapping_sub(dump.heap_base) >> 16 << 16;
        let e = pages.entry(page).or_insert((0, lane, label));
        e.0 += 1;
    }
    let total: u64 = pages.values().map(|p| p.0).sum();
    println!(
        "{total} dwords read outside the dumped ranges, by console VA page (dwords, first lane):"
    );
    let mut by_count: Vec<_> = pages.into_iter().collect();
    by_count.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (page, (n, lane, label)) in by_count.iter().take(40) {
        println!("  {page:#013x}: {n} (lane {lane}, block %{label})");
    }
    Ok(())
}
