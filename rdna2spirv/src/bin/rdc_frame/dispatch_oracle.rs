// rdc_frame dispatch-oracle: one dispatch the game captured (BOOTYTRAP_CAPTURE_DISPATCH, captures/<run>/dispatch-
// capture[-k]) run three ways on the captured memory: its translation in the SPIR-V interpreter, the console's own code
// on the GPU (hw_replay_drm), and the translation on the GPU (--features gpu). Each side's written memory is compared
// with the others (docs/oracle_diff.md, "Captured dispatches").
//
//   rdc_frame dispatch-oracle <shaders dir> <capture dir> [--index <index.json>] [--dry] [--cpu-only]
//                             [--list-pages <file>] [--diff-out <file>]
//                             [--keep-images] [--groups N] [--serve [--release]]
//
// Memory: only the 64 KiB pages the interpreter touches over every workgroup are mapped on the GPU sides, the rest of
// [PRT_LO, PRT_HI) is PRT on both (reads 0, writes dropped). Images: a capture holds no image contents, and its tables
// hold the runtime's RADV descriptors there; the T# slots the shader reads at fixed offsets (the index's table_slots)
// are zeroed on every side, so no image unit touches memory (--keep-images leaves them). A shader that reads T#s out
// of a dynamic array is refused. Append buffers (an atomic counter, records at the slot it hands out) come out in
// wave order, which differs between GPUs: per written 64 KiB page the 16-byte records are compared as a multiset too.

use std::collections::{BTreeMap, BTreeSet};
use victory_shader::hash::HashMap;
use std::path::{Path, PathBuf};

const PAGE: u64 = 65536;
const PRT_LO: u64 = 0x40_0000;
const PRT_HI: u64 = 0x80_0000_0000;
// The translation on the GPU runs with this heap base (push dwords 32..33; its pages at console VA + GPU_HEAP), and the
// PRT window reaches GPU_BELOW under console 0: an address the translation computes below the console's memory (test73
// /75/76: a GatherVBuffer read 176 MiB below the game's heap base faulted) reads 0 there instead of faulting the GPU.
// Above 4 GiB: RADV refuses replay addresses in the low 4 GiB it keeps for its own 32-bit allocations (test76 dry run)
const GPU_HEAP: u64 = 64 << 30;
const GPU_BELOW: u64 = 1 << 30;

struct Range {
    va: u64,
    bytes: u64,
    file: PathBuf,
    label: String,
}

struct Capture {
    hash: String,
    groups: [u32; 3],
    sgprs: Vec<u32>,
    ranges: Vec<Range>, // sorted by va
}

fn read_capture(dir: &Path) -> Result<Capture, String> {
    let text = std::fs::read_to_string(dir.join("dispatch.txt"))
        .map_err(|e| format!("dispatch.txt: {e}"))?;
    let (mut hash, mut groups, mut sgprs, mut ranges) =
        (String::new(), [0u32; 3], Vec::new(), Vec::new());
    for line in text.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        match p.first().copied() {
            Some("shader") if p.len() > 1 => hash = p[1].trim_start_matches("fspx/").to_string(),
            Some("groups") if p.len() >= 4 => {
                for i in 0..3 {
                    groups[i] = p[i + 1].parse().map_err(|_| format!("groups: {line}"))?;
                }
            }
            Some("user_sgprs") => {
                sgprs = p[1..]
                    .iter()
                    .filter_map(|w| u32::from_str_radix(w, 16).ok())
                    .collect();
            }
            Some("range") if p.len() >= 4 => ranges.push(Range {
                va: u64::from_str_radix(p[1], 16).map_err(|_| format!("range: {line}"))?,
                bytes: u64::from_str_radix(p[2], 16).map_err(|_| format!("range: {line}"))?,
                file: dir.join(p[3]),
                label: p[4..].join(" "),
            }),
            _ => {}
        }
    }
    if hash.is_empty() || groups[0] == 0 || sgprs.is_empty() {
        return Err("dispatch.txt has no shader, groups or user_sgprs line".into());
    }
    ranges.sort_by_key(|r| r.va);
    Ok(Capture {
        hash,
        groups,
        sgprs,
        ranges,
    })
}

fn region(cap: &Capture, va: u64) -> String {
    cap.ranges
        .iter()
        .filter(|r| r.va <= va && va < r.va + r.bytes)
        .last()
        .map(|r| format!("{:#x}+{:#x} {}", r.va, va - r.va, r.label))
        .unwrap_or_else(|| "no captured range".into())
}

type Pass = (
    BTreeSet<u64>,
    BTreeMap<u64, Option<Vec<u8>>>,
    BTreeMap<u64, u32>,
);

// The translation in the interpreter over every workgroup: the pages it touches (None: no captured range covers it),
// and what it writes
#[allow(clippy::too_many_arguments)]
fn interpret(
    cap: &Capture,
    module: &std::sync::Arc<rdna2spirv::interp::Module>,
    size: [u32; 3],
    wave: u32,
    groups: u32,
    push: &[u32],
    zero: &[(u64, u64)],
) -> Result<Pass, String> {
    // 1. the translation in the interpreter, every workgroup: the pages it touches, and what it writes
    let touched: std::sync::Arc<std::sync::Mutex<BTreeSet<u64>>> = Default::default();
    let pages_cell: std::sync::Arc<std::sync::Mutex<BTreeMap<u64, Option<Vec<u8>>>>> =
        Default::default();
    // preload lazily through a shared map: the pager closure must be 'static
    let cap_ranges: std::sync::Arc<Vec<(u64, u64, PathBuf)>> = std::sync::Arc::new(
        cap.ranges
            .iter()
            .map(|r| (r.va, r.bytes, r.file.clone()))
            .collect(),
    );
    let zero_arc = std::sync::Arc::new(zero.to_vec());
    let files: std::sync::Arc<std::sync::Mutex<HashMap<PathBuf, std::sync::Arc<Vec<u8>>>>> =
        Default::default();
    let interp_written: BTreeMap<u64, u32>;
    {
        use rdna2spirv::interp::{Config, Run, SharedMemory};
        let mem = std::sync::Arc::new(SharedMemory::default());
        // Groups run on every core, each worker taking the next group: they share only thread-safe state (the
        // sharded memory, the page cells, the touched set), and on the GPU they run concurrently too
        let writes_all: std::sync::Mutex<BTreeSet<u64>> = Default::default();
        let failed = std::sync::atomic::AtomicU32::new(0);
        let next = std::sync::atomic::AtomicU32::new(0);
        let finished = std::sync::atomic::AtomicU32::new(0);
        let t0 = std::time::Instant::now();
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(groups.max(1) as usize);
        std::thread::scope(|scope| {
        // progress: groups done of all, elapsed, and the time left at the rate so far
        scope.spawn(|| {
            let mut last = std::time::Instant::now();
            while finished.load(std::sync::atomic::Ordering::Relaxed) < groups {
                std::thread::sleep(std::time::Duration::from_millis(200));
                if last.elapsed().as_secs() < 5 {
                    continue;
                }
                last = std::time::Instant::now();
                let done = finished.load(std::sync::atomic::Ordering::Relaxed);
                let secs = t0.elapsed().as_secs_f64();
                let left = if done > 0 { secs / done as f64 * (groups - done) as f64 } else { 0.0 };
                eprintln!("  interpreter: {done} of {groups} groups, {secs:.0} s, about {left:.0} s left");
            }
        });
        for _ in 0..workers {
        scope.spawn(|| loop {
            let g = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if g >= groups {
                break;
            }
            let mut cfg = Config::new(size[0] * size[1] * size[2], wave);
            cfg.group = size;
            let (gx, gy) = (cap.groups[0].max(1), cap.groups[1].max(1));
            cfg.workgroup_id = [g % gx, g / gx % gy, g / (gx * gy)];
            cfg.num_workgroups = [gx, gy, cap.groups[2].max(1)];
            cfg.unmapped_zero = true;
            cfg.push[..40].copy_from_slice(&push[..40]);
            cfg.shared_memory = Some(mem.clone());
            cfg.log_reads = true;
            cfg.max_steps = 20_000_000;
            let (cells, ranges, z, seen, files) = (
                pages_cell.clone(),
                cap_ranges.clone(),
                zero_arc.clone(),
                touched.clone(),
                files.clone(),
            );
            cfg.pager = Some(Box::new(move |a: u64| {
                let p = a & !(PAGE - 1);
                seen.lock().unwrap().insert(p);
                let mut cells = cells.lock().unwrap();
                let b = cells.entry(p).or_insert_with(|| {
                    let mut out = vec![0u8; PAGE as usize];
                    let mut any = false;
                    for (va, bytes, file) in ranges.iter() {
                        if *va >= p + PAGE {
                            break;
                        }
                        if va + bytes <= p {
                            continue;
                        }
                        let data = files
                            .lock()
                            .unwrap()
                            .entry(file.clone())
                            .or_insert_with(|| {
                                std::sync::Arc::new(std::fs::read(file).unwrap_or_default())
                            })
                            .clone();
                        let lo = (*va).max(p);
                        let hi = (va + bytes).min(p + PAGE).min(va + data.len() as u64);
                        if hi > lo {
                            out[(lo - p) as usize..(hi - p) as usize]
                                .copy_from_slice(&data[(lo - va) as usize..(hi - va) as usize]);
                            any = true;
                        }
                    }
                    for &(va, n) in z.iter() {
                        for x in va..va + n {
                            if x & !(PAGE - 1) == p {
                                out[(x - p) as usize] = 0;
                            }
                        }
                    }
                    any.then_some(out)
                });
                b.as_ref().map(|b| {
                    let o = (a & (PAGE - 1)) as usize;
                    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
                })
            }));
            let mut run = Run::new(&module, cfg);
            // a group the interpreter cannot finish (an undefined value from a page still missing) is reported and
            // skipped, so the pages the others read are still asked for
            if let Err(e) = run.run() {
                if failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3 {
                    println!("  group {g}: interpreter: {e}");
                }
            }
            {
                let mut t = touched.lock().unwrap();
                let mut w = writes_all.lock().unwrap();
                for &a in run.writes.borrow().iter() {
                    t.insert(a & !(PAGE - 1));
                    w.insert(a);
                }
            }
            finished.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        });
        }
        });
        let writes = writes_all.into_inner().unwrap();
        let failed = failed.into_inner();
        let all = mem.to_map();
        interp_written = writes
            .iter()
            .filter_map(|a| all.get(a).map(|v| (*a, *v)))
            .collect();
        let t = touched.lock().unwrap();
        let absent = t
            .iter()
            .filter(|p| {
                pages_cell
                    .lock()
                    .unwrap()
                    .get(p)
                    .is_some_and(|b| b.is_none())
            })
            .count();
        println!(
            "interpreter: {groups} groups ({failed} not finished) in {:.1} s, {} pages touched ({absent} not in the capture, read as 0), {} dwords written",
            t0.elapsed().as_secs_f64(),
            t.len(),
            interp_written.len()
        );
    }
    let touched = std::mem::take(&mut *touched.lock().unwrap());
    let pages = std::mem::take(&mut *pages_cell.lock().unwrap());
    Ok((touched, pages, interp_written))
}

pub fn dispatch_oracle(args: &[String]) -> Result<(), String> {
    let tree = Path::new(args.get(1).ok_or("no shaders dir")?);
    let dir = Path::new(args.get(2).ok_or("no capture dir")?);
    let opt = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let flag = |k: &str| args.iter().any(|a| a == k);
    let (dry, cpu_only, keep_images) = (flag("--dry"), flag("--cpu-only"), flag("--keep-images"));
    let cap = read_capture(dir)?;
    let name = cap.hash.clone();
    // every workgroup of the grid, in x-fastest order: the interpreter takes 3-D ids, the GPU sides 1-D dispatches only
    let total = cap.groups[0] * cap.groups[1].max(1) * cap.groups[2].max(1);
    let groups = opt("--groups")
        .and_then(|v| v.parse().ok())
        .unwrap_or(total)
        .min(total);
    if (cap.groups[1] != 1 || cap.groups[2] != 1) && !cpu_only {
        return Err(format!(
            "groups {:?}: only 1-D dispatches are replayed",
            cap.groups
        ));
    }
    let index_path = opt("--index")
        .map(PathBuf::from)
        .unwrap_or(tree.join("spirv/fspx/index.json"));
    let index: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&index_path).map_err(|e| format!("{}: {e}", index_path.display()))?,
    )
    .map_err(|e| e.to_string())?;
    let meta = index
        .get(name.as_str())
        .ok_or(format!("{name} not in {}", index_path.display()))?;
    let job: serde_json::Value = serde_json::from_slice(
        &std::fs::read(tree.join(format!("fspx/fspx/{name}.json")))
            .map_err(|e| format!("{name}.json: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let code = std::fs::read(tree.join(format!("fspx/fspx/{name}.code")))
        .map_err(|e| format!("{name}.code: {e}"))?;
    let spv = std::fs::read(tree.join(format!("spirv/fspx/{name}.spv")))
        .map_err(|e| format!("{name}.spv: {e}"))?;
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let wave = if job["wave32"].as_bool().unwrap_or(false) {
        32
    } else {
        64
    };
    let module = std::sync::Arc::new(rdna2spirv::interp::Module::parse(&words)?);
    let size = crate::run::local_size(&words).ok_or("no LocalSize")?;
    let user_sgprs = job["user_sgprs"].as_u64().unwrap_or(16) as usize;
    let threads: Vec<u64> = job["threads"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .iter()
        .map(|v| v.as_u64().unwrap_or(1))
        .collect();
    let mut sgprs = cap.sgprs.clone();
    sgprs.resize(user_sgprs, 0);
    println!(
        "{name}: {groups} of {} groups, wave{wave}, {} user SGPRs, {} captured ranges",
        cap.groups[0],
        user_sgprs,
        cap.ranges.len()
    );

    // the T# slots read at fixed offsets: zeroed (32 bytes) on every side
    let slots = meta["table_slots"].as_array().cloned().unwrap_or_default();
    let mut zero: Vec<(u64, u64)> = Vec::new();
    // A dynamic array that holds T#s (a descriptor heap): every image-typed 32-byte entry of its captured range is
    // zeroed too, so neither side touches an image. The runtime's heaps hold RADV image descriptors whose addresses
    // are its own device's (test76: 1,509 of the heap's T#s at 0x8001..0x8003_xxxx_xxxx), where the console code's
    // image_stores faulted outside the replay's PRT window. Buffer descriptors stay.
    if !keep_images {
        for s in &slots {
            let holds_images = s["kind"] == "dynamic"
                && s["kinds"].as_array().is_some_and(|k| k.iter().any(|k| k == "tsharp"));
            let Some(r) = s["sgpr"].as_u64() else { continue };
            let Some(&base) = sgprs.get(r as usize) else { continue };
            if !holds_images {
                continue;
            }
            let base = base as u64;
            let mut zeroed = 0u64;
            for range in cap.ranges.iter().filter(|x| x.va <= base && base < x.va + x.bytes) {
                let data = std::fs::read(&range.file).unwrap_or_default();
                let start = (base - range.va) as usize;
                for o in (start..data.len().saturating_sub(31)).step_by(32) {
                    let dword3 = u32::from_le_bytes(data[o + 12..o + 16].try_into().unwrap());
                    if dword3 >> 28 >= 8 {
                        zero.push((range.va + o as u64, 32));
                        zeroed += 1;
                    }
                }
            }
            println!("  dynamic T# array s{r} at {base:#x}: {zeroed} image descriptors zeroed");
        }
    }
    if !keep_images {
        for s in &slots {
            if s["kind"] != "tsharp" {
                continue;
            }
            let (Some(r), Some(o)) = (s["sgpr"].as_u64(), s["offset"].as_u64()) else {
                continue;
            };
            if let Some(&t) = sgprs.get(r as usize) {
                zero.push((t as u64 + o, 32));
                println!("  T# s{r}+{o:#x} at {:#x} zeroed", t as u64 + o);
            }
        }
    }

    // 1. the translation in the interpreter, every workgroup. --serve: the game waits at the captured dispatch
    // (BOOTYTRAP_CAPTURE_SERVE=1, one CAPTURE_DISPATCH entry); the pages the pass read and the capture lacks are
    // asked for in <capture>/need.txt, the game saves them and removes the file, and the pass runs again
    let mut push = vec![0u32; 64];
    push[..user_sgprs.min(32)].copy_from_slice(&sgprs[..user_sgprs.min(32)]);
    let mut cap = cap;
    let mut round = 0;
    let (touched, pages, interp_written) = loop {
        let pass = interpret(&cap, &module, size, wave, groups, &push, &zero)?;
        let absent: Vec<u64> = pass
            .0
            .iter()
            .copied()
            .filter(|p| pass.1.get(p).is_some_and(|b| b.is_none()))
            .collect();
        if !flag("--serve") || absent.is_empty() || round >= 16 {
            // --release: an empty need.txt lets the waiting game go on (to its next capture, or its end)
            if flag("--serve") && flag("--release") {
                let need = dir.join("need.txt");
                std::fs::write(&need, "").map_err(|e| format!("need.txt: {e}"))?;
                let t0 = std::time::Instant::now();
                while need.exists() && t0.elapsed().as_secs() < 60 {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
                println!("released the game");
            }
            break pass;
        }
        round += 1;
        let need = dir.join("need.txt");
        let list: String = absent.iter().map(|p| format!("{p:x}\n")).collect();
        std::fs::write(&need, list).map_err(|e| format!("need.txt: {e}"))?;
        println!(
            "serve round {round}: asked the game for {} pages",
            absent.len()
        );
        let t0 = std::time::Instant::now();
        while need.exists() {
            if t0.elapsed().as_secs() > 300 {
                return Err(
                    "the game did not answer need.txt within 300 s (BOOTYTRAP_CAPTURE_SERVE=1?)"
                        .into(),
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        }
        cap = read_capture(dir)?;
    };
    // --list-pages <file>: every page the translation touched, with where its bytes came from (a captured range, or
    // none: read as 0), to tell memory the dump did not save from addresses that should not be read at all
    if let Some(out) = opt("--list-pages") {
        let mut text = String::new();
        for p in &touched {
            let src = match pages.get(p) {
                Some(Some(_)) => region(&cap, *p),
                Some(None) => "MISSING (read as 0)".to_string(),
                None => "written only".to_string(),
            };
            text += &format!("{p:016x} {src}\n");
        }
        std::fs::write(&out, text).map_err(|e| format!("{out}: {e}"))?;
        println!("pages listed in {out}");
    }
    // RDC_DISPATCH_DUMP=<file>: every dword the interpreter wrote, "<va hex> <value hex>" a line
    if let Ok(path) = std::env::var("RDC_DISPATCH_DUMP") {
        let text: String = interp_written
            .iter()
            .map(|(a, v)| format!("{a:x} {v:08x}\n"))
            .collect();
        std::fs::write(&path, text).map_err(|e| format!("{path}: {e}"))?;
    }
    if cpu_only || std::env::var("RDC_DISPATCH_PAGES").is_ok() {
        for &p in touched.iter() {
            let present = pages.get(&p).is_some_and(|b| b.is_some());
            println!(
                "  page {p:#x}: {}",
                if present {
                    region(
                        &cap,
                        p.max(
                            cap.ranges
                                .iter()
                                .map(|r| r.va)
                                .filter(|&v| v >= p && v < p + PAGE)
                                .min()
                                .unwrap_or(p),
                        ),
                    )
                } else {
                    "not captured".into()
                }
            );
        }
    }
    if cpu_only {
        return Ok(());
    }
    // the pages both GPU sides map: every touched page, zeros where the capture has nothing
    let before: BTreeMap<u64, Vec<u8>> = touched
        .iter()
        .map(|&p| {
            let b = pages.get(&p).cloned().flatten();
            (p, b.unwrap_or_else(|| vec![0u8; PAGE as usize]))
        })
        .collect();
    if let Some((&last, _)) = before.iter().next_back() {
        if last + PAGE > PRT_HI || before.keys().next().is_some_and(|&f| f < PRT_LO) {
            return Err(format!(
                "pages outside [{PRT_LO:#x}, {PRT_HI:#x}): not replayed"
            ));
        }
    }
    let input_bytes =
        |p: u64, k: usize| u32::from_le_bytes(before[&p][4 * k..4 * k + 4].try_into().unwrap());

    #[cfg(feature = "gpu")]
    let dev = crate::gpu::Gpu::new()?;
    #[cfg(feature = "gpu")]
    dev.prt.replace(vec![(GPU_HEAP - GPU_BELOW, PRT_HI + GPU_HEAP)]);
    #[cfg(feature = "gpu")]
    let gpu_push = {
        let mut p = push.clone();
        p[32] = GPU_HEAP as u32;
        p[33] = (GPU_HEAP >> 32) as u32;
        p
    };
    if dry {
        // the translated side's address placement only: nothing bound, nothing submitted
        #[cfg(feature = "gpu")]
        {
            // single-threaded here: the interpreter threads are done
            unsafe { std::env::set_var("RDC_GPU_ADDRESS_DRY", "1") };
            let r = dev.dispatch(&words, &gpu_push, wave, [groups, 1, 1], GPU_HEAP.wrapping_neg(), true, &before, None);
            unsafe { std::env::remove_var("RDC_GPU_ADDRESS_DRY") };
            println!("--dry: {}", r.err().unwrap_or_default());
        }
        println!(
            "--dry: {} pages ({} MiB) would be mapped; nothing submitted",
            before.len(),
            before.len() / 16
        );
        return Ok(());
    }

    // 2. the console code
    let console: BTreeMap<u64, Vec<u8>> = {
        let dir = std::env::temp_dir().join(format!("rdc_dispatch_{}", std::process::id()));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let mut j = format!(
            "rsrc1 {:x}\nrsrc2 {:x}\nthreads {} {} {}\ngroups {groups} 1 1\nwave {wave}\nsgprs",
            job["rsrc1"].as_u64().unwrap_or(0),
            job["rsrc2"].as_u64().unwrap_or(0),
            threads.first().copied().unwrap_or(1),
            threads.get(1).copied().unwrap_or(1),
            threads.get(2).copied().unwrap_or(1)
        );
        for s in &sgprs {
            j += &format!(" {s:x}");
        }
        j.push('\n');
        let mut blob = Vec::with_capacity(before.len() * PAGE as usize);
        for (p, bytes) in &before {
            j += &format!("page {p:x}\n");
            blob.extend_from_slice(bytes);
        }
        j += &format!("prt {PRT_LO:x} {PRT_HI:x}\n");
        std::fs::write(dir.join("job.txt"), j).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("pages.bin"), &blob).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("code.bin"), &code).map_err(|e| e.to_string())?;
        let launcher = std::env::var("RDC_ORACLE_BIN").unwrap_or_else(|_| "hw_replay_drm".into());
        let node = std::env::var("RDC_DRM_NODE").unwrap_or_else(|_| "/dev/dri/renderD128".into());
        let out = std::process::Command::new(&launcher)
            .arg(&dir)
            .arg(&node)
            .env(
                "RDC_ORACLE_TIMEOUT_MS",
                std::env::var("RDC_ORACLE_TIMEOUT_MS").unwrap_or("10000".into()),
            )
            .output()
            .map_err(|e| format!("{launcher}: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "console code failed: {}",
                String::from_utf8_lossy(&out.stderr).trim()
            ));
        }
        let bytes = std::fs::read(dir.join("pages_out.bin")).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_dir_all(&dir);
        before
            .keys()
            .enumerate()
            .map(|(i, &p)| {
                (
                    p,
                    bytes[i * PAGE as usize..(i + 1) * PAGE as usize].to_vec(),
                )
            })
            .collect()
    };
    println!("console code: ran");

    // 3. the translation on the GPU, heap base GPU_HEAP
    #[cfg(not(feature = "gpu"))]
    let translated: Option<BTreeMap<u64, Vec<u8>>> = None;
    #[cfg(feature = "gpu")]
    let translated: Option<BTreeMap<u64, Vec<u8>>> = Some(
        dev.dispatch(&words, &gpu_push, wave, [groups, 1, 1], GPU_HEAP.wrapping_neg(), true, &before, None)?
            .0,
    );

    // the diffs: the console against the interpreter, and against the translation on the GPU
    let rd = |m: &BTreeMap<u64, Vec<u8>>, p: u64, k: usize| {
        u32::from_le_bytes(m[&p][4 * k..4 * k + 4].try_into().unwrap())
    };
    let compare = |label: &str, other: &dyn Fn(u64, usize) -> u32| {
        let (mut written, mut differ, mut shown) = (0u64, 0u64, 0);
        // of the differing dwords: only the console changed it, only the other side did, or both to different values
        let (mut console_only, mut other_only, mut both) = (0u64, 0u64, 0u64);
        // --diff-out <file>: every differing dword, for sorting offline (by resource, by float distance, extra/missing)
        let mut diff_text = String::new();
        let diff_out = opt("--diff-out");
        let mut pages_differ: BTreeSet<u64> = BTreeSet::new();
        for &p in before.keys() {
            for k in 0..(PAGE / 4) as usize {
                let (i, c, o) = (input_bytes(p, k), rd(&console, p, k), other(p, k));
                if c == i && o == i {
                    continue;
                }
                written += 1;
                if c != o {
                    differ += 1;
                    match (c != i, o != i) {
                        (true, false) => console_only += 1,
                        (false, true) => other_only += 1,
                        _ => both += 1,
                    }
                    if diff_out.is_some() {
                        let va = p + 4 * k as u64;
                        diff_text += &format!("{va:x} {i:08x} {c:08x} {o:08x} {}\n", region(&cap, va));
                    }
                    pages_differ.insert(p);
                    if shown < 8 {
                        shown += 1;
                        let va = p + 4 * k as u64;
                        println!(
                            "  {label}: {va:#x} ({}): input {i:08x}, console {c:08x}, {label} {o:08x}",
                            region(&cap, va)
                        );
                    }
                }
            }
        }
        // order-free: per differing page, the 16-byte records each side holds where either changed the page
        let mut multiset_same = 0;
        for &p in &pages_differ {
            let rec = |f: &dyn Fn(usize) -> u32| -> Vec<[u32; 4]> {
                let mut v: Vec<[u32; 4]> = (0..(PAGE / 16) as usize)
                    .map(|r| [f(4 * r), f(4 * r + 1), f(4 * r + 2), f(4 * r + 3)])
                    .collect();
                v.sort();
                v
            };
            if rec(&|k| rd(&console, p, k)) == rec(&|k| other(p, k)) {
                multiset_same += 1;
            }
        }
        println!(
            "{label}: {differ} of {written} written dwords differ from the console, in {} pages; {multiset_same} of those pages hold the same 16-byte records in another order",
            pages_differ.len()
        );
        println!(
            "{label}: of those, {console_only} only the console wrote, {other_only} only the {label} wrote, {both} both wrote differently"
        );
        if let Some(path) = &diff_out {
            match std::fs::write(format!("{path}.{label}"), &diff_text) {
                Ok(()) => println!("{label}: differing dwords in {path}.{label}"),
                Err(e) => println!("{label}: {path}.{label}: {e}"),
            }
        }
    };
    compare("interpreter", &|p, k| {
        interp_written
            .get(&(p + 4 * k as u64))
            .copied()
            .unwrap_or_else(|| input_bytes(p, k))
    });
    if let Some(t) = &translated {
        compare("translated", &|p, k| rd(t, p, k));
    } else {
        println!("translated: build with --features gpu to run the translation on the GPU");
    }
    Ok(())
}
