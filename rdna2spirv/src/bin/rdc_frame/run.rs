// rdc_frame replay: runs dispatches of the frame in the interpreter, in frame order, each from the state the capture
// recorded for it (push constants, set 0, memory and images as the frame had them by then, plus what the dispatches
// run before it wrote). Writes of dispatches not run are missing: the report says what each run wrote.

use victory_shader::hash::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use rdna2spirv::interp::{Config, Module, Run, SharedMemory};

use crate::images::{Images, Shared};
use crate::model::{Frame, WriteKind};
use crate::store::Store;

pub const BOUND_BASE: u64 = 0x7f00_0000_0000;

pub fn local_size(words: &[u32]) -> Option<[u32; 3]> {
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

pub(crate) fn uses_raw_image_descriptors(words: &[u32]) -> bool {
    let mut raw_sets = std::collections::BTreeSet::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let opcode = words[i] & 0xFFFF;
        if count == 0 || i + count > words.len() {
            return false;
        }
        if opcode == 11 && count >= 3 {
            let bytes: Vec<u8> = words[i + 2..i + count]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .take_while(|&b| b != 0)
                .collect();
            if bytes == b"Bootytrap.AMD" {
                raw_sets.insert(words[i + 1]);
            }
        } else if opcode == 12
            && count >= 5
            && raw_sets.contains(&words[i + 3])
            && matches!(words[i + 4], 2 | 3)
        {
            return true;
        }
        i += count;
    }
    false
}

// the push block of a recorded command: (start, export buffer) updates applied in order
pub fn push_words(store: &Store, push: &[u8]) -> Vec<u32> {
    let mut bytes = vec![0u8; 256];
    for c in push.chunks_exact(12) {
        let start = u32::from_le_bytes(c[..4].try_into().unwrap()) as usize;
        let b = u64::from_le_bytes(c[4..12].try_into().unwrap());
        if let Ok(data) = std::fs::read(store.path(b)) {
            let end = (start + data.len()).min(bytes.len());
            bytes[start..end].copy_from_slice(&data[..end - start]);
        }
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

// set 0 for the images, its buffer descriptors at addresses of their own
pub fn bind_set0(
    frame: &Frame,
    store: &Store,
    images: &Images,
    set0: u64,
) -> HashMap<(u32, u32), u64> {
    images.set_descriptor_set(set0);
    let mut buffers = HashMap::default();
    store.bound.lock().unwrap().clear();
    if let Some(layout) = frame
        .set_layout
        .get(&set0)
        .and_then(|l| frame.set_layouts.get(l))
    {
        for &(binding, kind, _) in layout {
            if (kind == 6 || kind == 7)
                && let Some(s) = frame.slot(set0, binding, 0)
                && let Some(b) = frame.buffers.get(&s.resource)
            {
                let base = BOUND_BASE + ((binding as u64) << 36);
                let size = if s.range == u64::MAX {
                    b.size.saturating_sub(s.offset)
                } else {
                    s.range
                };
                store
                    .bound
                    .lock()
                    .unwrap()
                    .push((base, s.resource, s.offset, size));
                buffers.insert((0u32, binding), base);
            }
        }
    }
    buffers
}

pub fn module_words(store: &Store, frame: &Frame, module_id: u64) -> Result<Vec<u32>, String> {
    module_words_hint(store, frame, module_id, None)
}

fn module_words_hint(
    store: &Store,
    frame: &Frame,
    module_id: u64,
    name_hint: Option<&str>,
) -> Result<Vec<u32>, String> {
    let code = frame.module_code.get(&module_id).copied().unwrap_or(0);
    let bytes = std::fs::read(store.path(code)).map_err(|e| format!("module {module_id}: {e}"))?;
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    // RDC_SPIRV_OVERRIDE=<dir>: an FSPX program's module replaced by <dir>/<name>.spv (a fixed translation); the
    // name comes from the game's translation in RDC_SHADERS (<shaders dir>)
    if let (Ok(dir), Ok(shaders)) = (
        std::env::var("RDC_SPIRV_OVERRIDE"),
        std::env::var("RDC_SHADERS"),
    ) && let Some(name) = name_hint
        .map(str::to_owned)
        .or_else(|| fspx_name(Path::new(&shaders), &words))
        && let Ok(b) = std::fs::read(Path::new(&dir).join(format!("{name}.spv")))
    {
        if b != bytes {
            println!("  module {module_id}: {name} from {dir}");
        }
        return Ok(b
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect());
    }
    Ok(words)
}

pub struct Options {
    pub dispatches: Vec<u64>,
    // Visit every compute dispatch in capture order. Oracle outputs are carried into the next dispatch.
    pub sweep: bool,
    pub sweep_through: Option<u64>,
    pub groups: Option<(u32, u32)>,
    pub wave: u32,
    pub trace: Vec<u32>,
    pub max_steps: u64,
    // replay state files: start from one, write one after the list
    pub load: Option<PathBuf>,
    pub save: Option<PathBuf>,
    // dispatches on the GPU too, compared; carry: the GPU's result is what the next dispatch sees
    pub gpu: bool,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub gpu_carry: bool,
    // the console's own code for each dispatch on the GPU (tools/hw_oracle/hw_replay_drm), from this shaders folder
    pub oracle: Option<PathBuf>,
}

// worker threads: RDC_THREADS, else every core
pub fn threads() -> usize {
    std::env::var("RDC_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        .max(1)
}

// `f` for each of lo..hi on the worker threads, results in index order
pub fn parallel<T: Send>(lo: u32, hi: u32, f: impl Fn(u32) -> T + Sync) -> Vec<(u32, T)> {
    let next = AtomicU32::new(lo);
    let out = Mutex::new(Vec::new());
    std::thread::scope(|sc| {
        for _ in 0..threads().min(hi.saturating_sub(lo) as usize).max(1) {
            sc.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    let g = next.fetch_add(1, Ordering::Relaxed);
                    if g >= hi {
                        break;
                    }
                    mine.push((g, f(g)));
                }
                out.lock().unwrap().extend(mine);
            });
        }
    });
    let mut v = out.into_inner().unwrap();
    v.sort_by_key(|x| x.0);
    v
}

// a run's config for one workgroup, memory shared with the other runs
#[allow(clippy::too_many_arguments)]
pub fn group_config(
    threads: u32,
    size: [u32; 3],
    o: &Options,
    words: &[u32],
    buffers: &HashMap<(u32, u32), u64>,
    gpu: &Arc<SharedMemory>,
    store: &Arc<Store>,
    images: &Arc<Images>,
) -> Config {
    let mut cfg = Config::new(threads, o.wave);
    cfg.group = size;
    cfg.max_steps = o.max_steps;
    cfg.unmapped_zero = true;
    cfg.buffers = buffers.clone();
    for (k, &w) in words.iter().take(40).enumerate() {
        cfg.push[k] = w;
    }
    cfg.shared_memory = Some(gpu.clone());
    let s = store.clone();
    cfg.pager = Some(Box::new(move |a| s.word(a)));
    cfg.images = Some(Box::new(Shared(images.clone())));
    cfg
}

const STATE_MAGIC: &[u8; 8] = b"RDCSTAT1";

// replayed memory and changed images after chunk `last`
fn save_state(path: &Path, last: u64, gpu: &SharedMemory, images: &Images) -> std::io::Result<()> {
    let mut out = Vec::new();
    out.extend_from_slice(STATE_MAGIC);
    out.extend_from_slice(&last.to_le_bytes());
    let mut mem: Vec<(u64, u32)> = gpu.to_map().into_iter().collect();
    mem.sort();
    out.extend_from_slice(&(mem.len() as u64).to_le_bytes());
    for (a, v) in &mem {
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    let changed = images.changed();
    out.extend_from_slice(&(changed.len() as u64).to_le_bytes());
    for (id, bytes) in &changed {
        out.extend_from_slice(&id.to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, path)?;
    println!(
        "saved state after chunk {last}: {} dwords, {} images, {} MB to {}",
        mem.len(),
        changed.len(),
        out.len() >> 20,
        path.display()
    );
    Ok(())
}

fn load_state(path: &Path, images: &Images) -> Result<(u64, HashMap<u64, u32>), String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 24 || &b[..8] != STATE_MAGIC {
        return Err(format!("{}: not a replay state", path.display()));
    }
    let u64_at = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
    let last = u64_at(8);
    let n = u64_at(16) as usize;
    let mut i = 24;
    let mut mem = HashMap::with_capacity_and_hasher(n, Default::default());
    for _ in 0..n {
        mem.insert(
            u64_at(i),
            u32::from_le_bytes(b[i + 8..i + 12].try_into().unwrap()),
        );
        i += 12;
    }
    let m = u64_at(i) as usize;
    i += 8;
    for _ in 0..m {
        let (id, len) = (u64_at(i), u64_at(i + 8) as usize);
        images.restore(id, b[i + 16..i + 16 + len].to_vec());
        i += 16 + len;
    }
    println!(
        "loaded state after chunk {last}: {} dwords, {m} images from {}",
        mem.len(),
        path.display()
    );
    Ok((last, mem))
}

pub fn replay(xml: PathBuf, o: Options) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let started = std::time::Instant::now();
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let mut o = o;
    let shader_names = o
        .oracle
        .as_deref()
        .map(|dir| event_shader_names(&xml, dir))
        .unwrap_or_default();
    if o.sweep {
        if o.dispatches.is_empty() {
            o.dispatches = frame
                .dispatches
                .iter()
                .map(|d| d.at)
                .chain(frame.draws.iter().map(|d| d.at))
                .filter(|&at| o.sweep_through.is_none_or(|last| at <= last))
                .collect();
            o.dispatches.sort_unstable();
        } else if let Some(last) = o.sweep_through {
            o.dispatches.retain(|&at| at <= last);
        }
    }
    eprintln!(
        "rdc_frame replay: {} dispatches, {} images, {} buffers, {} memories, {} writes in {:.0} s",
        frame.dispatches.len(),
        frame.images.len(),
        frame.buffers.len(),
        frame.memories.len(),
        frame.writes.len(),
        started.elapsed().as_secs_f64()
    );
    // the export buffers these dispatches need for code and push constants
    let mut wanted = Vec::new();
    for d in frame
        .dispatches
        .iter()
        .filter(|d| o.dispatches.contains(&d.at))
    {
        if let Some(m) = frame.pipelines.get(&d.pipeline)
            && let Some(&b) = frame.module_code.get(m)
        {
            wanted.push(b);
        }
        for c in d.push.chunks_exact(12) {
            wanted.push(u64::from_le_bytes(c[4..12].try_into().unwrap()));
        }
    }
    for d in frame.draws.iter().filter(|d| o.dispatches.contains(&d.at)) {
        for (_, m) in frame.gfx_modules(d.pipeline) {
            if let Some(&b) = frame.module_code.get(&m) {
                wanted.push(b);
            }
        }
        for c in d.push.chunks_exact(12) {
            wanted.push(u64::from_le_bytes(c[4..12].try_into().unwrap()));
        }
    }
    crate::xml::extract(&zip, &bufdir, &wanted);
    // everything else small: snapshots, writes (extracted once)
    // RDC_UNZIP_ALL=1: every buffer at once (else each is extracted when first read, store.rs)
    if std::env::var("RDC_UNZIP_ALL").is_ok_and(|v| v == "1") && !bufdir.join(".all").exists() {
        let st = std::process::Command::new("unzip")
            .arg("-qq")
            .arg("-o")
            .arg(&zip)
            .arg("-d")
            .arg(&bufdir)
            .status();
        if st.map(|s| s.success()).unwrap_or(false) {
            let _ = std::fs::write(bufdir.join(".all"), b"");
        }
    }
    let store = Arc::new(Store::new(frame, bufdir));
    let images = Arc::new(Images::new(store.clone(), 0));
    let (mut last, memory) = match &o.load {
        Some(p) => load_state(p, &images)?,
        None => (0, HashMap::default()),
    };
    let gpu = Arc::new(SharedMemory::from_map(memory));
    #[cfg(feature = "gpu")]
    let device = if o.gpu {
        let g = crate::gpu::Gpu::new()?;
        println!("GPU: {}", g.name);
        Some(g)
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    if o.gpu {
        return Err("--gpu needs a build with --features gpu".into());
    }
    // RDC_ZERO=lo-hi[,lo-hi]: console VA ranges (hex) set to zero before the list runs, as if a pass wrote zeros
    if let Ok(ranges) = std::env::var("RDC_ZERO") {
        let hex = |v: &str| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok();
        for r in ranges.split(',') {
            let Some((lo, hi)) = r
                .split_once('-')
                .and_then(|(a, b)| Some((hex(a)?, hex(b)?)))
            else {
                continue;
            };
            let base = store.window_base();
            for a in (lo & !3..hi).step_by(4) {
                gpu.insert(base + a, 0);
            }
            println!(
                "zeroed console VA {lo:#x}..{hi:#x} ({} dwords)",
                (hi - (lo & !3)) / 4
            );
        }
    }
    println!(
        "{} worker threads, console VA 0 at GPU address {:#x}",
        threads(),
        store.window_base()
    );

    // Applying every prior clear is not equivalent to replaying the intervening frame: a later draw/dispatch may
    // have overwritten that image before our selected chunk. Opt in only for image IDs whose captured clear is known
    // to be the correct starting state (comma-separated decimal IDs).
    let replay_clear_images: std::collections::BTreeSet<u64> = std::env::var("RDC_CLEAR_IMAGES")
        .unwrap_or_default()
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    for &at in &o.dispatches {
        // RDC_RERUN=1: chunks before the loaded state run again on top of it (an experiment, out of frame order)
        if at <= last && o.load.is_some() && !std::env::var("RDC_RERUN").is_ok_and(|v| v == "1") {
            println!("chunk {at} is before the loaded state (after chunk {last}): skipped");
            continue;
        }
        let prior = last;
        sync_writes(frame, &gpu, prior, at);
        for clear in frame
            .clear_colors
            .iter()
            .filter(|c| prior < c.at && c.at < at && replay_clear_images.contains(&c.image))
        {
            images.clear_color(clear);
        }
        last = at;
        if let Some(d) = frame.draws.iter().find(|d| d.at == at) {
            images.written.lock().unwrap().clear();
            images.read.lock().unwrap().clear();
            crate::draw::run_draw(frame, &store, &images, &gpu, d, &o)?;
            // RDC_SAVE_TARGETS=<dir>: each color target the draw wrote, as <dir>/<chunk>_<image>.ppm (RGB, 0..1) and
            // <dir>/<chunk>_<image>_a.pgm (alpha)
            if let Ok(dir) = std::env::var("RDC_SAVE_TARGETS") {
                let ids: Vec<(u64, u32)> = images
                    .written
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(k, v)| (*k, v.offsets.first().map(|x| x.1).unwrap_or(0)))
                    .collect();
                for (id, fmt) in ids {
                    let Some((w, h, px)) = images.decode_image(id, fmt) else {
                        continue;
                    };
                    // HDR as v / (1 + v) per channel (Reinhard), integer formats as their raw values' low byte
                    let int = crate::images::is_int(fmt);
                    let q = |v: f32| {
                        if int {
                            (v.to_bits() & 0xFF) as u8
                        } else {
                            let v = v.max(0.0);
                            ((v / (1.0 + v)) * 255.0 + 0.5) as u8
                        }
                    };
                    let mut rgb = format!("P6\n{w} {h}\n255\n").into_bytes();
                    let mut a = format!("P5\n{w} {h}\n255\n").into_bytes();
                    for t in &px {
                        rgb.extend_from_slice(&[q(t[0]), q(t[1]), q(t[2])]);
                        a.push(q(t[3]));
                    }
                    let _ = std::fs::write(format!("{dir}/{at}_{id}.ppm"), rgb);
                    let _ = std::fs::write(format!("{dir}/{at}_{id}_a.pgm"), a);
                }
            }
            report(frame, &images);
            continue;
        }
        let Some(d) = frame.dispatches.iter().find(|d| d.at == at) else {
            println!("no dispatch at chunk {at}");
            continue;
        };
        store.time.set(d.at);
        let words = push_words(&store, &d.push);
        let heap_base = words[32] as u64 | (words[33] as u64) << 32;
        let set0 = d.sets.first().copied().unwrap_or(0);
        let buffers = bind_set0(frame, &store, &images, set0);
        // the shader
        let module_id = frame.pipelines.get(&d.pipeline).copied().unwrap_or(0);
        // a shader the export left out (code over RDOC_SD_BUFFER_MAX): skipped when replaying a list of chunks
        let loaded = module_words_hint(
            &store,
            frame,
            module_id,
            shader_names.get(&at).map(String::as_str),
        )
        .and_then(|spirv| Module::parse(&spirv).map(|m| (m, spirv)));
        let (module, spirv) = match loaded {
            Ok(x) => x,
            Err(e) if o.dispatches.len() > 1 => {
                println!(
                    "== chunk {at}: skipped, module {module_id}: {e} (RDOC_SD_BUFFER_KEEP its code buffer)"
                );
                continue;
            }
            Err(e) => return Err(e),
        };
        let size = local_size(&spirv).ok_or("no LocalSize")?;
        let groups = match d.indirect {
            Some((b, off)) => {
                let g = args(frame, &store, &gpu, b, off, 3);
                [g[0], g[1], g[2]]
            }
            None => d.groups,
        };
        let total = groups[0] * groups[1] * groups[2];
        let (lo, hi) = o.groups.unwrap_or((0, total));
        // the pipeline's required subgroup size, --wave where the capture has none
        let wave = frame
            .pipeline_wave
            .get(&d.pipeline)
            .copied()
            .unwrap_or(o.wave);
        let threads = size[0] * size[1] * size[2];
        println!(
            "== chunk {at}: pipeline {} module {module_id}, wave {wave}, {}x{}x{} groups of {}x{}x{}, heap base {heap_base:#x}, set 0 = {set0}; running groups {lo}..{}",
            d.pipeline,
            groups[0],
            groups[1],
            groups[2],
            size[0],
            size[1],
            size[2],
            hi.min(total)
        );
        println!(
            "  user SGPRs s0..s7: {}",
            words
                .iter()
                .take(8)
                .map(|w| format!("{w:08x}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        images.written.lock().unwrap().clear();
        images.read.lock().unwrap().clear();
        if o.gpu {
            images.begin_dispatch();
        }
        // RDC_READS=1: the memory each dispatch read, by source
        let log_reads =
            o.gpu || o.oracle.is_some() || std::env::var("RDC_READS").is_ok_and(|v| v == "1");
        let before_map = gpu.to_map();
        let before = before_map.len();
        let t0 = std::time::Instant::now();
        let results = parallel(lo, hi.min(total), |g| {
            let mut cfg = group_config(threads, size, &o, &words, &buffers, &gpu, &store, &images);
            cfg.subgroup = wave;
            cfg.workgroup_id = [
                g % groups[0],
                g / groups[0] % groups[1],
                g / (groups[0] * groups[1]),
            ];
            cfg.num_workgroups = groups;
            cfg.trace = if g == lo { o.trace.clone() } else { Vec::new() };
            cfg.log_reads = log_reads;
            let mut run = Run::new(&module, cfg);
            let res = run.run();
            let reads: Vec<(u64, u8)> = run.reads.borrow().iter().map(|(&a, &f)| (a, f)).collect();
            let writes: Vec<u64> = run.writes.borrow().iter().copied().collect();
            let used = std::mem::take(&mut *run.descriptors.borrow_mut());
            (
                run.steps,
                res.err(),
                run.traced.borrow().clone(),
                reads,
                writes,
                used,
            )
        });
        let mut steps = 0u64;
        let mut errors = Vec::new();
        let mut reads = std::collections::BTreeMap::new();
        let mut stores = std::collections::BTreeSet::new();
        // the raw T#s and V#s the shader's instructions used
        let mut used = std::collections::BTreeSet::<Vec<u32>>::new();
        for (g, (st, err, traced, rd, wr, ds)) in results {
            steps += st;
            reads.extend(rd);
            stores.extend(wr);
            used.extend(ds);
            if let Some(e) = err {
                errors.push((g, e));
            }
            if g == lo {
                for (id, v) in traced {
                    println!("  trace %{id} = {v}");
                }
            }
        }
        let now = gpu.to_map();
        println!(
            "  {} lane steps in {:.1} s, {} memory dwords written so far ({} new), {} group errors",
            steps,
            t0.elapsed().as_secs_f64(),
            now.len(),
            now.len().saturating_sub(before),
            errors.len()
        );
        for (g, e) in errors.iter().take(3) {
            println!("  group {g}: {e}");
        }
        if std::env::var("RDC_READS").is_ok_and(|v| v == "1") {
            crate::draw::read_ranges(&reads);
        }
        // the GPU checks only where the interpreter saw all the memory it read: a read of unmapped memory there means
        // the GPU could address memory the job does not bind
        let unmapped = reads
            .values()
            .filter(|&&f| f == rdna2spirv::interp::READ_UNMAPPED)
            .count();
        let gpu_ok = unmapped == 0 && errors.is_empty();
        let uses_descriptors = !images.read.lock().unwrap().is_empty()
            || !images.written.lock().unwrap().is_empty()
            || reads.keys().any(|&a| a >= BOUND_BASE && a < heap_base);
        // the Vulkan runner binds set 0 read-only for buffers: a store to a set 0 buffer stays the interpreter's
        let gpu_ok = gpu_ok && !stores.iter().any(|&a| a < heap_base);
        // Raw T#s and S# name the game session's own images (its RADV allocations, in either bit-46 form), which no
        // job maps: test129 236186 (RTDistantShadowTrace32) faulted the translated side at one and hung the ring.
        // Neither side goes to the GPU until those images are placed.
        let raw_images = uses_raw_image_descriptors(&spirv);
        if raw_images && gpu_ok && (o.gpu || o.oracle.is_some()) {
            println!("  GPU checks skipped: raw image descriptors (game-session texture addresses are not mapped)");
        }
        let gpu_ok = gpu_ok && !raw_images;
        if (o.gpu || o.oracle.is_some()) && !gpu_ok {
            println!(
                "  GPU checks skipped: {unmapped} unmapped reads, {} group errors",
                errors.len()
            );
            // where they were, as console VAs (heap base taken off), page by page
            let mut pages = std::collections::BTreeMap::<u64, usize>::new();
            for (&a, &f) in reads.iter() {
                if f == rdna2spirv::interp::READ_UNMAPPED {
                    *pages
                        .entry(a.wrapping_sub(heap_base) & !0xffff)
                        .or_default() += 1;
                }
            }
            for (page, n) in pages.iter().take(12) {
                println!("    unmapped: console page 0x{page:x}, {n} dwords");
            }
        }
        #[allow(unused_mut)]
        let mut translated: Option<std::collections::BTreeMap<u64, Vec<u8>>> = None;
        #[cfg(feature = "gpu")]
        if let Some(dev) = device.as_ref().filter(|_| gpu_ok) {
            let touched: std::collections::BTreeSet<u64> = job_pages(&reads, &stores)
                .into_iter()
                .filter(|&p| p >= heap_base)
                .collect();
            {
                // read pages below the heap base: the translated job does not map them
                let mut below = std::collections::BTreeMap::<u64, (usize, u8)>::new();
                for (&a, &f) in reads.iter().filter(|(a, _)| **a < heap_base) {
                    let e = below.entry(a & !0xffff).or_default();
                    e.0 += 1;
                    e.1 |= 1 << f;
                }
                if !below.is_empty() {
                    println!("  {} read pages below the heap base (not in the translated job):", below.len());
                    for (p, (n, from)) in below.iter().take(8) {
                        println!("    {p:#x}: {n} dwords, sources {from:#b}");
                    }
                }
            }
            let backing = descriptor_backing_pages(heap_base, &used);
            let pages: std::collections::BTreeSet<u64> = touched
                .iter()
                .copied()
                .chain(backing.iter().copied())
                .collect();
            // Every page is copied into host memory and mapped on the GPU. Data that only looks like descriptors
            // (ScreenProbes_TraceRays' BVH nodes) once added ~400k pages and the host ran out of memory.
            const JOB_LIMIT: usize = 4 << 30;
            if pages.len() * 65536 > JOB_LIMIT {
                println!(
                    "  translated shader on the GPU skipped: {} MiB of pages ({} read or written, {} more from descriptor-like words), over the {} MiB limit",
                    pages.len() * 64 / 1024,
                    touched.len(),
                    pages.len() - touched.len(),
                    JOB_LIMIT >> 20
                );
            } else {
                let set = if uses_descriptors {
                    Some(gpu_set0(frame, &store, &images, set0, false))
                } else {
                    None
                };
                match set {
                    Some(Err(e)) => println!("  translated shader on the GPU skipped: {e}"),
                    set => {
                        let set = set.map(|s| s.unwrap());
                        if (!images.read.lock().unwrap().is_empty()
                            || !images.written.lock().unwrap().is_empty())
                            && set.as_ref().is_none_or(|s| s.images.is_empty())
                            && !uses_raw_image_descriptors(&spirv)
                        {
                            println!(
                                "  translated shader on the GPU skipped: image accesses were not bound to Vulkan images"
                            );
                        } else {
                            match compare_on_gpu(
                                dev,
                                &store,
                                &gpu,
                                &o,
                                wave,
                                &spirv,
                                &words,
                                heap_base,
                                groups,
                                &before_map,
                                &now,
                                &pages,
                                set.as_ref(),
                                &images,
                            ) {
                                Ok(t) => translated = Some(t),
                                Err(e) => println!("  translated shader on the GPU: {e}"),
                            }
                        }
                    }
                }
            }
        }
        // The console shader needs the original grid so group IDs and NumWorkgroups retain capture semantics. When
        // replay selected only some groups, compare only their writes even though the console oracle runs the full grid.
        let whole = lo == 0 && hi.min(total) >= total;
        let partial_oracle = !whole && o.groups.is_some() && !stores.is_empty();
        if o.oracle.is_some() && gpu_ok && !whole && !partial_oracle {
            println!(
                "  console code skipped: the interpreter ran groups {lo}..{} of {total}",
                hi.min(total)
            );
        }
        if o.oracle.is_some() && gpu_ok && partial_oracle {
            println!(
                "  console oracle runs the full grid; comparing only addresses written by the selected interpreter groups"
            );
        }
        if let Some(dir) = o
            .oracle
            .as_ref()
            .filter(|_| gpu_ok && (whole || partial_oracle))
        {
            match compare_with_console(
                dir,
                &store,
                &spirv,
                &words,
                heap_base,
                groups,
                &before_map,
                &now,
                &job_pages(&reads, &stores),
                &reads,
                translated.as_ref(),
                shader_names.get(&at).map(String::as_str),
                &images,
                (!whole).then_some(&stores),
                &used,
            ) {
                Ok(result) => {
                    if o.sweep {
                        if result.ran {
                            println!(
                                "  SWEEP {} {}: {} differing dwords",
                                at,
                                shader_names
                                    .get(&at)
                                    .cloned()
                                    .or_else(|| fspx_name(dir, &spirv))
                                    .unwrap_or_else(|| format!("module-{module_id}")),
                                result.diffs
                            );
                            for (a, v) in result.outputs {
                                gpu.insert(a, v);
                            }
                        } else {
                            println!("  SWEEP {at}: dry run only; no comparison performed");
                        }
                    }
                }
                Err(e) => println!("  console code: {e}"),
            }
        }
        // the dwords this dispatch wrote, read as floats: where an exploded vertex would show
        {
            let mut new: Vec<(u64, u32)> = now
                .iter()
                .filter(|(a, _)| !before_map.contains_key(a))
                .map(|(a, w)| (*a, *w))
                .collect();
            new.sort();
            if !new.is_empty() {
                let (mut nonfinite, mut huge, mut lo, mut hi) =
                    (0u64, 0u64, f32::INFINITY, f32::NEG_INFINITY);
                let mut first_huge = None;
                for &(a, w) in &new {
                    let f = f32::from_bits(w);
                    if !f.is_finite() {
                        nonfinite += 1;
                    } else {
                        if f.abs() > 1.0e4 && f.abs() < 1.0e30 {
                            huge += 1;
                            first_huge.get_or_insert((a, f));
                        }
                        lo = lo.min(f);
                        hi = hi.max(f);
                    }
                }
                let base = store.window_base();
                // RDC_DUMP_WRITES=N: the first N written dwords, hex and float (an output stream's layout)
                if let Some(n) = std::env::var("RDC_DUMP_WRITES")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                {
                    for row in new.iter().take(n).collect::<Vec<_>>().chunks(8) {
                        let a = row[0].0.wrapping_sub(base);
                        let cells: Vec<String> = row
                            .iter()
                            .map(|(_, w)| format!("{w:08x}({:.4})", f32::from_bits(*w)))
                            .collect();
                        println!("    {a:#x}: {}", cells.join(" "));
                    }
                }
                println!(
                    "  wrote {} dwords from {:#x} to {:#x} (console VA): as floats {nonfinite} non-finite, {huge} with |x| > 1e4, range {lo} .. {hi}{}",
                    new.len(),
                    new[0].0.wrapping_sub(base),
                    new[new.len() - 1].0.wrapping_sub(base),
                    first_huge
                        .map(|(a, f)| format!(", first large {f} at {:#x}", a.wrapping_sub(base)))
                        .unwrap_or_default()
                );
            }
        }
        report(frame, &images);
        // RDC_DUMP_AT=<console VA hex>,<dwords>: that memory as the replay has it after each dispatch or draw
        if let Ok(spec) = std::env::var("RDC_DUMP_AT")
            && let Some((va, n)) = spec.split_once(',')
            && let (Ok(va), Ok(n)) = (
                u64::from_str_radix(va.trim_start_matches("0x"), 16),
                n.parse::<u64>(),
            )
        {
            let now = gpu.to_map();
            let addr = store.window_base().wrapping_add(va);
            for row in 0..n.div_ceil(8) {
                let cells: Vec<String> = (0..8.min(n - 8 * row))
                    .map(|k| {
                        let a = addr + 4 * (8 * row + k);
                        format!(
                            "{:08x}",
                            now.get(&a).copied().or_else(|| store.word(a)).unwrap_or(0)
                        )
                    })
                    .collect();
                println!("  at {:#x}: {}", va + 32 * row, cells.join(" "));
            }
        }
    }
    if let Some(p) = &o.save {
        save_state(p, last, &gpu, &images).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    let unsup = images.unsupported.lock().unwrap();
    if !unsup.is_empty() {
        println!(
            "not modelled: {}",
            unsup.iter().cloned().collect::<Vec<_>>().join(", ")
        );
    }
    let missing = store.missing.lock().unwrap();
    if !missing.is_empty() {
        let list: Vec<String> = missing.iter().map(|b| b.to_string()).collect();
        println!(
            "snapshots left out of the export (read as zero), keep them with RDOC_SD_BUFFER_KEEP={}",
            list.join(",")
        );
    }
    let unmapped = store.unmapped.lock().unwrap();
    if !unmapped.is_empty() {
        println!(
            "{} window pages read without a binding (zero)",
            unmapped.len()
        );
    }
    Ok(())
}

pub fn report(frame: &Frame, images: &Images) {
    let mut reads: Vec<_> = images
        .read
        .lock()
        .unwrap()
        .iter()
        .map(|(k, v)| (*k, v.clone()))
        .collect();
    reads.sort_by_key(|x| x.0);
    for ((id, fmt), s) in reads {
        let i = &frame.images[&id];
        println!(
            "  read  image {id} ({}x{}x{} fmt {} layers {}) as fmt {fmt}: {} values, {} non-finite, min {:?} max {:?}",
            i.extent[0],
            i.extent[1],
            i.extent[2],
            i.format,
            i.layers,
            s.texels,
            s.nonfinite,
            s.min,
            s.max
        );
    }
    let mut w: Vec<_> = images
        .written
        .lock()
        .unwrap()
        .iter()
        .map(|(k, v)| (*k, v.texels, v.offsets.first().map(|o| o.1)))
        .collect();
    w.sort_by_key(|x| x.0);
    for (id, texels, wrote_as) in w {
        let i = &frame.images[&id];
        let mut formats: Vec<u32> = frame
            .views
            .values()
            .filter(|v| v.image == id)
            .map(|v| v.format)
            .collect();
        formats.sort();
        formats.dedup();
        println!(
            "  wrote image {id} ({}x{}x{} fmt {} layers {}) as fmt {:?}: {texels} texels",
            i.extent[0], i.extent[1], i.extent[2], i.format, i.layers, wrote_as
        );
        for f in formats {
            if crate::images::is_int(f) {
                continue;
            }
            if let Some(s) = images.redecode(id, f) {
                println!(
                    "      as fmt {f}: {} non-finite, min {:?} max {:?}",
                    s.nonfinite, s.min, s.max
                );
            }
        }
    }
}

// indirect arguments: replayed writes first, then the capture
pub fn args(
    frame: &Frame,
    store: &Store,
    gpu: &SharedMemory,
    buffer: u64,
    offset: u64,
    n: usize,
) -> Vec<u32> {
    let base = frame.buffers.get(&buffer).and_then(|b| b.address);
    let from_capture = store.dwords(buffer, offset, n);
    (0..n)
        .map(|k| {
            base.and_then(|a| gpu.get(a + offset + 4 * k as u64))
                .unwrap_or(from_capture[k])
        })
        .collect()
}

// the transfer commands between two replayed chunks, applied to the replayed writes: a copy carries replayed words
// from its source to its destination, an update or fill (or a copy of capture data) replaces them by the capture's
fn sync_writes(frame: &Frame, gpu: &SharedMemory, from: u64, to: u64) {
    if gpu.is_empty() {
        return;
    }
    let addr = |b: &u64| frame.buffers.get(b).and_then(|b| b.address);
    let forget = |gpu: &SharedMemory, lo: u64, len: u64| {
        if len / 4 > gpu.len() as u64 {
            gpu.retain(|a| a < lo || a >= lo + len);
        } else {
            for k in (0..len).step_by(4) {
                gpu.remove(lo + k);
            }
        }
    };
    let (mut carried, mut dropped) = (0u64, 0usize);
    for w in frame.writes.iter().filter(|w| w.at > from && w.at < to) {
        let before = gpu.len();
        match &w.kind {
            WriteKind::Update {
                buffer,
                offset,
                len,
                ..
            } => {
                if let Some(a) = addr(buffer) {
                    forget(gpu, a + offset, *len);
                }
            }
            WriteKind::Fill {
                buffer,
                offset,
                size,
                ..
            } => {
                if let (Some(a), Some(b)) = (addr(buffer), frame.buffers.get(buffer)) {
                    let size = if *size == u64::MAX {
                        b.size.saturating_sub(*offset)
                    } else {
                        *size
                    };
                    forget(gpu, a + offset, size);
                }
            }
            WriteKind::Copy { src, dst, regions } => {
                let Some(d) = addr(dst) else { continue };
                let s = addr(src);
                for &(so, d_off, size) in regions {
                    let words: Vec<(u64, Option<u32>)> = (0..size)
                        .step_by(4)
                        .map(|k| (d + d_off + k, s.and_then(|s| gpu.get(s + so + k))))
                        .collect();
                    for (a, v) in words {
                        match v {
                            Some(v) => {
                                gpu.insert(a, v);
                                carried += 1;
                            }
                            None => gpu.remove(a),
                        }
                    }
                }
            }
            WriteKind::Memory { .. } => {}
        }
        dropped += before.saturating_sub(gpu.len());
    }
    if carried > 0 || dropped > 0 {
        println!(
            "  transfers before chunk {to}: {carried} replayed dwords copied, {dropped} replaced by capture data"
        );
    }
}

// the dispatch again on the GPU from the memory it started from: the pages it read or wrote, and every dword where the
// GPU's result differs from the interpreter's
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn compare_on_gpu(
    dev: &crate::gpu::Gpu,
    store: &Store,
    gpu: &SharedMemory,
    o: &Options,
    wave: u32,
    spirv: &[u32],
    words: &[u32],
    heap: u64,
    groups: [u32; 3],
    before: &HashMap<u64, u32>,
    after: &HashMap<u64, u32>,
    page_set: &std::collections::BTreeSet<u64>,
    set0: Option<&crate::gpu::Set0>,
    images: &Images,
) -> Result<std::collections::BTreeMap<u64, Vec<u8>>, String> {
    const PAGE: u64 = 65536;
    let pre = |a: u64| {
        before
            .get(&a)
            .copied()
            .or_else(|| store.word(a))
            .unwrap_or(0)
    };
    if std::env::var("RDC_GPU_DRY").is_ok_and(|v| v == "1") {
        let below_heap: Vec<u64> = page_set
            .iter()
            .copied()
            .filter(|&p| p < heap)
            .take(4)
            .collect();
        println!(
            "  translated GPU dry run: no dispatch submitted; {} pages (raw image descriptors: {}, below heap: {:x?})",
            page_set.len(),
            uses_raw_image_descriptors(spirv),
            below_heap
        );
        return Err("RDC_GPU_DRY requested".into());
    }
    let pages: std::collections::BTreeMap<u64, Vec<u8>> = page_set
        .iter()
        .map(|&p| {
            (
                p,
                (0..PAGE / 4)
                    .flat_map(|k| pre(p + 4 * k).to_le_bytes())
                    .collect(),
            )
        })
        .collect();
    // the PRT window as GPU addresses, and 1 GiB below console 0 (an address the translation computes under the
    // console's memory, as dispatch_oracle's GPU_BELOW); the same window in the bit-46-cleared form, where every page
    // is bound a second time (test129 235918: a scalar load through that form faulted the translated side)
    let (lo, hi) = prt_window(heap, page_set.iter().copied());
    let window = (
        heap.wrapping_add(lo).saturating_sub(1 << 30),
        heap.checked_add(hi).unwrap_or(0xffff_ffff_ffff_0000),
    );
    let mut windows = vec![window];
    if window.0 >> 46 & 3 == 3 && window.1 >> 46 & 3 == 3 {
        windows.push((window.0 & !(1u64 << 46), window.1 & !(1u64 << 46)));
    }
    dev.prt.replace(windows);
    dev.bit46_aliases.set(true);
    let t0 = std::time::Instant::now();
    let (out, image_out) = dev.dispatch(
        spirv,
        words,
        wave,
        groups,
        heap,
        uses_raw_image_descriptors(spirv),
        &pages,
        set0,
    )?;
    // the translated dispatch's GPU time, timestamps around it (the console's: hw_replay_drm's gpu_us, below)
    if let Some(us) = dev.last_us.get() {
        println!("  GPU time translated {us:.1} us");
    }
    if let Some(s0) = set0
        && std::env::var("RDC_GPU_SLOTS").is_ok_and(|v| v == "1")
    {
        println!("  set 0 layout {:?}", s0.layout);
        for (b, e, bytes) in &s0.buffers {
            let nz = bytes.chunks_exact(4).filter(|c| c != &[0, 0, 0, 0]).count();
            println!(
                "  buffer binding {b} [{e}]: {} bytes, {nz} non-zero dwords, first {:02x?}",
                bytes.len(),
                &bytes[..bytes.len().min(32)]
            );
        }
        for v in &s0.views {
            let i = &s0.images[v.2];
            println!(
                "  view binding {} [{}]: image {} {:?} fmt {} type {}, view type {} fmt {} mips {}+{} layers {}+{}",
                v.0, v.1, i.id, i.extent, i.format, i.image_type, v.3, v.4, v.5, v.6, v.7, v.8
            );
        }
    }
    if let Some(s0) = set0 {
        println!(
            "  GPU set 0: {} images ({} written), {} views, {} samplers, {} buffers",
            s0.images.len(),
            image_out.len(),
            s0.views.len(),
            s0.samplers.len(),
            s0.buffers.len()
        );
    }
    report_images(images, set0, &image_out);
    let mut diffs = Vec::new();
    let (mut both, mut gpu_only, mut interp_only) = (0u64, 0u64, 0u64);
    for (p, bytes) in &out {
        for k in 0..(PAGE / 4) as usize {
            let a = p + 4 * k as u64;
            let g = u32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().unwrap());
            let before_v = u32::from_le_bytes(pages[p][4 * k..4 * k + 4].try_into().unwrap());
            let interp = after.get(&a).copied().unwrap_or(before_v);
            match (g != before_v, interp != before_v) {
                (true, true) => both += 1,
                (true, false) => gpu_only += 1,
                (false, true) => interp_only += 1,
                _ => {}
            }
            if g != interp {
                diffs.push((a, before_v, interp, g));
            }
        }
    }
    let f = |w: u32| f32::from_bits(w);
    let worst = diffs
        .iter()
        .filter(|d| f(d.2).is_finite() && f(d.3).is_finite())
        .map(|d| (f(d.2) - f(d.3)).abs())
        .fold(0.0f32, f32::max);
    println!(
        "  GPU: {} pages in {:.2} s; changed by both {both}, GPU only {gpu_only}, interpreter only {interp_only}; {} dwords differ (largest float difference {worst})",
        out.len(),
        t0.elapsed().as_secs_f64(),
        diffs.len()
    );
    let base = store.window_base();
    for (a, b, i, g) in diffs.iter().take(
        std::env::var("RDC_GPU_DIFFS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8),
    ) {
        println!(
            "    VA {:#x}: before {b:08x} interpreter {i:08x} ({}) GPU {g:08x} ({})",
            a.wrapping_sub(base),
            f(*i),
            f(*g)
        );
    }
    if o.gpu_carry {
        for (p, bytes) in &out {
            for k in 0..(PAGE / 4) as usize {
                let a = p + 4 * k as u64;
                let g = u32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().unwrap());
                let interp = after.get(&a).copied();
                if Some(g) != interp && (interp.is_some() || g != pre(a)) {
                    gpu.insert(a, g);
                }
            }
        }
    }
    Ok(out)
}

// set 0 as the GPU runner binds it: the captured layout, the slots the interpreter used, images as the dispatch found
// them, the set's buffers from the capture
#[cfg(feature = "gpu")]
pub fn gpu_set0(
    frame: &Frame,
    store: &Store,
    images: &Images,
    set0: u64,
    live: bool,
) -> Result<crate::gpu::Set0, String> {
    use crate::gpu::{GpuImage, Set0};
    let layout = frame
        .set_layout
        .get(&set0)
        .and_then(|l| frame.set_layouts.get(l))
        .ok_or("set 0 has no layout")?
        .clone();
    let kind = |b: u32| layout.iter().find(|l| l.0 == b).map(|l| l.1);
    let mut s = Set0 {
        layout: layout.clone(),
        buffers: Vec::new(),
        live_buffers: Vec::new(),
        images: Vec::new(),
        views: Vec::new(),
        samplers: Vec::new(),
    };
    for &(base, buffer, offset, size) in store.bound.lock().unwrap().iter() {
        let binding = ((base - BOUND_BASE) >> 36) as u32;
        if live {
            s.live_buffers.push((binding, 0, buffer, offset, size));
            continue;
        }
        if size > 512 << 20 {
            return Err(format!("set 0 binding {binding}: {size} bytes"));
        }
        let bytes: Vec<u8> = (0..size / 4)
            .flat_map(|k| {
                store
                    .buffer_word(buffer, offset + 4 * k)
                    .unwrap_or(0)
                    .to_le_bytes()
            })
            .collect();
        s.buffers.push((binding, 0, bytes));
    }
    let written: std::collections::BTreeSet<u64> =
        images.written.lock().unwrap().keys().copied().collect();
    let read: std::collections::BTreeSet<u64> =
        images.read.lock().unwrap().keys().map(|k| k.0).collect();
    let used: Vec<(u32, u64)> = images.used_images.lock().unwrap().iter().copied().collect();
    for (b, e) in used {
        let Some(slot) = frame.slot(set0, b, e) else {
            continue;
        };
        let Some(view) = frame.views.get(&slot.resource) else {
            continue;
        };
        let Some(image) = frame.images.get(&view.image) else {
            continue;
        };
        if !matches!(kind(b), Some(2 | 3)) {
            return Err(format!(
                "binding {b} is descriptor type {:?}, not a sampled or storage image",
                kind(b)
            ));
        }
        let image_type = match view.view_type {
            0 | 4 => 0,
            2 => 2,
            _ => 1,
        };
        let k = match s.images.iter().position(|i| i.id == view.image) {
            Some(k) => k,
            None => {
                let (_, before) = images
                    .bytes_now_and_before(view.image)
                    .ok_or("image without data")?;
                s.images.push(GpuImage {
                    id: view.image,
                    format: image.format,
                    extent: image.extent,
                    mips: image.mips.max(1),
                    layers: image.layers.max(1),
                    image_type,
                    cube: false,
                    // RDC_GPU_POISON=1: images the dispatch writes and does not read start as 0xab bytes, so only texels
                    // the GPU wrote match
                    data: if written.contains(&view.image)
                        && !read.contains(&view.image)
                        && std::env::var("RDC_GPU_POISON").is_ok_and(|v| v == "1")
                    {
                        vec![0xab; before.len()]
                    } else {
                        before
                    },
                    regions: images.layout(view.image),
                    readback: written.contains(&view.image),
                });
                s.images.len() - 1
            }
        };
        if s.images[k].image_type != image_type {
            return Err(format!(
                "image {} viewed as different dimensions",
                view.image
            ));
        }
        s.images[k].cube |= matches!(view.view_type, 3 | 6);
        let mips = if view.mips == u32::MAX || view.mips == 0 {
            image.mips.max(1) - view.base_mip
        } else {
            view.mips
        };
        let layers = if view.layers == u32::MAX || view.layers == 0 {
            image.layers.max(1) - view.base_layer
        } else {
            view.layers
        };
        s.views.push((
            b,
            e as u32,
            k,
            view.view_type,
            view.format,
            view.base_mip,
            mips,
            view.base_layer,
            layers,
        ));
    }
    for &(b, e) in images.used_samplers.lock().unwrap().iter() {
        let Some(slot) = frame.slot(set0, b, e) else {
            continue;
        };
        let Some(sm) = frame.samplers.get(&slot.resource) else {
            continue;
        };
        if kind(b) != Some(0) {
            return Err(format!(
                "sampler binding {b} is descriptor type {:?}",
                kind(b)
            ));
        }
        s.samplers
            .push((b, e as u32, sm.mag, sm.min, sm.mip, sm.address));
    }
    Ok(s)
}

// each image the GPU wrote against the interpreter: over the texels the interpreter wrote, and over all
#[cfg(feature = "gpu")]
pub fn report_images(
    images: &Images,
    set0: Option<&crate::gpu::Set0>,
    image_out: &[(u64, Vec<u8>)],
) -> (u64, u64) {
    let (mut all_same, mut all_differ) = (0u64, 0u64);
    for (id, g) in image_out {
        let Some((now, before)) = images.bytes_now_and_before(*id) else {
            continue;
        };
        // RDC_GPU_DUMP=<dir>: both results of each written image, raw (<id>.gpu, <id>.interp)
        if let Ok(dir) = std::env::var("RDC_GPU_DUMP") {
            let _ = std::fs::write(Path::new(&dir).join(format!("{id}.gpu")), g);
            let _ = std::fs::write(Path::new(&dir).join(format!("{id}.interp")), &now);
            let offs: Vec<u8> = images
                .journal_offsets(*id)
                .iter()
                .flat_map(|o| (*o as u64).to_le_bytes())
                .collect();
            let _ = std::fs::write(Path::new(&dir).join(format!("{id}.wrote")), offs);
            let _ = std::fs::write(Path::new(&dir).join(format!("{id}.before")), &before);
        }
        let img = set0
            .and_then(|s| s.images.iter().find(|i| i.id == *id))
            .unwrap();
        let bpp = crate::images::texel_bytes(img.format).unwrap_or(4);
        let (mut texels, mut differ, mut changed_g, mut changed_i, mut worst) =
            (0u64, 0u64, 0u64, 0u64, 0.0f32);
        let mut first = Vec::new();
        let wrote = images.journal_offsets(*id);
        let (mut w_differ, mut w_same) = (0u64, 0u64);
        let mut w_first = Vec::new();
        for &o in &wrote {
            if o + bpp <= g.len() {
                if g[o..o + bpp] == now[o..o + bpp] {
                    w_same += 1
                } else {
                    w_differ += 1;
                    if w_first.len() < 6 {
                        // the texel's place in the first subresource it falls in
                        let at = img.regions.iter().rev().find(|r| r.2 <= o).map(|r| {
                            let t = (o - r.2) / bpp;
                            let w = r.3[0] as usize;
                            format!(
                                "layer {} mip {} ({}, {})",
                                r.0,
                                r.1,
                                t % w,
                                t / w % r.3[1] as usize
                            )
                        });
                        w_first.push(format!(
                            "{}: before {:?} interpreter {:?} GPU {:?}",
                            at.unwrap_or_default(),
                            crate::images::decode_texel(img.format, &before[o..o + bpp]),
                            crate::images::decode_texel(img.format, &now[o..o + bpp]),
                            crate::images::decode_texel(img.format, &g[o..o + bpp])
                        ));
                    }
                }
            }
        }
        for f in &w_first {
            println!("    written: {f}");
        }
        let unpoisoned = img
            .regions
            .iter()
            .map(|r| r.2..r.2 + (r.3[0] * r.3[1] * r.3[2]) as usize * bpp)
            .flat_map(|r| r.step_by(bpp))
            .filter(|&o| o + bpp <= g.len() && g[o..o + bpp].iter().any(|&b| b != 0xab))
            .count();
        println!(
            "  GPU image {id}: of {} texels the interpreter wrote, {w_same} match, {w_differ} differ; {unpoisoned} texels not 0xab",
            wrote.len()
        );
        for &(layer, mip, off, e) in &img.regions {
            let n = (e[0] * e[1] * e[2]) as usize;
            for t in 0..n {
                let i = off + t * bpp;
                if i + bpp > g.len() {
                    break;
                }
                texels += 1;
                let (gv, iv, bv) = (&g[i..i + bpp], &now[i..i + bpp], &before[i..i + bpp]);
                changed_g += (gv != bv) as u64;
                changed_i += (iv != bv) as u64;
                if gv != iv {
                    differ += 1;
                    let gd = crate::images::decode_texel(img.format, gv);
                    let id_ = crate::images::decode_texel(img.format, iv);
                    for k in 0..4 {
                        let d = (gd[k] - id_[k]).abs();
                        if d.is_finite() {
                            worst = worst.max(d);
                        }
                    }
                    if first.len() < 4 {
                        let w = e[0] as usize;
                        first.push(format!(
                            "layer {layer} mip {mip} ({}, {}, {}): interpreter {:?} GPU {:?}",
                            t % w,
                            t / w % e[1] as usize,
                            t / (w * e[1] as usize),
                            id_,
                            gd
                        ));
                    }
                }
            }
        }
        println!(
            "  GPU image {id} (format {}): {texels} texels, changed by GPU {changed_g}, interpreter {changed_i}; {differ} differ (largest {worst})",
            img.format
        );
        for f in first {
            println!("    {f}");
        }
        all_same += w_same;
        all_differ += w_differ;
    }
    (all_same, all_differ)
}

thread_local!(static FSPX_NAMES: std::cell::RefCell<Option<HashMap<String, String>>> = const { std::cell::RefCell::new(None) });

// the FSPX program a translated module came from: its SPIR-V's sha256 among <shaders>/spirv/fspx/*.spv
pub fn fspx_name(shaders: &Path, spirv: &[u32]) -> Option<String> {
    let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
    let key = crate::xml::sha(&bytes);
    FSPX_NAMES.with(|n| {
        let mut n = n.borrow_mut();
        let map = n.get_or_insert_with(|| {
            let mut m = HashMap::default();
            let dirs = [
                Some(shaders.join("spirv/fspx")),
                std::env::var("RDC_SPIRV_OVERRIDE").ok().map(PathBuf::from),
            ];
            for rd in dirs
                .iter()
                .flatten()
                .filter_map(|d| std::fs::read_dir(d).ok())
            {
                for e in rd.flatten() {
                    let p = e.path();
                    if p.extension().is_some_and(|x| x == "spv")
                        && let Ok(b) = std::fs::read(&p)
                    {
                        m.insert(
                            crate::xml::sha(&b),
                            p.file_stem().unwrap().to_string_lossy().into_owned(),
                        );
                    }
                }
            }
            m
        });
        map.get(&key).cloned()
    })
}

// RenderDoc's event export retains the FSPX hash prefix when a capture's SPIR-V predates the current export.
fn event_shader_names(xml: &Path, shaders: &Path) -> HashMap<u64, String> {
    let mut names = Vec::new();
    if let Ok(entries) = std::fs::read_dir(shaders.join("fspx/fspx")) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "code")
                && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            {
                names.push(stem.to_string());
            }
        }
    }
    let Some(parent) = xml.parent() else {
        return HashMap::default();
    };
    let Ok(events) = std::fs::read_to_string(parent.join("events.tsv")) else {
        return HashMap::default();
    };
    let mut out = HashMap::default();
    for line in events.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        let (Some(at), Some(label)) = (fields.first(), fields.last()) else {
            continue;
        };
        let (Ok(at), Some(token)) = (at.parse::<u64>(), label.split_whitespace().next()) else {
            continue;
        };
        let Some(prefix) = token.strip_prefix("fspx/") else {
            continue;
        };
        let mut matches = names.iter().filter(|name| name.starts_with(prefix));
        if let Some(name) = matches.next()
            && matches.next().is_none()
        {
            out.insert(at, name.clone());
        }
    }
    out
}

// the dispatch as the console ran it: the game's own program on this RDNA2 GPU with the pages it touches at their
// console addresses (tools/hw_oracle/hw_replay_drm), compared with the translated shader's result on the GPU (or the
// interpreter's without --gpu)
struct ConsoleResult {
    ran: bool,
    diffs: usize,
    outputs: Vec<(u64, u32)>,
}

#[allow(clippy::too_many_arguments)]
fn compare_with_console(
    shaders: &Path,
    store: &Store,
    spirv: &[u32],
    words: &[u32],
    heap: u64,
    groups: [u32; 3],
    before: &HashMap<u64, u32>,
    after: &HashMap<u64, u32>,
    page_set: &std::collections::BTreeSet<u64>,
    reads: &std::collections::BTreeMap<u64, u8>,
    translated: Option<&std::collections::BTreeMap<u64, Vec<u8>>>,
    name_hint: Option<&str>,
    images: &Images,
    only: Option<&std::collections::BTreeSet<u64>>,
    used: &std::collections::BTreeSet<Vec<u32>>,
) -> Result<ConsoleResult, String> {
    const PAGE: u64 = 65536;
    let name = name_hint
        .map(str::to_string)
        .or_else(|| fspx_name(shaders, spirv))
        .ok_or("not an FSPX program of the shaders folder or capture event list")?;
    let code = std::fs::read(shaders.join(format!("fspx/fspx/{name}.code")))
        .map_err(|e| format!("{name}.code: {e}"))?;
    let meta: serde_json::Value = serde_json::from_slice(
        &std::fs::read(shaders.join(format!("fspx/fspx/{name}.json")))
            .map_err(|e| format!("{name}.json: {e}"))?,
    )
    .map_err(|e| format!("{name}.json: {e}"))?;
    let num = |k: &str| meta[k].as_u64().unwrap_or(0);
    let threads: Vec<u64> = meta["threads"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
        .unwrap_or_default();
    let wave = if meta["wave32"].as_bool().unwrap_or(false) {
        32
    } else {
        64
    };
    let written: Vec<u64> = after
        .iter()
        .filter(|(a, v)| before.get(a) != Some(v))
        .map(|(a, _)| *a)
        .collect();
    let pre = |a: u64| {
        before
            .get(&a)
            .copied()
            .or_else(|| store.word(a))
            .unwrap_or(0)
    };
    // the translation's own descriptor-bound buffers (BOUND_BASE) are not console memory: the console code never sees them
    let mut want: std::collections::BTreeSet<u64> =
        page_set.iter().copied().filter(|&p| p >= heap).collect();
    // the textures and the whole buffers behind every T# and V# the shader used: the console code samples them
    // from memory, and its own control flow may reach further into a buffer than the interpreter did
    let read_words: std::collections::BTreeSet<u64> = reads.keys().copied().collect();
    let textures = used.iter().filter(|w| w.len() == 8).count();
    want.extend(descriptor_backing_pages(heap, used));
    let mut pages: std::collections::BTreeMap<u64, Vec<u8>> = std::collections::BTreeMap::new();
    for &p in &want {
        // replayed writes over the capture's page
        let mut bytes = store
            .page_bytes(p)
            .unwrap_or_else(|| vec![0u8; PAGE as usize]);
        for k in 0..(PAGE / 4) as usize {
            if let Some(v) = before.get(&(p + 4 * k as u64)) {
                bytes[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        pages.insert(p, bytes);
    }
    // format-0 buffer descriptors the dispatch read get a valid format (32_FLOAT, as Mesa builds them): this GPU drops
    // raw accesses through FORMAT 0, the console evidently does not
    let mut patched = std::collections::BTreeSet::new();
    for &a in read_words.iter().filter(|&&a| a % 16 == 0 && a >= heap) {
        if !(1..4).all(|k| read_words.contains(&(a + 4 * k))) {
            continue;
        }
        let w: Vec<u32> = (0..4).map(|k| pre(a + 4 * k)).collect();
        // only a V# the shader used: other words that look like one are data (BVH nodes)
        if !used.contains(&w) {
            continue;
        }
        let sel_ok = (0..4).all(|i| matches!((w[3] >> (3 * i)) & 7, 0 | 1 | 4 | 5 | 6 | 7))
            && w[3] & 0xFFF != 0;
        let plausible = w[3] >> 30 == 0
            && (w[3] >> 12) & 0x7F == 0
            && w[3] & 0x0FF8_0000 == 0
            && sel_ok
            && w[2] != 0
            && (w[1] & 0xFFFF) < 0x20;
        if plausible {
            let p = (a + 12) & !(PAGE - 1);
            if let Some(b) = pages.get_mut(&p) {
                let o = ((a + 12) - p) as usize;
                b[o..o + 4].copy_from_slice(&(w[3] | 22 << 12).to_le_bytes());
                patched.insert(a + 12);
                println!(
                    "    V# at VA {:#x}: {:08x} {:08x} {:08x} {:08x} given FORMAT 32_FLOAT",
                    a - heap,
                    w[0],
                    w[1],
                    w[2],
                    w[3]
                );
            }
        }
    }
    if textures > 0 {
        println!("  console code: {textures} textures mapped from the capture");
    }
    // RDC_ORACLE_POISON=1: the dwords the interpreter wrote start as 0xCDCDCDCD, so every console store shows
    if std::env::var("RDC_ORACLE_POISON").is_ok_and(|v| v == "1") {
        for a in &written {
            let p = a & !(PAGE - 1);
            if let Some(b) = pages.get_mut(&p) {
                let o = (a - p) as usize;
                b[o..o + 4].copy_from_slice(&0xCDCD_CDCDu32.to_le_bytes());
            }
        }
    }
    let dir = std::env::temp_dir().join(format!("rdc_oracle_{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let mut job = format!(
        "rsrc1 {:x}\nrsrc2 {:x}\nthreads {} {} {}\ngroups {} {} {}\nwave {wave}\nsgprs",
        num("rsrc1"),
        num("rsrc2"),
        threads.first().copied().unwrap_or(1),
        threads.get(1).copied().unwrap_or(1),
        threads.get(2).copied().unwrap_or(1),
        groups[0],
        groups[1],
        groups[2]
    );
    for w in words.iter().take(32) {
        job += &format!(" {w:x}");
    }
    job += "\n";
    let mut blob = Vec::with_capacity(pages.len() * PAGE as usize);
    let primary_pages: std::collections::BTreeMap<u64, u64> = pages
        .keys()
        .enumerate()
        .map(|(i, p)| (p.wrapping_sub(heap), i as u64))
        .collect();
    let mut aliases = std::collections::BTreeMap::<u64, u64>::new();
    for (i, p) in pages.keys().enumerate() {
        let low48 = p & 0x0000_ffff_ffff_0000;
        for alias in [low48, low48 & !(1u64 << 46)] {
            if alias == 0 || primary_pages.contains_key(&alias) {
                continue;
            }
            if aliases
                .insert(alias, i as u64)
                .is_some_and(|old| old != i as u64)
            {
                return Err(format!(
                    "two captured pages collide at descriptor alias {alias:#x}"
                ));
            }
        }
    }
    for (&alias, &page) in &aliases {
        job += &format!("alias {page} {alias:x}\n");
    }
    for (p, bytes) in &pages {
        job += &format!("page {:x}\n", p.wrapping_sub(heap));
        blob.extend_from_slice(bytes);
    }
    // PRT around the console VAs and around both 48-bit alias forms of the same range (hw_replay_drm clamps each to
    // its half's VA range)
    let (lo, hi) = prt_window(heap, pages.keys().copied());
    let low48 = |va: u64| heap.wrapping_add(va) & 0x0000_ffff_ffff_ffff;
    let top48 = |va: u64| heap.checked_add(va).map_or(1 << 48, |a| a & 0x0000_ffff_ffff_ffff);
    job += &format!("prt {lo:x} {hi:x}\n");
    job += &format!("prt {:x} {:x}\n", low48(lo), top48(hi));
    job += &format!("prt {:x} {:x}\n", low48(lo) & !(1u64 << 46), top48(hi) & !(1u64 << 46));
    std::fs::write(dir.join("job.txt"), job).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("pages.bin"), &blob).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("code.bin"), &code).map_err(|e| e.to_string())?;
    // RDC_ORACLE_DRY=1: the job is built and described, nothing goes to the GPU
    if std::env::var("RDC_ORACLE_DRY").is_ok_and(|v| v == "1") {
        let backed = pages
            .keys()
            .filter(|&&p| store.page_bytes(p).is_some())
            .count();
        println!(
            "  console code {name} (dry run): {} pages ({backed} with capture data), {} raw VA aliases, {textures} textures, {} V#s patched",
            pages.len(),
            aliases.len(),
            patched.len()
        );
        if !std::env::var("RDC_ORACLE_KEEP").is_ok_and(|v| v == "1") {
            let _ = std::fs::remove_dir_all(&dir);
        }
        return Ok(ConsoleResult {
            ran: false,
            diffs: 0,
            outputs: Vec::new(),
        });
    }
    let launcher = std::env::var("RDC_ORACLE_BIN").unwrap_or_else(|_| "hw_replay_drm".into());
    let node = std::env::var("RDC_DRM_NODE").unwrap_or_else(|_| "/dev/dri/renderD128".into());
    let t0 = std::time::Instant::now();
    let run = std::process::Command::new(&launcher)
        .arg(&dir)
        .arg(&node)
        .output()
        .map_err(|e| format!("{launcher}: {e}"))?;
    if std::env::var("RDC_ORACLE_DEBUG").is_ok_and(|v| v == "1") {
        eprint!("{}", String::from_utf8_lossy(&run.stderr));
        eprint!("{}", String::from_utf8_lossy(&run.stdout));
    }
    if !run.status.success() {
        return Err(format!(
            "{launcher} failed: {}",
            String::from_utf8_lossy(&run.stderr).trim()
        ));
    }
    // hw_replay_drm's "gpu_us": submit to fence of the IB that holds the dispatch alone
    if let Some(us) = String::from_utf8_lossy(&run.stdout)
        .split_whitespace()
        .skip_while(|w| *w != "gpu_us")
        .nth(1)
        .and_then(|v| v.parse::<f64>().ok())
    {
        println!("  GPU time console {us:.1} us");
    }
    // RDC_ORACLE_MAP_DRY=1: hw_replay_drm mapped everything and submitted nothing
    if std::env::var("RDC_ORACLE_MAP_DRY").is_ok_and(|v| v == "1") {
        return Err(format!("map dry run: {}", String::from_utf8_lossy(&run.stdout).trim()));
    }
    let out = std::fs::read(dir.join("pages_out.bin")).map_err(|e| e.to_string())?;
    // RDC_ORACLE_KEEP=1: the job folder stays (to run hw_replay_drm on it by hand)
    if std::env::var("RDC_ORACLE_KEEP").is_ok_and(|v| v == "1") {
        println!("  console job kept in {}", dir.display());
    } else {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let f = |w: u32| f32::from_bits(w);
    let image_writes = if translated.is_none() {
        images.console_tiled_writes()
    } else {
        std::collections::BTreeMap::new()
    };
    let mut diffs = Vec::new();
    let mut changed = 0u64;
    for (i, (p, bytes)) in pages.iter().enumerate() {
        for k in 0..(PAGE / 4) as usize {
            let a = p + 4 * k as u64;
            if only.is_some_and(|set| {
                !set.contains(&a) && !(0..4).any(|byte| image_writes.contains_key(&(a + byte)))
            }) {
                continue;
            }
            let at = i * PAGE as usize + 4 * k;
            let console = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
            let before_v = u32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().unwrap());
            let mut other = match translated {
                Some(t) => t
                    .get(p)
                    .map(|page| u32::from_le_bytes(page[4 * k..4 * k + 4].try_into().unwrap()))
                    .unwrap_or(before_v),
                None => after.get(&a).copied().unwrap_or(before_v),
            };
            if !image_writes.is_empty() {
                let mut bytes = other.to_le_bytes();
                for (i, byte) in bytes.iter_mut().enumerate() {
                    if let Some(&v) = image_writes.get(&(a + i as u64)) {
                        *byte = v;
                    }
                }
                other = u32::from_le_bytes(bytes);
            }
            if patched.contains(&a) {
                continue;
            }
            changed += (console != before_v) as u64;
            if console != other {
                diffs.push((a, before_v, console, other));
            }
        }
    }
    let worst = diffs
        .iter()
        .filter(|d| f(d.2).is_finite() && f(d.3).is_finite())
        .map(|d| (f(d.2) - f(d.3)).abs())
        .fold(0.0f32, f32::max);
    let what = if translated.is_some() {
        "translated shader on the GPU"
    } else {
        "interpreter"
    };
    println!(
        "  console code {name}: {} pages in {:.2} s, {changed} dwords changed; {} differ from the {what} (largest float difference {worst})",
        pages.len(),
        t0.elapsed().as_secs_f64(),
        diffs.len()
    );
    let base = store.window_base();
    for (a, b, c, t) in diffs.iter().take(
        std::env::var("RDC_GPU_DIFFS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8),
    ) {
        println!(
            "    VA {:#x}: before {b:08x} console {c:08x} ({}) translated {t:08x} ({})",
            a.wrapping_sub(base),
            f(*c),
            f(*t)
        );
    }
    // Carry forward all addresses where either replay changed the input. This also repairs a translated
    // store that wrote the wrong value when the console left that word unchanged.
    let mut outputs = Vec::new();
    for (i, (p, bytes)) in pages.iter().enumerate() {
        for k in 0..(PAGE / 4) as usize {
            let a = p + 4 * k as u64;
            if only.is_some_and(|set| {
                !set.contains(&a) && !(0..4).any(|byte| image_writes.contains_key(&(a + byte)))
            }) {
                continue;
            }
            let at = i * PAGE as usize + 4 * k;
            let console = u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
            let before_v = u32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().unwrap());
            if console != before_v || after.get(&a).is_some_and(|&v| v != before_v) {
                outputs.push((a, console));
            }
        }
    }
    Ok(ConsoleResult {
        ran: true,
        diffs: diffs.len(),
        outputs,
    })
}

// the pages a GPU job maps: every page the dispatch read or stored to in the interpreter, and one guard page on either
// side (the console code may read a little past what the translation did)
fn job_pages(
    reads: &std::collections::BTreeMap<u64, u8>,
    stores: &std::collections::BTreeSet<u64>,
) -> std::collections::BTreeSet<u64> {
    const PAGE: u64 = 65536;
    let mut pages = std::collections::BTreeSet::new();
    for a in reads.keys().chain(stores.iter()) {
        let p = a & !(PAGE - 1);
        pages.insert(p);
        pages.insert(p.wrapping_add(PAGE));
        if p >= PAGE {
            pages.insert(p - PAGE);
        }
    }
    pages
}

// Add complete T#/V# backing ranges so native descriptor accesses on RADV see the same pages as the console ISA: the
// descriptors the shader's instructions used, never read words that merely look like one
fn descriptor_backing_pages(
    heap: u64,
    used: &std::collections::BTreeSet<Vec<u32>>,
) -> std::collections::BTreeSet<u64> {
    const PAGE: u64 = 65536;
    let mut pages = std::collections::BTreeSet::new();
    for w in used {
        let extent = match w.len() {
            8 => texture_extent(w).filter(|&(_, bytes)| bytes <= 512 << 20),
            4 => buffer_extent(w),
            _ => None,
        };
        if let Some((va, bytes)) = extent {
            // a full GPU VA (bit 47 set: the upper half, sign-extended as the hardware and the interpreter read it)
            // is already a GPU address; a console VA is relative to the heap
            let start = if va >> 47 & 1 == 1 {
                rdna2spirv::interp::gpu_address(va)
            } else {
                heap.wrapping_add(va)
            };
            let low = start & !(PAGE - 1);
            let high = start.saturating_add(bytes);
            pages.extend((low..high).step_by(PAGE as usize));
        }
    }
    pages
}

// The PRT window around a replay job, in console VAs: from 4 MiB (as rdc_frame synth) to 1 GiB past its highest page,
// on a 1 GiB grid. Every unmapped address in it reads 0 and drops writes on both sides, so a stray access (a ray down a
// BVH branch the interpreter never took) cannot fault: on RDNA2 a fault ends in a full GPU reset.
fn prt_window(heap: u64, pages: impl Iterator<Item = u64>) -> (u64, u64) {
    const GIB: u64 = 1 << 30;
    let top = pages.map(|p| p.wrapping_sub(heap)).filter(|&va| va < 1 << 47).max().unwrap_or(0);
    (0x40_0000, (top + 65536).div_ceil(GIB) * GIB + GIB)
}

// a V#'s buffer: (console VA, bytes) from base, stride and num_records, None when the words are not a plausible
// buffer descriptor or the range passes 64 MiB
fn buffer_extent(w: &[u32]) -> Option<(u64, u64)> {
    if w[3] >> 30 != 0 || w[3] & 0xFFF == 0 || w[2] == 0 {
        return None;
    }
    let va = w[0] as u64 | ((w[1] & 0xFFFF) as u64) << 32;
    let stride = ((w[1] >> 16) & 0x3FFF) as u64;
    let bytes = if stride == 0 {
        w[2] as u64
    } else {
        w[2] as u64 * stride
    };
    // Raw descriptors can carry the full 48-bit GPU VA. Validate the range there; the mapped job VA is
    // reconstructed relative to `heap` with wrapping arithmetic.
    (va != 0 && bytes <= 64 << 20 && va.checked_add(bytes).is_some_and(|end| end <= 1 << 48))
        .then_some((va, bytes))
}

// a T#'s texture: (console VA, bytes to map) for all its mips and layers, rounded up generously (GFX10 swizzled
// layouts pad mips and tiles), None when the words are not a plausible image descriptor
fn texture_extent(w: &[u32]) -> Option<(u64, u64)> {
    let ty = w[3] >> 28;
    if ty < 8 || (0..4).any(|i| !matches!((w[3] >> (3 * i)) & 7, 0 | 1 | 4 | 5 | 6 | 7)) {
        return None;
    }
    let va = ((((w[1] & 0xFF) as u64) << 32) | w[0] as u64) << 8;
    if va == 0 || va >= 1 << 48 {
        return None;
    }
    let format = (w[1] >> 20) & 0x1FF;
    let width = (((w[1] >> 30) & 3) | ((w[2] & 0xFFF) << 2)) as u64 + 1;
    let height = ((w[2] >> 14) & 0x3FFF) as u64 + 1;
    let last = (w[4] & 0x1FFF) as u64;
    let layers = if ty == 10 { 1 } else { last + 1 };
    let depth = if ty == 10 { last + 1 } else { 1 };
    let mips = ((w[5] >> 4) & 0xF) as u64 + 1;
    // bytes per texel by GFX10 format code; block-compressed codes (above 100) at most 1 byte a texel
    let bpp: u64 = match format {
        1..=6 => 1,
        7..=19 => 2,
        20..=61 => 4,
        62..=71 => 8,
        72..=74 => 12,
        75..=77 => 16,
        _ if format > 100 => 1,
        _ => 4,
    };
    let mut bytes = 0u64;
    for m in 0..mips {
        let (x, y, z) = (
            (width >> m).max(1),
            (height >> m).max(1),
            (depth >> m).max(1),
        );
        bytes += x.next_multiple_of(256) * y.next_multiple_of(64) * z * bpp;
    }
    Some((va, bytes * layers + (256 << 10)))
}
