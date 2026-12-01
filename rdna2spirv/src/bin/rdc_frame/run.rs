// rdc_frame replay: runs dispatches of the frame in the interpreter, in frame order, each from the state the capture
// recorded for it (push constants, set 0, memory and images as the frame had them by then, plus what the dispatches
// run before it wrote). Writes of dispatches not run are missing: the report says what each run wrote.

use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use rdna2spirv::interp::{Config, Module, Run};

use crate::images::{Images, Shared};
use crate::model::Frame;
use crate::store::Store;

const BOUND_BASE: u64 = 0x7f00_0000_0000;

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
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

// set 0 for the images, its buffer descriptors at addresses of their own
pub fn bind_set0(frame: &Frame, store: &Store, images: &Images, set0: u64) -> HashMap<(u32, u32), u64> {
    images.set.set(set0);
    let mut buffers = HashMap::new();
    store.bound.borrow_mut().clear();
    if let Some(layout) = frame.set_layout.get(&set0).and_then(|l| frame.set_layouts.get(l)) {
        for &(binding, kind, _) in layout {
            if (kind == 6 || kind == 7)
                && let Some(s) = frame.slot(set0, binding, 0)
                && let Some(b) = frame.buffers.get(&s.resource)
            {
                let base = BOUND_BASE + ((binding as u64) << 36);
                let size = if s.range == u64::MAX { b.size.saturating_sub(s.offset) } else { s.range };
                store.bound.borrow_mut().push((base, s.resource, s.offset, size));
                buffers.insert((0u32, binding), base);
            }
        }
    }
    buffers
}

pub fn module_words(store: &Store, frame: &Frame, module_id: u64) -> Result<Vec<u32>, String> {
    let code = frame.module_code.get(&module_id).copied().unwrap_or(0);
    let bytes = std::fs::read(store.path(code)).map_err(|e| format!("module {module_id}: {e}"))?;
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

pub struct Options {
    pub dispatches: Vec<u64>,
    pub groups: Option<(u32, u32)>,
    pub wave: u32,
    pub trace: Vec<u32>,
    pub max_steps: u64,
}

pub fn replay(xml: PathBuf, o: Options) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let started = std::time::Instant::now();
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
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
    for d in frame.dispatches.iter().filter(|d| o.dispatches.contains(&d.at)) {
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
    if !bufdir.join(".all").exists() {
        let st = std::process::Command::new("unzip").arg("-qq").arg("-o").arg(&zip).arg("-d").arg(&bufdir).status();
        if st.map(|s| s.success()).unwrap_or(false) {
            let _ = std::fs::write(bufdir.join(".all"), b"");
        }
    }
    let store = Rc::new(Store::new(frame, bufdir));
    let images = Rc::new(Images::new(store.clone(), 0));
    let mut gpu: HashMap<u64, u32> = HashMap::new();

    for &at in &o.dispatches {
        if let Some(d) = frame.draws.iter().find(|d| d.at == at) {
            images.written.borrow_mut().clear();
            images.read.borrow_mut().clear();
            crate::draw::run_draw(frame, &store, &images, &mut gpu, d, &o)?;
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
        let spirv = module_words(&store, frame, module_id)?;
        let module = Module::parse(&spirv)?;
        let size = local_size(&spirv).ok_or("no LocalSize")?;
        let groups = match d.indirect {
            Some((b, off)) => {
                let g = store.dwords(b, off, 3);
                [g[0], g[1], g[2]]
            }
            None => d.groups,
        };
        let total = groups[0] * groups[1] * groups[2];
        let (lo, hi) = o.groups.unwrap_or((0, total));
        let threads = size[0] * size[1] * size[2];
        println!(
            "== chunk {at}: pipeline {} module {module_id}, {}x{}x{} groups of {}x{}x{}, heap base {heap_base:#x}, set 0 = {set0}; running groups {lo}..{}",
            d.pipeline,
            groups[0],
            groups[1],
            groups[2],
            size[0],
            size[1],
            size[2],
            hi.min(total)
        );
        images.written.borrow_mut().clear();
        images.read.borrow_mut().clear();
        let before = gpu.len();
        let (mut steps, mut errors) = (0u64, Vec::new());
        let t0 = std::time::Instant::now();
        for g in lo..hi.min(total) {
            let mut cfg = Config::new(threads, o.wave);
            cfg.group = size;
            cfg.workgroup_id = [g % groups[0], g / groups[0] % groups[1], g / (groups[0] * groups[1])];
            cfg.num_workgroups = groups;
            cfg.max_steps = o.max_steps;
            cfg.unmapped_zero = true;
            cfg.trace = if g == lo { o.trace.clone() } else { Vec::new() };
            cfg.buffers = buffers.clone();
            for (k, &w) in words.iter().take(40).enumerate() {
                cfg.push[k] = w;
            }
            cfg.memory = std::mem::take(&mut gpu);
            let s = store.clone();
            cfg.pager = Some(Box::new(move |a| s.word(a)));
            cfg.images = Some(Box::new(Shared(images.clone())));
            let mut run = Run::new(&module, cfg);
            if let Err(e) = run.run() {
                errors.push((g, e));
            }
            steps += run.steps;
            if g == lo {
                for (id, v) in run.traced.borrow().iter() {
                    println!("  trace %{id} = {v}");
                }
            }
            gpu = run.into_memory();
        }
        println!(
            "  {} lane steps in {:.1} s, {} memory dwords written so far ({} new), {} group errors",
            steps,
            t0.elapsed().as_secs_f64(),
            gpu.len(),
            gpu.len().saturating_sub(before),
            errors.len()
        );
        for (g, e) in errors.iter().take(3) {
            println!("  group {g}: {e}");
        }
        report(frame, &images);
    }
    let unsup = images.unsupported.borrow();
    if !unsup.is_empty() {
        println!("not modelled: {}", unsup.iter().cloned().collect::<Vec<_>>().join(", "));
    }
    let missing = store.missing.borrow();
    if !missing.is_empty() {
        let list: Vec<String> = missing.iter().map(|b| b.to_string()).collect();
        println!(
            "snapshots left out of the export (read as zero), keep them with RDOC_SD_BUFFER_KEEP={}",
            list.join(",")
        );
    }
    let unmapped = store.unmapped.borrow();
    if !unmapped.is_empty() {
        println!("{} window pages read without a binding (zero)", unmapped.len());
    }
    Ok(())
}


pub fn report(frame: &Frame, images: &Images) {
        let mut reads: Vec<_> = images.read.borrow().iter().map(|(k, v)| (*k, v.clone())).collect();
        reads.sort_by_key(|x| x.0);
        for ((id, fmt), s) in reads {
            let i = &frame.images[&id];
            println!(
                "  read  image {id} ({}x{}x{} fmt {} layers {}) as fmt {fmt}: {} values, {} non-finite, min {:?} max {:?}",
                i.extent[0], i.extent[1], i.extent[2], i.format, i.layers, s.texels, s.nonfinite, s.min, s.max
            );
        }
        let mut w: Vec<_> = images.written.borrow().iter().map(|(k, v)| (*k, v.texels, v.offsets.first().map(|o| o.1))).collect();
        w.sort_by_key(|x| x.0);
        for (id, texels, wrote_as) in w {
            let i = &frame.images[&id];
            let mut formats: Vec<u32> = frame.views.values().filter(|v| v.image == id).map(|v| v.format).collect();
            formats.sort();
            formats.dedup();
            println!("  wrote image {id} ({}x{}x{} fmt {} layers {}) as fmt {:?}: {texels} texels", i.extent[0], i.extent[1], i.extent[2], i.format, i.layers, wrote_as);
            for f in formats {
                if crate::images::is_int(f) {
                    continue;
                }
                if let Some(s) = images.redecode(id, f) {
                    println!("      as fmt {f}: {} non-finite, min {:?} max {:?}", s.nonfinite, s.min, s.max);
                }
            }
        }
}
