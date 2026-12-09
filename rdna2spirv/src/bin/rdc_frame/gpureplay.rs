// rdc_frame replay --gpu-replay: the frame's dispatches run on the GPU in order over a mirror of the frame's memory
// (gpu.rs Mirror), each checked by the interpreter on a sample of its workgroups that reads the same memory

use std::collections::BTreeMap;
use victory_shader::hash::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use rdna2spirv::interp::{Module, Run, SharedMemory};

use crate::gpu::{Gpu, Mirror};
use crate::images::Images;
use crate::model::Frame;
use crate::run::{
    Options, args, bind_set0, gpu_set0, group_config, local_size, module_words, parallel,
    push_words, report_images,
};
use crate::store::Store;

// chunk -> pass name, from frame_events.tsv beside the export when there is one
fn names(xml: &std::path::Path) -> HashMap<u64, String> {
    let Some(dir) = xml.parent() else {
        return HashMap::default();
    };
    let Ok(text) = std::fs::read_to_string(dir.join("frame_events.tsv")) else {
        return HashMap::default();
    };
    text.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            let name = f
                .get(5)?
                .split(' ')
                .next_back()?
                .trim_end_matches("_Wrapped");
            Some((f.first()?.parse().ok()?, name.to_string()))
        })
        .collect()
}

pub fn replay_on_gpu(xml: PathBuf, o: Options, sample: u32) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let names = names(&xml);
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
    crate::xml::extract(&zip, &bufdir, &wanted);
    let store = Arc::new(Store::new(frame, bufdir));
    let images = Arc::new(Images::new(store.clone(), 0));
    let dev = Gpu::new()?;
    println!("GPU: {}", dev.name);
    crate::gpu::set_frame(frame);
    let mirror = Mirror::new(&dev, &store)?;
    let overlay = Arc::new(SharedMemory::default());
    let mut list = o.dispatches.clone();
    list.sort();
    let mut last = 0u64;
    let mut summary = Vec::new();
    for at in list {
        let Some(d) = frame.dispatches.iter().find(|d| d.at == at) else {
            println!("chunk {at}: not a dispatch, skipped");
            continue;
        };
        let t0 = std::time::Instant::now();
        mirror.apply_writes(&store, last, at);
        last = at;
        store.time.set(at);
        store.live_reset();
        overlay.retain(|_| false);
        images.written.lock().unwrap().clear();
        images.read.lock().unwrap().clear();
        images.begin_dispatch();
        let words = push_words(&store, &d.push);
        let set0 = d.sets.first().copied().unwrap_or(0);
        let buffers = bind_set0(frame, &store, &images, set0);
        let module_id = frame.pipelines.get(&d.pipeline).copied().unwrap_or(0);
        let spirv = module_words(&store, frame, module_id)?;
        let module = Module::parse(&spirv)?;
        let size = local_size(&spirv).ok_or("no LocalSize")?;
        let groups = match d.indirect {
            Some((b, off)) => {
                let g = args(frame, &store, &overlay, b, off, 3);
                [g[0], g[1], g[2]]
            }
            None => d.groups,
        };
        let wave = frame
            .pipeline_wave
            .get(&d.pipeline)
            .copied()
            .unwrap_or(o.wave);
        let total = groups[0] * groups[1] * groups[2];
        let name = names.get(&at).cloned().unwrap_or_default();
        println!(
            "== chunk {at} {name}: {}x{}x{} groups of {}x{}x{}, wave {wave}",
            groups[0], groups[1], groups[2], size[0], size[1], size[2]
        );
        if total == 0 {
            summary.push((at, name, "no groups".to_string()));
            continue;
        }
        // the interpreter on `sample` workgroups spread over the dispatch
        let n = sample.min(total);
        let threads = size[0] * size[1] * size[2];
        let pick = |k: u32| (k as u64 * total as u64 / n as u64) as u32;
        let t1 = std::time::Instant::now();
        let results = parallel(0, n, |k| {
            let g = pick(k);
            let mut cfg = group_config(
                threads, size, &o, &words, &buffers, &overlay, &store, &images,
            );
            cfg.subgroup = wave;
            // a spot check: about RDC_SAMPLE_STEPS lane steps per group (20M by default), not the replay's full budget
            let budget: u64 = std::env::var("RDC_SAMPLE_STEPS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(20_000_000);
            cfg.max_steps = (budget / threads.max(1) as u64).max(1000);
            cfg.workgroup_id = [
                g % groups[0],
                g / groups[0] % groups[1],
                g / (groups[0] * groups[1]),
            ];
            cfg.num_workgroups = groups;
            let mut run = Run::new(&module, cfg);
            run.run().err()
        });
        let errors: Vec<String> = results.into_iter().filter_map(|r| r.1).collect();
        let interp_s = t1.elapsed().as_secs_f64();
        // a sample that did not finish may be a loop that never ends: on the GPU that is a ring timeout and a full reset
        // (chunk 138123, 2026-12-01), so such a dispatch stays off the GPU
        if errors.iter().any(|e| e.contains("step limit")) {
            println!(
                "  {n}/{total} groups interpreted in {interp_s:.1} s: the sample hit the step limit, not run on the GPU"
            );
            summary.push((at, name, "skipped: interpreter step limit".to_string()));
            continue;
        }
        // the whole dispatch on the GPU
        let set = match gpu_set0(frame, &store, &images, set0, true) {
            Ok(s) => s,
            Err(e) => {
                println!("  not run on the GPU: {e}");
                summary.push((at, name, format!("skipped: {e}")));
                continue;
            }
        };
        // RDC_GPU_SLOTS=1: the slots the sample used
        if std::env::var("RDC_GPU_SLOTS").is_ok_and(|v| v == "1") {
            for v in &set.views {
                let i = &set.images[v.2];
                println!(
                    "  view {}[{}]: image {} {:?} fmt {} mips {}, view type {} fmt {} mips {}+{} layers {}+{}",
                    v.0, v.1, i.id, i.extent, i.format, i.mips, v.3, v.4, v.5, v.6, v.7, v.8
                );
            }
            for s in &set.samplers {
                println!(
                    "  sampler {}[{}]: mag {} min {} mip {} address {:?}",
                    s.0, s.1, s.2, s.3, s.4, s.5
                );
            }
        }
        let t2 = std::time::Instant::now();
        let image_out = dev
            .dispatch_mirror(&spirv, &words, wave, groups, &set, &mirror)
            .map_err(|e| format!("chunk {at}: {e}"))?;
        let gpu_s = t2.elapsed().as_secs_f64();
        // the memory the sample wrote, against what the GPU has there now
        let mut wrote: BTreeMap<u64, u32> = overlay.to_map().into_iter().collect();
        let (mut same, mut differ, mut unbacked) = (0u64, 0u64, 0u64);
        let mut first = Vec::new();
        let base = store.window_base();
        for (&a, &v) in &wrote {
            let Some(g) = store.locate(a).and_then(|(m, off)| mirror.word(m, off)) else {
                unbacked += 1;
                continue;
            };
            if g == v {
                same += 1;
            } else {
                differ += 1;
                if first.len() < 4 {
                    first.push(format!(
                        "VA {:#x}: interpreter {v:08x} ({}) GPU {g:08x} ({})",
                        a.wrapping_sub(base),
                        f32::from_bits(v),
                        f32::from_bits(g)
                    ));
                }
            }
        }
        // RDC_GPU_MEMDUMP=<VA hex>,<dwords>,<dir>: a range as the GPU and the interpreter's sample have it (u32 LE;
        // the interpreter's file holds 0xdeadbeef where the sample did not write)
        if let Ok(spec) = std::env::var("RDC_GPU_MEMDUMP") {
            let f: Vec<&str> = spec.split(',').collect();
            if let (Some(va), Some(n), Some(dir)) = (f.first(), f.get(1), f.get(2))
                && let (Ok(va), Ok(n)) = (
                    u64::from_str_radix(va.trim_start_matches("0x"), 16),
                    n.parse::<u64>(),
                )
            {
                let (mut g, mut i) = (Vec::new(), Vec::new());
                for k in 0..n {
                    let a = base + va + 4 * k;
                    g.extend(
                        store
                            .locate(a)
                            .and_then(|(m, off)| mirror.word(m, off))
                            .unwrap_or(0xdead_beef)
                            .to_le_bytes(),
                    );
                    i.extend(wrote.get(&a).copied().unwrap_or(0xdead_beef).to_le_bytes());
                }
                let _ = std::fs::write(std::path::Path::new(dir).join(format!("{at}.gpu.mem")), g);
                let _ = std::fs::write(
                    std::path::Path::new(dir).join(format!("{at}.interp.mem")),
                    i,
                );
            }
        }
        wrote.clear();
        let (img_same, img_differ) = report_images(&images, Some(&set), &image_out);
        for (id, bytes) in image_out {
            // RDC_GPU_IMAGE_DUMP=<image id>,<dir>: that image's bytes as the GPU left them, after each dispatch
            if let Ok(spec) = std::env::var("RDC_GPU_IMAGE_DUMP")
                && let Some((want, dir)) = spec.split_once(',')
                && want.parse::<u64>().ok() == Some(id)
            {
                let _ = std::fs::write(
                    std::path::Path::new(dir).join(format!("{at}_{id}.gpu.raw")),
                    &bytes,
                );
            }
            // NaN or infinity in what the GPU left in a float image
            if let Some(img) = frame.images.get(&id) {
                let (bad, all) = crate::images::nonfinite_texels(img.format, &bytes);
                if bad > 0 {
                    println!(
                        "  GPU image {id} (format {}): {bad} of {all} texels non-finite",
                        img.format
                    );
                }
            }
            images.restore(id, bytes);
        }
        let verdict = if !errors.is_empty() {
            format!("interpreter error: {}", errors[0])
        } else if differ + img_differ == 0 {
            "match".to_string()
        } else {
            format!(
                "DIFFER: memory {differ} of {} dwords, images {img_differ} of {} texels",
                same + differ,
                img_same + img_differ
            )
        };
        println!(
            "  {n}/{total} groups interpreted in {interp_s:.1} s, GPU {gpu_s:.2} s, {:.1} s in all; memory {same} match, {differ} differ{}; images {img_same} match, {img_differ} differ",
            t0.elapsed().as_secs_f64(),
            if unbacked > 0 {
                format!(", {unbacked} outside the mirror")
            } else {
                String::new()
            }
        );
        for f in first {
            println!("    {f}");
        }
        for e in errors.iter().take(2) {
            println!("  interpreter: {e}");
        }
        summary.push((at, name, verdict));
    }
    println!("\nsummary:");
    for (at, name, v) in &summary {
        println!("  {at} {name}: {v}");
    }
    Ok(())
}
