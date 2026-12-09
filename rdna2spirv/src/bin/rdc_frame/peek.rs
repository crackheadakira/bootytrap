// rdc_frame peek: descriptors at a console VA as the frame had them at a chunk, each looked up in the descriptor
// hash table of set 0 binding 2 the way the shaders do (FNV-1a over 8 dwords, 8 probes, 10-dword entries after the
// mask word): which T#s the runtime registered and which miss.

use std::path::PathBuf;

use crate::images::Images;
use crate::model::Frame;
use crate::run::bind_set0;
use crate::store::Store;

pub fn peek(xml: PathBuf, at: u64, va: u64, descriptors: u64) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let store = std::sync::Arc::new(Store::new(frame, bufdir));
    let images = Images::new(store.clone(), 0);
    store.time.set(at);
    let set0 = frame
        .draws
        .iter()
        .find(|d| d.at == at)
        .map(|d| d.sets.first().copied().unwrap_or(0))
        .or_else(|| {
            frame
                .dispatches
                .iter()
                .find(|d| d.at == at)
                .map(|d| d.sets.first().copied().unwrap_or(0))
        })
        .ok_or("no draw or dispatch at that chunk")?;
    let buffers = bind_set0(frame, &store, &images, set0);
    let table = *buffers.get(&(0, 2)).ok_or("set 0 has no binding 2")?;
    let mask = store.word(table).unwrap_or(0);
    println!("set 0 = {set0}, table mask {mask:#x}");
    let base = store.window_base();
    for k in 0..descriptors {
        let a = va + 32 * k;
        let key: Vec<u32> = (0..8)
            .map(|i| store.word(base + a + 4 * i).unwrap_or(0))
            .collect();
        let mut h: u32 = 2166136261;
        for w in &key {
            h = (h ^ w).wrapping_mul(16777619);
        }
        let mut found = None;
        for p in 0..8u32 {
            let slot = (h.wrapping_add(p)) & mask;
            let e = table + 4 + 40 * slot as u64;
            let words: Vec<u32> = (0..10)
                .map(|i| store.word(e + 4 * i).unwrap_or(0))
                .collect();
            if words[9] == 0xA11CA7ED && words[..8] == key[..] {
                found = Some(words[8]);
                break;
            }
        }
        let kind = key[3] >> 28;
        println!(
            "{a:#x}: {} -> {}",
            key.iter()
                .map(|w| format!("{w:08x}"))
                .collect::<Vec<_>>()
                .join(" "),
            match found {
                Some(i) => format!("index {} dim {}", i & 0xFFFFFF, (i >> 24) as i32 - 1),
                None if key.iter().all(|&w| w == 0) => "empty".to_string(),
                None => format!("MISS (type {kind})"),
            }
        );
    }
    Ok(())
}

// dwords at a GPU address (as the shaders see it) as of a chunk, hex and as floats
pub fn dump(xml: PathBuf, at: u64, addr: u64, dwords: u64) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let store = Store::new(frame, bufdir);
    store.time.set(at);
    for row in 0..dwords.div_ceil(8) {
        let a = addr + 32 * row;
        let w: Vec<Option<u32>> = (0..8).map(|i| store.word(a + 4 * i)).collect();
        let hex: Vec<String> = w
            .iter()
            .map(|w| w.map_or("--------".into(), |w| format!("{w:08x}")))
            .collect();
        let fl: Vec<String> = w
            .iter()
            .map(|w| w.map_or("-".into(), |w| format!("{:.4}", f32::from_bits(w))))
            .collect();
        println!("{a:#x}: {}  | {}", hex.join(" "), fl.join(" "));
    }
    Ok(())
}

// dump for many places in one load: each line of `list` is "<chunk> <GPU address hex> <dwords>"; prints one line of
// hex words per entry, "<chunk> <address>: w0 w1 ..." ("--------" where nothing backs a dword)
pub fn dump_list(xml: PathBuf, list: PathBuf) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let store = Store::new(frame, bufdir);
    let text = std::fs::read_to_string(&list).map_err(|e| format!("{}: {e}", list.display()))?;
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let (Some(at), Some(addr), Some(n)) = (
            f.first().and_then(|v| v.parse::<u64>().ok()),
            f.get(1)
                .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()),
            f.get(2).and_then(|v| v.parse::<u64>().ok()),
        ) else {
            continue;
        };
        store.time.set(at);
        let words: Vec<String> = (0..n)
            .map(|i| {
                store
                    .word(addr + 4 * i)
                    .map_or("--------".into(), |w| format!("{w:08x}"))
            })
            .collect();
        let backing = store.locate(addr).map_or("unmapped".to_string(), |(m, o)| {
            format!("memory {m} +{o:#x}")
        });
        println!("{at} {addr:#x}: {} [{backing}]", words.join(" "));
    }
    let missing = store.missing.lock().unwrap();
    if !missing.is_empty() {
        let list: Vec<String> = missing.iter().map(|b| b.to_string()).collect();
        eprintln!(
            "snapshots left out of the export (read as zero), keep them with RDOC_SD_BUFFER_KEEP={}",
            list.join(",")
        );
    }
    Ok(())
}

// an image as the capture holds it at a chunk (mip 0, layer 0), as a PPM: HDR tone-mapped v / (1 + v), sRGB and
// UNORM as stored, integer formats as their low byte
pub fn image(xml: PathBuf, at: u64, id: u64, out: &str, format: Option<u32>) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let store = std::sync::Arc::new(Store::new(frame, bufdir));
    store.time.set(at);
    let images = Images::new(store.clone(), 0);
    let img = frame.images.get(&id).ok_or("no such image")?;
    let fmt = format.unwrap_or(img.format);
    let (w, h, px) = images.decode_image(id, fmt).ok_or("format not decoded")?;
    // RDC_IMAGE_RAW=<path>: the decoded texels as f32 RGBA, row by row
    if let Ok(raw) = std::env::var("RDC_IMAGE_RAW") {
        let bytes: Vec<u8> = px
            .iter()
            .flat_map(|t| t.iter().flat_map(|c| c.to_le_bytes()))
            .collect();
        std::fs::write(raw, bytes).map_err(|e| e.to_string())?;
    }
    let int = crate::images::is_int(fmt);
    let hdr = px.iter().any(|t| t[0] > 1.0 || t[1] > 1.0 || t[2] > 1.0);
    let q = |v: f32| {
        if int {
            (v.to_bits() & 0xFF) as u8
        } else if hdr {
            let v = v.max(0.0);
            ((v / (1.0 + v)) * 255.0 + 0.5) as u8
        } else {
            (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
        }
    };
    let mut rgb = format!("P6\n{w} {h}\n255\n").into_bytes();
    for t in &px {
        rgb.extend_from_slice(&[q(t[0]), q(t[1]), q(t[2])]);
    }
    std::fs::write(out, rgb).map_err(|e| e.to_string())?;
    println!(
        "image {id}: {w}x{h} format {fmt}{}",
        if hdr { " (HDR, tone-mapped)" } else { "" }
    );
    Ok(())
}

// the images of a size, largest first, with their formats: the candidates for a frame's final picture
// The images holding NaN or Inf as of a chunk (0: the frame's start, the state carried in from earlier frames): every
// image with captured contents and a float format, its first subresource decoded, sorted by the count
pub fn nan_scan(xml: PathBuf, at: u64) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let store = std::sync::Arc::new(Store::new(frame, bufdir));
    store.time.set(at);
    let images = Images::new(store.clone(), 0);
    let mut hits = Vec::new();
    let (mut scanned, mut undecoded) = (0usize, 0usize);
    for (id, img) in frame.images.iter() {
        if img.snapshot.is_none() || crate::images::is_int(img.format) {
            continue;
        }
        let Some((w, h, px)) = images.decode_image(*id, img.format) else {
            undecoded += 1;
            continue;
        };
        scanned += 1;
        let bad = px
            .iter()
            .filter(|t| t.iter().any(|c| !c.is_finite()))
            .count();
        if bad > 0 {
            hits.push((bad, *id, w, h, img.format, img.extent, img.mips, img.layers));
        }
    }
    hits.sort_by(|a, b| b.0.cmp(&a.0));
    println!(
        "{scanned} float images scanned ({undecoded} in formats not decoded); {} hold NaN or Inf:",
        hits.len()
    );
    for (bad, id, w, h, fmt, extent, mips, layers) in hits {
        println!(
            "{id}: {bad} of {} texels non-finite, {w}x{h} (extent {}x{}x{}) fmt {fmt} mips {mips} layers {layers}",
            w * h,
            extent[0],
            extent[1],
            extent[2]
        );
    }
    Ok(())
}

// For the images listed in `list` (the first number of each line: nan-scan output), the other images whose memory
// ranges overlap theirs: an image sharing its pages is a transient target (its contents at the frame's start are
// another resource's bytes), one with pages of its own is persistent state carried from frame to frame
pub fn aliases(xml: PathBuf, list: PathBuf) -> Result<(), String> {
    let frame = Frame::read(&xml);
    let span = |id: &u64, img: &crate::model::Image| -> Option<(u64, u64)> {
        let a = frame.image_address(img)?;
        let (bpp, ..) = crate::images::format_info(img.format)?;
        let mut bytes = 0u64;
        for m in 0..img.mips.max(1) {
            let d = |x: u32| ((x >> m).max(1)) as u64;
            bytes += d(img.extent[0]) * d(img.extent[1]) * d(img.extent[2]) * bpp as u64;
        }
        let _ = id;
        Some((a, a + bytes * img.layers.max(1) as u64))
    };
    let mut ranges: Vec<(u64, u64, u64)> = frame
        .images
        .iter()
        .filter_map(|(id, img)| span(id, img).map(|(a, b)| (a, b, *id)))
        .collect();
    ranges.sort();
    let text = std::fs::read_to_string(&list).map_err(|e| e.to_string())?;
    for line in text.lines() {
        let Some(id) = line
            .split(':')
            .next()
            .and_then(|v| v.trim().parse::<u64>().ok())
        else {
            continue;
        };
        let Some(img) = frame.images.get(&id) else {
            continue;
        };
        let Some((a, b)) = span(&id, img) else {
            println!(
                "{id}: no address (dedicated memory or unknown bind); {}",
                line.split(':').nth(1).unwrap_or("").trim()
            );
            continue;
        };
        let others: Vec<u64> = ranges
            .iter()
            .filter(|r| r.2 != id && r.0 < b && a < r.1)
            .map(|r| r.2)
            .collect();
        println!(
            "{id}: 0x{a:x}..0x{b:x} {}, shares memory with {} images{}{}",
            if img.bind.is_none() {
                "sparse"
            } else {
                "bound"
            },
            others.len(),
            if others.is_empty() {
                " (PERSISTENT candidate)"
            } else {
                ""
            },
            if others.is_empty() {
                String::new()
            } else {
                format!(" e.g. {:?}", &others[..others.len().min(4)])
            }
        );
    }
    Ok(())
}

pub fn list_images(xml: PathBuf, min_width: u32) -> Result<(), String> {
    let frame = Frame::read(&xml);
    let mut v: Vec<_> = frame
        .images
        .iter()
        .filter(|(_, i)| i.extent[0] >= min_width)
        .collect();
    v.sort_by_key(|(id, i)| (std::cmp::Reverse(i.extent[0] * i.extent[1]), **id));
    for (id, i) in v.iter() {
        println!(
            "{id}: {}x{} fmt {} mips {} layers {} snapshot {}",
            i.extent[0],
            i.extent[1],
            i.format,
            i.mips,
            i.layers,
            i.snapshot.is_some()
        );
    }
    Ok(())
}

// the draws rendering into an image (colour or depth attachment), by chunk, with their pipeline's modules
pub fn writers(xml: PathBuf, id: u64) -> Result<(), String> {
    let frame = Frame::read(&xml);
    let names: victory_shader::hash::HashMap<u64, String> = std::fs::read_to_string(
        xml.parent()
            .unwrap_or(std::path::Path::new("."))
            .join("frame_events.tsv"),
    )
    .unwrap_or_default()
    .lines()
    .filter_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        Some((f.first()?.parse().ok()?, f.get(5)?.to_string()))
    })
    .collect();
    for d in &frame.draws {
        let hit = |v: &u64| frame.views.get(v).is_some_and(|w| w.image == id);
        let color = d.color_views.iter().position(hit);
        let depth = hit(&d.depth_view);
        if color.is_some() || depth {
            println!(
                "{} {}{} area {:?} {}",
                d.at,
                color.map(|c| format!("color{c} ")).unwrap_or_default(),
                if depth { "depth " } else { "" },
                d.area,
                names.get(&d.at).map(String::as_str).unwrap_or("")
            );
        }
    }
    Ok(())
}

// every pipeline's shader modules: <pipeline> <stage> <module> <sha of its SPIR-V>, stage "cs" for compute; with an
// out dir each module's SPIR-V is written there as <sha>.spv
pub fn modules(xml: PathBuf, out: Option<PathBuf>) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let store = Store::new(frame, bufdir);
    let sha = |module: u64| {
        let code = frame.module_code.get(&module).copied().unwrap_or(0);
        std::fs::read(store.path(code))
            .map(|b| crate::xml::sha(&b))
            .unwrap_or_default()
    };
    let mut rows: Vec<(u64, String, u64)> = frame
        .pipelines
        .iter()
        .map(|(&p, &m)| (p, "cs".to_string(), m))
        .collect();
    for (&p, stages) in &frame.gfx_stages {
        rows.extend(stages.iter().map(|&(s, m)| (p, format!("{s}"), m)));
    }
    rows.sort();
    for (p, s, m) in rows {
        let h = sha(m);
        if let Some(dir) = &out {
            let code = frame.module_code.get(&m).copied().unwrap_or(0);
            let _ = std::fs::copy(store.path(code), dir.join(format!("{h}.spv")));
        }
        println!("{p}\t{s}\t{m}\t{h}");
    }
    Ok(())
}

// the views in one binding of a descriptor set: <element> <view> <image> <view format>, empty slots left out; an
// image id narrows it to that image's views
pub fn slots(xml: PathBuf, set: u64, binding: u32, image: Option<u64>) -> Result<(), String> {
    let frame = Frame::read(&xml);
    let layout = frame
        .set_layout
        .get(&set)
        .and_then(|l| frame.set_layouts.get(l))
        .ok_or("no such set")?;
    let count = layout
        .iter()
        .find(|l| l.0 == binding)
        .map(|l| l.2)
        .ok_or("no such binding")?;
    let mut n = 0usize;
    for e in 0..count as u64 {
        let Some(s) = frame.slot(set, binding, e) else {
            continue;
        };
        let Some(v) = frame.views.get(&s.resource) else {
            continue;
        };
        if image.is_some_and(|i| i != v.image) {
            continue;
        }
        n += 1;
        println!("{e}\t{}\t{}\t{}", s.resource, v.image, v.format);
    }
    println!("{n} of {count} slots");
    Ok(())
}

// draws with indirect arguments between two chunks: <chunk> <buffer> <offset> <count> <stride> <console VA of the
// arguments> (the buffer's capture address less the window base; 0 when it has none)
pub fn indirect(xml: PathBuf, lo: u64, hi: u64) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let store = Store::new(frame, bufdir);
    let base = store.window_base();
    for d in frame.draws.iter().filter(|d| d.at >= lo && d.at <= hi) {
        let Some((b, off, count, stride)) = d.indirect else {
            continue;
        };
        let va = frame
            .buffers
            .get(&b)
            .and_then(|x| x.address)
            .map(|a| (a + off).wrapping_sub(base))
            .unwrap_or(0);
        println!("{}\t{b}\t{off}\t{count}\t{stride}\t{va:#x}", d.at);
    }
    Ok(())
}

// a view: its image and format, the image's format
pub fn view(xml: PathBuf, id: u64) -> Result<(), String> {
    let frame = Frame::read(&xml);
    let v = frame.views.get(&id).ok_or("no such view")?;
    let img = frame.images.get(&v.image).map(|i| i.format).unwrap_or(0);
    println!(
        "view {id}: image {} (format {img}), view format {}, type {}, mips {}+{}, layers {}+{}",
        v.image, v.format, v.view_type, v.base_mip, v.mips, v.base_layer, v.layers
    );
    Ok(())
}
