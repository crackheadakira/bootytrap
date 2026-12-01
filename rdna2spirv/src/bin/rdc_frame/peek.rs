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
        .or_else(|| frame.dispatches.iter().find(|d| d.at == at).map(|d| d.sets.first().copied().unwrap_or(0)))
        .ok_or("no draw or dispatch at that chunk")?;
    let buffers = bind_set0(frame, &store, &images, set0);
    let table = *buffers.get(&(0, 2)).ok_or("set 0 has no binding 2")?;
    let mask = store.word(table).unwrap_or(0);
    println!("set 0 = {set0}, table mask {mask:#x}");
    let base = store.window_base();
    for k in 0..descriptors {
        let a = va + 32 * k;
        let key: Vec<u32> = (0..8).map(|i| store.word(base + a + 4 * i).unwrap_or(0)).collect();
        let mut h: u32 = 2166136261;
        for w in &key {
            h = (h ^ w).wrapping_mul(16777619);
        }
        let mut found = None;
        for p in 0..8u32 {
            let slot = (h.wrapping_add(p)) & mask;
            let e = table + 4 + 40 * slot as u64;
            let words: Vec<u32> = (0..10).map(|i| store.word(e + 4 * i).unwrap_or(0)).collect();
            if words[9] == 0xA11CA7ED && words[..8] == key[..] {
                found = Some(words[8]);
                break;
            }
        }
        let kind = key[3] >> 28;
        println!(
            "{a:#x}: {} -> {}",
            key.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" "),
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
        let hex: Vec<String> = w.iter().map(|w| w.map_or("--------".into(), |w| format!("{w:08x}"))).collect();
        let fl: Vec<String> = w.iter().map(|w| w.map_or("-".into(), |w| format!("{:.4}", f32::from_bits(w)))).collect();
        println!("{a:#x}: {}  | {}", hex.join(" "), fl.join(" "));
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
    println!("image {id}: {w}x{h} format {fmt}{}", if hdr { " (HDR, tone-mapped)" } else { "" });
    Ok(())
}

// the images of a size, largest first, with their formats: the candidates for a frame's final picture
pub fn list_images(xml: PathBuf, min_width: u32) -> Result<(), String> {
    let frame = Frame::read(&xml);
    let mut v: Vec<_> = frame.images.iter().filter(|(_, i)| i.extent[0] >= min_width).collect();
    v.sort_by_key(|(id, i)| (std::cmp::Reverse(i.extent[0] * i.extent[1]), **id));
    for (id, i) in v.iter() {
        println!("{id}: {}x{} fmt {} mips {} layers {} snapshot {}", i.extent[0], i.extent[1], i.format, i.mips, i.layers, i.snapshot.is_some());
    }
    Ok(())
}
