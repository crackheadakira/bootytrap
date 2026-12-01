// rdc_frame peek: descriptors at a console VA as the frame had them at a chunk, each looked up in the descriptor
// hash table of set 0 binding 2 the way the shaders do (FNV-1a over 8 dwords, 8 probes, 10-dword entries after the
// mask word): which T#s the runtime registered and which miss.

use std::path::PathBuf;
use std::rc::Rc;

use crate::images::Images;
use crate::model::Frame;
use crate::run::bind_set0;
use crate::store::Store;

pub fn peek(xml: PathBuf, at: u64, va: u64, descriptors: u64) -> Result<(), String> {
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let frame: &'static Frame = Box::leak(Box::new(Frame::read(&xml)));
    let store = Rc::new(Store::new(frame, bufdir));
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
