//! Extract the native compute programs from shaders.rpf as FSPX payloads (was tools/fspx_rpf_extract.py).
//!
//! After the shader entries, shaders.rpf ends with zlib streams at 16-byte boundaries, each inflating to 64 KiB (the
//! last to less); back to back they make the "PS\0\x09" store the title reads (docs/fspx.md). Each compute entry
//! (u64 key, f0..f3 with f3 == f1 + 1) is paired with its kind-0 (dispatch state), kind-1 and kind-7 metadata and the
//! kind-6 program whose prologue carries the kind-7 entry's shader hash.

use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fmt::Write as _,
    fs, io,
    path::Path,
};

const MAGIC: &[u8; 4] = b"PS\x00\x09";
const CHUNK: usize = 65536;
const KIND0_FIRST: u32 = 0x4005CF00;
const KIND7_FIRST: u32 = 0x403;

fn u32_at(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
}

fn err(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Inflate one zlib stream from `input`: (output, bytes consumed, stream ended). `limit` caps the output.
fn inflate(input: &[u8], limit: usize) -> (Vec<u8>, usize, bool) {
    let mut z = flate2::Decompress::new(true);
    let mut out = Vec::with_capacity(limit.min(2 * CHUNK));
    loop {
        if out.len() >= limit {
            return (out, z.total_in() as usize, false);
        }
        out.reserve((limit - out.len()).min(CHUNK));
        let before = (z.total_in(), z.total_out());
        let room = (limit - out.len()).min(out.capacity() - out.len());
        let start = out.len();
        out.resize(start + room, 0);
        let status = z.decompress(&input[z.total_in() as usize..], &mut out[start..], flate2::FlushDecompress::None);
        out.truncate(start + (z.total_out() - before.1) as usize);
        match status {
            Ok(flate2::Status::StreamEnd) => return (out, z.total_in() as usize, true),
            Ok(_) if (z.total_in(), z.total_out()) == before => return (out, z.total_in() as usize, false),
            Ok(_) => {}
            Err(_) => return (Vec::new(), 0, false),
        }
    }
}

/// Offset of the first zlib stream at a 16-byte boundary that inflates to the store header.
fn store_start(rpf: &[u8]) -> io::Result<usize> {
    let mut pos = 0;
    while pos + 1 < rpf.len() {
        if rpf[pos] == 0x78 && (usize::from(rpf[pos]) * 256 + usize::from(rpf[pos + 1])) % 31 == 0 {
            let (head, _, _) = inflate(&rpf[pos..(pos + 4096).min(rpf.len())], 4);
            if head.as_slice() == MAGIC {
                return Ok(pos);
            }
        }
        pos += 16;
    }
    Err(err("no native program store (a zlib stream inflating to 'PS\\0\\x09') in the archive".into()))
}

fn inflate_store(rpf: &[u8], mut pos: usize) -> Vec<u8> {
    let mut store = Vec::new();
    while pos < rpf.len() {
        let window = &rpf[pos..(pos + 2 * CHUNK + 4096).min(rpf.len())];
        let (data, used, ended) = inflate(window, usize::MAX);
        if !ended {
            break;
        }
        let short = data.len() < CHUNK;
        store.extend_from_slice(&data);
        pos = (pos + used + 15) & !15;
        if short {
            break;
        }
    }
    store
}

/// The FSPX payload layout runtime/shaders/shader_library.h builds: header, a directory entry per part, the parts
/// at 16-byte boundaries.
fn payload(parts: &[(u32, &[u8])]) -> Vec<u8> {
    let align = |v: usize| (v + 15) & !15;
    let mut at = align(16 + 16 * parts.len());
    let mut offsets = Vec::new();
    for (_, data) in parts {
        offsets.push(at);
        at = align(at + data.len());
    }
    let mut out = vec![0u8; at];
    out[0..4].copy_from_slice(b"FSPX");
    for (i, v) in [1u32, parts.len() as u32, at as u32].into_iter().enumerate() {
        out[4 + 4 * i..8 + 4 * i].copy_from_slice(&v.to_le_bytes());
    }
    for (i, ((kind, data), off)) in parts.iter().zip(&offsets).enumerate() {
        for (j, v) in [*kind, *off as u32, data.len() as u32].into_iter().enumerate() {
            let p = 16 + 16 * i + 4 * j;
            out[p..p + 4].copy_from_slice(&v.to_le_bytes());
        }
        out[*off..off + data.len()].copy_from_slice(data);
    }
    out
}

type Program<'a> = (u64, &'a [u8], &'a [u8], &'a [u8], &'a [u8]);

fn extract(store: &[u8]) -> io::Result<Vec<Program<'_>>> {
    if store.len() < 0x80 || &store[..4] != MAGIC {
        return Err(err("the store does not start with the 'PS\\0\\x09' header".into()));
    }
    let (records, compute) = (u32_at(store, 0x50) as usize, u32_at(store, 0x54) as usize);
    let code0 = store.len().checked_sub(u32_at(store, 0x64) as usize).ok_or_else(|| err("code region".into()))?;
    let meta0 = code0.checked_sub(u32_at(store, 0x60) as usize).ok_or_else(|| err("metadata region".into()))?;
    let table0 = 0x80 + records * 0x70;
    if !(0x80 <= table0 && table0 <= meta0 && meta0 <= code0) || (meta0 - table0) % 24 != 0 {
        return Err(err(format!("store regions do not fit: table {table0}, metadata {meta0}, code {code0}")));
    }
    let entries: Vec<(u64, u32, u32, u32, u32)> = (table0..meta0)
        .step_by(24)
        .map(|o| {
            let key = u64::from_le_bytes(store[o..o + 8].try_into().unwrap());
            (key, u32_at(store, o + 8), u32_at(store, o + 12), u32_at(store, o + 16), u32_at(store, o + 20))
        })
        .filter(|e| e.4 == e.2.wrapping_add(1))
        .collect();
    if entries.len() != compute {
        return Err(err(format!("{} compute entries, the header says {compute}", entries.len())));
    }
    let kind0: Vec<usize> = (meta0..code0.saturating_sub(28)).step_by(4).filter(|&o| u32_at(store, o) == KIND0_FIRST).collect();
    let kind7: Vec<usize> = (meta0 + 20..code0.saturating_sub(12))
        .step_by(4)
        .filter(|&o| u32_at(store, o) == KIND7_FIRST && u32_at(store, o - 16) == 3 && store[o - 12..o].iter().all(|&b| b == 0))
        .collect();
    let rank = |vals: BTreeSet<u32>| vals.into_iter().enumerate().map(|(i, v)| (v, i)).collect::<HashMap<u32, usize>>();
    let rank0 = rank(entries.iter().map(|e| e.1).collect());
    let rank7 = rank(entries.iter().map(|e| e.4).collect());
    if rank0.len() != kind0.len() || rank7.len() != kind7.len() {
        return Err(err(format!(
            "{} kind-0 and {} kind-7 part numbers, but {} kind-0 and {} kind-7 entries in the metadata",
            rank0.len(),
            rank7.len(),
            kind0.len(),
            kind7.len()
        )));
    }
    let mut code: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for o in (code0..store.len()).step_by(256) {
        if o + 24 <= store.len() && store[o + 2..o + 4] == [0x80, 0xd5] && store[o + 14..o + 16] == [0x80, 0xd5] {
            code.entry((u32_at(store, o + 8), u32_at(store, o + 20))).or_default().push(o);
        }
    }
    let mut out = Vec::with_capacity(entries.len());
    for &(key, f0, _f1, _f2, f3) in &entries {
        let (o0, o7) = (kind0[rank0[&f0]], kind7[rank7[&f3]]);
        let k7 = &store[o7..o7 + u32_at(store, o7 + 4) as usize + 20];
        let size = 4 * u32_at(k7, 8) as usize;
        let mut found: Option<BTreeSet<&[u8]>> = None;
        for j in (0..k7.len().saturating_sub(16)).step_by(4) {
            if let Some(starts) = code.get(&(u32_at(k7, j + 4), u32_at(k7, j + 12))) {
                found = Some(starts.iter().map(|&s| &store[s..(s + size).min(store.len())]).collect());
                break;
            }
        }
        let program = match found {
            Some(set) if set.len() == 1 => set.into_iter().next().unwrap(),
            _ => return Err(err(format!("key {key:016x}: no single program carries its kind-7 entry's hash"))),
        };
        out.push((key, &store[o0..o0 + 28], &store[o7 - 20..o7], program, k7));
    }
    Ok(out)
}

/// Write `<out>/<sha256>.fspx` per distinct payload and `<out>/keys.tsv`; returns (programs, distinct payloads).
pub fn extract_fspx_store(rpf_path: &Path, out: &Path) -> io::Result<(usize, usize)> {
    let rpf = fs::read(rpf_path)?;
    let store = inflate_store(&rpf, store_start(&rpf)?);
    let programs = extract(&store)?;
    fs::create_dir_all(out)?;
    let mut names: BTreeMap<String, ()> = BTreeMap::new();
    let mut keys = String::new();
    for &(key, k0, k1, k6, k7) in &programs {
        let data = payload(&[(0, k0), (1, k1), (6, k6), (7, k7)]);
        let name = format!("{:x}", Sha256::digest(&data));
        if names.insert(name.clone(), ()).is_none() {
            fs::write(out.join(format!("{name}.fspx")), &data)?;
        }
        writeln!(keys, "{key:016x}\t{name}").unwrap();
    }
    fs::write(out.join("keys.tsv"), keys)?;
    Ok((programs.len(), names.len()))
}
