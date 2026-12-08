//! Extract the DXBC containers embedded in a PE image (was tools/pe_shader_containers.py --extract): each one as
//! `<module>.dxbc`, plus an `index.json` of {name, file, stage} for the unpack step.

use serde_json::json;
use std::{fs, io, path::Path};

const MAX_CHUNKS: usize = 64;
const NAME_LIMIT: usize = 4096;

fn u32_at(d: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?) as usize)
}

/// (total size, chunks as (fourcc, start, size)) of the container at `offset`, or None when the bytes there do not
/// form one (the checks reject `DXBC` immediates and strings in ordinary code).
fn parse_container(d: &[u8], offset: usize) -> Option<(usize, Vec<([u8; 4], usize, usize)>)> {
    if d.get(offset..offset + 4)? != b"DXBC" || offset + 32 > d.len() {
        return None;
    }
    let (total, count) = (u32_at(d, offset + 24)?, u32_at(d, offset + 28)?);
    if !(32 < total && total <= d.len() - offset) || !(0 < count && count <= MAX_CHUNKS) {
        return None;
    }
    let table_end = 32 + 4 * count;
    if table_end > total {
        return None;
    }
    let mut chunks = Vec::with_capacity(count);
    for k in 0..count {
        let start = u32_at(d, offset + 32 + 4 * k)?;
        if !(table_end <= start && start <= total - 8) {
            return None;
        }
        let fourcc: [u8; 4] = d[offset + start..offset + start + 4].try_into().ok()?;
        let size = u32_at(d, offset + start + 4)?;
        if start + 8 + size > total || start % 4 != 0 || !fourcc.iter().all(|&b| (0x20..0x7F).contains(&b)) {
            return None;
        }
        chunks.push((fourcc, start, size));
    }
    if chunks.windows(2).any(|w| w[0].1 >= w[1].1) || chunks.iter().map(|c| c.1 + 8 + c.2).max()? != total {
        return None;
    }
    Some((total, chunks))
}

/// The module name in an `ILDN` part: `00 00 <u16 length> <PDB path>`; basename without `.pdb`.
fn module_name(ildn: &[u8]) -> Option<String> {
    if ildn.len() < 4 {
        return None;
    }
    let length = u16::from_le_bytes([ildn[2], ildn[3]]) as usize;
    let path = &ildn[4..(4 + length.min(NAME_LIMIT)).min(ildn.len())];
    let path = path.split(|&b| b == 0).next().unwrap_or(&[]);
    let base: String = path.rsplit(|&b| b == b'/' || b == b'\\').next().unwrap_or(&[]).iter().map(|&b| b as char).collect();
    let base = if base.to_ascii_lowercase().ends_with(".pdb") { base[..base.len() - 4].to_owned() } else { base };
    (!base.is_empty()).then_some(base)
}

fn psv0_stage(psv0: &[u8]) -> Option<&'static str> {
    if psv0.len() < 29 || u32_at(psv0, 0)? < 25 {
        return None;
    }
    match psv0[28] {
        0 => Some("ps"),
        1 => Some("vs"),
        2 => Some("gs"),
        3 => Some("hs"),
        4 => Some("ds"),
        5 => Some("cs"),
        13 => Some("ms"),
        14 => Some("as"),
        _ => None,
    }
}

/// `[^A-Za-z0-9_.-]+` -> `_`, then `._` stripped from both ends.
fn safe_stem(name: Option<&str>, index: usize) -> String {
    let mut out = String::new();
    let mut run = false;
    for c in name.unwrap_or("").chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
            out.push(c);
            run = false;
        } else if !run {
            out.push('_');
            run = true;
        }
    }
    let stem = out.trim_matches(|c| c == '.' || c == '_');
    if stem.is_empty() {
        format!("container_{index:02}")
    } else {
        stem.to_owned()
    }
}

/// Write every container in `image` to `dir` and `dir/index.json`; returns how many.
pub fn extract_pe_containers(image: &Path, dir: &Path) -> io::Result<usize> {
    let data = fs::read(image)?;
    fs::create_dir_all(dir)?;
    let mut index = Vec::new();
    let mut k = 0;
    let mut i = 0;
    while let Some(hit) = data[i..].windows(4).position(|w| w == b"DXBC") {
        let at = i + hit;
        let Some((total, chunks)) = parse_container(&data, at) else {
            i = at + 4;
            continue;
        };
        let part = |name: &[u8; 4]| {
            chunks.iter().rev().find(|c| &c.0 == name).map(|c| &data[at + c.1 + 8..at + c.1 + 8 + c.2])
        };
        let name = part(b"ILDN").and_then(module_name);
        let stage = part(b"PSV0").and_then(psv0_stage).unwrap_or("cs");
        let stem = safe_stem(name.as_deref(), k);
        let mut file = format!("{stem}.dxbc");
        let mut n = k;
        loop {
            match fs::OpenOptions::new().write(true).create_new(true).open(dir.join(&file)) {
                Ok(mut f) => {
                    io::Write::write_all(&mut f, &data[at..at + total])?;
                    break;
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    file = format!("{stem}_{n:02}.dxbc");
                    n += 1;
                }
                Err(e) => return Err(e),
            }
        }
        index.push(json!({"name": stem, "file": file, "stage": stage}));
        k += 1;
        i = at + total;
    }
    fs::write(dir.join("index.json"), serde_json::to_vec_pretty(&index).map_err(io::Error::other)?)?;
    Ok(index.len())
}
