//! Unpack the native GPU program (FSSM) from each carved shader container (was tools/fssm_unpack.py).
//!
//! DXBC container -> DXIL part -> XDAT directory: tag 0x0D is an XBCH header plus a zlib stream that inflates to
//! the FSSM blob, tag 0x0C an uncompressed FSSM blob (the text shaders the executable embeds). A container with two
//! 0x0D payloads uses the last one.

use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::Path,
};

/// Defensive per-blob ceiling, not a maximum of the XBCH format.
const MAX_FSSM_BYTES: usize = 64 << 20;
const ENDPGM: [u8; 4] = [0x00, 0x00, 0x81, 0xbf];

fn bad(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, what.into())
}

fn u32_at(d: &[u8], at: usize) -> io::Result<u32> {
    d.get(at..at + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| bad("truncated"))
}

/// The DXBC parts by FourCC; a later part with the same FourCC wins, as in the Python dict.
pub(crate) fn parts(d: &[u8]) -> io::Result<BTreeMap<[u8; 4], &[u8]>> {
    if d.len() < 32 {
        return Err(bad("truncated DXBC header"));
    }
    let count = u32_at(d, 28)? as usize;
    let table_end = 32 + 4 * count;
    if table_end > d.len() {
        return Err(bad("truncated DXBC offset table"));
    }
    let mut out = BTreeMap::new();
    for k in 0..count {
        let off = u32_at(d, 32 + 4 * k)? as usize;
        if off < table_end || off + 8 > d.len() {
            return Err(bad(format!("invalid DXBC part {k} header offset {off}")));
        }
        let size = u32_at(d, off + 4)? as usize;
        let end = off + 8 + size;
        if end > d.len() {
            return Err(bad(format!("truncated DXBC part {k} payload")));
        }
        out.insert(d[off..off + 4].try_into().unwrap(), &d[off + 8..end]);
    }
    Ok(out)
}

/// All XDAT entries in directory order.
fn xdat_entries(dxil: &[u8]) -> io::Result<Vec<(u32, &[u8])>> {
    let Some(x) = dxil.windows(4).position(|w| w == b"XDAT") else {
        return Ok(Vec::new());
    };
    if x + 12 > dxil.len() {
        return Err(bad("truncated XDAT header"));
    }
    let count = u32_at(dxil, x + 4)? as usize;
    let table_end = x + 12 + 12 * count;
    if table_end > dxil.len() {
        return Err(bad("truncated XDAT entry table"));
    }
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let at = x + 12 + 12 * k;
        let (tag, off, size) = (u32_at(dxil, at)?, u32_at(dxil, at + 4)? as usize, u32_at(dxil, at + 8)? as usize);
        let end = off + size;
        if end > dxil.len() {
            return Err(bad(format!("XDAT entry {k} extends past the DXIL part")));
        }
        if size != 0 && off < table_end && end > x {
            return Err(bad(format!("XDAT entry {k} overlaps its directory")));
        }
        out.push((tag, &dxil[off..end]));
    }
    Ok(out)
}

/// One XBCH payload inflated to its FSSM blob, `None` when it is not XBCH.
fn inflate_xbch(blob: &[u8]) -> io::Result<Option<Vec<u8>>> {
    if blob.len() < 4 || &blob[..4] != b"XBCH" {
        return Ok(None);
    }
    let stored = u32_at(blob, 8)? as usize;
    let unpacked = u32_at(blob, 16)? as usize;
    if unpacked > MAX_FSSM_BYTES {
        return Err(bad(format!("XBCH declared size {unpacked} exceeds limit {MAX_FSSM_BYTES}")));
    }
    let compressed = blob.get(24..).unwrap_or(&[]);
    if stored != compressed.len() {
        return Err(bad(format!(
            "XBCH stored size {stored} does not match payload size {}",
            compressed.len()
        )));
    }
    let mut inflate = flate2::Decompress::new(true);
    // One byte more than declared detects a stream that expands past the declared size.
    let mut data = vec![0u8; unpacked + 1];
    let status = inflate
        .decompress(compressed, &mut data, flate2::FlushDecompress::Finish)
        .map_err(|e| bad(format!("XBCH zlib: {e}")))?;
    let produced = inflate.total_out() as usize;
    data.truncate(produced);
    if produced > unpacked {
        return Err(bad(format!("decompressed XBCH exceeds declared size {unpacked}")));
    }
    if status != flate2::Status::StreamEnd {
        return Err(bad("truncated XBCH zlib stream"));
    }
    if (inflate.total_in() as usize) < compressed.len() {
        return Err(bad("trailing data after XBCH zlib stream"));
    }
    if produced != unpacked {
        return Err(bad(format!("size mismatch {produced} != {unpacked}")));
    }
    if data.len() < 6 {
        return Err(bad("truncated FSSM magic or version"));
    }
    if &data[..4] != b"FSSM" {
        return Err(bad("invalid FSSM magic"));
    }
    Ok(Some(data))
}

/// The container's FSSM blob (last tag-0x0D payload, else the last bare 0x0C one) and its XDAT tags.
fn unpack(dxbc: &[u8]) -> io::Result<(Option<Vec<u8>>, Vec<u32>, usize)> {
    let parts = parts(dxbc)?;
    let dxil = parts.get(b"DXIL").copied().unwrap_or(&[]);
    let entries = xdat_entries(dxil)?;
    let mut tags: Vec<u32> = entries.iter().map(|e| e.0).collect();
    tags.sort_unstable();
    tags.dedup();
    let blobs: Vec<&[u8]> = entries.iter().filter(|e| e.0 == 0x0D).map(|e| e.1).collect();
    if let Some(last) = blobs.last() {
        return Ok((inflate_xbch(last)?, tags, blobs.len()));
    }
    let bare = entries.iter().rev().find(|e| e.0 == 0x0C && e.1.starts_with(b"FSSM"));
    Ok((bare.map(|e| e.1.to_vec()), tags, 0))
}

/// The basenames in a carve or unpack index's `field`, with `suffix` removed.
pub(crate) fn index_stems(path: &Path, field: &str, suffix: &str) -> io::Result<Vec<String>> {
    let text = fs::read_to_string(path)?;
    let rows: Value = serde_json::from_str(text.trim_start_matches('\u{feff}'))
        .map_err(|e| bad(format!("{}: invalid JSON: {e}", path.display())))?;
    let Value::Array(rows) = rows else {
        return Err(bad(format!("{}: expected an array of shader entries", path.display())));
    };
    let mut stems = Vec::with_capacity(rows.len());
    for row in rows {
        let value = row.get(field).and_then(Value::as_str).unwrap_or("");
        let plain = !value.is_empty()
            && !value.chars().any(|c| (c as u32) < 32 || c as u32 == 127 || matches!(c, ':' | '/' | '\\'));
        let stem = value.strip_suffix(suffix).filter(|s| !s.is_empty() && *s != "." && *s != "..");
        match (plain, stem) {
            (true, Some(stem)) => stems.push(stem.to_owned()),
            _ => return Err(bad(format!("{}: expected a shader basename in {field:?}", path.display()))),
        }
    }
    stems.sort();
    stems.dedup();
    Ok(stems)
}

/// Unpack every container the carve index lists into `<src>/fssm/<name>.fssm` and write
/// `<src>/fssm_index.json`. Returns the number of blobs.
pub fn unpack_dir(src: &Path, carve_index: &Path, log: &mut dyn Write) -> io::Result<usize> {
    let out = src.join("fssm");
    fs::create_dir_all(&out)?;
    let mut rows = Vec::new();
    let mut problems: BTreeMap<&str, usize> = BTreeMap::new();
    for stem in index_stems(carve_index, "file", ".dxbc")? {
        let path = src.join(format!("{stem}.dxbc"));
        let d = fs::read(&path)
            .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))?;
        let (fssm, tags, payloads) = match unpack(&d) {
            Ok(r) => r,
            Err(_) => {
                *problems.entry("ValueError").or_default() += 1;
                continue;
            }
        };
        let Some(fssm) = fssm else {
            *problems.entry("no XBCH").or_default() += 1;
            continue;
        };
        fs::write(out.join(format!("{stem}.fssm")), &fssm)?;
        let ends: Vec<usize> = (0..fssm.len().saturating_sub(3))
            .step_by(4)
            .filter(|&i| fssm[i..i + 4] == ENDPGM)
            .collect();
        rows.push(json!({
            "name": stem, "size": fssm.len(), "magic": String::from_utf8_lossy(&fssm[..4]),
            "version": u16::from_le_bytes([fssm[4], fssm[5]]), "endpgm": ends,
            "tags": hex_sorted(&tags), "xbch_payloads": payloads,
        }));
    }
    writeln!(log, "{} FSSM blobs, problems: {problems:?}", rows.len())?;
    if rows.is_empty() {
        return Err(bad(format!("no shader in {} unpacked", src.display())));
    }
    let staged = tempfile_in(src, "fssm_index.json")?;
    fs::write(&staged, serde_json::to_vec(&rows).map_err(io::Error::other)?)?;
    fs::rename(&staged, src.join("fssm_index.json"))?;
    Ok(rows.len())
}

/// The tags as hex strings in string order, as the Python index sorted them.
fn hex_sorted(tags: &[u32]) -> Vec<String> {
    let mut out: Vec<String> = tags.iter().map(|t| format!("{t:#x}")).collect();
    out.sort();
    out
}

/// A private path beside `name` in `dir`, renamed into place once complete.
pub(crate) fn tempfile_in(dir: &Path, name: &str) -> io::Result<std::path::PathBuf> {
    Ok(dir.join(format!(".{name}.{}.tmp", std::process::id())))
}
