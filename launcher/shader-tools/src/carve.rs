use flate2::bufread::DeflateDecoder;
use serde_json::{json, Map, Value};
use std::{
    collections::HashSet,
    fs::{self, File},
    io::{self, Read},
    path::Path,
};

fn word(bytes: &[u8], at: usize) -> Option<usize> {
    Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize)
}

fn container(bytes: &[u8]) -> Option<(Map<String, Value>, Option<&'static str>, Option<String>)> {
    if !bytes.starts_with(b"DXBC") {
        return None;
    }

    let count = word(bytes, 28)?;
    let table_end = 32 + 4 * count;

    if table_end > bytes.len() {
        return None;
    }

    let mut parts = Map::new();
    let mut stage = None;
    let mut model = None;

    for i in 0..count {
        let at = word(bytes, 32 + 4 * i)?;
        if at < table_end {
            return None;
        }

        let name: String = bytes
            .get(at..at + 4)?
            .iter()
            .map(|&b| char::from(b))
            .collect();

        let size = word(bytes, at + 4)?;
        let payload = bytes.get(at + 8..at + 8 + size)?;

        if name == "DXIL" {
            let version = word(payload, 0)?;

            stage = [
                "ps", "vs", "gs", "hs", "ds", "cs", "lib", "", "", "", "", "", "", "ms", "as",
            ]
            .get(version >> 16)
            .copied()
            .filter(|s| !s.is_empty());

            model = Some(format!("{}.{}", (version & 65535) >> 4, version & 15));
        }

        parts.insert(name, json!(size));
    }

    Some((parts, stage, model))
}

pub fn carve(input: &Path, out: &Path, raw: bool) -> io::Result<usize> {
    let source = File::open(input)?;
    // The title files are read-only inputs and must stay unchanged during setup.
    let bytes = unsafe { memmap2::Mmap::map(&source)? };
    fs::create_dir_all(out)?;

    let mut index = Vec::new();
    let mut used = HashSet::new();
    let mut pos = 0;

    while pos < bytes.len() {
        let start = pos;
        while pos < bytes.len() && (0x21..=0x7e).contains(&bytes[pos]) {
            pos += 1;
        }

        if pos == bytes.len() {
            break;
        }

        let end = pos;
        pos += 1;

        if bytes[end] != 0 || end - start < 3 {
            continue;
        }

        let Some(&kind) = bytes.get(pos) else {
            break;
        };

        let Some(stored) = word(&bytes, pos + 1) else {
            break;
        };

        let raw_start = pos + 5;
        let is_raw = raw && bytes.get(raw_start..raw_start + 4) == Some(b"DXBC");

        let (offset, compressed, size) = if is_raw {
            (raw_start, false, stored)
        } else {
            if stored <= 16 || stored >= 64 << 20 || word(&bytes, pos + 9) != Some(stored) {
                continue;
            }

            let Some(size) = word(&bytes, pos + 13) else {
                continue;
            };

            (pos + 17, true, size)
        };

        if !(33..256 << 20).contains(&size) {
            continue;
        }

        let Some(data) = bytes.get(offset..offset + stored) else {
            continue;
        };

        let mut inflated = Vec::new();

        let data = if compressed {
            let mut decoder = DeflateDecoder::new(data);

            if decoder
                .by_ref()
                .take(size as u64 + 1)
                .read_to_end(&mut inflated)
                .is_err()
                // The stream ends before `stored` (12 bytes early in shaders.rpf): only its end and size are checked.
                || inflated.len() != size
            {
                continue;
            }

            &inflated
        } else {
            data
        };

        let Some((parts, stage, model)) = container(data) else {
            continue;
        };

        if is_raw && stage.is_none() {
            continue;
        }

        let lo = start.max(end.saturating_sub(200));
        let name_at = (lo..end - 2)
            .find(|&at| at > 0 && usize::from(bytes[at - 1]) == end - at + 1)
            .unwrap_or(lo);

        let name = std::str::from_utf8(&bytes[name_at..end]).expect("ASCII name");
        let mut base = name.replace(['<', '>', ':', '"', '/', '\\', '|', '?', '*'], "_");
        let stem = base.split('.').next().unwrap_or("").to_ascii_uppercase();

        if matches!(stem.as_str(), "CON" | "NUL" | "PRN" | "AUX")
            || (stem.len() == 4
                && (stem.starts_with("COM") || stem.starts_with("LPT"))
                && matches!(stem.as_bytes()[3], b'1'..=b'9'))
        {
            base.insert(0, '_');
        }

        let mut file = format!("{base}.dxbc");
        for suffix in 1.. {
            if used.insert(file.to_ascii_lowercase()) {
                break;
            }

            file = format!("{base}~{suffix}.dxbc");
        }

        fs::write(out.join(&file), data)?;
        index.push(
            json!({"name": name, "file": file, "offset": name_at, "kind": kind,
                          "stage": stage, "sm": model, "size": size, "parts": parts}),
        );

        pos = offset + stored;
    }

    if index.is_empty() {
        return Err(io::Error::other(format!(
            "no shaders carved from {}",
            input.display()
        )));
    }

    fs::write(
        out.join("index.json"),
        serde_json::to_vec_pretty(&index).map_err(io::Error::other)?,
    )?;

    Ok(index.len())
}

pub fn program_keys(dir: &Path) -> io::Result<()> {
    use std::io::{BufWriter, Write};

    let mut paths = fs::read_dir(dir)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<io::Result<Vec<_>>>()?;

    paths.sort();

    let mut seen = HashSet::new();
    let mut output = BufWriter::new(File::create(dir.join("program_keys.tsv"))?);

    for path in paths {
        if path.extension().is_none_or(|ext| ext != "fssm") {
            continue;
        }

        let bytes = fs::read(&path)?;
        if !bytes.starts_with(b"FSSM") {
            continue;
        }

        let Some(key) = bytes.get(0xc0..0xc8).and_then(|offset| {
            let at = usize::try_from(u64::from_le_bytes(offset.try_into().ok()?))
                .ok()?
                .checked_add(16)?;
            bytes.get(at..at.checked_add(24)?)
        }) else {
            continue;
        };

        if word(key, 0).unwrap_or_default() >> 16 != 0xd580
            || word(key, 12).unwrap_or_default() >> 16 != 0xd580
            || !seen.insert(key.to_vec())
        {
            continue;
        }

        for byte in key {
            write!(output, "{byte:02x}")?;
        }

        let name = path
            .file_stem()
            .and_then(|name| name.to_str())
            .ok_or_else(|| io::Error::other("FSSM name is not UTF-8"))?;

        writeln!(output, "\t{name}")?;
    }

    output.flush()
}
