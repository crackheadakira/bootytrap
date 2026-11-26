use std::path::Path;

use regex::Regex;

use crate::ir;
use crate::prelude::{self, Unsupported};

pub struct Source {
    pub name: String,
    pub stage: String,
    pub wave64: bool,
    pub vgprs: u16,
    pub code: Vec<u8>,

    /// Read from the blob, not rebuilt from the listing's encodings
    pub from_blob: bool,
}

pub fn load(path: &str) -> Result<Source, Unsupported> {
    let text = std::fs::read_to_string(path).map_err(|e| Unsupported(format!("read: {e}")))?;
    let parsed = ir::parse_text(path, &text);
    let pre = prelude::prelude(path)?;
    // Listings drop the words llvm-mc cannot decode (data in the code), so the blob is the truth where there is one
    let (code, from_blob) = match blob_code(path, &parsed) {
        Some(code) => (code, true),
        None => (listing_code(&parsed)?, false),
    };
    let vgprs = fspx_vgprs(path, &parsed.name).unwrap_or_else(|| named_vgprs(&text));
    Ok(Source {
        name: parsed.name,
        stage: pre.stage,
        wave64: pre.wave64,
        vgprs,
        code,
        from_blob,
    })
}

fn blob_code(path: &str, parsed: &ir::ParsedFile) -> Option<Vec<u8>> {
    let end = usize::try_from(parsed.code_end?).ok()?;
    let start = usize::try_from(parsed.code_start).ok()?;
    let blob = prelude::native_blob(path, &parsed.name).ok()?;
    (start < end && end <= blob.len()).then(|| blob[start..end].to_vec())
}

fn listing_code(parsed: &ir::ParsedFile) -> Result<Vec<u8>, Unsupported> {
    if parsed.invalid != 0 {
        return Err(Unsupported(format!(
            "{} undecoded words and no blob to read them from",
            parsed.invalid
        )));
    }
    let mut code = Vec::new();
    for ins in &parsed.insns {
        let at = usize::try_from(ins.pc - parsed.code_start).unwrap_or(usize::MAX);
        if at != code.len() {
            return Err(Unsupported(format!(
                "listing has a gap at {:#x} and no blob",
                ins.pc
            )));
        }
        let hex = ins.enc.as_deref().unwrap_or("");
        if hex.is_empty() || hex.len() % 2 != 0 {
            return Err(Unsupported(format!("no encoding at {:#x}", ins.pc)));
        }
        for i in (0..hex.len()).step_by(2) {
            let byte = u8::from_str_radix(&hex[i..i + 2], 16)
                .map_err(|_| Unsupported(format!("bad encoding at {:#x}", ins.pc)))?;
            code.push(byte);
        }
    }
    Ok(code)
}

fn fspx_vgprs(path: &str, name: &str) -> Option<u16> {
    let (_, _, json) = prelude::native_paths(path, name);
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(json).ok()?).ok()?;
    u16::try_from(v.get("vgprs")?.as_u64()?).ok()
}

// Highest VGPR named plus one, rounded up to the allocation granule of 8
fn named_vgprs(text: &str) -> u16 {
    let single = Regex::new(r"\bv(\d+)\b").unwrap();
    let range = Regex::new(r"\bv\[(\d+):(\d+)\]").unwrap();
    let mut top = 0u32;
    for line in text.lines().filter(|l| l.starts_with('\t')) {
        let code = line.split(';').next().unwrap_or("");
        for c in single.captures_iter(code) {
            top = top.max(c[1].parse::<u32>().unwrap_or(0) + 1);
        }
        for c in range.captures_iter(code) {
            top = top.max(c[2].parse::<u32>().unwrap_or(0) + 1);
        }
    }
    u16::try_from(top.max(1).div_ceil(8) * 8)
        .unwrap_or(256)
        .min(256)
}

pub fn listings(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .map(|r| {
            r.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "s"))
                .filter_map(|p| p.to_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}
