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
    pub cs: Option<Cs>,
}

pub struct Cs {
    pub user_sgprs: u32,

    /// Workgroup id components whose SGPRs follow the user data, in order
    pub tgid: Vec<u32>,

    /// Thread id components in v0..v2, minus one
    pub tid: u32,
    pub size: [u32; 3],
    pub tg_size: bool,
    pub lds_bytes: u32,
}

fn cs(path: &str, name: &str) -> Result<Cs, Unsupported> {
    // COMPUTE_PGM_RSRC2: USER_SGPR [5:1], TGID_X/Y/Z_EN [9:7], TG_SIZE_EN [10], TIDIG_COMP_CNT [12:11], LDS_SIZE
    // [23:15] in 512-byte units
    let (rsrc2, x, y, z) = crate::codegen::translate::cs_dispatch_state(path, name)?;
    let size = [x, y, z].map(|v| u32::try_from(v).unwrap_or(0));
    if !(1..=1024).contains(&(size[0] * size[1] * size[2])) {
        return Err(Unsupported("CS group size".into()));
    }
    Ok(Cs {
        user_sgprs: (rsrc2 >> 1) & 31,
        tgid: (0..3).filter(|c| (rsrc2 >> (7 + c)) & 1 != 0).collect(),
        tid: (rsrc2 >> 11) & 3,
        size,
        tg_size: (rsrc2 >> 10) & 1 != 0,
        lds_bytes: ((rsrc2 >> 15) & 0x1ff) * 512,
    })
}

pub fn load(path: &str) -> Result<Source, Unsupported> {
    let text = std::fs::read_to_string(path).map_err(|e| Unsupported(format!("read: {e}")))?;
    let parsed = ir::parse_text(path, &text);
    let pre = prelude::prelude(path)?;
    // Listings drop the words llvm-mc cannot decode (data in the code), so the blob is the truth where there is one
    let (mut code, from_blob) = match blob_code(path, &parsed) {
        Some(code) => (code, true),
        None => (listing_code(&parsed)?, false),
    };
    no_halts(&mut code, &parsed);
    let vgprs = fspx_vgprs(path, &parsed.name).unwrap_or_else(|| named_vgprs(&text));
    let cs = if pre.stage == "cs" {
        Some(cs(path, &parsed.name)?)
    } else {
        None
    };
    Ok(Source {
        name: parsed.name,
        stage: pre.stage,
        wave64: pre.wave64,
        vgprs,
        code,
        from_blob,
        cs,
    })
}

// s_sethalt as s_nop: the FSPX program that has one halts on an error path just before s_endpgm, where the wave would
// wait for a debugger that never comes; ending there is what it means without one
fn no_halts(code: &mut [u8], parsed: &ir::ParsedFile) {
    const S_NOP: [u8; 4] = [0x00, 0x00, 0x80, 0xbf];
    for ins in parsed.insns.iter().filter(|i| i.op == "s_sethalt") {
        let at = usize::try_from(ins.pc - parsed.code_start).unwrap_or(usize::MAX);
        if let Some(w) = code.get_mut(at..at + 4) {
            if w[2] == 0x8d && w[3] == 0xbf {
                w.copy_from_slice(&S_NOP);
            }
        }
    }
}

fn blob_code(path: &str, parsed: &ir::ParsedFile) -> Option<Vec<u8>> {
    let end = usize::try_from(parsed.code_end?).ok()?;
    let start = usize::try_from(parsed.code_start).ok()?;
    let blob = prelude::native_blob(path, &parsed.name).ok()?;
    (start < end && end <= blob.len()).then(|| blob[start..end].to_vec())
}

/// A compute program from listing text with `; encoding: [..]` comments and its dispatch state, no files
pub fn compute_of_text(
    name: &str,
    text: &str,
    wave64: bool,
    cs: Cs,
) -> Result<Source, Unsupported> {
    Ok(Source {
        name: name.into(),
        stage: "cs".into(),
        wave64,
        vgprs: named_vgprs(text),
        code: {
            let parsed = ir::parse_text("listing.s", text);
            let mut code = listing_code(&parsed)?;
            no_halts(&mut code, &parsed);
                    code
        },
        from_blob: false,
        cs: Some(cs),
    })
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
