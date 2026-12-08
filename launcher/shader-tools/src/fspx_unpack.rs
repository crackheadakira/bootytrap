//! Unpack the native compute programs in FSPX payloads (was tools/fspx_unpack.py): the ACCC part of the FidelityFX
//! DLL's containers, and the bare payloads `fspx_store` writes. Per program: `<name>.dxbc` (when it came in a
//! container), `fspx/<name>.{code,state,json}`, `disasm/<name>.s`, and `index.json` for the translator.
//!
//! FSPX: u32 'FSPX', version, entry count, total size, then {kind, offset, size, 0} entries. Kind 0 is the dispatch
//! state, 1 unknown, 6 the RDNA2 program, 7 resource words and the shader hash. The parser follows the DLL's own
//! reader's status codes (1 short, 2 not FSPX, 4 directory too long, 5 kind 0 or 6 missing).

use crate::disasm::{disasm, probe};
use serde_json::{json, Map, Value};
use std::{
    collections::{BTreeMap, HashSet},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
};

const ENDPGM: u32 = 0xBF81_0000;
const CODE_END_WORD: u32 = 0xBF9F_0000;
const PROLOGUE_SIZE: usize = 36;
const SHORT_PROLOGUE_SIZE: usize = 24;
const MCPU: &str = "gfx1030";
const FALLBACK_MCPU: &str = "gfx1013";

fn u32_at(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
}

/// (status, kind -> (offset, size)), status 0 when usable.
fn parse_fspx(data: &[u8]) -> (u32, BTreeMap<u32, (usize, usize)>) {
    if data.len() < 16 {
        return (1, BTreeMap::new());
    }
    if &data[..4] != b"FSPX" {
        return (2, BTreeMap::new());
    }
    let (count, total) = (u32_at(data, 8) as usize, (u32_at(data, 12) as usize).min(data.len()));
    let end_dir = 16 + 16 * count;
    if total < end_dir {
        return (4, BTreeMap::new());
    }
    let mut entries = BTreeMap::new();
    for k in 0..count {
        let at = 16 + 16 * k;
        let (kind, off, size) = (u32_at(data, at), u32_at(data, at + 4) as usize, u32_at(data, at + 8) as usize);
        if off < end_dir || off + size > total {
            continue;
        }
        if [0, 1, 6, 7].contains(&kind) {
            entries.insert(kind, (off, size));
        }
    }
    let nonempty = |k| entries.get(&k).is_some_and(|e: &(usize, usize)| e.1 != 0);
    if !nonempty(0) || !nonempty(6) {
        return (5, entries);
    }
    (0, entries)
}

fn dxbc_parts(c: &[u8]) -> BTreeMap<[u8; 4], &[u8]> {
    let mut out = BTreeMap::new();
    if c.len() < 32 || &c[..4] != b"DXBC" {
        return out;
    }
    let (total, nparts) = (u32_at(c, 24) as usize, u32_at(c, 28) as usize);
    if total > c.len() || 32 + 4 * nparts > c.len() {
        return out;
    }
    for k in 0..nparts {
        let po = u32_at(c, 32 + 4 * k) as usize;
        if po + 8 > c.len() {
            return BTreeMap::new();
        }
        let size = u32_at(c, po + 4) as usize;
        if po + 8 + size > c.len() {
            return BTreeMap::new();
        }
        out.insert(c[po..po + 4].try_into().unwrap(), &c[po + 8..po + 8 + size]);
    }
    out
}

/// Every DXBC container in `data` whose ACCC part holds an FSPX payload, as (offset, bytes).
fn find_containers(data: &[u8]) -> Vec<(usize, &[u8])> {
    let mut found = Vec::new();
    let mut i = 0;
    while let Some(hit) = data.get(i..).and_then(|d| d.windows(4).position(|w| w == b"DXBC")) {
        i += hit;
        if i + 32 > data.len() {
            break;
        }
        let (total, nparts) = (u32_at(data, i + 24) as usize, u32_at(data, i + 28) as usize);
        if 32 < total && total <= data.len() - i && 0 < nparts && nparts < 64 {
            let c = &data[i..i + total];
            if dxbc_parts(c).get(b"ACCC").is_some_and(|a| a.starts_with(b"FSPX")) {
                found.push((i, c));
                i += total;
                continue;
            }
        }
        i += 4;
    }
    found
}

fn decode_kind0(b: &[u8]) -> Map<String, Value> {
    let mut m = Map::new();
    if b.len() < 28 {
        let words: Vec<u32> = (0..b.len() / 4).map(|k| u32_at(b, 4 * k)).collect();
        m.insert("words".into(), json!(words));
        return m;
    }
    let w: Vec<u32> = (0..7).map(|k| u32_at(b, 4 * k)).collect();
    let (rsrc1, rsrc2) = (w[5], w[6]);
    let wave32 = (w[4] >> 20) & 1 == 1;
    m.insert("words".into(), json!(w));
    m.insert("threads".into(), json!([w[3] & 0xFFFF, w[3] >> 16, w[4] & 0xFFFF]));
    m.insert("wave32".into(), json!(wave32));
    m.insert("rsrc1".into(), json!(rsrc1));
    m.insert("rsrc2".into(), json!(rsrc2));
    m.insert("vgprs".into(), json!(((rsrc1 & 63) + 1) * if wave32 { 8 } else { 4 }));
    m.insert("user_sgprs".into(), json!((rsrc2 >> 1) & 31));
    m.insert("tgid_enable".into(), json!([(rsrc2 >> 7) & 1, (rsrc2 >> 8) & 1, (rsrc2 >> 9) & 1]));
    m.insert("tidig_comp_cnt".into(), json!((rsrc2 >> 11) & 3));
    m.insert("lds_bytes".into(), json!(((rsrc2 >> 15) & 0x1FF) * 512));
    m
}

/// (start, end) of the instructions in a kind-6 program, after its prologue; end None without s_endpgm.
fn code_range(code: &[u8]) -> (usize, Option<usize>) {
    let words: Vec<u32> = (0..code.len() / 4).map(|k| u32_at(code, 4 * k)).collect();
    let vop3 = |k: usize| words[k] >> 16 == 0xD580;
    let mut start = 0;
    if words.len() > 8 && [0, 3, 6].into_iter().all(vop3) {
        start = PROLOGUE_SIZE;
    } else if words.len() > 5 && [0, 3].into_iter().all(vop3) {
        // FSSM-style: the code runs to the s_code_end padding; the constant tables before it are data.
        let mut end = words.len();
        while end > 2 && words[end - 1] != CODE_END_WORD {
            end -= 1;
        }
        while end > 2 && words[end - 1] == CODE_END_WORD {
            end -= 1;
        }
        return (SHORT_PROLOGUE_SIZE, (end > 2).then_some(4 * end));
    }
    let end = (start..code.len().saturating_sub(3)).step_by(4).find(|&p| u32_at(code, p) == ENDPGM);
    // Python searched from `start` for the first 4-byte-aligned (absolute) match; start is a multiple of 4.
    (start, end.map(|p| p + 4))
}

fn psv_stage(parts: &BTreeMap<[u8; 4], &[u8]>) -> Option<u8> {
    let psv = parts.get(b"PSV0").copied().unwrap_or(&[]);
    if psv.len() < 4 {
        return None;
    }
    (u32_at(psv, 0) > 24 && psv.len() > 28).then(|| psv[28])
}

struct Pending {
    name: String,
    entry: Map<String, Value>,
    meta: Map<String, Value>,
    code: Vec<u8>,
    state: Vec<u8>,
    container: Option<Vec<u8>>,
    range: (usize, Option<usize>),
    wave32: bool,
}

fn pretty(v: &Value) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut ser = serde_json::Serializer::with_formatter(&mut out, fmt);
    serde::Serialize::serialize(v, &mut ser).map_err(io::Error::other)?;
    Ok(out)
}

/// Unpack the FSPX programs of `inputs` (the DLL, containers, payloads, or folders of `.fspx` payloads) into `out`,
/// disassembling each with `jobs` threads. Returns the number of programs.
pub fn unpack_fspx(inputs: &[&Path], out: &Path, jobs: usize, log: &mut dyn Write) -> io::Result<usize> {
    fs::create_dir_all(out.join("fspx"))?;
    fs::create_dir_all(out.join("disasm"))?;
    let mut files: Vec<PathBuf> = Vec::new();
    for path in inputs {
        if path.is_dir() {
            let mut payloads: Vec<PathBuf> = fs::read_dir(path)?
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "fspx"))
                .collect();
            payloads.sort();
            files.extend(payloads);
        } else {
            files.push(path.to_path_buf());
        }
    }
    let mut pending = Vec::new();
    let mut used = HashSet::new();
    let mut bad = 0;
    for path in &files {
        let data = fs::read(path)?;
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let items: Vec<(usize, Option<&[u8]>, &[u8])> = if data.starts_with(b"FSPX") {
            vec![(0, None, &data[..])]
        } else {
            find_containers(&data).into_iter().map(|(off, c)| (off, Some(c), dxbc_parts(c)[b"ACCC"])).collect()
        };
        if items.is_empty() {
            writeln!(log, "{}: no FSPX payload found", path.display())?;
            bad += 1;
            continue;
        }
        let many = items.len() > 1;
        for (n, (off, container, payload)) in items.into_iter().enumerate() {
            let mut name = if many { format!("{stem}_{n:02}") } else { stem.clone() };
            let (status, entries) = parse_fspx(payload);
            if status != 0 {
                writeln!(log, "{name}: FSPX status {status}")?;
                bad += 1;
                continue;
            }
            let base = name.clone();
            let mut number = 1;
            while used.contains(&name.to_lowercase()) {
                number += 1;
                name = format!("{base}_{number}");
            }
            used.insert(name.to_lowercase());
            let blob = |k: u32| entries.get(&k).map(|&(o, s)| payload[o..o + s].to_vec()).unwrap_or_default();
            let (code, state) = (blob(6), blob(0));
            let range = code_range(&code);
            let mut meta = Map::new();
            meta.insert("version".into(), json!(u32_at(payload, 4)));
            let directory: Map<String, Value> = entries.iter().map(|(k, (o, s))| (k.to_string(), json!([o, s]))).collect();
            meta.insert("directory".into(), Value::Object(directory));
            meta.insert("code".into(), json!({"start": range.0, "end": range.1, "prologue": range.0 > 0}));
            meta.extend(decode_kind0(&state));
            meta.insert("source".into(), json!({"file": path.file_name().unwrap().to_string_lossy(), "offset": off}));
            let stage = container.and_then(|c| psv_stage(&dxbc_parts(c)));
            let mut entry = Map::new();
            entry.insert("file".into(), json!(format!("{name}.dxbc")));
            entry.insert("stage".into(), json!(match stage {
                None | Some(5) => "cs".to_owned(),
                Some(s) => format!("psv{s}"),
            }));
            entry.insert("source_offset".into(), json!(off));
            if let Some(t) = meta.get("threads") {
                entry.insert("threads".into(), t.clone());
            }
            if let Some(w) = meta.get("wave32") {
                entry.insert("wave32".into(), w.clone());
            }
            let wave32 = meta.get("wave32").and_then(Value::as_bool) != Some(false);
            pending.push(Pending { name, entry, meta, code, state, container: container.map(<[u8]>::to_vec), range, wave32 });
        }
    }

    // One llvm-mc per program on `jobs` threads; written afterwards in input order.
    probe(MCPU)?;
    let next = AtomicUsize::new(0);
    let listings: Mutex<BTreeMap<usize, (String, usize, String, &str)>> = Mutex::default();
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(p) = pending.get(i) else { break };
                let (start, Some(end)) = p.range else { continue };
                let code = &p.code[start..end];
                let (asm, invalid, err) = disasm(code, MCPU, p.wave32);
                let mut result = (asm, invalid, err, MCPU);
                if invalid > 0 {
                    let alt = disasm(code, FALLBACK_MCPU, p.wave32);
                    if alt.1 < invalid {
                        result = (alt.0, alt.1, alt.2, FALLBACK_MCPU);
                    }
                }
                listings.lock().unwrap().insert(i, result);
            });
        }
    });
    let listings = listings.into_inner().unwrap();

    let mut index = Vec::new();
    for (i, mut p) in pending.into_iter().enumerate() {
        let mut listing = None;
        if let Some((asm, invalid, err, mcpu)) = listings.get(&i) {
            let (start, end) = (p.range.0, p.range.1.unwrap());
            if asm.trim().is_empty() {
                writeln!(log, "{}: {}", p.name, err.lines().next().unwrap_or("no output"))?;
                bad += 1;
                continue;
            }
            p.entry.insert("invalid_words".into(), json!(invalid));
            let mut text = format!(
                "; {}  code 0x{start:x}..0x{end:x} (fspx), {mcpu}, {invalid} invalid words{}\n{asm}",
                p.name,
                if p.wave32 { "" } else { ", decoded as wave64" }
            );
            if !err.trim().is_empty() {
                text += &format!("\n; --- llvm-mc messages ---\n; {}\n", err.trim().replace('\n', "\n; "));
            }
            listing = Some(text);
        }
        if let Some(c) = &p.container {
            fs::write(out.join(format!("{}.dxbc", p.name)), c)?;
        }
        fs::write(out.join("fspx").join(format!("{}.code", p.name)), &p.code)?;
        fs::write(out.join("fspx").join(format!("{}.state", p.name)), &p.state)?;
        fs::write(out.join("fspx").join(format!("{}.json", p.name)), pretty(&Value::Object(p.meta))?)?;
        if let Some(text) = listing {
            fs::write(out.join("disasm").join(format!("{}.s", p.name)), text)?;
        }
        index.push(Value::Object(p.entry));
    }
    let count = index.len();
    fs::write(out.join("index.json"), pretty(&Value::Array(index))?)?;
    writeln!(log, "{count} FSPX program(s) unpacked to {}", out.display())?;
    if bad > 0 {
        return Err(io::Error::other(format!("{bad} FSPX input(s) failed")));
    }
    Ok(count)
}
