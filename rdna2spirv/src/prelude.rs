//! `translate()` up to the generator (`tools/rdna2spirv.py`): the stage, the instruction list re-anchored against
//! the native blob and cut to reachable code, or checked against it, the facts the generator is seeded with, and
//! the wave size. A refusal is an `Unsupported` with the Python's message.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use regex::Regex;

use crate::fssm;
use crate::ir::{self, Insn, Operand, Reg, RegItem, Val};
use crate::pystr::Json;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

fn unsupported<T>(m: impl Into<String>) -> Result<T, Unsupported> {
    Err(Unsupported(m.into()))
}

pub const VCC_HI_SGPR: i64 = 107;

pub const BRANCHES: &[&str] = &[
    "s_branch",
    "s_cbranch_scc0",
    "s_cbranch_scc1",
    "s_cbranch_vccz",
    "s_cbranch_vccnz",
    "s_cbranch_execz",
    "s_cbranch_execnz",
];

/// RDNA2 VOP3_SDST_ENC forms have both VDST and SDST in the printed operands.
pub const VOP3_TWO_DESTS: &[&str] = &[
    "v_add_co_u32",
    "v_sub_co_u32",
    "v_subrev_co_u32",
    "v_add_co_ci_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_ci_u32",
    "v_div_scale_f32",
    "v_div_scale_f64",
    "v_mad_u64_u32",
    "v_mad_i64_i32",
];

pub fn base_op(op: &str) -> &str {
    for suf in ["_e32", "_e64", "_sdwa", "_dpp"] {
        if let Some(b) = op.strip_suffix(suf) {
            return b;
        }
    }
    op
}

/// `os.path.dirname(os.path.dirname(os.path.realpath(path)))`: the folder the .s file's folder sits in.
pub fn root_of(path: &str) -> PathBuf {
    let real = std::fs::canonicalize(path).unwrap_or_else(|_| PathBuf::from(path));
    real.parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_default()
}

/// The shader stage from the carve index next to the input folder (read once per process, from the first path's
/// index, as the Python's module-level cache), else from the name's prefix.
pub fn stage_of(name: &str, path: &str) -> String {
    static STAGES: OnceLock<Mutex<Option<HashMap<String, String>>>> = OnceLock::new();
    let lock = STAGES.get_or_init(|| Mutex::new(None));
    let mut guard = lock.lock().unwrap();
    let stages = guard.get_or_insert_with(|| {
        let mut m = HashMap::new();
        let idx = root_of(path).join("index.json");
        if let Ok(text) = std::fs::read_to_string(&idx) {
            if let Ok(serde_json::Value::Array(entries)) =
                serde_json::from_str::<serde_json::Value>(&text)
            {
                for e in entries {
                    if let (Some(file), Some(stage)) = (
                        e.get("file").and_then(|v| v.as_str()),
                        e.get("stage").and_then(|v| v.as_str()),
                    ) {
                        let key: String = file
                            .chars()
                            .take(file.chars().count().saturating_sub(5))
                            .collect();
                        m.insert(key, stage.to_string());
                    }
                }
            }
        }
        m
    });
    if let Some(s) = stages.get(name) {
        return s.clone();
    }
    let chars: Vec<char> = name.chars().collect();
    if chars.get(2) == Some(&'_') {
        chars[..2].iter().collect::<String>().to_lowercase()
    } else {
        "?".into()
    }
}

/// (fssm/<name>.fssm, fspx/<name>.code, fspx/<name>.json) next to the .s file's folder.
pub fn native_paths(path: &str, name: &str) -> (PathBuf, PathBuf, PathBuf) {
    let root = root_of(path);
    (
        root.join("fssm").join(format!("{name}.fssm")),
        root.join("fspx").join(format!("{name}.code")),
        root.join("fspx").join(format!("{name}.json")),
    )
}

/// The bytes the listing was disassembled from: the FSSM blob, or the FSPX program when there is no FSSM.
pub fn native_blob(path: &str, name: &str) -> std::io::Result<Vec<u8>> {
    let (fssm, code, _) = native_paths(path, name);
    std::fs::read(if fssm.is_file() || !code.is_file() {
        fssm
    } else {
        code
    })
}

fn le(bytes: &[u8]) -> u128 {
    bytes
        .iter()
        .rev()
        .fold(0u128, |v, &b| (v << 8) | u128::from(b))
}

/// `same_encoding`: the blob's bytes are what LLVM printed, up to the fields the hardware ignores that LLVM
/// re-encodes with its default (see the Python's docstring).
pub fn same_encoding(raw: &[u8], printed: &[u8], op: &str, operand_count: usize) -> bool {
    if raw == printed {
        return true;
    }
    if raw.len() != printed.len() || raw.len() < 8 {
        return false;
    }
    // Instructions are at most 12 bytes here; wider ones never differ only in these fields.
    if raw.len() > 16 {
        return false;
    }
    let r = le(raw);
    let mut diff = r ^ le(printed);
    let vop3 = (printed[3] >> 2) == 0x35;
    let vop3p = printed[3] == 0xCC;
    if !(vop3 || vop3p) {
        return false;
    }
    let op = base_op(op);
    let source_count: i64 = if op.starts_with("v_cmpx_") {
        2
    } else {
        let dest_count = if VOP3_TWO_DESTS.contains(&op) { 2 } else { 1 };
        operand_count as i64 - dest_count
    };
    for (index, shift) in [(1i64, 41u32), (2, 50)] {
        if 0 <= source_count
            && source_count <= index
            && (diff >> shift) & 0x1FF == 0x80
            && (r >> shift) & 0x1FF == 0
        {
            diff &= !(0x1FFu128 << shift);
        }
    }
    let two_src = op.starts_with("v_pk_") && !["fma", "mad"].iter().any(|k| op.contains(k));
    if vop3p && source_count == 2 && two_src {
        diff &= !(1u128 << 14);
    }
    diff == 0
}

/// `mix_literal`: the 32-bit literal of a v_fma_mix* LLVM printed cut to its low half, else None.
pub fn mix_literal(raw: &[u8], printed: &[u8], op: &str) -> Option<u64> {
    if !op.starts_with("v_fma_mix") || raw.len() != 12 || printed.len() != 12 || raw[3] != 0xCC {
        return None;
    }
    if !same_encoding(&raw[..8], &printed[..8], op, 4) {
        return None;
    }
    let stored = le(&raw[8..]) as u64;
    let shown = le(&printed[8..]) as u64;
    if stored == shown || shown != stored & 0xFFFF {
        return None;
    }
    Some(stored)
}

/// `restore_mix_literal`: every source the stored bytes encode as the literal (SRC field 0xff) gets its value.
pub fn restore_mix_literal(ins: &mut Insn, raw: &[u8], literal: u64) {
    let w1 = le(&raw[4..8]) as u64;
    for i in 0..3 {
        if (w1 >> (9 * i)) & 0x1FF == 0xFF && ins.args.get(1 + i).is_some_and(|a| a.k == "imm") {
            ins.args[1 + i].v = Some(Val::Int(i128::from(literal)));
        }
    }
}

fn hex_bytes(h: &str) -> Vec<u8> {
    (0..h.len() / 2)
        .map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

fn enc_len(ins: &Insn) -> i64 {
    ins.enc.as_ref().map_or(0, |e| (e.len() / 2) as i64)
}

/// `fold_far_branches`: s_getpc / s_add(c) or s_sub(b) / s_setpc into one s_branch with an explicit byte target.
pub fn fold_far_branches(insns: Vec<Insn>) -> Vec<Insn> {
    let mut folds: Vec<(usize, Insn)> = Vec::new();
    let mut i = 0;

    while i < insns.len() {
        let w = &insns[i..(i + 4).min(insns.len())];
        let ops4: Vec<&str> = w.iter().map(|x| base_op(&x.op)).collect();
        let forms = [
            ["s_getpc_b64", "s_add_u32", "s_addc_u32", "s_setpc_b64"],
            ["s_getpc_b64", "s_sub_u32", "s_subb_u32", "s_setpc_b64"],
        ];

        if w.len() == 4
            && w.iter()
                .all(|x| x.enc.as_ref().is_some_and(|e| !e.is_empty()))
            && forms.iter().any(|f| f[..] == ops4[..])
        {
            let (g, ad, ac, sp) = (&w[0], &w[1], &w[2], &w[3]);
            let reg_of = |o: &Operand| match &o.r {
                Some(Reg::One(r)) => Some(*r),
                _ => None,
            };

            let r = if g.args.first().is_some_and(|a| a.k == "sgpr") {
                reg_of(&g.args[0])
            } else {
                None
            };

            let imm = |o: Option<&Operand>| {
                o.filter(|x| x.k == "imm").and_then(|x| match x.v {
                    Some(Val::Int(v)) => Some(v),
                    _ => None,
                })
            };

            let regs2 =
                |ins: &Insn| -> Vec<Option<i64>> { ins.args.iter().take(2).map(reg_of).collect() };

            let mut ok = false;
            let mut k: i128 = 0;

            if let Some(r) = r {
                let (a2, c2) = (imm(ad.args.get(2)), imm(ac.args.get(2)));
                ok = regs2(ad) == vec![Some(r), Some(r)]
                    && a2.is_some()
                    && regs2(ac) == vec![Some(r + 1), Some(r + 1)]
                    && c2.is_some()
                    && sp.args.first().and_then(reg_of) == Some(r);

                if ok {
                    k = a2.unwrap() & 0xFFFF_FFFF;
                    let hi = c2.unwrap() & 0xFFFF_FFFF;

                    if hi == 0xFFFF_FFFF {
                        k -= 1 << 32;
                    } else if hi != 0 {
                        ok = false;
                    }

                    if ops4[1] == "s_sub_u32" {
                        k = -k;
                    }
                }
            }

            if ok {
                let enc: String = w.iter().map(|x| x.enc.clone().unwrap()).collect();

                folds.push((
                    i,
                    Insn {
                        op: "s_branch".into(),
                        args: vec![],
                        mods: vec![],
                        enc: Some(enc),
                        pc: g.pc,
                        target: Some(g.pc as i128 + 4 + k),
                        normalized: None,
                        seq: None,
                        ij: None,
                    },
                ));

                i += 4;
                continue;
            }
        }

        i += 1;
    }

    if folds.is_empty() {
        return insns;
    }

    let mut out = Vec::with_capacity(insns.len());
    let mut folds = folds.into_iter().peekable();
    let mut skip = 0;

    for (k, ins) in insns.into_iter().enumerate() {
        if skip > 0 {
            skip -= 1;
        } else if folds.peek().is_some_and(|f| f.0 == k) {
            out.push(folds.next().unwrap().1);
            skip = 3;
        } else {
            out.push(ins);
        }
    }

    out
}

/// `reachable_code`: what is reachable from the first instruction (fall-through and branch targets).
pub fn reachable_code(insns: Vec<Insn>, code_end: Option<i64>) -> Result<Vec<Insn>, Unsupported> {
    let by_pc: HashMap<i64, usize> = insns.iter().enumerate().map(|(k, i)| (i.pc, k)).collect();
    let code_end = insns
        .iter()
        .map(|i| i.pc + enc_len(i))
        .chain([code_end.unwrap_or(0)])
        .max()
        .unwrap_or(0);
    let mut seen = BTreeSet::new();
    let mut work = vec![0usize];
    while let Some(start) = work.pop() {
        let mut k = Some(start);
        while let Some(kk) = k {
            if kk >= insns.len() || seen.contains(&kk) {
                break;
            }
            seen.insert(kk);
            let ins = &insns[kk];
            let op = base_op(&ins.op);
            let nxt = ins.pc + enc_len(ins);
            if BRANCHES.contains(&op) {
                let imm = ins.args.iter().find(|x| x.k == "imm");
                let v = match imm.and_then(|x| x.v.as_ref()) {
                    Some(Val::Int(v)) => (*v & 0xFFFF) as i64,
                    _ => 0,
                };
                let tgt = match ins.target {
                    Some(t) => t,
                    None => i128::from(nxt + 4 * (if v & 0x8000 != 0 { v - 0x10000 } else { v })),
                };
                let Some(&t) = i64::try_from(tgt).ok().and_then(|t| by_pc.get(&t)) else {
                    return unsupported("branch into data");
                };
                work.push(t);
                if op == "s_branch" {
                    break;
                }
            }
            if op == "s_endpgm" || op == "s_setpc_b64" {
                break;
            }
            k = by_pc.get(&nxt).copied();
            if k.is_none() && nxt < code_end {
                return unsupported("fall-through into undecodable words");
            }
        }
    }
    let mut insns: Vec<Option<Insn>> = insns.into_iter().map(Some).collect();
    Ok(seen.into_iter().filter_map(|k| insns[k].take()).collect())
}

/// `writes_exec`: whether an instruction can change EXEC.
pub fn writes_exec(ins: &Insn) -> bool {
    let bop = base_op(&ins.op);
    if bop.starts_with("v_cmpx") || bop.contains("saveexec") || bop.contains("wrexec") {
        return true;
    }
    if ["s_cmp_", "s_cmpk_", "s_bitcmp"]
        .iter()
        .any(|p| bop.starts_with(p))
    {
        return false;
    }
    let exec =
        |o: &Operand| o.k == "special" && o.t.as_deref().is_some_and(|t| t.starts_with("exec"));
    if ins.args.first().is_some_and(exec) {
        return true;
    }
    VOP3_TWO_DESTS.contains(&bop) && ins.args.len() > 1 && exec(&ins.args[1])
}

/// `wave32_vcc_hi_as_sgpr`: every vcc_hi operand of a wave32 program becomes s107.
pub fn wave32_vcc_hi_as_sgpr(insns: &mut [Insn]) {
    for ins in insns {
        for x in ins.args.iter_mut() {
            if x.k == "special" && x.t.as_deref() == Some("vcc_hi") {
                let (neg, abs) = (x.neg.unwrap_or(false), x.abs.unwrap_or(false));
                *x = Operand {
                    k: "sgpr".into(),
                    r: Some(Reg::One(VCC_HI_SGPR)),
                    n: Some(1),
                    neg: Some(neg),
                    abs: Some(abs),
                    ..Default::default()
                };
            } else if x.k == "slist" {
                if let Some(Reg::List(items)) = &mut x.r {
                    for slot in items.iter_mut() {
                        if *slot == RegItem::Name("vcc_hi".into()) {
                            *slot = RegItem::Num(VCC_HI_SGPR);
                        }
                    }
                }
            }
        }
    }
}

/// `check_printed_encodings`: each printed encoding must be the blob's bytes at its offset.
fn check_printed_encodings(
    path: &str,
    text: &str,
    info: &mut ir::ParsedFile,
) -> Result<(), Unsupported> {
    static HDR: OnceLock<Regex> = OnceLock::new();
    let hdr = HDR
        .get_or_init(|| Regex::new(r"^;\s*(\S+)\s+code 0x([0-9a-f]+)\.\.0x([0-9a-f]+)").unwrap());
    // f.readline(): the first line including its newline; the pattern only reads its start.
    let first = text.split_inclusive('\n').next().unwrap_or("");
    let Some(m) = hdr.captures(first) else {
        return Ok(());
    };
    let lo = i64::from_str_radix(&m[2], 16).unwrap_or(0);
    let hi = i64::from_str_radix(&m[3], 16).unwrap_or(0);
    if hi <= lo {
        return Ok(());
    }
    let (fssm_p, code_p, _) = native_paths(path, &info.name);
    if !(fssm_p.is_file() || code_p.is_file()) {
        return Ok(());
    }
    let Ok(blob) = native_blob(path, &info.name) else {
        return Ok(());
    };
    if hi as usize > blob.len() {
        return Ok(());
    }
    for ins in info.insns.iter_mut() {
        let Some(e) = ins.enc.clone().filter(|e| !e.is_empty()) else {
            continue;
        };
        let enc = hex_bytes(&e);
        let s = (ins.pc.max(0) as usize).min(blob.len());
        let raw = blob[s..(s + enc.len()).min(blob.len())].to_vec();
        if !same_encoding(&raw, &enc, &ins.op, ins.args.len()) {
            if let Some(literal) = mix_literal(&raw, &enc, base_op(&ins.op)) {
                restore_mix_literal(ins, &raw, literal);
                continue;
            }
            let raw_hex: String = raw.iter().map(|b| format!("{b:02x}")).collect();
            return unsupported(format!(
                "{} at 0x{:x}: the blob holds {raw_hex}, LLVM printed {e} (a field the \
                                         disassembler dropped)",
                ins.op, ins.pc
            ));
        }
    }
    Ok(())
}

/// `fspx_wave_size`: 32 or 64 from an FSPX program's fspx/<name>.json, None when there is an FSSM blob, no json,
/// or no boolean `wave32`.
pub fn fspx_wave_size(path: &str, name: &str) -> Option<u32> {
    let (fssm_p, _, meta) = native_paths(path, name);
    if fssm_p.is_file() || !meta.is_file() {
        return None;
    }
    let text = std::fs::read_to_string(meta).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    match v.get("wave32")? {
        serde_json::Value::Bool(b) => Some(if *b { 32 } else { 64 }),
        _ => None,
    }
}

const WAVE64_MARKS: &[&str] = &[
    "exec_hi",
    "v_mbcnt_hi_u32_b32",
    "_saveexec_b64",
    "_wrexec_b64",
    "s_bcnt0_i32_b64",
    "s_bcnt1_i32_b64",
    "s_ff0_i32_b64",
    "s_ff1_i32_b64",
    "s_wqm_b64",
    "s_bfm_b64",
];

/// WAVE32_RE `_(?:saveexec|wrexec)_b32\b`.
fn wave32_mark(op: &str) -> bool {
    for pat in ["_saveexec_b32", "_wrexec_b32"] {
        let mut from = 0;
        while let Some(i) = op[from..].find(pat) {
            let end = from + i + pat.len();
            let next = op[end..].chars().next();
            if !next.is_some_and(|c| c.is_alphanumeric() || c == '_') {
                return true;
            }
            from = from + i + 1;
        }
    }
    false
}

/// The translator's state when the generator is created.
#[derive(Clone, Debug)]
pub struct Prelude {
    pub name: String,
    pub stage: String,
    pub insns: Vec<Insn>,
    pub code_end: Option<i64>,
    pub exec_static_true: bool,
    pub param_max: i64,
    pub round_mode: bool,
    pub wave64: bool,
}

impl Prelude {
    pub fn to_json(&self) -> Json {
        Json::Map(vec![
            ("name".into(), Json::Str(self.name.clone())),
            ("stage".into(), Json::Str(self.stage.clone())),
            (
                "insns".into(),
                Json::List(self.insns.iter().map(Insn::to_json).collect()),
            ),
            ("exec_static_true".into(), Json::Bool(self.exec_static_true)),
            ("param_max".into(), Json::Int(i128::from(self.param_max))),
            ("round_mode".into(), Json::Bool(self.round_mode)),
            ("wave64".into(), Json::Bool(self.wave64)),
        ])
    }
}

/// `translate(path)` up to `g = Gen(...)` and the wave-size decision.
pub fn prelude(path: &str) -> Result<Prelude, Unsupported> {
    let bytes = std::fs::read(path).map_err(|e| Unsupported(format!("EXC OSError {e}")))?;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let mut info = ir::parse_text(path, &text);
    let stage = stage_of(&info.name, path);
    if !["vs", "ps", "cs", "ms", "gs"].contains(&stage.as_str()) {
        return unsupported(format!("stage {stage}"));
    }
    if info.insns.is_empty() {
        return unsupported("no instructions (nothing tab-indented?)");
    }
    let mut insns;
    if info.invalid != 0 {
        let blob = native_blob(path, &info.name)
            .map_err(|e| Unsupported(format!("EXC FileNotFoundError {e}")))?;
        let mut pos = info.code_start;
        insns = std::mem::take(&mut info.insns);
        for ins in insns.iter_mut() {
            let enc = hex_bytes(ins.enc.as_deref().unwrap_or(""));
            let (op, operand_count) = (ins.op.clone(), ins.args.len());
            let mut skipped = 0;
            let mut at = Some(pos);
            loop {
                let a = at.unwrap();
                let s = (a.max(0) as usize).min(blob.len());
                let window = &blob[s..(s + enc.len()).min(blob.len())];
                if same_encoding(window, &enc, &op, operand_count) {
                    break;
                }
                if let Some(literal) = mix_literal(window, &enc, base_op(&op)) {
                    let window = window.to_vec();
                    restore_mix_literal(ins, &window, literal);
                    break;
                }
                let a = a + 4;
                skipped += 4;
                if skipped > 4096 || a as usize >= blob.len() {
                    at = None;
                    break;
                }
                at = Some(a);
            }
            let at = match at {
                Some(a) => a,
                None => {
                    if pos as usize + enc.len() > blob.len() {
                        return unsupported("undecodable words (cannot re-anchor)");
                    }
                    ins.normalized = Some(true);
                    pos
                }
            };
            ins.pc = at;
            pos = at + enc.len() as i64;
        }
        insns = fold_far_branches(insns);
        insns = reachable_code(insns, info.code_end)?;
        if insns.iter().any(|i| i.normalized == Some(true)) {
            return unsupported("reachable instruction with normalized encoding");
        }
    } else {
        check_printed_encodings(path, &text, &mut info)?;
        insns = std::mem::take(&mut info.insns);
    }
    let exec_static_true = !insns.iter().any(writes_exec);
    let param_max = if stage == "vs" || stage == "ms" {
        insns
            .iter()
            .filter(|i| base_op(&i.op) == "exp")
            .filter_map(|i| {
                let t = i.args.first().and_then(|a| a.t.as_deref()).unwrap_or("");
                t.strip_prefix("param")
                    .filter(|d| crate::pystr::isdigit(d))
                    .and_then(|d| d.parse::<i64>().ok())
            })
            .max()
            .unwrap_or(-1)
    } else {
        -1
    };
    let round_mode = insns.iter().any(|i| {
        i.op == "s_round_mode"
            || (i.op.starts_with("s_setreg")
                && i.args
                    .first()
                    .and_then(|a| a.t.as_deref())
                    .unwrap_or("")
                    .contains("HW_REG_MODE"))
    });
    let text_of = |i: &Insn| -> String {
        std::iter::once(i.op.clone())
            .chain(i.args.iter().map(|x| x.t.clone().unwrap_or_default()))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let w64_marks: BTreeSet<String> = insns
        .iter()
        .filter(|i| {
            let t = text_of(i);
            WAVE64_MARKS.iter().any(|m| t.contains(m))
        })
        .map(|i| base_op(&i.op).to_string())
        .collect();
    let strict_w64 = !w64_marks.is_empty();
    let code_w64 = strict_w64
        || insns.iter().any(|i| {
            base_op(&i.op).ends_with("_b64")
                && i.args
                    .iter()
                    .any(|x| matches!(x.t.as_deref(), Some("exec") | Some("vcc")))
        });
    let code_w32 = insns.iter().any(|i| wave32_mark(&i.op));
    let (fssm_p, _, _) = native_paths(path, &info.name);
    let fssm_ws = std::fs::read(&fssm_p)
        .ok()
        .and_then(|b| fssm::wave_size(&b[..b.len().min(fssm::WAVE_FLAGS_OFFSET + 4)]));
    let fspx_ws = if fssm_ws.is_none() {
        fspx_wave_size(path, &info.name)
    } else {
        None
    };
    let wave64 = if let Some(ws) = fssm_ws {
        if ws == 32 && code_w64 {
            return unsupported("FSSM wave32 header contradicts wave64 code");
        }
        if ws == 64 && code_w32 {
            return unsupported("FSSM wave64 header contradicts wave32 code");
        }
        ws == 64
    } else if let Some(ws) = fspx_ws {
        if ws == 32 && w64_marks.iter().any(|m| m != "s_bfm_b64") {
            return unsupported("FSPX wave32 dispatch state contradicts wave64 code");
        }
        if ws == 64 && code_w32 {
            return unsupported("FSPX wave64 dispatch state contradicts wave32 code");
        }
        ws == 64
    } else {
        code_w64 || stage == "ms"
    };
    if !wave64 {
        wave32_vcc_hi_as_sgpr(&mut insns);
    }
    Ok(Prelude {
        name: info.name,
        stage,
        insns,
        code_end: info.code_end,
        exec_static_true,
        param_max,
        round_mode,
        wave64,
    })
}

/// `translate()`'s basic blocks: (start pcs, blocks as instruction lists, raw successor edges per block).
pub struct Blocks {
    pub starts: Vec<i64>,
    pub blocks: Vec<Vec<Insn>>,
    pub raw_edges: Vec<Vec<usize>>,
}

fn next_pc(ins: &Insn) -> i64 {
    ins.pc + enc_len(ins)
}

fn branch_target(ins: &Insn) -> Result<i128, Unsupported> {
    if let Some(t) = ins.target {
        return Ok(t);
    }
    let Some(imm) = ins.args.iter().find(|x| x.k == "imm") else {
        return unsupported("branch without offset");
    };
    let v = match imm.v {
        Some(Val::Int(v)) => (v & 0xFFFF) as i64,
        _ => 0,
    };
    Ok(i128::from(
        next_pc(ins) + 4 * (if v & 0x8000 != 0 { v - 0x10000 } else { v }),
    ))
}

/// Leaders, blocks and successor edges, as `translate()` builds them before node splitting.
pub fn basic_blocks(insns: &[Insn]) -> Result<Blocks, Unsupported> {
    basic_blocks_owned(insns.to_vec())
}

pub fn basic_blocks_owned(insns: Vec<Insn>) -> Result<Blocks, Unsupported> {
    let mut leaders: BTreeSet<i128> = BTreeSet::from([i128::from(insns[0].pc)]);
    for ins in &insns {
        if BRANCHES.contains(&base_op(&ins.op)) {
            leaders.insert(branch_target(ins)?);
            leaders.insert(i128::from(next_pc(ins)));
        }
    }
    let pcs: std::collections::HashSet<i64> = insns.iter().map(|i| i.pc).collect();
    let starts: Vec<i64> = leaders
        .iter()
        .filter_map(|p| i64::try_from(*p).ok())
        .filter(|p| pcs.contains(p))
        .collect();
    for ins in insns.iter().filter(|i| BRANCHES.contains(&base_op(&i.op))) {
        let t = branch_target(ins)?;
        if !i64::try_from(t).is_ok_and(|t| starts.contains(&t)) {
            return unsupported("branch target outside code");
        }
    }
    let index: HashMap<i64, usize> = starts.iter().enumerate().map(|(n, p)| (*p, n)).collect();
    let mut blocks: Vec<Vec<Insn>> = vec![Vec::new(); starts.len()];
    let mut cur: isize = -1;
    for ins in insns {
        if let Some(&n) = index.get(&ins.pc) {
            cur = n as isize;
        }
        // Python's blocks[-1] when no leader precedes: the last block.
        let at = if cur < 0 {
            blocks.len() - 1
        } else {
            cur as usize
        };
        blocks[at].push(ins);
    }
    let mut raw_edges = Vec::with_capacity(blocks.len());
    for (n, blk) in blocks.iter().enumerate() {
        let last = blk.iter().find(|i| {
            let op = base_op(&i.op);
            op == "s_endpgm" || BRANCHES.contains(&op)
        });
        let fall: Vec<usize> = if n + 1 < blocks.len() {
            vec![n + 1]
        } else {
            vec![]
        };
        let edges = match last {
            None => fall,
            Some(l) if base_op(&l.op) == "s_endpgm" => vec![],
            Some(l) => {
                let t = index[&(branch_target(l)? as i64)];
                if base_op(&l.op) == "s_branch" {
                    vec![t]
                } else {
                    let mut e = vec![t];
                    e.extend(fall);
                    e
                }
            }
        };
        raw_edges.push(edges);
    }
    Ok(Blocks {
        starts,
        blocks,
        raw_edges,
    })
}
