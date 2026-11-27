//! The instruction list parsed from LLVM AMDGPU disassembly (`tools/shader_ir.py`): every key of the Python dicts
//! is an `Option` here, because the translator tells "absent" from "false" (`"neg" in op`, `op.pop("neg")`).

use std::sync::OnceLock;

use fancy_regex::Regex as FancyRegex;
use regex::Regex;

use crate::pystr::{self, Json};

/// An operand's `r`: one register number, or a register list (`vlist` of numbers; `slist` of numbers and the
/// names `vcc_lo` / `vcc_hi`).
#[derive(Clone, Debug, PartialEq)]
pub enum Reg {
    One(i64),
    List(Vec<RegItem>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum RegItem {
    Num(i64),
    Name(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Val {
    Int(i128),
    Float(f64),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Operand {
    pub k: String,
    pub r: Option<Reg>,
    pub n: Option<i64>,
    pub t: Option<String>,
    pub v: Option<Val>,
    pub a: Option<i64>,
    pub c: Option<i64>,
    pub neg: Option<bool>,
    pub abs: Option<bool>,
    pub sext: Option<bool>,
    pub f64_literal: Option<bool>,
    /// Set by the translator: SDWA source select, SDWA destination (sel, unused), a value already in SSA form.
    pub sdwa_sel: Option<String>,
    pub sdwa_dst: Option<(String, String)>,
    pub ssa: Option<String>,
}

impl Operand {
    /// `x["r"]` of a single-register operand.
    pub fn r1(&self) -> i64 {
        match &self.r {
            Some(Reg::One(r)) => *r,
            _ => panic!("operand without a register number: {self:?}"),
        }
    }

    /// `x.get("n", 1)`.
    pub fn nn(&self) -> i64 {
        self.n.unwrap_or(1)
    }

    /// `x.get("t", "")`.
    pub fn tt(&self) -> &str {
        self.t.as_deref().unwrap_or("")
    }

    fn kind(k: &str) -> Operand {
        Operand {
            k: k.to_string(),
            ..Default::default()
        }
    }

    fn is_imm(&self) -> bool {
        self.k == "imm" || self.k == "fimm"
    }

    pub fn to_json(&self) -> Json {
        let mut m = vec![("k".to_string(), Json::Str(self.k.clone()))];
        let mut put = |k: &str, v: Json| m.push((k.to_string(), v));
        if let Some(r) = &self.r {
            put(
                "r",
                match r {
                    Reg::One(v) => Json::Int(i128::from(*v)),
                    Reg::List(items) => Json::List(
                        items
                            .iter()
                            .map(|i| match i {
                                RegItem::Num(v) => Json::Int(i128::from(*v)),
                                RegItem::Name(s) => Json::Str(s.clone()),
                            })
                            .collect(),
                    ),
                },
            );
        }
        if let Some(v) = self.n {
            put("n", Json::Int(i128::from(v)));
        }
        if let Some(v) = &self.t {
            put("t", Json::Str(v.clone()));
        }
        if let Some(v) = &self.v {
            put(
                "v",
                match v {
                    Val::Int(i) => Json::Int(*i),
                    Val::Float(f) => Json::Float(*f),
                },
            );
        }
        if let Some(v) = self.a {
            put("a", Json::Int(i128::from(v)));
        }
        if let Some(v) = self.c {
            put("c", Json::Int(i128::from(v)));
        }
        for (k, v) in [
            ("neg", self.neg),
            ("abs", self.abs),
            ("sext", self.sext),
            ("f64_literal", self.f64_literal),
        ] {
            if let Some(b) = v {
                put(k, Json::Bool(b));
            }
        }
        Json::Map(m)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Insn {
    pub op: String,
    pub args: Vec<Operand>,
    pub mods: Vec<String>,
    /// The encoding bytes as lowercase hex, None when the line has none (or an empty list).
    pub enc: Option<String>,
    pub pc: i64,
    /// A folded far branch's byte target (`fold_far_branches`).
    pub target: Option<i128>,
    /// Re-anchoring could not find the printed bytes in the blob (`translate`).
    pub normalized: Option<bool>,
    /// Program order in a PS (`interp_copy_sources`).
    pub seq: Option<i64>,
    /// A computed-I/J v_interp site (`interp_ij_analysis`).
    pub ij: Option<IjTag>,
}

/// `ins["ij"] = (kind, (p1 vdst, attr, chan), i VGPR, j VGPR)`.
#[derive(Clone, Debug, PartialEq)]
pub struct IjTag {
    pub p1: bool,
    pub key: (i64, i64, i64),
    pub i: i64,
    pub j: i64,
}

impl Insn {
    pub fn to_json(&self) -> Json {
        let mut m = vec![
            ("op".into(), Json::Str(self.op.clone())),
            (
                "args".into(),
                Json::List(self.args.iter().map(Operand::to_json).collect()),
            ),
            (
                "mods".into(),
                Json::List(self.mods.iter().map(|m| Json::Str(m.clone())).collect()),
            ),
            (
                "enc".into(),
                self.enc
                    .as_ref()
                    .map_or(Json::Null, |e| Json::Str(e.clone())),
            ),
            ("pc".into(), Json::Int(i128::from(self.pc))),
        ];
        if let Some(t) = self.target {
            m.push(("target".into(), Json::Int(t)));
        }
        if let Some(n) = self.normalized {
            m.push(("normalized".into(), Json::Bool(n)));
        }
        Json::Map(m)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParsedFile {
    pub name: String,
    pub code_start: i64,
    pub code_end: Option<i64>,
    pub insns: Vec<Insn>,
    /// How many times the listing says "invalid instruction encoding".
    pub invalid: i64,
}

impl ParsedFile {
    pub fn to_json(&self) -> Json {
        Json::Map(vec![
            ("name".into(), Json::Str(self.name.clone())),
            ("code_start".into(), Json::Int(i128::from(self.code_start))),
            (
                "code_end".into(),
                self.code_end
                    .map_or(Json::Null, |v| Json::Int(i128::from(v))),
            ),
            (
                "insns".into(),
                Json::List(self.insns.iter().map(Insn::to_json).collect()),
            ),
            ("invalid".into(), Json::Int(i128::from(self.invalid))),
        ])
    }
}

const SPECIAL: &[&str] = &[
    "vcc",
    "vcc_lo",
    "vcc_hi",
    "exec",
    "exec_lo",
    "exec_hi",
    "m0",
    "scc",
    "null",
    "off",
    "src_scc",
    "src_execz",
    "src_vccz",
    "src_lds_direct",
    "src_shared_base",
    "src_shared_limit",
    "src_private_base",
    "src_private_limit",
    "src_pops_exiting_wave_id",
    "lds",
    "flat_scratch",
    "flat_scratch_lo",
    "flat_scratch_hi",
    "ttmp",
    "tba",
    "tma",
];

struct Patterns {
    lit: Regex,
    reg_range: Regex,
    vlist: Regex,
    slist: Regex,
    ttmp: Regex,
    attr: Regex,
    target: Regex,
    int: Regex,
    float: Regex,
    enc: Regex,
    hdr: Regex,
    sendmsg: Regex,
    modwords: FancyRegex,
    modgate: Regex,
}

fn patterns() -> &'static Patterns {
    static P: OnceLock<Patterns> = OnceLock::new();
    P.get_or_init(|| {
        let full = |p: &str| Regex::new(&format!("^(?:{p})$")).unwrap();
        Patterns {
            lit: Regex::new(r"lit\((-?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+(?:e[+-]?\d+)?)?))\)").unwrap(),
            reg_range: full(r"([sv])\[(\d+):(\d+)\]"),
            vlist: full(r"\[(v\d+(?:,\s*v\d+)+)\]"),
            slist: full(r"\[((?:s\d+|vcc_lo|vcc_hi)(?:\s*,\s*(?:s\d+|vcc_lo|vcc_hi))+)\]"),
            ttmp: full(r"ttmp(\d+)|ttmp\[(\d+):(\d+)\]"),
            attr: full(r"attr(\d+)\.([xyzw])"),
            target: full(r"(pos|param|mrt|mrtz|null|prim)(\d*)"),
            int: full(r"-?(0x[0-9a-fA-F]+|\d+)"),
            float: full(r"-?\d+\.\d+(e[+-]?\d+)?"),
            enc: Regex::new(r";\s*encoding:\s*\[([^\]]*)\]").unwrap(),
            hdr: Regex::new(r"^;\s*(\S+)\s+code 0x([0-9a-f]+)\.\.0x([0-9a-f]+)").unwrap(),
            sendmsg: Regex::new(r"sendmsg\([^)]*\)").unwrap(),
            modwords: FancyRegex::new(concat!(
                r"\b(offset:(?:swizzle\([^)]*\)|\S+)|offen|idxen|glc|slc|dlc|lds|tfe|unorm|da|d16|a16|nv|r128|lwe|clamp|",
                r"mul:\d+|div:\d+|op_sel(?:_hi)?:\[[^\]]*\]|neg_lo:\[[^\]]*\]|neg_hi:\[[^\]]*\]|",
                r"dmask:\S+|dim:\S+|format:\S+|done|vm|compr|row_mask:\S+|bank_mask:\S+|",
                r"bound_ctrl:\S+|fi:\S+|offset0:\S+|offset1:\S+|gds|inst_offset:\S+|",
                r"dst_sel:\S+|dst_unused:\S+|src0_sel:\S+|src1_sel:\S+|high|dpp8:\[[^\]]*\]|",
                r"row_mirror|row_half_mirror|row_shl:\d+|row_shr:\d+|row_ror:\d+|row_share:\d+|",
                r"row_xmask:\d+|quad_perm:\[[^\]]*\])(?=\s|,|$)"))
            .unwrap(),
            // modwords without its lookahead: matches wherever modwords can, so no match skips it
                        modgate: Regex::new(concat!(
                r"\b(offset:(?:swizzle\([^)]*\)|\S+)|offen|idxen|glc|slc|dlc|lds|tfe|unorm|da|d16|a16|nv|r128|lwe|clamp|",
                r"mul:\d+|div:\d+|op_sel(?:_hi)?:\[[^\]]*\]|neg_lo:\[[^\]]*\]|neg_hi:\[[^\]]*\]|",
                r"dmask:\S+|dim:\S+|format:\S+|done|vm|compr|row_mask:\S+|bank_mask:\S+|",
                r"bound_ctrl:\S+|fi:\S+|offset0:\S+|offset1:\S+|gds|inst_offset:\S+|",
                r"dst_sel:\S+|dst_unused:\S+|src0_sel:\S+|src1_sel:\S+|high|dpp8:\[[^\]]*\]|",
                r"row_mirror|row_half_mirror|row_shl:\d+|row_shr:\d+|row_ror:\d+|row_share:\d+|",
                r"row_xmask:\d+|quad_perm:\[[^\]]*\])"))
            .unwrap(),
        }
    })
}

/// `int(s, 10)` / `int(s, 16)` of a digit string the patterns above already checked.
fn int_digits(s: &str, radix: u32) -> i128 {
    s.chars().fold(0i128, |v, c| {
        v.wrapping_mul(i128::from(radix))
            .wrapping_add(i128::from(c.to_digit(radix).unwrap_or(0)))
    })
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

/// `operand(tok)`.
pub fn operand(tok: &str) -> Operand {
    let p = patterns();
    let mut t = pystr::strip(tok).to_string();
    if t.contains("lit(") {
        // lit(V) is the constant V. A leading '-' on it is the VOP3 neg modifier, as neg(V).
        t = p.lit.replace_all(&t, "${1}").into_owned();
        if let Some(rest) = t.strip_prefix('-') {
            t = format!("neg({rest})");
        }
    }
    let neg = t.starts_with('-');
    let mut core: &str = if neg { &t[1..] } else { &t };
    let absm = char_len(core) > 2 && core.starts_with('|') && core.ends_with('|');
    if absm {
        core = &core[1..core.len() - 1];
    }
    // The commonest operands: one register, a special register, an unsigned decimal.
    if char_len(core) > 1
        && (core.starts_with('s') || core.starts_with('v'))
        && pystr::isdigit(&core[1..])
    {
        let mut o = Operand::kind(if core.starts_with('s') {
            "sgpr"
        } else {
            "vgpr"
        });
        o.r = Some(Reg::One(int_digits(&core[1..], 10) as i64));
        o.n = Some(1);
        o.neg = Some(neg);
        o.abs = Some(absm);
        return o;
    }
    if SPECIAL.contains(&core) {
        let mut o = Operand::kind("special");
        o.t = Some(core.to_string());
        o.neg = Some(neg);
        o.abs = Some(absm);
        return o;
    }
    if core.is_ascii() && pystr::isdigit(core) {
        let v = int_digits(core, 10);
        let mut o = Operand::kind("imm");
        if absm {
            o.v = Some(Val::Int(v));
            o.abs = Some(true);
            if neg {
                o.neg = Some(true);
            }
        } else {
            o.v = Some(Val::Int(if neg { -v } else { v }));
        }
        return o;
    }
    if core.contains('(') {
        let wrapped = |name: &str| -> Option<&str> {
            let inner = core
                .strip_prefix(name)?
                .strip_prefix('(')?
                .strip_suffix(')')?;
            if inner.is_empty() { None } else { Some(inner) }
        };
        if let Some(arg) = wrapped("neg") {
            // VOP3 FP negation: neg(0), neg(1.0), neg(0x3f800000), neg(|1.0|), neg(v1)
            let mut inner = operand(arg);
            if absm {
                // The outer |...| absorbs the inner neg; an outer '-' negates the result.
                inner.abs = Some(true);
                if neg {
                    inner.neg = Some(true);
                } else if inner.is_imm() {
                    inner.neg = None;
                } else {
                    inner.neg = Some(false);
                }
            } else if !neg {
                // neg on a constant stays a sign-bit modifier (neg(1) is 0x80000001, -1 is 0xffffffff).
                let new_neg = !inner.neg.unwrap_or(false);
                if !new_neg && inner.is_imm() {
                    inner.neg = None;
                } else {
                    inner.neg = Some(new_neg);
                }
            }
            return inner;
        }
        if let Some(arg) = wrapped("abs") {
            let mut inner = operand(arg);
            inner.abs = Some(true);
            if neg {
                inner.neg = Some(true);
            } else if inner.is_imm() {
                inner.neg = None;
            } else {
                inner.neg = Some(false);
            }
            return inner;
        }
        if let Some(arg) = wrapped("sext") {
            // SDWA integer sign-extension of the selected source bits
            let mut inner = operand(arg);
            inner.sext = Some(true);
            if absm {
                inner.abs = Some(true);
            }
            inner.neg = Some(inner.neg.unwrap_or(false) || neg);
            return inner;
        }
    }
    if core.contains('[') {
        if let Some(m) = p.reg_range.captures(core) {
            let lo = int_digits(&m[2], 10) as i64;
            let hi = int_digits(&m[3], 10) as i64;
            let mut o = Operand::kind(if &m[1] == "s" { "sgpr" } else { "vgpr" });
            o.r = Some(Reg::One(lo));
            o.n = Some(hi - lo + 1);
            o.neg = Some(neg);
            o.abs = Some(absm);
            return o;
        }
        if let Some(m) = p.vlist.captures(core) {
            // NSA image address: a non-contiguous VGPR list
            let mut o = Operand::kind("vlist");
            o.r = Some(Reg::List(
                m[1].split(',')
                    .map(|x| RegItem::Num(int_digits(&pystr::strip(x)[1..], 10) as i64))
                    .collect(),
            ));
            return o;
        }
        if let Some(m) = p.slist.captures(core) {
            // LLVM's VCCTuple scalar register list, e.g. [s100,s101,...,vcc_lo,vcc_hi]
            let items: Vec<RegItem> = m[1]
                .split(',')
                .map(|x| {
                    let x = pystr::strip(x);
                    if let Some(num) = x.strip_prefix('s') {
                        RegItem::Num(int_digits(num, 10) as i64)
                    } else {
                        RegItem::Name(x.to_string())
                    }
                })
                .collect();
            let mut o = Operand::kind("slist");
            o.n = Some(items.len() as i64);
            o.r = Some(Reg::List(items));
            return o;
        }
    }
    if core.starts_with("ttmp") && p.ttmp.is_match(core) {
        let mut o = Operand::kind("ttmp");
        o.t = Some(core.to_string());
        return o;
    }
    if core.starts_with("attr") {
        if let Some(m) = p.attr.captures(core) {
            let mut o = Operand::kind("attr");
            o.a = Some(int_digits(&m[1], 10) as i64);
            o.c = Some("xyzw".find(&m[2]).unwrap() as i64);
            return o;
        }
    }
    if matches!(core, "p0" | "p10" | "p20") {
        let mut o = Operand::kind("interp");
        o.t = Some(core.to_string());
        return o;
    }
    if p.target.is_match(core) && core != "null" {
        let mut o = Operand::kind("target");
        o.t = Some(core.to_string());
        return o;
    }
    if p.int.is_match(core) {
        let neg_core = core.starts_with('-');
        let digits = if neg_core { &core[1..] } else { core };
        let mut v = if digits.to_ascii_lowercase().starts_with("0x") {
            int_digits(&digits[2..], 16)
        } else {
            int_digits(digits, 10)
        };
        if neg_core {
            v = -v;
        }
        let mut o = Operand::kind("imm");
        if absm {
            o.v = Some(Val::Int(v));
            o.abs = Some(true);
            if neg {
                o.neg = Some(true);
            }
        } else {
            o.v = Some(Val::Int(if neg { -v } else { v }));
        }
        return o;
    }
    if p.float.is_match(core) {
        let x: f64 = core.parse().unwrap();
        let mut o = Operand::kind("fimm");
        if absm {
            o.v = Some(Val::Float(x));
            o.abs = Some(true);
            if neg {
                o.neg = Some(true);
            }
        } else {
            o.v = Some(Val::Float(x * if neg { -1.0 } else { 1.0 }));
            o.abs = Some(false);
        }
        return o;
    }
    const PREFIXES: &[&str] = &[
        "hwreg(",
        "sendmsg(",
        "vmcnt(",
        "expcnt(",
        "lgkmcnt(",
        "vscnt(",
        "depctr",
        "instid",
        "quad_perm",
        "row_",
        "dpp",
        "sel:",
    ];
    if PREFIXES.iter().any(|x| core.starts_with(x)) || core.contains('(') {
        let mut o = Operand::kind("special");
        o.t = Some(core.to_string());
        return o;
    }
    let mut o = Operand::kind("raw");
    o.t = Some(t.clone());
    o
}

/// `split_args(s)`: commas outside parentheses and brackets.
pub fn split_args(s: &str) -> Vec<String> {
    if !s.contains('(') && !s.contains('[') {
        let mut parts: Vec<String> = s.split(',').map(str::to_string).collect();
        if parts.last().is_some_and(|p| pystr::strip(p).is_empty()) {
            parts.pop();
        }
        return parts;
    }
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for ch in s.chars() {
        if ch == '(' || ch == '[' {
            depth += 1;
        } else if ch == ')' || ch == ']' {
            depth -= 1;
        }
        if ch == ',' && depth == 0 {
            out.push(std::mem::take(&mut cur));
        } else {
            cur.push(ch);
        }
    }
    if !pystr::strip(&cur).is_empty() {
        out.push(cur);
    }
    out
}

const F64_SOURCE_OPS: &[&str] = &[
    "v_add_f64",
    "v_cvt_f32_f64",
    "v_rcp_f64",
    "v_rsq_f64",
    "v_sqrt_f64",
    "v_frexp_mant_f64",
    "v_frexp_exp_i32_f64",
    "v_trunc_f64",
    "v_ceil_f64",
    "v_rndne_f64",
    "v_floor_f64",
];

/// `parse_line(line)`.
pub fn parse_line(line: &str) -> Option<Insn> {
    let p = patterns();
    let (code, comment) = match line.find(';') {
        Some(i) => (&line[..i], &line[i + 1..]),
        None => (line, ""),
    };
    let mut enc: Option<Vec<u8>> = None;
    if !comment.is_empty() && comment.contains("encoding") {
        if let Some(m) = p.enc.captures(line) {
            enc = Some(
                m[1].split(',')
                    .filter(|x| !pystr::strip(x).is_empty())
                    .map(|x| {
                        let x = pystr::strip(x);
                        let x = x
                            .strip_prefix("0x")
                            .or_else(|| x.strip_prefix("0X"))
                            .unwrap_or(x);
                        int_digits(x, 16) as u8
                    })
                    .collect(),
            );
        }
    }
    let (op, rest) = pystr::split_once_ws(pystr::strip(code))?;
    let mut rest = rest.unwrap_or("").to_string();
    // sendmsg(MSG_GS, GS_OP_NOP) contains a comma: keep it as one operand.
    if rest.contains("sendmsg(") {
        rest = p
            .sendmsg
            .replace_all(&rest, |m: &regex::Captures| {
                m[0].replace(", ", "|").replace(',', "|")
            })
            .into_owned();
    }
    let mut mods = Vec::new();
    if !rest.is_empty() && p.modgate.is_match(&rest) {
        let mut out = String::new();
        let mut last = 0;
        for m in p.modwords.captures_iter(&rest) {
            let m = m.expect("modwords regex");
            let whole = m.get(0).unwrap();
            out.push_str(&rest[last..whole.start()]);
            mods.push(m[1].to_string());
            last = whole.end();
        }
        out.push_str(&rest[last..]);
        rest = out;
    }
    let mut parts: Vec<String> = split_args(&rest)
        .into_iter()
        .filter(|a| !pystr::strip(a).is_empty())
        .collect();
    if op == "s_waitcnt" || op == "s_waitcnt_depctr" {
        // LLVM separates named wait counters with spaces.
        parts = parts
            .iter()
            .flat_map(|part| {
                pystr::split_ws(part)
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .collect();
    } else if parts
        .first()
        .is_some_and(|p0| pystr::split_ws(p0).count() == 2)
    {
        // 'exp pos0 v3, ...': the target is space-separated from the first operand.
        let mut v: Vec<String> = pystr::split_ws(&parts[0]).map(str::to_string).collect();
        v.extend(parts.drain(1..));
        parts = v;
    }
    let mut args: Vec<Operand> = parts.iter().map(|a| operand(a)).collect();
    if F64_SOURCE_OPS.iter().any(|x| op.starts_with(x)) {
        for (src, spelling) in args.iter_mut().skip(1).zip(parts.iter().skip(1)) {
            // LLVM prints inline integers in decimal and the separate literal dword in hex.
            if src.k == "imm" {
                if let Some(Val::Int(v)) = src.v {
                    if spelling.contains("0x") || !(-16..=64).contains(&v) {
                        src.f64_literal = Some(true);
                    }
                }
            }
        }
    }
    let enc = enc
        .filter(|e| !e.is_empty())
        .map(|e| e.iter().map(|b| format!("{b:02x}")).collect());
    Some(Insn {
        op: op.to_string(),
        args,
        mods,
        enc,
        pc: 0,
        target: None,
        normalized: None,
        seq: None,
        ij: None,
    })
}

/// `parse_file(path)` on the listing's text.
pub fn parse_text(path: &str, text: &str) -> ParsedFile {
    let p = patterns();
    let lines = pystr::splitlines(text);
    let mut info = ParsedFile {
        name: pystr::stem(path).to_string(),
        code_start: 0,
        code_end: None,
        insns: Vec::new(),
        invalid: 0,
    };
    let hdr = lines.first().and_then(|l| p.hdr.captures(l));
    let mut pc = hdr.as_ref().map_or(0, |m| int_digits(&m[2], 16) as i64);
    info.code_start = pc;
    // The end of the code range the header declares, None without a header.
    info.code_end = hdr.as_ref().map(|m| int_digits(&m[3], 16) as i64);
    let start = usize::from(lines.first().is_some_and(|l| !l.starts_with('\t')));
    for ln in &lines[start.min(lines.len())..] {
        if ln.starts_with("; ---") {
            break;
        }
        if !ln.starts_with('\t') || ln.trim_start_matches(pystr::is_space).starts_with('.') {
            continue;
        }
        let Some(mut ins) = parse_line(ln) else {
            continue;
        };
        ins.pc = pc;
        if let Some(e) = &ins.enc {
            pc += (e.len() / 2) as i64;
        }
        info.insns.push(ins);
    }
    info.invalid = lines
        .join("\n")
        .matches("invalid instruction encoding")
        .count() as i64;
    info
}

/// `parse_file(path)`: the file read as UTF-8 with undecodable bytes replaced.
pub fn parse_file(path: &str) -> std::io::Result<ParsedFile> {
    let bytes = std::fs::read(path)?;
    Ok(parse_text(path, &String::from_utf8_lossy(&bytes)))
}
