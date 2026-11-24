//! SPIR-V assembler: SPIR-V assembly text to binary words, as `tools/spirv_asm.py` writes them (byte for byte,
//! errors included). The literal rules follow SPIRV-Tools; the parsing of numbers follows Python's `int(tok, 0)` and
//! `float(tok)`, which the Python assembler used.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use super::pynum::{self, PyInt};
use super::tables::{BIT_ENUMS, GLSL_STD_450, INSTRUCTIONS, VALUE_ENUMS};

pub const SPIRV_MAGIC: u32 = 0x0723_0203;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Quant {
    One,
    Many,
    Optional,
}

pub struct Insn {
    pub name: &'static str,
    pub opcode: u16,
    pub has_type: bool,
    pub has_result: bool,
    pub operands: &'static [(&'static str, Quant)],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsmError(pub String);

impl std::fmt::Display for AsmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AsmError {}

type Result<T> = std::result::Result<T, AsmError>;

fn err<T>(line: usize, message: impl std::fmt::Display) -> Result<T> {
    Err(AsmError(format!("line {line}: {message}")))
}

pub fn target_env_version(env: &str) -> Option<u32> {
    Some(match env {
        "vulkan1.0" => 0x0001_0000,
        "vulkan1.1" => 0x0001_0300,
        "vulkan1.2" => 0x0001_0500,
        "vulkan1.3" | "vulkan1.4" => 0x0001_0600,
        "spv1.0" => 0x0001_0000,
        "spv1.1" => 0x0001_0100,
        "spv1.2" => 0x0001_0200,
        "spv1.3" => 0x0001_0300,
        "spv1.4" => 0x0001_0400,
        "spv1.5" => 0x0001_0500,
        "spv1.6" => 0x0001_0600,
        _ => return None,
    })
}

fn is_id_kind(kind: &str) -> bool {
    matches!(
        kind,
        "IdRef" | "IdResult" | "IdResultType" | "IdScope" | "IdMemorySemantics"
    )
}

/// A fixed-arity instruction whose operands are all ids (OpIAdd, OpStore, OpBranch, ...): encoded without per-operand
/// dispatch. OpSwitch and OpExtInst are excluded as in the Python.
struct PureId {
    opcode: u16,
    has_type: bool,
    has_result: bool,
    min_args: usize,
    has_var: bool,
}

type EnumTable = HashMap<&'static str, (u32, &'static [&'static str])>;

struct Grammar {
    insns: HashMap<&'static str, &'static Insn>,
    pure: HashMap<&'static str, PureId>,
    type_definitions: HashSet<&'static str>,
    value_enums: HashMap<&'static str, EnumTable>,
    bit_enums: HashMap<&'static str, EnumTable>,
    glsl: HashMap<&'static str, u32>,
}

fn grammar() -> &'static Grammar {
    static GRAMMAR: OnceLock<Grammar> = OnceLock::new();
    GRAMMAR.get_or_init(|| {
        let insns: HashMap<_, _> = INSTRUCTIONS.iter().map(|i| (i.name, i)).collect();
        let mut pure = HashMap::new();
        for i in INSTRUCTIONS.iter() {
            if i.name == "OpSwitch" || i.name == "OpExtInst" {
                continue;
            }
            if i.operands
                .iter()
                .all(|(k, q)| is_id_kind(k) && matches!(q, Quant::One | Quant::Many))
            {
                let has_var = i.operands.last().is_some_and(|(_, q)| *q == Quant::Many);
                if !has_var
                    || i.operands[..i.operands.len() - 1]
                        .iter()
                        .all(|(_, q)| *q == Quant::One)
                {
                    pure.insert(
                        i.name,
                        PureId {
                            opcode: i.opcode,
                            has_type: i.has_type,
                            has_result: i.has_result,
                            min_args: i.operands.len() - usize::from(has_var),
                            has_var,
                        },
                    );
                }
            }
        }
        let type_definitions = INSTRUCTIONS
            .iter()
            .filter(|i| i.has_result && i.name.starts_with("OpType"))
            .map(|i| i.name)
            .collect();
        let table = |src: &'static [(
            &'static str,
            &'static [(&'static str, u32, &'static [&'static str])],
        )]| {
            src.iter()
                .map(|(kind, entries)| {
                    (
                        *kind,
                        entries.iter().map(|(n, v, p)| (*n, (*v, *p))).collect(),
                    )
                })
                .collect()
        };
        Grammar {
            insns,
            pure,
            type_definitions,
            value_enums: table(&VALUE_ENUMS),
            bit_enums: table(&BIT_ENUMS),
            glsl: GLSL_STD_450.iter().copied().collect(),
        }
    })
}

/// Python's `str.isspace()` for one character: what `str.split()` splits on.
fn py_space(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\u{b}' | '\u{c}' | '\r' | '\u{1c}'..='\u{1f}' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}'
        | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

/// Python's `str.splitlines()`: the line boundaries it knows, `\r\n` as one.
fn py_splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let boundary = matches!(
            c,
            '\n' | '\r'
                | '\u{b}'
                | '\u{c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if !boundary {
            continue;
        }
        lines.push(&text[start..i]);
        let mut end = i + c.len_utf8();
        if c == '\r' {
            if let Some(&(j, '\n')) = chars.peek() {
                chars.next();
                end = j + 1;
            }
        }
        start = end;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// One line's tokens, `;` comments outside quoted strings stripped (`_tokenize_line`). Every token is a slice of
/// the line: a quoted one runs from its opening quote to its closing quote, escapes kept.
fn tokenize<'a>(line: &'a str, lineno: usize, tokens: &mut Vec<&'a str>) -> Result<()> {
    tokens.clear();
    if !line.contains('"') {
        let code = match line.find(';') {
            Some(semi) => &line[..semi],
            None => line,
        };
        tokens.extend(code.split(py_space).filter(|t| !t.is_empty()));
        return Ok(());
    }
    let mut it = line.char_indices().peekable();
    while let Some(&(i, ch)) = it.peek() {
        if ch <= ' ' {
            it.next();
            continue;
        }
        if ch == ';' {
            break;
        }
        if ch == '"' {
            it.next();
            let mut end = None;
            while let Some((j, c)) = it.next() {
                if c == '\\' && it.peek().is_some() {
                    it.next();
                } else if c == '"' {
                    end = Some(j + 1);
                    break;
                }
            }
            let Some(end) = end else {
                return err(lineno, "unterminated string literal");
            };
            tokens.push(&line[i..end]);
            continue;
        }
        let mut end = line.len();
        it.next();
        while let Some(&(j, c)) = it.peek() {
            if c <= ' ' || c == ';' {
                end = j;
                break;
            }
            it.next();
        }
        tokens.push(&line[i..end]);
    }
    Ok(())
}

fn unquote(tok: &str, lineno: usize) -> Result<String> {
    if tok.chars().count() < 2 || !tok.starts_with('"') || !tok.ends_with('"') {
        return err(
            lineno,
            format!("expected string literal, got {}", pynum::repr(tok)),
        );
    }
    let raw: Vec<char> = tok.chars().collect();
    let raw = &raw[1..raw.len() - 1];
    // SPIRV-Tools decodes \<ch> as the literal character <ch>.
    let mut out = String::new();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == '\\' && i + 1 < raw.len() {
            out.push(raw[i + 1]);
            i += 2;
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn string_words(text: &str, out: &mut Vec<u32>) {
    let mut raw = text.as_bytes().to_vec();
    raw.push(0);
    while raw.len() % 4 != 0 {
        raw.push(0);
    }
    out.extend(
        raw.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
    );
}

fn parse_int(tok: &str, lineno: usize) -> Result<PyInt> {
    match pynum::int0(tok) {
        Some(v) => Ok(v),
        None => err(
            lineno,
            format!("invalid integer literal {}", pynum::repr(tok)),
        ),
    }
}

/// The bits of integer literal `tok` for a `width`-bit integer type, refused where spirv-as refuses it
/// (`_int_literal`): unsigned takes 0..2^width-1 and no minus sign; signed takes its range, or a bare hex literal read
/// as the bit pattern. Returned as max(width, 32) bits.
fn int_literal(tok: &str, width: u32, signed: bool, lineno: usize) -> Result<u64> {
    let val = parse_int(tok, lineno)?;
    let kind = if signed { "signed" } else { "unsigned" };
    let fits = |v: &PyInt| -> Option<i128> { v.value() };
    let too_big = || {
        err(
            lineno,
            format!("integer {tok} does not fit in a {width}-bit {kind} integer"),
        )
    };
    let value: i128;
    if !signed {
        if tok.starts_with('-') {
            return err(
                lineno,
                format!("cannot put a negative number in an unsigned literal: {tok}"),
            );
        }
        let Some(v) = fits(&val) else {
            return too_big();
        };
        if width < 127 && (v >> width) != 0 {
            return too_big();
        }
        value = v;
    } else {
        let hex =
            tok.len() >= 2 && tok.as_bytes()[0] == b'0' && matches!(tok.as_bytes()[1], b'x' | b'X');
        let v = fits(&val);
        if hex && v.is_some_and(|v| width < 127 && (v >> width) == 0) {
            let mut v = v.unwrap();
            if (v >> (width - 1)) != 0 {
                v -= 1i128 << width;
            }
            value = v;
        } else {
            let Some(v) = v else { return too_big() };
            if width >= 127 || !(-(1i128 << (width - 1)) <= v && v < (1i128 << (width - 1))) {
                return too_big();
            }
            value = v;
        }
    }
    let bits = width.max(32);
    let mask: u128 = if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    };
    Ok(((value as u128) & mask) as u64)
}

fn u32_literal(tok: &str, lineno: usize) -> Result<u32> {
    Ok(int_literal(tok, 32, false, lineno)? as u32)
}

#[derive(Clone, Copy)]
enum TypeInfo {
    Int { width: i128, signed: bool },
    Float { width: i128 },
}

fn context_number(
    tok: &str,
    info: Option<TypeInfo>,
    lineno: usize,
    out: &mut Vec<u32>,
) -> Result<()> {
    match info {
        None => err(lineno, "OpConstant references unknown scalar type"),
        Some(TypeInfo::Int { width, signed }) => {
            if width > 32 && width != 64 {
                return err(
                    lineno,
                    format!("unsupported integer constant width {width}"),
                );
            }
            let val = int_literal(tok, width as u32, signed, lineno)?;
            if width <= 32 {
                out.push(val as u32);
            } else {
                out.push(val as u32);
                out.push((val >> 32) as u32);
            }
            Ok(())
        }
        Some(TypeInfo::Float { width }) => {
            let bits = float_bits(tok, width, lineno)?;
            if width <= 32 {
                out.push(bits as u32);
            } else if width == 64 {
                out.push(bits as u32);
                out.push((bits >> 32) as u32);
            } else {
                return err(lineno, format!("unsupported float constant width {width}"));
            }
            Ok(())
        }
    }
}

fn float_bits(tok: &str, width: i128, lineno: usize) -> Result<u64> {
    match pynum::float_bits(tok, width) {
        pynum::FloatBits::Bits(b) => Ok(b),
        pynum::FloatBits::UnsupportedWidth => {
            err(lineno, format!("unsupported float constant width {width}"))
        }
        pynum::FloatBits::Invalid => err(
            lineno,
            format!("invalid float literal {}", pynum::repr(tok)),
        ),
    }
}

struct Assembler<'a> {
    g: &'static Grammar,
    sym_to_id: HashMap<&'a str, u32>,
    next_id: u32,
    type_info: HashMap<u32, TypeInfo>,
    ext_imports: HashMap<u32, &'static HashMap<&'static str, u32>>,
}

struct OperandCtx {
    res_type: Option<u32>,
    ext: Option<&'static HashMap<&'static str, u32>>,
    switch: Option<(u32, bool)>,
}

impl<'a> Assembler<'a> {
    fn id(&mut self, tok: &'a str, lineno: usize) -> Result<u32> {
        if !tok.starts_with('%') {
            return err(lineno, format!("expected %id, got {}", pynum::repr(tok)));
        }
        if let Some(&v) = self.sym_to_id.get(tok) {
            return Ok(v);
        }
        let valid = tok.len() > 1
            && tok[1..]
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if !valid {
            return err(lineno, format!("invalid ID {}", pynum::repr(tok)));
        }
        let v = self.next_id;
        self.next_id += 1;
        self.sym_to_id.insert(tok, v);
        Ok(v)
    }

    fn operand(
        &mut self,
        kind: &str,
        toks: &[&'a str],
        idx: usize,
        lineno: usize,
        ctx: &OperandCtx,
        out: &mut Vec<u32>,
    ) -> Result<usize> {
        if is_id_kind(kind) {
            out.push(self.id(toks[idx], lineno)?);
            return Ok(idx + 1);
        }
        match kind {
            "LiteralInteger" => {
                out.push(u32_literal(toks[idx], lineno)?);
                return Ok(idx + 1);
            }
            "LiteralFloat" => {
                out.push(float_bits(toks[idx], 32, lineno)? as u32);
                return Ok(idx + 1);
            }
            "LiteralString" => {
                string_words(&unquote(toks[idx], lineno)?, out);
                return Ok(idx + 1);
            }
            "LiteralContextDependentNumber" => {
                let info = ctx.res_type.and_then(|t| self.type_info.get(&t).copied());
                context_number(toks[idx], info, lineno, out)?;
                return Ok(idx + 1);
            }
            "LiteralExtInstInteger" => {
                let tok = toks[idx];
                match ctx.ext.and_then(|t| t.get(tok)) {
                    Some(&v) => out.push(v),
                    None => out.push(u32_literal(tok, lineno)?),
                }
                return Ok(idx + 1);
            }
            "PairLiteralIntegerIdRef" => {
                let tok = toks[idx];
                // Selector of unknown type: one word, read as signed only when the literal is negative.
                let (width, signed) = ctx.switch.unwrap_or((32, tok.starts_with('-')));
                let val = int_literal(tok, width, signed, lineno)?;
                if width == 64 {
                    out.push(val as u32);
                    out.push((val >> 32) as u32);
                } else {
                    out.push(val as u32);
                }
                if idx + 1 >= toks.len() {
                    return err(lineno, format!("missing label in {kind}"));
                }
                out.push(self.id(toks[idx + 1], lineno)?);
                return Ok(idx + 2);
            }
            "PairIdRefIdRef" => {
                if idx + 1 >= toks.len() {
                    return err(lineno, format!("missing second id in {kind}"));
                }
                out.push(self.id(toks[idx], lineno)?);
                out.push(self.id(toks[idx + 1], lineno)?);
                return Ok(idx + 2);
            }
            "PairIdRefLiteralInteger" => {
                if idx + 1 >= toks.len() {
                    return err(lineno, format!("missing literal in {kind}"));
                }
                out.push(self.id(toks[idx], lineno)?);
                out.push(u32_literal(toks[idx + 1], lineno)?);
                return Ok(idx + 2);
            }
            "LiteralSpecConstantOpInteger" => {
                let opname = toks[idx];
                let sub = self
                    .g
                    .insns
                    .get(opname)
                    .or_else(|| self.g.insns.get(format!("Op{opname}").as_str()));
                let Some(sub) = sub.copied() else {
                    return err(
                        lineno,
                        format!("unknown OpSpecConstantOp opcode {}", pynum::repr(opname)),
                    );
                };
                out.push(u32::from(sub.opcode));
                let mut idx = idx + 1;
                for &(sk, sq) in sub.operands {
                    match sq {
                        Quant::Many => {
                            while idx < toks.len() {
                                idx = self.operand(sk, toks, idx, lineno, ctx, out)?;
                            }
                        }
                        Quant::Optional => {
                            if idx < toks.len() {
                                idx = self.operand(sk, toks, idx, lineno, ctx, out)?;
                            }
                        }
                        Quant::One => {
                            if idx >= toks.len() {
                                return err(lineno, format!("missing operand {sk} for {opname}"));
                            }
                            idx = self.operand(sk, toks, idx, lineno, ctx, out)?;
                        }
                    }
                }
                return Ok(idx);
            }
            _ => {}
        }
        if let Some(table) = self.g.value_enums.get(kind) {
            let tok = toks[idx];
            let Some(&(val, params)) = table.get(tok) else {
                if starts_numeric(tok) {
                    out.push(u32_literal(tok, lineno)?);
                    return Ok(idx + 1);
                }
                return err(lineno, format!("unknown {kind} value {}", pynum::repr(tok)));
            };
            out.push(val);
            let mut idx = idx + 1;
            for pk in params {
                if idx >= toks.len() {
                    return err(lineno, format!("missing parameter {pk} for {kind}.{tok}"));
                }
                idx = self.operand(pk, toks, idx, lineno, ctx, out)?;
            }
            return Ok(idx);
        }
        if let Some(table) = self.g.bit_enums.get(kind) {
            let tok = toks[idx];
            let mut mask = 0u32;
            let mut flag_params: Vec<(u32, &'static [&'static str])> = Vec::new();
            for part in tok.split('|') {
                match table.get(part) {
                    None => {
                        if starts_numeric(part) {
                            mask |= u32_literal(part, lineno)?;
                            continue;
                        }
                        return err(
                            lineno,
                            format!(
                                "unknown {kind} flag {} in {}",
                                pynum::repr(part),
                                pynum::repr(tok)
                            ),
                        );
                    }
                    Some(&(bval, params)) => {
                        mask |= bval;
                        if !params.is_empty() {
                            flag_params.push((bval, params));
                        }
                    }
                }
            }
            out.push(mask);
            let mut idx = idx + 1;
            // Bit-mask extra parameters follow in ascending bit-value order (a stable sort, as in the Python).
            flag_params.sort_by_key(|p| p.0);
            for (_, params) in flag_params {
                for pk in params {
                    if idx >= toks.len() {
                        return err(
                            lineno,
                            format!("missing parameter {pk} for {kind} {}", pynum::repr(tok)),
                        );
                    }
                    idx = self.operand(pk, toks, idx, lineno, ctx, out)?;
                }
            }
            return Ok(idx);
        }
        err(
            lineno,
            format!("unsupported operand kind {}", pynum::repr(kind)),
        )
    }
}

/// `tok[:1].isdigit() or tok.startswith(("0x", "0X"))`.
fn starts_numeric(tok: &str) -> bool {
    tok.chars().next().is_some_and(pynum::py_isdigit)
        || tok.starts_with("0x")
        || tok.starts_with("0X")
}

/// Assembles SPIR-V text into binary SPIR-V for `target_env`.
pub fn assemble(text: &str, target_env: &str) -> Result<Vec<u8>> {
    let Some(version) = target_env_version(target_env) else {
        return Err(AsmError(format!(
            "unsupported target environment: {}",
            pynum::repr(target_env)
        )));
    };
    let g = grammar();
    let mut a = Assembler {
        g,
        sym_to_id: HashMap::new(),
        next_id: 1,
        type_info: HashMap::new(),
        ext_imports: HashMap::new(),
    };
    let mut defined_types: HashSet<&str> = HashSet::new();
    let mut id_to_type: HashMap<u32, u32> = HashMap::new();
    let track_switch_types = text.contains("OpSwitch");
    let mut words: Vec<u32> = vec![SPIRV_MAGIC, version, 0, 0, 0];

    let mut toks: Vec<&str> = Vec::new();
    for (n, raw) in py_splitlines(text).into_iter().enumerate() {
        let lineno = n + 1;
        tokenize(raw, lineno, &mut toks)?;
        if toks.is_empty() {
            continue;
        }
        let toks = &toks[..];
        let (res_tok, opname, mut arg) = if toks.len() >= 3 && toks[1] == "=" {
            (Some(toks[0]), toks[2], 3)
        } else {
            (None, toks[0], 1)
        };
        if let Some(r) = res_tok {
            if g.type_definitions.contains(opname) && !defined_types.insert(r) {
                return err(lineno, format!("type ID {r} is already defined"));
            }
        }

        if let Some(fast) = g.pure.get(opname) {
            if fast.has_result != res_tok.is_some() {
                let what = if fast.has_result {
                    "requires '%id =' result"
                } else {
                    "does not produce a result id"
                };
                return err(lineno, format!("{opname} {what}"));
            }
            let n_rem = toks.len() as isize - arg as isize - isize::from(fast.has_type);
            if n_rem < fast.min_args as isize || (!fast.has_var && n_rem != fast.min_args as isize)
            {
                return err(
                    lineno,
                    format!("{opname} operand count mismatch (got {n_rem})"),
                );
            }
            let mut out = Vec::with_capacity(toks.len());
            let mut rt = None;
            if fast.has_type {
                let t = a.id(toks[arg], lineno)?;
                out.push(t);
                rt = Some(t);
                arg += 1;
            }
            if fast.has_result {
                let rid = a.id(res_tok.unwrap(), lineno)?;
                out.push(rid);
                if let (true, Some(t)) = (track_switch_types, rt) {
                    id_to_type.insert(rid, t);
                }
            }
            for tok in &toks[arg..] {
                out.push(a.id(*tok, lineno)?);
            }
            let word_count = 1 + out.len();
            if word_count > 0xFFFF {
                return err(
                    lineno,
                    format!("{opname} word count {word_count} exceeds 65535"),
                );
            }
            words.push(((word_count as u32) << 16) | u32::from(fast.opcode));
            words.extend(out);
            continue;
        }

        let Some(spec) = g.insns.get(opname).copied() else {
            return err(lineno, format!("unknown opcode {}", pynum::repr(opname)));
        };
        let mut out = Vec::new();
        let mut res_type = None;
        let mut res_id = None;
        if spec.has_type {
            if arg >= toks.len() {
                return err(lineno, format!("{opname} missing result type"));
            }
            let t = a.id(toks[arg], lineno)?;
            out.push(t);
            res_type = Some(t);
            arg += 1;
        }
        if spec.has_result {
            let Some(r) = res_tok else {
                return err(lineno, format!("{opname} requires '%id =' result"));
            };
            let rid = a.id(r, lineno)?;
            out.push(rid);
            res_id = Some(rid);
            if let (true, Some(t)) = (track_switch_types, res_type) {
                id_to_type.insert(rid, t);
            }
        } else if res_tok.is_some() {
            return err(lineno, format!("{opname} does not produce a result id"));
        }

        // Scalar type widths for OpConstant / OpSwitch, and ExtInstImport sets.
        if let Some(rid) = res_id {
            if opname == "OpTypeInt" && arg + 1 < toks.len() {
                let width = parse_int(toks[arg], lineno)?.value().unwrap_or(i128::MAX);
                let signed = parse_int(toks[arg + 1], lineno)?
                    .value()
                    .is_none_or(|v| v != 0);
                a.type_info.insert(rid, TypeInfo::Int { width, signed });
            } else if opname == "OpTypeFloat" && arg < toks.len() {
                let width = parse_int(toks[arg], lineno)?.value().unwrap_or(i128::MAX);
                a.type_info.insert(rid, TypeInfo::Float { width });
            } else if opname == "OpExtInstImport" && arg < toks.len() {
                let name = unquote(toks[arg], lineno)?;
                if name == "GLSL.std.450" {
                    a.ext_imports.insert(rid, &g.glsl);
                }
            }
        }

        let mut ctx = OperandCtx {
            res_type,
            ext: None,
            switch: None,
        };
        if opname == "OpExtInst" && arg < toks.len() {
            let set = a.id(toks[arg], lineno)?;
            ctx.ext = a.ext_imports.get(&set).copied();
        } else if opname == "OpSwitch" && arg < toks.len() {
            let sel = a.id(toks[arg], lineno)?;
            let Some(&sel_type) = id_to_type.get(&sel) else {
                return err(
                    lineno,
                    format!(
                        "OpSwitch selector {} has no known type: it must be defined before the OpSwitch (blocks are laid \
                     out in dominance order)",
                        toks[arg]
                    ),
                );
            };
            if let Some(TypeInfo::Int { width, signed }) = a.type_info.get(&sel_type).copied() {
                if width <= 32 || width == 64 {
                    ctx.switch = Some((width as u32, signed));
                }
            }
        }

        for &(kind, quant) in spec.operands {
            match quant {
                Quant::Many => {
                    while arg < toks.len() {
                        arg = a.operand(kind, toks, arg, lineno, &ctx, &mut out)?;
                    }
                }
                Quant::Optional => {
                    if arg < toks.len() {
                        arg = a.operand(kind, toks, arg, lineno, &ctx, &mut out)?;
                    }
                }
                Quant::One => {
                    if arg >= toks.len() {
                        return err(lineno, format!("{opname} missing operand ({kind})"));
                    }
                    arg = a.operand(kind, toks, arg, lineno, &ctx, &mut out)?;
                }
            }
        }
        if arg != toks.len() {
            let rest: Vec<String> = toks[arg..].iter().map(|t| pynum::repr(t)).collect();
            return err(
                lineno,
                format!("{opname} unexpected trailing tokens [{}]", rest.join(", ")),
            );
        }
        let word_count = 1 + out.len();
        if word_count > 0xFFFF {
            return err(
                lineno,
                format!("{opname} word count {word_count} exceeds 65535"),
            );
        }
        words.push(((word_count as u32) << 16) | u32::from(spec.opcode));
        words.extend(out);
    }
    words[3] = a.next_id;
    Ok(words.iter().flat_map(|w| w.to_le_bytes()).collect())
}
