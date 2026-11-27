use std::path::Path;

/// What the translator reads of an llvm-mc listing: the header's code range, each instruction's mnemonic, operand
/// text and encoding bytes at its offset, and how many words llvm-mc could not decode
pub struct Listing {
    pub name: String,
    pub code_start: i64,
    pub code_end: Option<i64>,
    pub insns: Vec<Line>,
    pub invalid: usize,
}

pub struct Line {
    pub op: String,
    /// The operands, before any comment
    pub operands: String,
    pub enc: Option<Vec<u8>>,
    pub pc: i64,
}

/// The listing text as `ir::parse_text` reads it: an optional header `; <name> code 0x<start>..0x<end>`, then the
/// tab-indented instructions up to a `; ---` line, assembler directives skipped
pub fn read(path: &str, text: &str) -> Listing {
    let name = Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let mut lines = text.lines();
    let first = text.lines().next().unwrap_or("");
    let range = header(first);
    let mut pc = range.map_or(0, |r| r.0);
    if !first.starts_with('\t') {
        lines.next();
    }
    let mut insns = Vec::new();
    for ln in lines {
        if ln.starts_with("; ---") {
            break;
        }
        if !ln.starts_with('\t') {
            continue;
        }
        let body = ln.trim_start();
        if body.starts_with('.') || body.is_empty() || body.starts_with(';') {
            continue;
        }
        let (code, comment) = match body.find(';') {
            Some(i) => (&body[..i], &body[i..]),
            None => (body, ""),
        };
        let code = code.trim_end();
        let (op, operands) = match code.find(char::is_whitespace) {
            Some(i) => (&code[..i], code[i..].trim_start()),
            None => (code, ""),
        };
        if op.is_empty() {
            continue;
        }
        let enc = encoding(comment);
        let line = Line {
            op: op.to_string(),
            operands: operands.to_string(),
            pc,
            enc,
        };
        pc += line.enc.as_ref().map_or(0, |e| e.len() as i64);
        insns.push(line);
    }
    Listing {
        name,
        code_start: range.map_or(0, |r| r.0),
        code_end: range.map(|r| r.1),
        insns,
        invalid: text.matches("invalid instruction encoding").count(),
    }
}

// `; <name> code 0x<start>..0x<end>`
fn header(line: &str) -> Option<(i64, i64)> {
    let rest = line.strip_prefix(';')?.trim_start();
    let (_, after) = rest.split_once(char::is_whitespace)?;
    let range = after.trim_start().strip_prefix("code 0x")?;
    let (a, b) = range.split_once("..0x")?;
    let b = b.split(|c: char| !c.is_ascii_hexdigit()).next()?;
    Some((
        i64::from_str_radix(a, 16).ok()?,
        i64::from_str_radix(b, 16).ok()?,
    ))
}

// `; encoding: [0x.., 0x..]`
fn encoding(comment: &str) -> Option<Vec<u8>> {
    let i = comment.find("encoding:")?;
    let rest = comment[i + "encoding:".len()..]
        .trim_start()
        .strip_prefix('[')?;
    let list = &rest[..rest.find(']')?];
    let bytes: Option<Vec<u8>> = list
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| u8::from_str_radix(s.strip_prefix("0x").unwrap_or(s), 16).ok())
        .collect();
    bytes.filter(|b| !b.is_empty())
}

impl Listing {
    /// The highest VGPR the instructions name plus one
    pub fn named_vgprs(&self) -> u16 {
        let mut top = 0u32;
        for l in &self.insns {
            let b = l.operands.as_bytes();
            let mut i = 0;
            while i < b.len() {
                let word_start = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
                if b[i] == b'v' && word_start {
                    let (n, end) = digits(b, i + 1);
                    if let (Some(n), true) = (
                        n,
                        end == b.len() || !(b[end].is_ascii_alphanumeric() || b[end] == b'_'),
                    ) {
                        top = top.max(n + 1);
                    } else if b.get(i + 1) == Some(&b'[') {
                        let (_, colon) = digits(b, i + 2);
                        if b.get(colon) == Some(&b':') {
                            if let (Some(hi), _) = digits(b, colon + 1) {
                                top = top.max(hi + 1);
                            }
                        }
                    }
                }
                i += 1;
            }
        }
        u16::try_from(top).unwrap_or(u16::MAX)
    }

    /// Whether the code reads as wave64 without a header saying so (tools/rdna2spirv.py prelude): a mark only wave64
    /// code has, or a 64-bit op on EXEC or VCC; and whether it reads as wave32 (a 32-bit saveexec / wrexec)
    pub fn wave_marks(&self) -> (bool, bool, bool) {
        const MARKS: &[&str] = &[
            "exec_hi",
            "v_mbcnt_hi_u32_b32",
            "_saveexec_b64",
            "_wrexec_b64",
            "s_bcnt0_i32_b64",
            "s_bcnt1_i32_b64",
            "s_ff0_i32_b64",
            "s_ff1_i32_b64",
        ];
        let (mut strict, mut w64, mut w32) = (false, false, false);
        let mut only_bfm = true;
        for l in &self.insns {
            let text = format!("{} {}", l.op, l.operands);
            if MARKS.iter().any(|m| text.contains(m)) {
                strict = true;
                only_bfm &= base_op(&l.op) == "s_bfm_b64";
            }
            if base_op(&l.op).ends_with("_b64")
                && l.operands
                    .split([',', ' '])
                    .any(|t| matches!(t.trim(), "exec" | "vcc"))
            {
                w64 = true;
            }
            if ["_saveexec_b32", "_wrexec_b32"]
                .iter()
                .any(|p| base_op(&l.op).ends_with(p))
            {
                w32 = true;
            }
        }
        (strict || w64, w32, strict && !only_bfm)
    }
}

fn base_op(op: &str) -> &str {
    for suf in ["_e32", "_e64", "_sdwa", "_dpp"] {
        if let Some(b) = op.strip_suffix(suf) {
            return b;
        }
    }
    op
}

fn digits(b: &[u8], from: usize) -> (Option<u32>, usize) {
    let mut end = from;
    while end < b.len() && b[end].is_ascii_digit() {
        end += 1;
    }
    let n = std::str::from_utf8(&b[from..end])
        .ok()
        .and_then(|s| s.parse().ok());
    (n.filter(|_| end > from), end)
}
