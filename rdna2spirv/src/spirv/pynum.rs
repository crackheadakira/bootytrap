//! Python's number and string semantics where the Python translator's output depends on them: `int(tok, 0)`,
//! `float(tok)`, `float.fromhex`, `struct.pack` to binary16/32/64 (CPython's `PyFloat_Pack2`/`Pack4`), and `repr(str)`
//! for error messages.

/// An integer literal as `int(tok, 0)` reads it. Values outside i128 are kept as "too large": every caller only asks
/// whether they fit a 64-bit or narrower type.
#[derive(Clone, Copy, Debug)]
pub struct PyInt {
    value: Option<i128>,
}

impl PyInt {
    pub fn value(&self) -> Option<i128> {
        self.value
    }
}

/// `str.isdigit()` for one character, close enough for the first character of an enum literal: ASCII digits, and
/// other Unicode digits as numeric.
pub fn py_isdigit(c: char) -> bool {
    c.is_ascii_digit() || (!c.is_ascii() && c.is_numeric())
}

fn digits_value(digits: &str, radix: u32) -> Option<Option<i128>> {
    // `digits` must already be valid for the radix, underscores removed. Some(None) = overflow.
    let mut v: i128 = 0;
    for c in digits.chars() {
        let d = c.to_digit(radix)? as i128;
        v = match v.checked_mul(radix as i128).and_then(|v| v.checked_add(d)) {
            Some(v) => v,
            None => return Some(None),
        };
    }
    Some(Some(v))
}

/// Digits with single underscores between them (`int`'s grammar after the base prefix, where a leading underscore
/// is also allowed when `leading_underscore`).
fn strip_underscores(s: &str, radix: u32, leading_underscore: bool) -> Option<String> {
    let bytes: Vec<char> = s.chars().collect();
    if bytes.is_empty() {
        return None;
    }
    let mut out = String::new();
    let mut prev_underscore = false;
    for (i, &c) in bytes.iter().enumerate() {
        if c == '_' {
            if prev_underscore || (i == 0 && !leading_underscore) {
                return None;
            }
            prev_underscore = true;
            continue;
        }
        c.to_digit(radix)?;
        out.push(c);
        prev_underscore = false;
    }
    if prev_underscore || out.is_empty() {
        return None;
    }
    Some(out)
}

/// `int(tok, 0)`: an optional sign, then 0x/0o/0b digits or a decimal without leading zeros, underscores allowed
/// between digits (and right after a base prefix). Surrounding whitespace is stripped, as Python does.
pub fn int0(tok: &str) -> Option<PyInt> {
    let s = tok.trim_matches(|c: char| c.is_whitespace());
    let (neg, body) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let lower = body.get(..2).map(str::to_ascii_lowercase);
    let (radix, digits) = match lower.as_deref() {
        Some("0x") => (16, strip_underscores(&body[2..], 16, true)?),
        Some("0o") => (8, strip_underscores(&body[2..], 8, true)?),
        Some("0b") => (2, strip_underscores(&body[2..], 2, true)?),
        _ => {
            let d = strip_underscores(body, 10, false)?;
            if d.len() > 1 && d.starts_with('0') && d.chars().any(|c| c != '0') {
                return None; // "010" is refused; "00" is zero
            }
            (10, d)
        }
    };
    let magnitude = digits_value(&digits, radix)?;
    Some(PyInt {
        value: magnitude.map(|m| if neg { -m } else { m }),
    })
}

pub enum FloatBits {
    Bits(u64),
    UnsupportedWidth,
    Invalid,
}

struct Spec {
    exp_bits: u32,
    mant_bits: u32,
    bias: i128,
}

fn spec(width: i128) -> Option<Spec> {
    match width {
        16 => Some(Spec {
            exp_bits: 5,
            mant_bits: 10,
            bias: 15,
        }),
        32 => Some(Spec {
            exp_bits: 8,
            mant_bits: 23,
            bias: 127,
        }),
        64 => Some(Spec {
            exp_bits: 11,
            mant_bits: 52,
            bias: 1023,
        }),
        _ => None,
    }
}

/// A hex significand of any length, as bits.
struct BigBits {
    limbs: Vec<u64>, // little-endian
}

impl BigBits {
    fn from_hex(digits: &str) -> BigBits {
        let mut limbs = Vec::new();
        let ds: Vec<u32> = digits
            .chars()
            .rev()
            .map(|c| c.to_digit(16).unwrap())
            .collect();
        for chunk in ds.chunks(16) {
            let mut v = 0u64;
            for (i, d) in chunk.iter().enumerate() {
                v |= u64::from(*d) << (4 * i);
            }
            limbs.push(v);
        }
        BigBits { limbs }
    }
    fn is_zero(&self) -> bool {
        self.limbs.iter().all(|&l| l == 0)
    }
    fn bit_length(&self) -> i128 {
        for (i, &l) in self.limbs.iter().enumerate().rev() {
            if l != 0 {
                return (i as i128) * 64 + 64 - i128::from(l.leading_zeros());
            }
        }
        0
    }
    fn bit(&self, i: i128) -> bool {
        if i < 0 {
            return false;
        }
        let (w, b) = ((i / 64) as usize, (i % 64) as u32);
        self.limbs.get(w).is_some_and(|l| (l >> b) & 1 != 0)
    }
    fn any_below(&self, i: i128) -> bool {
        (0..i.min(self.bit_length())).any(|k| self.bit(k))
    }
    /// Bits [lo, lo + count) as an integer, count <= 64.
    fn bits(&self, lo: i128, count: u32) -> u64 {
        let mut v = 0u64;
        for k in 0..count {
            if self.bit(lo + i128::from(k)) {
                v |= 1 << k;
            }
        }
        v
    }
}

fn parse_exp(digits: &str) -> i128 {
    // `int(exp_s)` of a long digit string: saturate, which only matters far outside every format's range.
    let (neg, d) = match digits.as_bytes().first() {
        Some(b'-') => (true, &digits[1..]),
        Some(b'+') => (false, &digits[1..]),
        _ => (false, digits),
    };
    let mut v: i128 = 0;
    for c in d.chars() {
        v = v
            .saturating_mul(10)
            .saturating_add(i128::from(c.to_digit(10).unwrap_or(0)));
        v = v.min(1 << 100);
    }
    if neg { -v } else { v }
}

/// `^([+-]?)0[xX]([0-9a-fA-F]*)(?:\.([0-9a-fA-F]*))?[pP]([+-]?\d+)$`.
fn hex_float(tok: &str) -> Option<(bool, &str, &str, &str)> {
    let (neg, rest) = match tok.as_bytes().first() {
        Some(b'-') => (true, &tok[1..]),
        Some(b'+') => (false, &tok[1..]),
        _ => (false, tok),
    };
    let rest = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))?;
    let p = rest.find(['p', 'P'])?;
    let (mant, exp) = (&rest[..p], &rest[p + 1..]);
    let (ipart, fpart) = match mant.find('.') {
        Some(d) => (&mant[..d], &mant[d + 1..]),
        None => (mant, ""),
    };
    if !ipart.chars().all(|c| c.is_ascii_hexdigit())
        || !fpart.chars().all(|c| c.is_ascii_hexdigit())
    {
        return None;
    }
    let exp_digits = exp.strip_prefix(['+', '-']).unwrap_or(exp);
    if exp_digits.is_empty() || !exp_digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some((neg, ipart, fpart, exp))
}

fn inf_bits(sign: bool, s: &Spec) -> u64 {
    (u64::from(sign) << (s.exp_bits + s.mant_bits)) | (((1u64 << s.exp_bits) - 1) << s.mant_bits)
}

/// `float.fromhex` of a significand and binary exponent, correctly rounded (ties to even); None on overflow.
fn fromhex_value(neg: bool, sig: &BigBits, exp: i128) -> Option<f64> {
    if sig.is_zero() {
        return Some(if neg { -0.0 } else { 0.0 });
    }
    let top = sig.bit_length() - 1;
    let e = exp + top; // the leading bit's binary exponent
    if e > 2000 {
        return None;
    }
    if e < -2000 {
        return Some(if neg { -0.0 } else { 0.0 });
    }
    let q = (e - 52).max(-1074); // the weight of the result's last bit
    let shift = q - exp;
    let mut m: u64;
    if shift <= 0 {
        m = sig.bits(0, 64) << (-shift) as u32;
    } else {
        m = sig.bits(shift, (top - shift + 1).clamp(0, 64) as u32);
        let half = sig.bit(shift - 1);
        let sticky = sig.any_below(shift - 1);
        if half && (sticky || m & 1 == 1) {
            m += 1;
        }
    }
    let v = (m as f64) * pow2(q); // exact: m has at most 54 bits and the product is representable or infinite
    if v.is_infinite() {
        return None;
    }
    Some(if neg { -v } else { v })
}

/// 2^k as an f64, exact for every k a double can hold (subnormals included).
fn pow2(k: i128) -> f64 {
    if k > 1023 {
        return f64::INFINITY;
    }
    if k >= -1022 {
        return f64::from_bits(((k + 1023) as u64) << 52);
    }
    if k >= -1074 {
        return f64::from_bits(1u64 << (k + 1074));
    }
    0.0
}

/// CPython's PyFloat_Pack2 (binary16, round half to even); None = OverflowError.
fn pack2(x: f64) -> Option<u16> {
    let (sign, e, bits): (u16, i32, u16);
    if x == 0.0 {
        sign = u16::from(x.is_sign_negative());
        e = 0;
        bits = 0;
    } else if x.is_infinite() {
        sign = u16::from(x < 0.0);
        e = 0x1f;
        bits = 0;
    } else if x.is_nan() {
        sign = u16::from(x.is_sign_negative());
        e = 0x1f;
        bits = ((x.to_bits() >> 42) & 0x3ff).max(0x200) as u16;
    } else {
        let s = x < 0.0;
        let ax = x.abs();
        let (mut f, mut ex) = frexp(ax);
        f *= 2.0;
        ex -= 1;
        if ex >= 16 {
            return None;
        } else if ex < -25 {
            f = 0.0;
            ex = 0;
        } else if ex < -14 {
            f = ldexp(f, 14 + ex);
            ex = 0;
        } else {
            ex += 15;
            f -= 1.0;
        }
        f *= 1024.0;
        let mut b = f as u16;
        f -= f64::from(b);
        if f > 0.5 || (f == 0.5 && b % 2 == 1) {
            b += 1;
            if b == 1024 {
                b = 0;
                ex += 1;
                if ex == 31 {
                    return None;
                }
            }
        }
        sign = u16::from(s);
        e = ex;
        bits = b;
    }
    Some(bits | ((e as u16) << 10) | (sign << 15))
}

/// C's frexp for a finite, positive, nonzero double: (f, e) with x = f * 2^e, 0.5 <= f < 1.
fn frexp(x: f64) -> (f64, i32) {
    let b = x.to_bits();
    let exp = ((b >> 52) & 0x7ff) as i32;
    if exp == 0 {
        let (f, e) = frexp(x * pow2(64));
        return (f, e - 64);
    }
    (
        f64::from_bits((b & !(0x7ffu64 << 52)) | (1022u64 << 52)),
        exp - 1022,
    )
}

fn ldexp(x: f64, e: i32) -> f64 {
    // Only used with results that are exact (a scaled significand), as in PyFloat_Pack2.
    x * pow2(i128::from(e))
}

/// `struct.pack` of `x` in `width` bits, as unsigned bits; None = OverflowError.
pub fn pack(x: f64, width: i128) -> Option<u64> {
    match width {
        16 => pack2(x).map(u64::from),
        32 => {
            let y = x as f32;
            if y.is_infinite() && !x.is_infinite() {
                return None;
            }
            Some(u64::from(y.to_bits()))
        }
        _ => Some(x.to_bits()),
    }
}

/// Python `float(tok)`: underscores between digits, inf/infinity/nan in any case, decimal rounding to nearest.
fn py_float(tok: &str) -> Option<f64> {
    let s = tok.trim_matches(|c: char| c.is_whitespace());
    let chars: Vec<char> = s.chars().collect();
    let mut cleaned = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if c == '_' {
            let ok = i > 0
                && i + 1 < chars.len()
                && chars[i - 1].is_ascii_digit()
                && chars[i + 1].is_ascii_digit();
            if !ok {
                return None;
            }
            continue;
        }
        cleaned.push(c);
    }
    let lower = cleaned.to_ascii_lowercase();
    let body = lower.strip_prefix(['+', '-']).unwrap_or(&lower);
    if matches!(body, "inf" | "infinity" | "nan") {
        let neg = lower.starts_with('-');
        let v = if body == "nan" {
            f64::NAN
        } else {
            f64::INFINITY
        };
        return Some(if neg { -v } else { v });
    }
    // Rust accepts what Python's float() accepts here, and rounds the same (correctly).
    if !body
        .chars()
        .all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | '+' | '-'))
    {
        return None;
    }
    cleaned.parse::<f64>().ok()
}

/// `_parse_float_bits(tok, width)`: a SPIR-V float literal (decimal, or hex-float including SPIRV-Tools' Inf/NaN
/// spellings) as IEEE bits.
pub fn float_bits(tok: &str, width: i128) -> FloatBits {
    let Some(s) = spec(width) else {
        return FloatBits::UnsupportedWidth;
    };
    let exp_max: i128 = (1 << s.exp_bits) - 1;
    if let Some((neg, ipart, fpart, exp_s)) = hex_float(tok) {
        if ipart.is_empty() && fpart.is_empty() {
            return FloatBits::Invalid;
        }
        let sign = u64::from(neg);
        let sig = BigBits::from_hex(&format!("{ipart}{fpart}"));
        if sig.is_zero() {
            return FloatBits::Bits(sign << (s.exp_bits + s.mant_bits));
        }
        let exp = parse_exp(exp_s) - 4 * fpart.len() as i128;
        let top = sig.bit_length() - 1;
        let e_biased = exp + top + s.bias;
        let mb = i128::from(s.mant_bits);
        if e_biased == exp_max {
            // SPIRV-Tools hex-float spelling for Inf (0x1p+128) and NaN payloads (0x1.8p+128).
            let mant = if top <= mb {
                sig.bits(0, top as u32) << (mb - top) as u32
            } else {
                sig.bits(top - mb, s.mant_bits)
            };
            return FloatBits::Bits(
                (sign << (s.exp_bits + s.mant_bits)) | ((exp_max as u64) << s.mant_bits) | mant,
            );
        }
        if e_biased > exp_max {
            return FloatBits::Bits(inf_bits(neg, &s));
        }
        if 0 < e_biased && e_biased < exp_max && top <= mb {
            let mant = sig.bits(0, top as u32) << (mb - top) as u32;
            return FloatBits::Bits(
                (sign << (s.exp_bits + s.mant_bits)) | ((e_biased as u64) << s.mant_bits) | mant,
            );
        }
        return match fromhex_value(neg, &sig, exp).and_then(|v| pack(v, width)) {
            Some(b) => FloatBits::Bits(b),
            None => FloatBits::Bits(inf_bits(neg, &s)),
        };
    }
    let Some(v) = py_float(tok) else {
        return FloatBits::Invalid;
    };
    match pack(v, width) {
        Some(b) => FloatBits::Bits(b),
        None => FloatBits::Bits(inf_bits(tok.starts_with('-'), &s)),
    }
}

/// Python's `repr()` of a str, for messages.
pub fn repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::new();
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || (0x7f..=0xa0).contains(&(c as u32)) => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}
