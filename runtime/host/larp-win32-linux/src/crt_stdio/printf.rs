use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LengthMod {
    Default,
    Hh,
    H,
    L,
    Ll,
    W,
}

struct FmtSpec {
    left: bool,
    plus: bool,
    space: bool,
    alt: bool,
    zero: bool,
    width: usize,
    precision: Option<usize>,
    #[allow(dead_code)]
    length: LengthMod,
    spec: u8,
}

fn format_float_value(val: f64, spec: &FmtSpec) -> String {
    let upper = matches!(spec.spec, b'F' | b'E' | b'G' | b'A');
    let neg = val.is_sign_negative();
    let abs = val.abs();
    let sign = if neg {
        "-"
    } else if spec.plus {
        "+"
    } else if spec.space {
        " "
    } else {
        ""
    };
    if val.is_nan() {
        return format!("{}{}", sign, if upper { "NAN" } else { "nan" });
    }
    if val.is_infinite() {
        return format!("{}{}", sign, if upper { "INF" } else { "inf" });
    }
    let prec = spec.precision.unwrap_or(6);
    let body = match spec.spec {
        b'f' | b'F' => {
            let mut s = format!("{abs:.prec$}");
            if spec.alt && prec == 0 && !s.contains('.') {
                s.push('.');
            }
            s
        }
        b'e' | b'E' => format_scientific(abs, prec, upper, spec.alt),
        b'g' | b'G' => {
            let sig = if prec == 0 { 1 } else { prec };
            let exp = if abs == 0.0 {
                0
            } else {
                abs.log10().floor() as i32
            };
            if exp < -4 || exp >= sig as i32 {
                let mut s = format_scientific(abs, sig.saturating_sub(1), upper, spec.alt);
                if !spec.alt {
                    s = trim_trailing_zeros_exp(&s);
                }
                s
            } else {
                let frac = (sig as i32 - 1 - exp).max(0) as usize;
                let mut s = format!("{abs:.frac$}");
                if !spec.alt && s.contains('.') {
                    while s.ends_with('0') {
                        s.pop();
                    }
                    if s.ends_with('.') {
                        s.pop();
                    }
                } else if spec.alt && !s.contains('.') {
                    s.push('.');
                }
                s
            }
        }
        b'a' | b'A' => format_hex_float(abs, spec.precision, upper, spec.alt),
        _ => String::new(),
    };
    format!("{sign}{body}")
}

fn format_scientific(abs: f64, prec: usize, upper: bool, alt: bool) -> String {
    let raw = if upper {
        format!("{abs:.prec$E}")
    } else {
        format!("{abs:.prec$e}")
    };
    let sep = if upper { 'E' } else { 'e' };
    if let Some((mant, exp_str)) = raw.split_once(sep) {
        let exp: i32 = exp_str.parse().unwrap_or(0);
        let sign = if exp < 0 { '-' } else { '+' };
        let exp_abs = exp.unsigned_abs();
        let mut m = mant.to_string();
        if alt && prec == 0 && !m.contains('.') {
            m.push('.');
        }
        format!("{m}{sep}{sign}{exp_abs:02}")
    } else {
        raw
    }
}

fn trim_trailing_zeros_exp(s: &str) -> String {
    let sep = if s.contains('E') { 'E' } else { 'e' };
    if let Some((mant, exp)) = s.split_once(sep) {
        let mut m = mant.to_string();
        if m.contains('.') {
            while m.ends_with('0') {
                m.pop();
            }
            if m.ends_with('.') {
                m.pop();
            }
        }
        format!("{m}{sep}{exp}")
    } else {
        s.to_string()
    }
}

fn format_hex_float(abs: f64, prec: Option<usize>, upper: bool, alt: bool) -> String {
    let prefix = if upper { "0X" } else { "0x" };
    let p_ch = if upper { 'P' } else { 'p' };
    if abs == 0.0 {
        let frac = match prec {
            Some(0) if !alt => String::new(),
            Some(n) => format!(".{}", "0".repeat(n)),
            None if alt => ".".to_string(),
            None => String::new(),
        };
        return format!("{prefix}0{frac}{p_ch}+0");
    }
    let bits = abs.to_bits();
    let exp_bits = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & 0x000F_FFFF_FFFF_FFFF;
    let (lead, exp) = if exp_bits == 0 {
        (0u8, -1022)
    } else {
        (1u8, exp_bits - 1023)
    };
    let mut hex = if upper {
        format!("{mant:013X}")
    } else {
        format!("{mant:013x}")
    };
    if let Some(p) = prec {
        if p < hex.len() {
            hex.truncate(p);
        } else {
            hex.push_str(&"0".repeat(p - hex.len()));
        }
    } else {
        while hex.ends_with('0') {
            hex.pop();
        }
    }
    let sign = if exp < 0 { '-' } else { '+' };
    let exp_abs = exp.unsigned_abs();
    if hex.is_empty() && !alt {
        format!("{prefix}{lead}{p_ch}{sign}{exp_abs}")
    } else {
        format!("{prefix}{lead}.{hex}{p_ch}{sign}{exp_abs}")
    }
}

fn apply_padding(out: &mut String, prefix: &str, body: &str, spec: &FmtSpec) {
    let total = prefix.len() + body.len();
    let pad = spec.width.saturating_sub(total);
    if spec.left {
        out.push_str(prefix);
        out.push_str(body);
        for _ in 0..pad {
            out.push(' ');
        }
    } else if spec.zero {
        out.push_str(prefix);
        for _ in 0..pad {
            out.push('0');
        }
        out.push_str(body);
    } else {
        for _ in 0..pad {
            out.push(' ');
        }
        out.push_str(prefix);
        out.push_str(body);
    }
}

fn format_signed_int(val: i64, spec: &FmtSpec) -> String {
    let neg = val < 0;
    let mag: u64 = val.unsigned_abs();
    let prefix = if neg {
        "-"
    } else if spec.plus {
        "+"
    } else if spec.space {
        " "
    } else {
        ""
    };
    let mut digits = if spec.precision == Some(0) && mag == 0 {
        String::new()
    } else {
        mag.to_string()
    };
    if let Some(p) = spec.precision {
        if digits.len() < p {
            digits = format!("{}{digits}", "0".repeat(p - digits.len()));
        }
    }
    let effective = FmtSpec {
        zero: spec.zero && spec.precision.is_none(),
        ..*spec
    };
    let mut out = String::new();
    apply_padding(&mut out, prefix, &digits, &effective);
    out
}

fn format_unsigned_int(val: u64, spec: &FmtSpec) -> String {
    let mut digits = if spec.precision == Some(0) && val == 0 {
        String::new()
    } else {
        match spec.spec {
            b'o' => format!("{val:o}"),
            b'x' => format!("{val:x}"),
            b'X' => format!("{val:X}"),
            _ => val.to_string(),
        }
    };
    let mut prefix = "";
    if spec.alt {
        match spec.spec {
            b'o' => {
                if !digits.starts_with('0') {
                    digits.insert(0, '0');
                }
            }
            b'x' if val != 0 => prefix = "0x",
            b'X' if val != 0 => prefix = "0X",
            _ => {}
        }
    }
    if let Some(p) = spec.precision {
        if digits.len() < p {
            digits = format!("{}{digits}", "0".repeat(p - digits.len()));
        }
    }
    let effective = FmtSpec {
        zero: spec.zero && spec.precision.is_none(),
        ..*spec
    };
    let mut out = String::new();
    apply_padding(&mut out, prefix, &digits, &effective);
    out
}

unsafe fn format_printf_core(
    fmt: &str,
    options: u64,
    is_wide_fmt: bool,
    arglist: *const u64,
) -> String {
    let mut va = VaList::new(arglist);
    let bytes = fmt.as_bytes();
    let mut i = 0usize;
    let mut out = String::new();
    let legacy_wide = options & OPT_LEGACY_WIDE_SPECIFIERS != 0;

    while i < bytes.len() {
        if bytes[i] != b'%' {
            let start = i;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            out.push_str(&fmt[start..i]);
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'%' {
            out.push('%');
            i += 1;
            continue;
        }

        let mut left = false;
        let mut plus = false;
        let mut space = false;
        let mut alt = false;
        let mut zero = false;
        while i < bytes.len() {
            match bytes[i] {
                b'-' => left = true,
                b'+' => plus = true,
                b' ' => space = true,
                b'#' => alt = true,
                b'0' => zero = true,
                _ => break,
            }
            i += 1;
        }

        let width = if i < bytes.len() && bytes[i] == b'*' {
            i += 1;
            let w = unsafe { va.next_i32() };
            if w < 0 {
                left = true;
                w.unsigned_abs() as usize
            } else {
                w as usize
            }
        } else {
            let mut w = 0usize;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                w = w
                    .saturating_mul(10)
                    .saturating_add((bytes[i] - b'0') as usize);
                i += 1;
            }
            w
        };

        let precision = if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            if i < bytes.len() && bytes[i] == b'*' {
                i += 1;
                let p = unsafe { va.next_i32() };
                if p < 0 { None } else { Some(p as usize) }
            } else {
                let mut p = 0usize;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    p = p
                        .saturating_mul(10)
                        .saturating_add((bytes[i] - b'0') as usize);
                    i += 1;
                }
                Some(p)
            }
        } else {
            None
        };

        let mut length = LengthMod::Default;
        if i < bytes.len() {
            if bytes[i] == b'h' {
                i += 1;
                if i < bytes.len() && bytes[i] == b'h' {
                    i += 1;
                    length = LengthMod::Hh;
                } else {
                    length = LengthMod::H;
                }
            } else if bytes[i] == b'l' {
                i += 1;
                if i < bytes.len() && bytes[i] == b'l' {
                    i += 1;
                    length = LengthMod::Ll;
                } else {
                    length = LengthMod::L;
                }
            } else if bytes[i] == b'I' {
                i += 1;
                if i + 1 < bytes.len() && bytes[i] == b'6' && bytes[i + 1] == b'4' {
                    i += 2;
                    length = LengthMod::Ll;
                } else if i + 1 < bytes.len() && bytes[i] == b'3' && bytes[i + 1] == b'2' {
                    i += 2;
                    length = LengthMod::Default;
                } else {
                    length = LengthMod::Ll;
                }
            } else if matches!(bytes[i], b'z' | b't' | b'j') {
                i += 1;
                length = LengthMod::Ll;
            } else if bytes[i] == b'w' {
                i += 1;
                length = LengthMod::W;
            } else if bytes[i] == b'L' {
                i += 1;
            }
        }

        if i >= bytes.len() {
            break;
        }
        let spec_ch = bytes[i];
        i += 1;

        let spec = FmtSpec {
            left,
            plus,
            space,
            alt,
            zero: zero && !left,
            width,
            precision,
            length,
            spec: spec_ch,
        };

        match spec_ch {
            b'd' | b'i' => {
                let raw = unsafe { va.next_u64() };
                let val: i64 = match length {
                    LengthMod::Hh => raw as i8 as i64,
                    LengthMod::H => raw as i16 as i64,
                    LengthMod::Ll => raw as i64,
                    _ => raw as i32 as i64,
                };
                out.push_str(&format_signed_int(val, &spec));
            }
            b'u' | b'o' | b'x' | b'X' => {
                let raw = unsafe { va.next_u64() };
                let val: u64 = match length {
                    LengthMod::Hh => raw as u8 as u64,
                    LengthMod::H => raw as u16 as u64,
                    LengthMod::Ll => raw,
                    _ => raw as u32 as u64,
                };
                out.push_str(&format_unsigned_int(val, &spec));
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                let val = unsafe { va.next_f64() };
                let rendered = format_float_value(val, &spec);
                let (prefix, body) = if rendered.starts_with(['-', '+', ' ']) {
                    (&rendered[..1], &rendered[1..])
                } else {
                    ("", rendered.as_str())
                };
                let effective = FmtSpec {
                    zero: spec.zero && !val.is_nan() && !val.is_infinite(),
                    ..spec
                };
                apply_padding(&mut out, prefix, body, &effective);
            }
            b'c' | b'C' => {
                let raw = unsafe { va.next_u64() };
                let is_wide_arg = match (spec_ch, length) {
                    (_, LengthMod::L | LengthMod::W) => true,
                    (_, LengthMod::H) => false,
                    (b'C', _) => !is_wide_fmt || !legacy_wide,
                    (b'c', _) => is_wide_fmt && legacy_wide,
                    _ => false,
                };
                let ch = if is_wide_arg {
                    char::from_u32(raw as u16 as u32).unwrap_or('\u{FFFD}')
                } else {
                    (raw as u8) as char
                };
                let mut s = String::new();
                s.push(ch);
                apply_padding(
                    &mut out,
                    "",
                    &s,
                    &FmtSpec {
                        zero: false,
                        ..spec
                    },
                );
            }
            b's' | b'S' => {
                let ptr_val = unsafe { va.next_u64() as usize };
                let is_wide_arg = match (spec_ch, length) {
                    (_, LengthMod::L | LengthMod::W) => true,
                    (_, LengthMod::H) => false,
                    (b'S', _) => !is_wide_fmt || !legacy_wide,
                    (b's', _) => is_wide_fmt && legacy_wide,
                    _ => false,
                };
                let text = if ptr_val == 0 {
                    let s = "(null)";
                    if let Some(p) = precision {
                        s[..p.min(s.len())].to_string()
                    } else {
                        s.to_string()
                    }
                } else if is_wide_arg {
                    let p = ptr_val as *const u16;
                    let max_units = precision.unwrap_or(usize::MAX);
                    let mut units = Vec::new();
                    unsafe {
                        let mut k = 0usize;
                        while k < max_units {
                            let u = *p.add(k);
                            if u == 0 {
                                break;
                            }
                            units.push(u);
                            k += 1;
                        }
                    }
                    String::from_utf16_lossy(&units)
                } else {
                    let p = ptr_val as *const u8;
                    let max_bytes = precision.unwrap_or(usize::MAX);
                    let mut buf = Vec::new();
                    unsafe {
                        let mut k = 0usize;
                        while k < max_bytes {
                            let b = *p.add(k);
                            if b == 0 {
                                break;
                            }
                            buf.push(b);
                            k += 1;
                        }
                    }
                    String::from_utf8_lossy(&buf).into_owned()
                };
                apply_padding(
                    &mut out,
                    "",
                    &text,
                    &FmtSpec {
                        zero: false,
                        ..spec
                    },
                );
            }
            b'p' => {
                let val = unsafe { va.next_u64() };
                let body = format!("{val:016X}");
                apply_padding(
                    &mut out,
                    "",
                    &body,
                    &FmtSpec {
                        zero: false,
                        ..spec
                    },
                );
            }
            b'n' => {
                let dst = unsafe { va.next_u64() as usize };
                let count = if is_wide_fmt {
                    out.encode_utf16().count()
                } else {
                    out.len()
                };
                if dst != 0 {
                    unsafe {
                        match length {
                            LengthMod::Hh => *(dst as *mut i8) = count as i8,
                            LengthMod::H => *(dst as *mut i16) = count as i16,
                            LengthMod::Ll => *(dst as *mut i64) = count as i64,
                            _ => *(dst as *mut i32) = count as i32,
                        }
                    }
                }
            }
            _ => {
                out.push('%');
                out.push(spec_ch as char);
            }
        }
    }
    out
}

unsafe fn write_narrow_printf_result(
    options: u64,
    buf: *mut u8,
    buf_count: usize,
    max_count: Option<usize>,
    rendered: &str,
) -> i32 {
    let bytes = rendered.as_bytes();
    let total = bytes.len();
    if buf.is_null() || buf_count == 0 {
        return total as i32;
    }
    let limit = match max_count {
        Some(usize::MAX) => buf_count - 1,
        Some(m) => m.min(buf_count - 1),
        None => buf_count - 1,
    };
    let copy_len = total.min(limit);
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf, copy_len);
        }
        if copy_len < buf_count {
            *buf.add(copy_len) = 0;
        }
    }
    if total <= limit {
        total as i32
    } else if options & OPT_STANDARD_SNPRINTF != 0 {
        total as i32
    } else if options & OPT_LEGACY_VSPRINTF_NULL_TERM != 0 && total == buf_count {
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), buf, buf_count);
        }
        total as i32
    } else {
        -1
    }
}

unsafe fn write_wide_printf_result(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    max_count: Option<usize>,
    rendered: &str,
) -> i32 {
    let units: Vec<u16> = rendered.encode_utf16().collect();
    let total = units.len();
    if buf.is_null() || buf_count == 0 {
        return total as i32;
    }
    let limit = match max_count {
        Some(usize::MAX) => buf_count - 1,
        Some(m) => m.min(buf_count - 1),
        None => buf_count - 1,
    };
    let copy_len = total.min(limit);
    unsafe {
        if copy_len > 0 {
            ptr::copy_nonoverlapping(units.as_ptr(), buf, copy_len);
        }
        if copy_len < buf_count {
            *buf.add(copy_len) = 0;
        }
    }
    if total <= limit {
        total as i32
    } else if options & OPT_STANDARD_SNPRINTF != 0 {
        total as i32
    } else {
        -1
    }
}

pub unsafe extern "win64" fn __stdio_common_vsprintf(
    options: u64,
    buf: *mut u8,
    buf_count: usize,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    let rendered = unsafe { format_printf_core(&fmt_str, options, false, arglist) };
    unsafe { write_narrow_printf_result(options, buf, buf_count, None, &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vsprintf_s(
    options: u64,
    buf: *mut u8,
    buf_count: usize,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || buf_count == 0 || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    let rendered = unsafe { format_printf_core(&fmt_str, options, false, arglist) };
    if rendered.len() >= buf_count {
        unsafe { *buf = 0 };
        set_ucrt_errno(UCRT_ERANGE);
        return -1;
    }
    unsafe { write_narrow_printf_result(options, buf, buf_count, None, &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vsnprintf_s(
    options: u64,
    buf: *mut u8,
    buf_count: usize,
    max_count: usize,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    let rendered = unsafe { format_printf_core(&fmt_str, options, false, arglist) };
    unsafe { write_narrow_printf_result(options, buf, buf_count, Some(max_count), &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vfprintf(
    options: u64,
    stream: *mut WinFile,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if stream.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    let rendered = unsafe { format_printf_core(&fmt_str, options, false, arglist) };
    let bytes = rendered.as_bytes();
    unsafe {
        (*stream).lock.lock();
        let n = write_bytes_locked(&mut *stream, bytes);
        (*stream).lock.unlock();
        if n == bytes.len() { n as i32 } else { -1 }
    }
}

pub unsafe extern "win64" fn __stdio_common_vswprintf(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    let rendered = unsafe { format_printf_core(&fmt_str, options, true, arglist) };
    unsafe { write_wide_printf_result(options, buf, buf_count, None, &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vswprintf_s(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || buf_count == 0 || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    let rendered = unsafe { format_printf_core(&fmt_str, options, true, arglist) };
    if rendered.encode_utf16().count() >= buf_count {
        unsafe { *buf = 0 };
        set_ucrt_errno(UCRT_ERANGE);
        return -1;
    }
    unsafe { write_wide_printf_result(options, buf, buf_count, None, &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vsnwprintf_s(
    options: u64,
    buf: *mut u16,
    buf_count: usize,
    max_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    let rendered = unsafe { format_printf_core(&fmt_str, options, true, arglist) };
    unsafe { write_wide_printf_result(options, buf, buf_count, Some(max_count), &rendered) }
}

pub unsafe extern "win64" fn __stdio_common_vfwprintf(
    options: u64,
    stream: *mut WinFile,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if stream.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    let rendered = unsafe { format_printf_core(&fmt_str, options, true, arglist) };
    let bytes = rendered.as_bytes();
    unsafe {
        (*stream).lock.lock();
        let n = write_bytes_locked(&mut *stream, bytes);
        (*stream).lock.unlock();
        if n == bytes.len() {
            rendered.encode_utf16().count() as i32
        } else {
            -1
        }
    }
}
