use super::*;

pub(super) fn digit_val(b: u8) -> Option<u32> {
    match b {
        b'0'..=b'9' => Some((b - b'0') as u32),
        b'a'..=b'z' => Some((b - b'a' + 10) as u32),
        b'A'..=b'Z' => Some((b - b'A' + 10) as u32),
        _ => None,
    }
}

pub(super) fn is_c_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}


pub(super) fn parse_int_from<F: Fn(usize) -> Option<u8>>(get: F, base: i32) -> ParsedInt {
    if base != 0 && !(2..=36).contains(&base) {
        set_ucrt_errno(EINVAL);
        return ParsedInt {
            mag: 0,
            neg: false,
            overflow: false,
            consumed: 0,
        };
    }
    let mut i = 0usize;
    while let Some(b) = get(i) {
        if !is_c_space(b) {
            break;
        }
        i += 1;
    }
    let mut neg = false;
    if let Some(b) = get(i) {
        if b == b'-' {
            neg = true;
            i += 1;
        } else if b == b'+' {
            i += 1;
        }
    }
    let radix: u32 = if base == 0 {
        if get(i) == Some(b'0') {
            if matches!(get(i + 1), Some(b'x' | b'X'))
                && get(i + 2).and_then(digit_val).is_some_and(|d| d < 16)
            {
                i += 2;
                16
            } else {
                8
            }
        } else {
            10
        }
    } else if base == 16 {
        if get(i) == Some(b'0')
            && matches!(get(i + 1), Some(b'x' | b'X'))
            && get(i + 2).and_then(digit_val).is_some_and(|d| d < 16)
        {
            i += 2;
        }
        16
    } else {
        base as u32
    };

    let mut mag = 0u64;
    let mut overflow = false;
    let mut any = false;
    while let Some(b) = get(i) {
        let Some(d) = digit_val(b) else { break };
        if d >= radix {
            break;
        }
        any = true;
        match mag
            .checked_mul(radix as u64)
            .and_then(|v| v.checked_add(d as u64))
        {
            Some(v) => mag = v,
            None => overflow = true,
        }
        i += 1;
    }
    ParsedInt {
        mag,
        neg,
        overflow,
        consumed: if any { i } else { 0 },
    }
}

pub(super) fn finish_i32(p: ParsedInt) -> i32 {
    if p.neg {
        if p.overflow || p.mag > (i32::MAX as u64 + 1) {
            set_ucrt_errno(ERANGE);
            i32::MIN
        } else {
            (0u64.wrapping_sub(p.mag)) as i64 as i32
        }
    } else if p.overflow || p.mag > i32::MAX as u64 {
        set_ucrt_errno(ERANGE);
        i32::MAX
    } else {
        p.mag as i32
    }
}

pub(super) fn finish_u32(p: ParsedInt) -> u32 {
    if p.overflow || p.mag > u32::MAX as u64 {
        set_ucrt_errno(ERANGE);
        u32::MAX
    } else if p.neg {
        (p.mag as u32).wrapping_neg()
    } else {
        p.mag as u32
    }
}

pub(super) fn finish_i64(p: ParsedInt) -> i64 {
    if p.neg {
        if p.overflow || p.mag > (i64::MAX as u64 + 1) {
            set_ucrt_errno(ERANGE);
            i64::MIN
        } else {
            0u64.wrapping_sub(p.mag) as i64
        }
    } else if p.overflow || p.mag > i64::MAX as u64 {
        set_ucrt_errno(ERANGE);
        i64::MAX
    } else {
        p.mag as i64
    }
}

pub(super) fn finish_u64(p: ParsedInt) -> u64 {
    if p.overflow {
        set_ucrt_errno(ERANGE);
        u64::MAX
    } else if p.neg {
        p.mag.wrapping_neg()
    } else {
        p.mag
    }
}

pub(super) fn parse_narrow_int(s: *const u8, endptr: *mut *mut u8, base: i32) -> ParsedInt {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return ParsedInt {
            mag: 0,
            neg: false,
            overflow: false,
            consumed: 0,
        };
    }
    let p = parse_int_from(
        |idx| {
            let b = unsafe { *s.add(idx) };
            if b == 0 { None } else { Some(b) }
        },
        base,
    );
    if !endptr.is_null() {
        unsafe { *endptr = s.add(p.consumed) as *mut u8 };
    }
    p
}

pub(super) fn parse_wide_int(s: *const u16, endptr: *mut *mut u16, base: i32) -> ParsedInt {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return ParsedInt {
            mag: 0,
            neg: false,
            overflow: false,
            consumed: 0,
        };
    }
    let p = parse_int_from(
        |idx| {
            let c = unsafe { *s.add(idx) };
            if c == 0 || c > 0x7F {
                None
            } else {
                Some(c as u8)
            }
        },
        base,
    );
    if !endptr.is_null() {
        unsafe { *endptr = s.add(p.consumed) as *mut u16 };
    }
    p
}

pub(super) unsafe extern "win64" fn win_strtol(s: *const u8, endptr: *mut *mut u8, base: i32) -> i32 {
    finish_i32(parse_narrow_int(s, endptr, base))
}

pub(super) unsafe extern "win64" fn win_strtoul(s: *const u8, endptr: *mut *mut u8, base: i32) -> u32 {
    finish_u32(parse_narrow_int(s, endptr, base))
}

pub(super) unsafe extern "win64" fn win_strtoll(s: *const u8, endptr: *mut *mut u8, base: i32) -> i64 {
    finish_i64(parse_narrow_int(s, endptr, base))
}

pub(super) unsafe extern "win64" fn win_strtoull(s: *const u8, endptr: *mut *mut u8, base: i32) -> u64 {
    finish_u64(parse_narrow_int(s, endptr, base))
}

pub(super) unsafe extern "win64" fn win_atoi(s: *const u8) -> i32 {
    finish_i32(parse_narrow_int(s, ptr::null_mut(), 10))
}

pub(super) unsafe extern "win64" fn win_atoll(s: *const u8) -> i64 {
    finish_i64(parse_narrow_int(s, ptr::null_mut(), 10))
}

pub(super) unsafe extern "win64" fn win_strtod(s: *const u8, endptr: *mut *mut u8) -> f64 {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return 0.0;
    }
    let err_ptr = unsafe { libc::__errno_location() };
    let saved = unsafe { *err_ptr };
    unsafe { *err_ptr = 0 };
    let mut end: *mut libc::c_char = ptr::null_mut();
    let val = unsafe { libc::strtod(s.cast(), &mut end) };
    let err = unsafe { *err_ptr };
    unsafe { *err_ptr = saved };
    if err != 0 {
        set_ucrt_errno(linux_errno_to_ucrt(err));
    }
    if !endptr.is_null() {
        unsafe { *endptr = end.cast() };
    }
    val
}

pub(super) unsafe extern "win64" fn win_strtof(s: *const u8, endptr: *mut *mut u8) -> f32 {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return 0.0;
    }
    let err_ptr = unsafe { libc::__errno_location() };
    let saved = unsafe { *err_ptr };
    unsafe { *err_ptr = 0 };
    let mut end: *mut libc::c_char = ptr::null_mut();
    let val = unsafe { libc::strtof(s.cast(), &mut end) };
    let err = unsafe { *err_ptr };
    unsafe { *err_ptr = saved };
    if err != 0 {
        set_ucrt_errno(linux_errno_to_ucrt(err));
    }
    if !endptr.is_null() {
        unsafe { *endptr = end.cast() };
    }
    val
}

pub(super) unsafe extern "win64" fn win_atof(s: *const u8) -> f64 {
    unsafe { win_strtod(s, ptr::null_mut()) }
}

pub(super) unsafe extern "win64" fn win_wcstol(s: *const u16, endptr: *mut *mut u16, base: i32) -> i32 {
    finish_i32(parse_wide_int(s, endptr, base))
}

pub(super) unsafe extern "win64" fn win_wcstoul(s: *const u16, endptr: *mut *mut u16, base: i32) -> u32 {
    finish_u32(parse_wide_int(s, endptr, base))
}

pub(super) unsafe extern "win64" fn win_wcstoll(s: *const u16, endptr: *mut *mut u16, base: i32) -> i64 {
    finish_i64(parse_wide_int(s, endptr, base))
}

pub(super) unsafe extern "win64" fn win_wcstoull(s: *const u16, endptr: *mut *mut u16, base: i32) -> u64 {
    finish_u64(parse_wide_int(s, endptr, base))
}

pub(super) unsafe extern "win64" fn win_wtoi(s: *const u16) -> i32 {
    finish_i32(parse_wide_int(s, ptr::null_mut(), 10))
}

pub(super) fn copy_wide_ascii_prefix(s: *const u16) -> Vec<u8> {
    let mut buf = Vec::with_capacity(64);
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 || c > 0x7F {
            break;
        }
        buf.push(c as u8);
        i += 1;
    }
    buf.push(0);
    buf
}

pub(super) unsafe extern "win64" fn win_wcstod(s: *const u16, endptr: *mut *mut u16) -> f64 {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return 0.0;
    }
    let buf = copy_wide_ascii_prefix(s);
    let mut end_narrow: *mut u8 = ptr::null_mut();
    let val = unsafe { win_strtod(buf.as_ptr(), &mut end_narrow) };
    if !endptr.is_null() {
        let off = unsafe { end_narrow.offset_from(buf.as_ptr()) } as usize;
        unsafe { *endptr = s.add(off) as *mut u16 };
    }
    val
}

pub(super) unsafe extern "win64" fn win_wcstof(s: *const u16, endptr: *mut *mut u16) -> f32 {
    if s.is_null() {
        set_ucrt_errno(EINVAL);
        if !endptr.is_null() {
            unsafe { *endptr = ptr::null_mut() };
        }
        return 0.0;
    }
    let buf = copy_wide_ascii_prefix(s);
    let mut end_narrow: *mut u8 = ptr::null_mut();
    let val = unsafe { win_strtof(buf.as_ptr(), &mut end_narrow) };
    if !endptr.is_null() {
        let off = unsafe { end_narrow.offset_from(buf.as_ptr()) } as usize;
        unsafe { *endptr = s.add(off) as *mut u16 };
    }
    val
}

