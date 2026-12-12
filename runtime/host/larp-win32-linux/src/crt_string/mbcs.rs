use super::*;

pub(super) unsafe extern "win64" fn win_multi_byte_to_wide_char(
    code_page: u32,
    flags: u32,
    mb_str: *const u8,
    cb_mb: i32,
    wc_str: *mut u16,
    cch_wc: i32,
) -> i32 {
    if mb_str.is_null() || cb_mb == 0 {
        return 0;
    }
    let in_len = if cb_mb < 0 {
        unsafe { cstr_len(mb_str) + 1 }
    } else {
        cb_mb as usize
    };
    let bytes = unsafe { std::slice::from_raw_parts(mb_str, in_len) };
    let utf16: Vec<u16> = match std::str::from_utf8(bytes) {
        Ok(s) => s.encode_utf16().collect(),
        Err(_) => {
            if code_page == CP_UTF8 && (flags & MB_ERR_INVALID_CHARS) != 0 {
                return 0;
            }
            if code_page == CP_UTF8 {
                String::from_utf8_lossy(bytes).encode_utf16().collect()
            } else {
                bytes.iter().map(|&b| b as u16).collect()
            }
        }
    };
    if cch_wc == 0 {
        return utf16.len() as i32;
    }
    if wc_str.is_null() || cch_wc < 0 || utf16.len() > cch_wc as usize {
        return 0;
    }
    unsafe { ptr::copy_nonoverlapping(utf16.as_ptr(), wc_str, utf16.len()) };
    utf16.len() as i32
}

pub(super) unsafe extern "win64" fn win_wide_char_to_multi_byte(
    code_page: u32,
    flags: u32,
    wc_str: *const u16,
    cch_wc: i32,
    mb_str: *mut u8,
    cb_mb: i32,
    _default_char: *const u8,
    used_default: *mut i32,
) -> i32 {
    if !used_default.is_null() {
        unsafe { *used_default = 0 };
    }
    if wc_str.is_null() || cch_wc == 0 {
        return 0;
    }
    let in_len = if cch_wc < 0 {
        unsafe { wcstr_len(wc_str) + 1 }
    } else {
        cch_wc as usize
    };
    let units = unsafe { std::slice::from_raw_parts(wc_str, in_len) };
    let mut out = String::with_capacity(in_len);
    for r in char::decode_utf16(units.iter().copied()) {
        match r {
            Ok(ch) => out.push(ch),
            Err(_) => {
                if code_page == CP_UTF8 && (flags & WC_ERR_INVALID_CHARS) != 0 {
                    return 0;
                }
                out.push('\u{FFFD}');
            }
        }
    }
    let bytes = out.as_bytes();
    if cb_mb == 0 {
        return bytes.len() as i32;
    }
    if mb_str.is_null() || cb_mb < 0 || bytes.len() > cb_mb as usize {
        return 0;
    }
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), mb_str, bytes.len()) };
    bytes.len() as i32
}

pub(super) unsafe extern "win64" fn win_compare_string_ordinal(
    s1: *const u16,
    cch1: i32,
    s2: *const u16,
    cch2: i32,
    ignore_case: i32,
) -> i32 {
    if s1.is_null() || s2.is_null() {
        return 0;
    }
    let l1 = if cch1 < 0 {
        unsafe { wcstr_len(s1) }
    } else {
        cch1 as usize
    };
    let l2 = if cch2 < 0 {
        unsafe { wcstr_len(s2) }
    } else {
        cch2 as usize
    };
    let a = unsafe { std::slice::from_raw_parts(s1, l1) };
    let b = unsafe { std::slice::from_raw_parts(s2, l2) };
    let common = l1.min(l2);
    for i in 0..common {
        let ca = if ignore_case != 0 {
            fold_u16_upper(a[i])
        } else {
            a[i]
        };
        let cb = if ignore_case != 0 {
            fold_u16_upper(b[i])
        } else {
            b[i]
        };
        if ca < cb {
            return CSTR_LESS_THAN;
        }
        if ca > cb {
            return CSTR_GREATER_THAN;
        }
    }
    if l1 < l2 {
        CSTR_LESS_THAN
    } else if l1 > l2 {
        CSTR_GREATER_THAN
    } else {
        CSTR_EQUAL
    }
}

pub(super) unsafe extern "win64" fn win_lstrlen_w(s: *const u16) -> i32 {
    if s.is_null() {
        return 0;
    }
    unsafe { wcstr_len(s) as i32 }
}

pub(super) unsafe extern "win64" fn win_lstrlen_a(s: *const u8) -> i32 {
    if s.is_null() {
        return 0;
    }
    unsafe { cstr_len(s) as i32 }
}

pub(super) unsafe extern "win64" fn win_lstrcpyn_w(dst: *mut u16, src: *const u16, max: i32) -> *mut u16 {
    if dst.is_null() || max <= 0 {
        return ptr::null_mut();
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        return dst;
    }
    let limit = (max as usize) - 1;
    let len = unsafe { win_wcsnlen(src, limit) };
    unsafe {
        ptr::copy_nonoverlapping(src, dst, len);
        *dst.add(len) = 0;
    }
    dst
}
