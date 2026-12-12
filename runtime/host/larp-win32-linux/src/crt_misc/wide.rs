use super::*;

pub(super) unsafe fn utf16_to_utf8_string(src: *const u16) -> String {
    let mut len = 0usize;
    while unsafe { *src.add(len) } != 0 {
        len += 1;
    }
    let slice = unsafe { std::slice::from_raw_parts(src, len) };
    String::from_utf16_lossy(slice)
}

pub(super) unsafe extern "win64" fn win_wcstombs(dst: *mut u8, src: *const u16, count: usize) -> usize {
    if src.is_null() {
        set_ucrt_errno(EINVAL);
        return usize::MAX;
    }
    let s = unsafe { utf16_to_utf8_string(src) };
    let bytes = s.as_bytes();
    if dst.is_null() {
        return bytes.len();
    }
    let copy = bytes.len().min(count);
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy) };
    if copy < count {
        unsafe { *dst.add(copy) = 0 };
    }
    copy
}

pub(super) unsafe extern "win64" fn win_wcstombs_s(
    ret_val: *mut usize,
    dst: *mut u8,
    dst_size: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if !ret_val.is_null() {
        unsafe { *ret_val = 0 };
    }
    if src.is_null() || (dst.is_null() && dst_size > 0) || (!dst.is_null() && dst_size == 0) {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let s = unsafe { utf16_to_utf8_string(src) };
    let bytes = s.as_bytes();
    if dst.is_null() {
        if !ret_val.is_null() {
            unsafe { *ret_val = bytes.len() + 1 };
        }
        return 0;
    }
    let avail = dst_size - 1;
    let max_copy = if count == _TRUNCATE {
        avail
    } else {
        count.min(bytes.len())
    };
    if count != _TRUNCATE && max_copy > avail {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    let copy = bytes.len().min(max_copy);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy);
        *dst.add(copy) = 0;
    }
    if !ret_val.is_null() {
        unsafe { *ret_val = copy + 1 };
    }
    if count == _TRUNCATE && bytes.len() > avail {
        STRUNCATE
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn win_mbstowcs(dst: *mut u16, src: *const u8, count: usize) -> usize {
    if src.is_null() {
        set_ucrt_errno(EINVAL);
        return usize::MAX;
    }
    let mut len = 0usize;
    while unsafe { *src.add(len) } != 0 {
        len += 1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(src, len) };
    let utf16: Vec<u16> = String::from_utf8_lossy(bytes).encode_utf16().collect();
    if dst.is_null() {
        return utf16.len();
    }
    let copy = utf16.len().min(count);
    unsafe { ptr::copy_nonoverlapping(utf16.as_ptr(), dst, copy) };
    if copy < count {
        unsafe { *dst.add(copy) = 0 };
    }
    copy
}

pub(super) unsafe extern "win64" fn win_mbstowcs_s(
    ret_val: *mut usize,
    dst: *mut u16,
    dst_size: usize,
    src: *const u8,
    count: usize,
) -> i32 {
    if !ret_val.is_null() {
        unsafe { *ret_val = 0 };
    }
    if src.is_null() || (dst.is_null() && dst_size > 0) || (!dst.is_null() && dst_size == 0) {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut len = 0usize;
    while unsafe { *src.add(len) } != 0 {
        len += 1;
    }
    let bytes = unsafe { std::slice::from_raw_parts(src, len) };
    let utf16: Vec<u16> = String::from_utf8_lossy(bytes).encode_utf16().collect();
    if dst.is_null() {
        if !ret_val.is_null() {
            unsafe { *ret_val = utf16.len() + 1 };
        }
        return 0;
    }
    let avail = dst_size - 1;
    let max_copy = if count == _TRUNCATE {
        avail
    } else {
        count.min(utf16.len())
    };
    if count != _TRUNCATE && max_copy > avail {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    let copy = utf16.len().min(max_copy);
    unsafe {
        ptr::copy_nonoverlapping(utf16.as_ptr(), dst, copy);
        *dst.add(copy) = 0;
    }
    if !ret_val.is_null() {
        unsafe { *ret_val = copy + 1 };
    }
    if count == _TRUNCATE && utf16.len() > avail {
        STRUNCATE
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn win_mbtowc(pwc: *mut u16, s: *const u8, n: usize) -> i32 {
    if s.is_null() {
        return 0;
    }
    if n == 0 {
        return -1;
    }
    let b = unsafe { *s };
    if b == 0 {
        if !pwc.is_null() {
            unsafe { *pwc = 0 };
        }
        return 0;
    }
    if !pwc.is_null() {
        unsafe { *pwc = b as u16 };
    }
    1
}

pub(super) unsafe extern "win64" fn win_wctomb(s: *mut u8, wc: u16) -> i32 {
    if s.is_null() {
        return 0;
    }
    if wc > 0xFF {
        set_ucrt_errno(42);
        return -1;
    }
    unsafe { *s = wc as u8 };
    1
}
