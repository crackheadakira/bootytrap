use super::*;

pub(super) unsafe extern "win64" fn win_wcslen(s: *const u16) -> usize {
    if s.is_null() {
        return 0;
    }
    unsafe { wcstr_len(s) }
}

pub(super) unsafe extern "win64" fn win_wcsnlen(s: *const u16, maxlen: usize) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut n = 0usize;
    while n < maxlen && unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

pub(super) unsafe extern "win64" fn win_wcscpy(dst: *mut u16, src: *const u16) -> *mut u16 {
    let len = unsafe { wcstr_len(src) };
    unsafe { ptr::copy_nonoverlapping(src, dst, len + 1) };
    dst
}

pub(super) unsafe extern "win64" fn win_wcscpy_s(dst: *mut u16, dst_size: usize, src: *const u16) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let len = unsafe { wcstr_len(src) };
    if len >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(src, dst, len + 1) };
    0
}

pub(super) unsafe extern "win64" fn win_wcsncpy(dst: *mut u16, src: *const u16, count: usize) -> *mut u16 {
    let mut i = 0usize;
    while i < count {
        let c = unsafe { *src.add(i) };
        unsafe { *dst.add(i) = c };
        i += 1;
        if c == 0 {
            break;
        }
    }
    while i < count {
        unsafe { *dst.add(i) = 0 };
        i += 1;
    }
    dst
}

pub(super) unsafe extern "win64" fn win_wcsncpy_s(
    dst: *mut u16,
    dst_size: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if count == 0 && src.is_null() {
        unsafe { *dst = 0 };
        return 0;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if count == _TRUNCATE {
        let mut i = 0usize;
        while i + 1 < dst_size {
            let c = unsafe { *src.add(i) };
            unsafe { *dst.add(i) = c };
            if c == 0 {
                return 0;
            }
            i += 1;
        }
        unsafe { *dst.add(i) = 0 };
        return if unsafe { *src.add(i) } == 0 {
            0
        } else {
            STRUNCATE
        };
    }
    let slen = unsafe { win_wcsnlen(src, count) };
    if slen >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe {
        ptr::copy_nonoverlapping(src, dst, slen);
        *dst.add(slen) = 0;
    }
    0
}

pub(super) unsafe extern "win64" fn win_wcscat(dst: *mut u16, src: *const u16) -> *mut u16 {
    let dlen = unsafe { wcstr_len(dst) };
    let slen = unsafe { wcstr_len(src) };
    unsafe { ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    dst
}

pub(super) unsafe extern "win64" fn win_wcscat_s(dst: *mut u16, dst_size: usize, src: *const u16) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let dlen = unsafe { win_wcsnlen(dst, dst_size) };
    if dlen == dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let slen = unsafe { wcstr_len(src) };
    if dlen + slen >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}

pub(super) unsafe extern "win64" fn win_wcsncat(dst: *mut u16, src: *const u16, count: usize) -> *mut u16 {
    let dlen = unsafe { wcstr_len(dst) };
    let slen = unsafe { win_wcsnlen(src, count) };
    unsafe {
        ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    dst
}

pub(super) unsafe extern "win64" fn win_wcsncat_s(
    dst: *mut u16,
    dst_size: usize,
    src: *const u16,
    count: usize,
) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if count == 0 && src.is_null() {
        return 0;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let dlen = unsafe { win_wcsnlen(dst, dst_size) };
    if dlen == dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let avail = dst_size - dlen - 1;
    if count == _TRUNCATE {
        let slen = unsafe { win_wcsnlen(src, avail + 1) };
        let copy = slen.min(avail);
        unsafe {
            ptr::copy_nonoverlapping(src, dst.add(dlen), copy);
            *dst.add(dlen + copy) = 0;
        }
        return if slen > avail { STRUNCATE } else { 0 };
    }
    let slen = unsafe { win_wcsnlen(src, count) };
    if slen > avail {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe {
        ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    0
}

pub(super) unsafe extern "win64" fn win_wcscmp(a: *const u16, b: *const u16) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_wcsncmp(a: *const u16, b: *const u16, count: usize) -> i32 {
    let mut i = 0usize;
    while i < count {
        let ca = unsafe { *a.add(i) };
        let cb = unsafe { *b.add(i) };
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
    0
}

pub(super) unsafe extern "win64" fn win_wcsicmp(a: *const u16, b: *const u16) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = fold_u16_lower(unsafe { *a.add(i) });
        let cb = fold_u16_lower(unsafe { *b.add(i) });
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_wcsnicmp(a: *const u16, b: *const u16, count: usize) -> i32 {
    let mut i = 0usize;
    while i < count {
        let ca = fold_u16_lower(unsafe { *a.add(i) });
        let cb = fold_u16_lower(unsafe { *b.add(i) });
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
    0
}

pub(super) unsafe extern "win64" fn win_wcschr(s: *const u16, ch: u16) -> *mut u16 {
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == ch {
            return unsafe { s.add(i) as *mut u16 };
        }
        if c == 0 {
            return ptr::null_mut();
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_wcsrchr(s: *const u16, ch: u16) -> *mut u16 {
    let mut last = ptr::null_mut();
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == ch {
            last = unsafe { s.add(i) as *mut u16 };
        }
        if c == 0 {
            return last;
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_wcsstr(haystack: *const u16, needle: *const u16) -> *mut u16 {
    let nlen = unsafe { wcstr_len(needle) };
    if nlen == 0 {
        return haystack as *mut u16;
    }
    let hlen = unsafe { wcstr_len(haystack) };
    if nlen > hlen {
        return ptr::null_mut();
    }
    let h = unsafe { std::slice::from_raw_parts(haystack, hlen) };
    let n = unsafe { std::slice::from_raw_parts(needle, nlen) };
    for i in 0..=(hlen - nlen) {
        if &h[i..i + nlen] == n {
            return unsafe { haystack.add(i) as *mut u16 };
        }
    }
    ptr::null_mut()
}

unsafe fn wcs_contains(set: *const u16, ch: u16) -> bool {
    let mut i = 0usize;
    loop {
        let c = unsafe { *set.add(i) };
        if c == 0 {
            return false;
        }
        if c == ch {
            return true;
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_wcspbrk(s: *const u16, accept: *const u16) -> *mut u16 {
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 {
            return ptr::null_mut();
        }
        if unsafe { wcs_contains(accept, c) } {
            return unsafe { s.add(i) as *mut u16 };
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_wcsspn(s: *const u16, accept: *const u16) -> usize {
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 || !unsafe { wcs_contains(accept, c) } {
            return i;
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_wcscspn(s: *const u16, reject: *const u16) -> usize {
    let mut i = 0usize;
    loop {
        let c = unsafe { *s.add(i) };
        if c == 0 || unsafe { wcs_contains(reject, c) } {
            return i;
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_wcstok_s(
    s: *mut u16,
    delim: *const u16,
    ctx: *mut *mut u16,
) -> *mut u16 {
    if delim.is_null() || ctx.is_null() {
        set_ucrt_errno(EINVAL);
        return ptr::null_mut();
    }
    let mut cur = if !s.is_null() { s } else { unsafe { *ctx } };
    if cur.is_null() {
        return ptr::null_mut();
    }
    while unsafe { *cur } != 0 && unsafe { wcs_contains(delim, *cur) } {
        cur = unsafe { cur.add(1) };
    }
    if unsafe { *cur } == 0 {
        unsafe { *ctx = cur };
        return ptr::null_mut();
    }
    let token = cur;
    while unsafe { *cur } != 0 && !unsafe { wcs_contains(delim, *cur) } {
        cur = unsafe { cur.add(1) };
    }
    if unsafe { *cur } != 0 {
        unsafe {
            *cur = 0;
            *ctx = cur.add(1);
        }
    } else {
        unsafe { *ctx = cur };
    }
    token
}

pub(super) unsafe extern "win64" fn win_wcstok(
    s: *mut u16,
    delim: *const u16,
    ctx: *mut *mut u16,
) -> *mut u16 {
    if !ctx.is_null() {
        return unsafe { win_wcstok_s(s, delim, ctx) };
    }
    WCSTOK_CTX.with(|cell| {
        let mut saved = cell.get();
        let res = unsafe { win_wcstok_s(s, delim, &mut saved) };
        cell.set(saved);
        res
    })
}

pub(super) unsafe extern "win64" fn win_wcsdup(s: *const u16) -> *mut u16 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let len = unsafe { wcstr_len(s) };
    let buf = unsafe { libc::malloc((len + 1) * 2) as *mut u16 };
    if !buf.is_null() {
        unsafe { ptr::copy_nonoverlapping(s, buf, len + 1) };
    }
    buf
}

pub(super) unsafe extern "win64" fn win_towlower(c: u16) -> u16 {
    fold_u16_lower(c)
}

pub(super) unsafe extern "win64" fn win_towupper(c: u16) -> u16 {
    fold_u16_upper(c)
}

pub(super) unsafe extern "win64" fn win_iswalnum(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_alphanumeric()))
}

pub(super) unsafe extern "win64" fn win_iswalpha(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_alphabetic()))
}

pub(super) unsafe extern "win64" fn win_iswdigit(c: u16) -> i32 {
    i32::from((b'0' as u16..=b'9' as u16).contains(&c))
}

pub(super) unsafe extern "win64" fn win_iswlower(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_lowercase()))
}

pub(super) unsafe extern "win64" fn win_iswupper(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_uppercase()))
}

pub(super) unsafe extern "win64" fn win_iswspace(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_whitespace()))
}

pub(super) unsafe extern "win64" fn win_iswxdigit(c: u16) -> i32 {
    i32::from(c < 128 && (c as u8).is_ascii_hexdigit())
}

pub(super) unsafe extern "win64" fn win_iswprint(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| !ch.is_control()))
}

pub(super) unsafe extern "win64" fn win_iswpunct(c: u16) -> i32 {
    i32::from(c < 128 && (c as u8).is_ascii_punctuation())
}

pub(super) unsafe extern "win64" fn win_iswcntrl(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| ch.is_control()))
}

pub(super) unsafe extern "win64" fn win_iswgraph(c: u16) -> i32 {
    i32::from(char::from_u32(c as u32).is_some_and(|ch| !ch.is_control() && !ch.is_whitespace()))
}

pub(super) unsafe extern "win64" fn win_iswblank(c: u16) -> i32 {
    i32::from(c == b' ' as u16 || c == b'\t' as u16)
}
