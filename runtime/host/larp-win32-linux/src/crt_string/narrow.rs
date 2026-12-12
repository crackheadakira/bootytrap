use super::*;

pub(super) unsafe extern "win64" fn win_strlen(s: *const u8) -> usize {
    if s.is_null() {
        return 0;
    }
    unsafe { cstr_len(s) }
}

pub(super) unsafe extern "win64" fn win_strnlen(s: *const u8, maxlen: usize) -> usize {
    if s.is_null() {
        return 0;
    }
    let mut n = 0usize;
    while n < maxlen && unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

pub(super) unsafe extern "win64" fn win_strcpy(dst: *mut u8, src: *const u8) -> *mut u8 {
    let len = unsafe { cstr_len(src) };
    unsafe { ptr::copy_nonoverlapping(src, dst, len + 1) };
    dst
}

pub(super) unsafe extern "win64" fn win_strcpy_s(dst: *mut u8, dst_size: usize, src: *const u8) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let len = unsafe { cstr_len(src) };
    if len >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(src, dst, len + 1) };
    0
}

pub(super) unsafe extern "win64" fn win_strncpy(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    let mut i = 0usize;
    while i < count {
        let b = unsafe { *src.add(i) };
        unsafe { *dst.add(i) = b };
        i += 1;
        if b == 0 {
            break;
        }
    }
    while i < count {
        unsafe { *dst.add(i) = 0 };
        i += 1;
    }
    dst
}

pub(super) unsafe extern "win64" fn win_strncpy_s(
    dst: *mut u8,
    dst_size: usize,
    src: *const u8,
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
            let b = unsafe { *src.add(i) };
            unsafe { *dst.add(i) = b };
            if b == 0 {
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
    let src_len = unsafe { win_strnlen(src, count) };
    if src_len >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe {
        ptr::copy_nonoverlapping(src, dst, src_len);
        *dst.add(src_len) = 0;
    }
    0
}

pub(super) unsafe extern "win64" fn win_strcat(dst: *mut u8, src: *const u8) -> *mut u8 {
    let dlen = unsafe { cstr_len(dst) };
    let slen = unsafe { cstr_len(src) };
    unsafe { ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    dst
}

pub(super) unsafe extern "win64" fn win_strcat_s(dst: *mut u8, dst_size: usize, src: *const u8) -> i32 {
    if dst.is_null() || dst_size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if src.is_null() {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let dlen = unsafe { win_strnlen(dst, dst_size) };
    if dlen == dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let slen = unsafe { cstr_len(src) };
    if dlen + slen >= dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(src, dst.add(dlen), slen + 1) };
    0
}

pub(super) unsafe extern "win64" fn win_strncat(dst: *mut u8, src: *const u8, count: usize) -> *mut u8 {
    let dlen = unsafe { cstr_len(dst) };
    let slen = unsafe { win_strnlen(src, count) };
    unsafe {
        ptr::copy_nonoverlapping(src, dst.add(dlen), slen);
        *dst.add(dlen + slen) = 0;
    }
    dst
}

pub(super) unsafe extern "win64" fn win_strncat_s(
    dst: *mut u8,
    dst_size: usize,
    src: *const u8,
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
    let dlen = unsafe { win_strnlen(dst, dst_size) };
    if dlen == dst_size {
        unsafe { *dst = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let avail = dst_size - dlen - 1;
    if count == _TRUNCATE {
        let slen = unsafe { win_strnlen(src, avail + 1) };
        let copy = slen.min(avail);
        unsafe {
            ptr::copy_nonoverlapping(src, dst.add(dlen), copy);
            *dst.add(dlen + copy) = 0;
        }
        return if slen > avail { STRUNCATE } else { 0 };
    }
    let slen = unsafe { win_strnlen(src, count) };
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

pub(super) unsafe extern "win64" fn win_strcmp(a: *const u8, b: *const u8) -> i32 {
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

pub(super) unsafe extern "win64" fn win_strncmp(a: *const u8, b: *const u8, count: usize) -> i32 {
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

pub(super) unsafe extern "win64" fn win_stricmp(a: *const u8, b: *const u8) -> i32 {
    let mut i = 0usize;
    loop {
        let ca = unsafe { *a.add(i) }.to_ascii_lowercase();
        let cb = unsafe { *b.add(i) }.to_ascii_lowercase();
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_strnicmp(a: *const u8, b: *const u8, count: usize) -> i32 {
    let mut i = 0usize;
    while i < count {
        let ca = unsafe { *a.add(i) }.to_ascii_lowercase();
        let cb = unsafe { *b.add(i) }.to_ascii_lowercase();
        if ca != cb || ca == 0 {
            return (ca as i32) - (cb as i32);
        }
        i += 1;
    }
    0
}

pub(super) unsafe extern "win64" fn win_strchr(s: *const u8, ch: i32) -> *mut u8 {
    let target = ch as u8;
    let mut i = 0usize;
    loop {
        let b = unsafe { *s.add(i) };
        if b == target {
            return unsafe { s.add(i) as *mut u8 };
        }
        if b == 0 {
            return ptr::null_mut();
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_strrchr(s: *const u8, ch: i32) -> *mut u8 {
    let target = ch as u8;
    let mut last = ptr::null_mut();
    let mut i = 0usize;
    loop {
        let b = unsafe { *s.add(i) };
        if b == target {
            last = unsafe { s.add(i) as *mut u8 };
        }
        if b == 0 {
            return last;
        }
        i += 1;
    }
}

pub(super) unsafe extern "win64" fn win_strstr(haystack: *const u8, needle: *const u8) -> *mut u8 {
    let nlen = unsafe { cstr_len(needle) };
    if nlen == 0 {
        return haystack as *mut u8;
    }
    let hlen = unsafe { cstr_len(haystack) };
    if nlen > hlen {
        return ptr::null_mut();
    }
    let h = unsafe { std::slice::from_raw_parts(haystack, hlen) };
    let n = unsafe { std::slice::from_raw_parts(needle, nlen) };
    for i in 0..=(hlen - nlen) {
        if &h[i..i + nlen] == n {
            return unsafe { haystack.add(i) as *mut u8 };
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "win64" fn win_strpbrk(s: *const u8, accept: *const u8) -> *mut u8 {
    let mut table = [false; 256];
    let mut i = 0usize;
    while unsafe { *accept.add(i) } != 0 {
        table[unsafe { *accept.add(i) } as usize] = true;
        i += 1;
    }
    let mut j = 0usize;
    loop {
        let b = unsafe { *s.add(j) };
        if b == 0 {
            return ptr::null_mut();
        }
        if table[b as usize] {
            return unsafe { s.add(j) as *mut u8 };
        }
        j += 1;
    }
}

pub(super) unsafe extern "win64" fn win_strspn(s: *const u8, accept: *const u8) -> usize {
    let mut table = [false; 256];
    let mut i = 0usize;
    while unsafe { *accept.add(i) } != 0 {
        table[unsafe { *accept.add(i) } as usize] = true;
        i += 1;
    }
    let mut j = 0usize;
    loop {
        let b = unsafe { *s.add(j) };
        if b == 0 || !table[b as usize] {
            return j;
        }
        j += 1;
    }
}

pub(super) unsafe extern "win64" fn win_strcspn(s: *const u8, reject: *const u8) -> usize {
    let mut table = [false; 256];
    let mut i = 0usize;
    while unsafe { *reject.add(i) } != 0 {
        table[unsafe { *reject.add(i) } as usize] = true;
        i += 1;
    }
    let mut j = 0usize;
    loop {
        let b = unsafe { *s.add(j) };
        if b == 0 || table[b as usize] {
            return j;
        }
        j += 1;
    }
}

pub(super) unsafe extern "win64" fn win_strtok_s(s: *mut u8, delim: *const u8, ctx: *mut *mut u8) -> *mut u8 {
    if delim.is_null() || ctx.is_null() {
        set_ucrt_errno(EINVAL);
        return ptr::null_mut();
    }
    let mut cur = if !s.is_null() { s } else { unsafe { *ctx } };
    if cur.is_null() {
        return ptr::null_mut();
    }
    let mut table = [false; 256];
    let mut i = 0usize;
    while unsafe { *delim.add(i) } != 0 {
        table[unsafe { *delim.add(i) } as usize] = true;
        i += 1;
    }
    while unsafe { *cur } != 0 && table[unsafe { *cur } as usize] {
        cur = unsafe { cur.add(1) };
    }
    if unsafe { *cur } == 0 {
        unsafe { *ctx = cur };
        return ptr::null_mut();
    }
    let token = cur;
    while unsafe { *cur } != 0 && !table[unsafe { *cur } as usize] {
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

pub(super) unsafe extern "win64" fn win_strtok(s: *mut u8, delim: *const u8) -> *mut u8 {
    STRTOK_CTX.with(|cell| {
        let mut ctx = cell.get();
        let res = unsafe { win_strtok_s(s, delim, &mut ctx) };
        cell.set(ctx);
        res
    })
}

pub(super) unsafe extern "win64" fn win_strdup(s: *const u8) -> *mut u8 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let len = unsafe { cstr_len(s) };
    let buf = unsafe { libc::malloc(len + 1) as *mut u8 };
    if !buf.is_null() {
        unsafe { ptr::copy_nonoverlapping(s, buf, len + 1) };
    }
    buf
}

pub(super) unsafe extern "win64" fn win_strlwr_s(s: *mut u8, size: usize) -> i32 {
    if s.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let len = unsafe { win_strnlen(s, size) };
    if len == size {
        unsafe { *s = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    for i in 0..len {
        let b = unsafe { *s.add(i) };
        unsafe { *s.add(i) = b.to_ascii_lowercase() };
    }
    0
}

pub(super) unsafe extern "win64" fn win_strupr_s(s: *mut u8, size: usize) -> i32 {
    if s.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let len = unsafe { win_strnlen(s, size) };
    if len == size {
        unsafe { *s = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    for i in 0..len {
        let b = unsafe { *s.add(i) };
        unsafe { *s.add(i) = b.to_ascii_uppercase() };
    }
    0
}
