use super::*;

pub unsafe extern "win64" fn memchr(s: *const c_void, c: c_int, n: usize) -> *mut c_void {
    if s.is_null() || n == 0 {
        return ptr::null_mut();
    }
    unsafe { libc::memchr(s, c, n) }
}

pub unsafe extern "win64" fn memcmp(s1: *const c_void, s2: *const c_void, n: usize) -> c_int {
    if n == 0 {
        return 0;
    }
    unsafe { libc::memcmp(s1, s2, n) }
}

pub unsafe extern "win64" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    if n == 0 {
        return dst;
    }
    unsafe { libc::memcpy(dst, src, n) }
}

pub unsafe extern "win64" fn memmove(
    dst: *mut c_void,
    src: *const c_void,
    n: usize,
) -> *mut c_void {
    if n == 0 {
        return dst;
    }
    unsafe { libc::memmove(dst, src, n) }
}

pub unsafe extern "win64" fn memset(dst: *mut c_void, c: c_int, n: usize) -> *mut c_void {
    if n == 0 {
        return dst;
    }
    unsafe { libc::memset(dst, c, n) }
}

pub unsafe extern "win64" fn strchr(s: *const c_char, c: c_int) -> *mut c_char {
    if s.is_null() {
        return ptr::null_mut();
    }
    unsafe { libc::strchr(s, c) }
}

pub unsafe extern "win64" fn strrchr(s: *const c_char, c: c_int) -> *mut c_char {
    if s.is_null() {
        return ptr::null_mut();
    }
    unsafe { libc::strrchr(s, c) }
}

pub unsafe extern "win64" fn strstr(haystack: *const c_char, needle: *const c_char) -> *mut c_char {
    if haystack.is_null() || needle.is_null() {
        return ptr::null_mut();
    }
    unsafe { libc::strstr(haystack, needle) }
}

pub unsafe extern "win64" fn wcschr(s: *const u16, ch: u16) -> *mut u16 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let mut p = s;
    unsafe {
        loop {
            let cur = *p;
            if cur == ch {
                return p.cast_mut();
            }
            if cur == 0 {
                return ptr::null_mut();
            }
            p = p.add(1);
        }
    }
}

pub unsafe extern "win64" fn wcsrchr(s: *const u16, ch: u16) -> *mut u16 {
    if s.is_null() {
        return ptr::null_mut();
    }
    let mut last: *mut u16 = ptr::null_mut();
    let mut p = s;
    unsafe {
        loop {
            let cur = *p;
            if cur == ch {
                last = p.cast_mut();
            }
            if cur == 0 {
                return last;
            }
            p = p.add(1);
        }
    }
}
