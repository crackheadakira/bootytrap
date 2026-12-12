use super::*;

fn openmode_to_c_mode(mode: i32) -> Option<&'static [u8]> {
    let base = mode & !(0x04 | 0x40 | 0x80);
    let binary = (base & 0x20) != 0;
    let rw = base & 0x1B;
    match (rw, binary) {
        (0x01, false) => Some(b"r\0"),
        (0x01, true) => Some(b"rb\0"),
        (0x02 | 0x12, false) => Some(b"w\0"),
        (0x02 | 0x12, true) => Some(b"wb\0"),
        (0x08 | 0x0A, false) => Some(b"a\0"),
        (0x08 | 0x0A, true) => Some(b"ab\0"),
        (0x03, false) => Some(b"r+\0"),
        (0x03, true) => Some(b"r+b\0"),
        (0x13, false) => Some(b"w+\0"),
        (0x13, true) => Some(b"w+b\0"),
        (0x09 | 0x0B, false) => Some(b"a+\0"),
        (0x09 | 0x0B, true) => Some(b"a+b\0"),
        _ => None,
    }
}

pub(super) unsafe extern "win64" fn fiopen_narrow(path: *const c_char, mode: i32, _prot: i32) -> *mut c_void {
    if path.is_null() {
        return ptr::null_mut();
    }
    let Some(mode_bytes) = openmode_to_c_mode(mode) else {
        return ptr::null_mut();
    };
    let Some(fopen_addr) = crate::crt_stdio::resolve("fopen") else {
        return ptr::null_mut();
    };
    let fopen_fn: unsafe extern "win64" fn(*const c_char, *const c_char) -> *mut c_void =
        unsafe { std::mem::transmute(fopen_addr) };
    let fp = unsafe { fopen_fn(path, mode_bytes.as_ptr().cast()) };
    if !fp.is_null() && (mode & 0x04) != 0 {
        if let Some(fseek_addr) = crate::crt_stdio::resolve("_fseeki64") {
            let fseek_fn: unsafe extern "win64" fn(*mut c_void, i64, i32) -> i32 =
                unsafe { std::mem::transmute(fseek_addr) };
            unsafe { fseek_fn(fp, 0, libc::SEEK_END) };
        }
    }
    fp
}

pub(super) unsafe extern "win64" fn fiopen_wide(path: *const u16, mode: i32, _prot: i32) -> *mut c_void {
    if path.is_null() {
        return ptr::null_mut();
    }
    let Some(mode_bytes) = openmode_to_c_mode(mode) else {
        return ptr::null_mut();
    };
    let Some(wfopen_addr) = crate::crt_stdio::resolve("_wfopen") else {
        return ptr::null_mut();
    };
    let mut mode_w = [0u16; 8];
    for (i, &b) in mode_bytes.iter().enumerate() {
        mode_w[i] = b as u16;
    }
    let wfopen_fn: unsafe extern "win64" fn(*const u16, *const u16) -> *mut c_void =
        unsafe { std::mem::transmute(wfopen_addr) };
    let fp = unsafe { wfopen_fn(path, mode_w.as_ptr()) };
    if !fp.is_null() && (mode & 0x04) != 0 {
        if let Some(fseek_addr) = crate::crt_stdio::resolve("_fseeki64") {
            let fseek_fn: unsafe extern "win64" fn(*mut c_void, i64, i32) -> i32 =
                unsafe { std::mem::transmute(fseek_addr) };
            unsafe { fseek_fn(fp, 0, libc::SEEK_END) };
        }
    }
    fp
}
