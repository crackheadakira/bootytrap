use super::*;

pub unsafe extern "win64" fn __acrt_iob_func(index: u32) -> *mut WinFile {
    if index >= 3 {
        return ptr::null_mut();
    }
    unsafe { (*STD_FILES.0.get()).as_mut_ptr().add(index as usize) }
}

pub unsafe extern "win64" fn __p__commode() -> *mut i32 {
    COMMODE.as_ptr()
}

pub unsafe extern "win64" fn _set_fmode(mode: i32) -> i32 {
    FMODE.store(mode, Ordering::Relaxed);
    0
}

pub unsafe extern "win64" fn _get_fmode(out: *mut i32) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe { *out = FMODE.load(Ordering::Relaxed) };
    0
}

pub unsafe extern "win64" fn _get_stream_buffer_pointers(
    stream: *mut WinFile,
    base: *mut *mut *mut u8,
    ptr_out: *mut *mut *mut u8,
    cnt: *mut *mut i32,
) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe {
        if !base.is_null() {
            *base = &raw mut (*stream).buf_base;
        }
        if !ptr_out.is_null() {
            *ptr_out = &raw mut (*stream).buf_ptr;
        }
        if !cnt.is_null() {
            *cnt = &raw mut (*stream).buf_cnt;
        }
    }
    0
}

pub unsafe extern "win64" fn _lock_file(stream: *mut WinFile) {
    if !stream.is_null() {
        unsafe { (*stream).lock.lock() };
    }
}

pub unsafe extern "win64" fn _unlock_file(stream: *mut WinFile) {
    if !stream.is_null() {
        unsafe { (*stream).lock.unlock() };
    }
}

pub unsafe extern "win64" fn fopen(path: *const c_char, mode: *const c_char) -> *mut WinFile {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    }
    let mode_str = unsafe { CStr::from_ptr(mode) }.to_string_lossy();
    open_winfile_cstr(&cpath, &mode_str).unwrap_or(ptr::null_mut())
}

pub unsafe extern "win64" fn fopen_s(
    out: *mut *mut WinFile,
    path: *const c_char,
    mode: *const c_char,
) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe { *out = ptr::null_mut() };
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let mode_str = unsafe { CStr::from_ptr(mode) }.to_string_lossy();
    match open_winfile_cstr(&cpath, &mode_str) {
        Ok(f) => {
            unsafe { *out = f };
            0
        }
        Err(e) => e,
    }
}

pub unsafe extern "win64" fn _wfopen(path: *const u16, mode: *const u16) -> *mut WinFile {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    }
    let mode_str = String::from_utf16_lossy(unsafe { read_utf16_slice(mode) });
    open_winfile_cstr(&cpath, &mode_str).unwrap_or(ptr::null_mut())
}

pub unsafe extern "win64" fn _wfopen_s(
    out: *mut *mut WinFile,
    path: *const u16,
    mode: *const u16,
) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe { *out = ptr::null_mut() };
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let mode_str = String::from_utf16_lossy(unsafe { read_utf16_slice(mode) });
    match open_winfile_cstr(&cpath, &mode_str) {
        Ok(f) => {
            unsafe { *out = f };
            0
        }
        Err(e) => e,
    }
}

pub unsafe extern "win64" fn _fsopen(
    path: *const c_char,
    mode: *const c_char,
    _shflag: i32,
) -> *mut WinFile {
    unsafe { fopen(path, mode) }
}

pub unsafe extern "win64" fn _wfsopen(
    path: *const u16,
    mode: *const u16,
    _shflag: i32,
) -> *mut WinFile {
    unsafe { _wfopen(path, mode) }
}

pub unsafe extern "win64" fn freopen_s(
    out: *mut *mut WinFile,
    path: *const c_char,
    mode: *const c_char,
    stream: *mut WinFile,
) -> i32 {
    if out.is_null() || stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    unsafe { *out = ptr::null_mut() };
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    };
    if mode.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let mode_str = unsafe { CStr::from_ptr(mode) }.to_string_lossy();
    let Some((flags, readable, writable, append)) = parse_fopen_mode(&mode_str) else {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    };
    let new_fd = unsafe { libc::open(cpath.as_ptr(), flags, 0o666) };
    if new_fd < 0 {
        return set_errno_from_linux();
    }
    unsafe {
        (*stream).lock.lock();
        if (*stream).is_std {
            let _ = libc::dup2(new_fd, (*stream).fd);
            let _ = libc::close(new_fd);
        } else {
            if (*stream).fd >= 0 {
                let _ = libc::close((*stream).fd);
            }
            (*stream).fd = new_fd;
        }
        (*stream).readable = readable;
        (*stream).writable = writable;
        (*stream).append = append;
        (*stream).eof = false;
        (*stream).err = false;
        (*stream).unget_byte = -1;
        (*stream).lock.unlock();
        *out = stream;
    }
    0
}

pub unsafe extern "win64" fn fclose(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let is_std = unsafe { (*stream).is_std };
    if is_std {
        return 0;
    }
    let wf = unsafe { Box::from_raw(stream) };
    if wf.fd >= 0 {
        let rc = unsafe { libc::close(wf.fd) };
        if rc < 0 {
            let _ = set_errno_from_linux();
            return UCRT_EOF;
        }
    }
    0
}

pub unsafe extern "win64" fn fflush(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        return 0;
    }
    let _ = stream;
    0
}
