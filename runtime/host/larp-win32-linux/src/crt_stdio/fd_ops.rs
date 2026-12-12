use super::*;

pub unsafe extern "win64" fn _fileno(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    unsafe { (*stream).fd }
}

pub unsafe extern "win64" fn _open(path: *const c_char, flags: i32, pmode: i32) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let linux_flags = translate_win_open_flags(flags);
    let mode = if pmode == 0 {
        0o666
    } else {
        (pmode & 0o777) as libc::mode_t
    };
    let fd = unsafe { libc::open(cpath.as_ptr(), linux_flags, mode) };
    if fd < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    fd
}

pub unsafe extern "win64" fn _wopen(path: *const u16, flags: i32, pmode: i32) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let linux_flags = translate_win_open_flags(flags);
    let mode = if pmode == 0 {
        0o666
    } else {
        (pmode & 0o777) as libc::mode_t
    };
    let fd = unsafe { libc::open(cpath.as_ptr(), linux_flags, mode) };
    if fd < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    fd
}

pub unsafe extern "win64" fn _close(fd: i32) -> i32 {
    if fd < 0 {
        set_ucrt_errno(UCRT_EBADF);
        return -1;
    }
    let rc = unsafe { libc::close(fd) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _read(fd: i32, buf: *mut c_void, count: u32) -> i32 {
    if fd < 0 || buf.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    loop {
        let n = unsafe { libc::read(fd, buf, count as usize) };
        if n < 0 {
            let e = last_linux_errno();
            if e == libc::EINTR {
                continue;
            }
            set_ucrt_errno(linux_errno_to_ucrt(e));
            return -1;
        }
        return n as i32;
    }
}

pub unsafe extern "win64" fn _write(fd: i32, buf: *const c_void, count: u32) -> i32 {
    if fd < 0 || buf.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    loop {
        let n = unsafe { libc::write(fd, buf, count as usize) };
        if n < 0 {
            let e = last_linux_errno();
            if e == libc::EINTR {
                continue;
            }
            set_ucrt_errno(linux_errno_to_ucrt(e));
            return -1;
        }
        return n as i32;
    }
}

pub unsafe extern "win64" fn _lseeki64(fd: i32, offset: i64, origin: i32) -> i64 {
    if fd < 0 {
        set_ucrt_errno(UCRT_EBADF);
        return -1;
    }
    let whence = match origin {
        0 => libc::SEEK_SET,
        1 => libc::SEEK_CUR,
        2 => libc::SEEK_END,
        _ => {
            set_ucrt_errno(UCRT_EINVAL);
            return -1;
        }
    };
    let pos = unsafe { libc::lseek64(fd, offset, whence) };
    if pos < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    pos
}

pub unsafe extern "win64" fn _open_osfhandle(osfhandle: isize, _flags: i32) -> i32 {
    if osfhandle < 0 {
        set_ucrt_errno(UCRT_EBADF);
        return -1;
    }
    osfhandle as i32
}

pub unsafe extern "win64" fn _get_osfhandle(fd: i32) -> isize {
    if fd < 0 {
        set_ucrt_errno(UCRT_EBADF);
        return -1;
    }
    fd as isize
}

pub unsafe extern "win64" fn _stat64(path: *const c_char, out: *mut UcrtStat64) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat64(cpath.as_ptr(), &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64(&st, &mut *out) };
    0
}

pub unsafe extern "win64" fn _wstat64(path: *const u16, out: *mut UcrtStat64) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat64(cpath.as_ptr(), &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64(&st, &mut *out) };
    0
}

pub unsafe extern "win64" fn _stat64i32(path: *const c_char, out: *mut UcrtStat64i32) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat64(cpath.as_ptr(), &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64i32(&st, &mut *out) };
    0
}

pub unsafe extern "win64" fn _wstat64i32(path: *const u16, out: *mut UcrtStat64i32) -> i32 {
    if out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::stat64(cpath.as_ptr(), &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64i32(&st, &mut *out) };
    0
}

pub unsafe extern "win64" fn _fstat64(fd: i32, out: *mut UcrtStat64) -> i32 {
    if fd < 0 || out.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let mut st: libc::stat64 = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat64(fd, &mut st) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    unsafe { fill_stat64(&st, &mut *out) };
    0
}
