use super::*;

fn translate_access_mode(mode: i32) -> c_int {
    let mut out = libc::F_OK;
    if mode & 4 != 0 {
        out |= libc::R_OK;
    }
    if mode & 2 != 0 {
        out |= libc::W_OK;
    }
    out
}

pub unsafe extern "win64" fn _access(path: *const c_char, mode: i32) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::access(cpath.as_ptr(), translate_access_mode(mode)) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _waccess(path: *const u16, mode: i32) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::access(cpath.as_ptr(), translate_access_mode(mode)) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wchmod(path: *const u16, pmode: i32) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let mut mode: libc::mode_t = 0o444;
    if pmode & 0o200 != 0 {
        mode |= 0o222;
    }
    let rc = unsafe { libc::chmod(cpath.as_ptr(), mode) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wutime64(path: *const u16, times: *const UcrtUtimbuf64) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = if times.is_null() {
        unsafe { libc::utimes(cpath.as_ptr(), ptr::null()) }
    } else {
        let tv = unsafe {
            [
                libc::timeval {
                    tv_sec: (*times).actime,
                    tv_usec: 0,
                },
                libc::timeval {
                    tv_sec: (*times).modtime,
                    tv_usec: 0,
                },
            ]
        };
        unsafe { libc::utimes(cpath.as_ptr(), tv.as_ptr()) }
    };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn remove(path: *const c_char) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::remove(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wremove(path: *const u16) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::remove(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn rename(old: *const c_char, new: *const c_char) -> i32 {
    let (Some(c_old), Some(c_new)) = (unsafe { narrow_path_to_cstring(old) }, unsafe {
        narrow_path_to_cstring(new)
    }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::rename(c_old.as_ptr(), c_new.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wrename(old: *const u16, new: *const u16) -> i32 {
    let (Some(c_old), Some(c_new)) = (unsafe { wide_path_to_cstring(old) }, unsafe {
        wide_path_to_cstring(new)
    }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::rename(c_old.as_ptr(), c_new.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _mkdir(path: *const c_char) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::mkdir(cpath.as_ptr(), 0o777) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wmkdir(path: *const u16) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::mkdir(cpath.as_ptr(), 0o777) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _rmdir(path: *const c_char) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::rmdir(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wrmdir(path: *const u16) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::rmdir(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _getcwd(buf: *mut c_char, maxlen: i32) -> *mut c_char {
    let Ok(cwd) = std::env::current_dir() else {
        set_ucrt_errno(UCRT_ENOENT);
        return ptr::null_mut();
    };
    let s = cwd.to_string_lossy();
    let bytes = s.as_bytes();
    if buf.is_null() {
        let alloc_len = (bytes.len() + 1).max(maxlen.max(0) as usize);
        let mem = unsafe { libc::malloc(alloc_len) }.cast::<c_char>();
        if mem.is_null() {
            set_ucrt_errno(UCRT_ENOMEM);
            return ptr::null_mut();
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), mem, bytes.len());
            *mem.add(bytes.len()) = 0;
        }
        return mem;
    }
    if maxlen <= 0 || bytes.len() + 1 > maxlen as usize {
        set_ucrt_errno(UCRT_ERANGE);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, bytes.len());
        *buf.add(bytes.len()) = 0;
    }
    buf
}

pub unsafe extern "win64" fn _wgetcwd(buf: *mut u16, maxlen: i32) -> *mut u16 {
    let Ok(cwd) = std::env::current_dir() else {
        set_ucrt_errno(UCRT_ENOENT);
        return ptr::null_mut();
    };
    let s = cwd.to_string_lossy();
    let units: Vec<u16> = s.encode_utf16().collect();
    if buf.is_null() {
        let alloc_units = (units.len() + 1).max(maxlen.max(0) as usize);
        let mem = unsafe { libc::malloc(alloc_units * 2) }.cast::<u16>();
        if mem.is_null() {
            set_ucrt_errno(UCRT_ENOMEM);
            return ptr::null_mut();
        }
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), mem, units.len());
            *mem.add(units.len()) = 0;
        }
        return mem;
    }
    if maxlen <= 0 || units.len() + 1 > maxlen as usize {
        set_ucrt_errno(UCRT_ERANGE);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        *buf.add(units.len()) = 0;
    }
    buf
}

pub unsafe extern "win64" fn _chdir(path: *const c_char) -> i32 {
    let Some(cpath) = (unsafe { narrow_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::chdir(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

pub unsafe extern "win64" fn _wchdir(path: *const u16) -> i32 {
    let Some(cpath) = (unsafe { wide_path_to_cstring(path) }) else {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    };
    let rc = unsafe { libc::chdir(cpath.as_ptr()) };
    if rc < 0 {
        let _ = set_errno_from_linux();
        return -1;
    }
    0
}

fn resolve_fullpath_str(raw: &str) -> String {
    let normalized = raw.replace('\\', "/");
    let p = std::path::Path::new(&normalized);
    let abs = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    abs.to_string_lossy().into_owned()
}

pub unsafe extern "win64" fn _fullpath(
    abs_path: *mut c_char,
    rel_path: *const c_char,
    max_len: usize,
) -> *mut c_char {
    if rel_path.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    }
    let rel = unsafe { CStr::from_ptr(rel_path) }.to_string_lossy();
    let full = resolve_fullpath_str(&rel);
    let bytes = full.as_bytes();
    if abs_path.is_null() {
        let mem = unsafe { libc::malloc(bytes.len() + 1) }.cast::<c_char>();
        if mem.is_null() {
            set_ucrt_errno(UCRT_ENOMEM);
            return ptr::null_mut();
        }
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), mem, bytes.len());
            *mem.add(bytes.len()) = 0;
        }
        return mem;
    }
    if bytes.len() + 1 > max_len {
        set_ucrt_errno(UCRT_ERANGE);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), abs_path, bytes.len());
        *abs_path.add(bytes.len()) = 0;
    }
    abs_path
}

pub unsafe extern "win64" fn _wfullpath(
    abs_path: *mut u16,
    rel_path: *const u16,
    max_len: usize,
) -> *mut u16 {
    if rel_path.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return ptr::null_mut();
    }
    let rel = String::from_utf16_lossy(unsafe { read_utf16_slice(rel_path) });
    let full = resolve_fullpath_str(&rel);
    let units: Vec<u16> = full.encode_utf16().collect();
    if abs_path.is_null() {
        let mem = unsafe { libc::malloc((units.len() + 1) * 2) }.cast::<u16>();
        if mem.is_null() {
            set_ucrt_errno(UCRT_ENOMEM);
            return ptr::null_mut();
        }
        unsafe {
            ptr::copy_nonoverlapping(units.as_ptr(), mem, units.len());
            *mem.add(units.len()) = 0;
        }
        return mem;
    }
    if units.len() + 1 > max_len {
        set_ucrt_errno(UCRT_ERANGE);
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), abs_path, units.len());
        *abs_path.add(units.len()) = 0;
    }
    abs_path
}

fn split_path_parts(path: &str) -> (&str, &str, &str, &str) {
    let bytes = path.as_bytes();
    let (drive, rest) = if bytes.len() >= 2 && bytes[1] == b':' {
        (&path[..2], &path[2..])
    } else {
        ("", path)
    };
    let last_sep = rest.rfind(['/', '\\']);
    let (dir, file) = match last_sep {
        Some(idx) => (&rest[..=idx], &rest[idx + 1..]),
        None => ("", rest),
    };
    let (fname, ext) = match file.rfind('.') {
        Some(idx) => (&file[..idx], &file[idx..]),
        None => (file, ""),
    };
    (drive, dir, fname, ext)
}

unsafe fn write_narrow_part(dst: *mut c_char, cap: usize, src: &str) -> Result<(), i32> {
    if dst.is_null() {
        return Ok(());
    }
    let bytes = src.as_bytes();
    if cap == 0 || bytes.len() + 1 > cap {
        if cap > 0 {
            unsafe { *dst = 0 };
        }
        return Err(UCRT_ERANGE);
    }
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), dst, bytes.len());
        *dst.add(bytes.len()) = 0;
    }
    Ok(())
}

unsafe fn write_wide_part(dst: *mut u16, cap: usize, src: &str) -> Result<(), i32> {
    if dst.is_null() {
        return Ok(());
    }
    let units: Vec<u16> = src.encode_utf16().collect();
    if cap == 0 || units.len() + 1 > cap {
        if cap > 0 {
            unsafe { *dst = 0 };
        }
        return Err(UCRT_ERANGE);
    }
    unsafe {
        ptr::copy_nonoverlapping(units.as_ptr(), dst, units.len());
        *dst.add(units.len()) = 0;
    }
    Ok(())
}

pub unsafe extern "win64" fn _splitpath_s(
    path: *const c_char,
    drive: *mut c_char,
    drive_len: usize,
    dir: *mut c_char,
    dir_len: usize,
    fname: *mut c_char,
    fname_len: usize,
    ext: *mut c_char,
    ext_len: usize,
) -> i32 {
    if path.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let s = unsafe { CStr::from_ptr(path) }.to_string_lossy();
    let (d, r, f, e) = split_path_parts(&s);
    if let Err(err) = unsafe {
        write_narrow_part(drive, drive_len, d)
            .and_then(|()| write_narrow_part(dir, dir_len, r))
            .and_then(|()| write_narrow_part(fname, fname_len, f))
            .and_then(|()| write_narrow_part(ext, ext_len, e))
    } {
        set_ucrt_errno(err);
        return err;
    }
    0
}

pub unsafe extern "win64" fn _wsplitpath_s(
    path: *const u16,
    drive: *mut u16,
    drive_len: usize,
    dir: *mut u16,
    dir_len: usize,
    fname: *mut u16,
    fname_len: usize,
    ext: *mut u16,
    ext_len: usize,
) -> i32 {
    if path.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let s = String::from_utf16_lossy(unsafe { read_utf16_slice(path) });
    let (d, r, f, e) = split_path_parts(&s);
    if let Err(err) = unsafe {
        write_wide_part(drive, drive_len, d)
            .and_then(|()| write_wide_part(dir, dir_len, r))
            .and_then(|()| write_wide_part(fname, fname_len, f))
            .and_then(|()| write_wide_part(ext, ext_len, e))
    } {
        set_ucrt_errno(err);
        return err;
    }
    0
}

fn assemble_path(drive: &str, dir: &str, fname: &str, ext: &str) -> String {
    let mut out = String::new();
    if !drive.is_empty() {
        out.push_str(drive);
        if !drive.ends_with(':') {
            out.push(':');
        }
    }
    if !dir.is_empty() {
        out.push_str(dir);
        if !dir.ends_with('/') && !dir.ends_with('\\') {
            out.push('\\');
        }
    }
    out.push_str(fname);
    if !ext.is_empty() {
        if !ext.starts_with('.') {
            out.push('.');
        }
        out.push_str(ext);
    }
    out
}

pub unsafe extern "win64" fn _makepath_s(
    path: *mut c_char,
    size: usize,
    drive: *const c_char,
    dir: *const c_char,
    fname: *const c_char,
    ext: *const c_char,
) -> i32 {
    if path.is_null() || size == 0 {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let d = if drive.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(drive) }
            .to_string_lossy()
            .into_owned()
    };
    let r = if dir.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(dir) }
            .to_string_lossy()
            .into_owned()
    };
    let f = if fname.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(fname) }
            .to_string_lossy()
            .into_owned()
    };
    let e = if ext.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ext) }
            .to_string_lossy()
            .into_owned()
    };
    let joined = assemble_path(&d, &r, &f, &e);
    if let Err(err) = unsafe { write_narrow_part(path, size, &joined) } {
        set_ucrt_errno(err);
        return err;
    }
    0
}

pub unsafe extern "win64" fn _wmakepath_s(
    path: *mut u16,
    size: usize,
    drive: *const u16,
    dir: *const u16,
    fname: *const u16,
    ext: *const u16,
) -> i32 {
    if path.is_null() || size == 0 {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EINVAL;
    }
    let d = String::from_utf16_lossy(unsafe { read_utf16_slice(drive) });
    let r = String::from_utf16_lossy(unsafe { read_utf16_slice(dir) });
    let f = String::from_utf16_lossy(unsafe { read_utf16_slice(fname) });
    let e = String::from_utf16_lossy(unsafe { read_utf16_slice(ext) });
    let joined = assemble_path(&d, &r, &f, &e);
    if let Err(err) = unsafe { write_wide_part(path, size, &joined) } {
        set_ucrt_errno(err);
        return err;
    }
    0
}
