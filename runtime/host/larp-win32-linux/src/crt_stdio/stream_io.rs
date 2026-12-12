use super::*;

pub(super) fn read_bytes_locked(f: &mut WinFile, dst: &mut [u8]) -> usize {
    if dst.is_empty() {
        return 0;
    }
    let mut done = 0usize;
    if f.unget_byte >= 0 {
        dst[0] = f.unget_byte as u8;
        f.unget_byte = -1;
        done = 1;
    }
    while done < dst.len() {
        let n = unsafe { libc::read(f.fd, dst.as_mut_ptr().add(done).cast(), dst.len() - done) };
        if n < 0 {
            let e = last_linux_errno();
            if e == libc::EINTR {
                continue;
            }
            f.err = true;
            set_ucrt_errno(linux_errno_to_ucrt(e));
            break;
        }
        if n == 0 {
            f.eof = true;
            break;
        }
        done += n as usize;
    }
    done
}

pub(super) fn write_bytes_locked(f: &mut WinFile, src: &[u8]) -> usize {
    let mut done = 0usize;
    while done < src.len() {
        let n = unsafe { libc::write(f.fd, src.as_ptr().add(done).cast(), src.len() - done) };
        if n < 0 {
            let e = last_linux_errno();
            if e == libc::EINTR {
                continue;
            }
            f.err = true;
            set_ucrt_errno(linux_errno_to_ucrt(e));
            break;
        }
        if n == 0 {
            break;
        }
        done += n as usize;
    }
    done
}

pub unsafe extern "win64" fn fread(
    buffer: *mut u8,
    size: usize,
    count: usize,
    stream: *mut WinFile,
) -> usize {
    if size == 0 || count == 0 {
        return 0;
    }
    if buffer.is_null() || stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return 0;
    }
    let Some(total) = size.checked_mul(count) else {
        set_ucrt_errno(UCRT_EINVAL);
        return 0;
    };
    unsafe {
        (*stream).lock.lock();
        let slice = std::slice::from_raw_parts_mut(buffer, total);
        let done = read_bytes_locked(&mut *stream, slice);
        (*stream).lock.unlock();
        done / size
    }
}

pub unsafe extern "win64" fn fwrite(
    buffer: *const u8,
    size: usize,
    count: usize,
    stream: *mut WinFile,
) -> usize {
    if size == 0 || count == 0 {
        return 0;
    }
    if buffer.is_null() || stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return 0;
    }
    let Some(total) = size.checked_mul(count) else {
        set_ucrt_errno(UCRT_EINVAL);
        return 0;
    };
    unsafe {
        (*stream).lock.lock();
        let slice = std::slice::from_raw_parts(buffer, total);
        let done = write_bytes_locked(&mut *stream, slice);
        (*stream).lock.unlock();
        done / size
    }
}

pub unsafe extern "win64" fn _fseeki64(stream: *mut WinFile, offset: i64, origin: i32) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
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
    unsafe {
        (*stream).lock.lock();
        let adj_offset = if whence == libc::SEEK_CUR && (*stream).unget_byte >= 0 {
            offset.saturating_sub(1)
        } else {
            offset
        };
        let pos = libc::lseek64((*stream).fd, adj_offset, whence);
        if pos < 0 {
            let _ = set_errno_from_linux();
            (*stream).lock.unlock();
            return -1;
        }
        (*stream).unget_byte = -1;
        (*stream).eof = false;
        (*stream).lock.unlock();
    }
    0
}

pub unsafe extern "win64" fn fseek(stream: *mut WinFile, offset: i32, origin: i32) -> i32 {
    unsafe { _fseeki64(stream, offset as i64, origin) }
}

pub unsafe extern "win64" fn _ftelli64(stream: *mut WinFile) -> i64 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    unsafe {
        (*stream).lock.lock();
        let mut pos = libc::lseek64((*stream).fd, 0, libc::SEEK_CUR);
        if pos < 0 {
            let _ = set_errno_from_linux();
            (*stream).lock.unlock();
            return -1;
        }
        if (*stream).unget_byte >= 0 && pos > 0 {
            pos -= 1;
        }
        (*stream).lock.unlock();
        pos
    }
}

pub unsafe extern "win64" fn ftell(stream: *mut WinFile) -> i32 {
    let pos = unsafe { _ftelli64(stream) };
    if pos < 0 || pos > i32::MAX as i64 {
        -1
    } else {
        pos as i32
    }
}

pub unsafe extern "win64" fn fgetpos(stream: *mut WinFile, pos: *mut i64) -> i32 {
    if stream.is_null() || pos.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    let cur = unsafe { _ftelli64(stream) };
    if cur < 0 {
        return -1;
    }
    unsafe { *pos = cur };
    0
}

pub unsafe extern "win64" fn fsetpos(stream: *mut WinFile, pos: *const i64) -> i32 {
    if stream.is_null() || pos.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    unsafe { _fseeki64(stream, *pos, 0) }
}

pub unsafe extern "win64" fn rewind(stream: *mut WinFile) {
    if stream.is_null() {
        return;
    }
    let _ = unsafe { _fseeki64(stream, 0, 0) };
    unsafe {
        (*stream).lock.lock();
        (*stream).err = false;
        (*stream).eof = false;
        (*stream).lock.unlock();
    }
}

pub unsafe extern "win64" fn feof(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        return 0;
    }
    unsafe { i32::from((*stream).eof) }
}

pub unsafe extern "win64" fn ferror(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        return 0;
    }
    unsafe { i32::from((*stream).err) }
}

pub unsafe extern "win64" fn clearerr(stream: *mut WinFile) {
    if stream.is_null() {
        return;
    }
    unsafe {
        (*stream).lock.lock();
        (*stream).eof = false;
        (*stream).err = false;
        (*stream).lock.unlock();
    }
}

pub unsafe extern "win64" fn fgetc(stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let mut byte = [0u8; 1];
    unsafe {
        (*stream).lock.lock();
        let n = read_bytes_locked(&mut *stream, &mut byte);
        (*stream).lock.unlock();
        if n == 1 { byte[0] as i32 } else { UCRT_EOF }
    }
}

pub unsafe extern "win64" fn getc(stream: *mut WinFile) -> i32 {
    unsafe { fgetc(stream) }
}

pub unsafe extern "win64" fn fputc(ch: i32, stream: *mut WinFile) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let byte = [ch as u8; 1];
    unsafe {
        (*stream).lock.lock();
        let n = write_bytes_locked(&mut *stream, &byte);
        (*stream).lock.unlock();
        if n == 1 { byte[0] as i32 } else { UCRT_EOF }
    }
}

pub unsafe extern "win64" fn putc(ch: i32, stream: *mut WinFile) -> i32 {
    unsafe { fputc(ch, stream) }
}

pub unsafe extern "win64" fn putchar(ch: i32) -> i32 {
    unsafe { fputc(ch, __acrt_iob_func(1)) }
}

pub unsafe extern "win64" fn ungetc(ch: i32, stream: *mut WinFile) -> i32 {
    if stream.is_null() || ch == UCRT_EOF {
        return UCRT_EOF;
    }
    unsafe {
        (*stream).lock.lock();
        (*stream).unget_byte = (ch as u8) as i32;
        (*stream).eof = false;
        (*stream).lock.unlock();
    }
    (ch as u8) as i32
}

pub unsafe extern "win64" fn fgets(
    buf: *mut c_char,
    max_count: i32,
    stream: *mut WinFile,
) -> *mut c_char {
    if buf.is_null() || stream.is_null() || max_count <= 0 {
        return ptr::null_mut();
    }
    let cap = max_count as usize;
    let mut written = 0usize;
    unsafe {
        (*stream).lock.lock();
        while written + 1 < cap {
            let mut b = [0u8; 1];
            let n = read_bytes_locked(&mut *stream, &mut b);
            if n == 0 {
                break;
            }
            *buf.add(written) = b[0] as c_char;
            written += 1;
            if b[0] == b'\n' {
                break;
            }
        }
        (*stream).lock.unlock();
        if written == 0 {
            return ptr::null_mut();
        }
        *buf.add(written) = 0;
    }
    buf
}

pub unsafe extern "win64" fn fputs(s: *const c_char, stream: *mut WinFile) -> i32 {
    if s.is_null() || stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let bytes = unsafe { CStr::from_ptr(s) }.to_bytes();
    unsafe {
        (*stream).lock.lock();
        let n = write_bytes_locked(&mut *stream, bytes);
        (*stream).lock.unlock();
        if n == bytes.len() { 0 } else { UCRT_EOF }
    }
}

pub unsafe extern "win64" fn puts(s: *const c_char) -> i32 {
    if s.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let out = unsafe { __acrt_iob_func(1) };
    let bytes = unsafe { CStr::from_ptr(s) }.to_bytes();
    unsafe {
        (*out).lock.lock();
        let n1 = write_bytes_locked(&mut *out, bytes);
        let n2 = write_bytes_locked(&mut *out, b"\n");
        (*out).lock.unlock();
        if n1 == bytes.len() && n2 == 1 {
            0
        } else {
            UCRT_EOF
        }
    }
}

pub unsafe extern "win64" fn setvbuf(
    stream: *mut WinFile,
    _buf: *mut c_char,
    _mode: i32,
    _size: usize,
) -> i32 {
    if stream.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return -1;
    }
    0
}
