use super::*;

pub(super) unsafe extern "win64" fn create_file_w(
    file_name: *const u16,
    desired_access: u32,
    _share_mode: u32,
    _security_attributes: *const c_void,
    creation_disposition: u32,
    flags_and_attributes: u32,
    _template_file: *mut c_void,
) -> *mut c_void {
    let Some(path) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    create_file_impl(
        &path,
        desired_access,
        creation_disposition,
        flags_and_attributes,
    )
}

pub(super) unsafe extern "win64" fn create_file_a(
    file_name: *const c_char,
    desired_access: u32,
    _share_mode: u32,
    _security_attributes: *const c_void,
    creation_disposition: u32,
    flags_and_attributes: u32,
    _template_file: *mut c_void,
) -> *mut c_void {
    let Some(path) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    create_file_impl(
        &path,
        desired_access,
        creation_disposition,
        flags_and_attributes,
    )
}

pub(super) unsafe extern "win64" fn create_file2(
    file_name: *const u16,
    desired_access: u32,
    _share_mode: u32,
    creation_disposition: u32,
    extended_params: *const CreateFile2ExtendedParameters,
) -> *mut c_void {
    let Some(path) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    let flags = if extended_params.is_null() {
        0
    } else {
        unsafe { (*extended_params).file_attributes | (*extended_params).file_flags }
    };
    create_file_impl(&path, desired_access, creation_disposition, flags)
}

pub(super) unsafe extern "win64" fn read_file(
    handle: *mut c_void,
    buffer: *mut u8,
    bytes_to_read: u32,
    bytes_read: *mut u32,
    overlapped: *mut Overlapped,
) -> i32 {
    if !bytes_read.is_null() {
        unsafe { *bytes_read = 0 };
    }
    if buffer.is_null() && bytes_to_read > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let buf = if bytes_to_read == 0 {
        &mut [][..]
    } else {
        unsafe { std::slice::from_raw_parts_mut(buffer, bytes_to_read as usize) }
    };

    if let Some(fd) = std_fd_for_handle(handle) {
        let rc = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        if rc < 0 {
            set_io_err(&std::io::Error::last_os_error());
            return 0;
        }
        if !bytes_read.is_null() {
            unsafe { *bytes_read = rc as u32 };
        }
        return 1;
    }

    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let mut total = 0usize;
    let mut io_err: Option<std::io::Error> = None;
    let base_off = if !overlapped.is_null() {
        Some(unsafe { (((*overlapped).offset_high as u64) << 32) | ((*overlapped).offset as u64) })
    } else {
        None
    };
    while total < buf.len() {
        let res = if let Some(off) = base_off {
            obj.file.read_at(&mut buf[total..], off + total as u64)
        } else {
            obj.file.read(&mut buf[total..])
        };
        match res {
            Ok(0) => break,
            Ok(n) => {
                total += n;
                if obj.is_pipe {
                    break;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                io_err = Some(e);
                break;
            }
        }
    }
    let signal_ovl = |status: usize, transferred: usize| {
        if !overlapped.is_null() {
            unsafe {
                (*overlapped).internal = status;
                (*overlapped).internal_high = transferred;
                if !(*overlapped).h_event.is_null() {
                    let ev = ((*overlapped).h_event as usize) & !1;
                    if let Some(entry) = handles::get_wait(ev) {
                        let _ = handles::set_event_entry(&entry);
                    }
                }
            }
        }
    };
    if let Some(e) = io_err {
        if total == 0 {
            signal_ovl(0xC000_0001, 0);
            set_io_err(&e);
            return 0;
        }
    }
    if !bytes_read.is_null() {
        unsafe { *bytes_read = total as u32 };
    }
    if total == 0 && bytes_to_read > 0 && !overlapped.is_null() {
        signal_ovl(0xC000_0011, 0);
        set_last_error(ERROR_HANDLE_EOF);
        return 0;
    }
    signal_ovl(0, total);
    1
}

pub(super) unsafe extern "win64" fn write_file(
    handle: *mut c_void,
    buffer: *const u8,
    bytes_to_write: u32,
    bytes_written: *mut u32,
    overlapped: *mut Overlapped,
) -> i32 {
    if !bytes_written.is_null() {
        unsafe { *bytes_written = 0 };
    }
    if buffer.is_null() && bytes_to_write > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let buf = if bytes_to_write == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(buffer, bytes_to_write as usize) }
    };

    if let Some(fd) = std_fd_for_handle(handle) {
        let rc = unsafe { libc::write(fd, buf.as_ptr().cast(), buf.len()) };
        if rc < 0 {
            set_io_err(&std::io::Error::last_os_error());
            return 0;
        }
        if !bytes_written.is_null() {
            unsafe { *bytes_written = rc as u32 };
        }
        return 1;
    }

    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let mut total = 0usize;
    let mut io_err: Option<std::io::Error> = None;
    let base_off = if !overlapped.is_null() {
        Some(unsafe { (((*overlapped).offset_high as u64) << 32) | ((*overlapped).offset as u64) })
    } else {
        None
    };
    while total < buf.len() {
        let res = if let Some(off) = base_off {
            obj.file.write_at(&buf[total..], off + total as u64)
        } else {
            obj.file.write(&buf[total..])
        };
        match res {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                io_err = Some(e);
                break;
            }
        }
    }
    let signal_ovl = |status: usize, transferred: usize| {
        if !overlapped.is_null() {
            unsafe {
                (*overlapped).internal = status;
                (*overlapped).internal_high = transferred;
                if !(*overlapped).h_event.is_null() {
                    let ev = ((*overlapped).h_event as usize) & !1;
                    if let Some(entry) = handles::get_wait(ev) {
                        let _ = handles::set_event_entry(&entry);
                    }
                }
            }
        }
    };
    if let Some(e) = io_err {
        signal_ovl(0xC000_0001, total);
        set_io_err(&e);
        return 0;
    }
    if !bytes_written.is_null() {
        unsafe { *bytes_written = total as u32 };
    }
    signal_ovl(0, total);
    1
}

pub(super) unsafe extern "win64" fn set_file_pointer(
    handle: *mut c_void,
    distance_to_move: i32,
    distance_to_move_high: *mut i32,
    move_method: u32,
) -> u32 {
    let dist = if distance_to_move_high.is_null() {
        distance_to_move as i64
    } else {
        let hi = unsafe { *distance_to_move_high } as i64;
        (hi << 32) | (distance_to_move as u32 as i64)
    };
    let mut new_pos = 0i64;
    let ok = unsafe { set_file_pointer_ex(handle, dist, &mut new_pos, move_method) };
    if ok == 0 {
        return 0xFFFF_FFFF;
    }
    if !distance_to_move_high.is_null() {
        unsafe { *distance_to_move_high = (new_pos >> 32) as i32 };
    }
    set_last_error(ERROR_SUCCESS);
    new_pos as u32
}

pub(super) unsafe extern "win64" fn set_file_pointer_ex(
    handle: *mut c_void,
    distance_to_move: i64,
    new_file_pointer: *mut i64,
    move_method: u32,
) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let seek = match move_method {
        FILE_BEGIN => {
            if distance_to_move < 0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return 0;
            }
            SeekFrom::Start(distance_to_move as u64)
        }
        FILE_CURRENT => SeekFrom::Current(distance_to_move),
        FILE_END => SeekFrom::End(distance_to_move),
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
    };
    let mut obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.seek(seek) {
        Ok(pos) => {
            if !new_file_pointer.is_null() {
                unsafe { *new_file_pointer = pos as i64 };
            }
            1
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn get_file_size(handle: *mut c_void, file_size_high: *mut u32) -> u32 {
    let mut size = 0i64;
    if unsafe { get_file_size_ex(handle, &mut size) } == 0 {
        return 0xFFFF_FFFF;
    }
    if !file_size_high.is_null() {
        unsafe { *file_size_high = ((size as u64) >> 32) as u32 };
    }
    set_last_error(ERROR_SUCCESS);
    size as u32
}

pub(super) unsafe extern "win64" fn get_file_size_ex(handle: *mut c_void, file_size: *mut i64) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.metadata() {
        Ok(meta) => {
            if !file_size.is_null() {
                unsafe { *file_size = meta.len() as i64 };
            }
            1
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn get_file_time(
    handle: *mut c_void,
    creation_time: *mut FileTime,
    last_access_time: *mut FileTime,
    last_write_time: *mut FileTime,
) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.metadata() {
        Ok(meta) => {
            let (ct, at, mt) = meta_times(&meta);
            unsafe {
                if !creation_time.is_null() {
                    *creation_time = ct;
                }
                if !last_access_time.is_null() {
                    *last_access_time = at;
                }
                if !last_write_time.is_null() {
                    *last_write_time = mt;
                }
            }
            1
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn set_file_time(
    handle: *mut c_void,
    _creation_time: *const FileTime,
    last_access_time: *const FileTime,
    last_write_time: *const FileTime,
) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let to_ts = |ptr: *const FileTime| -> libc::timespec {
        if ptr.is_null() {
            return libc::timespec {
                tv_sec: 0,
                tv_nsec: libc::UTIME_OMIT,
            };
        }
        let ft = unsafe { *ptr };
        if ft.low_date_time == 0 && ft.high_date_time == 0 {
            return libc::timespec {
                tv_sec: 0,
                tv_nsec: libc::UTIME_OMIT,
            };
        }
        let (sec, nsec) = filetime_to_unix(ft);
        libc::timespec {
            tv_sec: sec,
            tv_nsec: nsec,
        }
    };
    let times = [to_ts(last_access_time), to_ts(last_write_time)];
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let rc = unsafe { libc::futimens(obj.file.as_raw_fd(), times.as_ptr()) };
    if rc == 0 {
        1
    } else {
        set_io_err(&std::io::Error::last_os_error());
        0
    }
}

pub(super) unsafe extern "win64" fn file_time_to_local_file_time(
    file_time: *const FileTime,
    local_file_time: *mut FileTime,
) -> i32 {
    if file_time.is_null() || local_file_time.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ticks = filetime_to_u64(unsafe { *file_time }) as i128;
    let delta = (local_tz_offset_secs() as i128) * (TICKS_PER_SEC as i128);
    unsafe { *local_file_time = u64_to_filetime((ticks + delta).max(0) as u64) };
    1
}

pub(super) unsafe extern "win64" fn local_file_time_to_file_time(
    local_file_time: *const FileTime,
    file_time: *mut FileTime,
) -> i32 {
    if local_file_time.is_null() || file_time.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ticks = filetime_to_u64(unsafe { *local_file_time }) as i128;
    let delta = (local_tz_offset_secs() as i128) * (TICKS_PER_SEC as i128);
    unsafe { *file_time = u64_to_filetime((ticks - delta).max(0) as u64) };
    1
}

pub(super) unsafe extern "win64" fn get_file_information_by_handle(
    handle: *mut c_void,
    info: *mut ByHandleFileInformation,
) -> i32 {
    if info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.metadata() {
        Ok(meta) => {
            let (ct, at, mt) = meta_times(&meta);
            let size = meta.len();
            let ino = meta.ino();
            unsafe {
                *info = ByHandleFileInformation {
                    file_attributes: meta_to_attributes(&meta, None),
                    creation_time: ct,
                    last_access_time: at,
                    last_write_time: mt,
                    volume_serial_number: meta.dev() as u32,
                    file_size_high: (size >> 32) as u32,
                    file_size_low: size as u32,
                    number_of_links: meta.nlink() as u32,
                    file_index_high: (ino >> 32) as u32,
                    file_index_low: ino as u32,
                };
            }
            1
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn get_file_information_by_handle_ex(
    handle: *mut c_void,
    info_class: u32,
    file_info: *mut u8,
    buffer_size: u32,
) -> i32 {
    if file_info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let meta = match obj.file.metadata() {
        Ok(m) => m,
        Err(e) => {
            set_io_err(&e);
            return 0;
        }
    };
    match info_class {
        0 => {
            // FileBasicInfo: 40 bytes (4x i64 times + u32 attrs + u32 pad).
            if (buffer_size as usize) < 40 {
                set_last_error(ERROR_MORE_DATA);
                return 0;
            }
            let (ct, at, mt) = meta_times(&meta);
            let attrs = meta_to_attributes(&meta, None);
            unsafe {
                let p = file_info as *mut u64;
                *p.add(0) = filetime_to_u64(ct);
                *p.add(1) = filetime_to_u64(at);
                *p.add(2) = filetime_to_u64(mt);
                *p.add(3) = filetime_to_u64(mt);
                *(file_info.add(32) as *mut u32) = attrs;
                *(file_info.add(36) as *mut u32) = 0;
            }
            1
        }
        1 => {
            // FileStandardInfo: 24 bytes (alloc_size, eof, nlink, delete_pending, directory).
            if (buffer_size as usize) < 24 {
                set_last_error(ERROR_MORE_DATA);
                return 0;
            }
            let len = meta.len();
            let alloc = meta.blocks().saturating_mul(512).max(len);
            unsafe {
                let p = file_info as *mut u64;
                *p.add(0) = alloc;
                *p.add(1) = len;
                *(file_info.add(16) as *mut u32) = meta.nlink() as u32;
                *file_info.add(20) = u8::from(obj.delete_on_close);
                *file_info.add(21) = u8::from(meta.is_dir());
                *file_info.add(22) = 0;
                *file_info.add(23) = 0;
            }
            1
        }
        2 => {
            // FileNameInfo: u32 byte length + UTF-16 path.
            let units: Vec<u16> = obj.path.to_string_lossy().encode_utf16().collect();
            let byte_len = units.len() * 2;
            if (buffer_size as usize) < 4 + byte_len {
                set_last_error(ERROR_MORE_DATA);
                return 0;
            }
            unsafe {
                *(file_info as *mut u32) = byte_len as u32;
                std::ptr::copy_nonoverlapping(
                    units.as_ptr(),
                    file_info.add(4) as *mut u16,
                    units.len(),
                );
            }
            1
        }
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            0
        }
    }
}
