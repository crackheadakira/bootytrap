use super::*;

pub(super) unsafe extern "win64" fn get_file_attributes_w(file_name: *const u16) -> u32 {
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::metadata(&path) {
        Ok(meta) => meta_to_attributes(&meta, path.file_name().and_then(|n| n.to_str())),
        Err(e) => {
            set_io_err(&e);
            INVALID_FILE_ATTRIBUTES
        }
    }
}

pub(super) unsafe extern "win64" fn get_file_attributes_a(file_name: *const c_char) -> u32 {
    let Some(raw) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_FILE_ATTRIBUTES;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::metadata(&path) {
        Ok(meta) => meta_to_attributes(&meta, path.file_name().and_then(|n| n.to_str())),
        Err(e) => {
            set_io_err(&e);
            INVALID_FILE_ATTRIBUTES
        }
    }
}

pub(super) unsafe extern "win64" fn get_file_attributes_ex_w(
    file_name: *const u16,
    info_level: i32,
    file_info: *mut Win32FileAttributeData,
) -> i32 {
    if info_level != 0 || file_info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::metadata(&path) {
        Ok(meta) => {
            let (ct, at, mt) = meta_times(&meta);
            let size = if meta.is_dir() { 0 } else { meta.len() };
            unsafe {
                *file_info = Win32FileAttributeData {
                    file_attributes: meta_to_attributes(
                        &meta,
                        path.file_name().and_then(|n| n.to_str()),
                    ),
                    creation_time: ct,
                    last_access_time: at,
                    last_write_time: mt,
                    file_size_high: (size >> 32) as u32,
                    file_size_low: size as u32,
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

pub(super) unsafe extern "win64" fn set_file_attributes_w(file_name: *const u16, attributes: u32) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::metadata(&path) {
        Ok(meta) => {
            let mut perms = meta.permissions();
            perms.set_readonly((attributes & FILE_ATTRIBUTE_READONLY) != 0);
            match std::fs::set_permissions(&path, perms) {
                Ok(()) => 1,
                Err(e) => {
                    set_io_err(&e);
                    0
                }
            }
        }
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn find_first_file_w(
    file_name: *const u16,
    find_data: *mut Win32FindDataW,
) -> *mut c_void {
    if find_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    }
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    match find_first_impl(&raw) {
        Ok(mut state) => {
            fill_find_data_w(&state.entries[0], unsafe { &mut *find_data });
            state.index = 1;
            handles::insert_custom(Arc::new(Mutex::new(state))) as *mut c_void
        }
        Err(code) => {
            set_last_error(code);
            INVALID_HANDLE_VALUE as *mut c_void
        }
    }
}

pub(super) unsafe extern "win64" fn find_first_file_ex_w(
    file_name: *const u16,
    _info_level: i32,
    find_data: *mut Win32FindDataW,
    _search_op: i32,
    _search_filter: *mut c_void,
    _additional_flags: u32,
) -> *mut c_void {
    unsafe { find_first_file_w(file_name, find_data) }
}

pub(super) unsafe extern "win64" fn find_first_file_a(
    file_name: *const c_char,
    find_data: *mut Win32FindDataA,
) -> *mut c_void {
    if find_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    }
    let Some(raw) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return INVALID_HANDLE_VALUE as *mut c_void;
    };
    match find_first_impl(&raw) {
        Ok(mut state) => {
            fill_find_data_a(&state.entries[0], unsafe { &mut *find_data });
            state.index = 1;
            handles::insert_custom(Arc::new(Mutex::new(state))) as *mut c_void
        }
        Err(code) => {
            set_last_error(code);
            INVALID_HANDLE_VALUE as *mut c_void
        }
    }
}

pub(super) unsafe extern "win64" fn find_next_file_w(
    handle: *mut c_void,
    find_data: *mut Win32FindDataW,
) -> i32 {
    if find_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(arc) = handles::get_custom::<Mutex<FindState>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
    if state.index >= state.entries.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let idx = state.index;
    fill_find_data_w(&state.entries[idx], unsafe { &mut *find_data });
    state.index += 1;
    1
}

pub(super) unsafe extern "win64" fn find_next_file_a(
    handle: *mut c_void,
    find_data: *mut Win32FindDataA,
) -> i32 {
    if find_data.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(arc) = handles::get_custom::<Mutex<FindState>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut state = arc.lock().unwrap_or_else(|e| e.into_inner());
    if state.index >= state.entries.len() {
        set_last_error(ERROR_NO_MORE_FILES);
        return 0;
    }
    let idx = state.index;
    fill_find_data_a(&state.entries[idx], unsafe { &mut *find_data });
    state.index += 1;
    1
}

pub(super) unsafe extern "win64" fn find_close(handle: *mut c_void) -> i32 {
    if handles::close(handle as usize) {
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

pub(super) unsafe extern "win64" fn create_directory_w(
    path_name: *const u16,
    _security: *const c_void,
) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, false);
    match std::fs::create_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn create_directory_a(
    path_name: *const c_char,
    _security: *const c_void,
) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, false);
    match std::fs::create_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn remove_directory_w(path_name: *const u16) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::remove_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn remove_directory_a(path_name: *const c_char) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::remove_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn delete_file_w(file_name: *const u16) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::remove_file(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn delete_file_a(file_name: *const c_char) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::fs::remove_file(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) fn move_file_impl(src_raw: &str, dst_raw: &str, flags: u32) -> i32 {
    let src = resolve_path_for_open(src_raw, true);
    let dst = resolve_path_for_open(dst_raw, false);
    if (flags & MOVEFILE_REPLACE_EXISTING) == 0 && dst.exists() {
        set_last_error(ERROR_FILE_EXISTS);
        return 0;
    }
    match std::fs::rename(&src, &dst) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn move_file_ex_w(
    existing: *const u16,
    new_name: *const u16,
    flags: u32,
) -> i32 {
    let (Some(src), Some(dst)) = (unsafe { utf16_to_string(existing) }, unsafe {
        utf16_to_string(new_name)
    }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    move_file_impl(&src, &dst, flags)
}

pub(super) unsafe extern "win64" fn move_file_w(existing: *const u16, new_name: *const u16) -> i32 {
    unsafe { move_file_ex_w(existing, new_name, 0) }
}

pub(super) unsafe extern "win64" fn move_file_ex_a(
    existing: *const c_char,
    new_name: *const c_char,
    flags: u32,
) -> i32 {
    let (Some(src), Some(dst)) = (unsafe { cstr_to_string(existing) }, unsafe {
        cstr_to_string(new_name)
    }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    move_file_impl(&src, &dst, flags)
}

pub(super) unsafe extern "win64" fn flush_file_buffers(handle: *mut c_void) -> i32 {
    if std_fd_for_handle(handle).is_some() {
        return 1;
    }
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    match obj.file.sync_all() {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn set_end_of_file(handle: *mut c_void) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let pos = match obj.file.stream_position() {
        Ok(p) => p,
        Err(e) => {
            set_io_err(&e);
            return 0;
        }
    };
    match obj.file.set_len(pos) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) fn statvfs_path(path: &Path) -> Result<libc::statvfs, u32> {
    let cpath =
        CString::new(path.to_string_lossy().as_bytes()).map_err(|_| ERROR_INVALID_PARAMETER)?;
    let mut sv: libc::statvfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut sv) };
    if rc == 0 {
        Ok(sv)
    } else {
        Err(io_err_to_win32(&std::io::Error::last_os_error()))
    }
}

pub(super) unsafe extern "win64" fn get_disk_free_space_ex_w(
    dir_name: *const u16,
    free_bytes_available: *mut u64,
    total_bytes: *mut u64,
    total_free_bytes: *mut u64,
) -> i32 {
    let path = match unsafe { utf16_to_string(dir_name) } {
        Some(raw) if !raw.is_empty() => resolve_path_for_open(&raw, true),
        _ => PathBuf::from("."),
    };
    let sv = match statvfs_path(&path) {
        Ok(s) => s,
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    let frsize = if sv.f_frsize > 0 {
        sv.f_frsize
    } else {
        sv.f_bsize
    };
    unsafe {
        if !free_bytes_available.is_null() {
            *free_bytes_available = sv.f_bavail.saturating_mul(frsize);
        }
        if !total_bytes.is_null() {
            *total_bytes = sv.f_blocks.saturating_mul(frsize);
        }
        if !total_free_bytes.is_null() {
            *total_free_bytes = sv.f_bfree.saturating_mul(frsize);
        }
    }
    1
}

pub(super) unsafe extern "win64" fn get_disk_free_space_w(
    root_path: *const u16,
    sectors_per_cluster: *mut u32,
    bytes_per_sector: *mut u32,
    free_clusters: *mut u32,
    total_clusters: *mut u32,
) -> i32 {
    let path = match unsafe { utf16_to_string(root_path) } {
        Some(raw) if !raw.is_empty() => resolve_path_for_open(&raw, true),
        _ => PathBuf::from("."),
    };
    let sv = match statvfs_path(&path) {
        Ok(s) => s,
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    let frsize = if sv.f_frsize > 0 {
        sv.f_frsize
    } else {
        sv.f_bsize
    }
    .max(512);
    let spc = (frsize / 512).clamp(1, u32::MAX as u64) as u32;
    unsafe {
        if !sectors_per_cluster.is_null() {
            *sectors_per_cluster = spc;
        }
        if !bytes_per_sector.is_null() {
            *bytes_per_sector = 512;
        }
        if !free_clusters.is_null() {
            *free_clusters = sv.f_bavail.min(u32::MAX as u64) as u32;
        }
        if !total_clusters.is_null() {
            *total_clusters = sv.f_blocks.min(u32::MAX as u64) as u32;
        }
    }
    1
}
