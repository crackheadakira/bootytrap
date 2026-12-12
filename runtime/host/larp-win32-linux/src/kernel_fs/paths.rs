use super::*;

pub(super) unsafe extern "win64" fn set_current_directory_w(path_name: *const u16) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::env::set_current_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn set_current_directory_a(path_name: *const c_char) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let path = resolve_path_for_open(&raw, true);
    match std::env::set_current_dir(&path) {
        Ok(()) => 1,
        Err(e) => {
            set_io_err(&e);
            0
        }
    }
}

pub(super) fn full_path_string(raw: &str) -> Result<String, u32> {
    let norm = normalize_raw_path(raw);
    let abs = if norm.is_absolute() {
        norm
    } else {
        std::env::current_dir()
            .map_err(|e| io_err_to_win32(&e))?
            .join(norm)
    };
    let mut clean = PathBuf::new();
    for c in abs.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                clean.pop();
            }
            other => clean.push(other.as_os_str()),
        }
    }
    Ok(clean.to_string_lossy().into_owned())
}

pub(super) unsafe extern "win64" fn get_full_path_name_w(
    file_name: *const u16,
    buffer_length: u32,
    buffer: *mut u16,
    file_part: *mut *mut u16,
) -> u32 {
    let Some(raw) = (unsafe { utf16_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let full = match full_path_string(&raw) {
        Ok(s) => s,
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    let units: Vec<u16> = full.encode_utf16().collect();
    if buffer.is_null() || (buffer_length as usize) <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        *buffer.add(units.len()) = 0;
        if !file_part.is_null() {
            if let Some(pos) = units.iter().rposition(|&c| c == b'/' as u16) {
                if pos + 1 < units.len() {
                    *file_part = buffer.add(pos + 1);
                } else {
                    *file_part = std::ptr::null_mut();
                }
            } else {
                *file_part = buffer;
            }
        }
    }
    units.len() as u32
}

pub(super) unsafe extern "win64" fn get_full_path_name_a(
    file_name: *const c_char,
    buffer_length: u32,
    buffer: *mut u8,
    file_part: *mut *mut u8,
) -> u32 {
    let Some(raw) = (unsafe { cstr_to_string(file_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let full = match full_path_string(&raw) {
        Ok(s) => s,
        Err(code) => {
            set_last_error(code);
            return 0;
        }
    };
    let bytes = full.as_bytes();
    if buffer.is_null() || (buffer_length as usize) <= bytes.len() {
        return (bytes.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        *buffer.add(bytes.len()) = 0;
        if !file_part.is_null() {
            if let Some(pos) = bytes.iter().rposition(|&b| b == b'/') {
                if pos + 1 < bytes.len() {
                    *file_part = buffer.add(pos + 1);
                } else {
                    *file_part = std::ptr::null_mut();
                }
            } else {
                *file_part = buffer;
            }
        }
    }
    bytes.len() as u32
}

pub(super) unsafe extern "win64" fn get_final_path_name_by_handle_w(
    handle: *mut c_void,
    file_path: *mut u16,
    cch_file_path: u32,
    _flags: u32,
) -> u32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::fs::canonicalize(&obj.path).unwrap_or_else(|_| obj.path.clone());
    let units: Vec<u16> = path.to_string_lossy().encode_utf16().collect();
    if file_path.is_null() || (cch_file_path as usize) <= units.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), file_path, units.len());
        *file_path.add(units.len()) = 0;
    }
    units.len() as u32
}

pub(super) unsafe extern "win64" fn get_temp_path_w(buffer_length: u32, buffer: *mut u16) -> u32 {
    let mut tmp = std::env::temp_dir().to_string_lossy().into_owned();
    if !tmp.ends_with('/') {
        tmp.push('/');
    }
    let units: Vec<u16> = tmp.encode_utf16().collect();
    if buffer.is_null() || (buffer_length as usize) <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        *buffer.add(units.len()) = 0;
    }
    units.len() as u32
}

pub(super) unsafe extern "win64" fn get_temp_path_a(buffer_length: u32, buffer: *mut u8) -> u32 {
    let mut tmp = std::env::temp_dir().to_string_lossy().into_owned();
    if !tmp.ends_with('/') {
        tmp.push('/');
    }
    let bytes = tmp.as_bytes();
    if buffer.is_null() || (buffer_length as usize) <= bytes.len() {
        return (bytes.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        *buffer.add(bytes.len()) = 0;
    }
    bytes.len() as u32
}
