use super::*;

fn build_cmdline_string() -> String {
    let mut out = String::new();
    for (i, arg) in std::env::args().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        if arg.contains(' ') || arg.is_empty() {
            out.push('"');
            out.push_str(&arg);
            out.push('"');
        } else {
            out.push_str(&arg);
        }
    }
    out
}

pub(super) unsafe extern "win64" fn get_command_line_a() -> *const c_char {
    static CMDLINE_A: OnceLock<CString> = OnceLock::new();
    CMDLINE_A
        .get_or_init(|| {
            CString::new(build_cmdline_string()).unwrap_or_else(|_| CString::new("").unwrap())
        })
        .as_ptr()
}

pub(super) unsafe extern "win64" fn get_command_line_w() -> *const u16 {
    static CMDLINE_W: OnceLock<Vec<u16>> = OnceLock::new();
    CMDLINE_W
        .get_or_init(|| {
            build_cmdline_string()
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect()
        })
        .as_ptr()
}

pub(super) unsafe extern "win64" fn get_environment_variable_w(
    name: *const u16,
    buffer: *mut u16,
    size: u32,
) -> u32 {
    let Some(key) = (unsafe { utf16_to_string(name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Ok(val) = std::env::var(&key) else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let units: Vec<u16> = val.encode_utf16().collect();
    if buffer.is_null() || (size as usize) <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        *buffer.add(units.len()) = 0;
    }
    units.len() as u32
}

pub(super) unsafe extern "win64" fn get_environment_variable_a(
    name: *const c_char,
    buffer: *mut u8,
    size: u32,
) -> u32 {
    let Some(key) = (unsafe { cstr_to_string(name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let Ok(val) = std::env::var(&key) else {
        set_last_error(ERROR_ENVVAR_NOT_FOUND);
        return 0;
    };
    let bytes = val.as_bytes();
    if buffer.is_null() || (size as usize) <= bytes.len() {
        return (bytes.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        *buffer.add(bytes.len()) = 0;
    }
    bytes.len() as u32
}

pub(super) unsafe extern "win64" fn set_environment_variable_w(name: *const u16, value: *const u16) -> i32 {
    let Some(key) = (unsafe { utf16_to_string(name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if value.is_null() {
        unsafe { std::env::remove_var(&key) };
    } else if let Some(val) = unsafe { utf16_to_string(value) } {
        unsafe { std::env::set_var(&key, &val) };
    }
    1
}

pub(super) unsafe extern "win64" fn set_environment_variable_a(
    name: *const c_char,
    value: *const c_char,
) -> i32 {
    let Some(key) = (unsafe { cstr_to_string(name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if value.is_null() {
        unsafe { std::env::remove_var(&key) };
    } else if let Some(val) = unsafe { cstr_to_string(value) } {
        unsafe { std::env::set_var(&key, &val) };
    }
    1
}

pub(super) unsafe extern "win64" fn get_environment_strings_w() -> *mut u16 {
    let mut units = Vec::new();
    for (k, v) in std::env::vars() {
        units.extend(k.encode_utf16());
        units.push(b'=' as u16);
        units.extend(v.encode_utf16());
        units.push(0);
    }
    units.push(0);
    let ptr = unsafe { libc::malloc(units.len() * std::mem::size_of::<u16>()) as *mut u16 };
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), ptr, units.len()) };
    ptr
}

pub(super) unsafe extern "win64" fn free_environment_strings_w(env: *mut u16) -> i32 {
    if !env.is_null() {
        unsafe { libc::free(env.cast()) };
    }
    1
}

pub(super) unsafe extern "win64" fn get_current_directory_w(buffer_length: u32, buffer: *mut u16) -> u32 {
    let Ok(dir) = std::env::current_dir() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let units: Vec<u16> = dir.to_string_lossy().encode_utf16().collect();
    if buffer.is_null() || (buffer_length as usize) <= units.len() {
        return (units.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, units.len());
        *buffer.add(units.len()) = 0;
    }
    units.len() as u32
}

pub(super) unsafe extern "win64" fn get_current_directory_a(buffer_length: u32, buffer: *mut u8) -> u32 {
    let Ok(dir) = std::env::current_dir() else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        return 0;
    };
    let s = dir.to_string_lossy();
    let bytes = s.as_bytes();
    if buffer.is_null() || (buffer_length as usize) <= bytes.len() {
        return (bytes.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len());
        *buffer.add(bytes.len()) = 0;
    }
    bytes.len() as u32
}

pub(super) unsafe extern "win64" fn set_current_directory_w(path_name: *const u16) -> i32 {
    let Some(raw) = (unsafe { utf16_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let norm = raw.replace('\\', "/");
    match std::env::set_current_dir(&norm) {
        Ok(()) => 1,
        Err(_) => {
            set_last_error(ERROR_FILE_NOT_FOUND);
            0
        }
    }
}

pub(super) unsafe extern "win64" fn set_current_directory_a(path_name: *const c_char) -> i32 {
    let Some(raw) = (unsafe { cstr_to_string(path_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let norm = raw.replace('\\', "/");
    match std::env::set_current_dir(&norm) {
        Ok(()) => 1,
        Err(_) => {
            set_last_error(ERROR_FILE_NOT_FOUND);
            0
        }
    }
}
