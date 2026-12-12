use super::*;

pub(super) unsafe extern "win64" fn format_message_a(
    flags: u32,
    _source: *const c_void,
    message_id: u32,
    _language_id: u32,
    buffer: *mut u8,
    size: u32,
    _arguments: *mut c_void,
) -> u32 {
    if buffer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let msg = format!("Win32 error {message_id}");
    let bytes = msg.as_bytes();
    if (flags & FORMAT_MESSAGE_ALLOCATE_BUFFER) != 0 {
        let alloc = unsafe { libc::malloc(bytes.len() + 1) as *mut u8 };
        if alloc.is_null() {
            return 0;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), alloc, bytes.len());
            *alloc.add(bytes.len()) = 0;
            *(buffer as *mut *mut u8) = alloc;
        }
        return bytes.len() as u32;
    }
    if size == 0 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let n = bytes.len().min(size as usize - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, n);
        *buffer.add(n) = 0;
    }
    n as u32
}

pub(super) unsafe extern "win64" fn format_message_w(
    flags: u32,
    _source: *const c_void,
    message_id: u32,
    _language_id: u32,
    buffer: *mut u16,
    size: u32,
    _arguments: *mut c_void,
) -> u32 {
    if buffer.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let msg = format!("Win32 error {message_id}");
    let units: Vec<u16> = msg.encode_utf16().collect();
    if (flags & FORMAT_MESSAGE_ALLOCATE_BUFFER) != 0 {
        let alloc =
            unsafe { libc::malloc((units.len() + 1) * std::mem::size_of::<u16>()) as *mut u16 };
        if alloc.is_null() {
            return 0;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(units.as_ptr(), alloc, units.len());
            *alloc.add(units.len()) = 0;
            *(buffer as *mut *mut u16) = alloc;
        }
        return units.len() as u32;
    }
    if size == 0 {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    let n = units.len().min(size as usize - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buffer, n);
        *buffer.add(n) = 0;
    }
    n as u32
}

pub(super) unsafe extern "win64" fn encode_pointer(ptr: *mut c_void) -> *mut c_void {
    ((ptr as usize) ^ pointer_cookie()) as *mut c_void
}

pub(super) unsafe extern "win64" fn decode_pointer(ptr: *mut c_void) -> *mut c_void {
    ((ptr as usize) ^ pointer_cookie()) as *mut c_void
}

pub(super) unsafe extern "win64" fn wer_register_file(
    _file: *const u16,
    _reg_file_type: u32,
    _flags: u32,
) -> i32 {
    0
}

pub(super) unsafe extern "win64" fn wer_unregister_file(_file: *const u16) -> i32 {
    0
}

pub(super) unsafe extern "win64" fn wer_register_memory_block(_address: *const c_void, _size: u32) -> i32 {
    0
}

pub(super) unsafe extern "win64" fn wer_unregister_memory_block(_address: *const c_void) -> i32 {
    0
}

pub(super) unsafe extern "win64" fn register_app_state_change_notification(
    _routine: *const c_void,
    _context: *mut c_void,
    registration: *mut *mut c_void,
) -> u32 {
    if !registration.is_null() {
        let id = APP_NOTIFY_SEQ.fetch_add(1, Ordering::Relaxed);
        unsafe { *registration = id as *mut c_void };
    }
    ERROR_SUCCESS
}

pub(super) unsafe extern "win64" fn unregister_app_state_change_notification(_registration: *mut c_void) {}

pub(super) unsafe extern "win64" fn register_app_constrained_change_notification(
    _routine: *const c_void,
    _context: *mut c_void,
    registration: *mut *mut c_void,
) -> u32 {
    if !registration.is_null() {
        let id = APP_NOTIFY_SEQ.fetch_add(1, Ordering::Relaxed);
        unsafe { *registration = id as *mut c_void };
    }
    ERROR_SUCCESS
}

pub(super) unsafe extern "win64" fn unregister_app_constrained_change_notification(
    _registration: *mut c_void,
) {
}

pub(super) unsafe extern "win64" fn app_policy_get_process_termination_method(
    _token: *mut c_void,
    policy: *mut u32,
) -> i32 {
    if !policy.is_null() {
        unsafe { *policy = 0 };
    }
    0
}

pub(super) unsafe extern "win64" fn app_policy_get_thread_initialization_type(
    _token: *mut c_void,
    policy: *mut u32,
) -> i32 {
    if !policy.is_null() {
        unsafe { *policy = 0 };
    }
    0
}

pub(super) unsafe extern "win64" fn app_policy_get_show_developer_diagnostic(
    _token: *mut c_void,
    policy: *mut u32,
) -> i32 {
    if !policy.is_null() {
        unsafe { *policy = 0 };
    }
    0
}

pub(super) unsafe extern "win64" fn app_policy_get_windowing_model(
    _token: *mut c_void,
    policy: *mut u32,
) -> i32 {
    if !policy.is_null() {
        unsafe { *policy = 1 };
    }
    0
}

pub(super) unsafe extern "win64" fn get_system_directory_w(buffer: *mut u16, size: u32) -> u32 {
    let s = "/usr/lib";
    if buffer.is_null() || (size as usize) <= s.len() {
        return (s.len() + 1) as u32;
    }
    write_utf16_str(buffer, size as usize, s) as u32
}

pub(super) unsafe extern "win64" fn get_system_directory_a(buffer: *mut u8, size: u32) -> u32 {
    let s = b"/usr/lib";
    if buffer.is_null() || (size as usize) <= s.len() {
        return (s.len() + 1) as u32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), buffer, s.len());
        *buffer.add(s.len()) = 0;
    }
    s.len() as u32
}

pub(super) unsafe extern "win64" fn get_version_ex_w(info: *mut OsVersionInfoW) -> i32 {
    if info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        (*info).major_version = 10;
        (*info).minor_version = 0;
        (*info).build_number = 22621;
        (*info).platform_id = 2;
        (*info).csd_version[0] = 0;
    }
    1
}

pub(super) unsafe extern "win64" fn get_version_ex_a(info: *mut OsVersionInfoA) -> i32 {
    if info.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe {
        (*info).major_version = 10;
        (*info).minor_version = 0;
        (*info).build_number = 22621;
        (*info).platform_id = 2;
        (*info).csd_version[0] = 0;
    }
    1
}
