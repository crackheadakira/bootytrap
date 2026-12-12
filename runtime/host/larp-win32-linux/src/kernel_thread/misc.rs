use super::*;

pub(super) unsafe extern "win64" fn set_thread_ideal_processor(
    _thread: *mut c_void,
    ideal_processor: u32,
) -> u32 {
    ideal_processor
}

pub(super) unsafe extern "win64" fn set_thread_ideal_processor_ex(
    _thread: *mut c_void,
    ideal_processor: *const ProcessorNumber,
    previous_ideal_processor: *mut ProcessorNumber,
) -> i32 {
    if ideal_processor.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if !previous_ideal_processor.is_null() {
        unsafe { *previous_ideal_processor = *ideal_processor };
    }
    1
}

pub(super) unsafe extern "win64" fn set_thread_description(
    thread: *mut c_void,
    description: *const u16,
) -> i32 {
    let Some(tid) = tid_for_thread_handle(thread) else {
        return -2147024890i32;
    };
    let name = unsafe { utf16_to_string(description) }.unwrap_or_default();
    if let Ok(mut map) = THREAD_NAMES.lock() {
        map.insert(tid, name.clone());
    }
    if thread as usize == CURRENT_THREAD_HANDLE || tid == current_tid() {
        let end = name.floor_char_boundary(15);
        if let Ok(c) = CString::new(&name[..end]) {
            unsafe { libc::pthread_setname_np(libc::pthread_self(), c.as_ptr()) };
        }
    }
    0
}

pub(super) unsafe extern "win64" fn get_thread_description(
    thread: *mut c_void,
    description: *mut *mut u16,
) -> i32 {
    if description.is_null() {
        return -2147024809i32;
    }
    let Some(tid) = tid_for_thread_handle(thread) else {
        return -2147024890i32;
    };
    let name = THREAD_NAMES
        .lock()
        .ok()
        .and_then(|map| map.get(&tid).cloned())
        .unwrap_or_default();
    let units: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
    let buf = unsafe {
        crate::kernel_mem::LocalAlloc(0, units.len() * std::mem::size_of::<u16>()) as *mut u16
    };
    if buf.is_null() {
        return -2147024882i32;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), buf, units.len());
        *description = buf;
    }
    0
}

pub(super) unsafe extern "win64" fn get_current_thread_stack_limits(
    low_limit: *mut usize,
    high_limit: *mut usize,
) {
    let (low, high) = match current_teb() {
        Some(teb) if !teb.is_null() => unsafe { ((*teb).stack_limit, (*teb).stack_base) },
        _ => (0, 0),
    };
    unsafe {
        if !low_limit.is_null() {
            *low_limit = low;
        }
        if !high_limit.is_null() {
            *high_limit = high;
        }
    }
}

pub(super) unsafe extern "win64" fn get_startup_info_w(startup_info: *mut StartupInfoW) {
    if startup_info.is_null() {
        return;
    }
    unsafe {
        std::ptr::write_bytes(startup_info, 0, 1);
        (*startup_info).cb = std::mem::size_of::<StartupInfoW>() as u32;
    }
}

pub(super) unsafe extern "win64" fn get_startup_info_a(startup_info: *mut StartupInfoA) {
    if startup_info.is_null() {
        return;
    }
    unsafe {
        std::ptr::write_bytes(startup_info, 0, 1);
        (*startup_info).cb = std::mem::size_of::<StartupInfoA>() as u32;
    }
}

pub(super) unsafe extern "win64" fn get_current_processor_number() -> u32 {
    let cpu = unsafe { libc::sched_getcpu() };
    if cpu < 0 { 0 } else { cpu as u32 }
}

pub(super) unsafe extern "win64" fn get_current_processor_number_ex(proc_number: *mut ProcessorNumber) {
    if proc_number.is_null() {
        return;
    }
    let cpu = unsafe { libc::sched_getcpu() };
    unsafe {
        *proc_number = ProcessorNumber {
            group: 0,
            number: if cpu < 0 { 0 } else { cpu as u8 },
            reserved: 0,
        };
    }
}

pub(crate) unsafe extern "win64" fn is_processor_feature_present(feature: u32) -> i32 {
    let supported = match feature {
        2 | 3 | 6 | 8 | 10 | 12 | 14 | 17 | 23 | 32 => true,
        13 => std::is_x86_feature_detected!("sse3"),
        36 => std::is_x86_feature_detected!("ssse3"),
        37 => std::is_x86_feature_detected!("sse4.1"),
        38 => std::is_x86_feature_detected!("sse4.2"),
        39 => std::is_x86_feature_detected!("avx"),
        40 => std::is_x86_feature_detected!("avx2"),
        41 => std::is_x86_feature_detected!("avx512f"),
        _ => false,
    };
    i32::from(supported)
}

pub(super) unsafe extern "win64" fn switch_to_thread() -> i32 {
    std::thread::yield_now();
    1
}

pub(super) unsafe extern "win64" fn win_tls_alloc() -> u32 {
    tls_alloc()
}

pub(super) unsafe extern "win64" fn win_tls_free(index: u32) -> i32 {
    i32::from(tls_free(index))
}

pub(super) unsafe extern "win64" fn win_tls_get_value(index: u32) -> *mut c_void {
    set_last_error(ERROR_SUCCESS);
    tls_get_value(index)
}

pub(super) unsafe extern "win64" fn win_tls_set_value(index: u32, val: *mut c_void) -> i32 {
    i32::from(tls_set_value(index, val))
}

pub(crate) unsafe extern "win64" fn win_fls_alloc(
    callback: Option<unsafe extern "win64" fn(*mut c_void)>,
) -> u32 {
    fls_alloc(callback)
}

pub(crate) unsafe extern "win64" fn win_fls_free(index: u32) -> i32 {
    i32::from(fls_free(index))
}

pub(crate) unsafe extern "win64" fn win_fls_get_value(index: u32) -> *mut c_void {
    set_last_error(ERROR_SUCCESS);
    fls_get_value(index)
}

pub(crate) unsafe extern "win64" fn win_fls_set_value(index: u32, val: *mut c_void) -> i32 {
    i32::from(fls_set_value(index, val))
}
