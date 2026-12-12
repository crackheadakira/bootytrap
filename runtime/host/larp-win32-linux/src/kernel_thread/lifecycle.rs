use super::*;

pub(crate) fn spawn_win32_thread(
    stack_size: usize,
    entry: Win64StartRoutine,
    parameter: *mut c_void,
    suspended: bool,
    thread_id: *mut u32,
) -> Option<usize> {
    let obj = spawn_win64_thread(entry, parameter, stack_size, suspended, None).ok()?;
    let tid = obj.tid.load(Ordering::Acquire);
    if !thread_id.is_null() {
        unsafe { *thread_id = tid };
    }
    if let Ok(mut reg) = THREAD_REGISTRY.lock() {
        reg.insert(tid, Arc::downgrade(&obj));
    }
    Some(handles::insert_thread_wait(obj))
}

pub(super) unsafe extern "win64" fn create_thread(
    _security_attributes: *const c_void,
    stack_size: usize,
    start_address: Option<Win64StartRoutine>,
    parameter: *mut c_void,
    creation_flags: u32,
    thread_id: *mut u32,
) -> *mut c_void {
    let Some(entry) = start_address else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let suspended = (creation_flags & CREATE_SUSPENDED) != 0;
    match spawn_win32_thread(stack_size, entry, parameter, suspended, thread_id) {
        Some(h) => h as *mut c_void,
        None => {
            set_last_error(ERROR_ACCESS_DENIED);
            std::ptr::null_mut()
        }
    }
}

pub(super) unsafe extern "win64" fn get_current_thread() -> *mut c_void {
    CURRENT_THREAD_HANDLE as *mut c_void
}

pub(super) unsafe extern "win64" fn get_current_process() -> *mut c_void {
    CURRENT_PROCESS_HANDLE as *mut c_void
}

pub(super) unsafe extern "win64" fn get_current_thread_id() -> u32 {
    current_tid()
}

pub(super) unsafe extern "win64" fn get_current_process_id() -> u32 {
    unsafe { libc::getpid() as u32 }
}

pub(super) unsafe extern "win64" fn get_process_id(process: *mut c_void) -> u32 {
    if process as usize == CURRENT_PROCESS_HANDLE {
        unsafe { libc::getpid() as u32 }
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

pub(super) unsafe extern "win64" fn get_thread_id(thread: *mut c_void) -> u32 {
    if let Some(tid) = tid_for_thread_handle(thread) {
        tid
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

pub(super) unsafe extern "win64" fn open_thread(
    _desired_access: u32,
    _inherit_handle: i32,
    thread_id: u32,
) -> *mut c_void {
    if thread_id == current_tid() {
        return CURRENT_THREAD_HANDLE as *mut c_void;
    }
    let found = THREAD_REGISTRY
        .lock()
        .ok()
        .and_then(|reg| reg.get(&thread_id).and_then(Weak::upgrade));
    if let Some(obj) = found {
        handles::insert_thread_wait(obj) as *mut c_void
    } else {
        set_last_error(ERROR_INVALID_PARAMETER);
        std::ptr::null_mut()
    }
}

pub(super) unsafe extern "win64" fn resume_thread(thread: *mut c_void) -> u32 {
    if thread as usize == CURRENT_THREAD_HANDLE {
        return 0;
    }
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return u32::MAX;
    };
    obj.resume()
}

pub(super) unsafe extern "win64" fn suspend_thread(thread: *mut c_void) -> u32 {
    if thread as usize == CURRENT_THREAD_HANDLE {
        return 0;
    }
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return u32::MAX;
    };
    obj.suspend()
}

pub(super) unsafe extern "win64" fn get_exit_code_thread(thread: *mut c_void, exit_code: *mut u32) -> i32 {
    if exit_code.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if thread as usize == CURRENT_THREAD_HANDLE {
        unsafe { *exit_code = STILL_ACTIVE };
        return 1;
    }
    let Some(obj) = thread_object_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let code = if obj.exited.load(Ordering::Acquire) {
        obj.exit_code.load(Ordering::Acquire)
    } else {
        STILL_ACTIVE
    };
    unsafe { *exit_code = code };
    1
}

pub(super) unsafe extern "win64" fn get_exit_code_process(process: *mut c_void, exit_code: *mut u32) -> i32 {
    if exit_code.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    if process as usize == CURRENT_PROCESS_HANDLE {
        unsafe { *exit_code = STILL_ACTIVE };
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

pub(super) unsafe extern "win64" fn terminate_thread(thread: *mut c_void, exit_code: u32) -> i32 {
    if thread as usize == CURRENT_THREAD_HANDLE {
        unsafe { exit_thread(exit_code) };
    }
    set_last_error(ERROR_ACCESS_DENIED);
    0
}

pub(super) unsafe extern "win64" fn exit_thread(exit_code: u32) -> ! {
    larp_loader::linux::threads::finish_current_thread(exit_code);
    unsafe { libc::pthread_exit((exit_code as usize) as *mut c_void) }
}

pub(super) unsafe extern "win64" fn exit_process(exit_code: u32) -> ! {
    unsafe { libc::_exit(exit_code as i32) }
}

pub(super) unsafe extern "win64" fn terminate_process(process: *mut c_void, exit_code: u32) -> i32 {
    if process as usize == CURRENT_PROCESS_HANDLE {
        unsafe { libc::_exit(exit_code as i32) }
    }
    set_last_error(ERROR_INVALID_HANDLE);
    0
}

pub(super) unsafe extern "win64" fn set_thread_priority(thread: *mut c_void, priority: i32) -> i32 {
    let Some(tid) = tid_for_thread_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if let Ok(mut map) = THREAD_PRIORITIES.lock() {
        map.insert(tid, priority);
    }
    // Map Win32 thread priority (-15..+15) to Linux nice value best-effort.
    let nice = match priority {
        ..=-15 => 19,
        -14..=-2 => 10,
        -1 => 5,
        0 => 0,
        1 => -2,
        2 => -5,
        3.. => -10,
    };
    let _ = unsafe { libc::setpriority(libc::PRIO_PROCESS, tid as libc::id_t, nice) };
    1
}

pub(super) unsafe extern "win64" fn get_thread_priority(thread: *mut c_void) -> i32 {
    let Some(tid) = tid_for_thread_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0x7FFF_FFFF;
    };
    THREAD_PRIORITIES
        .lock()
        .ok()
        .and_then(|map| map.get(&tid).copied())
        .unwrap_or(0)
}

pub(super) unsafe extern "win64" fn set_process_priority_boost(
    _process: *mut c_void,
    _disable_boost: i32,
) -> i32 {
    1
}
