use super::*;

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateEventW(
    _sa: *const c_void,
    manual_reset: i32,
    initial_state: i32,
    name: *const u16,
) -> usize {
    create_named_or_anon(read_wide_name(name), || WaitKind::Event {
        manual_reset: manual_reset != 0,
        signaled: AtomicBool::new(initial_state != 0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateEventA(
    _sa: *const c_void,
    manual_reset: i32,
    initial_state: i32,
    name: *const i8,
) -> usize {
    create_named_or_anon(read_ansi_name(name), || WaitKind::Event {
        manual_reset: manual_reset != 0,
        signaled: AtomicBool::new(initial_state != 0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateEventExW(
    _sa: *const c_void,
    name: *const u16,
    flags: u32,
    _desired_access: u32,
) -> usize {
    create_named_or_anon(read_wide_name(name), || WaitKind::Event {
        manual_reset: (flags & CREATE_EVENT_MANUAL_RESET) != 0,
        signaled: AtomicBool::new((flags & CREATE_EVENT_INITIAL_SET) != 0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateEventExA(
    _sa: *const c_void,
    name: *const i8,
    flags: u32,
    _desired_access: u32,
) -> usize {
    create_named_or_anon(read_ansi_name(name), || WaitKind::Event {
        manual_reset: (flags & CREATE_EVENT_MANUAL_RESET) != 0,
        signaled: AtomicBool::new((flags & CREATE_EVENT_INITIAL_SET) != 0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenEventW(
    _desired_access: u32,
    _inherit: i32,
    name: *const u16,
) -> usize {
    open_named(read_wide_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenEventA(
    _desired_access: u32,
    _inherit: i32,
    name: *const i8,
) -> usize {
    open_named(read_ansi_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SetEvent(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if !handles::set_event_entry(&entry) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ResetEvent(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if !handles::reset_event_entry(&entry) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn PulseEvent(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if !handles::pulse_event_entry(&entry) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateMutexW(
    _sa: *const c_void,
    initial_owner: i32,
    name: *const u16,
) -> usize {
    let owner = if initial_owner != 0 { current_tid() } else { 0 };
    let rec = u32::from(initial_owner != 0);
    create_named_or_anon(read_wide_name(name), || WaitKind::Mutex {
        owner_tid: AtomicU32::new(owner),
        recursion: AtomicU32::new(rec),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateMutexA(
    _sa: *const c_void,
    initial_owner: i32,
    name: *const i8,
) -> usize {
    let owner = if initial_owner != 0 { current_tid() } else { 0 };
    let rec = u32::from(initial_owner != 0);
    create_named_or_anon(read_ansi_name(name), || WaitKind::Mutex {
        owner_tid: AtomicU32::new(owner),
        recursion: AtomicU32::new(rec),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateMutexExW(
    _sa: *const c_void,
    name: *const u16,
    flags: u32,
    _desired_access: u32,
) -> usize {
    let owned = (flags & CREATE_MUTEX_INITIAL_OWNER) != 0;
    let owner = if owned { current_tid() } else { 0 };
    let rec = u32::from(owned);
    create_named_or_anon(read_wide_name(name), || WaitKind::Mutex {
        owner_tid: AtomicU32::new(owner),
        recursion: AtomicU32::new(rec),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateMutexExA(
    _sa: *const c_void,
    name: *const i8,
    flags: u32,
    _desired_access: u32,
) -> usize {
    let owned = (flags & CREATE_MUTEX_INITIAL_OWNER) != 0;
    let owner = if owned { current_tid() } else { 0 };
    let rec = u32::from(owned);
    create_named_or_anon(read_ansi_name(name), || WaitKind::Mutex {
        owner_tid: AtomicU32::new(owner),
        recursion: AtomicU32::new(rec),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenMutexW(
    _desired_access: u32,
    _inherit: i32,
    name: *const u16,
) -> usize {
    open_named(read_wide_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenMutexA(
    _desired_access: u32,
    _inherit: i32,
    name: *const i8,
) -> usize {
    open_named(read_ansi_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ReleaseMutex(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match handles::release_mutex_entry(&entry, current_tid()) {
        Ok(()) => 1,
        Err(err) => {
            set_last_error(err);
            0
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateSemaphoreW(
    _sa: *const c_void,
    initial_count: i32,
    max_count: i32,
    name: *const u16,
) -> usize {
    if max_count <= 0 || initial_count < 0 || initial_count > max_count {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    create_named_or_anon(read_wide_name(name), || WaitKind::Semaphore {
        count: AtomicI32::new(initial_count),
        max_count,
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateSemaphoreA(
    _sa: *const c_void,
    initial_count: i32,
    max_count: i32,
    name: *const i8,
) -> usize {
    if max_count <= 0 || initial_count < 0 || initial_count > max_count {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    create_named_or_anon(read_ansi_name(name), || WaitKind::Semaphore {
        count: AtomicI32::new(initial_count),
        max_count,
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateSemaphoreExW(
    sa: *const c_void,
    initial_count: i32,
    max_count: i32,
    name: *const u16,
    _flags: u32,
    _desired_access: u32,
) -> usize {
    unsafe { CreateSemaphoreW(sa, initial_count, max_count, name) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenSemaphoreW(
    _desired_access: u32,
    _inherit: i32,
    name: *const u16,
) -> usize {
    open_named(read_wide_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ReleaseSemaphore(
    handle: usize,
    release_count: i32,
    previous_count: *mut i32,
) -> i32 {
    if release_count <= 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    match handles::release_semaphore_entry(&entry, release_count) {
        Ok(cur) => {
            if !previous_count.is_null() {
                unsafe {
                    *previous_count = cur;
                }
            }
            1
        }
        Err(err) => {
            set_last_error(err);
            0
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateWaitableTimerW(
    _sa: *const c_void,
    manual_reset: i32,
    name: *const u16,
) -> usize {
    create_named_or_anon(read_wide_name(name), || WaitKind::Timer {
        manual_reset: manual_reset != 0,
        signaled: AtomicBool::new(false),
        due_ns: AtomicU64::new(0),
        period_ms: AtomicU32::new(0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateWaitableTimerA(
    _sa: *const c_void,
    manual_reset: i32,
    name: *const i8,
) -> usize {
    create_named_or_anon(read_ansi_name(name), || WaitKind::Timer {
        manual_reset: manual_reset != 0,
        signaled: AtomicBool::new(false),
        due_ns: AtomicU64::new(0),
        period_ms: AtomicU32::new(0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CreateWaitableTimerExW(
    _sa: *const c_void,
    name: *const u16,
    flags: u32,
    _desired_access: u32,
) -> usize {
    create_named_or_anon(read_wide_name(name), || WaitKind::Timer {
        manual_reset: (flags & CREATE_WAITABLE_TIMER_MANUAL_RESET) != 0,
        signaled: AtomicBool::new(false),
        due_ns: AtomicU64::new(0),
        period_ms: AtomicU32::new(0),
    })
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn OpenWaitableTimerW(
    _desired_access: u32,
    _inherit: i32,
    name: *const u16,
) -> usize {
    open_named(read_wide_name(name))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SetWaitableTimer(
    handle: usize,
    due_time: *const i64,
    period: i32,
    _completion_routine: *const c_void,
    _arg: *mut c_void,
    _resume: i32,
) -> i32 {
    if due_time.is_null() || period < 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let raw_due = unsafe { *due_time };
    let now = monotonic_ns();
    let target_ns = if raw_due <= 0 {
        now.saturating_add(raw_due.unsigned_abs().saturating_mul(100))
    } else {
        let mut rt = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe {
            libc::clock_gettime(libc::CLOCK_REALTIME, &mut rt);
        }
        let now_ft = (rt.tv_sec)
            .saturating_mul(10_000_000)
            .saturating_add(rt.tv_nsec / 100)
            .saturating_add(WINDOWS_EPOCH_DIFF_100NS);
        let delta_100ns = raw_due.saturating_sub(now_ft).max(0) as u64;
        now.saturating_add(delta_100ns.saturating_mul(100))
    };
    if !handles::set_timer_entry(&entry, target_ns, period as u32) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SetWaitableTimerEx(
    handle: usize,
    due_time: *const i64,
    period: i32,
    completion_routine: *const c_void,
    arg: *mut c_void,
    _wake_context: *const c_void,
    _tolerable_delay: u32,
) -> i32 {
    unsafe { SetWaitableTimer(handle, due_time, period, completion_routine, arg, 0) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CancelWaitableTimer(handle: usize) -> i32 {
    let Some(entry) = handles::get_wait(handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    if !handles::cancel_timer_entry(&entry) {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitForSingleObject(handle: usize, timeout_ms: u32) -> u32 {
    handles::wait_single(handle, timeout_ms, false)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitForSingleObjectEx(
    handle: usize,
    timeout_ms: u32,
    alertable: i32,
) -> u32 {
    handles::wait_single(handle, timeout_ms, alertable != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitForMultipleObjects(
    count: u32,
    handles_ptr: *const usize,
    wait_all: i32,
    timeout_ms: u32,
) -> u32 {
    unsafe { WaitForMultipleObjectsEx(count, handles_ptr, wait_all, timeout_ms, 0) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitForMultipleObjectsEx(
    count: u32,
    handles_ptr: *const usize,
    wait_all: i32,
    timeout_ms: u32,
    alertable: i32,
) -> u32 {
    if count == 0 || handles_ptr.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return WAIT_FAILED;
    }
    let slice = unsafe { std::slice::from_raw_parts(handles_ptr, count as usize) };
    handles::wait_multiple(slice, wait_all != 0, timeout_ms, alertable != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SignalObjectAndWait(
    object_to_signal: usize,
    object_to_wait_on: usize,
    timeout_ms: u32,
    alertable: i32,
) -> u32 {
    let Some(entry) = handles::get_wait(object_to_signal) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return WAIT_FAILED;
    };
    let signaled = match &entry.kind {
        WaitKind::Event { .. } => unsafe { SetEvent(object_to_signal) != 0 },
        WaitKind::Mutex { .. } => unsafe { ReleaseMutex(object_to_signal) != 0 },
        WaitKind::Semaphore { .. } => unsafe {
            ReleaseSemaphore(object_to_signal, 1, std::ptr::null_mut()) != 0
        },
        _ => {
            set_last_error(ERROR_INVALID_HANDLE);
            false
        }
    };
    if !signaled {
        return WAIT_FAILED;
    }
    handles::wait_single(object_to_wait_on, timeout_ms, alertable != 0)
}

