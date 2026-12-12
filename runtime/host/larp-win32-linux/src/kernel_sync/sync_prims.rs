use super::*;

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeSRWLock(lock: *mut SrwLock) {
    if !lock.is_null() {
        unsafe {
            (*lock).state.store(0, Ordering::Release);
            (*lock)._pad = 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn TryAcquireSRWLockExclusive(lock: *mut SrwLock) -> u8 {
    if lock.is_null() {
        return 0;
    }
    let state = unsafe { &(*lock).state };
    u8::from(
        state
            .compare_exchange(0, SRW_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
            .is_ok(),
    )
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn AcquireSRWLockExclusive(lock: *mut SrwLock) {
    if lock.is_null() {
        return;
    }
    let state = unsafe { &(*lock).state };
    if state
        .compare_exchange(0, SRW_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        return;
    }
    for _ in 0..64 {
        if state.load(Ordering::Relaxed) == 0
            && state
                .compare_exchange_weak(0, SRW_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            return;
        }
        std::hint::spin_loop();
    }
    loop {
        let cur = state.load(Ordering::Relaxed);
        if cur == 0 {
            if state
                .compare_exchange_weak(0, SRW_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
            continue;
        }
        let with_waiter = cur | SRW_WAITERS_BIT;
        if cur != with_waiter
            && state
                .compare_exchange_weak(cur, with_waiter, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            continue;
        }
        let _ = futex_wait(state, with_waiter, None);
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ReleaseSRWLockExclusive(lock: *mut SrwLock) {
    if lock.is_null() {
        return;
    }
    let state = unsafe { &(*lock).state };
    let prev = state.swap(0, Ordering::Release);
    if (prev & SRW_WAITERS_BIT) != 0 {
        futex_wake(state, i32::MAX);
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn TryAcquireSRWLockShared(lock: *mut SrwLock) -> u8 {
    if lock.is_null() {
        return 0;
    }
    let state = unsafe { &(*lock).state };
    loop {
        let cur = state.load(Ordering::Acquire);
        if (cur & SRW_WRITER_BIT) != 0 || (cur & SRW_READER_MASK) == SRW_READER_MASK {
            return 0;
        }
        if state
            .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return 1;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn AcquireSRWLockShared(lock: *mut SrwLock) {
    if lock.is_null() {
        return;
    }
    let state = unsafe { &(*lock).state };
    loop {
        let cur = state.load(Ordering::Acquire);
        if (cur & SRW_WRITER_BIT) == 0 && (cur & SRW_READER_MASK) < SRW_READER_MASK {
            if state
                .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return;
            }
            continue;
        }
        let with_waiter = cur | SRW_WAITERS_BIT;
        if cur != with_waiter
            && state
                .compare_exchange_weak(cur, with_waiter, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
        {
            continue;
        }
        let _ = futex_wait(state, with_waiter, None);
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn ReleaseSRWLockShared(lock: *mut SrwLock) {
    if lock.is_null() {
        return;
    }
    let state = unsafe { &(*lock).state };
    loop {
        let cur = state.load(Ordering::Acquire);
        let readers = cur & SRW_READER_MASK;
        if readers == 0 {
            return;
        }
        let next = if readers == 1 { 0 } else { cur - 1 };
        if state
            .compare_exchange_weak(cur, next, Ordering::Release, Ordering::Relaxed)
            .is_ok()
        {
            if readers == 1 && (cur & SRW_WAITERS_BIT) != 0 {
                futex_wake(state, i32::MAX);
            }
            return;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeCriticalSection(cs: *mut CriticalSection) {
    let _ = unsafe { InitializeCriticalSectionAndSpinCount(cs, 0) };
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeCriticalSectionAndSpinCount(
    cs: *mut CriticalSection,
    spin_count: u32,
) -> i32 {
    if cs.is_null() {
        return 0;
    }
    unsafe {
        (*cs).debug_info = 0;
        (*cs).lock_count.store(-1, Ordering::Release);
        (*cs).recursion_count.store(0, Ordering::Release);
        (*cs).owning_thread.store(0, Ordering::Release);
        (*cs)._pad0 = 0;
        (*cs).futex_state.store(0, Ordering::Release);
        (*cs).spin_count.store(spin_count, Ordering::Release);
        (*cs)._pad1 = 0;
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeCriticalSectionEx(
    cs: *mut CriticalSection,
    spin_count: u32,
    _flags: u32,
) -> i32 {
    unsafe { InitializeCriticalSectionAndSpinCount(cs, spin_count) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SetCriticalSectionSpinCount(
    cs: *mut CriticalSection,
    spin_count: u32,
) -> u32 {
    if cs.is_null() {
        return 0;
    }
    unsafe { (*cs).spin_count.swap(spin_count, Ordering::Relaxed) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn EnterCriticalSection(cs: *mut CriticalSection) {
    if cs.is_null() {
        return;
    }
    let cs_ref = unsafe { &*cs };
    let tid = current_tid();
    if cs_ref.owning_thread.load(Ordering::Relaxed) == tid {
        cs_ref.recursion_count.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if cs_ref
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        cs_lock_slow(cs_ref);
    }
    cs_ref.owning_thread.store(tid, Ordering::Relaxed);
    cs_ref.recursion_count.store(1, Ordering::Relaxed);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn TryEnterCriticalSection(cs: *mut CriticalSection) -> i32 {
    if cs.is_null() {
        return 0;
    }
    let cs_ref = unsafe { &*cs };
    let tid = current_tid();
    if cs_ref.owning_thread.load(Ordering::Relaxed) == tid {
        cs_ref.recursion_count.fetch_add(1, Ordering::Relaxed);
        return 1;
    }
    if cs_ref
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        cs_ref.owning_thread.store(tid, Ordering::Relaxed);
        cs_ref.recursion_count.store(1, Ordering::Relaxed);
        1
    } else {
        0
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LeaveCriticalSection(cs: *mut CriticalSection) {
    if cs.is_null() {
        return;
    }
    let cs_ref = unsafe { &*cs };
    let prev = cs_ref.recursion_count.fetch_sub(1, Ordering::Relaxed);
    if prev > 1 {
        return;
    }
    cs_unlock_raw(cs_ref);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn DeleteCriticalSection(cs: *mut CriticalSection) {
    if cs.is_null() {
        return;
    }
    unsafe {
        (*cs).owning_thread.store(0, Ordering::Release);
        (*cs).recursion_count.store(0, Ordering::Release);
        (*cs).futex_state.store(0, Ordering::Release);
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeConditionVariable(cv: *mut ConditionVariable) {
    if !cv.is_null() {
        unsafe {
            (*cv).seq.store(0, Ordering::Release);
            (*cv)._pad = 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WakeConditionVariable(cv: *mut ConditionVariable) {
    if cv.is_null() {
        return;
    }
    let seq = unsafe { &(*cv).seq };
    seq.fetch_add(1, Ordering::Release);
    futex_wake(seq, 1);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WakeAllConditionVariable(cv: *mut ConditionVariable) {
    if cv.is_null() {
        return;
    }
    let seq = unsafe { &(*cv).seq };
    seq.fetch_add(1, Ordering::Release);
    futex_wake(seq, i32::MAX);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SleepConditionVariableCS(
    cv: *mut ConditionVariable,
    cs: *mut CriticalSection,
    timeout_ms: u32,
) -> i32 {
    if cv.is_null() || cs.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let seq = unsafe { &(*cv).seq };
    let cs_ref = unsafe { &*cs };
    let expected = seq.load(Ordering::Acquire);
    let saved_rec = cs_ref.recursion_count.swap(0, Ordering::Relaxed).max(1);
    cs_unlock_raw(cs_ref);

    let woke = wait_for_seq_change(seq, expected, timeout_ms);

    let tid = current_tid();
    if cs_ref
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        cs_lock_slow(cs_ref);
    }
    cs_ref.owning_thread.store(tid, Ordering::Relaxed);
    cs_ref.recursion_count.store(saved_rec, Ordering::Relaxed);

    if woke {
        1
    } else {
        set_last_error(ERROR_TIMEOUT);
        0
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SleepConditionVariableSRW(
    cv: *mut ConditionVariable,
    srw: *mut SrwLock,
    timeout_ms: u32,
    flags: u32,
) -> i32 {
    if cv.is_null() || srw.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let seq = unsafe { &(*cv).seq };
    let expected = seq.load(Ordering::Acquire);
    let shared = (flags & CONDITION_VARIABLE_LOCKMODE_SHARED) != 0;
    if shared {
        unsafe { ReleaseSRWLockShared(srw) };
    } else {
        unsafe { ReleaseSRWLockExclusive(srw) };
    }

    let woke = wait_for_seq_change(seq, expected, timeout_ms);

    if shared {
        unsafe { AcquireSRWLockShared(srw) };
    } else {
        unsafe { AcquireSRWLockExclusive(srw) };
    }

    if woke {
        1
    } else {
        set_last_error(ERROR_TIMEOUT);
        0
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitOnceInitialize(once: *mut InitOnce) {
    if !once.is_null() {
        unsafe {
            (*once).state.store(0, Ordering::Release);
            (*once)._pad = 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitOnceExecuteOnce(
    once: *mut InitOnce,
    init_fn: Option<InitOnceFn>,
    param: *mut c_void,
    context: *mut *mut c_void,
) -> i32 {
    if once.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let state = unsafe { &(*once).state };
    loop {
        match state.load(Ordering::Acquire) {
            2 => {
                if !context.is_null() {
                    let map = INIT_ONCE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
                    let val = map.get(&(once as usize)).copied().unwrap_or(0);
                    unsafe {
                        *context = val as *mut c_void;
                    }
                }
                return 1;
            }
            0 => {
                if state
                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    let mut ctx_val: *mut c_void = std::ptr::null_mut();
                    let ok = match init_fn {
                        Some(f) => unsafe { f(once, param, &mut ctx_val) != 0 },
                        None => true,
                    };
                    if ok {
                        if !ctx_val.is_null() {
                            let mut map =
                                INIT_ONCE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
                            map.insert(once as usize, ctx_val as usize);
                        }
                        if !context.is_null() {
                            unsafe {
                                *context = ctx_val;
                            }
                        }
                        state.store(2, Ordering::Release);
                        futex_wake(state, i32::MAX);
                        return 1;
                    }
                    state.store(0, Ordering::Release);
                    futex_wake(state, i32::MAX);
                    return 0;
                }
            }
            _ => {
                let _ = futex_wait(state, 1, None);
            }
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitOnceBeginInitialize(
    once: *mut InitOnce,
    flags: u32,
    pending: *mut i32,
    context: *mut *mut c_void,
) -> i32 {
    if once.is_null() || pending.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let state = unsafe { &(*once).state };
    loop {
        match state.load(Ordering::Acquire) {
            2 => {
                if !context.is_null() {
                    let map = INIT_ONCE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
                    let val = map.get(&(once as usize)).copied().unwrap_or(0);
                    unsafe {
                        *context = val as *mut c_void;
                    }
                }
                unsafe {
                    *pending = 0;
                }
                return 1;
            }
            0 => {
                if (flags & INIT_ONCE_CHECK_ONLY) != 0 {
                    unsafe {
                        *pending = 0;
                    }
                    return 0;
                }
                if state
                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    unsafe {
                        *pending = 1;
                    }
                    return 1;
                }
            }
            _ => {
                if (flags & INIT_ONCE_CHECK_ONLY) != 0 {
                    unsafe {
                        *pending = 0;
                    }
                    return 0;
                }
                let _ = futex_wait(state, 1, None);
            }
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitOnceComplete(
    once: *mut InitOnce,
    flags: u32,
    context: *mut c_void,
) -> i32 {
    if once.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let state = unsafe { &(*once).state };
    if (flags & INIT_ONCE_INIT_FAILED) != 0 {
        state.store(0, Ordering::Release);
    } else {
        if !context.is_null() {
            let mut map = INIT_ONCE_CONTEXTS.lock().unwrap_or_else(|e| e.into_inner());
            map.insert(once as usize, context as usize);
        }
        state.store(2, Ordering::Release);
    }
    futex_wake(state, i32::MAX);
    1
}

