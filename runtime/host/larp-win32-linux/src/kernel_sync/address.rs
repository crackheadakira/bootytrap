use super::*;

fn addr_equals(address: *const c_void, compare: *const c_void, size: usize) -> Option<bool> {
    let aligned = (address as usize).is_multiple_of(size);
    unsafe {
        match size {
            1 => {
                let a = (*(address as *const AtomicU8)).load(Ordering::Acquire);
                let b = std::ptr::read_unaligned(compare as *const u8);
                Some(a == b)
            }
            2 => {
                let a = if aligned {
                    (*(address as *const AtomicU16)).load(Ordering::Acquire)
                } else {
                    std::sync::atomic::fence(Ordering::SeqCst);
                    std::ptr::read_unaligned(address as *const u16)
                };
                let b = std::ptr::read_unaligned(compare as *const u16);
                Some(a == b)
            }
            4 => {
                let a = if aligned {
                    (*(address as *const AtomicU32)).load(Ordering::Acquire)
                } else {
                    std::sync::atomic::fence(Ordering::SeqCst);
                    std::ptr::read_unaligned(address as *const u32)
                };
                let b = std::ptr::read_unaligned(compare as *const u32);
                Some(a == b)
            }
            8 => {
                let a = if aligned {
                    (*(address as *const AtomicU64)).load(Ordering::Acquire)
                } else {
                    std::sync::atomic::fence(Ordering::SeqCst);
                    std::ptr::read_unaligned(address as *const u64)
                };
                let b = std::ptr::read_unaligned(compare as *const u64);
                Some(a == b)
            }
            _ => None,
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WaitOnAddress(
    address: *const c_void,
    compare_address: *const c_void,
    address_size: usize,
    timeout_ms: u32,
) -> i32 {
    if address.is_null() || compare_address.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(eq) = addr_equals(address, compare_address, address_size) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if !eq {
        return 1;
    }
    if timeout_ms == 0 {
        set_last_error(ERROR_TIMEOUT);
        return 0;
    }
    let deadline = if timeout_ms == INFINITE {
        None
    } else {
        Some(monotonic_ns().saturating_add(u64::from(timeout_ms).saturating_mul(1_000_000)))
    };
    let bucket = addr_bucket(address);
    loop {
        let seq = bucket.load(Ordering::Acquire);
        if !addr_equals(address, compare_address, address_size).unwrap_or(false) {
            return 1;
        }
        let rem = match deadline {
            Some(dl) => {
                let now = monotonic_ns();
                if now >= dl {
                    set_last_error(ERROR_TIMEOUT);
                    return 0;
                }
                Some(dl - now)
            }
            None => None,
        };
        let rc = futex_wait(bucket, seq, rem);
        if rc == -libc::ETIMEDOUT {
            set_last_error(ERROR_TIMEOUT);
            return 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WakeByAddressSingle(address: *const c_void) {
    if address.is_null() {
        return;
    }
    let bucket = addr_bucket(address);
    bucket.fetch_add(1, Ordering::Release);
    futex_wake(bucket, i32::MAX);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn WakeByAddressAll(address: *const c_void) {
    if address.is_null() {
        return;
    }
    let bucket = addr_bucket(address);
    bucket.fetch_add(1, Ordering::Release);
    futex_wake(bucket, i32::MAX);
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn Sleep(ms: u32) {
    if ms == 0 {
        unsafe {
            libc::sched_yield();
        }
        return;
    }
    let mut req = libc::timespec {
        tv_sec: (ms / 1000) as libc::time_t,
        tv_nsec: ((ms % 1000) as libc::c_long) * 1_000_000,
    };
    let mut rem = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    loop {
        let rc = unsafe { libc::nanosleep(&req, &mut rem) };
        if rc == 0 {
            break;
        }
        let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if err != libc::EINTR {
            break;
        }
        req = rem;
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SleepEx(ms: u32, _alertable: i32) -> u32 {
    unsafe { Sleep(ms) };
    0
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn SwitchToThread() -> i32 {
    unsafe {
        libc::sched_yield();
    }
    1
}
