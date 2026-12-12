use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering,
};
use std::sync::{LazyLock, Mutex, Weak};

use larp_loader::linux::teb::set_last_error;

use crate::handles::{
    self, INFINITE, WAIT_FAILED, WaitEntry, WaitKind, current_tid, futex_wait, futex_wake,
    monotonic_ns,
};

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_ALREADY_EXISTS: u32 = 183;
const ERROR_TIMEOUT: u32 = 1460;

const SRW_WRITER_BIT: u32 = 0x8000_0000;
const SRW_WAITERS_BIT: u32 = 0x4000_0000;
const SRW_READER_MASK: u32 = 0x3FFF_FFFF;

const CONDITION_VARIABLE_LOCKMODE_SHARED: u32 = 0x1;
const CREATE_EVENT_MANUAL_RESET: u32 = 0x1;
const CREATE_EVENT_INITIAL_SET: u32 = 0x2;
const CREATE_MUTEX_INITIAL_OWNER: u32 = 0x1;
const CREATE_WAITABLE_TIMER_MANUAL_RESET: u32 = 0x1;
const INIT_ONCE_CHECK_ONLY: u32 = 0x1;
const INIT_ONCE_INIT_FAILED: u32 = 0x4;
const WINDOWS_EPOCH_DIFF_100NS: i64 = 116_444_736_000_000_000;

#[repr(C)]
pub struct SrwLock {
    pub state: AtomicU32,
    pub _pad: u32,
}

#[repr(C)]
pub struct ConditionVariable {
    pub seq: AtomicU32,
    pub _pad: u32,
}

#[repr(C)]
pub struct CriticalSection {
    pub debug_info: usize,
    pub lock_count: AtomicI32,
    pub recursion_count: AtomicU32,
    pub owning_thread: AtomicU32,
    pub _pad0: u32,
    pub futex_state: AtomicU32,
    pub spin_count: AtomicU32,
    pub _pad1: u64,
}

#[repr(C)]
pub struct InitOnce {
    pub state: AtomicU32,
    pub _pad: u32,
}

type InitOnceFn = unsafe extern "win64" fn(*mut InitOnce, *mut c_void, *mut *mut c_void) -> i32;

static NAMED_OBJECTS: LazyLock<Mutex<HashMap<String, Weak<WaitEntry>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static INIT_ONCE_CONTEXTS: LazyLock<Mutex<HashMap<usize, usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static ADDR_WAIT_TABLE: LazyLock<[AtomicU32; 256]> =
    LazyLock::new(|| std::array::from_fn(|_| AtomicU32::new(0)));

fn read_wide_name(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        if len == 0 {
            return None;
        }
        let slice = std::slice::from_raw_parts(ptr, len);
        Some(String::from_utf16_lossy(slice))
    }
}

fn read_ansi_name(ptr: *const i8) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        if len == 0 {
            return None;
        }
        let slice = std::slice::from_raw_parts(ptr.cast::<u8>(), len);
        Some(String::from_utf8_lossy(slice).into_owned())
    }
}

fn create_named_or_anon(name: Option<String>, make_kind: impl FnOnce() -> WaitKind) -> usize {
    if let Some(name) = name {
        let mut map = NAMED_OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&name).and_then(Weak::upgrade) {
            set_last_error(ERROR_ALREADY_EXISTS);
            return handles::insert_wait_entry(existing);
        }
        let handle = handles::insert_wait(make_kind());
        if let Some(entry) = handles::get_wait(handle) {
            map.insert(name, std::sync::Arc::downgrade(&entry));
        }
        set_last_error(ERROR_SUCCESS);
        handle
    } else {
        set_last_error(ERROR_SUCCESS);
        handles::insert_wait(make_kind())
    }
}

fn open_named(name: Option<String>) -> usize {
    let Some(name) = name else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let map = NAMED_OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = map.get(&name).and_then(Weak::upgrade) {
        set_last_error(ERROR_SUCCESS);
        handles::insert_wait_entry(existing)
    } else {
        set_last_error(ERROR_FILE_NOT_FOUND);
        0
    }
}

fn addr_bucket(addr: *const c_void) -> &'static AtomicU32 {
    let h = ((addr as usize) >> 2).wrapping_mul(0x9E37_79B9);
    &ADDR_WAIT_TABLE[h & 255]
}

fn wait_for_seq_change(seq: &AtomicU32, expected: u32, timeout_ms: u32) -> bool {
    if timeout_ms == 0 {
        return false;
    }
    let deadline = if timeout_ms == INFINITE {
        None
    } else {
        Some(monotonic_ns().saturating_add(u64::from(timeout_ms).saturating_mul(1_000_000)))
    };
    loop {
        if seq.load(Ordering::Acquire) != expected {
            return true;
        }
        let rem = match deadline {
            Some(dl) => {
                let now = monotonic_ns();
                if now >= dl {
                    return false;
                }
                Some(dl - now)
            }
            None => None,
        };
        let rc = futex_wait(seq, expected, rem);
        if rc == -libc::ETIMEDOUT {
            return false;
        }
        if seq.load(Ordering::Acquire) != expected {
            return true;
        }
    }
}

fn cs_lock_slow(cs: &CriticalSection) {
    let spin = cs.spin_count.load(Ordering::Relaxed).min(4000);
    for _ in 0..spin {
        if cs
            .futex_state
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
        std::hint::spin_loop();
    }
    let mut c = match cs
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
    {
        Ok(_) => return,
        Err(c) => c,
    };
    loop {
        if c == 2
            || cs
                .futex_state
                .compare_exchange(1, 2, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let _ = futex_wait(&cs.futex_state, 2, None);
        }
        c = cs.futex_state.swap(2, Ordering::Acquire);
        if c == 0 {
            return;
        }
    }
}

fn cs_unlock_raw(cs: &CriticalSection) {
    cs.owning_thread.store(0, Ordering::Release);
    if cs.futex_state.swap(0, Ordering::Release) == 2 {
        futex_wake(&cs.futex_state, 1);
    }
}

mod sync_prims;
mod objects;
mod address;
pub use sync_prims::*;
pub use objects::*;
pub use address::*;

pub fn resolve(name: &str) -> Option<usize> {
    match name {
        "InitializeSRWLock" => Some(InitializeSRWLock as *const () as usize),
        "AcquireSRWLockExclusive" => Some(AcquireSRWLockExclusive as *const () as usize),
        "ReleaseSRWLockExclusive" => Some(ReleaseSRWLockExclusive as *const () as usize),
        "TryAcquireSRWLockExclusive" => Some(TryAcquireSRWLockExclusive as *const () as usize),
        "AcquireSRWLockShared" => Some(AcquireSRWLockShared as *const () as usize),
        "ReleaseSRWLockShared" => Some(ReleaseSRWLockShared as *const () as usize),
        "TryAcquireSRWLockShared" => Some(TryAcquireSRWLockShared as *const () as usize),
        "InitializeCriticalSection" => Some(InitializeCriticalSection as *const () as usize),
        "InitializeCriticalSectionAndSpinCount" => {
            Some(InitializeCriticalSectionAndSpinCount as *const () as usize)
        }
        "InitializeCriticalSectionEx" => Some(InitializeCriticalSectionEx as *const () as usize),
        "SetCriticalSectionSpinCount" => Some(SetCriticalSectionSpinCount as *const () as usize),
        "EnterCriticalSection" => Some(EnterCriticalSection as *const () as usize),
        "TryEnterCriticalSection" => Some(TryEnterCriticalSection as *const () as usize),
        "LeaveCriticalSection" => Some(LeaveCriticalSection as *const () as usize),
        "DeleteCriticalSection" => Some(DeleteCriticalSection as *const () as usize),
        "InitializeConditionVariable" => Some(InitializeConditionVariable as *const () as usize),
        "SleepConditionVariableCS" => Some(SleepConditionVariableCS as *const () as usize),
        "SleepConditionVariableSRW" => Some(SleepConditionVariableSRW as *const () as usize),
        "WakeConditionVariable" => Some(WakeConditionVariable as *const () as usize),
        "WakeAllConditionVariable" => Some(WakeAllConditionVariable as *const () as usize),
        "InitOnceInitialize" => Some(InitOnceInitialize as *const () as usize),
        "InitOnceExecuteOnce" => Some(InitOnceExecuteOnce as *const () as usize),
        "InitOnceBeginInitialize" => Some(InitOnceBeginInitialize as *const () as usize),
        "InitOnceComplete" => Some(InitOnceComplete as *const () as usize),
        "CreateEventW" => Some(CreateEventW as *const () as usize),
        "CreateEventA" => Some(CreateEventA as *const () as usize),
        "CreateEventExW" => Some(CreateEventExW as *const () as usize),
        "CreateEventExA" => Some(CreateEventExA as *const () as usize),
        "OpenEventW" => Some(OpenEventW as *const () as usize),
        "OpenEventA" => Some(OpenEventA as *const () as usize),
        "SetEvent" => Some(SetEvent as *const () as usize),
        "ResetEvent" => Some(ResetEvent as *const () as usize),
        "PulseEvent" => Some(PulseEvent as *const () as usize),
        "CreateMutexW" => Some(CreateMutexW as *const () as usize),
        "CreateMutexA" => Some(CreateMutexA as *const () as usize),
        "CreateMutexExW" => Some(CreateMutexExW as *const () as usize),
        "CreateMutexExA" => Some(CreateMutexExA as *const () as usize),
        "OpenMutexW" => Some(OpenMutexW as *const () as usize),
        "OpenMutexA" => Some(OpenMutexA as *const () as usize),
        "ReleaseMutex" => Some(ReleaseMutex as *const () as usize),
        "CreateSemaphoreW" => Some(CreateSemaphoreW as *const () as usize),
        "CreateSemaphoreA" => Some(CreateSemaphoreA as *const () as usize),
        "CreateSemaphoreExW" => Some(CreateSemaphoreExW as *const () as usize),
        "OpenSemaphoreW" => Some(OpenSemaphoreW as *const () as usize),
        "ReleaseSemaphore" => Some(ReleaseSemaphore as *const () as usize),
        "CreateWaitableTimerW" => Some(CreateWaitableTimerW as *const () as usize),
        "CreateWaitableTimerA" => Some(CreateWaitableTimerA as *const () as usize),
        "CreateWaitableTimerExW" => Some(CreateWaitableTimerExW as *const () as usize),
        "OpenWaitableTimerW" => Some(OpenWaitableTimerW as *const () as usize),
        "SetWaitableTimer" => Some(SetWaitableTimer as *const () as usize),
        "SetWaitableTimerEx" => Some(SetWaitableTimerEx as *const () as usize),
        "CancelWaitableTimer" => Some(CancelWaitableTimer as *const () as usize),
        "WaitForSingleObject" => Some(WaitForSingleObject as *const () as usize),
        "WaitForSingleObjectEx" => Some(WaitForSingleObjectEx as *const () as usize),
        "WaitForMultipleObjects" => Some(WaitForMultipleObjects as *const () as usize),
        "WaitForMultipleObjectsEx" => Some(WaitForMultipleObjectsEx as *const () as usize),
        "SignalObjectAndWait" => Some(SignalObjectAndWait as *const () as usize),
        "WaitOnAddress" => Some(WaitOnAddress as *const () as usize),
        "WakeByAddressSingle" => Some(WakeByAddressSingle as *const () as usize),
        "WakeByAddressAll" => Some(WakeByAddressAll as *const () as usize),
        "Sleep" => Some(Sleep as *const () as usize),
        "SleepEx" => Some(SleepEx as *const () as usize),
        "SwitchToThread" => Some(SwitchToThread as *const () as usize),
        _ => None,
    }
}
