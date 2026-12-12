use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

const THRD_SUCCESS: i32 = 0;
const THRD_TIMEDOUT: i32 = 2;
const THRD_BUSY: i32 = 3;
const THRD_ERROR: i32 = 4;

const MTX_RECURSIVE: i32 = 0x100;
const MAX_LOCK: usize = 8;

#[repr(C, align(8))]
pub struct MtxInternalImp {
    pub mtx_type: i32,
    pub _pad0: u32,
    pub futex_state: AtomicU32,
    pub waiters: AtomicU32,
    pub _reserved: [u8; 40],
    pub thread_id: AtomicI32,
    pub count: AtomicI32,
    pub _tail: [u8; 16],
}

const _: () = {
    assert!(size_of::<MtxInternalImp>() == 80);
    assert!(offset_of!(MtxInternalImp, mtx_type) == 0x00);
    assert!(offset_of!(MtxInternalImp, futex_state) == 0x08);
    assert!(offset_of!(MtxInternalImp, thread_id) == 0x38);
    assert!(offset_of!(MtxInternalImp, count) == 0x3C);
};

impl MtxInternalImp {
    const fn new_recursive() -> Self {
        Self {
            mtx_type: MTX_RECURSIVE,
            _pad0: 0,
            futex_state: AtomicU32::new(0),
            waiters: AtomicU32::new(0),
            _reserved: [0; 40],
            thread_id: AtomicI32::new(0),
            count: AtomicI32::new(0),
            _tail: [0; 16],
        }
    }
}

#[repr(C)]
pub struct Lockit {
    pub locktype: i32,
}

const _: () = assert!(size_of::<Lockit>() == 4);

#[repr(C, align(8))]
pub struct CndInternalImp {
    pub seq: AtomicU32,
    pub _pad: [u8; 68],
}

const _: () = assert!(size_of::<CndInternalImp>() == 72);

#[repr(C)]
pub struct Xtime {
    pub sec: i64,
    pub nsec: i32,
}

static LOCKIT_LOCKS: [MtxInternalImp; MAX_LOCK] = [
    MtxInternalImp::new_recursive(),
    MtxInternalImp::new_recursive(),
    MtxInternalImp::new_recursive(),
    MtxInternalImp::new_recursive(),
    MtxInternalImp::new_recursive(),
    MtxInternalImp::new_recursive(),
    MtxInternalImp::new_recursive(),
    MtxInternalImp::new_recursive(),
];

#[inline]
fn current_tid() -> i32 {
    crate::handles::current_tid() as i32
}

#[inline]
fn futex_wait(word: &AtomicU32, expected: u32, timeout: *const libc::timespec) -> i64 {
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            expected,
            timeout,
            ptr::null::<u32>(),
            0u32,
        )
    }
}

#[inline]
fn futex_wake(word: &AtomicU32, count: i32) {
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            count,
            ptr::null::<libc::timespec>(),
            ptr::null::<u32>(),
            0u32,
        );
    }
}

fn lock_mtx(mtx: &MtxInternalImp) -> i32 {
    let tid = current_tid();
    if (mtx.mtx_type & MTX_RECURSIVE) != 0
        && mtx.thread_id.load(Ordering::Relaxed) == tid
        && mtx.count.load(Ordering::Relaxed) > 0
    {
        mtx.count.fetch_add(1, Ordering::Relaxed);
        return THRD_SUCCESS;
    }

    if mtx
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        mtx.waiters.fetch_add(1, Ordering::AcqRel);
        loop {
            let state = mtx.futex_state.load(Ordering::Relaxed);
            if state == 2
                || (state == 1
                    && mtx
                        .futex_state
                        .compare_exchange(1, 2, Ordering::Relaxed, Ordering::Relaxed)
                        .is_ok())
            {
                futex_wait(&mtx.futex_state, 2, ptr::null());
            }
            if mtx
                .futex_state
                .compare_exchange(0, 2, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                break;
            }
        }
        mtx.waiters.fetch_sub(1, Ordering::AcqRel);
    }

    mtx.thread_id.store(tid, Ordering::Relaxed);
    mtx.count.store(1, Ordering::Relaxed);
    THRD_SUCCESS
}

fn trylock_mtx(mtx: &MtxInternalImp) -> i32 {
    let tid = current_tid();
    if (mtx.mtx_type & MTX_RECURSIVE) != 0
        && mtx.thread_id.load(Ordering::Relaxed) == tid
        && mtx.count.load(Ordering::Relaxed) > 0
    {
        mtx.count.fetch_add(1, Ordering::Relaxed);
        return THRD_SUCCESS;
    }

    if mtx
        .futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        mtx.thread_id.store(tid, Ordering::Relaxed);
        mtx.count.store(1, Ordering::Relaxed);
        THRD_SUCCESS
    } else {
        THRD_BUSY
    }
}

fn unlock_mtx(mtx: &MtxInternalImp) -> i32 {
    let prev = mtx.count.fetch_sub(1, Ordering::Relaxed);
    if prev > 1 {
        return THRD_SUCCESS;
    }
    mtx.thread_id.store(0, Ordering::Relaxed);
    let had_waiters = mtx.futex_state.swap(0, Ordering::Release) == 2
        || mtx.waiters.load(Ordering::Acquire) > 0;
    if had_waiters {
        futex_wake(&mtx.futex_state, 1);
    }
    THRD_SUCCESS
}

pub fn lockit_acquire(kind: i32) {
    if (0..MAX_LOCK as i32).contains(&kind) {
        lock_mtx(&LOCKIT_LOCKS[kind as usize]);
    }
}

pub fn lockit_release(kind: i32) {
    if (0..MAX_LOCK as i32).contains(&kind) {
        unlock_mtx(&LOCKIT_LOCKS[kind as usize]);
    }
}

unsafe extern "win64" fn lockit_ctor(this: *mut Lockit, kind: i32) -> *mut Lockit {
    if !this.is_null() {
        unsafe { (*this).locktype = kind };
        lockit_acquire(kind);
    }
    this
}

unsafe extern "win64" fn lockit_dtor(this: *mut Lockit) {
    if !this.is_null() {
        let kind = unsafe { (*this).locktype };
        lockit_release(kind);
    }
}

unsafe extern "win64" fn mtx_init_in_situ(mtx: *mut MtxInternalImp, typ: i32) {
    if mtx.is_null() {
        return;
    }
    unsafe {
        ptr::write_bytes(mtx, 0, 1);
        (*mtx).mtx_type = typ;
    }
}

unsafe extern "win64" fn mtx_destroy_in_situ(mtx: *mut MtxInternalImp) {
    if mtx.is_null() {
        return;
    }
    unsafe {
        (*mtx).count.store(0, Ordering::Relaxed);
        (*mtx).thread_id.store(0, Ordering::Relaxed);
        (*mtx).futex_state.store(0, Ordering::Release);
    }
}

unsafe extern "win64" fn mtx_init(mtx_out: *mut *mut MtxInternalImp, typ: i32) -> i32 {
    if mtx_out.is_null() {
        return THRD_ERROR;
    }
    let boxed = Box::new(MtxInternalImp {
        mtx_type: typ,
        _pad0: 0,
        futex_state: AtomicU32::new(0),
        waiters: AtomicU32::new(0),
        _reserved: [0; 40],
        thread_id: AtomicI32::new(0),
        count: AtomicI32::new(0),
        _tail: [0; 16],
    });
    unsafe { *mtx_out = Box::into_raw(boxed) };
    THRD_SUCCESS
}

unsafe extern "win64" fn mtx_destroy(mtx: *mut MtxInternalImp) {
    if !mtx.is_null() {
        drop(unsafe { Box::from_raw(mtx) });
    }
}

unsafe extern "win64" fn mtx_lock(mtx: *mut MtxInternalImp) -> i32 {
    if mtx.is_null() {
        return THRD_ERROR;
    }
    lock_mtx(unsafe { &*mtx })
}

unsafe extern "win64" fn mtx_trylock(mtx: *mut MtxInternalImp) -> i32 {
    if mtx.is_null() {
        return THRD_ERROR;
    }
    trylock_mtx(unsafe { &*mtx })
}

unsafe extern "win64" fn mtx_unlock(mtx: *mut MtxInternalImp) -> i32 {
    if mtx.is_null() {
        return THRD_ERROR;
    }
    unlock_mtx(unsafe { &*mtx })
}

unsafe extern "win64" fn mtx_current_owns(mtx: *mut MtxInternalImp) -> i32 {
    if mtx.is_null() {
        return 0;
    }
    let m = unsafe { &*mtx };
    if m.count.load(Ordering::Relaxed) > 0 && m.thread_id.load(Ordering::Relaxed) == current_tid() {
        1
    } else {
        0
    }
}

unsafe extern "win64" fn mtx_clear_owner(mtx: *mut MtxInternalImp) {
    if !mtx.is_null() {
        let m = unsafe { &*mtx };
        m.thread_id.store(0, Ordering::Relaxed);
        m.count.store(0, Ordering::Relaxed);
    }
}

unsafe extern "win64" fn mtx_reset_owner(mtx: *mut MtxInternalImp) {
    if !mtx.is_null() {
        let m = unsafe { &*mtx };
        m.thread_id.store(current_tid(), Ordering::Relaxed);
        m.count.store(1, Ordering::Relaxed);
    }
}

unsafe extern "win64" fn cnd_init_in_situ(cnd: *mut CndInternalImp) {
    if !cnd.is_null() {
        unsafe { ptr::write_bytes(cnd, 0, 1) };
    }
}

unsafe extern "win64" fn cnd_destroy_in_situ(_cnd: *mut CndInternalImp) {}

unsafe extern "win64" fn cnd_wait(cnd: *mut CndInternalImp, mtx: *mut MtxInternalImp) -> i32 {
    if cnd.is_null() || mtx.is_null() {
        return THRD_ERROR;
    }
    let c = unsafe { &*cnd };
    let m = unsafe { &*mtx };
    let seq = c.seq.load(Ordering::Acquire);
    let saved_count = m.count.swap(1, Ordering::Relaxed).max(1);
    unlock_mtx(m);
    futex_wait(&c.seq, seq, ptr::null());
    lock_mtx(m);
    m.count.store(saved_count, Ordering::Relaxed);
    THRD_SUCCESS
}

unsafe extern "win64" fn cnd_timedwait(
    cnd: *mut CndInternalImp,
    mtx: *mut MtxInternalImp,
    xt: *const Xtime,
) -> i32 {
    if cnd.is_null() || mtx.is_null() || xt.is_null() {
        return THRD_ERROR;
    }
    let c = unsafe { &*cnd };
    let m = unsafe { &*mtx };
    let target = unsafe { &*xt };
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut now) };
    let mut sec = target.sec.saturating_sub(now.tv_sec);
    let mut nsec = (target.nsec as i64) - now.tv_nsec;
    if nsec < 0 {
        sec -= 1;
        nsec += 1_000_000_000;
    }
    if sec < 0 {
        return THRD_TIMEDOUT;
    }
    let rel = libc::timespec {
        tv_sec: sec,
        tv_nsec: nsec,
    };
    let seq = c.seq.load(Ordering::Acquire);
    let saved_count = m.count.swap(1, Ordering::Relaxed).max(1);
    unlock_mtx(m);
    let rc = futex_wait(&c.seq, seq, &rel);
    let err = if rc < 0 {
        unsafe { *libc::__errno_location() }
    } else {
        0
    };
    lock_mtx(m);
    m.count.store(saved_count, Ordering::Relaxed);
    if rc < 0 && err == libc::ETIMEDOUT {
        THRD_TIMEDOUT
    } else {
        THRD_SUCCESS
    }
}

unsafe extern "win64" fn cnd_signal(cnd: *mut CndInternalImp) -> i32 {
    if cnd.is_null() {
        return THRD_ERROR;
    }
    let c = unsafe { &*cnd };
    c.seq.fetch_add(1, Ordering::Release);
    futex_wake(&c.seq, 1);
    THRD_SUCCESS
}

unsafe extern "win64" fn cnd_broadcast(cnd: *mut CndInternalImp) -> i32 {
    if cnd.is_null() {
        return THRD_ERROR;
    }
    let c = unsafe { &*cnd };
    c.seq.fetch_add(1, Ordering::Release);
    futex_wake(&c.seq, i32::MAX);
    THRD_SUCCESS
}

unsafe extern "win64" fn query_perf_counter() -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec
        .saturating_mul(10_000_000)
        .saturating_add(ts.tv_nsec / 100)
}

unsafe extern "win64" fn query_perf_frequency() -> i64 {
    10_000_000
}

unsafe extern "win64" fn thrd_yield() {
    unsafe { libc::sched_yield() };
}

unsafe extern "win64" fn thrd_id() -> u32 {
    current_tid() as u32
}

unsafe extern "win64" fn thrd_sleep(xt: *const Xtime) {
    if xt.is_null() {
        return;
    }
    let target = unsafe { &*xt };
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut now) };
    let mut sec = target.sec.saturating_sub(now.tv_sec);
    let mut nsec = (target.nsec as i64) - now.tv_nsec;
    if nsec < 0 {
        sec -= 1;
        nsec += 1_000_000_000;
    }
    if sec < 0 {
        return;
    }
    let mut req = libc::timespec {
        tv_sec: sec,
        tv_nsec: nsec,
    };
    let mut rem = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    loop {
        if unsafe { libc::nanosleep(&req, &mut rem) } == 0 {
            break;
        }
        if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
            break;
        }
        req = rem;
    }
}

unsafe extern "win64" fn thrd_hardware_concurrency() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1)
}

unsafe extern "win64" fn xtime_get_ticks() -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
    ts.tv_sec
        .saturating_mul(10_000_000)
        .saturating_add(ts.tv_nsec / 100)
}

unsafe extern "win64" fn xtime_get(xt: *mut Xtime, base: i32) -> i32 {
    if xt.is_null() || base != 1 {
        return 0;
    }
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
    unsafe {
        (*xt).sec = ts.tv_sec;
        (*xt).nsec = ts.tv_nsec as i32;
    }
    1
}

fn remaining_timespec(target: &Xtime) -> Option<libc::timespec> {
    let mut now = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut now) };
    let mut sec = target.sec - now.tv_sec;
    let mut nsec = (target.nsec as i64) - now.tv_nsec;
    if nsec < 0 {
        sec -= 1;
        nsec += 1_000_000_000;
    }
    if sec < 0 || (sec == 0 && nsec <= 0) {
        return None;
    }
    Some(libc::timespec {
        tv_sec: sec,
        tv_nsec: nsec,
    })
}

unsafe extern "win64" fn mtx_timedlock(mtx: *mut MtxInternalImp, xt: *const Xtime) -> i32 {
    if mtx.is_null() {
        return THRD_ERROR;
    }
    if xt.is_null() {
        return unsafe { mtx_lock(mtx) };
    }
    let m = unsafe { &*mtx };
    let target = unsafe { &*xt };
    let tid = current_tid();
    if (m.mtx_type & MTX_RECURSIVE) != 0
        && m.thread_id.load(Ordering::Relaxed) == tid
        && m.count.load(Ordering::Relaxed) > 0
    {
        m.count.fetch_add(1, Ordering::Relaxed);
        return THRD_SUCCESS;
    }
    if m.futex_state
        .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        m.thread_id.store(tid, Ordering::Relaxed);
        m.count.store(1, Ordering::Relaxed);
        return THRD_SUCCESS;
    }
    m.waiters.fetch_add(1, Ordering::AcqRel);
    let acquired = loop {
        let Some(rel) = remaining_timespec(target) else {
            break false;
        };
        let state = m.futex_state.load(Ordering::Relaxed);
        if state == 2
            || (state == 1
                && m.futex_state
                    .compare_exchange(1, 2, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok())
        {
            let rc = futex_wait(&m.futex_state, 2, &rel);
            if rc != 0
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::ETIMEDOUT)
            {
                if m.futex_state
                    .compare_exchange(0, 2, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    break true;
                }
                break false;
            }
        }
        if m.futex_state
            .compare_exchange(0, 2, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            break true;
        }
    };
    m.waiters.fetch_sub(1, Ordering::AcqRel);
    if !acquired {
        return THRD_TIMEDOUT;
    }
    m.thread_id.store(tid, Ordering::Relaxed);
    m.count.store(1, Ordering::Relaxed);
    THRD_SUCCESS
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr: *const c_void = match name {
        "??0_Lockit@std@@QEAA@H@Z" => lockit_ctor as *const c_void,
        "??1_Lockit@std@@QEAA@XZ" => lockit_dtor as *const c_void,
        "_Mtx_destroy_in_situ" => mtx_destroy_in_situ as *const c_void,
        "_Mtx_init_in_situ" => mtx_init_in_situ as *const c_void,
        "_Mtx_init" => mtx_init as *const c_void,
        "_Mtx_destroy" => mtx_destroy as *const c_void,
        "_Mtx_lock" => mtx_lock as *const c_void,
        "_Mtx_trylock" => mtx_trylock as *const c_void,
        "_Mtx_timedlock" => mtx_timedlock as *const c_void,
        "_Mtx_unlock" => mtx_unlock as *const c_void,
        "_Mtx_current_owns" => mtx_current_owns as *const c_void,
        "_Mtx_clear_owner" => mtx_clear_owner as *const c_void,
        "_Mtx_reset_owner" => mtx_reset_owner as *const c_void,
        "_Cnd_init_in_situ" => cnd_init_in_situ as *const c_void,
        "_Cnd_destroy_in_situ" => cnd_destroy_in_situ as *const c_void,
        "_Cnd_wait" => cnd_wait as *const c_void,
        "_Cnd_timedwait" => cnd_timedwait as *const c_void,
        "_Cnd_signal" => cnd_signal as *const c_void,
        "_Cnd_broadcast" => cnd_broadcast as *const c_void,
        "_Query_perf_counter" => query_perf_counter as *const c_void,
        "_Query_perf_frequency" => query_perf_frequency as *const c_void,
        "_Thrd_yield" => thrd_yield as *const c_void,
        "_Thrd_id" => thrd_id as *const c_void,
        "_Thrd_sleep" => thrd_sleep as *const c_void,
        "_Thrd_hardware_concurrency" => thrd_hardware_concurrency as *const c_void,
        "_Xtime_get_ticks" => xtime_get_ticks as *const c_void,
        "xtime_get" => xtime_get as *const c_void,
        _ => return None,
    };
    Some(addr as usize)
}
