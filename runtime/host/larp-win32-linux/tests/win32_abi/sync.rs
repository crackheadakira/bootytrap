use super::*;

#[test]
fn handles_wait_multiple_any_and_all() {
    let ev = unsafe { CreateEventW(null(), 0, 0, null()) };
    let sem = unsafe { CreateSemaphoreW(null(), 0, 2, null()) };
    let mtx = unsafe { CreateMutexW(null(), 1, null()) };
    assert_ne!(ev, 0);
    assert_ne!(sem, 0);
    assert_ne!(mtx, 0);

    let handles = [ev, sem, mtx];
    let waiter_any = std::thread::spawn(move || unsafe {
        WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 0, 5_000)
    });

    std::thread::sleep(Duration::from_millis(20));
    let mut prev_count = -1i32;
    assert_eq!(unsafe { ReleaseSemaphore(sem, 1, &mut prev_count) }, 1);
    assert_eq!(prev_count, 0);

    let res_any = waiter_any.join().expect("waiter_any panicked");
    assert_eq!(res_any, WAIT_OBJECT_0 + 1);
    assert_eq!(unsafe { WaitForSingleObject(sem, 0) }, WAIT_TIMEOUT);

    let finished_all = Arc::new(AtomicBool::new(false));
    let finished_all_worker = Arc::clone(&finished_all);
    let waiter_all = std::thread::spawn(move || {
        let rc =
            unsafe { WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 1, 5_000) };
        finished_all_worker.store(true, Ordering::Release);
        if rc == WAIT_OBJECT_0 {
            assert_eq!(unsafe { ReleaseMutex(mtx) }, 1);
        }
        rc
    });

    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(unsafe { SetEvent(ev) }, 1);
    std::thread::sleep(Duration::from_millis(15));
    assert!(!finished_all.load(Ordering::Acquire));

    assert_eq!(unsafe { ReleaseSemaphore(sem, 1, null_mut()) }, 1);
    std::thread::sleep(Duration::from_millis(15));
    assert!(!finished_all.load(Ordering::Acquire));

    assert_eq!(unsafe { ReleaseMutex(mtx) }, 1);

    let res_all = waiter_all.join().expect("waiter_all panicked");
    assert_eq!(res_all, WAIT_OBJECT_0);
    assert!(finished_all.load(Ordering::Acquire));

    assert_eq!(unsafe { CloseHandle(ev) }, 1);
    assert_eq!(unsafe { CloseHandle(sem) }, 1);
    assert_eq!(unsafe { CloseHandle(mtx) }, 1);
}

struct SrwCvShared {
    srw: UnsafeCell<SrwLock>,
    cv: UnsafeCell<ConditionVariable>,
    ready: AtomicBool,
    payload: AtomicU32,
}

unsafe impl Sync for SrwCvShared {}

#[test]
fn srwlock_and_condvar_in_place() {
    assert_eq!(size_of::<SrwLock>(), 8);
    assert_eq!(size_of::<ConditionVariable>(), 8);

    let shared = Arc::new(SrwCvShared {
        srw: UnsafeCell::new(unsafe { std::mem::zeroed() }),
        cv: UnsafeCell::new(unsafe { std::mem::zeroed() }),
        ready: AtomicBool::new(false),
        payload: AtomicU32::new(0),
    });

    assert_eq!(unsafe { TryAcquireSRWLockExclusive(shared.srw.get()) }, 1);
    assert_eq!(unsafe { TryAcquireSRWLockExclusive(shared.srw.get()) }, 0);
    unsafe { ReleaseSRWLockExclusive(shared.srw.get()) };

    let producer_state = Arc::clone(&shared);
    let producer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        unsafe { AcquireSRWLockExclusive(producer_state.srw.get()) };
        producer_state.payload.store(0x5EED_1234, Ordering::Relaxed);
        producer_state.ready.store(true, Ordering::Release);
        unsafe { ReleaseSRWLockExclusive(producer_state.srw.get()) };
        unsafe { WakeConditionVariable(producer_state.cv.get()) };
    });

    unsafe { AcquireSRWLockExclusive(shared.srw.get()) };
    while !shared.ready.load(Ordering::Acquire) {
        let ok = unsafe { SleepConditionVariableSRW(shared.cv.get(), shared.srw.get(), 5_000, 0) };
        assert_eq!(ok, 1);
    }
    assert_eq!(shared.payload.load(Ordering::Acquire), 0x5EED_1234);
    unsafe { ReleaseSRWLockExclusive(shared.srw.get()) };

    producer.join().expect("producer panicked");

    unsafe { AcquireSRWLockShared(shared.srw.get()) };
    let timed_out = unsafe { SleepConditionVariableSRW(shared.cv.get(), shared.srw.get(), 10, 1) };
    assert_eq!(timed_out, 0);
    unsafe { ReleaseSRWLockShared(shared.srw.get()) };
}

#[test]
fn critical_section_contended_no_deadlock() {
    use larp_win32_linux::kernel_sync::{
        CriticalSection, DeleteCriticalSection, EnterCriticalSection,
        InitializeCriticalSectionAndSpinCount, LeaveCriticalSection,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct SyncCs(CriticalSection);
    unsafe impl Send for SyncCs {}
    unsafe impl Sync for SyncCs {}

    let cs = Arc::new(SyncCs(unsafe { std::mem::zeroed() }));
    unsafe {
        InitializeCriticalSectionAndSpinCount(&cs.0 as *const _ as *mut CriticalSection, 0);
    }
    let counter = Arc::new(AtomicUsize::new(0));
    let mut joins = Vec::new();
    for _ in 0..4 {
        let cs = Arc::clone(&cs);
        let counter = Arc::clone(&counter);
        joins.push(std::thread::spawn(move || {
            for _ in 0..1000 {
                unsafe { EnterCriticalSection(&cs.0 as *const _ as *mut CriticalSection) };
                let v = counter.load(Ordering::Relaxed);
                counter.store(v + 1, Ordering::Relaxed);
                unsafe { LeaveCriticalSection(&cs.0 as *const _ as *mut CriticalSection) };
            }
        }));
    }
    for j in joins {
        j.join().unwrap();
    }
    assert_eq!(counter.load(Ordering::Acquire), 4000);
    unsafe { DeleteCriticalSection(&cs.0 as *const _ as *mut CriticalSection) };
}

#[test]
fn wait_on_address_colliding_bucket_wakes_single() {
    use larp_win32_linux::kernel_sync::{WaitOnAddress, WakeByAddressSingle};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    let slots: Arc<Vec<AtomicU32>> = Arc::new((0..512).map(|_| AtomicU32::new(0)).collect());
    let s1 = Arc::clone(&slots);
    let t1 = std::thread::spawn(move || {
        let expected = 0u32;
        unsafe {
            WaitOnAddress(
                (&s1[0] as *const AtomicU32).cast(),
                (&expected as *const u32).cast(),
                4,
                2_000,
            )
        }
    });
    let s2 = Arc::clone(&slots);
    let t2 = std::thread::spawn(move || {
        let expected = 0u32;
        unsafe {
            WaitOnAddress(
                (&s2[256] as *const AtomicU32).cast(),
                (&expected as *const u32).cast(),
                4,
                2_000,
            )
        }
    });
    std::thread::sleep(std::time::Duration::from_millis(30));
    slots[256].store(1, Ordering::Release);
    unsafe { WakeByAddressSingle((&slots[256] as *const AtomicU32).cast()) };
    assert_eq!(t2.join().unwrap(), 1);
    slots[0].store(1, Ordering::Release);
    unsafe { WakeByAddressSingle((&slots[0] as *const AtomicU32).cast()) };
    assert_eq!(t1.join().unwrap(), 1);
}

#[test]
fn wait_for_multiple_objects_wait_all_atomic() {
    let e1 = unsafe { CreateEventW(null(), 0, 1, null()) };
    let e2 = unsafe { CreateEventW(null(), 1, 0, null()) };
    assert_ne!(e1, 0);
    assert_ne!(e2, 0);

    let waiter = std::thread::spawn(move || {
        let hs = [e1, e2];
        unsafe { WaitForMultipleObjects(2, hs.as_ptr(), 1, 2_000) }
    });
    std::thread::sleep(std::time::Duration::from_millis(40));
    assert_eq!(unsafe { SetEvent(e2) }, 1);
    assert_eq!(waiter.join().unwrap(), WAIT_OBJECT_0);
    assert_eq!(unsafe { WaitForSingleObject(e1, 0) }, WAIT_TIMEOUT);
    assert_eq!(unsafe { CloseHandle(e1) }, 1);
    assert_eq!(unsafe { CloseHandle(e2) }, 1);
}
