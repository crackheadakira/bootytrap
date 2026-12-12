use super::*;

type TpWorkCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
type TpTimerCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
type TpWaitCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void, u32);
type TpSimpleCallback = unsafe extern "win64" fn(*mut c_void, *mut c_void);

struct ThreadPool {
    queue: Arc<(Mutex<VecDeque<Box<dyn FnOnce() + Send>>>, Condvar)>,
}

impl ThreadPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<ThreadPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let queue = Arc::new((
                Mutex::new(VecDeque::<Box<dyn FnOnce() + Send>>::new()),
                Condvar::new(),
            ));
            let workers = (online_cpu_count() as usize).clamp(2, 8);
            for i in 0..workers {
                let q = Arc::clone(&queue);
                let _ = std::thread::Builder::new()
                    .name(format!("win32-tp-{i}"))
                    .spawn(move || {
                        let _ = larp_loader::linux::teb::init_thread_teb();
                        loop {
                            let task = {
                                let (lock, cv) = &*q;
                                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                                while guard.is_empty() {
                                    guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                                }
                                guard.pop_front()
                            };
                            if let Some(job) = task {
                                job();
                            }
                        }
                    });
            }
            ThreadPool { queue }
        })
    }

    fn submit(&self, job: Box<dyn FnOnce() + Send>) {
        let (lock, cv) = &*self.queue;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.push_back(job);
        cv.notify_one();
    }
}

struct TpWork {
    callback: TpWorkCallback,
    context: usize,
    state: Mutex<(usize, usize)>,
    cv: Condvar,
}

struct TpTimerInner {
    due: Option<Instant>,
    period_ms: u32,
    running: usize,
    closed: bool,
}

struct TpTimer {
    callback: TpTimerCallback,
    context: usize,
    state: Mutex<TpTimerInner>,
    cv: Condvar,
}

struct TpWait {
    callback: TpWaitCallback,
    context: usize,
    active: AtomicBool,
    running: AtomicI32,
}

struct TimerScheduler {
    timers: Arc<(Mutex<Vec<Weak<TpTimer>>>, Condvar)>,
}

impl TimerScheduler {
    fn global() -> &'static Self {
        static SCHED: OnceLock<TimerScheduler> = OnceLock::new();
        SCHED.get_or_init(|| {
            let timers = Arc::new((Mutex::new(Vec::<Weak<TpTimer>>::new()), Condvar::new()));
            let shared = Arc::clone(&timers);
            let _ = std::thread::Builder::new()
                .name("win32-tp-timer".to_owned())
                .spawn(move || {
                    loop {
                        let now = Instant::now();
                        let mut next_due: Option<Instant> = None;
                        let mut to_fire: Vec<Arc<TpTimer>> = Vec::new();
                        {
                            let (lock, cv) = &*shared;
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            guard.retain(|w| w.strong_count() > 0);
                            for weak in guard.iter() {
                                if let Some(t) = weak.upgrade() {
                                    let mut st = t.state.lock().unwrap_or_else(|e| e.into_inner());
                                    if st.closed {
                                        continue;
                                    }
                                    if let Some(due) = st.due {
                                        if due <= now {
                                            st.running += 1;
                                            if st.period_ms > 0 {
                                                st.due = Some(
                                                    now + Duration::from_millis(
                                                        st.period_ms as u64,
                                                    ),
                                                );
                                            } else {
                                                st.due = None;
                                            }
                                            to_fire.push(Arc::clone(&t));
                                        } else {
                                            next_due = Some(match next_due {
                                                Some(prev) => prev.min(due),
                                                None => due,
                                            });
                                        }
                                    }
                                }
                            }
                            if to_fire.is_empty() {
                                match next_due {
                                    Some(deadline) => {
                                        let wait =
                                            deadline.saturating_duration_since(Instant::now());
                                        let _ = cv.wait_timeout(
                                            guard,
                                            wait.max(Duration::from_millis(1)),
                                        );
                                    }
                                    None => {
                                        drop(cv.wait(guard));
                                    }
                                }
                                continue;
                            }
                        }
                        for timer in to_fire {
                            let ptr = Arc::as_ptr(&timer) as usize;
                            let cb = timer.callback;
                            let ctx = timer.context;
                            ThreadPool::global().submit(Box::new(move || {
                                unsafe {
                                    cb(std::ptr::null_mut(), ctx as *mut c_void, ptr as *mut c_void)
                                };
                                let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
                                st.running = st.running.saturating_sub(1);
                                if st.running == 0 {
                                    timer.cv.notify_all();
                                }
                            }));
                        }
                    }
                });
            TimerScheduler { timers }
        })
    }

    fn register(&self, timer: &Arc<TpTimer>) {
        let (lock, cv) = &*self.timers;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.push(Arc::downgrade(timer));
        cv.notify_one();
    }

    fn wake(&self) {
        let (lock, cv) = &*self.timers;
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        cv.notify_one();
    }
}

pub(super) unsafe extern "win64" fn create_threadpool_work(
    callback: Option<TpWorkCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> *mut c_void {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let work = Arc::new(TpWork {
        callback: cb,
        context: context as usize,
        state: Mutex::new((0, 0)),
        cv: Condvar::new(),
    });
    Arc::into_raw(work) as *mut c_void
}

pub(super) unsafe extern "win64" fn submit_threadpool_work(work_ptr: *mut c_void) {
    if work_ptr.is_null() {
        return;
    }
    let work = unsafe {
        Arc::increment_strong_count(work_ptr as *const TpWork);
        Arc::from_raw(work_ptr as *const TpWork)
    };
    {
        let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
        st.0 += 1;
    }
    let raw_ptr = work_ptr as usize;
    ThreadPool::global().submit(Box::new(move || {
        {
            let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.0 == 0 {
                return;
            }
            st.0 -= 1;
            st.1 += 1;
        }
        unsafe {
            (work.callback)(
                std::ptr::null_mut(),
                work.context as *mut c_void,
                raw_ptr as *mut c_void,
            )
        };
        let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
        st.1 = st.1.saturating_sub(1);
        if st.0 == 0 && st.1 == 0 {
            work.cv.notify_all();
        }
    }));
}

pub(super) unsafe extern "win64" fn wait_for_threadpool_work_callbacks(
    work_ptr: *mut c_void,
    cancel_pending: i32,
) {
    if work_ptr.is_null() {
        return;
    }
    let work = unsafe { &*(work_ptr as *const TpWork) };
    let mut st = work.state.lock().unwrap_or_else(|e| e.into_inner());
    if cancel_pending != 0 {
        st.0 = 0;
    }
    while st.0 > 0 || st.1 > 0 {
        st = work.cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

pub(super) unsafe extern "win64" fn close_threadpool_work(work_ptr: *mut c_void) {
    if !work_ptr.is_null() {
        unsafe { drop(Arc::from_raw(work_ptr as *const TpWork)) };
    }
}

pub(super) unsafe extern "win64" fn create_threadpool_timer(
    callback: Option<TpTimerCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> *mut c_void {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let timer = Arc::new(TpTimer {
        callback: cb,
        context: context as usize,
        state: Mutex::new(TpTimerInner {
            due: None,
            period_ms: 0,
            running: 0,
            closed: false,
        }),
        cv: Condvar::new(),
    });
    TimerScheduler::global().register(&timer);
    Arc::into_raw(timer) as *mut c_void
}

pub(super) unsafe extern "win64" fn set_threadpool_timer(
    timer_ptr: *mut c_void,
    due_time: *const FileTime,
    ms_period: u32,
    _ms_window_length: u32,
) {
    if timer_ptr.is_null() {
        return;
    }
    let timer = unsafe { &*(timer_ptr as *const TpTimer) };
    let deadline = if due_time.is_null() {
        None
    } else {
        let ft = unsafe { *due_time };
        let raw = (((ft.high_date_time as u64) << 32) | (ft.low_date_time as u64)) as i64;
        if raw < 0 {
            let rel_100ns = raw.unsigned_abs();
            Some(Instant::now() + Duration::from_nanos(rel_100ns.saturating_mul(100)))
        } else if raw == 0 {
            Some(Instant::now())
        } else {
            let (secs, nanos) = filetime_to_unix(ft);
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            let target_ns = (secs as i128) * 1_000_000_000 + (nanos as i128);
            let now_ns = now.as_nanos() as i128;
            let delta = (target_ns - now_ns).max(0) as u64;
            Some(Instant::now() + Duration::from_nanos(delta))
        }
    };
    {
        let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
        st.due = deadline;
        st.period_ms = ms_period;
    }
    TimerScheduler::global().wake();
}

pub(super) unsafe extern "win64" fn is_threadpool_timer_set(timer_ptr: *mut c_void) -> i32 {
    if timer_ptr.is_null() {
        return 0;
    }
    let timer = unsafe { &*(timer_ptr as *const TpTimer) };
    let st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
    i32::from(st.due.is_some())
}

pub(super) unsafe extern "win64" fn wait_for_threadpool_timer_callbacks(
    timer_ptr: *mut c_void,
    cancel_pending: i32,
) {
    if timer_ptr.is_null() {
        return;
    }
    let timer = unsafe { &*(timer_ptr as *const TpTimer) };
    let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
    if cancel_pending != 0 {
        st.due = None;
        st.period_ms = 0;
    }
    while st.running > 0 {
        st = timer.cv.wait(st).unwrap_or_else(|e| e.into_inner());
    }
}

pub(super) unsafe extern "win64" fn close_threadpool_timer(timer_ptr: *mut c_void) {
    if timer_ptr.is_null() {
        return;
    }
    let timer = unsafe { Arc::from_raw(timer_ptr as *const TpTimer) };
    {
        let mut st = timer.state.lock().unwrap_or_else(|e| e.into_inner());
        st.closed = true;
        st.due = None;
    }
    TimerScheduler::global().wake();
}

pub(super) unsafe extern "win64" fn create_threadpool_wait(
    callback: Option<TpWaitCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> *mut c_void {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    let w = Arc::new(TpWait {
        callback: cb,
        context: context as usize,
        active: AtomicBool::new(false),
        running: AtomicI32::new(0),
    });
    Arc::into_raw(w) as *mut c_void
}

pub(super) unsafe extern "win64" fn set_threadpool_wait(
    wait_ptr: *mut c_void,
    handle: *mut c_void,
    timeout: *const FileTime,
) {
    if wait_ptr.is_null() {
        return;
    }
    let w = unsafe {
        Arc::increment_strong_count(wait_ptr as *const TpWait);
        Arc::from_raw(wait_ptr as *const TpWait)
    };
    if handle.is_null() {
        w.active.store(false, Ordering::Release);
        return;
    }
    let timeout_ms = if timeout.is_null() {
        handles::INFINITE
    } else {
        let ft = unsafe { *timeout };
        let raw = (((ft.high_date_time as u64) << 32) | (ft.low_date_time as u64)) as i64;
        if raw < 0 {
            (raw.unsigned_abs() / 10_000).min(u32::MAX as u64) as u32
        } else if raw == 0 {
            0
        } else {
            let (secs, nanos) = filetime_to_unix(ft);
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            let target_ns = (secs as i128) * 1_000_000_000 + (nanos as i128);
            let delta_ms = ((target_ns - now.as_nanos() as i128).max(0) / 1_000_000) as u64;
            delta_ms.min(u32::MAX as u64) as u32
        }
    };
    w.active.store(true, Ordering::Release);
    w.running.fetch_add(1, Ordering::AcqRel);
    let raw_wait = wait_ptr as usize;
    let raw_handle = handle as usize;
    ThreadPool::global().submit(Box::new(move || {
        let res = handles::wait_single(raw_handle, timeout_ms, false);
        if w.active.swap(false, Ordering::AcqRel) {
            unsafe {
                (w.callback)(
                    std::ptr::null_mut(),
                    w.context as *mut c_void,
                    raw_wait as *mut c_void,
                    res,
                )
            };
        }
        w.running.fetch_sub(1, Ordering::AcqRel);
    }));
}

pub(super) unsafe extern "win64" fn wait_for_threadpool_wait_callbacks(
    wait_ptr: *mut c_void,
    cancel_pending: i32,
) {
    if wait_ptr.is_null() {
        return;
    }
    let w = unsafe { &*(wait_ptr as *const TpWait) };
    if cancel_pending != 0 {
        w.active.store(false, Ordering::Release);
    }
    while w.running.load(Ordering::Acquire) > 0 {
        std::thread::yield_now();
    }
}

pub(super) unsafe extern "win64" fn close_threadpool_wait(wait_ptr: *mut c_void) {
    if !wait_ptr.is_null() {
        let w = unsafe { Arc::from_raw(wait_ptr as *const TpWait) };
        w.active.store(false, Ordering::Release);
        drop(w);
    }
}

pub(super) unsafe extern "win64" fn try_submit_threadpool_callback(
    callback: Option<TpSimpleCallback>,
    context: *mut c_void,
    _env: *mut c_void,
) -> i32 {
    let Some(cb) = callback else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let ctx = context as usize;
    ThreadPool::global().submit(Box::new(move || {
        unsafe { cb(std::ptr::null_mut(), ctx as *mut c_void) };
    }));
    1
}

pub(super) unsafe extern "win64" fn callback_may_run_long(_instance: *mut c_void) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn disassociate_current_thread_from_callback(_instance: *mut c_void) {}
