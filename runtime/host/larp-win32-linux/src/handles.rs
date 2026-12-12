use std::any::Any;
use std::cell::Cell;
use std::collections::VecDeque;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use larp_loader::linux::teb::set_last_error;

pub const INVALID_HANDLE_VALUE: usize = usize::MAX;
pub const CURRENT_PROCESS_HANDLE: usize = usize::MAX;
pub const CURRENT_THREAD_HANDLE: usize = usize::MAX - 1;

pub const WAIT_OBJECT_0: u32 = 0x0000_0000;
pub const WAIT_ABANDONED_0: u32 = 0x0000_0080;
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
pub const INFINITE: u32 = 0xFFFF_FFFF;

const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_NOT_OWNER: u32 = 288;
const ERROR_TOO_MANY_POSTS: u32 = 298;
const DUPLICATE_CLOSE_SOURCE: u32 = 0x0000_0001;
const THREAD_POLL_SLICE_NS: u64 = 5_000_000;

pub enum WaitKind {
    Event {
        manual_reset: bool,
        signaled: AtomicBool,
    },
    Mutex {
        owner_tid: AtomicU32,
        recursion: AtomicU32,
    },
    Semaphore {
        count: AtomicI32,
        max_count: i32,
    },
    Thread(Arc<larp_loader::linux::threads::ThreadObject>),
    Timer {
        manual_reset: bool,
        signaled: AtomicBool,
        due_ns: AtomicU64,
        period_ms: AtomicU32,
    },
}

const WAITER_ACTIVE: u32 = u32::MAX;
const WAITER_DONE: u32 = u32::MAX - 1;

struct WaiterState {
    futex: AtomicU32,
    pulsed_index: AtomicU32,
}

impl WaiterState {
    fn new(allow_pulse: bool) -> Self {
        Self {
            futex: AtomicU32::new(0),
            pulsed_index: AtomicU32::new(if allow_pulse {
                WAITER_ACTIVE
            } else {
                WAITER_DONE
            }),
        }
    }
}

pub struct WaitEntry {
    pub kind: WaitKind,
    state_lock: Mutex<()>,
    waiters: Mutex<Vec<(Arc<WaiterState>, u32)>>,
}

impl WaitEntry {
    pub fn new(kind: WaitKind) -> Self {
        Self {
            kind,
            state_lock: Mutex::new(()),
            waiters: Mutex::new(Vec::new()),
        }
    }

    fn register_waiter(&self, waiter: &Arc<WaiterState>, index: u32) {
        let mut list = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        list.push((Arc::clone(waiter), index));
    }

    fn unregister_waiter(&self, waiter: &Arc<WaiterState>) {
        let mut list = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = list.iter().position(|(w, _)| Arc::ptr_eq(w, waiter)) {
            list.swap_remove(pos);
        }
    }
}

#[derive(Clone)]
enum HandleSlot {
    Wait(Arc<WaitEntry>),
    Custom(Arc<dyn Any + Send + Sync>),
}

struct SlotEntry {
    generation: u16,
    slot: Option<HandleSlot>,
}

const INDEX_OFFSET: usize = 0x41;
const INDEX_MASK: usize = 0x3_FFFF;
const GEN_SHIFT: usize = 18;
const GEN_MASK: u16 = 0x7FF;

struct HandleTable {
    slots: Vec<SlotEntry>,
    free: VecDeque<usize>,
}

impl HandleTable {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free: VecDeque::new(),
        }
    }

    fn insert(&mut self, slot: HandleSlot) -> usize {
        if let Some(idx) = self.free.pop_front() {
            let entry = &mut self.slots[idx];
            entry.slot = Some(slot);
            return encode_handle(idx, entry.generation);
        }
        let idx = self.slots.len();
        self.slots.push(SlotEntry {
            generation: 0,
            slot: Some(slot),
        });
        encode_handle(idx, 0)
    }

    fn get(&self, handle: usize) -> Option<&HandleSlot> {
        let (idx, generation) = decode_handle(handle)?;
        let entry = self.slots.get(idx)?;
        if entry.generation != generation {
            return None;
        }
        entry.slot.as_ref()
    }

    fn remove(&mut self, handle: usize) -> bool {
        let Some((idx, generation)) = decode_handle(handle) else {
            return false;
        };
        let Some(entry) = self.slots.get_mut(idx) else {
            return false;
        };
        if entry.generation != generation {
            return false;
        }
        if entry.slot.take().is_some() {
            entry.generation = entry.generation.wrapping_add(1) & GEN_MASK;
            self.free.push_back(idx);
            true
        } else {
            false
        }
    }
}

static HANDLE_TABLE: LazyLock<RwLock<HandleTable>> =
    LazyLock::new(|| RwLock::new(HandleTable::new()));

fn encode_handle(index: usize, generation: u16) -> usize {
    let raw_idx = (index + INDEX_OFFSET) & INDEX_MASK;
    (((generation as usize) << GEN_SHIFT) | raw_idx) << 2
}

fn decode_handle(handle: usize) -> Option<(usize, u16)> {
    if handle < 0x104
        || handle == INVALID_HANDLE_VALUE
        || handle == CURRENT_THREAD_HANDLE
        || (handle & 3) != 0
    {
        return None;
    }
    let shifted = handle >> 2;
    let raw_idx = shifted & INDEX_MASK;
    let generation = (shifted >> GEN_SHIFT) as u16;
    if generation > GEN_MASK || shifted >> (GEN_SHIFT + 11) != 0 {
        return None;
    }
    let idx = raw_idx.checked_sub(INDEX_OFFSET)?;
    Some((idx, generation))
}

pub(crate) fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000_000)
        .saturating_add(ts.tv_nsec as u64)
}

thread_local! {
    static CACHED_TID: Cell<u32> = const { Cell::new(0) };
}

#[inline]
pub fn current_tid() -> u32 {
    CACHED_TID
        .try_with(|c| {
            let tid = c.get();
            if tid != 0 {
                tid
            } else {
                let tid = unsafe { libc::syscall(libc::SYS_gettid) as u32 };
                c.set(tid);
                tid
            }
        })
        .unwrap_or_else(|_| unsafe { libc::syscall(libc::SYS_gettid) as u32 })
}

const FUTEX_WAIT_PRIVATE: libc::c_int = libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG;
const FUTEX_WAKE_PRIVATE: libc::c_int = libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG;

pub fn futex_wait(word: &AtomicU32, expected: u32, timeout_ns: Option<u64>) -> i32 {
    let ts = timeout_ns.map(|ns| libc::timespec {
        tv_sec: (ns / 1_000_000_000) as libc::time_t,
        tv_nsec: (ns % 1_000_000_000) as libc::c_long,
    });
    let ts_ptr = match &ts {
        Some(t) => ptr::from_ref(t),
        None => ptr::null(),
    };
    let rc = unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            FUTEX_WAIT_PRIVATE,
            expected,
            ts_ptr,
            ptr::null::<u32>(),
            0u32,
        )
    };
    if rc == 0 {
        0
    } else {
        let err = std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EINVAL);
        -err
    }
}

pub fn futex_wake(word: &AtomicU32, count: i32) {
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word.as_ptr(),
            FUTEX_WAKE_PRIVATE,
            count,
            ptr::null::<libc::timespec>(),
            ptr::null::<u32>(),
            0u32,
        );
    }
}

pub fn insert_wait(kind: WaitKind) -> usize {
    insert_wait_entry(Arc::new(WaitEntry::new(kind)))
}

pub(crate) fn insert_wait_entry(entry: Arc<WaitEntry>) -> usize {
    let mut table = HANDLE_TABLE.write().unwrap_or_else(|e| e.into_inner());
    table.insert(HandleSlot::Wait(entry))
}

pub fn get_wait(handle: usize) -> Option<Arc<WaitEntry>> {
    let table = HANDLE_TABLE.read().unwrap_or_else(|e| e.into_inner());
    match table.get(handle)? {
        HandleSlot::Wait(entry) => Some(Arc::clone(entry)),
        HandleSlot::Custom(_) => None,
    }
}

pub fn signal_wait(entry: &WaitEntry) {
    let targets: Vec<Arc<WaiterState>> = {
        let list = entry.waiters.lock().unwrap_or_else(|e| e.into_inner());
        list.iter()
            .filter(|(w, _)| w.futex.swap(1, Ordering::AcqRel) == 0)
            .map(|(w, _)| Arc::clone(w))
            .collect()
    };
    for waiter in targets {
        futex_wake(&waiter.futex, 1);
    }
}

pub fn set_event_entry(entry: &WaitEntry) -> bool {
    let _guard = entry.state_lock.lock().unwrap_or_else(|e| e.into_inner());
    let WaitKind::Event { signaled, .. } = &entry.kind else {
        return false;
    };
    signaled.store(true, Ordering::Release);
    drop(_guard);
    signal_wait(entry);
    true
}

pub fn reset_event_entry(entry: &WaitEntry) -> bool {
    let _guard = entry.state_lock.lock().unwrap_or_else(|e| e.into_inner());
    let WaitKind::Event { signaled, .. } = &entry.kind else {
        return false;
    };
    signaled.store(false, Ordering::Release);
    true
}

pub fn pulse_event_entry(entry: &WaitEntry) -> bool {
    let manual_reset = {
        let _guard = entry.state_lock.lock().unwrap_or_else(|e| e.into_inner());
        let WaitKind::Event {
            manual_reset,
            signaled,
        } = &entry.kind
        else {
            return false;
        };
        signaled.store(false, Ordering::Release);
        *manual_reset
    };
    let list = entry.waiters.lock().unwrap_or_else(|e| e.into_inner());
    for (waiter, idx) in list.iter() {
        if waiter
            .pulsed_index
            .compare_exchange(WAITER_ACTIVE, *idx, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            waiter.futex.store(1, Ordering::Release);
            futex_wake(&waiter.futex, 1);
            if !manual_reset {
                break;
            }
        }
    }
    true
}

pub fn release_mutex_entry(entry: &WaitEntry, tid: u32) -> Result<(), u32> {
    let wake = {
        let _guard = entry.state_lock.lock().unwrap_or_else(|e| e.into_inner());
        let WaitKind::Mutex {
            owner_tid,
            recursion,
        } = &entry.kind
        else {
            return Err(ERROR_INVALID_HANDLE);
        };
        if owner_tid.load(Ordering::Acquire) != tid {
            return Err(ERROR_NOT_OWNER);
        }
        if recursion.fetch_sub(1, Ordering::Relaxed) == 1 {
            owner_tid.store(0, Ordering::Release);
            true
        } else {
            false
        }
    };
    if wake {
        signal_wait(entry);
    }
    Ok(())
}

pub fn release_semaphore_entry(entry: &WaitEntry, release_count: i32) -> Result<i32, u32> {
    let prev = {
        let _guard = entry.state_lock.lock().unwrap_or_else(|e| e.into_inner());
        let WaitKind::Semaphore { count, max_count } = &entry.kind else {
            return Err(ERROR_INVALID_HANDLE);
        };
        let cur = count.load(Ordering::Acquire);
        let Some(next) = cur.checked_add(release_count) else {
            return Err(ERROR_TOO_MANY_POSTS);
        };
        if next > *max_count {
            return Err(ERROR_TOO_MANY_POSTS);
        }
        count.store(next, Ordering::Release);
        cur
    };
    signal_wait(entry);
    Ok(prev)
}

pub fn set_timer_entry(entry: &WaitEntry, target_ns: u64, period: u32) -> bool {
    {
        let _guard = entry.state_lock.lock().unwrap_or_else(|e| e.into_inner());
        let WaitKind::Timer {
            signaled,
            due_ns,
            period_ms,
            ..
        } = &entry.kind
        else {
            return false;
        };
        signaled.store(false, Ordering::Release);
        period_ms.store(period, Ordering::Release);
        due_ns.store(target_ns.max(1), Ordering::Release);
    }
    signal_wait(entry);
    true
}

pub fn cancel_timer_entry(entry: &WaitEntry) -> bool {
    let _guard = entry.state_lock.lock().unwrap_or_else(|e| e.into_inner());
    let WaitKind::Timer {
        due_ns, period_ms, ..
    } = &entry.kind
    else {
        return false;
    };
    due_ns.store(0, Ordering::Release);
    period_ms.store(0, Ordering::Release);
    true
}

pub fn insert_thread_wait(obj: Arc<larp_loader::linux::threads::ThreadObject>) -> usize {
    let entry = Arc::new(WaitEntry::new(WaitKind::Thread(Arc::clone(&obj))));
    let weak = Arc::downgrade(&entry);
    obj.add_exit_callback(Box::new(move || {
        if let Some(e) = weak.upgrade() {
            signal_wait(&e);
        }
    }));
    insert_wait_entry(entry)
}

pub fn insert_custom<T: Send + Sync + 'static>(val: Arc<T>) -> usize {
    let mut table = HANDLE_TABLE.write().unwrap_or_else(|e| e.into_inner());
    table.insert(HandleSlot::Custom(val))
}

pub fn get_custom<T: Send + Sync + 'static>(handle: usize) -> Option<Arc<T>> {
    let table = HANDLE_TABLE.read().unwrap_or_else(|e| e.into_inner());
    let arc = match table.get(handle)? {
        HandleSlot::Custom(any) => Arc::clone(any),
        HandleSlot::Wait(_) => return None,
    };
    Arc::downcast::<T>(arc).ok()
}

pub fn close(handle: usize) -> bool {
    let mut table = HANDLE_TABLE.write().unwrap_or_else(|e| e.into_inner());
    table.remove(handle)
}

pub fn duplicate(handle: usize) -> Option<usize> {
    if handle == CURRENT_PROCESS_HANDLE {
        return Some(handle);
    }
    if handle == CURRENT_THREAD_HANDLE {
        let obj = larp_loader::linux::threads::current_or_register_thread();
        return Some(insert_thread_wait(obj));
    }
    let mut table = HANDLE_TABLE.write().unwrap_or_else(|e| e.into_inner());
    let cloned = table.get(handle)?.clone();
    Some(table.insert(cloned))
}

fn refresh_timer(entry: &WaitEntry) -> bool {
    if let WaitKind::Timer {
        manual_reset,
        signaled,
        due_ns,
        period_ms,
    } = &entry.kind
    {
        let due = due_ns.load(Ordering::Acquire);
        if due != 0 {
            let now = monotonic_ns();
            if now >= due {
                let period = period_ms.load(Ordering::Acquire);
                let next_due = if period > 0 {
                    let period_ns = u64::from(period).saturating_mul(1_000_000);
                    let mut next = due.saturating_add(period_ns);
                    if next <= now {
                        let missed = (now - next) / period_ns + 1;
                        next = next.saturating_add(missed.saturating_mul(period_ns));
                    }
                    next
                } else {
                    0
                };
                if due_ns
                    .compare_exchange(due, next_due, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    signaled.store(true, Ordering::Release);
                    return *manual_reset;
                }
            }
        }
    }
    false
}

fn is_ready_locked(entry: &WaitEntry, tid: u32, wake_timer: &mut bool) -> bool {
    match &entry.kind {
        WaitKind::Event { signaled, .. } => signaled.load(Ordering::Acquire),
        WaitKind::Mutex { owner_tid, .. } => {
            let owner = owner_tid.load(Ordering::Acquire);
            owner == 0 || owner == tid
        }
        WaitKind::Semaphore { count, .. } => count.load(Ordering::Acquire) > 0,
        WaitKind::Thread(thread_obj) => thread_obj.exited.load(Ordering::Acquire),
        WaitKind::Timer { signaled, .. } => {
            if refresh_timer(entry) {
                *wake_timer = true;
            }
            signaled.load(Ordering::Acquire)
        }
    }
}

fn consume_locked(entry: &WaitEntry, tid: u32) {
    match &entry.kind {
        WaitKind::Event {
            manual_reset,
            signaled,
        }
        | WaitKind::Timer {
            manual_reset,
            signaled,
            ..
        } => {
            if !*manual_reset {
                signaled.store(false, Ordering::Release);
            }
        }
        WaitKind::Mutex {
            owner_tid,
            recursion,
        } => {
            if owner_tid.load(Ordering::Acquire) == tid {
                recursion.fetch_add(1, Ordering::Relaxed);
            } else {
                owner_tid.store(tid, Ordering::Release);
                recursion.store(1, Ordering::Relaxed);
            }
        }
        WaitKind::Semaphore { count, .. } => {
            count.fetch_sub(1, Ordering::AcqRel);
        }
        WaitKind::Thread(_) => {}
    }
}

fn try_acquire(entry: &WaitEntry, tid: u32) -> bool {
    let mut wake_timer = false;
    let acquired = {
        let _guard = entry.state_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !is_ready_locked(entry, tid, &mut wake_timer) {
            false
        } else {
            consume_locked(entry, tid);
            true
        }
    };
    if wake_timer {
        signal_wait(entry);
    }
    acquired
}

fn try_acquire_any(entries: &[Arc<WaitEntry>], tid: u32) -> Option<u32> {
    for (idx, entry) in entries.iter().enumerate() {
        if try_acquire(entry, tid) {
            return Some(WAIT_OBJECT_0 + idx as u32);
        }
    }
    None
}

fn try_acquire_all(entries: &[Arc<WaitEntry>], order: &[usize], tid: u32) -> bool {
    let mut timers_to_wake = Vec::new();
    let acquired = {
        let mut guards = Vec::with_capacity(order.len());
        for &idx in order {
            guards.push(
                entries[idx]
                    .state_lock
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()),
            );
        }
        let mut all_ready = true;
        for &idx in order {
            let mut wake_timer = false;
            let ready = is_ready_locked(&entries[idx], tid, &mut wake_timer);
            if wake_timer {
                timers_to_wake.push(idx);
            }
            if !ready {
                all_ready = false;
            }
        }
        if all_ready {
            for &idx in order {
                consume_locked(&entries[idx], tid);
            }
        }
        all_ready
    };
    for idx in timers_to_wake {
        signal_wait(&entries[idx]);
    }
    acquired
}

pub fn wait_single(handle: usize, timeout_ms: u32, alertable: bool) -> u32 {
    wait_multiple(&[handle], false, timeout_ms, alertable)
}

pub fn wait_multiple(handles: &[usize], wait_all: bool, timeout_ms: u32, _alertable: bool) -> u32 {
    if handles.is_empty() || handles.len() > 64 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return WAIT_FAILED;
    }

    let mut entries = Vec::with_capacity(handles.len());
    for &h in handles {
        let Some(entry) = get_wait(h) else {
            set_last_error(ERROR_INVALID_HANDLE);
            return WAIT_FAILED;
        };
        entries.push(entry);
    }

    let canonical_order = if wait_all {
        let mut pairs: Vec<(usize, usize)> = entries
            .iter()
            .enumerate()
            .map(|(i, e)| (Arc::as_ptr(e) as usize, i))
            .collect();
        pairs.sort_unstable_by_key(|&(ptr, _)| ptr);
        for w in pairs.windows(2) {
            if w[0].0 == w[1].0 {
                set_last_error(ERROR_INVALID_PARAMETER);
                return WAIT_FAILED;
            }
        }
        pairs.into_iter().map(|(_, i)| i).collect::<Vec<_>>()
    } else {
        Vec::new()
    };

    let tid = current_tid();
    if wait_all {
        if try_acquire_all(&entries, &canonical_order, tid) {
            return WAIT_OBJECT_0;
        }
    } else if let Some(res) = try_acquire_any(&entries, tid) {
        return res;
    }

    if timeout_ms == 0 {
        return WAIT_TIMEOUT;
    }

    let deadline_ns = if timeout_ms == INFINITE {
        None
    } else {
        Some(monotonic_ns().saturating_add(u64::from(timeout_ms).saturating_mul(1_000_000)))
    };

    let has_thread = entries
        .iter()
        .any(|e| matches!(e.kind, WaitKind::Thread(_)));
    let waiter = Arc::new(WaiterState::new(!wait_all));
    for (idx, entry) in entries.iter().enumerate() {
        entry.register_waiter(&waiter, idx as u32);
    }

    let result = loop {
        waiter.futex.store(0, Ordering::SeqCst);
        if !wait_all {
            let pulsed = waiter.pulsed_index.load(Ordering::Acquire);
            if pulsed < 64 {
                break WAIT_OBJECT_0 + pulsed;
            }
        }
        if wait_all {
            if try_acquire_all(&entries, &canonical_order, tid) {
                break WAIT_OBJECT_0;
            }
        } else if let Some(res) = try_acquire_any(&entries, tid) {
            let _ = waiter.pulsed_index.compare_exchange(
                WAITER_ACTIVE,
                WAITER_DONE,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            break res;
        }

        let now = monotonic_ns();
        let mut sleep_ns = match deadline_ns {
            Some(dl) => {
                if now >= dl {
                    let _ = waiter.pulsed_index.compare_exchange(
                        WAITER_ACTIVE,
                        WAITER_DONE,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    break WAIT_TIMEOUT;
                }
                Some(dl - now)
            }
            None => None,
        };

        for entry in &entries {
            if let WaitKind::Timer { due_ns, .. } = &entry.kind {
                let due = due_ns.load(Ordering::Acquire);
                if due != 0 {
                    let rem = due.saturating_sub(now).max(1);
                    sleep_ns = Some(sleep_ns.map_or(rem, |cur| cur.min(rem)));
                }
            }
        }

        if has_thread {
            sleep_ns =
                Some(sleep_ns.map_or(THREAD_POLL_SLICE_NS, |cur| cur.min(THREAD_POLL_SLICE_NS)));
        }

        let _ = futex_wait(&waiter.futex, 0, sleep_ns);
    };

    for entry in &entries {
        entry.unregister_waiter(&waiter);
    }
    result
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn CloseHandle(handle: usize) -> i32 {
    if close(handle) {
        1
    } else {
        set_last_error(ERROR_INVALID_HANDLE);
        0
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn DuplicateHandle(
    _src_process: usize,
    src_handle: usize,
    _dst_process: usize,
    dst_handle: *mut usize,
    _desired_access: u32,
    _inherit: i32,
    options: u32,
) -> i32 {
    if dst_handle.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(new_handle) = duplicate(src_handle) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    unsafe {
        *dst_handle = new_handle;
    }
    if (options & DUPLICATE_CLOSE_SOURCE) != 0 {
        close(src_handle);
    }
    1
}

pub fn resolve(name: &str) -> Option<usize> {
    match name {
        "CloseHandle" => Some(CloseHandle as *const () as usize),
        "DuplicateHandle" => Some(DuplicateHandle as *const () as usize),
        _ => None,
    }
}
