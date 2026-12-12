use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::mem::{align_of, size_of};
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

const EINVAL: i32 = 22;
const ENOMEM: i32 = 12;

#[repr(transparent)]
struct SyncCell<T>(UnsafeCell<T>);

unsafe impl<T> Sync for SyncCell<T> {}

impl<T> SyncCell<T> {
    const fn new(val: T) -> Self {
        Self(UnsafeCell::new(val))
    }

    fn get(&self) -> *mut T {
        self.0.get()
    }
}

thread_local! {
    static UCRT_ERRNO: UnsafeCell<i32> = const { UnsafeCell::new(0) };
}

pub fn linux_errno_to_ucrt(err: i32) -> i32 {
    if (0..=34).contains(&err) {
        return err;
    }
    match err {
        libc::EDEADLK => 36,
        libc::ENAMETOOLONG => 38,
        libc::ENOLCK => 39,
        libc::ENOSYS => 40,
        libc::ENOTEMPTY => 41,
        libc::EILSEQ => 42,
        libc::EADDRINUSE => 100,
        libc::EADDRNOTAVAIL => 101,
        libc::EAFNOSUPPORT => 102,
        libc::EALREADY => 103,
        libc::EBADMSG => 104,
        libc::ECANCELED => 105,
        libc::ECONNABORTED => 106,
        libc::ECONNREFUSED => 107,
        libc::ECONNRESET => 108,
        libc::EDESTADDRREQ => 109,
        libc::EHOSTUNREACH => 110,
        libc::EIDRM => 111,
        libc::EINPROGRESS => 112,
        libc::EISCONN => 113,
        libc::ELOOP => 114,
        libc::EMSGSIZE => 115,
        libc::ENETDOWN => 116,
        libc::ENETRESET => 117,
        libc::ENETUNREACH => 118,
        libc::ENOBUFS => 119,
        libc::ENODATA => 120,
        libc::ENOLINK => 121,
        libc::ENOMSG => 122,
        libc::ENOPROTOOPT => 123,
        libc::ENOSR => 124,
        libc::ENOSTR => 125,
        libc::ENOTCONN => 126,
        libc::ENOTRECOVERABLE => 127,
        libc::ENOTSOCK => 128,
        libc::EOPNOTSUPP => 129,
        libc::EOVERFLOW => 132,
        libc::EOWNERDEAD => 133,
        libc::EPROTO => 134,
        libc::EPROTONOSUPPORT => 135,
        libc::EPROTOTYPE => 136,
        libc::ETIME => 137,
        libc::ETIMEDOUT => 138,
        libc::ETXTBSY => 139,
        other => other,
    }
}

pub fn set_ucrt_errno(err: i32) {
    UCRT_ERRNO.with(|slot| unsafe {
        *slot.get() = err;
    });
}

pub fn get_ucrt_errno() -> i32 {
    UCRT_ERRNO.with(|slot| unsafe { *slot.get() })
}

#[repr(C)]
struct AlignedHeader {
    raw: *mut c_void,
    size: usize,
}

#[repr(C)]
struct OnexitTable {
    first: *mut usize,
    last: *mut usize,
    end: *mut usize,
}

struct NarrowProcessArgs {
    argc: SyncCell<i32>,
    argv_ptr: SyncCell<*mut *mut u8>,
    cmdline_ptr: SyncCell<*mut u8>,
    _ptrs: Vec<*mut u8>,
    _bufs: Vec<Vec<u8>>,
    _cmdline: Vec<u8>,
}

unsafe impl Sync for NarrowProcessArgs {}
unsafe impl Send for NarrowProcessArgs {}

struct WideProcessArgs {
    wargv_ptr: SyncCell<*mut *mut u16>,
    wcmdline_ptr: SyncCell<*mut u16>,
    _ptrs: Vec<*mut u16>,
    _bufs: Vec<Vec<u16>>,
    _wcmdline: Vec<u16>,
}

unsafe impl Sync for WideProcessArgs {}
unsafe impl Send for WideProcessArgs {}

struct NarrowEnv {
    env_ptr: *mut *mut u8,
    _ptrs: Vec<*mut u8>,
    _bufs: Vec<Vec<u8>>,
}

unsafe impl Sync for NarrowEnv {}
unsafe impl Send for NarrowEnv {}

struct WideEnv {
    env_ptr: *mut *mut u16,
    _ptrs: Vec<*mut u16>,
    _bufs: Vec<Vec<u16>>,
}

unsafe impl Sync for WideEnv {}
unsafe impl Send for WideEnv {}

static NARROW_ARGS: LazyLock<NarrowProcessArgs> = LazyLock::new(|| {
    let mut bufs: Vec<Vec<u8>> = std::env::args()
        .map(|s| {
            let mut b = s.into_bytes();
            b.push(0);
            b
        })
        .collect();
    if bufs.is_empty() {
        bufs.push(b"game.exe\0".to_vec());
    }
    let argc = bufs.len() as i32;
    let mut ptrs: Vec<*mut u8> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
    ptrs.push(ptr::null_mut());
    let argv_ptr = ptrs.as_mut_ptr();
    let mut cmdline: Vec<u8> = std::env::args().collect::<Vec<_>>().join(" ").into_bytes();
    cmdline.push(0);
    let cmdline_ptr = cmdline.as_mut_ptr();
    NarrowProcessArgs {
        argc: SyncCell::new(argc),
        argv_ptr: SyncCell::new(argv_ptr),
        cmdline_ptr: SyncCell::new(cmdline_ptr),
        _ptrs: ptrs,
        _bufs: bufs,
        _cmdline: cmdline,
    }
});

static WIDE_ARGS: LazyLock<WideProcessArgs> = LazyLock::new(|| {
    let mut bufs: Vec<Vec<u16>> = std::env::args()
        .map(|s| {
            let mut w: Vec<u16> = s.encode_utf16().collect();
            w.push(0);
            w
        })
        .collect();
    if bufs.is_empty() {
        let mut w: Vec<u16> = "game.exe".encode_utf16().collect();
        w.push(0);
        bufs.push(w);
    }
    let mut ptrs: Vec<*mut u16> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
    ptrs.push(ptr::null_mut());
    let wargv_ptr = ptrs.as_mut_ptr();
    let mut wcmdline: Vec<u16> = std::env::args()
        .collect::<Vec<_>>()
        .join(" ")
        .encode_utf16()
        .collect();
    wcmdline.push(0);
    let wcmdline_ptr = wcmdline.as_mut_ptr();
    WideProcessArgs {
        wargv_ptr: SyncCell::new(wargv_ptr),
        wcmdline_ptr: SyncCell::new(wcmdline_ptr),
        _ptrs: ptrs,
        _bufs: bufs,
        _wcmdline: wcmdline,
    }
});

static NARROW_ENV: LazyLock<NarrowEnv> = LazyLock::new(|| {
    let mut bufs: Vec<Vec<u8>> = std::env::vars()
        .map(|(k, v)| {
            let mut b = format!("{k}={v}").into_bytes();
            b.push(0);
            b
        })
        .collect();
    let mut ptrs: Vec<*mut u8> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
    ptrs.push(ptr::null_mut());
    let env_ptr = ptrs.as_mut_ptr();
    NarrowEnv {
        env_ptr,
        _ptrs: ptrs,
        _bufs: bufs,
    }
});

static WIDE_ENV: LazyLock<WideEnv> = LazyLock::new(|| {
    let mut bufs: Vec<Vec<u16>> = std::env::vars()
        .map(|(k, v)| {
            let mut w: Vec<u16> = format!("{k}={v}").encode_utf16().collect();
            w.push(0);
            w
        })
        .collect();
    let mut ptrs: Vec<*mut u16> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
    ptrs.push(ptr::null_mut());
    let env_ptr = ptrs.as_mut_ptr();
    WideEnv {
        env_ptr,
        _ptrs: ptrs,
        _bufs: bufs,
    }
});

static ATEXIT_LIST: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static AT_QUICK_EXIT_LIST: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static ONEXIT_TABLE_LOCK: Mutex<()> = Mutex::new(());
static TLS_ATEXIT_CALLBACK: AtomicUsize = AtomicUsize::new(0);
static INVALID_PARAM_HANDLER: AtomicUsize = AtomicUsize::new(0);
static NEW_HANDLER: AtomicUsize = AtomicUsize::new(0);
static NEW_MODE: AtomicI32 = AtomicI32::new(0);
static APP_TYPE: AtomicI32 = AtomicI32::new(0);
static COMMODE: SyncCell<i32> = SyncCell::new(0);
static FMODE: SyncCell<i32> = SyncCell::new(0x4000);

unsafe extern "win64" fn win_malloc(size: usize) -> *mut c_void {
    let ptr = unsafe { libc::malloc(size.max(1)) };
    if ptr.is_null() {
        set_ucrt_errno(ENOMEM);
    }
    ptr
}

unsafe extern "win64" fn win_calloc(count: usize, size: usize) -> *mut c_void {
    let ptr = unsafe { libc::calloc(count.max(1), size.max(1)) };
    if ptr.is_null() {
        set_ucrt_errno(ENOMEM);
    }
    ptr
}

unsafe extern "win64" fn win_realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    if ptr.is_null() {
        return unsafe { win_malloc(size) };
    }
    if size == 0 {
        unsafe { libc::free(ptr) };
        return ptr::null_mut();
    }
    let out = unsafe { libc::realloc(ptr, size) };
    if out.is_null() {
        set_ucrt_errno(ENOMEM);
    }
    out
}

unsafe extern "win64" fn win_free(ptr: *mut c_void) {
    if !ptr.is_null() {
        unsafe { libc::free(ptr) };
    }
}

unsafe extern "win64" fn win_msize(ptr: *mut c_void) -> usize {
    if ptr.is_null() {
        set_ucrt_errno(EINVAL);
        return usize::MAX;
    }
    unsafe { libc::malloc_usable_size(ptr) }
}

unsafe extern "win64" fn win_recalloc(ptr: *mut c_void, count: usize, size: usize) -> *mut c_void {
    let Some(new_size) = count.checked_mul(size) else {
        set_ucrt_errno(ENOMEM);
        return ptr::null_mut();
    };
    if ptr.is_null() {
        return unsafe { win_calloc(count, size) };
    }
    if new_size == 0 {
        unsafe { libc::free(ptr) };
        return ptr::null_mut();
    }
    let old_size = unsafe { libc::malloc_usable_size(ptr) };
    let new_ptr = unsafe { libc::realloc(ptr, new_size) };
    if new_ptr.is_null() {
        set_ucrt_errno(ENOMEM);
        return ptr::null_mut();
    }
    if new_size > old_size {
        unsafe { ptr::write_bytes((new_ptr as *mut u8).add(old_size), 0, new_size - old_size) };
    }
    new_ptr
}

unsafe extern "win64" fn win_aligned_malloc(size: usize, alignment: usize) -> *mut c_void {
    if alignment == 0 || !alignment.is_power_of_two() {
        set_ucrt_errno(EINVAL);
        return ptr::null_mut();
    }
    let eff_align = alignment.max(align_of::<AlignedHeader>());
    let hdr_size = size_of::<AlignedHeader>();
    let Some(total) = size
        .checked_add(eff_align)
        .and_then(|v| v.checked_add(hdr_size))
    else {
        set_ucrt_errno(ENOMEM);
        return ptr::null_mut();
    };
    let raw = unsafe { libc::malloc(total) };
    if raw.is_null() {
        set_ucrt_errno(ENOMEM);
        return ptr::null_mut();
    }
    let base = (raw as usize) + hdr_size;
    let aligned = (base + eff_align - 1) & !(eff_align - 1);
    let hdr = (aligned - hdr_size) as *mut AlignedHeader;
    unsafe {
        hdr.write(AlignedHeader { raw, size });
    }
    aligned as *mut c_void
}

unsafe extern "win64" fn win_aligned_free(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    let hdr = ((ptr as usize) - size_of::<AlignedHeader>()) as *const AlignedHeader;
    let raw = unsafe { (*hdr).raw };
    unsafe { libc::free(raw) };
}

unsafe extern "win64" fn win_aligned_msize(
    ptr: *mut c_void,
    _alignment: usize,
    _offset: usize,
) -> usize {
    if ptr.is_null() {
        set_ucrt_errno(EINVAL);
        return usize::MAX;
    }
    let hdr = ((ptr as usize) - size_of::<AlignedHeader>()) as *const AlignedHeader;
    unsafe { (*hdr).size }
}

unsafe extern "win64" fn win_aligned_realloc(
    ptr: *mut c_void,
    size: usize,
    alignment: usize,
) -> *mut c_void {
    if ptr.is_null() {
        return unsafe { win_aligned_malloc(size, alignment) };
    }
    if size == 0 {
        unsafe { win_aligned_free(ptr) };
        return ptr::null_mut();
    }
    let hdr = ((ptr as usize) - size_of::<AlignedHeader>()) as *const AlignedHeader;
    let old_size = unsafe { (*hdr).size };
    let new_ptr = unsafe { win_aligned_malloc(size, alignment) };
    if new_ptr.is_null() {
        return ptr::null_mut();
    }
    unsafe {
        ptr::copy_nonoverlapping(ptr as *const u8, new_ptr as *mut u8, old_size.min(size));
        win_aligned_free(ptr);
    }
    new_ptr
}

unsafe extern "win64" fn win_callnewh(size: usize) -> i32 {
    let handler = NEW_HANDLER.load(Ordering::Acquire);
    if handler == 0 {
        return 0;
    }
    let f: unsafe extern "win64" fn(usize) -> i32 = unsafe { std::mem::transmute(handler) };
    unsafe { f(size) }
}

unsafe extern "win64" fn win_set_new_handler(handler: usize) -> usize {
    NEW_HANDLER.swap(handler, Ordering::AcqRel)
}

unsafe extern "win64" fn win_set_new_mode(mode: i32) -> i32 {
    NEW_MODE.swap(mode, Ordering::AcqRel)
}

unsafe extern "win64" fn win_query_new_mode() -> i32 {
    NEW_MODE.load(Ordering::Acquire)
}

unsafe extern "win64" fn win_errno() -> *mut i32 {
    UCRT_ERRNO.with(|slot| slot.get())
}

unsafe extern "win64" fn win_set_errno(err: i32) -> i32 {
    set_ucrt_errno(err);
    0
}

unsafe extern "win64" fn win_get_errno(out: *mut i32) -> i32 {
    if out.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe { *out = get_ucrt_errno() };
    0
}

unsafe extern "win64" fn win_initterm(first: *const usize, last: *const usize) {
    if first.is_null() || last.is_null() {
        return;
    }
    let mut cur = first;
    while cur < last {
        let fp = unsafe { *cur };
        if fp != 0 {
            let f: unsafe extern "win64" fn() = unsafe { std::mem::transmute(fp) };
            unsafe { f() };
        }
        cur = unsafe { cur.add(1) };
    }
}

unsafe extern "win64" fn win_initterm_e(first: *const usize, last: *const usize) -> i32 {
    if first.is_null() || last.is_null() {
        return 0;
    }
    let mut cur = first;
    while cur < last {
        let fp = unsafe { *cur };
        if fp != 0 {
            let f: unsafe extern "win64" fn() -> i32 = unsafe { std::mem::transmute(fp) };
            let rc = unsafe { f() };
            if rc != 0 {
                return rc;
            }
        }
        cur = unsafe { cur.add(1) };
    }
    0
}

unsafe extern "win64" fn win_initialize_onexit_table(table: *mut OnexitTable) -> i32 {
    if table.is_null() {
        return -1;
    }
    let _guard = ONEXIT_TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        (*table).first = ptr::null_mut();
        (*table).last = ptr::null_mut();
        (*table).end = ptr::null_mut();
    }
    0
}

unsafe extern "win64" fn win_register_onexit_function(table: *mut OnexitTable, func: usize) -> i32 {
    if table.is_null() {
        return -1;
    }
    if func == 0 {
        return 0;
    }
    let _guard = ONEXIT_TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        let t = &mut *table;
        if t.last == t.end {
            let cur_len = if t.first.is_null() {
                0
            } else {
                t.last.offset_from(t.first) as usize
            };
            let new_cap = if cur_len == 0 { 32 } else { cur_len * 2 };
            let new_buf = libc::realloc(t.first.cast(), new_cap * size_of::<usize>()) as *mut usize;
            if new_buf.is_null() {
                return -1;
            }
            t.first = new_buf;
            t.last = new_buf.add(cur_len);
            t.end = new_buf.add(new_cap);
        }
        *t.last = func;
        t.last = t.last.add(1);
    }
    0
}

unsafe extern "win64" fn win_execute_onexit_table(table: *mut OnexitTable) -> i32 {
    if table.is_null() {
        return -1;
    }
    let funcs = {
        let _guard = ONEXIT_TABLE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            let t = &mut *table;
            if t.first.is_null() || t.first == t.last {
                t.first = ptr::null_mut();
                t.last = ptr::null_mut();
                t.end = ptr::null_mut();
                return 0;
            }
            let len = t.last.offset_from(t.first) as usize;
            let funcs: Vec<usize> = std::slice::from_raw_parts(t.first, len).to_vec();
            libc::free(t.first.cast());
            t.first = ptr::null_mut();
            t.last = ptr::null_mut();
            t.end = ptr::null_mut();
            funcs
        }
    };
    for &fp in funcs.iter().rev() {
        if fp != 0 {
            let f: unsafe extern "win64" fn() -> i32 = unsafe { std::mem::transmute(fp) };
            unsafe { f() };
        }
    }
    0
}

unsafe extern "win64" fn win_crt_atexit(func: usize) -> i32 {
    if func == 0 {
        return -1;
    }
    if let Ok(mut list) = ATEXIT_LIST.lock() {
        list.push(func);
        0
    } else {
        -1
    }
}

unsafe extern "win64" fn win_crt_at_quick_exit(func: usize) -> i32 {
    if func == 0 {
        return -1;
    }
    if let Ok(mut list) = AT_QUICK_EXIT_LIST.lock() {
        list.push(func);
        0
    } else {
        -1
    }
}

fn run_atexit_list(mutex: &Mutex<Vec<usize>>) {
    loop {
        let func = match mutex.lock() {
            Ok(mut list) => list.pop(),
            Err(_) => None,
        };
        let Some(fp) = func else { break };
        if fp != 0 {
            let f: unsafe extern "win64" fn() = unsafe { std::mem::transmute(fp) };
            unsafe { f() };
        }
    }
}

unsafe extern "win64" fn win_cexit() {
    run_atexit_list(&ATEXIT_LIST);
}

unsafe extern "win64" fn win_c_exit() {}

unsafe extern "win64" fn win_exit(code: i32) -> ! {
    run_atexit_list(&ATEXIT_LIST);
    unsafe { libc::_exit(code) }
}

unsafe extern "win64" fn win_quick_exit(code: i32) -> ! {
    run_atexit_list(&AT_QUICK_EXIT_LIST);
    unsafe { libc::_exit(code) }
}

unsafe extern "win64" fn win_underscore_exit(code: i32) -> ! {
    unsafe { libc::_exit(code) }
}

unsafe extern "win64" fn win_abort() -> ! {
    tracing::error!("UCRT abort() invoked");
    unsafe { libc::abort() }
}

unsafe extern "win64" fn win_terminate() -> ! {
    tracing::error!("UCRT terminate() invoked");
    unsafe { libc::abort() }
}

unsafe extern "win64" fn win_purecall() -> ! {
    tracing::error!("UCRT _purecall() invoked");
    unsafe { libc::abort() }
}

unsafe extern "win64" fn win_invalid_parameter_noinfo() {
    let handler = INVALID_PARAM_HANDLER.load(Ordering::Acquire);
    if handler != 0 {
        let f: unsafe extern "win64" fn(*const u16, *const u16, *const u16, u32, usize) =
            unsafe { std::mem::transmute(handler) };
        unsafe { f(ptr::null(), ptr::null(), ptr::null(), 0, 0) };
    }
}

unsafe extern "win64" fn win_invalid_parameter_noinfo_noreturn() -> ! {
    unsafe { win_invalid_parameter_noinfo() };
    tracing::error!("UCRT _invalid_parameter_noinfo_noreturn()");
    unsafe { libc::abort() }
}

unsafe extern "win64" fn win_set_invalid_parameter_handler(handler: usize) -> usize {
    INVALID_PARAM_HANDLER.swap(handler, Ordering::AcqRel)
}

unsafe extern "win64" fn win_invoke_watson(
    _expr: *const u16,
    _func: *const u16,
    _file: *const u16,
    _line: u32,
    _reserved: usize,
) -> ! {
    tracing::error!("UCRT _invoke_watson() invoked");
    unsafe { libc::abort() }
}

unsafe extern "win64" fn win_wassert(msg: *const u16, file: *const u16, line: u32) -> ! {
    let decode = |p: *const u16| -> String {
        if p.is_null() {
            return String::from("<null>");
        }
        let mut len = 0usize;
        while unsafe { *p.add(len) } != 0 {
            len += 1;
        }
        let slice = unsafe { std::slice::from_raw_parts(p, len) };
        String::from_utf16_lossy(slice)
    };
    tracing::error!(
        "UCRT _wassert failed: {} at {}:{}",
        decode(msg),
        decode(file),
        line
    );
    unsafe { libc::abort() }
}

unsafe extern "win64" fn win_seh_filter_dll(_code: u32, _info: *mut c_void) -> i32 {
    0
}

unsafe extern "win64" fn win_seh_filter_exe(_code: u32, _info: *mut c_void) -> i32 {
    0
}

unsafe extern "win64" fn win_configure_narrow_argv(_mode: i32) -> i32 {
    let _ = &*NARROW_ARGS;
    0
}

unsafe extern "win64" fn win_configure_wide_argv(_mode: i32) -> i32 {
    let _ = &*WIDE_ARGS;
    0
}

unsafe extern "win64" fn win_initialize_narrow_environment() -> i32 {
    let _ = &*NARROW_ENV;
    0
}

unsafe extern "win64" fn win_initialize_wide_environment() -> i32 {
    let _ = &*WIDE_ENV;
    0
}

unsafe extern "win64" fn win_get_initial_narrow_environment() -> *mut *mut u8 {
    NARROW_ENV.env_ptr
}

unsafe extern "win64" fn win_get_initial_wide_environment() -> *mut *mut u16 {
    WIDE_ENV.env_ptr
}

unsafe extern "win64" fn win_get_narrow_winmain_command_line() -> *mut u8 {
    unsafe { *NARROW_ARGS.cmdline_ptr.get() }
}

unsafe extern "win64" fn win_get_wide_winmain_command_line() -> *mut u16 {
    unsafe { *WIDE_ARGS.wcmdline_ptr.get() }
}

unsafe extern "win64" fn win_p_argc() -> *mut i32 {
    NARROW_ARGS.argc.get()
}

unsafe extern "win64" fn win_p_argv() -> *mut *mut *mut u8 {
    NARROW_ARGS.argv_ptr.get()
}

unsafe extern "win64" fn win_p_wargv() -> *mut *mut *mut u16 {
    WIDE_ARGS.wargv_ptr.get()
}

unsafe extern "win64" fn win_p_commode() -> *mut i32 {
    COMMODE.get()
}

unsafe extern "win64" fn win_p_fmode() -> *mut i32 {
    FMODE.get()
}

unsafe extern "win64" fn win_set_app_type(app_type: i32) {
    APP_TYPE.store(app_type, Ordering::Relaxed);
}

unsafe extern "win64" fn win_register_thread_local_exe_atexit_callback(callback: usize) {
    TLS_ATEXIT_CALLBACK.store(callback, Ordering::Release);
}

unsafe extern "win64" fn win_strerror(errnum: i32) -> *const u8 {
    let s: &[u8] = match errnum {
        0 => b"No error\0",
        1 => b"Operation not permitted\0",
        2 => b"No such file or directory\0",
        3 => b"No such process\0",
        4 => b"Interrupted function call\0",
        5 => b"Input/output error\0",
        6 => b"No such device or address\0",
        7 => b"Arg list too long\0",
        8 => b"Exec format error\0",
        9 => b"Bad file descriptor\0",
        10 => b"No child processes\0",
        11 => b"Resource temporarily unavailable\0",
        12 => b"Not enough space\0",
        13 => b"Permission denied\0",
        14 => b"Bad address\0",
        16 => b"Resource device\0",
        17 => b"File exists\0",
        18 => b"Improper link\0",
        19 => b"No such device\0",
        20 => b"Not a directory\0",
        21 => b"Is a directory\0",
        22 => b"Invalid argument\0",
        23 => b"Too many open files in system\0",
        24 => b"Too many open files\0",
        25 => b"Inappropriate I/O control operation\0",
        27 => b"File too large\0",
        28 => b"No space left on device\0",
        29 => b"Invalid seek\0",
        30 => b"Read-only file system\0",
        31 => b"Too many links\0",
        32 => b"Broken pipe\0",
        33 => b"Domain error\0",
        34 => b"Result too large\0",
        36 => b"Resource deadlock avoided\0",
        38 => b"Filename too long\0",
        39 => b"No locks available\0",
        40 => b"Function not implemented\0",
        41 => b"Directory not empty\0",
        42 => b"Illegal byte sequence\0",
        _ => b"Unknown error\0",
    };
    s.as_ptr()
}

unsafe extern "win64" fn win_beginthreadex(
    _security: *mut c_void,
    stack_size: u32,
    start_address: Option<unsafe extern "win64" fn(*mut c_void) -> u32>,
    arglist: *mut c_void,
    initflag: u32,
    thrdaddr: *mut u32,
) -> usize {
    let Some(entry) = start_address else {
        set_ucrt_errno(EINVAL);
        return 0;
    };
    const CREATE_SUSPENDED: u32 = 0x0000_0004;
    let suspended = (initflag & CREATE_SUSPENDED) != 0;
    match crate::kernel_thread::spawn_win32_thread(
        stack_size as usize,
        entry,
        arglist,
        suspended,
        thrdaddr,
    ) {
        Some(handle) => handle,
        None => {
            set_ucrt_errno(linux_errno_to_ucrt(libc::EAGAIN));
            0
        }
    }
}

unsafe extern "win64" fn win_endthreadex(retval: u32) -> ! {
    larp_loader::linux::threads::finish_current_thread(retval);
    unsafe { libc::pthread_exit(retval as usize as *mut c_void) }
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "malloc" | "_malloc_base" => win_malloc as *const () as usize,
        "calloc" | "_calloc_base" => win_calloc as *const () as usize,
        "realloc" | "_realloc_base" => win_realloc as *const () as usize,
        "free" | "_free_base" => win_free as *const () as usize,
        "_msize" => win_msize as *const () as usize,
        "_recalloc" => win_recalloc as *const () as usize,
        "_aligned_malloc" => win_aligned_malloc as *const () as usize,
        "_aligned_realloc" => win_aligned_realloc as *const () as usize,
        "_aligned_free" => win_aligned_free as *const () as usize,
        "_aligned_msize" => win_aligned_msize as *const () as usize,
        "_callnewh" => win_callnewh as *const () as usize,
        "_set_new_handler" => win_set_new_handler as *const () as usize,
        "_set_new_mode" => win_set_new_mode as *const () as usize,
        "_query_new_mode" => win_query_new_mode as *const () as usize,
        "_errno" => win_errno as *const () as usize,
        "_set_errno" => win_set_errno as *const () as usize,
        "_get_errno" => win_get_errno as *const () as usize,
        "_initterm" => win_initterm as *const () as usize,
        "_initterm_e" => win_initterm_e as *const () as usize,
        "_initialize_onexit_table" => win_initialize_onexit_table as *const () as usize,
        "_register_onexit_function" => win_register_onexit_function as *const () as usize,
        "_execute_onexit_table" => win_execute_onexit_table as *const () as usize,
        "_crt_atexit" | "atexit" => win_crt_atexit as *const () as usize,
        "_crt_at_quick_exit" => win_crt_at_quick_exit as *const () as usize,
        "_cexit" => win_cexit as *const () as usize,
        "_c_exit" => win_c_exit as *const () as usize,
        "exit" => win_exit as *const () as usize,
        "quick_exit" => win_quick_exit as *const () as usize,
        "_exit" => win_underscore_exit as *const () as usize,
        "abort" => win_abort as *const () as usize,
        "terminate" => win_terminate as *const () as usize,
        "_purecall" => win_purecall as *const () as usize,
        "_invalid_parameter_noinfo" => win_invalid_parameter_noinfo as *const () as usize,
        "_invalid_parameter_noinfo_noreturn" => {
            win_invalid_parameter_noinfo_noreturn as *const () as usize
        }
        "_set_invalid_parameter_handler" => win_set_invalid_parameter_handler as *const () as usize,
        "_invoke_watson" => win_invoke_watson as *const () as usize,
        "_wassert" => win_wassert as *const () as usize,
        "_seh_filter_dll" => win_seh_filter_dll as *const () as usize,
        "_seh_filter_exe" => win_seh_filter_exe as *const () as usize,
        "_configure_narrow_argv" => win_configure_narrow_argv as *const () as usize,
        "_configure_wide_argv" => win_configure_wide_argv as *const () as usize,
        "_initialize_narrow_environment" => win_initialize_narrow_environment as *const () as usize,
        "_initialize_wide_environment" => win_initialize_wide_environment as *const () as usize,
        "_get_initial_narrow_environment" => {
            win_get_initial_narrow_environment as *const () as usize
        }
        "_get_initial_wide_environment" => win_get_initial_wide_environment as *const () as usize,
        "_get_narrow_winmain_command_line" => {
            win_get_narrow_winmain_command_line as *const () as usize
        }
        "_get_wide_winmain_command_line" => win_get_wide_winmain_command_line as *const () as usize,
        "__p___argc" => win_p_argc as *const () as usize,
        "__p___argv" => win_p_argv as *const () as usize,
        "__p___wargv" => win_p_wargv as *const () as usize,
        "__p__commode" => win_p_commode as *const () as usize,
        "__p__fmode" => win_p_fmode as *const () as usize,
        "_set_app_type" => win_set_app_type as *const () as usize,
        "_register_thread_local_exe_atexit_callback" => {
            win_register_thread_local_exe_atexit_callback as *const () as usize
        }
        "strerror" => win_strerror as *const () as usize,
        "_beginthreadex" => win_beginthreadex as *const () as usize,
        "_endthreadex" => win_endthreadex as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
