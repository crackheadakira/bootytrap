use super::*;

#[test]
fn overlapped_read_file_signals_event() {
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut c_void,
    }
    type CreateFileWFn = unsafe extern "win64" fn(
        *const u16,
        u32,
        u32,
        *const c_void,
        u32,
        u32,
        *mut c_void,
    ) -> *mut c_void;
    type ReadFileFn = unsafe extern "win64" fn(
        *mut c_void,
        *mut u8,
        u32,
        *mut u32,
        *mut Overlapped,
    ) -> i32;

    let path = std::env::temp_dir().join(format!("larp_ovl_test_{}.bin", std::process::id()));
    std::fs::write(&path, b"hello_overlapped").unwrap();
    let wide: Vec<u16> = path
        .to_string_lossy()
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();

    let create_file: CreateFileWFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_fs::resolve("CreateFileW").unwrap())
    };
    let read_file: ReadFileFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_fs::resolve("ReadFile").unwrap())
    };
    let fh = unsafe {
        create_file(
            wide.as_ptr(),
            0x8000_0000,
            1,
            null(),
            3,
            0x80,
            null_mut(),
        )
    };
    assert_ne!(fh as usize, usize::MAX);

    let ev = unsafe { CreateEventW(null(), 1, 0, null()) };
    assert_ne!(ev, 0);
    let mut ov = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 6,
        offset_high: 0,
        h_event: ev as *mut c_void,
    };
    let mut buf = [0u8; 10];
    let mut read = 0u32;
    assert_eq!(unsafe { read_file(fh, buf.as_mut_ptr(), 10, &mut read, &mut ov) }, 1);
    assert_eq!(read, 10);
    assert_eq!(&buf, b"overlapped");
    assert_eq!(unsafe { WaitForSingleObject(ev, 0) }, WAIT_OBJECT_0);

    assert_eq!(unsafe { CloseHandle(ev) }, 1);
    assert_eq!(unsafe { CloseHandle(fh as usize) }, 1);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn beginthreadex_sets_teb_and_returns_waitable_handle() {
    type BeginThreadExFn = unsafe extern "win64" fn(
        *mut c_void,
        u32,
        Option<unsafe extern "win64" fn(*mut c_void) -> u32>,
        *mut c_void,
        u32,
        *mut u32,
    ) -> usize;
    type GetExitCodeThreadFn = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;

    unsafe extern "win64" fn worker(arg: *mut c_void) -> u32 {
        larp_loader::linux::teb::set_last_error(0x1337);
        assert_eq!(larp_loader::linux::teb::get_last_error(), 0x1337);
        assert!(larp_loader::linux::teb::current_teb().is_some());
        arg as usize as u32
    }

    let beginthreadex: BeginThreadExFn = unsafe {
        std::mem::transmute(larp_win32_linux::crt_runtime::resolve("_beginthreadex").unwrap())
    };
    let get_exit_code: GetExitCodeThreadFn = unsafe {
        std::mem::transmute(
            larp_win32_linux::kernel_thread::resolve("GetExitCodeThread").unwrap(),
        )
    };

    let mut tid = 0u32;
    let h = unsafe { beginthreadex(null_mut(), 0, Some(worker), 42usize as *mut c_void, 0, &mut tid) };
    assert_ne!(h, 0);
    assert_ne!(tid, 0);
    assert_eq!(unsafe { WaitForSingleObject(h, 5_000) }, WAIT_OBJECT_0);
    let mut code = 0u32;
    assert_eq!(unsafe { get_exit_code(h as *mut c_void, &mut code) }, 1);
    assert_eq!(code, 42);
    assert_eq!(unsafe { CloseHandle(h) }, 1);
}

#[test]
fn virtual_alloc_mem_reset_releases_rss() {
    use larp_win32_linux::kernel_mem::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEM_RESET, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    let len = 64 * 1024;
    let ptr = unsafe { VirtualAlloc(null_mut(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    assert!(!ptr.is_null());
    let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), len) };
    slice.fill(0xAB);
    assert_eq!(slice[0], 0xAB);

    let reset = unsafe { VirtualAlloc(ptr, len, MEM_RESET, PAGE_READWRITE) };
    assert_eq!(reset, ptr);
    assert_eq!(slice[0], 0);
    assert_eq!(slice[len - 1], 0);
    assert_eq!(unsafe { VirtualFree(ptr, 0, MEM_RELEASE) }, 1);
}

#[test]
fn threadpool_worker_initializes_teb_and_gs() {
    type TpWorkCb = unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void);
    type CreateTpWorkFn = unsafe extern "win64" fn(Option<TpWorkCb>, *mut c_void, *mut c_void) -> *mut c_void;
    type SubmitTpWorkFn = unsafe extern "win64" fn(*mut c_void);
    type WaitTpWorkFn = unsafe extern "win64" fn(*mut c_void, i32);
    type CloseTpWorkFn = unsafe extern "win64" fn(*mut c_void);

    unsafe extern "win64" fn cb(_inst: *mut c_void, ctx: *mut c_void, _work: *mut c_void) {
        let out = unsafe { &*(ctx as *const AtomicU32) };
        let teb = larp_loader::linux::teb::current_teb().expect("worker TEB must be initialized");
        let gs_self: usize;
        unsafe {
            std::arch::asm!("mov {}, gs:[0x30]", out(reg) gs_self, options(nostack, readonly));
        }
        assert_eq!(gs_self, teb as usize);
        assert_ne!(gs_self, 0);
        out.store(1, Ordering::Release);
    }

    let create: CreateTpWorkFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("CreateThreadpoolWork").unwrap())
    };
    let submit: SubmitTpWorkFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("SubmitThreadpoolWork").unwrap())
    };
    let wait: WaitTpWorkFn = unsafe {
        std::mem::transmute(
            larp_win32_linux::kernel_thread::resolve("WaitForThreadpoolWorkCallbacks").unwrap(),
        )
    };
    let close: CloseTpWorkFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("CloseThreadpoolWork").unwrap())
    };

    let done = AtomicU32::new(0);
    let work = unsafe { create(Some(cb), (&done as *const AtomicU32).cast_mut().cast(), null_mut()) };
    assert!(!work.is_null());
    unsafe {
        submit(work);
        wait(work, 0);
        close(work);
    }
    assert_eq!(done.load(Ordering::Acquire), 1);
}

#[test]
fn local_free_get_thread_description_succeeds() {
    type GetCurrentThreadFn = unsafe extern "win64" fn() -> *mut c_void;
    type SetDescFn = unsafe extern "win64" fn(*mut c_void, *const u16) -> i32;
    type GetDescFn = unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32;

    let cur_thread: GetCurrentThreadFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("GetCurrentThread").unwrap())
    };
    let set_desc: SetDescFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("SetThreadDescription").unwrap())
    };
    let get_desc: GetDescFn = unsafe {
        std::mem::transmute(larp_win32_linux::kernel_thread::resolve("GetThreadDescription").unwrap())
    };

    let name: Vec<u16> = "audit-thr".encode_utf16().chain(std::iter::once(0)).collect();
    let h = unsafe { cur_thread() };
    assert_eq!(unsafe { set_desc(h, name.as_ptr()) }, 0);
    let mut out: *mut u16 = null_mut();
    assert_eq!(unsafe { get_desc(h, &mut out) }, 0);
    assert!(!out.is_null());
    let mut len = 0usize;
    while unsafe { *out.add(len) } != 0 {
        len += 1;
    }
    let got = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(out, len) });
    assert_eq!(got, "audit-thr");
    assert!(unsafe { larp_win32_linux::kernel_mem::LocalFree(out.cast()) }.is_null());
}

#[test]
fn waitable_timer_set_and_wait_single() {
    use larp_win32_linux::kernel_sync::{CreateWaitableTimerW, SetWaitableTimer};

    let timer = unsafe { CreateWaitableTimerW(null(), 1, null()) };
    assert_ne!(timer, 0);
    let due_100ns: i64 = -200_000;
    assert_eq!(
        unsafe { SetWaitableTimer(timer, &due_100ns, 0, null(), null_mut(), 0) },
        1
    );
    assert_eq!(unsafe { WaitForSingleObject(timer, 2_000) }, WAIT_OBJECT_0);
    assert_eq!(unsafe { CloseHandle(timer) }, 1);
}
