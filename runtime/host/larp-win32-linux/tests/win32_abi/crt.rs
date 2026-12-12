use super::*;

#[test]
fn win64_crt_utf16_and_va_list_printf() {
    type WcslenFn = unsafe extern "win64" fn(*const u16) -> usize;
    type WcsicmpFn = unsafe extern "win64" fn(*const u16, *const u16) -> i32;
    type MultiByteToWideCharFn =
        unsafe extern "win64" fn(u32, u32, *const u8, i32, *mut u16, i32) -> i32;
    type VsnprintfSFn = unsafe extern "win64" fn(
        u64,
        *mut u8,
        usize,
        usize,
        *const u8,
        *mut c_void,
        *const u64,
    ) -> i32;
    type VsnwprintfSFn = unsafe extern "win64" fn(
        u64,
        *mut u16,
        usize,
        usize,
        *const u16,
        *mut c_void,
        *const u64,
    ) -> i32;

    let wcslen: WcslenFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-crt-string-l1-1-0.dll",
            "wcslen",
        ))
    };
    let wcsicmp: WcsicmpFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-crt-string-l1-1-0.dll",
            "_wcsicmp",
        ))
    };
    let mb_to_wc: MultiByteToWideCharFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-core-string-l1-1-0.dll",
            "MultiByteToWideChar",
        ))
    };
    let vsnprintf_s: VsnprintfSFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "__stdio_common_vsnprintf_s",
        ))
    };
    let vsnwprintf_s: VsnwprintfSFn = unsafe {
        std::mem::transmute(resolve_required(
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "__stdio_common_vsnwprintf_s",
        ))
    };

    let hello_w: Vec<u16> = "HeLLo\0".encode_utf16().collect();
    let lower_w: Vec<u16> = "hello\0".encode_utf16().collect();
    let other_w: Vec<u16> = "world\0".encode_utf16().collect();
    assert_eq!(unsafe { wcslen(hello_w.as_ptr()) }, 5);
    assert_eq!(unsafe { wcsicmp(hello_w.as_ptr(), lower_w.as_ptr()) }, 0);
    assert!(unsafe { wcsicmp(hello_w.as_ptr(), other_w.as_ptr()) } < 0);

    let utf8_src = "GTA-Larp \u{00E9}\0";
    let needed = unsafe { mb_to_wc(65001, 0, utf8_src.as_ptr(), -1, null_mut(), 0) };
    assert!(needed > 0);
    let mut wide_out = vec![0u16; needed as usize];
    let written = unsafe {
        mb_to_wc(
            65001,
            0,
            utf8_src.as_ptr(),
            -1,
            wide_out.as_mut_ptr(),
            wide_out.len() as i32,
        )
    };
    assert_eq!(written, needed);
    let expected_w: Vec<u16> = utf8_src.encode_utf16().collect();
    assert_eq!(wide_out, expected_w);

    let arg_str = b"larp\0";
    let va_narrow: [u64; 3] = [arg_str.as_ptr() as u64, (-42i32) as i64 as u64, 0x0ABC];
    let mut narrow_buf = [0u8; 64];
    let n = unsafe {
        vsnprintf_s(
            0,
            narrow_buf.as_mut_ptr(),
            narrow_buf.len(),
            usize::MAX,
            b"name=%s val=%d hex=%04x\0".as_ptr(),
            null_mut(),
            va_narrow.as_ptr(),
        )
    };
    let expected_narrow = b"name=larp val=-42 hex=0abc";
    assert_eq!(n, expected_narrow.len() as i32);
    assert_eq!(&narrow_buf[..expected_narrow.len()], expected_narrow);
    assert_eq!(narrow_buf[expected_narrow.len()], 0);

    let fmt_wide: Vec<u16> = "tag=%ls id=%u\0".encode_utf16().collect();
    let tag_wide: Vec<u16> = "Vulkan\0".encode_utf16().collect();
    let va_wide: [u64; 2] = [tag_wide.as_ptr() as u64, 77];
    let mut wide_buf = [0u16; 64];
    let wn = unsafe {
        vsnwprintf_s(
            0,
            wide_buf.as_mut_ptr(),
            wide_buf.len(),
            usize::MAX,
            fmt_wide.as_ptr(),
            null_mut(),
            va_wide.as_ptr(),
        )
    };
    let expected_wide: Vec<u16> = "tag=Vulkan id=77".encode_utf16().collect();
    assert_eq!(wn, expected_wide.len() as i32);
    assert_eq!(&wide_buf[..expected_wide.len()], expected_wide.as_slice());
    assert_eq!(wide_buf[expected_wide.len()], 0);
}

#[repr(C, align(8))]
struct MtxBuf([u8; 80]);

#[repr(C, align(4))]
struct LockitBuf([u8; 4]);

struct SharedMtx {
    buf: UnsafeCell<MtxBuf>,
    counter: AtomicU32,
}

unsafe impl Sync for SharedMtx {}

#[test]
fn msvcp_mtx_and_lockit() {
    type MtxInitInSituFn = unsafe extern "win64" fn(*mut u8, i32);
    type MtxDestroyInSituFn = unsafe extern "win64" fn(*mut u8);
    type MtxOpFn = unsafe extern "win64" fn(*mut u8) -> i32;
    type LockitCtorFn = unsafe extern "win64" fn(*mut u8, i32) -> *mut u8;
    type LockitDtorFn = unsafe extern "win64" fn(*mut u8);

    let mtx_init: MtxInitInSituFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_init_in_situ")) };
    let mtx_lock: MtxOpFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_lock")) };
    let mtx_trylock: MtxOpFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_trylock")) };
    let mtx_unlock: MtxOpFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_unlock")) };
    let mtx_destroy: MtxDestroyInSituFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "_Mtx_destroy_in_situ")) };
    let lockit_ctor: LockitCtorFn = unsafe {
        std::mem::transmute(resolve_required("msvcp140.dll", "??0_Lockit@std@@QEAA@H@Z"))
    };
    let lockit_dtor: LockitDtorFn =
        unsafe { std::mem::transmute(resolve_required("msvcp140.dll", "??1_Lockit@std@@QEAA@XZ")) };

    assert_eq!(size_of::<MtxBuf>(), 80);
    assert_eq!(size_of::<LockitBuf>(), 4);

    let shared = Arc::new(SharedMtx {
        buf: UnsafeCell::new(MtxBuf([0xAA; 80])),
        counter: AtomicU32::new(0),
    });
    let ptr = shared.buf.get().cast::<u8>();
    unsafe { mtx_init(ptr, 1) };
    assert_eq!(unsafe { mtx_lock(ptr) }, 0);
    assert_eq!(unsafe { mtx_trylock(ptr) }, 3);

    let worker_shared = Arc::clone(&shared);
    let worker = std::thread::spawn(move || {
        let p = worker_shared.buf.get().cast::<u8>();
        assert_eq!(unsafe { mtx_lock(p) }, 0);
        worker_shared.counter.fetch_add(1, Ordering::AcqRel);
        assert_eq!(unsafe { mtx_unlock(p) }, 0);
    });

    std::thread::sleep(Duration::from_millis(15));
    assert_eq!(shared.counter.load(Ordering::Acquire), 0);
    assert_eq!(unsafe { mtx_unlock(ptr) }, 0);
    worker.join().expect("mtx worker panicked");
    assert_eq!(shared.counter.load(Ordering::Acquire), 1);
    unsafe { mtx_destroy(ptr) };

    let mut rec_buf = MtxBuf([0; 80]);
    let rec_ptr = rec_buf.0.as_mut_ptr();
    unsafe { mtx_init(rec_ptr, 0x100) };
    assert_eq!(unsafe { mtx_lock(rec_ptr) }, 0);
    assert_eq!(unsafe { mtx_lock(rec_ptr) }, 0);
    assert_eq!(unsafe { mtx_unlock(rec_ptr) }, 0);
    assert_eq!(unsafe { mtx_unlock(rec_ptr) }, 0);
    unsafe { mtx_destroy(rec_ptr) };

    let mut lockit_a = LockitBuf([0; 4]);
    let mut lockit_b = LockitBuf([0; 4]);
    let ret = unsafe { lockit_ctor(lockit_a.0.as_mut_ptr(), 2) };
    assert_eq!(ret, lockit_a.0.as_mut_ptr());
    assert_eq!(i32::from_ne_bytes(lockit_a.0), 2);
    let ret2 = unsafe { lockit_ctor(lockit_b.0.as_mut_ptr(), 2) };
    assert_eq!(ret2, lockit_b.0.as_mut_ptr());
    unsafe {
        lockit_dtor(lockit_b.0.as_mut_ptr());
        lockit_dtor(lockit_a.0.as_mut_ptr());
    }
}

#[test]
fn msvcp_recursive_mutex_cnd_wait_does_not_deadlock() {
    use larp_win32_linux::msvcp_sync::{CndInternalImp, MtxInternalImp};

    type MtxInitFn = unsafe extern "win64" fn(*mut MtxInternalImp, i32);
    type MtxLockFn = unsafe extern "win64" fn(*mut MtxInternalImp) -> i32;
    type MtxUnlockFn = unsafe extern "win64" fn(*mut MtxInternalImp) -> i32;
    type CndInitFn = unsafe extern "win64" fn(*mut CndInternalImp);
    type CndWaitFn = unsafe extern "win64" fn(*mut CndInternalImp, *mut MtxInternalImp) -> i32;
    type CndSignalFn = unsafe extern "win64" fn(*mut CndInternalImp) -> i32;

    let mtx_init: MtxInitFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Mtx_init_in_situ").unwrap())
    };
    let mtx_lock: MtxLockFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Mtx_lock").unwrap())
    };
    let mtx_unlock: MtxUnlockFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Mtx_unlock").unwrap())
    };
    let cnd_init: CndInitFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Cnd_init_in_situ").unwrap())
    };
    let cnd_wait: CndWaitFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Cnd_wait").unwrap())
    };
    let cnd_signal: CndSignalFn = unsafe {
        std::mem::transmute(larp_win32_linux::msvcp_sync::resolve("_Cnd_signal").unwrap())
    };

    let mtx = Box::into_raw(Box::new(unsafe { std::mem::zeroed::<MtxInternalImp>() }));
    let cnd = Box::into_raw(Box::new(unsafe { std::mem::zeroed::<CndInternalImp>() }));
    unsafe {
        mtx_init(mtx, 0x100);
        cnd_init(cnd);
        assert_eq!(mtx_lock(mtx), 0);
        assert_eq!(mtx_lock(mtx), 0);
    }
    let mtx_addr = mtx as usize;
    let cnd_addr = cnd as usize;
    let t = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(20));
        unsafe {
            assert_eq!(mtx_lock(mtx_addr as *mut MtxInternalImp), 0);
            assert_eq!(cnd_signal(cnd_addr as *mut CndInternalImp), 0);
            assert_eq!(mtx_unlock(mtx_addr as *mut MtxInternalImp), 0);
        }
    });
    assert_eq!(unsafe { cnd_wait(cnd, mtx) }, 0);
    unsafe {
        assert_eq!((*mtx).count.load(Ordering::Relaxed), 2);
        assert_eq!(mtx_unlock(mtx), 0);
        assert_eq!(mtx_unlock(mtx), 0);
    }
    t.join().unwrap();
    unsafe {
        drop(Box::from_raw(mtx));
        drop(Box::from_raw(cnd));
    }
}
