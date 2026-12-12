use super::*;

pub(super) static MF_STUB_VTBL: MfStubVtbl = MfStubVtbl {
    query_interface: mf_stub_qi,
    add_ref: mf_stub_add_ref,
    release: mf_stub_release,
    slots: [mf_stub_method; 32],
};

pub(super) unsafe extern "win64" fn mf_stub_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        mf_stub_add_ref(this);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn mf_stub_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MfStubObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn mf_stub_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MfStubObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut MfStubObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn mf_stub_method(_this: *mut c_void) -> i32 {
    S_FALSE
}

pub(super) unsafe extern "win64" fn mf_startup(_version: u32, _flags: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn mf_shutdown() -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn mf_get_system_time() -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    (ts.tv_sec as i64) * 10_000_000 + (ts.tv_nsec as i64) / 100
}

pub(super) unsafe extern "win64" fn mf_create_attributes(pp_attrs: *mut *mut c_void, _init_size: u32) -> i32 {
    if pp_attrs.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MfStubObj {
        vtbl: &MF_STUB_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_attrs = Box::into_raw(obj).cast() };
    S_OK
}

pub(super) unsafe extern "win64" fn mf_create_media_type(pp_type: *mut *mut c_void) -> i32 {
    if pp_type.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MfStubObj {
        vtbl: &MF_STUB_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_type = Box::into_raw(obj).cast() };
    S_OK
}

pub(super) unsafe extern "win64" fn mf_create_source_resolver(pp_resolver: *mut *mut c_void) -> i32 {
    if !pp_resolver.is_null() {
        unsafe { *pp_resolver = ptr::null_mut() };
    }
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE
}

pub(super) unsafe extern "win64" fn mf_create_source_reader_from_media_source(
    _source: *mut c_void,
    _attrs: *mut c_void,
    pp_reader: *mut *mut c_void,
) -> i32 {
    if !pp_reader.is_null() {
        unsafe { *pp_reader = ptr::null_mut() };
    }
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE
}

