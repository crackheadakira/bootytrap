use super::*;

pub(super) static MM_DEVICE_ENUMERATOR_VTBL: MmDeviceEnumeratorVtbl = MmDeviceEnumeratorVtbl {
    query_interface: mm_enum_qi,
    add_ref: mm_enum_add_ref,
    release: mm_enum_release,
    enum_audio_endpoints: mm_enum_endpoints,
    get_default_audio_endpoint: mm_enum_get_default,
    get_device: mm_enum_get_device,
    register_endpoint_notification_callback: mm_enum_reg_cb,
    unregister_endpoint_notification_callback: mm_enum_unreg_cb,
};

pub(super) unsafe extern "win64" fn mm_enum_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if riid.is_null() {
        unsafe { *ppv = ptr::null_mut() };
        return E_NOINTERFACE;
    }
    let id = unsafe { *riid };
    if id == IID_IUNKNOWN || id == IID_IMM_DEVICE_ENUMERATOR {
        unsafe {
            *ppv = this;
            mm_enum_add_ref(this);
        }
        S_OK
    } else {
        unsafe { *ppv = ptr::null_mut() };
        E_NOINTERFACE
    }
}

pub(super) unsafe extern "win64" fn mm_enum_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceEnumeratorObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn mm_enum_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceEnumeratorObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut MmDeviceEnumeratorObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn mm_enum_endpoints(
    _this: *mut c_void,
    _data_flow: u32,
    _state_mask: u32,
    pp_devices: *mut *mut c_void,
) -> i32 {
    if pp_devices.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MmDeviceCollectionObj {
        vtbl: &MM_DEVICE_COLLECTION_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_devices = Box::into_raw(obj).cast() };
    S_OK
}

pub(super) unsafe extern "win64" fn mm_enum_get_default(
    _this: *mut c_void,
    _data_flow: u32,
    _role: u32,
    pp_endpoint: *mut *mut c_void,
) -> i32 {
    if pp_endpoint.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MmDeviceObj {
        vtbl: &MM_DEVICE_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_endpoint = Box::into_raw(obj).cast() };
    S_OK
}

pub(super) unsafe extern "win64" fn mm_enum_get_device(
    this: *mut c_void,
    _id: *const u16,
    pp_device: *mut *mut c_void,
) -> i32 {
    unsafe { mm_enum_get_default(this, 0, 0, pp_device) }
}

pub(super) unsafe extern "win64" fn mm_enum_reg_cb(_this: *mut c_void, _client: *mut c_void) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn mm_enum_unreg_cb(_this: *mut c_void, _client: *mut c_void) -> i32 {
    S_OK
}

pub unsafe fn create_mm_device_enumerator(riid: *const [u8; 16], ppv: *mut *mut c_void) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(MmDeviceEnumeratorObj {
        vtbl: &MM_DEVICE_ENUMERATOR_VTBL,
        refs: AtomicU32::new(1),
    });
    let raw = Box::into_raw(obj).cast::<c_void>();
    if riid.is_null() {
        unsafe { *ppv = raw };
        return S_OK;
    }
    let hr = unsafe { mm_enum_qi(raw, riid, ppv) };
    unsafe { mm_enum_release(raw) };
    hr
}

pub(super) static MM_DEVICE_COLLECTION_VTBL: MmDeviceCollectionVtbl = MmDeviceCollectionVtbl {
    query_interface: mm_coll_qi,
    add_ref: mm_coll_add_ref,
    release: mm_coll_release,
    get_count: mm_coll_get_count,
    item: mm_coll_item,
};

pub(super) unsafe extern "win64" fn mm_coll_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        mm_coll_add_ref(this);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn mm_coll_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceCollectionObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn mm_coll_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceCollectionObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut MmDeviceCollectionObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn mm_coll_get_count(_this: *mut c_void, pc_devices: *mut u32) -> i32 {
    if pc_devices.is_null() {
        return E_POINTER;
    }
    unsafe { *pc_devices = 1 };
    S_OK
}

pub(super) unsafe extern "win64" fn mm_coll_item(
    _this: *mut c_void,
    n_device: u32,
    pp_device: *mut *mut c_void,
) -> i32 {
    if pp_device.is_null() {
        return E_POINTER;
    }
    if n_device != 0 {
        return E_INVALIDARG;
    }
    let obj = Box::new(MmDeviceObj {
        vtbl: &MM_DEVICE_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_device = Box::into_raw(obj).cast() };
    S_OK
}

pub(super) static MM_DEVICE_VTBL: MmDeviceVtbl = MmDeviceVtbl {
    query_interface: mm_dev_qi,
    add_ref: mm_dev_add_ref,
    release: mm_dev_release,
    activate: mm_dev_activate,
    open_property_store: mm_dev_open_props,
    get_id: mm_dev_get_id,
    get_state: mm_dev_get_state,
};

pub(super) unsafe extern "win64" fn mm_dev_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        mm_dev_add_ref(this);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn mm_dev_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn mm_dev_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const MmDeviceObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut MmDeviceObj) });
    }
    prev - 1
}

pub(super) fn is_audio_client_iid(id: &[u8; 16]) -> bool {
    *id == IID_IAUDIO_CLIENT || *id == IID_IAUDIO_CLIENT2 || *id == IID_IAUDIO_CLIENT3
}

pub(super) fn is_spatial_audio_client_iid(id: &[u8; 16]) -> bool {
    *id == IID_ISPATIAL_AUDIO_CLIENT || *id == IID_ISPATIAL_AUDIO_CLIENT2
}

pub(super) unsafe extern "win64" fn mm_dev_activate(
    _this: *mut c_void,
    riid: *const [u8; 16],
    _clsctx: u32,
    _params: *mut c_void,
    pp_iface: *mut *mut c_void,
) -> i32 {
    if pp_iface.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        tracing::debug!(?id, "IMMDevice::Activate");
        if is_spatial_audio_client_iid(&id) {
            let obj = Box::new(SpatialAudioClientObj {
                vtbl: &SPATIAL_AUDIO_CLIENT_VTBL,
                refs: AtomicU32::new(1),
            });
            unsafe { *pp_iface = Box::into_raw(obj).cast() };
            return S_OK;
        }
        if !is_audio_client_iid(&id) {
            unsafe { *pp_iface = ptr::null_mut() };
            return E_NOINTERFACE;
        }
    } else {
        tracing::debug!("IMMDevice::Activate");
    }
    let state = Arc::new(WasapiState {
        inner: Mutex::new(WasapiInner {
            stream: 0,
            sample_rate: 48_000,
            bytes_per_frame: 8,
            buffer_frames: 960,
            staging: Vec::new(),
        }),
        running: AtomicBool::new(false),
        closed: AtomicBool::new(false),
        pacer_spawned: AtomicBool::new(false),
        event_handle: AtomicIsize::new(0),
        frames_written: AtomicU64::new(0),
    });
    let obj = Box::new(AudioClientObj {
        vtbl: &AUDIO_CLIENT_VTBL,
        refs: AtomicU32::new(1),
        state,
    });
    unsafe { *pp_iface = Box::into_raw(obj).cast() };
    S_OK
}

pub(super) unsafe extern "win64" fn mm_dev_open_props(
    _this: *mut c_void,
    _stgm: u32,
    pp_props: *mut *mut c_void,
) -> i32 {
    if pp_props.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(PropertyStoreObj {
        vtbl: &PROPERTY_STORE_VTBL,
        refs: AtomicU32::new(1),
    });
    unsafe { *pp_props = Box::into_raw(obj).cast() };
    S_OK
}

pub(super) unsafe extern "win64" fn mm_dev_get_id(_this: *mut c_void, pp_str: *mut *mut u16) -> i32 {
    if pp_str.is_null() {
        return E_POINTER;
    }
    let id_utf16: Vec<u16> = "{0.0.0.00000000}.{larp-sdl3-audio}\0"
        .encode_utf16()
        .collect();
    let mem = unsafe { libc::malloc(id_utf16.len() * 2) as *mut u16 };
    if mem.is_null() {
        return E_POINTER;
    }
    unsafe {
        ptr::copy_nonoverlapping(id_utf16.as_ptr(), mem, id_utf16.len());
        *pp_str = mem;
    }
    S_OK
}

pub(super) unsafe extern "win64" fn mm_dev_get_state(_this: *mut c_void, pdw_state: *mut u32) -> i32 {
    if pdw_state.is_null() {
        return E_POINTER;
    }
    unsafe { *pdw_state = 1 };
    S_OK
}

pub(super) static PROPERTY_STORE_VTBL: PropertyStoreVtbl = PropertyStoreVtbl {
    query_interface: prop_qi,
    add_ref: prop_add_ref,
    release: prop_release,
    get_count: prop_get_count,
    get_at: prop_get_at,
    get_value: prop_get_value,
    set_value: prop_set_value,
    commit: prop_commit,
};

pub(super) unsafe extern "win64" fn prop_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        prop_add_ref(this);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn prop_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const PropertyStoreObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn prop_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const PropertyStoreObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut PropertyStoreObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn prop_get_count(_this: *mut c_void, c_props: *mut u32) -> i32 {
    if !c_props.is_null() {
        unsafe { *c_props = 0 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn prop_get_at(_this: *mut c_void, _idx: u32, _pkey: *mut c_void) -> i32 {
    E_INVALIDARG
}

pub(super) unsafe extern "win64" fn prop_get_value(
    _this: *mut c_void,
    _key: *const c_void,
    pv: *mut c_void,
) -> i32 {
    if !pv.is_null() {
        unsafe { ptr::write_bytes(pv.cast::<u8>(), 0, 24) };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn prop_set_value(
    _this: *mut c_void,
    _key: *const c_void,
    _pv: *const c_void,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn prop_commit(_this: *mut c_void) -> i32 {
    S_OK
}

