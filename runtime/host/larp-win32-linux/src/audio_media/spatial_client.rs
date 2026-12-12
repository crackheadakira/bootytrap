use super::*;

pub(super) static AUDIO_FORMAT_ENUMERATOR_VTBL: AudioFormatEnumeratorVtbl = AudioFormatEnumeratorVtbl {
    query_interface: afe_qi,
    add_ref: afe_add_ref,
    release: afe_release,
    get_count: afe_get_count,
    get_format: afe_get_format,
};

pub(super) unsafe extern "win64" fn afe_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || id == IID_IAUDIO_FORMAT_ENUMERATOR {
            unsafe {
                *ppv = this;
                afe_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn afe_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioFormatEnumeratorObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn afe_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioFormatEnumeratorObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioFormatEnumeratorObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn afe_get_count(_this: *mut c_void, count: *mut u32) -> i32 {
    if count.is_null() {
        return E_POINTER;
    }
    unsafe { *count = 1 };
    S_OK
}

pub(super) unsafe extern "win64" fn afe_get_format(
    this: *mut c_void,
    index: u32,
    pp_format: *mut *mut WaveFormatEx,
) -> i32 {
    if pp_format.is_null() {
        return E_POINTER;
    }
    if index != 0 {
        unsafe { *pp_format = ptr::null_mut() };
        return E_INVALIDARG;
    }
    let obj = this as *mut AudioFormatEnumeratorObj;
    unsafe { *pp_format = ptr::addr_of_mut!((*obj).format) };
    S_OK
}

pub(super) static SPATIAL_AUDIO_CLIENT_VTBL: SpatialAudioClientVtbl = SpatialAudioClientVtbl {
    query_interface: sac_qi,
    add_ref: sac_add_ref,
    release: sac_release,
    get_static_object_position: sac_get_static_object_position,
    get_native_static_object_type_mask: sac_get_native_static_object_type_mask,
    get_max_dynamic_object_count: sac_get_max_dynamic_object_count,
    get_supported_audio_object_format_enumerator: sac_get_supported_format_enumerator,
    get_max_frame_count: sac_get_max_frame_count,
    is_audio_object_format_supported: sac_is_audio_object_format_supported,
    is_spatial_audio_stream_available: sac_is_spatial_audio_stream_available,
    activate_spatial_audio_stream: sac_activate_spatial_audio_stream,
    is_offload_capable: sac_is_offload_capable,
    get_max_frame_count_for_category: sac_get_max_frame_count_for_category,
};

pub(super) unsafe extern "win64" fn sac_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || is_spatial_audio_client_iid(&id) {
            unsafe {
                *ppv = this;
                sac_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn sac_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioClientObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn sac_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioClientObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut SpatialAudioClientObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn sac_get_static_object_position(
    _this: *mut c_void,
    obj_type: u32,
    x: *mut f32,
    y: *mut f32,
    z: *mut f32,
) -> i32 {
    if x.is_null() || y.is_null() || z.is_null() {
        return E_POINTER;
    }
    let (px, py, pz) = match obj_type {
        AUDIO_OBJECT_TYPE_FRONT_LEFT => (-0.5, 0.0, -0.866_025_4),
        AUDIO_OBJECT_TYPE_FRONT_RIGHT => (0.5, 0.0, -0.866_025_4),
        AUDIO_OBJECT_TYPE_FRONT_CENTER | AUDIO_OBJECT_TYPE_LOW_FREQUENCY => (0.0, 0.0, -1.0),
        AUDIO_OBJECT_TYPE_SIDE_LEFT => (-1.0, 0.0, 0.0),
        AUDIO_OBJECT_TYPE_SIDE_RIGHT => (1.0, 0.0, 0.0),
        AUDIO_OBJECT_TYPE_BACK_LEFT => (-0.707_106_77, 0.0, 0.707_106_77),
        AUDIO_OBJECT_TYPE_BACK_RIGHT => (0.707_106_77, 0.0, 0.707_106_77),
        AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT => (-0.5, 0.707_106_77, -0.5),
        AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT => (0.5, 0.707_106_77, -0.5),
        AUDIO_OBJECT_TYPE_TOP_BACK_LEFT => (-0.5, 0.707_106_77, 0.5),
        AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT => (0.5, 0.707_106_77, 0.5),
        AUDIO_OBJECT_TYPE_BACK_CENTER => (0.0, 0.0, 1.0),
        _ => (0.0, 0.0, -1.0),
    };
    unsafe {
        *x = px;
        *y = py;
        *z = pz;
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sac_get_native_static_object_type_mask(
    _this: *mut c_void,
    mask: *mut u32,
) -> i32 {
    if mask.is_null() {
        return E_POINTER;
    }
    unsafe { *mask = AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT };
    S_OK
}

pub(super) unsafe extern "win64" fn sac_get_max_dynamic_object_count(
    _this: *mut c_void,
    value: *mut u32,
) -> i32 {
    if value.is_null() {
        return E_POINTER;
    }
    unsafe { *value = 128 };
    S_OK
}

pub(super) unsafe extern "win64" fn sac_get_supported_format_enumerator(
    _this: *mut c_void,
    enumerator: *mut *mut c_void,
) -> i32 {
    if enumerator.is_null() {
        return E_POINTER;
    }
    let obj = Box::new(AudioFormatEnumeratorObj {
        vtbl: &AUDIO_FORMAT_ENUMERATOR_VTBL,
        refs: AtomicU32::new(1),
        format: WaveFormatEx {
            w_format_tag: 3,
            n_channels: 1,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 192_000,
            n_block_align: 4,
            w_bits_per_sample: 32,
            cb_size: 0,
        },
    });
    unsafe { *enumerator = Box::into_raw(obj).cast() };
    S_OK
}

pub(super) fn spatial_frame_count_for_format(format: *const WaveFormatEx) -> (u32, u32) {
    let sample_rate = if format.is_null() {
        48_000
    } else {
        let fmt = unsafe { ptr::read_unaligned(format) };
        fmt.n_samples_per_sec.max(8_000)
    };
    let frame_count = (sample_rate / 100).max(256);
    (sample_rate, frame_count)
}

pub(super) unsafe extern "win64" fn sac_get_max_frame_count(
    _this: *mut c_void,
    format: *const WaveFormatEx,
    frame_count: *mut u32,
) -> i32 {
    if frame_count.is_null() {
        return E_POINTER;
    }
    let (_, frames) = spatial_frame_count_for_format(format);
    unsafe { *frame_count = frames };
    S_OK
}

pub(super) unsafe extern "win64" fn sac_is_audio_object_format_supported(
    _this: *mut c_void,
    format: *const WaveFormatEx,
) -> i32 {
    if format.is_null() {
        return E_POINTER;
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sac_is_spatial_audio_stream_available(
    _this: *mut c_void,
    _stream_uuid: *const [u8; 16],
    _auxiliary_info: *const c_void,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn sac_is_offload_capable(
    _this: *mut c_void,
    _category: u32,
    is_offload_capable: *mut i32,
) -> i32 {
    if is_offload_capable.is_null() {
        return E_POINTER;
    }
    unsafe { *is_offload_capable = 0 };
    S_OK
}

pub(super) unsafe extern "win64" fn sac_get_max_frame_count_for_category(
    this: *mut c_void,
    _category: u32,
    _offload_enabled: i32,
    format: *const WaveFormatEx,
    frame_count: *mut u32,
) -> i32 {
    unsafe { sac_get_max_frame_count(this, format, frame_count) }
}

pub(super) fn is_spatial_stream_iid(id: &[u8; 16]) -> bool {
    *id == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
        || *id == IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
}

impl Drop for SpatialAudioStreamState {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        self.running.store(false, Ordering::Release);
        if let Ok(mut inner) = self.inner.lock() {
            inner.objects.clear();
            if inner.stream != 0 {
                if let Some(api) = load_sdl_audio() {
                    unsafe { (api.destroy_audio_stream)(inner.stream as *mut c_void) };
                }
                inner.stream = 0;
            }
        }
    }
}

pub(super) unsafe extern "win64" fn sac_activate_spatial_audio_stream(
    _this: *mut c_void,
    activation_params: *const c_void,
    riid: *const [u8; 16],
    stream_out: *mut *mut c_void,
) -> i32 {
    if stream_out.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id != IID_IUNKNOWN && !is_spatial_stream_iid(&id) {
            unsafe { *stream_out = ptr::null_mut() };
            return E_NOINTERFACE;
        }
    }
    let mut sample_rate = 48_000u32;
    let mut frame_count = 480u32;
    let mut static_mask = AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT;
    let mut max_dynamic = 128u32;
    let mut event_handle = 0isize;
    if !activation_params.is_null() {
        let pv = unsafe { &*(activation_params as *const PropVariantBlob) };
        if pv.vt == VT_BLOB
            && !pv.p_data.is_null()
            && (pv.cb_size as usize)
                >= std::mem::size_of::<SpatialAudioObjectRenderStreamActivationParams>()
        {
            let params = unsafe {
                ptr::read_unaligned(
                    pv.p_data as *const SpatialAudioObjectRenderStreamActivationParams,
                )
            };
            let (rate, frames) = spatial_frame_count_for_format(params.object_format);
            sample_rate = rate;
            frame_count = frames;
            static_mask = params.static_object_type_mask;
            max_dynamic = params.max_dynamic_object_count;
            event_handle = params.event_handle;
        }
    }
    tracing::debug!(
        sample_rate,
        static_mask,
        max_dynamic,
        event_handle,
        frame_count,
        "ISpatialAudioClient::ActivateSpatialAudioStream"
    );
    let sdl_stream = open_sdl_stream(sample_rate, 2, true) as usize;
    let period_ms = ((frame_count as u64 * 1000) / (sample_rate.max(1) as u64)).clamp(1, 50);
    let clock_state = Arc::new(WasapiState {
        inner: Mutex::new(WasapiInner {
            stream: 0,
            sample_rate,
            bytes_per_frame: 8,
            buffer_frames: frame_count,
            staging: Vec::new(),
        }),
        running: AtomicBool::new(false),
        closed: AtomicBool::new(false),
        pacer_spawned: AtomicBool::new(false),
        event_handle: AtomicIsize::new(0),
        frames_written: AtomicU64::new(0),
    });
    let state = Arc::new(SpatialAudioStreamState {
        inner: Mutex::new(SpatialAudioStreamInner {
            stream: sdl_stream,
            frame_count,
            max_dynamic,
            mix_buf: vec![0.0f32; frame_count as usize * 2],
            objects: Vec::new(),
            declick: Declick::new(sample_rate),
            pause_when_drained: false,
        }),
        clock_state,
        running: AtomicBool::new(false),
        closed: AtomicBool::new(false),
        pacer_spawned: AtomicBool::new(false),
        event_handle: AtomicIsize::new(event_handle),
        period_ms,
    });
    let obj = Box::new(SpatialAudioStreamObj {
        vtbl: &SPATIAL_AUDIO_STREAM_VTBL,
        refs: AtomicU32::new(1),
        state,
    });
    unsafe { *stream_out = Box::into_raw(obj).cast() };
    S_OK
}

