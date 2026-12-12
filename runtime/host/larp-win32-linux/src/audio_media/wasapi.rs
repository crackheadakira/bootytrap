use super::*;

impl Drop for WasapiState {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
        if let Ok(mut inner) = self.inner.lock() {
            if inner.stream != 0 {
                if let Some(api) = load_sdl_audio() {
                    unsafe { (api.destroy_audio_stream)(inner.stream as *mut c_void) };
                }
                inner.stream = 0;
            }
        }
    }
}

pub(super) static AUDIO_CLIENT_VTBL: AudioClientVtbl = AudioClientVtbl {
    query_interface: ac_qi,
    add_ref: ac_add_ref,
    release: ac_release,
    initialize: ac_initialize,
    get_buffer_size: ac_get_buffer_size,
    get_stream_latency: ac_get_stream_latency,
    get_current_padding: ac_get_current_padding,
    is_format_supported: ac_is_format_supported,
    get_mix_format: ac_get_mix_format,
    get_device_period: ac_get_device_period,
    start: ac_start,
    stop: ac_stop,
    reset: ac_reset,
    set_event_handle: ac_set_event_handle,
    get_service: ac_get_service,
    is_offload_capable: ac_is_offload_capable,
    set_client_properties: ac_set_client_properties,
    get_buffer_size_limits: ac_get_buffer_size_limits,
    get_shared_mode_engine_period: ac_get_shared_mode_engine_period,
    get_current_shared_mode_engine_period: ac_get_current_shared_mode_engine_period,
    initialize_shared_audio_stream: ac_initialize_shared_audio_stream,
};

pub(super) unsafe extern "win64" fn ac_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || is_audio_client_iid(&id) {
            unsafe {
                *ppv = this;
                ac_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn ac_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn ac_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioClientObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn ac_initialize(
    this: *mut c_void,
    _share_mode: u32,
    _stream_flags: u32,
    hns_buffer_duration: i64,
    _hns_periodicity: i64,
    p_format: *const WaveFormatEx,
    _session_guid: *const [u8; 16],
) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let (sample_rate, channels, bits, is_float) = if p_format.is_null() {
        (48_000u32, 2u16, 32u16, true)
    } else {
        let fmt = unsafe { ptr::read_unaligned(p_format) };
        let float =
            fmt.w_format_tag == 3 || (fmt.w_format_tag == 0xFFFE && fmt.w_bits_per_sample == 32);
        (
            fmt.n_samples_per_sec.max(8000),
            fmt.n_channels.max(1),
            fmt.w_bits_per_sample.max(16),
            float,
        )
    };
    let bytes_per_frame = (channels as usize) * ((bits as usize) / 8).max(2);
    let dur_100ns = hns_buffer_duration.max(200_000) as u64;
    let buffer_frames = ((sample_rate as u64 * dur_100ns) / 10_000_000).max(480) as u32;
    tracing::debug!(share_mode = _share_mode, stream_flags = _stream_flags, hns_buffer_duration, sample_rate, channels, buffer_frames, "IAudioClient::Initialize");
    let stream = open_sdl_stream(sample_rate, channels, is_float) as usize;
    if let Ok(mut inner) = obj.state.inner.lock() {
        inner.stream = stream;
        inner.sample_rate = sample_rate;
        inner.bytes_per_frame = bytes_per_frame;
        inner.buffer_frames = buffer_frames;
        inner
            .staging
            .resize(buffer_frames as usize * bytes_per_frame, 0);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_buffer_size(this: *mut c_void, p_frames: *mut u32) -> i32 {
    if p_frames.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let frames = obj
        .state
        .inner
        .lock()
        .map(|i| i.buffer_frames)
        .unwrap_or(960);
    unsafe { *p_frames = frames };
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_stream_latency(_this: *mut c_void, phns: *mut i64) -> i32 {
    if phns.is_null() {
        return E_POINTER;
    }
    unsafe { *phns = 100_000 };
    S_OK
}

pub(super) fn wasapi_queued_frames(inner: &WasapiInner) -> u32 {
    if inner.stream == 0 || inner.bytes_per_frame == 0 {
        return 0;
    }
    let Some(api) = load_sdl_audio() else {
        return 0;
    };
    let queued_bytes = unsafe { (api.get_audio_stream_queued)(inner.stream as *mut c_void) };
    if queued_bytes <= 0 {
        return 0;
    }
    ((queued_bytes as usize) / inner.bytes_per_frame).min(inner.buffer_frames as usize) as u32
}

pub(super) unsafe extern "win64" fn ac_get_current_padding(this: *mut c_void, p_padding: *mut u32) -> i32 {
    if p_padding.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let padding = obj
        .state
        .inner
        .lock()
        .map(|inner| wasapi_queued_frames(&inner))
        .unwrap_or(0);
    unsafe { *p_padding = padding };
    S_OK
}

pub(super) unsafe extern "win64" fn ac_is_format_supported(
    _this: *mut c_void,
    _share_mode: u32,
    p_format: *const WaveFormatEx,
    pp_closest: *mut *mut WaveFormatEx,
) -> i32 {
    if p_format.is_null() {
        return E_POINTER;
    }
    if !pp_closest.is_null() {
        unsafe { *pp_closest = ptr::null_mut() };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_mix_format(
    _this: *mut c_void,
    pp_format: *mut *mut WaveFormatEx,
) -> i32 {
    if pp_format.is_null() {
        return E_POINTER;
    }
    let mem = unsafe { libc::malloc(std::mem::size_of::<WaveFormatExtensible>()) };
    if mem.is_null() {
        return E_POINTER;
    }
    let fmt = WaveFormatExtensible {
        format: WaveFormatEx {
            w_format_tag: 0xFFFE,
            n_channels: 2,
            n_samples_per_sec: 48_000,
            n_avg_bytes_per_sec: 48_000 * 8,
            n_block_align: 8,
            w_bits_per_sample: 32,
            cb_size: 22,
        },
        valid_bits_per_sample: 32,
        dw_channel_mask: 0x3,
        sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    };
    unsafe {
        ptr::write_unaligned(mem as *mut WaveFormatExtensible, fmt);
        *pp_format = mem.cast();
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_device_period(
    _this: *mut c_void,
    p_default: *mut i64,
    p_min: *mut i64,
) -> i32 {
    if !p_default.is_null() {
        unsafe { *p_default = 100_000 };
    }
    if !p_min.is_null() {
        unsafe { *p_min = 30_000 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_start(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let event_handle = obj.state.event_handle.load(Ordering::Acquire);
    tracing::debug!(event_handle, "IAudioClient::Start");
    obj.state.running.store(true, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.resume_audio_stream_device)(inner.stream as *mut c_void) };
            }
        }
    }
    if event_handle != 0 {
        spawn_wasapi_event_pacer(Arc::clone(&obj.state));
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_stop(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.state.running.store(false, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.pause_audio_stream_device)(inner.stream as *mut c_void) };
            }
        }
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_reset(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.state.frames_written.store(0, Ordering::Release);
    if let Ok(inner) = obj.state.inner.lock() {
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.clear_audio_stream)(inner.stream as *mut c_void) };
            }
        }
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_set_event_handle(this: *mut c_void, handle: isize) -> i32 {
    tracing::debug!(handle, "IAudioClient::SetEventHandle");
    let obj = unsafe { &*(this as *const AudioClientObj) };
    obj.state.event_handle.store(handle, Ordering::Release);
    if handle != 0 && obj.state.running.load(Ordering::Acquire) {
        spawn_wasapi_event_pacer(Arc::clone(&obj.state));
    }
    S_OK
}

pub(super) fn spawn_wasapi_event_pacer(state: Arc<WasapiState>) {
    if state.pacer_spawned.swap(true, Ordering::AcqRel) {
        return;
    }
    let (sample_rate, buffer_frames) = state
        .inner
        .lock()
        .map(|i| (i.sample_rate, u64::from(i.buffer_frames)))
        .unwrap_or((48_000, 960));
    let period_frames = (u64::from(sample_rate) / 100).max(1);
    let mut pacer = CushionPacer::new(
        Duration::from_millis(10),
        period_frames,
        buffer_frames.max(1),
        Instant::now(),
    );
    let weak: Weak<WasapiState> = Arc::downgrade(&state);
    if std::thread::Builder::new()
        .name("wasapi-pacer".to_owned())
        .spawn(move || {
            loop {
                let Some(st) = weak.upgrade() else {
                    break;
                };
                if st.closed.load(Ordering::Acquire) {
                    break;
                }
                if st.running.load(Ordering::Acquire) {
                    let queued = st
                        .inner
                        .lock()
                        .ok()
                        .filter(|inner| inner.stream != 0)
                        .map(|inner| u64::from(wasapi_queued_frames(&inner)))
                        .unwrap_or(buffer_frames.saturating_sub(1));
                    let h = st.event_handle.load(Ordering::Acquire);
                    if pacer.step(Instant::now(), queued) && h != 0 {
                        signal_win32_event(h);
                    }
                } else {
                    pacer.idle(Instant::now());
                }
                drop(st);
                sleep_until(pacer.deadline());
            }
        })
        .is_err()
    {
        state.pacer_spawned.store(false, Ordering::Release);
    }
}

pub(super) unsafe extern "win64" fn ac_is_offload_capable(
    _this: *mut c_void,
    _category: u32,
    pb_offload: *mut i32,
) -> i32 {
    if !pb_offload.is_null() {
        unsafe { *pb_offload = 0 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_set_client_properties(
    _this: *mut c_void,
    _props: *const c_void,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_buffer_size_limits(
    _this: *mut c_void,
    _p_format: *const WaveFormatEx,
    _event_driven: i32,
    phns_min: *mut i64,
    phns_max: *mut i64,
) -> i32 {
    if !phns_min.is_null() {
        unsafe { *phns_min = 30_000 };
    }
    if !phns_max.is_null() {
        unsafe { *phns_max = 1_000_000 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_shared_mode_engine_period(
    _this: *mut c_void,
    _p_format: *const WaveFormatEx,
    p_default: *mut u32,
    p_fundamental: *mut u32,
    p_min: *mut u32,
    p_max: *mut u32,
) -> i32 {
    if !p_default.is_null() {
        unsafe { *p_default = 480 };
    }
    if !p_fundamental.is_null() {
        unsafe { *p_fundamental = 480 };
    }
    if !p_min.is_null() {
        unsafe { *p_min = 480 };
    }
    if !p_max.is_null() {
        unsafe { *p_max = 480 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_get_current_shared_mode_engine_period(
    this: *mut c_void,
    pp_format: *mut *mut WaveFormatEx,
    p_current: *mut u32,
) -> i32 {
    if !pp_format.is_null() {
        let hr = unsafe { ac_get_mix_format(this, pp_format) };
        if hr != S_OK {
            return hr;
        }
    }
    if !p_current.is_null() {
        unsafe { *p_current = 480 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn ac_initialize_shared_audio_stream(
    this: *mut c_void,
    stream_flags: u32,
    period_in_frames: u32,
    p_format: *const WaveFormatEx,
    session_guid: *const [u8; 16],
) -> i32 {
    let dur = (period_in_frames.max(480) as i64) * 10_000_000 / 48_000;
    unsafe { ac_initialize(this, 0, stream_flags, dur, 0, p_format, session_guid) }
}

pub(super) unsafe extern "win64" fn ac_get_service(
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
    let obj = unsafe { &*(this as *const AudioClientObj) };
    let id = unsafe { *riid };
    if id == IID_IAUDIO_RENDER_CLIENT {
        let rc = Box::new(AudioRenderClientObj {
            vtbl: &AUDIO_RENDER_CLIENT_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&obj.state),
        });
        unsafe { *ppv = Box::into_raw(rc).cast() };
        S_OK
    } else if id == IID_IAUDIO_CLOCK {
        let clk = Box::new(AudioClockObj {
            vtbl: &AUDIO_CLOCK_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&obj.state),
        });
        unsafe { *ppv = Box::into_raw(clk).cast() };
        S_OK
    } else {
        unsafe { *ppv = ptr::null_mut() };
        E_NOINTERFACE
    }
}

pub(super) static AUDIO_RENDER_CLIENT_VTBL: AudioRenderClientVtbl = AudioRenderClientVtbl {
    query_interface: arc_qi,
    add_ref: arc_add_ref,
    release: arc_release,
    get_buffer: arc_get_buffer,
    release_buffer: arc_release_buffer,
};

pub(super) unsafe extern "win64" fn arc_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || id == IID_IAUDIO_RENDER_CLIENT {
            unsafe {
                *ppv = this;
                arc_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn arc_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn arc_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioRenderClientObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn arc_get_buffer(
    this: *mut c_void,
    num_frames: u32,
    pp_data: *mut *mut u8,
) -> i32 {
    if pp_data.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return E_POINTER;
    };
    let need = (num_frames as usize) * inner.bytes_per_frame.max(4);
    if inner.staging.len() < need {
        inner.staging.resize(need, 0);
    }
    unsafe { *pp_data = inner.staging.as_mut_ptr() };
    S_OK
}

pub(super) unsafe extern "win64" fn arc_release_buffer(this: *mut c_void, num_frames: u32, flags: u32) -> i32 {
    let obj = unsafe { &*(this as *const AudioRenderClientObj) };
    obj.state
        .frames_written
        .fetch_add(num_frames as u64, Ordering::Relaxed);
    if num_frames == 0 {
        return S_OK;
    }
    let Ok(mut inner) = obj.state.inner.lock() else {
        return S_OK;
    };
    let byte_len = (num_frames as usize) * inner.bytes_per_frame;
    if (flags & 0x2) != 0 && byte_len <= inner.staging.len() {
        inner.staging[..byte_len].fill(0);
    }
    if inner.stream != 0 && byte_len <= inner.staging.len() {
        if let Some(api) = load_sdl_audio() {
            let max_bytes = (inner.buffer_frames as usize)
                .saturating_mul(inner.bytes_per_frame)
                .saturating_mul(2);
            let queued =
                unsafe { (api.get_audio_stream_queued)(inner.stream as *mut c_void) }.max(0)
                    as usize;
            if max_bytes == 0 || queued < max_bytes {
                let _ = unsafe {
                    (api.put_audio_stream_data)(
                        inner.stream as *mut c_void,
                        inner.staging.as_ptr().cast(),
                        byte_len as c_int,
                    )
                };
            }
        }
    }
    S_OK
}

pub(super) static AUDIO_CLOCK_VTBL: AudioClockVtbl = AudioClockVtbl {
    query_interface: clk_qi,
    add_ref: clk_add_ref,
    release: clk_release,
    get_frequency: clk_get_frequency,
    get_position: clk_get_position,
    get_characteristics: clk_get_characteristics,
};

pub(super) unsafe extern "win64" fn clk_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || id == IID_IAUDIO_CLOCK {
            unsafe {
                *ppv = this;
                clk_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn clk_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClockObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn clk_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const AudioClockObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut AudioClockObj) });
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn clk_get_frequency(this: *mut c_void, p_freq: *mut u64) -> i32 {
    if p_freq.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClockObj) };
    let rate = obj
        .state
        .inner
        .lock()
        .map(|i| i.sample_rate as u64)
        .unwrap_or(48_000);
    unsafe { *p_freq = rate };
    S_OK
}

pub(super) unsafe extern "win64" fn clk_get_position(
    this: *mut c_void,
    p_pos: *mut u64,
    p_qpc: *mut u64,
) -> i32 {
    if p_pos.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const AudioClockObj) };
    unsafe { *p_pos = obj.state.frames_written.load(Ordering::Relaxed) };
    if !p_qpc.is_null() {
        unsafe { *p_qpc = mf_get_system_time() as u64 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn clk_get_characteristics(_this: *mut c_void, p_chars: *mut u32) -> i32 {
    if !p_chars.is_null() {
        unsafe { *p_chars = 1 };
    }
    S_OK
}

