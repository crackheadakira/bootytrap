use super::*;

pub(super) fn ensure_xaudio2_engine_thread(state: &Arc<XAudio2EngineState>) {
    if state.closed.load(Ordering::Acquire) || state.thread_spawned.swap(true, Ordering::AcqRel) {
        return;
    }
    let thread_state = Arc::clone(state);
    match std::thread::Builder::new()
        .name("xaudio2-engine".to_owned())
        .spawn(move || {
            let _ = larp_loader::linux::teb::init_thread_teb();
            let tid = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
            thread_state.engine_tid.store(tid, Ordering::Release);
            let quantum = Duration::from_micros(XAUDIO2_QUANTUM_US);
            let mut deadline = Instant::now() + quantum;
            while !thread_state.closed.load(Ordering::Acquire) {
                sleep_until(deadline);
                let tick = advance_deadline(deadline, Instant::now(), quantum, XAUDIO2_MAX_CATCHUP_QUANTA);
                deadline = tick.next_deadline;
                if thread_state.running.load(Ordering::Acquire) {
                    for _ in 0..tick.due {
                        pump_xaudio2_quantum(&thread_state);
                    }
                }
            }
            thread_state.engine_tid.store(0, Ordering::Release);
        }) {
        Ok(handle) => {
            if let Ok(mut slot) = state.thread_handle.lock() {
                *slot = Some(handle);
            }
        }
        Err(_) => {
            state.thread_spawned.store(false, Ordering::Release);
        }
    }
}

pub(super) fn pump_xaudio2_quantum(state: &XAudio2EngineState) {
    {
        let _cb_guard = state.engine_cb_lock.lock().unwrap_or_else(|e| e.into_inner());
        let start_cbs: Vec<usize> = state
            .engine_callbacks
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        for cb in start_cbs {
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2EngineCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_processing_pass_start)(cb_ptr.cast()) };
                }
            }
        }
    }

    let voices: Vec<Arc<XAudio2SourceVoiceState>> = state
        .source_voices
        .lock()
        .map(|g| g.clone())
        .unwrap_or_default();
    for voice in voices {
        let _voice_guard = voice.callback_lock.lock().unwrap_or_else(|e| e.into_inner());
        if voice.destroyed.load(Ordering::Acquire) || !voice.started.load(Ordering::Acquire) {
            continue;
        }
        let quantum_frames = ((voice.sample_rate as u64) * 256 / 48_000).max(1);
        let frame_bytes = (voice.channels as usize) * ((voice.bits_per_sample as usize) / 8).max(2);
        let quantum_bytes = (quantum_frames as usize).saturating_mul(frame_bytes) as u32;

        let cb = voice.callback.load(Ordering::Acquire);
        if cb != 0 {
            let cb_ptr = cb as *mut *const XAudio2VoiceCallbackVtbl;
            let vtbl = unsafe { *cb_ptr };
            if !vtbl.is_null() {
                unsafe { ((*vtbl).on_voice_processing_pass_start)(cb_ptr.cast(), quantum_bytes) };
            }
        }

        let mut started_ctxs = Vec::new();
        let mut ended = Vec::new();
        let mut frames_consumed = 0u64;
        if let Ok(mut q) = voice.queued_buffers.lock() {
            let mut budget = quantum_frames;
            if voice.stream != 0
                && frame_bytes > 0
                && let Some(api) = load_sdl_audio()
            {
                let sdl_queued_bytes =
                    unsafe { (api.get_audio_stream_queued)(voice.stream as *mut c_void) }.max(0)
                        as usize;
                let sdl_queued_frames = (sdl_queued_bytes / frame_bytes) as u64;
                let logical_remaining: u64 = q.iter().map(|b| b.remaining_frames).sum();
                if sdl_queued_frames > logical_remaining.saturating_add(quantum_frames * 4) {
                    budget = 0;
                }
            }
            while let Some(front) = q.front_mut() {
                if !front.started {
                    front.started = true;
                    started_ctxs.push(front.context);
                }
                if front.remaining_frames == 0 {
                    if let Some(buf) = q.pop_front() {
                        ended.push((buf.context, buf.end_of_stream));
                    }
                    continue;
                }
                if budget == 0 {
                    break;
                }
                let take = front.remaining_frames.min(budget);
                front.remaining_frames -= take;
                budget -= take;
                frames_consumed = frames_consumed.saturating_add(take);
                if front.remaining_frames == 0 {
                    if let Some(buf) = q.pop_front() {
                        ended.push((buf.context, buf.end_of_stream));
                    }
                } else {
                    break;
                }
            }
        }

        if frames_consumed > 0 {
            voice
                .samples_played
                .fetch_add(frames_consumed, Ordering::Relaxed);
        }

        for ctx in started_ctxs {
            if voice.destroyed.load(Ordering::Acquire) {
                break;
            }
            let cb = voice.callback.load(Ordering::Acquire);
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2VoiceCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_buffer_start)(cb_ptr.cast(), ctx as *mut c_void) };
                }
            }
        }

        for (ctx, end_of_stream) in ended {
            if voice.destroyed.load(Ordering::Acquire) {
                break;
            }
            let cb = voice.callback.load(Ordering::Acquire);
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2VoiceCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_buffer_end)(cb_ptr.cast(), ctx as *mut c_void) };
                    if end_of_stream {
                        unsafe { ((*vtbl).on_stream_end)(cb_ptr.cast()) };
                    }
                }
            }
        }

        if !voice.destroyed.load(Ordering::Acquire) {
            let cb = voice.callback.load(Ordering::Acquire);
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2VoiceCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_voice_processing_pass_end)(cb_ptr.cast()) };
                }
            }
        }
    }

    {
        let _cb_guard = state.engine_cb_lock.lock().unwrap_or_else(|e| e.into_inner());
        let end_cbs: Vec<usize> = state
            .engine_callbacks
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default();
        for cb in end_cbs {
            if cb != 0 {
                let cb_ptr = cb as *mut *const XAudio2EngineCallbackVtbl;
                let vtbl = unsafe { *cb_ptr };
                if !vtbl.is_null() {
                    unsafe { ((*vtbl).on_processing_pass_end)(cb_ptr.cast()) };
                }
            }
        }
    }
}

pub(super) static XAUDIO2_VTBL: XAudio2Vtbl = XAudio2Vtbl {
    query_interface: xa2_qi,
    add_ref: xa2_add_ref,
    release: xa2_release,
    register_for_callbacks: xa2_reg_cb,
    unregister_for_callbacks: xa2_unreg_cb,
    create_mastering_voice: xa2_create_mastering,
    create_submix_voice: xa2_create_submix,
    create_source_voice: xa2_create_source,
    start_engine: xa2_start_engine,
    stop_engine: xa2_stop_engine,
    commit_changes: xa2_commit_changes,
    get_performance_data: xa2_get_perf,
    set_debug_configuration: xa2_set_debug,
};

pub(super) unsafe extern "win64" fn xa2_qi(
    this: *mut c_void,
    _riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = this;
        xa2_add_ref(this);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn xa2_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let boxed = unsafe { Box::from_raw(this as *mut XAudio2Obj) };
        boxed.state.running.store(false, Ordering::Release);
        boxed.state.closed.store(true, Ordering::Release);
        let handle = boxed
            .state
            .thread_handle
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        if let Some(h) = handle {
            if h.thread().id() != std::thread::current().id() {
                let _ = h.join();
            }
        }
        drop(boxed);
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn xa2_reg_cb(this: *mut c_void, cb: *mut c_void) -> i32 {
    tracing::debug!(cb = cb as usize, "IXAudio2::RegisterForCallbacks");
    if cb.is_null() {
        return E_INVALIDARG;
    }
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    if let Ok(mut list) = obj.state.engine_callbacks.lock() {
        let addr = cb as usize;
        if !list.contains(&addr) {
            list.push(addr);
        }
    }
    if obj.state.running.load(Ordering::Acquire) {
        ensure_xaudio2_engine_thread(&obj.state);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_unreg_cb(this: *mut c_void, cb: *mut c_void) {
    if cb.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    if let Ok(mut list) = obj.state.engine_callbacks.lock() {
        let addr = cb as usize;
        list.retain(|&x| x != addr);
    }
    let cur_tid = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
    if obj.state.engine_tid.load(Ordering::Acquire) != cur_tid {
        let _drain = obj
            .state
            .engine_cb_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
    }
}

pub(super) unsafe extern "win64" fn xa2_create_mastering(
    _this: *mut c_void,
    pp_voice: *mut *mut c_void,
    channels: u32,
    sample_rate: u32,
    _flags: u32,
    _device_id: *const u16,
    _effect_chain: *const c_void,
    _category: u32,
) -> i32 {
    if pp_voice.is_null() {
        return E_POINTER;
    }
    let ch = if channels == 0 { 2 } else { channels };
    let rate = if sample_rate == 0 {
        48_000
    } else {
        sample_rate
    };
    let voice = Box::new(XAudio2MasteringVoiceObj {
        vtbl: &XAUDIO2_MASTERING_VTBL,
        channels: ch,
        sample_rate: rate,
        volume: Mutex::new(1.0),
    });
    unsafe { *pp_voice = Box::into_raw(voice).cast() };
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_create_submix(
    this: *mut c_void,
    pp_voice: *mut *mut c_void,
    channels: u32,
    sample_rate: u32,
    flags: u32,
    _stage: u32,
    _send_list: *const c_void,
    effect_chain: *const c_void,
) -> i32 {
    unsafe {
        xa2_create_mastering(
            this,
            pp_voice,
            channels,
            sample_rate,
            flags,
            ptr::null(),
            effect_chain,
            0,
        )
    }
}

pub(super) unsafe extern "win64" fn xa2_create_source(
    this: *mut c_void,
    pp_voice: *mut *mut c_void,
    p_format: *const WaveFormatEx,
    _flags: u32,
    _max_freq_ratio: f32,
    p_callback: *mut c_void,
    _send_list: *const c_void,
    _effect_chain: *const c_void,
) -> i32 {
    if pp_voice.is_null() {
        return E_POINTER;
    }
    let engine = unsafe { &*(this as *const XAudio2Obj) };
    let (sample_rate, channels, bits, is_float) = if p_format.is_null() {
        (48_000u32, 2u16, 16u16, false)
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
    let stream = open_sdl_stream(sample_rate, channels, is_float) as usize;
    let voice_state = Arc::new(XAudio2SourceVoiceState {
        channels: channels as u32,
        sample_rate,
        bits_per_sample: bits,
        stream,
        callback: AtomicUsize::new(p_callback as usize),
        started: AtomicBool::new(false),
        destroyed: AtomicBool::new(false),
        samples_played: AtomicU64::new(0),
        queued_buffers: Mutex::new(VecDeque::new()),
        callback_lock: Mutex::new(()),
        engine: Arc::clone(&engine.state),
    });
    if let Ok(mut list) = engine.state.source_voices.lock() {
        list.push(Arc::clone(&voice_state));
    }
    let voice = Box::new(XAudio2SourceVoiceObj {
        vtbl: &XAUDIO2_SOURCE_VTBL,
        state: voice_state,
        volume: Mutex::new(1.0),
        freq_ratio: Mutex::new(1.0),
    });
    unsafe { *pp_voice = Box::into_raw(voice).cast() };
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_start_engine(this: *mut c_void) -> i32 {
    tracing::debug!("IXAudio2::StartEngine");
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    obj.state.running.store(true, Ordering::Release);
    ensure_xaudio2_engine_thread(&obj.state);
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_stop_engine(this: *mut c_void) {
    let obj = unsafe { &*(this as *const XAudio2Obj) };
    obj.state.running.store(false, Ordering::Release);
}

pub(super) unsafe extern "win64" fn xa2_commit_changes(_this: *mut c_void, _op_set: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn xa2_get_perf(_this: *mut c_void, p_perf: *mut c_void) {
    if !p_perf.is_null() {
        unsafe { ptr::write_bytes(p_perf.cast::<u8>(), 0, 64) };
    }
}

pub(super) unsafe extern "win64" fn xa2_set_debug(
    _this: *mut c_void,
    _cfg: *const c_void,
    _reserved: *mut c_void,
) {
}

pub(super) static XAUDIO2_MASTERING_VTBL: XAudio2MasteringVtbl = XAudio2MasteringVtbl {
    get_voice_details: mv_get_details,
    set_output_voices: voice_ok_1,
    set_effect_chain: voice_ok_1,
    enable_effect: voice_ok_2,
    disable_effect: voice_ok_2,
    get_effect_state: voice_noop_effect_state,
    set_effect_parameters: voice_ok_4,
    get_effect_parameters: voice_ok_3,
    set_filter_parameters: voice_ok_filter,
    get_filter_parameters: voice_noop_ptr,
    set_output_filter_parameters: voice_ok_out_filter,
    get_output_filter_parameters: voice_noop_2ptr,
    set_volume: mv_set_volume,
    get_volume: mv_get_volume,
    set_channel_volumes: voice_ok_ch_vol,
    get_channel_volumes: voice_noop_ch_vol,
    set_output_matrix: voice_ok_matrix,
    get_output_matrix: voice_noop_matrix,
    destroy_voice: mv_destroy,
    get_channel_mask: mv_get_channel_mask,
};

pub(super) static XAUDIO2_SOURCE_VTBL: XAudio2SourceVtbl = XAudio2SourceVtbl {
    get_voice_details: sv_get_details,
    set_output_voices: voice_ok_1,
    set_effect_chain: voice_ok_1,
    enable_effect: voice_ok_2,
    disable_effect: voice_ok_2,
    get_effect_state: voice_noop_effect_state,
    set_effect_parameters: voice_ok_4,
    get_effect_parameters: voice_ok_3,
    set_filter_parameters: voice_ok_filter,
    get_filter_parameters: voice_noop_ptr,
    set_output_filter_parameters: voice_ok_out_filter,
    get_output_filter_parameters: voice_noop_2ptr,
    set_volume: sv_set_volume,
    get_volume: sv_get_volume,
    set_channel_volumes: voice_ok_ch_vol,
    get_channel_volumes: voice_noop_ch_vol,
    set_output_matrix: voice_ok_matrix,
    get_output_matrix: voice_noop_matrix,
    destroy_voice: sv_destroy,
    start: sv_start,
    stop: sv_stop,
    submit_source_buffer: sv_submit_buffer,
    flush_source_buffers: sv_flush,
    discontinuity: sv_ok_0,
    exit_loop: sv_ok_1,
    get_state: sv_get_state,
    set_frequency_ratio: sv_set_freq_ratio,
    get_frequency_ratio: sv_get_freq_ratio,
    set_source_sample_rate: sv_ok_1,
};

pub(super) unsafe extern "win64" fn voice_ok_1(_this: *mut c_void, _a: *const c_void) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_2(_this: *mut c_void, _a: u32, _b: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_3(_this: *mut c_void, _a: u32, _b: *mut c_void, _c: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_4(
    _this: *mut c_void,
    _a: u32,
    _b: *const c_void,
    _c: u32,
    _d: u32,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_filter(_this: *mut c_void, _p: *const c_void, _op: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_out_filter(
    _this: *mut c_void,
    _dest: *mut c_void,
    _p: *const c_void,
    _op: u32,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_ch_vol(
    _this: *mut c_void,
    _ch: u32,
    _vols: *const f32,
    _op: u32,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_ok_matrix(
    _this: *mut c_void,
    _dest: *mut c_void,
    _src: u32,
    _dst: u32,
    _m: *const f32,
    _op: u32,
) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn voice_noop_effect_state(_this: *mut c_void, _idx: u32, enabled: *mut i32) {
    if !enabled.is_null() {
        unsafe { *enabled = 0 };
    }
}

pub(super) unsafe extern "win64" fn voice_noop_ptr(_this: *mut c_void, _p: *mut c_void) {}

pub(super) unsafe extern "win64" fn voice_noop_2ptr(_this: *mut c_void, _a: *mut c_void, _b: *mut c_void) {}

pub(super) unsafe extern "win64" fn voice_noop_ch_vol(_this: *mut c_void, ch: u32, vols: *mut f32) {
    if !vols.is_null() {
        for i in 0..ch as usize {
            unsafe { *vols.add(i) = 1.0 };
        }
    }
}

pub(super) unsafe extern "win64" fn voice_noop_matrix(
    _this: *mut c_void,
    _dest: *mut c_void,
    _src: u32,
    _dst: u32,
    _m: *mut f32,
) {
}

pub(super) unsafe extern "win64" fn mv_get_details(this: *mut c_void, details: *mut XAudio2VoiceDetails) {
    if details.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2MasteringVoiceObj) };
    unsafe {
        *details = XAudio2VoiceDetails {
            creation_flags: 0,
            active_flags: 0,
            input_channels: obj.channels,
            input_sample_rate: obj.sample_rate,
        };
    }
}

pub(super) unsafe extern "win64" fn mv_set_volume(this: *mut c_void, vol: f32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2MasteringVoiceObj) };
    if let Ok(mut v) = obj.volume.lock() {
        *v = vol;
    }
    S_OK
}

pub(super) unsafe extern "win64" fn mv_get_volume(this: *mut c_void, p_vol: *mut f32) {
    if p_vol.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2MasteringVoiceObj) };
    let vol = obj.volume.lock().map(|v| *v).unwrap_or(1.0);
    unsafe { *p_vol = vol };
}

pub(super) unsafe extern "win64" fn mv_destroy(this: *mut c_void) {
    drop(unsafe { Box::from_raw(this as *mut XAudio2MasteringVoiceObj) });
}

pub(super) unsafe extern "win64" fn mv_get_channel_mask(_this: *mut c_void, p_mask: *mut u32) -> i32 {
    if !p_mask.is_null() {
        unsafe { *p_mask = 0x3 };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sv_get_details(this: *mut c_void, details: *mut XAudio2VoiceDetails) {
    if details.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    unsafe {
        *details = XAudio2VoiceDetails {
            creation_flags: 0,
            active_flags: 0,
            input_channels: obj.state.channels,
            input_sample_rate: obj.state.sample_rate,
        };
    }
}

pub(super) unsafe extern "win64" fn sv_set_volume(this: *mut c_void, vol: f32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    if let Ok(mut v) = obj.volume.lock() {
        *v = vol;
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sv_get_volume(this: *mut c_void, p_vol: *mut f32) {
    if p_vol.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let vol = obj.volume.lock().map(|v| *v).unwrap_or(1.0);
    unsafe { *p_vol = vol };
}

pub(super) unsafe extern "win64" fn sv_destroy(this: *mut c_void) {
    let obj = unsafe { Box::from_raw(this as *mut XAudio2SourceVoiceObj) };
    obj.state.destroyed.store(true, Ordering::Release);
    obj.state.started.store(false, Ordering::Release);
    obj.state.callback.store(0, Ordering::Release);
    if let Ok(mut list) = obj.state.engine.source_voices.lock() {
        list.retain(|v| !Arc::ptr_eq(v, &obj.state));
    }
    let cur_tid = unsafe { libc::syscall(libc::SYS_gettid) as u64 };
    if obj.state.engine.engine_tid.load(Ordering::Acquire) != cur_tid {
        let _drain = obj
            .state
            .callback_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
    }
    if obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            unsafe { (api.destroy_audio_stream)(obj.state.stream as *mut c_void) };
        }
    }
}

pub(super) unsafe extern "win64" fn sv_start(this: *mut c_void, _flags: u32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    obj.state.started.store(true, Ordering::Release);
    if obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            let _ = unsafe { (api.resume_audio_stream_device)(obj.state.stream as *mut c_void) };
        }
    }
    if obj.state.engine.running.load(Ordering::Acquire) {
        ensure_xaudio2_engine_thread(&obj.state.engine);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sv_stop(this: *mut c_void, _flags: u32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    obj.state.started.store(false, Ordering::Release);
    if obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            let _ = unsafe { (api.pause_audio_stream_device)(obj.state.stream as *mut c_void) };
        }
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sv_submit_buffer(
    this: *mut c_void,
    p_buffer: *const XAudio2Buffer,
    _p_wmwa: *const c_void,
) -> i32 {
    if p_buffer.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let buf = unsafe { &*p_buffer };
    let bytes = buf.audio_bytes as usize;
    let frame_bytes =
        (obj.state.channels as usize) * ((obj.state.bits_per_sample as usize) / 8).max(2);
    let frames = if frame_bytes > 0 {
        (bytes / frame_bytes) as u64
    } else {
        0
    };
    let mut q = obj
        .state
        .queued_buffers
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if !buf.p_audio_data.is_null() && bytes > 0 && obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            let ok = unsafe {
                (api.put_audio_stream_data)(
                    obj.state.stream as *mut c_void,
                    buf.p_audio_data.cast(),
                    bytes as c_int,
                )
            };
            if !ok {
                return E_FAIL;
            }
        }
    }
    q.push_back(QueuedVoiceBuffer {
        context: buf.p_context as usize,
        remaining_frames: frames,
        started: false,
        end_of_stream: (buf.flags & XAUDIO2_END_OF_STREAM) != 0,
    });
    S_OK
}

pub(super) unsafe extern "win64" fn sv_flush(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let mut q = obj
        .state
        .queued_buffers
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if obj.state.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            let _ = unsafe { (api.clear_audio_stream)(obj.state.stream as *mut c_void) };
        }
    }
    q.clear();
    S_OK
}

pub(super) unsafe extern "win64" fn sv_ok_0(_this: *mut c_void) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn sv_ok_1(_this: *mut c_void, _a: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn sv_get_state(
    this: *mut c_void,
    p_state: *mut XAudio2VoiceState,
    _flags: u32,
) {
    if p_state.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let (buffers_queued, current_ctx) = obj
        .state
        .queued_buffers
        .lock()
        .map(|q| {
            (
                q.len() as u32,
                q.front()
                    .map(|b| b.context as *mut c_void)
                    .unwrap_or(ptr::null_mut()),
            )
        })
        .unwrap_or((0, ptr::null_mut()));
    unsafe {
        *p_state = XAudio2VoiceState {
            p_current_buffer_context: current_ctx,
            buffers_queued,
            samples_played: obj.state.samples_played.load(Ordering::Relaxed),
        };
    }
}

pub(super) unsafe extern "win64" fn sv_set_freq_ratio(this: *mut c_void, ratio: f32, _op: u32) -> i32 {
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    if let Ok(mut r) = obj.freq_ratio.lock() {
        *r = ratio;
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sv_get_freq_ratio(this: *mut c_void, p_ratio: *mut f32) {
    if p_ratio.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const XAudio2SourceVoiceObj) };
    let ratio = obj.freq_ratio.lock().map(|r| *r).unwrap_or(1.0);
    unsafe { *p_ratio = ratio };
}

pub(super) unsafe extern "win64" fn xaudio2_create(
    pp_xaudio2: *mut *mut c_void,
    flags: u32,
    processor: u32,
) -> i32 {
    tracing::debug!(flags, processor, "XAudio2Create");
    if pp_xaudio2.is_null() {
        return E_POINTER;
    }
    let state = Arc::new(XAudio2EngineState {
        running: AtomicBool::new(true),
        closed: AtomicBool::new(false),
        thread_spawned: AtomicBool::new(false),
        engine_tid: AtomicU64::new(0),
        engine_cb_lock: Mutex::new(()),
        engine_callbacks: Mutex::new(Vec::new()),
        source_voices: Mutex::new(Vec::new()),
        thread_handle: Mutex::new(None),
    });
    let obj = Box::new(XAudio2Obj {
        vtbl: &XAUDIO2_VTBL,
        refs: AtomicU32::new(1),
        state,
    });
    unsafe { *pp_xaudio2 = Box::into_raw(obj).cast() };
    S_OK
}

