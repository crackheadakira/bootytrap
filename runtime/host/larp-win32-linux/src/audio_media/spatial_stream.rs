use super::*;

mod mix;
use mix::*;
pub(in crate::audio_media) use mix::Declick;

#[cfg(test)]
mod tests;

pub(super) static SPATIAL_AUDIO_STREAM_VTBL: SpatialAudioStreamVtbl = SpatialAudioStreamVtbl {
    query_interface: sas_qi,
    add_ref: sas_add_ref,
    release: sas_release,
    get_available_dynamic_object_count: sas_get_available_dynamic_object_count,
    get_service: sas_get_service,
    start: sas_start,
    stop: sas_stop,
    reset: sas_reset,
    begin_updating_audio_objects: sas_begin_updating_audio_objects,
    end_updating_audio_objects: sas_end_updating_audio_objects,
    activate_spatial_audio_object: sas_activate_spatial_audio_object,
};

pub(super) unsafe extern "win64" fn sas_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN || is_spatial_stream_iid(&id) {
            unsafe {
                *ppv = this;
                sas_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn sas_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn sas_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        drop(unsafe { Box::from_raw(this as *mut SpatialAudioStreamObj) });
    }
    prev - 1
}

pub(super) fn spatial_available_dynamic(inner: &SpatialAudioStreamInner) -> u32 {
    let active_dynamic = inner
        .objects
        .iter()
        .filter(|o| {
            o.lock()
                .map(|d| d.obj_type == AUDIO_OBJECT_TYPE_DYNAMIC && d.active)
                .unwrap_or(false)
        })
        .count() as u32;
    inner.max_dynamic.saturating_sub(active_dynamic)
}

pub(super) unsafe extern "win64" fn sas_get_available_dynamic_object_count(
    this: *mut c_void,
    value: *mut u32,
) -> i32 {
    if value.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let avail = obj
        .state
        .inner
        .lock()
        .map(|i| spatial_available_dynamic(&i))
        .unwrap_or(0);
    unsafe { *value = avail };
    S_OK
}

pub(super) unsafe extern "win64" fn sas_get_service(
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
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let id = unsafe { *riid };
    if id == IID_IAUDIO_CLOCK {
        let clk = Box::new(AudioClockObj {
            vtbl: &AUDIO_CLOCK_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&obj.state.clock_state),
        });
        unsafe { *ppv = Box::into_raw(clk).cast() };
        S_OK
    } else {
        unsafe { *ppv = ptr::null_mut() };
        E_NOINTERFACE
    }
}

const SPATIAL_FRAME_BYTES: u64 = 2 * std::mem::size_of::<f32>() as u64;

fn spatial_queued_frames(inner: &SpatialAudioStreamInner) -> Option<u64> {
    if inner.stream == 0 {
        return None;
    }
    let api = load_sdl_audio()?;
    let bytes = unsafe { (api.get_audio_stream_queued)(inner.stream as *mut c_void) };
    Some((bytes.max(0) as u64) / SPATIAL_FRAME_BYTES)
}

fn queue_samples(api: &SdlAudioApi, stream: usize, samples: &[f32]) {
    if samples.is_empty() {
        return;
    }
    let byte_len = (samples.len() * std::mem::size_of::<f32>()) as c_int;
    let _ = unsafe { (api.put_audio_stream_data)(stream as *mut c_void, samples.as_ptr().cast(), byte_len) };
}

/// Pauses a stopped stream once the faded-out tail has been consumed, so the device never freezes mid-waveform.
fn pause_if_drained(state: &SpatialAudioStreamState) {
    let Ok(mut inner) = state.inner.lock() else {
        return;
    };
    if !inner.pause_when_drained || inner.stream == 0 || state.running.load(Ordering::Acquire) {
        return;
    }
    if spatial_queued_frames(&inner).unwrap_or(0) > 0 {
        return;
    }
    if let Some(api) = load_sdl_audio() {
        let _ = unsafe { (api.pause_audio_stream_device)(inner.stream as *mut c_void) };
    }
    inner.pause_when_drained = false;
}

pub(super) fn spawn_spatial_audio_pacer(state: Arc<SpatialAudioStreamState>) {
    if state.pacer_spawned.swap(true, Ordering::AcqRel) {
        return;
    }
    let period = Duration::from_millis(state.period_ms);
    let period_frames = state
        .inner
        .lock()
        .map(|i| u64::from(i.frame_count))
        .unwrap_or(480);
    let sample_rate = state
        .clock_state
        .inner
        .lock()
        .map(|i| i.sample_rate)
        .unwrap_or(48_000);
    let target_frames = cushion_frames(sample_rate).max(period_frames);
    let mut pacer = CushionPacer::new(period, period_frames, target_frames, Instant::now())
        .adaptive(adaptive_cushion_cap_frames(sample_rate));
    let weak: Weak<SpatialAudioStreamState> = Arc::downgrade(&state);
    if std::thread::Builder::new()
        .name("spatial-audio-pacer".to_owned())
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
                        .and_then(|i| spatial_queued_frames(&i))
                        .unwrap_or(target_frames.saturating_sub(1));
                    let h = st.event_handle.load(Ordering::Acquire);
                    let before = pacer.target_frames();
                    let wake = pacer.step(Instant::now(), queued);
                    if pacer.target_frames() != before {
                        tracing::info!(
                            from_ms = before * 1000 / u64::from(sample_rate),
                            to_ms = pacer.target_frames() * 1000 / u64::from(sample_rate),
                            "spatial audio: SDL queue underran, raising the cushion"
                        );
                    }
                    if wake && h != 0 {
                        signal_win32_event(h);
                    }
                } else {
                    pacer.idle(Instant::now());
                    pause_if_drained(&st);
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

pub(super) unsafe extern "win64" fn sas_start(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let event_handle = obj.state.event_handle.load(Ordering::Acquire);
    tracing::debug!(event_handle, "ISpatialAudioObjectRenderStream::Start");
    obj.state.running.store(true, Ordering::Release);
    if let Ok(mut inner) = obj.state.inner.lock() {
        inner.pause_when_drained = false;
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let _ = unsafe { (api.resume_audio_stream_device)(inner.stream as *mut c_void) };
            }
        }
    }
    if event_handle != 0 {
        spawn_spatial_audio_pacer(Arc::clone(&obj.state));
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sas_stop(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    obj.state.running.store(false, Ordering::Release);
    if let Ok(mut inner) = obj.state.inner.lock() {
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let stream = inner.stream;
                inner.declick.fade_out(|tail| queue_samples(api, stream, tail));
                let drained = spatial_queued_frames(&inner).unwrap_or(0) == 0;
                if drained || !obj.state.pacer_spawned.load(Ordering::Acquire) {
                    let _ = unsafe { (api.pause_audio_stream_device)(stream as *mut c_void) };
                } else {
                    inner.pause_when_drained = true;
                }
            }
        }
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sas_reset(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    obj.state
        .clock_state
        .frames_written
        .store(0, Ordering::Release);
    if let Ok(mut inner) = obj.state.inner.lock() {
        inner.objects.clear();
        inner.mix_buf.fill(0.0);
        if inner.stream != 0 {
            if let Some(api) = load_sdl_audio() {
                let stream = inner.stream;
                let queued = spatial_queued_frames(&inner).unwrap_or(0);
                let tail = inner.declick.fade_out_cleared(queued);
                let _ = unsafe { (api.clear_audio_stream)(stream as *mut c_void) };
                if let Some(tail) = tail {
                    queue_samples(api, stream, &tail);
                }
            }
        }
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sas_begin_updating_audio_objects(
    this: *mut c_void,
    available_dynamic: *mut u32,
    frame_count_per_buffer: *mut u32,
) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return E_POINTER;
    };
    let avail = spatial_available_dynamic(&inner);
    let frames = inner.frame_count;
    inner.mix_buf.fill(0.0);
    if !available_dynamic.is_null() {
        unsafe { *available_dynamic = avail };
    }
    if !frame_count_per_buffer.is_null() {
        unsafe { *frame_count_per_buffer = frames };
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sas_end_updating_audio_objects(this: *mut c_void) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        return S_OK;
    };
    let frames = inner.frame_count as usize;
    if inner.mix_buf.len() < frames * 2 {
        inner.mix_buf.resize(frames * 2, 0.0);
    }
    let objects = inner.objects.clone();
    for o in &objects {
        let Ok(mut d) = o.lock() else {
            continue;
        };
        if !d.written {
            continue;
        }
        let (base_l, base_r) = bed_gains(d.obj_type);
        let count = d
            .eos_frames
            .map(|f| (f as usize).min(frames))
            .unwrap_or(frames)
            .min(d.samples.len());
        accumulate(&mut inner.mix_buf, &d.samples[..count], base_l * d.volume, base_r * d.volume);
        d.samples.fill(0.0);
        d.written = false;
    }
    inner
        .objects
        .retain(|o| o.lock().map(|d| !d.end_of_stream).unwrap_or(false));
    let stats = finalize(&mut inner.mix_buf);
    let queued = spatial_queued_frames(&inner);
    let timing = PassTiming {
        at: Instant::now(),
        queued_frames: queued,
        pass_frames: frames as u64,
    };
    report(&inner.mix_buf, stats, timing);
    let inner = &mut *inner;
    if inner.stream != 0 {
        if let Some(api) = load_sdl_audio() {
            if queued == Some(0) {
                inner.declick.recover_from_underrun();
            }
            let stream = inner.stream;
            inner.declick.pass(&inner.mix_buf, |chunk| queue_samples(api, stream, chunk));
        }
    }
    obj.state
        .clock_state
        .frames_written
        .fetch_add(frames as u64, Ordering::Relaxed);
    S_OK
}

pub(super) unsafe extern "win64" fn sas_activate_spatial_audio_object(
    this: *mut c_void,
    obj_type: u32,
    audio_object: *mut *mut c_void,
) -> i32 {
    if audio_object.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioStreamObj) };
    let Ok(mut inner) = obj.state.inner.lock() else {
        unsafe { *audio_object = ptr::null_mut() };
        return E_POINTER;
    };
    let data = Arc::new(Mutex::new(SpatialObjData {
        obj_type,
        active: true,
        end_of_stream: false,
        eos_frames: None,
        written: false,
        volume: 1.0,
        position: [0.0, 0.0, -1.0],
        samples: vec![0.0f32; inner.frame_count as usize],
    }));
    inner.objects.push(Arc::clone(&data));
    let item = Box::new(SpatialAudioObjectObj {
        vtbl: &SPATIAL_AUDIO_OBJECT_VTBL,
        refs: AtomicU32::new(1),
        data,
        stream: Arc::downgrade(&obj.state),
    });
    unsafe { *audio_object = Box::into_raw(item).cast() };
    S_OK
}

pub(super) static SPATIAL_AUDIO_OBJECT_VTBL: SpatialAudioObjectVtbl = SpatialAudioObjectVtbl {
    query_interface: sao_qi,
    add_ref: sao_add_ref,
    release: sao_release,
    get_buffer: sao_get_buffer,
    set_end_of_stream: sao_set_end_of_stream,
    is_active: sao_is_active,
    get_audio_object_type: sao_get_audio_object_type,
    set_position: sao_set_position,
    set_volume: sao_set_volume,
};

pub(super) unsafe extern "win64" fn sao_qi(
    this: *mut c_void,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !riid.is_null() {
        let id = unsafe { *riid };
        if id == IID_IUNKNOWN
            || id == IID_ISPATIAL_AUDIO_OBJECT_BASE
            || id == IID_ISPATIAL_AUDIO_OBJECT
        {
            unsafe {
                *ppv = this;
                sao_add_ref(this);
            }
            return S_OK;
        }
    }
    unsafe { *ppv = ptr::null_mut() };
    E_NOINTERFACE
}

pub(super) unsafe extern "win64" fn sao_add_ref(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    obj.refs.fetch_add(1, Ordering::Relaxed) + 1
}

pub(super) unsafe extern "win64" fn sao_release(this: *mut c_void) -> u32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let prev = obj.refs.fetch_sub(1, Ordering::Release);
    if prev == 1 {
        std::sync::atomic::fence(Ordering::Acquire);
        let boxed = unsafe { Box::from_raw(this as *mut SpatialAudioObjectObj) };
        if let Some(stream) = boxed.stream.upgrade() {
            if let Ok(mut inner) = stream.inner.lock() {
                inner.objects.retain(|o| !Arc::ptr_eq(o, &boxed.data));
            }
        }
        drop(boxed);
    }
    prev - 1
}

pub(super) unsafe extern "win64" fn sao_get_buffer(
    this: *mut c_void,
    buffer: *mut *mut u8,
    buffer_length: *mut u32,
) -> i32 {
    if buffer.is_null() || buffer_length.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let Ok(mut d) = obj.data.lock() else {
        return E_POINTER;
    };
    d.written = true;
    unsafe {
        *buffer = d.samples.as_mut_ptr().cast::<u8>();
        *buffer_length = (d.samples.len() * std::mem::size_of::<f32>()) as u32;
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sao_set_end_of_stream(this: *mut c_void, frame_count: u32) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    if let Ok(mut d) = obj.data.lock() {
        d.active = false;
        d.end_of_stream = true;
        d.eos_frames = Some(frame_count);
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sao_is_active(this: *mut c_void, is_active: *mut i32) -> i32 {
    if is_active.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let active = obj.data.lock().map(|d| d.active).unwrap_or(false);
    unsafe { *is_active = if active { 1 } else { 0 } };
    S_OK
}

pub(super) unsafe extern "win64" fn sao_get_audio_object_type(
    this: *mut c_void,
    obj_type: *mut u32,
) -> i32 {
    if obj_type.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    let ty = obj.data.lock().map(|d| d.obj_type).unwrap_or(0);
    unsafe { *obj_type = ty };
    S_OK
}

pub(super) unsafe extern "win64" fn sao_set_position(this: *mut c_void, x: f32, y: f32, z: f32) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    if let Ok(mut d) = obj.data.lock() {
        d.position = [x, y, z];
    }
    S_OK
}

pub(super) unsafe extern "win64" fn sao_set_volume(this: *mut c_void, volume: f32) -> i32 {
    let obj = unsafe { &*(this as *const SpatialAudioObjectObj) };
    if let Ok(mut d) = obj.data.lock() {
        d.volume = volume;
    }
    S_OK
}

