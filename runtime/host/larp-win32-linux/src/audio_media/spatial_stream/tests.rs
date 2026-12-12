use super::*;

const FRAMES: u32 = 480;

struct Harness {
    stream: *mut c_void,
    state: Arc<SpatialAudioStreamState>,
}

impl Harness {
    fn new() -> Self {
        let clock_state = Arc::new(WasapiState {
            inner: Mutex::new(WasapiInner {
                stream: 0,
                sample_rate: 48_000,
                bytes_per_frame: 8,
                buffer_frames: FRAMES,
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
                stream: 0,
                frame_count: FRAMES,
                max_dynamic: 0,
                mix_buf: vec![0.0; FRAMES as usize * 2],
                objects: Vec::new(),
                declick: Declick::new(48_000),
                pause_when_drained: false,
            }),
            clock_state,
            running: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            pacer_spawned: AtomicBool::new(false),
            event_handle: AtomicIsize::new(0),
            period_ms: 10,
        });
        let stream = Box::into_raw(Box::new(SpatialAudioStreamObj {
            vtbl: &SPATIAL_AUDIO_STREAM_VTBL,
            refs: AtomicU32::new(1),
            state: Arc::clone(&state),
        }));
        Self {
            stream: stream.cast(),
            state,
        }
    }

    fn object(&self, obj_type: u32) -> *mut c_void {
        let mut obj = ptr::null_mut();
        assert_eq!(unsafe { sas_activate_spatial_audio_object(self.stream, obj_type, &mut obj) }, S_OK);
        assert!(!obj.is_null());
        obj
    }

    fn begin(&self) -> u32 {
        let (mut avail, mut frames) = (0u32, 0u32);
        assert_eq!(unsafe { sas_begin_updating_audio_objects(self.stream, &mut avail, &mut frames) }, S_OK);
        frames
    }

    fn end(&self) {
        assert_eq!(unsafe { sas_end_updating_audio_objects(self.stream) }, S_OK);
    }

    fn buffer<'a>(&self, obj: *mut c_void) -> &'a mut [f32] {
        let (mut p, mut bytes) = (ptr::null_mut::<u8>(), 0u32);
        assert_eq!(unsafe { sao_get_buffer(obj, &mut p, &mut bytes) }, S_OK);
        assert_eq!(bytes, FRAMES * 4, "GetBuffer reports bytes, one mono f32 per frame");
        unsafe { std::slice::from_raw_parts_mut(p.cast::<f32>(), (bytes / 4) as usize) }
    }

    fn mix(&self) -> Vec<f32> {
        self.state.inner.lock().unwrap().mix_buf.clone()
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        drop(unsafe { Box::from_raw(self.stream.cast::<SpatialAudioStreamObj>()) });
    }
}

#[test]
fn begin_reports_the_frame_count_the_mix_is_sized_for() {
    let h = Harness::new();
    assert_eq!(h.begin(), FRAMES);
    assert_eq!(h.mix().len(), FRAMES as usize * 2);
}

#[test]
fn front_beds_land_in_their_own_channel_at_unity() {
    let h = Harness::new();
    let (fl, fr) = (h.object(AUDIO_OBJECT_TYPE_FRONT_LEFT), h.object(AUDIO_OBJECT_TYPE_FRONT_RIGHT));
    h.begin();
    h.buffer(fl).fill(0.5);
    h.buffer(fr).fill(-0.25);
    h.end();
    for frame in h.mix().chunks_exact(2) {
        assert_eq!(frame, [0.5, -0.25]);
    }
}

#[test]
fn object_volume_scales_the_object_once() {
    let h = Harness::new();
    let fl = h.object(AUDIO_OBJECT_TYPE_FRONT_LEFT);
    assert_eq!(unsafe { sao_set_volume(fl, 0.5) }, S_OK);
    h.begin();
    h.buffer(fl).fill(0.8);
    h.end();
    assert!(h.mix().chunks_exact(2).all(|f| (f[0] - 0.4).abs() < 1e-6 && f[1] == 0.0));
}

#[test]
fn accumulating_writer_does_not_ramp_across_passes() {
    let h = Harness::new();
    let fl = h.object(AUDIO_OBJECT_TYPE_FRONT_LEFT);
    for pass in 0..64 {
        h.begin();
        for s in h.buffer(fl) {
            *s += 0.4;
        }
        h.end();
        assert!(h.mix().chunks_exact(2).all(|f| (f[0] - 0.4).abs() < 1e-6), "pass {pass} ramped");
    }
}

#[test]
fn short_write_leaves_silence_not_the_previous_pass() {
    let h = Harness::new();
    let fl = h.object(AUDIO_OBJECT_TYPE_FRONT_LEFT);
    h.begin();
    h.buffer(fl).fill(0.5);
    h.end();
    h.begin();
    h.buffer(fl)[..100].fill(0.25);
    h.end();
    let mix = h.mix();
    assert!(mix[..200].chunks_exact(2).all(|f| f[0] == 0.25));
    assert!(mix[200..].iter().all(|s| *s == 0.0));
}

#[test]
fn unwritten_object_is_silent_and_never_replays() {
    let h = Harness::new();
    let fl = h.object(AUDIO_OBJECT_TYPE_FRONT_LEFT);
    h.begin();
    h.buffer(fl).fill(0.5);
    h.end();
    h.begin();
    h.end();
    assert!(h.mix().iter().all(|s| *s == 0.0));
}

#[test]
fn out_of_range_and_non_finite_title_samples_never_reach_the_device() {
    let h = Harness::new();
    let (fl, fr) = (h.object(AUDIO_OBJECT_TYPE_FRONT_LEFT), h.object(AUDIO_OBJECT_TYPE_FRONT_RIGHT));
    h.begin();
    {
        let l = h.buffer(fl);
        l[0] = 40.0;
        l[1] = f32::NAN;
        l[2] = f32::NEG_INFINITY;
        l[3] = -7.5;
    }
    h.buffer(fr).fill(0.1);
    h.end();
    let mix = h.mix();
    assert!(mix.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    assert_eq!([mix[0], mix[2], mix[4], mix[6]], [1.0, 0.0, 0.0, -1.0]);
    assert_eq!([mix[1], mix[3], mix[5], mix[7]], [0.1, 0.1, 0.1, 0.1]);
}

#[test]
fn many_full_scale_surround_objects_stay_bounded() {
    let h = Harness::new();
    let types = [
        AUDIO_OBJECT_TYPE_FRONT_LEFT,
        AUDIO_OBJECT_TYPE_FRONT_RIGHT,
        AUDIO_OBJECT_TYPE_FRONT_CENTER,
        AUDIO_OBJECT_TYPE_LOW_FREQUENCY,
        AUDIO_OBJECT_TYPE_SIDE_LEFT,
        AUDIO_OBJECT_TYPE_SIDE_RIGHT,
        AUDIO_OBJECT_TYPE_BACK_LEFT,
        AUDIO_OBJECT_TYPE_BACK_RIGHT,
        AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT,
        AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT,
    ];
    let objects: Vec<_> = types.iter().map(|t| h.object(*t)).collect();
    h.begin();
    for o in &objects {
        for (i, s) in h.buffer(*o).iter_mut().enumerate() {
            *s = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    h.end();
    assert!(h.mix().iter().all(|s| s.is_finite() && s.abs() <= 1.0));
}

#[test]
fn end_of_stream_object_contributes_only_its_frames_and_is_dropped() {
    let h = Harness::new();
    let fl = h.object(AUDIO_OBJECT_TYPE_FRONT_LEFT);
    h.begin();
    h.buffer(fl).fill(0.5);
    assert_eq!(unsafe { sao_set_end_of_stream(fl, 120) }, S_OK);
    h.end();
    let mix = h.mix();
    assert!(mix[..240].chunks_exact(2).all(|f| f[0] == 0.5));
    assert!(mix[240..].iter().all(|s| *s == 0.0));
    assert!(h.state.inner.lock().unwrap().objects.is_empty());
}

#[test]
fn mix_is_cleared_at_the_start_of_every_pass() {
    let h = Harness::new();
    let fl = h.object(AUDIO_OBJECT_TYPE_FRONT_LEFT);
    h.begin();
    h.buffer(fl).fill(0.9);
    h.end();
    h.begin();
    assert!(h.mix().iter().all(|s| *s == 0.0));
}
