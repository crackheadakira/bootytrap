use super::*;

#[test]
fn spatial_audio_com_lifecycle_and_pacer() {
    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    struct PropVariantBlob {
        vt: u16,
        reserved: [u16; 3],
        cb_size: u32,
        _pad: u32,
        p_data: *const u8,
    }

    #[repr(C)]
    struct SpatialActivationParams {
        object_format: *const WaveFormatEx,
        static_object_type_mask: u32,
        min_dynamic_object_count: u32,
        max_dynamic_object_count: u32,
        category: u32,
        event_handle: isize,
        notify_object: *mut c_void,
    }

    unsafe fn vtbl_fn<F: Copy>(obj: *mut c_void, slot: usize) -> F {
        let vtbl = unsafe { *(obj as *const *const usize) };
        let fn_ptr = unsafe { *vtbl.add(slot) };
        unsafe { std::mem::transmute_copy(&fn_ptr) }
    }

    const S_OK: i32 = 0;
    const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
    const IID_IMM_DEVICE_ENUMERATOR: [u8; 16] = [
        0xD2, 0x64, 0x56, 0xA9, 0x14, 0x96, 0x35, 0x4F, 0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17,
        0xE6,
    ];
    const IID_ISPATIAL_AUDIO_CLIENT: [u8; 16] = [
        0x66, 0xE0, 0xF8, 0xBB, 0xAA, 0xAA, 0xBE, 0x49, 0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2,
        0x7F,
    ];
    const IID_ISPATIAL_AUDIO_CLIENT2: [u8; 16] = [
        0x52, 0xE4, 0xAB, 0xCA, 0x6A, 0xA6, 0xEE, 0x4B, 0xA9, 0x3E, 0xE3, 0x20, 0x46, 0x3F, 0x6A,
        0x53,
    ];
    const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM: [u8; 16] = [
        0x73, 0xF4, 0xB5, 0xBA, 0x23, 0xB4, 0x7B, 0x47, 0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41,
        0x53,
    ];
    const IID_IAUDIO_CLOCK: [u8; 16] = [
        0x4F, 0x31, 0x63, 0xCD, 0xBA, 0x3F, 0x1B, 0x4A, 0x81, 0x2C, 0xEF, 0x96, 0x35, 0x87, 0x28,
        0xE7,
    ];

    type QiFn = unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32;
    type ReleaseFn = unsafe extern "win64" fn(*mut c_void) -> u32;
    type GetDefaultEndpointFn =
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32;
    type ActivateFn = unsafe extern "win64" fn(
        *mut c_void,
        *const [u8; 16],
        u32,
        *mut c_void,
        *mut *mut c_void,
    ) -> i32;
    type GetMaskOrCountFn = unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32;
    type GetEnumFn = unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32;
    type GetFormatFn = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut WaveFormatEx) -> i32;
    type GetMaxFrameCountFn =
        unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx, *mut u32) -> i32;
    type IsFormatSupportedFn = unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx) -> i32;
    type ActivateStreamFn = unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const [u8; 16],
        *mut *mut c_void,
    ) -> i32;
    type IsOffloadFn = unsafe extern "win64" fn(*mut c_void, u32, *mut i32) -> i32;
    type SimpleFn = unsafe extern "win64" fn(*mut c_void) -> i32;
    type BeginUpdateFn = unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32;
    type ActivateObjFn = unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type GetBufferFn = unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> i32;
    type SetEosFn = unsafe extern "win64" fn(*mut c_void, u32) -> i32;
    type IsActiveFn = unsafe extern "win64" fn(*mut c_void, *mut i32) -> i32;
    type SetPosFn = unsafe extern "win64" fn(*mut c_void, f32, f32, f32) -> i32;
    type SetVolFn = unsafe extern "win64" fn(*mut c_void, f32) -> i32;
    type GetPosFn = unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> i32;

    unsafe {
        let mut mm_enum: *mut c_void = null_mut();
        assert_eq!(
            larp_win32_linux::audio_media::create_mm_device_enumerator(
                &IID_IMM_DEVICE_ENUMERATOR,
                &mut mm_enum,
            ),
            S_OK
        );
        assert!(!mm_enum.is_null());

        let mut mm_dev: *mut c_void = null_mut();
        let get_default: GetDefaultEndpointFn = vtbl_fn(mm_enum, 4);
        assert_eq!(get_default(mm_enum, 0, 0, &mut mm_dev), S_OK);
        assert!(!mm_dev.is_null());

        let mut sac: *mut c_void = null_mut();
        let activate: ActivateFn = vtbl_fn(mm_dev, 3);
        assert_eq!(
            activate(mm_dev, &IID_ISPATIAL_AUDIO_CLIENT, 1, null_mut(), &mut sac),
            S_OK
        );
        assert!(!sac.is_null());

        let mut sac2: *mut c_void = null_mut();
        let sac_qi: QiFn = vtbl_fn(sac, 0);
        assert_eq!(sac_qi(sac, &IID_ISPATIAL_AUDIO_CLIENT2, &mut sac2), S_OK);
        assert_eq!(sac2, sac);
        let mut offload = -1i32;
        let is_offload: IsOffloadFn = vtbl_fn(sac2, 11);
        assert_eq!(is_offload(sac2, 0, &mut offload), S_OK);
        assert_eq!(offload, 0);
        let sac_rel: ReleaseFn = vtbl_fn(sac, 2);
        assert_eq!(sac_rel(sac2), 1);

        let mut static_mask = 0u32;
        let get_mask: GetMaskOrCountFn = vtbl_fn(sac, 4);
        assert_eq!(get_mask(sac, &mut static_mask), S_OK);
        assert_eq!(static_mask, 0x6);

        let mut max_dyn = 0u32;
        let get_max_dyn: GetMaskOrCountFn = vtbl_fn(sac, 5);
        assert_eq!(get_max_dyn(sac, &mut max_dyn), S_OK);
        assert_eq!(max_dyn, 128);

        let mut fmt_enum: *mut c_void = null_mut();
        let get_enum: GetEnumFn = vtbl_fn(sac, 6);
        assert_eq!(get_enum(sac, &mut fmt_enum), S_OK);
        assert!(!fmt_enum.is_null());

        let mut fmt_count = 0u32;
        let get_count: GetMaskOrCountFn = vtbl_fn(fmt_enum, 3);
        assert_eq!(get_count(fmt_enum, &mut fmt_count), S_OK);
        assert_eq!(fmt_count, 1);

        let mut fmt_ptr: *mut WaveFormatEx = null_mut();
        let get_fmt: GetFormatFn = vtbl_fn(fmt_enum, 4);
        assert_eq!(get_fmt(fmt_enum, 1, &mut fmt_ptr), E_INVALIDARG);
        assert_eq!(get_fmt(fmt_enum, 0, &mut fmt_ptr), S_OK);
        assert!(!fmt_ptr.is_null());
        let fmt = std::ptr::read_unaligned(fmt_ptr);
        assert_eq!({ fmt.w_format_tag }, 3);
        assert_eq!({ fmt.n_channels }, 1);
        assert_eq!({ fmt.n_samples_per_sec }, 48_000);
        assert_eq!({ fmt.n_avg_bytes_per_sec }, 192_000);
        assert_eq!({ fmt.n_block_align }, 4);
        assert_eq!({ fmt.w_bits_per_sample }, 32);

        let mut max_frames = 0u32;
        let get_max_frames: GetMaxFrameCountFn = vtbl_fn(sac, 7);
        assert_eq!(get_max_frames(sac, fmt_ptr, &mut max_frames), S_OK);
        assert_eq!(max_frames, 480);

        let is_supported: IsFormatSupportedFn = vtbl_fn(sac, 8);
        assert_eq!(is_supported(sac, fmt_ptr), S_OK);

        let ev = CreateEventW(null(), 0, 0, null());
        assert_ne!(ev, 0);

        let params = SpatialActivationParams {
            object_format: fmt_ptr,
            static_object_type_mask: 0x6,
            min_dynamic_object_count: 0,
            max_dynamic_object_count: 16,
            category: 11,
            event_handle: ev as isize,
            notify_object: null_mut(),
        };
        let pv = PropVariantBlob {
            vt: 65,
            reserved: [0; 3],
            cb_size: size_of::<SpatialActivationParams>() as u32,
            _pad: 0,
            p_data: (&params as *const SpatialActivationParams).cast(),
        };

        let mut stream: *mut c_void = null_mut();
        let activate_stream: ActivateStreamFn = vtbl_fn(sac, 10);
        assert_eq!(
            activate_stream(
                sac,
                (&pv as *const PropVariantBlob).cast(),
                &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
                &mut stream,
            ),
            S_OK
        );
        assert!(!stream.is_null());

        let start: SimpleFn = vtbl_fn(stream, 5);
        assert_eq!(start(stream), S_OK);
        assert_eq!(WaitForSingleObject(ev, 1_000), WAIT_OBJECT_0);

        let mut avail_dyn = 0u32;
        let mut frames_per_buf = 0u32;
        let begin_update: BeginUpdateFn = vtbl_fn(stream, 8);
        assert_eq!(begin_update(stream, &mut avail_dyn, &mut frames_per_buf), S_OK);
        assert_eq!(avail_dyn, 16);
        assert_eq!(frames_per_buf, 480);

        let activate_obj: ActivateObjFn = vtbl_fn(stream, 10);
        let mut obj_fl: *mut c_void = null_mut();
        let mut obj_dyn: *mut c_void = null_mut();
        assert_eq!(activate_obj(stream, 1 << 1, &mut obj_fl), S_OK);
        assert_eq!(activate_obj(stream, 1 << 0, &mut obj_dyn), S_OK);

        let get_buf: GetBufferFn = vtbl_fn(obj_fl, 3);
        let mut buf_fl: *mut u8 = null_mut();
        let mut len_fl = 0u32;
        assert_eq!(get_buf(obj_fl, &mut buf_fl, &mut len_fl), S_OK);
        assert!(!buf_fl.is_null());
        assert_eq!(len_fl, 480 * 4);
        std::slice::from_raw_parts_mut(buf_fl.cast::<f32>(), 480).fill(0.25);

        let mut buf_dyn: *mut u8 = null_mut();
        let mut len_dyn = 0u32;
        assert_eq!(get_buf(obj_dyn, &mut buf_dyn, &mut len_dyn), S_OK);
        assert_eq!(len_dyn, 480 * 4);
        std::slice::from_raw_parts_mut(buf_dyn.cast::<f32>(), 480).fill(0.5);

        let set_pos: SetPosFn = vtbl_fn(obj_dyn, 7);
        let set_vol: SetVolFn = vtbl_fn(obj_dyn, 8);
        assert_eq!(set_pos(obj_dyn, 1.0, 0.0, -1.0), S_OK);
        assert_eq!(set_vol(obj_dyn, 0.75), S_OK);

        let is_active: IsActiveFn = vtbl_fn(obj_dyn, 5);
        let mut active = 0i32;
        assert_eq!(is_active(obj_dyn, &mut active), S_OK);
        assert_eq!(active, 1);

        let get_avail: GetMaskOrCountFn = vtbl_fn(stream, 3);
        assert_eq!(get_avail(stream, &mut avail_dyn), S_OK);
        assert_eq!(avail_dyn, 15);

        let set_eos: SetEosFn = vtbl_fn(obj_dyn, 4);
        assert_eq!(set_eos(obj_dyn, 480), S_OK);
        assert_eq!(is_active(obj_dyn, &mut active), S_OK);
        assert_eq!(active, 0);

        let end_update: SimpleFn = vtbl_fn(stream, 9);
        assert_eq!(end_update(stream), S_OK);
        assert_eq!(get_avail(stream, &mut avail_dyn), S_OK);
        assert_eq!(avail_dyn, 16);

        let get_service: QiFn = vtbl_fn(stream, 4);
        let mut clk: *mut c_void = null_mut();
        assert_eq!(get_service(stream, &IID_IAUDIO_CLOCK, &mut clk), S_OK);
        let get_pos: GetPosFn = vtbl_fn(clk, 4);
        let mut pos = 0u64;
        assert_eq!(get_pos(clk, &mut pos, null_mut()), S_OK);
        assert_eq!(pos, 480);
        let clk_rel: ReleaseFn = vtbl_fn(clk, 2);
        assert_eq!(clk_rel(clk), 0);

        let stop: SimpleFn = vtbl_fn(stream, 6);
        assert_eq!(stop(stream), S_OK);

        let obj_rel: ReleaseFn = vtbl_fn(obj_fl, 2);
        assert_eq!(obj_rel(obj_dyn), 0);
        assert_eq!(obj_rel(obj_fl), 0);
        let stream_rel: ReleaseFn = vtbl_fn(stream, 2);
        assert_eq!(stream_rel(stream), 0);
        let fmt_rel: ReleaseFn = vtbl_fn(fmt_enum, 2);
        assert_eq!(fmt_rel(fmt_enum), 0);
        assert_eq!(sac_rel(sac), 0);
        let dev_rel: ReleaseFn = vtbl_fn(mm_dev, 2);
        assert_eq!(dev_rel(mm_dev), 0);
        let enum_rel: ReleaseFn = vtbl_fn(mm_enum, 2);
        assert_eq!(enum_rel(mm_enum), 0);
        assert_eq!(CloseHandle(ev), 1);
    }
}

#[test]
fn xaudio2_multi_quantum_pacing() {
    #[repr(C, packed)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }
    #[repr(C)]
    struct XAudio2Buffer {
        flags: u32,
        audio_bytes: u32,
        p_audio_data: *const u8,
        play_begin: u32,
        play_length: u32,
        loop_begin: u32,
        loop_length: u32,
        loop_count: u32,
        p_context: *mut c_void,
    }
    #[repr(C)]
    struct XAudio2VoiceState {
        p_current_buffer_context: *mut c_void,
        buffers_queued: u32,
        samples_played: u64,
    }
    #[repr(C)]
    struct VoiceCbVtbl {
        on_pass_start: unsafe extern "win64" fn(*mut c_void, u32),
        on_pass_end: unsafe extern "win64" fn(*mut c_void),
        on_stream_end: unsafe extern "win64" fn(*mut c_void),
        on_buffer_start: unsafe extern "win64" fn(*mut c_void, *mut c_void),
        on_buffer_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
        on_loop_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
        on_voice_error: unsafe extern "win64" fn(*mut c_void, *mut c_void, i32),
    }
    #[repr(C)]
    struct VoiceCb {
        vtbl: *const VoiceCbVtbl,
        starts: AtomicU32,
        ends: AtomicU32,
    }

    unsafe extern "win64" fn noop_u32(_: *mut c_void, _: u32) {}
    unsafe extern "win64" fn noop0(_: *mut c_void) {}
    unsafe extern "win64" fn noop_err(_: *mut c_void, _: *mut c_void, _: i32) {}
    unsafe extern "win64" fn on_start(this: *mut c_void, _: *mut c_void) {
        unsafe { &*(this as *const VoiceCb) }.starts.fetch_add(1, Ordering::AcqRel);
    }
    unsafe extern "win64" fn on_end(this: *mut c_void, _: *mut c_void) {
        unsafe { &*(this as *const VoiceCb) }.ends.fetch_add(1, Ordering::AcqRel);
    }
    static CB_VTBL: VoiceCbVtbl = VoiceCbVtbl {
        on_pass_start: noop_u32,
        on_pass_end: noop0,
        on_stream_end: noop0,
        on_buffer_start: on_start,
        on_buffer_end: on_end,
        on_loop_end: on_start,
        on_voice_error: noop_err,
    };

    type XAudio2CreateFn = unsafe extern "win64" fn(*mut *mut c_void, u32, u32) -> i32;
    let create_xa2: XAudio2CreateFn = unsafe {
        std::mem::transmute(
            larp_win32_linux::audio_media::resolve(
                "xaudio2_9.dll",
                &larp_pe::ImportSymbol::Name {
                    hint: 0,
                    name: "XAudio2Create".to_owned(),
                },
            )
            .unwrap(),
        )
    };
    let mut xa2: *mut c_void = null_mut();
    assert_eq!(unsafe { create_xa2(&mut xa2, 0, 0) }, 0);
    assert!(!xa2.is_null());

    let xa2_vtbl = unsafe { *(xa2 as *const *const *const c_void) };
    let create_src: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        *const WaveFormatEx,
        u32,
        f32,
        *mut c_void,
        *const c_void,
        *const c_void,
    ) -> i32 = unsafe { std::mem::transmute(*xa2_vtbl.add(7)) };
    let release_xa2: unsafe extern "win64" fn(*mut c_void) -> u32 =
        unsafe { std::mem::transmute(*xa2_vtbl.add(2)) };

    let fmt = WaveFormatEx {
        w_format_tag: 1,
        n_channels: 2,
        n_samples_per_sec: 48_000,
        n_avg_bytes_per_sec: 48_000 * 4,
        n_block_align: 4,
        w_bits_per_sample: 16,
        cb_size: 0,
    };
    let cb = Box::new(VoiceCb {
        vtbl: &CB_VTBL,
        starts: AtomicU32::new(0),
        ends: AtomicU32::new(0),
    });
    let cb_ptr = (&*cb as *const VoiceCb) as *mut c_void;
    let mut voice: *mut c_void = null_mut();
    assert_eq!(
        unsafe { create_src(xa2, &mut voice, &fmt, 0, 2.0, cb_ptr, null(), null()) },
        0
    );
    assert!(!voice.is_null());

    let v_vtbl = unsafe { *(voice as *const *const *const c_void) };
    let sv_destroy: unsafe extern "win64" fn(*mut c_void) =
        unsafe { std::mem::transmute(*v_vtbl.add(18)) };
    let sv_start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32 =
        unsafe { std::mem::transmute(*v_vtbl.add(19)) };
    let sv_submit: unsafe extern "win64" fn(*mut c_void, *const XAudio2Buffer, *const c_void) -> i32 =
        unsafe { std::mem::transmute(*v_vtbl.add(21)) };
    let sv_get_state: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceState, u32) =
        unsafe { std::mem::transmute(*v_vtbl.add(25)) };

    let frames = 2048usize;
    let pcm = vec![0u8; frames * 4];
    let buf = XAudio2Buffer {
        flags: 0,
        audio_bytes: pcm.len() as u32,
        p_audio_data: pcm.as_ptr(),
        play_begin: 0,
        play_length: 0,
        loop_begin: 0,
        loop_length: 0,
        loop_count: 0,
        p_context: 0x1234usize as *mut c_void,
    };
    assert_eq!(unsafe { sv_submit(voice, &buf, null()) }, 0);
    assert_eq!(unsafe { sv_start(voice, 0, 0) }, 0);

    std::thread::sleep(std::time::Duration::from_millis(8));
    assert_eq!(cb.starts.load(Ordering::Acquire), 1);
    assert_eq!(cb.ends.load(Ordering::Acquire), 0);

    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
    while cb.ends.load(Ordering::Acquire) == 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let mut st = XAudio2VoiceState {
        p_current_buffer_context: null_mut(),
        buffers_queued: 99,
        samples_played: 0,
    };
    unsafe { sv_get_state(voice, &mut st, 0) };
    assert_eq!(cb.starts.load(Ordering::Acquire), 1);
    assert_eq!(cb.ends.load(Ordering::Acquire), 1);
    assert_eq!(st.samples_played, frames as u64);
    assert_eq!(st.buffers_queued, 0);

    unsafe {
        sv_destroy(voice);
        release_xa2(xa2);
    }
    drop(cb);
}
