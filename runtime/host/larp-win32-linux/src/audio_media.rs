use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
const E_FAIL: i32 = 0x8000_4005u32 as i32;
const MF_E_UNSUPPORTED_BYTESTREAM_TYPE: i32 = 0xC00D_36C4u32 as i32;

const SDL_INIT_AUDIO: u32 = 0x0000_0010;
const SDL_AUDIO_S16: u32 = 0x8010;
const SDL_AUDIO_F32: u32 = 0x8120;
const SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK: u32 = 0xFFFF_FFFF;

const IID_IUNKNOWN: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
const IID_IMM_DEVICE_ENUMERATOR: [u8; 16] = [
    0xD2, 0x64, 0x56, 0xA9, 0x14, 0x96, 0x35, 0x4F, 0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6,
];
const IID_IAUDIO_CLIENT: [u8; 16] = [
    0x4C, 0xAD, 0xB9, 0x1C, 0xFA, 0xDB, 0x32, 0x4C, 0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2,
];
const IID_IAUDIO_CLIENT2: [u8; 16] = [
    0xCD, 0x78, 0x67, 0x72, 0x0A, 0xF6, 0xDA, 0x4E, 0x82, 0xDE, 0xE4, 0x76, 0x10, 0xCD, 0x78, 0xAA,
];
const IID_IAUDIO_CLIENT3: [u8; 16] = [
    0x07, 0xEE, 0xD4, 0x7E, 0x67, 0x8E, 0xD4, 0x4C, 0x8C, 0x1A, 0x2B, 0x7A, 0x59, 0x87, 0xAD, 0x42,
];
const IID_IAUDIO_RENDER_CLIENT: [u8; 16] = [
    0xFC, 0xAC, 0x94, 0xF2, 0x46, 0x31, 0x83, 0x44, 0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2,
];
const IID_IAUDIO_CLOCK: [u8; 16] = [
    0x4F, 0x31, 0x63, 0xCD, 0xBA, 0x3F, 0x1B, 0x4A, 0x81, 0x2C, 0xEF, 0x96, 0x35, 0x87, 0x28, 0xE7,
];
const IID_ISPATIAL_AUDIO_CLIENT: [u8; 16] = [
    0x66, 0xE0, 0xF8, 0xBB, 0xAA, 0xAA, 0xBE, 0x49, 0x9A, 0x4D, 0xFD, 0x2A, 0x85, 0x8E, 0xA2, 0x7F,
];
const IID_ISPATIAL_AUDIO_CLIENT2: [u8; 16] = [
    0x52, 0xE4, 0xAB, 0xCA, 0x6A, 0xA6, 0xEE, 0x4B, 0xA9, 0x3E, 0xE3, 0x20, 0x46, 0x3F, 0x6A, 0x53,
];
const IID_IAUDIO_FORMAT_ENUMERATOR: [u8; 16] = [
    0xD3, 0xA8, 0xBA, 0xDC, 0xC1, 0x82, 0x82, 0x43, 0xAB, 0x01, 0x43, 0xE2, 0x7D, 0x44, 0xD5, 0xA1,
];
const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE: [u8; 16] = [
    0x03, 0xF4, 0xAA, 0xFE, 0xD8, 0xC1, 0x0D, 0x45, 0xAA, 0x05, 0xE0, 0xCC, 0xEE, 0x75, 0x02, 0xA8,
];
const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM: [u8; 16] = [
    0x73, 0xF4, 0xB5, 0xBA, 0x23, 0xB4, 0x7B, 0x47, 0x85, 0xF5, 0xB5, 0xA3, 0x32, 0xA0, 0x41, 0x53,
];
const IID_ISPATIAL_AUDIO_OBJECT_BASE: [u8; 16] = [
    0xF2, 0xB8, 0xE0, 0xCC, 0x4D, 0x8D, 0xFB, 0x4E, 0xA8, 0xCF, 0x3D, 0x6E, 0xCF, 0x1C, 0x30, 0xE0,
];
const IID_ISPATIAL_AUDIO_OBJECT: [u8; 16] = [
    0x67, 0x89, 0xE2, 0xDD, 0x1B, 0x52, 0xE5, 0x46, 0x8F, 0x00, 0xBD, 0x6F, 0x2B, 0xC8, 0xAB, 0x1D,
];
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlAudioSpec {
    format: u32,
    channels: c_int,
    freq: c_int,
}

struct SdlAudioApi {
    init_subsystem: unsafe extern "C" fn(u32) -> bool,
    set_hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool,
    open_audio_device_stream:
        unsafe extern "C" fn(u32, *const SdlAudioSpec, *const c_void, *mut c_void) -> *mut c_void,
    put_audio_stream_data: unsafe extern "C" fn(*mut c_void, *const c_void, c_int) -> bool,
    get_audio_stream_queued: unsafe extern "C" fn(*mut c_void) -> c_int,
    clear_audio_stream: unsafe extern "C" fn(*mut c_void) -> bool,
    pause_audio_stream_device: unsafe extern "C" fn(*mut c_void) -> bool,
    resume_audio_stream_device: unsafe extern "C" fn(*mut c_void) -> bool,
    destroy_audio_stream: unsafe extern "C" fn(*mut c_void),
}

unsafe impl Send for SdlAudioApi {}
unsafe impl Sync for SdlAudioApi {}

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

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct WaveFormatExtensible {
    format: WaveFormatEx,
    valid_bits_per_sample: u16,
    dw_channel_mask: u32,
    sub_format: [u8; 16],
}

#[repr(C)]
struct MmDeviceEnumeratorVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    enum_audio_endpoints: unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32,
    get_default_audio_endpoint:
        unsafe extern "win64" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32,
    get_device: unsafe extern "win64" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32,
    register_endpoint_notification_callback:
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32,
    unregister_endpoint_notification_callback:
        unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32,
}

#[repr(C)]
struct MmDeviceEnumeratorObj {
    vtbl: *const MmDeviceEnumeratorVtbl,
    refs: AtomicU32,
}

#[repr(C)]
struct MmDeviceCollectionVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    item: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
}

#[repr(C)]
struct MmDeviceCollectionObj {
    vtbl: *const MmDeviceCollectionVtbl,
    refs: AtomicU32,
}

#[repr(C)]
struct MmDeviceVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    activate: unsafe extern "win64" fn(
        *mut c_void,
        *const [u8; 16],
        u32,
        *mut c_void,
        *mut *mut c_void,
    ) -> i32,
    open_property_store: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
    get_id: unsafe extern "win64" fn(*mut c_void, *mut *mut u16) -> i32,
    get_state: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
}

#[repr(C)]
struct MmDeviceObj {
    vtbl: *const MmDeviceVtbl,
    refs: AtomicU32,
}

#[repr(C)]
struct PropertyStoreVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_at: unsafe extern "win64" fn(*mut c_void, u32, *mut c_void) -> i32,
    get_value: unsafe extern "win64" fn(*mut c_void, *const c_void, *mut c_void) -> i32,
    set_value: unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32,
    commit: unsafe extern "win64" fn(*mut c_void) -> i32,
}

#[repr(C)]
struct PropertyStoreObj {
    vtbl: *const PropertyStoreVtbl,
    refs: AtomicU32,
}

struct WasapiInner {
    stream: usize,
    sample_rate: u32,
    bytes_per_frame: usize,
    buffer_frames: u32,
    staging: Vec<u8>,
}

struct WasapiState {
    inner: Mutex<WasapiInner>,
    running: AtomicBool,
    closed: AtomicBool,
    pacer_spawned: AtomicBool,
    event_handle: AtomicIsize,
    frames_written: AtomicU64,
}

#[repr(C)]
struct AudioClientVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    initialize: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        u32,
        i64,
        i64,
        *const WaveFormatEx,
        *const [u8; 16],
    ) -> i32,
    get_buffer_size: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_stream_latency: unsafe extern "win64" fn(*mut c_void, *mut i64) -> i32,
    get_current_padding: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    is_format_supported: unsafe extern "win64" fn(
        *mut c_void,
        u32,
        *const WaveFormatEx,
        *mut *mut WaveFormatEx,
    ) -> i32,
    get_mix_format: unsafe extern "win64" fn(*mut c_void, *mut *mut WaveFormatEx) -> i32,
    get_device_period: unsafe extern "win64" fn(*mut c_void, *mut i64, *mut i64) -> i32,
    start: unsafe extern "win64" fn(*mut c_void) -> i32,
    stop: unsafe extern "win64" fn(*mut c_void) -> i32,
    reset: unsafe extern "win64" fn(*mut c_void) -> i32,
    set_event_handle: unsafe extern "win64" fn(*mut c_void, isize) -> i32,
    get_service: unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    is_offload_capable: unsafe extern "win64" fn(*mut c_void, u32, *mut i32) -> i32,
    set_client_properties: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    get_buffer_size_limits:
        unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx, i32, *mut i64, *mut i64) -> i32,
    get_shared_mode_engine_period: unsafe extern "win64" fn(
        *mut c_void,
        *const WaveFormatEx,
        *mut u32,
        *mut u32,
        *mut u32,
        *mut u32,
    ) -> i32,
    get_current_shared_mode_engine_period:
        unsafe extern "win64" fn(*mut c_void, *mut *mut WaveFormatEx, *mut u32) -> i32,
    initialize_shared_audio_stream:
        unsafe extern "win64" fn(*mut c_void, u32, u32, *const WaveFormatEx, *const [u8; 16]) -> i32,
}

#[repr(C)]
struct AudioClientObj {
    vtbl: *const AudioClientVtbl,
    refs: AtomicU32,
    state: Arc<WasapiState>,
}

#[repr(C)]
struct AudioRenderClientVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_buffer: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut u8) -> i32,
    release_buffer: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
}

#[repr(C)]
struct AudioRenderClientObj {
    vtbl: *const AudioRenderClientVtbl,
    refs: AtomicU32,
    state: Arc<WasapiState>,
}

#[repr(C)]
struct AudioClockVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_frequency: unsafe extern "win64" fn(*mut c_void, *mut u64) -> i32,
    get_position: unsafe extern "win64" fn(*mut c_void, *mut u64, *mut u64) -> i32,
    get_characteristics: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
}

#[repr(C)]
struct AudioClockObj {
    vtbl: *const AudioClockVtbl,
    refs: AtomicU32,
    state: Arc<WasapiState>,
}

const AUDIO_OBJECT_TYPE_DYNAMIC: u32 = 1 << 0;
const AUDIO_OBJECT_TYPE_FRONT_LEFT: u32 = 1 << 1;
const AUDIO_OBJECT_TYPE_FRONT_RIGHT: u32 = 1 << 2;
const AUDIO_OBJECT_TYPE_FRONT_CENTER: u32 = 1 << 3;
const AUDIO_OBJECT_TYPE_LOW_FREQUENCY: u32 = 1 << 4;
const AUDIO_OBJECT_TYPE_SIDE_LEFT: u32 = 1 << 5;
const AUDIO_OBJECT_TYPE_SIDE_RIGHT: u32 = 1 << 6;
const AUDIO_OBJECT_TYPE_BACK_LEFT: u32 = 1 << 7;
const AUDIO_OBJECT_TYPE_BACK_RIGHT: u32 = 1 << 8;
const AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT: u32 = 1 << 9;
const AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT: u32 = 1 << 10;
const AUDIO_OBJECT_TYPE_TOP_BACK_LEFT: u32 = 1 << 11;
const AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT: u32 = 1 << 12;
const AUDIO_OBJECT_TYPE_BACK_CENTER: u32 = 1 << 17;
const VT_BLOB: u16 = 65;

#[repr(C)]
struct PropVariantBlob {
    vt: u16,
    reserved: [u16; 3],
    cb_size: u32,
    _pad: u32,
    p_data: *const u8,
}

#[repr(C)]
struct SpatialAudioObjectRenderStreamActivationParams {
    object_format: *const WaveFormatEx,
    static_object_type_mask: u32,
    min_dynamic_object_count: u32,
    max_dynamic_object_count: u32,
    category: u32,
    event_handle: isize,
    notify_object: *mut c_void,
}

#[repr(C)]
struct AudioFormatEnumeratorVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_format: unsafe extern "win64" fn(*mut c_void, u32, *mut *mut WaveFormatEx) -> i32,
}

#[repr(C)]
struct AudioFormatEnumeratorObj {
    vtbl: *const AudioFormatEnumeratorVtbl,
    refs: AtomicU32,
    format: WaveFormatEx,
}

#[repr(C)]
struct SpatialAudioClientVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_static_object_position:
        unsafe extern "win64" fn(*mut c_void, u32, *mut f32, *mut f32, *mut f32) -> i32,
    get_native_static_object_type_mask: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_max_dynamic_object_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_supported_audio_object_format_enumerator:
        unsafe extern "win64" fn(*mut c_void, *mut *mut c_void) -> i32,
    get_max_frame_count: unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx, *mut u32) -> i32,
    is_audio_object_format_supported: unsafe extern "win64" fn(*mut c_void, *const WaveFormatEx) -> i32,
    is_spatial_audio_stream_available:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *const c_void) -> i32,
    activate_spatial_audio_stream: unsafe extern "win64" fn(
        *mut c_void,
        *const c_void,
        *const [u8; 16],
        *mut *mut c_void,
    ) -> i32,
    is_offload_capable: unsafe extern "win64" fn(*mut c_void, u32, *mut i32) -> i32,
    get_max_frame_count_for_category:
        unsafe extern "win64" fn(*mut c_void, u32, i32, *const WaveFormatEx, *mut u32) -> i32,
}

#[repr(C)]
struct SpatialAudioClientObj {
    vtbl: *const SpatialAudioClientVtbl,
    refs: AtomicU32,
}

struct SpatialObjData {
    obj_type: u32,
    active: bool,
    end_of_stream: bool,
    eos_frames: Option<u32>,
    written: bool,
    volume: f32,
    position: [f32; 3],
    samples: Vec<f32>,
}

struct SpatialAudioStreamInner {
    stream: usize,
    frame_count: u32,
    max_dynamic: u32,
    mix_buf: Vec<f32>,
    objects: Vec<Arc<Mutex<SpatialObjData>>>,
    declick: Declick,
    pause_when_drained: bool,
}

struct SpatialAudioStreamState {
    inner: Mutex<SpatialAudioStreamInner>,
    clock_state: Arc<WasapiState>,
    running: AtomicBool,
    closed: AtomicBool,
    pacer_spawned: AtomicBool,
    event_handle: AtomicIsize,
    period_ms: u64,
}

#[repr(C)]
struct SpatialAudioStreamVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_available_dynamic_object_count: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    get_service: unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    start: unsafe extern "win64" fn(*mut c_void) -> i32,
    stop: unsafe extern "win64" fn(*mut c_void) -> i32,
    reset: unsafe extern "win64" fn(*mut c_void) -> i32,
    begin_updating_audio_objects:
        unsafe extern "win64" fn(*mut c_void, *mut u32, *mut u32) -> i32,
    end_updating_audio_objects: unsafe extern "win64" fn(*mut c_void) -> i32,
    activate_spatial_audio_object:
        unsafe extern "win64" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
}

#[repr(C)]
struct SpatialAudioStreamObj {
    vtbl: *const SpatialAudioStreamVtbl,
    refs: AtomicU32,
    state: Arc<SpatialAudioStreamState>,
}

#[repr(C)]
struct SpatialAudioObjectVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    get_buffer: unsafe extern "win64" fn(*mut c_void, *mut *mut u8, *mut u32) -> i32,
    set_end_of_stream: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
    is_active: unsafe extern "win64" fn(*mut c_void, *mut i32) -> i32,
    get_audio_object_type: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
    set_position: unsafe extern "win64" fn(*mut c_void, f32, f32, f32) -> i32,
    set_volume: unsafe extern "win64" fn(*mut c_void, f32) -> i32,
}

#[repr(C)]
struct SpatialAudioObjectObj {
    vtbl: *const SpatialAudioObjectVtbl,
    refs: AtomicU32,
    data: Arc<Mutex<SpatialObjData>>,
    stream: std::sync::Weak<SpatialAudioStreamState>,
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
struct XAudio2VoiceDetails {
    creation_flags: u32,
    active_flags: u32,
    input_channels: u32,
    input_sample_rate: u32,
}

const XAUDIO2_END_OF_STREAM: u32 = 0x0040;
const XAUDIO2_QUANTUM_US: u64 = 5_333;
const XAUDIO2_MAX_CATCHUP_QUANTA: u32 = 4;

#[repr(C)]
struct XAudio2EngineCallbackVtbl {
    on_processing_pass_start: unsafe extern "win64" fn(*mut c_void),
    on_processing_pass_end: unsafe extern "win64" fn(*mut c_void),
    #[allow(dead_code)]
    on_critical_error: unsafe extern "win64" fn(*mut c_void, i32),
}

#[repr(C)]
struct XAudio2VoiceCallbackVtbl {
    on_voice_processing_pass_start: unsafe extern "win64" fn(*mut c_void, u32),
    on_voice_processing_pass_end: unsafe extern "win64" fn(*mut c_void),
    on_stream_end: unsafe extern "win64" fn(*mut c_void),
    on_buffer_start: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    on_buffer_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    #[allow(dead_code)]
    on_loop_end: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    #[allow(dead_code)]
    on_voice_error: unsafe extern "win64" fn(*mut c_void, *mut c_void, i32),
}

struct QueuedVoiceBuffer {
    context: usize,
    remaining_frames: u64,
    started: bool,
    end_of_stream: bool,
}

struct XAudio2SourceVoiceState {
    channels: u32,
    sample_rate: u32,
    bits_per_sample: u16,
    stream: usize,
    callback: AtomicUsize,
    started: AtomicBool,
    destroyed: AtomicBool,
    samples_played: AtomicU64,
    queued_buffers: Mutex<VecDeque<QueuedVoiceBuffer>>,
    callback_lock: Mutex<()>,
    engine: Arc<XAudio2EngineState>,
}

struct XAudio2EngineState {
    running: AtomicBool,
    closed: AtomicBool,
    thread_spawned: AtomicBool,
    engine_tid: AtomicU64,
    engine_cb_lock: Mutex<()>,
    engine_callbacks: Mutex<Vec<usize>>,
    source_voices: Mutex<Vec<Arc<XAudio2SourceVoiceState>>>,
    thread_handle: Mutex<Option<JoinHandle<()>>>,
}

#[repr(C)]
struct XAudio2Vtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    register_for_callbacks: unsafe extern "win64" fn(*mut c_void, *mut c_void) -> i32,
    unregister_for_callbacks: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    create_mastering_voice: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        *const u16,
        *const c_void,
        u32,
    ) -> i32,
    create_submix_voice: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        u32,
        u32,
        u32,
        u32,
        *const c_void,
        *const c_void,
    ) -> i32,
    create_source_voice: unsafe extern "win64" fn(
        *mut c_void,
        *mut *mut c_void,
        *const WaveFormatEx,
        u32,
        f32,
        *mut c_void,
        *const c_void,
        *const c_void,
    ) -> i32,
    start_engine: unsafe extern "win64" fn(*mut c_void) -> i32,
    stop_engine: unsafe extern "win64" fn(*mut c_void),
    commit_changes: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
    get_performance_data: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    set_debug_configuration: unsafe extern "win64" fn(*mut c_void, *const c_void, *mut c_void),
}

#[repr(C)]
struct XAudio2Obj {
    vtbl: *const XAudio2Vtbl,
    refs: AtomicU32,
    state: Arc<XAudio2EngineState>,
}

#[repr(C)]
struct XAudio2MasteringVtbl {
    get_voice_details: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceDetails),
    set_output_voices: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    set_effect_chain: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    enable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    disable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    get_effect_state: unsafe extern "win64" fn(*mut c_void, u32, *mut i32),
    set_effect_parameters:
        unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32, u32) -> i32,
    get_effect_parameters: unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, u32) -> i32,
    set_filter_parameters: unsafe extern "win64" fn(*mut c_void, *const c_void, u32) -> i32,
    get_filter_parameters: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    set_output_filter_parameters:
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void, u32) -> i32,
    get_output_filter_parameters: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void),
    set_volume: unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32,
    get_volume: unsafe extern "win64" fn(*mut c_void, *mut f32),
    set_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *const f32, u32) -> i32,
    get_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *mut f32),
    set_output_matrix:
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *const f32, u32) -> i32,
    get_output_matrix: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *mut f32),
    destroy_voice: unsafe extern "win64" fn(*mut c_void),
    get_channel_mask: unsafe extern "win64" fn(*mut c_void, *mut u32) -> i32,
}

#[repr(C)]
struct XAudio2MasteringVoiceObj {
    vtbl: *const XAudio2MasteringVtbl,
    channels: u32,
    sample_rate: u32,
    volume: Mutex<f32>,
}

#[repr(C)]
struct XAudio2SourceVtbl {
    get_voice_details: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceDetails),
    set_output_voices: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    set_effect_chain: unsafe extern "win64" fn(*mut c_void, *const c_void) -> i32,
    enable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    disable_effect: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    get_effect_state: unsafe extern "win64" fn(*mut c_void, u32, *mut i32),
    set_effect_parameters:
        unsafe extern "win64" fn(*mut c_void, u32, *const c_void, u32, u32) -> i32,
    get_effect_parameters: unsafe extern "win64" fn(*mut c_void, u32, *mut c_void, u32) -> i32,
    set_filter_parameters: unsafe extern "win64" fn(*mut c_void, *const c_void, u32) -> i32,
    get_filter_parameters: unsafe extern "win64" fn(*mut c_void, *mut c_void),
    set_output_filter_parameters:
        unsafe extern "win64" fn(*mut c_void, *mut c_void, *const c_void, u32) -> i32,
    get_output_filter_parameters: unsafe extern "win64" fn(*mut c_void, *mut c_void, *mut c_void),
    set_volume: unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32,
    get_volume: unsafe extern "win64" fn(*mut c_void, *mut f32),
    set_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *const f32, u32) -> i32,
    get_channel_volumes: unsafe extern "win64" fn(*mut c_void, u32, *mut f32),
    set_output_matrix:
        unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *const f32, u32) -> i32,
    get_output_matrix: unsafe extern "win64" fn(*mut c_void, *mut c_void, u32, u32, *mut f32),
    destroy_voice: unsafe extern "win64" fn(*mut c_void),
    start: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    stop: unsafe extern "win64" fn(*mut c_void, u32, u32) -> i32,
    submit_source_buffer:
        unsafe extern "win64" fn(*mut c_void, *const XAudio2Buffer, *const c_void) -> i32,
    flush_source_buffers: unsafe extern "win64" fn(*mut c_void) -> i32,
    discontinuity: unsafe extern "win64" fn(*mut c_void) -> i32,
    exit_loop: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
    get_state: unsafe extern "win64" fn(*mut c_void, *mut XAudio2VoiceState, u32),
    set_frequency_ratio: unsafe extern "win64" fn(*mut c_void, f32, u32) -> i32,
    get_frequency_ratio: unsafe extern "win64" fn(*mut c_void, *mut f32),
    set_source_sample_rate: unsafe extern "win64" fn(*mut c_void, u32) -> i32,
}

#[repr(C)]
struct XAudio2SourceVoiceObj {
    vtbl: *const XAudio2SourceVtbl,
    state: Arc<XAudio2SourceVoiceState>,
    volume: Mutex<f32>,
    freq_ratio: Mutex<f32>,
}

#[repr(C)]
struct MfStubVtbl {
    query_interface:
        unsafe extern "win64" fn(*mut c_void, *const [u8; 16], *mut *mut c_void) -> i32,
    add_ref: unsafe extern "win64" fn(*mut c_void) -> u32,
    release: unsafe extern "win64" fn(*mut c_void) -> u32,
    slots: [unsafe extern "win64" fn(*mut c_void) -> i32; 32],
}

#[repr(C)]
struct MfStubObj {
    vtbl: *const MfStubVtbl,
    refs: AtomicU32,
}

pub fn resolve(dll: &str, symbol: &larp_pe::ImportSymbol) -> Option<usize> {
    let stem = dll.strip_suffix(".dll").unwrap_or(dll);
    match stem {
        "xaudio2_9" => match symbol {
            larp_pe::ImportSymbol::Ordinal(1) => Some(xaudio2_create as *const () as usize),
            larp_pe::ImportSymbol::Name { name, .. } if name == "XAudio2Create" => {
                Some(xaudio2_create as *const () as usize)
            }
            _ => None,
        },
        "mfplat" => match symbol {
            larp_pe::ImportSymbol::Name { name, .. } => match name.as_str() {
                "MFStartup" => Some(mf_startup as *const () as usize),
                "MFShutdown" => Some(mf_shutdown as *const () as usize),
                "MFGetSystemTime" => Some(mf_get_system_time as *const () as usize),
                "MFCreateAttributes" => Some(mf_create_attributes as *const () as usize),
                "MFCreateMediaType" => Some(mf_create_media_type as *const () as usize),
                "MFCreateSourceResolver" => Some(mf_create_source_resolver as *const () as usize),
                _ => None,
            },
            _ => None,
        },
        "mfreadwrite" => match symbol {
            larp_pe::ImportSymbol::Name { name, .. }
                if name == "MFCreateSourceReaderFromMediaSource" =>
            {
                Some(mf_create_source_reader_from_media_source as *const () as usize)
            }
            _ => None,
        },
        _ => None,
    }
}

mod pacing;
mod sdl;
mod mmdevice;
mod wasapi;
mod spatial_client;
mod spatial_stream;
mod xaudio2;
mod mf;

use pacing::*;
use sdl::*;
use mmdevice::*;
use wasapi::*;
use spatial_client::*;
use spatial_stream::*;
use xaudio2::*;
use mf::*;
pub use mmdevice::create_mm_device_enumerator;
