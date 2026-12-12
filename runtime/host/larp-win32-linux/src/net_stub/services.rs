use super::*;

pub(super) unsafe extern "win64" fn winhttp_open(
    _agent: *const u16,
    _access_type: u32,
    _proxy: *const u16,
    _proxy_bypass: *const u16,
    _flags: u32,
) -> *mut c_void {
    0x0000_5101usize as *mut c_void
}

pub(super) unsafe extern "win64" fn winhttp_close_handle(_handle: *mut c_void) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn winhttp_connect(
    _session: *mut c_void,
    _server: *const u16,
    _port: u16,
    _reserved: u32,
) -> *mut c_void {
    larp_loader::linux::teb::set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    ptr::null_mut()
}

pub(super) unsafe extern "win64" fn winhttp_open_request(
    _connect: *mut c_void,
    _verb: *const u16,
    _object: *const u16,
    _version: *const u16,
    _referrer: *const u16,
    _accept_types: *const *const u16,
    _flags: u32,
) -> *mut c_void {
    larp_loader::linux::teb::set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    ptr::null_mut()
}

pub(super) unsafe extern "win64" fn winhttp_set_option(
    _handle: *mut c_void,
    _option: u32,
    _buffer: *const c_void,
    _len: u32,
) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn winhttp_set_timeouts(
    _handle: *mut c_void,
    _resolve: i32,
    _connect: i32,
    _send: i32,
    _receive: i32,
) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn winhttp_set_status_callback(
    _handle: *mut c_void,
    _cb: *mut c_void,
    _flags: u32,
    _reserved: usize,
) -> *mut c_void {
    ptr::null_mut()
}

pub(super) unsafe extern "win64" fn winhttp_fail_bool() -> i32 {
    larp_loader::linux::teb::set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
    0
}

pub(super) unsafe extern "win64" fn bcrypt_open_algorithm_provider(
    ph_alg: *mut *mut c_void,
    _alg_id: *const u16,
    _impl: *const u16,
    _flags: u32,
) -> i32 {
    if !ph_alg.is_null() {
        unsafe { *ph_alg = 0x0000_6101usize as *mut c_void };
    }
    0
}

pub(super) unsafe extern "win64" fn bcrypt_close_algorithm_provider(_h_alg: *mut c_void, _flags: u32) -> i32 {
    0
}

pub(super) unsafe extern "win64" fn bcrypt_gen_random(
    _h_alg: *mut c_void,
    pb_buf: *mut u8,
    cb_buf: u32,
    _flags: u32,
) -> i32 {
    if pb_buf.is_null() || cb_buf == 0 {
        return 0;
    }
    let mut done = 0usize;
    let total = cb_buf as usize;
    while done < total {
        let n = unsafe { libc::getrandom(pb_buf.add(done).cast(), total - done, 0) };
        if n <= 0 {
            let e = unsafe { *libc::__errno_location() };
            if e == libc::EINTR {
                continue;
            }
            return 0xC000_0001u32 as i32;
        }
        done += n as usize;
    }
    0
}

pub(super) unsafe extern "win64" fn bcrypt_stub_ok() -> i32 {
    0
}

pub(super) unsafe extern "win64" fn cert_open_system_store_w(_prov: usize, _proto: *const u16) -> *mut c_void {
    larp_loader::linux::teb::set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
}

pub(super) unsafe extern "win64" fn cert_close_store(_store: *mut c_void, _flags: u32) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn cert_find_null() -> *mut c_void {
    larp_loader::linux::teb::set_last_error(ERROR_NOT_SUPPORTED);
    ptr::null_mut()
}

pub(super) unsafe extern "win64" fn cert_free_noop(_ptr: *mut c_void) {}

pub(super) unsafe extern "win64" fn cert_free_context(_ptr: *mut c_void) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn crypt_string_to_binary_w() -> i32 {
    larp_loader::linux::teb::set_last_error(ERROR_NOT_SUPPORTED);
    0
}

pub(super) unsafe extern "win64" fn event_register(
    _provider_id: *const [u8; 16],
    _enable_cb: *const c_void,
    _cb_ctx: *mut c_void,
    reg_handle: *mut u64,
) -> u32 {
    if !reg_handle.is_null() {
        unsafe { *reg_handle = 1 };
    }
    ERROR_SUCCESS
}

pub(super) unsafe extern "win64" fn event_unregister(_reg_handle: u64) -> u32 {
    ERROR_SUCCESS
}

pub(super) unsafe extern "win64" fn event_ok() -> u32 {
    ERROR_SUCCESS
}

pub(super) unsafe extern "win64" fn trace_zero_u64() -> u64 {
    0
}

pub(super) unsafe extern "win64" fn trace_zero_u8() -> u8 {
    0
}

pub(super) unsafe extern "win64" fn reg_close_key(_hkey: usize) -> i32 {
    ERROR_SUCCESS as i32
}

pub(super) unsafe extern "win64" fn reg_not_found() -> i32 {
    ERROR_FILE_NOT_FOUND as i32
}

pub(super) unsafe extern "win64" fn co_initialize_ex(_reserved: *mut c_void, _co_init: u32) -> i32 {
    S_OK
}

pub(super) unsafe extern "win64" fn co_uninitialize() {}

pub(super) unsafe extern "win64" fn co_task_mem_alloc(cb: usize) -> *mut c_void {
    unsafe { libc::malloc(cb.max(1)) }
}

pub(super) unsafe extern "win64" fn co_task_mem_free(pv: *mut c_void) {
    if !pv.is_null() {
        unsafe { libc::free(pv) };
    }
}

pub(super) unsafe extern "win64" fn co_task_mem_realloc(pv: *mut c_void, cb: usize) -> *mut c_void {
    unsafe { libc::realloc(pv, cb.max(1)) }
}

pub(super) unsafe extern "win64" fn co_create_guid(pguid: *mut [u8; 16]) -> i32 {
    if pguid.is_null() {
        return E_POINTER;
    }
    let mut bytes = [0u8; 16];
    let _ = unsafe { libc::getrandom(bytes.as_mut_ptr().cast(), 16, 0) };
    bytes[7] = (bytes[7] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    unsafe { *pguid = bytes };
    S_OK
}

pub(super) unsafe extern "win64" fn string_from_guid2(
    rguid: *const [u8; 16],
    lpsz: *mut u16,
    cch_max: i32,
) -> i32 {
    if rguid.is_null() || lpsz.is_null() || cch_max < 39 {
        return 0;
    }
    let b = unsafe { *rguid };
    let d1 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let d2 = u16::from_le_bytes([b[4], b[5]]);
    let d3 = u16::from_le_bytes([b[6], b[7]]);
    let s = format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}\0",
        d1, d2, d3, b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    );
    let utf16: Vec<u16> = s.encode_utf16().collect();
    unsafe { ptr::copy_nonoverlapping(utf16.as_ptr(), lpsz, utf16.len()) };
    utf16.len() as i32
}

pub(super) unsafe extern "win64" fn prop_variant_clear(pvar: *mut c_void) -> i32 {
    if pvar.is_null() {
        return S_OK;
    }
    let vt = unsafe { *(pvar as *const u16) };
    if vt == 31 || vt == 8 {
        let str_ptr = unsafe { *((pvar as *const u8).add(8) as *const *mut c_void) };
        if !str_ptr.is_null() {
            unsafe { libc::free(str_ptr) };
        }
    }
    unsafe { ptr::write_bytes(pvar.cast::<u8>(), 0, 24) };
    S_OK
}

pub(super) unsafe extern "win64" fn co_create_instance(
    rclsid: *const [u8; 16],
    _p_unk_outer: *mut c_void,
    _dw_cls_context: u32,
    riid: *const [u8; 16],
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if !rclsid.is_null() && unsafe { *rclsid } == CLSID_MM_DEVICE_ENUMERATOR {
        return unsafe { crate::audio_media::create_mm_device_enumerator(riid, ppv) };
    }
    unsafe { *ppv = ptr::null_mut() };
    REGDB_E_CLASSNOTREG
}
