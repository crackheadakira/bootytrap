use super::*;

pub(super) unsafe fn utf16_to_string(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        Some(String::from_utf16_lossy(std::slice::from_raw_parts(
            ptr, len,
        )))
    }
}

pub(super) unsafe fn utf16_n_to_string(ptr: *const u16, count: i32) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    if count < 0 {
        return unsafe { utf16_to_string(ptr) };
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, count as usize) };
    Some(String::from_utf16_lossy(slice))
}

pub(super) unsafe fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { Some(CStr::from_ptr(ptr).to_string_lossy().into_owned()) }
}

pub(super) fn write_utf16_str(dst: *mut u16, cap: usize, s: &str) -> usize {
    let units: Vec<u16> = s.encode_utf16().collect();
    if dst.is_null() || cap == 0 {
        return units.len() + 1;
    }
    let n = units.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), dst, n);
        *dst.add(n) = 0;
    }
    n
}

pub(super) fn write_utf16_fixed<const N: usize>(dst: &mut [u16; N], s: &str) {
    dst.fill(0);
    for (slot, unit) in dst.iter_mut().take(N - 1).zip(s.encode_utf16()) {
        *slot = unit;
    }
}

pub(super) fn online_cpu_count() -> u32 {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n > 0 { n as u32 } else { 1 }
}

pub(super) fn pointer_cookie() -> usize {
    static COOKIE: OnceLock<usize> = OnceLock::new();
    *COOKIE.get_or_init(|| {
        let mut val = 0x9E37_79B9_7F4A_7C15usize;
        unsafe {
            let _ = libc::getrandom(
                (&mut val as *mut usize).cast(),
                std::mem::size_of::<usize>(),
                0,
            );
        }
        val
    })
}

pub(super) fn tm_to_system_time(tm: &libc::tm, millis: u16) -> SystemTime {
    SystemTime {
        year: (tm.tm_year + 1900) as u16,
        month: (tm.tm_mon + 1) as u16,
        day_of_week: tm.tm_wday as u16,
        day: tm.tm_mday as u16,
        hour: tm.tm_hour as u16,
        minute: tm.tm_min as u16,
        second: tm.tm_sec.min(59) as u16,
        milliseconds: millis,
    }
}

pub(super) fn clock_realtime() -> (i64, i64) {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
    (ts.tv_sec, ts.tv_nsec)
}

pub(super) fn clock_monotonic() -> (i64, i64) {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    (ts.tv_sec, ts.tv_nsec)
}

pub(super) fn is_known_shim_dll(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let base = lower.rsplit(['/', '\\']).next().unwrap_or(&lower);
    let stem = base.strip_suffix(".dll").unwrap_or(base);
    matches!(
        stem,
        "kernel32"
            | "kernelbase"
            | "ntdll"
            | "ucrtbase"
            | "vcruntime140"
            | "vcruntime140_1"
            | "msvcp140"
            | "user32"
            | "ole32"
            | "advapi32"
            | "ws2_32"
            | "winhttp"
            | "bcrypt"
            | "crypt32"
            | "xaudio2_9"
            | "mfplat"
            | "mfreadwrite"
    ) || stem.starts_with("api-ms-win-")
        || stem.starts_with("ext-ms-win-")
        || stem.starts_with("msvcp140_")
}

pub(super) fn shim_handle_for_dll(name: &str) -> *mut c_void {
    let lower = name.to_ascii_lowercase();
    let base = lower
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&lower)
        .to_owned();
    let mut list = SHIM_MODULES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(idx) = list.iter().position(|n| n == &base) {
        return (SHIM_MODULE_BASE + (idx + 1) * SHIM_MODULE_STEP) as *mut c_void;
    }
    list.push(base);
    (SHIM_MODULE_BASE + list.len() * SHIM_MODULE_STEP) as *mut c_void
}

pub(super) fn shim_dll_for_handle(h: *mut c_void) -> Option<String> {
    let addr = h as usize;
    if addr <= SHIM_MODULE_BASE || (addr - SHIM_MODULE_BASE) % SHIM_MODULE_STEP != 0 {
        return None;
    }
    let idx = (addr - SHIM_MODULE_BASE) / SHIM_MODULE_STEP - 1;
    let list = SHIM_MODULES.lock().unwrap_or_else(|e| e.into_inner());
    list.get(idx).cloned()
}

pub(super) fn module_handle_by_name(name: &str) -> *mut c_void {
    let clean = name.rsplit(['/', '\\']).next().unwrap_or(name);
    if let Some((base, _)) = find_loaded_image_by_name(clean) {
        return base as *mut c_void;
    }
    if is_known_shim_dll(clean) {
        return shim_handle_for_dll(clean);
    }
    set_last_error(ERROR_MOD_NOT_FOUND);
    std::ptr::null_mut()
}
