use super::*;

pub(super) fn c_tm_to_win(c: &libc::tm) -> WinTm {
    WinTm {
        tm_sec: c.tm_sec,
        tm_min: c.tm_min,
        tm_hour: c.tm_hour,
        tm_mday: c.tm_mday,
        tm_mon: c.tm_mon,
        tm_year: c.tm_year,
        tm_wday: c.tm_wday,
        tm_yday: c.tm_yday,
        tm_isdst: c.tm_isdst,
    }
}

pub(super) fn win_tm_to_c(w: &WinTm) -> libc::tm {
    let mut c: libc::tm = unsafe { std::mem::zeroed() };
    c.tm_sec = w.tm_sec;
    c.tm_min = w.tm_min;
    c.tm_hour = w.tm_hour;
    c.tm_mday = w.tm_mday;
    c.tm_mon = w.tm_mon;
    c.tm_year = w.tm_year;
    c.tm_wday = w.tm_wday;
    c.tm_yday = w.tm_yday;
    c.tm_isdst = w.tm_isdst;
    c
}

pub(super) unsafe extern "win64" fn win_time64(out: *mut i64) -> i64 {
    let t = unsafe { libc::time(ptr::null_mut()) };
    if !out.is_null() {
        unsafe { *out = t };
    }
    t
}

pub(super) unsafe extern "win64" fn win_difftime64(t1: i64, t0: i64) -> f64 {
    (t1 - t0) as f64
}

pub(super) unsafe extern "win64" fn win_ftime64_s(tb: *mut Timeb64) -> i32 {
    if tb.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut ts) };
    let (tz_mins, dst) = unsafe {
        tzset();
        ((timezone / 60) as i16, daylight as i16)
    };
    unsafe {
        (*tb).time = ts.tv_sec;
        (*tb).millitm = (ts.tv_nsec / 1_000_000) as u16;
        (*tb).timezone = tz_mins;
        (*tb).dstflag = dst;
        (*tb)._pad = 0;
    }
    0
}

pub(super) unsafe extern "win64" fn win_ftime64(tb: *mut Timeb64) {
    let _ = unsafe { win_ftime64_s(tb) };
}

pub(super) unsafe extern "win64" fn win_gmtime64_s(out: *mut WinTm, timer: *const i64) -> i32 {
    if out.is_null() || timer.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let t = unsafe { *timer };
    if t < 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut c_tm: libc::tm = unsafe { std::mem::zeroed() };
    let res = unsafe { libc::gmtime_r(&t, &mut c_tm) };
    if res.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe { *out = c_tm_to_win(&c_tm) };
    0
}

pub(super) unsafe extern "win64" fn win_gmtime64(timer: *const i64) -> *mut WinTm {
    TLS_GMTIME.with(|cell| {
        let ptr = cell.get();
        if unsafe { win_gmtime64_s(ptr, timer) } == 0 {
            ptr
        } else {
            ptr::null_mut()
        }
    })
}

pub(super) unsafe extern "win64" fn win_localtime64_s(out: *mut WinTm, timer: *const i64) -> i32 {
    if out.is_null() || timer.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let t = unsafe { *timer };
    if t < 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut c_tm: libc::tm = unsafe { std::mem::zeroed() };
    let res = unsafe { libc::localtime_r(&t, &mut c_tm) };
    if res.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe { *out = c_tm_to_win(&c_tm) };
    0
}

pub(super) unsafe extern "win64" fn win_localtime64(timer: *const i64) -> *mut WinTm {
    TLS_LOCALTIME.with(|cell| {
        let ptr = cell.get();
        if unsafe { win_localtime64_s(ptr, timer) } == 0 {
            ptr
        } else {
            ptr::null_mut()
        }
    })
}

pub(super) unsafe extern "win64" fn win_mktime64(tm: *mut WinTm) -> i64 {
    if tm.is_null() {
        set_ucrt_errno(EINVAL);
        return -1;
    }
    let mut c_tm = win_tm_to_c(unsafe { &*tm });
    let t = unsafe { libc::mktime(&mut c_tm) };
    if t != -1 {
        unsafe { *tm = c_tm_to_win(&c_tm) };
    }
    t
}

pub(super) unsafe extern "win64" fn win_mkgmtime64(tm: *mut WinTm) -> i64 {
    if tm.is_null() {
        set_ucrt_errno(EINVAL);
        return -1;
    }
    let mut c_tm = win_tm_to_c(unsafe { &*tm });
    let t = unsafe { timegm(&mut c_tm) };
    if t != -1 {
        unsafe { *tm = c_tm_to_win(&c_tm) };
    }
    t
}

pub(super) unsafe extern "win64" fn win_strftime(
    buf: *mut u8,
    maxsize: usize,
    fmt: *const u8,
    tm: *const WinTm,
) -> usize {
    if buf.is_null() || maxsize == 0 || fmt.is_null() || tm.is_null() {
        set_ucrt_errno(EINVAL);
        return 0;
    }
    let c_tm = win_tm_to_c(unsafe { &*tm });
    unsafe { libc::strftime(buf.cast(), maxsize, fmt.cast(), &c_tm) }
}

pub(super) unsafe extern "win64" fn win_wcsftime(
    buf: *mut u16,
    maxsize: usize,
    fmt: *const u16,
    tm: *const WinTm,
) -> usize {
    if buf.is_null() || maxsize == 0 || fmt.is_null() || tm.is_null() {
        set_ucrt_errno(EINVAL);
        return 0;
    }
    let mut fmt_utf8 = unsafe { utf16_to_utf8_string(fmt) }.into_bytes();
    fmt_utf8.push(0);
    let mut tmp = vec![0u8; maxsize.saturating_mul(4).max(64)];
    let c_tm = win_tm_to_c(unsafe { &*tm });
    let n = unsafe {
        libc::strftime(
            tmp.as_mut_ptr().cast(),
            tmp.len(),
            fmt_utf8.as_ptr().cast(),
            &c_tm,
        )
    };
    if n == 0 {
        unsafe { *buf = 0 };
        return 0;
    }
    let utf16: Vec<u16> = String::from_utf8_lossy(&tmp[..n]).encode_utf16().collect();
    if utf16.len() >= maxsize {
        unsafe { *buf = 0 };
        return 0;
    }
    unsafe {
        ptr::copy_nonoverlapping(utf16.as_ptr(), buf, utf16.len());
        *buf.add(utf16.len()) = 0;
    }
    utf16.len()
}

pub(super) unsafe extern "win64" fn win_tzset() {
    unsafe { tzset() };
}

pub(super) unsafe extern "win64" fn win_get_timezone(seconds: *mut i32) -> i32 {
    if seconds.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe {
        tzset();
        *seconds = timezone as i32;
    }
    0
}

pub(super) unsafe extern "win64" fn win_get_daylight(hours: *mut i32) -> i32 {
    if hours.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe {
        tzset();
        *hours = daylight;
    }
    0
}
