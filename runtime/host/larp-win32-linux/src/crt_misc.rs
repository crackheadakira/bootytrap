use std::cell::{Cell, UnsafeCell};
use std::cmp::Ordering;
use std::ffi::c_void;
use std::ptr;

use crate::crt_runtime::{linux_errno_to_ucrt, set_ucrt_errno};

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const STRUNCATE: i32 = 80;
const _TRUNCATE: usize = usize::MAX;

#[repr(transparent)]
struct SyncCell<T>(UnsafeCell<T>);

unsafe impl<T> Sync for SyncCell<T> {}

impl<T> SyncCell<T> {
    const fn new(val: T) -> Self {
        Self(UnsafeCell::new(val))
    }

    fn get(&self) -> *mut T {
        self.0.get()
    }
}

// MSVC struct tm is 36 bytes (9 i32s), smaller than Linux 56-byte libc::tm.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct WinTm {
    tm_sec: i32,
    tm_min: i32,
    tm_hour: i32,
    tm_mday: i32,
    tm_mon: i32,
    tm_year: i32,
    tm_wday: i32,
    tm_yday: i32,
    tm_isdst: i32,
}

#[repr(C)]
struct Timeb64 {
    time: i64,
    millitm: u16,
    timezone: i16,
    dstflag: i16,
    _pad: u16,
}

#[repr(C)]
struct WinDivT {
    quot: i32,
    rem: i32,
}

#[repr(C)]
struct WinLlDivT {
    quot: i64,
    rem: i64,
}

#[repr(C)]
struct WinLconv {
    decimal_point: *const u8,
    thousands_sep: *const u8,
    grouping: *const u8,
    int_curr_symbol: *const u8,
    currency_symbol: *const u8,
    mon_decimal_point: *const u8,
    mon_thousands_sep: *const u8,
    mon_grouping: *const u8,
    positive_sign: *const u8,
    negative_sign: *const u8,
    int_frac_digits: i8,
    frac_digits: i8,
    p_cs_precedes: i8,
    p_sep_by_space: i8,
    n_cs_precedes: i8,
    n_sep_by_space: i8,
    p_sign_posn: i8,
    n_sign_posn: i8,
    _w_decimal_point: *const u16,
    _w_thousands_sep: *const u16,
    _w_int_curr_symbol: *const u16,
    _w_currency_symbol: *const u16,
    _w_mon_decimal_point: *const u16,
    _w_mon_thousands_sep: *const u16,
    _w_positive_sign: *const u16,
    _w_negative_sign: *const u16,
}

static DOT_A: &[u8] = b".\0";
static EMPTY_A: &[u8] = b"\0";
static C_LOCALE_A: &[u8] = b"C\0";
static DOT_W: [u16; 2] = [b'.' as u16, 0];
static EMPTY_W: [u16; 1] = [0];

static C_LCONV: SyncCell<WinLconv> = SyncCell::new(WinLconv {
    decimal_point: DOT_A.as_ptr(),
    thousands_sep: EMPTY_A.as_ptr(),
    grouping: EMPTY_A.as_ptr(),
    int_curr_symbol: EMPTY_A.as_ptr(),
    currency_symbol: EMPTY_A.as_ptr(),
    mon_decimal_point: EMPTY_A.as_ptr(),
    mon_thousands_sep: EMPTY_A.as_ptr(),
    mon_grouping: EMPTY_A.as_ptr(),
    positive_sign: EMPTY_A.as_ptr(),
    negative_sign: EMPTY_A.as_ptr(),
    int_frac_digits: 127,
    frac_digits: 127,
    p_cs_precedes: 127,
    p_sep_by_space: 127,
    n_cs_precedes: 127,
    n_sep_by_space: 127,
    p_sign_posn: 127,
    n_sign_posn: 127,
    _w_decimal_point: DOT_W.as_ptr(),
    _w_thousands_sep: EMPTY_W.as_ptr(),
    _w_int_curr_symbol: EMPTY_W.as_ptr(),
    _w_currency_symbol: EMPTY_W.as_ptr(),
    _w_mon_decimal_point: EMPTY_W.as_ptr(),
    _w_mon_thousands_sep: EMPTY_W.as_ptr(),
    _w_positive_sign: EMPTY_W.as_ptr(),
    _w_negative_sign: EMPTY_W.as_ptr(),
});

const fn build_pctype_table() -> [u16; 257] {
    let mut t = [0u16; 257];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let mut flags = 0u16;
        if b >= b'A' && b <= b'Z' {
            flags |= 0x0001;
        }
        if b >= b'a' && b <= b'z' {
            flags |= 0x0002;
        }
        if b >= b'0' && b <= b'9' {
            flags |= 0x0004;
        }
        if b == b' ' || (b >= 0x09 && b <= 0x0D) {
            flags |= 0x0008;
        }
        if (b >= 0x21 && b <= 0x2F)
            || (b >= 0x3A && b <= 0x40)
            || (b >= 0x5B && b <= 0x60)
            || (b >= 0x7B && b <= 0x7E)
        {
            flags |= 0x0010;
        }
        if b < 0x20 || b == 0x7F {
            flags |= 0x0020;
        }
        if b == b' ' || b == b'\t' {
            flags |= 0x0040;
        }
        if (b >= b'0' && b <= b'9') || (b >= b'A' && b <= b'F') || (b >= b'a' && b <= b'f') {
            flags |= 0x0080;
        }
        t[i + 1] = flags;
        i += 1;
    }
    t
}

static PCTYPE_TABLE: [u16; 257] = build_pctype_table();

thread_local! {
    static RAND_STATE: Cell<u32> = const { Cell::new(1) };
    static THREAD_LOCALE_MODE: Cell<i32> = const { Cell::new(2) };
    static TLS_GMTIME: UnsafeCell<WinTm> = const { UnsafeCell::new(WinTm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
    }) };
    static TLS_LOCALTIME: UnsafeCell<WinTm> = const { UnsafeCell::new(WinTm {
        tm_sec: 0,
        tm_min: 0,
        tm_hour: 0,
        tm_mday: 0,
        tm_mon: 0,
        tm_year: 0,
        tm_wday: 0,
        tm_yday: 0,
        tm_isdst: 0,
    }) };
}

unsafe extern "C" {
    static timezone: libc::c_long;
    static daylight: libc::c_int;
    fn tzset();
    fn timegm(tm: *mut libc::tm) -> libc::time_t;
}

struct ParsedInt {
    mag: u64,
    neg: bool,
    overflow: bool,
    consumed: usize,
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "atoi" | "atol" => win_atoi as *const () as usize,
        "atoll" | "_atoi64" => win_atoll as *const () as usize,
        "atof" => win_atof as *const () as usize,
        "strtol" => win_strtol as *const () as usize,
        "strtoul" => win_strtoul as *const () as usize,
        "strtoll" | "_strtoi64" => win_strtoll as *const () as usize,
        "strtoull" | "_strtoui64" => win_strtoull as *const () as usize,
        "strtod" => win_strtod as *const () as usize,
        "strtof" => win_strtof as *const () as usize,
        "_itoa" => win_itoa as *const () as usize,
        "_itoa_s" => win_itoa_s as *const () as usize,
        "_i64toa_s" => win_i64toa_s as *const () as usize,
        "_ui64toa_s" => win_ui64toa_s as *const () as usize,
        "_wtoi" | "_wtol" => win_wtoi as *const () as usize,
        "wcstol" => win_wcstol as *const () as usize,
        "wcstoul" => win_wcstoul as *const () as usize,
        "wcstoll" | "_wcstoi64" => win_wcstoll as *const () as usize,
        "wcstoull" | "_wcstoui64" => win_wcstoull as *const () as usize,
        "wcstod" => win_wcstod as *const () as usize,
        "wcstof" => win_wcstof as *const () as usize,
        "wcstombs" => win_wcstombs as *const () as usize,
        "wcstombs_s" => win_wcstombs_s as *const () as usize,
        "mbstowcs" => win_mbstowcs as *const () as usize,
        "mbstowcs_s" => win_mbstowcs_s as *const () as usize,
        "mbtowc" => win_mbtowc as *const () as usize,
        "wctomb" => win_wctomb as *const () as usize,
        "_time64" => win_time64 as *const () as usize,
        "_difftime64" => win_difftime64 as *const () as usize,
        "_ftime64" => win_ftime64 as *const () as usize,
        "_ftime64_s" => win_ftime64_s as *const () as usize,
        "_gmtime64" => win_gmtime64 as *const () as usize,
        "_gmtime64_s" => win_gmtime64_s as *const () as usize,
        "_localtime64" => win_localtime64 as *const () as usize,
        "_localtime64_s" => win_localtime64_s as *const () as usize,
        "_mktime64" => win_mktime64 as *const () as usize,
        "_mkgmtime64" => win_mkgmtime64 as *const () as usize,
        "strftime" => win_strftime as *const () as usize,
        "wcsftime" => win_wcsftime as *const () as usize,
        "_tzset" => win_tzset as *const () as usize,
        "_get_timezone" => win_get_timezone as *const () as usize,
        "_get_daylight" => win_get_daylight as *const () as usize,
        "setlocale" => win_setlocale as *const () as usize,
        "_create_locale" => win_create_locale as *const () as usize,
        "_free_locale" => win_free_locale as *const () as usize,
        "_configthreadlocale" => win_configthreadlocale as *const () as usize,
        "localeconv" => win_localeconv as *const () as usize,
        "__pctype_func" => win_pctype_func as *const () as usize,
        "___mb_cur_max_func" => win_mb_cur_max_func as *const () as usize,
        "_putenv_s" => win_putenv_s as *const () as usize,
        "qsort" => win_qsort as *const () as usize,
        "qsort_s" => win_qsort_s as *const () as usize,
        "bsearch" => win_bsearch as *const () as usize,
        "bsearch_s" => win_bsearch_s as *const () as usize,
        "rand" => win_rand as *const () as usize,
        "srand" => win_srand as *const () as usize,
        "rand_s" => win_rand_s as *const () as usize,
        "_byteswap_ushort" => win_byteswap_ushort as *const () as usize,
        "_byteswap_ulong" => win_byteswap_ulong as *const () as usize,
        "_byteswap_uint64" => win_byteswap_uint64 as *const () as usize,
        "_rotl" => win_rotl as *const () as usize,
        "_rotl64" => win_rotl64 as *const () as usize,
        "_rotr" => win_rotr as *const () as usize,
        "_rotr64" => win_rotr64 as *const () as usize,
        "div" | "ldiv" => win_div as *const () as usize,
        "lldiv" => win_lldiv as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

mod numparse;
mod itoa;
mod wide;
mod time;
mod misc;

use numparse::*;
use itoa::*;
use wide::*;
use time::*;
use misc::*;
