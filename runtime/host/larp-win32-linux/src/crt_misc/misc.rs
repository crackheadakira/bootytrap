use super::*;

pub(super) unsafe extern "win64" fn win_setlocale(_category: i32, _locale: *const u8) -> *const u8 {
    C_LOCALE_A.as_ptr()
}

pub(super) unsafe extern "win64" fn win_create_locale(_category: i32, _locale: *const u8) -> *mut c_void {
    Box::into_raw(Box::new(0usize)).cast()
}

pub(super) unsafe extern "win64" fn win_free_locale(locale: *mut c_void) {
    if !locale.is_null() {
        unsafe { drop(Box::from_raw(locale as *mut usize)) };
    }
}

pub(super) unsafe extern "win64" fn win_configthreadlocale(flag: i32) -> i32 {
    THREAD_LOCALE_MODE.with(|cell| {
        let prev = cell.get();
        if flag == 1 || flag == 2 {
            cell.set(flag);
        }
        prev
    })
}

pub(super) unsafe extern "win64" fn win_localeconv() -> *mut WinLconv {
    C_LCONV.get()
}

pub(super) unsafe extern "win64" fn win_pctype_func() -> *const u16 {
    unsafe { PCTYPE_TABLE.as_ptr().add(1) }
}

pub(super) unsafe extern "win64" fn win_mb_cur_max_func() -> i32 {
    1
}

pub(super) unsafe extern "win64" fn win_putenv_s(name: *const u8, value: *const u8) -> i32 {
    if name.is_null() || value.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let rc = if unsafe { *value } == 0 {
        unsafe { libc::unsetenv(name.cast()) }
    } else {
        unsafe { libc::setenv(name.cast(), value.cast(), 1) }
    };
    if rc == 0 {
        0
    } else {
        let err = linux_errno_to_ucrt(unsafe { *libc::__errno_location() });
        set_ucrt_errno(err);
        err
    }
}

pub(super) unsafe extern "win64" fn win_qsort(
    base: *mut c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*const c_void, *const c_void) -> i32>,
) {
    let Some(cmp) = compare else { return };
    if base.is_null() || num <= 1 || width == 0 {
        return;
    }
    let base_u8 = base as *mut u8;
    let mut indices: Vec<usize> = (0..num).collect();
    indices.sort_by(|&a, &b| {
        let pa = unsafe { base_u8.add(a * width) } as *const c_void;
        let pb = unsafe { base_u8.add(b * width) } as *const c_void;
        unsafe { cmp(pa, pb) }.cmp(&0)
    });
    let mut tmp = vec![0u8; num * width];
    for (dst_idx, &src_idx) in indices.iter().enumerate() {
        unsafe {
            ptr::copy_nonoverlapping(
                base_u8.add(src_idx * width),
                tmp.as_mut_ptr().add(dst_idx * width),
                width,
            );
        }
    }
    unsafe { ptr::copy_nonoverlapping(tmp.as_ptr(), base_u8, num * width) };
}

pub(super) unsafe extern "win64" fn win_qsort_s(
    base: *mut c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32>,
    context: *mut c_void,
) {
    let Some(cmp) = compare else { return };
    if base.is_null() || num <= 1 || width == 0 {
        return;
    }
    let base_u8 = base as *mut u8;
    let mut indices: Vec<usize> = (0..num).collect();
    indices.sort_by(|&a, &b| {
        let pa = unsafe { base_u8.add(a * width) } as *const c_void;
        let pb = unsafe { base_u8.add(b * width) } as *const c_void;
        unsafe { cmp(context, pa, pb) }.cmp(&0)
    });
    let mut tmp = vec![0u8; num * width];
    for (dst_idx, &src_idx) in indices.iter().enumerate() {
        unsafe {
            ptr::copy_nonoverlapping(
                base_u8.add(src_idx * width),
                tmp.as_mut_ptr().add(dst_idx * width),
                width,
            );
        }
    }
    unsafe { ptr::copy_nonoverlapping(tmp.as_ptr(), base_u8, num * width) };
}

pub(super) unsafe extern "win64" fn win_bsearch(
    key: *const c_void,
    base: *const c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*const c_void, *const c_void) -> i32>,
) -> *mut c_void {
    let Some(cmp) = compare else {
        return ptr::null_mut();
    };
    if base.is_null() || num == 0 || width == 0 {
        return ptr::null_mut();
    }
    let base_u8 = base as *const u8;
    let mut lo = 0usize;
    let mut hi = num;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let elem = unsafe { base_u8.add(mid * width) } as *const c_void;
        match unsafe { cmp(key, elem) }.cmp(&0) {
            Ordering::Less => hi = mid,
            Ordering::Greater => lo = mid + 1,
            Ordering::Equal => return elem as *mut c_void,
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "win64" fn win_bsearch_s(
    key: *const c_void,
    base: *const c_void,
    num: usize,
    width: usize,
    compare: Option<unsafe extern "win64" fn(*mut c_void, *const c_void, *const c_void) -> i32>,
    context: *mut c_void,
) -> *mut c_void {
    let Some(cmp) = compare else {
        return ptr::null_mut();
    };
    if base.is_null() || num == 0 || width == 0 {
        return ptr::null_mut();
    }
    let base_u8 = base as *const u8;
    let mut lo = 0usize;
    let mut hi = num;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let elem = unsafe { base_u8.add(mid * width) } as *const c_void;
        match unsafe { cmp(context, key, elem) }.cmp(&0) {
            Ordering::Less => hi = mid,
            Ordering::Greater => lo = mid + 1,
            Ordering::Equal => return elem as *mut c_void,
        }
    }
    ptr::null_mut()
}

pub(super) unsafe extern "win64" fn win_srand(seed: u32) {
    RAND_STATE.with(|cell| cell.set(seed));
}

pub(super) unsafe extern "win64" fn win_rand() -> i32 {
    RAND_STATE.with(|cell| {
        let next = cell.get().wrapping_mul(214_013).wrapping_add(2_531_011);
        cell.set(next);
        ((next >> 16) & 0x7FFF) as i32
    })
}

pub(super) unsafe extern "win64" fn win_rand_s(out: *mut u32) -> i32 {
    if out.is_null() {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut val = 0u32;
    let n = unsafe { libc::getrandom((&mut val as *mut u32).cast(), 4, 0) };
    if n != 4 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    unsafe { *out = val };
    0
}

pub(super) unsafe extern "win64" fn win_byteswap_ushort(val: u16) -> u16 {
    val.swap_bytes()
}

pub(super) unsafe extern "win64" fn win_byteswap_ulong(val: u32) -> u32 {
    val.swap_bytes()
}

pub(super) unsafe extern "win64" fn win_byteswap_uint64(val: u64) -> u64 {
    val.swap_bytes()
}

pub(super) unsafe extern "win64" fn win_rotl(val: u32, shift: i32) -> u32 {
    val.rotate_left((shift as u32) & 31)
}

pub(super) unsafe extern "win64" fn win_rotl64(val: u64, shift: i32) -> u64 {
    val.rotate_left((shift as u32) & 63)
}

pub(super) unsafe extern "win64" fn win_rotr(val: u32, shift: i32) -> u32 {
    val.rotate_right((shift as u32) & 31)
}

pub(super) unsafe extern "win64" fn win_rotr64(val: u64, shift: i32) -> u64 {
    val.rotate_right((shift as u32) & 63)
}

pub(super) unsafe extern "win64" fn win_div(numer: i32, denom: i32) -> WinDivT {
    WinDivT {
        quot: numer / denom,
        rem: numer % denom,
    }
}

pub(super) unsafe extern "win64" fn win_lldiv(numer: i64, denom: i64) -> WinLlDivT {
    WinLlDivT {
        quot: numer / denom,
        rem: numer % denom,
    }
}
