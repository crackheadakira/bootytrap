use super::*;

pub(super) fn format_uint_radix(mut val: u64, neg: bool, radix: i32, out: &mut Vec<u8>) {
    let r = radix as u64;
    let mut tmp = [0u8; 65];
    let mut n = 0usize;
    loop {
        let d = (val % r) as u8;
        tmp[n] = if d < 10 { b'0' + d } else { b'a' + (d - 10) };
        n += 1;
        val /= r;
        if val == 0 {
            break;
        }
    }
    if neg {
        out.push(b'-');
    }
    while n > 0 {
        n -= 1;
        out.push(tmp[n]);
    }
    out.push(0);
}

pub(super) unsafe extern "win64" fn win_itoa(val: i32, buf: *mut u8, radix: i32) -> *mut u8 {
    if buf.is_null() || !(2..=36).contains(&radix) {
        set_ucrt_errno(EINVAL);
        return buf;
    }
    let mut out = Vec::with_capacity(34);
    if radix == 10 && val < 0 {
        format_uint_radix(val.unsigned_abs() as u64, true, radix, &mut out);
    } else {
        format_uint_radix(val as u32 as u64, false, radix, &mut out);
    }
    unsafe { ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len()) };
    buf
}

pub(super) unsafe extern "win64" fn win_itoa_s(val: i32, buf: *mut u8, size: usize, radix: i32) -> i32 {
    if buf.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if !(2..=36).contains(&radix) {
        unsafe { *buf = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut out = Vec::with_capacity(34);
    if radix == 10 && val < 0 {
        format_uint_radix(val.unsigned_abs() as u64, true, radix, &mut out);
    } else {
        format_uint_radix(val as u32 as u64, false, radix, &mut out);
    }
    if out.len() > size {
        unsafe { *buf = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len()) };
    0
}

pub(super) unsafe extern "win64" fn win_i64toa_s(val: i64, buf: *mut u8, size: usize, radix: i32) -> i32 {
    if buf.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if !(2..=36).contains(&radix) {
        unsafe { *buf = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut out = Vec::with_capacity(66);
    if radix == 10 && val < 0 {
        format_uint_radix(val.unsigned_abs(), true, radix, &mut out);
    } else {
        format_uint_radix(val as u64, false, radix, &mut out);
    }
    if out.len() > size {
        unsafe { *buf = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len()) };
    0
}

pub(super) unsafe extern "win64" fn win_ui64toa_s(val: u64, buf: *mut u8, size: usize, radix: i32) -> i32 {
    if buf.is_null() || size == 0 {
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    if !(2..=36).contains(&radix) {
        unsafe { *buf = 0 };
        set_ucrt_errno(EINVAL);
        return EINVAL;
    }
    let mut out = Vec::with_capacity(66);
    format_uint_radix(val, false, radix, &mut out);
    if out.len() > size {
        unsafe { *buf = 0 };
        set_ucrt_errno(ERANGE);
        return ERANGE;
    }
    unsafe { ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len()) };
    0
}
