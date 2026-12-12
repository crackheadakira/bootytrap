use super::*;

fn format_unsigned(val: u64, fmtfl: i32) -> String {
    let mut s = String::new();
    let base = fmtfl & BASEFIELD;
    let upper = (fmtfl & UPPERCASE) != 0;
    let showbase = (fmtfl & SHOWBASE) != 0;
    if base == HEX {
        if showbase && val != 0 {
            s.push_str(if upper { "0X" } else { "0x" });
        }
        if upper {
            let _ = write!(s, "{val:X}");
        } else {
            let _ = write!(s, "{val:x}");
        }
    } else if base == OCT {
        if showbase && val != 0 {
            s.push('0');
        }
        let _ = write!(s, "{val:o}");
    } else {
        let _ = write!(s, "{val}");
    }
    s
}

fn format_signed(val: i64, fmtfl: i32) -> String {
    let base = fmtfl & BASEFIELD;
    if base == HEX || base == OCT {
        return format_unsigned(val as u32 as u64, fmtfl);
    }
    if val >= 0 && (fmtfl & SHOWPOS) != 0 {
        format!("+{val}")
    } else {
        format!("{val}")
    }
}

pub(super) unsafe extern "win64" fn ostream_char_shl_i32(this: *mut c_void, val: i32) -> *mut c_void {
    let fmtfl = if this.is_null() {
        0
    } else {
        unsafe { (*stream_ios::<u8>(this)).base.fmtfl }
    };
    let s = format_signed(val as i64, fmtfl);
    unsafe { ostream_write_padded(this, &s) }
}

pub(super) unsafe extern "win64" fn ostream_char_shl_u32(this: *mut c_void, val: u32) -> *mut c_void {
    let fmtfl = if this.is_null() {
        0
    } else {
        unsafe { (*stream_ios::<u8>(this)).base.fmtfl }
    };
    let s = format_unsigned(val as u64, fmtfl);
    unsafe { ostream_write_padded(this, &s) }
}

pub(super) unsafe extern "win64" fn ostream_char_shl_u64(this: *mut c_void, val: u64) -> *mut c_void {
    let fmtfl = if this.is_null() {
        0
    } else {
        unsafe { (*stream_ios::<u8>(this)).base.fmtfl }
    };
    let s = format_unsigned(val, fmtfl);
    unsafe { ostream_write_padded(this, &s) }
}

pub(super) unsafe extern "win64" fn ostream_char_shl_f32(this: *mut c_void, val: f32) -> *mut c_void {
    let (fmtfl, prec) = if this.is_null() {
        (0, 6usize)
    } else {
        let base = unsafe { &(*stream_ios::<u8>(this)).base };
        (base.fmtfl, base.prec.clamp(0, 64) as usize)
    };
    let ff = fmtfl & FLOATFIELD;
    let s = if ff == FIXED {
        format!("{val:.prec$}")
    } else if ff == SCIENTIFIC {
        if (fmtfl & UPPERCASE) != 0 {
            format!("{val:.prec$E}")
        } else {
            format!("{val:.prec$e}")
        }
    } else {
        format!("{val}")
    };
    unsafe { ostream_write_padded(this, &s) }
}

pub(super) unsafe extern "win64" fn ostream_char_shl_ptr(
    this: *mut c_void,
    val: *const c_void,
) -> *mut c_void {
    let s = format!("{:016X}", val as usize);
    unsafe { ostream_write_padded(this, &s) }
}
