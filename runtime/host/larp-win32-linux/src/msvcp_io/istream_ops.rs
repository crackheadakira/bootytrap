use super::*;

pub(super) unsafe extern "win64" fn istream_char_shr_i32(this: *mut c_void, out: *mut i32) -> *mut c_void {
    if this.is_null() || out.is_null() {
        return this;
    }
    unsafe {
        if !istream_char_ipfx(this, false) {
            return this;
        }
        let ios = stream_ios::<u8>(this);
        let sb = (*ios).mystrbuf;
        let base_flag = (*ios).base.fmtfl & BASEFIELD;
        let radix: u32 = match base_flag {
            HEX => 16,
            OCT => 8,
            _ => 10,
        };
        let mut neg = false;
        let first = sgetc_char(sb);
        if first == b'-' as i32 {
            neg = true;
            streambuf_char_sbumpc(sb);
        } else if first == b'+' as i32 {
            streambuf_char_sbumpc(sb);
        }
        let mut val: i64 = 0;
        let mut any = false;
        let mut eof = false;
        loop {
            let ch = sgetc_char(sb);
            if ch == CHAR_EOF {
                eof = true;
                break;
            }
            let Some(d) = (ch as u8 as char).to_digit(radix) else {
                break;
            };
            any = true;
            val = val.saturating_mul(radix as i64).saturating_add(d as i64);
            streambuf_char_sbumpc(sb);
        }
        if any {
            let signed = if neg { val.saturating_neg() } else { val };
            *out = signed.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            if eof {
                basic_ios_char_setstate(ios, EOFBIT, false);
            }
        } else {
            let mut st = FAILBIT;
            if eof {
                st |= EOFBIT;
            }
            basic_ios_char_setstate(ios, st, false);
        }
    }
    this
}

pub(super) unsafe extern "win64" fn istream_char_seekg_pos(
    this: *mut c_void,
    pos: *const Fpos,
) -> *mut c_void {
    if this.is_null() || pos.is_null() {
        return this;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        (*ios).base.mystate &= !EOFBIT;
        if !ios_base_fail(&raw const (*ios).base) && !(*ios).mystrbuf.is_null() {
            let mut res = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
            vcall_seekpos_char((*ios).mystrbuf, &raw mut res, pos, 1);
            if res.myoff == -1 && res.fpos == 0 {
                basic_ios_char_setstate(ios, FAILBIT, false);
            }
        }
    }
    this
}

pub(super) unsafe extern "win64" fn istream_char_seekg_off(
    this: *mut c_void,
    off: i64,
    way: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        (*ios).base.mystate &= !EOFBIT;
        if !ios_base_fail(&raw const (*ios).base) && !(*ios).mystrbuf.is_null() {
            let mut res = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
            vcall_seekoff_char((*ios).mystrbuf, &raw mut res, off, way, 1);
            if res.myoff == -1 && res.fpos == 0 {
                basic_ios_char_setstate(ios, FAILBIT, false);
            }
        }
    }
    this
}

pub(super) unsafe extern "win64" fn istream_char_tellg(this: *mut c_void, sret: *mut Fpos) -> *mut Fpos {
    if sret.is_null() {
        return sret;
    }
    unsafe {
        *sret = Fpos {
            myoff: -1,
            fpos: 0,
            mystate: 0,
        };
        if !this.is_null() {
            let ios = stream_ios::<u8>(this);
            if !ios_base_fail(&raw const (*ios).base) && !(*ios).mystrbuf.is_null() {
                vcall_seekoff_char((*ios).mystrbuf, sret, 0, 1, 1);
            }
        }
    }
    sret
}

pub(super) unsafe extern "win64" fn ostream_char_tellp(this: *mut c_void, sret: *mut Fpos) -> *mut Fpos {
    if sret.is_null() {
        return sret;
    }
    unsafe {
        *sret = Fpos {
            myoff: -1,
            fpos: 0,
            mystate: 0,
        };
        if !this.is_null() {
            let ios = stream_ios::<u8>(this);
            if !ios_base_fail(&raw const (*ios).base) && !(*ios).mystrbuf.is_null() {
                vcall_seekoff_char((*ios).mystrbuf, sret, 0, 1, 2);
            }
        }
    }
    sret
}
