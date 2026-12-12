use super::*;

pub(super) unsafe fn sgetc_char(sb: *mut BasicStreambuf<u8>) -> i32 {
    unsafe {
        if !(*(*sb).ignext).is_null() && *(*sb).igcount > 0 {
            *(*(*sb).ignext) as i32
        } else {
            vcall_underflow_char(sb)
        }
    }
}

pub(super) unsafe extern "win64" fn istream_char_ipfx(this: *mut c_void, noskip: bool) -> bool {
    if this.is_null() {
        return false;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        if (*ios).base.mystate != GOODBIT {
            basic_ios_char_setstate(ios, FAILBIT, false);
            return false;
        }
        if !(*ios).tiestr.is_null() {
            ostream_char_flush((*ios).tiestr);
        }
        if !noskip && ((*ios).base.fmtfl & SKIPWS) != 0 {
            let sb = (*ios).mystrbuf;
            if sb.is_null() {
                basic_ios_char_setstate(ios, BADBIT | FAILBIT, false);
                return false;
            }
            loop {
                let ch = sgetc_char(sb);
                if ch == CHAR_EOF {
                    basic_ios_char_setstate(ios, EOFBIT | FAILBIT, false);
                    return false;
                }
                if matches!(ch as u8, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C) {
                    streambuf_char_sbumpc(sb);
                } else {
                    break;
                }
            }
        }
        (*ios).base.mystate == GOODBIT
    }
}

pub(super) unsafe extern "win64" fn istream_char_read(
    this: *mut c_void,
    dst: *mut u8,
    count: i64,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        *((this as *mut u8).add(8) as *mut i64) = 0;
        let ios = stream_ios::<u8>(this);
        if istream_char_ipfx(this, true) && count > 0 {
            let sb = (*ios).mystrbuf;
            let got = if sb.is_null() {
                0
            } else {
                vcall_xsgetn_char(sb, dst, count)
            };
            *((this as *mut u8).add(8) as *mut i64) = got;
            if got < count {
                basic_ios_char_setstate(ios, EOFBIT | FAILBIT, false);
            }
        }
    }
    this
}

pub(super) unsafe extern "win64" fn ostream_char_write(
    this: *mut c_void,
    src: *const u8,
    count: i64,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        if (*ios).base.mystate == GOODBIT && count > 0 {
            let sb = (*ios).mystrbuf;
            let written = if sb.is_null() {
                0
            } else {
                vcall_xsputn_char(sb, src, count)
            };
            if written != count {
                basic_ios_char_setstate(ios, BADBIT, false);
            }
        }
        ostream_char_osfx(this);
    }
    this
}

pub(super) unsafe fn ostream_write_padded(this: *mut c_void, text: &str) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        if (*ios).base.mystate != GOODBIT {
            basic_ios_char_setstate(ios, BADBIT, false);
            return this;
        }
        let sb = (*ios).mystrbuf;
        if sb.is_null() {
            basic_ios_char_setstate(ios, BADBIT, false);
            return this;
        }
        let bytes = text.as_bytes();
        let wide = (*ios).base.wide.max(0) as usize;
        (*ios).base.wide = 0;
        let pad = wide.saturating_sub(bytes.len());
        let left_align = ((*ios).base.fmtfl & ADJUSTFIELD) == LEFT;
        let fill = (*ios).fillch;

        let mut ok = true;
        if !left_align {
            for _ in 0..pad {
                if streambuf_char_sputc(sb, fill) == CHAR_EOF {
                    ok = false;
                    break;
                }
            }
        }
        if ok && !bytes.is_empty() {
            let w = vcall_xsputn_char(sb, bytes.as_ptr(), bytes.len() as i64);
            if w != bytes.len() as i64 {
                ok = false;
            }
        }
        if ok && left_align {
            for _ in 0..pad {
                if streambuf_char_sputc(sb, fill) == CHAR_EOF {
                    ok = false;
                    break;
                }
            }
        }
        if !ok {
            basic_ios_char_setstate(ios, BADBIT, false);
        }
        ostream_char_osfx(this);
    }
    this
}
