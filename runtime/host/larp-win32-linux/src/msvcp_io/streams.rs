use super::*;

pub(super) unsafe extern "win64" fn streambuf_char_eback(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe { *(*this).igfirst }
}

pub(super) unsafe extern "win64" fn streambuf_char_gptr(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe { *(*this).ignext }
}

pub(super) unsafe extern "win64" fn streambuf_char_egptr(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe {
        let p = *(*this).ignext;
        if p.is_null() {
            ptr::null_mut()
        } else {
            p.offset(*(*this).igcount as isize)
        }
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_pptr(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe { *(*this).ipnext }
}

pub(super) unsafe extern "win64" fn streambuf_char_epptr(this: *const BasicStreambuf<u8>) -> *mut u8 {
    unsafe {
        let p = *(*this).ipnext;
        if p.is_null() {
            ptr::null_mut()
        } else {
            p.offset(*(*this).ipcount as isize)
        }
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_gbump(this: *mut BasicStreambuf<u8>, off: i32) {
    unsafe {
        *(*this).igcount -= off;
        *(*this).ignext = (*(*this).ignext).offset(off as isize);
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_setg(
    this: *mut BasicStreambuf<u8>,
    first: *mut u8,
    next: *mut u8,
    last: *mut u8,
) {
    unsafe {
        *(*this).igfirst = first;
        *(*this).ignext = next;
        *(*this).igcount = if next.is_null() || last.is_null() {
            0
        } else {
            last.offset_from(next) as i32
        };
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_setp2(
    this: *mut BasicStreambuf<u8>,
    first: *mut u8,
    last: *mut u8,
) {
    unsafe {
        *(*this).ipfirst = first;
        *(*this).ipnext = first;
        *(*this).ipcount = if first.is_null() || last.is_null() {
            0
        } else {
            last.offset_from(first) as i32
        };
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_setp3(
    this: *mut BasicStreambuf<u8>,
    first: *mut u8,
    next: *mut u8,
    last: *mut u8,
) {
    unsafe {
        *(*this).ipfirst = first;
        *(*this).ipnext = next;
        *(*this).ipcount = if next.is_null() || last.is_null() {
            0
        } else {
            last.offset_from(next) as i32
        };
    }
}

pub(super) unsafe extern "win64" fn istream_char_ctor(
    this: *mut c_void,
    strbuf: *mut BasicStreambuf<u8>,
    is_std: bool,
    is_most_derived: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        if is_most_derived != 0 {
            *(this as *mut *const i32) = ISTREAM_VBTABLE.as_ptr();
            let ios = (this as *mut u8).add(0x18) as *mut BasicIos<u8>;
            ptr::write_bytes(ios, 0, 1);
            (*ios).base.vftable = &raw const BASIC_IOS_CHAR_VFTABLE.slots;
        }
        *((this as *mut u8).add(8) as *mut i64) = 0;
        let ios = stream_ios::<u8>(this);
        basic_ios_char_init(ios, strbuf, is_std);
    }
    this
}

pub(super) unsafe extern "win64" fn ostream_char_ctor(
    this: *mut c_void,
    strbuf: *mut BasicStreambuf<u8>,
    is_std: bool,
    is_most_derived: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        if is_most_derived != 0 {
            *(this as *mut *const i32) = OSTREAM_VBTABLE.as_ptr();
            let ios = (this as *mut u8).add(0x10) as *mut BasicIos<u8>;
            ptr::write_bytes(ios, 0, 1);
            (*ios).base.vftable = &raw const BASIC_IOS_CHAR_VFTABLE.slots;
        }
        let ios = stream_ios::<u8>(this);
        basic_ios_char_init(ios, strbuf, is_std);
    }
    this
}

pub(super) unsafe extern "win64" fn iostream_char_ctor(
    this: *mut c_void,
    strbuf: *mut BasicStreambuf<u8>,
    is_most_derived: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        if is_most_derived != 0 {
            *(this as *mut *const i32) = IOSTREAM_ISTREAM_VBTABLE.as_ptr();
            *((this as *mut u8).add(0x10) as *mut *const i32) = IOSTREAM_OSTREAM_VBTABLE.as_ptr();
            let ios = (this as *mut u8).add(0x20) as *mut BasicIos<u8>;
            ptr::write_bytes(ios, 0, 1);
            (*ios).base.vftable = &raw const BASIC_IOS_CHAR_VFTABLE.slots;
        }
        *((this as *mut u8).add(8) as *mut i64) = 0;
        let ios = stream_ios::<u8>(this);
        basic_ios_char_init(ios, strbuf, false);
    }
    this
}

pub(super) unsafe extern "win64" fn iostream_wchar_ctor(
    this: *mut c_void,
    strbuf: *mut BasicStreambuf<u16>,
    is_most_derived: i32,
) -> *mut c_void {
    if this.is_null() {
        return this;
    }
    unsafe {
        if is_most_derived != 0 {
            *(this as *mut *const i32) = IOSTREAM_ISTREAM_VBTABLE.as_ptr();
            *((this as *mut u8).add(0x10) as *mut *const i32) = IOSTREAM_OSTREAM_VBTABLE.as_ptr();
            let ios = (this as *mut u8).add(0x20) as *mut BasicIos<u16>;
            ptr::write_bytes(ios, 0, 1);
            (*ios).base.vftable = &raw const BASIC_IOS_WCHAR_VFTABLE.slots;
        }
        *((this as *mut u8).add(8) as *mut i64) = 0;
        let ios = stream_ios::<u16>(this);
        basic_ios_wchar_init_internal(ios, strbuf);
    }
    this
}

pub(super) unsafe extern "win64" fn istream_char_dtor(_this: *mut c_void) {}
pub(super) unsafe extern "win64" fn ostream_char_dtor(_this: *mut c_void) {}
pub(super) unsafe extern "win64" fn iostream_char_dtor(_this: *mut c_void) {}
pub(super) unsafe extern "win64" fn iostream_wchar_dtor(_this: *mut c_void) {}

pub(super) unsafe extern "win64" fn ostream_char_flush(this: *mut c_void) -> *mut c_void {
    if !this.is_null() {
        unsafe {
            let ios = stream_ios::<u8>(this);
            let sb = (*ios).mystrbuf;
            if !sb.is_null() && vcall_sync(sb) == -1 {
                basic_ios_char_setstate(ios, BADBIT, false);
            }
        }
    }
    this
}

pub(super) unsafe extern "win64" fn ostream_wchar_flush(this: *mut c_void) -> *mut c_void {
    if !this.is_null() {
        unsafe {
            let ios = stream_ios::<u16>(this);
            let sb = (*ios).mystrbuf;
            if !sb.is_null() && vcall_sync(sb) == -1 {
                basic_ios_wchar_setstate(ios, BADBIT, false);
            }
        }
    }
    this
}

pub(super) unsafe extern "win64" fn ostream_char_osfx(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    unsafe {
        let ios = stream_ios::<u8>(this);
        if (*ios).base.mystate == GOODBIT && ((*ios).base.fmtfl & UNITBUF) != 0 {
            let sb = (*ios).mystrbuf;
            if !sb.is_null() && vcall_sync(sb) == -1 {
                basic_ios_char_setstate(ios, BADBIT, false);
            }
        }
    }
}

pub(super) unsafe extern "win64" fn ostream_wchar_osfx(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    unsafe {
        let ios = stream_ios::<u16>(this);
        if (*ios).base.mystate == GOODBIT && ((*ios).base.fmtfl & UNITBUF) != 0 {
            let sb = (*ios).mystrbuf;
            if !sb.is_null() && vcall_sync(sb) == -1 {
                basic_ios_wchar_setstate(ios, BADBIT, false);
            }
        }
    }
}
