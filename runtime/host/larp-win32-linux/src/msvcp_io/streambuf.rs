use super::*;

pub(super) unsafe extern "win64" fn streambuf_char_ctor(
    this: *mut BasicStreambuf<u8>,
) -> *mut BasicStreambuf<u8> {
    if !this.is_null() {
        unsafe {
            (*this).vftable = &raw const STREAMBUF_CHAR_VFTABLE.slots;
            (*this).plocale = alloc_owned_locale(ptr::null());
            init_streambuf_ptrs(this);
        }
    }
    this
}

pub(super) unsafe extern "win64" fn streambuf_wchar_ctor(
    this: *mut BasicStreambuf<u16>,
) -> *mut BasicStreambuf<u16> {
    if !this.is_null() {
        unsafe {
            (*this).vftable = &raw const STREAMBUF_WCHAR_VFTABLE.slots;
            (*this).plocale = alloc_owned_locale(ptr::null());
            init_streambuf_ptrs(this);
        }
    }
    this
}

pub(super) unsafe extern "win64" fn streambuf_char_dtor(this: *mut BasicStreambuf<u8>) {
    if is_plausible_ptr(this as usize) {
        unsafe {
            let ploc = (*this).plocale;
            (*this).plocale = ptr::null_mut();
            free_owned_locale(ploc);
        }
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_deleting_dtor(
    this: *mut BasicStreambuf<u8>,
    _flags: u32,
) -> *mut BasicStreambuf<u8> {
    unsafe { streambuf_char_dtor(this) };
    this
}

pub(super) unsafe extern "win64" fn streambuf_wchar_dtor(this: *mut BasicStreambuf<u16>) {
    if is_plausible_ptr(this as usize) {
        unsafe {
            let ploc = (*this).plocale;
            (*this).plocale = ptr::null_mut();
            free_owned_locale(ploc);
        }
    }
}

pub(super) unsafe extern "win64" fn streambuf_wchar_deleting_dtor(
    this: *mut BasicStreambuf<u16>,
    _flags: u32,
) -> *mut BasicStreambuf<u16> {
    unsafe { streambuf_wchar_dtor(this) };
    this
}

pub(super) unsafe extern "win64" fn streambuf_char_init(this: *mut BasicStreambuf<u8>) {
    if !this.is_null() {
        unsafe { init_streambuf_ptrs(this) };
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_lock(_this: *mut BasicStreambuf<u8>) {}
pub(super) unsafe extern "win64" fn streambuf_wchar_lock(_this: *mut BasicStreambuf<u16>) {}
pub(super) unsafe extern "win64" fn streambuf_char_unlock(_this: *mut BasicStreambuf<u8>) {}
pub(super) unsafe extern "win64" fn streambuf_wchar_unlock(_this: *mut BasicStreambuf<u16>) {}

pub(super) unsafe extern "win64" fn streambuf_char_overflow(_this: *mut BasicStreambuf<u8>, _ch: i32) -> i32 {
    CHAR_EOF
}

pub(super) unsafe extern "win64" fn streambuf_wchar_overflow(
    _this: *mut BasicStreambuf<u16>,
    _ch: u16,
) -> u16 {
    WCHAR_EOF
}

pub(super) unsafe extern "win64" fn streambuf_char_pbackfail(_this: *mut BasicStreambuf<u8>, _ch: i32) -> i32 {
    CHAR_EOF
}

pub(super) unsafe extern "win64" fn streambuf_wchar_pbackfail(
    _this: *mut BasicStreambuf<u16>,
    _ch: u16,
) -> u16 {
    WCHAR_EOF
}

pub(super) unsafe extern "win64" fn streambuf_char_showmanyc(_this: *mut BasicStreambuf<u8>) -> i64 {
    0
}

pub(super) unsafe extern "win64" fn streambuf_wchar_showmanyc(_this: *mut BasicStreambuf<u16>) -> i64 {
    0
}

pub(super) unsafe extern "win64" fn streambuf_char_underflow(_this: *mut BasicStreambuf<u8>) -> i32 {
    CHAR_EOF
}

pub(super) unsafe extern "win64" fn streambuf_wchar_underflow(_this: *mut BasicStreambuf<u16>) -> u16 {
    WCHAR_EOF
}

pub(super) unsafe extern "win64" fn streambuf_char_gninc(this: *mut BasicStreambuf<u8>) -> *mut u8 {
    unsafe {
        let cur = *(*this).ignext;
        *(*this).igcount -= 1;
        *(*this).ignext = cur.add(1);
        cur
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_pninc(this: *mut BasicStreambuf<u8>) -> *mut u8 {
    unsafe {
        let cur = *(*this).ipnext;
        *(*this).ipcount -= 1;
        *(*this).ipnext = cur.add(1);
        cur
    }
}

pub(super) unsafe extern "win64" fn streambuf_wchar_pninc(this: *mut BasicStreambuf<u16>) -> *mut u16 {
    unsafe {
        let cur = *(*this).ipnext;
        *(*this).ipcount -= 1;
        *(*this).ipnext = cur.add(1);
        cur
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_uflow(this: *mut BasicStreambuf<u8>) -> i32 {
    if unsafe { vcall_underflow_char(this) } == CHAR_EOF {
        CHAR_EOF
    } else {
        unsafe { *streambuf_char_gninc(this) as i32 }
    }
}

pub(super) unsafe extern "win64" fn streambuf_wchar_uflow(this: *mut BasicStreambuf<u16>) -> u16 {
    if unsafe { vcall_underflow_wchar(this) } == WCHAR_EOF {
        WCHAR_EOF
    } else {
        unsafe {
            let cur = *(*this).ignext;
            *(*this).igcount -= 1;
            *(*this).ignext = cur.add(1);
            *cur
        }
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_sbumpc(this: *mut BasicStreambuf<u8>) -> i32 {
    unsafe {
        if !(*(*this).ignext).is_null() && *(*this).igcount > 0 {
            *streambuf_char_gninc(this) as i32
        } else {
            vcall_uflow_char(this)
        }
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_sputc(this: *mut BasicStreambuf<u8>, ch: u8) -> i32 {
    unsafe {
        if !(*(*this).ipnext).is_null() && *(*this).ipcount > 0 {
            let p = streambuf_char_pninc(this);
            *p = ch;
            ch as i32
        } else {
            vcall_overflow_char(this, ch as i32)
        }
    }
}

pub(super) unsafe extern "win64" fn streambuf_wchar_sputc(this: *mut BasicStreambuf<u16>, ch: u16) -> u16 {
    unsafe {
        if !(*(*this).ipnext).is_null() && *(*this).ipcount > 0 {
            let p = streambuf_wchar_pninc(this);
            *p = ch;
            ch
        } else {
            vcall_overflow_wchar(this, ch)
        }
    }
}

pub(super) unsafe extern "win64" fn streambuf_char_xsgetn(
    this: *mut BasicStreambuf<u8>,
    mut dst: *mut u8,
    mut count: i64,
) -> i64 {
    let mut copied = 0i64;
    while count > 0 {
        let avail = unsafe {
            if (*(*this).ignext).is_null() {
                0
            } else {
                (*(*this).igcount).max(0) as i64
            }
        };
        if avail > 0 {
            let n = avail.min(count) as usize;
            unsafe {
                ptr::copy_nonoverlapping(*(*this).ignext, dst, n);
                *(*this).ignext = (*(*this).ignext).add(n);
                *(*this).igcount -= n as i32;
                dst = dst.add(n);
            }
            count -= n as i64;
            copied += n as i64;
        } else {
            let ch = unsafe { vcall_uflow_char(this) };
            if ch == CHAR_EOF {
                break;
            }
            unsafe {
                *dst = ch as u8;
                dst = dst.add(1);
            }
            count -= 1;
            copied += 1;
        }
    }
    copied
}

pub(super) unsafe extern "win64" fn streambuf_wchar_xsgetn(
    this: *mut BasicStreambuf<u16>,
    mut dst: *mut u16,
    mut count: i64,
) -> i64 {
    let mut copied = 0i64;
    while count > 0 {
        let avail = unsafe {
            if (*(*this).ignext).is_null() {
                0
            } else {
                (*(*this).igcount).max(0) as i64
            }
        };
        if avail > 0 {
            let n = avail.min(count) as usize;
            unsafe {
                ptr::copy_nonoverlapping(*(*this).ignext, dst, n);
                *(*this).ignext = (*(*this).ignext).add(n);
                *(*this).igcount -= n as i32;
                dst = dst.add(n);
            }
            count -= n as i64;
            copied += n as i64;
        } else {
            let ch = unsafe { vcall_uflow_wchar(this) };
            if ch == WCHAR_EOF {
                break;
            }
            unsafe {
                *dst = ch;
                dst = dst.add(1);
            }
            count -= 1;
            copied += 1;
        }
    }
    copied
}

pub(super) unsafe extern "win64" fn streambuf_char_xsputn(
    this: *mut BasicStreambuf<u8>,
    mut src: *const u8,
    mut count: i64,
) -> i64 {
    let mut written = 0i64;
    while count > 0 {
        let avail = unsafe {
            if (*(*this).ipnext).is_null() {
                0
            } else {
                (*(*this).ipcount).max(0) as i64
            }
        };
        if avail > 0 {
            let n = avail.min(count) as usize;
            unsafe {
                ptr::copy_nonoverlapping(src, *(*this).ipnext, n);
                *(*this).ipnext = (*(*this).ipnext).add(n);
                *(*this).ipcount -= n as i32;
                src = src.add(n);
            }
            count -= n as i64;
            written += n as i64;
        } else {
            let ch = unsafe { *src as i32 };
            if unsafe { vcall_overflow_char(this, ch) } == CHAR_EOF {
                break;
            }
            unsafe { src = src.add(1) };
            count -= 1;
            written += 1;
        }
    }
    written
}

pub(super) unsafe extern "win64" fn streambuf_wchar_xsputn(
    this: *mut BasicStreambuf<u16>,
    mut src: *const u16,
    mut count: i64,
) -> i64 {
    let mut written = 0i64;
    while count > 0 {
        let avail = unsafe {
            if (*(*this).ipnext).is_null() {
                0
            } else {
                (*(*this).ipcount).max(0) as i64
            }
        };
        if avail > 0 {
            let n = avail.min(count) as usize;
            unsafe {
                ptr::copy_nonoverlapping(src, *(*this).ipnext, n);
                *(*this).ipnext = (*(*this).ipnext).add(n);
                *(*this).ipcount -= n as i32;
                src = src.add(n);
            }
            count -= n as i64;
            written += n as i64;
        } else {
            let ch = unsafe { *src };
            if unsafe { vcall_overflow_wchar(this, ch) } == WCHAR_EOF {
                break;
            }
            unsafe { src = src.add(1) };
            count -= 1;
            written += 1;
        }
    }
    written
}

pub(super) unsafe extern "win64" fn streambuf_char_seekoff(
    _this: *mut BasicStreambuf<u8>,
    sret: *mut Fpos,
    _off: i64,
    _way: i32,
    _mode: i32,
) -> *mut Fpos {
    if !sret.is_null() {
        unsafe {
            *sret = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
        }
    }
    sret
}

pub(super) unsafe extern "win64" fn streambuf_wchar_seekoff(
    _this: *mut BasicStreambuf<u16>,
    sret: *mut Fpos,
    _off: i64,
    _way: i32,
    _mode: i32,
) -> *mut Fpos {
    if !sret.is_null() {
        unsafe {
            *sret = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
        }
    }
    sret
}

pub(super) unsafe extern "win64" fn streambuf_char_seekpos(
    _this: *mut BasicStreambuf<u8>,
    sret: *mut Fpos,
    _pos: *const Fpos,
    _mode: i32,
) -> *mut Fpos {
    if !sret.is_null() {
        unsafe {
            *sret = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
        }
    }
    sret
}

pub(super) unsafe extern "win64" fn streambuf_wchar_seekpos(
    _this: *mut BasicStreambuf<u16>,
    sret: *mut Fpos,
    _pos: *const Fpos,
    _mode: i32,
) -> *mut Fpos {
    if !sret.is_null() {
        unsafe {
            *sret = Fpos {
                myoff: -1,
                fpos: 0,
                mystate: 0,
            };
        }
    }
    sret
}

pub(super) unsafe extern "win64" fn streambuf_char_setbuf(
    this: *mut BasicStreambuf<u8>,
    _buf: *mut u8,
    _count: i64,
) -> *mut BasicStreambuf<u8> {
    this
}

pub(super) unsafe extern "win64" fn streambuf_wchar_setbuf(
    this: *mut BasicStreambuf<u16>,
    _buf: *mut u16,
    _count: i64,
) -> *mut BasicStreambuf<u16> {
    this
}

pub(super) unsafe extern "win64" fn streambuf_char_sync(_this: *mut BasicStreambuf<u8>) -> i32 {
    0
}

pub(super) unsafe extern "win64" fn streambuf_wchar_sync(_this: *mut BasicStreambuf<u16>) -> i32 {
    0
}

pub(super) unsafe extern "win64" fn streambuf_char_imbue(
    _this: *mut BasicStreambuf<u8>,
    _loc: *const StdLocale,
) {
}

pub(super) unsafe extern "win64" fn streambuf_wchar_imbue(
    _this: *mut BasicStreambuf<u16>,
    _loc: *const StdLocale,
) {
}

pub(super) unsafe extern "win64" fn streambuf_char_getloc(
    this: *const BasicStreambuf<u8>,
    sret: *mut StdLocale,
) -> *mut StdLocale {
    if is_plausible_ptr(sret as usize) {
        let ptr_imp = if is_plausible_ptr(this as usize) {
            let ploc = unsafe { (*this).plocale };
            if is_owned_locale(ploc) {
                unsafe { (*ploc).ptr }
            } else {
                crate::msvcp_misc::global_locale_ptr()
            }
        } else {
            crate::msvcp_misc::global_locale_ptr()
        };
        unsafe {
            locimp_incref(ptr_imp);
            (*sret)._pad_base = 0;
            (*sret).ptr = ptr_imp;
        }
    }
    sret
}
