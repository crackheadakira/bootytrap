use super::*;

#[inline]
pub(super) unsafe fn stream_ios<T>(stream: *mut c_void) -> *mut BasicIos<T> {
    let vbptr = unsafe { *(stream as *const *const i32) };
    let vb_offset = unsafe { *vbptr.add(1) as isize };
    unsafe { (stream as *mut u8).offset(vb_offset) as *mut BasicIos<T> }
}

#[inline]
pub(super) unsafe fn vcall_overflow_char(sb: *mut BasicStreambuf<u8>, ch: i32) -> i32 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>, i32) -> i32 =
        unsafe { std::mem::transmute((*(*sb).vftable)[3]) };
    unsafe { f(sb, ch) }
}

#[inline]
pub(super) unsafe fn vcall_overflow_wchar(sb: *mut BasicStreambuf<u16>, ch: u16) -> u16 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u16>, u16) -> u16 =
        unsafe { std::mem::transmute((*(*sb).vftable)[3]) };
    unsafe { f(sb, ch) }
}

#[inline]
pub(super) unsafe fn vcall_underflow_char(sb: *mut BasicStreambuf<u8>) -> i32 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>) -> i32 =
        unsafe { std::mem::transmute((*(*sb).vftable)[6]) };
    unsafe { f(sb) }
}

#[inline]
pub(super) unsafe fn vcall_underflow_wchar(sb: *mut BasicStreambuf<u16>) -> u16 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u16>) -> u16 =
        unsafe { std::mem::transmute((*(*sb).vftable)[6]) };
    unsafe { f(sb) }
}

#[inline]
pub(super) unsafe fn vcall_uflow_char(sb: *mut BasicStreambuf<u8>) -> i32 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>) -> i32 =
        unsafe { std::mem::transmute((*(*sb).vftable)[7]) };
    unsafe { f(sb) }
}

#[inline]
pub(super) unsafe fn vcall_uflow_wchar(sb: *mut BasicStreambuf<u16>) -> u16 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u16>) -> u16 =
        unsafe { std::mem::transmute((*(*sb).vftable)[7]) };
    unsafe { f(sb) }
}

#[inline]
pub(super) unsafe fn vcall_xsgetn_char(sb: *mut BasicStreambuf<u8>, dst: *mut u8, count: i64) -> i64 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>, *mut u8, i64) -> i64 =
        unsafe { std::mem::transmute((*(*sb).vftable)[8]) };
    unsafe { f(sb, dst, count) }
}

#[inline]
pub(super) unsafe fn vcall_xsputn_char(sb: *mut BasicStreambuf<u8>, src: *const u8, count: i64) -> i64 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<u8>, *const u8, i64) -> i64 =
        unsafe { std::mem::transmute((*(*sb).vftable)[9]) };
    unsafe { f(sb, src, count) }
}

#[inline]
pub(super) unsafe fn vcall_seekoff_char(
    sb: *mut BasicStreambuf<u8>,
    sret: *mut Fpos,
    off: i64,
    way: i32,
    mode: i32,
) -> *mut Fpos {
    let f: unsafe extern "win64" fn(
        *mut BasicStreambuf<u8>,
        *mut Fpos,
        i64,
        i32,
        i32,
    ) -> *mut Fpos = unsafe { std::mem::transmute((*(*sb).vftable)[10]) };
    unsafe { f(sb, sret, off, way, mode) }
}

#[inline]
pub(super) unsafe fn vcall_seekpos_char(
    sb: *mut BasicStreambuf<u8>,
    sret: *mut Fpos,
    pos: *const Fpos,
    mode: i32,
) -> *mut Fpos {
    let f: unsafe extern "win64" fn(
        *mut BasicStreambuf<u8>,
        *mut Fpos,
        *const Fpos,
        i32,
    ) -> *mut Fpos = unsafe { std::mem::transmute((*(*sb).vftable)[11]) };
    unsafe { f(sb, sret, pos, mode) }
}

#[inline]
pub(super) unsafe fn vcall_sync<T>(sb: *mut BasicStreambuf<T>) -> i32 {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<T>) -> i32 =
        unsafe { std::mem::transmute((*(*sb).vftable)[13]) };
    unsafe { f(sb) }
}

#[inline]
pub(super) unsafe fn vcall_imbue<T>(sb: *mut BasicStreambuf<T>, loc: *const StdLocale) {
    let f: unsafe extern "win64" fn(*mut BasicStreambuf<T>, *const StdLocale) =
        unsafe { std::mem::transmute((*(*sb).vftable)[14]) };
    unsafe { f(sb, loc) }
}

pub(super) unsafe fn init_streambuf_ptrs<T>(sb: *mut BasicStreambuf<T>) {
    unsafe {
        (*sb).gfirst = ptr::null_mut();
        (*sb).pfirst = ptr::null_mut();
        (*sb).gnext = ptr::null_mut();
        (*sb).pnext = ptr::null_mut();
        (*sb).gcount = 0;
        (*sb).pcount = 0;
        (*sb).igfirst = &raw mut (*sb).gfirst;
        (*sb).ipfirst = &raw mut (*sb).pfirst;
        (*sb).ignext = &raw mut (*sb).gnext;
        (*sb).ipnext = &raw mut (*sb).pnext;
        (*sb).igcount = &raw mut (*sb).gcount;
        (*sb).ipcount = &raw mut (*sb).pcount;
    }
}

pub(super) unsafe fn init_ios_base_fields(ios: *mut IosBase) {
    unsafe {
        (*ios).stdstr = 0;
        (*ios).mystate = GOODBIT;
        (*ios).except = GOODBIT;
        (*ios).fmtfl = SKIPWS | 0x0200;
        (*ios)._pad0 = 0;
        (*ios).prec = 6;
        (*ios).wide = 0;
        (*ios).arr = ptr::null_mut();
        (*ios).calls = ptr::null_mut();
        (*ios).ploc = alloc_owned_locale(ptr::null());
    }
}

pub(super) unsafe fn destroy_ios_base(ios: *mut IosBase) {
    if !is_plausible_ptr(ios as usize) {
        return;
    }
    unsafe {
        let ploc = (*ios).ploc;
        (*ios).ploc = ptr::null_mut();
        free_owned_locale(ploc);
    }
}
