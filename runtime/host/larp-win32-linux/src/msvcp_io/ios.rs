use super::*;

pub(super) unsafe extern "win64" fn ios_base_ctor(this: *mut IosBase) -> *mut IosBase {
    if !this.is_null() {
        unsafe {
            (*this).vftable = &raw const IOS_BASE_VFTABLE.slots;
            init_ios_base_fields(this);
        }
    }
    this
}

pub(super) unsafe extern "win64" fn ios_base_dtor(this: *mut IosBase) {
    unsafe { destroy_ios_base(this) };
}

pub(super) unsafe extern "win64" fn ios_base_deleting_dtor(this: *mut IosBase, _flags: u32) -> *mut IosBase {
    unsafe { destroy_ios_base(this) };
    this
}

pub(super) unsafe extern "win64" fn ios_base_dtor_static(this: *mut IosBase) {
    unsafe { destroy_ios_base(this) };
}

pub(super) unsafe extern "win64" fn ios_base_good(this: *const IosBase) -> bool {
    !this.is_null() && unsafe { (*this).mystate == GOODBIT }
}

pub(super) unsafe extern "win64" fn ios_base_fail(this: *const IosBase) -> bool {
    !this.is_null() && unsafe { ((*this).mystate & (FAILBIT | BADBIT)) != 0 }
}

pub(super) unsafe extern "win64" fn ios_base_getloc(
    this: *const IosBase,
    sret: *mut StdLocale,
) -> *mut StdLocale {
    if is_plausible_ptr(sret as usize) {
        let ptr_imp = if is_plausible_ptr(this as usize) {
            let ploc = unsafe { (*this).ploc };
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

pub(super) unsafe extern "win64" fn basic_ios_char_ctor(this: *mut BasicIos<u8>) -> *mut BasicIos<u8> {
    if !this.is_null() {
        unsafe {
            (*this).base.vftable = &raw const BASIC_IOS_CHAR_VFTABLE.slots;
            init_ios_base_fields(&raw mut (*this).base);
            (*this).mystrbuf = ptr::null_mut();
            (*this).tiestr = ptr::null_mut();
            (*this).fillch = b' ';
        }
    }
    this
}

pub(super) unsafe extern "win64" fn basic_ios_char_dtor(this: *mut BasicIos<u8>) {
    if !this.is_null() {
        unsafe { destroy_ios_base(&raw mut (*this).base) };
    }
}

pub(super) unsafe extern "win64" fn basic_ios_char_deleting_dtor(
    this: *mut BasicIos<u8>,
    _flags: u32,
) -> *mut BasicIos<u8> {
    if !this.is_null() {
        unsafe { destroy_ios_base(&raw mut (*this).base) };
    }
    this
}

pub(super) unsafe extern "win64" fn basic_ios_wchar_dtor(this: *mut BasicIos<u16>) {
    if !this.is_null() {
        unsafe { destroy_ios_base(&raw mut (*this).base) };
    }
}

pub(super) unsafe extern "win64" fn basic_ios_wchar_deleting_dtor(
    this: *mut BasicIos<u16>,
    _flags: u32,
) -> *mut BasicIos<u16> {
    if !this.is_null() {
        unsafe { destroy_ios_base(&raw mut (*this).base) };
    }
    this
}

pub(super) unsafe extern "win64" fn basic_ios_char_init(
    this: *mut BasicIos<u8>,
    strbuf: *mut BasicStreambuf<u8>,
    _is_std: bool,
) {
    if this.is_null() {
        return;
    }
    unsafe {
        if !is_owned_locale((*this).base.ploc) {
            init_ios_base_fields(&raw mut (*this).base);
        }
        (*this).mystrbuf = strbuf;
        (*this).tiestr = ptr::null_mut();
        (*this).fillch = b' ';
        (*this).base.mystate = if strbuf.is_null() { BADBIT } else { GOODBIT };
    }
}

pub(super) unsafe fn basic_ios_wchar_init_internal(
    this: *mut BasicIos<u16>,
    strbuf: *mut BasicStreambuf<u16>,
) {
    if this.is_null() {
        return;
    }
    unsafe {
        if !is_owned_locale((*this).base.ploc) {
            init_ios_base_fields(&raw mut (*this).base);
        }
        (*this).mystrbuf = strbuf;
        (*this).tiestr = ptr::null_mut();
        (*this).fillch = b' ' as u16;
        (*this).base.mystate = if strbuf.is_null() { BADBIT } else { GOODBIT };
    }
}

pub(super) unsafe extern "win64" fn basic_ios_char_clear(this: *mut BasicIos<u8>, state: i32, _reraise: bool) {
    if this.is_null() {
        return;
    }
    unsafe {
        let mut st = state & 0x17;
        if (*this).mystrbuf.is_null() {
            st |= BADBIT;
        }
        (*this).base.mystate = st;
    }
}

pub(super) unsafe extern "win64" fn basic_ios_char_setstate(
    this: *mut BasicIos<u8>,
    state: i32,
    reraise: bool,
) {
    if this.is_null() {
        return;
    }
    let cur = unsafe { (*this).base.mystate };
    unsafe { basic_ios_char_clear(this, cur | state, reraise) };
}

pub(super) unsafe extern "win64" fn basic_ios_wchar_setstate(
    this: *mut BasicIos<u16>,
    state: i32,
    _reraise: bool,
) {
    if this.is_null() {
        return;
    }
    unsafe {
        let mut st = ((*this).base.mystate | state) & 0x17;
        if (*this).mystrbuf.is_null() {
            st |= BADBIT;
        }
        (*this).base.mystate = st;
    }
}

pub(super) unsafe extern "win64" fn basic_ios_char_imbue(
    this: *mut BasicIos<u8>,
    sret: *mut StdLocale,
    new_loc: *const StdLocale,
) -> *mut StdLocale {
    let old_ptr = if is_plausible_ptr(this as usize) {
        let ploc = unsafe { (*this).base.ploc };
        if is_owned_locale(ploc) {
            unsafe { (*ploc).ptr }
        } else {
            crate::msvcp_misc::global_locale_ptr()
        }
    } else {
        crate::msvcp_misc::global_locale_ptr()
    };
    if is_plausible_ptr(sret as usize) {
        unsafe {
            locimp_incref(old_ptr);
            (*sret)._pad_base = 0;
            (*sret).ptr = old_ptr;
        }
    }
    if is_plausible_ptr(this as usize) && is_plausible_ptr(new_loc as usize) {
        unsafe {
            let next_ptr = (*new_loc).ptr;
            let ploc = (*this).base.ploc;
            if is_owned_locale(ploc) {
                locimp_incref(next_ptr);
                let prev = (*ploc).ptr;
                (*ploc).ptr = next_ptr;
                locimp_decref(prev);
            } else {
                (*this).base.ploc = alloc_owned_locale(new_loc);
            }
            let sb = (*this).mystrbuf;
            if is_plausible_ptr(sb as usize) {
                let sb_ploc = (*sb).plocale;
                if is_owned_locale(sb_ploc) {
                    locimp_incref(next_ptr);
                    let prev_sb = (*sb_ploc).ptr;
                    (*sb_ploc).ptr = next_ptr;
                    locimp_decref(prev_sb);
                }
                vcall_imbue(sb, new_loc);
            }
        }
    }
    sret
}
