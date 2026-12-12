use std::ffi::{CStr, c_char, c_void};
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, AtomicUsize, Ordering};

use crate::msvcp_io::DummyRttiLocator;
use crate::msvcp_sync::{Lockit, lockit_acquire, lockit_release};

const CODECVT_NOCONV: i32 = 3;
const X_CTYPE: usize = 2;

static MISC_RTTI_LOCATOR: DummyRttiLocator = DummyRttiLocator {
    signature: 1,
    offset: 0,
    cd_offset: 0,
    type_desc_rva: 0,
    class_desc_rva: 0,
    self_rva: 0,
};

#[repr(C)]
struct VftableWithRtti<const N: usize> {
    rtti: *const DummyRttiLocator,
    slots: [*const c_void; N],
}

unsafe impl<const N: usize> Sync for VftableWithRtti<N> {}

#[repr(C)]
pub struct Facet {
    pub vftable: *const *const c_void,
    pub refs: AtomicU32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<Facet>() == 16);
    assert!(offset_of!(Facet, vftable) == 0x00);
    assert!(offset_of!(Facet, refs) == 0x08);
};

#[repr(C)]
pub struct Yarn<T> {
    pub myptr: *mut T,
    pub nuls: T,
}

const _: () = {
    assert!(size_of::<Yarn<u8>>() == 16);
    assert!(size_of::<Yarn<u16>>() == 16);
};

#[repr(C)]
pub struct Locimp {
    pub facet: Facet,
    pub facetvec: *mut *mut Facet,
    pub facetcount: usize,
    pub catmask: i32,
    pub xparent: bool,
    pub _pad: [u8; 3],
    pub name: Yarn<u8>,
}

const _: () = {
    assert!(offset_of!(Locimp, facetvec) == 0x10);
    assert!(offset_of!(Locimp, facetcount) == 0x18);
};

#[repr(C)]
pub struct StdLocale {
    pub _pad_base: usize,
    pub ptr: *mut Locimp,
}

const _: () = {
    assert!(size_of::<StdLocale>() == 16);
    assert!(offset_of!(StdLocale, ptr) == 0x08);
};

unsafe impl Sync for StdLocale {}

#[repr(C)]
pub struct Locinfo {
    pub lock: Lockit,
    pub _pad: u32,
    pub days: Yarn<u8>,
    pub months: Yarn<u8>,
    pub w_days: Yarn<u16>,
    pub w_months: Yarn<u16>,
    pub oldlocname: Yarn<u8>,
    pub newlocname: Yarn<u8>,
}

const _: () = {
    assert!(size_of::<Locinfo>() == 104);
    assert!(offset_of!(Locinfo, lock) == 0x00);
    assert!(offset_of!(Locinfo, days) == 0x08);
    assert!(offset_of!(Locinfo, newlocname) == 0x58);
};

#[repr(C)]
pub struct Cvtvec {
    pub page: u32,
    pub mbcurmax: u32,
    pub isclocale: i32,
    pub isleadbyte: [u8; 32],
}

const _: () = assert!(size_of::<Cvtvec>() == 44);

#[repr(C)]
pub struct LocaleId {
    pub id: AtomicUsize,
}

static ID_CNT: AtomicI32 = AtomicI32::new(0);
static CODECVT_CHAR_ID: LocaleId = LocaleId {
    id: AtomicUsize::new(0),
};
static CTYPE_WCHAR_ID: LocaleId = LocaleId {
    id: AtomicUsize::new(0),
};

static GLOBAL_LOCIMP: AtomicPtr<Locimp> = AtomicPtr::new(ptr::null_mut());
static CLASSIC_LOCIMP: AtomicPtr<Locimp> = AtomicPtr::new(ptr::null_mut());
static CLASSIC_LOCALE_PTR: AtomicPtr<StdLocale> = AtomicPtr::new(ptr::null_mut());

static LOCIMP_VFTABLE: VftableWithRtti<3> = VftableWithRtti {
    rtti: &raw const MISC_RTTI_LOCATOR,
    slots: [
        locimp_deleting_dtor as *const c_void,
        facet_incref as *const c_void,
        facet_decref as *const c_void,
    ],
};

static CODECVT_CHAR_VFTABLE: VftableWithRtti<10> = VftableWithRtti {
    rtti: &raw const MISC_RTTI_LOCATOR,
    slots: [
        facet_deleting_dtor as *const c_void,
        facet_incref as *const c_void,
        facet_decref as *const c_void,
        codecvt_do_always_noconv as *const c_void,
        codecvt_do_max_length as *const c_void,
        codecvt_do_encoding as *const c_void,
        codecvt_do_in as *const c_void,
        codecvt_do_out as *const c_void,
        codecvt_do_unshift as *const c_void,
        codecvt_do_length as *const c_void,
    ],
};

static CTYPE_WCHAR_VFTABLE: VftableWithRtti<16> = VftableWithRtti {
    rtti: &raw const MISC_RTTI_LOCATOR,
    slots: [
        facet_deleting_dtor as *const c_void,
        facet_incref as *const c_void,
        facet_decref as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_do_widen as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
        ctype_wchar_stub as *const c_void,
    ],
};

unsafe extern "win64" fn facet_deleting_dtor(this: *mut Facet, flags: u32) -> *mut Facet {
    if !this.is_null() && (flags & 1) != 0 {
        drop(unsafe { Box::from_raw(this) });
    }
    this
}

unsafe extern "win64" fn locimp_deleting_dtor(this: *mut Locimp, flags: u32) -> *mut Locimp {
    if !this.is_null() {
        unsafe {
            if !(*this).name.myptr.is_null() {
                libc::free((*this).name.myptr.cast());
                (*this).name.myptr = ptr::null_mut();
            }
            if !(*this).facetvec.is_null() {
                libc::free((*this).facetvec.cast());
                (*this).facetvec = ptr::null_mut();
                (*this).facetcount = 0;
            }
            if (flags & 1) != 0 {
                drop(Box::from_raw(this));
            }
        }
    }
    this
}

unsafe extern "win64" fn facet_incref(this: *mut Facet) {
    if !this.is_null() {
        unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) };
    }
}

unsafe extern "win64" fn facet_decref(this: *mut Facet) -> *mut Facet {
    if this.is_null() {
        return ptr::null_mut();
    }
    let prev = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) };
    if prev == 1 { this } else { ptr::null_mut() }
}

pub unsafe fn locimp_incref(imp: *mut Locimp) {
    if !imp.is_null() {
        unsafe { (*imp).facet.refs.fetch_add(1, Ordering::Relaxed) };
    }
}

pub unsafe fn locimp_decref(imp: *mut Locimp) {
    if imp.is_null() {
        return;
    }
    let prev = unsafe { (*imp).facet.refs.fetch_sub(1, Ordering::AcqRel) };
    if prev == 1 {
        unsafe { locimp_deleting_dtor(imp, 1) };
    }
}

fn alloc_locimp(transparent: bool) -> *mut Locimp {
    let c_name = unsafe {
        let buf = libc::malloc(2) as *mut u8;
        if !buf.is_null() {
            *buf = b'C';
            *buf.add(1) = 0;
        }
        buf
    };
    Box::into_raw(Box::new(Locimp {
        facet: Facet {
            vftable: (&raw const LOCIMP_VFTABLE.slots).cast(),
            refs: AtomicU32::new(1),
            _pad: 0,
        },
        facetvec: ptr::null_mut(),
        facetcount: 0,
        catmask: 0x3F,
        xparent: transparent,
        _pad: [0; 3],
        name: Yarn {
            myptr: c_name,
            nuls: 0,
        },
    }))
}

fn ensure_classic_locimp() -> *mut Locimp {
    let cur = CLASSIC_LOCIMP.load(Ordering::Acquire);
    if !cur.is_null() {
        return cur;
    }
    let fresh = alloc_locimp(false);
    // Keep classic locale pinned for process lifetime.
    unsafe { (*fresh).facet.refs.store(u32::MAX / 2, Ordering::Relaxed) };
    match CLASSIC_LOCIMP.compare_exchange(
        ptr::null_mut(),
        fresh,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => fresh,
        Err(existing) => {
            unsafe { locimp_deleting_dtor(fresh, 1) };
            existing
        }
    }
}

pub fn global_locale_ptr() -> *mut Locimp {
    let cur = GLOBAL_LOCIMP.load(Ordering::Acquire);
    if !cur.is_null() {
        return cur;
    }
    let classic = ensure_classic_locimp();
    match GLOBAL_LOCIMP.compare_exchange(
        ptr::null_mut(),
        classic,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => classic,
        Err(existing) => existing,
    }
}

pub unsafe fn alloc_locale_copy(src: *const StdLocale) -> *mut StdLocale {
    let imp = if src.is_null() || unsafe { (*src).ptr.is_null() } {
        global_locale_ptr()
    } else {
        unsafe { (*src).ptr }
    };
    unsafe { locimp_incref(imp) };
    Box::into_raw(Box::new(StdLocale {
        _pad_base: 0,
        ptr: imp,
    }))
}

unsafe extern "win64" fn locale_getgloballocale() -> *mut Locimp {
    global_locale_ptr()
}

unsafe extern "win64" fn locale_init(do_hand: bool) -> *mut Locimp {
    let imp = global_locale_ptr();
    if do_hand {
        unsafe { locimp_incref(imp) };
    }
    imp
}

unsafe extern "win64" fn locale_classic() -> *const StdLocale {
    let cur = CLASSIC_LOCALE_PTR.load(Ordering::Acquire);
    if !cur.is_null() {
        return cur;
    }
    let fresh = Box::into_raw(Box::new(StdLocale {
        _pad_base: 0,
        ptr: ensure_classic_locimp(),
    }));
    match CLASSIC_LOCALE_PTR.compare_exchange(
        ptr::null_mut(),
        fresh,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => fresh,
        Err(existing) => {
            drop(unsafe { Box::from_raw(fresh) });
            existing
        }
    }
}

unsafe extern "win64" fn locimp_new(transparent: bool) -> *mut Locimp {
    alloc_locimp(transparent)
}

unsafe extern "win64" fn locimp_makeloc(
    _lobj: *const Locinfo,
    _cats: i32,
    ptrimp: *mut Locimp,
    _ptrloc: *const StdLocale,
) -> *mut Locimp {
    if !ptrimp.is_null() {
        ptrimp
    } else {
        alloc_locimp(false)
    }
}

unsafe extern "win64" fn locale_id_to_usize(this: *mut LocaleId) -> usize {
    if this.is_null() {
        return 0;
    }
    let id_ref = unsafe { &(*this).id };
    let cur = id_ref.load(Ordering::Acquire);
    if cur != 0 {
        return cur;
    }
    lockit_acquire(0);
    let mut val = id_ref.load(Ordering::Acquire);
    if val == 0 {
        val = (ID_CNT.fetch_add(1, Ordering::AcqRel) + 1) as usize;
        id_ref.store(val, Ordering::Release);
    }
    lockit_release(0);
    val
}

unsafe extern "win64" fn yarn_char_assign(this: *mut Yarn<u8>, s: *const c_char) -> *mut Yarn<u8> {
    if this.is_null() {
        return this;
    }
    unsafe {
        if (*this).myptr == s as *mut u8 {
            return this;
        }
        if !(*this).myptr.is_null() {
            libc::free((*this).myptr.cast());
            (*this).myptr = ptr::null_mut();
        }
        if !s.is_null() {
            let len = libc::strlen(s);
            let buf = libc::malloc(len + 1) as *mut u8;
            if !buf.is_null() {
                ptr::copy_nonoverlapping(s as *const u8, buf, len + 1);
                (*this).myptr = buf;
            }
        }
    }
    this
}

unsafe extern "win64" fn locinfo_ctor(
    this: *mut Locinfo,
    _cat: i32,
    locname: *const c_char,
) -> *mut Locinfo {
    if this.is_null() {
        return this;
    }
    unsafe {
        ptr::write_bytes(this, 0, 1);
        (*this).lock.locktype = 0;
        lockit_acquire(0);
        let name = if locname.is_null() {
            c"C".as_ptr()
        } else {
            locname
        };
        yarn_char_assign(&raw mut (*this).oldlocname, c"C".as_ptr());
        yarn_char_assign(&raw mut (*this).newlocname, name);
    }
    this
}

unsafe extern "win64" fn locinfo_dtor(this: *mut Locinfo) {
    if this.is_null() {
        return;
    }
    unsafe {
        for ptr_u8 in [
            (*this).days.myptr,
            (*this).months.myptr,
            (*this).oldlocname.myptr,
            (*this).newlocname.myptr,
        ] {
            if !ptr_u8.is_null() {
                libc::free(ptr_u8.cast());
            }
        }
        for ptr_u16 in [(*this).w_days.myptr, (*this).w_months.myptr] {
            if !ptr_u16.is_null() {
                libc::free(ptr_u16.cast());
            }
        }
        let kind = (*this).lock.locktype;
        lockit_release(kind);
    }
}

unsafe extern "win64" fn locinfo_getcvt(_this: *const Locinfo, sret: *mut Cvtvec) -> *mut Cvtvec {
    if !sret.is_null() {
        unsafe {
            *sret = Cvtvec {
                page: 0,
                mbcurmax: 1,
                isclocale: 1,
                isleadbyte: [0; 32],
            };
        }
    }
    sret
}

const W_DAYS_STR: &[u8] =
    b":Sun:Sunday:Mon:Monday:Tue:Tuesday:Wed:Wednesday:Thu:Thursday:Fri:Friday:Sat:Saturday\0";
const W_MONTHS_STR: &[u8] = b":Jan:January:Feb:February:Mar:March:Apr:April:May:May:Jun:June:Jul:July:Aug:August:Sep:September:Oct:October:Nov:November:Dec:December\0";

const fn ascii_to_utf16<const N: usize>(src: &[u8]) -> [u16; N] {
    let mut out = [0u16; N];
    let mut i = 0;
    while i < N {
        out[i] = src[i] as u16;
        i += 1;
    }
    out
}

static W_DAYS_UTF16: [u16; W_DAYS_STR.len()] = ascii_to_utf16(W_DAYS_STR);
static W_MONTHS_UTF16: [u16; W_MONTHS_STR.len()] = ascii_to_utf16(W_MONTHS_STR);

unsafe extern "win64" fn locinfo_w_getdays(_this: *const Locinfo) -> *const u16 {
    W_DAYS_UTF16.as_ptr()
}

unsafe extern "win64" fn locinfo_w_getmonths(_this: *const Locinfo) -> *const u16 {
    W_MONTHS_UTF16.as_ptr()
}

unsafe extern "win64" fn codecvt_do_always_noconv(_this: *const Facet) -> bool {
    true
}

unsafe extern "win64" fn codecvt_do_max_length(_this: *const Facet) -> i32 {
    1
}

unsafe extern "win64" fn codecvt_do_encoding(_this: *const Facet) -> i32 {
    1
}

unsafe extern "win64" fn codecvt_do_in(
    _this: *const Facet,
    _state: *mut u64,
    first1: *const u8,
    _last1: *const u8,
    mid1: *mut *const u8,
    first2: *mut u8,
    _last2: *mut u8,
    mid2: *mut *mut u8,
) -> i32 {
    unsafe {
        if !mid1.is_null() {
            *mid1 = first1;
        }
        if !mid2.is_null() {
            *mid2 = first2;
        }
    }
    CODECVT_NOCONV
}

unsafe extern "win64" fn codecvt_do_out(
    _this: *const Facet,
    _state: *mut u64,
    first1: *const u8,
    _last1: *const u8,
    mid1: *mut *const u8,
    first2: *mut u8,
    _last2: *mut u8,
    mid2: *mut *mut u8,
) -> i32 {
    unsafe {
        if !mid1.is_null() {
            *mid1 = first1;
        }
        if !mid2.is_null() {
            *mid2 = first2;
        }
    }
    CODECVT_NOCONV
}

unsafe extern "win64" fn codecvt_do_unshift(
    _this: *const Facet,
    _state: *mut u64,
    first2: *mut u8,
    _last2: *mut u8,
    mid2: *mut *mut u8,
) -> i32 {
    unsafe {
        if !mid2.is_null() {
            *mid2 = first2;
        }
    }
    CODECVT_NOCONV
}

unsafe extern "win64" fn codecvt_do_length(
    _this: *const Facet,
    _state: *mut u64,
    first1: *const u8,
    last1: *const u8,
    count: usize,
) -> i32 {
    let avail = if first1.is_null() || last1.is_null() {
        0
    } else {
        unsafe { last1.offset_from(first1).max(0) as usize }
    };
    avail.min(count) as i32
}

unsafe extern "win64" fn codecvt_always_noconv(this: *const Facet) -> bool {
    if this.is_null() {
        return true;
    }
    let f: unsafe extern "win64" fn(*const Facet) -> bool =
        unsafe { std::mem::transmute(*(*this).vftable.add(3)) };
    unsafe { f(this) }
}

unsafe extern "win64" fn codecvt_in(
    this: *const Facet,
    state: *mut u64,
    first1: *const u8,
    last1: *const u8,
    mid1: *mut *const u8,
    first2: *mut u8,
    last2: *mut u8,
    mid2: *mut *mut u8,
) -> i32 {
    if this.is_null() {
        return CODECVT_NOCONV;
    }
    let f: unsafe extern "win64" fn(
        *const Facet,
        *mut u64,
        *const u8,
        *const u8,
        *mut *const u8,
        *mut u8,
        *mut u8,
        *mut *mut u8,
    ) -> i32 = unsafe { std::mem::transmute(*(*this).vftable.add(6)) };
    unsafe { f(this, state, first1, last1, mid1, first2, last2, mid2) }
}

unsafe extern "win64" fn codecvt_out(
    this: *const Facet,
    state: *mut u64,
    first1: *const u8,
    last1: *const u8,
    mid1: *mut *const u8,
    first2: *mut u8,
    last2: *mut u8,
    mid2: *mut *mut u8,
) -> i32 {
    if this.is_null() {
        return CODECVT_NOCONV;
    }
    let f: unsafe extern "win64" fn(
        *const Facet,
        *mut u64,
        *const u8,
        *const u8,
        *mut *const u8,
        *mut u8,
        *mut u8,
        *mut *mut u8,
    ) -> i32 = unsafe { std::mem::transmute(*(*this).vftable.add(7)) };
    unsafe { f(this, state, first1, last1, mid1, first2, last2, mid2) }
}

unsafe extern "win64" fn codecvt_unshift(
    this: *const Facet,
    state: *mut u64,
    first2: *mut u8,
    last2: *mut u8,
    mid2: *mut *mut u8,
) -> i32 {
    if this.is_null() {
        return CODECVT_NOCONV;
    }
    let f: unsafe extern "win64" fn(*const Facet, *mut u64, *mut u8, *mut u8, *mut *mut u8) -> i32 =
        unsafe { std::mem::transmute(*(*this).vftable.add(8)) };
    unsafe { f(this, state, first2, last2, mid2) }
}

unsafe extern "win64" fn codecvt_char_getcat(
    pf: *mut *const Facet,
    _loc: *const StdLocale,
) -> usize {
    if !pf.is_null() && unsafe { (*pf).is_null() } {
        let f = Box::into_raw(Box::new(Facet {
            vftable: (&raw const CODECVT_CHAR_VFTABLE.slots).cast(),
            refs: AtomicU32::new(0),
            _pad: 0,
        }));
        unsafe { *pf = f };
    }
    X_CTYPE
}

unsafe extern "win64" fn ctype_wchar_stub(_this: *const Facet) -> i32 {
    0
}

unsafe extern "win64" fn ctype_wchar_do_widen(_this: *const Facet, ch: u8) -> u16 {
    ch as u16
}

unsafe extern "win64" fn ctype_wchar_widen(this: *const Facet, ch: u8) -> u16 {
    if this.is_null() {
        return ch as u16;
    }
    let f: unsafe extern "win64" fn(*const Facet, u8) -> u16 =
        unsafe { std::mem::transmute(*(*this).vftable.add(12)) };
    unsafe { f(this, ch) }
}

unsafe extern "win64" fn ctype_wchar_getcat(
    pf: *mut *const Facet,
    _loc: *const StdLocale,
) -> usize {
    if !pf.is_null() && unsafe { (*pf).is_null() } {
        let f = Box::into_raw(Box::new(Facet {
            vftable: (&raw const CTYPE_WCHAR_VFTABLE.slots).cast(),
            refs: AtomicU32::new(0),
            _pad: 0,
        }));
        unsafe { *pf = f };
    }
    X_CTYPE
}

unsafe extern "win64" fn random_device() -> u32 {
    let mut val = 0u32;
    let n = unsafe { libc::getrandom((&raw mut val).cast(), size_of::<u32>(), 0) };
    if n == size_of::<u32>() as isize {
        return val;
    }
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    (ts.tv_nsec as u32) ^ ((ts.tv_sec as u32).wrapping_mul(2654435761))
}

unsafe extern "win64" fn syserror_map(err: i32) -> *const c_char {
    let s = match err {
        0 => c"no error",
        1 => c"operation not permitted",
        2 => c"no such file or directory",
        3 => c"no such process",
        4 => c"interrupted",
        5 => c"io error",
        6 => c"no such device or address",
        7 => c"argument list too long",
        8 => c"executable format error",
        9 => c"bad file descriptor",
        10 => c"no child process",
        11 => c"resource unavailable try again",
        12 => c"not enough memory",
        13 => c"permission denied",
        14 => c"bad address",
        16 => c"device or resource busy",
        17 => c"file exists",
        18 => c"cross device link",
        19 => c"no such device",
        20 => c"not a directory",
        21 => c"is a directory",
        22 => c"invalid argument",
        23 => c"too many files open in system",
        24 => c"too many files open",
        25 => c"inappropriate io control operation",
        27 => c"file too large",
        28 => c"no space on device",
        29 => c"invalid seek",
        30 => c"read only file system",
        31 => c"too many links",
        32 => c"broken pipe",
        33 => c"argument out of domain",
        34 => c"result out of range",
        36 => c"resource deadlock would occur",
        38 => c"filename too long",
        39 => c"no lock available",
        40 => c"function not supported",
        41 => c"directory not empty",
        42 => c"illegal byte sequence",
        100 => c"address in use",
        101 => c"address not available",
        102 => c"address family not supported",
        103 => c"connection already in progress",
        104 => c"bad message",
        105 => c"operation canceled",
        106 => c"connection aborted",
        107 => c"connection refused",
        108 => c"connection reset",
        109 => c"destination address required",
        110 => c"host unreachable",
        111 => c"identifier removed",
        112 => c"operation in progress",
        113 => c"already connected",
        114 => c"too many symbolic link levels",
        115 => c"message size",
        116 => c"network down",
        117 => c"network reset",
        118 => c"network unreachable",
        119 => c"no buffer space",
        120 => c"no message available",
        121 => c"no link",
        122 => c"no message",
        123 => c"no protocol option",
        124 => c"no stream resources",
        125 => c"not a stream",
        126 => c"not connected",
        127 => c"state not recoverable",
        128 => c"not a socket",
        129 => c"not supported",
        130 => c"operation not supported",
        132 => c"value too large",
        133 => c"owner dead",
        134 => c"protocol error",
        135 => c"protocol not supported",
        136 => c"wrong protocol type",
        137 => c"stream timeout",
        138 => c"timed out",
        139 => c"text file busy",
        140 => c"operation would block",
        _ => return ptr::null(),
    };
    s.as_ptr()
}

unsafe extern "win64" fn winerror_map(winerr: i32) -> i32 {
    match winerr {
        0 => 0,
        2 | 3 => 2,
        4 => 24,
        5 => 13,
        6 => 9,
        8 | 14 => 12,
        15 => 2,
        16 | 32 | 33 => 16,
        17 => 18,
        19 => 30,
        20 => 19,
        21 | 23 | 29 | 30 => 5,
        80 | 183 => 17,
        87 => 22,
        112 => 28,
        120 => 40,
        145 => 41,
        206 => 38,
        267 => 20,
        995 => 105,
        1460 => 138,
        _ => 0,
    }
}

unsafe fn log_c_msg(tag: &str, msg: *const c_char) {
    if msg.is_null() {
        tracing::error!("msvcp140 {tag}: <null>");
    } else {
        let s = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
        tracing::error!("msvcp140 {tag}: {s}");
    }
}

unsafe extern "win64" fn throw_c_error(code: i32) {
    tracing::error!("msvcp140 _Throw_C_error({code})");
    unsafe { libc::abort() };
}

unsafe extern "win64" fn throw_cpp_error(code: i32) {
    tracing::error!("msvcp140 _Throw_Cpp_error({code})");
    unsafe { libc::abort() };
}

unsafe extern "win64" fn xbad_alloc() {
    tracing::error!("msvcp140 _Xbad_alloc");
    unsafe { libc::abort() };
}

unsafe extern "win64" fn xbad_function_call() {
    tracing::error!("msvcp140 _Xbad_function_call");
    unsafe { libc::abort() };
}

unsafe extern "win64" fn xinvalid_argument(msg: *const c_char) {
    unsafe { log_c_msg("_Xinvalid_argument", msg) };
    unsafe { libc::abort() };
}

unsafe extern "win64" fn xlength_error(msg: *const c_char) {
    unsafe { log_c_msg("_Xlength_error", msg) };
    unsafe { libc::abort() };
}

unsafe extern "win64" fn xout_of_range(msg: *const c_char) {
    unsafe { log_c_msg("_Xout_of_range", msg) };
    unsafe { libc::abort() };
}

unsafe extern "win64" fn xruntime_error(msg: *const c_char) {
    unsafe { log_c_msg("_Xruntime_error", msg) };
    unsafe { libc::abort() };
}

unsafe extern "win64" fn uncaught_exception() -> bool {
    false
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr: *const c_void = match name {
        "??0_Locinfo@std@@QEAA@HPEBD@Z" => locinfo_ctor as *const c_void,
        "??1_Locinfo@std@@QEAA@XZ" => locinfo_dtor as *const c_void,
        "??4?$_Yarn@D@std@@QEAAAEAV01@PEBD@Z" => yarn_char_assign as *const c_void,
        "??Bid@locale@std@@QEAA_KXZ" => locale_id_to_usize as *const c_void,
        "?_Getcat@?$codecvt@DDU_Mbstatet@@@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z" => {
            codecvt_char_getcat as *const c_void
        }
        "?_Getcat@?$ctype@_W@std@@SA_KPEAPEBVfacet@locale@2@PEBV42@@Z" => {
            ctype_wchar_getcat as *const c_void
        }
        "?_Getcvt@_Locinfo@std@@QEBA?AU_Cvtvec@@XZ" => locinfo_getcvt as *const c_void,
        "?_Getgloballocale@locale@std@@CAPEAV_Locimp@12@XZ" => {
            locale_getgloballocale as *const c_void
        }
        "?_Id_cnt@id@locale@std@@0HA" => (&raw const ID_CNT).cast(),
        "?_Init@locale@std@@CAPEAV_Locimp@12@_N@Z" => locale_init as *const c_void,
        "?_Makeloc@_Locimp@locale@std@@CAPEAV123@AEBV_Locinfo@3@HPEAV123@PEBV23@@Z" => {
            locimp_makeloc as *const c_void
        }
        "?_New_Locimp@_Locimp@locale@std@@CAPEAV123@_N@Z" => locimp_new as *const c_void,
        "?_Random_device@std@@YAIXZ" => random_device as *const c_void,
        "?_Syserror_map@std@@YAPEBDH@Z" => syserror_map as *const c_void,
        "?_Throw_C_error@std@@YAXH@Z" => throw_c_error as *const c_void,
        "?_Throw_Cpp_error@std@@YAXH@Z" => throw_cpp_error as *const c_void,
        "?_W_Getdays@_Locinfo@std@@QEBAPEBGXZ" => locinfo_w_getdays as *const c_void,
        "?_W_Getmonths@_Locinfo@std@@QEBAPEBGXZ" => locinfo_w_getmonths as *const c_void,
        "?_Winerror_map@std@@YAHH@Z" => winerror_map as *const c_void,
        "?_Xbad_alloc@std@@YAXXZ" => xbad_alloc as *const c_void,
        "?_Xbad_function_call@std@@YAXXZ" => xbad_function_call as *const c_void,
        "?_Xinvalid_argument@std@@YAXPEBD@Z" => xinvalid_argument as *const c_void,
        "?_Xlength_error@std@@YAXPEBD@Z" => xlength_error as *const c_void,
        "?_Xout_of_range@std@@YAXPEBD@Z" => xout_of_range as *const c_void,
        "?_Xruntime_error@std@@YAXPEBD@Z" => xruntime_error as *const c_void,
        "?always_noconv@codecvt_base@std@@QEBA_NXZ" => codecvt_always_noconv as *const c_void,
        "?classic@locale@std@@SAAEBV12@XZ" => locale_classic as *const c_void,
        "?id@?$codecvt@DDU_Mbstatet@@@std@@2V0locale@2@A" => (&raw const CODECVT_CHAR_ID).cast(),
        "?id@?$ctype@_W@std@@2V0locale@2@A" => (&raw const CTYPE_WCHAR_ID).cast(),
        "?in@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z" => {
            codecvt_in as *const c_void
        }
        "?out@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEBD1AEAPEBDPEAD3AEAPEAD@Z" => {
            codecvt_out as *const c_void
        }
        "?uncaught_exception@std@@YA_NXZ" => uncaught_exception as *const c_void,
        "?unshift@?$codecvt@DDU_Mbstatet@@@std@@QEBAHAEAU_Mbstatet@@PEAD1AEAPEAD@Z" => {
            codecvt_unshift as *const c_void
        }
        "?widen@?$ctype@_W@std@@QEBA_WD@Z" => ctype_wchar_widen as *const c_void,
        _ => return None,
    };
    Some(addr as usize)
}
