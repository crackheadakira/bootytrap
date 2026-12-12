use std::collections::HashSet;
use std::ffi::{c_char, c_void};
use std::fmt::Write as _;
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::{LazyLock, Mutex};

use crate::msvcp_misc::{StdLocale, alloc_locale_copy, locimp_decref, locimp_incref};

static OWNED_LOCALES: LazyLock<Mutex<HashSet<usize>>> = LazyLock::new(|| Mutex::new(HashSet::new()));

#[inline]
fn is_plausible_ptr(addr: usize) -> bool {
    addr >= 0x10000 && addr < 0x0000_8000_0000_0000 && addr.is_multiple_of(8)
}

unsafe fn alloc_owned_locale(src: *const StdLocale) -> *mut StdLocale {
    let ploc = unsafe { alloc_locale_copy(src) };
    if !ploc.is_null() {
        OWNED_LOCALES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(ploc as usize);
    }
    ploc
}

fn is_owned_locale(ploc: *const StdLocale) -> bool {
    let addr = ploc as usize;
    is_plausible_ptr(addr)
        && OWNED_LOCALES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&addr)
}

unsafe fn free_owned_locale(ploc: *mut StdLocale) {
    let addr = ploc as usize;
    if !is_plausible_ptr(addr) {
        return;
    }
    let owned = OWNED_LOCALES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&addr);
    if owned {
        unsafe {
            locimp_decref((*ploc).ptr);
            drop(Box::from_raw(ploc));
        }
    }
}

const GOODBIT: i32 = 0x00;
const EOFBIT: i32 = 0x01;
const FAILBIT: i32 = 0x02;
const BADBIT: i32 = 0x04;

const SKIPWS: i32 = 0x0001;
const UNITBUF: i32 = 0x0002;
const UPPERCASE: i32 = 0x0004;
const SHOWBASE: i32 = 0x0008;
const SHOWPOS: i32 = 0x0020;
const LEFT: i32 = 0x0040;
const ADJUSTFIELD: i32 = 0x01C0;
const OCT: i32 = 0x0400;
const HEX: i32 = 0x0800;
const BASEFIELD: i32 = 0x0E00;
const SCIENTIFIC: i32 = 0x1000;
const FIXED: i32 = 0x2000;
const FLOATFIELD: i32 = 0x3000;

const CHAR_EOF: i32 = -1;
const WCHAR_EOF: u16 = 0xFFFF;

#[repr(C)]
pub struct DummyRttiLocator {
    pub signature: u32,
    pub offset: u32,
    pub cd_offset: u32,
    pub type_desc_rva: u32,
    pub class_desc_rva: u32,
    pub self_rva: u32,
}

static DUMMY_RTTI_LOCATOR: DummyRttiLocator = DummyRttiLocator {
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
pub struct BasicStreambuf<T> {
    pub vftable: *const [*const c_void; 15],
    pub gfirst: *mut T,
    pub pfirst: *mut T,
    pub igfirst: *mut *mut T,
    pub ipfirst: *mut *mut T,
    pub gnext: *mut T,
    pub pnext: *mut T,
    pub ignext: *mut *mut T,
    pub ipnext: *mut *mut T,
    pub gcount: i32,
    pub pcount: i32,
    pub igcount: *mut i32,
    pub ipcount: *mut i32,
    pub plocale: *mut StdLocale,
}

const _: () = {
    assert!(size_of::<BasicStreambuf<u8>>() == 104);
    assert!(size_of::<BasicStreambuf<u16>>() == 104);
    assert!(offset_of!(BasicStreambuf<u8>, gfirst) == 0x08);
    assert!(offset_of!(BasicStreambuf<u8>, igfirst) == 0x18);
    assert!(offset_of!(BasicStreambuf<u8>, gnext) == 0x28);
    assert!(offset_of!(BasicStreambuf<u8>, gcount) == 0x48);
    assert!(offset_of!(BasicStreambuf<u8>, igcount) == 0x50);
    assert!(offset_of!(BasicStreambuf<u8>, plocale) == 0x60);
};

#[repr(C)]
pub struct IosBase {
    pub vftable: *const [*const c_void; 1],
    pub stdstr: usize,
    pub mystate: i32,
    pub except: i32,
    pub fmtfl: i32,
    pub _pad0: u32,
    pub prec: i64,
    pub wide: i64,
    pub arr: *mut c_void,
    pub calls: *mut c_void,
    pub ploc: *mut StdLocale,
}

const _: () = {
    assert!(size_of::<IosBase>() == 72);
    assert!(offset_of!(IosBase, mystate) == 0x10);
    assert!(offset_of!(IosBase, except) == 0x14);
    assert!(offset_of!(IosBase, fmtfl) == 0x18);
    assert!(offset_of!(IosBase, prec) == 0x20);
    assert!(offset_of!(IosBase, wide) == 0x28);
    assert!(offset_of!(IosBase, ploc) == 0x40);
};

#[repr(C)]
pub struct BasicIos<T> {
    pub base: IosBase,
    pub mystrbuf: *mut BasicStreambuf<T>,
    pub tiestr: *mut c_void,
    pub fillch: T,
}

const _: () = {
    assert!(size_of::<BasicIos<u8>>() == 96);
    assert!(size_of::<BasicIos<u16>>() == 96);
    assert!(offset_of!(BasicIos<u8>, mystrbuf) == 0x48);
    assert!(offset_of!(BasicIos<u8>, tiestr) == 0x50);
    assert!(offset_of!(BasicIos<u8>, fillch) == 0x58);
};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Fpos {
    pub myoff: i64,
    pub fpos: i64,
    pub mystate: u64,
}

const _: () = assert!(size_of::<Fpos>() == 24);

static ISTREAM_VBTABLE: [i32; 2] = [0, 0x18];
static OSTREAM_VBTABLE: [i32; 2] = [0, 0x10];
static IOSTREAM_ISTREAM_VBTABLE: [i32; 2] = [0, 0x20];
static IOSTREAM_OSTREAM_VBTABLE: [i32; 2] = [0, 0x10];

static IOS_BASE_VFTABLE: VftableWithRtti<1> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [ios_base_deleting_dtor as *const c_void],
};

static BASIC_IOS_CHAR_VFTABLE: VftableWithRtti<1> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [basic_ios_char_deleting_dtor as *const c_void],
};

static BASIC_IOS_WCHAR_VFTABLE: VftableWithRtti<1> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [basic_ios_wchar_deleting_dtor as *const c_void],
};

static STREAMBUF_CHAR_VFTABLE: VftableWithRtti<15> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [
        streambuf_char_deleting_dtor as *const c_void,
        streambuf_char_lock as *const c_void,
        streambuf_char_unlock as *const c_void,
        streambuf_char_overflow as *const c_void,
        streambuf_char_pbackfail as *const c_void,
        streambuf_char_showmanyc as *const c_void,
        streambuf_char_underflow as *const c_void,
        streambuf_char_uflow as *const c_void,
        streambuf_char_xsgetn as *const c_void,
        streambuf_char_xsputn as *const c_void,
        streambuf_char_seekoff as *const c_void,
        streambuf_char_seekpos as *const c_void,
        streambuf_char_setbuf as *const c_void,
        streambuf_char_sync as *const c_void,
        streambuf_char_imbue as *const c_void,
    ],
};

static STREAMBUF_WCHAR_VFTABLE: VftableWithRtti<15> = VftableWithRtti {
    rtti: &raw const DUMMY_RTTI_LOCATOR,
    slots: [
        streambuf_wchar_deleting_dtor as *const c_void,
        streambuf_wchar_lock as *const c_void,
        streambuf_wchar_unlock as *const c_void,
        streambuf_wchar_overflow as *const c_void,
        streambuf_wchar_pbackfail as *const c_void,
        streambuf_wchar_showmanyc as *const c_void,
        streambuf_wchar_underflow as *const c_void,
        streambuf_wchar_uflow as *const c_void,
        streambuf_wchar_xsgetn as *const c_void,
        streambuf_wchar_xsputn as *const c_void,
        streambuf_wchar_seekoff as *const c_void,
        streambuf_wchar_seekpos as *const c_void,
        streambuf_wchar_setbuf as *const c_void,
        streambuf_wchar_sync as *const c_void,
        streambuf_wchar_imbue as *const c_void,
    ],
};

mod vcall;
mod ios;
mod streambuf;
mod streams;
mod stream_io;
mod format;
mod istream_ops;
mod fopen;
use vcall::*;
use ios::*;
use streambuf::*;
use streams::*;
use stream_io::*;
use format::*;
use istream_ops::*;
use fopen::*;

pub fn resolve(name: &str) -> Option<usize> {
    let addr: *const c_void = match name {
        "??0?$basic_ios@DU?$char_traits@D@std@@@std@@IEAA@XZ" => {
            basic_ios_char_ctor as *const c_void
        }
        "??0?$basic_iostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@@Z" => {
            iostream_char_ctor as *const c_void
        }
        "??0?$basic_iostream@_WU?$char_traits@_W@std@@@std@@QEAA@PEAV?$basic_streambuf@_WU?$char_traits@_W@std@@@1@@Z" => {
            iostream_wchar_ctor as *const c_void
        }
        "??0?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z" => {
            istream_char_ctor as *const c_void
        }
        "??0?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA@PEAV?$basic_streambuf@DU?$char_traits@D@std@@@1@_N@Z" => {
            ostream_char_ctor as *const c_void
        }
        "??0?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAA@XZ" => {
            streambuf_char_ctor as *const c_void
        }
        "??0?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAA@XZ" => {
            streambuf_wchar_ctor as *const c_void
        }
        "??0ios_base@std@@IEAA@XZ" => ios_base_ctor as *const c_void,
        "??1?$basic_ios@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            basic_ios_char_dtor as *const c_void
        }
        "??1?$basic_ios@_WU?$char_traits@_W@std@@@std@@UEAA@XZ" => {
            basic_ios_wchar_dtor as *const c_void
        }
        "??1?$basic_iostream@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            iostream_char_dtor as *const c_void
        }
        "??1?$basic_iostream@_WU?$char_traits@_W@std@@@std@@UEAA@XZ" => {
            iostream_wchar_dtor as *const c_void
        }
        "??1?$basic_istream@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            istream_char_dtor as *const c_void
        }
        "??1?$basic_ostream@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            ostream_char_dtor as *const c_void
        }
        "??1?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAA@XZ" => {
            streambuf_char_dtor as *const c_void
        }
        "??1?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAA@XZ" => {
            streambuf_wchar_dtor as *const c_void
        }
        "??1ios_base@std@@UEAA@XZ" => ios_base_dtor as *const c_void,
        "??5?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@AEAH@Z" => {
            istream_char_shr_i32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@H@Z" => {
            ostream_char_shl_i32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@I@Z" => {
            ostream_char_shl_u32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@J@Z" => {
            ostream_char_shl_i32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@M@Z" => {
            ostream_char_shl_f32 as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@PEBX@Z" => {
            ostream_char_shl_ptr as *const c_void
        }
        "??6?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV01@_K@Z" => {
            ostream_char_shl_u64 as *const c_void
        }
        "??_7?$basic_ios@DU?$char_traits@D@std@@@std@@6B@" => {
            (&raw const BASIC_IOS_CHAR_VFTABLE.slots).cast()
        }
        "??_7?$basic_ios@_WU?$char_traits@_W@std@@@std@@6B@" => {
            (&raw const BASIC_IOS_WCHAR_VFTABLE.slots).cast()
        }
        "??_7ios_base@std@@6B@" => (&raw const IOS_BASE_VFTABLE.slots).cast(),
        "?_Fiopen@std@@YAPEAU_iobuf@@PEBDHH@Z" => fiopen_narrow as *const c_void,
        "?_Fiopen@std@@YAPEAU_iobuf@@PEB_WHH@Z" => fiopen_wide as *const c_void,
        "?_Gninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ" => {
            streambuf_char_gninc as *const c_void
        }
        "?_Init@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXXZ" => {
            streambuf_char_init as *const c_void
        }
        "?_Ios_base_dtor@ios_base@std@@CAXPEAV12@@Z" => ios_base_dtor_static as *const c_void,
        "?_Ipfx@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA_N_N@Z" => {
            istream_char_ipfx as *const c_void
        }
        "?_Lock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ" => {
            streambuf_char_lock as *const c_void
        }
        "?_Lock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ" => {
            streambuf_wchar_lock as *const c_void
        }
        "?_Osfx@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAXXZ" => {
            ostream_char_osfx as *const c_void
        }
        "?_Osfx@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAXXZ" => {
            ostream_wchar_osfx as *const c_void
        }
        "?_Pninc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAPEADXZ" => {
            streambuf_char_pninc as *const c_void
        }
        "?_Pninc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@IEAAPEA_WXZ" => {
            streambuf_wchar_pninc as *const c_void
        }
        "?_Unlock@?$basic_streambuf@DU?$char_traits@D@std@@@std@@UEAAXXZ" => {
            streambuf_char_unlock as *const c_void
        }
        "?_Unlock@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@UEAAXXZ" => {
            streambuf_wchar_unlock as *const c_void
        }
        "?clear@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z" => {
            basic_ios_char_clear as *const c_void
        }
        "?eback@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_eback as *const c_void
        }
        "?egptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_egptr as *const c_void
        }
        "?epptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_epptr as *const c_void
        }
        "?fail@ios_base@std@@QEBA_NXZ" => ios_base_fail as *const c_void,
        "?flush@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@XZ" => {
            ostream_char_flush as *const c_void
        }
        "?flush@?$basic_ostream@_WU?$char_traits@_W@std@@@std@@QEAAAEAV12@XZ" => {
            ostream_wchar_flush as *const c_void
        }
        "?gbump@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXH@Z" => {
            streambuf_char_gbump as *const c_void
        }
        "?getloc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEBA?AVlocale@2@XZ" => {
            streambuf_char_getloc as *const c_void
        }
        "?getloc@ios_base@std@@QEBA?AVlocale@2@XZ" => ios_base_getloc as *const c_void,
        "?good@ios_base@std@@QEBA_NXZ" => ios_base_good as *const c_void,
        "?gptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_gptr as *const c_void
        }
        "?imbue@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAA?AVlocale@2@AEBV32@@Z" => {
            basic_ios_char_imbue as *const c_void
        }
        "?imbue@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAXAEBVlocale@2@@Z" => {
            streambuf_char_imbue as *const c_void
        }
        "?imbue@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAXAEBVlocale@2@@Z" => {
            streambuf_wchar_imbue as *const c_void
        }
        "?init@?$basic_ios@DU?$char_traits@D@std@@@std@@IEAAXPEAV?$basic_streambuf@DU?$char_traits@D@std@@@2@_N@Z" => {
            basic_ios_char_init as *const c_void
        }
        "?pptr@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEBAPEADXZ" => {
            streambuf_char_pptr as *const c_void
        }
        "?read@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEAD_J@Z" => {
            istream_char_read as *const c_void
        }
        "?sbumpc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHXZ" => {
            streambuf_char_sbumpc as *const c_void
        }
        "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@V?$fpos@U_Mbstatet@@@2@@Z" => {
            istream_char_seekg_pos as *const c_void
        }
        "?seekg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@_JH@Z" => {
            istream_char_seekg_off as *const c_void
        }
        "?setbuf@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAPEAV12@PEAD_J@Z" => {
            streambuf_char_setbuf as *const c_void
        }
        "?setbuf@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAPEAV12@PEA_W_J@Z" => {
            streambuf_wchar_setbuf as *const c_void
        }
        "?setg@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z" => {
            streambuf_char_setg as *const c_void
        }
        "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD00@Z" => {
            streambuf_char_setp3 as *const c_void
        }
        "?setp@?$basic_streambuf@DU?$char_traits@D@std@@@std@@IEAAXPEAD0@Z" => {
            streambuf_char_setp2 as *const c_void
        }
        "?setstate@?$basic_ios@DU?$char_traits@D@std@@@std@@QEAAXH_N@Z" => {
            basic_ios_char_setstate as *const c_void
        }
        "?setstate@?$basic_ios@_WU?$char_traits@_W@std@@@std@@QEAAXH_N@Z" => {
            basic_ios_wchar_setstate as *const c_void
        }
        "?showmanyc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JXZ" => {
            streambuf_char_showmanyc as *const c_void
        }
        "?showmanyc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JXZ" => {
            streambuf_wchar_showmanyc as *const c_void
        }
        "?sputc@?$basic_streambuf@DU?$char_traits@D@std@@@std@@QEAAHD@Z" => {
            streambuf_char_sputc as *const c_void
        }
        "?sputc@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@QEAAG_W@Z" => {
            streambuf_wchar_sputc as *const c_void
        }
        "?sync@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ" => {
            streambuf_char_sync as *const c_void
        }
        "?sync@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAHXZ" => {
            streambuf_wchar_sync as *const c_void
        }
        "?tellg@?$basic_istream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ" => {
            istream_char_tellg as *const c_void
        }
        "?tellp@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAA?AV?$fpos@U_Mbstatet@@@2@XZ" => {
            ostream_char_tellp as *const c_void
        }
        "?uflow@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAAHXZ" => {
            streambuf_char_uflow as *const c_void
        }
        "?uflow@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAAGXZ" => {
            streambuf_wchar_uflow as *const c_void
        }
        "?write@?$basic_ostream@DU?$char_traits@D@std@@@std@@QEAAAEAV12@PEBD_J@Z" => {
            ostream_char_write as *const c_void
        }
        "?xsgetn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEAD_J@Z" => {
            streambuf_char_xsgetn as *const c_void
        }
        "?xsgetn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEA_W_J@Z" => {
            streambuf_wchar_xsgetn as *const c_void
        }
        "?xsputn@?$basic_streambuf@DU?$char_traits@D@std@@@std@@MEAA_JPEBD_J@Z" => {
            streambuf_char_xsputn as *const c_void
        }
        "?xsputn@?$basic_streambuf@_WU?$char_traits@_W@std@@@std@@MEAA_JPEB_W_J@Z" => {
            streambuf_wchar_xsputn as *const c_void
        }
        _ => return None,
    };
    Some(addr as usize)
}
