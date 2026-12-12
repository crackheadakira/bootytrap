use std::cell::Cell;
use std::ptr;

use crate::crt_runtime::set_ucrt_errno;

mod ctype;
use ctype::*;
mod mbcs;
use mbcs::*;
mod narrow;
use narrow::*;
mod wide;
use wide::*;

const EINVAL: i32 = 22;
const ERANGE: i32 = 34;
const STRUNCATE: i32 = 80;
const _TRUNCATE: usize = usize::MAX;

const CP_UTF8: u32 = 65001;
const MB_ERR_INVALID_CHARS: u32 = 0x0000_0008;
const WC_ERR_INVALID_CHARS: u32 = 0x0000_0080;

const CSTR_LESS_THAN: i32 = 1;
const CSTR_EQUAL: i32 = 2;
const CSTR_GREATER_THAN: i32 = 3;

thread_local! {
    static STRTOK_CTX: Cell<*mut u8> = const { Cell::new(ptr::null_mut()) };
    static WCSTOK_CTX: Cell<*mut u16> = const { Cell::new(ptr::null_mut()) };
}

unsafe fn cstr_len(s: *const u8) -> usize {
    let mut n = 0usize;
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

unsafe fn wcstr_len(s: *const u16) -> usize {
    let mut n = 0usize;
    while unsafe { *s.add(n) } != 0 {
        n += 1;
    }
    n
}

fn fold_u16_lower(c: u16) -> u16 {
    if (b'A' as u16..=b'Z' as u16).contains(&c) {
        c + 32
    } else {
        c
    }
}

fn fold_u16_upper(c: u16) -> u16 {
    if (b'a' as u16..=b'z' as u16).contains(&c) {
        c - 32
    } else {
        c
    }
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "MultiByteToWideChar" => win_multi_byte_to_wide_char as *const () as usize,
        "WideCharToMultiByte" => win_wide_char_to_multi_byte as *const () as usize,
        "CompareStringOrdinal" => win_compare_string_ordinal as *const () as usize,
        "lstrlenW" => win_lstrlen_w as *const () as usize,
        "lstrlenA" => win_lstrlen_a as *const () as usize,
        "lstrcmpW" => win_wcscmp as *const () as usize,
        "lstrcmpA" => win_strcmp as *const () as usize,
        "lstrcmpiW" => win_wcsicmp as *const () as usize,
        "lstrcmpiA" => win_stricmp as *const () as usize,
        "lstrcpyW" => win_wcscpy as *const () as usize,
        "lstrcpynW" => win_lstrcpyn_w as *const () as usize,
        "lstrcatW" => win_wcscat as *const () as usize,
        "strlen" => win_strlen as *const () as usize,
        "strnlen" => win_strnlen as *const () as usize,
        "strcpy" => win_strcpy as *const () as usize,
        "strcpy_s" => win_strcpy_s as *const () as usize,
        "strncpy" => win_strncpy as *const () as usize,
        "strncpy_s" => win_strncpy_s as *const () as usize,
        "strcat" => win_strcat as *const () as usize,
        "strcat_s" => win_strcat_s as *const () as usize,
        "strncat" => win_strncat as *const () as usize,
        "strncat_s" => win_strncat_s as *const () as usize,
        "strcmp" | "strcoll" => win_strcmp as *const () as usize,
        "strncmp" => win_strncmp as *const () as usize,
        "_stricmp" | "_stricoll" => win_stricmp as *const () as usize,
        "_strnicmp" => win_strnicmp as *const () as usize,
        "strchr" => win_strchr as *const () as usize,
        "strrchr" => win_strrchr as *const () as usize,
        "strstr" => win_strstr as *const () as usize,
        "strpbrk" => win_strpbrk as *const () as usize,
        "strspn" => win_strspn as *const () as usize,
        "strcspn" => win_strcspn as *const () as usize,
        "strtok" => win_strtok as *const () as usize,
        "strtok_s" => win_strtok_s as *const () as usize,
        "_strdup" => win_strdup as *const () as usize,
        "_strlwr_s" => win_strlwr_s as *const () as usize,
        "_strupr_s" => win_strupr_s as *const () as usize,
        "tolower" => win_tolower as *const () as usize,
        "toupper" => win_toupper as *const () as usize,
        "isalnum" => win_isalnum as *const () as usize,
        "isalpha" => win_isalpha as *const () as usize,
        "isdigit" => win_isdigit as *const () as usize,
        "islower" => win_islower as *const () as usize,
        "isupper" => win_isupper as *const () as usize,
        "isspace" => win_isspace as *const () as usize,
        "isxdigit" => win_isxdigit as *const () as usize,
        "iscntrl" => win_iscntrl as *const () as usize,
        "isgraph" => win_isgraph as *const () as usize,
        "isprint" => win_isprint as *const () as usize,
        "ispunct" => win_ispunct as *const () as usize,
        "isblank" => win_isblank as *const () as usize,
        "isascii" | "__isascii" => win_isascii as *const () as usize,
        "wcslen" => win_wcslen as *const () as usize,
        "wcsnlen" => win_wcsnlen as *const () as usize,
        "wcscpy" => win_wcscpy as *const () as usize,
        "wcscpy_s" => win_wcscpy_s as *const () as usize,
        "wcsncpy" => win_wcsncpy as *const () as usize,
        "wcsncpy_s" => win_wcsncpy_s as *const () as usize,
        "wcscat" => win_wcscat as *const () as usize,
        "wcscat_s" => win_wcscat_s as *const () as usize,
        "wcsncat" => win_wcsncat as *const () as usize,
        "wcsncat_s" => win_wcsncat_s as *const () as usize,
        "wcscmp" | "wcscoll" => win_wcscmp as *const () as usize,
        "wcsncmp" => win_wcsncmp as *const () as usize,
        "_wcsicmp" | "_wcsicoll" => win_wcsicmp as *const () as usize,
        "_wcsnicmp" => win_wcsnicmp as *const () as usize,
        "wcschr" => win_wcschr as *const () as usize,
        "wcsrchr" => win_wcsrchr as *const () as usize,
        "wcsstr" => win_wcsstr as *const () as usize,
        "wcspbrk" => win_wcspbrk as *const () as usize,
        "wcsspn" => win_wcsspn as *const () as usize,
        "wcscspn" => win_wcscspn as *const () as usize,
        "wcstok" => win_wcstok as *const () as usize,
        "wcstok_s" => win_wcstok_s as *const () as usize,
        "_wcsdup" => win_wcsdup as *const () as usize,
        "towlower" => win_towlower as *const () as usize,
        "towupper" => win_towupper as *const () as usize,
        "iswalnum" => win_iswalnum as *const () as usize,
        "iswalpha" => win_iswalpha as *const () as usize,
        "iswdigit" => win_iswdigit as *const () as usize,
        "iswlower" => win_iswlower as *const () as usize,
        "iswupper" => win_iswupper as *const () as usize,
        "iswspace" => win_iswspace as *const () as usize,
        "iswxdigit" => win_iswxdigit as *const () as usize,
        "iswprint" => win_iswprint as *const () as usize,
        "iswpunct" => win_iswpunct as *const () as usize,
        "iswcntrl" => win_iswcntrl as *const () as usize,
        "iswgraph" => win_iswgraph as *const () as usize,
        "iswblank" => win_iswblank as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
