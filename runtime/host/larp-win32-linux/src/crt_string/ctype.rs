pub(super) unsafe extern "win64" fn win_tolower(c: i32) -> i32 {
    if (b'A' as i32..=b'Z' as i32).contains(&c) {
        c + 32
    } else {
        c
    }
}

pub(super) unsafe extern "win64" fn win_toupper(c: i32) -> i32 {
    if (b'a' as i32..=b'z' as i32).contains(&c) {
        c - 32
    } else {
        c
    }
}

fn as_ascii_byte(c: i32) -> Option<u8> {
    if (0..=255).contains(&c) {
        Some(c as u8)
    } else {
        None
    }
}

pub(super) unsafe extern "win64" fn win_isalnum(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_alphanumeric()))
}

pub(super) unsafe extern "win64" fn win_isalpha(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_alphabetic()))
}

pub(super) unsafe extern "win64" fn win_isdigit(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_digit()))
}

pub(super) unsafe extern "win64" fn win_islower(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_lowercase()))
}

pub(super) unsafe extern "win64" fn win_isupper(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_uppercase()))
}

pub(super) unsafe extern "win64" fn win_isspace(c: i32) -> i32 {
    i32::from(
        as_ascii_byte(c).is_some_and(|b| matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')),
    )
}

pub(super) unsafe extern "win64" fn win_isxdigit(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_hexdigit()))
}

pub(super) unsafe extern "win64" fn win_iscntrl(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_control()))
}

pub(super) unsafe extern "win64" fn win_isgraph(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_graphic()))
}

pub(super) unsafe extern "win64" fn win_isprint(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| (0x20..=0x7E).contains(&b)))
}

pub(super) unsafe extern "win64" fn win_ispunct(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| b.is_ascii_punctuation()))
}

pub(super) unsafe extern "win64" fn win_isblank(c: i32) -> i32 {
    i32::from(as_ascii_byte(c).is_some_and(|b| matches!(b, b' ' | b'\t')))
}

pub(super) unsafe extern "win64" fn win_isascii(c: i32) -> i32 {
    i32::from((0..=0x7F).contains(&c))
}
