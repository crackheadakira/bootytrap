use super::*;

pub(super) unsafe extern "win64" fn get_user_default_locale_name(locale_name: *mut u16, cch_name: i32) -> i32 {
    let s = "en-US";
    let needed = s.len() as i32 + 1;
    if locale_name.is_null() || cch_name < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(locale_name, cch_name as usize, s);
    needed
}

pub(super) unsafe extern "win64" fn get_user_default_geo_name(geo_name: *mut u16, geo_count: i32) -> i32 {
    let s = "US";
    let needed = s.len() as i32 + 1;
    if geo_name.is_null() || geo_count == 0 {
        return needed;
    }
    if geo_count < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(geo_name, geo_count as usize, s);
    needed
}

pub(super) unsafe extern "win64" fn locale_name_to_lcid(name: *const u16, _flags: u32) -> u32 {
    let Some(s) = (unsafe { utf16_to_string(name) }) else {
        return 0x0409;
    };
    if s.is_empty() { 0x007F } else { 0x0409 }
}

pub(super) unsafe extern "win64" fn is_valid_locale_name(name: *const u16) -> i32 {
    i32::from(!name.is_null())
}

pub(super) unsafe extern "win64" fn lc_map_string_ex(
    _locale_name: *const u16,
    map_flags: u32,
    src_str: *const u16,
    cch_src: i32,
    dest_str: *mut u16,
    cch_dest: i32,
    _version_info: *const c_void,
    _reserved: *mut c_void,
    _sort_handle: isize,
) -> i32 {
    let Some(src) = (unsafe { utf16_n_to_string(src_str, cch_src) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let mapped = if (map_flags & LCMAP_LOWERCASE) != 0 {
        src.to_lowercase()
    } else if (map_flags & LCMAP_UPPERCASE) != 0 {
        src.to_uppercase()
    } else {
        src
    };
    let mut units: Vec<u16> = mapped.encode_utf16().collect();
    if cch_src < 0 {
        units.push(0);
    }
    if dest_str.is_null() || cch_dest == 0 {
        return units.len() as i32;
    }
    if (cch_dest as usize) < units.len() {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(units.as_ptr(), dest_str, units.len()) };
    units.len() as i32
}

pub(super) unsafe extern "win64" fn compare_string_ex(
    _locale_name: *const u16,
    flags: u32,
    str1: *const u16,
    cch1: i32,
    str2: *const u16,
    cch2: i32,
    _version_info: *const c_void,
    _reserved: *mut c_void,
    _param: isize,
) -> i32 {
    let (Some(a), Some(b)) = (unsafe { utf16_n_to_string(str1, cch1) }, unsafe {
        utf16_n_to_string(str2, cch2)
    }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    let ord = if (flags & NORM_IGNORECASE) != 0 {
        a.to_lowercase().cmp(&b.to_lowercase())
    } else {
        a.cmp(&b)
    };
    match ord {
        std::cmp::Ordering::Less => 1,
        std::cmp::Ordering::Equal => 2,
        std::cmp::Ordering::Greater => 3,
    }
}

pub(super) unsafe extern "win64" fn get_locale_info_ex(
    _locale_name: *const u16,
    lc_type: u32,
    lc_data: *mut u16,
    cch_data: i32,
) -> i32 {
    let base_type = lc_type & 0xFFFF;
    let return_number = (lc_type & 0x2000_0000) != 0;
    if return_number {
        let val: u32 = match base_type {
            0x0001 => 0x0409,
            0x000B => 1,
            0x1004 => 1252,
            0x000D => 2,
            _ => 0,
        };
        if lc_data.is_null() || cch_data == 0 {
            return 2;
        }
        if cch_data < 2 {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        unsafe { *(lc_data as *mut u32) = val };
        return 2;
    }
    let val = match base_type {
        0x000E => ".",
        0x000F => ",",
        0x0010 => "3;0",
        0x0014 => "$",
        0x001D => "/",
        0x001E => ":",
        0x001F => "M/d/yyyy",
        0x0020 => "dddd, MMMM d, yyyy",
        0x0059 => "en",
        0x005A => "US",
        0x005C => "en-US",
        0x1003 => "h:mm:ss tt",
        0x1004 => "1252",
        _ => "",
    };
    let needed = val.encode_utf16().count() as i32 + 1;
    if lc_data.is_null() || cch_data == 0 {
        return needed;
    }
    if cch_data < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(lc_data, cch_data as usize, val);
    needed
}

pub(super) unsafe extern "win64" fn enum_system_locales_ex(
    callback: Option<unsafe extern "win64" fn(*const u16, u32, isize) -> i32>,
    _flags: u32,
    lparam: isize,
    _reserved: *mut c_void,
) -> i32 {
    if let Some(cb) = callback {
        let en_us: [u16; 6] = [
            b'e' as u16,
            b'n' as u16,
            b'-' as u16,
            b'U' as u16,
            b'S' as u16,
            0,
        ];
        let _ = unsafe { cb(en_us.as_ptr(), 1, lparam) };
    }
    1
}

pub(super) unsafe extern "win64" fn get_date_format_ex(
    _locale_name: *const u16,
    _flags: u32,
    date: *const SystemTime,
    _format: *const u16,
    date_str: *mut u16,
    cch_date: i32,
    _calendar: *const u16,
) -> i32 {
    let mut st = SystemTime::default();
    if date.is_null() {
        unsafe { get_local_time(&mut st) };
    } else {
        st = unsafe { *date };
    }
    let formatted = format!("{:02}/{:02}/{:04}", st.month, st.day, st.year);
    let needed = formatted.len() as i32 + 1;
    if date_str.is_null() || cch_date == 0 {
        return needed;
    }
    if cch_date < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(date_str, cch_date as usize, &formatted);
    needed
}

pub(super) unsafe extern "win64" fn get_time_format_ex(
    _locale_name: *const u16,
    _flags: u32,
    time: *const SystemTime,
    _format: *const u16,
    time_str: *mut u16,
    cch_time: i32,
) -> i32 {
    let mut st = SystemTime::default();
    if time.is_null() {
        unsafe { get_local_time(&mut st) };
    } else {
        st = unsafe { *time };
    }
    let formatted = format!("{:02}:{:02}:{:02}", st.hour, st.minute, st.second);
    let needed = formatted.len() as i32 + 1;
    if time_str.is_null() || cch_time == 0 {
        return needed;
    }
    if cch_time < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    write_utf16_str(time_str, cch_time as usize, &formatted);
    needed
}
