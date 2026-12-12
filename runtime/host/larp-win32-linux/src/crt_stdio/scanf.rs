use super::*;

unsafe fn scan_core(
    input: &str,
    fmt: &str,
    options: u64,
    is_wide_fmt: bool,
    arglist: *const u64,
) -> i32 {
    let mut va = VaList::new(arglist);
    let inp = input.as_bytes();
    let f = fmt.as_bytes();
    let mut ii = 0usize;
    let mut fi = 0usize;
    let mut assigned = 0i32;
    let secure = options & OPT_SCANF_SECURECRT != 0;
    let legacy_wide = options & OPT_SCANF_LEGACY_WIDE != 0;

    while fi < f.len() {
        if f[fi].is_ascii_whitespace() {
            while fi < f.len() && f[fi].is_ascii_whitespace() {
                fi += 1;
            }
            while ii < inp.len() && inp[ii].is_ascii_whitespace() {
                ii += 1;
            }
            continue;
        }
        if f[fi] != b'%' {
            if ii >= inp.len() || inp[ii] != f[fi] {
                break;
            }
            ii += 1;
            fi += 1;
            continue;
        }
        fi += 1;
        if fi >= f.len() {
            break;
        }
        if f[fi] == b'%' {
            if ii >= inp.len() || inp[ii] != b'%' {
                break;
            }
            ii += 1;
            fi += 1;
            continue;
        }

        let suppress = if f[fi] == b'*' {
            fi += 1;
            true
        } else {
            false
        };

        let mut width: Option<usize> = None;
        while fi < f.len() && f[fi].is_ascii_digit() {
            let d = (f[fi] - b'0') as usize;
            width = Some(width.unwrap_or(0).saturating_mul(10).saturating_add(d));
            fi += 1;
        }

        let mut length = LengthMod::Default;
        if fi < f.len() {
            if f[fi] == b'h' {
                fi += 1;
                if fi < f.len() && f[fi] == b'h' {
                    fi += 1;
                    length = LengthMod::Hh;
                } else {
                    length = LengthMod::H;
                }
            } else if f[fi] == b'l' {
                fi += 1;
                if fi < f.len() && f[fi] == b'l' {
                    fi += 1;
                    length = LengthMod::Ll;
                } else {
                    length = LengthMod::L;
                }
            } else if f[fi] == b'I' {
                fi += 1;
                if fi + 1 < f.len() && f[fi] == b'6' && f[fi + 1] == b'4' {
                    fi += 2;
                    length = LengthMod::Ll;
                } else if fi + 1 < f.len() && f[fi] == b'3' && f[fi + 1] == b'2' {
                    fi += 2;
                } else {
                    length = LengthMod::Ll;
                }
            } else if matches!(f[fi], b'z' | b't' | b'j') {
                fi += 1;
                length = LengthMod::Ll;
            } else if f[fi] == b'w' {
                fi += 1;
                length = LengthMod::W;
            } else if f[fi] == b'L' {
                fi += 1;
                length = LengthMod::L;
            }
        }

        if fi >= f.len() {
            break;
        }
        let spec = f[fi];
        fi += 1;

        if spec == b'n' {
            if !suppress {
                let dst = unsafe { va.next_u64() as usize };
                if dst != 0 {
                    unsafe {
                        match length {
                            LengthMod::Hh => *(dst as *mut i8) = ii as i8,
                            LengthMod::H => *(dst as *mut i16) = ii as i16,
                            LengthMod::Ll => *(dst as *mut i64) = ii as i64,
                            _ => *(dst as *mut i32) = ii as i32,
                        }
                    }
                }
            }
            continue;
        }

        if !matches!(spec, b'c' | b'C' | b'[') {
            while ii < inp.len() && inp[ii].is_ascii_whitespace() {
                ii += 1;
            }
        }

        if ii >= inp.len() {
            if assigned == 0 {
                return UCRT_EOF;
            }
            break;
        }

        let max_w = width.unwrap_or(usize::MAX);
        match spec {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'p' => {
                let end_lim = inp.len().min(ii.saturating_add(max_w));
                let mut neg = false;
                if ii < end_lim && (inp[ii] == b'-' || inp[ii] == b'+') {
                    neg = inp[ii] == b'-';
                    ii += 1;
                }
                let radix: u32 = match spec {
                    b'o' => 8,
                    b'x' | b'X' | b'p' => {
                        if ii + 1 < end_lim
                            && inp[ii] == b'0'
                            && (inp[ii + 1] == b'x' || inp[ii + 1] == b'X')
                        {
                            ii += 2;
                        }
                        16
                    }
                    b'i' => {
                        if ii + 1 < end_lim
                            && inp[ii] == b'0'
                            && (inp[ii + 1] == b'x' || inp[ii + 1] == b'X')
                        {
                            ii += 2;
                            16
                        } else if ii < end_lim && inp[ii] == b'0' {
                            8
                        } else {
                            10
                        }
                    }
                    _ => 10,
                };
                let digit_start = ii;
                let mut acc: u64 = 0;
                while ii < end_lim {
                    let Some(d) = (inp[ii] as char).to_digit(radix) else {
                        break;
                    };
                    acc = acc.wrapping_mul(radix as u64).wrapping_add(d as u64);
                    ii += 1;
                }
                if ii == digit_start {
                    break;
                }
                let final_u64 = if neg { acc.wrapping_neg() } else { acc };
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    if dst != 0 {
                        unsafe {
                            if spec == b'p' {
                                *(dst as *mut usize) = final_u64 as usize;
                            } else {
                                match length {
                                    LengthMod::Hh => *(dst as *mut u8) = final_u64 as u8,
                                    LengthMod::H => *(dst as *mut u16) = final_u64 as u16,
                                    LengthMod::Ll => *(dst as *mut u64) = final_u64,
                                    _ => *(dst as *mut u32) = final_u64 as u32,
                                }
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b'f' | b'F' | b'e' | b'E' | b'g' | b'G' | b'a' | b'A' => {
                let start = ii;
                let end_lim = inp.len().min(ii.saturating_add(max_w));
                if ii < end_lim && (inp[ii] == b'-' || inp[ii] == b'+') {
                    ii += 1;
                }
                let mut saw_digit = false;
                while ii < end_lim && inp[ii].is_ascii_digit() {
                    saw_digit = true;
                    ii += 1;
                }
                if ii < end_lim && inp[ii] == b'.' {
                    ii += 1;
                    while ii < end_lim && inp[ii].is_ascii_digit() {
                        saw_digit = true;
                        ii += 1;
                    }
                }
                if saw_digit && ii < end_lim && (inp[ii] == b'e' || inp[ii] == b'E') {
                    let exp_pos = ii;
                    ii += 1;
                    if ii < end_lim && (inp[ii] == b'-' || inp[ii] == b'+') {
                        ii += 1;
                    }
                    let exp_digits = ii;
                    while ii < end_lim && inp[ii].is_ascii_digit() {
                        ii += 1;
                    }
                    if ii == exp_digits {
                        ii = exp_pos;
                    }
                }
                if !saw_digit {
                    break;
                }
                let Ok(val) = input[start..ii].parse::<f64>() else {
                    break;
                };
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    if dst != 0 {
                        unsafe {
                            if matches!(length, LengthMod::L | LengthMod::Ll) {
                                *(dst as *mut f64) = val;
                            } else {
                                *(dst as *mut f32) = val as f32;
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b's' | b'S' => {
                let start = ii;
                let end_lim = inp.len().min(ii.saturating_add(max_w));
                while ii < end_lim && !inp[ii].is_ascii_whitespace() {
                    ii += 1;
                }
                if ii == start {
                    break;
                }
                let token = &input[start..ii];
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    let cap = if secure {
                        unsafe { va.next_u64() as u32 as usize }
                    } else {
                        usize::MAX
                    };
                    let is_wide_arg = match (spec, length) {
                        (_, LengthMod::L | LengthMod::W) => true,
                        (_, LengthMod::H) => false,
                        (b'S', _) => !is_wide_fmt || !legacy_wide,
                        (b's', _) => is_wide_fmt && legacy_wide,
                        _ => false,
                    };
                    if dst != 0 && cap > 0 {
                        if is_wide_arg {
                            let units: Vec<u16> = token.encode_utf16().collect();
                            let n = units.len().min(cap - 1);
                            unsafe {
                                ptr::copy_nonoverlapping(units.as_ptr(), dst as *mut u16, n);
                                *(dst as *mut u16).add(n) = 0;
                            }
                        } else {
                            let b = token.as_bytes();
                            let n = b.len().min(cap - 1);
                            unsafe {
                                ptr::copy_nonoverlapping(b.as_ptr(), dst as *mut u8, n);
                                *(dst as *mut u8).add(n) = 0;
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b'c' | b'C' => {
                let count = width.unwrap_or(1);
                if ii + count > inp.len() {
                    break;
                }
                let slice = &inp[ii..ii + count];
                ii += count;
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    let cap = if secure {
                        unsafe { va.next_u64() as u32 as usize }
                    } else {
                        usize::MAX
                    };
                    let is_wide_arg = match (spec, length) {
                        (_, LengthMod::L | LengthMod::W) => true,
                        (_, LengthMod::H) => false,
                        (b'C', _) => !is_wide_fmt || !legacy_wide,
                        (b'c', _) => is_wide_fmt && legacy_wide,
                        _ => false,
                    };
                    if dst != 0 {
                        let n = slice.len().min(cap);
                        unsafe {
                            if is_wide_arg {
                                for (k, &b) in slice[..n].iter().enumerate() {
                                    *(dst as *mut u16).add(k) = b as u16;
                                }
                            } else {
                                ptr::copy_nonoverlapping(slice.as_ptr(), dst as *mut u8, n);
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            b'[' => {
                let mut negate = false;
                if fi < f.len() && f[fi] == b'^' {
                    negate = true;
                    fi += 1;
                }
                let mut set = [false; 256];
                let mut first_in_set = true;
                while fi < f.len() {
                    if f[fi] == b']' && !first_in_set {
                        fi += 1;
                        break;
                    }
                    first_in_set = false;
                    if fi + 2 < f.len() && f[fi + 1] == b'-' && f[fi + 2] != b']' {
                        let lo = f[fi];
                        let hi = f[fi + 2];
                        for c in lo..=hi {
                            set[c as usize] = true;
                        }
                        fi += 3;
                    } else {
                        set[f[fi] as usize] = true;
                        fi += 1;
                    }
                }
                let start = ii;
                let end_lim = inp.len().min(ii.saturating_add(max_w));
                while ii < end_lim {
                    let m = set[inp[ii] as usize];
                    if m == negate {
                        break;
                    }
                    ii += 1;
                }
                if ii == start {
                    break;
                }
                let token = &input[start..ii];
                if !suppress {
                    let dst = unsafe { va.next_u64() as usize };
                    let cap = if secure {
                        unsafe { va.next_u64() as u32 as usize }
                    } else {
                        usize::MAX
                    };
                    let is_wide_arg = matches!(length, LengthMod::L | LengthMod::W)
                        || (is_wide_fmt && legacy_wide && length != LengthMod::H);
                    if dst != 0 && cap > 0 {
                        if is_wide_arg {
                            let units: Vec<u16> = token.encode_utf16().collect();
                            let n = units.len().min(cap - 1);
                            unsafe {
                                ptr::copy_nonoverlapping(units.as_ptr(), dst as *mut u16, n);
                                *(dst as *mut u16).add(n) = 0;
                            }
                        } else {
                            let b = token.as_bytes();
                            let n = b.len().min(cap - 1);
                            unsafe {
                                ptr::copy_nonoverlapping(b.as_ptr(), dst as *mut u8, n);
                                *(dst as *mut u8).add(n) = 0;
                            }
                        }
                    }
                    assigned += 1;
                }
            }
            _ => break,
        }
    }
    assigned
}

pub unsafe extern "win64" fn __stdio_common_vsscanf(
    options: u64,
    buf: *const u8,
    buf_count: usize,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let input_bytes = unsafe {
        let mut n = 0usize;
        while n < buf_count && *buf.add(n) != 0 {
            n += 1;
        }
        std::slice::from_raw_parts(buf, n)
    };
    let input_str = String::from_utf8_lossy(input_bytes);
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    unsafe { scan_core(&input_str, &fmt_str, options, false, arglist) }
}

pub unsafe extern "win64" fn __stdio_common_vswscanf(
    options: u64,
    buf: *const u16,
    buf_count: usize,
    fmt: *const u16,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if buf.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let input_units = unsafe {
        let mut n = 0usize;
        while n < buf_count && *buf.add(n) != 0 {
            n += 1;
        }
        std::slice::from_raw_parts(buf, n)
    };
    let input_str = String::from_utf16_lossy(input_units);
    let fmt_str = String::from_utf16_lossy(unsafe { read_utf16_slice(fmt) });
    unsafe { scan_core(&input_str, &fmt_str, options, true, arglist) }
}

pub unsafe extern "win64" fn __stdio_common_vfscanf(
    options: u64,
    stream: *mut WinFile,
    fmt: *const u8,
    _locale: *mut c_void,
    arglist: *const u64,
) -> i32 {
    if stream.is_null() || fmt.is_null() {
        set_ucrt_errno(UCRT_EINVAL);
        return UCRT_EOF;
    }
    let mut line = Vec::new();
    unsafe {
        (*stream).lock.lock();
        let mut b = [0u8; 1];
        while line.len() < 4096 {
            if read_bytes_locked(&mut *stream, &mut b) == 0 {
                break;
            }
            line.push(b[0]);
            if b[0] == b'\n' {
                break;
            }
        }
        (*stream).lock.unlock();
    }
    if line.is_empty() {
        return UCRT_EOF;
    }
    let input_str = String::from_utf8_lossy(&line);
    let fmt_str = unsafe { CStr::from_ptr(fmt.cast::<c_char>()) }.to_string_lossy();
    unsafe { scan_core(&input_str, &fmt_str, options, false, arglist) }
}
