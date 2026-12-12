use super::*;

pub(super) unsafe extern "win64" fn query_performance_counter(counter: *mut i64) -> i32 {
    if counter.is_null() {
        return 0;
    }
    let (sec, nsec) = clock_monotonic();
    unsafe { *counter = sec.saturating_mul(QPC_FREQ).saturating_add(nsec / 100) };
    1
}

pub(super) unsafe extern "win64" fn query_performance_frequency(freq: *mut i64) -> i32 {
    if freq.is_null() {
        return 0;
    }
    unsafe { *freq = QPC_FREQ };
    1
}

pub(super) unsafe extern "win64" fn get_tick_count64() -> u64 {
    let (sec, nsec) = clock_monotonic();
    (sec as u64)
        .saturating_mul(1_000)
        .saturating_add((nsec as u64) / 1_000_000)
}

pub(super) unsafe extern "win64" fn get_tick_count() -> u32 {
    (unsafe { get_tick_count64() }) as u32
}

pub(super) unsafe extern "win64" fn get_system_time(st: *mut SystemTime) {
    if st.is_null() {
        return;
    }
    let (sec, nsec) = clock_realtime();
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::gmtime_r(&sec, &mut tm) };
    unsafe { *st = tm_to_system_time(&tm, (nsec / 1_000_000) as u16) };
}

pub(super) unsafe extern "win64" fn get_local_time(st: *mut SystemTime) {
    if st.is_null() {
        return;
    }
    let (sec, nsec) = clock_realtime();
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&sec, &mut tm) };
    unsafe { *st = tm_to_system_time(&tm, (nsec / 1_000_000) as u16) };
}

pub(super) unsafe extern "win64" fn get_system_time_as_file_time(ft: *mut FileTime) {
    if ft.is_null() {
        return;
    }
    let (sec, nsec) = clock_realtime();
    unsafe { *ft = unix_to_filetime(sec, nsec) };
}

pub(super) unsafe extern "win64" fn file_time_to_system_time(ft: *const FileTime, st: *mut SystemTime) -> i32 {
    if ft.is_null() || st.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (sec, nsec) = filetime_to_unix(unsafe { *ft });
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    if unsafe { libc::gmtime_r(&sec, &mut tm) }.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    unsafe { *st = tm_to_system_time(&tm, (nsec / 1_000_000) as u16) };
    1
}

pub(super) unsafe extern "win64" fn system_time_to_file_time(st: *const SystemTime, ft: *mut FileTime) -> i32 {
    if st.is_null() || ft.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let s = unsafe { *st };
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    tm.tm_year = (s.year as i32) - 1900;
    tm.tm_mon = (s.month as i32) - 1;
    tm.tm_mday = s.day as i32;
    tm.tm_hour = s.hour as i32;
    tm.tm_min = s.minute as i32;
    tm.tm_sec = s.second as i32;
    let secs = unsafe { libc::timegm(&mut tm) };
    unsafe { *ft = unix_to_filetime(secs, (s.milliseconds as i64) * 1_000_000) };
    1
}

pub(super) unsafe extern "win64" fn get_time_zone_information(tzi: *mut TimeZoneInformation) -> u32 {
    if tzi.is_null() {
        return 0xFFFF_FFFF;
    }
    let now = unsafe { libc::time(std::ptr::null_mut()) };
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe { libc::localtime_r(&now, &mut tm) };
    // Win32 Bias is UTC - local in minutes (opposite sign of POSIX tm_gmtoff).
    let bias_mins = -(tm.tm_gmtoff / 60) as i32;
    let mut out = TimeZoneInformation {
        bias: bias_mins,
        standard_name: [0; 32],
        standard_date: SystemTime::default(),
        standard_bias: 0,
        daylight_name: [0; 32],
        daylight_date: SystemTime::default(),
        daylight_bias: 0,
    };
    write_utf16_fixed(&mut out.standard_name, "UTC");
    write_utf16_fixed(&mut out.daylight_name, "UTC");
    unsafe { *tzi = out };
    if tm.tm_isdst > 0 { 2 } else { 1 }
}

pub(super) unsafe extern "win64" fn get_time_zone_information_for_year(
    _year: u16,
    _dtzi: *const c_void,
    tzi: *mut TimeZoneInformation,
) -> i32 {
    i32::from(unsafe { get_time_zone_information(tzi) } != 0xFFFF_FFFF)
}

pub(super) unsafe extern "win64" fn get_dynamic_time_zone_information(
    dtzi: *mut DynamicTimeZoneInformation,
) -> u32 {
    if dtzi.is_null() {
        return 0xFFFF_FFFF;
    }
    let mut tzi = TimeZoneInformation {
        bias: 0,
        standard_name: [0; 32],
        standard_date: SystemTime::default(),
        standard_bias: 0,
        daylight_name: [0; 32],
        daylight_date: SystemTime::default(),
        daylight_bias: 0,
    };
    let rc = unsafe { get_time_zone_information(&mut tzi) };
    let mut out = DynamicTimeZoneInformation {
        bias: tzi.bias,
        standard_name: tzi.standard_name,
        standard_date: tzi.standard_date,
        standard_bias: tzi.standard_bias,
        daylight_name: tzi.daylight_name,
        daylight_date: tzi.daylight_date,
        daylight_bias: tzi.daylight_bias,
        time_zone_key_name: [0; 128],
        dynamic_daylight_time_disabled: 0,
        _pad: [0; 3],
    };
    write_utf16_fixed(&mut out.time_zone_key_name, "UTC");
    unsafe { *dtzi = out };
    rc
}

pub(super) unsafe extern "win64" fn get_system_info(info: *mut SystemInfo) {
    if info.is_null() {
        return;
    }
    let cpus = online_cpu_count();
    let mask = if cpus >= 64 {
        usize::MAX
    } else {
        (1usize << cpus) - 1
    };
    unsafe {
        *info = SystemInfo {
            processor_architecture: 9,
            reserved: 0,
            page_size: 4096,
            min_application_address: 0x10000usize as *mut c_void,
            max_application_address: 0x0000_7FFF_FFFE_FFFFusize as *mut c_void,
            active_processor_mask: mask,
            number_of_processors: cpus,
            processor_type: 8664,
            allocation_granularity: 65536,
            processor_level: 6,
            processor_revision: 0,
        };
    }
}

pub(super) unsafe extern "win64" fn get_logical_processor_information(
    buffer: *mut LogicalProcessorInfo,
    return_length: *mut u32,
) -> i32 {
    if return_length.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let (cores, caches) = query_topology();
    let all_mask = cores.iter().fold(0u64, |acc, c| acc | c.mask) as usize;
    let mut recs = Vec::with_capacity(cores.len() + caches.len() + 2);
    for core in &cores {
        let mut data = [0u8; 16];
        data[0] = u8::from(core.mask.count_ones() > 1);
        recs.push(LogicalProcessorInfo {
            processor_mask: core.mask as usize,
            relationship: 0,
            _pad: 0,
            data,
        });
    }
    recs.push(LogicalProcessorInfo {
        processor_mask: all_mask,
        relationship: 1,
        _pad: 0,
        data: [0; 16],
    });
    for cache in &caches {
        let mut data = [0u8; 16];
        data[0] = cache.level;
        data[1] = cache.associativity;
        data[2..4].copy_from_slice(&cache.line_size.to_le_bytes());
        data[4..8].copy_from_slice(&cache.size_bytes.to_le_bytes());
        data[8..12].copy_from_slice(&cache.cache_type.to_le_bytes());
        recs.push(LogicalProcessorInfo {
            processor_mask: cache.mask as usize,
            relationship: 2,
            _pad: 0,
            data,
        });
    }
    recs.push(LogicalProcessorInfo {
        processor_mask: all_mask,
        relationship: 3,
        _pad: 0,
        data: [0; 16],
    });

    let needed = (recs.len() * std::mem::size_of::<LogicalProcessorInfo>()) as u32;
    let avail = unsafe { *return_length };
    unsafe { *return_length = needed };
    if buffer.is_null() || avail < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(recs.as_ptr(), buffer, recs.len()) };
    1
}

pub(super) unsafe extern "win64" fn global_memory_status_ex(status: *mut MemoryStatusEx) -> i32 {
    if status.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut si: libc::sysinfo = unsafe { std::mem::zeroed() };
    let (total_phys, avail_phys, total_swap, free_swap) = if unsafe { libc::sysinfo(&mut si) } == 0
    {
        let unit = (si.mem_unit as u64).max(1);
        (
            (si.totalram as u64).saturating_mul(unit),
            (si.freeram as u64)
                .saturating_add(si.bufferram as u64)
                .saturating_mul(unit),
            (si.totalswap as u64).saturating_mul(unit),
            (si.freeswap as u64).saturating_mul(unit),
        )
    } else {
        let fallback = 16u64 * 1024 * 1024 * 1024;
        (fallback, fallback / 2, 0, 0)
    };
    let load = if total_phys > 0 {
        (((total_phys.saturating_sub(avail_phys)) * 100) / total_phys).min(100) as u32
    } else {
        50
    };
    let total_virt = 0x0000_7FFF_FFFE_0000u64;
    unsafe {
        (*status).memory_load = load;
        (*status).total_phys = total_phys;
        (*status).avail_phys = avail_phys;
        (*status).total_page_file = total_phys.saturating_add(total_swap);
        (*status).avail_page_file = avail_phys.saturating_add(free_swap);
        (*status).total_virtual = total_virt;
        (*status).avail_virtual = total_virt.saturating_sub(1024 * 1024 * 1024);
        (*status).avail_extended_virtual = 0;
    }
    1
}
