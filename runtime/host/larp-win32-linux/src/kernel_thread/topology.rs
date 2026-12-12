use super::*;

pub(super) fn thread_object_for_handle(h: *mut c_void) -> Option<Arc<ThreadObject>> {
    let entry = handles::get_wait(h as usize)?;
    match &entry.kind {
        WaitKind::Thread(obj) => Some(Arc::clone(obj)),
        _ => None,
    }
}

pub(super) fn tid_for_thread_handle(h: *mut c_void) -> Option<u32> {
    if h as usize == CURRENT_THREAD_HANDLE {
        return Some(current_tid());
    }
    thread_object_for_handle(h).map(|obj| obj.tid.load(Ordering::Acquire))
}

pub(super) fn online_cpu_count() -> u32 {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n > 0 { n as u32 } else { 1 }
}

fn parse_cpu_list_mask(s: &str) -> u64 {
    let mut mask = 0u64;
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.parse::<u32>(), b.parse::<u32>()) {
                for cpu in lo..=hi.min(63) {
                    mask |= 1u64 << cpu;
                }
            }
        } else if let Ok(cpu) = part.parse::<u32>() {
            if cpu < 64 {
                mask |= 1u64 << cpu;
            }
        }
    }
    mask
}

fn parse_cache_size(s: &str) -> u32 {
    let t = s.trim();
    if let Some(n) = t.strip_suffix('K').and_then(|v| v.parse::<u32>().ok()) {
        n.saturating_mul(1024)
    } else if let Some(n) = t.strip_suffix('M').and_then(|v| v.parse::<u32>().ok()) {
        n.saturating_mul(1024 * 1024)
    } else {
        t.parse::<u32>().unwrap_or(0)
    }
}

pub(crate) fn query_topology() -> (Vec<CoreTopology>, Vec<CacheTopology>) {
    let count = online_cpu_count().min(64);
    let mut core_masks: BTreeMap<u64, u8> = BTreeMap::new();
    let mut seen_caches: BTreeSet<(u8, u32, u64)> = BTreeSet::new();
    let mut caches = Vec::new();

    for cpu in 0..count {
        let base = format!("/sys/devices/system/cpu/cpu{cpu}");
        let sibs = std::fs::read_to_string(format!("{base}/topology/thread_siblings_list"))
            .map(|s| parse_cpu_list_mask(&s))
            .unwrap_or(1u64 << cpu);
        let mask = if sibs == 0 { 1u64 << cpu } else { sibs };
        let cap = std::fs::read_to_string(format!("{base}/cpu_capacity"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(1024);
        let eff = if cap >= 1024 { 1 } else { 0 };
        core_masks.entry(mask).or_insert(eff);

        for idx in 0..8 {
            let cdir = format!("{base}/cache/index{idx}");
            let Ok(level_s) = std::fs::read_to_string(format!("{cdir}/level")) else {
                continue;
            };
            let level = level_s.trim().parse::<u8>().unwrap_or(0);
            if level == 0 {
                continue;
            }
            let ctype = match std::fs::read_to_string(format!("{cdir}/type"))
                .unwrap_or_default()
                .trim()
            {
                "Instruction" => 1u32,
                "Data" => 2u32,
                _ => 0u32,
            };
            let shared = std::fs::read_to_string(format!("{cdir}/shared_cpu_list"))
                .map(|s| parse_cpu_list_mask(&s))
                .unwrap_or(mask);
            let shared_mask = if shared == 0 { mask } else { shared };
            if !seen_caches.insert((level, ctype, shared_mask)) {
                continue;
            }
            let size_bytes = std::fs::read_to_string(format!("{cdir}/size"))
                .map(|s| parse_cache_size(&s))
                .unwrap_or(0);
            let line_size = std::fs::read_to_string(format!("{cdir}/coherency_line_size"))
                .ok()
                .and_then(|s| s.trim().parse::<u16>().ok())
                .unwrap_or(64);
            let assoc = std::fs::read_to_string(format!("{cdir}/ways_of_associativity"))
                .ok()
                .and_then(|s| s.trim().parse::<u8>().ok())
                .unwrap_or(8);
            caches.push(CacheTopology {
                level,
                associativity: assoc,
                line_size,
                size_bytes,
                cache_type: ctype,
                mask: shared_mask,
            });
        }
    }

    let min_eff = core_masks.values().copied().min().unwrap_or(0);
    let cores: Vec<CoreTopology> = core_masks
        .into_iter()
        .map(|(mask, eff)| CoreTopology {
            mask,
            efficiency_class: eff.saturating_sub(min_eff),
        })
        .collect();
    (cores, caches)
}

pub(crate) fn build_logical_processor_info_ex(relation: u32) -> Vec<u8> {
    let (cores, caches) = query_topology();
    let all_mask = cores.iter().fold(0u64, |acc, c| acc | c.mask);
    let active_count = online_cpu_count().min(64) as u8;
    let mut out = Vec::new();

    if relation == RELATION_PROCESSOR_CORE || relation == RELATION_ALL {
        for core in &cores {
            let mut rec = [0u8; 48];
            rec[0..4].copy_from_slice(&RELATION_PROCESSOR_CORE.to_le_bytes());
            rec[4..8].copy_from_slice(&48u32.to_le_bytes());
            rec[8] = u8::from(core.mask.count_ones() > 1);
            rec[9] = core.efficiency_class;
            rec[30..32].copy_from_slice(&1u16.to_le_bytes());
            rec[32..40].copy_from_slice(&core.mask.to_le_bytes());
            rec[40..42].copy_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&rec);
        }
    }

    if relation == RELATION_NUMA_NODE || relation == RELATION_ALL {
        let mut rec = [0u8; 48];
        rec[0..4].copy_from_slice(&RELATION_NUMA_NODE.to_le_bytes());
        rec[4..8].copy_from_slice(&48u32.to_le_bytes());
        rec[32..40].copy_from_slice(&all_mask.to_le_bytes());
        rec[40..42].copy_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&rec);
    }

    if relation == RELATION_CACHE || relation == RELATION_ALL {
        for cache in &caches {
            let mut rec = [0u8; 56];
            rec[0..4].copy_from_slice(&RELATION_CACHE.to_le_bytes());
            rec[4..8].copy_from_slice(&56u32.to_le_bytes());
            rec[8] = cache.level;
            rec[9] = cache.associativity;
            rec[10..12].copy_from_slice(&cache.line_size.to_le_bytes());
            rec[12..16].copy_from_slice(&cache.size_bytes.to_le_bytes());
            rec[16..20].copy_from_slice(&cache.cache_type.to_le_bytes());
            rec[38..40].copy_from_slice(&1u16.to_le_bytes());
            rec[40..48].copy_from_slice(&cache.mask.to_le_bytes());
            rec[48..50].copy_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&rec);
        }
    }

    if relation == RELATION_PROCESSOR_PACKAGE || relation == RELATION_ALL {
        let mut rec = [0u8; 48];
        rec[0..4].copy_from_slice(&RELATION_PROCESSOR_PACKAGE.to_le_bytes());
        rec[4..8].copy_from_slice(&48u32.to_le_bytes());
        rec[30..32].copy_from_slice(&1u16.to_le_bytes());
        rec[32..40].copy_from_slice(&all_mask.to_le_bytes());
        rec[40..42].copy_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&rec);
    }

    if relation == RELATION_GROUP || relation == RELATION_ALL {
        let mut rec = [0u8; 80];
        rec[0..4].copy_from_slice(&RELATION_GROUP.to_le_bytes());
        rec[4..8].copy_from_slice(&80u32.to_le_bytes());
        rec[8..10].copy_from_slice(&1u16.to_le_bytes());
        rec[10..12].copy_from_slice(&1u16.to_le_bytes());
        rec[32] = active_count;
        rec[33] = active_count;
        rec[72..80].copy_from_slice(&all_mask.to_le_bytes());
        out.extend_from_slice(&rec);
    }

    out
}

pub(crate) unsafe extern "win64" fn get_logical_processor_information_ex(
    relationship: u32,
    buffer: *mut u8,
    return_length: *mut u32,
) -> i32 {
    if return_length.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let bytes = build_logical_processor_info_ex(relationship);
    let needed = bytes.len() as u32;
    let avail = unsafe { *return_length };
    unsafe { *return_length = needed };
    if buffer.is_null() || avail < needed {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
        return 0;
    }
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, bytes.len()) };
    1
}
