use super::*;

pub(super) fn update_guard_pages(start: usize, end: usize, protect: u32) {
    let is_guard = (protect & PAGE_GUARD) != 0;
    let start_page = page_down(start);
    if !is_guard {
        for slot in &GUARD_PAGES {
            let p = slot.page.load(Ordering::Acquire);
            if p != 0 && p >= start_page && p < end {
                let _ = slot
                    .page
                    .compare_exchange(p, 0, Ordering::AcqRel, Ordering::Acquire);
            }
        }
        return;
    }
    let restore = protect & !PAGE_GUARD;
    let mut page = start_page;
    while page < end {
        let mut updated = false;
        for slot in &GUARD_PAGES {
            if slot.page.load(Ordering::Acquire) == page {
                slot.restore_prot.store(restore, Ordering::Release);
                updated = true;
                break;
            }
        }
        if !updated {
            for slot in &GUARD_PAGES {
                if slot
                    .page
                    .compare_exchange(0, page, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    slot.restore_prot.store(restore, Ordering::Release);
                    break;
                }
            }
        }
        page = page.saturating_add(PAGE_SIZE);
    }
}

pub(super) fn is_guard_page_active(page: usize) -> bool {
    GUARD_PAGES
        .iter()
        .any(|slot| slot.page.load(Ordering::Acquire) == page)
}

pub(super) fn page_down(addr: usize) -> usize {
    addr & !(PAGE_SIZE - 1)
}

pub(super) fn align_up(val: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (val.saturating_add(align - 1)) & !(align - 1)
}

pub fn win_prot_to_posix(prot: u32) -> libc::c_int {
    if (prot & PAGE_GUARD) != 0 {
        return libc::PROT_NONE;
    }
    match prot & 0xFF {
        PAGE_NOACCESS | 0 => libc::PROT_NONE,
        PAGE_READONLY => libc::PROT_READ,
        PAGE_READWRITE | PAGE_WRITECOPY => libc::PROT_READ | libc::PROT_WRITE,
        PAGE_EXECUTE => libc::PROT_EXEC,
        PAGE_EXECUTE_READ => libc::PROT_READ | libc::PROT_EXEC,
        PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY => {
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC
        }
        _ => libc::PROT_READ | libc::PROT_WRITE,
    }
}

pub(super) fn file_map_access_to_prot(access: u32) -> (libc::c_int, u32) {
    let write = (access & FILE_MAP_WRITE) != 0;
    let exec = (access & FILE_MAP_EXECUTE) != 0;
    let read = (access & FILE_MAP_READ) != 0 || write;
    match (read, write, exec) {
        (_, true, true) => (
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            PAGE_EXECUTE_READWRITE,
        ),
        (_, true, false) => (libc::PROT_READ | libc::PROT_WRITE, PAGE_READWRITE),
        (_, false, true) => (libc::PROT_READ | libc::PROT_EXEC, PAGE_EXECUTE_READ),
        (true, false, false) => (libc::PROT_READ, PAGE_READONLY),
        (false, false, false) => (libc::PROT_READ | libc::PROT_WRITE, PAGE_READWRITE),
    }
}

pub(super) fn find_vma_entry<'a>(table: &'a BTreeMap<usize, VmaEntry>, addr: usize) -> Option<&'a VmaEntry> {
    let (_, entry) = table.range(..=addr).next_back()?;
    if addr < entry.base.saturating_add(entry.len) {
        Some(entry)
    } else {
        None
    }
}

pub(super) fn update_vma_range(
    table: &mut BTreeMap<usize, VmaEntry>,
    start: usize,
    end: usize,
    new_state: Option<u32>,
    new_protect: u32,
) -> Option<u32> {
    // Entries never overlap and are keyed by their base, so the ones over [start, end) are the last one at or below
    // `start` (when it reaches past it) and every one whose base is inside the range: no walk over the entries below
    // `start`, which made each commit and decommit linear in the table (thousands of entries for a title that maps
    // and unmaps 64 KiB pages as it streams)
    let keys: Vec<usize> = if start < end {
        let mut keys: Vec<usize> = table
            .range(..=start)
            .next_back()
            .filter(|(_, v)| v.base.saturating_add(v.len) > start)
            .map(|(&k, _)| k)
            .into_iter()
            .collect();
        keys.extend(
            table
                .range((std::ops::Bound::Excluded(start), std::ops::Bound::Excluded(end)))
                .map(|(&k, _)| k),
        );
        keys
    } else {
        table
            .range(..end)
            .filter(|(_, v)| v.base.saturating_add(v.len) > start)
            .map(|(&k, _)| k)
            .collect()
    };
    if keys.is_empty() {
        return None;
    }

    let mut first_old_protect = None;
    for key in keys {
        let Some(v) = table.remove(&key) else {
            continue;
        };
        let v_end = v.base.saturating_add(v.len);
        let ov_start = start.max(v.base);
        let ov_end = end.min(v_end);
        if first_old_protect.is_none() {
            first_old_protect = Some(v.protect);
        }
        if v.base < ov_start {
            table.insert(
                v.base,
                VmaEntry {
                    base: v.base,
                    len: ov_start - v.base,
                    ..v
                },
            );
        }
        table.insert(
            ov_start,
            VmaEntry {
                base: ov_start,
                len: ov_end - ov_start,
                state: new_state.unwrap_or(v.state),
                protect: new_protect,
                ..v
            },
        );
        if ov_end < v_end {
            table.insert(
                ov_end,
                VmaEntry {
                    base: ov_end,
                    len: v_end - ov_end,
                    ..v
                },
            );
        }
    }
    first_old_protect
}

pub fn register_image_vma(base: usize, size: usize, protect: u32) {
    let len = align_up(size.max(PAGE_SIZE), PAGE_SIZE);
    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    table.insert(
        base,
        VmaEntry {
            base,
            len,
            state: MEM_COMMIT,
            mem_type: MEM_IMAGE,
            protect,
            alloc_base: base,
            alloc_protect: protect,
        },
    );
}

pub fn query_vma(addr: usize) -> Option<(usize, usize, u32, u32)> {
    let table = VMA_TABLE.read().unwrap_or_else(|e| e.into_inner());
    let entry = find_vma_entry(&table, addr)?;
    Some((entry.base, entry.len, entry.state, entry.protect))
}

pub fn try_handle_guard_page_fault(fault_addr: usize) -> bool {
    let page = page_down(fault_addr);
    if page == 0 {
        return false;
    }
    for slot in &GUARD_PAGES {
        if slot.page.load(Ordering::Acquire) == page {
            let new_protect = slot.restore_prot.load(Ordering::Acquire);
            if slot
                .page
                .compare_exchange(page, 0, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                let rc = unsafe {
                    libc::mprotect(
                        page as *mut c_void,
                        PAGE_SIZE,
                        win_prot_to_posix(new_protect),
                    )
                };
                return rc == 0;
            }
        }
    }
    false
}

pub(super) fn ensure_guard_hook() {
    GUARD_HOOK_ONCE.call_once(|| {
        larp_loader::linux::signal::set_guard_fault_hook(try_handle_guard_page_fault);
    });
}

pub fn init_vma_hook() {
    larp_loader::linux::mmap::set_external_vma_query(query_vma);
    ensure_guard_hook();
}
