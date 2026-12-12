use super::*;

pub(super) fn mmap_constrained(
    len: usize,
    prot: libc::c_int,
    lowest: usize,
    highest: usize,
    alignment: usize,
) -> Option<usize> {
    let align = if alignment.is_power_of_two() && alignment >= ALLOC_GRANULARITY {
        alignment
    } else {
        ALLOC_GRANULARITY
    };
    let has_bounds = lowest != 0 || highest != 0;
    if !has_bounds && align <= PAGE_SIZE {
        let p = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        return (p != libc::MAP_FAILED).then_some(p as usize);
    }

    if !has_bounds {
        let extra = len.checked_add(align)?;
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                extra,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return None;
        }
        let raw_addr = raw as usize;
        let aligned = align_up(raw_addr, align);
        let head = aligned - raw_addr;
        let tail_start = aligned + len;
        let tail = (raw_addr + extra).saturating_sub(tail_start);
        if head > 0 {
            unsafe {
                libc::munmap(raw, head);
            }
        }
        if tail > 0 {
            unsafe {
                libc::munmap(tail_start as *mut c_void, tail);
            }
        }
        return Some(aligned);
    }

    let lo = align_up(lowest.max(ALLOC_GRANULARITY), align);
    let hi = if highest == 0 {
        USER_VA_LIMIT
    } else {
        highest.min(USER_VA_LIMIT)
    };
    if lo.saturating_add(len) > hi {
        return None;
    }

    let table = VMA_TABLE.read().unwrap_or_else(|e| e.into_inner());
    let mut cand = lo;
    let step = align.max(ALLOC_GRANULARITY);
    while cand.saturating_add(len) <= hi {
        if let Some((_, existing)) = table.range(..cand.saturating_add(len)).next_back() {
            let ex_end = existing.base.saturating_add(existing.len);
            if ex_end > cand {
                cand = align_up(ex_end, step);
                continue;
            }
        }
        let p = unsafe {
            libc::mmap(
                cand as *mut c_void,
                len,
                prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p != libc::MAP_FAILED {
            return Some(p as usize);
        }
        cand = cand.saturating_add(step);
    }
    None
}

pub fn virtual_alloc2(
    addr: usize,
    size: usize,
    alloc_type: u32,
    lowest: usize,
    highest: usize,
    alignment: usize,
    protect: u32,
) -> usize {
    if size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }

    let is_reserve = (alloc_type & (MEM_RESERVE | MEM_RESERVE_PLACEHOLDER)) != 0;
    let is_commit = (alloc_type & MEM_COMMIT) != 0;
    let is_reset = (alloc_type & (MEM_RESET | MEM_RESET_UNDO)) != 0;

    if is_reset && !is_reserve && !is_commit {
        if addr == 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            return 0;
        }
        let start = page_down(addr);
        let end = align_up(addr.saturating_add(size), PAGE_SIZE);
        let len = end.saturating_sub(start);
        if (alloc_type & MEM_RESET) != 0 && len > 0 {
            unsafe {
                libc::madvise(start as *mut c_void, len, libc::MADV_DONTNEED);
            }
        }
        return start;
    }

    if (protect & PAGE_GUARD) != 0 {
        ensure_guard_hook();
    }

    if is_commit && !is_reserve && addr != 0 {
        let start = page_down(addr);
        let end = align_up(addr.saturating_add(size), PAGE_SIZE);
        let len = end - start;
        let posix_prot = win_prot_to_posix(protect);
        let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        let rc = unsafe { libc::mprotect(start as *mut c_void, len, posix_prot) };
        if rc != 0 {
            set_last_error(ERROR_INVALID_ADDRESS);
            return 0;
        }
        update_guard_pages(start, end, protect);
        let _ = update_vma_range(&mut table, start, end, Some(MEM_COMMIT), protect);
        return start;
    }

    let len = align_up(size, PAGE_SIZE);
    let state = if is_commit { MEM_COMMIT } else { MEM_RESERVE };
    let eff_protect = if is_commit { protect } else { PAGE_NOACCESS };
    let posix_prot = if is_commit {
        win_prot_to_posix(protect)
    } else {
        libc::PROT_NONE
    };

    let mapped = if addr != 0 {
        let target = page_down(addr);
        let p = unsafe {
            libc::mmap(
                target as *mut c_void,
                len,
                posix_prot,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if p == libc::MAP_FAILED {
            None
        } else {
            Some(p as usize)
        }
    } else {
        mmap_constrained(len, posix_prot, lowest, highest, alignment)
    };

    let Some(base) = mapped else {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return 0;
    };

    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    update_guard_pages(base, base.saturating_add(len), eff_protect);
    table.insert(
        base,
        VmaEntry {
            base,
            len,
            state,
            mem_type: MEM_PRIVATE,
            protect: eff_protect,
            alloc_base: base,
            alloc_protect: protect,
        },
    );
    base
}

pub fn virtual_free(addr: usize, size: usize, free_type: u32) -> bool {
    if addr == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return false;
    }

    const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
    const MEM_PRESERVE_PLACEHOLDER: u32 = 0x2;
    if (free_type & (MEM_PRESERVE_PLACEHOLDER | MEM_COALESCE_PLACEHOLDERS)) != 0 {
        if (free_type & MEM_PRESERVE_PLACEHOLDER) != 0 && size != 0 {
            let start = page_down(addr);
            let end = align_up(addr.saturating_add(size), PAGE_SIZE);
            if end > start {
                let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
                unsafe {
                    libc::madvise(start as *mut c_void, end - start, libc::MADV_DONTNEED);
                    libc::mprotect(start as *mut c_void, end - start, libc::PROT_NONE);
                }
                update_guard_pages(start, end, 0);
                let _ = update_vma_range(&mut table, start, end, Some(MEM_RESERVE), 0);
            }
        }
        return true;
    }

    if (free_type & MEM_RELEASE) != 0 {
        let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        let alloc_base = match find_vma_entry(&table, addr) {
            Some(e) => e.alloc_base,
            None => {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            }
        };
        let keys: Vec<usize> = table
            .values()
            .filter(|v| v.alloc_base == alloc_base)
            .map(|v| v.base)
            .collect();
        let mut min_base = usize::MAX;
        let mut max_end = 0usize;
        for k in keys {
            if let Some(v) = table.remove(&k) {
                min_base = min_base.min(v.base);
                max_end = max_end.max(v.base.saturating_add(v.len));
            }
        }
        drop(table);
        if min_base < max_end {
            update_guard_pages(min_base, max_end, 0);
            unsafe {
                libc::munmap(min_base as *mut c_void, max_end - min_base);
            }
        }
        return true;
    }

    if (free_type & MEM_DECOMMIT) != 0 {
        let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
        let (start, end) = if size == 0 {
            let Some(e) = find_vma_entry(&table, addr) else {
                set_last_error(ERROR_INVALID_ADDRESS);
                return false;
            };
            let ab = e.alloc_base;
            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for v in table.values().filter(|v| v.alloc_base == ab) {
                lo = lo.min(v.base);
                hi = hi.max(v.base.saturating_add(v.len));
            }
            (lo, hi)
        } else {
            (
                page_down(addr),
                align_up(addr.saturating_add(size), PAGE_SIZE),
            )
        };
        let len = end.saturating_sub(start);
        if len == 0 {
            return true;
        }
        let rc = unsafe {
            libc::madvise(start as *mut c_void, len, libc::MADV_DONTNEED);
            libc::mprotect(start as *mut c_void, len, libc::PROT_NONE)
        };
        if rc != 0 {
            set_last_error(ERROR_INVALID_ADDRESS);
            return false;
        }
        update_guard_pages(start, end, 0);
        let _ = update_vma_range(&mut table, start, end, Some(MEM_RESERVE), 0);
        return true;
    }

    set_last_error(ERROR_INVALID_PARAMETER);
    false
}

pub fn virtual_protect(addr: usize, size: usize, new_protect: u32) -> Option<u32> {
    if addr == 0 || size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return None;
    }
    if (new_protect & PAGE_GUARD) != 0 {
        ensure_guard_hook();
    }
    let start = page_down(addr);
    let end = align_up(addr.saturating_add(size), PAGE_SIZE);
    let len = end - start;
    let mut table = VMA_TABLE.write().unwrap_or_else(|e| e.into_inner());
    let adding_guard = (new_protect & PAGE_GUARD) != 0;
    if adding_guard {
        update_guard_pages(start, end, new_protect);
    }
    let rc = unsafe { libc::mprotect(start as *mut c_void, len, win_prot_to_posix(new_protect)) };
    if rc != 0 {
        if adding_guard {
            update_guard_pages(start, end, 0);
        }
        set_last_error(ERROR_INVALID_ADDRESS);
        return None;
    }
    if !adding_guard {
        update_guard_pages(start, end, new_protect);
    }
    let old = update_vma_range(&mut table, start, end, None, new_protect).unwrap_or(PAGE_READWRITE);
    Some(old)
}

pub fn virtual_query(addr: usize) -> MemoryBasicInformation {
    let table = VMA_TABLE.read().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = find_vma_entry(&table, addr) {
        let base = page_down(addr);
        let end = entry.base.saturating_add(entry.len);
        let mut protect = entry.protect;
        if (protect & PAGE_GUARD) != 0 && !is_guard_page_active(base) {
            protect &= !PAGE_GUARD;
        }
        return MemoryBasicInformation {
            base_address: base,
            allocation_base: entry.alloc_base,
            allocation_protect: entry.alloc_protect,
            partition_id: 0,
            _pad0: 0,
            region_size: end.saturating_sub(base),
            state: entry.state,
            protect,
            mem_type: entry.mem_type,
            _pad1: 0,
        };
    }

    let base = page_down(addr);
    let next_base = table
        .range(base..)
        .next()
        .map(|(&k, _)| k)
        .unwrap_or(USER_VA_LIMIT);
    MemoryBasicInformation {
        base_address: base,
        allocation_base: 0,
        allocation_protect: 0,
        partition_id: 0,
        _pad0: 0,
        region_size: next_base.saturating_sub(base),
        state: MEM_FREE,
        protect: PAGE_NOACCESS,
        mem_type: 0,
        _pad1: 0,
    }
}

pub(super) fn heap_alloc_raw(size: usize, zero: bool) -> *mut c_void {
    let total = match size.checked_add(HEAP_HEADER_SIZE) {
        Some(n) => n,
        None => {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return ptr::null_mut();
        }
    };
    let raw = if zero {
        unsafe { libc::calloc(1, total) }
    } else {
        unsafe { libc::malloc(total) }
    };
    if raw.is_null() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    unsafe {
        *(raw as *mut usize) = size;
        raw.cast::<u8>().add(HEAP_HEADER_SIZE).cast::<c_void>()
    }
}

pub(super) fn heap_realloc_raw(ptr_in: *mut c_void, new_size: usize, zero: bool) -> *mut c_void {
    if ptr_in.is_null() {
        return heap_alloc_raw(new_size, zero);
    }
    let old_raw = unsafe { ptr_in.cast::<u8>().sub(HEAP_HEADER_SIZE).cast::<c_void>() };
    let old_size = unsafe { *(old_raw as *const usize) };
    let total = match new_size.checked_add(HEAP_HEADER_SIZE) {
        Some(n) => n,
        None => {
            set_last_error(ERROR_NOT_ENOUGH_MEMORY);
            return ptr::null_mut();
        }
    };
    let new_raw = unsafe { libc::realloc(old_raw, total) };
    if new_raw.is_null() {
        set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return ptr::null_mut();
    }
    unsafe {
        *(new_raw as *mut usize) = new_size;
        let user_ptr = new_raw.cast::<u8>().add(HEAP_HEADER_SIZE);
        if zero && new_size > old_size {
            ptr::write_bytes(user_ptr.add(old_size), 0, new_size - old_size);
        }
        user_ptr.cast::<c_void>()
    }
}

pub(super) fn heap_free_raw(ptr_in: *mut c_void) {
    if ptr_in.is_null() {
        return;
    }
    unsafe {
        let raw = ptr_in.cast::<u8>().sub(HEAP_HEADER_SIZE).cast::<c_void>();
        libc::free(raw);
    }
}

pub(super) fn heap_size_raw(ptr_in: *const c_void) -> usize {
    if ptr_in.is_null() {
        return usize::MAX;
    }
    unsafe {
        let raw = ptr_in.cast::<u8>().sub(HEAP_HEADER_SIZE).cast::<usize>();
        *raw
    }
}

pub(super) fn slist_lock(head: *const SListHeader) -> std::sync::MutexGuard<'static, ()> {
    let idx = ((head as usize) >> 4) & 63;
    SLIST_LOCKS[idx].lock().unwrap_or_else(|e| e.into_inner())
}
