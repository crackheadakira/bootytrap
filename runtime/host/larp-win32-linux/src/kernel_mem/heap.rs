use super::*;

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GetProcessHeap() -> usize {
    PROCESS_HEAP_HANDLE
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapCreate(
    _options: u32,
    _initial_size: usize,
    _max_size: usize,
) -> usize {
    NEXT_HEAP_HANDLE.fetch_add(16, Ordering::Relaxed)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapDestroy(_heap: usize) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapAlloc(_heap: usize, flags: u32, bytes: usize) -> *mut c_void {
    heap_alloc_raw(bytes, (flags & HEAP_ZERO_MEMORY) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapReAlloc(
    _heap: usize,
    flags: u32,
    mem: *mut c_void,
    bytes: usize,
) -> *mut c_void {
    heap_realloc_raw(mem, bytes, (flags & HEAP_ZERO_MEMORY) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapFree(_heap: usize, _flags: u32, mem: *mut c_void) -> i32 {
    heap_free_raw(mem);
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapSize(_heap: usize, _flags: u32, mem: *const c_void) -> usize {
    heap_size_raw(mem)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapValidate(_heap: usize, _flags: u32, _mem: *const c_void) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapCompact(_heap: usize, _flags: u32) -> usize {
    0
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn HeapSetInformation(
    _heap: usize,
    _info_class: i32,
    _info: *const c_void,
    _info_len: usize,
) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalAlloc(flags: u32, bytes: usize) -> *mut c_void {
    heap_alloc_raw(bytes, (flags & GMEM_ZEROINIT) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalReAlloc(
    mem: *mut c_void,
    bytes: usize,
    flags: u32,
) -> *mut c_void {
    heap_realloc_raw(mem, bytes, (flags & GMEM_ZEROINIT) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalFree(mem: *mut c_void) -> *mut c_void {
    heap_free_raw(mem);
    ptr::null_mut()
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalLock(mem: *mut c_void) -> *mut c_void {
    mem
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalUnlock(_mem: *mut c_void) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn GlobalSize(mem: *const c_void) -> usize {
    if mem.is_null() { 0 } else { heap_size_raw(mem) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalAlloc(flags: u32, bytes: usize) -> *mut c_void {
    heap_alloc_raw(bytes, (flags & LMEM_ZEROINIT) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalReAlloc(
    mem: *mut c_void,
    bytes: usize,
    flags: u32,
) -> *mut c_void {
    heap_realloc_raw(mem, bytes, (flags & LMEM_ZEROINIT) != 0)
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalFree(mem: *mut c_void) -> *mut c_void {
    heap_free_raw(mem);
    ptr::null_mut()
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalLock(mem: *mut c_void) -> *mut c_void {
    mem
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalUnlock(_mem: *mut c_void) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn LocalSize(mem: *const c_void) -> usize {
    if mem.is_null() { 0 } else { heap_size_raw(mem) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InitializeSListHead(head: *mut SListHeader) {
    if !head.is_null() {
        unsafe {
            (*head).alignment = 0;
            (*head).region = 0;
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedFlushSList(head: *mut SListHeader) -> *mut SListEntry {
    if head.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_lock(head);
    unsafe {
        let first = (*head).region as *mut SListEntry;
        (*head).region = 0;
        (*head).alignment = 0;
        first
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedPopEntrySList(head: *mut SListHeader) -> *mut SListEntry {
    if head.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_lock(head);
    unsafe {
        let first = (*head).region as *mut SListEntry;
        if first.is_null() {
            return ptr::null_mut();
        }
        (*head).region = (*first).next as u64;
        (*head).alignment = (*head).alignment.saturating_sub(1);
        first
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedPushEntrySList(
    head: *mut SListHeader,
    entry: *mut SListEntry,
) -> *mut SListEntry {
    if head.is_null() || entry.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_lock(head);
    unsafe {
        let prev = (*head).region as *mut SListEntry;
        (*entry).next = prev;
        (*head).region = entry as u64;
        (*head).alignment = (*head).alignment.wrapping_add(1);
        prev
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedPushListSListEx(
    head: *mut SListHeader,
    list: *mut SListEntry,
    list_end: *mut SListEntry,
    count: u32,
) -> *mut SListEntry {
    if head.is_null() || list.is_null() || list_end.is_null() {
        return ptr::null_mut();
    }
    let _g = slist_lock(head);
    unsafe {
        let prev = (*head).region as *mut SListEntry;
        (*list_end).next = prev;
        (*head).region = list as u64;
        (*head).alignment = (*head).alignment.wrapping_add(u64::from(count));
        prev
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn QueryDepthSList(head: *const SListHeader) -> u16 {
    if head.is_null() {
        return 0;
    }
    let _g = slist_lock(head);
    unsafe { ((*head).alignment & 0xFFFF) as u16 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedIncrement(addend: *mut i32) -> i32 {
    unsafe { (*(addend as *const AtomicI32)).fetch_add(1, Ordering::SeqCst) + 1 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedDecrement(addend: *mut i32) -> i32 {
    unsafe { (*(addend as *const AtomicI32)).fetch_sub(1, Ordering::SeqCst) - 1 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchange(target: *mut i32, value: i32) -> i32 {
    unsafe { (*(target as *const AtomicI32)).swap(value, Ordering::SeqCst) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchangeAdd(addend: *mut i32, value: i32) -> i32 {
    unsafe { (*(addend as *const AtomicI32)).fetch_add(value, Ordering::SeqCst) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedCompareExchange(
    dest: *mut i32,
    exchange: i32,
    comparand: i32,
) -> i32 {
    unsafe {
        match (*(dest as *const AtomicI32)).compare_exchange(
            comparand,
            exchange,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(v) | Err(v) => v,
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedIncrement64(addend: *mut i64) -> i64 {
    unsafe { (*(addend as *const AtomicI64)).fetch_add(1, Ordering::SeqCst) + 1 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedDecrement64(addend: *mut i64) -> i64 {
    unsafe { (*(addend as *const AtomicI64)).fetch_sub(1, Ordering::SeqCst) - 1 }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchange64(target: *mut i64, value: i64) -> i64 {
    unsafe { (*(target as *const AtomicI64)).swap(value, Ordering::SeqCst) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchangeAdd64(addend: *mut i64, value: i64) -> i64 {
    unsafe { (*(addend as *const AtomicI64)).fetch_add(value, Ordering::SeqCst) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedCompareExchange64(
    dest: *mut i64,
    exchange: i64,
    comparand: i64,
) -> i64 {
    unsafe {
        match (*(dest as *const AtomicI64)).compare_exchange(
            comparand,
            exchange,
            Ordering::SeqCst,
            Ordering::SeqCst,
        ) {
            Ok(v) | Err(v) => v,
        }
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedExchangePointer(
    target: *mut *mut c_void,
    value: *mut c_void,
) -> *mut c_void {
    unsafe {
        (*(target as *const AtomicUsize)).swap(value as usize, Ordering::SeqCst) as *mut c_void
    }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn InterlockedCompareExchangePointer(
    dest: *mut *mut c_void,
    exchange: *mut c_void,
    comparand: *mut c_void,
) -> *mut c_void {
    unsafe {
        let res = (*(dest as *const AtomicUsize)).compare_exchange(
            comparand as usize,
            exchange as usize,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
        match res {
            Ok(v) | Err(v) => v as *mut c_void,
        }
    }
}
