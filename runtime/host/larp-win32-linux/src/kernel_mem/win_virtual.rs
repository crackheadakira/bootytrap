use super::*;

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualAlloc(
    addr: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    virtual_alloc2(addr as usize, size, alloc_type, 0, 0, 0, protect) as *mut c_void
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualAllocEx(
    _process: usize,
    addr: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
) -> *mut c_void {
    virtual_alloc2(addr as usize, size, alloc_type, 0, 0, 0, protect) as *mut c_void
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualAlloc2(
    _process: usize,
    base_address: *mut c_void,
    size: usize,
    alloc_type: u32,
    protect: u32,
    ext_params: *mut MemExtendedParameter,
    param_count: u32,
) -> *mut c_void {
    let mut lowest = 0usize;
    let mut highest = 0usize;
    let mut alignment = 0usize;
    if !ext_params.is_null() && param_count > 0 {
        let params = unsafe { std::slice::from_raw_parts(ext_params, param_count as usize) };
        for p in params {
            if (p.type_and_reserved & 0xFF) == MEM_EXTENDED_PARAM_ADDR_REQ && p.value != 0 {
                let req = unsafe { &*(p.value as *const MemAddressRequirements) };
                lowest = req.lowest_starting_address;
                highest = req.highest_ending_address;
                alignment = req.alignment;
            }
        }
    }
    virtual_alloc2(
        base_address as usize,
        size,
        alloc_type,
        lowest,
        highest,
        alignment,
        protect,
    ) as *mut c_void
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32 {
    i32::from(virtual_free(addr as usize, size, free_type))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualFreeEx(
    _process: usize,
    addr: *mut c_void,
    size: usize,
    free_type: u32,
) -> i32 {
    i32::from(virtual_free(addr as usize, size, free_type))
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualProtect(
    addr: *mut c_void,
    size: usize,
    new_protect: u32,
    old_protect: *mut u32,
) -> i32 {
    let Some(old) = virtual_protect(addr as usize, size, new_protect) else {
        return 0;
    };
    if !old_protect.is_null() {
        unsafe {
            *old_protect = old;
        }
    }
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualProtectEx(
    _process: usize,
    addr: *mut c_void,
    size: usize,
    new_protect: u32,
    old_protect: *mut u32,
) -> i32 {
    unsafe { VirtualProtect(addr, size, new_protect, old_protect) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualQuery(
    addr: *const c_void,
    buf: *mut MemoryBasicInformation,
    len: usize,
) -> usize {
    let need = std::mem::size_of::<MemoryBasicInformation>();
    if buf.is_null() || len < need {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let info = virtual_query(addr as usize);
    unsafe {
        *buf = info;
    }
    need
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualQueryEx(
    _process: usize,
    addr: *const c_void,
    buf: *mut MemoryBasicInformation,
    len: usize,
) -> usize {
    unsafe { VirtualQuery(addr, buf, len) }
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualLock(_addr: *mut c_void, _size: usize) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn VirtualUnlock(_addr: *mut c_void, _size: usize) -> i32 {
    1
}

#[allow(non_snake_case)]
pub unsafe extern "win64" fn FlushInstructionCache(
    _process: usize,
    _base: *const c_void,
    _size: usize,
) -> i32 {
    1
}
