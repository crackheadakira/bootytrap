use super::*;

pub(super) unsafe extern "win64" fn get_module_handle_w(module_name: *const u16) -> *mut c_void {
    if module_name.is_null() {
        return main_exe_base() as *mut c_void;
    }
    let Some(name) = (unsafe { utf16_to_string(module_name) }) else {
        return std::ptr::null_mut();
    };
    module_handle_by_name(&name)
}

pub(super) unsafe extern "win64" fn get_module_handle_a(module_name: *const c_char) -> *mut c_void {
    if module_name.is_null() {
        return main_exe_base() as *mut c_void;
    }
    let Some(name) = (unsafe { cstr_to_string(module_name) }) else {
        return std::ptr::null_mut();
    };
    module_handle_by_name(&name)
}

pub(super) unsafe extern "win64" fn get_module_handle_ex_w(
    flags: u32,
    module_name: *const u16,
    out_module: *mut *mut c_void,
) -> i32 {
    if out_module.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS = 0x4.
    let h = if (flags & 0x4) != 0 {
        let addr = module_name as usize;
        if let Some((base, _, _)) = find_loaded_image_containing(addr) {
            base as *mut c_void
        } else {
            set_last_error(ERROR_MOD_NOT_FOUND);
            std::ptr::null_mut()
        }
    } else {
        unsafe { get_module_handle_w(module_name) }
    };
    unsafe { *out_module = h };
    i32::from(!h.is_null())
}

pub(super) unsafe extern "win64" fn get_module_handle_ex_a(
    flags: u32,
    module_name: *const c_char,
    out_module: *mut *mut c_void,
) -> i32 {
    if out_module.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let h = if (flags & 0x4) != 0 {
        let addr = module_name as usize;
        if let Some((base, _, _)) = find_loaded_image_containing(addr) {
            base as *mut c_void
        } else {
            set_last_error(ERROR_MOD_NOT_FOUND);
            std::ptr::null_mut()
        }
    } else {
        unsafe { get_module_handle_a(module_name) }
    };
    unsafe { *out_module = h };
    i32::from(!h.is_null())
}

pub(super) fn module_path_for_handle(module: *mut c_void) -> Option<String> {
    if module.is_null() || module as usize == main_exe_base() {
        return std::env::current_exe()
            .ok()
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| Some("game_scarlett_master.exe".to_owned()));
    }
    if let Some((_, _, name)) = find_loaded_image_containing(module as usize) {
        return Some(name);
    }
    shim_dll_for_handle(module)
}

pub(super) unsafe extern "win64" fn get_module_file_name_w(
    module: *mut c_void,
    filename: *mut u16,
    size: u32,
) -> u32 {
    if filename.is_null() || size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(path) = module_path_for_handle(module) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    };
    let units: Vec<u16> = path.encode_utf16().collect();
    let cap = size as usize;
    let n = units.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(units.as_ptr(), filename, n);
        *filename.add(n) = 0;
    }
    if units.len() >= cap {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
    } else {
        set_last_error(ERROR_SUCCESS);
    }
    n as u32
}

pub(super) unsafe extern "win64" fn get_module_file_name_a(
    module: *mut c_void,
    filename: *mut u8,
    size: u32,
) -> u32 {
    if filename.is_null() || size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(path) = module_path_for_handle(module) else {
        set_last_error(ERROR_MOD_NOT_FOUND);
        return 0;
    };
    let bytes = path.as_bytes();
    let cap = size as usize;
    let n = bytes.len().min(cap - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), filename, n);
        *filename.add(n) = 0;
    }
    if bytes.len() >= cap {
        set_last_error(ERROR_INSUFFICIENT_BUFFER);
    } else {
        set_last_error(ERROR_SUCCESS);
    }
    n as u32
}

pub(super) unsafe extern "win64" fn get_proc_address(
    module: *mut c_void,
    proc_name: *const c_char,
) -> *mut c_void {
    if module.is_null() || proc_name.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    }
    let raw = proc_name as usize;
    let sym = if raw <= 0xFFFF {
        larp_pe::ImportSymbol::Ordinal(raw as u16)
    } else {
        let Some(name) = (unsafe { cstr_to_string(proc_name) }) else {
            set_last_error(ERROR_INVALID_PARAMETER);
            return std::ptr::null_mut();
        };
        larp_pe::ImportSymbol::Name { hint: 0, name }
    };

    if let Some(dll) = shim_dll_for_handle(module) {
        if let Some(addr) = crate::resolve(&dll, &sym) {
            return addr as *mut c_void;
        }
        set_last_error(ERROR_PROC_NOT_FOUND);
        return std::ptr::null_mut();
    }

    if let Some((_, _, name)) = find_loaded_image_containing(module as usize)
        && let Some((base, info)) = find_loaded_image_by_name(&name)
        && let Some(addr) = lookup_export(base, &info, &sym)
    {
        return addr as *mut c_void;
    }
    set_last_error(ERROR_PROC_NOT_FOUND);
    std::ptr::null_mut()
}

pub(super) unsafe extern "win64" fn load_library_w(lib_name: *const u16) -> *mut c_void {
    let Some(name) = (unsafe { utf16_to_string(lib_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    module_handle_by_name(&name)
}

pub(super) unsafe extern "win64" fn load_library_a(lib_name: *const c_char) -> *mut c_void {
    let Some(name) = (unsafe { cstr_to_string(lib_name) }) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return std::ptr::null_mut();
    };
    module_handle_by_name(&name)
}

pub(super) unsafe extern "win64" fn load_library_ex_w(
    lib_name: *const u16,
    _file: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    unsafe { load_library_w(lib_name) }
}

pub(super) unsafe extern "win64" fn load_library_ex_a(
    lib_name: *const c_char,
    _file: *mut c_void,
    _flags: u32,
) -> *mut c_void {
    unsafe { load_library_a(lib_name) }
}

pub(super) unsafe extern "win64" fn free_library(_module: *mut c_void) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn disable_thread_library_calls(_module: *mut c_void) -> i32 {
    1
}

