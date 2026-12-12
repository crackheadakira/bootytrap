use super::*;

pub(super) unsafe extern "win64" fn win_get_last_error() -> u32 {
    get_last_error()
}

pub(super) unsafe extern "win64" fn win_set_last_error(code: u32) {
    set_last_error(code);
}

pub(super) unsafe extern "win64" fn is_debugger_present() -> i32 {
    let peb = peb_ptr();
    if peb.is_null() {
        0
    } else {
        i32::from(unsafe { (*peb).being_debugged != 0 })
    }
}

pub(super) unsafe extern "win64" fn debug_break() {
    unsafe { std::arch::asm!("int3", options(nomem, nostack)) };
}

pub(super) unsafe extern "win64" fn output_debug_string_a(s: *const c_char) {
    if let Some(msg) = unsafe { cstr_to_string(s) } {
        tracing::debug!(target: "win32::debug", "{}", msg.trim_end_matches(['\r', '\n']));
    }
}

pub(super) unsafe extern "win64" fn output_debug_string_w(s: *const u16) {
    if let Some(msg) = unsafe { utf16_to_string(s) } {
        tracing::debug!(target: "win32::debug", "{}", msg.trim_end_matches(['\r', '\n']));
    }
}

pub(super) unsafe extern "win64" fn raise_exception(code: u32, flags: u32, num_args: u32, args: *const usize) {
    // MS_VC_EXCEPTION (SetThreadName) is a debugger notification always swallowed by __except.
    if code == 0x406D_1388 {
        if !args.is_null() && num_args >= 2 {
            let ty = unsafe { *args } as u32;
            let name_ptr = unsafe { *args.add(1) } as *const c_char;
            if ty == 0x1000
                && let Some(name) = unsafe { cstr_to_string(name_ptr) }
            {
                tracing::debug!(target: "win32::thread", name = %name, "SetThreadName via MS_VC_EXCEPTION");
            }
        }
        return;
    }
    let count = (num_args as usize).min(15);
    let mut info = [0usize; 15];
    if !args.is_null() && count > 0 {
        unsafe { std::ptr::copy_nonoverlapping(args, info.as_mut_ptr(), count) };
    }
    let mut record = ExceptionRecord {
        exception_code: code,
        exception_flags: flags,
        exception_record: std::ptr::null_mut(),
        exception_address: std::ptr::null_mut(),
        number_parameters: count as u32,
        _pad: 0,
        exception_information: info,
    };
    unsafe { rtl_raise_exception((&mut record as *mut ExceptionRecord).cast()) };
}

pub(super) unsafe extern "win64" fn raise_fail_fast_exception(
    _record: *const c_void,
    _context: *const c_void,
    _flags: u32,
) -> ! {
    unsafe { libc::_exit(1) }
}

pub(super) unsafe extern "win64" fn unhandled_exception_filter(_exception_pointers: *mut c_void) -> i32 {
    0
}

pub(super) unsafe extern "win64" fn win_set_unhandled_exception_filter(
    filter: Option<VehHandler>,
) -> Option<VehHandler> {
    set_unhandled_exception_filter(filter)
}

pub(super) unsafe extern "win64" fn win_add_vectored_exception_handler(
    first: u32,
    handler: Option<VehHandler>,
) -> *mut c_void {
    let Some(h) = handler else {
        return std::ptr::null_mut();
    };
    add_vectored_exception_handler(first, h)
}

pub(super) unsafe extern "win64" fn win_remove_vectored_exception_handler(handle: *mut c_void) -> u32 {
    u32::from(remove_vectored_exception_handler(handle))
}

pub(super) unsafe extern "win64" fn win_rtl_lookup_function_entry(
    control_pc: u64,
    image_base: *mut u64,
    history_table: *mut c_void,
) -> *const c_void {
    unsafe { rtl_lookup_function_entry(control_pc, image_base, history_table).cast() }
}

pub(super) unsafe extern "win64" fn win_rtl_pc_to_file_header(
    pc_value: *const c_void,
    base_of_image: *mut *mut c_void,
) -> *mut c_void {
    unsafe { rtl_pc_to_file_header(pc_value, base_of_image) }
}

pub(super) unsafe extern "win64" fn win_rtl_virtual_unwind(
    handler_type: u32,
    image_base: u64,
    control_pc: u64,
    function_entry: *const c_void,
    context_record: *mut c_void,
    handler_data: *mut *mut c_void,
    establisher_frame: *mut u64,
    context_pointers: *mut c_void,
) -> *mut c_void {
    unsafe {
        rtl_virtual_unwind(
            handler_type,
            image_base,
            control_pc,
            function_entry.cast(),
            context_record.cast(),
            handler_data,
            establisher_frame,
            context_pointers,
        )
    }
}

pub(super) unsafe extern "win64" fn win_rtl_capture_context(context_record: *mut c_void) {
    unsafe { rtl_capture_context(context_record.cast()) };
}

pub(super) unsafe extern "win64" fn win_rtl_restore_context(
    context_record: *mut c_void,
    exception_record: *mut c_void,
) {
    unsafe { rtl_restore_context(context_record.cast(), exception_record.cast()) };
}

pub(super) unsafe extern "win64" fn win_rtl_raise_exception(exception_record: *mut c_void) {
    unsafe { rtl_raise_exception(exception_record.cast()) };
}

pub(super) unsafe extern "win64" fn win_rtl_unwind_ex(
    target_frame: *mut c_void,
    target_ip: *mut c_void,
    exception_record: *mut c_void,
    return_value: *mut c_void,
    context_record: *mut c_void,
    history_table: *mut c_void,
) {
    unsafe {
        rtl_unwind_ex(
            target_frame,
            target_ip,
            exception_record.cast(),
            return_value,
            context_record.cast(),
            history_table,
        )
    };
}

pub(super) unsafe extern "win64" fn win_rtl_capture_stack_back_trace(
    frames_to_skip: u32,
    frames_to_capture: u32,
    back_trace: *mut *mut c_void,
    back_trace_hash: *mut u32,
) -> u16 {
    unsafe {
        rtl_capture_stack_back_trace(
            frames_to_skip,
            frames_to_capture,
            back_trace,
            back_trace_hash,
        )
    }
}

pub(super) unsafe extern "win64" fn win_rtl_add_function_table(
    function_table: *const c_void,
    entry_count: u32,
    base_address: u64,
) -> u8 {
    u8::from(unsafe { rtl_add_function_table(function_table.cast(), entry_count, base_address) })
}

pub(super) unsafe extern "win64" fn win_rtl_delete_function_table(function_table: *const c_void) -> u8 {
    u8::from(unsafe { rtl_delete_function_table(function_table.cast()) })
}
