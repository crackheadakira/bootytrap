use super::*;

pub unsafe extern "win64" fn _CxxThrowException(
    exception_object: *mut c_void,
    throw_info: *const c_void,
) -> ! {
    let img_base = find_pe_image_base(throw_info as usize);
    let mut rec = RawExceptionRecord {
        exception_code: EH_EXCEPTION_NUMBER,
        exception_flags: EXCEPTION_NONCONTINUABLE,
        exception_record: ptr::null_mut(),
        exception_address: ptr::null_mut(),
        number_parameters: 4,
        _pad: 0,
        exception_information: [0; 15],
    };
    rec.exception_information[0] = EH_MAGIC_NUMBER1;
    rec.exception_information[1] = exception_object as usize;
    rec.exception_information[2] = throw_info as usize;
    rec.exception_information[3] = img_base;
    UNCAUGHT_EXCEPTIONS.with(|c| c.set(c.get() + 1));
    unsafe { rtl_raise_exception((&raw mut rec).cast::<ExceptionRecord>()) };
    std::process::abort()
}

pub unsafe extern "win64" fn __C_specific_handler(
    exception_record: *mut ExceptionRecord,
    establisher_frame: u64,
    context_record: *mut Win64Context,
    dispatcher_context: *mut DispatcherContext,
) -> i32 {
    if exception_record.is_null() || dispatcher_context.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let rec = unsafe { &*exception_record.cast::<RawExceptionRecord>() };
    let dc = unsafe { &mut *dispatcher_context.cast::<RawDispatcherContext>() };
    if dc.handler_data.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let table = dc.handler_data.cast::<ScopeTable>();
    let count = unsafe { (*table).count };
    let records = unsafe { table.add(1).cast::<ScopeRecord>() };
    let image_base = dc.image_base;
    let control_rva = dc.control_pc.wrapping_sub(image_base) as u32;

    if (rec.exception_flags & EXCEPTION_UNWIND_MASK) == 0 {
        let mut ptrs = ExceptionPointers {
            exception_record,
            context_record,
        };
        let mut idx = dc.scope_index;
        while idx < count {
            let sr = unsafe { &*records.add(idx as usize) };
            if sr.begin_address <= control_rva
                && control_rva < sr.end_address
                && sr.jump_target != 0
            {
                let disp = if sr.handler_address == 1 {
                    1
                } else {
                    let filter_addr = image_base.wrapping_add(sr.handler_address as u64) as usize;
                    let filter: unsafe extern "win64" fn(*mut ExceptionPointers, u64) -> i32 =
                        unsafe { std::mem::transmute(filter_addr) };
                    unsafe { filter(&raw mut ptrs, establisher_frame) }
                };
                if disp < 0 {
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
                if disp > 0 {
                    let target_ip = image_base.wrapping_add(sr.jump_target as u64);
                    unsafe {
                        rtl_unwind_ex(
                            establisher_frame as *mut c_void,
                            target_ip as *mut c_void,
                            exception_record,
                            rec.exception_code as usize as *mut c_void,
                            context_record,
                            dc.history_table,
                        );
                    }
                    return EXCEPTION_CONTINUE_SEARCH;
                }
            }
            idx += 1;
        }
    } else {
        let target_rva = dc.target_ip.wrapping_sub(image_base) as u32;
        let is_target = (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0;
        let mut idx = dc.scope_index;
        while idx < count {
            let sr = unsafe { &*records.add(idx as usize) };
            if sr.begin_address <= control_rva && control_rva < sr.end_address {
                if is_target && sr.begin_address <= target_rva && target_rva < sr.end_address {
                    break;
                }
                if sr.jump_target == 0 && sr.handler_address != 0 {
                    dc.scope_index = idx + 1;
                    let finally_addr = image_base.wrapping_add(sr.handler_address as u64) as usize;
                    let finally_fn: unsafe extern "win64" fn(u8, u64) =
                        unsafe { std::mem::transmute(finally_addr) };
                    unsafe { finally_fn(1, establisher_frame) };
                }
            }
            idx += 1;
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

