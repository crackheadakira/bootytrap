use super::*;

unsafe fn fh3_state_from_ip(func_info: &FuncInfo3, image_base: u64, control_rva: u32) -> i32 {
    if func_info.n_ip_map_entries == 0 || func_info.disp_ip_to_state_map == 0 {
        return -1;
    }
    let entries = rva_ptr::<IpToStateMapEntry3>(image_base, func_info.disp_ip_to_state_map);
    let mut state = -1;
    for i in 0..func_info.n_ip_map_entries as usize {
        let e = unsafe { &*entries.add(i) };
        if control_rva < e.ip {
            break;
        }
        state = e.state;
    }
    state
}

unsafe fn fh3_unwind_to_state(
    func_info: &FuncInfo3,
    image_base: u64,
    establisher_frame: u64,
    mut cur_state: i32,
    target_state: i32,
) {
    if func_info.disp_unwind_map == 0 || func_info.max_state <= 0 {
        return;
    }
    let map = rva_ptr::<UnwindMapEntry3>(image_base, func_info.disp_unwind_map);
    while cur_state > target_state && cur_state >= 0 && cur_state < func_info.max_state {
        let entry = unsafe { &*map.add(cur_state as usize) };
        cur_state = entry.to_state;
        if entry.action != 0 {
            let fn_addr = rva_ptr::<u8>(image_base, entry.action) as usize;
            let funclet: unsafe extern "win64" fn(u64, u64) =
                unsafe { std::mem::transmute(fn_addr) };
            unsafe { funclet(0, establisher_frame) };
        }
    }
}

#[derive(Clone, Copy)]
struct PendingFh3Catch {
    establisher_frame: u64,
    try_low: i32,
    disp_catch_obj: i32,
    adjectives: u32,
    disp_of_handler: i32,
    ct: *const CatchableType,
    thrown_obj: usize,
    throw_image_base: u64,
}

thread_local! {
    static PENDING_FH3_CATCH: std::cell::Cell<Option<PendingFh3Catch>> = const { std::cell::Cell::new(None) };
}

pub unsafe extern "win64" fn __CxxFrameHandler3(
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
    let image_base = dc.image_base;
    let fi_rva = unsafe { *(dc.handler_data.cast::<i32>()) };
    if fi_rva == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let func_info = unsafe { &*rva_ptr::<FuncInfo3>(image_base, fi_rva) };
    let control_rva = dc.control_pc.wrapping_sub(image_base) as u32;
    let cur_state = unsafe { fh3_state_from_ip(func_info, image_base, control_rva) };

    if (rec.exception_flags & EXCEPTION_UNWIND_MASK) != 0 {
        if (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0 {
            let pending = PENDING_FH3_CATCH.with(|c| {
                let p = c.get();
                if p.is_some_and(|x| x.establisher_frame == establisher_frame) {
                    c.set(None);
                    p
                } else {
                    None
                }
            });
            if let Some(p) = pending {
                unsafe {
                    fh3_unwind_to_state(
                        func_info,
                        image_base,
                        establisher_frame,
                        cur_state,
                        p.try_low - 1,
                    );
                }
                let prev_exc = CURRENT_EXCEPTION.with(|c| c.replace(exception_record.cast()));
                let prev_ctx = CURRENT_EXCEPTION_CONTEXT.with(|c| c.replace(context_record.cast()));
                UNCAUGHT_EXCEPTIONS.with(|c| c.set((c.get() - 1).max(0)));
                if !p.ct.is_null() {
                    unsafe {
                        build_catch_object(
                            establisher_frame,
                            p.disp_catch_obj,
                            p.adjectives,
                            p.thrown_obj,
                            p.ct,
                            p.throw_image_base,
                        );
                    }
                }
                let handler_addr = rva_ptr::<u8>(image_base, p.disp_of_handler) as usize;
                let catch_fn: unsafe extern "win64" fn(u64, u64) -> u64 =
                    unsafe { std::mem::transmute(handler_addr) };
                let cont_ip = unsafe { catch_fn(0, establisher_frame) };
                CURRENT_EXCEPTION.with(|c| c.set(prev_exc));
                CURRENT_EXCEPTION_CONTEXT.with(|c| c.set(prev_ctx));
                if cont_ip != 0 {
                    dc.target_ip = cont_ip;
                }
                return EXCEPTION_CONTINUE_SEARCH;
            }
        }
        let target_state = if (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0 {
            let target_rva = dc.target_ip.wrapping_sub(image_base) as u32;
            unsafe { fh3_state_from_ip(func_info, image_base, target_rva) }
        } else {
            -1
        };
        unsafe {
            fh3_unwind_to_state(
                func_info,
                image_base,
                establisher_frame,
                cur_state,
                target_state,
            );
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }

    if rec.exception_code != EH_EXCEPTION_NUMBER
        || func_info.n_try_blocks == 0
        || func_info.disp_try_block_map == 0
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let thrown_obj = rec.exception_information[1];
    let throw_info = rec.exception_information[2] as *const ThrowInfo;
    let throw_image_base = rec.exception_information[3] as u64;
    let try_blocks = rva_ptr::<TryBlockMapEntry3>(image_base, func_info.disp_try_block_map);

    for tb_idx in 0..func_info.n_try_blocks as usize {
        let tb = unsafe { &*try_blocks.add(tb_idx) };
        if cur_state < tb.try_low || cur_state > tb.try_high {
            continue;
        }
        if tb.n_catches <= 0 || tb.disp_handler_array == 0 {
            continue;
        }
        let handlers = rva_ptr::<HandlerType3>(image_base, tb.disp_handler_array);
        for h_idx in 0..tb.n_catches as usize {
            let h = unsafe { &*handlers.add(h_idx) };
            let matched = if h.disp_type == 0 {
                Some(ptr::null::<CatchableType>())
            } else {
                let td = rva_ptr::<TypeDescriptor>(image_base, h.disp_type);
                unsafe { match_catch_type(throw_info, throw_image_base, td, h.adjectives) }
            };
            if let Some(ct) = matched {
                PENDING_FH3_CATCH.with(|c| {
                    c.set(Some(PendingFh3Catch {
                        establisher_frame,
                        try_low: tb.try_low,
                        disp_catch_obj: h.disp_catch_obj,
                        adjectives: h.adjectives,
                        disp_of_handler: h.disp_of_handler,
                        ct,
                        thrown_obj,
                        throw_image_base,
                    }));
                });
                unsafe {
                    rtl_unwind_ex(
                        establisher_frame as *mut c_void,
                        ptr::null_mut(),
                        exception_record,
                        ptr::null_mut(),
                        context_record,
                        dc.history_table,
                    );
                }
                return EXCEPTION_CONTINUE_SEARCH;
            }
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}
