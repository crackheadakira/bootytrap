use super::*;

struct Fh4Reader {
    ptr: *const u8,
}

impl Fh4Reader {
    fn new(ptr: *const u8) -> Self {
        Self { ptr }
    }

    unsafe fn read_u8(&mut self) -> u8 {
        let v = unsafe { *self.ptr };
        self.ptr = unsafe { self.ptr.add(1) };
        v
    }

    unsafe fn read_i32(&mut self) -> i32 {
        let v = unsafe { ptr::read_unaligned(self.ptr.cast::<i32>()) };
        self.ptr = unsafe { self.ptr.add(4) };
        v
    }

    unsafe fn read_unsigned(&mut self) -> u32 {
        let b0 = unsafe { *self.ptr };
        if (b0 & 0x01) == 0 {
            self.ptr = unsafe { self.ptr.add(1) };
            (b0 >> 1) as u32
        } else if (b0 & 0x03) == 1 {
            let v = unsafe { ptr::read_unaligned(self.ptr.cast::<u16>()) };
            self.ptr = unsafe { self.ptr.add(2) };
            (v >> 2) as u32
        } else if (b0 & 0x07) == 3 {
            let b1 = unsafe { *self.ptr.add(1) } as u32;
            let b2 = unsafe { *self.ptr.add(2) } as u32;
            self.ptr = unsafe { self.ptr.add(3) };
            ((b2 << 16) | (b1 << 8) | (b0 as u32)) >> 3
        } else if (b0 & 0x0F) == 7 {
            let v = unsafe { ptr::read_unaligned(self.ptr.cast::<u32>()) };
            self.ptr = unsafe { self.ptr.add(4) };
            v >> 4
        } else {
            self.ptr = unsafe { self.ptr.add(1) };
            let v = unsafe { ptr::read_unaligned(self.ptr.cast::<u32>()) };
            self.ptr = unsafe { self.ptr.add(4) };
            v
        }
    }
}

struct Fh4FuncInfo {
    is_catch: bool,
    is_separated: bool,
    disp_unwind_map: i32,
    disp_try_block_map: i32,
    disp_ip_to_state_map: i32,
    disp_frame: u32,
}

unsafe fn fh4_parse_func_info(image_base: u64, rva: i32) -> Fh4FuncInfo {
    let mut rd = Fh4Reader::new(rva_ptr::<u8>(image_base, rva));
    let header = unsafe { rd.read_u8() };
    let is_catch = (header & 0x01) != 0;
    let is_separated = (header & 0x02) != 0;
    if (header & 0x04) != 0 {
        let _ = unsafe { rd.read_unsigned() };
    }
    let disp_unwind_map = if (header & 0x08) != 0 {
        unsafe { rd.read_i32() }
    } else {
        0
    };
    let disp_try_block_map = if (header & 0x10) != 0 {
        unsafe { rd.read_i32() }
    } else {
        0
    };
    let disp_ip_to_state_map = unsafe { rd.read_i32() };
    let disp_frame = if is_catch {
        unsafe { rd.read_unsigned() }
    } else {
        0
    };
    Fh4FuncInfo {
        is_catch,
        is_separated,
        disp_unwind_map,
        disp_try_block_map,
        disp_ip_to_state_map,
        disp_frame,
    }
}

unsafe fn fh4_state_from_ip(
    fi: &Fh4FuncInfo,
    image_base: u64,
    func_begin_rva: u32,
    control_rva: u32,
) -> i32 {
    if fi.disp_ip_to_state_map == 0 {
        return -1;
    }
    let map_rva = if fi.is_separated {
        let mut sep_rd = Fh4Reader::new(rva_ptr::<u8>(image_base, fi.disp_ip_to_state_map));
        let sep_count = unsafe { sep_rd.read_unsigned() };
        let mut found = 0i32;
        for _ in 0..sep_count {
            let addr = unsafe { sep_rd.read_i32() } as u32;
            let disp = unsafe { sep_rd.read_i32() };
            if addr == func_begin_rva {
                found = disp;
                break;
            }
        }
        if found == 0 {
            return -1;
        }
        found
    } else {
        fi.disp_ip_to_state_map
    };
    let mut rd = Fh4Reader::new(rva_ptr::<u8>(image_base, map_rva));
    let count = unsafe { rd.read_unsigned() };
    let mut cur_ip = func_begin_rva;
    let mut state = -1i32;
    for _ in 0..count {
        let delta = unsafe { rd.read_unsigned() };
        let st = (unsafe { rd.read_unsigned() } as i32) - 1;
        cur_ip = cur_ip.wrapping_add(delta);
        if control_rva < cur_ip {
            break;
        }
        state = st;
    }
    state
}

struct Fh4UnwindEntry {
    next_offset: u32,
    kind: u8,
    action: i32,
    object: u32,
}

unsafe fn fh4_unwind_to_state(
    fi: &Fh4FuncInfo,
    image_base: u64,
    establisher_frame: u64,
    mut cur_state: i32,
    target_state: i32,
) {
    if fi.disp_unwind_map == 0 || cur_state <= target_state {
        return;
    }
    let mut rd = Fh4Reader::new(rva_ptr::<u8>(image_base, fi.disp_unwind_map));
    let count = unsafe { rd.read_unsigned() } as usize;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        let val = unsafe { rd.read_unsigned() };
        let kind = (val & 3) as u8;
        let next_offset = val >> 2;
        let (action, object) = match kind {
            0 => (0, 0),
            1 | 2 => {
                let a = unsafe { rd.read_i32() };
                let o = unsafe { rd.read_unsigned() };
                (a, o)
            }
            _ => {
                let a = unsafe { rd.read_i32() };
                (a, 0)
            }
        };
        entries.push(Fh4UnwindEntry {
            next_offset,
            kind,
            action,
            object,
        });
    }
    while cur_state > target_state && cur_state >= 0 && (cur_state as usize) < entries.len() {
        let idx = cur_state as usize;
        let e = &entries[idx];
        let next_state = if e.next_offset == 0 {
            -1
        } else {
            cur_state - e.next_offset as i32
        };
        cur_state = next_state;
        if e.action == 0 {
            continue;
        }
        let fn_addr = rva_ptr::<u8>(image_base, e.action) as usize;
        match e.kind {
            1 => {
                let obj = (establisher_frame as usize).wrapping_add(e.object as usize);
                let dtor: unsafe extern "win64" fn(usize) = unsafe { std::mem::transmute(fn_addr) };
                unsafe { dtor(obj) };
            }
            2 => {
                let slot = (establisher_frame as usize).wrapping_add(e.object as usize);
                let obj = unsafe { *(slot as *const usize) };
                let dtor: unsafe extern "win64" fn(usize) = unsafe { std::mem::transmute(fn_addr) };
                unsafe { dtor(obj) };
            }
            3 => {
                let funclet: unsafe extern "win64" fn(u64, u64) =
                    unsafe { std::mem::transmute(fn_addr) };
                unsafe { funclet(0, establisher_frame) };
            }
            _ => {}
        }
    }
}

#[derive(Clone, Copy)]
struct PendingFh4Catch {
    establisher_frame: u64,
    parent_frame: u64,
    try_low: i32,
    disp_catch_obj: i32,
    adjectives: u32,
    disp_of_handler: i32,
    cont_target: u64,
    ct: *const CatchableType,
    thrown_obj: usize,
    throw_image_base: u64,
}

thread_local! {
    static PENDING_FH4_CATCH: Cell<Option<PendingFh4Catch>> = const { Cell::new(None) };
}

pub unsafe extern "win64" fn __CxxFrameHandler4(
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
    let fi = unsafe { fh4_parse_func_info(image_base, fi_rva) };
    let func_begin_rva = if dc.function_entry.is_null() {
        0
    } else {
        unsafe { (*dc.function_entry).begin_address }
    };
    let control_rva = dc.control_pc.wrapping_sub(image_base) as u32;
    let cur_state = unsafe { fh4_state_from_ip(&fi, image_base, func_begin_rva, control_rva) };
    let parent_frame = if fi.is_catch && fi.disp_frame != 0 {
        unsafe { *((establisher_frame as usize + fi.disp_frame as usize) as *const u64) }
    } else {
        establisher_frame
    };

    if (rec.exception_flags & EXCEPTION_UNWIND_MASK) != 0 {
        if (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0 {
            let pending = PENDING_FH4_CATCH.with(|c| {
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
                    fh4_unwind_to_state(&fi, image_base, p.parent_frame, cur_state, p.try_low - 1);
                }
                let prev_exc = CURRENT_EXCEPTION.with(|c| c.replace(exception_record.cast()));
                let prev_ctx = CURRENT_EXCEPTION_CONTEXT.with(|c| c.replace(context_record.cast()));
                UNCAUGHT_EXCEPTIONS.with(|c| c.set((c.get() - 1).max(0)));
                if !p.ct.is_null() {
                    unsafe {
                        build_catch_object(
                            p.parent_frame,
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
                let ret_ip = unsafe { catch_fn(0, p.parent_frame) };
                CURRENT_EXCEPTION.with(|c| c.set(prev_exc));
                CURRENT_EXCEPTION_CONTEXT.with(|c| c.set(prev_ctx));
                let resume_ip = if ret_ip != 0 { ret_ip } else { p.cont_target };
                if resume_ip != 0 {
                    dc.target_ip = resume_ip;
                }
                return EXCEPTION_CONTINUE_SEARCH;
            }
        }
        let target_state = if (rec.exception_flags & EXCEPTION_TARGET_UNWIND) != 0 {
            let target_rva = dc.target_ip.wrapping_sub(image_base) as u32;
            unsafe { fh4_state_from_ip(&fi, image_base, func_begin_rva, target_rva) }
        } else {
            -1
        };
        unsafe {
            fh4_unwind_to_state(&fi, image_base, parent_frame, cur_state, target_state);
        }
        return EXCEPTION_CONTINUE_SEARCH;
    }

    if rec.exception_code != EH_EXCEPTION_NUMBER || fi.disp_try_block_map == 0 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let thrown_obj = rec.exception_information[1];
    let throw_info = rec.exception_information[2] as *const ThrowInfo;
    let throw_image_base = rec.exception_information[3] as u64;

    let mut tb_rd = Fh4Reader::new(rva_ptr::<u8>(image_base, fi.disp_try_block_map));
    let n_try = unsafe { tb_rd.read_unsigned() };
    for _ in 0..n_try {
        let try_low = unsafe { tb_rd.read_unsigned() } as i32;
        let try_high = unsafe { tb_rd.read_unsigned() } as i32;
        let _catch_high = unsafe { tb_rd.read_unsigned() } as i32;
        let disp_handlers = unsafe { tb_rd.read_i32() };
        if cur_state < try_low || cur_state > try_high || disp_handlers == 0 {
            continue;
        }
        let mut h_rd = Fh4Reader::new(rva_ptr::<u8>(image_base, disp_handlers));
        let n_handlers = unsafe { h_rd.read_unsigned() };
        for _ in 0..n_handlers {
            let hdr = unsafe { h_rd.read_u8() };
            let adjectives = if (hdr & 0x01) != 0 {
                unsafe { h_rd.read_unsigned() }
            } else {
                0
            };
            let disp_type = if (hdr & 0x02) != 0 {
                unsafe { h_rd.read_i32() }
            } else {
                0
            };
            let disp_catch_obj = if (hdr & 0x04) != 0 {
                (unsafe { h_rd.read_unsigned() }) as i32
            } else {
                0
            };
            let disp_of_handler = unsafe { h_rd.read_i32() };
            let cont_is_rva = (hdr & 0x08) != 0;
            let cont_count = (hdr >> 4) & 0x03;
            let mut cont_target = 0u64;
            for c_i in 0..cont_count {
                let raw_cont = if cont_is_rva {
                    image_base.wrapping_add(unsafe { h_rd.read_i32() } as isize as u64)
                } else {
                    image_base
                        .wrapping_add(func_begin_rva as u64)
                        .wrapping_add(unsafe { h_rd.read_unsigned() } as u64)
                };
                if c_i == 0 {
                    cont_target = raw_cont;
                }
            }
            let matched = if disp_type == 0 {
                Some(ptr::null::<CatchableType>())
            } else {
                let td = rva_ptr::<TypeDescriptor>(image_base, disp_type);
                unsafe { match_catch_type(throw_info, throw_image_base, td, adjectives) }
            };
            if let Some(ct) = matched {
                PENDING_FH4_CATCH.with(|c| {
                    c.set(Some(PendingFh4Catch {
                        establisher_frame,
                        parent_frame,
                        try_low,
                        disp_catch_obj,
                        adjectives,
                        disp_of_handler,
                        cont_target,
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
