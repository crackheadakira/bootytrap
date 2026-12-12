#![allow(non_snake_case, non_camel_case_types, clippy::too_many_arguments)]

use std::arch::global_asm;
use std::cell::Cell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use larp_loader::linux::seh::{
    DispatcherContext, ExceptionRecord, Win64Context, rtl_raise_exception, rtl_unwind_ex,
};

mod crt_mem;
mod fh3;
mod fh4;
mod rtti;
mod std_rt;
mod throw;

pub use crt_mem::*;
pub use fh3::*;
pub use fh4::*;
pub use rtti::*;
pub use std_rt::*;
pub use throw::*;

const EH_EXCEPTION_NUMBER: u32 = 0xE06D_7363;
const EH_MAGIC_NUMBER1: usize = 0x1993_0520;
const EXCEPTION_NONCONTINUABLE: u32 = 0x0000_0001;
const EXCEPTION_UNWINDING: u32 = 0x0000_0002;
const EXCEPTION_EXIT_UNWIND: u32 = 0x0000_0004;
const EXCEPTION_TARGET_UNWIND: u32 = 0x0000_0020;
const EXCEPTION_COLLIDED_UNWIND: u32 = 0x0000_0040;
const EXCEPTION_UNWIND_MASK: u32 = EXCEPTION_UNWINDING
    | EXCEPTION_EXIT_UNWIND
    | EXCEPTION_TARGET_UNWIND
    | EXCEPTION_COLLIDED_UNWIND;

const EXCEPTION_CONTINUE_EXECUTION: i32 = 0;
const EXCEPTION_CONTINUE_SEARCH: i32 = 1;

const HT_IS_CONST: u32 = 0x01;
const HT_IS_REFERENCE: u32 = 0x08;
const CT_IS_SIMPLE_TYPE: u32 = 0x01;
const CT_BY_REFERENCE_ONLY: u32 = 0x02;
const CT_HAS_VIRTUAL_BASE: u32 = 0x04;

static PURECALL_HANDLER: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static CURRENT_EXCEPTION: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
    static CURRENT_EXCEPTION_CONTEXT: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
    static UNCAUGHT_EXCEPTIONS: Cell<i32> = const { Cell::new(0) };
}

#[repr(C)]
struct RawExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *mut RawExceptionRecord,
    exception_address: *mut c_void,
    number_parameters: u32,
    _pad: u32,
    exception_information: [usize; 15],
}

#[repr(C)]
struct RawRuntimeFunction {
    begin_address: u32,
    end_address: u32,
    unwind_data: u32,
}

#[repr(C)]
struct RawDispatcherContext {
    control_pc: u64,
    image_base: u64,
    function_entry: *const RawRuntimeFunction,
    establisher_frame: u64,
    target_ip: u64,
    context_record: *mut Win64Context,
    language_handler: *const c_void,
    handler_data: *const c_void,
    history_table: *mut c_void,
    scope_index: u32,
    fill0: u32,
}

#[repr(C)]
struct ExceptionPointers {
    exception_record: *mut ExceptionRecord,
    context_record: *mut Win64Context,
}

#[repr(C)]
struct ScopeTable {
    count: u32,
}

#[repr(C)]
struct ScopeRecord {
    begin_address: u32,
    end_address: u32,
    handler_address: u32,
    jump_target: u32,
}

#[repr(C)]
struct PMD {
    mdisp: i32,
    pdisp: i32,
    vdisp: i32,
}

#[repr(C)]
struct TypeDescriptor {
    p_vf_table: *const c_void,
    spare: *mut c_void,
    name: [u8; 1],
}

#[repr(C)]
struct CatchableType {
    properties: u32,
    p_type: i32,
    this_displacement: PMD,
    size_or_offset: i32,
    copy_function: i32,
}

#[repr(C)]
struct CatchableTypeArray {
    n_catchable_types: i32,
    array_of_catchable_types: [i32; 1],
}

#[repr(C)]
struct ThrowInfo {
    attributes: u32,
    pmfn_unwind: i32,
    p_forward_compat: i32,
    p_catchable_type_array: i32,
}

#[repr(C)]
struct FuncInfo3 {
    magic_number: u32,
    max_state: i32,
    disp_unwind_map: i32,
    n_try_blocks: u32,
    disp_try_block_map: i32,
    n_ip_map_entries: u32,
    disp_ip_to_state_map: i32,
    disp_unwind_help: i32,
    disp_es_type_list: i32,
    eh_flags: i32,
}

#[repr(C)]
struct UnwindMapEntry3 {
    to_state: i32,
    action: i32,
}

#[repr(C)]
struct TryBlockMapEntry3 {
    try_low: i32,
    try_high: i32,
    catch_high: i32,
    n_catches: i32,
    disp_handler_array: i32,
}

#[repr(C)]
struct HandlerType3 {
    adjectives: u32,
    disp_type: i32,
    disp_catch_obj: i32,
    disp_of_handler: i32,
    disp_frame: u32,
}

#[repr(C)]
struct IpToStateMapEntry3 {
    ip: u32,
    state: i32,
}

#[repr(C)]
struct CompleteObjectLocator {
    signature: u32,
    offset: u32,
    cd_offset: u32,
    type_descriptor_rva: i32,
    class_descriptor_rva: i32,
    self_rva: i32,
}

#[repr(C)]
struct ClassHierarchyDescriptor {
    signature: u32,
    attributes: u32,
    num_base_classes: u32,
    base_class_array_rva: i32,
}

#[repr(C)]
struct BaseClassDescriptor {
    type_descriptor_rva: i32,
    num_contained_bases: u32,
    where_pmd: PMD,
    attributes: u32,
    class_descriptor_rva: i32,
}

#[repr(C)]
pub struct StdExceptionData {
    pub what: *const c_char,
    pub do_free: u8,
}

#[repr(C)]
pub struct StdTypeInfoData {
    pub undecorated_name: *const c_char,
    pub decorated_name: [c_char; 1],
}

#[repr(C)]
pub struct StdTypeInfoNode {
    pub next: *mut StdTypeInfoNode,
}

#[repr(C, align(16))]
pub struct JumpBuffer {
    pub frame: u64,
    pub rbx: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    pub rip: u64,
    pub mx_csr: u32,
    pub fp_csr: u16,
    pub spare: u16,
    pub xmm6_to_15: [[u8; 16]; 10],
}

global_asm!(
    ".text",
    ".globl __larp_win64_setjmp",
    ".hidden __larp_win64_setjmp",
    ".type __larp_win64_setjmp, @function",
    "__larp_win64_setjmp:",
    "mov [rcx + 0x00], rdx",
    "mov [rcx + 0x08], rbx",
    "lea rax, [rsp + 8]",
    "mov [rcx + 0x10], rax",
    "mov [rcx + 0x18], rbp",
    "mov [rcx + 0x20], rsi",
    "mov [rcx + 0x28], rdi",
    "mov [rcx + 0x30], r12",
    "mov [rcx + 0x38], r13",
    "mov [rcx + 0x40], r14",
    "mov [rcx + 0x48], r15",
    "mov rax, [rsp]",
    "mov [rcx + 0x50], rax",
    "stmxcsr [rcx + 0x58]",
    "fnstcw [rcx + 0x5C]",
    "movdqu [rcx + 0x60], xmm6",
    "movdqu [rcx + 0x70], xmm7",
    "movdqu [rcx + 0x80], xmm8",
    "movdqu [rcx + 0x90], xmm9",
    "movdqu [rcx + 0xA0], xmm10",
    "movdqu [rcx + 0xB0], xmm11",
    "movdqu [rcx + 0xC0], xmm12",
    "movdqu [rcx + 0xD0], xmm13",
    "movdqu [rcx + 0xE0], xmm14",
    "movdqu [rcx + 0xF0], xmm15",
    "xor eax, eax",
    "ret",
    ".size __larp_win64_setjmp, . - __larp_win64_setjmp",
    ".globl __larp_win64_longjmp",
    ".hidden __larp_win64_longjmp",
    ".type __larp_win64_longjmp, @function",
    "__larp_win64_longjmp:",
    "mov eax, edx",
    "test eax, eax",
    "jnz 2f",
    "mov eax, 1",
    "2:",
    "mov rbx, [rcx + 0x08]",
    "mov rbp, [rcx + 0x18]",
    "mov rsi, [rcx + 0x20]",
    "mov rdi, [rcx + 0x28]",
    "mov r12, [rcx + 0x30]",
    "mov r13, [rcx + 0x38]",
    "mov r14, [rcx + 0x40]",
    "mov r15, [rcx + 0x48]",
    "ldmxcsr [rcx + 0x58]",
    "fldcw [rcx + 0x5C]",
    "movdqu xmm6, [rcx + 0x60]",
    "movdqu xmm7, [rcx + 0x70]",
    "movdqu xmm8, [rcx + 0x80]",
    "movdqu xmm9, [rcx + 0x90]",
    "movdqu xmm10, [rcx + 0xA0]",
    "movdqu xmm11, [rcx + 0xB0]",
    "movdqu xmm12, [rcx + 0xC0]",
    "movdqu xmm13, [rcx + 0xD0]",
    "movdqu xmm14, [rcx + 0xE0]",
    "movdqu xmm15, [rcx + 0xF0]",
    "mov rdx, [rcx + 0x50]",
    "mov rsp, [rcx + 0x10]",
    "jmp rdx",
    ".size __larp_win64_longjmp, . - __larp_win64_longjmp",
);

unsafe extern "win64" {
    fn __larp_win64_setjmp(buf: *mut JumpBuffer, frame: u64) -> i32;
    fn __larp_win64_longjmp(buf: *mut JumpBuffer, val: i32) -> !;
}

#[inline]
fn rva_ptr<T>(image_base: u64, rva: i32) -> *const T {
    (image_base as usize).wrapping_add(rva as isize as usize) as *const T
}

fn find_pe_image_base(addr: usize) -> usize {
    if addr == 0 {
        return 0;
    }
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return 0;
    };
    let mut regions: Vec<(usize, usize, bool)> = Vec::new();
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else {
            continue;
        };
        let Some(perms) = parts.next() else {
            continue;
        };
        let Some((s, e)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (usize::from_str_radix(s, 16), usize::from_str_radix(e, 16))
        else {
            continue;
        };
        regions.push((start, end, perms.starts_with('r')));
    }
    let Some(mut idx) = regions.iter().position(|&(s, e, _)| addr >= s && addr < e) else {
        return 0;
    };
    while idx > 0 && regions[idx - 1].1 == regions[idx].0 {
        idx -= 1;
    }
    let (base, end, readable) = regions[idx];
    if !readable || end - base < 0x40 {
        return 0;
    }
    // Check DOS MZ signature and PE\0\0 header to confirm this mapping is a PE image.
    unsafe {
        if *(base as *const u16) != 0x5A4D {
            return 0;
        }
        let e_lfanew = *((base + 0x3C) as *const u32) as usize;
        if e_lfanew + 4 <= end - base && *((base + e_lfanew) as *const u32) == 0x0000_4550 {
            return base;
        }
    }
    0
}

unsafe fn adjust_pointer(obj: usize, pmd: &PMD) -> usize {
    let mut ptr = obj.wrapping_add(pmd.mdisp as isize as usize);
    if pmd.pdisp >= 0 {
        let vbptr_loc = obj.wrapping_add(pmd.pdisp as isize as usize);
        let vbtable = unsafe { *(vbptr_loc as *const usize) };
        let vdisp_val =
            unsafe { *(vbtable.wrapping_add(pmd.vdisp as isize as usize) as *const i32) };
        ptr = ptr
            .wrapping_add(pmd.pdisp as isize as usize)
            .wrapping_add(vdisp_val as isize as usize);
    }
    ptr
}

unsafe fn type_desc_name_bytes<'a>(td: *const TypeDescriptor) -> &'a [u8] {
    if td.is_null() {
        return &[];
    }
    let name_ptr = unsafe { (&raw const (*td).name).cast::<c_char>() };
    unsafe { CStr::from_ptr(name_ptr) }.to_bytes()
}

unsafe fn match_catch_type(
    throw_info: *const ThrowInfo,
    throw_image_base: u64,
    catch_type: *const TypeDescriptor,
    adjectives: u32,
) -> Option<*const CatchableType> {
    if catch_type.is_null() {
        return None;
    }
    if throw_info.is_null() {
        return None;
    }
    let cta_rva = unsafe { (*throw_info).p_catchable_type_array };
    if cta_rva == 0 {
        return None;
    }
    let cta = rva_ptr::<CatchableTypeArray>(throw_image_base, cta_rva);
    let count = unsafe { (*cta).n_catchable_types }.max(0) as usize;
    let catch_name = unsafe { type_desc_name_bytes(catch_type) };
    let throw_attrs = unsafe { (*throw_info).attributes };
    if (throw_attrs & 1) != 0 && (adjectives & HT_IS_CONST) == 0 {
        return None;
    }
    let arr_ptr = unsafe { (&raw const (*cta).array_of_catchable_types).cast::<i32>() };
    for i in 0..count {
        let ct_rva = unsafe { *arr_ptr.add(i) };
        if ct_rva == 0 {
            continue;
        }
        let ct = rva_ptr::<CatchableType>(throw_image_base, ct_rva);
        let ct_td_rva = unsafe { (*ct).p_type };
        if ct_td_rva == 0 {
            continue;
        }
        let ct_td = rva_ptr::<TypeDescriptor>(throw_image_base, ct_td_rva);
        if ptr::eq(ct_td, catch_type) || unsafe { type_desc_name_bytes(ct_td) } == catch_name {
            return Some(ct);
        }
    }
    None
}

unsafe fn build_catch_object(
    establisher_frame: u64,
    disp_catch_obj: i32,
    adjectives: u32,
    thrown_obj: usize,
    ct: *const CatchableType,
    throw_image_base: u64,
) {
    if disp_catch_obj == 0 || thrown_obj == 0 || ct.is_null() {
        return;
    }
    let dst = (establisher_frame as usize).wrapping_add(disp_catch_obj as isize as usize);
    let ct_ref = unsafe { &*ct };
    let adjusted = unsafe { adjust_pointer(thrown_obj, &ct_ref.this_displacement) };
    if (adjectives & HT_IS_REFERENCE) != 0 || (ct_ref.properties & CT_BY_REFERENCE_ONLY) != 0 {
        unsafe { *(dst as *mut usize) = adjusted };
        return;
    }
    if (ct_ref.properties & CT_IS_SIMPLE_TYPE) != 0 || ct_ref.copy_function == 0 {
        let size = ct_ref.size_or_offset.max(0) as usize;
        if size > 0 {
            unsafe { ptr::copy_nonoverlapping(adjusted as *const u8, dst as *mut u8, size) };
        }
        return;
    }
    let copy_fn_addr = rva_ptr::<u8>(throw_image_base, ct_ref.copy_function) as usize;
    if (ct_ref.properties & CT_HAS_VIRTUAL_BASE) != 0 {
        let f: unsafe extern "win64" fn(usize, usize, i32) =
            unsafe { std::mem::transmute(copy_fn_addr) };
        unsafe { f(dst, adjusted, 1) };
    } else {
        let f: unsafe extern "win64" fn(usize, usize) =
            unsafe { std::mem::transmute(copy_fn_addr) };
        unsafe { f(dst, adjusted) };
    }
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "_CxxThrowException" => _CxxThrowException as *const () as usize,
        "__C_specific_handler" => __C_specific_handler as *const () as usize,
        "__CxxFrameHandler3" => __CxxFrameHandler3 as *const () as usize,
        "__CxxFrameHandler4" => __CxxFrameHandler4 as *const () as usize,
        "__RTDynamicCast" => __RTDynamicCast as *const () as usize,
        "__RTCastToVoid" => __RTCastToVoid as *const () as usize,
        "__RTtypeid" => __RTtypeid as *const () as usize,
        "__current_exception" => __current_exception as *const () as usize,
        "__current_exception_context" => __current_exception_context as *const () as usize,
        "__uncaught_exceptions" => __uncaught_exceptions as *const () as usize,
        "setjmp" | "__intrinsic_setjmp" | "__intrinsic_setjmpex" => {
            __larp_win64_setjmp as *const () as usize
        }
        "longjmp" => __larp_win64_longjmp as *const () as usize,
        "__std_exception_copy" => __std_exception_copy as *const () as usize,
        "__std_exception_destroy" => __std_exception_destroy as *const () as usize,
        "__std_terminate" => __std_terminate as *const () as usize,
        "__std_type_info_compare" => __std_type_info_compare as *const () as usize,
        "__std_type_info_destroy_list" => __std_type_info_destroy_list as *const () as usize,
        "__std_type_info_hash" => __std_type_info_hash as *const () as usize,
        "__std_type_info_name" => __std_type_info_name as *const () as usize,
        "_purecall" => _purecall as *const () as usize,
        "_set_purecall_handler" => _set_purecall_handler as *const () as usize,
        "memchr" => memchr as *const () as usize,
        "memcmp" => memcmp as *const () as usize,
        "memcpy" => memcpy as *const () as usize,
        "memmove" => memmove as *const () as usize,
        "memset" => memset as *const () as usize,
        "strchr" => strchr as *const () as usize,
        "strrchr" => strrchr as *const () as usize,
        "strstr" => strstr as *const () as usize,
        "wcschr" => wcschr as *const () as usize,
        "wcsrchr" => wcsrchr as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
