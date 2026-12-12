use super::*;

unsafe fn get_complete_object_locator(
    inptr: *const c_void,
) -> Option<(*const CompleteObjectLocator, u64)> {
    if inptr.is_null() {
        return None;
    }
    let vftable = unsafe { *(inptr as *const usize) };
    if vftable < 8 {
        return None;
    }
    let col = unsafe { *((vftable - 8) as *const *const CompleteObjectLocator) };
    if col.is_null() {
        return None;
    }
    let col_ref = unsafe { &*col };
    let image_base = if col_ref.signature == 1 {
        (col as usize).wrapping_sub(col_ref.self_rva as isize as usize) as u64
    } else {
        0
    };
    Some((col, image_base))
}

pub unsafe extern "win64" fn __RTCastToVoid(inptr: *mut c_void) -> *mut c_void {
    let Some((col, _)) = (unsafe { get_complete_object_locator(inptr) }) else {
        return ptr::null_mut();
    };
    let col_ref = unsafe { &*col };
    let mut obj = (inptr as usize).wrapping_sub(col_ref.offset as usize);
    if col_ref.cd_offset != 0 {
        let disp = unsafe { *((inptr as usize - col_ref.cd_offset as usize) as *const i32) };
        obj = obj.wrapping_sub(disp as isize as usize);
    }
    obj as *mut c_void
}

pub unsafe extern "win64" fn __RTtypeid(inptr: *mut c_void) -> *mut c_void {
    let Some((col, image_base)) = (unsafe { get_complete_object_locator(inptr) }) else {
        return ptr::null_mut();
    };
    let col_ref = unsafe { &*col };
    if col_ref.signature == 1 {
        rva_ptr::<TypeDescriptor>(image_base, col_ref.type_descriptor_rva) as *mut c_void
    } else {
        col_ref.type_descriptor_rva as usize as *mut c_void
    }
}

pub unsafe extern "win64" fn __RTDynamicCast(
    inptr: *mut c_void,
    vfdelta: i32,
    _src_type: *const c_void,
    target_type: *const c_void,
    _is_reference: i32,
) -> *mut c_void {
    if inptr.is_null() || target_type.is_null() {
        return ptr::null_mut();
    }
    let Some((col, image_base)) = (unsafe { get_complete_object_locator(inptr) }) else {
        return ptr::null_mut();
    };
    let col_ref = unsafe { &*col };
    if col_ref.signature != 1 {
        return ptr::null_mut();
    }
    let mut complete_obj = (inptr as usize)
        .wrapping_sub(col_ref.offset as usize)
        .wrapping_sub(vfdelta as isize as usize);
    if col_ref.cd_offset != 0 {
        let disp = unsafe { *((inptr as usize - col_ref.cd_offset as usize) as *const i32) };
        complete_obj = complete_obj.wrapping_sub(disp as isize as usize);
    }
    let target_td = target_type.cast::<TypeDescriptor>();
    let target_name = unsafe { type_desc_name_bytes(target_td) };
    let chd = rva_ptr::<ClassHierarchyDescriptor>(image_base, col_ref.class_descriptor_rva);
    if chd.is_null() {
        return ptr::null_mut();
    }
    let chd_ref = unsafe { &*chd };
    let bca = rva_ptr::<i32>(image_base, chd_ref.base_class_array_rva);
    for i in 0..chd_ref.num_base_classes as usize {
        let bcd_rva = unsafe { *bca.add(i) };
        if bcd_rva == 0 {
            continue;
        }
        let bcd = unsafe { &*rva_ptr::<BaseClassDescriptor>(image_base, bcd_rva) };
        let bcd_td = rva_ptr::<TypeDescriptor>(image_base, bcd.type_descriptor_rva);
        if ptr::eq(bcd_td, target_td) || unsafe { type_desc_name_bytes(bcd_td) } == target_name {
            let result = unsafe { adjust_pointer(complete_obj, &bcd.where_pmd) };
            return result as *mut c_void;
        }
    }
    ptr::null_mut()
}
