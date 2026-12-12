use super::*;

pub unsafe extern "win64" fn __current_exception() -> *mut *mut c_void {
    CURRENT_EXCEPTION.with(|c| c.as_ptr())
}

pub unsafe extern "win64" fn __current_exception_context() -> *mut *mut c_void {
    CURRENT_EXCEPTION_CONTEXT.with(|c| c.as_ptr())
}

pub unsafe extern "win64" fn __uncaught_exceptions() -> i32 {
    UNCAUGHT_EXCEPTIONS.with(Cell::get)
}

pub unsafe extern "win64" fn __std_exception_copy(
    from: *const StdExceptionData,
    to: *mut StdExceptionData,
) {
    if from.is_null() || to.is_null() {
        return;
    }
    let src = unsafe { &*from };
    let dst = unsafe { &mut *to };
    if src.do_free == 0 || src.what.is_null() {
        dst.what = src.what;
        dst.do_free = 0;
        return;
    }
    let bytes = unsafe { CStr::from_ptr(src.what) }.to_bytes_with_nul();
    let buf = unsafe { libc::malloc(bytes.len()) }.cast::<c_char>();
    if buf.is_null() {
        dst.what = ptr::null();
        dst.do_free = 0;
        return;
    }
    unsafe { ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, bytes.len()) };
    dst.what = buf;
    dst.do_free = 1;
}

pub unsafe extern "win64" fn __std_exception_destroy(data: *mut StdExceptionData) {
    if data.is_null() {
        return;
    }
    let d = unsafe { &mut *data };
    if d.do_free != 0 && !d.what.is_null() {
        unsafe { libc::free(d.what.cast_mut().cast::<c_void>()) };
    }
    d.what = ptr::null();
    d.do_free = 0;
}

pub unsafe extern "win64" fn __std_terminate() -> ! {
    tracing::error!("vcruntime: __std_terminate invoked");
    std::process::abort()
}

pub unsafe extern "win64" fn __std_type_info_compare(
    lhs: *const StdTypeInfoData,
    rhs: *const StdTypeInfoData,
) -> i32 {
    if ptr::eq(lhs, rhs) {
        return 0;
    }
    if lhs.is_null() {
        return -1;
    }
    if rhs.is_null() {
        return 1;
    }
    unsafe {
        let l = (&raw const (*lhs).decorated_name).cast::<c_char>().add(1);
        let r = (&raw const (*rhs).decorated_name).cast::<c_char>().add(1);
        libc::strcmp(l, r)
    }
}

pub unsafe extern "win64" fn __std_type_info_destroy_list(root: *mut StdTypeInfoNode) {
    if root.is_null() {
        return;
    }
    let mut cur = unsafe {
        let head = (*root).next;
        (*root).next = ptr::null_mut();
        head
    };
    while !cur.is_null() {
        let next = unsafe { (*cur).next };
        unsafe { libc::free(cur.cast::<c_void>()) };
        cur = next;
    }
}

pub unsafe extern "win64" fn __std_type_info_hash(data: *const StdTypeInfoData) -> usize {
    if data.is_null() {
        return 0;
    }
    let bytes = unsafe {
        let p = (&raw const (*data).decorated_name).cast::<c_char>().add(1);
        CStr::from_ptr(p).to_bytes()
    };
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash as usize
}

pub unsafe extern "win64" fn __std_type_info_name(
    data: *mut StdTypeInfoData,
    _root: *mut StdTypeInfoNode,
) -> *const c_char {
    if data.is_null() {
        return ptr::null();
    }
    unsafe {
        if !(*data).undecorated_name.is_null() {
            return (*data).undecorated_name;
        }
        (&raw const (*data).decorated_name).cast::<c_char>().add(1)
    }
}

pub unsafe extern "win64" fn _purecall() -> i32 {
    let h = PURECALL_HANDLER.load(Ordering::Acquire);
    if h != 0 {
        let f: unsafe extern "win64" fn() = unsafe { std::mem::transmute(h) };
        unsafe { f() };
    }
    tracing::error!("vcruntime: _purecall invoked");
    std::process::abort()
}

pub unsafe extern "win64" fn _set_purecall_handler(handler: usize) -> usize {
    PURECALL_HANDLER.swap(handler, Ordering::AcqRel)
}
