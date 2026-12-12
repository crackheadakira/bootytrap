use super::*;

pub(super) unsafe extern "win64" fn get_std_handle(std_handle: u32) -> *mut c_void {
    match std_handle {
        STD_INPUT_HANDLE => STDIN_SENTINEL as *mut c_void,
        STD_OUTPUT_HANDLE => STDOUT_SENTINEL as *mut c_void,
        STD_ERROR_HANDLE => STDERR_SENTINEL as *mut c_void,
        _ => {
            set_last_error(ERROR_INVALID_HANDLE);
            INVALID_HANDLE_VALUE as *mut c_void
        }
    }
}

pub(super) unsafe extern "win64" fn get_file_type(handle: *mut c_void) -> u32 {
    if std_fd_for_handle(handle).is_some() {
        return FILE_TYPE_CHAR;
    }
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(handle as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return FILE_TYPE_UNKNOWN;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    if obj.is_pipe {
        FILE_TYPE_PIPE
    } else {
        FILE_TYPE_DISK
    }
}

pub(super) unsafe extern "win64" fn write_console_w(
    console_output: *mut c_void,
    buffer: *const u16,
    chars_to_write: u32,
    chars_written: *mut u32,
    _reserved: *const c_void,
) -> i32 {
    if buffer.is_null() && chars_to_write > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let fd = std_fd_for_handle(console_output).unwrap_or(libc::STDOUT_FILENO);
    let slice = if chars_to_write == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(buffer, chars_to_write as usize) }
    };
    let text = String::from_utf16_lossy(slice);
    let bytes = text.as_bytes();
    let _ = unsafe { libc::write(fd, bytes.as_ptr().cast(), bytes.len()) };
    if !chars_written.is_null() {
        unsafe { *chars_written = chars_to_write };
    }
    1
}

pub(super) unsafe extern "win64" fn write_console_a(
    console_output: *mut c_void,
    buffer: *const u8,
    chars_to_write: u32,
    chars_written: *mut u32,
    _reserved: *const c_void,
) -> i32 {
    if buffer.is_null() && chars_to_write > 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let fd = std_fd_for_handle(console_output).unwrap_or(libc::STDOUT_FILENO);
    if chars_to_write > 0 {
        let _ = unsafe { libc::write(fd, buffer.cast(), chars_to_write as usize) };
    }
    if !chars_written.is_null() {
        unsafe { *chars_written = chars_to_write };
    }
    1
}

pub(super) unsafe extern "win64" fn create_pipe(
    read_pipe: *mut *mut c_void,
    write_pipe: *mut *mut c_void,
    _pipe_attributes: *const c_void,
    _size: u32,
) -> i32 {
    if read_pipe.is_null() || write_pipe.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let mut fds = [0i32; 2];
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        set_io_err(&std::io::Error::last_os_error());
        return 0;
    }
    let rfile = unsafe { File::from_raw_fd(fds[0]) };
    let wfile = unsafe { File::from_raw_fd(fds[1]) };
    let rh = handles::insert_custom(Arc::new(Mutex::new(FileObject {
        file: rfile,
        path: PathBuf::new(),
        is_dir: false,
        is_pipe: true,
        delete_on_close: false,
    })));
    let wh = handles::insert_custom(Arc::new(Mutex::new(FileObject {
        file: wfile,
        path: PathBuf::new(),
        is_dir: false,
        is_pipe: true,
        delete_on_close: false,
    })));
    unsafe {
        *read_pipe = rh as *mut c_void;
        *write_pipe = wh as *mut c_void;
    }
    1
}

pub(super) unsafe extern "win64" fn peek_named_pipe(
    named_pipe: *mut c_void,
    _buffer: *mut u8,
    _buffer_size: u32,
    bytes_read: *mut u32,
    total_bytes_avail: *mut u32,
    bytes_left_this_message: *mut u32,
) -> i32 {
    let Some(arc) = handles::get_custom::<Mutex<FileObject>>(named_pipe as usize) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let mut avail: libc::c_int = 0;
    let rc = unsafe { libc::ioctl(obj.file.as_raw_fd(), libc::FIONREAD, &mut avail) };
    if rc < 0 {
        set_io_err(&std::io::Error::last_os_error());
        return 0;
    }
    let avail_u32 = avail.max(0) as u32;
    unsafe {
        if !bytes_read.is_null() {
            *bytes_read = 0;
        }
        if !total_bytes_avail.is_null() {
            *total_bytes_avail = avail_u32;
        }
        if !bytes_left_this_message.is_null() {
            *bytes_left_this_message = avail_u32;
        }
    }
    1
}

pub(super) unsafe extern "win64" fn set_named_pipe_handle_state(
    named_pipe: *mut c_void,
    _mode: *const u32,
    _max_collection_count: *const u32,
    _collect_data_timeout: *const u32,
) -> i32 {
    if handles::get_custom::<Mutex<FileObject>>(named_pipe as usize).is_none() {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    1
}

pub(super) unsafe extern "win64" fn wait_named_pipe_w(_named_pipe_name: *const u16, _timeout: u32) -> i32 {
    set_last_error(ERROR_FILE_NOT_FOUND);
    0
}
