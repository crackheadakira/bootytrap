use super::*;

pub(super) unsafe extern "win64" fn peek_message_a(
    lp_msg: *mut Msg,
    _hwnd: usize,
    _min: u32,
    _max: u32,
    remove_msg: u32,
) -> i32 {
    let _ = ensure_wsi_actor();
    let Ok(mut st) = WSI.lock() else { return 0 };
    let msg = if (remove_msg & PM_REMOVE) != 0 {
        st.messages.pop_front()
    } else {
        st.messages.front().copied()
    };
    if let Some(m) = msg {
        if !lp_msg.is_null() {
            unsafe { *lp_msg = m };
        }
        1
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn get_message_a(lp_msg: *mut Msg, hwnd: usize, min: u32, max: u32) -> i32 {
    if unsafe { peek_message_a(lp_msg, hwnd, min, max, PM_REMOVE) } != 0 {
        let is_quit = !lp_msg.is_null() && unsafe { (*lp_msg).message == WM_QUIT };
        return i32::from(!is_quit);
    }
    std::thread::sleep(std::time::Duration::from_millis(1));
    if !lp_msg.is_null() {
        unsafe { *lp_msg = Msg::default() };
    }
    1
}

pub(super) unsafe extern "win64" fn translate_message(_lp_msg: *const Msg) -> i32 {
    0
}

pub(super) unsafe extern "win64" fn dispatch_message_a(lp_msg: *const Msg) -> isize {
    if lp_msg.is_null() {
        return 0;
    }
    let msg = unsafe { *lp_msg };
    let wndproc = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&msg.hwnd)?.wndproc);
    if let Some(proc_fn) = wndproc {
        unsafe { proc_fn(msg.hwnd, msg.message, msg.wparam, msg.lparam) }
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn def_window_proc_a(
    hwnd: usize,
    msg: u32,
    _wparam: usize,
    _lparam: isize,
) -> isize {
    if msg == WM_CLOSE {
        unsafe { destroy_window(hwnd) };
    }
    0
}

pub(super) unsafe extern "win64" fn post_message_a(
    hwnd: usize,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> i32 {
    if let Ok(mut st) = WSI.lock() {
        st.push_msg(Msg {
            hwnd,
            message,
            wparam,
            lparam,
            ..Default::default()
        });
        1
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn send_message_a(
    hwnd: usize,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    let wndproc = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd)?.wndproc);
    if let Some(proc_fn) = wndproc {
        unsafe { proc_fn(hwnd, message, wparam, lparam) }
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn post_quit_message(exit_code: i32) {
    if let Ok(mut st) = WSI.lock() {
        st.quit_posted = true;
        st.quit_code = exit_code;
        let hwnd = st.active_hwnd;
        st.push_msg(Msg {
            hwnd,
            message: WM_QUIT,
            wparam: exit_code as usize,
            ..Default::default()
        });
    }
}

pub(super) unsafe extern "win64" fn get_foreground_window() -> usize {
    WSI.lock().map(|st| st.active_hwnd).unwrap_or(0)
}

pub(super) unsafe extern "win64" fn set_focus(hwnd: usize) -> usize {
    if let Ok(mut st) = WSI.lock() {
        let prev = st.active_hwnd;
        st.active_hwnd = hwnd;
        prev
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn set_foreground_window(hwnd: usize) -> i32 {
    if let Ok(mut st) = WSI.lock() {
        st.active_hwnd = hwnd;
        1
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn get_window_thread_process_id(_hwnd: usize, pid: *mut u32) -> u32 {
    let cur_pid = std::process::id();
    if !pid.is_null() {
        unsafe { *pid = cur_pid };
    }
    unsafe { libc::syscall(libc::SYS_gettid) as u32 }
}
