use super::*;

pub(super) unsafe extern "win64" fn get_system_metrics(index: i32) -> i32 {
    match index {
        0 | 78 => 1920,
        1 | 79 => 1080,
        80 => 1,
        _ => 0,
    }
}

pub(super) unsafe extern "win64" fn system_parameters_info_w(
    _action: u32,
    _param: u32,
    _pv_param: *mut c_void,
    _win_ini: u32,
) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn set_cursor(cursor: usize) -> usize {
    cursor
}

pub(super) unsafe extern "win64" fn load_cursor(_instance: usize, _name: *const c_void) -> usize {
    0x1001
}

pub(super) unsafe extern "win64" fn show_cursor(show: i32) -> i32 {
    let next = if show != 0 {
        CURSOR_SHOW_COUNT.fetch_add(1, Ordering::Relaxed) + 1
    } else {
        CURSOR_SHOW_COUNT.fetch_sub(1, Ordering::Relaxed) - 1
    };
    if let Some(actor) = ensure_wsi_actor() {
        let _ = actor.tx.send(WsiCmd::ShowCursor { show: next >= 0 });
    }
    next
}

pub(super) unsafe extern "win64" fn clip_cursor(rect: *const Rect) -> i32 {
    let active = WSI.lock().ok().map(|st| st.active_hwnd).unwrap_or(0);
    if active != 0 {
        let _ = set_relative_mouse_mode(active, !rect.is_null());
    }
    1
}

pub(super) unsafe extern "win64" fn get_cursor_pos(pt: *mut Point) -> i32 {
    if pt.is_null() {
        return 0;
    }
    if let Ok(st) = WSI.lock() {
        unsafe {
            *pt = Point {
                x: st.mouse_x as i32,
                y: st.mouse_y as i32,
            };
        }
    }
    1
}

pub(super) unsafe extern "win64" fn set_cursor_pos(x: i32, y: i32) -> i32 {
    if let Ok(mut st) = WSI.lock() {
        st.mouse_x = x as f32;
        st.mouse_y = y as f32;
    }
    1
}

pub(super) unsafe extern "win64" fn get_async_key_state(vkey: i32) -> i16 {
    if !(0..256).contains(&vkey) {
        return 0;
    }
    if KEY_STATE[vkey as usize].load(Ordering::Relaxed) {
        -32768i16
    } else {
        0
    }
}

pub(super) unsafe extern "win64" fn get_keyboard_state_win(buf: *mut u8) -> i32 {
    if buf.is_null() {
        return 0;
    }
    for i in 0..256 {
        let val = if KEY_STATE[i].load(Ordering::Relaxed) {
            0x80u8
        } else {
            0u8
        };
        unsafe { *buf.add(i) = val };
    }
    1
}

pub(super) unsafe extern "win64" fn map_virtual_key_w(code: u32, map_type: u32) -> u32 {
    match map_type {
        0 => vk_to_sdl_scancode(code),
        1 | 3 => sdl_scancode_to_vk(code) as u32,
        2 => code,
        _ => 0,
    }
}

pub(super) unsafe extern "win64" fn monitor_from_window(_hwnd: usize, _flags: u32) -> usize {
    0x2001
}

pub(super) unsafe extern "win64" fn monitor_from_point(_pt: u64, _flags: u32) -> usize {
    0x2001
}

pub(super) unsafe extern "win64" fn monitor_from_rect(_rect: *const Rect, _flags: u32) -> usize {
    0x2001
}

pub(super) unsafe extern "win64" fn get_monitor_info_w(_monitor: usize, info: *mut MonitorInfo) -> i32 {
    if info.is_null() {
        return 0;
    }
    unsafe {
        (*info).rc_monitor = Rect {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1080,
        };
        (*info).rc_work = (*info).rc_monitor;
        (*info).dw_flags = 1;
    }
    1
}

pub(super) unsafe extern "win64" fn message_box_a(
    _hwnd: usize,
    text: *const c_char,
    caption: *const c_char,
    _kind: u32,
) -> i32 {
    tracing::warn!(caption = %read_cstr(caption), text = %read_cstr(text), "MessageBoxA");
    1
}

pub(super) unsafe extern "win64" fn message_box_w(
    _hwnd: usize,
    text: *const u16,
    caption: *const u16,
    _kind: u32,
) -> i32 {
    tracing::warn!(caption = %read_wstr(caption), text = %read_wstr(text), "MessageBoxW");
    1
}

pub(super) unsafe extern "win64" fn get_desktop_window() -> usize {
    0x0000_0001
}

pub(super) fn toggle_fullscreen_on_actor(api: &Sdl3Api, hwnd: usize) -> bool {
    let mut sdl_ptr = 0usize;
    let mut next_fs = false;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.fullscreen = !rec.fullscreen;
            next_fs = rec.fullscreen;
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0 {
        return unsafe { (api.set_window_fullscreen)(sdl_ptr as *mut c_void, next_fs) };
    }
    false
}

pub fn toggle_fullscreen(hwnd: usize) -> bool {
    if is_wsi_actor_thread() {
        return load_sdl3().is_some_and(|api| toggle_fullscreen_on_actor(api, hwnd));
    }
    let mut sdl_ptr = 0usize;
    let mut next_fs = false;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.fullscreen = !rec.fullscreen;
            next_fs = rec.fullscreen;
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let (tx, rx) = mpsc::sync_channel(1);
        if actor
            .tx
            .send(WsiCmd::SetFullscreen {
                sdl_window: sdl_ptr,
                fullscreen: next_fs,
                reply: tx,
            })
            .is_ok()
        {
            return rx.recv().unwrap_or(false);
        }
    }
    false
}
