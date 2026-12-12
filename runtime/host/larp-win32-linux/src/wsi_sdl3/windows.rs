use super::*;

fn create_window_common(
    ex_style: u32,
    class_name: String,
    title: String,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
) -> usize {
    let w = if width <= 0 || width == CW_USEDEFAULT {
        1920
    } else {
        width
    };
    let h = if height <= 0 || height == CW_USEDEFAULT {
        1080
    } else {
        height
    };
    let pos_x = if x == CW_USEDEFAULT { 0 } else { x };
    let pos_y = if y == CW_USEDEFAULT { 0 } else { y };

    let mut sdl_window = 0usize;
    let mut sdl_id = 0u32;
    if let Some(actor) = ensure_wsi_actor() {
        let (tx, rx) = mpsc::sync_channel(1);
        if actor
            .tx
            .send(WsiCmd::CreateWindow {
                title: title.clone(),
                width: w,
                height: h,
                reply: tx,
            })
            .is_ok()
            && let Ok((win, id)) = rx.recv()
        {
            sdl_window = win;
            sdl_id = id;
        }
    }

    let hwnd = NEXT_HWND.fetch_add(4, Ordering::Relaxed);
    if let Ok(mut st) = WSI.lock() {
        let wndproc = st
            .classes
            .get(&class_name.to_ascii_lowercase())
            .copied()
            .flatten();
        if sdl_id != 0 {
            st.sdl_to_hwnd.insert(sdl_id, hwnd);
        }
        st.windows.insert(
            hwnd,
            WindowRecord {
                sdl_window,
                sdl_id,
                wndproc,
                x: pos_x,
                y: pos_y,
                width: w,
                height: h,
                style,
                ex_style,
                user_data: 0,
                visible: true,
                fullscreen: false,
                title,
                props: HashMap::new(),
            },
        );
        st.active_hwnd = hwnd;
    }
    pump_events();
    hwnd
}

pub(super) unsafe extern "win64" fn register_class_ex_a(wc: *const WndClassExA) -> u16 {
    if wc.is_null() {
        return 0;
    }
    let class_name = read_cstr(unsafe { (*wc).lpsz_class_name }).to_ascii_lowercase();
    let wndproc = unsafe { (*wc).lpfn_wnd_proc };
    if let Ok(mut st) = WSI.lock() {
        st.classes.insert(class_name, wndproc);
    }
    NEXT_ATOM.fetch_add(1, Ordering::Relaxed) as u16
}

pub(super) unsafe extern "win64" fn register_class_ex_w(wc: *const WndClassExW) -> u16 {
    if wc.is_null() {
        return 0;
    }
    let class_name = read_wstr(unsafe { (*wc).lpsz_class_name }).to_ascii_lowercase();
    let wndproc = unsafe { (*wc).lpfn_wnd_proc };
    if let Ok(mut st) = WSI.lock() {
        st.classes.insert(class_name, wndproc);
    }
    NEXT_ATOM.fetch_add(1, Ordering::Relaxed) as u16
}

pub(super) unsafe extern "win64" fn unregister_class_a(_name: *const c_char, _inst: usize) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn unregister_class_w(_name: *const u16, _inst: usize) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn create_window_ex_a(
    ex_style: u32,
    class_name: *const c_char,
    window_name: *const c_char,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    _parent: usize,
    _menu: usize,
    _instance: usize,
    _param: *mut c_void,
) -> usize {
    create_window_common(
        ex_style,
        read_cstr(class_name),
        read_cstr(window_name),
        style,
        x,
        y,
        width,
        height,
    )
}

pub(super) unsafe extern "win64" fn create_window_ex_w(
    ex_style: u32,
    class_name: *const u16,
    window_name: *const u16,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    _parent: usize,
    _menu: usize,
    _instance: usize,
    _param: *mut c_void,
) -> usize {
    create_window_common(
        ex_style,
        read_wstr(class_name),
        read_wstr(window_name),
        style,
        x,
        y,
        width,
        height,
    )
}

pub(super) unsafe extern "win64" fn destroy_window(hwnd: usize) -> i32 {
    let mut sdl_ptr = 0usize;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.remove(&hwnd) {
            sdl_ptr = rec.sdl_window;
            if rec.sdl_id != 0 {
                st.sdl_to_hwnd.remove(&rec.sdl_id);
            }
            if st.active_hwnd == hwnd {
                st.active_hwnd = st.windows.keys().next().copied().unwrap_or(0);
            }
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::DestroyWindow {
            sdl_window: sdl_ptr,
        });
    }
    1
}

pub(super) unsafe extern "win64" fn show_window(hwnd: usize, cmd_show: i32) -> i32 {
    let mut sdl_ptr = 0usize;
    let mut was_visible = false;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            was_visible = rec.visible;
            rec.visible = cmd_show != SW_HIDE;
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::ShowWindow {
            sdl_window: sdl_ptr,
            show: cmd_show != SW_HIDE,
        });
    }
    i32::from(was_visible)
}

pub(super) unsafe extern "win64" fn update_window(_hwnd: usize) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn is_window(hwnd: usize) -> i32 {
    WSI.lock()
        .map(|st| i32::from(st.windows.contains_key(&hwnd)))
        .unwrap_or(0)
}

pub(super) unsafe extern "win64" fn is_window_visible(hwnd: usize) -> i32 {
    WSI.lock()
        .map(|st| i32::from(st.windows.get(&hwnd).is_some_and(|w| w.visible)))
        .unwrap_or(0)
}

pub(super) unsafe extern "win64" fn get_client_rect(hwnd: usize, rect: *mut Rect) -> i32 {
    if rect.is_null() {
        return 0;
    }
    let (w, h) = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd).map(|r| (r.width, r.height)))
        .unwrap_or((1920, 1080));
    unsafe {
        *rect = Rect {
            left: 0,
            top: 0,
            right: w,
            bottom: h,
        };
    }
    1
}

pub(super) unsafe extern "win64" fn get_window_rect(hwnd: usize, rect: *mut Rect) -> i32 {
    if rect.is_null() {
        return 0;
    }
    let (x, y, w, h) = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd).map(|r| (r.x, r.y, r.width, r.height)))
        .unwrap_or((0, 0, 1920, 1080));
    unsafe {
        *rect = Rect {
            left: x,
            top: y,
            right: x + w,
            bottom: y + h,
        };
    }
    1
}

pub(super) unsafe extern "win64" fn set_window_pos(
    hwnd: usize,
    _insert_after: usize,
    x: i32,
    y: i32,
    cx: i32,
    cy: i32,
    flags: u32,
) -> i32 {
    let mut sdl_ptr = 0usize;
    let move_ok = (flags & 0x0002) == 0;
    let size_ok = (flags & 0x0001) == 0;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            if move_ok {
                rec.x = x;
                rec.y = y;
            }
            if size_ok && cx > 0 && cy > 0 {
                rec.width = cx;
                rec.height = cy;
            }
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::SetWindowPos {
            sdl_window: sdl_ptr,
            pos: move_ok.then_some((x, y)),
            size: (size_ok && cx > 0 && cy > 0).then_some((cx, cy)),
        });
    }
    1
}

pub(super) unsafe extern "win64" fn move_window(
    hwnd: usize,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    _repaint: i32,
) -> i32 {
    unsafe { set_window_pos(hwnd, 0, x, y, width, height, 0) }
}

pub(super) unsafe extern "win64" fn adjust_window_rect(_rect: *mut Rect, _style: u32, _menu: i32) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn adjust_window_rect_ex(
    _rect: *mut Rect,
    _style: u32,
    _menu: i32,
    _ex_style: u32,
) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn client_to_screen(_hwnd: usize, _pt: *mut Point) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn screen_to_client(_hwnd: usize, _pt: *mut Point) -> i32 {
    1
}

pub(super) unsafe extern "win64" fn set_window_text_a(hwnd: usize, text: *const c_char) -> i32 {
    let title = read_cstr(text);
    let mut sdl_ptr = 0usize;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.title = title.clone();
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::SetWindowTitle {
            sdl_window: sdl_ptr,
            title,
        });
    }
    1
}

pub(super) unsafe extern "win64" fn set_window_text_w(hwnd: usize, text: *const u16) -> i32 {
    let title = read_wstr(text);
    let mut sdl_ptr = 0usize;
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.title = title.clone();
            sdl_ptr = rec.sdl_window;
        }
    }
    if sdl_ptr != 0
        && let Some(actor) = ensure_wsi_actor()
    {
        let _ = actor.tx.send(WsiCmd::SetWindowTitle {
            sdl_window: sdl_ptr,
            title,
        });
    }
    1
}

pub(super) unsafe extern "win64" fn get_window_text_w(hwnd: usize, buf: *mut u16, max_count: i32) -> i32 {
    if buf.is_null() || max_count <= 0 {
        return 0;
    }
    let title = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd).map(|r| r.title.clone()))
        .unwrap_or_default();
    let utf16: Vec<u16> = title.encode_utf16().collect();
    let n = utf16.len().min((max_count - 1) as usize);
    unsafe {
        ptr::copy_nonoverlapping(utf16.as_ptr(), buf, n);
        *buf.add(n) = 0;
    }
    n as i32
}

pub(super) unsafe extern "win64" fn get_window_text_a(hwnd: usize, buf: *mut c_char, max_count: i32) -> i32 {
    if buf.is_null() || max_count <= 0 {
        return 0;
    }
    let title = WSI
        .lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd).map(|r| r.title.clone()))
        .unwrap_or_default();
    let bytes = title.as_bytes();
    let n = bytes.len().min((max_count - 1) as usize);
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr().cast(), buf, n);
        *buf.add(n) = 0;
    }
    n as i32
}

pub(super) unsafe extern "win64" fn get_window_text_length_w(hwnd: usize) -> i32 {
    WSI.lock()
        .ok()
        .and_then(|st| {
            st.windows
                .get(&hwnd)
                .map(|r| r.title.encode_utf16().count() as i32)
        })
        .unwrap_or(0)
}

pub(super) unsafe extern "win64" fn get_window_long_ptr_w(hwnd: usize, index: i32) -> isize {
    let Ok(st) = WSI.lock() else { return 0 };
    let Some(rec) = st.windows.get(&hwnd) else {
        return 0;
    };
    match index {
        -4 => rec.wndproc.map_or(0, |f| f as usize as isize),
        -16 => rec.style as isize,
        -20 => rec.ex_style as isize,
        -21 => rec.user_data,
        _ => 0,
    }
}

pub(super) unsafe extern "win64" fn set_window_long_ptr_w(hwnd: usize, index: i32, new_val: isize) -> isize {
    let Ok(mut st) = WSI.lock() else { return 0 };
    let Some(rec) = st.windows.get_mut(&hwnd) else {
        return 0;
    };
    match index {
        -4 => {
            let prev = rec.wndproc.map_or(0, |f| f as usize as isize);
            rec.wndproc = if new_val == 0 {
                None
            } else {
                Some(unsafe { std::mem::transmute::<usize, WndProc>(new_val as usize) })
            };
            prev
        }
        -16 => {
            let prev = rec.style as isize;
            rec.style = new_val as u32;
            prev
        }
        -20 => {
            let prev = rec.ex_style as isize;
            rec.ex_style = new_val as u32;
            prev
        }
        -21 => {
            let prev = rec.user_data;
            rec.user_data = new_val;
            prev
        }
        _ => 0,
    }
}

pub(super) unsafe extern "win64" fn get_window_long_w(hwnd: usize, index: i32) -> i32 {
    unsafe { get_window_long_ptr_w(hwnd, index) as i32 }
}

pub(super) unsafe extern "win64" fn set_window_long_w(hwnd: usize, index: i32, new_val: i32) -> i32 {
    unsafe { set_window_long_ptr_w(hwnd, index, new_val as isize) as i32 }
}

pub(super) unsafe extern "win64" fn get_prop_w(hwnd: usize, name: *const u16) -> usize {
    let key = read_wstr(name);
    WSI.lock()
        .ok()
        .and_then(|st| st.windows.get(&hwnd)?.props.get(&key).copied())
        .unwrap_or(0)
}

pub(super) unsafe extern "win64" fn set_prop_w(hwnd: usize, name: *const u16, data: usize) -> i32 {
    let key = read_wstr(name);
    if let Ok(mut st) = WSI.lock() {
        if let Some(rec) = st.windows.get_mut(&hwnd) {
            rec.props.insert(key, data);
            return 1;
        }
    }
    0
}

pub(super) unsafe extern "win64" fn remove_prop_w(hwnd: usize, name: *const u16) -> usize {
    let key = read_wstr(name);
    WSI.lock()
        .ok()
        .and_then(|mut st| st.windows.get_mut(&hwnd)?.props.remove(&key))
        .unwrap_or(0)
}

pub(super) unsafe extern "win64" fn call_window_proc_w(
    prev_wnd_func: Option<WndProc>,
    hwnd: usize,
    msg: u32,
    wparam: usize,
    lparam: isize,
) -> isize {
    if let Some(f) = prev_wnd_func {
        unsafe { f(hwnd, msg, wparam, lparam) }
    } else {
        0
    }
}
