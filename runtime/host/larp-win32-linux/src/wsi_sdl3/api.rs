use super::*;

pub fn window_sdl_ptr(hwnd: usize) -> Option<*mut c_void> {
    let st = WSI.lock().ok()?;
    let ptr = st.windows.get(&hwnd)?.sdl_window;
    if ptr == 0 {
        None
    } else {
        Some(ptr as *mut c_void)
    }
}

pub fn sdl_window_for_hwnd(hwnd: usize) -> Option<*mut c_void> {
    window_sdl_ptr(hwnd)
}

pub fn sdl_vulkan_get_instance_extensions() -> Vec<String> {
    let Some(actor) = ensure_wsi_actor() else {
        return Vec::new();
    };
    let (tx, rx) = mpsc::sync_channel(1);
    if actor
        .tx
        .send(WsiCmd::GetVulkanExtensions { reply: tx })
        .is_err()
    {
        return Vec::new();
    }
    rx.recv().unwrap_or_default()
}

pub fn sdl_vulkan_create_surface(
    hwnd: usize,
    vk_instance: *mut c_void,
    allocator: *const c_void,
    out_surface: *mut u64,
) -> bool {
    let Some(actor) = ensure_wsi_actor() else {
        return false;
    };
    let Some(win) = window_sdl_ptr(hwnd) else {
        return false;
    };
    if out_surface.is_null() {
        return false;
    }
    let (tx, rx) = mpsc::sync_channel(1);
    if actor
        .tx
        .send(WsiCmd::CreateVulkanSurface {
            sdl_window: win as usize,
            vk_instance: vk_instance as usize,
            allocator: allocator as usize,
            reply: tx,
        })
        .is_err()
    {
        return false;
    }
    if let Ok(Some(surface)) = rx.recv() {
        unsafe { *out_surface = surface };
        true
    } else {
        false
    }
}

pub fn create_vulkan_surface(hwnd: usize, vk_instance: u64) -> Option<u64> {
    let mut surface = 0u64;
    if sdl_vulkan_create_surface(hwnd, vk_instance as *mut c_void, ptr::null(), &mut surface) {
        Some(surface)
    } else {
        None
    }
}

pub fn set_relative_mouse_mode(hwnd: usize, enabled: bool) -> bool {
    let Some(actor) = ensure_wsi_actor() else {
        return false;
    };
    let target_hwnd = if hwnd != 0 {
        hwnd
    } else {
        WSI.lock().ok().map(|st| st.active_hwnd).unwrap_or(0)
    };
    let Some(win) = window_sdl_ptr(target_hwnd) else {
        return false;
    };
    let (tx, rx) = mpsc::sync_channel(1);
    if actor
        .tx
        .send(WsiCmd::SetRelativeMouse {
            sdl_window: win as usize,
            enabled,
            reply: tx,
        })
        .is_err()
    {
        return false;
    }
    rx.recv().unwrap_or(false)
}

pub fn gamepad_snapshot() -> Option<GamepadSnapshot> {
    None
}

pub fn take_mouse_events() -> (usize, usize, bool, bool, f32) {
    if let Ok(mut st) = WSI.lock() {
        let clicked = std::mem::take(&mut st.click_capture_hwnd);
        let focus_lost = std::mem::take(&mut st.focus_lost);
        let f10 = std::mem::take(&mut st.f10_pressed);
        let wheel = std::mem::take(&mut st.mouse_wheel);
        (clicked, st.active_hwnd, focus_lost, f10, wheel)
    } else {
        (0, 0, false, false, 0.0)
    }
}

pub fn mouse_snapshot() -> (f32, f32, f32, f32, u32) {
    if let Ok(mut st) = WSI.lock() {
        let res = (
            st.mouse_x,
            st.mouse_y,
            st.mouse_dx,
            st.mouse_dy,
            st.mouse_buttons,
        );
        st.mouse_dx = 0.0;
        st.mouse_dy = 0.0;
        res
    } else {
        (0.0, 0.0, 0.0, 0.0, 0)
    }
}
