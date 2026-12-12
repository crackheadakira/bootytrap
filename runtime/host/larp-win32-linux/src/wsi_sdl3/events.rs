use super::*;

pub(super) fn read_cstr(ptr: *const c_char) -> String {
    if ptr.is_null() || (ptr as usize) < 0x10000 {
        return format!("#{}", ptr as usize);
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

pub(super) fn read_wstr(ptr: *const u16) -> String {
    if ptr.is_null() || (ptr as usize) < 0x10000 {
        return format!("#{}", ptr as usize);
    }
    let mut len = 0usize;
    while unsafe { *ptr.add(len) } != 0 {
        len += 1;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    String::from_utf16_lossy(slice)
}

pub(super) fn sdl_scancode_to_vk(scancode: u32) -> u8 {
    match scancode {
        4..=29 => b'A' + (scancode - 4) as u8,
        30..=38 => b'1' + (scancode - 30) as u8,
        39 => b'0',
        40 => 0x0D,
        41 => 0x1B,
        42 => 0x08,
        43 => 0x09,
        44 => 0x20,
        58..=69 => 0x70 + (scancode - 58) as u8,
        79 => 0x27,
        80 => 0x25,
        81 => 0x28,
        82 => 0x26,
        224 => 0xA2,
        225 => 0xA0,
        226 => 0xA4,
        228 => 0xA3,
        229 => 0xA1,
        230 => 0xA5,
        _ => 0,
    }
}

pub(super) fn vk_to_sdl_scancode(vk: u32) -> u32 {
    match vk {
        0x41..=0x5A => 4 + (vk - 0x41),
        0x31..=0x39 => 30 + (vk - 0x31),
        0x30 => 39,
        0x0D => 40,
        0x1B => 41,
        0x08 => 42,
        0x09 => 43,
        0x20 => 44,
        0x70..=0x7B => 58 + (vk - 0x70),
        0x27 => 79,
        0x25 => 80,
        0x28 => 81,
        0x26 => 82,
        0x10 | 0xA0 => 225,
        0xA1 => 229,
        0x11 | 0xA2 => 224,
        0xA3 => 228,
        0x12 | 0xA4 => 226,
        0xA5 => 230,
        _ => 0,
    }
}

pub fn pump_events() {
    let _ = ensure_wsi_actor();
}

fn win32_mouse_wparam(sdl_buttons: u32) -> usize {
    let mut flags = 0usize;
    if (sdl_buttons & (1 << 0)) != 0 {
        flags |= 0x0001;
    }
    if (sdl_buttons & (1 << 2)) != 0 {
        flags |= 0x0002;
    }
    if (sdl_buttons & (1 << 1)) != 0 {
        flags |= 0x0010;
    }
    if (sdl_buttons & (1 << 3)) != 0 {
        flags |= 0x0020;
    }
    if (sdl_buttons & (1 << 4)) != 0 {
        flags |= 0x0040;
    }
    flags
}

pub(super) fn pump_sdl_events_on_actor(api: &Sdl3Api) {
    let mut ev = SdlEvent { padding: [0; 128] };
    while unsafe { (api.poll_event)(&mut ev) } {
        let kind = unsafe { ev.r#type };
        match kind {
            SDL_EVENT_QUIT => {
                let mut exit_host = false;
                if let Ok(mut st) = WSI.lock() {
                    let hwnd = st.active_hwnd;
                    exit_host = st.windows.get(&hwnd).is_some_and(|w| w.wndproc.is_none());
                    st.quit_posted = true;
                    st.push_msg(Msg {
                        hwnd,
                        message: WM_QUIT,
                        ..Default::default()
                    });
                }
                if exit_host {
                    std::process::exit(0);
                }
            }
            SDL_EVENT_WINDOW_CLOSE_REQUESTED => {
                let wev = unsafe { ev.window };
                let mut exit_host = false;
                if let Ok(mut st) = WSI.lock() {
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&wev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    exit_host = st.windows.get(&hwnd).is_some_and(|w| w.wndproc.is_none());
                    st.push_msg(Msg {
                        hwnd,
                        message: WM_CLOSE,
                        ..Default::default()
                    });
                }
                if exit_host {
                    std::process::exit(0);
                }
            }
            SDL_EVENT_WINDOW_RESIZED | SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED => {
                let wev = unsafe { ev.window };
                if let Ok(mut st) = WSI.lock() {
                    if let Some(&hwnd) = st.sdl_to_hwnd.get(&wev.window_id) {
                        if let Some(rec) = st.windows.get_mut(&hwnd) {
                            rec.width = wev.data1.max(1);
                            rec.height = wev.data2.max(1);
                        }
                        let lparam =
                            ((wev.data2 as usize & 0xFFFF) << 16) | (wev.data1 as usize & 0xFFFF);
                        st.push_msg(Msg {
                            hwnd,
                            message: WM_SIZE,
                            lparam: lparam as isize,
                            ..Default::default()
                        });
                    }
                }
            }
            SDL_EVENT_WINDOW_FOCUS_GAINED => {
                let wev = unsafe { ev.window };
                if let Ok(mut st) = WSI.lock() {
                    if let Some(&hwnd) = st.sdl_to_hwnd.get(&wev.window_id) {
                        st.active_hwnd = hwnd;
                        st.push_msg(Msg {
                            hwnd,
                            message: WM_SETFOCUS,
                            ..Default::default()
                        });
                    }
                }
            }
            SDL_EVENT_WINDOW_FOCUS_LOST => {
                let wev = unsafe { ev.window };
                if let Ok(mut st) = WSI.lock() {
                    st.focus_lost = true;
                    if let Some(&hwnd) = st.sdl_to_hwnd.get(&wev.window_id) {
                        st.push_msg(Msg {
                            hwnd,
                            message: WM_KILLFOCUS,
                            ..Default::default()
                        });
                    }
                }
            }
            SDL_EVENT_KEY_DOWN | SDL_EVENT_KEY_UP => {
                let kev = unsafe { ev.key };
                let down = kind == SDL_EVENT_KEY_DOWN;
                let vk = sdl_scancode_to_vk(kev.scancode);
                if vk != 0 {
                    KEY_STATE[vk as usize].store(down, Ordering::Relaxed);
                    if vk == 0xA0 || vk == 0xA1 {
                        KEY_STATE[0x10].store(down, Ordering::Relaxed);
                    } else if vk == 0xA2 || vk == 0xA3 {
                        KEY_STATE[0x11].store(down, Ordering::Relaxed);
                    } else if vk == 0xA4 || vk == 0xA5 {
                        KEY_STATE[0x12].store(down, Ordering::Relaxed);
                    }
                    if down && vk == 0x79 {
                        if let Ok(mut st) = WSI.lock() {
                            st.f10_pressed = true;
                        }
                    }
                    if down
                        && (vk == 0x7A
                            || (vk == 0x0D && KEY_STATE[0x12].load(Ordering::Relaxed)))
                    {
                        let hwnd = WSI.lock().ok().and_then(|st| {
                            st.sdl_to_hwnd
                                .get(&kev.window_id)
                                .copied()
                                .or(Some(st.active_hwnd))
                        });
                        if let Some(hwnd) = hwnd {
                            let _ = toggle_fullscreen_on_actor(api, hwnd);
                        }
                    }
                }
                if let Ok(mut st) = WSI.lock() {
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&kev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    st.push_msg(Msg {
                        hwnd,
                        message: if down { WM_KEYDOWN } else { WM_KEYUP },
                        wparam: vk as usize,
                        ..Default::default()
                    });
                }
            }
            SDL_EVENT_MOUSE_MOTION => {
                let mev = unsafe { ev.motion };
                if let Ok(mut st) = WSI.lock() {
                    st.mouse_x = mev.x;
                    st.mouse_y = mev.y;
                    st.mouse_dx += mev.xrel;
                    st.mouse_dy += mev.yrel;
                    st.mouse_buttons = mev.state;
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&mev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    let lparam = (((mev.y as i32 as usize) & 0xFFFF) << 16)
                        | ((mev.x as i32 as usize) & 0xFFFF);
                    st.push_msg(Msg {
                        hwnd,
                        message: WM_MOUSEMOVE,
                        lparam: lparam as isize,
                        pt: Point {
                            x: mev.x as i32,
                            y: mev.y as i32,
                        },
                        ..Default::default()
                    });
                }
            }
            SDL_EVENT_MOUSE_BUTTON_DOWN | SDL_EVENT_MOUSE_BUTTON_UP => {
                let bev = unsafe { ev.button };
                let down = kind == SDL_EVENT_MOUSE_BUTTON_DOWN;
                let (vk, msg_id, xbtn_hi) = match bev.button {
                    1 => (0x01u8, if down { WM_LBUTTONDOWN } else { WM_LBUTTONUP }, 0usize),
                    2 => (0x04u8, if down { WM_MBUTTONDOWN } else { WM_MBUTTONUP }, 0usize),
                    3 => (0x02u8, if down { WM_RBUTTONDOWN } else { WM_RBUTTONUP }, 0usize),
                    4 => (0x05u8, if down { WM_XBUTTONDOWN } else { WM_XBUTTONUP }, 1usize << 16),
                    5 => (0x06u8, if down { WM_XBUTTONDOWN } else { WM_XBUTTONUP }, 2usize << 16),
                    _ => (0, 0, 0),
                };
                if vk != 0 {
                    KEY_STATE[vk as usize].store(down, Ordering::Relaxed);
                }
                if let Ok(mut st) = WSI.lock() {
                    let bit = 1u32 << bev.button.saturating_sub(1);
                    if down {
                        st.mouse_buttons |= bit;
                    } else {
                        st.mouse_buttons &= !bit;
                    }
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&bev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    if down && bev.button == 1 && hwnd != 0 {
                        st.click_capture_hwnd = hwnd;
                    }
                    if msg_id != 0 {
                        let lparam = (((bev.y as i32 as usize) & 0xFFFF) << 16)
                            | ((bev.x as i32 as usize) & 0xFFFF);
                        let wparam = xbtn_hi | win32_mouse_wparam(st.mouse_buttons);
                        st.push_msg(Msg {
                            hwnd,
                            message: msg_id,
                            wparam,
                            lparam: lparam as isize,
                            pt: Point {
                                x: bev.x as i32,
                                y: bev.y as i32,
                            },
                            ..Default::default()
                        });
                    }
                }
            }
            SDL_EVENT_MOUSE_WHEEL => {
                let wev = unsafe { ev.wheel };
                if let Ok(mut st) = WSI.lock() {
                    st.mouse_wheel += wev.y;
                    let hwnd = st
                        .sdl_to_hwnd
                        .get(&wev.window_id)
                        .copied()
                        .unwrap_or(st.active_hwnd);
                    let delta = (wev.y * 120.0).round().clamp(i16::MIN as f32, i16::MAX as f32)
                        as i16 as u16;
                    let wparam = ((delta as usize) << 16) | win32_mouse_wparam(st.mouse_buttons);
                    let lparam = (((wev.mouse_y as i32 as usize) & 0xFFFF) << 16)
                        | ((wev.mouse_x as i32 as usize) & 0xFFFF);
                    st.push_msg(Msg {
                        hwnd,
                        message: WM_MOUSEWHEEL,
                        wparam,
                        lparam: lparam as isize,
                        pt: Point {
                            x: wev.mouse_x as i32,
                            y: wev.mouse_y as i32,
                        },
                        ..Default::default()
                    });
                }
            }
            _ => {}
        }
    }
}
