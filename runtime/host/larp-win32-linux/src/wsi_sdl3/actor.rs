use super::*;

pub(super) fn load_sdl3() -> Option<&'static Sdl3Api> {
    SDL3.get_or_init(|| unsafe {
        let candidates = [
            c"libSDL3.so.0",
            c"/usr/lib/libSDL3.so.0",
            c"libSDL3.so",
            c"/usr/lib/libSDL3.so",
        ];
        let mut handle = ptr::null_mut();
        for name in candidates {
            handle = libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if !handle.is_null() {
                break;
            }
        }
        if handle.is_null() {
            return None;
        }
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let p = libc::dlsym(handle, concat!($name, "\0").as_ptr().cast());
                if p.is_null() {
                    return None;
                }
                std::mem::transmute::<*mut c_void, $ty>(p)
            }};
        }
        Some(Sdl3Api {
            set_hint: sym!(
                "SDL_SetHint",
                unsafe extern "C" fn(*const c_char, *const c_char) -> bool
            ),
            init: sym!("SDL_InitSubSystem", unsafe extern "C" fn(u32) -> bool),
            create_window: sym!(
                "SDL_CreateWindow",
                unsafe extern "C" fn(*const c_char, c_int, c_int, u64) -> *mut c_void
            ),
            destroy_window: sym!("SDL_DestroyWindow", unsafe extern "C" fn(*mut c_void)),
            get_window_id: sym!("SDL_GetWindowID", unsafe extern "C" fn(*mut c_void) -> u32),
            set_window_size: sym!(
                "SDL_SetWindowSize",
                unsafe extern "C" fn(*mut c_void, c_int, c_int) -> bool
            ),
            set_window_position: sym!(
                "SDL_SetWindowPosition",
                unsafe extern "C" fn(*mut c_void, c_int, c_int) -> bool
            ),
            set_window_title: sym!(
                "SDL_SetWindowTitle",
                unsafe extern "C" fn(*mut c_void, *const c_char) -> bool
            ),
            show_window: sym!("SDL_ShowWindow", unsafe extern "C" fn(*mut c_void) -> bool),
            hide_window: sym!("SDL_HideWindow", unsafe extern "C" fn(*mut c_void) -> bool),
            set_window_fullscreen: sym!(
                "SDL_SetWindowFullscreen",
                unsafe extern "C" fn(*mut c_void, bool) -> bool
            ),
            poll_event: sym!("SDL_PollEvent", unsafe extern "C" fn(*mut SdlEvent) -> bool),
            vulkan_get_instance_extensions: sym!(
                "SDL_Vulkan_GetInstanceExtensions",
                unsafe extern "C" fn(*mut u32) -> *const *const c_char
            ),
            vulkan_create_surface: sym!(
                "SDL_Vulkan_CreateSurface",
                unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, *mut u64) -> bool
            ),
            show_cursor: sym!("SDL_ShowCursor", unsafe extern "C" fn() -> bool),
            hide_cursor: sym!("SDL_HideCursor", unsafe extern "C" fn() -> bool),
            set_window_relative_mouse_mode: sym!(
                "SDL_SetWindowRelativeMouseMode",
                unsafe extern "C" fn(*mut c_void, bool) -> bool
            ),
            set_joystick_events_enabled: {
                let p = libc::dlsym(handle, c"SDL_SetJoystickEventsEnabled".as_ptr());
                (!p.is_null()).then(|| std::mem::transmute(p))
            },
            set_gamepad_events_enabled: {
                let p = libc::dlsym(handle, c"SDL_SetGamepadEventsEnabled".as_ptr());
                (!p.is_null()).then(|| std::mem::transmute(p))
            },
        })
    })
    .as_ref()
}

fn current_tid() -> u64 {
    unsafe { libc::syscall(libc::SYS_gettid) as u64 }
}

pub(super) fn is_wsi_actor_thread() -> bool {
    let tid = WSI_ACTOR_TID.load(Ordering::Acquire);
    tid != 0 && tid == current_tid()
}

pub(super) fn ensure_wsi_actor() -> Option<&'static WsiActor> {
    WSI_ACTOR
        .get_or_init(|| {
            let has_display = std::env::var_os("WAYLAND_DISPLAY").is_some()
                || std::env::var_os("WAYLAND_SOCKET").is_some()
                || std::env::var_os("DISPLAY").is_some();
            if !has_display {
                return None;
            }
            let api = load_sdl3()?;
            let (tx, rx) = mpsc::channel::<WsiCmd>();
            let (ready_tx, ready_rx) = mpsc::sync_channel::<bool>(1);
            std::thread::Builder::new()
                .name("wsi-sdl3".to_owned())
                .spawn(move || {
                    unsafe {
                        (api.set_hint)(c"SDL_NO_SIGNAL_HANDLERS".as_ptr(), c"1".as_ptr());
                        if let Some(f) = api.set_joystick_events_enabled {
                            f(false);
                        }
                        if let Some(f) = api.set_gamepad_events_enabled {
                            f(false);
                        }
                        if !(api.init)(SDL_INIT_VIDEO | SDL_INIT_EVENTS) {
                            let _ = ready_tx.send(false);
                            return;
                        }
                    }
                    WSI_ACTOR_TID.store(current_tid(), Ordering::Release);
                    let _ = ready_tx.send(true);
                    wsi_actor_loop(api, rx);
                })
                .ok()?;
            ready_rx.recv().ok().filter(|&ok| ok).map(|_| WsiActor { tx })
        })
        .as_ref()
}

fn wsi_actor_loop(api: &'static Sdl3Api, rx: mpsc::Receiver<WsiCmd>) {
    loop {
        match rx.recv_timeout(Duration::from_millis(4)) {
            Ok(cmd) => {
                handle_wsi_cmd(api, cmd);
                while let Ok(next) = rx.try_recv() {
                    handle_wsi_cmd(api, next);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        pump_sdl_events_on_actor(api);
    }
}

fn handle_wsi_cmd(api: &Sdl3Api, cmd: WsiCmd) {
    match cmd {
        WsiCmd::CreateWindow {
            title,
            width,
            height,
            reply,
        } => {
            let c_title =
                CString::new(title.as_str()).unwrap_or_else(|_| CString::new("LARP").unwrap());
            let ptr = unsafe {
                (api.create_window)(
                    c_title.as_ptr(),
                    width as c_int,
                    height as c_int,
                    SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE,
                )
            };
            let res = if ptr.is_null() {
                (0, 0)
            } else {
                (ptr as usize, unsafe { (api.get_window_id)(ptr) })
            };
            let _ = reply.send(res);
        }
        WsiCmd::DestroyWindow { sdl_window } => {
            if sdl_window != 0 {
                unsafe { (api.destroy_window)(sdl_window as *mut c_void) };
            }
        }
        WsiCmd::CreateVulkanSurface {
            sdl_window,
            vk_instance,
            allocator,
            reply,
        } => {
            let mut surface = 0u64;
            let ok = unsafe {
                (api.vulkan_create_surface)(
                    sdl_window as *mut c_void,
                    vk_instance as *mut c_void,
                    allocator as *const c_void,
                    &mut surface,
                )
            };
            let _ = reply.send(ok.then_some(surface));
        }
        WsiCmd::GetVulkanExtensions { reply } => {
            let mut count: u32 = 0;
            let ptrs = unsafe { (api.vulkan_get_instance_extensions)(&mut count) };
            let mut out = Vec::new();
            if !ptrs.is_null() && count > 0 {
                out.reserve(count as usize);
                for i in 0..count as usize {
                    let s = unsafe { *ptrs.add(i) };
                    if !s.is_null()
                        && let Ok(name) = unsafe { CStr::from_ptr(s) }.to_str()
                    {
                        out.push(name.to_owned());
                    }
                }
            }
            let _ = reply.send(out);
        }
        WsiCmd::ShowWindow { sdl_window, show } => {
            if sdl_window != 0 {
                if show {
                    unsafe { (api.show_window)(sdl_window as *mut c_void) };
                } else {
                    unsafe { (api.hide_window)(sdl_window as *mut c_void) };
                }
            }
        }
        WsiCmd::SetWindowPos {
            sdl_window,
            pos,
            size,
        } => {
            if sdl_window != 0 {
                if let Some((x, y)) = pos {
                    unsafe { (api.set_window_position)(sdl_window as *mut c_void, x, y) };
                }
                if let Some((w, h)) = size {
                    unsafe { (api.set_window_size)(sdl_window as *mut c_void, w, h) };
                }
            }
        }
        WsiCmd::SetWindowTitle { sdl_window, title } => {
            if sdl_window != 0
                && let Ok(c) = CString::new(title)
            {
                unsafe { (api.set_window_title)(sdl_window as *mut c_void, c.as_ptr()) };
            }
        }
        WsiCmd::SetFullscreen {
            sdl_window,
            fullscreen,
            reply,
        } => {
            let ok = sdl_window != 0
                && unsafe { (api.set_window_fullscreen)(sdl_window as *mut c_void, fullscreen) };
            let _ = reply.send(ok);
        }
        WsiCmd::SetRelativeMouse {
            sdl_window,
            enabled,
            reply,
        } => {
            let ok = sdl_window != 0
                && unsafe {
                    (api.set_window_relative_mouse_mode)(sdl_window as *mut c_void, enabled)
                };
            let _ = reply.send(ok);
        }
        WsiCmd::ShowCursor { show } => {
            if show {
                unsafe { (api.show_cursor)() };
            } else {
                unsafe { (api.hide_cursor)() };
            }
        }
    }
}
