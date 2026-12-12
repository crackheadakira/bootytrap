use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{LazyLock, Mutex, OnceLock};
use std::time::Duration;

mod actor;
mod api;
mod events;
mod messages;
mod system;
mod windows;

pub use api::*;
pub use events::*;
pub use system::*;
use actor::*;
use messages::*;
use windows::*;

const SDL_INIT_VIDEO: u32 = 0x0000_0020;
const SDL_INIT_EVENTS: u32 = 0x0000_4000;
const MAX_MSG_QUEUE: usize = 4096;

#[allow(dead_code)]
const SDL_WINDOW_FULLSCREEN: u64 = 0x0000_0000_0000_0001;
const SDL_WINDOW_RESIZABLE: u64 = 0x0000_0000_0000_0020;
const SDL_WINDOW_VULKAN: u64 = 0x0000_0000_1000_0000;

const SDL_EVENT_QUIT: u32 = 0x100;
const SDL_EVENT_WINDOW_RESIZED: u32 = 0x206;
const SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED: u32 = 0x207;
const SDL_EVENT_WINDOW_FOCUS_GAINED: u32 = 0x20E;
const SDL_EVENT_WINDOW_FOCUS_LOST: u32 = 0x20F;
const SDL_EVENT_WINDOW_CLOSE_REQUESTED: u32 = 0x210;
const SDL_EVENT_KEY_DOWN: u32 = 0x300;
const SDL_EVENT_KEY_UP: u32 = 0x301;
const SDL_EVENT_MOUSE_MOTION: u32 = 0x400;
const SDL_EVENT_MOUSE_BUTTON_DOWN: u32 = 0x401;
const SDL_EVENT_MOUSE_BUTTON_UP: u32 = 0x402;
const SDL_EVENT_MOUSE_WHEEL: u32 = 0x403;

const WM_SIZE: u32 = 0x0005;
const WM_SETFOCUS: u32 = 0x0007;
const WM_KILLFOCUS: u32 = 0x0008;
const WM_CLOSE: u32 = 0x0010;
const WM_QUIT: u32 = 0x0012;
const WM_KEYDOWN: u32 = 0x0100;
const WM_KEYUP: u32 = 0x0101;
const WM_MOUSEMOVE: u32 = 0x0200;
const WM_LBUTTONDOWN: u32 = 0x0201;
const WM_LBUTTONUP: u32 = 0x0202;
const WM_RBUTTONDOWN: u32 = 0x0204;
const WM_RBUTTONUP: u32 = 0x0205;
const WM_MBUTTONDOWN: u32 = 0x0207;
const WM_MBUTTONUP: u32 = 0x0208;
const WM_MOUSEWHEEL: u32 = 0x020A;
const WM_XBUTTONDOWN: u32 = 0x020B;
const WM_XBUTTONUP: u32 = 0x020C;

const PM_REMOVE: u32 = 0x0001;
const SW_HIDE: i32 = 0;
const CW_USEDEFAULT: i32 = i32::MIN;

type WndProc = unsafe extern "win64" fn(usize, u32, usize, isize) -> isize;

#[repr(C)]
union SdlEvent {
    r#type: u32,
    window: SdlWindowEvent,
    key: SdlKeyboardEvent,
    motion: SdlMouseMotionEvent,
    button: SdlMouseButtonEvent,
    wheel: SdlMouseWheelEvent,
    gdevice: SdlGamepadDeviceEvent,
    padding: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlWindowEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    data1: i32,
    data2: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlKeyboardEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    which: u32,
    scancode: u32,
    key: u32,
    r#mod: u16,
    raw: u16,
    down: bool,
    repeat: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlMouseMotionEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    which: u32,
    state: u32,
    x: f32,
    y: f32,
    xrel: f32,
    yrel: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlMouseButtonEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    which: u32,
    button: u8,
    down: bool,
    clicks: u8,
    padding: u8,
    x: f32,
    y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlMouseWheelEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    window_id: u32,
    which: u32,
    x: f32,
    y: f32,
    direction: u32,
    mouse_x: f32,
    mouse_y: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SdlGamepadDeviceEvent {
    r#type: u32,
    reserved: u32,
    timestamp: u64,
    which: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Rect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Msg {
    pub hwnd: usize,
    pub message: u32,
    pub _pad: u32,
    pub wparam: usize,
    pub lparam: isize,
    pub time: u32,
    pub pt: Point,
    pub _pad2: u32,
}

#[repr(C)]
struct WndClassExA {
    cb_size: u32,
    style: u32,
    lpfn_wnd_proc: Option<WndProc>,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: usize,
    h_icon: usize,
    h_cursor: usize,
    hbr_background: usize,
    lpsz_menu_name: *const c_char,
    lpsz_class_name: *const c_char,
    h_icon_sm: usize,
}

#[repr(C)]
struct WndClassExW {
    cb_size: u32,
    style: u32,
    lpfn_wnd_proc: Option<WndProc>,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: usize,
    h_icon: usize,
    h_cursor: usize,
    hbr_background: usize,
    lpsz_menu_name: *const u16,
    lpsz_class_name: *const u16,
    h_icon_sm: usize,
}

#[repr(C)]
struct MonitorInfo {
    cb_size: u32,
    rc_monitor: Rect,
    rc_work: Rect,
    dw_flags: u32,
}

#[derive(Clone, Copy, Default)]
pub struct GamepadSnapshot {
    pub axes: [i16; 6],
    pub buttons: u32,
}

struct Sdl3Api {
    set_hint: unsafe extern "C" fn(*const c_char, *const c_char) -> bool,
    init: unsafe extern "C" fn(u32) -> bool,
    create_window: unsafe extern "C" fn(*const c_char, c_int, c_int, u64) -> *mut c_void,
    destroy_window: unsafe extern "C" fn(*mut c_void),
    get_window_id: unsafe extern "C" fn(*mut c_void) -> u32,
    set_window_size: unsafe extern "C" fn(*mut c_void, c_int, c_int) -> bool,
    set_window_position: unsafe extern "C" fn(*mut c_void, c_int, c_int) -> bool,
    set_window_title: unsafe extern "C" fn(*mut c_void, *const c_char) -> bool,
    show_window: unsafe extern "C" fn(*mut c_void) -> bool,
    hide_window: unsafe extern "C" fn(*mut c_void) -> bool,
    set_window_fullscreen: unsafe extern "C" fn(*mut c_void, bool) -> bool,
    poll_event: unsafe extern "C" fn(*mut SdlEvent) -> bool,
    vulkan_get_instance_extensions: unsafe extern "C" fn(*mut u32) -> *const *const c_char,
    vulkan_create_surface:
        unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, *mut u64) -> bool,
    show_cursor: unsafe extern "C" fn() -> bool,
    hide_cursor: unsafe extern "C" fn() -> bool,
    set_window_relative_mouse_mode: unsafe extern "C" fn(*mut c_void, bool) -> bool,
    set_joystick_events_enabled: Option<unsafe extern "C" fn(bool)>,
    set_gamepad_events_enabled: Option<unsafe extern "C" fn(bool)>,
}

unsafe impl Send for Sdl3Api {}
unsafe impl Sync for Sdl3Api {}

enum WsiCmd {
    CreateWindow {
        title: String,
        width: i32,
        height: i32,
        reply: SyncSender<(usize, u32)>,
    },
    DestroyWindow {
        sdl_window: usize,
    },
    CreateVulkanSurface {
        sdl_window: usize,
        vk_instance: usize,
        allocator: usize,
        reply: SyncSender<Option<u64>>,
    },
    GetVulkanExtensions {
        reply: SyncSender<Vec<String>>,
    },
    ShowWindow {
        sdl_window: usize,
        show: bool,
    },
    SetWindowPos {
        sdl_window: usize,
        pos: Option<(i32, i32)>,
        size: Option<(i32, i32)>,
    },
    SetWindowTitle {
        sdl_window: usize,
        title: String,
    },
    SetFullscreen {
        sdl_window: usize,
        fullscreen: bool,
        reply: SyncSender<bool>,
    },
    SetRelativeMouse {
        sdl_window: usize,
        enabled: bool,
        reply: SyncSender<bool>,
    },
    ShowCursor {
        show: bool,
    },
}

struct WsiActor {
    tx: Sender<WsiCmd>,
}

static SDL3: OnceLock<Option<Sdl3Api>> = OnceLock::new();
static WSI_ACTOR: OnceLock<Option<WsiActor>> = OnceLock::new();
static WSI_ACTOR_TID: AtomicU64 = AtomicU64::new(0);

struct WindowRecord {
    sdl_window: usize,
    sdl_id: u32,
    wndproc: Option<WndProc>,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    style: u32,
    ex_style: u32,
    user_data: isize,
    visible: bool,
    fullscreen: bool,
    title: String,
    props: HashMap<String, usize>,
}

struct WsiState {
    classes: HashMap<String, Option<WndProc>>,
    windows: HashMap<usize, WindowRecord>,
    sdl_to_hwnd: HashMap<u32, usize>,
    messages: VecDeque<Msg>,
    active_hwnd: usize,
    mouse_x: f32,
    mouse_y: f32,
    mouse_dx: f32,
    mouse_dy: f32,
    mouse_wheel: f32,
    mouse_buttons: u32,
    click_capture_hwnd: usize,
    focus_lost: bool,
    f10_pressed: bool,
    quit_posted: bool,
    quit_code: i32,
}

impl WsiState {
    fn push_msg(&mut self, msg: Msg) {
        if msg.message == WM_MOUSEMOVE
            && let Some(back) = self.messages.back_mut()
            && back.message == WM_MOUSEMOVE
            && back.hwnd == msg.hwnd
        {
            *back = msg;
            return;
        }
        if self.messages.len() >= MAX_MSG_QUEUE {
            self.messages.pop_front();
        }
        self.messages.push_back(msg);
    }
}

static WSI: LazyLock<Mutex<WsiState>> = LazyLock::new(|| {
    Mutex::new(WsiState {
        classes: HashMap::new(),
        windows: HashMap::new(),
        sdl_to_hwnd: HashMap::new(),
        messages: VecDeque::new(),
        active_hwnd: 0,
        mouse_x: 0.0,
        mouse_y: 0.0,
        mouse_dx: 0.0,
        mouse_dy: 0.0,
        mouse_wheel: 0.0,
        mouse_buttons: 0,
        click_capture_hwnd: 0,
        focus_lost: false,
        f10_pressed: false,
        quit_posted: false,
        quit_code: 0,
    })
});

static NEXT_HWND: AtomicUsize = AtomicUsize::new(0x0001_0000);
static NEXT_ATOM: AtomicU32 = AtomicU32::new(0xC000);
static CURSOR_SHOW_COUNT: AtomicI32 = AtomicI32::new(0);
static KEY_STATE: [AtomicBool; 256] = [const { AtomicBool::new(false) }; 256];

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "RegisterClassExA" | "RegisterClassA" => register_class_ex_a as *const () as usize,
        "RegisterClassExW" | "RegisterClassW" => register_class_ex_w as *const () as usize,
        "UnregisterClassA" => unregister_class_a as *const () as usize,
        "UnregisterClassW" => unregister_class_w as *const () as usize,
        "CreateWindowExA" => create_window_ex_a as *const () as usize,
        "CreateWindowExW" => create_window_ex_w as *const () as usize,
        "DestroyWindow" => destroy_window as *const () as usize,
        "ShowWindow" => show_window as *const () as usize,
        "UpdateWindow" => update_window as *const () as usize,
        "IsWindow" => is_window as *const () as usize,
        "IsWindowVisible" => is_window_visible as *const () as usize,
        "GetClientRect" => get_client_rect as *const () as usize,
        "GetWindowRect" => get_window_rect as *const () as usize,
        "SetWindowPos" => set_window_pos as *const () as usize,
        "MoveWindow" => move_window as *const () as usize,
        "AdjustWindowRect" => adjust_window_rect as *const () as usize,
        "AdjustWindowRectEx" => adjust_window_rect_ex as *const () as usize,
        "ClientToScreen" => client_to_screen as *const () as usize,
        "ScreenToClient" => screen_to_client as *const () as usize,
        "SetWindowTextA" => set_window_text_a as *const () as usize,
        "SetWindowTextW" => set_window_text_w as *const () as usize,
        "GetWindowTextA" => get_window_text_a as *const () as usize,
        "GetWindowTextW" => get_window_text_w as *const () as usize,
        "GetWindowTextLengthW" => get_window_text_length_w as *const () as usize,
        "GetWindowLongPtrA" | "GetWindowLongPtrW" => get_window_long_ptr_w as *const () as usize,
        "SetWindowLongPtrA" | "SetWindowLongPtrW" => set_window_long_ptr_w as *const () as usize,
        "GetWindowLongA" | "GetWindowLongW" => get_window_long_w as *const () as usize,
        "SetWindowLongA" | "SetWindowLongW" => set_window_long_w as *const () as usize,
        "GetPropW" => get_prop_w as *const () as usize,
        "SetPropW" => set_prop_w as *const () as usize,
        "RemovePropW" => remove_prop_w as *const () as usize,
        "CallWindowProcA" | "CallWindowProcW" => call_window_proc_w as *const () as usize,
        "PeekMessageA" | "PeekMessageW" => peek_message_a as *const () as usize,
        "GetMessageA" | "GetMessageW" => get_message_a as *const () as usize,
        "TranslateMessage" => translate_message as *const () as usize,
        "DispatchMessageA" | "DispatchMessageW" => dispatch_message_a as *const () as usize,
        "DefWindowProcA" | "DefWindowProcW" => def_window_proc_a as *const () as usize,
        "PostMessageA" | "PostMessageW" => post_message_a as *const () as usize,
        "SendMessageA" | "SendMessageW" => send_message_a as *const () as usize,
        "PostQuitMessage" => post_quit_message as *const () as usize,
        "GetForegroundWindow" | "GetActiveWindow" | "GetFocus" => {
            get_foreground_window as *const () as usize
        }
        "SetFocus" => set_focus as *const () as usize,
        "SetForegroundWindow" => set_foreground_window as *const () as usize,
        "GetWindowThreadProcessId" => get_window_thread_process_id as *const () as usize,
        "GetSystemMetrics" => get_system_metrics as *const () as usize,
        "SystemParametersInfoA" | "SystemParametersInfoW" => {
            system_parameters_info_w as *const () as usize
        }
        "SetCursor" => set_cursor as *const () as usize,
        "LoadCursorA" | "LoadCursorW" | "LoadIconA" | "LoadIconW" => {
            load_cursor as *const () as usize
        }
        "ShowCursor" => show_cursor as *const () as usize,
        "ClipCursor" => clip_cursor as *const () as usize,
        "GetCursorPos" => get_cursor_pos as *const () as usize,
        "SetCursorPos" => set_cursor_pos as *const () as usize,
        "GetAsyncKeyState" | "GetKeyState" => get_async_key_state as *const () as usize,
        "GetKeyboardState" => get_keyboard_state_win as *const () as usize,
        "MapVirtualKeyA" | "MapVirtualKeyW" => map_virtual_key_w as *const () as usize,
        "MonitorFromWindow" => monitor_from_window as *const () as usize,
        "MonitorFromPoint" => monitor_from_point as *const () as usize,
        "MonitorFromRect" => monitor_from_rect as *const () as usize,
        "GetMonitorInfoA" | "GetMonitorInfoW" => get_monitor_info_w as *const () as usize,
        "MessageBoxA" => message_box_a as *const () as usize,
        "MessageBoxW" => message_box_w as *const () as usize,
        "GetDesktopWindow" => get_desktop_window as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
