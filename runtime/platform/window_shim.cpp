// The title's window imports, on the SDL window actor (os/window.h). The retail executable makes one window through
// ext-ms-win-rtcore-ntuser-*: RegisterClassExA, CreateWindowExA, ShowWindow, and a PeekMessageA / TranslateMessage /
// DispatchMessageA loop with DefWindowProcA for what its window procedure leaves. Its procedure gets the messages
// os/window.cpp makes from SDL events (size, focus, close, keys, mouse). A console title ignores WM_CLOSE, so
// DefWindowProcA ends the run on it, the way the title's own ExitProcess would.
#include "os/win32_types.h"

#include <algorithm>
#include <cctype>
#include <mutex>
#include <string>
#include <unordered_map>

#include "core/log.h"
#include "core/process_shim.h"
#include "core/shims.h"
#include "os/clock.h"
#include "os/process.h"
#include "os/window.h"

namespace {

struct Classes {
    std::mutex mutex;
    std::unordered_map<std::string, WNDPROC> by_name;  // lower-case class name
    std::unordered_map<ATOM, std::string> names;
    std::unordered_map<HWND, WNDPROC> windows;
    ATOM next_atom = 0xC000;
};

Classes& classes() {
    static Classes* c = new Classes;
    return *c;
}

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

// A class name, or an atom in the low word with the high bits zero (MAKEINTATOM)
std::string class_name(LPCSTR name) {
    if (!name) return {};
    if ((reinterpret_cast<ULONG_PTR>(name) >> 16) == 0) {
        std::lock_guard lock(classes().mutex);
        const auto it = classes().names.find(ATOM(reinterpret_cast<ULONG_PTR>(name)));
        return it != classes().names.end() ? it->second : std::string();
    }
    return lower(name);
}

WNDPROC proc_of(HWND window) {
    std::lock_guard lock(classes().mutex);
    const auto it = classes().windows.find(window);
    return it != classes().windows.end() ? it->second : nullptr;
}

ATOM WINAPI register_class_ex_a(const WNDCLASSEXA* wc) {
    if (!wc || wc->cbSize != sizeof(WNDCLASSEXA) || !wc->lpszClassName) {
        rt::os::set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    Classes& c = classes();
    std::lock_guard lock(c.mutex);
    const std::string name = lower(wc->lpszClassName);
    if (c.by_name.count(name)) {
        rt::os::set_last_error(ERROR_CLASS_ALREADY_EXISTS);
        return 0;
    }
    c.by_name[name] = wc->lpfnWndProc;
    const ATOM atom = c.next_atom++;
    c.names[atom] = name;
    return atom;
}

HWND WINAPI create_window_ex_a(DWORD ex_style, LPCSTR class_name_or_atom, LPCSTR title, DWORD style, int x, int y,
                               int width, int height, HWND parent, HMENU menu, HINSTANCE instance, LPVOID param) {
    (void)ex_style, (void)x, (void)y, (void)parent, (void)menu, (void)instance, (void)param;
    const std::string cls = class_name(class_name_or_atom);
    WNDPROC proc = nullptr;
    {
        std::lock_guard lock(classes().mutex);
        const auto it = classes().by_name.find(cls);
        if (it != classes().by_name.end()) proc = it->second;
    }
    if (!proc) {
        rt::os::set_last_error(ERROR_CANNOT_FIND_WND_CLASS);
        return nullptr;
    }
    rt::os::window::CreateParams params;
    params.title = title ? title : "";
    params.width = width == CW_USEDEFAULT ? 0 : width;
    params.height = height == CW_USEDEFAULT ? 0 : height;
    params.borderless = (style & WS_POPUP) && (style & WS_CAPTION) != WS_CAPTION;
    BT_INFO("window", "CreateWindowExA(class \"%s\", style 0x%lx, ex style 0x%lx, %d,%d %dx%d)\n", cls.c_str(),
            static_cast<unsigned long>(style), static_cast<unsigned long>(ex_style), x, y, width, height);
    const auto window = static_cast<HWND>(rt::os::window::create(params));
    if (!window) {
        rt::os::set_last_error(ERROR_NOT_ENOUGH_MEMORY);
        return nullptr;
    }
    std::lock_guard lock(classes().mutex);
    classes().windows[window] = proc;
    return window;
}

BOOL WINAPI show_window(HWND window, int command) {
    if (!proc_of(window)) return FALSE;
    if (command != SW_HIDE) rt::os::window::show(window, command == SW_SHOWMAXIMIZED || command == SW_MAXIMIZE);
    return FALSE;  // it was hidden before
}

BOOL WINAPI peek_message_a(MSG* out, HWND, UINT, UINT, UINT remove) {
    rt::os::window::Message m;
    if (!rt::os::window::next_message(m, (remove & PM_REMOVE) != 0)) return FALSE;
    if (out) {
        *out = MSG{};
        out->hwnd = static_cast<HWND>(m.window);
        out->message = m.message;
        out->wParam = static_cast<WPARAM>(m.wparam);
        out->lParam = static_cast<LPARAM>(m.lparam);
        out->time = static_cast<DWORD>(rt::os::tick_ms());
    }
    return TRUE;
}

BOOL WINAPI translate_message(const MSG*) { return FALSE; }

LRESULT WINAPI dispatch_message_a(const MSG* msg) {
    if (!msg) return 0;
    const WNDPROC proc = proc_of(msg->hwnd);
    return proc ? proc(msg->hwnd, msg->message, msg->wParam, msg->lParam) : 0;
}

LRESULT WINAPI def_window_proc_a(HWND window, UINT message, WPARAM, LPARAM) {
    if (message == WM_CLOSE && proc_of(window)) {
        BT_INFO("window", "the game window was closed: ending the run\n");
        rt::process::exit_run(0);
    }
    return 0;
}

}  // namespace

SHIM_TABLE(window_shim,
    {"ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll", "RegisterClassExA", reinterpret_cast<void*>(&register_class_ex_a)},
    {"ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll", "CreateWindowExA", reinterpret_cast<void*>(&create_window_ex_a)},
    {"ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0.dll", "DefWindowProcA", reinterpret_cast<void*>(&def_window_proc_a)},
    {"ext-ms-win-rtcore-ntuser-window-l1-1-0.dll", "ShowWindow", reinterpret_cast<void*>(&show_window)},
    {"ext-ms-win-rtcore-ntuser-message-ansi-l1-1-0.dll", "PeekMessageA", reinterpret_cast<void*>(&peek_message_a)},
    {"ext-ms-win-rtcore-ntuser-message-ansi-l1-1-0.dll", "DispatchMessageA", reinterpret_cast<void*>(&dispatch_message_a)},
    {"ext-ms-win-rtcore-ntuser-message-l1-1-0.dll", "TranslateMessage", reinterpret_cast<void*>(&translate_message)});
