#pragma once
// The game's window, on SDL3. One thread of its own (the window actor) creates the SDL windows and pumps their
// events: on Windows a window's messages go to the thread that made it, and SDL wants one video thread anyway. The
// events become a queue of Win32-shaped messages that the title's PeekMessage/DispatchMessage take
// (platform/window_shim.cpp), and the shared state below (size, focus) that the rest of the runtime reads.

#include <cstdint>
#include <string>
#include <vector>

namespace rt::os::window {

// Win32 MSG's first four fields, which is all a title's window procedure reads.
struct Message {
    void* window = nullptr;  // the native handle create() returned
    std::uint32_t message = 0;
    std::uint64_t wparam = 0;
    std::int64_t lparam = 0;
};

struct CreateParams {
    std::string title;
    int width = 0, height = 0;  // the title's request; 0 or less: the display's usable size
    bool borderless = false;
};

// Makes a window on the actor (hidden until show()). Returns its native handle: the HWND under Windows, an opaque
// handle elsewhere. Null when SDL video or the window could not be made.
void* create(const CreateParams& params);

// Shows the window; `maximized` for SW_MAXIMIZE / SW_SHOWMAXIMIZED.
void show(void* window, bool maximized);

// The next message for the title, removed when `remove`; false when the queue is empty.
bool next_message(Message& out, bool remove);

// What the rest of the runtime reads and asks for. Code that tests also compile (the D3D12 layers, gameinput, the
// keys) calls these, so they go through a table window.cpp fills at start-up: in a test without the window actor
// they answer "no window", "no focus" and "nothing pressed".
struct Mode {
    std::uint32_t width = 0, height = 0, refresh_hz = 0;  // pixels
};

struct Display {
    std::uint32_t id = 0;  // SDL's display id, stable while it stays connected
    int x = 0, y = 0;      // desktop position
    std::uint32_t width = 0, height = 0, refresh_hz = 0;  // the current mode, pixels
    int rotation = 0;      // degrees clockwise: 0, 90, 180 or 270
    bool primary = false;
    std::vector<Mode> modes;  // the fullscreen modes, as SDL lists them
};

struct Api {
    void* (*title_window)();
    bool (*client_size)(std::uint32_t& width, std::uint32_t& height);
    bool (*has_focus)();
    bool (*key_down)(int virtual_key);
    void (*mouse_motion)(long long& x, long long& y);
    bool (*pointer)(int& x, int& y);
    void (*want_relative_mouse)(int who, bool on);
    bool (*displays)(std::vector<Display>& out);
    std::uint32_t (*title_display)();
    float (*sdr_white_nits)();
    bool (*resize)(std::uint32_t width, std::uint32_t height);
    bool (*vulkan_extensions)(std::vector<const char*>& out);
    std::uint64_t (*vulkan_surface)(void* window, void* instance);
};
inline const Api* g_api = nullptr;

// The first window create() made: the one PresentX draws to. Null before the title made it.
inline void* title_window() { return g_api ? g_api->title_window() : nullptr; }

// The title window's client area in pixels; false before it exists.
inline bool client_size(std::uint32_t& width, std::uint32_t& height) {
    return g_api && g_api->client_size(width, height);
}

// Whether the title window has keyboard focus.
inline bool has_focus() { return g_api && g_api->has_focus(); }

// Whether a key (a Windows virtual-key code, VK_LBUTTON..VK_XBUTTON2 for the mouse buttons) is held in the title
// window. Everything reads as released while the window has no focus.
inline bool key_down(int virtual_key) { return g_api && g_api->key_down(virtual_key); }

// The mouse's movement since the actor started, summed (mouse counts in relative mode, else pixels; +Y down). Only
// differences mean anything; zero without a window.
inline void mouse_motion(long long& x, long long& y) {
    x = y = 0;
    if (g_api) g_api->mouse_motion(x, y);
}

// The pointer in the title window's client area, in pixels; false while it is outside or locked.
inline bool pointer(int& x, int& y) { return g_api && g_api->pointer(x, y); }

// Relative mouse mode (pointer hidden and locked to the window, motion without edges): on while the keyboard pad
// wants it and nothing wants the pointer, and only while the window has focus.
enum Who { kPad = 0, kPointerUi = 1 };
inline void want_relative_mouse(Who who, bool on) {
    if (g_api) g_api->want_relative_mouse(who, on);
}

// The connected displays, the primary first; false without SDL video (then `out` is empty).
inline bool displays(std::vector<Display>& out) {
    out.clear();
    return g_api && g_api->displays(out);
}

// The display the title window is mostly on; 0 before it exists.
inline std::uint32_t title_display() { return g_api ? g_api->title_display() : 0; }

// The SDR white level of the title window's display in nits (HDR on Windows: the "SDR content brightness" setting);
// 0 when unknown.
inline float sdr_white_nits() { return g_api ? g_api->sdr_white_nits() : 0.0f; }

// Resizes the title window's client area, in pixels; false before it exists.
inline bool resize(std::uint32_t width, std::uint32_t height) { return g_api && g_api->resize(width, height); }

// The Vulkan instance extensions a surface on these windows needs (VK_KHR_surface and the platform's: win32 on
// Windows; natively what SDL's video driver asks for, Wayland or X11). The names live for the process. False without
// a window system (a test without the actor: `out` stays empty).
inline bool vulkan_instance_extensions(std::vector<const char*>& out) {
    out.clear();
    return g_api && g_api->vulkan_extensions(out);
}

// A VkSurfaceKHR (as an integer) for a window create() made, on a VkInstance that has vulkan_instance_extensions; 0
// when it cannot be made. Natively the only way to one; on Windows the D3D12 layer makes Win32 surfaces itself.
inline std::uint64_t vulkan_surface(void* window, void* instance) {
    return g_api ? g_api->vulkan_surface(window, instance) : 0;
}

}  // namespace rt::os::window
