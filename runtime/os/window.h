#pragma once
// The game's window, on SDL3. One thread of its own (the window actor) creates the SDL windows and pumps their
// events: on Windows a window's messages go to the thread that made it, and SDL wants one video thread anyway. The
// events become a queue of Win32-shaped messages that the title's PeekMessage/DispatchMessage take
// (platform/window_shim.cpp), and the shared state below (size, focus) that the rest of the runtime reads.

#include <cstdint>
#include <string>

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

// What the rest of the runtime reads. Code that tests also compile (the D3D12 layers) calls these, so they go through
// a table window.cpp fills at start-up: in a test without the window actor they answer "no window".
struct Queries {
    void* (*title_window)();
    bool (*client_size)(std::uint32_t& width, std::uint32_t& height);
    bool (*has_focus)();
};
inline const Queries* g_queries = nullptr;

// The first window create() made: the one PresentX draws to. Null before the title made it.
inline void* title_window() { return g_queries ? g_queries->title_window() : nullptr; }

// The title window's client area in pixels; false before it exists.
inline bool client_size(std::uint32_t& width, std::uint32_t& height) {
    return g_queries && g_queries->client_size(width, height);
}

// Whether the title window has keyboard focus.
inline bool has_focus() { return g_queries && g_queries->has_focus(); }

}  // namespace rt::os::window
