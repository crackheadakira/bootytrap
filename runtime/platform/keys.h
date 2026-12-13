#pragma once

// The keyboard, for everything in the port that reads it: the keyboard pad (gameinput.cpp), the overlay's mouse
// button and the port's own hotkeys. Keys are the game window's, from the SDL window actor (os/window.h), by Windows
// virtual-key code. Test seam: set_source replaces the key reader and the focus check.
//
// Hotkeys are watched every 10 ms on a thread of their own, started by the first pressed() call, and a press is
// latched until its reader takes it: readers run at presents, and a tap at 1-2 fps fell between two of them (sp323).
// They count only while this process's window has focus, so the keys typed into another window do nothing here.
//   F1  the debug overlay, shown and hidden again (diag/debug_overlay.cpp; hidden at boot)
//   F2  the performance overlay, hidden and shown again (diag/perf_overlay.cpp)
//   F8  arms the next entry of BOOTYTRAP_CAPTURE_DISPATCH with BOOTYTRAP_CAPTURE_DISPATCH_KEY=1 (vulkan_queue_capture.h)
//   F9  a capture of the next two frames (d3d12/xs/list_capture.cpp)
// F10 opens the window menu on Windows, F11 is for fullscreen and F12 is RenderDoc's capture key.

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <thread>

#include "os/win32_types.h"
#include "os/window.h"
#include "os/thread.h"

namespace rt::keys {

using KeyDownFn = bool (*)(int virtual_key);
using HasFocusFn = bool (*)();

inline bool window_key_down(int vk) { return rt::os::window::key_down(vk); }

// Whether the game window has focus: the check behind focused(), and what a caller that must mean the real window
// (not a test's fake focus) asks directly.
inline bool window_has_focus() { return rt::os::window::has_focus(); }

inline std::atomic<KeyDownFn> g_key_down{window_key_down};
inline std::atomic<HasFocusFn> g_has_focus{window_has_focus};

inline bool down(int vk) { return g_key_down.load()(vk); }
inline bool focused() { return g_has_focus.load()(); }

// nullptr restores the default for either
inline void set_source(KeyDownFn key_down, HasFocusFn has_focus) {
    g_key_down = key_down ? key_down : window_key_down;
    g_has_focus = has_focus ? has_focus : window_has_focus;
}

// mark: a moment the player saw something wrong, on the Tracy timeline and in the log (DebugOverlay::poll_mark)
enum class Hotkey { overlay, capture, dispatch_capture, perf_overlay, mark };

struct HotkeyDef {
    int virtual_key;
    const char* name;
};
inline constexpr std::array<HotkeyDef, 5> kHotkeys{{{VK_F1, "F1"}, {VK_F9, "F9"}, {VK_F8, "F8"}, {VK_F2, "F2"}, {VK_F6, "F6"}}};

inline std::array<std::atomic<bool>, kHotkeys.size()> g_latched{};

inline const char* name(Hotkey h) { return kHotkeys[std::size_t(h)].name; }

// Whether `h` was pressed since the last call, which takes the press
inline bool pressed(Hotkey h) {
    static const bool watcher = [] {
        std::thread([] { rt::os::name_this_thread("bt-keys");
            std::array<bool, kHotkeys.size()> was{};
            for (;;) {
                const bool active = focused();
                for (std::size_t i = 0; i < kHotkeys.size(); ++i) {
                    const bool now = active && down(kHotkeys[i].virtual_key);
                    if (now && !was[i]) g_latched[i].store(true, std::memory_order_relaxed);
                    was[i] = now;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }).detach();
        return true;
    }();
    (void)watcher;
    return g_latched[std::size_t(h)].exchange(false, std::memory_order_relaxed);
}

}  // namespace rt::keys
