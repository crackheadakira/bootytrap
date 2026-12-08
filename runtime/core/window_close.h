// A console title ignores WM_CLOSE (an Xbox game is never asked to close), so closing its window left the game
// running without one. The title's top-level windows are subclassed as they appear, and WM_CLOSE ends the run
// the way the title's own ExitProcess would (rt::process::exit_run), so the host's end of run follows.
#pragma once

#include <windows.h>

#include <mutex>
#include <thread>
#include <unordered_map>

#include "core/log.h"
#include "core/process_shim.h"
#include "os/clock.h"

namespace bootytrap::window_close {

inline std::mutex g_mutex;
inline std::unordered_map<HWND, WNDPROC> g_original;

inline LRESULT CALLBACK proc(HWND w, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_CLOSE) {
        BT_INFO("window", "the game window was closed: ending the run\n");
        rt::process::exit_run(0);
    }
    WNDPROC original = nullptr;
    {
        std::lock_guard lock(g_mutex);
        if (const auto it = g_original.find(w); it != g_original.end()) original = it->second;
    }
    return original ? CallWindowProcW(original, w, msg, wp, lp) : DefWindowProcW(w, msg, wp, lp);
}

inline BOOL CALLBACK visit(HWND w, LPARAM) {
    DWORD pid = 0;
    GetWindowThreadProcessId(w, &pid);
    if (pid != GetCurrentProcessId() || !IsWindowVisible(w) || GetWindow(w, GW_OWNER)) return TRUE;
    std::lock_guard lock(g_mutex);
    if (g_original.count(w)) return TRUE;
    const auto original = reinterpret_cast<WNDPROC>(
        SetWindowLongPtrW(w, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(&proc)));
    if (!original) return TRUE;
    g_original[w] = original;
    wchar_t cls[64] = {};
    GetClassNameW(w, cls, 64);
    BT_INFO("window", "closing window %p (class %ls) ends the run\n", static_cast<void*>(w), cls);
    return TRUE;
}

// Before the title runs: watches for its windows for the rest of the process
inline void install() {
    std::thread([] {
        for (;;) {
            EnumWindows(&visit, 0);
            rt::os::sleep_ms(500);
        }
    }).detach();
}

}  // namespace bootytrap::window_close
