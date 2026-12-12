#include "os/window.h"

#include <SDL3/SDL.h>
#include <vulkan/vulkan.h>
#include <SDL3/SDL_vulkan.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <vector>

#include "core/log.h"
#include "os/thread.h"

namespace rt::os::window {
namespace {

// The Win32 message numbers the title's window procedure is sent (winuser.h).
enum : std::uint32_t {
    kSize = 0x0005,
    kSetFocus = 0x0007,
    kKillFocus = 0x0008,
    kClose = 0x0010,
    kKeyDown = 0x0100,
    kKeyUp = 0x0101,
    kSysKeyDown = 0x0104,
    kSysKeyUp = 0x0105,
    kMouseMove = 0x0200,
    kLButtonDown = 0x0201,
    kLButtonUp = 0x0202,
    kRButtonDown = 0x0204,
    kRButtonUp = 0x0205,
    kMButtonDown = 0x0207,
    kMButtonUp = 0x0208,
    kMouseWheel = 0x020A,
    kXButtonDown = 0x020B,
    kXButtonUp = 0x020C,
};

constexpr std::size_t kQueueLimit = 4096;  // a title that stops reading loses the oldest messages, not memory

// The Windows virtual-key code of an SDL scancode, for WM_KEYDOWN/WM_KEYUP; 0 for keys without one here.
std::uint32_t virtual_key(SDL_Scancode s) {
    if (s >= SDL_SCANCODE_A && s <= SDL_SCANCODE_Z) return 'A' + (s - SDL_SCANCODE_A);
    if (s >= SDL_SCANCODE_1 && s <= SDL_SCANCODE_9) return '1' + (s - SDL_SCANCODE_1);
    if (s >= SDL_SCANCODE_F1 && s <= SDL_SCANCODE_F12) return 0x70 + (s - SDL_SCANCODE_F1);
    if (s >= SDL_SCANCODE_KP_1 && s <= SDL_SCANCODE_KP_9) return 0x61 + (s - SDL_SCANCODE_KP_1);
    switch (s) {
    case SDL_SCANCODE_0: return '0';
    case SDL_SCANCODE_KP_0: return 0x60;
    case SDL_SCANCODE_RETURN: case SDL_SCANCODE_KP_ENTER: return 0x0D;
    case SDL_SCANCODE_ESCAPE: return 0x1B;
    case SDL_SCANCODE_BACKSPACE: return 0x08;
    case SDL_SCANCODE_TAB: return 0x09;
    case SDL_SCANCODE_SPACE: return 0x20;
    case SDL_SCANCODE_PAGEUP: return 0x21;
    case SDL_SCANCODE_PAGEDOWN: return 0x22;
    case SDL_SCANCODE_END: return 0x23;
    case SDL_SCANCODE_HOME: return 0x24;
    case SDL_SCANCODE_LEFT: return 0x25;
    case SDL_SCANCODE_UP: return 0x26;
    case SDL_SCANCODE_RIGHT: return 0x27;
    case SDL_SCANCODE_DOWN: return 0x28;
    case SDL_SCANCODE_INSERT: return 0x2D;
    case SDL_SCANCODE_DELETE: return 0x2E;
    case SDL_SCANCODE_LSHIFT: case SDL_SCANCODE_RSHIFT: return 0x10;
    case SDL_SCANCODE_LCTRL: case SDL_SCANCODE_RCTRL: return 0x11;
    case SDL_SCANCODE_LALT: case SDL_SCANCODE_RALT: return 0x12;
    case SDL_SCANCODE_PAUSE: return 0x13;
    case SDL_SCANCODE_CAPSLOCK: return 0x14;
    case SDL_SCANCODE_KP_MULTIPLY: return 0x6A;
    case SDL_SCANCODE_KP_PLUS: return 0x6B;
    case SDL_SCANCODE_KP_MINUS: return 0x6D;
    case SDL_SCANCODE_KP_PERIOD: return 0x6E;
    case SDL_SCANCODE_KP_DIVIDE: return 0x6F;
    case SDL_SCANCODE_SEMICOLON: return 0xBA;
    case SDL_SCANCODE_EQUALS: return 0xBB;
    case SDL_SCANCODE_COMMA: return 0xBC;
    case SDL_SCANCODE_MINUS: return 0xBD;
    case SDL_SCANCODE_PERIOD: return 0xBE;
    case SDL_SCANCODE_SLASH: return 0xBF;
    case SDL_SCANCODE_GRAVE: return 0xC0;
    case SDL_SCANCODE_LEFTBRACKET: return 0xDB;
    case SDL_SCANCODE_BACKSLASH: return 0xDC;
    case SDL_SCANCODE_RIGHTBRACKET: return 0xDD;
    case SDL_SCANCODE_APOSTROPHE: return 0xDE;
    default: return 0;
    }
}

// The left/right virtual keys of a modifier scancode (VK_LSHIFT..VK_RMENU), 0 for other keys.
std::uint32_t sided_key(SDL_Scancode s) {
    switch (s) {
    case SDL_SCANCODE_LSHIFT: return 0xA0;
    case SDL_SCANCODE_RSHIFT: return 0xA1;
    case SDL_SCANCODE_LCTRL: return 0xA2;
    case SDL_SCANCODE_RCTRL: return 0xA3;
    case SDL_SCANCODE_LALT: return 0xA4;
    case SDL_SCANCODE_RALT: return 0xA5;
    default: return 0;
    }
}

std::uint32_t button_key(std::uint8_t button) {
    switch (button) {
    case SDL_BUTTON_LEFT: return 0x01;
    case SDL_BUTTON_RIGHT: return 0x02;
    case SDL_BUTTON_MIDDLE: return 0x04;
    case SDL_BUTTON_X1: return 0x05;
    case SDL_BUTTON_X2: return 0x06;
    default: return 0;
    }
}

struct Window {
    SDL_WindowID id = 0;
    SDL_Window* sdl = nullptr;
    void* handle = nullptr;
    bool maximize = false;  // asked for more than the display's usable area
};

struct State {
    std::mutex mutex;
    std::condition_variable wake;
    std::deque<std::function<void()>> commands;  // run on the actor
    std::deque<Message> messages;                // for the title
    std::vector<Window> windows;                 // actor only
    std::thread actor;
    bool started = false;
    bool video = false;  // actor only: SDL video is up
    std::atomic<void*> title{nullptr};
    std::atomic<SDL_WindowID> title_id{0};
    std::atomic<std::uint32_t> width{0}, height{0};
    std::atomic<bool> focus{false};
    std::atomic<std::uint8_t> held[256] = {};  // presses per virtual-key code: two keys can share one (VK_SHIFT)
    std::atomic<long long> motion_x{0}, motion_y{0};
    float motion_rest_x = 0, motion_rest_y = 0;  // actor only: the fractions not yet in the totals
    std::atomic<int> pointer_x{0}, pointer_y{0};
    std::atomic<bool> pointer_in{false};
    std::atomic<bool> pad_relative{false}, ui_pointer{false};
    std::atomic<bool> relative{false};  // what SDL was last told (set by the actor)
};

State& state() {
    static State* s = new State;  // never destroyed: the actor runs until the process ends
    return *s;
}

void press(std::uint32_t vk, bool down);

void post(void* handle, std::uint32_t message, std::uint64_t wparam, std::int64_t lparam) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (message == kMouseMove && !s.messages.empty() && s.messages.back().message == kMouseMove &&
        s.messages.back().window == handle) {
        s.messages.back().lparam = lparam;  // one pending move is enough: the title reads the latest position
        s.messages.back().wparam = wparam;
        return;
    }
    if (s.messages.size() >= kQueueLimit) s.messages.pop_front();
    s.messages.push_back({handle, message, wparam, lparam});
}

const Window* find(SDL_WindowID id) {
    for (const Window& w : state().windows)
        if (w.id == id) return &w;
    return nullptr;
}

std::int64_t point(int x, int y) { return std::int64_t(std::uint32_t(std::uint16_t(x)) | (std::uint32_t(std::uint16_t(y)) << 16)); }

std::uint64_t button_state() {
    const SDL_MouseButtonFlags b = SDL_GetMouseState(nullptr, nullptr);
    std::uint64_t w = 0;
    if (b & SDL_BUTTON_LMASK) w |= 0x0001;
    if (b & SDL_BUTTON_RMASK) w |= 0x0002;
    if (b & SDL_BUTTON_MMASK) w |= 0x0010;
    if (b & SDL_BUTTON_X1MASK) w |= 0x0020;
    if (b & SDL_BUTTON_X2MASK) w |= 0x0040;
    return w;
}

void note_size(const Window& w) {
    State& s = state();
    int px = 0, py = 0;
    SDL_GetWindowSizeInPixels(w.sdl, &px, &py);
    if (w.id == s.title_id.load()) {
        s.width.store(std::uint32_t(px > 0 ? px : 0));
        s.height.store(std::uint32_t(py > 0 ? py : 0));
    }
    const SDL_WindowFlags flags = SDL_GetWindowFlags(w.sdl);
    const std::uint64_t kind = (flags & SDL_WINDOW_MINIMIZED) ? 1 : (flags & SDL_WINDOW_MAXIMIZED) ? 2 : 0;
    post(w.handle, kSize, kind, point(px, py));
}

void handle(const SDL_Event& e) {
    State& s = state();
    switch (e.type) {
    case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
        if (const Window* w = find(e.window.windowID)) post(w->handle, kClose, 0, 0);
        break;
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        if (const Window* w = find(e.window.windowID)) {
            const bool gained = e.type == SDL_EVENT_WINDOW_FOCUS_GAINED;
            if (w->id == s.title_id.load()) {
                s.focus.store(gained);
                if (!gained)
                    for (auto& h : s.held) h.store(0);  // a key released in another window never reports here
            }
            post(w->handle, gained ? kSetFocus : kKillFocus, 0, 0);
        }
        break;
    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
    case SDL_EVENT_WINDOW_MINIMIZED:
    case SDL_EVENT_WINDOW_MAXIMIZED:
    case SDL_EVENT_WINDOW_RESTORED:
        if (const Window* w = find(e.window.windowID)) note_size(*w);
        break;
    case SDL_EVENT_KEY_DOWN:
    case SDL_EVENT_KEY_UP:
        if (const Window* w = find(e.key.windowID)) {
            const std::uint32_t vk = virtual_key(e.key.scancode);
            if (!vk) break;
            const bool down = e.type == SDL_EVENT_KEY_DOWN;
            if (!e.key.repeat) {
                press(vk, down);
                if (const std::uint32_t sided = sided_key(e.key.scancode)) press(sided, down);
            }
            const bool alt = (e.key.mod & SDL_KMOD_ALT) != 0;
            // lParam: repeat count 1, the scan code, the previous state (bit 30) and the transition (bit 31).
            std::int64_t lp = 1 | (std::int64_t(e.key.raw & 0xFF) << 16);
            if (alt) lp |= std::int64_t(1) << 29;
            if (!down || e.key.repeat) lp |= std::int64_t(1) << 30;
            if (!down) lp |= std::int64_t(1) << 31;
            post(w->handle, alt ? (down ? kSysKeyDown : kSysKeyUp) : (down ? kKeyDown : kKeyUp), vk, lp);
        }
        break;
    case SDL_EVENT_MOUSE_MOTION:
        if (const Window* w = find(e.motion.windowID)) {
            const float d = SDL_GetWindowPixelDensity(w->sdl);
            s.motion_rest_x += e.motion.xrel;
            s.motion_rest_y += e.motion.yrel;
            const long long mx = (long long)s.motion_rest_x, my = (long long)s.motion_rest_y;
            s.motion_rest_x -= float(mx);
            s.motion_rest_y -= float(my);
            s.motion_x.fetch_add(mx);
            s.motion_y.fetch_add(my);
            if (w->id == s.title_id.load()) {
                s.pointer_x.store(int(e.motion.x * d));
                s.pointer_y.store(int(e.motion.y * d));
            }
            post(w->handle, kMouseMove, button_state(), point(int(e.motion.x * d), int(e.motion.y * d)));
        }
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP:
        if (const Window* w = find(e.button.windowID)) {
            const bool down = e.type == SDL_EVENT_MOUSE_BUTTON_DOWN;
            if (const std::uint32_t vk = button_key(e.button.button)) press(vk, down);
            const float d = SDL_GetWindowPixelDensity(w->sdl);
            const std::int64_t at = point(int(e.button.x * d), int(e.button.y * d));
            switch (e.button.button) {
            case SDL_BUTTON_LEFT: post(w->handle, down ? kLButtonDown : kLButtonUp, button_state(), at); break;
            case SDL_BUTTON_RIGHT: post(w->handle, down ? kRButtonDown : kRButtonUp, button_state(), at); break;
            case SDL_BUTTON_MIDDLE: post(w->handle, down ? kMButtonDown : kMButtonUp, button_state(), at); break;
            case SDL_BUTTON_X1:
            case SDL_BUTTON_X2: {
                const std::uint64_t which = e.button.button == SDL_BUTTON_X1 ? 1 : 2;
                post(w->handle, down ? kXButtonDown : kXButtonUp, button_state() | (which << 16), at);
                break;
            }
            default: break;
            }
        }
        break;
    case SDL_EVENT_WINDOW_MOUSE_ENTER:
    case SDL_EVENT_WINDOW_MOUSE_LEAVE:
        if (e.window.windowID == s.title_id.load()) s.pointer_in.store(e.type == SDL_EVENT_WINDOW_MOUSE_ENTER);
        break;
    case SDL_EVENT_MOUSE_WHEEL:
        if (const Window* w = find(e.wheel.windowID)) {
            const auto delta = std::int16_t(e.wheel.y * 120.0f);  // WHEEL_DELTA per notch
            const float d = SDL_GetWindowPixelDensity(w->sdl);
            post(w->handle, kMouseWheel, button_state() | (std::uint64_t(std::uint16_t(delta)) << 16),
                 point(int(e.wheel.mouse_x * d), int(e.wheel.mouse_y * d)));
        }
        break;
    default:
        break;
    }
}

void press(std::uint32_t vk, bool down) {
    std::atomic<std::uint8_t>& h = state().held[vk & 0xFF];
    if (down) {
        if (h.load() < 255) h.fetch_add(1);
    } else if (h.load() > 0) {
        h.fetch_sub(1);
    }
}

// Relative mode on the title window while it is wanted (os/window.h want_relative_mouse) and the window has focus.
void apply_relative() {
    State& s = state();
    const bool want = s.pad_relative.load() && !s.ui_pointer.load() && s.focus.load();
    if (want == s.relative) return;
    for (const Window& w : s.windows) {
        if (w.id != s.title_id.load()) continue;
        if (!SDL_SetWindowRelativeMouseMode(w.sdl, want)) {
            BT_LOG_FIRST_AT(::bootytrap::log::Level::warn, 4, "window", "relative mouse %s failed: %s\n",
                            want ? "on" : "off", SDL_GetError());
            return;
        }
        s.relative = want;
        BT_LOG_FIRST_AT(::bootytrap::log::Level::info, 16, "window", "relative mouse %s\n", want ? "on" : "off");
    }
}

bool start_video() {
    State& s = state();
    if (s.video) return true;
    SDL_SetHint(SDL_HINT_QUIT_ON_LAST_WINDOW_CLOSE, "0");    // WM_CLOSE goes to the title; nothing quits by itself
    SDL_SetHint(SDL_HINT_VIDEO_MINIMIZE_ON_FOCUS_LOSS, "0");  // alt-tab must not minimise the game
    SDL_SetHint(SDL_HINT_APP_NAME, "Bootytrap");
    if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        BT_ERROR("window", "SDL video could not start: %s\n", SDL_GetError());
        return false;
    }
    BT_INFO("window", "SDL video on the %s driver\n", SDL_GetCurrentVideoDriver());
    s.video = true;
    return true;
}

void actor_loop() {
    State& s = state();
    for (;;) {
        std::deque<std::function<void()>> commands;
        {
            std::unique_lock lock(s.mutex);
            s.wake.wait_for(lock, std::chrono::milliseconds(4), [&] { return !s.commands.empty(); });
            commands.swap(s.commands);
        }
        for (auto& c : commands) c();
        if (!s.video) continue;
        SDL_Event e;
        while (SDL_PollEvent(&e)) handle(e);
        apply_relative();
    }
}

// Runs fn on the actor and waits for it.
template <class Fn>
auto on_actor(Fn fn) -> decltype(fn()) {
    State& s = state();
    using R = decltype(fn());
    std::packaged_task<R()> task(std::move(fn));
    std::future<R> result = task.get_future();
    {
        std::lock_guard lock(s.mutex);
        if (!s.started) {
            s.started = true;
            s.actor = std::thread(rt::os::named("bt-window", actor_loop));
            s.actor.detach();
        }
        s.commands.push_back([&task] { task(); });
    }
    s.wake.notify_one();
    return result.get();
}

}  // namespace

void* create(const CreateParams& params) {
    return on_actor([&]() -> void* {
        State& s = state();
        if (!start_video()) return nullptr;
        SDL_Rect usable{0, 0, 1280, 720};
        SDL_GetDisplayUsableBounds(SDL_GetPrimaryDisplay(), &usable);
        int width = params.width, height = params.height;
        const bool fill = width <= 0 || height <= 0 || width >= usable.w || height >= usable.h;
        if (fill) width = usable.w, height = usable.h;
        SDL_WindowFlags flags = SDL_WINDOW_HIDDEN | SDL_WINDOW_HIGH_PIXEL_DENSITY;
        flags |= params.borderless ? SDL_WINDOW_BORDERLESS : SDL_WINDOW_RESIZABLE;
#if !defined(_WIN32)
        flags |= SDL_WINDOW_VULKAN;  // natively the presenter's surface comes from SDL (vulkan_surface)
#endif
        SDL_Window* sdl = SDL_CreateWindow(params.title.c_str(), width, height, flags);
        if (!sdl) {
            BT_ERROR("window", "the window could not be made: %s\n", SDL_GetError());
            return nullptr;
        }
        Window w;
        w.sdl = sdl;
        w.id = SDL_GetWindowID(sdl);
        w.maximize = fill && !params.borderless;
#if defined(_WIN32)
        w.handle = SDL_GetPointerProperty(SDL_GetWindowProperties(sdl), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
#else
        w.handle = sdl;
#endif
        if (!w.handle) {
            SDL_DestroyWindow(sdl);
            return nullptr;
        }
        s.windows.push_back(w);
        if (!s.title.load()) {
            s.title_id.store(w.id);
            s.title.store(w.handle);
        }
        BT_INFO("window", "\"%s\": %dx%d asked, %dx%d made%s%s, handle %p\n", params.title.c_str(), params.width,
                params.height, width, height, params.borderless ? ", borderless" : "",
                w.maximize ? ", maximised when shown" : "", w.handle);
        return w.handle;
    });
}

void show(void* window, bool maximized) {
    on_actor([&] {
        for (Window& w : state().windows) {
            if (w.handle != window) continue;
            SDL_ShowWindow(w.sdl);
            if (maximized || w.maximize) SDL_MaximizeWindow(w.sdl);
            SDL_RaiseWindow(w.sdl);
            note_size(w);
        }
    });
}

bool next_message(Message& out, bool remove) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (s.messages.empty()) return false;
    out = s.messages.front();
    if (remove) s.messages.pop_front();
    return true;
}

namespace {
void* title_now() { return state().title.load(); }

bool size_now(std::uint32_t& width, std::uint32_t& height) {
    State& s = state();
    if (!s.title.load()) return false;
    width = s.width.load();
    height = s.height.load();
    return true;
}

bool focus_now() { return state().focus.load(); }

bool key_now(int vk) { return vk > 0 && vk < 256 && state().focus.load() && state().held[vk].load() > 0; }

void motion_now(long long& x, long long& y) {
    x = state().motion_x.load();
    y = state().motion_y.load();
}

bool pointer_now(int& x, int& y) {
    State& s = state();
    if (!s.pointer_in.load() || s.relative) return false;
    x = s.pointer_x.load();
    y = s.pointer_y.load();
    return true;
}

void want_relative_now(int who, bool on) {
    State& s = state();
    (who == kPad ? s.pad_relative : s.ui_pointer).store(on);
}

bool displays_now(std::vector<Display>& out) {
    return on_actor([&] {
        if (!start_video()) return false;
        int count = 0;
        SDL_DisplayID* ids = SDL_GetDisplays(&count);
        if (!ids) return false;
        const SDL_DisplayID primary = SDL_GetPrimaryDisplay();
        for (int i = 0; i < count; ++i) {
            Display d;
            d.id = ids[i];
            d.primary = ids[i] == primary;
            SDL_Rect bounds{};
            SDL_GetDisplayBounds(ids[i], &bounds);
            d.x = bounds.x;
            d.y = bounds.y;
            if (const SDL_DisplayMode* m = SDL_GetCurrentDisplayMode(ids[i])) {
                d.width = std::uint32_t(float(m->w) * m->pixel_density + 0.5f);
                d.height = std::uint32_t(float(m->h) * m->pixel_density + 0.5f);
                d.refresh_hz = std::uint32_t(m->refresh_rate + 0.5f);
            }
            switch (SDL_GetCurrentDisplayOrientation(ids[i])) {
            case SDL_ORIENTATION_PORTRAIT: d.rotation = 90; break;
            case SDL_ORIENTATION_LANDSCAPE_FLIPPED: d.rotation = 180; break;
            case SDL_ORIENTATION_PORTRAIT_FLIPPED: d.rotation = 270; break;
            default: d.rotation = 0; break;
            }
            int n = 0;
            if (SDL_DisplayMode** modes = SDL_GetFullscreenDisplayModes(ids[i], &n)) {
                for (int k = 0; k < n; ++k)
                    d.modes.push_back({std::uint32_t(float(modes[k]->w) * modes[k]->pixel_density + 0.5f),
                                       std::uint32_t(float(modes[k]->h) * modes[k]->pixel_density + 0.5f),
                                       std::uint32_t(modes[k]->refresh_rate + 0.5f)});
                SDL_free(modes);
            }
            if (d.primary) out.insert(out.begin(), std::move(d));
            else out.push_back(std::move(d));
        }
        SDL_free(ids);
        return !out.empty();
    });
}

SDL_Window* title_sdl() {  // actor only
    State& s = state();
    for (const Window& w : s.windows)
        if (w.id == s.title_id.load()) return w.sdl;
    return nullptr;
}

std::uint32_t title_display_now() {
    if (!state().title.load()) return 0;
    return on_actor([] { return std::uint32_t(title_sdl() ? SDL_GetDisplayForWindow(title_sdl()) : 0); });
}

// SDL's SDR white is in scRGB units, where 1.0 is 80 nits (DISPLAYCONFIG_SDR_WHITE_LEVEL's unit as well).
float sdr_white_now() {
    if (!state().title.load()) return 0.0f;
    return on_actor([] {
        SDL_Window* w = title_sdl();
        if (!w) return 0.0f;
        const float level = SDL_GetFloatProperty(SDL_GetWindowProperties(w), SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 0.0f);
        return level > 0.0f ? level * 80.0f : 0.0f;
    });
}

bool resize_now(std::uint32_t width, std::uint32_t height) {
    if (!state().title.load()) return false;
    return on_actor([&] {
        SDL_Window* w = title_sdl();
        if (!w) return false;
        const float density = SDL_GetWindowPixelDensity(w);
        const float scale = density > 0.0f ? density : 1.0f;
        if (SDL_GetWindowFlags(w) & SDL_WINDOW_MAXIMIZED) SDL_RestoreWindow(w);
        return SDL_SetWindowSize(w, int(float(width) / scale + 0.5f), int(float(height) / scale + 0.5f));
    });
}

bool vulkan_extensions_now(std::vector<const char*>& out) {
#if defined(_WIN32)
    out = {"VK_KHR_surface", "VK_KHR_win32_surface"};
    return true;
#else
    return on_actor([&] {
        if (!start_video()) return false;
        if (!SDL_Vulkan_LoadLibrary(nullptr)) {
            BT_WARN("window", "SDL cannot load Vulkan: %s\n", SDL_GetError());
            return false;
        }
        Uint32 count = 0;
        const char* const* names = SDL_Vulkan_GetInstanceExtensions(&count);
        if (!names) {
            BT_WARN("window", "SDL names no Vulkan instance extensions: %s\n", SDL_GetError());
            return false;
        }
        out.assign(names, names + count);
        return true;
    });
#endif
}

std::uint64_t vulkan_surface_now(void* window, void* instance) {
    return on_actor([&]() -> std::uint64_t {
        for (const Window& w : state().windows) {
            if (w.handle != window) continue;
            VkSurfaceKHR surface = VK_NULL_HANDLE;
            if (SDL_Vulkan_CreateSurface(w.sdl, static_cast<VkInstance>(instance), nullptr, &surface))
                return std::uint64_t(surface);
            BT_WARN("window", "SDL could not make a Vulkan surface: %s\n", SDL_GetError());
            return 0;
        }
        return 0;
    });
}

constexpr Api kApi{&title_now,   &size_now,         &focus_now,      &key_now,       &motion_now,  &pointer_now,
                   &want_relative_now, &displays_now, &title_display_now, &sdr_white_now, &resize_now,
                   &vulkan_extensions_now, &vulkan_surface_now};
[[maybe_unused]] const bool g_registered = (g_api = &kApi, true);
}  // namespace

}  // namespace rt::os::window
