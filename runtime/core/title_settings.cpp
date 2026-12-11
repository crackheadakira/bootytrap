#include "core/title_settings.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/settings_file.h"
#include "core/title_settings_block.h"
#include "os/win32_types.h"

#ifndef _WIN32
// runtime/host: larp-loader's detour, the displaced bytes checked first
extern "C" int bt_host_detour(std::uintptr_t target, const std::uint8_t* displaced, std::size_t len, std::uintptr_t hook,
                              std::uintptr_t* original);
#endif

namespace rt::title_settings {
namespace {

// frame_settings_mgr_apply(manager, block, flag): the only writer of the current block (docs/title_settings.md)
constexpr std::uint32_t kApplyRva = 0x1D70C40;
constexpr std::uint8_t kApplyEntry[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53};
// settings_mgr_set(manager, block): every later change (the Settings screen's commit, calibration) goes through it;
// its first 18 bytes: push rsi/rdi/rbp/rbx, sub rsp 0x28, mov rsi rcx, add rcx 0x848
constexpr std::uint32_t kSetRva = 0x2244BF0;
constexpr std::uint8_t kSetEntry[] = {0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48,
                                      0x89, 0xCE, 0x48, 0x81, 0xC1, 0x48, 0x08, 0x00, 0x00};
constexpr std::size_t kCurrentBlock = 0x848;  // the manager's current block

// The render size: every request goes through the upscaler the platform picks (0x1407E92F0: Series X kind 6, the
// object at 0x147B99040), whose render size is the output size times its scale +0x90 clamped to 0.2..1.0
// (0x1407E9440). Its update (0x1428F1E70) sets that scale to a fixed 2/3 on Series X (0x141FB4300 gives 1 on Series
// S), so advancedGraphics.scalingMode never reached the render size: 1440 lines rendered at 960 and were upscaled.
// After the title's update the scale is the render scale's fraction (0x143E3FBF0(mode, &num, &den)), up to 1.
constexpr std::uint32_t kUpscalerUpdateRva = 0x28F1E70;
constexpr std::uint8_t kUpscalerUpdateEntry[] = {0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE};
constexpr std::uint32_t kCurrentSystemRva = 0x504C1B0;  // settings_current_system() -> the current block's system part
constexpr std::uint32_t kScaleFractionRva = 0x3E3FBF0;
using UpscalerUpdate = void(RT_CALLBACK*)(std::uint8_t* upscaler);
UpscalerUpdate g_upscaler_update = nullptr;
std::uint8_t* g_image = nullptr;

void RT_CALLBACK upscaler_update_hook(std::uint8_t* upscaler) {
    g_upscaler_update(upscaler);
    const auto* system = reinterpret_cast<const System*>(
        reinterpret_cast<const void*(RT_CALLBACK*)()>(g_image + kCurrentSystemRva)());
    if (!system) return;
    std::int32_t num = 1, den = 1;
    reinterpret_cast<void(RT_CALLBACK*)(std::int32_t, std::int32_t*, std::int32_t*)>(g_image + kScaleFractionRva)(
        system->advancedGraphics.scalingMode, &num, &den);
    const float scale = den > 0 ? std::min(1.0f, static_cast<float>(num) / static_cast<float>(den)) : 1.0f;
    *reinterpret_cast<float*>(upscaler + 0x90) = scale;
    *reinterpret_cast<float*>(upscaler + 0x94) = scale;
    static std::atomic<std::int32_t> logged{-1};
    if (logged.exchange(system->advancedGraphics.scalingMode) != system->advancedGraphics.scalingMode)
        BT_INFO("title settings", "render scale %d/%d: the upscaler renders at %.0f%% of the output\n", num, den,
                scale * 100.0f);
}

struct Override {
    const Field* field;
    std::uint32_t bits;  // the value as the field stores it (low bytes for a bool or a u16)
    std::string text;    // as settings.toml wrote it
};

std::vector<Override> g_overrides;

// The frame pacing settings as the game holds them, for the performance overlay's target (frame_rate_limit, vsync)
std::atomic<std::uint32_t> g_frame_rate_limit{0}, g_vsync{0};
void note_pacing(const Block& b) {
    g_frame_rate_limit.store(b.system.video.frameRateLimit, std::memory_order_relaxed);
    g_vsync.store(b.system.video.vSync, std::memory_order_relaxed);
}
using Apply = void(RT_CALLBACK*)(void* manager, void* block, std::uint32_t flag);
Apply g_apply = nullptr;
using Set = void(RT_CALLBACK*)(void* manager, void* block);
Set g_set = nullptr;
std::atomic<unsigned> g_applies{0};

std::string lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

// A field's settings.toml key: [game] and its path without "system." (the profile part keeps "profile.")
std::string game_key(std::string_view path) {
    if (path.substr(0, 7) == "system.") path.remove_prefix(7);
    return "game." + lower(path);
}

std::size_t width(Kind k) { return k == Kind::boolean ? 1 : k == Kind::u16 ? 2 : 4; }

// Members the runtime sets itself, neither from settings.toml nor written back: the title's UI plane
bool managed(std::string_view path) {
    return path.substr(0, 25) == "system.video.uiResolution" || path == "system.video.uiOverlay";
}

// Members no title code reads (docs/title_settings.md, "Which settings do something"): never written back
bool unread(std::string_view path) {
    static constexpr std::string_view kUnread[] = {
        "system.graphics.graphicsQualityPreset", "system.graphics.textureQuality", "system.graphics.volumetricsQuality",
        "system.graphics.waterQuality", "system.graphics.hdr", "system.advancedGraphics.asyncComputeEnabled",
        "system.advancedGraphics.grassLod", "system.advancedGraphics.hairGpuMemoryBudget",
        "system.advancedGraphics.pedMaxTextureQuality", "system.advancedGraphics.POMQuality",
        "system.advancedGraphics.rtLODLightShadows", "system.advancedGraphics.scatteringVolumeQuality",
        "system.advancedGraphics.shadowLongShadows", "system.advancedGraphics.sharpenIntensity",
        "system.advancedGraphics.ssroSampleCount", "system.advancedGraphics.terrainShadowQuality",
        "system.advancedGraphics.transferQueuesEnabled", "system.advancedGraphics.waterReflectionSSR",
        "system.advancedGraphics.waterSurfaceWaveSimQuality", "system.advancedGraphics.mapMSAA", "system.ai.",
        "system.audio.", "system.population."};
    for (std::string_view u : kUnread)
        if (path.substr(0, u.size()) == u) return true;
    return false;
}

// The UI plane: below 2160 lines the title draws its interface into a plane of its own at the 2160-line size of the
// output's aspect (2560x1440 -> 3840x2160), which the presenter stretches over the picture, so the interface has the
// console's proportions at any output size; at 2160 lines and up there is no plane and it draws into the picture. The
// size is the first apply's: the title makes the plane's back buffers once.
std::atomic<bool> g_ui_plane{false};
std::uint32_t g_ui_width = 0, g_ui_height = 0;  // 0: not decided yet

void ui_plane_policy(Block& b) {
    Video& v = b.system.video;
    const bool first = g_ui_height == 0;
    if (first) {
        const std::uint32_t w = v.resolutionFullscreen.width, h = v.resolutionFullscreen.height;
        if (h && h < 2160) {
            g_ui_height = 2160;
            g_ui_width = static_cast<std::uint32_t>((std::uint64_t{w} * 2160 + h / 2) / h) & ~1u;
        } else {
            g_ui_width = w;
            g_ui_height = h ? h : 1;
        }
    }
    const bool plane = g_ui_height == 2160 && v.resolutionFullscreen.height < 2160;
    if (first)
        BT_INFO("title settings", "UI %s at %ux%u for the %ux%u output\n", plane ? "plane" : "drawn into the picture",
                plane ? g_ui_width : v.resolutionFullscreen.width, plane ? g_ui_height : v.resolutionFullscreen.height,
                v.resolutionFullscreen.width, v.resolutionFullscreen.height);
    v.uiOverlay = plane;
    v.uiResolution.width = plane ? g_ui_width : v.resolutionFullscreen.width;
    v.uiResolution.height = plane ? g_ui_height : v.resolutionFullscreen.height;
    g_ui_plane.store(plane, std::memory_order_relaxed);
}

// The text as the field's bits; false for a value the field cannot hold
bool parse(const Field& f, const std::string& text, std::uint32_t& bits) {
    const char* s = text.c_str();
    char* end = nullptr;
    errno = 0;
    switch (f.kind) {
        case Kind::boolean: {
            const std::string t = lower(text);
            if (t == "1" || t == "on" || t == "true") return bits = 1, true;
            if (t == "0" || t == "off" || t == "false") return bits = 0, true;
            return false;
        }
        case Kind::u16:
        case Kind::u32: {
            const unsigned long long v = std::strtoull(s, &end, 0);
            const unsigned long long max = f.kind == Kind::u16 ? 0xFFFFull : 0xFFFFFFFFull;
            if (!*s || *end || errno || v > max || text.front() == '-') return false;
            return bits = static_cast<std::uint32_t>(v), true;
        }
        case Kind::i32: {
            const long long v = std::strtoll(s, &end, 0);
            if (!*s || *end || errno || v < INT32_MIN || v > INT32_MAX) return false;
            return bits = static_cast<std::uint32_t>(static_cast<std::int32_t>(v)), true;
        }
        case Kind::f32: {
            const float v = std::strtof(s, &end);
            if (!*s || *end || errno) return false;
            std::memcpy(&bits, &v, 4);
            return true;
        }
        case Kind::enumeration: {
            const std::string t = lower(text);
            for (std::uint8_t i = 0; i < f.value_count; ++i)
                if (lower(f.values[i].name) == t) return bits = static_cast<std::uint32_t>(f.values[i].value), true;
            const long long v = std::strtoll(s, &end, 0);  // a value without a known name, by number
            if (!*s || *end || errno || v < INT32_MIN || v > INT32_MAX) return false;
            return bits = static_cast<std::uint32_t>(static_cast<std::int32_t>(v)), true;
        }
    }
    return false;
}

std::string describe(const Field& f, std::uint32_t bits) {
    char buf[64];
    switch (f.kind) {
        case Kind::boolean: return (bits & 0xFF) ? "on" : "off";
        case Kind::u16: std::snprintf(buf, sizeof buf, "%u", bits & 0xFFFF); return buf;
        case Kind::u32: std::snprintf(buf, sizeof buf, "%u", bits); return buf;
        case Kind::i32: std::snprintf(buf, sizeof buf, "%d", static_cast<std::int32_t>(bits)); return buf;
        case Kind::f32: {
            float v;
            std::memcpy(&v, &bits, 4);
            std::snprintf(buf, sizeof buf, "%g", v);
            return buf;
        }
        case Kind::enumeration:
            for (std::uint8_t i = 0; i < f.value_count; ++i)
                if (f.values[i].value == static_cast<std::int32_t>(bits)) return f.values[i].name;
            std::snprintf(buf, sizeof buf, "%d", static_cast<std::int32_t>(bits));
            return buf;
    }
    return "?";
}

void load() {
    std::set<std::string> known;
    for (const Field& f : kFields) {
        const std::string key = game_key(f.path);
        known.insert(key);
        const std::optional<std::string> text = bootytrap::settings_file::value(key);
        if (!text) continue;
        if (managed(f.path)) {
            BT_WARN("title settings", "settings.toml %s: not a setting, it follows video.resolutionFullscreen\n",
                    key.c_str());
            continue;
        }
        std::uint32_t bits = 0;
        if (!parse(f, *text, bits)) {
            std::string choices;
            for (std::uint8_t i = 0; i < f.value_count; ++i) choices += (i ? ", " : " (") + std::string(f.values[i].name);
            if (!choices.empty()) choices += ")";
            BT_WARN("title settings", "settings.toml %s = %s: not a value of this field%s, left to the game\n",
                    key.c_str(), text->c_str(), choices.c_str());
            continue;
        }
        g_overrides.push_back({&f, bits, *text});
    }
    // [game] keys that are no field of the block (a typo, or a member the game does not have)
    for (const auto& [key, text] : bootytrap::settings_file::contents().values)
        if (key.substr(0, 5) == "game." && !known.count(key))
            BT_WARN("title settings", "settings.toml %s: no such setting in the title's settings block\n", key.c_str());
}

// The title's first apply is the boot's: settings.toml's [game] goes into that block only, so the game owns the
// values afterwards (a change it makes comes back to the file through set_hook)
void RT_CALLBACK apply_hook(void* manager, void* block, std::uint32_t flag) {
    if (g_applies.fetch_add(1, std::memory_order_relaxed) == 0) {
        auto* b = static_cast<std::uint8_t*>(block);
        for (const Override& o : g_overrides) {
            std::uint8_t* at = b + o.field->offset;
            std::uint32_t was = 0;
            std::memcpy(&was, at, width(o.field->kind));
            if (was != o.bits)
                BT_INFO("title settings", "%s: %s -> %s\n", o.field->path, describe(*o.field, was).c_str(),
                        describe(*o.field, o.bits).c_str());
            std::memcpy(at, &o.bits, width(o.field->kind));
        }
        if (!g_overrides.empty())
            BT_INFO("title settings", "%zu setting(s) from settings.toml [game] in the boot's settings apply\n",
                    g_overrides.size());
    }
    ui_plane_policy(*static_cast<Block*>(block));
    g_apply(manager, block, flag);
    note_pacing(*static_cast<const Block*>(block));
}

// The value as TOML text for settings.toml
std::string toml_value(const Field& f, std::uint32_t bits) {
    switch (f.kind) {
        case Kind::boolean: return (bits & 0xFF) ? "true" : "false";
        case Kind::enumeration:
            for (std::uint8_t i = 0; i < f.value_count; ++i)
                if (f.values[i].value == static_cast<std::int32_t>(bits)) return "\"" + std::string(f.values[i].name) + "\"";
            return describe(f, bits);
        default: return describe(f, bits);
    }
}

// A changed block from the game: its fields that differ from the current block go back into settings.toml's [game]
// (every system.* field; a profile field only when the file sets it, the game's profile save keeps the others)
void RT_CALLBACK set_hook(void* manager, void* block) {
    const auto* now = static_cast<const std::uint8_t*>(manager) + kCurrentBlock;
    const auto* next = static_cast<const std::uint8_t*>(block);
    std::vector<std::pair<std::string, std::string>> changed;
    for (const Field& f : kFields) {
        const std::size_t n = width(f.kind);
        if (managed(f.path) || unread(f.path) || std::memcmp(now + f.offset, next + f.offset, n) == 0) continue;
        std::string_view path = f.path;
        const bool system = path.substr(0, 7) == "system.";
        if (!system && !bootytrap::settings_file::value(game_key(path))) continue;
        if (system) path.remove_prefix(7);
        std::uint32_t was = 0, bits = 0;
        std::memcpy(&was, now + f.offset, n);
        std::memcpy(&bits, next + f.offset, n);
        BT_INFO("title settings", "%s: %s -> %s (from the game, written to settings.toml)\n", f.path,
                describe(f, was).c_str(), describe(f, bits).c_str());
        changed.emplace_back(std::string(path), toml_value(f, bits));
    }
    if (!changed.empty()) bootytrap::settings_file::write_values("game", changed);
    g_set(manager, block);
    note_pacing(*static_cast<const Block*>(block));
}

}  // namespace

bool ui_plane() { return g_ui_plane.load(std::memory_order_relaxed); }

std::uint32_t frame_rate_limit() { return g_frame_rate_limit.load(std::memory_order_relaxed); }
std::uint32_t vsync() { return g_vsync.load(std::memory_order_relaxed); }

void install(std::uint8_t* base) {
    load();
#ifdef _WIN32
    if (!g_overrides.empty())
        BT_WARN("title settings", "%zu [game] setting(s) not applied: the native runtime only\n", g_overrides.size());
#else
    const auto hook = [&](std::uint32_t rva, const std::uint8_t* entry, std::size_t len, std::uintptr_t with,
                          const char* name) -> std::uintptr_t {
        std::uintptr_t original = 0;
        if (bt_host_detour(reinterpret_cast<std::uintptr_t>(base) + rva, entry, len, with, &original) != 0 || !original) {
            BT_ERROR("title settings", "%s at RVA 0x%x not hooked\n", name, rva);
            return 0;
        }
        return original;
    };
    g_apply = reinterpret_cast<Apply>(hook(kApplyRva, kApplyEntry, sizeof(kApplyEntry),
                                           reinterpret_cast<std::uintptr_t>(&apply_hook), "frame_settings_mgr_apply"));
    if (g_apply && !g_overrides.empty())
        BT_INFO("title settings", "%zu [game] setting(s) for the boot's settings apply\n", g_overrides.size());
    if (bootytrap::settings_file::location())
        g_set = reinterpret_cast<Set>(hook(kSetRva, kSetEntry, sizeof(kSetEntry),
                                           reinterpret_cast<std::uintptr_t>(&set_hook), "settings_mgr_set"));
    g_image = base;
    g_upscaler_update = reinterpret_cast<UpscalerUpdate>(hook(kUpscalerUpdateRva, kUpscalerUpdateEntry,
                                                              sizeof(kUpscalerUpdateEntry),
                                                              reinterpret_cast<std::uintptr_t>(&upscaler_update_hook),
                                                              "the upscaler update"));
#endif
}

}  // namespace rt::title_settings
