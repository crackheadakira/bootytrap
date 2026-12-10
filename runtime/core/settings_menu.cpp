#include "core/settings_menu.h"

#include <algorithm>
#include <cctype>
#include <string_view>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <cerrno>
#include <cstring>

#include "core/log.h"
#include "core/title_settings_block.h"
#include "os/window.h"
#include "os/win32_types.h"

#ifndef _WIN32
extern "C" int bt_host_detour(std::uintptr_t target, const std::uint8_t* displaced, std::size_t len, std::uintptr_t hook,
                              std::uintptr_t* original);
#endif

namespace rt::settings_menu {

#ifndef _WIN32
namespace {

using namespace rt::title_settings;

constexpr std::uint32_t joaat(const char* s) {
    std::uint32_t h = 0;
    for (; *s; ++s) {
        h += static_cast<unsigned char>(*s);
        h += h << 10;
        h ^= h >> 6;
    }
    h += h << 3;
    h ^= h >> 11;
    return h + (h << 15);
}

// Tabs (settings_page_add_tab: id, name, page, layout); a tab's bar shows the text of its page id
constexpr std::uint32_t kControlsTab = 0x1B243ADF;  // the title's first tab
constexpr std::uint32_t kGraphicsTab = 0x7A62CA2D;  // joaat("Graphics"), named by the title, never added
constexpr std::uint32_t kGraphicsName = 0xBC098ED9;  // joaat("graphics")
constexpr std::uint32_t kGraphicsPage = 0x9A46CDB1;  // also its members' section
constexpr std::uint32_t kVideoTab = joaat("Video");
constexpr std::uint32_t kVideoName = joaat("video");
constexpr std::uint32_t kVideoPage = joaat("video");
constexpr std::uint32_t kDefaultLayout = 0xE4DF46D5;
constexpr std::uint32_t kAdvancedSection = joaat("advanced");
constexpr std::uint32_t kHidden = 0;  // no tab

// RVAs, entry bytes checked by the host's detour
constexpr std::uint32_t kAddTabRva = 0x23A5790;  // settings_page_add_tab(vm, &id, name, page, layout)
constexpr std::uint8_t kAddTabEntry[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56,
                                         0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x40};
constexpr std::uint32_t kWalkRva = 0x239DEB0;  // the row walk's per-member callback(context, reference)
constexpr std::uint8_t kWalkEntry[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
                                       0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x38};
// Attribute ids are numbers the title hands out at start-up, kept in these globals
constexpr std::uint32_t kAttrTabRva = 0x98D5380, kAttrSectionRva = 0x98D5374;
// A number row's range: u32 rows read min/max/step from these, i32 and enum rows from the next three (their range
// readers, row vtable slot 7: 0x1423A4410, 0x1423A4B80, 0x1423A3550); rows read them again whenever they update
constexpr std::uint32_t kAttrMinRva = 0x98D4AC0, kAttrMaxRva = 0x98D4AC4, kAttrStepRva = 0x98D4AD0;
constexpr std::uint32_t kAttrIMinRva = 0x98D4AB8, kAttrIMaxRva = 0x98D4ABC, kAttrIStepRva = 0x98D4AD4;
// settings_page_value_changed(page, value address): a row's value changed in the page's edited block
constexpr std::uint32_t kValueChangedRva = 0x23A7A20;
constexpr std::uint8_t kValueChangedEntry[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53};
constexpr std::ptrdiff_t kBlockInPage = 0x10;  // the page's edited block
// The start screen's Triangle ("Account Picker") opens the Settings app instead: its handler (node update, the call
// returning to 0x1427ED6F6) asks the active player's account service, 0x143DCC850(user) -> busy; the Settings app is
// launched as the pause menu launches it (test38: app 0x72417E17, "entry" 0x01C46AD2 = the opening app pause_menu,
// params +0x18 = 0xD174B801), with the app open at the start screen, boot_flow, as the opener
constexpr std::uint32_t kAccountServiceRva = 0x3DCC850;
constexpr std::uint8_t kAccountServiceEntry[] = {0x56, 0x48, 0x83, 0xEC, 0x20, 0x89, 0xCE};
constexpr std::uint32_t kStartScreenTriangleReturnRva = 0x27ED6F6;
constexpr std::uint32_t kAppManagerRva = 0x999ABD8;   // the app manager (global)
constexpr std::uint32_t kLaunchAppRva = 0x23098A0;    // launch_app(manager, app hash, entry hash, &params, byte)
constexpr std::uint32_t kLaunchParamsRva = 0x2309DB0;  // params(&params, context): 0x18 zero bytes, context at +0x18
constexpr std::uint32_t kSettingsApp = 0x72417E17;  // settings_menu
constexpr std::uint32_t kSettingsLaunchParam = 0xD174B801;
constexpr std::uint32_t kBootFlowApp = 0xBAAB6434;  // boot_flow: the start screen's app
constexpr std::uint32_t kAccountPickerText = 0x52F60F96;  // the start screen's "Account Picker" prompt

// Ids of ours answered with the title's own text where it has one, so they follow the game's language (ids from the
// pt-BR text dump; names where joaat found them); ours stays the fallback should the title's come back empty
struct TextRedirect {
    std::uint32_t ours, title;
};
constexpr TextRedirect kTextRedirects[] = {
    {kAccountPickerText, 0xDA7BC039},  // IB_SETTINGS, the prompt bar's "Settings"
    {joaat("video"), 0x25DAFF82},      // "Video" (the Video tab's page id and its section)
    {joaat("advanced"), 0x87104D67},   // "Advanced"
};
// Every app launch goes through this: launch(manager, app, entry, &params, byte, byte); each is logged (which app,
// entry and context the title uses where, e.g. for Settings from the pause menu)
constexpr std::uint32_t kLaunchCoreRva = 0x23098C0;
// Diagnostics for the start screen's Settings (drawn from the pause menu, not from the start screen): an app's screen
// open, app_screen_open(app, layout, flag) -> ok (app +0x50 its flow, +0x58 its screen), and the UI context it makes,
// context_create(ui system, &out, &type, flow)
constexpr std::uint32_t kScreenOpenRva = 0x1DBC0F0;
constexpr std::uint8_t kScreenOpenEntry[] = {0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x40};
constexpr std::uint32_t kContextCreateRva = 0x4043570;
// The UI context table (getter) and its walker, walk(table, visitor): under the table's lock, visitor +0x50
// (aligned storage, context) per context, stopping at true. A context: type +0x14C, flags +0x12F8 (bit 4 gone)
// queue_element(context, element): an element waiting to join a context's list (context +0x1300). Logged with the
// title return addresses on the stack for the Settings context: the path from "Settings opened" to its layout
constexpr std::uint32_t kQueueElementRva = 0x5359DA0;
constexpr std::uint8_t kQueueElementEntry[] = {0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x83,
                                               0xBA, 0x80, 0x00, 0x00, 0x00, 0x00};
constexpr std::uint32_t kSettingsContextType = 0x2E95BA1E;
// flow_update(flow, dt): one app flow's frame (screen transitions; skipped unless +0x118 holds, flow_gate(flow) is
// true and +0x11A is clear). Counted for the Settings app's flow (app +0x50)
constexpr std::uint32_t kFlowUpdateRva = 0x45E570;
constexpr std::uint8_t kFlowUpdateEntry[] = {0x56, 0x48, 0x83, 0xEC, 0x30, 0xC5, 0xF8, 0x29, 0x74, 0x24, 0x20};
constexpr std::uint32_t kFlowGateRva = 0x45E5D0;
// busy_push() / busy_pop(): a scoped "busy" section (per-thread stack, thread block +0x408) counted in a global; while
// it is not 0, UI screen transitions do not advance their time (flow transition update 0x14402E340)
constexpr std::uint32_t kBusyPushRva = 0xB5B6B0;
constexpr std::uint8_t kBusyPushEntry[] = {0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30};
constexpr std::uint32_t kBusyPopRva = 0xB5B6F0;
constexpr std::uint8_t kBusyPopEntry[] = {0x56, 0x57, 0x48, 0x83, 0xEC, 0x28};
constexpr std::uint32_t kBusyCountRva = 0x71B6334;
// transition_update(transition, dt, &out, owner): a flow's screen transition (flow +0xE8). Its handle (+0x14 index,
// +0x18 table of 0xC0-byte slots: +8 outgoing screen, +0x10 incoming; a screen's state +0x58, 0 not started) and
// elapsed time (+8); the incoming screen starts once the outgoing one is out of the way or the elapsed time reaches
// both screens' durations (screen_duration(screen +0x40)), or at once when transition_immediate(index, table)
constexpr std::uint32_t kTransitionUpdateRva = 0x402E340;
constexpr std::uint8_t kTransitionUpdateEntry[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
                                                   0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x68};
constexpr std::uint32_t kScreenDurationRva = 0x57D9DD0;
// screen_ready(controller): a screen builds its layout once ready; it waits while the element its key-5 entry names
// (controller +0x148 count / +0x150 table: {element id, object}) is in that object's element map (+0x778/+0x780) and
// not idle (element +0x200 state 0 and +0x244 set). map_find(count, table, key) -> slot (group << 4 | index), -1
constexpr std::uint32_t kScreenReadyRva = 0x57E5680;
constexpr std::uint8_t kScreenReadyEntry[] = {0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x38};
constexpr std::uint32_t kScreenBlockedRva = 0x57E57C0;  // (count, table, 5) -> blocked
// screen_ready_any(controller): the non-virtual dispatcher every screen start uses (mov rax,[rcx]; mov rax,[rax+48h];
// jmp rax), so controllers of any class that answer "not ready" are seen
constexpr std::uint32_t kScreenReadyAnyRva = 0x57E55E0;
constexpr std::uint8_t kScreenReadyAnyEntry[] = {0x48, 0x8B, 0x01, 0x48, 0x8B, 0x40, 0x48};
constexpr std::uint32_t kMapFindRva = 0x57E5870;
constexpr std::uint32_t kTransitionImmediateRva = 0x599B890;
constexpr std::uint32_t kContextTableRva = 0x11407A0;
constexpr std::uint32_t kContextWalkRva = 0x2A812B0;
constexpr std::uint8_t kContextCreateEntry[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
                                                0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x38};
constexpr std::uint8_t kLaunchCoreEntry[] = {0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x70};

// The resolution picker's values: one per mode, each also the text id of its name ("2560 x 1440")
constexpr std::uint32_t kResolutionBase = 0x42540000;
constexpr std::uint32_t kAttrLabelRva = 0x98D5348;  // a row's label text id
// A row's kind (row base 0x1423A4E10: byte kind, word at +4): kind 1 makes the slider template 0x80F3187A, which float
// members get by default; integer members without it get the stepper that shows "n / count" (test62: 385 / 1921).
// The game's own integer sliders (camera sensitivities) answer kind 1, word 0
constexpr std::uint32_t kAttrKindRva = 0x98D5378;
constexpr std::uint32_t kSliderKind[2] = {1, 0};
// Kind 2: the stepper, as the quality enum rows get by default (template 0xE87016BD, word 0xFF1C2A78 that the row maker
// gives them); the title's data gives two quality members the slider, which shows them without their value (test64)
constexpr std::uint32_t kStepperKind[2] = {2, 0xFF1C2A78};
constexpr std::uint32_t kAttrHelpRva = 0x98D534C;   // a row's help text id (row base 0x1423A4E10: label +0x1C, help +0x20)
// Choice rows: a number row stepping through values of ours, each also the text id of its name; place i's choice j is
// kChoiceBase + i * 0x100 + j
constexpr std::uint32_t kChoiceBase = 0x42600000;
// The title's one text find, text_find(&table, hash, exact, handle) -> entry: TheText's lookup and the text handles
// UI elements keep both end in it
constexpr std::uint32_t kTextFindRva = 0x37580D0;
constexpr std::uint8_t kTextFindEntry[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54,
                                           0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x78};
constexpr std::uint32_t kAnyTableRva = 0xAB444D8;   // the "any table" id, loaded while the title's tables are
constexpr std::uint32_t kHandleSetRva = 0x9B30D0;   // (handle's table ref, table id, 0): a handle's table
constexpr std::uint32_t kSettingsOpenRva = 0x78AEF40;  // the Settings page's view model while it is open
// The Settings rows' pool (0x90 bytes a row) is made by this function with the size the title's pool table gives
// name hash 0xB74AE5DD; a row past it is an int3 (test32: the Graphics tab's 62 rows). The table: global ->
// {+8 buckets, +0x10 bucket count}, nodes {u32 hash, u32 size, next at +8}
constexpr std::uint32_t kRowPoolInitRva = 0x5B03840;
constexpr std::uint8_t kRowPoolInitEntry[] = {0x56, 0x57, 0x48, 0x83, 0xEC, 0x28};
constexpr std::uint32_t kPoolTableRva = 0xABBEEF0;
constexpr std::uint32_t kRowPoolHash = 0xB74AE5DD;
constexpr std::uint32_t kRowPoolSize = 512;
// The walked block is the Settings page's edited copy: page +0x10, the walk's rows object at page +0x1008
constexpr std::ptrdiff_t kBlockFromRows = 0x10 - 0x1008;

struct Range {
    bool set = false;
    std::int32_t min = 0, max = 0, step = 0;  // the title's integer slider attributes
};

// A choice row's values: what goes into the member, and its name
struct Choice {
    std::int32_t value;
    const char* text;
};
struct Choices {
    const Choice* items;
    std::size_t count;
    const char* suffix = "";  // after the number of a value the list does not name (the block's current one)
    bool any_nonzero = false;  // the member is read as zero or not: "On" keeps a non-zero value, else writes `on`
    std::int32_t on = 0;
};

// The game's target frame rate (0x142241FD0): the limit when it is not 0, else the display's refresh rate divided by
// vSync (a swap interval), and 30 with vSync 0 or no refresh rate. There is no "unlimited".
constexpr Choice kFrameRateItems[] = {{0, "Auto"},     {30, "30 FPS"},  {40, "40 FPS"},  {45, "45 FPS"},
                                      {50, "50 FPS"},  {60, "60 FPS"},  {75, "75 FPS"},  {90, "90 FPS"},
                                      {100, "100 FPS"}, {120, "120 FPS"}, {144, "144 FPS"}, {165, "165 FPS"},
                                      {240, "240 FPS"}};
constexpr Choice kVSyncItems[] = {{0, "Off"}, {1, "On"}, {2, "Half Refresh Rate"}};
// fsrQuality is only read as zero or not (its stock value is 2)
constexpr Choice kFsrItems[] = {{0, "Off"}, {1, "On"}};
// scalingMode: the render size is the output size times the mode's fraction, per axis (0x1407B4E10 -> 0x143E3FBF0)
constexpr Choice kRenderScaleItems[] = {{1, "50%"},  {2, "67%"},  {3, "75%"},   {4, "80%"},   {5, "83%"},   {6, "88%"},
                                        {7, "90%"},  {8, "92%"},  {9, "93%"},   {10, "97%"},  {0, "100%"},  {11, "125%"},
                                        {12, "150%"}, {13, "175%"}, {14, "200%"}, {15, "250%"}};
constexpr Choices kFrameRateChoices{kFrameRateItems, std::size(kFrameRateItems), " FPS"};
constexpr Choices kVSyncChoices{kVSyncItems, std::size(kVSyncItems)};
constexpr Choices kFsrChoices{kFsrItems, std::size(kFsrItems), "", true, 2};
constexpr Choices kRenderScaleChoices{kRenderScaleItems, std::size(kRenderScaleItems)};

struct Place {
    std::uint16_t offset;  // in the block
    const char* name;      // for the log
    std::uint32_t tab;     // kHidden takes a member off its tab
    std::uint32_t section;
    Range range;
    const char* label = nullptr;  // nullptr: made from the member's name
    bool picker = false;          // the resolution picker (its row steps through the display's modes)
    const Choices* choices = nullptr;  // a choice row
    std::uint16_t target = 0;  // the member a choice row writes (0: its own); another's row hosts an enum's choices,
                               // as an enum row shows only "n / count" and a row's kind follows its member's type
    const char* help = nullptr;
    std::uint8_t kind = 0;  // answers the kind attribute: 1 slider (integer members), 2 stepper
};

#define SYS(part, member) \
    static_cast<std::uint16_t>(offsetof(Block, system) + offsetof(System, part) + offsetof(decltype(System::part), member))
#define SYS2(part, sub, member)                                                                                       \
    static_cast<std::uint16_t>(offsetof(Block, system) + offsetof(System, part) + offsetof(decltype(System::part), sub) + \
                               offsetof(decltype(decltype(System::part)::sub), member))

// Only members the title's code reads (docs/title_settings.md, "Which settings do something")
const Place kPlaces[] = {
    // Video
    {SYS2(video, resolutionFullscreen, width), "video.resolutionFullscreen.width", kVideoTab, kVideoPage, {}, "Resolution", true},
    // the height's row (the picker sets the height) hosts the render scale
    {SYS2(video, resolutionFullscreen, height), "video.resolutionFullscreen.height", kVideoTab, kVideoPage, {},
     "Render Scale", false, &kRenderScaleChoices, SYS(advancedGraphics, scalingMode),
     "The 3D resolution as a share of the output resolution, per axis. Above 100% renders larger and scales down."},
    {SYS(video, frameRateLimit), "video.frameRateLimit", kVideoTab, kVideoPage, {}, "Frame Rate Limit", false,
     &kFrameRateChoices, 0,
     "The frame rate the game paces itself to. Auto follows the display: its refresh rate divided by the VSync "
     "setting, and 30 FPS with VSync off."},
    {SYS(video, vSync), "video.vSync", kVideoTab, kVideoPage, {}, "VSync", false, &kVSyncChoices, 0,
     "On: each frame waits for the display's refresh. Half Refresh Rate: every other refresh (Auto frame rate then "
     "paces to half the refresh rate)."},
    {SYS(video, tripleBuffered), "video.tripleBuffered", kVideoTab, kVideoPage, {}, "Triple Buffering"},
    {SYS(graphics, fsrQuality), "graphics.fsrQuality", kVideoTab, kVideoPage, {}, "FSR", false, &kFsrChoices, 0,
     "AMD FidelityFX Super Resolution. The game reads this setting as on or off only."},
    {SYS(advancedGraphics, scalingMode), "advancedGraphics.scalingMode", kHidden, 0, {}},  // shown as Render Scale
    // Graphics: the title's own members (placed only for their labels, which the console text tables lack)
#define GFX(member, label) {SYS(graphics, member), "graphics." #member, kGraphicsTab, kGraphicsPage, {}, label}
    GFX(gamma, "Gamma"),
    GFX(ambientLightingQuality, "Ambient Lighting"),
    GFX(directionalShadowQuality, "Sun Shadows"),
    GFX(globalIlluminationQuality, "Global Illumination"),
    GFX(hairQuality, "Hair"),
    GFX(lightingQuality, "Lighting"),
    GFX(localShadowQuality, "Local Light Shadows"),
    GFX(mirrorQuality, "Mirrors"),
    GFX(particleQuality, "Particles"),
    GFX(reflectionQuality, "Reflections"),
    GFX(subsurfaceScatterQuality, "Subsurface Scattering"),
    GFX(taa, "Anti-Aliasing (TAA)"),
    GFX(tessellation, "Tessellation"),
#undef GFX
    // Graphics: the title's members nothing reads come off it
    {SYS(graphics, graphicsQualityPreset), "graphics.graphicsQualityPreset", kHidden, 0, {}},
    {SYS(graphics, textureQuality), "graphics.textureQuality", kHidden, 0, {}},
    {SYS(graphics, volumetricsQuality), "graphics.volumetricsQuality", kHidden, 0, {}},
    {SYS(graphics, waterQuality), "graphics.waterQuality", kHidden, 0, {}},  // tagged Graphics too (test64)
    {SYS(graphics, m_c46ab757), "graphics.0xc46ab757", kHidden, 0, {}},
    {SYS(graphics, m_64c0d88e), "graphics.0x64c0d88e", kHidden, 0, {}},
    // Graphics, Advanced section
#define ADV(member, ...) {SYS(advancedGraphics, member), "advancedGraphics." #member, kGraphicsTab, kAdvancedSection, {__VA_ARGS__}}
#define ADV_STEPPER(member)                                                                                           \
    {SYS(advancedGraphics, member), "advancedGraphics." #member, kGraphicsTab, kAdvancedSection, {}, nullptr, false,   \
     nullptr, 0, nullptr, 2}
#define ADV_SLIDER(member, ...)                                                                                       \
    {SYS(advancedGraphics, member), "advancedGraphics." #member, kGraphicsTab, kAdvancedSection, {__VA_ARGS__},      \
     nullptr, false, nullptr, 0, nullptr, 1}
    ADV(alphaTransmission),
    ADV_STEPPER(bvhQuality),
    ADV(damageModelsEnabled),
    ADV(decalQuality),
    {SYS(advancedGraphics, decorationResolutionShift), "advancedGraphics.decorationResolutionShift", kGraphicsTab,
     kAdvancedSection, {true, 0, 3, 1}, "Decoration Resolution Shift", false, nullptr, 0,
     "Halves the decoration render targets per step: 0 = 2048, 1 = 1024, 2 = 512, 3 = 256 pixels.", 1},
    ADV(deepsurfaceQuality),
    ADV(directionalScreenSpaceShadowQuality),
    ADV(furDisplayQuality),
    ADV(hairSimulationQuality),
    ADV(lodScale),
    ADV(smallCullThreshold),
    ADV_SLIDER(maxTexUpgradesPerFrame, true, 1, 64, 1),
    ADV(textureStreamingQuality),
    ADV_SLIDER(lensFlaresScreenResDivExponent, true, 0, 4, 1),
    ADV(motionBlur),
    ADV(motionBlurLimit),
    ADV(motionBlurScale),
    ADV(particleLightingQuality),
    ADV(pedPropMaxTextureQuality),
    ADV(rtDirectionalShadows),
    ADV(rtLocalShadows),
    ADV(rtDynamicShadows),
    ADV(shadowAlphaShadowQuality),
    ADV(shadowAlphaTintedShadows),
    ADV(shadowGrassShadows),
    ADV(shadowParticleShadows),
    ADV(shadowSoftShadows),
    ADV(sharpenEnabled),
    ADV(terrainQuality),
    ADV(treeQuality),
    ADV(treeTessellationEnabled),
    ADV(imposterQuality),
    ADV(vehicleLodBias),
    ADV(vehicleMaxTextureQuality),
    ADV_SLIDER(vehicleHDCount),
    ADV(volumetricsLightingQuality),
    ADV(volumetricsRaymarchQuality),
    ADV(volumetricsRaymarchResolutionUnclamped),
    ADV(waterLightingQuality),
    ADV_SLIDER(waterReflectionResX, true, 128, 2048, 128),
    ADV_SLIDER(waterReflectionResY, true, 128, 2048, 128),
    ADV_STEPPER(waterSimulationQuality),
    ADV(waterTessellationQuality),
    ADV(weaponMaxTextureQuality),
    ADV(worldHeightShadowQuality),
    ADV(vrsEnabled),
    ADV(timecycleQuality),
    ADV(manualMipBias),
#undef ADV
#undef ADV_SLIDER
#undef ADV_STEPPER
    {SYS(physics, quality), "physics.quality", kGraphicsTab, kAdvancedSection, {}, "Physics Quality"},
};
#undef SYS
#undef SYS2

std::uint8_t* g_base = nullptr;
using AddTab = void(RT_CALLBACK*)(void* vm, const std::uint32_t* id, std::uint32_t name, std::uint32_t page,
                                  std::uint32_t layout);
using Walk = std::uint64_t(RT_CALLBACK*)(void* context, void** reference);
AddTab g_add_tab = nullptr;
Walk g_walk = nullptr;

std::uint32_t attr(std::uint32_t rva) { return *reinterpret_cast<const std::uint32_t*>(g_base + rva); }

// A member's attribute object, as the title's: a vtable of has(id), get(id) -> value pointer, and a third slot
struct AttrObject;
using Has = bool(RT_CALLBACK*)(AttrObject*, std::uint32_t);
using Get = void*(RT_CALLBACK*)(AttrObject*, std::uint32_t);
using Third = std::uint64_t(RT_CALLBACK*)(AttrObject*);
struct AttrVtable {
    Has has;
    Get get;
    Third third;
};
struct AttrObject {
    const AttrVtable* vtable;
    const Place* place;
    AttrObject* original;  // the member's own, or null
    std::int32_t tab[2];   // the walk compares both
    std::uint32_t section;
    std::uint32_t test_kind[2] = {0, 0};  // experiment: a value-name list of the title's for an enum row
};

// Structure members holding members placed here: the walk does not go into a structure whose own tab attribute names
// another tab (system.video, system.advancedGraphics do), so ours answers "no tab" for them
struct Holder {
    std::uint16_t offset;
    std::uint16_t size;
};
const Holder kHolders[] = {
    {static_cast<std::uint16_t>(offsetof(Block, system)), sizeof(System)},
    {static_cast<std::uint16_t>(offsetof(Block, system) + offsetof(System, graphics)), sizeof(Graphics)},
    {static_cast<std::uint16_t>(offsetof(Block, system) + offsetof(System, advancedGraphics)), sizeof(AdvancedGraphics)},
    {static_cast<std::uint16_t>(offsetof(Block, system) + offsetof(System, video)), sizeof(Video)},
    {static_cast<std::uint16_t>(offsetof(Block, system) + offsetof(System, video) + offsetof(Video, resolutionFullscreen)),
     sizeof(UiResolution)},
    {static_cast<std::uint16_t>(offsetof(Block, system) + offsetof(System, physics)), sizeof(Physics)},
};
const Place kHolderPlace{0, "structure", kHidden, 0, {}};  // its object answers no tab at all

std::vector<std::uint32_t> g_label_ids;  // per kPlaces entry
std::vector<std::uint32_t> g_help_ids;   // per kPlaces entry, two words each ({id, 0}); id 0: no help
std::unordered_map<std::uint32_t, std::string> g_texts;  // our text ids -> UTF-8

void* ours(AttrObject* o, std::uint32_t id) {
    if (o->place == &kHolderPlace) return nullptr;  // see attr_get
    if (id == attr(kAttrTabRva)) return o->tab;
    if (id == attr(kAttrSectionRva)) return o->place->tab == kHidden ? nullptr : &o->section;
    if (id == attr(kAttrLabelRva) && o->place->tab != kHidden && !g_label_ids.empty())
        return &g_label_ids[static_cast<std::size_t>(o->place - kPlaces)];
    if (id == attr(kAttrKindRva) && o->test_kind[0]) return o->test_kind;
    if (id == attr(kAttrKindRva) && o->place->tab != kHidden && o->place->kind)
        return const_cast<std::uint32_t*>(o->place->kind == 1 ? kSliderKind : kStepperKind);
    if (id == attr(kAttrHelpRva) && o->place->tab != kHidden && o->place->help && !g_help_ids.empty())
        return &g_help_ids[static_cast<std::size_t>(o->place - kPlaces) * 2];
    return nullptr;
}
bool RT_CALLBACK attr_has(AttrObject* o, std::uint32_t id) {
    if (o->place == &kHolderPlace && id == attr(kAttrTabRva)) return false;
    if (ours(o, id)) return true;
    return o->original && o->original->vtable->has(o->original, id);
}
void* RT_CALLBACK attr_get(AttrObject* o, std::uint32_t id) {
    if (o->place == &kHolderPlace && id == attr(kAttrTabRva)) return nullptr;
    if (void* v = ours(o, id)) return v;
    return o->original ? o->original->vtable->get(o->original, id) : nullptr;
}
std::uint64_t RT_CALLBACK attr_third(AttrObject* o) {
    return o->original ? o->original->vtable->third(o->original) : 0;
}
const AttrVtable kAttrVtable{&attr_has, &attr_get, &attr_third};

// A text entry of ours, as the title's: vtable +8 (entry, index, record) writes the string at record +0x18
struct TextEntry;
using TextGet = bool(RT_CALLBACK*)(const TextEntry*, std::uint32_t, std::uint8_t*);
using TextOther = std::uint64_t(RT_CALLBACK*)(const TextEntry*);
struct TextVtable {
    TextOther slot0;
    TextGet get;
    TextOther rest[6];
};
struct TextEntry {
    const TextVtable* vtable;
    const char* text;
};
std::uint64_t RT_CALLBACK text_nothing(const TextEntry*) { return 0; }
bool RT_CALLBACK text_get(const TextEntry* e, std::uint32_t, std::uint8_t* record) {
    *reinterpret_cast<const char**>(record + 0x18) = e->text;
    return true;
}
const TextVtable kTextVtable{&text_nothing, &text_get, {&text_nothing, &text_nothing, &text_nothing, &text_nothing,
                                                        &text_nothing, &text_nothing}};
// A member's range, kept on its description for good (rows read it whenever they update): an object of ours in front
// of the member's own, answering the range attributes of the member's row kind and passing every other on
struct RangeObject {
    const AttrVtable* vtable;
    AttrObject* original;
    bool u32;  // u32 rows' attributes, else i32 and enum rows'
    std::int32_t min, max, step;
};
void* range_of(RangeObject* o, std::uint32_t id) {
    if (id == attr(o->u32 ? kAttrMinRva : kAttrIMinRva)) return &o->min;
    if (id == attr(o->u32 ? kAttrMaxRva : kAttrIMaxRva)) return &o->max;
    if (id == attr(o->u32 ? kAttrStepRva : kAttrIStepRva)) return &o->step;
    return nullptr;
}
bool RT_CALLBACK range_has(AttrObject* a, std::uint32_t id) {
    auto* o = reinterpret_cast<RangeObject*>(a);
    return range_of(o, id) || (o->original && o->original->vtable->has(o->original, id));
}
void* RT_CALLBACK range_get(AttrObject* a, std::uint32_t id) {
    auto* o = reinterpret_cast<RangeObject*>(a);
    if (void* v = range_of(o, id)) return v;
    return o->original ? o->original->vtable->get(o->original, id) : nullptr;
}
std::uint64_t RT_CALLBACK range_third(AttrObject* a) {
    auto* o = reinterpret_cast<RangeObject*>(a);
    return o->original ? o->original->vtable->third(o->original) : 0;
}
const AttrVtable kRangeVtable{&range_has, &range_get, &range_third};

// Puts (or updates) a range object on a description; the member type picks the attributes. UI thread only.
void keep_range(AttrObject** description, std::int32_t min, std::int32_t max, std::int32_t step) {
    static std::unordered_map<AttrObject**, RangeObject*> objects;
    const std::uint8_t type = reinterpret_cast<const std::uint8_t*>(description)[0x1C];
    if (type != 5 && type != 6 && type != 14) return;
    RangeObject*& o = objects[description];
    if (!o) {
        o = new RangeObject{&kRangeVtable, *description, type == 6, 0, 0, 1};
        *description = reinterpret_cast<AttrObject*>(o);
    }
    o->min = min;
    o->max = max;
    o->step = step;
}

// The resolution picker: the display's fullscreen sizes, largest first, built at the first walk
struct Resolution {
    std::uint32_t width, height;
};
std::vector<Resolution> g_modes;
std::vector<std::string> g_mode_texts;
std::vector<TextEntry> g_mode_entries;
std::atomic<std::size_t> g_mode_count{0};  // entries the text find may answer
std::uint32_t g_resolution_value = 0;      // the picker row's value: kResolutionBase + its mode

void build_modes(std::uint32_t current_width, std::uint32_t current_height) {
    if (!g_modes.empty()) return;
    std::vector<rt::os::window::Display> displays;
    rt::os::window::displays(displays);
    const std::uint32_t on = rt::os::window::title_display();
    const rt::os::window::Display* display = nullptr;
    for (const auto& d : displays)
        if (d.id == on || (!display && d.primary)) display = &d;
    if (!display && !displays.empty()) display = &displays.front();
    std::set<std::pair<std::uint32_t, std::uint32_t>, std::greater<>> sizes;
    if (display) {
        for (const auto& m : display->modes) sizes.insert({m.width, m.height});
        if (display->width) sizes.insert({display->width, display->height});
    }
    const std::size_t reported = sizes.size();
    if (reported < 3) {  // Wayland reports the native mode only: the common 16:9 sizes up to it
        const std::uint32_t top = display && display->height ? display->height : 2160;
        for (const auto& [w, h] : {std::pair{1280u, 720u}, {1600u, 900u}, {1920u, 1080u}, {2560u, 1440u}, {3200u, 1800u},
                                   {3840u, 2160u}})
            if (h <= top) sizes.insert({w, h});
    }
    if (current_width && current_height) sizes.insert({current_width, current_height});
    for (const auto& [w, h] : sizes) {
        g_modes.push_back({w, h});
        g_mode_texts.push_back(std::to_string(w) + " x " + std::to_string(h));
    }
    for (const std::string& t : g_mode_texts) g_mode_entries.push_back(TextEntry{&kTextVtable, t.c_str()});
    g_mode_count.store(g_mode_entries.size(), std::memory_order_release);
    BT_INFO("settings menu", "resolution picker: %zu size(s) (%zu reported by the display%s)\n", g_modes.size(), reported,
            reported < 3 ? ", common 16:9 sizes added" : "");
}

// A choice row's values and names, built at its first walk (with the block's current value if no choice names it)
// and fixed afterwards; `count` publishes them to the text find
struct ChoiceRow {
    std::vector<std::int32_t> values;
    std::vector<std::string> texts;
    std::vector<TextEntry> entries;
    std::atomic<std::size_t> count{0};
    std::uint32_t value = 0;  // the row's value: kChoiceBase + place * 0x100 + choice
};
ChoiceRow g_choice_rows[std::size(kPlaces)];

std::int32_t& member_at(std::uint8_t* block, std::uint16_t offset) {
    return *reinterpret_cast<std::int32_t*>(block + offset);
}

std::size_t choice_of(const Choices& c, const ChoiceRow& row, std::int32_t current) {
    for (std::size_t i = 0; i < row.values.size(); ++i)
        if (c.any_nonzero ? (row.values[i] != 0) == (current != 0) : row.values[i] == current) return i;
    return 0;
}

void build_choices(std::size_t place, std::int32_t current) {
    ChoiceRow& row = g_choice_rows[place];
    if (row.count.load(std::memory_order_relaxed)) return;
    const Choices& c = *kPlaces[place].choices;
    bool named = c.any_nonzero;
    for (std::size_t i = 0; i < c.count; ++i) {
        row.values.push_back(c.items[i].value);
        row.texts.emplace_back(c.items[i].text);
        named |= c.items[i].value == current;
    }
    if (!named) {
        row.values.push_back(current);
        row.texts.push_back(std::to_string(current) + c.suffix);
    }
    for (const std::string& t : row.texts) row.entries.push_back(TextEntry{&kTextVtable, t.c_str()});
    row.count.store(row.entries.size(), std::memory_order_release);
}

const Place* find(std::ptrdiff_t offset) {
    for (const Place& p : kPlaces)
        if (p.offset == offset) return &p;
    return nullptr;
}

// The title's member descriptions are packed records in the image's read-only data: the page (or two: they are not
// aligned) holding the attribute-object pointer of a placed member is made writable the first time, and stays so
bool writable(void* at) {
    static std::mutex m;
    static std::set<std::uintptr_t> pages_ok;
    const std::uintptr_t first = reinterpret_cast<std::uintptr_t>(at) & ~std::uintptr_t{0xFFF};
    const std::uintptr_t last = (reinterpret_cast<std::uintptr_t>(at) + 7) & ~std::uintptr_t{0xFFF};
    std::lock_guard lock(m);
    for (std::uintptr_t page = first; page <= last; page += 0x1000) {
        if (pages_ok.count(page)) continue;
        // the image is the host's private mapping: made writable directly (copy on write), readable as before
        if (::mprotect(reinterpret_cast<void*>(page), 0x1000, PROT_READ | PROT_WRITE) != 0) {
            BT_WARN("settings menu", "member descriptions page %p: mprotect failed (%s)\n", reinterpret_cast<void*>(page),
                    std::strerror(errno));
            return false;
        }
        BT_INFO("settings menu", "member descriptions page %p made writable\n", reinterpret_cast<void*>(page));
        pages_ok.insert(page);
    }
    return true;
}

// Experiment (test68): which of the title's value-name lists (kind 2 words of its own rows; enum rows' first) names
// Ultra. Each enum row of ours gets its own list; every text lookup for a few seconds after the Graphics tab's walk is
// logged in order. The quality rows' own list (0xFF1C2A78) names Low, Medium, High only (test67)
constexpr std::uint32_t kTestWords[] = {0x01F18F0F, 0x2231D56F, 0x22B4796A, 0x377A0956, 0x387FF592, 0x56B259DD, 0x5921450D, 0x67DD521E, 0x74E0EBE7, 0x79022C54, 0x98D9A5D9, 0x9CCA8E4E, 0xA24F3F28, 0xC1277862, 0xCCFF35EE, 0xDC45AAB6, 0xE03A1339, 0xEA2FC3CD, 0xEC119C02, 0xF44FCCF6, 0xFE143EC0, 0xFE894D58, 0x022DBDED, 0x0FD5BEC6, 0x1296BFE5, 0x564FFABF, 0x67C0FFBB, 0x7355673D, 0x92C7E766, 0xA3D5AC32, 0xA8A46EE8, 0xADEA1E1F, 0xECADC2AA, 0xF68382E6, 0xAC589E61, 0x2A7224DB, 0x2D89E78A, 0x552216A9, 0x722F4266, 0x7DA3AB3B, 0x87AFA8A7, 0x9151659D, 0xA3310B3A, 0xAD763201, 0xD614855D};
std::unordered_map<const Place*, std::uint32_t> g_test_words;  // UI thread
std::atomic<long long> g_text_window_until{0};

std::uint32_t test_word(const Place* place) {
    if (const auto it = g_test_words.find(place); it != g_test_words.end()) return it->second;
    const std::size_t n = g_test_words.size();
    const std::uint32_t w = n < std::size(kTestWords) ? kTestWords[n] : 0;
    g_test_words[place] = w;
    BT_INFO("settings menu", "list test: %s gets list 0x%08x\n", place->name, w);
    return w;
}

// Diagnostics: every row the walk makes on the Video and Graphics tabs, as the title made it. The row maker
// (0x1423A1050(reference) -> row) is hooked to catch the row; its fields are read once the walk has finished it (row
// base 0x1423A4E10: label +0x1C, help +0x20, template +0x34, kind word +0x58; number rows: value, min, max, step from
// +0x68)
constexpr std::uint32_t kRowMakerRva = 0x23A1050;
constexpr std::uint8_t kRowMakerEntry[] = {0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20};
using RowMaker = void*(RT_CALLBACK*)(void** reference);
RowMaker g_row_maker = nullptr;
thread_local void* g_made_row = nullptr;

void* RT_CALLBACK row_maker_hook(void** reference) {
    void* row = g_row_maker(reference);
    g_made_row = row;
    return row;
}

std::uint64_t image_rva(const void* p);

void log_row(std::uint32_t tab, std::ptrdiff_t offset, const char* place, const std::uint8_t* row) {
    static std::atomic<unsigned> logged{0};
    if (!row || (tab != kVideoTab && tab != kGraphicsTab) || logged.fetch_add(1) >= 600) return;
    const auto u = [row](std::size_t at) { return *reinterpret_cast<const std::uint32_t*>(row + at); };
    BT_INFO("settings menu", "row on tab 0x%08x: block +0x%tx (%s): class title+0x%llx label 0x%08x help 0x%08x "
                             "template 0x%08x word 0x%08x numbers %d %d %d %d %d %d\n",
            tab, offset, place, static_cast<unsigned long long>(image_rva(*reinterpret_cast<void* const*>(row))),
            u(0x1C), u(0x20), u(0x34), u(0x58), static_cast<int>(u(0x68)), static_cast<int>(u(0x6C)),
            static_cast<int>(u(0x70)), static_cast<int>(u(0x74)), static_cast<int>(u(0x78)), static_cast<int>(u(0x7C)));
}

// The walk's callback for one member reference {member, structure, value}: for a member placed here, its description
// points at our attribute object while the title decides about it and makes its row, then back at its own
std::uint64_t walk_inner(void* context, void** reference, const Place** placed) {
    auto** ctx = static_cast<std::uint8_t**>(context);
    auto* member = static_cast<std::uint8_t*>(reference[0]);
    if (!member) return g_walk(context, reference);
    const std::uint8_t* block = ctx[3] + kBlockFromRows;
    const std::ptrdiff_t offset = static_cast<std::uint8_t*>(reference[2]) - block;
    static std::atomic<bool> first{true};
    if (first.exchange(false))
        BT_INFO("settings menu", "first walked member: value at block +0x%tx (the block is 0x%zx bytes)\n", offset,
                sizeof(Block));
    if (offset < 0 || offset >= static_cast<std::ptrdiff_t>(sizeof(Block))) return g_walk(context, reference);
    auto** description = *reinterpret_cast<AttrObject***>(member + 8);
    // the member's type: a structure starts where its first member does
    const bool structure = description && reinterpret_cast<const std::uint8_t*>(description)[0x1C] == 12;
    const Place* place = nullptr;
    if (structure) {
        for (const Holder& h : kHolders)
            if (h.offset == offset) place = &kHolderPlace;
    } else {
        place = find(offset);
    }
    const auto walked_tab = *reinterpret_cast<const std::uint32_t*>(&ctx[2]);
    if (structure && offset >= static_cast<std::ptrdiff_t>(offsetof(Block, system))) {
        // which structures of the system part carry a tab of their own (once per tab and structure)
        static std::mutex m;
        static std::set<std::pair<std::uint32_t, std::ptrdiff_t>> seen;
        std::lock_guard lock(m);
        if (seen.insert({walked_tab, offset}).second) {
            AttrObject* own = description ? *description : nullptr;
            const auto* tab = own ? static_cast<const std::int32_t*>(own->vtable->get(own, attr(kAttrTabRva))) : nullptr;
            BT_INFO("settings menu", "walk of tab 0x%08x: structure at block +0x%tx, own tab %s0x%08x%s\n", walked_tab,
                    offset, tab ? "" : "(none) ", tab ? static_cast<std::uint32_t>(tab[0]) : 0u,
                    place ? ", opened up" : "");
        }
    }
    if (!place) return g_walk(context, reference);
    *placed = place;
    if (!description || !writable(description)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            BT_WARN("settings menu", "%s: the member description at %p cannot be made writable, left to the title\n",
                    place->name, static_cast<void*>(description));
        return g_walk(context, reference);
    }
    void* walked[3] = {reference[0], reference[1], reference[2]};
    if (place->picker) {
        // the row steps through the modes in a value of ours; settings_page_value_changed writes the chosen mode
        const auto& v = reinterpret_cast<const Block*>(block)->system.video.resolutionFullscreen;
        build_modes(v.width, v.height);
        std::size_t at = 0;
        for (std::size_t i = 0; i < g_modes.size(); ++i)
            if (g_modes[i].width == v.width && g_modes[i].height == v.height) at = i;
        g_resolution_value = kResolutionBase + static_cast<std::uint32_t>(at);
        keep_range(description, static_cast<std::int32_t>(kResolutionBase),
                   static_cast<std::int32_t>(kResolutionBase + g_modes.size() - 1), 1);
        walked[2] = &g_resolution_value;
    } else if (place->choices) {
        // the row steps through the choices in a value of ours; settings_page_value_changed writes the chosen one
        const auto i = static_cast<std::size_t>(place - kPlaces);
        const std::uint16_t target = place->target ? place->target : place->offset;
        const std::int32_t current = member_at(const_cast<std::uint8_t*>(block), target);
        build_choices(i, current);
        ChoiceRow& row = g_choice_rows[i];
        const auto base = kChoiceBase + static_cast<std::uint32_t>(i << 8);
        row.value = base + static_cast<std::uint32_t>(choice_of(*place->choices, row, current));
        keep_range(description, static_cast<std::int32_t>(base),
                   static_cast<std::int32_t>(base + row.count.load(std::memory_order_relaxed) - 1), 1);
        walked[2] = &row.value;
    } else if (place->range.set) {
        keep_range(description, place->range.min, place->range.max, place->range.step);
    }
    AttrObject object{&kAttrVtable, place, *description, {static_cast<std::int32_t>(place->tab),
                                                          static_cast<std::int32_t>(place->tab)},
                      place->section};
    if (place->tab == kGraphicsTab && reinterpret_cast<const std::uint8_t*>(description)[0x1C] == 14) {
        if (const std::uint32_t w = test_word(place)) {
            object.test_kind[0] = 2;
            object.test_kind[1] = w;
        }
        g_text_window_until.store(std::chrono::steady_clock::now().time_since_epoch().count() +
                                      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                          std::chrono::seconds(4)).count(),
                                  std::memory_order_relaxed);
    }
    *description = &object;
    const std::uint64_t r = g_walk(context, walked);
    *description = object.original;
    static std::atomic<unsigned> logged{0};
    if (place != &kHolderPlace && logged.fetch_add(1) < 160)
        BT_INFO("settings menu", "walk of tab 0x%08x: %s at block +0x%tx: %s, walk returned %llu\n", walked_tab,
                place->name, offset, place->tab == kVideoTab ? "Video" : place->tab == kGraphicsTab ? "Graphics" : "hidden",
                static_cast<unsigned long long>(r));
    return r;
}

std::uint64_t RT_CALLBACK walk_hook(void* context, void** reference) {
    g_made_row = nullptr;
    const Place* placed = nullptr;
    const std::uint64_t r = walk_inner(context, reference, &placed);
    if (g_made_row && placed) {
        // the row maker writes the quality list (0xFF1C2A78) at +0x58 after the row base read the kind attribute, so
        // the test list goes into the made row
        if (const auto it = g_test_words.find(placed); it != g_test_words.end() && it->second &&
            *reinterpret_cast<const std::uint32_t*>(static_cast<std::uint8_t*>(g_made_row) + 0x58) == 0xFF1C2A78)
            *reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(g_made_row) + 0x58) = it->second;
    }
    if (g_made_row) {
        auto** ctx = static_cast<std::uint8_t**>(context);
        const std::uint8_t* block = ctx[3] + kBlockFromRows;
        log_row(*reinterpret_cast<const std::uint32_t*>(&ctx[2]),
                static_cast<std::uint8_t*>(reference[2]) - block, placed ? placed->name : "not placed",
                static_cast<const std::uint8_t*>(g_made_row));
    }
    return r;
}

using ValueChanged = void(RT_CALLBACK*)(std::uint8_t* page, void* value);
ValueChanged g_value_changed = nullptr;

// The picker's value changed: its mode goes into the edited block's resolution, and the page goes on as for a change
// of the width (committed when the Settings screen closes, through the title's reset)
void RT_CALLBACK value_changed_hook(std::uint8_t* page, void* value) {
    if (value == &g_resolution_value) {
        auto& res = reinterpret_cast<Block*>(page + kBlockInPage)->system.video.resolutionFullscreen;
        const std::uint32_t at = g_resolution_value - kResolutionBase;
        if (at < g_modes.size()) {
            BT_INFO("settings menu", "resolution %ux%u -> %ux%u\n", res.width, res.height, g_modes[at].width,
                    g_modes[at].height);
            res.width = g_modes[at].width;
            res.height = g_modes[at].height;
        }
        value = &res.width;
    }
    for (std::size_t i = 0; i < std::size(kPlaces); ++i) {
        ChoiceRow& row = g_choice_rows[i];
        if (value != &row.value) continue;
        const Place& place = kPlaces[i];
        const std::size_t at = row.value - kChoiceBase - static_cast<std::uint32_t>(i << 8);
        if (at >= row.count.load(std::memory_order_relaxed)) break;
        std::uint8_t* block = page + kBlockInPage;
        const std::uint16_t target = place.target ? place.target : place.offset;
        std::int32_t& member = member_at(block, target);
        std::int32_t next = row.values[at];
        if (place.choices->any_nonzero && next != 0) next = member != 0 ? member : place.choices->on;
        BT_INFO("settings menu", "%s: %d -> %d (%s)\n", place.target ? "render scale" : place.name, member, next,
                row.texts[at].c_str());
        member = next;
        value = &member;
        break;
    }
    g_value_changed(page, value);
}

using AccountService = std::uint8_t(RT_CALLBACK*)(std::uint32_t user);
using LaunchApp = void(RT_CALLBACK*)(void* manager, std::uint32_t app, std::uint32_t entry, void* params, std::uint8_t);
using LaunchParams = void(RT_CALLBACK*)(void* params, std::uint32_t context);
AccountService g_account_service = nullptr;

using LaunchCore = std::uint64_t(RT_CALLBACK*)(void* manager, std::uint32_t app, std::uint32_t entry, void* params,
                                               std::uint8_t a, std::uint8_t b);
LaunchCore g_launch_core = nullptr;

std::uint64_t RT_CALLBACK launch_core_hook(void* manager, std::uint32_t app, std::uint32_t entry, void* params,
                                           std::uint8_t a, std::uint8_t b) {
    const auto from = reinterpret_cast<std::uintptr_t>(__builtin_return_address(0));
    const auto image = reinterpret_cast<std::uintptr_t>(g_base);
    std::uint32_t words[8] = {};
    if (params) std::memcpy(words, params, sizeof(words));
    BT_INFO("apps", "launch app 0x%08x entry 0x%08x params %08x %08x %08x %08x %08x %08x %08x %08x flags %u %u from %s0x%llx\n",
            app, entry, words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7], a, b,
            from >= image && from < image + 0x10000000 ? "title+" : "", static_cast<unsigned long long>(
                from >= image && from < image + 0x10000000 ? from - image : from));
    return g_launch_core(manager, app, entry, params, a, b);
}

using ScreenOpen = std::uint64_t(RT_CALLBACK*)(void** app, std::uint32_t layout, std::uint8_t flag);
using ContextCreate = void*(RT_CALLBACK*)(void* system, void* out, const std::uint32_t* type, void* flow);
ScreenOpen g_screen_open = nullptr;
ContextCreate g_context_create = nullptr;

std::uint64_t image_rva(const void* p) {
    const auto at = reinterpret_cast<std::uintptr_t>(p), image = reinterpret_cast<std::uintptr_t>(g_base);
    return at >= image && at < image + 0x10000000 ? at - image : at;
}

std::atomic<bool> g_first_snapshot{false};
std::atomic<long long> g_second_snapshot{0};  // steady clock ticks, 0: none due
void log_contexts(const char* when);

// Every UI context: its type, flags, element count and two runs of raw fields, to compare the Settings screen opened
// from the start screen with the one opened from the pause menu
struct alignas(16) ContextVisitor {
    std::uint8_t storage[0x50];
    bool(RT_CALLBACK* fn)(void* storage, std::uint8_t* context);
    void* invoke = nullptr;
    void* destroy = nullptr;
};
bool RT_CALLBACK log_context(void* storage, std::uint8_t* c) {
    const char* when = *static_cast<const char* const*>(storage);
    const auto* w = reinterpret_cast<const std::uint32_t*>(c + 0x140);
    const auto* f = reinterpret_cast<const std::uint32_t*>(c + 0x12E0);
    const auto* h = reinterpret_cast<const std::uint32_t*>(c + 0x10);
    BT_INFO("apps", "context (%s) %p vt title+0x%llx type 0x%08x flags 0x%08x elements %u | +0x10: %08x %08x %08x %08x "
                    "%08x %08x %08x %08x | +0x140: %08x %08x %08x %08x %08x %08x %08x %08x | +0x12e0: %08x %08x %08x %08x "
                    "%08x %08x %08x %08x\n",
            when, static_cast<void*>(c), static_cast<unsigned long long>(image_rva(*reinterpret_cast<void**>(c))),
            *reinterpret_cast<const std::uint32_t*>(c + 0x14C), *reinterpret_cast<const std::uint32_t*>(c + 0x12F8),
            *reinterpret_cast<const std::uint32_t*>(c + 0x12E4), h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], w[0],
            w[1], w[2], w[3], w[4], w[5], w[6], w[7], f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    return false;
}
// Each thread's busy sections as pushed (the push's caller), mirrored for the log
struct BusyStack {
    std::uint64_t callers[64];
    std::atomic<int> depth{0};
    unsigned long thread;
};
std::mutex g_busy_threads_mutex;
std::vector<BusyStack*> g_busy_threads;
thread_local BusyStack* t_busy = nullptr;
using BusyFn = void(RT_CALLBACK*)();
BusyFn g_busy_push = nullptr, g_busy_pop = nullptr;

BusyStack* busy_stack() {
    if (!t_busy) {
        t_busy = new BusyStack{};
        t_busy->thread = static_cast<unsigned long>(::gettid());
        std::lock_guard lock(g_busy_threads_mutex);
        g_busy_threads.push_back(t_busy);
    }
    return t_busy;
}
void RT_CALLBACK busy_push_hook() {
    BusyStack* b = busy_stack();
    const int d = b->depth.load(std::memory_order_relaxed);
    if (d < 64) b->callers[d] = image_rva(__builtin_return_address(0)) + 0x140000000ull;
    b->depth.store(d + 1, std::memory_order_release);
    g_busy_push();
}
void RT_CALLBACK busy_pop_hook() {
    BusyStack* b = busy_stack();
    if (const int d = b->depth.load(std::memory_order_relaxed); d > 0) b->depth.store(d - 1, std::memory_order_release);
    g_busy_pop();
}
void log_busy() {
    BT_INFO("apps", "busy sections: global count %d\n", *reinterpret_cast<const int*>(g_base + kBusyCountRva));
    std::lock_guard lock(g_busy_threads_mutex);
    for (const BusyStack* b : g_busy_threads) {
        const int d = std::min(b->depth.load(std::memory_order_acquire), 64);
        if (d <= 0) continue;
        char text[256];
        std::size_t at = 0;
        for (int i = 0; i < d && at + 24 < sizeof(text); ++i)
            at += static_cast<std::size_t>(
                std::snprintf(text + at, sizeof(text) - at, " 0x%llx", static_cast<unsigned long long>(b->callers[i])));
        text[at] = 0;
        BT_INFO("apps", "busy sections: thread %lu holds %d, pushed from%s\n", b->thread, d, text);
    }
}

std::atomic<std::uint8_t*> g_settings_flow{nullptr};
std::atomic<unsigned> g_settings_flow_updates{0};
using FlowUpdate = void(RT_CALLBACK*)(std::uint8_t* flow, float dt);
FlowUpdate g_flow_update = nullptr;

void RT_CALLBACK flow_update_hook(std::uint8_t* flow, float dt) {
    if (flow && flow == g_settings_flow.load(std::memory_order_relaxed)) {
        const unsigned n = g_settings_flow_updates.fetch_add(1);
        if (n < 3 || n % 120 == 0) {
            const bool gate = reinterpret_cast<bool(RT_CALLBACK*)(std::uint8_t*)>(g_base + kFlowGateRva)(flow);
            BT_INFO("apps", "Settings flow %p update #%u: +0x118 %u, +0x11a %u, gate %u, dt %.3f, busy count %d\n",
                    static_cast<void*>(flow), n, flow[0x118], flow[0x11A], gate, dt,
                    *reinterpret_cast<const int*>(g_base + kBusyCountRva));
        }
    }
    g_flow_update(flow, dt);
}

using ScreenReady = std::uint64_t(RT_CALLBACK*)(std::uint8_t* controller);
ScreenReady g_screen_ready = nullptr;

// A slot of the title's 0x190-byte-group maps: its 0x18-byte entry (key at +0x10, value from +0x18)
std::uint8_t* map_entry(std::uint8_t* table, std::uint32_t slot) {
    return table + static_cast<std::size_t>(slot >> 4) * 0x190 + 0x10 + static_cast<std::size_t>(slot & 0xF) * 0x18;
}
std::uint8_t* map_find(std::uint32_t count, std::uint8_t* table, std::uint32_t key) {
    if (!count || !table) return nullptr;
    const std::uint32_t slot =
        reinterpret_cast<std::uint32_t(RT_CALLBACK*)(std::uint32_t, void*, std::uint32_t)>(g_base + kMapFindRva)(count, table, key);
    return slot == 0xFFFFFFFFu ? nullptr : map_entry(table, slot);
}

std::uint64_t RT_CALLBACK screen_ready_hook(std::uint8_t* controller) {
    const std::uint32_t count = *reinterpret_cast<const std::uint32_t*>(controller + 0x148);
    auto* table = *reinterpret_cast<std::uint8_t**>(controller + 0x150);
    const bool blocked =
        reinterpret_cast<bool(RT_CALLBACK*)(std::uint32_t, void*, std::uint32_t)>(g_base + kScreenBlockedRva)(count, table, 5);
    if (blocked) {
        static std::mutex m;
        static std::set<std::uint8_t*> seen;
        static unsigned calls = 0;
        std::lock_guard lock(m);
        if (seen.insert(controller).second || ++calls % 600 == 0) {
            std::uint8_t* pair = map_find(count, table, 5);
            const std::uint32_t id = pair ? *reinterpret_cast<const std::uint32_t*>(pair + 8) : 0;
            auto* object = pair ? *reinterpret_cast<std::uint8_t**>(pair + 0x10) : nullptr;
            std::uint8_t* found = object ? map_find(*reinterpret_cast<const std::uint32_t*>(object + 0x778),
                                                    *reinterpret_cast<std::uint8_t**>(object + 0x780), id)
                                         : nullptr;
            auto* element = found ? *reinterpret_cast<std::uint8_t**>(found + 8) : nullptr;
            BT_INFO("apps", "screen ready blocked: controller %p vt title+0x%llx waits on element 0x%08x of %p (vt title+0x%llx, "
                            "type 0x%08x): element %p state %d ready %u id 0x%08x +0x148 0x%08x\n",
                    static_cast<void*>(controller), static_cast<unsigned long long>(image_rva(*reinterpret_cast<void**>(controller))),
                    id, static_cast<void*>(object),
                    static_cast<unsigned long long>(object ? image_rva(*reinterpret_cast<void**>(object)) : 0),
                    object ? *reinterpret_cast<const std::uint32_t*>(object + 0x14C) : 0u, static_cast<void*>(element),
                    element ? *reinterpret_cast<const int*>(element + 0x200) : -1, element ? element[0x244] : 0u,
                    element ? *reinterpret_cast<const std::uint32_t*>(element + 0x134) : 0u,
                    element ? *reinterpret_cast<const std::uint32_t*>(element + 0x148) : 0u);
        }
    }
    return g_screen_ready(controller);
}

ScreenReady g_screen_ready_any = nullptr;

// An asset's residency (larp's "asset table" notes): asset_handle(key, &handle) gives its streaming handle (a reference,
// released by handle_release); the handle's record (+8: the root of 48-byte nodes) and the dependency tree the title's
// resident check (0x144E3EE40) walks, a key word per node slot resident when node_resident(&word); the first that is
// not, with the entry it names (+4 handle into the pages, whose +6 word is a picture slot)
constexpr std::uint64_t kSettingsBackgroundKey = 0x0FEC7BA40B8B26DAull;  // test56: the Settings screen's stuck asset
constexpr std::uint32_t kAssetHandleRva = 0x31FA70, kHandleReleaseRva = 0x4E3AF50, kNodeResidentRva = 0x4DAB980;
constexpr std::uint32_t kAssetEntryRva = 0x4F66960;
constexpr std::uint32_t kRecordsRva = 0x98CC2C8, kNodesRva = 0x98CC2D8, kEntriesRva = 0x98CC2D0;
constexpr std::uint32_t kPagesRva = 0x98D4B40, kSlotsRva = 0x9C3E108;

std::string hex_bytes(const std::uint8_t* p, std::size_t n) {
    if (!p) return "null";
    std::string out;
    char b[4];
    for (std::size_t i = 0; i < n; ++i) {
        std::snprintf(b, sizeof b, "%02x", p[i]);
        out += b;
    }
    return out;
}

void describe_asset(std::uint64_t key, const char* when) {
    const auto entry = reinterpret_cast<std::uint8_t*(RT_CALLBACK*)(std::uint64_t)>(g_base + kAssetEntryRva)(key);
    std::uint32_t handle = 0x80000000u;
    const bool has = reinterpret_cast<bool(RT_CALLBACK*)(std::uint64_t, std::uint32_t*)>(g_base + kAssetHandleRva)(key, &handle);
    const auto* records = *reinterpret_cast<std::uint8_t* const*>(g_base + kRecordsRva);
    const auto* nodes = *reinterpret_cast<std::uint8_t* const*>(g_base + kNodesRva);
    const std::uint8_t* record = has && records && (handle & 0x1FFFFFFF)
                                     ? records + static_cast<std::size_t>(handle & 0x1FFFFFFF) * 16 - 16
                                     : nullptr;
    BT_INFO("apps", "asset %016llx (%s): entry %p [%s], handle %s 0x%08x, record [%s]\n",
            static_cast<unsigned long long>(key), when, static_cast<void*>(entry), hex_bytes(entry, 16).c_str(),
            has ? "found" : "none", handle, hex_bytes(record, 16).c_str());
    if (record && nodes && !(record[0xD] & 1)) {
        const auto node = [&](std::uint32_t i) { return nodes + static_cast<std::size_t>(i - 1) * 0x30; };
        const auto first_child = [&](std::uint32_t i) {
            const std::uint8_t* n = node(i);
            return (static_cast<std::uint32_t>(n[0x24] & 3) << 16) | *reinterpret_cast<const std::uint16_t*>(n + 0x20);
        };
        std::uint32_t stack[16];
        unsigned depth = 0, index = 0, visited = 0;
        std::uint32_t at = *reinterpret_cast<const std::uint32_t*>(record + 8) & 0x3FFFF;
        const auto descend = [&](std::uint32_t from) {
            std::uint32_t p = from;
            for (std::uint32_t c = first_child(p); c && depth < 16; c = first_child(p)) {
                stack[depth++] = p;
                p = c;
            }
            return p;
        };
        if (at) at = descend(at);
        bool missing = false;
        while (at && visited < 4096) {
            ++visited;
            const std::uint8_t* n = node(at);
            const auto* word = reinterpret_cast<const std::uint16_t*>(n + 0x26 + index * 2);
            if (!reinterpret_cast<bool(RT_CALLBACK*)(const void*)>(g_base + kNodeResidentRva)(word)) {
                const auto* entries = *reinterpret_cast<std::uint8_t* const*>(g_base + kEntriesRva);
                const std::uint8_t* e = entries && *word ? entries + static_cast<std::size_t>(*word - 1) * 16 : nullptr;
                const std::uint32_t h = e ? *reinterpret_cast<const std::uint32_t*>(e + 4) : 0;
                const auto* page_base = *reinterpret_cast<std::uint8_t* const*>(g_base + kPagesRva + ((h >> 15) & 0xFF) * 8);
                const std::uint8_t* page = e && page_base ? page_base + static_cast<std::size_t>(h & 0x7FFF) * 8 : nullptr;
                const std::uint16_t slot = page ? *reinterpret_cast<const std::uint16_t*>(page + 6) : 0;
                const auto* slots = *reinterpret_cast<std::uint8_t* const*>(g_base + kSlotsRva);
                BT_INFO("apps", "asset %016llx (%s): node %u key %u word %u not resident: node [%s], entry [%s], page [%s], "
                                "slot %u [%s]\n",
                        static_cast<unsigned long long>(key), when, at, index, *word, hex_bytes(n, 0x30).c_str(),
                        hex_bytes(e, 16).c_str(), hex_bytes(page, 8).c_str(), slot,
                        hex_bytes(slots && page ? slots + static_cast<std::size_t>(slot) * 16 : nullptr, 16).c_str());
                missing = true;
                break;
            }
            if (index == n[0x25]) {
                const std::uint32_t next = (static_cast<std::uint32_t>(n[0x24] & 0xC) << 14) |
                                           *reinterpret_cast<const std::uint16_t*>(n + 0x22);
                index = 0;
                if (next) at = descend(next);
                else at = depth ? stack[--depth] : 0;
            } else {
                ++index;
            }
        }
        if (!missing) BT_INFO("apps", "asset %016llx (%s): %u key(s) walked, all resident\n",
                              static_cast<unsigned long long>(key), when, visited);
    }
    if (has) reinterpret_cast<void(RT_CALLBACK*)(std::uint32_t*)>(g_base + kHandleReleaseRva)(&handle);
}

// A waiting controller (ready = 0x1457E5610: all of its requests at +0x20 {array, u16 count} done): each request's
// class and state (+0x10: 0 not started, 1 running, 2 done, 3 failed)
void log_requests(std::uint8_t* controller) {
    auto** requests = *reinterpret_cast<std::uint8_t***>(controller + 0x20);
    const std::uint16_t n = *reinterpret_cast<const std::uint16_t*>(controller + 0x28);
    char text[1024];
    std::size_t at = 0;
    for (std::uint16_t i = 0; i < n && requests && at + 72 < sizeof(text); ++i) {
        std::uint8_t* q = requests[i];
        if (!q) {
            at += static_cast<std::size_t>(std::snprintf(text + at, sizeof(text) - at, " [null]"));
            continue;
        }
        void** vt = *reinterpret_cast<void***>(q);
        // an asset request (vt 0x1461AE070) holds its 64-bit asset key at +0x18
        const bool asset = image_rva(vt) == 0x61AE070;
        at += static_cast<std::size_t>(std::snprintf(
            text + at, sizeof(text) - at, " [vt title+0x%llx poll title+0x%llx state %d/%d%s%016llx]",
            static_cast<unsigned long long>(image_rva(vt)), static_cast<unsigned long long>(image_rva(vt[4])),
            *reinterpret_cast<const int*>(q + 0x10), *reinterpret_cast<const int*>(q + 0x14), asset ? " key " : "",
            asset ? static_cast<unsigned long long>(*reinterpret_cast<const std::uint64_t*>(q + 0x18)) : 0ull));
    }
    text[at] = 0;
    BT_INFO("apps", "waiting controller %p: %u request(s):%s\n", static_cast<void*>(controller), n, text);
    for (std::uint16_t i = 0; i < n && requests; ++i)
        if (std::uint8_t* q = requests[i]; q && image_rva(*reinterpret_cast<void**>(q)) == 0x61AE070 &&
                                           *reinterpret_cast<const int*>(q + 0x10) == 1)
            describe_asset(*reinterpret_cast<const std::uint64_t*>(q + 0x18), "waited on");
}

std::uint64_t RT_CALLBACK screen_ready_any_hook(std::uint8_t* controller) {
    const std::uint64_t r = g_screen_ready_any(controller);
    if (!(r & 0xFF) && controller && image_rva((*reinterpret_cast<void***>(controller))[9]) == 0x57E5610) {
        static std::mutex m;
        static std::unordered_map<std::uint8_t*, unsigned> polls;
        std::lock_guard lock(m);
        if (polls.size() < 64 && polls[controller]++ % 180 == 0) log_requests(controller);
    }
    if (!(r & 0xFF) && controller) {
        static std::mutex m;
        static std::set<std::uint8_t*> seen;
        std::lock_guard lock(m);
        if (seen.size() < 64 && seen.insert(controller).second) {
            void** vt = *reinterpret_cast<void***>(controller);
            BT_INFO("apps", "screen not ready: controller %p vt title+0x%llx (ready = title+0x%llx)\n",
                    static_cast<void*>(controller), static_cast<unsigned long long>(image_rva(vt)),
                    static_cast<unsigned long long>(image_rva(vt[9])));
        }
    }
    return r;
}

using TransitionUpdate = std::uint64_t(RT_CALLBACK*)(std::uint8_t* transition, float dt, void* out, void* owner);
TransitionUpdate g_transition_update = nullptr;

void describe_screen(char* text, std::size_t size, const char* name, std::uint8_t* screen) {
    if (!screen) {
        std::snprintf(text, size, "%s none", name);
        return;
    }
    const int duration = reinterpret_cast<int(RT_CALLBACK*)(void*)>(g_base + kScreenDurationRva)(
        *reinterpret_cast<void**>(screen + 0x40));
    std::snprintf(text, size, "%s %p state %d duration %d", name, static_cast<void*>(screen),
                  *reinterpret_cast<const int*>(screen + 0x58), duration);
}

std::uint64_t RT_CALLBACK transition_update_hook(std::uint8_t* transition, float dt, void* out, void* owner) {
    std::uint8_t* flow = g_settings_flow.load(std::memory_order_relaxed);
    if (flow && transition == flow + 0xE8) {
        static std::atomic<unsigned> n{0};
        const unsigned i = n.fetch_add(1);
        if (i < 4 || i % 120 == 0) {
            const std::uint32_t index = *reinterpret_cast<const std::uint32_t*>(transition + 0x14);
            auto* table = *reinterpret_cast<std::uint8_t**>(transition + 0x18);
            std::uint8_t* outgoing = nullptr;
            std::uint8_t* incoming = nullptr;
            if (index && table) {
                outgoing = *reinterpret_cast<std::uint8_t**>(table + (index - 1) * 0xC0 + 8);
                incoming = *reinterpret_cast<std::uint8_t**>(table + (index - 1) * 0xC0 + 0x10);
            }
            const bool immediate =
                index && table &&
                reinterpret_cast<bool(RT_CALLBACK*)(std::uint32_t, void*)>(g_base + kTransitionImmediateRva)(index, table);
            char a[96], b[96];
            describe_screen(a, sizeof a, "outgoing", outgoing);
            describe_screen(b, sizeof b, "incoming", incoming);
            BT_INFO("apps", "Settings transition #%u: elapsed %.1f dt %.1f handle %u, %s, %s, immediate %u\n", i,
                    *reinterpret_cast<const float*>(transition + 8), dt, index, a, b, immediate);
        }
    }
    return g_transition_update(transition, dt, out, owner);
}

using QueueElement = void(RT_CALLBACK*)(std::uint8_t* context, void* element);
QueueElement g_queue_element = nullptr;

void RT_CALLBACK queue_element_hook(std::uint8_t* context, void* element) {
    if (context && *reinterpret_cast<const std::uint32_t*>(context + 0x14C) == kSettingsContextType) {
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1) < 6) {
            // the title's code has no frame pointers: its return addresses as they lie on the stack above this call
            char chain[512];
            std::size_t at = 0;
            const auto* sp = static_cast<const std::uintptr_t*>(__builtin_frame_address(0));
            const auto image = reinterpret_cast<std::uintptr_t>(g_base);
            int found = 0;
            for (int i = 0; i < 160 && found < 14 && at + 24 < sizeof(chain); ++i) {
                const std::uintptr_t v = sp[i];
                if (v > image + 0x1000 && v < image + 0x6000000)
                    at += static_cast<std::size_t>(std::snprintf(chain + at, sizeof(chain) - at, " 0x%llx",
                                                                 static_cast<unsigned long long>(v - image + 0x140000000ull))),
                        ++found;
            }
            chain[at] = 0;
            BT_INFO("apps", "Settings context %p: element %p queued from title+0x%llx; stack:%s\n",
                    static_cast<void*>(context), element,
                    static_cast<unsigned long long>(image_rva(__builtin_return_address(0))), chain);
        }
    }
    g_queue_element(context, element);
}

void log_contexts(const char* when) {
    void* table = reinterpret_cast<void*(RT_CALLBACK*)()>(g_base + kContextTableRva)();
    if (!table) return;
    ContextVisitor v{};
    *reinterpret_cast<const char**>(v.storage) = when;
    v.fn = &log_context;
    reinterpret_cast<void(RT_CALLBACK*)(void*, ContextVisitor*)>(g_base + kContextWalkRva)(table, &v);
}

std::uint64_t RT_CALLBACK screen_open_hook(void** app, std::uint32_t layout, std::uint8_t flag) {
    const std::uint64_t r = g_screen_open(app, layout, flag);
    if (layout == kSettingsLaunchParam) {
        g_settings_flow.store(app ? static_cast<std::uint8_t*>(app[10]) : nullptr, std::memory_order_relaxed);
        g_settings_flow_updates.store(0);
        // both snapshots are taken by poll(), on the presenting thread: at the next present and a second later
        g_first_snapshot.store(true, std::memory_order_release);
        g_second_snapshot.store(std::chrono::steady_clock::now().time_since_epoch().count() +
                                    std::chrono::steady_clock::duration(std::chrono::seconds(1)).count(),
                                std::memory_order_release);
    }
    BT_INFO("apps", "screen open: app vtable title+0x%llx layout 0x%08x flag %u -> %llu (flow %p, screen %p)\n",
            static_cast<unsigned long long>(image_rva(app ? app[0] : nullptr)), layout, flag,
            static_cast<unsigned long long>(r), app ? app[10] : nullptr, app ? app[11] : nullptr);
    return r;
}

void* RT_CALLBACK context_create_hook(void* system, void* out, const std::uint32_t* type, void* flow) {
    void* r = g_context_create(system, out, type, flow);
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1) < 400)
        BT_INFO("apps", "UI context create: type 0x%08x flow %p -> %p\n", type ? *type : 0u, flow, r);
    return r;
}

// The asset store Settings' background streams through is started by the session init (0x141DB2820 mode 8 ->
// 0x14586E500 -> store_start 0x14586E550), after the start screen: until then its pump (0x1401B2B30, on the streaming
// thread) skips it and the request stays queued. store_start is the title's own: under the store's lock, once per
// process (started flag never cleared), and only when the store's archive is mounted; the session init's call is
// then a no-op.
constexpr std::uint32_t kStoreStartRva = 0x586E550, kStoreHandleRva = 0x98CC2A0, kStoreStartedRva = 0x98CC2A4,
                        kStoreMountedRva = 0x98CC2A5;

void start_asset_store() {
    const auto handle = [] { return *reinterpret_cast<const volatile std::uint32_t*>(g_base + kStoreHandleRva); };
    const auto flag = [](std::uint32_t rva) { return *reinterpret_cast<const volatile std::uint8_t*>(g_base + rva); };
    const std::uint8_t started = flag(kStoreStartedRva), mounted = flag(kStoreMountedRva);
    if (!started) reinterpret_cast<void(RT_CALLBACK*)()>(g_base + kStoreStartRva)();
    BT_INFO("settings menu", "start screen: asset store %s (mounted %u, handle 0x%08x)\n",
            started ? "already started" : flag(kStoreStartedRva) ? "started" : "not started", mounted, handle());
}

// From the start screen's Triangle: the Settings app, and "not busy" so the start screen goes on as before
std::uint8_t RT_CALLBACK account_service_hook(std::uint32_t user) {
    if (__builtin_return_address(0) != g_base + kStartScreenTriangleReturnRva) return g_account_service(user);
    if (*reinterpret_cast<void**>(g_base + kSettingsOpenRva)) return 0;  // already open
    void* manager = *reinterpret_cast<void**>(g_base + kAppManagerRva);
    if (!manager) {
        BT_WARN("settings menu", "start screen: no app manager yet, Settings not opened\n");
        return 0;
    }
    start_asset_store();
    alignas(16) std::uint8_t params[0x40] = {};
    reinterpret_cast<LaunchParams>(g_base + kLaunchParamsRva)(params, kSettingsLaunchParam);
    reinterpret_cast<LaunchApp>(g_base + kLaunchAppRva)(manager, kSettingsApp, kBootFlowApp, params, 0);
    BT_INFO("settings menu", "start screen: Triangle opened Settings\n");
    return 0;
}

// The title's last tab (0x5926D505, credits and info) builds a row (0x14239F700) whose state asks a service through
// the object at 0x1499AA6B8 (0x142F203D0 -> 0x14292E770 reads it unchecked), made only once the game is in session: a
// Settings screen opened from the start screen leaves the tab out while that object does not exist
constexpr std::uint32_t kInfoTab = 0x5926D505;
constexpr std::uint32_t kSessionServiceRva = 0x99AA6B8;

// Video and Graphics go before the title's first tab, through the title's own adder
void RT_CALLBACK add_tab_hook(void* vm, const std::uint32_t* id, std::uint32_t name, std::uint32_t page,
                              std::uint32_t layout) {
    if (*id == kInfoTab && !*reinterpret_cast<void* const volatile*>(g_base + kSessionServiceRva)) {
        BT_INFO("settings menu", "tab 0x%08x left out: its rows need the game's session service, not made yet\n", *id);
        return;
    }
    if (*id == kControlsTab) {
        const std::uint32_t video = kVideoTab, graphics = kGraphicsTab;
        g_add_tab(vm, &video, kVideoName, kVideoPage, kDefaultLayout);
        g_add_tab(vm, &graphics, kGraphicsName, kGraphicsPage, kDefaultLayout);
    }
    g_add_tab(vm, id, name, page, layout);
}

std::unordered_map<std::uint32_t, TextEntry> g_entries;  // built at install, read only afterwards

using TextFind = void*(RT_CALLBACK*)(std::uint64_t* table, std::uint32_t hash, std::uint8_t exact, void* handle);
using HandleSet = void(RT_CALLBACK*)(void* handle, std::uint64_t table, std::uint32_t);
TextFind g_text_find = nullptr;

// Our texts for our ids; while the Settings screen is open, every id nothing answers is logged once (what is left to
// name: choice values, tab names)
const TextEntry kSettingsPrompt{&kTextVtable, "Settings"};

void* RT_CALLBACK text_find_hook(std::uint64_t* table, std::uint32_t hash, std::uint8_t exact, void* handle) {
    // the start screen's Triangle prompt names what it opens now (the title's "Settings"), also while Settings closes
    // (the start screen asks again then); whether Settings itself shows that text is logged
    if (hash == kAccountPickerText && *reinterpret_cast<void**>(g_base + kSettingsOpenRva)) {
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1) < 8)
            BT_INFO("settings menu", "text 0x%08x (Account Picker) asked while Settings is open, from title+0x%llx\n",
                    hash, static_cast<unsigned long long>(image_rva(__builtin_return_address(0))));
    }
    for (std::size_t i = 0; i < std::size(kTextRedirects); ++i) {
        const TextRedirect& r = kTextRedirects[i];
        if (hash != r.ours) continue;
        static std::atomic<unsigned> logged{0};
        const bool first = !(logged.fetch_or(1u << i) >> i & 1);
        if (void* title = g_text_find(table, r.title, exact, handle)) {
            if (first) BT_INFO("settings menu", "text 0x%08x answered with the title's 0x%08x\n", hash, r.title);
            return title;
        }
        if (first) BT_WARN("settings menu", "text 0x%08x: the title has no 0x%08x, ours used\n", hash, r.title);
        break;
    }
    if (hash == kAccountPickerText) {
        void* entry = g_text_find(table, hash, exact, handle);
        if (handle)
            reinterpret_cast<HandleSet>(g_base + kHandleSetRva)(handle,
                                                                *reinterpret_cast<std::uint64_t*>(g_base + kAnyTableRva), 0);
        (void)entry;
        return const_cast<TextEntry*>(&kSettingsPrompt);
    }
    void* entry = g_text_find(table, hash, exact, handle);
    if (std::chrono::steady_clock::now().time_since_epoch().count() < g_text_window_until.load(std::memory_order_relaxed)) {
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1) < 3000)
            BT_INFO("settings menu", "list test: text 0x%08x %s\n", hash, entry ? "found" : "missing");
    }
    if (entry) {
        // which texts the Settings screen finds (how the quality rows name Low, Medium, High)
        if (*reinterpret_cast<void**>(g_base + kSettingsOpenRva)) {
            static std::mutex m;
            static std::set<std::uint32_t> seen;
            std::lock_guard lock(m);
            if (seen.size() < 600 && seen.insert(hash).second)
                BT_INFO("settings menu", "text 0x%08x found (asked while Settings is open, from title+0x%llx)\n", hash,
                        static_cast<unsigned long long>(image_rva(__builtin_return_address(0))));
        }
        return entry;
    }
    const TextEntry* ours_entry = nullptr;
    if (hash - kResolutionBase < g_mode_count.load(std::memory_order_acquire)) {
        ours_entry = &g_mode_entries[hash - kResolutionBase];
    } else if (hash - kChoiceBase < (std::size(kPlaces) << 8)) {
        const ChoiceRow& row = g_choice_rows[(hash - kChoiceBase) >> 8];
        if (const std::size_t j = (hash - kChoiceBase) & 0xFF; j < row.count.load(std::memory_order_acquire))
            ours_entry = &row.entries[j];
    } else if (const auto it = g_entries.find(hash); it != g_entries.end()) {
        ours_entry = &it->second;
    }
    if (ours_entry) {
        if (handle)
            reinterpret_cast<HandleSet>(g_base + kHandleSetRva)(handle,
                                                                *reinterpret_cast<std::uint64_t*>(g_base + kAnyTableRva), 0);
        return const_cast<TextEntry*>(ours_entry);
    }
    if (*reinterpret_cast<void**>(g_base + kSettingsOpenRva)) {
        static std::mutex m;
        static std::set<std::uint32_t> seen;
        std::lock_guard lock(m);
        if (seen.size() < 400 && seen.insert(hash).second)
            BT_INFO("settings menu", "text 0x%08x: no text (asked while Settings is open)\n", hash);
    }
    return nullptr;
}

// "advancedGraphics.rtDirectionalShadows" -> "RT Directional Shadows"
std::string label_from(const char* name) {
    std::string_view n = name;
    if (const std::size_t dot = n.rfind('.'); dot != std::string_view::npos) n.remove_prefix(dot + 1);
    std::vector<std::string> words;
    for (std::size_t i = 0; i < n.size(); ++i) {
        const bool upper = n[i] >= 'A' && n[i] <= 'Z';
        if (words.empty() || (upper && !(i > 0 && n[i - 1] >= 'A' && n[i - 1] <= 'Z'))) words.emplace_back();
        words.back() += n[i];
    }
    static const std::unordered_map<std::string, std::string> kUpper = {
        {"rt", "RT"}, {"bvh", "BVH"}, {"lod", "LOD"}, {"vrs", "VRS"}, {"hd", "HD"}, {"pom", "POM"}, {"ssro", "SSRO"},
        {"fsr", "FSR"}, {"taa", "TAA"}, {"res", "Resolution"}, {"tex", "Texture"}, {"div", "Divisor"}};
    std::string out;
    for (std::string w : words) {
        std::string low = w;
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (const auto it = kUpper.find(low); it != kUpper.end()) w = it->second;
        else w[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(w[0])));
        if (!out.empty()) out += ' ';
        out += w;
    }
    return out;
}

void build_texts() {
    for (const Place& p : kPlaces) {
        const std::string key = std::string("bootytrap.label.") + p.name;
        const std::uint32_t id = joaat(key.c_str());
        g_label_ids.push_back(id);
        g_texts[id] = p.label ? p.label : label_from(p.name);
        const std::uint32_t help = p.help ? joaat((std::string("bootytrap.help.") + p.name).c_str()) : 0;
        g_help_ids.push_back(help);
        g_help_ids.push_back(0);
        if (help) g_texts[help] = p.help;
    }
    g_texts[kVideoPage] = "Video";  // the Video tab's page id and its section
    g_texts[kGraphicsPage] = "Graphics";
    g_texts[kAdvancedSection] = "Advanced";
    for (const auto& [id, text] : g_texts) g_entries[id] = TextEntry{&kTextVtable, text.c_str()};
}

using PoolInit = void(RT_CALLBACK*)();
PoolInit g_pool_init = nullptr;

// The row pool gets at least kRowPoolSize rows: its entry in the title's pool table is raised before the title makes it
void RT_CALLBACK row_pool_init_hook() {
    const auto* table = *reinterpret_cast<std::uint8_t* const*>(g_base + kPoolTableRva);
    if (table) {
        auto* const* buckets = *reinterpret_cast<std::uint8_t* const* const*>(table + 8);
        const std::uint32_t count = *reinterpret_cast<const std::uint32_t*>(table + 0x10);
        bool found = false;
        if (buckets && count)
            for (std::uint8_t* node = buckets[kRowPoolHash % count]; node;
                 node = *reinterpret_cast<std::uint8_t**>(node + 8)) {
                if (*reinterpret_cast<std::uint32_t*>(node) != kRowPoolHash) continue;
                auto& size = *reinterpret_cast<std::uint32_t*>(node + 4);
                BT_INFO("settings menu", "Settings row pool: %u row(s) in the title's pool table%s\n", size,
                        size < kRowPoolSize ? ", raised" : "");
                if (size < kRowPoolSize) size = kRowPoolSize;
                found = true;
                break;
            }
        if (!found) BT_WARN("settings menu", "Settings row pool: no entry in the title's pool table, left as is\n");
    }
    g_pool_init();
}

std::uintptr_t hook(std::uint32_t rva, const std::uint8_t* entry, std::size_t len, std::uintptr_t with, const char* what) {
    std::uintptr_t original = 0;
    if (bt_host_detour(reinterpret_cast<std::uintptr_t>(g_base) + rva, entry, len, with, &original) != 0 || !original) {
        BT_ERROR("settings menu", "%s at RVA 0x%x not hooked\n", what, rva);
        return 0;
    }
    return original;
}

}  // namespace

void poll() {
    if (g_first_snapshot.exchange(false, std::memory_order_acq_rel)) log_contexts("Settings opened");
    long long due = g_second_snapshot.load(std::memory_order_acquire);
    if (due && std::chrono::steady_clock::now().time_since_epoch().count() >= due &&
        g_second_snapshot.compare_exchange_strong(due, 0))
    {
        log_contexts("Settings open 1 s");
        BT_INFO("apps", "Settings flow %p: %u update(s) in the first second\n",
                static_cast<void*>(g_settings_flow.load()), g_settings_flow_updates.load());
        log_busy();
        describe_asset(kSettingsBackgroundKey, "Settings open 1 s");
    }
}

void install(std::uint8_t* base) {
    g_base = base;
    build_texts();
    g_text_find = reinterpret_cast<TextFind>(hook(kTextFindRva, kTextFindEntry, sizeof(kTextFindEntry),
                                                  reinterpret_cast<std::uintptr_t>(&text_find_hook), "the text find"));
    g_walk = reinterpret_cast<Walk>(
        hook(kWalkRva, kWalkEntry, sizeof(kWalkEntry), reinterpret_cast<std::uintptr_t>(&walk_hook), "the row walk"));
    if (!g_walk) return;  // tabs without their rows would only show the title's untouched Graphics members
    g_row_maker = reinterpret_cast<RowMaker>(hook(kRowMakerRva, kRowMakerEntry, sizeof(kRowMakerEntry),
                                                  reinterpret_cast<std::uintptr_t>(&row_maker_hook), "the row maker"));
    g_pool_init = reinterpret_cast<PoolInit>(hook(kRowPoolInitRva, kRowPoolInitEntry, sizeof(kRowPoolInitEntry),
                                                  reinterpret_cast<std::uintptr_t>(&row_pool_init_hook), "the row pool"));
    if (!g_pool_init) return;  // the Graphics tab's rows would not fit
    g_value_changed = reinterpret_cast<ValueChanged>(hook(kValueChangedRva, kValueChangedEntry, sizeof(kValueChangedEntry),
                                                          reinterpret_cast<std::uintptr_t>(&value_changed_hook),
                                                          "settings_page_value_changed"));
    if (!g_value_changed) return;  // the resolution picker could not write its choice
    g_launch_core = reinterpret_cast<LaunchCore>(hook(kLaunchCoreRva, kLaunchCoreEntry, sizeof(kLaunchCoreEntry),
                                                      reinterpret_cast<std::uintptr_t>(&launch_core_hook), "the app launcher"));
    g_screen_open = reinterpret_cast<ScreenOpen>(hook(kScreenOpenRva, kScreenOpenEntry, sizeof(kScreenOpenEntry),
                                                      reinterpret_cast<std::uintptr_t>(&screen_open_hook), "app screen open"));
    g_context_create = reinterpret_cast<ContextCreate>(hook(kContextCreateRva, kContextCreateEntry,
                                                            sizeof(kContextCreateEntry),
                                                            reinterpret_cast<std::uintptr_t>(&context_create_hook),
                                                            "UI context create"));
    g_screen_ready = reinterpret_cast<ScreenReady>(hook(kScreenReadyRva, kScreenReadyEntry, sizeof(kScreenReadyEntry),
                                                        reinterpret_cast<std::uintptr_t>(&screen_ready_hook), "screen ready"));
    g_screen_ready_any = reinterpret_cast<ScreenReady>(hook(kScreenReadyAnyRva, kScreenReadyAnyEntry,
                                                            sizeof(kScreenReadyAnyEntry),
                                                            reinterpret_cast<std::uintptr_t>(&screen_ready_any_hook),
                                                            "screen ready dispatch"));
    g_transition_update = reinterpret_cast<TransitionUpdate>(
        hook(kTransitionUpdateRva, kTransitionUpdateEntry, sizeof(kTransitionUpdateEntry),
             reinterpret_cast<std::uintptr_t>(&transition_update_hook), "the flow transition update"));
    g_busy_push = reinterpret_cast<BusyFn>(hook(kBusyPushRva, kBusyPushEntry, sizeof(kBusyPushEntry),
                                                reinterpret_cast<std::uintptr_t>(&busy_push_hook), "busy push"));
    g_busy_pop = reinterpret_cast<BusyFn>(hook(kBusyPopRva, kBusyPopEntry, sizeof(kBusyPopEntry),
                                               reinterpret_cast<std::uintptr_t>(&busy_pop_hook), "busy pop"));
    g_flow_update = reinterpret_cast<FlowUpdate>(hook(kFlowUpdateRva, kFlowUpdateEntry, sizeof(kFlowUpdateEntry),
                                                      reinterpret_cast<std::uintptr_t>(&flow_update_hook), "the flow update"));
    g_queue_element = reinterpret_cast<QueueElement>(hook(kQueueElementRva, kQueueElementEntry, sizeof(kQueueElementEntry),
                                                          reinterpret_cast<std::uintptr_t>(&queue_element_hook),
                                                          "the context element queue"));
    g_account_service = reinterpret_cast<AccountService>(
        hook(kAccountServiceRva, kAccountServiceEntry, sizeof(kAccountServiceEntry),
             reinterpret_cast<std::uintptr_t>(&account_service_hook), "the account service (start screen Settings)"));
    g_add_tab = reinterpret_cast<AddTab>(hook(kAddTabRva, kAddTabEntry, sizeof(kAddTabEntry),
                                              reinterpret_cast<std::uintptr_t>(&add_tab_hook), "settings_page_add_tab"));
    if (g_add_tab)
        BT_INFO("settings menu", "Video and Graphics tabs, %zu member(s) placed, %zu text(s)%s\n", std::size(kPlaces),
                g_texts.size(), g_text_find ? "" : " (not served: the text find is not hooked)");
}
#else
void install(std::uint8_t*) {}
void poll() {}
#endif

}  // namespace rt::settings_menu
