#include "diag/perf_overlay.h"
#include "core/settings_menu.h"

#include <algorithm>
#include <cctype>
#include <string_view>
#include <atomic>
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

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/title_settings_block.h"
#include "os/vm.h"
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
constexpr std::uint32_t kOverlaySection = joaat("bootytrap.section.overlay");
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
    // The quality rows' value names (list 0xFF1C2A78 in data/ui/loose/valueConversions.zmt: Low 0xD4F738DF, Medium
    // 0x5C989DF7, High 0x9C1CC48D, Ultra 0x50A5E9C8, Custom 0xC7506FEE, Special 0x1A2C3409): the console's text tables
    // lack the last three; Ultra and Custom take the title's own texts of those words
    {0x50A5E9C8, 0xA6D3122A},  // "Ultra"
    {0xC7506FEE, 0x4B6C82F5},  // "Custom"
};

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
    std::int32_t position = 0;  // a stepped slider's value for it
};
struct Choices {
    const Choice* items;
    std::size_t count;
    const char* suffix = "";  // after the number of a value the list does not name (the block's current one)
    bool any_nonzero = false;  // the member is read as zero or not: "On" keeps a non-zero value, else writes `on`
    std::int32_t on = 0;
    // A stepped slider instead: the row is a slider whose value is the choices' positions; a step right goes to the next
    // choice up, a step left to the next one down (a drag snaps in its direction). A member value no choice names
    // shows as `fallback`
    bool slider = false;
    std::int32_t fallback = 0;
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
// scalingMode: the upscaler renders at the output size times the mode's fraction, per axis, up to 1
// (core/title_settings.cpp, upscaler_update_hook); the modes above 1 (5/4 .. 5/2) do not render larger
constexpr Choice kRenderScaleItems[] = {{1, "50%", 50}, {2, "67%", 67}, {3, "75%", 75}, {4, "80%", 80},
                                        {5, "83%", 83}, {6, "88%", 88}, {7, "90%", 90}, {8, "92%", 92},
                                        {9, "93%", 93}, {10, "97%", 97}, {0, "100%", 100}};
constexpr Choices kFrameRateChoices{kFrameRateItems, std::size(kFrameRateItems), " FPS"};
constexpr Choices kVSyncChoices{kVSyncItems, std::size(kVSyncItems)};
constexpr Choices kFsrChoices{kFsrItems, std::size(kFsrItems), "", true, 2};
constexpr Choices kRenderScaleChoices{kRenderScaleItems, std::size(kRenderScaleItems), "", false, 0, true, 0};
// The performance overlay (diag/perf_overlay.h): settings of ours, rows with no member of the title's block
constexpr Choice kOverlayModeItems[] = {{0, "Off"}, {1, "Full"}, {2, "Compact"}};
constexpr Choice kOverlayPositionItems[] = {{0, "Top Left"},    {1, "Top"},    {2, "Top Right"},
                                            {3, "Left"},        {4, "Center"}, {5, "Right"},
                                            {6, "Bottom Left"}, {7, "Bottom"}, {8, "Bottom Right"}};
constexpr Choices kOverlayModeChoices{kOverlayModeItems, std::size(kOverlayModeItems)};
constexpr Choices kOverlayPositionChoices{kOverlayPositionItems, std::size(kOverlayPositionItems)};
// their values (the "member" each row reads and writes), filled from bootytrap::perf_overlay::settings() at install
std::int32_t g_overlay[4] = {1, 2, 100, 92};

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
    // a setting of ours: the row's value lives here, not in the title's block; `offset` is then only its key, past the
    // block, and the row is made from a member of our own (walk_hook, inject_rows)
    std::int32_t* store = nullptr;
    // a quality row offering fewer levels than the enum (`range`): each level's equal among those offered, written
    // over the member when its row is made (docs/title_settings.md, "Which levels differ")
    const std::int8_t* snap = nullptr;
};

// Quality levels the game tells apart (docs/title_settings.md, "Which levels differ"), by Low, Medium, High, Ultra,
// Custom, Special
constexpr std::int8_t kLowOrAbove[6] = {0, 2, 2, 2, 4, 5};  // only Low differs: Low and High offered
constexpr std::int8_t kTwoPairs[6] = {0, 0, 2, 2, 4, 5};    // Low as Medium, High as Ultra: Low and High offered
constexpr std::int8_t kUpToHigh[6] = {0, 1, 2, 2, 4, 5};    // Ultra as High
constexpr const char* kLowOrAboveHelp = "The game only tells Low apart from the levels above it, so Low and High are offered.";
constexpr const char* kTwoPairsHelp =
    "The game treats Low and Medium alike, and High and Ultra alike, so Low and High are offered.";
constexpr const char* kUpToHighHelp = "The game treats Ultra as High, so the levels stop at High.";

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
     "The 3D resolution in percent of the output resolution, per axis; below 100% the game upscales it. Steps through "
     "the game's render scales.", 1},
    {SYS(video, frameRateLimit), "video.frameRateLimit", kVideoTab, kVideoPage, {}, "Frame Rate Limit", false,
     &kFrameRateChoices, 0,
     "The frame rate the game paces itself to. Auto follows the display: its refresh rate divided by the VSync "
     "setting, and 30 FPS with VSync off."},
    {SYS(video, vSync), "video.vSync", kVideoTab, kVideoPage, {}, "VSync", false, &kVSyncChoices, 0,
     "On: each frame waits for the display's refresh. Half Refresh Rate: every other refresh (Auto frame rate then "
     "paces to half the refresh rate)."},
    {SYS(video, tripleBuffered), "video.tripleBuffered", kVideoTab, kVideoPage, {}, "Triple Buffering"},
    {SYS(graphics, fsrQuality), "graphics.fsrQuality", kVideoTab, kVideoPage, {}, "FSR", false, &kFsrChoices, 0,
     "AMD FidelityFX Super Resolution, the game's temporal upscaler. It only does something with Render Scale below "
     "100%, and needs Anti-Aliasing (TAA) at Medium or High: at Low the temporal pass is off and FSR is locked."},
    {SYS(advancedGraphics, scalingMode), "advancedGraphics.scalingMode", kHidden, 0, {}},  // shown as Render Scale
    // Graphics: the title's own members (placed only for their labels, which the console text tables lack)
#define GFX(member, label) {SYS(graphics, member), "graphics." #member, kGraphicsTab, kGraphicsPage, {}, label}
#define GFX_LEVELS(member, label, min, max, step, snap, help)                                                       \
    {SYS(graphics, member), "graphics." #member, kGraphicsTab, kGraphicsPage, {true, min, max, step}, label, false, \
     nullptr, 0, help, 0, nullptr, snap}
    GFX(gamma, "Gamma"),
    GFX(ambientLightingQuality, "Ambient Lighting"),
    GFX(directionalShadowQuality, "Sun Shadows"),
    GFX(globalIlluminationQuality, "Global Illumination"),
    GFX(hairQuality, "Hair"),
    GFX_LEVELS(lightingQuality, "Lighting", 0, 2, 2, kLowOrAbove, kLowOrAboveHelp),
    GFX(localShadowQuality, "Local Light Shadows"),
    GFX(mirrorQuality, "Mirrors"),
    GFX_LEVELS(particleQuality, "Particles", 0, 2, 1, kUpToHigh,
               "The game treats Ultra as High, so the levels stop at High. Its effect lists are chosen at startup."),
    GFX_LEVELS(reflectionQuality, "Reflections", 0, 2, 2, kLowOrAbove, kLowOrAboveHelp),
    GFX_LEVELS(subsurfaceScatterQuality, "Subsurface Scattering", 0, 2, 2, kTwoPairs, kTwoPairsHelp),
    {SYS(graphics, taa), "graphics.taa", kGraphicsTab, kGraphicsPage, {true, 0, 2, 1}, "Anti-Aliasing (TAA)", false,
     nullptr, 0,
     "Temporal anti-aliasing. Low turns the temporal pass off (sharper but jagged edges) and with it FSR, which builds "
     "on it; below 100% Render Scale the image is then enlarged without it. The game treats Ultra as High.",
     0, nullptr, kUpToHigh},
    GFX(tessellation, "Tessellation"),
#undef GFX
#undef GFX_LEVELS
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
// kind 2, the stepper the quality rows get by default: the title's data gives some of them the float slider, and
// those rows never showed (test 12-14)
#define ADV_LEVELS(member, min, max, step, snap, help)                                                               \
    {SYS(advancedGraphics, member), "advancedGraphics." #member, kGraphicsTab, kAdvancedSection, {true, min, max, step}, \
     nullptr, false, nullptr, 0, help, 2, nullptr, snap}
#define ADV_SLIDER(member, ...)                                                                                       \
    {SYS(advancedGraphics, member), "advancedGraphics." #member, kGraphicsTab, kAdvancedSection, {__VA_ARGS__},      \
     nullptr, false, nullptr, 0, nullptr, 1}
    ADV_LEVELS(alphaTransmission, 0, 2, 2, kLowOrAbove, kLowOrAboveHelp),
    ADV_STEPPER(bvhQuality),
    ADV(damageModelsEnabled),
    ADV_LEVELS(decalQuality, 0, 2, 2, kTwoPairs, kTwoPairsHelp),
    {SYS(advancedGraphics, decorationResolutionShift), "advancedGraphics.decorationResolutionShift", kGraphicsTab,
     kAdvancedSection, {true, 0, 3, 1}, "Decoration Resolution Shift", false, nullptr, 0,
     "Halves the decoration render targets per step: 0 = 2048, 1 = 1024, 2 = 512, 3 = 256 pixels.", 1},
    ADV_STEPPER(deepsurfaceQuality),
    ADV(directionalScreenSpaceShadowQuality),
    ADV_LEVELS(furDisplayQuality, 0, 2, 2, kTwoPairs, kTwoPairsHelp),
    ADV(hairGpuMemoryBudget),
    ADV_STEPPER(hairSimulationQuality),
    ADV(lodScale),
    ADV(smallCullThreshold),
    ADV_SLIDER(maxTexUpgradesPerFrame, true, 1, 64, 1),
    ADV(textureStreamingQuality),
    ADV_SLIDER(lensFlaresScreenResDivExponent, true, 0, 4, 1),
    ADV(motionBlur),
    ADV(motionBlurLimit),
    ADV(motionBlurScale),
    ADV_LEVELS(particleLightingQuality, 0, 2, 2, kLowOrAbove, kLowOrAboveHelp),
    ADV(pedPropMaxTextureQuality),
    ADV_LEVELS(rtDirectionalShadows, 0, 2, 2, kLowOrAbove, kLowOrAboveHelp),
    ADV_LEVELS(rtLocalShadows, 0, 2, 2, kLowOrAbove, kLowOrAboveHelp),
    ADV(rtDynamicShadows),
    ADV(shadowAlphaShadowQuality),
    ADV(shadowAlphaTintedShadows),
    ADV_LEVELS(shadowGrassShadows, 0, 2, 2, kLowOrAbove, kLowOrAboveHelp),
    ADV(shadowParticleShadows),
    ADV(shadowSoftShadows),
    ADV(sharpenEnabled),
    ADV_LEVELS(terrainQuality, 0, 2, 1, kUpToHigh, kUpToHighHelp),
    ADV(treeQuality),
    ADV(treeTessellationEnabled),
    ADV(imposterQuality),  // never on the tab: the title makes no row for it (open, see docs/title_settings.md)
    ADV(vehicleLodBias),
    ADV(vehicleMaxTextureQuality),
    ADV_SLIDER(vehicleHDCount),
    ADV(volumetricsLightingQuality),
    ADV(volumetricsRaymarchQuality),
    ADV(volumetricsRaymarchResolutionUnclamped),
    ADV_LEVELS(waterLightingQuality, 0, 2, 2, kLowOrAbove, kLowOrAboveHelp),
    ADV_SLIDER(waterReflectionResX, true, 128, 2048, 128),
    ADV_SLIDER(waterReflectionResY, true, 128, 2048, 128),
    ADV_STEPPER(waterSimulationQuality),
    ADV(waterSurfaceWaveSimQuality),
    ADV(waterTessellationQuality),
    ADV_STEPPER(weaponMaxTextureQuality),
    ADV(worldHeightShadowQuality),
    ADV(vrsEnabled),
    ADV(timecycleQuality),
    ADV(manualMipBias),
#undef ADV
#undef ADV_LEVELS
#undef ADV_SLIDER
#undef ADV_STEPPER
    {SYS(physics, quality), "physics.quality", kGraphicsTab, kAdvancedSection, {}, "Physics Quality"},
    // The performance overlay's settings: rows of our own on the Video tab (inject_rows), saved in settings.toml's
    // [overlay]; F2 still steps it Full, Compact, hidden for the session
    {0xF000, "overlay.mode", kVideoTab, kOverlaySection, {}, "Performance Overlay", false, &kOverlayModeChoices, 0,
     "Full: frame rate, frame times, GPU and CPU load, memory. Compact: one row with the frame rate, 1% low and CPU "
     "and GPU load. F2 switches between them and hides it.", 0, &g_overlay[0]},
    {0xF001, "overlay.position", kVideoTab, kOverlaySection, {}, "Position", false, &kOverlayPositionChoices, 0,
     "Where on the screen the overlay sits.", 0, &g_overlay[1]},
    // plain integer sliders, the row writing the percentage itself: a stepped slider's snap needs the page to refresh
    // the row after it, which only the title's change handler does (test88: they flickered between two sizes)
    {0xF002, "overlay.scale", kVideoTab, kOverlaySection, {true, 50, 200, 5}, "Scale (%)", false, nullptr, 0,
     "The overlay's size in percent; 100 is its size at 1440p, and it follows the window's height.", 1, &g_overlay[2]},
    {0xF003, "overlay.opacity", kVideoTab, kOverlaySection, {true, 0, 100, 5}, "Background Opacity (%)", false, nullptr,
     0, "How opaque the overlay's background is, in percent.", 1, &g_overlay[3]},
};
constexpr std::uint16_t kFrameRateLimitOffset = SYS(video, frameRateLimit);  // inject_rows' anchor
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

// A stepper's "n / count": 0x1423A3770 publishes the row's index (value - min, hash 0x3DBCF2F4, row +0x78) and count
// (max - min, hash 0x3790F4F2, row +0x7C) through 0x1423A38E0, without the step. Its two calls come here: a row whose
// range is ours and steps by more than 1 publishes them in steps. The row's member reference is at row +0x40 (row
// +0x50 is the enum's type data): an object whose +8 is the member's description, the first field of which our range
// object took (the title's own attribute object on every other row)
constexpr std::uint32_t kPublishRva = 0x23A38E0;
constexpr std::uint32_t kPublishIndexCallRva = 0x23A3829, kPublishCountCallRva = 0x23A384C;
constexpr std::uint32_t kIndexHash = 0x3DBCF2F4, kCountHash = 0x3790F4F2;
using Publish = std::uint64_t(RT_CALLBACK*)(std::int32_t* slot, std::int32_t value, void* context, std::uint32_t hash);
Publish g_publish = nullptr;

std::uint64_t RT_CALLBACK publish_in_steps(std::int32_t* slot, std::int32_t value, void* context, std::uint32_t hash) {
    const std::size_t back = hash == kIndexHash ? 0x78 : (hash == kCountHash ? 0x7C : 0);

    if (back) {
        const auto* row = reinterpret_cast<const std::uint8_t*>(slot) - back;
        const auto* reference = *reinterpret_cast<const std::uintptr_t* const*>(row + 0x40);

        if (reference && reference[1]) {
            const auto* range = *reinterpret_cast<const RangeObject* const*>(reference[1]);

            if (range && range->vtable == &kRangeVtable && range->step > 1) {
                value /= range->step;
            }
        }
    }

    return g_publish(slot, value, context, hash);
}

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
    std::uint32_t value = 0;  // the row's value: kChoiceBase + place * 0x100 + choice, or a stepped slider's position
    std::uint32_t last = 0;   // a stepped slider's position before the change
};

std::size_t slider_choice(const Choices& c, std::int32_t current) {
    for (std::size_t i = 0; i < c.count; ++i)
        if (c.items[i].value == current) return i;
    for (std::size_t i = 0; i < c.count; ++i)
        if (c.items[i].value == c.fallback) return i;
    return 0;
}
ChoiceRow g_choice_rows[std::size(kPlaces)];

std::int32_t& member_at(std::uint8_t* block, std::uint16_t offset) {
    return *reinterpret_cast<std::int32_t*>(block + offset);
}

// The value a place's row reads and writes: a setting of ours, or its member (or target) in the block
std::int32_t& value_of(std::uint8_t* block, const Place& p) {
    return p.store ? *p.store : member_at(block, p.target ? p.target : p.offset);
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
        pages_ok.insert(page);
    }
    return true;
}

// A placed member's row: its value (ours for the picker and choice rows), and our attribute object on its description
// while the title makes the row
std::uint64_t place_row(void* context, void** reference, const Place* place, AttrObject** description,
                        const std::uint8_t* block) {
    void* walked[3] = {reference[0], reference[1], reference[2]};

    // a level the row does not offer becomes its equal among those it does: the game draws both the same
    if (place->snap) {
        std::int32_t& level = value_of(const_cast<std::uint8_t*>(block), *place);

        if (level >= 0 && level < 6) {
            level = place->snap[level];
        }
    }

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
    } else if (place->choices && place->choices->slider) {
        const Choices& c = *place->choices;
        const std::uint16_t target = place->target ? place->target : place->offset;
        ChoiceRow& row = g_choice_rows[static_cast<std::size_t>(place - kPlaces)];
        row.value = row.last = static_cast<std::uint32_t>(
            c.items[slider_choice(c, value_of(const_cast<std::uint8_t*>(block), *place))].position);
        keep_range(description, c.items[0].position, c.items[c.count - 1].position, 1);
        walked[2] = &row.value;
    } else if (place->choices) {
        // the row steps through the choices in a value of ours; settings_page_value_changed writes the chosen one
        const auto i = static_cast<std::size_t>(place - kPlaces);
        const std::uint16_t target = place->target ? place->target : place->offset;
        const std::int32_t current = value_of(const_cast<std::uint8_t*>(block), *place);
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
    *description = &object;
    const std::uint64_t r = g_walk(context, walked);
    *description = object.original;
    return r;
}

// Rows with no member of the title's block (a Place with a store): a member and description of our own, copied from
// the frame rate limit's (an integer member: the same row kind), whose attribute object is ours while the title makes
// the row; the row's value is ours, and value_changed_hook sends a change to the setting instead of the block
void inject_rows(void* context, void** reference, AttrObject** description, const std::uint8_t* block) {
    struct Synthetic {
        alignas(16) std::uint8_t member[0x40];
        alignas(16) std::uint8_t description[0x60];
        bool made = false;
    };
    static Synthetic synthetic[std::size(kPlaces)];
    // the overlay's settings as they are now (F2 may have changed its mode since the last time)
    const bootytrap::perf_overlay::Settings o = bootytrap::perf_overlay::settings();
    g_overlay[0] = o.mode, g_overlay[1] = o.position, g_overlay[2] = o.scale, g_overlay[3] = o.opacity;
    for (std::size_t i = 0; i < std::size(kPlaces); ++i) {
        const Place& p = kPlaces[i];
        if (!p.store || p.tab == kHidden) continue;
        Synthetic& m = synthetic[i];
        // made once and kept: keep_range finds a description's range object by its address and installs it only the
        // first time, so a copy made again would lose ours (test87: the rows took the frame rate limit's range)
        if (!m.made) {
            m.made = true;
            std::memcpy(m.member, reference[0], sizeof(m.member));
            std::memcpy(m.description, description, sizeof(m.description));
            // the description's first qword is its attribute object: the title's own, not a range object of ours
            // that keep_range put in front of the frame rate limit's
            auto*& first = *reinterpret_cast<AttrObject**>(m.description);
            if (first && first->vtable == &kRangeVtable) first = reinterpret_cast<RangeObject*>(first)->original;
            *reinterpret_cast<void**>(m.member + 8) = m.description;
        }
        void* ref[3] = {m.member, reference[1], p.store};
        place_row(context, ref, &p, reinterpret_cast<AttrObject**>(m.description), block);
    }
}

// The walk's callback for one member reference {member, structure, value}: for a member placed here, its description
// points at our attribute object while the title decides about it and makes its row, then back at its own
std::uint64_t RT_CALLBACK walk_hook(void* context, void** reference) {
    auto** ctx = static_cast<std::uint8_t**>(context);
    auto* member = static_cast<std::uint8_t*>(reference[0]);
    if (!member) return g_walk(context, reference);
    const std::uint8_t* block = ctx[3] + kBlockFromRows;
    const std::ptrdiff_t offset = static_cast<std::uint8_t*>(reference[2]) - block;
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
    if (!place) return g_walk(context, reference);
    if (!description || !writable(description)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            BT_WARN("settings menu", "%s: the member description at %p cannot be made writable, left to the title\n",
                    place->name, static_cast<void*>(description));
        return g_walk(context, reference);
    }
    const std::uint64_t r = place_row(context, reference, place, description, block);
    // the performance overlay's rows of our own follow the frame rate limit's (inject_rows)
    if (place->offset == kFrameRateLimitOffset) inject_rows(context, reference, description, block);
    return r;
}

using ValueChanged = void(RT_CALLBACK*)(std::uint8_t* page, void* value);
// settings_page_after_change_a(page): every row of the page refreshes (re-reads its value, index and count)
constexpr std::uint32_t kPageRefreshRowsRva = 0x23ACC70;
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
        if (place.choices->slider) {
            const Choices& c = *place.choices;
            const auto to = static_cast<std::int32_t>(row.value), from = static_cast<std::int32_t>(row.last);
            std::size_t at = slider_choice(c, c.items[0].value);
            for (std::size_t k = 0; k < c.count; ++k) {
                if (c.items[k].position == from) at = k;
            }
            if (to > from) {
                for (std::size_t k = 0; k < c.count; ++k)
                    if (c.items[k].position >= to) { at = k; break; }
                if (c.items[c.count - 1].position < to) at = c.count - 1;
            } else if (to < from) {
                for (std::size_t k = c.count; k-- > 0;)
                    if (c.items[k].position <= to) { at = k; break; }
                if (c.items[0].position > to) at = 0;
            }
            std::int32_t& member = value_of(page + kBlockInPage, place);
            BT_INFO("settings menu", "%s: %d -> %d (%s)\n", place.target ? "render scale" : place.name, member,
                    c.items[at].value, c.items[at].text);
            member = c.items[at].value;
            row.value = row.last = static_cast<std::uint32_t>(c.items[at].position);
            value = &member;
            break;
        }
        const std::size_t at = row.value - kChoiceBase - static_cast<std::uint32_t>(i << 8);
        if (at >= row.count.load(std::memory_order_relaxed)) break;
        std::uint8_t* block = page + kBlockInPage;
        std::int32_t& member = value_of(block, place);
        std::int32_t next = row.values[at];
        if (place.choices->any_nonzero && next != 0) next = member != 0 ? member : place.choices->on;
        BT_INFO("settings menu", "%s: %d -> %d (%s)\n", place.target ? "render scale" : place.name, member, next,
                row.texts[at].c_str());
        member = next;
        value = &member;
        break;
    }
    // a setting of ours: to the overlay at once (and settings.toml's [overlay]), nothing in the title's block. The
    // rows republish their value, index and count only when the page refreshes them, which the title's change handler
    // ends with: settings_page_after_change_a (each row's refresh, vtable +0x48), not the handler's marking of a
    // change (test88: the stepper kept "2 / 3" while its name changed)
    for (const Place& place : kPlaces)
        if (place.store && (value == place.store || value == &g_choice_rows[std::size_t(&place - kPlaces)].value)) {
            bootytrap::perf_overlay::set_settings({g_overlay[0], g_overlay[1], g_overlay[2], g_overlay[3]});
            reinterpret_cast<void(RT_CALLBACK*)(std::uint8_t*)>(g_base + kPageRefreshRowsRva)(page);
            return;
        }
    g_value_changed(page, value);
}

using AccountService = std::uint8_t(RT_CALLBACK*)(std::uint32_t user);
using LaunchApp = void(RT_CALLBACK*)(void* manager, std::uint32_t app, std::uint32_t entry, void* params, std::uint8_t);
using LaunchParams = void(RT_CALLBACK*)(void* params, std::uint32_t context);
AccountService g_account_service = nullptr;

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

// Our texts for our ids
const TextEntry kSettingsPrompt{&kTextVtable, "Settings"};

void* RT_CALLBACK text_find_hook(std::uint64_t* table, std::uint32_t hash, std::uint8_t exact, void* handle) {
    // the start screen's Triangle prompt names what it opens now (the title's "Settings"), also while Settings closes
    // (the start screen asks again then)
    for (const TextRedirect& r : kTextRedirects) {
        if (hash != r.ours) continue;
        if (void* title = g_text_find(table, r.title, exact, handle)) return title;
        break;  // the title's is not loaded (as while Settings is open): ours
    }
    if (hash == kAccountPickerText) {
        void* entry = g_text_find(table, hash, exact, handle);
        if (handle)
            reinterpret_cast<HandleSet>(g_base + kHandleSetRva)(handle,
                                                                *reinterpret_cast<std::uint64_t*>(g_base + kAnyTableRva), 0);
        (void)entry;
        return const_cast<TextEntry*>(&kSettingsPrompt);
    }
    if (void* entry = g_text_find(table, hash, exact, handle)) return entry;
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
        {"fsr", "FSR"}, {"taa", "TAA"}, {"gpu", "GPU"}, {"res", "Resolution"}, {"tex", "Texture"}, {"div", "Divisor"}};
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
    g_texts[kOverlaySection] = "Performance Overlay";
    g_texts[0x50A5E9C8] = "Ultra";  // quality value names the console's tables lack (see kTextRedirects)
    g_texts[0xC7506FEE] = "Custom";
    g_texts[0x1A2C3409] = "Special";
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

// The stepper's index and count calls go through publish_in_steps (rel32 calls retargeted at a thunk near them)
void redirect_publish(std::uint8_t* base) {
    const auto target = reinterpret_cast<std::uintptr_t>(base) + kPublishRva;

    for (const auto rva : {kPublishIndexCallRva, kPublishCountCallRva}) {
        std::int32_t rel;
        std::memcpy(&rel, base + rva + 1, 4);

        if (base[rva] != 0xE8 || reinterpret_cast<std::uintptr_t>(base + rva + 5) + rel != target) {
            BT_WARN("settings menu", "stepper publish call at RVA 0x%x is not the expected one: counts keep the step\n", rva);
            return;
        }
    }

    auto* thunk = bootytrap::hooks::make_jump_thunk(base + kPublishIndexCallRva, reinterpret_cast<const void*>(&publish_in_steps));

    if (!thunk) {
        BT_WARN("settings menu", "no thunk near the stepper publish calls: counts keep the step\n");
        return;
    }

    g_publish = reinterpret_cast<Publish>(target);

    for (const auto rva : {kPublishIndexCallRva, kPublishCountCallRva}) {
        rt::os::vm::Protect old{};

        if (!rt::os::vm::protect(base + rva, 5, rt::os::vm::kReadWriteExecute, &old)) {
            BT_WARN("settings menu", "stepper publish call at RVA 0x%x not writable\n", rva);
            continue;
        }

        const auto rel = std::int32_t(reinterpret_cast<std::intptr_t>(thunk) - reinterpret_cast<std::intptr_t>(base + rva + 5));
        std::memcpy(base + rva + 1, &rel, 4);
        rt::os::vm::protect(base + rva, 5, old);
        rt::os::vm::flush_code(base + rva, 5);
    }
}

}  // namespace

void install(std::uint8_t* base) {
    g_base = base;
    build_texts();
    g_text_find = reinterpret_cast<TextFind>(hook(kTextFindRva, kTextFindEntry, sizeof(kTextFindEntry),
                                                  reinterpret_cast<std::uintptr_t>(&text_find_hook), "the text find"));
    g_walk = reinterpret_cast<Walk>(
        hook(kWalkRva, kWalkEntry, sizeof(kWalkEntry), reinterpret_cast<std::uintptr_t>(&walk_hook), "the row walk"));
    if (!g_walk) return;  // tabs without their rows would only show the title's untouched Graphics members
    g_pool_init = reinterpret_cast<PoolInit>(hook(kRowPoolInitRva, kRowPoolInitEntry, sizeof(kRowPoolInitEntry),
                                                  reinterpret_cast<std::uintptr_t>(&row_pool_init_hook), "the row pool"));
    if (!g_pool_init) return;  // the Graphics tab's rows would not fit
    g_value_changed = reinterpret_cast<ValueChanged>(hook(kValueChangedRva, kValueChangedEntry, sizeof(kValueChangedEntry),
                                                          reinterpret_cast<std::uintptr_t>(&value_changed_hook),
                                                          "settings_page_value_changed"));
    if (!g_value_changed) return;  // the resolution picker could not write its choice
    g_account_service = reinterpret_cast<AccountService>(
        hook(kAccountServiceRva, kAccountServiceEntry, sizeof(kAccountServiceEntry),
             reinterpret_cast<std::uintptr_t>(&account_service_hook), "the account service (start screen Settings)"));
    g_add_tab = reinterpret_cast<AddTab>(hook(kAddTabRva, kAddTabEntry, sizeof(kAddTabEntry),
                                              reinterpret_cast<std::uintptr_t>(&add_tab_hook), "settings_page_add_tab"));
    redirect_publish(base);
    if (g_add_tab)
        BT_INFO("settings menu", "Video and Graphics tabs, %zu member(s) placed, %zu text(s)%s\n", std::size(kPlaces),
                g_texts.size(), g_text_find ? "" : " (not served: the text find is not hooked)");
}
#else
void install(std::uint8_t*) {}
#endif

}  // namespace rt::settings_menu
