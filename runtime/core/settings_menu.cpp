#include "core/settings_menu.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <iterator>
#include <mutex>
#include <set>

#include "core/log.h"
#include "core/title_settings_block.h"
#include "os/vm.h"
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
constexpr std::uint32_t kAttrMinRva = 0x98D4AC0, kAttrMaxRva = 0x98D4AC4, kAttrStepRva = 0x98D4AD0;
// The walked block is the Settings page's edited copy: page +0x10, the walk's rows object at page +0x1008
constexpr std::ptrdiff_t kBlockFromRows = 0x10 - 0x1008;

struct Range {
    bool set = false;
    std::int32_t min = 0, max = 0, step = 0;  // the title's integer slider attributes
};

struct Place {
    std::uint16_t offset;  // in the block
    const char* name;      // for the log
    std::uint32_t tab;     // kHidden takes a member off its tab
    std::uint32_t section;
    Range range;
};

#define SYS(part, member) \
    static_cast<std::uint16_t>(offsetof(Block, system) + offsetof(System, part) + offsetof(decltype(System::part), member))
#define SYS2(part, sub, member)                                                                                       \
    static_cast<std::uint16_t>(offsetof(Block, system) + offsetof(System, part) + offsetof(decltype(System::part), sub) + \
                               offsetof(decltype(decltype(System::part)::sub), member))

// Only members the title's code reads (docs/title_settings.md, "Which settings do something")
const Place kPlaces[] = {
    // Video
    {SYS2(video, resolutionFullscreen, width), "video.resolutionFullscreen.width", kVideoTab, kVideoPage, {}},
    {SYS2(video, resolutionFullscreen, height), "video.resolutionFullscreen.height", kVideoTab, kVideoPage, {}},
    {SYS(video, frameRateLimit), "video.frameRateLimit", kVideoTab, kVideoPage, {}},
    {SYS(video, vSync), "video.vSync", kVideoTab, kVideoPage, {true, 0, 2, 1}},
    {SYS(video, tripleBuffered), "video.tripleBuffered", kVideoTab, kVideoPage, {}},
    {SYS(graphics, fsrQuality), "graphics.fsrQuality", kVideoTab, kVideoPage, {}},
    {SYS(advancedGraphics, scalingMode), "advancedGraphics.scalingMode", kVideoTab, kVideoPage, {}},
    // Graphics: the title's members nothing reads come off it
    {SYS(graphics, graphicsQualityPreset), "graphics.graphicsQualityPreset", kHidden, 0, {}},
    {SYS(graphics, textureQuality), "graphics.textureQuality", kHidden, 0, {}},
    {SYS(graphics, volumetricsQuality), "graphics.volumetricsQuality", kHidden, 0, {}},
    {SYS(graphics, m_c46ab757), "graphics.0xc46ab757", kHidden, 0, {}},
    {SYS(graphics, m_64c0d88e), "graphics.0x64c0d88e", kHidden, 0, {}},
    // Graphics, Advanced section
#define ADV(member, ...) {SYS(advancedGraphics, member), "advancedGraphics." #member, kGraphicsTab, kAdvancedSection, {__VA_ARGS__}}
    ADV(alphaTransmission),
    ADV(bvhQuality),
    ADV(damageModelsEnabled),
    ADV(decalQuality),
    ADV(decorationResolutionShift),
    ADV(deepsurfaceQuality),
    ADV(directionalScreenSpaceShadowQuality),
    ADV(furDisplayQuality),
    ADV(hairSimulationQuality),
    ADV(lodScale),
    ADV(smallCullThreshold),
    ADV(maxTexUpgradesPerFrame, true, 1, 64, 1),
    ADV(textureStreamingQuality),
    ADV(lensFlaresScreenResDivExponent, true, 0, 4, 1),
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
    ADV(vehicleHDCount),
    ADV(volumetricsLightingQuality),
    ADV(volumetricsRaymarchQuality),
    ADV(volumetricsRaymarchResolutionUnclamped),
    ADV(waterLightingQuality),
    ADV(waterReflectionResX, true, 128, 2048, 128),
    ADV(waterReflectionResY, true, 128, 2048, 128),
    ADV(waterSimulationQuality),
    ADV(waterTessellationQuality),
    ADV(weaponMaxTextureQuality),
    ADV(worldHeightShadowQuality),
    ADV(vrsEnabled),
    ADV(timecycleQuality),
    ADV(manualMipBias),
#undef ADV
    {SYS(physics, quality), "physics.quality", kGraphicsTab, kAdvancedSection, {}},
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
};

void* ours(AttrObject* o, std::uint32_t id) {
    if (id == attr(kAttrTabRva)) return o->tab;
    if (id == attr(kAttrSectionRva)) return o->place->tab == kHidden ? nullptr : &o->section;
    const Range& r = o->place->range;
    if (r.set) {
        if (id == attr(kAttrMinRva)) return const_cast<std::int32_t*>(&r.min);
        if (id == attr(kAttrMaxRva)) return const_cast<std::int32_t*>(&r.max);
        if (id == attr(kAttrStepRva)) return const_cast<std::int32_t*>(&r.step);
    }
    return nullptr;
}
bool RT_CALLBACK attr_has(AttrObject* o, std::uint32_t id) {
    if (ours(o, id)) return true;
    return o->original && o->original->vtable->has(o->original, id);
}
void* RT_CALLBACK attr_get(AttrObject* o, std::uint32_t id) {
    if (void* v = ours(o, id)) return v;
    return o->original ? o->original->vtable->get(o->original, id) : nullptr;
}
std::uint64_t RT_CALLBACK attr_third(AttrObject* o) {
    return o->original ? o->original->vtable->third(o->original) : 0;
}
const AttrVtable kAttrVtable{&attr_has, &attr_get, &attr_third};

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
        const auto r = rt::os::vm::query(reinterpret_cast<void*>(page));
        if (!r || r->state != rt::os::vm::State::committed) return false;
        const auto a = r->protect.access;
        if (a != rt::os::vm::Access::read_write && a != rt::os::vm::Access::read_write_execute) {
            if (a != rt::os::vm::Access::read ||
                !rt::os::vm::protect(reinterpret_cast<void*>(page), 0x1000, rt::os::vm::kReadWrite))
                return false;
            BT_INFO("settings menu", "member descriptions page %p made writable\n", reinterpret_cast<void*>(page));
        }
        pages_ok.insert(page);
    }
    return true;
}

// The walk's callback for one member reference {member, structure, value}: for a member placed here, its description
// points at our attribute object while the title decides about it and makes its row, then back at its own
std::uint64_t RT_CALLBACK walk_hook(void* context, void** reference) {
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
    const Place* place = find(offset);
    if (!place) return g_walk(context, reference);
    auto** description = *reinterpret_cast<AttrObject***>(member + 8);
    if (!description || !writable(description)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            BT_WARN("settings menu", "%s: the member description at %p cannot be made writable, left to the title\n",
                    place->name, static_cast<void*>(description));
        return g_walk(context, reference);
    }
    AttrObject object{&kAttrVtable, place, *description, {static_cast<std::int32_t>(place->tab),
                                                          static_cast<std::int32_t>(place->tab)},
                      place->section};
    *description = &object;
    const std::uint64_t r = g_walk(context, reference);
    *description = object.original;
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1) < 4)
        BT_INFO("settings menu", "%s at block +0x%tx: %s\n", place->name, offset,
                place->tab == kVideoTab ? "Video" : place->tab == kGraphicsTab ? "Graphics" : "hidden");
    return r;
}

// Video and Graphics go before the title's first tab, through the title's own adder
void RT_CALLBACK add_tab_hook(void* vm, const std::uint32_t* id, std::uint32_t name, std::uint32_t page,
                              std::uint32_t layout) {
    if (*id == kControlsTab) {
        const std::uint32_t video = kVideoTab, graphics = kGraphicsTab;
        g_add_tab(vm, &video, kVideoName, kVideoPage, kDefaultLayout);
        g_add_tab(vm, &graphics, kGraphicsName, kGraphicsPage, kDefaultLayout);
    }
    g_add_tab(vm, id, name, page, layout);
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

void install(std::uint8_t* base) {
    g_base = base;
    g_walk = reinterpret_cast<Walk>(
        hook(kWalkRva, kWalkEntry, sizeof(kWalkEntry), reinterpret_cast<std::uintptr_t>(&walk_hook), "the row walk"));
    if (!g_walk) return;  // tabs without their rows would only show the title's untouched Graphics members
    g_add_tab = reinterpret_cast<AddTab>(hook(kAddTabRva, kAddTabEntry, sizeof(kAddTabEntry),
                                              reinterpret_cast<std::uintptr_t>(&add_tab_hook), "settings_page_add_tab"));
    if (g_add_tab) BT_INFO("settings menu", "Video and Graphics tabs, %zu member(s) placed\n", std::size(kPlaces));
}
#else
void install(std::uint8_t*) {}
#endif

}  // namespace rt::settings_menu
