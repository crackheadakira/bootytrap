// DEBUG: where the title's Scaleform UI draws (BOOTYTRAP_UI_CENSUS=1). The game's HAL subclass (vtable 0x146568df0)
// begins each scene in its slot 0x280 (FUN_14538bff0), which wraps the colour and depth targets bound in the HAL's
// render context (HAL +0x9bb0; context +0x12640 colour, +0x12680 depth) as the UI's target. The slot goes through a
// wrapper that counts scenes per HAL and target; every 5 s a line, and each new target's first words once, to match
// against the planes PresentX shows (d3d12/xs/xbox_present.cpp logs those with the census on).
// The display-object vtable 0x1461b1bf0 (Scaleform objects the game's C++ moves) also goes through wrappers on its
// SetPosition (+0x200), SetX (+0x260) and SetY (+0x268) slots: calls, distinct objects and the last value per return
// address, the top callers every 5 s, to find the code that positions the world markers each frame.
// Scaleform's snapshot apply (sfContext_NextCapture, 0x14503ced0) is reached through its two call sites in
// sfMovieDisplayHandle_NextCapture: before each apply, every node the snapshot changes has its old and new data
// compared, and once a second the differing dwords of the first changed nodes are logged, to find the node matrix.
#include "diag/ui_census.h"

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/switches.h"
#include "os/vm.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace bootytrap::ui_census {
namespace {

constexpr std::size_t kHalVtableRva = 0x6568df0, kSceneSlot = 0x280 / 8, kSceneRva = 0x538bff0;
constexpr std::size_t kContext = 0x9bb0, kColour = 0x12640, kDepth = 0x12680;

using Scene = std::uint64_t(WINAPI*)(void* hal);
Scene g_scene = nullptr;
std::mutex g_mutex;
std::map<std::pair<std::uintptr_t, std::uintptr_t>, std::uint64_t> g_scenes;  // (HAL, colour target) -> scenes
std::set<std::uintptr_t> g_dumped;
std::chrono::steady_clock::time_point g_reported{};

constexpr std::size_t kObjectVtableRva = 0x61b1bf0;
constexpr std::size_t kPositionSlot = 0x200 / 8, kXSlot = 0x260 / 8, kYSlot = 0x268 / 8;
constexpr std::size_t kPositionRva = 0x23117b0, kXRva = 0x2311900, kYRva = 0x23119d0;

using SetPosition = std::uint64_t(WINAPI*)(void* object, const float* xy);
using SetCoordinate = std::uint64_t(WINAPI*)(void* object, float value);

struct Writer {
    std::uint64_t calls = 0;
    std::set<void*> objects;
    float x = 0, y = 0;
    char kind = ' ';
};

std::uintptr_t g_base = 0;
SetPosition g_set_position = nullptr;
SetCoordinate g_set_x = nullptr, g_set_y = nullptr;
std::mutex g_writer_mutex;
std::map<std::uintptr_t, Writer> g_writers;
std::chrono::steady_clock::time_point g_writers_reported{};

void report_writers_locked() {
    const auto now = std::chrono::steady_clock::now();

    if (now - g_writers_reported < std::chrono::seconds(5)) {
        return;
    }

    g_writers_reported = now;
    std::vector<std::pair<std::uintptr_t, const Writer*>> top;

    for (const auto& [caller, w] : g_writers) {
        top.emplace_back(caller, &w);
    }

    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second->calls > b.second->calls; });

    for (std::size_t i = 0; i < top.size() && i < 16; ++i) {
        const auto& w = *top[i].second;
        BT_INFO("ui census", "position writer +0x%llx (%c): %llu calls, %zu objects, last (%.1f, %.1f)\n",
                (unsigned long long)top[i].first, w.kind, (unsigned long long)w.calls, w.objects.size(), w.x, w.y);
    }
}

void note_write(void* caller, void* object, char kind, float x, float y) {
    std::lock_guard lock(g_writer_mutex);
    auto& w = g_writers[reinterpret_cast<std::uintptr_t>(caller) - g_base];
    ++w.calls;
    w.kind = kind;

    if (w.objects.size() < 4096) {
        w.objects.insert(object);
    }

    if (kind != 'y') {
        w.x = x;
    }

    if (kind != 'x') {
        w.y = y;
    }

    report_writers_locked();
}

std::uint64_t WINAPI set_position(void* object, const float* xy) {
    note_write(__builtin_return_address(0), object, 'p', xy[0], xy[1]);

    return g_set_position(object, xy);
}

std::uint64_t WINAPI set_x(void* object, float value) {
    note_write(__builtin_return_address(0), object, 'x', value, 0);

    return g_set_x(object, value);
}

std::uint64_t WINAPI set_y(void* object, float value) {
    note_write(__builtin_return_address(0), object, 'y', 0, value);

    return g_set_y(object, value);
}

constexpr std::size_t kApplyRva = 0x503ced0;
constexpr std::size_t kApplyCallRvas[] = {0x503ce3e, 0x503ce87};
constexpr std::size_t kQueue = 0xf0, kQueued = 0xf8, kSnapshotFrame = 0x48;
constexpr std::size_t kPages = 0x8, kPageNext = 0x8, kPageEntries = 0x10, kPageData = 0x28;
constexpr std::size_t kEntriesPerPage = (0x1000 - 0x30) / 72, kDumpBytes = 0x80;

using Apply = std::uint64_t(WINAPI*)(void* context, void** snapshot, void* notify, std::uint64_t frame);

Apply g_apply = nullptr;
std::chrono::steady_clock::time_point g_dumped_at{};

std::uintptr_t at(std::uintptr_t base, std::size_t offset) {
    return *reinterpret_cast<const std::uintptr_t*>(base + offset);
}

void dump_change(std::uintptr_t entry_page, std::size_t index, std::uintptr_t old_data, std::uintptr_t new_data) {
    const auto* a = reinterpret_cast<const std::uint32_t*>(old_data);
    const auto* b = reinterpret_cast<const std::uint32_t*>(new_data);
    std::string line;

    for (std::size_t i = 0; i < kDumpBytes / 4; ++i) {
        if (a[i] == b[i]) {
            continue;
        }

        float fa, fb;
        std::memcpy(&fa, &a[i], 4);
        std::memcpy(&fb, &b[i], 4);
        char item[80];
        std::snprintf(item, sizeof item, " +%02zx %08x>%08x (%g>%g)", i * 4, a[i], b[i], fa, fb);
        line += item;
    }

    BT_INFO("ui census", "node %p data vtable %p:%s\n", reinterpret_cast<void*>(entry_page + 0x30 + index * 72),
            reinterpret_cast<void*>(at(new_data, 0)), line.empty() ? " (no dword differs)" : line.c_str());
}

void compare_snapshot(void* context, std::uint64_t frame) {
    const auto ctx = reinterpret_cast<std::uintptr_t>(context);

    if (!at(ctx, kQueued)) {
        return;
    }

    const auto snapshot = at(at(ctx, kQueue), 0);

    if (!snapshot || (frame && at(snapshot, kSnapshotFrame) > frame)) {
        return;
    }

    const auto now = std::chrono::steady_clock::now();

    if (now - g_dumped_at < std::chrono::seconds(1)) {
        return;
    }

    g_dumped_at = now;
    std::size_t pages = 0, changed = 0, dumped = 0;

    for (auto page = at(snapshot, kPages + kPageNext); page != snapshot + kPages; page = at(page, kPageNext)) {
        ++pages;
        const auto entry_page = at(page, kPageEntries);
        const auto old_page = entry_page ? at(entry_page, kPageData) : 0;

        if (!old_page) {
            continue;
        }

        for (std::size_t i = 0; i < kEntriesPerPage; ++i) {
            const auto old_data = at(old_page, kPageData + i * 8), new_data = at(page, kPageData + i * 8);

            if (!old_data || !new_data || old_data == new_data) {
                continue;
            }

            ++changed;

            if (dumped < 12) {
                dump_change(entry_page, i, old_data, new_data);
                ++dumped;
            }
        }
    }

    BT_INFO("ui census", "snapshot %p (frame %llu): %zu pages, %zu nodes changed\n", reinterpret_cast<void*>(snapshot),
            (unsigned long long)at(snapshot, kSnapshotFrame), pages, changed);
}

std::uint64_t WINAPI apply(void* context, void** snapshot, void* notify, std::uint64_t frame) {
    compare_snapshot(context, frame);

    return g_apply(context, snapshot, notify, frame);
}

void install_apply(std::uint8_t* image) {
    const auto target = reinterpret_cast<std::uintptr_t>(image) + kApplyRva;

    for (const auto rva : kApplyCallRvas) {
        std::int32_t rel;
        std::memcpy(&rel, image + rva + 1, 4);

        if (image[rva] != 0xE8 || reinterpret_cast<std::uintptr_t>(image + rva + 5) + rel != target) {
            BT_WARN("ui census", "the snapshot apply call at +0x%zx is not the expected one: snapshot census off\n", rva);
            return;
        }
    }

    auto* thunk = hooks::make_jump_thunk(image + kApplyCallRvas[0], reinterpret_cast<const void*>(&apply));

    if (!thunk) {
        BT_WARN("ui census", "no thunk near the snapshot apply calls: snapshot census off\n");
        return;
    }

    g_apply = reinterpret_cast<Apply>(target);

    for (const auto rva : kApplyCallRvas) {
        rt::os::vm::Protect old{};

        if (!rt::os::vm::protect(image + rva, 5, rt::os::vm::kReadWriteExecute, &old)) {
            BT_WARN("ui census", "could not write the snapshot apply call at +0x%zx\n", rva);
            continue;
        }

        const auto rel = std::int32_t(reinterpret_cast<std::intptr_t>(thunk) -
                                      reinterpret_cast<std::intptr_t>(image + rva + 5));
        std::memcpy(image + rva + 1, &rel, 4);
        rt::os::vm::protect(image + rva, 5, old);
        rt::os::vm::flush_code(image + rva, 5);
    }

    BT_INFO("ui census", "on: Scaleform snapshot applies are compared node by node\n");
}

void install_writers(std::uint8_t* image) {
    auto* slots = reinterpret_cast<std::uint64_t*>(image + kObjectVtableRva);
    const auto base = reinterpret_cast<std::uint64_t>(image);

    if (slots[kPositionSlot] != base + kPositionRva || slots[kXSlot] != base + kXRva ||
        slots[kYSlot] != base + kYRva) {
        BT_WARN("ui census", "the display-object vtable does not hold the expected setters: position census off\n");
        return;
    }

    g_base = base;
    g_set_position = reinterpret_cast<SetPosition>(slots[kPositionSlot]);
    g_set_x = reinterpret_cast<SetCoordinate>(slots[kXSlot]);
    g_set_y = reinterpret_cast<SetCoordinate>(slots[kYSlot]);
    rt::os::vm::Protect old{};
    const auto bytes = (kYSlot + 1 - kPositionSlot) * sizeof(std::uint64_t);

    if (!rt::os::vm::protect(&slots[kPositionSlot], bytes, rt::os::vm::kReadWrite, &old)) {
        BT_WARN("ui census", "could not write the display-object vtable: position census off\n");
        return;
    }

    slots[kPositionSlot] = reinterpret_cast<std::uint64_t>(&set_position);
    slots[kXSlot] = reinterpret_cast<std::uint64_t>(&set_x);
    slots[kYSlot] = reinterpret_cast<std::uint64_t>(&set_y);
    rt::os::vm::protect(&slots[kPositionSlot], bytes, old);
    BT_INFO("ui census", "on: display-object position writes are counted per caller\n");
}

std::uintptr_t word(std::uintptr_t at, std::size_t offset) {
    return at ? *reinterpret_cast<const std::uintptr_t*>(at + offset) : 0;
}

std::uint64_t WINAPI scene(void* hal) {
    const auto context = word(reinterpret_cast<std::uintptr_t>(hal), kContext);
    const auto colour = word(context, kColour), depth = word(context, kDepth);
    {
        std::lock_guard lock(g_mutex);
        ++g_scenes[{reinterpret_cast<std::uintptr_t>(hal), colour}];

        if (colour && g_dumped.insert(colour).second) {
            const auto* q = reinterpret_cast<const std::uintptr_t*>(colour);
            BT_INFO("ui census", "new UI target %p (depth %p, HAL %p, context %p): %p %p %p %p %p %p %p %p\n",
                    reinterpret_cast<void*>(colour), reinterpret_cast<void*>(depth), hal, reinterpret_cast<void*>(context),
                    reinterpret_cast<void*>(q[0]), reinterpret_cast<void*>(q[1]), reinterpret_cast<void*>(q[2]),
                    reinterpret_cast<void*>(q[3]), reinterpret_cast<void*>(q[4]), reinterpret_cast<void*>(q[5]),
                    reinterpret_cast<void*>(q[6]), reinterpret_cast<void*>(q[7]));
        }

        const auto now = std::chrono::steady_clock::now();

        if (now - g_reported >= std::chrono::seconds(5)) {
            g_reported = now;

            for (const auto& [key, n] : g_scenes) {
                BT_INFO("ui census", "HAL %p into target %p: %llu scenes so far\n", reinterpret_cast<void*>(key.first),
                        reinterpret_cast<void*>(key.second), (unsigned long long)n);
            }
        }
    }

    return g_scene(hal);
}

}  // namespace

bool on() {
    static const bool enabled = sw::get(sw::UI_CENSUS);
    return enabled;
}

void install(std::uint8_t* image) {
    if (!on()) {
        return;
    }

    install_writers(image);
    install_apply(image);
    auto* slots = reinterpret_cast<std::uint64_t*>(image + kHalVtableRva);

    if (slots[kSceneSlot] != reinterpret_cast<std::uint64_t>(image) + kSceneRva) {
        BT_WARN("ui census", "the UI HAL's scene slot does not hold the expected function: census off\n");
        return;
    }

    g_scene = reinterpret_cast<Scene>(slots[kSceneSlot]);
    rt::os::vm::Protect old{};

    if (!rt::os::vm::protect(&slots[kSceneSlot], sizeof(std::uint64_t), rt::os::vm::kReadWrite, &old)) {
        BT_WARN("ui census", "could not write the UI HAL's vtable: census off\n");
        return;
    }

    slots[kSceneSlot] = reinterpret_cast<std::uint64_t>(&scene);
    rt::os::vm::protect(&slots[kSceneSlot], sizeof(std::uint64_t), old);
    BT_INFO("ui census", "on: the UI HAL's scenes are counted per target\n");
}

}  // namespace bootytrap::ui_census
