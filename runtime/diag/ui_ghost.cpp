// TEST: the half-step UI draw frame generation would need (BOOTYTRAP_UI_GHOST=1). When a Scaleform snapshot is applied
// (sfContext_NextCapture, through its two call sites in sfMovieDisplayHandle_NextCapture), every node it changes keeps
// its previous matrix. When the movie is drawn (sfRenderer2D_DrawTreeRoot, called from uiHAL_RenderDisplay), those
// nodes first get the matrix halfway between previous and current at half alpha, are queued in the render cache
// (sfTreeCacheRoot_AddToUpdate) and drawn: the ghost. Then the real values go back, are queued again, and the normal
// draw follows. A moving marker shows a faded copy trailing it by half a game frame; a still one shows once.
// Apply and draw run back to back on one thread (uiHAL_RenderDisplay), so the records are per thread, cleared before
// each movie's NextCapture (its call there is hooked too): a skipped or destroyed movie's nodes never linger.
// Mode 2 checks the path alone: one draw, the changed nodes 200 px (4000 twips) right of their real place. Mode 3 draws
// the ghost after the normal draw, in case a display clears what the movie drew before it. Mode 4 is mode 1 with
// mode 2's shift: whether a draw followed by a second update and draw keeps its own matrices.
// Each queued node also queues its parent for a bounds update when the node's cache flags ask for it, as the game's own
// change notify does (0x14503d4c0): without that the parent keeps culling the node at the bounds of its moved place.
#include "diag/ui_ghost.h"

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/switches.h"
#include "diag/ui_census.h"
#include "os/vm.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace bootytrap::ui_ghost {
namespace {

constexpr std::size_t kApplyRva = 0x503ced0, kDrawRva = 0x53896f0, kAddToUpdateRva = 0x503d720;
constexpr std::size_t kApplyCallRvas[] = {0x503ce3e, 0x503ce87};
constexpr std::size_t kDrawCallRva = 0x41f421;
constexpr std::size_t kNextCaptureRva = 0x503cde0, kNextCaptureCallRva = 0x41f3f3;
constexpr float kOffsetTwips = 4000;

// Context: queued snapshots (array, count); snapshot: capture frame, list of snapshot pages
constexpr std::size_t kQueue = 0xf0, kQueued = 0xf8, kSnapshotFrame = 0x48;
constexpr std::size_t kPages = 0x8, kPageNext = 0x8, kPageEntries = 0x10, kPageData = 0x28;
constexpr std::size_t kEntriesPerPage = (0x1000 - 0x30) / 72;
// Tree node: render cache node; cache node: cache root. Node data: flags, matrix (2D: 2 rows, 3D: 3 rows), cxform
constexpr std::size_t kNodeCache = 0x28, kCacheRoot = 0x20;
constexpr std::size_t kDataFlags = 0xa, kData3d = 0x200, kDataMatrix = 0x10, kDataAlpha = 0x5c;
constexpr std::size_t kCacheParent = 0x30, kCacheFlags = 0x4a;
constexpr std::uint32_t kChangedTransform = 3, kParentBounds = 0x2000001;
constexpr std::uint16_t kCacheParentBounds = 0x20;

using Apply = std::uint64_t(WINAPI*)(void* context, void** snapshot, void* notify, std::uint64_t frame);
using Draw = void(WINAPI*)(void* hal, void* root);
using NextCapture = bool(WINAPI*)(void* handle, void* notify, std::uint64_t frame);
using AddToUpdate = void(WINAPI*)(void* cache_root, void* cache_node, std::uint32_t flags);

struct Previous {
    float matrix[12];
};

Apply g_apply = nullptr;
Draw g_draw = nullptr;
AddToUpdate g_add_to_update = nullptr;
NextCapture g_next_capture = nullptr;
std::uint64_t g_mode = 0;
thread_local std::unordered_map<std::uintptr_t, Previous> t_previous;  // tree node -> matrix before its change

// once a second: whether the ghost draw happens at all, and one blended node's x (old, half, new, in twips)
std::atomic<std::uint64_t> g_draws{0}, g_ghosts{0}, g_blended{0}, g_queued_hal{0};
std::atomic<std::int64_t> g_reported_ms{0};
float g_sample[3] = {};

void report(void* hal) {
    using namespace std::chrono;
    const auto now = duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
    auto last = g_reported_ms.load();

    if (now - last < 1000 || !g_reported_ms.compare_exchange_strong(last, now)) {
        return;
    }

    BT_INFO("ui ghost", "%llu draws, %llu with a ghost, %llu nodes blended, %llu in the HAL's queued mode; "
            "sample x %g > %g > %g (HAL flags 0x%x)\n",
            (unsigned long long)g_draws.exchange(0), (unsigned long long)g_ghosts.exchange(0),
            (unsigned long long)g_blended.exchange(0), (unsigned long long)g_queued_hal.exchange(0), g_sample[0],
            g_sample[1], g_sample[2], *reinterpret_cast<const std::uint32_t*>(static_cast<const char*>(hal) + 0x5c));
}

std::uintptr_t at(std::uintptr_t base, std::size_t offset) {
    return *reinterpret_cast<const std::uintptr_t*>(base + offset);
}

std::uintptr_t node_data(std::uintptr_t node) {
    const auto page = node & ~std::uintptr_t{0xfff};
    const auto index = ((node & 0xfff) - 0x30) / 72;

    return at(at(page, kPageData), kPageData + index * 8);
}

std::size_t matrix_floats(std::uintptr_t data) {
    return (*reinterpret_cast<const std::uint16_t*>(data + kDataFlags) & kData3d) ? 12 : 8;
}

void note_snapshot(void* context, std::uint64_t frame) {
    const auto ctx = reinterpret_cast<std::uintptr_t>(context);

    if (!at(ctx, kQueued)) {
        return;
    }

    const auto snapshot = at(at(ctx, kQueue), 0);

    if (!snapshot || (frame && at(snapshot, kSnapshotFrame) > frame)) {
        return;
    }

    for (auto page = at(snapshot, kPages + kPageNext); page != snapshot + kPages; page = at(page, kPageNext)) {
        const auto entry_page = at(page, kPageEntries);
        const auto old_page = entry_page ? at(entry_page, kPageData) : 0;

        if (!old_page) {
            continue;
        }

        for (std::size_t i = 0; i < kEntriesPerPage; ++i) {
            const auto old_data = at(old_page, kPageData + i * 8), new_data = at(page, kPageData + i * 8);

            if (!old_data || !new_data || old_data == new_data || matrix_floats(old_data) != matrix_floats(new_data)) {
                continue;
            }

            const auto node = entry_page + 0x30 + i * 72;
            // several captures can land before one draw: the ghost blends from the oldest
            auto [it, fresh] = t_previous.try_emplace(node);

            if (fresh) {
                std::memcpy(it->second.matrix, reinterpret_cast<const void*>(old_data + kDataMatrix),
                            matrix_floats(old_data) * sizeof(float));
            }
        }
    }
}

bool WINAPI next_capture(void* handle, void* notify, std::uint64_t frame) {
    t_previous.clear();

    return g_next_capture(handle, notify, frame);
}

std::uint64_t WINAPI apply(void* context, void** snapshot, void* notify, std::uint64_t frame) {
    note_snapshot(context, frame);

    return g_apply(context, snapshot, notify, frame);
}

struct Saved {
    std::uintptr_t node, data, cache;
    float matrix[12], ghost[12];
    float alpha, ghost_alpha;
};

void queue(std::uintptr_t root_cache, std::uintptr_t cache) {
    g_add_to_update(reinterpret_cast<void*>(root_cache), reinterpret_cast<void*>(cache), kChangedTransform);
    const auto parent = at(cache, kCacheParent);

    if (parent && (*reinterpret_cast<const std::uint16_t*>(cache + kCacheFlags) & kCacheParentBounds)) {
        g_add_to_update(reinterpret_cast<void*>(root_cache), reinterpret_cast<void*>(parent), kParentBounds);
    }
}

void restore(std::uintptr_t root_cache, const std::vector<Saved>& saved) {
    for (const auto& s : saved) {
        std::memcpy(reinterpret_cast<void*>(s.data + kDataMatrix), s.matrix, matrix_floats(s.data) * sizeof(float));
        *reinterpret_cast<float*>(s.data + kDataAlpha) = s.alpha;
        queue(root_cache, s.cache);
    }
}

void apply_ghost(std::uintptr_t root_cache, const std::vector<Saved>& saved) {
    for (const auto& s : saved) {
        std::memcpy(reinterpret_cast<void*>(s.data + kDataMatrix), s.ghost, matrix_floats(s.data) * sizeof(float));
        *reinterpret_cast<float*>(s.data + kDataAlpha) = s.ghost_alpha;
        queue(root_cache, s.cache);
    }
}

void WINAPI draw(void* hal, void* root) {
    const auto root_cache = root ? at(reinterpret_cast<std::uintptr_t>(root), kNodeCache) : 0;
    std::vector<Saved> saved;

    if (root_cache) {
        for (auto it = t_previous.begin(); it != t_previous.end();) {
            const auto cache = at(it->first, kNodeCache);

            if (cache < 0x10000 || at(cache, kNodeCache) != it->first || at(cache, kCacheRoot) != root_cache) {
                ++it;
                continue;
            }

            const auto data = node_data(it->first);

            if (data) {
                Saved s{it->first, data, cache, {}, {}, 0, 0};
                auto* matrix = reinterpret_cast<float*>(data + kDataMatrix);
                auto* alpha = reinterpret_cast<float*>(data + kDataAlpha);
                std::memcpy(s.matrix, matrix, matrix_floats(data) * sizeof(float));
                s.alpha = *alpha;

                if (g_mode == 2 || g_mode == 4) {
                    matrix[3] += kOffsetTwips;
                } else {
                    for (std::size_t i = 0; i < matrix_floats(data); ++i) {
                        matrix[i] = it->second.matrix[i] + 0.5f * (s.matrix[i] - it->second.matrix[i]);
                    }

                    *alpha = s.alpha * 0.5f;
                }

                std::memcpy(s.ghost, matrix, matrix_floats(data) * sizeof(float));
                s.ghost_alpha = *alpha;
                g_sample[0] = it->second.matrix[3];
                g_sample[1] = matrix[3];
                g_sample[2] = s.matrix[3];
                saved.push_back(s);
            }

            it = t_previous.erase(it);
        }
    }

    ++g_draws;

    if (*reinterpret_cast<const std::uint32_t*>(static_cast<const char*>(hal) + 0x5c) & 4) {
        ++g_queued_hal;
    }

    report(hal);

    if (saved.empty()) {
        g_draw(hal, root);
        return;
    }

    ++g_ghosts;
    g_blended += saved.size();

    if (g_mode == 3) {
        restore(root_cache, saved);
        g_draw(hal, root);
        apply_ghost(root_cache, saved);
        g_draw(hal, root);
        restore(root_cache, saved);
        return;
    }

    for (const auto& s : saved) {
        queue(root_cache, s.cache);
    }

    g_draw(hal, root);
    restore(root_cache, saved);

    if (g_mode != 2) {
        g_draw(hal, root);
    }
}

bool calls(std::uint8_t* image, std::size_t rva, std::uintptr_t target) {
    std::int32_t rel;
    std::memcpy(&rel, image + rva + 1, 4);

    return image[rva] == 0xE8 && reinterpret_cast<std::uintptr_t>(image + rva + 5) + rel == target;
}

bool redirect(std::uint8_t* image, std::size_t rva, const void* to) {
    auto* thunk = hooks::make_jump_thunk(image + rva, to);
    rt::os::vm::Protect old{};

    if (!thunk || !rt::os::vm::protect(image + rva, 5, rt::os::vm::kReadWriteExecute, &old)) {
        return false;
    }

    const auto rel = std::int32_t(reinterpret_cast<std::intptr_t>(thunk) - reinterpret_cast<std::intptr_t>(image + rva + 5));
    std::memcpy(image + rva + 1, &rel, 4);
    rt::os::vm::protect(image + rva, 5, old);
    rt::os::vm::flush_code(image + rva, 5);

    return true;
}

}  // namespace

void install(std::uint8_t* image) {
    g_mode = sw::get(sw::UI_GHOST);

    if (!g_mode) {
        return;
    }

    if (ui_census::on()) {
        BT_WARN("ui ghost", "UI_CENSUS hooks the same snapshot apply: ghost off\n");
        return;
    }

    const auto base = reinterpret_cast<std::uintptr_t>(image);

    if (!calls(image, kApplyCallRvas[0], base + kApplyRva) || !calls(image, kApplyCallRvas[1], base + kApplyRva) ||
        !calls(image, kDrawCallRva, base + kDrawRva) || !calls(image, kNextCaptureCallRva, base + kNextCaptureRva)) {
        BT_WARN("ui ghost", "the snapshot apply or draw calls are not the expected ones: ghost off\n");
        return;
    }

    g_apply = reinterpret_cast<Apply>(base + kApplyRva);
    g_draw = reinterpret_cast<Draw>(base + kDrawRva);
    g_add_to_update = reinterpret_cast<AddToUpdate>(base + kAddToUpdateRva);
    g_next_capture = reinterpret_cast<NextCapture>(base + kNextCaptureRva);

    if (!redirect(image, kNextCaptureCallRva, reinterpret_cast<const void*>(&next_capture))) {
        BT_WARN("ui ghost", "could not redirect the movie's NextCapture: ghost off\n");
        return;
    }

    if (!redirect(image, kDrawCallRva, reinterpret_cast<const void*>(&draw))) {
        BT_WARN("ui ghost", "could not redirect the movie draw: ghost off\n");
        return;
    }

    redirect(image, kApplyCallRvas[0], reinterpret_cast<const void*>(&apply));
    redirect(image, kApplyCallRvas[1], reinterpret_cast<const void*>(&apply));
    BT_INFO("ui ghost", "on, mode %llu: %s\n", (unsigned long long)g_mode,
            g_mode == 2 ? "moving UI nodes are drawn 200 px to the right"
                        : "moving UI nodes are drawn a second time at the half step, at half alpha");
}

}  // namespace bootytrap::ui_ghost
