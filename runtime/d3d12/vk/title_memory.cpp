// Title memory: mirrors of title-placed buffers, the title arena sync, upload blocks, slabs and title tiles.
#include "os/fault.h"
#include "os/vm.h"
#include "d3d12/vk/device.h"
#include "core/shims.h"
#include "memory/readable.h"
#include "diag/copy_ledger.h"
#include "memory/pool_roles.h"
#include "memory/xmem_gpu.h"
#include <atomic>
#include <chrono>
#include <utility>
#include <vector>


namespace rt::d3d12 {
namespace vkd {
std::FILE* texture_backing_trace() {
    static const std::unique_ptr<std::FILE, decltype(&std::fclose)> file(
        sw::is_set(sw::TEXTURE_BACKING) ? std::fopen(sw::get(sw::TEXTURE_BACKING).c_str(), "w") : nullptr, &std::fclose);
    return file.get();
}
std::shared_mutex g_mirrors_mutex;
std::map<std::uint64_t, TitleMirror> g_mirrors;

// Mirrors rarely overlap: a few entries below the nearest start are enough
const TitleMirror* find_title_mirror(std::uint64_t va) {
    auto it = g_mirrors.upper_bound(va);
    for (int i = 0; i < 8 && it != g_mirrors.begin(); ++i) {
        --it;
        if (va < it->second.va + it->second.size) return &it->second;
    }
    return nullptr;
}
}  // namespace vkd

thread_local bool t_formats_from_targets = false;
thread_local bool t_depth_bounds = false;
thread_local XboxDerivedPsoState t_xbox_derived_pso_state{};

// DEBUG: live texture memory by how the texture was made (placed at a title VA by device slot 133, or otherwise) and
// whether the GPU writes it (render target, depth, UAV), for the texture breakdown report: where the texture VRAM is
std::atomic<std::uint64_t> g_texture_bytes[5], g_texture_count[5];
thread_local bool t_placed_at_title = false;
// Set around slot 133's creation of a GPU-written texture on slab pages: its title VA (Resource::bind_shared_target)
thread_local std::uint64_t t_shared_target_va = 0;
// EXPERIMENT (BOOTYTRAP_SHARED_TARGET_ZERO=1): shared targets are zero-filled on first use too, as the layer's own
// images are. Their memory is shared with other resources, so this can wipe an alias's data; it tests whether the
// sky's NaN seed is a target's initial contents (sp314)
bool shared_target_zero() { return sw::get(sw::SHARED_TARGET_ZERO); }
rt::memory::Rules zero_rules() {
    static const auto rules = sw::get(sw::ZERO_RULES) == "legacy" ? rt::memory::Rules::legacy : rt::memory::Rules::d3d12;
    return rules;
}
const char* const kTextureAccounts[5] = {"slot 133 GPU-written", "slot 133 read-only", "other GPU-written",
                                         "other read-only", "slot 133 shared on slab pages"};
void texture_accounting(std::uint64_t (&bytes)[5], std::uint64_t (&count)[5], const char* const*& names) {
    for (int i = 0; i < 5; ++i) {
        bytes[i] = g_texture_bytes[i].load();
        count[i] = g_texture_count[i].load();
    }
    names = kTextureAccounts;
}

void register_title_mirror(std::uint64_t va, std::uint64_t size, const std::uint8_t* title, std::uint8_t* mirror) {
    std::unique_lock lock(g_mirrors_mutex);
    g_mirrors[va] = {va, size, title, mirror};
}

void forget_title_mirror(std::uint64_t va, const std::uint8_t* mirror) {
    std::unique_lock lock(g_mirrors_mutex);
    if (const auto it = g_mirrors.find(va); it != g_mirrors.end() && it->second.mirror == mirror) g_mirrors.erase(it);
}

// DEBUG: the 64 KiB pages submissions read as memory (buffer bindings and descriptors), for the residency report.
std::mutex g_referenced_mutex;
std::unordered_set<std::uint64_t> g_referenced_pages;

// The ranges submissions read as memory since the window's last flush: it backs the mapped pages among them (bind on
// reference, docs/sparse_gpu_va.md section 6). Kept as ranges and cut into pages once per flush: per-page inserts at
// every sync were 7.7% of the submit thread in game (sp460)
std::vector<std::pair<std::uint64_t, std::uint64_t>> g_pending_references;  // under g_referenced_mutex

namespace {
std::atomic<bool> g_title_copies{false};  // a sync found something to copy: they stay on
std::atomic<bool> g_title_check{true};    // this submit is a check
}  // namespace

void note_title_copy(const char* why) {
    if (!g_title_copies.exchange(true, std::memory_order_acq_rel))
        BT_WARN("title memory", "title memory sync found a copy to make (%s): the syncs run at every submit from now on "
                "(TITLE_SYNC)\n", why);
}

bool title_sync_now() {
    static const bool always = sw::get(sw::TITLE_SYNC) != "auto";
    if (always || g_title_copies.load(std::memory_order_acquire) || rt::xmem::unslabbed_gpu_memory()) return true;
    if (!rt::xmem::slabs_active() || !bootytrap::pool_roles::on()) return true;
    return g_title_check.load(std::memory_order_acquire);
}

void title_sync_begin_submit() {
    static std::atomic<std::uint64_t> submits{0};
    const bool check = submits.fetch_add(1, std::memory_order_relaxed) % 16 == 0;
    g_title_check.store(check, std::memory_order_release);
    static auto& skipped = bootytrap::stats::named("title_sync.skipped_submits");
    if (!check && !title_sync_now()) skipped.fetch_add(1, std::memory_order_relaxed);
}

void note_referenced(std::uint64_t va, std::uint64_t size) {
    if (!title_sync_now()) return;
    constexpr std::uint64_t kPage = 0x10000;
    static const bool report = sw::get(sw::RESIDENCY_REPORT);
    std::lock_guard lock(g_referenced_mutex);
    g_pending_references.emplace_back(va, va + size);
    if (report)
        for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage) g_referenced_pages.insert(page);
}

void take_pending_references(std::vector<std::uint64_t>& out) {
    constexpr std::uint64_t kPage = 0x10000;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    {
        std::lock_guard lock(g_referenced_mutex);
        ranges.swap(g_pending_references);
    }
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t done = 0;  // pages below it are in `out`
    for (const auto& [begin, end] : ranges)
        for (std::uint64_t page = std::max(begin & ~(kPage - 1), done); page < end; page += kPage) {
            out.push_back(page);
            done = page + kPage;
        }
}

// Title memory the GPU reads outside the slabs (docs/sparse_gpu_va.md, "Title memory slabs"): still reached through
// copies, the remaining gap. Each committed host allocation is named once (at most 64), from the first page seen in it;
// pages are looked up once each, as VirtualQuery inside a large reservation is slow in Wine.
thread_local const char* t_sync_what = "";
thread_local std::string t_sync_who;
void set_sync_reason(const char* what, const char* who) {
    t_sync_what = what ? what : "";
    t_sync_who = who ? who : "";
}

void note_outside_slabs(std::uint64_t va, std::uint64_t size) {
    static std::mutex mutex;
    static std::unordered_set<std::uint64_t> pages;
    static std::set<std::uintptr_t> allocations;
    std::lock_guard lock(mutex);
    if (allocations.size() >= 64 || !pages.insert(va & ~std::uint64_t(0xFFFF)).second) return;
    const auto region = rt::os::vm::query(reinterpret_cast<void*>(va));
    if (!region || region->state != rt::os::vm::State::committed) return;
    if (!allocations.insert(region->allocation_base).second) return;
    note_title_copy("committed title memory outside the slabs");
    const rt::memory::OwnerInfo owner = rt::memory::title_owner(va);
    BT_WARN("title memory", "the GPU reads title memory outside the slabs: VA 0x%llx + 0x%llx; %s; %s%s%s; read as "
            "%s %s\n", (unsigned long long)va, (unsigned long long)size, rt::os::vm::describe(*region).c_str(),
            rt::memory::owner_name(owner.owner),
            owner.caller ? " from " : "", owner.caller ? rt::shims::module_offset(owner.caller).c_str() : "",
            *t_sync_what ? t_sync_what : "(unnamed)", t_sync_who.substr(0, 120).c_str());
}

void sync_title_mirror(std::uint64_t va, std::uint64_t size) {
    // TITLE_SYNC=auto between checks: every GPU-visible range is slab-backed, so there is nothing to copy or note (the
    // subrender workers reach here for copy sources and root views while recording, sp577: ~2 ms of each)
    if (!title_sync_now()) return;
    sync_title_mirror_always(va, size);
}

void sync_title_mirror_always(std::uint64_t va, std::uint64_t size) {
    if (!va || !size) return;
    note_referenced(va, size);
    // Slab memory: the window shows the title's own bytes at its VAs, so only a mirror with a buffer of its own
    // (create_mirror_buffer's last case) still needs a copy
    const bool slab = rt::d3d12_xs::title_slab_backed(va, size);
    if (!slab) note_outside_slabs(va, size);
    {
        std::shared_lock lock(g_mirrors_mutex);
        if (const TitleMirror* found = find_title_mirror(va)) {
            const TitleMirror& m = *found;
            const std::uint64_t offset = va - m.va;
            const std::uint64_t src = reinterpret_cast<std::uint64_t>(m.title) + offset, n = std::min(size, m.size - offset);
            // The range the copy reads, not the request: a view's size is often the 4 MiB cap, past the slab's end
            const bool mirror_slab = slab || (n < size && rt::d3d12_xs::title_slab_backed(va, n));
            if (mirror_slab && (m.mirror == m.title || mirror_in_arena(m.mirror))) return;
            // DEBUG: the mirror copies that remain (sp504: 316 of 4 MiB, ~20 MB/s, read from VRAM)
            BT_INFO_FIRST(16, "title memory", "mirror copy: 0x%llx + 0x%llx of mirror 0x%llx + 0x%llx (%s, mirror %s), "
                          "requested 0x%llx\n", (unsigned long long)va, (unsigned long long)n,
                          (unsigned long long)m.va, (unsigned long long)m.size, mirror_slab ? "slab" : "not slab",
                          m.mirror == m.title ? "at its VA" : mirror_in_arena(m.mirror) ? "in the arena" : "own buffer",
                          (unsigned long long)size);
            namespace ledger = bootytrap::copy_ledger;
            ledger::unguard(reinterpret_cast<const void*>(src), n);
            note_title_copy("a mirror copy");
            copy_readable(m.mirror + offset, src, n);
            ledger::note(ledger::kMirror, n, src);
            return;
        }
    }
    if (!slab) sync_title_arena(va, size);
}

// sp399: the title leaves constants such as 0xbf800000 and 0x13f4ccccd in root view slots its shaders do not read,
// and the tables' minimum of 64 descriptors reads past what a root signature declares; a flat cap copied the host
// heap, the layer's own objects and Wine's stacks at those numbers, about 85 GB in 2 minutes
// GPU_VISIBLE_ONLY: the part of [va, va + cap) the console GPU could read, 0 when none (logged once per allocation,
// counted in the ledger by owner): a guessed read of CPU-only memory is junk, the shader cannot have meant it
std::uint64_t gpu_visible_part(std::uint64_t va, std::uint64_t cap, const char* what, const char* who) {
    const std::uint64_t n = rt::memory::gpu_visible_extent(va, cap);
    if (n) return n;
    static auto& skipped = bootytrap::stats::named("title_capped.invisible");
    skipped.fetch_add(1, std::memory_order_relaxed);
    bootytrap::copy_ledger::note(bootytrap::copy_ledger::kSkippedInvisible, cap, va);
    const rt::memory::OwnerInfo owner = rt::memory::title_owner(va);
    if (owner.owner == rt::memory::Owner::none) return 0;  // unrecorded: never the GPU's, not worth a line each
    static std::mutex mutex;
    static std::unordered_set<std::uintptr_t> told;
    {
        std::lock_guard lock(mutex);
        if (told.size() >= 64 || !told.insert(owner.base).second) return 0;
    }
    BT_INFO("title memory", "%s at 0x%llx: %s memory 0x%llx..0x%llx%s%s is not GPU memory on the console, not "
            "copied%s%s\n", what, (unsigned long long)va, rt::memory::owner_name(owner.owner),
            (unsigned long long)owner.base, (unsigned long long)owner.end, owner.caller ? " from " : "",
            owner.caller ? rt::shims::module_offset(owner.caller).c_str() : "", *who ? ": " : "", who);
    return 0;
}

void sync_title_capped(std::uint64_t va, std::uint64_t cap, const char* what, const char* who) {
    set_sync_reason(what, who);
    static const bool visible_only = sw::get(sw::GPU_VISIBLE_ONLY);
    if (visible_only && va && cap && !(cap = gpu_visible_part(va, cap, what, who))) return;
    static const bool clip = sw::get(sw::ROOT_VIEW_CLIP);
    if (!clip) {
        sync_title_mirror(va, cap);
        return;
    }
    if (!va || !cap) return;
    static auto& skipped = bootytrap::stats::named("title_capped.skipped");
    static auto& clipped = bootytrap::stats::named("title_capped.clipped_bytes");
    const std::uint64_t n = rt::memory::title_extent(va, cap);
    if (n) {
        if (n < cap) clipped.fetch_add(std::int64_t(cap - n), std::memory_order_relaxed);
        sync_title_mirror(va, n);
        return;
    }
    skipped.fetch_add(1, std::memory_order_relaxed);
    // Once per host allocation (and once for addresses in none), up to 64
    const rt::os::vm::Region m = rt::os::vm::query(reinterpret_cast<void*>(va)).value_or(rt::os::vm::Region{});
    static std::mutex mutex;
    static std::unordered_set<std::uintptr_t> told;
    {
        std::lock_guard lock(mutex);
        if (told.size() >= 64 || !told.insert(m.allocation_base).second) return;
    }
    BT_INFO("title memory", "%s at 0x%llx is in no title memory, not copied (%s)%s%s\n", what,
            static_cast<unsigned long long>(va), rt::os::vm::describe(m).c_str(), *who ? ": " : "", who);
}

namespace vkd {
DeviceState* g_arena_state = nullptr;  // the device whose arena stands for the console's GPU address space
std::mutex g_title_arena_mutex;
std::unordered_map<std::uint64_t, bool> g_title_arena_pages;  // 64 KiB page -> copied into the arena (sync_title_arena)
std::unordered_set<std::uint64_t> g_title_arena_primed;  // pages copied whole once, then by write watch
std::atomic<WrittenQuery> g_written_query{nullptr};

bool title_written(std::uint64_t va, std::uint64_t size) {
    const WrittenQuery query = g_written_query.load(std::memory_order_acquire);
    return !query || query(va, size);
}

// DEBUG: BOOTYTRAP_WRITE_WATCH_PATHS=<mask> limits the write watch to the arena copies (1) or the window's mirror pages
// (2); the others copy as before it (default 3, both)
bool watch_path(unsigned bit) { return (sw::get(sw::WRITE_WATCH_PATHS) & bit) != 0; }
}  // namespace vkd

// memcpy that turns an access violation into false: title memory a stale descriptor names may have been released since
// it was first seen.
static bool guarded_copy(void* destination, const void* source, std::size_t size) {
    return rt::os::fault::copy(destination, source, size);
}

// Readable ranges of the title's own allocations, valid for one commit epoch (copy_readable)
class ReadableRanges {
public:
    bool holds(std::uint64_t begin, std::uint64_t end, std::uint64_t epoch) {
        std::lock_guard lock(mutex_);
        if (epoch_ != epoch) return false;
        auto it = ranges_.upper_bound(begin);
        return it != ranges_.begin() && std::prev(it)->second >= end;
    }
    void remember(std::uint64_t begin, std::uint64_t end, std::uint64_t epoch) {
        std::lock_guard lock(mutex_);
        if (epoch != rt::memory::g_commit_epoch.load(std::memory_order_acquire)) return;
        if (epoch_ != epoch) {
            ranges_.clear();
            epoch_ = epoch;
        }
        auto it = ranges_.upper_bound(begin);
        if (it != ranges_.begin() && std::prev(it)->second >= begin) {
            --it;
            begin = it->first;
            end = std::max(end, it->second);
            it = ranges_.erase(it);
        }
        while (it != ranges_.end() && it->first <= end) {
            end = std::max(end, it->second);
            it = ranges_.erase(it);
        }
        ranges_.emplace(begin, end);
    }

private:
    std::mutex mutex_;
    std::uint64_t epoch_ = ~std::uint64_t(0);
    std::map<std::uint64_t, std::uint64_t> ranges_;  // begin -> end
};
ReadableRanges g_readable_ranges;

// Copies the committed, readable parts of title memory [source, source + size) to the same offsets at `destination`,
// looked up at every copy: a range can be partly committed, and the title frees memory a stale descriptor still names.
// A fault would not be survivable: the title's vectored handler takes every access violation as its crash before
// guarded_copy's __except sees it (a sync_title_arena read past a committed page, run rd3).
void copy_readable(std::uint8_t* destination, std::uint64_t source, std::uint64_t size) {
    // XMem's records first: VirtualQuery inside one of its large reservations walks all of it in Wine
    // (get_vprot_range_size, 13% of the menu's CPU time in run prof3).
    constexpr std::uint64_t kPage = 64 * 1024;
    const int mapped = rt::memory::query_mapped(source, size);
    if (mapped == 1) {
        guarded_copy(destination, reinterpret_cast<const void*>(source), std::size_t(size));
        return;
    }
    if (mapped == 0) {
        for (std::uint64_t at = source; at < source + size;) {
            const std::uint64_t end = std::min(source + size, (at / kPage + 1) * kPage);
            if (rt::memory::query_mapped(at, end - at) == 1)
                guarded_copy(destination + (at - source), reinterpret_cast<const void*>(at), std::size_t(end - at));
            at = end;
        }
        return;
    }
    const std::uint64_t to = source + size;
    // Inside an allocation of the title's own VirtualAlloc, commit state changes only through its hooked VirtualAlloc
    // and VirtualFree (no VirtualProtect import): a range VirtualQuery found readable stays so until the commit epoch
    // moves. sp462: these VirtualQuery calls were ~40 ms a frame in game. Other memory (the CRT heap, which Wine may
    // decommit on its own) is asked every time.
    const bool title_owned = rt::memory::title_allocation_end(source) >= to;
    const std::uint64_t epoch = rt::memory::g_commit_epoch.load(std::memory_order_acquire);
    if (title_owned && g_readable_ranges.holds(source, to, epoch)) {
        guarded_copy(destination, reinterpret_cast<const void*>(source), std::size_t(size));
        return;
    }
    bool all = true;
    for (std::uint64_t at = source; at < to;) {
        const auto region = rt::os::vm::query(reinterpret_cast<void*>(at));
        if (!region) return;
        const std::uint64_t end = std::min<std::uint64_t>(to, region->base + region->size);
        if (end <= at) return;
        if (region->readable())
            guarded_copy(destination + (at - source), reinterpret_cast<const void*>(at), std::size_t(end - at));
        else
            all = false;
        at = end;
    }
    if (title_owned && all) g_readable_ranges.remember(source, to, epoch);
}

// Whether copy_readable copies all of [source, source + size)
bool title_readable(std::uint64_t source, std::uint64_t size) { return rt::memory::readable(source, size); }

bool mirror_in_arena(const std::uint8_t* mirror) {
    const DeviceState* state = g_arena_state;
    return state && state->arena.mapped && mirror >= state->arena.mapped && mirror < state->arena.mapped + state->arena.size;
}

// Title memory the GPU reads that no layer resource covers (a constant ring in an XMem allocation, say) is copied
// to the same VA in the arena, where shaders read it. Its 64 KiB pages are taken out of the arena's free list on first
// use; a page the layer already handed out is left alone.
bool sync_title_arena(std::uint64_t va, std::uint64_t size) {
    BT_SECTION("sync_title_arena");
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped || va >= state->arena.size) return false;
    size = std::min<std::uint64_t>(size, state->arena.size - va);
    if (rt::d3d12_xs::title_slab_backed(va, size)) return true;
    auto& pages = g_title_arena_pages;
    constexpr std::uint64_t kPage = 64 * 1024;
    std::lock_guard lock(g_title_arena_mutex);
    for (std::uint64_t page = va / kPage; page <= (va + size - 1) / kPage; ++page) {
        auto [it, fresh] = pages.emplace(page, false);
        if (fresh) {
            const bool readable = rt::memory::readable(page * kPage, kPage, rt::memory::Need::any);
            it->second = readable && state->arena_reserve(page * kPage, kPage);
            BT_INFO_FIRST(8, "d3d12", "title page 0x%llx copied into the arena: %s\n",
                          static_cast<unsigned long long>(page * kPage),
                          it->second ? "yes" : "no (taken or unreadable)");
        }
        if (!it->second) continue;
        namespace ledger = bootytrap::copy_ledger;
        const auto arena_copy = [&](std::uint64_t from, std::uint64_t n) {
            note_title_copy("an arena copy");
            ledger::unguard(reinterpret_cast<const void*>(from), n);
            copy_readable(state->arena.mapped + from, from, n);
            ledger::note(ledger::kArena, n, from);
        };
        if (!watch_path(1)) {
            const std::uint64_t from = std::max(va, page * kPage), to = std::min(va + size, (page + 1) * kPage);
            arena_copy(from, to - from);
            continue;
        }
        if (g_title_arena_primed.insert(page).second) {
            // The whole page once, after resetting its watch, so later copies need only the pages it reports
            title_written(page * kPage, kPage);
            arena_copy(page * kPage, kPage);
            bootytrap::copy_heaps::note(bootytrap::copy_heaps::kArena, page * kPage, kPage);
            continue;
        }
        constexpr std::uint64_t kWatchPage = 4096;
        const std::uint64_t from = std::max(va, page * kPage) & ~(kWatchPage - 1);
        const std::uint64_t to = (std::min(va + size, (page + 1) * kPage) + kWatchPage - 1) & ~(kWatchPage - 1);
        if (!title_written(from, to - from)) continue;
        arena_copy(from, to - from);
        bootytrap::copy_heaps::note(bootytrap::copy_heaps::kArena, from, to - from);
    }
    return true;
}

void set_written_query(WrittenQuery query) { g_written_query.store(query, std::memory_order_release); }

namespace vkd {
std::mutex g_upload_mutex;
std::uint8_t* g_upload_base = nullptr;  // the region bump-allocated now
std::size_t g_upload_next = 0;
std::size_t g_upload_region = 0;  // its size: 16 MiB, or less where the address space has no such range
std::size_t g_upload_total = 0;   // all regions made
std::map<std::uint8_t*, std::size_t> g_upload_free;  // returned blocks by address, neighbours merged
}  // namespace vkd

namespace {
// A new region in the window's range (the caller holds g_upload_mutex): false when the address space has none
bool new_upload_region() {
    g_upload_base = nullptr;
    g_upload_next = 0;
    g_upload_region = 0;
    DeviceState* state = g_arena_state;
    if (!state || !state->window.size) return false;
    // GPU-coherent XMem memory: a GTT slab the window binds at its VA, so a submission reads the CPU's writes there
    // with no copy (sp517: window copies of the ordinary region were ~70 MB/s in game)
    {
        constexpr std::size_t want = std::size_t(16) << 20;
        if (void* p = rt::xmem::gpu_coherent_alloc(want)) {
            const auto at = reinterpret_cast<std::uint64_t>(p);
            if (at + want <= state->window.size && rt::d3d12_xs::title_slab_backed(at, want)) {
                g_upload_base = static_cast<std::uint8_t*>(p);
                g_upload_region = want;
                g_upload_total += want;
                BT_INFO("d3d12", "console list upload memory: %zu MiB at %p in a GTT slab (%zu MiB in all)\n",
                        want >> 20, p, g_upload_total >> 20);
                rt::memory::note_title_allocation(g_upload_base, g_upload_region, rt::memory::Owner::layer);
                return true;
            }
            rt::os::vm::release(p);
        }
    }
    // The highest free range in [floor, top), found by walking the address space.
    std::uint64_t largest = 0;
    const auto highest_free = [&](std::uint64_t floor, std::uint64_t top, std::size_t want) -> std::uint64_t {
        std::uint64_t best = 0;
        for (std::uint64_t at = floor; at < top;) {
            const auto region = rt::os::vm::query(reinterpret_cast<void*>(at));
            if (!region) break;
            const std::uint64_t base = region->base;
            const std::uint64_t end = std::min<std::uint64_t>(base + region->size, top);
            if (region->state == rt::os::vm::State::free) {
                const std::uint64_t start = (std::max(base, floor) + 0xffff) & ~0xffffull;
                if (end > start) largest = std::max(largest, end - start);
                if (end > start && end - start >= want) best = (end - want) & ~0xffffull;
            }
            if (end <= at) break;
            at = end;
        }
        return best;
    };
    // Above 4 GiB the window binds referenced CPU pages; the title reserves all of it in practice (sp67: no free
    // 64 MiB between 4 and 76 GiB). Below 4 GiB the arena copies referenced title memory to the same VA
    // (sync_title_arena), and the layer's own arena ranges are reserved in the address space, so a free range
    // there collides with nothing.
    const std::uint64_t high = std::max<std::uint64_t>(state->window.arena_bound, 0x100000000ull);
    // First where Wine puts it: any committed memory inside the window works, below 4 GiB through the arena's copy
    // of referenced title memory (sync_title_arena), above it through the window's CPU pages (sp71: a range the
    // walk below reported free could not be allocated, as Wine keeps reserved areas it shows as free).
    for (const std::size_t want : {std::size_t(16) << 20, std::size_t(4) << 20, std::size_t(1) << 20}) {
        void* p = rt::os::vm::allocate(nullptr, want, rt::os::vm::kReadWrite);
        if (!p) continue;
        const auto at = reinterpret_cast<std::uint64_t>(p);
        if (at >= 0x10000 && at + want <= state->window.size) {
            g_upload_base = static_cast<std::uint8_t*>(p);
            g_upload_region = want;
            break;
        }
        rt::os::vm::release(p);
    }
    // Smaller regions where the space is fragmented (sp68: no free 64 MiB below 4 GiB either); the BVH
    // builder asks for count * 40 bytes.
    for (const std::size_t want : {std::size_t(64) << 20, std::size_t(16) << 20, std::size_t(4) << 20,
                                   std::size_t(1) << 20}) {
        if (g_upload_base) break;
        std::uint64_t at = highest_free(high, state->window.size, want);
        if (!at) at = highest_free(0x10000ull, std::min<std::uint64_t>(state->arena.size, 0x100000000ull), want);
        if (!at) continue;
        g_upload_base = static_cast<std::uint8_t*>(
            rt::os::vm::allocate(reinterpret_cast<void*>(at), want, rt::os::vm::kReadWrite));
        if (g_upload_base) {
            g_upload_region = want;
            break;
        }
    }
    if (!g_upload_base) {
        BT_WARN("d3d12", "console list upload memory: no free 1 MiB range below the window's end (0x%llx); the "
                "largest free range seen is 0x%llx bytes\n", (unsigned long long)state->window.size,
                (unsigned long long)largest);
        return false;
    }
    g_upload_total += g_upload_region;
    BT_INFO("d3d12", "console list upload memory: %zu MiB at %p (%zu MiB in all)\n", g_upload_region >> 20,
            g_upload_base, g_upload_total >> 20);
    rt::memory::note_title_allocation(g_upload_base, g_upload_region, rt::memory::Owner::layer);
    return true;
}
}  // namespace

// Blocks for console list slot 148 (the BVH builder's records), given back at their list's Reset. A region that runs
// out is followed by another (sp507: 16 MiB ran out at a location change, slot 148 returned null and the BVH builder
// wrote through it), up to kUploadLimit in all.
void* title_upload_block(std::size_t bytes) {
    constexpr std::size_t kUploadLimit = std::size_t(256) << 20;
    bytes = (bytes + 0xffff) & ~std::size_t(0xffff);
    std::lock_guard lock(g_upload_mutex);
    for (auto it = g_upload_free.begin(); it != g_upload_free.end(); ++it) {
        if (it->second < bytes) continue;
        std::uint8_t* p = it->first;
        const std::size_t have = it->second;
        g_upload_free.erase(it);
        if (have > bytes) g_upload_free.emplace(p + bytes, have - bytes);
        return p;
    }
    if (!g_upload_base || g_upload_next + bytes > g_upload_region) {
        if (g_upload_base && g_upload_next < g_upload_region)
            g_upload_free.emplace(g_upload_base + g_upload_next, g_upload_region - g_upload_next);
        if (g_upload_total + bytes > kUploadLimit || !new_upload_region() || bytes > g_upload_region) {
            BT_WARN_FIRST(8, "d3d12", "console list upload memory: no room for %zu KiB (%zu MiB in all)\n",
                          bytes >> 10, g_upload_total >> 20);
            return nullptr;
        }
    }
    std::uint8_t* p = g_upload_base + g_upload_next;
    g_upload_next += bytes;
    return p;
}

// A title page the GPU writes in place (XboxBvhBuilder's rehydration and copies) seen by the GPU as itself, not as a
// window copy: the 2 MiB of XMem's persistent view of its section around it, imported as GPU memory
// (VK_EXT_external_memory_host), so the title's CPU reads see what the GPU wrote, as in the console's one memory (crash
// A: the game picks the BVHs to rehydrate by the header bit the GPU clears). Chunks stay imported; a failed one is not
// tried again.
bool import_title_page(void* section, std::uint64_t offset, std::uint64_t& memory, std::uint64_t& memory_offset) {
    DeviceState* state = g_arena_state;
    if (!state || !state->get_host_pointer_properties || !state->info.host_pointer_alignment) return false;
    constexpr std::uint64_t kChunk = 2ull << 20;
    std::uint64_t size = 0;
    auto* view = static_cast<std::uint8_t*>(rt::d3d12_xs::gpu_section_view(section, size));
    if (!view || offset >= size) return false;
    const std::uint64_t base = offset & ~(kChunk - 1);
    const std::uint64_t bytes = std::min(kChunk, size - base);
    static std::mutex mutex;
    static std::map<std::pair<void*, std::uint64_t>, VkDeviceMemory> chunks;
    std::lock_guard lock(mutex);
    const auto found = chunks.find({section, base});
    VkDeviceMemory got = found != chunks.end() ? found->second : VK_NULL_HANDLE;
    if (found == chunks.end()) {
        void* const host = view + base;
        const VkDeviceSize alignment = state->info.host_pointer_alignment;
        VkMemoryHostPointerPropertiesEXT properties{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        const bool aligned = !((reinterpret_cast<std::uintptr_t>(host) | bytes) & (alignment - 1));
        const std::uint32_t types =
            aligned && state->get_host_pointer_properties(state->info.device,
                                                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host,
                                                          &properties) == VK_SUCCESS
                ? properties.memoryTypeBits & state->window.memory_types
                : 0;
        VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        import.pHostPointer = host;
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        for (const VkMemoryPropertyFlags want :
             {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
              VkMemoryPropertyFlags(0)}) {
            for (std::uint32_t i = 0; i < state->memory.memoryTypeCount && !got; ++i) {
                if (!(types & (1u << i)) || (state->memory.memoryTypes[i].propertyFlags & want) != want) continue;
                VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
                allocate.allocationSize = bytes;
                allocate.memoryTypeIndex = i;
                const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::host_import);
                if (state->context->vk.vkAllocateMemory(state->info.device, &allocate, nullptr, &got) != VK_SUCCESS)
                    got = VK_NULL_HANDLE;
            }
            if (got) break;
        }
        chunks[{section, base}] = got;
        if (!got)
            BT_WARN_FIRST(8, "d3d12", "title page import failed: section %p + 0x%llx (%llu KiB, types 0x%x, "
                          "aligned %d)\n", section, (unsigned long long)base, (unsigned long long)(bytes >> 10), types,
                          aligned ? 1 : 0);
        else if ((chunks.size() & (chunks.size() - 1)) == 0)
            BT_INFO("d3d12", "title pages the GPU writes, imported: %zu chunks of 2 MiB\n", chunks.size());
    }
    if (!got) return false;
    memory = reinterpret_cast<std::uint64_t>(got);
    memory_offset = offset - base;
    return true;
}

void release_title_upload_block(void* block, std::size_t bytes) {
    if (!block) return;
    bytes = (bytes + 0xffff) & ~std::size_t(0xffff);
    std::lock_guard lock(g_upload_mutex);
    auto [it, fresh] = g_upload_free.emplace(static_cast<std::uint8_t*>(block), bytes);
    if (!fresh) return;
    if (const auto next = std::next(it); next != g_upload_free.end() && it->first + it->second == next->first) {
        it->second += next->second;
        g_upload_free.erase(next);
    }
    if (it != g_upload_free.begin()) {
        const auto prev = std::prev(it);
        if (prev->first + prev->second == it->first) {
            prev->second += it->second;
            g_upload_free.erase(it);
        }
    }
}

namespace vkd {
bootytrap::title_memory::Slabs g_slabs;
std::atomic<bool> g_slabs_ready{false};

std::optional<bootytrap::title_memory::Placement> slab_placement(VkDeviceMemory memory) {
    return g_slabs.placement_of(memory);
}

// The memory types a sparse window buffer takes: only those can be bound into the window
std::uint32_t window_memory_types(const VulkanDeviceInfo& info) {
    const auto get = reinterpret_cast<PFN_vkGetDeviceProcAddr>(info.get_instance_proc(info.instance, "vkGetDeviceProcAddr"));
    const auto create = reinterpret_cast<PFN_vkCreateBuffer>(get(info.device, "vkCreateBuffer"));
    const auto requirements =
        reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(get(info.device, "vkGetBufferMemoryRequirements"));
    const auto destroy = reinterpret_cast<PFN_vkDestroyBuffer>(get(info.device, "vkDestroyBuffer"));
    VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    b.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
    b.size = bootytrap::title_memory::kPage;
    b.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (!create || !requirements || !destroy || create(info.device, &b, nullptr, &buffer) != VK_SUCCESS) return 0;
    VkMemoryRequirements r{};
    requirements(info.device, buffer, &r);
    destroy(info.device, buffer, nullptr);
    return r.memoryTypeBits;
}

// BOOTYTRAP_SLAB_SELFTEST=1: one page per placement, aliased at two addresses, written at one and read at the other
void slab_selftest() {
    using namespace bootytrap::title_memory;
    for (const Placement p : {Placement::vram, Placement::gtt}) {
        const auto pages = g_slabs.allocate(p, kPage);
        auto* region = static_cast<std::uint8_t*>(rt::os::vm::reserve(nullptr, 4 * kPage));
        auto* a = pages && region ? static_cast<volatile std::uint32_t*>(g_slabs.map(*pages, 0, kPage, region)) : nullptr;
        auto* b = a ? static_cast<volatile std::uint32_t*>(g_slabs.map(*pages, 0, kPage, region + 2 * kPage)) : nullptr;
        bool ok = a && b;
        if (ok) {
            a[3] = 0x5eed1234;
            b[9] = 0xbeefcafe;
            ok = b[3] == 0x5eed1234 && a[9] == 0xbeefcafe;
        }
        BT_INFO("title memory", "slab self-test (%s): %s\n", p == Placement::vram ? "VRAM" : "GTT", ok ? "PASS" : "FAIL");
        if (a) g_slabs.unmap(pages->memory, const_cast<std::uint32_t*>(a), kPage);
        if (b) g_slabs.unmap(pages->memory, const_cast<std::uint32_t*>(b), kPage);
        if (pages) g_slabs.free(*pages);
    }
    // CPU read speed of slab memory as the title maps it, against ordinary RAM: one 8-byte load per 64-byte line over
    // 32 MiB (past the CPU caches), so an uncached or write-combined mapping shows as a far lower rate
    constexpr std::size_t kBytes = std::size_t(32) << 20;
    const auto rate = [](const volatile std::uint8_t* p) {
        std::uint64_t sum = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < kBytes; i += 64) sum += *reinterpret_cast<const volatile std::uint64_t*>(p + i);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        (void)sum;
        return double(kBytes) / double(1 << 20) / s;
    };
    // Random-order reads: a pointer chase through every 64-byte line of 256 MiB in a shuffled order, so neither the
    // prefetcher nor the TLB helps; ns per read shows the cost of a miss including the page walk (4 KiB mappings)
    constexpr std::size_t kChaseBytes = std::size_t(256) << 20, kLines = kChaseBytes / 64;
    const auto chase = [](std::uint8_t* p) {
        std::vector<std::uint32_t> order(kLines);
        for (std::size_t i = 0; i < kLines; ++i) order[i] = std::uint32_t(i);
        std::uint64_t x = 0x9E3779B97F4A7C15ull;
        for (std::size_t i = kLines - 1; i > 0; --i) {
            x ^= x << 13, x ^= x >> 7, x ^= x << 17;
            std::swap(order[i], order[x % (i + 1)]);
        }
        for (std::size_t i = 0; i < kLines; ++i)
            *reinterpret_cast<std::uint64_t*>(p + std::size_t(order[i]) * 64) = std::size_t(order[(i + 1) % kLines]) * 64;
        constexpr std::size_t kSteps = std::size_t(1) << 22;
        std::uint64_t at = std::size_t(order[0]) * 64;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < kSteps; ++i) at = *reinterpret_cast<const volatile std::uint64_t*>(p + at);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return at == ~0ull ? 0.0 : s * 1e9 / double(kSteps);
    };
    if (auto* ram = static_cast<std::uint8_t*>(rt::os::vm::allocate(nullptr, kChaseBytes, rt::os::vm::kReadWrite))) {
        std::memset(ram, 1, kBytes);
        BT_INFO("title memory", "CPU read speed: ordinary RAM %.0f MiB/s\n", rate(ram));
        BT_INFO("title memory", "CPU random read: ordinary RAM %.1f ns per read\n", chase(ram));
        rt::os::vm::release(ram);
    }
    {
        const auto pages = g_slabs.allocate(Placement::gtt, kChaseBytes);
        auto* region = pages ? static_cast<std::uint8_t*>(rt::os::vm::reserve(nullptr, kChaseBytes)) : nullptr;
        if (auto* m = region ? static_cast<std::uint8_t*>(g_slabs.map(*pages, 0, kChaseBytes, region)) : nullptr) {
            BT_INFO("title memory", "CPU random read: GTT slab %.1f ns per read\n", chase(m));
            g_slabs.unmap(pages->memory, m, kChaseBytes);
        }
        if (pages) g_slabs.free(*pages);
    }
    for (const Placement p : {Placement::vram, Placement::gtt}) {
        const auto pages = g_slabs.allocate(p, kBytes);
        auto* region = pages ? static_cast<std::uint8_t*>(rt::os::vm::reserve(nullptr, kBytes)) : nullptr;
        auto* m = region ? static_cast<std::uint8_t*>(g_slabs.map(*pages, 0, kBytes, region)) : nullptr;
        if (m) {
            std::memset(m, 1, kBytes);
            BT_INFO("title memory", "CPU read speed: %s slab %.0f MiB/s\n", p == Placement::vram ? "VRAM" : "GTT", rate(m));
            g_slabs.unmap(pages->memory, m, kBytes);
        } else {
            BT_WARN("title memory", "CPU read speed: could not map a %s slab\n", p == Placement::vram ? "VRAM" : "GTT");
        }
        if (pages) g_slabs.free(*pages);
    }
}

void init_slabs(const VulkanDeviceInfo& info) {
#if defined(_WIN32)
    if (!info.external_memory_win32 || !info.map_memory_placed) {
        BT_INFO("title memory", "no slabs: VK_KHR_external_memory_win32 %s, map_memory_placed %s\n",
                info.external_memory_win32 ? "yes" : "no", info.map_memory_placed ? "yes" : "no");
        return;
    }
#else
    if (!info.external_memory_dma_buf) {
        BT_INFO("title memory", "no slabs: no VK_KHR_external_memory_fd + VK_EXT_external_memory_dma_buf\n");
        return;
    }
#endif
    const auto get = reinterpret_cast<PFN_vkGetDeviceProcAddr>(info.get_instance_proc(info.instance, "vkGetDeviceProcAddr"));
    const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceMemoryProperties"));
    VkPhysicalDeviceMemoryProperties memory{};
    properties(info.physical, &memory);
    const std::uint32_t bindable = window_memory_types(info);
    if (!g_slabs.init(info.device, get, memory, bindable)) {
        BT_WARN("title memory", "no slabs: no bindable memory types for both placements (bits 0x%x)\n", bindable);
        return;
    }
    g_slabs_ready.store(true, std::memory_order_release);
    bootytrap::memory_report::extra_text = [] {
        using bootytrap::title_memory::Placement;
        char text[96];
        std::snprintf(text, sizeof text, "; title memory slabs %llu MiB VRAM + %llu MiB GTT (not in the layer's sum)",
                      (unsigned long long)(g_slabs.allocated(Placement::vram) >> 20),
                      (unsigned long long)(g_slabs.allocated(Placement::gtt) >> 20));
        return std::string(text);
    };
    BT_INFO("title memory", "slabs ready: VRAM type %u, GTT type %u\n",
            g_slabs.memory_type(bootytrap::title_memory::Placement::vram),
            g_slabs.memory_type(bootytrap::title_memory::Placement::gtt));
    if (sw::get(sw::SLAB_SELFTEST)) slab_selftest();
}
}  // namespace vkd

bootytrap::title_memory::Slabs* title_memory_slabs() {
    return g_slabs_ready.load(std::memory_order_acquire) ? &g_slabs : nullptr;
}

rt::xmem::TitleSlabs title_slab_api() {
    using namespace bootytrap::title_memory;
    if (!g_slabs_ready.load(std::memory_order_acquire)) return {};
    rt::xmem::TitleSlabs api{};
    api.allocate = [](rt::xmem::SlabPlacement placement, std::uint64_t bytes, rt::xmem::SlabRun& out) {
        const auto pages =
            g_slabs.allocate(placement == rt::xmem::SlabPlacement::vram ? Placement::vram : Placement::gtt, bytes);
        if (!pages) return false;
        out = {reinterpret_cast<std::uint64_t>(pages->memory), pages->offset, pages->bytes};
        return true;
    };
    api.free = [](const rt::xmem::SlabRun& run) {
        g_slabs.free({reinterpret_cast<VkDeviceMemory>(run.memory), run.offset, run.bytes});
    };
    api.map = [](const rt::xmem::SlabRun& run, void* address) {
        return g_slabs.map({reinterpret_cast<VkDeviceMemory>(run.memory), run.offset, run.bytes}, 0, run.bytes,
                           address) == address;
    };
    api.unmap = [](std::uint64_t memory, void* address, std::uint64_t bytes) {
        return g_slabs.unmap(reinterpret_cast<VkDeviceMemory>(memory), address, bytes);
    };
    api.size = [](std::uint64_t memory) { return std::uint64_t(g_slabs.size(reinterpret_cast<VkDeviceMemory>(memory))); };
    return api;
}

namespace vkd {
thread_local std::vector<bootytrap::PendingUpload> g_thread_uploads;
}  // namespace vkd

void reap_staging() {
    std::vector<std::function<void()>> reap;
    {
        std::lock_guard lock(g_reap_mutex);
        reap.swap(g_reap);
    }
    for (const auto& free_it : reap) free_it();
}

void begin_deferred_uploads() {
    reap_staging();
    bootytrap::pending_uploads = &g_thread_uploads;
}

// Uploads no batch took (the call did not reach a queue): run as before, waiting for them
void end_deferred_uploads() {
    bootytrap::pending_uploads = nullptr;
    if (g_thread_uploads.empty()) return;
    std::vector<bootytrap::PendingUpload> left;
    left.swap(g_thread_uploads);
    DeviceState* state = g_arena_state;
    if (!state) return;
    std::vector<const bootytrap::CommandList*> lists;
    for (const auto& u : left) lists.push_back(&u.list);
    std::lock_guard lock(state->staging_mutex);
    if (!state->staging_queue)
        state->staging_queue =
            std::make_unique<bootytrap::VulkanQueue>(*state->context, state->info.queue, state->info.queue_family);
    if (state->staging_queue->ok()) {
        state->staging_queue->execute(lists);
        state->staging_queue->idle();
    }
    left.clear();
    reap_staging();
}

namespace {
thread_local std::vector<bootytrap::PendingUpload> t_worker_uploads;
std::mutex g_worker_uploads_mutex;
std::vector<bootytrap::PendingUpload> g_worker_uploads;
}  // namespace

void begin_worker_uploads() { bootytrap::pending_uploads = &t_worker_uploads; }

void end_worker_uploads() {
    bootytrap::pending_uploads = nullptr;
    if (t_worker_uploads.empty()) return;
    std::lock_guard lock(g_worker_uploads_mutex);
    for (auto& u : t_worker_uploads) g_worker_uploads.push_back(std::move(u));
    t_worker_uploads.clear();
}

// Into this thread's ExecuteCommandLists batch (begin_deferred_uploads); without one (SYNC_UPLOADS), run as before
void take_worker_uploads() {
    std::vector<bootytrap::PendingUpload> taken;
    {
        std::lock_guard lock(g_worker_uploads_mutex);
        taken.swap(g_worker_uploads);
    }
    if (taken.empty()) return;
    if (bootytrap::pending_uploads) {
        for (auto& u : taken) bootytrap::pending_uploads->push_back(std::move(u));
        return;
    }
    DeviceState* state = g_arena_state;
    if (!state) return;
    std::vector<const bootytrap::CommandList*> lists;
    for (const auto& u : taken) lists.push_back(&u.list);
    std::lock_guard lock(state->staging_mutex);
    if (!state->staging_queue)
        state->staging_queue =
            std::make_unique<bootytrap::VulkanQueue>(*state->context, state->info.queue, state->info.queue_family);
    if (state->staging_queue->ok()) {
        state->staging_queue->execute(lists);
        state->staging_queue->idle();
    }
}

void title_tile_pool_stats(std::uint64_t& allocated, std::uint64_t& free_tiles) {
    allocated = free_tiles = 0;
    DeviceState* state = g_arena_state;
    if (!state) return;
    std::lock_guard lock(state->staging_mutex);
    allocated = state->tile_pool.blocks.size() * DeviceState::TilePool::kBlock;
    free_tiles = state->tile_pool.free.size();
}

bool title_tiles(ID3D12Resource* resource, const std::uint32_t* map, std::size_t map_count, const std::uint32_t* unmap,
                 std::size_t unmap_count) {
    DeviceState* state = g_arena_state;
    if (!state || !resource || (!map_count && !unmap_count)) return false;
    Resource* r = Resource::from<Resource>(resource);
    if (!r || !r->sparse_image()) return false;
    auto& vk = state->context->vk;
    std::lock_guard lock(state->staging_mutex);
    auto& pool = state->tile_pool;
    ++pool.calls;
    while (!pool.quarantine.empty() && pool.quarantine.front().first + DeviceState::TilePool::kQuarantine <= pool.calls) {
        pool.free.push_back(pool.quarantine.front().second);
        pool.quarantine.pop_front();
    }
    if (!state->staging_queue) {
        state->staging_queue = std::make_unique<bootytrap::VulkanQueue>(*state->context, state->info.queue,
                                                                        state->info.queue_family);
    }
    if (!state->staging_queue->ok()) return false;
    std::map<std::uint64_t, bootytrap::TileMapping> changes;
    auto& owned = r->title_tiles();  // tile index -> (block, tile)
    for (std::size_t i = 0; i < unmap_count; ++i) {
        const auto it = owned.find(unmap[i]);
        if (it == owned.end()) continue;
        pool.quarantine.push_back({pool.calls, it->second});
        owned.erase(it);
        changes[unmap[i]] = {};
    }
    for (std::size_t i = 0; i < map_count; ++i) {
        if (owned.count(map[i])) continue;
        if (pool.free.empty()) {
            if (pool.memory_type == UINT32_MAX) {
                for (std::uint32_t t = 0; t < state->memory.memoryTypeCount; ++t)
                    if ((r->sparse_memory_types() & (1u << t)) &&
                        (state->memory.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                        !(state->memory.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                        pool.memory_type = t;
                        break;
                    }
                if (pool.memory_type == UINT32_MAX) return false;
            }
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocate.allocationSize = DeviceState::TilePool::kBlock;
            allocate.memoryTypeIndex = pool.memory_type;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            {
                const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::texture);
                if (vk.vkAllocateMemory(state->info.device, &allocate, nullptr, &memory) != VK_SUCCESS) return false;
            }
            const auto block = std::uint32_t(pool.blocks.size());
            pool.blocks.push_back(std::make_shared<const bootytrap::TileHeapAllocation>(
                bootytrap::TileHeapAllocation{memory, 0, DeviceState::TilePool::kBlock, pool.memory_type}));
            const auto tiles = std::uint32_t(DeviceState::TilePool::kBlock / bootytrap::tile_size_in_bytes);
            for (std::uint32_t t = tiles; t-- > 0;) pool.free.push_back({block, t});
        }
        const auto slot = pool.free.back();
        pool.free.pop_back();
        owned[map[i]] = slot;
        changes[map[i]] = {pool.blocks[slot.first], VkDeviceSize(slot.second) * bootytrap::tile_size_in_bytes};
    }
    return changes.empty() || state->staging_queue->bind_title_tiles(r->id(), changes);
}
}  // namespace rt::d3d12
