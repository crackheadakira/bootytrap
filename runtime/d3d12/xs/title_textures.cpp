// Title textures: textures the title lays out in its own memory, their uploads, refresh and sparse backing.
#include "os/vm.h"
#include "d3d12/xs/proxy.h"
#include "memory/readable.h"
#include "memory/pool_roles.h"
#include "memory/pool_writes.h"
#include "diag/copy_ledger.h"
#include "core/code_hooks.h"
#include "vulkan/vulkan_queue.h"
#include <array>
#include <mutex>
#include <cstring>
#include <atomic>
#include <unordered_set>
#include "os/clock.h"
#include "os/thread.h"

namespace rt::d3d12_xs {
namespace xsd {
// Textures the title lays out itself in its own memory (through xg_xs, linear) and views with device slot 70. Each is
// a CPU-writable layer texture filled from the title's bytes, again whenever they change by the next submit.
struct TitleTexture {
    std::uint64_t va;
    std::uint64_t size;
    D3D12_RESOURCE_DESC desc;
    ID3D12Resource* resource;
    // The title's writes to its bytes (memory/write_tracker.h): a texture is filled again only when one of its pages was
    // written since the last fill.
    std::shared_ptr<bootytrap::write_tracker::Cursor> written;
    // Its bytes were all mapped once and it was filled. The title makes views of textures whose pages it maps later
    // (XMem), so until then the texture waits, unfilled, and refresh_title_textures looks again at each submit.
    bool ready = false;
    // The swizzle mode of the title's layout word (0x100 | mode): its bytes are in the console's tiled layout
    // (rt::xg::tiled_subresource) and are detiled on upload. 0: linear rows.
    std::uint32_t swizzle = 0;
    // Times it was filled (the debug report lists the most refilled ones: a texture refilled while its pages change
    // shows as flashing blocks).
    mutable std::uint32_t uploads = 0;
    // Its pages are mapped only in queue slot 31's GPU view: their backing, read through XMem's section views, and
    // the slot 31 epoch it was taken at. Empty for a texture in CPU-mapped memory.
    std::vector<GpuBacking> gpu_pages;
    std::uint64_t gpu_epoch = 0;
    std::uint32_t origin = 0;   // DEBUG, uncommitted: the device slot that made it (70 or 133)
    bool owned = false;         // `resource` holds a reference of the layer's (slot 70's textures; slot 133's are the title's)
    std::uint32_t view_mip = 0;  // DEBUG: the most detailed mip slot 70's view reads (mip streaming: the rest unused)
    // The bytes the overlap check counts (0: size): a streamed texture holds only its view's mips at its address
    std::uint64_t footprint = 0;
    // TITLE_VIEW_MIPS: the image holds the console mips from this one on (its mip 0 is console mip `mip_offset`)
    std::uint32_t mip_offset = 0;
    // A sparse image (docs/sparse_gpu_va.md section 6): a tile has memory only while its page is in slot 31's view.
    // `bound` is the page each index was last filled from (null: unbound), `page_tile` its D3D12 tile index;
    // `tilings` and `packed_start` are the image's GetResourceTiling.
    bool sparse = false;
    mutable std::vector<GpuBacking> bound;
    mutable std::vector<std::uint32_t> page_tile;
    std::vector<D3D12_SUBRESOURCE_TILING> tilings;
    std::uint32_t packed_start = 0, packed_tiles = 0;
    ULONGLONG made_ms = 0;      // DEBUG, uncommitted: when
    // BOOTYTRAP_FILL_CHECK, arrays in the GPU view: 32 bytes of each page as the last fill read them (four words 16 KiB
    // apart), when, and why it was filled
    mutable std::vector<std::array<std::uint64_t, 4>> page_prints;
    mutable ULONGLONG fill_ms = 0;
    mutable const char* fill_reason = "";
    std::uint32_t block_bytes = 0;  // DEBUG: the viewed object's block size (+8, KiB) when its view was made
    std::uint64_t handle = 0;       // DEBUG: the descriptor slot slot 70 wrote its view into
    // Sampled where the title put it (BOOTYTRAP_TEXTURES_IN_PLACE): no fills, no refills, nothing to wait for
    bool in_place = false;
};

std::uint64_t footprint_of(const TitleTexture& t) { return t.footprint ? t.footprint : t.size; }

// The swizzle mode of a title texture's layout word, 0x100 | mode (FUN_144ecc940); 0 for any other word.
std::uint32_t title_swizzle(const D3D12_RESOURCE_DESC& title_desc) {
    const auto word = static_cast<std::uint32_t>(title_desc.Layout);
    return (word & ~0xFFu) == 0x100 ? word & 0xFF : 0;
}
// The live title textures, indexed by address and by resource: the slot 70 lookup, the overlap check and the
// watch's erase each scanned all of them (s11b: ~14,500) under the lock.
class TitleTextureList {
public:
    using List = std::list<TitleTexture>;
    using iterator = List::iterator;

    iterator begin() { return list_.begin(); }
    iterator end() { return list_.end(); }
    std::size_t size() const { return list_.size(); }

    void push_back(const TitleTexture& t) {
        const iterator it = list_.insert(list_.end(), t);
        by_va_.emplace(t.va, it);
        by_resource_.emplace(t.resource, it);
        index_pages(it);
        sort_in(it);
        max_size_ = std::max(max_size_, t.size);
        if (!t.in_place) bootytrap::pool_writes::texture_range(t.va, t.size, true);
    }

    void erase(iterator it) {
        if (!it->in_place) bootytrap::pool_writes::texture_range(it->va, it->size, false);
        unindex(by_va_, it->va, it);
        unindex(by_resource_, it->resource, it);
        unindex_pages(it);
        waiting_.erase(&*it);
        cpu_.erase(&*it);
        list_.erase(it);
    }

    // The textures still waiting for their pages, and the ready ones in CPU memory: the refresh walks only these.
    std::vector<iterator> waiting() const { return values(waiting_); }
    std::vector<iterator> cpu() const { return values(cpu_); }
    std::size_t waiting_count() const { return waiting_.size(); }
    // After a waiting texture became ready.
    void became_ready(iterator it) {
        waiting_.erase(&*it);
        index_pages(it);
        sort_in(it);
    }

    // Changing a texture's slot 31 pages goes through here, to keep the page index.
    void set_gpu_pages(iterator it, const std::vector<GpuBacking>& pages) {
        unindex_pages(it);
        it->gpu_pages = pages;
        index_pages(it);
    }
    // The textures reading the page `backing`.
    template<class F>
    void with_page(const GpuBacking& backing, F f) {
        const auto [first, last] = by_page_.equal_range(backing);
        for (auto i = first; i != last; ++i) f(i->second);
    }

    template<class Pred>
    void erase_if(Pred pred) {
        for (iterator it = list_.begin(); it != list_.end();) {
            const iterator next = std::next(it);
            if (pred(*it)) erase(it);
            it = next;
        }
    }

    // The entries at `va`, oldest first.
    template<class F>
    void at(std::uint64_t va, F f) {
        const auto [first, last] = by_va_.equal_range(va);
        for (auto i = first; i != last; ++i) f(i->second);
    }

    // The entries using `resource`.
    template<class F>
    void with_resource(ID3D12Resource* resource, F f) {
        std::vector<iterator> found;
        const auto [first, last] = by_resource_.equal_range(resource);
        for (auto i = first; i != last; ++i) found.push_back(i->second);
        for (const iterator it : found) f(it);
    }

    // The entries whose bytes overlap [va, va + size).
    std::vector<iterator> overlapping(std::uint64_t va, std::uint64_t size) {
        std::vector<iterator> out;
        const std::uint64_t from = va > max_size_ ? va - max_size_ : 0;
        for (auto i = by_va_.lower_bound(from); i != by_va_.end() && i->first < va + size; ++i)
            if (i->first + footprint_of(*i->second) > va) out.push_back(i->second);
        return out;
    }

private:
    template<class Map, class Key>
    static void unindex(Map& map, const Key& key, iterator it) {
        const auto [first, last] = map.equal_range(key);
        for (auto i = first; i != last; ++i)
            if (i->second == it) {
                map.erase(i);
                return;
            }
    }

    void index_pages(iterator it) {
        for (const GpuBacking& page : it->gpu_pages)
            if (page.first) by_page_.emplace(page, it);
    }
    void sort_in(iterator it) {
        if (it->in_place) return;
        if (!it->ready) waiting_.emplace(&*it, it);
        else if (it->gpu_pages.empty()) cpu_.emplace(&*it, it);
    }
    static std::vector<iterator> values(const std::unordered_map<const TitleTexture*, iterator>& map) {
        std::vector<iterator> out;
        out.reserve(map.size());
        for (const auto& [key, it] : map) out.push_back(it);
        return out;
    }

    void unindex_pages(iterator it) {
        for (const GpuBacking& page : it->gpu_pages)
            if (page.first) unindex(by_page_, page, it);
    }

    List list_;
    std::multimap<std::uint64_t, iterator> by_va_;
    std::multimap<GpuBacking, iterator> by_page_;  // slot 31 page -> the textures reading it
    std::unordered_map<const TitleTexture*, iterator> waiting_, cpu_;
    std::unordered_multimap<ID3D12Resource*, iterator> by_resource_;
    std::uint64_t max_size_ = 0;  // bounds how far below `va` an overlapping entry can start
};

// Recursive: a texture the title releases can be destroyed on a thread that holds it (TitleTextureWatch).
std::recursive_mutex g_title_textures_mutex;
TitleTextureList g_title_textures;

// Title textures whose memory a newer one took: the title streams through pooled memory, and each texture it places
// over an evicted one's pages made a new image here while the old one stayed (sp36/sp37: 30,000 live images, 10 GiB,
// until the run was killed). The old one is dropped from the list and released some presents later, when no frame the
// GPU still runs can name it (releasing at once lost the device for GPU textures, run ds1).
struct RetiredTexture {
    ID3D12Resource* resource;
    std::uint64_t after_present, after_execute, after_ms;
    std::uint64_t va = 0;  // replaced by another texture at this console address (0: its pages went)
};
std::vector<RetiredTexture> g_retired_textures;  // under g_title_textures_mutex
// Presents alone are too slow a clock while loading (sp39: 0.2 to 0.9 a second, so retired textures waited up to 40 s
// and filled VRAM): a texture also goes after 64 submissions and half a second. The layer defers destroying its image
// until the GPU is done with it; the wait covers lists recorded but not yet submitted.
constexpr std::uint64_t kRetireAfterPresents = 8, kRetireAfterExecutes = 64, kRetireAfterMs = 500;

// With g_title_textures_mutex held: one entry leaves the list, its image released some presents later. `why` and `at`
// for the log.
void retire_entry(TitleTextureList::iterator it, const char* why, std::uint64_t at, std::uint64_t size) {
    const TitleTexture& t = *it;
    if (t.resource && t.owned)
        g_retired_textures.push_back({t.resource,
                                      bootytrap::stats::present_x.count.load(std::memory_order_relaxed) + kRetireAfterPresents,
                                      bootytrap::stats::execute_lists.count.load(std::memory_order_relaxed) + kRetireAfterExecutes,
                                      rt::os::tick_ms() + kRetireAfterMs, t.va});
    static const bool log_retire = sw::get(sw::LOG_TITLE_TARGETS);
    {
        // DEBUG: the title's descriptor slot still holds this texture's T# (word 0: image address >> 8): retired while
        // the title can still sample it (the light mixer's profile texture, sp449/sp458)
        const std::uint64_t image = t.resource ? d3d12::image_address_of(t.resource) : 0;
        const bool referenced = log_retire && t.handle && image && rt::memory::readable(t.handle, 4) &&
                                *reinterpret_cast<const std::uint32_t*>(t.handle) == std::uint32_t(image >> 8);
        if (log_retire)
            BT_INFO("title targets", "retired 0x%llx (%llux%u format %u, image 0x%llx, block 0x%x, view mip %u, "
                    "footprint 0x%llx, swizzle %u)%s: %s at 0x%llx size 0x%llx\n",
                    (unsigned long long)t.va, (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.Format),
                    (unsigned long long)image, t.block_bytes, t.view_mip, (unsigned long long)footprint_of(t),
                    t.swizzle, referenced ? " STILL REFERENCED by its descriptor slot" : "", why,
                    (unsigned long long)at, (unsigned long long)size);
    }
    g_title_textures.erase(it);
}

// The game image, once the streamer hooks are in (install_streamer_hooks)
std::uint8_t* g_image_base = nullptr;
// The block of the texture object FUN_14501f530 is making a view of on this thread, for the slot 70 call it leads to
thread_local std::uint64_t g_view_block = 0;
// That object's block size: +8 holds it in KiB (FUN_14193de10 sets it from the memory a resource file brings, which
// carries only the small mips; TexStream_SwapOrReleaseBlock copies it with a new block and clears it on release)
thread_local std::uint32_t g_view_block_size = 0;
// DEBUG: the block size of the texture being made, for the overlap log
thread_local std::uint32_t g_new_block_bytes = 0;
// Blocks a live texture object holds, as their slot 70 views were made (under g_title_textures_mutex). A block, not
// the object: RAGE moves texture objects inside resources it defragments with no destructor, their block stays.
std::unordered_set<std::uint64_t> g_live_blocks;

// With g_title_textures_mutex held: the entries a texture at [va, va + size) replaces.
void retire_overlapping_textures(std::uint64_t va, std::uint64_t size) {
    // The same address, or page-sized textures overlapping: small ones sit packed closer than their linear sizes here
    // (sp38: 128x1 colour ramps 0x220 apart retired each other, and the legal screen's background and the spinner
    // went white or away once their images were released).
    constexpr std::uint64_t kPage = 64 * 1024;
    for (const TitleTextureList::iterator it : g_title_textures.overlapping(va, size)) {
        const TitleTexture& t = *it;
        if (t.va != va && (footprint_of(t) < kPage || size < kPage)) continue;
        // a texture packed into another one's unresident mips: the other stays while a live texture object holds its
        // block (sp438: the light mixer's profile texture went here while the title kept its descriptor); a block
        // whose object died or let it go is reused memory, and its texture goes
        static const bool keep_live = sw::get(sw::TITLE_KEEP_LIVE_ALIASES);
        if (keep_live && t.va != va && t.origin == 70 && g_live_blocks.count(t.va)) {
            static std::atomic<std::uint64_t> kept{0};
            static const bool log_kept = sw::get(sw::LOG_TITLE_TARGETS);
            const std::uint64_t n = kept.fetch_add(1, std::memory_order_relaxed) + 1;
            if (log_kept && (n <= 200 || (n & (n - 1)) == 0))
                BT_INFO("title targets", "kept 0x%llx (%llux%u format %u mips %u, block 0x%x of 0x%llx, footprint "
                        "0x%llx, view mip %u) under a texture at 0x%llx size 0x%llx (block 0x%x); %llu kept so far\n",
                        (unsigned long long)t.va, (unsigned long long)t.desc.Width, t.desc.Height,
                        unsigned(t.desc.Format), unsigned(t.desc.MipLevels), t.block_bytes,
                        (unsigned long long)t.size, (unsigned long long)footprint_of(t), t.view_mip,
                        (unsigned long long)va, (unsigned long long)size, g_new_block_bytes, (unsigned long long)n);
            continue;
        }
        retire_entry(it, "replaced by a texture", va, size);
    }
}

// The texture streamer's own lifetime events (Ghidra, 2026-12-01). A streamed texture object holds its block's GPU
// address at +0x18 (StreamGpuToCpu reads it). FUN_145454ca0 (RVA 0x5454ca0) gives the object a new block when more mips
// stream in (TexStream_RequestMips; second argument the new object) or drops it (eviction, FUN_1443c4d90; second
// argument null); FUN_144fb03f0 (RVA 0x4fb03f0) tears the object down at its last Release (FUN_144fb0380). In each case
// the views slot 70 made at the old block are done, which the address overlap check (4 KiB packed tail-first chains)
// could only guess.
void retire_textures_at(std::uint64_t va, const char* why) {
    static std::atomic<std::uint64_t> calls{0}, hits{0};
    const std::uint64_t n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!va) return;
    std::lock_guard lock(g_title_textures_mutex);
    std::vector<TitleTextureList::iterator> at;
    g_title_textures.at(va, [&](TitleTextureList::iterator it) { if (it->origin == 70) at.push_back(it); });
    static const bool log_retire = sw::get(sw::LOG_TITLE_TARGETS);
    if (log_retire && (n <= 40 || (n & (n - 1)) == 0)) {
        // DEBUG: how the streamer's block addresses line up with slot 70's views
        std::uint64_t near_va = 0;
        for (const TitleTextureList::iterator it : g_title_textures.overlapping(va > 0x10000 ? va - 0x10000 : 0, 0x20000))
            if (!near_va || (it->va > va ? it->va - va : va - it->va) < (near_va > va ? near_va - va : va - near_va))
                near_va = it->va;
        BT_INFO("title targets", "streamer event %llu (%s): block 0x%llx, %zu view(s) there, nearest title texture 0x%llx, "
                "%llu retired so far\n", (unsigned long long)n, why, (unsigned long long)va, at.size(),
                (unsigned long long)near_va, (unsigned long long)hits.load());
    }
    hits.fetch_add(at.size(), std::memory_order_relaxed);
    for (const TitleTextureList::iterator it : at) retire_entry(it, why, va, 0);
}

// The GPU address a texture object's views are made at: the title's own FUN_144ecc8f0 (RVA 0x4ecc8f0; +0x20's
// allocation or +0x18, a CPU address, moved into the streaming GPU view), which FUN_14501f530 passes to slot 70. It
// reads only the fields of the resource base class (vtable 0x1461e0340, destructor FUN_144fafe50), which every hooked
// function is called with; `family` false asks for the 0x50-byte texture class (FUN_145eb1f70 first in its vtable)
// first, so no virtual call runs on another class. 0 otherwise.
std::uint64_t texture_block(std::uint64_t object, bool family) {
    if (!object || !g_image_base) return 0;
    const auto* vtable = *reinterpret_cast<void* const* const*>(object);
    if (!vtable || (!family && vtable[0] != g_image_base + 0x5eb1f70)) return 0;
    using GpuAddress = std::uint64_t(RT_CALLBACK*)(std::uint64_t);  // the title's, Win64
    return reinterpret_cast<GpuAddress>(g_image_base + 0x4ecc8f0)(object);
}

// A block no live texture object holds any more (its object destroyed, or the streamer swapped or released it)
void forget_block(std::uint64_t block) {
    if (!block) return;
    std::lock_guard lock(g_title_textures_mutex);
    g_live_blocks.erase(block);
}

// Called at each present and submission: the retired textures old enough are released.
void release_retired_textures() {
    const std::uint64_t now = bootytrap::stats::present_x.count.load(std::memory_order_relaxed);
    const std::uint64_t executes = bootytrap::stats::execute_lists.count.load(std::memory_order_relaxed);
    const std::uint64_t ms = rt::os::tick_ms();
    std::vector<ID3D12Resource*> release;
    std::vector<std::tuple<ID3D12Resource*, ID3D12Resource*, std::uint64_t>> aliases;  // (old, replacement, va)
    static const bool alias_keys = sw::get(sw::RETIRED_KEYS_ALIAS);
    {
        std::lock_guard lock(g_title_textures_mutex);
        std::erase_if(g_retired_textures, [&](const RetiredTexture& r) {
            if (r.after_present > now && (r.after_execute > executes || r.after_ms > ms)) return false;
            release.push_back(r.resource);
            if (alias_keys && r.va) {
                ID3D12Resource* replacement = nullptr;
                g_title_textures.at(r.va, [&](TitleTextureList::iterator it) {
                    if (it->va == r.va && it->resource && !replacement) replacement = it->resource;
                });
                if (replacement) {
                    replacement->AddRef();
                    aliases.push_back({r.resource, replacement, r.va});
                }
            }
            return true;
        });
    }
    // The title may still hold the old T# (a copy in a table it wrote once): the console reads the address, so the
    // old key finds the texture there now rather than the fallback
    for (const auto& [old_resource, replacement, va] : aliases) {
        std::uint64_t from = 0, to = 0;
        const bool done = d3d12::alias_retired_texture(old_resource, replacement, from, to);
        BT_INFO_FIRST(64, "retired keys", "title texture at 0x%llx: image 0x%llx's T# keys %s image 0x%llx\n",
                      (unsigned long long)va, (unsigned long long)from, done ? "now find" : "have no view of",
                      (unsigned long long)to);
        replacement->Release();
    }
    for (ID3D12Resource* r : release) r->Release();
    static std::atomic<std::uint64_t> released{0};
    if (!release.empty()) {
        const std::uint64_t total = released.fetch_add(release.size()) + release.size();
        static std::atomic<std::uint64_t> logged_at{0};
        if (total >= logged_at.load() + 1000) {
            logged_at = total;
            BT_INFO("d3d12_xs", "%llu replaced title textures released\n", (unsigned long long)total);
        }
    }
}

// Guards the texture's bytes and says whether any page was written since the last call (true on the first).
bool title_texture_written(TitleTexture& t) {
    if (!t.written || t.written->region < 0) return true;
    return bootytrap::write_tracker::sync(*t.written, t.va, t.va + t.size, [](std::uintptr_t, std::uintptr_t) {});
}

void upload_title_texture(const TitleTexture& t);
// BOOTYTRAP_FILL_CHECK: why the fill on this thread happens (the refresh's refills name theirs; any other is the first)
thread_local const char* t_fill_reason = "first fill";
void refill_title_texture(const TitleTexture& t, const char* reason) {
    t_fill_reason = reason;
    upload_title_texture(t);
    t_fill_reason = "first fill";
}

// Unmapped runs one refresh pass found (VirtualQuery's region for an uncommitted address): later textures in them are
// not asked about again in that pass.
using Holes = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

// Every page of [va, va + size) is committed: the range may span several XMem views. XMem's records answer for its
// regions; VirtualQuery only for other memory, as it walks a whole unmapped reservation in Wine (run fps3: 65k calls
// a minute from the waiting textures took the menus from 30 to 5 fps).
bool title_range_mapped(std::uint64_t va, std::uint64_t size, Holes* holes = nullptr) {
    if (const int mapped = rt::memory::query_mapped(va, size); mapped >= 0) return mapped == 1;
    for (std::uint64_t at = va; at < va + size;) {
        if (holes)
            for (const auto& [begin, end] : *holes)
                if (at >= begin && at < end) return false;
        const auto region = rt::os::vm::query(reinterpret_cast<void*>(at));
        if (!region) return false;
        const std::uint64_t base = region->base;
        const std::uint64_t next = base + region->size;
        if (next <= at) return false;
        if (!region->readable()) {
            if (holes) holes->emplace_back(base, next);
            return false;
        }
        at = next;
    }
    return true;
}

// New title textures are filled on workers instead of the creating thread, the game's render thread (sp124: about 10 s
// of a loading screen detiling there). Each submission first waits for the fills queued so far, helping with the
// queued ones. BOOTYTRAP_SYNC_TEXTURE_FILL=1 fills in line as before.
class TitleFillPool {
public:
    static TitleFillPool& get() {
        static TitleFillPool* pool = new TitleFillPool;
        return *pool;
    }

    static bool enabled() { return !sw::get(sw::SYNC_TEXTURE_FILL); }

    // Holds a reference until the fill is done: the title may release the texture meanwhile.
    void queue(const TitleTexture& t) {
        t.resource->AddRef();
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back(t);
            ++pending_;
        }
        bootytrap::stats::named("title_fill.async").fetch_add(1, std::memory_order_relaxed);
        wake_.notify_one();
    }

    void drain() {
        if (pending_.load(std::memory_order_acquire) == 0) return;
        BT_SECTION("title texture fill wait");
        for (;;) {
            TitleTexture t;
            {
                std::unique_lock lock(mutex_);
                if (jobs_.empty()) {
                    done_.wait(lock, [&] { return pending_.load(std::memory_order_acquire) == 0 || !jobs_.empty(); });
                    if (jobs_.empty()) return;
                }
                t = std::move(jobs_.front());
                jobs_.pop_front();
            }
            run(t);
        }
    }

private:
    TitleFillPool() {
        for (int i = 0; i < kWorkers; ++i) std::thread([this] { rt::os::name_this_thread("bt-title-tex"); work(); }).detach();
    }

    void work() {
        for (;;) {
            TitleTexture t;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return !jobs_.empty(); });
                t = std::move(jobs_.front());
                jobs_.pop_front();
            }
            run(t);
        }
    }

    // The title can unmap the bytes before a worker gets to them: such a texture is not filled, as it is dead.
    // Slot 31 may have remapped a GPU-view texture's pages since: they are looked up again (the refresh after the
    // drain sees the epoch change too, and fills it again).
    void run(TitleTexture& t) {
        bool live = true;
        if (t.gpu_pages.empty()) {
            live = title_range_mapped(t.va, t.size);
        } else if (const std::uint64_t epoch = g_gpu_view_epoch.load(std::memory_order_acquire); epoch != t.gpu_epoch) {
            t.gpu_epoch = epoch;
            live = gpu_view_backings(t.va, t.size, t.gpu_pages);
        }
        if (live) {
            d3d12::begin_worker_uploads();
            upload_title_texture(t);
            d3d12::end_worker_uploads();
        } else {
            bootytrap::stats::named("title_fill.unmapped").fetch_add(1, std::memory_order_relaxed);
        }
        ID3D12Resource* resource = t.resource;
        {
            std::lock_guard lock(mutex_);
            --pending_;
        }
        done_.notify_all();
        resource->Release();
    }

    static constexpr int kWorkers = 4;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::deque<TitleTexture> jobs_;
    std::atomic<std::uint64_t> pending_{0};
};

// Guards the texture's bytes and fills it once they are all mapped; false while they are not. `async`: a texture in
// CPU-mapped memory is filled by TitleFillPool.
bool make_title_texture_ready(TitleTexture& t, Holes* holes = nullptr, bool async = false) {
    namespace wt = bootytrap::write_tracker;
    if (t.ready) return true;
    if (!title_range_mapped(t.va, t.size, holes)) {
        if (!gpu_view_backings(t.va, t.size, t.gpu_pages)) return false;
        t.gpu_epoch = g_gpu_view_epoch.load(std::memory_order_acquire);
        t.ready = true;
        if (async && !t.sparse && TitleFillPool::enabled()) {
            TitleFillPool::get().queue(t);
            ++t.uploads;
        } else {
            upload_title_texture(t);
        }
        BT_INFO_FIRST(12, "d3d12_xs", "title texture at 0x%llx (%llux%u format %u) filled from slot 31's GPU "
                     "view, %zu pages\n", static_cast<unsigned long long>(t.va),
                     static_cast<unsigned long long>(t.desc.Width), t.desc.Height, unsigned(t.desc.Format),
                     t.gpu_pages.size());
        return true;
    }
    t.written = std::make_shared<wt::Cursor>(wt::cursor(wt::track(t.va, t.size)));
    title_texture_written(t);  // guarded before the first fill, so a write during it is seen
    t.ready = true;
    if (async && !t.sparse && TitleFillPool::enabled()) {
        TitleFillPool::get().queue(t);
        ++t.uploads;
    } else {
        upload_title_texture(t);
    }
    // DEBUG: a texture that had to wait
    if (t.made_ms && rt::os::tick_ms() - t.made_ms > 1000 && sw::get(sw::REPORTS)) {
        BT_DEBUG_FIRST(40, "d3d12_xs", "title texture ready after %.1f s: slot %u at 0x%llx %llux%u format %u mips %u",
                     double(rt::os::tick_ms() - t.made_ms) / 1000.0, t.origin, (unsigned long long)t.va,
                     (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.Format), t.desc.MipLevels);
    }
    return true;
}

TitleTexture make_title_texture(std::uint64_t va, std::uint64_t size, const D3D12_RESOURCE_DESC& desc,
                                ID3D12Resource* resource, std::uint32_t swizzle, std::uint32_t mip_offset = 0) {
    BT_SECTION("title texture create");
    if (const std::uint64_t tiled = rt::xg::tiled_size(desc, swizzle)) size = tiled;
    else {
        if (swizzle && (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || desc.DepthOrArraySize > 1)) {
            BT_WARN_FIRST(8, "d3d12_xs", "3D/array title texture 0x%llx %llux%ux%u format %u mips %u: swizzle %u has "
                    "no layout, copied as linear (%llu bytes)\n", (unsigned long long)va,
                    (unsigned long long)desc.Width, desc.Height, unsigned(desc.DepthOrArraySize), unsigned(desc.Format),
                    desc.MipLevels, swizzle, (unsigned long long)size);
            std::lock_guard lock(list_probe::g_unlaid_mutex);
            if (list_probe::g_unlaid_titles.size() < 64) list_probe::g_unlaid_titles.push_back({va, size, desc, swizzle, nullptr});
        }
        swizzle = 0;
    }
    TitleTexture t{va, size, desc, resource, nullptr};
    t.swizzle = swizzle;
    t.mip_offset = mip_offset;  // before the first fill below
    if ((swizzle == 9 || swizzle == 10) && rt::d3d12::sparse_texture(resource)) {
        ID3D12Device* device = nullptr;
        if (SUCCEEDED(resource->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&device))) && device) {
            UINT total = 0, count = desc.MipLevels;
            D3D12_PACKED_MIP_INFO packed{};
            D3D12_TILE_SHAPE shape{};
            t.tilings.resize(count);
            device->GetResourceTiling(resource, &total, &packed, &shape, &count, 0, t.tilings.data());
            device->Release();
            t.tilings.resize(count);
            t.packed_start = packed.StartTileIndexInOverallResource;
            t.packed_tiles = packed.NumTilesForPackedMips;
            t.sparse = total != 0;
        }
    }
    t.made_ms = rt::os::tick_ms();
    make_title_texture_ready(t, nullptr, true);
    return t;
}

// A texture sampled in place: its entry is for the views and the overlap rules only
TitleTexture make_in_place_texture(std::uint64_t va, const D3D12_RESOURCE_DESC& desc, ID3D12Resource* resource,
                                   std::uint32_t swizzle) {
    TitleTexture t{va, rt::xg::tiled_size(desc, swizzle), desc, resource, nullptr};
    t.swizzle = swizzle;
    t.in_place = true;
    t.ready = true;
    t.made_ms = rt::os::tick_ms();
    return t;
}

unsigned subresource_count(const D3D12_RESOURCE_DESC& d) {
    const unsigned slices = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : std::max<unsigned>(d.DepthOrArraySize, 1);
    return std::max<unsigned>(d.MipLevels, 1) * slices;
}

// A sparse title texture follows slot 31's view page by page: an unmapped page's tile is unbound; a page mapped, moved
// or written (`written`, DirectStorage) is detiled on its own (rt::xg::detile_page) and its tile bound and filled.
// `written` null: every mapped page that is not bound yet.
void sync_sparse_texture(const TitleTexture& t, const std::set<GpuBacking>* written) {
    const std::size_t n = t.gpu_pages.size();
    if (t.bound.size() != n) {
        t.bound.resize(n, GpuBacking{nullptr, 0});
        t.page_tile.resize(n, ~0u);
    }
    std::vector<std::uint32_t> unmap;
    std::vector<std::uint32_t> fill;
    for (std::uint32_t p = 0; p < n; ++p) {
        const GpuBacking& now = t.gpu_pages[p];
        if (!now.first) {
            if (t.bound[p].first && t.page_tile[p] != ~0u) unmap.push_back(t.page_tile[p]);
            t.bound[p] = {nullptr, 0};
            continue;
        }
        if (t.bound[p] != now || (written && written->count(now))) fill.push_back(p);
    }
    if (!unmap.empty()) rt::d3d12::title_tiles(t.resource, nullptr, 0, unmap.data(), unmap.size());
    // Texels per block side: 4 for the block-compressed formats (BC1-BC5 70-84, BC6H/BC7 94-99), else 1.
    const UINT f = UINT(t.desc.Format);
    const struct { UINT dim; } block{(f >= 70 && f <= 84) || (f >= 94 && f <= 99) ? 4u : 1u};
    constexpr std::size_t kBatch = 256;
    for (std::size_t first = 0; first < fill.size(); first += kBatch) {
        struct Page {
            std::uint32_t index;
            std::vector<rt::xg::PageRect> rects;
            std::vector<std::uint8_t> storage;
        };
        std::vector<Page> pages;
        std::vector<std::uint32_t> map;
        for (std::size_t i = first; i < fill.size() && i < first + kBatch; ++i) {
            const std::uint32_t p = fill[i];
            std::uint64_t section_size = 0;
            const auto* view = static_cast<const std::uint8_t*>(gpu_section_view(t.gpu_pages[p].first, section_size));
            if (!view || t.gpu_pages[p].second + 0x10000 > section_size) continue;
            Page page{p, {}, {}};
            bool tail = false;
            std::uint32_t mip = 0, tx = 0, ty = 0;
            if (!rt::xg::detile_page(t.desc, t.swizzle, p, view + t.gpu_pages[p].second, page.rects, page.storage, tail,
                                     mip, tx, ty))
                continue;
            bootytrap::copy_ledger::note(bootytrap::copy_ledger::kTextureSparse, 0x10000);
            std::uint32_t tile = ~0u;
            if (tail) {
                if (t.packed_tiles) tile = t.packed_start;
            } else if (mip < t.tilings.size() && t.tilings[mip].StartTileIndexInOverallResource != D3D12_PACKED_TILE) {
                tile = t.tilings[mip].StartTileIndexInOverallResource + ty * t.tilings[mip].WidthInTiles + tx;
            }
            if (tile == ~0u) continue;
            t.page_tile[p] = tile;
            map.push_back(tile);
            pages.push_back(std::move(page));
        }
        if (map.empty()) continue;
        if (!rt::d3d12::title_tiles(t.resource, map.data(), map.size(), nullptr, 0)) return;
        std::vector<rt::d3d12::TextureWrite> writes;
        for (const Page& page : pages) {
            for (const rt::xg::PageRect& r : page.rects) {
                const UINT width = std::max<UINT>(1, UINT(t.desc.Width >> r.mip)), height = std::max<UINT>(1, t.desc.Height >> r.mip);
                D3D12_BOX box{r.x * block.dim, r.y * block.dim, 0, std::min(width, (r.x + r.width) * block.dim),
                              std::min(height, (r.y + r.height) * block.dim), 1};
                if (box.left >= box.right || box.top >= box.bottom) continue;
                writes.push_back({r.mip, box, page.storage.data() + r.offset, r.row_pitch});
            }
            t.bound[page.index] = t.gpu_pages[page.index];
        }
        if (!writes.empty() && !rt::d3d12::write_texture_regions(t.resource, writes.data(), writes.size()))
            for (const rt::d3d12::TextureWrite& w : writes)
                t.resource->WriteToSubresource(w.subresource, &w.box, w.data, w.row_pitch, 0);
    }
    ++t.uploads;
}

// The GPU detiler (vulkan_title_detile.h): every mip from the title's bytes where the GPU sees them, made GPU-visible
// like any memory a list reads (slab pages need nothing, the rest a plain copy), detiled into the texture by the GPU. False
// when a mip has no layout it covers or the device has no detiler: the caller detiles on the CPU.
bool gpu_detile_texture(const TitleTexture& t) {
    std::vector<d3d12::TextureDetile> detiles;
    for (unsigned sub = t.mip_offset; sub < subresource_count(t.desc); ++sub) {
        rt::xg::GpuDetile g;
        if (t.swizzle ? !rt::xg::gpu_detile(t.desc, t.swizzle, sub, t.size, g)
                      : !rt::xg::gpu_linear(t.desc, sub, t.size, g)) {
            bootytrap::stats::named("gpu_detile.skip_layout").fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        detiles.push_back({sub - t.mip_offset, t.va + g.offset, g.width, g.height, g.origin_x, g.origin_y, g.tiles_x,
                           g.log_bytes, g.linear ? 2u : g.four_k ? 1u : 0u});
    }
    if (detiles.empty()) return false;
    // A texture in the GPU-only view (slot 31) has its pages bound at its VA in the window, on reference; any other
    // is the title's memory at its VA
    if (t.gpu_pages.empty()) {
        d3d12::sync_title_mirror_always(t.va, t.size);
    } else {
        gpu_view_bind_direct(t.va, t.size);
        d3d12::note_referenced(t.va, t.size);
    }
    return d3d12::detile_texture_regions(t.resource, detiles.data(), detiles.size());
}

// BOOTYTRAP_FILL_CHECK (test129: a wrinkle-map array with a 64 KiB tile of zeros and tiles of other mips in its mip 0,
// an imposter's chroma texture reading zero): a fill of a GPU-view texture while some of its pages are not in slot 31's
// view (they read as zero), and every fill of an array, logged
// Four words of a page in the GPU view, 16 KiB apart (zero for a page not in the view)
std::array<std::uint64_t, 4> page_print(const GpuBacking& page) {
    std::array<std::uint64_t, 4> print{};
    if (!page.first) return print;
    std::uint64_t section_size = 0;
    const auto* view = static_cast<const std::uint8_t*>(gpu_section_view(page.first, section_size));
    if (!view || page.second + 0x10000 > section_size) return print;
    for (int k = 0; k < 4; ++k) std::memcpy(&print[k], view + page.second + k * 0x4000, 8);
    return print;
}

bool fill_check_array(const TitleTexture& t) {
    return t.desc.DepthOrArraySize > 1 && t.desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D;
}

void note_fill(const TitleTexture& t) {
    static const bool check = sw::get(sw::FILL_CHECK);
    if (!check) return;
    std::uint32_t absent = 0;
    for (const GpuBacking& page : t.gpu_pages) absent += !page.first;
    const bool array = fill_check_array(t);
    // An array whose resident pages come from more than one memory (test129: two pages in another slab than the rest,
    // mapped to other textures' pool pages): each odd page's slot 31 history
    if (array && !t.gpu_pages.empty()) {
        std::map<void*, std::uint32_t> sections;
        for (const GpuBacking& page : t.gpu_pages)
            if (page.first) ++sections[page.first];
        if (sections.size() > 1) {
            void* most = std::max_element(sections.begin(), sections.end(), [](const auto& a, const auto& b) {
                             return a.second < b.second;
                         })->first;
            for (std::size_t i = 0; i < t.gpu_pages.size(); ++i)
                if (t.gpu_pages[i].first && t.gpu_pages[i].first != most) {
                    const std::uint64_t va = (t.va & ~0xFFFFull) + i * 0x10000;
                    BT_INFO_FIRST(1000, "fill check", "array 0x%llx %llux%ux%u format %u: page %zu (0x%llx) is in "
                                  "another memory than its other pages: %s\n", (unsigned long long)t.va,
                                  (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.DepthOrArraySize),
                                  unsigned(t.desc.Format), i, (unsigned long long)va, gpu_page_history(va).c_str());
                }
        }
    }
    if (array && !t.gpu_pages.empty()) {
        t.page_prints.resize(t.gpu_pages.size());
        for (std::size_t i = 0; i < t.gpu_pages.size(); ++i) t.page_prints[i] = page_print(t.gpu_pages[i]);
        t.fill_ms = rt::os::tick_ms();
        t.fill_reason = t_fill_reason;
    }
    if (absent || array)
        BT_INFO_FIRST(2000, "fill check", "fill %u of 0x%llx %llux%ux%u format %u mips %u swizzle %u, %llu bytes, "
                      "%s, origin slot %u, %s: %u of %zu pages not resident (read as zero)\n", t.uploads,
                      (unsigned long long)t.va, (unsigned long long)t.desc.Width, t.desc.Height,
                      unsigned(t.desc.DepthOrArraySize), unsigned(t.desc.Format), unsigned(t.desc.MipLevels),
                      unsigned(t.swizzle), (unsigned long long)t.size,
                      t.gpu_pages.empty() ? "CPU pages" : "GPU view", unsigned(t.origin), t_fill_reason, absent,
                      t.gpu_pages.size());
}

// Every 250 ms: an array in the GPU view whose page changed since its last fill with no write event or remap that
// refilled it (the writer we do not watch: test129's jacket tile), logged per page; the ranges of the live arrays kept
// for the copy check below
std::mutex g_array_ranges_mutex;
std::vector<std::pair<std::uint64_t, std::uint64_t>> g_array_ranges;  // under g_array_ranges_mutex

void check_array_pages(const std::unordered_map<TitleTexture*, TitleTextureList::iterator>& refilled) {
    static const bool check = sw::get(sw::FILL_CHECK);
    if (!check) return;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    const ULONGLONG now = rt::os::tick_ms();
    for (TitleTexture& t : g_title_textures) {
        if (!fill_check_array(t) || t.in_place) continue;
        ranges.push_back({t.va, t.size});
        if (t.page_prints.size() != t.gpu_pages.size() || refilled.count(&t)) continue;
        for (std::size_t i = 0; i < t.gpu_pages.size(); ++i) {
            const auto print = page_print(t.gpu_pages[i]);
            if (print == t.page_prints[i]) continue;
            BT_INFO_FIRST(2000, "fill check", "array 0x%llx %llux%ux%u format %u mips %u: page %zu of %zu (0x%llx) "
                          "changed %.1f s after fill %u (%s) with no write event or remap; %s at that fill\n",
                          (unsigned long long)t.va, (unsigned long long)t.desc.Width, t.desc.Height,
                          unsigned(t.desc.DepthOrArraySize), unsigned(t.desc.Format), unsigned(t.desc.MipLevels), i,
                          t.gpu_pages.size(), (unsigned long long)((t.va & ~0xFFFFull) + i * 0x10000),
                          double(now - t.fill_ms) / 1000.0, t.uploads, t.fill_reason,
                          t.page_prints[i] == std::array<std::uint64_t, 4>{} ? "zero or not resident" : "resident");
            t.page_prints[i] = print;
        }
    }
    std::lock_guard lock(g_array_ranges_mutex);
    g_array_ranges.swap(ranges);
}

// A copy the title recorded whose destination overlaps a live array (FILL_CHECK): a GPU writer of its pages
void fill_check_gpu_write(const char* what, std::uint64_t va, std::uint64_t size) {
    static const bool check = sw::get(sw::FILL_CHECK);
    if (!check || !va || !size) return;
    std::lock_guard lock(g_array_ranges_mutex);
    for (const auto& [at, bytes] : g_array_ranges)
        if (va < at + bytes && at < va + size)
            BT_INFO_FIRST(2000, "fill check", "%s writes 0x%llx+%llu, inside array 0x%llx (%llu bytes)\n", what,
                          (unsigned long long)va, (unsigned long long)size, (unsigned long long)at,
                          (unsigned long long)bytes);
}

void upload_title_texture(const TitleTexture& t) {
    BT_SECTION("title texture fill (detile, upload)");
    // Tracy: which texture, and which way it is filled (the stutter hunt: fills of 25-219 ms, tracy102)
    ZoneScopedN("title texture");
    ZoneTextF("%llux%ux%u format %u mips %u swizzle %u, %llu bytes, %s", (unsigned long long)t.desc.Width,
              t.desc.Height, unsigned(t.desc.DepthOrArraySize), unsigned(t.desc.Format), unsigned(t.desc.MipLevels),
              unsigned(t.swizzle), (unsigned long long)t.size,
              t.sparse && !t.gpu_pages.empty() ? "sparse sync" : !t.gpu_pages.empty() ? "GPU view" : "CPU pages");
    // A fill over 50 ms in the log, with the texture and the way it was filled (aim spikes of ~410 ms, tracy122)
    struct SlowFill {
        const TitleTexture& t;
        const char* path = "sparse sync";
        const std::int64_t start = bootytrap::stats::now_ns();
        ~SlowFill() {
            const double ms = double(bootytrap::stats::now_ns() - start) / 1e6;
            if (ms > 50.0)
                BT_INFO_FIRST(64, "d3d12_xs", "slow title texture fill: %.1f ms, %s, %llux%ux%u format %u mips %u "
                              "swizzle %u, %llu bytes, %s, va 0x%llx\n", ms, path, (unsigned long long)t.desc.Width,
                              t.desc.Height, unsigned(t.desc.DepthOrArraySize), unsigned(t.desc.Format),
                              unsigned(t.desc.MipLevels), unsigned(t.swizzle), (unsigned long long)t.size,
                              !t.gpu_pages.empty() ? "GPU view" : "CPU pages", (unsigned long long)t.va);
        }
    } slow{t};
    if (t.sparse && !t.gpu_pages.empty()) {
        sync_sparse_texture(t, nullptr);
        return;
    }
    ++t.uploads;
    note_fill(t);
    namespace ledger = bootytrap::copy_ledger;
    // The title's bytes read for this fill, counted (and with the touch check guarded again) when it returns
    struct Counted {
        const TitleTexture& t;
        ~Counted() { ledger::note(ledger::kTextureFill, t.size, t.gpu_pages.empty() ? t.va : 0); }
    } counted{t};
    // On the GPU, from the window: tiled textures, and linear ones in slot 31's view. A slot 31 page is the title's
    // own memory there only with BOOTYTRAP_POOL_SLABS; without, binding it imports it (sp493-sp497: 8-16k imported
    // pages, loading at a crawl), and the CPU fills such a texture instead
    static const bool gpu = sw::get(sw::GPU_DETILE);
    const bool gpu_view = !t.gpu_pages.empty();
    // A linear texture in slab memory too: the GPU reads it where the title wrote it, where the CPU fill read the
    // title's write-combined graphics memory uncached (sp572: 8 ms a fill, ~33 MB/s, about one per frame in the world)
    const bool slab = !gpu_view && !t.swizzle && title_slab_backed(t.va, t.size);
    if (t.uploads == 16)
        BT_INFO_FIRST(32, "d3d12_xs", "title texture 0x%llx refilled 16 times: %llux%u format %u mips %u, swizzle %u, "
                      "%llu bytes, %s, origin slot %u\n", (unsigned long long)t.va, (unsigned long long)t.desc.Width,
                      t.desc.Height, unsigned(t.desc.Format), t.desc.MipLevels, t.swizzle,
                      (unsigned long long)t.size, gpu_view ? "GPU view" : slab ? "slab" : "not slab", unsigned(t.origin));
    slow.path = "GPU detile";
    if (gpu && (gpu_view ? bootytrap::pool_roles::on() : (t.swizzle != 0 || slab)) && gpu_detile_texture(t)) {
        ZoneTextF("GPU detile");
        return;
    }
    slow.path = t.swizzle ? "CPU detile" : "CPU copy";
    ZoneTextF(t.swizzle ? "CPU detile" : "CPU copy");
    if (t.gpu_pages.empty()) ledger::unguard(reinterpret_cast<const void*>(t.va), t.size);
    std::vector<std::uint8_t> gathered;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(t.va);
    if (!t.gpu_pages.empty()) {
        if (!read_gpu_view(t.va, t.size, t.gpu_pages, gathered)) return;
        bytes = gathered.data();
    }
    if (t.uploads == 1 && !t.swizzle && (t.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || t.desc.DepthOrArraySize > 1))
        list_probe::note_unlaid_title_bytes(t.va, bytes, t.size);
    // 3D textures and arrays: console_layout (xg_xs.cpp) detiles only single-slice 2D textures, so their swizzle mode
    // and size are logged for the work on their layout (sp22: the 17x17x17 colour-grading LUTs came out in Z order).
    if ((t.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || t.desc.DepthOrArraySize > 1) && t.desc.Width > 1 &&
        (t.uploads == 1 || t.uploads == 4 || t.uploads == 16)) {
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 48) {
            std::vector<std::uint8_t> probe;
            std::uint32_t row = 0, slice = 0;
            const bool detiled = t.swizzle && rt::xg::tiled_subresource(t.desc, t.swizzle, 0,
                                                                         bytes,
                                                                         t.size, probe, row, slice);
            BT_INFO("d3d12_xs", "title texture 0x%llx: %s %llux%ux%u format %u mips %u, swizzle %u, %llu bytes, %s\n",
                    (unsigned long long)t.va, t.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? "3D" : "array",
                    (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.DepthOrArraySize),
                    unsigned(t.desc.Format), t.desc.MipLevels, t.swizzle, (unsigned long long)t.size,
                    !t.swizzle ? "linear" : detiled ? "detiled" : "NOT detiled (no console layout)");
            // The console bytes as the title wrote them, for finding the 3D swizzle offline (tools/amd_swizzle.py).
            char path[400];
            const std::string texdump = bootytrap::sw::get(bootytrap::sw::CAPTURE_DIR) + bootytrap::log::kSeparator +
                                        "texdump" + bootytrap::log::kSeparator;
            std::snprintf(path, sizeof(path), "%stiled_%llx_%llux%ux%u_d%u_f%u_s%u_u%u.bin", texdump.c_str(),
                          (unsigned long long)t.va, (unsigned long long)t.desc.Width, t.desc.Height,
                          unsigned(t.desc.DepthOrArraySize), unsigned(t.desc.Dimension), unsigned(t.desc.Format),
                          t.swizzle, t.uploads);
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(bytes, 1, std::size_t(t.size), f);
                std::fclose(f);
            }
        }
    }
    if (t.swizzle) {
        std::vector<std::uint8_t> linear;
        for (unsigned sub = t.mip_offset; sub < subresource_count(t.desc); ++sub) {
            std::uint32_t row = 0, slice = 0;
            if (!rt::xg::tiled_subresource(t.desc, t.swizzle, sub, bytes, t.size, linear, row, slice))
                break;
            t.resource->WriteToSubresource(sub - t.mip_offset, nullptr, linear.data(), row, slice);
            // BOOTYTRAP_TEXDUMP=1: the first 512x512 GPU-view textures, detiled. =2: the first 64 fills of any
            // texture (mip 0), named with size, format, swizzle mode and fill count, to find a mis-tiled one.
            static const char mode = BT_DEBUG_ON ? sw::get(sw::TEXDUMP)[0] : '0';
            const bool wanted = mode == '2' || (mode == '1' && !t.gpu_pages.empty() && t.desc.Width == 512 &&
                                                t.desc.Height == 512);
            if (wanted && sub == 0) {
                static std::atomic<int> dumped{0};
                const int n = dumped.fetch_add(1, std::memory_order_relaxed);
                if (n < (mode == '2' ? 64 : 24)) {
                    char path[400];
                    const std::string texdump = bootytrap::sw::get(bootytrap::sw::CAPTURE_DIR) +
                                                bootytrap::log::kSeparator + "texdump" + bootytrap::log::kSeparator;
                    std::snprintf(path, sizeof(path), "%s%02d_%llx_%llux%u_f%u_s%u_u%u_r%u.bin", texdump.c_str(),
                                  n, (unsigned long long)t.va, (unsigned long long)t.desc.Width, t.desc.Height,
                                  unsigned(t.desc.Format), t.swizzle, t.uploads, row);
                    if (FILE* f = std::fopen(path, "wb")) {
                        std::fwrite(linear.data(), 1, linear.size(), f);
                        std::fclose(f);
                    }
                }
            }
        }
        return;
    }
    for (unsigned sub = t.mip_offset; sub < subresource_count(t.desc); ++sub) {
        std::uint64_t offset = 0, total = 0;
        std::uint32_t row = 0, slice = 0;
        if (!rt::xg::linear_subresource(t.desc, sub, offset, row, slice, total) || offset >= t.size) break;
        t.resource->WriteToSubresource(sub - t.mip_offset, nullptr, bytes + offset, row, slice);
    }
}

// Called before every ExecuteCommandLists: textures whose bytes the title wrote are filled again.
void report_texture_breakdown();  // DEBUG: below, with the sparse refusal counts

// The queue found a label wait met (VulkanQueue::execute_split): the CPU-written title textures written since their
// last fill are filled again, their uploads going into the batch right after that wait. The batch's own fills ran
// first in it, before the wait: the title's 128x72 occlusion buffers (0xd940c3000, 0xd940d6000 in cap1) are written
// by its CPU rasterizer while the GPU waits on a label, and the depth pyramid built from them culled by camera angle.
// Only textures with a write watch: one without counts as always written. Under the queue's state lock, so the
// registry is only tried: the submitting thread holds it around its own refresh, which then takes the writes.
static void refresh_cpu_textures_at_label(std::uint64_t label) {
    std::unique_lock lock(g_title_textures_mutex, std::try_to_lock);
    if (!lock.owns_lock()) return;
    static auto& refills = bootytrap::stats::named("title_fill.at_label");
    for (const TitleTextureList::iterator it : g_title_textures.cpu()) {
        TitleTexture& t = *it;
        if (!t.written || t.written->region < 0 || t.sparse) continue;
        if (!title_texture_written(t)) continue;
        refill_title_texture(t, "CPU write");
        refills.fetch_add(1, std::memory_order_relaxed);
        BT_INFO_FIRST(40, "d3d12_xs", "title texture 0x%llx (%llux%u format %u) written after ExecuteCommandLists took "
                      "its fill: filled again at label wait 0x%llx\n", (unsigned long long)t.va,
                      (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.Format),
                      (unsigned long long)label);
    }
}
[[maybe_unused]] static const bool g_label_refresh_hooked =
    (bootytrap::refresh_cpu_textures_at_label = &refresh_cpu_textures_at_label, true);

void refresh_title_textures() {
    // Outside the registry lock: a worker's last Release of a texture destroys it, and its watch takes the lock.
    TitleFillPool::get().drain();
    d3d12::take_worker_uploads();
    BT_SECTION("title textures refresh");
    std::lock_guard lock(g_title_textures_mutex);
    // Textures still waiting for their pages are looked at every 250 ms, not at every submit.
    static ULONGLONG polled = 0;
    const ULONGLONG now = rt::os::tick_ms();
    const bool poll = now - polled >= 250;
    if (poll) polled = now;
    Holes holes;
    std::int64_t ready = 0;
    // GPU-view textures are filled again when DirectStorage wrote one of their pages, or slot 31 remapped one.
    std::vector<rt::xmem::GpuPageEvent> written_events;
    take_streamed_writes(written_events);
    std::set<GpuBacking> written;
    for (const auto& e : written_events) written.insert({e.section, e.offset});
    const std::uint64_t epoch = g_gpu_view_epoch.load(std::memory_order_acquire);
    std::vector<GpuBacking> now_pages;
    // DEBUG: live title textures by origin, every 5 s; the breakdown also feeds the overlay's texture lines
    if (poll) {
        static ULONGLONG said = 0;
        const bool reports = sw::get(sw::REPORTS);
        if ((reports || sw::get(sw::OVERLAY)) && now - said >= 5000) {
            said = now;
            if (reports) {
                std::size_t streamed = 0, view_mip_above0 = 0;
                std::set<std::uint64_t> view_vas;
                std::uint64_t view_bytes = 0, view_used = 0;
                std::uint64_t streamed_bytes = 0, streamed_in_view = 0, streamed_mapped = 0;
                for (const TitleTexture& t : g_title_textures) {
                    if (t.origin == 133) {
                        ++streamed;
                        streamed_bytes += t.size;
                        // In slot 31's view: the 64 KiB pages mapped now (the console's tiles cost only where mapped).
                        if (!t.gpu_pages.empty()) {
                            streamed_in_view += t.size;
                            for (const GpuBacking& page : t.gpu_pages) streamed_mapped += page.first ? 0x10000 : 0;
                        }
                        continue;
                    }
                    view_vas.insert(t.va);
                    view_mip_above0 += t.view_mip > 0;
                    // Mip chain bytes from mip 0 and from the view's first mip (BC: 4x4 blocks; close enough).
                    std::uint64_t all = 0, used = 0;
                    std::uint64_t w = t.desc.Width, h = t.desc.Height;
                    for (unsigned m = 0; m < std::max<unsigned>(t.desc.MipLevels, 1); ++m) {
                        const std::uint64_t mip =
                            std::max<std::uint64_t>(w >> m, 1) * std::max<std::uint64_t>(h >> m, 1);
                        all += mip;
                        if (m >= t.view_mip) used += mip;
                    }
                    const std::uint64_t per = all ? t.size / all : 0;
                    view_bytes += t.size;
                    view_used += per * used;
                }
                BT_INFO("d3d12_xs", "streamed textures (slot 133): %llu MiB allocated; %llu MiB of them in slot 31's "
                        "view, of which %llu MiB mapped now\n", (unsigned long long)(streamed_bytes >> 20),
                        (unsigned long long)(streamed_in_view >> 20), (unsigned long long)(streamed_mapped >> 20));
                BT_INFO("d3d12_xs", "title textures live: %zu streamed (slot 133), %zu from views (slot 70) at %zu "
                        "addresses, %zu viewed from a mip > 0, %llu MiB of which their views use %llu MiB; %zu waiting "
                        "to be freed\n",
                        streamed, g_title_textures.size() - streamed, view_vas.size(), view_mip_above0,
                        (unsigned long long)(view_bytes >> 20), (unsigned long long)(view_used >> 20),
                        g_retired_textures.size());
            }
            report_texture_breakdown();
        }
    }
    std::vector<const TitleTexture*> unmapped;
    // GPU-view textures are visited only when slot 31 remapped one of their pages (looked at every 250 ms) or
    // DirectStorage wrote one: walking all of them at every submission (~14,500 while loading) took ~2 ms of it.
    std::unordered_map<TitleTexture*, TitleTextureList::iterator> remapped, rewritten;
    if (poll) {
        std::vector<std::uint64_t> changed;
        take_view_changes(changed);
        std::sort(changed.begin(), changed.end());
        changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
        for (const std::uint64_t page : changed)
            for (const TitleTextureList::iterator it : g_title_textures.overlapping(page, 0x10000))
                if (it->ready && !it->gpu_pages.empty()) remapped.emplace(&*it, it);
    }
    for (const GpuBacking& page : written)
        g_title_textures.with_page(page, [&](TitleTextureList::iterator it) { rewritten.emplace(&*it, it); });
    for (auto& [ptr, it] : remapped) {
        TitleTexture& t = *it;
        t.gpu_epoch = epoch;
        if (!gpu_view_backings(t.va, t.size, now_pages)) {
            // None of its pages is in slot 31's view any more: a sparse texture's tiles are unbound, and a view texture
            // (slot 70) is dead (sp41: 2,800 of them stayed live, the title never releases them as it owns none).
            if (t.sparse) {
                g_title_textures.set_gpu_pages(it, now_pages);
                sync_sparse_texture(t, nullptr);
            }
            if (t.origin == 70) unmapped.push_back(&t);
            rewritten.erase(ptr);
            continue;
        }
        if (now_pages == t.gpu_pages) continue;
        g_title_textures.set_gpu_pages(it, now_pages);
        rewritten.erase(ptr);
        if (t.sparse) sync_sparse_texture(t, &written);
        else refill_title_texture(t, "pages remapped");
    }
    for (auto& [ptr, it] : rewritten) {
        if (it->sparse) sync_sparse_texture(*it, &written);
        else refill_title_texture(*it, "DirectStorage write");
    }
    if (poll) {
        std::unordered_map<TitleTexture*, TitleTextureList::iterator> refilled = rewritten;
        refilled.insert(remapped.begin(), remapped.end());
        check_array_pages(refilled);
    }
    if (poll)
        for (const TitleTextureList::iterator it : g_title_textures.waiting())
            if (make_title_texture_ready(*it, &holes)) g_title_textures.became_ready(it);
    for (const TitleTextureList::iterator it : g_title_textures.cpu())
        if (title_texture_written(*it)) refill_title_texture(*it, "CPU write");
    ready = std::int64_t(g_title_textures.size() - g_title_textures.waiting_count());
    if (!unmapped.empty()) {
        const std::uint64_t presents = bootytrap::stats::present_x.count.load(std::memory_order_relaxed);
        const std::uint64_t executes = bootytrap::stats::execute_lists.count.load(std::memory_order_relaxed);
        std::set<const TitleTexture*> dead(unmapped.begin(), unmapped.end());
        g_title_textures.erase_if([&](const TitleTexture& t) {
            if (!dead.count(&t)) return false;
            if (t.resource && t.owned)
                g_retired_textures.push_back({t.resource, presents + kRetireAfterPresents,
                                              executes + kRetireAfterExecutes, now + kRetireAfterMs});
            static const bool log_retire = sw::get(sw::LOG_TITLE_TARGETS);
            if (log_retire)
                BT_INFO("title targets", "retired 0x%llx (%llux%u format %u, image 0x%llx): its pages were unmapped\n",
                        (unsigned long long)t.va, (unsigned long long)t.desc.Width, t.desc.Height,
                        unsigned(t.desc.Format),
                        (unsigned long long)(t.resource ? d3d12::image_address_of(t.resource) : 0));
            return true;
        });
    }
    bootytrap::stats::title_textures_ready = ready;
    if constexpr (BT_DEBUG_ON) {  // the textures still waiting for their pages, grouped, every 10 s
        static ULONGLONG reported = now;
        if (now - reported >= 10000) {
            reported = now;
            std::vector<const TitleTexture*> busy;
            for (const TitleTexture& t : g_title_textures)
                if (t.uploads > 2) busy.push_back(&t);
            std::sort(busy.begin(), busy.end(), [](auto* a, auto* b) { return a->uploads > b->uploads; });
            for (std::size_t i = 0; i < busy.size() && i < 5; ++i)
                BT_DEBUG("refilled title textures", "0x%llx %llux%u format %u swizzle %u: %u fills%s\n",
                         (unsigned long long)busy[i]->va, (unsigned long long)busy[i]->desc.Width, busy[i]->desc.Height,
                         unsigned(busy[i]->desc.Format), busy[i]->swizzle, busy[i]->uploads,
                         busy[i]->gpu_pages.empty() ? " (CPU pages)" : " (slot 31 pages)");
            std::map<std::string, std::pair<int, std::uint64_t>> groups;
            for (const TitleTexture& t : g_title_textures) {
                if (t.ready) continue;
                char key[96];
                std::snprintf(key, sizeof(key), "slot %u %llux%u format %u mips %u", t.origin,
                              (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.Format), t.desc.MipLevels);
                auto& g = groups[key];
                if (!g.first++) g.second = t.va;
            }
            std::vector<std::pair<int, std::string>> top;
            for (const auto& [k, v] : groups) top.emplace_back(v.first, k);
            std::sort(top.rbegin(), top.rend());
            for (std::size_t i = 0; i < top.size() && i < 8; ++i) {
                const std::uint64_t va = groups[top[i].second].second;
                const rt::os::vm::Region mbi =
                    rt::os::vm::query(reinterpret_cast<void*>(va)).value_or(rt::os::vm::Region{});
                std::uint64_t size = 0, have = 0, total = 0, missing = 0;
                g_title_textures.at(va, [&](TitleTextureList::iterator it) { size = it->size; });
                {
                    std::lock_guard gl(g_gpu_pages_mutex);
                    for (std::uint64_t pg = va & ~0xFFFFull; pg < va + size; pg += 0x10000, ++total) {
                        if (g_gpu_view_pages.count(pg)) ++have;
                        else if (!missing) missing = pg;
                    }
                }
                BT_DEBUG("waiting title textures", "%d x %s, e.g. 0x%llx size 0x%llx (%s, allocation 0x%llx), %llu "
                             "of %llu pages in slot 31's view, first missing 0x%llx, %zu mapped there\n",
                             top[i].first, top[i].second.c_str(), (unsigned long long)va, (unsigned long long)size,
                             rt::os::vm::name(mbi.state), (unsigned long long)mbi.allocation_base,
                             (unsigned long long)have, (unsigned long long)total,
                             (unsigned long long)missing, g_gpu_view_pages.size());
            }
        }
    }
    bootytrap::stats::title_textures_waiting = std::int64_t(g_title_textures.size()) - ready;
}

// A title texture as a sparse image (docs/sparse_gpu_va.md section 6): a 2D single-slice texture in a 64 KiB console
// layout whose pages are not mapped on the CPU (slot 31's view holds them) is made a reserved resource, whose tiles
// sync_sparse_texture binds page by page. E_NOTIMPL when it does not qualify; BOOTYTRAP_SPARSE_TEXTURES=0 turns it off.
// DEBUG: why title textures were not made sparse, as counts and console bytes (the texture breakdown report)
enum SparseRefusal { kRefuseOff, kRefuseSwizzle, kRefuseShape, kRefuseGpuWritten, kRefuseCpuMapped, kRefuseCreate,
                     kRefuseCount };
const char* const kRefusalNames[kRefuseCount] = {"off", "not 64 KiB", "array/3D/MSAA", "GPU-written", "CPU-mapped",
                                                 "create failed"};
std::atomic<std::uint64_t> g_refusals[kRefuseCount], g_refusal_bytes[kRefuseCount];
void note_refusal(SparseRefusal why, const D3D12_RESOURCE_DESC& title_desc, std::uint32_t swizzle) {
    ++g_refusals[why];
    D3D12_RESOURCE_DESC desc = title_desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    if (swizzle) g_refusal_bytes[why] += rt::xg::tiled_size(desc, swizzle);
}

// DEBUG (every 5 s with the live textures report, the caller holding g_title_textures_mutex): title texture memory by
// origin (slot 133 streamed, slot 70 views), console tiling (64 KiB: modes 9/10; 4 KiB; linear) and dense or sparse,
// as console bytes and, for streamed ones, the bytes of their pages slot 31 maps now; the sparse tile pool; why
// textures were not made sparse. What 5b's budget (docs/sparse_gpu_va.md) needs: where the texture VRAM goes.
void report_texture_breakdown() {
    struct Sum {
        std::uint64_t count = 0, bytes = 0, mapped = 0;
    };
    std::map<std::string, Sum> sums;
    for (const TitleTexture& t : g_title_textures) {
        const std::uint32_t sw = t.swizzle;
        const char* tiling = sw == 9 || sw == 10 ? "64K" : sw == 0 ? "linear" : sw <= 8 ? "4K" : "other";
        char key[64];
        std::snprintf(key, sizeof key, "%u/%s/%s/sw%u", t.origin, tiling, t.sparse ? "sparse" : "dense", sw);
        Sum& sum = sums[key];
        ++sum.count;
        sum.bytes += t.size;
        for (const GpuBacking& page : t.gpu_pages) sum.mapped += page.first ? 0x10000 : 0;
    }
    std::string text;
    for (const auto& [key, sum] : sums) {
        char one[128];
        std::snprintf(one, sizeof one, " %s: %llu, %llu MiB (%llu MiB mapped);", key.c_str(),
                      (unsigned long long)sum.count, (unsigned long long)(sum.bytes >> 20),
                      (unsigned long long)(sum.mapped >> 20));
        text += one;
    }
    std::uint64_t pool = 0, free_tiles = 0;
    rt::d3d12::title_tile_pool_stats(pool, free_tiles);
    std::string refusals;
    for (int i = 0; i < kRefuseCount; ++i) {
        if (!g_refusals[i]) continue;
        char one[96];
        std::snprintf(one, sizeof one, " %s %llu (%llu MiB);", kRefusalNames[i], (unsigned long long)g_refusals[i].load(),
                      (unsigned long long)(g_refusal_bytes[i].load() >> 20));
        refusals += one;
    }
    const bool reports = sw::get(sw::REPORTS);
    if (reports)
        BT_INFO("texture breakdown", "origin/tiling/kind/swizzle: count, console MiB (mapped):%s | tile pool %llu "
                "MiB, %llu MiB free | not sparse (since start):%s\n", text.c_str(), (unsigned long long)(pool >> 20),
                (unsigned long long)((free_tiles * 0x10000) >> 20), refusals.c_str());
    std::uint64_t account_bytes[5], account_count[5];
    const char* const* names = nullptr;
    rt::d3d12::texture_accounting(account_bytes, account_count, names);
    if (reports) {
        std::string accounts;
        for (int i = 0; i < 5; ++i) {
            char one[96];
            std::snprintf(one, sizeof one, " %s %llu, %llu MiB;", names[i], (unsigned long long)account_count[i],
                          (unsigned long long)(account_bytes[i] >> 20));
            accounts += one;
        }
        BT_INFO("texture breakdown", "texture memory live, Vulkan sizes:%s\n", accounts.c_str());
    }
    // The same for the overlay, a line each
    std::string lines;
    char one[160];
    for (const auto& [key, sum] : sums) {
        std::snprintf(one, sizeof one, "%-24s %6llu  %6llu MiB  (%llu MiB mapped)\n", key.c_str(),
                      (unsigned long long)sum.count, (unsigned long long)(sum.bytes >> 20),
                      (unsigned long long)(sum.mapped >> 20));
        lines += one;
    }
    std::snprintf(one, sizeof one, "tile pool %llu MiB, %llu MiB free\n", (unsigned long long)(pool >> 20),
                  (unsigned long long)((free_tiles * 0x10000) >> 20));
    lines += one;
    for (int i = 0; i < 5; ++i) {
        if (!account_count[i]) continue;
        std::snprintf(one, sizeof one, "%-30s %6llu  %6llu MiB\n", names[i], (unsigned long long)account_count[i],
                      (unsigned long long)(account_bytes[i] >> 20));
        lines += one;
    }
    if (!refusals.empty()) lines += "not sparse:" + refusals + "\n";
    {
        bootytrap::stats::TextBlock& block = bootytrap::stats::texture_summary();
        std::lock_guard lock(block.mutex);
        block.text = std::move(lines);
        block.at_ns = bootytrap::stats::now_ns();
    }
}

HRESULT create_sparse_title_texture(ID3D12Device* real, const D3D12_RESOURCE_DESC& title_desc, std::uint64_t va,
                                    REFIID riid, void** out) {
    const bool enabled = sw::get(sw::SPARSE_TEXTURES);
    constexpr std::uint32_t kGpuWritten = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const std::uint32_t swizzle = title_swizzle(title_desc);
    const auto refuse = [&](SparseRefusal why) {
        note_refusal(why, title_desc, swizzle);
        return E_NOTIMPL;
    };
    if (!enabled || !real) return refuse(kRefuseOff);
    if (swizzle != 9 && swizzle != 10) return refuse(kRefuseSwizzle);
    if (title_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || title_desc.DepthOrArraySize != 1 ||
        title_desc.SampleDesc.Count > 1)
        return refuse(kRefuseShape);
    if (static_cast<std::uint32_t>(title_desc.Flags) & kGpuWritten) return refuse(kRefuseGpuWritten);
    D3D12_RESOURCE_DESC desc = title_desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    const std::uint64_t size = rt::xg::tiled_size(desc, swizzle);
    if (!size || title_range_mapped(va, size)) return refuse(kRefuseCpuMapped);
    desc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    desc.Alignment = 0;
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    const HRESULT hr = real->CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, nullptr, riid, out);
    if (FAILED(hr)) note_refusal(kRefuseCreate, title_desc, swizzle);
    // Its console address, as slot 133's handler records it for the committed textures it makes.
    if (SUCCEEDED(hr) && out && *out) d3d12::set_resource_title_va(static_cast<ID3D12Resource*>(*out), va);
    return hr;
}

// BOOTYTRAP_TEXTURES_IN_PLACE: a texture the GPU only reads, in a console swizzle mode RADV lays out the same way
// (SW_4KB_S, SW_64KB_D; not a mipmapped 64 KiB array, which the console stores mip by mip), whose pages the window
// shows as the title's own memory (the stream pool's GPU view with BOOTYTRAP_POOL_SLABS, or title memory slabs):
// an image at its address (Resource::create_in_place_image), sampled there. E_NOTIMPL otherwise: the caller copies.
HRESULT create_in_place_title_texture(ID3D12Device* real, const D3D12_RESOURCE_DESC& title_desc, std::uint64_t va,
                                      REFIID riid, void** out) {
    static const bool enabled = sw::get(sw::TEXTURES_IN_PLACE);
    if (!enabled || !real || !va) return E_NOTIMPL;
    const std::uint32_t swizzle = title_swizzle(title_desc);
    // DEBUG: why a linear one stays a copy, the first 32 times
    const auto refuse_linear = [&](const char* why) {
        if (swizzle == 0)
            BT_INFO_FIRST(32, "d3d12_xs", "linear title texture 0x%llx %llux%u format %d mips %u array %u dim %d flags "
                          "0x%x not in place: %s\n", (unsigned long long)va, (unsigned long long)title_desc.Width,
                          title_desc.Height, int(title_desc.Format), title_desc.MipLevels, title_desc.DepthOrArraySize,
                          int(title_desc.Dimension), unsigned(title_desc.Flags), why);
        return E_NOTIMPL;
    };
    constexpr std::uint32_t kGpuWritten = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (static_cast<std::uint32_t>(title_desc.Flags) & kGpuWritten || title_desc.SampleDesc.Count > 1)
        return refuse_linear("GPU-written or multisampled");
    static const bool mips = sw::get(sw::TEXTURES_IN_PLACE_MIPS);
    if (!mips && title_desc.MipLevels > 1) return refuse_linear("mipmapped (TEXTURES_IN_PLACE_MIPS=0)");
    const bool volume = title_desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    // Linear (mode 0): one mip of one 1D or 2D layer, at the console's row pitch (sp523/sp525: Texture1D strips of
    // 37-261 texels in the stream pool were refilled from the CPU hundreds of times each)
    const bool linear = swizzle == 0;
    if (linear) {
        if ((title_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
             title_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D) ||
            title_desc.MipLevels != 1 || title_desc.DepthOrArraySize != 1)
            return refuse_linear("not one mip of one 1D or 2D layer");
    } else {
        if (swizzle != 5 && swizzle != 10) return E_NOTIMPL;
        if (volume ? swizzle != 5
                   : title_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
                         (swizzle == 10 && title_desc.DepthOrArraySize > 1 && title_desc.MipLevels > 1))
            return E_NOTIMPL;
    }
    D3D12_RESOURCE_DESC desc = title_desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    std::uint64_t size = 0, pitch = 0;
    if (linear) {
        std::uint64_t offset = 0;
        std::uint32_t row = 0, slice = 0;
        if (!rt::xg::linear_subresource(title_desc, 0, offset, row, slice, size) || offset)
            return refuse_linear("no console linear layout");
        pitch = row;
        if (const std::uint64_t extent = rt::xg::linear_extent(title_desc)) size = extent;
    } else {
        size = rt::xg::tiled_size(desc, swizzle);
    }
    if (!size || !(bootytrap::pool_roles::in_gpu_view(va, size) || title_slab_backed(va, size)))
        return refuse_linear("memory not in the GPU view or on a slab");
    const HRESULT hr = d3d12::create_in_place_texture(real, desc, swizzle, va, riid, out, pitch, linear ? 0 : size);
    if (FAILED(hr)) refuse_linear("refused by the layer");
    static std::atomic<std::uint64_t> made{0}, refused{0};
    const std::uint64_t n = (SUCCEEDED(hr) ? made : refused).fetch_add(1, std::memory_order_relaxed) + 1;
    if ((n & (n - 1)) == 0)
        BT_INFO("d3d12_xs", "title textures in place: %llu made, %llu refused by the layer\n",
                (unsigned long long)made.load(), (unsigned long long)refused.load());
    return hr;
}

// Attached to a streamed texture as private data: released when the texture is destroyed, which is when the title
// has freed it, and its entry goes then (sp40/sp41: an extra reference kept evicted textures alive, 6 GiB).
// {7c1d2e44-5a9b-4f1e-b3a2-0d6e8c41f5a7}
constexpr GUID kTitleTextureWatchKey{0x7c1d2e44, 0x5a9b, 0x4f1e, {0xb3, 0xa2, 0x0d, 0x6e, 0x8c, 0x41, 0xf5, 0xa7}};
class TitleTextureWatch final : public IUnknown {
public:
    explicit TitleTextureWatch(ID3D12Resource* resource, void (*on_destroy)(ID3D12Resource*) = nullptr)
        : resource_(resource), on_destroy_(on_destroy) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override {
        if (!out) return E_POINTER;
        if (riid != __uuidof(IUnknown)) {
            *out = nullptr;
            return E_NOINTERFACE;
        }
        *out = this;
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG left = --refs_;
        if (left == 0) {
            if (on_destroy_) {
                on_destroy_(resource_);
            } else {
                std::lock_guard lock(g_title_textures_mutex);
                g_title_textures.with_resource(resource_, [](TitleTextureList::iterator it) {
                    if (!it->owned) g_title_textures.erase(it);
                });
            }
            delete this;
        }
        return left;
    }

private:
    std::atomic<ULONG> refs_{1};
    ID3D12Resource* resource_;
    void (*on_destroy_)(ID3D12Resource*);
};

// A slot-133 texture: tracked (no reference: TitleTextureWatch) and filled like a slot-70 one.
void track_title_texture(std::uint64_t va, const D3D12_RESOURCE_DESC& title_desc, ID3D12Resource* resource,
                         bool in_place) {
    D3D12_RESOURCE_DESC desc = title_desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    std::uint64_t offset = 0, size = 0;
    std::uint32_t row = 0, slice = 0;
    if (!rt::xg::linear_subresource(desc, 0, offset, row, slice, size)) return;
    if (const std::uint64_t extent = rt::xg::linear_extent(desc)) size = extent;
    TitleTexture t = in_place ? make_in_place_texture(va, desc, resource, title_swizzle(title_desc))
                              : make_title_texture(va, size, desc, resource, title_swizzle(title_desc));
    t.origin = 133;
    // No reference of ours: the title frees the texture by releasing it, and the watch drops the entry then.
    if (auto* watch = new (std::nothrow) TitleTextureWatch(resource)) {
        resource->SetPrivateDataInterface(kTitleTextureWatchKey, watch);
        watch->Release();  // the resource holds the only reference now
    }
    // The 1024x1024 BC7 / BC5 textures whose pages never arrive (sp18/sp19): the first ones name the game code on the
    // stack (words in the image's text range, nearest first), the start of the static search for their loader.
    if (desc.Width == 1024 && desc.Height == 1024 &&
        (desc.Format == DXGI_FORMAT_BC7_UNORM || desc.Format == DXGI_FORMAT_BC7_UNORM_SRGB ||
         desc.Format == DXGI_FORMAT_BC5_UNORM)) {
        static std::atomic<int> traced{0};
        if (traced.fetch_add(1, std::memory_order_relaxed) < 12) {
            volatile std::uint64_t marker = 0;
            const auto* sp = reinterpret_cast<const std::uint64_t*>(const_cast<std::uint64_t*>(&marker));
            std::string frames;
            int found = 0;
            for (int i = 0; i < 1024 && found < 10; ++i) {
                const std::uint64_t w = sp[i];
                if (w >= 0x140001000ull && w < 0x146000000ull) {
                    char one[24];
                    std::snprintf(one, sizeof(one), " 0x%llx", (unsigned long long)w);
                    frames += one;
                    ++found;
                }
            }
            BT_INFO("d3d12_xs", "slot 133 title texture 0x%llx format %u: game code on the stack%s\n",
                    (unsigned long long)va, unsigned(desc.Format), frames.c_str());
        }
    }
    BT_DEBUG_FIRST(12, "d3d12_xs", "slot 133 texture at 0x%llx: %llux%u format %u mips %u layout 0x%x%s, %s\n",
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(desc.Width), desc.Height,
                 static_cast<unsigned>(desc.Format), desc.MipLevels, static_cast<unsigned>(title_desc.Layout),
                 t.swizzle ? " (detiled)" : "", t.ready ? "filled from the title" : "filled once its pages are mapped");
    std::lock_guard lock(g_title_textures_mutex);
    retire_overlapping_textures(t.va, t.size);
    g_title_textures.push_back(t);
}

// The largest live title textures, BOOTYTRAP_CAPTURE_TEXTURES of them (1 or "on": 256). All of them, 13,755 in sp274,
// stalled the frame that queued their readbacks, and the capture was never written.
void list_probe::diag_queue_title_textures() {
    std::vector<ID3D12Resource*> textures;
    {
        std::lock_guard lock(g_title_textures_mutex);
        for (const TitleTexture& t : g_title_textures) textures.push_back(t.resource);
    }
    const std::size_t live = textures.size();
    std::size_t limit = 256;
    if (const std::uint64_t n = sw::get(sw::CAPTURE_TEXTURES); n > 1) limit = std::size_t(n);
    const auto texels = [](ID3D12Resource* r) {
        const D3D12_RESOURCE_DESC d = r->GetDesc();
        return d.Width * d.Height * d.DepthOrArraySize;
    };
    std::stable_sort(textures.begin(), textures.end(),
                     [&](ID3D12Resource* a, ID3D12Resource* b) { return texels(a) > texels(b); });
    if (textures.size() > limit) textures.resize(limit);
    bootytrap::diag::log("title textures: %zu of %zu live, the largest", textures.size(), live);
    for (ID3D12Resource* r : textures) {
        bootytrap::diag::log("  title texture %s", diag_resource(r).c_str());
        diag_queue_dump(r, "title");
    }
}

// Textures the GPU writes that have a console address (slot 127's committed targets, slot 133's placed ones): a view
// the title makes at that address (slot 70) is a view of the texture itself, as on the console, where both are the
// same memory. A texture filled from the title's bytes would be overwritten by the CPU's view of that memory (run
// fps8: bloom targets re-uploaded every frame, 1.4 GiB per 2 s, 2 fps menus). A later texture at the same address
// takes its place here. The layer holds no reference: releasing its own while descriptors still named the texture
// lost the device (run ds1), and keeping one kept every replaced texture alive (sp43); the title's release decides.
std::mutex g_gpu_textures_mutex;
std::unordered_map<std::uint64_t, ID3D12Resource*> g_gpu_textures;

// No reference of ours (sp43: each texture the title placed again at an address stayed alive behind the map, the bulk
// of 7 GiB): the title's release ends it, as on a PC, and the watch drops its entry then.
// DEBUG: every live GPU-written texture at a console address, for the aliasing figure of the residency report.
std::unordered_map<ID3D12Resource*, std::uint64_t> g_gpu_textures_live;  // under g_gpu_textures_mutex

void register_gpu_texture(std::uint64_t va, ID3D12Resource* resource) {
    if (!va || !resource) return;
    {
        std::lock_guard lock(g_gpu_textures_mutex);
        g_gpu_textures[va] = resource;
        g_gpu_textures_live[resource] = va;
    }
    constexpr GUID kGpuTextureWatchKey{0x3b8e6f12, 0x9d47, 0x4c2a, {0x81, 0x5e, 0x26, 0xa9, 0x0c, 0x7d, 0xe4, 0x13}};
    if (auto* watch = new (std::nothrow) TitleTextureWatch(resource, [](ID3D12Resource* gone) {
            std::lock_guard lock(g_gpu_textures_mutex);
            std::erase_if(g_gpu_textures, [&](const auto& entry) { return entry.second == gone; });
            g_gpu_textures_live.erase(gone);
        })) {
        resource->SetPrivateDataInterface(kGpuTextureWatchKey, watch);
        watch->Release();
    }
}
}  // namespace xsd

// DEBUG: the live GPU-written textures at console addresses: how many, the bytes the layer allocates for them (each its
// own image), and the footprint of their address ranges (what they take where overlapping ones share memory, as on
// the console). docs/sparse_gpu_va.md section 6.
void gpu_texture_aliasing(std::uint64_t& count, std::uint64_t& allocated, std::uint64_t& footprint) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    {
        std::lock_guard lock(g_gpu_textures_mutex);
        for (const auto& [resource, va] : g_gpu_textures_live) {
            const D3D12_RESOURCE_DESC desc = resource->GetDesc();
            ID3D12Device* device = nullptr;
            std::uint64_t size = 0;
            if (SUCCEEDED(resource->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&device))) && device) {
                const D3D12_RESOURCE_ALLOCATION_INFO info = device->GetResourceAllocationInfo(0, 1, &desc);
                size = info.SizeInBytes == ~0ull ? 0 : info.SizeInBytes;
                device->Release();
            }
            ranges.push_back({va, size});
        }
    }
    count = ranges.size();
    allocated = footprint = 0;
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t end = 0;
    for (const auto& [va, size] : ranges) {
        allocated += size;
        const std::uint64_t start = std::max(va, end);
        if (va + size > start) footprint += va + size - start;
        end = std::max(end, va + size);
    }
}

void title_texture_ranges(std::vector<std::pair<std::uint64_t, std::uint64_t>>& out) {
    out.clear();
    {
        std::lock_guard lock(g_title_textures_mutex);
        for (const TitleTexture& t : g_title_textures) out.push_back({t.va, t.size});
    }
    std::lock_guard lock(g_gpu_textures_mutex);
    for (const auto& [va, resource] : g_gpu_textures) {
        D3D12_RESOURCE_DESC desc = resource->GetDesc();
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        std::uint64_t offset = 0, size = 0;
        std::uint32_t row = 0, slice = 0;
        if (rt::xg::linear_subresource(desc, 0, offset, row, slice, size)) out.push_back({va, size});
    }
}

namespace xsd {
ID3D12Resource* gpu_texture_at(std::uint64_t va, const D3D12_RESOURCE_DESC& desc) {
    std::lock_guard lock(g_gpu_textures_mutex);
    const auto it = g_gpu_textures.find(va);
    if (it == g_gpu_textures.end()) return nullptr;
    const D3D12_RESOURCE_DESC have = it->second->GetDesc();
    return have.Dimension == desc.Dimension && have.Width == desc.Width && have.Height == desc.Height &&
                   have.DepthOrArraySize == desc.DepthOrArraySize
               ? it->second
               : nullptr;
}

// The first mip an SRV can read: MostDetailedMip, or the floor of ResourceMinLODClamp when that is further in
std::uint32_t first_view_mip(const D3D12_SHADER_RESOURCE_VIEW_DESC& srv) {
    std::uint32_t most = 0;
    float clamp = 0.0f;
    switch (srv.ViewDimension) {
    case D3D12_SRV_DIMENSION_TEXTURE2D: most = srv.Texture2D.MostDetailedMip; clamp = srv.Texture2D.ResourceMinLODClamp; break;
    case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
        most = srv.Texture2DArray.MostDetailedMip;
        clamp = srv.Texture2DArray.ResourceMinLODClamp;
        break;
    case D3D12_SRV_DIMENSION_TEXTURECUBE: most = srv.TextureCube.MostDetailedMip; clamp = srv.TextureCube.ResourceMinLODClamp; break;
    case D3D12_SRV_DIMENSION_TEXTURE3D: most = srv.Texture3D.MostDetailedMip; clamp = srv.Texture3D.ResourceMinLODClamp; break;
    default: return 0;
    }
    const std::uint32_t clamped = clamp > 0.0f && clamp < 32.0f ? std::uint32_t(clamp) : 0;
    // DEBUG (LOG_TITLE_TARGETS): how often the clamp is what limits the view
    static std::atomic<std::uint64_t> views{0}, by_clamp{0};
    const std::uint64_t n = views.fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint64_t k = by_clamp.fetch_add(clamped > most, std::memory_order_relaxed) + (clamped > most);
    static const bool log_clamp = sw::get(sw::LOG_TITLE_TARGETS);
    if (log_clamp && (n & (n - 1)) == 0)
        BT_INFO("title targets", "slot 70 views limited by their min LOD clamp: %llu of %llu\n", (unsigned long long)k,
                (unsigned long long)n);
    return std::max(most, clamped);
}

bool texture_view_at_address(DeviceProxy* self, const D3D12_RESOURCE_DESC& title_desc,
                             const D3D12_SHADER_RESOURCE_VIEW_DESC& srv, std::uint64_t va, std::uint64_t handle) {
    D3D12_RESOURCE_DESC desc = title_desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Alignment = 0;
    desc.Flags = D3D12_RESOURCE_FLAGS(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    std::uint64_t offset = 0, size = 0;
    std::uint32_t row = 0, slice = 0;
    if (ID3D12Resource* target = gpu_texture_at(va, desc)) {
        self->real->CreateShaderResourceView(target, &srv, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
        return true;
    }
    if (!rt::xg::linear_subresource(desc, 0, offset, row, slice, size)) return false;
    if (const std::uint64_t extent = rt::xg::linear_extent(desc)) size = extent;
    // The most detailed mip the view reads. TITLE_VIEW_MIPS: a dense single-slice 2D texture viewed from mip m > 0 (a
    // streamed one whose detailed mips are not in yet) gets an image of mips m.. only, as the console holds only those;
    // the full chain was 3.0 of 3.7 GiB of the live slot 70 textures in sp444.
    // The first mip the view can read: its most detailed one, or the min LOD clamp past it. The title's streamed
    // textures are viewed from mip 0 with the clamp at the first resident mip (FUN_14501f530 writes it), and their
    // neighbours are packed into the unresident mips (sp452: 131k such overlaps, all live)
    const std::uint32_t swizzle_word = title_swizzle(title_desc);
    // A live object's view: its block holds only the mips that fit in the block's size (tail-first layout, the
    // largest mips missing until they stream in), and the view reads no further
    const bool live_block = g_view_block && g_view_block == va;
    const std::uint32_t block_bytes = live_block ? g_view_block_size : 0;
    g_new_block_bytes = block_bytes;
    g_view_block = 0;
    std::uint32_t view_mip = first_view_mip(srv);
    if (block_bytes && desc.DepthOrArraySize == 1)
        while (view_mip + 1 < desc.MipLevels && rt::xg::resident_size(desc, swizzle_word, view_mip) > block_bytes)
            ++view_mip;
    static const bool view_mips = sw::get(sw::TITLE_VIEW_MIPS);
    const bool dense_layout = swizzle_word != 9 && swizzle_word != 10;
    std::uint32_t trim = view_mips && dense_layout && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
                                       desc.DepthOrArraySize == 1 && srv.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D &&
                                       view_mip < desc.MipLevels
                                   ? view_mip
                                   : 0;
    // The view as the image has it: mip m of the console is the image's mip 0
    const auto view_of = [&](std::uint32_t mip_offset) {
        D3D12_SHADER_RESOURCE_VIEW_DESC v = srv;
        if (mip_offset && v.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D) {
            const UINT most = v.Texture2D.MostDetailedMip;
            // mips the image lacks below its first one (a view limited by its clamp starts before mip_offset)
            const UINT missing = mip_offset > most ? mip_offset - most : 0;
            v.Texture2D.MostDetailedMip -= std::min(mip_offset, most);
            if (v.Texture2D.MipLevels != UINT(-1)) v.Texture2D.MipLevels -= std::min(missing, v.Texture2D.MipLevels - 1);
            v.Texture2D.ResourceMinLODClamp = std::max(0.0f, v.Texture2D.ResourceMinLODClamp - float(mip_offset));
        }
        return v;
    };
    std::uint32_t found_offset = 0;
    const auto find = [&] {
        ID3D12Resource* found = nullptr;
        g_title_textures.at(va, [&](TitleTextureList::iterator it) {
            const TitleTexture& t = *it;
            if (t.desc.Width == desc.Width && t.desc.Height == desc.Height && t.desc.Format == desc.Format &&
                t.desc.MipLevels == desc.MipLevels && t.desc.DepthOrArraySize == desc.DepthOrArraySize &&
                t.mip_offset <= view_mip) {
                found = t.resource;
                found_offset = t.mip_offset;
            }
        });
        return found;
    };
    ID3D12Resource* resource = nullptr;
    {
        std::lock_guard lock(g_title_textures_mutex);
        resource = find();
    }
    if (resource) {
        const D3D12_SHADER_RESOURCE_VIEW_DESC v = view_of(found_offset);
        self->real->CreateShaderResourceView(resource, &v, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
        return true;
    }
    // Made outside the lock, which every submission's refresh takes; a thread that made the same texture meanwhile
    // wins, and this one is dropped.
    if (!resource) {
        D3D12_RESOURCE_DESC sparse_desc = desc;
        sparse_desc.Layout = title_desc.Layout;  // the Xbox layout word: its swizzle mode
        HRESULT hr = create_in_place_title_texture(self->real, sparse_desc, va, IID_PPV_ARGS(&resource));
        const bool in_place = SUCCEEDED(hr);
        if (!in_place) hr = create_sparse_title_texture(self->real, sparse_desc, va, IID_PPV_ARGS(&resource));
        if (SUCCEEDED(hr)) trim = 0;  // a sparse or in-place image has the whole chain
        if (FAILED(hr)) {
            resource = nullptr;
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_CUSTOM;
            heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
            heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
            D3D12_RESOURCE_DESC image = desc;
            if (trim) {
                image.Width = std::max<UINT64>(1, desc.Width >> trim);
                image.Height = std::max<UINT>(1, desc.Height >> trim);
                image.MipLevels = UINT16(desc.MipLevels - trim);
            }
            hr = self->real->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &image, D3D12_RESOURCE_STATE_COMMON,
                                                     nullptr, IID_PPV_ARGS(&resource));
        }
        BT_INFO_FIRST(24, "d3d12_xs", "slot 70 texture at 0x%llx: %llux%u format %u mips %u layout 0x%x -> 0x%08lx\n",
                     static_cast<unsigned long long>(va), static_cast<unsigned long long>(desc.Width), desc.Height,
                     static_cast<unsigned>(desc.Format), desc.MipLevels, static_cast<unsigned>(title_desc.Layout),
                     static_cast<unsigned long>(hr));
        static const bool log_made = sw::get(sw::LOG_TITLE_TARGETS);
        if (log_made && SUCCEEDED(hr))
            BT_INFO("title targets", "slot 70 texture at 0x%llx: %llux%u format %u, image 0x%llx\n",
                    (unsigned long long)va, (unsigned long long)desc.Width, desc.Height, unsigned(desc.Format),
                    (unsigned long long)d3d12::image_address_of(resource));
        if (FAILED(hr)) return false;
        TitleTexture t = in_place ? make_in_place_texture(va, desc, resource, title_swizzle(title_desc))
                                  : make_title_texture(va, size, desc, resource, title_swizzle(title_desc), trim);
        t.origin = 70;
        t.owned = true;
        t.block_bytes = block_bytes;
        t.handle = handle;
        {
            static std::atomic<std::uint64_t> made{0}, linked{0};
            const std::uint64_t n = made.fetch_add(1, std::memory_order_relaxed) + 1;
            const std::uint64_t k = linked.fetch_add(live_block, std::memory_order_relaxed) + live_block;
            static const bool log_linked = sw::get(sw::LOG_TITLE_TARGETS);
            if (log_linked && (n & (n - 1)) == 0)
                BT_INFO("title targets", "slot 70 textures from a live object's block: %llu of %llu\n",
                        (unsigned long long)k, (unsigned long long)n);
        }
        t.view_mip = view_mip;
        static const bool resident_overlap = sw::get(sw::TITLE_RESIDENT_OVERLAP);
        if (resident_overlap && t.view_mip && t.swizzle)
            if (const std::uint64_t resident = rt::xg::resident_size(desc, t.swizzle, t.view_mip); resident && resident < t.size)
                t.footprint = resident;
        if (log_made)
            BT_INFO("title targets", "slot 70 view of image 0x%llx: mips from %u, swizzle %u, footprint 0x%llx of 0x%llx\n",
                    (unsigned long long)d3d12::image_address_of(resource), t.view_mip, t.swizzle,
                    (unsigned long long)footprint_of(t), (unsigned long long)t.size);
        if (!t.ready) {
            BT_INFO_FIRST(12, "d3d12_xs", "slot 70 texture at 0x%llx (%llu bytes): pages not all mapped yet, "
                         "filled once they are\n", static_cast<unsigned long long>(va),
                         static_cast<unsigned long long>(size));
        }
        std::lock_guard lock(g_title_textures_mutex);
        if (live_block) g_live_blocks.insert(va);
        if (ID3D12Resource* other = find()) {
            resource->Release();
            resource = other;
        } else {
            found_offset = trim;
            retire_overlapping_textures(t.va, footprint_of(t));
            g_title_textures.push_back(t);
        }
    }
    const D3D12_SHADER_RESOURCE_VIEW_DESC v = view_of(found_offset);
    self->real->CreateShaderResourceView(resource, &v, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
    return true;
}
}  // namespace xsd

void install_streamer_hooks(std::uint8_t* base) {
    if (!sw::get(sw::TITLE_STREAMER_RETIRE) || !base) return;
    // the hooks call the title's FUN_144ecc8f0: none goes in unless it is the function measured
    static const std::uint8_t gpu_address_prologue[8] = {0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xC8, 0x48};
    if (std::memcmp(base + 0x4ecc8f0, gpu_address_prologue, sizeof(gpu_address_prologue)) != 0) {
        BT_WARN("d3d12_xs", "streamer hooks: RVA 0x4ECC8F0 is not the texture GPU address function (another build?), "
                "none installed\n");
        return;
    }
    xsd::g_image_base = base;
    struct Hook {
        std::uint32_t rva;
        std::uint8_t prologue[8];
        bootytrap::hooks::ObserveFn fn;
        const char* name;
    };
    // the replacement FUN_145454ca0 hands its block to the object and then destroys: its block lives on
    static thread_local std::uint64_t swap_replacement = 0;
    static const Hook hooks[] = {
        {0x5454ca0, {0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53},
         [](std::uint64_t object, std::uint64_t replacement) RT_CALLBACK {
             const std::uint64_t old_block = xsd::texture_block(object, true);
             if (old_block != xsd::texture_block(replacement, true)) {
                 xsd::retire_textures_at(old_block, replacement ? "block superseded by the streamer" : "block released by the streamer");
                 xsd::forget_block(old_block);
             }
             swap_replacement = replacement;
         },
         "texture block swap/release"},
        // the resource base destructor, which every subclass's destruction runs (the 0x50-byte texture's virtual
        // delete FUN_145eb1f70, the 0x70-byte FUN_142481c00, FUN_144fb03f0, the swap's replacement), so a texture
        // deleted through its vtable is seen as well
        {0x4fafe50, {0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8D, 0x05},
         [](std::uint64_t object, std::uint64_t) RT_CALLBACK {
             if (object == swap_replacement) {
                 swap_replacement = 0;
                 return;
             }
             const std::uint64_t block = xsd::texture_block(object, true);
             xsd::retire_textures_at(block, "texture destroyed by the title");
             xsd::forget_block(block);
         },
         "resource destructor"},
        // a subclass destructor that releases +0x20's block (FUN_144fafdb0) before the base one runs
        {0x4fafd60, {0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x8D, 0x05},
         [](std::uint64_t object, std::uint64_t) RT_CALLBACK {
             const std::uint64_t block = xsd::texture_block(object, true);
             xsd::retire_textures_at(block, "texture destroyed by the title");
             xsd::forget_block(block);
         },
         "block-owning resource destructor"},
        // the view builder: the block of its texture object (the title calls Texture_GpuAddress on it right after,
        // so it lives), for the slot 70 call it makes on this thread
        {0x501f530, {0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81},
         [](std::uint64_t, std::uint64_t object) RT_CALLBACK {
             xsd::g_view_block = xsd::texture_block(object, true);
             xsd::g_view_block_size = object ? *reinterpret_cast<const std::uint32_t*>(object + 8) << 10 : 0;
         },
         "texture view builder"},
    };
    for (const Hook& h : hooks) {
        if (!h.fn) continue;
        if (std::memcmp(base + h.rva, h.prologue, sizeof(h.prologue)) != 0) {
            BT_WARN("d3d12_xs", "streamer hook %s: RVA 0x%X does not start as expected (another build?), not hooked\n",
                    h.name, h.rva);
            continue;
        }
        const auto r = bootytrap::hooks::hook_image_observe(base, h.rva, h.fn);
        BT_INFO("d3d12_xs", "streamer hook %s at RVA 0x%X: %s, %zu direct call(s)\n", h.name, h.rva,
                r.ok ? "hooked" : r.error, r.redirected);
    }
}
}  // namespace rt::d3d12_xs

namespace rt::d3d12 {
void note_title_gpu_write(const char* what, std::uint64_t va, std::uint64_t size) {
    rt::d3d12_xs::xsd::fill_check_gpu_write(what, va, size);
}
}  // namespace rt::d3d12
