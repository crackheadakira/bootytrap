// GPU page mapping: the title's GPU virtual address views, BVH watch and coherence, reads through the views.
#include "d3d12/xs/proxy.h"
#include "diag/pool_access.h"
#include "memory/pool_writes.h"

namespace rt::d3d12_xs {
// DEBUG (BOOTYTRAP_BVH_SNAPSHOT): the geometry record count of each LeafRehydration records block, by its VA
std::mutex g_bvh_records_mutex;
std::unordered_map<std::uint64_t, std::uint32_t> g_bvh_records;
void note_bvh_records(std::uint64_t va, std::uint32_t count) {
    std::lock_guard lock(g_bvh_records_mutex);
    if (g_bvh_records.size() > 65536) g_bvh_records.clear();
    g_bvh_records[va] = count;
}
std::uint32_t bvh_record_count(std::uint64_t va) {
    std::lock_guard lock(g_bvh_records_mutex);
    const auto it = g_bvh_records.find(va);
    return it == g_bvh_records.end() ? 0 : it->second;
}

namespace xsd {
std::mutex g_gpu_pages_mutex;
rt::xmem::GpuPages g_gpu_pages{};
bool g_gpu_pages_listening = false;
std::vector<rt::xmem::GpuPageEvent> g_gpu_view_events;  // slot 31's, in call order
// What slot 31 maps now, page VA -> (section, offset), for title textures in the GPU-only view, and a count of its
// changes so a texture over them knows to look again.
std::unordered_map<std::uint64_t, std::pair<void*, std::uint64_t>> g_gpu_view_pages;
bool diag_xmem_backing(std::uint64_t va, void*& section, std::uint64_t& offset) {  // DEBUG
    return g_gpu_pages.backing && g_gpu_pages.backing(va, section, offset);
}
bool diag_gpu_view_backing(std::uint64_t va, void*& section, std::uint64_t& offset) {  // DEBUG
    std::lock_guard lock(g_gpu_pages_mutex);
    const auto it = g_gpu_view_pages.find(va);
    if (it == g_gpu_view_pages.end()) return false;
    section = it->second.first;
    offset = it->second.second;
    return true;
}

namespace bvh_watch {
// DEBUG (crash A, BOOTYTRAP_BVH_WATCH=1): XboxBvhBuilder's in-place passes, watched as their lists are recorded.
// A LeafRehydration of a structure already rehydrated (its header word read through the title's CPU view, and the
// DirectStorage writes into its pages since the first time), the pages the bvh/ passes write through root UAVs, and
// DirectStorage writes into those pages, whose window copies are then copied again over what the GPU wrote.
bool on() { return sw::get(sw::BVH_WATCH); }
std::mutex mutex;
using Key = std::pair<void*, std::uint64_t>;  // the page's section and offset: what DirectStorage's writes name
std::map<Key, std::uint64_t> pages;           // pages bvh/ passes write -> DirectStorage writes into them since
std::set<std::uint64_t> page_vas;
std::uint64_t ds_over = 0;
struct Structure {
    std::uint32_t passes = 0;
    std::uint32_t first_list = 0;
    std::uint64_t ds_at_first = 0;
    std::uint64_t first_va = 0;
};
// By the header's physical page and its offset in it: window copies belong to pages, which the title can map at
// several VAs
std::map<Key, Structure> rehydrated;
std::size_t next_report = 64;

bool page_key(std::uint64_t page, Key& key) {
    void* section = nullptr;
    std::uint64_t offset = 0;
    if (!diag_gpu_view_backing(page, section, offset) && !diag_xmem_backing(page, section, offset)) return false;
    key = {section, offset};
    return true;
}

// The first two words of the header at `va` as the title's CPU reads them (XboxBvhBuilder reads the raw VA), zeros
// where nothing is readable
bool header(std::uint64_t va, std::uint32_t (&w)[2]) {
    std::uint8_t bytes[8] = {};
    rt::d3d12::copy_readable(bytes, va, 8);
    std::memcpy(w, bytes, 8);
    return w[0] || w[1];
}
std::unordered_map<std::uint32_t, std::uint64_t> source;  // list -> root UAV 1 last bound by a bvh/ pass
}  // namespace bvh_watch

void bvh_watch_bind(std::uint32_t list, void* pipeline, UINT param, std::uint64_t va) {
    if (!bvh_watch::on() || !va || !pipeline) return;
    const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(pipeline));
    if (name.rfind("bvh/", 0) != 0) return;
    std::uint32_t w[2] = {};
    const bool have = bvh_watch::header(va, w);
    // An XboxBvh4Header (version 6 in the low half of flags) gives the structure's size; else one page
    const std::uint64_t bytes = have && (w[0] & 0xFFFF) == 6 ? 64 * (std::uint64_t(w[1]) + 1) : 0x10000;
    std::vector<std::pair<std::uint64_t, bvh_watch::Key>> keys;
    for (std::uint64_t page = va & ~std::uint64_t(0xFFFF); page < va + bytes; page += 0x10000) {
        bvh_watch::Key key;
        if (bvh_watch::page_key(page, key)) keys.push_back({page, key});
    }
    std::lock_guard lock(bvh_watch::mutex);
    std::uint64_t ds = 0;
    for (const auto& [page, key] : keys) {
        bvh_watch::page_vas.insert(page);
        ds += bvh_watch::pages.emplace(key, 0).first->second;
    }
    if (param == 1) bvh_watch::source[list] = va;
    if (bvh_watch::page_vas.size() >= bvh_watch::next_report) {
        bvh_watch::next_report *= 2;
        std::size_t runs = 0;
        std::uint64_t last = 0;
        for (const std::uint64_t page : bvh_watch::page_vas) {
            if (!runs || page != last + 0x10000) ++runs;
            last = page;
        }
        BT_WARN("bvh watch", "%zu pages (%zu MiB) written by bvh/ passes in %zu runs of contiguous VAs, %zu section "
                "pages; %zu structures rehydrated; DirectStorage wrote into those pages %llu times\n",
                bvh_watch::page_vas.size(), bvh_watch::page_vas.size() >> 4, runs, bvh_watch::pages.size(),
                bvh_watch::rehydrated.size(), (unsigned long long)bvh_watch::ds_over);
    }
}

// A LeafRehydration dispatch: its Source (root UAV 1) rehydrated by an earlier one is the in-place double pass
void bvh_watch_dispatch(std::uint32_t list, void* pipeline) {
    if (!bvh_watch::on() || !pipeline) return;
    if (bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(pipeline)) != "bvh/LeafRehydration")
        return;
    std::uint64_t va = 0;
    {
        std::lock_guard lock(bvh_watch::mutex);
        const auto it = bvh_watch::source.find(list);
        if (it == bvh_watch::source.end()) return;
        va = it->second;
    }
    std::uint32_t w[2] = {};
    const bool have = bvh_watch::header(va, w);
    std::vector<bvh_watch::Key> keys;
    const std::uint64_t bytes = have && (w[0] & 0xFFFF) == 6 ? 64 * (std::uint64_t(w[1]) + 1) : 0x10000;
    for (std::uint64_t page = va & ~std::uint64_t(0xFFFF); page < va + bytes; page += 0x10000) {
        bvh_watch::Key key;
        if (bvh_watch::page_key(page, key)) keys.push_back(key);
    }
    std::lock_guard lock(bvh_watch::mutex);
    std::uint64_t ds = 0;
    for (const bvh_watch::Key& key : keys)
        if (const auto p = bvh_watch::pages.find(key); p != bvh_watch::pages.end()) ds += p->second;
    if (keys.empty()) return;
    const bvh_watch::Key at{keys.front().first, keys.front().second + (va & 0xFFFF)};
    bvh_watch::Structure& st = bvh_watch::rehydrated[at];
    if (st.passes++ == 0) {
        st.first_list = list;
        st.ds_at_first = ds;
        st.first_va = va;
        return;
    }
    BT_WARN_FIRST(64, "bvh watch", "L%u rehydrates the structure at section %p + 0x%llx again (pass %u, VA 0x%llx, "
            "first at VA 0x%llx in L%u): title header flags 0x%08x (%s), DirectStorage wrote its pages %llu times "
            "since\n",
            list, at.first, (unsigned long long)at.second, st.passes, (unsigned long long)va,
            (unsigned long long)st.first_va, st.first_list, w[0],
            have ? ((w[0] & 0x1000000) ? "dehydrated" : "rehydrated") : "unreadable",
            (unsigned long long)(ds - st.ds_at_first));
}

// DirectStorage's writes into pages bvh/ passes write: the window copies them again over the GPU's results
void bvh_watch_written(const rt::xmem::GpuPageEvent* events, std::size_t n) {
    if (!bvh_watch::on() || !n) return;
    std::lock_guard lock(bvh_watch::mutex);
    for (std::size_t i = 0; i < n; ++i) {
        const auto it = bvh_watch::pages.find({events[i].section, events[i].offset});
        if (it == bvh_watch::pages.end()) continue;
        ++it->second;
        if (++bvh_watch::ds_over <= 32)
            BT_WARN("bvh watch", "DirectStorage wrote a page bvh/ passes write (section %p + 0x%llx): its window copy "
                    "is copied again over the GPU's writes\n", events[i].section, (unsigned long long)events[i].offset);
    }
}

// Slot 31's pages the GPU writes in place, bound to the title's own memory (bvh_coherent_bind): (section, offset) ->
// (imported VkDeviceMemory, offset), and the VAs bound so
std::map<std::pair<void*, std::uint64_t>, std::pair<void*, std::uint64_t>> g_gpu_view_imported;
std::unordered_set<std::uint64_t> g_gpu_view_direct;
// BOOTYTRAP_FILL_CHECK: any page of [va, va + size) mapped by slot 31 (a copied page or a slab page bound in place)

std::string describe_bvh_page(std::uint64_t gpu_va) {
    constexpr std::uint64_t kPage = 0x10000;
    const std::uint64_t page = gpu_va & ~(kPage - 1);
    char text[512];
    int at = 0;
    {
        std::lock_guard lock(g_gpu_pages_mutex);
        const auto it = g_gpu_view_pages.find(page);
        if (it == g_gpu_view_pages.end()) {
            at += std::snprintf(text + at, sizeof(text) - at, "GPU page not slot-31 mapped");
        } else {
            const auto imp = g_gpu_view_imported.find(it->second);
            at += std::snprintf(text + at, sizeof(text) - at, "GPU page = section %p + 0x%llx, %s", it->second.first,
                                (unsigned long long)it->second.second,
                                g_gpu_view_direct.count(page) ? (imp != g_gpu_view_imported.end() ? "bound to title memory"
                                                                                                    : "direct, not imported?")
                                                              : "WINDOW COPY");
        }
    }
    const std::uint8_t* image = bootytrap::bvh_probe::image();
    if (!image) return text;
    std::uint64_t cpu_view = 0, view_size = 0, gpu_view = 0;
    std::memcpy(&cpu_view, image + 0x9e1dac0, 8);
    std::memcpy(&view_size, image + 0x9e1dac8, 8);
    std::memcpy(&gpu_view, image + 0x9e1dad0, 8);
    if (gpu_va < gpu_view || gpu_va >= gpu_view + view_size) {
        std::snprintf(text + at, sizeof(text) - at, "; outside the stream view 0x%llx + 0x%llx (CPU reads the same VA)",
                      (unsigned long long)gpu_view, (unsigned long long)view_size);
        return text;
    }
    const std::uint64_t cpu = gpu_va - gpu_view + cpu_view;
    std::uint8_t word[4] = {};
    rt::d3d12::copy_readable(word, cpu, 4);
    std::uint32_t w = 0;
    std::memcpy(&w, word, 4);
    void* section = nullptr;
    std::uint64_t offset = 0;
    const bool mapped = diag_xmem_backing(cpu & ~(kPage - 1), section, offset);
    std::snprintf(text + at, sizeof(text) - at, "; CPU alias 0x%llx = %s%p + 0x%llx, header word 0 there 0x%08x (bit 24 %s)",
                  (unsigned long long)cpu, mapped ? "section " : "UNMAPPED ", section, (unsigned long long)offset, w,
                  (w >> 24 & 1) ? "set: dehydrated" : "clear");
    return text;
}

// A bvh/ pass's root UAV over slot 31's pages: XboxBvhBuilder rehydrates and copies BVHs in place there, and the game
// reads their headers on the CPU to pick what to rehydrate (gfx::Bvh_RehydrateDehydrated, crash A). Those pages are
// bound to the title's own memory from now on, imported (rt::d3d12::import_title_page), instead of a window copy the
// CPU never sees: the structure the header at `va` gives, else the 4 MiB a root view is taken to reach.
// BOOTYTRAP_BVH_COHERENT=0 keeps the copies.
void bind_view_pages_direct(const std::vector<std::pair<std::uint64_t, std::pair<void*, std::uint64_t>>>& todo);

void bvh_coherent_bind(void* pipeline, std::uint64_t va) {
    if (!sw::get(sw::BVH_COHERENT) || !va || !pipeline) return;
    if (bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(pipeline)).rfind("bvh/", 0) != 0) return;
    constexpr std::uint64_t kPage = 0x10000;
    std::vector<std::pair<std::uint64_t, std::pair<void*, std::uint64_t>>> todo;
    {
        std::lock_guard lock(g_gpu_pages_mutex);
        const auto first = g_gpu_view_pages.find(va & ~(kPage - 1));
        if (first == g_gpu_view_pages.end()) return;  // not slot 31's: slab memory or the arena, already shared
        // The whole streamed object: the run of slot-31 pages from the view on, contiguous in one section. The
        // header gives no total size (64 * (word 1 + 1) is where its level table sits, so binding that much left the
        // leaf pages as window copies: sp141-sp143, LeafRehydration read stale geometry indices)
        constexpr std::uint64_t kMaxBytes = 64ull << 20;
        for (std::uint64_t step = 0; step < kMaxBytes; step += kPage) {
            const auto it = g_gpu_view_pages.find(first->first + step);
            if (it == g_gpu_view_pages.end() || it->second.first != first->second.first ||
                it->second.second != first->second.second + step)
                break;
            if (!g_gpu_view_direct.count(it->first)) todo.push_back({it->first, it->second});
        }
    }
    bind_view_pages_direct(todo);
}

// Slot-31 pages bound to the title's own memory, imported, instead of window copies: (page VA, (section, offset)) each
void bind_view_pages_direct(const std::vector<std::pair<std::uint64_t, std::pair<void*, std::uint64_t>>>& todo) {
    if (todo.empty()) return;
    // Imported outside the lock: the import takes the section view, which takes g_gpu_pages_mutex
    std::vector<std::pair<std::uint64_t, std::uint64_t>> imported(todo.size());
    std::vector<bool> ok(todo.size());
    for (std::size_t i = 0; i < todo.size(); ++i)
        ok[i] = rt::d3d12::import_title_page(todo[i].second.first, todo[i].second.second, imported[i].first,
                                             imported[i].second);
    std::lock_guard lock(g_gpu_pages_mutex);
    std::size_t bound = 0;
    for (std::size_t i = 0; i < todo.size(); ++i) {
        if (!ok[i]) continue;
        const auto it = g_gpu_view_pages.find(todo[i].first);
        if (it == g_gpu_view_pages.end() || it->second != todo[i].second || g_gpu_view_direct.count(todo[i].first))
            continue;  // slot 31 changed it meanwhile
        void* const memory = reinterpret_cast<void*>(imported[i].first);
        g_gpu_view_imported[todo[i].second] = {memory, imported[i].second};
        g_gpu_view_events.push_back({todo[i].first, memory, imported[i].second, true});
        g_gpu_view_direct.insert(todo[i].first);
        ++bound;
    }
    static std::size_t next_report = 64;
    if (g_gpu_view_direct.size() >= next_report) {
        next_report *= 2;
        BT_INFO("d3d12_xs", "slot-31 pages bound to the title's own memory: %zu\n", g_gpu_view_direct.size());
    }
    (void)bound;
}

// A streamed texture the GPU detiler reads (title_textures.cpp gpu_detile_texture): its slot-31 pages in
// [va, va + size) bound to the title's own memory, so the window copies none of them into VRAM slots (sp468: those
// copies kept every streamed texture in VRAM twice, 30k slot pages, and the run hit the VRAM guard)
void gpu_view_bind_direct(std::uint64_t va, std::uint64_t size) {
    constexpr std::uint64_t kPage = 0x10000;
    std::vector<std::pair<std::uint64_t, std::pair<void*, std::uint64_t>>> todo;
    {
        std::lock_guard lock(g_gpu_pages_mutex);
        for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage) {
            const auto it = g_gpu_view_pages.find(page);
            if (it != g_gpu_view_pages.end() && !g_gpu_view_direct.count(page)) todo.push_back({page, it->second});
        }
    }
    bind_view_pages_direct(todo);
}

std::atomic<std::uint64_t> g_gpu_view_epoch{0};
// The page VAs slot 31 mapped or unmapped since the textures last looked (under g_gpu_pages_mutex): the refresh looks
// up again only the title textures over them.
std::vector<std::uint64_t> g_view_changed_for_textures;
// Pages DirectStorage wrote (rt::xmem::take_gpu_written), for the two that need them: the window's copies of GPU-view
// pages and the title textures read from them.
std::vector<rt::xmem::GpuPageEvent> g_written_for_window, g_written_for_textures;
void pull_written_locked() {
    if (!g_gpu_pages_listening || !g_gpu_pages.take_written) return;
    bootytrap::pool_writes::flush();  // the title's CPU writes to pool pages the GPU reads, as written pages
    const std::size_t first = g_written_for_window.size();
    g_gpu_pages.take_written(g_written_for_window);
    bvh_watch_written(g_written_for_window.data() + first, g_written_for_window.size() - first);
    g_written_for_textures.insert(g_written_for_textures.end(), g_written_for_window.begin() + std::ptrdiff_t(first),
                                  g_written_for_window.end());
}
// Device slot 74's page pools: the title maps the whole pool there for the CPU, and the GPU reads its pages through
// slot 31's view, so the window does not bind it (binding imports, and an import commits every page of the slice).
std::vector<std::pair<std::uint64_t, std::uint64_t>> g_gpu_unbound_ranges;  // begin, end

// Slot 31's pages that are pool pages in slabs (BOOTYTRAP_POOL_SLABS), bound directly: page VA -> the pool page's
// address at g_stream_pool_map, whose mapping count XMem keeps (its memory goes back when no view shows it)
std::unordered_map<std::uint64_t, std::uint64_t> g_gpu_view_pool;

// BOOTYTRAP_FILL_CHECK: the last slot 31 changes of each GPU page (test129: two pages of a texture array mapped to
// other textures' pool pages while the title's data for them sat in other frames), for gpu_page_history
struct MapNote {
    ULONGLONG ms = 0;
    char what = 0;               // 'm' mapped, 'u' unmapped, 'x' not resolved (kept the old mapping)
    std::uint64_t pool_page = 0;
    std::uint64_t dir_va = 0;
    void* section = nullptr;
    std::uint64_t offset = 0;
};
std::unordered_map<std::uint64_t, std::array<MapNote, 4>> g_map_history;  // under g_gpu_pages_mutex

void note_map(std::uint64_t va, char what, std::uint64_t pool_page, std::uint64_t dir_va, void* section,
              std::uint64_t offset) {
    static const bool check = sw::get(sw::FILL_CHECK);
    if (!check) return;
    auto& h = g_map_history[va];
    std::rotate(h.begin(), h.begin() + 3, h.end());
    h[0] = {rt::os::tick_ms(), what, pool_page, dir_va, section, offset};
}

// The page's last slot 31 changes, newest first, and what the pool directory gives its last pool page now
std::string gpu_page_history(std::uint64_t va) {
    std::lock_guard lock(g_gpu_pages_mutex);
    const auto it = g_map_history.find(va);
    if (it == g_map_history.end()) return "no slot 31 history";
    std::string out;
    const ULONGLONG now = rt::os::tick_ms();
    for (const MapNote& n : it->second) {
        if (!n.what) break;
        char one[200];
        std::snprintf(one, sizeof(one), "[%.1f s ago %s pool page %llu -> %p+0x%llx] ", double(now - n.ms) / 1000.0,
                      n.what == 'm' ? "mapped" : n.what == 'u' ? "unmapped" : "NOT RESOLVED",
                      (unsigned long long)n.pool_page, n.section, (unsigned long long)n.offset);
        out += one;
    }
    const MapNote& last = it->second[0];
    void* section = nullptr;
    std::uint64_t offset = 0;
    if (last.what == 'm' && g_gpu_pages.backing && g_gpu_pages.backing(last.dir_va, section, offset)) {
        char one[120];
        std::snprintf(one, sizeof(one), "; the directory gives that pool page %p+0x%llx now", section,
                      (unsigned long long)offset);
        out += one;
    }
    return out;
}

// BOOTYTRAP_FILL_CHECK: the first page of [va, va + size) slot 31 maps to a different backing than XMem's own record of
// the address (what a write through XMem's views reaches); 0 when they agree
std::uint64_t gpu_view_backing_differs(std::uint64_t va, std::size_t size) {
    constexpr std::uint64_t kPage = 0x10000;
    std::lock_guard lock(g_gpu_pages_mutex);
    if (!g_gpu_pages.backing) return 0;
    for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage) {
        void* gpu_section = nullptr;
        std::uint64_t gpu_offset = 0;
        if (const auto it = g_gpu_view_pages.find(page); it != g_gpu_view_pages.end()) {
            gpu_section = it->second.first;
            gpu_offset = it->second.second;
        } else if (const auto d = g_gpu_view_pool.find(page); d != g_gpu_view_pool.end()) {
            if (!g_gpu_pages.backing(d->second, gpu_section, gpu_offset)) continue;
        } else {
            continue;
        }
        void* section = nullptr;
        std::uint64_t offset = 0;
        if (!g_gpu_pages.backing(page, section, offset) || section != gpu_section || offset != gpu_offset) return page;
    }
    return 0;
}

bool gpu_view_mapped(std::uint64_t va, std::size_t size) {
    constexpr std::uint64_t kPage = 0x10000;
    std::lock_guard lock(g_gpu_pages_mutex);
    for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage)
        if (g_gpu_view_pages.count(page) || g_gpu_view_direct.count(page)) return true;
    return false;
}

// Whether slot 31 shows stream pool slab pages (bound directly) at every page of [va, va + size)
bool gpu_view_pool_backed(std::uint64_t va, std::uint64_t size) {
    constexpr std::uint64_t kPage = 0x10000;
    if (!size) return false;
    std::lock_guard lock(g_gpu_pages_mutex);
    if (g_gpu_view_pool.empty()) return false;
    for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage)
        if (!g_gpu_view_pool.count(page)) return false;
    return true;
}

void drop_pool_page(std::uint64_t va) {
    const auto it = g_gpu_view_pool.find(va);
    if (it == g_gpu_view_pool.end()) return;
    if (g_gpu_pages.pool_gpu_unmap) g_gpu_pages.pool_gpu_unmap(it->second);
    g_gpu_view_pool.erase(it);
}

// A pool page is the page the title maps at pool_va + index * 64 KiB (it maps the whole pool there at setup), so the
// GPU-only mapping shows that page's memory.
void map_gpu_pages(std::uint32_t batch_count, const GpuPageBatch* batches, std::uint64_t pool_va,
                   std::uint32_t pool_pages, std::uint32_t flags) {
    constexpr std::uint64_t kPage = 0x10000;
    std::lock_guard lock(g_gpu_pages_mutex);
    if (!g_gpu_pages_listening || !g_gpu_pages.backing || !batches) return;
    std::uint64_t mapped = 0, unmapped = 0, missing = 0;
    const std::size_t first_event = g_gpu_view_events.size();
    // The events that replace or remove a page that was mapped: only those can pull memory from under GPU work in
    // flight, so only they take the hazard (a page mapped where none was cannot be in use)
    std::vector<std::size_t> replacing;
    for (std::uint32_t b = 0; b < batch_count; ++b) {
        std::uint64_t va = batches[b].va;
        for (std::uint32_t r = 0; r < batches[b].range_count; ++r) {
            const GpuPageRange range = batches[b].ranges[r];
            // DEBUG: how often the range type decides what is mapped
            if (range.kind <= 1 && range.count > 1 && sw::get(sw::REPORTS)) {
                static std::atomic<std::uint64_t> seen[2]{};
                const std::uint64_t n = seen[range.kind].fetch_add(1, std::memory_order_relaxed) + 1;
                if ((n & (n - 1)) == 0)
                    BT_INFO("d3d12_xs", "queue slot 31: %llu %s ranges of more than one page so far (this one: pool page "
                            "%u x %u at VA 0x%llx)\n", (unsigned long long)n,
                            range.kind ? "constant-page" : "incrementing", range.pool_page, range.count,
                            (unsigned long long)va);
            }
            for (std::uint32_t i = 0; i < range.count; ++i, va += kPage) {
                const bool was_mapped = g_gpu_view_pages.count(va) || g_gpu_view_direct.count(va);
                if (range.kind == 2) {
                    if (was_mapped) replacing.push_back(g_gpu_view_events.size());
                    // a page bound to the title's own memory (bvh_coherent) is unbound as a slab page is
                    g_gpu_view_events.push_back({va, nullptr, 0, g_gpu_view_direct.erase(va) != 0});
                    g_view_changed_for_textures.push_back(va);
                    g_gpu_view_pages.erase(va);
                    note_map(va, 'u', 0, 0, nullptr, 0);
                    drop_pool_page(va);
                    bootytrap::pool_access::note(false, va, false);  // DEBUG: BOOTYTRAP_POOL_ACCESS
                    bootytrap::pool_writes::note(false, va, false);
                    ++unmapped;
                    continue;
                }
                void* section = nullptr;
                std::uint64_t offset = 0;
                // D3D12XBOX_PAGE_MAPPING_RANGE_TYPE: 0 incrementing pool pages, 1 the same pool page for
                // every destination page, 2 null pages (above), 3 a range to skip. Type 1 was taken as incrementing
                // before: a constant range longer than a page mapped the pool pages after its own (other data)
                const std::uint64_t page = std::uint64_t(range.pool_page) + (range.kind == 0 ? i : 0);
                const std::uint64_t dir_va = pool_va + page * kPage;
                bool slab = false;
                if ((range.kind != 0 && range.kind != 1) || page >= pool_pages ||
                    !(g_gpu_pages.pool_gpu_map ? g_gpu_pages.pool_gpu_map(dir_va, va, section, offset, slab)
                                               : g_gpu_pages.backing(dir_va, section, offset))) {
                    ++missing;
                    note_map(va, 'x', page, dir_va, nullptr, 0);
                    continue;
                }
                note_map(va, 'm', page, dir_va, section, offset);
                drop_pool_page(va);  // what slot 31 showed there before
                if (was_mapped) replacing.push_back(g_gpu_view_events.size());
                if (slab) {  // the title's own memory: bound where slot 31 maps it
                    g_gpu_view_pool[va] = dir_va;
                    g_gpu_view_events.push_back({va, section, offset, true});
                    g_gpu_view_direct.insert(va);
                } else if (const auto d = g_gpu_view_imported.find({section, offset}); d != g_gpu_view_imported.end()) {
                    g_gpu_view_events.push_back({va, d->second.first, d->second.second, true});
                    g_gpu_view_direct.insert(va);
                } else {
                    if (g_gpu_view_direct.erase(va)) g_gpu_view_events.push_back({va, nullptr, 0, true});
                    g_gpu_view_events.push_back({va, section, offset});
                }
                g_view_changed_for_textures.push_back(va);
                g_gpu_view_pages[va] = {section, offset};
                bootytrap::pool_access::note(false, va, true);  // DEBUG: BOOTYTRAP_POOL_ACCESS
                bootytrap::pool_writes::note(false, va, true);
                ++mapped;
            }
        }
    }
    if (sw::get(sw::PAGE_HAZARD) && !(flags & 1)) {  // D3D12XBOX_PAGE_MAPPING_FLAG_NO_HAZARD
        // A replaced page's events run to the next one recorded (an unbind event can precede its bind)
        static const bool all = sw::get(sw::PAGE_HAZARD_ALL);
        if (all)
            for (std::size_t i = first_event; i < g_gpu_view_events.size(); ++i) g_gpu_view_events[i].hazard = true;
        else
            for (std::size_t k = 0; k < replacing.size(); ++k) {
                const std::size_t end = k + 1 < replacing.size() ? replacing[k + 1] : g_gpu_view_events.size();
                for (std::size_t i = replacing[k]; i < end && g_gpu_view_events[i].va == g_gpu_view_events[replacing[k]].va; ++i)
                    g_gpu_view_events[i].hazard = true;
            }
    }
    if (mapped || unmapped) {
        g_gpu_view_epoch.fetch_add(1, std::memory_order_release);
        bootytrap::stats::remaps.hit();
    }
    static std::atomic<int> logged{0}, odd{0};
    if (missing ? odd.fetch_add(1, std::memory_order_relaxed) < 20 : logged.fetch_add(1, std::memory_order_relaxed) < 4)
        BT_INFO("d3d12_xs", "queue slot 31: %llu pages mapped, %llu unmapped, %llu not understood\n",
                         (unsigned long long)mapped, (unsigned long long)unmapped, (unsigned long long)missing);
}

// The page behind every 64 KiB of [va, va + size) in slot 31's view, {null, 0} where none is; false when none at all
// is. Streamed textures are partly resident: the title maps the pages of the small mips (first in the console's
// layout) and maps the large ones later, sampling what is there.
bool gpu_view_backings(std::uint64_t va, std::uint64_t size, std::vector<GpuBacking>& out) {
    constexpr std::uint64_t kPage = 0x10000;
    std::lock_guard lock(g_gpu_pages_mutex);
    out.clear();
    if (g_gpu_view_pages.empty()) return false;
    bool any = false;
    for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage) {
        const auto it = g_gpu_view_pages.find(page);
        out.push_back(it == g_gpu_view_pages.end() ? GpuBacking{nullptr, 0} : it->second);
        any |= it != g_gpu_view_pages.end();
    }
    return any;
}

void take_view_changes(std::vector<std::uint64_t>& out) {
    std::lock_guard lock(g_gpu_pages_mutex);
    out.swap(g_view_changed_for_textures);
    g_view_changed_for_textures.clear();
}

// The pages DirectStorage wrote since the last call.
void take_streamed_writes(std::vector<rt::xmem::GpuPageEvent>& out) {
    std::lock_guard lock(g_gpu_pages_mutex);
    pull_written_locked();
    out.insert(out.end(), g_written_for_textures.begin(), g_written_for_textures.end());
    g_written_for_textures.clear();
}

// [va, va + size) read out of the pages `backings` names, through XMem's section views: the bytes a texture in the
// GPU-only view has, which no CPU address shows.
bool read_gpu_view(std::uint64_t va, std::uint64_t size, const std::vector<GpuBacking>& backings,
                   std::vector<std::uint8_t>& out) {
    constexpr std::uint64_t kPage = 0x10000;
    out.resize(std::size_t(size));
    std::map<void*, const std::uint8_t*> views;
    std::uint64_t done = 0, at = va % kPage;
    for (std::size_t i = 0; done < size; ++i, at = 0) {
        if (i >= backings.size()) return false;
        const std::uint64_t n = std::min(kPage - at, size - done);
        if (!backings[i].first) {  // not resident: zeros
            std::memset(out.data() + done, 0, std::size_t(n));
            done += n;
            continue;
        }
        auto [it, fresh] = views.try_emplace(backings[i].first, nullptr);
        if (fresh) {
            std::uint64_t section_size = 0;
            it->second = static_cast<const std::uint8_t*>(rt::d3d12_xs::gpu_section_view(backings[i].first, section_size));
        }
        if (!it->second) return false;
        std::memcpy(out.data() + done, it->second + backings[i].second + at, std::size_t(n));
        done += n;
    }
    return true;
}
}  // namespace xsd

std::string bvh_probe_describe(std::uint64_t gpu_va) { return describe_bvh_page(gpu_va); }
bool bvh_probe_backing(std::uint64_t gpu_va, void*& section, std::uint64_t& offset) {
    return diag_gpu_view_backing(gpu_va & ~std::uint64_t(0xFFFF), section, offset);
}
}  // namespace rt::d3d12_xs
