// The console command list probe: find-VA, modes and records, depth twins, the forwarding switch, slot thunks.
#include "os/vm.h"
#include "d3d12/xs/proxy.h"
#include "diag/submit_timeline.h"
#include "memory/descriptor_read.h"
#include "memory/readable.h"
#include "os/process.h"
#include "os/text.h"

#include <algorithm>
#include <iterator>
#include <set>

namespace rt::d3d12_xs {
namespace xsd {
namespace list_probe {
constexpr unsigned kSlots = 512;
constexpr DWORD kStopExitCode = 0x4C495354;

// The descriptors copied for a table `parameter` of `root` binds: what its ranges reach, and at least
// kMinTableDescriptors. A console shader reads its table at offsets compiled into it, past what the root signature
// declares (the UI and blit shaders read 4-6 descriptors from a table whose signature holds one CBV), and the arena is
// a mirror of the title's heap, so copying past a table's end is never wrong.
constexpr std::uint32_t kMinTableDescriptors = 64;
// BOOTYTRAP_TABLE_EXTENTS_EXACT: a bound table starts at its root signature's reach and the draws that use it raise it
// to what the bound pipeline's shaders read (table_reach); the 64 floor only where those reads are not known. The
// floor copied stale heap slots past the table, which decoded as buffers at junk addresses (sp399-sp404).
bool exact_tables() {
    static const bool on = sw::get(sw::TABLE_EXTENTS_EXACT);
    return on;
}

std::uint32_t table_count(ID3D12RootSignature* root, UINT parameter) {
    const std::uint32_t reach = d3d12::root_table_descriptors(root, parameter);
    return exact_tables() ? std::max<std::uint32_t>(reach, 1) : std::max(reach, kMinTableDescriptors);
}

// With exact tables: a table a draw reads where the pipeline's reads are unknown gets the floor, logged once per
// (pipeline, user SGPR)
void table_fallback(Probe* self, Probe::Table& t, unsigned sgpr, const char* why) {
    t.count = std::max(t.count, kMinTableDescriptors);
    static auto& fallbacks = bootytrap::stats::named("tables.extent_fallbacks");
    fallbacks.fetch_add(1, std::memory_order_relaxed);
    static std::mutex mutex;
    static std::set<std::pair<void*, unsigned>> told;
    {
        std::lock_guard lock(mutex);
        if (told.size() >= 64 || !told.insert({self->pipeline, sgpr}).second) return;
    }
    BT_INFO("console list", "table through s%u copied at the %u-descriptor floor (%s): %s\n", sgpr,
            kMinTableDescriptors, why,
            bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline)).substr(0, 120).c_str());
}

// DEBUG (BOOTYTRAP_TABLE_EXTENTS_CHECK=<name parts>): at every draw of a pipeline whose name holds one of the parts,
// the title buffers between a table's exact size and the 64 floor: what the floor copied that the exact size skips
void check_table_extent(Probe* self, const Probe::Table& t, unsigned sgpr, std::uint32_t need, std::int32_t bytes) {
    static const std::vector<std::string> parts = [] {
        std::vector<std::string> out;
        const std::string& v = sw::get(sw::TABLE_EXTENTS_CHECK);
        for (std::size_t at = 0; at < v.size();) {
            const std::size_t end = std::min(v.find('|', at), v.size());
            if (end > at) out.push_back(v.substr(at, end - at));
            at = end + 1;
        }
        return out;
    }();
    if (parts.empty() || !t.va) return;
    const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
    if (std::none_of(parts.begin(), parts.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; }))
        return;
    static std::atomic<std::uint64_t> lines{0};
    if (lines.load(std::memory_order_relaxed) >= 20000) return;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> extra;
    d3d12::table_buffers(t.va, need, kMinTableDescriptors - need, extra);
    std::string found;
    unsigned real = 0;
    for (const auto& [base, size] : extra) {
        if (!rt::memory::title_extent(base, std::max<std::uint64_t>(size, 1))) continue;
        if (++real <= 8) {
            char one[64];
            std::snprintf(one, sizeof one, " 0x%llx+0x%llx", (unsigned long long)base, (unsigned long long)size);
            found += one;
        }
    }
    lines.fetch_add(1, std::memory_order_relaxed);
    BT_INFO("table extents", "table 0x%x through s%u read to %d bytes (%u descriptors); %u title buffers before the "
            "floor:%s; %s\n", t.va, sgpr, bytes, need, real, found.c_str(), name.substr(0, 140).c_str());
}

// A root view carries no size: `cap` bytes from its VA (d3d12::sync_title_capped)
void sync_root_view_now(Probe* self, const char* kind, std::uint64_t va, std::uint64_t cap) {
    if (!d3d12::title_sync_now()) return;
    static const bool clip = sw::get(sw::ROOT_VIEW_CLIP);
    if (!clip) {
        d3d12::set_sync_reason(kind, bootytrap::gpu_markers::pipeline_name(
                                         reinterpret_cast<std::uintptr_t>(self->pipeline)).substr(0, 120).c_str());
        d3d12::sync_title_mirror(va, cap);
        return;
    }
    const std::string who =
        bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline)).substr(0, 120);
    d3d12::sync_title_capped(va, cap, kind, who.c_str());
}

// BOOTYTRAP_ROOT_VIEW_DEFER: a root view is synced at the next draw or dispatch, and only when the root signature
// bound then declares its parameter a root view; the title leaves stale values in root slots no shader reads
// (sp399: floats such as 0xbf800000 synced as 4 MiB buffers at every set)
bool defer_root_views() {
    static const bool on = sw::get(sw::ROOT_VIEW_DEFER);
    return on;
}

void sync_root_view(Probe* self, Probe::Bound& bound, UINT parameter, const char* kind, std::uint64_t va,
                    std::uint32_t cap) {
    if (!defer_root_views() || parameter >= 64) {
        sync_root_view_now(self, kind, va, cap);
        return;
    }
    bound.views_pending |= std::uint64_t(1) << parameter;
    bound.view[parameter] = va;
    bound.view_cap[parameter] = cap;
    bound.view_kind[parameter] = kind;
}

void sync_pending_views(Probe* self, Probe::Bound& bound, ID3D12RootSignature* root) {
    if (!bound.views_pending) return;
    static auto& synced = bootytrap::stats::named("root_views.synced");
    static auto& undeclared = bootytrap::stats::named("root_views.undeclared");
    static auto& unread = bootytrap::stats::named("root_views.unread");
    // The user SGPRs the bound pipeline reads: a root view in none of them is not read by this draw (sp517: views of
    // stale root slots copied Wine's own memory at 0x10000-0x120000, ~175 MB/s)
    const bool compute = &bound == &self->compute_bound;
    std::uint32_t reads = ~0u;
    if (self->pipeline && !d3d12::pipeline_user_sgprs_read(self->pipeline, reads)) reads = ~0u;
    for (std::uint64_t m = bound.views_pending; m; m &= m - 1) {
        const unsigned p = unsigned(std::countr_zero(m));
        if (!d3d12::root_view_parameter(root, p)) {
            undeclared.fetch_add(1, std::memory_order_relaxed);
            continue;  // stays pending: a later root signature may declare it
        }
        if (const std::uint32_t sgpr = d3d12::root_parameter_user_sgpr(root, p, compute);
            sgpr < 31 && !(reads & (3u << sgpr))) {
            unread.fetch_add(1, std::memory_order_relaxed);
            continue;  // stays pending: a later pipeline may read it
        }
        bound.views_pending &= ~(std::uint64_t(1) << p);
        synced.fetch_add(1, std::memory_order_relaxed);
        sync_root_view_now(self, bound.view_kind[p], bound.view[p], bound.view_cap[p]);
    }
}

// DEBUG (BOOTYTRAP_FIND_VA=<hex>): draws and dispatches whose bound tables hold a buffer descriptor covering that
// address, or whose root views start at most 64 KiB below it: the pipeline, list, table and slot, the first 64
// different (pipeline, place) pairs. Hunts the GPU writer of the sky constants' NaNs (sp304: no CPU write).
std::uint64_t find_va_target() { return sw::get(sw::FIND_VA); }

void find_va_report(Probe* self, const std::string& where) {
    static std::mutex mutex;
    static std::unordered_set<std::string> told;
    const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
    {
        std::lock_guard lock(mutex);
        const std::string key = name + where.substr(0, where.find(" 0x"));
        if (told.size() >= 256 || !told.insert(key).second) return;
    }
    BT_INFO("find va", "L%u %s: %s\n", self->id, where.c_str(), name.substr(0, 160).c_str());
}

void find_va_root_view(Probe* self, const char* kind, std::uint64_t param, std::uint64_t view) {
    const std::uint64_t target = find_va_target();
    if (!target || view > target || target - view >= 0x10000) return;
    char where[96];
    std::snprintf(where, sizeof(where), "root %s [%llu] = 0x%llx (+0x%llx)", kind, (unsigned long long)param,
                  (unsigned long long)view, (unsigned long long)(target - view));
    find_va_report(self, where);
}

void find_va_tables(Probe* self, const Probe::Bound& bound) {
    const std::uint64_t target = find_va_target();
    if (!target || !self->pipeline) return;
    std::vector<std::uint32_t> words;
    for (std::uint64_t m = bound.params; m; m &= m - 1) {
        const unsigned p = unsigned(std::countr_zero(m));
        const auto& t = self->tables[bound.table[p]];
        // Both views: the placed heap's title memory (what the GPU reads where the heap is bound to its slab pages)
        // and the arena copy (a heap not on a slab, copied per submit)
        const std::size_t n = std::size_t(t.count) * d3d12::descriptor_size / 4;
        words.assign(2 * n, 0);
        rt::memory::PlacedHeapRange heap;
        const rt::memory::ReadResult title =
            rt::memory::read_table(t.va, words.data(), n * 4, rt::memory::TableSide::truth, &heap);
        const bool arena =
            rt::memory::read_table(t.va, words.data() + n, n * 4, rt::memory::TableSide::gpu_now).complete;
        static std::atomic<int> checked{0};
        if (checked.fetch_add(1) < 6) {
            const auto title_words = std::count_if(words.begin(), words.begin() + n, [](std::uint32_t w) { return w; });
            const auto arena_words = std::count_if(words.begin() + n, words.end(), [](std::uint32_t w) { return w; });
            BT_INFO("find va", "self-check: L%u table [%u] 0x%x x%u: placed heap %s (heap 0x%llx), %lld nonzero title "
                    "words [%s], arena %s with %lld\n", self->id, p, t.va, t.count, heap.title ? "yes" : "no",
                    (unsigned long long)heap.va, (long long)title_words, rt::memory::source_name(title.source),
                    arena ? "read" : "not readable", (long long)arena_words);
        }
        for (std::size_t at = 0; at + 4 <= words.size(); at += 4) {
            const std::uint64_t base = words[at] | (std::uint64_t(words[at + 1] & 0xffff) << 32);
            const std::uint32_t stride = (words[at + 1] >> 16) & 0x3fff, records = words[at + 2];
            const std::uint64_t size = stride ? std::uint64_t(records) * stride : records;
            // A real V#: a range under 256 MiB, and DST_SEL/format bits that are not a float (UI constants of 1.0f
            // read as V#s with gigantic ranges, sp307)
            if (!base || !words[at + 3] || size > (256u << 20) || (words[at + 3] & 0xff800000u) == 0x3f800000u ||
                target < base || target - base >= size)
                continue;
            char where[128];
            std::snprintf(where, sizeof(where), "table [%u] (s%u) 0x%x +0x%zx%s: V# 0x%llx stride %u records %u dst_sel %08x",
                          p, bound.sgpr[p], t.va, (at % n) * 4, at >= n ? " (arena)" : " (title)", (unsigned long long)base, stride, records, words[at + 3]);
            find_va_report(self, where);
        }
        // T#s (sampled or storage images) whose memory holds the address: an image's first 64 MiB from its base
        for (std::size_t at = 0; at + 8 <= words.size(); at += 8) {
            bootytrap::gfx10::ImageWords tsharp{};
            std::copy(words.begin() + std::ptrdiff_t(at), words.begin() + std::ptrdiff_t(at) + 8, tsharp.begin());
            bootytrap::gfx10::Image image{};
            if (!bootytrap::gfx10::decode(tsharp, image) || !image.address || target < image.address ||
                target - image.address >= (64u << 20))
                continue;
            char where[160];
            std::snprintf(where, sizeof(where), "table [%u] (s%u) 0x%x +0x%zx%s: T# 0x%llx format %u %ux%u type %u",
                          p, bound.sgpr[p], t.va, (at % n) * 4, at >= n ? " (arena)" : " (title)",
                          (unsigned long long)image.address, image.format, image.width, image.height,
                          unsigned(image.type));
            find_va_report(self, where);
        }
    }
}

// BOOTYTRAP_FIND_VA: a render target bound by OMSetRenderTargets whose memory (its title VA) holds the address
void find_va_targets(Probe* self, UINT count, const std::uint64_t* handles, BOOL single) {
    const std::uint64_t target = find_va_target();
    if (!target || !handles) return;
    for (UINT i = 0; i < count; ++i) {
        const std::uint64_t h = single ? handles[0] + i * d3d12::descriptor_size : handles[i];
        ID3D12Resource* r = diag_target(h);
        if (!r) continue;
        const std::uint64_t va = r->GetGPUVirtualAddress();
        if (!va || target < va || target - va >= (64u << 20)) continue;
        const D3D12_RESOURCE_DESC d = r->GetDesc();
        char where[160];
        std::snprintf(where, sizeof(where), "RENDER TARGET %u = 0x%llx %llux%u format %d", i, (unsigned long long)va,
                      (unsigned long long)d.Width, d.Height, int(d.Format));
        find_va_report(self, where);
    }
}

// BOOTYTRAP_TABLE_BUFFERS_EXACT (with exact tables): the bound tables' buffer descriptors the submit decodes are the
// V#s the bound pipeline's buffer instructions load (the index's table_buffers), not every slot; the rest are textures,
// samplers or stale slots, whose bits decoded as buffers at junk addresses
bool exact_buffers() {
    static const bool on = exact_tables() && sw::get(sw::TABLE_BUFFERS_EXACT);
    return on;
}

void note_table_buffers(Probe* self, Probe::Bound& bound) {
    using Table = Probe::Table;
    if (!bound.params) return;
    std::shared_ptr<const d3d12::PipelineTableBuffers> buffers;
    bool looked = false;
    for (std::uint64_t m = bound.params; m; m &= m - 1) {
        const unsigned p = unsigned(std::countr_zero(m));
        Table& t = self->tables[bound.table[p]];
        if (t.scan == Table::kScanAll || t.scan_pipeline == self->pipeline) continue;
        t.scan_pipeline = self->pipeline;
        if (!looked) {
            buffers = d3d12::pipeline_table_buffers(self->pipeline);
            looked = true;
        }
        const std::uint32_t sgpr = bound.sgpr[p];
        if (!buffers || sgpr >= 32 || (buffers->all >> sgpr) & 1) {
            t.scan = Table::kScanAll;
            t.offsets.clear();
            continue;
        }
        t.scan = Table::kScanOffsets;
        const auto& add = buffers->offsets[sgpr];
        if (add.empty()) continue;
        std::vector<std::uint32_t> merged;
        merged.reserve(t.offsets.size() + add.size());
        std::set_union(t.offsets.begin(), t.offsets.end(), add.begin(), add.end(), std::back_inserter(merged));
        t.offsets.swap(merged);
    }
}

// At a draw or dispatch: each bound table is copied at least as far as the bound pipeline's shaders read it at fixed
// offsets (the index's table_extents), for a shader reading past kMinTableDescriptors. Raised only: draws this list
// does not see (forwarded slots) may read the same table, so the fallback stays the floor.
void table_reach(Probe* self, Probe::Bound& bound, bool report = true) {
    sync_pending_views(self, bound, &bound == &self->compute_bound ? self->compute_root : self->graphics_root);
    if (!self->pipeline) return;
    find_va_tables(self, bound);
    std::array<std::int32_t, 32> extents{};
    if (!d3d12::pipeline_table_extents(self->pipeline, extents)) {
        if (exact_tables())
            for (std::uint64_t m = bound.params; m; m &= m - 1) {
                const unsigned p = unsigned(std::countr_zero(m));
                table_fallback(self, self->tables[bound.table[p]], bound.sgpr[p], "no extents for the pipeline");
            }
        return;
    }
    if (report) {   // DEBUG: a table the pipeline reads through a user SGPR no bound table fills (sp72: s6 never written, the
        // shader indexed a table at address 0 and the GPU faulted). Once per pipeline.
        const bool compute = &bound == &self->compute_bound;
        // The SGPR after the root arguments is the resource heap pointer and the next the sampler heap's (heap_pointer):
        // filled once the list set that heap, so only a read of one before its SetDescriptorHeaps is a gap.
        const unsigned base = compute ? 4 : 8;
        const std::uint32_t heap_sgpr =
            d3d12::root_heap_user_sgpr(compute ? self->compute_root : self->graphics_root, compute);
        for (unsigned r = base; r < extents.size(); ++r) {
            if (!extents[r]) continue;
            const bool resource = r == heap_sgpr, sampler = heap_sgpr != ~0u && r == heap_sgpr + 1;
            bool filled = (resource && self->resource_heap) || (sampler && self->sampler_heap);
            for (std::uint64_t m = bound.params; m && !filled; m &= m - 1)
                filled = bound.sgpr[std::countr_zero(m)] == r;
            if (filled) continue;
            static std::mutex mutex;
            static std::unordered_set<void*> told;
            {
                std::lock_guard lock(mutex);
                if (!told.insert(self->pipeline).second) break;
            }
            const auto name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
            const auto root = d3d12::root_signature_summary(
                compute ? self->compute_root : self->graphics_root, compute);
            char detail[256];
            std::snprintf(detail, sizeof(detail),
                          resource ? ") reads the heap pointer s%u (%d bytes), but list %u set no resource heap since "
                                     "its Reset; parameters set 0x%llx; "
                          : sampler ? ") reads the sampler heap pointer s%u (%d bytes), but list %u set no sampler heap "
                                      "since its Reset; parameters set 0x%llx; "
                               : ") reads through s%u (%d bytes), which no explicit root table fills (list %u); "
                                 "parameters set 0x%llx; ",
                          r, extents[r], self->id, static_cast<unsigned long long>(bound.set));
            const std::string kind = compute ? "compute" : "graphics";
            bootytrap::log::once("console list", "table reach " + kind + " " + name + " s" + std::to_string(r),
                                 kind + " pipeline (" + name + detail + "root signature " + root, true);
            break;
        }
    }
    if (!bound.params) return;
    for (std::uint64_t m = bound.params; m; m &= m - 1) {
        const unsigned p = unsigned(std::countr_zero(m));
        const std::uint32_t sgpr = bound.sgpr[p];
        if (exact_tables() && sgpr < extents.size() && extents[sgpr] == bootytrap::ShaderEntry::kTableDynamic) {
            table_fallback(self, self->tables[bound.table[p]], sgpr, "read at offsets known only at run time");
            continue;
        }
        if (sgpr >= extents.size() || extents[sgpr] <= 0) continue;
        const std::uint32_t need = (std::uint32_t(extents[sgpr]) + d3d12::descriptor_size - 1) / d3d12::descriptor_size;
        auto& t = self->tables[bound.table[p]];
        t.count = std::max(t.count, need);
        if (exact_tables() && need < kMinTableDescriptors) check_table_extent(self, t, sgpr, need, extents[sgpr]);
    }
    // the offsets serve only the submit's buffer scan, which TITLE_SYNC=auto skips between checks (an unreached table
    // is scanned whole on a check, so leaving them out stays on the safe side)
    if (exact_buffers() && d3d12::title_sync_now()) note_table_buffers(self, bound);
}

// DEBUG (BOOTYTRAP_CAPTURE_DISPATCH, see VulkanQueue::capture_dispatch): the first time a dispatch of each captured
// pipeline prefix is recorded, the game code on the recording thread's stack (words in the executable's text range,
// nearest first). The pass that dispatched it is a caller of the shared Dispatch helper the call site names
// (FUN_1402951a0).
void trace_captured_dispatch(Probe* self) {
    static const std::vector<std::string> prefixes = [] {
        std::vector<std::string> out;
        const std::string& all = sw::get(sw::CAPTURE_DISPATCH);
        for (std::size_t at = 0; at <= all.size();) {
            const std::size_t end = std::min(all.find(',', at), all.size());
            std::string one = all.substr(at, end - at);
            at = end + 1;
            one = one.substr(0, one.find('@'));
            if (!one.empty()) out.push_back(std::move(one));
        }
        return out;
    }();
    static std::atomic<std::uint32_t> done{0};  // a bit per prefix
    if (prefixes.empty() || !self->pipeline) return;
    const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
    for (std::size_t k = 0; k < prefixes.size() && k < 32; ++k) {
        if (done.load(std::memory_order_relaxed) & (1u << k)) continue;
        if (name.rfind(prefixes[k], 0) != 0) continue;
        if (done.fetch_or(1u << k) & (1u << k)) return;
        volatile std::uint64_t marker = 0;
        const auto* sp = reinterpret_cast<const std::uint64_t*>(const_cast<std::uint64_t*>(&marker));
        std::string frames;
        for (int i = 0, found = 0; i < 2048 && found < 16; ++i) {
            const std::uint64_t w = sp[i];
            if (w < 0x140001000ull || w >= 0x146000000ull) continue;
            char one[24];
            std::snprintf(one, sizeof(one), " 0x%llx", (unsigned long long)w);
            frames += one;
            ++found;
        }
        BT_WARN("capture", "dispatch of %s recorded on list %u; game code on the stack:%s\n", prefixes[k].c_str(),
                self->id, frames.c_str());
        return;
    }
}

void bind_table(Probe* self, Probe::Bound& bound, ID3D12RootSignature* root, UINT parameter, std::uint32_t va,
                bool compute) {
    self->tables.push_back({va, table_count(root, parameter)});
    if (parameter >= 64) return;
    bound.params |= std::uint64_t(1) << parameter;
    bound.set |= std::uint64_t(1) << parameter;
    bound.table[parameter] = std::uint32_t(self->tables.size() - 1);
    bound.sgpr[parameter] = d3d12::root_table_user_sgpr(root, parameter, compute);
}

static_assert(offsetof(Probe, title_fields) == 0x10 && sizeof(Probe) >= 0x1000, "the title's fields come first");

Mode mode() {
    static const Mode m = [] {
        const char* value = sw::get(sw::LIST_PROBE).c_str();
        if (rt::os::iequals(value, "stop")) return Mode::stop;
        if (rt::os::iequals(value, "off")) return Mode::off;
        if (rt::os::iequals(value, "log")) return Mode::log;
        return Mode::on;
    }();
    return m;
}

std::atomic<std::uint64_t> g_hits[kSlots];
thread_local const void* t_caller = nullptr;  // the title's call site of the slot being forwarded (label trace)
std::atomic<std::uint64_t> g_total{0};
std::atomic<unsigned> g_next_id{0};

void** get_vtable();

bool is_probe(const void* object) {
    return object && *reinterpret_cast<void* const*>(object) == reinterpret_cast<void*>(get_vtable());
}

// "base+0xRVA" for an address inside a mapped image (the loader maps each image as one allocation), else the address.
void format_caller(const void* address, char* out, std::size_t size) {
    const auto region = address ? rt::os::vm::query(address) : std::nullopt;
    if (region && region->allocation_base) {
        std::snprintf(out, size, "0x%llx+0x%llx", static_cast<unsigned long long>(region->allocation_base),
                      static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(address) -
                                                      region->allocation_base));
    } else {
        std::snprintf(out, size, "%p", address);
    }
}

void print_summary(const char* when) {
    std::string line;
    char item[40];
    for (unsigned s = 0; s < kSlots; ++s) {
        const std::uint64_t n = g_hits[s].load(std::memory_order_relaxed);
        if (!n) continue;
        std::snprintf(item, sizeof(item), " %u:%llu", s, static_cast<unsigned long long>(n));
        line += item;
    }
    BT_INFO("list-probe", "summary (%s, %llu calls, %u lists): slot:count%s", when,
                 static_cast<unsigned long long>(g_total.load(std::memory_order_relaxed)),
                 g_next_id.load(std::memory_order_relaxed), line.c_str());
    std::fflush(stderr);
}

bool should_log(std::uint64_t n) {
    if (n <= 4) return true;
    while (n % 10 == 0) n /= 10;
    return n == 1;
}

// BOOTYTRAP_LIST_TRACE=<first>,<count>: every list call whose global sequence number is in that window is logged,
// so whole frames can be read in order.
bool in_trace_window(std::uint64_t total) {
    static const std::pair<std::uint64_t, std::uint64_t> window = [] {
        std::uint64_t first = 0, count = 0;
        std::sscanf(sw::get(sw::LIST_TRACE).c_str(), "%llu,%llu", reinterpret_cast<unsigned long long*>(&first),
                    reinterpret_cast<unsigned long long*>(&count));
        return std::pair{first, count};
    }();
    return window.second && total >= window.first && total < window.first + window.second;
}

void record(unsigned slot, const Probe* self, const std::uint64_t (&a)[8], const void* caller) {
    // The default (on): no per-call bookkeeping on the title's recording threads, unless a trace window is set
    static const bool quiet = mode() == Mode::on && sw::get(sw::LIST_TRACE).empty();
    if (quiet) return;
    const std::uint64_t n = g_hits[slot].fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint64_t total = g_total.fetch_add(1, std::memory_order_relaxed) + 1;
    if (in_trace_window(total)) {
        char where[48];
        format_caller(caller, where, sizeof(where));
        BT_INFO("list-trace",
                     "#%llu list %u slot %u from %s args 0x%llx 0x%llx 0x%llx | 0x%llx 0x%llx 0x%llx "
                     "0x%llx 0x%llx",
                     static_cast<unsigned long long>(total), is_probe(self) ? self->id : ~0u, slot, where,
                     static_cast<unsigned long long>(a[0]), static_cast<unsigned long long>(a[1]),
                     static_cast<unsigned long long>(a[2]), static_cast<unsigned long long>(a[3]),
                     static_cast<unsigned long long>(a[4]), static_cast<unsigned long long>(a[5]),
                     static_cast<unsigned long long>(a[6]), static_cast<unsigned long long>(a[7]));
    } else if (should_log(n)) {
        char where[48];
        format_caller(caller, where, sizeof(where));
        BT_INFO("list-probe", "list %u slot %u (+0x%x) call %llu from %s args 0x%llx 0x%llx 0x%llx "
                     "| stack 0x%llx 0x%llx 0x%llx 0x%llx 0x%llx\n",
                     is_probe(self) ? self->id : ~0u, slot, slot * 8u, static_cast<unsigned long long>(n), where,
                     static_cast<unsigned long long>(a[0]), static_cast<unsigned long long>(a[1]),
                     static_cast<unsigned long long>(a[2]), static_cast<unsigned long long>(a[3]),
                     static_cast<unsigned long long>(a[4]), static_cast<unsigned long long>(a[5]),
                     static_cast<unsigned long long>(a[6]), static_cast<unsigned long long>(a[7]));
    }
    // Every 10 s (it was every 4096 calls: about every 2 ms in game, each flushing stderr from a recording thread)
    if (total % 4096 == 0) {
        static std::atomic<std::int64_t> last{0};
        const std::int64_t now = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count();
        std::int64_t seen = last.load(std::memory_order_relaxed);
        if (now - seen >= 10'000 && last.compare_exchange_strong(seen, now, std::memory_order_relaxed))
            print_summary("periodic");
    }
    if (n == 1 && slot > 2 && mode() == Mode::stop) {
        print_summary("stop at a new slot");
        rt::os::terminate_process(kStopExitCode);
    }
}

ID3D12Resource* resource(std::uint64_t object) { return reinterpret_cast<ID3D12Resource*>(unwrap_object(object)); }

// BOOTYTRAP_STOP_AT=bvh: the run ends before the first list that binds a bvh/ pipeline is submitted, with a package
// (<capture>\stop\). The BVH builds start where the loading screen hands over to gameplay, and they are what hangs the
// GPU today (sp111-sp124): runs stopped here cover boot to the end of loading, the same span each time, without a
// GPU reset
bool stop_at_bvh() {
    static const bool on = sw::get(sw::STOP_AT) == "bvh";
    return on;
}

// A buffer range a copy or an indirect command reads or writes: brought up to date and bound like a root view's
void sync_buffer(ID3D12Resource* r, std::uint64_t offset, std::uint64_t size) {
    if (!r) return;
    const D3D12_RESOURCE_DESC desc = r->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || offset >= desc.Width) return;
    d3d12::sync_title_mirror(r->GetGPUVirtualAddress() + offset, std::min(size, desc.Width - offset));
}

D3D12_TEXTURE_COPY_LOCATION unwrap_location(const D3D12_TEXTURE_COPY_LOCATION& in) {
    D3D12_TEXTURE_COPY_LOCATION out = in;
    out.pResource = resource(reinterpret_cast<std::uint64_t>(in.pResource));
    if (out.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
        const auto& f = out.PlacedFootprint;
        sync_buffer(out.pResource, f.Offset, std::uint64_t(f.Footprint.RowPitch) * f.Footprint.Height * f.Footprint.Depth);
    }
    return out;
}

// Both copy-texture slots: PC 16 (dst, x, y, z, src, box) and console 85, the same with flags after
void copy_texture_region(ID3D12GraphicsCommandList* l, std::uint64_t dst, std::uint64_t x, std::uint64_t y,
                         std::uint64_t z, std::uint64_t src, std::uint64_t box) {
    if (!dst || !src) return;
    const D3D12_TEXTURE_COPY_LOCATION d = unwrap_location(*reinterpret_cast<const D3D12_TEXTURE_COPY_LOCATION*>(dst));
    const D3D12_TEXTURE_COPY_LOCATION s = unwrap_location(*reinterpret_cast<const D3D12_TEXTURE_COPY_LOCATION*>(src));
    l->CopyTextureRegion(&d, UINT(x), UINT(y), UINT(z), &s, reinterpret_cast<const D3D12_BOX*>(box));
}

void copy_resource(ID3D12GraphicsCommandList* l, std::uint64_t dst, std::uint64_t src) {
    ID3D12Resource* d = resource(dst);
    ID3D12Resource* s = resource(src);
    sync_buffer(s, 0, ~std::uint64_t(0));
    sync_buffer(d, 0, ~std::uint64_t(0));
    l->CopyResource(d, s);
}

void full_barrier(ID3D12GraphicsCommandList* l) {
    D3D12_RESOURCE_BARRIER full{};
    full.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
    l->ResourceBarrier(1, &full);
}

// ---- Precise barriers ----
// A title barrier becomes one global barrier with the title's own scopes: every write the "before" side names is
// made visible to the accesses the "after" side names, and only those stages wait. Memory only, as the full barrier
// was (images keep the layouts they have). What cannot be narrowed safely stays a full barrier: split barriers,
// unknown kinds or states, and console syncs that wait on nothing (cache maintenance ordered by an earlier wait).
// The ray-tracing sync bits pass through, and the replay widens them to every stage (our BVH builds are compute
// dispatches, not the AS-build stage). Only with BOOTYTRAP_BARRIERS_PRECISE=1: it measured no faster (bar1/bar0).
struct Scope {
    std::uint32_t sync = 0;
    std::uint32_t access = 0;
    bool common = false;  // D3D12_BARRIER_ACCESS_COMMON (0): any access
    void add(std::uint32_t s, std::uint32_t a) {
        if (s == D3D12_BARRIER_SYNC_NONE) return;
        sync |= s;
        if (a == D3D12_BARRIER_ACCESS_COMMON) common = true;
        else if (!(a & D3D12_BARRIER_ACCESS_NO_ACCESS)) access |= a;
    }
    std::uint32_t final_access() const {
        if (common) return D3D12_BARRIER_ACCESS_COMMON;
        return access ? access : std::uint32_t(D3D12_BARRIER_ACCESS_NO_ACCESS);
    }
};

bool barriers_full() {
    static const bool on = !sw::get(sw::BARRIERS_PRECISE);
    return on;
}

ID3D12GraphicsCommandList7* list7(Probe* self) {
    if (!self->real7 && self->real &&
        SUCCEEDED(self->real->QueryInterface(__uuidof(ID3D12GraphicsCommandList7),
                                             reinterpret_cast<void**>(&self->real7))))
        self->real7->Release();  // lives as long as `real`
    return self->real7;
}

// The first distinct (kind, input, result) combinations, to check what the title's barriers became
void note_barrier(const char* kind, std::uint64_t in, const Scope* before, const Scope* after) {
    static std::mutex mutex;
    static std::vector<std::pair<std::string, std::uint64_t>> seen;
    std::lock_guard lock(mutex);
    if (seen.size() >= 64) return;
    const auto key = std::make_pair(std::string(kind), in);
    if (std::find(seen.begin(), seen.end(), key) != seen.end()) return;
    seen.push_back(key);
    if (before && after)
        BT_INFO("d3d12_xs", "barrier %s 0x%llx: sync 0x%x -> 0x%x, access 0x%x -> 0x%x\n", kind,
                (unsigned long long)in, before->sync, after->sync, before->final_access(), after->final_access());
    else
        BT_INFO("d3d12_xs", "barrier %s 0x%llx: full\n", kind, (unsigned long long)in);
}

void emit_scoped(Probe* self, ID3D12GraphicsCommandList* l, const Scope& before, const Scope& after) {
    ID3D12GraphicsCommandList7* l7 = list7(self);
    if (!l7) return full_barrier(l);
    if (!before.sync && !after.sync) return;  // nothing waits and nothing is waited for
    D3D12_GLOBAL_BARRIER g{};
    g.SyncBefore = D3D12_BARRIER_SYNC(before.sync);
    g.SyncAfter = D3D12_BARRIER_SYNC(after.sync);
    g.AccessBefore = D3D12_BARRIER_ACCESS(before.sync ? before.final_access() : D3D12_BARRIER_ACCESS_NO_ACCESS);
    g.AccessAfter = D3D12_BARRIER_ACCESS(after.sync ? after.final_access() : D3D12_BARRIER_ACCESS_NO_ACCESS);
    D3D12_BARRIER_GROUP group{};
    group.Type = D3D12_BARRIER_TYPE_GLOBAL;
    group.NumBarriers = 1;
    group.pGlobalBarriers = &g;
    l7->Barrier(1, &group);
}

// The enhanced Barrier(groups, D3D12_BARRIER_GROUP*)
void title_barrier(Probe* self, ID3D12GraphicsCommandList* l, std::uint64_t count, std::uint64_t groups) {
    const auto* g = reinterpret_cast<const D3D12_BARRIER_GROUP*>(groups);
    Scope before, after;
    bool full = barriers_full() || !g;
    for (std::uint64_t i = 0; !full && i < count; ++i) {
        for (UINT32 b = 0; !full && b < g[i].NumBarriers; ++b) {
            std::uint32_t sb, sa, ab, aa;
            switch (g[i].Type) {
            case D3D12_BARRIER_TYPE_GLOBAL: {
                const auto& x = g[i].pGlobalBarriers[b];
                sb = x.SyncBefore, sa = x.SyncAfter, ab = x.AccessBefore, aa = x.AccessAfter;
                break;
            }
            case D3D12_BARRIER_TYPE_BUFFER: {
                const auto& x = g[i].pBufferBarriers[b];
                sb = x.SyncBefore, sa = x.SyncAfter, ab = x.AccessBefore, aa = x.AccessAfter;
                break;
            }
            case D3D12_BARRIER_TYPE_TEXTURE: {
                const auto& x = g[i].pTextureBarriers[b];
                sb = x.SyncBefore, sa = x.SyncAfter, ab = x.AccessBefore, aa = x.AccessAfter;
                break;
            }
            default: full = true; continue;
            }
            if ((sb | sa) & D3D12_BARRIER_SYNC_SPLIT) {
                full = true;
                continue;
            }
            before.add(sb, ab);
            after.add(sa, aa);
        }
    }
    if (full) {
        if (!barriers_full()) note_barrier("enhanced", count, nullptr, nullptr);
        return full_barrier(l);
    }
    note_barrier("enhanced", (std::uint64_t(before.sync) << 32) | after.sync, &before, &after);
    emit_scoped(self, l, before, after);
}

// A legacy D3D12_RESOURCE_STATES value as the stages and accesses it stands for; false for a state with no
// narrower meaning (common, present, ray tracing, unknown bits)
bool legacy_state_scope(std::uint32_t state, std::uint32_t& sync, std::uint32_t& access) {
    struct Bit {
        std::uint32_t state, sync, access;
    };
    static constexpr Bit bits[] = {
        {D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER,
         D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_VERTEX_SHADING,
         D3D12_BARRIER_ACCESS_VERTEX_BUFFER | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER},
        {D3D12_RESOURCE_STATE_INDEX_BUFFER, D3D12_BARRIER_SYNC_INDEX_INPUT, D3D12_BARRIER_ACCESS_INDEX_BUFFER},
        {D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_BARRIER_SYNC_RENDER_TARGET, D3D12_BARRIER_ACCESS_RENDER_TARGET},
        {D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
         D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
         D3D12_BARRIER_ACCESS_UNORDERED_ACCESS},
        {D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE},
        {D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_BARRIER_SYNC_DEPTH_STENCIL, D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ},
        {D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_BARRIER_SYNC_NON_PIXEL_SHADING,
         D3D12_BARRIER_ACCESS_SHADER_RESOURCE},
        {D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_BARRIER_SYNC_PIXEL_SHADING,
         D3D12_BARRIER_ACCESS_SHADER_RESOURCE},
        {D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
         D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT},
        {D3D12_RESOURCE_STATE_COPY_DEST, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_DEST},
        {D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_ACCESS_COPY_SOURCE},
        {D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_BARRIER_SYNC_RESOLVE, D3D12_BARRIER_ACCESS_RESOLVE_DEST},
        {D3D12_RESOURCE_STATE_RESOLVE_SOURCE, D3D12_BARRIER_SYNC_RESOLVE, D3D12_BARRIER_ACCESS_RESOLVE_SOURCE},
        {D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE, D3D12_BARRIER_SYNC_PIXEL_SHADING,
         D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE},
    };
    if (!state) return false;
    std::uint32_t known = 0;
    sync = access = 0;
    for (const Bit& bit : bits) {
        if (!(state & bit.state)) continue;
        known |= bit.state;
        sync |= bit.sync;
        access |= bit.access;
    }
    return known == state;
}

// The legacy ResourceBarrier(count, D3D12_RESOURCE_BARRIER*)
void title_resource_barrier(Probe* self, ID3D12GraphicsCommandList* l, std::uint64_t count, std::uint64_t barriers) {
    const auto* b = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(barriers);
    Scope before, after;
    bool full = barriers_full() || !b;
    std::uint64_t kinds = 0;
    for (std::uint64_t i = 0; !full && i < count; ++i) {
        kinds |= std::uint64_t(1) << (b[i].Type & 7);
        if (b[i].Flags) {
            full = true;  // split begin/end
        } else if (b[i].Type == D3D12_RESOURCE_BARRIER_TYPE_UAV) {
            const std::uint32_t s = D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW;
            before.add(s, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
            after.add(s, D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
        } else if (b[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) {
            const auto& t = b[i].Transition;
            std::uint32_t sb, ab, sa, aa;
            if (!legacy_state_scope(std::uint32_t(t.StateBefore), sb, ab) ||
                !legacy_state_scope(std::uint32_t(t.StateAfter), sa, aa)) {
                kinds |= std::uint64_t(t.StateBefore) << 8 | std::uint64_t(t.StateAfter) << 36;
                full = true;
                continue;
            }
            before.add(sb, ab);
            after.add(sa, aa);
        } else {
            full = true;  // aliasing
        }
    }
    if (full) {
        if (!barriers_full()) note_barrier("legacy", kinds, nullptr, nullptr);
        return full_barrier(l);
    }
    note_barrier("legacy", kinds, &before, &after);
    emit_scoped(self, l, before, after);
}

// SyncTopOfPipeX / SyncBottomOfPipeX(D3D12XBOX_SYNC_FLAGS, control flags, VA, size): the console's own waits between
// passes. The partial flushes wait for that kind of shader work, the colour and depth block flushes for render-target
// and depth writes, IDLE for everything; the cache flags only make memory visible. Without any wait flag the call is
// cache maintenance that relies on an earlier wait: a full barrier, as the replay has no separate cache operations.
void title_sync(Probe* self, ID3D12GraphicsCommandList* l, std::uint64_t flags) {
    constexpr std::uint32_t cs = 0x00100000, vs = 0x00200000, ps = 0x00400000, streamout = 0x00800000;
    constexpr std::uint32_t color = 0x00040000 | 0x08000000, depth = 0x00080000 | 0x10000000;
    constexpr std::uint32_t cpdma = 0x00020000, idle = 0x80000000u;
    const std::uint32_t f = std::uint32_t(flags);
    Scope before, after;
    if (!barriers_full() && !(f & (idle | streamout)) && (f & (cs | vs | ps | color | depth | cpdma))) {
        std::uint32_t s = 0;
        if (f & cs) s |= D3D12_BARRIER_SYNC_COMPUTE_SHADING;
        if (f & vs) s |= D3D12_BARRIER_SYNC_VERTEX_SHADING;
        if (f & ps) s |= D3D12_BARRIER_SYNC_PIXEL_SHADING;
        if (f & color) s |= D3D12_BARRIER_SYNC_RENDER_TARGET;
        if (f & depth) s |= D3D12_BARRIER_SYNC_DEPTH_STENCIL;
        if (f & cpdma) s |= D3D12_BARRIER_SYNC_COPY;
        before.add(s, D3D12_BARRIER_ACCESS_COMMON);
        after.add(D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_ACCESS_COMMON);
        note_barrier("sync", f, &before, &after);
        return emit_scoped(self, l, before, after);
    }
    if (!barriers_full()) note_barrier("sync", f, nullptr, nullptr);
    full_barrier(l);
}

// ---- Depth twins ----
// A depth texture's UAVs write colour twins of its planes (d3d12::depth_twin). The title's barriers move the plane
// in and out of UAV use: entering it copies the plane into its twin, leaving it copies the twin back. The copies sit
// between the full barrier the title's barrier became and one more.

bool uav_use(std::uint32_t layout, std::uint32_t access) {
    if (layout == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS || layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS ||
        layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS)
        return true;
    return access != D3D12_BARRIER_ACCESS_NO_ACCESS && (access & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
}

bool has_depth_twin(ID3D12Resource* r) { return r && (d3d12::depth_twin(r, 0) || d3d12::depth_twin(r, 1)); }

// Copies every subresource of `range` (NumMipLevels 0: IndexOrFirstMipLevel is one subresource index, or all)
// between the depth texture and its twins: into the twins when `into`, back otherwise. The number of copies.
unsigned copy_depth_twins(ID3D12GraphicsCommandList* l, ID3D12Resource* depth,
                          const D3D12_BARRIER_SUBRESOURCE_RANGE& range, bool into) {
    const D3D12_RESOURCE_DESC desc = depth->GetDesc();
    const UINT mips = desc.MipLevels, slices = desc.DepthOrArraySize;
    UINT mip = 0, mip_count = mips, slice = 0, slice_count = slices, plane = 0, plane_count = 2;
    if (!range.NumMipLevels) {
        if (range.IndexOrFirstMipLevel != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) {
            const UINT index = range.IndexOrFirstMipLevel;
            mip = index % mips;
            slice = index / mips % slices;
            plane = index / (mips * slices);
            mip_count = slice_count = plane_count = 1;
        }
    } else {
        mip = range.IndexOrFirstMipLevel;
        mip_count = range.NumMipLevels;
        slice = range.FirstArraySlice;
        slice_count = range.NumArraySlices;
        plane = range.FirstPlane;
        plane_count = range.NumPlanes;
    }
    unsigned copies = 0;
    for (UINT p = plane; p < plane + plane_count && p < 2; ++p) {
        ID3D12Resource* twin = d3d12::depth_twin(depth, p);
        if (!twin) continue;
        for (UINT s = slice; s < slice + slice_count && s < slices; ++s) {
            for (UINT m = mip; m < mip + mip_count && m < mips; ++m) {
                D3D12_TEXTURE_COPY_LOCATION plane_location{depth, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                plane_location.SubresourceIndex = m + s * mips + p * mips * slices;
                D3D12_TEXTURE_COPY_LOCATION twin_location{twin, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                twin_location.SubresourceIndex = m + s * mips;
                if (into) l->CopyTextureRegion(&twin_location, 0, 0, 0, &plane_location, nullptr);
                else l->CopyTextureRegion(&plane_location, 0, 0, 0, &twin_location, nullptr);
                ++copies;
            }
        }
    }
    return copies;
}

// The first barriers of each kind on a twinned texture, and the copies, for the run log
void note_twin_barrier(const char* kind, std::uint32_t before, std::uint32_t after, std::uint32_t access_before,
                       std::uint32_t access_after, unsigned copies) {
    static std::mutex mutex;
    static std::vector<std::array<std::uint32_t, 5>> seen;
    static std::atomic<std::uint64_t> total{0}, syncs{0};
    if (copies) {
        const std::uint64_t n = syncs.fetch_add(1, std::memory_order_relaxed) + 1;
        total.fetch_add(copies, std::memory_order_relaxed);
        if ((n & (n - 1)) == 0)
            BT_INFO("d3d12_xs", "depth twins: %llu syncs, %llu copies\n", (unsigned long long)n,
                    (unsigned long long)total.load(std::memory_order_relaxed));
    }
    const std::array<std::uint32_t, 5> key{kind[0] == 'l' ? 1u : 0u, before, after, access_before, access_after};
    std::lock_guard lock(mutex);
    if (seen.size() >= 32 || std::find(seen.begin(), seen.end(), key) != seen.end()) return;
    seen.push_back(key);
    BT_INFO("d3d12_xs", "depth twin barrier (%s): %u -> %u, access 0x%x -> 0x%x: %u copies\n", kind, before, after,
            access_before, access_after, copies);
}

// The title's enhanced Barrier(groups, D3D12_BARRIER_GROUP*): the console's structures are the PC ones
void sync_depth_twins(ID3D12GraphicsCommandList* l, std::uint64_t count, std::uint64_t groups) {
    const auto* g = reinterpret_cast<const D3D12_BARRIER_GROUP*>(groups);
    if (!g) return;
    unsigned copies = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
        if (g[i].Type != D3D12_BARRIER_TYPE_TEXTURE || !g[i].pTextureBarriers) continue;
        for (UINT32 b = 0; b < g[i].NumBarriers; ++b) {
            const D3D12_TEXTURE_BARRIER& t = g[i].pTextureBarriers[b];
            ID3D12Resource* depth = resource(reinterpret_cast<std::uint64_t>(t.pResource));
            if (!has_depth_twin(depth)) continue;
            const bool before = uav_use(t.LayoutBefore, t.AccessBefore), after = uav_use(t.LayoutAfter, t.AccessAfter);
            if (before != after && !copies) full_barrier(l);  // the title's barrier does not cover our copies
            const unsigned n = before != after ? copy_depth_twins(l, depth, t.Subresources, after) : 0;
            note_twin_barrier("enhanced", t.LayoutBefore, t.LayoutAfter, t.AccessBefore, t.AccessAfter, n);
            copies += n;
        }
    }
    if (copies) full_barrier(l);
}

// The title's ResourceBarrier(count, D3D12_RESOURCE_BARRIER*): transitions by state
void sync_depth_twins_legacy(ID3D12GraphicsCommandList* l, std::uint64_t count, std::uint64_t barriers) {
    const auto* b = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(barriers);
    if (!b) return;
    unsigned copies = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
        if (b[i].Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) continue;
        const auto& t = b[i].Transition;
        ID3D12Resource* depth = resource(reinterpret_cast<std::uint64_t>(t.pResource));
        if (!has_depth_twin(depth)) continue;
        const bool before = t.StateBefore & D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        const bool after = t.StateAfter & D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        D3D12_BARRIER_SUBRESOURCE_RANGE range{};
        range.IndexOrFirstMipLevel = t.Subresource;
        if (before != after && !copies) full_barrier(l);  // the title's barrier does not cover our copies
        const unsigned n = before != after ? copy_depth_twins(l, depth, range, after) : 0;
        note_twin_barrier("legacy", t.StateBefore, t.StateAfter, 0, 0, n);
        copies += n;
    }
    if (copies) full_barrier(l);
}

ID3D12GraphicsCommandList6* list6(Probe* self) {
    if (!self->real6 && self->real &&
        SUCCEEDED(self->real->QueryInterface(__uuidof(ID3D12GraphicsCommandList6),
                                             reinterpret_cast<void**>(&self->real6))))
        self->real6->Release();  // lives as long as `real`
    return self->real6;
}

// The console command list's methods by slot, from slot 9: its function tables in order (CommandList, then the 1-6
// extensions, DispatchMesh at 129)
constexpr const char* kListSlotNames[] = {
    "Close", "Reset", "ClearState", "DrawInstanced", "DrawIndexedInstanced", "Dispatch", "CopyBufferRegion",
    "CopyTextureRegion", "CopyResource", "CopyTiles", "ResolveSubresource", "IASetPrimitiveTopology",
    "RSSetViewports", "RSSetScissorRects", "OMSetBlendFactor", "OMSetStencilRef", "SetPipelineState",
    "ResourceBarrier", "ExecuteBundle", "BeginQuery", "EndQuery", "ResolveQueryData", "SetPredication",
    "SetDescriptorHeaps", "SetComputeRootSignature", "SetGraphicsRootSignature", "SetComputeRootDescriptorTable",
    "SetGraphicsRootDescriptorTable", "SetComputeRoot32BitConstant", "SetGraphicsRoot32BitConstant",
    "SetComputeRoot32BitConstants", "SetGraphicsRoot32BitConstants", "SetComputeRootConstantBufferView",
    "SetGraphicsRootConstantBufferView", "SetComputeRootShaderResourceView", "SetGraphicsRootShaderResourceView",
    "SetComputeRootUnorderedAccessView", "SetGraphicsRootUnorderedAccessView", "IASetIndexBuffer",
    "IASetVertexBuffers", "SOSetTargets", "OMSetRenderTargets", "ClearDepthStencilView", "ClearRenderTargetView",
    "ClearUnorderedAccessViewUint", "ClearUnorderedAccessViewFloat", "DiscardResource", "SetMarker", "BeginEvent",
    "EndEvent", "InsertGpuMarker", "InsertTimingMarker", "ExecuteIndirect", "CopyMemoryToMemoryX",
    "FillMemoryWith32BitValueX", "FillMemoryWith64BitValueX", "FillMemoryWith128BitValueX",
    "SetOcclusionQueryControlX", "SetPerfectOcclusionQueriesX", "SetHiStencilControlX", "FlushPipelineX",
    "OMSetDepthBoundsX", "Write32BitValueBottomOfPipeX", "Write64BitValueBottomOfPipeX", "Wait32BitValueX",
    "Wait64BitValueX", "SetPixelShaderDepthForceZOrderX", "ExecuteIndirectBundleX", "SetupOrderedAppendCounterX",
    "WriteGDSX", "ReadGDSX", "DispatchX", "SetHiStencilStateX", "RSSetMSAAParametersX", "DrawIndexedX", "NopX",
    "CopyTextureRegionX", "CopyResourceX", "Deprecated_SetPredicationBufferX", "Deprecated_AdvancePredicationX",
    "ExecuteCommandListsX", "Write32BitValueTopOfPipeX", "Write64BitValueTopOfPipeX",
    "Write32BitValueBottomOfShaderX", "GetExecutionCommandSizeX", "CloseBundleX", "KickoffX", "RSSetDepthBiasX",
    "SetGraphicsShaderLimitsX", "SetComputeShaderLimitsX", "SetResourceCompressionStateX", "DispatchMeshX",
    "DriverHintX", "StartCountersX", "SampleCountersX", "StopCountersX", "SetDeferredPrimitiveBatchBinningX",
    "DeferredPrimitiveBreakBatchX", "AtomicCopyBufferUINT", "AtomicCopyBufferUINT64", "OMSetDepthBounds",
    "SetSamplePositions", "ResolveSubresourceRegion", "SetViewInstanceMask", "WriteBufferImmediate",
    "SetProtectedResourceSession", "BeginRenderPass", "EndRenderPass", "InitializeMetaCommand", "ExecuteMetaCommand",
    "BuildRaytracingAccelerationStructure", "EmitRaytracingAccelerationStructurePostbuildInfo",
    "CopyRaytracingAccelerationStructure", "SetPipelineState1", "DispatchRays", "CpuValidateResultX",
    "BuildRaytracingAccelerationStructureFromCanonicalBVH", "RSSetShadingRate", "RSSetShadingRateImage",
    "RSSetShadingRateX", "DispatchMesh", "BuildRaytracingAccelerationStructureBatchedX", "SyncTopOfPipeX",
    "SyncBottomOfPipeX", "BuildRaytracingAccelerationStructureBatched2X", "DispatchRaysX", "PrefetchMemoryX",
    "PrefetchPipelineStateX", "Write32BitValueBottomOfPipe2X", "Write64BitValueBottomOfPipe2X", "ResetX",
    "ResourceBarrierX", "SetShaderScratchSpaceX", "OMSetSampleMaskX", "WritePRTLODStatisticsX",
    "EnableLiveDebuggingX",
};

const char* list_slot_name(unsigned slot) {
    return slot >= 9 && slot - 9 < std::size(kListSlotNames) ? kListSlotNames[slot - 9] : "unknown";
}

// A slot this layer does not forward: never silent. The first call of each slot, with its arguments, goes to the log
// and errors.log (its own kind there), every call to the error counts.
void note_unforwarded(unsigned slot, const char* why, std::uint64_t a1 = 0, std::uint64_t a2 = 0, std::uint64_t a3 = 0,
                      std::uint64_t a4 = 0) {
    char key[96], line[320];
    std::snprintf(key, sizeof(key), "list slot %u (%s) not forwarded", slot, list_slot_name(slot));
    std::snprintf(line, sizeof(line), "[console list] %s: %s; first args 0x%llx 0x%llx 0x%llx 0x%llx", key, why,
                  (unsigned long long)a1, (unsigned long long)a2, (unsigned long long)a3, (unsigned long long)a4);
    if (bootytrap::errors::note("console list", key, line)) BT_INFO("console list", "%s\n", line + std::strlen("[console list] "));  // without its "[console list] "
}

// A pipeline drawn under SetPixelShaderDepthForceZOrderX(TRUE): its pixel shader's own Z-order directive (late Z,
// early Z then late Z, re-Z, early Z then re-Z) picks when the depth test runs. The image is the same under every
// order unless the pixel shader has side effects (stores, image writes, atomics): only those pipelines are noted.
void note_force_z_order(Probe* self) {
    static std::mutex mutex;
    static std::unordered_set<void*> seen;
    {
        std::lock_guard lock(mutex);
        if (!seen.insert(self->pipeline).second) return;
    }
    if (!d3d12::pipeline_pixel_side_effects(self->pipeline)) return;
    const std::string origin = pipeline_origin(self->pipeline);
    const std::string key = "ForceOrder TRUE draws with " + origin.substr(0, origin.find(" | "));
    const std::string line = "[console list] " + key + " (a pixel shader with side effects; its Z order is not applied)";
    if (bootytrap::errors::note("console list", key, line.c_str())) BT_INFO("console list", "%s\n", line.c_str() + 19);
}

// The console list's methods, by slot, on the PC list behind the probe. The full map is the Ghidra struct
// /bootytrap/XboxCommandList_vtbl: the PC order up to 58 (the queries at 28-30, the root bindings four slots later),
// console methods from 59 with two inserted before ExecuteIndirect (61), then the PC versions 1-6 from 107. The
// barriers (26, 146) are full barriers, the waits (73, 74) hold the queue's later work on the CPU until the label holds, CopyMemoryX (62) is a GPU copy by
// address, and console states (75, 101, 126, 131, 132, 142) are dropped.
std::uint64_t forward(unsigned slot, Probe* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                      std::uint64_t a4, std::uint64_t a5, std::uint64_t a6, std::uint64_t a7, std::uint64_t a8,
                      std::uint64_t a9) {
    if (self->diag && slot != 139 && slot != 10) diag_call(self, slot, a1, a2, a3, a4, a5);
    ID3D12GraphicsCommandList* l = self->real;
    if (self->diag && (slot == 12 || slot == 13 || slot == 14 || slot == 80 || slot == 61 || slot == 100 || slot == 129))
        diag_step_inputs(self, l, slot);
    if (!l) return 0;
    switch (slot) {
    case 9: {  // Close
        if (!self->open) return hr_to_u64(S_OK);
        self->open = false;
        if (bootytrap::submit_timeline::on()) self->closed_ns = bootytrap::submit_timeline::now_ns();
        if (bootytrap::label_trace_lists() && !self->label_writes.empty()) {
            self->closed_ms = bootytrap::label_trace_ms();
            BT_INFO_FIRST(200000, "label trace",
                    "L%u closed with %zu label write(s), first 0x%llx = 0x%llx, on thread %lu at %lld ms\n", self->id,
                    self->label_writes.size(), (unsigned long long)self->label_writes[0].first,
                    (unsigned long long)self->label_writes[0].second, static_cast<unsigned long>(rt::os::thread_id()),
                    self->closed_ms);
        }
        if (self->diag) diag_snapshot_targets(self, l);
        return hr_to_u64(l->Close());
    }
    case 10:     // Reset(allocator, initial state), as on the PC
    case 139: {  // ResetX(allocator, initial state, flags)
        self->diag_targets.clear();
        self->diag_rt0 = nullptr;
        self->diag_rts = {};
        self->diag_draws = 0;
        self->diag_steps = false;
        self->diag_step_snaps = 0;
        self->snap_forced = false;
        self->snap_only_hit = false;
        for (ID3D12Resource* image : self->diag_images) image->Release();
        self->diag_images.clear();
        self->diag_seen_images.clear();
        self->diag_seen_tables.clear();
        self->diag_step_images.clear();
        self->diag_exact_steps = 0;
        self->diag_steps_done = 0;
        if (self->open) l->Close();
        auto* allocator = allocator_proxy_real_allocator(reinterpret_cast<void*>(a1));
        if (!allocator) allocator = reinterpret_cast<ID3D12CommandAllocator*>(a1);
        {
            static auto& resets = bootytrap::stats::named("lists.reset");
            static auto& dropped = bootytrap::stats::named("lists.reset_without_execute");
            static auto& dropped_commands = bootytrap::stats::named("lists.dropped_commands");
            static auto& dropped_work = bootytrap::stats::named("lists.dropped_draws_dispatches");
            resets.fetch_add(1, std::memory_order_relaxed);
            if (self->recorded && !self->executed) {
                const std::int64_t n = dropped.fetch_add(1, std::memory_order_relaxed) + 1;
                dropped_commands.fetch_add(self->recorded, std::memory_order_relaxed);
                dropped_work.fetch_add(self->recorded_work, std::memory_order_relaxed);
                if (n <= 8 || std::has_single_bit(std::uint64_t(n)))
                    BT_WARN("list-probe", "list %u reset with %u commands (%u draws/dispatches) it never executed (%lld "
                            "such resets so far)\n", self->id, self->recorded, self->recorded_work, (long long)n);
            }
            if (bootytrap::label_trace_on() && !self->label_writes.empty() && !self->executed)
                BT_WARN("label trace", "L%u reset with %zu label write(s) never executed, first 0x%llx = 0x%llx\n",
                        self->id, self->label_writes.size(), (unsigned long long)self->label_writes[0].first,
                        (unsigned long long)self->label_writes[0].second);
            self->label_writes.clear();
            self->closed_ms = 0;
            self->recorded = self->recorded_work = 0;
            self->executed = false;
            self->stop_here = false;
        }
        const HRESULT hr = l->Reset(allocator, reinterpret_cast<ID3D12PipelineState*>(a2));
        self->tables.clear();
        self->compute_bound.params = self->graphics_bound.params = 0;
        self->compute_bound.set = self->graphics_bound.set = 0;
        self->compute_bound.views_pending = self->graphics_bound.views_pending = 0;
        for (const auto& b : self->upload_blocks)
            if (!d3d12::retire_upload_blocks(self->allocator, b.base, b.size))
                d3d12::release_title_upload_block(b.base, b.size);
        self->upload_blocks.clear();
        if (allocator) allocator->AddRef();  // retire_upload_blocks reaches it at the next Reset
        if (self->allocator) self->allocator->Release();
        self->allocator = allocator;
        self->upload_used = 0;
        self->graphics_root = self->compute_root = nullptr;
        self->rect = false;
        self->force_z_order = false;
        self->resource_heap = false;
        self->sampler_heap = false;
        self->pipeline = nullptr;
        self->vb0 = {};
        self->diag = bootytrap::diag::frame_active();
        if (self->diag) bootytrap::diag::log("L%u reset", self->id);
        self->open = SUCCEEDED(hr);
        return hr_to_u64(hr);
    }
    }
    if (!self->open) {
        static auto& closed = bootytrap::stats::named("lists.calls_while_closed");
        if (closed.fetch_add(1, std::memory_order_relaxed) < 8)
            BT_WARN("list-probe", "list %u: slot %u called while the list is closed: dropped\n", self->id, slot);
        return 0;
    }
    if (self->executed) {
        static auto& after = bootytrap::stats::named("lists.commands_after_execute");
        if (after.fetch_add(1, std::memory_order_relaxed) < 8)
            BT_WARN("list-probe", "list %u: slot %u recorded after the list was executed, before its Reset\n",
                    self->id, slot);
    }
    ++self->recorded;
    if (slot == 12 || slot == 13 || slot == 14 || slot == 61 || slot == 80 || slot == 100 || slot == 129)
        ++self->recorded_work;
    if (self->force_z_order && (slot == 12 || slot == 13 || slot == 61 || slot == 100 || slot == 129))
        note_force_z_order(self);
    switch (slot) {
    case 12:
        table_reach(self, self->graphics_bound);
        l->DrawInstanced(UINT(a1), UINT(a2), UINT(a3), UINT(a4));
        if (self->diag) diag_snapshot_draw(self, l);
        else snapshot_first(self, l, nullptr);
        break;
    case 13:
        table_reach(self, self->graphics_bound);
        l->DrawIndexedInstanced(UINT(a1), UINT(a2), UINT(a3), INT(a4), UINT(a5));
        if (self->diag) diag_snapshot_draw(self, l);
        else snapshot_first(self, l, nullptr);
        break;
    // The compute group (docs/d3d12_command_objects.md, "the compute root-binding group keeps its PC order four slots
    // later"): console 33/35/37/39/41/43/45 are PC 29/31/33/35/37/39/41. Console 80 is a Dispatch with one more word.
    case 14:
        table_reach(self, self->compute_bound);
        trace_captured_dispatch(self);
        bvh_watch_dispatch(self->id, self->pipeline);
        l->Dispatch(UINT(a1), UINT(a2), UINT(a3));
        if (self->diag) diag_snapshot_draw(self, l, "dispatch");
        else snapshot_first(self, l, "dispatch");
        break;
    case 80: {
        // DispatchX(x, y, z, initiator): the last word holds COMPUTE_DISPATCH_INITIATOR bits. USE_THREAD_DIMENSIONS
        // (bit 5) makes x, y, z thread counts, launched as whole groups without PARTIAL_TG_EN (bit 1):
        // XboxBvhBuilder's DecompressHeader (0x8020) and Box16/Box32Rehydration (0x20) count threads, and dispatching
        // them as groups ran 32 or 64 times their threads over the BVH they rewrite in place (h14, h15)
        table_reach(self, self->compute_bound);
        trace_captured_dispatch(self);
        bvh_watch_dispatch(self->id, self->pipeline);
        UINT x = UINT(a1), y = UINT(a2), z = UINT(a3);
        if (a4 & 0x20) {
            std::array<std::uint32_t, 3> group{};
            bool partial = false;
            if (d3d12::pipeline_local_size(self->pipeline, group, &partial) && group[0] && group[1] && group[2]) {
                // The hardware runs the last group of each dimension partial, with only the threads asked for:
                // Box16/Box32Rehydration have no guard of their own (h14-h20: extra threads wrote nodes past the BVH)
                const std::array<std::uint32_t, 3> threads{x, y, z};
                x = (x + group[0] - 1) / group[0];
                y = (y + group[1] - 1) / group[1];
                z = (z + group[2] - 1) / group[2];
                const bool whole = threads[0] % group[0] == 0 && threads[1] % group[1] == 0 && threads[2] % group[2] == 0;
                if (!whole && partial && d3d12::dispatch_threads(l, {x, y, z}, threads)) break;
                if (!whole && !partial) {
                    BT_WARN_FIRST(1, "console list", "DispatchX of %u x %u x %u threads for a pipeline translated "
                            "without --thread-limit: its last groups run whole\n", threads[0], threads[1], threads[2]);
                }
            } else {
                BT_WARN_FIRST(1, "console list", "DispatchX with thread dimensions (0x%llx) for a pipeline without a "
                        "known group size: dispatched as groups\n", (unsigned long long)a4);
            }
        }
        if (a4 & 0x2) {
            BT_WARN_FIRST(1, "console list", "DispatchX with PARTIAL_TG_EN (0x%llx): the last group runs whole\n",
                    (unsigned long long)a4);
        }
        l->Dispatch(x, y, z);
        if (self->diag) diag_snapshot_draw(self, l, "dispatch");
        else snapshot_first(self, l, "dispatch");
        break;
    }
    case 33:
        if (self->compute_root != reinterpret_cast<ID3D12RootSignature*>(a1))
            self->compute_bound.params = self->compute_bound.set = 0;
        self->compute_root = reinterpret_cast<ID3D12RootSignature*>(a1);
        l->SetComputeRootSignature(self->compute_root);
        break;
    case 35:  // 32-bit on the console, as the graphics table (slot 36)
        bind_table(self, self->compute_bound, self->compute_root, UINT(a1), std::uint32_t(a2), true);
        l->SetComputeRootDescriptorTable(UINT(a1), D3D12_GPU_DESCRIPTOR_HANDLE{a2 & 0xffffffffull});
        break;
    case 37:
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        l->SetComputeRoot32BitConstant(UINT(a1), UINT(a2), UINT(a3));
        break;
    case 39:
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        l->SetComputeRoot32BitConstants(UINT(a1), UINT(a2), reinterpret_cast<const void*>(a3), UINT(a4));
        break;
    case 41:
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        sync_root_view(self, self->compute_bound, UINT(a1), "CBV", a2, 64 * 1024);
        find_va_root_view(self, "CBV", a1, a2);
        l->SetComputeRootConstantBufferView(UINT(a1), a2);
        break;
    case 43:
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        sync_root_view(self, self->compute_bound, UINT(a1), "SRV", a2, 4u << 20);
        // The BVH builder's geometry records (slot 148 memory, D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC): LeafRehydration
        // reads their index and vertex buffers at raw VAs no root view names, so they are referenced here (crash A,
        // sp141/sp142: unreferenced pages read as stale window bytes, the indices sent the vertex fetch off the heap)
        if (a2 && a2 == self->upload_last && self->upload_last_bytes % 0x30 == 0 &&
            bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline)) ==
                "bvh/LeafRehydration") {
            note_bvh_records(a2, std::uint32_t(self->upload_last_bytes / 0x30));
            const auto* r = reinterpret_cast<const std::uint64_t*>(a2);
            for (std::size_t i = 0; i < self->upload_last_bytes / 0x30; ++i, r += 6) {
                const std::uint64_t index_count = r[2] & 0xffffffffull, vertex_count = r[2] >> 32;
                if (r[3] && index_count) d3d12::sync_title_mirror(r[3], index_count * 4);
                if (r[4] && vertex_count) d3d12::sync_title_mirror(r[4], vertex_count * std::max<std::uint64_t>(r[5], 12));
            }
        }
        find_va_root_view(self, "SRV", a1, a2);
        l->SetComputeRootShaderResourceView(UINT(a1), a2);
        break;
    case 45:  // referenced like the root CBV and SRV: the window binds title pages on reference (sp102: the BVH
              // builder's root UAVs were never bound, so its passes read zeros)
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        sync_root_view(self, self->compute_bound, UINT(a1), "UAV", a2, 4u << 20);  // a root view has no size: the table buffers' 4 MiB cap
        bvh_coherent_bind(self->pipeline, a2);
        bvh_watch_bind(self->id, self->pipeline, UINT(a1), a2);
        if (bootytrap::bvh_probe::on() && a2 && self->pipeline) {
            const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
            if (name.rfind("bvh/", 0) == 0)
                bootytrap::bvh_probe::note(a2, 4u << 20, (name + " [" + describe_bvh_page(a2) + "]").c_str(), self->id,
                                           UINT(a1));
        }
        find_va_root_view(self, "UAV", a1, a2);
        l->SetComputeRootUnorderedAccessView(UINT(a1), a2);
        break;
    case 20: {
        // RECTLIST (0x11) goes through as is: the replay draws it as a triangle list through a geometry shader that
        // completes each rectangle (bootytrap::kRectListTopology)
        auto topology = static_cast<D3D12_PRIMITIVE_TOPOLOGY>(a1);
        if (a1 > D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ && a1 < D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST &&
            a1 != 0x11) {
            note_unforwarded(slot, "a console-only topology, drawn as a triangle list", a1);
            topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        }
        self->rect = a1 == 0x11;
        l->IASetPrimitiveTopology(topology);
        break;
    }
    case 21: l->RSSetViewports(UINT(a1), reinterpret_cast<const D3D12_VIEWPORT*>(a2)); break;
    case 22: l->RSSetScissorRects(UINT(a1), reinterpret_cast<const D3D12_RECT*>(a2)); break;
    case 23: l->OMSetBlendFactor(reinterpret_cast<const FLOAT*>(a1)); break;
    case 24: l->OMSetStencilRef(UINT(a1)); break;
    case 25:
        if (stop_at_bvh() && !self->stop_here &&
            bootytrap::gpu_markers::pipeline_name(std::uintptr_t(a1)).rfind("bvh/", 0) == 0)
            self->stop_here = true;
        self->pipeline = reinterpret_cast<void*>(a1);
        l->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(a1));
        break;
    case 32: {
        ID3D12DescriptorHeap* heaps[2] = {};
        const auto* in = reinterpret_cast<const std::uint64_t*>(a2);
        const UINT n = UINT(a1) > 2 ? 2 : UINT(a1);
        for (UINT i = 0; i < n; ++i) {
            heaps[i] = reinterpret_cast<ID3D12DescriptorHeap*>(unwrap_object(in[i]));
            if (!heaps[i]) continue;
            const D3D12_DESCRIPTOR_HEAP_TYPE type = heaps[i]->GetDesc().Type;
            if (type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) self->resource_heap = true;
            else if (type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) self->sampler_heap = true;
        }
        l->SetDescriptorHeaps(n, heaps);
        break;
    }
    case 34:
        if (self->graphics_root != reinterpret_cast<ID3D12RootSignature*>(a1))
            self->graphics_bound.params = self->graphics_bound.set = 0;
        self->graphics_root = reinterpret_cast<ID3D12RootSignature*>(a1);
        l->SetGraphicsRootSignature(self->graphics_root);
        break;
    case 36:  // 32-bit on the console
        bind_table(self, self->graphics_bound, self->graphics_root, UINT(a1), std::uint32_t(a2), false);
        l->SetGraphicsRootDescriptorTable(UINT(a1), D3D12_GPU_DESCRIPTOR_HANDLE{a2});
        break;
    case 40: l->SetGraphicsRoot32BitConstants(UINT(a1), UINT(a2), reinterpret_cast<const void*>(a3), UINT(a4)); break;
    // The enhanced Barrier (146: group count, D3D12_BARRIER_GROUP*) and ResourceBarrier (26: count, barriers), each one
    // global barrier with the title's scopes (title_barrier). Without them nothing ordered dependent passes (sp110:
    // XboxBvhBuilder's rehydration read initial boxes where an earlier pass writes node headers)
    case 146:
        title_barrier(self, l, a1, a2);
        sync_depth_twins(l, a1, a2);
        break;
    case 26:
        title_resource_barrier(self, l, a1, a2);
        sync_depth_twins_legacy(l, a1, a2);
        break;
    // The graphics root views keep the PC order four slots later, as the compute ones (VA, sized like those)
    case 38: l->SetGraphicsRoot32BitConstant(UINT(a1), UINT(a2), UINT(a3)); break;
    case 42:
        sync_root_view(self, self->graphics_bound, UINT(a1), "gfx CBV", a2, 64 * 1024);
        find_va_root_view(self, "gfx CBV", a1, a2);
        l->SetGraphicsRootConstantBufferView(UINT(a1), a2);
        break;
    case 44:
        sync_root_view(self, self->graphics_bound, UINT(a1), "gfx SRV", a2, 4u << 20);
        find_va_root_view(self, "gfx SRV", a1, a2);
        l->SetGraphicsRootShaderResourceView(UINT(a1), a2);
        break;
    case 46:
        sync_root_view(self, self->graphics_bound, UINT(a1), "gfx UAV", a2, 4u << 20);
        find_va_root_view(self, "gfx UAV", a1, a2);
        l->SetGraphicsRootUnorderedAccessView(UINT(a1), a2);
        break;
    case 11: l->ClearState(reinterpret_cast<ID3D12PipelineState*>(a1)); break;
    case 15: {  // CopyBufferRegion(dst, dst offset, src, src offset, bytes)
        ID3D12Resource* dst = resource(a1);
        ID3D12Resource* src = resource(a3);
        sync_buffer(src, a4, a5);
        sync_buffer(dst, a2, a5);
        l->CopyBufferRegion(dst, a2, src, a4, a5);
        break;
    }
    case 16:
    case 85: copy_texture_region(l, a1, a2, a3, a4, a5, a6); break;
    case 17:
    case 86: copy_resource(l, a1, a2); break;
    case 18: {  // CopyTiles(tiled, start, size, linear, linear offset, flags)
        ID3D12Resource* linear = resource(a4);
        sync_buffer(linear, a5, ~std::uint64_t(0));
        l->CopyTiles(resource(a1), reinterpret_cast<const D3D12_TILED_RESOURCE_COORDINATE*>(a2),
                     reinterpret_cast<const D3D12_TILE_REGION_SIZE*>(a3), linear, a5, D3D12_TILE_COPY_FLAGS(a6));
        break;
    }
    case 19:
        l->ResolveSubresource(resource(a1), UINT(a2), resource(a3), UINT(a4), DXGI_FORMAT(a5));
        break;
    case 28: l->BeginQuery(reinterpret_cast<ID3D12QueryHeap*>(unwrap_object(a1)), D3D12_QUERY_TYPE(a2), UINT(a3)); break;
    case 29: l->EndQuery(reinterpret_cast<ID3D12QueryHeap*>(unwrap_object(a1)), D3D12_QUERY_TYPE(a2), UINT(a3)); break;
    case 30: {  // ResolveQueryData(heap, type, start, count, destination, offset)
        ID3D12Resource* dst = resource(a5);
        sync_buffer(dst, a6, std::uint64_t(UINT(a4)) * 8);
        l->ResolveQueryData(reinterpret_cast<ID3D12QueryHeap*>(unwrap_object(a1)), D3D12_QUERY_TYPE(a2), UINT(a3),
                            UINT(a4), dst, a6);
        break;
    }
    case 49:
        l->SOSetTargets(UINT(a1), UINT(a2), reinterpret_cast<const D3D12_STREAM_OUTPUT_BUFFER_VIEW*>(a3));
        break;
    case 52:  // ClearRenderTargetView(view, colour, rect count, rects); 51 has its own thunk (the depth is a float)
        l->ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE{a1}, reinterpret_cast<const FLOAT*>(a2), UINT(a3),
                                 reinterpret_cast<const D3D12_RECT*>(a4));
        break;
    case 53:    // ClearUnorderedAccessViewUint/Float(GPU view, CPU view, resource, values, rect count, rects); the GPU
    case 54: {  // view is a 32-bit table address on the console, as for slot 35
        self->tables.push_back({std::uint32_t(a1), 1});
        const D3D12_GPU_DESCRIPTOR_HANDLE gpu{a1 & 0xffffffffull};
        ID3D12Resource* r = resource(a3);
        sync_buffer(r, 0, ~std::uint64_t(0));
        if (slot == 53)
            l->ClearUnorderedAccessViewUint(gpu, D3D12_CPU_DESCRIPTOR_HANDLE{a2}, r, reinterpret_cast<const UINT*>(a4),
                                            UINT(a5), reinterpret_cast<const D3D12_RECT*>(a6));
        else
            l->ClearUnorderedAccessViewFloat(gpu, D3D12_CPU_DESCRIPTOR_HANDLE{a2}, r,
                                             reinterpret_cast<const FLOAT*>(a4), UINT(a5),
                                             reinterpret_cast<const D3D12_RECT*>(a6));
        break;
    }
    case 55: break;  // DiscardResource: the contents may stay
    case 61: {  // ExecuteIndirect(signature, max count, arguments, offset, count buffer, offset)
        auto* signature = reinterpret_cast<ID3D12CommandSignature*>(unwrap_object(a1));
        bootytrap::IndirectKind kind{};
        UINT stride = 0;
        const bool known = d3d12::command_signature_info(signature, kind, stride);
        // Keep both table sync passes. Only diagnose the bind point the indirect command uses.
        table_reach(self, self->compute_bound, known && kind == bootytrap::IndirectKind::dispatch);
        table_reach(self, self->graphics_bound, known && kind != bootytrap::IndirectKind::dispatch);
        ID3D12Resource* arguments = resource(a3);
        ID3D12Resource* count = resource(a5);
        sync_buffer(arguments, a4, 64 * 1024);
        sync_buffer(count, a6, 4);
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 48) {
            const std::uint64_t va = arguments ? arguments->GetGPUVirtualAddress() : 0;
            const std::uint64_t width = arguments ? arguments->GetDesc().Width : 0;
            const std::uint64_t count_va = count ? count->GetGPUVirtualAddress() + a6 : 0;
            std::uint32_t w[8]{}, n = 0;
            if (va) d3d12::copy_readable(reinterpret_cast<std::uint8_t*>(w), va + a4, sizeof(w));
            if (count_va) d3d12::copy_readable(reinterpret_cast<std::uint8_t*>(&n), count_va, 4);
            BT_INFO("d3d12_xs",
                    "slot 61 ExecuteIndirect: signature %p max %llu arguments va %011llx width %llx offset %llx count "
                    "va %011llx (%u) first %08x %08x %08x %08x %08x %08x %08x %08x\n",
                    reinterpret_cast<void*>(unwrap_object(a1)), (unsigned long long)a2, (unsigned long long)va,
                    (unsigned long long)width,
                    (unsigned long long)a4, (unsigned long long)count_va, n, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
                    w[7]);
        }
        if (!capture_only_parts().empty() && arguments) {
            const auto& parts = capture_only_parts();
            const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
            if (std::any_of(parts.begin(), parts.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; })) {
                const std::uint64_t width = arguments->GetDesc().Width;
                capture_watch_add(arguments->GetGPUVirtualAddress() + a4, a4 < width ? std::min<std::uint64_t>(width - a4, 64u << 10) : 0);
                if (count) capture_watch_add(count->GetGPUVirtualAddress() + a6, 4);
            }
        }
        // The arguments and count as this ExecuteIndirect reads them (GPU-written: the CPU's view is stale)
        if (self->diag && self->snap_only_hit && arguments) {  // filtered lists only: 64 KiB each filled sp356's pool
            const unsigned step = self->diag_steps_done ? self->diag_steps_done - 1 : 0;
            char name[96];
            std::snprintf(name, sizeof(name), "f%llu_L%u_s%03u_ei_args_%p", (unsigned long long)bootytrap::diag::frame(),
                          self->id, step, static_cast<void*>(arguments));
            if (diag_snapshot_buffer(self, l, arguments, a4, 64u << 10, name, "indirect arguments before the step"))
                bootytrap::diag::log("L%u STEP %u indirect: signature %p max %llu arguments %p +0x%llx count %p +0x%llx "
                                     "-> %s", self->id, step, unwrap_object(a1), (unsigned long long)a2,
                                     static_cast<void*>(arguments), (unsigned long long)a4, static_cast<void*>(count),
                                     (unsigned long long)a6, name);
            if (count) {
                std::snprintf(name, sizeof(name), "f%llu_L%u_s%03u_ei_count_%p", (unsigned long long)bootytrap::diag::frame(),
                              self->id, step, static_cast<void*>(count));
                diag_snapshot_buffer(self, l, count, a6, 4, name, "indirect count before the step");
            }
        }
        l->ExecuteIndirect(reinterpret_cast<ID3D12CommandSignature*>(unwrap_object(a1)), UINT(a2), arguments, a4,
                           count, a6);
        if (self->diag) diag_snapshot_draw(self, l, "indirect");
        else snapshot_first(self, l, "indirect");
        break;
    }
    case 62:  // CopyMemoryX(dst VA, src VA, bytes, flags). sp112: a CPU copy faulted, its source being DirectStorage
              // section pages the CPU does not map
        d3d12::sync_title_mirror(a2, a3);
        d3d12::sync_title_mirror(a1, a3);
        if (!d3d12::copy_memory(l, a1, a2, a3)) note_unforwarded(slot, "CopyMemoryX on a list of another module");
        break;
    case 100:    // DispatchMeshX(x, y, z, flags)
    case 129:    // DispatchMesh(x, y, z)
        table_reach(self, self->graphics_bound);
        if (auto* l6 = list6(self)) l6->DispatchMesh(UINT(a1), UINT(a2), UINT(a3));
        if (self->diag) diag_snapshot_draw(self, l, "mesh");
        break;
    case 107:
    case 108: note_unforwarded(slot, "AtomicCopyBufferUINT/UINT64"); break;
    case 110:
        if (auto* l6 = list6(self))
            l6->SetSamplePositions(UINT(a1), UINT(a2), reinterpret_cast<D3D12_SAMPLE_POSITION*>(a3));
        break;
    case 111:  // ResolveSubresourceRegion(dst, dst sub, x, y, src, src sub, rect, format, mode)
        if (auto* l6 = list6(self))
            l6->ResolveSubresourceRegion(resource(a1), UINT(a2), UINT(a3), UINT(a4), resource(a5), UINT(a6),
                                         reinterpret_cast<D3D12_RECT*>(a7), DXGI_FORMAT(a8), D3D12_RESOLVE_MODE(a9));
        break;
    case 112:
        if (auto* l6 = list6(self)) l6->SetViewInstanceMask(UINT(a1));
        break;
    case 113: {  // WriteBufferImmediate(count, parameters, modes)
        const auto* p = reinterpret_cast<const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER*>(a2);
        for (UINT i = 0; p && i < UINT(a1); ++i) d3d12::sync_title_mirror(p[i].Dest, 4);
        if (auto* l6 = list6(self))
            l6->WriteBufferImmediate(UINT(a1), p, reinterpret_cast<const D3D12_WRITEBUFFERIMMEDIATE_MODE*>(a3));
        break;
    }
    case 101: return 0;  // DriverHintX(feature, value)
    // A Z-order hint (early, re or late Z): the driver picks the order, the image is the same
    case 75:
        // SetPixelShaderDepthForceZOrderX(ForceOrder): FALSE is the default ordering Vulkan has. TRUE lets the pixel
        // shader's own directive pick late Z, early Z then late Z, re-Z or early Z then re-Z: when the depth test
        // runs, which changes the image only for shaders with side effects
        self->force_z_order = (a1 & 0xffffffffu) != 0;
        break;
    case 126: {
        // RSSetShadingRate(base rate, combiners[2]): full rate is exact while the base is 1x1 and both combiners pass
        // it through (no shader exports a rate, no shading-rate image is set)
        std::uint32_t combiners[2] = {};
        if (a2) std::memcpy(combiners, reinterpret_cast<const void*>(a2), sizeof(combiners));
        if ((a1 & 0xffffffffu) != 0 || combiners[0] != 0 || combiners[1] != 0)
            note_unforwarded(slot, "a coarse shading rate (base, combiners): drawn at full rate", a1, combiners[0],
                             combiners[1]);
        break;
    }
    // SyncTopOfPipeX / SyncBottomOfPipeX(sync flags, control flags, VA, size): partial flushes and cache writebacks or
    // invalidations, the console's own barriers between passes (title_sync)
    case 131:
    case 132: title_sync(self, l, a1); break;
    case 142:  // OMSetSampleMaskX(16-bit mask per pixel of a 2x2 quad): overrides the pipeline's until the next one
        if (!d3d12::set_quad_sample_mask(l, a1)) note_unforwarded(slot, "a list of another module", a1);
        break;
    case 47:
        if (const auto* v = reinterpret_cast<const D3D12_INDEX_BUFFER_VIEW*>(a1))
            d3d12::sync_title_mirror(v->BufferLocation, v->SizeInBytes);
        l->IASetIndexBuffer(reinterpret_cast<const D3D12_INDEX_BUFFER_VIEW*>(a1));
        break;
    case 48:
        for (UINT i = 0; a3 && i < UINT(a2); ++i) {
            const auto& v = reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(a3)[i];
            d3d12::set_sync_reason("vertex buffer");
            d3d12::sync_title_mirror(v.BufferLocation, v.SizeInBytes);
        }
        if (UINT(a1) == 0 && a2 && a3) self->vb0 = *reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(a3);
        l->IASetVertexBuffers(UINT(a1), UINT(a2), reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(a3));
        break;
    case 148: {
        // (bytes, alignment) -> CPU memory the GPU reads at the same address: the BVH builder's upload buffer
        // (docs/d3d12_command_objects.md 3.3a), passed on as a root SRV address (slot 43). It throws E_FAIL on null.
        const std::size_t bytes = std::size_t(a1);
        const std::size_t align = a2 && !(a2 & (a2 - 1)) ? std::size_t(a2) : 16;
        std::size_t at = self->upload_blocks.empty() ? 0 : (self->upload_used + align - 1) & ~(align - 1);
        if (self->upload_blocks.empty() || at + bytes > self->upload_blocks.back().size) {
            const std::size_t size = std::max<std::size_t>(bytes + align, std::size_t(64) << 10);
            auto* block = static_cast<std::uint8_t*>(d3d12::title_upload_block(size));
            if (!block) return 0;
            self->upload_blocks.push_back({block, (size + 0xffff) & ~std::size_t(0xffff)});
            at = 0;
        }
        self->upload_used = at + bytes;
        self->upload_last = reinterpret_cast<std::uint64_t>(self->upload_blocks.back().base + at);
        self->upload_last_bytes = bytes;
        return self->upload_last;
    }
    case 71:  // (address, value): a 32-bit label
        d3d12::label_write(l, {a1, a2 & 0xffffffffull, 4, false});
        bootytrap::label_trace_recorded(a1, a2, t_caller, self->id, self->desc[0], rt::os::thread_id());
        if (bootytrap::label_trace_on()) self->label_writes.push_back({a1, a2 & 0xffffffffull});
        break;
    // Write64BitValueX(address, value, flush, flags): flags 1 is a timestamp (the query path, RVA 0x2482ae0); else
    // the value, e.g. the frame label FUN_1406c6630 writes (address, frame counter, 0x800, 0) that slot 74 waits for
    case 72:
        d3d12::label_write(l, {a1, a2, 8, (a4 & 1) != 0});
        if (!(a4 & 1)) {
            bootytrap::label_trace_recorded(a1, a2, t_caller, self->id, self->desc[0], rt::os::thread_id());
            if (bootytrap::label_trace_on()) self->label_writes.push_back({a1, a2});
        }
        break;
    // Wait32BitValueX(address, comparison, reference, mask, flags) and Wait64BitValueX(address, comparison,
    // reference, flags). Before, 74 was a label write, which wrote the reference the title waits for (RVA 0x2484ad0)
    case 73: d3d12::label_wait(l, {a1, std::uint32_t(a3), a4 & 0xffffffffull, std::uint32_t(a2), 4}); break;
    case 74: d3d12::label_wait(l, {a1, a3, ~std::uint64_t(0), std::uint32_t(a2), 8}); break;
    case 50:
        find_va_targets(self, UINT(a1), reinterpret_cast<const std::uint64_t*>(a2), BOOL(a3));
        if (!self->diag && !snapshot_first_parts().empty()) {
            const std::uint64_t h = a1 && a2 ? reinterpret_cast<const std::uint64_t*>(a2)[0] : 0;
            self->diag_rt0 = diag_target(h);
            self->diag_rt0_sub = diag_target_sub(h);
        }
        l->OMSetRenderTargets(UINT(a1), reinterpret_cast<const D3D12_CPU_DESCRIPTOR_HANDLE*>(a2), BOOL(a3),
                              reinterpret_cast<const D3D12_CPU_DESCRIPTOR_HANDLE*>(a4));
        break;
    default: note_unforwarded(slot, "no case in the forwarding switch", a1, a2, a3, a4); break;
    }
    return 0;
}

template <unsigned Slot>
std::uint64_t WINAPI probe_slot(Probe* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                                std::uint64_t a4, std::uint64_t a5, std::uint64_t a6, std::uint64_t a7,
                                std::uint64_t a8, std::uint64_t a9, std::uint64_t a10, std::uint64_t a11,
                                std::uint64_t a12, std::uint64_t a13, std::uint64_t a14) {
    // a4.. are the caller's stack words; they are read only (never written), whatever the method's real arity.
    record(Slot, self, {a1, a2, a3, a4, a5, a6, a7, a8}, _ReturnAddress());
    (void)a9, (void)a10, (void)a11, (void)a12, (void)a13, (void)a14;
    if constexpr (Slot == 0) {
        const auto* riid = reinterpret_cast<const IID*>(a1);
        auto** out = reinterpret_cast<void**>(a2);
        if (!out) return hr_to_u64(E_POINTER);
        if (riid && (*riid == kConsoleListIid || *riid == self->iid || *riid == __uuidof(IUnknown))) {
            self->refs.fetch_add(1, std::memory_order_relaxed);
            *out = self;
            return hr_to_u64(S_OK);
        }
        *out = nullptr;
        return hr_to_u64(E_NOINTERFACE);
    } else if constexpr (Slot == 1) {
        return self->refs.fetch_add(1, std::memory_order_relaxed) + 1;
    } else if constexpr (Slot == 2) {
        const unsigned long left = self->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
        return left;  // probes are never freed: a stale pointer must still find the vtable
    } else {
        t_caller = _ReturnAddress();
        bootytrap::recording_call_site = t_caller;
        return forward(Slot, self, a1, a2, a3, a4, a5, a6, a7, a8, a9);
    }
}

// Slots with float arguments, which the integer thunks cannot read: the floats arrive in XMM registers
// OMSetDepthBounds(min, max): slot 70 (the console's OMSetDepthBoundsX) and GCL1's 109. The bounds apply to the
// draws of pipelines whose DB_DEPTH_CONTROL enables the test (SavedPipeline::depth_bounds)
template <unsigned Slot>
void WINAPI probe_depth_bounds(Probe* self, float min, float max) {
    record(Slot, self, {std::bit_cast<std::uint32_t>(min), std::bit_cast<std::uint32_t>(max)}, _ReturnAddress());
    if (!self->open || !self->real) return;
    if (!d3d12::set_depth_bounds(self->real, min, max))
        note_unforwarded(Slot, "a list of another module (bounds as float bits)", std::bit_cast<std::uint32_t>(min),
                         std::bit_cast<std::uint32_t>(max));
}

// ClearDepthStencilView(view, flags, depth, stencil, rect count, rects): the depth in XMM3
void WINAPI probe_clear_depth_stencil(Probe* self, std::uint64_t view, std::uint64_t flags, float depth,
                                      std::uint64_t stencil, std::uint64_t count, std::uint64_t rects) {
    record(51, self, {view, flags, std::bit_cast<std::uint32_t>(depth), stencil, count, rects}, _ReturnAddress());
    if (!self->open || !self->real) return;
    self->real->ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE{view}, D3D12_CLEAR_FLAGS(flags), depth,
                                      UINT8(stencil), UINT(count), reinterpret_cast<const D3D12_RECT*>(rects));
}

void** get_vtable() {
    static void** vtable = [] {
        static void* storage[kSlots];
        fill_slots<kSlots>(storage, [](auto i) { return reinterpret_cast<void*>(&probe_slot<decltype(i)::value>); });
        storage[51] = reinterpret_cast<void*>(&probe_clear_depth_stencil);
        storage[70] = reinterpret_cast<void*>(&probe_depth_bounds<70>);
        storage[109] = reinterpret_cast<void*>(&probe_depth_bounds<109>);
        return storage;
    }();
    return vtable;
}

HRESULT create(const std::uint32_t* desc, REFIID iid, void** out, ID3D12Device* device, void* allocator_word) {
    if (!out) return E_POINTER;
    auto* probe = new (std::nothrow) Probe{get_vtable(), {1}, 0, {}, {}, iid};
    if (!probe) return E_OUTOFMEMORY;
    probe->id = g_next_id.fetch_add(1, std::memory_order_relaxed);
    if (desc) std::memcpy(probe->desc, desc, sizeof(probe->desc));
    if (device) {
        auto type = static_cast<D3D12_COMMAND_LIST_TYPE>(probe->desc[0]);
        if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_COMPUTE &&
            type != D3D12_COMMAND_LIST_TYPE_COPY)
            type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        auto* allocator = allocator_proxy_real_allocator(allocator_word);
        if (!allocator) allocator = static_cast<ID3D12CommandAllocator*>(allocator_word);
        probe->allocator = allocator;
        if (allocator) allocator->AddRef();
        const HRESULT hr = device->CreateCommandList(0, type, allocator, nullptr, IID_PPV_ARGS(&probe->real));
        probe->open = SUCCEEDED(hr) && probe->real;
        if (FAILED(hr)) BT_WARN("console list", "%u: no PC list (0x%08lx)", probe->id, static_cast<unsigned long>(hr));
    }
    static std::atomic<bool> registered{false};
    if (mode() != Mode::on && !registered.exchange(true)) std::atexit([] { print_summary("exit"); });
    BT_INFO("list-probe", "device slot 73 -> probe list %u (%s, desc %08x %08x %08x %08x)\n",
                 probe->id, iid == kConsoleListIid ? "console list IID" : "IID_ID3D12GraphicsCommandList",
                 probe->desc[0], probe->desc[1], probe->desc[2], probe->desc[3]);
    *out = probe;
    return S_OK;
}
}  // namespace list_probe
}  // namespace xsd
}  // namespace rt::d3d12_xs
