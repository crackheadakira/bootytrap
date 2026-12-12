// DEBUG: residency and VA reports, BVH, table, draw-probe and copy snapshots.
#include "core/log.h"
#include "d3d12/vk/device.h"
#include "memory/readable.h"
#include "memory/descriptor_read.h"
#include "os/file.h"
#include "os/fault.h"
#include "os/thread.h"

namespace rt::d3d12 {
// ---- the diagnostic run (diag/diag_log.h) ----

namespace {
using rt::memory::ReadResult;
using rt::memory::Source;
using rt::memory::VaInfo;
using rt::memory::VaKind;

VaInfo classify_va(std::uint64_t va, std::uint64_t) {
    VaInfo info;
    info.va = va;
    {
        std::shared_lock lock(g_mirrors_mutex);
        if (const TitleMirror* found = find_title_mirror(va)) {
            const TitleMirror& m = *found;
            info.kind = VaKind::mirror;
            info.gpu = mirror_in_arena(m.mirror) ? Source::arena : Source::window_slot;
            info.base = m.va;
            info.size = m.size;
            return info;
        }
    }
    {
        std::lock_guard lock(g_title_arena_mutex);
        if (const auto it = g_title_arena_pages.find(va / (64 * 1024)); it != g_title_arena_pages.end()) {
            info.kind = it->second ? VaKind::title_arena_page : VaKind::title_arena_refused;
            info.gpu = it->second ? Source::arena : Source::none;
            return info;
        }
    }
    DeviceState* state = g_arena_state;
    if (state && state->context) {
        bootytrap::ResourceId id = 0;
        std::uint64_t start = 0, size = 0;
        if (state->context->buffer_resource_at(va, id, start, size)) {
            info.kind = VaKind::layer_buffer;
            info.gpu = Source::layer_resource;
            info.resource = reinterpret_cast<std::uint64_t>(reinterpret_cast<void*>(id));
            info.base = start;
            info.size = size;
            return info;
        }
    }
    if (state && va / DeviceState::Window::kBuffer < state->window.buffers.size()) {
        // Diagnostics only: the maps are read without their flush-side locks
        const auto& w = state->window;
        const std::uint64_t page = va & ~(DeviceState::Window::kPage - 1);
        const Source unbound = page < w.arena_bound ? Source::arena : Source::zeros;
        info.kind = w.direct.count(page)      ? VaKind::window_slab
                    : w.bound.count(page)     ? VaKind::window_bound
                    : w.cpu_pages.count(page) ? VaKind::window_cpu_page
                    : w.mapped.count(page)    ? VaKind::window_mapped
                                              : VaKind::window_unbound;
        info.gpu = info.kind == VaKind::window_slab        ? Source::title_slab
                   : info.kind == VaKind::window_bound    ? Source::window_slot
                   : info.kind == VaKind::window_cpu_page ? Source::title_cpu
                                                          : unbound;
        return info;
    }
    const bool title = rt::memory::readable(va, 1);
    info.kind = title ? VaKind::unbacked_title : VaKind::unbacked;
    return info;
}

ReadResult read_title_va(std::uint64_t va, void* out, std::size_t n) {
    // A table in a placed heap: the title's bytes, what the GPU reads where the heap is on slab pages (the arena's CPU
    // address and the heap's shadow both miss descriptors the title copies in raw, sp303/sp313)
    std::uint64_t heap_va = 0, heap_bytes = 0;
    const void* title = nullptr;
    if (diag_read_placed_title(va, out, n, &heap_va, &heap_bytes, &title)) return {Source::placed_heap_title, n, true};
    if (rt::os::fault::copy(out, reinterpret_cast<const void*>(va), n)) return {Source::title_cpu, n, true};
    return {};
}

ReadResult read_arena(std::uint64_t va, void* out, std::size_t n) {
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped || va + n > state->arena.size || !state->arena_backed(va, n)) return {};
    std::memcpy(out, state->arena.mapped + va, n);
    return {Source::arena, n, true};
}

const rt::memory::VaResolver kVaResolver{&classify_va, &read_title_va, &read_arena, &title_readable, &read_table_view};
// From the start: each answer checks for the arena's device itself, as the functions it replaced did
const bool kVaResolverSet = (rt::memory::set_va_resolver(&kVaResolver), true);
}  // namespace

// DEBUG: how much of the window's bound title memory the GPU reads as memory, and how much only backs textures; and
// how much of the mirrors is ever referenced (docs/sparse_gpu_va.md section 6). Lower bounds for "referenced": the
// descriptor scan looks at 16 descriptors a table and 4 MiB a buffer.
void residency_report() {
    DeviceState* state = g_arena_state;
    if (!state) return;
    constexpr std::uint64_t kPage = 0x10000;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> textures;
    rt::d3d12_xs::title_texture_ranges(textures);
    std::unordered_set<std::uint64_t> texture_pages;
    for (const auto& [va, size] : textures)
        for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage) texture_pages.insert(page);
    std::unordered_set<std::uint64_t> referenced;
    {
        std::lock_guard lock(g_referenced_mutex);
        referenced = g_referenced_pages;
    }
    std::uint64_t bound = 0, texture_only = 0, buffer_only = 0, both = 0, neither = 0;
    {
        std::lock_guard lock(state->window.bound_mutex);
        bound = state->window.bound_pages.size();
        for (const std::uint64_t page : state->window.bound_pages) {
            const bool t = texture_pages.count(page) != 0, r = referenced.count(page) != 0;
            (t && r ? both : t ? texture_only : r ? buffer_only : neither) += 1;
        }
    }
    std::uint64_t mirror_bytes = 0, mirror_referenced = 0;
    {
        std::shared_lock lock(g_mirrors_mutex);
        for (const auto& [va, m] : g_mirrors) {
            mirror_bytes += m.size;
            for (std::uint64_t page = m.va & ~(kPage - 1); page < m.va + m.size; page += kPage)
                mirror_referenced += referenced.count(page);
        }
    }
    const auto mib = [](std::uint64_t pages) { return (unsigned long long)(pages * 64 / 1024); };
    std::uint64_t gpu_count = 0, gpu_allocated = 0, gpu_footprint = 0;
    rt::d3d12_xs::gpu_texture_aliasing(gpu_count, gpu_allocated, gpu_footprint);
    BT_INFO("residency", "GPU-written textures at console addresses: %llu live, %llu MiB allocated, %llu MiB footprint\n",
            (unsigned long long)gpu_count, (unsigned long long)(gpu_allocated >> 20),
            (unsigned long long)(gpu_footprint >> 20));
    BT_INFO("residency", "window: %llu MiB bound to title memory: %llu MiB only under textures, %llu MiB read as "
            "buffers, %llu MiB both, %llu MiB neither | mirrors: %llu MiB, %llu MiB referenced | %llu MiB referenced "
            "in all, %zu texture ranges\n", mib(bound), mib(texture_only), mib(buffer_only), mib(both), mib(neither),
            (unsigned long long)(mirror_bytes >> 20), mib(mirror_referenced), mib(referenced.size()), textures.size());
}

// DEBUG: pages a replay asked for (gpu_markers::save_pages), as the GPU sees them, appended to the dump's index
void save_dump_pages(const std::string& dir, const std::vector<std::uint64_t>& pages) {
    DeviceState* state = g_arena_state;
    if (!state || !state->context) return;
    std::lock_guard lock(state->context->submit_mutex());
    std::FILE* index = std::fopen((dir + bootytrap::log::kSeparator + "dispatch.txt").c_str(), "a");
    if (!index) return;
    std::vector<std::uint32_t> gpu(DeviceState::Window::kPage / 4), cpu(gpu.size());
    for (const std::uint64_t page : pages) {
        char name[64];
        std::snprintf(name, sizeof(name), "%011llx.bin", (unsigned long long)page);
        std::FILE* f = std::fopen((dir + bootytrap::log::kSeparator + name).c_str(), "wb");
        if (!f) continue;
        // A placed heap bound to the title's slab pages: the GPU reads those, not the arena's copy (cap2: the served
        // heap pages were all zero), as dump_hung_dispatch reads its tables; read first, without diag_view's BAR read
        std::string where;
        if (rt::memory::read_table(page, gpu.data(), DeviceState::Window::kPage, rt::memory::TableSide::placed_title)
                .complete)
            where = "placed heap (title)";
        else
            where = state->diag_view(page, gpu.data(), cpu.data(), DeviceState::Window::kPage);
        std::fwrite(gpu.data(), 1, DeviceState::Window::kPage, f);
        std::fclose(f);
        std::fprintf(index, "range %011llx %llx %s %s (asked for by the replay)\n", (unsigned long long)page,
                     (unsigned long long)DeviceState::Window::kPage, name, where.c_str());
    }
    std::fclose(index);
}

namespace vkd {
// DEBUG (BOOTYTRAP_BVH_SNAPSHOT=1, with the markers): each bvh/LeafRehydration dispatch's leaf geometry indices as
// the GPU reads them, copied on the GPU just before it, next to the title's bytes at submit. LeafRehydration
// (bvh/disasm/LeafRehydration.s): root table at s[0:1] (low 40 bits); Source = qword root+0x4c, records = qword
// root+0x5c (D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC, 0x30 each); leaf i of group g has a 24-bit geometry index at
// Source + dword root+0xc + g * 0x20000 + 3 * (i % 0x800), g = i / 0x800, for i < dword root+0x2c. An index past the
// record count is what sent sp143's lane to a garbage transform pointer.
// Each Source LeafRehydration was dispatched on: how often, and the last list and command
struct SourceSeen {
    std::uint32_t times = 0;
    std::uint64_t serial = 0;
    std::uint32_t command = 0;
};
struct BvhSnapshot {
    std::uint64_t serial = 0;
    std::uint32_t slot = 0, command = 0;
    std::uint64_t source = 0, records = 0, bytes = 0;
    std::uint32_t leaf_offset = 0, leaves = 0, descs = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    const std::uint8_t* gpu = nullptr;
    std::vector<std::uint8_t> cpu;  // the title's bytes at submit, as diag_view reads them (CPU side)
    std::vector<std::string> kinds; // diag_view's name of each 64 KiB page at submit
    bool fspx = false;              // fspx/7899cf05: its per-group 24-byte records, not leaf indices
    std::uint64_t record_v[2] = {}; // the records' V# and the constant buffer's V# base, for the report
    std::uint32_t cb0 = 0;          // the constant buffer's first dword: the records' byte offset
    SourceSeen before;              // LeafRehydration on this Source earlier in the run
    std::uint32_t header0 = 0;      // the header's first dword (bit 24: still dehydrated) as the GPU sees it at submit
    std::int64_t ns = 0;            // when it was recorded
};
std::mutex g_bvh_snaps_mutex;
std::vector<BvhSnapshot> g_bvh_snaps;
std::mutex g_bvh_seen_mutex;
std::unordered_map<std::uint64_t, SourceSeen> g_bvh_seen;

bool bvh_snapshot_on() { return sw::get(sw::BVH_SNAPSHOT); }

void bvh_snapshot_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs, std::uint32_t slot,
                         std::uint32_t command) {
    DeviceState* state = g_arena_state;
    if (!state || !bvh_snapshot_on()) return;
    const std::string name = bootytrap::gpu_markers::pipeline_name(pipeline);
    if (name.rfind("fspx/7899cf05", 0) == 0) {
        // fspx/7899cf05 (disasm): s4 = a V# table, the constant buffer's V# at s4 + 0x20 and its dword 0 the records'
        // byte offset; the records' V# at s7 + s6 * 32; workgroup g reads 24 bytes at offset (cb0 & ~3) + g * 24
        BvhSnapshot s;
        s.fspx = true;
        std::uint32_t g[4] = {}, c[4] = {};
        state->diag_view(std::uint64_t(sgprs[4]) + 0x20, g, c, 16);
        const std::uint64_t cbuf = g[0] | (std::uint64_t(g[1] & 0xffff) << 32);
        state->diag_view(std::uint64_t(sgprs[7]) + std::uint64_t(sgprs[6]) * 32, g, c, 16);
        const std::uint64_t rec = g[0] | (std::uint64_t(g[1] & 0xffff) << 32);
        state->diag_view(cbuf, g, c, 4);
        s.cb0 = g[0];
        s.record_v[0] = rec;
        s.record_v[1] = cbuf;
        s.source = rec + (s.cb0 & ~3u);
        s.bytes = 4096ull * 24;  // the group count is only known on the GPU: room for 4096 groups
        {
            std::lock_guard records(bootytrap::gpu_markers::records_mutex);
            s.serial = slot < bootytrap::gpu_markers::kSlots ? bootytrap::gpu_markers::records[slot].serial : 0;
        }
        s.slot = slot;
        s.command = command;
        const VkDeviceSize in = s.source % DeviceState::Window::kBuffer;
        const std::size_t index = std::size_t(s.source / DeviceState::Window::kBuffer);
        if (!rec || index >= state->window.buffers.size() || in + s.bytes > DeviceState::Window::kBuffer) {
            BT_WARN("bvh snapshot", "fspx records: V# base 0x%llx cb 0x%llx cb0 0x%x: outside the window\n",
                    (unsigned long long)rec, (unsigned long long)cbuf, s.cb0);
            return;
        }
        void* mapped = nullptr;
        if (!bootytrap::gpu_markers::make_host_buffer(s.bytes, s.buffer, s.memory, mapped)) return;
        s.gpu = static_cast<const std::uint8_t*>(mapped);
        s.cpu.resize(s.bytes);
        std::vector<std::uint32_t> gpu_page(DeviceState::Window::kPage / 4);
        for (std::uint64_t at = 0; at < s.bytes; at += DeviceState::Window::kPage)
            s.kinds.push_back(state->diag_view(s.source + at, gpu_page.data(),
                                               reinterpret_cast<std::uint32_t*>(s.cpu.data() + at),
                                               std::size_t(std::min<std::uint64_t>(DeviceState::Window::kPage, s.bytes - at))));
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 0, 1, &before, 0, nullptr, 0, nullptr);
        const VkBufferCopy region{in, 0, s.bytes};
        bootytrap::gpu_markers::copy_buffer(cb, state->window.buffers[index], s.buffer, 1, &region);
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 1, &after, 0, nullptr, 0, nullptr);
        std::lock_guard lock(g_bvh_snaps_mutex);
        g_bvh_snaps.push_back(std::move(s));
        return;
    }
    if (name != "bvh/LeafRehydration") return;
    const std::uint64_t root = sgprs[0] | (std::uint64_t(sgprs[1] & 0xff) << 32);
    std::uint32_t gpu_root[0x20] = {}, cpu_root[0x20] = {};
    state->diag_view(root, gpu_root, cpu_root, sizeof(gpu_root));
    BvhSnapshot s;
    s.ns = bootytrap::stats::now_ns();
    s.source = gpu_root[0x4c / 4] | (std::uint64_t(gpu_root[0x50 / 4]) << 32);
    s.records = gpu_root[0x5c / 4] | (std::uint64_t(gpu_root[0x60 / 4]) << 32);
    s.leaf_offset = gpu_root[0x0c / 4];
    s.leaves = gpu_root[0x2c / 4];
    s.descs = rt::d3d12_xs::bvh_record_count(s.records);
    const std::uint64_t groups = (std::uint64_t(s.leaves) + 0x7ff) / 0x800;
    s.bytes = std::min<std::uint64_t>(s.leaf_offset + groups * 0x20000, 64ull << 20);
    s.bytes = (s.bytes + 0xffff) & ~0xffffull;
    {
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        s.serial = slot < bootytrap::gpu_markers::kSlots ? bootytrap::gpu_markers::records[slot].serial : 0;
    }
    s.slot = slot;
    s.command = command;
    if (s.source) {
        std::lock_guard seen(g_bvh_seen_mutex);
        SourceSeen& e = g_bvh_seen[s.source];
        s.before = e;
        ++e.times;
        e.serial = s.serial;
        e.command = command;
        std::uint32_t g[2] = {}, c[2] = {};
        state->diag_view(s.source, g, c, 4);
        s.header0 = g[0];
    }
    if (!s.source || !s.leaves || !s.bytes) {
        BT_WARN("bvh snapshot", "list %llu command %u: root 0x%llx gives no Source (0x%llx) or leaves (%u)\n",
                (unsigned long long)s.serial, command, (unsigned long long)root, (unsigned long long)s.source,
                s.leaves);
        return;
    }
    // The bytes as the GPU's buffers hold them at the Source VA (the window buffer that VA falls in)
    const VkDeviceSize in = s.source % DeviceState::Window::kBuffer;
    const std::size_t index = std::size_t(s.source / DeviceState::Window::kBuffer);
    if (index >= state->window.buffers.size() || in + s.bytes > DeviceState::Window::kBuffer) {
        BT_WARN("bvh snapshot", "Source 0x%llx + 0x%llx is outside the window buffers\n", (unsigned long long)s.source,
                (unsigned long long)s.bytes);
        return;
    }
    void* mapped = nullptr;
    if (!bootytrap::gpu_markers::make_host_buffer(s.bytes, s.buffer, s.memory, mapped)) return;
    s.gpu = static_cast<const std::uint8_t*>(mapped);
    // The title's bytes now and the kind of each page, read on the CPU at submit
    s.cpu.resize(s.bytes);
    std::vector<std::uint32_t> gpu_page(DeviceState::Window::kPage / 4);
    for (std::uint64_t at = 0; at < s.bytes; at += DeviceState::Window::kPage)
        s.kinds.push_back(state->diag_view(s.source + at, gpu_page.data(),
                                           reinterpret_cast<std::uint32_t*>(s.cpu.data() + at),
                                           std::size_t(std::min<std::uint64_t>(DeviceState::Window::kPage, s.bytes - at))));
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                             &before, 0, nullptr, 0, nullptr);
    const VkBufferCopy region{in, 0, s.bytes};
    bootytrap::gpu_markers::copy_buffer(cb, state->window.buffers[index], s.buffer, 1, &region);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};  // the dispatch rewrites Source in place: not before
    after.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                             1, &after, 0, nullptr, 0, nullptr);
    std::lock_guard lock(g_bvh_snaps_mutex);
    g_bvh_snaps.push_back(std::move(s));
}
constexpr std::uint64_t kTableRing = 64ull << 20;
std::mutex g_table_snaps_mutex;
std::deque<TableSnapshot> g_table_snaps;
VkBuffer g_table_ring = VK_NULL_HANDLE;
VkDeviceMemory g_table_ring_memory = VK_NULL_HANDLE;
const std::uint8_t* g_table_ring_mapped = nullptr;
std::uint64_t g_table_ring_at = 0;

const std::vector<std::string>& table_snapshot_prefixes() {
    static const std::vector<std::string> prefixes = [] {
        std::vector<std::string> out;
        for (std::string rest = sw::get(sw::TABLE_SNAPSHOT); !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    return prefixes;
}

void table_snapshot_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs, std::uint32_t slot,
                           std::uint32_t command) {
    DeviceState* state = g_arena_state;
    if (!state || slot >= bootytrap::gpu_markers::kSlots) return;
    const std::string name = bootytrap::gpu_markers::pipeline_name(pipeline);
    const auto& prefixes = table_snapshot_prefixes();
    if (std::none_of(prefixes.begin(), prefixes.end(), [&](const std::string& filter) {
            if (filter.front() == '~')
                return filter.size() > 1 && name.find(std::string_view(filter).substr(1)) != std::string::npos;
            return name.starts_with(filter);
        }))
        return;
    std::array<std::int32_t, 32> extents{};
    const bool extents_known = pipeline_table_extents(reinterpret_cast<const void*>(pipeline), extents);
    std::uint64_t serial = 0;
    {
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        serial = bootytrap::gpu_markers::records[slot].serial;
    }
    std::lock_guard lock(g_table_snaps_mutex);
    if (!g_table_ring) {
        void* mapped = nullptr;
        if (!bootytrap::gpu_markers::make_host_buffer(kTableRing, g_table_ring, g_table_ring_memory, mapped)) return;
        g_table_ring_mapped = static_cast<const std::uint8_t*>(mapped);
    }
    std::vector<VkBufferCopy> regions;
    std::vector<std::size_t> buffers;
    const bool resolve = name.find("_CS_RaytracingResolve_") != std::string::npos;
    const bool skin_resolve = name.find("ped_standard_skin_CS_RaytracingResolve_") != std::string::npos;
    // rt2 selectors reached 129358 at a 32-byte stride. Capture the full 17-bit index span for
    // this variant. Other resolves keep the small snapshot so they do not evict the large copy.
    constexpr std::uint64_t skin_indexed_bytes = (1ull << 17) * 32;
    for (int i = 0; i < 16; ++i) {
        const std::uint64_t table = sgprs[i];
        if (table < 0x10000 || table % 16) continue;
        // The indexed descriptor table base can be carried through scalar arithmetic before use.
        std::uint64_t minimum = 0;
        if (resolve && i == 4) minimum = 0x490;
        if (resolve && i == 10) minimum = skin_resolve ? skin_indexed_bytes : 0x10000;
        if (extents_known && !extents[i] && !minimum) continue;
        const std::uint64_t reach = !extents_known ? 0x100 : extents[i] < 0 ? 0x10000
                                   : std::max<std::uint64_t>(0x100, std::uint64_t(extents[i]));
        const std::uint64_t bytes = std::max(reach, minimum);
        const std::size_t index = std::size_t(table / DeviceState::Window::kBuffer);
        const VkDeviceSize in = table % DeviceState::Window::kBuffer;
        if (index >= state->window.buffers.size() || in + bytes > DeviceState::Window::kBuffer) continue;
        if (g_table_ring_at + bytes > kTableRing) g_table_ring_at = 0;
        const std::uint64_t at = g_table_ring_at;
        g_table_ring_at += (bytes + 255) & ~255ull;
        while (!g_table_snaps.empty()) {  // the oldest entries the new one overwrites
            const TableSnapshot& o = g_table_snaps.front();
            if (o.offset + o.bytes <= at || o.offset >= at + bytes) break;
            g_table_snaps.pop_front();
        }
        g_table_snaps.push_back({serial, command, table, bytes, at});
        regions.push_back({in, at, bytes});
        buffers.push_back(index);
    }
    if (regions.empty()) return;
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                             &before, 0, nullptr, 0, nullptr);
    for (std::size_t k = 0; k < regions.size(); ++k)
        bootytrap::gpu_markers::copy_buffer(cb, state->window.buffers[buffers[k]], g_table_ring, 1, &regions[k]);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                             1, &after, 0, nullptr, 0, nullptr);
}

// The snapshots of one dispatch, (va, bytes) and their bytes
std::vector<std::pair<TableSnapshot, std::vector<std::uint8_t>>> table_snapshots_of(std::uint64_t serial,
                                                                                     std::uint32_t command) {
    std::vector<std::pair<TableSnapshot, std::vector<std::uint8_t>>> out;
    std::lock_guard lock(g_table_snaps_mutex);
    for (const TableSnapshot& t : g_table_snaps)
        if (t.serial == serial && t.command == command)
            out.push_back({t, std::vector<std::uint8_t>(g_table_ring_mapped + t.offset,
                                                        g_table_ring_mapped + t.offset + t.bytes)});
    return out;
}

// DEBUG (BOOTYTRAP_DRAW_PROBE_DUMP): image ID (what a T# names a texture by) -> the resource, for dumping the textures
// a probed draw samples
std::mutex g_image_ids_mutex;
std::unordered_map<std::uint64_t, ID3D12Resource*> g_image_ids;

// DEBUG (BOOTYTRAP_DRAW_PROBE=<part of a pipeline name>[,...]): for the draws whose pipeline name contains one of the
// parts, at most one every 2 s and 12 in all, the user SGPRs; for each that looks like a 32-bit pointer, and each pair
// that looks like a 64-bit one, the first 256 bytes the CPU sees there and, where those start with a buffer descriptor,
// 256 bytes at its base. The same ranges are copied through the GPU window and compared 2 s later.
struct DrawProbeRange {
    std::string label;
    std::uint64_t va = 0;
    std::uint64_t at = 0;  // in the ring
    std::vector<std::uint8_t> cpu;
    std::chrono::steady_clock::time_point when;
};
std::mutex g_draw_probe_mutex;
std::vector<DrawProbeRange> g_draw_probe_pending;
VkBuffer g_draw_probe_ring = VK_NULL_HANDLE;
VkDeviceMemory g_draw_probe_ring_memory = VK_NULL_HANDLE;
const std::uint8_t* g_draw_probe_ring_mapped = nullptr;
std::uint64_t g_draw_probe_ring_at = 0;
constexpr std::uint64_t kDrawProbeRing = 1u << 20;
// Bytes each probed range covers; BOOTYTRAP_DRAW_PROBE_BYTES (a multiple of 16, up to 64 KiB) raises it for shaders
// that read constants far into a buffer (the sky's, sp303: up to +0x91c)
const std::uint64_t kDrawProbeBytes =
    std::clamp<std::uint64_t>(sw::get(sw::DRAW_PROBE_BYTES) & ~std::uint64_t(15), 256, 64u << 10);

const std::vector<std::string>& draw_probe_parts() {
    static const std::vector<std::string> parts = [] {
        std::vector<std::string> out;
        for (std::string rest = sw::get(sw::DRAW_PROBE); !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    return parts;
}

std::string probe_words(const std::uint8_t* bytes, std::size_t n) {
    std::string out;
    char w[12];
    for (std::size_t i = 0; i + 4 <= n; i += 4) {
        std::uint32_t x = 0;
        std::memcpy(&x, bytes + i, 4);
        std::snprintf(w, sizeof(w), "%s%08x", out.empty() ? "" : " ", x);
        out += w;
    }
    return out;
}

// The CPU's bytes at a console VA: title memory, or a title-placed descriptor heap's own bytes
rt::memory::ReadResult probe_cpu_read(std::uint64_t va, std::vector<std::uint8_t>& out) {
    out.assign(kDrawProbeBytes, 0);
    if (va < 0x10000) return {};
    return rt::memory::read_title(va, out.data(), out.size());
}

// BOOTYTRAP_MESH_CAPTURE=1: a probed draw also gets a buffer's address in user-data slots 30-31, where a mesh shader
// translated to capture (a debug build of the translator) writes what workgroup 0's lanes output, 16 words a lane
VkBuffer g_mesh_capture = VK_NULL_HANDLE;
VkDeviceMemory g_mesh_capture_memory = VK_NULL_HANDLE;
std::uint32_t* g_mesh_capture_words = nullptr;
VkDeviceAddress g_mesh_capture_address = 0;
bool g_mesh_capture_pending = false;
std::chrono::steady_clock::time_point g_mesh_capture_when;
constexpr std::size_t kMeshCaptureWords = 128 * 16;

void log_mesh_capture() {
    unsigned written = 0;
    for (std::size_t lane = 0; lane < 128; ++lane) {
        const std::uint32_t* w = g_mesh_capture_words + lane * 16;
        if (w[11] != 0xC0FFEE) continue;
        ++written;
        float pos[4];
        std::memcpy(pos, w + 4, sizeof(pos));
        if (lane < 40 || lane == 127)
            BT_INFO("mesh capture", "  lane %3u counts 0x%08x vtx %u prim %u pos (%g, %g, %g, %g) prim 0x%08x = %u %u %u%s "
                    "nv %u np %u\n", w[0], w[1], w[2], w[3], pos[0], pos[1], pos[2], pos[3], w[8], w[8] & 0x1ff,
                    (w[8] >> 10) & 0x1ff, (w[8] >> 20) & 0x1ff, (w[8] >> 31) ? " culled" : "", w[9], w[10]);
    }
    BT_INFO("mesh capture", "%u lanes wrote their outputs\n", written);
}

std::uint64_t draw_probe_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs) {
    DeviceState* state = g_arena_state;
    if (!state) return 0;
    const std::string name = bootytrap::gpu_markers::pipeline_name(pipeline);
    const auto& parts = draw_probe_parts();
    if (std::none_of(parts.begin(), parts.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; }))
        return 0;
    std::lock_guard lock(g_draw_probe_mutex);
    const auto now = std::chrono::steady_clock::now();
    if (g_mesh_capture_pending && now - g_mesh_capture_when >= std::chrono::seconds(2)) {
        log_mesh_capture();
        g_mesh_capture_pending = false;
    }
    // The buffer descriptors in the GPU's copy of a table (whose CPU side can read as zeros: sp267), probed below
    std::vector<std::pair<std::string, std::uint64_t>> follow;
    // The GPU's view of earlier probes, once their command buffers have long finished
    for (auto it = g_draw_probe_pending.begin(); it != g_draw_probe_pending.end();) {
        if (now - it->when < std::chrono::seconds(2)) {
            ++it;
            continue;
        }
        const std::uint8_t* gpu = g_draw_probe_ring_mapped + it->at;
        if (it->label.find("V#") == std::string::npos) {
            for (std::size_t at = 0; at + 16 <= it->cpu.size(); at += 16) {
                std::uint32_t w[4];
                std::memcpy(w, gpu + at, 16);
                const std::uint64_t base = w[0] | (std::uint64_t(w[1] & 0xFFFF) << 32);
                if (base < 0x10000 || base % 4 || !w[2] || !w[3]) continue;
                char tag[48];
                std::snprintf(tag, sizeof(tag), "->gpuV#@0x%zx", at);
                follow.push_back({it->label + tag, base});
                if (w[2] > 0x190) follow.push_back({it->label + tag + "+0x190", base + 0x190});
            }
        }
        if (std::memcmp(gpu, it->cpu.data(), it->cpu.size()) == 0)
            BT_INFO("draw probe", "  %s 0x%llx: GPU same\n", it->label.c_str(), (unsigned long long)it->va);
        else
            BT_INFO("draw probe", "  %s 0x%llx: GPU %s\n", it->label.c_str(), (unsigned long long)it->va,
                    probe_words(gpu, it->cpu.size()).c_str());
        it = g_draw_probe_pending.erase(it);
    }
    static int probes = 0;
    static auto last = now - std::chrono::seconds(10);
    const bool new_draw = probes < 12 && now - last >= std::chrono::seconds(2);
    if (!new_draw && follow.empty()) return 0;
    if (new_draw) {
        ++probes;
        last = now;
    }
    if (!g_draw_probe_ring) {
        void* mapped = nullptr;
        if (!bootytrap::gpu_markers::make_host_buffer(kDrawProbeRing, g_draw_probe_ring, g_draw_probe_ring_memory,
                                                      mapped))
            return 0;
        g_draw_probe_ring_mapped = static_cast<const std::uint8_t*>(mapped);
    }
    // BOOTYTRAP_DRAW_PROBE_DUMP=1: the first probed draw's ranges as files, and the textures its tables name (by T#)
    // dumped 2 s later, under <capture dir>\drawprobe, for running the shader offline with its real inputs
    static const std::string dump_dir = [] {
        const std::string& on = sw::get(sw::DRAW_PROBE_DUMP);
        const std::string& c = sw::get(sw::CAPTURE_DIR);
        if ((on[0] != '1' && on != "all") || c.empty()) return std::string();
        const std::string d = c + bootytrap::log::kSeparator + "drawprobe";
        rt::os::make_dir(c);
        rt::os::make_dir(d);
        return d;
    }();
    // =1: the first probed draw; =all: every probed draw, each into drawprobe\p<n>
    static const bool dump_all = sw::get(sw::DRAW_PROBE_DUMP) == "all";
    const bool dumping = new_draw && (probes == 1 || dump_all) && !dump_dir.empty();
    const std::string dump_to = [&] {
        if (!dumping || !dump_all) return dump_dir;
        const std::string d = dump_dir + bootytrap::log::kSeparator + "p" + std::to_string(probes);
        rt::os::make_dir(d);
        return d;
    }();
    const auto file_name = [](std::string label) {
        for (char& ch : label)
            if (!std::isalnum(static_cast<unsigned char>(ch))) ch = '_';
        return label;
    };
    std::vector<std::pair<std::string, std::uint64_t>> targets;
    if (new_draw)
        BT_INFO("draw probe", "draw %d of %s: sgprs %s\n", probes, name.substr(0, 120).c_str(),
                probe_words(reinterpret_cast<const std::uint8_t*>(sgprs), 32 * 4).c_str());
    for (int i = 0; i < 32 && new_draw; ++i) {
        if (sgprs[i] >= 0x10000 && sgprs[i] % 4 == 0) targets.push_back({"s" + std::to_string(i), sgprs[i]});
        const std::uint64_t pair = sgprs[i] | (std::uint64_t(i < 31 ? sgprs[i + 1] : 0) << 32);
        if (i < 31 && sgprs[i + 1] && (sgprs[i + 1] & 0xFFFF0000u) == 0 && pair % 4 == 0)
            targets.push_back({"s" + std::to_string(i) + ":s" + std::to_string(i + 1), pair});
    }
    std::vector<VkBufferCopy> regions;
    std::vector<std::size_t> buffers;
    const auto probe = [&](const std::string& label, std::uint64_t va) {
        DrawProbeRange r;
        r.label = label;
        r.va = va;
        r.when = now;
        // Memory the CPU cannot read is still compared: the GPU side then shows what the shader gets there
        const rt::memory::ReadResult cpu_read = probe_cpu_read(va, r.cpu);
        const bool cpu_ok = cpu_read.complete;
        if (dumping && cpu_ok) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "_%llx.bin", (unsigned long long)va);
            const std::string file = dump_to + bootytrap::log::kSeparator + file_name(label) + nm;
            if (std::FILE* f = std::fopen(file.c_str(), "wb")) {
                std::fwrite(r.cpu.data(), 1, r.cpu.size(), f);
                std::fclose(f);
            }
        }
        if (cpu_ok)
            BT_INFO("draw probe", "  %s 0x%llx: CPU (%s) %s\n", label.c_str(), (unsigned long long)va,
                    rt::memory::source_name(cpu_read.source), probe_words(r.cpu.data(), r.cpu.size()).c_str());
        else
            BT_INFO("draw probe", "  %s 0x%llx: CPU cannot read\n", label.c_str(), (unsigned long long)va);
        const std::size_t index = std::size_t(va / DeviceState::Window::kBuffer);
        const VkDeviceSize in = va % DeviceState::Window::kBuffer;
        if (index < state->window.buffers.size() && in + kDrawProbeBytes <= DeviceState::Window::kBuffer) {
            if (g_draw_probe_ring_at + kDrawProbeBytes > kDrawProbeRing) g_draw_probe_ring_at = 0;
            r.at = g_draw_probe_ring_at;
            g_draw_probe_ring_at += kDrawProbeBytes;
            regions.push_back({in, r.at, kDrawProbeBytes});
            buffers.push_back(index);
            if (!cpu_ok) r.cpu.assign(kDrawProbeBytes, 0xEE);  // never equal: the GPU words are always printed
            g_draw_probe_pending.push_back(r);
        } else {
            BT_INFO("draw probe", "  %s 0x%llx: outside the GPU window (%zu buffers of 0x%llx)\n", label.c_str(),
                    (unsigned long long)va, state->window.buffers.size(),
                    (unsigned long long)DeviceState::Window::kBuffer);
        }
        return cpu_ok ? r.cpu : std::vector<std::uint8_t>{};
    };
    for (const auto& [label, va] : follow) probe(label, va);
    for (const auto& [label, va] : targets) {
        const std::vector<std::uint8_t> cpu = probe(label, va);
        // The textures this table names, read back on a worker after 2 s (a readback here would wait on the queue the
        // replay is filling)
        for (std::size_t at = 0; dumping && at + 32 <= cpu.size(); at += 32) {
            bootytrap::gfx10::ImageWords t{};
            std::memcpy(t.data(), cpu.data() + at, 32);
            bootytrap::gfx10::Image image{};
            if (!bootytrap::gfx10::decode(t, image)) continue;
            ID3D12Resource* res = nullptr;
            {
                std::lock_guard ids(g_image_ids_mutex);
                if (auto it = g_image_ids.find(image.address); it != g_image_ids.end()) res = it->second;
                if (res) res->AddRef();
            }
            char nm[160];
            std::snprintf(nm, sizeof nm, "%s%ctex_%s_0x%zx_%llx_fmt%u_%ux%u.raw", dump_to.c_str(),
                          bootytrap::log::kSeparator, file_name(label).c_str(),
                          at, (unsigned long long)image.address, image.format, image.width, image.height);
            if (!res) {
                BT_INFO("draw probe", "  %s +0x%zx T# image 0x%llx: no resource with that ID\n", label.c_str(), at,
                        (unsigned long long)image.address);
                continue;
            }
            std::thread([res, file = std::string(nm)] { rt::os::name_this_thread("bt-vk-diag");
                std::this_thread::sleep_for(std::chrono::seconds(2));
                std::string summary;
                diag_dump_resource(res, file, summary);
                BT_INFO("draw probe", "  texture dump %s: %s\n", file.c_str(), summary.c_str());
                res->Release();
            }).detach();
        }
        // Every buffer descriptor (V#) in it, 16 bytes apart: base in word 0 and word 1's low 16 bits, records in
        // word 2; its first bytes, and those from 0x190 (a mesh shader's matrix at 0x1d0, sp266)
        for (std::size_t at = 0; at + 16 <= cpu.size(); at += 16) {
            std::uint32_t w[4];
            std::memcpy(w, cpu.data() + at, 16);
            const std::uint64_t base = w[0] | (std::uint64_t(w[1] & 0xFFFF) << 32);
            if (base < 0x10000 || base % 4 || !w[2] || !w[3]) continue;
            char tag[48];
            std::snprintf(tag, sizeof(tag), "->V#@0x%zx", at);
            probe(label + tag, base);
            if (w[2] > 0x190) probe(label + tag + "+0x190", base + 0x190);
        }
    }
    std::uint64_t capture = 0;
    static const bool mesh_capture = sw::get(sw::MESH_CAPTURE);
    if (new_draw && mesh_capture && !g_mesh_capture_pending) {
        if (!g_mesh_capture) {
            void* mapped = nullptr;
            if (!bootytrap::gpu_markers::make_host_buffer(kMeshCaptureWords * 4, g_mesh_capture, g_mesh_capture_memory,
                                                          mapped, &g_mesh_capture_address))
                g_mesh_capture_address = 0;
            g_mesh_capture_words = static_cast<std::uint32_t*>(mapped);
        }
        if (g_mesh_capture_address) {
            std::memset(g_mesh_capture_words, 0xAB, kMeshCaptureWords * 4);
            g_mesh_capture_pending = true;
            g_mesh_capture_when = now;
            capture = g_mesh_capture_address;
            BT_INFO("mesh capture", "draw %d captures workgroup 0's outputs\n", probes);
        }
    }
    if (regions.empty()) return capture;
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                             &before, 0, nullptr, 0, nullptr);
    for (std::size_t k = 0; k < regions.size(); ++k)
        bootytrap::gpu_markers::copy_buffer(cb, state->window.buffers[buffers[k]], g_draw_probe_ring, 1, &regions[k]);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    after.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                             1, &after, 0, nullptr, 0, nullptr);
    return capture;
}

// Every buffer copy the replay recorded lately: where from, where to, and what its source pages were at submit
struct CopyRecord {
    std::uint64_t serial = 0;
    std::uint32_t command = 0;
    std::uint64_t src = 0, dst = 0, size = 0;
    std::vector<std::string> src_kinds;  // one per 64 KiB source page, up to 16
};
std::mutex g_copy_records_mutex;
std::deque<CopyRecord> g_copy_records;

void copy_snapshot_record(std::uint64_t src, std::uint64_t dst, std::uint64_t size, std::uint32_t slot,
                          std::uint32_t command) {
    DeviceState* state = g_arena_state;
    if (!state || !size) return;
    CopyRecord r;
    {
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        r.serial = slot < bootytrap::gpu_markers::kSlots ? bootytrap::gpu_markers::records[slot].serial : 0;
    }
    r.command = command;
    r.src = src;
    r.dst = dst;
    r.size = size;
    std::uint32_t g[4], c[4];
    for (std::uint64_t at = src & ~0xffffull; at < src + size && r.src_kinds.size() < 16; at += 0x10000)
        r.src_kinds.push_back(state->diag_view(std::max(at, src), g, c, 4));
    std::lock_guard lock(g_copy_records_mutex);
    g_copy_records.push_back(std::move(r));
    if (g_copy_records.size() > 65536) g_copy_records.pop_front();
}

// The latest copy that wrote `va`, before command `command` of list `serial`
bool copy_into(std::uint64_t va, std::uint64_t serial, std::uint32_t command, CopyRecord& out) {
    std::lock_guard lock(g_copy_records_mutex);
    for (auto it = g_copy_records.rbegin(); it != g_copy_records.rend(); ++it) {
        if (it->serial == serial && it->command >= command) continue;
        if (it->dst <= va && va < it->dst + it->size) {
            out = *it;
            return true;
        }
    }
    return false;
}

std::uint32_t leaf_index(const std::uint8_t* bytes, std::uint64_t size, std::uint64_t at) {
    if (at + 3 > size) return ~0u;
    return bytes[at] | (bytes[at + 1] << 8) | (bytes[at + 2] << 16);
}

void fspx_records_report(const BvhSnapshot& s, const char* when) {
    std::uint32_t groups[3] = {};
    bool known = false;
    {
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        known = bootytrap::gpu_markers::captured_args(s.serial, s.command, groups);
    }
    const std::uint64_t n = std::min<std::uint64_t>(known ? groups[0] : 4096, s.bytes / 24);
    const auto* g = reinterpret_cast<const std::uint32_t*>(s.gpu);
    const auto* c = reinterpret_cast<const std::uint32_t*>(s.cpu.data());
    std::uint32_t lo[6], hi[6];
    for (int k = 0; k < 6; ++k) lo[k] = ~0u, hi[k] = 0;
    std::uint64_t differ = 0;
    for (std::uint64_t i = 0; i < n; ++i)
        for (int k = 0; k < 6; ++k) {
            lo[k] = std::min(lo[k], g[i * 6 + k]);
            hi[k] = std::max(hi[k], g[i * 6 + k]);
            differ += g[i * 6 + k] != c[i * 6 + k];
        }
    static std::atomic<unsigned> told{0};
    if (told.fetch_add(1) >= 24) return;
    BT_WARN("bvh snapshot", "%s: list %llu command %u fspx/7899cf05: %llu groups%s; records V# 0x%llx + cb0 0x%x (cb at "
            "0x%llx) = 0x%llx, page at submit: %s; %llu dwords differ from the CPU view at submit\n", when,
            (unsigned long long)s.serial, s.command, (unsigned long long)n, known ? "" : " (group count unknown)",
            (unsigned long long)s.record_v[0], s.cb0, (unsigned long long)s.record_v[1], (unsigned long long)s.source,
            s.kinds.empty() ? "?" : s.kinds.front().c_str(), (unsigned long long)differ);
    BT_WARN("bvh snapshot", "  dword ranges: [0] %08x..%08x [1] %08x..%08x [2] %08x..%08x [3] %08x..%08x [4] %08x..%08x "
            "[5] %08x..%08x\n", lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3], lo[4], hi[4], lo[5], hi[5]);
    for (std::uint64_t i = 0; i < n && i < 6; ++i)
        BT_WARN("bvh snapshot", "  group %llu: %08x %08x %08x %08x %08x %08x\n", (unsigned long long)i, g[i * 6],
                g[i * 6 + 1], g[i * 6 + 2], g[i * 6 + 3], g[i * 6 + 4], g[i * 6 + 5]);
}

void bvh_snapshot_report(const BvhSnapshot& s, const char* when) {
    if (s.fspx) {
        fspx_records_report(s, when);
        return;
    }
    std::uint64_t bad_gpu = 0, bad_cpu = 0, differ = 0;
    std::uint32_t first_bad = ~0u, first_gpu = 0, first_cpu = 0;
    std::map<std::uint64_t, std::uint64_t> differ_pages;  // page offset -> leaves whose index differs
    for (std::uint32_t i = 0; i < s.leaves; ++i) {
        const std::uint64_t at = s.leaf_offset + std::uint64_t(i / 0x800) * 0x20000 + 3ull * (i % 0x800);
        const std::uint32_t g = leaf_index(s.gpu, s.bytes, at), c = leaf_index(s.cpu.data(), s.bytes, at);
        const bool gb = s.descs ? g >= s.descs : g == ~0u, cb = s.descs ? c >= s.descs : c == ~0u;
        bad_gpu += gb;
        bad_cpu += cb;
        if (g != c) {
            ++differ;
            ++differ_pages[at & ~0xffffull];
        }
        if (gb && first_bad == ~0u) {
            first_bad = i;
            first_gpu = g;
            first_cpu = c;
        }
    }
    if (s.before.times)
        BT_WARN("bvh snapshot", "%s: list %llu command %u: Source 0x%llx REHYDRATED AGAIN: %u time(s) before, last in "
                "list %llu command %u; header word 0 at submit 0x%08x (bit 24 %s); %llu of %u indices out of range\n",
                when, (unsigned long long)s.serial, s.command, (unsigned long long)s.source, s.before.times,
                (unsigned long long)s.before.serial, s.before.command, s.header0,
                (s.header0 >> 24 & 1) ? "set: dehydrated" : "clear: already rehydrated", (unsigned long long)bad_gpu,
                s.leaves);
    if (!bad_gpu && !bad_cpu && !differ) {
        BT_INFO_FIRST(8, "bvh snapshot", "%s: list %llu command %u: Source 0x%llx, %u leaves, %u records: all indices "
                      "valid, GPU = title\n", when, (unsigned long long)s.serial, s.command,
                      (unsigned long long)s.source, s.leaves, s.descs);
        return;
    }
    if (bad_gpu && !s.before.times)
        BT_WARN("bvh snapshot", "%s: list %llu command %u: first LeafRehydration of Source 0x%llx in this run; header "
                "word 0 at submit 0x%08x (bit 24 %s)\n", when, (unsigned long long)s.serial, s.command,
                (unsigned long long)s.source, s.header0, (s.header0 >> 24 & 1) ? "set" : "clear");
    BT_WARN("bvh snapshot", "%s: list %llu command %u: Source 0x%llx (+0x%llx bytes), %u leaves, %u records "
            "(records 0x%llx): %llu indices out of range as the GPU reads them, %llu in the title's bytes at submit, "
            "%llu differ; first bad leaf %u: GPU %u, title %u\n", when, (unsigned long long)s.serial, s.command,
            (unsigned long long)s.source, (unsigned long long)s.bytes, s.leaves, s.descs,
            (unsigned long long)s.records, (unsigned long long)bad_gpu, (unsigned long long)bad_cpu,
            (unsigned long long)differ, first_bad, first_gpu, first_cpu);
    if (first_bad != ~0u) {
        const std::uint64_t at = s.leaf_offset + std::uint64_t(first_bad / 0x800) * 0x20000 + 3ull * (first_bad % 0x800);
        CopyRecord c;
        if (!copy_into(s.source + at, s.serial, s.command, c)) {
            BT_WARN("bvh snapshot", "  no recorded copy wrote the first bad leaf's index (VA 0x%llx)\n",
                    (unsigned long long)(s.source + at));
        } else {
            // The same leaves in the copy's source, as the title's bytes are now (CPU)
            const std::uint64_t delta = c.src - c.dst;
            std::uint64_t src_bad = 0, checked = 0;
            std::uint32_t first_src = ~0u;
            for (std::uint32_t i = 0; i < s.leaves; ++i) {
                const std::uint64_t dva = s.source + s.leaf_offset + std::uint64_t(i / 0x800) * 0x20000 + 3ull * (i % 0x800);
                if (dva < c.dst || dva + 3 > c.dst + c.size) continue;
                std::uint32_t g4[2] = {}, c4[2] = {};
                g_arena_state->diag_view(dva + delta, g4, c4, 4);
                const std::uint32_t v = c4[0] & 0xffffff;
                ++checked;
                if (s.descs && v >= s.descs) {
                    ++src_bad;
                    if (first_src == ~0u) first_src = v;
                }
            }
            BT_WARN("bvh snapshot", "  written by list %llu command %u: copy 0x%llx -> 0x%llx (+0x%llx); in its source "
                    "(title bytes now, CPU side): %llu of %llu leaf indices out of range (first %u); source pages at submit: %s%s\n",
                    (unsigned long long)c.serial, c.command, (unsigned long long)c.src, (unsigned long long)c.dst,
                    (unsigned long long)c.size, (unsigned long long)src_bad, (unsigned long long)checked, first_src,
                    c.src_kinds.empty() ? "?" : c.src_kinds.front().c_str(), c.src_kinds.size() > 1 ? " ..." : "");
            std::string kinds;
            for (const auto& k : c.src_kinds) kinds += "[" + k + "] ";
            BT_WARN("bvh snapshot", "    source page kinds: %s\n", kinds.c_str());
        }
    }
    if (bad_gpu) {
        // What wrote the Source range before it ran: DirectStorage and bvh/ passes' root UAVs (bvh_probe), and the
        // other VAs the window binds its first page's memory at
        for (const auto& w : bootytrap::bvh_probe::overlapping(s.source, s.source + s.bytes, 12))
            BT_WARN("bvh snapshot", "  wrote 0x%llx..0x%llx %+.1f ms from the record: %s%s\n", (unsigned long long)w.lo,
                    (unsigned long long)w.hi, double(w.ns - s.ns) / 1e6, w.what.c_str(),
                    w.list ? (" (list " + std::to_string(w.list) + ", root UAV " + std::to_string(w.param) + ")").c_str()
                           : "");
        std::uint32_t gpu_word = 0;
        std::memcpy(&gpu_word, s.gpu, 4);
        BT_WARN("bvh snapshot", "  header word 0 as the GPU read it 0x%08x; %s\n", gpu_word,
                rt::d3d12_xs::bvh_probe_describe(s.source).c_str());
        // Physical-page writes (DirectStorage) into the Source's own pages, wherever they were mapped then
        for (std::uint64_t at = 0; at < s.bytes; at += DeviceState::Window::kPage) {
            void* section = nullptr;
            std::uint64_t offset = 0;
            if (!rt::d3d12_xs::bvh_probe_backing(s.source + at, section, offset)) continue;
            const std::uint64_t lo = offset + (at ? 0 : (s.source & 0xFFFF));
            for (const auto& w : bootytrap::bvh_probe::overlapping_physical(section, lo, offset + 0x10000, 6))
                BT_WARN("bvh snapshot", "  Source+0x%llx's page (section %p + 0x%llx): %s wrote +0x%llx..+0x%llx of it "
                        "%+.1f ms from the record\n", (unsigned long long)at, section, (unsigned long long)offset,
                        w.what.c_str(), (unsigned long long)(w.lo - offset), (unsigned long long)(w.hi - offset),
                        double(w.ns - s.ns) / 1e6);
        }
        DeviceState* state = g_arena_state;
        const std::uint64_t page = s.source & ~(DeviceState::Window::kPage - 1);
        if (const auto d = state->window.direct.find(page); d != state->window.direct.end()) {
            std::string aliases;
            unsigned count = 0;
            for (const auto& [va, at] : state->window.direct) {
                if (at != d->second || va == page || count++ >= 8) continue;
                char t[24];
                std::snprintf(t, sizeof(t), " 0x%llx", (unsigned long long)va);
                aliases += t;
            }
            BT_WARN("bvh snapshot", "  first page's slab memory (offset 0x%llx) is also bound at %u other VAs:%s\n",
                    (unsigned long long)d->second.second, count, aliases.empty() ? " none" : aliases.c_str());
        }
    }
    unsigned shown = 0;
    for (const auto& [page, n] : differ_pages) {
        if (shown++ >= 16) break;
        const std::size_t k = std::size_t(page / DeviceState::Window::kPage);
        BT_WARN("bvh snapshot", "  page Source+0x%llx (VA 0x%llx): %llu leaf indices differ; page at submit: %s\n",
                (unsigned long long)page, (unsigned long long)(s.source + page), (unsigned long long)n,
                k < s.kinds.size() ? s.kinds[k].c_str() : "?");
    }
}

void bvh_snapshot_check(bool stalled) {
    std::vector<BvhSnapshot> ready;
    {
        std::lock_guard lock(g_bvh_snaps_mutex);
        if (g_bvh_snaps.empty()) return;
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        for (auto it = g_bvh_snaps.begin(); it != g_bvh_snaps.end();) {
            const auto& slot = bootytrap::gpu_markers::slots[it->slot];
            const bool moved_on = bootytrap::gpu_markers::records[it->slot].serial != it->serial;
            const bool started = slot.started == std::uint32_t(it->serial);
            // past the dispatch, or (at a stall) at it: the copy before it has run
            if (moved_on || (started && (slot.done > it->command || (stalled && slot.done == it->command)))) {
                ready.push_back(std::move(*it));
                it = g_bvh_snaps.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& s : ready) {
        bvh_snapshot_report(s, stalled ? "at the stall" : "after the dispatch");
        bootytrap::gpu_markers::free_host_buffer(s.buffer, s.memory);
    }
}
}  // namespace vkd
}  // namespace rt::d3d12
