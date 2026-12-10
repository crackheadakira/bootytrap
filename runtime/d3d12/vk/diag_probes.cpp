// DEBUG: hung-dispatch dumps, dispatch probes, FSPX warm-up and spin probes.
#include "core/log.h"
#include "os/vm.h"
#include "d3d12/vk/device.h"
#include "memory/descriptor_read.h"
#include "diag/pipeline_stats.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <unordered_map>
#include "os/clock.h"
#include "os/file.h"
#include "os/process.h"

namespace rt::d3d12 {
// DEBUG (BOOTYTRAP_GPU_MARKERS): the inputs of the dispatch the GPU hung in. Each user SGPR that could be a 32-bit
// address is read as a descriptor table: its first 0x60 bytes, and each buffer descriptor (V#) in it decoded with the
// first 64 bytes it points at, as the GPU sees them next to the title's own bytes.
// A captured image: `image <table value> type .. format .. <w>x<h>x<d> layers <first>+<count> mip <first> dxgi <f>
// [files]`, every layer of the view's first mip read back (Resource::read_raw) into <dir>\img_*.bin
static std::string capture_image_line(const std::string& dir, const bootytrap::gfx10::ImageWords& tw,
                                      const bootytrap::gfx10::Image& image, std::uint32_t slot, unsigned serial) {
    char head[192];
    std::snprintf(head, sizeof head, "image %u type %u format %u %ux%ux%u layers %u+%u mip %u", slot,
                  unsigned(image.type), image.format, image.width, image.height, image.depth, image.first_layer,
                  image.layer_count, image.first_mip);
    std::string line = head;
    (void)tw;
    ID3D12Resource* res = diag_image_resource(image.address);
    if (!res) return line + " (no resource)";
    const D3D12_RESOURCE_DESC desc = res->GetDesc();
    const unsigned mips = std::max<unsigned>(desc.MipLevels, 1);
    const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const unsigned layers = volume ? 1 : std::min(image.layer_count, 64u);
    line += " dxgi " + std::to_string(unsigned(desc.Format));
    for (unsigned l = 0; l < layers; ++l) {
        const unsigned layer = volume ? 0 : image.first_layer + l;
        char file[96];
        std::snprintf(file, sizeof file, "img_%u_t%u_%u_L%u.bin", slot, unsigned(image.type), serial, layer);
        std::vector<std::uint8_t> texels;
        auto* object = vkd::Resource::from<vkd::Resource>(res);
        bool ok = object && object->read_raw(image.first_mip + layer * mips, texels);
        if (ok) {
            if (std::FILE* f = std::fopen((dir + bootytrap::log::kSeparator + file).c_str(), "wb")) {
                std::fwrite(texels.data(), 1, texels.size(), f);
                std::fclose(f);
            } else {
                ok = false;
            }
        }
        line += std::string(" ") + (ok ? file : "-");
    }
    res->Release();
    return line;
}

void serve_capture_images(const std::string& dir, const std::vector<std::uint32_t>& values) {
    DeviceState* state = g_arena_state;
    if (!state || !state->bindless) return;
    std::FILE* index = std::fopen((dir + bootytrap::log::kSeparator + "dispatch.txt").c_str(), "a");
    if (!index) return;
    static unsigned serial = 100000;
    for (const std::uint32_t value : values) {
        bootytrap::gfx10::ImageWords tw{};
        bootytrap::gfx10::Image image{};
        if (!state->bindless->table().key_of(value, tw.data()) || !bootytrap::gfx10::is_image(tw) ||
            !bootytrap::gfx10::decode(tw, image)) {
            std::fprintf(index, "image %u (no key)\n", value);
            continue;
        }
        std::fprintf(index, "%s\n", capture_image_line(dir, tw, image, value, serial++).c_str());
    }
    std::fclose(index);
}

namespace {
std::mutex g_as_views_mutex;
std::vector<std::uint64_t> g_as_views;
}  // namespace

void note_acceleration_structure_view(std::uint64_t va) {
    if (!va) return;
    std::lock_guard lock(g_as_views_mutex);
    if (std::find(g_as_views.begin(), g_as_views.end(), va) == g_as_views.end() && g_as_views.size() < 64)
        g_as_views.push_back(va);
}

void dump_hung_dispatch(const std::array<std::uint32_t, 35>& user_data, std::uintptr_t pipeline) {
    DeviceState* state = g_arena_state;
    if (!state || !state->context) return;
    // One dump at a time: a stall the watch then saw move on (a long command) is dumped, then the real hang over it
    static std::mutex one_dump;
    std::lock_guard dumping(one_dump);
    // Files for an offline replay of the dispatch: dispatch.txt, and the GPU's view of every table and buffer read.
    std::string dir;
    if (const std::string& c = sw::get(sw::CAPTURE_DIR); !c.empty()) {
        dir = c + bootytrap::log::kSeparator + bootytrap::gpu_markers::dump_folder;
        rt::os::make_dir(c);
        rt::os::make_dir(dir);
        // An earlier dump in this folder (a stall that moved on) is replaced: the files its dispatch.txt names go first
        const std::string listing = dir + bootytrap::log::kSeparator + "dispatch.txt";
        if (std::FILE* old = std::fopen(listing.c_str(), "r")) {
            char line[512], name[128];
            unsigned long long va = 0, bytes = 0;
            while (std::fgets(line, sizeof line, old))
                if (std::sscanf(line, "range %llx %llx %127s", &va, &bytes, name) == 3 &&
                    std::strchr(name, '/') == nullptr && std::strstr(name, ".bin") != nullptr)
                    std::remove((dir + bootytrap::log::kSeparator + name).c_str());
            std::fclose(old);
            std::remove((dir + bootytrap::log::kSeparator + "set0_binding2.bin").c_str());
            std::remove(listing.c_str());
        }
    }
    const bootytrap::gpu_markers::PipelineName info = bootytrap::gpu_markers::pipeline_info(pipeline);
    std::FILE* index =
        dir.empty() ? nullptr : std::fopen((dir + bootytrap::log::kSeparator + "dispatch.txt").c_str(), "w");
    // The dispatch's tables as the GPU held them before it ran (BOOTYTRAP_TABLE_SNAPSHOT): every read below sees
    // those bytes over the current state
    const auto snaps = table_snapshots_of(bootytrap::gpu_markers::dump_serial, bootytrap::gpu_markers::dump_command);
    const auto view = [&](std::uint64_t va, std::uint32_t* gpu, std::uint32_t* cpu, std::size_t n) {
        // A placed heap bound to the title's slab pages: the GPU reads those, not the arena's own memory (sp416: the
        // dispatch's tables came out all zero). Read first, and without diag_view: its arena read is a BAR read of
        // the lost device's VRAM, which test7's dump never came back from
        std::string where;
        if (rt::memory::read_table(va, gpu, n, rt::memory::TableSide::placed_title).complete) {
            std::memcpy(cpu, gpu, n);
            where = "placed heap (title)";
        } else {
            where = state->diag_view(va, gpu, cpu, n);
        }
        for (const auto& [t, bytes] : snaps) {
            const std::uint64_t lo = std::max(va, t.va), hi = std::min(va + n, t.va + t.bytes);
            if (lo >= hi) continue;
            std::memcpy(reinterpret_cast<std::uint8_t*>(gpu) + (lo - va), bytes.data() + (lo - t.va), std::size_t(hi - lo));
            if (where.find("snapshot") == std::string::npos) where += " snapshot";
        }
        return where;
    };
    if (index) {
        std::fprintf(index, "shader %s\nheap_base 0x%llx\ncode_base 0x%llx\nuser_sgprs", info.shader.c_str(),
                     (unsigned long long)state->arena.address, (unsigned long long)info.code_base);
        for (int i = 0; i < 32; ++i) std::fprintf(index, " %08x", user_data[i]);
        std::fprintf(index, "\n");
        std::fflush(index);
    }
    std::uint64_t saved_bytes = 0;
    std::unordered_map<std::uint64_t, std::uint64_t> priority_ranges;
    // A device loss can end the process before the descriptor scan finishes. Write the retained GPU
    // snapshots directly, before any live readback of tables, BVHs, or the bindless hash table.
    if (index) {
        for (const auto& [t, bytes] : snaps) {
            char name[64];
            std::snprintf(name, sizeof(name), "%011llx.bin", (unsigned long long)t.va);
            if (std::FILE* f = std::fopen((dir + bootytrap::log::kSeparator + name).c_str(), "wb")) {
                const bool complete = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
                if (std::fclose(f) == 0 && complete) {
                    priority_ranges[t.va] = bytes.size();
                    saved_bytes += bytes.size();
                    std::fprintf(index, "range %011llx %llx %s pre-dispatch table snapshot\n",
                                 (unsigned long long)t.va, (unsigned long long)bytes.size(), name);
                    std::fflush(index);
                }
            }
        }
    }

    std::lock_guard lock(state->context->submit_mutex());
    state->addr_check_report("hang");
    // ExecuteIndirect stores the argument address in place of its group counts.
    const bool indirect = user_data[34] == ~0u;
    const std::uint64_t argument_va = indirect ? user_data[32] | (std::uint64_t(user_data[33]) << 32) : 0;
    std::uint32_t groups[3] = {user_data[32], user_data[33], user_data[34]};
    if (index) {
        if (indirect) {
            std::fprintf(index, "indirect %011llx\n", (unsigned long long)argument_va);
            std::fflush(index);
            std::uint32_t gpu[4] = {}, cpu[4] = {};
            view(argument_va, gpu, cpu, 12);
            std::copy(gpu, gpu + 3, groups);
        }
        std::fprintf(index, "groups %u %u %u\n", groups[0], groups[1], groups[2]);
        std::fflush(index);
    }
    // 64 KiB pages that 64-bit title addresses in the saved ranges point at, with the address's offset in its range:
    // saved after the ranges, nearest the start of a range first (sp114: an argument array's pointers at +0x18 lost
    // the cap to pages ordered by address)
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pointed;
    // Buffer descriptors (V#s) found inside the saved ranges, (base, bytes): a shader can load a descriptor from a
    // buffer a table names and read through it (e2: FSPX 519dbd1b's s_buffer_load_dwordx8 from table +0xac0's buffer;
    // its replay read zeros from the page that V# names)
    std::vector<std::pair<std::uint64_t, std::uint64_t>> nested;
    // Saves [va, va + bytes) as the GPU sees it, page by page; one line in dispatch.txt per range. With `follow`, its
    // aligned 64-bit words that are title addresses (high dword 1..0xff) name pages to save too: sp113's
    // LeafRehydration read most of its input from a page no register pointed at. So do its 16-byte quads shaped like a
    // buffer descriptor: dst_sel x, y, z, w (word 3's low 12 bits 0xfac), a base and a record count.
    // A hang dump races the process's end, so ranges stop at 4 MiB. A capture (BOOTYTRAP_CAPTURE_DISPATCH) has no such
    // race and saves the buffers whole, to 256 MiB: FSPX 519dbd1b reads 92 MiB into a 174 MiB buffer (e7).
    const std::uint64_t range_cap =
        std::strncmp(bootytrap::gpu_markers::dump_folder, "dispatch-capture", 16) == 0 ? std::uint64_t(256) << 20 : 4u << 20;
    // And no more than 3 GiB in all: e8 wrote 6.9 GB, most of it descriptor-shaped junk naming unbacked arena
    const std::uint64_t total_cap = std::uint64_t(3) << 30;
    // How many nested buffers and pointed pages: a capture takes them all (a BVH build reads its geometry through
    // pointers, g1: 2,953 pages named, 256 saved), a hang dump the closest
    const bool capture = range_cap > (4u << 20);
    const unsigned follow_cap = capture ? 8192 : 256;
    const auto save_now = [&](std::uint64_t va, std::uint64_t bytes, bool follow) {
        if (!index || !bytes) return;
        bytes = std::min<std::uint64_t>(bytes, range_cap);
        if (const auto saved = priority_ranges.find(va); saved != priority_ranges.end() && saved->second >= bytes)
            return;
        if (saved_bytes + bytes > total_cap) {
            std::fprintf(index, "skipped %011llx %llx (the dump's 3 GiB cap)\n", (unsigned long long)va,
                         (unsigned long long)bytes);
            return;
        }
        saved_bytes += bytes;
        char name[64];
        std::snprintf(name, sizeof(name), "%011llx.bin", (unsigned long long)va);
        std::FILE* f = std::fopen((dir + bootytrap::log::kSeparator + name).c_str(), "wb");
        if (!f) return;
        std::vector<std::uint32_t> gpu(DeviceState::Window::kPage / 4), cpu(gpu.size());
        std::string sources;
        if (capture) state->gpu_prefetch(va, bytes);  // GPU-only slab pages: one copy for the range
        struct EndPrefetch {
            DeviceState* s;
            ~EndPrefetch() { s->gpu_prefetch_end(); }
        } end_prefetch{state};
        for (std::uint64_t at = va; at < va + bytes;) {
            const std::uint64_t n = std::min<std::uint64_t>(va + bytes - at,
                                                            DeviceState::Window::kPage - (at % DeviceState::Window::kPage));
            std::fill(gpu.begin(), gpu.end(), 0);
            const std::string where = view(at, gpu.data(), cpu.data(), std::size_t(n));
            std::fwrite(gpu.data(), 1, std::size_t(n), f);
            for (std::size_t w = (16 - at % 16) % 16 / 4; follow && w + 3 < n / 4; w += 4) {
                const std::uint32_t* v = gpu.data() + w;
                const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
                if ((v[3] & 0xfff) != 0xfac || !base || !v[2] || nested.size() >= (1u << 12)) continue;
                const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
                const bool raw = ((v[3] >> 28) & 3) == 3;
                nested.push_back({base, stride && !raw ? std::uint64_t(stride) * v[2] : v[2]});
            }
            for (std::size_t w = (at % 8 ? 1 : 0); follow && w + 1 < n / 4; w += 2) {
                const std::uint32_t hi = gpu[w + 1];
                if (hi >= 1 && hi <= 0xff && pointed.size() < (1u << 18)) {  // and the next page, for a read across
                    const std::uint64_t page = (std::uint64_t(hi) << 32 | gpu[w]) & ~std::uint64_t(DeviceState::Window::kPage - 1);
                    const std::uint64_t offset = at - va + w * 4;
                    pointed.push_back({offset, page});
                    pointed.push_back({offset, page + DeviceState::Window::kPage});
                }
            }
            if (sources.find(where) == std::string::npos) sources += (sources.empty() ? "" : "; ") + where;
            at += n;
        }
        std::fclose(f);
        std::fprintf(index, "range %011llx %llx %s %s\n", (unsigned long long)va, (unsigned long long)bytes, name,
                     sources.c_str());
        std::fflush(index);
    };
    if (index) {
        if (info.shader.find("_CS_RaytracingResolve_") != std::string::npos) {
            // The common material resolve path reads a 116-byte record through s4+0x480, then
            // indexes a V# in the table rooted at s10. Preserve them ahead of unrelated buffers.
            constexpr std::uint64_t indexed_bytes = 0x10000;
            const std::uint64_t indexed_table = user_data[10];
            if (indexed_table >= 0x10000 && indexed_table % 16 == 0)
                save_now(indexed_table, indexed_bytes, true);
            const std::uint64_t shared_table = user_data[4];
            if (shared_table >= 0x10000 && shared_table % 16 == 0) {
                std::uint32_t desc[4]{}, title[4]{};
                view(shared_table + 0x480, desc, title, sizeof(desc));
                const std::uint64_t base = desc[0] | (std::uint64_t(desc[1] & 0xffff) << 32);
                if (base && ((desc[1] >> 16) & 0x3fff) == 116 && (desc[3] & 0xfff) == 0xfac)
                    save_now(base, 116ull * std::min(desc[2], 16384u), true);
            }
        }
    }
    if (indirect) save_now(argument_va, 0x1000, false);
    // DEBUG: every top-level BVH an acceleration-structure view names, whole as the header sizes it (64 bytes per
    // unit past the header, at most 4 MiB): the RT passes read their headers, roots and parent tables from these
    std::set<std::uint64_t> blas;  // the BLASes their instances name, saved after the bindless table
    {
        std::vector<std::uint64_t> views;
        {
            std::lock_guard lock(g_as_views_mutex);
            views = g_as_views;
        }
        for (const std::uint64_t va : views) {
            std::uint32_t gpu[16] = {}, cpu[16] = {};
            const std::string where = state->diag_view(va, gpu, cpu, sizeof(gpu));
            const std::uint64_t bytes = (std::uint64_t(gpu[1]) + 1) * 64;
            BT_WARN("gpu markers", "acceleration structure 0x%llx (%s): header %08x %08x %08x %08x, root %08x, "
                    "words 52/56 %08x %08x, %llu bytes\n", (unsigned long long)va, where.c_str(), gpu[0], gpu[1],
                    gpu[2], gpu[3], gpu[12], gpu[13], gpu[14], (unsigned long long)bytes);
            if (index) {
                const std::uint64_t n = std::min<std::uint64_t>(bytes, 4u << 20);
                char name[64];
                std::snprintf(name, sizeof(name), "%011llx.bin", (unsigned long long)va);
                if (std::FILE* f = std::fopen((dir + bootytrap::log::kSeparator + name).c_str(), "wb")) {
                    std::vector<std::uint32_t> g(DeviceState::Window::kPage / 4), c(g.size());
                    std::vector<std::uint8_t> whole(static_cast<std::size_t>(n));
                    for (std::uint64_t at = 0; at < n; at += DeviceState::Window::kPage) {
                        const std::size_t len = std::size_t(std::min<std::uint64_t>(DeviceState::Window::kPage, n - at));
                        state->diag_view(va + at, g.data(), c.data(), len);
                        std::fwrite(g.data(), 1, len, f);
                        std::memcpy(whole.data() + at, g.data(), len);
                    }
                    std::fclose(f);
                    // A top level (flags bit 31 clear): its INSTANCE records (128 bytes each from offsetToElements)
                    // hold their BLAS address >> 8 at +0x3c (docs/bvh.md 7a, tools/xdxr_bvh.py build_tlas)
                    if (!(gpu[0] & 0x80000000u) && (gpu[0] & 0xffff) == 6)
                        for (std::uint64_t i = 0; i < gpu[3] && blas.size() < 8192; ++i) {
                            const std::uint64_t rec = std::uint64_t(gpu[13]) + i * 128;
                            if (rec + 128 > n) break;
                            std::uint32_t shifted = 0;
                            std::memcpy(&shifted, whole.data() + rec + 0x3c, 4);
                            if (shifted) blas.insert(std::uint64_t(shifted) << 8);
                        }
                    std::fprintf(index, "range %011llx %llx %s acceleration structure\n", (unsigned long long)va,
                                 (unsigned long long)n, name);
                    std::fflush(index);
                }
            }
        }
    }
    // The bindless set's descriptor hash table (set 0, binding 2), which a shader that samples or loads images reads to
    // turn a T# into an index: gpu_hang_replay binds it there
    if (index && state->bindless) {
        const std::vector<std::uint8_t> table = state->bindless->table_bytes();
        if (std::FILE* f = std::fopen((dir + bootytrap::log::kSeparator + "set0_binding2.bin").c_str(), "wb")) {
            std::fwrite(table.data(), 1, table.size(), f);
            std::fclose(f);
            std::fprintf(index, "buffer 0 2 set0_binding2.bin\n");
        }
    }
    // Every BLAS the saved top levels' instances name, whole: a ray traversal reads its nodes, leaves (vertices inline)
    // and parent table, which no table or pointer leads the dump to (test75: 573 of the 849 pages a GatherVBuffer
    // replay touched were missing). The parent table may lie before the header (offsetToParents negative, rehydrated
    // BLASes): one dword per 64-byte unit from offsetToElements on
    {
        unsigned saved_blas = 0;
        for (const std::uint64_t va : blas) {
            std::uint32_t h[16] = {}, c[16] = {};
            state->diag_view(va, h, c, sizeof(h));
            if (!(h[0] & 0x80000000u) || (h[0] & 0xffff) != 6) continue;  // not a version-6 bottom level
            const std::uint64_t size = (std::uint64_t(h[1]) + 1) * 64;
            const std::int64_t parents = std::int32_t(h[14]);
            const std::uint64_t units = size > h[13] ? (size - h[13]) / 64 : 0;
            const std::uint64_t parents_lo = std::uint64_t(std::int64_t(va) + parents);
            const std::uint64_t lo = std::min(va, parents_lo), hi = std::max(va + size, parents_lo + 4 * units);
            save_now(lo, hi - lo, false);
            ++saved_blas;
        }
        if (!blas.empty())
            BT_WARN("gpu markers", "hang dump: %u of %zu BLAS the top levels name saved\n", saved_blas, blas.size());
    }
    for (const auto& [t, bytes] : snaps) {
        std::vector<std::uint8_t> now(bytes.size()), title(bytes.size());
        state->diag_view(t.va, reinterpret_cast<std::uint32_t*>(now.data()), reinterpret_cast<std::uint32_t*>(title.data()),
                         now.size());
        std::uint64_t differ = 0, first = ~0ull;
        for (std::size_t w = 0; w + 4 <= bytes.size(); w += 4)
            if (std::memcmp(bytes.data() + w, now.data() + w, 4)) {
                if (first == ~0ull) first = w;
                ++differ;
            }
        char at[32] = "";
        if (first != ~0ull) std::snprintf(at, sizeof at, ", first at +0x%llx", (unsigned long long)first);
        BT_WARN("gpu markers", "table 0x%llx + 0x%llx snapshot before the dispatch: %llu dwords differ from now%s\n",
                (unsigned long long)t.va, (unsigned long long)t.bytes, (unsigned long long)differ, at);
    }
    // Saved after the log lines, smallest first: the process ends soon after the device is lost (sp63 ended while
    // a 16 MiB range of a table the shader does not read was being copied out of VRAM).
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    const auto save = [&](std::uint64_t va, std::uint64_t bytes) { ranges.push_back({va, bytes}); };
    const auto words = [](const std::uint32_t* w, std::size_t n) {
        std::string out;
        char t[12];
        for (std::size_t i = 0; i < n; ++i) {
            std::snprintf(t, sizeof(t), " %08x", w[i]);
            out += t;
        }
        return out;
    };
    BT_WARN("gpu markers", "hung dispatch user SGPRs:%s\n", words(user_data.data(), 16).c_str());
    BT_WARN("gpu markers", "section page recopies so far: %llu; %llu over GPU writes in %zu pages\n",
            (unsigned long long)state->section_recopies, (unsigned long long)state->section_overwrites,
            state->overwritten_sections.size());
    BT_WARN("gpu markers", "mirror recopies so far: %llu; %llu over GPU writes (%llu changed by the title too) in %zu "
            "pages; %llu changed by the title\n", (unsigned long long)state->mirror_recopies,
            (unsigned long long)state->mirror_overwrites, (unsigned long long)state->mirror_both,
            state->overwritten_pages.size(), (unsigned long long)state->mirror_cpu_changes);
    // How far the shader reads each table (the index's table_extents): sp70's shader read past the 0x100 bytes saved
    // before, and its replay could not see the descriptor behind the fault. A dynamically indexed table: 64 KiB.
    std::array<std::int32_t, 32> extents{};
    const bool extents_known = pipeline_table_extents(reinterpret_cast<const void*>(pipeline), extents);
    for (int i = 0; i < 16; ++i) {
        const std::uint64_t table = user_data[i];
        if (table < 0x10000 || table % 16) continue;
        if (extents_known && !extents[i]) continue;  // the shader reads no table there (sp106: text read as V#s)
        const std::uint64_t reach = !extents_known ? 0x100 : extents[i] < 0 ? 0x10000
                                  : std::max<std::uint64_t>(0x100, std::uint64_t(extents[i]));
        std::uint32_t gpu[64] = {}, cpu[64] = {};
        const std::string where = view(table, gpu, cpu, sizeof(gpu));
        save(table, reach);
        BT_WARN("gpu markers", "  s%d = 0x%llx as a table (%s, read to +0x%llx): GPU%s%s\n", i, (unsigned long long)table,
                where.c_str(), (unsigned long long)reach, words(gpu, 64).c_str(),
                std::memcmp(gpu, cpu, sizeof(gpu)) ? (" | TITLE" + words(cpu, 64)).c_str() : "");
        int printed = 0;
        for (std::uint64_t chunk = 0; chunk < reach; chunk += 0x100) {
        if (chunk) view(table + chunk, gpu, cpu, sizeof(gpu));
        for (int d = 0; d < 16; ++d) {
            const std::uint32_t* v = gpu + d * 4;
            const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
            if (!base || !v[2]) continue;
            std::uint32_t g[16] = {}, c[16] = {};
            const std::string at = view(base, g, c, sizeof(g));
            {
                const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
                const bool raw = ((v[3] >> 28) & 3) == 3;
                save(base, stride && !raw ? std::uint64_t(stride) * v[2] : v[2]);
            }
            if (printed++ < 48)
                BT_WARN("gpu markers", "    V# at +0x%llx: base 0x%llx stride %u records %u (%s): GPU%s%s\n",
                        (unsigned long long)(chunk + d * 16), (unsigned long long)base, (v[1] >> 16) & 0x3fff, v[2],
                        at.c_str(), words(g, 16).c_str(),
                        std::memcmp(g, c, sizeof(g)) ? (" | TITLE" + words(c, 16)).c_str() : "");
        }
        }
    }
    // 64-bit addresses: register pairs with a high dword of 1..0xff (s[0:1], root views), the argument array s[0:1]
    // points at (its pairs, and dwords that are an address >> 8, as XboxBvhBuilder's sort reads its count)
    const auto pointer = [](std::uint32_t lo, std::uint32_t hi) {
        return hi >= 1 && hi <= 0xff ? (std::uint64_t(hi) << 32 | lo) : 0;
    };
    for (int i = 0; i + 1 < 32; ++i) {
        const std::uint64_t at = pointer(user_data[i], i == 0 ? (user_data[1] & 0xff) : user_data[i + 1]);
        if (!at) continue;
        std::uint32_t gpu[64] = {}, cpu[64] = {};
        const std::string where = view(at, gpu, cpu, sizeof(gpu));
        save(at, 4u << 20);  // as far as a root view is referenced (BVH buffers run past 64 KiB, sp106)
        BT_WARN("gpu markers", "  s[%d:%d] = 0x%llx as an address (%s): GPU%s%s\n", i, i + 1, (unsigned long long)at,
                where.c_str(), words(gpu, 32).c_str(),
                std::memcmp(gpu, cpu, 128) ? (" | TITLE" + words(cpu, 32)).c_str() : "");
        if (i != 0) continue;
        for (int k = 0; k < 32; ++k) {
            if (const std::uint64_t q = k + 1 < 64 ? pointer(gpu[k], gpu[k + 1]) : 0) save(q, 4u << 20);
            const std::uint64_t shifted = std::uint64_t(gpu[k]) << 8;
            if (gpu[k] && shifted >= 0x10000 && shifted < state->window.size) {
                std::uint32_t g[16] = {}, c[16] = {};
                const std::string w = view(shifted, g, c, sizeof(g));
                save(shifted, 0x1000);
                BT_WARN("gpu markers", "    argument %d << 8 = 0x%llx (%s): GPU%s%s\n", k, (unsigned long long)shifted,
                        w.c_str(), words(g, 16).c_str(),
                        std::memcmp(g, c, sizeof(g)) ? (" | TITLE" + words(c, 16)).c_str() : "");
            }
        }
    }
    // Smallest first, each once (a buffer several descriptors name was saved once per descriptor, e8)
    std::sort(ranges.begin(), ranges.end(),
              [](const auto& a, const auto& b) { return a.second != b.second ? a.second < b.second : a.first < b.first; });
    ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
    for (const auto& [va, bytes] : ranges) save_now(va, bytes, true);
    {
        // The buffers the saved descriptors name that no saved range covers, smallest first: at most 256 and 64 MiB
        std::sort(nested.begin(), nested.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        unsigned saved = 0, skipped = 0;
        std::uint64_t total = 0;
        std::unordered_set<std::uint64_t> seen;
        for (const auto& [va, bytes] : nested) {
            if (!seen.insert(va).second) continue;
            bool covered = false;
            for (const auto& [r, size] : ranges) covered |= va >= r && va + bytes <= r + std::min(size, range_cap);
            if (covered) continue;
            const std::uint64_t take = std::min(bytes, range_cap);
            if (saved >= follow_cap || (!capture && total + take > (64u << 20))) {
                ++skipped;
                continue;
            }
            save_now(va, take, false);
            ranges.push_back({va, take});
            total += take;
            ++saved;
        }
        BT_WARN("gpu markers", "descriptors inside saved ranges: %zu named, %u buffers saved (%llu MiB), %u over the "
                "cap\n", seen.size(), saved, (unsigned long long)(total >> 20), skipped);
    }
    {
        // The pointed-at pages no saved range covers, at most 256 (16 MiB)
        unsigned saved = 0, skipped = 0;
        std::stable_sort(pointed.begin(), pointed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::unordered_set<std::uint64_t> seen;
        std::size_t distinct = 0;
        for (const auto& [offset, page] : pointed) {
            if (!seen.insert(page).second) continue;
            ++distinct;
            bool covered = false;
            for (const auto& [va, bytes] : ranges)
                covered |= page >= va && page + DeviceState::Window::kPage <= va + std::min(bytes, range_cap);
            if (covered) continue;
            if (saved >= follow_cap) {
                ++skipped;
                continue;
            }
            save_now(page, DeviceState::Window::kPage, false);
            ++saved;
        }
        BT_WARN("gpu markers", "pointer pages: %zu named in the saved ranges, %u saved, %u over the cap\n",
                distinct, saved, skipped);
    }
    // A capture: the images and samplers the dispatch's tables name, for a replay that samples them. Each image as
    // `image <bindless index> type <T# type> format <T# format> <w>x<h>x<d> layers <first>+<count> mip <first>
    // dxgi <the resource's DXGI format> [files]`, every layer of the view's first mip in the resource's own linear format (a 3D image's file holds
    // all its slices); each sampler as `sampler <index> <S# words>`. The index is what the shader's own lookup of
    // the descriptor hash table finds.
    if (capture && index && state->bindless) {
        const bootytrap::DescriptorTable& lookup = state->bindless->table();
        std::unordered_set<std::string> told;
        unsigned images = 0, samplers = 0;
        for (int i = 0; i < 16; ++i) {
            const std::uint64_t table = user_data[i];
            if (table < 0x10000 || table % 16) continue;
            if (extents_known && !extents[i]) continue;
            const std::uint64_t reach = !extents_known ? 0x100 : extents[i] < 0 ? 0x10000
                                      : std::max<std::uint64_t>(0x100, std::uint64_t(extents[i]));
            std::vector<std::uint32_t> g(std::size_t(reach / 4)), c(g.size());
            view(table, g.data(), c.data(), std::size_t(reach));
            for (std::size_t q = 0; q + 4 <= g.size(); q += 4) {
                const std::uint32_t* v = g.data() + q;
                if (!v[0] && !v[1] && !v[2] && !v[3]) continue;
                bootytrap::DescriptorKey key{};
                bootytrap::gfx10::ImageWords tw{};
                bootytrap::gfx10::Image image{};
                if (q % 8 == 0 && q + 8 <= g.size()) {
                    std::copy(v, v + 8, tw.begin());
                    if (bootytrap::gfx10::is_image(tw) && bootytrap::gfx10::decode(tw, image)) {
                        std::copy(tw.begin(), tw.end(), key.begin());
                        const std::uint32_t slot = lookup.lookup(key);
                        char seen[96];
                        std::snprintf(seen, sizeof seen, "%u %llx %u %u %u", slot, (unsigned long long)image.address,
                                      image.format, image.first_layer, image.first_mip);
                        if (!told.insert(seen).second) {
                            q += 4;
                            continue;
                        }
                        std::fprintf(index, "%s\n", capture_image_line(dir, tw, image, slot, images).c_str());
                        ++images;
                        q += 4;  // the T#'s second half
                        continue;
                    }
                }
                // A sampler: an S# is a key padded with zeros
                std::copy(v, v + 4, key.begin());
                if (const std::uint32_t slot = lookup.lookup(key)) {
                    char line[160];
                    std::snprintf(line, sizeof line, "sampler %u %08x %08x %08x %08x", slot, v[0], v[1], v[2], v[3]);
                    if (told.insert(line).second) {
                        std::fprintf(index, "%s\n", line);
                        ++samplers;
                    }
                }
            }
        }
        BT_WARN("gpu markers", "capture: %u images and %u samplers named by the tables\n", images, samplers);
    }
    if (index) {
        std::fclose(index);
        BT_WARN("gpu markers", "the hung dispatch's inputs are in %s\n", dir.c_str());
        // The replay, ready to paste: Wine's Z: drive is the Linux root
        const auto linux_path = [](std::string p) {
            if (p.size() > 1 && (p[0] == 'Z' || p[0] == 'z') && p[1] == ':') p.erase(0, 2);
            std::replace(p.begin(), p.end(), '\\', '/');
            return p;
        };
        const std::string& shaders = sw::get(sw::SHADERS);
        if (!shaders.empty() && !info.shader.empty())
            BT_WARN("gpu markers", "replay: python3 -I tools/gpu_hang_replay.py %s/%s.spv %s\n",
                    linux_path(shaders).c_str(), info.shader.c_str(), linux_path(dir).c_str());
    }
    bootytrap::run_report::write_package("gpu-hang", "device lost");
}

// DEBUG (BOOTYTRAP_CAPTURE_DISPATCH): the captured dispatch's tables and the buffers their descriptors name, as log
// lines: each descriptor the GPU reads next to the title's placed-heap copy of it, and each buffer's GPU bytes next to
// the title's memory over its whole range (to 4 MiB), with the host region it lies in. FSPX 519dbd1b (h10-h13) read
// its loop count from a buffer whose GPU bytes are FSPX program code.
// These offsets belong to InstanceCulling_CS_Tree_BatchCull 1967ec445cf.
static void probe_tree(DeviceState& state, const std::array<std::uint32_t, 35>& data) {
    const auto frame = bootytrap::stats::present_x.count.load(std::memory_order_relaxed);
    static std::uint64_t last_frame = UINT64_MAX;
    static unsigned frames = 0;
    static const double start_seconds = [] {
        const char* value = std::getenv("BOOTYTRAP_TREE_PROBE_AFTER");
        return value ? std::strtod(value, nullptr) : 0.0;
    }();
    if (bootytrap::log::seconds() < start_seconds || frame == last_frame || frames >= 1200) return;
    last_frame = frame;
    ++frames;
    std::array<std::uint32_t, 4> output{}, title{};
    using rt::memory::TableSide;
    const auto descriptor_va = std::uint64_t(data[4]) + 0x1720;
    const bool placed = rt::memory::read_table(descriptor_va, output.data(), sizeof(output),
                                                TableSide::placed_title).complete;
    const std::string descriptor_source = placed ? "placed heap (title)" :
        state.diag_view(descriptor_va, output.data(), title.data(), sizeof(output));
    const auto base = std::uint64_t(output[0]) | (std::uint64_t(output[1] & 0xffff) << 32);
    std::array<std::uint32_t, 16> words{}, cpu{};
    std::string source = "no output";
    if (base && (output[3] & 0xfff) == 0xfac)
        source = state.diag_view(base, words.data(), cpu.data(), sizeof(words));
    std::string values;
    for (const auto word : words) {
        char hex[12];
        std::snprintf(hex, sizeof(hex), " %08x", word);
        values += hex;
    }
    const auto read = [&](std::uint64_t va, auto& dst) {
        auto comparison = dst;
        state.diag_view(va, dst.data(), comparison.data(), sizeof(dst));
    };
    const auto read_descriptor = [&](std::uint64_t va, auto& dst) {
        if (!rt::memory::read_table(va, dst.data(), sizeof(dst), TableSide::placed_title).complete)
            read(va, dst);
    };
    const auto buffer_base = [](const auto& descriptor) {
        return std::uint64_t(descriptor[0]) | (std::uint64_t(descriptor[1] & 0xffff) << 32);
    };
    std::array<std::uint32_t, 4> groups{}, records{};
    if (data[4] && data[5]) {
        read_descriptor(data[5], groups);
        read_descriptor(std::uint64_t(data[4]) + 0xac0, records);
    }
    if (buffer_base(groups) && buffer_base(records) && data[7]) {
        std::array<std::uint32_t, 1> offset{};
        std::array<std::uint32_t, 8> record{}, slot{};
        read(buffer_base(groups), offset);
        read(buffer_base(records) + (offset[0] & ~3u) + 36, record);
        std::array<std::uint32_t, 1> view_offset{};
        std::array<std::uint32_t, 8> occlusion{};
        read(buffer_base(records) + (offset[0] & ~3u), view_offset);
        read(buffer_base(records) + (view_offset[0] & ~3u) + 0x39c, occlusion);
        std::array<std::uint32_t, 8> depth{};
        if (occlusion[1]) read_descriptor(std::uint64_t(data[7]) + std::uint64_t(occlusion[0]) * 32, depth);
        BT_INFO("tree probe", "present %llu group0 occlusion slot %u enabled %u image %08x %08x %08x %08x\n",
                static_cast<unsigned long long>(frame), occlusion[0], occlusion[1],
                depth[0], depth[1], depth[2], depth[3]);
        const auto address = std::uint64_t(data[7]) + std::uint64_t(record[1]) * 32;
        read_descriptor(address, slot);
        BT_INFO("tree probe", "present %llu group0 offset %08x slot %u at %llx descriptor %08x %08x %08x %08x\n",
                static_cast<unsigned long long>(frame), offset[0], record[1],
                static_cast<unsigned long long>(address), slot[0], slot[1], slot[2], slot[3]);
    }
    BT_INFO("tree probe", "present %llu groups %u tables %08x %08x heap %08x output %llx (%s / %s) prior:%s\n",
            static_cast<unsigned long long>(frame), data[32], data[4], data[5], data[7],
            static_cast<unsigned long long>(base), descriptor_source.c_str(), source.c_str(), values.c_str());
}

void vkd::tree_readback_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs) {
    using namespace bootytrap::gpu_markers;
    DeviceState* state = g_arena_state;
    if (!state || !tree_completed || !copy_buffer || !pipeline_barrier ||
        !pipeline_name(pipeline).starts_with("fspx/1967ec445cf")) return;
    static const double start_seconds = [] {
        const char* value = std::getenv("BOOTYTRAP_TREE_PROBE_AFTER");
        return value ? std::strtod(value, nullptr) : 0.0;
    }();
    if (bootytrap::log::seconds() < start_seconds) return;
    const auto frame = bootytrap::stats::present_x.count.load(std::memory_order_relaxed);
    constexpr unsigned max_samples = 1200;
    constexpr VkDeviceSize bytes = 60;  // three 20-byte indexed draw records
    static std::mutex mutex;
    static std::uint64_t last_frame = UINT64_MAX;
    static unsigned samples = 0;
    static VkBuffer buffer = VK_NULL_HANDLE;
    static VkDeviceMemory memory = VK_NULL_HANDLE;
    static void* mapped = nullptr;
    std::lock_guard lock(mutex);
    if (frame == last_frame || samples == max_samples || !sgprs[4] || !sgprs[5]) return;

    const auto descriptor_base = [](const auto& descriptor) {
        return std::uint64_t(descriptor[0]) | (std::uint64_t(descriptor[1] & 0xffff) << 32);
    };
    const auto descriptor = [&](std::uint64_t va, std::array<std::uint32_t, 4>& words) {
        return rt::memory::read_table(va, words.data(), sizeof(words),
                                     rt::memory::TableSide::placed_title).complete &&
               (words[3] & 0xfff) == 0xfac && descriptor_base(words);
    };
    std::array<std::uint32_t, 4> output{}, groups{}, records{};
    if (!descriptor(sgprs[5], groups) ||
        !descriptor(std::uint64_t(sgprs[4]) + 0xac0, records) ||
        !descriptor(std::uint64_t(sgprs[4]) + 0x1720, output)) return;
    const auto read_word = [&](std::uint64_t va, std::uint32_t& word) {
        std::uint32_t cpu = 0;
        const auto source = state->diag_view(va, &word, &cpu, sizeof(word));
        return source == "slab page" || source == "arena" ||
               source == "bound title page" || source == "bound mirror page";
    };
    std::uint32_t group_offset = 0, output_offset = 0;
    if (!read_word(descriptor_base(groups), group_offset) ||
        !read_word(descriptor_base(records) + (group_offset & ~3u) + 36, output_offset)) return;
    const std::uint64_t va = descriptor_base(output) + (output_offset & ~3u);
    const auto index = std::size_t(va / DeviceState::Window::kBuffer);
    const auto within = va % DeviceState::Window::kBuffer;
    if (index >= state->window.buffers.size() || within + bytes > DeviceState::Window::kBuffer ||
        (va & 0xffff) + bytes > 0x10000) return;
    std::uint32_t first = 0;
    if (!read_word(va, first)) return;
    if (!mapped && !make_host_buffer(bytes * max_samples, buffer, memory, mapped)) return;

    last_frame = frame;
    const VkDeviceSize dst = VkDeviceSize(samples++) * bytes;
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pipeline_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                     0, 1, &before, 0, nullptr, 0, nullptr);
    const VkBufferCopy region{within, dst, bytes};
    copy_buffer(cb, state->window.buffers[index], buffer, 1, &region);
    VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                     0, 1, &host, 0, nullptr, 0, nullptr);
    VkMemoryBarrier resume{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    resume.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    resume.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                     0, 1, &resume, 0, nullptr, 0, nullptr);
    const auto* words = reinterpret_cast<const std::uint32_t*>(static_cast<const std::uint8_t*>(mapped) + dst);
    const auto stamp = bootytrap::log::seconds();
    tree_completed->emplace_back([frame, stamp, va, words] {
        BT_INFO("tree probe", "post-dispatch present %llu at %.3f s output %llx instance counts %u %u %u\n",
                static_cast<unsigned long long>(frame), stamp, static_cast<unsigned long long>(va),
                words[1], words[6], words[11]);
    });
}

void probe_dispatch(const std::array<std::uint32_t, 35>& user_data, std::uintptr_t pipeline) {
    DeviceState* state = g_arena_state;
    if (!state || !state->context) return;
    std::lock_guard lock(state->context->submit_mutex());
    if (bootytrap::sw::get(bootytrap::sw::TREE_PROBE) &&
        bootytrap::gpu_markers::pipeline_name(pipeline).starts_with("fspx/1967ec445cf")) {
        probe_tree(*state, user_data);
        return;
    }
    // Root views behind a 64-bit argument-array pointer in the user SGPRs (XboxBvhBuilder's passes read their root
    // UAVs and SRV through s[0:1], after the root constants: LeafRehydration's u0/u1/t0 at +0x4c/+0x54/+0x5c). The
    // first 8 argument arrays are printed whole. Each 64-bit title address in them is compared once (a BVH is
    // rehydrated once), GPU against title over its first 256 KiB, stopping at a page the GPU does not see: reading
    // window slots back goes through the BAR, and h19's 3 MiB per dispatch held the submit lock until the freeze watch.
    {
        static std::mutex seen_mutex;
        static std::unordered_set<std::uint64_t> seen;
        static std::atomic<unsigned> printed{0};
        for (int i = 0; i + 1 < 16; ++i) {
            const std::uint32_t hi = user_data[i + 1];
            if (hi < 1 || hi > 0xff || user_data[i] % 16) continue;
            const std::uint64_t args = std::uint64_t(hi) << 32 | user_data[i];
            std::uint32_t a[32] = {}, at[32] = {};
            const std::string where = state->diag_view(args, a, at, sizeof a);
            if (printed.fetch_add(1, std::memory_order_relaxed) < 8) {
                std::string words;
                for (int k = 0; k < 32; ++k) {
                    char w[12];
                    std::snprintf(w, sizeof w, " %08x", a[k]);
                    words += w;
                }
                BT_WARN("probe", "  s[%d:%d] args 0x%llx (%s):%s\n", i, i + 1, (unsigned long long)args, where.c_str(),
                        words.c_str());
            }
            for (int k = 0; k + 1 < 32; ++k) {
                if (a[k + 1] < 1 || a[k + 1] > 0xff) continue;
                const std::uint64_t base = std::uint64_t(a[k + 1]) << 32 | a[k];
                {
                    std::lock_guard lock(seen_mutex);
                    if (seen.size() > 65536 || !seen.insert(base).second) continue;
                }
                std::vector<std::uint32_t> g(0x10000 / 4), c(g.size());
                std::uint64_t differ = 0, first = ~0ull, compared = 0;
                std::uint32_t fg = 0, fc = 0;
                std::string sources;
                for (std::uint64_t p = base; p < base + (256u << 10);) {
                    const std::uint64_t n = std::min<std::uint64_t>(base + (256u << 10) - p, 0x10000 - (p & 0xffff));
                    const std::string w = state->diag_view(p, g.data(), c.data(), std::size_t(n));
                    if (sources.find(w) == std::string::npos) sources += (sources.empty() ? "" : "; ") + w;
                    if (w.rfind("bound", 0) != 0 && w != "arena") break;  // not a page the GPU reads
                    for (std::size_t x = 0; x < n / 4; ++x)
                        if (g[x] != c[x]) {
                            if (first == ~0ull) {
                                first = p - base + x * 4;
                                fg = g[x];
                                fc = c[x];
                            }
                            ++differ;
                        }
                    compared += n;
                    p += n;
                }
                char at_text[24] = "-";
                if (first != ~0ull) std::snprintf(at_text, sizeof at_text, "+0x%llx", (unsigned long long)first);
                BT_WARN("probe", "  args +0x%x -> 0x%llx (%s): %llu of 0x%llx compared dwords differ, first at %s "
                        "(GPU %08x, title %08x)\n", k * 4, (unsigned long long)base, sources.c_str(),
                        (unsigned long long)differ, (unsigned long long)compared / 4, at_text, fg, fc);
            }
        }
    }
    std::array<std::int32_t, 32> extents{};
    const bool extents_known = pipeline_table_extents(reinterpret_cast<const void*>(pipeline), extents);
    // The resource heap a shader indexes directly (the dynamic table SGPR, the heap pointer after the root
    // arguments): each other user SGPR small enough to be a heap index names a slot. Each buffer descriptor found
    // there is compared, GPU against title, as the table buffers are (FSPX dfc40c19, h22: its root constant s6 picks
    // the slot of a buffer of per-group records whose bindless index then read an image descriptor)
    for (int r = 4; extents_known && r < 16; ++r) {
        if (extents[r] >= 0 || user_data[r] < 0x10000) continue;
        const std::uint64_t heap = user_data[r];
        for (int i = 4; i < r; ++i) {
            const std::uint32_t index = user_data[i];
            if (index >= 0x100000 || extents[i] != 0) continue;
            std::uint32_t slot[8] = {}, title[8] = {};
            const std::string where = state->diag_view(heap + std::uint64_t(index) * 32, slot, title, sizeof slot);
            std::uint32_t placed_words[8] = {};
            const rt::memory::ReadResult placed_read =
                rt::memory::read_table(heap + std::uint64_t(index) * 32, placed_words, sizeof placed_words,
                                       rt::memory::TableSide::placed_title);
            const bool placed = placed_read.complete;
            const std::uint64_t base = slot[0] | (std::uint64_t(slot[1] & 0xffff) << 32);
            const bool vsharp = (slot[3] & 0xfff) == 0xfac && base && slot[2];
            std::string result = "not a buffer descriptor";
            if (vsharp) {
                const std::uint32_t stride = (slot[1] >> 16) & 0x3fff;
                const bool raw = ((slot[3] >> 28) & 3) == 3;
                const std::uint64_t bytes = std::min<std::uint64_t>(stride && !raw ? std::uint64_t(stride) * slot[2] : slot[2],
                                                                    256u << 10);
                std::vector<std::uint32_t> g(0x10000 / 4), c(g.size());
                std::uint64_t differ = 0, first = ~0ull;
                std::uint32_t fg = 0, fc = 0;
                std::string sources;
                for (std::uint64_t p = base; p < base + bytes;) {
                    const std::uint64_t n = std::min<std::uint64_t>(base + bytes - p, 0x10000 - (p & 0xffff));
                    const std::string w = state->diag_view(p, g.data(), c.data(), std::size_t(n));
                    if (sources.find(w) == std::string::npos) sources += (sources.empty() ? "" : "; ") + w;
                    for (std::size_t x = 0; x < n / 4; ++x)
                        if (g[x] != c[x]) {
                            if (first == ~0ull) {
                                first = p - base + x * 4;
                                fg = g[x];
                                fc = c[x];
                            }
                            ++differ;
                        }
                    p += n;
                }
                char text[400];
                std::snprintf(text, sizeof text, "buffer 0x%llx + 0x%llx (%s): %llu dwords differ, first at +0x%llx "
                              "(GPU %08x, title %08x); %s", (unsigned long long)base, (unsigned long long)bytes,
                              sources.c_str(), (unsigned long long)differ, (unsigned long long)(first == ~0ull ? 0 : first),
                              fg, fc, rt::memory::classify(base, bytes).describe().c_str());
                result = text;
            }
            static std::atomic<unsigned> heap_lines{0};
            const bool differs = !vsharp || result.find(" 0 dwords differ") == std::string::npos ||
                                 (placed && std::memcmp(slot, placed_words, 16) != 0);
            if (!differs && heap_lines.fetch_add(1, std::memory_order_relaxed) >= 32) continue;
            BT_WARN("probe", "  heap s%d 0x%llx slot s%d = %u (%s): GPU %08x %08x %08x %08x | TITLE HEAP %08x %08x %08x "
                    "%08x%s; %s\n", r, (unsigned long long)heap, i, index, where.c_str(), slot[0], slot[1], slot[2],
                    slot[3], placed_words[0], placed_words[1], placed_words[2], placed_words[3],
                    placed ? " [placed_heap_title]" : " (no placed heap)", result.c_str());
        }
    }
    for (int i = 4; i < 16; ++i) {
        const std::uint64_t table = user_data[i];
        if (table < 0x10000 || table % 16 || (extents_known && extents[i] <= 0)) continue;
        const std::uint64_t reach = extents_known ? std::uint64_t(extents[i]) : 0x100;
        std::vector<std::uint32_t> gpu(std::size_t((reach + 15) / 16 * 4)), cpu(gpu.size()), heap(gpu.size());
        for (std::uint64_t at = 0; at < reach;) {
            const std::uint64_t n = std::min<std::uint64_t>(reach - at, 0x10000 - ((table + at) & 0xffff));
            state->diag_view(table + at, gpu.data() + at / 4, cpu.data() + at / 4, std::size_t(n));
            at += n;
        }
        rt::memory::PlacedHeapRange placed_heap;
        const rt::memory::ReadResult placed_read = rt::memory::read_table(
            table, heap.data(), heap.size() * 4, rt::memory::TableSide::placed_title, &placed_heap);
        const bool placed = placed_read.complete;
        const std::uint64_t heap_va = placed_heap.va;
        const void* title_heap = placed_heap.title;
        BT_WARN("probe", "s%d = 0x%llx table, read to +0x%llx; %s\n", i, (unsigned long long)table,
                (unsigned long long)reach,
                placed ? ("placed heap at title " + std::to_string(reinterpret_cast<std::uintptr_t>(title_heap)) +
                          " (decimal), arena 0x" + [&] { char h[24]; std::snprintf(h, sizeof h, "%llx", (unsigned long long)heap_va); return std::string(h); }() +
                          " [" + rt::memory::source_name(placed_read.source) + "]")
                               .c_str()
                       : "no placed heap covers it");
        for (std::size_t q = 0; q + 3 < gpu.size(); q += 4) {
            const std::uint32_t* v = gpu.data() + q;
            const bool differs = placed && std::memcmp(v, heap.data() + q, 16) != 0;
            // Every descriptor up to the shader's reach, not only those whose copies differ (the T#s' formats, sp308)
            BT_WARN("probe", "  +0x%zx GPU %08x %08x %08x %08x | TITLE HEAP %08x %08x %08x %08x%s\n", q * 4, v[0], v[1],
                    v[2], v[3], heap[q], heap[q + 1], heap[q + 2], heap[q + 3], differs ? "  <- differ" : "");
            // Decode and follow the title's words: a heap bound to its slab pages is what the GPU reads, and the
            // arena view of it reads zeros (sp313)
            if (placed) v = heap.data() + q;
            // The second half of a T# (decoded at q - 4) is no descriptor of its own
            if (q % 8 == 4 && q >= 4) {
                bootytrap::gfx10::ImageWords prev{};
                std::copy(v - 4, v + 4, prev.begin());
                if (bootytrap::gfx10::is_image(prev)) continue;
            }
            if (q % 8 == 0 && q + 8 <= gpu.size()) {
                bootytrap::gfx10::ImageWords words{};
                std::copy(v, v + 8, words.begin());
                bootytrap::gfx10::Image image{};
                if (bootytrap::gfx10::is_image(words) && !bootytrap::gfx10::decode(words, image))
                    continue;  // a T# whose fields don't decode: still no buffer
                if (bootytrap::gfx10::is_image(words)) {
                    BT_WARN("probe", "  +0x%zx T#: 0x%llx format %u (VkFormat %d) %ux%u, mips %u..%u, type %u; %s\n", q * 4,
                            (unsigned long long)image.address, image.format,
                            int(bootytrap::gfx10::vulkan_format(image.format)), image.width, image.height,
                            image.first_mip, image.first_mip + image.mip_count - 1, unsigned(image.type),
                            rt::memory::classify(image.address, 1).describe().c_str());
                    continue;  // an image, no buffer to follow
                }
            }
            const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
            if ((v[3] & 0xfff) != 0xfac || !base || !v[2]) continue;
            const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
            const bool raw = ((v[3] >> 28) & 3) == 3;
            const std::uint64_t bytes = stride && !raw ? std::uint64_t(stride) * v[2] : v[2];
            const auto region = rt::os::vm::query(reinterpret_cast<void*>(base));
            const std::string host_text = region ? rt::os::vm::describe(*region) : "no host region";
            const char* host = host_text.c_str();
            // 64 KiB at most: the compare reads window pages back through the BAR under the submit lock, and 4 MiB a
            // dispatch froze the queues (h19, and sp315/sp316 when a T# was read as a V#)
            const std::uint64_t span = std::min<std::uint64_t>(bytes, 64u << 10);
            std::vector<std::uint32_t> g(0x10000 / 4), c(g.size());
            std::uint64_t differ = 0, first = ~0ull;
            std::string where_all, pages;
            for (std::uint64_t at = base; at < base + span;) {
                const std::uint64_t n = std::min<std::uint64_t>(base + span - at, 0x10000 - (at & 0xffff));
                const std::string where = state->diag_view(at, g.data(), c.data(), std::size_t(n));
                if (where_all.find(where) == std::string::npos) where_all += (where_all.empty() ? "" : "; ") + where;
                std::uint64_t page_differ = 0;
                for (std::size_t w = 0; w < n / 4; ++w)
                    if (g[w] != c[w]) {
                        ++page_differ;
                        if (first == ~0ull) first = at - base + w * 4;
                    }
                if (page_differ) {
                    char p[64];
                    std::snprintf(p, sizeof p, " %llx:%llu", (unsigned long long)(at & ~0xffffull), (unsigned long long)page_differ);
                    pages += p;
                }
                differ += page_differ;
                at += n;
            }
            // Up to 512 bytes of the buffer (its whole record range when smaller): constants past 64 bytes (sp308)
            constexpr int kShown = 128;
            const int shown = int(std::min<std::uint64_t>(kShown, std::max<std::uint64_t>(16, (span + 3) / 4)));
            std::uint32_t g16[kShown] = {}, c16[kShown] = {};
            state->diag_view(base, g16, c16, std::size_t(shown) * 4);
            std::string gw, cw;
            for (int k = 0; k < shown; ++k) {
                char t2[12];
                std::snprintf(t2, sizeof t2, " %08x", g16[k]);
                gw += t2;
                std::snprintf(t2, sizeof t2, " %08x", c16[k]);
                cw += t2;
            }
            BT_WARN("probe", "  +0x%zx V# %08x %08x %08x %08x: base 0x%llx stride %u records %u = 0x%llx bytes; %s; "
                    "%s; host %s; GPU vs title over 0x%llx: %llu dwords differ%s%s\n", q * 4, v[0], v[1], v[2], v[3],
                    (unsigned long long)base, stride, v[2], (unsigned long long)bytes, where_all.c_str(),
                    rt::memory::classify(base, bytes).describe().c_str(), host, (unsigned long long)span, (unsigned long long)differ,
                    first == ~0ull ? "" : (", first at +0x" + [&] { char h[24]; std::snprintf(h, sizeof h, "%llx", (unsigned long long)first); return std::string(h); }()).c_str(),
                    pages.empty() ? "" : (" (by page" + pages + ")").c_str());
            BT_WARN("probe", "    GPU  %s\n    TITLE%s\n", gw.c_str(), cw.c_str());
        }
    }
}

int diag_tsharp_status(const std::uint32_t words[8]) {
    DeviceState* state = g_arena_state;
    if (!state) return -1;
    bootytrap::DescriptorKey key{};
    std::memcpy(key.data(), words, sizeof(key));
    std::lock_guard lock(state->descriptor_mutex);
    return state->image_entries.count(key) ? 1 : 0;
}

ID3D12Resource* diag_image_resource(std::uint64_t image_address) {
    std::lock_guard ids(g_image_ids_mutex);
    const auto it = g_image_ids.find(image_address);
    if (it == g_image_ids.end()) return nullptr;
    it->second->AddRef();
    return it->second;
}

ID3D12Resource* diag_alpha_reflection_radiance(std::uint32_t table) {
    DeviceState* state = g_arena_state;
    if (!state || !table) return nullptr;

    // DeferredFallbacksAlpha_SkyProbe loads its radiance UAV T# at s5+0xc0, before the adjacent ray-weight UAV.
    const std::uint64_t slot = std::uint64_t(table) + 0xc0;
    bootytrap::gfx10::ImageWords words{};
    if (!rt::memory::read_table(slot, words.data(), sizeof(words), rt::memory::TableSide::fast).complete)
        return nullptr;
    bootytrap::gfx10::Image image{};
    if (!bootytrap::gfx10::decode(words, image) || image.type != bootytrap::gfx10::ImageType::image_2d ||
        image.format != 36 || image.first_mip || image.mip_count != 1 || image.first_layer || image.layer_count != 1)
        return nullptr;

    std::uint64_t address = image.address;
    if (state->info.raw_descriptors) {
        std::lock_guard lock(state->descriptor_mutex);
        const auto it = state->raw_slots.find(std::uintptr_t(slot));
        if (it != state->raw_slots.end() && it->second.storage && it->second.real == words) {
            address = it->second.address;
        } else {
            // The title can copy the T# to an upload table outside the descriptor-copy API.
            address = 0;
            for (const auto& [_, entry] : state->raw_slots) {
                if (!entry.storage || entry.real != words) continue;
                if (address && address != entry.address) return nullptr;
                address = entry.address;
            }
        }
    }

    ID3D12Resource* resource = address ? diag_image_resource(address) : nullptr;
    if (!resource) return nullptr;
    const auto desc = resource->GetDesc();
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Format == DXGI_FORMAT_R11G11B10_FLOAT &&
        desc.Width == image.width && desc.Height == image.height && desc.DepthOrArraySize == 1 &&
        desc.MipLevels == 1 && desc.SampleDesc.Count == 1 &&
        (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
        return resource;
    resource->Release();
    return nullptr;
}

bool diag_dump_resource(ID3D12Resource* resource, const std::string& file, std::string& summary, unsigned subresource) {
    if (!resource) return false;
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    char text[256];
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        std::snprintf(text, sizeof(text), "buffer of %llu bytes (not dumped)", (unsigned long long)desc.Width);
        summary = text;
        return false;
    }
    ID3D12Device* device = nullptr;
    if (FAILED(resource->GetDevice(IID_PPV_ARGS(&device)))) return false;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT rows = 0;
    UINT64 row_bytes = 0, total = 0;
    device->GetCopyableFootprints(&desc, subresource, 1, 0, &footprint, &rows, &row_bytes, &total);
    device->Release();
    // A 3D texture's subresource holds every depth slice, and ReadFromSubresource without a box copies them all: the
    // buffer is sized for the whole depth (sized for one slice, a 17x17x17 LUT overran the heap by 16 slices and
    // corrupted it, sp22). The dump below keeps slice 0.
    const std::uint64_t depth = std::max<UINT>(footprint.Footprint.Depth, 1);
    if (!rows || !row_bytes || row_bytes * rows * depth > (256ull << 20)) return false;
    std::vector<std::uint8_t> bytes(std::size_t(row_bytes * rows * depth));
    const HRESULT hr =
        resource->ReadFromSubresource(bytes.data(), UINT(row_bytes), UINT(row_bytes * rows), subresource, nullptr);
    if (FAILED(hr)) {
        std::snprintf(text, sizeof(text), "%llux%u format %u: ReadFromSubresource failed 0x%08lx",
                      (unsigned long long)desc.Width, desc.Height, unsigned(desc.Format), (unsigned long)hr);
        summary = text;
        return false;
    }
    std::uint64_t sum = 1469598103934665603ull, nonzero = 0;
    for (const std::uint8_t b : bytes) {
        sum = (sum ^ b) * 1099511628211ull;
        nonzero += b != 0;
    }
    const std::size_t texel = std::max<std::size_t>(1, std::size_t(row_bytes / std::max<UINT64>(1, desc.Width)));
    bool uniform = true;
    for (std::size_t i = texel; i < bytes.size() && uniform; i += texel)
        uniform = std::memcmp(bytes.data(), bytes.data() + i, texel) == 0;
    if (std::FILE* f = std::fopen(file.c_str(), "wb")) {
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
    }
    std::string first;
    for (std::size_t i = 0; i < std::min<std::size_t>(texel, 16); ++i) {
        char b[4];
        std::snprintf(b, sizeof(b), "%02x", bytes[i]);
        first += b;
    }
    std::snprintf(text, sizeof(text),
                  "%llux%u format %u row %llu rows %u: checksum %016llx, %.1f%% nonzero bytes, %s (first texel %s)",
                  (unsigned long long)desc.Width, desc.Height, unsigned(desc.Format), (unsigned long long)row_bytes,
                  rows, (unsigned long long)sum, 100.0 * double(nonzero) / double(bytes.size()),
                  uniform ? "UNIFORM" : "varied", first.c_str());
    summary = text;
    return true;
}

namespace vkd {
// BOOTYTRAP_WARM=fspx: before the title gets its device, every FSPX compute pipeline is compiled once as create_compute
// makes it (layout, push block, subgroup size), so Mesa's disk cache holds them and the game's own compiles are hits.
// BOOTYTRAP_WARM_THREADS workers (default: every hardware thread), largest modules first; a compile starts while the
// SPIR-V in flight stays within BOOTYTRAP_WARM_BUDGET_MB (default 16) and free memory above BOOTYTRAP_WARM_RESERVE_MB
// (default 3072), or when none runs (sp180, sp181: compiles of the large modules side by side ran out of memory).
// The game goes on afterwards; BOOTYTRAP_WARM_EXIT=1 ends the process instead, once Mesa has had time to write the
// last entries.
bool warm_fspx_on() { return sw::get(sw::WARM) == "fspx"; }

void warm_fspx_pipelines(DeviceState& device) {
    const bootytrap::ShaderLibrary* library = device.library();
    if (!library) {
        BT_WARN("warm", "no translated shaders: nothing to warm\n");
        return;
    }
    auto& vk = device.context->vk;
    const VkDevice dev = device.info.device;
    std::uint32_t max_lds = UINT32_MAX;
    if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
            device.info.get_instance_proc ? device.info.get_instance_proc(device.info.instance,
                                                                            "vkGetPhysicalDeviceProperties")
                                          : nullptr)) {
        VkPhysicalDeviceProperties props{};
        get_props(device.info.physical, &props);
        max_lds = props.limits.maxComputeSharedMemorySize;
    }
    struct Job {
        const bootytrap::ShaderEntry* entry;
        std::uintmax_t bytes;
    };
    std::vector<Job> jobs;
    std::size_t skipped = 0;
    for (const bootytrap::ShaderEntry* e : library->fspx_programs()) {
        if (e->stage != "cs" || (e->binding_count && !device.bindless) || e->lds_bytes > max_lds) {
            ++skipped;
            continue;
        }
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(library->directory() / (e->name + ".spv"), ec);
        if (ec) {
            ++skipped;
            continue;
        }
        jobs.push_back({e, bytes});
    }
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.bytes > b.bytes; });

    const unsigned threads = sw::is_set(sw::WARM_THREADS) ? unsigned(sw::get(sw::WARM_THREADS))
                                                          : std::max(1u, std::thread::hardware_concurrency());
    const std::uint64_t budget = sw::get(sw::WARM_BUDGET_MB) << 20;
    const std::uint64_t reserve = sw::get(sw::WARM_RESERVE_MB) << 20;

    std::mutex mutex;
    std::condition_variable freed;
    std::uint64_t in_flight = 0;
    unsigned running = 0;
    std::atomic<std::size_t> next{0}, done{0}, failed{0};
    const ULONGLONG start = rt::os::tick_ms();
    // The process's cgroup (run-game.sh's scope, MemoryMax=10G) ends it well before the machine runs out, so free
    // memory is the smaller of the two; the cgroup files through Wine's Z: drive
    std::string cgroup_dir;
    if (std::ifstream f("Z:/proc/self/cgroup"); f) {
        std::string line;
        while (std::getline(f, line))
            if (line.rfind("0::", 0) == 0) cgroup_dir = "Z:/sys/fs/cgroup" + line.substr(3);
    }
    const auto read_u64 = [](const std::string& path) -> std::optional<std::uint64_t> {
        std::ifstream f(path);
        std::string v;
        if (!f || !(f >> v) || v == "max") return std::nullopt;
        return std::strtoull(v.c_str(), nullptr, 10);
    };
    const auto available = [&] {
        const rt::os::vm::MemoryStatus ms = rt::os::vm::memory_status();
        std::uint64_t free = ms.total_physical ? ms.available_physical : UINT64_MAX;
        if (!cgroup_dir.empty())
            if (const auto max = read_u64(cgroup_dir + "/memory.max"))
                if (const auto current = read_u64(cgroup_dir + "/memory.current"))
                    free = std::min(free, *max > *current ? *max - *current : 0);
        return free;
    };
    BT_INFO("warm", "compiling %zu FSPX pipelines on %u threads (%zu skipped), %llu MiB of SPIR-V at once, %llu MiB "
            "of memory kept free; %llu MiB free now%s\n", jobs.size(), threads, skipped,
            (unsigned long long)(budget >> 20), (unsigned long long)(reserve >> 20),
            (unsigned long long)(available() >> 20), cgroup_dir.empty() ? "" : " (cgroup limit counted)");
    const auto work = [&] {
        for (;;) {
            const std::size_t i = next.fetch_add(1);
            if (i >= jobs.size()) return;
            const Job& job = jobs[i];
            {
                std::unique_lock lock(mutex);
                // 0 for either: no limit (the cgroup swaps rather than ends the process, run-game.sh)
                while (running && ((budget && in_flight + job.bytes > budget) || (reserve && available() < reserve)))
                    freed.wait_for(lock, std::chrono::milliseconds(50));
                in_flight += job.bytes;
                ++running;
            }
            const bootytrap::ShaderEntry& entry = *job.entry;
            bool ok = false;
            const auto words = library->spirv_shared(entry);
            VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            module_info.codeSize = words->size() * 4;
            module_info.pCode = words->data();
            VkShaderModule module = VK_NULL_HANDLE;
            if (!words->empty() && vk.vkCreateShaderModule(dev, &module_info, nullptr, &module) == VK_SUCCESS) {
                const std::uint32_t push_bytes =
                    entry.thread_limit ? bootytrap::kThreadLimitUserDataBytes : bootytrap::kUserDataBytes;
                const VkPipelineLayout layout = shared_pipeline_layout(
                    dev, vk.vkCreatePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                    entry.binding_count ? device.bindless->layout() : VK_NULL_HANDLE, push_bytes);
                VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                info.stage.module = module;
                info.stage.pName = "main";
                info.layout = layout;
                VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{};
                bootytrap::apply_subgroup_request(bootytrap::decide_subgroup_size(entry, device.info.subgroup), size,
                                                  info.stage);
                VkPipeline pipeline = VK_NULL_HANDLE;
                if (layout) {
                    const std::string shown =
                        entry.label.empty() ? entry.name : entry.label.substr(0, entry.label.find('|'));
                    const bool stats = bootytrap::pipeline_stats::want(entry.name + " " + shown, info.flags);
                    const DeviceState::PipelineCacheRef cache = device.lease_pipeline_cache();
                    ok = vk.vkCreateComputePipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) == VK_SUCCESS;
                    if (ok && stats) bootytrap::pipeline_stats::report(dev, pipeline, entry.name + " " + shown);
                }
                if (pipeline) vk.vkDestroyPipeline(dev, pipeline, nullptr);
                vk.vkDestroyShaderModule(dev, module, nullptr);
            }
            if (!ok) {
                failed.fetch_add(1);
                BT_WARN("warm", "%s did not compile\n", entry.name.c_str());
            }
            {
                std::lock_guard lock(mutex);
                in_flight -= job.bytes;
                --running;
            }
            freed.notify_all();
            done.fetch_add(1);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) pool.emplace_back(work);
    while (done.load() < jobs.size()) {
        rt::os::sleep_ms(10000);
        const double s = double(rt::os::tick_ms() - start) / 1000.0;
        const std::size_t d = done.load();
        BT_INFO("warm", "%zu of %zu FSPX pipelines in %.0f s, %zu failed; %llu MiB free\n", d, jobs.size(), s,
                failed.load(), (unsigned long long)(available() >> 20));
    }
    for (auto& t : pool) t.join();
    BT_INFO("warm", "%zu FSPX pipelines compiled in %.0f s, %zu failed\n", jobs.size() - failed.load(),
            double(rt::os::tick_ms() - start) / 1000.0, failed.load());
    if (sw::get(sw::WARM_EXIT)) {
        BT_INFO("warm", "ending the process (BOOTYTRAP_WARM_EXIT=1) after giving the shader cache 15 s\n");
        std::fflush(stdout);
        std::fflush(stderr);
        rt::os::sleep_ms(15000);
        rt::os::exit_process(0);
    }
}

// DEBUG (BOOTYTRAP_PROBE_FSPX_ALONE=<fspx name prefix>[@x,y,z], default 79,1,1; was BOOTYTRAP_PROBE_DISPATCH, which
// the in-game probe also reads, sp311): after the warm-up, one FSPX compute
// pipeline is created as create_compute makes it and dispatched once on the device's queue, its tables (user SGPRs
// s4, s5) and heap all in one zeroed buffer, then the process ends. Whether the waves of a pipeline launch at all,
// without the game (sp207-sp211: fspx/2ef0991b's ExecuteIndirect never drained, SPI busy, no wave active)
void probe_fspx_dispatch(DeviceState& device) {
    if (!sw::is_set(sw::PROBE_FSPX_ALONE)) return;
    std::string prefix = sw::get(sw::PROBE_FSPX_ALONE);
    std::uint32_t groups[3] = {79, 1, 1};
    if (const auto at = prefix.find('@'); at != std::string::npos) {
        std::sscanf(prefix.c_str() + at + 1, "%u,%u,%u", &groups[0], &groups[1], &groups[2]);
        prefix.resize(at);
    }
    if (prefix.rfind("fspx/", 0) != 0) prefix = "fspx/" + prefix;
    const auto finish = [](int code) {
        std::fflush(stdout);
        std::fflush(stderr);
        rt::os::exit_process(code);
    };
    const bootytrap::ShaderLibrary* library = device.library();
    const bootytrap::ShaderEntry* entry = nullptr;
    if (library)
        for (const bootytrap::ShaderEntry* e : library->fspx_programs())
            if (e->stage == "cs" && e->name.rfind(prefix, 0) == 0) entry = e;
    if (!entry) {
        BT_WARN("probe", "no FSPX compute program %s\n", prefix.c_str());
        finish(1);
    }
    auto& vk = device.context->vk;
    const VkDevice dev = device.info.device;
    const auto words = library->spirv_shared(*entry);
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = words->size() * 4;
    module_info.pCode = words->data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (words->empty() || vk.vkCreateShaderModule(dev, &module_info, nullptr, &module) != VK_SUCCESS) {
        BT_WARN("probe", "%s: no shader module\n", entry->name.c_str());
        finish(1);
    }
    const std::uint32_t push_bytes = entry->thread_limit ? bootytrap::kThreadLimitUserDataBytes : bootytrap::kUserDataBytes;
    const bool uses_set = entry->binding_count && device.bindless;
    const VkPipelineLayout layout = shared_pipeline_layout(dev, vk.vkCreatePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                                           uses_set ? device.bindless->layout() : VK_NULL_HANDLE,
                                                           push_bytes);
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = layout;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{};
    bootytrap::apply_subgroup_request(bootytrap::decide_subgroup_size(*entry, device.info.subgroup), size, info.stage);
    VkPipeline pipeline = VK_NULL_HANDLE;
    {
        const DeviceState::PipelineCacheRef cache = device.lease_pipeline_cache();
        if (!layout || vk.vkCreateComputePipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) != VK_SUCCESS) {
            BT_WARN("probe", "%s: no pipeline\n", entry->name.c_str());
            finish(1);
        }
    }
    vk.vkDestroyShaderModule(dev, module, nullptr);

    // One zeroed host-visible buffer is the heap: the tables at console VAs 0x10000 and 0x20000 and whatever they name
    constexpr VkDeviceSize kBytes = 64ull << 20;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = kBytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (vk.vkCreateBuffer(dev, &bi, nullptr, &buffer) != VK_SUCCESS) finish(1);
    VkMemoryRequirements req{};
    vk.vkGetBufferMemoryRequirements(dev, buffer, &req);
    VkPhysicalDeviceMemoryProperties props{};
    if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            device.info.get_instance_proc(device.info.instance, "vkGetPhysicalDeviceMemoryProperties")))
        get_props(device.info.physical, &props);
    const std::uint32_t type = bootytrap::first_memory_type(
        props, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (type == UINT32_MAX || vk.vkAllocateMemory(dev, &ai, nullptr, &memory) != VK_SUCCESS ||
        vk.vkBindBufferMemory(dev, buffer, memory, 0) != VK_SUCCESS ||
        vk.vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
        BT_WARN("probe", "no host-visible buffer\n");
        finish(1);
    }
    std::memset(mapped, 0, std::size_t(kBytes));
    VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bda.buffer = buffer;
    bootytrap::ShaderUserData data{};
    data.s[4] = 0x10000;
    data.s[5] = 0x20000;
    data.heap_base = vk.vkGetBufferDeviceAddress(dev, &bda);

    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = device.info.queue_family;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandBufferCount = 1;
    if (vk.vkCreateCommandPool(dev, &pi, nullptr, &pool) != VK_SUCCESS) finish(1);
    cai.commandPool = pool;
    if (vk.vkAllocateCommandBuffers(dev, &cai, &cb) != VK_SUCCESS) finish(1);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk.vkBeginCommandBuffer(cb, &begin);
    if (uses_set) {
        std::lock_guard lock(device.descriptor_mutex);
        if (!device.bindless->fallbacks_ready()) device.bindless->record_fallback_init(cb);
        device.bindless->flush(cb, 0);
        const VkDescriptorSet set = device.bindless->set();
        vk.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    }
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vk.vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, &data);
    vk.vkCmdDispatch(cb, groups[0], groups[1], groups[2]);
    vk.vkEndCommandBuffer(cb);

    VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &st};
    VkSemaphore done = VK_NULL_HANDLE;
    vk.vkCreateSemaphore(dev, &sci, nullptr, &done);
    const std::uint64_t one = 1;
    VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ts.signalSemaphoreValueCount = 1;
    ts.pSignalSemaphoreValues = &one;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &done;
    BT_INFO("probe", "%s: dispatching %ux%ux%u groups (heap 0x%llx, %s)\n", entry->name.c_str(), groups[0], groups[1],
            groups[2], (unsigned long long)data.heap_base, uses_set ? "bindless set bound" : "no set");
    const ULONGLONG start = rt::os::tick_ms();
    VkResult r = vk.vkQueueSubmit(device.info.queue, 1, &submit, VK_NULL_HANDLE);
    if (r == VK_SUCCESS) {
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &done;
        wait.pValues = &one;
        r = vk.vkWaitSemaphores(dev, &wait, 10ull * 1000 * 1000 * 1000);
    }
    const ULONGLONG took = rt::os::tick_ms() - start;
    if (r == VK_SUCCESS)
        BT_INFO("probe", "%s: finished in %llu ms\n", entry->name.c_str(), (unsigned long long)took);
    else
        BT_WARN("probe", "%s: not finished after %llu ms (%d)\n", entry->name.c_str(), (unsigned long long)took, int(r));
    finish(r == VK_SUCCESS ? 0 : 2);
}

// DEBUG (BOOTYTRAP_PROBE_SPIN=<SPIR-V file>): a compute shader whose lanes poll a flag (push constants: its device
// address) is dispatched 79x1x1; at 1.5 s the log names it as a stalled list, which makes run-game.sh dump the waves
// with umr; at 5 s the flag is set and the dispatch must finish. Checks that umr lists running waves on this device
void probe_spin_dispatch(DeviceState& device) {
    if (!sw::is_set(sw::PROBE_SPIN)) return;
    const char* path = sw::get(sw::PROBE_SPIN).c_str();
    const auto finish = [](int code) {
        std::fflush(stdout);
        std::fflush(stderr);
        rt::os::exit_process(code);
    };
    std::ifstream f(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.size() < 20 || bytes.size() % 4) {
        BT_WARN("probe", "spin: cannot read %s\n", path);
        finish(1);
    }
    auto& vk = device.context->vk;
    const VkDevice dev = device.info.device;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = bytes.size();
    mi.pCode = reinterpret_cast<const std::uint32_t*>(bytes.data());
    VkShaderModule module = VK_NULL_HANDLE;
    if (vk.vkCreateShaderModule(dev, &mi, nullptr, &module) != VK_SUCCESS) finish(1);
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &range;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (vk.vkCreatePipelineLayout(dev, &li, nullptr, &layout) != VK_SUCCESS) finish(1);
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) != VK_SUCCESS) finish(1);

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = 4096;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (vk.vkCreateBuffer(dev, &bi, nullptr, &buffer) != VK_SUCCESS) finish(1);
    VkMemoryRequirements req{};
    vk.vkGetBufferMemoryRequirements(dev, buffer, &req);
    VkPhysicalDeviceMemoryProperties props{};
    if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            device.info.get_instance_proc(device.info.instance, "vkGetPhysicalDeviceMemoryProperties")))
        get_props(device.info.physical, &props);
    const std::uint32_t type = bootytrap::first_memory_type(
        props, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (type == UINT32_MAX || vk.vkAllocateMemory(dev, &ai, nullptr, &memory) != VK_SUCCESS ||
        vk.vkBindBufferMemory(dev, buffer, memory, 0) != VK_SUCCESS ||
        vk.vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        finish(1);
    auto* flag = static_cast<volatile std::uint32_t*>(mapped);
    flag[0] = 0;
    VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bda.buffer = buffer;
    const std::uint64_t address = vk.vkGetBufferDeviceAddress(dev, &bda);

    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = device.info.queue_family;
    VkCommandPool pool = VK_NULL_HANDLE;
    if (vk.vkCreateCommandPool(dev, &pi, nullptr, &pool) != VK_SUCCESS) finish(1);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (vk.vkAllocateCommandBuffers(dev, &cai, &cb) != VK_SUCCESS) finish(1);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk.vkBeginCommandBuffer(cb, &begin);
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vk.vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &address);
    vk.vkCmdDispatch(cb, 79, 1, 1);
    vk.vkEndCommandBuffer(cb);
    VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &st};
    VkSemaphore done = VK_NULL_HANDLE;
    vk.vkCreateSemaphore(dev, &sci, nullptr, &done);
    const std::uint64_t one = 1;
    VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ts.signalSemaphoreValueCount = 1;
    ts.pSignalSemaphoreValues = &one;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &done;
    if (vk.vkQueueSubmit(device.info.queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS) finish(1);
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &done;
    wait.pValues = &one;
    rt::os::sleep_ms(1500);
    const bool early = vk.vkWaitSemaphores(dev, &wait, 0) == VK_SUCCESS;
    BT_WARN("probe", "spin: list 0 has not finished, at command 0 (spinning on purpose%s, the flag is set at 5 s)\n",
            early ? "; but it already finished" : "");
    rt::os::sleep_ms(3500);
    flag[0] = 1;
    const VkResult r = vk.vkWaitSemaphores(dev, &wait, 3ull * 1000 * 1000 * 1000);
    BT_INFO("probe", "spin: %s after the flag was set\n", r == VK_SUCCESS ? "finished" : "NOT finished");
    rt::os::sleep_ms(1000);
    finish(r == VK_SUCCESS ? 0 : 2);
}
}  // namespace vkd
}  // namespace rt::d3d12
