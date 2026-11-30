// DEBUG: the list probe's per-draw snapshots: resources, buffers, targets, draws and step inputs.
#include "d3d12/xs/proxy.h"

namespace rt::d3d12_xs {
namespace xsd {
namespace list_probe {
// A captured list's render and depth targets as it leaves them: each copied into a readback buffer by the list itself
// (its last commands), read and written by the dump queue a few presents later. A readback of the target itself
// after the frame would show it much later, cleared or drawn over by then.
// Subresource 0 of `resource` copied by the list into a readback buffer here (so it shows the resource as it is at this
// point of the list), read back and written by the dump queue a few presents later as <name>.raw. `budget` names the
// byte budget it counts against: the capture's (BOOTYTRAP_CAPTURE_MB) or the step inputs' (BOOTYTRAP_CAPTURE_INPUTS_MB).
// False when it was skipped.
bool diag_snapshot_resource(Probe* self, ID3D12GraphicsCommandList* l, ID3D12Resource* resource, const std::string& name,
                            const char* when, bool inputs_budget, UINT sub = 0) {
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) return false;
    ID3D12Device* device = nullptr;
    if (FAILED(resource->GetDevice(IID_PPV_ARGS(&device))) || !device) return false;
    DiagDump d{};
    UINT64 total = 0;
    device->GetCopyableFootprints(&desc, sub, 1, 0, &d.footprint, &d.rows, &d.row_bytes, &total);
    if (sub) d.width = d.footprint.Footprint.Width, d.height = d.footprint.Footprint.Height;
    // The capture's snapshot memory (diag_capture_budget, or the inputs' own): later snapshots are skipped and named in
    // the log
    bool room = true;
    {
        static std::uint64_t used[2] = {0, 0}, capture[2] = {~0ull, ~0ull};
        static const std::uint64_t inputs_budget_bytes = sw::get(sw::CAPTURE_INPUTS_MB) << 20;
        const int k = inputs_budget ? 1 : 0;
        const auto& frames = bootytrap::diag::state().frames;
        const std::uint64_t first = frames.empty() ? 0 : frames.front();
        std::lock_guard lock(g_diag_mutex);
        if (capture[k] != first) capture[k] = first, used[k] = 0;
        room = used[k] + total <= (inputs_budget ? inputs_budget_bytes : diag_capture_budget());
        if (room) used[k] += total;
    }
    if (!room) {
        bootytrap::diag::log("SKIP L%u %s: %llu bytes over BOOTYTRAP_CAPTURE_%s", self->id, name.c_str(),
                             (unsigned long long)total, inputs_budget ? "INPUTS_MB" : "MB");
        device->Release();
        return false;
    }
    const std::uint64_t offset = total ? diag_arena_take(device, total) : ~0ull;
    device->Release();
    if (offset == ~0ull) {
        bootytrap::diag::log("SKIP L%u %s: %llu bytes, BOOTYTRAP_CAPTURE_POOL_MB full", self->id, name.c_str(),
                             (unsigned long long)total);
        return false;
    }
    d.readback = g_diag_arena.buffer;
    d.footprint.Offset = offset;
    d.list = self->id;
    d.bytes = total;
    D3D12_TEXTURE_COPY_LOCATION dst{d.readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = d.footprint;
    D3D12_TEXTURE_COPY_LOCATION src{resource, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    src.SubresourceIndex = sub;
    l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    resource->AddRef();
    d.resource = resource;
    d.name = name;
    d.when = when;
    d.due = bootytrap::diag::frame() + 3;
    std::lock_guard lock(g_diag_mutex);
    g_diag_dumps.push_back(std::move(d));
    return true;
}

// BOOTYTRAP_CAPTURE_ONLY=<part of a pipeline name>[,...]: image snapshots (list-end targets and images, step inputs)
// only in lists where such a pipeline runs, the inputs from its first draw or dispatch on; the log stays complete.
// The pool fills with the lists recorded first before the frame's submit can drain it (sp339, sp340: the post chain's
// scene image skipped every time).
const std::vector<std::string>& capture_only_parts() {
    static const std::vector<std::string> parts = [] {
        std::vector<std::string> out;
        for (std::string rest = sw::get(sw::CAPTURE_ONLY); !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    return parts;
}

bool diag_snap_allowed(const Probe* self) { return capture_only_parts().empty() || self->snap_only_hit; }

// The indirect argument and count ranges ExecuteIndirect reads in BOOTYTRAP_CAPTURE_ONLY lists, any frame: a captured
// list whose tables name one (the pass writing a filtered pass's draw counts) is captured too
std::mutex g_capture_watch_mutex;
std::vector<std::pair<std::uint64_t, std::uint64_t>> g_capture_watch;  // [begin, end) VAs

void capture_watch_add(std::uint64_t va, std::uint64_t bytes) {
    if (!va || !bytes) return;
    std::lock_guard lock(g_capture_watch_mutex);
    for (const auto& [b, e] : g_capture_watch)
        if (b == va && e == va + bytes) return;
    if (g_capture_watch.size() < 4096) g_capture_watch.emplace_back(va, va + bytes);
}

bool capture_watched(std::uint64_t base, std::uint64_t size) {
    std::lock_guard lock(g_capture_watch_mutex);
    for (const auto& [b, e] : g_capture_watch)
        if (b < base + size && base < e) return true;
    return false;
}

// `bytes` of a buffer from `offset`, copied by the list into the readback arena here (as diag_snapshot_resource does
// for images); written as <name>.raw
bool diag_snapshot_buffer(Probe* self, ID3D12GraphicsCommandList* l, ID3D12Resource* buffer, std::uint64_t offset,
                          std::uint64_t bytes, const std::string& name, const char* when) {
    if (!buffer || !bytes) return false;
    const D3D12_RESOURCE_DESC desc = buffer->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || offset >= desc.Width) return false;
    bytes = std::min<std::uint64_t>(bytes, desc.Width - offset);
    ID3D12Device* device = nullptr;
    if (FAILED(buffer->GetDevice(IID_PPV_ARGS(&device))) || !device) return false;
    const std::uint64_t at = diag_arena_take(device, bytes);
    device->Release();
    if (at == ~0ull) {
        bootytrap::diag::log("SKIP L%u %s: %llu bytes, BOOTYTRAP_CAPTURE_POOL_MB full", self->id, name.c_str(),
                             (unsigned long long)bytes);
        return false;
    }
    DiagDump d{};
    d.readback = g_diag_arena.buffer;
    d.footprint.Offset = at;
    d.footprint.Footprint.RowPitch = UINT(bytes);
    d.rows = 1;
    d.row_bytes = bytes;
    d.width = UINT(bytes);
    d.height = 1;
    d.list = self->id;
    d.bytes = bytes;
    l->CopyBufferRegion(d.readback, at, buffer, offset, bytes);
    buffer->AddRef();
    d.resource = buffer;
    d.name = name;
    d.when = when;
    d.due = bootytrap::diag::frame() + 3;
    std::lock_guard lock(g_diag_mutex);
    g_diag_dumps.push_back(std::move(d));
    return true;
}

void diag_snapshot_targets(Probe* self, ID3D12GraphicsCommandList* l) {
    if (!diag_snap_allowed(self)) {
        for (ID3D12Resource* image : self->diag_images) image->Release();
        self->diag_images.clear();
        self->diag_seen_images.clear();
        self->diag_targets.clear();
        return;
    }
    for (const auto& [target, sub] : self->diag_targets) {
        const bool depth = (target->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
        char name[96];
        std::snprintf(name, sizeof(name), "f%llu_L%u_%s_%p%s", (unsigned long long)bootytrap::diag::frame(), self->id,
                      depth ? "ds" : "rt", static_cast<void*>(target), sub ? ("_s" + std::to_string(sub)).c_str() : "");
        diag_snapshot_resource(self, l, target, name, "snapshot at the list's end", false, sub);
    }
    // The images the list's steps read (diag_step_inputs), as the list leaves them: a compute's outputs among them
    for (ID3D12Resource* image : self->diag_images) {
        char name[96];
        std::snprintf(name, sizeof(name), "f%llu_L%u_end_img_%p", (unsigned long long)bootytrap::diag::frame(),
                      self->id, static_cast<void*>(image));
        diag_snapshot_resource(self, l, image, name, "input image at the list's end", true);
        image->Release();
    }
    self->diag_images.clear();
    self->diag_seen_images.clear();
    self->diag_targets.clear();
}

// DEBUG: a captured list's render target 0 after each of its draws, copied by the list itself like
// diag_snapshot_targets. BOOTYTRAP_CAPTURE_RECT=x,y,w,h crops it (default the whole target) and BOOTYTRAP_CAPTURE_DRAW_MB
// (default 768, 0 off) caps the readback memory one capture's draw snapshots take.
// BOOTYTRAP_CAPTURE_STEPS=<part of a pipeline name>[,...]: only lists where such a pipeline runs, from its first draw or
// dispatch on, every draw and dispatch after it, at most BOOTYTRAP_CAPTURE_STEPS_PER_LIST (default 24) per list.
// `step` names a dispatch or an indirect command, snapshot only with BOOTYTRAP_CAPTURE_STEPS
void diag_snapshot_draw(Probe* self, ID3D12GraphicsCommandList* l, const char* step) {
    namespace dg = bootytrap::diag;
    static const std::vector<std::string> steps = [] {
        std::vector<std::string> out;
        for (std::string rest = sw::get(sw::CAPTURE_STEPS); !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    static const unsigned per_list = unsigned(sw::get(sw::CAPTURE_STEPS_PER_LIST));
    if (step && steps.empty() && !self->snap_forced) return;
    const char* kind = step ? step : "draw";
    const unsigned draw = self->diag_draws++;
    if (self->snap_forced) {
        if (self->diag_step_snaps++ >= per_list) return;
    } else if (!steps.empty()) {
        if (!self->diag_steps) {
            const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
            if (std::none_of(steps.begin(), steps.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; }))
                return;
            self->diag_steps = true;
            dg::log("L%u step snapshots from %s %u (%s)", self->id, kind, draw,
                    name.substr(0, 120).c_str());
        }
        if (self->diag_step_snaps++ >= per_list) return;
    }
    // BOOTYTRAP_CAPTURE_DRAW_RT=<index>[,...] (default 0): the render targets snapshot after each draw (4: the G-buffer's
    // velocity, sp358)
    static const std::vector<unsigned> draw_rts = [] {
        std::vector<unsigned> out;
        for (std::string rest = sw::get(sw::CAPTURE_DRAW_RT); !rest.empty();) {
            const std::size_t comma = rest.find(',');
            const unsigned k = unsigned(std::strtoul(rest.substr(0, comma).c_str(), nullptr, 10));
            if (k < 8) out.push_back(k);
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    for (const unsigned rt_index : draw_rts) {
        ID3D12Resource* target = rt_index ? self->diag_rts[rt_index].first : self->diag_rt0;
        const UINT rt_sub = rt_index ? self->diag_rts[rt_index].second : self->diag_rt0_sub;
        if (!target) continue;
        static const std::uint64_t budget = sw::get(sw::CAPTURE_DRAW_MB) << 20;
        static const D3D12_BOX rect = [] {
            D3D12_BOX b{0, 0, 0, ~0u, ~0u, 1};
            unsigned x = 0, y = 0, w = 0, h = 0;
            if (std::sscanf(sw::get(sw::CAPTURE_RECT).c_str(), "%u,%u,%u,%u", &x, &y, &w, &h) == 4)
                b = {x, y, 0, x + w, y + h, 1};
            return b;
        }();
        const D3D12_RESOURCE_DESC desc = target->GetDesc();
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) continue;
        const UINT sub = rt_sub, mip = sub % std::max<UINT>(1, desc.MipLevels);
        const UINT mip_w = std::max<UINT>(1, UINT(desc.Width) >> mip), mip_h = std::max<UINT>(1, desc.Height >> mip);
        D3D12_BOX box = rect;
        box.right = std::min<UINT>(box.right, mip_w);
        box.bottom = std::min<UINT>(box.bottom, mip_h);
        if (box.left >= box.right || box.top >= box.bottom) continue;
        ID3D12Device* device = nullptr;
        if (FAILED(target->GetDevice(IID_PPV_ARGS(&device))) || !device) continue;
        D3D12_RESOURCE_DESC crop = desc;
        crop.Width = box.right - box.left;
        crop.Height = box.bottom - box.top;
        crop.MipLevels = 1;
        crop.DepthOrArraySize = 1;
        DiagDump d{};
        UINT64 total = 0;
        device->GetCopyableFootprints(&crop, 0, 1, 0, &d.footprint, &d.rows, &d.row_bytes, &total);
        if (!total || g_diag_draw_bytes.fetch_add(total) + total > budget) {
            device->Release();
            static std::atomic<bool> said{false};
            if (!said.exchange(true)) dg::log("L%u draw %u: draw snapshots over BOOTYTRAP_CAPTURE_DRAW_MB, no more", self->id, draw);
            continue;
        }
        const std::uint64_t offset = diag_arena_take(device, total);
        device->Release();
        if (offset == ~0ull) {
            dg::log("SKIP L%u draw %u: %llu bytes, BOOTYTRAP_CAPTURE_POOL_MB full", self->id, draw, (unsigned long long)total);
            continue;
        }
        d.readback = g_diag_arena.buffer;
        d.footprint.Offset = offset;
        d.list = self->id;
        d.bytes = total;
        D3D12_TEXTURE_COPY_LOCATION dst{d.readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        dst.PlacedFootprint = d.footprint;
        D3D12_TEXTURE_COPY_LOCATION src{target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        src.SubresourceIndex = sub;
        l->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
        target->AddRef();
        d.resource = target;
        d.width = box.right - box.left;
        d.height = box.bottom - box.top;
        char name[96], when[96];
        std::snprintf(name, sizeof(name), "f%llu_L%u_d%03u_rt%s_%p%s", (unsigned long long)dg::frame(), self->id, draw,
                      rt_index ? std::to_string(rt_index).c_str() : "", static_cast<void*>(target),
                      sub ? ("_s" + std::to_string(sub)).c_str() : "");
        std::snprintf(when, sizeof(when), "after %s %u, rect %u,%u %ux%u", kind, draw, box.left,
                      box.top, d.width, d.height);
        d.name = name;
        d.when = when;
        d.due = dg::frame() + 3;
        dg::log("L%u   -> %s %u snapshot %s", self->id, kind, draw, name);
        std::lock_guard lock(g_diag_mutex);
        g_diag_dumps.push_back(std::move(d));
    }
}

// DEBUG (BOOTYTRAP_SNAPSHOT_FIRST=<part of a pipeline name>[,...], BOOTYTRAP_SNAPSHOT_LISTS=N, default 3): the first N
// lists where such a pipeline draws or dispatches get render-target snapshots after it and every later draw and
// dispatch, without a capture: the first frames of a pass (the sky's first paraboloid map, before the ambient loop is
// poisoned, sp314), which F11 cannot reach. Needs the diag log on (BOOTYTRAP_DIAG_DIR, with BOOTYTRAP_DIAG_FRAMES
// set past the run so no frame is captured) for the dump writer.
const std::vector<std::string>& snapshot_first_parts() {
    static const std::vector<std::string> parts = [] {
        std::vector<std::string> out;
        for (std::string rest = sw::get(sw::SNAPSHOT_FIRST); !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    return parts;
}

void snapshot_first(Probe* self, ID3D12GraphicsCommandList* l, const char* step) {
    if (self->diag || snapshot_first_parts().empty() || !bootytrap::diag::on()) return;
    if (!self->snap_forced) {
        static const unsigned lists = unsigned(sw::get(sw::SNAPSHOT_LISTS));
        static std::atomic<unsigned> taken{0};
        const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
        const auto& parts = snapshot_first_parts();
        if (std::none_of(parts.begin(), parts.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; }))
            return;
        if (taken.fetch_add(1) >= lists) return;
        self->snap_forced = true;
        self->diag_draws = 0;
        self->diag_step_snaps = 0;
        bootytrap::diag::log("L%u forced snapshots from %s (%s), frame %llu", self->id, step ? step : "draw",
                             name.substr(0, 120).c_str(), (unsigned long long)bootytrap::diag::frame());
    }
    diag_snapshot_draw(self, l, step);
}

// DEBUG (diag capture): before each draw or dispatch of a captured list, what it reads: every descriptor of its bound
// tables, decoded from the title's bytes (what the GPU reads where a heap is on slab pages), logged as "STEP" lines; the
// image behind each T# snapshot here, before the step, once per list ("_in_img"), and again at the list's end
// (diag_snapshot_targets); the bytes of each V#'s buffer as the CPU sees them now, written once per distinct content
// (BOOTYTRAP_CAPTURE_BUFFERS_MB, default 256, caps them). BOOTYTRAP_CAPTURE_INPUTS=0 turns it off.
void diag_step_inputs(Probe* self, ID3D12GraphicsCommandList* l, unsigned slot) {
    namespace dg = bootytrap::diag;
    if (!sw::get(sw::CAPTURE_INPUTS) || !l) return;
    const bool compute = slot == 14 || slot == 80;
    const unsigned step = self->diag_steps_done++;
    self->diag_step_images.clear();
    // Before the exact-step decision: the matching step is the first exact one (sp353: STEP 49 matched, 50.. exact)
    if (!self->snap_only_hit && !capture_only_parts().empty()) {
        const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
        const auto& parts = capture_only_parts();
        if (std::any_of(parts.begin(), parts.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; })) {
            self->snap_only_hit = true;
            dg::log("L%u capture-only match at step %u: %s", self->id, step, name.substr(0, 120).c_str());
        }
    }
    static const unsigned exact_steps = unsigned(sw::get(sw::CAPTURE_EXACT_STEPS));
    const bool exact_step = self->snap_only_hit && self->diag_exact_steps < exact_steps;
    if (exact_step) ++self->diag_exact_steps;
    // What the list's render target holds before its first filtered step: against the draw snapshots, the areas the
    // pass leaves unwritten
    if (exact_step && self->diag_exact_steps == 1 && self->diag_rt0 && !compute) {
        char name[96];
        std::snprintf(name, sizeof(name), "f%llu_L%u_s%03u_rt_before_%p%s", (unsigned long long)dg::frame(), self->id,
                      step, static_cast<void*>(self->diag_rt0),
                      self->diag_rt0_sub ? ("_s" + std::to_string(self->diag_rt0_sub)).c_str() : "");
        diag_snapshot_resource(self, l, self->diag_rt0, name, "render target before the first filtered step", false,
                               self->diag_rt0_sub);
    }
    static std::mutex buffers_mutex;
    static std::unordered_map<std::uint64_t, std::string> written;  // content hash -> file
    static std::uint64_t buffer_bytes = 0;
    static const std::uint64_t buffer_budget = sw::get(sw::CAPTURE_BUFFERS_MB) << 20;
    for (const Probe::Bound* bound : {compute ? &self->compute_bound : &self->graphics_bound}) {
        for (std::uint64_t m = bound->params; m; m &= m - 1) {
            const unsigned p = unsigned(std::countr_zero(m));
            const auto& t = self->tables[bound->table[p]];
            // A table this list's steps already logged: a reference (its descriptors were decoded and its images
            // snapshot at that step)
            // BOOTYTRAP_CAPTURE_ONLY lists, from their first match on: every step's tables and images, the exact inputs
            // an offline replay of that step needs
            const bool exact = exact_step;
            if (auto [it, fresh] = self->diag_seen_tables.try_emplace(t.va, step); !fresh && !exact) {
                dg::log("L%u STEP %u table[%u] (s%u) 0x%x: as at step %u", self->id, step, p, bound->sgpr[p], t.va,
                        it->second);
                continue;
            }
            const std::size_t n = std::size_t(t.count) * d3d12::descriptor_size / 4;
            std::vector<std::uint32_t> w(n, 0);
            std::uint64_t heap_va = 0, heap_bytes = 0;
            const void* title = nullptr;
            if (!d3d12::diag_read_placed_title(t.va, w.data(), n * 4, &heap_va, &heap_bytes, &title)) {
                for (std::size_t d = 0; d < n; d += d3d12::descriptor_size / 4) {
                    SIZE_T got = 0;
                    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(std::uintptr_t(t.va) + d * 4),
                                           w.data() + d, d3d12::descriptor_size, &got))
                        break;
                }
            }
            // The raw words, for an offline replay of the step (the decoded lines below drop fields it needs)
            {
                std::uint64_t h = 1469598103934665603ull;
                for (const std::uint32_t x : w) h = (h ^ x) * 1099511628211ull;
                char nm[96];
                std::snprintf(nm, sizeof(nm), "tbl_%x_%016llx.bin", t.va, (unsigned long long)h);
                bool fresh = false;
                {
                    std::lock_guard lock(buffers_mutex);
                    fresh = written.emplace(h, nm).second;
                }
                if (fresh)
                    if (std::FILE* f = std::fopen(dg::path(nm).c_str(), "wb")) {
                        std::fwrite(w.data(), 4, w.size(), f);
                        std::fclose(f);
                    }
                dg::log("L%u STEP %u table[%u] (s%u) 0x%x words %zu: %s", self->id, step, p, bound->sgpr[p], t.va, w.size(),
                        nm);
            }
            for (std::size_t q = 0; q + 4 <= n; q += 4) {
                const std::uint32_t* v = w.data() + q;
                if (!v[0] && !v[1] && !v[2] && !v[3]) continue;
                if (q % 8 == 4 && bootytrap::gfx10::is_image({v[-4], v[-3], v[-2], v[-1], v[0], v[1], v[2], v[3]}))
                    continue;  // the second half of a T#
                const unsigned off = unsigned(q * 4);
                if (q % 8 == 0 && q + 8 <= n) {
                    bootytrap::gfx10::ImageWords tw{};
                    std::copy(v, v + 8, tw.begin());
                    bootytrap::gfx10::Image image{};
                    if (bootytrap::gfx10::is_image(tw)) {
                        if (!bootytrap::gfx10::decode(tw, image)) {
                            dg::log("L%u STEP %u table[%u] (s%u) +0x%x T# undecodable %08x %08x %08x %08x", self->id,
                                    step, p, bound->sgpr[p], off, v[0], v[1], v[2], v[3]);
                            continue;
                        }
                        ID3D12Resource* res = d3d12::diag_image_resource(image.address);
                        dg::log("L%u STEP %u table[%u] (s%u) +0x%x T# image 0x%llx format %u %ux%u type %u mips %u..%u "
                                "-> %p", self->id, step, p, bound->sgpr[p], off, (unsigned long long)image.address,
                                image.format, image.width, image.height, unsigned(image.type), image.first_mip,
                                image.first_mip + image.mip_count - 1, static_cast<void*>(res));
                        // Once per frame across all lists (a list-end snapshot of the target or compute list that
                        // wrote it stands for later states)
                        bool first_in_frame = false;
                        if (exact) {
                            first_in_frame = self->diag_step_images.insert(image.address).second;
                        } else if (diag_snap_allowed(self)) {
                            static std::mutex frame_mutex;
                            static std::unordered_set<std::uint64_t> frame_images;
                            static std::uint64_t frame_of = ~0ull;
                            std::lock_guard fl(frame_mutex);
                            if (frame_of != dg::frame()) frame_of = dg::frame(), frame_images.clear();
                            first_in_frame = frame_images.insert(image.address).second;
                        }
                        // Only images the GPU can write: a static texture's snapshots took most of the pool (sp339:
                        // 1790 of 1890 skips were input images, the scene image's every snapshot among them)
                        constexpr auto writable = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                  D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                        if (res && !(res->GetDesc().Flags & writable)) first_in_frame = false;
                        if (res && (res->GetDesc().Flags & writable) && self->diag_seen_images.insert(image.address).second &&
                            compute) {
                            res->AddRef();
                            self->diag_images.push_back(res);  // a compute list's images, snapshot at its end
                        }
                        if (res && first_in_frame) {
                            char name[96];
                            std::snprintf(name, sizeof(name), "f%llu_L%u_s%03u_in_img_%p",
                                          (unsigned long long)dg::frame(), self->id, step, static_cast<void*>(res));
                            diag_snapshot_resource(self, l, res, name, "input image before the step", true);
                        }
                        if (res) res->Release();
                        continue;
                    }
                }
                const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
                const std::uint32_t stride = (v[1] >> 16) & 0x3fff, records = v[2];
                const bool raw = ((v[3] >> 28) & 3) == 3;
                const std::uint64_t size = stride && !raw ? std::uint64_t(stride) * records : records;
                static const bool follow_args = sw::get(sw::CAPTURE_FOLLOW_ARGS);
                // sp352: garbage V#s (inline constants) and the 174 MiB shared pool buffer matched ~140 lists
                if (follow_args && !self->snap_only_hit && base && records && size <= (16u << 20) &&
                    !capture_only_parts().empty() && capture_watched(base, size)) {
                    self->snap_only_hit = true;
                    dg::log("L%u capture-only match at step %u: V# 0x%llx (0x%llx bytes) covers indirect arguments a "
                            "filtered list reads", self->id, step, (unsigned long long)base, (unsigned long long)size);
                }
                if (!base || !records || size > (256u << 20)) {
                    dg::log("L%u STEP %u table[%u] (s%u) +0x%x words %08x %08x %08x %08x", self->id, step, p,
                            bound->sgpr[p], off, v[0], v[1], v[2], v[3]);
                    continue;
                }
                std::string file = "-";
                const std::size_t bytes = std::size_t(std::min<std::uint64_t>(size, 64u << 10));
                // Read once per (address, size) per capture: the same constants are bound by many steps
                static std::unordered_map<std::uint64_t, std::string> by_range;
                static std::uint64_t by_range_capture = ~0ull;
                const std::uint64_t range_key = base * 0x9e3779b97f4a7c15ull ^ bytes;
                {
                    const auto& frames = dg::state().frames;
                    const std::uint64_t capture = frames.empty() ? 0 : frames.front();
                    std::lock_guard lock(buffers_mutex);
                    if (by_range_capture != capture) by_range_capture = capture, by_range.clear();
                    if (auto it = by_range.find(range_key); it != by_range.end()) file = it->second;
                }
                if (file != "-") {
                    dg::log("L%u STEP %u table[%u] (s%u) +0x%x V# 0x%llx stride %u records %u = 0x%llx bytes: %s", self->id,
                            step, p, bound->sgpr[p], off, (unsigned long long)base, stride, records,
                            (unsigned long long)size, file.c_str());
                    continue;
                }
                std::vector<std::uint8_t> data(bytes);
                SIZE_T got = 0;
                if (ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(base), data.data(), bytes, &got) &&
                    got == bytes) {
                    std::uint64_t h = 1469598103934665603ull;
                    for (std::uint8_t b : data) h = (h ^ b) * 1099511628211ull;
                    std::lock_guard lock(buffers_mutex);
                    if (auto it = written.find(h); it != written.end()) {
                        file = it->second;
                    } else if (buffer_bytes + bytes <= buffer_budget) {
                        char nm[96];
                        std::snprintf(nm, sizeof(nm), "buf_%llx_%016llx.bin", (unsigned long long)base,
                                      (unsigned long long)h);
                        if (std::FILE* f = std::fopen(dg::path(nm).c_str(), "wb")) {
                            std::fwrite(data.data(), 1, bytes, f);
                            std::fclose(f);
                            file = nm;
                            written[h] = nm;
                            buffer_bytes += bytes;
                        }
                    } else {
                        file = "(over BOOTYTRAP_CAPTURE_BUFFERS_MB)";
                    }
                } else {
                    file = "(CPU cannot read)";
                }
                {
                    std::lock_guard lock(buffers_mutex);
                    by_range[range_key] = file;
                }
                dg::log("L%u STEP %u table[%u] (s%u) +0x%x V# 0x%llx stride %u records %u = 0x%llx bytes: %s", self->id,
                        step, p, bound->sgpr[p], off, (unsigned long long)base, stride, records,
                        (unsigned long long)size, file.c_str());
            }
        }
    }
}
}  // namespace list_probe
}  // namespace xsd
}  // namespace rt::d3d12_xs
