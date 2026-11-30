// DEBUG: the list probe's diagnostic capture: dumps, the readback arena and pool, calls, tables, images, movies.
#include "d3d12/xs/proxy.h"
#include "memory/descriptor_read.h"

namespace rt::d3d12_xs {
namespace xsd {
namespace list_probe {
// Writes a snapshot's bytes (tightly packed rows) to `file` and summarises them as diag_dump_resource does.
bool diag_write_snapshot(const DiagDump& d, const std::string& file, std::string& summary) {
    void* mapped = nullptr;
    // The last row is not padded to the pitch: a range of pitch x rows ends past a cropped snapshot's buffer.
    const D3D12_RANGE read{0, SIZE_T(d.footprint.Offset + SIZE_T(d.footprint.Footprint.RowPitch) * (d.rows - 1) + d.row_bytes)};
    if (FAILED(d.readback->Map(0, &read, &mapped)) || !mapped) {
        summary = "snapshot could not be mapped";
        return false;
    }
    std::vector<std::uint8_t> bytes(std::size_t(d.row_bytes * d.rows));
    for (UINT r = 0; r < d.rows; ++r)
        std::memcpy(bytes.data() + r * d.row_bytes,
                    static_cast<const std::uint8_t*>(mapped) + d.footprint.Offset + std::size_t(r) * d.footprint.Footprint.RowPitch,
                    std::size_t(d.row_bytes));
    const D3D12_RANGE none{0, 0};
    d.readback->Unmap(0, &none);
    std::uint64_t sum = 1469598103934665603ull, nonzero = 0;
    for (const std::uint8_t b : bytes) {
        sum = (sum ^ b) * 1099511628211ull;
        nonzero += b != 0;
    }
    const D3D12_RESOURCE_DESC desc = d.resource->GetDesc();
    const std::size_t texel =
        std::max<std::size_t>(1, std::size_t(d.row_bytes / std::max<UINT64>(1, d.width ? d.width : desc.Width)));
    bool uniform = true;
    for (std::size_t i = texel; i < bytes.size() && uniform; i += texel)
        uniform = std::memcmp(bytes.data(), bytes.data() + i, texel) == 0;
    if (std::FILE* f = std::fopen(file.c_str(), "wb")) {
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
    }
    std::string first;
    for (std::size_t i = 0; i < std::min<std::size_t>(texel, 16) && i < bytes.size(); ++i) {
        char b[4];
        std::snprintf(b, sizeof(b), "%02x", bytes[i]);
        first += b;
    }
    char text[320];
    std::snprintf(text, sizeof(text),
                  "%llux%u format %u row %llu rows %u: checksum %016llx, %.1f%% nonzero bytes, %s (first texel %s), %s",
                  (unsigned long long)(d.width ? d.width : desc.Width), d.width ? d.height : desc.Height,
                  unsigned(desc.Format), (unsigned long long)d.row_bytes,
                  d.rows, (unsigned long long)sum, bytes.empty() ? 0.0 : 100.0 * double(nonzero) / double(bytes.size()),
                  uniform ? "UNIFORM" : "varied", first.c_str(), d.when.c_str());
    summary = text;
    return true;
}
std::mutex g_diag_mutex;

std::vector<DiagDump> g_diag_dumps;

// The capture pool: readback snapshots are written as soon as the GPU has run the submission that holds their copies
// (a fence the queue signals after each ExecuteCommandLists with captured lists, diag_pool_submitted), and their
// range of the arena given back; a new snapshot waits for room while written-to-be snapshots are in flight, then is
// skipped. One readback buffer of BOOTYTRAP_CAPTURE_POOL_MB (default 1024), made at the first snapshot and kept,
// bounds the readback memory whatever the capture's size: sp326, sp329, sp330 ran out of memory holding every
// snapshot until three frames later, and sp337 with a buffer per snapshot, whose memory a release only queues for
// deletion (buffers host +3 GiB in 25 s with at most 1 GiB of snapshots counted).
ID3D12Fence* g_diag_pool_fence = nullptr;
std::uint64_t g_diag_pool_value = 0;
std::condition_variable g_diag_pool_cv;
std::uint64_t diag_pool_limit() {
    return sw::get(sw::CAPTURE_POOL_MB) << 20;
}
DiagArena g_diag_arena;  // g_diag_mutex

// With g_diag_mutex held: the first free range that fits, placement-aligned. ~0 when none does.
std::uint64_t diag_arena_take_locked(std::uint64_t bytes) {
    constexpr std::uint64_t align = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    bytes = (bytes + align - 1) / align * align;
    for (auto it = g_diag_arena.free.begin(); it != g_diag_arena.free.end(); ++it) {
        if (it->second < bytes) continue;
        const std::uint64_t offset = it->first, left = it->second - bytes;
        g_diag_arena.free.erase(it);
        if (left) g_diag_arena.free[offset + bytes] = left;
        g_diag_arena.used += bytes;
        return offset;
    }
    return ~0ull;
}

void diag_arena_give(std::uint64_t offset, std::uint64_t bytes) {
    constexpr std::uint64_t align = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    bytes = (bytes + align - 1) / align * align;
    {
        std::lock_guard lock(g_diag_mutex);
        auto it = g_diag_arena.free.emplace(offset, bytes).first;
        if (const auto next = std::next(it); next != g_diag_arena.free.end() && it->first + it->second == next->first) {
            it->second += next->second;
            g_diag_arena.free.erase(next);
        }
        if (it != g_diag_arena.free.begin())
            if (const auto previous = std::prev(it); previous->first + previous->second == it->first) {
                previous->second += it->second;
                g_diag_arena.free.erase(it);
            }
        g_diag_arena.used -= std::min(bytes, g_diag_arena.used);
    }
    g_diag_pool_cv.notify_all();
}

// A written snapshot: its arena range back, its resource released
void diag_snapshot_done(const DiagDump& d) {
    if (d.readback && d.bytes) diag_arena_give(d.footprint.Offset, d.bytes);
    d.resource->Release();
}

// A range of the arena for `bytes`, waiting while submitted snapshots are being written (up to
// BOOTYTRAP_CAPTURE_POOL_WAIT_S, default 10: a capture is slow anyway, a skipped snapshot is lost). ~0 when skipped.
std::uint64_t diag_arena_take(ID3D12Device* device, std::uint64_t bytes) {
    std::unique_lock lock(g_diag_mutex);
    if (!g_diag_arena.buffer && !g_diag_arena.failed) {
        D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC buffer{};
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        buffer.Width = diag_pool_limit();
        buffer.Height = 1;
        buffer.DepthOrArraySize = 1;
        buffer.MipLevels = 1;
        buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST,
                                                      nullptr, IID_PPV_ARGS(&g_diag_arena.buffer)))) {
            g_diag_arena.free[0] = buffer.Width;
        } else {
            g_diag_arena.failed = true;
            BT_WARN("capture", "readback arena of %llu MiB not made: no snapshots\n",
                    (unsigned long long)(buffer.Width >> 20));
        }
    }
    if (!g_diag_arena.buffer || bytes > diag_pool_limit()) return ~0ull;
    const auto in_flight = [] {
        for (const DiagDump& x : g_diag_dumps)
            if (x.readback && x.submitted) return true;
        return false;
    };
    static const auto pool_wait = std::chrono::milliseconds(std::int64_t(sw::get(sw::CAPTURE_POOL_WAIT_S) * 1000));
    std::uint64_t offset = ~0ull;
    g_diag_pool_cv.wait_for(lock, pool_wait, [&] {
        offset = diag_arena_take_locked(bytes);
        return offset != ~0ull || !in_flight();
    });
    return offset;
}

// Writes the readback snapshots whose submissions the GPU has finished, and frees their pool memory
void diag_pool_writer() {
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!g_diag_pool_fence) continue;
        const std::uint64_t done = g_diag_pool_fence->GetCompletedValue();
        std::vector<DiagDump> ready;
        {
            std::lock_guard lock(g_diag_mutex);
            for (auto it = g_diag_dumps.begin(); it != g_diag_dumps.end();)
                if (it->readback && it->submitted && it->submitted <= done) ready.push_back(*it), it = g_diag_dumps.erase(it);
                else ++it;
        }
        if (ready.empty()) continue;
        const std::string dir = bootytrap::diag::state().dir;
        for (const DiagDump& d : ready) {
            std::string summary;
            diag_write_snapshot(d, dir + "\\" + d.name + ".raw", summary);
            bootytrap::diag::log("DUMP %s: %s", d.name.c_str(), summary.c_str());
            diag_snapshot_done(d);
        }
    }
}

// After an ExecuteCommandLists that holds captured lists: the queue signals the pool fence, and those lists'
// snapshots wait for that value
void diag_pool_submitted(ID3D12CommandQueue* queue, const std::vector<unsigned>& lists) {
    if (!queue || lists.empty()) return;
    static std::mutex signal_mutex;
    std::lock_guard sl(signal_mutex);
    if (!g_diag_pool_fence) {
        // On the real device behind the Xbox proxy: the real queue cannot signal a proxy fence (sp332: "fence proxy
        // refuses ...", Signal failed, nothing was ever written)
        ID3D12Device* device = nullptr;
        if (FAILED(queue->GetDevice(IID_PPV_ARGS(&device))) || !device) return;
        ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
        const HRESULT hr = (real ? real : device)->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_diag_pool_fence));
        device->Release();
        if (FAILED(hr)) BT_WARN("capture", "pool fence not created (0x%08lx): snapshots wait for the dump queue\n", (unsigned long)hr);
        if (FAILED(hr)) return;
        std::thread(diag_pool_writer).detach();
    }
    const std::uint64_t value = ++g_diag_pool_value;
    if (FAILED(queue->Signal(g_diag_pool_fence, value))) {
        BT_WARN_FIRST(1, "capture", "pool fence Signal failed: snapshots wait for the dump queue\n");
        return;
    }
    std::lock_guard lock(g_diag_mutex);
    for (DiagDump& d : g_diag_dumps)
        if (d.readback && !d.submitted && std::find(lists.begin(), lists.end(), d.list) != lists.end())
            d.submitted = value;
}
std::atomic<std::uint64_t> g_diag_draw_bytes{0};  // readback memory the current capture's draw snapshots took
std::vector<void*> g_diag_queued;  // resources queued for the current selected frame

std::string diag_resource(ID3D12Resource* r) {
    if (!r) return "null";
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    char text[128];
    std::snprintf(text, sizeof(text), "%p %s %llux%ux%u fmt %u mips %u flags 0x%x", static_cast<void*>(r),
                  d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? "buffer" : "texture",
                  (unsigned long long)d.Width, d.Height, unsigned(d.DepthOrArraySize), unsigned(d.Format), d.MipLevels,
                  unsigned(d.Flags));
    return text;
}

// BOOTYTRAP_CAPTURE_MB (default 1024): the readback memory one capture's title-texture dumps may take, and
// separately its target snapshots. Every target of two frames was more than the run's memory (sp278: host memory up
// 130-300 MB every 250 ms until the run was killed; sp283/sp285: 1.8 GB of snapshots, out of memory, nothing written)
std::uint64_t diag_capture_budget() {
    return sw::get(sw::CAPTURE_MB) << 20;
}

void diag_queue_dump(ID3D12Resource* r, const char* kind) {
    if (!r) return;
    const std::uint64_t budget = diag_capture_budget();
    static std::uint64_t queued_bytes = 0;
    std::lock_guard lock(g_diag_mutex);
    for (void* q : g_diag_queued)
        if (q == r) return;
    if (g_diag_queued.empty()) queued_bytes = 0;  // a new capture
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    const std::uint64_t bytes = d.Width * std::max<std::uint64_t>(1, d.Height) *
                                std::max<std::uint64_t>(1, d.DepthOrArraySize) * 8;  // up to 8 bytes a texel
    if (queued_bytes + bytes > budget) {
        BT_INFO_FIRST(1, "capture",
                      "readbacks over BOOTYTRAP_CAPTURE_MB (%llu MiB): the remaining targets are not dumped\n",
                      (unsigned long long)(budget >> 20));
        return;
    }
    queued_bytes += bytes;
    g_diag_queued.push_back(r);
    r->AddRef();
    char name[96];
    std::snprintf(name, sizeof(name), "f%llu_%s_%p", (unsigned long long)bootytrap::diag::frame(), kind,
                  static_cast<void*>(r));
    g_diag_dumps.push_back({r, name, bootytrap::diag::frame() + 3});
}

ID3D12Resource* diag_target(std::uint64_t handle) {
    if (!handle) return nullptr;
    bootytrap::TargetView view{};
    std::memcpy(&view, reinterpret_cast<const void*>(handle), sizeof(view));
    return reinterpret_cast<ID3D12Resource*>(view.resource);
}

// The subresource a render or depth target view writes (mip + first layer x mips), and " mip M layer L" for the log
UINT diag_target_sub(std::uint64_t handle, std::string* text) {
    if (!handle) return 0;
    bootytrap::TargetView view{};
    std::memcpy(&view, reinterpret_cast<const void*>(handle), sizeof(view));
    auto* r = reinterpret_cast<ID3D12Resource*>(view.resource);
    if (!r) return 0;
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    if (text) {
        char t[64];
        std::snprintf(t, sizeof(t), " view mip %u layer %u+%u", view.mip, view.first_layer, view.layer_count);
        *text = t;
    }
    const UINT layers = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : d.DepthOrArraySize;
    if (view.mip >= d.MipLevels || view.first_layer >= layers) return 0;
    return view.mip + view.first_layer * d.MipLevels;
}

void diag_call(Probe* self, unsigned slot, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3, std::uint64_t a4,
               std::uint64_t a5) {
    namespace dg = bootytrap::diag;
    switch (slot) {
    // Copies, so a capture shows what writes a resource besides draws and dispatches (the lit scene reached the HDR
    // target through a step the query tool could not see, sp331)
    case 15:
        dg::log("L%u COPY buffer %p +0x%llx <- %p +0x%llx, 0x%llx bytes", self->id, static_cast<void*>(resource(a1)),
                a2, static_cast<void*>(resource(a3)), a4, a5);
        break;
    case 16:
    case 85: {
        const auto* d = reinterpret_cast<const D3D12_TEXTURE_COPY_LOCATION*>(a1);
        const auto* src = reinterpret_cast<const D3D12_TEXTURE_COPY_LOCATION*>(a5);
        if (!d || !src) break;
        dg::log("L%u COPY region %p (%s %u) at %llu,%llu,%llu <- %p (%s %u)", self->id,
                static_cast<void*>(resource(reinterpret_cast<std::uint64_t>(d->pResource))),
                d->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? "footprint" : "sub",
                d->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? unsigned(d->PlacedFootprint.Footprint.Format)
                                                                    : d->SubresourceIndex,
                a2, a3, a4, static_cast<void*>(resource(reinterpret_cast<std::uint64_t>(src->pResource))),
                src->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? "footprint" : "sub",
                src->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? unsigned(src->PlacedFootprint.Footprint.Format)
                                                                      : src->SubresourceIndex);
        break;
    }
    case 17:
    case 86:
        dg::log("L%u COPY resource %p <- %p", self->id, static_cast<void*>(resource(a1)), static_cast<void*>(resource(a2)));
        break;
    case 19:
        dg::log("L%u COPY resolve %p sub %llu <- %p sub %llu", self->id, static_cast<void*>(resource(a1)), a2,
                static_cast<void*>(resource(a3)), a4);
        break;
    case 139: dg::log("L%u reset", self->id); break;
    case 9: dg::log("L%u close", self->id); break;
    case 12: dg::log("L%u DRAW %llu verts x %llu inst (first %llu)%s", self->id, a1, a2, a3, self->rect ? " RECTLIST" : ""); break;
    case 13: {
        dg::log("L%u DRAW INDEXED %llu idx x %llu inst (first index %llu, base vertex %lld)", self->id, a1, a2, a3,
                (long long)std::int32_t(a4));
        // DEBUG: a small draw's indices and vertices (sp26: Scaleform's 6-index mask quad drew a hollow frame).
        const auto& ib = self->diag_ib;
        const auto& vb = self->diag_vb0;
        if (a1 > 12 || !ib.BufferLocation || !vb.BufferLocation || !vb.StrideInBytes) break;
        const unsigned isize = ib.Format == DXGI_FORMAT_R32_UINT ? 4 : 2;
        if ((a3 + a1) * isize > ib.SizeInBytes) break;
        std::string text, gpu_text;
        for (std::uint64_t i = 0; i < a1; ++i) {
            std::uint32_t index = 0, gpu_index = 0;
            std::memcpy(&index, reinterpret_cast<const std::uint8_t*>(ib.BufferLocation) + (a3 + i) * isize, isize);
            char g[24];
            if (rt::memory::read_gpu(ib.BufferLocation + (a3 + i) * isize, &gpu_index, isize).complete)
                std::snprintf(g, sizeof(g), " %u", gpu_index);
            else
                std::snprintf(g, sizeof(g), " ?");
            gpu_text += g;
            const std::uint64_t vertex = std::uint64_t(std::int64_t(index) + std::int32_t(a4));
            char b[48];
            std::snprintf(b, sizeof(b), " %u", index);
            text += b;
            if ((vertex + 1) * vb.StrideInBytes > vb.SizeInBytes) {
                dg::log("L%u   index %u: vertex past the buffer", self->id, index);
                continue;
            }
            const auto* w = reinterpret_cast<const std::uint32_t*>(vb.BufferLocation + vertex * vb.StrideInBytes);
            std::string words;
            for (unsigned k = 0; k < vb.StrideInBytes / 4 && k < 8; ++k) {
                float f;
                std::memcpy(&f, &w[k], 4);
                char c[40];
                std::snprintf(c, sizeof(c), " %08x(%g)", w[k], f);
                words += c;
            }
            std::uint32_t gpu[8] = {};
            const unsigned n = std::min(vb.StrideInBytes / 4, 8u);
            std::string gpu_words = " (no arena copy)";
            if (rt::memory::read_gpu(vb.BufferLocation + vertex * vb.StrideInBytes, gpu, n * 4).complete) {
                gpu_words = std::memcmp(gpu, w, n * 4) == 0 ? " (arena copy identical)" : " ARENA DIFFERS:";
                if (std::memcmp(gpu, w, n * 4) != 0)
                    for (unsigned k = 0; k < n; ++k) {
                        char c[16];
                        std::snprintf(c, sizeof(c), " %08x", gpu[k]);
                        gpu_words += c;
                    }
            }
            dg::log("L%u   vertex %llu:%s%s", self->id, (unsigned long long)vertex, words.c_str(), gpu_words.c_str());
        }
        dg::log("L%u   indices:%s; in the arena:%s", self->id, text.c_str(), gpu_text.c_str());
        break;
    }
    case 20: dg::log("L%u topology %llu", self->id, a1); break;
    case 21: {
        const auto* v = reinterpret_cast<const D3D12_VIEWPORT*>(a2);
        if (v) dg::log("L%u viewport %.0f,%.0f %.0fx%.0f depth %.2f..%.2f", self->id, v->TopLeftX, v->TopLeftY, v->Width,
                       v->Height, v->MinDepth, v->MaxDepth);
        break;
    }
    case 22: {
        const auto* r = reinterpret_cast<const D3D12_RECT*>(a2);
        if (r) dg::log("L%u scissor %ld,%ld..%ld,%ld", self->id, r->left, r->top, r->right, r->bottom);
        break;
    }
    case 23: dg::log("L%u blend factor", self->id); break;
    case 24: dg::log("L%u stencil ref %llu", self->id, a1); break;
    case 25: dg::log("L%u PIPELINE %p: %s", self->id, reinterpret_cast<void*>(a1), pipeline_origin(reinterpret_cast<void*>(a1)).c_str()); break;
    case 32: dg::log("L%u descriptor heaps x%llu", self->id, a1); break;
    case 34: dg::log("L%u root signature %p", self->id, reinterpret_cast<void*>(a1)); break;
    case 36:
        dg::log("L%u table [%llu] = 0x%llx (%u descriptors from root signature %p)", self->id, a1, a2 & 0xffffffffull,
                table_count(self->graphics_root, UINT(a1)), static_cast<void*>(self->graphics_root));
        break;
    case 40: {
        std::string values;
        const auto* v = reinterpret_cast<const std::uint32_t*>(a3);
        for (std::uint64_t i = 0; v && i < a2 && i < 16; ++i) {
            float f;
            std::memcpy(&f, &v[i], sizeof(f));
            char b[40];
            std::snprintf(b, sizeof(b), " 0x%08x(%g)", v[i], f);
            values += b;
        }
        dg::log("L%u constants [%llu] x%llu at %llu:%s", self->id, a1, a2, a4, values.c_str());
        break;
    }
    case 44: dg::log("L%u root CBV [%llu] = 0x%llx: %s", self->id, a1, a2, rt::memory::classify(a2, 1).describe().c_str()); break;
    case 47: {
        const auto* v = reinterpret_cast<const D3D12_INDEX_BUFFER_VIEW*>(a1);
        self->diag_ib = v ? *v : D3D12_INDEX_BUFFER_VIEW{};
        if (v) dg::log("L%u index buffer 0x%llx size %u fmt %u: %s", self->id, (unsigned long long)v->BufferLocation,
                       v->SizeInBytes, unsigned(v->Format), v->BufferLocation ? rt::memory::classify(v->BufferLocation, v->SizeInBytes).describe().c_str() : "-");
        else dg::log("L%u index buffer null", self->id);
        break;
    }
    case 48:
        for (UINT i = 0; a3 && i < UINT(a2); ++i) {
            const auto& v = reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(a3)[i];
            if (a1 + i == 0) self->diag_vb0 = v;
            dg::log("L%u vertex buffer [%llu] 0x%llx stride %u size %u: %s", self->id, a1 + i,
                    (unsigned long long)v.BufferLocation, v.StrideInBytes, v.SizeInBytes,
                    v.BufferLocation ? rt::memory::classify(v.BufferLocation, v.SizeInBytes).describe().c_str() : "-");
        }
        break;
    case 50: {
        const auto* handles = reinterpret_cast<const std::uint64_t*>(a2);
        for (UINT i = 0; handles && i < UINT(a1); ++i) {
            const std::uint64_t h = BOOL(a3) ? handles[0] + i * rt::d3d12::descriptor_size : handles[i];
            ID3D12Resource* r = diag_target(h);
            std::string view;
            const UINT sub = diag_target_sub(h, &view);
            dg::log("L%u RENDER TARGET %u: %s%s", self->id, i, diag_resource(r).c_str(), view.c_str());
            if (i == 0) self->diag_rt0 = r, self->diag_rt0_sub = sub;
            if (i < 8) self->diag_rts[i] = {r, sub};
            const std::pair<ID3D12Resource*, UINT> key{r, sub};
            if (r && std::find(self->diag_targets.begin(), self->diag_targets.end(), key) == self->diag_targets.end())
                self->diag_targets.push_back(key);
        }
        for (UINT i = UINT(a1); i < 8; ++i) self->diag_rts[i] = {};
        if (!a1) self->diag_rt0 = nullptr;
        if (a4) {
            const std::uint64_t h = *reinterpret_cast<const std::uint64_t*>(a4);
            ID3D12Resource* r = diag_target(h);
            std::string view;
            const UINT sub = diag_target_sub(h, &view);
            dg::log("L%u DEPTH: %s%s", self->id, diag_resource(r).c_str(), view.c_str());
            const std::pair<ID3D12Resource*, UINT> key{r, sub};
            if (r && std::find(self->diag_targets.begin(), self->diag_targets.end(), key) == self->diag_targets.end())
                self->diag_targets.push_back(key);
        }
        break;
    }
    case 52: {
        const auto* c = reinterpret_cast<const float*>(a2);
        std::string view;
        diag_target_sub(a1, &view);
        dg::log("L%u slot 52 (ClearRenderTargetView) on %s%s color %.3f %.3f %.3f %.3f", self->id,
                diag_resource(diag_target(a1)).c_str(), view.c_str(), c ? c[0] : 0.f, c ? c[1] : 0.f, c ? c[2] : 0.f,
                c ? c[3] : 0.f);
        break;
    }
    case 71: dg::log("L%u label32 @0x%llx = 0x%llx", self->id, a1, a2); break;
    case 72: dg::log("L%u timestamp @0x%llx", self->id, a1); break;
    case 74: dg::log("L%u wait64 @0x%llx func %llu ref 0x%llx", self->id, a1, a2, a3); break;
    default:
        dg::log("L%u slot %u args 0x%llx 0x%llx 0x%llx 0x%llx 0x%llx", self->id, slot, a1, a2, a3, a4, a5);
        break;
    }
}

// The tables a selected frame's list bound: every descriptor of their first 16 slots, decoded, with what backs it.
void diag_tables(const Probe& probe) {
    namespace dg = bootytrap::diag;
    static std::mutex mutex;
    static std::uint64_t seen_frame = ~0ull;
    static std::vector<std::uint32_t> seen;
    std::lock_guard lock(mutex);
    if (seen_frame != dg::frame()) seen.clear(), seen_frame = dg::frame();
    for (const auto& [table, count] : probe.tables) {
        if (std::find(seen.begin(), seen.end(), table) != seen.end()) continue;
        seen.push_back(table);
        {  // DEBUG, uncommitted: both sides of the table's first 16 descriptors
            std::uint32_t arena[16 * 8] = {}, title[16 * 8] = {};
            const std::size_t bytes = 16 * rt::d3d12::descriptor_size;
            const bool have_arena =
                bytes <= sizeof(arena) &&
                rt::memory::read_table(table, arena, bytes, rt::memory::TableSide::gpu_now).complete;
            rt::memory::PlacedHeapRange heap;
            const bool placed =
                bytes <= sizeof(title) &&
                rt::memory::read_table(table, title, bytes, rt::memory::TableSide::placed_title, &heap).complete;
            const std::uint64_t heap_va = heap.va;
            const void* title_base = heap.title;
            unsigned arena_nonzero = 0, title_nonzero = 0, differ = 0;
            for (std::size_t w = 0; w < bytes / 4; ++w) {
                arena_nonzero += arena[w] != 0;
                title_nonzero += title[w] != 0;
                differ += arena[w] != title[w];
            }
            std::string nonzero;  // DEBUG: which words of the 16 descriptors the title wrote
            for (std::size_t w = 0; w < bytes / 4; ++w)
                if (title[w]) nonzero += " " + std::to_string(w / 8) + "." + std::to_string(w % 8);
            dg::log("  table 0x%x: title nonzero words (descriptor.word):%s", table, nonzero.c_str());
            dg::log("  table 0x%x: arena %s, %u nonzero words; %s heap 0x%llx+0x%llx (title %p): %u nonzero words, %u differ;"
                    " title words %08x %08x %08x %08x %08x %08x %08x %08x",
                    table, have_arena ? "read [arena]" : "unreadable", arena_nonzero,
                    placed ? "placed [placed_heap_title]" : "NO placed",
                    (unsigned long long)heap_va, (unsigned long long)(table - heap_va), title_base, title_nonzero,
                    differ, title[0], title[1], title[2], title[3], title[4], title[5], title[6], title[7]);
        }
        for (unsigned i = 0; i < 16; ++i) {
            std::uint32_t w[8];
            const std::uint64_t at = table + i * rt::d3d12::descriptor_size;
            if (!rt::memory::read_table(at, w, sizeof(w), rt::memory::TableSide::gpu_now).complete) break;
            if (!w[0] && !w[1] && !w[2] && !w[3]) continue;
            if ((w[3] >> 28) >= 8) {
                const std::uint64_t base = (std::uint64_t(w[0]) | std::uint64_t(w[1] & 0xff) << 32) << 8;
                const unsigned format = (w[1] >> 20) & 0x1ff;
                const unsigned width = ((w[1] >> 30) | ((w[2] & 0xfff) << 2)) + 1, height = ((w[2] >> 14) & 0x3fff) + 1;
                const int status = rt::d3d12::diag_tsharp_status(w);
                dg::log("  table 0x%x[%u] T# type %u fmt %u %ux%u base 0x%llx: %s", table, i, w[3] >> 28, format,
                        width, height, (unsigned long long)base,
                        status == 1 ? "registered image" : status == 0 ? "NOT REGISTERED (samples the zero fallback)" : "?");
            } else {
                const std::uint64_t base = std::uint64_t(w[0]) | std::uint64_t(w[1] & 0xffff) << 32;
                const unsigned stride = (w[1] >> 16) & 0x3fff;
                dg::log("  table 0x%x[%u] V# 0x%llx stride %u records %u: %s", table, i, (unsigned long long)base,
                        stride, w[2], rt::memory::classify(base, 1).describe().c_str());
                float f[16] = {};  // DEBUG, uncommitted: what the GPU reads there (the arena at that VA)
                if (rt::memory::read_gpu(base, f, sizeof(f)).complete)
                    dg::log("    data [arena]: %g %g %g %g | %g %g %g %g | %g %g %g %g | %g %g %g %g", f[0], f[1], f[2], f[3],
                            f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15]);
            }
        }
    }
}
std::mutex g_unlaid_mutex;
std::vector<UnlaidTitle> g_unlaid_titles;

void note_unlaid_title_bytes(std::uint64_t va, const std::uint8_t* bytes, std::uint64_t size) {
    std::lock_guard lock(g_unlaid_mutex);
    for (UnlaidTitle& t : g_unlaid_titles)
        if (t.va == va && !t.bytes)
            t.bytes = std::make_shared<const std::vector<std::uint8_t>>(
                bytes, bytes + std::min<std::uint64_t>(size, 64ull << 20));
}

void diag_write_unlaid_titles(const std::string& dir) {
    std::vector<UnlaidTitle> titles;
    {
        std::lock_guard lock(g_unlaid_mutex);
        titles = g_unlaid_titles;
    }
    for (const UnlaidTitle& t : titles) {
        char name[200];
        std::snprintf(name, sizeof(name), "raw_title_%llx_%llux%ux%u_f%u_m%u_s%u_%llu.bin", (unsigned long long)t.va,
                      (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.DepthOrArraySize),
                      unsigned(t.desc.Format), unsigned(t.desc.MipLevels), t.swizzle, (unsigned long long)t.size);
        if (!t.bytes) {
            bootytrap::diag::log("RAW %s: not filled yet", name);
            continue;
        }
        if (FILE* f = std::fopen((dir + "\\" + name).c_str(), "wb")) {
            std::fwrite(t.bytes->data(), 1, t.bytes->size(), f);
            std::fclose(f);
        }
        bootytrap::diag::log("RAW %s written", name);
    }
}

// DEBUG, uncommitted: the 1.0.2.1 executable's movie manager (FUN_143a1ac50): instances at 0x149165b98, 0x940
// bytes each, their count at 0x149187418; per instance the player (+8), active (+0x694), request (+0x698, the movie
// name at +0x100 in it) and the player's state byte (+0x1c4).
// DEBUG, uncommitted: the image lookup behind Scaleform's img:// URLs (FUN_141a2fed0 in 1.0.2.1). An image id is a
// 64-bit key in a hash map (buckets 0x14ab42f18, bucket count 0x14ab42f20, 16-byte entries at 0x14ab42f08: key, slot,
// next), the slot an entry of the store at 0x14ab42e88 (+0x38 entries, +0x40 entry size, +0x60 occupancy bitmap; the
// entry's first qword the dictionary), and a dictionary +0x20 sorted name hashes, +0x28 count, +0x30 textures. Every
// read goes through ReadProcessMemory: a fault would reach the title's crash handler.
template <typename T>
bool peek(std::uint64_t at, T& out) {
    SIZE_T got = 0;
    return at && ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(at), &out, sizeof(T), &got) &&
           got == sizeof(T);
}
std::vector<std::uint64_t> g_logo_objects, g_logo_records;
void diag_image_store() {
    constexpr std::uint64_t kLogo = 0xbc02a0000ull, kViewBegin = 0x7800E0000ull, kViewEnd = 0x7800E0000ull + (24ull << 30);
    std::uint64_t buckets = 0, entries = 0, store_entries = 0, bitmap = 0;
    std::uint32_t bucket_count = 0, stride = 0;
    if (!peek(0x14ab42f18ull, buckets) || !peek(0x14ab42f20ull, bucket_count) || !peek(0x14ab42f08ull, entries) ||
        !peek(0x14ab42e88ull + 0x38, store_entries) || !peek(0x14ab42e88ull + 0x40, stride) ||
        !peek(0x14ab42e88ull + 0x60, bitmap) || bucket_count > (1u << 24)) {
        BT_DEBUG("image store", "unreadable\n");
        return;
    }
    unsigned keys = 0, no_slot = 0, unoccupied = 0, unloaded = 0, loaded = 0, gpu_view_textures = 0;
    for (std::uint32_t b = 0; b < bucket_count; ++b) {
        std::uint32_t index = 0;
        if (!peek(buckets + b * 4ull, index)) break;
        for (int guard = 0; index != 0xffffffffu && guard < 4096; ++guard) {
            std::uint64_t key = 0;
            std::uint32_t slot = 0, next = 0;
            const std::uint64_t e = entries + std::uint64_t(index) * 16;
            if (!peek(e, key) || !peek(e + 8, slot) || !peek(e + 12, next)) break;
            ++keys;
            index = next;
            slot &= 0x3fffff;
            if (slot == 0x3fffff) {
                ++no_slot;
                continue;
            }
            std::uint8_t bits = 0;
            if (!peek(bitmap + (slot >> 3), bits) || !((bits >> (slot & 7)) & 1)) {
                ++unoccupied;
                continue;
            }
            std::uint64_t dict = 0;
            if (!peek(store_entries + std::uint64_t(slot) * stride, dict) || !dict) {
                ++unloaded;
                continue;
            }
            ++loaded;
            std::uint16_t count = 0;
            std::uint64_t textures = 0, hashes = 0;
            if (!peek(dict + 0x28, count) || !peek(dict + 0x30, textures) || !peek(dict + 0x20, hashes)) continue;
            for (unsigned t = 0; t < count && t < 4096; ++t) {
                std::uint64_t tex = 0;
                std::uint32_t name = 0;
                if (!peek(textures + t * 8ull, tex) || !tex) continue;
                peek(hashes + t * 4ull, name);
                std::uint64_t words[64] = {};
                SIZE_T got = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(tex), words, sizeof(words), &got);
                static int layouts = 0;  // the first textures' first 0x100 bytes, to learn the layout
                if (layouts < 4 && got >= 0x100) {
                    ++layouts;
                    std::string text;
                    char word[24];
                    for (unsigned w = 0; w < 32; ++w) {
                        std::snprintf(word, sizeof(word), "%s%llx", w % 4 ? " " : " | ", (unsigned long long)words[w]);
                        text += word;
                    }
                    BT_DEBUG("image store", "texture %p (dictionary %p #%u):%s\n", (void*)tex, (void*)dict,
                                 t, text.c_str());
                }
                // A full address, or one shifted right by 8 in a 32-bit word (an image descriptor's base).
                const auto* dwords = reinterpret_cast<const std::uint32_t*>(words);
                for (unsigned w = 0; w < got / 4; ++w) {
                    std::uint64_t va = 0;
                    if (w % 2 == 0 && w + 1 < got / 4) {
                        const std::uint64_t q = words[w / 2] & ~0xffull;
                        if (q >= kViewBegin && q < kViewEnd) va = q;
                    }
                    if (!va && dwords[w] >= (kViewBegin >> 8) && dwords[w] < (kViewEnd >> 8))
                        va = std::uint64_t(dwords[w]) << 8;
                    if (!va) continue;
                    ++gpu_view_textures;
                    const bool logo = (va & ~0xffffull) == kLogo;
                    if (logo || gpu_view_textures <= 6)
                        BT_DEBUG("image store", "id 0x%llx slot %u dictionary %p texture %u name 0x%08x at "
                                     "%p +0x%x -> 0x%llx%s\n", (unsigned long long)key, slot, (void*)dict, t, name,
                                     (void*)tex, w * 4, (unsigned long long)va, logo ? "  <== the logo" : "");
                    break;
                }
            }
        }
    }
    {  // the logo's texture object anywhere in committed memory below 64 GiB: +0x18 holds its data address
        static bool scanned = false;
        static ULONGLONG first = GetTickCount64();
        if (!scanned && GetTickCount64() - first > 75000) {
            scanned = true;
            std::vector<std::uint64_t> buffer(1 << 17);
            std::uint64_t hits = 0;
            for (std::uint64_t at = 0x10000; at < (64ull << 30);) {
                MEMORY_BASIC_INFORMATION mbi{};
                if (!VirtualQuery(reinterpret_cast<void*>(at), &mbi, sizeof(mbi))) break;
                const std::uint64_t base = reinterpret_cast<std::uint64_t>(mbi.BaseAddress), end = base + mbi.RegionSize;
                if (mbi.State == MEM_COMMIT && !(mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) && mbi.RegionSize < (8ull << 30))
                    for (std::uint64_t p = base; p < end; p += buffer.size() * 8) {
                        SIZE_T got = 0;
                        const std::size_t want = std::size_t(std::min<std::uint64_t>(buffer.size() * 8, end - p));
                        if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(p), buffer.data(), want, &got))
                            continue;
                        for (std::size_t i = 0; i + 4 < got / 8; ++i) {  // texture objects with data in the GPU-only view
                            static unsigned textures_seen = 0;
                            if (buffer[i] == 0x1461ecdb0ull && buffer[i + 3] >= kViewBegin && buffer[i + 3] < kViewEnd)
                                ++textures_seen;
                            if (buffer[i] == 0x1461ecdb0ull && (buffer[i + 3] & ~0xffffull) == kLogo) {
                                g_logo_objects.push_back(p + i * 8);
                                BT_DEBUG("image store", "texture object %p: %llx %llx data 0x%llx%s\n",
                                             (void*)(p + i * 8), (unsigned long long)buffer[i + 1],
                                             (unsigned long long)buffer[i + 2], (unsigned long long)buffer[i + 3],
                                             (buffer[i + 3] & ~0xffffull) == kLogo ? "  <== the logo" : "");
                            }
                            if (p + 8 * buffer.size() >= end && i + 5 >= got / 8 && base == 0)
                                BT_DEBUG("image store", "%u GPU-view texture objects\n", textures_seen);
                        }
                        for (std::size_t i = 0; i < got / 8; ++i) {
                            if (buffer[i] != kLogo || hits >= 12) continue;
                            ++hits;
                            const std::uint64_t object = p + i * 8 - 0x18;
                            if (mbi.AllocationBase != reinterpret_cast<void*>(0x101900000ull)) g_logo_records.push_back(object);
                            std::uint64_t head[16] = {};
                            SIZE_T n = 0;
                            ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(object), head, sizeof(head), &n);
                            BT_DEBUG("image store", "logo address at %p (region %p+0x%llx, type 0x%lx): "
                                         "%llx %llx %llx %llx %llx %llx %llx %llx\n", (void*)(p + i * 8),
                                         mbi.AllocationBase, (unsigned long long)(p + i * 8 - base), mbi.Type,
                                         (unsigned long long)head[0], (unsigned long long)head[1],
                                         (unsigned long long)head[2], (unsigned long long)head[3],
                                         (unsigned long long)head[4], (unsigned long long)head[5],
                                         (unsigned long long)head[6], (unsigned long long)head[7]);
                            // who points at that object: a dictionary's texture array
                            for (std::uint64_t q = base; q < end && hits < 12; q += buffer.size() * 8) {
                                std::vector<std::uint64_t> b2(buffer.size());
                                SIZE_T g2 = 0;
                                const std::size_t w2 = std::size_t(std::min<std::uint64_t>(b2.size() * 8, end - q));
                                if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(q), b2.data(), w2, &g2))
                                    continue;
                                for (std::size_t j = 0; j < g2 / 8; ++j)
                                    if (b2[j] == object)
                                        BT_DEBUG("image store", "  object %p is named at %p\n", (void*)object,
                                                     (void*)(q + j * 8));
                            }
                        }
                    }
                if (end <= at) break;
                at = end;
            }
            for (const std::uint64_t record : g_logo_records) {  // the allocator record: dump what it points at
                std::uint64_t rec[8] = {};
                SIZE_T n = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(record), rec, sizeof(rec), &n);
                for (int f = 1; f < 8; ++f) {
                    const std::uint64_t target = rec[f];
                    if (target < 0x10000 || target >= (64ull << 30) || (target & 7)) continue;
                    std::uint64_t obj[32] = {};
                    SIZE_T got = 0;
                    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(target), obj, sizeof(obj), &got)) continue;
                    std::string text;
                    char word[40];
                    for (unsigned w = 0; w < got / 8; ++w) {
                        const bool image = obj[w] >= 0x140000000ull && obj[w] < 0x14b000000ull;
                        std::snprintf(word, sizeof(word), "%s%llx%s", w % 4 ? " " : " | ", (unsigned long long)obj[w], image ? "*" : "");
                        text += word;
                    }
                    BT_DEBUG("image store", "record %p field %d -> %p:%s\n", (void*)record, f, (void*)target, text.c_str());
                }
            }
            {  // the record's second address against the GPU view's page: the same physical page?
                for (const std::uint64_t record : g_logo_records) {
                    std::uint64_t rec[6] = {};
                    SIZE_T n = 0;
                    ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(record), rec, sizeof(rec), &n);
                    const std::uint64_t cpu = rec[5], gpu = rec[3];
                    MEMORY_BASIC_INFORMATION m{};
                    VirtualQuery(reinterpret_cast<void*>(cpu), &m, sizeof(m));
                    void* cpu_section = nullptr;
                    std::uint64_t cpu_offset = 0;
                    const bool cpu_mapped = diag_xmem_backing(cpu, cpu_section, cpu_offset);
                    std::pair<void*, std::uint64_t> gpu_backing{nullptr, 0};
                    diag_gpu_view_backing(gpu, gpu_backing.first, gpu_backing.second);
                    BT_DEBUG("image store", "page 0x%llx (GPU view: section %p +0x%llx) vs 0x%llx (state 0x%lx "
                                 "type 0x%lx protect 0x%lx, allocation %p; XMem: %s section %p +0x%llx)\n",
                                 (unsigned long long)gpu, gpu_backing.first, (unsigned long long)gpu_backing.second,
                                 (unsigned long long)cpu, m.State, m.Type, m.Protect, m.AllocationBase,
                                 cpu_mapped ? "mapped" : "not mapped", cpu_section, (unsigned long long)cpu_offset);
                }
            }
            BT_DEBUG("image store", "logo scan done, %llu hit(s), %zu logo texture object(s)\n",
                         (unsigned long long)hits, g_logo_objects.size());
            for (const std::uint64_t object : g_logo_objects) {  // who names the object: its dictionary's texture array
                std::uint64_t head[14] = {};
                SIZE_T n = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(object), head, sizeof(head), &n);
                BT_DEBUG("image store", "logo object %p: %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx\n",
                             (void*)object, (unsigned long long)head[0], (unsigned long long)head[1], (unsigned long long)head[2],
                             (unsigned long long)head[3], (unsigned long long)head[4], (unsigned long long)head[5],
                             (unsigned long long)head[6], (unsigned long long)head[7], (unsigned long long)head[8],
                             (unsigned long long)head[9], (unsigned long long)head[10], (unsigned long long)head[11],
                             (unsigned long long)head[12], (unsigned long long)head[13]);
                MEMORY_BASIC_INFORMATION mbi{};
                VirtualQuery(reinterpret_cast<void*>(object), &mbi, sizeof(mbi));
                const std::uint64_t rb = reinterpret_cast<std::uint64_t>(mbi.AllocationBase);
                for (std::uint64_t q = rb; q < rb + (256ull << 20);) {
                    MEMORY_BASIC_INFORMATION m2{};
                    if (!VirtualQuery(reinterpret_cast<void*>(q), &m2, sizeof(m2)) || m2.AllocationBase != mbi.AllocationBase) break;
                    const std::uint64_t e2 = reinterpret_cast<std::uint64_t>(m2.BaseAddress) + m2.RegionSize;
                    if (m2.State == MEM_COMMIT)
                        for (std::uint64_t r = q; r < e2; r += buffer.size() * 8) {
                            SIZE_T g = 0;
                            const std::size_t w = std::size_t(std::min<std::uint64_t>(buffer.size() * 8, e2 - r));
                            if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(r), buffer.data(), w, &g)) continue;
                            for (std::size_t j = 0; j < g / 8; ++j) {
                                if (buffer[j] != object) continue;
                                // a dictionary's array: the dictionary has the array pointer at +0x30
                                const std::uint64_t at = r + j * 8;
                                BT_DEBUG("image store", "  named at %p\n", (void*)at);
                            }
                        }
                    q = e2;
                }
            }
            // raw store entries of every slot, grouped by their non-pointer fields
            std::map<std::string, std::pair<unsigned, unsigned>> patterns;
            for (std::uint32_t slot = 0; slot < 4096; ++slot) {
                std::uint8_t bits = 0;
                if (!peek(bitmap + (slot >> 3), bits) || !((bits >> (slot & 7)) & 1)) continue;
                std::uint8_t raw[64] = {};
                SIZE_T n = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(store_entries + std::uint64_t(slot) * stride),
                                  raw, std::min<std::uint32_t>(stride, 64), &n);
                std::string key;
                char hex[4];
                for (std::uint32_t b = 8; b < std::min<std::uint32_t>(stride, 64); ++b) {
                    std::snprintf(hex, sizeof(hex), "%02x", raw[b]);
                    key += hex;
                }
                std::uint64_t obj = 0;
                std::memcpy(&obj, raw, 8);
                auto& pt = patterns[std::string(obj ? "L " : "- ") + key];
                if (!pt.first++) pt.second = slot;
            }
            BT_DEBUG("image store", "entry size %u, %zu patterns\n", stride, patterns.size());
            unsigned shown = 0;
            for (const auto& [k, v] : patterns)
                if (shown++ < 40) BT_DEBUG("image store", "  %4u x %s (e.g. slot %u)\n", v.first, k.c_str(), v.second);
        }
    }
    BT_DEBUG("image store", "%u ids: %u without a slot, %u slots unoccupied, %u dictionaries not loaded, "
                 "%u loaded; %u textures in the GPU-only view\n", keys, no_slot, unoccupied, unloaded, loaded,
                 gpu_view_textures);
}

void diag_movies() {
    namespace dg = bootytrap::diag;
    const int count = *reinterpret_cast<const volatile int*>(0x149187418ull);
    dg::log("MOVIES count %d", count);
    for (int i = 0; i < count && i < 8; ++i) {
        const auto* m = reinterpret_cast<const std::uint8_t*>(0x149165b98ull + std::uint64_t(i) * 0x940);
        std::uint64_t player = 0;
        std::memcpy(&player, m + 8, 8);
        char name[65] = {};
        std::memcpy(name, m + 0x698 + 0x100, 64);
        for (char& c : name) if (c && (c < 32 || c > 126)) c = '?';
        int f5f4 = 0;
        std::memcpy(&f5f4, m + 0x5f4, 4);
        dg::log("  movie %d: player 0x%llx active %u name \"%s\" +0x5f4 %d +0x520 %u +0x50e %u +0x5f0 %u state %d", i,
                (unsigned long long)player, m[0x694], name, f5f4, unsigned(*reinterpret_cast<const std::uint16_t*>(m + 0x520)),
                m[0x50e], m[0x5f0], player ? int(*reinterpret_cast<const std::uint8_t*>(player + 0x1c4)) : -1);
    }
}

bool g_diag_titles_dumped = false;  // this diagnostic run's or capture's title textures are queued
// BOOTYTRAP_CAPTURE_TEXTURES=<N> (1: 256): a capture also dumps the N largest live title textures
bool diag_title_textures_wanted() { return sw::get(sw::CAPTURE_TEXTURES) != 0; }

// At each present: the dumps that are due are read back and summarised; F11 starts a capture of the next two frames
// (bootytrap::diag::begin_capture), whose folder closes once their dumps are written.
void diag_capture_key() {
    namespace dg = bootytrap::diag;
    static bool down = false;
    // F11 is watched every 10 ms on its own thread and a press latched until the next present takes it: read only
    // at presents, a tap at 1-2 fps fell between them and had to be held or spammed (sp323)
    static std::atomic<bool> latched{false};
    static const bool watcher = [] {
        std::thread([] {
            bool was = false;
            for (;;) {
                const bool now = (GetAsyncKeyState(VK_F11) & 0x8000) != 0;
                if (now && !was) {
                    latched.store(true, std::memory_order_relaxed);
                    BT_INFO("capture", "F11 down (frame %llu)\n", (unsigned long long)bootytrap::diag::frame());
                }
                was = now;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }).detach();
        return true;
    }();
    (void)watcher;
    bool pressed = latched.exchange(false, std::memory_order_relaxed);
    // BOOTYTRAP_CAPTURE_AT=<seconds>: one capture that many seconds after the first present, as if F11 were pressed.
    static const ULONGLONG first_present = GetTickCount64();
    static const double capture_at = sw::is_set(sw::CAPTURE_AT) ? sw::get(sw::CAPTURE_AT) : -1.0;
    static bool timed_done = false;
    if (!timed_done && capture_at >= 0 && double(GetTickCount64() - first_present) / 1000.0 >= capture_at) {
        timed_done = true;
        pressed = true;
        down = false;
    }
    if (pressed && !down) {
        const std::uint64_t first = dg::frame() + 1;
        if (dg::begin_capture(first)) {
            g_diag_titles_dumped = false;
            g_diag_draw_bytes = 0;
            BT_INFO("capture", "frames %llu and %llu into %s\n", (unsigned long long)first,
                         (unsigned long long)first + 1, dg::state().dir.c_str());
        } else {
            BT_INFO("capture", "not started (no BOOTYTRAP_CAPTURE_DIR, or one still open)\n");
        }
    }
    down = pressed;
}

std::atomic<int> g_diag_dumps_pending{0};

// BOOTYTRAP_CAPTURE_HOLD_S: seconds the present thread holds after a capture's last frame before writing what is left
// (default 0: the capture pool writes snapshots as their submissions finish)
double capture_hold_s() { return sw::get(sw::CAPTURE_HOLD_S); }

void diag_after_present() {
    diag_capture_key();
    // Once the capture's last frame is presented, this thread holds BOOTYTRAP_CAPTURE_HOLD_S (default 5) seconds for
    // the GPU to finish the captured lists, then writes their readback snapshots here and releases them before the
    // game records another frame: frames after the capture kept allocating on top of gigabytes of snapshots and the
    // runs went out of memory before anything was written (sp326, sp329). Snapshots without a readback buffer (a
    // resource read on the queue) stay with the dump queue, which can wait on the title.
    {
        namespace dg = bootytrap::diag;
        static std::uint64_t held_for = ~0ull;
        const auto& frames = dg::state().frames;
        if (capture_hold_s() > 0 && dg::state().capture_end && !frames.empty() && dg::frame() == frames.back() + 1 &&
            held_for != frames.back()) {
            held_for = frames.back();
            const double hold_s = capture_hold_s();
            BT_INFO("capture", "holding %.1f s for the GPU, then writing the snapshots\n", hold_s);
            std::this_thread::sleep_for(std::chrono::milliseconds(std::int64_t(hold_s * 1000)));
            std::vector<DiagDump> ready;
            {
                std::lock_guard lock(g_diag_mutex);
                for (auto it = g_diag_dumps.begin(); it != g_diag_dumps.end();)
                    if (it->readback) ready.push_back(*it), it = g_diag_dumps.erase(it);
                    else ++it;
            }
            const std::string dir = dg::state().dir;
            for (const DiagDump& d : ready) {
                std::string summary;
                diag_write_snapshot(d, dir + "\\" + d.name + ".raw", summary);
                dg::log("DUMP %s: %s", d.name.c_str(), summary.c_str());
                diag_snapshot_done(d);
            }
            BT_INFO("capture", "%zu snapshots written, the game continues\n", ready.size());
        }
    }
    if (bootytrap::diag::end_capture_if_done(g_diag_dumps_pending.load() != 0)) {
        BT_INFO("capture", "complete\n");
        // BOOTYTRAP_CAPTURE_EXIT=1: the run ends with its first capture.
        if (sw::get(sw::CAPTURE_EXIT)) {
            BT_INFO("capture", "exiting (BOOTYTRAP_CAPTURE_EXIT=1)\n");
            std::fflush(stderr);
            TerminateProcess(GetCurrentProcess(), 0);
        }
    }
    if constexpr (BT_DEBUG_ON) {  // BOOTYTRAP_DIAG_IMAGES=1: the image store, every 15 s
        static ULONGLONG last = GetTickCount64();
        if (sw::get(sw::DIAG_IMAGES) && GetTickCount64() - last >= 15000) {
            last = GetTickCount64();
            diag_image_store();
        }
    }
    namespace dg = bootytrap::diag;
    if (!dg::on()) return;
    if (dg::frame() % 300 == 0) diag_movies();
    std::vector<DiagDump> due;
    {
        std::lock_guard lock(g_diag_mutex);
        const std::uint64_t now = dg::frame();
        if (!dg::selected(now)) g_diag_queued.clear();
        static std::string unlaid_dir;
        if (dg::selected(now) && unlaid_dir != dg::state().dir) {
            unlaid_dir = dg::state().dir;
            g_diag_mutex.unlock();
            diag_write_unlaid_titles(unlaid_dir);
            g_diag_mutex.lock();
        }
        if (dg::selected(now) && !g_diag_titles_dumped && diag_title_textures_wanted()) {
            g_diag_titles_dumped = true;
            g_diag_mutex.unlock();
            diag_queue_title_textures();
            g_diag_mutex.lock();
        }
        // A snapshot in the arena waits for its list's submission while the pool fence works (its range is reused once
        // written), 30 presents at most: a list that is never executed
        for (auto it = g_diag_dumps.begin(); it != g_diag_dumps.end();)
            if (it->due <= now && (!it->readback || (!it->submitted && (!g_diag_pool_fence || now >= it->due + 30))))
                due.push_back(*it), it = g_diag_dumps.erase(it);
            else
                ++it;
    }
    // Read back on a worker: a GPU texture's readback waits for the queue, and the queue can be waiting on a fence the
    // title signals only after this present returns (a capture in play hung the title at the first render target).
    if (due.empty()) return;
    g_diag_dumps_pending += int(due.size());
    std::thread([due = std::move(due), dir = dg::state().dir] {
        for (const DiagDump& d : due) {
            std::string summary;
            if (d.readback)
                diag_write_snapshot(d, dir + "\\" + d.name + ".raw", summary);
            else
                rt::d3d12::diag_dump_resource(d.resource, dir + "\\" + d.name + ".raw", summary);
            dg::log("DUMP %s: %s", d.name.c_str(), summary.c_str());
            diag_snapshot_done(d);
            --g_diag_dumps_pending;
        }
    }).detach();
}
}  // namespace list_probe
}  // namespace xsd
}  // namespace rt::d3d12_xs
