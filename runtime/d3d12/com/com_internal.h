// Shared internals of d3d12_com.cpp and command_list.cpp: includes, tile region helpers, the command allocator and
// the GraphicsCommandList class (its member functions are in command_list.cpp).
#pragma once
#include "d3d12/com/d3d12_com.h"

#include "d3d12_stubs.h"  // generated
#include "d3d12/com/d3d12_com_object.h"
#include "d3d12/com/d3d12_fence_waiter.h"
#include "d3d12/com/d3d12_trace.h"
#include "d3d12/xs/d3d12_xs_device.h"
#include "d3d12/com/gfx10_descriptors.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <functional>
#include <memory>
#include <optional>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <map>
#include <source_location>
#include "core/log.h"

namespace rt::d3d12 {

struct TileGrid {
    std::uint64_t columns = 0;
    std::uint64_t rows = 0;
};

inline TileGrid tile_grid(ID3D12Resource* resource) {
    if (!resource) return {};
    const auto desc = resource->GetDesc();
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && desc.Width)
        return {1 + (desc.Width - 1) / bootytrap::tile_size_in_bytes, 1};
    if (!is_sparse_image(resource)) return {};
    constexpr auto shape = bootytrap::element_tile_shape(false, 4);
    return {1 + (desc.Width - 1) / shape.width, 1 + (desc.Height - 1) / shape.height};
}

inline bool append_tile_regions(const D3D12_TILED_RESOURCE_COORDINATE* start, const D3D12_TILE_REGION_SIZE* size,
                                TileGrid grid, std::vector<bootytrap::TileRegion>& regions) {
    const auto x = start ? start->X : 0;
    const auto y = start ? start->Y : 0;
    if ((start && (start->Z || start->Subresource)) || x >= grid.columns || y >= grid.rows) return false;
    const auto first = y * grid.columns + x;
    if (size && size->UseBox) {
        if (size->Depth != 1 || !size->Width || !size->Height ||
            size->Width > grid.columns - x || size->Height > grid.rows - y) return false;
        for (UINT row = 0; row < size->Height; ++row)
            regions.push_back({first + row * grid.columns, size->Width});
        return true;
    }
    const auto tiles = grid.columns * grid.rows;
    const auto count = size ? size->NumTiles : (start ? 1 : tiles);
    if (!count || count > tiles - first) return false;
    regions.push_back({first, count});
    return true;
}

namespace comd {

// Reports a deliberate simplification once (unlike stub, which reports a method not implemented).
inline void note_once(const char* what) {
    static std::mutex mutex;
    static std::set<std::string> seen;
    std::lock_guard lock(mutex);
    if (seen.insert(what).second) BT_INFO("d3d12", "%s\n", what);
}

// The label of a SetMarker/BeginEvent call, as UTF-8. Metadata says what the data is (WinPixEventRuntime's
// pix3_win.h: PIX_EVENT_UNICODE_VERSION 0, a UTF-16 string; PIX_EVENT_ANSI_VERSION 1, an ANSI string;
// PIX_EVENT_PIX3BLOB_VERSION 2, PIX's own encoded event). Strings end at their terminator or at `size` bytes. The
// PIX3 blob is not decoded (its console form is unmeasured, docs/d3d12_vulkan.md section 4.10); it gets a fixed
// label, so the event still nests.
inline std::string event_label(UINT metadata, const void* data, UINT size) {
    if (!data || !size) return {};
    std::wstring wide;
    if (metadata == 0) {
        const auto* text = static_cast<const wchar_t*>(data);
        const std::size_t limit = size / sizeof(wchar_t);
        std::size_t n = 0;
        while (n < limit && text[n]) ++n;
        wide.assign(text, n);
    } else if (metadata == 1) {
        const auto* text = static_cast<const char*>(data);
        std::size_t n = 0;
        while (n < size && text[n]) ++n;
        if (!n) return {};
        const int count = MultiByteToWideChar(CP_ACP, 0, text, int(n), nullptr, 0);
        wide.resize(std::size_t(std::max(count, 0)));
        if (count > 0) MultiByteToWideChar(CP_ACP, 0, text, int(n), wide.data(), count);
    } else {
        if (metadata != 2) stub("SetMarker/BeginEvent with unknown metadata");
        return "PIX event";
    }
    if (wide.empty()) return {};
    const int count = WideCharToMultiByte(CP_UTF8, 0, wide.data(), int(wide.size()), nullptr, 0, nullptr, nullptr);
    std::string out(std::size_t(std::max(count, 0)), '\0');
    if (count > 0) WideCharToMultiByte(CP_UTF8, 0, wide.data(), int(wide.size()), out.data(), count, nullptr, nullptr);
    return out;
}

// Argument arrays share the console lists' upload memory with the title (list slot 148), so they take it in chunks
// of a 64 KiB block, not whole blocks: one block per command allocator ran the 16 MiB out (sp99, the BVH builder's own
// upload request came back null)
class ArgumentChunks {
public:
    static constexpr std::size_t kChunk = 4096;
    static constexpr std::size_t kBlock = 64 * 1024;

    static void* take() {
        std::lock_guard lock(mutex());
        auto& free = chunks();
        if (free.empty()) {
            auto* block = static_cast<std::uint8_t*>(title_upload_block(kBlock));
            if (!block) return nullptr;
            for (std::size_t at = kBlock; at > 0; at -= kChunk) free.push_back(block + at - kChunk);
        }
        void* chunk = free.back();
        free.pop_back();
        return chunk;
    }
    static void give_back(void* chunk) {
        std::lock_guard lock(mutex());
        chunks().push_back(chunk);
    }

private:
    static std::mutex& mutex() {
        static std::mutex m;
        return m;
    }
    static std::vector<void*>& chunks() {
        static std::vector<void*> c;
        return c;
    }
};

class CommandAllocator final
    : public Child<CommandAllocator, ID3D12CommandAllocatorStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                    ID3D12CommandAllocator> {
public:
    // {7d0e6b51-34a2-4f0c-9a61-0c5b2e8f4a10}, public in d3d12_xs_device.h: the device proxy's slot 9 wraps an allocator
    // in an Xbox-ABI allocator proxy only when it answers this tag, because from() below resolves such a proxy.
    static constexpr GUID kTag = d3d12_xs::kBootytrapCommandAllocatorTag;
    explicit CommandAllocator(D3D12_COMMAND_LIST_TYPE type) : type_(type) {}
    // Lists own their recorded commands, so there is nothing to free. As on the PC runtime (D3D-51, measured by
    // d3d12_vulkan_device_test): E_FAIL while a list is recording into this allocator, and S_OK while its lists are
    // still executing on the GPU (keeping that safe is the application's job on D3D12 too).
    HRESULT STDMETHODCALLTYPE Reset() override {
        if (recording_) return E_FAIL;
        next_block_ = 0;  // the GPU is done with every list recorded here: their argument arrays are free again
        used_ = kArgumentBlock;
        release_uploads();
        return S_OK;
    }
    ~CommandAllocator() override {
        for (void* block : blocks_) ArgumentChunks::give_back(block);
        release_uploads();
    }
    void retire_upload(void* block, std::size_t bytes) {
        std::lock_guard lock(uploads_mutex_);
        uploads_.push_back({block, bytes});
    }
    D3D12_COMMAND_LIST_TYPE type() const { return type_; }

    // The console's root argument array, which shaders reach through s[0:1] (XboxBvhBuilder's CalculateMortonCodes
    // reads all its root arguments there): `count` dwords copied into upload memory in the GPU window, alive until
    // Reset. Its console VA, and the block that holds it in `block`; 0 when no upload memory is left
    std::uint64_t argument_array(const std::uint32_t* dwords, std::size_t count, std::uint64_t& block) {
        const std::size_t bytes = (count * 4 + 63) & ~std::size_t(63);
        if (!bytes || bytes > kArgumentBlock) return 0;
        if (used_ + bytes > kArgumentBlock) {
            if (next_block_ == blocks_.size()) {
                void* fresh = ArgumentChunks::take();
                if (!fresh) return 0;
                blocks_.push_back(fresh);
            }
            current_ = static_cast<std::uint8_t*>(blocks_[next_block_++]);
            used_ = 0;
        }
        std::uint8_t* at = current_ + used_;
        std::memcpy(at, dwords, count * 4);
        used_ += bytes;
        block = reinterpret_cast<std::uint64_t>(current_);
        return reinterpret_cast<std::uint64_t>(at);
    }
    static constexpr std::size_t kArgumentBlock = ArgumentChunks::kChunk;
    // The one list that is recording into this allocator, or null. D3D12 allows one at a time.
    const void* recording() const { return recording_; }
    void set_recording(const void* list) { recording_ = list; }
    // An allocator proxy (the title's allocator from device slot 9) stands for the allocator behind it, so every
    // list method that takes an allocator (CreateCommandList, Reset) resolves it here.
    static CommandAllocator* from(IUnknown* object) {
        if (ID3D12CommandAllocator* real = d3d12_xs::allocator_proxy_real_allocator(object)) object = real;
        return Child::from<CommandAllocator>(object);
    }

private:
    void release_uploads() {
        std::lock_guard lock(uploads_mutex_);
        for (const auto& [block, bytes] : uploads_) release_title_upload_block(block, bytes);
        uploads_.clear();
    }
    D3D12_COMMAND_LIST_TYPE type_;
    const void* recording_ = nullptr;
    std::mutex uploads_mutex_;
    std::vector<std::pair<void*, std::size_t>> uploads_;  // list slot 148 blocks of lists recorded here
    std::vector<void*> blocks_;  // upload blocks for argument arrays, reused from the first after Reset
    std::size_t next_block_ = 0;
    std::uint8_t* current_ = nullptr;
    std::size_t used_ = kArgumentBlock;
};

class GraphicsCommandList final
    : public Child<GraphicsCommandList, ID3D12GraphicsCommandList8Stubs, ID3D12Object, ID3D12DeviceChild,
                    ID3D12CommandList, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList1,
                    ID3D12GraphicsCommandList2, ID3D12GraphicsCommandList3, ID3D12GraphicsCommandList4,
                    ID3D12GraphicsCommandList5, ID3D12GraphicsCommandList6, ID3D12GraphicsCommandList7,
                    ID3D12GraphicsCommandList8> {
public:
    // {2f8a7c33-91d4-4b6e-8e05-6d3f1a9b2c47}
    static constexpr GUID kTag{0x2f8a7c33, 0x91d4, 0x4b6e, {0x8e, 0x05, 0x6d, 0x3f, 0x1a, 0x9b, 0x2c, 0x47}};
    explicit GraphicsCommandList(D3D12_COMMAND_LIST_TYPE type) : type_(type) {}
    ~GraphicsCommandList() override {
        stop_recording();
        release_held();
    }

    // While open, the list holds a reference to the allocator it records into and marks it busy.
    void record_into(CommandAllocator* allocator) {
        allocator->AddRef();
        allocator->set_recording(this);
        allocator_ = allocator;
    }

    const bootytrap::CommandList& commands() const { return *list_; }
    // The recording, shared with a batch the queue still holds (ASYNC_SUBMIT): Reset then records into a new one
    std::shared_ptr<const bootytrap::CommandList> shared_commands() const { return list_; }
    void label_wait(const bootytrap::LabelWait& wait) { check(list_->label_wait(wait)); }
    void label_write(const bootytrap::LabelWrite& write) { check(list_->label_write(write)); }
    void copy_memory(std::uint64_t dst_va, std::uint64_t src_va, std::uint64_t size) {
        check(list_->copy_memory({dst_va, src_va, size}));
    }
    // Every draw carries the quad mask in user-data slots 30-31, which pixel shaders read where the pipeline was
    // specialized for it (all ones: none, the pipeline's own mask alone)
    void stamp_quad_sample_mask(bootytrap::Draw& draw) const {
        draw.user_data[30] = std::uint32_t(quad_sample_mask_);
        draw.user_data[31] = std::uint32_t(quad_sample_mask_ >> 32);
        draw.depth_bounds = depth_bounds_;
    }
    // OMSetSampleMaskX: 16 sample bits for each pixel of a 2x2 quad, until the next pipeline (set_pipeline)
    void set_quad_sample_mask(std::uint64_t mask) {
        if (defer([=](GraphicsCommandList& l) { l.quad_sample_mask_ = mask; })) return;
        quad_sample_mask_ = mask;
    }
    // The pipeline states and root signatures the recording names (it holds a reference to each until Reset).
    const std::vector<IUnknown*>& pinned() const { return held_; }
    UINT front_stencil_ref() const { return front_stencil_ref_; }
    UINT back_stencil_ref() const { return back_stencil_ref_; }

    D3D12_COMMAND_LIST_TYPE STDMETHODCALLTYPE GetType() override {
        d3d12_trace::record("ID3D12CommandList::GetType");
        return type_;
    }
    D3D12_COMMAND_LIST_TYPE type() const { return type_; }

    // E_INVALIDARG when a call during recording was invalid, or a query was begun and not ended, as D3D12's Close
    // reports it.
    HRESULT STDMETHODCALLTYPE Close() override;

    HRESULT STDMETHODCALLTYPE Reset(ID3D12CommandAllocator* allocator, ID3D12PipelineState* state) override;

    // CreateCommandList's pipeline state. As SetPipelineState on a direct list; on a bundle it is the first deferred
    // call, which the application did not make, so it is not traced.
    void set_initial_pipeline(ID3D12PipelineState* state) {
        if (!state) return;
        if (type_ != D3D12_COMMAND_LIST_TYPE_BUNDLE) return SetPipelineState(state);
        defer([=](GraphicsCommandList& l) { l.set_pipeline(state); });
        hold(state);
    }

    void STDMETHODCALLTYPE ExecuteBundle(ID3D12GraphicsCommandList* command_list) override;

    // Root signatures, pipeline state and root arguments. The arguments are packed into the 32 user-data dwords
    // the translated shaders read (root_signature.h; docs section 3.5); a draw or dispatch records a copy.
    void STDMETHODCALLTYPE SetComputeRootSignature(ID3D12RootSignature* signature) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetComputeRootSignature");
        bind_root(compute_, signature);
    }
    void STDMETHODCALLTYPE SetGraphicsRootSignature(ID3D12RootSignature* signature) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetGraphicsRootSignature");
        bind_root(graphics_, signature);
    }

    void STDMETHODCALLTYPE SetPipelineState(ID3D12PipelineState* state) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetPipelineState");
        if (defer([=](GraphicsCommandList& l) { l.set_pipeline(state); })) return hold(state);
        set_pipeline(state);
    }

    // Tables carry their VAs; the CBV/SRV/UAV heap's VA goes to the user SGPR after the root arguments and the sampler
    // heap's to the one after that, where shaders that index the heaps directly read them (heap_pointer).
    void STDMETHODCALLTYPE SetDescriptorHeaps(UINT count, ID3D12DescriptorHeap* const* heaps) override;


    void STDMETHODCALLTYPE SetComputeRoot32BitConstant(UINT index, UINT value, UINT offset) override {
        constants(compute_, index, 1, &value, offset);
    }
    void STDMETHODCALLTYPE SetComputeRoot32BitConstants(UINT index, UINT count, const void* data, UINT offset) override {
        constants(compute_, index, count, data, offset);
    }
    void STDMETHODCALLTYPE SetComputeRootConstantBufferView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(compute_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetComputeRootShaderResourceView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(compute_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetComputeRootUnorderedAccessView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(compute_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetComputeRootDescriptorTable(UINT index, D3D12_GPU_DESCRIPTOR_HANDLE table) override {
        address(compute_, index, table.ptr, rt::rootsig::ParamType::Table);
    }
    void STDMETHODCALLTYPE SetGraphicsRoot32BitConstant(UINT index, UINT value, UINT offset) override {
        constants(graphics_, index, 1, &value, offset);
    }
    void STDMETHODCALLTYPE SetGraphicsRoot32BitConstants(UINT index, UINT count, const void* data, UINT offset) override {
        constants(graphics_, index, count, data, offset);
    }
    void STDMETHODCALLTYPE SetGraphicsRootConstantBufferView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(graphics_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetGraphicsRootShaderResourceView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(graphics_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetGraphicsRootUnorderedAccessView(UINT index, D3D12_GPU_VIRTUAL_ADDRESS va) override {
        address(graphics_, index, va, rt::rootsig::ParamType::Descriptor);
    }
    void STDMETHODCALLTYPE SetGraphicsRootDescriptorTable(UINT index, D3D12_GPU_DESCRIPTOR_HANDLE table) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable");
        address(graphics_, index, table.ptr, rt::rootsig::ParamType::Table);
    }

    void STDMETHODCALLTYPE Dispatch(UINT x, UINT y, UINT z) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::Dispatch");
        if (defer([=](GraphicsCommandList& l) { l.record_dispatch(x, y, z); }, true)) return;
        record_dispatch(x, y, z);
    }

    // ClearState returns every piece of list state to its default, as Reset does (stencil references included).
    void STDMETHODCALLTYPE ClearState(ID3D12PipelineState* state) override {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        reset_state(state);
    }

    // Graphics state. Draws record a copy of it (command_list.h, Draw).
    void STDMETHODCALLTYPE IASetPrimitiveTopology(D3D12_PRIMITIVE_TOPOLOGY topology) override {
        if (defer([=](GraphicsCommandList& l) { l.topology_ = u(topology); })) return;
        topology_ = u(topology);
    }

    void STDMETHODCALLTYPE IASetVertexBuffers(UINT start, UINT count, const D3D12_VERTEX_BUFFER_VIEW* views) override;

    void STDMETHODCALLTYPE IASetIndexBuffer(const D3D12_INDEX_BUFFER_VIEW* view) override {
        const std::optional<D3D12_INDEX_BUFFER_VIEW> copy = view ? std::optional(*view) : std::nullopt;
        if (defer([=](GraphicsCommandList& l) { l.set_index_buffer(copy ? &*copy : nullptr); })) return;
        set_index_buffer(view);
    }

    // A count of 0 unbinds the viewports; draws then rasterize nothing (record_draw).
    void STDMETHODCALLTYPE RSSetViewports(UINT count, const D3D12_VIEWPORT* viewports) override;

    void STDMETHODCALLTYPE RSSetScissorRects(UINT count, const D3D12_RECT* rects) override;

    // D3D12 reads render-target and depth descriptors here, so their views are copied now.
    void STDMETHODCALLTYPE OMSetRenderTargets(UINT count, const D3D12_CPU_DESCRIPTOR_HANDLE* targets, BOOL single_range,
                                              const D3D12_CPU_DESCRIPTOR_HANDLE* depth) override;

    void STDMETHODCALLTYPE OMSetBlendFactor(const FLOAT factor[4]) override {
        const std::array<float, 4> value = factor ? std::array<float, 4>{factor[0], factor[1], factor[2], factor[3]}
                                                  : std::array<float, 4>{1, 1, 1, 1};  // null means { 1, 1, 1, 1 }
        if (defer([=](GraphicsCommandList& l) { l.blend_factor_ = value; })) return;
        blend_factor_ = value;
    }

    void STDMETHODCALLTYPE OMSetStencilRef(UINT reference) override {
        if (defer([=](GraphicsCommandList& l) { l.front_stencil_ref_ = l.back_stencil_ref_ = reference; })) return;
        front_stencil_ref_ = back_stencil_ref_ = reference;
    }

    void STDMETHODCALLTYPE DrawInstanced(UINT vertices, UINT instances, UINT first_vertex, UINT first_instance) override;

    void STDMETHODCALLTYPE DrawIndexedInstanced(UINT indices, UINT instances, UINT first_index, INT base_vertex,
                                                UINT first_instance) override;

    // ID3D12GraphicsCommandList6: a mesh draw. The bound graphics pipeline must have a mesh shader (checked at
    // execution, where the pipeline is resolved). D3D12 caps each count at 65535 and their product at 2^22
    // (D3D12_MS_DISPATCH_MAX_THREAD_GROUPS_PER_GRID); a larger grid is a recording error.
    void STDMETHODCALLTYPE DispatchMesh(UINT x, UINT y, UINT z) override;

    void STDMETHODCALLTYPE ResourceBarrier(UINT count, const D3D12_RESOURCE_BARRIER* barriers) override;

    void STDMETHODCALLTYPE Barrier(UINT32 groups, const D3D12_BARRIER_GROUP* group) override;

    void STDMETHODCALLTYPE CopyBufferRegion(ID3D12Resource* dst, UINT64 dst_offset, ID3D12Resource* src,
                                            UINT64 src_offset, UINT64 bytes) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::CopyBufferRegion");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        check(list_->copy_buffer({resource_id(dst), dst_offset, resource_id(src), src_offset, bytes}));
    }

    void STDMETHODCALLTYPE CopyTiles(ID3D12Resource* tiled, const D3D12_TILED_RESOURCE_COORDINATE* start,
                                     const D3D12_TILE_REGION_SIZE* size, ID3D12Resource* linear,
                                     UINT64 linear_offset, D3D12_TILE_COPY_FLAGS flags) override;

    void STDMETHODCALLTYPE CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x, UINT y, UINT z,
                                             const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box) override;

    void STDMETHODCALLTYPE CopyResource(ID3D12Resource* dst, ID3D12Resource* src) override;

    // The format picks the member of a typeless family to resolve as; the textures' own format is used.
    void STDMETHODCALLTYPE ResolveSubresource(ID3D12Resource* dst, UINT dst_subresource, ID3D12Resource* src,
                                              UINT src_subresource, DXGI_FORMAT format) override;

    void STDMETHODCALLTYPE ResolveSubresourceRegion(ID3D12Resource* dst, UINT dst_subresource, UINT x, UINT y,
                                                     ID3D12Resource* src, UINT src_subresource, D3D12_RECT* rect,
                                                     DXGI_FORMAT format, D3D12_RESOLVE_MODE mode) override;

    // A null buffer turns predication off (docs/d3d12_vulkan.md section 4.7). Bundles may not set it.
    void STDMETHODCALLTYPE SetPredication(ID3D12Resource* buffer, UINT64 offset, D3D12_PREDICATION_OP op) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetPredication");
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || type_ == D3D12_COMMAND_LIST_TYPE_COPY) return check(false);
        check(list_->set_predication({resource_id(buffer), offset, u(op)}));
    }

    void STDMETHODCALLTYPE ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE view, const FLOAT color[4], UINT count,
                                                 const D3D12_RECT* rects) override;

    void STDMETHODCALLTYPE ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE view, D3D12_CLEAR_FLAGS flags,
                                                 FLOAT depth, UINT8 stencil, UINT count,
                                                 const D3D12_RECT* rects) override;

    // A null region discards the whole resource. Not allowed in a bundle.
    void STDMETHODCALLTYPE DiscardResource(ID3D12Resource* resource, const D3D12_DISCARD_REGION* region) override;

    // GCL2. A null pModes means DEFAULT for every write. The address is resolved when the list is executed.
    // Allowed in a bundle (the API restrictions table of "Recording command lists and bundles").
    void STDMETHODCALLTYPE WriteBufferImmediate(UINT count, const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER* params,
                                                const D3D12_WRITEBUFFERIMMEDIATE_MODE* modes) override {
        if (count && !params) return check(false);
        for (UINT i = 0; i < count; ++i)
            check(list_->write_immediate({params[i].Dest, params[i].Value, modes ? u(modes[i]) : 0}));
    }

    // GCL1: the bounds a pipeline with the depth-bounds test compares the stored depth against (NaN reads as 0)
    void STDMETHODCALLTYPE OMSetDepthBounds(FLOAT min, FLOAT max) override {
        const std::array<float, 2> bounds{min == min ? min : 0.0f, max == max ? max : 0.0f};
        if (defer([=](GraphicsCommandList& l) { l.depth_bounds_ = bounds; })) return;
        depth_bounds_ = bounds;
    }

    // GCL1. Not allowed in a bundle, as no copy is.
    void STDMETHODCALLTYPE AtomicCopyBufferUINT(ID3D12Resource* dst, UINT64 dst_offset, ID3D12Resource* src,
                                                UINT64 src_offset, UINT count, ID3D12Resource* const* resources,
                                                const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) override {
        atomic_copy(4, dst, dst_offset, src, src_offset, count, resources, ranges);
    }
    void STDMETHODCALLTYPE AtomicCopyBufferUINT64(ID3D12Resource* dst, UINT64 dst_offset, ID3D12Resource* src,
                                                  UINT64 src_offset, UINT count, ID3D12Resource* const* resources,
                                                  const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) override {
        atomic_copy(8, dst, dst_offset, src, src_offset, count, resources, ranges);
    }

    // The CPU handle's slot holds the view as the GFX10 descriptor a shader would load (docs/d3d12_vulkan.md
    // section 3.4): a T# for a texture, a V# for a buffer. It is read now, because the slot may be rewritten before
    // the list runs. The GPU handle names the same view in a shader-visible heap and is not needed.
    void STDMETHODCALLTYPE ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                                        ID3D12Resource* resource, const UINT values[4], UINT count,
                                                        const D3D12_RECT* rects) override {
        if (!values) return check(false);
        clear_unordered_access(view, resource, false, {values[0], values[1], values[2], values[3]}, count, rects);
    }

    void STDMETHODCALLTYPE ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                                         ID3D12Resource* resource, const FLOAT values[4], UINT count,
                                                         const D3D12_RECT* rects) override;

    // As the host's Close reports it: compute and copy lists hold timestamps only (not even pipeline statistics on
    // compute), and bundles no queries at all.
    bool query_allowed(D3D12_QUERY_TYPE type) const {
        if (type_ == D3D12_COMMAND_LIST_TYPE_DIRECT) return true;
        return type_ != D3D12_COMMAND_LIST_TYPE_BUNDLE && type == D3D12_QUERY_TYPE_TIMESTAMP;
    }

    // Queries (docs/d3d12_vulkan.md section 4.6). Heap types, index ranges and the destination buffer are checked
    // at ExecuteCommandLists, when the heap and the buffer are known.
    void STDMETHODCALLTYPE BeginQuery(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT index) override {
        if (!query_allowed(type)) return check(false);
        check(list_->begin_query({query_heap_id(heap), u(type), index}));
    }

    void STDMETHODCALLTYPE EndQuery(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT index) override {
        if (!query_allowed(type)) return check(false);
        check(list_->end_query({query_heap_id(heap), u(type), index}));
    }

    void STDMETHODCALLTYPE ResolveQueryData(ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT first, UINT count,
                                            ID3D12Resource* dst, UINT64 offset) override {
        if (!query_allowed(type)) return check(false);
        check(list_->resolve_queries({query_heap_id(heap), u(type), first, count, resource_id(dst), offset}));
    }

    // GCL8. Each draw applies the two faces with vkCmdSetStencilReference(VK_STENCIL_FACE_FRONT_BIT / BACK_BIT).
    void STDMETHODCALLTYPE OMSetFrontAndBackStencilRef(UINT front, UINT back) override;

    // Debug markers, recorded in order with the other commands and replayed as VK_EXT_debug_utils labels. The trace
    // names the call only, never the label.
    void STDMETHODCALLTYPE SetMarker(UINT metadata, const void* data, UINT size) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::SetMarker");
        check(list_->marker(bootytrap::DebugMarker::Kind::set, event_label(metadata, data, size)));
    }
    void STDMETHODCALLTYPE BeginEvent(UINT metadata, const void* data, UINT size) override {
        d3d12_trace::record("ID3D12GraphicsCommandList::BeginEvent");
        check(list_->marker(bootytrap::DebugMarker::Kind::begin, event_label(metadata, data, size)));
    }
    void STDMETHODCALLTYPE EndEvent() override {
        d3d12_trace::record("ID3D12GraphicsCommandList::EndEvent");
        check(list_->marker(bootytrap::DebugMarker::Kind::end));
    }

    void STDMETHODCALLTYPE ExecuteIndirect(ID3D12CommandSignature* signature, UINT max_command_count,
                                           ID3D12Resource* argument_buffer, UINT64 argument_buffer_offset,
                                           ID3D12Resource* count_buffer, UINT64 count_buffer_offset) override;

    void STDMETHODCALLTYPE BuildRaytracingAccelerationStructure(
        const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc, UINT postbuild_count,
        const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild) override;

    void STDMETHODCALLTYPE EmitRaytracingAccelerationStructurePostbuildInfo(
        const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* desc, UINT count,
        const D3D12_GPU_VIRTUAL_ADDRESS* sources) override;

    void STDMETHODCALLTYPE CopyRaytracingAccelerationStructure(D3D12_GPU_VIRTUAL_ADDRESS dest,
                                                               D3D12_GPU_VIRTUAL_ADDRESS source,
                                                               D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE mode) override {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
        if (!valid_copy_mode(mode)) return check(false);
        check(list_->copy_acceleration_structure({dest, source, static_cast<std::uint32_t>(mode)}));
    }

    static GraphicsCommandList* from(IUnknown* object) { return Child::from<GraphicsCommandList>(object); }

private:
    static bool valid_postbuild_info_type(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE type);

    static bool valid_copy_mode(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE mode);
    template<class E>
    static std::uint32_t u(E value) {
        return static_cast<std::uint32_t>(value);
    }

    static bootytrap::CopyLocation location(const D3D12_TEXTURE_COPY_LOCATION& l);

    static std::vector<bootytrap::Rect> to_rects(UINT count, const D3D12_RECT* rects) {
        std::vector<bootytrap::Rect> out;
        for (UINT i = 0; rects && i < count; ++i)
            out.push_back({rects[i].left, rects[i].top, rects[i].right, rects[i].bottom});
        return out;
    }

    // A call D3D12 would reject: the list fails its Close, which logs the first such call's site
    void check(bool ok, std::source_location where = std::source_location::current()) {
        if (ok) return;
        if (!invalid_) invalid_at_ = where;
        invalid_ = true;
    }

    // Per rejecting call site: the first 4 failed Closes it caused, then each time their count doubles
    static void note_invalid_close(const std::source_location& where);

    void stop_recording() {
        if (!allocator_) return;
        if (allocator_->recording() == this) allocator_->set_recording(nullptr);
        allocator_->Release();
        allocator_ = nullptr;
    }

    void atomic_copy(std::uint32_t bytes, ID3D12Resource* dst, UINT64 dst_offset, ID3D12Resource* src,
                     UINT64 src_offset, UINT count, ID3D12Resource* const* resources,
                     const D3D12_SUBRESOURCE_RANGE_UINT64* ranges);

    void clear_unordered_access(D3D12_CPU_DESCRIPTOR_HANDLE view, ID3D12Resource* resource, bool is_float,
                                const std::array<std::uint32_t, 4>& values, UINT count, const D3D12_RECT* rects) {
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);  // no clear is allowed in a bundle
        bootytrap::UavView target{};
        if (!view.ptr || !resource || !unordered_access_view(view, resource, target)) return check(false);
        check(list_->clear_unordered_access(target, is_float, values, to_rects(count, rects)));
    }

    // The Vulkan format a descriptor's FORMAT and DST_SEL name: a UAV has no component mapping of its own, so its
    // DST_SEL is the one its format reads R, G, B, A with (gfx10::format_swizzle), which tells B8G8R8A8 from
    // R8G8B8A8. VK_FORMAT_UNDEFINED: not a format the table has.
    static VkFormat descriptor_format(std::uint32_t code, const bootytrap::gfx10::Swizzle& swizzle) {
        for (const auto& row : bootytrap::gfx10::format_table)
            if (row.gfx10 == code && row.channels == swizzle) return row.vulkan;
        return bootytrap::gfx10::vulkan_format(code);
    }

    // A V#: stride 0 and no format is a raw buffer of NUM_RECORDS bytes, a stride without a format a structured one
    // of NUM_RECORDS records, and a format a typed one of NUM_RECORDS elements. Its address is a GPU VA, so the
    // view starts at that minus the resource's own.
    static bool unordered_access_view(D3D12_CPU_DESCRIPTOR_HANDLE handle, ID3D12Resource* resource,
                                      bootytrap::UavView& out);

    struct RootState {
        const RootArgumentLayout* layout = nullptr;
        std::array<std::uint32_t, rt::rootsig::kMaxUserSgprs> data{};
        // One past the last register root constants wrote beyond their parameter (constants): those registers stay the
        // constants', so the heap pointer does not overwrite them (sp97: 4 constants into a 3-constant parameter whose
        // shaders read s13 as the 4th constant, where the layout put the heap pointer)
        std::uint32_t constants_end = 0;
        // compute: the spilled parameters' dwords (RootArgumentLayout::spill_offset), behind the placed ones in the
        // argument array at s[0:1]
        std::vector<std::uint32_t> spill;
    };

    // D3D12 leaves root arguments undefined after a root-signature change; they start at zero here. Setting the
    // signature that is already bound changes nothing: "existing root signature bindings do not become stale"
    // (D3D12, "Using a Root Signature"), and engines rebind routinely.
    void bind_root(RootState& state, ID3D12RootSignature* signature);

    bool is_compute(const RootState& state) const { return &state == &compute_; }

    // The console's heap pointers: the bound resource heap's VA in the user SGPR after the root arguments, the sampler
    // heap's in the next (d3d12_vulkan.md section 3.4: s10/s11 in CS, s15/s16 in PS, s23/s24 in MS; the index's
    // table_slots read S#s through the second at static offsets, 16 bytes apart).
    void heap_pointer(RootState& state) {
        if (!state.layout) return;
        const std::uint32_t at = is_compute(state) ? state.layout->compute_end : state.layout->graphics_end;
        if (at >= rt::rootsig::kMaxUserSgprs || at < state.constants_end) return;
        if (resource_heap_va_) state.data[at] = resource_heap_va_;
        if (sampler_heap_va_ && at + 1 < rt::rootsig::kMaxUserSgprs) state.data[at + 1] = sampler_heap_va_;
    }

    // The parameter's first user-data dword at this bind point (RootArgumentLayout).
    std::uint32_t first_dword(const RootState& state, const RootArgumentLayout::Parameter& p) const {
        return is_compute(state) ? p.compute_offset : p.user_offset;
    }

    // The parameter, if it exists and has the expected type; null after recording an invalid call.
    const RootArgumentLayout::Parameter* parameter(RootState& state, UINT index, rt::rootsig::ParamType type);

    bool spilled(const RootState& state, const RootArgumentLayout::Parameter& p) const {
        return is_compute(state) && p.compute_offset == rt::rootsig::kNoSgpr && p.spill_offset != rt::rootsig::kNoSgpr;
    }
    void spill_write(RootState& state, std::uint32_t dword, std::uint32_t value) {
        if (dword < state.spill.size()) state.spill[dword] = value;
    }

    // The argument array behind s[0:1], as the console passes it: the user data from s4 to the placed parameters' end,
    // then the spilled parameters; its VA goes to data[0..1]
    void argument_array(std::array<std::uint32_t, rt::rootsig::kMaxUserSgprs>& data);

    // Dwords beyond the 32 user registers are what the console spills to memory; that layout is still open.
    void write(RootState& state, std::uint32_t dword, std::uint32_t value) {
        if (dword < rt::rootsig::kMaxUserSgprs)
            state.data[dword] = value;
        else
            stub("root arguments beyond 32 user-data dwords (spill not modelled)");
    }

    void constants(RootState& state, UINT index, UINT count, const void* data, UINT offset);

    void address(RootState& state, UINT index, std::uint64_t va, rt::rootsig::ParamType type);

    D3D12_COMMAND_LIST_TYPE type_;
    CommandAllocator* allocator_ = nullptr;  // referenced while the list is open
    std::shared_ptr<bootytrap::CommandList> list_ = std::make_shared<bootytrap::CommandList>();
    bool invalid_ = false;
    std::source_location invalid_at_{};  // the first rejected call (check)
    std::vector<std::uint64_t> argument_blocks_;
    UINT front_stencil_ref_ = 0;
    std::uint64_t quad_sample_mask_ = ~0ull;  // OMSetSampleMaskX, all ones without one
    std::array<float, 2> depth_bounds_{0.0f, 1.0f};
    UINT back_stencil_ref_ = 0;
    RootState compute_;
    RootState graphics_;
    std::uint32_t resource_heap_va_ = 0;  // the bound CBV/SRV/UAV heap (SetDescriptorHeaps), for heap_pointer
    std::uint32_t sampler_heap_va_ = 0;   // the bound sampler heap, likewise
    std::uintptr_t compute_pipeline_ = 0;
    std::uintptr_t graphics_pipeline_ = 0;
    std::uint32_t topology_ = 0;  // D3D_PRIMITIVE_TOPOLOGY_UNDEFINED
    std::array<bootytrap::VertexBufferView, D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT> vertex_buffers_{};
    bootytrap::IndexBufferView index_{};
    bootytrap::Viewport viewport_{};
    bootytrap::Rect scissor_{};
    std::array<bootytrap::TargetView, D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT> render_targets_{};
    UINT render_target_count_ = 0;
    // One block shared by every draw that keeps the same targets and buffers, rebuilt when either changes, so a
    // run of draws does not allocate per draw.
    std::shared_ptr<const bootytrap::DrawViews> draw_views_;
    bool draw_views_stale_ = true;
    bootytrap::TargetView depth_{};
    std::array<float, 4> blend_factor_{1, 1, 1, 1};

    // The root signatures and pipeline states this recording uses. D3D12 lets an application release them right
    // after Set*RootSignature / SetPipelineState; the list keeps them until Reset or its own release, so the root
    // layout it reads and the pipeline ExecuteCommandLists looks up still exist. (Keeping them alive while the GPU
    // runs the submission stays the application's job, as in D3D12.)
    std::vector<IUnknown*> held_;

    // A bundle keeps its state calls and draws instead of applying them: it has no render targets, viewport or root
    // signature of its own to resolve them against, and what it sets belongs to the list that executes it.
    // `commands` is how much of the bundle's own list was recorded before the call, so ExecuteBundle can replay the
    // calls and copy the state-free commands (markers, immediate writes) in their original order. Returns whether the
    // call was kept; on any other list it is false and the caller does the work.
    struct BundleCall {
        std::size_t commands;
        std::function<void(GraphicsCommandList&)> run;
    };
    std::vector<BundleCall> calls_;

    // Every deferred call replays through a private member that does not trace: the trace line is written once, when
    // the application makes the call, and not again at each ExecuteBundle. After Close nothing is appended, since
    // another list may be executing the bundle: a state call is ignored, and a draw or dispatch (`command`) makes
    // the list invalid.
    bool defer(std::function<void(GraphicsCommandList&)> run, bool command = false);

    void hold(IUnknown* object) {
        if (!object || std::find(held_.begin(), held_.end(), object) != held_.end()) return;
        object->AddRef();
        held_.push_back(object);
    }

    void release_held() {
        for (IUnknown* object : held_) object->Release();
        held_.clear();
    }

    void set_pipeline(ID3D12PipelineState* state);

    void reset_state(ID3D12PipelineState* state);

    void set_vertex_buffers(UINT start, UINT count, const D3D12_VERTEX_BUFFER_VIEW* views);

    void set_index_buffer(const D3D12_INDEX_BUFFER_VIEW* view) {
        index_ = view ? bootytrap::IndexBufferView{view->BufferLocation, view->SizeInBytes, u(view->Format)}
                      : bootytrap::IndexBufferView{};
    }

    void record_dispatch(UINT x, UINT y, UINT z, std::array<std::uint32_t, 3> thread_limit = {});

public:
    // A console DispatchX with thread dimensions: `groups` cover `threads`, whose lanes past them start inactive
    void dispatch_threads(std::array<UINT, 3> groups, std::array<std::uint32_t, 3> threads) {
        if (defer([=](GraphicsCommandList& l) { l.record_dispatch(groups[0], groups[1], groups[2], threads); }, true))
            return;
        record_dispatch(groups[0], groups[1], groups[2], threads);
    }

private:

public:
    // The upload blocks this recording's argument arrays are in: referenced at each ExecuteCommandLists, so the GPU
    // window binds their pages
    const std::vector<std::uint64_t>& argument_blocks() const { return argument_blocks_; }

private:

    // The views block a draw records. Rebuilt only when the render targets or the bound vertex buffers change.
    const std::shared_ptr<const bootytrap::DrawViews>& draw_views();

    // A draw needs a graphics pipeline, a graphics root signature and a topology.
    void record_draw(bool indexed, UINT count, UINT instances, UINT first, INT base_vertex, UINT first_instance);
};


}  // namespace comd
using namespace comd;
}  // namespace rt::d3d12
