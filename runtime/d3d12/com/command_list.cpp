// GraphicsCommandList's member functions: recording D3D12 command list calls into a bootytrap::CommandList.
#include "d3d12/com/com_internal.h"
#include "core/switches.h"
#include "diag/gpu_markers.h"

namespace rt::d3d12 {
namespace comd {

HRESULT STDMETHODCALLTYPE GraphicsCommandList::Close() {
    constexpr auto method = "ID3D12GraphicsCommandList::Close";
    check(!list_->queries_open());
    if (!list_->close()) return d3d12_trace::result(method, E_FAIL);
    stop_recording();
    if (invalid_) note_invalid_close(invalid_at_);
    return d3d12_trace::result(method, invalid_ ? E_INVALIDARG : S_OK);
}

HRESULT STDMETHODCALLTYPE GraphicsCommandList::Reset(ID3D12CommandAllocator* allocator, ID3D12PipelineState* state) {
    constexpr auto method = "ID3D12GraphicsCommandList::Reset";
    CommandAllocator* command_allocator = CommandAllocator::from(allocator);
    if (!command_allocator || command_allocator->type() != type_)
        return d3d12_trace::result(method, E_INVALIDARG);
    // Another list recording into the allocator: E_INVALIDARG, as on the PC runtime (D3D-51).
    if (command_allocator->recording() && command_allocator->recording() != this)
        return d3d12_trace::result(method, E_INVALIDARG);
    if (!list_->closed()) return d3d12_trace::result(method, E_FAIL);  // D3D12 resets only closed lists
    if (list_.use_count() > 1) list_ = std::make_shared<bootytrap::CommandList>();  // a held batch still reads it
    else list_->reset();
    record_into(command_allocator);
    invalid_ = false;
    calls_.clear();
    argument_blocks_.clear();
    release_held();  // what the old recording used: it was replayed at ExecuteCommandLists
    reset_state(state);  // Reset returns every list state to its default
    quad_sample_mask_ = ~0ull;
    depth_bounds_ = {0.0f, 1.0f};
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) set_initial_pipeline(state);  // reset_state holds it
    return d3d12_trace::result(method, S_OK);
}

void STDMETHODCALLTYPE GraphicsCommandList::ExecuteBundle(ID3D12GraphicsCommandList* command_list) {
    d3d12_trace::record("ID3D12GraphicsCommandList::ExecuteBundle");
    if (type_ != D3D12_COMMAND_LIST_TYPE_DIRECT) return check(false);
    GraphicsCommandList* bundle = from(command_list);
    if (!bundle || bundle->type_ != D3D12_COMMAND_LIST_TYPE_BUNDLE || bundle->invalid_ ||
        !bundle->list_->closed())
        return check(false);
    // The bundle's state calls and draws play on this list through the members the application would have
    // called, so a draw sees this list's state plus what the bundle set, and what the bundle set stays here
    // afterwards (measured on the PC runtime, docs/d3d12_vulkan.md section 3.2). Commands that need no state
    // were recorded in the bundle's own list and are copied between them, in order.
    std::size_t copied = 0;
    for (const BundleCall& call : bundle->calls_) {
        if (!list_->execute_bundle(*bundle->list_, copied, call.commands)) return check(false);
        copied = call.commands;
        call.run(*this);
    }
    check(list_->execute_bundle(*bundle->list_, copied));
}

void STDMETHODCALLTYPE GraphicsCommandList::SetDescriptorHeaps(UINT count, ID3D12DescriptorHeap* const* heaps) {
    d3d12_trace::record("ID3D12GraphicsCommandList::SetDescriptorHeaps");
    if (defer([=, list = std::vector<ID3D12DescriptorHeap*>(heaps, heaps + (heaps ? count : 0))](GraphicsCommandList& l) {
            l.SetDescriptorHeaps(UINT(list.size()), list.data());
        }))
        return;
    for (UINT i = 0; heaps && i < count; ++i) {
        if (!heaps[i]) continue;
        const D3D12_DESCRIPTOR_HEAP_TYPE type = heaps[i]->GetDesc().Type;
        if (type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            resource_heap_va_ = std::uint32_t(heaps[i]->GetGPUDescriptorHandleForHeapStart().ptr);
        else if (type == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER)
            sampler_heap_va_ = std::uint32_t(heaps[i]->GetGPUDescriptorHandleForHeapStart().ptr);
    }
    heap_pointer(compute_);
    heap_pointer(graphics_);
}

void STDMETHODCALLTYPE GraphicsCommandList::IASetVertexBuffers(UINT start, UINT count, const D3D12_VERTEX_BUFFER_VIEW* views) {
    if (std::uint64_t(start) + count > vertex_buffers_.size()) return check(false);
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
        std::vector<D3D12_VERTEX_BUFFER_VIEW> copy;
        if (views) copy.assign(views, views + count);
        defer([=, copy = std::move(copy), bound = views != nullptr](GraphicsCommandList& l) {
            l.set_vertex_buffers(start, count, bound ? copy.data() : nullptr);
        });
        return;
    }
    set_vertex_buffers(start, count, views);
}

void STDMETHODCALLTYPE GraphicsCommandList::RSSetViewports(UINT count, const D3D12_VIEWPORT* viewports) {
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    if (!count) {
        viewport_ = {};
        return;
    }
    if (!viewports || count > D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE) return check(false);
    if (count > 1) stub("ID3D12GraphicsCommandList::RSSetViewports (more than one viewport; the first is used)");
    const D3D12_VIEWPORT& v = viewports[0];
    viewport_ = {v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth};
}

void STDMETHODCALLTYPE GraphicsCommandList::RSSetScissorRects(UINT count, const D3D12_RECT* rects) {
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    // A zero-count call disables all previously bound rectangles; it is not a no-op.
    // With no scissor bound, the rasterizer clips every fragment, as on native D3D12.
    if (!count) {
        scissor_ = {};
        return;
    }
    if (!rects) return;
    if (count > 1) stub("ID3D12GraphicsCommandList::RSSetScissorRects (more than one rectangle; the first is used)");
    scissor_ = {rects[0].left, rects[0].top, rects[0].right, rects[0].bottom};
}

void STDMETHODCALLTYPE GraphicsCommandList::OMSetRenderTargets(UINT count, const D3D12_CPU_DESCRIPTOR_HANDLE* targets, BOOL single_range,
                                                               const D3D12_CPU_DESCRIPTOR_HANDLE* depth) {
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    if (count > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT) return check(false);
    render_targets_.fill({});
    render_target_count_ = count;
    draw_views_stale_ = true;
    for (UINT i = 0; i < count && targets; ++i) {
        const SIZE_T handle = single_range ? targets[0].ptr + SIZE_T(i) * descriptor_size : targets[i].ptr;
        if (handle) render_targets_[i] = *reinterpret_cast<const bootytrap::TargetView*>(handle);
    }
    depth_ = depth && depth->ptr ? *reinterpret_cast<const bootytrap::TargetView*>(depth->ptr) : bootytrap::TargetView{};
}

void STDMETHODCALLTYPE GraphicsCommandList::DrawInstanced(UINT vertices, UINT instances, UINT first_vertex, UINT first_instance) {
    d3d12_trace::record("ID3D12GraphicsCommandList::DrawInstanced");
    if (defer([=](GraphicsCommandList& l) { l.record_draw(false, vertices, instances, first_vertex, 0, first_instance); },
              true))
        return;
    record_draw(false, vertices, instances, first_vertex, 0, first_instance);
}

void STDMETHODCALLTYPE GraphicsCommandList::DrawIndexedInstanced(UINT indices, UINT instances, UINT first_index, INT base_vertex,
                                                                 UINT first_instance) {
    d3d12_trace::record("ID3D12GraphicsCommandList::DrawIndexedInstanced");
    if (defer([=](GraphicsCommandList& l) {
            l.record_draw(true, indices, instances, first_index, base_vertex, first_instance);
        }, true))
        return;
    record_draw(true, indices, instances, first_index, base_vertex, first_instance);
}

void STDMETHODCALLTYPE GraphicsCommandList::DispatchMesh(UINT x, UINT y, UINT z) {
    d3d12_trace::record("ID3D12GraphicsCommandList6::DispatchMesh");
    if (x > 65535 || y > 65535 || z > 65535 || std::uint64_t(x) * y * z > (1u << 22)) return check(false);
    if (!graphics_pipeline_ || !graphics_.layout) return check(false);
    if (!(viewport_.width > 0) || !(viewport_.height > 0)) return;  // as record_draw: nothing is rasterized
    bootytrap::Draw draw{graphics_pipeline_, graphics_.data, draw_views(), depth_, {}, 0, viewport_,
                       scissor_, blend_factor_, front_stencil_ref_, back_stencil_ref_, false, x, y, z, 0, 0};
    stamp_quad_sample_mask(draw);
    draw.mesh = true;
    check(list_->draw(std::move(draw)));
}

void STDMETHODCALLTYPE GraphicsCommandList::ResourceBarrier(UINT count, const D3D12_RESOURCE_BARRIER* barriers) {
    d3d12_trace::record("ID3D12GraphicsCommandList::ResourceBarrier");
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    for (UINT i = 0; i < count; ++i) {
        const auto& b = barriers[i];
        switch (b.Type) {
        case D3D12_RESOURCE_BARRIER_TYPE_TRANSITION:
            check(list_->transition({resource_id(b.Transition.pResource), b.Transition.Subresource,
                                    static_cast<std::uint32_t>(b.Transition.StateBefore),
                                    static_cast<std::uint32_t>(b.Transition.StateAfter)},
                                   static_cast<std::uint32_t>(b.Flags)));
            break;
        case D3D12_RESOURCE_BARRIER_TYPE_ALIASING:
            check(!b.Flags && list_->aliasing_barrier({resource_id(b.Aliasing.pResourceBefore),
                                                      resource_id(b.Aliasing.pResourceAfter)}));
            break;
        case D3D12_RESOURCE_BARRIER_TYPE_UAV:
            check(!b.Flags && list_->uav_barrier({resource_id(b.UAV.pResource)}));
            break;
        default:
            check(false);
        }
    }
}

void STDMETHODCALLTYPE GraphicsCommandList::Barrier(UINT32 groups, const D3D12_BARRIER_GROUP* group) {
    d3d12_trace::record("ID3D12GraphicsCommandList7::Barrier");
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    for (UINT32 g = 0; g < groups; ++g) {
        for (UINT32 i = 0; i < group[g].NumBarriers; ++i) {
            switch (group[g].Type) {
            case D3D12_BARRIER_TYPE_GLOBAL: {
                const auto& b = group[g].pGlobalBarriers[i];
                check(list_->barrier(bootytrap::GlobalBarrier{u(b.SyncBefore), u(b.SyncAfter), u(b.AccessBefore),
                                                           u(b.AccessAfter)}));
                break;
            }
            case D3D12_BARRIER_TYPE_BUFFER: {
                const auto& b = group[g].pBufferBarriers[i];
                check(list_->barrier(bootytrap::BufferBarrier{u(b.SyncBefore), u(b.SyncAfter), u(b.AccessBefore),
                                                           u(b.AccessAfter), resource_id(b.pResource)}));
                break;
            }
            case D3D12_BARRIER_TYPE_TEXTURE: {
                const auto& b = group[g].pTextureBarriers[i];
                const auto& r = b.Subresources;
                check(list_->barrier(bootytrap::TextureBarrier{
                    u(b.SyncBefore), u(b.SyncAfter), u(b.AccessBefore), u(b.AccessAfter), u(b.LayoutBefore),
                    u(b.LayoutAfter), resource_id(b.pResource),
                    {r.IndexOrFirstMipLevel, r.NumMipLevels, r.FirstArraySlice, r.NumArraySlices, r.FirstPlane,
                     r.NumPlanes},
                    u(b.Flags)}));
                break;
            }
            default:
                check(false);
            }
        }
    }
}

void STDMETHODCALLTYPE GraphicsCommandList::CopyTiles(ID3D12Resource* tiled, const D3D12_TILED_RESOURCE_COORDINATE* start,
                                                      const D3D12_TILE_REGION_SIZE* size, ID3D12Resource* linear,
                                                      UINT64 linear_offset, D3D12_TILE_COPY_FLAGS flags) {
    d3d12_trace::record("ID3D12GraphicsCommandList::CopyTiles");
    const auto direction = flags & ~D3D12_TILE_COPY_FLAG_NO_HAZARD;
    if (tiled && start && size && direction == D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE)
        note_title_gpu_write("CopyTiles", tiled->GetGPUVirtualAddress(),
                             std::uint64_t(size->NumTiles) * bootytrap::tile_size_in_bytes);
    const bool to_linear = direction == D3D12_TILE_COPY_FLAG_SWIZZLED_TILED_RESOURCE_TO_LINEAR_BUFFER;
    const auto grid = tile_grid(tiled);
    std::vector<bootytrap::TileRegion> regions;
    if (!start || !size || !linear || linear == tiled ||
        !append_tile_regions(start, size, grid, regions) ||
        (!to_linear && direction != D3D12_TILE_COPY_FLAG_LINEAR_BUFFER_TO_SWIZZLED_TILED_RESOURCE))
        return check(false);
    const auto tiled_id = resource_id(tiled), linear_id = resource_id(linear);
    if (is_sparse_image(tiled)) {
        const auto buffer = linear->GetDesc();
        const auto desc = tiled->GetDesc();
        const auto count = size->UseBox ? std::uint64_t(size->Width) * size->Height : size->NumTiles;
        if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || buffer.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER ||
            linear_offset > buffer.Width || count > (buffer.Width - linear_offset) / bootytrap::tile_size_in_bytes)
            return check(false);
        constexpr auto shape = bootytrap::element_tile_shape(false, 4);
        const bootytrap::CopyLocation image{tiled_id, false, 0, 0, 0, 0, 0, 0};
        for (const auto& region : regions) {
            for (std::uint64_t tile = region.first; tile < region.first + region.count; ++tile) {
                const auto x = std::uint32_t(tile % grid.columns) * shape.width;
                const auto y = std::uint32_t(tile / grid.columns) * shape.height;
                const auto width = std::min(shape.width, std::uint32_t(desc.Width) - x);
                const auto height = std::min(shape.height, desc.Height - y);
                const bootytrap::CopyLocation footprint{
                    linear_id, true, 0, linear_offset, shape.width, shape.height, 1, shape.width * 4};
                auto copy = to_linear
                    ? bootytrap::CopyTexture{footprint, 0, 0, 0, image, true, {x, y, 0, x + width, y + height, 1}}
                    : bootytrap::CopyTexture{image, x, y, 0, footprint, true, {0, 0, 0, width, height, 1}};
                copy.tile_footprint = true;
                check(list_->copy_texture(copy));
                linear_offset += bootytrap::tile_size_in_bytes;
            }
        }
        return;
    }
    const auto& region = regions.front();
    const auto tiled_offset = region.first * bootytrap::tile_size_in_bytes;
    const auto bytes = region.count * bootytrap::tile_size_in_bytes;
    check(list_->copy_buffer(to_linear
        ? bootytrap::CopyBuffer{linear_id, linear_offset, tiled_id, tiled_offset, bytes, tiled_id}
        : bootytrap::CopyBuffer{tiled_id, tiled_offset, linear_id, linear_offset, bytes, tiled_id}));
}

void STDMETHODCALLTYPE GraphicsCommandList::CopyTextureRegion(const D3D12_TEXTURE_COPY_LOCATION* dst, UINT x, UINT y, UINT z,
                                                              const D3D12_TEXTURE_COPY_LOCATION* src, const D3D12_BOX* box) {
    d3d12_trace::record("ID3D12GraphicsCommandList::CopyTextureRegion");
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    if (!dst || !src) return check(false);
    if (dst->pResource && dst->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT)
        note_title_gpu_write("CopyTextureRegion", dst->pResource->GetGPUVirtualAddress() + dst->PlacedFootprint.Offset,
                             std::uint64_t(dst->PlacedFootprint.Footprint.RowPitch) * dst->PlacedFootprint.Footprint.Height *
                                 std::max<UINT>(dst->PlacedFootprint.Footprint.Depth, 1));
    else if (dst->pResource)
        note_title_gpu_write("CopyTextureRegion", dst->pResource->GetGPUVirtualAddress(), 1);
    bootytrap::CopyTexture copy{location(*dst), x, y, z, location(*src), box != nullptr, {}};
    if (box) copy.box = {box->left, box->top, box->front, box->right, box->bottom, box->back};
    check(list_->copy_texture(copy));
}

void STDMETHODCALLTYPE GraphicsCommandList::CopyResource(ID3D12Resource* dst, ID3D12Resource* src) {
    d3d12_trace::record("ID3D12GraphicsCommandList::CopyResource");
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    if (dst) {
        const D3D12_RESOURCE_DESC d = dst->GetDesc();
        note_title_gpu_write("CopyResource", dst->GetGPUVirtualAddress(),
                             d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? d.Width : 1);
    }
    if (dst && dst == src) {
        // A self-copy on a DEFAULT heap is a no-op, but an UPLOAD/READBACK resource still cannot
        // be both source and destination: native D3D12 rejects it at Close. Check this before
        // the no-op is omitted from the recorded command list.
        D3D12_HEAP_PROPERTIES properties{};
        if (FAILED(dst->GetHeapProperties(&properties, nullptr)) ||
            properties.Type != D3D12_HEAP_TYPE_DEFAULT) return check(false);
    }
    check(list_->copy_resource({resource_id(dst), resource_id(src)}));
}

void STDMETHODCALLTYPE GraphicsCommandList::ResolveSubresource(ID3D12Resource* dst, UINT dst_subresource, ID3D12Resource* src,
                                                               UINT src_subresource, DXGI_FORMAT format) {
    d3d12_trace::record("ID3D12GraphicsCommandList::ResolveSubresource");
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    const auto integer_color = [](ID3D12Resource* resource) {
        if (!resource) return false;
        const auto desc = resource->GetDesc();
        return !(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) &&
               color_resolve_format_is_integer(desc.Format);
    };
    if (color_resolve_format_is_integer(format) || integer_color(dst) || integer_color(src)) {
        note_once("ResolveSubresource refused: integer colour formats cannot be resolved");
        return check(false);
    }
    check(list_->resolve_subresource({resource_id(dst), dst_subresource, resource_id(src), src_subresource}));
}

void STDMETHODCALLTYPE GraphicsCommandList::ResolveSubresourceRegion(ID3D12Resource* dst, UINT dst_subresource, UINT x, UINT y,
                                                                      ID3D12Resource* src, UINT src_subresource, D3D12_RECT* rect,
                                                                      DXGI_FORMAT format, D3D12_RESOLVE_MODE mode) {
    d3d12_trace::record("ID3D12GraphicsCommandList1::ResolveSubresourceRegion");
    if (type_ != D3D12_COMMAND_LIST_TYPE_DIRECT) return check(false);
    bootytrap::ResolveRegion region{x, y, std::nullopt};
    if (mode != D3D12_RESOLVE_MODE_AVERAGE || !color_resolve_format_matches(format, dst, src)) {
        if (!depth_stencil_resolve_supported(format, dst, dst_subresource, x, y, src, src_subresource, rect,
                                             mode)) {
            note_once("ResolveSubresourceRegion refused: neither an average colour resolve nor a depth or "
                      "stencil one the device can replay");
            return check(false);
        }
        region.mode = mode == D3D12_RESOLVE_MODE_MIN   ? bootytrap::d3d12_resolve_mode::minimum
                    : mode == D3D12_RESOLVE_MODE_MAX   ? bootytrap::d3d12_resolve_mode::maximum
                                                       : bootytrap::d3d12_resolve_mode::average;
    }
    if (rect) region.src_rect = bootytrap::Rect{rect->left, rect->top, rect->right, rect->bottom};
    check(list_->resolve_subresource({resource_id(dst), dst_subresource, resource_id(src), src_subresource, region}));
}

void STDMETHODCALLTYPE GraphicsCommandList::ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE view, const FLOAT color[4], UINT count,
                                                                  const D3D12_RECT* rects) {
    d3d12_trace::record("ID3D12GraphicsCommandList::ClearRenderTargetView");
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    if (!view.ptr || !color) return check(false);
    check(list_->clear_render_target(*reinterpret_cast<const bootytrap::TargetView*>(view.ptr),
                                    {color[0], color[1], color[2], color[3]}, to_rects(count, rects)));
}

void STDMETHODCALLTYPE GraphicsCommandList::ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE view, D3D12_CLEAR_FLAGS flags,
                                                                  FLOAT depth, UINT8 stencil, UINT count,
                                                                  const D3D12_RECT* rects) {
    d3d12_trace::record("ID3D12GraphicsCommandList::ClearDepthStencilView");
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    if (!view.ptr) return check(false);
    check(list_->clear_depth_stencil(*reinterpret_cast<const bootytrap::TargetView*>(view.ptr), u(flags), depth,
                                    stencil, to_rects(count, rects)));
}

void STDMETHODCALLTYPE GraphicsCommandList::DiscardResource(ID3D12Resource* resource, const D3D12_DISCARD_REGION* region) {
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    if (!region) return check(list_->discard({resource_id(resource), 0, 0, false, true}));
    if (region->NumRects && !region->pRects) return check(false);
    check(list_->discard({resource_id(resource), region->FirstSubresource, region->NumSubresources,
                         region->NumRects != 0}));
}

void STDMETHODCALLTYPE GraphicsCommandList::ClearUnorderedAccessViewFloat(D3D12_GPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE view,
                                                                          ID3D12Resource* resource, const FLOAT values[4], UINT count,
                                                                          const D3D12_RECT* rects) {
    if (!values) return check(false);
    clear_unordered_access(view, resource, true,
                           {std::bit_cast<std::uint32_t>(values[0]), std::bit_cast<std::uint32_t>(values[1]),
                            std::bit_cast<std::uint32_t>(values[2]), std::bit_cast<std::uint32_t>(values[3])},
                           count, rects);
}

void STDMETHODCALLTYPE GraphicsCommandList::OMSetFrontAndBackStencilRef(UINT front, UINT back) {
    d3d12_trace::record("ID3D12GraphicsCommandList8::OMSetFrontAndBackStencilRef");
    if (list_->closed()) return check(false);
    if (defer([=](GraphicsCommandList& l) {
            l.front_stencil_ref_ = front;
            l.back_stencil_ref_ = back;
        }))
        return;
    front_stencil_ref_ = front;
    back_stencil_ref_ = back;
}

void STDMETHODCALLTYPE GraphicsCommandList::ExecuteIndirect(ID3D12CommandSignature* signature, UINT max_command_count,
                                                            ID3D12Resource* argument_buffer, UINT64 argument_buffer_offset,
                                                            ID3D12Resource* count_buffer, UINT64 count_buffer_offset) {
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) return check(false);
    bootytrap::IndirectKind kind = bootytrap::IndirectKind::draw;
    UINT stride = 0;
    if (!command_signature_info(signature, kind, stride) || !argument_buffer)
        return check(false);
    const auto arg_desc = argument_buffer->GetDesc();
    if (arg_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || argument_buffer_offset % 4 != 0)
        return check(false);
    if (count_buffer) {
        const auto count_desc = count_buffer->GetDesc();
        if (count_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || count_buffer_offset % 4 != 0 ||
            count_desc.Width < sizeof(UINT) || count_buffer_offset > count_desc.Width - sizeof(UINT))
            return check(false);
    } else if (count_buffer_offset != 0) {
        return check(false);
    }
    if (max_command_count) {
        const UINT64 record_size =
            kind == bootytrap::IndirectKind::draw ? sizeof(D3D12_DRAW_ARGUMENTS)
            : kind == bootytrap::IndirectKind::draw_indexed ? sizeof(D3D12_DRAW_INDEXED_ARGUMENTS)
            : kind == bootytrap::IndirectKind::dispatch ? sizeof(D3D12_DISPATCH_ARGUMENTS)
            : kind == bootytrap::IndirectKind::dispatch_mesh ? sizeof(D3D12_DISPATCH_MESH_ARGUMENTS)
            : 0;
        if (!record_size || stride < record_size || stride % 4 != 0)
            return check(false);
        const UINT64 required = UINT64(max_command_count - 1) * stride + record_size;
        if (argument_buffer_offset > arg_desc.Width || arg_desc.Width - argument_buffer_offset < required)
            return check(false);
    }
    bootytrap::ExecuteIndirect cmd{};
    cmd.kind = kind;
    cmd.stride = stride;
    cmd.max_count = max_command_count;
    cmd.argument_buffer = resource_id(argument_buffer);
    cmd.argument_offset = argument_buffer_offset;
    cmd.count_buffer = count_buffer ? resource_id(count_buffer) : 0;
    cmd.count_offset = count_buffer ? count_buffer_offset : 0;
    cmd.argument_va = argument_buffer->GetGPUVirtualAddress() + argument_buffer_offset;
    cmd.count_va = count_buffer ? count_buffer->GetGPUVirtualAddress() + count_buffer_offset : 0;
    if (kind == bootytrap::IndirectKind::dispatch && max_command_count) {  // the pipeline and root arguments a Dispatch would record
        if (!compute_pipeline_ || !compute_.layout) return check(false);
        cmd.pipeline = compute_pipeline_;
        cmd.user_data = compute_.data;
        argument_array(cmd.user_data);  // its dispatches read s[0:1] as a Dispatch's do
        if (bootytrap::sw::get(bootytrap::sw::CLEAR_ALPHA_REFLECTION_RADIANCE) &&
            bootytrap::gpu_markers::pipeline_name(cmd.pipeline).find("fspx/27cd150e") != std::string::npos) {
            if (ID3D12Resource* radiance = diag_alpha_reflection_radiance(cmd.user_data[5])) {
                const bootytrap::UavView view{resource_id(radiance), false, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                                             0, 0, 0, 0, 0, 1};
                if (list_->clear_unordered_access(view, true, {})) {
                    hold(radiance);
                    static std::atomic<unsigned> logged{0};
                    if (logged.fetch_add(1, std::memory_order_relaxed) < 3)
                        BT_INFO("reflection probe", "recorded alpha radiance clear before sky fallback\n");
                }
                radiance->Release();
            } else {
                static std::atomic<unsigned> logged{0};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 3)
                    BT_WARN("reflection probe", "could not resolve sky fallback radiance UAV (s5=%08x)\n",
                            cmd.user_data[5]);
            }
        }
    } else if (max_command_count) {  // the state a draw would record (record_draw, DispatchMesh)
        const bool mesh = kind == bootytrap::IndirectKind::dispatch_mesh;
        if (!graphics_pipeline_ || !graphics_.layout || (!mesh && !topology_)) return check(false);
        if (!(viewport_.width > 0) || !(viewport_.height > 0)) return;  // as record_draw: nothing is rasterized
        bootytrap::Draw draw{graphics_pipeline_, graphics_.data, draw_views(), depth_, mesh ? decltype(index_){} : index_,
                             mesh ? decltype(topology_){} : topology_, viewport_, scissor_, blend_factor_,
                             front_stencil_ref_, back_stencil_ref_, kind == bootytrap::IndirectKind::draw_indexed,
                             1, 1, mesh ? 1u : 0u, 0, 0};
        stamp_quad_sample_mask(draw);
        draw.mesh = mesh;
        cmd.draw = std::make_shared<const bootytrap::Draw>(std::move(draw));
    }
    check(list_->execute_indirect(cmd));
}

void STDMETHODCALLTYPE GraphicsCommandList::BuildRaytracingAccelerationStructure(
                         const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC* desc, UINT postbuild_count,
                         const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* postbuild) {
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || !desc) return check(false);
    if (postbuild_count && !postbuild) return check(false);
    for (UINT i = 0; i < postbuild_count; ++i) {
        if (!valid_postbuild_info_type(postbuild[i].InfoType)) return check(false);
    }
    const auto& in = desc->Inputs;
    if (in.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL &&
        in.Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL)
        return check(false);
    if (in.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY &&
        in.DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
        return check(false);
    bootytrap::BuildAccelerationStructure cmd{};
    cmd.is_tlas = (in.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL);
    cmd.update = (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE) != 0;
    if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE)
        cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION)
        cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE)
        cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD)
        cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    if (in.Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY)
        cmd.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;   // XDXR: BOX16 nodes (BLAS)
    cmd.dst_va = desc->DestAccelerationStructureData;
    cmd.src_va = desc->SourceAccelerationStructureData;
    cmd.scratch_va = desc->ScratchAccelerationStructureData;
    if (cmd.is_tlas) {
        cmd.instances_va = in.InstanceDescs;
        cmd.instance_count = in.NumDescs;
        cmd.instance_pointers = in.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS;
    } else {
        for (UINT i = 0; i < in.NumDescs; ++i) {
            const D3D12_RAYTRACING_GEOMETRY_DESC* gd =
                (in.DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
                    ? (in.ppGeometryDescs ? in.ppGeometryDescs[i] : nullptr)
                    : (in.pGeometryDescs ? &in.pGeometryDescs[i] : nullptr);
            if (!gd || gd->Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) return check(false);
            bootytrap::RtTriangleGeometry t{};
            t.vertex_va = gd->Triangles.VertexBuffer.StartAddress;
            t.vertex_count = gd->Triangles.VertexCount;
            t.vertex_stride = static_cast<std::uint32_t>(gd->Triangles.VertexBuffer.StrideInBytes);
            // The vertex formats D3D12 allows for BLAS builds; any other stays VK_FORMAT_UNDEFINED and the
            // build is refused at replay instead of reading the wrong layout.
            switch (gd->Triangles.VertexFormat) {
            case DXGI_FORMAT_R32G32B32_FLOAT: t.vertex_format = VK_FORMAT_R32G32B32_SFLOAT; break;
            case DXGI_FORMAT_R32G32_FLOAT: t.vertex_format = VK_FORMAT_R32G32_SFLOAT; break;
            case DXGI_FORMAT_R16G16B16A16_FLOAT: t.vertex_format = VK_FORMAT_R16G16B16A16_SFLOAT; break;
            case DXGI_FORMAT_R16G16_FLOAT: t.vertex_format = VK_FORMAT_R16G16_SFLOAT; break;
            case DXGI_FORMAT_R16G16B16A16_SNORM: t.vertex_format = VK_FORMAT_R16G16B16A16_SNORM; break;
            case DXGI_FORMAT_R16G16_SNORM: t.vertex_format = VK_FORMAT_R16G16_SNORM; break;
            default: t.vertex_format = VK_FORMAT_UNDEFINED; break;
            }
            t.index_va = gd->Triangles.IndexBuffer;
            t.index_count = gd->Triangles.IndexCount;
            if (gd->Triangles.IndexFormat == DXGI_FORMAT_R16_UINT)
                t.index_type = 1;
            else if (gd->Triangles.IndexFormat == DXGI_FORMAT_R32_UINT)
                t.index_type = 2;
            t.transform_va = gd->Triangles.Transform3x4;
            t.opaque = (gd->Flags & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE) != 0;
            t.flags = static_cast<std::uint32_t>(gd->Flags);
            cmd.triangles.push_back(t);
        }
    }
    const std::uint64_t built = cmd.dst_va;
    const bool recorded = list_->build_acceleration_structure(std::move(cmd));
    check(recorded);
    if (!recorded) return;
    // The postbuild values of the structure just built, after it (D3D12 orders them after the build).
    for (UINT i = 0; postbuild && i < postbuild_count; ++i) {
        bootytrap::AccelerationStructurePostbuild info{};
        info.dest_va = postbuild[i].DestBuffer;
        info.type = static_cast<std::uint32_t>(postbuild[i].InfoType);
        info.sources = {built};
        const bool ok = list_->acceleration_structure_postbuild(std::move(info));
        check(ok);
        if (!ok) return;
    }
}

void STDMETHODCALLTYPE GraphicsCommandList::EmitRaytracingAccelerationStructurePostbuildInfo(
                         const D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC* desc, UINT count,
                         const D3D12_GPU_VIRTUAL_ADDRESS* sources) {
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || !desc || !count || !sources) return check(false);
    if (!valid_postbuild_info_type(desc->InfoType)) return check(false);
    bootytrap::AccelerationStructurePostbuild info{};
    info.dest_va = desc->DestBuffer;
    info.type = static_cast<std::uint32_t>(desc->InfoType);
    info.sources.assign(sources, sources + count);
    check(list_->acceleration_structure_postbuild(std::move(info)));
}

bool GraphicsCommandList::valid_postbuild_info_type(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE type) {
    switch (type) {
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE:
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TOOLS_VISUALIZATION:
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION:
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_CURRENT_SIZE:
        return true;
    default:
        return false;
    }
}

bool GraphicsCommandList::valid_copy_mode(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE mode) {
    switch (mode) {
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE:
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT:
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_VISUALIZATION_DECODE_FOR_TOOLS:
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_SERIALIZE:
    case D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_DESERIALIZE:
        return true;
    default:
        return false;
    }
}

bootytrap::CopyLocation GraphicsCommandList::location(const D3D12_TEXTURE_COPY_LOCATION& l) {
    if (l.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
        const auto& f = l.PlacedFootprint;
        return {resource_id(l.pResource), true, 0, f.Offset, f.Footprint.Width, f.Footprint.Height,
                f.Footprint.Depth, f.Footprint.RowPitch};
    }
    return {resource_id(l.pResource), false, l.SubresourceIndex, 0, 0, 0, 0, 0};
}

void GraphicsCommandList::note_invalid_close(const std::source_location& where) {
    static std::mutex mutex;
    static std::map<std::pair<const char*, std::uint_least32_t>, unsigned long long> counts;
    unsigned long long n = 0;
    {
        std::lock_guard lock(mutex);
        n = ++counts[{where.function_name(), where.line()}];
    }
    if (n <= 4 || (n & (n - 1)) == 0)
        BT_WARN("d3d12", "ID3D12GraphicsCommandList::Close: E_INVALIDARG; the list went invalid at %s (line %u) "
                "(%llu so far)\n", where.function_name(), unsigned(where.line()), n);
}

void GraphicsCommandList::atomic_copy(std::uint32_t bytes, ID3D12Resource* dst, UINT64 dst_offset, ID3D12Resource* src,
                                      UINT64 src_offset, UINT count, ID3D12Resource* const* resources,
                                      const D3D12_SUBRESOURCE_RANGE_UINT64* ranges) {
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE || (count && (!resources || !ranges))) return check(false);
    bootytrap::AtomicCopyBuffer copy{resource_id(dst), dst_offset, resource_id(src), src_offset, bytes, {}};
    for (UINT i = 0; i < count; ++i)
        copy.dependencies.push_back(
            {resource_id(resources[i]), ranges[i].Subresource, ranges[i].Range.Begin, ranges[i].Range.End});
    check(list_->atomic_copy(copy));
}

bool GraphicsCommandList::unordered_access_view(D3D12_CPU_DESCRIPTOR_HANDLE handle, ID3D12Resource* resource,
                                                bootytrap::UavView& out) {
    namespace g = bootytrap::gfx10;
    g::ImageWords words{};
    std::memcpy(words.data(), reinterpret_cast<const void*>(handle.ptr), sizeof(words));
    std::array<std::uint32_t, 8> synthetic{};
    if (raw_synthetic_words(resource, handle.ptr, synthetic)) std::memcpy(words.data(), synthetic.data(), sizeof(words));
    out.resource = resource_id(resource);
    if (g::is_image(words)) {
        g::Image image{};
        if (!g::decode(words, image)) return false;
        const bool volume = image.type == g::ImageType::image_3d;
        out.buffer = false;
        out.format = std::uint32_t(descriptor_format(image.format, image.swizzle));
        out.mip = image.first_mip;
        out.first_layer = volume ? 0 : image.first_layer;  // a 3D view clears every slice of its mip
        out.layer_count = volume ? 1 : image.layer_count;
        return out.format != VK_FORMAT_UNDEFINED;
    }
    g::BufferWords buffer_words{};
    std::memcpy(buffer_words.data(), words.data(), sizeof(buffer_words));
    g::Buffer buffer{};
    if (!g::decode(buffer_words, buffer)) return false;
    const UINT64 base = resource->GetGPUVirtualAddress();
    if (buffer.address < base) return false;
    out.buffer = true;
    out.offset = buffer.address - base;
    if (buffer.format) {
        const VkFormat format = descriptor_format(buffer.format, buffer.swizzle);
        const auto* layout = bootytrap::uav_clear::layout(format);
        if (!layout) return false;  // not a typed-UAV format
        out.format = std::uint32_t(format);
        out.element_size = layout->bytes;
        out.size = std::uint64_t(buffer.num_records) * layout->bytes;
    } else if (buffer.stride) {
        out.element_size = buffer.stride;
        out.size = std::uint64_t(buffer.num_records) * buffer.stride;
    } else {
        out.element_size = 4;
        out.size = buffer.num_records;
    }
    return true;
}

void GraphicsCommandList::bind_root(RootState& state, ID3D12RootSignature* signature) {
    if (defer([=, compute = &state == &compute_](GraphicsCommandList& l) {
            l.bind_root(compute ? l.compute_ : l.graphics_, signature);
        }))
        return hold(signature);  // the bundle keeps it for as long as it can be executed
    const RootArgumentLayout* layout = root_signature_layout(signature);
    if (layout && layout == state.layout) return;
    hold(signature);  // state.layout points into it
    state.layout = layout;
    state.data = {};
    state.constants_end = 0;
    state.spill.assign(layout && is_compute(state) ? layout->compute_spill_dwords : 0, 0);
    heap_pointer(state);
    if (signature && !state.layout) stub("ID3D12GraphicsCommandList::Set*RootSignature(foreign root signature)");
    // CreateRootSignature accepted it for the other bind point only (its log line says why).
    if (layout && !(is_compute(state) ? layout->compute_ok : layout->graphics_ok)) {
        stub(is_compute(state) ? "SetComputeRootSignature(signature that does not fit the compute layout)"
                               : "SetGraphicsRootSignature(signature that does not fit the graphics layout)");
        check(false);
    }
}

const RootArgumentLayout::Parameter* GraphicsCommandList::parameter(RootState& state, UINT index, rt::rootsig::ParamType type) {
    if (!state.layout || index >= state.layout->parameters.size() ||
        state.layout->parameters[index].type != type) {
        check(false);
        return nullptr;
    }
    return &state.layout->parameters[index];
}

void GraphicsCommandList::argument_array(std::array<std::uint32_t, rt::rootsig::kMaxUserSgprs>& data) {
    if (!allocator_ || !compute_.layout) return;
    const std::uint32_t end = std::min<std::uint32_t>(compute_.layout->compute_end, rt::rootsig::kMaxUserSgprs);
    if (end == rt::rootsig::kNoSgpr || (end <= 4 && compute_.spill.empty())) return;
    std::vector<std::uint32_t> dwords(data.begin() + std::min<std::uint32_t>(4, end), data.begin() + end);
    dwords.insert(dwords.end(), compute_.spill.begin(), compute_.spill.end());
    std::uint64_t block = 0;
    if (const std::uint64_t va = allocator_->argument_array(dwords.data(), dwords.size(), block)) {
        data[0] = std::uint32_t(va);
        data[1] = std::uint32_t(va >> 32);
        if (argument_blocks_.empty() || argument_blocks_.back() != block) argument_blocks_.push_back(block);
    }
}

void GraphicsCommandList::constants(RootState& state, UINT index, UINT count, const void* data, UINT offset) {
    if (type_ == D3D12_COMMAND_LIST_TYPE_BUNDLE) {
        // The layout is the executing list's, so the range is checked when it runs; no signature takes more
        // than D3D12_MAX_ROOT_COST dwords, which bounds what is copied from the caller's memory.
        if (count > D3D12_MAX_ROOT_COST) return check(false);
        const auto* words = static_cast<const std::uint32_t*>(data);
        std::vector<std::uint32_t> copy;
        if (data) copy.assign(words, words + count);
        // A count of 0 with a non-null pointer is a valid call; an empty vector's data() may be null.
        static constexpr std::uint32_t none = 0;
        defer([=, compute = &state == &compute_, copy = std::move(copy),
               given = data != nullptr](GraphicsCommandList& l) {
            l.constants(compute ? l.compute_ : l.graphics_, index, count,
                        !given ? nullptr : copy.empty() ? &none : copy.data(), offset);
        });
        return;
    }
    const RootArgumentLayout::Parameter* p = parameter(state, index, rt::rootsig::ParamType::Constants);
    if (!p) return;
    if (!data) return check(false);
    if (std::uint64_t(offset) + count > p->constant_count) {
        // The console writes the dwords on into the following user-data registers without a bounds check, and the
        // retail title relies on it (sp96: SetComputeRoot32BitConstants(3, 4, .., 0) on a 3-constant parameter)
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::string layout;
            for (std::size_t i = 0; i < state.layout->parameters.size(); ++i) {
                const auto& q = state.layout->parameters[i];
                char b[64];
                std::snprintf(b, sizeof(b), " p%zu type %d count %u at %u", i, int(q.type),
                              unsigned(q.constant_count), unsigned(first_dword(state, q)));
                layout += b;
            }
            BT_WARN("d3d12", "Set%sRoot32BitConstants(%u, %u, offset %u) runs past the parameter's %u constants; "
                    "written on as the console does. Layout:%s, end %u\n",
                    is_compute(state) ? "Compute" : "Graphics", index, count, offset, unsigned(p->constant_count),
                    layout.c_str(), unsigned(is_compute(state) ? state.layout->compute_end
                                                               : state.layout->graphics_end));
        }
    }
    const auto* values = static_cast<const std::uint32_t*>(data);
    if (spilled(state, *p)) {
        for (UINT i = 0; i < count; ++i) spill_write(state, p->spill_offset + offset + i, values[i]);
        return;
    }
    const std::uint32_t first = first_dword(state, *p);
    for (UINT i = 0; i < count; ++i) write(state, first + offset + i, values[i]);
    if (std::uint64_t(offset) + count > p->constant_count)
        state.constants_end = std::max<std::uint32_t>(state.constants_end, first + offset + count);
}

void GraphicsCommandList::address(RootState& state, UINT index, std::uint64_t va, rt::rootsig::ParamType type) {
    if (defer([=, compute = &state == &compute_](GraphicsCommandList& l) {
            l.address(compute ? l.compute_ : l.graphics_, index, va, type);
        }))
        return;
    const RootArgumentLayout::Parameter* p = parameter(state, index, type);
    if (!p) return;
    if (spilled(state, *p)) {  // a table is one dword there too, a root view both halves
        spill_write(state, p->spill_offset, std::uint32_t(va));
        if (type != rt::rootsig::ParamType::Table) spill_write(state, p->spill_offset + 1, std::uint32_t(va >> 32));
        return;
    }
    const std::uint32_t first = first_dword(state, *p);
    write(state, first, std::uint32_t(va));
    // In the console layouts a descriptor table is one dword, the 32-bit VA of its first descriptor (the heaps
    // live below 4 GiB); a root view keeps both halves. The fallback graphics layout gives every address two.
    const bool console = is_compute(state) || state.layout->graphics_console;
    if (!(console && type == rt::rootsig::ParamType::Table)) write(state, first + 1, std::uint32_t(va >> 32));
}

bool GraphicsCommandList::defer(std::function<void(GraphicsCommandList&)> run, bool command) {
    if (type_ != D3D12_COMMAND_LIST_TYPE_BUNDLE) return false;
    if (list_->closed()) {
        if (command) check(false);
        return true;
    }
    calls_.push_back({list_->commands().size(), std::move(run)});
    return true;
}

void GraphicsCommandList::set_pipeline(ID3D12PipelineState* state) {
    hold(state);
    quad_sample_mask_ = ~0ull;  // a pipeline brings back its own sample mask
    compute_pipeline_ = compute_pipeline_id(state);
    if (compute_pipeline_) prefetch_compute_pipeline(state);
    graphics_pipeline_ = graphics_pipeline_id(state);
    if (state && !compute_pipeline_ && !graphics_pipeline_)
        stub("ID3D12GraphicsCommandList::SetPipelineState(pipeline from another device)");
}

void GraphicsCommandList::reset_state(ID3D12PipelineState* state) {
    front_stencil_ref_ = back_stencil_ref_ = 0;
    compute_ = {};
    graphics_ = {};
    resource_heap_va_ = 0;
    sampler_heap_va_ = 0;
    topology_ = 0;
    vertex_buffers_ = {};
    index_ = {};
    viewport_ = {};
    scissor_ = {};
    render_targets_.fill({});
    render_target_count_ = 0;
    draw_views_stale_ = true;
    depth_ = {};
    blend_factor_ = {1, 1, 1, 1};
    set_pipeline(state);
}

void GraphicsCommandList::set_vertex_buffers(UINT start, UINT count, const D3D12_VERTEX_BUFFER_VIEW* views) {
    if (count) draw_views_stale_ = true;
    for (UINT i = 0; i < count; ++i)
        vertex_buffers_[start + i] = views ? bootytrap::VertexBufferView{views[i].BufferLocation, views[i].SizeInBytes,
                                                                      views[i].StrideInBytes}
                                           : bootytrap::VertexBufferView{};
}

void GraphicsCommandList::record_dispatch(UINT x, UINT y, UINT z, std::array<std::uint32_t, 3> thread_limit) {
    if (!compute_pipeline_ || !compute_.layout) return check(false);
    auto data = compute_.data;
    // s[0:1]: the root arguments as an array in memory, as the console passes them; a shader that reads them there
    // and not from s4.. finds the same values, and the spilled parameters only there
    argument_array(data);
    bootytrap::Dispatch d{compute_pipeline_, data, x, y, z};
    d.thread_limit = thread_limit;
    check(list_->dispatch(d));
}

const std::shared_ptr<const bootytrap::DrawViews>& GraphicsCommandList::draw_views() {
    if (draw_views_stale_ || !draw_views_) {
        auto views = std::make_shared<bootytrap::DrawViews>();
        views->render_targets = render_targets_;
        views->vertex_buffers = vertex_buffers_;
        views->render_target_count = render_target_count_;
        draw_views_ = std::move(views);
        draw_views_stale_ = false;
    }
    return draw_views_;
}

void GraphicsCommandList::record_draw(bool indexed, UINT count, UINT instances, UINT first, INT base_vertex, UINT first_instance) {
    if (!graphics_pipeline_ || !graphics_.layout || !topology_) return check(false);
    // No viewport (never set, or unbound with RSSetViewports(0)) or an empty one: D3D12 rasterizes nothing,
    // and Vulkan forbids a 0x0 viewport, so the draw is not recorded.
    if (!(viewport_.width > 0) || !(viewport_.height > 0)) return;
    bootytrap::Draw draw{graphics_pipeline_, graphics_.data, draw_views(), depth_, index_, topology_, viewport_,
                       scissor_, blend_factor_, front_stencil_ref_, back_stencil_ref_, indexed, count, instances,
                       first, base_vertex, first_instance};
    stamp_quad_sample_mask(draw);
    check(list_->draw(std::move(draw)));
}

}  // namespace comd
}  // namespace rt::d3d12
