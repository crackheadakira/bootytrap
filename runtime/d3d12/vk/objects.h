// The device's objects other than Device: descriptor heaps, resources, heaps, root signatures, pipeline states.
#pragma once

#include <array>
#include <set>

#include "os/vm.h"
#include "d3d12/vk/device_state.h"
#include "d3d12/com/blob.h"

namespace rt::d3d12 {
namespace vkd {
class DescriptorHeap final
    : public Child<DescriptorHeap, ID3D12DescriptorHeapStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                   ID3D12DescriptorHeap> {
public:
    // {4a7d2c90-5e1b-4f63-8c0a-91d3b6e2f417}
    static constexpr GUID kTag{0x4a7d2c90, 0x5e1b, 0x4f63, {0x8c, 0x0a, 0x91, 0xd3, 0xb6, 0xe2, 0xf4, 0x17}};

    // A shader-visible heap lives in the GPU address arena: its CPU handles point at the arena's host mapping and
    // its GPU handle is the console VA, so the bytes the game or Create*View writes are what shaders load. Other
    // heaps (RTV, DSV, non-visible staging heaps) stay in host memory.
    // A shader-visible heap that the arena cannot hold is not created (ok() is false, E_OUTOFMEMORY), as a
    // default-heap buffer is not: in host memory its GPU handle would be 0, and every table would read VA 0.
    DescriptorHeap(DeviceState& device, const D3D12_DESCRIPTOR_HEAP_DESC& desc) : device_(device), desc_(desc) {
        const VkDeviceSize bytes = VkDeviceSize(desc.NumDescriptors) * kDescriptorSize;
        if ((desc.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) && device.arena.mapped) {
            // 64 KiB for a heap that may be bound page by page to its title memory's slab pages (place_direct)
            const VkDeviceSize alignment = bytes >= DeviceState::Window::kPage ? DeviceState::Window::kPage : 256;
            if (!device.arena_allocate(bytes, alignment, arena_offset_, DeviceState::arena_descriptor_heap)) {
                log_once("GPU address arena full (raise BOOTYTRAP_ARENA_MB); shader-visible heap size in KiB:",
                         int(std::min<VkDeviceSize>(bytes / 1024, INT_MAX)));
                return;
            }
            in_arena_ = true;
            cpu_ = device.arena.mapped + arena_offset_;
            if (rt::memory::initial_contents(rt::memory::Origin::descriptor_heap, 0, false, zero_rules()) ==
                rt::memory::Initial::zero)
                std::memset(cpu_, 0, std::size_t(bytes));
            if (const DescriptorHeapPlacement place = g_heap_placement.load(std::memory_order_acquire)) {
                if (auto* title = static_cast<std::uint8_t*>(place(std::size_t(bytes)))) {
                    placed_ = true;
                    cpu_ = title;
                    std::lock_guard lock(g_placed_heaps_mutex);
                    g_placed_heaps.push_back({title, device.arena.mapped + arena_offset_, std::size_t(bytes),
                                              std::shared_ptr<std::uint8_t[]>(new std::uint8_t[std::size_t(bytes)]())});
                    // The layer reads the heap back for its shadow (read_placed_title): in VRAM that ran at ~20 MB/s,
                    // 13% of the submit thread (sp516)
                    const bool cached =
                        rt::d3d12_xs::title_slab_to_gtt(reinterpret_cast<std::uint64_t>(title), std::size_t(bytes));
                    const bool direct = place_direct(device, arena_offset_, title, std::size_t(bytes));
                    if (direct) {
                        g_placed_heaps.back().direct = true;
                        if (sw::get(sw::HEAP_DIFF))
                            for (std::size_t at = 0; at < std::size_t(bytes); at += DeviceState::Window::kPage) {
                                std::uint64_t memory = 0, offset = 0;
                                rt::d3d12_xs::title_slab_page(reinterpret_cast<std::uint64_t>(title) + at, memory,
                                                              offset);
                                g_placed_heaps.back().bound.emplace_back(memory, offset);
                            }
                        g_placed_heaps.back().cached = cached;
                        if (!cached && sw::get(sw::HEAP_SHADOW_TRACK)) {
                            namespace wt = bootytrap::write_tracker;
                            g_placed_heaps.back().written = std::make_shared<wt::Cursor>(
                                wt::cursor(wt::track(reinterpret_cast<std::uintptr_t>(title), std::size_t(bytes))));
                        }
                    }
                    const auto region = rt::os::vm::query(title);
                    BT_INFO("d3d12", "placed descriptor heap %p + %llu bytes: %s, host %s\n",
                            static_cast<void*>(title), (unsigned long long)bytes,
                            direct ? "on title slabs, bound at its GPU address (no copies)"
                            : rt::d3d12_xs::title_slab_backed(reinterpret_cast<std::uint64_t>(title), std::size_t(bytes))
                                ? "on a title slab, copied (not page-aligned)"
                                : "not on a slab, copied",
                            region ? rt::os::vm::describe(*region).c_str() : "unknown");
                }
            }
        } else {
            storage_.reset(new std::byte[std::size_t(bytes)]());
            cpu_ = reinterpret_cast<std::uint8_t*>(storage_.get());
        }
    }

    ~DescriptorHeap() override {
        if (placed_) {
            std::lock_guard lock(g_placed_heaps_mutex);
            for (const PlacedHeap& h : g_placed_heaps)
                if (h.cpu == cpu_ && h.direct) {
                    std::lock_guard binds(device_.window.heap_binds_mutex);
                    for (std::size_t at = 0; at < h.bytes; at += DeviceState::Window::kPage)
                        device_.window.heap_binds.emplace_back(arena_offset_ + at, VK_NULL_HANDLE, 0);
                }
            std::erase_if(g_placed_heaps, [this](const PlacedHeap& h) { return h.cpu == cpu_; });
        }
        if (in_arena_) device_.arena_release(arena_offset_, VkDeviceSize(desc_.NumDescriptors) * kDescriptorSize,
                                            DeviceState::arena_descriptor_heap);
    }

    bool ok() const { return cpu_ != nullptr; }

    // A node mask of 0 reads back as the one node of a single adapter, as on the PC runtime (d3d12_node_mask_test).
    RT_STRUCT_METHOD(D3D12_DESCRIPTOR_HEAP_DESC, GetDesc, (), ()) {
        D3D12_DESCRIPTOR_HEAP_DESC desc = desc_;
        if (!desc.NodeMask) desc.NodeMask = 1;
        return desc;
    }
    RT_STRUCT_METHOD(D3D12_CPU_DESCRIPTOR_HANDLE, GetCPUDescriptorHandleForHeapStart, (), ()) {
        return {reinterpret_cast<SIZE_T>(cpu_)};
    }
    RT_STRUCT_METHOD(D3D12_GPU_DESCRIPTOR_HANDLE, GetGPUDescriptorHandleForHeapStart, (), ()) {
        if (!(desc_.Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)) return {0};
        if (!in_arena_) log_once("shader-visible heap without a GPU address arena; flags", int(desc_.Flags));
        return {in_arena_ ? UINT64(arena_offset_) : 0};
    }

private:
    DeviceState& device_;
    D3D12_DESCRIPTOR_HEAP_DESC desc_;
    std::unique_ptr<std::byte[]> storage_;
    std::uint8_t* cpu_ = nullptr;
    VkDeviceSize arena_offset_ = 0;
    bool in_arena_ = false;
    bool placed_ = false;  // cpu_ is title memory (set_descriptor_heap_placement), mirrored to the arena range
};
extern std::mutex g_reap_mutex;
extern std::vector<std::function<void()>> g_reap;

class Resource final
    : public Child<Resource, ID3D12ResourceStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable, ID3D12Resource> {
public:
    // {9b3e5f12-7c48-4d0e-a6b1-2f8d4c7e9a35}
    static constexpr GUID kTag{0x9b3e5f12, 0x7c48, 0x4d0e, {0xa6, 0xb1, 0x2f, 0x8d, 0x4c, 0x7e, 0x9a, 0x35}};

    Resource(DeviceState& device, const D3D12_RESOURCE_DESC& desc, const D3D12_HEAP_PROPERTIES& heap,
             D3D12_HEAP_FLAGS heap_flags)
        : device_(device), desc_(desc), heap_(heap), heap_flags_(heap_flags) {}

    // A placed resource lives inside a heap's arena range: the heap owns the range, so only the console VA is kept
    // here and nothing goes back to the arena when this object dies.
    Resource(DeviceState& device, const D3D12_RESOURCE_DESC& desc, const D3D12_HEAP_PROPERTIES& heap,
             D3D12_HEAP_FLAGS heap_flags, VkDeviceSize placed_va)
        : device_(device), desc_(desc), heap_(heap), heap_flags_(heap_flags), placed_(true), va_(placed_va) {}

    ~Resource() override;

    bootytrap::ResourceId id() const { return resource_id(this); }
    VkImage image() const { return image_; }
    bool sparse_image() const { return sparse_image_; }
    std::uint32_t sparse_memory_types() const { return sparse_memory_types_; }
    std::map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>>& title_tiles() { return title_tiles_; }
    VkBuffer buffer() const { return buffer_; }
    const D3D12_RESOURCE_DESC& desc() const { return desc_; }
    VkFormat format() const { return format_; }                  // of the image
    bool has_view_format_list() const { return !view_formats_.empty(); }
    bool allows_view_format(VkFormat format) const {
        return view_formats_.empty() || format == format_ ||
               std::find(view_formats_.begin(), view_formats_.end(), format) != view_formats_.end();
    }
    // The castable-format list in DXGI formats, which the Vulkan list can't tell apart where two families share a
    // VkFormat: B8G8R8X8 and B8G8R8A8 are both BGRA8 images.
    void keep_castable_formats(UINT32 count, const DXGI_FORMAT* formats) {
        if (count && formats) castable_formats_.assign(formats, formats + count);
    }
    bool lists_castable_format(DXGI_FORMAT format) const {
        return std::find(castable_formats_.begin(), castable_formats_.end(), format) != castable_formats_.end();
    }
    bool has_castable_formats() const { return !castable_formats_.empty(); }
    bool r9g9b9e5_as_r32_uint() const { return r9g9b9e5_as_r32_uint_; }
    bool e5_views() const { return image_ && lists_e5_views(desc_); }                  // R32_UINT with R9G9B9E5 views
    bool srgb_twin() const { return image_ && lists_srgb_twin(desc_, format_); }       // sRGB with UNORM views
    // The colour twin of a depth texture's plane (0 depth, 1 stencil) its UAVs write, once one was asked for
    ID3D12Resource* twin(UINT plane) const {
        std::lock_guard lock(twin_mutex_);
        return plane < twins_.size() ? twins_[plane] : nullptr;
    }
    void set_twin(UINT plane, ID3D12Resource* twin) const {
        std::lock_guard lock(twin_mutex_);
        twins_[plane] = twin;
    }
    VkImageAspectFlags aspects() const { return aspects_; }
    bool rgb96() const { return rgb96_; }                        // a 96-bit texture in an RGBA32 image
    std::uint64_t image_address() const { return image_address_; }  // what a T# names the texture by
    VkMemoryPropertyFlags memory_flags() const { return memory_flags_; }  // of the memory type behind it
    const DeviceState& device_state() const { return device_; }

    // Default-heap buffers are ranges of the GPU address arena: console VA = offset, zeroed through the arena's host
    // mapping. Upload and readback buffers keep their own host memory; with buffer device addresses their console
    // VA is their device address minus heap_base, so a shader's heap_base + VA still lands on them (section 3.3).
    HRESULT create_buffer(D3D12_RESOURCE_STATES initial_state = D3D12_RESOURCE_STATE_COMMON);

    // A buffer on the caller's own pages (Xbox device slot 133, create_buffer_at_host_address): `address` is imported
    // with VK_EXT_external_memory_host and the buffer bound to it at offset 0, so the CPU's writes there are the GPU's
    // reads with no copy. Its console VA is `address` itself, the VA the title chose, so vertex, index and immediate
    // writes the title names by that VA find this buffer (VulkanContext::buffer_at). A shader that adds heap_base to
    // that VA does not reach it: the title's own V#s into these pages need the single address space of
    // docs/d3d12_vulkan.md section 3.3, which this does not decide. The pages stay the caller's: nothing is zeroed.
    HRESULT create_host_buffer(void* address);

    // The title's pages could not be imported (create_host_buffer): a host-visible buffer of the same size at the same
    // GPU addresses stands in, and the ranges the GPU reads are copied into it from the title's pages
    // (sync_title_mirror, called as the console list binds them).
    HRESULT create_mirror_buffer(void* address);

    HRESULT create_sparse_buffer();

    // A sparse image with the D3D12 tiling `tiling` (any format with a standard tile shape, mips, the packed tail):
    // made only when the driver's tiling is the same (its tile shape, and its mip tail = the packed tail).
    HRESULT create_sparse_image(const bootytrap::ResourceTiling& tiling);

    // A title texture sampled where the title put it (BOOTYTRAP_TEXTURES_IN_PLACE): an image in the console's swizzle
    // mode bound at console VA `va` in the GPU window, no memory of its own (patches/mesa/0001, patches/wine/0004).
    // E_NOTIMPL when the format, the placement or the driver does not allow it.
    HRESULT create_in_place_image(std::uint32_t swizzle, std::uint64_t va, std::uint64_t linear_pitch = 0,
                                  std::uint64_t console_size = 0);

    // A placed buffer is a range of the heap's arena memory: it has no VkBuffer of its own and its console VA is
    // where it sits in the arena. The arena is host-visible, so an upload or readback place maps that same range.
    HRESULT create_placed_buffer();

    HRESULT create_texture(const Format& format, const std::vector<VkFormat>& castable = {});

    // D3D12 reports the placement alignment of a description that left it 0: 64 KiB, or 4 MiB for a multisampled
    // texture. One the description asked for is kept. Measured on the PC runtime and WARP (d3d12_resource_desc_test).
    RT_STRUCT_METHOD(D3D12_RESOURCE_DESC, GetDesc, (), ());

    // Both sparse resources and the committed fallback report the reserved layout and have no heap of their own.
    void make_reserved(D3D12_TEXTURE_LAYOUT layout) {
        reserved_ = true;
        desc_.Layout = layout;
    }
    bool reserved() const { return reserved_; }
    // A committed resource: neither placed in a heap nor reserved. It owns its memory, like a heap does.
    bool committed() const { return !placed_ && !reserved_; }

    // D3D12 answers only for committed and placed resources (E_INVALIDARG for reserved ones, measured on the PC
    // runtime).
    // Buffers only, as on D3D12; textures have no GPU VA (images are reached through descriptors). An acceleration
    // structure reports its real device address (instance descriptors and builds hand it to the driver); other
    // buffers report their console VA into the GPU address arena.
    D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress() override {
        return accel_ ? gpu_va_ : (va_ ? va_ : title_va_);
    }
    void set_title_va(std::uint64_t va) { title_va_ = va; }

    // A shared render target's memory: its piece i (64 KiB) is the slab page the title mapped at va + i * 64 KiB, so
    // resources the title gives the same pages share them as on the console (Transient_AssignPages, game
    // 0x142473e20: pages assigned once per heap group, never moved under a live resource). Pieces past the title's
    // pages (the driver's size includes DCC/HTILE metadata) get memory of their own. The binds are made by the next
    // window flush, before any submission that can use the image.
    bool bind_shared_target(VkImage image, const VkMemoryRequirements& requirements,
                            std::array<VkDeviceSize, 3>* shared_bytes, std::uint32_t& dedicated_type);
    void zero_tail(VkDeviceMemory memory, VkDeviceSize size, std::uint32_t memory_type);

    //
    // The node masks read back as the one node of a single adapter (0 becomes 1), and the heap flags as the runtime
    // resolves them: the caller's, without the two creation-only bits (CREATE_NOT_RESIDENT, CREATE_NOT_ZEROED), plus
    // the DENY bits of the resource classes this resource is not (buffers 0xC0, textures without render-target or
    // depth use 0x44, the others 0x84). Measured on the PC runtime and WARP (d3d12_node_mask_test).
    HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES* properties, D3D12_HEAP_FLAGS* flags) override;

    D3D12_HEAP_FLAGS resolved_heap_flags() const;

    // Buffers on upload and readback heaps are mapped persistently; the ranges are hints, as on D3D12, except that
    // the host runtime refuses a non-empty read range that ends past the buffer. A texture in a CPU-visible heap has
    // no pointer to give (its layout is the driver's), so D3D12 only lets it be mapped with a null pointer, before
    // WriteToSubresource/ReadFromSubresource.
    HRESULT STDMETHODCALLTYPE Map(UINT subresource, const D3D12_RANGE* read, void** data) override;
    void STDMETHODCALLTYPE Unmap(UINT, const D3D12_RANGE*) override {}

    // CPU copies into and out of a texture subresource. D3D12 completes them before returning and leaves it to
    // the application to keep the GPU off the subresource meanwhile, so a blocking copy is the whole contract.
    HRESULT STDMETHODCALLTYPE WriteToSubresource(UINT subresource, const D3D12_BOX* box, const void* data,
                                                 UINT row_pitch, UINT depth_pitch) override {
        return cpu_copy(true, subresource, box, const_cast<void*>(data), row_pitch, depth_pitch);
    }
    HRESULT STDMETHODCALLTYPE ReadFromSubresource(void* data, UINT row_pitch, UINT depth_pitch, UINT subresource,
                                                  const D3D12_BOX* box) override {
        return cpu_copy(false, subresource, box, data, row_pitch, depth_pitch);
    }

    // Many WriteToSubresource calls in one: one staging buffer and one submission instead of one each (a streamed
    // title texture writes hundreds of page rectangles per refresh, sp88)
    HRESULT write_regions(const TextureWrite* writes, std::size_t count);
    // The GPU detiler's version (detile_texture_regions): the title's tiled bytes into linear rows of a staging buffer
    // on the GPU, then copied into the subresources
    HRESULT detile_regions(const TextureDetile* detiles, std::size_t count);

    // DEBUG (dispatch capture): one subresource's texels, tightly packed, through a copy of its own (its own buffer,
    // command buffer and semaphore, the layout the tracker holds restored after): not the staging queue, which a capture
    // inside a queue's execute cannot enter (sp418)
    bool read_raw(UINT subresource, std::vector<std::uint8_t>& out);

private:
    // One subresource region in copy units: rows of texels, or of 4x4 blocks for block-compressed formats.
    struct Region {
        VkImageSubresourceLayers layers;
        D3D12_BOX box;
        bootytrap::BlockFormat block;
        std::uint32_t rows;
        std::uint64_t row_bytes;
        std::uint32_t slices;
    };

    // The region a copy names, or false when D3D12 would reject it: an unknown subresource, a box whose right,
    // bottom or back edge lies past the mip's, or one that cuts a compressed block anywhere but at the mip edge.
    // An empty or inverted box that passes those checks is no copy at all: `rows` and `slices` are 0, and the host
    // runtime answers S_OK without touching a byte (d3d12_subresource_copy_test, RTX 3060 / 610.88).
    bool region(UINT subresource, const D3D12_BOX* box, Region& out) const;

    HRESULT cpu_copy(bool write, UINT subresource, const D3D12_BOX* box, void* data, UINT row_pitch,
                     UINT depth_pitch);

    // Tightly packed `memory` to or from the region, with VK_EXT_host_image_copy.
    bool host_copy(bool write, const Region& r, void* memory);

    // Every subresource of a new host-transfer image to GENERAL, zero-filled unless the heap said not to.
    bool host_initialize();

    // A host-visible buffer at D3D12's footprint pitch, copied to or from the subresource by a CopyTextureRegion
    // replayed on the device's queue, then waited for. The replay handles the layout (and a first use's zero fill)
    // exactly as it does for the application's own copies.
    template<class Pack, class Unpack>
    HRESULT staged_copy(bool write, UINT subresource, const Region& r, const Pack& pack, const Unpack& unpack) {
        const std::uint64_t pitch = (r.row_bytes + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) /
                                    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
        Staging staging;
        if (!staging.create(device_, pitch * r.rows * r.slices, !write)) return E_OUTOFMEMORY;
        if (write) pack(static_cast<std::byte*>(staging.mapped), pitch);
        const std::uint32_t k = r.block.block;
        const bootytrap::CopyLocation texture{id(), false, subresource, 0, 0, 0, 0, 0};
        const bootytrap::CopyLocation placed{staging.id(), true, 0, 0, std::uint32_t(r.row_bytes / r.block.bytes) * k,
                                           r.rows * k, r.slices, std::uint32_t(pitch)};
        bootytrap::CopyTexture copy{};
        if (write) {
            copy = {texture, r.box.left, r.box.top, r.box.front, placed, false, {}};
        } else {
            copy = {placed, 0, 0, 0, texture, true,
                    {r.box.left, r.box.top, r.box.front, r.box.right, r.box.bottom, r.box.back}};
        }
        bootytrap::CommandList list;
        if (!list.copy_texture(copy) || !list.close()) return E_INVALIDARG;
        if (!staging.execute(device_, list)) return E_FAIL;
        if (!write) unpack(static_cast<const std::byte*>(staging.mapped), pitch);
        return S_OK;
    }

    // A host-visible staging buffer for the length of one call, replayed against on the device's staging queue. Its
    // resource ID is its binding's address, which no COM resource can share.
    struct Staging {
        bootytrap::ResourceBinding binding{};
        // The buffer is destroyed before its backing memory.
        bootytrap::UniqueVkDeviceHandle<VkDeviceMemory> memory;
        bootytrap::UniqueVkDeviceHandle<VkBuffer> buffer;
        void* mapped = nullptr;
        DeviceState* device = nullptr;
        bool registered = false;  // added to the context for a deferred upload (bootytrap::pending_uploads)
        bool in_block = false;    // a slot of a shared staging block (pooled_staging): never freed, always pooled
        Resource* target = nullptr;  // a deferred upload's texture, referenced until its batch has run (sp221)

        bootytrap::ResourceId id() const { return reinterpret_cast<bootytrap::ResourceId>(&binding); }

        bool create(DeviceState& state, std::uint64_t size, bool read_back);
        // A buffer over [offset, offset + size) of `block`, mapped at `block_map` + offset; the block stays the pool's
        bool create_in(DeviceState& state, VkDeviceMemory block, void* block_map, VkDeviceSize offset, std::uint64_t size);

        bool execute(DeviceState& state, const bootytrap::CommandList& list);

        ~Staging() {
            // Deferred uploads reach here through reap_staging after completion.
            if (registered) device->context->remove_resource(id());
        }
    };
    // An upload's staging buffer (registered with the context) from a pool by size class, created only when the class
    // has none free; its last owner gives it back through reap_staging once the GPU is done with it
    static std::shared_ptr<Staging> pooled_staging(DeviceState& device, std::uint64_t size);

    bool cpu_visible() const {
        if (heap_.Type == D3D12_HEAP_TYPE_UPLOAD || heap_.Type == D3D12_HEAP_TYPE_READBACK) return true;
        return heap_.Type == D3D12_HEAP_TYPE_CUSTOM && heap_.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE &&
               heap_.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    }

    // Only these heaps hold bytes the CPU writes. READBACK is CPU-visible but GPU-written, and DEFAULT arena memory
    // is also GPU-written; both can hold stale bytes at replay time, so host_at() must not read them as inputs.
    bool cpu_writable() const {
        if (heap_.Type == D3D12_HEAP_TYPE_UPLOAD) return true;
        return heap_.Type == D3D12_HEAP_TYPE_CUSTOM &&
               (heap_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK ||
                heap_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE);
    }

    DeviceState& device_;
    D3D12_RESOURCE_DESC desc_;
    D3D12_HEAP_PROPERTIES heap_;
    D3D12_HEAP_FLAGS heap_flags_;
    VkImage image_ = VK_NULL_HANDLE;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    DeviceState::PoolAllocation pooled_;  // a committed texture's range of the image pool (memory_ then null)
    bool window_mirror_ = false;  // a window range whose pages are copied in on reference (create_mirror_buffer)
    bool title_mirror_ = false;  // registered as a title mirror (register_title_mirror)
    VkMemoryPropertyFlags memory_flags_ = 0;
    VkAccelerationStructureKHR accel_ = VK_NULL_HANDLE;
    void* mapped_ = nullptr;
    VkFormat format_ = VK_FORMAT_UNDEFINED;
    std::vector<VkFormat> view_formats_;  // creation-time castable list; empty means no restriction
    std::vector<DXGI_FORMAT> castable_formats_;  // the same list as the application gave it
    bool r9g9b9e5_as_r32_uint_ = false;
    mutable std::mutex twin_mutex_;
    mutable std::array<ID3D12Resource*, 2> twins_{};  // owned
    std::uint64_t image_address_ = 0;  // what a T# names the texture by
    bool rgb96_ = false;
    VkImageAspectFlags aspects_ = 0;
    std::uint64_t buffer_va_ = 0;
    std::uint64_t gpu_va_ = 0;
    bool reserved_ = false;
    bool sparse_image_ = false;
    std::uint32_t sparse_memory_types_ = 0;  // what its tiles may be bound to
    std::map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> title_tiles_;  // tile -> pool (block, tile)
    int texture_account_ = -1;  // DEBUG: kTextureAccounts index of its memory, -1 for none
    std::uint64_t shared_target_va_ = 0;  // a shared render target's title VA (share_title_pages), 0 for none
    VkDeviceSize shared_own_bytes_ = 0;   // its memory past the title's pages
    VkBuffer tail_zero_ = VK_NULL_HANDLE;  // over that memory, for the fill that zeroes it
    VkDeviceSize texture_account_bytes_ = 0;
    bool placed_ = false;
    bootytrap::ResourceBinding binding_{};  // a texture's, as registered with the context
    bool host_transfer_ = false;          // created with VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT
    D3D12_GPU_VIRTUAL_ADDRESS va_ = 0;
    // A texture's console address (set_title_va): where the title has its memory. The console's CPU and GPU share
    // one address space and the title uses a texture's GetGPUVirtualAddress as a CPU pointer (it clears a 256x256
    // R32_FLOAT texture through it at boot, FUN_144fd2980). 0 for a PC texture, which has no GPU address.
    std::uint64_t title_va_ = 0;
    VkDeviceSize arena_offset_ = 0;
    bool in_arena_ = false;
};
bool vertex_format(DXGI_FORMAT format, VkFormat& out, UINT& bytes);
VkBlendFactor blend_factor(D3D12_BLEND blend);
VkBlendOp blend_op(D3D12_BLEND_OP op);
VkLogicOp logic_op(D3D12_LOGIC_OP op);
VkCompareOp compare_op(D3D12_COMPARISON_FUNC func);
VkStencilOpState stencil_face(const D3D12_DEPTH_STENCILOP_DESC& face, UINT8 read_mask, UINT8 write_mask);
bool equal_semantic(const std::string& a, const char* b);
// A heap (section 3.3): a range of the GPU address arena, as large as the game asked for, so a placed buffer can
// name any 64 KiB-aligned offset in it. Textures placed in it still get their own VkDeviceMemory; the offset is only
// their key, which keeps optimal-tiling images out of the arena's memory type.
class Heap final
    : public Child<Heap, ID3D12HeapStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable, ID3D12Heap> {
public:
    // {5d20c7a4-8e13-4b6d-9f27-3a1c94e0b7d8}
    static constexpr GUID kTag{0x5d20c7a4, 0x8e13, 0x4b6d, {0x9f, 0x27, 0x3a, 0x1c, 0x94, 0xe0, 0xb7, 0xd8}};

    Heap(DeviceState& device, const D3D12_HEAP_DESC& desc) : device_(device), desc_(desc) {
        VkDeviceSize offset = 0;
        if (device_.arena.mapped &&
            device_.arena_allocate(desc_.SizeInBytes, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, offset,
                                   DeviceState::arena_heap)) {
            std::pair<VkDeviceMemory, VkDeviceSize> backing;
            {
                std::lock_guard lock(device_.arena.mutex);
                backing = device_.arena_backing(offset);
            }
            const VkDeviceSize arena_offset = offset;
            const auto initial =
                rt::memory::initial_contents(rt::memory::Origin::heap, std::uint32_t(desc_.Flags), false, zero_rules());
            if (initial == rt::memory::Initial::zero)
                std::memset(device_.arena.mapped + offset, 0, std::size_t(desc_.SizeInBytes));
            allocation_ = std::shared_ptr<const bootytrap::TileHeapAllocation>(
                new bootytrap::TileHeapAllocation{backing.first, backing.second, desc_.SizeInBytes,
                                                device_.arena.memory_type},
                [&device, arena_offset](const bootytrap::TileHeapAllocation* allocation) {
                    device.arena_release(arena_offset, allocation->size, DeviceState::arena_heap);
                    delete allocation;
                });
        }
    }

    // An existing heap (OpenExistingHeapFromAddress): `memory` is the caller's committed range imported with
    // VK_EXT_external_memory_host, and the heap owns that VkDeviceMemory, not the range. Not in the arena.
    Heap(DeviceState& device, const D3D12_HEAP_DESC& desc, VkDeviceMemory memory, std::uint32_t memory_type,
         const void* address)
        : device_(device), desc_(desc), host_address_(address) {
        allocation_ = std::shared_ptr<const bootytrap::TileHeapAllocation>(
            new bootytrap::TileHeapAllocation{memory, 0, desc_.SizeInBytes, memory_type},
            [device = device_.info.device, free = device_.context->vk.vkFreeMemory]
            (const bootytrap::TileHeapAllocation* allocation) {
                free(device, allocation->memory, nullptr);
                delete allocation;
            });
    }

    // As the host reports it (measured against the PC runtime, d3d12_vulkan_device_test compare_heap_descs): the
    // alignment the heap was placed with (64 KiB for an Alignment of 0) and the one node for a node mask of 0, as the
    // layer's resources, descriptor heaps and queues already answer.
    RT_STRUCT_METHOD(D3D12_HEAP_DESC, GetDesc, (), ()) {
        D3D12_HEAP_DESC desc = desc_;
        desc.Alignment = alignment();
        desc.Properties.CreationNodeMask = 1;
        desc.Properties.VisibleNodeMask = 1;
        return desc;
    }

    bool reserved() const { return bool(allocation_); }
    // An existing heap: the caller's memory, not an arena range, so offset() is not a place in the arena.
    const void* host_address() const { return host_address_; }
    VkDeviceSize offset() const { return allocation_->offset; }
    UINT64 bytes() const { return desc_.SizeInBytes; }
    UINT64 alignment() const { return desc_.Alignment ? desc_.Alignment : D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT; }
    const D3D12_HEAP_PROPERTIES& properties() const { return desc_.Properties; }
    D3D12_HEAP_FLAGS flags() const { return desc_.Flags; }
    std::shared_ptr<const bootytrap::TileHeapAllocation> tiles(const bootytrap::VulkanContext& context, bool image,
                                                           std::uint32_t memory_types) {
        const auto denied = image ? D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES : D3D12_HEAP_FLAG_DENY_BUFFERS;
        if (device_.context.get() != &context || desc_.Properties.Type != D3D12_HEAP_TYPE_DEFAULT ||
            (desc_.Flags & denied) || host_address_) return {};
        std::lock_guard lock(backing_mutex_);
        if (!image && device_.tiles_share_arena()) {
            if (tile_allocation_) return {};
            arena_tiles_ = true;
            return allocation_;
        }
        // Vulkan only guarantees sparse aliasing between compatible images. A texture tile heap has its own
        // backing, so a heap already used for buffer tiles or placed buffers cannot also map texture tiles.
        if (arena_tiles_ || (tile_allocation_ && image_tiles_ != image)) return {};
        if (placed_buffer_ || (image && placed_image_)) return {};
        if (!tile_allocation_) {
            std::uint32_t memory_type = 0;
            if (!image) memory_types = device_.sparse_buffer_memory_types;
            const VkMemoryRequirements requirements{desc_.SizeInBytes, bootytrap::tile_size_in_bytes,
                                                    memory_types};
            const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::heap);
            const auto memory = device_.allocate(requirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                                  nullptr, !image, &memory_type);
            if (!memory) return {};
            image_tiles_ = image;
            tile_allocation_ = std::shared_ptr<const bootytrap::TileHeapAllocation>(
                new bootytrap::TileHeapAllocation{memory, 0, desc_.SizeInBytes, memory_type},
                [device = device_.info.device, free = device_.context->vk.vkFreeMemory]
                (const bootytrap::TileHeapAllocation* allocation) {
                    free(device, allocation->memory, nullptr);
                    delete allocation;
                });
        }
        return tile_allocation_;
    }

    bool use_as_placed_resource(bool buffer) {
        std::lock_guard lock(backing_mutex_);
        // A placed resource cannot alias the separate sparse memory allocation.
        if (tile_allocation_ && (buffer || image_tiles_)) return false;
        (buffer ? placed_buffer_ : placed_image_) = true;
        return true;
    }

private:
    DeviceState& device_;
    D3D12_HEAP_DESC desc_;
    const void* host_address_ = nullptr;
    std::shared_ptr<const bootytrap::TileHeapAllocation> allocation_;
    std::mutex backing_mutex_;
    std::shared_ptr<const bootytrap::TileHeapAllocation> tile_allocation_;
    bool placed_buffer_ = false;
    bool placed_image_ = false;
    bool arena_tiles_ = false;
    bool image_tiles_ = false;
};
void register_literal_samplers(DeviceState& device, const bootytrap::ShaderEntry& entry);

// Among index entries for one program (containers with the same FSSM program; 789 groups in the 26,503-shader
// corpus), the one to build: the first that `fits` and declares no set-0 bindings (the cheaper pipeline); else the
// first that fits; else the first without bindings; else the first. Null when there is none.
template<typename Fits>
const bootytrap::ShaderEntry* pick_entry(const std::vector<const bootytrap::ShaderEntry*>& candidates, Fits&& fits) {
    const bootytrap::ShaderEntry* fitting = nullptr;
    const bootytrap::ShaderEntry* unbound = nullptr;
    for (const bootytrap::ShaderEntry* e : candidates) {
        const bool fit = fits(*e);
        if (fit && !e->binding_count) return e;
        if (fit && !fitting) fitting = e;
        if (!e->binding_count && !unbound) unbound = e;
    }
    if (fitting) return fitting;
    if (unbound) return unbound;
    return candidates.empty() ? nullptr : candidates.front();
}
bool layout_feeds(const bootytrap::ShaderEntry& vs, const D3D12_INPUT_LAYOUT_DESC& layout);

class RootSignature final
    : public Child<RootSignature, ID3D12RootSignatureStubs, ID3D12Object, ID3D12DeviceChild, ID3D12RootSignature> {
public:
    // {3e9b4a61-2d7c-4f18-b5a0-c71e8d92f036}
    static constexpr GUID kTag{0x3e9b4a61, 0x2d7c, 0x4f18, {0xb5, 0xa0, 0xc7, 0x1e, 0x8d, 0x92, 0xf0, 0x36}};
    RootSignature(RootArgumentLayout layout, std::string content)
        : layout_(std::move(layout)), content_(std::move(content)) {}
    const RootArgumentLayout& layout() const { return layout_; }
    // SHA-256 of the serialized root signature: a cached PSO matches root signatures with the same content.
    const std::string& content() const { return content_; }

private:
    RootArgumentLayout layout_;
    std::string content_;
};

// The ID3DBlob GetCachedBlob returns (d3d12/com/blob.h)
using CachedBlob = rt::d3d12::Blob;

// A shader as the key sees it, without reading the whole program on every PSO: a DXBC container already carries a
// checksum of its contents (bytes 4..19), so that and the size stand for it. A container without one (all zero, as
// hand-built test containers have) or other bytecode is hashed with FNV-1a.
// Shader bytecode the engine passes as an SGD5 record (bootytrap::sgd5_container), unpacked to its DXBC container
// for the length of one PSO creation call; everything after reads the container as for any other shader.
struct UnpackedBytecode {
    std::vector<std::vector<std::uint8_t>> storage;
    void unpack(D3D12_SHADER_BYTECODE& code) {
        if (!code.pShaderBytecode || code.BytecodeLength < 12) return;
        auto container = bootytrap::sgd5_container(
            {static_cast<const std::uint8_t*>(code.pShaderBytecode), code.BytecodeLength});
        if (container.empty()) return;
        storage.push_back(std::move(container));
        code.pShaderBytecode = storage.back().data();
        code.BytecodeLength = storage.back().size();
    }
};

void key_root_signature(bootytrap::cached_pso::KeyBuilder& key, ID3D12RootSignature* signature);
bootytrap::cached_pso::Key pipeline_key(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc);
bootytrap::cached_pso::Key pipeline_key(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc);
HRESULT check_cached_pso(const bootytrap::cached_pso::Identity& identity, const bootytrap::cached_pso::Key& key,
                         const D3D12_CACHED_PIPELINE_STATE& cached);

// The console's ID3D12PipelineState goes past the public interface, which ends at slot 8 (GetCachedBlob). The
// FidelityFX DLL calls slot 11 on every compute pipeline it creates (docs/d3d12_command_objects.md, "Pipeline slot 11
// sizes the compute scratch"). These three are declared here, ahead of Object's virtual destructor, so they are vtable
// slots 9, 10 and 11 under MSVC and GCC alike; declared in PipelineState itself they would come after the destructor,
// which takes one slot under MSVC and two under GCC. d3d12_fspx_compute_test calls slot 11 through the vtable.
class XboxPipelineStateStubs : public ID3D12PipelineStateStubs {
public:
    virtual HRESULT STDMETHODCALLTYPE xbox_slot9(UINT64, UINT64, UINT64) = 0;
    virtual HRESULT STDMETHODCALLTYPE xbox_slot10(UINT64, UINT64, UINT64) = 0;
    virtual HRESULT STDMETHODCALLTYPE xbox_slot11(UINT64, UINT64, void** out) = 0;
};

// A pipeline state. Compute only for now: the shader is found by the SHA-256 of its FSSM program in the
// translator's index, and the FSSM blob is copied into the arena as the shader's code base.
// A D3D12_PIPELINE_STATE_STREAM_DESC (ID3D12Device2::CreatePipelineState) as the descriptions the PSO creators take.
// The stream is a run of subobjects, each a D3D12_PIPELINE_STATE_SUBOBJECT_TYPE followed by its description at that
// description's alignment, each subobject starting at pointer alignment (the d3dx12.h layout, `alignas(void*)`). A
// subobject that is absent takes the runtime's default (the CD3DX12 defaults: depth test on with LESS, back-face
// culling, no blending, sample mask 0xFFFFFFFF, one sample). A type given twice, a truncated stream or an unknown
// type is E_INVALIDARG, as on the PC runtime; state this layer cannot honour yet is E_NOTIMPL with a log.
struct PipelineStream {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC graphics{};
    D3D12_COMPUTE_PIPELINE_STATE_DESC compute{};
    D3D12_SHADER_BYTECODE ms{};
    D3D12_SHADER_BYTECODE as{};
    bool has_cs = false;
    bool has_graphics_stage = false;  // VS, PS, DS, HS, GS, AS or MS
    bool depth_bounds = false;        // DEPTH_STENCIL1/2 DepthBoundsTestEnable
};
HRESULT parse_pipeline_stream(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, PipelineStream& out);

// Bounds the SPIR-V being compiled at once. The driver's memory during a compile grows with the module (RADV took
// gigabytes over the 4-5 MiB translated modules: RaytracingResolve, the largest FSPX programs), and six of those at
// once filled the process's memory during boot and sent it into swap. A compile always starts when none is running.
// BOOTYTRAP_COMPILE_BUDGET_MB sets the budget (default 6 MiB of SPIR-V, 0 for no limit).
class CompileBudget {
public:
    class Hold {
    public:
        Hold(CompileBudget& budget, std::size_t bytes) : budget_(budget), bytes_(budget.acquire(bytes)) {}
        ~Hold() { budget_.release(bytes_); }
        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;

    private:
        CompileBudget& budget_;
        std::size_t bytes_;
    };

private:
    std::size_t acquire(std::size_t bytes) {
        if (!limit_) return 0;
        std::unique_lock lock(mutex_);
        freed_.wait(lock, [&] { return in_flight_ == 0 || in_flight_ + bytes <= limit_; });
        in_flight_ += bytes;
        return bytes;
    }
    void release(std::size_t bytes) {
        if (!bytes) return;
        {
            std::lock_guard lock(mutex_);
            in_flight_ -= bytes;
        }
        freed_.notify_all();
    }

    std::size_t limit_ = std::size_t(sw::get(sw::COMPILE_BUDGET_MB)) << 20;
    std::mutex mutex_;
    std::condition_variable freed_;
    std::size_t in_flight_ = 0;
};
CompileBudget& compile_budget();
bool warm_fspx_on();
void warm_fspx_pipelines(DeviceState& device);
void probe_fspx_dispatch(DeviceState& device);
void probe_spin_dispatch(DeviceState& device);

class PipelineState final
    : public Child<PipelineState, XboxPipelineStateStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                   ID3D12PipelineState> {
public:
    // {8d2f6c14-b0e7-4a93-9c58-1f4a7e3b6d20}
    static constexpr GUID kTag{0x8d2f6c14, 0xb0e7, 0x4a93, {0x9c, 0x58, 0x1f, 0x4a, 0x7e, 0x3b, 0x6d, 0x20}};
    explicit PipelineState(DeviceState& device) : device_(device) { ++bootytrap::stats::pipelines_alive; }

    // Whether the pixel shader writes memory other shaders can see: an image write, an atomic, or a store through
    // a pointer that is not an output, function or private variable. False without a pixel shader.
    bool pixel_side_effects() const;

    // The depth and stencil state the pipeline was built with, for the diagnostic run's PIPELINE lines
    std::string depth_summary() const;

    std::string stage_names() const {
        std::string out;
        for (const Recipe::Code& code : recipe_.codes)
            if (code.entry) out += (out.empty() ? "" : " ") + code.entry->name;
        return out;
    }

    ~PipelineState() override;

    // Pipeline layouts declare the whole 144-byte block as one push-constant range. A device whose
    // maxPushConstantsSize is smaller (128 bytes is the Vulkan minimum, which some Intel and mobile drivers
    // report) needs the uniform-buffer tail #224 flags with push_constants_need_fallback, which is not built yet,
    // so pipelines are refused there with the limit named instead of breaking VUID-VkPushConstantRange-size-00298.
    bool push_constants_fit() const;

    // Asks for the subgroup size the shader was translated for, where the device allows (d3d12/com/subgroup_size.h): the
    // stage gets VkPipelineShaderStageRequiredSubgroupSizeCreateInfo in `storage` (which must outlive pipeline
    // creation) and, for compute, REQUIRE_FULL_SUBGROUPS. A size the device cannot give is reported, not hidden.
    void subgroup_size_for(const bootytrap::ShaderEntry& entry, VkPipelineShaderStageRequiredSubgroupSizeCreateInfo& storage,
                           VkPipelineShaderStageCreateInfo& stage);

    std::uintptr_t id() const { return reinterpret_cast<std::uintptr_t>(static_cast<const ID3D12PipelineState*>(this)); }
    void set_cache_key(bootytrap::cached_pso::Key key) { cache_key_ = std::move(key); }

    // A null pointer is accepted with S_OK, as by the PC runtime (measured on an RTX 3060 and WARP).
    HRESULT STDMETHODCALLTYPE GetCachedBlob(ID3DBlob** blob) override {
        if (!blob) return S_OK;
        *blob = new CachedBlob(bootytrap::cached_pso::encode(device_.pso_identity, cache_key_));
        return S_OK;
    }

    // Slots 9 and 10: console methods no caller is known to use; refused, and named once in the log.
    HRESULT STDMETHODCALLTYPE xbox_slot9(UINT64, UINT64, UINT64) override {
        log_once("console pipeline slot called (not implemented); slot", 9);
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE xbox_slot10(UINT64, UINT64, UINT64) override {
        log_once("console pipeline slot called (not implemented); slot", 10);
        return E_NOTIMPL;
    }

    // Slot 11, called by the FidelityFX DLL as (0, 0, &obj) after it creates a pipeline. It reads one dword through
    // obj's slot 3 (the shape of ID3DBlob::GetBufferPointer), multiplies it by 1024, releases obj through slot 2, and
    // creates and binds a compute scratch buffer before a dispatch only when that value is non-zero (measured in the
    // DLL's code, docs/d3d12_command_objects.md). The answer is a blob holding 0: none of the 1.0.2.1 DLL's 29 programs
    // enables scratch (COMPUTE_PGM_RSRC2.SCRATCH_EN clear in all 29) or has a scratch instruction (measured), and a
    // translated module keeps its private data in SPIR-V, not in a console scratch buffer. With 0 the DLL creates no
    // scratch buffer and skips list slot 141. The arguments are logged once when they are not the measured zeros.
    HRESULT STDMETHODCALLTYPE xbox_slot11(UINT64 a, UINT64 b, void** out) override {
        if (a || b) log_once("console pipeline slot 11 with unexpected arguments; first", int(a ? a : b));
        if (!out) return E_POINTER;
        *out = static_cast<ID3DBlob*>(new CachedBlob(std::vector<std::uint8_t>(4, 0)));
        return S_OK;
    }

    bool compute() const { return registered_ && !is_graphics_; }
    // A list set it: its compile starts now, ahead of the dispatch (DeferredCompile::prefetch)
    void prefetch_compute() const {
        if (compute() && pipeline_.deferred) bootytrap::DeferredCompile::prefetch(pipeline_.deferred);
    }
    bool graphics() const { return registered_ && is_graphics_; }
    const std::vector<bootytrap::SubgroupRequest>& subgroup_requests() const { return subgroup_requests_; }

    // A VS (+ GS) (+ PS) pipeline for dynamic rendering. Vertex input comes from the input layout matched to the
    // VS's input signature by semantic name and index: location = the element's register, the translator's rule
    // (docs/design.md, "Vertex fetch"). Refused with a log: hull and domain stages, stream output, the centre
    // multisample pattern, two stages that both read their code base, and state that needs a Vulkan feature the
    // device lacks (including the geometryShader feature a GS needs). A GS takes triangles; the sample count may
    // be above one. Viewport, scissor, topology, vertex strides, stencil reference and blend factor are dynamic,
    // set from the list's state at each draw.
    // With `ms` (a pipeline state stream's MS subobject) it is an MS (+ PS) pipeline on VK_EXT_mesh_shader instead:
    // no VS, no vertex input or input assembly (the input layout, topology type and strip cut are ignored, as D3D12
    // does for mesh PSOs), drawn by DispatchMesh. An AS (amplification shader) is refused: the game has none.
    HRESULT create_graphics(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc, const D3D12_SHADER_BYTECODE* ms = nullptr,
                            const D3D12_SHADER_BYTECODE* as = nullptr);

    HRESULT create_compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc);

private:
    // What a graphics pipeline is made from, so variants can be built at draw time.
    struct Recipe {
        bool mesh = false;  // no vertex input or input assembly state, and no dynamic topology or strides
        std::vector<VkPipelineShaderStageCreateInfo> stages;  // modules left null, made per build from `codes`
        struct Code {
            const bootytrap::ShaderEntry* entry = nullptr;  // the library's module, unless `words` holds the code
            std::shared_ptr<const std::vector<std::uint32_t>> words;  // a patched or built-in stage's code (intern_spirv)
        };
        std::vector<Code> codes;  // one per stage
        // One per entry of create_graphics's stage table (VS, GS, PS), static_assert there; what `stages` chain.
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_sizes[3]{};
        std::vector<VkVertexInputAttributeDescription> attributes;
        std::vector<VkVertexInputBindingDescription> bindings;
        std::vector<VkVertexInputBindingDivisorDescriptionEXT> divisors;
        VkPipelineInputAssemblyStateCreateInfo assembly{};
        VkPipelineRasterizationStateCreateInfo raster{};
        bool conservative = false;
        VkPipelineMultisampleStateCreateInfo multisample{};
        VkSampleMask sample_mask = ~0u;
        std::uint32_t wide_targets = 0;  // render targets the pixel stage writes with 32-bit exports (bit per RT)
        VkPipelineDepthStencilStateCreateInfo depth{};
        std::vector<VkPipelineColorBlendAttachmentState> blends;
        VkPipelineColorBlendStateCreateInfo blend{};
    };

    // The graphics pipeline with the formats of the `unbound` slots (bootytrap::GraphicsPipeline::variant) undefined.
    VkPipeline build(std::uint32_t unbound) const;

    // Graphics pipeline libraries (VK_EXT_graphics_pipeline_library): the vertex input, pre-rasterization and
    // fragment shader parts are built once per PSO and kept, a fragment output part (blend, multisample, formats) per
    // format key, and each variant is a fast link of them, no shader compiled. Whole pipelines for every format
    // variant compiled the stages again each time, on the submission path for console pipelines, and RADV kept them
    // all (sp193: presents stopped for the compiles; sp194: the run hit its memory limit). VK_NULL_HANDLE when a part
    // fails: build_formats then makes a whole pipeline.
    // The vertex shader's stage and the RECTLIST geometry shader made for it (rect_geometry_shader), their modules
    // in `modules` for the caller to destroy. False, noted in the errors book, when there is none to make.
    bool rect_stages(std::vector<VkShaderModule>& modules, std::vector<VkPipelineShaderStageCreateInfo>& stages) const;

    // libs_only: build the shader parts (vertex input, pre-rasterization, fragment shader) and stop
    VkPipeline link_formats(const std::vector<VkFormat>& colors, VkFormat depth_format,
                            VkImageAspectFlags depth_aspects, bool quad_mask, bool rect, bool libs_only = false) const;

    void destroy_libraries() const;

    // full: a whole pipeline even with GPL (an optimised replacement for a fast link, optimise_variant)
    VkPipeline build_formats(const std::vector<VkFormat>& colors, VkFormat depth_format,
                             VkImageAspectFlags depth_aspects, bool quad_mask = false, bool rect = false,
                             bool full = false) const;

    // BOOTYTRAP_GPL_OPTIMIZE: the format variant `key` (format_variant's key) built again as a whole pipeline on an
    // idle compile thread, replacing its fast link for later draws. Called under variants_mutex_.
    void optimise_variant(const std::vector<std::uint32_t>& key);

    // A console pipeline's pipeline for the formats a draw binds (bootytrap::GraphicsPipeline::format_variant).
    VkPipeline format_variant(const std::vector<VkFormat>& colors, VkFormat depth, VkImageAspectFlags aspects,
                              bool quad_mask, bool rect);

    // Built on first use and kept until the PSO is released (replay may call this from any queue).
    VkPipeline variant(std::uint32_t unbound);

    DeviceState& device_;
    bootytrap::ComputePipeline pipeline_;
    bootytrap::GraphicsPipeline graphics_;
    Recipe recipe_;
    std::mutex variants_mutex_;
    std::map<std::uint32_t, VkPipeline> variants_;
    std::map<std::vector<std::uint32_t>, VkPipeline> format_variants_;
    // The last format_variant key and its pipeline: most draws of a pipeline repeat its previous draw's formats, and
    // building the map's vector key for each draw was a share of replay's prepare (sp650)
    std::array<std::uint32_t, 12> last_format_key_{};
    std::size_t last_format_key_size_ = 0;
    VkPipeline last_format_pipeline_ = VK_NULL_HANDLE;
    // BOOTYTRAP_GPL_OPTIMIZE, under variants_mutex_: draws so far, whether the last key's optimisation was asked for,
    // the keys asked for, and the fast links replaced (kept until the PSO goes: recorded lists may still use them)
    std::uint64_t draws_ = 0;
    bool last_format_optimised_ = false;
    std::set<std::vector<std::uint32_t>> optimised_keys_;
    std::vector<VkPipeline> superseded_;
    // Graphics pipeline libraries (link_formats), under lib_mutex_
    mutable std::mutex lib_mutex_;
    mutable bool shader_libs_built_ = false, libs_failed_ = false;
    mutable VkPipeline vi_lib_ = VK_NULL_HANDLE, pre_lib_ = VK_NULL_HANDLE, frag_lib_ = VK_NULL_HANDLE;
    mutable VkPipeline frag_quad_lib_ = VK_NULL_HANDLE;  // the pixel shader specialized for OMSetSampleMaskX
    mutable VkPipeline pre_rect_lib_ = VK_NULL_HANDLE;   // the vertex shader with the RECTLIST geometry shader
    mutable bool pre_rect_failed_ = false;
    mutable bool frag_quad_failed_ = false;
    // Fragment-shader parts for a wide-export mask other than the recipe's (bit 8: quad-masked): the targets a draw
    // binds decide which exports are 32-bit, and a PSO's declared formats may not be them (format_variant)
    mutable std::map<std::uint32_t, VkPipeline> frag_wide_libs_;
    mutable std::map<std::vector<std::uint32_t>, VkPipeline> output_libs_;
    VkDeviceSize code_base_ = 0;
    VkDeviceSize code_bytes_ = 0;
    bool registered_ = false;
    bool is_graphics_ = false;
    std::vector<bootytrap::SubgroupRequest> subgroup_requests_;  // one per stage, in creation order
    bootytrap::cached_pso::Key cache_key_;
};

// A view of a texture as Create*View describes it, before the resource's own shape is applied.
struct TextureView {
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;  // UNKNOWN: the resource's
    bootytrap::gfx10::ImageType type = bootytrap::gfx10::ImageType::image_2d;
    UINT first_mip = 0;
    UINT mip_count = ~0u;  // ~0: to the last
    UINT first_layer = 0;
    UINT layer_count = ~0u;
    UINT mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    UINT plane = 0;
    float min_lod = 0.0f;
};

// The Vulkan objects create_vulkan_device_standalone made, destroyed with the device.
struct OwnedRuntime {
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkInstance instance = VK_NULL_HANDLE;
};
}  // namespace vkd
}  // namespace rt::d3d12
