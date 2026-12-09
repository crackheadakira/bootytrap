// Resource: buffer and texture creation, mapping, CPU copies and uploads; memory allocation and creation checks.
#include "d3d12/vk/device.h"
#include "diag/copy_ledger.h"
#include "memory/readable.h"
#include <map>

namespace rt::d3d12 {
static_assert(rt::memory::kHeapNotZeroed == D3D12_HEAP_FLAG_CREATE_NOT_ZEROED);
namespace {
using rt::memory::Origin;
bool starts_zeroed(Origin origin, D3D12_HEAP_FLAGS flags, bool shared_target_zero = false) {
    return rt::memory::initial_contents(origin, std::uint32_t(flags), shared_target_zero, zero_rules()) ==
           rt::memory::Initial::zero;
}
}  // namespace
namespace vkd {
bool DeviceState::memory_requirements(const VkImageCreateInfo& create, VkMemoryRequirements& out) const {
    if (FAILED(check_image_support(create))) return false;
    if (image_requirements) {
        VkDeviceImageMemoryRequirements query{VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS};
        query.pCreateInfo = &create;
        VkMemoryRequirements2 result{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        image_requirements(info.device, &query, &result);
        out = result.memoryRequirements;
        return true;
    }
    auto& vk = context->vk;  // without the query, a throwaway image
    VkImage image = VK_NULL_HANDLE;
    VkImageCreateInfo shared = create;
    share(shared);
    if (vk.vkCreateImage(info.device, &shared, nullptr, &image) != VK_SUCCESS) return false;
    vk.vkGetImageMemoryRequirements(info.device, image, &out);
    vk.vkDestroyImage(info.device, image, nullptr);
    return true;
}

VkDeviceMemory DeviceState::allocate(const VkMemoryRequirements& requirements, VkMemoryPropertyFlags required,
                                     VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags* chosen,
                                     bool device_address, std::uint32_t* chosen_type) const {
    BT_SECTION("vk allocate");
    VkMemoryAllocateFlagsInfo flags_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    for (const std::uint32_t i :
         bootytrap::memory_type_order(memory, requirements.memoryTypeBits, required, preferred, requirements.size)) {
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        if (device_address) allocate.pNext = &flags_info;
        allocate.allocationSize = requirements.size;
        allocate.memoryTypeIndex = i;
        VkDeviceMemory out = VK_NULL_HANDLE;
        const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::current == bootytrap::memory_report::other ? bootytrap::memory_report::resource : bootytrap::memory_report::current);
        if (context->vk.vkAllocateMemory(info.device, &allocate, nullptr, &out) == VK_SUCCESS) {
            if (chosen) *chosen = memory.memoryTypes[i].propertyFlags;
            if (chosen_type) *chosen_type = i;
            if (bootytrap::spilled_to_host(required, preferred, memory.memoryTypes[i].propertyFlags))
                std::call_once(spill_logged, [&] {
                    const std::uint32_t heap = memory.memoryTypes[i].heapIndex;
                    BT_INFO("d3d12", "a %llu-byte allocation did not fit in device-local memory and went "
                                 "to memory type %u (heap %u, %llu MiB); later ones are not logged\n",
                                 static_cast<unsigned long long>(requirements.size), i, heap,
                                 static_cast<unsigned long long>(memory.memoryHeaps[heap].size >> 20));
                });
            return out;
        }
    }
    return VK_NULL_HANDLE;
}

// Why the host would refuse these heap properties, or null if it accepts them.
const char* heap_properties_refusal(const D3D12_HEAP_PROPERTIES& heap) {
    if (heap.Type < D3D12_HEAP_TYPE_DEFAULT || heap.Type > D3D12_HEAP_TYPE_GPU_UPLOAD) return "heap type";
    // CheckFeatureSupport reports OPTIONS16.GPUUploadHeapSupported FALSE, and a host runtime without GPU upload heaps
    // (Resizable BAR off) refuses the type.
    if (heap.Type == D3D12_HEAP_TYPE_GPU_UPLOAD) return "GPU upload heap, which OPTIONS16 reports unsupported";
    const bool custom = heap.Type == D3D12_HEAP_TYPE_CUSTOM;
    const bool page_given = heap.CPUPageProperty != D3D12_CPU_PAGE_PROPERTY_UNKNOWN;
    const bool pool_given = heap.MemoryPoolPreference != D3D12_MEMORY_POOL_UNKNOWN;
    if (custom ? !(page_given && pool_given) : (page_given || pool_given))
        return "CPU page property or memory pool (given only, and both, on custom heaps)";
    if (heap.CreationNodeMask > 1 || heap.VisibleNodeMask > 1) return "node mask (one node)";
    return nullptr;
}

// Why the host would refuse this CreateHeap description, or null if these checks pass (D3D-238). A probe on an
// RX 5700 and WARP refuses an alignment other than 0, 64 KiB and 4 MiB, the heap properties above (a type of 0, a
// custom heap without a CPU page property), and a heap that denies buffers and both kinds of texture. ALLOW_DISPLAY
// (CreateCommittedResource on a default heap only, per the D3D12_HEAP_FLAGS documentation) is refused too, confirmed
// on an RTX 4070 SUPER and a UHD 770 host by @CowBoYdu76. Those hosts accept HARDWARE_PROTECTED, so it is not refused.
const char* heap_desc_refusal(const D3D12_HEAP_DESC& desc) {
    if (!desc.SizeInBytes) return "zero size";
    if (desc.Alignment && desc.Alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT &&
        desc.Alignment != D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT)
        return "alignment (0, 64 KiB or 4 MiB)";
    if (const char* why = heap_properties_refusal(desc.Properties)) return why;
    constexpr UINT deny_all = D3D12_HEAP_FLAG_DENY_BUFFERS | D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES |
                              D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES;
    if ((UINT(desc.Flags) & deny_all) == deny_all) return "heap flags denying every resource kind";
    if (UINT(desc.Flags) & D3D12_HEAP_FLAG_ALLOW_DISPLAY) return "ALLOW_DISPLAY (committed resources only)";
    return nullptr;
}

// Why the host would refuse this committed resource, or null if these checks pass. The flag and format tables were
// measured on an RX 9070 XT, an integrated Radeon and WARP, which agree on all of them. Cross-adapter resources
// (valid there only as a row-major texture on a SHARED | SHARED_CROSS_ADAPTER heap) are refused: this layer has no
// cross-adapter sharing.
// The initial state a committed, placed or reserved resource may start in, as the host runtime answers it
// (d3d12_vulkan_device_test's compare_placed_reserved and its "committed: ... state" cases, RTX 3060 / 610.88).
// A buffer takes any bits, unknown ones too, except RAYTRACING_ACCELERATION_STRUCTURE without UAV access, or at all
// on a device without acceleration structures (the host refuses it where OPTIONS5 reports no ray tracing: an
// integrated Radeon, measured by @aguedou-34 on #2462; here, a device with neither the KHR acceleration structures
// nor the XDXR builds). A texture
// takes exactly GENERIC_READ, or one write state alone (RENDER_TARGET, UNORDERED_ACCESS and DEPTH_WRITE need the
// matching resource flag), or any mix of read states (DEPTH_READ needs ALLOW_DEPTH_STENCIL; the shader-resource
// states are refused with DENY_SHADER_RESOURCE). The buffer-only bits (vertex/constant, index, indirect, stream
// output, acceleration structure) and undefined bits are refused on a texture, also inside a mix.
const char* initial_state_refusal(bool buffer, UINT flags, D3D12_RESOURCE_STATES state,
                                  bool acceleration_structures) {
    const UINT s = UINT(state);
    if (buffer) {
        if ((s & D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) && !acceleration_structures)
            return "acceleration-structure state on a device without acceleration structures";
        if ((s & D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE) &&
            !(flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            return "acceleration-structure state on a buffer without UAV access";
        return nullptr;
    }
    if (s == D3D12_RESOURCE_STATE_GENERIC_READ) return nullptr;
    constexpr UINT writes = D3D12_RESOURCE_STATE_RENDER_TARGET | D3D12_RESOURCE_STATE_UNORDERED_ACCESS |
                            D3D12_RESOURCE_STATE_DEPTH_WRITE | D3D12_RESOURCE_STATE_COPY_DEST |
                            D3D12_RESOURCE_STATE_RESOLVE_DEST | D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE |
                            D3D12_RESOURCE_STATE_VIDEO_PROCESS_WRITE | D3D12_RESOURCE_STATE_VIDEO_ENCODE_WRITE;
    constexpr UINT shader_reads =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    constexpr UINT reads = D3D12_RESOURCE_STATE_DEPTH_READ | shader_reads | D3D12_RESOURCE_STATE_COPY_SOURCE |
                           D3D12_RESOURCE_STATE_RESOLVE_SOURCE | D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE |
                           D3D12_RESOURCE_STATE_VIDEO_DECODE_READ | D3D12_RESOURCE_STATE_VIDEO_PROCESS_READ |
                           D3D12_RESOURCE_STATE_VIDEO_ENCODE_READ;
    if (s & ~(writes | reads)) return "initial state of a texture (buffer-only or undefined bits)";
    if (s & writes) {
        if (s & (s - 1)) return "initial state of a texture (a write state with another state)";
        if (s == D3D12_RESOURCE_STATE_RENDER_TARGET && !(flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
            return "RENDER_TARGET state without ALLOW_RENDER_TARGET";
        if (s == D3D12_RESOURCE_STATE_UNORDERED_ACCESS && !(flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            return "UNORDERED_ACCESS state without ALLOW_UNORDERED_ACCESS";
        if (s == D3D12_RESOURCE_STATE_DEPTH_WRITE && !(flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
            return "DEPTH_WRITE state without ALLOW_DEPTH_STENCIL";
        return nullptr;
    }
    if ((s & D3D12_RESOURCE_STATE_DEPTH_READ) && !(flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        return "DEPTH_READ state without ALLOW_DEPTH_STENCIL";
    if ((s & shader_reads) && (flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE))
        return "shader-resource state with DENY_SHADER_RESOURCE";
    return nullptr;
}

const char* committed_resource_refusal(const D3D12_HEAP_PROPERTIES& heap, D3D12_HEAP_FLAGS heap_flags,
                                       const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state,
                                       const D3D12_CLEAR_VALUE* clear, bool acceleration_structures) {
    if (const char* why = heap_properties_refusal(heap)) return why;
    // The DENY flags of a committed resource's heap are the runtime's to choose; most other bits are refused too.
    constexpr UINT committed_heap_flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_ALLOW_DISPLAY |
                                          D3D12_HEAP_FLAG_HARDWARE_PROTECTED | D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT |
                                          D3D12_HEAP_FLAG_CREATE_NOT_ZEROED | D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS;
    if (UINT(heap_flags) & ~committed_heap_flags) return "heap flags of a committed resource";

    const bool buffer = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
    // 0x400 is not in this SDK's d3d12.h (10.0.26100), but the host accepts it on buffers and textures; 0x200 and
    // 0x800 it refuses. RAYTRACING_ACCELERATION_STRUCTURE is accepted on a texture too.
    constexpr UINT buffer_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS |
                                  D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE |
                                  D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE | 0x400;
    constexpr UINT texture_flags =
        buffer_flags | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
    const UINT flags = UINT(desc.Flags);
    if (flags & ~(buffer ? buffer_flags : texture_flags)) return "resource flags";
    const bool rt = flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    const bool ds = flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    const bool uav = flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    // ALLOW_SHADER_ATOMICS is for a resource shaders can write: RTX 4070 Laptop (621.24) and WARP refuse it without
    // ALLOW_UNORDERED_ACCESS, on buffers and textures alike. It changes nothing on one adapter; GetHeapProperties keeps it.
    if ((UINT(heap_flags) & D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS) && !uav)
        return "ALLOW_SHADER_ATOMICS without ALLOW_UNORDERED_ACCESS";
    // Upload heaps start in (a part of) GENERIC_READ, readback heaps in COPY_DEST; COMMON on both; no UAVs.
    if (heap.Type == D3D12_HEAP_TYPE_UPLOAD && (uav || (UINT(state) & ~UINT(D3D12_RESOURCE_STATE_GENERIC_READ))))
        return "upload heap state or UAV";
    if (heap.Type == D3D12_HEAP_TYPE_READBACK && (uav || (UINT(state) & ~UINT(D3D12_RESOURCE_STATE_COPY_DEST))))
        return "readback heap state or UAV";

    if (const char* why = initial_state_refusal(buffer, flags, state, acceleration_structures)) return why;

    if (buffer) {
        if (!desc.Width || desc.Height != 1 || desc.DepthOrArraySize != 1 || desc.MipLevels != 1 ||
            desc.Format != DXGI_FORMAT_UNKNOWN || desc.SampleDesc.Count != 1 || desc.SampleDesc.Quality != 0 ||
            desc.Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR)
            return "buffer description";
        if (desc.Alignment && desc.Alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) return "buffer alignment";
        if (clear) return "clear value on a buffer";
        if (heap_flags & D3D12_HEAP_FLAG_ALLOW_DISPLAY) return "display heap for a buffer";
        return nullptr;
    }
    if (desc.Dimension < D3D12_RESOURCE_DIMENSION_TEXTURE1D || desc.Dimension > D3D12_RESOURCE_DIMENSION_TEXTURE3D)
        return "resource dimension";
    if ((rt && ds) || (ds && uav) || ((flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) && !ds))
        return "resource flag combination";
    if (ds && !depth_stencil_family(desc.Format)) return "depth-stencil format";
    if (rt && !render_target_family(desc.Format)) return "render-target format";
    const UINT samples = desc.SampleDesc.Count;
    if (samples > 1 && !rt && !ds) return "multisampled texture that is not a render target or depth buffer";
    // Every adapter measured reports one quality level; the two standard patterns are accepted too. They are spelled
    // with the DXGI names: D3D12_STANDARD/CENTER_MULTISAMPLE_PATTERN, the same values, are only in d3d12.h from
    // DirectX-Headers 1.613 on, and older Windows SDK 10.0.26100 headers lack them.
    if (samples > 1 && desc.SampleDesc.Quality &&
        desc.SampleDesc.Quality != DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN &&
        desc.SampleDesc.Quality != DXGI_CENTER_MULTISAMPLE_QUALITY_PATTERN)
        return "sample quality";
    // A clear value is only for render targets and depth buffers, in the resource's format family.
    if (clear && (!(rt || ds) || clear->Format == DXGI_FORMAT_UNKNOWN ||
                  format_family(clear->Format) != format_family(desc.Format)))
        return "clear value";
    return nullptr;
}

// Why the host refuses this enhanced-barrier initial layout for `desc`, or null when valid (measured on Windows D3D12).
const char* barrier_layout_refusal(const D3D12_RESOURCE_DESC& desc, D3D12_BARRIER_LAYOUT layout) {
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
        return layout == D3D12_BARRIER_LAYOUT_UNDEFINED ? nullptr : "buffer barrier layout";
    const UINT flags = UINT(desc.Flags);
    switch (layout) {
    case D3D12_BARRIER_LAYOUT_RENDER_TARGET:
        return (flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ? nullptr : "RENDER_TARGET barrier layout";
    case D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS:
        return (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) ? nullptr : "UNORDERED_ACCESS barrier layout";
    case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE:
    case D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ:
        return (flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ? nullptr : "DEPTH_STENCIL barrier layout";
    case D3D12_BARRIER_LAYOUT_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_SHADER_RESOURCE:
    case D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_SHADER_RESOURCE:
        return (flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ? "SHADER_RESOURCE barrier layout" : nullptr;
    default:
        return nullptr;
    }
}

// Deferred uploads' staging buffers, unregistered and freed by reap_staging (outside the queues' locks)
std::mutex g_reap_mutex;
std::vector<std::function<void()>> g_reap;

namespace {
// Upload staging buffers kept for reuse: a vkAllocateMemory per uploaded or detiled texture cost the submitting thread
// 750 ms a frame in sp487 (with add_resource/remove_resource's lock, 245 ms more). Classes are powers of two from
// 64 KiB; past kStagingPoolBytes a returned buffer is freed instead.
std::mutex g_staging_pool_mutex;
std::map<std::uint64_t, std::vector<void*>> g_staging_free;
std::uint64_t g_staging_pooled = 0;
constexpr std::uint64_t kStagingPoolBytes = 512ull << 20;

std::uint64_t staging_class(std::uint64_t size) {
    std::uint64_t c = 64ull << 10;
    while (c < size) c <<= 1;
    return c;
}

// The classes up to kBlockClassMax are slots of 16 MiB blocks: one VkDeviceMemory a block, not one a buffer (sp522:
// ~4,400 staging allocations of 64-128 KiB, every one in every submission's buffer list)
constexpr std::uint64_t kStagingBlock = 16ull << 20, kBlockClassMax = 1ull << 20;
struct StagingBlock {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* map = nullptr;
    std::uint64_t used = 0;  // slots handed out, from the start
};
std::map<std::uint64_t, std::vector<StagingBlock>> g_staging_blocks;  // by class, under g_staging_pool_mutex
}  // namespace

std::shared_ptr<Resource::Staging> Resource::pooled_staging(DeviceState& device, std::uint64_t size) {
    const std::uint64_t cls = staging_class(size);
    Staging* st = nullptr;
    {
        std::lock_guard lock(g_staging_pool_mutex);
        auto& free = g_staging_free[cls];
        if (!free.empty()) {
            st = static_cast<Staging*>(free.back());
            free.pop_back();
            if (!st->in_block) g_staging_pooled -= cls;
        }
    }
    if (!st && cls <= kBlockClassMax) {
        std::lock_guard lock(g_staging_pool_mutex);
        auto& blocks = g_staging_blocks[cls];
        if (blocks.empty() || blocks.back().used + cls > kStagingBlock) {
            // One probe buffer of the class says what memory the block takes
            auto& vk = device.context->vk;
            VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            info.size = cls;
            info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                         (device.info.buffer_device_address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
            device.share(info);
            VkBuffer probe = VK_NULL_HANDLE;
            StagingBlock block;
            if (vk.vkCreateBuffer(device.info.device, &info, nullptr, &probe) == VK_SUCCESS) {
                VkMemoryRequirements requirements{};
                vk.vkGetBufferMemoryRequirements(device.info.device, probe, &requirements);
                vk.vkDestroyBuffer(device.info.device, probe, nullptr);
                requirements.size = kStagingBlock;
                const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::staging);
                block.memory = device.allocate(requirements, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                               0, nullptr, device.info.buffer_device_address);
                if (block.memory &&
                    vk.vkMapMemory(device.info.device, block.memory, 0, VK_WHOLE_SIZE, 0, &block.map) != VK_SUCCESS) {
                    vk.vkFreeMemory(device.info.device, block.memory, nullptr);
                    block.memory = VK_NULL_HANDLE;
                }
            }
            if (block.memory) blocks.push_back(block);
        }
        if (!blocks.empty() && blocks.back().used + cls <= kStagingBlock) {
            StagingBlock& b = blocks.back();
            auto* made = new Staging;
            if (made->create_in(device, b.memory, b.map, b.used, cls)) {
                b.used += cls;
                made->in_block = true;
                st = made;
            } else {
                delete made;
            }
        }
        if (st) {
            device.context->add_resource(st->id(), st->binding);
            st->registered = true;
        }
    }
    if (!st) {
        st = new Staging;
        if (!st->create(device, cls, false)) {
            delete st;
            return nullptr;
        }
        device.context->add_resource(st->id(), st->binding);
        st->registered = true;
    }
    // Its last owner can be the deletion queue's drain inside a queue's recording, where remove_resource would take
    // the resource lock again (sp218 hung so): back to the pool through reap_staging, outside those locks
    return std::shared_ptr<Staging>(st, [cls](Staging* done) {
        std::lock_guard lock(g_reap_mutex);
        g_reap.push_back([done, cls] {
            Resource* target = done->target;
            done->target = nullptr;
            bool kept = false;
            {
                std::lock_guard pool(g_staging_pool_mutex);
                if (done->in_block || g_staging_pooled + cls <= kStagingPoolBytes) {
                    g_staging_free[cls].push_back(done);
                    if (!done->in_block) g_staging_pooled += cls;
                    kept = true;
                }
            }
            if (!kept) delete done;
            if (target) target->Release();
        });
    });
}

Resource::~Resource() {
    if (mapped_) rt::memory::forget_title_allocation(mapped_, rt::memory::Owner::layer_mapped);
    if (image_address_) {
        std::lock_guard ids(g_image_ids_mutex);
        if (auto it = g_image_ids.find(image_address_); it != g_image_ids.end() && it->second == this) g_image_ids.erase(it);
    }
    for (ID3D12Resource* twin : twins_)
        if (twin) twin->Release();
    if (texture_account_ >= 0) {
        g_texture_bytes[texture_account_] -= texture_account_bytes_;
        --g_texture_count[texture_account_];
    }
    if (accel_) {
        device_.context->unregister_acceleration_structure(gpu_va_);
        rt::memory::forget_device_address(gpu_va_);
        if (buffer_va_ && buffer_va_ != gpu_va_) device_.context->unregister_acceleration_structure(buffer_va_);
        device_.context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::acceleration_structure, accel_);
    }
    if (image_address_) device_.forget_image(image_address_);
    device_.context->remove_resource(id());
    if (window_mirror_) device_.remove_window_mirror(va_);
    if (title_mirror_) forget_title_mirror(va_, static_cast<const std::uint8_t*>(mapped_));
    if (!title_tiles_.empty()) {  // its pool tiles go back, after the quarantine (title_tiles)
        std::lock_guard lock(device_.staging_mutex);
        for (const auto& [index, slot] : title_tiles_) device_.tile_pool.quarantine.push_back({device_.tile_pool.calls, slot});
    }
    if (in_arena_) device_.arena_release(arena_offset_, desc_.Width, DeviceState::arena_buffer);
    if (image_ && !sparse_image_)
        device_.context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::image, image_);
    if (buffer_) device_.context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::buffer, buffer_);
    if (tail_zero_) device_.context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::buffer, tail_zero_);
    if (memory_) device_.context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::device_memory, memory_);
    if (pooled_.block)  // after the image: the deletion queue runs in order
        device_.context->defer_call([device = &device_, range = pooled_] { device->pool_release(range); });
}

HRESULT Resource::create_buffer(D3D12_RESOURCE_STATES initial_state) {
    auto& vk = device_.context->vk;
    // A buffer has at least one byte, and its size must survive alignment to 64 KiB without wrapping.
    if (!desc_.Width || desc_.Width > ~UINT64(0) - D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) return E_INVALIDARG;
    const bool host = cpu_visible();
    bootytrap::ResourceBinding binding{};  // a buffer: no image
    binding.size = desc_.Width;
    if (!host && device_.arena.mapped) {
        if (!device_.arena_allocate(desc_.Width, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, arena_offset_,
                                    DeviceState::arena_buffer)) {
            log_once("GPU address arena full (raise BOOTYTRAP_ARENA_MB); buffer size in KiB:",
                     int(desc_.Width / 1024));
            return E_OUTOFMEMORY;
        }
        in_arena_ = true;
        if (starts_zeroed(Origin::committed_arena_buffer, heap_flags_))
            std::memset(device_.arena.mapped + arena_offset_, 0, std::size_t(desc_.Width));
        va_ = arena_offset_;
        binding.va = va_;
        binding.buffer = device_.arena.buffer;
        binding.buffer_offset = arena_offset_;
        // No host pointer: this is DEFAULT-heap arena memory the GPU may write, so its mapped bytes can be
        // stale. host_at() must not treat it as a CPU-written instance pointer list.
        // A default-heap AS resource is one of these ranges: a GENERIC acceleration structure covers it where
        // it sits. It is named by its real device address (heap base + offset), as instance descriptors and
        // BuildRaytracingAccelerationStructure hand that address to the driver, not a console VA.
        if (device_.info.ray_tracing &&
            initial_state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE &&
            vk.vkCreateAccelerationStructureKHR) {
            VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            asci.buffer = device_.arena.buffer;
            asci.offset = arena_offset_;
            asci.size = desc_.Width;
            asci.type = VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR;
            if (vk.vkCreateAccelerationStructureKHR(device_.info.device, &asci, nullptr, &accel_) == VK_SUCCESS) {
                gpu_va_ = device_.arena.address + va_;
                device_.context->register_acceleration_structure(gpu_va_, accel_);
                rt::memory::note_device_address(gpu_va_, desc_.Width);
            }
        }
        device_.context->add_resource(id(), binding);
        return S_OK;
    }
    const bool addressable = device_.arena.buffer != VK_NULL_HANDLE;
    const bool need_bda = device_.info.buffer_device_address || device_.info.ray_tracing;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = desc_.Width;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (device_.info.conditional_rendering) info.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
    if (addressable || need_bda) info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (device_.info.ray_tracing) {
        info.usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }
    device_.share(info);
    if (vk.vkCreateBuffer(device_.info.device, &info, nullptr, &buffer_) != VK_SUCCESS) return E_OUTOFMEMORY;
    VkMemoryRequirements requirements{};
    vk.vkGetBufferMemoryRequirements(device_.info.device, buffer_, &requirements);
    // Readback buffers prefer cached memory, which the CPU reads quickly. Upload buffers prefer VRAM the CPU
    // writes through Resizable BAR, where the GPU reads them quickly (D3D-96); without it, system memory.
    VkMemoryPropertyFlags host_preferred = 0;
    if (heap_.Type == D3D12_HEAP_TYPE_READBACK) host_preferred = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if (heap_.Type == D3D12_HEAP_TYPE_UPLOAD && device_.upload_in_vram)
        host_preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::buffer);
    memory_ = host ? device_.allocate(requirements,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                      host_preferred, &memory_flags_, addressable || need_bda)
                   : device_.allocate(requirements, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memory_flags_,
                                      addressable || need_bda);
    if (!memory_ || vk.vkBindBufferMemory(device_.info.device, buffer_, memory_, 0) != VK_SUCCESS)
        return E_OUTOFMEMORY;
    if (addressable) {
        VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        address.buffer = buffer_;
        va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &address) - device_.arena.address;
        device_.log_va(heap_.Type == D3D12_HEAP_TYPE_READBACK ? "readback buffer" : "upload buffer", va_,
                       desc_.Width);
    }
    if (host) {
        if (vk.vkMapMemory(device_.info.device, memory_, 0, VK_WHOLE_SIZE, 0, &mapped_) != VK_SUCCESS)
            return E_OUTOFMEMORY;
        rt::memory::note_title_allocation(mapped_, desc_.Width, rt::memory::Owner::layer_mapped);
        if (starts_zeroed(Origin::committed_host_buffer, heap_flags_))
            std::memset(mapped_, 0, std::size_t(desc_.Width));  // committed resources start zeroed
    }
    if (need_bda && vk.vkGetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bda.buffer = buffer_;
        buffer_va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &bda);
        gpu_va_ = buffer_va_;
    }
    if (device_.info.ray_tracing && initial_state == D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE &&
        vk.vkCreateAccelerationStructureKHR && vk.vkGetAccelerationStructureDeviceAddressKHR) {
        VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        asci.buffer = buffer_;
        asci.offset = 0;
        asci.size = desc_.Width;
        asci.type = VK_ACCELERATION_STRUCTURE_TYPE_GENERIC_KHR;
        if (vk.vkCreateAccelerationStructureKHR(device_.info.device, &asci, nullptr, &accel_) == VK_SUCCESS) {
            VkAccelerationStructureDeviceAddressInfoKHR dai{
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
            dai.accelerationStructure = accel_;
            const std::uint64_t as_va = vk.vkGetAccelerationStructureDeviceAddressKHR(device_.info.device, &dai);
            if (as_va) gpu_va_ = as_va;
            device_.context->register_acceleration_structure(gpu_va_, accel_);
            rt::memory::note_device_address(gpu_va_, desc_.Width);
            if (buffer_va_ && buffer_va_ != gpu_va_)
                device_.context->register_acceleration_structure(buffer_va_, accel_);
        }
    }
    binding.buffer = buffer_;
    binding.size = desc_.Width;
    binding.host = cpu_writable() ? static_cast<const std::uint8_t*>(mapped_) : nullptr;
    binding.host_readable = (heap_.Type == D3D12_HEAP_TYPE_READBACK ||
                             (heap_.Type == D3D12_HEAP_TYPE_CUSTOM &&
                              heap_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK));
    binding.va = va_;
    device_.context->add_resource(id(), binding);
    // Committed resources start zeroed unless the heap says otherwise; the host cannot reach device-local memory,
    // so the next submission fills it (D3D-71).
    if (!host && starts_zeroed(Origin::committed_device_buffer, heap_flags_))
        device_.context->zero_on_next_submit(id(), buffer_);
    return S_OK;
}

HRESULT Resource::create_host_buffer(void* address) {
    auto& vk = device_.context->vk;
    const VkDeviceSize alignment = device_.info.host_pointer_alignment;
    if (!device_.get_host_pointer_properties || !alignment) return E_NOTIMPL;
    const auto start = reinterpret_cast<std::uintptr_t>(address);
    if (!address || !desc_.Width || desc_.Width > UINT64_MAX - 2 * alignment) return E_INVALIDARG;
    // The console title places small buffers anywhere inside its pages (a 16-byte UAV at an address ending in
    // 0xfc0, measured on the retail executable): the import covers the aligned pages around the buffer, and the
    // buffer is bound at its offset in them when the driver's buffer alignment allows it.
    const std::uintptr_t base = start & ~static_cast<std::uintptr_t>(alignment - 1);
    const VkDeviceSize offset = start - base;
    void* const import_address = reinterpret_cast<void*>(base);
    const VkDeviceSize bytes = (offset + desc_.Width + alignment - 1) & ~(alignment - 1);
    const bool need_bda = device_.info.buffer_device_address || device_.arena.buffer != VK_NULL_HANDLE;
    VkExternalMemoryBufferCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &external};
    info.size = desc_.Width;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (device_.info.conditional_rendering) info.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
    if (need_bda) info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    device_.share(info);
    if (vk.vkCreateBuffer(device_.info.device, &info, nullptr, &buffer_) != VK_SUCCESS) return E_OUTOFMEMORY;
    VkMemoryRequirements requirements{};
    vk.vkGetBufferMemoryRequirements(device_.info.device, buffer_, &requirements);
    VkMemoryHostPointerPropertiesEXT host{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    if (offset % (requirements.alignment ? requirements.alignment : 1)) return E_NOTIMPL;
    if (device_.get_host_pointer_properties(device_.info.device,
                                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, import_address,
                                            &host) != VK_SUCCESS)
        return E_INVALIDARG;
    const std::uint32_t types = host.memoryTypeBits & requirements.memoryTypeBits;
    if (!types || bytes < offset + requirements.size) return E_NOTIMPL;
    VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    import.pHostPointer = import_address;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    // Host-visible and coherent first, as the caller's pages are; then any type both the import and the
    // buffer take.
    for (const VkMemoryPropertyFlags want :
         {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
          VkMemoryPropertyFlags(0)}) {
        for (std::uint32_t i = 0; i < device_.memory.memoryTypeCount && !memory_; ++i) {
            if (!(types & (1u << i)) || (device_.memory.memoryTypes[i].propertyFlags & want) != want) continue;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                          need_bda ? static_cast<const void*>(&flags) : &import};
            allocate.allocationSize = bytes;
            allocate.memoryTypeIndex = i;
            const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::host_import);
            if (vk.vkAllocateMemory(device_.info.device, &allocate, nullptr, &memory_) == VK_SUCCESS)
                memory_flags_ = device_.memory.memoryTypes[i].propertyFlags;
            else
                memory_ = VK_NULL_HANDLE;
        }
        if (memory_) break;
    }
    if (!memory_) return E_OUTOFMEMORY;
    if (vk.vkBindBufferMemory(device_.info.device, buffer_, memory_, offset) != VK_SUCCESS) return E_OUTOFMEMORY;
    bootytrap::write_tracker::exclude(import_address, std::size_t(bytes));  // the GPU now has these pages
    mapped_ = address;
    va_ = start;
    if (need_bda && vk.vkGetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bda.buffer = buffer_;
        buffer_va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &bda);
        gpu_va_ = buffer_va_;
    }
    device_.log_va("title-placed buffer", va_, desc_.Width);
    bootytrap::ResourceBinding binding{};
    binding.buffer = buffer_;
    binding.size = desc_.Width;
    binding.host = static_cast<const std::uint8_t*>(address);
    binding.host_readable = true;
    binding.va = va_;
    device_.context->add_resource(id(), binding);
    return S_OK;
}

HRESULT Resource::create_mirror_buffer(void* address) {
    auto& vk = device_.context->vk;
    const auto start = reinterpret_cast<std::uintptr_t>(address);
    if (!address || !desc_.Width) return E_INVALIDARG;
    // In the arena at the title's own VA when it reaches that far (BOOTYTRAP_ARENA_MB): shaders address memory as
    // heap base + VA, so only there do their loads find the mirrored bytes.
    if (device_.arena.mapped && device_.arena_reserve(start, desc_.Width)) {
        // Slab memory: the window binds the title's pages there, so the title's bytes are the buffer's
        const bool slab = rt::d3d12_xs::title_slab_backed(start, desc_.Width);
        mapped_ = slab ? address : device_.arena.mapped + start;
        if (!slab) rt::memory::note_title_allocation(mapped_, desc_.Width, rt::memory::Owner::layer_mapped);
        va_ = start;
        bootytrap::ResourceBinding binding{};
        binding.size = desc_.Width;
        binding.va = va_;
        binding.buffer = device_.arena.buffer;
        binding.buffer_offset = start;
        binding.host = static_cast<const std::uint8_t*>(mapped_);
        binding.host_readable = true;
        device_.log_va("title-placed buffer (mirrored in the arena)", va_, desc_.Width);
        device_.context->add_resource(id(), binding);
        title_mirror_ = true;
        register_title_mirror(start, desc_.Width, static_cast<const std::uint8_t*>(address),
                              static_cast<std::uint8_t*>(mapped_));
        return S_OK;
    }
    // In the window at the title's own VA (docs/sparse_gpu_va.md section 6): no memory of its own, the pages a
    // submission references are copied in and bound then (sp45: 33 of 1,036 MiB of mirrors were ever referenced).
    if (device_.window_mirror_fits(start, desc_.Width)) {
        va_ = start;
        window_mirror_ = true;
        mapped_ = address;  // Map() hands out the title's own bytes
        bootytrap::ResourceBinding binding{};
        binding.size = desc_.Width;
        binding.va = va_;
        binding.buffer = device_.window.buffers[start / DeviceState::Window::kBuffer];
        binding.buffer_offset = start % DeviceState::Window::kBuffer;
        binding.host = static_cast<const std::uint8_t*>(address);  // the title's bytes are the content
        binding.host_readable = true;
        device_.log_va("title-placed buffer (a window range)", va_, desc_.Width);
        device_.context->add_resource(id(), binding);
        device_.add_window_mirror(start, desc_.Width);
        return S_OK;
    }
    // Slab memory the window cannot hold in one of its buffers (sp505: an 11 MiB buffer across a window buffer's end,
    // copied 4 MiB at a time from a VRAM slab at ~20 MB/s): a sparse buffer of its own over the same slab pages
    if (rt::d3d12_xs::title_slab_backed(start, desc_.Width) && vk.vkQueueBindSparse) {
        constexpr VkDeviceSize kPage = DeviceState::Window::kPage;
        const VkDeviceSize first = start & ~(kPage - 1), lead = start - first;
        const VkDeviceSize pages = (lead + desc_.Width + kPage - 1) / kPage;
        std::vector<VkSparseMemoryBind> binds;
        bool all = true;
        for (VkDeviceSize i = 0; i < pages && all; ++i) {
            std::uint64_t memory = 0, offset = 0;
            all = rt::d3d12_xs::title_slab_page(first + i * kPage, memory, offset);
            const auto m = reinterpret_cast<VkDeviceMemory>(memory);
            if (!all) break;
            if (!binds.empty() && binds.back().memory == m && binds.back().memoryOffset + binds.back().size == offset) {
                binds.back().size += kPage;
                continue;
            }
            binds.push_back({i * kPage, kPage, m, offset, 0});
        }
        VkBufferCreateInfo sparse = device_.sparse_buffer_info(pages * kPage);
        if (all && vk.vkCreateBuffer(device_.info.device, &sparse, nullptr, &buffer_) == VK_SUCCESS) {
            {
                std::lock_guard lock(device_.window.image_binds_mutex);
                device_.window.buffer_binds.push_back({buffer_, std::move(binds)});
            }
            mapped_ = address;
            va_ = start;
            if (vk.vkGetBufferDeviceAddress) {
                VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
                bda.buffer = buffer_;
                buffer_va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &bda) + lead;
                gpu_va_ = buffer_va_;
            }
            device_.log_va("title-placed buffer (slab pages, its own sparse buffer)", va_, desc_.Width);
            bootytrap::ResourceBinding binding{};
            binding.buffer = buffer_;
            binding.buffer_offset = lead;
            binding.size = desc_.Width;
            binding.host = static_cast<const std::uint8_t*>(address);
            binding.host_readable = true;
            binding.va = va_;
            device_.context->add_resource(id(), binding);
            BT_INFO_FIRST(16, "d3d12", "title-placed buffer 0x%llx + 0x%llx on slab pages across a window buffer: its "
                          "own sparse buffer over them, %llu pages\n", (unsigned long long)start,
                          (unsigned long long)desc_.Width, (unsigned long long)pages);
            return S_OK;
        }
        buffer_ = VK_NULL_HANDLE;
    }
    const bool need_bda = device_.info.buffer_device_address || device_.arena.buffer != VK_NULL_HANDLE;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = desc_.Width;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    if (device_.info.conditional_rendering) info.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
    if (need_bda) info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    device_.share(info);
    if (vk.vkCreateBuffer(device_.info.device, &info, nullptr, &buffer_) != VK_SUCCESS) return E_OUTOFMEMORY;
    VkMemoryRequirements requirements{};
    vk.vkGetBufferMemoryRequirements(device_.info.device, buffer_, &requirements);
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    constexpr VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (const VkMemoryPropertyFlags want : {host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host}) {
        for (std::uint32_t i = 0; i < device_.memory.memoryTypeCount && !memory_; ++i) {
            if (!(requirements.memoryTypeBits & (1u << i)) ||
                (device_.memory.memoryTypes[i].propertyFlags & want) != want)
                continue;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, need_bda ? &flags : nullptr};
            allocate.allocationSize = requirements.size;
            allocate.memoryTypeIndex = i;
            const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::mirror);
            if (vk.vkAllocateMemory(device_.info.device, &allocate, nullptr, &memory_) == VK_SUCCESS)
                memory_flags_ = device_.memory.memoryTypes[i].propertyFlags;
            else
                memory_ = VK_NULL_HANDLE;
        }
        if (memory_) break;
    }
    if (!memory_) return E_OUTOFMEMORY;
    if (vk.vkBindBufferMemory(device_.info.device, buffer_, memory_, 0) != VK_SUCCESS) return E_OUTOFMEMORY;
    void* mirror = nullptr;
    if (vk.vkMapMemory(device_.info.device, memory_, 0, VK_WHOLE_SIZE, 0, &mirror) != VK_SUCCESS) return E_OUTOFMEMORY;
    mapped_ = mirror;
    rt::memory::note_title_allocation(mapped_, desc_.Width, rt::memory::Owner::layer_mapped);
    va_ = start;
    if (need_bda && vk.vkGetBufferDeviceAddress) {
        VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bda.buffer = buffer_;
        buffer_va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &bda);
        gpu_va_ = buffer_va_;
    }
    device_.log_va("title-placed buffer (mirrored)", va_, desc_.Width);
    bootytrap::ResourceBinding binding{};
    binding.buffer = buffer_;
    binding.size = desc_.Width;
    binding.host = static_cast<const std::uint8_t*>(mirror);
    binding.host_readable = true;
    binding.va = va_;
    device_.context->add_resource(id(), binding);
    title_mirror_ = true;
    register_title_mirror(start, desc_.Width, static_cast<const std::uint8_t*>(address),
                          static_cast<std::uint8_t*>(mirror));
    return S_OK;
}

HRESULT Resource::create_sparse_buffer() {
    constexpr std::uint64_t tile_bytes = bootytrap::tile_size_in_bytes;
    if (!desc_.Width || desc_.Width > UINT64_MAX - tile_bytes ||
        desc_.SampleDesc.Count != 1 || desc_.SampleDesc.Quality != 0) return E_INVALIDARG;
    auto& vk = device_.context->vk;
    auto sparse = std::make_shared<bootytrap::SparseResource>(device_.info.device, vk);
    sparse->tile_count = (desc_.Width + tile_bytes - 1) / tile_bytes;
    const auto info = device_.sparse_buffer_info(sparse->tile_count * tile_bytes);
    if (vk.vkCreateBuffer(device_.info.device, &info, nullptr, &sparse->buffer) != VK_SUCCESS)
        return E_OUTOFMEMORY;
    VkMemoryRequirements requirements{};
    vk.vkGetBufferMemoryRequirements(device_.info.device, sparse->buffer, &requirements);
    sparse->memory_types = requirements.memoryTypeBits;
    if (tile_bytes % requirements.alignment ||
        !(sparse->memory_types & device_.sparse_buffer_memory_types)) return E_NOTIMPL;
    VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    address.buffer = sparse->buffer;
    va_ = vk.vkGetBufferDeviceAddress(device_.info.device, &address) - device_.arena.address;
    bootytrap::ResourceBinding binding{};
    binding.buffer = sparse->buffer;
    binding.size = desc_.Width;
    binding.va = va_;
    binding.sparse_buffer = true;
    device_.context->add_sparse_resource(id(), binding, std::move(sparse));
    return S_OK;
}

HRESULT Resource::create_sparse_image(const bootytrap::ResourceTiling& tiling) {
    auto& vk = device_.context->vk;
    const auto format = device_.texture_format(desc_);
    TextureCreateInfo create(desc_, format, false);
    create.info.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
    HRESULT support = device_.check_image_support(create.info);
    if (FAILED(support)) return support == E_INVALIDARG ? E_NOTIMPL : support;
    device_.share(create.info);
    auto sparse = std::make_shared<bootytrap::SparseResource>(device_.info.device, vk);
    const auto result = vk.vkCreateImage(device_.info.device, &create.info, nullptr, &sparse->image);
    if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) return E_NOTIMPL;
    if (result != VK_SUCCESS) return E_OUTOFMEMORY;

    VkMemoryRequirements requirements{};
    vk.vkGetImageMemoryRequirements(device_.info.device, sparse->image, &requirements);
    if (requirements.alignment != bootytrap::tile_size_in_bytes ||
        bootytrap::memory_type_order(device_.memory, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   0, bootytrap::tile_size_in_bytes).empty())
        return E_NOTIMPL;
    std::uint32_t count = 0;
    vk.vkGetImageSparseMemoryRequirements(device_.info.device, sparse->image, &count, nullptr);
    if (count != 1) return E_NOTIMPL;  // exactly one color aspect, with no separately bound metadata
    VkSparseImageMemoryRequirements image_requirements{};
    vk.vkGetImageSparseMemoryRequirements(device_.info.device, sparse->image, &count, &image_requirements);
    const auto shape = tiling.shape;
    const auto& properties = image_requirements.formatProperties;
    const auto granularity = properties.imageGranularity;
    const bool tail = tiling.packed_mips != 0;
    if (properties.aspectMask != VK_IMAGE_ASPECT_COLOR_BIT || granularity.width != shape.width ||
        granularity.height != shape.height || granularity.depth != 1)
        return E_NOTIMPL;
    if (tail ? image_requirements.imageMipTailFirstLod != tiling.standard_mips ||
                   image_requirements.imageMipTailSize != VkDeviceSize(tiling.packed_tiles) * bootytrap::tile_size_in_bytes
             : image_requirements.imageMipTailFirstLod < create.info.mipLevels && image_requirements.imageMipTailSize) {
        BT_INFO_FIRST(8, "d3d12", "sparse image %llux%u format %d mips %u: the driver's mip tail (from mip %u, "
                      "%llu bytes) is not the packed tail (from mip %u, %u tiles); a full image instead\n",
                      (unsigned long long)desc_.Width, desc_.Height, int(desc_.Format),
                      unsigned(create.info.mipLevels), image_requirements.imageMipTailFirstLod,
                      (unsigned long long)image_requirements.imageMipTailSize, tiling.standard_mips,
                      tiling.packed_tiles);
        return E_NOTIMPL;
    }

    sparse->image_extent = {create.info.extent.width, create.info.extent.height};
    sparse->tile_count = tiling.total_tiles;
    sparse->tiling = tiling;
    sparse->tail_offset = image_requirements.imageMipTailOffset;
    sparse->memory_types = requirements.memoryTypeBits;
    sparse_memory_types_ = requirements.memoryTypeBits;
    image_ = sparse->image;
    sparse_image_ = true;
    format_ = format.format;
    aspects_ = format.aspects;
    image_address_ = device_.next_image_address.fetch_add(256);
    // DEBUG (BOOTYTRAP_LOG_TITLE_TARGETS): every image's T# address with its description, to name a T# in a dump
    if (static const bool log_images = sw::get(sw::LOG_TITLE_TARGETS); log_images)
        BT_INFO("title targets", "image 0x%llx: %llux%u x%u mips %u format %d flags 0x%x\n",
                (unsigned long long)image_address_, (unsigned long long)desc_.Width, desc_.Height,
                unsigned(desc_.DepthOrArraySize), unsigned(desc_.MipLevels), int(desc_.Format), unsigned(desc_.Flags));
    {
        std::lock_guard ids(g_image_ids_mutex);
        g_image_ids[image_address_] = this;
    }
    binding_.image = image_;
    binding_.format = format_;
    binding_.aspects = aspects_;
    binding_.depth_twin = creating_depth_twin;
    if (lists_srgb_twin(desc_, format_)) binding_.unorm_twin = srgb_storage_format(format_);
    binding_.width = sparse->image_extent.width;
    binding_.height = sparse->image_extent.height;
    binding_.mip_levels = create.info.mipLevels;
    binding_.array_layers = 1;
    // An unbound tile reads as zero. Keep the layout stable once the image can share memory with an alias.
    binding_.not_zeroed = !starts_zeroed(Origin::reserved_image, heap_flags_);
    binding_.simultaneous_access = true;
    binding_.sampled_in_general = true;
    device_.context->add_sparse_resource(id(), binding_, std::move(sparse));
    return S_OK;
}

// patches/mesa/0001's structures: the image in a given Gfx9+ swizzle mode, and bound at a buffer's address + offset
namespace {
struct InPlaceSwizzle {
    VkStructureType sType;
    const void* pNext;
    std::uint32_t swizzle_mode;
};
struct InPlaceBind {
    VkStructureType sType;
    const void* pNext;
    VkBuffer buffer;
    VkDeviceSize offset;
};
constexpr auto kInPlaceSwizzleType = static_cast<VkStructureType>(0x42545402);
constexpr auto kInPlaceBindType = static_cast<VkStructureType>(0x42545403);
constexpr VkDeviceSize kInPlaceMemoryBytes = 0x10000;
}  // namespace

HRESULT Resource::create_in_place_image(std::uint32_t swizzle, std::uint64_t va, std::uint64_t linear_pitch,
                                        std::uint64_t console_size) {
    auto& vk = device_.context->vk;
    const Format format = device_.texture_format(desc_);
    // Bytes the title wrote that the image reads as they are: no emulated format and no depth
    if (!format.format || format.aspects != VK_IMAGE_ASPECT_COLOR_BIT || format.rgb96 || format.d24_as_float ||
        format.r9g9b9e5_as_r32_uint)
        return E_NOTIMPL;
    const auto& window = device_.window;
    const std::uint64_t buffer = va / DeviceState::Window::kBuffer, offset = va % DeviceState::Window::kBuffer;
    if (buffer >= window.buffers.size()) return E_NOTIMPL;
    const bool volume = desc_.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    TextureCreateInfo create(desc_, format, false);
    VkImageCreateInfo& info = create.info;
    info.usage &= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    InPlaceSwizzle forced{kInPlaceSwizzleType, info.pNext, swizzle};
    // Swizzle mode 0, linear: a linear-tiling image (one mip, one layer), its row pitch checked against the console's
    // below; Vulkan has its own linear tiling, so no forced mode
    const bool linear = swizzle == 0;
    if (linear) {
        if (!linear_pitch || volume || info.mipLevels != 1 || info.arrayLayers != 1) return E_NOTIMPL;
        info.tiling = VK_IMAGE_TILING_LINEAR;
        info.usage &= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        info.flags &= ~VkImageCreateFlags(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        info.pNext = nullptr;  // no format list either: linear images take one format
    } else {
        info.pNext = &forced;
    }
    if (FAILED(device_.check_image_support(info))) return E_NOTIMPL;
    {
        std::lock_guard lock(device_.staging_mutex);
        if (!device_.in_place_memory) {
            VkMemoryRequirements any{kInPlaceMemoryBytes, 1, ~0u};
            device_.in_place_memory = device_.allocate(any, 0, 0, nullptr, false, nullptr);
        }
    }
    if (!device_.in_place_memory) return E_NOTIMPL;
    VkImage image = VK_NULL_HANDLE;
    if (vk.vkCreateImage(device_.info.device, &info, nullptr, &image) != VK_SUCCESS) return E_NOTIMPL;
    VkMemoryRequirements requirements{};
    vk.vkGetImageMemoryRequirements(device_.info.device, image, &requirements);
    if (linear) {
        const VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
        VkSubresourceLayout layout{};
        vk.vkGetImageSubresourceLayout(device_.info.device, image, &sub, &layout);
        if (layout.offset != 0 || layout.rowPitch != linear_pitch) {
            BT_INFO_FIRST(16, "d3d12", "linear title texture %llux%u format %d not in place: driver row pitch %llu, "
                          "console %llu\n", (unsigned long long)desc_.Width, desc_.Height, int(format.format),
                          (unsigned long long)layout.rowPitch, (unsigned long long)linear_pitch);
            vk.vkDestroyImage(device_.info.device, image, nullptr);
            return E_NOTIMPL;
        }
    }
    // A tiled image whose size differs from the console's lays its mips out differently (sp584: dark 8 px blocks in
    // the albedo of skin and walls): the copy path detiles it with the console's own layout instead
    static const bool size_check = sw::get(sw::TEXTURES_IN_PLACE_SIZE_CHECK);
    const auto aligned = [&](std::uint64_t n) {
        const std::uint64_t a = requirements.alignment ? requirements.alignment : 1;
        return (n + a - 1) / a * a;
    };
    if (size_check && !linear && console_size && aligned(requirements.size) != aligned(console_size)) {
        static std::atomic<std::uint32_t> refused{0};
        const std::uint32_t n = refused.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n & (n - 1)) == 0)
            BT_INFO("d3d12", "in-place title texture %llux%ux%u format %d mips %u swizzle %u refused: driver size %llu, "
                    "console %llu (%u so far)\n", (unsigned long long)desc_.Width, desc_.Height,
                    unsigned(desc_.DepthOrArraySize), int(format.format), unsigned(desc_.MipLevels), swizzle,
                    (unsigned long long)requirements.size, (unsigned long long)console_size, n);
        vk.vkDestroyImage(device_.info.device, image, nullptr);
        return E_NOTIMPL;
    }
    // Past the end of the stand-in memory: a driver that ignores InPlaceBind refuses the bind
    InPlaceBind at{kInPlaceBindType, nullptr, window.buffers[std::size_t(buffer)], offset};
    VkBindImageMemoryInfo bind{VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO, &at};
    bind.image = image;
    bind.memory = device_.in_place_memory;
    bind.memoryOffset = kInPlaceMemoryBytes;
    if (offset % requirements.alignment || offset + requirements.size > DeviceState::Window::kBuffer ||
        vk.vkBindImageMemory2(device_.info.device, 1, &bind) != VK_SUCCESS) {
        static std::atomic<bool> told{false};
        if (offset % requirements.alignment == 0 && offset + requirements.size <= DeviceState::Window::kBuffer &&
            !told.exchange(true))
            BT_WARN("d3d12", "in-place title textures refused by the driver: it needs patches/mesa/0001 and, under "
                    "Wine, patches/wine/0004 (copies instead)\n");
        vk.vkDestroyImage(device_.info.device, image, nullptr);
        return E_NOTIMPL;
    }
    image_ = image;
    format_ = format.format;
    aspects_ = format.aspects;
    image_address_ = device_.next_image_address.fetch_add(256);
    {
        std::lock_guard ids(g_image_ids_mutex);
        g_image_ids[image_address_] = this;
    }
    bootytrap::ResourceBinding binding{};
    binding.image = image_;
    binding.typeless = format.typeless;
    if (lists_srgb_twin(desc_, format.format)) binding.unorm_twin = srgb_storage_format(format.format);
    binding.format = format.format;
    binding.aspects = format.aspects;
    binding.width = info.extent.width;
    binding.height = info.extent.height;
    binding.mip_levels = info.mipLevels;
    binding.array_layers = info.arrayLayers;
    binding.depth = volume ? info.extent.depth : 1;
    binding.volume = volume;
    binding.samples = 1;
    binding.sampled = (info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
    // The title's bytes: a first use must not clear them, and the layer never writes them
    binding.not_zeroed = true;
    binding.simultaneous_access = true;
    binding.sampled_in_general = device_.bindless != nullptr;
    binding_ = binding;
    device_.context->add_resource(id(), binding, VK_IMAGE_LAYOUT_UNDEFINED);
    return S_OK;
}

HRESULT Resource::create_placed_buffer() {
    if (!device_.arena.mapped) return E_OUTOFMEMORY;
    if (cpu_visible()) {
        mapped_ = device_.arena.mapped + va_;
        rt::memory::note_title_allocation(mapped_, desc_.Width, rt::memory::Owner::layer_mapped);
    }
    if (starts_zeroed(Origin::placed_buffer, heap_flags_))
        std::memset(device_.arena.mapped + va_, 0, std::size_t(desc_.Width));  // a fresh place reads as zeroed
    bootytrap::ResourceBinding binding{};
    binding.size = desc_.Width;
    binding.buffer = device_.arena.buffer;
    binding.buffer_offset = va_;
    binding.va = va_;
    binding.host = cpu_writable() ? device_.arena.mapped + va_ : nullptr;
    binding.host_readable = (heap_.Type == D3D12_HEAP_TYPE_READBACK ||
                             (heap_.Type == D3D12_HEAP_TYPE_CUSTOM &&
                              heap_.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK));
    device_.context->add_resource(id(), binding);
    return S_OK;
}

HRESULT Resource::create_texture(const Format& format, const std::vector<VkFormat>& castable) {
    auto& vk = device_.context->vk;
    shared_target_va_ = t_shared_target_va;
    const bool volume = desc_.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const UINT depth = volume ? desc_.DepthOrArraySize : 1;
    const bool one_d = desc_.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    if (desc_.MipLevels == 0) desc_.MipLevels = full_mips(desc_.Width, desc_.Height, depth);
    TextureCreateInfo create(desc_, format, device_.color_attachment_usable(format.format));
    VkImageCreateInfo& info = create.info;
    if (!castable.empty()) {
        // D3D12 always allows a view in the resource's own format, whether or not the castable list names
        // it. Vulkan requires every view format to be in the image's format list, so add it when missing.
        view_formats_ = castable;
        if (std::find(view_formats_.begin(), view_formats_.end(), format.format) == view_formats_.end())
            view_formats_.push_back(format.format);
        if (format.r9g9b9e5_as_r32_uint || lists_e5_views(desc_)) {
            // The R9G9B9E5 emulation needs its E5B9G9R9 views whatever the list names (TextureCreateInfo).
            for (VkFormat pair : {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32})
                if (std::find(view_formats_.begin(), view_formats_.end(), pair) == view_formats_.end())
                    view_formats_.push_back(pair);
        }
        const VkFormat twin = srgb_storage_format(format.format);
        if (lists_srgb_twin(desc_, format.format) &&
            std::find(view_formats_.begin(), view_formats_.end(), twin) == view_formats_.end())
            view_formats_.push_back(twin);
        info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        create.format_list.viewFormatCount = std::uint32_t(view_formats_.size());
        create.format_list.pViewFormats = view_formats_.data();
        // TextureCreateInfo may have chained the list already; it replaces that list's formats
        if (info.pNext != &create.format_list) {
            create.format_list.pNext = info.pNext;
            info.pNext = &create.format_list;
        }
    }
    const std::uint32_t samples = info.samples;
    // Textures the CPU reads and writes (WriteToSubresource/ReadFromSubresource) copy on the host when they can.
    // (A D24 texture stored as D32 goes through the staged copy: the host copy would not convert. Nor would it
    // repack a 96-bit texture's 12-byte texels.)
    host_transfer_ = cpu_visible() && samples == 1 && !format.d24_as_float && !format.rgb96 &&
                     device_.host_transfer_format(format.format);
    rgb96_ = format.rgb96;
    if (host_transfer_) info.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
    // A shared render target (shared_target_va_): sparse binding only, not residency, so RADV keeps its usual
    // layout, DCC and HTILE (measured: residency images get 64KB_D_T and no DCC; export info drops both)
    if (shared_target_va_) {
        info.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
        if (FAILED(device_.check_image_support(info))) {
            info.flags &= ~(VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT);
            shared_target_va_ = 0;
        }
    }
    HRESULT support = device_.check_image_support(info);
    if (support == E_INVALIDARG && host_transfer_) {
        host_transfer_ = false;  // staging copies do not require host-transfer usage
        info.usage &= ~VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT;
        support = device_.check_image_support(info);
    }
    if (FAILED(support)) return support;
    device_.share(info);
    auto* const backing_trace = texture_backing_trace();
    std::array<VkDeviceSize, 3> shared_bytes{};  // VRAM, GTT, unresolved
    std::uint32_t dedicated_type = UINT32_MAX;
    // Destroy the image before freeing its backing if creation fails.
    bootytrap::UniqueVkDeviceHandle<VkDeviceMemory> memory;
    bootytrap::UniqueVkDeviceHandle<VkImage> texture;
    const auto create_image = [&] {
        VkImage image = VK_NULL_HANDLE;
        const VkResult result = vk.vkCreateImage(device_.info.device, &info, nullptr, &image);
        if (result == VK_SUCCESS)
            texture = {device_.info.device, vk.vkDestroyImage, image};
        return result;
    };
    VkResult created = create_image();
    if (created != VK_SUCCESS && shared_target_va_) {
        BT_INFO_FIRST(16, "d3d12", "shared render target at 0x%llx not shared: vkCreateImage with sparse binding "
                      "gave %d\n", (unsigned long long)shared_target_va_, int(created));
        shared_target_va_ = 0;
        info.flags &= ~(VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT);
        created = create_image();
    }
    if (created != VK_SUCCESS) {
        if (created == VK_ERROR_OUT_OF_HOST_MEMORY || created == VK_ERROR_OUT_OF_DEVICE_MEMORY)
            return E_OUTOFMEMORY;
        if (!view_formats_.empty()) {
            log_once("castable format list refused by Vulkan; count", int(view_formats_.size()));
            return E_INVALIDARG;
        }
        return E_OUTOFMEMORY;
    }
    VkMemoryRequirements requirements{};
    vk.vkGetImageMemoryRequirements(device_.info.device, texture.get(), &requirements);
    const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::texture);
    if (shared_target_va_ && !bind_shared_target(texture.get(), requirements, backing_trace ? &shared_bytes : nullptr, dedicated_type)) {
        // Not shareable after all: a plain image with memory of its own, as before
        texture.reset();
        shared_target_va_ = 0;
        info.flags &= ~(VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_ALIASED_BIT);
        if (create_image() != VK_SUCCESS) return E_OUTOFMEMORY;
        vk.vkGetImageMemoryRequirements(device_.info.device, texture.get(), &requirements);
    }
    if (!shared_target_va_) {
        if (device_.pool_allocate(requirements, pooled_, &memory_flags_)) {
            if (vk.vkBindImageMemory(device_.info.device, texture.get(), pooled_.block->memory, pooled_.offset) != VK_SUCCESS) {
                texture.reset();
                device_.pool_release(pooled_);
                pooled_ = {};
                return E_OUTOFMEMORY;
            }
        } else {
            memory = {device_.info.device, vk.vkFreeMemory,
                      device_.allocate(requirements, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memory_flags_,
                                       false, &dedicated_type)};
            if (!memory || vk.vkBindImageMemory(device_.info.device, texture.get(), memory.get(), 0) != VK_SUCCESS)
                return E_OUTOFMEMORY;
            memory_ = memory.release();
        }
    }
    image_ = texture.release();  // subsequent failure or release follows Resource retirement
    {
        constexpr auto gpu_written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                     D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        texture_account_ = shared_target_va_ ? 4 : (t_placed_at_title ? 0 : 2) + ((desc_.Flags & gpu_written) ? 0 : 1);
        texture_account_bytes_ = shared_target_va_ ? shared_own_bytes_ : requirements.size;
        g_texture_bytes[texture_account_] += texture_account_bytes_;
        ++g_texture_count[texture_account_];
    }

    bootytrap::ResourceBinding binding{};
    binding.image = image_;
    binding.typeless = format.typeless && format.aspects == VK_IMAGE_ASPECT_COLOR_BIT;  // views name their format
    binding.castable_view_formats = !view_formats_.empty();  // a castable list made the image mutable
    if (lists_srgb_twin(desc_, format.format)) binding.unorm_twin = srgb_storage_format(format.format);
    binding.depth_twin = creating_depth_twin;
    binding.rgb96 = format.rgb96;
    binding.depth24_as_float = format.d24_as_float;
    binding.depth24 = format.d24;
    binding.format = format.format;
    binding.aspects = format.aspects;
    binding.width = std::uint32_t(desc_.Width);
    binding.height = one_d ? 1u : desc_.Height;
    binding.mip_levels = desc_.MipLevels;
    binding.array_layers = info.arrayLayers;
    binding.depth = depth;
    binding.volume = volume;
    binding.line = one_d;
    binding.samples = samples;
    binding.color_attachment = (info.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) != 0;
    binding.sampled = (info.usage & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
    binding.simultaneous_access = (desc_.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS) != 0;
    // A shared render target's first use does not zero its pages: other resources' contents live there, as on
    // the console, where a placed resource is not cleared either
    binding.not_zeroed = shared_target_va_ != 0
                             ? !starts_zeroed(Origin::shared_target, heap_flags_, shared_target_zero())
                             : !starts_zeroed(Origin::texture, heap_flags_);
    // With the bindless set, a view's descriptor has one layout for as long as it lives (bind_image).
    binding.sampled_in_general = device_.bindless != nullptr;
    format_ = format.format;
    r9g9b9e5_as_r32_uint_ = format.r9g9b9e5_as_r32_uint;
    aspects_ = format.aspects;
    image_address_ = device_.next_image_address.fetch_add(256);
    // DEBUG (BOOTYTRAP_LOG_TITLE_TARGETS): every image's T# address with its description, to name a T# in a dump
    if (static const bool log_images = sw::get(sw::LOG_TITLE_TARGETS); log_images)
        BT_INFO("title targets", "image 0x%llx: %llux%u x%u mips %u format %d flags 0x%x\n",
                (unsigned long long)image_address_, (unsigned long long)desc_.Width, desc_.Height,
                unsigned(desc_.DepthOrArraySize), unsigned(desc_.MipLevels), int(desc_.Format), unsigned(desc_.Flags));
    {
        std::lock_guard ids(g_image_ids_mutex);
        g_image_ids[image_address_] = this;
    }
    binding_ = binding;
    // DEBUG (BOOTYTRAP_LOG_NAN_SEEDS): a 3D float texture's starting memory, for the NaN loop of never-written texels
    // (sp449: the light probes' 32x16x64 R16_FLOAT volume); title memory starts zeroed on the console
    if (static const bool log_seeds = sw::get(sw::LOG_NAN_SEEDS);
        log_seeds && desc_.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D &&
        (desc_.Format == DXGI_FORMAT_R16_FLOAT || desc_.Format == DXGI_FORMAT_R16G16B16A16_FLOAT ||
         desc_.Format == DXGI_FORMAT_R32_FLOAT || desc_.Format == DXGI_FORMAT_R16G16_FLOAT)) {
        const bool halves = desc_.Format != DXGI_FORMAT_R32_FLOAT;
        const std::uint64_t texels = desc_.Width * desc_.Height * desc_.DepthOrArraySize;
        const std::uint64_t bytes = std::min<std::uint64_t>(
            texels * (desc_.Format == DXGI_FORMAT_R16G16B16A16_FLOAT ? 8 : halves && desc_.Format != DXGI_FORMAT_R16_FLOAT ? 4 : halves ? 2 : 4),
            16ull << 20);
        std::uint64_t nonfinite = 0, nonzero = 0, values = 0;
        const bool readable = shared_target_va_ && rt::memory::readable(shared_target_va_, bytes);
        if (readable) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(shared_target_va_);
            for (std::uint64_t i = 0; i + (halves ? 2 : 4) <= bytes; i += halves ? 2 : 4, ++values) {
                if (halves) {
                    const std::uint16_t h = std::uint16_t(p[i] | p[i + 1] << 8);
                    nonfinite += (h & 0x7c00) == 0x7c00;
                    nonzero += h != 0;
                } else {
                    std::uint32_t f;
                    std::memcpy(&f, p + i, 4);
                    nonfinite += (f & 0x7f800000) == 0x7f800000;
                    nonzero += f != 0;
                }
            }
        }
        BT_INFO("nan seeds", "3D texture %llux%ux%u format %d flags 0x%x: %s, %s, heap flags 0x%x; starting memory %s"
                " %llu of %llu values non-finite, %llu non-zero\n",
                (unsigned long long)desc_.Width, desc_.Height, unsigned(desc_.DepthOrArraySize), int(desc_.Format),
                unsigned(desc_.Flags), shared_target_va_ ? "shared target in title memory" : "own image memory",
                binding.not_zeroed ? "not zeroed at first use" : "zeroed at first use", unsigned(heap_flags_),
                readable ? "read:" : "not readable here;", (unsigned long long)nonfinite, (unsigned long long)values,
                (unsigned long long)nonzero);
    }
    if (backing_trace) {
        const auto type = pooled_.block ? pooled_.block->type : dedicated_type;
        const auto heap = type < device_.memory.memoryTypeCount ? device_.memory.memoryTypes[type].heapIndex : UINT32_MAX;
        std::fprintf(backing_trace,
                     "create address=%llx kind=%s image=%p dimensions=%ux%ux%u mips=%u format=%d "
                     "tiling=%d usage=%x flags=%x memory_type=%u heap=%u memory_flags=%x image_bytes=%llu "
                     "title_va=%llx shared_vram=%llu shared_gtt=%llu shared_unknown=%llu shared_private=%llu\n",
                     (unsigned long long)image_address_,
                     shared_target_va_ ? "shared" : pooled_.block ? "pooled" : "dedicated",
                     static_cast<void*>(image_), info.extent.width, info.extent.height, info.extent.depth,
                     info.mipLevels, int(info.format), int(info.tiling), info.usage, info.flags, type, heap,
                     memory_flags_, (unsigned long long)requirements.size, (unsigned long long)shared_target_va_,
                     (unsigned long long)shared_bytes[0], (unsigned long long)shared_bytes[1],
                     (unsigned long long)shared_bytes[2], (unsigned long long)shared_own_bytes_);
        std::fflush(backing_trace);
    }
    if (host_transfer_) {
        // Moved to GENERAL and zero-filled on the host now, so the CPU can copy into it before any command
        // list has touched it (a first GPU use would otherwise zero-fill over what the CPU wrote).
        if (!host_initialize()) return E_OUTOFMEMORY;
        device_.context->add_resource(id(), binding, VK_IMAGE_LAYOUT_GENERAL);
        return S_OK;
    }
    // Never used yet: the first command that touches a part zero-fills it and moves it to the layout of the
    // state that command expects (vulkan_replay.h, initialize), so no submission is needed here.
    device_.context->add_resource(id(), binding, VK_IMAGE_LAYOUT_UNDEFINED);
    return S_OK;
}

D3D12_RESOURCE_DESC STDMETHODCALLTYPE Resource::GetDesc() {
    D3D12_RESOURCE_DESC desc = desc_;
    if (!desc.Alignment) {
        desc.Alignment = (desc.SampleDesc.Count > 1 && !is_tiled_layout(desc.Layout))
                             ? D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT
                             : D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    }
    return desc;
}

bool Resource::bind_shared_target(VkImage image, const VkMemoryRequirements& requirements,
                                  std::array<VkDeviceSize, 3>* shared_bytes, std::uint32_t& dedicated_type) {
    constexpr VkDeviceSize kPage = 0x10000;
    static std::atomic<int> refused{0};  // the two refusals below share one limit
    if (requirements.alignment > kPage || !requirements.size) {
        if (refused.fetch_add(1, std::memory_order_relaxed) < 16)
            BT_INFO("d3d12", "shared render target at 0x%llx not shared: size 0x%llx alignment 0x%llx\n",
                    (unsigned long long)shared_target_va_, (unsigned long long)requirements.size,
                    (unsigned long long)requirements.alignment);
        return false;
    }
    const VkDeviceSize pages = (requirements.size + kPage - 1) / kPage;
    std::vector<VkSparseMemoryBind> binds;
    VkDeviceSize own_from = pages;
    for (VkDeviceSize i = 0; i < pages; ++i) {
        std::uint64_t memory = 0, offset = 0;
        if (!rt::d3d12_xs::title_slab_page(shared_target_va_ + i * kPage, memory, offset)) {
            own_from = i;
            break;
        }
        // The last piece ends at the image's size, not a whole page: the image's virtual BO covers exactly its
        // size (4 KiB-aligned for small images), and a bind past it maps over whatever owns the next VAs,
        // which the image's destroy then leaves mapped (h33: 39 amdgpu VA conflicts, then a GPU reset)
        const VkDeviceSize piece = std::min(kPage, requirements.size - i * kPage);
        const auto m = reinterpret_cast<VkDeviceMemory>(memory);
        if (shared_bytes) {
            const auto placement = slab_placement(m);
            const auto index = !placement ? 2 : *placement == bootytrap::title_memory::Placement::vram ? 0 : 1;
            (*shared_bytes)[index] += piece;
        }
        if (!binds.empty() && binds.back().memory == m && binds.back().memoryOffset + binds.back().size == offset &&
            binds.back().size % kPage == 0) {
            binds.back().size += piece;
            continue;
        }
        binds.push_back({i * kPage, piece, m, offset, 0});
    }
    bootytrap::UniqueVkDeviceHandle<VkDeviceMemory> tail;
    if (own_from < pages) {
        VkMemoryRequirements own = requirements;
        own.size = (pages - own_from) * kPage;
        tail = {device_.info.device, device_.context->vk.vkFreeMemory,
                device_.allocate(own, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memory_flags_, false, &dedicated_type)};
        if (!tail) {
            if (refused.fetch_add(1, std::memory_order_relaxed) < 16)
                BT_INFO("d3d12", "shared render target at 0x%llx not shared: no memory for its %llu own pages\n",
                        (unsigned long long)shared_target_va_, (unsigned long long)(pages - own_from));
            return false;
        }
        binds.push_back({own_from * kPage, requirements.size - own_from * kPage, tail.get(), 0, 0});
        shared_own_bytes_ = own.size;
        if (starts_zeroed(Origin::shared_target_tail, heap_flags_)) zero_tail(tail.get(), own.size, dedicated_type);
    }
    BT_INFO_FIRST(16, "d3d12", "shared render target at 0x%llx: %llu pages, %llu of them the title's in %zu runs\n",
                  (unsigned long long)shared_target_va_, (unsigned long long)pages, (unsigned long long)own_from,
                  binds.size() - (own_from < pages ? 1 : 0));
    std::lock_guard lock(device_.window.image_binds_mutex);
    device_.window.image_binds.push_back({image, std::move(binds)});
    memory_ = tail.release();
    return true;
}

// The next submission fills it (zero_on_next_submit); the buffer lives as long as the resource
void Resource::zero_tail(VkDeviceMemory memory, VkDeviceSize size, std::uint32_t memory_type) {
    auto& vk = device_.context->vk;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    device_.share(info);
    VkBuffer buffer = VK_NULL_HANDLE;
    if (vk.vkCreateBuffer(device_.info.device, &info, nullptr, &buffer) != VK_SUCCESS) buffer = VK_NULL_HANDLE;
    VkMemoryRequirements need{};
    if (buffer) vk.vkGetBufferMemoryRequirements(device_.info.device, buffer, &need);
    if (!buffer || !(need.memoryTypeBits >> memory_type & 1) || need.size > size ||
        vk.vkBindBufferMemory(device_.info.device, buffer, memory, 0) != VK_SUCCESS) {
        if (buffer) vk.vkDestroyBuffer(device_.info.device, buffer, nullptr);
        BT_WARN_FIRST(1, "d3d12", "shared render target tail not zeroed: no buffer over its memory (type %u)\n",
                      memory_type);
        return;
    }
    tail_zero_ = buffer;
    device_.context->zero_on_next_submit(id(), buffer);
}

HRESULT STDMETHODCALLTYPE Resource::GetHeapProperties(D3D12_HEAP_PROPERTIES* properties, D3D12_HEAP_FLAGS* flags) {
    if (reserved_) return E_INVALIDARG;
    if (properties) {
        *properties = heap_;
        if (!properties->CreationNodeMask) properties->CreationNodeMask = 1;
        if (!properties->VisibleNodeMask) properties->VisibleNodeMask = 1;
    }
    if (flags) *flags = resolved_heap_flags();
    return S_OK;
}

D3D12_HEAP_FLAGS Resource::resolved_heap_flags() const {
    const UINT deny_buffers = D3D12_HEAP_FLAG_DENY_BUFFERS, deny_rt_ds = D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES,
               deny_non_rt_ds = D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES;
    UINT deny = deny_buffers | deny_rt_ds;  // a texture without render-target or depth use
    if (desc_.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
        deny = deny_rt_ds | deny_non_rt_ds;
    else if (desc_.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        deny = deny_buffers | deny_non_rt_ds;
    const UINT creation_only = D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED;
    // A placed resource reports its heap's flags as they are (an ALLOW_ALL heap reads back 0): the DENY bits
    // are the runtime's choice only for the implicit heap of a committed resource (d3d12_heap_properties_test).
    if (placed_) return D3D12_HEAP_FLAGS(UINT(heap_flags_) & ~creation_only);
    return D3D12_HEAP_FLAGS((UINT(heap_flags_) & ~creation_only) | deny);
}

HRESULT STDMETHODCALLTYPE Resource::Map(UINT subresource, const D3D12_RANGE* read, void** data) {
    // A console texture is CPU-mappable: Map gives its memory, which the title then writes in its own layout (the
    // retail texture uploader, FUN_145121690, maps subresource 0 and adds the subresource offsets it computes).
    // A texture made at a title address has that memory (title_va_), which refresh_title_textures uploads when
    // the title writes it. Refused, the uploader fell back to a CPU image its format table could not size
    // (format 0x0a, an RGBA32F ramp) and the generator wrote 4 KiB into a 0-byte block: the heap corruption
    // behind the asserts at game+0x187fb and the 1.0f vtables at game+0x13360a3.
    if (image_ && data && title_va_) {
        if (subresource == 0) {
            *data = reinterpret_cast<void*>(title_va_);
            return S_OK;
        }
        log_once("Map of a title-backed texture's subresource other than 0 (not done yet); subresource",
                 int(subresource));
    }
    if (image_) {
        VkImageSubresourceRange range{};
        return !data && cpu_visible() && subresource != bootytrap::all_subresources &&
                       bootytrap::image_range(binding_, subresource, range)
                   ? S_OK
                   : E_INVALIDARG;
    }
    if (!mapped_ || subresource != 0) return E_INVALIDARG;
    if (read && read->Begin < read->End && read->End > desc_.Width) return E_INVALIDARG;
    if (data) *data = mapped_;
    return S_OK;
}

HRESULT Resource::write_regions(const TextureWrite* writes, std::size_t count) {
    if (!image_) return E_INVALIDARG;
    std::vector<Region> regions(count);
    bool host = host_transfer_;
    for (std::size_t i = 0; i < count; ++i) {
        if (!writes[i].data || !region(writes[i].subresource, &writes[i].box, regions[i])) return E_INVALIDARG;
        host = host && device_.context->layout(id(), writes[i].subresource) == VK_IMAGE_LAYOUT_GENERAL;
    }
    if (host) {
        for (std::size_t i = 0; i < count; ++i)
            if (const HRESULT hr = cpu_copy(true, writes[i].subresource, &writes[i].box,
                                            const_cast<void*>(writes[i].data), writes[i].row_pitch, 0);
                FAILED(hr))
                return hr;
        return S_OK;
    }
    std::vector<std::uint64_t> offsets(count), pitches(count);
    std::uint64_t size = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const Region& r = regions[i];
        if (!r.rows || !r.slices) continue;
        pitches[i] = (r.row_bytes + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) / D3D12_TEXTURE_DATA_PITCH_ALIGNMENT *
                     D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
        size = (size + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) / D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT *
               D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        offsets[i] = size;
        size += pitches[i] * r.rows * r.slices;
    }
    if (!size) return S_OK;
    bootytrap::copy_ledger::note(bootytrap::copy_ledger::kUpload, size);
    const std::shared_ptr<Staging> held = pooled_staging(device_, size);
    if (!held) return E_OUTOFMEMORY;
    Staging& staging = *held;
    bootytrap::CommandList list;
    for (std::size_t i = 0; i < count; ++i) {
        const Region& r = regions[i];
        if (!r.rows || !r.slices) continue;
        auto* to = static_cast<std::byte*>(staging.mapped) + offsets[i];
        const auto* from = static_cast<const std::byte*>(writes[i].data);
        for (std::uint32_t z = 0; z < r.slices; ++z)
            for (std::uint32_t y = 0; y < r.rows; ++y)
                std::memcpy(to + (std::uint64_t(z) * r.rows + y) * pitches[i],
                            from + std::uint64_t(z) * writes[i].row_pitch * r.rows + std::uint64_t(y) * writes[i].row_pitch,
                            r.row_bytes);
        const std::uint32_t k = r.block.block;
        const bootytrap::CopyLocation texture{id(), false, writes[i].subresource, 0, 0, 0, 0, 0};
        const bootytrap::CopyLocation placed{staging.id(), true, 0, offsets[i],
                                           std::uint32_t(r.row_bytes / r.block.bytes) * k, r.rows * k, r.slices,
                                           std::uint32_t(pitches[i])};
        if (!list.copy_texture({texture, r.box.left, r.box.top, r.box.front, placed, false, {}}))
            return E_INVALIDARG;
    }
    if (!list.close()) return E_INVALIDARG;
    if (bootytrap::pending_uploads) {  // inside ExecuteCommandLists: first in its batch, no wait
        AddRef();  // release_retired_textures may drop it before the batch is recorded
        staging.target = this;
        bootytrap::pending_uploads->push_back({std::move(list), held});
        return S_OK;
    }
    return staging.execute(device_, list) ? S_OK : E_FAIL;
}

HRESULT Resource::detile_regions(const TextureDetile* detiles, std::size_t count) {
    if (!image_ || !device_.context->title_detile_ready()) {
        bootytrap::stats::named("gpu_detile.skip_no_detiler").fetch_add(1, std::memory_order_relaxed);
        return E_NOTIMPL;
    }
    std::vector<std::uint64_t> offsets(count), pitches(count);
    std::vector<Region> regions(count);
    std::uint64_t size = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const TextureDetile& d = detiles[i];
        Region& r = regions[i];
        if (!region(d.subresource, nullptr, r) || r.slices != 1 || r.block.bytes != (1u << d.log_bytes) ||
            r.row_bytes / r.block.bytes > d.width || r.rows > d.height) {
            bootytrap::stats::named("gpu_detile.skip_region").fetch_add(1, std::memory_order_relaxed);
            static std::atomic<int> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 16)
                BT_INFO("d3d12", "GPU detile: subresource %u does not match its image (%ux%u elements of %u bytes; the "
                        "image has %llux%u of %u, %u slices): detiled on the CPU\n", d.subresource, d.width, d.height,
                        1u << d.log_bytes, (unsigned long long)(r.block.bytes ? r.row_bytes / r.block.bytes : 0),
                        r.rows, r.block.bytes, r.slices);
            return E_INVALIDARG;
        }
        pitches[i] = (std::uint64_t(d.width) << d.log_bytes) + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1;
        pitches[i] -= pitches[i] % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;
        size = (size + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) / D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT *
               D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        offsets[i] = size;
        size += pitches[i] * d.height;
    }
    if (!size) return S_OK;
    bootytrap::copy_ledger::note(bootytrap::copy_ledger::kUpload, size);
    const std::shared_ptr<Staging> held = pooled_staging(device_, size);
    if (!held) return E_OUTOFMEMORY;
    Staging& staging = *held;
    bootytrap::CommandList list;
    for (std::size_t i = 0; i < count; ++i) {
        const TextureDetile& d = detiles[i];
        const Region& r = regions[i];
        bootytrap::DetileToBuffer detile;
        detile.src_va = d.va;
        detile.resource = staging.id();
        detile.dst_offset = offsets[i];
        detile.width = d.width;
        detile.height = d.height;
        detile.origin_x = d.origin_x;
        detile.origin_y = d.origin_y;
        detile.tiles_x = d.tiles_x;
        detile.log_bytes = d.log_bytes;
        detile.four_k = d.four_k;
        detile.row_words = std::uint32_t(pitches[i] / 4);
        if (!list.detile(detile)) return E_INVALIDARG;
        const std::uint32_t k = r.block.block;
        const bootytrap::CopyLocation texture{id(), false, d.subresource, 0, 0, 0, 0, 0};
        // The console's mip can be a block wider or taller than the image's (odd sizes): its top-left part, as the
        // CPU path's WriteToSubresource takes
        const bootytrap::CopyLocation placed{staging.id(), true, 0, offsets[i],
                                           std::uint32_t(r.row_bytes / r.block.bytes) * k, r.rows * k, 1,
                                           std::uint32_t(pitches[i])};
        if (!list.copy_texture({texture, 0, 0, 0, placed, false, {}})) return E_INVALIDARG;
    }
    if (!list.close()) return E_INVALIDARG;
    static auto& detiled = bootytrap::stats::named("gpu_detile.mips");
    detiled.fetch_add(std::int64_t(count), std::memory_order_relaxed);
    if (bootytrap::pending_uploads) {
        AddRef();
        staging.target = this;
        bootytrap::pending_uploads->push_back({std::move(list), held});
        return S_OK;
    }
    return staging.execute(device_, list) ? S_OK : E_FAIL;
}

bool Resource::region(UINT subresource, const D3D12_BOX* box, Region& out) const {
    VkImageSubresourceRange range{};
    if (subresource == bootytrap::all_subresources || !bootytrap::image_range(binding_, subresource, range)) return false;
    if (binding_.samples > 1) return false;  // D3D12 has no CPU copies of multisampled textures; Vulkan neither
    const std::uint32_t mip = range.baseMipLevel;
    const std::uint32_t width = std::max(1u, binding_.width >> mip), height = std::max(1u, binding_.height >> mip);
    const std::uint32_t depth = binding_.volume ? std::max(1u, binding_.depth >> mip) : 1;
    out.box = box ? *box : D3D12_BOX{0, 0, 0, width, height, depth};
    const D3D12_BOX& b = out.box;
    if (b.right > width || b.bottom > height || b.back > depth) return false;
    out.block = bootytrap::copy_block_format(binding_, range.aspectMask);
    if (!out.block.bytes) return false;
    const std::uint32_t k = out.block.block;
    if (b.left % k || b.top % k || (b.right % k && b.right != width) || (b.bottom % k && b.bottom != height))
        return false;
    out.layers = {range.aspectMask, mip, range.baseArrayLayer, 1};
    if (b.left >= b.right || b.top >= b.bottom || b.front >= b.back) {
        out.rows = 0;
        out.row_bytes = 0;
        out.slices = 0;
        return true;
    }
    out.rows = (b.bottom - b.top + k - 1) / k;
    out.row_bytes = std::uint64_t((b.right - b.left + k - 1) / k) * out.block.bytes;
    out.slices = b.back - b.front;
    return true;
}

HRESULT Resource::cpu_copy(bool write, UINT subresource, const D3D12_BOX* box, void* data, UINT row_pitch,
                           UINT depth_pitch) {
    if (!image_ || !data) return E_INVALIDARG;
    Region r{};
    if (!region(subresource, box, r)) return E_INVALIDARG;
    if (!r.rows || !r.slices) return S_OK;  // an empty box: nothing to copy
    bootytrap::copy_ledger::note(write ? bootytrap::copy_ledger::kUpload : bootytrap::copy_ledger::kReadback,
                                 r.row_bytes * r.rows * r.slices);
    // The pitches are not checked, as on the host runtime: rows or slices that overlap (a pitch smaller than a
    // row, or 0) are copied in order, row by row and slice by slice, so on a read the last one wins.
    if (!cpu_visible())
        log_once(write ? "WriteToSubresource on a texture outside a CPU-visible heap; heap type"
                       : "ReadFromSubresource on a texture outside a CPU-visible heap; heap type",
                 heap_.Type);
    auto* bytes = static_cast<std::byte*>(data);
    // Between the application's pitches and `pitch`, the one a copy reads or writes.
    const auto pack = [&](std::byte* to, std::uint64_t pitch) {
        for (std::uint32_t z = 0; z < r.slices; ++z)
            for (std::uint32_t y = 0; y < r.rows; ++y)
                std::memcpy(to + (std::uint64_t(z) * r.rows + y) * pitch,
                            bytes + std::uint64_t(z) * depth_pitch + std::uint64_t(y) * row_pitch, r.row_bytes);
    };
    const auto unpack = [&](const std::byte* from, std::uint64_t pitch) {
        for (std::uint32_t z = 0; z < r.slices; ++z)
            for (std::uint32_t y = 0; y < r.rows; ++y)
                std::memcpy(bytes + std::uint64_t(z) * depth_pitch + std::uint64_t(y) * row_pitch,
                            from + (std::uint64_t(z) * r.rows + y) * pitch, r.row_bytes);
    };
    // On the host only while the subresource is in GENERAL: it is from creation, and stays there until a
    // barrier moves it (D3D12's COMMON is GENERAL). Any other layout goes through the staging copy, which
    // moves it as a CopyTextureRegion would.
    if (host_transfer_ && device_.context->layout(id(), subresource) == VK_IMAGE_LAYOUT_GENERAL) {
        std::vector<std::byte> packed(r.row_bytes * r.rows * r.slices);
        if (write) pack(packed.data(), r.row_bytes);
        if (!host_copy(write, r, packed.data())) return E_FAIL;
        if (!write) unpack(packed.data(), r.row_bytes);
        return S_OK;
    }
    return staged_copy(write, subresource, r, pack, unpack);
}

bool Resource::host_copy(bool write, const Region& r, void* memory) {
    const VkOffset3D offset{std::int32_t(r.box.left), std::int32_t(r.box.top), std::int32_t(r.box.front)};
    const VkExtent3D extent{r.box.right - r.box.left, r.box.bottom - r.box.top, r.slices};
    const VkDevice dev = device_.info.device;
    if (write) {
        VkMemoryToImageCopyEXT copy{VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY_EXT};
        copy.pHostPointer = memory;
        copy.imageSubresource = r.layers;
        copy.imageOffset = offset;
        copy.imageExtent = extent;
        VkCopyMemoryToImageInfoEXT info{VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO_EXT};
        info.dstImage = image_;
        info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        info.regionCount = 1;
        info.pRegions = &copy;
        return device_.copy_memory_to_image(dev, &info) == VK_SUCCESS;
    }
    VkImageToMemoryCopyEXT copy{VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY_EXT};
    copy.pHostPointer = memory;
    copy.imageSubresource = r.layers;
    copy.imageOffset = offset;
    copy.imageExtent = extent;
    VkCopyImageToMemoryInfoEXT info{VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO_EXT};
    info.srcImage = image_;
    info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
    info.regionCount = 1;
    info.pRegions = &copy;
    return device_.copy_image_to_memory(dev, &info) == VK_SUCCESS;
}

bool Resource::host_initialize() {
    const VkDevice dev = device_.info.device;
    VkHostImageLayoutTransitionInfoEXT transition{VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO_EXT};
    transition.image = image_;
    transition.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    transition.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    transition.subresourceRange = {binding_.aspects, 0, binding_.mip_levels, 0,
                                   binding_.volume ? VK_REMAINING_ARRAY_LAYERS : binding_.array_layers};
    if (device_.transition_image_layout(dev, 1, &transition) != VK_SUCCESS) return false;
    if (binding_.not_zeroed) return true;
    const std::uint32_t planes = bootytrap::two_planes(binding_) ? 2 : 1;
    const std::uint32_t per_plane = binding_.mip_levels * binding_.array_layers;
    std::vector<std::byte> zero;
    for (UINT subresource = 0; subresource < planes * per_plane; ++subresource) {
        Region r{};
        if (!region(subresource, nullptr, r)) return false;
        zero.assign(r.row_bytes * r.rows * r.slices, std::byte{0});
        if (!host_copy(true, r, zero.data())) return false;
    }
    return true;
}

bool Resource::Staging::create(DeviceState& state, std::uint64_t size, bool read_back) {
    device = &state;
    auto& vk = state.context->vk;
    const VkDevice dev = state.info.device;
    binding.size = size;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    // storage: D24 depth conversion; device address: the GPU detiler writes title textures' rows here
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 (state.info.buffer_device_address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
    state.share(info);
    VkBuffer handle = VK_NULL_HANDLE;
    if (vk.vkCreateBuffer(dev, &info, nullptr, &handle) != VK_SUCCESS) return false;
    buffer = {dev, vk.vkDestroyBuffer, handle};
    binding.buffer = buffer.get();
    VkMemoryRequirements requirements{};
    vk.vkGetBufferMemoryRequirements(dev, binding.buffer, &requirements);
    const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::staging);
    memory = {dev, vk.vkFreeMemory,
              state.allocate(requirements, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             read_back ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0, nullptr,
                             state.info.buffer_device_address)};
    return memory && vk.vkBindBufferMemory(dev, binding.buffer, memory.get(), 0) == VK_SUCCESS &&
           vk.vkMapMemory(dev, memory.get(), 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS;
}

bool Resource::Staging::create_in(DeviceState& state, VkDeviceMemory block, void* block_map, VkDeviceSize offset,
                                  std::uint64_t size) {
    device = &state;
    auto& vk = state.context->vk;
    const VkDevice dev = state.info.device;
    binding.size = size;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 (state.info.buffer_device_address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
    state.share(info);
    VkBuffer handle = VK_NULL_HANDLE;
    if (vk.vkCreateBuffer(dev, &info, nullptr, &handle) != VK_SUCCESS) return false;
    buffer = {dev, vk.vkDestroyBuffer, handle};
    binding.buffer = buffer.get();
    if (vk.vkBindBufferMemory(dev, binding.buffer, block, offset) != VK_SUCCESS) return false;
    mapped = static_cast<std::uint8_t*>(block_map) + offset;
    return true;
}

bool Resource::Staging::execute(DeviceState& state, const bootytrap::CommandList& list) {
    if (!registered) state.context->add_resource(id(), binding);
    bootytrap::ReplayResult result = bootytrap::ReplayResult::unsupported;
    {
        std::lock_guard lock(state.staging_mutex);
        if (!state.staging_queue) {
            state.staging_queue = std::make_unique<bootytrap::VulkanQueue>(*state.context, state.info.queue,
                                                                         state.info.queue_family);
        }
        if (state.staging_queue->ok()) {
            const bootytrap::CommandList* lists[] = {&list};
            result = state.staging_queue->execute(lists);
            if (result == bootytrap::ReplayResult::success && !state.staging_queue->idle())
                result = bootytrap::ReplayResult::unsupported;
        }
    }
    if (!registered) state.context->remove_resource(id());
    if (result != bootytrap::ReplayResult::success)
        log_once("WriteToSubresource/ReadFromSubresource staging copy failed; replay result", int(result));
    return result == bootytrap::ReplayResult::success;
}
}  // namespace vkd
}  // namespace rt::d3d12

namespace rt::d3d12 {
namespace vkd {
bool Resource::read_raw(UINT subresource, std::vector<std::uint8_t>& out) {
    Region r{};
    if (!image_ || !region(subresource, nullptr, r) || !r.rows || !r.slices) return false;
    const VkDeviceSize bytes = r.row_bytes * r.rows * r.slices;
    if (!bytes || bytes > (VkDeviceSize(512) << 20)) return false;
    auto& vk = device_.context->vk;
    const VkDevice dev = device_.info.device;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkSemaphore done = VK_NULL_HANDLE;
    bool ok = false;
    do {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vk.vkCreateBuffer(dev, &bi, nullptr, &buffer) != VK_SUCCESS) break;
        VkMemoryRequirements req{};
        vk.vkGetBufferMemoryRequirements(dev, buffer, &req);
        const std::uint32_t type = bootytrap::first_memory_type(
            device_.memory, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (type == UINT32_MAX) break;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        if (vk.vkAllocateMemory(dev, &ai, nullptr, &memory) != VK_SUCCESS) break;
        if (vk.vkBindBufferMemory(dev, buffer, memory, 0) != VK_SUCCESS) break;
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = device_.info.queue_family;
        if (vk.vkCreateCommandPool(dev, &pi, nullptr, &pool) != VK_SUCCESS) break;
        VkCommandBufferAllocateInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ci.commandPool = pool;
        ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ci.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        if (vk.vkAllocateCommandBuffers(dev, &ci, &cb) != VK_SUCCESS) break;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk.vkBeginCommandBuffer(cb, &begin);
        const VkImageLayout layout = device_.context->layout_for_capture(id(), subresource);
        VkImageMemoryBarrier to{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
        to.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to.oldLayout = layout;
        to.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to.srcQueueFamilyIndex = to.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to.image = image_;
        to.subresourceRange = {r.layers.aspectMask, r.layers.mipLevel, 1, r.layers.baseArrayLayer, r.layers.layerCount};
        vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr,
                                0, nullptr, 1, &to);
        VkBufferImageCopy copy{};
        copy.imageSubresource = r.layers;
        copy.imageOffset = {std::int32_t(r.box.left), std::int32_t(r.box.top), std::int32_t(r.box.front)};
        copy.imageExtent = {r.box.right - r.box.left, r.box.bottom - r.box.top, r.box.back - r.box.front};
        vk.vkCmdCopyImageToBuffer(cb, image_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
        VkImageMemoryBarrier back = to;
        back.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        back.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
        back.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        back.newLayout = layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_GENERAL : layout;
        vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                                0, nullptr, 1, &back);
        if (vk.vkEndCommandBuffer(cb) != VK_SUCCESS) break;
        VkSemaphoreTypeCreateInfo timeline{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        timeline.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &timeline};
        if (vk.vkCreateSemaphore(dev, &sci, nullptr, &done) != VK_SUCCESS) break;
        const std::uint64_t one = 1;
        VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ts.signalSemaphoreValueCount = 1;
        ts.pSignalSemaphoreValues = &one;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &done;
        {
            // As layout_for_capture: this thread may hold the submit lock already
            std::unique_lock lock(device_.context->submit_mutex(), std::try_to_lock);
            for (int i = 0; !lock && i < 200; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                (void)lock.try_lock();  // `!lock` above checks it
            }
            if (vk.vkQueueSubmit(device_.info.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) break;
        }
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = 1;
        wi.pSemaphores = &done;
        wi.pValues = &one;
        if (vk.vkWaitSemaphores(dev, &wi, 10'000'000'000ull) != VK_SUCCESS) break;
        void* mapped = nullptr;
        if (vk.vkMapMemory(dev, memory, 0, bytes, 0, &mapped) != VK_SUCCESS) break;
        out.assign(static_cast<const std::uint8_t*>(mapped), static_cast<const std::uint8_t*>(mapped) + bytes);
        vk.vkUnmapMemory(dev, memory);
        ok = true;
    } while (false);
    if (done) vk.vkDestroySemaphore(dev, done, nullptr);
    if (pool) vk.vkDestroyCommandPool(dev, pool, nullptr);
    if (buffer) vk.vkDestroyBuffer(dev, buffer, nullptr);
    if (memory) vk.vkFreeMemory(dev, memory, nullptr);
    return ok;
}
}  // namespace vkd
}  // namespace rt::d3d12
