// D3D12 COM objects over the Vulkan backend (vulkan/vulkan_backend.h): command allocator, graphics command list,
// command queue and fence. Their vtables are the Windows SDK's (ID3D12GraphicsCommandList8, ID3D12CommandQueue,
// ID3D12CommandAllocator, ID3D12Fence1); every method not implemented here is a generated stub that reports its
// name once (tools/gen_d3d12_stubs.py). The Xbox-specific slots measured for the device do not apply to these
// interfaces as far as is known; docs/d3d12_vulkan.md section 3.1 lists what is still unverified.
//
// Contracts with the rest of the layer (the device proxy that will hand these objects out):
// - an ID3D12Resource's bootytrap::ResourceId is its pointer value; the device registers it with the VulkanContext;
// - so is an ID3D12QueryHeap's bootytrap::QueryHeapId, registered with its VkQueryPool;
// - the CPU handle of an RTV or DSV points at a bootytrap::TargetView in the device's descriptor heap.
#pragma once

#include "os/win32_types.h"
#include <d3d12.h>
#include <cstdint>
#include <memory>
#include <vector>

#include "d3d12/com/gfx10_descriptors.h"
#include "memory/xmem_gpu.h"
#include "vulkan/vulkan_backend.h"

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "d3d12/com/root_signature.h"
#include "d3d12/com/subgroup_size.h"

namespace bootytrap {
class VulkanPresenter;
struct PresentPlanes;
}

namespace rt::d3d12 {

// How a queue answers GetClockCalibration. With `calibrated` (vkGetCalibratedTimestampsKHR or its EXT alias, on a
// device whose time domains include DEVICE and the host clock, vulkan/host_time_domain.h) both clocks are read in
// one call. Without it, the queue writes a timestamp query and reads QueryPerformanceCounter around it; that needs
// `get_device_proc` and a queue family with timestamp_valid_bits > 0. With neither, GetClockCalibration fails.
struct QueueClock {
    PFN_vkGetCalibratedTimestampsKHR calibrated = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc = nullptr;
    std::uint32_t timestamp_valid_bits = 0;
};

// `device` (optional) is what the object's GetDevice returns; the object holds a reference to it.
HRESULT create_command_queue(bootytrap::VulkanContext& context, VkQueue queue, std::uint32_t queue_family,
                             const D3D12_COMMAND_QUEUE_DESC& desc, REFIID riid, void** out,
                             IUnknown* device = nullptr, const QueueClock& clock = {},
                             std::shared_ptr<void> queue_lease = {});
HRESULT create_command_allocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** out, IUnknown* device = nullptr);
HRESULT create_command_list(D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator* allocator, REFIID riid,
                            void** out, IUnknown* device = nullptr, ID3D12PipelineState* initial_state = nullptr);
HRESULT create_fence(bootytrap::VulkanContext& context, UINT64 initial_value, D3D12_FENCE_FLAGS flags, REFIID riid,
                     void** out, IUnknown* device = nullptr);
HRESULT create_command_signature(bootytrap::IndirectKind kind, UINT byte_stride, REFIID riid, void** out,
                                 IUnknown* device = nullptr);
bool command_signature_info(ID3D12CommandSignature* signature, bootytrap::IndirectKind& kind, UINT& byte_stride);

// ID3D12Device1::SetEventOnMultipleFenceCompletion on fences from create_fence: sets `event` once every fence
// (D3D12_MULTIPLE_FENCE_WAIT_FLAG_ALL) or any fence (_ANY) has reached its value; a null event blocks until then.
HRESULT set_event_on_multiple_fence_completion(bootytrap::VulkanContext& context, ID3D12Fence* const* fences,
                                               const UINT64* values, UINT count,
                                               D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags, HANDLE event);

std::shared_ptr<const bootytrap::TileHeapAllocation> tile_heap(ID3D12Heap* heap, const bootytrap::VulkanContext& context,
                                                           bool image, std::uint32_t memory_types);
bool is_sparse_image(ID3D12Resource* resource);
// The colour twin a depth texture's plane (0 depth, 1 stencil) has once a UAV of it was made; null otherwise.
ID3D12Resource* depth_twin(ID3D12Resource* resource, UINT plane);

// The Vulkan objects a D3D12 device runs on. Vulkan 1.3 with dynamicRendering, synchronization2, timelineSemaphore
// and (when separate_depth_stencil_layouts is set) separateDepthStencilLayouts enabled.
struct VulkanDeviceInfo {
    PFN_vkGetInstanceProcAddr get_instance_proc = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;  // graphics queue used by staging and legacy single-queue callers
    std::uint32_t queue_family = 0;
    // Distinct handles from queue_family, when the creator requested more than one queue.
    // Empty for caller-owned devices that only supplied queue above.
    std::vector<VkQueue> command_queues;
    std::uint32_t compute_family = UINT32_MAX;
    std::uint32_t copy_family = UINT32_MAX;
    std::vector<VkQueue> compute_queues;
    std::vector<VkQueue> copy_queues;
    bool separate_depth_stencil_layouts = true;
    std::uint32_t max_push_constants_size = 0;
    bool push_constants_need_fallback = false;
    // maxBufferSize and maxMemoryAllocationSize, which cap the GPU address arena (memory/arena_size.h). 0: read from
    // the physical device when the D3D12 device is created; a test sets smaller ones to simulate a device.
    VkDeviceSize max_buffer_size = 0;
    VkDeviceSize max_memory_allocation_size = 0;
    // The subgroup sizes the device offers and whether subgroupSizeControl / computeFullSubgroups are enabled on it
    // (d3d12/com/subgroup_size.h). Default: nothing, so pipelines request no size.
    bootytrap::SubgroupSizeCaps subgroup;
    // Enabled: runtimeDescriptorArray, the dynamic indexing of sampled- and storage-image arrays, and update after
    // bind for sampled images, storage images and storage buffers. The device then keeps the bindless set 0 of
    // the translated shaders (docs section 3.4), and texture views and samplers are put in it as they are
    // created. bindless_partially_bound: descriptorBindingPartiallyBound is enabled as well.
    bool bindless = false;
    bool bindless_partially_bound = false;
    // samplerAnisotropy, samplerMirrorClampToEdge and samplerFilterMinmax enabled; without them such samplers are
    // approximated.
    bool sampler_anisotropy = false;
    bool sampler_mirror_clamp_to_edge = false;
    bool sampler_filter_minmax = false;
    // VK_KHR_calibrated_timestamps or VK_EXT_calibrated_timestamps is enabled on `device` (QueueClock).
    bool calibrated_timestamps = false;
    bool host_query_reset = false;  // hostQueryReset enabled: Tracy's host-calibrated GPU contexts (diag/tracy_gpu.h)
    // VK_EXT_conditional_rendering (with its conditionalRendering feature) is enabled: SetPredication works, and
    // buffers are created with VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT. Without it a predicated list is
    // rejected at ExecuteCommandLists.
    bool conditional_rendering = false;
    bool storage_buffer_8bit = false; // storageBuffer8BitAccess enabled: byte-granular predicated buffer copies.
    // VK_EXT_conservative_rasterization is enabled on the logical device. Tier 1/2 depend on the physical
    // precision/overestimation properties; Tier 2 also requires post-snap degenerate triangles.
    bool conservative_rasterization = false;
    // Opt in only for shader libraries whose InnerCoverage input contract uses FullyCoveredEXT. The device
    // still checks physical Tier 2 and fullyCoveredFragmentShaderInputVariable properties. The standalone
    // device leaves this false until the Xbox PS input mapping is confirmed (synthetic GLSL is not that ABI).
    bool inner_coverage_abi = false;
    // VK_EXT_host_image_copy and its hostImageCopy feature are enabled on `device`: WriteToSubresource and
    // ReadFromSubresource on textures in CPU-visible heaps copy on the CPU instead of through a staging submit.
    bool host_image_copy = false;
    // VK_KHR_shader_fma and its shaderFmaFloat32 feature are enabled on `device`: translated shaders built with
    // `rdna2spirv.py --fma khr` (OpFmaKHR, capability FMAKHR in the index) can be created. Without it only the
    // default `--fma glsl` shaders can.
    bool shader_fma = false;
    bool shader_subgroup_clock = false;
    bool shader_device_clock = false;
    // VK_KHR_shader_maximal_reconvergence (with VK_KHR_shader_subgroup_uniform_control_flow) is enabled, for shaders
    // translated with RDNA2SPIRV_RECONVERGENCE=1 (MaximallyReconvergesKHR)
    bool maximal_reconvergence = false;
    // The caller enabled textureCompressionBC on this logical device.
    bool texture_compression_bc = false;
    // Optional device features the caller enabled. Without occlusionQueryPrecise, D3D12_QUERY_TYPE_OCCLUSION counts
    // are only zero or non-zero; without pipelineStatisticsQuery, pipeline-statistics query heaps are refused.
    bool occlusion_query_precise = false;
    bool pipeline_statistics_query = false;
    bool presentation = false;  // VK_KHR_surface + VK_KHR_win32_surface on the instance, VK_KHR_swapchain on the device
    // VK_KHR_swapchain_maintenance1 (or VK_EXT_swapchain_maintenance1) and its swapchainMaintenance1 feature are
    // enabled on the device, with VK_KHR_get_surface_capabilities2 and the matching *_surface_maintenance1 on the
    // instance (only meaningful with `presentation`): a vsync swapchain can switch to IMMEDIATE or FIFO_RELAXED per
    // present, which PresentX's ImmediateThresholdPercent uses.
    bool swapchain_maintenance1 = false;
    // VK_EXT_swapchain_colorspace is enabled on the instance (with `presentation`): the surface can list its HDR10
    // (ST.2084) formats, which a PresentX plane in HDR10 uses. Without it HDR10 planes are tone mapped to SDR.
    bool swapchain_colorspace = false;
    // VK_EXT_image_view_min_lod and its minLod feature are enabled on the logical device.
    bool image_view_min_lod = false;
    // BOOTYTRAP_RAW_DESCRIPTORS: VK_EXT_descriptor_buffer is enabled and vkGetDescriptorEXT gives RADV's hardware
    // descriptor bytes, which go into the game's heap slots (descriptors.cpp raw_write_image)
    bool raw_descriptors = false;
    PFN_vkGetDescriptorEXT get_descriptor = nullptr;
    std::uint32_t sampled_descriptor_bytes = 0, storage_descriptor_bytes = 0, sampler_descriptor_bytes = 0;
    // VK_KHR_vertex_attribute_divisor or VK_EXT_vertex_attribute_divisor with vertexAttributeInstanceRateDivisor.
    bool vertex_attribute_divisor = false;
    // Pixel-shader extensions translated shaders can declare, each enabled with its feature where the GPU has it:
    // VK_KHR_fragment_shader_barycentric (BaryCoordKHR / PerVertexKHR reads), VK_EXT_fragment_shader_interlock
    // (fragmentShaderPixelInterlock: POPS shaders run in PixelInterlockOrderedEXT) and VK_KHR_maintenance8 (texel
    // offsets outside gathers: the index's needs_maintenance8).
    bool fragment_shader_barycentric = false;
    bool fragment_shader_interlock = false;
    bool maintenance8 = false;
    // VK_KHR_maintenance5: VK_FORMAT_A8_UNORM_KHR, which A8_UNORM render targets are drawn in (a_unorm_attachments).
    bool maintenance5 = false;
    // The instance enabled VK_EXT_debug_utils: SetMarker/BeginEvent/EndEvent become debug labels. Otherwise they
    // do nothing.
    bool debug_utils = false;
    // Vulkan 1.2 bufferDeviceAddress is enabled: buffers and shader-visible heaps then live in the GPU address
    // arena and have console VAs (docs section 3.3), and GetGPUVirtualAddress returns those addresses; ray tracing
    // needs it too. Without it, GetGPUVirtualAddress returns 0 and pipelines cannot be created.
    bool buffer_device_address = false;
    // Buffers at chosen device addresses (bufferDeviceAddressCaptureReplay) and memory mapped at chosen CPU addresses
    // (VK_EXT_map_memory_placed, exposed by patches/wine): the sparse GPU window, docs/sparse_gpu_va.md.
    bool capture_replay = false;
    bool map_memory_placed = false;
    // VK_KHR_external_memory_win32: exportable memory, which patches/wine/0002 maps at several CPU addresses (the
    // title memory slabs, title_memory.h)
    bool external_memory_win32 = false;
    // Natively, VK_KHR_external_memory_fd + VK_EXT_external_memory_dma_buf: the slabs' dma-bufs, mapped at the title's
    // CPU addresses directly (os::vm::map_file_over), as patches/wine/0002 does inside Wine
    bool external_memory_dma_buf = false;
    // Optional VK_KHR_acceleration_structure + VK_KHR_deferred_host_operations + VK_KHR_ray_query are enabled:
    // GetRaytracingAccelerationStructurePrebuildInfo and BuildRaytracingAccelerationStructure (BLAS + TLAS) work.
    bool ray_tracing = false;
    // BuildRaytracingAccelerationStructure writes the console's XDXR BVH4 records into the destination buffer
    // (vulkan/xdxr_build.h), the layout the game's translated traversal shaders read, instead of building a
    // VkAccelerationStructureKHR; needs buffer_device_address and the GPU address arena. The standalone device sets it
    // unless BOOTYTRAP_RT_AS=khr (docs/d3d12_vulkan.md 4.8); with it set, ray_tracing is not enabled.
    bool xdxr_acceleration_structures = false;
    // VK_EXT_mesh_shader with its meshShader feature is enabled on `device` (taskShader is not needed: the game's
    // shaders have no amplification stage). Mesh-shader PSOs and DispatchMesh work, and CheckFeatureSupport reports
    // D3D12_MESH_SHADER_TIER_1; without it mesh PSOs are refused and the tier is NOT_SUPPORTED.
    bool mesh_shader = false;
    // VK_EXT_shader_image_atomic_int64 shaderImageInt64Atomics: 64-bit image atomics (the r64ui binding)
    bool image_int64_atomics = false;
    // VK_EXT_graphics_pipeline_library (with VK_KHR_pipeline_library) and its graphicsPipelineLibrary feature are
    // enabled on `device`: graphics PSOs compile their shader stages once, as libraries, and each variant for the
    // formats a draw binds is a fast link of them (BOOTYTRAP_GPL=0 builds whole pipelines instead)
    bool graphics_pipeline_library = false;
    // The core features enabled on `device`. Graphics PSOs that need independentBlend, fillModeNonSolid,
    // depthBiasClamp or dualSrcBlend are refused unless it is set here.
    VkPhysicalDeviceFeatures features{};
    // Vulkan 1.2 shaderOutputLayer / shaderOutputViewportIndex enabled on `device`: a translated vertex shader that
    // writes the layer or viewport declares ShaderLayer / ShaderViewportIndex (the index's `features`).
    bool shader_output_layer = false;
    bool shader_output_viewport_index = false;
    // The translator's output folder for pipeline creation. An empty value uses BOOTYTRAP_SHADERS or the packaged path.
    std::string shader_dir;
    // VK_EXT_custom_border_color (with customBorderColors and customBorderColorWithoutFormat) is enabled on
    // `device`: samplers with custom border colours pass them through to Vulkan. Without it, custom border
    // colours fall back to transparent black.
    bool custom_border_color = false;
    bool custom_border_color_without_format = false;
    // VK_EXT_external_memory_host is enabled on `device` when this is non-zero (its
    // minImportedHostPointerAlignment): OpenExistingHeapFromAddress backs a heap with the caller's own committed
    // memory. Zero: existing heaps stay unsupported.
    VkDeviceSize host_pointer_alignment = 0;
};

// A Vulkan-backed ID3D12Device (PC ABI, up to ID3D12Device11) on caller-owned Vulkan objects, which must outlive
// the device and every object it created. Wrap it in rt::d3d12_xs::create_device_proxy for the Xbox ABI.
HRESULT create_vulkan_device(const VulkanDeviceInfo& info, REFIID riid, void** out);

// The same, on a Vulkan instance and device of its own (destroyed with the D3D12 device). Picks the first discrete
// GPU with the features above. BOOTYTRAP_VK_VALIDATION=1 enables VK_LAYER_KHRONOS_validation.
//
// The queue test settings (BOOTYTRAP_VK_MAX_QUEUES_PER_FAMILY, BOOTYTRAP_VK_GRAPHICS_FAMILY_ONLY; docs/testing.md) give
// the device fewer Vulkan queues than the GPU has, so the tests run the path where D3D12 queues share one. Only the
// tests apply them: the game's device (d3d12_xs, BOOTYTRAP_D3D12=vulkan) passes `ignore`, so a variable left set does
// not serialize the game's queues; it says once that it ignores them.
enum class QueueTestSettings { apply, ignore };
// The Vulkan instance, device and queues create_vulkan_device_standalone runs on, made ahead of the D3D12 device: the
// runtime does it at startup so the title's GPU memory slabs (title_memory.h) have a device before D3D12XboxCreateDevice.
// The first standalone device adopts it. vulkan_core_info: null until made.
HRESULT create_vulkan_core(QueueTestSettings queue_test_settings);

// The GPU address arena's layer range (DeviceState::reserve_runtime_blocks), reserved before the title runs: the top
// 512 MiB of the arena's 4 GiB, which the device adopts when it makes its arena. Made later, the range would be
// whatever the title's own allocations left below 4 GiB: under Wine they happened to leave this block, natively (its
// placement lowest first, os/native/vm_low.cpp) they fill all of it (step6c11n: 1 MiB, the descriptor heap refused).
void reserve_layer_range_before_title();
const VulkanDeviceInfo* vulkan_core_info();
// The title memory slabs on the startup core's device (title_memory.h); null without one, or without
// VK_KHR_external_memory_win32 and VK_EXT_map_memory_placed.
}  // namespace rt::d3d12
namespace bootytrap::title_memory { class Slabs; }
namespace rt::d3d12 {
bootytrap::title_memory::Slabs* title_memory_slabs();
// The slabs as XMem takes them (rt::xmem::set_title_slabs); all null without slabs
rt::xmem::TitleSlabs title_slab_api();
HRESULT create_vulkan_device_standalone(REFIID riid, void** out,
                                        QueueTestSettings queue_test_settings = QueueTestSettings::apply);

// Tells a device from create_vulkan_device* that `outer` (the Xbox-ABI proxy that owns it) is what its children's
// GetDevice must return. No reference is taken: the outer object owns the device. `outer` may be the proxy's
// IDXGIDevice1 pointer (what create_device_proxy returns for that IID); the proxy itself becomes the outer. For a
// proxy it also makes the proxy's IDXGIDevice1::GetAdapter return this layer's adapter (d3d12_xs_device.h).
void set_device_outer(ID3D12Device* device, IUnknown* outer);

// The VkImage behind a texture created by such a device, or VK_NULL_HANDLE. For tests and the swapchain.
VkImage vulkan_image(ID3D12Resource* resource);
// The VkBuffer behind a buffer created by such a device, or VK_NULL_HANDLE. For tests.
VkBuffer vulkan_buffer(ID3D12Resource* resource);
// What a device from create_vulkan_device* was created with (enabled features included), or null. For tests.
const VulkanDeviceInfo* vulkan_device_info(ID3D12Device* device);
// True when `device` has VK_KHR_acceleration_structure + VK_KHR_ray_query enabled.
bool device_supports_ray_tracing(ID3D12Device* device);

// Xbox device slot 133 (the console's CreatePlacedResourceX): a buffer on the caller's own pages at `address`, which
// becomes its console VA. The pages are imported with VK_EXT_external_memory_host, so what the CPU writes there is
// what the GPU reads. A buffer description only; E_NOTIMPL on a device that is not the Vulkan layer, without the
// extension, or for a texture.
HRESULT create_buffer_at_host_address(ID3D12Device* device, void* address, const D3D12_RESOURCE_DESC& desc,
                                      REFIID riid, void** out);
// A title texture in the console's layout sampled in place at its console address (Resource::create_in_place_image).
// Swizzle mode 0: a linear one, refused unless the driver's row pitch is `linear_pitch`, the console's. A tiled one is
// refused when the driver's size differs from `console_size` (the console's own layout of its mips): its mips would be
// read from other places.
HRESULT create_in_place_texture(ID3D12Device* device, const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle,
                                std::uint64_t va, REFIID riid, void** out, std::uint64_t linear_pitch = 0,
                                std::uint64_t console_size = 0);
// Gives a layer texture its console address (what its GetGPUVirtualAddress returns), for device slot 127.
void set_resource_title_va(ID3D12Resource* resource, std::uint64_t va);
// The VkAccelerationStructureKHR registered for `va` on `device`, or VK_NULL_HANDLE. For tests.
VkAccelerationStructureKHR vulkan_acceleration_structure(ID3D12Device* device, D3D12_GPU_VIRTUAL_ADDRESS va);

// The property flags of the Vulkan memory type behind a resource created by such a device, or 0. For tests.
VkMemoryPropertyFlags vulkan_memory_flags(ID3D12Resource* resource);

// Whether the requested colour format has an integer numeric class.
bool color_resolve_format_is_integer(DXGI_FORMAT format);

// Whether both resources use the requested typed, non-integer colour format for a regional average resolve.
bool color_resolve_format_matches(DXGI_FORMAT format, ID3D12Resource* dst, ID3D12Resource* src);

// Whether a resolve of one depth or stencil plane can be replayed: both resources are depth-stencil textures of
// `format` (a depth format, or a plane's shader-resource format such as R24_UNORM_X8_TYPELESS), the source
// multisampled and the destination not, the same plane on both sides, MIN or MAX (or AVERAGE of the depth plane by
// its own format), the destination offset the source rectangle's corner (or 0, 0 without one), and the Vulkan device
// has the mode.
bool depth_stencil_resolve_supported(DXGI_FORMAT format, ID3D12Resource* dst, UINT dst_subresource, UINT x, UINT y,
                                     ID3D12Resource* src, UINT src_subresource, const D3D12_RECT* rect,
                                     D3D12_RESOLVE_MODE mode);

// The maxPushConstantsSize in bytes of the Vulkan physical device behind `device`, or 0 if not a Vulkan device.
std::uint32_t device_max_push_constants_size(ID3D12Device* device);

// True when `device`'s Vulkan physical device has maxPushConstantsSize < 144 bytes, requiring
// the uniform-buffer fallback for the 16-byte tail (heap/code base).
bool device_push_constants_need_fallback(ID3D12Device* device);

// True when `device` puts upload-heap buffers in DEVICE_LOCAL | HOST_VISIBLE memory: its GPU has Resizable BAR and
// BOOTYTRAP_UPLOAD_SYSMEM is not set (D3D-96).
bool device_upload_in_vram(ID3D12Device* device);

// True when the device can map reserved buffers onto its D3D12 heaps.
bool device_sparse_buffer_tiles(ID3D12Device* device);

// The size in bytes of the device's GPU address arena, or 0 without one. For tests.
std::uint64_t device_arena_size(ID3D12Device* device);

// Title-placed shader-visible descriptor heaps (Xbox). On the console a shader-visible heap's memory comes from
// XMemAlloc, which a title may hook to put the heap at an address of its own and then checks that
// GetCPUDescriptorHandleForHeapStart returns it (the retail executable, RVA 0x1cf336a). When a placement function is
// set, a shader-visible heap asks it for its CPU storage (NumDescriptors * descriptor size bytes); a null result keeps
// the heap in the arena as before. Such a heap keeps its GPU half in the arena, and sync_table_descriptors() copies
// the tables a submitted list binds there. The title's heap memory is a mapped section view whose protection cannot
// change (VirtualProtect: error 87), so its writes cannot be tracked by page faults (memory/write_tracker.h).
using DescriptorHeapPlacement = void* (*)(std::size_t bytes);
void set_descriptor_heap_placement(DescriptorHeapPlacement placement);

// The bindless set 0 a device with VulkanDeviceInfo::bindless keeps (vulkan_bindless.h), and its layout: what a
// pipeline whose shader declares set-0 bindings is created with and binds. Null without such a set. The set is
// brought up to date at every ExecuteCommandLists.
VkDescriptorSet bindless_set(ID3D12Device* device);
// What the bindless set did without waiting (D3D-314): table generations made because a flush grew the table or
// changed live entries, the retired ones not freed yet, and vkDeviceWaitIdle calls made for it (always 0 unless
// BOOTYTRAP_BINDLESS_IDLE_WAIT=1 restores the old wait, to compare frame times). All 0 without a bindless set.
struct BindlessStats {
    std::uint64_t generations_made = 0;
    std::uint64_t retired_pending = 0;
    std::uint64_t device_idle_waits = 0;
};
BindlessStats bindless_stats(ID3D12Device* device);
VkDescriptorSetLayout bindless_set_layout(ID3D12Device* device);
// The bindless index the descriptor hash table holds for the 8 key dwords of a T# (or the 4 of an S# followed by
// 0xFFFFFFFF x4), 0 (the fallback) when it has none or `device` has no such set. For tests.
std::uint32_t bindless_hash_lookup(ID3D12Device* device, const std::uint32_t (&key)[8]);
// The free indices of that set's 2D image and sampler arrays: how many more distinct 2D T#s and S#s
// CreateShaderResourceView and CreateSampler can register before they log that the array is full. Zeros when
// `device` has no such set. For tests.
struct BindlessRoom {
    std::uint32_t images_2d = 0;
    std::uint32_t samplers = 0;
};
BindlessRoom bindless_room(ID3D12Device* device);
// Gives each S# a sampler in that set and a key in its hash table, as CreateSampler does, without a heap slot: for
// the literal S#s a shader builds from immediates (`literal_samplers` in the shader index). An S# that has them
// already is left as it is. E_INVALIDARG when `device` is not such a device; E_FAIL when one of them could not be
// registered (no bindless set, or its sampler array is full), the others are registered all the same.
HRESULT register_samplers(ID3D12Device* device, std::span<const bootytrap::gfx10::SamplerWords> samplers);
// True when GetClockCalibration on `queue` reads calibrated timestamps, false when it submits a timestamp query
// (or `queue` is not one of this module's queues). For tests.
bool queue_uses_calibrated_timestamps(ID3D12CommandQueue* queue);

// Creates a Vulkan-backed IDXGIFactory4 bound to `device`'s VulkanContext, instance, physical device, and queue.
// Its CreateSwapChainForHwnd registers swapchain backbuffers directly with the device's VulkanContext.
HRESULT create_dxgi_factory(ID3D12Device* device, REFIID riid, void** out);

// SDRWhiteLevel of DISPLAYCONFIG_SDR_WHITE_LEVEL (1000 = 80 nits) to nits.
float sdr_white_nits_from_level(unsigned long level);

// Puts back buffers of a device from create_vulkan_device* into a window (bootytrap::VulkanPresenter), for the
// presentation front end the game uses (DXGI or PresentX, still open). Holds a reference to the device.
class WindowPresenter {
public:
    WindowPresenter(IUnknown* device, std::unique_ptr<bootytrap::VulkanPresenter> presenter);
    ~WindowPresenter();
    WindowPresenter(const WindowPresenter&) = delete;
    WindowPresenter& operator=(const WindowPresenter&) = delete;

    // `back_buffer` is a colour texture in D3D12's PRESENT state. sync_interval 0 presents without vsync.
    // S_OK also covers a skipped present while the window is minimised.
    // `src_rect` (when not null) limits the blit to that part of the texture, which is stretched to the window.
    // `tear` (with sync_interval > 0): present in the tearing mode when the swapchain has one (tear_supported()), so a
    // frame that missed its vblank is shown at once; last_present_tore() tells whether that happened.
    HRESULT present(ID3D12Resource* back_buffer, UINT sync_interval, const D3D12_RECT* src_rect = nullptr,
                    bool tear = false);
    // A black frame, nothing read (PresentX with no planes).
    HRESULT present_blank(UINT sync_interval);
    // One or two planes composed (VulkanPresenter::present_planes); `planes` names the textures by ResourceId, so the
    // caller fills it with resource_id(). DXGI_ERROR_UNSUPPORTED for a source the compose pass cannot read.
    HRESULT present_planes(const bootytrap::PresentPlanes& planes, UINT sync_interval, bool tear = false);
    // The swapchain holds HDR10 (ST.2084) values; and a test hook (VulkanPresenter::force_hdr_encoding).
    bool hdr_active() const;
    void force_hdr_encoding(bool on);
    std::uint64_t composed_presents() const;  // presents that went through the compose pass
    // Nits of SDR white the user set in Windows for the output the window is on (DISPLAYCONFIG_SDR_WHITE_LEVEL), or 0 when
    // it cannot be read (no window, no display config, not Windows). Only meaningful while hdr_active().
    float display_sdr_white_nits() const;
    void set_window(HWND window) { window_ = window; }
    bool tear_supported() const;
    bool last_present_tore() const;
    std::uint64_t tear_presents() const;
    // Screenshot support for tests: every presented frame is also copied to host memory (call before presenting).
    bool enable_capture();
    // See VulkanPresenter::set_abort: polled while a present waits for a swapchain image.
    void set_abort(std::function<bool()> abort);
    // See VulkanPresenter::read_back: false after a present skipped while the window is minimised, too.
    bool read_back(std::vector<std::uint8_t>& pixels, VkExtent2D* extent, VkFormat* format);
    VkExtent2D extent() const;
    std::uint64_t presented() const;

private:
    IUnknown* device_;
    HWND window_ = nullptr;
    std::unique_ptr<bootytrap::VulkanPresenter> presenter_;
};

// Whether `device` (from create_vulkan_device*) was created with VK_EXT_swapchain_colorspace on its instance.
bool device_has_swapchain_colorspace(ID3D12Device* device);

// Null when `device` is not a Vulkan device created with presentation, or the window cannot be presented to.
std::unique_ptr<WindowPresenter> create_window_presenter(ID3D12Device* device, HWND window);

// Copies [va, va + size) of a mirrored title-placed buffer from the title's pages into the memory the GPU reads.
void sync_title_mirror(std::uint64_t va, std::uint64_t size);
// The same whatever TITLE_SYNC says: for a read that may be outside the slabs (a title texture the GPU detiles)
void sync_title_mirror_always(std::uint64_t va, std::uint64_t size);
// The window binds (or copies) the mapped pages of [va, va + size) at its next flush, for the GPU to read them there
void note_referenced(std::uint64_t va, std::uint64_t size);
// TITLE_SYNC=auto: whether the title memory syncs run now. They find nothing to copy while all GPU-visible title memory
// is in the slabs (the window shows the title's bytes at their VAs), so they run on every 16th submit only, as a check;
// one that finds a copy to make (note_title_copy) keeps them on for the rest of the run
bool title_sync_now();
void title_sync_begin_submit();
void note_title_copy(const char* why);
// The same for a read with no known size, `cap` bytes from `va`: with BOOTYTRAP_ROOT_VIEW_CLIP only the title memory
// there (cut at the end of its allocation, nothing outside it). `what` and `who` name it in the log of skips.
void sync_title_capped(std::uint64_t va, std::uint64_t cap, const char* what, const char* who = "");
// DEBUG: what the next title-memory syncs on this thread are for (a root view and its pipeline, a table buffer, a
// vertex buffer), named in the "outside the slabs" warning
void set_sync_reason(const char* what, const char* who = "");
// DEBUG: logs how much of the window's bound title memory and of the mirrors submissions read (docs/sparse_gpu_va.md 6).
void residency_report();
// Binds `map` tiles of a sparse title texture (a reserved 2D resource of this layer) to its own device-local tiles and
// unbinds `unmap` tiles, so a WriteToSubresource that follows fills them (docs/sparse_gpu_va.md section 6).
// DEBUG: the title-texture tile pool: bytes allocated in blocks and tiles free in them (quarantined ones count as used)
void title_tile_pool_stats(std::uint64_t& allocated, std::uint64_t& free_tiles);
// DEBUG: live texture memory and counts by how the texture was made (names: what each index is)
void texture_accounting(std::uint64_t (&bytes)[5], std::uint64_t (&count)[5], const char* const*& names);
bool title_tiles(ID3D12Resource* resource, const std::uint32_t* map, std::size_t map_count, const std::uint32_t* unmap,
                 std::size_t unmap_count);
// Whether `resource` is a sparse image of this layer (title_tiles can bind its tiles).
bool sparse_texture(ID3D12Resource* resource);
// The buffers the first `count` descriptors of a table at arena offset `table` name, brought up to date from title
// memory (sync_title_mirror).
void sync_table_buffers(std::uint64_t table, unsigned count);
// A submission's table whose buffer descriptors are decoded: its first `count` descriptors, or with `offsets` only the
// V#s at those byte offsets, the ones its pipelines' buffer instructions load (TABLE_BUFFERS_EXACT)
struct TableBufferScan {
    std::uint64_t table = 0;
    unsigned count = 0;
    bool all = true;
    std::vector<std::uint32_t> offsets;  // sorted, unique; used when !all
};
// The same for every table of a submission at once: a buffer several tables name is brought up to date once
void sync_tables_buffers(std::span<const TableBufferScan> tables);
// DEBUG: the buffers descriptors [first, first + count) of a table name (base, bytes), as the sync decodes them
void table_buffers(std::uint64_t table, unsigned first, unsigned count,
                   std::vector<std::pair<std::uint64_t, std::uint64_t>>& out);
// Whether the title may have written [va, va + size) since the last call for it (rt::xmem::title_written over the
// write watches xmem.cpp adds), registered by main.cpp; without it every copy goes ahead
using WrittenQuery = bool (*)(std::uint64_t va, std::uint64_t size);
void set_written_query(WrittenQuery query);
// One region to write into a texture from CPU memory, as WriteToSubresource takes it (2D: depth pitch unused)
struct TextureWrite {
    UINT subresource;
    D3D12_BOX box;
    const void* data;
    UINT row_pitch;
};
// Writes many regions of one of this layer's textures with one staging buffer and one submission; false when a region
// is invalid or the copy fails
bool write_texture_regions(ID3D12Resource* resource, const TextureWrite* writes, std::size_t count);
// A console-tiled mip for the GPU detiler: subresource `subresource` from the tiled bytes at title VA `va`, laid out as
// rt::xg::gpu_detile says
struct TextureDetile {
    UINT subresource;
    std::uint64_t va;
    std::uint32_t width, height, origin_x, origin_y, tiles_x, log_bytes, four_k;
};
// Detiles them on the GPU into the texture, in one submission (or the thread's next ExecuteCommandLists, as
// write_texture_regions). False when the device has no GPU detiler or a mip does not fit its subresource: the caller
// detiles on the CPU.
bool detile_texture_regions(ID3D12Resource* resource, const TextureDetile* detiles, std::size_t count);
// Between these, on one thread, write_texture_regions queues its copies for that thread's next ExecuteCommandLists
// (first in its batch) instead of waiting for the GPU; the end runs what no batch took, as before
const void* fence_semaphore_of(ID3D12Fence* fence);
void begin_deferred_uploads();
void end_deferred_uploads();
// A title texture fill worker's uploads (title_textures.cpp TitleFillPool): collected instead of run and waited for
// on the staging queue (each wait queued behind the GPU's frame, 56-106 ms while loading, test124, with the
// submission thread waiting for the workers in its drain); the drain's take_worker_uploads puts them first in the
// ExecuteCommandLists batch, as that batch's own fills are
void begin_worker_uploads();
void end_worker_uploads();
void take_worker_uploads();
// BOOTYTRAP_FILL_CHECK: a GPU copy the title recorded into [va, va + size), logged when it overlaps a live array texture
void note_title_gpu_write(const char* what, std::uint64_t va, std::uint64_t size);
// The diagnostic run (diag/diag_log.h): whether a T#'s words are registered as a bindless image (1, 0, -1 without a
// device), and a texture's mip 0 written to `file` with a one-line summary.
int diag_tsharp_status(const std::uint32_t words[8]);
// A descriptor table about to be submitted (console list slots 35/36): its `count` descriptors at arena VA `table`
// are copied from the title-placed heap holding them, whose CPU half the title writes. Nothing for a heap in the arena.
void sync_table_descriptors(std::uint64_t table, std::uint32_t count);
// BOOTYTRAP_HEAP_DIFF=1: every 300th submit, the placed heaps' slots whose title bytes differ from
// the arena's, by MiB of the heap; descriptors the title writes without the layer show up there.
void diff_placed_heaps();
// The descriptors a table parameter of `signature` reaches (RootArgumentLayout), or 0 when not known.
std::uint32_t root_table_descriptors(ID3D12RootSignature* signature, unsigned parameter);
// Whether `parameter` of `signature` is a root CBV/SRV/UAV; true when the signature's layout is not known.
bool root_view_parameter(ID3D12RootSignature* signature, unsigned parameter);
// The user-data dword (the shaders' user SGPR) a table parameter's pointer is in, at the compute or graphics bind
// point; ~0u when the parameter is not a table.
std::uint32_t root_table_user_sgpr(ID3D12RootSignature* signature, unsigned parameter, bool compute);
// The user SGPR after the root arguments, where the bound resource heap's VA goes (heap_pointer); ~0u when unknown.
std::uint32_t root_heap_user_sgpr(ID3D12RootSignature* signature, bool compute);
// DEBUG: "N params: p0 table@s4 p1 constantsx3@s5 ..." at the compute or graphics bind point.
std::string root_signature_summary(ID3D12RootSignature* signature, bool compute);
// How far a pipeline's shaders read into the table each user SGPR points at, in bytes (-1: an offset known only at
// run time, 0: none); false when not known (no library entries, or an index without table_extents).
bool pipeline_table_extents(const void* pipeline, std::array<std::int32_t, 32>& out);
// Where a pipeline's buffer instructions take their V#s in each user SGPR's table (the index's table_buffers, merged
// over its stages): byte offsets, sorted; a bit in `all` where every descriptor has to be decoded (an offset known only
// at run time, a stage without the field, a V# not traced). Null when the pipeline is not known.
struct PipelineTableBuffers {
    std::array<std::vector<std::uint32_t>, 32> offsets;
    std::uint32_t all = 0;
};
std::shared_ptr<const PipelineTableBuffers> pipeline_table_buffers(const void* pipeline);
// The user SGPRs any stage of the pipeline reads, a bit each; false when a stage's index entry does not say
bool pipeline_user_sgprs_read(const void* pipeline, std::uint32_t& mask);
// The first user SGPR root parameter `parameter` occupies, of any type; ~0u for none
std::uint32_t root_parameter_user_sgpr(ID3D12RootSignature* signature, unsigned parameter, bool compute);
// A compute pipeline's thread-group size (the index's local_size), for console dispatches that count threads (list
// slot 80 with USE_THREAD_DIMENSIONS); false when not known.
void note_local_size(std::uintptr_t id, const std::array<std::uint32_t, 3>& size, bool thread_limit);
// `thread_limit`: the module was translated with --thread-limit, so it can run partial groups (dispatch_threads)
// The shader entry names of one of this layer's pipelines (empty for another object), for diagnostics.
std::string pipeline_stage_names(void* pipeline);
std::string pipeline_depth_summary(void* pipeline);
// Whether a pipeline's pixel shader writes memory others can see (stores, image writes, atomics); true when unknown
bool pipeline_pixel_side_effects(void* pipeline);
bool pipeline_local_size(const void* pipeline, std::array<std::uint32_t, 3>& out, bool* thread_limit = nullptr);
void note_table_extents(std::uintptr_t id, const std::vector<const bootytrap::ShaderEntry*>& entries);
// Committed memory the GPU reads at its own address (the window binds referenced title CPU pages above 4 GiB): the
// console lists' upload allocator (list slot 148) hands it out. A multiple of 64 KiB; null when none is left.
// A buffer UAV descriptor for `width` bytes at console VA `va`, with no resource behind it (console device slot 71):
// the V# CreateUnorderedAccessView would write for a buffer there. False, writing nothing, for a view it cannot express.
bool write_buffer_uav_at(const D3D12_UNORDERED_ACCESS_VIEW_DESC& desc, std::uint64_t va, std::uint64_t width,
                         D3D12_CPU_DESCRIPTOR_HANDLE destination);
// BOOTYTRAP_RAW_DESCRIPTORS: the synthetic T# naming the view whose RADV descriptor is at `slot`, for CPU decoders
// (UAV clears); false when the slot holds something else
bool raw_synthetic_words(ID3D12Resource* resource, std::uintptr_t slot, std::array<std::uint32_t, 8>& out);
// BOOTYTRAP_RETIRED_KEYS_ALIAS: the T#s of a released title texture find its replacement at the same address (their
// image addresses out). False when either is not a layer texture or the replacement has no matching view yet.
bool alias_retired_texture(ID3D12Resource* old_resource, ID3D12Resource* replacement, std::uint64_t& old_address,
                           std::uint64_t& new_address);
// The address a layer texture's T#s name it by (0 for anything else): ties a T# in a dump to its texture.
std::uint64_t image_address_of(ID3D12Resource* resource);
void* title_upload_block(std::size_t bytes);
// A graphics pipeline stream's input layout (copied; `names` own the semantic names), false for compute or a stream
// that does not parse: the console list's RECTLIST expansion needs it for slot-86 pipelines (draw_rects).
bool stream_input_layout(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, std::vector<D3D12_INPUT_ELEMENT_DESC>& elements,
                         std::vector<std::string>& names);
void release_title_upload_block(void* block, std::size_t bytes);
// Upload blocks (list slot 148) a list recorded into `allocator` used: given back when that allocator is Reset or
// destroyed, when the GPU is done with every list recorded there, not at the list's own Reset (h14: the BVH
// builder's upload buffer, given back at list Reset, held another dispatch's root arguments when LeafRehydration
// ran). False, keeping nothing, when `allocator` is not one of this layer's.
bool retire_upload_blocks(ID3D12CommandAllocator* allocator, void* block, std::size_t bytes);
void forget_table_extents(std::uintptr_t id);
bool diag_dump_resource(ID3D12Resource* resource, const std::string& file, std::string& summary,
                        unsigned subresource = 0);
// The resource a T# names by its image address (Resource::image_address), with a reference; null when none
ID3D12Resource* diag_image_resource(std::uint64_t image_address);
// The alpha reflection sky fallback's radiance UAV, with a reference, or null if its T# cannot be resolved.
ID3D12Resource* diag_alpha_reflection_radiance(std::uint32_t table);
// Set while device slot 57 creates a console pipeline: the graphics pipeline made on this thread takes its attachment
// formats from the targets each draw binds (bootytrap::GraphicsPipeline::formats_from_targets).
extern thread_local bool t_formats_from_targets;
// Set while a pipeline with the depth-bounds test is made (a console pipeline's DB_DEPTH_CONTROL bit 3, a stream's
// DepthBoundsTestEnable): the pipeline takes the list's bounds per draw (GraphicsPipeline::depth_bounds)
extern thread_local bool t_depth_bounds;

// Xbox's CreateDerivedGraphicsPipelineStateX extensions. The console device proxy holds these while it builds the
// corresponding Vulkan pipeline; the base D3D12 description cannot represent per-face stencil masks or the Xbox-only
// pixel/depth options.
struct XboxPixelShaderOptions {
    std::uint32_t per_sample_iteration = 0;
    std::uint32_t z_order = 0;
    std::uint32_t texkill = 0;
    std::uint32_t exec_on_hier_fail = 0;
    std::uint32_t exec_on_noop = 0;
    std::uint32_t depth_before_shader = 0;
    std::uint32_t conservative_z_export = 0;
    std::uint32_t out_of_order_rasterization = 0;
};
struct XboxDepthStencilOptions {
    std::uint32_t back_face_disable = 0;
    std::uint32_t depth_bounds_disable = 0;
    std::uint32_t color_writes_on_depth_fail_enable = 0;
    std::uint32_t color_writes_on_depth_pass_disable = 0;
    std::uint8_t stencil_read_mask_back = 0;
    std::uint8_t stencil_write_mask_back = 0;
    std::uint8_t stencil_test_ref_value_front = 0;
    std::uint8_t stencil_test_ref_value_back = 0;
    std::uint8_t stencil_op_ref_value_front = 0;
    std::uint8_t stencil_op_ref_value_back = 0;
};
struct XboxGraphicsShaderLimits {
    std::uint32_t values[15]{};
};
struct XboxTessellationParameters {
    std::uint32_t patches_per_threadgroup = 0;
    float tessellation_factor_threshold = 0;
    std::uint32_t ds_wave_threshold = 0;
};
struct XboxDerivedPsoState {
    bool has_pixel_shader_options = false;
    XboxPixelShaderOptions pixel_shader_options{};
    bool has_depth_stencil_options = false;
    XboxDepthStencilOptions depth_stencil_options{};
    bool has_graphics_shader_limits = false;
    XboxGraphicsShaderLimits graphics_shader_limits{};
    bool has_tessellation_parameters = false;
    XboxTessellationParameters tessellation_parameters{};
};
extern thread_local XboxDerivedPsoState t_xbox_derived_pso_state;

// Where each root parameter's arguments go in the 32 user-data dwords the translated shaders read (docs section
// 3.5). Built when a Vulkan device creates the root signature. A signature can be bound at either bind point, so it
// carries both layouts:
//   - graphics: rt::rootsig::pack() (from s0, two dwords per table; D3D-448 keeps it until per-stage user-data windows
//     exist, because a mesh shader (s16) and a pixel shader (s8) share one push-constant block);
//   - compute: rt::rootsig::pack_stage(Stage::Compute), the measured console layout (from s4, one dword per table).
// A layout that refuses the signature is marked unusable; binding the signature there invalidates the list.
struct RootArgumentLayout {
    struct Parameter {
        rt::rootsig::ParamType type;
        std::uint32_t user_offset;     // graphics: first dword; unused for a parameter with no dwords
        std::uint32_t constant_count;  // constants only
        std::uint32_t compute_offset = rt::rootsig::kNoSgpr;  // compute: first user SGPR
        // compute, a parameter in the console's spill array (no SGPRs): its first dword in the spilled part, which the
        // argument array behind s[0:1] has right after the placed parameters' dwords
        std::uint32_t spill_offset = rt::rootsig::kNoSgpr;
        // A table: how many descriptors from its start its ranges reach (an unbounded range counts
        // kUnboundedTableDescriptors), the bytes copied from a title-placed heap when the table is submitted.
        std::uint32_t table_descriptors = 0;
    };
    static constexpr std::uint32_t kUnboundedTableDescriptors = 4096;
    std::vector<Parameter> parameters;
    bool graphics_ok = true;
    bool compute_ok = true;
    bool graphics_console = false;  // user_offset is the console layout (from s8, one dword per table)
    // The user SGPR after the placed parameters, per bind point (kNoSgpr when not known): the console passes the bound
    // CBV/SRV/UAV heap's 32-bit VA there, which shaders indexing the heap directly read (sp72/sp73: s6, s7, s10 read
    // as a dynamically indexed table, never written, so the GPU read descriptors at VA 0 and faulted).
    std::uint32_t compute_end = rt::rootsig::kNoSgpr;
    std::uint32_t graphics_end = rt::rootsig::kNoSgpr;
    std::uint32_t compute_spill_dwords = 0;  // the spilled parameters' dwords (spill_offset)
};

// For the command list: the argument layout of a root signature from a Vulkan device, and the id it records for a
// compute pipeline state (0: not a compute PSO of a Vulkan device).
const RootArgumentLayout* root_signature_layout(ID3D12RootSignature* signature);
std::uintptr_t compute_pipeline_id(ID3D12PipelineState* pipeline);
// Starts a compute pipeline's compile when a list sets it, ahead of the batch that dispatches it
void prefetch_compute_pipeline(ID3D12PipelineState* pipeline);
std::uintptr_t graphics_pipeline_id(ID3D12PipelineState* pipeline);
// What each stage of a Vulkan device's PSO asked for (d3d12/com/subgroup_size.h), in creation order; null for another PSO.
const std::vector<bootytrap::SubgroupRequest>* pipeline_subgroup_requests(ID3D12PipelineState* pipeline);

// The size of every descriptor slot (GetDescriptorHandleIncrementSize), for handle ranges.
inline constexpr UINT descriptor_size = 32;

// ExecuteCommandLists returns void; this is what the last call on the queue did.
bootytrap::ReplayResult last_execute_result(ID3D12CommandQueue* queue);

// True when the current thread or process token has SeIncreaseBasePriorityPrivilege enabled (or the test override
// forces it), which D3D12 requires for D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME.
bool has_global_realtime_privilege();
// Test override for has_global_realtime_privilege(): -1 queries the token (default), 0 forces denied, 1 forces granted.
void set_global_realtime_privilege_override_for_test(int state);

// The front/back stencil references last recorded by ID3D12GraphicsCommandList8::OMSetFrontAndBackStencilRef on
// `list`. The values are kept for the future pipeline path, which is what would apply them. False when `list` is
// not one of this module's command lists.
bool front_back_stencil_ref(ID3D12GraphicsCommandList8* list, UINT& front, UINT& back);

// The console list's Wait32/64BitValueX and Write32/64BitValueX, recorded on `list`: the queue submitting the list
// waits on and signals the label's semaphore (VulkanQueue::execute_split, label_wait.h). False when `list` is not one
// of this module's command lists.
bool label_wait(ID3D12GraphicsCommandList* list, const bootytrap::LabelWait& wait);
bool label_write(ID3D12GraphicsCommandList* list, const bootytrap::LabelWrite& write);
// A dispatch of `groups` whose lanes past `threads` start inactive (a module translated with --thread-limit reads the
// counts from push-constant dwords 36..38): the console's partial thread groups. False when `list` is not one of this
// module's command lists.
bool dispatch_threads(ID3D12GraphicsCommandList* list, std::array<UINT, 3> groups, std::array<std::uint32_t, 3> threads);

// The console list's CopyMemoryX: `size` bytes from console VA `src_va` to `dst_va`, recorded on `list` (no PC
// method copies by address). False when `list` is not one of this module's command lists.
bool copy_memory(ID3D12GraphicsCommandList* list, std::uint64_t dst_va, std::uint64_t src_va, std::uint64_t size);
// The console's OMSetSampleMaskX: the quad mask this layer's list gives its draws until the next pipeline
bool set_quad_sample_mask(ID3D12GraphicsCommandList* list, std::uint64_t mask);
// OMSetDepthBounds on one of this layer's lists (console OMSetDepthBoundsX); false for another list
bool set_depth_bounds(ID3D12GraphicsCommandList* list, float min, float max);

// A copy of the commands `list` has recorded so far, for tests of what a bundle puts into its parent. False when
// `list` is not one of this module's command lists.
bool recorded_commands(ID3D12GraphicsCommandList* list, std::vector<bootytrap::Command>& commands);

inline bootytrap::ResourceId resource_id(const ID3D12Resource* resource) {
    return reinterpret_cast<bootytrap::ResourceId>(resource);
}

// A query heap's ID in the command-list IR and the VulkanContext: its pointer value, as for resources.
inline bootytrap::QueryHeapId query_heap_id(const ID3D12QueryHeap* heap) {
    return reinterpret_cast<bootytrap::QueryHeapId>(heap);
}

}  // namespace rt::d3d12
