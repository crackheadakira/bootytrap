// A Vulkan-backed ID3D12Device (PC ABI) for the Xbox-ABI device proxy (d3d12_xs_device.cpp) to forward to.
// Implemented: queues, allocators, command lists, fences, descriptor heaps, render-target and depth-stencil views,
// committed buffers and textures (1D, 1D arrays, 2D, multisampled 2D, 3D) and their 1/2/3 variants, allocation
// info, CPU texture copies (WriteToSubresource/ReadFromSubresource), query heaps, a few feature queries. Everything else is a
// generated stub that reports itself once. See docs/d3d12_vulkan.md section 4.1/4.2 for what each answer means and
// what is still open.
#include <cstring>
#include "diag/tracy.h"
#include "os/handle.h"
#include "os/vm.h"
#include "vulkan/host_time_domain.h"
#include "d3d12/vk/device.h"
#include "os/thread.h"
#include "diag/tracy_gpu.h"

namespace rt::d3d12 {
namespace vkd {
static_assert(sizeof(bootytrap::TargetView) <= kDescriptorSize);

// A refusal or approximation: counted every time (bootytrap::errors), printed the first time
void log_once(const char* what, int value) {
    const std::string key = std::string(what) + " " + std::to_string(value);
    bootytrap::log::once("d3d12", key, key, true);
}

// A query heap: one VkQueryPool, registered with the context so that lists can resolve it by ID
// (docs/d3d12_vulkan.md section 4.6). Occlusion heaps hold both OCCLUSION and BINARY_OCCLUSION queries; timestamp
// and copy-queue timestamp heaps are timestamp pools; pipeline-statistics heaps count all eleven Vulkan
// statistics, whose result order is the field order of D3D12_QUERY_DATA_PIPELINE_STATISTICS. Stream-output
// statistics heaps have no pool: without stream output every such query is zero.
class QueryHeap final
    : public Child<QueryHeap, ID3D12QueryHeapStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                   ID3D12QueryHeap> {
public:
    // {6e2b9a41-d83c-4f17-b5e9-0a7c3d1f8b62}
    static constexpr GUID kTag{0x6e2b9a41, 0xd83c, 0x4f17, {0xb5, 0xe9, 0x0a, 0x7c, 0x3d, 0x1f, 0x8b, 0x62}};

    explicit QueryHeap(DeviceState& device) : device_(device) {}

    ~QueryHeap() override {
        if (!registered_) return;
        device_.context->remove_query_pool(id());
        if (pool_) device_.context->vk.vkDestroyQueryPool(device_.info.device, pool_, nullptr);
    }

    bootytrap::QueryHeapId id() const { return query_heap_id(this); }

    HRESULT create(const D3D12_QUERY_HEAP_DESC& desc) {
        namespace h = bootytrap::d3d12_query_heap;
        auto& vk = device_.context->vk;
        if (!vk.vkCreateQueryPool || !vk.vkDestroyQueryPool) return E_NOTIMPL;
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryCount = desc.Count;
        switch (desc.Type) {
        case h::occlusion: info.queryType = VK_QUERY_TYPE_OCCLUSION; break;
        case h::timestamp:
        case h::copy_queue_timestamp:
            if (!(device_.context->timestamp_period() > 0)) {
                log_once("timestamp query heap: the queue writes no timestamps; type", desc.Type);
                return E_NOTIMPL;
            }
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            break;
        case h::so_statistics:
            // The layer has no stream output: a graphics PSO with StreamOutput entries is refused (E_NOTIMPL) and
            // SOSetTargets is not implemented, so no primitive ever reaches a stream and every query of this heap
            // counts 0 written and 0 needed. That needs no Vulkan pool: Begin/EndQuery run nothing and a resolve fills zeros. When stream
            // output lands, this becomes a VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT pool (D3D-302).
            return register_pool(desc);
        case h::pipeline_statistics:
            if (!device_.info.pipeline_statistics_query) {
                log_once("pipeline-statistics query heap: pipelineStatisticsQuery not enabled; type", desc.Type);
                return E_NOTIMPL;
            }
            info.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
            info.pipelineStatistics = kPipelineStatistics;
            break;
        default:
            // Video decode and mesh-shader statistics (PIPELINE_STATISTICS1) have no path yet.
            log_once("query heap type not supported:", desc.Type);
            return E_NOTIMPL;
        }
        if (vk.vkCreateQueryPool(device_.info.device, &info, nullptr, &pool_) != VK_SUCCESS) {
            pool_ = VK_NULL_HANDLE;
            return E_OUTOFMEMORY;
        }
        return register_pool(desc);
    }

private:
    HRESULT register_pool(const D3D12_QUERY_HEAP_DESC& desc) {
        bootytrap::QueryPool pool{};
        pool.pool = pool_;
        pool.heap_type = desc.Type;
        pool.count = desc.Count;
        pool.precise = device_.info.occlusion_query_precise;
        pool.ended.assign(desc.Count, false);
        device_.context->add_query_pool(id(), pool);
        registered_ = true;
        return S_OK;
    }

    // VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_VERTICES_BIT through COMPUTE_SHADER_INVOCATIONS_BIT (0x1-0x400):
    // IAVertices, IAPrimitives, VSInvocations, GSInvocations, GSPrimitives, CInvocations, CPrimitives,
    // PSInvocations, HSInvocations (patches), DSInvocations, CSInvocations.
    static constexpr VkQueryPipelineStatisticFlags kPipelineStatistics = 0x7ff;
    static_assert(sizeof(D3D12_QUERY_DATA_PIPELINE_STATISTICS) == 11 * sizeof(UINT64));

    DeviceState& device_;
    VkQueryPool pool_ = VK_NULL_HANDLE;  // null for a stream-output heap (no Vulkan query behind it)
    bool registered_ = false;            // added to the context, so removed from it on destruction
};

Device::Device(const VulkanDeviceInfo& info) {
    // Every Vulkan device serves Xbox device slot 133, whichever entry made it: create_vulkan_device and the
    // standalone device bootytrap --run uses both come through here (found in review: registering only in
    // create_vulkan_device left the retail path without it).
    rt::d3d12_xs::set_placed_at_va_handler(&create_buffer_at_host_address);
    rt::d3d12_xs::set_title_va_handler(&set_resource_title_va);
    state_.info = info;
    library_preload_ = std::thread([this] { rt::os::name_this_thread("bt-vk-preload"); state_.library(); });
    queue_users_.resize(info.command_queues.size(), 0);
    compute_users_.resize(info.compute_queues.size(), 0);
    copy_users_.resize(info.copy_queues.size(), 0);
    for (std::uint32_t f : {info.queue_family, info.compute_family, info.copy_family})
        if (f != UINT32_MAX && std::find(state_.families.begin(), state_.families.end(), f) == state_.families.end())
            state_.families.push_back(f);
    const auto get_device = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        info.get_instance_proc(info.instance, "vkGetDeviceProcAddr"));
    state_.format_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceFormatProperties"));
    state_.image_format_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceImageFormatProperties"));
    state_.image_format_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceImageFormatProperties2"));
    if (!state_.image_format_properties2) {
        state_.image_format_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceImageFormatProperties2KHR"));
    }
    const auto memory_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceMemoryProperties"));
    const auto device_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"));
    const auto queue_families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    if (!get_device || !state_.format_properties || !state_.image_format_properties || !memory_properties ||
        !device_properties || !queue_families)
        return;
    state_.r9g9b9e5_uav_emulated = state_.probe_r9g9b9e5_uav_emulation();
    r32_uint_e5_views.store(state_.r32_uint_lists_e5(), std::memory_order_relaxed);
    memory_properties(info.physical, &state_.memory);
    {
        const bool sysmem = sw::get(sw::UPLOAD_SYSMEM);
        state_.upload_in_vram = bootytrap::resizable_bar(state_.memory) && !sysmem;
        BT_INFO("d3d12", "upload heaps in %s\n",
                     state_.upload_in_vram ? "VRAM (DEVICE_LOCAL | HOST_VISIBLE, Resizable BAR)"
                     : sysmem             ? "system memory (BOOTYTRAP_UPLOAD_SYSMEM)"
                                          : "system memory (no Resizable BAR)");
    }
    for (const char* name : {"vkGetDeviceImageMemoryRequirements", "vkGetDeviceImageMemoryRequirementsKHR"})
        if (!state_.image_requirements)
            state_.image_requirements =
                reinterpret_cast<PFN_vkGetDeviceImageMemoryRequirements>(get_device(info.device, name));

    if (info.physical && info.get_instance_proc) {
        const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"));
        if (get_props) {
            VkPhysicalDeviceProperties props{};
            get_props(info.physical, &props);
            state_.pso_identity.vendor = props.vendorID;
            state_.pso_identity.device = props.deviceID;
            state_.pso_identity.driver = props.driverVersion;
            std::memcpy(state_.pso_identity.cache_uuid, props.pipelineCacheUUID, VK_UUID_SIZE);
            if (state_.info.max_push_constants_size == 0) {
                state_.info.max_push_constants_size = props.limits.maxPushConstantsSize;
                state_.info.push_constants_need_fallback = (state_.info.max_push_constants_size < 144);
            }
            // The counts D3D12 offers with no outputs are the target-independent-rasterization ones: 1, 4, 8
            // and 16 (ForcedSampleCount is 0, 1, 4, 8 or 16; DirectX-Specs VulkanOn12.md "Sample-frequency MSAA
            // with no render targets bound": a driver reports at least 0b11101). 2x is not one of them, though
            // framebufferNoAttachmentsSampleCounts has it on every GPU here; reporting it would offer a count the
            // PC runtime refuses (its hosts report 0x1d).
            constexpr VkSampleCountFlags kD3D12SampleCounts =
                VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT | VK_SAMPLE_COUNT_16_BIT;
            state_.no_output_sample_counts =
                static_cast<UINT>(props.limits.framebufferNoAttachmentsSampleCounts & kD3D12SampleCounts);
        }
        if (const auto get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
                info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2"))) {
            VkPhysicalDeviceDepthStencilResolveProperties resolve{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES};
            VkPhysicalDeviceConservativeRasterizationPropertiesEXT conservative{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT};
            if (info.conservative_rasterization) resolve.pNext = &conservative;
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &resolve};
            get_props2(info.physical, &props);
            state_.conservative_raster_tier = D3D12_CONSERVATIVE_RASTERIZATION_TIER(bootytrap::conservative_raster::tier(
                info.conservative_rasterization, props.properties.limits.subPixelPrecisionBits,
                conservative.primitiveOverestimationSize, conservative.degenerateTrianglesRasterized == VK_TRUE,
                conservative.fullyCoveredFragmentShaderInputVariable == VK_TRUE, info.inner_coverage_abi));
            state_.conservative_post_depth_coverage = conservative.conservativeRasterizationPostDepthCoverage == VK_TRUE;
            state_.depth_resolve_modes = resolve.supportedDepthResolveModes;
            state_.stencil_resolve_modes = resolve.supportedStencilResolveModes;
            const bootytrap::ArenaLimits limits = bootytrap::query_arena_limits(get_props2, info.physical);
            if (!state_.info.max_buffer_size) state_.info.max_buffer_size = limits.max_buffer_size;
            if (!state_.info.max_memory_allocation_size)
                state_.info.max_memory_allocation_size = limits.max_allocation_size;
        }
    }

    state_.context = std::make_unique<bootytrap::VulkanContext>(get_device, info.device,
                                                              info.separate_depth_stencil_layouts,
                                                              info.conditional_rendering, info.ray_tracing,
                                                              info.xdxr_acceleration_structures &&
                                                                  info.buffer_device_address);
#if defined(TRACY_ENABLE)
    bootytrap::tracy_gpu::setup(info.instance, info.physical, info.device, info.get_instance_proc, get_device,
                                info.host_query_reset, info.calibrated_timestamps);
#endif
    bootytrap::memory_report::install(state_.context->vk.vkAllocateMemory, state_.context->vk.vkFreeMemory,
                                      state_.memory);
    if (sw::get(sw::ASYNC_SUBMIT)) {
        state_.context->holds().set_async(true);
        BT_INFO("d3d12", "async submit: ExecuteCommandLists are recorded and submitted on the submit thread\n");
    }
    if (info.physical && state_.format_properties) {
        state_.context->set_color_attachment_format(
            [physical = info.physical, get_props = state_.format_properties](VkFormat format) {
                VkFormatProperties properties{};
                get_props(physical, format, &properties);
                return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
            });
    }
    if (sw::get(sw::WINDOW) && state_.context->loaded())
        create_window();
    if (info.buffer_device_address && state_.context->loaded() && !create_arena())
        BT_WARN("d3d12", "the GPU address arena could not be created\n");
    if (!state_.window.buffers.empty()) attach_window();
    if (info.conditional_rendering) {
        const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"));
        const auto families = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
        if (properties && families) {
            VkPhysicalDeviceProperties limits{};
            properties(info.physical, &limits);
            std::uint32_t count = 0;
            families(info.physical, &count, nullptr);
            std::vector<VkQueueFamilyProperties> queues(count);
            families(info.physical, &count, queues.data());
            if (info.copy_family < count && !(queues[info.copy_family].queueFlags & VK_QUEUE_COMPUTE_BIT))
                state_.context->set_transfer_only_family(info.copy_family);
            if (info.queue_family < count && (queues[info.queue_family].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                state_.context->configure_predication(get_device, state_.memory, limits.limits.maxStorageBufferRange, info.queue_family);
                if (info.storage_buffer_8bit) state_.context->configure_predicated_copy(get_device, limits.limits);
            }
        }
    }
    if (info.host_image_copy) load_host_image_copy(get_device);
    if (info.host_pointer_alignment)
        state_.get_host_pointer_properties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
            get_device(info.device, "vkGetMemoryHostPointerPropertiesEXT"));
    // Depth <-> colour copies are staged through scratch buffers (vulkan_scratch.h), on every GPU.
    state_.context->enable_copy_scratch(get_device, [this](const VkMemoryRequirements& requirements) {
        const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::device);
        return state_.allocate(requirements, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    });
    if (info.buffer_device_address && info.physical && info.get_instance_proc) {
        if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"))) {
            VkPhysicalDeviceProperties props{};
            get_props(info.physical, &props);
            state_.context->configure_counted_dispatch(get_device, state_.memory, props.limits);
            if (sw::get(sw::GPU_DETILE)) state_.context->configure_title_detile(get_device, props.limits);
        }
    }
    // The copies of a D24 texture stored as D32 convert on the GPU (vulkan_depth24.h), and so do the copies of
    // a 96-bit texture, which every GPU stores as RGBA32 (D3D-62): the converter is there whether or not the
    // GPU has a native D24_UNORM_S8_UINT. It costs nothing until a copy needs it (its pipeline is made on the
    // first job, and a queue takes the tracker lock for it only when a list has such a copy).
    {
        std::uint64_t max_storage_range = 1u << 27;  // the least Vulkan allows, if the limit cannot be read
        if (info.physical && info.get_instance_proc) {
            if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                    info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties"))) {
                VkPhysicalDeviceProperties props{};
                get_props(info.physical, &props);
                max_storage_range = props.limits.maxStorageBufferRange;
            }
        }
        state_.context->enable_depth24(get_device, [this](const VkMemoryRequirements& requirements) {
            const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::device);
            return state_.allocate(requirements, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }, max_storage_range);
    }
    if (info.bindless && state_.context->loaded() && !create_bindless(get_device))
        BT_WARN("d3d12", "the bindless set 0 could not be created\n");
    query_luid_and_clock(get_device);
    // Timestamps: what the one VkQueue every D3D12 queue submits to can write.
    VkPhysicalDeviceProperties properties{};
    device_properties(info.physical, &properties);
    state_.max_sampler_lod_bias = properties.limits.maxSamplerLodBias;
    std::uint32_t family_count = 0;
    queue_families(info.physical, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    queue_families(info.physical, &family_count, families.data());
    if (info.queue_family < family_count) {
        const auto& family = families[info.queue_family];
        if (family.timestampValidBits)
            state_.context->set_timestamp_period(properties.limits.timestampPeriod);
        // MoltenVK (1.4.2 and 1.4.3 measured) resolves a timestamp before the write that precedes it lands, unless
        // something orders the two (docs/d3d12_vulkan.md section 4.6).
        const auto get_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            info.get_instance_proc ? info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2")
                                   : nullptr);
        if (family.timestampValidBits && get_props2) {
            VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
            get_props2(info.physical, &props);
            if (driver.driverID == VK_DRIVER_ID_MOLTENVK) {
                state_.context->set_order_timestamp_copies(true);
                log_once("timestamp resolves wait for the timestamps before them (MoltenVK); driver",
                         int(driver.driverID));
            }
        }
        if (family.queueFlags & VK_QUEUE_COMPUTE_BIT)
            state_.context->set_occlusion_resolve_memory(state_.memory);
    }

    if (info.debug_utils) {
        bootytrap::DebugLabelFunctions labels;
        const auto load = [&](auto& f, const char* name) {
            f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(info.get_instance_proc(info.instance, name));
        };
        load(labels.cmd_insert, "vkCmdInsertDebugUtilsLabelEXT");
        load(labels.cmd_begin, "vkCmdBeginDebugUtilsLabelEXT");
        load(labels.cmd_end, "vkCmdEndDebugUtilsLabelEXT");
        load(labels.queue_insert, "vkQueueInsertDebugUtilsLabelEXT");
        load(labels.queue_begin, "vkQueueBeginDebugUtilsLabelEXT");
        load(labels.queue_end, "vkQueueEndDebugUtilsLabelEXT");
        state_.context->enable_debug_labels(labels);
        if (!state_.context->debug_labels())
            BT_INFO("d3d12", "VK_EXT_debug_utils entry points missing; debug markers are off\n");
    }

    const bool sparse_aliasing = state_.context->vk.vkQueueBindSparse && info.features.sparseBinding &&
        info.features.sparseResidencyAliased && properties.sparseProperties.residencyNonResidentStrict &&
        info.queue_family < family_count && (families[info.queue_family].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT);
    state_.sparse_image_tiles = sparse_aliasing && info.features.sparseResidencyImage2D &&
                                state_.context->vk.vkGetImageSparseMemoryRequirements;
    if (sparse_aliasing && (state_.arena.memory || state_.arena.lazy) && info.features.sparseResidencyBuffer) {
        auto& vk = state_.context->vk;
        const auto sparse_info = state_.sparse_buffer_info(bootytrap::tile_size_in_bytes);
        VkBuffer sample = VK_NULL_HANDLE;
        if (vk.vkCreateBuffer(info.device, &sparse_info, nullptr, &sample) == VK_SUCCESS) {
            VkMemoryRequirements requirements{};
            vk.vkGetBufferMemoryRequirements(info.device, sample, &requirements);
            vk.vkDestroyBuffer(info.device, sample, nullptr);
            if (!(bootytrap::tile_size_in_bytes % requirements.alignment))
                state_.sparse_buffer_memory_types = requirements.memoryTypeBits;
        }
    }

    if (warm_fspx_on()) warm_fspx_pipelines(state_);
    probe_spin_dispatch(state_);
    probe_fspx_dispatch(state_);
}

bool Device::create_bindless(PFN_vkGetDeviceProcAddr get_device) {
    bootytrap::BindlessFeatures features{};
    features.update_after_bind = true;  // VulkanDeviceInfo::bindless promises it
    features.partially_bound = state_.info.bindless_partially_bound;
    features.image_int64 = state_.info.image_int64_atomics;
    const auto get_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceProperties2"));
    if (get_properties) {
        VkPhysicalDeviceVulkan12Properties indexed{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
        VkPhysicalDeviceVulkan11Properties v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &indexed};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &v11};
        get_properties(state_.info.physical, &properties);
        features.ms_samples = {VK_SAMPLE_COUNT_4_BIT, state_.ms_fallback_samples(VK_FORMAT_R32_UINT),
                               state_.ms_fallback_samples(VK_FORMAT_R32_SINT)};
        // Past maxPerSetDescriptors, ask the driver about the grown layout (D3D-219: Intel's Xe-LP reports 6159).
        const auto layout_support = reinterpret_cast<PFN_vkGetDescriptorSetLayoutSupport>(
            get_device(state_.info.device, "vkGetDescriptorSetLayoutSupport"));
        std::function<bool(const bootytrap::BindlessFeatures&)> layout_supported;
        // MoltenVK's vkGetDescriptorSetLayoutSupport compares every layout with maxPerSetDescriptors (1212, the
        // limit without argument buffers) and rejects even 1212 itself, while it creates and samples a 65536-image,
        // 4096-sampler update-after-bind set correctly (docs/d3d12_vulkan.md section 5). There size_bindings'
        // per-type update-after-bind limits, which MoltenVK takes from Metal's argument-buffer limits, decide.
        VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 driver_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
        get_properties(state_.info.physical, &driver_properties);
        if (driver.driverID == VK_DRIVER_ID_MOLTENVK)
            layout_supported = [](const bootytrap::BindlessFeatures&) { return true; };
        else if (layout_support)
            layout_supported = [&](const bootytrap::BindlessFeatures& candidate) {
                const bootytrap::bindless::SetLayout layout(candidate);
                VkDescriptorSetLayoutSupport support{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT};
                layout_support(state_.info.device, &layout.info, &support);
                return support.supported == VK_TRUE;
            };
        if (!bootytrap::bindless::size_bindings(features, properties.properties.limits, v11, indexed,
                                              layout_supported))
            BT_INFO("d3d12", "the device's descriptor limits are below the bindless set's default "
                                 "sizes; it holds less\n");
    }
    namespace b = bootytrap::bindless;
    BT_INFO("d3d12", "bindless set: %u 2D images, %u samplers, %u 2D-array, %u 3D, %u 1D, "
                         "%u storage indices in 2D\n",
                 features.counts[b::sampled_binding(bootytrap::ImageDimension::dim_2d)],
                 features.counts[b::sampler_binding],
                 features.counts[b::sampled_binding(bootytrap::ImageDimension::dim_2d_array)],
                 features.counts[b::sampled_binding(bootytrap::ImageDimension::dim_3d)],
                 features.counts[b::sampled_binding(bootytrap::ImageDimension::dim_1d)],
                 features.counts[b::storage_binding(bootytrap::ImageDimension::dim_2d, 0)]);
    // D3D12 promises a shader holds a full shader-visible sampler heap. Past this many distinct S#s, CreateSampler
    // logs that the array is full and a shader reads the fallback (clamping) sampler.
    if (features.counts[b::sampler_binding] < D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE + 1)
        BT_INFO("d3d12", "the bindless set holds fewer samplers than a full shader-visible "
                             "sampler heap (%u of %u besides the fallback): its limits or "
                             "vkGetDescriptorSetLayoutSupport allow no more\n",
                     features.counts[b::sampler_binding] - 1, unsigned(D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE));
    state_.bindless = std::make_unique<bootytrap::BindlessSet>(get_device, state_.info.device, state_.memory, features);
    if (!state_.bindless->ok() || !state_.context->vk.vkCreateSampler) {
        state_.bindless.reset();
        return false;
    }
    state_.context->set_bindless_release(
        [](void* user, std::uint32_t dim, std::uint32_t idx) {
            auto* st = static_cast<DeviceState*>(user);
            std::lock_guard lock(st->descriptor_mutex);
            ZoneScopedN("descriptor lock held");
            ZoneText(__func__, std::strlen(__func__));
            if (st->bindless) st->bindless->remove_image(static_cast<bootytrap::ImageDimension>(dim), idx);
        },
        &state_);
    state_.context->set_bindless_prepare([this](VkCommandBuffer command_buffer) {
        std::unique_lock lock(state_.descriptor_mutex, std::defer_lock);
        {
            ZoneScopedN("descriptor lock wait");
            lock.lock();
        }
        if (!state_.bindless->fallbacks_ready()) state_.bindless->record_fallback_init(command_buffer);
        auto& context = *state_.context;
        if (state_.bindless_legacy_idle && state_.bindless->flush_replaces_table()) {
            // The wait of before D3D-314, kept for comparing frame times: nothing that uses the set still runs
            // after it, so the generations flush() retires are free at once.
            {
                std::lock_guard submit(context.submit_mutex());
                context.vk.vkDeviceWaitIdle(state_.info.device);
            }
            state_.bindless_idle_waits.fetch_add(1, std::memory_order_relaxed);
            state_.bindless->release_retired();
        } else if (state_.bindless->has_retired()) {
            // Generations of the table that an earlier flush replaced: free those whose submissions are done.
            // Nothing waits; the rest stay for a later submit. completed_retire_ticket() takes submit_mutex_,
            // which comes after the resource, tracker and descriptor locks held here.
            state_.bindless->release_retired(context.completed_retire_ticket());
            // A queue whose work is stalled (a fence only the CPU signals, long async work) keeps its ticket from
            // completing, and each replacing flush adds a generation. Past the cap wait, once the oldest is in the
            // way, for the submissions up to its ticket (the queues' timelines, not the device), with the
            // descriptor lock released: the thread that signals such a fence may need it.
            constexpr std::size_t max_retired = 8;
            if (state_.bindless->retired_count() > max_retired) {
                if (!state_.bindless_cap_logged.exchange(true))
                    BT_INFO("d3d12", "more than %zu retired bindless table generations: waiting "
                                         "for the queues that still use the oldest\n", max_retired);
                const std::uint64_t oldest = state_.bindless->oldest_retired_ticket();
                lock.unlock();
                const std::uint64_t completed = context.wait_retire_ticket(oldest);
                lock.lock();
                state_.bindless->release_retired(completed);
            }
        }
        // Under tracker_mutex_ (held from here to the submit) no other ExecuteCommandLists has recorded work that
        // is not yet submitted, so every submission that can have bound the set being replaced has a ticket up to
        // the one read here.
        bool flushed;
        {
            ZoneScopedN("bindless flush");
            flushed = state_.bindless->flush(command_buffer, context.submitted_retire_ticket());
        }
        if (flushed && state_.bindless->last_flush_replaced()) context.note_bindless_upload();
        return flushed;
    });
    state_.context->set_bindless_current([this]() {
        std::lock_guard lock(state_.descriptor_mutex);
        ZoneScopedN("descriptor lock held");
        ZoneText(__func__, std::strlen(__func__));
        return state_.bindless ? state_.bindless->set() : VK_NULL_HANDLE;
    });
    state_.bindless_legacy_idle = sw::read(sw::BINDLESS_IDLE_WAIT);  // d3d12_bindless_churn_test sets it per device
    state_.context->set_bindless_commit([this](bool submitted) {
        std::lock_guard lock(state_.descriptor_mutex);
        ZoneScopedN("descriptor lock held");
        ZoneText(__func__, std::strlen(__func__));
        if (state_.bindless) state_.bindless->table_upload_result(submitted);
    });
    return true;
}

bool Device::create_window() {
    auto& vk = state_.context->vk;
    auto& window = state_.window;
    const VkDevice dev = state_.info.device;
    if (!state_.info.capture_replay || !vk.vkGetBufferOpaqueCaptureAddress || !vk.vkQueueBindSparse ||
        !state_.info.features.sparseResidencyBuffer || !state_.info.features.sparseResidencyAliased) {
        BT_INFO("d3d12", "GPU window: the device lacks capture/replay addresses or sparse buffers\n");
        return false;
    }
    const VkDeviceSize want = VkDeviceSize(sw::get(sw::WINDOW_GB)) << 30;
    const std::size_t count = std::size_t((want + DeviceState::Window::kBuffer - 1) / DeviceState::Window::kBuffer);
    VkBufferCreateInfo info = state_.sparse_buffer_info(DeviceState::Window::kBuffer);
    info.flags |= VK_BUFFER_CREATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
    // It stands in for the arena's buffer, which acceleration structures are made in.
    if (state_.info.ray_tracing)
        info.usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    VkBufferOpaqueCaptureAddressCreateInfo at{VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO};
    const auto address_of = [&](VkBuffer b) {
        VkBufferDeviceAddressInfo a{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        a.buffer = b;
        return vk.vkGetBufferDeviceAddress(dev, &a);
    };
    // A probe buffer gives the top of the driver's replay range; the window ends where it was.
    VkBuffer probe = VK_NULL_HANDLE;
    if (vk.vkCreateBuffer(dev, &info, nullptr, &probe) != VK_SUCCESS) return false;
    VkBufferDeviceAddressInfo pa{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    pa.buffer = probe;
    const std::uint64_t top = vk.vkGetBufferOpaqueCaptureAddress(dev, &pa);
    vk.vkDestroyBuffer(dev, probe, nullptr);
    const VkDeviceAddress highest = top - (count - 1) * DeviceState::Window::kBuffer;
    at.pNext = info.pNext;
    info.pNext = &at;
    // At a 4 GiB boundary first: heap_base's low dword 0 lets every shader drop its rebasing carries
    // (kHeapAlignedSpecId). Where the driver refuses that, at a 4 MiB one as before.
    const auto place = [&](VkDeviceAddress base) {
        for (std::size_t k = 0; k < count; ++k) {
            at.opaqueCaptureAddress = base + k * DeviceState::Window::kBuffer;
            VkBuffer b = VK_NULL_HANDLE;
            if (vk.vkCreateBuffer(dev, &info, nullptr, &b) != VK_SUCCESS ||
                address_of(b) != at.opaqueCaptureAddress) {
                BT_INFO("d3d12", "GPU window: buffer %zu not placed at 0x%llx\n", k,
                        static_cast<unsigned long long>(at.opaqueCaptureAddress));
                if (b) vk.vkDestroyBuffer(dev, b, nullptr);
                for (VkBuffer made : window.buffers) vk.vkDestroyBuffer(dev, made, nullptr);
                window.buffers.clear();
                return false;
            }
            if (window.buffers.empty()) {
                VkMemoryRequirements requirements{};
                vk.vkGetBufferMemoryRequirements(dev, b, &requirements);
                window.memory_types = requirements.memoryTypeBits;
            }
            window.buffers.push_back(b);
        }
        return true;
    };
    VkDeviceAddress base = highest & ~VkDeviceAddress(0xFFFF'FFFF);
    if (!place(base)) {
        base = highest & ~VkDeviceAddress(0x3FFFFF);
        if (!place(base)) return false;
    }
    window.base = base;
    window.size = count * DeviceState::Window::kBuffer;
    BT_INFO("d3d12", "GPU window: %zu sparse buffers, %.1f GiB from 0x%llx (console VA 0)\n",
                 count, double(window.size) / double(1ull << 30), static_cast<unsigned long long>(base));
    return true;
}

bool Device::attach_window() {
    auto& vk = state_.context->vk;
    auto& window = state_.window;
    auto& arena = state_.arena;
    const auto give_up = [&](const char* why) {
        BT_INFO("d3d12", "GPU window: not used: %s\n", why);
        for (VkBuffer b : window.buffers) vk.vkDestroyBuffer(state_.info.device, b, nullptr);
        window.buffers.clear();
        return false;
    };
    if (!arena.buffer || (!arena.memory && !arena.lazy)) return give_up("no arena");
    if (arena.size > DeviceState::Window::kBuffer) return give_up("the arena is larger than a window buffer");
    if (!(window.memory_types & (1u << arena.memory_type))) return give_up("the arena's memory type cannot be bound");
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
    if (vk.vkCreateSemaphore(state_.info.device, &semaphore, nullptr, &window.progress) != VK_SUCCESS)
        return give_up("no timeline semaphore");
    window.arena_bound = arena.size / DeviceState::Window::kPage * DeviceState::Window::kPage;
    window.bind_all = sw::get(sw::WINDOW_BIND_ALL);
    if (window.bind_all) BT_INFO("d3d12", "GPU window: every mapped page bound (BOOTYTRAP_WINDOW_BIND_ALL)\n");
    window.arena_pending = true;
    window.arena_own_buffer = arena.buffer;
    arena.buffer = window.buffers[0];
    arena.address = window.base;
    state_.context->set_heap_base(window.base);
    set_heap_aligned(window.base);
    state_.context->set_zero_page(arena.buffer, 0, kArenaReserved);
    state_.context->set_arena(arena.buffer, arena.size);
    state_.context->set_window_buffers(window.buffers, DeviceState::Window::kBuffer);
    state_.context->set_window_flush([this](VkQueue queue) { return state_.flush_window(queue); }, window.progress);
    if (state_.context->holds().async())
        state_.context->set_window_stage([this] { return state_.stage_window(); });
    const bool listening = rt::d3d12_xs::listen_gpu_pages();
    BT_INFO("d3d12", "GPU window: heap_base 0x%llx, arena bound at [0, 0x%llx)%s\n",
                 static_cast<unsigned long long>(window.base), static_cast<unsigned long long>(window.arena_bound),
                 listening ? ", title pages bound as they are mapped" : ", no XMem page source");
    return true;
}

bool Device::create_arena() {
    auto& vk = state_.context->vk;
    if (!vk.vkGetBufferDeviceAddress) return false;
    // The switch's default is the size runs use (switches.def), not decide_arena_size's fallback
    const std::string megabytes = std::to_string(sw::get(sw::ARENA_MB));
    const char* const asked = megabytes.c_str();
    bootytrap::ArenaLimits limits{state_.info.max_buffer_size, state_.info.max_memory_allocation_size};
    // With the window the arena's memory is bound in its first buffer, so it fits there.
    if (!state_.window.buffers.empty())
        limits.max_buffer_size = limits.max_buffer_size
                                     ? std::min<VkDeviceSize>(limits.max_buffer_size, DeviceState::Window::kBuffer)
                                     : DeviceState::Window::kBuffer;
    bootytrap::ArenaSize size = bootytrap::decide_arena_size(asked, limits);
    auto& arena = state_.arena;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size.bytes;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    // Default-heap buffers live here, and any of them can be a SetPredication buffer.
    if (state_.info.conditional_rendering) info.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
    // With ray tracing, AS result, scratch and build-input buffers are default-heap ranges of the arena.
    if (state_.info.ray_tracing)
        info.usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    state_.share(info);
    VkMemoryRequirements requirements{};
    const auto create_buffer = [&] {
        if (info.size <= kArenaReserved ||
            vk.vkCreateBuffer(state_.info.device, &info, nullptr, &arena.buffer) != VK_SUCCESS) {
            arena.buffer = VK_NULL_HANDLE;
            return false;
        }
        vk.vkGetBufferMemoryRequirements(state_.info.device, arena.buffer, &requirements);
        return true;
    };
    if (!create_buffer()) return false;
    // The allocation is requirements.size, which alignment can make larger than the buffer: past
    // maxMemoryAllocationSize, make the buffer smaller by that much once.
    if (limits.max_allocation_size && requirements.size > limits.max_allocation_size) {
        vk.vkDestroyBuffer(state_.info.device, arena.buffer, nullptr);
        size = bootytrap::decide_arena_size(asked, limits, requirements.size - info.size);
        info.size = size.bytes;
        if (!create_buffer()) return false;
        if (requirements.size > limits.max_allocation_size) {
            vk.vkDestroyBuffer(state_.info.device, arena.buffer, nullptr);
            arena.buffer = VK_NULL_HANDLE;
            return false;
        }
    }
    if (size.capped)
        BT_INFO("d3d12", "GPU address arena: %llu MiB of the %llu MiB asked for, capped by the "
                             "device's %s\n",
                     static_cast<unsigned long long>(size.bytes >> 20),
                     static_cast<unsigned long long>(size.requested >> 20), bootytrap::arena_cap_name(size.capped));
    // With the window and placed mapping the arena is backed chunk by chunk as its ranges are handed out
    // (ensure_backed); BOOTYTRAP_ARENA_LAZY=0 keeps the whole of it in memory from the start.
    const bool lazy_off = !sw::get(sw::ARENA_LAZY);
    if (!lazy_off && state_.info.map_memory_placed && vk.vkMapMemory2KHR && !state_.window.buffers.empty()) {
        constexpr VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const std::uint32_t usable = requirements.memoryTypeBits & state_.window.memory_types;
        const std::uint32_t type =
            bootytrap::first_memory_type(state_.memory, usable, host, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        void* reserved = type == UINT32_MAX ? nullptr
                                            : rt::os::vm::reserve(nullptr, SIZE_T(info.size));
        if (reserved) {
            arena.lazy = true;
            arena.memory_type = type;
            arena.mapped = static_cast<std::uint8_t*>(reserved);
            arena.size = info.size;
            arena.chunks.assign(std::size_t((info.size + DeviceState::Arena::kChunk - 1) / DeviceState::Arena::kChunk), VK_NULL_HANDLE);
            bool backed;
            {
                std::lock_guard lock(arena.mutex);
                backed = state_.ensure_backed(0, kArenaReserved);
            }
            if (backed) {
                std::memset(arena.mapped, 0, kArenaReserved);  // the zero page unbound vertex and index buffers read
                arena.address = 0;  // the window's base, set when the window takes the arena's place
                state_.reserve_runtime_blocks(std::min<VkDeviceSize>(arena.size / 4, VkDeviceSize(512) << 20));
                state_.addr_check_setup();
                g_arena_state = &state_;
                arena.peak_end = kArenaReserved;
                arena.log = sw::get(sw::ARENA_LOG);
                state_.context->set_heap_base(arena.address);
                set_heap_aligned(arena.address);
                state_.context->set_zero_page(arena.buffer, 0, kArenaReserved);
                state_.context->set_arena(arena.buffer, arena.size);
                BT_INFO("d3d12", "GPU address arena: %llu MiB backed in 64 MiB chunks as it is used\n",
                        static_cast<unsigned long long>(arena.size >> 20));
                return true;
            }
            rt::os::vm::release(reserved);
            arena.lazy = false;
            arena.mapped = nullptr;
            arena.chunks.clear();
        }
        BT_WARN("d3d12", "GPU address arena: no lazy backing, the whole arena is allocated\n");
    }
    const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::arena);
    arena.memory = state_.allocate(requirements,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, nullptr, true, &arena.memory_type);
    void* mapped = nullptr;
    if (!arena.memory || vk.vkBindBufferMemory(state_.info.device, arena.buffer, arena.memory, 0) != VK_SUCCESS ||
        vk.vkMapMemory(state_.info.device, arena.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
        // Without an arena every buffer keeps its own memory; a leftover handle would make them addressable
        // with heap base 0, so their VAs would be raw device addresses above 4 GiB.
        vk.vkDestroyBuffer(state_.info.device, arena.buffer, nullptr);
        if (arena.memory) vk.vkFreeMemory(state_.info.device, arena.memory, nullptr);
        arena.buffer = VK_NULL_HANDLE;
        arena.memory = VK_NULL_HANDLE;
        return false;
    }
    arena.mapped = static_cast<std::uint8_t*>(mapped);
    std::memset(arena.mapped, 0, kArenaReserved);  // the zero page unbound vertex and index buffers read
    VkBufferDeviceAddressInfo address{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    address.buffer = arena.buffer;
    arena.address = vk.vkGetBufferDeviceAddress(state_.info.device, &address);
    arena.size = info.size;
    state_.reserve_runtime_blocks(std::min<VkDeviceSize>(arena.size / 4, VkDeviceSize(512) << 20));
    state_.addr_check_setup();
    g_arena_state = &state_;
    arena.peak_end = kArenaReserved;
    arena.log = sw::get(sw::ARENA_LOG);
    state_.context->set_heap_base(arena.address);
    set_heap_aligned(arena.address);
    state_.context->set_zero_page(arena.buffer, 0, kArenaReserved);
    state_.context->set_arena(arena.buffer, arena.size);
    return true;
}

Device::~Device() {
    if (library_preload_.joinable()) library_preload_.join();
    if (state_.context) {
        {
            std::lock_guard lock(state_.context->submit_mutex());
            state_.context->vk.vkDeviceWaitIdle(state_.info.device);
        }
        state_.context->drain_deleted_resources(UINT64_MAX);
        state_.context->set_bindless_release(nullptr, nullptr);
        state_.context->set_bindless_current(nullptr);  // the retired generations go with state_.bindless below
    }
    state_.staging_queue.reset();  // it uses the context
    if (state_.context && state_.bindless) {
        // Every texture is gone by now (each held this device), and its views with it; samplers remain.
        std::lock_guard lock(state_.descriptor_mutex);
        ZoneScopedN("descriptor lock held");
        ZoneText(__func__, std::strlen(__func__));
        for (const auto& [key, sampler] : state_.sampler_entries)
            state_.context->vk.vkDestroySampler(state_.info.device, sampler, nullptr);
        state_.sampler_entries.clear();
        state_.bindless.reset();
    }
    state_.report_arena();
    if (state_.context) {
        auto& vk = state_.context->vk;
        auto& window = state_.window;
        BT_WARN("d3d12", "GPU window: %llu pages mapped, %llu unmapped, %zu bound now in %zu blocks, %llu bind "
                     "calls (%llu failed)\n", static_cast<unsigned long long>(window.pages_bound),
                     static_cast<unsigned long long>(window.pages_unbound), window.bound.size(),
                     window.blocks.size(), static_cast<unsigned long long>(window.bind_calls),
                     static_cast<unsigned long long>(window.failed));
        for (VkBuffer b : window.buffers) vk.vkDestroyBuffer(state_.info.device, b, nullptr);
        if (window.arena_own_buffer) {
            state_.arena.buffer = window.arena_own_buffer;
            window.arena_own_buffer = VK_NULL_HANDLE;
        }
        for (const DeviceState::WindowBlock& block : window.blocks)
            if (block.memory) vk.vkFreeMemory(state_.info.device, block.memory, nullptr);
        if (window.progress) vk.vkDestroySemaphore(state_.info.device, window.progress, nullptr);
    }
    if (state_.context && state_.arena.buffer) {
        auto& vk = state_.context->vk;
        vk.vkDestroyBuffer(state_.info.device, state_.arena.buffer, nullptr);
        if (state_.arena.memory) vk.vkFreeMemory(state_.info.device, state_.arena.memory, nullptr);
        for (VkDeviceMemory chunk : state_.arena.chunks)
            if (chunk) vk.vkFreeMemory(state_.info.device, chunk, nullptr);
    }
    state_.stop_cache_saver();
    state_.stop_compute_sweeper();
    state_.pipeline_cache_current.reset();
    if (state_.pipeline_cache_handle)
        state_.context->vk.vkDestroyPipelineCache(state_.info.device, state_.pipeline_cache_handle, nullptr);
    state_.context.reset();
    if (owned_.device) owned_.destroy_device(owned_.device, nullptr);
    if (owned_.instance) owned_.destroy_instance(owned_.instance, nullptr);
}

D3D12_HEAP_PROPERTIES Device::GetCustomHeapProperties_value(UINT node_mask, D3D12_HEAP_TYPE type) {
    D3D12_HEAP_PROPERTIES properties{};
    properties.CreationNodeMask = properties.VisibleNodeMask = 1;
    if (node_mask > 1) {
        log_once("GetCustomHeapProperties node mask", int(node_mask));
        return properties;
    }
    switch (type) {
    case D3D12_HEAP_TYPE_DEFAULT:
        properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_NOT_AVAILABLE;
        properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L1;
        break;
    case D3D12_HEAP_TYPE_UPLOAD:
        properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE;
        properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        break;
    case D3D12_HEAP_TYPE_READBACK:
        properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        break;
    case D3D12_HEAP_TYPE_GPU_UPLOAD:
        properties.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE;
        properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L1;
        break;
    default:
        log_once("GetCustomHeapProperties heap type without a custom equivalent:", int(type));
        return properties;
    }
    properties.Type = D3D12_HEAP_TYPE_CUSTOM;
    return properties;
}

HRESULT STDMETHODCALLTYPE Device::SetResidencyPriority(UINT count, ID3D12Pageable* const* objects,
                                                       const D3D12_RESIDENCY_PRIORITY* priorities) {
    if (count && (!objects || !priorities)) return E_INVALIDARG;
    for (UINT i = 0; i < count; ++i) {
        if (from<Heap>(objects[i])) continue;
        const Resource* resource = from<Resource>(objects[i]);
        if (!resource || !resource->committed()) return E_INVALIDARG;
    }
    return S_OK;
}

HRESULT STDMETHODCALLTYPE Device::SetBackgroundProcessingMode(D3D12_BACKGROUND_PROCESSING_MODE mode,
                                                              D3D12_MEASUREMENTS_ACTION action, HANDLE event,
                                                              BOOL* further_measurements) {
    if (unsigned(mode) > unsigned(D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_PROFILING_BY_SYSTEM) ||
        unsigned(action) > unsigned(D3D12_MEASUREMENTS_ACTION_DISCARD_PREVIOUS))
        return E_INVALIDARG;
    if (further_measurements) *further_measurements = FALSE;
    if (event) rt::os::handle::set_event(event);
    return S_OK;
}

HRESULT STDMETHODCALLTYPE Device::CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID riid,
                                                     void** out) {
    constexpr auto method = "ID3D12Device::CreateCommandQueue";
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    // As the host runtime: no bundle queues, the three D3D12 priorities (realtime refused, below), one flag and
    // one node. A valid description without an output is E_UNEXPECTED there, not a capability check.
    if (desc->Type == D3D12_COMMAND_LIST_TYPE_BUNDLE || UINT(desc->Type) > D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE ||
        (desc->Priority != D3D12_COMMAND_QUEUE_PRIORITY_NORMAL &&
         desc->Priority != D3D12_COMMAND_QUEUE_PRIORITY_HIGH &&
         desc->Priority != D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME) ||
        (desc->Flags & ~D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT) || desc->NodeMask > 1) {
        log_once("CreateCommandQueue refused (type, priority, flags or node mask), type", desc->Type);
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    // Global realtime priority needs SeIncreaseBasePriorityPrivilege enabled in the effective token, as on the
    // Windows D3D12 runtime; without it, this answer. Vulkan queue priorities (and VK_KHR_global_priority) are
    // fixed at vkCreateDevice time before CreateCommandQueue is called, so a privileged request leases from the
    // device's pre-created VkQueue pool like D3D12_COMMAND_QUEUE_PRIORITY_HIGH and logs the approximation once.
    if (desc->Priority == D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME && !has_global_realtime_privilege()) {
        log_once("CreateCommandQueue refused (global realtime priority), type", desc->Type);
        return d3d12_trace::result(method, DXGI_ERROR_ACCESS_DENIED);
    }
    if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
    *out = nullptr;
    if (desc->Type != D3D12_COMMAND_LIST_TYPE_DIRECT && desc->Type != D3D12_COMMAND_LIST_TYPE_COMPUTE &&
        desc->Type != D3D12_COMMAND_LIST_TYPE_COPY) return d3d12_trace::result(method, E_INVALIDARG);
    if (desc->Priority == D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME)
        log_once("CreateCommandQueue: global realtime priority runs on a standard-priority Vulkan queue, type",
                 desc->Type);
    // Caller-owned devices that only provide the legacy queue cannot acquire more handles from their VkDevice.
    if (state_.info.command_queues.empty())
        return d3d12_trace::result(method, create_command_queue(*state_.context, state_.info.queue,
                                                                 state_.info.queue_family, *desc, riid, out,
                                                                 identity(), state_.clock));
    // A VkQueue of the type's own family first, then the graphics family; shared when every one is in use.
    // A copy queue on the async-compute family (no transfer-only family) shares the compute pool (core.cpp)
    const bool copy_on_compute = desc->Type == D3D12_COMMAND_LIST_TYPE_COPY && state_.info.copy_queues.empty() &&
                                 state_.info.copy_family == state_.info.compute_family;
    const bool compute = desc->Type == D3D12_COMMAND_LIST_TYPE_COMPUTE || copy_on_compute;
    const bool copy = desc->Type == D3D12_COMMAND_LIST_TYPE_COPY && !copy_on_compute;
    auto& own_users = compute ? compute_users_ : copy_users_;
    const auto& own_queues = compute ? state_.info.compute_queues : state_.info.copy_queues;
    const std::uint32_t own_family = compute ? state_.info.compute_family : state_.info.copy_family;
    const std::span<const std::uint32_t> own =
        compute || copy ? std::span<const std::uint32_t>(own_users) : std::span<const std::uint32_t>();
    std::vector<std::uint32_t>* users = nullptr;
    std::size_t slot = 0;
    std::uint32_t sharing = 0;  // other D3D12 queues already on the chosen VkQueue
    {
        std::lock_guard lock(queue_mutex_);
        const auto chosen = bootytrap::pick_queue_slot({own, queue_users_});
        if (chosen.pool == SIZE_MAX) return d3d12_trace::result(method, E_OUTOFMEMORY);  // no VkQueue at all
        users = chosen.pool == 0 ? &own_users : &queue_users_;
        slot = chosen.index;
        sharing = (*users)[slot]++;
    }
    const bool own_pool = users != &queue_users_;
    if (sharing)
        log_once("CreateCommandQueue: every Vulkan queue of the family is in use; this D3D12 queue shares one with "
                 "the others on it (their batches run in submission order), type", desc->Type);
    BT_INFO("d3d12", "CreateCommandQueue: type %d priority %d -> %s VkQueue %zu%s\n", int(desc->Type),
            desc->Priority, users == &queue_users_ ? "graphics-family" : compute ? "compute-family" : "copy-family",
            slot, sharing ? " (shared)" : "");
    // Child holds a device reference until after the lease has been released.
    std::shared_ptr<void> lease(nullptr, [this, users, slot](void*) {
        std::lock_guard lock(queue_mutex_);
        --(*users)[slot];
    });
    const VkQueue queue = own_pool ? own_queues[slot] : state_.info.command_queues[slot];
    const std::uint32_t family = own_pool ? own_family : state_.info.queue_family;
    return d3d12_trace::result(method, create_command_queue(*state_.context, queue, family, *desc, riid, out,
                                                             identity(), state_.clock, std::move(lease)));
}

HRESULT STDMETHODCALLTYPE Device::CreateCommandList(UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
                                                    ID3D12CommandAllocator* allocator, ID3D12PipelineState* state,
                                                    REFIID riid, void** out) {
    constexpr auto method = "ID3D12Device::CreateCommandList";
    if (out) *out = nullptr;
    if (node_mask & ~1u) return d3d12_trace::result(method, E_INVALIDARG);  // one node, as the host answers
    // The initial pipeline state is set as SetPipelineState would set it (a bundle's is its first deferred call).
    HRESULT hr = create_command_list(type, allocator, riid, out, identity(), state);
    return d3d12_trace::result(method, hr);
}

HRESULT STDMETHODCALLTYPE Device::CreateCommandList1(UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
                                                     D3D12_COMMAND_LIST_FLAGS, REFIID riid, void** out) {
    constexpr auto method = "ID3D12Device4::CreateCommandList1";
    // The host runtime's order ("command list1:" cases): one node and a type up to VIDEO_ENCODE, then a null
    // output is E_UNEXPECTED.
    if (out) *out = nullptr;
    if ((node_mask & ~1u) || UINT(type) > UINT(D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE))
        return d3d12_trace::result(method, E_INVALIDARG);
    if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
    ID3D12CommandAllocator* allocator = nullptr;
    HRESULT hr = create_command_allocator(type, IID_PPV_ARGS(&allocator), identity());
    if (FAILED(hr)) return d3d12_trace::result(method, hr);
    ID3D12GraphicsCommandList* list = nullptr;
    hr = create_command_list(type, allocator, IID_PPV_ARGS(&list), identity());
    allocator->Release();
    if (FAILED(hr)) return d3d12_trace::result(method, hr);
    list->Close();
    hr = list->QueryInterface(riid, out);
    list->Release();
    return d3d12_trace::result(method, hr);
}

HRESULT STDMETHODCALLTYPE Device::CreateFence(UINT64 initial, D3D12_FENCE_FLAGS flags, REFIID riid, void** out) {
    constexpr auto method = "ID3D12Device::CreateFence";
    // As the host runtime: known flags only, cross-adapter only when shared, and no non-monitored fences
    // (refused there even with both sharing flags). A null output is a capability check.
    constexpr UINT known = D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER |
                           D3D12_FENCE_FLAG_NON_MONITORED;
    if ((UINT(flags) & ~known) || (flags & D3D12_FENCE_FLAG_NON_MONITORED) ||
        ((flags & D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER) && !(flags & D3D12_FENCE_FLAG_SHARED))) {
        log_once("CreateFence refused, flags", int(flags));
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    if (!out) return d3d12_trace::result(method, S_FALSE);
    return d3d12_trace::result(method, create_fence(*state_.context, initial, flags, riid, out,
                                                    identity()));
}

HRESULT STDMETHODCALLTYPE Device::CreateCommandSignature(const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                                         ID3D12RootSignature* root_signature, REFIID riid,
                                                         void** out) {
    if (out) *out = nullptr;
    // The host refuses these with E_INVALIDARG (compare_invalid_arguments, "command signature:"): one node, a
    // known type per argument, exactly one draw or dispatch and it comes last, a root signature for root
    // arguments, and a stride that is a multiple of 4 and holds every argument.
    if (!desc || desc->NumArgumentDescs == 0 || !desc->pArgumentDescs || (desc->NodeMask & ~1u))
        return E_INVALIDARG;
    UINT64 size = 0;  // 64-bit: a large Num32BitValuesToSet must not wrap past ByteStride
    for (UINT i = 0; i < desc->NumArgumentDescs; ++i) {
        const D3D12_INDIRECT_ARGUMENT_DESC& arg = desc->pArgumentDescs[i];
        switch (arg.Type) {
        case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW: size += sizeof(D3D12_DRAW_ARGUMENTS); break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: size += sizeof(D3D12_DRAW_INDEXED_ARGUMENTS); break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: size += sizeof(D3D12_DISPATCH_ARGUMENTS); break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS: size += sizeof(D3D12_DISPATCH_RAYS_DESC); break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH: size += sizeof(D3D12_DISPATCH_MESH_ARGUMENTS); break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW: size += sizeof(D3D12_VERTEX_BUFFER_VIEW); break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW: size += sizeof(D3D12_INDEX_BUFFER_VIEW); break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT: size += UINT64{4} * arg.Constant.Num32BitValuesToSet; break;
        case compat::kIndirectArgumentIncrementingConstant: size += 4; break;
        case D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW:
        case D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW:
        case D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW: size += sizeof(D3D12_GPU_VIRTUAL_ADDRESS); break;
        default: return E_INVALIDARG;
        }
        const bool draw = arg.Type <= D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH ||
                          arg.Type == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_RAYS ||
                          arg.Type == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
        const bool root_argument = !draw && arg.Type != D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW &&
                                   arg.Type != D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW;
        if (draw != (i + 1 == desc->NumArgumentDescs) || (root_argument && !root_signature)) return E_INVALIDARG;
    }
    if (desc->ByteStride % 4 || desc->ByteStride < size) return E_INVALIDARG;
    if (!out) return E_UNEXPECTED;  // the host's answer for a valid description and no output
    bootytrap::IndirectKind kind;
    switch (desc->pArgumentDescs[desc->NumArgumentDescs - 1].Type) {
    case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW: kind = bootytrap::IndirectKind::draw; break;
    case D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED: kind = bootytrap::IndirectKind::draw_indexed; break;
    case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH: kind = bootytrap::IndirectKind::dispatch; break;
    // Replayed with vkCmdDrawMeshTasksIndirect(Count)EXT; without VK_EXT_mesh_shader the replay reports it
    // unsupported, as a direct DispatchMesh is.
    case D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH: kind = bootytrap::IndirectKind::dispatch_mesh; break;
    default: return E_NOTIMPL;
    }
    return create_command_signature(kind, desc->ByteStride, riid, out, identity());
}

void STDMETHODCALLTYPE Device::GetRaytracingAccelerationStructurePrebuildInfo(
            const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS* desc,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO* out) {
    if (!out) return;
    *out = {};
    if (!desc) return;
    if (desc->Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL &&
        desc->Type != D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL)
        return;
    if (desc->DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY &&
        desc->DescsLayout != D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
        return;
    const bool is_tlas = (desc->Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL);
    if (!is_tlas && desc->NumDescs > 0) {
        if (desc->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY) {
            if (!desc->pGeometryDescs) return;
        } else {
            if (!desc->ppGeometryDescs) return;
            for (UINT i = 0; i < desc->NumDescs; ++i)
                if (!desc->ppGeometryDescs[i]) return;
        }
    }
    auto& vk = state_.context->vk;
    if (state_.context->xdxr_acceleration_structures()) {
        // XDXR records: the layout depends only on the triangle or instance count and on whether the nodes are
        // BOX16 (MINIMIZE_MEMORY, bottom level; xdxr_build.h). Its size has room for the most nodes a tree of
        // that many elements can have; a build's own size, in its header, is what COMPACTED_SIZE reports. An
        // update refits (no sort); the build's scratch size covers it.
        bootytrap::BuildAccelerationStructure build{};
        build.is_tlas = is_tlas;
        if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY)
            build.build_flags |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;
        if (build.is_tlas) {
            build.instance_count = desc->NumDescs;
        } else {
            for (UINT i = 0; i < desc->NumDescs; ++i) {
                const D3D12_RAYTRACING_GEOMETRY_DESC* gd =
                    (desc->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
                        ? desc->ppGeometryDescs[i]
                        : &desc->pGeometryDescs[i];
                if (gd->Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) continue;
                bootytrap::RtTriangleGeometry t{};
                t.vertex_count = gd->Triangles.VertexCount;
                t.index_count = gd->Triangles.IndexCount;
                t.index_type = gd->Triangles.IndexFormat == DXGI_FORMAT_UNKNOWN ? 0u : 1u;
                build.triangles.push_back(t);
            }
        }
        bootytrap::XdxrLayout layout;
        if (!layout.compute(bootytrap::VulkanContext::xdxr_elements(build), build.is_tlas,
                            bootytrap::VulkanContext::xdxr_box16(build)))
            return;
        out->ResultDataMaxSizeInBytes = layout.size;
        out->ScratchDataSizeInBytes = layout.scratch;
        out->UpdateScratchDataSizeInBytes = layout.scratch;
        return;
    }
    if (!state_.info.ray_tracing || !vk.vkGetAccelerationStructureBuildSizesKHR) return;

    std::vector<VkAccelerationStructureGeometryKHR> geoms;
    std::vector<std::uint32_t> max_prims;
    if (is_tlas) {
        VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        g.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        g.geometry.instances.arrayOfPointers =
            desc->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS ? VK_TRUE : VK_FALSE;
        geoms.push_back(g);
        max_prims.push_back(desc->NumDescs);
    } else {
        for (UINT i = 0; i < desc->NumDescs; ++i) {
            const D3D12_RAYTRACING_GEOMETRY_DESC* gd =
                (desc->DescsLayout == D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS)
                    ? (desc->ppGeometryDescs ? desc->ppGeometryDescs[i] : nullptr)
                    : (desc->pGeometryDescs ? &desc->pGeometryDescs[i] : nullptr);
            if (!gd || gd->Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES) continue;
            VkAccelerationStructureGeometryKHR g{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
            g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            g.flags = (gd->Flags & D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE) ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0u;
            auto& tr = g.geometry.triangles;
            tr.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            tr.vertexFormat = (gd->Triangles.VertexFormat == DXGI_FORMAT_R32G32_FLOAT) ? VK_FORMAT_R32G32_SFLOAT
                                                                                       : VK_FORMAT_R32G32B32_SFLOAT;
            tr.vertexStride = gd->Triangles.VertexBuffer.StrideInBytes;
            tr.maxVertex = gd->Triangles.VertexCount ? (gd->Triangles.VertexCount - 1u) : 0u;
            tr.indexType = (gd->Triangles.IndexFormat == DXGI_FORMAT_R16_UINT)
                               ? VK_INDEX_TYPE_UINT16
                               : ((gd->Triangles.IndexFormat == DXGI_FORMAT_R32_UINT) ? VK_INDEX_TYPE_UINT32
                                                                                      : VK_INDEX_TYPE_NONE_KHR);
            geoms.push_back(g);
            const std::uint32_t prims =
                (gd->Triangles.IndexFormat != DXGI_FORMAT_UNKNOWN && gd->Triangles.IndexCount >= 3)
                    ? (gd->Triangles.IndexCount / 3u)
                    : (gd->Triangles.VertexCount / 3u);
            max_prims.push_back(prims);
        }
    }
    if (geoms.empty()) return;

    VkAccelerationStructureBuildGeometryInfoKHR bgi{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    bgi.type = is_tlas ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                       : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE)
        bgi.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE)
        bgi.flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD)
        bgi.flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    if (desc->Flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY)   // as the build gets it
        bgi.flags |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;
    bgi.geometryCount = static_cast<std::uint32_t>(geoms.size());
    bgi.pGeometries = geoms.data();

    VkAccelerationStructureBuildSizesInfoKHR sizes{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vk.vkGetAccelerationStructureBuildSizesKHR(state_.info.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                               &bgi, max_prims.data(), &sizes);
    out->ResultDataMaxSizeInBytes = sizes.accelerationStructureSize;
    out->ScratchDataSizeInBytes = sizes.buildScratchSize;
    out->UpdateScratchDataSizeInBytes = sizes.updateScratchSize;
}

HRESULT STDMETHODCALLTYPE Device::CreateDescriptorHeap(const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid,
                                                       void** out) {
    constexpr auto method = "ID3D12Device::CreateDescriptorHeap";
    if (out) *out = nullptr;
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    // As the host runtime: a null output is a capability check, answered before the rules below (S_FALSE even
    // for a shader-visible RTV heap). Zero descriptors are allowed, RTV and DSV heaps are never shader-visible,
    // one flag and one node.
    if (!out) return d3d12_trace::result(method, S_FALSE);
    if ((desc->Flags & ~D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) || desc->NodeMask > 1 ||
        ((desc->Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) &&
         (desc->Type == D3D12_DESCRIPTOR_HEAP_TYPE_RTV || desc->Type == D3D12_DESCRIPTOR_HEAP_TYPE_DSV))) {
        log_once("CreateDescriptorHeap refused (flags or node mask), type", desc->Type);
        return d3d12_trace::result(method, E_INVALIDARG);
    }
    auto* heap = new DescriptorHeap(state_, *desc);
    heap->attach_device(identity());
    if (!heap->ok()) {
        heap->Release();
        return d3d12_trace::result(method, E_OUTOFMEMORY);
    }
    return d3d12_trace::result(method, hand_out(heap, riid, out));
}

HRESULT STDMETHODCALLTYPE Device::CreateQueryHeap(const D3D12_QUERY_HEAP_DESC* desc, REFIID riid, void** out) {
    if (out) *out = nullptr;
    // The host runtime's order (compare_invalid_arguments, "query heap:"): the description first, refused with
    // E_INVALIDARG for no queries, a node other than node 0 or a type past PIPELINE_STATISTICS1 (7; 6 has no
    // name in the SDK but the host takes it), then E_UNEXPECTED for a null output. A known type this layer
    // can't create stays E_NOTIMPL.
    if (!desc || !desc->Count || desc->NodeMask > 1 ||
        UINT(desc->Type) > UINT(D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1))
        return E_INVALIDARG;
    if (!out) return E_UNEXPECTED;
    auto* heap = new QueryHeap(state_);
    heap->attach_device(identity());
    if (const HRESULT hr = heap->create(*desc); FAILED(hr)) {
        heap->Release();
        return hr;
    }
    return hand_out(heap, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateRootSignature(UINT node_mask, const void* blob, SIZE_T size, REFIID riid,
                                                      void** out) {
    // The host runtime answers a null output with S_FALSE before it looks at the blob or the node mask
    // (compare_invalid_arguments, "root signature:"). Otherwise it refuses a node other than node 0, and a DXBC
    // container whose own size (the dword at +24) is not the size passed.
    if (!out) return S_FALSE;
    *out = nullptr;
    if (!blob || !size || (node_mask & ~1u)) return E_INVALIDARG;
    const auto* bytes = static_cast<const std::uint8_t*>(blob);
    if (size >= 28 && std::memcmp(bytes, "DXBC", 4) == 0) {
        std::uint32_t container_size = 0;
        std::memcpy(&container_size, bytes + 24, sizeof(container_size));
        if (container_size != size) return E_INVALIDARG;
    }
    // The repository's root-signature model (runtime/d3d12/com/root_signature.h): parse the RTS0 blob, then pack
    // the parameters into the 32 user-data dwords. pack() refuses what it cannot place (more than 32 dwords:
    // the console spills those to memory, in a layout that is still open), and so does this.
    const rt::rootsig::DecodeResult parsed = rt::rootsig::parse_rts0(bytes, size);
    if (!parsed.ok) {
        BT_INFO("d3d12", "root signature not understood: %s\n", parsed.error.c_str());
        return E_INVALIDARG;
    }
    // Two layouts, one per bind point (RootArgumentLayout): graphics keeps pack(), compute takes the console
    // layout pack_stage() measured (D3D-448). The signature is refused only when neither can place it.
    const rt::rootsig::PackResult packed = rt::rootsig::pack(parsed.sig);
    // A signature that does not fit whole keeps what fits (pack_stage_spilling): the console places the parameters
    // before the first spilled one in SGPRs as usual, and the shaders read them there (sp70).
    const auto console_layout = [&](rt::rootsig::Stage stage, const char* name) {
        rt::rootsig::StagePackResult r = rt::rootsig::pack_stage(parsed.sig, stage);
        if (r.ok) return r;
        std::uint32_t spilled = 0;
        rt::rootsig::StagePackResult partial = rt::rootsig::pack_stage_spilling(parsed.sig, stage, spilled);
        if (!partial.ok) return r;
        BT_INFO("d3d12", "root signature (%zu params): %s parameters %u.. go to the console's spill array, "
                "behind s[0:1] after the placed ones; 0..%u are placed from s%u\n",
                parsed.sig.params.size(), name, spilled, spilled ? spilled - 1 : 0, partial.base);
        return partial;
    };
    const rt::rootsig::StagePackResult compute = console_layout(rt::rootsig::Stage::Compute, "compute");
    // Graphics stages take the console layout from s8 (stage_base), as measured on the retail executable's
    // full-screen VS: its one root descriptor is read from s[8:9]. pack() stays as the fallback.
    const rt::rootsig::StagePackResult vertex = console_layout(rt::rootsig::Stage::Vertex, "graphics");
    if (!packed.ok && !compute.ok) {
        BT_INFO("d3d12", "root signature refused: %s (compute: %s)\n", packed.error.c_str(),
                     compute.error.c_str());
        return E_INVALIDARG;
    }
    if (!packed.ok)
        BT_INFO("d3d12", "root signature usable for compute only: %s\n", packed.error.c_str());
    if (!compute.ok)
        BT_INFO("d3d12", "root signature usable for graphics only: %s\n", compute.error.c_str());
    RootArgumentLayout layout;
    layout.graphics_ok = packed.ok || vertex.ok;
    layout.graphics_console = vertex.ok;
    layout.compute_ok = compute.ok;
    if (compute.ok) layout.compute_end = compute.end_sgpr;
    if (vertex.ok) layout.graphics_end = vertex.end_sgpr;
    for (std::size_t i = 0; i < parsed.sig.params.size(); ++i) {
        std::uint32_t first = UINT32_MAX;
        for (std::uint32_t d = 0; packed.ok && d < packed.dword_count; ++d)
            if (packed.provenance[d].param_index == i) {
                first = d;
                break;
            }
        if (vertex.ok) first = vertex.first_sgpr[i];
        layout.parameters.push_back({parsed.sig.params[i].type, first, parsed.sig.params[i].num_values,
                                     compute.ok ? compute.first_sgpr[i] : rt::rootsig::kNoSgpr});
        // A parameter the console spills: the next dwords of the spill array, in parameter order (LoadTriangles
        // reads XboxBvhBuilder's 14 root constants, its parameter 8, at s[0:1] + 0x40, right after parameters 0..7)
        if (compute.ok && compute.first_sgpr[i] == rt::rootsig::kNoSgpr) {
            layout.parameters.back().spill_offset = layout.compute_spill_dwords;
            layout.compute_spill_dwords +=
                rt::rootsig::stage_dwords(parsed.sig.params[i].type, parsed.sig.params[i].num_values);
        }
        std::uint32_t end = 0, reach = 0;
        for (const rt::rootsig::DescriptorRange& range : parsed.sig.params[i].ranges) {
            const std::uint32_t start = range.offset_in_table == rt::rootsig::kRangeOffsetAppend
                                            ? end : range.offset_in_table;
            const std::uint32_t count = range.num_descriptors == UINT32_MAX
                                            ? RootArgumentLayout::kUnboundedTableDescriptors
                                            : range.num_descriptors;
            end = start + count;
            reach = std::max(reach, end);
            if (range.num_descriptors == UINT32_MAX)
                log_once("a root signature table has an unbounded range; descriptors copied per submit:",
                         int(RootArgumentLayout::kUnboundedTableDescriptors));
        }
        layout.parameters.back().table_descriptors = reach;
        static const bool describe = sw::is_set(sw::DIAG_DIR);  // DEBUG, uncommitted
        if (describe && parsed.sig.params[i].type == rt::rootsig::ParamType::Table) {
            std::string ranges;
            for (const rt::rootsig::DescriptorRange& range : parsed.sig.params[i].ranges)
                ranges += " {type " + std::to_string(range.range_type) + " n " +
                          std::to_string(int(range.num_descriptors)) + " reg " +
                          std::to_string(range.base_shader_register) + " space " +
                          std::to_string(range.register_space) + " offset " +
                          std::to_string(int(range.offset_in_table)) + "}";
            BT_DEBUG("d3d12", "root signature (%zu params) param %zu table, reach %u:%s\n",
                         parsed.sig.params.size(), i, reach, ranges.c_str());
        }
    }
    register_static_samplers(parsed.sig);
    auto* signature = new RootSignature(
        std::move(layout), bootytrap::sha256_hex({static_cast<const std::uint8_t*>(blob), size}));
    if (sw::is_set(sw::DIAG_DIR)) {  // DEBUG, uncommitted: which object the lines above describe
        std::string tables;
        for (std::size_t i = 0; i < signature->layout().parameters.size(); ++i)
            tables += " p" + std::to_string(i) + ":" +
                      std::to_string(int(signature->layout().parameters[i].type)) + "/" +
                      std::to_string(signature->layout().parameters[i].table_descriptors);
        BT_DEBUG("d3d12", "root signature object %p: params (type/table descriptors)%s\n",
                     static_cast<void*>(static_cast<ID3D12RootSignature*>(signature)), tables.c_str());
    }
    signature->attach_device(identity());
    return hand_out(signature, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateComputePipelineState(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid,
                                                             void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!desc) return E_INVALIDARG;
    const PsoTimer timer(1);
    D3D12_COMPUTE_PIPELINE_STATE_DESC unpacked = *desc;
    UnpackedBytecode storage;
    storage.unpack(unpacked.CS);
    bootytrap::cached_pso::Key key = pipeline_key(unpacked);
    if (const HRESULT hr = check_cached_pso(state_.pso_identity, key, desc->CachedPSO); FAILED(hr)) return hr;
    auto* pipeline = new PipelineState(state_);
    pipeline->attach_device(identity());
    if (const HRESULT hr = pipeline->create_compute(unpacked); FAILED(hr)) {
        pipeline->Release();
        return hr;
    }
    pipeline->set_cache_key(std::move(key));
    return hand_out(pipeline, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreateGraphicsPipelineState(const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc, REFIID riid,
                                                              void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!desc) return E_INVALIDARG;
    const PsoTimer timer(0);
    // The stages stay as passed (an SGD5 record is not unpacked here): shader_info unpacks each distinct one once.
    const D3D12_GRAPHICS_PIPELINE_STATE_DESC& unpacked = *desc;
    bootytrap::cached_pso::Key key = pipeline_key(unpacked);
    if (const HRESULT hr = check_cached_pso(state_.pso_identity, key, desc->CachedPSO); FAILED(hr)) return hr;
    auto* pipeline = new PipelineState(state_);
    pipeline->attach_device(identity());
    if (const HRESULT hr = pipeline->create_graphics(unpacked); FAILED(hr)) {
        pipeline->Release();
        return hr;
    }
    pipeline->set_cache_key(std::move(key));
    return hand_out(pipeline, riid, out);
}

HRESULT STDMETHODCALLTYPE Device::CreatePipelineState(const D3D12_PIPELINE_STATE_STREAM_DESC* desc, REFIID riid,
                                                      void** out) {
    constexpr const char* method = "ID3D12Device2::CreatePipelineState";
    if (!out) return d3d12_trace::result(method, E_POINTER);
    *out = nullptr;
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    PipelineStream stream;
    if (const HRESULT hr = parse_pipeline_stream(*desc, stream); FAILED(hr)) return d3d12_trace::result(method, hr);
    const PsoTimer timer(stream.has_cs ? 1 : 0);
    // Graphics stages stay as passed (shader_info unpacks each distinct one once); compute is unpacked as before.
    UnpackedBytecode storage;
    storage.unpack(stream.compute.CS);
    auto* pipeline = new PipelineState(state_);
    pipeline->attach_device(identity());
    const bool bounds_before = t_depth_bounds;
    t_depth_bounds = bounds_before || stream.depth_bounds;
    const HRESULT hr = stream.has_cs ? pipeline->create_compute(stream.compute)
                                     : pipeline->create_graphics(stream.graphics, &stream.ms, &stream.as);
    t_depth_bounds = bounds_before;
    if (FAILED(hr)) {
        pipeline->Release();
        return d3d12_trace::result(method, hr);
    }
    return d3d12_trace::result(method, hand_out(pipeline, riid, out));
}

void Device::query_luid_and_clock(PFN_vkGetDeviceProcAddr get_device) {
    const VulkanDeviceInfo& info = state_.info;
    const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2"));
    if (properties2) {
        VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
        properties2(info.physical, &properties);
        static_assert(sizeof(LUID) == VK_LUID_SIZE);
        if (id.deviceLUIDValid) std::memcpy(&state_.luid, id.deviceLUID, sizeof(LUID));
    }
    if (!state_.luid.LowPart && !state_.luid.HighPart) log_once("the Vulkan driver reports no device LUID;", 0);

    state_.clock.get_device_proc = get_device;
    const auto families_of = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    if (families_of) {
        std::uint32_t count = 0;
        families_of(info.physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        families_of(info.physical, &count, families.data());
        if (info.queue_family < count)
            state_.clock.timestamp_valid_bits = families[info.queue_family].timestampValidBits;
    }
    if (!info.calibrated_timestamps) return;
    // The KHR names first; the EXT ones are aliases with the same signatures.
    auto domains_of = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR"));
    auto calibrated = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(
        get_device(info.device, "vkGetCalibratedTimestampsKHR"));
    if (!domains_of || !calibrated) {
        domains_of = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(
            info.get_instance_proc(info.instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"));
        calibrated = reinterpret_cast<PFN_vkGetCalibratedTimestampsKHR>(
            get_device(info.device, "vkGetCalibratedTimestampsEXT"));
    }
    if (!domains_of || !calibrated) return;
    std::uint32_t count = 0;
    domains_of(info.physical, &count, nullptr);
    std::vector<VkTimeDomainKHR> domains(count);
    domains_of(info.physical, &count, domains.data());
    const auto has = [&](VkTimeDomainKHR domain) {
        return std::find(domains.begin(), domains.end(), domain) != domains.end();
    };
    if (has(VK_TIME_DOMAIN_DEVICE_KHR) && has(rt::vulkan::kHostTimeDomain)) {
        state_.clock.calibrated = calibrated;
        state_.context->calibrated_timestamps = calibrated;
    } else
        log_once("calibrated timestamps lack the DEVICE or the host clock domain; domains:", int(count));
}
}  // namespace vkd
}  // namespace rt::d3d12
