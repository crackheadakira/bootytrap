// CheckFeatureSupport and the device facts it answers from.
#include "d3d12/vk/device.h"

namespace rt::d3d12 {
namespace vkd {
void DeviceState::read_subgroup_facts() {
    const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        info.get_instance_proc
            ? info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2")
            : nullptr);
    if (!properties2 || !info.physical) return;
    VkPhysicalDeviceSubgroupSizeControlProperties size_control{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                                               &size_control};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroup};
    properties2(info.physical, &properties);
    // Every group the wave intrinsics map to, because D3D12 promises them all behind the one bool.
    constexpr VkSubgroupFeatureFlags kD3D12WaveOps =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
        VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
    subgroups.wave_ops = (subgroup.supportedOperations & kD3D12WaveOps) == kD3D12WaveOps;
    subgroups.lane_min = size_control.minSubgroupSize ? size_control.minSubgroupSize : subgroup.subgroupSize;
    subgroups.lane_max = size_control.maxSubgroupSize ? size_control.maxSubgroupSize : subgroups.lane_min;
    if (subgroups.lane_max < subgroups.lane_min) subgroups.lane_max = subgroups.lane_min;
    // D3D-121: Intel's D3D12 driver answers a fixed 16..16 on its older integrated GPUs, where Vulkan reports
    // the compiler's whole 8..32 choice. Measured on Xe-LP: UHD 770 (32.0.101.6129), Raptor Lake-S Mobile
    // (101.7092) and Tiger Lake 0x9a78 (101.7088). Discrete Arc is not measured yet (TEST-57), so it keeps the
    // Vulkan range. D3D-280: from Xe-LPG on the driver answers what Vulkan reports (Meteor Lake 0x7d55,
    // 32.0.101.6127: 8..32 on both sides), so there is no fixed answer to mirror and those lines keep the
    // Vulkan range too.
    constexpr uint32_t kIntelVendorId = 0x8086;
    constexpr UINT kIntelD3D12Lanes = 16;
    const uint32_t intel_device_id = properties.properties.deviceID;
    // The Xe-core integrated lines from Xe-LPG on. Device IDs are not generation-ordered (Tiger Lake's 0x9a78
    // sorts above Meteor Lake's), so the ranges are listed out, not compared as a cutoff.
    const bool intel_xe_lpg_or_later =
        (intel_device_id >= 0x7d40 && intel_device_id <= 0x7dc5) ||  // Meteor Lake, Arrow Lake
        (intel_device_id >= 0x64a0 && intel_device_id <= 0x64b6);    // Lunar Lake
    if (properties.properties.vendorID == kIntelVendorId &&
        properties.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU && !intel_xe_lpg_or_later &&
        subgroups.lane_min <= kIntelD3D12Lanes && kIntelD3D12Lanes <= subgroups.lane_max)
        subgroups.lane_min = subgroups.lane_max = kIntelD3D12Lanes;
}

const VkPhysicalDeviceMeshShaderPropertiesEXT& DeviceState::mesh_limits() {
    std::lock_guard lock(mesh_properties_mutex);
    if (mesh_properties_read) return mesh_properties;
    mesh_properties_read = true;
    const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        info.get_instance_proc ? info.get_instance_proc(info.instance, "vkGetPhysicalDeviceProperties2") : nullptr);
    if (!properties2 || !info.physical || !info.mesh_shader) return mesh_properties;
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &mesh_properties};
    properties2(info.physical, &properties);
    mesh_properties.pNext = nullptr;
    return mesh_properties;
}

VkSampleCountFlagBits DeviceState::ms_fallback_samples(VkFormat format) const {
    VkImageFormatProperties props{};
    constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (image_format_properties(info.physical, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                usage, 0, &props) == VK_SUCCESS) {
        for (UINT count = D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT; count > 1; count >>= 1)
            if (props.sampleCounts & count) return VkSampleCountFlagBits(count);
    }
    return VK_SAMPLE_COUNT_1_BIT;
}

HRESULT STDMETHODCALLTYPE Device::CheckFeatureSupport(D3D12_FEATURE feature, void* data, UINT size) {
    constexpr auto method = "ID3D12Device::CheckFeatureSupport";
    log_once("CheckFeatureSupport feature", feature);
    if (!data) return d3d12_trace::result(method, E_INVALIDARG);
    constexpr VkSampleCountFlags d3d12_multisample_sample_counts =
        VK_SAMPLE_COUNT_2_BIT | VK_SAMPLE_COUNT_4_BIT | VK_SAMPLE_COUNT_8_BIT |
        VK_SAMPLE_COUNT_16_BIT | VK_SAMPLE_COUNT_32_BIT;
    switch (feature) {
    case D3D12_FEATURE_FEATURE_LEVELS: {
        if (size != sizeof(D3D12_FEATURE_DATA_FEATURE_LEVELS)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* levels = static_cast<D3D12_FEATURE_DATA_FEATURE_LEVELS*>(data);
        // The host (hardware and WARP) refuses an empty or missing list before reading it.
        if (!levels->NumFeatureLevels || !levels->pFeatureLevelsRequested)
            return d3d12_trace::result(method, E_INVALIDARG);
        D3D_FEATURE_LEVEL best = D3D_FEATURE_LEVEL(0);
        for (UINT i = 0; i < levels->NumFeatureLevels; ++i)
            if (levels->pFeatureLevelsRequested[i] <= D3D_FEATURE_LEVEL_12_1)
                best = std::max(best, levels->pFeatureLevelsRequested[i]);
        levels->MaxSupportedFeatureLevel = best;  // 0 with DXGI_ERROR_UNSUPPORTED, as the host writes it
        if (!best) return d3d12_trace::result(method, DXGI_ERROR_UNSUPPORTED);
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_ARCHITECTURE:
    case D3D12_FEATURE_ARCHITECTURE1: {
        const bool v1 = feature == D3D12_FEATURE_ARCHITECTURE1;
        if (size != (v1 ? sizeof(D3D12_FEATURE_DATA_ARCHITECTURE1) : sizeof(D3D12_FEATURE_DATA_ARCHITECTURE)))
            return d3d12_trace::result(method, E_INVALIDARG);
        auto* arch = static_cast<D3D12_FEATURE_DATA_ARCHITECTURE1*>(data);
        const UINT node = arch->NodeIndex;
        if (node != 0) return d3d12_trace::result(method, E_INVALIDARG);
        // A discrete desktop GPU: not tile-based, no UMA. The console is UMA (question 11); the layer keeps
        // upload heaps host-visible, so the game's upload path still works.
        arch->TileBasedRenderer = FALSE;
        arch->UMA = FALSE;
        arch->CacheCoherentUMA = FALSE;
        if (v1) arch->IsolatedMMU = TRUE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS*>(data);
        *opts = {};
        opts->DoublePrecisionFloatShaderOps = TRUE;
        opts->OutputMergerLogicOp = TRUE;
        opts->MinPrecisionSupport = D3D12_SHADER_MIN_PRECISION_SUPPORT_NONE;
        opts->TiledResourcesTier = D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED;
        opts->ResourceBindingTier = D3D12_RESOURCE_BINDING_TIER_3;  // Bindless descriptor indexing supported
        opts->PSSpecifiedStencilRefSupported = TRUE;
        opts->TypedUAVLoadAdditionalFormats = TRUE;
        opts->ROVsSupported = TRUE;
        opts->ConservativeRasterizationTier = state_.conservative_raster_tier;
        opts->MaxGPUVirtualAddressBitsPerResource = 40;
        opts->StandardSwizzle64KBSupported = FALSE;
        opts->CrossNodeSharingTier = D3D12_CROSS_NODE_SHARING_TIER_NOT_SUPPORTED;
        opts->CrossAdapterRowMajorTextureSupported = FALSE;
        opts->VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation = TRUE;
        opts->ResourceHeapTier = D3D12_RESOURCE_HEAP_TIER_1;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS1: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS1)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS1*>(data);
        const DeviceState::SubgroupFacts& facts = state_.subgroup_facts();
        *opts = {};
        opts->WaveOps = facts.wave_ops;
        opts->WaveLaneCountMin = facts.lane_min;
        opts->WaveLaneCountMax = facts.lane_max;
        // D3D12 counts every lane of the device here, and Vulkan has no such number. This is one full wave
        // (section 4.1): a game that sizes work from it plans for less parallelism than the GPU has, not more.
        opts->TotalLaneCount = facts.lane_max;
        opts->ExpandedComputeResourceStates = TRUE;  // Vulkan has no resource states to expand
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS8: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS8)) return d3d12_trace::result(method, E_INVALIDARG);
        // Vulkan BC image extents are in texels; only the transfer footprints round up to blocks.
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS8*>(data);
        opts->UnalignedBlockTexturesSupported = state_.info.texture_compression_bc;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS2: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS2)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS2*>(data);
        *opts = {};
        opts->DepthBoundsTestSupported = FALSE;
        opts->ProgrammableSamplePositionsTier = D3D12_PROGRAMMABLE_SAMPLE_POSITIONS_TIER_NOT_SUPPORTED;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS3: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS3)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS3*>(data);
        *opts = {};
        opts->CopyQueueTimestampQueriesSupported = FALSE;
        // Only typeless resources set VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT.
        opts->CastingFullyTypedFormatSupported = FALSE;
        opts->WriteBufferImmediateSupportFlags = D3D12_COMMAND_LIST_SUPPORT_FLAG_NONE;
        opts->ViewInstancingTier = D3D12_VIEW_INSTANCING_TIER_NOT_SUPPORTED;
        opts->BarycentricsSupported = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS4: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS4)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS4*>(data);
        *opts = {};
        // GetResourceAllocationInfo implements D3D12_SMALL_MSAA_RESOURCE_PLACEMENT_ALIGNMENT (64 KiB).
        opts->MSAA64KBAlignedTextureSupported = TRUE;
        opts->SharedResourceCompatibilityTier = D3D12_SHARED_RESOURCE_COMPATIBILITY_TIER_0;
        opts->Native16BitShaderOpsSupported = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS5: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS5)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS5*>(data);
        *opts = {};
        opts->SRVOnlyTiledResourceTier3 = FALSE;
        opts->RenderPassesTier = D3D12_RENDER_PASS_TIER_0;
        opts->RaytracingTier = D3D12_RAYTRACING_TIER_NOT_SUPPORTED;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS7: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS7)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS7*>(data);
        *opts = {};
        // Tier 1 is mesh PSOs and DispatchMesh, on VK_EXT_mesh_shader. Amplification shaders are part of the tier
        // but refused at PSO creation (the game has none); OPTIONS9's mesh statistics and full-range render
        // target array index stay FALSE.
        opts->MeshShaderTier =
            state_.info.mesh_shader ? D3D12_MESH_SHADER_TIER_1 : D3D12_MESH_SHADER_TIER_NOT_SUPPORTED;
        opts->SamplerFeedbackTier = D3D12_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS9: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS9)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS9*>(data);
        *opts = {};
        opts->MeshShaderPipelineStatsSupported = FALSE;
        opts->MeshShaderSupportsFullRangeRenderTargetArrayIndex = FALSE;
        opts->AtomicInt64OnTypedResourceSupported = FALSE;
        opts->AtomicInt64OnGroupSharedSupported = FALSE;
        opts->DerivativesInMeshAndAmplificationShadersSupported = FALSE;
        opts->WaveMMATier = D3D12_WAVE_MMA_TIER_NOT_SUPPORTED;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS11: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS11)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS11*>(data);
        *opts = {};
        opts->AtomicInt64OnDescriptorHeapResourceSupported = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS13: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS13)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS13*>(data);
        *opts = {};
        opts->UnrestrictedBufferTextureCopyPitchSupported = FALSE;
        opts->UnrestrictedVertexElementAlignmentSupported = FALSE;
        opts->InvertedViewportHeightFlipsYSupported = FALSE;
        opts->InvertedViewportDepthFlipsZSupported = FALSE;
        opts->TextureCopyBetweenDimensionsSupported = FALSE;
        opts->AlphaBlendFactorSupported = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS14: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS14)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS14*>(data);
        *opts = {};
        opts->AdvancedTextureOpsSupported = FALSE;
        opts->WriteableMSAATexturesSupported = FALSE;
        opts->IndependentFrontAndBackStencilRefMaskSupported = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS15: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS15)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS15*>(data);
        *opts = {};
        opts->TriangleFanSupported = FALSE;
        opts->DynamicIndexBufferStripCutSupported = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS16: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS16)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS16*>(data);
        *opts = {};
        opts->DynamicDepthBiasSupported = FALSE;
        opts->GPUUploadHeapSupported = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS12: {
        // Vulkan 1.3's VkImageFormatListCreateInfo gives a mutable image the same relaxed format casting that
        // D3D12's castable-format lists describe. The layer also implements enhanced barriers (Barrier).
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS12)) return E_INVALIDARG;
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS12*>(data);
        *opts = {};
        opts->MSPrimitivesPipelineStatisticIncludesCulledPrimitives = D3D12_TRI_STATE_UNKNOWN;
        opts->EnhancedBarriersSupported = TRUE;
        opts->RelaxedFormatCastingSupported = TRUE;
        return S_OK;
    }
    case D3D12_FEATURE_D3D12_OPTIONS17: {
        // Non-normalized samplers are core Vulkan (unnormalizedCoordinates), with the restrictions
        // CreateSampler2 checks. No manual write tracking, as the RTX 4090 answers too.
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS17)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS17*>(data);
        *opts = {};
        opts->NonNormalizedCoordinateSamplersSupported = TRUE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS18: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS18)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS18*>(data);
        *opts = {};
        opts->RenderPassesValid = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_D3D12_OPTIONS19: {
        if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS19)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS19*>(data);
        *opts = {};
        opts->MismatchingOutputDimensionsSupported = FALSE;
        opts->SupportedSampleCountsWithNoOutputs = state_.no_output_sample_counts;
        opts->PointSamplingAddressesNeverRoundUp = FALSE;
        opts->RasterizerDesc2Supported = FALSE;
        opts->NarrowQuadrilateralLinesSupported = FALSE;
        opts->AnisoFilterWithPointMipSupported = state_.info.sampler_anisotropy ? TRUE : FALSE;
        opts->MaxSamplerDescriptorHeapSize = D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE;
        opts->MaxSamplerDescriptorHeapSizeWithStaticSamplers = D3D12_MAX_SHADER_VISIBLE_SAMPLER_HEAP_SIZE;
        opts->MaxViewDescriptorHeapSize = D3D12_MAX_SHADER_VISIBLE_DESCRIPTOR_HEAP_SIZE_TIER_2;
        opts->ComputeOnlyCustomHeapSupported = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case compat::kFeatureOptions20: {
        if (size != sizeof(compat::FeatureDataOptions20)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<compat::FeatureDataOptions20*>(data);
        *opts = {};
        opts->ComputeOnlyWriteWatchSupported = FALSE;
        opts->RecreateAtTier = compat::kRecreateAtTierNotSupported;
        return d3d12_trace::result(method, S_OK);
    }
    case compat::kFeatureOptions21: {
        if (size != sizeof(compat::FeatureDataOptions21)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* opts = static_cast<compat::FeatureDataOptions21*>(data);
        *opts = {};
        opts->WorkGraphsTier = compat::kWorkGraphsTierNotSupported;
        opts->ExecuteIndirectTier = compat::kExecuteIndirectTier1_0;
        opts->SampleCmpGradientAndBiasSupported = FALSE;
        opts->ExtendedCommandInfoSupported = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT: {
        if (size != sizeof(D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* va = static_cast<D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT*>(data);
        // The console and PC BDA support 48-bit GPU virtual addresses (section 4.1).
        va->MaxGPUVirtualAddressBitsPerResource = 40;
        va->MaxGPUVirtualAddressBitsPerProcess = 48;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_FORMAT_INFO: {
        if (size != sizeof(D3D12_FEATURE_DATA_FORMAT_INFO)) return E_INVALIDARG;
        auto* info = static_cast<D3D12_FEATURE_DATA_FORMAT_INFO*>(data);
        // Plane count describes the DXGI layout even when the backend cannot create the texture.
        switch (info->Format) {
        case DXGI_FORMAT_R32G8X24_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
        case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT:
        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_D24_UNORM_S8_UINT:
        case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
        case DXGI_FORMAT_X24_TYPELESS_G8_UINT:
        case kXboxD16S8:
        case kXboxR16X8:
        case kXboxX16G8:
        case DXGI_FORMAT_NV12:
        case DXGI_FORMAT_P010:
        case DXGI_FORMAT_P016:
        case DXGI_FORMAT_NV11:
            info->PlaneCount = 2;
            break;
        case DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE:
        case DXGI_FORMAT_SAMPLER_FEEDBACK_MIP_REGION_USED_OPAQUE:
        case DXGI_FORMAT_A4B4G4R4_UNORM:
            info->PlaneCount = 1;
            break;
        default:
            // Native D3D12 accepts UNKNOWN but rejects R1_UNORM and the gaps in the enum.
            if (UINT(info->Format) > DXGI_FORMAT_B4G4R4A4_UNORM || info->Format == DXGI_FORMAT_R1_UNORM)
                return E_INVALIDARG;
            info->PlaneCount = 1;
        }
        return S_OK;
    }
    case D3D12_FEATURE_FORMAT_SUPPORT: {
        if (size != sizeof(D3D12_FEATURE_DATA_FORMAT_SUPPORT)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* fs = static_cast<D3D12_FEATURE_DATA_FORMAT_SUPPORT*>(data);
        fs->Support1 = D3D12_FORMAT_SUPPORT1_NONE;
        fs->Support2 = D3D12_FORMAT_SUPPORT2_NONE;
        // The host runtime's format table (compare_invalid_arguments, "format support:"): a value it has no entry
        // for is E_FAIL, not unsupported: past B4G4R4A4_UNORM (115) up to 188, which includes the planar video
        // formats P208/V208/V408 (130-132), and from 192 up; 189-191 are the sampler-feedback formats and
        // A4B4G4R4. UNKNOWN is a buffer format (raw and structured buffers).
        const UINT format_value = static_cast<UINT>(fs->Format);
        if (format_value > static_cast<UINT>(DXGI_FORMAT_B4G4R4A4_UNORM) &&
            (format_value < 189 || format_value > 191))
            return d3d12_trace::result(method, E_FAIL);
        if (fs->Format == DXGI_FORMAT_UNKNOWN) {
            fs->Support1 = D3D12_FORMAT_SUPPORT1_BUFFER;
            return d3d12_trace::result(method, S_OK);
        }
        const Format fmt = texture_storage_format(fs->Format, false);
        const Format depth_fmt = vulkan_format(fs->Format, true);
        VkFormat vk_fmt = fmt.format != VK_FORMAT_UNDEFINED ? fmt.format : depth_fmt.format;
        // Report what creation makes: a D24 texture on a GPU without Vulkan D24 (AMD) is a D32_SFLOAT_S8_UINT
        // image (texture_format), so its features are D32S8's. Asking D24 itself gave Support1 = 0 there,
        // although CreateCommittedResource(ALLOW_DEPTH_STENCIL) succeeds.
        if (vk_fmt == VK_FORMAT_D24_UNORM_S8_UINT && !state_.depth_usable(vk_fmt))
            vk_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
        if (vk_fmt == VK_FORMAT_UNDEFINED || !state_.format_properties) {
            return d3d12_trace::result(method, DXGI_ERROR_UNSUPPORTED);
        }
        if (fs->Format == DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM) {
            // The host reports this display format as 2D, display, cast-within-bit-layout, back-buffer-cast and
            // video-processor output, and no shader reads. The layer has the 2D resource and the bit-compatible
            // view cast; it has no display scan-out or video processor, so it reports only what it provides.
            fs->Support1 = D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_CAST_WITHIN_BIT_LAYOUT;
            return S_OK;
        }
        VkFormatProperties props{};
        state_.format_properties(state_.info.physical, vk_fmt, &props);
        VkFormatFeatureFlags optimal = props.optimalTilingFeatures;
        VkFormatFeatureFlags buffer = props.bufferFeatures;
        if (fmt.rgb96) {
            // Textures are RGBA32 images that are sampled and copied, nothing else yet (no render target,
            // no unordered access: creation refuses them). Buffers hold the real 12-byte format; the PC
            // runtime (WARP) has no typed unordered access of these formats, in buffers either.
            optimal &= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
            VkFormatProperties narrow{};
            state_.format_properties(state_.info.physical, rgb96_named_format(vk_fmt), &narrow);
            buffer = narrow.bufferFeatures &
                     ~VkFormatFeatureFlags(VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT |
                                           VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_ATOMIC_BIT);
        }

        D3D12_FORMAT_SUPPORT1 s1 = D3D12_FORMAT_SUPPORT1_NONE;
        D3D12_FORMAT_SUPPORT2 s2 = D3D12_FORMAT_SUPPORT2_NONE;

        if (fs->Format == DXGI_FORMAT_A8_UNORM) {
            if (optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) {
                fs->Support1 = D3D12_FORMAT_SUPPORT1_TEXTURE2D | D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                               D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
                if (optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)
                    fs->Support1 |= D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE | D3D12_FORMAT_SUPPORT1_SHADER_GATHER;
                VkImageFormatProperties limits{};
                const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                if (state_.image_format_properties &&
                    state_.image_format_properties(state_.info.physical, vk_fmt, VK_IMAGE_TYPE_2D,
                                                   VK_IMAGE_TILING_OPTIMAL, usage, 0, &limits) == VK_SUCCESS &&
                    limits.maxMipLevels > 1)
                    fs->Support1 |= D3D12_FORMAT_SUPPORT1_MIP;
            }
            return d3d12_trace::result(method, S_OK);
        }

        // D3D12 disallows typed buffer views for the RGBA8 and BGRA8 sRGB formats (including BGRX8).
        // Vulkan can still advertise buffer features for their backing formats.
        if (buffer != 0 && vk_fmt != VK_FORMAT_R8G8B8A8_SRGB && vk_fmt != VK_FORMAT_B8G8R8A8_SRGB)
            s1 |= D3D12_FORMAT_SUPPORT1_BUFFER;
        // Only what CreateGraphicsPipelineState's input layouts accept (vertex_format): R8/R16 SNORM and SINT
        // have Vulkan vertex support but no input-layout mapping yet.
        VkFormat vertex_vk = VK_FORMAT_UNDEFINED;
        UINT vertex_bytes = 0;
        if ((buffer & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) && vertex_format(fs->Format, vertex_vk, vertex_bytes))
            s1 |= D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER;
        if (fs->Format == DXGI_FORMAT_R16_UINT || fs->Format == DXGI_FORMAT_R32_UINT)
            s1 |= D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER;

        if (optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) {
            s1 |= D3D12_FORMAT_SUPPORT1_TEXTURE1D | D3D12_FORMAT_SUPPORT1_TEXTURE2D |
                  D3D12_FORMAT_SUPPORT1_TEXTURE3D | D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                  D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
        }
        if (buffer & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT) {
            s1 |= D3D12_FORMAT_SUPPORT1_SHADER_LOAD;
        }
        if (optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) {
            s1 |= D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE;
        }
        if (optimal & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) {
            s1 |= D3D12_FORMAT_SUPPORT1_RENDER_TARGET;
            // A D3D12 multisample resolve needs the same image usages as texture_create_info(): colour
            // attachment plus transfer source/destination (and the ordinary sampled usage).
            VkImageFormatProperties image_properties{};
            const VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            const VkImageCreateFlags flags = fmt.typeless ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
            if (state_.image_format_properties &&
                state_.image_format_properties(state_.info.physical, vk_fmt, VK_IMAGE_TYPE_2D,
                                               VK_IMAGE_TILING_OPTIMAL, usage, flags, &image_properties) == VK_SUCCESS &&
                (image_properties.sampleCounts & d3d12_multisample_sample_counts)) {
                s1 |= D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET |
                      D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE;
                if ((optimal & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) && !fmt.typeless &&
                    fmt.aspects == VK_IMAGE_ASPECT_COLOR_BIT && bootytrap::gfx10::format_from_vulkan(vk_fmt) &&
                    state_.bindless && state_.bindless->supports_ms_class(DeviceState::numeric_class(vk_fmt)))
                    s1 |= D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD;
            }
        }
        if (optimal & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) {
            s1 |= D3D12_FORMAT_SUPPORT1_BLENDABLE;
        }
        if (optimal & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
            s1 |= D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL;
        }
        // B8G8R8X8 has no typed UAV in D3D12 (texture_format refuses it), whatever the BGRA8 image could do.
        if (!alpha_unused(fs->Format) && ((optimal & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ||
                                          (buffer & VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT))) {
            s1 |= D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
            // A typed UAV texture read is not a storage-image read: the translator reads it through the
            // texture's sampled binding with the T#'s numeric type (rdna2spirv.py image_read_typed), so a
            // format that can be stored can be read. Typed buffer UAVs share the store side's limits: the layer
            // creates no buffer UAV views yet, and rdna2spirv.py FORMATS decodes only some buffer formats.
            s2 |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE | D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD;
            // Image atomics go through the r32ui storage view, which an R32_UINT UAV view gets
            // (StorageViews::r32ui). Today that is 2D UAVs only: the translator's image atomics cover 2D and 3D,
            // the bindless set has r32ui slots for those two, and the layer creates no 3D UAV views yet. There
            // is no image_atomic_swap, so no exchange.
            if (vk_fmt == VK_FORMAT_R32_UINT && (optimal & VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT)) {
                s2 |= D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS |
                      D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE |
                      D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX |
                      D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX;
            }
        }
        {
            // D3D12's per-format rules, as native D3D12 reports them (RX 9070 XT, AMD 26.11.2, and WARP):
            // the Vulkan feature bits above say what the image can do, not what D3D12 lets the format do.
            const Format& chosen = fmt.format != VK_FORMAT_UNDEFINED ? fmt : depth_fmt;
            const bool depth = (chosen.aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
            const bool block_compressed = vk_fmt >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && vk_fmt <= VK_FORMAT_BC7_SRGB_BLOCK;
            // Gathers read the sampled view like a sample does (OpImageGather); the host reports one with the other.
            if (s1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) s1 |= D3D12_FORMAT_SUPPORT1_SHADER_GATHER;
            // A mip chain where the image can have one (asked with its sampled or depth-stencil usage).
            if (s1 & (D3D12_FORMAT_SUPPORT1_TEXTURE1D | D3D12_FORMAT_SUPPORT1_TEXTURE2D |
                      D3D12_FORMAT_SUPPORT1_TEXTURE3D | D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                      D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL)) {
                const VkImageUsageFlags usage = depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                      : VK_IMAGE_USAGE_SAMPLED_BIT;
                VkImageFormatProperties limits{};
                if (state_.image_format_properties &&
                    state_.image_format_properties(state_.info.physical, vk_fmt, VK_IMAGE_TYPE_2D,
                                                   VK_IMAGE_TILING_OPTIMAL, usage,
                                                   chosen.typeless ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0,
                                                   &limits) == VK_SUCCESS &&
                    limits.maxMipLevels > 1)
                    s1 |= D3D12_FORMAT_SUPPORT1_MIP;
                // Depth formats multisample as depth-stencil targets; the colour-attachment check above never
                // sees them. Same usages as MULTISAMPLE_QUALITY_LEVELS and resource creation ask for.
                if (depth && !chosen.typeless && (s1 & D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL) &&
                    state_.image_format_properties &&
                    state_.image_format_properties(state_.info.physical, vk_fmt, VK_IMAGE_TYPE_2D,
                                                   VK_IMAGE_TILING_OPTIMAL,
                                                   VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                                   0, &limits) == VK_SUCCESS &&
                    (limits.sampleCounts & d3d12_multisample_sample_counts))
                    s1 |= D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET;
            }
            // No resolve of integer formats (ResolveSubresource takes float, UNORM and SNORM only).
            if (DeviceState::numeric_class(vk_fmt) != 0) s1 &= ~D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE;
            // Block-compressed textures are 2D, 3D or cubes: 1D has no 4x4 blocks.
            if (block_compressed) s1 &= ~D3D12_FORMAT_SUPPORT1_TEXTURE1D;
            // Depth formats are 2D and cube resources whose shaders read and write them through a colour view
            // (R32_FLOAT, R24_UNORM_X8_TYPELESS, ...): not 3D, not shader resources or UAVs themselves (NVIDIA
            // gives D32_SFLOAT and D16_UNORM STORAGE_IMAGE). Native D3D12 also allows 1D, but the layer refuses
            // 1D depth-stencil resources (CreateCommittedResource).
            if (depth) {
                s1 &= ~(D3D12_FORMAT_SUPPORT1_TEXTURE1D | D3D12_FORMAT_SUPPORT1_TEXTURE3D | D3D12_FORMAT_SUPPORT1_SHADER_LOAD |
                        D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE | D3D12_FORMAT_SUPPORT1_SHADER_GATHER |
                        D3D12_FORMAT_SUPPORT1_BUFFER | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER |
                        D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW);
                s2 = D3D12_FORMAT_SUPPORT2_NONE;
            }
            // A TYPELESS format is only storage: views give it a type, so it is a texture with mips and
            // nothing a view would do (no buffer, shader, render-target or UAV use of its own).
            if (chosen.typeless) {
                s1 &= D3D12_FORMAT_SUPPORT1_TEXTURE1D | D3D12_FORMAT_SUPPORT1_TEXTURE2D |
                      D3D12_FORMAT_SUPPORT1_TEXTURE3D | D3D12_FORMAT_SUPPORT1_TEXTURECUBE |
                      D3D12_FORMAT_SUPPORT1_MIP;
                s2 = D3D12_FORMAT_SUPPORT2_NONE;
            }
        }
        if (fs->Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && state_.r9g9b9e5_uav_emulated) {
            s1 |= D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
            // Reads go through the sampled E5B9G9R9 view, like every typed UAV read (see above).
            s2 |= D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE | D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD;
        }
        if (fs->Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) {
            // Keep the native attachment and resolve bits. Blending and shader multisample loads remain masked.
            s1 &= ~(D3D12_FORMAT_SUPPORT1_BLENDABLE | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL |
                    D3D12_FORMAT_SUPPORT1_MULTISAMPLE_LOAD);
        }
        fs->Support1 = s1;
        fs->Support2 = s2;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS: {
        if (size != sizeof(D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* levels = static_cast<D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS*>(data);
        // RTX 5070 / 621.14/621.24: a format outside the runtime's table (and R1_UNORM) fails with the caller's
        // output untouched; a known format clears it before the sample count is checked.
        const UINT format_id = UINT(levels->Format);
        if (levels->Format == DXGI_FORMAT_R1_UNORM ||
            !(format_id <= DXGI_FORMAT_B4G4R4A4_UNORM ||
              (format_id >= DXGI_FORMAT_SAMPLER_FEEDBACK_MIN_MIP_OPAQUE &&
               format_id <= DXGI_FORMAT_A4B4G4R4_UNORM)))
            return d3d12_trace::result(method, E_FAIL);
        levels->NumQualityLevels = 0;
        // TILED_RESOURCE asks about tiled (reserved, 64KB_UNDEFINED_SWIZZLE) textures. Measured natively on an
        // RX 7800 XT, a Radeon iGPU and WARP: 1x and 4x keep the plain answer, every other count has none, and a
        // format without a tile shape (96-bit) has none at any count. That is GetResourceAllocationInfo's rule
        // here (tiled MSAA is 4x only). 128-bit formats at 4x: the AMD drivers answer 0, WARP and the RTX 5070 Ti
        // allocate them; this follows the latter, as the allocation path does.
        // RTX 5070 / 621.14: undefined flag bits are ignored; bad counts fail, known formats have 1x.
        const bool tiled = (levels->Flags & D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_TILED_RESOURCE) != 0;
        if (levels->SampleCount == 0 || levels->SampleCount > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT)
            return d3d12_trace::result(method, E_FAIL);
        Format format = texture_storage_format(levels->Format, false);
        if (levels->SampleCount == 1) {
            levels->NumQualityLevels = tiled && format.rgb96 ? 0 : 1;
            return d3d12_trace::result(method, S_OK);
        }
        if ((levels->SampleCount & (levels->SampleCount - 1)) != 0)
            return d3d12_trace::result(method, S_OK);
        const bool alpha_only = levels->Format == DXGI_FORMAT_A8_UNORM;
        if (alpha_only && levels->SampleCount != 1) return d3d12_trace::result(method, S_OK);
        if (levels->Format == DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM && levels->SampleCount != 1)
            return d3d12_trace::result(method, S_OK);  // single-sample 2D only; no quality levels
        if (format.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) {
            D3D12_RESOURCE_DESC depth_desc{};
            depth_desc.Format = levels->Format;
            depth_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
            format = state_.texture_format(depth_desc);  // includes the D24-to-D32 fallback used by creation
        }
        if (format.format == VK_FORMAT_UNDEFINED || !state_.image_format_properties)
            return d3d12_trace::result(method, S_OK);
        if (format.rgb96) return d3d12_trace::result(method, S_OK);  // no 96-bit render targets yet

        // Vulkan exposes one standard sample pattern per supported count, so each supported count maps to
        // one D3D12 quality level (quality index 0). Query the matching colour or depth/stencil attachment
        // usage, plus the transfer and sampled usages used by the resource implementation.
        VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                  VK_IMAGE_USAGE_SAMPLED_BIT;
        if (format.aspects & VK_IMAGE_ASPECT_COLOR_BIT) {
            if (!alpha_only) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        } else if (format.aspects & VK_IMAGE_ASPECT_DEPTH_BIT)
            usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        else
            return d3d12_trace::result(method, DXGI_ERROR_UNSUPPORTED);
        const VkImageCreateFlags flags = format.typeless ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        VkImageFormatProperties image_properties{};
        const VkResult result = state_.image_format_properties(state_.info.physical, format.format,
                                                               VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                               usage, flags, &image_properties);
        const VkSampleCountFlagBits samples = VkSampleCountFlagBits(levels->SampleCount);
        if (result == VK_SUCCESS && (image_properties.sampleCounts & samples))
            levels->NumQualityLevels = 1;
        if (tiled && levels->SampleCount != 1 && levels->SampleCount != 4) levels->NumQualityLevels = 0;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_SHADER_MODEL: {
        if (size != sizeof(D3D12_FEATURE_DATA_SHADER_MODEL)) return E_INVALIDARG;
        auto* model = static_cast<D3D12_FEATURE_DATA_SHADER_MODEL*>(data);
        // Measured against the host PC runtime: a request above the supported model is clamped down to it, 5.1
        // is echoed because it is D3D12's own baseline (WARP and the RTX 5070 both answer it with S_OK), and a
        // value below it is refused with E_INVALIDARG (0x5f crashed the host, so the test does not probe it).
        // Refuse the same way instead of echoing an unrepresentable value back: below 5.1, and between 5.1 and
        // 6.0, where no runtime defines a model (0x52-0x5f; E_INVALIDARG on the host runtime of an RTX 5070).
        const UINT requested = static_cast<UINT>(model->HighestShaderModel);
        if (requested < D3D_SHADER_MODEL_5_1 ||
            (requested > D3D_SHADER_MODEL_5_1 && requested < D3D_SHADER_MODEL_6_0))
            return E_INVALIDARG;
        if (model->HighestShaderModel > kHighestShaderModel) model->HighestShaderModel = kHighestShaderModel;
        return S_OK;
    }
    case D3D12_FEATURE_ROOT_SIGNATURE: {
        if (size != sizeof(D3D12_FEATURE_DATA_ROOT_SIGNATURE)) return E_INVALIDARG;
        auto* root = static_cast<D3D12_FEATURE_DATA_ROOT_SIGNATURE*>(data);
        // 1.0 to 1.2 are defined (1.2 by number: not every SDK names it). The host refuses anything else and leaves
        // the value alone (RTX 4070 Laptop 621.24 and WARP), so only 1.2 is clamped.
        const UINT requested = static_cast<UINT>(root->HighestVersion);
        if (requested < static_cast<UINT>(D3D_ROOT_SIGNATURE_VERSION_1_0) || requested > 0x3) return E_INVALIDARG;
        if (root->HighestVersion > kHighestRootSignatureVersion)
            root->HighestVersion = kHighestRootSignatureVersion;
        return S_OK;
    }
    case D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_SUPPORT: {
        if (size != sizeof(D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT))
            return d3d12_trace::result(method, E_INVALIDARG);
        auto* prot = static_cast<D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_SUPPORT*>(data);
        prot->Support = D3D12_PROTECTED_RESOURCE_SESSION_SUPPORT_FLAG_NONE;
        if (prot->NodeIndex != 0) return d3d12_trace::result(method, E_INVALIDARG);
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_TYPE_COUNT: {
        if (size != sizeof(D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_TYPE_COUNT))
            return d3d12_trace::result(method, E_INVALIDARG);
        auto* prot_count = static_cast<D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_TYPE_COUNT*>(data);
        if (prot_count->NodeIndex != 0) return d3d12_trace::result(method, E_INVALIDARG);
        prot_count->Count = 0;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_TYPES: {
        if (size != sizeof(D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_TYPES))
            return d3d12_trace::result(method, E_INVALIDARG);
        const auto* prot_types = static_cast<const D3D12_FEATURE_DATA_PROTECTED_RESOURCE_SESSION_TYPES*>(data);
        // Zero protected resource session types exist, so only Count == 0 on node 0 matches TYPE_COUNT.
        if (prot_types->NodeIndex != 0 || prot_types->Count != 0)
            return d3d12_trace::result(method, E_INVALIDARG);
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_SHADER_CACHE: {
        if (size != sizeof(D3D12_FEATURE_DATA_SHADER_CACHE)) return d3d12_trace::result(method, E_INVALIDARG);
        static_cast<D3D12_FEATURE_DATA_SHADER_CACHE*>(data)->SupportFlags = D3D12_SHADER_CACHE_SUPPORT_NONE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_COMMAND_QUEUE_PRIORITY: {
        if (size != sizeof(D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY))
            return d3d12_trace::result(method, E_INVALIDARG);
        auto* prio = static_cast<D3D12_FEATURE_DATA_COMMAND_QUEUE_PRIORITY*>(data);
        prio->PriorityForTypeIsSupported = FALSE;
        if (UINT(prio->CommandListType) > D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE ||
            (prio->Priority != D3D12_COMMAND_QUEUE_PRIORITY_NORMAL &&
             prio->Priority != D3D12_COMMAND_QUEUE_PRIORITY_HIGH &&
             prio->Priority != D3D12_COMMAND_QUEUE_PRIORITY_GLOBAL_REALTIME))
            return d3d12_trace::result(method, E_INVALIDARG);
        // DIRECT/COMPUTE/COPY report NORMAL only: all VkQueues share priority 1.0f (HIGH has no distinct scheduling)
        // and GLOBAL_REALTIME is refused in CreateCommandQueue.
        const bool supported_type = prio->CommandListType == D3D12_COMMAND_LIST_TYPE_DIRECT ||
                                    prio->CommandListType == D3D12_COMMAND_LIST_TYPE_COMPUTE ||
                                    prio->CommandListType == D3D12_COMMAND_LIST_TYPE_COPY;
        const bool supported_priority = prio->Priority == D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        prio->PriorityForTypeIsSupported = (supported_type && supported_priority) ? TRUE : FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_EXISTING_HEAPS:
        return write_supported_feature<D3D12_FEATURE_DATA_EXISTING_HEAPS>(
            method, data, size, state_.get_host_pointer_properties ? TRUE : FALSE);
    case D3D12_FEATURE_SERIALIZATION: {
        if (size != sizeof(D3D12_FEATURE_DATA_SERIALIZATION)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* ser = static_cast<D3D12_FEATURE_DATA_SERIALIZATION*>(data);
        ser->HeapSerializationTier = D3D12_HEAP_SERIALIZATION_TIER_0;
        if (ser->NodeIndex != 0) return d3d12_trace::result(method, E_INVALIDARG);
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_CROSS_NODE: {
        if (size != sizeof(D3D12_FEATURE_DATA_CROSS_NODE)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* cross = static_cast<D3D12_FEATURE_DATA_CROSS_NODE*>(data);
        cross->SharingTier = D3D12_CROSS_NODE_SHARING_TIER_NOT_SUPPORTED;
        cross->AtomicShaderInstructions = FALSE;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_DISPLAYABLE: {
        if (size != sizeof(D3D12_FEATURE_DATA_DISPLAYABLE)) return d3d12_trace::result(method, E_INVALIDARG);
        auto* disp = static_cast<D3D12_FEATURE_DATA_DISPLAYABLE*>(data);
        disp->DisplayableTexture = FALSE;
        disp->SharedResourceCompatibilityTier = D3D12_SHARED_RESOURCE_COMPATIBILITY_TIER_0;
        return d3d12_trace::result(method, S_OK);
    }
    case D3D12_FEATURE_QUERY_META_COMMAND:
        // EnumerateMetaCommands reports 0 meta-commands, so any query is rejected (as on host D3D12).
        return d3d12_trace::result(method, E_INVALIDARG);
    case compat::kFeaturePredication:
        return write_supported_feature<compat::FeatureSupportFlag>(
            method, data, size, state_.info.conditional_rendering ? TRUE : FALSE);
    case compat::kFeatureApplicationSpecificDriverState:
        return write_supported_feature<compat::FeatureSupportFlag>(method, data, size, FALSE);
    case compat::kFeatureBytecodeBypassHashSupported:
        return write_supported_feature<compat::FeatureSupportFlag>(method, data, size, FALSE);
    default:
        // Not answered yet. The log above lists every query; answers are added as the trace asks for them.
        return d3d12_trace::result(method, E_INVALIDARG);
    }
}
}  // namespace vkd
}  // namespace rt::d3d12
