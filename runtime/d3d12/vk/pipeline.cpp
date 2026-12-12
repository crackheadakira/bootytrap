// Pipeline state: D3D12 -> Vulkan state, cached PSO keys, stream parsing, the compile pool, compute pipelines.
#include "diag/gpu_kinds.h"
#include "d3d12/vk/device.h"
#include "diag/pipeline_stats.h"
#include "os/clock.h"
#include "os/thread.h"
#include "diag/pso_feedback.h"

namespace rt::d3d12 {
namespace vkd {
// DXGI -> Vulkan for vertex attributes, with each element's size for D3D12_APPEND_ALIGNED_ELEMENT.
bool vertex_format(DXGI_FORMAT format, VkFormat& out, UINT& bytes) {
    struct Row {
        DXGI_FORMAT dxgi;
        VkFormat vk;
        UINT bytes;
    };
    static constexpr Row rows[] = {
        {DXGI_FORMAT_R32G32B32A32_FLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, 16},
        {DXGI_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_UINT, 16},
        {DXGI_FORMAT_R32G32B32A32_SINT, VK_FORMAT_R32G32B32A32_SINT, 16},
        {DXGI_FORMAT_R32G32B32_FLOAT, VK_FORMAT_R32G32B32_SFLOAT, 12},
        {DXGI_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_UINT, 12},
        {DXGI_FORMAT_R32G32B32_SINT, VK_FORMAT_R32G32B32_SINT, 12},
        {DXGI_FORMAT_R32G32_FLOAT, VK_FORMAT_R32G32_SFLOAT, 8},
        {DXGI_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_UINT, 8},
        {DXGI_FORMAT_R32G32_SINT, VK_FORMAT_R32G32_SINT, 8},
        {DXGI_FORMAT_R32_FLOAT, VK_FORMAT_R32_SFLOAT, 4},
        {DXGI_FORMAT_R32_UINT, VK_FORMAT_R32_UINT, 4},
        {DXGI_FORMAT_R32_SINT, VK_FORMAT_R32_SINT, 4},
        {DXGI_FORMAT_R16G16B16A16_FLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 8},
        {DXGI_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_UNORM, 8},
        {DXGI_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_SNORM, 8},
        {DXGI_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_UINT, 8},
        {DXGI_FORMAT_R16G16B16A16_SINT, VK_FORMAT_R16G16B16A16_SINT, 8},
        {DXGI_FORMAT_R16G16_FLOAT, VK_FORMAT_R16G16_SFLOAT, 4},
        {DXGI_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_UNORM, 4},
        {DXGI_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_SNORM, 4},
        {DXGI_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_UINT, 4},
        {DXGI_FORMAT_R16G16_SINT, VK_FORMAT_R16G16_SINT, 4},
        {DXGI_FORMAT_R16_FLOAT, VK_FORMAT_R16_SFLOAT, 2},
        {DXGI_FORMAT_R16_UNORM, VK_FORMAT_R16_UNORM, 2},
        {DXGI_FORMAT_R16_SNORM, VK_FORMAT_R16_SNORM, 2},
        {DXGI_FORMAT_R16_UINT, VK_FORMAT_R16_UINT, 2},
        {DXGI_FORMAT_R16_SINT, VK_FORMAT_R16_SINT, 2},
        {DXGI_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, 4},
        {DXGI_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_SNORM, 4},
        {DXGI_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_UINT, 4},
        {DXGI_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_SINT, 4},
        {DXGI_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, 4},
        {DXGI_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM, 2},
        {DXGI_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_SNORM, 2},
        {DXGI_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_UINT, 2},
        {DXGI_FORMAT_R8G8_SINT, VK_FORMAT_R8G8_SINT, 2},
        {DXGI_FORMAT_R8_UNORM, VK_FORMAT_R8_UNORM, 1},
        {DXGI_FORMAT_R8_SNORM, VK_FORMAT_R8_SNORM, 1},
        {DXGI_FORMAT_R8_UINT, VK_FORMAT_R8_UINT, 1},
        {DXGI_FORMAT_R8_SINT, VK_FORMAT_R8_SINT, 1},
        {DXGI_FORMAT_R10G10B10A2_UNORM, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4},
        {DXGI_FORMAT_R10G10B10A2_UINT, VK_FORMAT_A2B10G10R10_UINT_PACK32, 4},
        {DXGI_FORMAT_R11G11B10_FLOAT, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4},
    };
    for (const Row& row : rows)
        if (row.dxgi == format) {
            out = row.vk;
            bytes = row.bytes;
            return true;
        }
    return false;
}

VkBlendFactor blend_factor(D3D12_BLEND blend) {
    switch (blend) {
    case D3D12_BLEND_ZERO: return VK_BLEND_FACTOR_ZERO;
    case D3D12_BLEND_ONE: return VK_BLEND_FACTOR_ONE;
    case D3D12_BLEND_SRC_COLOR: return VK_BLEND_FACTOR_SRC_COLOR;
    case D3D12_BLEND_INV_SRC_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case D3D12_BLEND_SRC_ALPHA: return VK_BLEND_FACTOR_SRC_ALPHA;
    case D3D12_BLEND_INV_SRC_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case D3D12_BLEND_DEST_ALPHA: return VK_BLEND_FACTOR_DST_ALPHA;
    case D3D12_BLEND_INV_DEST_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case D3D12_BLEND_DEST_COLOR: return VK_BLEND_FACTOR_DST_COLOR;
    case D3D12_BLEND_INV_DEST_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case D3D12_BLEND_SRC_ALPHA_SAT: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case D3D12_BLEND_BLEND_FACTOR: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case D3D12_BLEND_INV_BLEND_FACTOR: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case D3D12_BLEND_SRC1_COLOR: return VK_BLEND_FACTOR_SRC1_COLOR;
    case D3D12_BLEND_INV_SRC1_COLOR: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case D3D12_BLEND_SRC1_ALPHA: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case D3D12_BLEND_INV_SRC1_ALPHA: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case D3D12_BLEND_ALPHA_FACTOR: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case D3D12_BLEND_INV_ALPHA_FACTOR: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp blend_op(D3D12_BLEND_OP op) {
    switch (op) {
    case D3D12_BLEND_OP_SUBTRACT: return VK_BLEND_OP_SUBTRACT;
    case D3D12_BLEND_OP_REV_SUBTRACT: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case D3D12_BLEND_OP_MIN: return VK_BLEND_OP_MIN;
    case D3D12_BLEND_OP_MAX: return VK_BLEND_OP_MAX;
    default: return VK_BLEND_OP_ADD;
    }
}

// D3D12 and Vulkan list the logic ops in different orders, so each is named.
VkLogicOp logic_op(D3D12_LOGIC_OP op) {
    switch (op) {
    case D3D12_LOGIC_OP_CLEAR: return VK_LOGIC_OP_CLEAR;
    case D3D12_LOGIC_OP_SET: return VK_LOGIC_OP_SET;
    case D3D12_LOGIC_OP_COPY: return VK_LOGIC_OP_COPY;
    case D3D12_LOGIC_OP_COPY_INVERTED: return VK_LOGIC_OP_COPY_INVERTED;
    case D3D12_LOGIC_OP_NOOP: return VK_LOGIC_OP_NO_OP;
    case D3D12_LOGIC_OP_INVERT: return VK_LOGIC_OP_INVERT;
    case D3D12_LOGIC_OP_AND: return VK_LOGIC_OP_AND;
    case D3D12_LOGIC_OP_NAND: return VK_LOGIC_OP_NAND;
    case D3D12_LOGIC_OP_OR: return VK_LOGIC_OP_OR;
    case D3D12_LOGIC_OP_NOR: return VK_LOGIC_OP_NOR;
    case D3D12_LOGIC_OP_XOR: return VK_LOGIC_OP_XOR;
    case D3D12_LOGIC_OP_EQUIV: return VK_LOGIC_OP_EQUIVALENT;
    case D3D12_LOGIC_OP_AND_REVERSE: return VK_LOGIC_OP_AND_REVERSE;
    case D3D12_LOGIC_OP_AND_INVERTED: return VK_LOGIC_OP_AND_INVERTED;
    case D3D12_LOGIC_OP_OR_REVERSE: return VK_LOGIC_OP_OR_REVERSE;
    case D3D12_LOGIC_OP_OR_INVERTED: return VK_LOGIC_OP_OR_INVERTED;
    default: return VK_LOGIC_OP_COPY;
    }
}

// D3D12_COMPARISON_FUNC (NEVER = 1 .. ALWAYS = 8) and D3D12_STENCIL_OP (KEEP = 1 .. DECR = 8) list their values
// in Vulkan's order, starting at 1 instead of 0.
VkCompareOp compare_op(D3D12_COMPARISON_FUNC func) {
    const int value = int(func);
    return value >= 1 && value <= 8 ? VkCompareOp(value - 1) : VK_COMPARE_OP_ALWAYS;
}
VkStencilOp stencil_op(D3D12_STENCIL_OP op) {
    const int value = int(op);
    return value >= 1 && value <= 8 ? VkStencilOp(value - 1) : VK_STENCIL_OP_KEEP;
}

VkStencilOpState stencil_face(const D3D12_DEPTH_STENCILOP_DESC& face, UINT8 read_mask, UINT8 write_mask) {
    VkStencilOpState state{};
    state.failOp = stencil_op(face.StencilFailOp);
    state.passOp = stencil_op(face.StencilPassOp);
    state.depthFailOp = stencil_op(face.StencilDepthFailOp);
    state.compareOp = compare_op(face.StencilFunc);
    state.compareMask = read_mask;
    state.writeMask = write_mask;
    return state;
}

bool equal_semantic(const std::string& a, const char* b) {
    if (!b || a.size() != std::strlen(b)) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i]))) return false;
    return true;
}

// The S#s a shader builds from immediates (literal_samplers in its index entry) are named by no heap slot, so
// nothing else gives them a sampler and a hash-table key: without this their lookup finds the fallback sampler
// (index 0) and the shader samples with the wrong filter and address modes (docs/design.md, Literal samplers).
// Registering is idempotent and also runs when the pipeline is created again.
void register_literal_samplers(DeviceState& device, const bootytrap::ShaderEntry& entry) {
    for (const bootytrap::gfx10::SamplerWords& words : entry.literal_samplers)
        if (!device.bind_sampler(words))
            log_once("a shader's literal S# got no sampler (no bindless set, or its sampler array is full); "
                     "literal S#s in that shader:",
                     int(entry.literal_samplers.size()));
}

// Whether the input layout has an element for every ordinary (non-system-value) input of the vertex shader.
bool layout_feeds(const bootytrap::ShaderEntry& vs, const D3D12_INPUT_LAYOUT_DESC& layout) {
    for (const auto& input : vs.input_signature) {
        if (input.system_value) continue;
        bool fed = false;
        for (UINT i = 0; i < layout.NumElements && !fed; ++i)
            fed = layout.pInputElementDescs[i].SemanticIndex == input.semantic_index &&
                  equal_semantic(input.semantic, layout.pInputElementDescs[i].SemanticName);
        if (!fed) return false;
    }
    return true;
}

// From the unpacked container (an SGD5 record keys as the container it unpacks to), through shader_info.
void key_shader(bootytrap::cached_pso::KeyBuilder& key, const char* stage, const D3D12_SHADER_BYTECODE& code) {
    const ShaderInfo* info = shader_info(code);
    const std::size_t size = info ? info->container_size : 0;
    key.tag(stage).u32(std::uint32_t(size)).u32(std::uint32_t(std::uint64_t(size) >> 32));
    if (info && info->keyed_by_checksum) {
        key.bytes(info->checksum.data(), 16);
        return;
    }
    const std::uint64_t h = info ? info->fnv : 0xcbf29ce484222325ull;
    key.u32(std::uint32_t(h)).u32(std::uint32_t(h >> 32));
}

// The parts of a compute description the PC runtime matches a cached PSO against (not Flags, measured).
bootytrap::cached_pso::Key pipeline_key(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc) {
    bootytrap::cached_pso::KeyBuilder key;
    key.tag("compute");
    key_root_signature(key, desc.pRootSignature);
    key_shader(key, "cs", desc.CS);
    key.u32(desc.NodeMask);
    return bootytrap::sha256_hex(key.data());
}

bootytrap::cached_pso::Key pipeline_key(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc) {
    bootytrap::cached_pso::KeyBuilder key;
    key.tag("graphics");
    key_root_signature(key, desc.pRootSignature);
    key_shader(key, "vs", desc.VS);
    key_shader(key, "ps", desc.PS);
    key_shader(key, "ds", desc.DS);
    key_shader(key, "hs", desc.HS);
    key_shader(key, "gs", desc.GS);
    const D3D12_STREAM_OUTPUT_DESC& so = desc.StreamOutput;
    key.u32(so.pSODeclaration ? so.NumEntries : 0);
    for (UINT i = 0; so.pSODeclaration && i < so.NumEntries; ++i) {
        const D3D12_SO_DECLARATION_ENTRY& e = so.pSODeclaration[i];
        key.u32(e.Stream).text(e.SemanticName).u32(e.SemanticIndex).u32(e.StartComponent).u32(e.ComponentCount);
        key.u32(e.OutputSlot);
    }
    key.u32(so.pBufferStrides ? so.NumStrides : 0);
    for (UINT i = 0; so.pBufferStrides && i < so.NumStrides; ++i) key.u32(so.pBufferStrides[i]);
    key.u32(so.RasterizedStream);
    const D3D12_BLEND_DESC& blend = desc.BlendState;
    key.u32(blend.AlphaToCoverageEnable).u32(blend.IndependentBlendEnable);
    for (const D3D12_RENDER_TARGET_BLEND_DESC& t : blend.RenderTarget)
        key.u32(t.BlendEnable).u32(t.LogicOpEnable).u32(t.SrcBlend).u32(t.DestBlend).u32(t.BlendOp).u32(t.SrcBlendAlpha)
            .u32(t.DestBlendAlpha).u32(t.BlendOpAlpha).u32(t.LogicOp).u32(t.RenderTargetWriteMask);
    key.u32(desc.SampleMask);
    const D3D12_RASTERIZER_DESC& r = desc.RasterizerState;
    std::uint32_t bias_clamp = 0, slope = 0;
    std::memcpy(&bias_clamp, &r.DepthBiasClamp, 4);
    std::memcpy(&slope, &r.SlopeScaledDepthBias, 4);
    key.u32(r.FillMode).u32(r.CullMode).u32(r.FrontCounterClockwise).u32(std::uint32_t(r.DepthBias)).u32(bias_clamp);
    key.u32(slope).u32(r.DepthClipEnable).u32(r.MultisampleEnable).u32(r.AntialiasedLineEnable);
    key.u32(r.ForcedSampleCount).u32(r.ConservativeRaster);
    const D3D12_DEPTH_STENCIL_DESC& d = desc.DepthStencilState;
    key.u32(d.DepthEnable).u32(d.DepthWriteMask).u32(d.DepthFunc).u32(d.StencilEnable).u32(d.StencilReadMask);
    key.u32(d.StencilWriteMask);
    for (const D3D12_DEPTH_STENCILOP_DESC& face : {d.FrontFace, d.BackFace})
        key.u32(face.StencilFailOp).u32(face.StencilDepthFailOp).u32(face.StencilPassOp).u32(face.StencilFunc);
    const D3D12_INPUT_LAYOUT_DESC& input = desc.InputLayout;
    key.u32(input.pInputElementDescs ? input.NumElements : 0);
    for (UINT i = 0; input.pInputElementDescs && i < input.NumElements; ++i) {
        const D3D12_INPUT_ELEMENT_DESC& e = input.pInputElementDescs[i];
        key.text(e.SemanticName).u32(e.SemanticIndex).u32(e.Format).u32(e.InputSlot).u32(e.AlignedByteOffset);
        key.u32(e.InputSlotClass).u32(e.InstanceDataStepRate);
    }
    key.u32(desc.IBStripCutValue).u32(desc.PrimitiveTopologyType).u32(desc.NumRenderTargets);
    for (const DXGI_FORMAT format : desc.RTVFormats) key.u32(format);
    key.u32(desc.DSVFormat).u32(desc.SampleDesc.Count).u32(desc.SampleDesc.Quality).u32(desc.NodeMask);
    return bootytrap::sha256_hex(key.data());
}

// CachedPSO as the PC runtime checks it before creating the PSO (d3d12/vk/cached_pso.h has the measured answers).
HRESULT check_cached_pso(const bootytrap::cached_pso::Identity& identity, const bootytrap::cached_pso::Key& key,
                         const D3D12_CACHED_PIPELINE_STATE& cached) {
    if (!cached.pCachedBlob) return S_OK;
    if (!cached.CachedBlobSizeInBytes) return E_INVALIDARG;
    using bootytrap::cached_pso::Check;
    switch (bootytrap::cached_pso::check(identity, key,
                                       {static_cast<const std::uint8_t*>(cached.pCachedBlob), cached.CachedBlobSizeInBytes})) {
    case Check::accepted: return S_OK;
    case Check::other_adapter: return D3D12_ERROR_ADAPTER_NOT_FOUND;
    case Check::other_driver: return D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    default: return E_INVALIDARG;
    }
}

HRESULT parse_pipeline_stream(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, PipelineStream& out) {
    if (!desc.pPipelineStateSubobjectStream || !desc.SizeInBytes) return E_INVALIDARG;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC& g = out.graphics;
    for (auto& target : g.BlendState.RenderTarget) {
        target.SrcBlend = target.SrcBlendAlpha = D3D12_BLEND_ONE;
        target.DestBlend = target.DestBlendAlpha = D3D12_BLEND_ZERO;
        target.BlendOp = target.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        target.LogicOp = D3D12_LOGIC_OP_NOOP;
        target.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }
    g.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    g.RasterizerState.CullMode = D3D12_CULL_MODE_BACK;
    g.RasterizerState.DepthClipEnable = TRUE;
    g.DepthStencilState.DepthEnable = TRUE;
    g.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    g.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    g.DepthStencilState.StencilReadMask = D3D12_DEFAULT_STENCIL_READ_MASK;
    g.DepthStencilState.StencilWriteMask = D3D12_DEFAULT_STENCIL_WRITE_MASK;
    g.DepthStencilState.FrontFace = g.DepthStencilState.BackFace = {
        D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_COMPARISON_FUNC_ALWAYS};
    g.SampleMask = UINT_MAX;
    g.SampleDesc = {1, 0};

    const auto* base = static_cast<const std::uint8_t*>(desc.pPipelineStateSubobjectStream);
    const std::size_t size = desc.SizeInBytes;
    const auto round_up = [](std::size_t v, std::size_t a) { return (v + a - 1) / a * a; };
    std::uint64_t seen = 0;
    std::size_t at = 0;
    while (at < size) {
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type;
        if (size - at < sizeof(type)) return E_INVALIDARG;
        std::memcpy(&type, base + at, sizeof(type));
        // The versioned depth-stencil and rasterizer subobjects describe the same state as their base type, so the
        // stream contract counts any two of one family as duplicates; the payload below still follows `type`.
        D3D12_PIPELINE_STATE_SUBOBJECT_TYPE family = type;
        if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 ||
            type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2)
            family = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL;
        else if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1 ||
                 type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2)
            family = D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER;
        if (unsigned(type) >= 64 || (seen >> unsigned(family) & 1)) return E_INVALIDARG;
        seen |= std::uint64_t(1) << unsigned(family);
        bool ok = true;
        const auto take = [&](auto& value) {
            using T = std::remove_reference_t<decltype(value)>;
            const std::size_t payload = round_up(at + sizeof(type), alignof(T));
            if (payload > size || size - payload < sizeof(T)) {
                ok = false;
                return;
            }
            std::memcpy(&value, base + payload, sizeof(T));
            at = round_up(payload + sizeof(T), sizeof(void*));
        };
        const auto stage = [&](D3D12_SHADER_BYTECODE& code) {
            take(code);
            out.has_graphics_stage = true;
        };
        switch (type) {
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE:
            take(g.pRootSignature);
            out.compute.pRootSignature = g.pRootSignature;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS: stage(g.VS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS: stage(g.PS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS: stage(g.DS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS: stage(g.HS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS: stage(g.GS); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS: stage(out.as); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS: stage(out.ms); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS:
            take(out.compute.CS);
            out.has_cs = true;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT: take(g.StreamOutput); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND: take(g.BlendState); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK: take(g.SampleMask); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER: take(g.RasterizerState); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL: take(g.DepthStencilState); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT: take(g.InputLayout); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE: take(g.IBStripCutValue); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY: take(g.PrimitiveTopologyType); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS: {
            D3D12_RT_FORMAT_ARRAY formats{};
            take(formats);
            if (formats.NumRenderTargets > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT) return E_INVALIDARG;
            g.NumRenderTargets = formats.NumRenderTargets;
            std::copy(std::begin(formats.RTFormats), std::end(formats.RTFormats), std::begin(g.RTVFormats));
            break;
        }
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT: take(g.DSVFormat); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC: take(g.SampleDesc); break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK:
            take(g.NodeMask);
            out.compute.NodeMask = g.NodeMask;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO:
            take(g.CachedPSO);
            out.compute.CachedPSO = g.CachedPSO;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS:
            take(g.Flags);
            out.compute.Flags = g.Flags;
            break;
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1: {
            D3D12_DEPTH_STENCIL_DESC1 d{};
            take(d);
            if (ok) out.depth_bounds = d.DepthBoundsTestEnable;
            g.DepthStencilState = {d.DepthEnable, d.DepthWriteMask, d.DepthFunc, d.StencilEnable, d.StencilReadMask,
                                   d.StencilWriteMask, d.FrontFace, d.BackFace};
            break;
        }
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL2: {
            D3D12_DEPTH_STENCIL_DESC2 d{};
            take(d);
            if (!ok) break;
            out.depth_bounds = d.DepthBoundsTestEnable;
            // Separate front and back stencil masks are not modelled (one read and one write mask per PSO).
            if (d.StencilEnable && (d.FrontFace.StencilReadMask != d.BackFace.StencilReadMask ||
                                    d.FrontFace.StencilWriteMask != d.BackFace.StencilWriteMask)) {
                log_once("separate front and back stencil masks are not supported yet; stream subobject", int(type));
                return E_NOTIMPL;
            }
            const auto face = [](const D3D12_DEPTH_STENCILOP_DESC1& f) {
                return D3D12_DEPTH_STENCILOP_DESC{f.StencilFailOp, f.StencilDepthFailOp, f.StencilPassOp, f.StencilFunc};
            };
            g.DepthStencilState = {d.DepthEnable, d.DepthWriteMask, d.DepthFunc, d.StencilEnable,
                                   UINT8(d.FrontFace.StencilReadMask), UINT8(d.FrontFace.StencilWriteMask),
                                   face(d.FrontFace), face(d.BackFace)};
            break;
        }
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1:
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER2: {
            // Their DepthBias is a float; the PSO path takes D3D12_RASTERIZER_DESC's integer one.
            FLOAT bias = 0;
            D3D12_RASTERIZER_DESC& r = g.RasterizerState;
            if (type == D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER1) {
                D3D12_RASTERIZER_DESC1 d{};
                take(d);
                r = {d.FillMode, d.CullMode, d.FrontCounterClockwise, 0, d.DepthBiasClamp, d.SlopeScaledDepthBias,
                     d.DepthClipEnable, d.MultisampleEnable, d.AntialiasedLineEnable, d.ForcedSampleCount,
                     d.ConservativeRaster};
                bias = d.DepthBias;
            } else {
                D3D12_RASTERIZER_DESC2 d{};
                take(d);
                r = {d.FillMode, d.CullMode, d.FrontCounterClockwise, 0, d.DepthBiasClamp, d.SlopeScaledDepthBias,
                     d.DepthClipEnable, FALSE, FALSE, d.ForcedSampleCount, d.ConservativeRaster};
                bias = d.DepthBias;
            }
            r.DepthBias = INT(bias);
            if (ok && FLOAT(r.DepthBias) != bias) log_once("a fractional depth bias is truncated; bias x1000", int(bias * 1000));
            break;
        }
        case D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING: {
            D3D12_VIEW_INSTANCING_DESC d{};
            take(d);
            if (ok && d.ViewInstanceCount) {
                log_once("view instancing is not supported yet; views", int(d.ViewInstanceCount));
                return E_NOTIMPL;
            }
            break;
        }
        default:
            log_once("unknown pipeline state stream subobject type:", int(type));
            return E_INVALIDARG;
        }
        if (!ok) return E_INVALIDARG;
    }
    if (out.has_cs && out.has_graphics_stage) return E_INVALIDARG;  // a compute stage with graphics stages
    if (!out.has_cs && !out.has_graphics_stage) return E_INVALIDARG;
    return S_OK;
}

// The threads that compile pipelines in the background (PipelineState::create_compute): BOOTYTRAP_COMPILE_THREADS, by
// default a quarter of the hardware threads (at least one). Six workers over the large translated modules held ~70% of
// a six-core CPU (perf, run ssd62) and the title ran at 6 fps; Wine gives below-normal threads the title's own nice
// value, so a priority does not keep them out of the title's way, only their number does.
class CompilePool {
public:
    CompilePool() {
        const unsigned asked = unsigned(sw::get(sw::COMPILE_THREADS));
        const unsigned n = asked ? asked : std::max(1u, std::thread::hardware_concurrency() / 4);
        BT_INFO("d3d12", "%u pipeline compile threads, and one more for held batches' compiles\n", n);
        for (unsigned i = 0; i < n; ++i) threads_.emplace_back([this, i] { rt::os::name_this_thread("bt-pso-compile"); work(false, i == 0); });
        // A batch held for its pipelines (VulkanQueue::execute) gets the width the submission's own compile pass had
        threads_.emplace_back([this] { rt::os::name_this_thread("bt-pso-compile"); work(true, false); });
    }
    // Work nothing waits for (a pipeline's shader parts ahead of its first draw): one worker, only when nothing else
    // is queued (sp461: posted with the rest, they kept three workers busy all game long)
    void post_idle(std::function<void()> task) {
        {
            std::lock_guard lock(mutex_);
            idle_.push_back(std::move(task));
        }
        wake_.notify_all();
    }
    // In the order lists set the pipelines (prefetch); urgent: a held batch waits for it, so ahead of the rest
    void post(std::function<void()> task, bool urgent) {
        {
            std::lock_guard lock(mutex_);
            (urgent ? urgent_ : tasks_).push_back(std::move(task));
            counts();
        }
        if (urgent) wake_.notify_all();
        else wake_.notify_one();
    }

private:
    void work(bool urgent_only, bool takes_idle) {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] {
                    return !urgent_.empty() || (!urgent_only && !tasks_.empty()) || (takes_idle && !idle_.empty());
                });
                auto& from = !urgent_.empty() ? urgent_ : !tasks_.empty() && !urgent_only ? tasks_ : idle_;
                task = std::move(from.front());
                from.pop_front();
                counts();
            }
            report();
            task();
        }
    }
    void counts() {  // mutex_ held
        bootytrap::stats::compile_queued.store(std::int64_t(tasks_.size() + urgent_.size()), std::memory_order_relaxed);
        bootytrap::stats::compile_queued_urgent.store(std::int64_t(urgent_.size()), std::memory_order_relaxed);
    }
    // Every 5 s while batches are held for compiles: the backlog and what runs
    void report() {
        const std::int64_t now = bootytrap::stats::now_ns();
        std::int64_t last = last_report_.load(std::memory_order_relaxed);
        if (now - last < 5'000'000'000ll || !last_report_.compare_exchange_strong(last, now)) return;
        std::size_t held = 0, running = 0;
        {
            auto& h = bootytrap::stats::compile_holds();
            std::lock_guard lock(h.mutex);
            held = h.held.size();
        }
        if (!held) return;
        {
            auto& c = bootytrap::stats::compiles();
            std::lock_guard lock(c.mutex);
            running = c.running.size();
        }
        // Written by the worker that just took a task, before it starts: that compile is not in `running` yet
        BT_INFO("d3d12", "compile pool: %lld queued (%lld for held batches), %zu running and 1 starting, %zu batches held "
                "for compiles\n", (long long)bootytrap::stats::compile_queued.load(),
                (long long)bootytrap::stats::compile_queued_urgent.load(), running, held);
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<std::function<void()>> tasks_, urgent_, idle_;
    std::vector<std::thread> threads_;
    std::atomic<std::int64_t> last_report_{0};
};

CompilePool& compile_pool() {
    static CompilePool* pool = new CompilePool;  // never destroyed: its threads live as long as the process
    return *pool;
}

// The pool's front for DeferredCompile::prefetch, set before any pipeline exists; the pool starts on first use
const bool g_compile_front_hook = [] {
    bootytrap::DeferredCompile::post = [](std::function<void()> task, bool urgent) {
        compile_pool().post(std::move(task), urgent);
    };
    return true;
}();

void post_idle_compile(std::function<void()> task) { compile_pool().post_idle(std::move(task)); }

bool compute_eager() { return sw::get(sw::COMPUTE_EAGER); }

CompileBudget& compile_budget() {
    static CompileBudget* budget = new CompileBudget;
    return *budget;
}

bool PipelineState::pixel_side_effects() const {
    const bootytrap::ShaderLibrary* library = device_.library();
    for (std::size_t i = 0; i < recipe_.stages.size(); ++i) {
        if (recipe_.stages[i].stage != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
        const Recipe::Code& code = recipe_.codes[i];
        std::shared_ptr<const std::vector<std::uint32_t>> loaded;
        const std::vector<std::uint32_t>* words = code.words.get();
        if (!words && library && code.entry) {
            loaded = library->spirv_shared(*code.entry);
            words = loaded.get();
        }
        if (!words) return true;  // unknown: assume it does
        return spirv_side_effects(*words);
    }
    return false;
}

std::string PipelineState::depth_summary() const {
    const VkPipelineDepthStencilStateCreateInfo& d = recipe_.depth;
    char text[160];
    std::snprintf(text, sizeof(text), "vk depth test %u write %u op %d bounds %u stencil %u (front fail %d pass %d "
                  "op %d)", d.depthTestEnable, d.depthWriteEnable, int(d.depthCompareOp), d.depthBoundsTestEnable,
                  d.stencilTestEnable, int(d.front.failOp), int(d.front.passOp), int(d.front.compareOp));
    return text;
}

PipelineState::~PipelineState() {
    --bootytrap::stats::pipelines_alive;
    auto& vk = device_.context->vk;
    const VkDevice dev = device_.info.device;
    if (registered_) device_.context->remove_pipeline(id());
    forget_table_extents(id());
    bootytrap::gpu_markers::forget_pipeline(id());
    if (pipeline_.deferred) pipeline_.pipeline = pipeline_.deferred->cancel_or_wait();  // a running compile uses the layout
    if (pipeline_.pipeline) vk.vkDestroyPipeline(dev, pipeline_.pipeline, nullptr);
    // pipeline_.layout and graphics_.layout are shared (shared_pipeline_layout): kept with the device.
    if (graphics_.pipeline) vk.vkDestroyPipeline(dev, graphics_.pipeline, nullptr);
    for (const auto& [unbound, built] : variants_) vk.vkDestroyPipeline(dev, built, nullptr);
    for (const auto& [formats, built] : format_variants_)
        if (built) vk.vkDestroyPipeline(dev, built, nullptr);
    for (const VkPipeline fast : superseded_) vk.vkDestroyPipeline(dev, fast, nullptr);
    destroy_libraries();

    if (code_bytes_) device_.arena_release(code_base_, code_bytes_, DeviceState::arena_shader);
}

bool PipelineState::push_constants_fit() const {
    const std::uint32_t limit = device_.info.max_push_constants_size;
    if (limit == 0 || limit >= bootytrap::kUserDataBytes) return true;  // 0: not queried
    log_once("pipelines need 144 bytes of push constants (uniform-buffer fallback not built yet); "
             "maxPushConstantsSize",
             int(limit));
    return false;
}

void PipelineState::subgroup_size_for(const bootytrap::ShaderEntry& entry, VkPipelineShaderStageRequiredSubgroupSizeCreateInfo& storage,
                                      VkPipelineShaderStageCreateInfo& stage) {
    const bootytrap::SubgroupRequest request = bootytrap::decide_subgroup_size(entry, device_.info.subgroup);
    if (request.outcome == bootytrap::SubgroupOutcome::unavailable)
        report_subgroup_unavailable(entry, request, device_.info.subgroup);
    bootytrap::apply_subgroup_request(request, storage, stage);
    subgroup_requests_.push_back(request);
}

HRESULT PipelineState::create_compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc) {
    auto& vk = device_.context->vk;
    const VkDevice dev = device_.info.device;
    if (!desc.CS.pShaderBytecode || !desc.CS.BytecodeLength) return E_INVALIDARG;
    if (!device_.arena.mapped) {
        log_once("pipelines need the GPU address arena (bufferDeviceAddress); stage", 0);
        return E_NOTIMPL;
    }
    if (!push_constants_fit()) return E_NOTIMPL;
    // The game's FSSM program, or the FidelityFX DLL's FSPX kind-6 program: in a DXBC container's ACCC part at
    // slot 62, bare from a slot-67 description (docs/fspx.md, "Run-time lookup").
    const bootytrap::ComputeProgram program = bootytrap::compute_program(
        {static_cast<const std::uint8_t*>(desc.CS.pShaderBytecode), desc.CS.BytecodeLength});
    if (program.kind == bootytrap::ComputeProgram::Kind::none) {
        log_once("compute shader bytecode holds no FSSM or FSPX program; bytes", int(desc.CS.BytecodeLength));
        return E_INVALIDARG;
    }
    const bootytrap::ShaderLibrary* library = device_.library();
    if (!library) return E_FAIL;
    // A binding-free entry wins over one with bindings for the same program (pick_entry).
    // An FSPX program from a container is matched on its kind-0 state too; a bare kind-6 program whose
    // translations differ is ambiguous without that state and is refused (program_candidates).
    bool ambiguous = false;
    const bootytrap::ShaderEntry* entry = pick_entry(library->program_candidates("cs", program, &ambiguous),
                                                   [](const bootytrap::ShaderEntry&) { return true; });
    if (!entry) {
        const bool fspx = program.kind == bootytrap::ComputeProgram::Kind::fspx;
        if (ambiguous)
            BT_INFO("d3d12", "FSPX kind-6 program sha256 %s is ambiguous without its kind-0 "
                                 "state: its translations differ\n", bootytrap::sha256_hex(program.bytes).c_str());
        else
            BT_INFO("d3d12", "no translated compute shader for %s sha256 %s\n",
                         fspx ? (program.state.empty() ? "FSPX kind-6" : "FSPX kind-6 and kind-0") : "FSSM",
                         bootytrap::sha256_hex(program.bytes).c_str());
        return E_INVALIDARG;
    }
    if (entry->raw_descriptors && !device_.info.raw_descriptors) {
        log_once("a shader translated with --raw-descriptors needs BOOTYTRAP_RAW_DESCRIPTORS (and the patched "
                 "RADV); refused, stage", 0);
        return E_INVALIDARG;
    }
    // Set 0 (bindless images, samplers, the descriptor hash table): the device keeps it, and a pipeline whose
    // shader declares bindings has it in its layout and has it bound at every dispatch.
    if (entry->binding_count && !device_.bindless) {
        BT_INFO("d3d12", "%s uses set-0 bindings; the device has no bindless set 0\n",
                     entry->name.c_str());
        return E_NOTIMPL;
    }
    if (entry->binding_count) register_literal_samplers(device_, *entry);
    // SHADER-309: a module over the device's maxComputeSharedMemorySize is invalid usage that spirv-val accepts
    // and RADV dies on (#1721); some drivers report 32768. Refuse it here instead of creating the pipeline.
    if (entry->lds_bytes) {
        const auto& dinfo = device_.info;
        if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                dinfo.get_instance_proc ? dinfo.get_instance_proc(dinfo.instance, "vkGetPhysicalDeviceProperties")
                                        : nullptr)) {
            VkPhysicalDeviceProperties props{};
            get_props(dinfo.physical, &props);
            if (entry->lds_bytes > props.limits.maxComputeSharedMemorySize) {
                BT_INFO("d3d12", "%s declares %u bytes of workgroup memory, over the device's "
                             "maxComputeSharedMemorySize %u\n",
                             entry->name.c_str(), unsigned(entry->lds_bytes),
                             unsigned(props.limits.maxComputeSharedMemorySize));
                return E_NOTIMPL;
            }
        }
    }
    if (sw::get(sw::REPORTS)) {  // DEBUG: compute pipeline creation progress during boot.
        static std::atomic<std::uint64_t> created{0};
        static const ULONGLONG first = rt::os::tick_ms();
        const std::uint64_t n = created.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n % 250 == 0)
            BT_DEBUG("d3d12", "%llu compute pipelines created in %.1f s\n",
                         static_cast<unsigned long long>(n), double(rt::os::tick_ms() - first) / 1000.0);
    }
    if (!library->module_present(*entry)) {  // its first bytes, once per module
        BT_DEBUG("d3d12", "%s.spv is missing or not SPIR-V\n", entry->name.c_str());
        return E_FAIL;
    }
    VkDescriptorSetLayout set0_layout = VK_NULL_HANDLE;
    if (entry->binding_count) {
        set0_layout = device_.bindless->layout();
        pipeline_.bindless_set = device_.bindless->set();
    }
    pipeline_.push_bytes = entry->thread_limit ? bootytrap::kThreadLimitUserDataBytes : bootytrap::kUserDataBytes;
    pipeline_.gpu_kind = bootytrap::gpu_kinds::classify(entry->name, entry->label);
    pipeline_.layout = shared_pipeline_layout(dev, vk.vkCreatePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, set0_layout,
                                              pipeline_.push_bytes);
    if (!pipeline_.layout) return E_FAIL;
    VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    pipeline_info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    // The module is made by the compile and destroyed after it, as for graphics pipelines (build_formats).
    pipeline_info.stage.pName = "main";
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required_size{};
    subgroup_size_for(*entry, required_size, pipeline_info.stage);
    pipeline_info.layout = pipeline_.layout;
    // Compiled in the background (compile_pool): the driver takes minutes over some translated shaders (the
    // title's RaytracingResolve compute programs: 85-106 s each on RADV, some longer), and the title creates its
    // compute pipelines on its job workers during boot, so a synchronous compile held every worker and stalled the
    // boot. A dispatch that needs the pipeline first waits for it (VulkanContext's compute_pipeline lookup).
    pipeline_.deferred = std::make_shared<bootytrap::DeferredCompile>();
    pipeline_.deferred->name = entry->name;
    pipeline_.deferred->label = entry->label.empty() ? entry->name : entry->label.substr(0, entry->label.find('|'));
    {
        auto deferred = pipeline_.deferred;
        const std::weak_ptr<bootytrap::DeferredCompile> owner = deferred;  // the kept recipe must not keep it alive
        DeviceState* const device_state = &device_;
        const auto create = vk.vkCreateComputePipelines;
        const auto create_module = vk.vkCreateShaderModule;
        const auto destroy_module = vk.vkDestroyShaderModule;
        const std::string name = entry->name;
        // The overlay's compile list: a named FSPX program by its shader name
        const std::string shown = entry->label.empty() ? name : entry->label.substr(0, entry->label.find('|'));
        const void* const size_here = &required_size;  // what pipeline_info's stage chains, on this stack
        deferred->job = [=]() mutable {
            VkComputePipelineCreateInfo info = pipeline_info;
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size = required_size;
            size.pNext = nullptr;
            if (info.stage.pNext == size_here) info.stage.pNext = &size;
            const ULONGLONG start = rt::os::tick_ms();
            const std::uint64_t compile_id = bootytrap::stats::compile_started(shown.c_str());
            VkPipeline built = VK_NULL_HANDLE;
            const auto words = library->spirv_shared(*entry);
            VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            module_info.codeSize = words->size() * 4;
            module_info.pCode = words->data();
            if (!words->empty() &&
                create_module(dev, &module_info, nullptr, &info.stage.module) == VK_SUCCESS) {
                const CompileBudget::Hold hold(compile_budget(), module_info.codeSize);
                const DeviceState::PipelineCacheRef cache = device_state->lease_pipeline_cache();
                const bool stats = bootytrap::pipeline_stats::want(name + " " + shown, info.flags);
                bootytrap::pso_feedback::Probe probe;
                probe.chain(info);
                if (create(dev, cache.get(), 1, &info, nullptr, &built) != VK_SUCCESS) built = VK_NULL_HANDLE;
                probe.note(bootytrap::pso_feedback::compute);
                if (stats) bootytrap::pipeline_stats::report(dev, built, shown);
                destroy_module(dev, info.stage.module, nullptr);
            }
            const ULONGLONG took = rt::os::tick_ms() - start;
            bootytrap::stats::compile_finished(compile_id);
            if (took > 2000 || !built)
                BT_INFO("d3d12", "compute pipeline %s compiled in %llu ms%s\n", name.c_str(),
                             static_cast<unsigned long long>(took), built ? "" : " (failed)");
            if (const auto d = owner.lock()) d->finish(built);
            else if (built) device_state->context->vk.vkDestroyPipeline(dev, built, nullptr);
        };
        // A worker compiles it in turn, unless a dispatch that needs it got there first (DeferredCompile::wait).
        deferred->recipe = deferred->job;
        deferred->last_used_ms = bootytrap::DeferredCompile::now_ms();
        device_.track_compute_pipeline(deferred);
        // Compiled when a dispatch first needs it: the title describes tens of thousands of pipelines at boot and
        // RADV keeps host memory for every compiled one (heaptrack, run heap1: 5.3 GiB under vkCreateComputePipelines,
        // 61,000 pipeline objects alive at 150 s). BOOTYTRAP_COMPUTE_EAGER=1 compiles each in the background at once.
        if (compute_eager()) compile_pool().post([deferred] { deferred->run_if_unclaimed(); }, false);
    }

    // The code base: shaders read constant tables embedded in their own program through s_getpc_b64. The
    // translator's code offsets are into the bytes the key hashes (the FSSM blob, or the kind-6 program).
    const std::vector<std::uint8_t>& code = program.bytes;
    VkDeviceSize offset = 0;
    if (!device_.arena_allocate(code.size(), 256, offset, DeviceState::arena_shader)) return E_OUTOFMEMORY;
    std::memcpy(device_.arena.mapped + offset, code.data(), code.size());
    code_bytes_ = code.size();
    code_base_ = offset;
    pipeline_.code_base = offset;
    device_.context->add_pipeline(id(), pipeline_);
    note_table_extents(id(), {entry});
    note_local_size(id(), entry->local_size, entry->thread_limit);
    bootytrap::gpu_markers::name_pipeline(id(), entry->label.empty() ? entry->name : entry->name + " " + entry->label,
                                          offset);
    registered_ = true;
    return S_OK;
}

VkPipeline PipelineState::build(std::uint32_t unbound) const {
    std::vector<VkFormat> colors = graphics_.color_formats;
    for (std::size_t slot = 0; slot < colors.size(); ++slot)
        if (unbound & (1u << slot)) colors[slot] = VK_FORMAT_UNDEFINED;
    const bool depth_bound = !(unbound & bootytrap::GraphicsPipeline::unbound_depth);
    return build_formats(colors, depth_bound ? graphics_.depth_format : VK_FORMAT_UNDEFINED,
                         depth_bound ? graphics_.depth_aspects : 0);
}

void key_root_signature(bootytrap::cached_pso::KeyBuilder& key, ID3D12RootSignature* signature) {
    if (!signature) {
        key.tag("no root signature");
    } else if (const RootSignature* own = RootSignature::from<RootSignature>(signature)) {
        key.tag("root signature").text(own->content().c_str());
    } else {
        const auto address = reinterpret_cast<std::uintptr_t>(signature);
        key.tag("foreign root signature").bytes(&address, sizeof(address));
    }
}
}  // namespace vkd
}  // namespace rt::d3d12
