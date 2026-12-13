// Graphics pipeline creation and its per-format variants.
#include <algorithm>
#include <array>
#include <mutex>
#include <unordered_set>
#include "d3d12/vk/device.h"
#include "diag/pipeline_stats.h"
#include "diag/pso_record.h"
#include "os/clock.h"
#include "diag/pso_feedback.h"
#include "diag/tracy.h"

namespace rt::d3d12 {
namespace vkd {
namespace {

// Apply the Xbox pixel-shader controls that have a SPIR-V/Vulkan representation. The remainder of the options
// either select Xbox scheduling heuristics or are refused by the caller when they change observable behavior.
bool patch_xbox_pixel_options(std::vector<std::uint32_t>& words, const XboxPixelShaderOptions& options,
                              bool& changed, std::string& why) {
    constexpr std::uint32_t kMagic = 0x07230203;
    constexpr std::uint16_t kOpEntryPoint = 15, kOpExecutionMode = 16, kOpExecutionModeId = 331, kOpDecorate = 71;
    constexpr std::uint16_t kOpCapability = 17;
    constexpr std::uint32_t kSampleRateShading = 35;
    constexpr std::uint16_t kOpNop = 0, kOpKill = 252, kOpDemote = 5380;
    constexpr std::uint32_t kFragment = 4, kEarlyFragmentTests = 9, kDepthGreater = 14, kDepthLess = 15,
                            kDepthUnchanged = 16, kBuiltIn = 11, kFragDepth = 22;
    if (words.size() < 5 || words[0] != kMagic) {
        why = "invalid SPIR-V module";
        return false;
    }

    std::uint32_t fragment_entry = 0;
    std::size_t mode_end = 0;
    bool writes_depth = false;
    bool uses_sample_rate = false;
    bool has_early = false;
    bool has_kill = false;
    for (std::size_t at = 5; at < words.size();) {
        const std::uint32_t header = words[at];
        const std::uint32_t count = header >> 16;
        const std::uint16_t opcode = std::uint16_t(header);
        if (!count || count > words.size() - at) {
            why = "malformed SPIR-V instruction stream";
            return false;
        }
        if (opcode == kOpEntryPoint || opcode == kOpExecutionMode || opcode == kOpExecutionModeId)
            mode_end = at + count;
        if (opcode == kOpEntryPoint && count >= 4 && words[at + 1] == kFragment)
            fragment_entry = words[at + 2];
        if (opcode == kOpDecorate && count >= 4 && words[at + 2] == kBuiltIn && words[at + 3] == kFragDepth)
            writes_depth = true;
        if (opcode == kOpKill) has_kill = true;
        if (opcode == kOpCapability && count == 2 && words[at + 1] == kSampleRateShading)
            uses_sample_rate = true;
        if (opcode == kOpExecutionMode && count >= 3 && words[at + 1] == fragment_entry) {
            has_early |= words[at + 2] == kEarlyFragmentTests;
        }
        at += count;
    }
    if (!fragment_entry) {
        why = "fragment entry point not found";
        return false;
    }
    if (options.texkill == 2 && has_kill) {
        why = "TexKill disable cannot rewrite an OpKill terminator safely";
        return false;
    }
    if (options.per_sample_iteration == 2 && uses_sample_rate) {
        why = "the fragment shader uses sample-rate inputs";
        return false;
    }

    const bool set_early = options.depth_before_shader == 1;
    const bool clear_early = options.depth_before_shader == 2;
    std::vector<std::uint32_t> additions;
    const auto add_mode = [&](std::uint32_t mode) {
        additions.push_back((3u << 16) | kOpExecutionMode);
        additions.push_back(fragment_entry);
        additions.push_back(mode);
    };
    if (set_early && !has_early) add_mode(kEarlyFragmentTests);
    const bool replace_depth_mode = writes_depth &&
                                    (options.conservative_z_export == 1 || options.conservative_z_export == 2 ||
                                     options.conservative_z_export == 3);
    if (replace_depth_mode) {
        if (options.conservative_z_export == 2) add_mode(kDepthLess);
        if (options.conservative_z_export == 3) add_mode(kDepthGreater);
    }

    std::vector<std::uint32_t> patched;
    patched.reserve(words.size() + additions.size());
    patched.insert(patched.end(), words.begin(), words.begin() + 5);
    for (std::size_t at = 5; at < words.size();) {
        const std::uint32_t header = words[at];
        const std::uint32_t count = header >> 16;
        const std::uint16_t opcode = std::uint16_t(header);
        if (at == mode_end) patched.insert(patched.end(), additions.begin(), additions.end());
        bool omit = false;
        if (opcode == kOpExecutionMode && count >= 3 && words[at + 1] == fragment_entry) {
            const std::uint32_t mode = words[at + 2];
            omit = (clear_early && mode == kEarlyFragmentTests) ||
                   (replace_depth_mode && (mode == kDepthGreater || mode == kDepthLess || mode == kDepthUnchanged));
        }
        if (!omit) {
            const std::size_t begin = patched.size();
            patched.insert(patched.end(), words.begin() + at, words.begin() + at + count);
            if (opcode == kOpDemote && options.texkill == 2) {
                if (count != 1) {
                    why = "unexpected OpDemoteToHelperInvocation encoding";
                    return false;
                }
                patched[begin] = (count << 16) | kOpNop;
            }
        }
        at += count;
    }
    changed = patched != words;
    if (changed) words = std::move(patched);
    return true;
}

}  // namespace

HRESULT PipelineState::create_graphics(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc, const D3D12_SHADER_BYTECODE* ms,
                                       const D3D12_SHADER_BYTECODE* as) {
    auto& vk = device_.context->vk;
    const VkDevice dev = device_.info.device;
    // The console's pipeline stream puts the mesh shader where the PC's amplification subobject is: every one
    // the title passes there declares DXIL program kind 13 (mesh; 14 is amplification) and is in the corpus as
    // "ms". Taken by what the container says it is, not by the subobject it came in.
    D3D12_SHADER_BYTECODE mesh_code{}, amp_code{};
    if (ms) mesh_code = *ms;
    if (as) amp_code = *as;
    const auto kind_of = [](const D3D12_SHADER_BYTECODE& code) {
        const ShaderInfo* info = shader_info(code);
        return info ? info->program_kind : -1;
    };
    if (amp_code.pShaderBytecode && amp_code.BytecodeLength && kind_of(amp_code) == 13 &&
        (!mesh_code.pShaderBytecode || !mesh_code.BytecodeLength || kind_of(mesh_code) == 14)) {
        std::swap(mesh_code, amp_code);
        log_once("a mesh shader in the stream's amplification subobject is taken as the mesh stage; bytes",
                 int(mesh_code.BytecodeLength));
    }
    ms = mesh_code.pShaderBytecode ? &mesh_code : nullptr;
    as = amp_code.pShaderBytecode ? &amp_code : nullptr;
    const bool mesh = ms && ms->pShaderBytecode && ms->BytecodeLength;
    if (as && as->pShaderBytecode && as->BytecodeLength) {
        log_once("amplification shaders are not supported yet; bytes", int(as->BytecodeLength));
        return E_NOTIMPL;
    }
    if (mesh && (desc.VS.BytecodeLength || desc.HS.BytecodeLength || desc.DS.BytecodeLength ||
                 desc.GS.BytecodeLength || desc.StreamOutput.NumEntries))
        return E_INVALIDARG;  // D3D12: a mesh PSO has no vertex, tessellation or geometry stage
    if (!mesh && (!desc.VS.pShaderBytecode || !desc.VS.BytecodeLength)) return E_INVALIDARG;
    if (mesh && (!device_.info.mesh_shader || !vk.vkCmdDrawMeshTasksEXT)) {
        log_once("mesh-shader PSOs need VK_EXT_mesh_shader, which the device has not enabled; stage", 1);
        return E_NOTIMPL;
    }
    if (!device_.arena.mapped) {
        log_once("pipelines need the GPU address arena (bufferDeviceAddress); stage", 1);
        return E_NOTIMPL;
    }
    if (!push_constants_fit()) return E_NOTIMPL;
    if (!vk.graphics_complete()) {
        log_once("graphics pipelines need Vulkan 1.3 dynamic rendering and extended dynamic state; stage", 1);
        return E_NOTIMPL;
    }
    if (desc.NumRenderTargets > D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT) return E_INVALIDARG;
    if (desc.HS.BytecodeLength || desc.DS.BytecodeLength || desc.StreamOutput.NumEntries) {
        log_once("graphics pipeline stage not supported yet (hull/domain/stream output):", 0);
        return E_NOTIMPL;
    }
    // A geometry shader is the translator's Vulkan geometry stage (docs/design.md, "Geometry shaders"): it takes
    // triangles and emits a triangle strip. It needs the geometryShader feature, and the PSO's topology type must
    // be its input primitive, as D3D12 requires.
    const bool geometry = desc.GS.pShaderBytecode && desc.GS.BytecodeLength;
    if (geometry && !device_.info.features.geometryShader) {
        log_once("geometry shaders need the Vulkan geometryShader feature; stage", 0);
        return E_NOTIMPL;
    }
    if (geometry && desc.PrimitiveTopologyType != D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE) {
        log_once("a translated geometry shader takes triangles; topology type", desc.PrimitiveTopologyType);
        return E_INVALIDARG;
    }
    const UINT samples = desc.SampleDesc.Count;
    if (!samples || samples > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT || (samples & (samples - 1))) {
        log_once("invalid graphics pipeline sample count:", int(samples));
        return E_INVALIDARG;
    }
    const XboxDerivedPsoState& xbox = t_xbox_derived_pso_state;
    const XboxPixelShaderOptions& pixel_options = xbox.pixel_shader_options;
    if (xbox.has_pixel_shader_options &&
        (pixel_options.per_sample_iteration > 2 || pixel_options.z_order > 4 || pixel_options.texkill > 2 ||
         pixel_options.exec_on_hier_fail > 2 || pixel_options.exec_on_noop > 2 || pixel_options.depth_before_shader > 2 ||
         pixel_options.conservative_z_export > 3 || pixel_options.out_of_order_rasterization > 8)) {
        log_once("invalid Xbox pixel-shader option value in a derived PSO:", 0);
        return E_INVALIDARG;
    }
    if (xbox.has_pixel_shader_options && pixel_options.depth_before_shader == 1 &&
        pixel_options.exec_on_hier_fail == 1) {
        log_once("Xbox pixel options request both depth-before-shader and execution on hierarchical depth failure", 0);
        return E_INVALIDARG;
    }
    if (xbox.has_pixel_shader_options &&
        (pixel_options.exec_on_hier_fail || pixel_options.exec_on_noop ||
         pixel_options.z_order || pixel_options.out_of_order_rasterization)) {
        BT_WARN_FIRST(32, "d3d12", "derived pixel options require Xbox raster controls "
                      "(hier fail %u, noop %u, Z order %u, raster order %u)\n",
                      pixel_options.exec_on_hier_fail, pixel_options.exec_on_noop,
                      pixel_options.z_order, pixel_options.out_of_order_rasterization);
        return E_NOTIMPL;
    }
    // D3D12 takes quality 0 and the two pattern values (measured natively on an RX 7800 XT, a Radeon iGPU and
    // WARP: 0, D3D12_STANDARD_MULTISAMPLE_PATTERN and D3D12_CENTER_MULTISAMPLE_PATTERN succeed, 1 is
    // E_INVALIDARG, as NumQualityLevels is 1). The standard pattern is Vulkan's standard sample positions, so it
    // is quality 0 here. The centre pattern puts every sample at the pixel centre, which needs custom sample
    // locations: refused with a log until those are set.
    if (desc.SampleDesc.Quality == DXGI_CENTER_MULTISAMPLE_QUALITY_PATTERN) {
        log_once("D3D12_CENTER_MULTISAMPLE_PATTERN needs custom sample locations (not set yet); samples",
                 int(samples));
        return E_NOTIMPL;
    }
    if (desc.SampleDesc.Quality != 0 && desc.SampleDesc.Quality != DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN) {
        log_once("invalid graphics pipeline sample quality:", int(desc.SampleDesc.Quality));
        return E_INVALIDARG;
    }
    const bootytrap::ShaderLibrary* library = device_.library();
    if (!library) return E_FAIL;

    struct Stage {
        const char* name;
        VkShaderStageFlagBits bit;
        const D3D12_SHADER_BYTECODE& code;
        const bootytrap::ShaderEntry* entry = nullptr;
        const ShaderInfo* info = nullptr;
        std::vector<std::uint32_t> words;  // a copy of the module, only for a stage this pipeline patches
        bool patched = false;  // words differ from the library's module, so the recipe keeps them
    };
    Stage stages[3] = {mesh ? Stage{"ms", VK_SHADER_STAGE_MESH_BIT_EXT, *ms}
                            : Stage{"vs", VK_SHADER_STAGE_VERTEX_BIT, desc.VS},
                       {"gs", VK_SHADER_STAGE_GEOMETRY_BIT, desc.GS},
                       {"ps", VK_SHADER_STAGE_FRAGMENT_BIT, desc.PS}};
    // stage_infos.size() indexes the recipe's per-stage required-size structs: one for every table entry.
    static_assert(std::size(stages) <= std::size(decltype(recipe_.required_sizes){}),
                  "Recipe::required_sizes needs an entry per graphics stage");
    bool uses_bindless = false;  // a stage declares set-0 bindings: the layout holds the device's set 0
    std::vector<VkPipelineShaderStageCreateInfo> stage_infos;
    // Chained from stage_infos, which the recipe keeps for variants built at draw time: so they live in the recipe.
    auto& required_sizes = recipe_.required_sizes;
    const Stage* code_stage = nullptr;
    // D24_UNORM_S8_UINT stored as D32_SFLOAT_S8_UINT (no D24 on the GPU): the pixel stage writes the depth D24
    // would hold, biased in D24 units and quantised (d3d12/vk/depth24_fragment.h, D3D-309), and the rasterizer's own
    // bias is turned off. Multisampled targets keep the old path: a FragDepth write is per pixel.
    const bool d24_as_float = desc.DSVFormat != DXGI_FORMAT_UNKNOWN &&
                              vulkan_format(desc.DSVFormat, true).format == VK_FORMAT_D24_UNORM_S8_UINT &&
                              !device_.depth_usable(VK_FORMAT_D24_UNORM_S8_UINT);
    bool depth24_fragment = d24_as_float && desc.DepthStencilState.DepthEnable;
    if (depth24_fragment && samples > 1) {
        log_once("D24 depth stored as D32 keeps float depth bias and precision on multisampled targets; samples",
                 int(samples));
        depth24_fragment = false;
    }
    const bootytrap::Depth24Bias depth24_bias{desc.RasterizerState.DepthBias,
                                            desc.RasterizerState.SlopeScaledDepthBias,
                                            desc.RasterizerState.DepthBiasClamp};
    for (Stage& stage : stages) {
        if (!stage.code.pShaderBytecode || !stage.code.BytecodeLength) continue;  // no PS: depth only
        stage.info = shader_info(stage.code);
        if (!stage.info || stage.info->fssm_sha256.empty()) {
            log_once("shader bytecode holds no FSSM program; bytes", int(stage.code.BytecodeLength));
            return E_INVALIDARG;
        }
        const std::string& hash = stage.info->fssm_sha256;
        // Containers with the same program can differ in their input signature or bindings: a VS must have its
        // inputs fed by this input layout (else the layout check below reports it).
        const bool vertex = stage.bit == VK_SHADER_STAGE_VERTEX_BIT;
        stage.entry = pick_entry(library->candidates(stage.name, hash), [&](const bootytrap::ShaderEntry& e) {
            return !vertex || layout_feeds(e, desc.InputLayout);
        });
        if (!stage.entry) {
            BT_INFO("d3d12", "no translated %s for FSSM sha256 %s (vs %s, %u targets, format %u)\n",
                         stage.name, hash.c_str(), stages[0].entry ? stages[0].entry->name.c_str() : "-",
                         desc.NumRenderTargets, unsigned(desc.RTVFormats[0]));
            return E_INVALIDARG;
        }
        if (stage.entry->raw_descriptors && !device_.info.raw_descriptors) {
            log_once("a shader translated with --raw-descriptors needs BOOTYTRAP_RAW_DESCRIPTORS (and the patched "
                     "RADV); refused, stage", 1);
            return E_INVALIDARG;
        }
        if (stage.entry->binding_count) {
            if (!device_.bindless) {
                BT_INFO("d3d12", "%s uses set-0 bindings; the device has no bindless set 0\n",
                             stage.entry->name.c_str());
                return E_NOTIMPL;
            }
            uses_bindless = true;
            register_literal_samplers(device_, *stage.entry);
        }
        if (stage.bit == VK_SHADER_STAGE_MESH_BIT_EXT) {
            // The SPIR-V's output arrays are sized from PSV0 (the index's max_vertices / max_primitives); Vulkan
            // has no per-pipeline limit to set, so a mesh shader beyond the device's is refused here
            // (docs/d3d12_vulkan.md, "Pipelines").
            const VkPhysicalDeviceMeshShaderPropertiesEXT& limits = device_.mesh_limits();
            const auto& n = stage.entry->local_size;
            if (stage.entry->max_vertices > limits.maxMeshOutputVertices ||
                stage.entry->max_primitives > limits.maxMeshOutputPrimitives ||
                n[0] > limits.maxMeshWorkGroupSize[0] || n[1] > limits.maxMeshWorkGroupSize[1] ||
                n[2] > limits.maxMeshWorkGroupSize[2] ||
                std::uint64_t(n[0]) * n[1] * n[2] > limits.maxMeshWorkGroupInvocations) {
                BT_INFO("d3d12", "%s needs %u vertices, %u primitives, %ux%ux%u threads; the device "
                             "allows %u, %u, %u invocations\n",
                             stage.entry->name.c_str(), stage.entry->max_vertices, stage.entry->max_primitives,
                             n[0], n[1], n[2], limits.maxMeshOutputVertices, limits.maxMeshOutputPrimitives,
                             limits.maxMeshWorkGroupInvocations);
                return E_NOTIMPL;
            }
        }
        if (stage.entry->uses_code_base) {
            if (code_stage) {
                log_once("two stages read their code base; one push-constant slot holds one (question 14)", 0);
                return E_NOTIMPL;
            }
            code_stage = &stage;
        }
        const ModuleFacts facts = module_facts(*library, *stage.entry);
        if (!facts.loaded) return E_FAIL;
        const auto& inner = facts.inner;
        if (!inner.valid) return E_INVALIDARG;
        if (inner.fully_covered &&
            (stage.bit != VK_SHADER_STAGE_FRAGMENT_BIT ||
             device_.conservative_raster_tier != D3D12_CONSERVATIVE_RASTERIZATION_TIER_3 ||
             (inner.post_depth && !device_.conservative_post_depth_coverage))) {
            log_once("FullyCoveredEXT needs an enabled Tier 3 shader ABI and device properties; stage", int(stage.bit));
            return E_NOTIMPL;
        }
    }
    // --f16-interp-fallback (SHADER-378): align/synthesize VS decoded f16 halves for this (VS, PS) pair before
    // creating the shader modules so colliding PS and high-param producers link within MoltenVK's 30 locations.
    // stages[] is {vs, gs, ps} since geometry shaders joined graphics PSOs (#2109): the PS is stages[2], and with a
    // GS the PS reads the GS's outputs, not the VS's, so the VS/PS halves link only applies without one.
    Stage& vs_stage = stages[0];
    Stage& gs_stage = stages[1];
    Stage& ps_stage = stages[2];
    if (vs_stage.entry && ps_stage.entry && !ps_stage.entry->f16_halves.empty() && gs_stage.entry) {
        log_once("--f16-interp-fallback halves are linked VS->PS only; this PSO has a geometry shader", 0);
    }
    if (vs_stage.entry && ps_stage.entry && !gs_stage.entry && !ps_stage.entry->f16_halves.empty()) {
        std::string link_error;
        if (vs_stage.words.empty()) vs_stage.words = library->spirv(*vs_stage.entry);
        if (ps_stage.words.empty()) ps_stage.words = library->spirv(*ps_stage.entry);
        if (!bootytrap::link_f16_halves(vs_stage.words, *vs_stage.entry, ps_stage.words, *ps_stage.entry,
                                      &link_error)) {
            BT_INFO("d3d12", "%s\n", link_error.c_str());
            return E_FAIL;
        }
        vs_stage.patched = ps_stage.patched = true;
    }
    // A stage that declares a storage image or buffer it may write needs a device feature outside compute
    // (shaders/spirv_stores.h). Without it the pipeline would be created all the same and break
    // VUID-RuntimeSpirv-NonWritable-06340 / -06341, so the PSO is refused here with the stage named.
    for (const Stage& stage : stages) {
        if (!stage.entry) continue;
        const bool pixel = stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT;
        const VkBool32 allowed = pixel ? device_.info.features.fragmentStoresAndAtomics
                                       : device_.info.features.vertexPipelineStoresAndAtomics;
        if (allowed || !module_facts(*library, *stage.entry).writable_storage) continue;
        BT_INFO("d3d12", "%s (%s) writes a storage image or buffer, which needs the Vulkan feature %s; "
                     "the device does not have it enabled, so the pipeline is refused\n",
                     stage.entry->name.c_str(), stage.name,
                     pixel ? "fragmentStoresAndAtomics" : "vertexPipelineStoresAndAtomics");
        return E_NOTIMPL;
    }
    // Dual-source blending (D3D12 allows it on render target 0 only): the second source the pixel shader exports to
    // MRT1 must be Vulkan's Location 0, Index 1 (dual_source_fragment.h)
    const auto blend_src1 = [](D3D12_BLEND f) {
        return f == D3D12_BLEND_SRC1_COLOR || f == D3D12_BLEND_INV_SRC1_COLOR || f == D3D12_BLEND_SRC1_ALPHA ||
               f == D3D12_BLEND_INV_SRC1_ALPHA;
    };
    const D3D12_RENDER_TARGET_BLEND_DESC& rt0 = desc.BlendState.RenderTarget[0];
    const bool dual_source = rt0.BlendEnable && (blend_src1(rt0.SrcBlend) || blend_src1(rt0.DestBlend) ||
                                                 blend_src1(rt0.SrcBlendAlpha) || blend_src1(rt0.DestBlendAlpha));
    for (Stage& stage : stages) {
        if (!stage.entry) continue;
        if (dual_source && stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT) {
            if (stage.words.empty()) stage.words = library->spirv(*stage.entry);
            std::vector<std::uint32_t> patched = bootytrap::dual_source_patch_fragment(stage.words);
            static std::mutex named_mutex;
            static std::unordered_set<std::string> named;
            const bool moved = !patched.empty();
            if (moved) {
                stage.words = std::move(patched);
                stage.patched = true;
            }
            std::lock_guard lock(named_mutex);
            if (named.insert(stage.entry->name).second)
                BT_INFO("d3d12", "%s: dual-source blending, second source %s\n", stage.entry->name.c_str(),
                        moved ? "moved to Location 0, Index 1" : "left as it is (no Location 1 output)");
        }
        if (stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT && xbox.has_pixel_shader_options &&
            (pixel_options.texkill == 2 || pixel_options.depth_before_shader || pixel_options.conservative_z_export ||
             (samples > 1 && pixel_options.per_sample_iteration == 2))) {
            if (stage.words.empty()) stage.words = library->spirv(*stage.entry);
            std::string why;
            bool changed = false;
            if (!patch_xbox_pixel_options(stage.words, pixel_options, changed, why)) {
                BT_WARN_FIRST(32, "d3d12", "%s: cannot apply derived pixel options: %s\n",
                              stage.entry->name.c_str(), why.c_str());
                return E_NOTIMPL;
            }
            stage.patched |= changed;
        }
        // After the f16 link above, which can also edit the pixel shader's words.
        if (depth24_fragment && stage.bit == VK_SHADER_STAGE_FRAGMENT_BIT) {
            std::string why;
            if (stage.words.empty()) stage.words = library->spirv(*stage.entry);
            std::vector<std::uint32_t> patched = bootytrap::depth24_patch_fragment(stage.words, depth24_bias, why);
            if (patched.empty()) {
                BT_INFO("d3d12", "%s keeps float depth on a D24 target stored as D32: %s\n",
                             stage.entry->name.c_str(), why.c_str());
                depth24_fragment = false;
            } else {
                stage.words = std::move(patched);
                stage.patched = true;
            }
        }
        // The module is made when a pipeline is built from the recipe (build_formats) and destroyed after: a
        // module kept per pipeline held the driver's copy of its SPIR-V, and the title describes ~25,000 console
        // pipelines during boot (about 1 MiB of SPIR-V each), which pushed the process into swap.
        VkPipelineShaderStageCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        info.stage = stage.bit;
        info.pName = "main";
        info.pSpecializationInfo = heap_specialization();
        subgroup_size_for(*stage.entry, required_sizes[stage_infos.size()], info);
        stage_infos.push_back(info);
        recipe_.codes.push_back({stage.entry, stage.patched ? intern_spirv(std::move(stage.words)) : nullptr});
    }
    if (depth24_fragment && !ps_stage.entry) {  // no pixel shader: a built-in one writes the depth
        std::vector<std::uint32_t> words = bootytrap::depth24_depth_only_fragment(depth24_bias);
        if (words.empty()) return E_FAIL;
        VkPipelineShaderStageCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        info.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        info.pName = "main";
        stage_infos.push_back(info);
        recipe_.codes.push_back({nullptr, intern_spirv(std::move(words))});
    }

    // Input layout -> vertex input, by semantic. A mesh pipeline has none.
    std::vector<VkVertexInputAttributeDescription> attributes;
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputBindingDivisorDescriptionEXT> divisors;
    std::uint32_t divisor_slots = 0;
    UINT slot_end[D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT] = {};
    for (UINT i = 0; !mesh && i < desc.InputLayout.NumElements; ++i) {
        const D3D12_INPUT_ELEMENT_DESC& element = desc.InputLayout.pInputElementDescs[i];
        if (element.InputSlot >= D3D12_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT) return E_INVALIDARG;
        VkFormat format;
        UINT bytes;
        if (!vertex_format(element.Format, format, bytes)) {
            log_once("vertex attribute format not supported yet:", element.Format);
            return E_INVALIDARG;
        }
        const UINT alignment = std::min(bytes, 4u);
        const UINT offset = element.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT
                                ? (slot_end[element.InputSlot] + alignment - 1) / alignment * alignment
                                : element.AlignedByteOffset;
        slot_end[element.InputSlot] = offset + bytes;
        const bootytrap::SignatureElement* input = nullptr;
        for (const auto& e : stages[0].entry->input_signature)
            if (e.system_value == 0 && e.semantic_index == element.SemanticIndex &&
                equal_semantic(e.semantic, element.SemanticName))
                input = &e;
        if (!input) continue;  // the shader does not read this element
        attributes.push_back({input->register_index, element.InputSlot, format, offset});
        const bool instance = element.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        // Step rate 0: every instance reads element 0, which a stride of 0 gives (set at each draw).
        if (instance && element.InstanceDataStepRate == 0) graphics_.zero_step_slots |= 1u << element.InputSlot;
        if (instance && element.InstanceDataStepRate > 1) {
            if (!device_.info.vertex_attribute_divisor) {
                log_once("instance step rates above 1 need vertexAttributeInstanceRateDivisor; rate",
                         int(element.InstanceDataStepRate));
                return E_NOTIMPL;
            }
            if (!(divisor_slots & (1u << element.InputSlot))) {
                divisor_slots |= 1u << element.InputSlot;
                divisors.push_back({element.InputSlot, element.InstanceDataStepRate});
            }
        }
        if (!(graphics_.vertex_slots & (1u << element.InputSlot))) {
            graphics_.vertex_slots |= 1u << element.InputSlot;
            bindings.push_back({element.InputSlot, 0,  // stride: dynamic, from IASetVertexBuffers
                                instance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX});
        }
    }
    for (const auto& e : stages[0].entry->input_signature) {
        if (e.system_value) continue;
        const bool fed = std::any_of(attributes.begin(), attributes.end(),
                                     [&](const auto& a) { return a.location == e.register_index; });
        if (!fed) {  // D3D12 rejects an input layout that leaves a shader input unfed
            BT_INFO("d3d12", "the input layout does not feed %s%u (register %u)\n",
                         e.semantic.c_str(), e.semantic_index, e.register_index);
            return E_INVALIDARG;
        }
    }
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    switch (int(mesh ? D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE : desc.PrimitiveTopologyType)) {  // mesh: not used
    case D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT: assembly.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST; break;
    case D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE: assembly.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; break;
    case D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE: assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; break;
    case 19:
        // The console's type for its rect-list pipelines (sp72: a slot-86 stream with type 19, drawn with the
        // console-only RECTLIST topology 0x11, which the console list draws as two triangles per rectangle).
        log_once("console rect-list pipeline (topology type 19) made with the triangle type; type", 19);
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        break;
    default:
        log_once("primitive topology type not supported:", desc.PrimitiveTopologyType);
        return E_INVALIDARG;
    }
    if (!mesh) {  // a mesh PSO has no index buffer: its strip cut is ignored
        if (desc.IBStripCutValue != D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED &&
            desc.IBStripCutValue != D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFF &&
            desc.IBStripCutValue != D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_0xFFFFFFFF) {
            log_once("index-buffer strip cut value not supported:", desc.IBStripCutValue);
            return E_INVALIDARG;
        }
        graphics_.strip_cut = desc.IBStripCutValue;
    }

    const D3D12_RASTERIZER_DESC& r = desc.RasterizerState;
    if (r.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF &&
        r.ConservativeRaster != D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON) return E_INVALIDARG;
    if (r.ConservativeRaster == D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON) {
        if (device_.conservative_raster_tier == D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED) {
            log_once("conservative rasterization needs enabled VK_EXT_conservative_rasterization and Tier 1 precision", 1);
            return E_INVALIDARG;
        }
        // A mesh pipeline's stream carries no topology: it draws triangles (sp35: every mesh pipeline the title
        // derived with conservative rasterization, slot 55, was refused here).
        if (r.FillMode != D3D12_FILL_MODE_SOLID ||
            (!mesh && desc.PrimitiveTopologyType != D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)) return E_INVALIDARG;
        // Target-independent rasterization is a separate pipeline path; do not silently ignore its count.
        if (r.ForcedSampleCount) {
            log_once("ForcedSampleCount (target-independent rasterization) not supported yet; count",
                     int(r.ForcedSampleCount));
            return E_NOTIMPL;
        }
    }
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = r.FillMode == D3D12_FILL_MODE_WIREFRAME ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    raster.cullMode = r.CullMode == D3D12_CULL_MODE_FRONT  ? VK_CULL_MODE_FRONT_BIT
                      : r.CullMode == D3D12_CULL_MODE_BACK ? VK_CULL_MODE_BACK_BIT
                                                           : VK_CULL_MODE_NONE;
    // With the negative-height viewport, framebuffer winding matches D3D12's screen-space winding.
    raster.frontFace = r.FrontCounterClockwise ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    // The D24-as-D32 pixel stage applies the bias itself, in D24 units (depth24_fragment above): the
    // rasterizer's bias stays off and zero, so its clamp needs no depthBiasClamp feature either.
    raster.depthBiasEnable = !depth24_fragment && (r.DepthBias || r.SlopeScaledDepthBias != 0.0f);
    if (raster.depthBiasEnable) {
        raster.depthBiasConstantFactor = float(r.DepthBias);
        raster.depthBiasClamp = r.DepthBiasClamp;
        raster.depthBiasSlopeFactor = r.SlopeScaledDepthBias;
    }
    raster.lineWidth = 1.0f;
    // DEBUG (BOOTYTRAP_PIPE_CULL_NONE / BOOTYTRAP_PIPE_DEPTH_ALWAYS = <parts of shader names>[,...]): the matching
    // pipelines cull no faces / pass every depth and stencil test, to tell where their primitives are lost
    std::string stage_names;
    for (const Recipe::Code& code : recipe_.codes)
        if (code.entry) stage_names += code.entry->name + " ";
    const auto debug_match = [&](const std::string& parts) {
        for (std::string rest = parts; !rest.empty();) {
            const std::size_t comma = rest.find(',');
            const std::string part = rest.substr(0, comma);
            if (!part.empty() && stage_names.find(part) != std::string::npos) return true;
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return false;
    };
    const bool debug_cull_none = debug_match(sw::get(sw::PIPE_CULL_NONE));
    const bool debug_depth_always = debug_match(sw::get(sw::PIPE_DEPTH_ALWAYS));
    const bool debug_no_writes = debug_match(sw::get(sw::PIPE_NO_WRITES));
    if (debug_cull_none) raster.cullMode = VK_CULL_MODE_NONE;
    if (debug_cull_none || debug_depth_always || debug_no_writes)
        BT_INFO_FIRST(64, "d3d12", "debug pipeline state for %s:%s%s%s\n", stage_names.c_str(),
                      debug_cull_none ? " cull none" : "", debug_depth_always ? " depth/stencil always pass" : "",
                      debug_no_writes ? " writes nothing" : "");
    // No depth clipping: fragments outside the viewport's depth range are kept and their depth clamped to it, as
    // D3D12 clamps output depth to MinDepth..MaxDepth anyway (needs depthClamp, checked below).
    raster.depthClampEnable = r.DepthClipEnable ? VK_FALSE : VK_TRUE;

    VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    multisample.rasterizationSamples = VkSampleCountFlagBits(samples);
    const VkSampleMask sample_mask = desc.SampleMask;
    multisample.pSampleMask = &sample_mask;
    multisample.alphaToCoverageEnable = desc.BlendState.AlphaToCoverageEnable;
    if (xbox.has_pixel_shader_options && pixel_options.per_sample_iteration != 0 && samples > 1) {
        multisample.sampleShadingEnable = pixel_options.per_sample_iteration == 1;
        multisample.minSampleShading = multisample.sampleShadingEnable ? 1.0f : 0.0f;
        if (multisample.sampleShadingEnable && !device_.info.features.sampleRateShading) {
            log_once("Xbox PerSampleIteration=ENABLE needs the Vulkan sampleRateShading feature", 0);
            return E_NOTIMPL;
        }
    }

    const D3D12_DEPTH_STENCIL_DESC& ds = desc.DepthStencilState;
    VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth.depthTestEnable = ds.DepthEnable;
    depth.depthWriteEnable = ds.DepthEnable && ds.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL;
    depth.depthCompareOp = compare_op(ds.DepthFunc);
    depth.stencilTestEnable = ds.StencilEnable;
    depth.front = stencil_face(ds.FrontFace, ds.StencilReadMask, ds.StencilWriteMask);
    depth.back = stencil_face(ds.BackFace, ds.StencilReadMask, ds.StencilWriteMask);
    if (t_xbox_derived_pso_state.has_depth_stencil_options) {
        const XboxDepthStencilOptions& options = t_xbox_derived_pso_state.depth_stencil_options;
        // D3D12_DEPTH_STENCIL_DESC has one mask pair for both faces. Xbox's derived state overrides the back face
        // independently; Vulkan keeps those masks in each VkStencilOpState.
        depth.back.compareMask = options.stencil_read_mask_back;
        depth.back.writeMask = options.stencil_write_mask_back;
    }
    if (t_depth_bounds) {  // the bounds are dynamic state, set per draw from the list's OMSetDepthBounds
        if (device_.info.features.depthBounds) {
            depth.depthBoundsTestEnable = VK_TRUE;
            depth.minDepthBounds = 0.0f;
            depth.maxDepthBounds = 1.0f;
        } else {
            log_once("a depth-bounds test without the depthBounds feature; drawn without it", 0);
        }
    }
    if (debug_depth_always) {
        depth.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        depth.stencilTestEnable = VK_FALSE;
    }

    std::vector<VkPipelineColorBlendAttachmentState> blends(desc.NumRenderTargets);
    for (UINT i = 0; i < desc.NumRenderTargets; ++i) {
        const D3D12_RENDER_TARGET_BLEND_DESC& b =
            desc.BlendState.RenderTarget[desc.BlendState.IndependentBlendEnable ? i : 0];
        blends[i].blendEnable = b.BlendEnable;
        blends[i].srcColorBlendFactor = blend_factor(b.SrcBlend);
        blends[i].dstColorBlendFactor = blend_factor(b.DestBlend);
        blends[i].colorBlendOp = blend_op(b.BlendOp);
        blends[i].srcAlphaBlendFactor = blend_factor(b.SrcBlendAlpha);
        blends[i].dstAlphaBlendFactor = blend_factor(b.DestBlendAlpha);
        blends[i].alphaBlendOp = blend_op(b.BlendOpAlpha);
        blends[i].colorWriteMask = xbox.has_depth_stencil_options &&
                                           xbox.depth_stencil_options.color_writes_on_depth_pass_disable
                                       ? 0
                                       : b.RenderTargetWriteMask & 0xf;  // R, G, B, A in both APIs
        // B8G8R8X8 has no alpha, so blending reads destination alpha as 1 there (WARP and AMD's D3D12 driver),
        // where its BGRA8 Vulkan image would read the X byte. For colour SRC_ALPHA_SAT is min(As, 1 - Ad), so 0;
        // for alpha it is 1 in both APIs already.
        if (alpha_unused(desc.RTVFormats[i])) {
            const auto dest_alpha_one = [](VkBlendFactor& factor, bool colour) {
                if (factor == VK_BLEND_FACTOR_DST_ALPHA) factor = VK_BLEND_FACTOR_ONE;
                else if (factor == VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA) factor = VK_BLEND_FACTOR_ZERO;
                else if (colour && factor == VK_BLEND_FACTOR_SRC_ALPHA_SATURATE) factor = VK_BLEND_FACTOR_ZERO;
            };
            dest_alpha_one(blends[i].srcColorBlendFactor, true);
            dest_alpha_one(blends[i].dstColorBlendFactor, true);
            dest_alpha_one(blends[i].srcAlphaBlendFactor, false);
            dest_alpha_one(blends[i].dstAlphaBlendFactor, false);
        }
    }
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = std::uint32_t(blends.size());
    blend.pAttachments = blends.data();
    // A logic op replaces blending for every target in Vulkan (one per pipeline), and D3D12 takes it from
    // RenderTarget[0]. Vulkan applies it to integer and normalized formats and skips float ones.
    const D3D12_RENDER_TARGET_BLEND_DESC& first = desc.BlendState.RenderTarget[0];
    if (desc.NumRenderTargets && first.LogicOpEnable) {
        if (unsigned(first.LogicOp) > D3D12_LOGIC_OP_OR_INVERTED) return E_INVALIDARG;
        blend.logicOpEnable = VK_TRUE;
        blend.logicOp = logic_op(first.LogicOp);
    }

    // State that needs a Vulkan feature the device did not enable (VulkanDeviceInfo::features) is refused, rather
    // than handed to the driver against the spec.
    const VkPhysicalDeviceFeatures& features = device_.info.features;
    const auto refuse = [&](const char* what, int value) {
        log_once(what, value);
        return E_NOTIMPL;
    };
    if (raster.polygonMode != VK_POLYGON_MODE_FILL && !features.fillModeNonSolid)
        return refuse("wireframe fill needs fillModeNonSolid, which the device lacks; fill mode", r.FillMode);
    if (raster.depthBiasEnable && raster.depthBiasClamp != 0.0f && !features.depthBiasClamp)
        return refuse("a depth-bias clamp needs depthBiasClamp, which the device lacks; clamp x1000",
                      int(raster.depthBiasClamp * 1000));
    for (std::size_t i = 1; i < blends.size(); ++i)
        if (std::memcmp(&blends[i], &blends[0], sizeof(blends[0])) != 0 && !features.independentBlend)
            return refuse("per-render-target blend state needs independentBlend, which the device lacks; target",
                          int(i));
    const auto src1 = [](VkBlendFactor f) {
        return f == VK_BLEND_FACTOR_SRC1_COLOR || f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR ||
               f == VK_BLEND_FACTOR_SRC1_ALPHA || f == VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    };
    for (const auto& b : blends)
        if (b.blendEnable && !features.dualSrcBlend &&
            (src1(b.srcColorBlendFactor) || src1(b.dstColorBlendFactor) || src1(b.srcAlphaBlendFactor) ||
             src1(b.dstAlphaBlendFactor)))
            return refuse("SRC1 blend factors need dualSrcBlend, which the device lacks; factor",
                          int(b.srcColorBlendFactor));
    if (blend.logicOpEnable && !features.logicOp)
        return refuse("logic ops need logicOp, which the device lacks; op", int(first.LogicOp));
    if (raster.depthClampEnable && !features.depthClamp)
        return refuse("DepthClipEnable = FALSE needs depthClamp, which the device lacks; flag", 0);

    graphics_.color_formats.assign(desc.NumRenderTargets, VK_FORMAT_UNDEFINED);
    for (UINT i = 0; i < desc.NumRenderTargets; ++i) {
        if (desc.RTVFormats[i] == DXGI_FORMAT_UNKNOWN) continue;
        graphics_.color_formats[i] = desc.RTVFormats[i] == DXGI_FORMAT_A8_UNORM && a_unorm_attachments.load()
                                         ? VK_FORMAT_A8_UNORM_KHR
                                         : vulkan_format(desc.RTVFormats[i], false).format;
        if (graphics_.color_formats[i] == VK_FORMAT_UNDEFINED) {
            log_once("render-target format not supported yet:", desc.RTVFormats[i]);
            // DEBUG: which pipelines the unsupported target format refuses.
            BT_DEBUG_FIRST(40, "d3d12", "RT format %d refused for vs=%s ps=%s (target %u of %u)\n",
                           int(desc.RTVFormats[i]), stages[0].entry ? stages[0].entry->name.c_str() : "-",
                           stages[2].entry ? stages[2].entry->name.c_str() : "-", i, desc.NumRenderTargets);
            return E_INVALIDARG;
        }
        if (i < 8 && wide_export_format(graphics_.color_formats[i])) recipe_.wide_targets |= 1u << i;
    }
    if (desc.DSVFormat != DXGI_FORMAT_UNKNOWN) {
        Format f = vulkan_format(desc.DSVFormat, true);
        if (f.format == VK_FORMAT_D24_UNORM_S8_UINT && !device_.depth_usable(f.format))
            f.format = VK_FORMAT_D32_SFLOAT_S8_UINT;  // as CreateCommittedResource does
        graphics_.depth_format = f.format;
        graphics_.depth_aspects = f.aspects;
    }
    if (samples > 1) {
        const auto& dinfo = device_.info;
        const bool has_color = std::any_of(graphics_.color_formats.begin(), graphics_.color_formats.end(),
                                           [](VkFormat f) { return f != VK_FORMAT_UNDEFINED; });
        const bool has_depth = graphics_.depth_format != VK_FORMAT_UNDEFINED;
        if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                dinfo.get_instance_proc ? dinfo.get_instance_proc(dinfo.instance, "vkGetPhysicalDeviceProperties")
                                        : nullptr)) {
            VkPhysicalDeviceProperties props{};
            get_props(dinfo.physical, &props);
            VkSampleCountFlags supported = ~VkSampleCountFlags(0);
            if (has_color) supported &= props.limits.framebufferColorSampleCounts;
            if (has_depth && (graphics_.depth_aspects & VK_IMAGE_ASPECT_DEPTH_BIT))
                supported &= props.limits.framebufferDepthSampleCounts;
            if (has_depth && (graphics_.depth_aspects & VK_IMAGE_ASPECT_STENCIL_BIT))
                supported &= props.limits.framebufferStencilSampleCounts;
            if (!has_color && !has_depth) supported &= props.limits.framebufferNoAttachmentsSampleCounts;
            if (!(supported & samples)) {
                log_once("multisample count not supported by framebuffer limits; samples", int(samples));
                return E_INVALIDARG;
            }
        }
        if ((has_color || has_depth) && !device_.image_format_properties) {
            log_once("cannot query per-format multisample support; samples", int(samples));
            return E_INVALIDARG;
        }
        for (const VkFormat fmt : graphics_.color_formats) {
            if (fmt == VK_FORMAT_UNDEFINED) continue;
            VkImageFormatProperties img_props{};
            if (device_.image_format_properties(dinfo.physical, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 0, &img_props) != VK_SUCCESS ||
                !(img_props.sampleCounts & samples)) {
                log_once("multisample count not supported by color attachment format; samples", int(samples));
                return E_INVALIDARG;
            }
        }
        if (has_depth) {
            VkImageFormatProperties img_props{};
            if (device_.image_format_properties(dinfo.physical, graphics_.depth_format, VK_IMAGE_TYPE_2D,
                                                VK_IMAGE_TILING_OPTIMAL,
                                                VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0,
                                                &img_props) != VK_SUCCESS ||
                !(img_props.sampleCounts & samples)) {
                log_once("multisample count not supported by depth/stencil attachment format; samples",
                         int(samples));
                return E_INVALIDARG;
            }
        }
    }
    // Every stage this path accepts reads the user SGPRs, so the range covers the whole stage table, not only the
    // stages present. A stage added to the table (geometry, mesh) is covered without touching this.
    // (The geometry bit only where the device has the stage: a range may not name a stage it cannot run.)
    for (const Stage& stage : stages)
        if (stage.bit != VK_SHADER_STAGE_GEOMETRY_BIT || device_.info.features.geometryShader)
            graphics_.push_stages |= stage.bit;
    VkDescriptorSetLayout set0_layout = VK_NULL_HANDLE;
    if (uses_bindless) {
        set0_layout = device_.bindless->layout();
        graphics_.bindless_set = device_.bindless->set();
    }
    graphics_.layout = shared_pipeline_layout(dev, vk.vkCreatePipelineLayout, graphics_.push_stages, set0_layout);
    if (!graphics_.layout) return E_FAIL;

    // Kept for variants: a draw that leaves a slot unbound needs this pipeline with that format undefined.
    graphics_.mesh = mesh;
    recipe_.mesh = mesh;
    recipe_.stages = std::move(stage_infos);
    recipe_.attributes = std::move(attributes);
    recipe_.bindings = std::move(bindings);
    recipe_.divisors = std::move(divisors);
    recipe_.assembly = assembly;
    recipe_.raster = raster;
    recipe_.conservative = r.ConservativeRaster == D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
    recipe_.multisample = multisample;
    graphics_.samples = samples;
    recipe_.sample_mask = sample_mask;
    recipe_.depth = depth;
    graphics_.depth_bounds = depth.depthBoundsTestEnable;
    if (t_xbox_derived_pso_state.has_depth_stencil_options) {
        const XboxDepthStencilOptions& options = t_xbox_derived_pso_state.depth_stencil_options;
        const bool has_reference = options.stencil_test_ref_value_front || options.stencil_op_ref_value_front ||
                                   options.stencil_test_ref_value_back || options.stencil_op_ref_value_back;
        graphics_.xbox_stencil_reference_override = has_reference;
        graphics_.xbox_stencil_reference_front = options.stencil_test_ref_value_front;
        graphics_.xbox_stencil_reference_back = options.stencil_test_ref_value_back;
    }
    // DEBUG (BOOTYTRAP_PIPE_NO_WRITES): the matching pipelines' draws leave no colour, depth or stencil behind
    if (debug_no_writes) {
        for (auto& b : blends) b.colorWriteMask = 0;
        depth.depthWriteEnable = VK_FALSE;
        depth.front.writeMask = depth.back.writeMask = 0;
        recipe_.depth = depth;
    }
    recipe_.blends = std::move(blends);
    recipe_.blend = blend;
    // A console pipeline (device slot 57/55) is built per draw for the formats it binds (format_variant), so it
    // has no base pipeline: compiling one here held the title's job workers in the driver (its slot-57 jobs create
    // pipelines during boot, and the UI could not start until they finished).
    graphics_.pipeline = t_formats_from_targets ? VK_NULL_HANDLE : build(0);
    if (!graphics_.pipeline && !t_formats_from_targets) return E_FAIL;
    graphics_.variant = [this](std::uint32_t unbound) { return variant(unbound); };
    // Console pipelines take every draw's formats from its targets; the others use it for RECTLIST draws
    graphics_.formats_from_targets = t_formats_from_targets;
    graphics_.format_variant = [this](const std::vector<VkFormat>& colors, VkFormat depth,
                                      VkImageAspectFlags aspects, bool quad_mask, bool rect) {
        return format_variant(colors, depth, aspects, quad_mask, rect);
    };

    if (code_stage) {
        const auto fssm = shader_fssm(*code_stage->info, code_stage->code);
        VkDeviceSize offset = 0;
        if (!device_.arena_allocate(fssm->size(), 256, offset, DeviceState::arena_shader)) return E_OUTOFMEMORY;
        std::memcpy(device_.arena.mapped + offset, fssm->data(), fssm->size());
        code_bytes_ = fssm->size();
        code_base_ = offset;
        graphics_.code_base = offset;
    }
    device_.context->add_graphics_pipeline(id(), graphics_);
    {
        std::vector<const bootytrap::ShaderEntry*> present;
        for (const Stage& stage : stages)
            if (stage.code.pShaderBytecode && stage.code.BytecodeLength) present.push_back(stage.entry);
        note_table_extents(id(), present);
    }
    registered_ = true;
    is_graphics_ = true;
    // The shader parts of a console pipeline are built when the compile pool is idle, ahead of its first draw on the
    // thread that submits (sp460: 18% of it in game); a draw that comes first waits on lib_mutex_ or builds them itself
    if (t_formats_from_targets && device_.info.graphics_pipeline_library) {
        AddRef();
        post_idle_compile([this] {
            link_formats({}, VK_FORMAT_UNDEFINED, 0, false, false, true);
            Release();
        });
    }
    return S_OK;
}

bool PipelineState::rect_stages(std::vector<VkShaderModule>& modules, std::vector<VkPipelineShaderStageCreateInfo>& stages) const {
    const Recipe& r = recipe_;
    auto& vk = device_.context->vk;
    const VkDevice dev = device_.info.device;
    std::string why;
    const auto refuse = [&](const std::string& reason) {
        const std::string key = "RECTLIST drawn as triangles: " + reason;
        const std::string line = "[d3d12] " + key + "; pipeline " + stage_names();
        if (bootytrap::errors::note("d3d12", key, line.c_str())) BT_INFO("d3d12", "%s\n", line.c_str() + 12);
        return false;
    };
    if (!device_.info.features.geometryShader) return refuse("no geometryShader feature");
    const bootytrap::ShaderLibrary* library = device_.library();
    for (std::size_t i = 0; i < r.stages.size(); ++i) {
        if (r.stages[i].stage != VK_SHADER_STAGE_VERTEX_BIT) continue;
        const Recipe::Code& code = r.codes[i];
        std::shared_ptr<const std::vector<std::uint32_t>> loaded;
        const std::vector<std::uint32_t>* words = code.words.get();
        if (!words && library && code.entry) {
            loaded = library->spirv_shared(*code.entry);
            words = loaded.get();
        }
        if (!words || words->empty()) return refuse("the vertex shader's SPIR-V is missing");
        std::vector<std::uint32_t> gs;
        if (!rect_geometry_shader(*words, gs, why)) return refuse(why);
        for (const std::vector<std::uint32_t>* module_words : {words, static_cast<const std::vector<std::uint32_t>*>(&gs)}) {
            VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            module_info.codeSize = module_words->size() * 4;
            module_info.pCode = module_words->data();
            VkShaderModule module = VK_NULL_HANDLE;
            if (vk.vkCreateShaderModule(dev, &module_info, nullptr, &module) != VK_SUCCESS)
                return refuse("a shader module could not be made");
            modules.push_back(module);
        }
        VkPipelineShaderStageCreateInfo vertex = r.stages[i];
        vertex.module = modules[0];
        VkPipelineShaderStageCreateInfo geometry{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        geometry.stage = VK_SHADER_STAGE_GEOMETRY_BIT;
        geometry.module = modules[1];
        geometry.pName = "main";
        stages = {vertex, geometry};
        return true;
    }
    return refuse("a pipeline without a vertex shader");
}

// The render targets a pixel shader exports to with 32-bit exports (EXPORT32 specialization), from the formats a draw
// binds: what the console driver picks at the PSO it builds for those targets
static std::uint32_t wide_targets_of(const std::vector<VkFormat>& colors) {
    std::uint32_t mask = 0;
    for (std::size_t i = 0; i < colors.size() && i < 8; ++i)
        if (wide_export_format(colors[i])) mask |= 1u << i;
    return mask;
}

VkPipeline PipelineState::link_formats(const std::vector<VkFormat>& colors, VkFormat depth_format,
                                       VkImageAspectFlags depth_aspects, bool quad_mask, bool rect,
                                       bool libs_only) const {
    std::lock_guard lock(lib_mutex_);
    if (libs_failed_) return VK_NULL_HANDLE;
    const Recipe& r = recipe_;
    auto& vk = device_.context->vk;
    const VkDevice dev = device_.info.device;
    std::string name = "graphics";
    for (const Recipe::Code& code : r.codes)
        if (code.entry) name += " " + code.entry->name;
    const auto create = [&](VkGraphicsPipelineCreateInfo info, VkGraphicsPipelineLibraryFlagsEXT parts,
                            const char* what) -> VkPipeline {
        VkGraphicsPipelineLibraryCreateInfoEXT lib{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
                                                   info.pNext, parts};
        info.pNext = &lib;
        info.flags |= VK_PIPELINE_CREATE_LIBRARY_BIT_KHR;
        info.layout = graphics_.layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        const DeviceState::PipelineCacheRef cache = device_.lease_pipeline_cache();
        const ULONGLONG start = rt::os::tick_ms();
        const std::uint64_t compile_id = bootytrap::stats::compile_started(name.c_str());
        bootytrap::pso_feedback::Probe probe;
        probe.chain(info);
        if (vk.vkCreateGraphicsPipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) != VK_SUCCESS)
            pipeline = VK_NULL_HANDLE;
        probe.note(bootytrap::pso_feedback::library);
        bootytrap::stats::compile_finished(compile_id);
        if (const ULONGLONG took = rt::os::tick_ms() - start; took > 2000)
            BT_INFO("d3d12", "%s %s library compiled in %llu ms\n", name.c_str(), what, (unsigned long long)took);
        return pipeline;
    };

    // pre-rasterization: VS/GS or MS, viewport, rasterization
    const auto pre_raster = [&](const std::vector<VkPipelineShaderStageCreateInfo>& stages,
                                const char* what) -> VkPipeline {
        static constexpr VkDynamicState pre_dynamic[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = std::uint32_t(std::size(pre_dynamic));
        dynamic.pDynamicStates = pre_dynamic;
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = 1;
        viewport.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo raster = r.raster;
        VkPipelineRasterizationConservativeStateCreateInfoEXT conservative{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
        if (r.conservative) {
            conservative.conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
            conservative.pNext = raster.pNext;
            raster.pNext = &conservative;
        }
        const VkPipelineRenderingCreateInfo no_formats{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &no_formats};
        info.stageCount = std::uint32_t(stages.size());
        info.pStages = stages.data();
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pDynamicState = &dynamic;
        return create(info, VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT, what);
    };

    if (!shader_libs_built_) {
        shader_libs_built_ = true;
        const bootytrap::ShaderLibrary* library = device_.library();
        std::vector<VkShaderModule> modules;
        std::vector<VkPipelineShaderStageCreateInfo> pre_stages, frag_stages;
        FragmentSpecialization frag_spec;
        bool ok = true;
        for (std::size_t i = 0; i < r.stages.size() && ok; ++i) {
            const Recipe::Code& code = r.codes[i];
            std::shared_ptr<const std::vector<std::uint32_t>> loaded;
            const std::vector<std::uint32_t>* words = code.words.get();
            if (!words) {
                if (!library || !code.entry) {
                    ok = false;
                    break;
                }
                loaded = library->spirv_shared(*code.entry);
                words = loaded.get();
            }
            VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            module_info.codeSize = words->size() * 4;
            module_info.pCode = words->data();
            VkShaderModule module = VK_NULL_HANDLE;
            if (words->empty() || vk.vkCreateShaderModule(dev, &module_info, nullptr, &module) != VK_SUCCESS) {
                ok = false;
                break;
            }
            modules.push_back(module);
            VkPipelineShaderStageCreateInfo stage = r.stages[i];
            stage.module = module;
            if (stage.stage == VK_SHADER_STAGE_FRAGMENT_BIT)
                stage.pSpecializationInfo = fragment_specialization(frag_spec, false, r.wide_targets);
            (stage.stage == VK_SHADER_STAGE_FRAGMENT_BIT ? frag_stages : pre_stages).push_back(stage);
        }
        const VkPipelineRenderingCreateInfo no_formats{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        VkPipelineMultisampleStateCreateInfo multisample = r.multisample;
        multisample.pSampleMask = &r.sample_mask;
        if (ok && !r.mesh) {  // vertex input: bindings, attributes, input assembly
            static constexpr VkDynamicState vi_dynamic[] = {VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
                                                            VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
                                                            VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE};
            VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dynamic.dynamicStateCount = std::uint32_t(std::size(vi_dynamic)) - (r.bindings.empty() ? 1 : 0);
            dynamic.pDynamicStates = vi_dynamic;
            VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            VkPipelineVertexInputDivisorStateCreateInfoEXT divisor_state{
                VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
            if (!r.divisors.empty()) {
                divisor_state.vertexBindingDivisorCount = std::uint32_t(r.divisors.size());
                divisor_state.pVertexBindingDivisors = r.divisors.data();
                vertex_input.pNext = &divisor_state;
            }
            vertex_input.vertexBindingDescriptionCount = std::uint32_t(r.bindings.size());
            vertex_input.pVertexBindingDescriptions = r.bindings.data();
            vertex_input.vertexAttributeDescriptionCount = std::uint32_t(r.attributes.size());
            vertex_input.pVertexAttributeDescriptions = r.attributes.data();
            VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            info.pVertexInputState = &vertex_input;
            info.pInputAssemblyState = &r.assembly;
            info.pDynamicState = &dynamic;
            vi_lib_ = create(info, VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT, "vertex input");
            ok = vi_lib_ != VK_NULL_HANDLE;
        }
        if (ok) {  // pre-rasterization: VS/GS or MS, viewport, rasterization
            pre_lib_ = pre_raster(pre_stages, "pre-rasterization");
            ok = pre_lib_ != VK_NULL_HANDLE;
        }
        if (ok) {  // fragment shader: PS, depth and stencil, multisample
            static constexpr VkDynamicState frag_dynamic[] = {VK_DYNAMIC_STATE_STENCIL_REFERENCE,
                                                              VK_DYNAMIC_STATE_DEPTH_BOUNDS};
            VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dynamic.dynamicStateCount = r.depth.depthBoundsTestEnable ? 2 : 1;
            dynamic.pDynamicStates = frag_dynamic;
            VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &no_formats};
            info.stageCount = std::uint32_t(frag_stages.size());
            info.pStages = frag_stages.data();
            info.pDepthStencilState = &r.depth;
            info.pMultisampleState = &multisample;
            info.pDynamicState = &dynamic;
            frag_lib_ = create(info, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, "fragment shader");
            ok = frag_lib_ != VK_NULL_HANDLE;
        }
        for (VkShaderModule module : modules) vk.vkDestroyShaderModule(dev, module, nullptr);
        if (!ok) {
            destroy_libraries();
            libs_failed_ = true;
            log_once("a graphics pipeline library could not be built; whole pipelines for this PSO, stages",
                     int(r.stages.size()));
            return VK_NULL_HANDLE;
        }
    }

    if (libs_only) return VK_NULL_HANDLE;

    // The pixel shader specialized for an OMSetSampleMaskX mask, its own fragment-shader part, built on first use
    VkPipeline frag = frag_lib_;
    if (quad_mask && !frag_quad_lib_ && !frag_quad_failed_) {
        frag_quad_failed_ = true;
        const bootytrap::ShaderLibrary* library = device_.library();
        for (std::size_t i = 0; i < r.stages.size(); ++i) {
            if (r.stages[i].stage != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
            const Recipe::Code& code = r.codes[i];
            std::shared_ptr<const std::vector<std::uint32_t>> loaded;
            const std::vector<std::uint32_t>* words = code.words.get();
            if (!words && library && code.entry) {
                loaded = library->spirv_shared(*code.entry);
                words = loaded.get();
            }
            VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            VkShaderModule module = VK_NULL_HANDLE;
            if (words && !words->empty()) {
                module_info.codeSize = words->size() * 4;
                module_info.pCode = words->data();
                if (vk.vkCreateShaderModule(dev, &module_info, nullptr, &module) != VK_SUCCESS) module = VK_NULL_HANDLE;
            }
            if (!module) break;
            VkPipelineShaderStageCreateInfo stage = r.stages[i];
            stage.module = module;
            FragmentSpecialization frag_spec;
            stage.pSpecializationInfo = fragment_specialization(frag_spec, true, r.wide_targets);
            static constexpr VkDynamicState frag_dynamic[] = {VK_DYNAMIC_STATE_STENCIL_REFERENCE,
                                                              VK_DYNAMIC_STATE_DEPTH_BOUNDS};
            VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dynamic.dynamicStateCount = r.depth.depthBoundsTestEnable ? 2 : 1;
            dynamic.pDynamicStates = frag_dynamic;
            const VkPipelineRenderingCreateInfo no_formats{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
            VkPipelineMultisampleStateCreateInfo multisample = r.multisample;
            multisample.pSampleMask = &r.sample_mask;
            VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &no_formats};
            info.stageCount = 1;
            info.pStages = &stage;
            info.pDepthStencilState = &r.depth;
            info.pMultisampleState = &multisample;
            info.pDynamicState = &dynamic;
            frag_quad_lib_ = create(info, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, "quad-masked fragment shader");
            frag_quad_failed_ = !frag_quad_lib_;
            vk.vkDestroyShaderModule(dev, module, nullptr);
            break;
        }
        // No pixel shader: nothing applies the mask, so the draw writes depth to every pixel of the quad
        if (frag_quad_failed_) log_once("an OMSetSampleMaskX mask on a pipeline whose pixel shader cannot take it; stages", int(r.stages.size()));
    }
    if (quad_mask && frag_quad_lib_) frag = frag_quad_lib_;
    // Exports specialized for the targets bound now, when they are wider than the PSO declared (sp584: the hair strand
    // pass's R32G32_UINT key target, declared otherwise, got the half-float pack the hardware drops: no hair)
    if (const std::uint32_t wide = wide_targets_of(colors); wide != r.wide_targets) {
        VkPipeline& variant = frag_wide_libs_[wide | (quad_mask ? 0x100u : 0u)];
        if (!variant) {
            const bootytrap::ShaderLibrary* library = device_.library();
            for (std::size_t i = 0; i < r.stages.size(); ++i) {
                if (r.stages[i].stage != VK_SHADER_STAGE_FRAGMENT_BIT) continue;
                const Recipe::Code& code = r.codes[i];
                std::shared_ptr<const std::vector<std::uint32_t>> loaded;
                const std::vector<std::uint32_t>* words = code.words.get();
                if (!words && library && code.entry) {
                    loaded = library->spirv_shared(*code.entry);
                    words = loaded.get();
                }
                VkShaderModule module = VK_NULL_HANDLE;
                if (words && !words->empty()) {
                    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                    module_info.codeSize = words->size() * 4;
                    module_info.pCode = words->data();
                    if (vk.vkCreateShaderModule(dev, &module_info, nullptr, &module) != VK_SUCCESS)
                        module = VK_NULL_HANDLE;
                }
                if (!module) break;
                VkPipelineShaderStageCreateInfo stage = r.stages[i];
                stage.module = module;
                FragmentSpecialization frag_spec;
                stage.pSpecializationInfo = fragment_specialization(frag_spec, quad_mask, wide);
                static constexpr VkDynamicState frag_dynamic[] = {VK_DYNAMIC_STATE_STENCIL_REFERENCE,
                                                                  VK_DYNAMIC_STATE_DEPTH_BOUNDS};
                VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
                dynamic.dynamicStateCount = r.depth.depthBoundsTestEnable ? 2 : 1;
                dynamic.pDynamicStates = frag_dynamic;
                const VkPipelineRenderingCreateInfo no_formats{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
                VkPipelineMultisampleStateCreateInfo multisample = r.multisample;
                multisample.pSampleMask = &r.sample_mask;
                VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &no_formats};
                info.stageCount = 1;
                info.pStages = &stage;
                info.pDepthStencilState = &r.depth;
                info.pMultisampleState = &multisample;
                info.pDynamicState = &dynamic;
                variant = create(info, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT, "wide-export fragment shader");
                vk.vkDestroyShaderModule(dev, module, nullptr);
                break;
            }
        }
        // No pixel shader (a depth-only pass): there is nothing to specialize
        if (variant) frag = variant;
    }

    // The vertex shader and a geometry shader completing RECTLIST rectangles, built on first use
    VkPipeline pre = pre_lib_;
    if (rect && !pre_rect_lib_ && !pre_rect_failed_) {
        pre_rect_failed_ = true;
        std::vector<VkShaderModule> modules;
        std::vector<VkPipelineShaderStageCreateInfo> stages;
        if (rect_stages(modules, stages)) {
            pre_rect_lib_ = pre_raster(stages, "rect-list pre-rasterization");
            pre_rect_failed_ = !pre_rect_lib_;
        }
        for (VkShaderModule module : modules) vk.vkDestroyShaderModule(dev, module, nullptr);
    }
    if (rect) {
        if (!pre_rect_lib_) return VK_NULL_HANDLE;  // build_formats tries a whole pipeline
        pre = pre_rect_lib_;
    }

    // Fragment output: blend, multisample, the formats; one per format key
    std::vector<std::uint32_t> key(colors.begin(), colors.end());
    key.push_back(std::uint32_t(depth_format));
    key.push_back(std::uint32_t(depth_aspects));
    VkPipeline& output = output_libs_[key];
    if (!output) {
        static constexpr VkDynamicState out_dynamic[] = {VK_DYNAMIC_STATE_BLEND_CONSTANTS};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = std::uint32_t(std::size(out_dynamic));
        dynamic.pDynamicStates = out_dynamic;
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = std::uint32_t(colors.size());
        rendering.pColorAttachmentFormats = colors.data();
        if (depth_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) rendering.depthAttachmentFormat = depth_format;
        if (depth_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) rendering.stencilAttachmentFormat = depth_format;
        VkPipelineMultisampleStateCreateInfo multisample = r.multisample;
        multisample.pSampleMask = &r.sample_mask;
        VkPipelineColorBlendStateCreateInfo blend = r.blend;
        blend.attachmentCount = std::uint32_t(r.blends.size());
        blend.pAttachments = r.blends.data();
        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering};
        info.pColorBlendState = &blend;
        info.pMultisampleState = &multisample;
        info.pDynamicState = &dynamic;
        output = create(info, VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT, "fragment output");
        if (!output) {
            output_libs_.erase(key);
            return VK_NULL_HANDLE;
        }
    }

    // The link: no link-time optimisation, so no shader is compiled here
    std::vector<VkPipeline> parts;
    if (vi_lib_) parts.push_back(vi_lib_);
    parts.push_back(pre);
    parts.push_back(frag);
    parts.push_back(output);
    VkPipelineLibraryCreateInfoKHR libraries{VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR};
    libraries.libraryCount = std::uint32_t(parts.size());
    libraries.pLibraries = parts.data();
    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &libraries};
    info.layout = graphics_.layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const DeviceState::PipelineCacheRef cache = device_.lease_pipeline_cache();
    bootytrap::pso_feedback::Probe probe;
    probe.chain(info);
    if (vk.vkCreateGraphicsPipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) != VK_SUCCESS)
        pipeline = VK_NULL_HANDLE;
    probe.note(bootytrap::pso_feedback::link);
    bootytrap::stats::named("gpl.links").fetch_add(1, std::memory_order_relaxed);
    return pipeline;
}

void PipelineState::destroy_libraries() const {
    auto& vk = device_.context->vk;
    const VkDevice dev = device_.info.device;
    for (VkPipeline* lib : {&vi_lib_, &pre_lib_, &frag_lib_, &frag_quad_lib_, &pre_rect_lib_})
        if (*lib) {
            vk.vkDestroyPipeline(dev, *lib, nullptr);
            *lib = VK_NULL_HANDLE;
        }
    for (const auto& [key, lib] : output_libs_)
        if (lib) vk.vkDestroyPipeline(dev, lib, nullptr);
    output_libs_.clear();
    for (const auto& [key, lib] : frag_wide_libs_)
        if (lib) vk.vkDestroyPipeline(dev, lib, nullptr);
    frag_wide_libs_.clear();
}

VkPipeline PipelineState::build_formats(const std::vector<VkFormat>& colors, VkFormat depth_format,
                                        VkImageAspectFlags depth_aspects, bool quad_mask, bool rect, bool full) const {
    if (device_.info.graphics_pipeline_library && !full)
        if (const VkPipeline linked = link_formats(colors, depth_format, depth_aspects, quad_mask, rect))
            return linked;
    // The stride state is last: a pipeline without vertex bindings (a full-screen pass that builds its vertices
    // from SV_VertexID) leaves it out, since no vkCmdBindVertexBuffers2 would ever set it
    // (VUID-vkCmdDraw-pStrides-04913).
    static constexpr VkDynamicState dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,          VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE, VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE};
    const Recipe& r = recipe_;
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.colorAttachmentCount = std::uint32_t(colors.size());
    rendering.pColorAttachmentFormats = colors.data();
    if (depth_aspects & VK_IMAGE_ASPECT_DEPTH_BIT) rendering.depthAttachmentFormat = depth_format;
    if (depth_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) rendering.stencilAttachmentFormat = depth_format;

    VkPipelineVertexInputStateCreateInfo vertex_input{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineVertexInputDivisorStateCreateInfoEXT divisor_state{
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT};
    if (!r.divisors.empty()) {
        divisor_state.vertexBindingDivisorCount = std::uint32_t(r.divisors.size());
        divisor_state.pVertexBindingDivisors = r.divisors.data();
        vertex_input.pNext = &divisor_state;
    }
    vertex_input.vertexBindingDescriptionCount = std::uint32_t(r.bindings.size());
    vertex_input.pVertexBindingDescriptions = r.bindings.data();
    vertex_input.vertexAttributeDescriptionCount = std::uint32_t(r.attributes.size());
    vertex_input.pVertexAttributeDescriptions = r.attributes.data();
    VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;
    VkPipelineMultisampleStateCreateInfo multisample = r.multisample;
    VkPipelineRasterizationStateCreateInfo raster = r.raster;
    VkPipelineRasterizationConservativeStateCreateInfoEXT conservative{
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT};
    if (r.conservative) {
        conservative.conservativeRasterizationMode = VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT;
        conservative.extraPrimitiveOverestimationSize = 0.0f;
        conservative.pNext = raster.pNext;
        raster.pNext = &conservative;
    }
    multisample.pSampleMask = &r.sample_mask;
    VkPipelineColorBlendStateCreateInfo blend = r.blend;
    blend.attachmentCount = std::uint32_t(r.blends.size());
    blend.pAttachments = r.blends.data();
    // A mesh pipeline takes neither the topology nor the strides as dynamic state
    // (VUID-VkGraphicsPipelineCreateInfo-pDynamicStates-07065 and -07066).
    static constexpr VkDynamicState mesh_dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                                             VK_DYNAMIC_STATE_STENCIL_REFERENCE,
                                                             VK_DYNAMIC_STATE_BLEND_CONSTANTS};
    std::vector<VkDynamicState> dynamic_list;
    if (r.mesh) {
        dynamic_list.assign(std::begin(mesh_dynamic_states), std::end(mesh_dynamic_states));
    } else {
        dynamic_list.assign(std::begin(dynamic_states), std::end(dynamic_states) - (r.bindings.empty() ? 1 : 0));
    }
    if (r.depth.depthBoundsTestEnable) dynamic_list.push_back(VK_DYNAMIC_STATE_DEPTH_BOUNDS);
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = std::uint32_t(dynamic_list.size());
    dynamic.pDynamicStates = dynamic_list.data();

    auto& vk = device_.context->vk;
    const VkDevice dev = device_.info.device;
    std::vector<VkPipelineShaderStageCreateInfo> stages = r.stages;
    FragmentSpecialization frag_spec;
    std::vector<VkShaderModule> modules;
    const auto destroy_modules = [&] {
        for (VkShaderModule module : modules) vk.vkDestroyShaderModule(dev, module, nullptr);
    };
    const bootytrap::ShaderLibrary* library = device_.library();
    for (std::size_t i = 0; i < stages.size(); ++i) {
        const Recipe::Code& code = r.codes[i];
        std::shared_ptr<const std::vector<std::uint32_t>> loaded;
        const std::vector<std::uint32_t>* words = code.words.get();
        if (!words) {
            if (!library || !code.entry) break;
            loaded = library->spirv_shared(*code.entry);
            words = loaded.get();
        }
        VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module_info.codeSize = words->size() * 4;
        module_info.pCode = words->data();
        VkShaderModule module = VK_NULL_HANDLE;
        if (words->empty() || vk.vkCreateShaderModule(dev, &module_info, nullptr, &module) != VK_SUCCESS) break;
        modules.push_back(module);
        stages[i].module = module;
        if (stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            stages[i].pSpecializationInfo = fragment_specialization(frag_spec, quad_mask, wide_targets_of(colors));
    }
    if (modules.size() != stages.size()) {
        destroy_modules();
        return VK_NULL_HANDLE;
    }
    if (rect) {  // the vertex shader's stage gives way to it and the RECTLIST geometry shader
        std::vector<VkShaderModule> rect_modules;
        std::vector<VkPipelineShaderStageCreateInfo> rect_pair;
        const bool made = rect_stages(rect_modules, rect_pair);
        modules.insert(modules.end(), rect_modules.begin(), rect_modules.end());
        if (!made) {
            destroy_modules();
            return VK_NULL_HANDLE;
        }
        for (auto& stage : stages)
            if (stage.stage == VK_SHADER_STAGE_VERTEX_BIT) stage = rect_pair[0];
        stages.push_back(rect_pair[1]);
    }
    std::size_t spirv_bytes = 0;
    // Over the recipe's own stages: a rect draw added the geometry shader, which has no code entry
    for (std::size_t i = 0; i < std::min(stages.size(), r.codes.size()); ++i)
        spirv_bytes += !r.codes[i].words && r.codes[i].entry ? library->spirv_shared(*r.codes[i].entry)->size() * 4
                                                              : r.codes[i].words ? r.codes[i].words->size() * 4 : 0;

    VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering};
    info.stageCount = std::uint32_t(stages.size());
    info.pStages = stages.data();
    info.pVertexInputState = r.mesh ? nullptr : &vertex_input;  // ignored with a mesh stage; null for clarity
    info.pInputAssemblyState = r.mesh ? nullptr : &r.assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &r.depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = graphics_.layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    {
        const CompileBudget::Hold hold(compile_budget(), spirv_bytes);
        const DeviceState::PipelineCacheRef cache = device_.lease_pipeline_cache();
        // Reported as compile activity: the freeze watch waits for compiles, and graphics pipelines built on the
        // submission path (format_variant) stop the presents meanwhile
        std::string name = "graphics";
        for (const Recipe::Code& code : r.codes)
            if (code.entry) name += " " + code.entry->name;
        const ULONGLONG start = rt::os::tick_ms();
        const std::uint64_t compile_id = bootytrap::stats::compile_started(name.c_str());
        const bool stats = bootytrap::pipeline_stats::want(name, info.flags);
        bootytrap::pso_feedback::Probe probe;
        probe.chain(info);
        if (vk.vkCreateGraphicsPipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) != VK_SUCCESS)
            pipeline = VK_NULL_HANDLE;
        probe.note(bootytrap::pso_feedback::whole);
        if (stats) bootytrap::pipeline_stats::report(dev, pipeline, name);
        bootytrap::stats::compile_finished(compile_id);
        if (const ULONGLONG took = rt::os::tick_ms() - start; took > 2000)
            BT_INFO("d3d12", "%s pipeline compiled in %llu ms\n", name.c_str(), (unsigned long long)took);
    }
    destroy_modules();
    return pipeline;
}

VkPipeline PipelineState::format_variant(const std::vector<VkFormat>& colors, VkFormat depth, VkImageAspectFlags aspects,
                                         bool quad_mask, bool rect) {
    std::array<std::uint32_t, 12> packed{};
    std::size_t n = 0;
    if (colors.size() + 4 <= packed.size()) {
        for (const VkFormat c : colors) packed[n++] = std::uint32_t(c);
        packed[n++] = std::uint32_t(depth);
        packed[n++] = std::uint32_t(aspects);
        packed[n++] = quad_mask;
        packed[n++] = rect;
    }
    static const std::uint64_t optimise_after = sw::get(sw::GPL_OPTIMIZE);
    std::lock_guard lock(variants_mutex_);
    ++draws_;
    if (n && n == last_format_key_size_ && std::equal(packed.begin(), packed.begin() + n, last_format_key_.begin())) {
        if (optimise_after && !last_format_optimised_ && draws_ >= optimise_after &&
            device_.info.graphics_pipeline_library) {
            last_format_optimised_ = true;
            optimise_variant(std::vector<std::uint32_t>(packed.begin(), packed.begin() + n));
        }
        return last_format_pipeline_;
    }
    std::vector<std::uint32_t> key(colors.begin(), colors.end());
    key.push_back(std::uint32_t(depth));
    key.push_back(std::uint32_t(aspects));
    key.push_back(quad_mask);
    key.push_back(rect);
    const auto remember = [&](VkPipeline pipeline) {
        if (n && pipeline) {
            last_format_key_ = packed;
            last_format_key_size_ = n;
            last_format_pipeline_ = pipeline;
            last_format_optimised_ = optimised_keys_.count(key) != 0;
        }
        return pipeline;
    };
    if (const auto it = format_variants_.find(key); it != format_variants_.end()) return remember(it->second);
    if (bootytrap::pso_record::on()) {
        std::string colours;
        for (const VkFormat c : colors) colours += (colours.empty() ? "" : ",") + std::to_string(int(c));
        char line[192];
        std::snprintf(line, sizeof(line), "%p\t%s\t%d\t%u\t%d\t%d",
                      static_cast<void*>(static_cast<ID3D12PipelineState*>(this)),
                      colours.empty() ? "-" : colours.c_str(), int(depth), unsigned(aspects), int(quad_mask), int(rect));
        bootytrap::pso_record::write(bootytrap::pso_record::File::variants, line);
    }
    ZoneScopedN("format variant build");
    VkPipeline pipeline = build_formats(colors, depth, aspects, quad_mask, rect);
    if (!pipeline && rect) pipeline = build_formats(colors, depth, aspects, quad_mask);  // as triangles, noted
    if (!pipeline) log_once("a console pipeline could not be built for the bound formats; colour 0", int(colors.empty() ? 0 : colors[0]));
    format_variants_.emplace(std::move(key), pipeline);
    return remember(pipeline);
}

void PipelineState::optimise_variant(const std::vector<std::uint32_t>& key) {
    if (key.size() < 4 || !optimised_keys_.insert(key).second) return;
    AddRef();  // the PSO lives until the build is in
    post_idle_compile([this, key] {
        std::vector<VkFormat> colors;
        for (auto it = key.begin(); it != key.end() - 4; ++it) colors.push_back(VkFormat(*it));
        const auto depth = VkFormat(key[key.size() - 4]);
        const auto aspects = VkImageAspectFlags(key[key.size() - 3]);
        const bool quad_mask = key[key.size() - 2] != 0, rect = key[key.size() - 1] != 0;
        const ULONGLONG start = rt::os::tick_ms();
        const VkPipeline full = build_formats(colors, depth, aspects, quad_mask, rect, true);
        bool used = false;
        {
            std::lock_guard lock(variants_mutex_);
            const auto it = format_variants_.find(key);
            if (full && it != format_variants_.end() && it->second) {
                if (last_format_pipeline_ == it->second) last_format_pipeline_ = full;
                superseded_.push_back(it->second);
                it->second = full;
                used = true;
            }
        }
        if (full && !used) device_.context->vk.vkDestroyPipeline(device_.info.device, full, nullptr);
        if (used) {
            const auto n = bootytrap::stats::named("gpl.optimised").fetch_add(1, std::memory_order_relaxed) + 1;
            BT_INFO_FIRST(8, "d3d12", "optimised pipeline %llu in place of its fast link (%llu ms)\n",
                          (unsigned long long)n, (unsigned long long)(rt::os::tick_ms() - start));
        }
        Release();
    });
}

VkPipeline PipelineState::variant(std::uint32_t unbound) {
    std::lock_guard lock(variants_mutex_);
    if (const auto it = variants_.find(unbound); it != variants_.end()) return it->second;
    const VkPipeline pipeline = build(unbound);
    if (!pipeline) {
        log_once("a pipeline variant for unbound attachment slots could not be built; slots", int(unbound));
        return VK_NULL_HANDLE;
    }
    variants_.emplace(unbound, pipeline);
    return pipeline;
}
}  // namespace vkd
}  // namespace rt::d3d12
