// Shader helpers: per-bytecode records, module facts, SPIR-V checks, the rect geometry shader, the shader library.
#include <atomic>
#include "d3d12/vk/device.h"
#include "os/process.h"

namespace rt::d3d12 {
namespace vkd {
// A shader whose subgroup size cannot be had runs at the device's: inexact if it crosses the halves of a wave64 (or,
// for a wave32 shader on a 64-wide default, reads lanes that are not its own). Logged once per stage with the first
// shader's name, then again at 10, 100, 1000... of that stage so a whole corpus stays readable.
void report_subgroup_unavailable(const bootytrap::ShaderEntry& entry, const bootytrap::SubgroupRequest& request,
                                 const bootytrap::SubgroupSizeCaps& caps) {
    static std::mutex mutex;
    static std::map<std::string, std::pair<std::set<std::string>, unsigned>> seen;  // stage -> names, next report
    std::lock_guard lock(mutex);
    auto& [names, next_report] = seen[entry.stage];
    if (!names.insert(entry.name).second) return;
    if (names.size() == 1) next_report = 10;
    else if (names.size() != next_report) return;
    else next_report *= 10;
    const bool emulable = entry.stage == "cs" || entry.stage == "ms";
    const std::string so_far =
        names.size() > 1 ? " (shaders of this stage so far: " + std::to_string(names.size()) + ")" : "";
    BT_WARN("d3d12", "%s (%s) is a %u-wide shader but this device cannot require that subgroup size for the "
                 "stage (device sizes %u..%u, default %u, subgroupSizeControl %s); it runs at the device's size and "
                 "is inexact where lanes of the other half matter%s\n",
                 entry.name.c_str(), entry.stage.c_str(), request.wanted, caps.min_size, caps.max_size,
                 caps.default_size, caps.subgroup_size_control ? "on" : "off",
                 so_far.c_str());
    if (emulable && request.wanted == 64)
        BT_INFO("d3d12", "translate wave64 %s shaders with --wave64-emulate for this GPU "
                             "(make_game.py --wave64-emulate auto does)\n", entry.stage.c_str());
    else if (request.wanted == 64)
        BT_INFO("d3d12", "no emulation exists for wave64 %s shaders yet (docs/d3d12_vulkan.md, "
                             "subgroup size)\n", entry.stage.c_str());
}

// The translator's specialization constant that turns a pixel shader's OMSetSampleMaskX mask on (rdna2spirv
// QUAD_MASK_SPEC_ID), set for the draws that carry a mask (GraphicsPipeline::format_variant)
constexpr std::uint32_t kQuadMaskSpecId = 30;
// The first of eight, one per render target (rdna2spirv EXPORT32_SPEC_ID): the console driver picks the smallest
// export type that holds the target's format and patches a pixel shader's half-float pack + compressed export into
// a 32-bit export of the two sources when the format needs more than 16 bits
constexpr std::uint32_t kExport32SpecId = 32;

namespace {
std::atomic<bool> heap_aligned{false};
const VkSpecializationMapEntry kHeapEntry{kHeapAlignedSpecId, 0, sizeof(VkBool32)};
const VkBool32 kHeapValue = VK_TRUE;
const VkSpecializationInfo kHeapInfo{1, &kHeapEntry, sizeof(VkBool32), &kHeapValue};
}  // namespace

void set_heap_aligned(std::uint64_t heap_base) {
    heap_aligned.store((heap_base & 0xFFFF'FFFFull) == 0, std::memory_order_relaxed);
}

const VkSpecializationInfo* heap_specialization() {
    return heap_aligned.load(std::memory_order_relaxed) ? &kHeapInfo : nullptr;
}

const VkSpecializationInfo* fragment_specialization(FragmentSpecialization& s, bool quad_mask,
                                                    std::uint32_t wide_targets) {
    std::uint32_t n = 0;
    const auto add = [&](std::uint32_t id) {
        s.entries[n] = {id, n * std::uint32_t(sizeof(VkBool32)), sizeof(VkBool32)};
        s.values[n++] = VK_TRUE;
    };
    if (heap_aligned.load(std::memory_order_relaxed)) add(kHeapAlignedSpecId);
    if (quad_mask) add(kQuadMaskSpecId);
    for (std::uint32_t rt = 0; rt < 8; ++rt)
        if (wide_targets >> rt & 1) add(kExport32SpecId + rt);
    if (!n) return nullptr;
    s.info = {n, s.entries, n * sizeof(VkBool32), s.values};
    return &s.info;
}

bool wide_export_format(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32B32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT: return true;
    default: return DeviceState::numeric_class(format) != 0;
    }
}

// Whether a module writes memory other invocations can see (pixel_side_effects): OpImageWrite, any atomic, or an
// OpStore through a pointer whose storage class is not Output, Function or Private (or is unknown).
bool spirv_side_effects(const std::vector<std::uint32_t>& words) {
    std::unordered_map<std::uint32_t, std::uint32_t> pointer_class, type_of;
    for (std::size_t i = 5; i < words.size();) {
        const std::uint32_t op = words[i] & 0xffffu, n = words[i] >> 16;
        if (!n || i + n > words.size()) return true;
        const std::uint32_t* w = &words[i];
        if (op == 32 && n > 2) pointer_class[w[1]] = w[2];  // OpTypePointer
        // Instructions with a result type and id whose result can be a pointer
        if ((op == 59 || op == 61 || op == 65 || op == 66 || op == 67 || op == 70 || op == 83 || op == 120 ||
             op == 124 || op == 169 || op == 245) && n > 2)
            type_of[w[2]] = w[1];
        if (op == 99) return true;                                   // OpImageWrite
        if ((op >= 227 && op <= 242) || op == 5250 || op == 5251) return true;  // atomics
        if (op == 62 && n > 1) {                                     // OpStore pointer value
            const auto type = type_of.find(w[1]);
            const auto cls = type == type_of.end() ? pointer_class.end() : pointer_class.find(type->second);
            if (cls == pointer_class.end()) return true;
            if (cls->second != 3 && cls->second != 7 && cls->second != 6) return true;  // Output, Function, Private
        }
        i += n;
    }
    return false;
}

// A geometry shader that completes the console's RECTLIST rectangles behind the vertex shader `vs` (the
// translator's: Position and vec4 outputs at locations): per triangle, the corner R whose x it shares with one
// corner and whose y with the other is the right angle (the GPU completes a rectangle that way, whatever the order),
// and the strip R, P, Q, V with V = P + Q - R for every output; a component equal in all three corners is copied
// bit for bit (flat integers the pixel shader reads). False, with `why`, for an interface it does not take.
bool rect_geometry_shader(const std::vector<std::uint32_t>& vs, std::vector<std::uint32_t>& out, std::string& why) {
    if (vs.size() < 5 || vs[0] != 0x07230203u) {
        why = "the vertex shader is not SPIR-V";
        return false;
    }
    std::unordered_map<std::uint32_t, std::uint32_t> locations, builtins, pointees, var_types;
    std::unordered_map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> vectors;
    std::unordered_set<std::uint32_t> floats, other_decorated;
    std::vector<std::uint32_t> outputs;
    for (std::size_t i = 5; i < vs.size();) {
        const std::uint32_t op = vs[i] & 0xffffu, n = vs[i] >> 16;
        if (!n || i + n > vs.size()) {
            why = "the vertex shader's module does not parse";
            return false;
        }
        const std::uint32_t* w = &vs[i];
        switch (op) {
        case 71:  // OpDecorate
            if (n > 3 && w[2] == 30) locations[w[1]] = w[3];
            else if (n > 3 && w[2] == 11) builtins[w[1]] = w[3];
            else if (w[2] == 31 || w[2] == 2 || w[2] == 3) other_decorated.insert(w[1]);  // Component, Block
            break;
        case 22: if (n > 2 && w[2] == 32) floats.insert(w[1]); break;     // OpTypeFloat
        case 23: if (n > 3) vectors[w[1]] = {w[2], w[3]}; break;          // OpTypeVector
        case 32: if (n > 3 && w[2] == 3) pointees[w[1]] = w[3]; break;    // OpTypePointer Output
        case 59:                                                           // OpVariable
            if (n > 3 && w[3] == 3) {
                outputs.push_back(w[2]);
                var_types[w[2]] = w[1];
            }
            break;
        default: break;
        }
        i += n;
    }
    std::vector<std::uint32_t> slots;  // UINT32_MAX for Position, else the location
    for (const std::uint32_t id : outputs) {
        const auto type = pointees.find(var_types[id]);
        const auto vec = type == pointees.end() ? vectors.end() : vectors.find(type->second);
        if (vec == vectors.end() || !floats.count(vec->second.first) || vec->second.second != 4 ||
            other_decorated.count(id)) {
            why = "a vertex shader output that is not a plain vec4";
            return false;
        }
        if (const auto b = builtins.find(id); b != builtins.end()) {
            if (b->second != 0) {
                why = "a vertex shader built-in output other than Position, " + std::to_string(b->second);
                return false;
            }
            slots.push_back(UINT32_MAX);
        } else if (const auto l = locations.find(id); l != locations.end()) {
            slots.push_back(l->second);
        } else {
            why = "a vertex shader output without a location";
            return false;
        }
    }
    const auto position = std::find(slots.begin(), slots.end(), UINT32_MAX);
    if (position == slots.end()) {
        why = "a vertex shader without a Position output";
        return false;
    }
    std::rotate(slots.begin(), position, position + 1);  // Position first

    std::uint32_t bound = 1;
    const auto id = [&] { return bound++; };
    const std::uint32_t t_void = id(), t_fn = id(), t_f32 = id(), t_v4f = id(), t_bool = id(), t_v4b = id(),
                        t_u32 = id(), t_v4u = id(), c0 = id(), c1 = id(), c2 = id(), c3 = id(), t_arr = id(),
                        p_in_arr = id(), p_in_v4 = id(), p_out_v4 = id(), f_main = id(), l_main = id();
    std::vector<std::uint32_t> in_vars, out_vars;
    for (std::size_t s = 0; s < slots.size(); ++s) {
        in_vars.push_back(id());
        out_vars.push_back(id());
    }
    std::vector<std::uint32_t> head, body;
    const auto put = [](std::vector<std::uint32_t>& v, std::uint32_t op, std::initializer_list<std::uint32_t> a) {
        v.push_back(std::uint32_t(a.size() + 1) << 16 | op);
        v.insert(v.end(), a);
    };
    put(head, 17, {2});     // OpCapability Geometry
    put(head, 14, {0, 1});  // OpMemoryModel Logical GLSL450
    {
        std::vector<std::uint32_t> entry{3, f_main, 0x6e69616du, 0};  // Geometry, "main"
        entry.insert(entry.end(), in_vars.begin(), in_vars.end());
        entry.insert(entry.end(), out_vars.begin(), out_vars.end());
        head.push_back(std::uint32_t(entry.size() + 1) << 16 | 15);
        head.insert(head.end(), entry.begin(), entry.end());
    }
    put(head, 16, {f_main, 22});     // Triangles
    put(head, 16, {f_main, 29});     // OutputTriangleStrip
    put(head, 16, {f_main, 26, 4});  // OutputVertices 4
    put(head, 16, {f_main, 0, 1});   // Invocations 1
    for (std::size_t s = 0; s < slots.size(); ++s)
        for (const std::uint32_t var : {in_vars[s], out_vars[s]}) {
            if (slots[s] == UINT32_MAX) put(head, 71, {var, 11, 0});  // BuiltIn Position
            else put(head, 71, {var, 30, slots[s]});                  // Location
        }
    put(head, 19, {t_void});
    put(head, 33, {t_fn, t_void});
    put(head, 22, {t_f32, 32});
    put(head, 23, {t_v4f, t_f32, 4});
    put(head, 20, {t_bool});
    put(head, 23, {t_v4b, t_bool, 4});
    put(head, 21, {t_u32, 32, 0});
    put(head, 23, {t_v4u, t_u32, 4});
    put(head, 43, {t_u32, c0, 0});
    put(head, 43, {t_u32, c1, 1});
    put(head, 43, {t_u32, c2, 2});
    put(head, 43, {t_u32, c3, 3});
    put(head, 28, {t_arr, t_v4f, c3});
    put(head, 32, {p_in_arr, 1, t_arr});
    put(head, 32, {p_in_v4, 1, t_v4f});
    put(head, 32, {p_out_v4, 3, t_v4f});
    for (std::size_t s = 0; s < slots.size(); ++s) {
        put(head, 59, {p_in_arr, in_vars[s], 1});
        put(head, 59, {p_out_v4, out_vars[s], 3});
    }

    put(body, 54, {t_void, f_main, 0, t_fn});
    put(body, 248, {l_main});
    std::vector<std::array<std::uint32_t, 3>> a(slots.size());
    const std::uint32_t corner[3] = {c0, c1, c2};
    for (std::size_t s = 0; s < slots.size(); ++s)
        for (int i = 0; i < 3; ++i) {
            const std::uint32_t ptr = id();
            put(body, 65, {p_in_v4, ptr, in_vars[s], corner[i]});
            a[s][i] = id();
            put(body, 61, {t_v4f, a[s][i], ptr});
        }
    const auto op2 = [&](std::uint32_t op, std::uint32_t type, std::uint32_t x, std::uint32_t y) {
        const std::uint32_t r = id();
        put(body, op, {type, r, x, y});
        return r;
    };
    std::uint32_t x[3], y[3];
    for (int i = 0; i < 3; ++i) {
        x[i] = id();
        put(body, 81, {t_f32, x[i], a[0][i], 0});
        y[i] = id();
        put(body, 81, {t_f32, y[i], a[0][i], 1});
    }
    // corner k is the right angle when it shares x with one other corner and y with the remaining one
    std::uint32_t right[3];
    for (int k = 0; k < 3; ++k) {
        const int p = (k + 1) % 3, q = (k + 2) % 3;
        const std::uint32_t one = op2(167, t_bool, op2(180, t_bool, x[k], x[p]), op2(180, t_bool, y[k], y[q]));
        const std::uint32_t two = op2(167, t_bool, op2(180, t_bool, x[k], x[q]), op2(180, t_bool, y[k], y[p]));
        right[k] = op2(166, t_bool, one, two);
    }
    const std::uint32_t other = op2(166, t_bool, right[1], right[2]);
    const std::uint32_t none = id();
    put(body, 168, {t_bool, none, other});
    const std::uint32_t is0 = op2(166, t_bool, right[0], none);  // no right angle: corner 0
    const std::uint32_t not0 = id();
    put(body, 168, {t_bool, not0, is0});
    const std::uint32_t is1 = op2(167, t_bool, not0, right[1]);
    const auto splat = [&](std::uint32_t b) {
        const std::uint32_t r = id();
        put(body, 80, {t_v4b, r, b, b, b, b});
        return r;
    };
    const std::uint32_t pick0 = splat(is0), pick1 = splat(is1);
    const auto select = [&](std::uint32_t cond, std::uint32_t t, std::uint32_t f) {
        const std::uint32_t r = id();
        put(body, 169, {t_v4f, r, cond, t, f});
        return r;
    };
    const auto bits = [&](std::uint32_t v) {
        const std::uint32_t r = id();
        put(body, 124, {t_v4u, r, v});
        return r;
    };
    std::vector<std::array<std::uint32_t, 4>> v(slots.size());  // R, P, Q, V
    for (std::size_t s = 0; s < slots.size(); ++s) {
        const auto& c = a[s];
        const std::uint32_t r = select(pick0, c[0], select(pick1, c[1], c[2]));
        const std::uint32_t p = select(pick0, c[1], select(pick1, c[2], c[0]));
        const std::uint32_t q = select(pick0, c[2], select(pick1, c[0], c[1]));
        const std::uint32_t sum = op2(131, t_v4f, op2(129, t_v4f, p, q), r);
        const std::uint32_t rb = bits(r);
        const std::uint32_t same = op2(167, t_v4b, op2(170, t_v4b, rb, bits(p)), op2(170, t_v4b, rb, bits(q)));
        v[s] = {r, p, q, select(same, r, sum)};
    }
    for (int vertex = 0; vertex < 4; ++vertex) {
        for (std::size_t s = 0; s < slots.size(); ++s) put(body, 62, {out_vars[s], v[s][vertex]});
        put(body, 218, {});  // OpEmitVertex
    }
    put(body, 219, {});  // OpEndPrimitive
    put(body, 253, {});  // OpReturn
    put(body, 56, {});   // OpFunctionEnd

    out = {0x07230203u, 0x00010000u, 0, bound, 0};
    out.insert(out.end(), head.begin(), head.end());
    out.insert(out.end(), body.begin(), body.end());
    return true;
}

// The VkImage a texture description becomes, with its mip count already resolved (MipLevels != 0). Shared by
// texture creation and GetResourceAllocationInfo, so the sizes reported are the sizes later allocated.
// Keeps the optional VkImageFormatListCreateInfo alongside VkImageCreateInfo so info.pNext stays valid.
// attachment_usable: the GPU can render to `format`. A UAV texture then also gets COLOR_ATTACHMENT usage, because
// The program kind a DXBC container's DXIL part declares (its second u16: 13 mesh, 14 amplification, 5 compute,
// ...), or -1 when it has none.
int dxil_program_kind(const D3D12_SHADER_BYTECODE& code) {
    const auto* bytes = static_cast<const std::uint8_t*>(code.pShaderBytecode);
    const std::size_t size = code.BytecodeLength;
    if (!bytes || size < 32 || std::memcmp(bytes, "DXBC", 4) != 0) return -1;
    std::uint32_t count = 0;
    std::memcpy(&count, bytes + 28, 4);
    for (std::uint32_t i = 0; i < count && 32 + 4 * std::size_t(i) + 4 <= size; ++i) {
        std::uint32_t off = 0;
        std::memcpy(&off, bytes + 32 + 4 * i, 4);
        if (std::size_t(off) + 12 > size) return -1;
        if (std::memcmp(bytes + off, "DXIL", 4) == 0) {
            std::uint16_t kind = 0;
            std::memcpy(&kind, bytes + off + 10, 2);
            return kind;
        }
    }
    return -1;
}

struct BytesKey {
    std::uint64_t a, b;
    std::size_t size;
    bool operator==(const BytesKey&) const = default;
};
struct BytesKeyHash {
    std::size_t operator()(const BytesKey& k) const { return std::size_t(k.a ^ (k.b * 0x9E3779B97F4A7C15ull)); }
};

// Two independent 64-bit multiply-mix lanes over the bytes: a 128-bit identity, several GB/s.
BytesKey bytes_key(const std::uint8_t* p, std::size_t n) {
    std::uint64_t a = 0x9E3779B97F4A7C15ull ^ n, b = 0xC2B2AE3D27D4EB4Full + n;
    const auto mix = [&](std::uint64_t w) {
        a = (a ^ w) * 0xff51afd7ed558ccdull;
        a ^= a >> 29;
        b = (b + w) * 0xc4ceb9fe1a85ec53ull;
        b ^= b >> 31;
    };
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        std::uint64_t w;
        std::memcpy(&w, p + i, 8);
        mix(w);
    }
    if (i < n) {
        std::uint64_t w = 0;
        std::memcpy(&w, p + i, n - i);
        mix(w ^ 0x8000000000000000ull);
    }
    a ^= a >> 33;
    a *= 0xff51afd7ed558ccdull;
    b ^= b >> 33;
    b *= 0xc4ceb9fe1a85ec53ull;
    return {a ^ (a >> 33), b ^ (b >> 33), n};
}

std::shared_mutex g_shader_info_mutex;
std::atomic<std::uint64_t> g_shader_info_lookups{0}, g_shader_info_made{0};
std::unordered_map<BytesKey, std::unique_ptr<ShaderInfo>, BytesKeyHash> g_shader_info;

// The record for `code`, made on first sight; null for empty bytecode. Kept for the life of the process.
const ShaderInfo* shader_info(const D3D12_SHADER_BYTECODE& code) {
    const auto* bytes = static_cast<const std::uint8_t*>(code.pShaderBytecode);
    if (!bytes || !code.BytecodeLength) return nullptr;
    const BytesKey key = bytes_key(bytes, code.BytecodeLength);
    g_shader_info_lookups.fetch_add(1, std::memory_order_relaxed);
    {
        std::shared_lock lock(g_shader_info_mutex);
        if (const auto it = g_shader_info.find(key); it != g_shader_info.end()) return it->second.get();
    }
    auto info = std::make_unique<ShaderInfo>();
    const std::span<const std::uint8_t> original(bytes, code.BytecodeLength);
    const std::vector<std::uint8_t> unpacked = bootytrap::sgd5_container(original);
    const std::span<const std::uint8_t> c = unpacked.empty() ? original : std::span<const std::uint8_t>(unpacked);
    info->container_size = c.size();
    if (c.size() >= 20 && std::memcmp(c.data(), "DXBC", 4) == 0 &&
        std::any_of(c.data() + 4, c.data() + 20, [](std::uint8_t v) { return v != 0; })) {
        info->keyed_by_checksum = true;
        std::memcpy(info->checksum.data(), c.data() + 4, 16);
    } else {
        std::uint64_t h = 0xcbf29ce484222325ull;
        for (const std::uint8_t v : c) h = (h ^ v) * 0x100000001b3ull;
        info->fnv = h;
    }
    info->program_kind = dxil_program_kind(D3D12_SHADER_BYTECODE{c.data(), c.size()});
    const std::vector<std::uint8_t> fssm = bootytrap::fssm_program(c);
    if (!fssm.empty()) info->fssm_sha256 = bootytrap::sha256_hex(fssm);
    g_shader_info_made.fetch_add(1, std::memory_order_relaxed);
    std::unique_lock lock(g_shader_info_mutex);
    const auto [it, fresh] = g_shader_info.emplace(key, std::move(info));
    return it->second.get();
}

// The FSSM program of a shader whose record says it has one (inflated again, once, when a pipeline copies it).
std::shared_ptr<const std::vector<std::uint8_t>> shader_fssm(const ShaderInfo& info, const D3D12_SHADER_BYTECODE& code) {
    std::lock_guard lock(info.fssm_mutex);
    if (!info.fssm) {
        const std::span<const std::uint8_t> original(static_cast<const std::uint8_t*>(code.pShaderBytecode),
                                                     code.BytecodeLength);
        const std::vector<std::uint8_t> unpacked = bootytrap::sgd5_container(original);
        info.fssm = std::make_shared<const std::vector<std::uint8_t>>(
            bootytrap::fssm_program(unpacked.empty() ? original : std::span<const std::uint8_t>(unpacked)));
    }
    return info.fssm;
}

// The pipeline layouts: one per (device, push-constant stages, set 0 or none, push-constant bytes), shared by every
// pipeline and kept for the device's life. They were made and destroyed per pipeline (~70,000 at boot) for a handful of
// distinct layouts.
VkPipelineLayout shared_pipeline_layout(VkDevice device, PFN_vkCreatePipelineLayout create, VkShaderStageFlags push_stages,
                                        VkDescriptorSetLayout set0,
                                        std::uint32_t push_bytes) {
    static std::mutex mutex;
    static std::map<std::tuple<VkDevice, VkShaderStageFlags, VkDescriptorSetLayout, std::uint32_t>, VkPipelineLayout>
        layouts;
    std::lock_guard lock(mutex);
    const auto key = std::make_tuple(device, push_stages, set0, push_bytes);
    if (const auto it = layouts.find(key); it != layouts.end()) return it->second;
    const VkPushConstantRange push{push_stages, 0, push_bytes};
    VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &push;
    if (set0) {
        info.setLayoutCount = 1;
        info.pSetLayouts = &set0;
    }
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (create(device, &info, nullptr, &layout) != VK_SUCCESS) return VK_NULL_HANDLE;
    layouts.emplace(key, layout);
    return layout;
}

std::mutex g_module_facts_mutex;
std::unordered_map<const bootytrap::ShaderEntry*, ModuleFacts> g_module_facts;

ModuleFacts module_facts(const bootytrap::ShaderLibrary& library, const bootytrap::ShaderEntry& entry) {
    {
        std::lock_guard lock(g_module_facts_mutex);
        if (const auto it = g_module_facts.find(&entry); it != g_module_facts.end()) return it->second;
    }
    // Kept across runs by the library (module_bits), so a boot reads no module only to check it.
    enum : std::uint32_t { kKnown = 1u << 8, kLoaded = 1u << 9, kValid = 1u << 10, kFully = 1u << 11,
                           kPostDepth = 1u << 12, kWritable = 1u << 13 };
    ModuleFacts facts;
    if (const auto bits = library.module_bits(entry); bits && (*bits & kKnown)) {
        facts.loaded = *bits & kLoaded;
        facts.inner.valid = *bits & kValid;
        facts.inner.fully_covered = *bits & kFully;
        facts.inner.post_depth = *bits & kPostDepth;
        facts.writable_storage = *bits & kWritable;
    } else {
        const auto words = library.spirv_shared(entry);
        if (!words->empty()) {
            facts.loaded = true;
            facts.inner = bootytrap::conservative_raster::inner_coverage_requirements(*words);
            facts.writable_storage = bootytrap::spirv_declares_writable_storage(*words);
        }
        // A module that did not load is asked again next run (it may be translated by then).
        if (facts.loaded)
            library.add_module_bits(entry, kKnown | kLoaded | (facts.inner.valid ? kValid : 0) |
                                               (facts.inner.fully_covered ? kFully : 0) |
                                               (facts.inner.post_depth ? kPostDepth : 0) |
                                               (facts.writable_storage ? kWritable : 0));
    }
    std::lock_guard lock(g_module_facts_mutex);
    g_module_facts.emplace(&entry, facts);
    return facts;
}

// BOOTYTRAP_SHADERS, else the folder shader_path.txt beside the executable names (the launcher writes an absolute Unix
// path there; under Wine it is turned into the prefix's DOS path).
std::filesystem::path configured_shader_directory() {
    if (const auto dir = sw::path(sw::SHADERS)) return *dir;
    const std::filesystem::path exe = rt::os::executable_path();
    if (exe.empty()) return {};
    std::ifstream file(exe.parent_path() / "shader_path.txt", std::ios::binary);
    if (!file) return {};
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (text.empty() || text.find('\0') != std::string::npos) return {};
#if defined(_WIN32)
    if (text.front() == '/') {
        using WineDosPath = wchar_t* (CDECL*)(const char*);
        const auto to_dos = std::bit_cast<WineDosPath>(
            ::GetProcAddress(::GetModuleHandleW(L"kernel32.dll"), "wine_get_dos_file_name"));
        if (!to_dos) return {};
        const auto release = [](wchar_t* path) { ::HeapFree(::GetProcessHeap(), 0, path); };
        const std::unique_ptr<wchar_t, decltype(release)> path(to_dos(text.c_str()), release);
        if (path) return std::filesystem::path(path.get());
        return {};
    }
#endif
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

const bootytrap::ShaderLibrary* DeviceState::library() {
    std::lock_guard lock(library_mutex);
    if (!library_tried) {
        library_tried = true;
        std::filesystem::path dir;
        try {
            dir = info.shader_dir.empty() ? configured_shader_directory() : std::filesystem::path(info.shader_dir);
        } catch (const std::filesystem::filesystem_error& e) {
            BT_INFO("d3d12", "invalid translated shader path: %s\n", e.what());
            return nullptr;
        }
        std::string error;
        if (dir.empty())
            BT_INFO("d3d12", "no translated shaders: set BOOTYTRAP_SHADERS to <work>/shaders/spirv\n");
        else if (!shader_library.load(dir, &error))
            BT_INFO("d3d12", "%s\n", error.c_str());
        else {
            const auto path = dir.u8string();
            BT_INFO("d3d12", "%zu translated shaders from %s\n",
                         shader_library.size(), reinterpret_cast<const char*>(path.c_str()));
        }
    }
    return shader_library.loaded() ? &shader_library : nullptr;
}

// Patched SPIR-V (the D24 depth patch, the f16 VS/PS link, built-in stages), one copy per distinct module: pipeline
// recipes keep their stages' code to build format variants later, and the title describes ~25,000 pipelines of about
// 1 MiB of SPIR-V each, mostly the same few patched shaders. A private copy per recipe grew the process by gigabytes
// over a boot (run mem3: anonymous memory past 14 GiB at 85 s). Entries go when the last recipe holding them does.
std::shared_ptr<const std::vector<std::uint32_t>> intern_spirv(std::vector<std::uint32_t>&& words) {
    static std::mutex mutex;
    static std::unordered_multimap<std::uint64_t, std::weak_ptr<const std::vector<std::uint32_t>>> table;
    static std::uint64_t since_prune = 0;
    std::uint64_t hash = 1469598103934665603ull;
    for (const std::uint32_t w : words) hash = (hash ^ w) * 1099511628211ull;
    std::lock_guard lock(mutex);
    auto [first, last] = table.equal_range(hash);
    for (auto it = first; it != last; ++it)
        if (auto have = it->second.lock(); have && *have == words) return have;
    auto made = std::make_shared<const std::vector<std::uint32_t>>(std::move(words));
    table.emplace(hash, made);
    if (++since_prune >= 4096) {
        since_prune = 0;
        std::erase_if(table, [](const auto& e) { return e.second.expired(); });
    }
    return made;
}
}  // namespace vkd
}  // namespace rt::d3d12
