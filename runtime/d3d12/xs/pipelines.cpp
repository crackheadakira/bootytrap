// Console pipelines: graphics pipelines from console descriptions, derived pipelines, native compute code.
#include <mutex>
#include <set>
#include "core/log.h"
#include "diag/pso_record.h"
#include "os/vm.h"
#include "d3d12/xs/proxy.h"
#include "os/text.h"
#include "os/file.h"

namespace rt::d3d12_xs {
namespace xsd {
// The Xbox slot 67 creates a compute pipeline from native GPU code: (desc, riid, out), named
// DeserializeComputePipelineStateX in amd_fidelityfx_upscaler_xbox.dll's messages (call at RVA 0x56d9). The desc
// passes the root signature at +0x00, followed by pointer/size pairs for the shader's FSPX entries (docs/fspx.md):
// kind 0 (dispatch state) at +0x08/+0x10, kind 1 at +0x18/+0x20, kind 6 (the RDNA2 program) at +0x28/+0x30, and
// kind 7 (records) at +0x38/+0x40. Translates the console description to a standard D3D12_COMPUTE_PIPELINE_STATE_DESC
// with CS bytecode pointing at kind 6 and routes it to CreateComputePipelineState on the PC device (slot 11), which
// on the Vulkan device resolves through the translator. The PC slot 67 is CreateProtectedResourceSession1.
// DEBUG, uncommitted: with BOOTYTRAP_FSPX_DUMP, the title's whole native compute program store, once: the
// std::unordered_map whose pointer is at 0x1475ddb90 (made by FUN_140938790, read by FUN_142480050), list sentinel at
// +0x128 and size at +0x130, each node {next, prev, key, description at +0x18}. Every program is written as
// <dir>\store\<sha256>.fspx, and <dir>\store.tsv lists key, payload name and the parts' sizes: what a static extractor
// of shaders.rpf must reproduce.
// A console resource's flags as PC D3D12 flags: the PC bits only (the console's above 0x400 are not PC flags), and
// without ALLOW_UNORDERED_ACCESS on a depth-stencil resource. The console allows both on one texture (a 768x768x6 D16
// shadow cube at boot); PC D3D12 refuses the pair and a Vulkan depth image cannot be a storage image, so the depth use
// is kept and a UAV of it, if the title makes one, is what fails.
D3D12_RESOURCE_FLAGS pc_resource_flags(std::uint32_t xbox_flags) {
    std::uint32_t flags = xbox_flags & 0x7ffu;
    if ((flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) && (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
        flags &= ~std::uint32_t(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        BT_DEBUG_FIRST(1, "d3d12_xs", "a depth-stencil resource that also allows UAVs is made without UAV use\n");
    }
    return static_cast<D3D12_RESOURCE_FLAGS>(flags);
}

void dump_native_store(const std::wstring& dir) {
    struct Desc {
        void* root_signature;
        const void* part[8];  // kind0, size, kind1, size, kind6, size, kind7, size
    };
    const auto store = *reinterpret_cast<const std::uint8_t* const*>(0x1475ddb90ull);
    if (!store) {
        BT_DEBUG("native store", "not created yet\n");
        return;
    }
    const auto head = *reinterpret_cast<const std::uint8_t* const*>(store + 0x128);
    const auto count = *reinterpret_cast<const std::uint64_t*>(store + 0x130);
    BT_DEBUG("native store", "at %p: %llu programs", static_cast<const void*>(store),
                 static_cast<unsigned long long>(count));
    if (!head || count > 1000000) return;
    rt::os::make_dir(dir + wchar_t(bootytrap::log::kSeparator) + L"store");
    std::FILE* tsv = rt::os::open_file(dir + wchar_t(bootytrap::log::kSeparator) + L"store.tsv", "w");
    std::uint64_t written = 0, refused = 0;
    const std::uint8_t* node = *reinterpret_cast<const std::uint8_t* const*>(head);
    for (std::uint64_t i = 0; node && node != head && i < count + 1; ++i) {
        const std::uint64_t key = *reinterpret_cast<const std::uint64_t*>(node + 0x10);
        const auto* d = reinterpret_cast<const Desc*>(node + 0x18);
        const auto size = [&](int k) { return reinterpret_cast<std::uint64_t>(d->part[2 * k + 1]); };
        const bootytrap::FspxPart parts[] = {{0, d->part[0], size(0)}, {1, d->part[2], size(1)},
                                           {6, d->part[4], size(2)}, {7, d->part[6], size(3)}};
        const std::vector<std::uint8_t> payload = bootytrap::fspx_payload_from_parts(parts);
        if (payload.empty()) {
            ++refused;
        } else {
            const std::string name = bootytrap::sha256_hex(payload);
            const wchar_t sep = wchar_t(bootytrap::log::kSeparator);
            const std::wstring path = dir + sep + L"store" + sep + std::wstring(name.begin(), name.end()) + L".fspx";
            if (std::FILE* f = rt::os::open_file(path, "wb")) {
                std::fwrite(payload.data(), 1, payload.size(), f);
                std::fclose(f);
                ++written;
            }
            if (tsv)
                std::fprintf(tsv, "%016llx\t%s\t%llu\t%llu\t%llu\t%llu\n", static_cast<unsigned long long>(key),
                             name.c_str(), static_cast<unsigned long long>(size(0)),
                             static_cast<unsigned long long>(size(1)), static_cast<unsigned long long>(size(2)),
                             static_cast<unsigned long long>(size(3)));
        }
        node = *reinterpret_cast<const std::uint8_t* const*>(node);
    }
    if (tsv) std::fclose(tsv);
    BT_INFO("native store", "%llu programs written to store\\, %llu refused\n",
                 static_cast<unsigned long long>(written), static_cast<unsigned long long>(refused));
}

HRESULT proxy_create_compute_pipeline_from_native_code(DeviceProxy* self, const void* desc,
                                                       const IID* riid, void** out) {
    note_slot(67);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!desc) return E_INVALIDARG;
    if (!riid) return E_POINTER;

    // FSPX description layout (docs/fspx.md §How the DLL reads it):
    struct XboxNativeComputePipelineStateDesc {
        ID3D12RootSignature* root_signature;  // +0x00
        const void* kind0;                    // +0x08: dispatch state
        std::uint64_t kind0_size;             // +0x10: 28 bytes
        const void* kind1;                    // +0x18: unknown
        std::uint64_t kind1_size;             // +0x20: 20 bytes
        const void* kind6;                    // +0x28: RDNA2 program code
        std::uint64_t kind6_size;             // +0x30: program size in bytes
        const void* kind7;                    // +0x38: resource/hash records
        std::uint64_t kind7_size;             // +0x40: records size in bytes
    };
    const auto* xbox_desc = static_cast<const XboxNativeComputePipelineStateDesc*>(desc);

    D3D12_COMPUTE_PIPELINE_STATE_DESC pc_desc{};
    pc_desc.pRootSignature = xbox_desc->root_signature;
    pc_desc.CS.pShaderBytecode = xbox_desc->kind6;
    pc_desc.CS.BytecodeLength = static_cast<SIZE_T>(xbox_desc->kind6_size);
    // With kind 0 (the DLL always passes it: its reader refuses a payload without one), the four pairs go on as one
    // FSPX payload, so the device matches the program by its kind-6 and kind-0 keys (docs/fspx.md, "Build and run-time
    // lookup"): two programs with the same code and different dispatch state stay apart. Every pair is checked before
    // it is read (bootytrap::fspx_payload_from_parts); an inconsistent one refuses the call. Without kind 0 the kind-6
    // bytes go on alone, as before.
    std::vector<std::uint8_t> payload;
    if (xbox_desc->kind0 || xbox_desc->kind0_size) {
        const bootytrap::FspxPart parts[] = {{0, xbox_desc->kind0, xbox_desc->kind0_size},
                                           {1, xbox_desc->kind1, xbox_desc->kind1_size},
                                           {6, xbox_desc->kind6, xbox_desc->kind6_size},
                                           {7, xbox_desc->kind7, xbox_desc->kind7_size}};
        payload = bootytrap::fspx_payload_from_parts(parts);
        if (payload.empty()) {
            BT_INFO_FIRST(1, "d3d12_xs", "slot 67 refused: a pointer/size pair is inconsistent or too large "
                         "(kind0 %llu B, kind1 %llu B, kind6 %llu B, kind7 %llu B)\n",
                         static_cast<unsigned long long>(xbox_desc->kind0_size),
                         static_cast<unsigned long long>(xbox_desc->kind1_size),
                         static_cast<unsigned long long>(xbox_desc->kind6_size),
                         static_cast<unsigned long long>(xbox_desc->kind7_size));
            return E_INVALIDARG;
        }
        pc_desc.CS.pShaderBytecode = payload.data();
        pc_desc.CS.BytecodeLength = payload.size();
        // BOOTYTRAP_FSPX_DUMP=<dir>: each distinct payload as <dir>/<sha256>.fspx, for tools/fspx_unpack.py: the title
        // passes native programs from its data files here, which the build's corpus does not see.
        static const std::wstring dump_dir = std::filesystem::path(sw::get(sw::FSPX_DUMP)).wstring();
        if (!dump_dir.empty()) {
            static std::once_flag store_once;
            std::call_once(store_once, [] { dump_native_store(dump_dir); });
            static std::mutex dumped_mutex;
            static std::set<std::string> dumped;
            const std::string name = bootytrap::sha256_hex(payload);
            bool fresh = false;
            {
                std::lock_guard lock(dumped_mutex);
                fresh = dumped.insert(name).second;
            }
            if (fresh) {
                const std::wstring path =
                    dump_dir + wchar_t(bootytrap::log::kSeparator) + std::wstring(name.begin(), name.end()) + L".fspx";
                if (std::FILE* f = rt::os::open_file(path, "wb")) {
                    std::fwrite(payload.data(), 1, payload.size(), f);
                    std::fclose(f);
                }
            }
            if (fresh) {
                // Where the program's code was loaded from: the request whose destination holds it, and for a request
                // that copied from memory, the one that filled that memory.
                static std::mutex sources_mutex;
                std::lock_guard lock(sources_mutex);
                static std::FILE* sources =
                    rt::os::open_file(dump_dir + wchar_t(bootytrap::log::kSeparator) + L"sources.tsv", "w");
                if (sources) {
                    const auto code = reinterpret_cast<std::uintptr_t>(xbox_desc->kind6);
                    bootytrap::dstorage_trace::Record hit, from;
                    const auto narrow = [](const rt::os::wstring& w) {
                        char text[520];
                        rt::os::utf8_into(w.c_str(), text, sizeof(text));
                        return std::string(text);
                    };
                    if (bootytrap::dstorage_trace::find(code, hit)) {
                        std::string origin = "-";
                        if (hit.source && bootytrap::dstorage_trace::find(hit.source, from))
                            origin = narrow(from.file) + "@0x" + std::to_string(from.offset) + "+" +
                                     std::to_string(hit.source - from.dest) + " opt 0x" + std::to_string(from.options);
                        std::fprintf(sources, "%s\t%s\t%llu\t%u\t%llu\t0x%llx\t%llu\t%s\n", name.c_str(),
                                     hit.file.empty() ? "memory" : narrow(hit.file).c_str(),
                                     static_cast<unsigned long long>(hit.offset), hit.source_size,
                                     static_cast<unsigned long long>(hit.dest_end - hit.dest),
                                     static_cast<unsigned long long>(hit.options),
                                     static_cast<unsigned long long>(code - hit.dest), origin.c_str());
                    } else {
                        std::fprintf(sources, "%s\tnot-from-dstorage\t0x%llx\n", name.c_str(),
                                     static_cast<unsigned long long>(code));
                    }
                    // The other parts: kind 0 (dispatch state), 1 and 7, each as file@offset+within, size.
                    const std::pair<int, std::pair<const void*, std::uint64_t>> others[] = {
                        {0, {xbox_desc->kind0, xbox_desc->kind0_size}},
                        {1, {xbox_desc->kind1, xbox_desc->kind1_size}},
                        {7, {xbox_desc->kind7, xbox_desc->kind7_size}}};
                    for (const auto& [kind, part] : others) {
                        const auto at = reinterpret_cast<std::uintptr_t>(part.first);
                        bootytrap::dstorage_trace::Record r;
                        if (at && bootytrap::dstorage_trace::find(at, r))
                            std::fprintf(sources, "%s\tkind%d\t%s\t%llu\t%u\t%llu\t0x%llx\t%llu\t%llu\n",
                                         name.c_str(), kind, r.file.empty() ? "memory" : narrow(r.file).c_str(),
                                         static_cast<unsigned long long>(r.offset), r.source_size,
                                         static_cast<unsigned long long>(r.dest_end - r.dest),
                                         static_cast<unsigned long long>(r.options),
                                         static_cast<unsigned long long>(at - r.dest),
                                         static_cast<unsigned long long>(part.second));
                        else
                            std::fprintf(sources, "%s\tkind%d\tnot-from-dstorage\t0x%llx\t%llu\n", name.c_str(), kind,
                                         static_cast<unsigned long long>(at),
                                         static_cast<unsigned long long>(part.second));
                    }
                    std::fflush(sources);
                }
            }
        }
    }

    pc_desc.NodeMask = 0;
    pc_desc.CachedPSO = {nullptr, 0};
    pc_desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

    // Every failed call is logged with its number: the DLL creates its pipelines one after the other, and only the
    // first call of a slot is announced, so a miss on a later program would otherwise read as the first call's.
    static std::atomic<std::uint64_t> calls{0};
    const std::uint64_t call = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    const HRESULT hr = self->real->CreateComputePipelineState(&pc_desc, *riid, out);
    if (FAILED(hr))
        BT_WARN("d3d12_xs", "slot 67 call %llu failed with 0x%08lx (kind 0 %llu B, kind 1 %llu B, kind 6 %llu B, "
                     "kind 7 %llu B)\n",
                     static_cast<unsigned long long>(call), static_cast<unsigned long>(hr),
                     static_cast<unsigned long long>(xbox_desc->kind0_size),
                     static_cast<unsigned long long>(xbox_desc->kind1_size),
                     static_cast<unsigned long long>(xbox_desc->kind6_size),
                     static_cast<unsigned long long>(xbox_desc->kind7_size));
    return hr;
}

namespace console_pipeline {
// The Xbox slot 57 creates a graphics pipeline from the console's own description, which the game builds for every
// pipeline it draws with (FUN_1424774c0, call at RVA 0x247757e). Thirteen qwords, pointer/size pairs after the root
// signature:
//   +0x00 root signature (this layer's)
//   +0x08/+0x10 register state, 0x17c + 8 * k bytes (k = PS inputs over two)
//   +0x18/+0x20 input layout: element count at +0x4c, then per element {u32 name length, name, u32 semantic index,
//               u32 DXGI format, u32 slot, u32 offset, u32 class, u32 step rate}
//   +0x28/+0x30 PS code at its GPU address, +0x38/+0x40 its records
//   +0x48/+0x50 VS code, +0x58/+0x60 its records
//   +0x68/+0x70 MS code, +0x78/+0x80 its records (a mesh pipeline, whose VS fields are zero)
// The programs are the console's own compiles; their first 24 bytes (two VOP3 words with literals) are the shader's
// 128-bit hash, which the FSSM blob the translator read starts with too (tools/fssm_program_keys.py). So each stage
// becomes that FSSM blob and the state becomes a PC description. The state holds no attachment formats (the console
// takes them from the bound views), so the pipeline takes the formats of the targets each draw binds.

struct Desc {
    ID3D12RootSignature* root_signature;
    const std::uint8_t* state;
    std::uint64_t state_size;
    const std::uint8_t* layout;
    std::uint64_t layout_size;
    const std::uint8_t* ps;
    std::uint64_t ps_size;
    const void* ps_records;
    std::uint64_t ps_records_size;
    const std::uint8_t* vs;
    std::uint64_t vs_size;
    const void* vs_records;
    std::uint64_t vs_records_size;
    // A mesh pipeline (no VS: +0x48..+0x60 are zero) carries its mesh program here, +0x68/+0x70, and its records at
    // +0x78/+0x80 (sp20: the MS_/MSNC_/MST_ shaders of the corpus, about half of the title's console pipelines).
    const std::uint8_t* ms;
    std::uint64_t ms_size;
    const void* ms_records;
    std::uint64_t ms_records_size;
};

std::filesystem::path fssm_directory() {
    if (sw::is_set(sw::FSSM)) return sw::get(sw::FSSM);
    if (sw::is_set(sw::SHADERS)) return std::filesystem::path(sw::get(sw::SHADERS)).parent_path() / "dxbc" / "fssm";
    return {};
}

// The whole file in one read; an istreambuf_iterator read goes through MSVC's per-character _Fgetc.
std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::vector<std::uint8_t> data;
    std::FILE* f = rt::os::open_file(path, "rb");
    if (!f) return data;
    if (std::fseek(f, 0, SEEK_END) == 0) {
        const long size = std::ftell(f);
        if (size > 0 && std::fseek(f, 0, SEEK_SET) == 0) {
            data.resize(std::size_t(size));
            if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
        }
    }
    std::fclose(f);
    return data;
}

// The FSSM blob whose program starts with the same 24 bytes as `code`, or null. Blobs stay loaded: pipelines keep
// pointers into them through the layer's recipe. Read outside the lock: the title creates these pipelines on several
// job workers at once, and a read under it queued them all.
const std::vector<std::uint8_t>* fssm_for(const std::uint8_t* code, std::uint64_t size, std::string* found = nullptr) {
    static std::mutex mutex;
    static std::once_flag loaded;
    static std::unordered_map<std::string, std::string> names;
    static std::unordered_map<std::string, std::filesystem::path> folders;   // name -> folder of its .fssm
    static std::unordered_map<std::string, std::unique_ptr<std::vector<std::uint8_t>>> blobs;
    if (!code || size < 24) return nullptr;
    const std::filesystem::path dir = fssm_directory();
    std::call_once(loaded, [&] {
        // The shaders.rpf corpus (<shaders>/dxbc/fssm), then the ones the executable embeds (<shaders>/exe/fssm,
        // make_game.py's exe_shaders); a key in both keeps the corpus blob.
        for (const std::filesystem::path& folder : {dir, dir.parent_path().parent_path() / "exe" / "fssm"}) {
            std::ifstream table(folder / "program_keys.tsv");
            std::string line;
            std::size_t added = 0;
            while (std::getline(table, line)) {
                if (line.find('\t') != 48) continue;
                const std::string name = line.substr(49);
                if (names.emplace(line.substr(0, 48), name).second) {
                    folders.emplace(name, folder);
                    ++added;
                }
            }
            BT_INFO("d3d12_xs", "slot 57 program keys: %zu from %s\n", added,
                    (folder / "program_keys.tsv").string().c_str());
        }
    });
    char key[49];
    for (int i = 0; i < 24; ++i) std::snprintf(key + 2 * i, 3, "%02x", code[i]);
    const auto name = names.find(key);
    if (name == names.end()) return nullptr;
    if (found) *found = name->second;
    {
        std::lock_guard lock(mutex);
        if (const auto it = blobs.find(name->second); it != blobs.end()) return it->second->empty() ? nullptr : it->second.get();
    }
    const auto folder = folders.find(name->second);
    auto blob = std::make_unique<std::vector<std::uint8_t>>(
        folder == folders.end() ? std::vector<std::uint8_t>{} : read_file(folder->second / (name->second + ".fssm")));
    std::lock_guard lock(mutex);
    auto& slot = blobs[name->second];
    if (!slot) slot = std::move(blob);  // else another thread read it first
    return slot->empty() ? nullptr : slot.get();
}

std::uint32_t reg(const Desc& d, std::size_t offset) {
    std::uint32_t v = 0;
    if (offset + 4 <= d.state_size) std::memcpy(&v, d.state + offset, 4);
    return v;
}

D3D12_BLEND blend_factor(std::uint32_t amd) {
    static constexpr D3D12_BLEND table[] = {
        D3D12_BLEND_ZERO,           D3D12_BLEND_ONE,           D3D12_BLEND_SRC_COLOR,     D3D12_BLEND_INV_SRC_COLOR,
        D3D12_BLEND_SRC_ALPHA,      D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_DEST_ALPHA,    D3D12_BLEND_INV_DEST_ALPHA,
        D3D12_BLEND_DEST_COLOR,     D3D12_BLEND_INV_DEST_COLOR, D3D12_BLEND_SRC_ALPHA_SAT, D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,            D3D12_BLEND_BLEND_FACTOR,  D3D12_BLEND_INV_BLEND_FACTOR, D3D12_BLEND_SRC1_COLOR,
        D3D12_BLEND_INV_SRC1_COLOR, D3D12_BLEND_SRC1_ALPHA,    D3D12_BLEND_INV_SRC1_ALPHA, D3D12_BLEND_ALPHA_FACTOR,
        D3D12_BLEND_INV_ALPHA_FACTOR};
    return amd < std::size(table) ? table[amd] : D3D12_BLEND_ONE;
}

D3D12_BLEND_OP blend_op(std::uint32_t amd) {
    static constexpr D3D12_BLEND_OP table[] = {D3D12_BLEND_OP_ADD, D3D12_BLEND_OP_SUBTRACT, D3D12_BLEND_OP_MIN,
                                               D3D12_BLEND_OP_MAX, D3D12_BLEND_OP_REV_SUBTRACT};
    return amd < std::size(table) ? table[amd] : D3D12_BLEND_OP_ADD;
}

D3D12_STENCIL_OP stencil_op(std::uint32_t amd) {
    switch (amd) {
    case 1: return D3D12_STENCIL_OP_ZERO;
    case 3: case 4: return D3D12_STENCIL_OP_REPLACE;
    case 5: return D3D12_STENCIL_OP_INCR_SAT;
    case 6: return D3D12_STENCIL_OP_DECR_SAT;
    case 7: return D3D12_STENCIL_OP_INVERT;
    case 8: return D3D12_STENCIL_OP_INCR;
    case 9: return D3D12_STENCIL_OP_DECR;
    default: return D3D12_STENCIL_OP_KEEP;
    }
}

// The serialized input layout, or false when it does not parse. Names point into `names`.
bool input_layout(const Desc& d, std::vector<D3D12_INPUT_ELEMENT_DESC>& out, std::vector<std::string>& names) {
    if (!d.layout || d.layout_size < 0x50) return d.layout_size == 0;
    std::uint32_t count;
    std::memcpy(&count, d.layout + 0x4c, 4);
    std::size_t at = 0x50;
    const auto u32 = [&](std::uint32_t& v) {
        if (at + 4 > d.layout_size) return false;
        std::memcpy(&v, d.layout + at, 4);
        at += 4;
        return true;
    };
    names.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        std::uint32_t length, index, format, slot, offset, klass, step;
        if (!u32(length) || !length || at + length > d.layout_size) return false;
        names.emplace_back(reinterpret_cast<const char*>(d.layout + at), length - 1);
        at += length;
        if (!u32(index) || !u32(format) || !u32(slot) || !u32(offset) || !u32(klass) || !u32(step)) return false;
        out.push_back({nullptr, index, DXGI_FORMAT(format), slot, offset, D3D12_INPUT_CLASSIFICATION(klass), step});
    }
    for (std::size_t i = 0; i < out.size(); ++i) out[i].SemanticName = names[i].c_str();
    return true;
}
}  // namespace console_pipeline

// The PC description each console pipeline was made from (slots 57 and 55), so slot 55 can derive others from it.
struct SavedPipeline {
    std::string origin;  // for the diagnostic run: which slot made it, from what
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    D3D12_SHADER_BYTECODE ms{};  // a mesh pipeline's mesh shader (desc.VS is then empty)
    std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
    std::vector<std::string> names;
    bool depth_bounds = false;  // DB_DEPTH_CONTROL.DEPTH_BOUNDS_ENABLE: the draws test OMSetDepthBoundsX's bounds
    rt::d3d12::XboxDerivedPsoState xbox{};

    void fix() {  // the pointers into this object's own storage
        for (std::size_t i = 0; i < elements.size(); ++i) elements[i].SemanticName = names[i].c_str();
        desc.InputLayout = {elements.empty() ? nullptr : elements.data(), UINT(elements.size())};
    }
};
std::mutex g_saved_pipelines_mutex;
std::unordered_map<void*, std::shared_ptr<SavedPipeline>> g_saved_pipelines;

void save_pipeline(void* pipeline, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc,
                   const std::vector<D3D12_INPUT_ELEMENT_DESC>& elements, const std::vector<std::string>& names,
                   std::string origin, D3D12_SHADER_BYTECODE ms, bool depth_bounds,
                   rt::d3d12::XboxDerivedPsoState xbox) {
    auto saved = std::make_shared<SavedPipeline>();
    saved->origin = std::move(origin);
    saved->depth_bounds = depth_bounds;
    saved->desc = desc;
    saved->ms = ms;
    saved->elements = elements;
    saved->names = names;
    saved->xbox = xbox;
    saved->fix();
    std::lock_guard lock(g_saved_pipelines_mutex);
    g_saved_pipelines[pipeline] = std::move(saved);
}

// A graphics pipeline from a PC description, or, with `ms`, a mesh pipeline: the same state with the mesh shader in
// place of the VS, made through a pipeline state stream (the D3D12 layer's mesh path, parse_pipeline_stream).
HRESULT create_pipeline(ID3D12Device* device, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& pc, D3D12_SHADER_BYTECODE ms,
                        REFIID riid, void** out) {
    if (!ms.pShaderBytecode) return device->CreateGraphicsPipelineState(&pc, riid, out);
    ID3D12Device2* device2 = nullptr;
    if (FAILED(device->QueryInterface(__uuidof(ID3D12Device2), reinterpret_cast<void**>(&device2))) || !device2)
        return E_NOINTERFACE;
    std::vector<std::uint8_t> stream;
    const auto add = [&](D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type, const auto& value) {
        using T = std::decay_t<decltype(value)>;
        const auto round_up = [](std::size_t v, std::size_t a) { return (v + a - 1) / a * a; };
        const std::size_t at = round_up(stream.size(), sizeof(void*));
        const std::size_t payload = round_up(at + sizeof(type), alignof(T));
        stream.resize(round_up(payload + sizeof(T), sizeof(void*)));
        std::memcpy(stream.data() + at, &type, sizeof(type));
        std::memcpy(stream.data() + payload, &value, sizeof(T));
    };
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, pc.pRootSignature);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms);
    if (pc.PS.pShaderBytecode) add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, pc.PS);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, pc.BlendState);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, pc.SampleMask);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, pc.RasterizerState);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, pc.DepthStencilState);
    D3D12_RT_FORMAT_ARRAY formats{};
    formats.NumRenderTargets = pc.NumRenderTargets;
    for (UINT i = 0; i < 8; ++i) formats.RTFormats[i] = pc.RTVFormats[i];
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, formats);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, pc.DSVFormat);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, pc.SampleDesc);
    const D3D12_PIPELINE_STATE_STREAM_DESC desc{stream.size(), stream.data()};
    const HRESULT hr = device2->CreatePipelineState(&desc, riid, out);
    device2->Release();
    return hr;
}

std::string pipeline_origin(void* pipeline) {
    std::lock_guard lock(g_saved_pipelines_mutex);
    const auto it = g_saved_pipelines.find(pipeline);
    if (it == g_saved_pipelines.end())
        // The runtime's own name too: an FSPX compute pipeline has no stage names but fspx/<hash> (sp333)
        // Only the registered name (fspx/<hash>, pipeline_info), not pipeline_name's describe fallback: that comes back
        // here and locked g_saved_pipelines_mutex a second time, an abort under Wine (sp334)
        return "not slot 57/55: " + bootytrap::gpu_markers::pipeline_info(reinterpret_cast<std::uintptr_t>(pipeline)).shader +
               " " + d3d12::pipeline_stage_names(pipeline) + " | " + d3d12::pipeline_depth_summary(pipeline);
    // The console state behind the PIPELINE lines of a capture: rasterizer, depth/stencil (with masks and ops) and the
    // input layout
    const auto& d = it->second->desc;
    const auto& r = d.RasterizerState;
    char text[400];
    std::snprintf(text, sizeof(text), " | raster fill %d cull %d ccw %d clip %d msaa %d aa %d forced %u conservative %d; "
                  "samples %u mask 0x%x; rt0 format %d of %u; ds depth %d write %d func %d stencil %d masks %x/%x front "
                  "%d/%d/%d/%d back %d/%d/%d/%d; elements",
                  int(r.FillMode), int(r.CullMode), r.FrontCounterClockwise, r.DepthClipEnable, r.MultisampleEnable,
                  r.AntialiasedLineEnable, r.ForcedSampleCount, int(r.ConservativeRaster), d.SampleDesc.Count,
                  d.SampleMask, int(d.RTVFormats[0]), d.NumRenderTargets, d.DepthStencilState.DepthEnable,
                  d.DepthStencilState.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL, int(d.DepthStencilState.DepthFunc),
                  d.DepthStencilState.StencilEnable, d.DepthStencilState.StencilReadMask,
                  d.DepthStencilState.StencilWriteMask, int(d.DepthStencilState.FrontFace.StencilFailOp),
                  int(d.DepthStencilState.FrontFace.StencilDepthFailOp), int(d.DepthStencilState.FrontFace.StencilPassOp),
                  int(d.DepthStencilState.FrontFace.StencilFunc), int(d.DepthStencilState.BackFace.StencilFailOp),
                  int(d.DepthStencilState.BackFace.StencilDepthFailOp), int(d.DepthStencilState.BackFace.StencilPassOp),
                  int(d.DepthStencilState.BackFace.StencilFunc));
    std::string out = it->second->origin;
    if (out.rfind("slot 86", 0) == 0)
        out += " " + d3d12::pipeline_stage_names(pipeline) + " | " + d3d12::pipeline_depth_summary(pipeline);
    out += text;
    for (const auto& e : it->second->elements) {
        std::snprintf(text, sizeof(text), " %s%u fmt %d slot %u @%u", e.SemanticName, e.SemanticIndex, int(e.Format),
                      e.InputSlot, e.AlignedByteOffset);
        out += text;
    }
    return out;
}

// DEBUG: the device-lost report of BOOTYTRAP_GPU_MARKERS names pipelines by their origin.
const bool g_gpu_markers_describe = (bootytrap::gpu_markers::describe = [](std::uintptr_t p) {
    return pipeline_origin(reinterpret_cast<void*>(p));
}, true);

bool console_pipeline_layout(void* pipeline, std::vector<D3D12_INPUT_ELEMENT_DESC>& out) {
    std::lock_guard lock(g_saved_pipelines_mutex);
    const auto it = g_saved_pipelines.find(pipeline);
    if (it == g_saved_pipelines.end()) return false;
    out = it->second->elements;
    return true;
}

void save_pipeline(void* pipeline, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc,
                   const std::vector<D3D12_INPUT_ELEMENT_DESC>& elements, const std::vector<std::string>& names,
                   std::string origin, D3D12_SHADER_BYTECODE ms, bool depth_bounds) {
    save_pipeline(pipeline, desc, elements, names, std::move(origin), ms, depth_bounds, {});
}

HRESULT proxy_create_console_graphics_pipeline(DeviceProxy* self, const void* raw, const IID* riid, void** out) {
    note_slot(57);
    using namespace console_pipeline;
    if (!out || !riid) return E_POINTER;
    *out = nullptr;
    if (!raw) return E_INVALIDARG;
    const Desc& d = *static_cast<const Desc*>(raw);
    static std::atomic<int> logged{0};
    // The first 32 refusals name the stage's program key (its first 24 bytes, tools/fssm_program_keys.py), so a
    // missing program can be looked up; every 256th gives the running total.
    const auto refuse = [&](const char* why, const std::uint8_t* code = nullptr, std::uint64_t size = 0) {
        const int n = logged.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 32) {
            char key[49] = "-";
            if (code && size >= 24)
                for (int i = 0; i < 24; ++i) std::snprintf(key + 2 * i, 3, "%02x", code[i]);
            BT_INFO("d3d12_xs", "slot 57 refused: %s (key %s, %llu bytes)\n", why, key, (unsigned long long)size);
        } else if (n % 256 == 0) {
            BT_INFO("d3d12_xs", "slot 57 refused %d pipelines so far\n", n);
        }
        return E_INVALIDARG;
    };
    if (d.state_size < 0x17c || d.state_size > 0x1000) return refuse("register state size");
    std::string vs_name, ps_name;
    const std::vector<std::uint8_t>* vs = fssm_for(d.vs, d.vs_size, &vs_name);
    const std::vector<std::uint8_t>* ps = fssm_for(d.ps, d.ps_size, &ps_name);
    if (!vs && !d.vs) {
        // About half the title's console pipelines arrive with no VS pointer (sp19: 12,032 of ~25,000). The first
        // ones are dumped whole, field by field, to find where their vertex stage is.
        static std::atomic<int> dumped{0};
        if (dumped.fetch_add(1, std::memory_order_relaxed) < 6) {
            const auto* q = static_cast<const std::uint64_t*>(raw);
            for (int i = 0; i < 16; ++i) {
                char peek[3 * 32 + 1] = "";
                const std::uint64_t v = q[i];
                const std::uint64_t next = i + 1 < 16 ? q[i + 1] : 0;
                const auto region = v >= 0x10000 ? rt::os::vm::query(reinterpret_cast<void*>(v)) : std::nullopt;
                using rt::os::vm::Access;
                if (region && region->state == rt::os::vm::State::committed &&
                    (region->protect.access == Access::read || region->protect.access == Access::read_write ||
                     region->protect.access == Access::read_execute ||
                     region->protect.access == Access::read_write_execute))
                    for (int b = 0; b < 32; ++b)
                        std::snprintf(peek + 3 * b, 4, "%02x ", reinterpret_cast<const std::uint8_t*>(v)[b]);
                BT_INFO("d3d12_xs", "slot 57 VS-less desc %d +0x%02x = 0x%016llx (next 0x%llx) %s\n",
                        dumped.load(), 8 * i, (unsigned long long)v, (unsigned long long)next, peek);
            }
        }
    }
    // DEBUG (BOOTYTRAP_DUMP_PSO=<text>[,<text>...]): the whole register block of console pipelines whose VS or PS
    // name contains a text, dword by dword, once per name, to compare the state of pipelines that draw and ones that
    // must not (sp584: occlusion-query boxes, sga_dr_vs_pos + PS_Rage_Untextured, written into scene colour)
    if (const std::string& wanted = sw::get(sw::DUMP_PSO); !wanted.empty()) {
        static std::mutex dumped_mutex;
        static std::set<std::string> dumped_names;
        const std::string both = vs_name + " " + ps_name;
        bool hit = false;
        for (std::size_t at = 0; at <= wanted.size() && !hit;) {
            const std::size_t end = std::min(wanted.find(',', at), wanted.size());
            if (end > at && both.find(wanted.substr(at, end - at)) != std::string::npos) hit = true;
            at = end + 1;
        }
        std::lock_guard lock(dumped_mutex);
        if (hit && dumped_names.insert(both).second) {
            std::string line;
            for (std::size_t o = 0; o + 4 <= d.state_size; o += 4) {
                char cell[24];
                std::snprintf(cell, sizeof(cell), "%s%03zx:%08x", o % 32 ? " " : "\n  ", o, reg(d, o));
                line += cell;
            }
            BT_INFO("d3d12_xs", "console pipeline %s (state %llu bytes, mesh %d):%s\n", both.c_str(),
                    (unsigned long long)d.state_size, d.ms && !d.vs ? 1 : 0, line.c_str());
        }
    }
    std::string ms_name;
    const std::vector<std::uint8_t>* ms = !d.vs && d.ms ? fssm_for(d.ms, d.ms_size, &ms_name) : nullptr;
    if (!d.vs && d.ms && !ms) return refuse("no FSSM blob for the MS", d.ms, d.ms_size);
    if (!vs && !ms) return refuse("no FSSM blob for the VS", d.vs, d.vs_size);
    if (d.ps && !ps) return refuse("no FSSM blob for the PS", d.ps, d.ps_size);

    D3D12_GRAPHICS_PIPELINE_STATE_DESC pc{};
    pc.pRootSignature = d.root_signature;
    D3D12_SHADER_BYTECODE ms_code{};
    if (ms) ms_code = {ms->data(), ms->size()};
    else pc.VS = {vs->data(), vs->size()};
    if (ps) pc.PS = {ps->data(), ps->size()};
    std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
    std::vector<std::string> names;
    if (!ms && !input_layout(d, elements, names)) return refuse("input layout");   // a mesh pipeline has none
    pc.InputLayout = {elements.data(), UINT(elements.size())};

    // The fixed-function registers sit 0x54 bytes later in a mesh pipeline's block (0x1d8/0x1e8 bytes, against 0x17c):
    // its GS/mesh shader registers before them take 21 more dwords (sp270: CB_SHADER_MASK at 0xcc, PA_SC_AA_MASK at
    // 0x144). Read at the vertex layout, a mesh pipeline's sample mask was 0x80000 and no sample survived.
    const std::size_t fixed = ms ? 0x54 : 0;
    const auto state = [&](std::size_t offset) { return reg(d, offset + fixed); };
    // Four bits per target in both: CB_SHADER_MASK (0x78) is what the pixel shader exports, and the highest target
    // exported sets the count; CB_TARGET_MASK (0xcc) is the pipeline's write mask, 0xffffffff for the D3D12 default
    // (GDK HIX register dump). Writes need both: the occlusion-query boxes (sga_dr_vs_pos, sp584) export MRT0 and have
    // a target mask of 0, and drew a black box into scene colour while 0x78 was taken for the write mask.
    const std::uint32_t shader_mask = state(0x78);
    const std::uint32_t target_mask = state(0xcc) & shader_mask;
    UINT targets = 0;
    for (UINT i = 0; i < 8; ++i)
        if (shader_mask >> (4 * i) & 0xf) targets = i + 1;
    pc.NumRenderTargets = targets;
    for (UINT i = 0; i < targets; ++i) pc.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;  // placeholder, see above
    pc.DSVFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;                                   // placeholder too

    pc.BlendState.IndependentBlendEnable = TRUE;
    for (UINT i = 0; i < 8; ++i) {
        const std::uint32_t c = state(0xd0 + 4 * i);  // CB_BLENDi_CONTROL
        auto& rt = pc.BlendState.RenderTarget[i];
        rt.BlendEnable = (c >> 30 & 1) != 0;
        rt.SrcBlend = blend_factor(c & 0x1f);
        rt.BlendOp = blend_op(c >> 5 & 7);
        rt.DestBlend = blend_factor(c >> 8 & 0x1f);
        const bool separate = (c >> 29 & 1) != 0;
        rt.SrcBlendAlpha = separate ? blend_factor(c >> 16 & 0x1f) : rt.SrcBlend;
        rt.BlendOpAlpha = separate ? blend_op(c >> 21 & 7) : rt.BlendOp;
        rt.DestBlendAlpha = separate ? blend_factor(c >> 24 & 0x1f) : rt.DestBlend;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.RenderTargetWriteMask = UINT8(target_mask >> (4 * i) & 0xf);
    }
    pc.SampleMask = state(0xf0);

    const std::uint32_t mode = state(0xa0);  // PA_SU_SC_MODE_CNTL
    pc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pc.RasterizerState.CullMode = (mode & 2) ? D3D12_CULL_MODE_BACK : (mode & 1) ? D3D12_CULL_MODE_FRONT
                                                                                 : D3D12_CULL_MODE_NONE;
    pc.RasterizerState.FrontCounterClockwise = (mode & 4) ? FALSE : TRUE;
    pc.RasterizerState.DepthClipEnable = TRUE;

    const std::uint32_t depth = state(0xb8);    // DB_DEPTH_CONTROL
    const std::uint32_t stencil = state(0xbc);  // DB_STENCIL_CONTROL
    const std::uint32_t masks = state(0xc0);    // DB_STENCILREFMASK
    auto& ds = pc.DepthStencilState;
    ds.DepthEnable = (depth >> 1 & 1) != 0;
    ds.DepthWriteMask = (depth >> 2 & 1) ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    ds.DepthFunc = D3D12_COMPARISON_FUNC((depth >> 4 & 7) + 1);
    ds.StencilEnable = (depth & 1) != 0;
    const bool depth_bounds = (depth >> 3 & 1) != 0;  // DEPTH_BOUNDS_ENABLE
    ds.StencilReadMask = UINT8(masks >> 8);
    ds.StencilWriteMask = UINT8(masks >> 16);
    ds.FrontFace = {stencil_op(stencil & 0xf), stencil_op(stencil >> 8 & 0xf), stencil_op(stencil >> 4 & 0xf),
                    D3D12_COMPARISON_FUNC((depth >> 8 & 7) + 1)};
    ds.BackFace = (depth >> 7 & 1)
                      ? D3D12_DEPTH_STENCILOP_DESC{stencil_op(stencil >> 12 & 0xf), stencil_op(stencil >> 20 & 0xf),
                                                   stencil_op(stencil >> 16 & 0xf),
                                                   D3D12_COMPARISON_FUNC((depth >> 20 & 7) + 1)}
                      : ds.FrontFace;
    // DEBUG: GFX10 stencil ops D3D12 has no exact form for (ONES, REPLACE_OP and ADD/SUB_OP_CLAMP with STENCILOPVAL,
    // AND..XNOR), once per register combination with the stages: the hair visibility pass drew nothing (sp358)
    if (ds.StencilEnable) {
        const std::uint32_t opval = masks >> 24;
        bool inexact = false;
        for (int k = 0; k < 6; ++k) {
            if (k >= 3 && !(depth >> 7 & 1)) break;
            const std::uint32_t op = stencil >> (4 * k) & 0xf;
            inexact |= op == 2 || op >= 10 || (op == 4 && opval != (masks & 0xff)) || ((op == 5 || op == 6) && opval != 1);
        }
        static std::mutex said_mutex;
        static std::set<std::uint64_t> said;
        const std::uint64_t key = std::uint64_t(stencil) << 32 ^ masks ^ std::uint64_t(depth & 0x7ff) << 48;
        bool fresh = false;
        {
            std::lock_guard lock(said_mutex);
            fresh = inexact && said.size() < 512 && said.insert(key).second;
        }
        if (fresh)
            BT_INFO("d3d12_xs", "stencil ops not exact: DB_DEPTH_CONTROL 0x%x DB_STENCIL_CONTROL 0x%x DB_STENCILREFMASK 0x%x "
                    "(ops fail/pass/zfail %u/%u/%u, opval 0x%x, func %u) for %s %s\n", depth, stencil, masks,
                    stencil & 0xf, stencil >> 4 & 0xf, stencil >> 8 & 0xf, opval, depth >> 8 & 7,
                    ms ? ms_name.c_str() : vs_name.c_str(), ps ? ps_name.c_str() : "-");
    }

    pc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pc.SampleDesc = {1, 0};

    rt::d3d12::t_formats_from_targets = true;
    rt::d3d12::t_depth_bounds = depth_bounds;
    const HRESULT hr = create_pipeline(self->real, pc, ms_code, *riid, out);
    rt::d3d12::t_formats_from_targets = false;
    rt::d3d12::t_depth_bounds = false;
    if (SUCCEEDED(hr) && *out && bootytrap::pso_record::on()) {
        using bootytrap::pso_record::hex;
        const auto key = [](const std::uint8_t* code, std::uint64_t size) {
            return code && size >= 24 ? hex(code, 24) : std::string("-");
        };
        const auto name = [](const std::string& n) { return n.empty() ? std::string("-") : n; };
        char id[32];
        std::snprintf(id, sizeof(id), "%p", *out);
        bootytrap::pso_record::write(
            bootytrap::pso_record::File::console,
            std::string(id) + "\t" + hex(d.state, d.state_size) + "\t" + hex(d.layout, d.layout_size) + "\t" +
                key(d.vs, d.vs_size) + "\t" + name(vs_name) + "\t" + hex(d.vs_records, d.vs_records_size) + "\t" +
                key(d.ps, d.ps_size) + "\t" + name(ps_name) + "\t" + hex(d.ps_records, d.ps_records_size) + "\t" +
                key(d.ms, d.ms_size) + "\t" + name(ms_name) + "\t" + hex(d.ms_records, d.ms_records_size));
    }
    if (SUCCEEDED(hr) && *out)
        save_pipeline(*out, pc, elements, names,
                      (ms ? "slot57 ms=" + ms_name : "slot57 vs=" + vs_name) + " ps=" + (ps ? ps_name : std::string("-")),
                      ms_code, depth_bounds);
    if (FAILED(hr))
        BT_WARN_FIRST(8, "d3d12_xs", "slot 57 pipeline failed with 0x%08lx\n", static_cast<unsigned long>(hr));
    return hr;
}

// Console slot 55 (base pipeline, record count, records, riid, out): a pipeline derived from one slot 57 or 55 made
// (the retail title's FUN_142479f40, call at RVA 0x247a5c8). Each record is 0x14c bytes, a u32 kind and a D3D12
// structure from the title's state tables, read from their logged fields: kind 0 a D3D12_DEPTH_STENCIL_DESC (depth
// off, ALWAYS, masks 0xff/0x00, KEEP/KEEP/KEEP/ALWAYS), kind 1 a D3D12_RASTERIZER_DESC (SOLID, BACK, CCW, depth clip),
// kind 2 a D3D12_BLEND_DESC (enable, SRC_ALPHA, INV_SRC_ALPHA, ADD, ...). Kinds 3 through 7 carry the sample mask and Xbox extensions.
HRESULT proxy_create_derived_pipeline(DeviceProxy* self, void* base, std::uint32_t count, const std::uint8_t* records,
                                      const IID* riid, void** out) {
    note_slot(55);
    if (!out || !riid) return E_POINTER;
    *out = nullptr;
    if (!base || (count && !records) || count > 8) return E_INVALIDARG;
    std::shared_ptr<SavedPipeline> saved;
    {
        std::lock_guard lock(g_saved_pipelines_mutex);
        if (const auto it = g_saved_pipelines.find(base); it != g_saved_pipelines.end()) saved = it->second;
    }
    if (!saved) {
        BT_INFO_FIRST(4, "d3d12_xs", "slot 55 base %p is not a console pipeline; the base is returned\n", base);
        return static_cast<IUnknown*>(base)->QueryInterface(*riid, out);
    }
    SavedPipeline derived = *saved;
    derived.fix();
    constexpr std::size_t kRecord = 0x14c;
    std::string kinds;  // DEBUG: what each record set, for the diagnostic run's PIPELINE lines
    char note[200];
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint8_t* r = records + i * kRecord;
        std::uint32_t kind;
        std::memcpy(&kind, r, 4);
        if (kind == 3) {
            std::memcpy(&derived.desc.SampleMask, r + 4, sizeof(derived.desc.SampleMask));
            std::snprintf(note, sizeof(note), " [sample mask 0x%08x]", derived.desc.SampleMask);
            kinds += note;
            continue;
        }
        if (kind == 4) {
            static_assert(sizeof(rt::d3d12::XboxPixelShaderOptions) == 8 * sizeof(std::uint32_t));
            std::memcpy(&derived.xbox.pixel_shader_options, r + 4, sizeof(derived.xbox.pixel_shader_options));
            derived.xbox.has_pixel_shader_options = true;
            const auto& o = derived.xbox.pixel_shader_options;
            std::snprintf(note, sizeof(note), " [pixel options sample/z/kill/hier/noop/depth/conservative/ooo %u/%u/%u/%u/%u/%u/%u/%u]",
                          o.per_sample_iteration, o.z_order, o.texkill, o.exec_on_hier_fail, o.exec_on_noop,
                          o.depth_before_shader, o.conservative_z_export, o.out_of_order_rasterization);
            kinds += note;
            continue;
        }
        if (kind == 5) {
            static_assert(sizeof(rt::d3d12::XboxDepthStencilOptions) == 24);
            std::memcpy(&derived.xbox.depth_stencil_options, r + 4, sizeof(derived.xbox.depth_stencil_options));
            derived.xbox.has_depth_stencil_options = true;
            const auto& o = derived.xbox.depth_stencil_options;
            if (o.depth_bounds_disable) derived.depth_bounds = false;
            std::snprintf(note, sizeof(note),
                          " [depth options back disable %u bounds disable %u color depth-fail/pass %u/%u masks %02x/%02x refs test %02x/%02x op %02x/%02x]",
                          o.back_face_disable, o.depth_bounds_disable, o.color_writes_on_depth_fail_enable,
                          o.color_writes_on_depth_pass_disable, unsigned(o.stencil_read_mask_back),
                          unsigned(o.stencil_write_mask_back), unsigned(o.stencil_test_ref_value_front),
                          unsigned(o.stencil_test_ref_value_back), unsigned(o.stencil_op_ref_value_front),
                          unsigned(o.stencil_op_ref_value_back));
            kinds += note;
            continue;
        }
        if (kind == 6) {
            static_assert(sizeof(rt::d3d12::XboxGraphicsShaderLimits) == 15 * sizeof(std::uint32_t));
            std::memcpy(&derived.xbox.graphics_shader_limits, r + 4, sizeof(derived.xbox.graphics_shader_limits));
            derived.xbox.has_graphics_shader_limits = true;
            kinds += " [graphics shader limits]";
            BT_WARN_FIRST(4, "d3d12_xs", "slot 55 Xbox graphics shader limits have no Vulkan wave/CU scheduling equivalent\n");
            continue;
        }
        if (kind == 7) {
            static_assert(sizeof(rt::d3d12::XboxTessellationParameters) == 12);
            std::memcpy(&derived.xbox.tessellation_parameters, r + 4, sizeof(derived.xbox.tessellation_parameters));
            derived.xbox.has_tessellation_parameters = true;
            kinds += " [tessellation parameters]";
            BT_WARN_FIRST(4, "d3d12_xs", "slot 55 Xbox tessellation scheduling parameters have no Vulkan equivalent\n");
            continue;
        }
        if (kind == 0) {
            std::memcpy(&derived.desc.DepthStencilState, r + 4, sizeof(D3D12_DEPTH_STENCIL_DESC));
            const auto& d = derived.desc.DepthStencilState;
            std::snprintf(note, sizeof(note), " [ds depth %d write %d func %d stencil %d masks %x/%x front %d/%d/%d/%d]",
                          d.DepthEnable, int(d.DepthWriteMask), int(d.DepthFunc), d.StencilEnable, d.StencilReadMask,
                          d.StencilWriteMask, int(d.FrontFace.StencilFailOp), int(d.FrontFace.StencilDepthFailOp),
                          int(d.FrontFace.StencilPassOp), int(d.FrontFace.StencilFunc));
            kinds += note;
            continue;
        }
        if (kind == 1) {
            std::memcpy(&derived.desc.RasterizerState, r + 4, sizeof(D3D12_RASTERIZER_DESC));
            const auto& d = derived.desc.RasterizerState;
            std::snprintf(note, sizeof(note), " [raster fill %d cull %d ccw %d bias %d clip %d msaa %d aa %d forced %u conservative %d]",
                          int(d.FillMode), int(d.CullMode), d.FrontCounterClockwise, d.DepthBias, d.DepthClipEnable,
                          d.MultisampleEnable, d.AntialiasedLineEnable, d.ForcedSampleCount, int(d.ConservativeRaster));
            kinds += note;
            continue;
        }
        if (kind == 2) {
            static_assert(4 + sizeof(D3D12_BLEND_DESC) == kRecord);
            std::memcpy(&derived.desc.BlendState, r + 4, sizeof(D3D12_BLEND_DESC));
            const auto& d = derived.desc.BlendState;
            const auto& t = d.RenderTarget[0];
            std::snprintf(note, sizeof(note), " [blend a2c %d indep %d rt0 en %d logic %d src %d dst %d op %d asrc %d adst %d aop %d lop %d mask %x]",
                          d.AlphaToCoverageEnable, d.IndependentBlendEnable, t.BlendEnable, t.LogicOpEnable,
                          int(t.SrcBlend), int(t.DestBlend), int(t.BlendOp), int(t.SrcBlendAlpha),
                          int(t.DestBlendAlpha), int(t.BlendOpAlpha), int(t.LogicOp), unsigned(t.RenderTargetWriteMask));
            kinds += note;
            continue;
        }
        BT_INFO_FIRST(8, "d3d12_xs", "slot 55 has unknown derived state kind %u; refusing it\n", kind);
        return E_INVALIDARG;
    }
    // The title's derived depth/stencil records carry a back-face stencil mask. Vulkan has separate front/back
    // masks, but a few Xbox extensions have no fixed-function Vulkan equivalent. Refuse those rather than silently
    // make the front-face state apply to both sides.
    if (derived.xbox.has_depth_stencil_options) {
        const auto& o = derived.xbox.depth_stencil_options;
        const bool refs_match = o.stencil_test_ref_value_front == o.stencil_op_ref_value_front &&
                                o.stencil_test_ref_value_back == o.stencil_op_ref_value_back;
        if (o.back_face_disable || o.color_writes_on_depth_fail_enable ||
            !refs_match) {
            BT_WARN_FIRST(8, "d3d12_xs", "slot 55 depth/stencil options need Xbox-only behavior (back disable %u, "
                          "color fail/pass %u/%u, test/op refs %u/%u and %u/%u); refusing this derived PSO\n",
                          o.back_face_disable, o.color_writes_on_depth_fail_enable, o.color_writes_on_depth_pass_disable,
                          unsigned(o.stencil_test_ref_value_front), unsigned(o.stencil_op_ref_value_front),
                          unsigned(o.stencil_test_ref_value_back), unsigned(o.stencil_op_ref_value_back));
            return E_NOTIMPL;
        }
    }
    const bool formats_before = rt::d3d12::t_formats_from_targets;
    const bool bounds_before = rt::d3d12::t_depth_bounds;
    const auto xbox_before = rt::d3d12::t_xbox_derived_pso_state;
    rt::d3d12::t_formats_from_targets = true;
    rt::d3d12::t_depth_bounds = derived.depth_bounds;  // records replace a desc without bounds: the base's stays
    rt::d3d12::t_xbox_derived_pso_state = derived.xbox;
    const HRESULT hr = create_pipeline(self->real, derived.desc, derived.ms, *riid, out);
    rt::d3d12::t_formats_from_targets = formats_before;
    rt::d3d12::t_depth_bounds = bounds_before;
    rt::d3d12::t_xbox_derived_pso_state = xbox_before;
    if (SUCCEEDED(hr) && *out && bootytrap::pso_record::on()) {
        char ids[64];
        std::snprintf(ids, sizeof(ids), "%p\t%p\t%u", base, *out, count);
        bootytrap::pso_record::write(bootytrap::pso_record::File::derived,
                                     std::string(ids) + "\t" + bootytrap::pso_record::hex(records, count * kRecord));
    }
    if (SUCCEEDED(hr) && *out) {
        char from[64];
        std::snprintf(from, sizeof(from), "slot55 from %p (%u records", base, count);
        save_pipeline(*out, derived.desc, derived.elements, derived.names, from + kinds + "): " + saved->origin,
                      derived.ms, derived.depth_bounds, derived.xbox);
    }
    if (FAILED(hr))
        BT_WARN_FIRST(32, "d3d12_xs", "slot 55 pipeline failed with 0x%08lx: topology type %d, strip cut %d, "
                "%u targets (rt0 %d), ds format %d, samples %u, ms %s; base %s; records%s\n",
                static_cast<unsigned long>(hr), int(derived.desc.PrimitiveTopologyType),
                int(derived.desc.IBStripCutValue), derived.desc.NumRenderTargets, int(derived.desc.RTVFormats[0]),
                int(derived.desc.DSVFormat), derived.desc.SampleDesc.Count, derived.ms.pShaderBytecode ? "yes" : "no",
                saved->origin.c_str(), kinds.c_str());
    return hr;
}
}  // namespace xsd
}  // namespace rt::d3d12_xs
