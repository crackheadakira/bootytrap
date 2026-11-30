// A Vulkan-backed ID3D12Device (PC ABI) for the Xbox-ABI device proxy (d3d12_xs_device.cpp) to forward to.
// Implemented: queues, allocators, command lists, fences, descriptor heaps, render-target and depth-stencil views,
// committed buffers and textures (1D, 1D arrays, 2D, multisampled 2D, 3D) and their 1/2/3 variants, allocation
// info, CPU texture copies (WriteToSubresource/ReadFromSubresource), query heaps, a few feature queries. Everything else is a
// generated stub that reports itself once. See docs/d3d12_vulkan.md section 4.1/4.2 for what each answer means and
// what is still open.
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include "d3d12_com.h"
#include "d3d12_feature_compat.h"

#include "d3d12_stubs.h"  // generated
#include "d3d12_com_object.h"
#include "d3d12_trace.h"
#include "d3d12_xs_device.h"
#include "dxgi_com.h"
#include "../src/copy_heaps.h"
#include "../src/arena_size.h"
#include "../src/write_tracker.h"
#include "../src/gfx10_descriptors.h"
#include "../src/depth24_fragment.h"
#include "../src/uav_clear.h"
#include "../src/vulkan_bindless.h"
#include "../src/vulkan_unique_handle.h"
#include "../src/vulkan_memory.h"
#include "../src/resource_tiling.h"
#include "../src/cached_pso.h"
#include "../src/conservative_raster.h"
#include "../src/memory_report.h"
#include "../src/resource_detile.h"
#include "../src/shader_library.h"
#include "../src/spirv_f16_halves.h"
#include "../src/spirv_stores.h"
#include "../src/vulkan_present.h"
#include "../src/vulkan_device_filter.h"
#include "../src/vulkan13_features.h"

#include <vulkan/vulkan_win32.h>
#include "../src/title_memory.h"
#include "../src/bvh_probe.h"
#ifdef _MSC_VER
#pragma comment(lib, "advapi32.lib")
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <mutex>
#include <chrono>
#include <functional>
#include <condition_variable>
#include <deque>
#include <set>
#include <unordered_set>
#include <string>
#include <string_view>
#include <type_traits>
#include <cwchar>
#include <shared_mutex>
#include <thread>
#include <vector>
#include "../src/log.h"

namespace rt::d3d12 {

// Title-placed buffers whose pages could not be imported (Resource::create_mirror_buffer): the title's range, the
// mirror the GPU reads, and the copy between them.
namespace {
std::optional<bootytrap::title_memory::Placement> slab_placement(VkDeviceMemory memory);

std::FILE* texture_backing_trace() {
    static const std::unique_ptr<std::FILE, decltype(&std::fclose)> file([] {
        const char* path = std::getenv("BOOTYTRAP_TEXTURE_BACKING");
        return path && *path ? std::fopen(path, "w") : nullptr;
    }(), &std::fclose);
    return file.get();
}

struct TitleMirror {
    std::uint64_t va;
    std::uint64_t size;
    const std::uint8_t* title;
    std::uint8_t* mirror;
};
std::shared_mutex g_mirrors_mutex;
std::vector<TitleMirror> g_mirrors;
}  // namespace

thread_local bool t_formats_from_targets = false;
thread_local bool t_depth_bounds = false;

// DEBUG: live texture memory by how the texture was made (placed at a title VA by device slot 133, or otherwise) and
// whether the GPU writes it (render target, depth, UAV), for the texture breakdown report: where the texture VRAM is
std::atomic<std::uint64_t> g_texture_bytes[5], g_texture_count[5];
thread_local bool t_placed_at_title = false;
// Set around slot 133's creation of a GPU-written texture on slab pages: its title VA (Resource::bind_shared_target)
thread_local std::uint64_t t_shared_target_va = 0;
// EXPERIMENT (BOOTYTRAP_SHARED_TARGET_ZERO=1): shared targets are zero-filled on first use too, as the layer's own
// images are. Their memory is shared with other resources, so this can wipe an alias's data; it tests whether the
// sky's NaN seed is a target's initial contents (sp314)
bool shared_target_zero() {
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_SHARED_TARGET_ZERO");
        return v && *v == '1';
    }();
    return on;
}
const char* const kTextureAccounts[5] = {"slot 133 GPU-written", "slot 133 read-only", "other GPU-written",
                                         "other read-only", "slot 133 shared on slab pages"};
void texture_accounting(std::uint64_t (&bytes)[5], std::uint64_t (&count)[5], const char* const*& names) {
    for (int i = 0; i < 5; ++i) {
        bytes[i] = g_texture_bytes[i].load();
        count[i] = g_texture_count[i].load();
    }
    names = kTextureAccounts;
}

void register_title_mirror(std::uint64_t va, std::uint64_t size, const std::uint8_t* title, std::uint8_t* mirror) {
    std::unique_lock lock(g_mirrors_mutex);
    g_mirrors.push_back({va, size, title, mirror});
}

bool sync_title_arena(std::uint64_t va, std::uint64_t size);
bool mirror_in_arena(const std::uint8_t* mirror);
void copy_readable(std::uint8_t* destination, std::uint64_t source, std::uint64_t size);

// DEBUG: the 64 KiB pages submissions read as memory (buffer bindings and descriptors), for the residency report.
std::mutex g_referenced_mutex;
std::unordered_set<std::uint64_t> g_referenced_pages;

// The pages submissions read as memory since the window's last flush: it backs the mapped ones among them (bind on
// reference, docs/sparse_gpu_va.md section 6).
std::unordered_set<std::uint64_t> g_pending_references;  // under g_referenced_mutex

void note_referenced(std::uint64_t va, std::uint64_t size) {
    constexpr std::uint64_t kPage = 0x10000;
    std::lock_guard lock(g_referenced_mutex);
    for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage) {
        g_referenced_pages.insert(page);
        g_pending_references.insert(page);
    }
}

void take_pending_references(std::unordered_set<std::uint64_t>& out) {
    std::lock_guard lock(g_referenced_mutex);
    out.swap(g_pending_references);
    g_pending_references.clear();
}

// Title memory the GPU reads outside the slabs (docs/sparse_gpu_va.md, "Title memory slabs"): still reached through
// copies, the remaining gap. Each committed host allocation is named once (at most 64), from the first page seen in it;
// pages are looked up once each, as VirtualQuery inside a large reservation is slow in Wine.
void note_outside_slabs(std::uint64_t va, std::uint64_t size) {
    static std::mutex mutex;
    static std::unordered_set<std::uint64_t> pages;
    static std::set<std::uintptr_t> allocations;
    std::lock_guard lock(mutex);
    if (allocations.size() >= 64 || !pages.insert(va & ~std::uint64_t(0xFFFF)).second) return;
    MEMORY_BASIC_INFORMATION mbi{};
    if (!VirtualQuery(reinterpret_cast<void*>(va), &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT) return;
    if (!allocations.insert(reinterpret_cast<std::uintptr_t>(mbi.AllocationBase)).second) return;
    BT_WARN("title memory", "the GPU reads title memory outside the slabs: VA 0x%llx + 0x%llx; allocation %p (protect "
            "0x%lx), region %p + 0x%llx protect 0x%lx type 0x%lx\n", (unsigned long long)va, (unsigned long long)size,
            mbi.AllocationBase, mbi.AllocationProtect, mbi.BaseAddress, (unsigned long long)mbi.RegionSize, mbi.Protect,
            mbi.Type);
}

void sync_title_mirror(std::uint64_t va, std::uint64_t size) {
    if (!va || !size) return;
    note_referenced(va, size);
    // Slab memory: the window shows the title's own bytes at its VAs, so only a mirror with a buffer of its own
    // (create_mirror_buffer's last case) still needs a copy
    const bool slab = rt::d3d12_xs::title_slab_backed(va, size);
    if (!slab) note_outside_slabs(va, size);
    {
        std::shared_lock lock(g_mirrors_mutex);
        for (const TitleMirror& m : g_mirrors) {
            if (va < m.va || va >= m.va + m.size) continue;
            const std::uint64_t offset = va - m.va;
            if (slab && (m.mirror == m.title || mirror_in_arena(m.mirror))) return;
            copy_readable(m.mirror + offset, reinterpret_cast<std::uint64_t>(m.title) + offset,
                          std::min(size, m.size - offset));
            return;
        }
    }
    if (!slab) sync_title_arena(va, size);
}

namespace {

bool title_written(std::uint64_t va, std::uint64_t size);
bool watch_path(unsigned bit);

// Every descriptor slot is this many bytes; an RTV or DSV slot holds a bootytrap::TargetView. The console's own
// increments are open question 4 in docs/d3d12_vulkan.md; the application reads them from the device, as it must.
constexpr UINT kDescriptorSize = descriptor_size;
// The first 64 KiB of the GPU address arena are never handed out: VA 0 stays invalid, and the page is kept zero
// for unbound vertex and index buffers to read (D3D12 reads zeros there).
constexpr VkDeviceSize kArenaReserved = 64 * 1024;
static_assert(sizeof(bootytrap::TargetView) <= kDescriptorSize);

// The shader model and root signature version this layer can honour. Nothing in the runtime compiles DXIL: the
// game's shaders arrive as SPIR-V from the offline translator, and the only DXIL path (the BVH builder) is lowered
// to standard DXIL, whose baseline is 6.0. Answering the driver's own maximum would tell the game it can hand this
// layer shaders it has no front end for, which section 4.1 of docs/d3d12_vulkan.md calls worse than a false
// "unsupported" at boot. Raise these when a front end for the higher version lands.
constexpr D3D_SHADER_MODEL kHighestShaderModel = D3D_SHADER_MODEL_6_0;
constexpr D3D_ROOT_SIGNATURE_VERSION kHighestRootSignatureVersion = D3D_ROOT_SIGNATURE_VERSION_1_1;

std::atomic<int> g_global_realtime_privilege_override{-1};

// DEBUG: every distinct kind of view the title makes (view kind, dimension and format; resource dimension, format,
// flags and samples; no description), once, in <BOOTYTRAP_CAPTURE_DIR>\\views.log; errors.log says which were refused
template <typename Desc>
void view_census(const char* kind, ID3D12Resource* resource, const Desc* desc) {
    if (!resource) return;
    const D3D12_RESOURCE_DESC rd = resource->GetDesc();
    char key[200];
    if (desc)
        std::snprintf(key, sizeof(key), "%s dimension %d format %d | resource dimension %d format %d flags 0x%x samples %u",
                      kind, int(desc->ViewDimension), int(desc->Format), int(rd.Dimension), int(rd.Format),
                      unsigned(rd.Flags), unsigned(rd.SampleDesc.Count));
    else
        std::snprintf(key, sizeof(key), "%s no description | resource dimension %d format %d flags 0x%x samples %u",
                      kind, int(rd.Dimension), int(rd.Format), unsigned(rd.Flags), unsigned(rd.SampleDesc.Count));
    static std::mutex mutex;
    static std::set<std::string> seen;
    static std::FILE* file = [] {
        const char* dir = std::getenv("BOOTYTRAP_CAPTURE_DIR");
        return dir && *dir ? std::fopen((std::string(dir) + "\\views.log").c_str(), "a") : nullptr;
    }();
    std::lock_guard lock(mutex);
    if (!file || !seen.insert(key).second) return;
    std::fprintf(file, "%s\n", key);
    std::fflush(file);
}

// A refusal or approximation: counted every time (bootytrap::errors), printed the first time
void log_once(const char* what, int value) {
    const std::string key = std::string(what) + " " + std::to_string(value);
    const std::string line = "[rt] d3d12: " + key;
    if (bootytrap::errors::note("d3d12", key, line.c_str())) BT_INFO("d3d12", "%s\n", key.c_str());
}

// Two test settings that make the standalone device look like a GPU with fewer Vulkan queues, so the path where D3D12
// queues share a VkQueue runs on any GPU; both together give the Intel UHD 770 on Windows and lavapipe (one family,
// one queue). BOOTYTRAP_VK_MAX_QUEUES_PER_FAMILY=N (1 to 16): at most N VkQueues per queue family (unset, or not a
// number from 1 to 16: 16). BOOTYTRAP_VK_GRAPHICS_FAMILY_ONLY=1: COMPUTE and COPY queues use the graphics family, as on
// a GPU without async compute or transfer families. The game's device honours them too: RADV_DEBUG=hang reports only
// GFX-queue hangs, so a compute-queue hang needs both (=1) to be debugged with it.

// The setting's value, or false when it is unset; set but ignored, it says so.
bool queue_test_setting(const char* name, char* text, size_t size, rt::d3d12::QueueTestSettings settings) {
    size_t length = 0;
    if (getenv_s(&length, text, size, name) != 0 || length <= 1) return false;
    if (settings == rt::d3d12::QueueTestSettings::apply) return true;
    BT_INFO("d3d12", "%s is a test setting; the game's device ignores it (all its Vulkan queues)\n",
                 name);
    return false;
}

bool graphics_family_only(rt::d3d12::QueueTestSettings settings) {
    char text[8] = {};
    const bool on = queue_test_setting("BOOTYTRAP_VK_GRAPHICS_FAMILY_ONLY", text, sizeof(text), settings) &&
                    text[0] != '0';
    if (on) BT_INFO("d3d12", "BOOTYTRAP_VK_GRAPHICS_FAMILY_ONLY: every D3D12 queue in the graphics family\n");
    return on;
}

std::uint32_t max_queues_per_family(rt::d3d12::QueueTestSettings settings) {
    constexpr std::uint32_t most = 16;
    char text[16] = {};
    if (!queue_test_setting("BOOTYTRAP_VK_MAX_QUEUES_PER_FAMILY", text, sizeof(text), settings)) return most;
    char* end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (end == text || *end || value < 1 || value > most) {
        BT_INFO("d3d12", "BOOTYTRAP_VK_MAX_QUEUES_PER_FAMILY=%s is not a number from 1 to %u: ignored\n",
                     text, most);
        return most;
    }
    BT_INFO("d3d12", "BOOTYTRAP_VK_MAX_QUEUES_PER_FAMILY: at most %lu Vulkan queue(s) per family\n",
                 value);
    return std::uint32_t(value);
}

// The pipelines build stage writes its cache beside gta6rt.exe, independently of the working directory.
std::filesystem::path pipeline_cache_path() {
    std::wstring path(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length >= path.size()) return {};
    path.resize(length);
    return std::filesystem::path(path).parent_path() / L"pipeline_cache.bin";
}

// A corpus cache may be several GiB. Keep the read-only view alive through vkCreatePipelineCache
// and deny writers while the view is in use.
class PipelineCacheSeed {
public:
    explicit PipelineCacheSeed(const std::filesystem::path& path) {
        if (path.empty()) return;
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) return;
        LARGE_INTEGER length{};
        constexpr auto header_size = static_cast<LONGLONG>(sizeof(VkPipelineCacheHeaderVersionOne));
        if (!GetFileSizeEx(file_, &length) || length.QuadPart < header_size)
            return;
        const HANDLE mapping = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) return;
        data_ = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);
        if (data_) size_ = static_cast<std::size_t>(length.QuadPart);
    }

    ~PipelineCacheSeed() {
        if (data_) UnmapViewOfFile(data_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }

    PipelineCacheSeed(const PipelineCacheSeed&) = delete;
    PipelineCacheSeed& operator=(const PipelineCacheSeed&) = delete;

    const void* data() const { return data_; }
    std::size_t size() const { return size_; }

    bool compatible(const bootytrap::cached_pso::Identity& identity) const {
        static_assert(sizeof(VkPipelineCacheHeaderVersionOne) == 32);
        VkPipelineCacheHeaderVersionOne header{};
        // The header is little-endian, like the host. The driver interprets the opaque payload.
        std::memcpy(&header, data_, sizeof(header));
        return header.headerSize == sizeof(header) && header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
               header.vendorID == identity.vendor && header.deviceID == identity.device &&
               std::memcmp(header.pipelineCacheUUID, identity.cache_uuid, VK_UUID_SIZE) == 0;
    }

private:
    HANDLE file_ = INVALID_HANDLE_VALUE;
    const void* data_ = nullptr;
    std::size_t size_ = 0;
};

VkPipelineCache create_seeded_pipeline_cache(PFN_vkCreatePipelineCache create_cache, VkDevice device,
                                             const bootytrap::cached_pso::Identity& identity) {
    const PipelineCacheSeed seed(pipeline_cache_path());
    if (!seed.data()) return VK_NULL_HANDLE;
    if (!seed.compatible(identity)) {
        BT_INFO("d3d12", "pipeline_cache.bin does not match this Vulkan device\n");
        return VK_NULL_HANDLE;
    }
    const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                                           nullptr, 0, seed.size(), seed.data()};
    VkPipelineCache cache = VK_NULL_HANDLE;
    if (create_cache(device, &create, nullptr, &cache) != VK_SUCCESS) {
        BT_INFO("d3d12", "Vulkan declined the pipeline cache seed\n");
        return VK_NULL_HANDLE;
    }
    BT_INFO("d3d12", "loaded %zu bytes from pipeline_cache.bin\n", seed.size());
    return cache;
}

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
const VkSpecializationInfo* quad_mask_specialization() {
    static const VkSpecializationMapEntry entry{kQuadMaskSpecId, 0, sizeof(VkBool32)};
    static const VkBool32 on = VK_TRUE;
    static const VkSpecializationInfo info{1, &entry, sizeof(VkBool32), &on};
    return &info;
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

struct Format {
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspects = 0;
    bool typeless = false;  // created with MUTABLE_FORMAT so typed views can reinterpret it
    bool d24_as_float = false;  // D24_UNORM_S8_UINT stored as D32_SFLOAT_S8_UINT (no D24 on the GPU)
    bool d24 = false;           // a D24_UNORM_S8_UINT family format, native or stored as D32
    bool r9g9b9e5_as_r32_uint = false;  // R9G9B9E5_SHAREDEXP UAV stored as mutable R32_UINT (no E5B9G9R9 storage)
    // A 96-bit R32G32B32 format, held in the R32G32B32A32 image `format` names (ResourceBinding::rgb96).
    bool rgb96 = false;
};

// 96-bit textures are always RGBA32 images, even where the GPU has an RGB32 one (most have none with optimal
// tiling): D3D12 places subresources at multiples of 512 bytes, Vulkan wants a copy's buffer offset to be a
// multiple of the 12-byte texel (VUID-vkCmdCopyBufferToImage-dstImage-07975), so copies need the repack either
// way (docs section 4.2).
constexpr Format rgb96_format(VkFormat wide, bool typeless = false) {
    Format format{wide, VK_IMAGE_ASPECT_COLOR_BIT, typeless};
    format.rgb96 = true;
    return format;
}

// DXGI -> Vulkan for the formats render targets, depth buffers and common textures use. R32 and R16 typeless become
// depth formats when the resource allows depth-stencil; R32G8X24 and R24G8 always do, as Vulkan has no colour format
// with their layout.
// The console's own depth-stencil family (Xbox One/Series DXGI values past the PC ones): 16-bit depth with 8-bit
// stencil, its depth plane as a shader resource and its stencil plane. PC D3D12 has no such format; the layer stores
// it as D16_UNORM_S8_UINT (RADV has it on RDNA2), as D32_SFLOAT_S8_UINT where that is not usable. Its views and casts
// follow the D24S8 family's rules (R24_UNORM_X8_TYPELESS, X24_TYPELESS_G8_UINT).
constexpr DXGI_FORMAT kXboxD16S8 = DXGI_FORMAT(118), kXboxR16X8 = DXGI_FORMAT(119), kXboxX16G8 = DXGI_FORMAT(120);

Format vulkan_format(DXGI_FORMAT format, bool depth) {
    constexpr VkImageAspectFlags color = VK_IMAGE_ASPECT_COLOR_BIT, d = VK_IMAGE_ASPECT_DEPTH_BIT,
                                 ds = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    switch (format) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: return {VK_FORMAT_R32G32B32A32_SFLOAT, color, true};
    case DXGI_FORMAT_R32G32B32A32_FLOAT: return {VK_FORMAT_R32G32B32A32_SFLOAT, color};
    case DXGI_FORMAT_R32G32B32A32_UINT: return {VK_FORMAT_R32G32B32A32_UINT, color};
    case DXGI_FORMAT_R32G32B32A32_SINT: return {VK_FORMAT_R32G32B32A32_SINT, color};
    case DXGI_FORMAT_R32G32B32_TYPELESS: return rgb96_format(VK_FORMAT_R32G32B32A32_SFLOAT, true);
    case DXGI_FORMAT_R32G32B32_FLOAT: return rgb96_format(VK_FORMAT_R32G32B32A32_SFLOAT);
    case DXGI_FORMAT_R32G32B32_UINT: return rgb96_format(VK_FORMAT_R32G32B32A32_UINT);
    case DXGI_FORMAT_R32G32B32_SINT: return rgb96_format(VK_FORMAT_R32G32B32A32_SINT);
    case DXGI_FORMAT_R16G16B16A16_TYPELESS: return {VK_FORMAT_R16G16B16A16_SFLOAT, color, true};
    case DXGI_FORMAT_R16G16B16A16_FLOAT: return {VK_FORMAT_R16G16B16A16_SFLOAT, color};
    case DXGI_FORMAT_R16G16B16A16_UNORM: return {VK_FORMAT_R16G16B16A16_UNORM, color};
    case DXGI_FORMAT_R16G16B16A16_SNORM: return {VK_FORMAT_R16G16B16A16_SNORM, color};
    case DXGI_FORMAT_R16G16B16A16_UINT: return {VK_FORMAT_R16G16B16A16_UINT, color};
    case DXGI_FORMAT_R16G16B16A16_SINT: return {VK_FORMAT_R16G16B16A16_SINT, color};
    case DXGI_FORMAT_R32G32_TYPELESS: return {VK_FORMAT_R32G32_SFLOAT, color, true};
    case DXGI_FORMAT_R32G32_FLOAT: return {VK_FORMAT_R32G32_SFLOAT, color};
    case DXGI_FORMAT_R32G32_UINT: return {VK_FORMAT_R32G32_UINT, color};
    case DXGI_FORMAT_R32G32_SINT: return {VK_FORMAT_R32G32_SINT, color};
    case DXGI_FORMAT_R10G10B10A2_TYPELESS: return {VK_FORMAT_A2B10G10R10_UNORM_PACK32, color, true};
    case DXGI_FORMAT_R10G10B10A2_UNORM: return {VK_FORMAT_A2B10G10R10_UNORM_PACK32, color};
    case DXGI_FORMAT_R10G10B10A2_UINT: return {VK_FORMAT_A2B10G10R10_UINT_PACK32, color};
    // XR_BIAS is the same packed 10:10:10:2 bit layout as R10G10B10A2_UNORM. Vulkan has no XR_BIAS format:
    // the application biases and scales the channels in its shader, so the resource itself is an ordinary UNORM.
    case DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM: return {VK_FORMAT_A2B10G10R10_UNORM_PACK32, color};
    case DXGI_FORMAT_R9G9B9E5_SHAREDEXP: return {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, color};
    case DXGI_FORMAT_R11G11B10_FLOAT: return {VK_FORMAT_B10G11R11_UFLOAT_PACK32, color};
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: return {VK_FORMAT_R8G8B8A8_UNORM, color, true};
    case DXGI_FORMAT_R8G8B8A8_UNORM: return {VK_FORMAT_R8G8B8A8_UNORM, color};
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return {VK_FORMAT_R8G8B8A8_SRGB, color};
    case DXGI_FORMAT_R8G8B8A8_SNORM: return {VK_FORMAT_R8G8B8A8_SNORM, color};
    case DXGI_FORMAT_R8G8B8A8_UINT: return {VK_FORMAT_R8G8B8A8_UINT, color};
    case DXGI_FORMAT_R8G8B8A8_SINT: return {VK_FORMAT_R8G8B8A8_SINT, color};
    case DXGI_FORMAT_B8G8R8A8_TYPELESS: return {VK_FORMAT_B8G8R8A8_UNORM, color, true};
    case DXGI_FORMAT_B8G8R8A8_UNORM: return {VK_FORMAT_B8G8R8A8_UNORM, color};
    // DXGI names channels from the low bits up, Vulkan from the high bits down: B in bits 0-3, A in 12-15 in both.
    // Vulkan 1.3 requires sampling it (formerly VK_EXT_4444_formats).
    case DXGI_FORMAT_B4G4R4A4_UNORM: return {VK_FORMAT_A4R4G4B4_UNORM_PACK16, color};
    // A in bits 0-3 and R in 12-15 (cleared and read back on native D3D12, AMD and WARP): Vulkan's R4G4B4A4_PACK16.
    case DXGI_FORMAT_A4B4G4R4_UNORM: return {VK_FORMAT_R4G4B4A4_UNORM_PACK16, color};
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return {VK_FORMAT_B8G8R8A8_SRGB, color};
    // The X byte has no channel of its own: the BGRA8 images hold it, and shader views read alpha as 1.
    case DXGI_FORMAT_B8G8R8X8_TYPELESS: return {VK_FORMAT_B8G8R8A8_UNORM, color, true};
    case DXGI_FORMAT_B8G8R8X8_UNORM: return {VK_FORMAT_B8G8R8A8_UNORM, color};
    case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return {VK_FORMAT_B8G8R8A8_SRGB, color};
    case DXGI_FORMAT_R16G16_TYPELESS: return {VK_FORMAT_R16G16_SFLOAT, color, true};
    case DXGI_FORMAT_R16G16_FLOAT: return {VK_FORMAT_R16G16_SFLOAT, color};
    case DXGI_FORMAT_R16G16_UNORM: return {VK_FORMAT_R16G16_UNORM, color};
    case DXGI_FORMAT_R16G16_SNORM: return {VK_FORMAT_R16G16_SNORM, color};
    case DXGI_FORMAT_R16G16_UINT: return {VK_FORMAT_R16G16_UINT, color};
    case DXGI_FORMAT_R16G16_SINT: return {VK_FORMAT_R16G16_SINT, color};
    case DXGI_FORMAT_R8G8_TYPELESS: return {VK_FORMAT_R8G8_UNORM, color, true};
    case DXGI_FORMAT_R8G8_UNORM: return {VK_FORMAT_R8G8_UNORM, color};
    case DXGI_FORMAT_R8G8_SNORM: return {VK_FORMAT_R8G8_SNORM, color};
    case DXGI_FORMAT_R16_UNORM: return {VK_FORMAT_R16_UNORM, color};
    case DXGI_FORMAT_R16_SNORM: return {VK_FORMAT_R16_SNORM, color};
    case DXGI_FORMAT_R16_UINT: return {VK_FORMAT_R16_UINT, color};
    case DXGI_FORMAT_R16_SINT: return {VK_FORMAT_R16_SINT, color};
    // DXGI names packed channels from the high bits down, Vulkan's PACK formats the same way but spelled the other
    // way round: B5G6R5 (blue in bits 0-4) is R5G6B5_PACK16 and B5G5R5A1 (alpha in bit 15) is A1R5G5B5_PACK16.
    case DXGI_FORMAT_B5G6R5_UNORM: return {VK_FORMAT_R5G6B5_UNORM_PACK16, color};
    case DXGI_FORMAT_B5G5R5A1_UNORM: return {VK_FORMAT_A1R5G5B5_UNORM_PACK16, color};
    case DXGI_FORMAT_R8G8_UINT: return {VK_FORMAT_R8G8_UINT, color};
    case DXGI_FORMAT_R8G8_SINT: return {VK_FORMAT_R8G8_SINT, color};
    case DXGI_FORMAT_R16_FLOAT: return {VK_FORMAT_R16_SFLOAT, color};
    case DXGI_FORMAT_R8_UNORM: return {VK_FORMAT_R8_UNORM, color};
    case DXGI_FORMAT_R8_TYPELESS: return {VK_FORMAT_R8_UNORM, color, true};
    case DXGI_FORMAT_R8_SNORM: return {VK_FORMAT_R8_SNORM, color};
    case DXGI_FORMAT_R8_UINT: return {VK_FORMAT_R8_UINT, color};
    case DXGI_FORMAT_R8_SINT: return {VK_FORMAT_R8_SINT, color};
    case DXGI_FORMAT_R32_FLOAT: return {VK_FORMAT_R32_SFLOAT, color};
    case DXGI_FORMAT_R32_UINT: return {VK_FORMAT_R32_UINT, color};
    case DXGI_FORMAT_R32_SINT: return {VK_FORMAT_R32_SINT, color};
    case DXGI_FORMAT_BC1_TYPELESS: return {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, color, true};
    case DXGI_FORMAT_BC1_UNORM: return {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, color};
    case DXGI_FORMAT_BC1_UNORM_SRGB: return {VK_FORMAT_BC1_RGBA_SRGB_BLOCK, color};
    case DXGI_FORMAT_BC2_TYPELESS: return {VK_FORMAT_BC2_UNORM_BLOCK, color, true};
    case DXGI_FORMAT_BC2_UNORM: return {VK_FORMAT_BC2_UNORM_BLOCK, color};
    case DXGI_FORMAT_BC2_UNORM_SRGB: return {VK_FORMAT_BC2_SRGB_BLOCK, color};
    case DXGI_FORMAT_BC3_TYPELESS: return {VK_FORMAT_BC3_UNORM_BLOCK, color, true};
    case DXGI_FORMAT_BC3_UNORM: return {VK_FORMAT_BC3_UNORM_BLOCK, color};
    case DXGI_FORMAT_BC3_UNORM_SRGB: return {VK_FORMAT_BC3_SRGB_BLOCK, color};
    case DXGI_FORMAT_BC4_TYPELESS: return {VK_FORMAT_BC4_UNORM_BLOCK, color, true};
    case DXGI_FORMAT_BC4_UNORM: return {VK_FORMAT_BC4_UNORM_BLOCK, color};
    case DXGI_FORMAT_BC4_SNORM: return {VK_FORMAT_BC4_SNORM_BLOCK, color};
    case DXGI_FORMAT_BC5_TYPELESS: return {VK_FORMAT_BC5_UNORM_BLOCK, color, true};
    case DXGI_FORMAT_BC5_UNORM: return {VK_FORMAT_BC5_UNORM_BLOCK, color};
    case DXGI_FORMAT_BC5_SNORM: return {VK_FORMAT_BC5_SNORM_BLOCK, color};
    case DXGI_FORMAT_BC6H_TYPELESS: return {VK_FORMAT_BC6H_UFLOAT_BLOCK, color, true};
    case DXGI_FORMAT_BC6H_UF16: return {VK_FORMAT_BC6H_UFLOAT_BLOCK, color};
    case DXGI_FORMAT_BC6H_SF16: return {VK_FORMAT_BC6H_SFLOAT_BLOCK, color};
    case DXGI_FORMAT_BC7_TYPELESS: return {VK_FORMAT_BC7_UNORM_BLOCK, color, true};
    case DXGI_FORMAT_BC7_UNORM: return {VK_FORMAT_BC7_UNORM_BLOCK, color};
    case DXGI_FORMAT_BC7_UNORM_SRGB: return {VK_FORMAT_BC7_SRGB_BLOCK, color};
    case DXGI_FORMAT_D32_FLOAT: return {VK_FORMAT_D32_SFLOAT, d};
    case DXGI_FORMAT_D16_UNORM: return {VK_FORMAT_D16_UNORM, d};
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT: return {VK_FORMAT_D32_SFLOAT_S8_UINT, ds};
    case DXGI_FORMAT_D24_UNORM_S8_UINT: return {VK_FORMAT_D24_UNORM_S8_UINT, ds};
    case kXboxD16S8: return {VK_FORMAT_D16_UNORM_S8_UINT, ds};
    case DXGI_FORMAT_R32_TYPELESS:
        return depth ? Format{VK_FORMAT_D32_SFLOAT, d, true} : Format{VK_FORMAT_R32_SFLOAT, color, true};
    case DXGI_FORMAT_R16_TYPELESS:
        return depth ? Format{VK_FORMAT_D16_UNORM, d, true} : Format{VK_FORMAT_R16_UNORM, color, true};
    case DXGI_FORMAT_R32G8X24_TYPELESS: return {VK_FORMAT_D32_SFLOAT_S8_UINT, ds, true};
    case DXGI_FORMAT_R24G8_TYPELESS: return {VK_FORMAT_D24_UNORM_S8_UINT, ds, true};
    default: return {};
    }
}

Format texture_storage_format(DXGI_FORMAT format, bool depth) {
    return vulkan_format(format == DXGI_FORMAT_A8_UNORM ? DXGI_FORMAT_R8_UNORM : format, depth);
}

// The three-channel format a view of a 96-bit texture names in its T# (GFX10_FORMAT_32_32_32_*): the format
// whose channels the view's swizzle is taken from, so alpha reads as one whatever the image's fourth channel holds.
VkFormat rgb96_named_format(VkFormat image_view_format) {
    switch (image_view_format) {
    case VK_FORMAT_R32G32B32A32_SFLOAT: return VK_FORMAT_R32G32B32_SFLOAT;
    case VK_FORMAT_R32G32B32A32_UINT: return VK_FORMAT_R32G32B32_UINT;
    case VK_FORMAT_R32G32B32A32_SINT: return VK_FORMAT_R32G32B32_SINT;
    default: return VK_FORMAT_UNDEFINED;
    }
}
// And back: the format of the view of the RGBA32 image that shows such a T#.
VkFormat rgb96_view_format(VkFormat image_format, std::uint32_t gfx10_format) {
    for (const VkFormat wide : {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT})
        if (bootytrap::gfx10::format_from_vulkan(rgb96_named_format(wide)) == gfx10_format)
            return rgb96_named_format(image_format) != VK_FORMAT_UNDEFINED ? wide : VK_FORMAT_UNDEFINED;
    return VK_FORMAT_UNDEFINED;
}

// Bytes per texel or block as D3D12 lays the format out in a footprint.
bootytrap::BlockFormat footprint_block(const Format& format, VkImageAspectFlags aspect) {
    bootytrap::BlockFormat block = bootytrap::block_format(format.format, aspect);
    if (format.rgb96 && block.bytes) block.bytes = bootytrap::rgb96_bytes;
    return block;
}

// 96-bit textures are sampled and copied, nothing else yet: the flags creation refuses, and
// GetResourceAllocationInfo with it. The PC runtime (WARP) refuses unordered access and depth too; it does make
// 96-bit render targets (d3d12_rgb96_test prints both devices' answers).
bool rgb96_refused(const D3D12_RESOURCE_DESC& desc) {
    return vulkan_format(desc.Format, false).rgb96 &&
           (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                          D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL));
}

// B8G8R8X8: the BGRA8 Vulkan formats with the alpha byte unused. Its typeless family is a family of its own, so
// only a castable-format list lets a view cross between it and B8G8R8A8, although both land on the same VkFormat.
bool alpha_unused(DXGI_FORMAT format) {
    return format == DXGI_FORMAT_B8G8R8X8_TYPELESS || format == DXGI_FORMAT_B8G8R8X8_UNORM ||
           format == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB;
}

// The 8-bit four-channel UNORM and SRGB formats in either channel order, B8G8R8X8 included. A texture in one of them
// takes an RTV in another when its castable-format list names it: WARP and AMD's D3D12 driver store the clear or the
// draw in the view's channel order and encoding.
bool rgba8_any_order(DXGI_FORMAT format) {
    switch (format) {
    case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
    case DXGI_FORMAT_B8G8R8X8_UNORM: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return true;
    default: return false;
    }
}

// The full mip chain's length for a texture this size.
UINT16 full_mips(UINT64 width, UINT height, UINT depth) {
    UINT16 mips = 0;
    for (UINT64 size = std::max<UINT64>({width, height, depth}); size; size >>= 1) ++mips;
    return mips;
}

// XR_BIAS is a display format: the PC runtime accepts it only as a single-mip, single-sample 2D texture, and
// refuses 3D, extra mips and multisampling in creation, allocation and footprints alike.
bool xr_bias_compatible(const D3D12_RESOURCE_DESC& desc) {
    if (desc.Format != DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM) return true;
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1) return false;
    const UINT mips = desc.MipLevels ? desc.MipLevels : full_mips(desc.Width, desc.Height, 1);
    return mips == 1;
}

// The Xbox tiled layout word (slot 76, docs/d3d12_vulkan.md section 4.2) is outside D3D12_TEXTURE_LAYOUT's
// enumerators, so compare as an integer.
constexpr UINT kXboxTiledLayout = 0x101;

bool is_tiled_layout(D3D12_TEXTURE_LAYOUT layout) {
    return layout == D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE || static_cast<UINT>(layout) == kXboxTiledLayout;
}

// A volume RTV covers W slices of one mip. UINT_MAX extends through the last slice of that mip.
bootytrap::TargetView volume_rtv(bootytrap::ResourceId id, const D3D12_RESOURCE_DESC& resource,
                               const D3D12_RENDER_TARGET_VIEW_DESC* view) {
    if (!(resource.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) || vulkan_format(resource.Format, false).typeless)
        return {};
    if (view && (view->ViewDimension != D3D12_RTV_DIMENSION_TEXTURE3D ||
                 (view->Format != DXGI_FORMAT_UNKNOWN && view->Format != resource.Format))) return {};
    const D3D12_TEX3D_RTV slices = view ? view->Texture3D : D3D12_TEX3D_RTV{0, 0, UINT_MAX};
    if (slices.MipSlice >= resource.MipLevels) return {};
    const UINT depth = std::max(1u, UINT(resource.DepthOrArraySize) >> slices.MipSlice);
    if (slices.FirstWSlice >= depth) return {};
    const UINT remaining = depth - slices.FirstWSlice;
    const UINT count = slices.WSize == UINT_MAX ? remaining : slices.WSize;
    if (!count || count > remaining) return {};
    return {id, slices.MipSlice, slices.FirstWSlice, count};
}

bootytrap::TargetView line_target_view(bootytrap::ResourceId id, const D3D12_RESOURCE_DESC& resource,
                                     UINT mip, UINT first_layer, UINT layer_count) {
    if (resource.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D || mip >= resource.MipLevels ||
        first_layer >= resource.DepthOrArraySize)
        return {};
    const UINT remaining = UINT(resource.DepthOrArraySize) - first_layer;
    const UINT count = layer_count == UINT_MAX ? remaining : layer_count;
    if (!count || count > remaining) return {};
    return {id, mip, first_layer, count};
}

// ArraySize of a 2D-array RTV or DSV: UINT_MAX is every slice from the first on, as on the host. Any other count
// is kept, and UINT_MAX with a first slice past the array too, so an out-of-range view is refused as before.
UINT view_slices(const D3D12_RESOURCE_DESC& resource, UINT first_layer, UINT layer_count) {
    const bool remaining = layer_count == UINT_MAX && first_layer < resource.DepthOrArraySize;
    return remaining ? resource.DepthOrArraySize - first_layer : layer_count;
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

// Per distinct shader bytecode the engine passes (an SGD5 record, a DXBC container or a bare FSSM blob): what pipeline
// creation reads from it, worked out once. The title describes ~70,000 pipelines at boot over far fewer shaders, and each
// stage cost two inflations (SGD5 record, then XBCH) and a SHA-256 of the program, ~0.35 ms, on every pipeline.
struct ShaderInfo {
    std::size_t container_size = 0;   // the unpacked container's bytes, as the cached-PSO key counts them
    bool keyed_by_checksum = false;   // a DXBC container with a checksum at bytes 4..19 (key_shader)
    std::array<std::uint8_t, 16> checksum{};
    std::uint64_t fnv = 0;            // FNV-1a of the container when it has no checksum
    int program_kind = -1;            // dxil_program_kind of the container
    std::string fssm_sha256;          // empty: the bytecode holds no FSSM program
    mutable std::mutex fssm_mutex;
    mutable std::shared_ptr<const std::vector<std::uint8_t>> fssm;  // made on first use: shaders reading their code
};

namespace {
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
}  // namespace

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

// DEBUG: pipeline creation cost at boot (sp70: ~70,000 PSOs before the first UI). One line every 5,000 creations.
struct PsoTimer {
    const int kind;  // 0 graphics, 1 compute
    const ULONGLONG start = GetTickCount64();
    LARGE_INTEGER t0{};
    explicit PsoTimer(int k) : kind(k) { QueryPerformanceCounter(&t0); }
    ~PsoTimer() {
        static std::atomic<std::uint64_t> count[2]{}, ns[2]{};
        LARGE_INTEGER t1{}, f{};
        QueryPerformanceCounter(&t1);
        QueryPerformanceFrequency(&f);
        ns[kind] += std::uint64_t(double(t1.QuadPart - t0.QuadPart) * 1e9 / double(f.QuadPart));
        const std::uint64_t n = ++count[kind];
        if ((count[0] + count[1]) % 5000 == 0)
            BT_INFO("d3d12", "pipelines created: %llu graphics (mean %.0f us), %llu compute (mean %.0f us); shader "
                    "records %llu made of %llu looked up\n", (unsigned long long)count[0].load(),
                    count[0] ? double(ns[0]) / 1e3 / double(count[0]) : 0.0, (unsigned long long)count[1].load(),
                    count[1] ? double(ns[1]) / 1e3 / double(count[1]) : 0.0,
                    (unsigned long long)g_shader_info_made.load(), (unsigned long long)g_shader_info_lookups.load());
        (void)n;
    }
};

// The pipeline layouts: one per (device, push-constant stages, set 0 or none, push-constant bytes), shared by every
// pipeline and kept for the device's life. They were made and destroyed per pipeline (~70,000 at boot) for a handful of
// distinct layouts.
VkPipelineLayout shared_pipeline_layout(VkDevice device, PFN_vkCreatePipelineLayout create, VkShaderStageFlags push_stages,
                                        VkDescriptorSetLayout set0,
                                        std::uint32_t push_bytes = bootytrap::kUserDataBytes) {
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

// What graphics pipeline creation checks in a library module, read once per module instead of copying its words on
// every pipeline (~450 KiB a module, two stages a pipeline, ~70,000 pipelines at boot).
struct ModuleFacts {
    bool loaded = false;
    bootytrap::conservative_raster::InnerCoverageRequirements inner{};
    bool writable_storage = false;
};

namespace {
std::mutex g_module_facts_mutex;
std::unordered_map<const bootytrap::ShaderEntry*, ModuleFacts> g_module_facts;
}  // namespace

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

// The UNORM twin of an 8-bit sRGB format, the format its storage views take (no GPU stores to sRGB, and D3D12 names
// the UNORM format for a UAV of an sRGB texture); any other format is its own.
constexpr VkFormat srgb_storage_format(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default: return format;
    }
}

// A8_UNORM render targets are drawn in VK_FORMAT_A8_UNORM_KHR (VK_KHR_maintenance5), on the image's R8_UNORM storage
// (texture_storage_format), so the pixel shader's alpha lands in the one channel and blends with the alpha factors,
// as on D3D12. Without it an A8 render target is refused, and Scaleform's mask passes with it.
std::atomic<bool> a_unorm_attachments{false};
// The device has shaderImageInt64Atomics: R32G32_UINT UAV textures are made mutable with R64_UINT (TextureCreateInfo)
std::atomic<bool> r64_atomic_views{false};
// The device samples E5B9G9R9 views of a mutable R32_UINT image (DeviceState::r32_uint_lists_e5)
std::atomic<bool> r32_uint_e5_views{false};

// Set while the device creates a depth twin (Device::depth_twin), which its binding then says
thread_local bool creating_depth_twin = false;

// An R32_UINT UAV texture is mutable with E5B9G9R9: the console casts it to R9G9B9E5 shader views, compute packing
// the texels the lighting volumes and probes sample later (sp253: 2D, array, 3D and cube views)
bool lists_e5_views(const D3D12_RESOURCE_DESC& desc) {
    return desc.Format == DXGI_FORMAT_R32_UINT && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
           desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D && desc.SampleDesc.Count <= 1 &&
           r32_uint_e5_views.load(std::memory_order_relaxed);
}

// An 8-bit sRGB texture with unordered access or render-target use is mutable with its UNORM twin: storage views
// need UNORM, and the console draws into sRGB textures through UNORM render-target views (sp253)
bool lists_srgb_twin(const D3D12_RESOURCE_DESC& desc, VkFormat format) {
    return srgb_storage_format(format) != format &&
           (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET));
}

// ClearUnorderedAccessView* with rectangles clears through an attachment (vkCmdClearAttachments).
struct TextureCreateInfo {
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    VkImageFormatListCreateInfo format_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    std::array<VkFormat, 2> view_formats{};

    TextureCreateInfo(const D3D12_RESOURCE_DESC& desc, const Format& format, bool attachment_usable) {
        const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const bool one_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        info.flags = format.typeless ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
        if (volume && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
            info.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        info.imageType = volume ? VK_IMAGE_TYPE_3D : one_d ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D;
        info.format = format.format;
        info.extent = {std::uint32_t(desc.Width), one_d ? 1u : desc.Height,
                       volume ? UINT(desc.DepthOrArraySize) : 1u};
        info.mipLevels = desc.MipLevels;
        info.arrayLayers = volume ? 1 : desc.DepthOrArraySize;
        info.samples = VkSampleCountFlagBits(std::max(1u, desc.SampleDesc.Count));
        info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) info.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        // No B8G8R8X8 view is ever a UAV, so its typeless family needs no storage usage (not every GPU has it for BGRA8).
        if ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && !alpha_unused(desc.Format)) {
            info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            if (!volume && info.samples == VK_SAMPLE_COUNT_1_BIT && attachment_usable)
                info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        if (!(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)) info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        // The image keeps its sRGB format everywhere but in its storage and UNORM render-target views.
        if (lists_srgb_twin(desc, format.format) && !format.r9g9b9e5_as_r32_uint) {
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            view_formats = {format.format, srgb_storage_format(format.format)};
            format_list.viewFormatCount = 2;
            format_list.pViewFormats = view_formats.data();
            info.pNext = &format_list;
        }
        // No format list: RADV then keeps the image uncompressed. With {R8, A8} listed it compressed it (DCC), and the
        // 16x16 blocks an A8 view drew whole read back as zero through R8 (sp26-sp29: Scaleform's gradient mask kept
        // only the blocks its quad half covered, a hollow frame, and the legal text was cut to it).
        if (desc.Format == DXGI_FORMAT_A8_UNORM && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
            a_unorm_attachments.load(std::memory_order_relaxed))
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        // A 2D R32G32_UINT UAV may take 64-bit image atomics (D3D12 SM 6.6): mutable with R64_UINT, its r64ui view
        if ((info.usage & VK_IMAGE_USAGE_STORAGE_BIT) && format.format == VK_FORMAT_R32G32_UINT && !volume && !one_d &&
            info.samples == VK_SAMPLE_COUNT_1_BIT && r64_atomic_views.load(std::memory_order_relaxed)) {
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            view_formats = {VK_FORMAT_R32G32_UINT, VK_FORMAT_R64_UINT};
            format_list.viewFormatCount = 2;
            format_list.pViewFormats = view_formats.data();
            info.pNext = &format_list;
        }
        if (format.r9g9b9e5_as_r32_uint) {
            // R32_UINT owns storage and attachment usages; E5B9G9R9 views restrict usage to SAMPLED_BIT.
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            view_formats = {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
            format_list.viewFormatCount = 2;
            format_list.pViewFormats = view_formats.data();
            info.pNext = &format_list;
        }
        if (lists_e5_views(desc)) {
            info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
            view_formats = {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
            format_list.viewFormatCount = 2;
            format_list.pViewFormats = view_formats.data();
            info.pNext = &format_list;
        }
    }

    TextureCreateInfo(const TextureCreateInfo&) = delete;
    TextureCreateInfo& operator=(const TextureCreateInfo&) = delete;
};

std::filesystem::path configured_shader_directory() {
    constexpr wchar_t env_name[] = L"BOOTYTRAP_SHADERS";
    if (const DWORD size = ::GetEnvironmentVariableW(env_name, nullptr, 0)) {
        std::wstring value(size, L'\0');
        const DWORD length = ::GetEnvironmentVariableW(env_name, value.data(), size);
        if (length && length < size) {
            value.resize(length);
            return std::filesystem::path(value);
        }
    }

    std::wstring exe(32768, L'\0');
    const DWORD length = ::GetModuleFileNameW(nullptr, exe.data(), static_cast<DWORD>(exe.size()));
    if (!length || length >= exe.size()) return {};
    exe.resize(length);
    const auto config = std::filesystem::path(exe).parent_path() / L"shader_path.txt";
    std::ifstream file(config, std::ios::binary);
    if (!file) return {};
    const std::string text{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    if (text.empty() || text.find('\0') != std::string::npos) return {};

    // make_game records an absolute Unix path on Linux. Resolve it inside the running Wine prefix.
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
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

// What a device's children need from it, kept apart from the COM class so children can hold a plain pointer.
struct DeviceState {
    VulkanDeviceInfo info;
    std::vector<std::uint32_t> families;

    template<typename CreateInfo>
    void share(CreateInfo& create) const {
        if (families.size() < 2) return;
        create.sharingMode = VK_SHARING_MODE_CONCURRENT;
        create.queueFamilyIndexCount = std::uint32_t(families.size());
        create.pQueueFamilyIndices = families.data();
    }
    std::unique_ptr<bootytrap::VulkanContext> context;
    VkPhysicalDeviceMemoryProperties memory{};
    // D3D-96: upload-heap buffers prefer DEVICE_LOCAL | HOST_VISIBLE memory, so the GPU reads them from VRAM. Only
    // with Resizable BAR (bootytrap::resizable_bar); BOOTYTRAP_UPLOAD_SYSMEM=1 keeps them in system memory to compare.
    bool upload_in_vram = false;
    // D3D-299: the first texture or default-heap buffer that lands outside device-local memory is logged, once.
    mutable std::once_flag spill_logged;

    // What D3D12_OPTIONS1 answers with: the physical device's own subgroup facts, read on first use.
    struct SubgroupFacts {
        UINT lane_min = 0;
        UINT lane_max = 0;
        bool wave_ops = false;
    };
    SubgroupFacts subgroups;
    std::once_flag subgroups_once;
    // VkPhysicalDeviceMeshShaderPropertiesEXT, read on first use by a mesh PSO; zeros when it cannot be asked.
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
    bool mesh_properties_read = false;
    std::mutex mesh_properties_mutex;
    PFN_vkGetPhysicalDeviceFormatProperties format_properties = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties image_format_properties = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 image_format_properties2 = nullptr;
    PFN_vkGetDeviceImageMemoryRequirements image_requirements = nullptr;  // Vulkan 1.3 or VK_KHR_maintenance4
    LUID luid{};       // VkPhysicalDeviceIDProperties::deviceLUID; zero when the driver reports none
    bootytrap::cached_pso::Identity pso_identity;  // what GetCachedBlob records and CachedPSO is checked against
    std::once_flag pipeline_cache_once;
    VkPipelineCache pipeline_cache_handle = VK_NULL_HANDLE;

    VkPipelineCache pipeline_cache() {
        std::call_once(pipeline_cache_once, [this] {
            const auto& vk = context->vk;
            if (!vk.vkCreatePipelineCache || !vk.vkDestroyPipelineCache) return;
            pipeline_cache_handle = create_seeded_pipeline_cache(vk.vkCreatePipelineCache, info.device, pso_identity);
            if (pipeline_cache_handle) {
                start_cache_saver();
                return;
            }
            const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &pipeline_cache_handle) != VK_SUCCESS)
                pipeline_cache_handle = VK_NULL_HANDLE;
            else
                start_cache_saver();
        });
        // Without EXTERNALLY_SYNCHRONIZED_BIT the driver synchronizes concurrent pipeline creation using this cache.
        return pipeline_cache_handle;
    }

    // The pipeline cache a creation uses, held until it is done. By default a fresh in-memory cache that is replaced
    // every kPipelinesPerCache creations: RADV keeps every shader a cache has seen until the cache is destroyed, and
    // the title creates 25,000+ pipelines at boot and more variants in play, so one cache for the whole run grew the
    // process past 27 GiB in two minutes (run mem6; 5.9 GiB flat with RADV_DEBUG=nocache, run mem7). A replaced
    // cache is destroyed when its last creation returns, and RADV frees the shaders no live pipeline holds. Runs
    // reuse compiles through Mesa's disk cache. BOOTYTRAP_PIPELINE_CACHE=file keeps the one cache seeded from and saved
    // to pipeline_cache.bin instead.
    // Compute pipelines that compile on use, swept every 30 s: one no dispatch needed for kEvictIdle (default 180 s,
    // BOOTYTRAP_PIPELINE_EVICT_S, 0 off) is destroyed and compiled again if it is needed later, from Mesa's disk cache.
    std::mutex compute_tracked_mutex;
    std::vector<std::weak_ptr<bootytrap::DeferredCompile>> compute_tracked;
    std::thread compute_sweeper;
    std::atomic<bool> compute_sweeper_stop{false};

    static std::int64_t evict_idle_ms() {
        static const std::int64_t ms = [] {
            const char* v = std::getenv("BOOTYTRAP_PIPELINE_EVICT_S");
            return std::int64_t(v ? std::strtoll(v, nullptr, 10) : 180) * 1000;
        }();
        return ms;
    }

    void track_compute_pipeline(const std::shared_ptr<bootytrap::DeferredCompile>& deferred) {
        if (evict_idle_ms() <= 0) return;
        std::lock_guard lock(compute_tracked_mutex);
        compute_tracked.push_back(deferred);
        if (!compute_sweeper.joinable())
            compute_sweeper = std::thread([this] {
                while (!compute_sweeper_stop.load()) {
                    for (int i = 0; i < 300 && !compute_sweeper_stop.load(); ++i) Sleep(100);
                    sweep_compute_pipelines();
                }
            });
    }

    void sweep_compute_pipelines() {
        std::vector<std::shared_ptr<bootytrap::DeferredCompile>> live;
        {
            std::lock_guard lock(compute_tracked_mutex);
            std::erase_if(compute_tracked, [](const auto& w) { return w.expired(); });
            for (const auto& w : compute_tracked)
                if (auto d = w.lock()) live.push_back(std::move(d));
        }
        const std::int64_t now = bootytrap::DeferredCompile::now_ms();
        std::size_t compiled = 0, evicted = 0;
        for (const auto& d : live) {
            if (const VkPipeline p = d->evict_if_idle(now, evict_idle_ms())) {
                context->vk.vkDestroyPipeline(info.device, p, nullptr);
                bootytrap::stats::compute_evictions.hit();
                ++evicted;
            } else {
                std::lock_guard lock(d->mutex);
                compiled += d->done && d->pipeline;
            }
        }
        bootytrap::stats::compute_described = std::int64_t(live.size());
        bootytrap::stats::compute_compiled = std::int64_t(compiled);
        if (evicted)
            BT_DEBUG("d3d12", "compute pipelines: %zu described, %zu compiled, %zu evicted now\n",
                         live.size(), compiled, evicted);
    }

    void stop_compute_sweeper() {
        compute_sweeper_stop = true;
        if (compute_sweeper.joinable()) compute_sweeper.join();
    }

    using PipelineCacheRef = std::shared_ptr<std::remove_pointer_t<VkPipelineCache>>;
    static constexpr unsigned kPipelinesPerCache = 2048;
    std::mutex pipeline_cache_mutex;
    PipelineCacheRef pipeline_cache_current;
    unsigned pipeline_cache_uses = 0;

    static bool pipeline_cache_from_file() {
        static const bool file = [] {
            const char* v = std::getenv("BOOTYTRAP_PIPELINE_CACHE");
            return v && std::string_view(v) == "file";
        }();
        return file;
    }

    PipelineCacheRef lease_pipeline_cache() {
        if (pipeline_cache_from_file()) return PipelineCacheRef(pipeline_cache(), [](VkPipelineCache) {});
        const auto& vk = context->vk;
        if (!vk.vkCreatePipelineCache || !vk.vkDestroyPipelineCache) return {};
        std::lock_guard lock(pipeline_cache_mutex);
        if (!pipeline_cache_current || pipeline_cache_uses >= kPipelinesPerCache) {
            const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
            VkPipelineCache cache = VK_NULL_HANDLE;
            if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &cache) != VK_SUCCESS) return pipeline_cache_current;
            const auto destroy = vk.vkDestroyPipelineCache;
            const VkDevice dev = info.device;
            pipeline_cache_current = PipelineCacheRef(cache, [destroy, dev](VkPipelineCache c) { destroy(dev, c, nullptr); });
            pipeline_cache_uses = 0;
        }
        ++pipeline_cache_uses;
        return pipeline_cache_current;
    }

    // The pipeline cache goes back to pipeline_cache.bin (where it was seeded from) once a minute while it grows, so
    // the pipelines a run compiled are cache hits in the next one. Written to a temporary file and moved over the old
    // one, so a run that is killed mid-write keeps the previous cache. BOOTYTRAP_PIPELINE_CACHE_SAVE=0 turns it off.
    std::thread cache_saver;
    std::mutex cache_saver_mutex;
    std::condition_variable cache_saver_wake;
    bool cache_saver_stop = false;

    void start_cache_saver() {
        const char* off = std::getenv("BOOTYTRAP_PIPELINE_CACHE_SAVE");
        if ((off && off[0] == '0') || !context->vk.vkGetPipelineCacheData || pipeline_cache_path().empty()) return;
        cache_saver = std::thread([this] {
            std::size_t saved = 0;
            std::unique_lock lock(cache_saver_mutex);
            while (!cache_saver_wake.wait_for(lock, std::chrono::seconds(60), [this] { return cache_saver_stop; })) {
                lock.unlock();
                saved = save_pipeline_cache(saved);
                lock.lock();
            }
        });
    }

    void stop_cache_saver() {
        if (!cache_saver.joinable()) return;
        {
            std::lock_guard lock(cache_saver_mutex);
            cache_saver_stop = true;
        }
        cache_saver_wake.notify_all();
        cache_saver.join();
    }

    // Writes the cache when it is larger than `saved` bytes; returns the size it now has on disk.
    std::size_t save_pipeline_cache(std::size_t saved) {
        const auto& vk = context->vk;
        std::size_t size = 0;
        if (vk.vkGetPipelineCacheData(info.device, pipeline_cache_handle, &size, nullptr) != VK_SUCCESS || size <= saved)
            return saved;
        std::vector<std::uint8_t> data(size);
        const VkResult got = vk.vkGetPipelineCacheData(info.device, pipeline_cache_handle, &size, data.data());
        if (got != VK_SUCCESS && got != VK_INCOMPLETE) return saved;
        data.resize(size);
        const std::filesystem::path path = pipeline_cache_path();
        std::filesystem::path temp = path;
        temp += L".tmp";
        if (std::FILE* f = _wfopen(temp.c_str(), L"wb")) {
            const bool written = std::fwrite(data.data(), 1, data.size(), f) == data.size();
            const bool closed = std::fclose(f) == 0;
            if (written && closed && MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                BT_DEBUG("d3d12", "pipeline cache saved (%zu MiB)\n", data.size() >> 20);
                return data.size();
            }
            DeleteFileW(temp.c_str());
        }
        return saved;
    }

    QueueClock clock;  // what every queue's GetClockCalibration uses
    PFN_vkGetPhysicalDeviceFormatProperties2 format_properties2 = nullptr;
    // True when VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 lacks native STORAGE_IMAGE but mutable R32_UINT+{R32_UINT,E5B9G9R9}
    // is supported, so R9G9B9E5_SHAREDEXP UAV textures are backed by R32_UINT with separate storage/sampled views.
    bool r9g9b9e5_uav_emulated = false;

    // Cached physical-device no-attachment sample counts for D3D12_OPTIONS19.
    UINT no_output_sample_counts = 0;
    float max_sampler_lod_bias = 0;
    D3D12_CONSERVATIVE_RASTERIZATION_TIER conservative_raster_tier = D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED;
    bool conservative_post_depth_coverage = false;
    // VkPhysicalDeviceDepthStencilResolveProperties: the modes a depth or stencil ResolveSubresourceRegion can use.
    VkResolveModeFlags depth_resolve_modes = 0;
    VkResolveModeFlags stencil_resolve_modes = 0;

    // VK_EXT_host_image_copy; null unless the device enabled it and its copies accept GENERAL.
    PFN_vkCopyMemoryToImageEXT copy_memory_to_image = nullptr;
    PFN_vkCopyImageToMemoryEXT copy_image_to_memory = nullptr;
    PFN_vkTransitionImageLayoutEXT transition_image_layout = nullptr;
    // VK_EXT_external_memory_host; null unless info.host_pointer_alignment is set and the entry point loaded.
    PFN_vkGetMemoryHostPointerPropertiesEXT get_host_pointer_properties = nullptr;

    // WriteToSubresource/ReadFromSubresource without host image copy: one staging copy at a time, submitted to
    // the device's VkQueue and waited for. Created on first use.
    std::mutex staging_mutex;
    // Device-local 64 KiB tiles for title textures (title_tiles): blocks of kBlock, each one TileHeapAllocation;
    // a freed tile waits kQuarantine title_tiles calls before it is handed out again (a game queue may still read it).
    struct TilePool {
        static constexpr VkDeviceSize kBlock = VkDeviceSize(64) << 20;
        static constexpr std::uint64_t kQuarantine = 512;
        std::vector<std::shared_ptr<const bootytrap::TileHeapAllocation>> blocks;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> free;  // (block, tile)
        std::deque<std::pair<std::uint64_t, std::pair<std::uint32_t, std::uint32_t>>> quarantine;
        std::uint64_t calls = 0;
        std::uint32_t memory_type = UINT32_MAX;
    } tile_pool;  // under staging_mutex
    std::unique_ptr<bootytrap::VulkanQueue> staging_queue;

    // The GPU address arena (docs/d3d12_vulkan.md section 3.3): one host-visible, device-addressable VkBuffer that
    // stands in for the console's GPU address space. A console VA is an offset in it, and heap_base (push-constant
    // dwords 32-33) is its device address. It is at most 4 GiB, so every VA fits the 32-bit descriptor-table
    // pointers some shaders use, and no larger than the device's maxBufferSize and maxMemoryAllocationSize
    // (src/arena_size.h). The first 64 KiB are never handed out, so no resource has VA 0.
    struct Arena {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint8_t* mapped = nullptr;
        VkDeviceAddress address = 0;
        VkDeviceSize size = 0;
        std::uint32_t memory_type = 0;
        std::mutex mutex;
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> size, inside `runtime` only
        // The layer's own ranges (reserve_runtime_blocks): process address space reserved so the title's allocator
        // never maps there. Every other arena offset is a title VA, which mirrors the title's memory at that address.
        std::vector<std::pair<VkDeviceSize, VkDeviceSize>> runtime;  // offset, size

        // The high-water mark (D3D-55, open question 5): the arena's size is a guess until a run measures it.
        // `peak_end` is the highest end offset ever handed out, the size the arena must have; `peak_in_use` is the
        // most bytes live at once, which differs from it by fragmentation.
        bool log = false;  // BOOTYTRAP_ARENA_LOG=1: one line per VA handed out
        VkDeviceSize in_use = 0, peak_in_use = 0, peak_end = 0;
        VkDeviceSize use_in_use[4] = {}, use_peak[4] = {};
        std::uint64_t allocations = 0, failures = 0;

        // Backed on demand (docs/sparse_gpu_va.md, the arena inside the window): with the window and placed mapping,
        // `mapped` is reserved process address space and each 64 MiB chunk gets its memory when a range in it is first
        // handed out, placed-mapped at its offset there and bound into the window's first buffer by the next flush.
        // sp36-sp38: the whole 4 GiB in VRAM up front left too little for the streamed textures.
        static constexpr VkDeviceSize kChunk = VkDeviceSize(64) << 20;
        bool lazy = false;
        std::vector<VkDeviceMemory> chunks;
        std::vector<std::size_t> unbound_chunks;  // chunks the window has not bound yet (flush_window)
    } arena;

    std::uint32_t sparse_buffer_memory_types = 0;
    bool sparse_image_tiles = false;

    // The sparse GPU window (docs/sparse_gpu_va.md): the console's GPU address space from VA 0 as sparse buffers of
    // kBuffer bytes at consecutive device addresses (bufferDeviceAddressCaptureReplay), so console VA v is at base + v
    // and one pointer reaches across the buffers. BOOTYTRAP_WINDOW=1 creates it; BOOTYTRAP_WINDOW_GB sizes it (default
    // 72: the retail title reserves up to about 0x1100000000). The arena's memory is bound at [0, arena size) and its
    // buffer becomes buffers[0], so every arena use and every heap_base + VA reach the same pages; the title's physical
    // pages queue slot 31 maps for the GPU are bound over it, and above it, as copies of XMem's pages in slices
    // (window_slice), kept current from DirectStorage's writes.
    // A title page (an XMem section and the offset of its 64 KiB page in it): the one GPU copy all its VAs share.
    struct SectionPage {
        void* section = nullptr;
        std::uint64_t offset = 0;
        bool operator==(const SectionPage&) const = default;
    };
    struct SectionPageHash {
        std::size_t operator()(const SectionPage& p) const {
            return std::hash<std::uint64_t>()(reinterpret_cast<std::uintptr_t>(p.section) * 0x9E3779B97F4A7C15ull ^ p.offset);
        }
    };
    struct WindowBlock {  // kBlock bytes of page slots, host-visible (VRAM through Resizable BAR when the device has it)
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint8_t* mapped = nullptr;
    };
    struct Backed {
        std::uint32_t slot;
        std::uint32_t vas;  // window VAs bound to it
    };
    struct Window {
        static constexpr VkDeviceSize kBuffer = 0xFFC00000;  // below maxBufferSize, a multiple of the 4 MiB RADV needs
        static constexpr VkDeviceSize kPage = 0x10000;
        static constexpr VkDeviceSize kBlock = VkDeviceSize(64) << 20;  // page slots are allocated in blocks of this
        static constexpr std::uint32_t kSlotsPerBlock = std::uint32_t(kBlock / kPage);
        static constexpr std::uint64_t kSlotQuarantine = 256;  // flushes before a freed slot is reused
        std::vector<VkBuffer> buffers;
        VkDeviceAddress base = 0;
        VkDeviceSize size = 0;
        std::uint32_t memory_types = 0;              // what its buffers can bind
        VkSemaphore progress = VK_NULL_HANDLE;       // timeline: one value per vkQueueBindSparse
        std::uint64_t value = 0;
        VkDeviceSize arena_bound = 0;                // [0, arena_bound) shows the arena's memory where no title page is
        bool arena_pending = false;                  // the arena's bind, made by the first flush
        VkBuffer arena_own_buffer = VK_NULL_HANDLE;  // the arena's own buffer, replaced by buffers[0]
        // Bind on reference (docs/sparse_gpu_va.md section 6): a map event records where a VA's page lives; the page
        // gets a slot, a copy and its bind only when a submission reads that VA as memory. BOOTYTRAP_WINDOW_BIND_ALL=1
        // binds every mapped page, as before (the check mode).
        bool bind_all = false;
        std::unordered_map<std::uint64_t, SectionPage> mapped;  // VA -> the title page slot 31 / XMem mapped there
        std::unordered_map<std::uint64_t, SectionPage> bound;   // VA -> the title page bound there
        std::unordered_map<SectionPage, Backed, SectionPageHash> backed;
        // Title memory in GPU memory slabs (title_memory.h): VA -> the slab memory and offset bound there itself, no
        // slot and no copy (XMem's slab events)
        std::unordered_map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>> direct;
        std::uint64_t direct_bound = 0;
        std::vector<WindowBlock> blocks;
        std::vector<std::uint32_t> free_slots;
        std::deque<std::pair<std::uint64_t, std::uint32_t>> quarantine;  // (flush it was freed at, slot)
        std::uint64_t flushes = 0;
        // Title-placed buffers whose pages could not be imported, as window ranges (mirrors): their pages are copied
        // from the title's memory each time a submission references them, like sync_title_mirror's mirrors were.
        std::mutex mirrors_mutex;
        std::map<std::uint64_t, std::uint64_t> mirrors;  // start -> size
        std::unordered_map<std::uint64_t, std::uint32_t> mirror_pages;  // page -> mirrors that touch it
        // Title CPU memory submissions read that no mirror or GPU page map covers (a constant ring in XMem memory,
        // sp60): bound as mirror pages, page -> the flush that last referenced it. Frees are not seen, so a page
        // unreferenced for kCpuPageIdle flushes is unbound.
        static constexpr std::uint64_t kCpuPageIdle = 1024;
        std::unordered_map<std::uint64_t, std::uint64_t> cpu_pages;
        std::unordered_set<std::uint64_t> cpu_unreadable;  // referenced pages with nothing readable, retried later
        std::vector<std::pair<std::uint64_t, std::uint64_t>> mirrors_gone;  // ranges to unbind at the next flush
        std::set<std::uint64_t> title_pages;  // pages below arena_bound bound to title memory, not the arena
        // Placed descriptor heaps whose title memory is on slabs: their arena pages bound to that slab memory itself
        // (no copies), or back to the arena (null memory) when the heap goes; drained by the next flush
        std::mutex heap_binds_mutex;
        std::vector<std::tuple<std::uint64_t, VkDeviceMemory, VkDeviceSize>> heap_binds;
        std::mutex bound_mutex;               // DEBUG: every page bound to title memory, for the residency report
        std::unordered_set<std::uint64_t> bound_pages;
        std::vector<rt::xmem::GpuPageEvent> events;
        // Opaque binds of shared render targets (Resource::bind_shared_target), made by the next flush
        struct ImageBinds {
            VkImage image;
            std::vector<VkSparseMemoryBind> binds;
        };
        std::mutex image_binds_mutex;
        std::vector<ImageBinds> image_binds;
        std::uint64_t pages_bound = 0, pages_unbound = 0, pages_copied = 0, bind_calls = 0, failed = 0;
        std::uint64_t hazard_binds = 0, hazard_waits = 0;  // slot-31 remaps bound after all earlier GPU work
        std::uint64_t cpu_pages_bound = 0;
    } window;

    // A free page slot: from the free list, else a new block. Blocks are host-visible (VRAM first) so pages are copied
    // in by the CPU. Imports of the sections themselves were tried first (run prof2): amdgpu validates every page of a
    // user-pointer allocation at each submission, which took 85% of the game's time in the kernel.
    bool window_slot(std::uint32_t& slot) {
        while (!window.quarantine.empty() && window.quarantine.front().first + Window::kSlotQuarantine <= window.flushes) {
            window.free_slots.push_back(window.quarantine.front().second);
            window.quarantine.pop_front();
        }
        if (window.free_slots.empty()) {
            auto& vk = context->vk;
            WindowBlock block;
            for (const VkMemoryPropertyFlags want :
                 {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                  VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)}) {
                for (std::uint32_t i = 0; i < memory.memoryTypeCount && !block.memory; ++i) {
                    if (!(window.memory_types & (1u << i)) || (memory.memoryTypes[i].propertyFlags & want) != want)
                        continue;
                    VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                    allocate.allocationSize = Window::kBlock;
                    allocate.memoryTypeIndex = i;
                    const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::gpu_window);
                    if (vk.vkAllocateMemory(info.device, &allocate, nullptr, &block.memory) != VK_SUCCESS)
                        block.memory = VK_NULL_HANDLE;
                }
                if (block.memory) break;
            }
            void* mapped = nullptr;
            if (!block.memory || vk.vkMapMemory(info.device, block.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
                if (block.memory) vk.vkFreeMemory(info.device, block.memory, nullptr);
                static std::atomic<int> said{0};
                if (said.fetch_add(1, std::memory_order_relaxed) < 8)
                    BT_WARN("d3d12", "GPU window: no memory for another block of page slots\n");
                return false;
            }
            block.mapped = static_cast<std::uint8_t*>(mapped);
            const std::uint32_t first = std::uint32_t(window.blocks.size()) * Window::kSlotsPerBlock;
            window.blocks.push_back(block);
            for (std::uint32_t i = Window::kSlotsPerBlock; i-- > 0;) window.free_slots.push_back(first + i);
        }
        slot = window.free_slots.back();
        window.free_slots.pop_back();
        return true;
    }

    std::pair<VkDeviceMemory, VkDeviceSize> slot_backing(std::uint32_t slot) const {
        return {window.blocks[slot / Window::kSlotsPerBlock].memory, VkDeviceSize(slot % Window::kSlotsPerBlock) * Window::kPage};
    }
    std::uint8_t* slot_mapped(std::uint32_t slot) const {
        return window.blocks[slot / Window::kSlotsPerBlock].mapped + VkDeviceSize(slot % Window::kSlotsPerBlock) * Window::kPage;
    }

    // Copies the title's page into its slot.
    // DEBUG (BOOTYTRAP_GPU_MARKERS): a mirror page about to be copied again from the title, whose GPU copy changed
    // since the last copy: what the GPU wrote there is lost (sp61: the hung shader keeps an allocator in such a
    // buffer). A hash of each slot's last copy tells the GPU's writes (slot changed) from the title's (title changed).
    std::uint64_t mirror_recopies = 0, mirror_overwrites = 0, mirror_cpu_changes = 0, mirror_both = 0;
    std::unordered_set<std::uint64_t> overwritten_pages;
    std::unordered_map<std::uint32_t, std::uint64_t> slot_copy_hash;
    bool recopy_check = false;
    // DEBUG: BOOTYTRAP_RECOPY_CHECK=1 hashes every window page copy, reading the slot back from VRAM through the BAR
    // (uncached: sp118's submits took up to 6 s with it), to tell GPU writes a recopy overwrites. Was part of
    // BOOTYTRAP_GPU_MARKERS, whose breadcrumbs are cheap enough to be on by default
    static bool recopy_check_on() {
        static const bool on = [] {
            const char* v = std::getenv("BOOTYTRAP_RECOPY_CHECK");
            return v && v[0] == '1';
        }();
        return on;
    }
    static std::uint64_t page_hash(const std::uint8_t* p) {
        std::uint64_t h = 0x9E3779B97F4A7C15ull;
        for (std::size_t i = 0; i < Window::kPage; i += 8) {
            std::uint64_t w;
            std::memcpy(&w, p + i, 8);
            h = (h ^ w) * 0xff51afd7ed558ccdull;
            h ^= h >> 32;
        }
        return h;
    }
    void note_mirror_overwrite(std::uint64_t va, std::uint32_t slot) {
        if (!recopy_check) return;
        const auto last = slot_copy_hash.find(slot);
        if (last == slot_copy_hash.end()) return;
        ++mirror_recopies;
        static thread_local std::vector<std::uint8_t> title;
        title.assign(Window::kPage, 0);
        copy_readable(title.data(), va, Window::kPage);
        const std::uint8_t* gpu = slot_mapped(slot);
        const bool gpu_wrote = page_hash(gpu) != last->second, cpu_wrote = page_hash(title.data()) != last->second;
        mirror_cpu_changes += cpu_wrote;
        if (!gpu_wrote) return;
        ++mirror_overwrites;
        mirror_both += cpu_wrote;
        std::size_t differ = 0, first = Window::kPage;
        for (std::size_t i = 0; i < Window::kPage; i += 4)
            if (std::memcmp(title.data() + i, gpu + i, 4)) {
                ++differ;
                first = std::min(first, i);
            }
        if (overwritten_pages.insert(va).second && overwritten_pages.size() <= 32) {
            std::uint32_t t = 0, g = 0;
            if (first < Window::kPage) {
                std::memcpy(&t, title.data() + first, 4);
                std::memcpy(&g, gpu + first, 4);
            }
            BT_WARN("gpu markers", "mirror page 0x%llx copied again over GPU writes%s: %zu words differ from the title, "
                    "first at +0x%zx (GPU %08x, title %08x)\n", (unsigned long long)va,
                    cpu_wrote ? " (the title changed it too)" : "", differ, first, g, t);
        }
    }
    void note_mirror_copied(std::uint32_t slot) {
        if (recopy_check_on()) slot_copy_hash[slot] = page_hash(slot_mapped(slot));
    }

    // Mirror pages: the title bytes each slot was last filled from, as (VA, hash). A reference copies a page again only
    // when the title has changed it since, so what the GPU wrote there survives (sp70: 121 copies over GPU writes in
    // 48 pages, the GPU's 0xffffffff replaced by the title's stale zeros) and an unchanged page costs no VRAM write.
    std::unordered_map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>> mirror_source;
    std::uint64_t mirror_unchanged = 0;

    void copy_window_page(const SectionPage& page, std::uint32_t slot) {
        if (!page.section) {  // a mirror page: the title's own memory at that VA, zeros where none is readable
            const auto previous = mirror_source.find(slot);
            const bool holds_it = previous != mirror_source.end() && previous->second.first == page.offset;
            if (watch_path(2) && !title_written(page.offset, Window::kPage) && holds_it) {
                ++mirror_unchanged;
                return;
            }
            bootytrap::copy_heaps::note(bootytrap::copy_heaps::kMirrorChecked, page.offset, Window::kPage);
            static thread_local std::vector<std::uint8_t> title;
            title.assign(Window::kPage, 0);
            copy_readable(title.data(), page.offset, Window::kPage);
            const std::uint64_t hash = page_hash(title.data());
            if (const auto it = mirror_source.find(slot);
                it != mirror_source.end() && it->second.first == page.offset && it->second.second == hash) {
                ++mirror_unchanged;
                return;
            }
            if (recopy_check_on()) note_mirror_overwrite(page.offset, slot);
            std::memcpy(slot_mapped(slot), title.data(), Window::kPage);
            bootytrap::copy_heaps::note(bootytrap::copy_heaps::kMirrorCopied, page.offset, Window::kPage);
            mirror_source[slot] = {page.offset, hash};
            note_mirror_copied(slot);
            ++window.pages_copied;
            return;
        }
        mirror_source.erase(slot);
        std::uint64_t size = 0;
        const auto* view = static_cast<const std::uint8_t*>(rt::d3d12_xs::gpu_section_view(page.section, size));
        if (!view || page.offset + Window::kPage > size) return;
        if (section_recopy_check) note_section_overwrite(page, slot, view + page.offset);
        std::memcpy(slot_mapped(slot), view + page.offset, Window::kPage);
        if (recopy_check_on()) slot_copy_hash[slot] = page_hash(slot_mapped(slot));
        ++window.pages_copied;
    }

    // The bytes [begin, end) of a section page, written by DirectStorage, into its slot: the rest of the slot keeps what
    // the GPU wrote there
    void copy_window_bytes(const SectionPage& page, std::uint32_t slot, std::uint32_t begin, std::uint32_t end) {
        end = std::min<std::uint32_t>(end, Window::kPage);
        if (!page.section || begin >= end) return;
        std::uint64_t size = 0;
        const auto* view = static_cast<const std::uint8_t*>(rt::d3d12_xs::gpu_section_view(page.section, size));
        if (!view || page.offset + Window::kPage > size) return;
        std::memcpy(slot_mapped(slot) + begin, view + page.offset + begin, end - begin);
        ++window.pages_copied;
    }

    // DEBUG (BOOTYTRAP_GPU_MARKERS): a section page (title memory XMem maps for the GPU) copied into its slot again,
    // as DirectStorage's writes are, while the slot holds GPU writes made since its last copy: they are lost (sp107:
    // BVH node headers a pass wrote read back as the buffer's initial boxes)
    std::uint64_t section_recopies = 0, section_overwrites = 0;
    bool section_recopy_check = false;  // set around DirectStorage's re-copies: the only copy over a page in place
    std::unordered_set<std::uint64_t> overwritten_sections;
    void note_section_overwrite(const SectionPage& page, std::uint32_t slot, const std::uint8_t* title) {
        const auto last = slot_copy_hash.find(slot);
        if (last == slot_copy_hash.end()) return;
        ++section_recopies;
        const std::uint8_t* gpu = slot_mapped(slot);
        if (page_hash(gpu) == last->second) return;
        ++section_overwrites;
        std::size_t differ = 0, first = Window::kPage;
        for (std::size_t i = 0; i < Window::kPage; i += 4)
            if (std::memcmp(title + i, gpu + i, 4)) {
                ++differ;
                first = std::min(first, i);
            }
        const std::uint64_t key = reinterpret_cast<std::uint64_t>(page.section) ^ (page.offset << 1);
        if (!overwritten_sections.insert(key).second || overwritten_sections.size() > 32) return;
        std::uint64_t va = 0;
        for (const auto& [v, p] : window.bound)
            if (p.section == page.section && p.offset == page.offset) {
                va = v;
                break;
            }
        std::uint32_t t = 0, g = 0;
        if (first < Window::kPage) {
            std::memcpy(&t, title + first, 4);
            std::memcpy(&g, gpu + first, 4);
        }
        BT_WARN("gpu markers", "section page (VA 0x%llx, offset 0x%llx) copied again over GPU writes: %zu words differ "
                "from the title, first at +0x%zx (GPU %08x, title %08x)\n", (unsigned long long)va,
                (unsigned long long)page.offset, differ, first, g, t);
    }

    // DEBUG (BOOTYTRAP_GPU_MARKERS): what the GPU reads at `va` (up to the page end, at most `n` bytes into `gpu`)
    // and what the title holds there (`cpu`); the source as text. The caller holds the submit mutex.
    std::string diag_view(std::uint64_t va, std::uint32_t* gpu, std::uint32_t* cpu, std::size_t n) {
        const std::uint64_t page = va & ~(Window::kPage - 1);
        n = std::min<std::size_t>(n, std::size_t(page + Window::kPage - va));
        std::memset(gpu, 0, n);
        std::memset(cpu, 0, n);
        const auto cpu_of = [&](const SectionPage& p) {
            if (!p.section) {
                copy_readable(reinterpret_cast<std::uint8_t*>(cpu), va, n);
                return;
            }
            std::uint64_t size = 0;
            const auto* view = static_cast<const std::uint8_t*>(rt::d3d12_xs::gpu_section_view(p.section, size));
            if (view && p.offset + Window::kPage <= size) std::memcpy(cpu, view + p.offset + (va - page), n);
        };
        if (const auto it = window.direct.find(page); it != window.direct.end()) {
            // gpu_section_view has no view of slab memory (it read zeros): the title's own VA, the same memory
            copy_readable(reinterpret_cast<std::uint8_t*>(cpu), va, n);
            std::memcpy(gpu, cpu, n);  // the same bytes: the slab is what the window binds there
            return "slab page";
        }
        if (const auto it = window.bound.find(page); it != window.bound.end()) {
            cpu_of(it->second);
            if (const auto b = window.backed.find(it->second); b != window.backed.end()) {
                std::memcpy(gpu, slot_mapped(b->second.slot) + (va - page), n);
                return it->second.section ? "bound title page" : "bound mirror page";
            }
            return "bound, no slot";
        }
        const bool in_arena = page < window.arena_bound;
        if (const auto it = window.mapped.find(page); it != window.mapped.end()) {
            cpu_of(it->second);
            return in_arena ? "MAPPED TITLE PAGE NOT BOUND (GPU reads the arena)" : "MAPPED TITLE PAGE NOT BOUND (GPU reads 0)";
        }
        bool mirror = false;
        {
            std::lock_guard lock(window.mirrors_mutex);
            mirror = in_window_mirror(va);
        }
        if (mirror) {
            cpu_of({nullptr, va});
            return "MIRROR PAGE NOT BOUND";
        }
        if (va + n <= arena.size && arena.mapped) {
            if (arena_backed(va, n)) {  // takes arena.mutex
                std::memcpy(gpu, arena.mapped + va, n);
                copy_readable(reinterpret_cast<std::uint8_t*>(cpu), va, n);  // the title's memory at that VA
                return "arena";
            }
            return "ARENA NOT BACKED (GPU reads 0)";
        }
        MEMORY_BASIC_INFORMATION mbi{};
        char text[160] = "UNMAPPED (GPU reads 0), VirtualQuery failed";
        if (VirtualQuery(reinterpret_cast<void*>(va), &mbi, sizeof(mbi)))
            std::snprintf(text, sizeof(text), "UNMAPPED (GPU reads 0); host: allocation %p, region %p + 0x%llx, state 0x%lx "
                          "protect 0x%lx, XMem %d", mbi.AllocationBase, mbi.BaseAddress,
                          (unsigned long long)mbi.RegionSize, mbi.State, mbi.Protect,
                          rt::d3d12_xs::query_mapped(page, Window::kPage));
        return text;
    }

    // The slot of `page`, made (and filled) on first use; one more VA uses it.
    bool acquire_page(const SectionPage& page, std::uint32_t& slot) {
        if (const auto it = window.backed.find(page); it != window.backed.end()) {
            ++it->second.vas;
            slot = it->second.slot;
            return true;
        }
        if (!window_slot(slot)) return false;
        copy_window_page(page, slot);
        window.backed[page] = {slot, 1};
        return true;
    }

    // Whether [va, va + bytes) can be a window mirror: the window exists and the range stays in one of its buffers.
    bool window_mirror_fits(std::uint64_t va, std::uint64_t bytes) const {
        return !window.buffers.empty() && bytes && va + bytes <= window.size &&
               va / Window::kBuffer == (va + bytes - 1) / Window::kBuffer && va >= window.arena_bound;
    }
    void count_mirror_pages(std::uint64_t va, std::uint64_t bytes, int delta) {  // window.mirrors_mutex held
        for (std::uint64_t page = va & ~(Window::kPage - 1); page < va + bytes; page += Window::kPage) {
            if (delta > 0) {
                ++window.mirror_pages[page];
            } else if (const auto it = window.mirror_pages.find(page); it != window.mirror_pages.end() && !--it->second) {
                window.mirror_pages.erase(it);
            }
        }
    }
    void add_window_mirror(std::uint64_t va, std::uint64_t bytes) {
        std::lock_guard lock(window.mirrors_mutex);
        if (const auto it = window.mirrors.find(va); it != window.mirrors.end()) count_mirror_pages(va, it->second, -1);
        window.mirrors[va] = bytes;
        count_mirror_pages(va, bytes, +1);
    }
    void remove_window_mirror(std::uint64_t va) {
        std::lock_guard lock(window.mirrors_mutex);
        if (const auto it = window.mirrors.find(va); it != window.mirrors.end()) {
            count_mirror_pages(it->first, it->second, -1);
            window.mirrors_gone.push_back(*it);
            window.mirrors.erase(it);
        }
    }
    // Whether any mirror covers part of the page holding `va` (sp60: a mirror starting inside its first page was
    // missed when only the page's start was looked up, and that page was never bound).
    bool in_window_mirror(std::uint64_t va) {  // window.mirrors_mutex held
        return window.mirror_pages.count(va & ~(Window::kPage - 1)) != 0;
    }
    // Whether the title has CPU memory it could have written in the page at `page`.
    static bool title_cpu_page(std::uint64_t page) {
        const int mapped = rt::d3d12_xs::query_mapped(page, Window::kPage);
        if (mapped >= 0) return mapped == 1;  // inside XMem's reservations, its own records answer
        MEMORY_BASIC_INFORMATION mbi{};
        for (std::uint64_t at = page; at < page + Window::kPage;) {
            if (!VirtualQuery(reinterpret_cast<void*>(at), &mbi, sizeof(mbi))) return false;
            if (mbi.State == MEM_COMMIT && mbi.Protect && !(mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD))) return true;
            const std::uint64_t next = reinterpret_cast<std::uint64_t>(mbi.BaseAddress) + mbi.RegionSize;
            if (next <= at) return false;
            at = next;
        }
        return false;
    }

    // One VA fewer uses `page`'s slot; the last one frees it after the quarantine.
    void release_page(const SectionPage& page) {
        const auto it = window.backed.find(page);
        if (it == window.backed.end()) return;
        if (--it->second.vas) return;
        window.quarantine.push_back({window.flushes, it->second.slot});
        window.backed.erase(it);
    }

    // Binds the page changes since the last call (queue slot 31's and XMem's) into the window on `queue`; the
    // caller holds the submit mutex. Returns the progress value a submit waits for.
    std::uint64_t flush_window(VkQueue queue) {
        auto& vk = context->vk;
        bool hazard = false;  // set below: the page changes include a slot-31 remap the console idles the GPU for
        const auto bind = [&](const std::map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>>& pages) {
            std::vector<std::vector<VkSparseMemoryBind>> per_buffer(window.buffers.size());
            for (const auto& [va, backing] : pages) {
                const std::size_t k = std::size_t(va / Window::kBuffer);
                const VkDeviceSize at = va % Window::kBuffer;
                auto& binds = per_buffer[k];
                if (!binds.empty()) {
                    auto& last = binds.back();
                    if (last.resourceOffset + last.size == at && last.memory == backing.first &&
                        (!last.memory || last.memoryOffset + last.size == backing.second)) {
                        last.size += Window::kPage;
                        continue;
                    }
                }
                binds.push_back({at, Window::kPage, backing.first, backing.second, 0});
            }
            std::vector<VkSparseBufferMemoryBindInfo> infos;
            for (std::size_t k = 0; k < per_buffer.size(); ++k)
                if (!per_buffer[k].empty())
                    infos.push_back({window.buffers[k], std::uint32_t(per_buffer[k].size()), per_buffer[k].data()});
            if (infos.empty()) return;
            const std::uint64_t signal = window.value + 1;
            std::vector<VkSemaphore> wait_semaphores;
            std::vector<std::uint64_t> wait_values;
            if (window.value) {
                wait_semaphores.push_back(window.progress);
                wait_values.push_back(window.value);
            }
            // CopyPageMappingsBatchX without NO_HAZARD: every queue's earlier work finishes on the old mapping first
            if (hazard)
                for (const auto& [semaphore, value] : context->last_submitted_locked()) {
                    wait_semaphores.push_back(semaphore);
                    wait_values.push_back(value);
                    ++window.hazard_waits;
                }
            VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
            timeline.waitSemaphoreValueCount = std::uint32_t(wait_values.size());
            timeline.pWaitSemaphoreValues = wait_values.data();
            timeline.signalSemaphoreValueCount = 1;
            timeline.pSignalSemaphoreValues = &signal;
            VkBindSparseInfo sparse{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, &timeline};
            sparse.waitSemaphoreCount = std::uint32_t(wait_semaphores.size());
            sparse.pWaitSemaphores = wait_semaphores.data();
            sparse.bufferBindCount = std::uint32_t(infos.size());
            sparse.pBufferBinds = infos.data();
            sparse.signalSemaphoreCount = 1;
            sparse.pSignalSemaphores = &window.progress;
            const VkResult result = vk.vkQueueBindSparse(queue, 1, &sparse, VK_NULL_HANDLE);
            ++window.bind_calls;
            if (result == VK_SUCCESS) {
                window.value = signal;
            } else {
                ++window.failed;
                if (result == VK_ERROR_DEVICE_LOST) context->mark_device_lost();
                static std::atomic<int> logged{0};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
                    BT_DEBUG("d3d12", "GPU window: vkQueueBindSparse of %zu pages failed (%d)\n",
                                 pages.size(), int(result));
            }
        };
        std::map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>> heap_pages;
        {
            std::vector<std::tuple<std::uint64_t, VkDeviceMemory, VkDeviceSize>> heap_binds;
            {
                std::lock_guard lock(window.heap_binds_mutex);
                heap_binds.swap(window.heap_binds);
            }
            for (const auto& [va, memory, offset] : heap_binds) {
                if (memory) {
                    window.title_pages.insert(va);
                    heap_pages[va] = {memory, offset};
                } else {
                    window.title_pages.erase(va);
                    std::lock_guard lock(arena.mutex);
                    heap_pages[va] = arena_backing(va);
                }
            }
        }
        if (arena.lazy) {
            std::vector<std::size_t> chunks;
            {
                std::lock_guard lock(arena.mutex);
                chunks.swap(arena.unbound_chunks);
            }
            std::map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>> chunk_pages;
            for (const std::size_t k : chunks) {
                const VkDeviceSize at = VkDeviceSize(k) * Arena::kChunk;
                const VkDeviceSize end = std::min(at + Arena::kChunk, window.arena_bound);
                for (VkDeviceSize va = at; va < end; va += Window::kPage)
                    if (!window.title_pages.count(va)) chunk_pages[va] = {arena.chunks[k], va - at};
            }
            bind(chunk_pages);
        }
        bind(heap_pages);
        if (window.arena_pending && !arena.lazy) {
            window.arena_pending = false;
            std::map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>> arena_pages;
            // One entry per page coalesces into one bind; the map keeps the code path single.
            for (VkDeviceSize va = 0; va < window.arena_bound; va += Window::kPage)
                arena_pages[va] = {arena.memory, va};
            bind(arena_pages);
        }
        ++window.flushes;
        window.events.clear();
        rt::d3d12_xs::take_gpu_page_events(window.events);
        for (const auto& e : window.events) hazard = hazard || e.hazard;
        if (hazard && (++window.hazard_binds & (window.hazard_binds - 1)) == 0)
            BT_INFO("d3d12", "GPU window: %llu slot-31 remaps bound after all earlier GPU work (%llu queue waits)\n",
                    (unsigned long long)window.hazard_binds, (unsigned long long)window.hazard_waits);
        std::map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>> pages;  // the last change of each page
        // Where a VA goes when no title page is bound there: the arena's chunk below its end, else nothing.
        const auto fallback = [&](std::uint64_t va) -> std::pair<VkDeviceMemory, VkDeviceSize> {
            if (va >= window.arena_bound) return {VK_NULL_HANDLE, 0};
            std::lock_guard lock(arena.mutex);
            return arena_backing(va);
        };
        const auto unbind = [&](std::uint64_t va) {
            const auto it = window.bound.find(va);
            if (it == window.bound.end()) return;
            release_page(it->second);
            window.bound.erase(it);
            if (va < window.arena_bound) window.title_pages.erase(va);
            {
                std::lock_guard lock(window.bound_mutex);
                window.bound_pages.erase(va);
            }
            pages[va] = fallback(va);
        };
        std::unordered_set<std::uint64_t> referenced;
        for (const auto& e : window.events) {
            if (e.slab && e.va != ~std::uint64_t(0)) {
                if (e.va % Window::kPage || e.va >= window.size) {
                    static std::atomic<int> logged{0};
                    if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
                        BT_WARN("d3d12", "GPU window: slab page at 0x%llx is outside it\n",
                                static_cast<unsigned long long>(e.va));
                    continue;
                }
                unbind(e.va);
                window.mapped.erase(e.va);
                if (e.section) {
                    const auto memory = reinterpret_cast<VkDeviceMemory>(e.section);
                    window.direct[e.va] = {memory, e.offset};
                    pages[e.va] = {memory, e.offset};
                    if (e.va < window.arena_bound) window.title_pages.insert(e.va);
                    std::lock_guard lock(window.bound_mutex);
                    window.bound_pages.insert(e.va);
                    ++window.direct_bound;
                } else if (window.direct.erase(e.va)) {
                    if (e.va < window.arena_bound) window.title_pages.erase(e.va);
                    {
                        std::lock_guard lock(window.bound_mutex);
                        window.bound_pages.erase(e.va);
                    }
                    pages[e.va] = fallback(e.va);
                }
                continue;
            }
            if (e.va == ~std::uint64_t(0)) {  // DirectStorage wrote the page: its copy, if it has one, follows
                if (const auto it = window.backed.find({e.section, e.offset}); it != window.backed.end()) {
                    if (e.begin == 0 && e.end >= Window::kPage) {
                        section_recopy_check = recopy_check_on();
                        copy_window_page({e.section, e.offset}, it->second.slot);
                        section_recopy_check = false;
                    } else {
                        copy_window_bytes({e.section, e.offset}, it->second.slot, e.begin, e.end);
                    }
                }
                continue;
            }
            if (e.va % Window::kPage || e.va >= window.size) {
                static std::atomic<int> logged{0};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
                    BT_DEBUG("d3d12", "GPU window: page 0x%llx is outside it\n", static_cast<unsigned long long>(e.va));
                continue;
            }
            if (const auto d = window.direct.find(e.va); d != window.direct.end()) {  // slab memory bound there
                if (!e.section) continue;  // not slot 31's page to unmap
                window.direct.erase(d);
                if (e.va < window.arena_bound) window.title_pages.erase(e.va);
            }
            unbind(e.va);  // a remap or an unmap ends what was bound there
            if (e.section) {
                window.mapped[e.va] = {e.section, e.offset};
                ++window.pages_bound;
                if (window.bind_all) referenced.insert(e.va);
            } else {
                window.mapped.erase(e.va);
                ++window.pages_unbound;
            }
        }
        // The mapped pages submissions read since the last flush get their copy and their bind; mirror pages are
        // copied again at every reference (the title writes them on the CPU).
        {
            std::unordered_set<std::uint64_t> taken;
            take_pending_references(taken);
            referenced.merge(taken);
        }
        std::lock_guard mirrors_lock(window.mirrors_mutex);
        for (const auto& [start, bytes] : window.mirrors_gone)
            for (std::uint64_t va = start & ~(Window::kPage - 1); va < start + bytes; va += Window::kPage)
                if (const auto it = window.bound.find(va); it != window.bound.end() && !it->second.section) unbind(va);
        window.mirrors_gone.clear();
        if (window.flushes % 512 == 0) {
            if (recopy_check_on() && mirror_recopies && window.flushes % 4096 == 0)
                BT_WARN("gpu markers", "mirror references kept as they were (title unchanged): %llu; recopies: %llu; "
                        "%llu over GPU writes (%llu of them changed by the title too) in %zu pages; %llu changed by the "
                        "title\n", (unsigned long long)mirror_unchanged, (unsigned long long)mirror_recopies,
                        (unsigned long long)mirror_overwrites, (unsigned long long)mirror_both,
                        overwritten_pages.size(), (unsigned long long)mirror_cpu_changes);
            if (window.direct_bound && window.flushes % 4096 == 0)
                BT_INFO("d3d12", "GPU window: %zu slab pages bound now (%llu MiB), %zu slot pages\n",
                        window.direct.size(), static_cast<unsigned long long>(window.direct.size() >> 4),
                        window.bound.size());
            if (window.cpu_pages_bound && window.flushes % 4096 == 0)
                BT_INFO("d3d12", "GPU window: %zu title CPU pages bound as mirror pages now (%llu bound in all)\n",
                        window.cpu_pages.size(), static_cast<unsigned long long>(window.cpu_pages_bound));
            window.cpu_unreadable.clear();
            for (auto it = window.cpu_pages.begin(); it != window.cpu_pages.end();) {
                if (window.flushes - it->second > Window::kCpuPageIdle) {
                    const std::uint64_t va = it->first;
                    it = window.cpu_pages.erase(it);
                    if (const auto b = window.bound.find(va); b != window.bound.end() && !b->second.section) unbind(va);
                } else {
                    ++it;
                }
            }
        }
        for (const std::uint64_t va : referenced) {
            if (va >= window.size || window.direct.count(va)) continue;
            if (const auto it = window.bound.find(va); it != window.bound.end()) {
                if (!it->second.section) {
                    if (const auto b = window.backed.find(it->second); b != window.backed.end()) {
                        recopy_check = true;
                        copy_window_page(it->second, b->second.slot);
                        recopy_check = false;
                    }
                    if (const auto c = window.cpu_pages.find(va); c != window.cpu_pages.end()) c->second = window.flushes;
                }
                continue;
            }
            SectionPage page;
            if (const auto it = window.mapped.find(va); it != window.mapped.end()) {
                page = it->second;
            } else if (in_window_mirror(va)) {
                page = {nullptr, va};
            } else if (va >= window.arena_bound && !window.cpu_unreadable.count(va)) {
                if (!title_cpu_page(va)) {
                    window.cpu_unreadable.insert(va);
                    continue;
                }
                page = {nullptr, va};
                window.cpu_pages[va] = window.flushes;
                ++window.cpu_pages_bound;
            } else {
                continue;
            }
            std::uint32_t slot = 0;
            const bool fresh = !window.backed.count(page);
            if (!acquire_page(page, slot)) continue;
            if (!page.section && !fresh) {
                recopy_check = true;
                copy_window_page(page, slot);
                recopy_check = false;
            }
            window.bound[va] = page;
            if (va < window.arena_bound) window.title_pages.insert(va);
            {
                std::lock_guard lock(window.bound_mutex);
                window.bound_pages.insert(va);
            }
            pages[va] = slot_backing(slot);
        }
        if (!pages.empty()) bind(pages);
        flush_image_binds(queue);
        return window.value;
    }

    // The shared render targets' binds (window.image_binds) on the window's queue and timeline, so a submission that
    // waits for the window's progress finds them bound
    void flush_image_binds(VkQueue queue) {
        std::vector<Window::ImageBinds> pending;
        {
            std::lock_guard lock(window.image_binds_mutex);
            pending.swap(window.image_binds);
        }
        if (pending.empty()) return;
        std::vector<VkSparseImageOpaqueMemoryBindInfo> infos;
        for (const auto& p : pending) infos.push_back({p.image, std::uint32_t(p.binds.size()), p.binds.data()});
        const std::uint64_t wait = window.value, signal = window.value + 1;
        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timeline.waitSemaphoreValueCount = wait ? 1 : 0;
        timeline.pWaitSemaphoreValues = &wait;
        timeline.signalSemaphoreValueCount = 1;
        timeline.pSignalSemaphoreValues = &signal;
        VkBindSparseInfo sparse{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, &timeline};
        sparse.waitSemaphoreCount = wait ? 1 : 0;
        sparse.pWaitSemaphores = &window.progress;
        sparse.imageOpaqueBindCount = std::uint32_t(infos.size());
        sparse.pImageOpaqueBinds = infos.data();
        sparse.signalSemaphoreCount = 1;
        sparse.pSignalSemaphores = &window.progress;
        const VkResult result = context->vk.vkQueueBindSparse(queue, 1, &sparse, VK_NULL_HANDLE);
        ++window.bind_calls;
        if (result == VK_SUCCESS) {
            window.value = signal;
        } else {
            ++window.failed;
            if (result == VK_ERROR_DEVICE_LOST) context->mark_device_lost();
            BT_WARN("d3d12", "shared render targets: vkQueueBindSparse of %zu images failed (%d)\n", pending.size(),
                    int(result));
        }
    }

    bool tiles_share_arena() const { return (sparse_buffer_memory_types & (1u << arena.memory_type)) != 0; }

    VkBufferCreateInfo sparse_buffer_info(VkDeviceSize bytes) const {
        VkBufferCreateInfo result{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        result.size = bytes;
        result.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                       VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
        result.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                       VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                       VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        if (info.conditional_rendering) result.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
        // D3D12 reserved buffers are visible to DIRECT, COPY and COMPUTE queues without exposing Vulkan
        // queue-family ownership. Their tile bindings and accesses may use distinct families, so match the
        // CONCURRENT sharing policy used for ordinary buffers and the GPU address arena.
        share(result);
        return result;
    }

    // What an arena range holds, for the high-water report (D3D-55).
    enum ArenaUse { arena_buffer, arena_descriptor_heap, arena_shader, arena_heap };
    static constexpr const char* kArenaUseNames[4] = {"buffer", "descriptor heap", "shader", "heap"};

    bool in_runtime_block(VkDeviceSize start, VkDeviceSize bytes) const {
        for (const auto& [offset, size] : arena.runtime)
            if (start < offset + size && start + bytes > offset) return true;
        return false;
    }

    // With arena.mutex held: every chunk of [start, start + bytes) has memory (a lazy arena; a full one always has).
    bool ensure_backed(VkDeviceSize start, VkDeviceSize bytes) {
        if (!arena.lazy) return true;
        if (!bytes) return true;
        auto& vk = context->vk;
        for (std::size_t k = start / Arena::kChunk; k <= (start + bytes - 1) / Arena::kChunk && k < arena.chunks.size(); ++k) {
            if (arena.chunks[k]) continue;
            const VkDeviceSize at = VkDeviceSize(k) * Arena::kChunk;
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocate.allocationSize = std::min(Arena::kChunk, arena.size - at);
            allocate.memoryTypeIndex = arena.memory_type;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            {
                const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::arena);
                if (vk.vkAllocateMemory(info.device, &allocate, nullptr, &memory) != VK_SUCCESS) memory = VK_NULL_HANDLE;
            }
            VkMemoryMapPlacedInfoEXT placed{VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT};
            placed.pPlacedAddress = arena.mapped + at;
            VkMemoryMapInfoKHR map{VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &placed};
            map.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
            map.memory = memory;
            map.size = VK_WHOLE_SIZE;
            void* mapped = nullptr;
            if (!memory || !vk.vkMapMemory2KHR || vk.vkMapMemory2KHR(info.device, &map, &mapped) != VK_SUCCESS ||
                mapped != arena.mapped + at) {
                if (memory) vk.vkFreeMemory(info.device, memory, nullptr);
                static std::atomic<int> said{0};
                if (said.fetch_add(1, std::memory_order_relaxed) < 8)
                    BT_WARN("d3d12", "GPU address arena: chunk %zu could not be backed\n", k);
                return false;
            }
            arena.chunks[k] = memory;
            arena.unbound_chunks.push_back(k);
        }
        return true;
    }

    // Whether [va, va + bytes) can be read through arena.mapped (a lazy arena's chunks without memory fault).
    bool arena_backed(VkDeviceSize va, VkDeviceSize bytes) {
        if (!arena.lazy) return true;
        if (!bytes || va + bytes > arena.size) return false;
        std::lock_guard lock(arena.mutex);
        for (std::size_t k = va / Arena::kChunk; k <= (va + bytes - 1) / Arena::kChunk; ++k)
            if (!arena.chunks[k]) return false;
        return true;
    }

    // The chunk memory that backs arena offset `va`, and `va`'s offset in it; null when it has none.
    std::pair<VkDeviceMemory, VkDeviceSize> arena_backing(VkDeviceSize va) const {
        if (!arena.lazy) return {arena.memory, va};
        const std::size_t k = std::size_t(va / Arena::kChunk);
        if (k >= arena.chunks.size() || !arena.chunks[k]) return {VK_NULL_HANDLE, 0};
        return {arena.chunks[k], va - VkDeviceSize(k) * Arena::kChunk};
    }

    // A range whose VA the title chose (a title-placed buffer or title page mirrored in the arena): it is the title's
    // wherever it lies outside the layer's own blocks, which the title's allocator can never hand out. False inside
    // one (not title memory), or outside the arena.
    bool arena_reserve(VkDeviceSize start, VkDeviceSize bytes) {
        if (!bytes || start > arena.size || bytes > arena.size - start) return false;
        std::lock_guard lock(arena.mutex);
        if (in_runtime_block(start, bytes)) return false;
        if (!ensure_backed(start, bytes)) return false;
        arena.peak_end = std::max(arena.peak_end, start + bytes);
        return true;
    }

    // The layer's arena ranges come from process address space it reserves, so no title VA ever lands on them (a
    // runtime range at a title VA hid the title's bytes there: the UI's vertex and index buffers read the layer's
    // shader code and drew as giant flat shapes). Free regions inside the arena, highest first, up to `want` bytes.
    void reserve_runtime_blocks(VkDeviceSize want) {
        constexpr VkDeviceSize kGranule = 64 * 1024;
        VkDeviceSize got = 0;
        std::vector<std::pair<VkDeviceSize, VkDeviceSize>> free_regions;
        for (VkDeviceSize at = kArenaReserved; at < arena.size;) {
            MEMORY_BASIC_INFORMATION mbi{};
            if (!VirtualQuery(reinterpret_cast<void*>(at), &mbi, sizeof(mbi))) break;
            const VkDeviceSize base = reinterpret_cast<VkDeviceSize>(mbi.BaseAddress);
            const VkDeviceSize end = std::min<VkDeviceSize>(base + mbi.RegionSize, arena.size);
            if (mbi.State == MEM_FREE) {
                const VkDeviceSize b = (std::max(base, at) + kGranule - 1) / kGranule * kGranule;
                const VkDeviceSize e = end / kGranule * kGranule;
                if (e > b && e - b >= (1u << 20)) free_regions.push_back({b, e - b});
            }
            if (end <= at) break;
            at = end;
        }
        for (auto it = free_regions.rbegin(); it != free_regions.rend() && got < want; ++it) {
            const VkDeviceSize size = std::min(it->second, want - got);
            const VkDeviceSize offset = it->first + it->second - size;  // the top of the region
            if (!VirtualAlloc(reinterpret_cast<void*>(offset), size, MEM_RESERVE, PAGE_NOACCESS)) continue;
            arena.runtime.push_back({offset, size});
            BT_INFO("d3d12", "GPU address arena: layer range [0x%llx, 0x%llx)\n", (unsigned long long)offset,
                         (unsigned long long)(offset + size));
            arena.free[offset] = size;
            got += size;
        }
        BT_INFO("d3d12", "GPU address arena: %llu MiB of process address space reserved for the layer's "
                     "own ranges in %zu block(s)\n", (unsigned long long)(got >> 20), arena.runtime.size());
    }

    // A zero-size range is refused: it would share its offset with the next range, and its release would collide
    // with that range's free entry. The fit test cannot wrap: free blocks lie inside the arena (below 4 GiB).
    bool arena_allocate(VkDeviceSize bytes, VkDeviceSize alignment, VkDeviceSize& out, ArenaUse use) {
        if (!bytes || bytes > arena.size) return false;
        std::lock_guard lock(arena.mutex);
        for (auto it = arena.free.begin(); it != arena.free.end(); ++it) {
            VkDeviceSize start = (it->first + alignment - 1) / alignment * alignment;
            const VkDeviceSize end = it->first + it->second;
            // A heap's tiles name one memory object (TileHeapAllocation): in a lazy arena it stays inside one chunk.
            if (arena.lazy && use == arena_heap && bytes <= Arena::kChunk &&
                start / Arena::kChunk != (start + bytes - 1) / Arena::kChunk)
                start = (start / Arena::kChunk + 1) * Arena::kChunk;
            if (start >= end || bytes > end - start) continue;
            if (arena.lazy && use == arena_heap && bytes > Arena::kChunk) break;
            if (!ensure_backed(start, bytes)) break;
            const VkDeviceSize block = it->first;
            arena.free.erase(it);
            if (start > block) arena.free[block] = start - block;
            if (start + bytes < end) arena.free[start + bytes] = end - (start + bytes);
            out = start;
            ++arena.allocations;
            arena.in_use += bytes;
            arena.peak_in_use = std::max(arena.peak_in_use, arena.in_use);
            arena.peak_end = std::max(arena.peak_end, start + bytes);
            arena.use_in_use[use] += bytes;
            arena.use_peak[use] = std::max(arena.use_peak[use], arena.use_in_use[use]);
            if (arena.log)
                BT_INFO("d3d12", "arena %s VA 0x%llx + 0x%llx\n", kArenaUseNames[use],
                             (unsigned long long)start, (unsigned long long)bytes);
            return true;
        }
        ++arena.failures;
        if (arena.log)
            BT_INFO("d3d12", "arena %s: no room for 0x%llx bytes\n", kArenaUseNames[use],
                         (unsigned long long)bytes);
        return false;
    }

    // A console VA outside the arena (an upload or readback buffer: its device address minus heap_base).
    void log_va(const char* what, std::uint64_t va, VkDeviceSize bytes) {
        if (arena.log)
            BT_INFO("d3d12", "%s VA 0x%llx + 0x%llx (outside the arena)\n", what,
                         (unsigned long long)va, (unsigned long long)bytes);
    }

    // Printed once at device release, so a run reports the size the arena needs.
    void report_arena() {
        std::lock_guard lock(arena.mutex);
        if (!arena.size) return;
        const double mib = 1.0 / (1 << 20);
        BT_INFO("d3d12", "GPU address arena: peak end %.1f of %.1f MiB (%.1f%%), peak live %.1f MiB "
                     "(buffers %.1f, descriptor heaps %.1f, shaders %.1f, heaps %.1f), %llu allocations, %llu refused\n",
                     arena.peak_end * mib, arena.size * mib, 100.0 * double(arena.peak_end) / double(arena.size),
                     arena.peak_in_use * mib, arena.use_peak[arena_buffer] * mib,
                     arena.use_peak[arena_descriptor_heap] * mib, arena.use_peak[arena_shader] * mib,
                     arena.use_peak[arena_heap] * mib,
                     (unsigned long long)arena.allocations, (unsigned long long)arena.failures);
    }

    void arena_release(VkDeviceSize offset, VkDeviceSize bytes, ArenaUse use) {
        if (!bytes) return;
        std::lock_guard lock(arena.mutex);
        if (!in_runtime_block(offset, bytes)) return;  // a title range (arena_reserve): never layer space
        if (arena.log)
            BT_INFO("d3d12", "arena %s VA 0x%llx + 0x%llx released\n", kArenaUseNames[use],
                         (unsigned long long)offset, (unsigned long long)bytes);
        arena.in_use -= bytes;
        arena.use_in_use[use] -= bytes;
        auto it = arena.free.emplace(offset, bytes).first;
        if (auto next = std::next(it); next != arena.free.end() && it->first + it->second == next->first) {
            it->second += next->second;
            arena.free.erase(next);
        }
        if (it != arena.free.begin()) {
            if (auto previous = std::prev(it); previous->first + previous->second == it->first) {
                previous->second += it->second;
                arena.free.erase(it);
            }
        }
    }

    // The translator's output, loaded on first use.
    std::mutex library_mutex;
    bool library_tried = false;
    bootytrap::ShaderLibrary shader_library;

    const bootytrap::ShaderLibrary* library() {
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

    bool depth_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }

    bool color_attachment_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
    }

    bool storage_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    }

    bool sampled_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    }

    // Whether the GPU needs and supports backing R9G9B9E5_SHAREDEXP UAV textures with a mutable R32_UINT image.
    bool probe_r9g9b9e5_uav_emulation() const {
        return !storage_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) && r32_uint_lists_e5();
    }

    // Whether a storage R32_UINT image can be mutable with sampled E5B9G9R9 views.
    bool r32_uint_lists_e5() const {
        if (!image_format_properties2 || !storage_usable(VK_FORMAT_R32_UINT) ||
            !sampled_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))
            return false;
        constexpr VkFormat view_formats[2] = {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
        VkImageFormatListCreateInfo list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
        list.viewFormatCount = 2;
        list.pViewFormats = view_formats;
        VkPhysicalDeviceImageFormatInfo2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &list};
        query.format = VK_FORMAT_R32_UINT;
        query.type = VK_IMAGE_TYPE_2D;
        query.tiling = VK_IMAGE_TILING_OPTIMAL;
        query.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        query.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        VkImageFormatProperties2 props{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
        return image_format_properties2(info.physical, &query, &props) == VK_SUCCESS;
    }

    // The limits apply to this exact combination of format, type, tiling, usage, create flags and pNext format list.
    HRESULT check_image_support(const VkImageCreateInfo& create) const {
        VkImageFormatProperties limits{};
        VkResult result = VK_ERROR_FORMAT_NOT_SUPPORTED;
        if (image_format_properties2) {
            VkPhysicalDeviceImageFormatInfo2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2};
            query.pNext = create.pNext;
            query.format = create.format;
            query.type = create.imageType;
            query.tiling = create.tiling;
            query.usage = create.usage;
            query.flags = create.flags;
            VkImageFormatProperties2 props{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
            result = image_format_properties2(info.physical, &query, &props);
            limits = props.imageFormatProperties;
        } else {
            result = image_format_properties(info.physical, create.format, create.imageType, create.tiling,
                                             create.usage, create.flags, &limits);
        }
        if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) return E_INVALIDARG;
        if (result == VK_ERROR_OUT_OF_HOST_MEMORY || result == VK_ERROR_OUT_OF_DEVICE_MEMORY) return E_OUTOFMEMORY;
        if (result != VK_SUCCESS) return E_FAIL;
        if (create.extent.width > limits.maxExtent.width || create.extent.height > limits.maxExtent.height ||
            create.extent.depth > limits.maxExtent.depth || create.mipLevels > limits.maxMipLevels ||
            create.arrayLayers > limits.maxArrayLayers || !(limits.sampleCounts & create.samples))
            return E_INVALIDARG;
        return S_OK;
    }

    // D3D12_OPTIONS1's wave facts, from the physical device: which subgroup operations exist and what wave sizes it
    // can run. Zeros and false when the device cannot be asked, which the query then reports as unsupported.
    // Read once: std::call_once makes a concurrent first caller wait until the facts are complete.
    const SubgroupFacts& subgroup_facts() {
        std::call_once(subgroups_once, [this] { read_subgroup_facts(); });
        return subgroups;
    }
    void read_subgroup_facts() {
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

    // The device's mesh-shader limits (output vertices and primitives, workgroup size), for mesh PSO creation.
    const VkPhysicalDeviceMeshShaderPropertiesEXT& mesh_limits() {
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

    // Integer sampled images need not support multisampling. Pick a supported count for the
    // zero image in the corresponding set-0 bindings; one means that class is unavailable.
    VkSampleCountFlagBits ms_fallback_samples(VkFormat format) const {
        VkImageFormatProperties props{};
        constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (image_format_properties(info.physical, format, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                    usage, 0, &props) == VK_SUCCESS) {
            for (UINT count = D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT; count > 1; count >>= 1)
                if (props.sampleCounts & count) return VkSampleCountFlagBits(count);
        }
        return VK_SAMPLE_COUNT_1_BIT;
    }

    // The format a texture description is created with, D24S8 and R9G9B9E5 UAV fallbacks included.
    Format texture_format(const D3D12_RESOURCE_DESC& desc) const {
        if (!xr_bias_compatible(desc)) return {};
        if (desc.Format == DXGI_FORMAT_A8_UNORM) {
            // The console title makes A8_UNORM textures the PC runtime would refuse (the retail executable's RVA
            // 0x34413f asks for one and stops when the size is refused). They are stored as R8_UNORM like the 2D
            // shader-resource ones; a depth-stencil or multisampled one is still refused.
            if (desc.SampleDesc.Count != 1 || (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) return {};
            // Shader views swizzle R into alpha and render targets draw through A8_UNORM_KHR views (CreateRenderTargetView);
            // only a UAV writes R8 as it is.
            if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
                log_once("A8_UNORM UAV texture stored as R8_UNORM; its alpha writes land in R; resource flags",
                         int(desc.Flags));
        }
        if (desc.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) {
            if ((desc.SampleDesc.Count != 1 && (!(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
                                               (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))) ||
                (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)))
                return {};
            if ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) &&
                (!color_attachment_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) ||
                 ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
                  !storage_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))))
                return {};
            if ((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && r9g9b9e5_uav_emulated) {
                log_once("R9G9B9E5_SHAREDEXP UAV unavailable natively, using mutable R32_UINT; format", desc.Format);
                return {VK_FORMAT_R32_UINT, VK_IMAGE_ASPECT_COLOR_BIT, false, false, false, true};
            }
        }
        if (rgb96_refused(desc)) {
            if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
                log_once("96-bit (R32G32B32) render targets not supported; format", desc.Format);
            return {};
        }
        // The host runtime refuses typed B8G8R8X8 with unordered access (its typeless family is accepted): the
        // BGRA8 image could take storage writes, but D3D12 has no typed UAV for these formats.
        if (alpha_unused(desc.Format) && desc.Format != DXGI_FORMAT_B8G8R8X8_TYPELESS &&
            (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
            log_once("B8G8R8X8 textures cannot allow unordered access; format", desc.Format);
            return {};
        }
        Format format = texture_storage_format(desc.Format, desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        if (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && (format.aspects & VK_IMAGE_ASPECT_DEPTH_BIT))
            return {};
        format.d24 = format.format == VK_FORMAT_D24_UNORM_S8_UINT;  // native or not: clears are quantised
        if (format.format == VK_FORMAT_D24_UNORM_S8_UINT && !depth_usable(format.format)) {
            log_once("depth-stencil texture stored as D32_SFLOAT_S8_UINT (no D24_UNORM_S8_UINT here); DXGI format", desc.Format);
            format.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
            format.d24_as_float = true;
        }
        if (format.format == VK_FORMAT_D16_UNORM_S8_UINT && !depth_usable(format.format)) {
            log_once("depth-stencil texture stored as D32_SFLOAT_S8_UINT (no D16_UNORM_S8_UINT here); DXGI format", desc.Format);
            format.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
        }
        return format;
    }

    // The memory an image made from `create` needs, or false if the device can't make that image.
    bool memory_requirements(const VkImageCreateInfo& create, VkMemoryRequirements& out) const {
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

    // Set 0 of the translated shaders (vulkan_bindless.h, docs section 3.4) and what has been put in it. A shader
    // finds a T# or S# by its bytes (the descriptor hash table), so one entry serves every heap slot that holds
    // those bytes: a copied descriptor needs nothing more. An image's entries live until its texture is
    // destroyed, samplers until the device is.
    struct ImageEntry {
        bootytrap::ImageDimension dimension;
        std::uint32_t index;
        VkImageView sampled;
        VkImageView storage;  // the same range without a component mapping, for the storage bindings; or null
        std::uint64_t address;
        VkImageView storage64 = VK_NULL_HANDLE;  // R64_UINT view of an R32G32_UINT storage view: 64-bit atomics
    };
    std::unique_ptr<bootytrap::BindlessSet> bindless;
    std::mutex descriptor_mutex;  // the set and the containers below
    // vkDeviceWaitIdle calls made for the bindless set (none, unless BOOTYTRAP_BINDLESS_IDLE_WAIT restores the old wait).
    std::atomic<std::uint64_t> bindless_idle_waits{0};
    bool bindless_legacy_idle = false;
    std::atomic<bool> bindless_cap_logged{false};
    std::map<bootytrap::DescriptorKey, ImageEntry> image_entries;
    std::multimap<std::uint64_t, bootytrap::DescriptorKey> image_keys;  // by the texture's address
    std::vector<ImageEntry> replaced_images;  // kept until their texture goes: work in flight may still use them
    std::map<bootytrap::DescriptorKey, VkSampler> sampler_entries;
    struct CustomBorderColor {
        bool is_int = false;
        VkClearColorValue value{};
        bool operator==(const CustomBorderColor& o) const {
            return is_int == o.is_int && std::memcmp(&value, &o.value, sizeof(value)) == 0;
        }
    };
    std::vector<CustomBorderColor> border_color_table;

    std::uint32_t register_border_color(bool is_int, const void* components) {
        std::lock_guard lock(descriptor_mutex);
        CustomBorderColor entry{};
        entry.is_int = is_int;
        std::memcpy(&entry.value, components, sizeof(entry.value));
        for (std::size_t i = 0; i < border_color_table.size(); ++i) {
            if (border_color_table[i] == entry) return std::uint32_t(i);
        }
        if (border_color_table.size() >= 4000) {
            log_once("custom sampler border colour table is full (4000 entries); clamping index",
                     int(border_color_table.size()));
            return 3999;
        }
        const std::uint32_t idx = std::uint32_t(border_color_table.size());
        border_color_table.push_back(entry);
        return idx;
    }
    // A T# names a texture by an address of its own: above 4 GiB, which the GPU address arena for buffers (docs
    // section 3.3) stays below, and 256 bytes apart (the T# keeps addresses in 256-byte units). Nothing
    // dereferences it.
    std::atomic<std::uint64_t> next_image_address{std::uint64_t(1) << 32};

    // 0 float, 1 unsigned integer, 2 signed integer: which of the three storage-image arrays a view belongs in.
    static int numeric_class(VkFormat format) {
        switch (format) {
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 1;
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32A32_SINT: return 2;
        default: return 0;
        }
    }

    void release(const ImageEntry& entry) {  // descriptor_mutex held
        const std::uint64_t slot_handle =
            (static_cast<std::uint64_t>(entry.dimension) << 32) | static_cast<std::uint64_t>(entry.index);
        context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::bindless_slot, slot_handle);
        context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::image_view, entry.sampled);
        if (entry.storage) context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::image_view, entry.storage);
        if (entry.storage64)
            context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::image_view, entry.storage64);
    }

    // Gives the T# `words` a view in set 0 and an entry in the hash table, unless it has them. `storage`: shaders
    // write through it too (an unordered-access view), so it also goes into the storage arrays, which are
    // shorter. False when set 0 cannot show the image; the descriptor then finds the fallback at index 0.
    bool bind_image(const bootytrap::gfx10::ImageWords& words, const bootytrap::gfx10::Image& image, VkImage vk_image,
                    VkFormat image_format, VkImageAspectFlags aspects, bool storage,
                    bool allow_channel_cast = false, bool r9g9b9e5_as_r32_uint = false, bool e5_views = false) {
        namespace g = bootytrap::gfx10;
        std::lock_guard lock(descriptor_mutex);
        if (!bindless) return false;
        const auto existing = image_entries.find(words);
        if (existing != image_entries.end() && (existing->second.storage || !storage)) return true;

        bootytrap::ImageDimension dimension;
        switch (image.type) {
        case g::ImageType::image_2d: dimension = bootytrap::ImageDimension::dim_2d; break;
        case g::ImageType::image_2d_array:
        case g::ImageType::cube: dimension = bootytrap::ImageDimension::dim_2d_array; break;
        case g::ImageType::image_3d: dimension = bootytrap::ImageDimension::dim_3d; break;
        case g::ImageType::image_1d: dimension = bootytrap::ImageDimension::dim_1d; break;
        case g::ImageType::image_2d_msaa: dimension = bootytrap::ImageDimension::dim_2d_ms; break;
        case g::ImageType::image_2d_msaa_array: dimension = bootytrap::ImageDimension::dim_2d_ms_array; break;
        default:
            log_once("set 0 has no array for this image type:", int(image.type));
            return false;
        }
        const bool depth_or_stencil = (aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
        if (storage && depth_or_stencil) {
            log_once("storage view not supported for depth-stencil image format:", int(image_format));
            return false;
        }
        // A T# of 8_UINT on a depth-stencil image is a view of its stencil plane (image_descriptor, D3D-75). Vulkan
        // views it in the image's own format with the stencil aspect, and returns the value in R, as a T# whose
        // format is 8_UINT reads it from X.
        const bool stencil = (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) && image.format == g::stencil_format;
        const VkFormat logical_format = r9g9b9e5_as_r32_uint ? VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 : image_format;
        VkFormat view_format =
            stencil ? image_format : g::vulkan_view_format(logical_format, image.format, allow_channel_cast);
        if (view_format == VK_FORMAT_UNDEFINED && e5_views && !storage &&
            image.format == g::format_from_vulkan(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))
            view_format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        VkFormat channels_format = view_format;  // whose channels the T#'s swizzle selects from
        if (view_format == VK_FORMAT_UNDEFINED) {  // a 96-bit texture's T# names RGB32; its image is RGBA32
            view_format = rgb96_view_format(image_format, image.format);
            channels_format = rgb96_named_format(view_format);
        }
        if (view_format == VK_FORMAT_UNDEFINED ||
            (depth_or_stencil && !g::is_depth_stencil_format(view_format))) {
            log_once("no Vulkan view format for the GFX10 format of a view:", int(image.format));
            return false;
        }
        const unsigned sampled_class = g::multisampled(image.type) ? numeric_class(view_format) : 0;
        if (g::multisampled(image.type) && !bindless->supports_ms_class(sampled_class)) {
            log_once("set 0 has no multisample binding for this numeric class:", int(sampled_class));
            return false;
        }
        auto& vk = context->vk;
        VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view_info.image = vk_image;
        view_info.viewType = g::vulkan_view_type(image.type);
        view_info.format = view_format;
        VkImageViewUsageCreateInfo sampled_usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        if (r9g9b9e5_as_r32_uint || (e5_views && view_format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)) {
            sampled_usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
            view_info.pNext = &sampled_usage;
        }
        auto swizzle = image.swizzle;
        VkImageViewMinLodCreateInfoEXT clamp{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
        const bool supports_lod_clamp = image.type == g::ImageType::image_1d || image.type == g::ImageType::image_2d ||
                                        image.type == g::ImageType::image_2d_array || image.type == g::ImageType::cube ||
                                        image.type == g::ImageType::image_3d;
        if (!storage && supports_lod_clamp && (aspects & VK_IMAGE_ASPECT_COLOR_BIT)) {
            // Use the clamp in the T# itself: views with identical keys must sample identically.
            clamp.minLod = g::image_min_lod(words);
            if (clamp.minLod > float(image.first_mip + image.mip_count - 1)) {
                // The accessible mip set is empty. Keep the dimensions and constant/missing channels.
                for (auto& channel : swizzle)
                    if (channel != g::select_one) channel = g::select_zero;
            } else if (clamp.minLod > float(image.first_mip)) {
                if (!info.image_view_min_lod) {
                    log_once("SRV requires VK_EXT_image_view_min_lod; first mip", int(image.first_mip));
                    return false;
                }
                clamp.pNext = view_info.pNext;
                view_info.pNext = &clamp;
            }
        }
        view_info.components = g::vulkan_swizzle(swizzle, channels_format);
        // The cast: MSVC's enums are ints, and it rejects int to VkImageAspectFlags in braces as narrowing.
        view_info.subresourceRange = {
            VkImageAspectFlags(stencil                                   ? VK_IMAGE_ASPECT_STENCIL_BIT
                               : (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                                       : VK_IMAGE_ASPECT_COLOR_BIT),
            image.first_mip, image.mip_count, image.first_layer, image.layer_count};
        using OwnedView = bootytrap::UniqueVkDeviceHandle<VkImageView>;
        const auto create_view = [&](const VkImageViewCreateInfo& create) -> OwnedView {
            VkImageView view = VK_NULL_HANDLE;
            if (vk.vkCreateImageView(info.device, &create, nullptr, &view) != VK_SUCCESS) return {};
            return {info.device, vk.vkDestroyImageView, view};
        };
        auto sampled = create_view(view_info);
        if (!sampled) return false;
        OwnedView storage_view, storage64_view;
        bootytrap::StorageViews views{};
        if (storage) {
            VkImageViewCreateInfo storage_info = view_info;
            storage_info.components = {};
            VkImageViewUsageCreateInfo storage_usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
            const VkFormat storage_format = r9g9b9e5_as_r32_uint ? VK_FORMAT_R32_UINT : srgb_storage_format(view_format);
            if (r9g9b9e5_as_r32_uint || storage_format != view_format) {
                storage_info.format = storage_format;
                storage_usage.usage = VK_IMAGE_USAGE_STORAGE_BIT;
                storage_info.pNext = &storage_usage;
            }
            storage_view = create_view(storage_info);
            if (!storage_view) return false;
            const int numeric = numeric_class(storage_format);
            (numeric == 1 ? views.as_uint : numeric == 2 ? views.as_sint : views.as_float) = storage_view.get();
            if (storage_format == VK_FORMAT_R32_UINT) views.r32ui = storage_view.get();
            // A 64-bit atomic UAV (D3D12's R32G32_UINT): the same texels as R64_UINT, which the image is mutable with
            // (TextureCreateInfo), for the r64ui binding
            if (storage_format == VK_FORMAT_R32G32_UINT && info.image_int64_atomics &&
                dimension == bootytrap::ImageDimension::dim_2d) {
                VkImageViewCreateInfo r64_info = storage_info;
                r64_info.format = VK_FORMAT_R64_UINT;
                VkImageViewUsageCreateInfo r64_usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
                r64_usage.usage = VK_IMAGE_USAGE_STORAGE_BIT;
                r64_info.pNext = &r64_usage;
                storage64_view = create_view(r64_info);
                if (storage64_view)
                    views.r64ui = storage64_view.get();
                else
                    log_once("no R64_UINT view of an R32G32_UINT storage image; dimension", int(dimension));
            }
        }
        // Every state a shader can read or write the texture in is GENERAL (ResourceBinding::sampled_in_general).
        const auto index = bindless->add_image(dimension, sampled.get(), VK_IMAGE_LAYOUT_GENERAL, views, sampled_class);
        if (!index) {
            log_once("a bindless image array is full; dimension", int(dimension));
            return false;
        }
        // Published views now follow the bindless entry's deferred retirement.
        ImageEntry entry{dimension, index, sampled.release(), storage_view.release(), image.address,
                         storage64_view.release()};
        if (existing != image_entries.end()) {
            replaced_images.push_back(existing->second);  // the read-only entry of the same bytes
            existing->second = entry;
        } else {
            image_entries.emplace(words, entry);
            image_keys.emplace(image.address, words);
        }
        // The index word carries the view the T# is in (bits 24.., dimension + 1): a shader whose instruction reads
        // another view's array gets the fallback rather than an index past that array's end (rdna2spirv image_index)
        bindless->insert_key(words, entry.index | (std::uint32_t(dimension) + 1) << 24);
        return true;
    }

    // The texture at `address` is gone: its views leave set 0 and its T#s the hash table.
    void forget_image(std::uint64_t address) {
        std::lock_guard lock(descriptor_mutex);
        if (!bindless) return;
        const auto [first, last] = image_keys.equal_range(address);
        for (auto it = first; it != last; ++it) {
            const auto entry = image_entries.find(it->second);
            bindless->erase_key(it->second);
            release(entry->second);
            image_entries.erase(entry);
        }
        image_keys.erase(first, last);
        std::erase_if(replaced_images, [&](const ImageEntry& entry) {
            if (entry.address != address) return false;
            release(entry);
            return true;
        });
    }

    // Gives the S# `words` a sampler in set 0 and an entry in the hash table, unless it has them.
    bool bind_sampler(const bootytrap::gfx10::SamplerWords& words) {
        namespace g = bootytrap::gfx10;
        std::lock_guard lock(descriptor_mutex);
        if (!bindless) return false;
        const bootytrap::DescriptorKey key = bootytrap::make_ssharp_key(words.data());
        if (sampler_entries.count(key)) return true;
        const g::Sampler sampler = g::decode(words);
        VkSamplerCreateInfo sampler_info = g::vulkan_sampler(sampler, max_sampler_lod_bias);
        // What vulkan_sampler leaves to its caller, and features this device may not have enabled.
        if (sampler_info.anisotropyEnable && !info.sampler_anisotropy) {
            log_once("anisotropic sampler without samplerAnisotropy; anisotropy", int(sampler.max_anisotropy));
            sampler_info.anisotropyEnable = VK_FALSE;
        }
        for (VkSamplerAddressMode* mode :
             {&sampler_info.addressModeU, &sampler_info.addressModeV, &sampler_info.addressModeW}) {
            if (*mode != VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE || info.sampler_mirror_clamp_to_edge) continue;
            log_once("mirror-once sampler without samplerMirrorClampToEdge; clamped instead, mode", int(*mode));
            *mode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        }
        VkSamplerReductionModeCreateInfo reduction{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
        if (sampler.filter_mode != g::FilterMode::blend) {
            if (info.sampler_filter_minmax && !sampler_info.compareEnable) {
                reduction.reductionMode = g::vulkan_reduction_mode(sampler.filter_mode);
                reduction.pNext = sampler_info.pNext;
                sampler_info.pNext = &reduction;
            } else {
                log_once("minimum/maximum filter sampler without samplerFilterMinmax; blended instead, mode",
                         int(sampler.filter_mode));
            }
        }
        VkSamplerCustomBorderColorCreateInfoEXT custom_border{
            VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
        if (sampler.border_color == g::BorderColor::table) {
            const bool is_int = sampler.border_color_index < border_color_table.size() &&
                                border_color_table[sampler.border_color_index].is_int;
            if (info.custom_border_color && info.custom_border_color_without_format &&
                sampler.border_color_index < border_color_table.size()) {
                const auto& entry = border_color_table[sampler.border_color_index];
                custom_border.customBorderColor = entry.value;
                custom_border.format = VK_FORMAT_UNDEFINED;
                sampler_info.borderColor =
                    entry.is_int ? VK_BORDER_COLOR_INT_CUSTOM_EXT : VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
                custom_border.pNext = sampler_info.pNext;
                sampler_info.pNext = &custom_border;
            } else {
                sampler_info.borderColor =
                    is_int ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
                log_once("custom sampler border colours without VK_EXT_custom_border_color; transparent black instead, index",
                         int(sampler.border_color_index));
            }
        }
        VkSampler vk_sampler = VK_NULL_HANDLE;
        if (!context->vk.vkCreateSampler ||
            context->vk.vkCreateSampler(info.device, &sampler_info, nullptr, &vk_sampler) != VK_SUCCESS)
            return false;
        const std::uint32_t index = bindless->add_sampler(vk_sampler);
        if (!index) {
            log_once("the bindless sampler array is full; samplers", int(sampler_entries.size()));
            context->vk.vkDestroySampler(info.device, vk_sampler, nullptr);
            return false;
        }
        sampler_entries.emplace(key, vk_sampler);
        bindless->insert_key(key, index);
        return true;
    }

    // An optimal-tiling image of this format can take VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT.
    bool host_transfer_format(VkFormat format) const {
        if (!copy_memory_to_image || !format_properties2) return false;
        VkFormatProperties3 properties3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 properties{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, &properties3};
        format_properties2(info.physical, format, &properties);
        return properties3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT_EXT;
    }

    // A memory type with `required`, preferring one that also has `preferred`, in a heap large enough for the
    // allocation (bootytrap::memory_type_order). `chosen`, when given, receives the property flags of the type the
    // memory came from.
    VkDeviceMemory allocate(const VkMemoryRequirements& requirements, VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags* chosen = nullptr,
                            bool device_address = false, std::uint32_t* chosen_type = nullptr) const {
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

    // Committed textures up to kMaxPooled bytes come from shared device-local blocks, not one allocation each (sp124:
    // the loading screen's render thread spent 405 samples in vkAllocateMemory for textures, and libdrm's VA manager
    // was 2.5% of sp122). Only optimal-tiling images are pooled, so bufferImageGranularity does not apply between
    // neighbours. Blocks are 64 KiB pages: a texture up to kSlabMax takes a slot of a slab, a run of pages holding
    // slots of one size class; a larger one takes a run of pages of its own. A best-fit byte allocator left 0.8-1.9 GB
    // of holes the next wave of textures did not fit (s17/s18: 2 GB used in 2.8-4 GB of blocks), and no block ever
    // emptied; same-sized slots are reused exactly, and a slab with no slot in use gives its pages back. Blocks are
    // small so a wave's few survivors pin little (s19, 64 MiB blocks with slabs: still 1.15 GB unused). A range goes
    // back once the GPU is done with it (VulkanContext::defer_call); one empty block is kept, others are freed.
    struct ImagePool {
        static constexpr VkDeviceSize kBlock = VkDeviceSize(8) << 20;
        static constexpr VkDeviceSize kPage = VkDeviceSize(64) << 10;
        static constexpr std::uint32_t kPages = std::uint32_t(kBlock / kPage);
        static constexpr VkDeviceSize kMaxPooled = VkDeviceSize(4) << 20;
        static constexpr VkDeviceSize kSlabMax = VkDeviceSize(256) << 10;
        static constexpr std::uint32_t kSlabPages = 16;  // 1 MiB: at least 4 slots of the largest class, 8 a block
        static constexpr VkDeviceSize kAlign = 256;      // the least any image needs
        struct Block;
        struct Slab {
            Block* block = nullptr;
            std::uint32_t first_page = 0;
            VkDeviceSize slot = 0;
            std::vector<std::uint32_t> free;  // slot indices
            std::uint32_t used = 0;
        };
        struct Block {
            VkDeviceMemory memory = VK_NULL_HANDLE;
            std::uint32_t type = 0;
            VkMemoryPropertyFlags flags = 0;
            std::map<std::uint32_t, std::uint32_t> free;  // first page -> pages
            std::uint32_t used_pages = 0;
        };
        std::mutex mutex;
        std::vector<std::unique_ptr<Block>> blocks;
        // Slabs with a free slot, by (memory type, slot size); every slab is owned here until it empties.
        std::map<std::pair<std::uint32_t, VkDeviceSize>, std::vector<Slab*>> partial;
        std::vector<std::unique_ptr<Slab>> slabs;
    };
    struct PoolAllocation {
        ImagePool::Block* block = nullptr;
        VkDeviceSize offset = 0, size = 0;
        ImagePool::Slab* slab = nullptr;  // null: a run of `size / kPage` pages
    };
    mutable ImagePool image_pool;

    // Four classes per power of two: a slot is at most a quarter larger than the texture.
    static VkDeviceSize pool_class(VkDeviceSize size) {
        VkDeviceSize top = ImagePool::kAlign;
        while (top * 2 <= size) top *= 2;
        const VkDeviceSize step = std::max<VkDeviceSize>(top / 4, 1);
        return (size + step - 1) / step * step;
    }

    // The smallest run of free pages that holds `pages`, taken out of the block's free list; false when none does
    static bool pool_take_pages(ImagePool::Block& b, std::uint32_t pages, std::uint32_t& first) {
        auto best = b.free.end();
        for (auto it = b.free.begin(); it != b.free.end(); ++it)
            if (it->second >= pages && (best == b.free.end() || it->second < best->second)) best = it;
        if (best == b.free.end()) return false;
        first = best->first;
        const std::uint32_t left = best->second - pages;
        b.free.erase(best);
        if (left) b.free[first + pages] = left;
        b.used_pages += pages;
        return true;
    }

    static void pool_give_pages(ImagePool::Block& b, std::uint32_t first, std::uint32_t pages) {
        auto it = b.free.emplace(first, pages).first;
        if (const auto next = std::next(it); next != b.free.end() && it->first + it->second == next->first) {
            it->second += next->second;
            b.free.erase(next);
        }
        if (it != b.free.begin()) {
            const auto previous = std::prev(it);
            if (previous->first + previous->second == it->first) {
                previous->second += it->second;
                b.free.erase(it);
            }
        }
        b.used_pages -= pages;
    }

    // With the pool's mutex held: pages from the fullest block of a usable type that has room, else a new block
    ImagePool::Block* pool_pages(std::uint32_t type_bits, const VkMemoryRequirements& requirements, std::uint32_t pages,
                                 std::uint32_t& first) const {
        std::vector<ImagePool::Block*> order;
        for (auto& b : image_pool.blocks)
            if ((type_bits >> b->type) & 1) order.push_back(b.get());
        // Fullest first, so emptier blocks drain and can be freed
        std::sort(order.begin(), order.end(), [](auto* x, auto* y) { return x->used_pages > y->used_pages; });
        for (ImagePool::Block* b : order)
            if (pool_take_pages(*b, pages, first)) return b;
        VkMemoryRequirements block = requirements;
        block.size = ImagePool::kBlock;
        auto b = std::make_unique<ImagePool::Block>();
        b->memory = allocate(block, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &b->flags, false, &b->type);
        if (!b->memory) return nullptr;
        b->free[0] = ImagePool::kPages;
        static auto& blocks = bootytrap::stats::named("image_pool.blocks");
        blocks.fetch_add(1, std::memory_order_relaxed);
        if (!pool_take_pages(*b, pages, first)) {
            context->vk.vkFreeMemory(info.device, b->memory, nullptr);
            return nullptr;
        }
        image_pool.blocks.push_back(std::move(b));
        return image_pool.blocks.back().get();
    }

    // False when the request is too large to pool or no device-local block can be had: the caller allocates it
    bool pool_allocate(const VkMemoryRequirements& requirements, PoolAllocation& out, VkMemoryPropertyFlags* chosen) const {
        if (requirements.size > ImagePool::kMaxPooled || requirements.alignment > ImagePool::kPage) return false;
        BT_SECTION("vk allocate (pooled)");
        const VkDeviceSize align = std::max<VkDeviceSize>(requirements.alignment, ImagePool::kAlign);
        VkDeviceSize size = (requirements.size + align - 1) / align * align;
        std::lock_guard lock(image_pool.mutex);
        if (size > ImagePool::kSlabMax) {
            const auto pages = std::uint32_t((size + ImagePool::kPage - 1) / ImagePool::kPage);
            std::uint32_t first = 0;
            ImagePool::Block* b = pool_pages(requirements.memoryTypeBits, requirements, pages, first);
            if (!b) return false;
            out = {b, VkDeviceSize(first) * ImagePool::kPage, VkDeviceSize(pages) * ImagePool::kPage, nullptr};
        } else {
            // A multiple of the alignment, so every slot of a slab (page-aligned) is aligned
            size = (pool_class(size) + align - 1) / align * align;
            ImagePool::Slab* slab = nullptr;
            for (auto& [key, list] : image_pool.partial) {
                if (key.second != size || !((requirements.memoryTypeBits >> key.first) & 1) || list.empty()) continue;
                slab = list.back();
                break;
            }
            if (!slab) {
                std::uint32_t first = 0;
                ImagePool::Block* b = pool_pages(requirements.memoryTypeBits, requirements, ImagePool::kSlabPages, first);
                if (!b) return false;
                auto made = std::make_unique<ImagePool::Slab>();
                made->block = b;
                made->first_page = first;
                made->slot = size;
                const auto slots = std::uint32_t(ImagePool::kSlabPages * ImagePool::kPage / size);
                for (std::uint32_t i = slots; i-- > 0;) made->free.push_back(i);
                slab = made.get();
                image_pool.slabs.push_back(std::move(made));
                image_pool.partial[{b->type, size}].push_back(slab);
            }
            const std::uint32_t index = slab->free.back();
            slab->free.pop_back();
            ++slab->used;
            if (slab->free.empty()) std::erase(image_pool.partial[{slab->block->type, size}], slab);
            out = {slab->block, VkDeviceSize(slab->first_page) * ImagePool::kPage + index * size, size, slab};
        }
        static auto& pooled_bytes = bootytrap::stats::named("image_pool.bytes_used");
        pooled_bytes.fetch_add(std::int64_t(out.size), std::memory_order_relaxed);
        if (chosen) *chosen = out.block->flags;
        return true;
    }

    // Once the GPU is done with the range (defer_call)
    void pool_release(const PoolAllocation& a) const {
        std::lock_guard lock(image_pool.mutex);
        ImagePool::Block& b = *a.block;
        if (ImagePool::Slab* slab = a.slab) {
            const auto key = std::make_pair(b.type, slab->slot);
            if (slab->free.empty()) image_pool.partial[key].push_back(slab);
            slab->free.push_back(std::uint32_t((a.offset - VkDeviceSize(slab->first_page) * ImagePool::kPage) / slab->slot));
            if (--slab->used == 0) {
                std::erase(image_pool.partial[key], slab);
                pool_give_pages(b, slab->first_page, ImagePool::kSlabPages);
                std::erase_if(image_pool.slabs, [&](const auto& s) { return s.get() == slab; });
            }
        } else {
            pool_give_pages(b, std::uint32_t(a.offset / ImagePool::kPage), std::uint32_t(a.size / ImagePool::kPage));
        }
        static auto& pooled_bytes = bootytrap::stats::named("image_pool.bytes_used");
        pooled_bytes.fetch_sub(std::int64_t(a.size), std::memory_order_relaxed);
        if (b.used_pages) return;
        // Empty: keep it when it is the only empty block
        std::size_t empty = 0;
        for (const auto& other : image_pool.blocks) empty += other->used_pages == 0;
        if (empty < 2) return;
        for (auto i = image_pool.blocks.begin(); i != image_pool.blocks.end(); ++i)
            if (i->get() == &b) {
                context->vk.vkFreeMemory(info.device, b.memory, nullptr);
                image_pool.blocks.erase(i);
                static auto& freed = bootytrap::stats::named("image_pool.blocks_freed");
                freed.fetch_add(1, std::memory_order_relaxed);
                break;
            }
    }
};

DeviceState* g_arena_state = nullptr;  // the device whose arena stands for the console's GPU address space
std::mutex g_title_arena_mutex;
std::unordered_map<std::uint64_t, bool> g_title_arena_pages;  // 64 KiB page -> copied into the arena (sync_title_arena)
std::unordered_set<std::uint64_t> g_title_arena_primed;  // pages copied whole once, then by write watch
std::atomic<WrittenQuery> g_written_query{nullptr};

bool title_written(std::uint64_t va, std::uint64_t size) {
    const WrittenQuery query = g_written_query.load(std::memory_order_acquire);
    return !query || query(va, size);
}

// DEBUG: BOOTYTRAP_WRITE_WATCH_PATHS=<mask> limits the write watch to the arena copies (1) or the window's mirror pages
// (2); the others copy as before it (default 3, both)
bool watch_path(unsigned bit) {
    static const unsigned mask = [] {
        const char* v = std::getenv("BOOTYTRAP_WRITE_WATCH_PATHS");
        return v && *v ? unsigned(std::atoi(v)) : 3u;
    }();
    return (mask & bit) != 0;
}

}  // namespace

// memcpy that turns an access violation into false: title memory a stale descriptor names may have been released since
// it was first seen. No C++ objects here: a function with __try cannot have any that need unwinding.
static bool guarded_copy(void* destination, const void* source, std::size_t size) {
    __try {
        std::memcpy(destination, source, size);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}

// Copies the committed, readable parts of title memory [source, source + size) to the same offsets at `destination`,
// looked up at every copy: a range can be partly committed, and the title frees memory a stale descriptor still names.
// A fault would not be survivable: the title's vectored handler takes every access violation as its crash before
// guarded_copy's __except sees it (a sync_title_arena read past a committed page, run rd3).
void copy_readable(std::uint8_t* destination, std::uint64_t source, std::uint64_t size) {
    // XMem's records first: VirtualQuery inside one of its large reservations walks all of it in Wine
    // (get_vprot_range_size, 13% of the menu's CPU time in run prof3).
    constexpr std::uint64_t kPage = 64 * 1024;
    const int mapped = rt::d3d12_xs::query_mapped(source, size);
    if (mapped == 1) {
        guarded_copy(destination, reinterpret_cast<const void*>(source), std::size_t(size));
        return;
    }
    if (mapped == 0) {
        for (std::uint64_t at = source; at < source + size;) {
            const std::uint64_t end = std::min(source + size, (at / kPage + 1) * kPage);
            if (rt::d3d12_xs::query_mapped(at, end - at) == 1)
                guarded_copy(destination + (at - source), reinterpret_cast<const void*>(at), std::size_t(end - at));
            at = end;
        }
        return;
    }
    const std::uint64_t to = source + size;
    for (std::uint64_t at = source; at < to;) {
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(at), &mbi, sizeof(mbi))) return;
        const std::uint64_t end =
            std::min<std::uint64_t>(to, reinterpret_cast<std::uint64_t>(mbi.BaseAddress) + mbi.RegionSize);
        if (end <= at) return;
        if (mbi.State == MEM_COMMIT && mbi.Protect && !(mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)))
            guarded_copy(destination + (at - source), reinterpret_cast<const void*>(at), std::size_t(end - at));
        at = end;
    }
}

bool mirror_in_arena(const std::uint8_t* mirror) {
    const DeviceState* state = g_arena_state;
    return state && state->arena.mapped && mirror >= state->arena.mapped && mirror < state->arena.mapped + state->arena.size;
}

// Title memory the GPU reads that no layer resource covers (a constant ring in an XMem allocation, say) is copied
// to the same VA in the arena, where shaders read it. Its 64 KiB pages are taken out of the arena's free list on first
// use; a page the layer already handed out is left alone.
bool sync_title_arena(std::uint64_t va, std::uint64_t size) {
    BT_SECTION("sync_title_arena");
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped || va >= state->arena.size) return false;
    size = std::min<std::uint64_t>(size, state->arena.size - va);
    if (rt::d3d12_xs::title_slab_backed(va, size)) return true;
    auto& pages = g_title_arena_pages;
    constexpr std::uint64_t kPage = 64 * 1024;
    std::lock_guard lock(g_title_arena_mutex);
    for (std::uint64_t page = va / kPage; page <= (va + size - 1) / kPage; ++page) {
        auto [it, fresh] = pages.emplace(page, false);
        if (fresh) {
            MEMORY_BASIC_INFORMATION mbi{};
            const bool readable = VirtualQuery(reinterpret_cast<void*>(page * kPage), &mbi, sizeof(mbi)) &&
                                  mbi.State == MEM_COMMIT && !(mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD));
            it->second = readable && state->arena_reserve(page * kPage, kPage);
            static std::atomic<int> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
                BT_INFO("d3d12", "title page 0x%llx copied into the arena: %s\n",
                             static_cast<unsigned long long>(page * kPage), it->second ? "yes" : "no (taken or unreadable)");
        }
        if (!it->second) continue;
        if (!watch_path(1)) {
            const std::uint64_t from = std::max(va, page * kPage), to = std::min(va + size, (page + 1) * kPage);
            copy_readable(state->arena.mapped + from, from, to - from);
            continue;
        }
        if (g_title_arena_primed.insert(page).second) {
            // The whole page once, after resetting its watch, so later copies need only the pages it reports
            title_written(page * kPage, kPage);
            copy_readable(state->arena.mapped + page * kPage, page * kPage, kPage);
            bootytrap::copy_heaps::note(bootytrap::copy_heaps::kArena, page * kPage, kPage);
            continue;
        }
        constexpr std::uint64_t kWatchPage = 4096;
        const std::uint64_t from = std::max(va, page * kPage) & ~(kWatchPage - 1);
        const std::uint64_t to = (std::min(va + size, (page + 1) * kPage) + kWatchPage - 1) & ~(kWatchPage - 1);
        if (!title_written(from, to - from)) continue;
        copy_readable(state->arena.mapped + from, from, to - from);
        bootytrap::copy_heaps::note(bootytrap::copy_heaps::kArena, from, to - from);
    }
    return true;
}

// ---- the diagnostic run (src/diag_log.h) ----

std::string diag_describe_va(std::uint64_t va) {
    char text[160];
    {
        std::shared_lock lock(g_mirrors_mutex);
        for (const TitleMirror& m : g_mirrors)
            if (va >= m.va && va < m.va + m.size) {
                std::snprintf(text, sizeof(text), "mirror 0x%llx+0x%llx", (unsigned long long)m.va,
                              (unsigned long long)(va - m.va));
                return text;
            }
    }
    {
        std::lock_guard lock(g_title_arena_mutex);
        if (const auto it = g_title_arena_pages.find(va / (64 * 1024)); it != g_title_arena_pages.end())
            return it->second ? "title page copied into the arena" : "title page the arena could not take";
    }
    DeviceState* state = g_arena_state;
    if (state && state->context) {
        bootytrap::ResourceId id = 0;
        std::uint64_t start = 0, size = 0;
        if (state->context->buffer_resource_at(va, id, start, size)) {
            std::snprintf(text, sizeof(text), "layer buffer %p +0x%llx of 0x%llx", reinterpret_cast<void*>(id),
                          (unsigned long long)(va - start), (unsigned long long)size);
            return text;
        }
    }
    if (state && va / DeviceState::Window::kBuffer < state->window.buffers.size()) {
        // Diagnostics only: the maps are read without their flush-side locks
        const auto& w = state->window;
        const std::uint64_t page = va & ~(DeviceState::Window::kPage - 1);
        const char* kind = w.direct.count(page)      ? "title slab page"
                           : w.bound.count(page)     ? "title page bound (copied slot)"
                           : w.cpu_pages.count(page) ? "title CPU page bound"
                           : w.mapped.count(page)    ? "title page mapped, not bound yet"
                                                     : "nothing bound";
        std::snprintf(text, sizeof(text), "GPU window: %s", kind);
        return text;
    }
    MEMORY_BASIC_INFORMATION mbi{};
    const bool title = VirtualQuery(reinterpret_cast<void*>(va), &mbi, sizeof(mbi)) && mbi.State == MEM_COMMIT;
    return title ? "UNBACKED (title memory the GPU never sees)" : "UNBACKED (not even title memory)";
}

// DEBUG: how much of the window's bound title memory the GPU reads as memory, and how much only backs textures; and
// how much of the mirrors is ever referenced (docs/sparse_gpu_va.md section 6). Lower bounds for "referenced": the
// descriptor scan looks at 16 descriptors a table and 4 MiB a buffer.
void residency_report() {
    DeviceState* state = g_arena_state;
    if (!state) return;
    constexpr std::uint64_t kPage = 0x10000;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> textures;
    rt::d3d12_xs::title_texture_ranges(textures);
    std::unordered_set<std::uint64_t> texture_pages;
    for (const auto& [va, size] : textures)
        for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage) texture_pages.insert(page);
    std::unordered_set<std::uint64_t> referenced;
    {
        std::lock_guard lock(g_referenced_mutex);
        referenced = g_referenced_pages;
    }
    std::uint64_t bound = 0, texture_only = 0, buffer_only = 0, both = 0, neither = 0;
    {
        std::lock_guard lock(state->window.bound_mutex);
        bound = state->window.bound_pages.size();
        for (const std::uint64_t page : state->window.bound_pages) {
            const bool t = texture_pages.count(page) != 0, r = referenced.count(page) != 0;
            (t && r ? both : t ? texture_only : r ? buffer_only : neither) += 1;
        }
    }
    std::uint64_t mirror_bytes = 0, mirror_referenced = 0;
    {
        std::shared_lock lock(g_mirrors_mutex);
        for (const TitleMirror& m : g_mirrors) {
            mirror_bytes += m.size;
            for (std::uint64_t page = m.va & ~(kPage - 1); page < m.va + m.size; page += kPage)
                mirror_referenced += referenced.count(page);
        }
    }
    const auto mib = [](std::uint64_t pages) { return (unsigned long long)(pages * 64 / 1024); };
    std::uint64_t gpu_count = 0, gpu_allocated = 0, gpu_footprint = 0;
    rt::d3d12_xs::gpu_texture_aliasing(gpu_count, gpu_allocated, gpu_footprint);
    BT_INFO("residency", "GPU-written textures at console addresses: %llu live, %llu MiB allocated, %llu MiB footprint\n",
            (unsigned long long)gpu_count, (unsigned long long)(gpu_allocated >> 20),
            (unsigned long long)(gpu_footprint >> 20));
    BT_INFO("residency", "window: %llu MiB bound to title memory: %llu MiB only under textures, %llu MiB read as "
            "buffers, %llu MiB both, %llu MiB neither | mirrors: %llu MiB, %llu MiB referenced | %llu MiB referenced "
            "in all, %zu texture ranges\n", mib(bound), mib(texture_only), mib(buffer_only), mib(both), mib(neither),
            (unsigned long long)(mirror_bytes >> 20), mib(mirror_referenced), mib(referenced.size()), textures.size());
}

bool diag_read_arena(std::uint64_t va, void* out, std::size_t bytes) {
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped || va + bytes > state->arena.size || !state->arena_backed(va, bytes)) return false;
    std::memcpy(out, state->arena.mapped + va, bytes);
    return true;
}

// DEBUG: pages a replay asked for (gpu_markers::save_pages), as the GPU sees them, appended to the dump's index
void save_dump_pages(const std::string& dir, const std::vector<std::uint64_t>& pages) {
    DeviceState* state = g_arena_state;
    if (!state || !state->context) return;
    std::lock_guard lock(state->context->submit_mutex());
    std::FILE* index = std::fopen((dir + "\\dispatch.txt").c_str(), "a");
    if (!index) return;
    std::vector<std::uint32_t> gpu(DeviceState::Window::kPage / 4), cpu(gpu.size());
    for (const std::uint64_t page : pages) {
        char name[64];
        std::snprintf(name, sizeof(name), "%011llx.bin", (unsigned long long)page);
        std::FILE* f = std::fopen((dir + "\\" + name).c_str(), "wb");
        if (!f) continue;
        const std::string where = state->diag_view(page, gpu.data(), cpu.data(), DeviceState::Window::kPage);
        std::fwrite(gpu.data(), 1, DeviceState::Window::kPage, f);
        std::fclose(f);
        std::fprintf(index, "range %011llx %llx %s %s (asked for by the replay)\n", (unsigned long long)page,
                     (unsigned long long)DeviceState::Window::kPage, name, where.c_str());
    }
    std::fclose(index);
}

}  // namespace rt::d3d12
namespace rt::d3d12_xs {
std::uint32_t bvh_record_count(std::uint64_t va);
}
namespace rt::d3d12 {
namespace {

// DEBUG (BOOTYTRAP_BVH_SNAPSHOT=1, with the markers): each bvh/LeafRehydration dispatch's leaf geometry indices as
// the GPU reads them, copied on the GPU just before it, next to the title's bytes at submit. LeafRehydration
// (bvh/disasm/LeafRehydration.s): root table at s[0:1] (low 40 bits); Source = qword root+0x4c, records = qword
// root+0x5c (D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC, 0x30 each); leaf i of group g has a 24-bit geometry index at
// Source + dword root+0xc + g * 0x20000 + 3 * (i % 0x800), g = i / 0x800, for i < dword root+0x2c. An index past the
// record count is what sent sp143's lane to a garbage transform pointer.
// Each Source LeafRehydration was dispatched on: how often, and the last list and command
struct SourceSeen {
    std::uint32_t times = 0;
    std::uint64_t serial = 0;
    std::uint32_t command = 0;
};
struct BvhSnapshot {
    std::uint64_t serial = 0;
    std::uint32_t slot = 0, command = 0;
    std::uint64_t source = 0, records = 0, bytes = 0;
    std::uint32_t leaf_offset = 0, leaves = 0, descs = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    const std::uint8_t* gpu = nullptr;
    std::vector<std::uint8_t> cpu;  // the title's bytes at submit, as diag_view reads them (CPU side)
    std::vector<std::string> kinds; // diag_view's name of each 64 KiB page at submit
    bool fspx = false;              // fspx/7899cf05: its per-group 24-byte records, not leaf indices
    std::uint64_t record_v[2] = {}; // the records' V# and the constant buffer's V# base, for the report
    std::uint32_t cb0 = 0;          // the constant buffer's first dword: the records' byte offset
    SourceSeen before;              // LeafRehydration on this Source earlier in the run
    std::uint32_t header0 = 0;      // the header's first dword (bit 24: still dehydrated) as the GPU sees it at submit
    std::int64_t ns = 0;            // when it was recorded
};
std::mutex g_bvh_snaps_mutex;
std::vector<BvhSnapshot> g_bvh_snaps;
std::mutex g_bvh_seen_mutex;
std::unordered_map<std::uint64_t, SourceSeen> g_bvh_seen;

bool bvh_snapshot_on() {
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_BVH_SNAPSHOT");
        return v && *v && *v != '0';
    }();
    return on;
}

void bvh_snapshot_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs, std::uint32_t slot,
                         std::uint32_t command) {
    DeviceState* state = g_arena_state;
    if (!state || !bvh_snapshot_on()) return;
    const std::string name = bootytrap::gpu_markers::pipeline_name(pipeline);
    if (name.rfind("fspx/7899cf05", 0) == 0) {
        // fspx/7899cf05 (disasm): s4 = a V# table, the constant buffer's V# at s4 + 0x20 and its dword 0 the records'
        // byte offset; the records' V# at s7 + s6 * 32; workgroup g reads 24 bytes at offset (cb0 & ~3) + g * 24
        BvhSnapshot s;
        s.fspx = true;
        std::uint32_t g[4] = {}, c[4] = {};
        state->diag_view(std::uint64_t(sgprs[4]) + 0x20, g, c, 16);
        const std::uint64_t cbuf = g[0] | (std::uint64_t(g[1] & 0xffff) << 32);
        state->diag_view(std::uint64_t(sgprs[7]) + std::uint64_t(sgprs[6]) * 32, g, c, 16);
        const std::uint64_t rec = g[0] | (std::uint64_t(g[1] & 0xffff) << 32);
        state->diag_view(cbuf, g, c, 4);
        s.cb0 = g[0];
        s.record_v[0] = rec;
        s.record_v[1] = cbuf;
        s.source = rec + (s.cb0 & ~3u);
        s.bytes = 4096ull * 24;  // the group count is only known on the GPU: room for 4096 groups
        {
            std::lock_guard records(bootytrap::gpu_markers::records_mutex);
            s.serial = slot < bootytrap::gpu_markers::kSlots ? bootytrap::gpu_markers::records[slot].serial : 0;
        }
        s.slot = slot;
        s.command = command;
        const VkDeviceSize in = s.source % DeviceState::Window::kBuffer;
        const std::size_t index = std::size_t(s.source / DeviceState::Window::kBuffer);
        if (!rec || index >= state->window.buffers.size() || in + s.bytes > DeviceState::Window::kBuffer) {
            BT_WARN("bvh snapshot", "fspx records: V# base 0x%llx cb 0x%llx cb0 0x%x: outside the window\n",
                    (unsigned long long)rec, (unsigned long long)cbuf, s.cb0);
            return;
        }
        void* mapped = nullptr;
        if (!bootytrap::gpu_markers::make_host_buffer(s.bytes, s.buffer, s.memory, mapped)) return;
        s.gpu = static_cast<const std::uint8_t*>(mapped);
        s.cpu.resize(s.bytes);
        std::vector<std::uint32_t> gpu_page(DeviceState::Window::kPage / 4);
        for (std::uint64_t at = 0; at < s.bytes; at += DeviceState::Window::kPage)
            s.kinds.push_back(state->diag_view(s.source + at, gpu_page.data(),
                                               reinterpret_cast<std::uint32_t*>(s.cpu.data() + at),
                                               std::size_t(std::min<std::uint64_t>(DeviceState::Window::kPage, s.bytes - at))));
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 0, 1, &before, 0, nullptr, 0, nullptr);
        const VkBufferCopy region{in, 0, s.bytes};
        bootytrap::gpu_markers::copy_buffer(cb, state->window.buffers[index], s.buffer, 1, &region);
        VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        after.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 1, &after, 0, nullptr, 0, nullptr);
        std::lock_guard lock(g_bvh_snaps_mutex);
        g_bvh_snaps.push_back(std::move(s));
        return;
    }
    if (name != "bvh/LeafRehydration") return;
    const std::uint64_t root = sgprs[0] | (std::uint64_t(sgprs[1] & 0xff) << 32);
    std::uint32_t gpu_root[0x20] = {}, cpu_root[0x20] = {};
    state->diag_view(root, gpu_root, cpu_root, sizeof(gpu_root));
    BvhSnapshot s;
    s.ns = bootytrap::stats::now_ns();
    s.source = gpu_root[0x4c / 4] | (std::uint64_t(gpu_root[0x50 / 4]) << 32);
    s.records = gpu_root[0x5c / 4] | (std::uint64_t(gpu_root[0x60 / 4]) << 32);
    s.leaf_offset = gpu_root[0x0c / 4];
    s.leaves = gpu_root[0x2c / 4];
    s.descs = rt::d3d12_xs::bvh_record_count(s.records);
    const std::uint64_t groups = (std::uint64_t(s.leaves) + 0x7ff) / 0x800;
    s.bytes = std::min<std::uint64_t>(s.leaf_offset + groups * 0x20000, 64ull << 20);
    s.bytes = (s.bytes + 0xffff) & ~0xffffull;
    {
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        s.serial = slot < bootytrap::gpu_markers::kSlots ? bootytrap::gpu_markers::records[slot].serial : 0;
    }
    s.slot = slot;
    s.command = command;
    if (s.source) {
        std::lock_guard seen(g_bvh_seen_mutex);
        SourceSeen& e = g_bvh_seen[s.source];
        s.before = e;
        ++e.times;
        e.serial = s.serial;
        e.command = command;
        std::uint32_t g[2] = {}, c[2] = {};
        state->diag_view(s.source, g, c, 4);
        s.header0 = g[0];
    }
    if (!s.source || !s.leaves || !s.bytes) {
        BT_WARN("bvh snapshot", "list %llu command %u: root 0x%llx gives no Source (0x%llx) or leaves (%u)\n",
                (unsigned long long)s.serial, command, (unsigned long long)root, (unsigned long long)s.source,
                s.leaves);
        return;
    }
    // The bytes as the GPU's buffers hold them at the Source VA (the window buffer that VA falls in)
    const VkDeviceSize in = s.source % DeviceState::Window::kBuffer;
    const std::size_t index = std::size_t(s.source / DeviceState::Window::kBuffer);
    if (index >= state->window.buffers.size() || in + s.bytes > DeviceState::Window::kBuffer) {
        BT_WARN("bvh snapshot", "Source 0x%llx + 0x%llx is outside the window buffers\n", (unsigned long long)s.source,
                (unsigned long long)s.bytes);
        return;
    }
    void* mapped = nullptr;
    if (!bootytrap::gpu_markers::make_host_buffer(s.bytes, s.buffer, s.memory, mapped)) return;
    s.gpu = static_cast<const std::uint8_t*>(mapped);
    // The title's bytes now and the kind of each page, read on the CPU at submit
    s.cpu.resize(s.bytes);
    std::vector<std::uint32_t> gpu_page(DeviceState::Window::kPage / 4);
    for (std::uint64_t at = 0; at < s.bytes; at += DeviceState::Window::kPage)
        s.kinds.push_back(state->diag_view(s.source + at, gpu_page.data(),
                                           reinterpret_cast<std::uint32_t*>(s.cpu.data() + at),
                                           std::size_t(std::min<std::uint64_t>(DeviceState::Window::kPage, s.bytes - at))));
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                             &before, 0, nullptr, 0, nullptr);
    const VkBufferCopy region{in, 0, s.bytes};
    bootytrap::gpu_markers::copy_buffer(cb, state->window.buffers[index], s.buffer, 1, &region);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};  // the dispatch rewrites Source in place: not before
    after.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                             1, &after, 0, nullptr, 0, nullptr);
    std::lock_guard lock(g_bvh_snaps_mutex);
    g_bvh_snaps.push_back(std::move(s));
}

// DEBUG (BOOTYTRAP_TABLE_SNAPSHOT): the tables of the matching dispatches, as the GPU holds them just before each, in
// a 64 MiB host ring; the hang dump of one of them saves these bytes in place of the tables' state when it runs
struct TableSnapshot {
    std::uint64_t serial = 0;
    std::uint32_t command = 0;
    std::uint64_t va = 0, bytes = 0, offset = 0;
};
constexpr std::uint64_t kTableRing = 64ull << 20;
std::mutex g_table_snaps_mutex;
std::deque<TableSnapshot> g_table_snaps;
VkBuffer g_table_ring = VK_NULL_HANDLE;
VkDeviceMemory g_table_ring_memory = VK_NULL_HANDLE;
const std::uint8_t* g_table_ring_mapped = nullptr;
std::uint64_t g_table_ring_at = 0;

const std::vector<std::string>& table_snapshot_prefixes() {
    static const std::vector<std::string> prefixes = [] {
        std::vector<std::string> out;
        const char* v = std::getenv("BOOTYTRAP_TABLE_SNAPSHOT");
        for (std::string rest = v ? v : ""; !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    return prefixes;
}

void table_snapshot_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs, std::uint32_t slot,
                           std::uint32_t command) {
    DeviceState* state = g_arena_state;
    if (!state || slot >= bootytrap::gpu_markers::kSlots) return;
    const std::string name = bootytrap::gpu_markers::pipeline_name(pipeline);
    const auto& prefixes = table_snapshot_prefixes();
    if (std::none_of(prefixes.begin(), prefixes.end(), [&](const std::string& p) { return name.rfind(p, 0) == 0; }))
        return;
    std::array<std::int32_t, 32> extents{};
    const bool extents_known = pipeline_table_extents(reinterpret_cast<const void*>(pipeline), extents);
    std::uint64_t serial = 0;
    {
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        serial = bootytrap::gpu_markers::records[slot].serial;
    }
    std::lock_guard lock(g_table_snaps_mutex);
    if (!g_table_ring) {
        void* mapped = nullptr;
        if (!bootytrap::gpu_markers::make_host_buffer(kTableRing, g_table_ring, g_table_ring_memory, mapped)) return;
        g_table_ring_mapped = static_cast<const std::uint8_t*>(mapped);
    }
    std::vector<VkBufferCopy> regions;
    std::vector<std::size_t> buffers;
    for (int i = 0; i < 16; ++i) {
        const std::uint64_t table = sgprs[i];
        if (table < 0x10000 || table % 16 || (extents_known && !extents[i])) continue;
        const std::uint64_t bytes = !extents_known ? 0x100 : extents[i] < 0 ? 0x10000
                                  : std::max<std::uint64_t>(0x100, std::uint64_t(extents[i]));
        const std::size_t index = std::size_t(table / DeviceState::Window::kBuffer);
        const VkDeviceSize in = table % DeviceState::Window::kBuffer;
        if (index >= state->window.buffers.size() || in + bytes > DeviceState::Window::kBuffer) continue;
        if (g_table_ring_at + bytes > kTableRing) g_table_ring_at = 0;
        const std::uint64_t at = g_table_ring_at;
        g_table_ring_at += (bytes + 255) & ~255ull;
        while (!g_table_snaps.empty()) {  // the oldest entries the new one overwrites
            const TableSnapshot& o = g_table_snaps.front();
            if (o.offset + o.bytes <= at || o.offset >= at + bytes) break;
            g_table_snaps.pop_front();
        }
        g_table_snaps.push_back({serial, command, table, bytes, at});
        regions.push_back({in, at, bytes});
        buffers.push_back(index);
    }
    if (regions.empty()) return;
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                             &before, 0, nullptr, 0, nullptr);
    for (std::size_t k = 0; k < regions.size(); ++k)
        bootytrap::gpu_markers::copy_buffer(cb, state->window.buffers[buffers[k]], g_table_ring, 1, &regions[k]);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                             1, &after, 0, nullptr, 0, nullptr);
}

// The snapshots of one dispatch, (va, bytes) and their bytes
std::vector<std::pair<TableSnapshot, std::vector<std::uint8_t>>> table_snapshots_of(std::uint64_t serial,
                                                                                     std::uint32_t command) {
    std::vector<std::pair<TableSnapshot, std::vector<std::uint8_t>>> out;
    std::lock_guard lock(g_table_snaps_mutex);
    for (const TableSnapshot& t : g_table_snaps)
        if (t.serial == serial && t.command == command)
            out.push_back({t, std::vector<std::uint8_t>(g_table_ring_mapped + t.offset,
                                                        g_table_ring_mapped + t.offset + t.bytes)});
    return out;
}

// DEBUG (BOOTYTRAP_DRAW_PROBE_DUMP): image ID (what a T# names a texture by) -> the resource, for dumping the textures
// a probed draw samples
std::mutex g_image_ids_mutex;
std::unordered_map<std::uint64_t, ID3D12Resource*> g_image_ids;

// DEBUG (BOOTYTRAP_DRAW_PROBE=<part of a pipeline name>[,...]): for the draws whose pipeline name contains one of the
// parts, at most one every 2 s and 12 in all, the user SGPRs; for each that looks like a 32-bit pointer, and each pair
// that looks like a 64-bit one, the first 256 bytes the CPU sees there and, where those start with a buffer descriptor,
// 256 bytes at its base. The same ranges are copied through the GPU window and compared 2 s later.
struct DrawProbeRange {
    std::string label;
    std::uint64_t va = 0;
    std::uint64_t at = 0;  // in the ring
    std::vector<std::uint8_t> cpu;
    std::chrono::steady_clock::time_point when;
};
std::mutex g_draw_probe_mutex;
std::vector<DrawProbeRange> g_draw_probe_pending;
VkBuffer g_draw_probe_ring = VK_NULL_HANDLE;
VkDeviceMemory g_draw_probe_ring_memory = VK_NULL_HANDLE;
const std::uint8_t* g_draw_probe_ring_mapped = nullptr;
std::uint64_t g_draw_probe_ring_at = 0;
constexpr std::uint64_t kDrawProbeRing = 1u << 20;
// Bytes each probed range covers; BOOTYTRAP_DRAW_PROBE_BYTES (a multiple of 16, up to 64 KiB) raises it for shaders
// that read constants far into a buffer (the sky's, sp303: up to +0x91c)
const std::uint64_t kDrawProbeBytes = [] {
    const char* v = std::getenv("BOOTYTRAP_DRAW_PROBE_BYTES");
    const std::uint64_t n = v ? std::strtoull(v, nullptr, 0) : 256;
    return std::clamp<std::uint64_t>(n & ~std::uint64_t(15), 256, 64u << 10);
}();

const std::vector<std::string>& draw_probe_parts() {
    static const std::vector<std::string> parts = [] {
        std::vector<std::string> out;
        const char* v = std::getenv("BOOTYTRAP_DRAW_PROBE");
        for (std::string rest = v ? v : ""; !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    return parts;
}

std::string probe_words(const std::uint8_t* bytes, std::size_t n) {
    std::string out;
    char w[12];
    for (std::size_t i = 0; i + 4 <= n; i += 4) {
        std::uint32_t x = 0;
        std::memcpy(&x, bytes + i, 4);
        std::snprintf(w, sizeof(w), "%s%08x", out.empty() ? "" : " ", x);
        out += w;
    }
    return out;
}

bool read_placed_title(std::uint64_t va, std::uint8_t* out, std::size_t bytes);

// The CPU's bytes at a console VA: title memory, or a title-placed descriptor heap's own bytes
bool probe_cpu_read(std::uint64_t va, std::vector<std::uint8_t>& out) {
    out.assign(kDrawProbeBytes, 0);
    SIZE_T got = 0;
    if (va < 0x10000) return false;
    // A table in a placed heap: the title's bytes, what the GPU reads where the heap is on slab pages (the arena's CPU
    // address and the heap's shadow both miss descriptors the title copies in raw, sp303/sp313)
    {
        std::uint64_t heap_va = 0, heap_bytes = 0;
        const void* title = nullptr;
        if (diag_read_placed_title(va, out.data(), out.size(), &heap_va, &heap_bytes, &title)) return true;
    }
    if (ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(va), out.data(), out.size(), &got) &&
        got == out.size())
        return true;
    return read_placed_title(va, out.data(), out.size());
}

// BOOTYTRAP_MESH_CAPTURE=1: a probed draw also gets a buffer's address in user-data slots 30-31, where a mesh shader
// translated to capture (a debug build of the translator) writes what workgroup 0's lanes output, 16 words a lane
VkBuffer g_mesh_capture = VK_NULL_HANDLE;
VkDeviceMemory g_mesh_capture_memory = VK_NULL_HANDLE;
std::uint32_t* g_mesh_capture_words = nullptr;
VkDeviceAddress g_mesh_capture_address = 0;
bool g_mesh_capture_pending = false;
std::chrono::steady_clock::time_point g_mesh_capture_when;
constexpr std::size_t kMeshCaptureWords = 128 * 16;

void log_mesh_capture() {
    unsigned written = 0;
    for (std::size_t lane = 0; lane < 128; ++lane) {
        const std::uint32_t* w = g_mesh_capture_words + lane * 16;
        if (w[11] != 0xC0FFEE) continue;
        ++written;
        float pos[4];
        std::memcpy(pos, w + 4, sizeof(pos));
        if (lane < 40 || lane == 127)
            BT_INFO("mesh capture", "  lane %3u counts 0x%08x vtx %u prim %u pos (%g, %g, %g, %g) prim 0x%08x = %u %u %u%s "
                    "nv %u np %u\n", w[0], w[1], w[2], w[3], pos[0], pos[1], pos[2], pos[3], w[8], w[8] & 0x1ff,
                    (w[8] >> 10) & 0x1ff, (w[8] >> 20) & 0x1ff, (w[8] >> 31) ? " culled" : "", w[9], w[10]);
    }
    BT_INFO("mesh capture", "%u lanes wrote their outputs\n", written);
}

std::uint64_t draw_probe_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs) {
    DeviceState* state = g_arena_state;
    if (!state) return 0;
    const std::string name = bootytrap::gpu_markers::pipeline_name(pipeline);
    const auto& parts = draw_probe_parts();
    if (std::none_of(parts.begin(), parts.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; }))
        return 0;
    std::lock_guard lock(g_draw_probe_mutex);
    const auto now = std::chrono::steady_clock::now();
    if (g_mesh_capture_pending && now - g_mesh_capture_when >= std::chrono::seconds(2)) {
        log_mesh_capture();
        g_mesh_capture_pending = false;
    }
    // The buffer descriptors in the GPU's copy of a table (whose CPU side can read as zeros: sp267), probed below
    std::vector<std::pair<std::string, std::uint64_t>> follow;
    // The GPU's view of earlier probes, once their command buffers have long finished
    for (auto it = g_draw_probe_pending.begin(); it != g_draw_probe_pending.end();) {
        if (now - it->when < std::chrono::seconds(2)) {
            ++it;
            continue;
        }
        const std::uint8_t* gpu = g_draw_probe_ring_mapped + it->at;
        if (it->label.find("V#") == std::string::npos) {
            for (std::size_t at = 0; at + 16 <= it->cpu.size(); at += 16) {
                std::uint32_t w[4];
                std::memcpy(w, gpu + at, 16);
                const std::uint64_t base = w[0] | (std::uint64_t(w[1] & 0xFFFF) << 32);
                if (base < 0x10000 || base % 4 || !w[2] || !w[3]) continue;
                char tag[48];
                std::snprintf(tag, sizeof(tag), "->gpuV#@0x%zx", at);
                follow.push_back({it->label + tag, base});
                if (w[2] > 0x190) follow.push_back({it->label + tag + "+0x190", base + 0x190});
            }
        }
        if (std::memcmp(gpu, it->cpu.data(), it->cpu.size()) == 0)
            BT_INFO("draw probe", "  %s 0x%llx: GPU same\n", it->label.c_str(), (unsigned long long)it->va);
        else
            BT_INFO("draw probe", "  %s 0x%llx: GPU %s\n", it->label.c_str(), (unsigned long long)it->va,
                    probe_words(gpu, it->cpu.size()).c_str());
        it = g_draw_probe_pending.erase(it);
    }
    static int probes = 0;
    static auto last = now - std::chrono::seconds(10);
    const bool new_draw = probes < 12 && now - last >= std::chrono::seconds(2);
    if (!new_draw && follow.empty()) return 0;
    if (new_draw) {
        ++probes;
        last = now;
    }
    if (!g_draw_probe_ring) {
        void* mapped = nullptr;
        if (!bootytrap::gpu_markers::make_host_buffer(kDrawProbeRing, g_draw_probe_ring, g_draw_probe_ring_memory,
                                                      mapped))
            return 0;
        g_draw_probe_ring_mapped = static_cast<const std::uint8_t*>(mapped);
    }
    // BOOTYTRAP_DRAW_PROBE_DUMP=1: the first probed draw's ranges as files, and the textures its tables name (by T#)
    // dumped 2 s later, under <capture dir>\drawprobe, for running the shader offline with its real inputs
    static const std::string dump_dir = [] {
        const char* on = std::getenv("BOOTYTRAP_DRAW_PROBE_DUMP");
        const char* c = std::getenv("BOOTYTRAP_CAPTURE_DIR");
        if (!on || (*on != '1' && std::strcmp(on, "all") != 0) || !c || !*c) return std::string();
        const std::string d = std::string(c) + "\\drawprobe";
        CreateDirectoryA(c, nullptr);
        CreateDirectoryA(d.c_str(), nullptr);
        return d;
    }();
    // =1: the first probed draw; =all: every probed draw, each into drawprobe\p<n>
    static const bool dump_all = [] {
        const char* on = std::getenv("BOOTYTRAP_DRAW_PROBE_DUMP");
        return on && !std::strcmp(on, "all");
    }();
    const bool dumping = new_draw && (probes == 1 || dump_all) && !dump_dir.empty();
    const std::string dump_to = [&] {
        if (!dumping || !dump_all) return dump_dir;
        const std::string d = dump_dir + "\\p" + std::to_string(probes);
        CreateDirectoryA(d.c_str(), nullptr);
        return d;
    }();
    const auto file_name = [](std::string label) {
        for (char& ch : label)
            if (!std::isalnum(static_cast<unsigned char>(ch))) ch = '_';
        return label;
    };
    std::vector<std::pair<std::string, std::uint64_t>> targets;
    if (new_draw)
        BT_INFO("draw probe", "draw %d of %s: sgprs %s\n", probes, name.substr(0, 120).c_str(),
                probe_words(reinterpret_cast<const std::uint8_t*>(sgprs), 32 * 4).c_str());
    for (int i = 0; i < 32 && new_draw; ++i) {
        if (sgprs[i] >= 0x10000 && sgprs[i] % 4 == 0) targets.push_back({"s" + std::to_string(i), sgprs[i]});
        const std::uint64_t pair = sgprs[i] | (std::uint64_t(i < 31 ? sgprs[i + 1] : 0) << 32);
        if (i < 31 && sgprs[i + 1] && (sgprs[i + 1] & 0xFFFF0000u) == 0 && pair % 4 == 0)
            targets.push_back({"s" + std::to_string(i) + ":s" + std::to_string(i + 1), pair});
    }
    std::vector<VkBufferCopy> regions;
    std::vector<std::size_t> buffers;
    const auto probe = [&](const std::string& label, std::uint64_t va) {
        DrawProbeRange r;
        r.label = label;
        r.va = va;
        r.when = now;
        // Memory the CPU cannot read is still compared: the GPU side then shows what the shader gets there
        const bool cpu_ok = probe_cpu_read(va, r.cpu);
        if (dumping && cpu_ok) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "_%llx.bin", (unsigned long long)va);
            if (std::FILE* f = std::fopen((dump_to + "\\" + file_name(label) + nm).c_str(), "wb")) {
                std::fwrite(r.cpu.data(), 1, r.cpu.size(), f);
                std::fclose(f);
            }
        }
        if (cpu_ok)
            BT_INFO("draw probe", "  %s 0x%llx: CPU %s\n", label.c_str(), (unsigned long long)va,
                    probe_words(r.cpu.data(), r.cpu.size()).c_str());
        else
            BT_INFO("draw probe", "  %s 0x%llx: CPU cannot read\n", label.c_str(), (unsigned long long)va);
        const std::size_t index = std::size_t(va / DeviceState::Window::kBuffer);
        const VkDeviceSize in = va % DeviceState::Window::kBuffer;
        if (index < state->window.buffers.size() && in + kDrawProbeBytes <= DeviceState::Window::kBuffer) {
            if (g_draw_probe_ring_at + kDrawProbeBytes > kDrawProbeRing) g_draw_probe_ring_at = 0;
            r.at = g_draw_probe_ring_at;
            g_draw_probe_ring_at += kDrawProbeBytes;
            regions.push_back({in, r.at, kDrawProbeBytes});
            buffers.push_back(index);
            if (!cpu_ok) r.cpu.assign(kDrawProbeBytes, 0xEE);  // never equal: the GPU words are always printed
            g_draw_probe_pending.push_back(r);
        } else {
            BT_INFO("draw probe", "  %s 0x%llx: outside the GPU window (%zu buffers of 0x%llx)\n", label.c_str(),
                    (unsigned long long)va, state->window.buffers.size(),
                    (unsigned long long)DeviceState::Window::kBuffer);
        }
        return cpu_ok ? r.cpu : std::vector<std::uint8_t>{};
    };
    for (const auto& [label, va] : follow) probe(label, va);
    for (const auto& [label, va] : targets) {
        const std::vector<std::uint8_t> cpu = probe(label, va);
        // The textures this table names, read back on a worker after 2 s (a readback here would wait on the queue the
        // replay is filling)
        for (std::size_t at = 0; dumping && at + 32 <= cpu.size(); at += 32) {
            bootytrap::gfx10::ImageWords t{};
            std::memcpy(t.data(), cpu.data() + at, 32);
            bootytrap::gfx10::Image image{};
            if (!bootytrap::gfx10::decode(t, image)) continue;
            ID3D12Resource* res = nullptr;
            {
                std::lock_guard ids(g_image_ids_mutex);
                if (auto it = g_image_ids.find(image.address); it != g_image_ids.end()) res = it->second;
                if (res) res->AddRef();
            }
            char nm[160];
            std::snprintf(nm, sizeof nm, "%s\\tex_%s_0x%zx_%llx_fmt%u_%ux%u.raw", dump_to.c_str(), file_name(label).c_str(),
                          at, (unsigned long long)image.address, image.format, image.width, image.height);
            if (!res) {
                BT_INFO("draw probe", "  %s +0x%zx T# image 0x%llx: no resource with that ID\n", label.c_str(), at,
                        (unsigned long long)image.address);
                continue;
            }
            std::thread([res, file = std::string(nm)] {
                std::this_thread::sleep_for(std::chrono::seconds(2));
                std::string summary;
                diag_dump_resource(res, file, summary);
                BT_INFO("draw probe", "  texture dump %s: %s\n", file.c_str(), summary.c_str());
                res->Release();
            }).detach();
        }
        // Every buffer descriptor (V#) in it, 16 bytes apart: base in word 0 and word 1's low 16 bits, records in
        // word 2; its first bytes, and those from 0x190 (a mesh shader's matrix at 0x1d0, sp266)
        for (std::size_t at = 0; at + 16 <= cpu.size(); at += 16) {
            std::uint32_t w[4];
            std::memcpy(w, cpu.data() + at, 16);
            const std::uint64_t base = w[0] | (std::uint64_t(w[1] & 0xFFFF) << 32);
            if (base < 0x10000 || base % 4 || !w[2] || !w[3]) continue;
            char tag[48];
            std::snprintf(tag, sizeof(tag), "->V#@0x%zx", at);
            probe(label + tag, base);
            if (w[2] > 0x190) probe(label + tag + "+0x190", base + 0x190);
        }
    }
    std::uint64_t capture = 0;
    static const bool mesh_capture = [] {
        const char* v = std::getenv("BOOTYTRAP_MESH_CAPTURE");
        return v && *v && *v != '0';
    }();
    if (new_draw && mesh_capture && !g_mesh_capture_pending) {
        if (!g_mesh_capture) {
            void* mapped = nullptr;
            if (!bootytrap::gpu_markers::make_host_buffer(kMeshCaptureWords * 4, g_mesh_capture, g_mesh_capture_memory,
                                                          mapped, &g_mesh_capture_address))
                g_mesh_capture_address = 0;
            g_mesh_capture_words = static_cast<std::uint32_t*>(mapped);
        }
        if (g_mesh_capture_address) {
            std::memset(g_mesh_capture_words, 0xAB, kMeshCaptureWords * 4);
            g_mesh_capture_pending = true;
            g_mesh_capture_when = now;
            capture = g_mesh_capture_address;
            BT_INFO("mesh capture", "draw %d captures workgroup 0's outputs\n", probes);
        }
    }
    if (regions.empty()) return capture;
    VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                             &before, 0, nullptr, 0, nullptr);
    for (std::size_t k = 0; k < regions.size(); ++k)
        bootytrap::gpu_markers::copy_buffer(cb, state->window.buffers[buffers[k]], g_draw_probe_ring, 1, &regions[k]);
    VkMemoryBarrier after{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    after.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    after.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    bootytrap::gpu_markers::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                             1, &after, 0, nullptr, 0, nullptr);
    return capture;
}

// Every buffer copy the replay recorded lately: where from, where to, and what its source pages were at submit
struct CopyRecord {
    std::uint64_t serial = 0;
    std::uint32_t command = 0;
    std::uint64_t src = 0, dst = 0, size = 0;
    std::vector<std::string> src_kinds;  // one per 64 KiB source page, up to 16
};
std::mutex g_copy_records_mutex;
std::deque<CopyRecord> g_copy_records;

void copy_snapshot_record(std::uint64_t src, std::uint64_t dst, std::uint64_t size, std::uint32_t slot,
                          std::uint32_t command) {
    DeviceState* state = g_arena_state;
    if (!state || !size) return;
    CopyRecord r;
    {
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        r.serial = slot < bootytrap::gpu_markers::kSlots ? bootytrap::gpu_markers::records[slot].serial : 0;
    }
    r.command = command;
    r.src = src;
    r.dst = dst;
    r.size = size;
    std::uint32_t g[4], c[4];
    for (std::uint64_t at = src & ~0xffffull; at < src + size && r.src_kinds.size() < 16; at += 0x10000)
        r.src_kinds.push_back(state->diag_view(std::max(at, src), g, c, 4));
    std::lock_guard lock(g_copy_records_mutex);
    g_copy_records.push_back(std::move(r));
    if (g_copy_records.size() > 65536) g_copy_records.pop_front();
}

// The latest copy that wrote `va`, before command `command` of list `serial`
bool copy_into(std::uint64_t va, std::uint64_t serial, std::uint32_t command, CopyRecord& out) {
    std::lock_guard lock(g_copy_records_mutex);
    for (auto it = g_copy_records.rbegin(); it != g_copy_records.rend(); ++it) {
        if (it->serial == serial && it->command >= command) continue;
        if (it->dst <= va && va < it->dst + it->size) {
            out = *it;
            return true;
        }
    }
    return false;
}

std::uint32_t leaf_index(const std::uint8_t* bytes, std::uint64_t size, std::uint64_t at) {
    if (at + 3 > size) return ~0u;
    return bytes[at] | (bytes[at + 1] << 8) | (bytes[at + 2] << 16);
}

void fspx_records_report(const BvhSnapshot& s, const char* when) {
    std::uint32_t groups[3] = {};
    bool known = false;
    {
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        known = bootytrap::gpu_markers::captured_args(s.serial, s.command, groups);
    }
    const std::uint64_t n = std::min<std::uint64_t>(known ? groups[0] : 4096, s.bytes / 24);
    const auto* g = reinterpret_cast<const std::uint32_t*>(s.gpu);
    const auto* c = reinterpret_cast<const std::uint32_t*>(s.cpu.data());
    std::uint32_t lo[6], hi[6];
    for (int k = 0; k < 6; ++k) lo[k] = ~0u, hi[k] = 0;
    std::uint64_t differ = 0;
    for (std::uint64_t i = 0; i < n; ++i)
        for (int k = 0; k < 6; ++k) {
            lo[k] = std::min(lo[k], g[i * 6 + k]);
            hi[k] = std::max(hi[k], g[i * 6 + k]);
            differ += g[i * 6 + k] != c[i * 6 + k];
        }
    static std::atomic<unsigned> told{0};
    if (told.fetch_add(1) >= 24) return;
    BT_WARN("bvh snapshot", "%s: list %llu command %u fspx/7899cf05: %llu groups%s; records V# 0x%llx + cb0 0x%x (cb at "
            "0x%llx) = 0x%llx, page at submit: %s; %llu dwords differ from the CPU view at submit\n", when,
            (unsigned long long)s.serial, s.command, (unsigned long long)n, known ? "" : " (group count unknown)",
            (unsigned long long)s.record_v[0], s.cb0, (unsigned long long)s.record_v[1], (unsigned long long)s.source,
            s.kinds.empty() ? "?" : s.kinds.front().c_str(), (unsigned long long)differ);
    BT_WARN("bvh snapshot", "  dword ranges: [0] %08x..%08x [1] %08x..%08x [2] %08x..%08x [3] %08x..%08x [4] %08x..%08x "
            "[5] %08x..%08x\n", lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], lo[3], hi[3], lo[4], hi[4], lo[5], hi[5]);
    for (std::uint64_t i = 0; i < n && i < 6; ++i)
        BT_WARN("bvh snapshot", "  group %llu: %08x %08x %08x %08x %08x %08x\n", (unsigned long long)i, g[i * 6],
                g[i * 6 + 1], g[i * 6 + 2], g[i * 6 + 3], g[i * 6 + 4], g[i * 6 + 5]);
}

void bvh_snapshot_report(const BvhSnapshot& s, const char* when) {
    if (s.fspx) {
        fspx_records_report(s, when);
        return;
    }
    std::uint64_t bad_gpu = 0, bad_cpu = 0, differ = 0;
    std::uint32_t first_bad = ~0u, first_gpu = 0, first_cpu = 0;
    std::map<std::uint64_t, std::uint64_t> differ_pages;  // page offset -> leaves whose index differs
    for (std::uint32_t i = 0; i < s.leaves; ++i) {
        const std::uint64_t at = s.leaf_offset + std::uint64_t(i / 0x800) * 0x20000 + 3ull * (i % 0x800);
        const std::uint32_t g = leaf_index(s.gpu, s.bytes, at), c = leaf_index(s.cpu.data(), s.bytes, at);
        const bool gb = s.descs ? g >= s.descs : g == ~0u, cb = s.descs ? c >= s.descs : c == ~0u;
        bad_gpu += gb;
        bad_cpu += cb;
        if (g != c) {
            ++differ;
            ++differ_pages[at & ~0xffffull];
        }
        if (gb && first_bad == ~0u) {
            first_bad = i;
            first_gpu = g;
            first_cpu = c;
        }
    }
    if (s.before.times)
        BT_WARN("bvh snapshot", "%s: list %llu command %u: Source 0x%llx REHYDRATED AGAIN: %u time(s) before, last in "
                "list %llu command %u; header word 0 at submit 0x%08x (bit 24 %s); %llu of %u indices out of range\n",
                when, (unsigned long long)s.serial, s.command, (unsigned long long)s.source, s.before.times,
                (unsigned long long)s.before.serial, s.before.command, s.header0,
                (s.header0 >> 24 & 1) ? "set: dehydrated" : "clear: already rehydrated", (unsigned long long)bad_gpu,
                s.leaves);
    if (!bad_gpu && !bad_cpu && !differ) {
        static std::atomic<unsigned> fine{0};
        if (fine.fetch_add(1) < 8)
            BT_INFO("bvh snapshot", "%s: list %llu command %u: Source 0x%llx, %u leaves, %u records: all indices valid, "
                    "GPU = title\n", when, (unsigned long long)s.serial, s.command, (unsigned long long)s.source,
                    s.leaves, s.descs);
        return;
    }
    if (bad_gpu && !s.before.times)
        BT_WARN("bvh snapshot", "%s: list %llu command %u: first LeafRehydration of Source 0x%llx in this run; header "
                "word 0 at submit 0x%08x (bit 24 %s)\n", when, (unsigned long long)s.serial, s.command,
                (unsigned long long)s.source, s.header0, (s.header0 >> 24 & 1) ? "set" : "clear");
    BT_WARN("bvh snapshot", "%s: list %llu command %u: Source 0x%llx (+0x%llx bytes), %u leaves, %u records "
            "(records 0x%llx): %llu indices out of range as the GPU reads them, %llu in the title's bytes at submit, "
            "%llu differ; first bad leaf %u: GPU %u, title %u\n", when, (unsigned long long)s.serial, s.command,
            (unsigned long long)s.source, (unsigned long long)s.bytes, s.leaves, s.descs,
            (unsigned long long)s.records, (unsigned long long)bad_gpu, (unsigned long long)bad_cpu,
            (unsigned long long)differ, first_bad, first_gpu, first_cpu);
    if (first_bad != ~0u) {
        const std::uint64_t at = s.leaf_offset + std::uint64_t(first_bad / 0x800) * 0x20000 + 3ull * (first_bad % 0x800);
        CopyRecord c;
        if (!copy_into(s.source + at, s.serial, s.command, c)) {
            BT_WARN("bvh snapshot", "  no recorded copy wrote the first bad leaf's index (VA 0x%llx)\n",
                    (unsigned long long)(s.source + at));
        } else {
            // The same leaves in the copy's source, as the title's bytes are now (CPU)
            const std::uint64_t delta = c.src - c.dst;
            std::uint64_t src_bad = 0, checked = 0;
            std::uint32_t first_src = ~0u;
            for (std::uint32_t i = 0; i < s.leaves; ++i) {
                const std::uint64_t dva = s.source + s.leaf_offset + std::uint64_t(i / 0x800) * 0x20000 + 3ull * (i % 0x800);
                if (dva < c.dst || dva + 3 > c.dst + c.size) continue;
                std::uint32_t g4[2] = {}, c4[2] = {};
                g_arena_state->diag_view(dva + delta, g4, c4, 4);
                const std::uint32_t v = c4[0] & 0xffffff;
                ++checked;
                if (s.descs && v >= s.descs) {
                    ++src_bad;
                    if (first_src == ~0u) first_src = v;
                }
            }
            BT_WARN("bvh snapshot", "  written by list %llu command %u: copy 0x%llx -> 0x%llx (+0x%llx); in its source "
                    "(title bytes now, CPU side): %llu of %llu leaf indices out of range (first %u); source pages at submit: %s%s\n",
                    (unsigned long long)c.serial, c.command, (unsigned long long)c.src, (unsigned long long)c.dst,
                    (unsigned long long)c.size, (unsigned long long)src_bad, (unsigned long long)checked, first_src,
                    c.src_kinds.empty() ? "?" : c.src_kinds.front().c_str(), c.src_kinds.size() > 1 ? " ..." : "");
            std::string kinds;
            for (const auto& k : c.src_kinds) kinds += "[" + k + "] ";
            BT_WARN("bvh snapshot", "    source page kinds: %s\n", kinds.c_str());
        }
    }
    if (bad_gpu) {
        // What wrote the Source range before it ran: DirectStorage and bvh/ passes' root UAVs (bvh_probe), and the
        // other VAs the window binds its first page's memory at
        for (const auto& w : bootytrap::bvh_probe::overlapping(s.source, s.source + s.bytes, 12))
            BT_WARN("bvh snapshot", "  wrote 0x%llx..0x%llx %+.1f ms from the record: %s%s\n", (unsigned long long)w.lo,
                    (unsigned long long)w.hi, double(w.ns - s.ns) / 1e6, w.what.c_str(),
                    w.list ? (" (list " + std::to_string(w.list) + ", root UAV " + std::to_string(w.param) + ")").c_str()
                           : "");
        std::uint32_t gpu_word = 0;
        std::memcpy(&gpu_word, s.gpu, 4);
        BT_WARN("bvh snapshot", "  header word 0 as the GPU read it 0x%08x; %s\n", gpu_word,
                rt::d3d12_xs::bvh_probe_describe(s.source).c_str());
        // Physical-page writes (DirectStorage) into the Source's own pages, wherever they were mapped then
        for (std::uint64_t at = 0; at < s.bytes; at += DeviceState::Window::kPage) {
            void* section = nullptr;
            std::uint64_t offset = 0;
            if (!rt::d3d12_xs::bvh_probe_backing(s.source + at, section, offset)) continue;
            const std::uint64_t lo = offset + (at ? 0 : (s.source & 0xFFFF));
            for (const auto& w : bootytrap::bvh_probe::overlapping_physical(section, lo, offset + 0x10000, 6))
                BT_WARN("bvh snapshot", "  Source+0x%llx's page (section %p + 0x%llx): %s wrote +0x%llx..+0x%llx of it "
                        "%+.1f ms from the record\n", (unsigned long long)at, section, (unsigned long long)offset,
                        w.what.c_str(), (unsigned long long)(w.lo - offset), (unsigned long long)(w.hi - offset),
                        double(w.ns - s.ns) / 1e6);
        }
        DeviceState* state = g_arena_state;
        const std::uint64_t page = s.source & ~(DeviceState::Window::kPage - 1);
        if (const auto d = state->window.direct.find(page); d != state->window.direct.end()) {
            std::string aliases;
            unsigned count = 0;
            for (const auto& [va, at] : state->window.direct) {
                if (at != d->second || va == page || count++ >= 8) continue;
                char t[24];
                std::snprintf(t, sizeof(t), " 0x%llx", (unsigned long long)va);
                aliases += t;
            }
            BT_WARN("bvh snapshot", "  first page's slab memory (offset 0x%llx) is also bound at %u other VAs:%s\n",
                    (unsigned long long)d->second.second, count, aliases.empty() ? " none" : aliases.c_str());
        }
    }
    unsigned shown = 0;
    for (const auto& [page, n] : differ_pages) {
        if (shown++ >= 16) break;
        const std::size_t k = std::size_t(page / DeviceState::Window::kPage);
        BT_WARN("bvh snapshot", "  page Source+0x%llx (VA 0x%llx): %llu leaf indices differ; page at submit: %s\n",
                (unsigned long long)page, (unsigned long long)(s.source + page), (unsigned long long)n,
                k < s.kinds.size() ? s.kinds[k].c_str() : "?");
    }
}

void bvh_snapshot_check(bool stalled) {
    std::vector<BvhSnapshot> ready;
    {
        std::lock_guard lock(g_bvh_snaps_mutex);
        if (g_bvh_snaps.empty()) return;
        std::lock_guard records(bootytrap::gpu_markers::records_mutex);
        for (auto it = g_bvh_snaps.begin(); it != g_bvh_snaps.end();) {
            const auto& slot = bootytrap::gpu_markers::slots[it->slot];
            const bool moved_on = bootytrap::gpu_markers::records[it->slot].serial != it->serial;
            const bool started = slot.started == std::uint32_t(it->serial);
            // past the dispatch, or (at a stall) at it: the copy before it has run
            if (moved_on || (started && (slot.done > it->command || (stalled && slot.done == it->command)))) {
                ready.push_back(std::move(*it));
                it = g_bvh_snaps.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (auto& s : ready) {
        bvh_snapshot_report(s, stalled ? "at the stall" : "after the dispatch");
        bootytrap::gpu_markers::free_host_buffer(s.buffer, s.memory);
    }
}

}  // namespace

// DEBUG (BOOTYTRAP_GPU_MARKERS): the inputs of the dispatch the GPU hung in. Each user SGPR that could be a 32-bit
// address is read as a descriptor table: its first 0x60 bytes, and each buffer descriptor (V#) in it decoded with the
// first 64 bytes it points at, as the GPU sees them next to the title's own bytes.
void dump_hung_dispatch(const std::array<std::uint32_t, 35>& user_data, std::uintptr_t pipeline) {
    DeviceState* state = g_arena_state;
    if (!state || !state->context) return;
    std::lock_guard lock(state->context->submit_mutex());
    // Files for an offline replay of the dispatch: dispatch.txt, and the GPU's view of every table and buffer read.
    std::string dir;
    if (const char* c = std::getenv("BOOTYTRAP_CAPTURE_DIR"); c && *c) {
        dir = std::string(c) + "\\" + bootytrap::gpu_markers::dump_folder;
        CreateDirectoryA(c, nullptr);
        CreateDirectoryA(dir.c_str(), nullptr);
    }
    const bootytrap::gpu_markers::PipelineName info = bootytrap::gpu_markers::pipeline_info(pipeline);
    std::FILE* index = dir.empty() ? nullptr : std::fopen((dir + "\\dispatch.txt").c_str(), "w");
    // The dispatch's tables as the GPU held them before it ran (BOOTYTRAP_TABLE_SNAPSHOT): every read below sees
    // those bytes over the current state
    const auto snaps = table_snapshots_of(bootytrap::gpu_markers::dump_serial, bootytrap::gpu_markers::dump_command);
    const auto view = [&](std::uint64_t va, std::uint32_t* gpu, std::uint32_t* cpu, std::size_t n) {
        std::string where = state->diag_view(va, gpu, cpu, n);
        for (const auto& [t, bytes] : snaps) {
            const std::uint64_t lo = std::max(va, t.va), hi = std::min(va + n, t.va + t.bytes);
            if (lo >= hi) continue;
            std::memcpy(reinterpret_cast<std::uint8_t*>(gpu) + (lo - va), bytes.data() + (lo - t.va), std::size_t(hi - lo));
            if (where.find("snapshot") == std::string::npos) where += " snapshot";
        }
        return where;
    };
    for (const auto& [t, bytes] : snaps) {
        std::vector<std::uint8_t> now(bytes.size()), title(bytes.size());
        state->diag_view(t.va, reinterpret_cast<std::uint32_t*>(now.data()), reinterpret_cast<std::uint32_t*>(title.data()),
                         now.size());
        std::uint64_t differ = 0, first = ~0ull;
        for (std::size_t w = 0; w + 4 <= bytes.size(); w += 4)
            if (std::memcmp(bytes.data() + w, now.data() + w, 4)) {
                if (first == ~0ull) first = w;
                ++differ;
            }
        char at[32] = "";
        if (first != ~0ull) std::snprintf(at, sizeof at, ", first at +0x%llx", (unsigned long long)first);
        BT_WARN("gpu markers", "table 0x%llx + 0x%llx snapshot before the dispatch: %llu dwords differ from now%s\n",
                (unsigned long long)t.va, (unsigned long long)t.bytes, (unsigned long long)differ, at);
    }
    // An indirect dispatch (ExecuteIndirect; z = ~0) names its arguments' address: the first record's group counts,
    // as the GPU sees them
    const bool indirect = user_data[34] == ~0u;
    const std::uint64_t argument_va = indirect ? user_data[32] | (std::uint64_t(user_data[33]) << 32) : 0;
    std::uint32_t groups[3] = {user_data[32], user_data[33], user_data[34]};
    if (indirect) {
        std::uint32_t gpu[4] = {}, cpu[4] = {};
        view(argument_va, gpu, cpu, 12);
        std::copy(gpu, gpu + 3, groups);
    }
    if (index) {
        std::fprintf(index, "shader %s\ngroups %u %u %u\nheap_base 0x%llx\ncode_base 0x%llx\nuser_sgprs", info.shader.c_str(),
                     groups[0], groups[1], groups[2],
                     (unsigned long long)state->context->heap_base(), (unsigned long long)info.code_base);
        for (int i = 0; i < 32; ++i) std::fprintf(index, " %08x", user_data[i]);
        std::fprintf(index, "\n");
    }
    // The bindless set's descriptor hash table (set 0, binding 2), which a shader that samples or loads images reads to
    // turn a T# into an index: gpu_hang_replay binds it there
    if (index && state->bindless) {
        const std::vector<std::uint8_t> table = state->bindless->table_bytes();
        if (std::FILE* f = std::fopen((dir + "\\set0_binding2.bin").c_str(), "wb")) {
            std::fwrite(table.data(), 1, table.size(), f);
            std::fclose(f);
            std::fprintf(index, "buffer 0 2 set0_binding2.bin\n");
        }
    }
    // 64 KiB pages that 64-bit title addresses in the saved ranges point at, with the address's offset in its range:
    // saved after the ranges, nearest the start of a range first (sp114: an argument array's pointers at +0x18 lost
    // the cap to pages ordered by address)
    std::vector<std::pair<std::uint64_t, std::uint64_t>> pointed;
    // Buffer descriptors (V#s) found inside the saved ranges, (base, bytes): a shader can load a descriptor from a
    // buffer a table names and read through it (e2: FSPX 519dbd1b's s_buffer_load_dwordx8 from table +0xac0's buffer;
    // its replay read zeros from the page that V# names)
    std::vector<std::pair<std::uint64_t, std::uint64_t>> nested;
    // Saves [va, va + bytes) as the GPU sees it, page by page; one line in dispatch.txt per range. With `follow`, its
    // aligned 64-bit words that are title addresses (high dword 1..0xff) name pages to save too: sp113's
    // LeafRehydration read most of its input from a page no register pointed at. So do its 16-byte quads shaped like a
    // buffer descriptor: dst_sel x, y, z, w (word 3's low 12 bits 0xfac), a base and a record count.
    // A hang dump races the process's end, so ranges stop at 4 MiB. A capture (BOOTYTRAP_CAPTURE_DISPATCH) has no such
    // race and saves the buffers whole, to 256 MiB: FSPX 519dbd1b reads 92 MiB into a 174 MiB buffer (e7).
    const std::uint64_t range_cap =
        std::strcmp(bootytrap::gpu_markers::dump_folder, "dispatch-capture") == 0 ? std::uint64_t(256) << 20 : 4u << 20;
    // And no more than 3 GiB in all: e8 wrote 6.9 GB, most of it descriptor-shaped junk naming unbacked arena
    std::uint64_t saved_bytes = 0;
    const std::uint64_t total_cap = std::uint64_t(3) << 30;
    // How many nested buffers and pointed pages: a capture takes them all (a BVH build reads its geometry through
    // pointers, g1: 2,953 pages named, 256 saved), a hang dump the closest
    const bool capture = range_cap > (4u << 20);
    const unsigned follow_cap = capture ? 8192 : 256;
    const auto save_now = [&](std::uint64_t va, std::uint64_t bytes, bool follow) {
        if (!index || !bytes) return;
        bytes = std::min<std::uint64_t>(bytes, range_cap);
        if (saved_bytes + bytes > total_cap) {
            std::fprintf(index, "skipped %011llx %llx (the dump's 3 GiB cap)\n", (unsigned long long)va,
                         (unsigned long long)bytes);
            return;
        }
        saved_bytes += bytes;
        char name[64];
        std::snprintf(name, sizeof(name), "%011llx.bin", (unsigned long long)va);
        std::FILE* f = std::fopen((dir + "\\" + name).c_str(), "wb");
        if (!f) return;
        std::vector<std::uint32_t> gpu(DeviceState::Window::kPage / 4), cpu(gpu.size());
        std::string sources;
        for (std::uint64_t at = va; at < va + bytes;) {
            const std::uint64_t n = std::min<std::uint64_t>(va + bytes - at,
                                                            DeviceState::Window::kPage - (at % DeviceState::Window::kPage));
            std::fill(gpu.begin(), gpu.end(), 0);
            const std::string where = view(at, gpu.data(), cpu.data(), std::size_t(n));
            std::fwrite(gpu.data(), 1, std::size_t(n), f);
            for (std::size_t w = (16 - at % 16) % 16 / 4; follow && w + 3 < n / 4; w += 4) {
                const std::uint32_t* v = gpu.data() + w;
                const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
                if ((v[3] & 0xfff) != 0xfac || !base || !v[2] || nested.size() >= (1u << 12)) continue;
                const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
                const bool raw = ((v[3] >> 28) & 3) == 3;
                nested.push_back({base, stride && !raw ? std::uint64_t(stride) * v[2] : v[2]});
            }
            for (std::size_t w = (at % 8 ? 1 : 0); follow && w + 1 < n / 4; w += 2) {
                const std::uint32_t hi = gpu[w + 1];
                if (hi >= 1 && hi <= 0xff && pointed.size() < (1u << 18)) {  // and the next page, for a read across
                    const std::uint64_t page = (std::uint64_t(hi) << 32 | gpu[w]) & ~std::uint64_t(DeviceState::Window::kPage - 1);
                    const std::uint64_t offset = at - va + w * 4;
                    pointed.push_back({offset, page});
                    pointed.push_back({offset, page + DeviceState::Window::kPage});
                }
            }
            if (sources.find(where) == std::string::npos) sources += (sources.empty() ? "" : "; ") + where;
            at += n;
        }
        std::fclose(f);
        std::fprintf(index, "range %011llx %llx %s %s\n", (unsigned long long)va, (unsigned long long)bytes, name,
                     sources.c_str());
        std::fflush(index);
    };
    if (indirect) {
        if (index) std::fprintf(index, "indirect %011llx\n", (unsigned long long)argument_va);
        save_now(argument_va, 0x1000, false);
    }
    // Saved after the log lines, smallest first: the process ends soon after the device is lost (sp63 ended while
    // a 16 MiB range of a table the shader does not read was being copied out of VRAM).
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    const auto save = [&](std::uint64_t va, std::uint64_t bytes) { ranges.push_back({va, bytes}); };
    const auto words = [](const std::uint32_t* w, std::size_t n) {
        std::string out;
        char t[12];
        for (std::size_t i = 0; i < n; ++i) {
            std::snprintf(t, sizeof(t), " %08x", w[i]);
            out += t;
        }
        return out;
    };
    BT_WARN("gpu markers", "hung dispatch user SGPRs:%s\n", words(user_data.data(), 16).c_str());
    BT_WARN("gpu markers", "section page recopies so far: %llu; %llu over GPU writes in %zu pages\n",
            (unsigned long long)state->section_recopies, (unsigned long long)state->section_overwrites,
            state->overwritten_sections.size());
    BT_WARN("gpu markers", "mirror recopies so far: %llu; %llu over GPU writes (%llu changed by the title too) in %zu "
            "pages; %llu changed by the title\n", (unsigned long long)state->mirror_recopies,
            (unsigned long long)state->mirror_overwrites, (unsigned long long)state->mirror_both,
            state->overwritten_pages.size(), (unsigned long long)state->mirror_cpu_changes);
    // How far the shader reads each table (the index's table_extents): sp70's shader read past the 0x100 bytes saved
    // before, and its replay could not see the descriptor behind the fault. A dynamically indexed table: 64 KiB.
    std::array<std::int32_t, 32> extents{};
    const bool extents_known = pipeline_table_extents(reinterpret_cast<const void*>(pipeline), extents);
    for (int i = 0; i < 16; ++i) {
        const std::uint64_t table = user_data[i];
        if (table < 0x10000 || table % 16) continue;
        if (extents_known && !extents[i]) continue;  // the shader reads no table there (sp106: text read as V#s)
        const std::uint64_t reach = !extents_known ? 0x100 : extents[i] < 0 ? 0x10000
                                  : std::max<std::uint64_t>(0x100, std::uint64_t(extents[i]));
        std::uint32_t gpu[64] = {}, cpu[64] = {};
        const std::string where = view(table, gpu, cpu, sizeof(gpu));
        save(table, reach);
        BT_WARN("gpu markers", "  s%d = 0x%llx as a table (%s, read to +0x%llx): GPU%s%s\n", i, (unsigned long long)table,
                where.c_str(), (unsigned long long)reach, words(gpu, 64).c_str(),
                std::memcmp(gpu, cpu, sizeof(gpu)) ? (" | TITLE" + words(cpu, 64)).c_str() : "");
        int printed = 0;
        for (std::uint64_t chunk = 0; chunk < reach; chunk += 0x100) {
        if (chunk) view(table + chunk, gpu, cpu, sizeof(gpu));
        for (int d = 0; d < 16; ++d) {
            const std::uint32_t* v = gpu + d * 4;
            const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
            if (!base || !v[2]) continue;
            std::uint32_t g[16] = {}, c[16] = {};
            const std::string at = view(base, g, c, sizeof(g));
            {
                const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
                const bool raw = ((v[3] >> 28) & 3) == 3;
                save(base, stride && !raw ? std::uint64_t(stride) * v[2] : v[2]);
            }
            if (printed++ < 48)
                BT_WARN("gpu markers", "    V# at +0x%llx: base 0x%llx stride %u records %u (%s): GPU%s%s\n",
                        (unsigned long long)(chunk + d * 16), (unsigned long long)base, (v[1] >> 16) & 0x3fff, v[2],
                        at.c_str(), words(g, 16).c_str(),
                        std::memcmp(g, c, sizeof(g)) ? (" | TITLE" + words(c, 16)).c_str() : "");
        }
        }
    }
    // 64-bit addresses: register pairs with a high dword of 1..0xff (s[0:1], root views), the argument array s[0:1]
    // points at (its pairs, and dwords that are an address >> 8, as XboxBvhBuilder's sort reads its count)
    const auto pointer = [](std::uint32_t lo, std::uint32_t hi) {
        return hi >= 1 && hi <= 0xff ? (std::uint64_t(hi) << 32 | lo) : 0;
    };
    for (int i = 0; i + 1 < 32; ++i) {
        const std::uint64_t at = pointer(user_data[i], i == 0 ? (user_data[1] & 0xff) : user_data[i + 1]);
        if (!at) continue;
        std::uint32_t gpu[64] = {}, cpu[64] = {};
        const std::string where = view(at, gpu, cpu, sizeof(gpu));
        save(at, 4u << 20);  // as far as a root view is referenced (BVH buffers run past 64 KiB, sp106)
        BT_WARN("gpu markers", "  s[%d:%d] = 0x%llx as an address (%s): GPU%s%s\n", i, i + 1, (unsigned long long)at,
                where.c_str(), words(gpu, 32).c_str(),
                std::memcmp(gpu, cpu, 128) ? (" | TITLE" + words(cpu, 32)).c_str() : "");
        if (i != 0) continue;
        for (int k = 0; k < 32; ++k) {
            if (const std::uint64_t q = k + 1 < 64 ? pointer(gpu[k], gpu[k + 1]) : 0) save(q, 4u << 20);
            const std::uint64_t shifted = std::uint64_t(gpu[k]) << 8;
            if (gpu[k] && shifted >= 0x10000 && shifted < state->window.size) {
                std::uint32_t g[16] = {}, c[16] = {};
                const std::string w = view(shifted, g, c, sizeof(g));
                save(shifted, 0x1000);
                BT_WARN("gpu markers", "    argument %d << 8 = 0x%llx (%s): GPU%s%s\n", k, (unsigned long long)shifted,
                        w.c_str(), words(g, 16).c_str(),
                        std::memcmp(g, c, sizeof(g)) ? (" | TITLE" + words(c, 16)).c_str() : "");
            }
        }
    }
    // Smallest first, each once (a buffer several descriptors name was saved once per descriptor, e8)
    std::sort(ranges.begin(), ranges.end(),
              [](const auto& a, const auto& b) { return a.second != b.second ? a.second < b.second : a.first < b.first; });
    ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
    for (const auto& [va, bytes] : ranges) save_now(va, bytes, true);
    {
        // The buffers the saved descriptors name that no saved range covers, smallest first: at most 256 and 64 MiB
        std::sort(nested.begin(), nested.end(), [](const auto& a, const auto& b) { return a.second < b.second; });
        unsigned saved = 0, skipped = 0;
        std::uint64_t total = 0;
        std::unordered_set<std::uint64_t> seen;
        for (const auto& [va, bytes] : nested) {
            if (!seen.insert(va).second) continue;
            bool covered = false;
            for (const auto& [r, size] : ranges) covered |= va >= r && va + bytes <= r + std::min(size, range_cap);
            if (covered) continue;
            const std::uint64_t take = std::min(bytes, range_cap);
            if (saved >= follow_cap || (!capture && total + take > (64u << 20))) {
                ++skipped;
                continue;
            }
            save_now(va, take, false);
            ranges.push_back({va, take});
            total += take;
            ++saved;
        }
        BT_WARN("gpu markers", "descriptors inside saved ranges: %zu named, %u buffers saved (%llu MiB), %u over the "
                "cap\n", seen.size(), saved, (unsigned long long)(total >> 20), skipped);
    }
    {
        // The pointed-at pages no saved range covers, at most 256 (16 MiB)
        unsigned saved = 0, skipped = 0;
        std::stable_sort(pointed.begin(), pointed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::unordered_set<std::uint64_t> seen;
        std::size_t distinct = 0;
        for (const auto& [offset, page] : pointed) {
            if (!seen.insert(page).second) continue;
            ++distinct;
            bool covered = false;
            for (const auto& [va, bytes] : ranges)
                covered |= page >= va && page + DeviceState::Window::kPage <= va + std::min(bytes, range_cap);
            if (covered) continue;
            if (saved >= follow_cap) {
                ++skipped;
                continue;
            }
            save_now(page, DeviceState::Window::kPage, false);
            ++saved;
        }
        BT_WARN("gpu markers", "pointer pages: %zu named in the saved ranges, %u saved, %u over the cap\n",
                distinct, saved, skipped);
    }
    if (index) {
        std::fclose(index);
        BT_WARN("gpu markers", "the hung dispatch's inputs are in %s\n", dir.c_str());
        // The replay, ready to paste: Wine's Z: drive is the Linux root
        const auto linux_path = [](std::string p) {
            if (p.size() > 1 && (p[0] == 'Z' || p[0] == 'z') && p[1] == ':') p.erase(0, 2);
            std::replace(p.begin(), p.end(), '\\', '/');
            return p;
        };
        const char* shaders = std::getenv("BOOTYTRAP_SHADERS");
        if (shaders && *shaders && !info.shader.empty())
            BT_WARN("gpu markers", "replay: python3 -I tools/gpu_hang_replay.py %s/%s.spv %s\n",
                    linux_path(shaders).c_str(), info.shader.c_str(), linux_path(dir).c_str());
    }
    bootytrap::run_report::write_package("gpu-hang", "device lost");
}

bool diag_read_placed_title(std::uint64_t va, void* out, std::size_t bytes, std::uint64_t* heap_va, std::uint64_t* heap_bytes,
                            const void** title);

// DEBUG (BOOTYTRAP_CAPTURE_DISPATCH): the captured dispatch's tables and the buffers their descriptors name, as log
// lines: each descriptor the GPU reads next to the title's placed-heap copy of it, and each buffer's GPU bytes next to
// the title's memory over its whole range (to 4 MiB), with the host region it lies in. FSPX 519dbd1b (h10-h13) read
// its loop count from a buffer whose GPU bytes are FSPX program code.
void probe_dispatch(const std::array<std::uint32_t, 35>& user_data, std::uintptr_t pipeline) {
    DeviceState* state = g_arena_state;
    if (!state || !state->context) return;
    std::lock_guard lock(state->context->submit_mutex());
    // Root views behind a 64-bit argument-array pointer in the user SGPRs (XboxBvhBuilder's passes read their root
    // UAVs and SRV through s[0:1], after the root constants: LeafRehydration's u0/u1/t0 at +0x4c/+0x54/+0x5c). The
    // first 8 argument arrays are printed whole. Each 64-bit title address in them is compared once (a BVH is
    // rehydrated once), GPU against title over its first 256 KiB, stopping at a page the GPU does not see: reading
    // window slots back goes through the BAR, and h19's 3 MiB per dispatch held the submit lock until the freeze watch.
    {
        static std::mutex seen_mutex;
        static std::unordered_set<std::uint64_t> seen;
        static std::atomic<unsigned> printed{0};
        for (int i = 0; i + 1 < 16; ++i) {
            const std::uint32_t hi = user_data[i + 1];
            if (hi < 1 || hi > 0xff || user_data[i] % 16) continue;
            const std::uint64_t args = std::uint64_t(hi) << 32 | user_data[i];
            std::uint32_t a[32] = {}, at[32] = {};
            const std::string where = state->diag_view(args, a, at, sizeof a);
            if (printed.fetch_add(1, std::memory_order_relaxed) < 8) {
                std::string words;
                for (int k = 0; k < 32; ++k) {
                    char w[12];
                    std::snprintf(w, sizeof w, " %08x", a[k]);
                    words += w;
                }
                BT_WARN("probe", "  s[%d:%d] args 0x%llx (%s):%s\n", i, i + 1, (unsigned long long)args, where.c_str(),
                        words.c_str());
            }
            for (int k = 0; k + 1 < 32; ++k) {
                if (a[k + 1] < 1 || a[k + 1] > 0xff) continue;
                const std::uint64_t base = std::uint64_t(a[k + 1]) << 32 | a[k];
                {
                    std::lock_guard lock(seen_mutex);
                    if (seen.size() > 65536 || !seen.insert(base).second) continue;
                }
                std::vector<std::uint32_t> g(0x10000 / 4), c(g.size());
                std::uint64_t differ = 0, first = ~0ull, compared = 0;
                std::uint32_t fg = 0, fc = 0;
                std::string sources;
                for (std::uint64_t p = base; p < base + (256u << 10);) {
                    const std::uint64_t n = std::min<std::uint64_t>(base + (256u << 10) - p, 0x10000 - (p & 0xffff));
                    const std::string w = state->diag_view(p, g.data(), c.data(), std::size_t(n));
                    if (sources.find(w) == std::string::npos) sources += (sources.empty() ? "" : "; ") + w;
                    if (w.rfind("bound", 0) != 0 && w != "arena") break;  // not a page the GPU reads
                    for (std::size_t x = 0; x < n / 4; ++x)
                        if (g[x] != c[x]) {
                            if (first == ~0ull) {
                                first = p - base + x * 4;
                                fg = g[x];
                                fc = c[x];
                            }
                            ++differ;
                        }
                    compared += n;
                    p += n;
                }
                char at_text[24] = "-";
                if (first != ~0ull) std::snprintf(at_text, sizeof at_text, "+0x%llx", (unsigned long long)first);
                BT_WARN("probe", "  args +0x%x -> 0x%llx (%s): %llu of 0x%llx compared dwords differ, first at %s "
                        "(GPU %08x, title %08x)\n", k * 4, (unsigned long long)base, sources.c_str(),
                        (unsigned long long)differ, (unsigned long long)compared / 4, at_text, fg, fc);
            }
        }
    }
    std::array<std::int32_t, 32> extents{};
    const bool extents_known = pipeline_table_extents(reinterpret_cast<const void*>(pipeline), extents);
    // The resource heap a shader indexes directly (the dynamic table SGPR, the heap pointer after the root
    // arguments): each other user SGPR small enough to be a heap index names a slot. Each buffer descriptor found
    // there is compared, GPU against title, as the table buffers are (FSPX dfc40c19, h22: its root constant s6 picks
    // the slot of a buffer of per-group records whose bindless index then read an image descriptor)
    for (int r = 4; extents_known && r < 16; ++r) {
        if (extents[r] >= 0 || user_data[r] < 0x10000) continue;
        const std::uint64_t heap = user_data[r];
        for (int i = 4; i < r; ++i) {
            const std::uint32_t index = user_data[i];
            if (index >= 0x100000 || extents[i] != 0) continue;
            std::uint32_t slot[8] = {}, title[8] = {};
            const std::string where = state->diag_view(heap + std::uint64_t(index) * 32, slot, title, sizeof slot);
            std::uint64_t heap_va = 0, heap_bytes = 0;
            const void* title_heap = nullptr;
            std::uint32_t placed_words[8] = {};
            const bool placed = diag_read_placed_title(heap + std::uint64_t(index) * 32, placed_words, sizeof placed_words,
                                                       &heap_va, &heap_bytes, &title_heap);
            const std::uint64_t base = slot[0] | (std::uint64_t(slot[1] & 0xffff) << 32);
            const bool vsharp = (slot[3] & 0xfff) == 0xfac && base && slot[2];
            std::string result = "not a buffer descriptor";
            if (vsharp) {
                const std::uint32_t stride = (slot[1] >> 16) & 0x3fff;
                const bool raw = ((slot[3] >> 28) & 3) == 3;
                const std::uint64_t bytes = std::min<std::uint64_t>(stride && !raw ? std::uint64_t(stride) * slot[2] : slot[2],
                                                                    256u << 10);
                std::vector<std::uint32_t> g(0x10000 / 4), c(g.size());
                std::uint64_t differ = 0, first = ~0ull;
                std::uint32_t fg = 0, fc = 0;
                std::string sources;
                for (std::uint64_t p = base; p < base + bytes;) {
                    const std::uint64_t n = std::min<std::uint64_t>(base + bytes - p, 0x10000 - (p & 0xffff));
                    const std::string w = state->diag_view(p, g.data(), c.data(), std::size_t(n));
                    if (sources.find(w) == std::string::npos) sources += (sources.empty() ? "" : "; ") + w;
                    for (std::size_t x = 0; x < n / 4; ++x)
                        if (g[x] != c[x]) {
                            if (first == ~0ull) {
                                first = p - base + x * 4;
                                fg = g[x];
                                fc = c[x];
                            }
                            ++differ;
                        }
                    p += n;
                }
                char text[400];
                std::snprintf(text, sizeof text, "buffer 0x%llx + 0x%llx (%s): %llu dwords differ, first at +0x%llx "
                              "(GPU %08x, title %08x); %s", (unsigned long long)base, (unsigned long long)bytes,
                              sources.c_str(), (unsigned long long)differ, (unsigned long long)(first == ~0ull ? 0 : first),
                              fg, fc, diag_describe_va(base).c_str());
                result = text;
            }
            static std::atomic<unsigned> heap_lines{0};
            const bool differs = !vsharp || result.find(" 0 dwords differ") == std::string::npos ||
                                 (placed && std::memcmp(slot, placed_words, 16) != 0);
            if (!differs && heap_lines.fetch_add(1, std::memory_order_relaxed) >= 32) continue;
            BT_WARN("probe", "  heap s%d 0x%llx slot s%d = %u (%s): GPU %08x %08x %08x %08x | TITLE HEAP %08x %08x %08x "
                    "%08x%s; %s\n", r, (unsigned long long)heap, i, index, where.c_str(), slot[0], slot[1], slot[2],
                    slot[3], placed_words[0], placed_words[1], placed_words[2], placed_words[3],
                    placed ? "" : " (no placed heap)", result.c_str());
        }
    }
    for (int i = 4; i < 16; ++i) {
        const std::uint64_t table = user_data[i];
        if (table < 0x10000 || table % 16 || (extents_known && extents[i] <= 0)) continue;
        const std::uint64_t reach = extents_known ? std::uint64_t(extents[i]) : 0x100;
        std::vector<std::uint32_t> gpu(std::size_t((reach + 15) / 16 * 4)), cpu(gpu.size()), heap(gpu.size());
        for (std::uint64_t at = 0; at < reach;) {
            const std::uint64_t n = std::min<std::uint64_t>(reach - at, 0x10000 - ((table + at) & 0xffff));
            state->diag_view(table + at, gpu.data() + at / 4, cpu.data() + at / 4, std::size_t(n));
            at += n;
        }
        std::uint64_t heap_va = 0, heap_bytes = 0;
        const void* title_heap = nullptr;
        const bool placed = diag_read_placed_title(table, heap.data(), heap.size() * 4, &heap_va, &heap_bytes, &title_heap);
        BT_WARN("probe", "s%d = 0x%llx table, read to +0x%llx; %s\n", i, (unsigned long long)table,
                (unsigned long long)reach,
                placed ? ("placed heap at title " + std::to_string(reinterpret_cast<std::uintptr_t>(title_heap)) +
                          " (decimal), arena 0x" + [&] { char h[24]; std::snprintf(h, sizeof h, "%llx", (unsigned long long)heap_va); return std::string(h); }())
                               .c_str()
                       : "no placed heap covers it");
        for (std::size_t q = 0; q + 3 < gpu.size(); q += 4) {
            const std::uint32_t* v = gpu.data() + q;
            const bool differs = placed && std::memcmp(v, heap.data() + q, 16) != 0;
            // Every descriptor up to the shader's reach, not only those whose copies differ (the T#s' formats, sp308)
            BT_WARN("probe", "  +0x%zx GPU %08x %08x %08x %08x | TITLE HEAP %08x %08x %08x %08x%s\n", q * 4, v[0], v[1],
                    v[2], v[3], heap[q], heap[q + 1], heap[q + 2], heap[q + 3], differs ? "  <- differ" : "");
            // Decode and follow the title's words: a heap bound to its slab pages is what the GPU reads, and the
            // arena view of it reads zeros (sp313)
            if (placed) v = heap.data() + q;
            // The second half of a T# (decoded at q - 4) is no descriptor of its own
            if (q % 8 == 4 && q >= 4) {
                bootytrap::gfx10::ImageWords prev{};
                std::copy(v - 4, v + 4, prev.begin());
                if (bootytrap::gfx10::is_image(prev)) continue;
            }
            if (q % 8 == 0 && q + 8 <= gpu.size()) {
                bootytrap::gfx10::ImageWords words{};
                std::copy(v, v + 8, words.begin());
                bootytrap::gfx10::Image image{};
                if (bootytrap::gfx10::is_image(words) && !bootytrap::gfx10::decode(words, image))
                    continue;  // a T# whose fields don't decode: still no buffer
                if (bootytrap::gfx10::is_image(words)) {
                    BT_WARN("probe", "  +0x%zx T#: 0x%llx format %u (VkFormat %d) %ux%u, mips %u..%u, type %u; %s\n", q * 4,
                            (unsigned long long)image.address, image.format,
                            int(bootytrap::gfx10::vulkan_format(image.format)), image.width, image.height,
                            image.first_mip, image.first_mip + image.mip_count - 1, unsigned(image.type),
                            diag_describe_va(image.address).c_str());
                    continue;  // an image, no buffer to follow
                }
            }
            const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
            if ((v[3] & 0xfff) != 0xfac || !base || !v[2]) continue;
            const std::uint32_t stride = (v[1] >> 16) & 0x3fff;
            const bool raw = ((v[3] >> 28) & 3) == 3;
            const std::uint64_t bytes = stride && !raw ? std::uint64_t(stride) * v[2] : v[2];
            MEMORY_BASIC_INFORMATION mbi{};
            char host[200] = "VirtualQuery failed";
            if (VirtualQuery(reinterpret_cast<void*>(base), &mbi, sizeof(mbi)))
                std::snprintf(host, sizeof host, "allocation %p, region %p + 0x%llx, state 0x%lx protect 0x%lx type 0x%lx",
                              mbi.AllocationBase, mbi.BaseAddress, (unsigned long long)mbi.RegionSize, mbi.State,
                              mbi.Protect, mbi.Type);
            // 64 KiB at most: the compare reads window pages back through the BAR under the submit lock, and 4 MiB a
            // dispatch froze the queues (h19, and sp315/sp316 when a T# was read as a V#)
            const std::uint64_t span = std::min<std::uint64_t>(bytes, 64u << 10);
            std::vector<std::uint32_t> g(0x10000 / 4), c(g.size());
            std::uint64_t differ = 0, first = ~0ull;
            std::string where_all, pages;
            for (std::uint64_t at = base; at < base + span;) {
                const std::uint64_t n = std::min<std::uint64_t>(base + span - at, 0x10000 - (at & 0xffff));
                const std::string where = state->diag_view(at, g.data(), c.data(), std::size_t(n));
                if (where_all.find(where) == std::string::npos) where_all += (where_all.empty() ? "" : "; ") + where;
                std::uint64_t page_differ = 0;
                for (std::size_t w = 0; w < n / 4; ++w)
                    if (g[w] != c[w]) {
                        ++page_differ;
                        if (first == ~0ull) first = at - base + w * 4;
                    }
                if (page_differ) {
                    char p[64];
                    std::snprintf(p, sizeof p, " %llx:%llu", (unsigned long long)(at & ~0xffffull), (unsigned long long)page_differ);
                    pages += p;
                }
                differ += page_differ;
                at += n;
            }
            // Up to 512 bytes of the buffer (its whole record range when smaller): constants past 64 bytes (sp308)
            constexpr int kShown = 128;
            const int shown = int(std::min<std::uint64_t>(kShown, std::max<std::uint64_t>(16, (span + 3) / 4)));
            std::uint32_t g16[kShown] = {}, c16[kShown] = {};
            state->diag_view(base, g16, c16, std::size_t(shown) * 4);
            std::string gw, cw;
            for (int k = 0; k < shown; ++k) {
                char t2[12];
                std::snprintf(t2, sizeof t2, " %08x", g16[k]);
                gw += t2;
                std::snprintf(t2, sizeof t2, " %08x", c16[k]);
                cw += t2;
            }
            BT_WARN("probe", "  +0x%zx V# %08x %08x %08x %08x: base 0x%llx stride %u records %u = 0x%llx bytes; %s; "
                    "%s; host %s; GPU vs title over 0x%llx: %llu dwords differ%s%s\n", q * 4, v[0], v[1], v[2], v[3],
                    (unsigned long long)base, stride, v[2], (unsigned long long)bytes, where_all.c_str(),
                    diag_describe_va(base).c_str(), host, (unsigned long long)span, (unsigned long long)differ,
                    first == ~0ull ? "" : (", first at +0x" + [&] { char h[24]; std::snprintf(h, sizeof h, "%llx", (unsigned long long)first); return std::string(h); }()).c_str(),
                    pages.empty() ? "" : (" (by page" + pages + ")").c_str());
            BT_WARN("probe", "    GPU  %s\n    TITLE%s\n", gw.c_str(), cw.c_str());
        }
    }
}

int diag_tsharp_status(const std::uint32_t words[8]) {
    DeviceState* state = g_arena_state;
    if (!state) return -1;
    bootytrap::DescriptorKey key{};
    std::memcpy(key.data(), words, sizeof(key));
    std::lock_guard lock(state->descriptor_mutex);
    return state->image_entries.count(key) ? 1 : 0;
}

ID3D12Resource* diag_image_resource(std::uint64_t image_address) {
    std::lock_guard ids(g_image_ids_mutex);
    const auto it = g_image_ids.find(image_address);
    if (it == g_image_ids.end()) return nullptr;
    it->second->AddRef();
    return it->second;
}

bool diag_dump_resource(ID3D12Resource* resource, const std::string& file, std::string& summary) {
    if (!resource) return false;
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    char text[256];
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        std::snprintf(text, sizeof(text), "buffer of %llu bytes (not dumped)", (unsigned long long)desc.Width);
        summary = text;
        return false;
    }
    ID3D12Device* device = nullptr;
    if (FAILED(resource->GetDevice(IID_PPV_ARGS(&device)))) return false;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT rows = 0;
    UINT64 row_bytes = 0, total = 0;
    device->GetCopyableFootprints(&desc, 0, 1, 0, &footprint, &rows, &row_bytes, &total);
    device->Release();
    // A 3D texture's subresource holds every depth slice, and ReadFromSubresource without a box copies them all: the
    // buffer is sized for the whole depth (sized for one slice, a 17x17x17 LUT overran the heap by 16 slices and
    // corrupted it, sp22). The dump below keeps slice 0.
    const std::uint64_t depth = std::max<UINT>(footprint.Footprint.Depth, 1);
    if (!rows || !row_bytes || row_bytes * rows * depth > (256ull << 20)) return false;
    std::vector<std::uint8_t> bytes(std::size_t(row_bytes * rows * depth));
    const HRESULT hr = resource->ReadFromSubresource(bytes.data(), UINT(row_bytes), UINT(row_bytes * rows), 0, nullptr);
    if (FAILED(hr)) {
        std::snprintf(text, sizeof(text), "%llux%u format %u: ReadFromSubresource failed 0x%08lx",
                      (unsigned long long)desc.Width, desc.Height, unsigned(desc.Format), (unsigned long)hr);
        summary = text;
        return false;
    }
    std::uint64_t sum = 1469598103934665603ull, nonzero = 0;
    for (const std::uint8_t b : bytes) {
        sum = (sum ^ b) * 1099511628211ull;
        nonzero += b != 0;
    }
    const std::size_t texel = std::max<std::size_t>(1, std::size_t(row_bytes / std::max<UINT64>(1, desc.Width)));
    bool uniform = true;
    for (std::size_t i = texel; i < bytes.size() && uniform; i += texel)
        uniform = std::memcmp(bytes.data(), bytes.data() + i, texel) == 0;
    if (std::FILE* f = std::fopen(file.c_str(), "wb")) {
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
    }
    std::string first;
    for (std::size_t i = 0; i < std::min<std::size_t>(texel, 16); ++i) {
        char b[4];
        std::snprintf(b, sizeof(b), "%02x", bytes[i]);
        first += b;
    }
    std::snprintf(text, sizeof(text),
                  "%llux%u format %u row %llu rows %u: checksum %016llx, %.1f%% nonzero bytes, %s (first texel %s)",
                  (unsigned long long)desc.Width, desc.Height, unsigned(desc.Format), (unsigned long long)row_bytes,
                  rows, (unsigned long long)sum, 100.0 * double(nonzero) / double(bytes.size()),
                  uniform ? "UNIFORM" : "varied", first.c_str());
    summary = text;
    return true;
}

void set_written_query(WrittenQuery query) { g_written_query.store(query, std::memory_order_release); }

namespace {

bool read_placed_title(std::uint64_t va, std::uint8_t* out, std::size_t bytes);

// The buffer ranges the first `count` buffer descriptors (V#) of a table name, merged into `ranges` (base -> largest
// size, capped at 4 MiB as a root view is)
void collect_table_buffers(std::uint64_t table, unsigned count, std::unordered_map<std::uint64_t, std::uint64_t>& ranges) {
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped || !table) return;
    // Read where the title wrote the table, never from the arena: the arena is BAR-mapped device memory, which the CPU
    // reads uncached (sp213: this read was a third of the submit thread in the world). A table in a placed descriptor
    // heap is in the heap's title memory; any other is the title's memory at its VA, which the arena only mirrors
    std::vector<std::uint8_t> copy(std::size_t(count) * descriptor_size);
    static auto& scanned = bootytrap::stats::named("table_buffers.scanned_bytes");
    scanned.fetch_add(std::int64_t(copy.size()), std::memory_order_relaxed);
    if (!read_placed_title(table, copy.data(), copy.size())) copy_readable(copy.data(), table, copy.size());
    for (unsigned i = 0; i < count; ++i) {
        std::uint32_t d[4];
        std::memcpy(d, copy.data() + std::size_t(i) * descriptor_size, sizeof(d));
        if (!d[0] || (d[3] >> 30) != 0 || !d[2]) continue;  // empty, or not a buffer V#
        const std::uint64_t base = d[0] | std::uint64_t(d[1] & 0xffff) << 32;
        const std::uint64_t stride = (d[1] >> 16) & 0x3fff;
        const bool raw = ((d[3] >> 28) & 3) == 3;  // OOB_SELECT raw: NUM_RECORDS is bytes, whatever the stride
        const std::uint64_t bytes = std::min<std::uint64_t>(stride && !raw ? stride * d[2] : d[2], 4u << 20);
        auto& most = ranges[base];
        most = std::max(most, bytes);
    }
}

}  // namespace

void sync_table_buffers(std::uint64_t table, unsigned count) {
    BT_SECTION("sync_table_buffers");
    std::unordered_map<std::uint64_t, std::uint64_t> ranges;
    collect_table_buffers(table, count, ranges);
    for (const auto& [base, bytes] : ranges) sync_title_mirror(base, bytes);
}

// The buffers of every table of a submission, each synced once (sp125: the same buffers sit in many tables; 20k calls
// cost 7.7 s, each buffer's pages noted again per table)
void sync_tables_buffers(std::span<const std::pair<std::uint64_t, unsigned>> tables) {
    BT_SECTION("sync_table_buffers");
    std::unordered_map<std::uint64_t, std::uint64_t> ranges;
    for (const auto& [table, count] : tables) collect_table_buffers(table, count, ranges);
    static auto& unique = bootytrap::stats::named("table_buffers.synced");
    unique.fetch_add(std::int64_t(ranges.size()), std::memory_order_relaxed);
    for (const auto& [base, bytes] : ranges) sync_title_mirror(base, bytes);
}

namespace {

// The Vulkan format for a texture this layer can create, with the D24 fallback; VK_FORMAT_UNDEFINED, after a log
// line, when it cannot. Committed and placed textures share it so both refuse the same formats for the same reason.
Format texture_format(const DeviceState& device, const D3D12_RESOURCE_DESC& desc) {
    Format format = vulkan_format(desc.Format, desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    if (format.format == VK_FORMAT_D24_UNORM_S8_UINT && !device.depth_usable(format.format)) {
        log_once("depth-stencil texture stored as D32_SFLOAT_S8_UINT (no D24_UNORM_S8_UINT here); DXGI format", desc.Format);
        format.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
    }
    if (format.format == VK_FORMAT_D16_UNORM_S8_UINT && !device.depth_usable(format.format)) {
        log_once("depth-stencil texture stored as D32_SFLOAT_S8_UINT (no D16_UNORM_S8_UINT here); DXGI format", desc.Format);
        format.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
    }
    if (format.format == VK_FORMAT_UNDEFINED) log_once("texture format not supported yet:", desc.Format);
    return format;
}

// The castable-format list a committed or placed texture was created with, mapped to Vulkan (D3D-85's committed
// path, D3D-90's placed one). Each format must map and be the same texel size as the resource's: the host PC
// runtime refuses other sizes, and a size-mismatched VkImageFormatListCreateInfo is a Vulkan validation error
// (VUID-VkImageCreateInfo-pNext-06722). A nonzero count with a null list is no list. E_INVALIDARG on a bad format.
HRESULT castable_view_formats(const Format& format, UINT32 count, const DXGI_FORMAT* castable,
                              std::vector<VkFormat>& out) {
    if (!count || !castable) return S_OK;
    const bool depth = (format.aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
    const bootytrap::BlockFormat own = bootytrap::block_format(format.format, format.aspects);
    for (UINT32 i = 0; i < count; ++i) {
        const Format cast = vulkan_format(castable[i], depth);
        if (cast.format == VK_FORMAT_UNDEFINED) {
            log_once("castable format not supported yet:", castable[i]);
            return E_INVALIDARG;
        }
        const bootytrap::BlockFormat block = bootytrap::block_format(cast.format, cast.aspects);
        if (own.bytes && block.bytes && (block.bytes != own.bytes || block.block != own.block)) {
            log_once("castable format is a different texel size than the resource:", castable[i]);
            return E_INVALIDARG;
        }
        if (std::find(out.begin(), out.end(), cast.format) == out.end()) out.push_back(cast.format);
    }
    return S_OK;
}

// Argument checks the host PC runtime makes (without the debug layer) before it creates anything, so the layer
// returns the same HRESULTs. Each rule was measured against the host runtime by d3d12_vulkan_device_test
// (compare_invalid_arguments, D3D-49); the texture size, mip, sample-count and alignment rules are in
// GetResourceAllocationInfo's allocation(), which CreateCommittedResource also applies.

// The typeless format a DXGI format can be cast within, or the format itself when it has no such family.
DXGI_FORMAT format_family(DXGI_FORMAT format) {
    const int f = int(format);
    const auto in = [f](int first, int last) { return f >= first && f <= last; };
    if (in(1, 4)) return DXGI_FORMAT_R32G32B32A32_TYPELESS;
    if (in(5, 8)) return DXGI_FORMAT_R32G32B32_TYPELESS;
    if (in(9, 14)) return DXGI_FORMAT_R16G16B16A16_TYPELESS;
    if (in(15, 18)) return DXGI_FORMAT_R32G32_TYPELESS;
    if (in(19, 22)) return DXGI_FORMAT_R32G8X24_TYPELESS;
    if (in(23, 25)) return DXGI_FORMAT_R10G10B10A2_TYPELESS;
    if (in(27, 32)) return DXGI_FORMAT_R8G8B8A8_TYPELESS;
    if (in(33, 38)) return DXGI_FORMAT_R16G16_TYPELESS;
    if (in(39, 43)) return DXGI_FORMAT_R32_TYPELESS;
    if (in(44, 47) || in(118, 120)) return DXGI_FORMAT_R24G8_TYPELESS;
    if (in(48, 52)) return DXGI_FORMAT_R8G8_TYPELESS;
    if (in(53, 59)) return DXGI_FORMAT_R16_TYPELESS;
    if (in(60, 64)) return DXGI_FORMAT_R8_TYPELESS;
    if (in(70, 72)) return DXGI_FORMAT_BC1_TYPELESS;
    if (in(73, 75)) return DXGI_FORMAT_BC2_TYPELESS;
    if (in(76, 78)) return DXGI_FORMAT_BC3_TYPELESS;
    if (in(79, 81)) return DXGI_FORMAT_BC4_TYPELESS;
    if (in(82, 84)) return DXGI_FORMAT_BC5_TYPELESS;
    if (f == 87 || in(90, 91)) return DXGI_FORMAT_B8G8R8A8_TYPELESS;
    if (f == 88 || in(92, 93)) return DXGI_FORMAT_B8G8R8X8_TYPELESS;
    if (in(94, 96)) return DXGI_FORMAT_BC6H_TYPELESS;
    if (in(97, 99)) return DXGI_FORMAT_BC7_TYPELESS;
    return format;
}

// ALLOW_DEPTH_STENCIL: the host accepts every format of a family with a depth member (R32_FLOAT and R16_FLOAT
// included) and nothing else.
bool depth_stencil_family(DXGI_FORMAT format) {
    const DXGI_FORMAT family = format_family(format);
    return family == DXGI_FORMAT_R32_TYPELESS || family == DXGI_FORMAT_R16_TYPELESS ||
           family == DXGI_FORMAT_R24G8_TYPELESS || family == DXGI_FORMAT_R32G8X24_TYPELESS;
}

// ALLOW_RENDER_TARGET: the host refuses the families below and accepts the rest, D32_FLOAT, D16_UNORM,
// R9G9B9E5_SHAREDEXP and NV12 among them. R32G32B32 is the driver's answer (refused by both AMD drivers measured,
// accepted by WARP); it is refused here, since Vulkan drivers rarely render to it.
bool render_target_family(DXGI_FORMAT format) {
    switch (format_family(format)) {
        case DXGI_FORMAT_R32G32B32_TYPELESS:
        case DXGI_FORMAT_R32G8X24_TYPELESS:
        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_R1_UNORM:
        case DXGI_FORMAT_R8G8_B8G8_UNORM:
        case DXGI_FORMAT_G8R8_G8B8_UNORM:
        case DXGI_FORMAT_BC1_TYPELESS:
        case DXGI_FORMAT_BC2_TYPELESS:
        case DXGI_FORMAT_BC3_TYPELESS:
        case DXGI_FORMAT_BC4_TYPELESS:
        case DXGI_FORMAT_BC5_TYPELESS:
        case DXGI_FORMAT_BC6H_TYPELESS:
        case DXGI_FORMAT_BC7_TYPELESS:
            return false;
        default:
            return true;
    }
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

// Title-placed shader-visible heaps (set_descriptor_heap_placement): CPU bytes in title memory, mirrored to the arena.
struct PlacedHeap {
    const std::uint8_t* cpu;
    std::uint8_t* arena;
    std::size_t bytes;
    // What the arena holds, in RAM: the arena is BAR-mapped, so a sync compares here and writes only what changed
    std::shared_ptr<std::uint8_t[]> shadow;
    // The heap's arena pages are bound to its title memory's slab pages: the GPU reads what the title wrote, nothing
    // is copied, and the shadow (kept by mirror_placed) is only read for the V#s a submit's tables name
    bool direct = false;
};
std::atomic<DescriptorHeapPlacement> g_heap_placement{nullptr};
std::mutex g_placed_heaps_mutex;
std::vector<PlacedHeap> g_placed_heaps;

// Heap-indexing shaders read any slot of the heap, not only the bound tables sync_table_descriptors copies per submit,
// so a descriptor the layer writes into a placed heap reaches the arena at once. The title's own descriptor writes
// (bindless slots via device slots 17/18/24, game_scarlett_master 0x14555eb70, 0x140164ee0) all come through here.
// DEBUG (BOOTYTRAP_WATCH_DESCRIPTOR=<console VA of a descriptor slot>): every write the layer makes there, with the
// bytes and the game code that asked for it
void watch_descriptor_write(std::uint64_t va, const std::uint8_t* bytes, std::size_t size) {
    static const std::uint64_t watched = [] {
        const char* v = std::getenv("BOOTYTRAP_WATCH_DESCRIPTOR");
        return v && *v ? std::strtoull(v, nullptr, 0) : 0ull;
    }();
    if (!watched || watched < va || watched >= va + size) return;
    static std::atomic<unsigned> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) >= 64) return;
    std::uint32_t d[8] = {};
    std::memcpy(d, bytes + (watched - va), std::min<std::size_t>(32, va + size - watched));
    void* frames[24] = {};
    const USHORT n = RtlCaptureStackBackTrace(0, 24, frames, nullptr);
    std::string chain;
    const auto game = reinterpret_cast<std::uintptr_t>(GetModuleHandleA(nullptr));
    for (USHORT f = 0; f < n; ++f) {
        const auto a = reinterpret_cast<std::uintptr_t>(frames[f]);
        char text[32];
        std::snprintf(text, sizeof(text), " %llx", (unsigned long long)a);
        if (a >= 0x140000000 && a < 0x150000000) chain += text;  // the game's own code
    }
    (void)game;
    BT_WARN("descriptor watch", "0x%llx written (%zu bytes from 0x%llx): %08x %08x %08x %08x %08x %08x %08x %08x; as a "
            "V#: base 0x%llx stride %u records %u; game frames:%s\n", (unsigned long long)watched, size,
            (unsigned long long)va, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
            (unsigned long long)(d[0] | (std::uint64_t(d[1] & 0xffff) << 32)), (d[1] >> 16) & 0x3fff, d[2],
            chain.c_str());
}

// The title-side bytes at arena VA `va` when a placed descriptor heap covers [va, va + bytes)
bool read_placed_title(std::uint64_t va, std::uint8_t* out, std::size_t bytes) {
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped) return false;
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        const std::uint64_t start = std::uint64_t(h.arena - state->arena.mapped);
        if (va < start || va + bytes > start + h.bytes) continue;
        std::memcpy(out, (h.direct ? h.shadow.get() : h.cpu) + (va - start), bytes);
        return true;
    }
    return false;
}

void mirror_placed(std::uintptr_t cpu, std::size_t bytes) {
    if (!cpu || !bytes) return;
    const auto* p = reinterpret_cast<const std::uint8_t*>(cpu);
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        if (p < h.cpu || p >= h.cpu + h.bytes) continue;
        const std::size_t n = std::min(bytes, std::size_t(h.cpu + h.bytes - p));
        if (!h.direct) std::memcpy(h.arena + (p - h.cpu), p, n);
        std::memcpy(h.shadow.get() + (p - h.cpu), p, n);
        if (g_arena_state && g_arena_state->arena.mapped)
            watch_descriptor_write(std::uint64_t(h.arena - g_arena_state->arena.mapped) + std::uint64_t(p - h.cpu), p, n);
        return;
    }
}

struct PlacedWrite {
    std::uintptr_t cpu;
    std::size_t bytes;
    ~PlacedWrite() { mirror_placed(cpu, bytes); }
};

// Binds a placed heap's arena pages to the slab pages of its title memory, when both are whole 64 KiB pages and every
// one is on a slab: the GPU then reads the descriptors the title writes, with nothing copied per submit (sp213-sp215:
// the copies and compares read slab memory, which the CPU maps uncached, and took 70% of the submit thread)
bool place_direct(DeviceState& device, VkDeviceSize arena_va, const std::uint8_t* title, std::size_t bytes) {
    constexpr VkDeviceSize kPage = DeviceState::Window::kPage;
    const auto title_va = reinterpret_cast<std::uint64_t>(title);
    const char* off = std::getenv("BOOTYTRAP_HEAP_DIRECT");
    if ((off && *off == '0') || device.window.buffers.empty() || arena_va % kPage || title_va % kPage || bytes % kPage)
        return false;
    std::vector<std::tuple<std::uint64_t, VkDeviceMemory, VkDeviceSize>> binds;
    for (std::size_t at = 0; at < bytes; at += kPage) {
        std::uint64_t memory = 0, offset = 0;
        if (!rt::d3d12_xs::title_slab_page(title_va + at, memory, offset)) return false;
        binds.emplace_back(arena_va + at, reinterpret_cast<VkDeviceMemory>(memory), VkDeviceSize(offset));
    }
    std::lock_guard lock(device.window.heap_binds_mutex);
    device.window.heap_binds.insert(device.window.heap_binds.end(), binds.begin(), binds.end());
    return true;
}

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
            std::memset(cpu_, 0, std::size_t(bytes));
            if (const DescriptorHeapPlacement place = g_heap_placement.load(std::memory_order_acquire)) {
                if (auto* title = static_cast<std::uint8_t*>(place(std::size_t(bytes)))) {
                    placed_ = true;
                    cpu_ = title;
                    std::lock_guard lock(g_placed_heaps_mutex);
                    g_placed_heaps.push_back({title, device.arena.mapped + arena_offset_, std::size_t(bytes),
                                              std::shared_ptr<std::uint8_t[]>(new std::uint8_t[std::size_t(bytes)]())});
                    const bool direct = place_direct(device, arena_offset_, title, std::size_t(bytes));
                    if (direct) g_placed_heaps.back().direct = true;
                    MEMORY_BASIC_INFORMATION mbi{};
                    VirtualQuery(title, &mbi, sizeof(mbi));
                    BT_INFO("d3d12", "placed descriptor heap %p + %llu bytes: %s, host protect 0x%lx type 0x%lx\n",
                            static_cast<void*>(title), (unsigned long long)bytes,
                            direct ? "on title slabs, bound at its GPU address (no copies)"
                            : rt::d3d12_xs::title_slab_backed(reinterpret_cast<std::uint64_t>(title), std::size_t(bytes))
                                ? "on a title slab, copied (not page-aligned)"
                                : "not on a slab, copied",
                            (unsigned long)mbi.Protect, (unsigned long)mbi.Type);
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
    D3D12_DESCRIPTOR_HEAP_DESC STDMETHODCALLTYPE GetDesc() override {
        D3D12_DESCRIPTOR_HEAP_DESC desc = desc_;
        if (!desc.NodeMask) desc.NodeMask = 1;
        return desc;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE STDMETHODCALLTYPE GetCPUDescriptorHandleForHeapStart() override {
        return {reinterpret_cast<SIZE_T>(cpu_)};
    }
    D3D12_GPU_DESCRIPTOR_HANDLE STDMETHODCALLTYPE GetGPUDescriptorHandleForHeapStart() override {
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

// Deferred uploads' staging buffers, unregistered and freed by reap_staging (outside the queues' locks)
std::mutex g_reap_mutex;
std::vector<std::function<void()>> g_reap;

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

    ~Resource() override {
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
            if (buffer_va_ && buffer_va_ != gpu_va_) device_.context->unregister_acceleration_structure(buffer_va_);
            device_.context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::acceleration_structure, accel_);
        }
        if (image_address_) device_.forget_image(image_address_);
        device_.context->remove_resource(id());
        if (window_mirror_) device_.remove_window_mirror(va_);
        if (!title_tiles_.empty()) {  // its pool tiles go back, after the quarantine (title_tiles)
            std::lock_guard lock(device_.staging_mutex);
            for (const auto& [index, slot] : title_tiles_) device_.tile_pool.quarantine.push_back({device_.tile_pool.calls, slot});
        }
        if (in_arena_) device_.arena_release(arena_offset_, desc_.Width, DeviceState::arena_buffer);
        if (image_ && !sparse_image_)
            device_.context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::image, image_);
        if (buffer_) device_.context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::buffer, buffer_);
        if (memory_) device_.context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::device_memory, memory_);
        if (pooled_.block)  // after the image: the deletion queue runs in order
            device_.context->defer_call([device = &device_, range = pooled_] { device->pool_release(range); });
    }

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
    HRESULT create_buffer(D3D12_RESOURCE_STATES initial_state = D3D12_RESOURCE_STATE_COMMON) {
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
        if (!host && !(heap_flags_ & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED))
            device_.context->zero_on_next_submit(id(), buffer_);
        return S_OK;
    }

    // A buffer on the caller's own pages (Xbox device slot 133, create_buffer_at_host_address): `address` is imported
    // with VK_EXT_external_memory_host and the buffer bound to it at offset 0, so the CPU's writes there are the GPU's
    // reads with no copy. Its console VA is `address` itself, the VA the title chose, so vertex, index and immediate
    // writes the title names by that VA find this buffer (VulkanContext::buffer_at). A shader that adds heap_base to
    // that VA does not reach it: the title's own V#s into these pages need the single address space of
    // docs/d3d12_vulkan.md section 3.3, which this does not decide. The pages stay the caller's: nothing is zeroed.
    HRESULT create_host_buffer(void* address) {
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

    // The title's pages could not be imported (create_host_buffer): a host-visible buffer of the same size at the same
    // GPU addresses stands in, and the ranges the GPU reads are copied into it from the title's pages
    // (sync_title_mirror, called as the console list binds them).
    HRESULT create_mirror_buffer(void* address) {
        auto& vk = device_.context->vk;
        const auto start = reinterpret_cast<std::uintptr_t>(address);
        if (!address || !desc_.Width) return E_INVALIDARG;
        // In the arena at the title's own VA when it reaches that far (BOOTYTRAP_ARENA_MB): shaders address memory as
        // heap base + VA, so only there do their loads find the mirrored bytes.
        if (device_.arena.mapped && device_.arena_reserve(start, desc_.Width)) {
            // Slab memory: the window binds the title's pages there, so the title's bytes are the buffer's
            const bool slab = rt::d3d12_xs::title_slab_backed(start, desc_.Width);
            mapped_ = slab ? address : device_.arena.mapped + start;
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
        register_title_mirror(start, desc_.Width, static_cast<const std::uint8_t*>(address),
                              static_cast<std::uint8_t*>(mirror));
        return S_OK;
    }

    HRESULT create_sparse_buffer() {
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

    // A sparse image with the D3D12 tiling `tiling` (any format with a standard tile shape, mips, the packed tail):
    // made only when the driver's tiling is the same (its tile shape, and its mip tail = the packed tail).
    HRESULT create_sparse_image(const bootytrap::ResourceTiling& tiling) {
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
            static std::atomic<int> said{0};
            if (said.fetch_add(1, std::memory_order_relaxed) < 8)
                BT_INFO("d3d12", "sparse image %llux%u format %d mips %u: the driver's mip tail (from mip %u, %llu bytes) is "
                        "not the packed tail (from mip %u, %u tiles); a full image instead\n",
                        (unsigned long long)desc_.Width, desc_.Height, int(desc_.Format), unsigned(create.info.mipLevels),
                        image_requirements.imageMipTailFirstLod, (unsigned long long)image_requirements.imageMipTailSize,
                        tiling.standard_mips, tiling.packed_tiles);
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
        binding_.not_zeroed = true;
        binding_.simultaneous_access = true;
        binding_.sampled_in_general = true;
        device_.context->add_sparse_resource(id(), binding_, std::move(sparse));
        return S_OK;
    }

    // A placed buffer is a range of the heap's arena memory: it has no VkBuffer of its own and its console VA is
    // where it sits in the arena. The arena is host-visible, so an upload or readback place maps that same range.
    HRESULT create_placed_buffer() {
        if (!device_.arena.mapped) return E_OUTOFMEMORY;
        if (cpu_visible()) mapped_ = device_.arena.mapped + va_;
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

    HRESULT create_texture(const Format& format, const std::vector<VkFormat>& castable = {}) {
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
            static std::atomic<int> said{0};
            if (said.fetch_add(1, std::memory_order_relaxed) < 16)
                BT_INFO("d3d12", "shared render target at 0x%llx not shared: vkCreateImage with sparse binding gave %d\n",
                        (unsigned long long)shared_target_va_, int(created));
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
        binding.not_zeroed = (heap_flags_ & D3D12_HEAP_FLAG_CREATE_NOT_ZEROED) != 0 ||
                             (shared_target_va_ != 0 && !shared_target_zero());
        // With the bindless set, a view's descriptor has one layout for as long as it lives (bind_image).
        binding.sampled_in_general = device_.bindless != nullptr;
        format_ = format.format;
        r9g9b9e5_as_r32_uint_ = format.r9g9b9e5_as_r32_uint;
        aspects_ = format.aspects;
        image_address_ = device_.next_image_address.fetch_add(256);
        {
            std::lock_guard ids(g_image_ids_mutex);
            g_image_ids[image_address_] = this;
        }
        binding_ = binding;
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

    // D3D12 reports the placement alignment of a description that left it 0: 64 KiB, or 4 MiB for a multisampled
    // texture. One the description asked for is kept. Measured on the PC runtime and WARP (d3d12_resource_desc_test).
    D3D12_RESOURCE_DESC STDMETHODCALLTYPE GetDesc() override {
        D3D12_RESOURCE_DESC desc = desc_;
        if (!desc.Alignment) {
            desc.Alignment = (desc.SampleDesc.Count > 1 && !is_tiled_layout(desc.Layout))
                                 ? D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT
                                 : D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        }
        return desc;
    }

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
                            std::array<VkDeviceSize, 3>* shared_bytes, std::uint32_t& dedicated_type) {
        constexpr VkDeviceSize kPage = 0x10000;
        static std::atomic<int> refused{0};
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
        }
        static std::atomic<int> said{0};
        if (said.fetch_add(1, std::memory_order_relaxed) < 16)
            BT_INFO("d3d12", "shared render target at 0x%llx: %llu pages, %llu of them the title's in %zu runs\n",
                    (unsigned long long)shared_target_va_, (unsigned long long)pages, (unsigned long long)own_from,
                    binds.size() - (own_from < pages ? 1 : 0));
        std::lock_guard lock(device_.window.image_binds_mutex);
        device_.window.image_binds.push_back({image, std::move(binds)});
        memory_ = tail.release();
        return true;
    }

    //
    // The node masks read back as the one node of a single adapter (0 becomes 1), and the heap flags as the runtime
    // resolves them: the caller's, without the two creation-only bits (CREATE_NOT_RESIDENT, CREATE_NOT_ZEROED), plus
    // the DENY bits of the resource classes this resource is not (buffers 0xC0, textures without render-target or
    // depth use 0x44, the others 0x84). Measured on the PC runtime and WARP (d3d12_node_mask_test).
    HRESULT STDMETHODCALLTYPE GetHeapProperties(D3D12_HEAP_PROPERTIES* properties, D3D12_HEAP_FLAGS* flags) override {
        if (reserved_) return E_INVALIDARG;
        if (properties) {
            *properties = heap_;
            if (!properties->CreationNodeMask) properties->CreationNodeMask = 1;
            if (!properties->VisibleNodeMask) properties->VisibleNodeMask = 1;
        }
        if (flags) *flags = resolved_heap_flags();
        return S_OK;
    }

    D3D12_HEAP_FLAGS resolved_heap_flags() const {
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

    // Buffers on upload and readback heaps are mapped persistently; the ranges are hints, as on D3D12, except that
    // the host runtime refuses a non-empty read range that ends past the buffer. A texture in a CPU-visible heap has
    // no pointer to give (its layout is the driver's), so D3D12 only lets it be mapped with a null pointer, before
    // WriteToSubresource/ReadFromSubresource.
    HRESULT STDMETHODCALLTYPE Map(UINT subresource, const D3D12_RANGE* read, void** data) override {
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
    HRESULT write_regions(const TextureWrite* writes, std::size_t count) {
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
        // A deferred upload's staging is not freed by its last owner, which can be the deletion queue's drain inside
        // a queue's recording, where remove_resource would take the resource lock again (sp218 hung so): it goes to
        // reap_staging, which unregisters and frees it outside those locks
        std::shared_ptr<Staging> held(new Staging, [](Staging* st) {
            if (!st->registered) {
                delete st;
                return;
            }
            std::lock_guard lock(g_reap_mutex);
            g_reap.push_back([st] {
                Resource* target = st->target;
                delete st;
                if (target) target->Release();
            });
        });
        Staging& staging = *held;
        if (!staging.create(device_, size, false)) return E_OUTOFMEMORY;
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
            device_.context->add_resource(staging.id(), staging.binding);
            staging.registered = true;
            AddRef();  // release_retired_textures may drop it before the batch is recorded
            staging.target = this;
            bootytrap::pending_uploads->push_back({std::move(list), held});
            return S_OK;
        }
        return staging.execute(device_, list) ? S_OK : E_FAIL;
    }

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
    bool region(UINT subresource, const D3D12_BOX* box, Region& out) const {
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

    HRESULT cpu_copy(bool write, UINT subresource, const D3D12_BOX* box, void* data, UINT row_pitch,
                     UINT depth_pitch) {
        if (!image_ || !data) return E_INVALIDARG;
        Region r{};
        if (!region(subresource, box, r)) return E_INVALIDARG;
        if (!r.rows || !r.slices) return S_OK;  // an empty box: nothing to copy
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

    // Tightly packed `memory` to or from the region, with VK_EXT_host_image_copy.
    bool host_copy(bool write, const Region& r, void* memory) {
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

    // Every subresource of a new host-transfer image to GENERAL, zero-filled unless the heap said not to.
    bool host_initialize() {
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
        Resource* target = nullptr;  // a deferred upload's texture, referenced until its batch has run (sp221)

        bootytrap::ResourceId id() const { return reinterpret_cast<bootytrap::ResourceId>(&binding); }

        bool create(DeviceState& state, std::uint64_t size, bool read_back) {
            device = &state;
            auto& vk = state.context->vk;
            const VkDevice dev = state.info.device;
            binding.size = size;
            VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            info.size = size;
            info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;  // storage: D24 depth conversion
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
                                     read_back ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0)};
            return memory && vk.vkBindBufferMemory(dev, binding.buffer, memory.get(), 0) == VK_SUCCESS &&
                   vk.vkMapMemory(dev, memory.get(), 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS;
        }

        bool execute(DeviceState& state, const bootytrap::CommandList& list) {
            state.context->add_resource(id(), binding);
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
            state.context->remove_resource(id());
            if (result != bootytrap::ReplayResult::success)
                log_once("WriteToSubresource/ReadFromSubresource staging copy failed; replay result", int(result));
            return result == bootytrap::ReplayResult::success;
        }

        ~Staging() {
            // Deferred uploads reach here through reap_staging after completion.
            if (registered) device->context->remove_resource(id());
        }
    };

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
    D3D12_HEAP_DESC STDMETHODCALLTYPE GetDesc() override {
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

// The ID3DBlob GetCachedBlob returns.
class CachedBlob final : public ID3DBlob {
public:
    explicit CachedBlob(std::vector<std::uint8_t> bytes) : bytes_(std::move(bytes)) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override {
        if (!out) return E_POINTER;
        if (riid == __uuidof(IUnknown) || riid == __uuidof(ID3D10Blob)) {
            AddRef();
            *out = static_cast<ID3DBlob*>(this);
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG left = --refs_;
        if (!left) delete this;
        return left;
    }
    LPVOID STDMETHODCALLTYPE GetBufferPointer() override { return bytes_.data(); }
    SIZE_T STDMETHODCALLTYPE GetBufferSize() override { return bytes_.size(); }

private:
    std::vector<std::uint8_t> bytes_;
    std::atomic<ULONG> refs_{1};
};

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

void key_root_signature(bootytrap::cached_pso::KeyBuilder& key, ID3D12RootSignature* signature);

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

// CachedPSO as the PC runtime checks it before creating the PSO (src/cached_pso.h has the measured answers).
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
        const char* v = std::getenv("BOOTYTRAP_COMPILE_THREADS");
        const unsigned asked = v ? unsigned(std::strtoul(v, nullptr, 10)) : 0;
        const unsigned n = asked ? asked : std::max(1u, std::thread::hardware_concurrency() / 4);
        BT_INFO("d3d12", "%u pipeline compile threads, and one more for held batches' compiles\n", n);
        for (unsigned i = 0; i < n; ++i) threads_.emplace_back([this] { work(false); });
        // A batch held for its pipelines (VulkanQueue::execute) gets the width the submission's own compile pass had
        threads_.emplace_back([this] { work(true); });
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
    void work(bool urgent_only) {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return !urgent_.empty() || (!urgent_only && !tasks_.empty()); });
                auto& from = !urgent_.empty() ? urgent_ : tasks_;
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
    std::deque<std::function<void()>> tasks_, urgent_;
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

    std::size_t limit_ = [] {
        const char* v = std::getenv("BOOTYTRAP_COMPILE_BUDGET_MB");
        return std::size_t(v ? std::strtoull(v, nullptr, 10) : 6) << 20;
    }();
    std::mutex mutex_;
    std::condition_variable freed_;
    std::size_t in_flight_ = 0;
};

bool compute_eager() {
    static const bool eager = [] {
        const char* v = std::getenv("BOOTYTRAP_COMPUTE_EAGER");
        return v && v[0] == '1';
    }();
    return eager;
}

CompileBudget& compile_budget() {
    static CompileBudget* budget = new CompileBudget;
    return *budget;
}

// BOOTYTRAP_WARM=fspx: before the title gets its device, every FSPX compute pipeline is compiled once as create_compute
// makes it (layout, push block, subgroup size), so Mesa's disk cache holds them and the game's own compiles are hits.
// BOOTYTRAP_WARM_THREADS workers (default: every hardware thread), largest modules first; a compile starts while the
// SPIR-V in flight stays within BOOTYTRAP_WARM_BUDGET_MB (default 16) and free memory above BOOTYTRAP_WARM_RESERVE_MB
// (default 3072), or when none runs (sp180, sp181: compiles of the large modules side by side ran out of memory).
// The game goes on afterwards; BOOTYTRAP_WARM_EXIT=1 ends the process instead, once Mesa has had time to write the
// last entries.
bool warm_fspx_on() {
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_WARM");
        return v && std::string_view(v) == "fspx";
    }();
    return on;
}

std::uint64_t env_u64(const char* name, std::uint64_t fallback) {
    const char* v = std::getenv(name);
    return v && *v ? std::strtoull(v, nullptr, 10) : fallback;
}

void warm_fspx_pipelines(DeviceState& device) {
    const bootytrap::ShaderLibrary* library = device.library();
    if (!library) {
        BT_WARN("warm", "no translated shaders: nothing to warm\n");
        return;
    }
    auto& vk = device.context->vk;
    const VkDevice dev = device.info.device;
    std::uint32_t max_lds = UINT32_MAX;
    if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
            device.info.get_instance_proc ? device.info.get_instance_proc(device.info.instance,
                                                                            "vkGetPhysicalDeviceProperties")
                                          : nullptr)) {
        VkPhysicalDeviceProperties props{};
        get_props(device.info.physical, &props);
        max_lds = props.limits.maxComputeSharedMemorySize;
    }
    struct Job {
        const bootytrap::ShaderEntry* entry;
        std::uintmax_t bytes;
    };
    std::vector<Job> jobs;
    std::size_t skipped = 0;
    for (const bootytrap::ShaderEntry* e : library->fspx_programs()) {
        if (e->stage != "cs" || (e->binding_count && !device.bindless) || e->lds_bytes > max_lds) {
            ++skipped;
            continue;
        }
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(library->directory() / (e->name + ".spv"), ec);
        if (ec) {
            ++skipped;
            continue;
        }
        jobs.push_back({e, bytes});
    }
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.bytes > b.bytes; });

    const unsigned threads = unsigned(env_u64("BOOTYTRAP_WARM_THREADS", std::max(1u, std::thread::hardware_concurrency())));
    const std::uint64_t budget = env_u64("BOOTYTRAP_WARM_BUDGET_MB", 16) << 20;
    const std::uint64_t reserve = env_u64("BOOTYTRAP_WARM_RESERVE_MB", 3072) << 20;

    std::mutex mutex;
    std::condition_variable freed;
    std::uint64_t in_flight = 0;
    unsigned running = 0;
    std::atomic<std::size_t> next{0}, done{0}, failed{0};
    const ULONGLONG start = GetTickCount64();
    // The process's cgroup (run-game.sh's scope, MemoryMax=10G) ends it well before the machine runs out, so free
    // memory is the smaller of the two; the cgroup files through Wine's Z: drive
    std::string cgroup_dir;
    if (std::ifstream f("Z:/proc/self/cgroup"); f) {
        std::string line;
        while (std::getline(f, line))
            if (line.rfind("0::", 0) == 0) cgroup_dir = "Z:/sys/fs/cgroup" + line.substr(3);
    }
    const auto read_u64 = [](const std::string& path) -> std::optional<std::uint64_t> {
        std::ifstream f(path);
        std::string v;
        if (!f || !(f >> v) || v == "max") return std::nullopt;
        return std::strtoull(v.c_str(), nullptr, 10);
    };
    const auto available = [&] {
        MEMORYSTATUSEX ms{sizeof(ms)};
        std::uint64_t free = GlobalMemoryStatusEx(&ms) ? std::uint64_t(ms.ullAvailPhys) : UINT64_MAX;
        if (!cgroup_dir.empty())
            if (const auto max = read_u64(cgroup_dir + "/memory.max"))
                if (const auto current = read_u64(cgroup_dir + "/memory.current"))
                    free = std::min(free, *max > *current ? *max - *current : 0);
        return free;
    };
    BT_INFO("warm", "compiling %zu FSPX pipelines on %u threads (%zu skipped), %llu MiB of SPIR-V at once, %llu MiB "
            "of memory kept free; %llu MiB free now%s\n", jobs.size(), threads, skipped,
            (unsigned long long)(budget >> 20), (unsigned long long)(reserve >> 20),
            (unsigned long long)(available() >> 20), cgroup_dir.empty() ? "" : " (cgroup limit counted)");
    const auto work = [&] {
        for (;;) {
            const std::size_t i = next.fetch_add(1);
            if (i >= jobs.size()) return;
            const Job& job = jobs[i];
            {
                std::unique_lock lock(mutex);
                while (running && (in_flight + job.bytes > budget || available() < reserve))
                    freed.wait_for(lock, std::chrono::milliseconds(50));
                in_flight += job.bytes;
                ++running;
            }
            const bootytrap::ShaderEntry& entry = *job.entry;
            bool ok = false;
            const auto words = library->spirv_shared(entry);
            VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            module_info.codeSize = words->size() * 4;
            module_info.pCode = words->data();
            VkShaderModule module = VK_NULL_HANDLE;
            if (!words->empty() && vk.vkCreateShaderModule(dev, &module_info, nullptr, &module) == VK_SUCCESS) {
                const std::uint32_t push_bytes =
                    entry.thread_limit ? bootytrap::kThreadLimitUserDataBytes : bootytrap::kUserDataBytes;
                const VkPipelineLayout layout = shared_pipeline_layout(
                    dev, vk.vkCreatePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                    entry.binding_count ? device.bindless->layout() : VK_NULL_HANDLE, push_bytes);
                VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                info.stage.module = module;
                info.stage.pName = "main";
                info.layout = layout;
                VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{};
                bootytrap::apply_subgroup_request(bootytrap::decide_subgroup_size(entry, device.info.subgroup), size,
                                                  info.stage);
                VkPipeline pipeline = VK_NULL_HANDLE;
                if (layout) {
                    const DeviceState::PipelineCacheRef cache = device.lease_pipeline_cache();
                    ok = vk.vkCreateComputePipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) == VK_SUCCESS;
                }
                if (pipeline) vk.vkDestroyPipeline(dev, pipeline, nullptr);
                vk.vkDestroyShaderModule(dev, module, nullptr);
            }
            if (!ok) {
                failed.fetch_add(1);
                BT_WARN("warm", "%s did not compile\n", entry.name.c_str());
            }
            {
                std::lock_guard lock(mutex);
                in_flight -= job.bytes;
                --running;
            }
            freed.notify_all();
            done.fetch_add(1);
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) pool.emplace_back(work);
    while (done.load() < jobs.size()) {
        Sleep(10000);
        const double s = double(GetTickCount64() - start) / 1000.0;
        const std::size_t d = done.load();
        BT_INFO("warm", "%zu of %zu FSPX pipelines in %.0f s, %zu failed; %llu MiB free\n", d, jobs.size(), s,
                failed.load(), (unsigned long long)(available() >> 20));
    }
    for (auto& t : pool) t.join();
    BT_INFO("warm", "%zu FSPX pipelines compiled in %.0f s, %zu failed\n", jobs.size() - failed.load(),
            double(GetTickCount64() - start) / 1000.0, failed.load());
    const char* exit = std::getenv("BOOTYTRAP_WARM_EXIT");
    if (exit && *exit == '1') {
        BT_INFO("warm", "ending the process (BOOTYTRAP_WARM_EXIT=1) after giving the shader cache 15 s\n");
        std::fflush(stdout);
        std::fflush(stderr);
        Sleep(15000);
        ExitProcess(0);
    }
}

// DEBUG (BOOTYTRAP_PROBE_FSPX_ALONE=<fspx name prefix>[@x,y,z], default 79,1,1; was BOOTYTRAP_PROBE_DISPATCH, which
// the in-game probe also reads, sp311): after the warm-up, one FSPX compute
// pipeline is created as create_compute makes it and dispatched once on the device's queue, its tables (user SGPRs
// s4, s5) and heap all in one zeroed buffer, then the process ends. Whether the waves of a pipeline launch at all,
// without the game (sp207-sp211: fspx/2ef0991b's ExecuteIndirect never drained, SPI busy, no wave active)
void probe_fspx_dispatch(DeviceState& device) {
    const char* spec = std::getenv("BOOTYTRAP_PROBE_FSPX_ALONE");
    if (!spec || !*spec) return;
    std::string prefix = spec;
    std::uint32_t groups[3] = {79, 1, 1};
    if (const auto at = prefix.find('@'); at != std::string::npos) {
        std::sscanf(prefix.c_str() + at + 1, "%u,%u,%u", &groups[0], &groups[1], &groups[2]);
        prefix.resize(at);
    }
    if (prefix.rfind("fspx/", 0) != 0) prefix = "fspx/" + prefix;
    const auto finish = [](int code) {
        std::fflush(stdout);
        std::fflush(stderr);
        ExitProcess(code);
    };
    const bootytrap::ShaderLibrary* library = device.library();
    const bootytrap::ShaderEntry* entry = nullptr;
    if (library)
        for (const bootytrap::ShaderEntry* e : library->fspx_programs())
            if (e->stage == "cs" && e->name.rfind(prefix, 0) == 0) entry = e;
    if (!entry) {
        BT_WARN("probe", "no FSPX compute program %s\n", prefix.c_str());
        finish(1);
    }
    auto& vk = device.context->vk;
    const VkDevice dev = device.info.device;
    const auto words = library->spirv_shared(*entry);
    VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    module_info.codeSize = words->size() * 4;
    module_info.pCode = words->data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (words->empty() || vk.vkCreateShaderModule(dev, &module_info, nullptr, &module) != VK_SUCCESS) {
        BT_WARN("probe", "%s: no shader module\n", entry->name.c_str());
        finish(1);
    }
    const std::uint32_t push_bytes = entry->thread_limit ? bootytrap::kThreadLimitUserDataBytes : bootytrap::kUserDataBytes;
    const bool uses_set = entry->binding_count && device.bindless;
    const VkPipelineLayout layout = shared_pipeline_layout(dev, vk.vkCreatePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                                                           uses_set ? device.bindless->layout() : VK_NULL_HANDLE,
                                                           push_bytes);
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = layout;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size{};
    bootytrap::apply_subgroup_request(bootytrap::decide_subgroup_size(*entry, device.info.subgroup), size, info.stage);
    VkPipeline pipeline = VK_NULL_HANDLE;
    {
        const DeviceState::PipelineCacheRef cache = device.lease_pipeline_cache();
        if (!layout || vk.vkCreateComputePipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) != VK_SUCCESS) {
            BT_WARN("probe", "%s: no pipeline\n", entry->name.c_str());
            finish(1);
        }
    }
    vk.vkDestroyShaderModule(dev, module, nullptr);

    // One zeroed host-visible buffer is the heap: the tables at console VAs 0x10000 and 0x20000 and whatever they name
    constexpr VkDeviceSize kBytes = 64ull << 20;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = kBytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (vk.vkCreateBuffer(dev, &bi, nullptr, &buffer) != VK_SUCCESS) finish(1);
    VkMemoryRequirements req{};
    vk.vkGetBufferMemoryRequirements(dev, buffer, &req);
    VkPhysicalDeviceMemoryProperties props{};
    if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            device.info.get_instance_proc(device.info.instance, "vkGetPhysicalDeviceMemoryProperties")))
        get_props(device.info.physical, &props);
    constexpr VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::uint32_t type = UINT32_MAX;
    for (std::uint32_t t = 0; t < props.memoryTypeCount && type == UINT32_MAX; ++t)
        if ((req.memoryTypeBits >> t & 1) && (props.memoryTypes[t].propertyFlags & want) == want) type = t;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (type == UINT32_MAX || vk.vkAllocateMemory(dev, &ai, nullptr, &memory) != VK_SUCCESS ||
        vk.vkBindBufferMemory(dev, buffer, memory, 0) != VK_SUCCESS ||
        vk.vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
        BT_WARN("probe", "no host-visible buffer\n");
        finish(1);
    }
    std::memset(mapped, 0, std::size_t(kBytes));
    VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bda.buffer = buffer;
    bootytrap::ShaderUserData data{};
    data.s[4] = 0x10000;
    data.s[5] = 0x20000;
    data.heap_base = vk.vkGetBufferDeviceAddress(dev, &bda);

    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = device.info.queue_family;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandBufferCount = 1;
    if (vk.vkCreateCommandPool(dev, &pi, nullptr, &pool) != VK_SUCCESS) finish(1);
    cai.commandPool = pool;
    if (vk.vkAllocateCommandBuffers(dev, &cai, &cb) != VK_SUCCESS) finish(1);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk.vkBeginCommandBuffer(cb, &begin);
    if (uses_set) {
        std::lock_guard lock(device.descriptor_mutex);
        if (!device.bindless->fallbacks_ready()) device.bindless->record_fallback_init(cb);
        device.bindless->flush(cb, 0);
        const VkDescriptorSet set = device.bindless->set();
        vk.vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    }
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vk.vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, &data);
    vk.vkCmdDispatch(cb, groups[0], groups[1], groups[2]);
    vk.vkEndCommandBuffer(cb);

    VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &st};
    VkSemaphore done = VK_NULL_HANDLE;
    vk.vkCreateSemaphore(dev, &sci, nullptr, &done);
    const std::uint64_t one = 1;
    VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ts.signalSemaphoreValueCount = 1;
    ts.pSignalSemaphoreValues = &one;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &done;
    BT_INFO("probe", "%s: dispatching %ux%ux%u groups (heap 0x%llx, %s)\n", entry->name.c_str(), groups[0], groups[1],
            groups[2], (unsigned long long)data.heap_base, uses_set ? "bindless set bound" : "no set");
    const ULONGLONG start = GetTickCount64();
    VkResult r = vk.vkQueueSubmit(device.info.queue, 1, &submit, VK_NULL_HANDLE);
    if (r == VK_SUCCESS) {
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &done;
        wait.pValues = &one;
        r = vk.vkWaitSemaphores(dev, &wait, 10ull * 1000 * 1000 * 1000);
    }
    const ULONGLONG took = GetTickCount64() - start;
    if (r == VK_SUCCESS)
        BT_INFO("probe", "%s: finished in %llu ms\n", entry->name.c_str(), (unsigned long long)took);
    else
        BT_WARN("probe", "%s: not finished after %llu ms (%d)\n", entry->name.c_str(), (unsigned long long)took, int(r));
    finish(r == VK_SUCCESS ? 0 : 2);
}

// DEBUG (BOOTYTRAP_PROBE_SPIN=<SPIR-V file>): a compute shader whose lanes poll a flag (push constants: its device
// address) is dispatched 79x1x1; at 1.5 s the log names it as a stalled list, which makes run-game.sh dump the waves
// with umr; at 5 s the flag is set and the dispatch must finish. Checks that umr lists running waves on this device
void probe_spin_dispatch(DeviceState& device) {
    const char* path = std::getenv("BOOTYTRAP_PROBE_SPIN");
    if (!path || !*path) return;
    const auto finish = [](int code) {
        std::fflush(stdout);
        std::fflush(stderr);
        ExitProcess(code);
    };
    std::ifstream f(path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (bytes.size() < 20 || bytes.size() % 4) {
        BT_WARN("probe", "spin: cannot read %s\n", path);
        finish(1);
    }
    auto& vk = device.context->vk;
    const VkDevice dev = device.info.device;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = bytes.size();
    mi.pCode = reinterpret_cast<const std::uint32_t*>(bytes.data());
    VkShaderModule module = VK_NULL_HANDLE;
    if (vk.vkCreateShaderModule(dev, &mi, nullptr, &module) != VK_SUCCESS) finish(1);
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 8};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.pushConstantRangeCount = 1;
    li.pPushConstantRanges = &range;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    if (vk.vkCreatePipelineLayout(dev, &li, nullptr, &layout) != VK_SUCCESS) finish(1);
    VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline) != VK_SUCCESS) finish(1);

    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = 4096;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (vk.vkCreateBuffer(dev, &bi, nullptr, &buffer) != VK_SUCCESS) finish(1);
    VkMemoryRequirements req{};
    vk.vkGetBufferMemoryRequirements(dev, buffer, &req);
    VkPhysicalDeviceMemoryProperties props{};
    if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            device.info.get_instance_proc(device.info.instance, "vkGetPhysicalDeviceMemoryProperties")))
        get_props(device.info.physical, &props);
    constexpr VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::uint32_t type = UINT32_MAX;
    for (std::uint32_t t = 0; t < props.memoryTypeCount && type == UINT32_MAX; ++t)
        if ((req.memoryTypeBits >> t & 1) && (props.memoryTypes[t].propertyFlags & want) == want) type = t;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    if (type == UINT32_MAX || vk.vkAllocateMemory(dev, &ai, nullptr, &memory) != VK_SUCCESS ||
        vk.vkBindBufferMemory(dev, buffer, memory, 0) != VK_SUCCESS ||
        vk.vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        finish(1);
    auto* flag = static_cast<volatile std::uint32_t*>(mapped);
    flag[0] = 0;
    VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bda.buffer = buffer;
    const std::uint64_t address = vk.vkGetBufferDeviceAddress(dev, &bda);

    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = device.info.queue_family;
    VkCommandPool pool = VK_NULL_HANDLE;
    if (vk.vkCreateCommandPool(dev, &pi, nullptr, &pool) != VK_SUCCESS) finish(1);
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool = pool;
    cai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    if (vk.vkAllocateCommandBuffers(dev, &cai, &cb) != VK_SUCCESS) finish(1);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vk.vkBeginCommandBuffer(cb, &begin);
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vk.vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, &address);
    vk.vkCmdDispatch(cb, 79, 1, 1);
    vk.vkEndCommandBuffer(cb);
    VkSemaphoreTypeCreateInfo st{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    st.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &st};
    VkSemaphore done = VK_NULL_HANDLE;
    vk.vkCreateSemaphore(dev, &sci, nullptr, &done);
    const std::uint64_t one = 1;
    VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    ts.signalSemaphoreValueCount = 1;
    ts.pSignalSemaphoreValues = &one;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &done;
    if (vk.vkQueueSubmit(device.info.queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS) finish(1);
    VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wait.semaphoreCount = 1;
    wait.pSemaphores = &done;
    wait.pValues = &one;
    Sleep(1500);
    const bool early = vk.vkWaitSemaphores(dev, &wait, 0) == VK_SUCCESS;
    BT_WARN("probe", "spin: list 0 has not finished, at command 0 (spinning on purpose%s, the flag is set at 5 s)\n",
            early ? "; but it already finished" : "");
    Sleep(3500);
    flag[0] = 1;
    const VkResult r = vk.vkWaitSemaphores(dev, &wait, 3ull * 1000 * 1000 * 1000);
    BT_INFO("probe", "spin: %s after the flag was set\n", r == VK_SUCCESS ? "finished" : "NOT finished");
    Sleep(1000);
    finish(r == VK_SUCCESS ? 0 : 2);
}

class PipelineState final
    : public Child<PipelineState, XboxPipelineStateStubs, ID3D12Object, ID3D12DeviceChild, ID3D12Pageable,
                   ID3D12PipelineState> {
public:
    // {8d2f6c14-b0e7-4a93-9c58-1f4a7e3b6d20}
    static constexpr GUID kTag{0x8d2f6c14, 0xb0e7, 0x4a93, {0x9c, 0x58, 0x1f, 0x4a, 0x7e, 0x3b, 0x6d, 0x20}};
    explicit PipelineState(DeviceState& device) : device_(device) { ++bootytrap::stats::pipelines_alive; }

    // Whether the pixel shader writes memory other shaders can see: an image write, an atomic, or a store through
    // a pointer that is not an output, function or private variable. False without a pixel shader.
    bool pixel_side_effects() const {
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

    // The depth and stencil state the pipeline was built with, for the diagnostic run's PIPELINE lines
    std::string depth_summary() const {
        const VkPipelineDepthStencilStateCreateInfo& d = recipe_.depth;
        char text[160];
        std::snprintf(text, sizeof(text), "vk depth test %u write %u op %d bounds %u stencil %u (front fail %d pass %d "
                      "op %d)", d.depthTestEnable, d.depthWriteEnable, int(d.depthCompareOp), d.depthBoundsTestEnable,
                      d.stencilTestEnable, int(d.front.failOp), int(d.front.passOp), int(d.front.compareOp));
        return text;
    }

    std::string stage_names() const {
        std::string out;
        for (const Recipe::Code& code : recipe_.codes)
            if (code.entry) out += (out.empty() ? "" : " ") + code.entry->name;
        return out;
    }

    ~PipelineState() override {
        --bootytrap::stats::pipelines_alive;
        auto& vk = device_.context->vk;
        const VkDevice dev = device_.info.device;
        if (registered_) device_.context->remove_pipeline(id());
        forget_table_extents(id());
        if (pipeline_.deferred) pipeline_.pipeline = pipeline_.deferred->cancel_or_wait();  // a running compile uses the layout
        if (pipeline_.pipeline) vk.vkDestroyPipeline(dev, pipeline_.pipeline, nullptr);
        // pipeline_.layout and graphics_.layout are shared (shared_pipeline_layout): kept with the device.
        if (graphics_.pipeline) vk.vkDestroyPipeline(dev, graphics_.pipeline, nullptr);
        for (const auto& [unbound, built] : variants_) vk.vkDestroyPipeline(dev, built, nullptr);
        for (const auto& [formats, built] : format_variants_)
            if (built) vk.vkDestroyPipeline(dev, built, nullptr);
        destroy_libraries();

        if (code_bytes_) device_.arena_release(code_base_, code_bytes_, DeviceState::arena_shader);
    }

    // Pipeline layouts declare the whole 144-byte block as one push-constant range. A device whose
    // maxPushConstantsSize is smaller (128 bytes is the Vulkan minimum, which some Intel and mobile drivers
    // report) needs the uniform-buffer tail #224 flags with push_constants_need_fallback, which is not built yet,
    // so pipelines are refused there with the limit named instead of breaking VUID-VkPushConstantRange-size-00298.
    bool push_constants_fit() const {
        const std::uint32_t limit = device_.info.max_push_constants_size;
        if (limit == 0 || limit >= bootytrap::kUserDataBytes) return true;  // 0: not queried
        log_once("pipelines need 144 bytes of push constants (uniform-buffer fallback not built yet); "
                 "maxPushConstantsSize",
                 int(limit));
        return false;
    }

    // Asks for the subgroup size the shader was translated for, where the device allows (src/subgroup_size.h): the
    // stage gets VkPipelineShaderStageRequiredSubgroupSizeCreateInfo in `storage` (which must outlive pipeline
    // creation) and, for compute, REQUIRE_FULL_SUBGROUPS. A size the device cannot give is reported, not hidden.
    void subgroup_size_for(const bootytrap::ShaderEntry& entry, VkPipelineShaderStageRequiredSubgroupSizeCreateInfo& storage,
                           VkPipelineShaderStageCreateInfo& stage) {
        const bootytrap::SubgroupRequest request = bootytrap::decide_subgroup_size(entry, device_.info.subgroup);
        if (request.outcome == bootytrap::SubgroupOutcome::unavailable)
            report_subgroup_unavailable(entry, request, device_.info.subgroup);
        bootytrap::apply_subgroup_request(request, storage, stage);
        subgroup_requests_.push_back(request);
    }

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
                            const D3D12_SHADER_BYTECODE* as = nullptr) {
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
        // would hold, biased in D24 units and quantised (src/depth24_fragment.h, D3D-309), and the rasterizer's own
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
        // (src/spirv_stores.h). Without it the pipeline would be created all the same and break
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
        for (Stage& stage : stages) {
            if (!stage.entry) continue;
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
        const auto debug_match = [&](const char* variable) {
            const char* v = std::getenv(variable);
            for (std::string rest = v ? v : ""; !rest.empty();) {
                const std::size_t comma = rest.find(',');
                const std::string part = rest.substr(0, comma);
                if (!part.empty() && stage_names.find(part) != std::string::npos) return true;
                rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
            }
            return false;
        };
        const bool debug_cull_none = debug_match("BOOTYTRAP_PIPE_CULL_NONE");
        const bool debug_depth_always = debug_match("BOOTYTRAP_PIPE_DEPTH_ALWAYS");
        if (debug_cull_none) raster.cullMode = VK_CULL_MODE_NONE;
        if (debug_cull_none || debug_depth_always)
            BT_INFO("d3d12", "debug pipeline state for %s:%s%s\n", stage_names.c_str(),
                    debug_cull_none ? " cull none" : "", debug_depth_always ? " depth/stencil always pass" : "");
        // No depth clipping: fragments outside the viewport's depth range are kept and their depth clamped to it, as
        // D3D12 clamps output depth to MinDepth..MaxDepth anyway (needs depthClamp, checked below).
        raster.depthClampEnable = r.DepthClipEnable ? VK_FALSE : VK_TRUE;

        VkPipelineMultisampleStateCreateInfo multisample{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        multisample.rasterizationSamples = VkSampleCountFlagBits(samples);
        const VkSampleMask sample_mask = desc.SampleMask;
        multisample.pSampleMask = &sample_mask;
        multisample.alphaToCoverageEnable = desc.BlendState.AlphaToCoverageEnable;

        const D3D12_DEPTH_STENCIL_DESC& ds = desc.DepthStencilState;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = ds.DepthEnable;
        depth.depthWriteEnable = ds.DepthEnable && ds.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL;
        depth.depthCompareOp = compare_op(ds.DepthFunc);
        depth.stencilTestEnable = ds.StencilEnable;
        depth.front = stencil_face(ds.FrontFace, ds.StencilReadMask, ds.StencilWriteMask);
        depth.back = stencil_face(ds.BackFace, ds.StencilReadMask, ds.StencilWriteMask);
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
            blends[i].colorWriteMask = b.RenderTargetWriteMask & 0xf;  // R, G, B, A in both APIs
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
                // DEBUG, uncommitted: which pipelines the unsupported target format refuses.
                static std::atomic<int> named{0};
                if (named.fetch_add(1, std::memory_order_relaxed) < 40)
                    BT_DEBUG("d3d12", "RT format %d refused for vs=%s ps=%s (target %u of %u)\n",
                                 int(desc.RTVFormats[i]), stages[0].entry ? stages[0].entry->name.c_str() : "-",
                                 stages[2].entry ? stages[2].entry->name.c_str() : "-", i, desc.NumRenderTargets);
                return E_INVALIDARG;
            }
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
        return S_OK;
    }

    HRESULT create_compute(const D3D12_COMPUTE_PIPELINE_STATE_DESC& desc) {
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
        {   // DEBUG, uncommitted: compute pipeline creation progress during boot.
            static std::atomic<std::uint64_t> created{0};
            static const ULONGLONG first = GetTickCount64();
            const std::uint64_t n = created.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n % 250 == 0)
                BT_DEBUG("d3d12", "%llu compute pipelines created in %.1f s\n",
                             static_cast<unsigned long long>(n), double(GetTickCount64() - first) / 1000.0);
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
        {
            auto deferred = pipeline_.deferred;
            const std::weak_ptr<bootytrap::DeferredCompile> owner = deferred;  // the kept recipe must not keep it alive
            DeviceState* const device_state = &device_;
            const auto create = vk.vkCreateComputePipelines;
            const auto create_module = vk.vkCreateShaderModule;
            const auto destroy_module = vk.vkDestroyShaderModule;
            const std::string name = entry->name;
            const void* const size_here = &required_size;  // what pipeline_info's stage chains, on this stack
            deferred->job = [=]() mutable {
                VkComputePipelineCreateInfo info = pipeline_info;
                VkPipelineShaderStageRequiredSubgroupSizeCreateInfo size = required_size;
                size.pNext = nullptr;
                if (info.stage.pNext == size_here) info.stage.pNext = &size;
                const ULONGLONG start = GetTickCount64();
                const std::uint64_t compile_id = bootytrap::stats::compile_started(name.c_str());
                VkPipeline built = VK_NULL_HANDLE;
                const auto words = library->spirv_shared(*entry);
                VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                module_info.codeSize = words->size() * 4;
                module_info.pCode = words->data();
                if (!words->empty() &&
                    create_module(dev, &module_info, nullptr, &info.stage.module) == VK_SUCCESS) {
                    const CompileBudget::Hold hold(compile_budget(), module_info.codeSize);
                    const DeviceState::PipelineCacheRef cache = device_state->lease_pipeline_cache();
                    if (create(dev, cache.get(), 1, &info, nullptr, &built) != VK_SUCCESS) built = VK_NULL_HANDLE;
                    destroy_module(dev, info.stage.module, nullptr);
                }
                const ULONGLONG took = GetTickCount64() - start;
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
        bootytrap::gpu_markers::name_pipeline(id(), entry->name, offset);  // DEBUG: BOOTYTRAP_GPU_MARKERS
        registered_ = true;
        return S_OK;
    }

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
        VkPipelineDepthStencilStateCreateInfo depth{};
        std::vector<VkPipelineColorBlendAttachmentState> blends;
        VkPipelineColorBlendStateCreateInfo blend{};
    };

    // The graphics pipeline with the formats of the `unbound` slots (bootytrap::GraphicsPipeline::variant) undefined.
    VkPipeline build(std::uint32_t unbound) const {
        std::vector<VkFormat> colors = graphics_.color_formats;
        for (std::size_t slot = 0; slot < colors.size(); ++slot)
            if (unbound & (1u << slot)) colors[slot] = VK_FORMAT_UNDEFINED;
        const bool depth_bound = !(unbound & bootytrap::GraphicsPipeline::unbound_depth);
        return build_formats(colors, depth_bound ? graphics_.depth_format : VK_FORMAT_UNDEFINED,
                             depth_bound ? graphics_.depth_aspects : 0);
    }

    // Graphics pipeline libraries (VK_EXT_graphics_pipeline_library): the vertex input, pre-rasterization and
    // fragment shader parts are built once per PSO and kept, a fragment output part (blend, multisample, formats) per
    // format key, and each variant is a fast link of them, no shader compiled. Whole pipelines for every format
    // variant compiled the stages again each time, on the submission path for console pipelines, and RADV kept them
    // all (sp193: presents stopped for the compiles; sp194: the run hit its memory limit). VK_NULL_HANDLE when a part
    // fails: build_formats then makes a whole pipeline.
    // The vertex shader's stage and the RECTLIST geometry shader made for it (rect_geometry_shader), their modules
    // in `modules` for the caller to destroy. False, noted in the errors book, when there is none to make.
    bool rect_stages(std::vector<VkShaderModule>& modules, std::vector<VkPipelineShaderStageCreateInfo>& stages) const {
        const Recipe& r = recipe_;
        auto& vk = device_.context->vk;
        const VkDevice dev = device_.info.device;
        std::string why;
        const auto refuse = [&](const std::string& reason) {
            const std::string key = "RECTLIST drawn as triangles: " + reason;
            const std::string line = "[rt] d3d12: " + key + "; pipeline " + stage_names();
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

    VkPipeline link_formats(const std::vector<VkFormat>& colors, VkFormat depth_format,
                            VkImageAspectFlags depth_aspects, bool quad_mask, bool rect) const {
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
            const ULONGLONG start = GetTickCount64();
            const std::uint64_t compile_id = bootytrap::stats::compile_started(name.c_str());
            if (vk.vkCreateGraphicsPipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) != VK_SUCCESS)
                pipeline = VK_NULL_HANDLE;
            bootytrap::stats::compile_finished(compile_id);
            if (const ULONGLONG took = GetTickCount64() - start; took > 2000)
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
                stage.pSpecializationInfo = quad_mask_specialization();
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
        if (vk.vkCreateGraphicsPipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) != VK_SUCCESS)
            pipeline = VK_NULL_HANDLE;
        bootytrap::stats::named("gpl.links").fetch_add(1, std::memory_order_relaxed);
        return pipeline;
    }

    void destroy_libraries() const {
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
    }

    VkPipeline build_formats(const std::vector<VkFormat>& colors, VkFormat depth_format,
                             VkImageAspectFlags depth_aspects, bool quad_mask = false, bool rect = false) const {
        if (device_.info.graphics_pipeline_library)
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
            if (quad_mask && stages[i].stage == VK_SHADER_STAGE_FRAGMENT_BIT)
                stages[i].pSpecializationInfo = quad_mask_specialization();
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
        for (std::size_t i = 0; i < stages.size(); ++i)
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
            const ULONGLONG start = GetTickCount64();
            const std::uint64_t compile_id = bootytrap::stats::compile_started(name.c_str());
            if (vk.vkCreateGraphicsPipelines(dev, cache.get(), 1, &info, nullptr, &pipeline) != VK_SUCCESS)
                pipeline = VK_NULL_HANDLE;
            bootytrap::stats::compile_finished(compile_id);
            if (const ULONGLONG took = GetTickCount64() - start; took > 2000)
                BT_INFO("d3d12", "%s pipeline compiled in %llu ms\n", name.c_str(), (unsigned long long)took);
        }
        destroy_modules();
        return pipeline;
    }

    // A console pipeline's pipeline for the formats a draw binds (bootytrap::GraphicsPipeline::format_variant).
    VkPipeline format_variant(const std::vector<VkFormat>& colors, VkFormat depth, VkImageAspectFlags aspects,
                              bool quad_mask, bool rect) {
        std::vector<std::uint32_t> key(colors.begin(), colors.end());
        key.push_back(std::uint32_t(depth));
        key.push_back(std::uint32_t(aspects));
        key.push_back(quad_mask);
        key.push_back(rect);
        std::lock_guard lock(variants_mutex_);
        if (const auto it = format_variants_.find(key); it != format_variants_.end()) return it->second;
        VkPipeline pipeline = build_formats(colors, depth, aspects, quad_mask, rect);
        if (!pipeline && rect) pipeline = build_formats(colors, depth, aspects, quad_mask);  // as triangles, noted
        if (!pipeline) log_once("a console pipeline could not be built for the bound formats; colour 0", int(colors.empty() ? 0 : colors[0]));
        // DEBUG: what an A8 target is drawn with (sp23: Scaleform's gradient mask stayed zero, the legal text with it).
        for (std::size_t i = 0; i < colors.size() && i < recipe_.blends.size(); ++i) {
            if (colors[i] != VK_FORMAT_A8_UNORM_KHR) continue;
            static std::atomic<int> said{0};
            const auto& b = recipe_.blends[i];
            if (said.fetch_add(1, std::memory_order_relaxed) < 24)
                BT_INFO("d3d12", "A8 target %zu: pipeline %s, write mask 0x%x, blend %u (colour %d %d op %d, alpha %d %d op "
                        "%d)\n", i, pipeline ? "built" : "FAILED", unsigned(b.colorWriteMask), unsigned(b.blendEnable),
                        int(b.srcColorBlendFactor), int(b.dstColorBlendFactor), int(b.colorBlendOp),
                        int(b.srcAlphaBlendFactor), int(b.dstAlphaBlendFactor), int(b.alphaBlendOp));
        }
        format_variants_.emplace(std::move(key), pipeline);
        return pipeline;
    }

    // Built on first use and kept until the PSO is released (replay may call this from any queue).
    VkPipeline variant(std::uint32_t unbound) {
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

    DeviceState& device_;
    bootytrap::ComputePipeline pipeline_;
    bootytrap::GraphicsPipeline graphics_;
    Recipe recipe_;
    std::mutex variants_mutex_;
    std::map<std::uint32_t, VkPipeline> variants_;
    std::map<std::vector<std::uint32_t>, VkPipeline> format_variants_;
    // Graphics pipeline libraries (link_formats), under lib_mutex_
    mutable std::mutex lib_mutex_;
    mutable bool shader_libs_built_ = false, libs_failed_ = false;
    mutable VkPipeline vi_lib_ = VK_NULL_HANDLE, pre_lib_ = VK_NULL_HANDLE, frag_lib_ = VK_NULL_HANDLE;
    mutable VkPipeline frag_quad_lib_ = VK_NULL_HANDLE;  // the pixel shader specialized for OMSetSampleMaskX
    mutable VkPipeline pre_rect_lib_ = VK_NULL_HANDLE;   // the vertex shader with the RECTLIST geometry shader
    mutable bool pre_rect_failed_ = false;
    mutable bool frag_quad_failed_ = false;
    mutable std::map<std::vector<std::uint32_t>, VkPipeline> output_libs_;
    VkDeviceSize code_base_ = 0;
    VkDeviceSize code_bytes_ = 0;
    bool registered_ = false;
    bool is_graphics_ = false;
    std::vector<bootytrap::SubgroupRequest> subgroup_requests_;  // one per stage, in creation order
    bootytrap::cached_pso::Key cache_key_;
};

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

// In-memory pipeline library (docs/d3d12_vulkan.md sections 3.6 and 4). D3D12 cached blobs are driver-specific
// and ignored across runs; Serialize writes a versioned header so CreatePipelineLibrary recognizes our own blobs.
// As on the host runtime (d3d12_pipeline_library_host_test), a foreign, truncated or corrupt blob is E_INVALIDARG;
// one of ours from another version is D3D12_ERROR_DRIVER_VERSION_MISMATCH. A pipeline library is a device child,
// not a pageable object: the host answers E_NOINTERFACE for ID3D12Pageable.
class PipelineLibrary final
    : public Child<PipelineLibrary, ID3D12PipelineLibrary1Stubs, ID3D12Object, ID3D12DeviceChild,
                   ID3D12PipelineLibrary, ID3D12PipelineLibrary1> {
public:
    // {6e2a9d41-7b5f-4c83-8e14-2a9d6f3c5b10}
    static constexpr GUID kTag{0x6e2a9d41, 0x7b5f, 0x4c83, {0x8e, 0x14, 0x2a, 0x9d, 0x6f, 0x3c, 0x5b, 0x10}};

    struct Header {
        std::uint32_t magic;
        std::uint32_t version;
        std::uint32_t count;
        std::uint32_t reserved;
    };
    static constexpr std::uint32_t kMagic = 0x314C504Cu;  // "LPL1"
    static constexpr std::uint32_t kVersion = 1;

    ~PipelineLibrary() override {
        std::lock_guard lock(mutex_);
        for (auto& [name, pso] : entries_)
            if (pso) pso->Release();
        entries_.clear();
    }

    // S_OK for a blob of ours, D3D12_ERROR_DRIVER_VERSION_MISMATCH for one of ours from another version,
    // E_INVALIDARG for anything else (foreign, truncated or corrupt).
    static HRESULT check_blob(const void* data, SIZE_T size) {
        if (!data || size < sizeof(Header)) return E_INVALIDARG;
        Header h{};
        std::memcpy(&h, data, sizeof(h));
        if (h.magic != kMagic || h.reserved != 0) return E_INVALIDARG;
        return h.version == kVersion ? S_OK : D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    }

    HRESULT STDMETHODCALLTYPE StorePipeline(LPCWSTR name, ID3D12PipelineState* pipeline) override {
        if (!name || !*name || !pipeline) return E_INVALIDARG;
        if (!PipelineState::from<PipelineState>(pipeline)) return E_INVALIDARG;
        std::lock_guard lock(mutex_);
        auto [it, inserted] = entries_.emplace(name, pipeline);
        if (!inserted) return E_INVALIDARG;
        pipeline->AddRef();
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE LoadGraphicsPipeline(LPCWSTR name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc,
                                                   REFIID riid, void** out) override {
        if (!out) return E_INVALIDARG;  // the host runtime's answer (not E_POINTER)
        *out = nullptr;
        if (!name || !*name || !desc) return E_INVALIDARG;
        return load_entry(name, false, true, riid, out);
    }

    HRESULT STDMETHODCALLTYPE LoadComputePipeline(LPCWSTR name, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                                  REFIID riid, void** out) override {
        if (!out) return E_INVALIDARG;  // the host runtime's answer (not E_POINTER)
        *out = nullptr;
        if (!name || !*name || !desc) return E_INVALIDARG;
        return load_entry(name, true, false, riid, out);
    }

    HRESULT STDMETHODCALLTYPE LoadPipeline(LPCWSTR name, const D3D12_PIPELINE_STATE_STREAM_DESC* desc,
                                           REFIID riid, void** out) override {
        if (!out) return E_INVALIDARG;  // the host runtime's answer (not E_POINTER)
        *out = nullptr;
        if (!name || !*name || !desc || !desc->SizeInBytes || !desc->pPipelineStateSubobjectStream) return E_INVALIDARG;
        return load_entry(name, false, false, riid, out);
    }

    SIZE_T STDMETHODCALLTYPE GetSerializedSize() override { return sizeof(Header); }

    HRESULT STDMETHODCALLTYPE Serialize(void* data, SIZE_T size) override {
        if (!data || size < sizeof(Header)) return E_INVALIDARG;
        std::lock_guard lock(mutex_);
        const Header h{kMagic, kVersion, static_cast<std::uint32_t>(entries_.size()), 0};
        std::memcpy(data, &h, sizeof(h));
        return S_OK;
    }

private:
    HRESULT load_entry(LPCWSTR name, bool require_compute, bool require_graphics, REFIID riid, void** out) {
        std::lock_guard lock(mutex_);
        const auto it = entries_.find(name);
        if (it == entries_.end()) return E_INVALIDARG;
        PipelineState* ps = PipelineState::from<PipelineState>(it->second);
        if (!ps) return E_INVALIDARG;
        if (require_compute && !ps->compute()) return E_INVALIDARG;
        if (require_graphics && !ps->graphics()) return E_INVALIDARG;
        return it->second->QueryInterface(riid, out);
    }

    std::mutex mutex_;
    std::unordered_map<std::wstring, ID3D12PipelineState*> entries_;
};

// Process-wide backing for ID3D12Device9::CreateShaderCacheSession and ID3D12ShaderCacheSession (D3D-34).
// Sessions in the same process sharing (Identifier, Mode, disk_path) share their entries; a live session with a
// different Version returns DXGI_ERROR_ALREADY_EXISTS, while reopening after all sessions close clears and recreates
// the cache. MODE_MEMORY discards its entries when the final session is released; MODE_DISK persists entries to a
// versioned binary file via unique per-writer temp files and atomic replacement.
struct ShaderCacheKey {
    GUID identifier{};
    D3D12_SHADER_CACHE_MODE mode = D3D12_SHADER_CACHE_MODE_MEMORY;
    std::wstring disk_path;  // empty for MODE_MEMORY

    bool operator<(const ShaderCacheKey& other) const {
        const int cmp = std::memcmp(&identifier, &other.identifier, sizeof(GUID));
        if (cmp != 0) return cmp < 0;
        if (mode != other.mode) return mode < other.mode;
        return disk_path < other.disk_path;
    }
};

struct ShaderCacheStore {
    static constexpr std::uint32_t kDiskMagic = 0x3143534Cu;  // "LSC1"
    static constexpr std::uint32_t kDiskFormatVersion = 2;
    static constexpr UINT kDefaultMaxMemoryBytes = 1024u;
    static constexpr UINT kDefaultMaxMemoryEntries = 128u;
    static constexpr UINT kDefaultMaxValueFileBytes = 128u * 1024u * 1024u;

    struct DiskHeader {
        std::uint32_t magic;
        std::uint32_t format_version;
        std::uint32_t entry_count;
        std::uint32_t reserved;
        std::uint64_t cache_version;
    };

    std::mutex mutex;
    std::map<std::string, std::vector<std::uint8_t>> entries;
    std::size_t total_bytes = 0;
    std::uint32_t live_sessions = 0;
    UINT64 version = 0;
    bool delete_on_destroy = false;
    std::filesystem::path disk_path;

    void load_from_disk_locked(UINT64 expected_version, UINT max_file_bytes) {
        if (disk_path.empty()) return;
        std::error_code ec;
        const std::uintmax_t file_size = std::filesystem::file_size(disk_path, ec);
        if (ec || file_size < sizeof(DiskHeader)) return;
        std::ifstream in(disk_path, std::ios::binary);
        if (!in) return;
        DiskHeader header{};
        if (!in.read(reinterpret_cast<char*>(&header), sizeof(header))) return;
        if (header.magic != kDiskMagic || header.format_version != kDiskFormatVersion || header.reserved != 0) return;
        if (header.cache_version != expected_version) {
            in.close();
            std::filesystem::remove(disk_path, ec);
            return;
        }
        std::uint64_t remaining = static_cast<std::uint64_t>(file_size) - sizeof(DiskHeader);
        if (header.entry_count > remaining / 8u) return;
        std::map<std::string, std::vector<std::uint8_t>> loaded;
        std::size_t bytes = 0;
        for (std::uint32_t i = 0; i < header.entry_count; ++i) {
            if (remaining < 8u) return;
            std::uint32_t lens[2]{};
            if (!in.read(reinterpret_cast<char*>(lens), sizeof(lens))) return;
            remaining -= 8u;
            const std::uint64_t key_len = lens[0];
            const std::uint64_t val_len = lens[1];
            if (!key_len || !val_len || key_len > remaining || val_len > remaining - key_len) return;
            if (val_len > max_file_bytes || bytes > max_file_bytes - val_len) return;
            std::string k(static_cast<std::size_t>(key_len), '\0');
            std::vector<std::uint8_t> v(static_cast<std::size_t>(val_len));
            if (!in.read(k.data(), static_cast<std::streamsize>(key_len)) ||
                !in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(val_len)))
                return;
            remaining -= key_len + val_len;
            loaded.emplace(std::move(k), std::move(v));
            bytes += static_cast<std::size_t>(val_len);
        }
        entries = std::move(loaded);
        total_bytes = bytes;
    }

    bool save_to_disk_locked() const {
        if (disk_path.empty()) return true;
        std::error_code ec;
        std::filesystem::create_directories(disk_path.parent_path(), ec);
        static std::atomic<std::uint64_t> write_seq{0};
        const std::uint64_t seq = write_seq.fetch_add(1, std::memory_order_relaxed);
        wchar_t suffix[64]{};
        std::swprintf(suffix, std::size(suffix), L".%lu.%lu.%llu.tmp",
                      static_cast<unsigned long>(GetCurrentProcessId()),
                      static_cast<unsigned long>(GetCurrentThreadId()), static_cast<unsigned long long>(seq));
        std::filesystem::path tmp = disk_path;
        tmp += suffix;
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return false;
            const DiskHeader header{kDiskMagic, kDiskFormatVersion, static_cast<std::uint32_t>(entries.size()), 0,
                                    version};
            out.write(reinterpret_cast<const char*>(&header), sizeof(header));
            for (const auto& [k, v] : entries) {
                const std::uint32_t lens[2] = {static_cast<std::uint32_t>(k.size()),
                                               static_cast<std::uint32_t>(v.size())};
                out.write(reinterpret_cast<const char*>(lens), sizeof(lens));
                out.write(k.data(), static_cast<std::streamsize>(k.size()));
                out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()));
            }
            if (!out.good()) return false;
        }
        if (!MoveFileExW(tmp.c_str(), disk_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
        return true;
    }

    void clear() {
        std::lock_guard lock(mutex);
        entries.clear();
        total_bytes = 0;
        if (!disk_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(disk_path, ec);
        }
    }
};

std::filesystem::path default_shader_cache_dir() {
    std::error_code ec;
    const auto tmp = std::filesystem::temp_directory_path(ec);
    if (ec || tmp.empty()) return {};
    return tmp / L"bootytrap_shader_cache";
}

struct ShaderCacheRegistry {
    std::mutex mutex;
    std::map<ShaderCacheKey, std::shared_ptr<ShaderCacheStore>> stores;
    std::atomic<bool> disabled{false};

    HRESULT acquire(const ShaderCacheKey& key, UINT64 version, UINT max_file_bytes,
                    std::shared_ptr<ShaderCacheStore>& out) {
        if (disabled.load(std::memory_order_relaxed)) return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
        std::lock_guard lock(mutex);
        if (disabled.load(std::memory_order_relaxed)) return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
        auto it = stores.find(key);
        if (it != stores.end()) {
            if (it->second->version != version) return DXGI_ERROR_ALREADY_EXISTS;
            ++it->second->live_sessions;
            out = it->second;
            return S_OK;
        }
        auto store = std::make_shared<ShaderCacheStore>();
        store->version = version;
        if (key.mode == D3D12_SHADER_CACHE_MODE_DISK && !key.disk_path.empty()) {
            store->disk_path = key.disk_path;
            std::lock_guard store_lock(store->mutex);
            store->load_from_disk_locked(version, max_file_bytes);
        }
        store->live_sessions = 1;
        stores.emplace(key, store);
        out = std::move(store);
        return S_OK;
    }

    void mark_delete_on_destroy(const std::shared_ptr<ShaderCacheStore>& store) {
        std::lock_guard lock(mutex);
        if (store) store->delete_on_destroy = true;
    }

    void release(const ShaderCacheKey& key, const std::shared_ptr<ShaderCacheStore>& store) {
        std::lock_guard lock(mutex);
        if (!store) return;
        if (store->live_sessions > 0) --store->live_sessions;
        if (store->live_sessions == 0) {
            if (store->delete_on_destroy && !store->disk_path.empty()) {
                std::error_code ec;
                std::filesystem::remove(store->disk_path, ec);
            }
            // Discard both idle MEMORY stores (per D3D12 spec) and idle DISK stores (so reopening reloads from disk).
            const auto it = stores.find(key);
            if (it != stores.end() && it->second == store) stores.erase(it);
        }
    }

    void clear_all() {
        std::vector<std::shared_ptr<ShaderCacheStore>> snapshot;
        {
            std::lock_guard lock(mutex);
            snapshot.reserve(stores.size());
            for (const auto& [k, v] : stores) snapshot.push_back(v);
        }
        for (const auto& store : snapshot) store->clear();
        // Also remove inactive and prior-run disk caches stored in the default cache directory (non-USE_WORKING_DIR).
        const auto default_dir = default_shader_cache_dir();
        if (!default_dir.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(default_dir, ec)) {
                for (const auto& entry : std::filesystem::directory_iterator(default_dir, ec)) {
                    if (ec) break;
                    if (!entry.is_regular_file(ec)) continue;
                    const auto fname = entry.path().filename().wstring();
                    if (fname.rfind(L"bootytrap_sc_", 0) == 0) std::filesystem::remove(entry.path(), ec);
                }
            }
        }
    }
};

ShaderCacheRegistry& process_shader_cache_registry() {
    static auto* registry = new ShaderCacheRegistry();
    return *registry;
}

std::filesystem::path shader_cache_disk_path(const D3D12_SHADER_CACHE_SESSION_DESC& desc,
                                             const VkPhysicalDeviceProperties& gpu_props) {
    std::error_code ec;
    std::filesystem::path dir = (desc.Flags & D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR)
                                    ? std::filesystem::current_path(ec)
                                    : default_shader_cache_dir();
    if (ec || dir.empty()) return {};
    wchar_t name[160]{};
    const auto& g = desc.Identifier;
    if (desc.Flags & D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED) {
        std::swprintf(name, std::size(name),
                      L"bootytrap_sc_%08lx%04x%04x%02x%02x%02x%02x%02x%02x%02x%02x_d%04x_%04x_%08x.bin",
                      static_cast<unsigned long>(g.Data1), g.Data2, g.Data3, g.Data4[0], g.Data4[1], g.Data4[2],
                      g.Data4[3], g.Data4[4], g.Data4[5], g.Data4[6], g.Data4[7], gpu_props.vendorID,
                      gpu_props.deviceID, gpu_props.driverVersion);
    } else {
        std::swprintf(name, std::size(name), L"bootytrap_sc_%08lx%04x%04x%02x%02x%02x%02x%02x%02x%02x%02x.bin",
                      static_cast<unsigned long>(g.Data1), g.Data2, g.Data3, g.Data4[0], g.Data4[1], g.Data4[2],
                      g.Data4[3], g.Data4[4], g.Data4[5], g.Data4[6], g.Data4[7]);
    }
    return dir / name;
}

class ShaderCacheSession final
    : public Child<ShaderCacheSession, ID3D12ShaderCacheSessionStubs, ID3D12Object, ID3D12DeviceChild,
                   ID3D12ShaderCacheSession> {
public:
    // {9a4f1b2c-8d6e-43a7-b152-7e3c9f0d4a81}
    static constexpr GUID kTag{0x9a4f1b2c, 0x8d6e, 0x43a7, {0xb1, 0x52, 0x7e, 0x3c, 0x9f, 0x0d, 0x4a, 0x81}};

    ShaderCacheSession(const D3D12_SHADER_CACHE_SESSION_DESC& desc, const ShaderCacheKey& key,
                       ShaderCacheRegistry& registry, std::shared_ptr<ShaderCacheStore> store)
        : desc_(desc), key_(key), registry_(&registry), store_(std::move(store)) {}

    ~ShaderCacheSession() override {
        if (registry_) registry_->release(key_, store_);
    }

    HRESULT STDMETHODCALLTYPE FindValue(const void* key, UINT key_size, void* value, UINT* value_size) override {
        if (!key || !key_size || !value_size) return E_INVALIDARG;
        if (registry_ && registry_->disabled.load(std::memory_order_relaxed))
            return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
        std::lock_guard lock(store_->mutex);
        const std::string k(static_cast<const char*>(key), key_size);
        const auto it = store_->entries.find(k);
        if (it == store_->entries.end()) return DXGI_ERROR_NOT_FOUND;
        const UINT stored_size = static_cast<UINT>(it->second.size());
        if (!value) {
            *value_size = stored_size;
            return S_OK;
        }
        if (*value_size < stored_size) {
            *value_size = stored_size;
            return DXGI_ERROR_MORE_DATA;
        }
        std::memcpy(value, it->second.data(), stored_size);
        *value_size = stored_size;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE StoreValue(const void* key, UINT key_size, const void* value, UINT value_size) override {
        if (!key || !key_size || !value || !value_size) return E_INVALIDARG;
        if (registry_ && registry_->disabled.load(std::memory_order_relaxed))
            return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
        std::lock_guard lock(store_->mutex);
        const std::string k(static_cast<const char*>(key), key_size);
        if (store_->entries.find(k) != store_->entries.end()) return DXGI_ERROR_ALREADY_EXISTS;
        if (desc_.Mode == D3D12_SHADER_CACHE_MODE_MEMORY) {
            const UINT max_entries = desc_.MaximumInMemoryCacheEntries ? desc_.MaximumInMemoryCacheEntries
                                                                       : ShaderCacheStore::kDefaultMaxMemoryEntries;
            const UINT max_bytes = desc_.MaximumInMemoryCacheSizeBytes ? desc_.MaximumInMemoryCacheSizeBytes
                                                                       : ShaderCacheStore::kDefaultMaxMemoryBytes;
            if (store_->entries.size() >= max_entries || value_size > max_bytes ||
                store_->total_bytes > max_bytes - value_size)
                return DXGI_ERROR_CACHE_FULL;
        } else {
            const UINT max_file_bytes = desc_.MaximumValueFileSizeBytes ? desc_.MaximumValueFileSizeBytes
                                                                        : ShaderCacheStore::kDefaultMaxValueFileBytes;
            if (value_size > max_file_bytes || store_->total_bytes > max_file_bytes - value_size)
                return DXGI_ERROR_CACHE_FULL;
        }
        const auto* bytes = static_cast<const std::uint8_t*>(value);
        auto [it, inserted] = store_->entries.emplace(k, std::vector<std::uint8_t>(bytes, bytes + value_size));
        store_->total_bytes += value_size;
        if (desc_.Mode == D3D12_SHADER_CACHE_MODE_DISK && !store_->save_to_disk_locked()) {
            store_->total_bytes -= value_size;
            store_->entries.erase(it);
            return E_FAIL;
        }
        return S_OK;
    }

    void STDMETHODCALLTYPE SetDeleteOnDestroy() override {
        if (registry_) registry_->mark_delete_on_destroy(store_);
    }

#if defined(_MSC_VER) || !defined(_WIN32)
    D3D12_SHADER_CACHE_SESSION_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }
#else
    D3D12_SHADER_CACHE_SESSION_DESC* STDMETHODCALLTYPE GetDesc(D3D12_SHADER_CACHE_SESSION_DESC* out) override {
        *out = desc_;
        return out;
    }
#endif

private:
    D3D12_SHADER_CACHE_SESSION_DESC desc_{};
    ShaderCacheKey key_{};
    ShaderCacheRegistry* registry_ = nullptr;
    std::shared_ptr<ShaderCacheStore> store_;
};

// The T# of a view: what the shader gets to know about it, in the structure the console's shaders read.
// False (with a log) for a view set 0 cannot show yet.
bool image_descriptor(const Resource& resource, const TextureView& view, bootytrap::gfx10::Image& out) {
    namespace g = bootytrap::gfx10;
    const D3D12_RESOURCE_DESC& desc = resource.desc();
    // Plane 1 of a depth-stencil texture is its stencil, viewed as X24_TYPELESS_G8_UINT (D24S8) or
    // X32_TYPELESS_G8X24_UINT (D32S8): eight unsigned bits in G, as D3D12 returns them. The T# is 8_UINT, the
    // format of the console's separate stencil surface, and bind_image views the stencil aspect for it.
    const bool stencil = view.plane == 1;
    if (view.plane > 1 || (stencil && !(resource.aspects() & VK_IMAGE_ASPECT_STENCIL_BIT))) {
        log_once("no such plane in this texture; plane", int(view.plane));
        return false;
    }
    // Each stencil view format belongs to its own DXGI family only, as in D3D12: the family is the texture's DXGI
    // format, not the Vulkan format behind it (a D24 texture may be D32_SFLOAT_S8_UINT underneath).
    const bool stencil_format_fits =
        ((view.format == DXGI_FORMAT_X24_TYPELESS_G8_UINT || view.format == kXboxX16G8) &&
         (desc.Format == DXGI_FORMAT_R24G8_TYPELESS || desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT ||
          desc.Format == kXboxD16S8)) ||
        (view.format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT &&
         (desc.Format == DXGI_FORMAT_R32G8X24_TYPELESS || desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT));
    if (stencil && !stencil_format_fits) {
        log_once("a stencil-plane view needs its texture family's stencil view format; format", int(view.format));
        return false;
    }
    const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const bool msaa = g::multisampled(view.type);
    const bool line = view.type == g::ImageType::image_1d;
    const auto dimension = line ? D3D12_RESOURCE_DIMENSION_TEXTURE1D :
                           view.type == g::ImageType::image_3d ? D3D12_RESOURCE_DIMENSION_TEXTURE3D :
                                                               D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    if (desc.Dimension != dimension || (line && view.layer_count != 1) || msaa != (desc.SampleDesc.Count > 1)) {
        log_once("view type incompatible with texture dimension or sample count; view type", int(view.type));
        return false;
    }
    if (msaa) {
        // The MS bindings expose typed colour SRVs. An MS view has one mip and can name an array slice range.
        // The depth plane of a multisample depth texture is the exception: it is viewed in the image's own format
        // (the depth checks below), and its view samples as float.
        const Format format = texture_storage_format(desc.Format, false);
        const bool depth_plane_ms = (resource.aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) && !stencil;
        if (!depth_plane_ms && (resource.aspects() != VK_IMAGE_ASPECT_COLOR_BIT || format.typeless ||
                                (view.format != DXGI_FORMAT_UNKNOWN && view.format != desc.Format))) {
            log_once("multisample shader view requires a matching typed colour format:", int(desc.Format));
            return false;
        }
        // Four 3-bit selectors followed by D3D12's always-set bit.
        if ((view.mapping >> 12) != 1) {
            log_once("invalid multisample shader view component mapping:", int(view.mapping));
            return false;
        }
    }
    const VkFormat resource_format =
        resource.r9g9b9e5_as_r32_uint() ? VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 : resource.format();
    VkFormat named = resource_format;
    if (volume) {
        const bool compatible = vulkan_format(desc.Format, false).typeless
            ? desc.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS &&
              (view.format == DXGI_FORMAT_R8G8B8A8_UNORM || view.format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
            : view.format == DXGI_FORMAT_UNKNOWN || view.format == desc.Format ||
              (view.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && resource.e5_views());
        if (!compatible) {
            log_once("unsupported volume SRV format for this resource:", int(view.format));
            return false;
        }
    }
    // Depth and depth-stencil textures can only be viewed through their own family's depth-plane SRV format (or
    // UNKNOWN on typed depth textures): in Vulkan a depth image's view format must equal the image's own depth
    // format (VUID-VkImageViewCreateInfo-image-01762 / 09594), so colour view formats such as R16_FLOAT on D16 or
    // R32_UINT on D32 must be rejected. Each view format belongs to its own DXGI family only, whatever format
    // backs the texture (a D24 texture may be D32_SFLOAT_S8_UINT underneath).
    const bool depth_plane = (resource.aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) && !stencil;
    if (depth_plane) {
        const bool depth_format_fits =
            (desc.Format == DXGI_FORMAT_D16_UNORM &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R16_UNORM)) ||
            (desc.Format == DXGI_FORMAT_R16_TYPELESS && view.format == DXGI_FORMAT_R16_UNORM) ||
            (desc.Format == DXGI_FORMAT_D32_FLOAT &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R32_FLOAT)) ||
            (desc.Format == DXGI_FORMAT_R32_TYPELESS && view.format == DXGI_FORMAT_R32_FLOAT) ||
            ((desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT || desc.Format == kXboxD16S8) &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS ||
              view.format == kXboxR16X8)) ||
            (desc.Format == DXGI_FORMAT_R24G8_TYPELESS &&
             (view.format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS || view.format == kXboxR16X8)) ||
            (desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)) ||
            (desc.Format == DXGI_FORMAT_R32G8X24_TYPELESS && view.format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS);
        if (!depth_format_fits) {
            log_once("incompatible depth shader-resource view format:", int(view.format));
            return false;
        }
    }
    if (view.format != DXGI_FORMAT_UNKNOWN && !stencil && !depth_plane) {
        if ((view.format == DXGI_FORMAT_A8_UNORM) != (desc.Format == DXGI_FORMAT_A8_UNORM)) {
            log_once("incompatible typed A8 view format:", int(view.format));
            return false;
        }
        // Only a castable-format list that names the view's format lets a view cross the two families, as WARP and
        // AMD's D3D12 driver accept (relaxed casting).
        if (alpha_unused(view.format) != alpha_unused(desc.Format) && !resource.lists_castable_format(view.format)) {
            log_once("view format from another typeless family (B8G8R8X8 and B8G8R8A8):", int(view.format));
            return false;
        }
        const bool e5_cast = view.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && resource.e5_views();
        if ((view.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) != (desc.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) &&
            !e5_cast) {
            log_once("incompatible R9G9B9E5 view format:", int(view.format));
            return false;
        }
        named = texture_storage_format(view.format, false).format;
        if (g::is_depth_stencil_format(named)) {
            log_once("depth-stencil view format on a colour texture:", int(view.format));
            return false;
        }
    }
    // A 96-bit texture takes views of its own family only (and a four-channel texture none of it), and only the
    // TYPELESS one is cast between FLOAT, UINT and SINT. Its T# names the three-channel format: the swizzle below
    // then reads alpha as one, and bind_image views the RGBA32 image accordingly.
    const bool rgb96 = resource.rgb96();
    if (!stencil && !depth_plane) {
        const bool view_rgb96 = view.format != DXGI_FORMAT_UNKNOWN ? vulkan_format(view.format, false).rgb96 : rgb96;
        if (view_rgb96 != rgb96 ||
            (rgb96 && desc.Format != DXGI_FORMAT_R32G32B32_TYPELESS && named != resource.format())) {
            log_once("view format outside the texture's 96-bit family:", int(view.format));
            return false;
        }
        if (rgb96) named = rgb96_named_format(named);
    }
    if (named == VK_FORMAT_UNDEFINED || !resource.allows_view_format(named)) {
        log_once("view format not in the resource's castable list:", int(view.format));
        return false;
    }
    const std::uint32_t code = stencil ? g::stencil_format : g::format_from_vulkan(named);
    VkFormat view_format = VK_FORMAT_UNDEFINED;
    if (stencil) {
        view_format = resource.format();
    } else if (code && rgb96) {
        view_format = named;
    } else if (code && named == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 && resource.e5_views()) {
        view_format = named;
    } else if (code) {
        view_format = g::vulkan_view_format(resource_format, code, resource.has_view_format_list());
    }
    if (view_format == VK_FORMAT_UNDEFINED) {
        log_once("view format not supported for this texture:", int(view.format));
        return false;
    }
    const UINT layers = volume ? 1 : desc.DepthOrArraySize;
    if (view.first_mip >= desc.MipLevels || view.first_layer >= layers) {
        log_once("view starts past the texture's mips or layers; first mip", int(view.first_mip));
        return false;
    }
    if (msaa && view.layer_count != UINT_MAX && view.layer_count > UINT(desc.DepthOrArraySize) - view.first_layer) {
        log_once("multisample shader view ends past the texture array; layers", int(view.layer_count));
        return false;
    }
    out = {};
    out.address = resource.image_address();
    out.format = code;
    out.type = view.type;
    out.width = std::uint32_t(desc.Width);
    out.height = desc.Height;
    out.depth = volume ? desc.DepthOrArraySize : 1;
    out.samples = desc.SampleDesc.Count;
    out.first_mip = view.first_mip;
    out.mip_count = std::min<UINT>(view.mip_count, desc.MipLevels - view.first_mip);
    out.first_layer = view.first_layer;
    out.layer_count = std::min<UINT>(view.layer_count, layers - view.first_layer);
    if (view.type == g::ImageType::cube) out.layer_count -= out.layer_count % 6;  // whole cubes
    out.resource_mips = desc.MipLevels;
    out.min_lod = view.min_lod;
    if (!out.mip_count || !out.layer_count) {
        log_once("view of no mips or no layers; type", int(view.type));
        return false;
    }
    // D3D12's component mapping picks, for each of R, G, B, A, a channel of the format or a constant; the T#
    // says the same about the hardware's channels, which the format places.
    // A stencil view's format has its eight bits in G and no R, B or A of its own (0, 0, 1 when read).
    // B8G8R8X8 has no alpha: a view in its family reads 1, and a B8G8R8A8 view of a B8G8R8X8 texture (through a
    // castable-format list) the stored byte. The view's format decides, as on WARP and AMD's D3D12 driver.
    // The T#'s format code is the same for both channel orders of a colour format (R8G8B8A8 and B8G8R8A8 are one
    // 8_8_8_8 code), and the image view keeps the image's format; a castable-format list may still ask for the other
    // order, so then the view's own format places the channels. Depth images keep their own format's channels.
    const bool other_order = view.format != DXGI_FORMAT_UNKNOWN && !stencil && !depth_plane && !rgb96 &&
                             named != view_format && !g::is_depth_stencil_format(view_format);
    g::Swizzle channels = g::format_swizzle(other_order ? named : view_format);
    if (stencil) channels = {g::select_zero, g::select_x, g::select_zero, g::select_one};
    else if (desc.Format == DXGI_FORMAT_A8_UNORM) channels = {g::select_zero, g::select_zero, g::select_zero, g::select_x};
    else if (alpha_unused(view.format != DXGI_FORMAT_UNKNOWN ? view.format : desc.Format)) channels[3] = g::select_one;
    for (UINT i = 0; i < 4; ++i) {
        const UINT from = D3D12_DECODE_SHADER_4_COMPONENT_MAPPING(i, view.mapping);
        if (msaa && from > D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1) {
            log_once("invalid multisample shader view component selector:", from);
            return false;
        }
        out.swizzle[i] = from < 4 ? channels[from]
                                  : from == D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0 ? g::select_zero : g::select_one;
    }
    return true;
}

// The S# of a D3D12 sampler.
bootytrap::gfx10::Sampler sampler_descriptor(const D3D12_SAMPLER_DESC& desc, DeviceState* state = nullptr) {
    namespace g = bootytrap::gfx10;
    const auto address = [](D3D12_TEXTURE_ADDRESS_MODE mode) {
        switch (mode) {
        case D3D12_TEXTURE_ADDRESS_MODE_MIRROR: return g::AddressMode::mirror;
        case D3D12_TEXTURE_ADDRESS_MODE_CLAMP: return g::AddressMode::clamp_last_texel;
        case D3D12_TEXTURE_ADDRESS_MODE_BORDER: return g::AddressMode::clamp_border;
        case D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE: return g::AddressMode::mirror_once_last_texel;
        default: return g::AddressMode::wrap;
        }
    };
    const bool anisotropic = D3D12_DECODE_IS_ANISOTROPIC_FILTER(desc.Filter);
    const auto filter = [&](D3D12_FILTER_TYPE type) {
        if (anisotropic) return type == D3D12_FILTER_TYPE_LINEAR ? g::Filter::aniso_bilinear : g::Filter::aniso_point;
        return type == D3D12_FILTER_TYPE_LINEAR ? g::Filter::bilinear : g::Filter::point;
    };
    g::Sampler out{};
    out.address_u = address(desc.AddressU);
    out.address_v = address(desc.AddressV);
    out.address_w = address(desc.AddressW);
    out.mag_filter = filter(D3D12_DECODE_MAG_FILTER(desc.Filter));
    out.min_filter = filter(D3D12_DECODE_MIN_FILTER(desc.Filter));
    out.mip_filter = D3D12_DECODE_MIP_FILTER(desc.Filter) == D3D12_FILTER_TYPE_LINEAR ? g::MipFilter::linear
                                                                                    : g::MipFilter::point;
    out.max_anisotropy = anisotropic ? std::clamp<UINT>(desc.MaxAnisotropy, 1, 16) : 1;
    const D3D12_FILTER_REDUCTION_TYPE reduction = D3D12_DECODE_FILTER_REDUCTION(desc.Filter);
    // D3D12's comparison functions are 1 (NEVER) to 8 (ALWAYS); the S#'s are 0 to 7 in the same order.
    if (reduction == D3D12_FILTER_REDUCTION_TYPE_COMPARISON && desc.ComparisonFunc >= D3D12_COMPARISON_FUNC_NEVER)
        out.compare = g::CompareFunction(desc.ComparisonFunc - D3D12_COMPARISON_FUNC_NEVER);
    out.compare_never = reduction == D3D12_FILTER_REDUCTION_TYPE_COMPARISON &&
                        desc.ComparisonFunc == D3D12_COMPARISON_FUNC_NEVER;
    if (reduction == D3D12_FILTER_REDUCTION_TYPE_MINIMUM) out.filter_mode = g::FilterMode::minimum;
    if (reduction == D3D12_FILTER_REDUCTION_TYPE_MAXIMUM) out.filter_mode = g::FilterMode::maximum;
    out.min_lod = desc.MinLOD;
    out.max_lod = desc.MaxLOD;
    out.lod_bias = desc.MipLODBias;
    const FLOAT* border = desc.BorderColor;
    const bool black = border[0] == 0 && border[1] == 0 && border[2] == 0;
    if (black && border[3] == 0) {
        out.border_color = g::BorderColor::transparent_black;
    } else if (black && border[3] == 1) {
        out.border_color = g::BorderColor::opaque_black;
    } else if (border[0] == 1 && border[1] == 1 && border[2] == 1 && border[3] == 1) {
        out.border_color = g::BorderColor::opaque_white;
    } else {
        out.border_color = g::BorderColor::table;
        if (state) out.border_color_index = state->register_border_color(false, border);
    }
    return out;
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

// The Vulkan objects create_vulkan_device_standalone made, destroyed with the device.
struct OwnedRuntime {
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkDestroyInstance destroy_instance = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VkInstance instance = VK_NULL_HANDLE;
};

class Device final
    : public Object<Device, ID3D12Device11Stubs, ID3D12Object, ID3D12Device, ID3D12Device1, ID3D12Device2,
                    ID3D12Device3, ID3D12Device4, ID3D12Device5, ID3D12Device6, ID3D12Device7, ID3D12Device8,
                    ID3D12Device9, ID3D12Device10, ID3D12Device11> {
public:
    // {c58e1d27-3a96-4b4f-9e72-6d0a8b5f3c61}
    static constexpr GUID kTag{0xc58e1d27, 0x3a96, 0x4b4f, {0x9e, 0x72, 0x6d, 0x0a, 0x8b, 0x5f, 0x3c, 0x61}};

    explicit Device(const VulkanDeviceInfo& info) {
        // Every Vulkan device serves Xbox device slot 133, whichever entry made it: create_vulkan_device and the
        // standalone device gta6rt --run uses both come through here (found in review: registering only in
        // create_vulkan_device left the retail path without it).
        rt::d3d12_xs::set_placed_at_va_handler(&create_buffer_at_host_address);
        rt::d3d12_xs::set_title_va_handler(&set_resource_title_va);
        state_.info = info;
        library_preload_ = std::thread([this] { state_.library(); });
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
            char text[4] = {};
            size_t length = 0;
            const bool sysmem = getenv_s(&length, text, "BOOTYTRAP_UPLOAD_SYSMEM") == 0 && length > 1 && text[0] != '0';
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
        bootytrap::memory_report::install(state_.context->vk.vkAllocateMemory, state_.context->vk.vkFreeMemory,
                                          state_.memory);
        if (info.physical && state_.format_properties) {
            state_.context->set_color_attachment_format(
                [physical = info.physical, get_props = state_.format_properties](VkFormat format) {
                    VkFormatProperties properties{};
                    get_props(physical, format, &properties);
                    return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
                });
        }
        if (const char* w = std::getenv("BOOTYTRAP_WINDOW"); w && w[0] == '1' && state_.context->loaded())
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

    // Set 0 of every translated shader that declares bindings: images, samplers and the descriptor hash table
    // (docs section 3.4). Each ExecuteCommandLists brings it up to date before its commands are written.
    bool create_bindless(PFN_vkGetDeviceProcAddr get_device) {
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
                if (st->bindless) st->bindless->remove_image(static_cast<bootytrap::ImageDimension>(dim), idx);
            },
            &state_);
        state_.context->set_bindless_prepare([this](VkCommandBuffer command_buffer) {
            std::unique_lock lock(state_.descriptor_mutex);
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
            const bool flushed = state_.bindless->flush(command_buffer, context.submitted_retire_ticket());
            if (flushed && state_.bindless->last_flush_replaced()) context.note_bindless_upload();
            return flushed;
        });
        state_.context->set_bindless_current([this]() {
            std::lock_guard lock(state_.descriptor_mutex);
            return state_.bindless ? state_.bindless->set() : VK_NULL_HANDLE;
        });
        {
            char text[8] = {};
            size_t length = 0;
            state_.bindless_legacy_idle = getenv_s(&length, text, "BOOTYTRAP_BINDLESS_IDLE_WAIT") == 0 && length > 1 &&
                                          text[0] != '0';
        }
        state_.context->set_bindless_commit([this](bool submitted) {
            std::lock_guard lock(state_.descriptor_mutex);
            if (state_.bindless) state_.bindless->table_upload_result(submitted);
        });
        return true;
    }

    // BOOTYTRAP_ARENA_MB sets its size (default 256, at most 4095, and no more than the device's maxBufferSize and
    // maxMemoryAllocationSize allow: src/arena_size.h): it holds every default-heap buffer, shader-visible
    // descriptor heap and shader program. M0-M3 keep it host-visible (section 3.3, memory type policy).
    bool create_window() {
        auto& vk = state_.context->vk;
        auto& window = state_.window;
        const VkDevice dev = state_.info.device;
        if (!state_.info.capture_replay || !vk.vkGetBufferOpaqueCaptureAddress || !vk.vkQueueBindSparse ||
            !state_.info.features.sparseResidencyBuffer || !state_.info.features.sparseResidencyAliased) {
            BT_INFO("d3d12", "GPU window: the device lacks capture/replay addresses or sparse buffers\n");
            return false;
        }
        const char* gb = std::getenv("BOOTYTRAP_WINDOW_GB");
        const VkDeviceSize want = VkDeviceSize(gb ? std::strtoull(gb, nullptr, 10) : 72) << 30;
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
        const VkDeviceAddress base = (top - (count - 1) * DeviceState::Window::kBuffer) & ~VkDeviceAddress(0x3FFFFF);
        at.pNext = info.pNext;
        info.pNext = &at;
        for (std::size_t k = 0; k < count; ++k) {
            at.opaqueCaptureAddress = base + k * DeviceState::Window::kBuffer;
            VkBuffer b = VK_NULL_HANDLE;
            if (vk.vkCreateBuffer(dev, &info, nullptr, &b) != VK_SUCCESS || address_of(b) != at.opaqueCaptureAddress) {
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
        window.base = base;
        window.size = count * DeviceState::Window::kBuffer;
        BT_INFO("d3d12", "GPU window: %zu sparse buffers, %.1f GiB from 0x%llx (console VA 0)\n",
                     count, double(window.size) / double(1ull << 30), static_cast<unsigned long long>(base));
        return true;
    }

    // The arena moves into the window: its memory bound at [0, its size) by the first flush, its buffer replaced by
    // the window's first, heap_base the window's base. Then title pages are bound as XMem and queue slot 31 map them.
    bool attach_window() {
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
        char bind_all[4] = {};
        std::size_t bind_all_length = 0;
        window.bind_all = getenv_s(&bind_all_length, bind_all, "BOOTYTRAP_WINDOW_BIND_ALL") == 0 && bind_all_length > 1 &&
                          bind_all[0] != '0';
        if (window.bind_all) BT_INFO("d3d12", "GPU window: every mapped page bound (BOOTYTRAP_WINDOW_BIND_ALL)\n");
        window.arena_pending = true;
        window.arena_own_buffer = arena.buffer;
        arena.buffer = window.buffers[0];
        arena.address = window.base;
        state_.context->set_heap_base(window.base);
        state_.context->set_zero_page(arena.buffer, 0, kArenaReserved);
        state_.context->set_arena(arena.buffer, arena.size);
        state_.context->set_window_buffers(window.buffers, DeviceState::Window::kBuffer);
        state_.context->set_window_flush([this](VkQueue queue) { return state_.flush_window(queue); }, window.progress);
        const bool listening = rt::d3d12_xs::listen_gpu_pages();
        BT_INFO("d3d12", "GPU window: heap_base 0x%llx, arena bound at [0, 0x%llx)%s\n",
                     static_cast<unsigned long long>(window.base), static_cast<unsigned long long>(window.arena_bound),
                     listening ? ", title pages bound as they are mapped" : ", no XMem page source");
        return true;
    }

    bool create_arena() {
        auto& vk = state_.context->vk;
        if (!vk.vkGetBufferDeviceAddress) return false;
        char text[16] = {};
        size_t length = 0;
        const bool set = getenv_s(&length, text, "BOOTYTRAP_ARENA_MB") == 0 && length > 1;
        bootytrap::ArenaLimits limits{state_.info.max_buffer_size, state_.info.max_memory_allocation_size};
        // With the window the arena's memory is bound in its first buffer, so it fits there.
        if (!state_.window.buffers.empty())
            limits.max_buffer_size = limits.max_buffer_size
                                         ? std::min<VkDeviceSize>(limits.max_buffer_size, DeviceState::Window::kBuffer)
                                         : DeviceState::Window::kBuffer;
        bootytrap::ArenaSize size = bootytrap::decide_arena_size(set ? text : nullptr, limits);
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
            size = bootytrap::decide_arena_size(set ? text : nullptr, limits, requirements.size - info.size);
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
        char lazy_text[4] = {};
        length = 0;
        const bool lazy_off = getenv_s(&length, lazy_text, "BOOTYTRAP_ARENA_LAZY") == 0 && length > 1 && lazy_text[0] == '0';
        if (!lazy_off && state_.info.map_memory_placed && vk.vkMapMemory2KHR && !state_.window.buffers.empty()) {
            constexpr VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const std::uint32_t usable = requirements.memoryTypeBits & state_.window.memory_types;
            std::uint32_t type = UINT32_MAX;
            for (const VkMemoryPropertyFlags want : {host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host})
                for (std::uint32_t i = 0; i < state_.memory.memoryTypeCount && type == UINT32_MAX; ++i)
                    if ((usable & (1u << i)) && (state_.memory.memoryTypes[i].propertyFlags & want) == want) type = i;
            void* reserved = type == UINT32_MAX ? nullptr
                                                : VirtualAlloc(nullptr, SIZE_T(info.size), MEM_RESERVE, PAGE_NOACCESS);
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
                    g_arena_state = &state_;
                    arena.peak_end = kArenaReserved;
                    char log[4] = {};
                    length = 0;
                    arena.log = getenv_s(&length, log, "BOOTYTRAP_ARENA_LOG") == 0 && length > 1 && log[0] != '0';
                    state_.context->set_heap_base(arena.address);
                    state_.context->set_zero_page(arena.buffer, 0, kArenaReserved);
                    state_.context->set_arena(arena.buffer, arena.size);
                    BT_INFO("d3d12", "GPU address arena: %llu MiB backed in 64 MiB chunks as it is used\n",
                            static_cast<unsigned long long>(arena.size >> 20));
                    return true;
                }
                VirtualFree(reserved, 0, MEM_RELEASE);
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
        g_arena_state = &state_;
        arena.peak_end = kArenaReserved;
        char log[4] = {};
        length = 0;
        arena.log = getenv_s(&length, log, "BOOTYTRAP_ARENA_LOG") == 0 && length > 1 && log[0] != '0';
        state_.context->set_heap_base(arena.address);
        state_.context->set_zero_page(arena.buffer, 0, kArenaReserved);
        state_.context->set_arena(arena.buffer, arena.size);
        return true;
    }

    ~Device() override {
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

    bool ok() const { return state_.context && state_.context->loaded(); }
    const VulkanDeviceInfo& info() const { return state_.info; }
    // Acceleration-structure resources work: KHR builds, or the XDXR records (which need the GPU address arena).
    bool acceleration_structures() const {
        return state_.info.ray_tracing || (state_.info.xdxr_acceleration_structures && state_.info.buffer_device_address);
    }
    bool upload_in_vram() const { return state_.upload_in_vram; }
    bootytrap::VulkanContext& context() { return *state_.context; }
    const bootytrap::BindlessSet* bindless() const { return state_.bindless.get(); }
    const DeviceState& state() const { return state_; }
    IUnknown* holder() { return identity(); }
    bool bind_sampler(const bootytrap::gfx10::SamplerWords& words) { return state_.bind_sampler(words); }
    void own(const OwnedRuntime& owned) { owned_ = owned; }
    void set_outer(IUnknown* outer) { outer_ = outer; }

    UINT STDMETHODCALLTYPE GetNodeCount() override { return 1; }

    // The Vulkan physical device's LUID, which is the DXGI adapter's on Windows. Zero (logged) when the driver has
    // none to report (deviceLUIDValid false).
    LUID STDMETHODCALLTYPE GetAdapterLuid() override { return state_.luid; }

    // The CUSTOM equivalent of a standard heap type, from the D3D12 documentation's table for a NUMA adapter
    // (D3D12_FEATURE_ARCHITECTURE answers UMA = FALSE): DEFAULT is GPU-only memory in L1, UPLOAD write-combined
    // and READBACK write-back system memory in L0, GPU_UPLOAD write-combined L1. CUSTOM and unknown types have
    // no equivalent and get an all-zero answer (D3D12 reports them through the debug layer), with node 0 in both node
    // masks as the host runtime gives it (d3d12_fence_timing_test compares CUSTOM, an unknown type and node mask 2).
    D3D12_HEAP_PROPERTIES STDMETHODCALLTYPE GetCustomHeapProperties(UINT node_mask, D3D12_HEAP_TYPE type) override {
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

    HRESULT STDMETHODCALLTYPE SetEventOnMultipleFenceCompletion(ID3D12Fence* const* fences, const UINT64* values,
                                                                UINT count, D3D12_MULTIPLE_FENCE_WAIT_FLAGS flags,
                                                                HANDLE event) override {
        return set_event_on_multiple_fence_completion(*state_.context, fences, values, count, flags, event);
    }
    HRESULT STDMETHODCALLTYPE GetDeviceRemovedReason() override {
        if (removed_.load(std::memory_order_acquire)) return DXGI_ERROR_DEVICE_REMOVED;
        return (state_.context && state_.context->is_device_lost()) ? DXGI_ERROR_DEVICE_REMOVED : S_OK;
    }

    // Residency and power (D3D-33, docs/d3d12_vulkan.md section 4.1). Vulkan has no residency API: memory from
    // vkAllocateMemory stays usable by the device until vkFreeMemory, and paging under pressure is the kernel
    // driver's job (WDDM on Windows), invisible to the application. So every pageable object of this device is
    // always resident, MakeResident has nothing to do and Evict, which D3D12 documents as a hint the runtime may
    // defer, can be dropped. Only the arguments are checked; the objects themselves are not touched.
    HRESULT STDMETHODCALLTYPE MakeResident(UINT count, ID3D12Pageable* const* objects) override {
        return count && !objects ? E_INVALIDARG : S_OK;
    }

    HRESULT STDMETHODCALLTYPE Evict(UINT count, ID3D12Pageable* const* objects) override {
        return count && !objects ? E_INVALIDARG : S_OK;
    }

    // Device1: priorities only order what the OS evicts first under memory pressure. VK_EXT_pageable_device_local_memory
    // could pass them on, but it is optional and changes no result, so they are accepted and dropped. Any UINT is a
    // valid priority (the D3D12_RESIDENCY_PRIORITY values are named points, the low 24 bits a refinement). As on the
    // host runtime (d3d12_residency_test, RTX 3060 / 610.88), only objects that own their memory take one: committed
    // resources and heaps. A placed resource (a reserved one too, by the same rule; not measured), a descriptor heap, a query heap or a fence is E_INVALIDARG.
    // The host also removes its device then (DXGI_ERROR_INVALID_CALL); the layer doesn't, since a console title that
    // sets priorities on its placed resources would lose its device over a hint.
    HRESULT STDMETHODCALLTYPE SetResidencyPriority(UINT count, ID3D12Pageable* const* objects,
                                                   const D3D12_RESIDENCY_PRIORITY* priorities) override {
        if (count && (!objects || !priorities)) return E_INVALIDARG;
        for (UINT i = 0; i < count; ++i) {
            if (from<Heap>(objects[i])) continue;
            const Resource* resource = from<Resource>(objects[i]);
            if (!resource || !resource->committed()) return E_INVALIDARG;
        }
        return S_OK;
    }

    // Device3: the asynchronous MakeResident. The objects are already resident, so the work is complete at once
    // and the fence is signalled from the CPU now. The caller's queue Wait on it must not hang, which is why the
    // signal is kept although the residency part is a no-op. DENY_OVERBUDGET cannot fail: nothing is paged in. A
    // null fence is accepted, as the host runtime does: there is nothing to signal.
    HRESULT STDMETHODCALLTYPE EnqueueMakeResident(D3D12_RESIDENCY_FLAGS flags, UINT count,
                                                  ID3D12Pageable* const* objects, ID3D12Fence* fence,
                                                  UINT64 value) override {
        if ((count && !objects) || (flags & ~D3D12_RESIDENCY_FLAG_DENY_OVERBUDGET)) return E_INVALIDARG;
        return fence ? fence->Signal(value) : S_OK;
    }

    // Stable power state pins GPU clocks for profiling, a developer-mode feature on Windows. Vulkan has no clock
    // control (vendor tools do it outside the API), and the game's frame does not depend on the clocks, so the
    // request is accepted. Success is what D3D12 returns on a machine where the call is allowed.
    HRESULT STDMETHODCALLTYPE SetStablePowerState(BOOL) override { return S_OK; }

    // Device6: lets the driver run background shader recompilation and profiling-guided optimisation. Vulkan
    // drivers do that, if at all, without an API to steer it, so there is nothing to start or stop. The completion
    // event is set at once, since no measurement is running, and no further measurements are wanted.
    HRESULT STDMETHODCALLTYPE SetBackgroundProcessingMode(D3D12_BACKGROUND_PROCESSING_MODE mode,
                                                          D3D12_MEASUREMENTS_ACTION action, HANDLE event,
                                                          BOOL* further_measurements) override {
        if (unsigned(mode) > unsigned(D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_PROFILING_BY_SYSTEM) ||
            unsigned(action) > unsigned(D3D12_MEASUREMENTS_ACTION_DISCARD_PREVIOUS))
            return E_INVALIDARG;
        if (further_measurements) *further_measurements = FALSE;
        if (event) SetEvent(event);
        return S_OK;
    }

    // STUB
    HRESULT STDMETHODCALLTYPE EnumerateMetaCommands(UINT* count, D3D12_META_COMMAND_DESC*) override {
        if (!count) return E_INVALIDARG;
        *count = 0;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE EnumerateMetaCommandParameters(REFGUID, D3D12_META_COMMAND_PARAMETER_STAGE, UINT*,
                                                             UINT*, D3D12_META_COMMAND_PARAMETER_DESC*) override {
        return E_INVALIDARG;
    }

    HRESULT STDMETHODCALLTYPE CreateMetaCommand(REFGUID, UINT, const void*, SIZE_T, REFIID, void** out) override {
        if (out) *out = nullptr;
        return E_INVALIDARG;
    }

    // STUB
    D3D12_DRIVER_MATCHING_IDENTIFIER_STATUS STDMETHODCALLTYPE CheckDriverMatchingIdentifier(
        D3D12_SERIALIZED_DATA_TYPE type, const D3D12_SERIALIZED_DATA_DRIVER_MATCHING_IDENTIFIER*) override {
        return type == D3D12_SERIALIZED_DATA_RAYTRACING_ACCELERATION_STRUCTURE
                   ? D3D12_DRIVER_MATCHING_IDENTIFIER_UNRECOGNIZED
                   : D3D12_DRIVER_MATCHING_IDENTIFIER_UNSUPPORTED_TYPE;
    }

    // STUB
    void STDMETHODCALLTYPE RemoveDevice() override { removed_.store(true, std::memory_order_release); }

    HRESULT STDMETHODCALLTYPE CreateCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID riid,
                                                 void** out) override {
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
        const bool compute = desc->Type == D3D12_COMMAND_LIST_TYPE_COMPUTE;
        const bool copy = desc->Type == D3D12_COMMAND_LIST_TYPE_COPY;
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

    HRESULT STDMETHODCALLTYPE CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE type, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device::CreateCommandAllocator";
        return d3d12_trace::result(method, create_command_allocator(type, riid, out, identity()));
    }

    HRESULT STDMETHODCALLTYPE CreateCommandList(UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
                                                ID3D12CommandAllocator* allocator, ID3D12PipelineState* state,
                                                REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device::CreateCommandList";
        if (out) *out = nullptr;
        if (node_mask & ~1u) return d3d12_trace::result(method, E_INVALIDARG);  // one node, as the host answers
        // The initial pipeline state is set as SetPipelineState would set it (a bundle's is its first deferred call).
        HRESULT hr = create_command_list(type, allocator, riid, out, identity(), state);
        return d3d12_trace::result(method, hr);
    }

    // Device4: a list created closed, without an allocator.
    HRESULT STDMETHODCALLTYPE CreateCommandList1(UINT node_mask, D3D12_COMMAND_LIST_TYPE type,
                                                 D3D12_COMMAND_LIST_FLAGS, REFIID riid, void** out) override {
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

    HRESULT STDMETHODCALLTYPE CreateFence(UINT64 initial, D3D12_FENCE_FLAGS flags, REFIID riid, void** out) override {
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

    HRESULT STDMETHODCALLTYPE CreateCommandSignature(const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                                     ID3D12RootSignature* root_signature, REFIID riid,
                                                     void** out) override {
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

    void STDMETHODCALLTYPE GetRaytracingAccelerationStructurePrebuildInfo(
        const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS* desc,
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO* out) override {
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

    HRESULT STDMETHODCALLTYPE CreateDescriptorHeap(const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid,
                                                   void** out) override {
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

    HRESULT STDMETHODCALLTYPE CreateQueryHeap(const D3D12_QUERY_HEAP_DESC* desc, REFIID riid, void** out) override {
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

    HRESULT STDMETHODCALLTYPE CreateRootSignature(UINT node_mask, const void* blob, SIZE_T size, REFIID riid,
                                                  void** out) override {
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
        // The repository's root-signature model (runtime/src/root_signature.h): parse the RTS0 blob, then pack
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
            static const bool describe = std::getenv("BOOTYTRAP_DIAG_DIR") != nullptr;  // DEBUG, uncommitted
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
        if (std::getenv("BOOTYTRAP_DIAG_DIR")) {  // DEBUG, uncommitted: which object the lines above describe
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

    // PC slot 11; the Xbox ABI reaches it through device slots 62 and 67 (the proxy forwards).
    HRESULT STDMETHODCALLTYPE CreateComputePipelineState(const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid,
                                                         void** out) override {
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

    HRESULT STDMETHODCALLTYPE CreateGraphicsPipelineState(const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc, REFIID riid,
                                                          void** out) override {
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

    // Device1: in-memory pipeline library (docs/d3d12_vulkan.md sections 3.6 and 4).
    HRESULT STDMETHODCALLTYPE CreatePipelineLibrary(const void* blob, SIZE_T size, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device1::CreatePipelineLibrary";
        // A refused blob leaves *out as it was, as the host runtime does; a wrong interface nulls it (hand_out).
        if (size > 0) {
            const HRESULT checked = PipelineLibrary::check_blob(blob, size);
            if (FAILED(checked)) return d3d12_trace::result(method, checked);
        }
        if (!out) return d3d12_trace::result(method, S_FALSE);
        *out = nullptr;
        auto* lib = new PipelineLibrary();
        lib->attach_device(identity());
        return d3d12_trace::result(method, hand_out(lib, riid, out));
    }

    // Device9: process-wide shader cache sessions (in-memory and disk-backed) and control (D3D-34).
    HRESULT STDMETHODCALLTYPE CreateShaderCacheSession(const D3D12_SHADER_CACHE_SESSION_DESC* desc, REFIID riid,
                                                       void** out) override {
        constexpr auto method = "ID3D12Device9::CreateShaderCacheSession";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        const GUID zero_guid{};
        if (std::memcmp(&desc->Identifier, &zero_guid, sizeof(GUID)) == 0)
            return d3d12_trace::result(method, E_INVALIDARG);
        if (desc->Mode != D3D12_SHADER_CACHE_MODE_MEMORY && desc->Mode != D3D12_SHADER_CACHE_MODE_DISK)
            return d3d12_trace::result(method, E_INVALIDARG);
        constexpr UINT kKnownFlags = D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED | D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR;
        if (UINT(desc->Flags) & ~kKnownFlags) return d3d12_trace::result(method, E_INVALIDARG);
        if (!out) return d3d12_trace::result(method, S_FALSE);
        std::wstring disk_path;
        if (desc->Mode == D3D12_SHADER_CACHE_MODE_DISK) {
            VkPhysicalDeviceProperties props{};
            if (state_.info.get_instance_proc && state_.info.instance && state_.info.physical) {
                if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                        state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceProperties")))
                    get_props(state_.info.physical, &props);
            }
            const auto path = shader_cache_disk_path(*desc, props);
            if (path.empty()) return d3d12_trace::result(method, E_FAIL);
            disk_path = path.wstring();
        }
        const ShaderCacheKey key{desc->Identifier, desc->Mode, std::move(disk_path)};
        auto& registry = process_shader_cache_registry();
        const UINT max_file_bytes = desc->MaximumValueFileSizeBytes ? desc->MaximumValueFileSizeBytes
                                                                    : ShaderCacheStore::kDefaultMaxValueFileBytes;
        std::shared_ptr<ShaderCacheStore> store;
        if (const HRESULT hr = registry.acquire(key, desc->Version, max_file_bytes, store); FAILED(hr))
            return d3d12_trace::result(method, hr);
        auto* session = new ShaderCacheSession(*desc, key, registry, std::move(store));
        session->attach_device(identity());
        return d3d12_trace::result(method, hand_out(session, riid, out));
    }

    HRESULT STDMETHODCALLTYPE ShaderCacheControl(D3D12_SHADER_CACHE_KIND_FLAGS kinds,
                                                 D3D12_SHADER_CACHE_CONTROL_FLAGS control) override {
        constexpr auto method = "ID3D12Device9::ShaderCacheControl";
        constexpr UINT kKnownKinds = D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER |
                                     D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CONVERSIONS |
                                     D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED |
                                     D3D12_SHADER_CACHE_KIND_FLAG_APPLICATION_MANAGED;
        constexpr UINT kKnownControls = D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE |
                                        D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE | D3D12_SHADER_CACHE_CONTROL_FLAG_CLEAR;
        if (!kinds || (UINT(kinds) & ~kKnownKinds) || !control || (UINT(control) & ~kKnownControls))
            return d3d12_trace::result(method, E_INVALIDARG);
        if ((control & D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE) && (control & D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE))
            return d3d12_trace::result(method, E_INVALIDARG);
        auto& registry = process_shader_cache_registry();
        if (kinds & D3D12_SHADER_CACHE_KIND_FLAG_APPLICATION_MANAGED) {
            if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_CLEAR) registry.clear_all();
            if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE)
                registry.disabled.store(true, std::memory_order_relaxed);
            if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE)
                registry.disabled.store(false, std::memory_order_relaxed);
        }
        return d3d12_trace::result(method, S_OK);
    }

    // ID3D12Device2: a PSO from a pipeline state stream. A CS makes a compute PSO, an MS a mesh PSO, a VS the same
    // graphics PSO CreateGraphicsPipelineState makes (parse_pipeline_stream).
    HRESULT STDMETHODCALLTYPE CreatePipelineState(const D3D12_PIPELINE_STATE_STREAM_DESC* desc, REFIID riid,
                                                  void** out) override {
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

    UINT STDMETHODCALLTYPE GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE) override {
        return kDescriptorSize;
    }

    void STDMETHODCALLTYPE CreateRenderTargetView(ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                                                  D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateRenderTargetView");
        view_census("RTV", resource, desc);
        if (!destination.ptr) return;
        bootytrap::TargetView view{};
        bootytrap::ResourceId rid = 0;
        D3D12_RESOURCE_DESC rd{};
        const Resource* r = Resource::from<Resource>(resource);
        if (r) {
            rid = r->id();
            rd = const_cast<Resource*>(r)->GetDesc();
        } else if (resource && state_.context->has_resource(resource_id(resource))) {
            rid = resource_id(resource);
            rd = resource->GetDesc();
        }
        if (rid) {
            view = {rid, 0, 0, rd.DepthOrArraySize};
            if (rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
                view = volume_rtv(rid, rd, desc);
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1D) {
                view = line_target_view(rid, rd, desc->Texture1D.MipSlice, 0, 1);
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1DARRAY) {
                view = line_target_view(rid, rd, desc->Texture1DArray.MipSlice,
                                        desc->Texture1DArray.FirstArraySlice, desc->Texture1DArray.ArraySize);
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D) {
                view = {rid, desc->Texture2D.MipSlice, 0, 1};
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMS) {
                view = {rid, 0, 0, 1};
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DARRAY) {
                view = {rid, desc->Texture2DArray.MipSlice, desc->Texture2DArray.FirstArraySlice,
                        view_slices(rd, desc->Texture2DArray.FirstArraySlice, desc->Texture2DArray.ArraySize)};
            } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY) {
                // Multisample textures have one mip, so only the slice range is chosen (as for the DSV).
                view = {rid, 0, desc->Texture2DMSArray.FirstArraySlice,
                        view_slices(rd, desc->Texture2DMSArray.FirstArraySlice, desc->Texture2DMSArray.ArraySize)};
            } else if (desc) {
                log_once("render-target view dimension not supported:", desc->ViewDimension);
                view = {};
            }
            // A TYPELESS color texture of any family takes RTVs in its family's formats (D3D-275; RGBA8 only before).
            const bool typeless_color = vulkan_format(rd.Format, false).typeless &&
                                        !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
            const bool typed_rgba8 = rd.Format == DXGI_FORMAT_R8G8B8A8_UNORM ||
                rd.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || rd.Format == DXGI_FORMAT_R8G8B8A8_UINT;
            // An RGBA8 or BGRA8 texture whose castable list names the RTV's format in the other channel order, or
            // across B8G8R8X8 and B8G8R8A8, gets an RTV in that format.
            const DXGI_FORMAT asked = desc && desc->Format != DXGI_FORMAT_UNKNOWN ? desc->Format : rd.Format;
            const bool cast_listed = r && asked != rd.Format && rgba8_any_order(rd.Format) && rgba8_any_order(asked) &&
                                     r->lists_castable_format(asked);
            // A typed BGRA8 or B8G8R8X8 texture with a castable list refuses an RTV in another format the list
            // doesn't name, as a typed RGBA8 texture does. Without a list it keeps the image's format, as before.
            const bool typed_bgra8_listed = r && !typed_rgba8 && rgba8_any_order(rd.Format) &&
                                            r->has_castable_formats();
            if (rd.Format == DXGI_FORMAT_A8_UNORM || (desc && desc->Format == DXGI_FORMAT_A8_UNORM)) {
                const bool a8_target = rd.Format == DXGI_FORMAT_A8_UNORM &&
                                       (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) && a_unorm_attachments.load();
                if (a8_target && (!desc || desc->Format == DXGI_FORMAT_UNKNOWN || desc->Format == DXGI_FORMAT_A8_UNORM))
                    view.format = static_cast<bootytrap::ColorViewFormat>(VK_FORMAT_A8_UNORM_KHR);
                // An R8 view of an A8 texture: the image's R8_UNORM storage, listed in its formats.
                else if (a8_target && (desc->Format == DXGI_FORMAT_R8_UNORM || desc->Format == DXGI_FORMAT_R8_TYPELESS))
                    view.format = static_cast<bootytrap::ColorViewFormat>(VK_FORMAT_R8_UNORM);
                else
                    view = {};
                // DEBUG: Scaleform's gradient mask (an A8 target) stayed zero in sp23 and no A8 pipeline was built in sp24.
                static std::atomic<int> said{0};
                if (said.fetch_add(1, std::memory_order_relaxed) < 16)
                    BT_INFO("d3d12", "A8 RTV: resource %llux%u format %d flags 0x%x, view format %d dimension %d -> %s\n",
                            (unsigned long long)rd.Width, rd.Height, int(rd.Format), unsigned(rd.Flags),
                            desc ? int(desc->Format) : -1, desc ? int(desc->ViewDimension) : -1,
                            !view.resource ? "REFUSED" : int(view.format) == int(VK_FORMAT_R8_UNORM) ? "R8 view" : "A8 view");
            } else if (rd.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP ||
                       (desc && desc->Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP)) {
                if (rd.Format != DXGI_FORMAT_R9G9B9E5_SHAREDEXP || !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
                    (desc && desc->Format != DXGI_FORMAT_UNKNOWN && desc->Format != rd.Format))
                    view = {};
            } else if (typeless_color || typed_rgba8 || cast_listed || typed_bgra8_listed) {
                const DXGI_FORMAT requested = asked;
                // A typed UNORM RGBA8 resource with a castable list may be viewed in a listed family format
                // (D3D-85's committed path, D3D-90's placed one): its image is mutable and lists the view
                // format, so the reinterpretation is the typeless path's. Only a UNORM image is advertised,
                // as that is what the clear path reinterprets.
                const bool listed = requested == rd.Format ||
                                    (r && r->has_view_format_list() &&
                                     r->allows_view_format(vulkan_format(requested, false).format));
                // A UNORM view of an sRGB texture: the image lists its UNORM twin (lists_srgb_twin).
                const bool srgb_unorm = requested != rd.Format && r && r->srgb_twin() &&
                                        vulkan_format(requested, false).format ==
                                            srgb_storage_format(vulkan_format(rd.Format, false).format);
                if (typeless_color || cast_listed || srgb_unorm ||
                    (requested != rd.Format && listed && rd.Format == DXGI_FORMAT_R8G8B8A8_UNORM)) {
                    const bool msaa = rd.SampleDesc.Count > 1;
                    const bool plain_1d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1D;
                    const bool array_1d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                    const bool plain_2d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D;
                    const bool array_2d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                    const bool ms = msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMS;
                    const bool ms_array = msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                    const UINT plane = plain_2d ? desc->Texture2D.PlaneSlice :
                        array_2d ? desc->Texture2DArray.PlaneSlice : 0;
                    const bool dim_ok = ((plain_1d || array_1d) && rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) ||
                                        ((plain_2d || array_2d || ms || ms_array) &&
                                         rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D);
                    // Subtraction keeps malformed layer ranges from overflowing during validation.
                    if (!dim_ok || plane || !view.resource || view.mip >= rd.MipLevels ||
                        !view.layer_count || view.first_layer >= rd.DepthOrArraySize ||
                        view.layer_count > rd.DepthOrArraySize - view.first_layer ||
                        !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)) {
                        view = {};
                    } else {
                        // The view's own format, of the resource's family (B8G8R8X8 and B8G8R8A8 are two families
                        // that share Vulkan formats) or named by its castable list; the clear and the attachment
                        // view reinterpret the image in it.
                        const Format named = vulkan_format(requested, false);
                        const int family = bootytrap::detail::typeless_view_family(named.format);
                        const bool same_family =
                            alpha_unused(requested) == alpha_unused(rd.Format) &&
                            family == bootytrap::detail::typeless_view_family(vulkan_format(rd.Format, false).format);
                        if (named.typeless || named.rgb96 || !family || !(same_family || cast_listed))
                            view = {};
                        else
                            view.format = static_cast<bootytrap::ColorViewFormat>(named.format);
                        if (view.resource) {
                            const auto format = vulkan_format(requested, false);
                            VkFormatProperties properties{};
                            state_.format_properties(state_.info.physical, format.format, &properties);
                            if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) view = {};
                        }
                    }
                } else if (requested != rd.Format) {
                    view = {}; // No typed-resource format casting is advertised by this backend.
                }
                if (!view.resource) log_once("unsupported typeless or RGBA8 RTV format/subresource:", int(requested));
            }
        } else if (resource) {
            stub("ID3D12Device::CreateRenderTargetView(resource from another device)");
        }
        std::memcpy(reinterpret_cast<void*>(destination.ptr), &view, sizeof(view));
    }

    void STDMETHODCALLTYPE CreateDepthStencilView(ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                                                  D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateDepthStencilView");
        view_census("DSV", resource, desc);
        if (!destination.ptr) return;
        bootytrap::TargetView view{};
        if (const Resource* r = Resource::from<Resource>(resource)) {
            const D3D12_RESOURCE_DESC rd = const_cast<Resource*>(r)->GetDesc();
            view = {r->id(), 0, 0, rd.DepthOrArraySize};
            if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE1D) {
                view = line_target_view(r->id(), rd, desc->Texture1D.MipSlice, 0, 1);
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE1DARRAY) {
                view = line_target_view(r->id(), rd, desc->Texture1DArray.MipSlice,
                                        desc->Texture1DArray.FirstArraySlice, desc->Texture1DArray.ArraySize);
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2D) {
                view = {r->id(), desc->Texture2D.MipSlice, 0, 1};
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DMS) {
                view = {r->id(), 0, 0, 1};
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DARRAY) {
                view = {r->id(), desc->Texture2DArray.MipSlice, desc->Texture2DArray.FirstArraySlice,
                        view_slices(rd, desc->Texture2DArray.FirstArraySlice, desc->Texture2DArray.ArraySize)};
            } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY) {
                // Multisample textures have one mip, so only the slice range is chosen.
                view = {r->id(), 0, desc->Texture2DMSArray.FirstArraySlice,
                        view_slices(rd, desc->Texture2DMSArray.FirstArraySlice, desc->Texture2DMSArray.ArraySize)};
            } else if (desc) {
                log_once("depth-stencil view dimension not supported:", desc->ViewDimension);
                view = {};
            }
            if (r->desc().Format == DXGI_FORMAT_A8_UNORM || (desc && desc->Format == DXGI_FORMAT_A8_UNORM)) view = {};
        } else if (resource) {
            stub("ID3D12Device::CreateDepthStencilView(resource from another device)");
        }
        std::memcpy(reinterpret_cast<void*>(destination.ptr), &view, sizeof(view));
    }

    // A descriptor is its slot's bytes (a TargetView in RTV and DSV heaps, otherwise what the shader loads), so a
    // copy is a byte copy. D3D12 walks the destination and source ranges together, one descriptor at a time; a
    // null size array means every range holds one descriptor. Whichever side runs out first ends the copy.
    void STDMETHODCALLTYPE CopyDescriptors(UINT destination_ranges, const D3D12_CPU_DESCRIPTOR_HANDLE* destinations,
                                           const UINT* destination_sizes, UINT source_ranges,
                                           const D3D12_CPU_DESCRIPTOR_HANDLE* sources, const UINT* source_sizes,
                                           D3D12_DESCRIPTOR_HEAP_TYPE) override {
        if (!destinations || !sources) return;
        UINT d = 0, s = 0, d_at = 0, s_at = 0;  // the range on each side, and the position in it
        while (d < destination_ranges && s < source_ranges) {
            if (d_at >= (destination_sizes ? destination_sizes[d] : 1) || !destinations[d].ptr) {
                ++d;
                d_at = 0;
            } else if (s_at >= (source_sizes ? source_sizes[s] : 1) || !sources[s].ptr) {
                ++s;
                s_at = 0;
            } else {
                const std::uintptr_t to = destinations[d].ptr + std::size_t(d_at++) * kDescriptorSize;
                std::memmove(reinterpret_cast<std::uint8_t*>(to),
                             reinterpret_cast<const std::uint8_t*>(sources[s].ptr) + std::size_t(s_at++) * kDescriptorSize,
                             kDescriptorSize);
                mirror_placed(to, kDescriptorSize);
            }
        }
    }

    void STDMETHODCALLTYPE CopyDescriptorsSimple(UINT count, D3D12_CPU_DESCRIPTOR_HANDLE destination,
                                                 D3D12_CPU_DESCRIPTOR_HANDLE source,
                                                 D3D12_DESCRIPTOR_HEAP_TYPE) override {
        if (!destination.ptr || !source.ptr) return;
        std::memmove(reinterpret_cast<void*>(destination.ptr), reinterpret_cast<const void*>(source.ptr),
                     std::size_t(count) * kDescriptorSize);
        mirror_placed(destination.ptr, std::size_t(count) * kDescriptorSize);
    }

    // A constant-buffer view is a 16-byte GFX10 raw buffer V# in the first half of the slot (zeros in the rest).
    // A null description, zero address, or zero size leaves the whole slot zeroed (null V#: reads return 0).
    void STDMETHODCALLTYPE CreateConstantBufferView(const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc,
                                                    D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateConstantBufferView");
        const PlacedWrite mirror{destination.ptr, kDescriptorSize};
        if (!destination.ptr) return;
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        if (!desc || !desc->BufferLocation || !desc->SizeInBytes) return;
        bootytrap::gfx10::Buffer buffer{};
        buffer.address = desc->BufferLocation;
        // A constant buffer is an array of float4 rows, and console shaders index it by row: the retail Scaleform
        // batch shaders (VBatchVertexCxformEAlpha) load rows with buffer_load_dwordx4 idxen, so the V# strides 16
        // bytes per index. With stride 0 every index read row 0 and the UI collapsed to a point. NUM_RECORDS stays in
        // bytes with OOB_SELECT raw: the bound is offset + index * stride + read size <= SizeInBytes for indexed,
        // offset and scalar loads alike.
        buffer.stride = 16;
        buffer.num_records = desc->SizeInBytes;
        buffer.format = bootytrap::gfx10::format_from_vulkan(VK_FORMAT_R32_UINT);
        buffer.oob_select = bootytrap::gfx10::OobSelect::raw;
        const bootytrap::gfx10::BufferWords words = bootytrap::gfx10::encode(buffer);
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
    }

    // A shader-resource view of a texture is a T# in the slot (docs section 3.4): the shader loads those eight
    // dwords through its descriptor table and finds the image by them. A buffer SRV writes a 16-byte GFX10 V# in the
    // first half of the slot (raw, structured, or typed). A slot left as zeros is a null descriptor.
    void STDMETHODCALLTYPE CreateShaderResourceView(ID3D12Resource* resource,
                                                    const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                                                    D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateShaderResourceView");
        view_census("SRV", resource, desc);
        const PlacedWrite mirror{destination.ptr, kDescriptorSize};
        using bootytrap::gfx10::ImageType;
        if (!destination.ptr) return;
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        const Resource* r = Resource::from<Resource>(resource);
        if (!r) {
            if (resource) stub("ID3D12Device::CreateShaderResourceView(resource from another device)");
            return;
        }
        if (r->desc().Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) {
            log_once("shader-resource view denied by resource flags; format", int(r->desc().Format));
            return;
        }
        if (!r->image()) {
            if (!desc) {
                log_once("buffer SRV requires a description; width", int(r->desc().Width));
                return;
            }
            if (desc->ViewDimension != D3D12_SRV_DIMENSION_BUFFER) {
                log_once("shader-resource view dimension not supported for buffer:", desc->ViewDimension);
                return;
            }
            const UINT64 base_va = const_cast<Resource*>(r)->GetGPUVirtualAddress();
            const UINT64 width = r->desc().Width;
            if (!base_va || !desc->Buffer.NumElements || (desc->Buffer.Flags & ~D3D12_BUFFER_SRV_FLAG_RAW)) return;
            bootytrap::gfx10::Buffer buffer{};
            if (desc->Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) {
                if (desc->Format != DXGI_FORMAT_R32_TYPELESS || desc->Buffer.StructureByteStride != 0) return;
                if (desc->Buffer.FirstElement > width / 4) return;
                const UINT64 byte_off = desc->Buffer.FirstElement * 4;
                const UINT64 byte_size = UINT64(desc->Buffer.NumElements) * 4;
                if (byte_size > width - byte_off || byte_size > UINT32_MAX) return;
                buffer.address = base_va + byte_off;
                buffer.stride = 0;
                buffer.num_records = std::uint32_t(byte_size);
                buffer.format = bootytrap::gfx10::format_from_vulkan(VK_FORMAT_R32_UINT);
                buffer.oob_select = bootytrap::gfx10::OobSelect::raw;
            } else if (desc->Buffer.StructureByteStride != 0) {
                if (desc->Format != DXGI_FORMAT_UNKNOWN || desc->Buffer.StructureByteStride > 16383) return;
                const UINT64 stride = desc->Buffer.StructureByteStride;
                if (desc->Buffer.FirstElement > width / stride) return;
                const UINT64 byte_off = desc->Buffer.FirstElement * stride;
                const UINT64 byte_size = UINT64(desc->Buffer.NumElements) * stride;
                if (byte_size > width - byte_off) return;
                buffer.address = base_va + byte_off;
                buffer.stride = std::uint32_t(stride);
                buffer.num_records = desc->Buffer.NumElements;
                buffer.format = bootytrap::gfx10::format_from_vulkan(VK_FORMAT_R32_UINT);
                buffer.oob_select = bootytrap::gfx10::OobSelect::structured;
            } else {
                const Format fmt = vulkan_format(desc->Format, false);
                if (fmt.format == VK_FORMAT_UNDEFINED || fmt.typeless || !(fmt.aspects & VK_IMAGE_ASPECT_COLOR_BIT)) {
                    log_once("buffer SRV format not supported:", int(desc->Format));
                    return;
                }
                const VkFormat named = fmt.rgb96 ? rgb96_named_format(fmt.format) : fmt.format;
                const std::uint32_t code = bootytrap::gfx10::format_from_vulkan(named);
                const bootytrap::BlockFormat bf = footprint_block(fmt, VK_IMAGE_ASPECT_COLOR_BIT);
                if (!code || bf.block != 1 || !bf.bytes || bf.bytes > 16383) {
                    log_once("buffer SRV format not supported:", int(desc->Format));
                    return;
                }
                const UINT64 stride = bf.bytes;
                if (desc->Buffer.FirstElement > width / stride) return;
                const UINT64 byte_off = desc->Buffer.FirstElement * stride;
                const UINT64 byte_size = UINT64(desc->Buffer.NumElements) * stride;
                if (byte_size > width - byte_off) return;
                buffer.address = base_va + byte_off;
                buffer.stride = std::uint32_t(stride);
                buffer.num_records = desc->Buffer.NumElements;
                buffer.format = code;
                const bootytrap::gfx10::Swizzle channels = bootytrap::gfx10::format_swizzle(named);
                for (unsigned i = 0; i < 4; ++i) {
                    const UINT from = D3D12_DECODE_SHADER_4_COMPONENT_MAPPING(i, desc->Shader4ComponentMapping);
                    buffer.swizzle[i] = from < 4 ? channels[from]
                                        : from == D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0
                                            ? bootytrap::gfx10::select_zero
                                            : bootytrap::gfx10::select_one;
                }
                buffer.oob_select = bootytrap::gfx10::OobSelect::structured;
            }
            const bootytrap::gfx10::BufferWords words = bootytrap::gfx10::encode(buffer);
            std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
            return;
        }
        TextureView view{};
        if (!desc) {
            const bool array = r->desc().DepthOrArraySize > 1;
            if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && !array) {
                view.type = ImageType::image_1d;
                view.layer_count = 1;
            } else if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
                view.type = ImageType::image_3d;
            else if (r->desc().SampleDesc.Count > 1)
                view.type = array ? ImageType::image_2d_msaa_array : ImageType::image_2d_msaa;
            else if (array)
                view.type = ImageType::image_2d_array;
        } else {
            view.format = desc->Format;
            view.mapping = desc->Shader4ComponentMapping;
            switch (desc->ViewDimension) {
            case D3D12_SRV_DIMENSION_TEXTURE1D:
                view.type = ImageType::image_1d;
                view.first_mip = desc->Texture1D.MostDetailedMip;
                view.mip_count = desc->Texture1D.MipLevels;
                view.layer_count = 1;
                view.min_lod = desc->Texture1D.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE3D:
                view.type = bootytrap::gfx10::ImageType::image_3d;
                view.first_mip = desc->Texture3D.MostDetailedMip;
                view.mip_count = desc->Texture3D.MipLevels;
                view.min_lod = desc->Texture3D.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2DMS:
                view.type = ImageType::image_2d_msaa;
                view.layer_count = 1;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY:
                view.type = ImageType::image_2d_msaa_array;
                view.first_layer = desc->Texture2DMSArray.FirstArraySlice;
                view.layer_count = desc->Texture2DMSArray.ArraySize;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2D:
                view.first_mip = desc->Texture2D.MostDetailedMip;
                view.mip_count = desc->Texture2D.MipLevels;
                view.layer_count = 1;
                view.plane = desc->Texture2D.PlaneSlice;
                view.min_lod = desc->Texture2D.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
                view.type = ImageType::image_2d_array;
                view.first_mip = desc->Texture2DArray.MostDetailedMip;
                view.mip_count = desc->Texture2DArray.MipLevels;
                view.first_layer = desc->Texture2DArray.FirstArraySlice;
                view.layer_count = desc->Texture2DArray.ArraySize;
                view.plane = desc->Texture2DArray.PlaneSlice;
                view.min_lod = desc->Texture2DArray.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURECUBE:
                view.type = ImageType::cube;
                view.first_mip = desc->TextureCube.MostDetailedMip;
                view.mip_count = desc->TextureCube.MipLevels;
                view.layer_count = 6;
                view.min_lod = desc->TextureCube.ResourceMinLODClamp;
                break;
            case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY:
                view.type = ImageType::cube;
                view.first_mip = desc->TextureCubeArray.MostDetailedMip;
                view.mip_count = desc->TextureCubeArray.MipLevels;
                view.first_layer = desc->TextureCubeArray.First2DArrayFace;
                view.layer_count = desc->TextureCubeArray.NumCubes < ~0u / 6 ? desc->TextureCubeArray.NumCubes * 6 : ~0u;
                view.min_lod = desc->TextureCubeArray.ResourceMinLODClamp;
                break;
            default:
                log_once("shader-resource view dimension not supported:", desc->ViewDimension);
                return;
            }
        }
        write_image_descriptor(*r, view, destination, false);
    }

    // An unordered-access view of a buffer is a V# in the slot (docs section 3.4): the shader loads those four dwords
    // through its descriptor table and reaches the bytes by the console VA in them. A structured view (format
    // UNKNOWN and a stride) is `stride` and a record count, a raw one (R32_TYPELESS with the RAW flag) is a byte count,
    // a typed one (any other format) is the format's GFX10_FORMAT code with the element size as the stride and an
    // element count: the V# a buffer_load_format / buffer_store_format / buffer_atomic reads (OOB_SELECT 1, so the
    // index is checked against NUM_RECORDS, docs/buffer_bounds.md). A slot left as zeros is a null descriptor.
    // A UAV counter (docs section 3.4, "UAV counters") is a second, raw V# of 4 bytes in the slot's upper 16 bytes: the
    // counter resource's address plus CounterOffsetInBytes. Append and consume are atomics a shader does on it.
    void write_buffer_uav(ID3D12Resource* resource, ID3D12Resource* counter, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                          D3D12_CPU_DESCRIPTOR_HANDLE destination) {
        namespace g = bootytrap::gfx10;
        const D3D12_RESOURCE_DESC& rd = Resource::from<Resource>(resource)->desc();
        if (!(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
            log_once("unordered-access view of a buffer created without ALLOW_UNORDERED_ACCESS; flags", int(rd.Flags));
            return;
        }
        if (!desc || desc->ViewDimension != D3D12_UAV_DIMENSION_BUFFER) {
            log_once("unordered-access view of a buffer needs a buffer view description; dimension",
                     desc ? int(desc->ViewDimension) : -1);
            return;
        }
        const D3D12_BUFFER_UAV& view = desc->Buffer;
        const bool structured = desc->Format == DXGI_FORMAT_UNKNOWN;
        const bool raw = desc->Format == DXGI_FORMAT_R32_TYPELESS && (view.Flags & D3D12_BUFFER_UAV_FLAG_RAW);
        const bool typed = !structured && !raw;
        std::uint32_t format_code = 0, element_bytes = 0;
        g::Swizzle channels = g::identity_swizzle;
        if (typed) {
            // D3D12: a typed view has no RAW flag; its format is one of the typed-UAV formats the layer can name.
            const Format mapped = vulkan_format(desc->Format, false);
            const auto* layout = mapped.format != VK_FORMAT_UNDEFINED && !mapped.typeless && !mapped.rgb96 &&
                                         !(view.Flags & D3D12_BUFFER_UAV_FLAG_RAW)
                                     ? bootytrap::uav_clear::layout(mapped.format)
                                     : nullptr;
            format_code = layout ? g::format_from_vulkan(mapped.format) : 0;
            if (!format_code || format_code >= 128) {  // the V#'s FORMAT is 7 bits
                log_once("typed buffer unordered-access view format not supported; format", int(desc->Format));
                return;
            }
            element_bytes = layout->bytes;
            channels = g::format_swizzle(mapped.format);
        }
        const UINT64 unit = structured ? view.StructureByteStride : typed ? element_bytes : 4;
        if (!unit || unit > 0x3fff || view.FirstElement > rd.Width / unit ||
            (UINT64(view.FirstElement) + view.NumElements) > rd.Width / unit ||
            UINT64(view.NumElements) * (structured || typed ? 1 : 4) > ~0u) {
            log_once("unordered-access view of a buffer outside the resource or with a bad stride; elements",
                     int(view.NumElements));
            return;
        }
        // D3D12: a counter belongs to a structured view and sits in a buffer that allows unordered access, 4096-byte
        // aligned with room for its 4 bytes; with no counter resource the offset is 0.
        if (counter || view.CounterOffsetInBytes) {
            const Resource* c = counter ? Resource::from<Resource>(counter) : nullptr;
            const bool valid = c && !c->image() && structured &&
                               (c->desc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
                               !(view.CounterOffsetInBytes % D3D12_UAV_COUNTER_PLACEMENT_ALIGNMENT) &&
                               UINT64(view.CounterOffsetInBytes) + 4 <= c->desc().Width;
            if (!valid) {
                log_once("unordered-access view counter refused (a structured view, a buffer that allows unordered "
                         "access, a 4096-aligned offset inside it); offset",
                         int(view.CounterOffsetInBytes));
                return;
            }
        }
        const UINT64 va = resource->GetGPUVirtualAddress();
        const UINT64 counter_va = counter ? counter->GetGPUVirtualAddress() : 0;
        if (!va || (counter && !counter_va)) return;
        g::Buffer buffer{};
        buffer.address = va + view.FirstElement * unit;
        buffer.stride = structured || typed ? std::uint32_t(unit) : 0;
        buffer.num_records = std::uint32_t(structured || typed ? view.NumElements : UINT64(view.NumElements) * 4);
        buffer.format = format_code;
        buffer.swizzle = channels;
        buffer.oob_select = typed ? g::OobSelect::structured
                                  : structured ? g::OobSelect::structured_with_offset : g::OobSelect::raw;
        const g::BufferWords words = g::encode(buffer);
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
        if (counter) {
            g::Buffer counter_buffer{};
            counter_buffer.address = counter_va + view.CounterOffsetInBytes;
            counter_buffer.num_records = 4;
            counter_buffer.oob_select = g::OobSelect::raw;
            const g::BufferWords counter_words = g::encode(counter_buffer);
            std::memcpy(reinterpret_cast<char*>(destination.ptr) + sizeof(words), counter_words.data(),
                        sizeof(counter_words));
        }
    }

    // A UAV of one plane of a depth texture, as a view of that plane's colour twin (Resource::twin): the console
    // decompresses depth for compute, no GPU here stores to a depth format. The title's barriers copy between the
    // two (sync_depth_twins in the xs layer).
    void depth_plane_uav(const Resource& r, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                         D3D12_CPU_DESCRIPTOR_HANDLE destination) {
        const D3D12_RESOURCE_DESC& rd = r.desc();
        UINT plane = 0;
        if (desc && desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D) plane = desc->Texture2D.PlaneSlice;
        if (desc && desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY) plane = desc->Texture2DArray.PlaneSlice;
        if (desc && (desc->Format == DXGI_FORMAT_R8_UINT || desc->Format == DXGI_FORMAT_X24_TYPELESS_G8_UINT ||
                     desc->Format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT || desc->Format == kXboxX16G8))
            plane = 1;
        const VkImageAspectFlags aspect = plane ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
        const bool array = rd.DepthOrArraySize > 1;
        const bool dimension_ok = !desc ? rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D :
            desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D || desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
        if (plane > 1 || !(r.aspects() & aspect) || rd.SampleDesc.Count != 1 || !dimension_ok) {
            log_once("depth texture UAV with no colour twin; resource format", int(rd.Format));
            return;
        }
        ID3D12Resource* twin = r.twin(plane);
        if (!twin) {
            static std::mutex creating;
            std::lock_guard lock(creating);
            twin = r.twin(plane);
            if (!twin) {
                D3D12_RESOURCE_DESC t = rd;
                // The twin has the plane's own bits: a 32-bit twin of the console's D16S8 (stored D16_UNORM_S8_UINT)
                // put float bits into 16-bit depth, and the tiled lighting's EQUAL test missed whole tiles (sp354)
                const bool d16 = r.format() == VK_FORMAT_D16_UNORM || r.format() == VK_FORMAT_D16_UNORM_S8_UINT;
                t.Format = plane ? DXGI_FORMAT_R8_UINT : d16 ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R32_FLOAT;
                t.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                t.Alignment = 0;
                t.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
                D3D12_HEAP_PROPERTIES heap{};
                heap.Type = D3D12_HEAP_TYPE_DEFAULT;
                creating_depth_twin = true;
                const HRESULT hr = CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &t,
                                                           D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                           __uuidof(ID3D12Resource), reinterpret_cast<void**>(&twin));
                creating_depth_twin = false;
                if (FAILED(hr) || !twin) {
                    log_once("depth twin creation failed; HRESULT", int(hr));
                    return;
                }
                r.set_twin(plane, twin);
                BT_INFO("d3d12", "depth twin: %llux%u x%u, %u mips, DXGI format %d plane %u -> twin format %d\n",
                        (unsigned long long)rd.Width, rd.Height, unsigned(rd.DepthOrArraySize), unsigned(rd.MipLevels),
                        int(rd.Format), plane, int(t.Format));
            }
        }
        D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
        if (desc) {
            view = *desc;
        } else {
            view.ViewDimension = array ? D3D12_UAV_DIMENSION_TEXTURE2DARRAY : D3D12_UAV_DIMENSION_TEXTURE2D;
            if (array) view.Texture2DArray.ArraySize = rd.DepthOrArraySize;
        }
        view.Format = twin->GetDesc().Format;
        if (view.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D) view.Texture2D.PlaneSlice = 0;
        else view.Texture2DArray.PlaneSlice = 0;
        CreateUnorderedAccessView(twin, nullptr, &view, destination);
    }

    // An unordered-access view of a texture is a T# too, of one mip; set 0 also holds it as a storage image.
    void STDMETHODCALLTYPE CreateUnorderedAccessView(ID3D12Resource* resource, ID3D12Resource* counter,
                                                     const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                                                     D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateUnorderedAccessView");
        view_census("UAV", resource, desc);
        const PlacedWrite mirror{destination.ptr, kDescriptorSize};
        if (!destination.ptr) return;
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        const Resource* r = Resource::from<Resource>(resource);
        if (!r) {
            if (resource) stub("ID3D12Device::CreateUnorderedAccessView(resource from another device)");
            return;
        }
        if (!r->image()) return write_buffer_uav(resource, counter, desc, destination);
        if (counter) {
            log_once("unordered-access view of a texture with a counter resource; dimension", int(r->desc().Dimension));
            return;
        }
        if (!(r->desc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
            // The console writes depth and stencil planes from compute; here the view writes the plane's colour twin
            if (r->desc().Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
                return depth_plane_uav(*r, desc, destination);
            log_once("unordered-access view of a texture created without ALLOW_UNORDERED_ACCESS; flags",
                     int(r->desc().Flags));
            return;
        }
        TextureView view{};
        view.mip_count = 1;
        if (!desc) {
            const bool array = r->desc().DepthOrArraySize > 1;
            if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
                view.type = bootytrap::gfx10::ImageType::image_3d;
            else if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && !array) {
                view.type = bootytrap::gfx10::ImageType::image_1d;
                view.layer_count = 1;
            } else if (array)
                view.type = bootytrap::gfx10::ImageType::image_2d_array;
        } else {
            view.format = desc->Format;
            switch (desc->ViewDimension) {
            case D3D12_UAV_DIMENSION_TEXTURE1D:
                view.type = bootytrap::gfx10::ImageType::image_1d;
                view.first_mip = desc->Texture1D.MipSlice;
                view.layer_count = 1;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE2D:
                view.first_mip = desc->Texture2D.MipSlice;
                view.layer_count = 1;
                view.plane = desc->Texture2D.PlaneSlice;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
                view.type = bootytrap::gfx10::ImageType::image_2d_array;
                view.first_mip = desc->Texture2DArray.MipSlice;
                view.first_layer = desc->Texture2DArray.FirstArraySlice;
                view.layer_count = desc->Texture2DArray.ArraySize;
                view.plane = desc->Texture2DArray.PlaneSlice;
                break;
            case D3D12_UAV_DIMENSION_TEXTURE3D: {
                // A Vulkan 3D storage view holds every W slice of its mip: a view of only some of them is refused
                const D3D12_TEX3D_UAV& volume = desc->Texture3D;
                const UINT depth = std::max<UINT>(1, r->desc().DepthOrArraySize >> volume.MipSlice);
                if (volume.FirstWSlice != 0 || (volume.WSize != UINT(-1) && volume.WSize != depth)) {
                    log_once("unordered-access view of some W slices of a volume; first slice",
                             int(volume.FirstWSlice));
                    return;
                }
                view.type = bootytrap::gfx10::ImageType::image_3d;
                view.first_mip = volume.MipSlice;
                break;
            }
            default:
                log_once("unordered-access view dimension not supported:", desc->ViewDimension);
                return;
            }
        }
        // B8G8R8X8 has no typed UAV, so no format of its family gives an unordered-access view.
        if (alpha_unused(r->desc().Format) || alpha_unused(view.format)) {
            log_once("unordered-access view of a B8G8R8X8 format; format", int(view.format));
            return;
        }
        write_image_descriptor(*r, view, destination, true);
        state_.context->note_shader_image(r->id());
    }

    // A sampler is an S# in the first 16 bytes of the slot; the shader finds the sampler by those four dwords.
    void STDMETHODCALLTYPE CreateSampler(const D3D12_SAMPLER_DESC* desc,
                                         D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device::CreateSampler");
        const PlacedWrite mirror{destination.ptr, kDescriptorSize};
        if (!destination.ptr) return;
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        if (!desc) return;
        const bootytrap::gfx10::SamplerWords words = bootytrap::gfx10::encode(sampler_descriptor(*desc, &state_));
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
        state_.bind_sampler(words);
    }

    // CreateSampler with a UINT border colour and non-normalized coordinates (D3D-28). A description the PC runtime
    // refuses leaves the slot as it was, as the runtime itself does (without the debug layer) on an RTX 4090 and
    // on WARP: docs/d3d12_vulkan.md section 3.2.
    void STDMETHODCALLTYPE CreateSampler2(const D3D12_SAMPLER_DESC2* desc,
                                          D3D12_CPU_DESCRIPTOR_HANDLE destination) override {
        d3d12_trace::record("ID3D12Device11::CreateSampler2");
        const PlacedWrite mirror{destination.ptr, kDescriptorSize};
        if (!destination.ptr || !desc) return;
        const char* refusal = sampler2_refusal(*desc);
        if (refusal) {
            log_once(refusal, desc->Flags);
            return;
        }
        const bootytrap::gfx10::SamplerWords words = sampler2_words(*desc);
        std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
        state_.bind_sampler(words);
    }

    // The S# of a D3D12_SAMPLER_DESC2 that sampler2_refusal accepts.
    bootytrap::gfx10::SamplerWords sampler2_words(const D3D12_SAMPLER_DESC2& desc) {
        const bool uint_border = desc.Flags & D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR;
        D3D12_SAMPLER_DESC base{desc.Filter,     desc.AddressU,      desc.AddressV,       desc.AddressW,
                                desc.MipLODBias, desc.MaxAnisotropy, desc.ComparisonFunc, {},
                                desc.MinLOD,     desc.MaxLOD};
        if (!uint_border) std::memcpy(base.BorderColor, desc.FloatBorderColor, sizeof(base.BorderColor));
        bootytrap::gfx10::Sampler sampler = sampler_descriptor(base, uint_border ? nullptr : &state_);
        if (uint_border) {
            // The S#'s border types are the float ones', plus the layer's integer mark (kIntegerBorderPtr), which
            // gives the integer border its own key and VK_BORDER_COLOR_INT_* in Vulkan.
            namespace g = bootytrap::gfx10;
            const UINT* c = desc.UintBorderColor;
            const bool black = c[0] == 0 && c[1] == 0 && c[2] == 0;
            if (black && c[3] == 0) {
                sampler.border_color = g::BorderColor::transparent_black;
            } else if (black && c[3] == 1) {
                sampler.border_color = g::BorderColor::opaque_black;
            } else if (c[0] == 1 && c[1] == 1 && c[2] == 1 && c[3] == 1) {
                sampler.border_color = g::BorderColor::opaque_white;
            } else {
                sampler.border_color = g::BorderColor::table;
                sampler.border_color_index = state_.register_border_color(true, c);
            }
            sampler.integer_border = true;
        }
        sampler.unnormalized = desc.Flags & D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES;
        return bootytrap::gfx10::encode(sampler);
    }

    // A root signature's static samplers take no root argument: a shader that uses one holds its S# by value
    // (docs/d3d12_vulkan.md section 3.5). So each gets a sampler in set 0 and a key in the hash table here, as
    // CreateSampler gives a heap slot's S#; without them the shader's lookup misses and it samples through the
    // fallback sampler. A static sampler is a D3D12_SAMPLER_DESC2 whose border colour is one of five named ones
    // (D3D12_STATIC_BORDER_COLOR; the two UINT ones can be in a blob of any version, the flags only in 1.2).
    void register_static_samplers(const rt::rootsig::RootSignature& signature) {
        for (const rt::rootsig::StaticSampler& s : signature.static_samplers) {
            D3D12_SAMPLER_DESC2 desc{};
            desc.Filter = D3D12_FILTER(s.filter);
            desc.AddressU = D3D12_TEXTURE_ADDRESS_MODE(s.address_u);
            desc.AddressV = D3D12_TEXTURE_ADDRESS_MODE(s.address_v);
            desc.AddressW = D3D12_TEXTURE_ADDRESS_MODE(s.address_w);
            desc.MipLODBias = s.mip_lod_bias;
            desc.MaxAnisotropy = s.max_anisotropy;
            desc.ComparisonFunc = D3D12_COMPARISON_FUNC(s.comparison_func);
            desc.MinLOD = s.min_lod;
            desc.MaxLOD = s.max_lod;
            desc.Flags = D3D12_SAMPLER_FLAGS(s.flags);
            const bool white = s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE ||
                               s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT;
            if (s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT ||
                s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT) {
                desc.Flags |= D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR;
                desc.UintBorderColor[0] = desc.UintBorderColor[1] = desc.UintBorderColor[2] = white ? 1u : 0u;
                desc.UintBorderColor[3] = 1;
            } else if (s.border_color > D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT ||
                       (desc.Flags & D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR)) {
                // A value past the enum, or the UINT flag with a float border: not a sampler D3D12 defines.
                log_once("static sampler not registered: border colour and flags do not go together; border colour",
                         int(s.border_color));
                continue;
            } else {
                desc.FloatBorderColor[0] = desc.FloatBorderColor[1] = desc.FloatBorderColor[2] = white ? 1.0f : 0.0f;
                desc.FloatBorderColor[3] =
                    s.border_color == D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK ? 0.0f : 1.0f;
            }
            if (sampler2_refusal(desc)) {
                log_once("static sampler not registered: a sampler CreateSampler2 refuses; flags", int(desc.Flags));
                continue;
            }
            if (!state_.bind_sampler(sampler2_words(desc)))
                log_once("static sampler not registered: no room in the bindless set; register",
                         int(s.shader_register));
        }
    }

    // Why the PC runtime refuses a D3D12_SAMPLER_DESC2, or null. The non-normalized rules are its debug layer's
    // messages, which match Vulkan's for unnormalizedCoordinates; AddressW is free in both.
    static const char* sampler2_refusal(const D3D12_SAMPLER_DESC2& desc) {
        if (desc.Flags & ~UINT(D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR | D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES))
            return "CreateSampler2 refused: unknown sampler flags; flags";
        if (!(desc.Flags & D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES)) return nullptr;
        if (D3D12_DECODE_MIN_FILTER(desc.Filter) != D3D12_DECODE_MAG_FILTER(desc.Filter) ||
            D3D12_DECODE_MIP_FILTER(desc.Filter) != D3D12_FILTER_TYPE_POINT ||
            D3D12_DECODE_IS_ANISOTROPIC_FILTER(desc.Filter) ||
            D3D12_DECODE_FILTER_REDUCTION(desc.Filter) == D3D12_FILTER_REDUCTION_TYPE_COMPARISON)
            return "CreateSampler2 refused: non-normalized sampler filter; flags";
        const auto clamps = [](D3D12_TEXTURE_ADDRESS_MODE m) {
            return m == D3D12_TEXTURE_ADDRESS_MODE_CLAMP || m == D3D12_TEXTURE_ADDRESS_MODE_BORDER;
        };
        if (!clamps(desc.AddressU) || !clamps(desc.AddressV))
            return "CreateSampler2 refused: non-normalized sampler address mode; flags";
        if (desc.MinLOD != 0 || desc.MaxLOD != 0 || desc.MipLODBias != 0)
            return "CreateSampler2 refused: non-normalized sampler LOD; flags";
        return nullptr;
    }

    HRESULT STDMETHODCALLTYPE CreateCommittedResource(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                      const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                      const D3D12_CLEAR_VALUE* clear, REFIID riid,
                                                      void** out) override {
        return create_committed_validated("ID3D12Device::CreateCommittedResource", heap, heap_flags, desc, state, clear,
                                          0, nullptr, riid, out);
    }

    // Reserved buffers use sparse binding where available. Textures and fallback buffers are fully backed.
    // The description rules are D3D12's: buffers are ROW_MAJOR, textures 64KB_UNDEFINED_SWIZZLE with a tile shape
    // (64KB_STANDARD_SWIZZLE needs StandardSwizzle64KBSupported, which CheckFeatureSupport reports as FALSE). The
    // Xbox tiled layout word 0x101 (slot 76, section 4.2) is accepted as 64KB_UNDEFINED_SWIZZLE; that the console
    // uses it for reserved resources too is an assumption.
    HRESULT STDMETHODCALLTYPE CreateReservedResource(const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                     const D3D12_CLEAR_VALUE* clear, REFIID riid,
                                                     void** out) override {
        return create_reserved("ID3D12Device::CreateReservedResource", desc, state, clear, 0, nullptr, riid, out);
    }

    // Device4. Protected sessions are not supported.
    HRESULT STDMETHODCALLTYPE CreateReservedResource1(const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                      const D3D12_CLEAR_VALUE* clear,
                                                      ID3D12ProtectedResourceSession* session, REFIID riid,
                                                      void** out) override {
        constexpr auto method = "ID3D12Device4::CreateReservedResource1";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (session) return d3d12_trace::result(method, refuse_protected_session("CreateReservedResource1"));
        return create_reserved(method, desc, state, clear, 0, nullptr, riid, out);
    }

    // Device10: an initial layout instead of a state (resources start in their first use's layout here anyway), and a
    // castable-format list forwarded to the backing texture.
    HRESULT STDMETHODCALLTYPE CreateReservedResource2(const D3D12_RESOURCE_DESC* desc, D3D12_BARRIER_LAYOUT layout,
                                                      const D3D12_CLEAR_VALUE* clear,
                                                      ID3D12ProtectedResourceSession* session,
                                                      UINT32 castable_formats, const DXGI_FORMAT* castable, REFIID riid,
                                                      void** out) override {
        constexpr auto method = "ID3D12Device10::CreateReservedResource2";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (session) return d3d12_trace::result(method, refuse_protected_session("CreateReservedResource2"));
        if (const char* why = barrier_layout_refusal(*desc, layout)) {
            log_once((std::string(method) + " refused (" + why + "), layout").c_str(), int(layout));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        return create_reserved(method, desc, D3D12_RESOURCE_STATE_COMMON, clear, castable_formats, castable, riid, out);
    }

    // Tiling of a reserved resource or a tiled (64KB_UNDEFINED_SWIZZLE) texture (src/resource_tiling.h). Anything
    // else, as on the PC runtime, has no tiles: every output is zero and no subresource tiling is written.
    void STDMETHODCALLTYPE GetResourceTiling(ID3D12Resource* resource, UINT* total, D3D12_PACKED_MIP_INFO* packed,
                                             D3D12_TILE_SHAPE* shape, UINT* count, UINT first,
                                             D3D12_SUBRESOURCE_TILING* tilings) override {
        bootytrap::ResourceTiling tiling;
        Resource* r = Resource::from<Resource>(resource);
        const bool ok = r && (r->reserved() || is_tiled_layout(r->GetDesc().Layout)) &&
                        resource_tiling(r->GetDesc(), tiling);
        if (total) *total = ok ? tiling.total_tiles : 0;
        if (packed)
            *packed = ok ? D3D12_PACKED_MIP_INFO{UINT8(tiling.standard_mips), UINT8(tiling.packed_mips),
                                                 tiling.packed_tiles, tiling.packed_start}
                         : D3D12_PACKED_MIP_INFO{};
        if (shape)
            *shape = ok ? D3D12_TILE_SHAPE{tiling.shape.width, tiling.shape.height, tiling.shape.depth}
                        : D3D12_TILE_SHAPE{};
        if (!count) return;
        const UINT available = ok && first < tiling.subresources.size() ? UINT(tiling.subresources.size() - first) : 0;
        const UINT n = tilings ? std::min(*count, available) : 0;
        for (UINT i = 0; i < n; ++i) {
            const bootytrap::SubresourceTiling& s = tiling.subresources[first + i];
            tilings[i] = {s.width, UINT16(s.height), UINT16(s.depth), s.start};
        }
        *count = n;
    }

    // The 1/2/3 variants (D3D-28) are the same calls with newer arguments, answered as the PC runtime answers them
    // (probed on an RTX 4090; docs/d3d12_vulkan.md section 3.2 has the table). The initial state or layout is not
    // used: new textures are tracked as UNDEFINED and moved on first use, and buffers have no layout.
    HRESULT STDMETHODCALLTYPE CreateCommittedResource1(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                       const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                       const D3D12_CLEAR_VALUE* clear,
                                                       ID3D12ProtectedResourceSession* session, REFIID riid,
                                                       void** out) override {
        if (out) *out = nullptr;
        if (session) return refuse_protected_session("CreateCommittedResource1");
        return CreateCommittedResource(heap, heap_flags, desc, state, clear, riid, out);
    }

    HRESULT STDMETHODCALLTYPE CreateCommittedResource2(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                       const D3D12_RESOURCE_DESC1* desc, D3D12_RESOURCE_STATES state,
                                                       const D3D12_CLEAR_VALUE* clear,
                                                       ID3D12ProtectedResourceSession* session, REFIID riid,
                                                       void** out) override {
        if (out) *out = nullptr;
        if (!desc) return E_INVALIDARG;
        if (session) return refuse_protected_session("CreateCommittedResource2");
        if (texture_mip_region(*desc)) return E_INVALIDARG;
        const D3D12_RESOURCE_DESC base = resource_desc(*desc);
        return CreateCommittedResource(heap, heap_flags, &base, state, clear, riid, out);
    }

    HRESULT STDMETHODCALLTYPE CreateCommittedResource3(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                                                       const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT layout,
                                                       const D3D12_CLEAR_VALUE* clear,
                                                       ID3D12ProtectedResourceSession* session, UINT32 castable_count,
                                                       const DXGI_FORMAT* castable, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device10::CreateCommittedResource3";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (session) return d3d12_trace::result(method, refuse_protected_session("CreateCommittedResource3"));
        if (texture_mip_region(*desc)) return d3d12_trace::result(method, E_INVALIDARG);
        // A count with a null array is no list (as on the PC runtime). The layer reports relaxed format casting, so
        // a real list is passed through; only buffers are refused.
        const D3D12_RESOURCE_DESC base = resource_desc(*desc);
        if (const char* why = barrier_layout_refusal(base, layout)) {
            log_once((std::string(method) + " refused (" + why + "), layout").c_str(), int(layout));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        // D3D12_BARRIER_LAYOUT has no acceleration-structure value; an AS buffer's state comes through the
        // legacy CreateCommittedResource path. Buffers here start COMMON, as before.
        return create_committed_validated(method, heap, heap_flags, &base, D3D12_RESOURCE_STATE_COMMON, clear,
                                          castable_count, castable, riid, out);
    }

    // Device9. The creator ID only groups queues for tools; one creator is as good as another here.
    HRESULT STDMETHODCALLTYPE CreateCommandQueue1(const D3D12_COMMAND_QUEUE_DESC* desc, REFIID, REFIID riid,
                                                  void** out) override {
        return CreateCommandQueue(desc, riid, out);
    }

    // Device8. A texture with a mip region gets the failure answer (every output all ones), as on the PC runtime;
    // a buffer's mip region is ignored.
    void STDMETHODCALLTYPE GetCopyableFootprints1(const D3D12_RESOURCE_DESC1* desc, UINT first, UINT count,
                                                  UINT64 base, D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows,
                                                  UINT64* row_sizes, UINT64* total) override {
        const D3D12_RESOURCE_DESC base_desc = desc ? resource_desc(*desc) : D3D12_RESOURCE_DESC{};
        const bool usable = desc && !texture_mip_region(*desc);
        GetCopyableFootprints(usable ? &base_desc : nullptr, first, count, base, layouts, rows, row_sizes, total);
    }

    // Heaps and placed resources (section 3.3). A heap reserves its size in the arena, so a buffer placed at a
    // 64 KiB-aligned offset is simply that offset into the arena, and its console VA is the heap's place plus it.
    // Existing-memory heaps and lifetime trackers. The host refuses a null address, a file mapping that is not a
    // handle and a null lifetime owner with E_INVALIDARG on WARP, NVIDIA and Intel (d3d12_existing_heap_test). Docs:
    // https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device3-openexistingheapfromaddress
    //
    // OpenExistingHeapFromAddress answers as the host runtime does on an RTX 4090 and WARP (d3d12_existing_heap_test
    // open_cases): the address must be the base of a VirtualAlloc allocation that is committed read-write over its
    // whole size; an address inside it, a partly committed or reserved-only allocation, a read-only one and an
    // uncached one are E_INVALIDARG. The heap is the allocation's size, 64 KiB aligned, CUSTOM / L0 with WRITE_BACK
    // (WRITE_COMBINE for a PAGE_WRITECOMBINE range), flags SHARED |
    // SHARED_CROSS_ADAPTER | ALLOW_SHADER_ATOMICS. Its backing is that memory itself, imported with
    // VK_EXT_external_memory_host, so the GPU sees the caller's writes. Without the extension, or when the range is
    // not aligned to minImportedHostPointerAlignment or no memory type takes it, the call stays E_NOTIMPL, and
    // CheckFeatureSupport(EXISTING_HEAPS) reports the extension's absence. The console title opens the 64 KiB
    // graphics region it has just committed with XMemVirtualAlloc this way, right after its first queue and fence.
    HRESULT STDMETHODCALLTYPE OpenExistingHeapFromAddress(const void* address, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device3::OpenExistingHeapFromAddress";
        if (out) *out = nullptr;
        if (!address || !out) return d3d12_trace::result(method, E_INVALIDARG);
        SIZE_T size = 0;
        DWORD protect = 0;
        if (!existing_allocation_size(address, size, protect)) return d3d12_trace::result(method, E_INVALIDARG);
        if (!state_.get_host_pointer_properties) {
            log_once("OpenExistingHeapFromAddress (no VK_EXT_external_memory_host; existing heaps are not supported)", 0);
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        const VkDeviceSize alignment = state_.info.host_pointer_alignment;
        if ((reinterpret_cast<std::uintptr_t>(address) | size) & (alignment - 1)) {
            log_once("OpenExistingHeapFromAddress: range not aligned to minImportedHostPointerAlignment; alignment",
                     int(alignment));
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        VkMemoryHostPointerPropertiesEXT host{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        if (state_.get_host_pointer_properties(state_.info.device,
                                               VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, address,
                                               &host) != VK_SUCCESS ||
            !host.memoryTypeBits) {
            log_once("OpenExistingHeapFromAddress: no memory type imports this host range", 0);
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        import.pHostPointer = const_cast<void*>(address);
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint32_t memory_type = 0;
        // Host-visible and coherent first, as the caller's pages are; then any type the driver offers.
        for (const VkMemoryPropertyFlags want :
             {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
              VkMemoryPropertyFlags(0)}) {
            for (std::uint32_t i = 0; i < state_.memory.memoryTypeCount && !memory; ++i) {
                if (!(host.memoryTypeBits & (1u << i)) ||
                    (state_.memory.memoryTypes[i].propertyFlags & want) != want)
                    continue;
                VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
                allocate.allocationSize = size;
                allocate.memoryTypeIndex = i;
                const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::host_import);
                if (state_.context->vk.vkAllocateMemory(state_.info.device, &allocate, nullptr, &memory) ==
                    VK_SUCCESS)
                    memory_type = i;
                else
                    memory = VK_NULL_HANDLE;
            }
            if (memory) break;
        }
        if (!memory) {
            log_once("OpenExistingHeapFromAddress: importing the host range failed; size in KiB", int(size / 1024));
            return d3d12_trace::result(method, E_OUTOFMEMORY);
        }
        bootytrap::write_tracker::exclude(address, std::size_t(size));  // the GPU now has these pages
        D3D12_HEAP_DESC desc{};
        desc.SizeInBytes = size;
        desc.Properties.Type = D3D12_HEAP_TYPE_CUSTOM;
        desc.Properties.CPUPageProperty = (protect & PAGE_WRITECOMBINE) ? D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE
                                                                        : D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        desc.Properties.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        desc.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        desc.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER |
                     D3D12_HEAP_FLAG_ALLOW_SHADER_ATOMICS;
        auto* heap = new Heap(state_, desc, memory, memory_type, address);
        heap->attach_device(identity());
        return d3d12_trace::result(method, hand_out(heap, riid, out));
    }

    // The size of the VirtualAlloc allocation `address` starts, and its protection, when the whole of it is committed
    // PAGE_READWRITE, or PAGE_READWRITE | PAGE_WRITECOMBINE: what the host runtime accepts (a write-combined range
    // opens as a WRITE_COMBINE heap). False for an address inside an allocation, a reserved or free page, another
    // protection (read-only, PAGE_NOCACHE), or two protections in one allocation.
    static bool existing_allocation_size(const void* address, SIZE_T& size, DWORD& protect) {
        MEMORY_BASIC_INFORMATION region{};
        if (!VirtualQuery(address, &region, sizeof(region)) || region.AllocationBase != address) return false;
        protect = region.Protect;
        if (protect != PAGE_READWRITE && protect != (PAGE_READWRITE | PAGE_WRITECOMBINE)) return false;
        size = 0;
        const char* at = static_cast<const char*>(address);
        while (VirtualQuery(at + size, &region, sizeof(region)) && region.AllocationBase == address) {
            if (region.State != MEM_COMMIT || region.Protect != protect) return false;
            size += region.RegionSize;
        }
        return size != 0;
    }

    // create_buffer_at_host_address (Xbox device slot 133). The heap the resource reports is CUSTOM / WRITE_BACK / L0,
    // what OpenExistingHeapFromAddress gives the same pages, since the CPU keeps writing them.
    HRESULT create_at_host_address(void* address, const D3D12_RESOURCE_DESC& desc, REFIID riid, void** out) {
        constexpr auto method = "Xbox CreatePlacedResourceX (device slot 133)";
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
            // A texture cannot take the title's pages as its memory: the title writes them in its own layout (through
            // xg_xs, linear here) and an image's memory is in the driver's. It is a texture of the same description,
            // filled from `address` by the caller.
            // One the GPU only reads is CPU-writable, so device slot 133's caller can fill it from the title's bytes
            // (refresh_title_textures in d3d12_xs_device.cpp); one the GPU writes stays in DEFAULT.
            constexpr auto gpu_written = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                         D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
            if (!(desc.Flags & gpu_written)) {
                heap.Type = D3D12_HEAP_TYPE_CUSTOM;
                heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
                heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
            }
            // A GPU-written texture on slab pages shares them (bind_shared_target); BOOTYTRAP_SHARED_TARGETS=0: own
            // memory, as before (h34: 1,175 targets shared, the layer's textures 5.2 -> 2.3 GB, picture correct)
            static const bool shared_targets = [] {
                const char* v = std::getenv("BOOTYTRAP_SHARED_TARGETS");
                return !(v && *v == '0');
            }();
            const auto va = reinterpret_cast<std::uint64_t>(address);
            if (shared_targets && (desc.Flags & gpu_written) && rt::d3d12_xs::title_slab_backed(va, 0x10000))
                t_shared_target_va = va;
            t_placed_at_title = true;
            const HRESULT made = create_committed(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, 0,
                                                  nullptr, riid, out);
            t_placed_at_title = false;
            // DEBUG (BOOTYTRAP_LOG_TITLE_TARGETS=1): each GPU-written texture placed at title memory, and whether it is
            // a shared target (on slab pages, no first-use zero fill), to tie a probe's T# address to its creation
            static const bool log_targets = [] {
                const char* v = std::getenv("BOOTYTRAP_LOG_TITLE_TARGETS");
                return v && *v == '1';
            }();
            if (log_targets && (desc.Flags & gpu_written)) {
                const Resource* made_r =
                    SUCCEEDED(made) && out && *out ? Resource::from<Resource>(static_cast<ID3D12Resource*>(*out)) : nullptr;
                BT_INFO("title targets", "0x%llx %llux%u x%u mips %u format %d flags 0x%x, image 0x%llx: %s%s\n",
                        (unsigned long long)va, (unsigned long long)desc.Width, desc.Height, desc.DepthOrArraySize,
                        desc.MipLevels, int(desc.Format), unsigned(desc.Flags),
                        (unsigned long long)(made_r ? made_r->image_address() : 0),
                        t_shared_target_va ? (shared_target_zero() ? "shared target (zeroed on first use: experiment)"
                                                                    : "shared target (no zero fill)")
                                           : "own memory (zeroed on first use)",
                        SUCCEEDED(made) ? "" : ", creation failed");
            }
            t_shared_target_va = 0;
            if (SUCCEEDED(made) && out && *out)
                if (auto* r = Resource::from<Resource>(static_cast<ID3D12Resource*>(*out)))
                    r->set_title_va(reinterpret_cast<std::uint64_t>(address));
            return d3d12_trace::result(method, made);
        }
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_CUSTOM;
        heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
        heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
        auto* resource = new Resource(state_, desc, heap, D3D12_HEAP_FLAG_NONE);
        resource->attach_device(identity());
        // Mirrored unless BOOTYTRAP_HOST_IMPORT=1: an imported user-pointer allocation costs a walk of all its pages at
        // every submission (amdgpu validates them), and with the patched libdrm XMem's pages import too: 18 fps menus
        // in run prof3, 30 mirrored (prof4).
        static const bool import_pages = [] {
            const char* v = std::getenv("BOOTYTRAP_HOST_IMPORT");
            return v && *v == '1';
        }();
        const HRESULT hr = import_pages ? resource->create_host_buffer(address) : E_NOTIMPL;
        if (hr == E_INVALIDARG) {
            resource->Release();
            return d3d12_trace::result(method, hr);
        }
        if (FAILED(hr)) {
            resource->Release();
            resource = new Resource(state_, desc, heap, D3D12_HEAP_FLAG_NONE);
            resource->attach_device(identity());
            if (SUCCEEDED(resource->create_mirror_buffer(address))) {
                log_once("a title-placed buffer (device slot 133) could not import its pages; it is mirrored, the ranges "
                         "the GPU reads copied in as they are bound; HRESULT",
                         int(hr));
                return d3d12_trace::result(method, hand_out(resource, riid, out));
            }
        }
        if (FAILED(hr)) {
            // The driver would not import these pages: RADV refuses a view of a pagefile-backed section, the form
            // xmem's physical pages take (found in review on an RX 9070 XT under Wine), and a device without
            // VK_EXT_external_memory_host has no import at all. The boot goes on with an ordinary DEFAULT buffer
            // of the same description, as #6915's stand-in did: the title gets a resource, but its writes at
            // `address` do not reach it.
            resource->Release();
            log_once("a title-placed buffer (device slot 133) could not import its pages, so it is an ordinary buffer "
                     "the title's writes do not reach; HRESULT",
                     int(hr));
            const D3D12_HEAP_PROPERTIES fallback{D3D12_HEAP_TYPE_DEFAULT};
            return d3d12_trace::result(method, create_committed(&fallback, D3D12_HEAP_FLAG_NONE, &desc,
                                                                D3D12_RESOURCE_STATE_COMMON, 0, nullptr, riid, out));
        }
        return d3d12_trace::result(method, hand_out(resource, riid, out));
    }

    HRESULT STDMETHODCALLTYPE OpenExistingHeapFromFileMapping(HANDLE file_mapping, REFIID, void** out) override {
        constexpr auto method = "ID3D12Device3::OpenExistingHeapFromFileMapping";
        if (out) *out = nullptr;
        DWORD flags = 0;
        if (!file_mapping || !out || !GetHandleInformation(file_mapping, &flags))
            return d3d12_trace::result(method, E_INVALIDARG);
        log_once("OpenExistingHeapFromFileMapping (existing heaps are not supported)", 0);
        return d3d12_trace::result(method, E_NOTIMPL);
    }

    HRESULT STDMETHODCALLTYPE CreateLifetimeTracker(ID3D12LifetimeOwner* owner, REFIID, void** out) override {
        constexpr auto method = "ID3D12Device5::CreateLifetimeTracker";
        if (out) *out = nullptr;
        if (!owner || !out) return d3d12_trace::result(method, E_INVALIDARG);
        log_once("CreateLifetimeTracker (not supported)", 0);
        return d3d12_trace::result(method, E_NOTIMPL);
    }

    HRESULT STDMETHODCALLTYPE CreateHeap(const D3D12_HEAP_DESC* desc, REFIID riid, void** out) override {
        if (out) *out = nullptr;
        if (!desc) return E_INVALIDARG;
        if (const char* why = heap_desc_refusal(*desc)) {
            log_once((std::string("CreateHeap refused (") + why + "), heap type").c_str(), int(desc->Properties.Type));
            return E_INVALIDARG;
        }
        if (!state_.arena.mapped) {
            log_once("heaps need the GPU address arena (bufferDeviceAddress); heap size in KiB:",
                     int(desc->SizeInBytes / 1024));
            return E_NOTIMPL;
        }
        auto* heap = new Heap(state_, *desc);
        heap->attach_device(identity());
        if (!heap->reserved()) {
            log_once("GPU address arena full (raise BOOTYTRAP_ARENA_MB); heap size in KiB:", int(desc->SizeInBytes / 1024));
            heap->Release();
            return E_OUTOFMEMORY;
        }
        if (!out) {
            heap->Release();
            return S_FALSE;
        }
        return hand_out(heap, riid, out);
    }

    HRESULT STDMETHODCALLTYPE CreatePlacedResource(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                   const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                                                   const D3D12_CLEAR_VALUE* clear, REFIID riid, void** out) override {
        return create_placed("ID3D12Device::CreatePlacedResource", heap_interface, heap_offset, desc, state, clear, 0,
                             nullptr, riid, out);
    }

    // Device8: the DESC1 placed variant without a castable list. A texture with a mip region gets the failure
    // answer, as on the PC runtime; a buffer's mip region is ignored.
    HRESULT STDMETHODCALLTYPE CreatePlacedResource1(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                    const D3D12_RESOURCE_DESC1* desc, D3D12_RESOURCE_STATES state,
                                                    const D3D12_CLEAR_VALUE* clear, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device8::CreatePlacedResource1";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (texture_mip_region(*desc)) return d3d12_trace::result(method, E_INVALIDARG);
        const D3D12_RESOURCE_DESC base = resource_desc(*desc);
        return create_placed(method, heap_interface, heap_offset, &base, state, clear, 0, nullptr, riid, out);
    }

    // Device10: an initial layout instead of a state, and the castable-format list, which the placed texture's
    // Vulkan image takes exactly as the committed path's does. A count with a null array is no list (as on the
    // PC runtime); the layer reports RelaxedFormatCastingSupported, so a real list is passed through.
    HRESULT STDMETHODCALLTYPE CreatePlacedResource2(ID3D12Heap* heap_interface, UINT64 heap_offset,
                                                    const D3D12_RESOURCE_DESC1* desc, D3D12_BARRIER_LAYOUT layout,
                                                    const D3D12_CLEAR_VALUE* clear, UINT32 castable_count,
                                                    const DXGI_FORMAT* castable, REFIID riid, void** out) override {
        constexpr auto method = "ID3D12Device10::CreatePlacedResource2";
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (texture_mip_region(*desc)) return d3d12_trace::result(method, E_INVALIDARG);
        const D3D12_RESOURCE_DESC base = resource_desc(*desc);
        if (const char* why = barrier_layout_refusal(base, layout)) {
            log_once((std::string(method) + " refused (" + why + "), layout").c_str(), int(layout));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        // An initial layout replaces the state, so the state rules are not this call's.
        return create_placed(method, heap_interface, heap_offset, &base, D3D12_RESOURCE_STATE_COMMON, clear,
                             castable_count, castable, riid, out);
    }

    // The placed path every CreatePlacedResource variant shares. A castable-format list reaches the placed
    // texture's Vulkan image as the committed path's does (create_committed): a buffer with a list is
    // E_INVALIDARG, and so is a format with no Vulkan mapping.
    // The arguments are answered as the host runtime answers them (d3d12_vulkan_device_test's
    // compare_placed_reserved, RTX 3060 / 610.88): the description, initial state and clear value rules
    // CreateCommittedResource has, then the placement: a buffer at a 64 KiB-aligned offset, a texture at a
    // multiple of its GetResourceAllocationInfo alignment (4 KiB for a small texture), in a heap aligned at least
    // as much, and the whole resource inside the heap. Only then is a null output E_UNEXPECTED, with nothing made.
    HRESULT create_placed(const char* method, ID3D12Heap* heap_interface, UINT64 heap_offset,
                          const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear,
                          UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out) {
        if (out) *out = nullptr;
        auto* heap = Heap::from<Heap>(heap_interface);
        if (!heap || !desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (heap->host_address()) {
            // An existing heap is not an arena range, and the placed path addresses resources by arena offset.
            log_once("a placed resource in an existing heap (OpenExistingHeapFromAddress) is not supported yet; "
                     "dimension",
                     int(desc->Dimension));
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        if (castable_count && castable && desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            log_once("castable formats on a placed buffer are invalid; count", int(castable_count));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        // The description, state and clear value rules of a committed resource, but on a default heap: the heap's
        // DENY flags are checked against the resource below, and the host takes any initial state for a buffer in
        // an upload or readback heap (COPY_DEST in an upload heap, GENERIC_READ in a readback heap), where a
        // committed buffer must start in GENERIC_READ or COPY_DEST. UAV access is refused there all the same.
        const D3D12_HEAP_PROPERTIES default_heap{D3D12_HEAP_TYPE_DEFAULT};
        const char* why = committed_resource_refusal(default_heap, D3D12_HEAP_FLAG_NONE, *desc, state, clear,
                                                     acceleration_structures());
        const D3D12_HEAP_TYPE heap_type = heap->properties().Type;
        if (!why && (heap_type == D3D12_HEAP_TYPE_UPLOAD || heap_type == D3D12_HEAP_TYPE_READBACK) &&
            (desc->Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
            why = "UAV access in an upload or readback heap";
        if (why) {
            log_once((std::string(method) + " refused (" + why + "), dimension").c_str(), int(desc->Dimension));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        const bool tiled = is_tiled_layout(desc->Layout);
        const bool msaa = desc->SampleDesc.Count > 1;
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            if (heap->flags() & D3D12_HEAP_FLAG_DENY_BUFFERS) return d3d12_trace::result(method, E_INVALIDARG);
            if (heap_offset % D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) {
                log_once("placed buffer offset not 64 KiB aligned:", int(heap_offset));
                return d3d12_trace::result(method, E_INVALIDARG);
            }
            if (desc->Width > heap->bytes() || heap_offset > heap->bytes() - desc->Width)
                return d3d12_trace::result(method, E_INVALIDARG);
        } else {
            if (heap->properties().Type == D3D12_HEAP_TYPE_UPLOAD ||
                heap->properties().Type == D3D12_HEAP_TYPE_READBACK)
                return d3d12_trace::result(method, E_INVALIDARG);
            const bool rt_ds = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                              D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
            if (rt_ds && (heap->flags() & D3D12_HEAP_FLAG_DENY_RT_DS_TEXTURES))
                return d3d12_trace::result(method, E_INVALIDARG);
            if (!rt_ds && (heap->flags() & D3D12_HEAP_FLAG_DENY_NON_RT_DS_TEXTURES))
                return d3d12_trace::result(method, E_INVALIDARG);
            if (tiled && desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
                desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D)
                return d3d12_trace::result(method, E_INVALIDARG);
            if (msaa && desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D)
                return d3d12_trace::result(method, E_INVALIDARG);
            // Extents, mips, samples, layout and alignment, as GetResourceAllocationInfo answers them (the sample
            // quality is the description rules' above, as in CreateCommittedResource).
            D3D12_RESOURCE_DESC checked = *desc;
            checked.SampleDesc.Quality = 0;
            const D3D12_RESOURCE_ALLOCATION_INFO alloc = allocation(checked);
            if (alloc.SizeInBytes == UINT64_MAX || heap->alignment() < alloc.Alignment ||
                heap_offset % alloc.Alignment) {
                log_once("placed texture refused (size, alignment or room in the heap), dimension",
                         int(desc->Dimension));
                return d3d12_trace::result(method, E_INVALIDARG);
            }
            const UINT64 fit_bytes =
                (tiled || msaa)
                    ? alloc.SizeInBytes
                    : min_placed_texture_bytes(checked, state_.texture_format(checked), alloc.Alignment,
                                               alloc.SizeInBytes);
            if (fit_bytes > heap->bytes() || heap_offset > heap->bytes() - fit_bytes) {
                log_once("placed texture refused (size, alignment or room in the heap), dimension",
                         int(desc->Dimension));
                return d3d12_trace::result(method, E_INVALIDARG);
            }
            if (tiled && static_cast<UINT>(desc->Layout) == kXboxTiledLayout) {
                log_once("placed resource with the Xbox tiled layout, as 64KB_UNDEFINED_SWIZZLE; dimension",
                         int(desc->Dimension));
            }
        }
        if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
        const bool buffer = desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
        if (buffer && !heap->use_as_placed_resource(true)) {
            log_once("placed buffer refused: heap uses a separate allocation for sparse tiles", 1);
            return d3d12_trace::result(method, E_NOTIMPL);
        }
        // Only buffers are addressable, as in D3D12: a placed texture keeps a null VA and its own Vulkan image, which
        // create_texture makes for 1D, 2D and 3D alike (arrays and mips included), as for a committed texture.
        const VkDeviceSize placed_va = desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? heap->offset() + heap_offset : 0;
        auto* resource = new Resource(state_, *desc, heap->properties(), heap->flags(), placed_va);
        resource->attach_device(identity());
        HRESULT hr = E_NOTIMPL;
        if (buffer) {
            hr = resource->create_placed_buffer();
        } else {
            hr = S_OK;
            const Format format = state_.texture_format(*desc);
            if (format.format == VK_FORMAT_UNDEFINED) {
                hr = E_INVALIDARG;
            } else {
                std::vector<VkFormat> cast_formats;
                hr = castable_view_formats(format, castable_count, castable, cast_formats);
                if (SUCCEEDED(hr)) hr = resource->create_texture(format, cast_formats);
                if (SUCCEEDED(hr)) resource->keep_castable_formats(castable_count, castable);
            }
        }
        if (SUCCEEDED(hr) && !buffer && !heap->use_as_placed_resource(false)) {
            log_once("placed resource refused: heap uses a separate allocation for sparse tiles", 1);
            hr = E_NOTIMPL;
        }
        if (FAILED(hr)) {
            resource->Release();
            return d3d12_trace::result(method, hr);
        }
        return d3d12_trace::result(method, hand_out(resource, riid, out));
    }

    // Footprints for copies through a buffer: rows padded to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (512 for planar
    // depth-stencil), subresources placed at D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, block-compressed sizes rounded up to whole blocks, depth-stencil
    // formats as two planes. d3d12_vulkan_device_test compares every output with the PC runtime's.
    void STDMETHODCALLTYPE GetCopyableFootprints(const D3D12_RESOURCE_DESC* desc, UINT first, UINT count, UINT64 base,
                                                 D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rows,
                                                 UINT64* row_sizes, UINT64* total) override {
        const auto fail = [&] {
            for (UINT i = 0; i < count; ++i) {
                if (layouts) std::memset(&layouts[i], 0xff, sizeof(layouts[i]));
                if (rows) rows[i] = ~0u;
                if (row_sizes) row_sizes[i] = ~0ull;
            }
            if (total) *total = ~0ull;
        };
        if (!desc || !xr_bias_compatible(*desc) || rgb96_refused(*desc)) return fail();
        const auto align = [](UINT64 value, UINT64 to) { return (value + to - 1) / to * to; };
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            // The PC runtime refuses any buffer field that isn't its one valid value (all measured on WARP, Width,
            // Height, Format, MipLevels 0, Layout and Count 0 also on an NVIDIA GPU). It doesn't look at Flags, so a
            // buffer with the render-target flag still gets its footprint (D3D-122).
            if (first != 0 || count != 1 || !desc->Width || desc->Height != 1 || desc->DepthOrArraySize != 1 ||
                desc->MipLevels != 1 || desc->Format != DXGI_FORMAT_UNKNOWN ||
                desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR || desc->SampleDesc.Count != 1 ||
                desc->SampleDesc.Quality != 0 ||
                (desc->Alignment && desc->Alignment != D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT))
                return fail();
            if (layouts) layouts[0] = {base, {DXGI_FORMAT_UNKNOWN, UINT(desc->Width), 1, 1,
                                              UINT(align(desc->Width, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT))}};
            if (rows) rows[0] = 1;
            if (row_sizes) row_sizes[0] = desc->Width;
            if (total) *total = desc->Width;
            return;
        }
        const bool volume = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const bool one_d = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        if (!volume && !one_d && desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
            log_once("GetCopyableFootprints dimension not supported:", desc->Dimension);
            return fail();
        }
        if (one_d && desc->Height != 1) return fail();
        // Structural checks only, as measured on the PC runtime (D3D-122). Not allocation()'s: the footprint path
        // accepts extra mips, 2D ROW_MAJOR and Quality > 0 at one sample, and extent limits, alignment and
        // multisample quality differ between adapters, so those stay unchecked.
        const UINT samples = desc->SampleDesc.Count;
        const bool multisample_ok = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc->MipLevels == 1 &&
                                    desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR && !(samples & (samples - 1)) &&
                                    (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL));
        if (!desc->Width || !desc->Height || !desc->DepthOrArraySize || !samples || (samples > 1 && !multisample_ok))
            return fail();
        const Format format = texture_storage_format(desc->Format, true);  // typeless depth families are planar either way
        UINT mips = desc->MipLevels;
        const UINT depth = volume ? desc->DepthOrArraySize : 1;
        if (!mips)
            for (UINT64 size = std::max<UINT64>({desc->Width, desc->Height, depth}); size; size >>= 1) ++mips;
        const UINT planes = (format.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? 2 : 1;
        const UINT per_plane = mips * (volume ? 1 : desc->DepthOrArraySize);
        if (!format.format || UINT64(first) + count > UINT64(per_plane) * planes) return fail();

        UINT64 offset = base, end = base;
        for (UINT i = 0; i < count; ++i) {
            const UINT index = first + i, plane = index / per_plane, mip = index % mips;
            const VkImageAspectFlags aspect =
                planes == 2 ? (plane ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT) : format.aspects;
            const bootytrap::BlockFormat block = footprint_block(format, aspect);
            if (!block.bytes) return fail();
            // D3D12 takes any MipLevels, and the PC runtime's own shifts wrap past the type's width: a 16x16 texture
            // with 40 mips reports subresource 32 as 1x16 and 33 as 1x8, a volume's depth likewise (measured on an
            // RTX 5060 Ti, compare_footprints). The masks give the same answers without shifting a 32-bit (or the
            // 64-bit Width) value by its width or more, which C++ leaves undefined.
            const UINT width = std::max<UINT>(1, UINT(desc->Width >> (mip & 63)));
            const UINT height = one_d ? 1 : std::max<UINT>(1, desc->Height >> (mip & 31));
            const UINT blocks_wide = (width + block.block - 1) / block.block;
            const UINT blocks_high = (height + block.block - 1) / block.block;
            const UINT64 row_size = UINT64(blocks_wide) * block.bytes;
            // Measured against the PC runtime (d3d12_vulkan_device_test): planar depth-stencil rows are padded to
            // 512 bytes, every other format's to D3D12_TEXTURE_DATA_PITCH_ALIGNMENT (256).
            const UINT pitch = UINT(align(row_size, planes == 2 ? 2 * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT
                                                                : D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
            offset = align(offset, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
            DXGI_FORMAT footprint_format = desc->Format;
            if (planes == 2) footprint_format = plane ? DXGI_FORMAT_R8_TYPELESS : DXGI_FORMAT_R32_TYPELESS;
            const UINT slices = std::max(1u, depth >> (mip & 31));
            if (layouts)
                layouts[i] = {offset, {footprint_format, blocks_wide * block.block, blocks_high * block.block, slices, pitch}};
            if (rows) rows[i] = blocks_high;
            if (row_sizes) row_sizes[i] = row_size;
            const UINT64 total_rows = UINT64(blocks_high) * slices;
            end = offset + (total_rows - 1) * pitch + row_size;
            offset += total_rows * pitch;
        }
        if (total) *total = end - base;
    }

    // How much heap memory resources need and how to align them, for applications that suballocate heaps (section
    // 4.1). Buffers follow D3D12's fixed rule. A texture's size is what the Vulkan image it becomes needs, rounded up
    // to D3D12's alignment for it; the alignment itself is D3D12's, since placed textures bind their own memory
    // (section 4.2). Several resources are laid out one after another, each at its own alignment. An invalid
    // description gives SizeInBytes = UINT64_MAX, as on D3D12. d3d12_vulkan_device_test compares with the PC runtime.
    // A visible mask above 1 names a node the single-node adapter lacks: the same invalid answer, also for no
    // resources at all, and the per-resource array is left untouched (host runtime and WARP, measured).
    D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo(
        UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC* descs) override {
        if (visible_mask > 1) return kInvalidAllocation;
        return place(count, descs, [&](UINT i) { return descs[i]; }, nullptr);
    }
    D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo1(
        UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC* descs,
        D3D12_RESOURCE_ALLOCATION_INFO1* each) override {
        if (visible_mask > 1) return kInvalidAllocation;
        return place(count, descs, [&](UINT i) { return descs[i]; }, each);
    }
    D3D12_RESOURCE_ALLOCATION_INFO STDMETHODCALLTYPE GetResourceAllocationInfo2(
        UINT visible_mask, UINT count, const D3D12_RESOURCE_DESC1* descs,
        D3D12_RESOURCE_ALLOCATION_INFO1* each) override {
        if (visible_mask > 1) return kInvalidAllocation;
        return place(count, descs, [&](UINT i) {
            const D3D12_RESOURCE_DESC1& d = descs[i];
            if (d.SamplerFeedbackMipRegion.Width || d.SamplerFeedbackMipRegion.Height ||
                d.SamplerFeedbackMipRegion.Depth) {
                log_once("GetResourceAllocationInfo2 sampler feedback not supported, format", d.Format);
                return D3D12_RESOURCE_DESC{};  // an unknown dimension: invalid
            }
            return D3D12_RESOURCE_DESC{d.Dimension, d.Alignment, d.Width, d.Height, d.DepthOrArraySize,
                                       d.MipLevels, d.Format, d.SampleDesc, d.Layout, d.Flags};
        }, each);
    }

    template <typename FeatureData>
    static HRESULT write_supported_feature(const char* method, void* data, UINT size, BOOL supported) {
        if (size != sizeof(FeatureData)) return d3d12_trace::result(method, E_INVALIDARG);
        static_cast<FeatureData*>(data)->Supported = supported;
        return d3d12_trace::result(method, S_OK);
    }

    HRESULT STDMETHODCALLTYPE CheckFeatureSupport(D3D12_FEATURE feature, void* data, UINT size) override {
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

private:
    IUnknown* identity() { return outer_ ? outer_ : static_cast<ID3D12Device*>(this); }

    static constexpr D3D12_RESOURCE_ALLOCATION_INFO kInvalidAllocation{UINT64_MAX,
                                                                       D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT};
    // Saturates at the last multiple of `to` instead of wrapping, as the PC runtime's totals do.
    static UINT64 align_up(UINT64 value, UINT64 to) {
        return value > UINT64_MAX - (to - 1) ? UINT64_MAX / to * to : (value + to - 1) / to * to;
    }

    // Lays `count` resources out one after another; `each` (optional) gets every resource's offset, size and
    // alignment. As on the PC runtime, the total is rounded up to the largest alignment (1 for no resources) and
    // saturates near 2^64 rather than wrapping.
    template<class Desc, class Get>
    D3D12_RESOURCE_ALLOCATION_INFO place(UINT count, const Desc* descs, Get get,
                                         D3D12_RESOURCE_ALLOCATION_INFO1* each) {
        D3D12_RESOURCE_ALLOCATION_INFO total{0, 1};
        bool failed = count && !descs;
        for (UINT i = 0; i < count; ++i) {
            const D3D12_RESOURCE_ALLOCATION_INFO one = failed ? kInvalidAllocation : allocation(get(i));
            failed = failed || one.SizeInBytes == UINT64_MAX;
            if (failed) {
                if (each) each[i] = {UINT64_MAX, one.Alignment, UINT64_MAX};
                continue;
            }
            const UINT64 offset = align_up(total.SizeInBytes, one.Alignment);
            if (each) each[i] = {offset, one.Alignment, one.SizeInBytes};
            total = {one.SizeInBytes > UINT64_MAX - offset ? UINT64_MAX : offset + one.SizeInBytes,
                     std::max(total.Alignment, one.Alignment)};
        }
        return failed ? kInvalidAllocation
                      : D3D12_RESOURCE_ALLOCATION_INFO{align_up(total.SizeInBytes, total.Alignment), total.Alignment};
    }

    // One resource's size and alignment, or kInvalidAllocation for a description D3D12 (or this device) rejects.
    D3D12_RESOURCE_ALLOCATION_INFO allocation(const D3D12_RESOURCE_DESC& desc) const {
        constexpr UINT64 align_4k = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT,
                         align_64k = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
                         align_msaa_64k = D3D12_SMALL_MSAA_RESOURCE_PLACEMENT_ALIGNMENT,
                         align_msaa_4m = D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT;
        constexpr D3D12_RESOURCE_FLAGS attachment =
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            // Host D3D12 accepts ALLOW_RENDER_TARGET, ALLOW_CROSS_ADAPTER, UAV, DENY_SHADER_RESOURCE,
            // RAYTRACING_ACCELERATION_STRUCTURE and 0x400 on buffers; refuses ALLOW_DEPTH_STENCIL,
            // ALLOW_SIMULTANEOUS_ACCESS, VIDEO_DECODE_REFERENCE_ONLY and other flags (D3D-467).
            constexpr UINT buffer_flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS |
                                          D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE |
                                          D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER |
                                          D3D12_RESOURCE_FLAG_RAYTRACING_ACCELERATION_STRUCTURE | 0x400;
            if (!desc.Width || desc.Width > UINT64_MAX - align_64k || desc.Height != 1 || desc.DepthOrArraySize != 1 ||
                desc.MipLevels != 1 || desc.Format != DXGI_FORMAT_UNKNOWN || desc.SampleDesc.Count != 1 ||
                desc.SampleDesc.Quality != 0 || desc.Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR ||
                (desc.Alignment && desc.Alignment != align_64k) || (UINT(desc.Flags) & ~buffer_flags))
                return kInvalidAllocation;
            return {align_up(desc.Width, align_64k), align_64k};
        }
        const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const bool one_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        if (!volume && !one_d && desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) {
            if (desc.Dimension != D3D12_RESOURCE_DIMENSION_UNKNOWN)
                log_once("GetResourceAllocationInfo dimension not supported:", desc.Dimension);
            return kInvalidAllocation;
        }
        if (one_d && desc.Height != 1) return kInvalidAllocation;
        const UINT samples = desc.SampleDesc.Count, depth = volume ? desc.DepthOrArraySize : 1;
        const UINT64 max_extent =
            volume ? D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION : D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
        const UINT max_layers =
            volume ? D3D12_REQ_TEXTURE3D_U_V_OR_W_DIMENSION : D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION;
        if (!desc.Width || !desc.Height || !desc.DepthOrArraySize || desc.Width > max_extent ||
            desc.Height > max_extent || desc.DepthOrArraySize > max_layers || !samples || samples > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT ||
            (samples & (samples - 1)) || (samples > 1 && desc.SampleDesc.Quality != 0) ||
            desc.Layout == D3D12_TEXTURE_LAYOUT_ROW_MAJOR)
            return kInvalidAllocation;
        const UINT16 full = full_mips(desc.Width, desc.Height, depth);
        D3D12_RESOURCE_DESC resolved = desc;
        if (!resolved.MipLevels) resolved.MipLevels = full;
        if (resolved.MipLevels > full) return kInvalidAllocation;
        const bool depth_stencil = desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        if ((desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) && !depth_stencil)
            return kInvalidAllocation;
        if (samples > 1 && (volume || one_d || resolved.MipLevels != 1 || !(desc.Flags & attachment) ||
                            (desc.Flags & attachment) == attachment ||
                            (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)))
            return kInvalidAllocation;
        // The PC runtime: simultaneous access only single-sampled and without depth-stencil, and no volume depth.
        if (((desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS) && (depth_stencil || samples > 1)) ||
            (volume && depth_stencil))
            return kInvalidAllocation;
        const bool tiled = is_tiled_layout(desc.Layout);
        if (tiled) {
            if (one_d || (samples > 1 && samples != 4)) return kInvalidAllocation;
            if (desc.Alignment && desc.Alignment != align_64k) return kInvalidAllocation;
        } else if (desc.Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN) {
            log_once("GetResourceAllocationInfo layout as UNKNOWN:", desc.Layout);
        }

        const Format format = state_.texture_format(desc);
        if (!format.format) {
            log_once("GetResourceAllocationInfo format not supported yet:", desc.Format);
            return kInvalidAllocation;
        }
        VkMemoryRequirements need{};
        const TextureCreateInfo create(resolved, format, state_.color_attachment_usable(format.format));
        if (!state_.memory_requirements(create.info, need)) return kInvalidAllocation;
        if (tiled) {
            bootytrap::ResourceTiling tiling;
            if (!resource_tiling(resolved, tiling)) return kInvalidAllocation;
            return {UINT64(tiling.total_tiles) * bootytrap::tile_size_in_bytes, align_64k};
        }

        // D3D12's alignment: 64 KiB, or 4 MiB with MSAA, unless the description asks for a small one (4 KiB, 64 KiB
        // with MSAA). 4 KiB needs the top mip of one array slice to fit in 16 tiles of 4 KiB and the resource not to
        // be a render target or depth buffer; mips and array slices don't count. If it doesn't qualify, the PC
        // runtime calls the description invalid rather than answering with 64 KiB. The MSAA 64 KiB alignment has no
        // size limit there. Both measured in d3d12_vulkan_device_test.
        UINT64 alignment = 0;
        if (samples > 1) {
            if (desc.Alignment && desc.Alignment != align_msaa_64k && desc.Alignment != align_msaa_4m)
                return kInvalidAllocation;
            alignment = desc.Alignment ? desc.Alignment : align_msaa_4m;
        } else {
            if (desc.Alignment && desc.Alignment != align_4k && desc.Alignment != align_64k) return kInvalidAllocation;
            if (desc.Alignment == align_4k && ((desc.Flags & attachment) || !small_tiles_fit(desc, format, need.size)))
                return kInvalidAllocation;
            alignment = desc.Alignment ? desc.Alignment : align_64k;
        }
        return {align_up(need.size, alignment), alignment};
    }

    // Whether 16 tiles of 4 KiB (bootytrap::small_tile_shape; 4096 bytes of a row for 1D) cover the top mip of one
    // array slice, the PC runtime's test for D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT.
    static bool small_tiles_fit(const D3D12_RESOURCE_DESC& desc, const Format& format, VkDeviceSize vulkan_size) {
        const bootytrap::BlockFormat block = bootytrap::block_format(format.format, VK_IMAGE_ASPECT_COLOR_BIT);
        const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        bootytrap::TileShape shape = bootytrap::small_tile_shape(volume, block.bytes);
        if (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && shape.width) shape = {4096 / block.bytes, 1, 1};
        // shortcut: untileable element sizes (3- and 12-byte formats) keep the whole-resource 64 KiB test; measure
        // them on the PC runtime if a game asks for one.
        if (!shape.width) return vulkan_size <= D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
        const auto tiles = [](UINT64 texels, UINT64 per_block, UINT64 per_tile) {
            return ((texels + per_block - 1) / per_block + per_tile - 1) / per_tile;
        };
        return tiles(desc.Width, block.block, shape.width) * tiles(desc.Height, block.block, shape.height) *
                   tiles(volume ? desc.DepthOrArraySize : 1, 1, shape.depth) <= 16;
    }

    // Strict lower bound on the heap bytes a non-tiled single-sample texture needs: sums uncompressed texel/block
    // payload across subresources and rounds to `alignment`, capped at `fallback` (Vulkan allocation size). Avoids
    // rejecting host-valid placed textures when Vulkan driver padding exceeds D3D12's GetResourceAllocationInfo.
    static UINT64 min_placed_texture_bytes(const D3D12_RESOURCE_DESC& desc, const Format& format, UINT64 alignment,
                                           UINT64 fallback) {
        const VkImageAspectFlags aspect =
            (format.aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT : format.aspects;
        const bootytrap::BlockFormat block = footprint_block(format, aspect);
        if (!block.bytes || !alignment) return fallback;
        const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        const bool one_d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        const UINT depth = volume ? desc.DepthOrArraySize : 1;
        const UINT slices = volume ? 1 : desc.DepthOrArraySize;
        const UINT mips = desc.MipLevels ? desc.MipLevels : full_mips(desc.Width, desc.Height, depth);
        UINT64 per_slice = 0;
        for (UINT m = 0; m < mips; ++m) {
            const UINT64 w = std::max<UINT64>(1, desc.Width >> m);
            const UINT64 h = one_d ? 1 : std::max<UINT64>(1, desc.Height >> m);
            const UINT64 d = volume ? std::max<UINT64>(1, depth >> m) : 1;
            const UINT64 bw = (w + block.block - 1) / block.block;
            const UINT64 bh = (h + block.block - 1) / block.block;
            if (bw > UINT64_MAX / bh) return fallback;
            const UINT64 blocks = bw * bh;
            if (blocks > UINT64_MAX / d) return fallback;
            const UINT64 count = blocks * d;
            if (count > UINT64_MAX / block.bytes) return fallback;
            const UINT64 mip_bytes = count * block.bytes;
            if (per_slice > UINT64_MAX - mip_bytes) return fallback;
            per_slice += mip_bytes;
        }
        if (slices && per_slice > UINT64_MAX / slices) return fallback;
        const UINT64 total = per_slice * slices;
        if (total > UINT64_MAX - (alignment - 1)) return fallback;
        return std::min(fallback, align_up(total, alignment));
    }

    // Writes the view's T# into the slot and makes sure set 0 and the hash table know it. A view that cannot be
    // shown leaves the slot a null descriptor.
    void write_image_descriptor(const Resource& resource, const TextureView& view,
                                D3D12_CPU_DESCRIPTOR_HANDLE destination, bool storage) {
        bootytrap::gfx10::Image image{};
        if (!image_descriptor(resource, view, image)) return;
        const bootytrap::gfx10::ImageWords words = bootytrap::gfx10::encode(image);
        const bool registered = state_.bind_image(words, image, resource.image(), resource.format(),
                                                  resource.aspects(), storage, resource.has_view_format_list(),
                                                  resource.r9g9b9e5_as_r32_uint(), resource.e5_views());
        if (registered && resource.sparse_image()) state_.context->note_shader_image(resource.id());
        if (bootytrap::gfx10::multisampled(image.type) && !registered) return;
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
    }

    // Validation shared by CreateCommittedResource and CreateCommittedResource3; internal callers pass null `method`
    // to skip trace recording.
    HRESULT create_committed_validated(const char* method, const D3D12_HEAP_PROPERTIES* heap,
                                       D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC* desc,
                                       D3D12_RESOURCE_STATES state, const D3D12_CLEAR_VALUE* clear,
                                       UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out) {
        const auto finish = [&](HRESULT hr) { return method ? d3d12_trace::result(method, hr) : hr; };
        if (out) *out = nullptr;
        if (!heap || !desc) return finish(E_INVALIDARG);
        if (const char* why = committed_resource_refusal(*heap, heap_flags, *desc, state, clear,
                                                         acceleration_structures())) {
            log_once((std::string(method ? method : "CreateCommittedResource") + " refused (" + why + "), dimension")
                         .c_str(),
                     int(desc->Dimension));
            return finish(E_INVALIDARG);
        }
        // The sample quality is checked above as the host does it here: CreateCommittedResource accepts a quality on a
        // 1x texture while GetResourceAllocationInfo requires 0; the other texture checks stay shared with allocation.
        D3D12_RESOURCE_DESC checked = *desc;
        if (checked.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) checked.SampleDesc.Quality = 0;
        if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && allocation(checked).SizeInBytes == UINT64_MAX) {
            log_once((std::string(method ? method : "CreateCommittedResource") +
                      " refused (texture size, mips, samples or alignment), dimension")
                         .c_str(),
                     int(desc->Dimension));
            return finish(E_INVALIDARG);
        }
        return finish(create_committed(heap, heap_flags, desc, state, castable_count, castable, riid, out));
    }

    // Shared by CreateCommittedResource, CreateCommittedResource3 and CreateReservedResource*. A castable-format list
    // is only meaningful on textures; the layer reports RelaxedFormatCastingSupported, so each format is mapped and
    // handed to Vulkan as a VkImageFormatListCreateInfo. A nonzero count with a null list is no list, as on the PC
    // runtime.
    HRESULT create_committed(const D3D12_HEAP_PROPERTIES* heap, D3D12_HEAP_FLAGS heap_flags,
                             const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES initial_state,
                             UINT32 castable_count, const DXGI_FORMAT* castable, REFIID riid, void** out) {
        if (out) *out = nullptr;
        if (!heap || !desc) return E_INVALIDARG;
        if (castable_count && castable && desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            log_once("castable formats on a buffer are invalid; count", int(castable_count));
            return E_INVALIDARG;
        }
        auto* resource = new Resource(state_, *desc, *heap, heap_flags);
        resource->attach_device(identity());
        HRESULT hr = E_NOTIMPL;
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            hr = desc->SampleDesc.Count == 1 && desc->SampleDesc.Quality == 0
                     ? resource->create_buffer(initial_state)
                     : E_INVALIDARG;
        } else if (desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D &&
                   desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
                   desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
            log_once("committed resource dimension not supported:", desc->Dimension);
        } else if (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && desc->Height != 1) {
            log_once("1D texture height must be 1:", int(desc->Height));
            hr = E_INVALIDARG;
        } else if (desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D &&
                   (desc->Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) {
            log_once("volume depth-stencil resources not supported, flags:", int(desc->Flags));
        } else if (heap->Type == D3D12_HEAP_TYPE_UPLOAD || heap->Type == D3D12_HEAP_TYPE_READBACK) {
            hr = E_INVALIDARG;  // D3D12 places textures on default heaps unless they are row-major
        } else if (const UINT samples = desc->SampleDesc.Count;
                   !samples || samples > D3D12_MAX_MULTISAMPLE_SAMPLE_COUNT ||
                   (samples > 1 && desc->SampleDesc.Quality &&
                    desc->SampleDesc.Quality != DXGI_STANDARD_MULTISAMPLE_QUALITY_PATTERN &&
                    desc->SampleDesc.Quality != DXGI_CENTER_MULTISAMPLE_QUALITY_PATTERN) ||
                   (samples > 1 && ((samples & (samples - 1)) || desc->MipLevels != 1 ||
                                    desc->Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
                                    !(desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                     D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))))) {
            hr = E_INVALIDARG;  // D3D12: nonzero power-of-two sample count up to 32; MSAA needs a single-mip 2D attachment
        } else {
            hr = S_OK;
            const Format format = state_.texture_format(*desc);
            if (format.format == VK_FORMAT_UNDEFINED) {
                log_once("texture format not supported yet:", desc->Format);
                hr = E_INVALIDARG;
            } else {
                std::vector<VkFormat> cast_formats;
                hr = castable_view_formats(format, castable_count, castable, cast_formats);
                if (SUCCEEDED(hr)) hr = resource->create_texture(format, cast_formats);
                if (SUCCEEDED(hr)) resource->keep_castable_formats(castable_count, castable);
            }
        }
        if (FAILED(hr)) {
            resource->Release();
            return hr;
        }
        if (!out) {  // a capability check: D3D12 allows a null output
            resource->Release();
            return S_FALSE;
        }
        return hand_out(resource, riid, out);
    }

    // GetAdapterLuid's answer, and how queues read the clocks: calibrated timestamps when the caller enabled the
    // extension and the GPU calibrates its DEVICE domain against QueryPerformanceCounter, else the queue family's
    // timestamp queries.
    void query_luid_and_clock(PFN_vkGetDeviceProcAddr get_device) {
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
        if (has(VK_TIME_DOMAIN_DEVICE_KHR) && has(VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR))
            state_.clock.calibrated = calibrated;
        else
            log_once("calibrated timestamps lack the DEVICE or QueryPerformanceCounter domain; domains:", int(count));
    }

    // D3D12's layout rules for reserved resources. Use sparse backing for buffers and compatible color textures.
    // The arguments are answered as the host runtime answers them (d3d12_vulkan_device_test's
    // compare_placed_reserved, RTX 3060 / 610.88): the description, initial state and clear value rules of a
    // committed resource on a default heap, the reserved layouts below, and only then E_UNEXPECTED for a null
    // output, with nothing made.
    HRESULT create_reserved(const char* method, const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                            const D3D12_CLEAR_VALUE* clear, UINT32 castable_count, const DXGI_FORMAT* castable,
                            REFIID riid, void** out) {
        if (out) *out = nullptr;
        if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
        if (castable_count && castable && desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            log_once("castable formats on a reserved buffer are invalid; count", int(castable_count));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        D3D12_RESOURCE_DESC backing = *desc;
        const D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            if (desc->Layout != D3D12_TEXTURE_LAYOUT_ROW_MAJOR) return d3d12_trace::result(method, E_INVALIDARG);
        } else {
            if (static_cast<UINT>(desc->Layout) == kXboxTiledLayout) {
                log_once("reserved resource with the Xbox tiled layout, as 64KB_UNDEFINED_SWIZZLE; dimension",
                         desc->Dimension);
            } else if (desc->Layout != D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE) {
                return d3d12_trace::result(method, E_INVALIDARG);  // 64KB_STANDARD_SWIZZLE too: CheckFeatureSupport reports it unsupported
            }
            backing.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            bootytrap::ResourceTiling tiling;
            backing.MipLevels = std::max<UINT16>(desc->MipLevels, 1);  // any count: only the format is checked here
            if (!resource_tiling(backing, tiling)) {
                log_once("reserved texture format has no tile shape:", desc->Format);
                return d3d12_trace::result(method, E_INVALIDARG);
            }
            backing.MipLevels = desc->MipLevels;
        }
        if (const char* why = committed_resource_refusal(heap, D3D12_HEAP_FLAG_NONE, backing, state, clear,
                                                         acceleration_structures())) {
            log_once((std::string(method) + " refused (" + why + "), dimension").c_str(), int(desc->Dimension));
            return d3d12_trace::result(method, E_INVALIDARG);
        }
        if (desc->Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
            // Extents, mips and samples, as the committed backing below checks them (GetResourceAllocationInfo).
            D3D12_RESOURCE_DESC checked = backing;
            checked.SampleDesc.Quality = 0;
            if (allocation(checked).SizeInBytes == UINT64_MAX) return d3d12_trace::result(method, E_INVALIDARG);
        }
        if (!out) return d3d12_trace::result(method, E_UNEXPECTED);
        ID3D12Resource* resource = nullptr;
        HRESULT hr = S_OK;
        if (desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && state_.sparse_buffer_memory_types) {
            auto* sparse = new Resource(state_, backing, heap, D3D12_HEAP_FLAG_NONE);
            sparse->attach_device(identity());
            hr = sparse->create_sparse_buffer();
            if (FAILED(hr)) {
                sparse->Release();
                return d3d12_trace::result(method, hr);
            }
            resource = sparse;
        } else if (bootytrap::ResourceTiling tiling;
                   state_.sparse_image_tiles && backing.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
                   backing.Width && backing.Width <= UINT32_MAX && backing.Height && backing.DepthOrArraySize == 1 &&
                   backing.MipLevels && backing.SampleDesc.Count == 1 && !backing.SampleDesc.Quality &&
                   backing.Flags == D3D12_RESOURCE_FLAG_NONE && !clear && !castable_count &&
                   resource_tiling(backing, tiling)) {
            auto* sparse = new Resource(state_, backing, heap, D3D12_HEAP_FLAG_NONE);
            sparse->attach_device(identity());
            hr = sparse->create_sparse_image(tiling);
            if (SUCCEEDED(hr)) resource = sparse;
            else {
                sparse->Release();
                if (hr != E_NOTIMPL) return d3d12_trace::result(method, hr);
            }
        }
        if (!resource) {
            hr = create_committed_validated(nullptr, &heap, D3D12_HEAP_FLAG_NONE, &backing, D3D12_RESOURCE_STATE_COMMON,
                                            clear, castable_count, castable, IID_PPV_ARGS(&resource));
        }
        if (FAILED(hr)) return d3d12_trace::result(method, hr);
        Resource::from<Resource>(resource)->make_reserved(desc->Layout);
        hr = resource->QueryInterface(riid, out);
        resource->Release();
        return d3d12_trace::result(method, hr);
    }

    // The tiling of a reserved resource's description; false for formats without a tile shape (three- and
    // twelve-byte texels, two-plane depth-stencil).
    static bool resource_tiling(const D3D12_RESOURCE_DESC& desc, bootytrap::ResourceTiling& out) {
        bootytrap::TilingDesc tiling{};
        tiling.width = desc.Width;
        tiling.height = desc.Height;
        tiling.depth_or_layers = desc.DepthOrArraySize;
        tiling.mips = desc.MipLevels;
        if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
            tiling.kind = bootytrap::TiledKind::buffer;
            return bootytrap::resource_tiling(tiling, out);
        }
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D)
            return false;
        tiling.kind = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? bootytrap::TiledKind::texture3d
                                                                           : bootytrap::TiledKind::texture2d;
        const Format format = texture_storage_format(desc.Format, false);  // A8 is stored as R8
        if (!format.format || (format.aspects & VK_IMAGE_ASPECT_STENCIL_BIT)) return false;
        if (format.rgb96) return false;  // the tile shape of a 12-byte texel is not measured
        const bootytrap::BlockFormat block = bootytrap::block_format(format.format, format.aspects);
        tiling.element_bytes = block.bytes;
        tiling.block = block.block;
        tiling.samples = desc.SampleDesc.Count;
        return bootytrap::resource_tiling(tiling, out);
    }

    // Host image copies are used only on images in GENERAL (D3D12's COMMON), so GENERAL must be a layout the
    // device copies from and to on the host. Vulkan requires it to be; check rather than assume.
    void load_host_image_copy(PFN_vkGetDeviceProcAddr get_device) {
        const VkDevice dev = state_.info.device;
        const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceProperties2"));
        state_.format_properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties2>(
            state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceFormatProperties2"));
        const auto to_image = reinterpret_cast<PFN_vkCopyMemoryToImageEXT>(get_device(dev, "vkCopyMemoryToImageEXT"));
        const auto to_memory = reinterpret_cast<PFN_vkCopyImageToMemoryEXT>(get_device(dev, "vkCopyImageToMemoryEXT"));
        const auto transition =
            reinterpret_cast<PFN_vkTransitionImageLayoutEXT>(get_device(dev, "vkTransitionImageLayoutEXT"));
        if (!properties2 || !state_.format_properties2 || !to_image || !to_memory || !transition) {
            BT_INFO("d3d12", "VK_EXT_host_image_copy entry points missing; using staging copies\n");
            return;
        }
        VkPhysicalDeviceHostImageCopyPropertiesEXT host{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &host};
        properties2(state_.info.physical, &properties);
        std::vector<VkImageLayout> src(host.copySrcLayoutCount), dst(host.copyDstLayoutCount);
        host.pCopySrcLayouts = src.data();
        host.pCopyDstLayouts = dst.data();
        properties2(state_.info.physical, &properties);
        const auto general = [](const std::vector<VkImageLayout>& layouts) {
            return std::find(layouts.begin(), layouts.end(), VK_IMAGE_LAYOUT_GENERAL) != layouts.end();
        };
        if (!general(src) || !general(dst)) {
            BT_INFO("d3d12", "host image copies do not accept GENERAL; using staging copies\n");
            return;
        }
        state_.copy_memory_to_image = to_image;
        state_.copy_image_to_memory = to_memory;
        state_.transition_image_layout = transition;
    }

    // The layer reports no protected-session support, so a session is refused, as D3D12 refuses one on a device
    // without D3D12_FEATURE_PROTECTED_RESOURCE_SESSION_SUPPORT.
    static HRESULT refuse_protected_session(const char* method) {
        log_once((std::string("protected resource session refused (not supported) by ") + method + ':').c_str(), 1);
        return E_INVALIDARG;
    }

    // D3D12_RESOURCE_DESC1 is D3D12_RESOURCE_DESC plus SamplerFeedbackMipRegion.
    static D3D12_RESOURCE_DESC resource_desc(const D3D12_RESOURCE_DESC1& desc) {
        return {desc.Dimension, desc.Alignment, desc.Width,      desc.Height, desc.DepthOrArraySize,
                desc.MipLevels, desc.Format,    desc.SampleDesc, desc.Layout, desc.Flags};
    }

    // A sampler-feedback mip region on a texture, which needs a DXGI_FORMAT_SAMPLER_FEEDBACK_* resource the layer
    // does not have. The PC runtime ignores the region on a buffer.
    static bool texture_mip_region(const D3D12_RESOURCE_DESC1& desc) {
        const D3D12_MIP_REGION& region = desc.SamplerFeedbackMipRegion;
        return desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && (region.Width || region.Height || region.Depth);
    }

    std::mutex queue_mutex_;
    // Live D3D12 queues per VkQueue of info.command_queues, compute_queues and copy_queues (pick_queue_slot).
    std::vector<std::uint32_t> queue_users_;
    std::vector<std::uint32_t> compute_users_;
    std::vector<std::uint32_t> copy_users_;
    DeviceState state_;
    // Reads the translated shader index (26k entries in the retail corpus) and pipeline_cache.bin off the title's
    // thread: done on the first pipeline instead, a cold read can outlast the retail watchdog (about 30 s).
    std::thread library_preload_;
    std::atomic<bool> removed_{false};
    OwnedRuntime owned_;
    IUnknown* outer_ = nullptr;  // the Xbox-ABI proxy, which owns a reference to this device
};

}  // namespace

HRESULT create_vulkan_device(const VulkanDeviceInfo& info, REFIID riid, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    auto* device = new Device(info);
    if (!device->ok()) {
        device->Release();
        return E_FAIL;
    }
    return hand_out(device, riid, out);
}

std::shared_ptr<const bootytrap::TileHeapAllocation> tile_heap(ID3D12Heap* heap, const bootytrap::VulkanContext& context,
                                                           bool image, std::uint32_t memory_types) {
    auto* object = Heap::from<Heap>(heap);
    return object ? object->tiles(context, image, memory_types) : nullptr;
}

ID3D12Resource* depth_twin(ID3D12Resource* resource, UINT plane) {
    const auto* object = Resource::from<Resource>(resource);
    return object ? object->twin(plane) : nullptr;
}

bool is_sparse_image(ID3D12Resource* resource) {
    const auto* object = Resource::from<Resource>(resource);
    return object && object->sparse_image();
}

void set_device_outer(ID3D12Device* device, IUnknown* outer) {
    Device* d = Device::from<Device>(device);
    if (!d) return;
    // A caller passes what create_device_proxy returned, which is the proxy's DXGI pointer when the title asked
    // for IDXGIDevice1: the device's outer identity is the proxy itself either way.
    if (void* proxy = rt::d3d12_xs::device_proxy_primary(outer)) outer = static_cast<IUnknown*>(proxy);
    d->set_outer(outer);
    // Second job, for an outer that is the Xbox-ABI proxy: its IDXGIDevice1::GetAdapter (d3d12_xs_device.h) hands
    // out this layer's adapter, the one create_dxgi_factory enumerates, so a title on the Vulkan device never gets
    // a host DXGI object from it.
    if (!rt::d3d12_xs::is_device_proxy(outer)) return;
    rt::d3d12_xs::set_device_adapter_provider(outer, [](ID3D12Device* real, REFIID riid, void** out) {
        IDXGIFactory1* factory = nullptr;
        HRESULT hr = create_dxgi_factory(real, __uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory));
        if (FAILED(hr)) return hr;
        IDXGIAdapter* adapter = nullptr;
        hr = factory->EnumAdapters(0, &adapter);
        factory->Release();
        if (FAILED(hr)) return hr;
        hr = adapter->QueryInterface(riid, out);
        adapter->Release();
        return hr;
    });
}

const RootArgumentLayout* root_signature_layout(ID3D12RootSignature* signature) {
    const RootSignature* s = RootSignature::from<RootSignature>(signature);
    return s ? &s->layout() : nullptr;
}

std::uint32_t root_table_descriptors(ID3D12RootSignature* signature, unsigned parameter) {
    const RootArgumentLayout* layout = signature ? root_signature_layout(signature) : nullptr;
    if (!layout || parameter >= layout->parameters.size()) return 0;
    const RootArgumentLayout::Parameter& p = layout->parameters[parameter];
    return p.type == rt::rootsig::ParamType::Table ? p.table_descriptors : 0;
}

namespace {
std::mutex g_upload_mutex;
std::uint8_t* g_upload_base = nullptr;
std::size_t g_upload_next = 0;
std::multimap<std::size_t, std::uint8_t*> g_upload_free;  // returned blocks by size
std::size_t g_upload_region = 0;  // what was found: 64 MiB, or less where the address space has no such range
}  // namespace

void* title_upload_block(std::size_t bytes) {
    bytes = (bytes + 0xffff) & ~std::size_t(0xffff);
    std::lock_guard lock(g_upload_mutex);
    if (const auto it = g_upload_free.lower_bound(bytes); it != g_upload_free.end()) {
        std::uint8_t* p = it->second;
        const std::size_t have = it->first;
        g_upload_free.erase(it);
        if (have > bytes) g_upload_free.emplace(have - bytes, p + bytes);
        return p;
    }
    if (!g_upload_base) {
        DeviceState* state = g_arena_state;
        if (!state || !state->window.size) return nullptr;
        // The highest free range in [floor, top), found by walking the address space.
        std::uint64_t largest = 0;
        const auto highest_free = [&](std::uint64_t floor, std::uint64_t top, std::size_t want) -> std::uint64_t {
            std::uint64_t best = 0;
            MEMORY_BASIC_INFORMATION mbi{};
            for (std::uint64_t at = floor; at < top;) {
                if (!VirtualQuery(reinterpret_cast<void*>(at), &mbi, sizeof(mbi))) break;
                const std::uint64_t base = reinterpret_cast<std::uint64_t>(mbi.BaseAddress);
                const std::uint64_t end = std::min<std::uint64_t>(base + mbi.RegionSize, top);
                if (mbi.State == MEM_FREE) {
                    const std::uint64_t start = (std::max(base, floor) + 0xffff) & ~0xffffull;
                    if (end > start) largest = std::max(largest, end - start);
                    if (end > start && end - start >= want) best = (end - want) & ~0xffffull;
                }
                if (end <= at) break;
                at = end;
            }
            return best;
        };
        // Above 4 GiB the window binds referenced CPU pages; the title reserves all of it in practice (sp67: no free
        // 64 MiB between 4 and 76 GiB). Below 4 GiB the arena copies referenced title memory to the same VA
        // (sync_title_arena), and the layer's own arena ranges are reserved in the address space, so a free range
        // there collides with nothing.
        const std::uint64_t high = std::max<std::uint64_t>(state->window.arena_bound, 0x100000000ull);
        // First where Wine puts it: any committed memory inside the window works, below 4 GiB through the arena's copy
        // of referenced title memory (sync_title_arena), above it through the window's CPU pages (sp71: a range the
        // walk below reported free could not be allocated, as Wine keeps reserved areas it shows as free).
        for (const std::size_t want : {std::size_t(16) << 20, std::size_t(4) << 20, std::size_t(1) << 20}) {
            void* p = VirtualAlloc(nullptr, want, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (!p) continue;
            const auto at = reinterpret_cast<std::uint64_t>(p);
            if (at >= 0x10000 && at + want <= state->window.size) {
                g_upload_base = static_cast<std::uint8_t*>(p);
                g_upload_region = want;
                break;
            }
            VirtualFree(p, 0, MEM_RELEASE);
        }
        // Smaller regions where the space is fragmented (sp68: no free 64 MiB below 4 GiB either); the BVH
        // builder asks for count * 40 bytes.
        for (const std::size_t want : {std::size_t(64) << 20, std::size_t(16) << 20, std::size_t(4) << 20,
                                       std::size_t(1) << 20}) {
            if (g_upload_base) break;
            std::uint64_t at = highest_free(high, state->window.size, want);
            if (!at) at = highest_free(0x10000ull, std::min<std::uint64_t>(state->arena.size, 0x100000000ull), want);
            if (!at) continue;
            g_upload_base = static_cast<std::uint8_t*>(
                VirtualAlloc(reinterpret_cast<void*>(at), want, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
            if (g_upload_base) {
                g_upload_region = want;
                break;
            }
        }
        if (!g_upload_base) {
            BT_WARN("d3d12", "console list upload memory: no free 1 MiB range below the window's end (0x%llx); the "
                    "largest free range seen is 0x%llx bytes\n", (unsigned long long)state->window.size,
                    (unsigned long long)largest);
            return nullptr;
        }
        BT_INFO("d3d12", "console list upload memory: %zu MiB at %p\n", g_upload_region >> 20, g_upload_base);
    }
    if (g_upload_next + bytes > g_upload_region) return nullptr;
    std::uint8_t* p = g_upload_base + g_upload_next;
    g_upload_next += bytes;
    return p;
}

// A title page the GPU writes in place (XboxBvhBuilder's rehydration and copies) seen by the GPU as itself, not as a
// window copy: the 2 MiB of XMem's persistent view of its section around it, imported as GPU memory
// (VK_EXT_external_memory_host), so the title's CPU reads see what the GPU wrote, as in the console's one memory (crash
// A: the game picks the BVHs to rehydrate by the header bit the GPU clears). Chunks stay imported; a failed one is not
// tried again.
bool import_title_page(void* section, std::uint64_t offset, std::uint64_t& memory, std::uint64_t& memory_offset) {
    DeviceState* state = g_arena_state;
    if (!state || !state->get_host_pointer_properties || !state->info.host_pointer_alignment) return false;
    constexpr std::uint64_t kChunk = 2ull << 20;
    std::uint64_t size = 0;
    auto* view = static_cast<std::uint8_t*>(rt::d3d12_xs::gpu_section_view(section, size));
    if (!view || offset >= size) return false;
    const std::uint64_t base = offset & ~(kChunk - 1);
    const std::uint64_t bytes = std::min(kChunk, size - base);
    static std::mutex mutex;
    static std::map<std::pair<void*, std::uint64_t>, VkDeviceMemory> chunks;
    std::lock_guard lock(mutex);
    const auto found = chunks.find({section, base});
    VkDeviceMemory got = found != chunks.end() ? found->second : VK_NULL_HANDLE;
    if (found == chunks.end()) {
        void* const host = view + base;
        const VkDeviceSize alignment = state->info.host_pointer_alignment;
        VkMemoryHostPointerPropertiesEXT properties{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
        const bool aligned = !((reinterpret_cast<std::uintptr_t>(host) | bytes) & (alignment - 1));
        const std::uint32_t types =
            aligned && state->get_host_pointer_properties(state->info.device,
                                                          VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host,
                                                          &properties) == VK_SUCCESS
                ? properties.memoryTypeBits & state->window.memory_types
                : 0;
        VkImportMemoryHostPointerInfoEXT import{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
        import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        import.pHostPointer = host;
        VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, &import};
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        for (const VkMemoryPropertyFlags want :
             {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
              VkMemoryPropertyFlags(0)}) {
            for (std::uint32_t i = 0; i < state->memory.memoryTypeCount && !got; ++i) {
                if (!(types & (1u << i)) || (state->memory.memoryTypes[i].propertyFlags & want) != want) continue;
                VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &flags};
                allocate.allocationSize = bytes;
                allocate.memoryTypeIndex = i;
                const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::host_import);
                if (state->context->vk.vkAllocateMemory(state->info.device, &allocate, nullptr, &got) != VK_SUCCESS)
                    got = VK_NULL_HANDLE;
            }
            if (got) break;
        }
        chunks[{section, base}] = got;
        static std::atomic<int> told{0};
        if (!got && told.fetch_add(1, std::memory_order_relaxed) < 8)
            BT_WARN("d3d12", "title page import failed: section %p + 0x%llx (%llu KiB, types 0x%x, aligned %d)\n",
                    section, (unsigned long long)base, (unsigned long long)(bytes >> 10), types, aligned ? 1 : 0);
        else if (got && (chunks.size() & (chunks.size() - 1)) == 0)
            BT_INFO("d3d12", "title pages the GPU writes, imported: %zu chunks of 2 MiB\n", chunks.size());
    }
    if (!got) return false;
    memory = reinterpret_cast<std::uint64_t>(got);
    memory_offset = offset - base;
    return true;
}

void release_title_upload_block(void* block, std::size_t bytes) {
    if (!block) return;
    bytes = (bytes + 0xffff) & ~std::size_t(0xffff);
    std::lock_guard lock(g_upload_mutex);
    g_upload_free.emplace(bytes, static_cast<std::uint8_t*>(block));
}

bool write_buffer_uav_at(const D3D12_UNORDERED_ACCESS_VIEW_DESC& desc, std::uint64_t va, std::uint64_t width,
                         D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    namespace g = bootytrap::gfx10;
    const PlacedWrite mirror{destination.ptr, kDescriptorSize};
    if (!destination.ptr || !va || desc.ViewDimension != D3D12_UAV_DIMENSION_BUFFER) return false;
    const D3D12_BUFFER_UAV& view = desc.Buffer;
    const bool structured = desc.Format == DXGI_FORMAT_UNKNOWN;
    const bool raw = desc.Format == DXGI_FORMAT_R32_TYPELESS && (view.Flags & D3D12_BUFFER_UAV_FLAG_RAW);
    const bool typed = !structured && !raw;
    std::uint32_t format_code = 0, element_bytes = 0;
    g::Swizzle channels = g::identity_swizzle;
    if (typed) {
        const Format mapped = vulkan_format(desc.Format, false);
        const auto* layout = mapped.format != VK_FORMAT_UNDEFINED && !mapped.typeless && !mapped.rgb96 &&
                                     !(view.Flags & D3D12_BUFFER_UAV_FLAG_RAW)
                                 ? bootytrap::uav_clear::layout(mapped.format)
                                 : nullptr;
        format_code = layout ? g::format_from_vulkan(mapped.format) : 0;
        if (!format_code || format_code >= 128) return false;
        element_bytes = layout->bytes;
        channels = g::format_swizzle(mapped.format);
    }
    const std::uint64_t unit = structured ? view.StructureByteStride : typed ? element_bytes : 4;
    if (!unit || unit > 0x3fff || (width && (view.FirstElement + view.NumElements) > width / unit)) return false;
    g::Buffer buffer{};
    buffer.address = va + view.FirstElement * unit;
    buffer.stride = structured || typed ? std::uint32_t(unit) : 0;
    buffer.num_records = std::uint32_t(structured || typed ? view.NumElements : std::uint64_t(view.NumElements) * 4);
    buffer.format = format_code;
    buffer.swizzle = channels;
    buffer.oob_select = typed ? g::OobSelect::structured
                              : structured ? g::OobSelect::structured_with_offset : g::OobSelect::raw;
    const g::BufferWords words = g::encode(buffer);
    std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
    std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
    return true;
}

bool stream_input_layout(const D3D12_PIPELINE_STATE_STREAM_DESC& desc, std::vector<D3D12_INPUT_ELEMENT_DESC>& elements,
                         std::vector<std::string>& names) {
    PipelineStream stream;
    if (FAILED(parse_pipeline_stream(desc, stream)) || stream.has_cs) return false;
    const D3D12_INPUT_LAYOUT_DESC& layout = stream.graphics.InputLayout;
    elements.assign(layout.pInputElementDescs, layout.pInputElementDescs + layout.NumElements);
    names.clear();
    for (const auto& e : elements) names.emplace_back(e.SemanticName ? e.SemanticName : "");
    return true;
}

std::string root_signature_summary(ID3D12RootSignature* signature, bool compute) {
    const RootArgumentLayout* layout = signature ? root_signature_layout(signature) : nullptr;
    if (!layout) return "no layout";
    std::string out = std::to_string(layout->parameters.size()) + " params:";
    for (std::size_t i = 0; i < layout->parameters.size(); ++i) {
        const auto& p = layout->parameters[i];
        const std::uint32_t at = compute ? p.compute_offset : p.user_offset;
        const char* kind = p.type == rt::rootsig::ParamType::Table ? "table"
                         : p.type == rt::rootsig::ParamType::Constants ? "constants" : "view";
        char part[96];
        std::snprintf(part, sizeof(part), " p%zu %s%s@%s%u", i, kind,
                      p.type == rt::rootsig::ParamType::Constants ? ("x" + std::to_string(p.constant_count)).c_str() : "",
                      at == rt::rootsig::kNoSgpr ? "spilled" : "s", at == rt::rootsig::kNoSgpr ? 0u : at);
        out += part;
    }
    return out;
}

std::uint32_t root_table_user_sgpr(ID3D12RootSignature* signature, unsigned parameter, bool compute) {
    const RootArgumentLayout* layout = signature ? root_signature_layout(signature) : nullptr;
    if (!layout || parameter >= layout->parameters.size()) return ~0u;
    const RootArgumentLayout::Parameter& p = layout->parameters[parameter];
    if (p.type != rt::rootsig::ParamType::Table) return ~0u;
    return compute ? p.compute_offset : p.user_offset;
}

namespace {
std::mutex g_table_extents_mutex;
std::unordered_map<std::uintptr_t, std::array<std::int32_t, 32>> g_table_extents;  // by pipeline id
}  // namespace

// What a pipeline's stages read of each user SGPR's table (ShaderEntry::table_bytes), merged: dynamic in any stage
// is dynamic, else the furthest. Not recorded when a present stage has no library entry or its index predates the
// field, so the console list keeps its fallback for that pipeline.
void note_table_extents(std::uintptr_t id, const std::vector<const bootytrap::ShaderEntry*>& entries) {
    std::array<std::int32_t, 32> merged{};
    for (const bootytrap::ShaderEntry* e : entries) {
        if (!e || !e->table_extents_known) return;
        for (std::size_t r = 0; r < merged.size(); ++r) {
            const std::int32_t v = e->table_bytes[r];
            if (merged[r] == bootytrap::ShaderEntry::kTableDynamic || v == bootytrap::ShaderEntry::kTableDynamic)
                merged[r] = bootytrap::ShaderEntry::kTableDynamic;
            else
                merged[r] = std::max(merged[r], v);
        }
    }
    std::lock_guard lock(g_table_extents_mutex);
    g_table_extents[id] = merged;
}

struct LocalSize {
    std::array<std::uint32_t, 3> size;
    bool thread_limit;
};
std::unordered_map<std::uintptr_t, LocalSize> g_local_sizes;  // by pipeline id, under the same mutex

void note_local_size(std::uintptr_t id, const std::array<std::uint32_t, 3>& size, bool thread_limit) {
    std::lock_guard lock(g_table_extents_mutex);
    g_local_sizes[id] = {size, thread_limit};
}

bool pipeline_pixel_side_effects(void* pipeline) {
    const PipelineState* ps = PipelineState::from<PipelineState>(static_cast<IUnknown*>(pipeline));
    return !ps || ps->pixel_side_effects();
}

std::string pipeline_depth_summary(void* pipeline) {
    const PipelineState* ps = PipelineState::from<PipelineState>(static_cast<IUnknown*>(pipeline));
    return ps ? ps->depth_summary() : std::string();
}

std::string pipeline_stage_names(void* pipeline) {
    const PipelineState* ps = PipelineState::from<PipelineState>(static_cast<IUnknown*>(pipeline));
    return ps ? ps->stage_names() : std::string();
}

bool pipeline_local_size(const void* pipeline, std::array<std::uint32_t, 3>& out, bool* thread_limit) {
    std::lock_guard lock(g_table_extents_mutex);
    const auto it = g_local_sizes.find(reinterpret_cast<std::uintptr_t>(pipeline));
    if (it == g_local_sizes.end()) return false;
    out = it->second.size;
    if (thread_limit) *thread_limit = it->second.thread_limit;
    return true;
}

void forget_table_extents(std::uintptr_t id) {
    std::lock_guard lock(g_table_extents_mutex);
    g_table_extents.erase(id);
    g_local_sizes.erase(id);
}

bool pipeline_table_extents(const void* pipeline, std::array<std::int32_t, 32>& out) {
    std::lock_guard lock(g_table_extents_mutex);
    const auto it = g_table_extents.find(reinterpret_cast<std::uintptr_t>(pipeline));
    if (it == g_table_extents.end()) return false;
    out = it->second;
    return true;
}

std::uintptr_t compute_pipeline_id(ID3D12PipelineState* pipeline) {
    const PipelineState* p = PipelineState::from<PipelineState>(pipeline);
    return p && p->compute() ? p->id() : 0;
}

void prefetch_compute_pipeline(ID3D12PipelineState* pipeline) {
    if (const PipelineState* p = PipelineState::from<PipelineState>(pipeline)) p->prefetch_compute();
}

std::uintptr_t graphics_pipeline_id(ID3D12PipelineState* pipeline) {
    const PipelineState* p = PipelineState::from<PipelineState>(pipeline);
    return p && p->graphics() ? p->id() : 0;
}

const std::vector<bootytrap::SubgroupRequest>* pipeline_subgroup_requests(ID3D12PipelineState* pipeline) {
    const PipelineState* p = PipelineState::from<PipelineState>(pipeline);
    return p && (p->compute() || p->graphics()) ? &p->subgroup_requests() : nullptr;
}

VkImage vulkan_image(ID3D12Resource* resource) {
    const Resource* r = Resource::from<Resource>(resource);
    return r ? r->image() : VK_NULL_HANDLE;
}

VkMemoryPropertyFlags vulkan_memory_flags(ID3D12Resource* resource) {
    const Resource* r = Resource::from<Resource>(resource);
    return r ? r->memory_flags() : 0;
}

VkBuffer vulkan_buffer(ID3D12Resource* resource) {
    const Resource* r = Resource::from<Resource>(resource);
    return r ? r->buffer() : VK_NULL_HANDLE;
}

const VulkanDeviceInfo* vulkan_device_info(ID3D12Device* device) {
    if (!device) return nullptr;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (auto* d = Device::from<Device>(real ? real : device)) return &d->state().info;
    return nullptr;
}

HRESULT create_buffer_at_host_address(ID3D12Device* device, void* address, const D3D12_RESOURCE_DESC& desc,
                                      REFIID riid, void** out) {
    if (out) *out = nullptr;
    if (!device || !out) return E_POINTER;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    auto* d = Device::from<Device>(real ? real : device);
    if (!d) return E_NOTIMPL;
    return d->create_at_host_address(address, desc, riid, out);
}

// A layer texture's console address (Resource::set_title_va), for device slot 127's committed textures.
void set_resource_title_va(ID3D12Resource* resource, std::uint64_t va) {
    if (auto* r = Resource::from<Resource>(resource)) r->set_title_va(va);
}

bool device_supports_ray_tracing(ID3D12Device* device) {
    if (!device) return false;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (auto* d = Device::from<Device>(real ? real : device)) return d->context().ray_tracing_supported();
    return false;
}

VkAccelerationStructureKHR vulkan_acceleration_structure(ID3D12Device* device, D3D12_GPU_VIRTUAL_ADDRESS va) {
    if (!device || !va) return VK_NULL_HANDLE;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (auto* d = Device::from<Device>(real ? real : device))
        return d->context().resolve_acceleration_structure(va);
    return VK_NULL_HANDLE;
}

bool color_resolve_format_is_integer(DXGI_FORMAT format) {
    return DeviceState::numeric_class(vulkan_format(format, false).format) != 0;
}

bool color_resolve_format_matches(DXGI_FORMAT format, ID3D12Resource* dst, ID3D12Resource* src) {
    if (!dst || !src) return false;
    const Format requested = vulkan_format(format, false);
    if (requested.typeless || requested.rgb96 || requested.aspects != VK_IMAGE_ASPECT_COLOR_BIT) return false;
    if (DeviceState::numeric_class(requested.format) != 0) return false;  // D3D12 resolves no integer format
    const auto matches = [&](ID3D12Resource* resource) {
        const D3D12_RESOURCE_DESC desc = resource->GetDesc();
        return vulkan_format(desc.Format, desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL).format ==
               requested.format;
    };
    return matches(dst) && matches(src);
}

bool depth_stencil_resolve_supported(DXGI_FORMAT format, ID3D12Resource* dst, UINT dst_subresource, UINT x, UINT y,
                                     ID3D12Resource* src, UINT src_subresource, const D3D12_RECT* rect,
                                     D3D12_RESOLVE_MODE mode) {
    const Resource* d = Resource::from<Resource>(dst);
    const Resource* s = Resource::from<Resource>(src);
    if (!d || !s) return false;
    // The format names the depth format, or one plane by its shader-resource format. Measured on the PC runtime
    // (RTX 5070 and WARP): Close fails for AVERAGE with the depth format or a stencil plane; the depth plane's
    // own format (R32_FLOAT, R24_UNORM_X8_TYPELESS) takes AVERAGE as well as MIN and MAX.
    DXGI_FORMAT family = format;
    int named_plane = -1;  // -1: any plane of the depth format
    switch (format) {
    case DXGI_FORMAT_R32_FLOAT: family = DXGI_FORMAT_D32_FLOAT, named_plane = 0; break;
    case DXGI_FORMAT_R24_UNORM_X8_TYPELESS: family = DXGI_FORMAT_D24_UNORM_S8_UINT, named_plane = 0; break;
    case DXGI_FORMAT_X24_TYPELESS_G8_UINT: family = DXGI_FORMAT_D24_UNORM_S8_UINT, named_plane = 1; break;
    case kXboxR16X8: family = kXboxD16S8, named_plane = 0; break;
    case kXboxX16G8: family = kXboxD16S8, named_plane = 1; break;
    case kXboxD16S8: family = kXboxD16S8; break;
    case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS: family = DXGI_FORMAT_D32_FLOAT_S8X24_UINT, named_plane = 0; break;
    case DXGI_FORMAT_X32_TYPELESS_G8X24_UINT: family = DXGI_FORMAT_D32_FLOAT_S8X24_UINT, named_plane = 1; break;
    default: break;
    }
    const Format requested = vulkan_format(family, true);
    if (requested.typeless || !(requested.aspects & VK_IMAGE_ASPECT_DEPTH_BIT)) return false;
    // The plane a subresource index names (0 depth, 1 stencil), or -1.
    const auto plane = [&](const Resource* r, UINT subresource) {
        const D3D12_RESOURCE_DESC& desc = r->desc();
        if (!(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) ||
            vulkan_format(desc.Format, true).format != requested.format)
            return -1;
        const UINT planes = (requested.aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? 2 : 1;
        const UINT per_plane = UINT(desc.MipLevels) * desc.DepthOrArraySize;
        return per_plane && subresource / per_plane < planes ? int(subresource / per_plane) : -1;
    };
    const int resolved = plane(d, dst_subresource);
    if (resolved < 0 || resolved != plane(s, src_subresource) || (named_plane >= 0 && resolved != named_plane) ||
        s->desc().SampleDesc.Count <= 1 || d->desc().SampleDesc.Count != 1)
        return false;
    VkResolveModeFlagBits wanted = VK_RESOLVE_MODE_MIN_BIT;
    if (mode == D3D12_RESOLVE_MODE_MAX) wanted = VK_RESOLVE_MODE_MAX_BIT;
    else if (mode == D3D12_RESOLVE_MODE_AVERAGE && named_plane == 0) wanted = VK_RESOLVE_MODE_AVERAGE_BIT;
    else if (mode != D3D12_RESOLVE_MODE_MIN) return false;
    // The rendering scope that replays it resolves pixels in place (vulkan_replay.h).
    if (rect ? (LONG(x) != rect->left || LONG(y) != rect->top) : (x || y)) return false;
    const DeviceState& state = d->device_state();
    return (resolved ? state.stencil_resolve_modes : state.depth_resolve_modes) & wanted;
}

std::uint32_t device_max_push_constants_size(ID3D12Device* device) {
    if (!device) return 0;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    if (auto* d = Device::from<Device>(real)) return d->info().max_push_constants_size;
    return 0;
}

bool device_push_constants_need_fallback(ID3D12Device* device) {
    if (!device) return false;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    if (auto* d = Device::from<Device>(real)) return d->info().push_constants_need_fallback;
    return false;
}

bool device_upload_in_vram(ID3D12Device* device) {
    if (!device) return false;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    if (auto* d = Device::from<Device>(real)) return d->upload_in_vram();
    return false;
}

bool device_sparse_buffer_tiles(ID3D12Device* device) {
    const Device* d = Device::from<Device>(device);
    return d && d->state().sparse_buffer_memory_types != 0;
}

void set_descriptor_heap_placement(DescriptorHeapPlacement placement) {
    g_heap_placement.store(placement, std::memory_order_release);
}

// DEBUG, uncommitted: the title-side bytes of a placed heap at arena VA `va` (what sync_placed_descriptor_heaps copies
// from), and the heap's arena range; false when no placed heap covers it.
bool diag_read_placed_title(std::uint64_t va, void* out, std::size_t bytes, std::uint64_t* heap_va, std::uint64_t* heap_bytes,
                            const void** title) {
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped) return false;
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        const std::uint64_t start = std::uint64_t(h.arena - state->arena.mapped);
        if (va < start || va + bytes > start + h.bytes) continue;
        std::memcpy(out, h.cpu + (va - start), bytes);
        *heap_va = start;
        *heap_bytes = h.bytes;
        *title = h.cpu;
        return true;
    }
    return false;
}

void sync_table_descriptors(std::uint64_t table, std::uint32_t count) {
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped || !table || !count) return;
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        const std::uint64_t start = std::uint64_t(h.arena - state->arena.mapped);
        if (table < start || table >= start + h.bytes) continue;
        if (h.direct) return;  // the GPU reads the title's bytes there
        const std::size_t offset = std::size_t(table - start);
        const std::size_t end =
            offset + std::size_t(std::min<std::uint64_t>(std::uint64_t(count) * descriptor_size, h.bytes - offset));
        // Only the descriptors that changed since the last write reach the BAR, in runs (sp213: the whole tables
        // of every submit were rewritten, a third of the submit thread in the world)
        std::uint8_t* shadow = h.shadow.get();
        static auto& compared = bootytrap::stats::named("table_descriptors.compared_bytes");
        static auto& written = bootytrap::stats::named("table_descriptors.written_bytes");
        static auto& calls = bootytrap::stats::named("table_descriptors.calls");
        static auto& widest = bootytrap::stats::named("table_descriptors.widest_bytes");
        compared.fetch_add(std::int64_t(end - offset), std::memory_order_relaxed);
        calls.fetch_add(1, std::memory_order_relaxed);
        for (std::int64_t w = widest.load(std::memory_order_relaxed); std::int64_t(end - offset) > w &&
             !widest.compare_exchange_weak(w, std::int64_t(end - offset), std::memory_order_relaxed);) {}
        for (std::size_t at = offset; at < end;) {
            const std::size_t n = std::min<std::size_t>(descriptor_size, end - at);
            if (!std::memcmp(h.cpu + at, shadow + at, n)) {
                at += n;
                continue;
            }
            std::size_t run = at + n;
            while (run < end) {
                const std::size_t m = std::min<std::size_t>(descriptor_size, end - run);
                if (!std::memcmp(h.cpu + run, shadow + run, m)) break;
                run += m;
            }
            std::memcpy(h.arena + at, h.cpu + at, run - at);
            std::memcpy(shadow + at, h.cpu + at, run - at);
            written.fetch_add(std::int64_t(run - at), std::memory_order_relaxed);
            at = run;
        }
        return;
    }
}

void diff_placed_heaps() {
    if constexpr (!BT_DEBUG_ON) return;
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_HEAP_DIFF");
        return v && *v && *v != '0';
    }();
    static std::atomic<std::uint32_t> submits{0};
    if (!on || submits.fetch_add(1, std::memory_order_relaxed) % 300) return;
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped) return;
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        std::size_t links = 0, other = 0, shown = 0;
        std::map<std::size_t, std::size_t> per_mib;
        for (std::size_t at = 0; at + kDescriptorSize <= h.bytes; at += kDescriptorSize) {
            if (!std::memcmp(h.cpu + at, h.arena + at, kDescriptorSize)) continue;
            // the title's free list keeps the next index in a free slot's first dword (0x1455ac240, 0x144fb0580)
            if (!std::memcmp(h.cpu + at + 4, h.arena + at + 4, kDescriptorSize - 4)) {
                ++links;
                continue;
            }
            ++other;
            ++per_mib[at >> 20];
            if (shown++ < 4) {
                std::uint32_t t[8], a[8];
                std::memcpy(t, h.cpu + at, sizeof t);
                std::memcpy(a, h.arena + at, sizeof a);
                BT_DEBUG("d3d12", "heap diff: heap %p slot %zu title %08x %08x %08x %08x %08x %08x %08x %08x arena "
                         "%08x %08x %08x %08x %08x %08x %08x %08x\n", static_cast<const void*>(h.cpu),
                         at / kDescriptorSize, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], a[0], a[1], a[2], a[3],
                         a[4], a[5], a[6], a[7]);
            }
        }
        std::string buckets;
        for (const auto& [mib, n] : per_mib) buckets += " " + std::to_string(mib) + "M:" + std::to_string(n);
        BT_DEBUG("d3d12", "heap diff: heap %p (%zu MiB) submit %u: %zu slots differ, %zu free-list links;%s\n",
                 static_cast<const void*>(h.cpu), h.bytes >> 20, submits.load(), other, links, buckets.c_str());
    }
}

std::uint64_t device_arena_size(ID3D12Device* device) {
    if (!device) return 0;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    if (!real) real = device;
    const Device* d = Device::from<Device>(real);
    return d ? d->state().arena.size : 0;
}

namespace {
const bootytrap::BindlessSet* bindless_of(ID3D12Device* device) {
    if (!device) return nullptr;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    const Device* d = Device::from<Device>(real ? real : device);
    return d ? d->bindless() : nullptr;
}
} // namespace

VkDescriptorSet bindless_set(ID3D12Device* device) {
    const bootytrap::BindlessSet* set = bindless_of(device);
    return set ? set->set() : VK_NULL_HANDLE;
}

BindlessStats bindless_stats(ID3D12Device* device) {
    BindlessStats stats;
    if (!device) return stats;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    const Device* d = Device::from<Device>(real ? real : device);
    if (!d || !d->bindless()) return stats;
    stats.generations_made = d->bindless()->generations_made();
    stats.retired_pending = d->bindless()->retired_count();
    stats.device_idle_waits = d->state().bindless_idle_waits.load(std::memory_order_relaxed);
    return stats;
}

VkDescriptorSetLayout bindless_set_layout(ID3D12Device* device) {
    const bootytrap::BindlessSet* set = bindless_of(device);
    return set ? set->layout() : VK_NULL_HANDLE;
}

std::uint32_t bindless_hash_lookup(ID3D12Device* device, const std::uint32_t (&key)[8]) {
    const bootytrap::BindlessSet* set = bindless_of(device);
    return set ? set->table().lookup(key) : 0;
}

BindlessRoom bindless_room(ID3D12Device* device) {
    const bootytrap::BindlessSet* set = bindless_of(device);
    if (!set) return {};
    return {set->free_images(bootytrap::ImageDimension::dim_2d), set->free_samplers()};
}

WindowPresenter::WindowPresenter(IUnknown* device, std::unique_ptr<bootytrap::VulkanPresenter> presenter)
    : device_(device), presenter_(std::move(presenter)) {
    device_->AddRef();
}

WindowPresenter::~WindowPresenter() {
    presenter_.reset();  // before the device it runs on
    device_->Release();
}

namespace {
HRESULT present_result(VkResult result) {
    if (result == VK_SUCCESS) return S_OK;
    BT_WARN("d3d12", "present failed (VkResult %d)\n", int(result));
    if (result == VK_ERROR_DEVICE_LOST) return DXGI_ERROR_DEVICE_REMOVED;
    if (result == VK_ERROR_FORMAT_NOT_SUPPORTED) return DXGI_ERROR_UNSUPPORTED;
    return E_FAIL;
}
}  // namespace

HRESULT WindowPresenter::present(ID3D12Resource* back_buffer, UINT sync_interval, const D3D12_RECT* src_rect,
                                 bool tear) {
    if (!back_buffer) return E_INVALIDARG;
    const bootytrap::PresentRect rect = src_rect ? bootytrap::PresentRect{src_rect->left, src_rect->top, src_rect->right,
                                                                       src_rect->bottom}
                                               : bootytrap::PresentRect{};
    return present_result(presenter_->present(resource_id(back_buffer), sync_interval > 0, src_rect ? &rect : nullptr,
                                              tear));
}

bool WindowPresenter::tear_supported() const { return presenter_->tear_supported(); }
bool WindowPresenter::last_present_tore() const { return presenter_->last_present_tore(); }
std::uint64_t WindowPresenter::tear_presents() const { return presenter_->tear_presents(); }

HRESULT WindowPresenter::present_blank(UINT sync_interval) {
    return present_result(presenter_->present_blank(sync_interval > 0));
}

HRESULT WindowPresenter::present_planes(const bootytrap::PresentPlanes& planes, UINT sync_interval, bool tear) {
    return present_result(presenter_->present_planes(planes, sync_interval > 0, tear));
}

bool WindowPresenter::hdr_active() const { return presenter_->hdr_active(); }
void WindowPresenter::force_hdr_encoding(bool on) { presenter_->force_hdr_encoding(on); }
std::uint64_t WindowPresenter::composed_presents() const { return presenter_->composed_presents(); }

// DISPLAYCONFIG_SDR_WHITE_LEVEL.SDRWhiteLevel is the white level in units of 80/1000 nits: 1000 is 80 nits (the scRGB 1.0),
// 2500 is 200 nits (MS Learn, DISPLAYCONFIG_SDR_WHITE_LEVEL). Zero is not a level.
float sdr_white_nits_from_level(unsigned long level) { return float(level) / 1000.0f * 80.0f; }

float WindowPresenter::display_sdr_white_nits() const {
    if (!window_) return 0.0f;
    // The GDI name of the monitor the window is on, matched to a display path's source, whose target has the setting.
    MONITORINFOEXW monitor{};
    monitor.cbSize = sizeof(monitor);
    if (!GetMonitorInfoW(MonitorFromWindow(window_, MONITOR_DEFAULTTONEAREST), &monitor)) return 0.0f;
    // The active configuration can change between the size query and the read (a hot-plug): ERROR_INSUFFICIENT_BUFFER asks
    // for the sizes again (the pattern Microsoft documents for QueryDisplayConfig).
    UINT32 path_count = 0, mode_count = 0;
    std::vector<DISPLAYCONFIG_PATH_INFO> paths;
    std::vector<DISPLAYCONFIG_MODE_INFO> modes;
    LONG status = ERROR_INSUFFICIENT_BUFFER;
    for (int attempt = 0; attempt < 8 && status == ERROR_INSUFFICIENT_BUFFER; ++attempt) {
        if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &path_count, &mode_count) != ERROR_SUCCESS) return 0.0f;
        paths.assign(path_count, {});
        modes.assign(mode_count, {});
        status = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &path_count, paths.data(), &mode_count, modes.data(), nullptr);
    }
    if (status != ERROR_SUCCESS) return 0.0f;  // the caller keeps the last good value
    for (UINT32 i = 0; i < path_count; ++i) {
        DISPLAYCONFIG_SOURCE_DEVICE_NAME source{};
        source.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, sizeof(source), paths[i].sourceInfo.adapterId,
                        paths[i].sourceInfo.id};
        if (DisplayConfigGetDeviceInfo(&source.header) != ERROR_SUCCESS ||
            std::wcscmp(source.viewGdiDeviceName, monitor.szDevice) != 0)
            continue;
        DISPLAYCONFIG_SDR_WHITE_LEVEL level{};
        level.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, sizeof(level), paths[i].targetInfo.adapterId,
                        paths[i].targetInfo.id};
        if (DisplayConfigGetDeviceInfo(&level.header) != ERROR_SUCCESS || level.SDRWhiteLevel == 0) return 0.0f;
        return sdr_white_nits_from_level(level.SDRWhiteLevel);
    }
    return 0.0f;
}

bool WindowPresenter::enable_capture() { return presenter_->enable_capture(); }

void WindowPresenter::set_abort(std::function<bool()> abort) { presenter_->set_abort(std::move(abort)); }

bool WindowPresenter::read_back(std::vector<std::uint8_t>& pixels, VkExtent2D* extent, VkFormat* format) {
    return presenter_->read_back(pixels, extent, format);
}

VkExtent2D WindowPresenter::extent() const { return presenter_->extent(); }
std::uint64_t WindowPresenter::presented() const { return presenter_->presented(); }

bool device_has_swapchain_colorspace(ID3D12Device* device) {
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    return d && d->state().info.swapchain_colorspace;
}

std::unique_ptr<WindowPresenter> create_window_presenter(ID3D12Device* device, HWND window) {
    // A title holds the Xbox-ABI proxy, not the layer's device: look behind it, as the helpers above do.
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    if (device && !d)
        BT_INFO("d3d12", "create_window_presenter: %p is neither the Xbox device proxy nor a device of "
                             "this layer; no presenter\n",
                     static_cast<void*>(device));
    if (!d || !window) return nullptr;
    const VulkanDeviceInfo& info = d->state().info;
    if (!info.presentation) {
        BT_INFO("d3d12", "the Vulkan device was created without presentation support\n");
        return nullptr;
    }
    const auto create_surface = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
        info.get_instance_proc(info.instance, "vkCreateWin32SurfaceKHR"));
    if (!create_surface) return nullptr;
    VkWin32SurfaceCreateInfoKHR surface_info{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    surface_info.hinstance = GetModuleHandleW(nullptr);
    surface_info.hwnd = window;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (create_surface(info.instance, &surface_info, nullptr, &surface) != VK_SUCCESS) return nullptr;
    // BOOTYTRAP_PRESENT_NO_TEAR=1 keeps the swapchain FIFO-only (ImmediateThresholdPercent then does nothing).
    // Any non-empty value other than "0" turns it off.
    bool tear_allowed = true;
    {
        char* value = nullptr;
        std::size_t length = 0;
        if (_dupenv_s(&value, &length, "BOOTYTRAP_PRESENT_NO_TEAR") == 0 && value) {
            tear_allowed = value[0] == '\0' || std::strcmp(value, "0") == 0;
            std::free(value);
        }
    }
    auto presenter = std::make_unique<bootytrap::VulkanPresenter>(*d->state().context, info.get_instance_proc,
                                                                info.instance, info.physical, info.queue,
                                                                info.queue_family, surface,  // owns the surface
                                                                info.swapchain_maintenance1 && tear_allowed,
                                                                [window]() -> VkExtent2D {
                                                                    RECT r{};
                                                                    if (GetClientRect(window, &r)) {
                                                                        return {static_cast<uint32_t>(r.right - r.left),
                                                                                static_cast<uint32_t>(r.bottom - r.top)};
                                                                    }
                                                                    return {0, 0};
                                                                },
                                                                [create_surface, hinstance = GetModuleHandleW(nullptr),
                                                                 hwnd = window, instance = info.instance]() -> VkSurfaceKHR {
                                                                    // A lost surface (display gone) is remade for the
                                                                    // same window; VulkanSwapchain never retained the
                                                                    // hwnd, this callback does.
                                                                    VkWin32SurfaceCreateInfoKHR surface_info{
                                                                        VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
                                                                    surface_info.hinstance = hinstance;
                                                                    surface_info.hwnd = hwnd;
                                                                    VkSurfaceKHR made = VK_NULL_HANDLE;
                                                                    if (create_surface(instance, &surface_info, nullptr,
                                                                                       &made) != VK_SUCCESS)
                                                                        return VK_NULL_HANDLE;
                                                                    return made;
                                                                });
    if (!presenter->ok()) {
        BT_WARN("d3d12", "cannot present to this window from the device's queue family\n");
        return nullptr;
    }
    auto window_presenter = std::make_unique<WindowPresenter>(d->holder(), std::move(presenter));
    window_presenter->set_window(window);
    return window_presenter;
}

HRESULT register_samplers(ID3D12Device* device, std::span<const bootytrap::gfx10::SamplerWords> samplers) {
    if (!device) return E_INVALIDARG;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    if (!d) return E_INVALIDARG;
    bool all = true;
    for (const bootytrap::gfx10::SamplerWords& words : samplers) all = d->bind_sampler(words) && all;
    return all ? S_OK : E_FAIL;
}

HRESULT create_dxgi_factory(ID3D12Device* device, REFIID riid, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!device) return E_INVALIDARG;
    ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
    Device* d = Device::from<Device>(real ? real : device);
    if (!d) return E_INVALIDARG;
    const auto& i = d->info();
    const auto gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(i.get_instance_proc(i.instance, "vkGetDeviceProcAddr"));
    if (!gdpa) return E_FAIL;
    return rt::dxgi::create_factory(d->context(), i.get_instance_proc, i.instance, i.physical, gdpa, i.queue,
                                    i.queue_family, riid, out);
}

// Creates its own Vulkan instance and a Vulkan 1.3 device, or a 1.2 device with VK_KHR_dynamic_rendering and
// VK_KHR_synchronization2 (vulkan13_features.h). BOOTYTRAP_VK_VALIDATION=1 adds VK_LAYER_KHRONOS_validation.
namespace {

// The Vulkan instance, device and queues the standalone device runs on, without the D3D12 device object.
HRESULT build_vulkan_core(QueueTestSettings queue_test_settings, VulkanDeviceInfo& core_info, OwnedRuntime& core_owned) {
    static const HMODULE library = LoadLibraryA("vulkan-1.dll");
    const auto get = library ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(
                                   reinterpret_cast<void*>(GetProcAddress(library, "vkGetInstanceProcAddr")))
                             : nullptr;
    if (!get) {
        BT_INFO("d3d12", "vulkan-1.dll not found\n");
        return E_FAIL;
    }
    const auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(get(nullptr, "vkCreateInstance"));
    const auto enum_inst_exts = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        get(nullptr, "vkEnumerateInstanceExtensionProperties"));
    std::vector<const char*> inst_exts;
    bool surface_maintenance1_khr = false, surface_maintenance1_ext = false;  // enabled on the instance
    bool swapchain_colorspace_enabled = false;  // VK_EXT_swapchain_colorspace on the instance
    if (enum_inst_exts) {
        std::uint32_t ext_cnt = 0;
        enum_inst_exts(nullptr, &ext_cnt, nullptr);
        std::vector<VkExtensionProperties> available(ext_cnt);
        enum_inst_exts(nullptr, &ext_cnt, available.data());
        bool has_surface = false, has_win32 = false, has_caps2 = false;
        for (const auto& e : available) {
            if (!std::strcmp(e.extensionName, VK_KHR_SURFACE_EXTENSION_NAME)) has_surface = true;
            if (!std::strcmp(e.extensionName, VK_KHR_WIN32_SURFACE_EXTENSION_NAME)) has_win32 = true;
            if (!std::strcmp(e.extensionName, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME)) has_caps2 = true;
            if (!std::strcmp(e.extensionName, "VK_KHR_surface_maintenance1")) surface_maintenance1_khr = true;
            if (!std::strcmp(e.extensionName, "VK_EXT_surface_maintenance1")) surface_maintenance1_ext = true;
        }
        if (has_surface && has_win32) {
            inst_exts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
            inst_exts.push_back(VK_KHR_WIN32_SURFACE_EXTENSION_NAME);
            // Lists the HDR10 (ST.2084) surface formats, which a PresentX plane in HDR10 can use (xbox_present.h); without it
            // the surface only offers sRGB-nonlinear ones.
            for (const auto& e : available)
                if (!std::strcmp(e.extensionName, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)) {
                    inst_exts.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
                    swapchain_colorspace_enabled = true;
                    break;
                }
            // The surface half of VK_*_swapchain_maintenance1 (the present modes a swapchain can switch between).
            if (has_caps2 && (surface_maintenance1_khr || surface_maintenance1_ext)) {
                inst_exts.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
                if (surface_maintenance1_khr) inst_exts.push_back("VK_KHR_surface_maintenance1");
                if (surface_maintenance1_ext) inst_exts.push_back("VK_EXT_surface_maintenance1");
            } else {
                surface_maintenance1_khr = surface_maintenance1_ext = false;
            }
        } else {
            surface_maintenance1_khr = surface_maintenance1_ext = false;
        }
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "gta6rt";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const VkValidationFeatureEnableEXT sync_validation = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
    VkValidationFeaturesEXT validation_features{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    validation_features.enabledValidationFeatureCount = 1;
    validation_features.pEnabledValidationFeatures = &sync_validation;
    char validation[8] = {};
    size_t length = 0;
    if (getenv_s(&length, validation, "BOOTYTRAP_VK_VALIDATION") == 0 && length > 1 && validation[0] != '0') {
        // Ask for the layer only when the loader lists it, and say so when it does not: an instance that cannot be
        // made because of a missing layer left the caller with "Vulkan unavailable" and no hint that validation was
        // the cause. Wine does not list the Linux loader's layers to the program and refuses an explicit request for
        // one, so there only VK_INSTANCE_LAYERS (which Wine keeps out of the program's environment) loads it.
        bool layer_listed = false;
        if (const auto enumerate_layers = reinterpret_cast<PFN_vkEnumerateInstanceLayerProperties>(
                get(nullptr, "vkEnumerateInstanceLayerProperties"))) {
            std::uint32_t layer_count = 0;
            enumerate_layers(&layer_count, nullptr);
            std::vector<VkLayerProperties> layers(layer_count);
            if (layer_count && enumerate_layers(&layer_count, layers.data()) >= VK_SUCCESS)
                for (std::uint32_t i = 0; i < layer_count; ++i)
                    layer_listed = layer_listed || std::strcmp(layers[i].layerName, layer) == 0;
        }
        if (layer_listed) {
            instance_info.pNext = &validation_features;
            instance_info.enabledLayerCount = 1;
            instance_info.ppEnabledLayerNames = &layer;
        } else {
            BT_INFO("d3d12", "BOOTYTRAP_VK_VALIDATION is set but %s is not listed by the Vulkan loader "
                         "(install the Vulkan SDK; under Wine set VK_INSTANCE_LAYERS=%s instead)\n",
                         layer, layer);
            return E_FAIL;
        }
    }
    // VK_EXT_debug_utils when the loader has it, for the game's debug markers (PIX events) in RenderDoc and the like.
    const char* debug_utils = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    bool has_debug_utils = false;
    if (const auto enumerate = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
            get(nullptr, "vkEnumerateInstanceExtensionProperties"))) {
        std::uint32_t extension_count = 0;
        enumerate(nullptr, &extension_count, nullptr);
        std::vector<VkExtensionProperties> extensions(extension_count);
        enumerate(nullptr, &extension_count, extensions.data());
        for (const auto& e : extensions) has_debug_utils = has_debug_utils || std::strcmp(e.extensionName, debug_utils) == 0;
    }
    // One list: the surface extensions above (for DXGI presentation) and debug utils both go on the instance.
    const bool instance_has_surface = !inst_exts.empty();
    if (has_debug_utils) inst_exts.push_back(debug_utils);
    instance_info.enabledExtensionCount = static_cast<std::uint32_t>(inst_exts.size());
    instance_info.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();
    OwnedRuntime owned{};
    if (create_instance(&instance_info, nullptr, &owned.instance) != VK_SUCCESS) {
        BT_WARN("d3d12", "vkCreateInstance (Vulkan 1.3) failed\n");
        return E_FAIL;
    }
    owned.destroy_instance = reinterpret_cast<PFN_vkDestroyInstance>(get(owned.instance, "vkDestroyInstance"));
    const auto fail = [&](const char* why) {
        BT_INFO("d3d12", "%s\n", why);
        owned.destroy_instance(owned.instance, nullptr);
        return E_FAIL;
    };

#define BOOTYTRAP_INSTANCE(name) const auto name = reinterpret_cast<PFN_##name>(get(owned.instance, #name))
    BOOTYTRAP_INSTANCE(vkEnumeratePhysicalDevices);
    BOOTYTRAP_INSTANCE(vkGetPhysicalDeviceProperties);
    BOOTYTRAP_INSTANCE(vkGetPhysicalDeviceQueueFamilyProperties);
    BOOTYTRAP_INSTANCE(vkGetPhysicalDeviceFeatures2);
    BOOTYTRAP_INSTANCE(vkGetPhysicalDeviceFormatProperties);
    BOOTYTRAP_INSTANCE(vkGetPhysicalDeviceMemoryProperties);
    BOOTYTRAP_INSTANCE(vkGetPhysicalDeviceProperties2);
    BOOTYTRAP_INSTANCE(vkEnumerateDeviceExtensionProperties);
    BOOTYTRAP_INSTANCE(vkCreateDevice);
    BOOTYTRAP_INSTANCE(vkGetDeviceProcAddr);
#undef BOOTYTRAP_INSTANCE
    std::uint32_t count = 0;
    vkEnumeratePhysicalDevices(owned.instance, &count, nullptr);
    std::vector<VkPhysicalDevice> physicals(count);
    vkEnumeratePhysicalDevices(owned.instance, &count, physicals.data());
    VulkanDeviceInfo info{};
    info.get_instance_proc = get;
    info.instance = owned.instance;
    info.separate_depth_stencil_layouts = true;
    info.debug_utils = has_debug_utils;
    VkPhysicalDeviceProperties chosen{};
    bool chosen_bc = false;
    VkPhysicalDeviceFeatures chosen_features{};
    VkPhysicalDeviceVulkan12Features chosen12{};
    bool chosen_draw_params = false;
    bootytrap::Vulkan13Features v13, candidate13;
    // The first usable device of the highest vulkan_device_rank: a native driver over Microsoft's Dozen (which says
    // it is a discrete GPU, #915), then discrete over integrated; the test harnesses (vk_device_pick.h) pick the same.
    int chosen_rank = -1;
    for (VkPhysicalDevice candidate : physicals) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(candidate, &props);
        if (!bootytrap::vulkan_device_wanted(props.deviceName)) continue;
        candidate13.query(candidate, props.apiVersion, vkGetPhysicalDeviceFeatures2);
        if (!candidate13.usable()) continue;
        VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
        VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f11};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f12};
        vkGetPhysicalDeviceFeatures2(candidate, &features);
        const bool bc = features.features.textureCompressionBC;
        const bool draw_params = f11.shaderDrawParameters;
        if (!f12.timelineSemaphore || !f12.separateDepthStencilLayouts || !f12.bufferDeviceAddress) continue;
        std::uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
        for (std::uint32_t i = 0; i < family_count; ++i) {
            if (!(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            if (const int rank = bootytrap::vulkan_device_rank(static_cast<int>(props.deviceType), props.vendorID);
                rank > chosen_rank) {
                chosen_rank = rank;
                info.physical = candidate;
                info.queue_family = i;
                chosen = props;
                chosen_bc = bc;
                chosen_features = features.features;
                chosen12 = f12;
                chosen_draw_params = draw_params;
                v13.choose(candidate13);
            }
            break;
        }
    }
    if (!info.physical)
        return fail(bootytrap::vulkan_device_filter().empty()
                        ? "no Vulkan 1.3 GPU with dynamicRendering, synchronization2, shaderDemoteToHelperInvocation, "
                          "timelineSemaphore and separateDepthStencilLayouts"
                        : "no GPU named by BOOTYTRAP_VK_DEVICE has Vulkan 1.3 with dynamicRendering, synchronization2, "
                          "shaderDemoteToHelperInvocation, timelineSemaphore and separateDepthStencilLayouts");

    // VK_EXT_conditional_rendering for SetPredication, VK_KHR_swapchain for DXGI presentation, and optional
    // VK_KHR_acceleration_structure + VK_KHR_ray_query for hardware BVH builds (BLAS + TLAS).
    VkPhysicalDeviceConditionalRenderingFeaturesEXT conditional{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
    bool has_swapchain = false;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR rq_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceMeshShaderFeaturesEXT mesh_features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT};
    bool has_gpl = false, has_pipeline_library = false;
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT image_int64_features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    bool buffer_markers = false;  // DEBUG: BOOTYTRAP_GPU_MARKERS (gpu_markers.h)
    {
        std::uint32_t extension_count = 0;
        vkEnumerateDeviceExtensionProperties(info.physical, nullptr, &extension_count, nullptr);
        std::vector<VkExtensionProperties> extensions(extension_count);
        vkEnumerateDeviceExtensionProperties(info.physical, nullptr, &extension_count, extensions.data());
        bool has_as = false, has_dho = false, has_rq = false;
        for (const auto& e : extensions) {
            if (!std::strcmp(e.extensionName, VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME)) {
                VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &conditional};
                vkGetPhysicalDeviceFeatures2(info.physical, &features);
                info.conditional_rendering = conditional.conditionalRendering == VK_TRUE;
            } else if (!std::strcmp(e.extensionName, VK_AMD_BUFFER_MARKER_EXTENSION_NAME)) {
                buffer_markers = bootytrap::gpu_markers::requested();
            } else if (!std::strcmp(e.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
                has_swapchain = true;
            } else if (!std::strcmp(e.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)) {
                has_as = true;
            } else if (!std::strcmp(e.extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
                has_dho = true;
            } else if (!std::strcmp(e.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME)) {
                has_rq = true;
            } else if (!std::strcmp(e.extensionName, VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME)) {
                VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &image_int64_features};
                vkGetPhysicalDeviceFeatures2(info.physical, &features);
                info.image_int64_atomics = image_int64_features.shaderImageInt64Atomics == VK_TRUE;
                r64_atomic_views.store(info.image_int64_atomics, std::memory_order_relaxed);
            } else if (!std::strcmp(e.extensionName, VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME)) {
                VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &gpl_features};
                vkGetPhysicalDeviceFeatures2(info.physical, &features);
                has_gpl = gpl_features.graphicsPipelineLibrary == VK_TRUE;
            } else if (!std::strcmp(e.extensionName, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME)) {
                has_pipeline_library = true;
            } else if (!std::strcmp(e.extensionName, VK_EXT_MESH_SHADER_EXTENSION_NAME)) {
                VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &mesh_features};
                vkGetPhysicalDeviceFeatures2(info.physical, &features);
                info.mesh_shader = mesh_features.meshShader == VK_TRUE;
            }
        }
        if (!info.mesh_shader)
            BT_INFO("d3d12", "the GPU has no VK_EXT_mesh_shader: mesh-shader PSOs are unsupported\n");
        {
            const char* v = std::getenv("BOOTYTRAP_GPL");
            info.graphics_pipeline_library = has_gpl && has_pipeline_library && !(v && v[0] == '0');
            BT_INFO("d3d12", "graphics pipeline libraries %s\n",
                    info.graphics_pipeline_library ? "on: shader stages compiled once per PSO, variants linked"
                    : has_gpl && has_pipeline_library ? "off (BOOTYTRAP_GPL=0)" : "unavailable: whole pipelines");
        }
        if (has_as && has_dho && has_rq && chosen12.bufferDeviceAddress) {
            as_features.pNext = &rq_features;
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &as_features};
            vkGetPhysicalDeviceFeatures2(info.physical, &features);
            info.ray_tracing = as_features.accelerationStructure == VK_TRUE && rq_features.rayQuery == VK_TRUE;
        }
        // The game's translated RT shaders read XDXR BVH4 records, which a VkAccelerationStructureKHR is not
        // (docs/d3d12_vulkan.md 4.8): build those, unless BOOTYTRAP_RT_AS=khr asks for #743's KHR builds instead.
        char rt_as[8] = {};
        std::size_t rt_as_length = 0;
        const bool khr = getenv_s(&rt_as_length, rt_as, "BOOTYTRAP_RT_AS") == 0 && rt_as_length > 1 &&
                         std::strcmp(rt_as, "khr") == 0;
        if (!khr && chosen12.bufferDeviceAddress) {
            info.xdxr_acceleration_structures = true;
            info.ray_tracing = false;  // no KHR extensions: AS resources keep their console VAs
        }
        if (!info.conditional_rendering)
            BT_INFO("d3d12", "the GPU has no VK_EXT_conditional_rendering: SetPredication is unsupported\n");
    }
    VkPhysicalDeviceConditionalRenderingFeaturesEXT enable_conditional{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT};
    enable_conditional.conditionalRendering = VK_TRUE;
    VkPhysicalDeviceRayQueryFeaturesKHR enable_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    enable_rq.rayQuery = VK_TRUE;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR enable_as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    enable_as.accelerationStructure = VK_TRUE;

    // Only meshShader: the game has no amplification (task) shaders, and multiview and shading-rate mesh features
    // are not used.
    VkPhysicalDeviceMeshShaderFeaturesEXT enable_mesh{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    enable_mesh.meshShader = VK_TRUE;
    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT enable_gpl{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT};
    enable_gpl.graphicsPipelineLibrary = VK_TRUE;
    VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT enable_image_int64{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT};
    enable_image_int64.shaderImageInt64Atomics = VK_TRUE;

    void* ext_chain = nullptr;
    if (info.image_int64_atomics) {
        enable_image_int64.pNext = ext_chain;
        ext_chain = &enable_image_int64;
    }
    if (info.mesh_shader) {
        enable_mesh.pNext = ext_chain;
        ext_chain = &enable_mesh;
    }
    if (info.graphics_pipeline_library) {
        enable_gpl.pNext = ext_chain;
        ext_chain = &enable_gpl;
    }
    if (info.ray_tracing) {
        enable_rq.pNext = ext_chain;
        enable_as.pNext = &enable_rq;
        ext_chain = &enable_as;
    }
    if (info.conditional_rendering) {
        enable_conditional.pNext = ext_chain;
        ext_chain = &enable_conditional;
    }

    // Subgroup size control: a pipeline stage asks for the size its shader was translated for (src/subgroup_size.h).
    bootytrap::query_subgroup_size_caps(vkGetPhysicalDeviceProperties2, info.physical, v13.subgroup_size_control,
                                      v13.compute_full_subgroups, info.subgroup);
    // Translated vertex shaders read BaseVertex / BaseInstance (SPIR-V DrawParameters) to give v0 / v3 the
    // hardware's zero-based vertex and instance ids (docs/design.md, Inputs and outputs).
    VkPhysicalDeviceVulkan11Features enable11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                              v13.enable(ext_chain)};
    enable11.shaderDrawParameters = chosen_draw_params ? VK_TRUE : VK_FALSE;
    if (!chosen_draw_params) BT_INFO("d3d12", "the GPU has no shaderDrawParameters\n");
    VkPhysicalDeviceVulkan12Features enable12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &enable11};
    enable12.timelineSemaphore = VK_TRUE;
    enable12.separateDepthStencilLayouts = VK_TRUE;
    info.buffer_device_address = chosen12.bufferDeviceAddress == VK_TRUE;
    enable12.bufferDeviceAddress = info.buffer_device_address ? VK_TRUE : VK_FALSE;
    info.storage_buffer_8bit = chosen12.storageBuffer8BitAccess == VK_TRUE;
    enable12.storageBuffer8BitAccess = info.storage_buffer_8bit;
    // Where the GPU has them: what the bindless set 0 needs (VulkanDeviceInfo::bindless), and the sampler features
    // D3D12 samplers can ask for.
    info.bindless = chosen12.runtimeDescriptorArray && chosen_features.shaderSampledImageArrayDynamicIndexing &&
                    chosen_features.shaderStorageImageArrayDynamicIndexing &&
                    chosen12.descriptorBindingSampledImageUpdateAfterBind &&
                    chosen12.descriptorBindingStorageImageUpdateAfterBind &&
                    chosen12.descriptorBindingStorageBufferUpdateAfterBind;
    info.bindless_partially_bound = info.bindless && chosen12.descriptorBindingPartiallyBound;
    info.sampler_anisotropy = chosen_features.samplerAnisotropy;
    info.sampler_mirror_clamp_to_edge = chosen12.samplerMirrorClampToEdge;
    info.sampler_filter_minmax = chosen12.samplerFilterMinmax;
    enable12.runtimeDescriptorArray = info.bindless;
    enable12.descriptorBindingSampledImageUpdateAfterBind = info.bindless;
    enable12.descriptorBindingStorageImageUpdateAfterBind = info.bindless;
    enable12.descriptorBindingStorageBufferUpdateAfterBind = info.bindless;
    enable12.descriptorBindingPartiallyBound = info.bindless_partially_bound;
    enable12.samplerMirrorClampToEdge = info.sampler_mirror_clamp_to_edge;
    enable12.samplerFilterMinmax = info.sampler_filter_minmax;
    info.shader_output_layer = chosen12.shaderOutputLayer == VK_TRUE;
    info.shader_output_viewport_index = chosen12.shaderOutputViewportIndex == VK_TRUE;
    enable12.shaderOutputLayer = info.shader_output_layer;
    enable12.shaderOutputViewportIndex = info.shader_output_viewport_index;
    if (!info.bindless)
        BT_INFO("d3d12", "the GPU lacks a descriptor-indexing feature the bindless set needs\n");
    enable12.bufferDeviceAddress = VK_TRUE;
    info.buffer_device_address = true;
    info.capture_replay = chosen12.bufferDeviceAddressCaptureReplay == VK_TRUE;
    enable12.bufferDeviceAddressCaptureReplay = info.capture_replay;
    std::uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(info.physical, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(info.physical, &family_count, families.data());
    const std::uint32_t queue_cap = max_queues_per_family(queue_test_settings);
    const std::uint32_t command_queue_count = std::min(queue_cap, families[info.queue_family].queueCount);
    std::vector<float> priorities(16, 1.0f);
    std::vector<VkDeviceQueueCreateInfo> queue_infos;
    {
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = info.queue_family;
        q.queueCount = command_queue_count;
        q.pQueuePriorities = priorities.data();
        queue_infos.push_back(q);
    }
    const auto preferred = bootytrap::pick_queue_families(families, info.queue_family);
    // D3D12 permits UpdateTileMappings on DIRECT, COMPUTE and COPY queues. Vulkan requires
    // VK_QUEUE_SPARSE_BINDING_BIT on the VkQueue passed to vkQueueBindSparse. A dedicated
    // async family without that capability cannot implement all D3D12 queue operations;
    // fall back to the graphics family when sparse buffers are supported. QueueKind still
    // enforces the D3D12 COPY/COMPUTE stage restrictions on the more capable family.
    const bool sparse_buffers = chosen_features.sparseBinding && chosen_features.sparseResidencyBuffer &&
                                chosen_features.sparseResidencyAliased;
    auto picked = bootytrap::sparse_capable_queue_families(families, preferred, sparse_buffers);
    if (graphics_family_only(queue_test_settings)) picked = {info.queue_family, info.queue_family, info.queue_family};
    std::uint32_t compute_count = 0, copy_count = 0;
    if (picked.compute != info.queue_family) {
        info.compute_family = picked.compute;
        compute_count = std::min(queue_cap, families[picked.compute].queueCount);
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = picked.compute;
        q.queueCount = compute_count;
        q.pQueuePriorities = priorities.data();
        queue_infos.push_back(q);
    }
    if (picked.copy != info.queue_family) {
        info.copy_family = picked.copy;
        if (picked.copy != picked.compute) {
            copy_count = std::min(queue_cap, families[picked.copy].queueCount);
            VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
            q.queueFamilyIndex = picked.copy;
            q.queueCount = copy_count;
            q.pQueuePriorities = priorities.data();
            queue_infos.push_back(q);
        }
    }
    VkPhysicalDeviceFeatures enable{};
    enable.sparseBinding = chosen_features.sparseBinding;
    enable.sparseResidencyBuffer = chosen_features.sparseResidencyBuffer;
    enable.sparseResidencyImage2D = chosen_features.sparseResidencyImage2D;
    enable.sparseResidencyAliased = chosen_features.sparseResidencyAliased;
    info.texture_compression_bc = chosen_bc;
    enable.textureCompressionBC = chosen_bc ? VK_TRUE : VK_FALSE;  // the game's textures are BC1-7
    enable.shaderSampledImageArrayDynamicIndexing = info.bindless;
    enable.shaderStorageImageArrayDynamicIndexing = info.bindless;
    if (!chosen_features.shaderInt64)
        BT_INFO("d3d12", "the GPU has no shaderInt64; translated shaders (all declare Int64) will not load\n");
    enable.samplerAnisotropy = info.sampler_anisotropy;
    enable.occlusionQueryPrecise = chosen_features.occlusionQueryPrecise;  // exact D3D12 occlusion counts
    enable.pipelineStatisticsQuery = chosen_features.pipelineStatisticsQuery;
    info.occlusion_query_precise = chosen_features.occlusionQueryPrecise == VK_TRUE;
    info.pipeline_statistics_query = chosen_features.pipelineStatisticsQuery == VK_TRUE;
    if (!chosen_bc) BT_INFO("d3d12", "the GPU has no BC texture support\n");
    const char* conditional_extension = VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME;

    // Optional: VK_EXT_host_image_copy lets WriteToSubresource/ReadFromSubresource copy on the CPU.
    std::uint32_t extension_count = 0;
    vkEnumerateDeviceExtensionProperties(info.physical, nullptr, &extension_count, nullptr);
    std::vector<VkExtensionProperties> extensions(extension_count);
    vkEnumerateDeviceExtensionProperties(info.physical, nullptr, &extension_count, extensions.data());
    info.conservative_rasterization = std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
        return std::strcmp(e.extensionName, VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME) == 0;
    });
    const bool has_host_image_copy = std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
        return std::strcmp(e.extensionName, VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME) == 0;
    });
    VkPhysicalDeviceImageViewMinLodFeaturesEXT min_lod{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT};
    if (std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
            return std::strcmp(e.extensionName, VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME) == 0;
        })) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &min_lod};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.image_view_min_lod = min_lod.minLod == VK_TRUE;
        if (info.image_view_min_lod) {
            min_lod.pNext = *v13.next();
            *v13.next() = &min_lod;
        }
    }
    const char* divisor_extension = nullptr;
    for (const char* name :
         {VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME}) {
        if (std::any_of(extensions.begin(), extensions.end(),
                        [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; })) {
            divisor_extension = name;
            break;
        }
    }
    VkPhysicalDeviceVertexAttributeDivisorFeaturesKHR divisor_khr{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR};
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT divisor_ext{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT};
    if (divisor_extension) {
        const bool is_khr = std::strcmp(divisor_extension, VK_KHR_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) == 0;
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                                        is_khr ? static_cast<void*>(&divisor_khr) : static_cast<void*>(&divisor_ext)};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.vertex_attribute_divisor =
            (is_khr ? divisor_khr.vertexAttributeInstanceRateDivisor : divisor_ext.vertexAttributeInstanceRateDivisor) ==
            VK_TRUE;
        if (info.vertex_attribute_divisor) {
            if (is_khr) {
                divisor_khr.pNext = *v13.next();
                *v13.next() = &divisor_khr;
            } else {
                divisor_ext.pNext = *v13.next();
                *v13.next() = &divisor_ext;
            }
        }
    }
    VkPhysicalDeviceHostImageCopyFeaturesEXT host_copy{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT};
    if (has_host_image_copy) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &host_copy};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
    }
    const char* host_image_copy_name = VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME;
    info.host_image_copy = has_host_image_copy && host_copy.hostImageCopy;
    if (info.host_image_copy) {
        host_copy.pNext = *v13.next();  // after the conditional rendering features, if any
        *v13.next() = &host_copy;
    } else {
        BT_INFO("d3d12", "no VK_EXT_host_image_copy; CPU texture copies use a staging submit\n");
    }

    // The pixel-shader extensions translated shaders can declare (VulkanDeviceInfo::fragment_shader_barycentric and
    // the two after it). Each is queried, and enabled with its feature where the GPU has it.
    const auto has_device_extension = [&](const char* name) {
        return std::any_of(extensions.begin(), extensions.end(),
                           [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
    };
    VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR};
    if (has_device_extension(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &barycentric};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.fragment_shader_barycentric = barycentric.fragmentShaderBarycentric == VK_TRUE;
        if (info.fragment_shader_barycentric) {
            barycentric.pNext = *v13.next();
            *v13.next() = &barycentric;
        }
    }
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT interlock{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT};
    if (has_device_extension(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &interlock};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.fragment_shader_interlock = interlock.fragmentShaderPixelInterlock == VK_TRUE;
        if (info.fragment_shader_interlock) {
            interlock.fragmentShaderSampleInterlock = VK_FALSE;  // the translator only declares the pixel interlock
            interlock.fragmentShaderShadingRateInterlock = VK_FALSE;
            interlock.pNext = *v13.next();
            *v13.next() = &interlock;
        }
    }
    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT map_placed{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT};
    if (has_device_extension(VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME) &&
        has_device_extension(VK_KHR_MAP_MEMORY_2_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &map_placed};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.map_memory_placed = map_placed.memoryMapPlaced == VK_TRUE && map_placed.memoryUnmapReserve == VK_TRUE;
        if (info.map_memory_placed) {
            map_placed.memoryMapRangePlaced = VK_FALSE;
            map_placed.pNext = *v13.next();
            *v13.next() = &map_placed;
        }
    }
    info.external_memory_win32 = has_device_extension(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR};
    if (has_device_extension(VK_KHR_MAINTENANCE_5_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &maintenance5};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.maintenance5 = maintenance5.maintenance5 == VK_TRUE;
        if (info.maintenance5) {
            maintenance5.pNext = *v13.next();
            *v13.next() = &maintenance5;
        }
    }
#ifdef VK_KHR_MAINTENANCE_8_EXTENSION_NAME
    VkPhysicalDeviceMaintenance8FeaturesKHR maintenance8{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR};
    if (has_device_extension(VK_KHR_MAINTENANCE_8_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &maintenance8};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.maintenance8 = maintenance8.maintenance8 == VK_TRUE;
        if (info.maintenance8) {
            maintenance8.pNext = *v13.next();
            *v13.next() = &maintenance8;
        }
    }
#endif

#ifdef VK_KHR_SHADER_FMA_EXTENSION_NAME
    // VK_KHR_shader_fma: OpFmaKHR is a single-rounding multiply-add in SPIR-V (GLSL.std.450 Fma may round twice).
    // Translated shaders built with `rdna2spirv.py --fma khr` need it (index capability FMAKHR, feature
    // shaderFmaFloat32); when it is missing they must not be created, so use `--fma glsl` there.
    VkPhysicalDeviceShaderFmaFeaturesKHR shader_fma{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FMA_FEATURES_KHR};
    if (std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
            return std::strcmp(e.extensionName, VK_KHR_SHADER_FMA_EXTENSION_NAME) == 0;
        })) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &shader_fma};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.shader_fma = shader_fma.shaderFmaFloat32 == VK_TRUE;
        if (info.shader_fma) {
            shader_fma.pNext = *v13.next();
            *v13.next() = &shader_fma;
        }
    }
#endif
    VkPhysicalDeviceShaderClockFeaturesKHR shader_clock{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR};
    if (has_device_extension(VK_KHR_SHADER_CLOCK_EXTENSION_NAME)) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &shader_clock};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
        info.shader_subgroup_clock = shader_clock.shaderSubgroupClock == VK_TRUE;
        info.shader_device_clock = shader_clock.shaderDeviceClock == VK_TRUE;
        if (info.shader_subgroup_clock || info.shader_device_clock) {
            shader_clock.pNext = *v13.next();
            *v13.next() = &shader_clock;
        }
    }
    // What graphics PSOs may ask for: different blend state per render target, wireframe, a depth-bias clamp and
    // SRC1 blend factors. Enabled where the GPU has them; a PSO that needs a missing one is refused.
    enable.independentBlend = chosen_features.independentBlend;
    enable.fillModeNonSolid = chosen_features.fillModeNonSolid;
    enable.depthBiasClamp = chosen_features.depthBiasClamp;
    enable.dualSrcBlend = chosen_features.dualSrcBlend;
    enable.logicOp = chosen_features.logicOp;
    enable.depthClamp = chosen_features.depthClamp;
    enable.geometryShader = chosen_features.geometryShader;  // translated geometry shaders (195 in the corpus)
    enable.depthBounds = chosen_features.depthBounds;  // console pipelines' depth-bounds test (OMSetDepthBoundsX)
    // What translated shaders declare (the index's `features`): 64-bit integers in most of the corpus (25,803 of
    // 26,503 entries), doubles, 16-bit integers, clip and cull distances in a few vertex shaders, image stores
    // without a format (StorageImageWriteWithoutFormat), gather offsets (ImageGatherExtended) and LOD-clamped samples
    // (MinLod), and the layer or viewport a vertex shader writes (above, in Vulkan 1.2). Enabled where the GPU has
    // them; without one, vkCreateShaderModule reports the capability (VUID-...-pCode-08740).
    enable.shaderInt64 = chosen_features.shaderInt64;
    enable.shaderFloat64 = chosen_features.shaderFloat64;
    enable.shaderInt16 = chosen_features.shaderInt16;
    enable.shaderClipDistance = chosen_features.shaderClipDistance;
    enable.shaderCullDistance = chosen_features.shaderCullDistance;
    enable.shaderStorageImageWriteWithoutFormat = chosen_features.shaderStorageImageWriteWithoutFormat;
    enable.shaderStorageImageReadWithoutFormat = chosen_features.shaderStorageImageReadWithoutFormat;
    enable.shaderImageGatherExtended = chosen_features.shaderImageGatherExtended;
    enable.shaderResourceMinLod = chosen_features.shaderResourceMinLod;
    // A translated pixel shader that stores to an image or does an image atomic declares that storage image without
    // NonWritable (1,018 of the corpus's 1,038 image-atomic shaders are pixel shaders), and Vulkan allows that outside
    // a compute shader only with these two features: fragmentStoresAndAtomics for the pixel stage,
    // vertexPipelineStoresAndAtomics for vertex and geometry shaders. Enabled where the GPU has them; a graphics PSO
    // whose shader needs a missing one is refused (PipelineState::create_graphics).
    enable.fragmentStoresAndAtomics = chosen_features.fragmentStoresAndAtomics;
    enable.vertexPipelineStoresAndAtomics = chosen_features.vertexPipelineStoresAndAtomics;
    info.features = enable;

    // GetClockCalibration reads both clocks at once with calibrated timestamps (KHR, or the older EXT).
    const char* calibrated = nullptr;
    for (const char* name :
         {VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME}) {
        for (const auto& extension : extensions)
            if (std::strcmp(extension.extensionName, name) == 0) calibrated = name;
        if (calibrated) break;
    }
    info.calibrated_timestamps = calibrated != nullptr;

    // Switching a vsync swapchain to IMMEDIATE or FIFO_RELAXED per present (PresentX's ImmediateThresholdPercent):
    // the KHR extension (promoted from the EXT one, same structures) with the surface extension of the same name
    // on the instance, else the EXT one. Only enabled where the instance has the surface half and the GPU the feature.
    const char* swapchain_m1_name = nullptr;
#ifdef BOOTYTRAP_SWAPCHAIN_MAINTENANCE1
    VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT swapchain_m1{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT};
    if (has_swapchain && instance_has_surface) {
        const auto device_has = [&](const char* name) {
            return std::any_of(extensions.begin(), extensions.end(),
                               [&](const auto& e) { return std::strcmp(e.extensionName, name) == 0; });
        };
        if (surface_maintenance1_khr && device_has("VK_KHR_swapchain_maintenance1"))
            swapchain_m1_name = "VK_KHR_swapchain_maintenance1";
        else if (surface_maintenance1_ext && device_has("VK_EXT_swapchain_maintenance1"))
            swapchain_m1_name = "VK_EXT_swapchain_maintenance1";
        if (swapchain_m1_name) {
            VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &swapchain_m1};
            vkGetPhysicalDeviceFeatures2(info.physical, &query);
            if (swapchain_m1.swapchainMaintenance1 == VK_TRUE) {
                swapchain_m1.pNext = *v13.next();
                *v13.next() = &swapchain_m1;
            } else {
                swapchain_m1_name = nullptr;
            }
        }
    }
#endif
    info.swapchain_maintenance1 = swapchain_m1_name != nullptr;

    // Optional: VK_EXT_custom_border_color lets samplers use custom float and integer border colours.
    const bool has_custom_border = std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
        return std::strcmp(e.extensionName, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME) == 0;
    });
    VkPhysicalDeviceCustomBorderColorFeaturesEXT custom_border{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    if (has_custom_border) {
        VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &custom_border};
        vkGetPhysicalDeviceFeatures2(info.physical, &query);
    }
    const char* custom_border_name = VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME;
    info.custom_border_color = has_custom_border && custom_border.customBorderColors;
    info.custom_border_color_without_format = has_custom_border && custom_border.customBorderColorWithoutFormat;
    if (info.custom_border_color) {
        custom_border.pNext = *v13.next();   // where later feature structs go since #1706
        *v13.next() = &custom_border;
    } else {
        BT_INFO("d3d12", "no VK_EXT_custom_border_color; custom sampler border colours fall back to transparent black\n");
    }

    // Optional: VK_EXT_external_memory_host lets OpenExistingHeapFromAddress import the caller's committed memory as
    // the heap's backing, so the GPU reads what the CPU writes there without a copy.
    if (std::any_of(extensions.begin(), extensions.end(), [](const auto& e) {
            return std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0;
        })) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_memory{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT};
        VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &host_memory};
        vkGetPhysicalDeviceProperties2(info.physical, &properties);
        info.host_pointer_alignment = host_memory.minImportedHostPointerAlignment;
    }

    VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &enable12};
    device_info.queueCreateInfoCount = std::uint32_t(queue_infos.size());
    device_info.pQueueCreateInfos = queue_infos.data();
    device_info.pEnabledFeatures = &enable;
    std::vector<const char*> device_extensions;
    if (info.conservative_rasterization) device_extensions.push_back(VK_EXT_CONSERVATIVE_RASTERIZATION_EXTENSION_NAME);
    if (info.image_view_min_lod) device_extensions.push_back(VK_EXT_IMAGE_VIEW_MIN_LOD_EXTENSION_NAME);
    if (info.vertex_attribute_divisor) device_extensions.push_back(divisor_extension);
    if (info.conditional_rendering) device_extensions.push_back(conditional_extension);
    if (info.host_image_copy) device_extensions.push_back(host_image_copy_name);
    if (info.fragment_shader_barycentric)
        device_extensions.push_back(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME);
    if (info.fragment_shader_interlock) device_extensions.push_back(VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME);
#ifdef VK_KHR_MAINTENANCE_8_EXTENSION_NAME
    if (info.maintenance8) device_extensions.push_back(VK_KHR_MAINTENANCE_8_EXTENSION_NAME);
    if (info.maintenance5) device_extensions.push_back(VK_KHR_MAINTENANCE_5_EXTENSION_NAME);
    if (info.map_memory_placed) {
        device_extensions.push_back(VK_KHR_MAP_MEMORY_2_EXTENSION_NAME);
        device_extensions.push_back(VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME);
    }
#endif
#ifdef VK_KHR_SHADER_FMA_EXTENSION_NAME
    if (info.shader_fma) device_extensions.push_back(VK_KHR_SHADER_FMA_EXTENSION_NAME);
#endif
    if (info.shader_subgroup_clock || info.shader_device_clock)
        device_extensions.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    if (calibrated) device_extensions.push_back(calibrated);
    // VK_KHR_swapchain requires VK_KHR_surface on the instance (VUID-vkCreateDevice-ppEnabledExtensionNames-01387).
    if (has_swapchain && instance_has_surface) device_extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (swapchain_m1_name) device_extensions.push_back(swapchain_m1_name);
    if (info.mesh_shader) device_extensions.push_back(VK_EXT_MESH_SHADER_EXTENSION_NAME);
    if (info.graphics_pipeline_library) {
        device_extensions.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
        device_extensions.push_back(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    }
    if (info.image_int64_atomics) device_extensions.push_back(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME);
    if (buffer_markers) device_extensions.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    if (info.ray_tracing) {
        device_extensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        device_extensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        device_extensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
    }
    info.presentation = has_swapchain && instance_has_surface;
    info.swapchain_colorspace = info.presentation && swapchain_colorspace_enabled;
    if (info.custom_border_color) device_extensions.push_back(custom_border_name);
    if (info.host_pointer_alignment) device_extensions.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (info.external_memory_win32) device_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    device_info.enabledExtensionCount = std::uint32_t(device_extensions.size());
    device_info.ppEnabledExtensionNames = device_extensions.empty() ? nullptr : device_extensions.data();
    if (vkCreateDevice(info.physical, &device_info, nullptr, &owned.device) != VK_SUCCESS)
        return fail("vkCreateDevice failed");
    info.device = owned.device;
    if (info.maintenance5) {
        VkFormatProperties a8{};
        vkGetPhysicalDeviceFormatProperties(info.physical, VK_FORMAT_A8_UNORM_KHR, &a8);
        a_unorm_attachments = (a8.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
    }
    BT_INFO("d3d12", "A8_UNORM render targets: %s\n", a_unorm_attachments.load() ? "A8_UNORM_KHR views"
                                                                                   : "refused (no maintenance5 / A8 attachments)");
    if (buffer_markers) {
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(info.physical, &memory);
        if (!bootytrap::gpu_markers::init(owned.device, vkGetDeviceProcAddr, memory))
            BT_WARN("gpu markers", "BOOTYTRAP_GPU_MARKERS: the marker ring could not be made\n");
        bootytrap::gpu_markers::dump_inputs = &dump_hung_dispatch;
        if (!draw_probe_parts().empty()) bootytrap::gpu_markers::draw_probe = &draw_probe_record;
        if (!table_snapshot_prefixes().empty()) {
            bootytrap::gpu_markers::table_snapshot = &table_snapshot_record;
            BT_INFO("gpu markers", "BOOTYTRAP_TABLE_SNAPSHOT: tables of %zu shader prefixes copied before each dispatch\n",
                    table_snapshot_prefixes().size());
        }
        if (bvh_snapshot_on()) {
            bootytrap::gpu_markers::bvh_snapshot = &bvh_snapshot_record;
            bootytrap::gpu_markers::bvh_snapshot_check = &bvh_snapshot_check;
            bootytrap::gpu_markers::copy_snapshot = &copy_snapshot_record;
            BT_INFO("gpu markers", "BOOTYTRAP_BVH_SNAPSHOT: LeafRehydration leaf indices copied before each dispatch\n");
        }
        bootytrap::gpu_markers::probe_inputs = &probe_dispatch;
        bootytrap::gpu_markers::save_pages = &save_dump_pages;
    } else if (bootytrap::gpu_markers::requested()) {
        BT_WARN("gpu markers", "BOOTYTRAP_GPU_MARKERS: the GPU has no VK_AMD_buffer_marker\n");
    }
    owned.destroy_device = reinterpret_cast<PFN_vkDestroyDevice>(vkGetDeviceProcAddr(owned.device, "vkDestroyDevice"));
    info.command_queues.resize(command_queue_count);
    const auto get_queue = reinterpret_cast<PFN_vkGetDeviceQueue>(vkGetDeviceProcAddr(owned.device, "vkGetDeviceQueue"));
    for (std::uint32_t i = 0; i < command_queue_count; ++i)
        get_queue(owned.device, info.queue_family, i, &info.command_queues[i]);
    if (compute_count) {
        // Copies on the async-compute family split its queues with the compute queues: one VkQueue per live queue.
        const bool split = info.copy_family == info.compute_family && compute_count > 1;
        const std::uint32_t for_compute = split ? compute_count / 2 : compute_count;
        for (std::uint32_t i = 0; i < compute_count; ++i) {
            VkQueue q = VK_NULL_HANDLE;
            get_queue(owned.device, info.compute_family, i, &q);
            (i < for_compute ? info.compute_queues : info.copy_queues).push_back(q);
        }
        if (info.copy_family == info.compute_family && !split) info.copy_family = UINT32_MAX;
    }
    for (std::uint32_t i = 0; i < copy_count; ++i) {
        VkQueue q = VK_NULL_HANDLE;
        get_queue(owned.device, info.copy_family, i, &q);
        info.copy_queues.push_back(q);
    }
    info.queue = info.command_queues[0];
    info.max_push_constants_size = chosen.limits.maxPushConstantsSize;
    info.push_constants_need_fallback = (info.max_push_constants_size < 144);
    BT_INFO("d3d12", "Vulkan device: %s (maxPushConstantsSize: %u bytes)\n", chosen.deviceName,
                 chosen.limits.maxPushConstantsSize);
    BT_INFO("d3d12", "subgroup sizes %u..%u (default %u), requirable in stages 0x%x, subgroupSizeControl %s, "
                 "computeFullSubgroups %s\n",
                 info.subgroup.min_size, info.subgroup.max_size, info.subgroup.default_size,
                 unsigned(info.subgroup.required_stages), info.subgroup.subgroup_size_control ? "on" : "off",
                 info.subgroup.compute_full_subgroups ? "on" : "off");
    if (info.push_constants_need_fallback) {
        BT_INFO("d3d12", "WARNING: GPU maxPushConstantsSize (%u bytes) is below the 144 bytes required by "
                     "the shader contract; uniform-buffer fallback required for the 16-byte tail\n",
                     chosen.limits.maxPushConstantsSize);
    }

    core_info = info;
    core_owned = owned;
    return S_OK;
}

// The core made once, at startup when the title's GPU memory needs a device before D3D12XboxCreateDevice (the title
// commits 3.5 GB of GPU-visible memory first: docs/sparse_gpu_va.md, "Title memory slabs"), or by the first device.
struct VulkanCore {
    VulkanDeviceInfo info;
    OwnedRuntime owned;
    bool taken = false;  // a Device owns it
};
std::mutex g_core_mutex;
std::unique_ptr<VulkanCore> g_core;

}  // namespace

namespace {

bootytrap::title_memory::Slabs g_slabs;
std::atomic<bool> g_slabs_ready{false};

std::optional<bootytrap::title_memory::Placement> slab_placement(VkDeviceMemory memory) {
    return g_slabs.placement_of(memory);
}


// The memory types a sparse window buffer takes: only those can be bound into the window
std::uint32_t window_memory_types(const VulkanDeviceInfo& info) {
    const auto get = reinterpret_cast<PFN_vkGetDeviceProcAddr>(info.get_instance_proc(info.instance, "vkGetDeviceProcAddr"));
    const auto create = reinterpret_cast<PFN_vkCreateBuffer>(get(info.device, "vkCreateBuffer"));
    const auto requirements =
        reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(get(info.device, "vkGetBufferMemoryRequirements"));
    const auto destroy = reinterpret_cast<PFN_vkDestroyBuffer>(get(info.device, "vkDestroyBuffer"));
    VkBufferCreateInfo b{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    b.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT;
    b.size = bootytrap::title_memory::kPage;
    b.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (!create || !requirements || !destroy || create(info.device, &b, nullptr, &buffer) != VK_SUCCESS) return 0;
    VkMemoryRequirements r{};
    requirements(info.device, buffer, &r);
    destroy(info.device, buffer, nullptr);
    return r.memoryTypeBits;
}

// BOOTYTRAP_SLAB_SELFTEST=1: one page per placement, aliased at two addresses, written at one and read at the other
void slab_selftest() {
    using namespace bootytrap::title_memory;
    for (const Placement p : {Placement::vram, Placement::gtt}) {
        const auto pages = g_slabs.allocate(p, kPage);
        auto* region = static_cast<std::uint8_t*>(VirtualAlloc(nullptr, 4 * kPage, MEM_RESERVE, PAGE_NOACCESS));
        auto* a = pages && region ? static_cast<volatile std::uint32_t*>(g_slabs.map(*pages, 0, kPage, region)) : nullptr;
        auto* b = a ? static_cast<volatile std::uint32_t*>(g_slabs.map(*pages, 0, kPage, region + 2 * kPage)) : nullptr;
        bool ok = a && b;
        if (ok) {
            a[3] = 0x5eed1234;
            b[9] = 0xbeefcafe;
            ok = b[3] == 0x5eed1234 && a[9] == 0xbeefcafe;
        }
        BT_INFO("title memory", "slab self-test (%s): %s\n", p == Placement::vram ? "VRAM" : "GTT", ok ? "PASS" : "FAIL");
        if (a) g_slabs.unmap(pages->memory, const_cast<std::uint32_t*>(a), kPage);
        if (b) g_slabs.unmap(pages->memory, const_cast<std::uint32_t*>(b), kPage);
        if (pages) g_slabs.free(*pages);
    }
}

void init_slabs(const VulkanDeviceInfo& info) {
    if (!info.external_memory_win32 || !info.map_memory_placed) {
        BT_INFO("title memory", "no slabs: VK_KHR_external_memory_win32 %s, map_memory_placed %s\n",
                info.external_memory_win32 ? "yes" : "no", info.map_memory_placed ? "yes" : "no");
        return;
    }
    const auto get = reinterpret_cast<PFN_vkGetDeviceProcAddr>(info.get_instance_proc(info.instance, "vkGetDeviceProcAddr"));
    const auto properties = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
        info.get_instance_proc(info.instance, "vkGetPhysicalDeviceMemoryProperties"));
    VkPhysicalDeviceMemoryProperties memory{};
    properties(info.physical, &memory);
    const std::uint32_t bindable = window_memory_types(info);
    if (!g_slabs.init(info.device, get, memory, bindable)) {
        BT_WARN("title memory", "no slabs: no bindable memory types for both placements (bits 0x%x)\n", bindable);
        return;
    }
    g_slabs_ready.store(true, std::memory_order_release);
    bootytrap::memory_report::extra_text = [] {
        using bootytrap::title_memory::Placement;
        char text[96];
        std::snprintf(text, sizeof text, "; title memory slabs %llu MiB VRAM + %llu MiB GTT (not in the layer's sum)",
                      (unsigned long long)(g_slabs.allocated(Placement::vram) >> 20),
                      (unsigned long long)(g_slabs.allocated(Placement::gtt) >> 20));
        return std::string(text);
    };
    BT_INFO("title memory", "slabs ready: VRAM type %u, GTT type %u\n",
            g_slabs.memory_type(bootytrap::title_memory::Placement::vram),
            g_slabs.memory_type(bootytrap::title_memory::Placement::gtt));
    if (const char* v = std::getenv("BOOTYTRAP_SLAB_SELFTEST"); v && *v == '1') slab_selftest();
}

}  // namespace

bootytrap::title_memory::Slabs* title_memory_slabs() {
    return g_slabs_ready.load(std::memory_order_acquire) ? &g_slabs : nullptr;
}

rt::xmem::TitleSlabs title_slab_api() {
    using namespace bootytrap::title_memory;
    if (!g_slabs_ready.load(std::memory_order_acquire)) return {};
    rt::xmem::TitleSlabs api{};
    api.allocate = [](rt::xmem::SlabPlacement placement, std::uint64_t bytes, rt::xmem::SlabRun& out) {
        const auto pages =
            g_slabs.allocate(placement == rt::xmem::SlabPlacement::vram ? Placement::vram : Placement::gtt, bytes);
        if (!pages) return false;
        out = {reinterpret_cast<std::uint64_t>(pages->memory), pages->offset, pages->bytes};
        return true;
    };
    api.free = [](const rt::xmem::SlabRun& run) {
        g_slabs.free({reinterpret_cast<VkDeviceMemory>(run.memory), run.offset, run.bytes});
    };
    api.map = [](const rt::xmem::SlabRun& run, void* address) {
        return g_slabs.map({reinterpret_cast<VkDeviceMemory>(run.memory), run.offset, run.bytes}, 0, run.bytes,
                           address) == address;
    };
    api.unmap = [](std::uint64_t memory, void* address, std::uint64_t bytes) {
        return g_slabs.unmap(reinterpret_cast<VkDeviceMemory>(memory), address, bytes);
    };
    api.size = [](std::uint64_t memory) { return std::uint64_t(g_slabs.size(reinterpret_cast<VkDeviceMemory>(memory))); };
    return api;
}

HRESULT create_vulkan_core(QueueTestSettings queue_test_settings) {
    std::lock_guard lock(g_core_mutex);
    if (g_core) return S_OK;
    auto core = std::make_unique<VulkanCore>();
    const HRESULT hr = build_vulkan_core(queue_test_settings, core->info, core->owned);
    if (SUCCEEDED(hr)) {
        g_core = std::move(core);
        init_slabs(g_core->info);
    }
    return hr;
}

const VulkanDeviceInfo* vulkan_core_info() {
    std::lock_guard lock(g_core_mutex);
    return g_core ? &g_core->info : nullptr;
}

HRESULT create_vulkan_device_standalone(REFIID riid, void** out, QueueTestSettings queue_test_settings) {
    if (!out) return E_POINTER;
    *out = nullptr;
    VulkanDeviceInfo info{};
    OwnedRuntime owned{};
    {
        // The startup core when there is one and no device has it yet; otherwise a core of its own, as each test
        // device has
        if (const HRESULT hr = create_vulkan_core(queue_test_settings); FAILED(hr)) return hr;
        std::lock_guard lock(g_core_mutex);
        if (!g_core->taken) {
            g_core->taken = true;
            info = g_core->info;
            owned = g_core->owned;
        } else if (const HRESULT hr = build_vulkan_core(queue_test_settings, info, owned); FAILED(hr)) {
            return hr;
        }
    }
    auto* device = new Device(info);
    device->own(owned);  // destroyed with the device from here on, even on failure
    if (!device->ok()) {
        device->Release();
        return E_FAIL;
    }
    return hand_out(device, riid, out);
}

bool has_global_realtime_privilege() {
    const int override_state = g_global_realtime_privilege_override.load(std::memory_order_relaxed);
    if (override_state >= 0) return override_state != 0;
    HANDLE token = nullptr;
    if (!OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, TRUE, &token)) {
        // Fall back to the process token only when the thread is not impersonating (ERROR_NO_TOKEN); fail closed on
        // ERROR_CANT_OPEN_ANONYMOUS or any other thread-token error so an impersonated caller cannot inherit the
        // process token's privilege.
        if (GetLastError() != ERROR_NO_TOKEN || !OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token))
            return false;
    }
    LUID luid{};
    BOOL enabled = FALSE;
    if (LookupPrivilegeValueW(nullptr, L"SeIncreaseBasePriorityPrivilege", &luid)) {
        PRIVILEGE_SET set{};
        set.PrivilegeCount = 1;
        set.Control = PRIVILEGE_SET_ALL_NECESSARY;
        set.Privilege[0].Luid = luid;
        set.Privilege[0].Attributes = SE_PRIVILEGE_ENABLED;
        if (!PrivilegeCheck(token, &set, &enabled)) enabled = FALSE;
    }
    CloseHandle(token);
    return enabled != FALSE;
}

void set_global_realtime_privilege_override_for_test(int state) {
    g_global_realtime_privilege_override.store(state, std::memory_order_relaxed);
}

// Whether `resource` is a sparse image of this layer (a reserved 2D texture the driver tiles as D3D12 does).
bool sparse_texture(ID3D12Resource* resource) {
    Resource* r = resource ? Resource::from<Resource>(resource) : nullptr;
    return r && r->sparse_image();
}

// Binds `map` tiles of a sparse title texture to pool tiles and unbinds `unmap` tiles, on the staging queue, so a
// WriteToSubresource that follows fills them in order (docs/sparse_gpu_va.md section 6). False when the resource is
// not a sparse image or the pool cannot grow.
bool write_texture_regions(ID3D12Resource* resource, const TextureWrite* writes, std::size_t count) {
    Resource* r = resource ? Resource::from<Resource>(resource) : nullptr;
    return r && SUCCEEDED(r->write_regions(writes, count));
}

namespace {
thread_local std::vector<bootytrap::PendingUpload> g_thread_uploads;
}

void reap_staging() {
    std::vector<std::function<void()>> reap;
    {
        std::lock_guard lock(g_reap_mutex);
        reap.swap(g_reap);
    }
    for (const auto& free_it : reap) free_it();
}

void begin_deferred_uploads() {
    reap_staging();
    bootytrap::pending_uploads = &g_thread_uploads;
}

// Uploads no batch took (the call did not reach a queue): run as before, waiting for them
void end_deferred_uploads() {
    bootytrap::pending_uploads = nullptr;
    if (g_thread_uploads.empty()) return;
    std::vector<bootytrap::PendingUpload> left;
    left.swap(g_thread_uploads);
    DeviceState* state = g_arena_state;
    if (!state) return;
    std::vector<const bootytrap::CommandList*> lists;
    for (const auto& u : left) lists.push_back(&u.list);
    std::lock_guard lock(state->staging_mutex);
    if (!state->staging_queue)
        state->staging_queue =
            std::make_unique<bootytrap::VulkanQueue>(*state->context, state->info.queue, state->info.queue_family);
    if (state->staging_queue->ok()) {
        state->staging_queue->execute(lists);
        state->staging_queue->idle();
    }
    left.clear();
    reap_staging();
}

void title_tile_pool_stats(std::uint64_t& allocated, std::uint64_t& free_tiles) {
    allocated = free_tiles = 0;
    DeviceState* state = g_arena_state;
    if (!state) return;
    std::lock_guard lock(state->staging_mutex);
    allocated = state->tile_pool.blocks.size() * DeviceState::TilePool::kBlock;
    free_tiles = state->tile_pool.free.size();
}

bool title_tiles(ID3D12Resource* resource, const std::uint32_t* map, std::size_t map_count, const std::uint32_t* unmap,
                 std::size_t unmap_count) {
    DeviceState* state = g_arena_state;
    if (!state || !resource || (!map_count && !unmap_count)) return false;
    Resource* r = Resource::from<Resource>(resource);
    if (!r || !r->sparse_image()) return false;
    auto& vk = state->context->vk;
    std::lock_guard lock(state->staging_mutex);
    auto& pool = state->tile_pool;
    ++pool.calls;
    while (!pool.quarantine.empty() && pool.quarantine.front().first + DeviceState::TilePool::kQuarantine <= pool.calls) {
        pool.free.push_back(pool.quarantine.front().second);
        pool.quarantine.pop_front();
    }
    if (!state->staging_queue) {
        state->staging_queue = std::make_unique<bootytrap::VulkanQueue>(*state->context, state->info.queue,
                                                                        state->info.queue_family);
    }
    if (!state->staging_queue->ok()) return false;
    std::map<std::uint64_t, bootytrap::TileMapping> changes;
    auto& owned = r->title_tiles();  // tile index -> (block, tile)
    for (std::size_t i = 0; i < unmap_count; ++i) {
        const auto it = owned.find(unmap[i]);
        if (it == owned.end()) continue;
        pool.quarantine.push_back({pool.calls, it->second});
        owned.erase(it);
        changes[unmap[i]] = {};
    }
    for (std::size_t i = 0; i < map_count; ++i) {
        if (owned.count(map[i])) continue;
        if (pool.free.empty()) {
            if (pool.memory_type == UINT32_MAX) {
                for (std::uint32_t t = 0; t < state->memory.memoryTypeCount; ++t)
                    if ((r->sparse_memory_types() & (1u << t)) &&
                        (state->memory.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                        !(state->memory.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
                        pool.memory_type = t;
                        break;
                    }
                if (pool.memory_type == UINT32_MAX) return false;
            }
            VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocate.allocationSize = DeviceState::TilePool::kBlock;
            allocate.memoryTypeIndex = pool.memory_type;
            VkDeviceMemory memory = VK_NULL_HANDLE;
            {
                const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::texture);
                if (vk.vkAllocateMemory(state->info.device, &allocate, nullptr, &memory) != VK_SUCCESS) return false;
            }
            const auto block = std::uint32_t(pool.blocks.size());
            pool.blocks.push_back(std::make_shared<const bootytrap::TileHeapAllocation>(
                bootytrap::TileHeapAllocation{memory, 0, DeviceState::TilePool::kBlock, pool.memory_type}));
            const auto tiles = std::uint32_t(DeviceState::TilePool::kBlock / bootytrap::tile_size_in_bytes);
            for (std::uint32_t t = tiles; t-- > 0;) pool.free.push_back({block, t});
        }
        const auto slot = pool.free.back();
        pool.free.pop_back();
        owned[map[i]] = slot;
        changes[map[i]] = {pool.blocks[slot.first], VkDeviceSize(slot.second) * bootytrap::tile_size_in_bytes};
    }
    return changes.empty() || state->staging_queue->bind_title_tiles(r->id(), changes);
}

}  // namespace rt::d3d12
