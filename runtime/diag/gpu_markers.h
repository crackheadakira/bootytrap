#pragma once
#include <functional>

// DEBUG: BOOTYTRAP_GPU_MARKERS=1 leaves breadcrumbs in every replayed list (sp56: the gfx ring timed out entering
// gameplay, and amdgpu's core dump held no command buffers). Each list gets a slot in a host-visible ring: a marker at
// the top of the pipe when the GPU reaches the list, and after each command one at the bottom of the pipe with the
// number of commands completed before it. When the device is lost, the lists the GPU started and did not finish are
// printed with the command each stopped at and that command's pipeline.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/log.h"
#include "core/switches.h"
#include "core/overlay_stats.h"
#include "os/thread.h"

namespace bootytrap::gpu_markers {

constexpr std::uint32_t kSlots = 16384;

struct Slot {
    std::uint32_t started;
    std::uint32_t done;
};

struct ListRecord {
    std::uint64_t serial = 0;
    std::uint32_t count = 0;
    std::vector<std::uint8_t> kinds;
    std::vector<std::uintptr_t> pipelines;
    std::vector<std::array<std::uint32_t, 35>> user_data;  // per command: a dispatch's 32 user SGPRs and x, y, z
    const void* queue = nullptr;  // the D3D12 queue (VulkanQueue) the list was recorded for
};

// The queue whose lists this thread records now (set by VulkanQueue around its emit)
inline thread_local const void* recording_queue = nullptr;
// The serials of the lists this thread writes into one command buffer (BOOTYTRAP_GPU_TIME: named by a slow one)
inline thread_local std::vector<std::uint64_t>* emitted = nullptr;
// BOOTYTRAP_GPU_TIME=draws: a timestamp at every command boundary of the command buffer this thread records
struct BoundaryTimes {
    PFN_vkCmdWriteTimestamp write_timestamp = nullptr;
    VkQueryPool pool = VK_NULL_HANDLE;
    std::uint32_t capacity = 0;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> tags;  // per query: list serial, commands done before it
};
inline thread_local BoundaryTimes* boundary_times = nullptr;

inline bool requested() { return sw::get(sw::GPU_MARKERS); }

inline PFN_vkCmdWriteBufferMarkerAMD write = nullptr;
inline VkBuffer buffer = VK_NULL_HANDLE;
inline volatile Slot* slots = nullptr;
// The group counts each indirect dispatch read, copied on the GPU just before it (a ring; tags say whose)
constexpr std::uint32_t kArgSlots = 8192;
struct ArgTag {
    std::uint64_t serial;
    std::uint32_t command;
};
inline VkBuffer arg_buffer = VK_NULL_HANDLE;
inline volatile std::uint32_t* arg_words = nullptr;
inline std::array<ArgTag, kArgSlots> arg_tags{};
inline std::atomic<std::uint32_t> next_arg{0};
inline PFN_vkCmdCopyBuffer copy_buffer = nullptr;
inline PFN_vkCmdPipelineBarrier pipeline_barrier = nullptr;

// DEBUG (BOOTYTRAP_DRAW_ARGS=1): the first words of each indirect draw's arguments (and its count), copied on the GPU
// right after the draw into a ring, tallied per pipeline when the entry is reused: which draws drew nothing
inline bool draw_args_requested() { return sw::get(sw::DRAW_ARGS); }
constexpr std::uint32_t kDrawArgSlots = 16384;
constexpr std::uint32_t kDrawArgUnwritten = 0xb007b007u;
struct DrawArgTag {
    std::uintptr_t pipeline = 0;
    bool mesh = false;
    bool counted = false;
};
struct DrawArgTally {
    std::uint64_t draws = 0, none = 0, zero_instances = 0, zero_elements = 0, zero_count = 0;
};
inline VkBuffer draw_arg_buffer = VK_NULL_HANDLE;
inline volatile std::uint32_t* draw_arg_words = nullptr;
inline std::array<DrawArgTag, kDrawArgSlots> draw_arg_tags{};
inline std::atomic<std::uint32_t> next_draw_arg{0};
inline std::mutex draw_args_mutex;
inline std::unordered_map<std::uintptr_t, DrawArgTally> draw_args_tally;

// DEBUG (BOOTYTRAP_DRAW_STATS=1): a pipeline-statistics query around each draw (primitives at the clipper, after it,
// fragment invocations), tallied per pipeline when the entry is reused: where a draw's geometry disappears
inline bool draw_stats_requested() { return sw::get(sw::DRAW_STATS); }
constexpr std::uint32_t kDrawStatSlots = 16384;
struct DrawStatTally {
    std::uint64_t draws = 0, no_clipper = 0, no_primitives = 0, no_fragments = 0;
    std::uint64_t clipper = 0, primitives = 0, fragments = 0;
    bool mesh = false;
};
inline VkQueryPool draw_stat_pool = VK_NULL_HANDLE;
inline VkDevice draw_stat_device = VK_NULL_HANDLE;
inline PFN_vkGetQueryPoolResults draw_stat_results = nullptr;
inline std::array<std::pair<std::uintptr_t, bool>, kDrawStatSlots> draw_stat_tags{};
inline std::atomic<std::uint32_t> next_draw_stat{0};
inline std::mutex draw_stats_mutex;
inline std::unordered_map<std::uintptr_t, DrawStatTally> draw_stats_tally;
// DEBUG (BOOTYTRAP_BVH_SNAPSHOT=1, set by the Vulkan device): before each bvh/LeafRehydration dispatch, the bytes it
// reads as the GPU sees them, copied on the GPU; checked once the GPU is past it (and at a stall)
inline void (*bvh_snapshot)(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs, std::uint32_t slot,
                            std::uint32_t command) = nullptr;
inline void (*bvh_snapshot_check)(bool stalled) = nullptr;
// DEBUG (BOOTYTRAP_TABLE_SNAPSHOT=<shader prefix>[,...], set by the Vulkan device): before each matching dispatch,
// the tables its user SGPRs name, copied on the GPU; a hang dump of that dispatch saves these instead of the tables
// as they are when it runs, which the title may have refilled by then (sp198)
// DEBUG (BOOTYTRAP_DRAW_PROBE, set by the Vulkan device): before a draw's rendering scope, its user SGPRs and what they
// point to, as the CPU and the GPU see it
// Returns a device address for the draw's user-data slots 30-31 (BOOTYTRAP_MESH_CAPTURE), or 0.
inline std::uint64_t (*draw_probe)(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs) = nullptr;
inline void (*tree_readback)(VkCommandBuffer, std::uintptr_t, const std::uint32_t*) = nullptr;
inline thread_local std::vector<std::function<void()>>* tree_completed = nullptr;
inline void (*table_snapshot)(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs,
                              std::uint32_t slot, std::uint32_t command) = nullptr;
inline void (*copy_snapshot)(std::uint64_t src_va, std::uint64_t dst_va, std::uint64_t size, std::uint32_t slot,
                             std::uint32_t command) = nullptr;
inline bool make_host_buffer(VkDeviceSize size, VkBuffer& out, VkDeviceMemory& memory, void*& mapped,
                             VkDeviceAddress* address = nullptr);
inline void free_host_buffer(VkBuffer buffer, VkDeviceMemory memory);
inline std::mutex records_mutex;
inline std::vector<ListRecord> records;
inline std::atomic<std::uint64_t> next_serial{1};
inline std::atomic<bool> reported{false};
// Prints a hung dispatch's inputs (set by the Vulkan device); run on a thread of its own, as the report can come from
// a thread that holds the submit mutex.
// A list the GPU started and has not moved on in for 2 s: most likely a hung dispatch. The first such stall writes
// the list as <capture dir>/stall/list_<serial>.txt and logs the pipeline it stopped at: a GPU reset can end the
// process before a device loss is ever reported, and RADV's own hang report (RADV_DEBUG=hang) names no pipeline.
inline void start_stall_watch();
inline void start_fault_watch();
inline bool captured_args(std::uint64_t serial, std::uint32_t command, std::uint32_t (&out)[3]);
inline void write_list_file(const std::string& dir, const ListRecord& r, std::uint32_t done);

inline void (*dump_inputs)(const std::array<std::uint32_t, 35>& user_data, std::uintptr_t pipeline) = nullptr;
// Set by the first dump_inputs call (stall watch or device loss): a later one, after a reset lost VRAM, would only
// overwrite it with what the reset left
inline std::atomic<bool> inputs_dumped{false};
// A dispatch capture (BOOTYTRAP_CAPTURE_DISPATCH) has stopped the queue to save and serve its inputs: no frames come
// until the run ends, and the freeze watch leaves it alone
inline std::atomic<bool> dispatch_capture_open{false};
// A capture's replay asking for images by descriptor table value (need.txt `image <hex>` lines): each one looked up,
// read back and appended to dispatch.txt
inline void (*serve_images)(const std::string& dir, const std::vector<std::uint32_t>& values) = nullptr;
// The list and command dump_inputs is called for
inline std::atomic<std::uint64_t> dump_serial{0};
inline std::atomic<std::uint32_t> dump_command{0};
// The captured dispatch's descriptors and buffers, GPU against title, as log lines (set by the Vulkan device)
inline void (*probe_inputs)(const std::array<std::uint32_t, 35>& user_data, std::uintptr_t pipeline) = nullptr;
// Saves 64 KiB pages (console VAs) into a dump folder as dump_inputs does, adding their range lines to its
// dispatch.txt (set by the Vulkan device): the live capture's answers to a replay (VulkanQueue::capture_and_stop)
inline void (*save_pages)(const std::string& dir, const std::vector<std::uint64_t>& pages) = nullptr;
// The capture dir's subfolder dump_inputs writes: gpu-hang, or dispatch-capture (VulkanQueue, BOOTYTRAP_CAPTURE_DISPATCH)
inline const char* dump_folder = "gpu-hang";
// Names a command's pipeline (set by the Xbox device: its creation origin).
inline std::string (*describe)(std::uintptr_t pipeline) = nullptr;

inline std::mutex names_mutex;
struct PipelineName {
    std::string shader;
    std::uint64_t code_base = 0;
};
inline std::unordered_map<std::uintptr_t, PipelineName> names;

inline bool on();

// The shader a compute pipeline runs, for the report (kept only while the markers are on).
// Kept with markers off too: list_probe's LeafRehydration geometry sync and bvh_coherent_bind pick their pipelines by
// these names (sp463-sp481: with markers off neither ran, and the BVH builder read stale window pages: device loss)
inline void name_pipeline(std::uintptr_t pipeline, const std::string& shader, std::uint64_t code_base) {
    std::lock_guard lock(names_mutex);
    names[pipeline] = {shader, code_base};
}

inline void forget_pipeline(std::uintptr_t pipeline) {
    std::lock_guard lock(names_mutex);
    names.erase(pipeline);
}

inline PipelineName pipeline_info(std::uintptr_t pipeline) {
    std::lock_guard lock(names_mutex);
    const auto it = names.find(pipeline);
    return it == names.end() ? PipelineName{} : it->second;
}

inline std::string pipeline_name(std::uintptr_t pipeline) {
    if (!pipeline) return {};
    {
        std::lock_guard lock(names_mutex);
        if (const auto it = names.find(pipeline); it != names.end()) return it->second.shader;
    }
    return describe ? describe(pipeline) : std::string();
}

inline const char* kind_name(std::uint8_t kind) {
    static const char* const names[] = {
        "TransitionBarrier", "UavBarrier", "AliasingBarrier", "GlobalBarrier", "BufferBarrier", "TextureBarrier",
        "ClearRenderTarget", "ClearDepthStencil", "CopyBuffer", "CopyTexture", "CopyResource", "ResolveSubresource",
        "Predication", "ClearUnorderedAccess", "DiscardResource", "WriteImmediate", "AtomicCopyBuffer", "BeginQuery",
        "EndQuery", "ResolveQueries", "DebugMarker", "ExecuteIndirect", "BuildAccelerationStructure", "Dispatch",
        "Draw", "CopyAccelerationStructure", "AccelerationStructurePostbuild", "CopyMemory", "LabelWait",
        "LabelWrite"};
    return kind < std::size(names) ? names[kind] : "?";
}

// Creates the ring; the device must have VK_AMD_buffer_marker enabled.
inline VkDevice g_device = VK_NULL_HANDLE;
inline PFN_vkGetBufferDeviceAddress g_buffer_address = nullptr;
inline PFN_vkCreateBuffer g_create_buffer = nullptr;
inline PFN_vkGetBufferMemoryRequirements g_requirements_of = nullptr;
inline PFN_vkAllocateMemory g_allocate = nullptr;
inline PFN_vkBindBufferMemory g_bind = nullptr;
inline PFN_vkMapMemory g_map = nullptr;
inline PFN_vkDestroyBuffer g_destroy_buffer = nullptr;
inline PFN_vkFreeMemory g_free = nullptr;
inline VkPhysicalDeviceMemoryProperties g_memory{};

inline bool init(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceMemoryProperties& memory) {
    write = reinterpret_cast<PFN_vkCmdWriteBufferMarkerAMD>(get(device, "vkCmdWriteBufferMarkerAMD"));
    const auto create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(get(device, "vkCreateBuffer"));
    const auto requirements_of =
        reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(get(device, "vkGetBufferMemoryRequirements"));
    const auto allocate = reinterpret_cast<PFN_vkAllocateMemory>(get(device, "vkAllocateMemory"));
    const auto bind = reinterpret_cast<PFN_vkBindBufferMemory>(get(device, "vkBindBufferMemory"));
    const auto map = reinterpret_cast<PFN_vkMapMemory>(get(device, "vkMapMemory"));
    if (!write || !create_buffer || !requirements_of || !allocate || !bind || !map) return false;
    copy_buffer = reinterpret_cast<PFN_vkCmdCopyBuffer>(get(device, "vkCmdCopyBuffer"));
    pipeline_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(get(device, "vkCmdPipelineBarrier"));
    g_device = device;
    g_buffer_address = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(get(device, "vkGetBufferDeviceAddress"));
    g_create_buffer = create_buffer;
    g_requirements_of = requirements_of;
    g_allocate = allocate;
    g_bind = bind;
    g_map = map;
    g_destroy_buffer = reinterpret_cast<PFN_vkDestroyBuffer>(get(device, "vkDestroyBuffer"));
    g_free = reinterpret_cast<PFN_vkFreeMemory>(get(device, "vkFreeMemory"));
    g_memory = memory;
    const auto host_buffer = [&](VkDeviceSize size, VkBuffer& out, void*& mapped) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = size;
        info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (create_buffer(device, &info, nullptr, &out) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        requirements_of(device, out, &req);
        constexpr VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        std::uint32_t type = UINT32_MAX;
        for (std::uint32_t i = 0; i < memory.memoryTypeCount && type == UINT32_MAX; ++i)
            if ((req.memoryTypeBits >> i & 1) && (memory.memoryTypes[i].propertyFlags & want) == want &&
                !(memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                type = i;
        if (type == UINT32_MAX) return false;
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = req.size;
        alloc.memoryTypeIndex = type;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (allocate(device, &alloc, nullptr, &mem) != VK_SUCCESS || bind(device, out, mem, 0) != VK_SUCCESS ||
            map(device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
            return false;
        std::memset(mapped, 0, size);
        return true;
    };
    void* mapped = nullptr;
    if (!host_buffer(kSlots * sizeof(Slot), buffer, mapped)) return false;
    void* args = nullptr;
    if (copy_buffer && pipeline_barrier && host_buffer(kArgSlots * 16, arg_buffer, args))
        arg_words = static_cast<volatile std::uint32_t*>(args);
    if (draw_stats_requested()) {
        const auto create_pool = reinterpret_cast<PFN_vkCreateQueryPool>(get(device, "vkCreateQueryPool"));
        draw_stat_results = reinterpret_cast<PFN_vkGetQueryPoolResults>(get(device, "vkGetQueryPoolResults"));
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        info.queryCount = kDrawStatSlots;
        info.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                                  VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT |
                                  VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
        if (create_pool && draw_stat_results && create_pool(device, &info, nullptr, &draw_stat_pool) == VK_SUCCESS) {
            draw_stat_device = device;
            BT_INFO("gpu markers", "draw statistics: a query around every draw, tallied per pipeline\n");
        }
    }
    void* draw_args = nullptr;
    if (draw_args_requested() && copy_buffer && pipeline_barrier &&
        host_buffer(kDrawArgSlots * 16, draw_arg_buffer, draw_args)) {
        draw_arg_words = static_cast<volatile std::uint32_t*>(draw_args);
        BT_INFO("gpu markers", "indirect draw arguments: copied after each draw, tallied per pipeline\n");
    }
    records.resize(kSlots);
    slots = static_cast<volatile Slot*>(mapped);
    BT_INFO("gpu markers", "on: a marker after every replayed command, %u list slots\n", kSlots);
    start_stall_watch();
    start_fault_watch();
    return true;
}

inline bool on() { return slots != nullptr; }

// Fault watch: a sampler records, with the wall clock, each change in how far a recent list has got (the marker slots,
// every millisecond); run-game.sh writes the kernel's timestamp of a GE1 page fault to <capture>\ge1-trigger, and the
// lists the GPU had started and not finished at that moment are logged with the command each was at, and written to
// <capture>\ge1-<n>. The fault does not stop the GPU (the read gets zeros), so a dump of what runs when the line
// arrives, tens of ms later, would show other work.
struct Progress {
    std::int64_t us;  // system clock, microseconds since 1970: the kernel log's realtime stamps
    std::uint64_t serial;
    std::uint32_t done;
};
constexpr std::size_t kProgress = 1u << 20;
inline std::mutex progress_mutex;
inline std::vector<Progress> progress;  // a ring
inline std::size_t progress_next = 0;

inline std::int64_t wall_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

inline void report_fault_at(const std::string& dir, std::int64_t at_us, unsigned n) {
    // Each list's last change at or before the fault, and whether it had started before it
    std::unordered_map<std::uint64_t, std::uint32_t> state;
    std::unordered_map<std::uint64_t, std::int64_t> first_seen;
    std::size_t held = 0, nearby = 0;
    std::int64_t oldest = INT64_MAX, newest = INT64_MIN;
    {
        std::lock_guard lock(progress_mutex);
        const std::size_t size = progress.size();
        for (std::size_t k = 0; k < size; ++k) {
            const Progress& e = progress[(progress_next + k) % size];
            if (!e.serial) continue;
            ++held;
            oldest = std::min(oldest, e.us);
            newest = std::max(newest, e.us);
            if (e.us > at_us - 50000 && e.us < at_us + 50000) ++nearby;
            if (e.us > at_us) continue;
            state[e.serial] = e.done;
            first_seen.emplace(e.serial, e.us);
        }
    }
    // Lists with progress within 5 ms either side: a list that starts and ends between two samples shows only as done
    {
        struct Near {
            std::int64_t first_us = 0;
            std::uint32_t before = ~0u, after = ~0u;
        };
        std::unordered_map<std::uint64_t, Near> around;
        {
            std::lock_guard lock(progress_mutex);
            const std::size_t size = progress.size();
            for (std::size_t k = 0; k < size; ++k) {
                const Progress& e = progress[(progress_next + k) % size];
                if (!e.serial || e.us < at_us - 5000 || e.us > at_us + 5000) continue;
                Near& a = around[e.serial];
                if (!a.first_us) a.first_us = e.us;
                if (e.us <= at_us) a.before = e.done;
                else if (a.after == ~0u) a.after = e.done;
            }
        }
        char sub[32];
        std::snprintf(sub, sizeof(sub), "%cge1-%u-near", bootytrap::log::kSeparator, n);
        std::lock_guard lock(records_mutex);
        for (const auto& [serial, a] : around) {
            const ListRecord& r = records[serial % kSlots];
            if (r.serial != serial || !r.count || r.kinds.size() < r.count || r.pipelines.size() < r.count) continue;
            const std::uint32_t at = a.before != ~0u ? a.before : 0;
            BT_WARN("gpu markers", "GE1 fault %u near: list %llu (%u commands), %s %u, %s %u, first seen %+lld us; at "
                    "command %u: %s %s\n", n, (unsigned long long)serial, r.count, "done before", a.before == ~0u ? 0 : a.before,
                    "after", a.after == ~0u ? r.count : a.after, (long long)(a.first_us - at_us), std::min(at, r.count - 1),
                    kind_name(r.kinds[std::min(at, r.count - 1)]), pipeline_name(r.pipelines[std::min(at, r.count - 1)]).c_str());
            write_list_file(dir + sub, r, at);
        }
    }
    BT_WARN("gpu markers", "GE1 fault %u: %zu progress records from %lld to %lld us (fault %lld us after the oldest, "
            "%lld us before the newest, now %lld), %zu within 50 ms of it\n", n, held, (long long)oldest,
            (long long)newest, (long long)(at_us - oldest), (long long)(newest - at_us), (long long)wall_us(), nearby);
    char sub[32];
    std::snprintf(sub, sizeof(sub), "%cge1-%u", bootytrap::log::kSeparator, n);
    const std::string out = dir + sub;
    std::size_t shown = 0;
    std::lock_guard lock(records_mutex);
    for (const auto& [serial, done] : state) {
        const ListRecord& r = records[serial % kSlots];
        if (r.serial != serial || done >= r.count || r.kinds.size() < r.count || r.pipelines.size() < r.count)
            continue;  // finished by then, or its record reused since
        const std::int64_t age_ms = (at_us - first_seen[serial]) / 1000;
        BT_WARN("gpu markers", "GE1 fault %u: list %llu was at command %u of %u (seen %lld ms before): %s %s\n", n,
                (unsigned long long)serial, done, r.count, (long long)age_ms, kind_name(r.kinds[done]),
                pipeline_name(r.pipelines[done]).c_str());
        write_list_file(out, r, done);
        ++shown;
    }
    BT_WARN("gpu markers", "GE1 fault %u at %lld us: %zu list(s) in flight, their commands in %s\n", n,
            (long long)at_us, shown, out.c_str());
}

inline void start_fault_watch() {
    if (!sw::is_set(sw::CAPTURE_DIR)) return;
    progress.assign(kProgress, Progress{});
    const std::string dir = sw::get(sw::CAPTURE_DIR);
    std::thread([] { rt::os::name_this_thread("bt-markers");
        std::vector<std::uint32_t> last(kSlots, ~0u);
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const std::uint64_t end = next_serial.load(std::memory_order_relaxed);
            const std::uint64_t begin = end > 1024 ? end - 1024 : 1;
            const std::int64_t now = wall_us();
            for (std::uint64_t serial = begin; serial < end; ++serial) {
                const std::uint32_t slot = std::uint32_t(serial % kSlots);
                if (slots[slot].started != std::uint32_t(serial)) continue;
                const std::uint32_t done = slots[slot].done;
                const std::uint32_t key = done ^ (std::uint32_t(serial) << 20);
                if (last[slot] == key) continue;
                last[slot] = key;
                std::lock_guard lock(progress_mutex);
                progress[progress_next] = {now, serial, done};
                progress_next = (progress_next + 1) % progress.size();
            }
        }
    }).detach();
    std::thread([dir] { rt::os::name_this_thread("bt-markers");
        const std::string trigger = dir + bootytrap::log::kSeparator + "ge1-trigger";
        unsigned n = 0;
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            std::FILE* f = std::fopen(trigger.c_str(), "r");
            if (!f) continue;
            long long us = 0;
            std::vector<long long> stamps;
            while (std::fscanf(f, "%lld", &us) == 1) stamps.push_back(us);
            std::fclose(f);
            std::remove(trigger.c_str());
            for (const long long t : stamps) report_fault_at(dir, t, ++n);
        }
    }).detach();
    BT_INFO("gpu markers", "fault watch on: list progress sampled every 1 ms for GE1 faults\n");
}

inline void start_stall_watch() {
    if (!sw::is_set(sw::CAPTURE_DIR)) return;
    // BOOTYTRAP_STALL_MS: how long the oldest unfinished list may stand still (default 2000). Below the kernel's
    // compute lockup timeout, or the reset ends the process first (h16: the ring was reset about 1 s in)
    const long stall_ms = long(std::max<std::uint64_t>(50, std::min<std::uint64_t>(sw::get(sw::STALL_MS), LONG_MAX)));
    std::thread([dir = sw::get(sw::CAPTURE_DIR) + bootytrap::log::kSeparator + "stall", stall_ms] { rt::os::name_this_thread("bt-markers");
        std::uint64_t serial = 0;
        std::uint32_t done = 0;
        bool reported = false;  // for this (serial, done); a stall that moves on again was only a long command
        auto since = std::chrono::steady_clock::now();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(200L, stall_ms / 4)));
            if (bvh_snapshot_check) bvh_snapshot_check(false);
            // The oldest list that started and has not finished
            std::uint64_t oldest = 0;
            std::uint32_t at = 0;
            {
                std::lock_guard lock(records_mutex);
                for (std::uint32_t s = 0; s < kSlots; ++s) {
                    const ListRecord& r = records[s];
                    if (!r.serial || slots[s].started != std::uint32_t(r.serial) || slots[s].done >= r.count) continue;
                    if (!oldest || r.serial < oldest) {
                        oldest = r.serial;
                        at = slots[s].done;
                    }
                }
            }
            const auto now = std::chrono::steady_clock::now();
            if (!oldest || oldest != serial || at != done) {
                if (reported) {
                    BT_WARN("gpu markers", "list %llu moved on after %lld ms: the stall above was a long command\n",
                            (unsigned long long)serial,
                            (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - since).count());
                    // Its input dump was not the hang's: the next stall (or the device loss) dumps again, over it
                    // (test73: a 727 ms IrradianceCache pass took the dump, the resolve that faulted next had none)
                    inputs_dumped = false;
                }
                reported = false;
                serial = oldest;
                done = at;
                since = now;
                continue;
            }
            if (reported || now - since < std::chrono::milliseconds(stall_ms)) continue;
            // Every list the GPU started and has not finished, the oldest first in the log: with several queues the
            // one that hangs need not be the oldest
            std::array<std::uint32_t, 35> stuck_data{};
            std::uintptr_t stuck_pipeline = 0;
            std::uint64_t stuck_serial = 0;
            std::uint32_t stuck_command = 0;
            {
                std::lock_guard lock(records_mutex);
                for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
                    const ListRecord& r = records[slot];
                    if (!r.serial || slots[slot].started != std::uint32_t(r.serial) || slots[slot].done >= r.count)
                        continue;
                    const std::uint32_t d = slots[slot].done;
                    write_list_file(dir, r, d);
                    BT_WARN("gpu markers", "list %llu (queue %p) has not finished, at command %u of %u (%ld ms after "
                            "the oldest stopped): %s %s\n", (unsigned long long)r.serial, r.queue, d, r.count, stall_ms,
                            kind_name(r.kinds[d]), pipeline_name(r.pipelines[d]).c_str());
                    if (std::uint32_t g[3]; d < r.count && r.kinds[d] == 21 && captured_args(r.serial, d, g))
                        BT_WARN("gpu markers", "list %llu command %u read group counts %u %u %u\n",
                                (unsigned long long)r.serial, d, g[0], g[1], g[2]);
                    const bool dispatch = r.kinds[d] == 23 || (r.kinds[d] == 21 && r.user_data[d][34] == ~0u);
                    if (dispatch && !stuck_pipeline && d < r.user_data.size()) {
                        stuck_data = r.user_data[d];
                        stuck_pipeline = r.pipelines[d];
                        stuck_serial = r.serial;
                        stuck_command = d;
                    }
                }
            }
            if (bvh_snapshot_check) bvh_snapshot_check(true);
            // The stuck dispatch's inputs, once a run, while the GPU still holds them: a hang the kernel resets
            // without the title seeing a device loss (sp135) leaves no gpu-hang dump otherwise. Its own thread: the
            // dump takes the submit mutex, which a stuck submission may hold.
            if (stuck_pipeline && dump_inputs && !inputs_dumped.exchange(true)) {
                dump_serial = stuck_serial;
                dump_command = stuck_command;
                std::thread([stuck_data, stuck_pipeline] { rt::os::name_this_thread("bt-markers"); dump_inputs(stuck_data, stuck_pipeline); }).detach();
            }
            reported = true;
        }
    }).detach();
}

// A slot for a list about to be written into a command buffer (kSlots when off); marks its start.
template<typename Commands, typename PipelineOf, typename UserDataOf>
std::uint32_t begin(VkCommandBuffer cb, const Commands& commands, PipelineOf&& pipeline_of, UserDataOf&& user_data_of) {
    if (!on()) return kSlots;
    const std::uint64_t serial = next_serial.fetch_add(1);
    const std::uint32_t slot = std::uint32_t(serial % kSlots);
    if (emitted) emitted->push_back(serial);
    {
        std::lock_guard lock(records_mutex);
        ListRecord& r = records[slot];
        r.serial = serial;
        r.queue = recording_queue;
        r.count = std::uint32_t(commands.size());
        r.kinds.resize(commands.size());
        r.pipelines.resize(commands.size());
        r.user_data.resize(commands.size());
        for (std::size_t i = 0; i < commands.size(); ++i) {
            r.kinds[i] = std::uint8_t(commands[i].index());
            r.pipelines[i] = pipeline_of(commands[i]);
            r.user_data[i] = user_data_of(commands[i]);
        }
        slots[slot].started = 0;
        slots[slot].done = 0;
    }
    static const bool writes = sw::get(sw::GPU_MARKERS_WRITES);
    if (writes) write(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, buffer, slot * sizeof(Slot), std::uint32_t(serial));
    return slot;
}

// The lists of a command buffer: serial range, commands, and its most used pipelines with their counts
inline std::string list_summary(const std::vector<std::uint64_t>& serials) {
    if (serials.empty()) return "no marked lists";
    std::map<std::uintptr_t, std::uint32_t> uses;
    std::uint32_t commands = 0;
    {
        std::lock_guard lock(records_mutex);
        for (const std::uint64_t serial : serials) {
            const ListRecord& r = records[serial % kSlots];
            if (r.serial != serial) continue;
            commands += r.count;
            for (const std::uintptr_t p : r.pipelines)
                if (p) ++uses[p];
        }
    }
    std::vector<std::pair<std::uint32_t, std::uintptr_t>> top;
    for (const auto& [p, n] : uses) top.emplace_back(n, p);
    std::sort(top.rbegin(), top.rend());
    std::string out = "lists " + std::to_string(serials.front()) + ".." + std::to_string(serials.back()) + " (" +
                      std::to_string(serials.size()) + "), " + std::to_string(commands) + " commands, " +
                      std::to_string(uses.size()) + " pipelines:";
    for (std::size_t i = 0; i < top.size() && i < 6; ++i)
        out += " " + pipeline_name(top[i].second) + " x" + std::to_string(top[i].first);
    return out;
}

// Commands [0, completed) of the slot's list are done once the GPU passes this point. With GPU_MARKERS_TOP the write
// happens when the command processor reaches it (issued, not finished): no end-of-pipe event per command, for runs
// that must keep the GPU's overlap (sp463-sp467: device losses only with markers off)
inline void reached(VkCommandBuffer cb, std::uint32_t slot, std::uint32_t completed) {
    if (slot >= kSlots) return;
    // GPU_MARKERS_LISTS: only the list's end, so the stall watch still sees lists finish (sp470: with no end write every
    // list looked stuck at command 0, and the watch's umr wave halt reset the GPU)
    static const bool lists_only = sw::get(sw::GPU_MARKERS_LISTS);
    if (lists_only) {
        std::lock_guard lock(records_mutex);
        if (completed < records[slot].count) return;
    }
    static const bool top = sw::get(sw::GPU_MARKERS_TOP);
    static const bool writes = sw::get(sw::GPU_MARKERS_WRITES);
    if (writes) write(cb, top ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, buffer,
          slot * sizeof(Slot) + 4, completed);
    if (BoundaryTimes* t = boundary_times; t && t->tags.size() < t->capacity) {
        std::uint64_t serial;
        {
            std::lock_guard lock(records_mutex);
            serial = records[slot].serial;
        }
        t->write_timestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, t->pool, std::uint32_t(t->tags.size()));
        t->tags.emplace_back(serial, completed);
    }
}

// The commands that took longest between their boundary timestamps (`ticks` per query, in ns per tick)
inline std::vector<std::string> slowest_commands(const BoundaryTimes& t, const std::vector<std::uint64_t>& ticks,
                                                 double ns_per_tick, std::size_t show) {
    struct Item {
        double ms;
        std::uint64_t serial;
        std::uint32_t command;
    };
    std::vector<Item> items;
    for (std::size_t i = 1; i < t.tags.size() && i < ticks.size(); ++i) {
        const auto& [serial, done] = t.tags[i];
        if (t.tags[i - 1].first != serial || t.tags[i - 1].second + 1 != done || ticks[i] < ticks[i - 1]) continue;
        items.push_back({double(ticks[i] - ticks[i - 1]) * ns_per_tick / 1e6, serial, done - 1});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.ms > b.ms; });
    std::vector<std::string> lines;
    char line[160];
    for (std::size_t i = 0; i < items.size() && i < show; ++i) {
        std::string out;
        std::uint32_t groups[3];
        const bool counted = captured_args(items[i].serial, items[i].command, groups);
        std::lock_guard lock(records_mutex);
        const ListRecord& r = records[items[i].serial % kSlots];
        const bool known = r.serial == items[i].serial && items[i].command < r.count;
        std::snprintf(line, sizeof(line), "  %7.2f ms list %llu command %u %s ", items[i].ms,
                      (unsigned long long)items[i].serial, items[i].command,
                      known ? kind_name(r.kinds[items[i].command]) : "?");
        out += line;
        if (counted) {
            std::snprintf(line, sizeof(line), "groups %u x %u x %u ", groups[0], groups[1], groups[2]);
            out += line;
        }
        if (known) out += pipeline_name(r.pipelines[items[i].command]).substr(0, 120);
        lines.push_back(std::move(out));
    }
    return lines;
}

// BOOTYTRAP_GPU_TIME=draws: every timed command's GPU time summed by pipeline over the run (sp530: the game's GPU
// engine was ~90% busy in-game; which work it is). Between two bottom-of-pipe timestamps, so overlapping commands are
// charged to the one that finished later: a ranking, not exact per-draw costs
struct PipelineTime {
    double ms = 0;
    std::uint64_t commands = 0;
};
inline std::mutex pipeline_times_mutex;
inline std::unordered_map<std::uintptr_t, PipelineTime> pipeline_times;

inline std::vector<std::string> take_pipeline_times(double frames, std::size_t show);

inline void note_command_times(const BoundaryTimes& t, const std::vector<std::uint64_t>& ticks, double ns_per_tick) {
    static const bool reporter = [] {  // every 10 s: the top pipelines by GPU time since the last report
        std::thread([] { rt::os::name_this_thread("bt-markers");
            std::uint64_t presents = stats::present_x.count.load();
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(10));
                const std::uint64_t p = stats::present_x.count.load();
                const double frames = p > presents ? double(p - presents) : 1.0;
                presents = p;
                for (const std::string& line : take_pipeline_times(frames, 60)) BT_INFO("gpu pipelines", "%s\n", line.c_str());
            }
        }).detach();
        return true;
    }();
    (void)reporter;
    std::vector<std::pair<std::uintptr_t, double>> found;
    {
        std::lock_guard lock(records_mutex);
        for (std::size_t i = 1; i < t.tags.size() && i < ticks.size(); ++i) {
            const auto& [serial, done] = t.tags[i];
            if (t.tags[i - 1].first != serial || t.tags[i - 1].second + 1 != done || ticks[i] < ticks[i - 1]) continue;
            const ListRecord& r = records[serial % kSlots];
            const std::uint32_t command = done - 1;
            std::uintptr_t pipeline = r.serial == serial && command < r.count ? r.pipelines[command] : 0;
            // a command without a pipeline is counted by its kind (1 + Command index), named in take_pipeline_times
            if (!pipeline && r.serial == serial && command < r.count && command < r.kinds.size())
                pipeline = 1 + std::uintptr_t(r.kinds[command]);
            found.push_back({pipeline, double(ticks[i] - ticks[i - 1]) * ns_per_tick / 1e6});
        }
    }
    std::lock_guard lock(pipeline_times_mutex);
    for (const auto& [pipeline, ms] : found) {
        PipelineTime& p = pipeline_times[pipeline];
        p.ms += ms;
        ++p.commands;
    }
}

// The top `show` pipelines by GPU time since the last call, as ms per frame over `frames`
inline std::vector<std::string> take_pipeline_times(double frames, std::size_t show) {
    std::vector<std::pair<std::uintptr_t, PipelineTime>> all;
    {
        std::lock_guard lock(pipeline_times_mutex);
        all.assign(pipeline_times.begin(), pipeline_times.end());
        pipeline_times.clear();
    }
    std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    double total = 0;
    for (const auto& [p, t] : all) total += t.ms;
    std::vector<std::string> lines;
    char line[160];
    std::snprintf(line, sizeof(line), "timed commands: %.1f ms/frame over %zu pipelines", total / frames, all.size());
    lines.emplace_back(line);
    double shown = 0, rest_commands = 0;
    for (std::size_t i = 0; i < all.size(); ++i)
        if (i < show) shown += all[i].second.ms;
        else rest_commands += double(all[i].second.commands);
    std::snprintf(line, sizeof(line), "the top %zu: %.1f ms/frame (%.0f%%); the other %zu: %.1f ms/frame in %.0f commands",
                  std::min(show, all.size()), shown / frames, total > 0 ? 100.0 * shown / total : 0.0,
                  all.size() > show ? all.size() - show : 0, (total - shown) / frames, rest_commands / frames);
    lines.emplace_back(line);
    for (std::size_t i = 0; i < all.size() && i < show; ++i) {
        std::snprintf(line, sizeof(line), "  %6.2f ms/frame %6.1f%% %7.1f/frame  ", all[i].second.ms / frames,
                      total > 0 ? 100.0 * all[i].second.ms / total : 0.0, double(all[i].second.commands) / frames);
        const std::uintptr_t key = all[i].first;
        lines.push_back(line + (key > 256 ? pipeline_name(key).substr(0, 140)
                                : key ? std::string("(no pipeline) ") + kind_name(std::uint8_t(key - 1))
                                      : std::string("(no pipeline)")));
    }
    return lines;
}

// Whether indirect group counts are copied (capture_args): draws then need a render pass each, the copy goes outside
inline bool args_capture_on() {
    static const bool on = sw::get(sw::GPU_MARKERS_ARGS);
    return on && arg_words;
}

// Copies an indirect dispatch's group counts as the GPU sees them, after the writes before it
// Returns the ring entry the copy went to (kArgSlots when none)
inline std::uint32_t capture_args(VkCommandBuffer cb, VkBuffer source, VkDeviceSize offset, std::uint32_t slot,
                                  std::uint32_t command) {
    static const bool on = sw::get(sw::GPU_MARKERS_ARGS);
    if (slot >= kSlots || !arg_words || !on) return kArgSlots;
    const std::uint32_t at = next_arg.fetch_add(1) % kArgSlots;
    {
        std::lock_guard lock(records_mutex);
        arg_tags[at] = {records[slot].serial, command};
    }
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr,
                     0, nullptr);
    const VkBufferCopy region{offset, VkDeviceSize(at) * 16, 12};
    copy_buffer(cb, source, arg_buffer, 1, &region);
    return at;
}

// DEBUG (BOOTYTRAP_ARGS_COPY=1): an indirect dispatch reads its group counts from the capture copy, not title memory
inline bool args_copy_on() { return sw::get(sw::ARGS_COPY); }

// The capture copy at `at`, ready for an indirect dispatch to read
inline void args_ready(VkCommandBuffer cb) {
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1, &barrier, 0,
                     nullptr, 0, nullptr);
}

// The captured group counts of command `command` of list `serial`; records_mutex held
// The tally of every reused ring entry the GPU has written (draw_args_mutex held)
inline void tally_draw_args(std::uint32_t at) {
    const DrawArgTag& tag = draw_arg_tags[at];
    if (!tag.pipeline) return;
    const volatile std::uint32_t* w = draw_arg_words + std::size_t(at) * 4;
    if (w[0] == kDrawArgUnwritten || (tag.counted && w[3] == kDrawArgUnwritten)) return;
    DrawArgTally& t = draw_args_tally[tag.pipeline];
    ++t.draws;
    // A mesh draw's three group counts; a draw's vertex or index count, then its instance count
    const bool zero_elements = tag.mesh ? (w[0] == 0 || w[1] == 0 || w[2] == 0) : w[0] == 0;
    const bool zero_instances = !tag.mesh && w[1] == 0;
    const bool zero_count = tag.counted && w[3] == 0;
    t.zero_elements += zero_elements;
    t.zero_instances += zero_instances;
    t.zero_count += zero_count;
    t.none += zero_elements || zero_instances || zero_count;
}

// Every 5 s: the pipelines with the most indirect draws, and how many of those drew nothing
inline void report_draw_args() {
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(5)) return;
    last = now;
    std::vector<std::pair<std::uintptr_t, DrawArgTally>> rows(draw_args_tally.begin(), draw_args_tally.end());
    DrawArgTally all;
    for (const auto& [p, t] : rows) {
        all.draws += t.draws;
        all.none += t.none;
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.draws > b.second.draws; });
    BT_INFO("draw args", "%llu indirect draws tallied, %llu drew nothing, %zu pipelines\n",
            (unsigned long long)all.draws, (unsigned long long)all.none, rows.size());
    for (std::size_t i = 0; i < rows.size() && i < 30; ++i) {
        const DrawArgTally& t = rows[i].second;
        BT_INFO("draw args", "  %7llu draws, %7llu nothing (instances 0: %llu, elements 0: %llu, count 0: %llu) %s\n",
                (unsigned long long)t.draws, (unsigned long long)t.none, (unsigned long long)t.zero_instances,
                (unsigned long long)t.zero_elements, (unsigned long long)t.zero_count,
                pipeline_name(rows[i].first).substr(0, 140).c_str());
    }
}

// After an indirect draw, outside its render pass: its first three argument words, and its count when it has a
// count buffer, into the ring
inline void capture_draw_args(VkCommandBuffer cb, VkBuffer arguments, VkDeviceSize offset, VkBuffer count_buffer,
                              VkDeviceSize count_offset, std::uintptr_t pipeline, bool mesh) {
    if (!draw_arg_words) return;
    const std::uint32_t at = next_draw_arg.fetch_add(1) % kDrawArgSlots;
    {
        std::lock_guard lock(draw_args_mutex);
        tally_draw_args(at);
        report_draw_args();
        draw_arg_tags[at] = {pipeline, mesh, count_buffer != VK_NULL_HANDLE};
        volatile std::uint32_t* w = draw_arg_words + std::size_t(at) * 4;
        for (int i = 0; i < 4; ++i) w[i] = kDrawArgUnwritten;
    }
    VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    pipeline_barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr,
                     0, nullptr);
    const VkBufferCopy region{offset, VkDeviceSize(at) * 16, 12};
    copy_buffer(cb, arguments, draw_arg_buffer, 1, &region);
    if (count_buffer) {
        const VkBufferCopy count{count_offset, VkDeviceSize(at) * 16 + 12, 4};
        copy_buffer(cb, count_buffer, draw_arg_buffer, 1, &count);
    }
}

// Every 5 s: the pipelines with the most draws, and how many lost their geometry before or at the clipper
inline void report_draw_stats() {
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(5)) return;
    last = now;
    std::vector<std::pair<std::uintptr_t, DrawStatTally>> rows(draw_stats_tally.begin(), draw_stats_tally.end());
    DrawStatTally mesh, other;
    for (const auto& [p, t] : rows) {
        DrawStatTally& sum = t.mesh ? mesh : other;
        sum.draws += t.draws;
        sum.no_clipper += t.no_clipper;
        sum.no_fragments += t.no_fragments;
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.draws > b.second.draws; });
    BT_INFO("draw stats", "mesh draws %llu (%llu no primitives at the clipper, %llu no fragments); other draws %llu "
            "(%llu, %llu); %zu pipelines\n", (unsigned long long)mesh.draws, (unsigned long long)mesh.no_clipper,
            (unsigned long long)mesh.no_fragments, (unsigned long long)other.draws,
            (unsigned long long)other.no_clipper, (unsigned long long)other.no_fragments, rows.size());
    for (std::size_t i = 0; i < rows.size() && i < 30; ++i) {
        const DrawStatTally& t = rows[i].second;
        BT_INFO("draw stats", "  %6llu draws: %6llu none at clipper, %6llu none after, %6llu no fragments; "
                "sums %llu / %llu / %llu %s\n", (unsigned long long)t.draws, (unsigned long long)t.no_clipper,
                (unsigned long long)t.no_primitives, (unsigned long long)t.no_fragments,
                (unsigned long long)t.clipper, (unsigned long long)t.primitives, (unsigned long long)t.fragments,
                pipeline_name(rows[i].first).substr(0, 400).c_str());
    }
}

// Before a draw's rendering scope: tallies the ring entry it reuses (when its results are ready), resets it and
// names it. The query index to begin and end inside the scope; kDrawStatSlots when off.
inline std::uint32_t draw_stats_reset(VkCommandBuffer cb, PFN_vkCmdResetQueryPool reset, std::uintptr_t pipeline,
                                      bool mesh) {
    if (!draw_stat_pool || !reset) return kDrawStatSlots;
    const std::uint32_t at = next_draw_stat.fetch_add(1) % kDrawStatSlots;
    {
        std::lock_guard lock(draw_stats_mutex);
        const auto [old, old_mesh] = draw_stat_tags[at];
        std::uint64_t r[4] = {};
        if (old && draw_stat_results(draw_stat_device, draw_stat_pool, at, 1, sizeof(r), r, sizeof(r),
                                     VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) == VK_SUCCESS &&
            r[3]) {
            DrawStatTally& t = draw_stats_tally[old];
            t.mesh = old_mesh;
            ++t.draws;
            t.no_clipper += r[0] == 0;
            t.no_primitives += r[1] == 0;
            t.no_fragments += r[2] == 0;
            t.clipper += r[0];
            t.primitives += r[1];
            t.fragments += r[2];
        }
        report_draw_stats();
        draw_stat_tags[at] = {pipeline, mesh};
    }
    reset(cb, draw_stat_pool, at, 1);
    return at;
}

inline bool captured_args(std::uint64_t serial, std::uint32_t command, std::uint32_t (&out)[3]) {
    if (!arg_words) return false;
    for (std::uint32_t k = 0; k < kArgSlots; ++k)
        if (arg_tags[k].serial == serial && arg_tags[k].command == command) {
            for (int c = 0; c < 3; ++c) out[c] = arg_words[k * 4 + c];
            return true;
        }
    return false;
}

// One unfinished list as <dir>/list_<serial>.txt, one line per command (dispatches: user SGPRs, then the group
// counts), `done` marked as where it stopped. records_mutex held.
inline void write_list_file(const std::string& dir, const ListRecord& r, std::uint32_t done) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    char name[96];
    std::snprintf(name, sizeof(name), "%clist_%llu.txt", bootytrap::log::kSeparator, (unsigned long long)r.serial);
    std::FILE* f = std::fopen((dir + name).c_str(), "w");
    if (!f) {
        BT_WARN("gpu markers", "cannot write %s%s\n", dir.c_str(), name);
        return;
    }
        std::fprintf(f, "list %llu: %u of %u commands done\n", (unsigned long long)r.serial, done, r.count);
        for (std::uint32_t i = 0; i < r.count; ++i) {
            std::fprintf(f, "%u %s %s%s", i, kind_name(r.kinds[i]), pipeline_name(r.pipelines[i]).c_str(),
                         i == done ? "  <- stopped here" : "");
            const bool has_data = i < r.user_data.size() &&
                                  std::any_of(r.user_data[i].begin(), r.user_data[i].begin() + 32,
                                              [](std::uint32_t w) { return w != 0; });
            if (i < r.user_data.size() &&
                (r.kinds[i] == 23 || (r.kinds[i] == 21 && r.user_data[i][34] == ~0u) || has_data)) {
                std::fprintf(f, " |");
                for (std::uint32_t w : r.user_data[i]) std::fprintf(f, " %08x", w);
                if (std::uint32_t g[3]; r.kinds[i] == 21 && captured_args(r.serial, i, g))
                    std::fprintf(f, " | groups read %u %u %u", g[0], g[1], g[2]);
            } else if (i < r.user_data.size() && std::strcmp(kind_name(r.kinds[i]), "LabelWait") == 0) {
                const auto& w = r.user_data[i];
                const std::uint64_t address = w[0] | std::uint64_t(w[1]) << 32, reference = w[2] | std::uint64_t(w[3]) << 32;
                std::fprintf(f, " | 0x%llx func %u reference 0x%llx", (unsigned long long)address, w[4],
                             (unsigned long long)reference);
            } else if (i < r.user_data.size() && std::strcmp(kind_name(r.kinds[i]), "LabelWrite") == 0) {
                const auto& w = r.user_data[i];
                const std::uint64_t address = w[0] | std::uint64_t(w[1]) << 32, value = w[2] | std::uint64_t(w[3]) << 32;
                std::fprintf(f, " | 0x%llx = 0x%llx%s", (unsigned long long)address, (unsigned long long)value,
                             w[4] ? " (timestamp)" : "");
            }
            std::fprintf(f, "\n");
        }
    std::fclose(f);
    BT_WARN("gpu markers", "list %llu's commands are in %s%s\n", (unsigned long long)r.serial, dir.c_str(), name);
}

// With `address`, the buffer is also a storage buffer shaders write through its device address.
inline bool make_host_buffer(VkDeviceSize size, VkBuffer& out, VkDeviceMemory& memory, void*& mapped,
                             VkDeviceAddress* address) {
    if (!g_device || !g_create_buffer) return false;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (address) info.usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (g_create_buffer(g_device, &info, nullptr, &out) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    g_requirements_of(g_device, out, &req);
    constexpr VkMemoryPropertyFlags want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::uint32_t type = UINT32_MAX;
    for (std::uint32_t i = 0; i < g_memory.memoryTypeCount && type == UINT32_MAX; ++i)
        if ((req.memoryTypeBits >> i & 1) && (g_memory.memoryTypes[i].propertyFlags & want) == want &&
            !(g_memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            type = i;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = type;
    VkMemoryAllocateFlagsInfo flags{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    if (address) alloc.pNext = &flags;
    if (type == UINT32_MAX || g_allocate(g_device, &alloc, nullptr, &memory) != VK_SUCCESS) {
        g_destroy_buffer(g_device, out, nullptr);
        return false;
    }
    if (g_bind(g_device, out, memory, 0) != VK_SUCCESS || g_map(g_device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
        free_host_buffer(out, memory);
        return false;
    }
    if (address) {
        if (!g_buffer_address) return false;
        VkBufferDeviceAddressInfo bda{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bda.buffer = out;
        *address = g_buffer_address(g_device, &bda);
    }
    return true;
}

inline void free_host_buffer(VkBuffer buffer, VkDeviceMemory memory) {
    if (buffer) g_destroy_buffer(g_device, buffer, nullptr);
    if (memory) g_free(g_device, memory, nullptr);
}

inline void report_once();
inline std::atomic<bool> report_finished{false};

// Once, at the first sign of a lost device: the lists the GPU started and did not finish, oldest first. A caller that
// comes second waits for the first one's report (up to 30 s): whoever hands the loss on to the title must not return
// before it is written, as the title ends the process on DEVICE_REMOVED (a debug break at game+0x2474606).
inline void report() {
    if (!on()) return;
    if (reported.exchange(true)) {
        for (int i = 0; i < 3000 && !report_finished.load(std::memory_order_acquire); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return;
    }
    report_once();
    report_finished.store(true, std::memory_order_release);
}

inline void report_once() {
    struct Open {
        std::uint64_t serial;
        std::uint32_t slot, done;
    };
    std::vector<Open> open;
    std::lock_guard lock(records_mutex);
    for (std::uint32_t s = 0; s < kSlots; ++s) {
        const ListRecord& r = records[s];
        if (!r.serial || slots[s].started != std::uint32_t(r.serial)) continue;
        const std::uint32_t done = slots[s].done;
        if (done < r.count) open.push_back({r.serial, s, done});
    }
    std::sort(open.begin(), open.end(), [](const Open& a, const Open& b) { return a.serial < b.serial; });
    BT_WARN("gpu markers", "device lost: %zu lists started and not finished (of %llu written)\n", open.size(),
            (unsigned long long)(next_serial.load() - 1));
    // Every command of each unfinished list, for the order of the passes before the hang:
    // <capture dir>\gpu-hang\list_<serial>.txt, one line per command (dispatches: user SGPRs, then the group counts)
    if (sw::is_set(sw::CAPTURE_DIR)) {
        const std::string dir = sw::get(sw::CAPTURE_DIR) + bootytrap::log::kSeparator + "gpu-hang";
        for (std::size_t k = 0; k < open.size() && k < 8; ++k) write_list_file(dir, records[open[k].slot], open[k].done);
    }
    if (!open.empty()) {  // how often the commands it stopped at ran to the end before, in the lists still recorded
        const ListRecord& hung = records[open[0].slot];
        for (std::uint32_t i = open[0].done; i < hung.count && i < open[0].done + 2; ++i) {
            const std::uintptr_t p = hung.pipelines[i];
            if (!p) continue;
            std::uint64_t ran = 0, finished = 0, lists = 0;
            for (std::uint32_t s = 0; s < kSlots; ++s) {
                const ListRecord& r = records[s];
                if (!r.serial || r.serial >= hung.serial || slots[s].started != std::uint32_t(r.serial)) continue;
                bool in = false;
                for (std::uint32_t c = 0; c < r.count; ++c)
                    if (r.pipelines[c] == p) {
                        in = true;
                        ++ran;
                        finished += slots[s].done > c;
                    }
                lists += in;
            }
            BT_WARN("gpu markers", "  command %u's pipeline: %llu earlier runs in %llu lists, %llu finished\n", i,
                    (unsigned long long)ran, (unsigned long long)lists, (unsigned long long)finished);
        }
    }
    if (!open.empty() && dump_inputs) {
        const ListRecord& r = records[open[0].slot];
        // Dispatch, or ExecuteIndirect of dispatches (z = ~0: its arguments' address instead of group counts)
        if (open[0].done < r.count &&
            (r.kinds[open[0].done] == 23 || (r.kinds[open[0].done] == 21 && r.user_data[open[0].done][34] == ~0u)) &&
            !inputs_dumped.exchange(true)) {
            dump_serial = r.serial;
            dump_command = open[0].done;
            std::thread([data = r.user_data[open[0].done], p = r.pipelines[open[0].done]] { rt::os::name_this_thread("bt-markers"); dump_inputs(data, p); })
                .detach();
        }
    }
    for (std::size_t k = 0; k < open.size() && k < 8; ++k) {
        const ListRecord& r = records[open[k].slot];
        BT_WARN("gpu markers", "list %llu: %u of %u commands done\n", (unsigned long long)r.serial, open[k].done,
                r.count);
        for (std::uint32_t i = open[k].done; i < r.count && i < open[k].done + 4; ++i) {
            const std::string what = pipeline_name(r.pipelines[i]);
            BT_WARN("gpu markers", "  command %u %s pipeline %p %s\n", i, kind_name(r.kinds[i]),
                    reinterpret_cast<void*>(r.pipelines[i]), what.c_str());
        }
    }
}

}  // namespace bootytrap::gpu_markers
