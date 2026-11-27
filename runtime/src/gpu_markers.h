#pragma once

// DEBUG: BOOTYTRAP_GPU_MARKERS=1 leaves breadcrumbs in every replayed list (sp56: the gfx ring timed out entering
// gameplay, and amdgpu's core dump held no command buffers). Each list gets a slot in a host-visible ring: a marker at
// the top of the pipe when the GPU reaches the list, and after each command one at the bottom of the pipe with the
// number of commands completed before it. When the device is lost, the lists the GPU started and did not finish are
// printed with the command each stopped at and that command's pipeline.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "log.h"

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
};

inline bool requested() {
    const char* v = std::getenv("BOOTYTRAP_GPU_MARKERS");
    return v && *v && *v != '0';
}

inline PFN_vkCmdWriteBufferMarkerAMD write = nullptr;
inline VkBuffer buffer = VK_NULL_HANDLE;
inline volatile Slot* slots = nullptr;
inline std::mutex records_mutex;
inline std::vector<ListRecord> records;
inline std::atomic<std::uint64_t> next_serial{1};
inline std::atomic<bool> reported{false};
// Prints a hung dispatch's inputs (set by the Vulkan device); run on a thread of its own, as the report can come from
// a thread that holds the submit mutex.
// A list the GPU started and has not moved on in for 2 s: most likely a hung dispatch. The first such stall writes
// the list as <capture dir>\\stall\\list_<serial>.txt and logs the pipeline it stopped at: a GPU reset can end the
// process before a device loss is ever reported, and RADV's own hang report (RADV_DEBUG=hang) names no pipeline.
inline void start_stall_watch();
inline void write_list_file(const std::string& dir, const ListRecord& r, std::uint32_t done);

inline void (*dump_inputs)(const std::array<std::uint32_t, 35>& user_data, std::uintptr_t pipeline) = nullptr;
// Set by the first dump_inputs call (stall watch or device loss): a later one, after a reset lost VRAM, would only
// overwrite it with what the reset left
inline std::atomic<bool> inputs_dumped{false};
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
inline void name_pipeline(std::uintptr_t pipeline, const std::string& shader, std::uint64_t code_base) {
    if (!on()) return;
    std::lock_guard lock(names_mutex);
    names[pipeline] = {shader, code_base};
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
inline bool init(VkDevice device, PFN_vkGetDeviceProcAddr get, const VkPhysicalDeviceMemoryProperties& memory) {
    write = reinterpret_cast<PFN_vkCmdWriteBufferMarkerAMD>(get(device, "vkCmdWriteBufferMarkerAMD"));
    const auto create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(get(device, "vkCreateBuffer"));
    const auto requirements_of =
        reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(get(device, "vkGetBufferMemoryRequirements"));
    const auto allocate = reinterpret_cast<PFN_vkAllocateMemory>(get(device, "vkAllocateMemory"));
    const auto bind = reinterpret_cast<PFN_vkBindBufferMemory>(get(device, "vkBindBufferMemory"));
    const auto map = reinterpret_cast<PFN_vkMapMemory>(get(device, "vkMapMemory"));
    if (!write || !create_buffer || !requirements_of || !allocate || !bind || !map) return false;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = kSlots * sizeof(Slot);
    info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (create_buffer(device, &info, nullptr, &buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements req{};
    requirements_of(device, buffer, &req);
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
    void* mapped = nullptr;
    if (allocate(device, &alloc, nullptr, &mem) != VK_SUCCESS || bind(device, buffer, mem, 0) != VK_SUCCESS ||
        map(device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        return false;
    std::memset(mapped, 0, kSlots * sizeof(Slot));
    records.resize(kSlots);
    slots = static_cast<volatile Slot*>(mapped);
    BT_INFO("gpu markers", "on: a marker after every replayed command, %u list slots\n", kSlots);
    start_stall_watch();
    return true;
}

inline bool on() { return slots != nullptr; }

inline void start_stall_watch() {
    const char* dir = std::getenv("BOOTYTRAP_CAPTURE_DIR");
    if (!dir || !*dir) return;
    // BOOTYTRAP_STALL_MS: how long the oldest unfinished list may stand still (default 2000). Below the kernel's
    // compute lockup timeout, or the reset ends the process first (h16: the ring was reset about 1 s in)
    const char* ms_env = std::getenv("BOOTYTRAP_STALL_MS");
    const long stall_ms = ms_env && *ms_env ? std::max(50L, std::strtol(ms_env, nullptr, 0)) : 2000L;
    std::thread([dir = std::string(dir) + "\\stall", stall_ms] {
        std::uint64_t serial = 0;
        std::uint32_t done = 0;
        bool reported = false;  // for this (serial, done); a stall that moves on again was only a long command
        auto since = std::chrono::steady_clock::now();
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(std::min(200L, stall_ms / 4)));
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
                if (reported)
                    BT_WARN("gpu markers", "list %llu moved on after %lld ms: the stall above was a long command\n",
                            (unsigned long long)serial,
                            (long long)std::chrono::duration_cast<std::chrono::milliseconds>(now - since).count());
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
            {
                std::lock_guard lock(records_mutex);
                for (std::uint32_t slot = 0; slot < kSlots; ++slot) {
                    const ListRecord& r = records[slot];
                    if (!r.serial || slots[slot].started != std::uint32_t(r.serial) || slots[slot].done >= r.count)
                        continue;
                    const std::uint32_t d = slots[slot].done;
                    write_list_file(dir, r, d);
                    BT_WARN("gpu markers", "list %llu has not finished, at command %u of %u (%ld ms after the oldest "
                            "stopped): %s %s\n", (unsigned long long)r.serial, d, r.count, stall_ms,
                            kind_name(r.kinds[d]), pipeline_name(r.pipelines[d]).c_str());
                    const bool dispatch = r.kinds[d] == 23 || (r.kinds[d] == 21 && r.user_data[d][34] == ~0u);
                    if (dispatch && !stuck_pipeline && d < r.user_data.size()) {
                        stuck_data = r.user_data[d];
                        stuck_pipeline = r.pipelines[d];
                    }
                }
            }
            // The stuck dispatch's inputs, once a run, while the GPU still holds them: a hang the kernel resets
            // without the title seeing a device loss (sp135) leaves no gpu-hang dump otherwise. Its own thread: the
            // dump takes the submit mutex, which a stuck submission may hold.
            if (stuck_pipeline && dump_inputs && !inputs_dumped.exchange(true))
                std::thread([stuck_data, stuck_pipeline] { dump_inputs(stuck_data, stuck_pipeline); }).detach();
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
    {
        std::lock_guard lock(records_mutex);
        ListRecord& r = records[slot];
        r.serial = serial;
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
    write(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, buffer, slot * sizeof(Slot), std::uint32_t(serial));
    return slot;
}

// Commands [0, completed) of the slot's list are done once the GPU passes this point.
inline void reached(VkCommandBuffer cb, std::uint32_t slot, std::uint32_t completed) {
    if (slot >= kSlots) return;
    write(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, buffer, slot * sizeof(Slot) + 4, completed);
}

// One unfinished list as <dir>\\list_<serial>.txt, one line per command (dispatches: user SGPRs, then the group
// counts), `done` marked as where it stopped. records_mutex held.
inline void write_list_file(const std::string& dir, const ListRecord& r, std::uint32_t done) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    char name[96];
    std::snprintf(name, sizeof(name), "\\list_%llu.txt", (unsigned long long)r.serial);
    std::FILE* f = std::fopen((dir + name).c_str(), "w");
    if (!f) {
        BT_WARN("gpu markers", "cannot write %s%s\n", dir.c_str(), name);
        return;
    }
        std::fprintf(f, "list %llu: %u of %u commands done\n", (unsigned long long)r.serial, done, r.count);
        for (std::uint32_t i = 0; i < r.count; ++i) {
            std::fprintf(f, "%u %s %s%s", i, kind_name(r.kinds[i]), pipeline_name(r.pipelines[i]).c_str(),
                         i == done ? "  <- stopped here" : "");
            if (i < r.user_data.size() && (r.kinds[i] == 23 || (r.kinds[i] == 21 && r.user_data[i][34] == ~0u))) {
                std::fprintf(f, " |");
                for (std::uint32_t w : r.user_data[i]) std::fprintf(f, " %08x", w);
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

// Once, at the first sign of a lost device: the lists the GPU started and did not finish, oldest first.
inline void report() {
    if (!on() || reported.exchange(true)) return;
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
    if (const char* c = std::getenv("BOOTYTRAP_CAPTURE_DIR"); c && *c) {
        const std::string dir = std::string(c) + "\\gpu-hang";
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
            !inputs_dumped.exchange(true))
            std::thread([data = r.user_data[open[0].done], p = r.pipelines[open[0].done]] { dump_inputs(data, p); })
                .detach();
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
