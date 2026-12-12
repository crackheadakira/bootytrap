#pragma once

// DEBUG: the per-submit costs' two drivers, logged every 10 s as per-frame rates (sp520: ~10 vkQueueSubmit a frame at
// ~3 ms each; RADV lists every live allocation in every submit). Live VkDeviceMemory objects and bytes, by memory
// type, through the device function table (VulkanDeviceFunctions::load wraps vkAllocateMemory / vkFreeMemory);
// submissions by kind, counted by VulkanQueue::submit.

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <iterator>
#include <string>
#include <cstdint>
#include <mutex>
#include <thread>
#include <unordered_map>

#include "core/log.h"
#include "core/overlay_stats.h"
#include "os/thread.h"

namespace bootytrap::census {

inline PFN_vkAllocateMemory g_allocate = nullptr;
// DEBUG (BOOTYTRAP_ADDR_CHECK): the D3D12 layer's report of translated shaders' out-of-window accesses
inline void (*addr_check_report)(const char* when) = nullptr;
inline PFN_vkFreeMemory g_free = nullptr;

struct Memory {
    std::mutex mutex;
    std::unordered_map<VkDeviceMemory, std::pair<VkDeviceSize, std::uint32_t>> live;  // size, memory type
    std::array<std::int64_t, VK_MAX_MEMORY_TYPES> count{}, bytes{};
};
inline Memory& memory() {
    static Memory* m = new Memory;
    return *m;
}

// Submissions: with a command buffer, empty (a signal), and those after a label wait cut a batch; the time spent in
// vkQueueSubmit for each kind
inline std::atomic<std::uint64_t> submits{0}, empty_submits{0}, submit_ns{0}, empty_submit_ns{0};
inline void note_submit(bool empty, std::chrono::steady_clock::duration took) {
    const auto ns = std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(took).count());
    (empty ? empty_submit_ns : submit_ns).fetch_add(ns, std::memory_order_relaxed);
}
// Frees made outside the wrapped table (ScratchBuffers' own): counted here
inline void note_free(VkDeviceMemory memory_object);

inline void report_loop() {
    std::uint64_t presents = 0, subs = 0, empties = 0, lists = 0, full_ns = 0, empty_ns = 0;
    std::int64_t gpu_waits = 0, held = 0;
    auto& waits_gpu = stats::named("label_waits.gpu");
    auto& waits_held = stats::named("label_waits.held");
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        const std::uint64_t p = stats::present_x.count.load(), s = submits.load(), e = empty_submits.load(),
                            l = stats::execute_lists.count.load();
        const std::int64_t g = waits_gpu.load(), h = waits_held.load();
        const std::uint64_t fn = submit_ns.load(), en = empty_submit_ns.load();
        const double frames = double(p - presents) > 0 ? double(p - presents) : 1.0;
        std::int64_t total = 0, total_bytes = 0;
        std::string types;
        {
            Memory& m = memory();
            std::lock_guard lock(m.mutex);
            for (std::uint32_t t = 0; t < VK_MAX_MEMORY_TYPES; ++t) {
                if (!m.count[t]) continue;
                total += m.count[t];
                total_bytes += m.bytes[t];
                types += " type " + std::to_string(t) + ": " + std::to_string(m.count[t]) + " (" +
                         std::to_string(m.bytes[t] >> 20) + " MiB);";
            }
        }
        const double full = double(s - subs - (e - empties)), empty = double(e - empties);
        BT_INFO("census", "vkQueueSubmit per frame: %.2f ms with work (%.3f ms each), %.2f ms empty (%.3f ms each)\n",
                double(fn - full_ns) / 1e6 / frames, full > 0 ? double(fn - full_ns) / 1e6 / full : 0.0,
                double(en - empty_ns) / 1e6 / frames, empty > 0 ? double(en - empty_ns) / 1e6 / empty : 0.0);
        full_ns = fn, empty_ns = en;
        BT_INFO("census", "per frame over %llu frames: %.1f submits (%.1f empty), %.1f ExecuteCommandLists, %.2f label "
                "GPU waits, %.2f held batches; live device memory: %lld allocations, %lld MiB:%s\n",
                (unsigned long long)(p - presents), double(s - subs) / frames, double(e - empties) / frames,
                double(l - lists) / frames, double(g - gpu_waits) / frames, double(h - held) / frames,
                (long long)total, (long long)(total_bytes >> 20), types.c_str());
        presents = p, subs = s, empties = e, lists = l, gpu_waits = g, held = h;
        // The window flush and table scan figures their code counts (stats::named), per frame
        static const char* const kNamed[] = {"window.events_slab", "window.events_remap", "window.events_written",
                                             "window.referenced", "window.mirror_unchanged", "window.pages_copied",
                                             "table_buffers.scanned_bytes", "table_buffers.synced",
                                             "title_capped.invisible", "title_capped.skipped", "gpu.command_buffer_us",
                                             "gpu.command_buffers", "title_sync.skipped_submits"};
        static std::int64_t last[std::size(kNamed)] = {};
        std::string named;
        for (std::size_t i = 0; i < std::size(kNamed); ++i) {
            const std::int64_t v = stats::named(kNamed[i]).load();
            char one[96];
            std::snprintf(one, sizeof(one), " %s %.1f;", kNamed[i], double(v - last[i]) / frames);
            named += one;
            last[i] = v;
        }
        BT_INFO("census", "per frame:%s\n", named.c_str());
        // The GPU window's sparse binds (d3d12/vk/arena.cpp): per frame, and per bind for the hazard ones, which the
        // GPU idles for. A range is one page-table operation in the kernel (two on RDNA2: RADV's null-PRT alias)
        {
            static const char* const kBind[] = {"window.bind.calls", "window.bind.ranges", "window.bind.pages",
                                                "window.bind.hazard_calls", "window.bind.hazard_ranges",
                                                "window.bind.hazard_pages", "window.bind.cpu_us"};
            static std::int64_t was[std::size(kBind)] = {};
            double d[std::size(kBind)];
            for (std::size_t i = 0; i < std::size(kBind); ++i) {
                const std::int64_t v = stats::named(kBind[i]).load();
                d[i] = double(v - was[i]);
                was[i] = v;
            }
            const double hz = d[3] > 0 ? d[3] : 1;
            BT_INFO("census", "sparse binds per frame: %.2f (%.2f hazard), %.1f ranges, %.1f pages, %.3f ms in "
                    "vkQueueBindSparse; per hazard bind: %.1f ranges, %.1f pages\n",
                    d[0] / frames, d[3] / frames, d[1] / frames, d[2] / frames, d[6] / 1000.0 / frames, d[4] / hz,
                    d[5] / hz);
        }
        if (addr_check_report) addr_check_report("census");
        // DEBUG: live bindless image entries (with a set 0 index, and raw-only ones kept while it was full) and the
        // views that found it full; DirectStorage per request kind over the 10 s, and request latency
        BT_INFO("census", "bindless: %lld images with an index, %lld raw-only, %lld views found the arrays full\n",
                (long long)stats::named("bindless.images").load(), (long long)stats::named("bindless.raw_only").load(),
                (long long)stats::named("bindless.full").load());
        {
            static const char* const kKinds[] = {"plain", "zlib", "bcpack", "pages"};
            static std::int64_t last_n[4] = {}, last_ns[4] = {}, last_bytes[4] = {}, last_done = 0, last_lat = 0,
                                last_slow = 0;
            std::string kinds;
            std::int64_t busy = 0;
            for (int k = 0; k < 4; ++k) {
                const std::string base = std::string("ds.") + kKinds[k];
                const std::int64_t n = stats::named((base + ".n").c_str()).load(),
                                   ns = stats::named((base + ".ns").c_str()).load(),
                                   bytes = stats::named((base + ".bytes").c_str()).load();
                const std::int64_t dn = n - last_n[k], dns = ns - last_ns[k], db = bytes - last_bytes[k];
                busy += dns;
                char one[160];
                std::snprintf(one, sizeof(one), " %s %lld (%.1f MB/s, %.2f ms each);", kKinds[k], (long long)dn,
                              double(db) / 1e6 / 10.0, dn ? double(dns) / 1e6 / double(dn) : 0.0);
                kinds += one;
                last_n[k] = n, last_ns[k] = ns, last_bytes[k] = bytes;
            }
            const std::int64_t done = stats::named("ds.done").load(), lat = stats::named("ds.latency_ns").load(),
                               slow = stats::named("ds.slow").load(),
                               worst = stats::named("ds.latency_max_ns").exchange(0);
            BT_INFO("census", "dstorage over 10 s:%s worker time %.1f s; latency %.1f ms average, %.0f ms worst, "
                    "%lld over 100 ms\n", kinds.c_str(), double(busy) / 1e9,
                    done > last_done ? double(lat - last_lat) / 1e6 / double(done - last_done) : 0.0,
                    double(worst) / 1e6, (long long)(slow - last_slow));
            last_done = done, last_lat = lat, last_slow = slow;
            {  // zlib file requests repeated (platform/dstorage.cpp note_zlib_repeat)
                static std::int64_t was[4] = {};
                const std::int64_t v[4] = {stats::named("ds.zlib.file_n").load(), stats::named("ds.zlib.repeat_n").load(),
                                           stats::named("ds.zlib.file_bytes").load(),
                                           stats::named("ds.zlib.repeat_bytes").load()};
                static std::int64_t was_hits = 0, was_hit_bytes = 0;
                const std::int64_t hits = stats::named("ds.cache.hits").load(),
                                   hit_bytes = stats::named("ds.cache.hit_bytes").load();
                BT_INFO("census", "dstorage zlib repeats over 10 s: %lld of %lld file requests, %.1f of %.1f MB inflated; "
                        "%lld served from the inflate cache (%.1f MB)\n",
                        (long long)(v[1] - was[1]), (long long)(v[0] - was[0]), double(v[3] - was[3]) / 1e6,
                        double(v[2] - was[2]) / 1e6, (long long)(hits - was_hits), double(hit_bytes - was_hit_bytes) / 1e6);
                for (int i = 0; i < 4; ++i) was[i] = v[i];
                was_hits = hits, was_hit_bytes = hit_bytes;
                // where a written request's time goes (platform/dstorage.cpp write_destination)
                static std::int64_t was_w[6] = {};
                const std::int64_t w[6] = {stats::named("ds.write.n").load(), stats::named("ds.write.copy_ns").load(),
                                           stats::named("ds.write.note_ns").load(), stats::named("ds.write.pages_ns").load(),
                                           stats::named("ds.cache.find_ns").load(), stats::named("ds.write.opened").load()};
                const double wn = double(std::max<std::int64_t>(1, w[0] - was_w[0]));
                BT_INFO("census", "dstorage writes over 10 s: %lld; copy %.0f us, XMem written note %.0f us, page writes "
                        "%.0f us, cache lookup %.0f us (average per write); %.1f guarded pages opened per write\n",
                        (long long)(w[0] - was_w[0]), double(w[1] - was_w[1]) / 1e3 / wn, double(w[2] - was_w[2]) / 1e3 / wn,
                        double(w[3] - was_w[3]) / 1e3 / wn, double(w[4] - was_w[4]) / 1e3 / wn, double(w[5] - was_w[5]) / wn);
                for (int i = 0; i < 6; ++i) was_w[i] = w[i];
                // the same writes by resource use (platform/dstorage.cpp WriteUsage): wall against CPU, and faults
                static std::int64_t was_u[7] = {};
                const std::int64_t u[7] = {stats::named("ds.write.wall_ns").load(), stats::named("ds.write.user_ns").load(),
                                           stats::named("ds.write.sys_ns").load(), stats::named("ds.write.minflt").load(),
                                           stats::named("ds.write.pool_opened").load(), w[0],
                                           stats::named("ds.write.through").load()};
                const double un = double(std::max<std::int64_t>(1, u[5] - was_u[5]));
                BT_INFO("census", "dstorage write use over 10 s: %.0f us wall, %.0f us user, %.0f us kernel, %.1f page "
                        "faults, %.2f pool guards opened (average per write); %lld through XMem's views\n",
                        double(u[0] - was_u[0]) / 1e3 / un, double(u[1] - was_u[1]) / 1e3 / un,
                        double(u[2] - was_u[2]) / 1e3 / un, double(u[3] - was_u[3]) / un, double(u[4] - was_u[4]) / un,
                        (long long)(u[6] - was_u[6]));
                for (int i = 0; i < 7; ++i) was_u[i] = u[i];
            }
            // per queue priority (low, normal, high, realtime), and the queue workers' waits
            static const char* const kPrio[] = {"low", "normal", "high", "realtime"};
            static std::int64_t last_pd[4] = {}, last_pl[4] = {}, last_drains = 0, last_dwait = 0, last_fwait = 0;
            std::string prios;
            for (int k = 0; k < 4; ++k) {
                const std::string base = "ds.p" + std::to_string(k);
                const std::int64_t pd = stats::named((base + ".done").c_str()).load(),
                                   pl = stats::named((base + ".latency_ns").c_str()).load();
                if (pd > last_pd[k]) {
                    char one[96];
                    std::snprintf(one, sizeof(one), " %s %lld at %.1f ms;", kPrio[k], (long long)(pd - last_pd[k]),
                                  double(pl - last_pl[k]) / 1e6 / double(pd - last_pd[k]));
                    prios += one;
                }
                last_pd[k] = pd, last_pl[k] = pl;
            }
            const std::int64_t drains = stats::named("ds.notify_drains").load(),
                               dwait = stats::named("ds.notify_wait_ns").load(),
                               fwait = stats::named("ds.full_wait_ns").load();
            BT_INFO("census", "dstorage by priority:%s notifications %lld (workers waited %.2f s draining, %.2f s at "
                    "the in-flight cap)\n", prios.empty() ? " none" : prios.c_str(), (long long)(drains - last_drains),
                    double(dwait - last_dwait) / 1e9, double(fwait - last_fwait) / 1e9);
            last_drains = drains, last_dwait = dwait, last_fwait = fwait;
            // where a request's time goes, and the batches the title submits and spins on until complete
            static std::int64_t last_reads = 0, last_read_ns = 0, last_decode_ns = 0, last_batches = 0,
                                last_batch_ns = 0, last_reqs = 0;
            const std::int64_t reads = stats::named("ds.reads").load(), read_ns = stats::named("ds.read_ns").load(),
                               decode_ns = stats::named("ds.decode_ns").load(),
                               batches = stats::named("ds.batches").load(),
                               batch_ns = stats::named("ds.batch_ns").load(),
                               batch_max = stats::named("ds.batch_max_ns").exchange(0), reqs = done;
            const double nb = double(batches - last_batches);
            BT_INFO("census", "dstorage split: %lld file reads at %.3f ms each, decode %.2f s total; %lld batches "
                    "(%.1f requests each) completing %.1f ms after Submit on average, %.0f ms worst\n",
                    (long long)(reads - last_reads),
                    reads > last_reads ? double(read_ns - last_read_ns) / 1e6 / double(reads - last_reads) : 0.0,
                    double(decode_ns - last_decode_ns) / 1e9, (long long)(batches - last_batches),
                    nb > 0 ? double(reqs - last_reqs) / nb : 0.0,
                    nb > 0 ? double(batch_ns - last_batch_ns) / 1e6 / nb : 0.0, double(batch_max) / 1e6);
            last_reads = reads, last_read_ns = read_ns, last_decode_ns = decode_ns, last_batches = batches,
            last_batch_ns = batch_ns, last_reqs = reqs;
        }
    }
}

inline VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice device, const VkMemoryAllocateInfo* info,
                                               const VkAllocationCallbacks* callbacks, VkDeviceMemory* out) {
    static const bool reporter = [] {
        std::thread(rt::os::named("bt-census", report_loop)).detach();
        return true;
    }();
    (void)reporter;
    const VkResult r = g_allocate(device, info, callbacks, out);
    if (r == VK_SUCCESS && out && *out && info && info->memoryTypeIndex < VK_MAX_MEMORY_TYPES) {
        Memory& m = memory();
        std::lock_guard lock(m.mutex);
        m.live[*out] = {info->allocationSize, info->memoryTypeIndex};
        ++m.count[info->memoryTypeIndex];
        m.bytes[info->memoryTypeIndex] += std::int64_t(info->allocationSize);
    }
    return r;
}

inline void note_free(VkDeviceMemory memory_object) {
    if (memory_object) {
        Memory& m = memory();
        std::lock_guard lock(m.mutex);
        if (const auto it = m.live.find(memory_object); it != m.live.end()) {
            --m.count[it->second.second];
            m.bytes[it->second.second] -= std::int64_t(it->second.first);
            m.live.erase(it);
        }
    }
}

inline VKAPI_ATTR void VKAPI_CALL release(VkDevice device, VkDeviceMemory memory_object,
                                          const VkAllocationCallbacks* callbacks) {
    note_free(memory_object);
    g_free(device, memory_object, callbacks);
}

}  // namespace bootytrap::census
