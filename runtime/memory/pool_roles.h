#pragma once

// BOOTYTRAP_POOL_SLABS: the memory a streaming pool page gets when the title takes it (memory/xmem.cpp). Pool pages
// have no backing until then: a page the GPU reads is a slab page the window binds directly, no copy.
//   gtt    every taken page in GTT
//   roles  pages only the GPU maps in VRAM; every page the CPU maps in GTT, since the CPU reading VRAM runs at ~20 MB/s
//          (sp506: Bink reads its earlier frames back from pages mapped for both, the intro movie fell to 1 fps)
// The role comes from the title's page commands (StreamPages_Flush, whose only entry is StreamPages_FlushIfQueued):
// kind 0 maps a view page for both, kind 1 for the CPU only, kind 2 for the GPU only. They are read here before they
// run; the CPU-view mapping that follows in the same flush (XMemMapPhysicalPagesScatter) looks its pages up.

#include "os/win32_types.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/switches.h"
#include "memory/xmem_gpu.h"
#include "os/thread.h"

namespace bootytrap::pool_roles {

inline constexpr std::uintptr_t kPage = 0x10000;
inline constexpr std::uint32_t kFlushIfQueuedRva = 0xf2c460;
// mov rax, [rcx+8]; cmp rax, [rcx]; jnz StreamPages_Flush; ret
inline constexpr std::uint8_t kFlushIfQueuedBytes[] = {0x48, 0x8b, 0x41, 0x08, 0x48, 0x3b, 0x01,
                                                       0x0f, 0x85, 0x03, 0x00, 0x00, 0x00, 0xc3};
inline constexpr std::uintptr_t kCpuViewRva = 0x9e1dac0, kViewSizeRva = 0x9e1dac8, kGpuViewRva = 0x9e1dad0,
                                 kPageTableRva = 0x71bfb08;
inline constexpr std::uint64_t kGranulePage = 0xc0000;
inline constexpr std::uint32_t kViewPages = 1u << 21;  // the command's page field

enum class Mode { off, gtt, roles };

inline Mode mode() {
    static const Mode m = [] {
        const std::string& v = sw::get(sw::POOL_SLABS);
        return v == "roles" || v == "roles-vram" ? Mode::roles : v == "gtt" ? Mode::gtt : Mode::off;
    }();
    return m;
}

// DEBUG: pages both the CPU and the GPU map go to VRAM, as the GPU samples them (sp527: the GPU's command buffers
// summed ~the whole frame with them in GTT); slow wherever the CPU reads them back (Bink). On from the start with
// POOL_SLABS=roles-vram, or switched in the F1 overlay; pages placed before keep their placement
inline std::atomic<bool>& both_vram_flag() {
    static std::atomic<bool> on{sw::get(sw::POOL_SLABS) == "roles-vram"};
    return on;
}
inline bool both_in_vram() { return both_vram_flag().load(std::memory_order_relaxed); }
inline bool on() { return mode() != Mode::off; }

struct State {
    const std::uint8_t* image = nullptr;
    bool hooked = false;
    std::atomic<std::uint8_t> kind[kViewPages]{};  // per view page: last command kind + 1, 0 none seen
    std::atomic<std::uint64_t> placed[2]{};          // pages given VRAM, GTT
    std::atomic<std::uint64_t> granule{0}, cpu_only{0}, both{0}, unknown{0};
    // pages slot 31 mapped before the CPU, by their command: GPU only (VRAM), CPU-mapped too (GTT), none seen (VRAM)
    std::atomic<std::uint64_t> gpu_first_gpu{0}, gpu_first_cpu{0}, gpu_first_unknown{0};
};

inline State& state() {
    static State* s = new State;  // never destroyed: the title's threads may flush during process exit
    return *s;
}

inline void RT_CALLBACK observe_flush(std::uint64_t queue, std::uint64_t) {  // from the thunk, Win64
    const auto* q = reinterpret_cast<const std::uint32_t* const*>(queue);
    State& s = state();
    for (const std::uint32_t* p = q[0]; p != q[1]; ++p) {
        const std::uint32_t kind = *p >> 29;
        if (kind > 2) continue;
        const std::uint32_t first = (*p >> 8) & 0x1fffff, count = (*p & 0xff) + 1;
        for (std::uint32_t i = 0; i < count && first + i < kViewPages; ++i)
            s.kind[first + i].store(std::uint8_t(kind + 1), std::memory_order_relaxed);
    }
}

// Whether [va, va + size) lies in the stream pool's GPU view, whose pages are slab pages the window binds as slot 31
// maps them
inline bool in_gpu_view(std::uint64_t va, std::uint64_t size) {
    const State& s = state();
    if (!on() || !s.image) return false;
    std::uintptr_t gpu = 0, bytes = 0;
    std::memcpy(&gpu, s.image + kGpuViewRva, 8);
    std::memcpy(&bytes, s.image + kViewSizeRva, 8);
    return gpu && va >= gpu && va + size <= gpu + bytes;
}

inline void report(std::uint64_t backed_vram, std::uint64_t backed_gtt) {
    const State& s = state();
    BT_INFO("pool slabs", "pool pages backed now: %llu MiB VRAM, %llu MiB GTT; taken so far: %llu VRAM, %llu GTT "
            "(%llu granule, %llu CPU-only, %llu CPU+GPU, %llu without a command seen)\n",
            (unsigned long long)(backed_vram >> 4), (unsigned long long)(backed_gtt >> 4),
            (unsigned long long)s.placed[0].load(), (unsigned long long)s.placed[1].load(),
            (unsigned long long)s.granule.load(), (unsigned long long)s.cpu_only.load(),
            (unsigned long long)s.both.load(), (unsigned long long)s.unknown.load());
    BT_INFO("pool slabs", "slot 31 before the CPU: %llu GPU-only pages in VRAM, %llu also CPU-mapped in GTT, %llu "
            "without a command in VRAM\n",
            (unsigned long long)s.gpu_first_gpu.load(), (unsigned long long)s.gpu_first_cpu.load(),
            (unsigned long long)s.gpu_first_unknown.load());
}

// Before the title runs
inline void install(std::uint8_t* game_base) {
    if (!on()) return;
    State& s = state();
    s.image = game_base;
    // every 30 s while the pool is in slabs: one line, the memory split it is for
    std::thread([] { rt::os::name_this_thread("bt-pool-roles");
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(30));
            std::uint64_t vram = 0, gtt = 0;
            rt::xmem::pool_backed_pages(vram, gtt);
            report(vram, gtt);
        }
    }).detach();
    if (mode() != Mode::roles) {
        BT_INFO("pool slabs", "on: stream pool pages in GTT slabs when taken\n");
        return;
    }
    if (std::memcmp(game_base + kFlushIfQueuedRva, kFlushIfQueuedBytes, sizeof(kFlushIfQueuedBytes))) {
        BT_WARN("pool slabs", "StreamPages_FlushIfQueued differs from 1.0.2.1: every pool page goes to GTT\n");
        return;
    }
    const auto r = hooks::hook_image_observe(game_base, kFlushIfQueuedRva, &observe_flush);
    s.hooked = r.ok && r.redirected;
    BT_INFO("pool slabs", "on: stream pool pages placed by role when taken; page commands %s (%zu call(s))\n",
            r.ok ? "observed" : r.error, r.redirected);
}

// Where the pool page the title maps at CPU address `va` goes
inline rt::xmem::SlabPlacement placement_for_cpu(std::uintptr_t va) {
    State& s = state();
    const auto gtt = [&](std::atomic<std::uint64_t>& why) {
        why.fetch_add(1, std::memory_order_relaxed);
        s.placed[1].fetch_add(1, std::memory_order_relaxed);
        return rt::xmem::SlabPlacement::gtt;
    };
    if (mode() != Mode::roles || !s.hooked || !s.image) return gtt(s.unknown);
    std::uintptr_t cpu = 0, size = 0;
    std::uint64_t table = 0;
    std::memcpy(&cpu, s.image + kCpuViewRva, 8);
    std::memcpy(&size, s.image + kViewSizeRva, 8);
    std::memcpy(&table, s.image + kPageTableRva, 8);
    if (!cpu || va < cpu || va >= cpu + size) return gtt(s.unknown);
    const std::uint32_t page = std::uint32_t((va - cpu) / kPage);
    if (page >= kViewPages) return gtt(s.unknown);
    const std::uint8_t kind = s.kind[page].load(std::memory_order_relaxed);
    if (kind == 0) return gtt(s.unknown);
    if (kind == 2) return gtt(s.cpu_only);
    if (table && (reinterpret_cast<const std::uint64_t*>(table)[page] & kGranulePage) == kGranulePage)
        return gtt(s.granule);
    if (both_in_vram()) {
        s.both.fetch_add(1, std::memory_order_relaxed);
        s.placed[0].fetch_add(1, std::memory_order_relaxed);
        return rt::xmem::SlabPlacement::vram;
    }
    return gtt(s.both);
}

// A pool page first mapped for the GPU (slot 31, at GPU view address `gpu_va`) without a CPU mapping before it. The
// flush maps a kind 0 page in the GPU view first and in the CPU view after it, so the page's command decides here as
// it does for the CPU: a page the CPU maps too goes to GTT (the CPU reading VRAM runs at ~20 MB/s: sp635's draw-list
// builder spent 70-90 ms a frame reading instance records from such pages), only GPU-only pages to VRAM
inline rt::xmem::SlabPlacement placement_for_gpu(std::uint64_t gpu_va) {
    State& s = state();
    static std::atomic<std::uint64_t> seen{0};
    const std::uint64_t n = seen.fetch_add(1, std::memory_order_relaxed) + 1;
    if ((n & (n - 1)) == 0)
        BT_INFO("pool slabs", "%llu pool pages mapped for the GPU before the CPU (slot 31 first)\n",
                (unsigned long long)n);
    if (mode() != Mode::roles) {
        s.placed[1].fetch_add(1, std::memory_order_relaxed);
        return rt::xmem::SlabPlacement::gtt;
    }
    std::uintptr_t gpu = 0, size = 0;
    if (s.image) {
        std::memcpy(&gpu, s.image + kGpuViewRva, 8);
        std::memcpy(&size, s.image + kViewSizeRva, 8);
    }
    const std::uint8_t kind = s.hooked && gpu && gpu_va >= gpu && gpu_va < gpu + size && (gpu_va - gpu) / kPage < kViewPages
                                  ? s.kind[(gpu_va - gpu) / kPage].load(std::memory_order_relaxed)
                                  : 0;
    // kind + 1: 1 both views, 2 the CPU view only, 3 the GPU view only
    if ((kind == 1 || kind == 2) && !both_in_vram()) {
        s.gpu_first_cpu.fetch_add(1, std::memory_order_relaxed);
        s.placed[1].fetch_add(1, std::memory_order_relaxed);
        return rt::xmem::SlabPlacement::gtt;
    }
    (kind == 3 ? s.gpu_first_gpu : s.gpu_first_unknown).fetch_add(1, std::memory_order_relaxed);
    s.placed[0].fetch_add(1, std::memory_order_relaxed);
    return rt::xmem::SlabPlacement::vram;
}

}  // namespace bootytrap::pool_roles
