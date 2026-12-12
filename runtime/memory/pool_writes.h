#pragma once

// BOOTYTRAP_POOL_CPU_WRITES=1: the title's CPU writes to streaming pool pages the GPU also reads, announced as written
// pages (rt::xmem::note_va_written), as DirectStorage's are. The title maps each 64 KiB pool page into a CPU view and
// a GPU view at the same index (StreamPages_Flush, kind 0), and its CPU writes through the CPU view reach the GPU on
// the console as they are (after a CLWB, e.g. Movie_FlushFramePlanes for Bink's frames). Here the GPU reads copies:
// the window's page copies and the title textures filled from the GPU view, which only followed slot 31's remaps and
// DirectStorage. So a page mapped in both views is made read-only in the CPU view; its first write faults, the page
// gets its old protection back and is queued, and before the GPU side next takes the written pages (flush, from
// pull_written_locked) the queued pages are announced and guarded again. Reads cost nothing; a page nobody writes
// costs one protection change when it is mapped.
//
// A system call cannot take the fault: DirectStorage and the title's ReadFile (platform/file_system.cpp) open their
// destinations first (open_for_write); any other system call writing into a guarded page fails, and the ReadFile shim
// warns when one still does (sp491: the title's own ReadFile into a pool page failed silently and loading stalled).

#include "os/win32_types.h"

#include <atomic>
#include <memory>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <vector>

#include "os/fault.h"
#include "os/vm.h"
#include "core/log.h"
#include "core/switches.h"
#include "memory/xmem_gpu.h"
#include "os/lock.h"
#include "os/thread.h"

namespace bootytrap::pool_writes {

inline constexpr std::uintptr_t kPage = 0x10000;
// The title's stream view globals (RVAs in the 1.0.2.1 executable): CPU view, its size, GPU view
inline constexpr std::uintptr_t kCpuViewRva = 0x9e1dac0, kViewSizeRva = 0x9e1dac8, kGpuViewRva = 0x9e1dad0;

struct Page {
    bool cpu = false, gpu = false, guarded = false;
    rt::os::vm::Protect old;
};

// View pages a copied title texture reads (texture_range): only those need their CPU writes seen. A texture sampled in
// place reads the page itself (sp518: guards and their re-protection ~16% of the submit thread)
inline constexpr std::size_t kViewPages = std::size_t(1) << 19;  // 32 GiB of view

struct Pool {
    rt::os::SharedLock lock;
    const std::uint8_t* image = nullptr;
    std::unique_ptr<std::atomic<std::uint16_t>[]> needed{new std::atomic<std::uint16_t>[kViewPages]()};
    std::unordered_map<std::uint32_t, Page> pages;  // by page index in the views
    std::vector<std::uint32_t> written;             // pages written since the last flush
    // How it went, for the log (every 30 s with BOOTYTRAP_REPORTS) and a failing system call's warning
    std::atomic<std::uint64_t> guards{0}, write_faults{0}, opened{0}, announced{0};
};

inline Pool& pool() {
    static Pool* p = new Pool;  // never destroyed: the handler may run during process exit
    return *p;
}

struct Locked {
    Pool& p;
    explicit Locked(Pool& pool) : p(pool) { p.lock.lock(); }
    ~Locked() { p.lock.unlock(); }
    Locked(const Locked&) = delete;
    Locked& operator=(const Locked&) = delete;
};

inline bool on() {
    static const bool value = sw::get(sw::POOL_CPU_WRITES);
    return value;
}

// The views the title has set up, or false before Stream_InitPhysicalPool ran
inline bool views(const Pool& p, std::uintptr_t& cpu, std::uintptr_t& gpu, std::uintptr_t& size) {
    if (!p.image) return false;
    std::memcpy(&cpu, p.image + kCpuViewRva, 8);
    std::memcpy(&gpu, p.image + kGpuViewRva, 8);
    std::memcpy(&size, p.image + kViewSizeRva, 8);
    return cpu && gpu && size;
}

inline LONG CALLBACK handle_fault(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    if (r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->NumberParameters < 2 || r->ExceptionInformation[0] != 1)
        return EXCEPTION_CONTINUE_SEARCH;
    Pool& p = pool();
    std::uintptr_t cpu = 0, gpu = 0, size = 0;
    const std::uintptr_t at = r->ExceptionInformation[1];
    if (!views(p, cpu, gpu, size) || at < cpu || at >= cpu + size) return EXCEPTION_CONTINUE_SEARCH;
    const std::uint32_t index = std::uint32_t((at - cpu) / kPage);
    const Locked lock(p);
    const auto it = p.pages.find(index);
    if (it == p.pages.end()) return EXCEPTION_CONTINUE_SEARCH;
    if (!it->second.guarded) {
        // Opened by another thread meanwhile: retried, unless its protection still refuses the write
        const auto m = rt::os::vm::query(reinterpret_cast<void*>(at));
        if (!m || m->protect == rt::os::vm::kRead || m->protect.access == rt::os::vm::Access::none || m->protect.guard)
            return EXCEPTION_CONTINUE_SEARCH;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    rt::os::vm::protect(reinterpret_cast<void*>(cpu + std::uintptr_t(index) * kPage), kPage, it->second.old);
    it->second.guarded = false;
    p.written.push_back(index);
    if (p.write_faults.fetch_add(1, std::memory_order_relaxed) == 0)
        BT_INFO("pool writes", "first CPU write to a guarded pool page: view page %u\n", index);
    // Retried with the old protection: a write tracker or copy ledger guard still faults
    return EXCEPTION_CONTINUE_EXECUTION;
}

// With the lock held: page `index` made read-only in the CPU view
inline void guard_locked(std::uintptr_t cpu, std::uint32_t index, Page& page) {
    // Added at the first guard: by then the title's own handler (which takes every access violation as its crash)
    // exists, and a handler added later runs ahead of it
    static const bool handler = rt::os::fault::add_handler(&handle_fault) != nullptr;
    (void)handler;
    if (page.guarded) return;
    if (rt::os::vm::protect(reinterpret_cast<void*>(cpu + std::uintptr_t(index) * kPage), kPage, rt::os::vm::kRead,
                            &page.old)) {
        page.guarded = true;
        pool().guards.fetch_add(1, std::memory_order_relaxed);
    }
}

inline void report() {
    Pool& p = pool();
    std::size_t guarded = 0, tracked = 0;
    {
        const Locked lock(p);
        tracked = p.pages.size();
        for (const auto& [index, page] : p.pages) guarded += page.guarded;
    }
    BT_INFO("pool writes", "%zu pages tracked, %zu guarded now; %llu guards, %llu CPU write faults, %llu pages opened "
            "for system calls, %llu written pages announced\n", tracked, guarded,
            (unsigned long long)p.guards.load(), (unsigned long long)p.write_faults.load(),
            (unsigned long long)p.opened.load(), (unsigned long long)p.announced.load());
}

// Whether `address` lies in a pool page guarded now (a system call writing there fails)
inline bool guarded(const void* address) {
    if (!on()) return false;
    Pool& p = pool();
    std::uintptr_t cpu = 0, gpu = 0, size = 0;
    const auto at = reinterpret_cast<std::uintptr_t>(address);
    if (!views(p, cpu, gpu, size) || at < cpu || at >= cpu + size) return false;
    const Locked lock(p);
    const auto it = p.pages.find(std::uint32_t((at - cpu) / kPage));
    return it != p.pages.end() && it->second.guarded;
}

// Before the title runs
inline void install(const std::uint8_t* game_base) {
    if (!on()) return;
    pool().image = game_base;
    BT_INFO("pool writes", "on: CPU writes to stream pool pages the GPU reads are watched (read-only guards)\n");
    if (sw::get(sw::REPORTS))
        std::thread([] { rt::os::name_this_thread("bt-pool-writes");
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(30));
                report();
            }
        }).detach();
}

// A mapping change of the page at view address `va` (`mapped` false: unmapped), from XMem (the CPU view) or queue
// slot 31 (the GPU view). A replaced CPU view has lost its guard.
inline void note(bool cpu_view, std::uintptr_t va, bool mapped) {
    if (!on()) return;
    Pool& p = pool();
    std::uintptr_t cpu = 0, gpu = 0, size = 0;
    if (!views(p, cpu, gpu, size)) return;
    const std::uintptr_t base = cpu_view ? cpu : gpu;
    if (va < base || va >= base + size) return;
    const std::uint32_t index = std::uint32_t((va - base) / kPage);
    const Locked lock(p);
    Page& page = p.pages[index];
    if (cpu_view) {
        page.cpu = mapped;
        page.guarded = false;
    } else {
        page.gpu = mapped;
        if (!mapped && page.cpu && page.guarded) {  // the GPU no longer reads it: the CPU writes it freely
            rt::os::vm::protect(reinterpret_cast<void*>(cpu + std::uintptr_t(index) * kPage), kPage, page.old);
            page.guarded = false;
        }
    }
    if (page.cpu && page.gpu && index < kViewPages && p.needed[index].load(std::memory_order_relaxed))
        guard_locked(cpu, index, page);
    else if (!page.cpu && !page.gpu) p.pages.erase(index);
}

// Before a system call writes [address, address + size): its guarded pool pages opened and counted as written
inline std::size_t open_for_write(const void* address, std::size_t bytes) {
    if (!on() || !bytes) return 0;
    std::size_t opened = 0;
    Pool& p = pool();
    std::uintptr_t cpu = 0, gpu = 0, size = 0;
    if (!views(p, cpu, gpu, size)) return 0;
    const auto begin = reinterpret_cast<std::uintptr_t>(address);
    if (begin + bytes <= cpu || begin >= cpu + size) return 0;
    const Locked lock(p);
    for (std::uintptr_t va = (begin > cpu ? begin : cpu) & ~(kPage - 1); va < begin + bytes && va < cpu + size;
         va += kPage) {
        const auto it = p.pages.find(std::uint32_t((va - cpu) / kPage));
        if (it == p.pages.end() || !it->second.guarded) continue;
        rt::os::vm::protect(reinterpret_cast<void*>(va), kPage, it->second.old);
        it->second.guarded = false;
        p.written.push_back(it->first);
        p.opened.fetch_add(1, std::memory_order_relaxed);
        ++opened;
    }
    return opened;
}

// Before the GPU side takes the written pages: the pages written since the last call announced, then guarded again
// (a write after this faults anew and is announced next time)
inline void flush() {
    if (!on()) return;
    Pool& p = pool();
    std::uintptr_t cpu = 0, gpu = 0, size = 0;
    if (!views(p, cpu, gpu, size)) return;
    std::vector<std::uint32_t> written;
    {
        const Locked lock(p);
        written.swap(p.written);
    }
    if (written.empty()) return;
    for (const std::uint32_t index : written) rt::xmem::note_va_written(cpu + std::uintptr_t(index) * kPage, kPage);
    p.announced.fetch_add(written.size(), std::memory_order_relaxed);
    const Locked lock(p);
    for (const std::uint32_t index : written) {
        const auto it = p.pages.find(index);
        if (it != p.pages.end() && it->second.cpu && it->second.gpu && index < kViewPages &&
            p.needed[index].load(std::memory_order_relaxed))
            guard_locked(cpu, index, it->second);
    }
}

// A copied title texture over [gpu_va, gpu_va + bytes) in the GPU view starts (add) or stops reading its pages: a page
// a first texture reads is guarded now if it is mapped in both views
inline void texture_range(std::uint64_t gpu_va, std::uint64_t bytes, bool add) {
    if (!on() || !bytes) return;
    Pool& p = pool();
    std::uintptr_t cpu = 0, gpu = 0, size = 0;
    if (!views(p, cpu, gpu, size) || gpu_va < gpu || gpu_va >= gpu + size) return;
    const std::uint64_t first = (gpu_va - gpu) / kPage, last = std::min<std::uint64_t>((gpu_va + bytes - 1 - gpu) / kPage, kViewPages - 1);
    for (std::uint64_t i = first; i <= last; ++i) {
        if (!add) {
            if (p.needed[i].load(std::memory_order_relaxed)) p.needed[i].fetch_sub(1, std::memory_order_relaxed);
            continue;
        }
        if (p.needed[i].fetch_add(1, std::memory_order_relaxed) != 0) continue;
        const Locked lock(p);
        const auto it = p.pages.find(std::uint32_t(i));
        if (it != p.pages.end() && it->second.cpu && it->second.gpu) guard_locked(cpu, std::uint32_t(i), it->second);
    }
}

}  // namespace bootytrap::pool_writes
