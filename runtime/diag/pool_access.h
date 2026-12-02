#pragma once

// DEBUG (BOOTYTRAP_POOL_ACCESS=1): which code touches the streaming pool's pages the GPU also reads, once they are
// loaded. The title maps each 64 KiB pool page into a CPU view and a GPU view of its own (Stream_InitPhysicalPool,
// RVA 0x1e6c110; page commands in StreamPages_Flush): RAGE virtual segments into the CPU view only, physical
// segments (GPU data) into both, and the CPU reaches pool pages through the CPU view alone. A page mapped into both
// views for POOL_ACCESS_ARM_MS is made no-access in the CPU view; the first CPU access faults, is counted by its first
// frame in the game's image (an RVA) or as the runtime's, and the page gets its old protection back until the next
// sweep (each second) guards it again. Every 10 s: pages by view (CPU only, GPU only, both), and the code that touched
// guarded pages. What it answers: whether the GPU's pool pages could live in VRAM.
//
// A system call cannot take the fault: DirectStorage opens its destinations first (unguard). Any other system call
// into a guarded page fails (a ReadFile of the title's own into one), so this is a diagnostic mode only.

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/log.h"
#include "core/shims.h"
#include "core/switches.h"

namespace bootytrap::pool_access {

inline constexpr std::uintptr_t kPage = 0x10000;
// The title's stream view globals (RVAs in the 1.0.2.1 executable): CPU view, its size, GPU view
inline constexpr std::uintptr_t kCpuViewRva = 0x9e1dac0, kViewSizeRva = 0x9e1dac8, kGpuViewRva = 0x9e1dad0;
// The title's page table: one u64 per view page (FUN_144ffd8c0). Bits 18 and 19 both set: a page cut into 4 KiB granules
// for segments under 64 KiB (FUN_145238590), CPU-side (virtual) and GPU (physical) ones alike; bit 63: mapped for
// the GPU
inline constexpr std::uintptr_t kPageTableRva = 0x71bfb08;
inline constexpr std::uint64_t kGranulePage = 0xc0000;

enum class State : std::uint8_t { open, guarded };

struct Page {
    bool cpu = false, gpu = false;
    State state = State::open;
    DWORD old = 0;
    std::chrono::steady_clock::time_point since{};  // when it last became mapped in both views
};

struct Site {
    std::uint64_t reads = 0, writes = 0;
    std::uint64_t whole_reads = 0, whole_writes = 0;  // of those, in whole pages (not granule pages)
};

struct Pool {
    SRWLOCK lock = SRWLOCK_INIT;
    std::uint64_t touched_granule = 0, touched_whole = 0;  // game touches of guarded pages, by the page's kind
    std::uintptr_t game_lo = 0, game_hi = 0, rt_lo = 0, rt_hi = 0;
    std::unordered_map<std::uint32_t, Page> pages;  // by page index in the views
    std::map<std::uint32_t, Site> game_sites;       // by game RVA
    std::map<std::string, Site> other_modules;      // first frame in neither image (Bink's own threads): by module
    std::uint64_t self_reads = 0, self_writes = 0, guards = 0;
};

inline Pool& pool() {
    static Pool* p = new Pool;  // never destroyed: the handler may run during process exit
    return *p;
}

inline thread_local bool t_holding = false;

struct Locked {
    Pool& p;
    explicit Locked(Pool& pool) : p(pool) {
        AcquireSRWLockExclusive(&p.lock);
        t_holding = true;
    }
    ~Locked() {
        t_holding = false;
        ReleaseSRWLockExclusive(&p.lock);
    }
    Locked(const Locked&) = delete;
    Locked& operator=(const Locked&) = delete;
};

inline bool on() {
    static const bool value = sw::get(sw::POOL_ACCESS);
    return value;
}

inline const std::uint8_t*& image() {
    static const std::uint8_t* base = nullptr;
    return base;
}

// The views the title has set up, or false before Stream_InitPhysicalPool ran
inline bool views(std::uintptr_t& cpu, std::uintptr_t& gpu, std::uintptr_t& size) {
    const std::uint8_t* base = image();
    if (!base) return false;
    std::memcpy(&cpu, base + kCpuViewRva, 8);
    std::memcpy(&gpu, base + kGpuViewRva, 8);
    std::memcpy(&size, base + kViewSizeRva, 8);
    return cpu && gpu && size;
}

inline std::uintptr_t image_end(std::uintptr_t base) {
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    return base + nt->OptionalHeader.SizeOfImage;
}

// Whose code the faulting stack is: the first frame in the game's image (rva set), in the runtime's (runtime), or
// neither within 8 frames (`first` is the faulting instruction then)
struct Who {
    std::uint32_t rva = 0;
    bool runtime = false;
    DWORD64 first = 0;
};
inline Who who(const Pool& p, const CONTEXT& start) {
    Who w{0, false, start.Rip};
    const auto* tib = reinterpret_cast<const NT_TIB*>(NtCurrentTeb());
    const auto stack_lo = reinterpret_cast<DWORD64>(tib->StackLimit), stack_hi = reinterpret_cast<DWORD64>(tib->StackBase);
    CONTEXT c = start;
    for (int i = 0; i < 8 && c.Rip; ++i) {
        if (c.Rip >= p.game_lo && c.Rip < p.game_hi) {
            w.rva = std::uint32_t(c.Rip - p.game_lo);
            return w;
        }
        if (c.Rip >= p.rt_lo && c.Rip < p.rt_hi) {
            w.runtime = true;
            return w;
        }
        DWORD64 image_base = 0;
        PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry(c.Rip, &image_base, nullptr);
        if (!fn) {
            if (c.Rsp < stack_lo || c.Rsp + 8 > stack_hi) break;
            c.Rip = *reinterpret_cast<DWORD64*>(c.Rsp);
            c.Rsp += 8;
            continue;
        }
        void* data = nullptr;
        DWORD64 frame = 0;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, c.Rip, fn, &c, &data, &frame, nullptr);
        if (c.Rsp < stack_lo || c.Rsp >= stack_hi) break;
    }
    return w;
}

// Whether view page `index` is a granule page in the title's page table
inline bool granule_page(std::uint32_t index) {
    const std::uint8_t* base = image();
    std::uint64_t table = 0;
    if (!base) return false;
    std::memcpy(&table, base + kPageTableRva, 8);
    return table && (reinterpret_cast<const std::uint64_t*>(table)[index] & kGranulePage) == kGranulePage;
}

inline LONG CALLBACK handle_fault(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    if (r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->NumberParameters < 2 || t_holding)
        return EXCEPTION_CONTINUE_SEARCH;
    std::uintptr_t cpu = 0, gpu = 0, size = 0;
    const std::uintptr_t at = r->ExceptionInformation[1];
    if (!views(cpu, gpu, size) || at < cpu || at >= cpu + size) return EXCEPTION_CONTINUE_SEARCH;
    Pool& p = pool();
    const std::uint32_t index = std::uint32_t((at - cpu) / kPage);
    {
        // Seen without the lock first: attributing a fault takes the loader's lookups, which must not run under it
        AcquireSRWLockShared(&p.lock);
        const auto it = p.pages.find(index);
        const bool ours = it != p.pages.end() && it->second.state == State::guarded;
        ReleaseSRWLockShared(&p.lock);
        if (!ours) return EXCEPTION_CONTINUE_SEARCH;
    }
    const Who w = who(p, *info->ContextRecord);
    std::string module;
    if (!w.rva && !w.runtime) {
        module = rt::shims::module_offset(w.first);
        module = module.substr(0, module.find('+'));
    }
    const bool write = r->ExceptionInformation[0] == 1;
    const bool whole = !granule_page(index);
    const Locked lock(p);
    const auto it = p.pages.find(index);
    if (it == p.pages.end() || it->second.state != State::guarded) {
        // Opened by another thread meanwhile: retried, unless its protection still refuses this access
        MEMORY_BASIC_INFORMATION m{};
        if (it == p.pages.end() || !VirtualQuery(reinterpret_cast<void*>(at), &m, sizeof(m)) ||
            (m.Protect & (PAGE_NOACCESS | PAGE_GUARD)))
            return EXCEPTION_CONTINUE_SEARCH;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    DWORD was = 0;
    VirtualProtect(reinterpret_cast<void*>(cpu + std::uintptr_t(index) * kPage), kPage, it->second.old, &was);
    it->second.state = State::open;
    Site* site = nullptr;
    if (w.rva) {
        site = &p.game_sites[w.rva];
        (whole ? p.touched_whole : p.touched_granule) += 1;
    } else if (w.runtime) {
        (write ? p.self_writes : p.self_reads) += 1;
    } else {
        site = &p.other_modules[module];
    }
    if (site) {
        (write ? site->writes : site->reads) += 1;
        if (whole) (write ? site->whole_writes : site->whole_reads) += 1;
    }
    return EXCEPTION_CONTINUE_EXECUTION;  // retried with the old protection
}

inline void report(Pool& p) {
    std::uint64_t cpu_only = 0, gpu_only = 0, both = 0, guarded = 0, both_granule = 0, touched_granule, touched_whole;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> top;
    std::uint64_t game_reads = 0, game_writes = 0, self_reads, self_writes, guards;
    {
        const Locked lock(p);
        for (const auto& [index, page] : p.pages) {
            cpu_only += page.cpu && !page.gpu;
            gpu_only += page.gpu && !page.cpu;
            both += page.cpu && page.gpu;
            both_granule += page.cpu && page.gpu && granule_page(index);
            guarded += page.state == State::guarded;
        }
        for (const auto& [rva, s] : p.game_sites) {
            top.push_back({s.reads + s.writes, rva});
            game_reads += s.reads;
            game_writes += s.writes;
        }
        touched_granule = p.touched_granule;
        touched_whole = p.touched_whole;
        self_reads = p.self_reads;
        self_writes = p.self_writes;
        guards = p.guards;
    }
    std::sort(top.rbegin(), top.rend());
    std::string whole_sites, others;
    {
        const Locked lock(p);
        std::vector<std::pair<std::uint64_t, std::uint32_t>> by_whole;
        for (const auto& [rva, s] : p.game_sites)
            if (s.whole_reads + s.whole_writes) by_whole.push_back({s.whole_reads + s.whole_writes, rva});
        std::sort(by_whole.rbegin(), by_whole.rend());
        for (std::size_t i = 0; i < by_whole.size() && i < 16; ++i) {
            const Site& s = p.game_sites[by_whole[i].second];
            char line[64];
            std::snprintf(line, sizeof(line), " 0x%x r%llu w%llu;", by_whole[i].second,
                          (unsigned long long)s.whole_reads, (unsigned long long)s.whole_writes);
            whole_sites += line;
        }
        for (const auto& [module, s] : p.other_modules) {
            char line[160];
            std::snprintf(line, sizeof(line), " %s r%llu w%llu (whole r%llu w%llu);", module.c_str(),
                          (unsigned long long)s.reads, (unsigned long long)s.writes,
                          (unsigned long long)s.whole_reads, (unsigned long long)s.whole_writes);
            others += line;
        }
    }
    BT_INFO("pool access", "whole-page touches by game site (RVA):%s; other modules:%s\n", whole_sites.c_str(),
            others.c_str());
    std::string sites;
    for (std::size_t i = 0; i < top.size() && i < 16; ++i) {
        const Locked lock(p);
        const Site& s = p.game_sites[top[i].second];
        char line[64];
        std::snprintf(line, sizeof(line), " 0x%x r%llu w%llu;", top[i].second, (unsigned long long)s.reads,
                      (unsigned long long)s.writes);
        sites += line;
    }
    BT_INFO("pool access", "pages: CPU only %llu (%llu MiB), GPU only %llu, both %llu (%llu MiB, %llu guarded; %llu "
            "granule pages, %llu MiB); %llu guards; game touches in granule pages %llu, in whole pages %llu; touches "
            "of guarded pages: game %llu reads %llu writes, runtime %llu reads %llu writes; game sites (RVA):%s\n",
            (unsigned long long)cpu_only, (unsigned long long)(cpu_only >> 4), (unsigned long long)gpu_only,
            (unsigned long long)both, (unsigned long long)(both >> 4), (unsigned long long)guarded,
            (unsigned long long)both_granule, (unsigned long long)(both_granule >> 4), (unsigned long long)guards,
            (unsigned long long)touched_granule, (unsigned long long)touched_whole,
            (unsigned long long)game_reads, (unsigned long long)game_writes,
            (unsigned long long)self_reads, (unsigned long long)self_writes, sites.c_str());
}

// Each second: pages in both views for POOL_ACCESS_ARM_MS that are not guarded get guarded (again)
inline void sweep(Pool& p) {
    std::uintptr_t cpu = 0, gpu = 0, size = 0;
    if (!views(cpu, gpu, size)) return;
    const auto arm = std::chrono::milliseconds(sw::get(sw::POOL_ACCESS_ARM_MS));
    const auto now = std::chrono::steady_clock::now();
    const Locked lock(p);
    for (auto& [index, page] : p.pages) {
        if (!page.cpu || !page.gpu || page.state == State::guarded || now - page.since < arm) continue;
        // Added at the first guard, as copy_ledger's: by then the title's own handler (which takes every access
        // violation as its crash) exists, and a handler added later runs ahead of it
        static const bool handler = AddVectoredExceptionHandler(1, &handle_fault) != nullptr;
        (void)handler;
        if (VirtualProtect(reinterpret_cast<void*>(cpu + std::uintptr_t(index) * kPage), kPage, PAGE_NOACCESS,
                           &page.old)) {
            page.state = State::guarded;
            ++p.guards;
        }
    }
}

// Before the title runs
inline void install(const std::uint8_t* game_base) {
    if (!on()) return;
    image() = game_base;
    Pool& p = pool();
    p.game_lo = reinterpret_cast<std::uintptr_t>(game_base);
    p.game_hi = image_end(p.game_lo);
    p.rt_lo = reinterpret_cast<std::uintptr_t>(GetModuleHandleW(nullptr));
    p.rt_hi = image_end(p.rt_lo);
    std::thread([] {
        for (unsigned tick = 1;; ++tick) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            sweep(pool());
            if (tick % 10 == 0) report(pool());
        }
    }).detach();
    BT_INFO("pool access", "on: stream pool pages in both views guarded %llu ms after mapping\n",
            (unsigned long long)sw::get(sw::POOL_ACCESS_ARM_MS));
}

// A mapping change of the page at view address `va` (`mapped` false: unmapped). The view is replaced, so a guard on
// it is gone either way.
inline void note(bool cpu_view, std::uintptr_t va, bool mapped) {
    if (!on()) return;
    std::uintptr_t cpu = 0, gpu = 0, size = 0;
    if (!views(cpu, gpu, size)) return;
    const std::uintptr_t base = cpu_view ? cpu : gpu;
    if (va < base || va >= base + size) return;
    Pool& p = pool();
    const Locked lock(p);
    const std::uint32_t index = std::uint32_t((va - base) / kPage);
    Page& page = p.pages[index];
    const bool was_both = page.cpu && page.gpu;
    (cpu_view ? page.cpu : page.gpu) = mapped;
    if (cpu_view) page.state = State::open;
    if (page.cpu && page.gpu && !was_both) page.since = std::chrono::steady_clock::now();
    if (!page.cpu && !page.gpu) p.pages.erase(index);
}

// Before a system call writes [address, address + size): its guarded pool pages opened (counted as the runtime's)
inline void unguard(const void* address, std::size_t size) {
    if (!on() || !size) return;
    std::uintptr_t cpu = 0, gpu = 0, view = 0;
    if (!views(cpu, gpu, view)) return;
    const auto begin = reinterpret_cast<std::uintptr_t>(address);
    if (begin + size <= cpu || begin >= cpu + view) return;
    Pool& p = pool();
    const Locked lock(p);
    for (std::uintptr_t va = std::max(begin, cpu) & ~(kPage - 1); va < std::min(begin + size, cpu + view); va += kPage) {
        const auto it = p.pages.find(std::uint32_t((va - cpu) / kPage));
        if (it == p.pages.end() || it->second.state != State::guarded) continue;
        DWORD was = 0;
        VirtualProtect(reinterpret_cast<void*>(va), kPage, it->second.old, &was);
        it->second.state = State::open;
        p.self_writes += 1;
    }
}

}  // namespace bootytrap::pool_access
