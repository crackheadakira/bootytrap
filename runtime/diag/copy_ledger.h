#pragma once

// What the runtime copies between the title's memory and GPU memory, per path: copy.<path>.calls and .bytes in the
// run summary, always counted, and logged every 10 s under BOOTYTRAP_REPORTS.
//
// BOOTYTRAP_COPY_LEDGER=owners sorts the bytes the paths copy out of title memory by who allocated that memory
// (rt::memory::Owner) and by the allocating call, with the host allocations of the unrecorded rest.
// BOOTYTRAP_COPY_LEDGER=touch adds that and the touch check, for the paths that copy title memory for the GPU: after such a
// copy the source pages are made no-access. The title's first CPU read or write of a page then faults once, counts
// as a touch, and the page keeps its old protection from then on. The report says how many of the bytes each path
// copied lie in pages the title never touched again after the first copy: data that could live on the GPU side with
// no copying at all. The runtime's own reads fault too (told apart by the faulting stack: the first frame in the
// game's image or in the runtime's); they open the page until the path's next copy guards it again.
// Never guarded: pages outside the title's own allocations (a copy range can run past one into the host's heap or a
// thread's stack, sp396), pages the write tracker watches (the title writes those anyway), pages the GPU imports (a
// protected one gets the submission rejected), and pages that cannot be protected. A system call cannot take the
// fault: DirectStorage opens its destinations first (unguard); any other system call into a guarded page fails, so
// =touch is a diagnostic mode only. An XMem remap that replaces a guarded page's view loses its guard, and the page
// then counts as untouched.

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/log.h"
#include "core/shims.h"
#include "core/overlay_stats.h"
#include "core/switches.h"
#include "memory/readable.h"
#include "memory/write_tracker.h"

namespace bootytrap::copy_ledger {

enum Path : int {
    kArena,             // title memory into the arena (sync_title_arena)
    kMirror,            // title memory into a mirror buffer (sync_title_mirror)
    kWindowChecked,     // window mirror pages read to see whether they changed (copy_window_page)
    kWindowCopied,      // ... and copied into their slot because they had
    kWindowSection,     // section pages into window slots (copy_window_page, copy_window_bytes)
    kPlacedShadow,      // a placed descriptor heap's title pages into its shadow (read_placed_title)
    kPlacedWrite,       // the layer's own descriptor writes into the arena and shadow (mirror_placed)
    kTableDescriptors,  // changed descriptor table runs into the arena (sync_table_descriptors)
    kTableScan,         // descriptor tables read to find their buffers (collect_table_buffers)
    kTextureFill,       // title textures detiled and uploaded (upload_title_texture)
    kTextureSparse,     // sparse texture pages detiled (sync_sparse_texture)
    kUpload,            // WriteToSubresource and texture region writes through staging
    kDStorage,          // DirectStorage results into title memory
    kReadback,          // ReadFromSubresource: GPU data back to the title
    kLabel,             // label values written into title memory on fence completion
    kBvhInstances,      // BVH instance records translated at submit
    kSkippedInvisible,  // guessed GPU reads of memory the console GPU cannot see, not copied (GPU_VISIBLE_ONLY)
    kPaths,
};

inline const char* name(int p) {
    static const char* const names[kPaths] = {"arena",          "mirror",         "window_checked", "window_copied",
                                              "window_section", "placed_shadow",  "placed_write",   "table_descriptors",
                                              "table_scan",     "texture_fill",   "texture_sparse", "upload",
                                              "dstorage",       "readback",       "label",          "bvh_instances",
                                              "skipped_invisible"};
    return p >= 0 && p < kPaths ? names[p] : "?";
}

struct Counters {
    std::atomic<std::int64_t>* calls[kPaths];
    std::atomic<std::int64_t>* bytes[kPaths];
};

inline Counters& counters() {
    static Counters* c = [] {
        auto* n = new Counters;
        for (int p = 0; p < kPaths; ++p) {
            static std::string keep[kPaths * 2];
            keep[2 * p] = std::string("copy.") + name(p) + ".calls";
            keep[2 * p + 1] = std::string("copy.") + name(p) + ".bytes";
            n->calls[p] = &stats::named(keep[2 * p].c_str());
            n->bytes[p] = &stats::named(keep[2 * p + 1].c_str());
        }
        return n;
    }();
    return *c;
}

// ---- the touch check ----

constexpr std::uintptr_t kPage = 4096;

enum PageState : std::uint8_t { kGuarded = 1, kOpenSelf, kTouched, kNew,
    // why a page is not guarded
    kSkipImage, kSkipForeign, kSkipWatched, kSkipImported, kSkipProtect };
constexpr int kSkipReasons = 5;
inline const char* skip_name(int r) {
    static const char* const names[kSkipReasons] = {"game image", "not the title's allocation", "write-tracked",
                                                    "GPU-imported", "protect failed"};
    return names[r];
}

struct Page {
    PageState state = kNew;
    std::uint8_t path = 0;  // the path that copied it first
    DWORD old = 0;          // its protection before the first guard
    std::uint64_t copied = 0;
    std::uintptr_t allocation = 0;  // for kSkipForeign: the host allocation it lies in
};

struct Allocation {
    DWORD type = 0, protect = 0;
};

struct Touch {
    SRWLOCK lock = SRWLOCK_INIT;
    std::unordered_map<std::uintptr_t, Page> pages;
    std::unordered_map<std::uintptr_t, Allocation> foreign;  // allocation base -> what VirtualQuery said
    std::uintptr_t game_lo = 0, game_hi = 0, rt_lo = 0, rt_hi = 0;
    std::atomic<std::int64_t> game_faults{0}, self_faults{0};
};

inline Touch& touch() {
    static Touch* t = new Touch;  // never destroyed: the handler may run during process exit
    return *t;
}

// Held per thread, so a fault under the lock (in the host's code it calls) goes on to the other handlers instead of
// waiting for itself
inline thread_local bool t_holding = false;

struct Locked {
    Touch& t;
    explicit Locked(Touch& touch) : t(touch) {
        AcquireSRWLockExclusive(&t.lock);
        t_holding = true;
    }
    ~Locked() {
        t_holding = false;
        ReleaseSRWLockExclusive(&t.lock);
    }
    Locked(const Locked&) = delete;
    Locked& operator=(const Locked&) = delete;
};

inline bool touch_on() {
    static const bool on = sw::get(sw::COPY_LEDGER) == "touch";
    return on;
}

inline std::uintptr_t image_end(std::uintptr_t base) {
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + dos->e_lfanew);
    return base + nt->OptionalHeader.SizeOfImage;
}

// Whose code touched the page: the first frame on the faulting stack in the game's image (true) or the runtime's
enum class Who { game, self };
inline Who who(const CONTEXT& start) {
    const Touch& t = touch();
    const auto* tib = reinterpret_cast<const NT_TIB*>(NtCurrentTeb());
    const auto stack_lo = reinterpret_cast<DWORD64>(tib->StackLimit), stack_hi = reinterpret_cast<DWORD64>(tib->StackBase);
    CONTEXT c = start;
    for (int i = 0; i < 8 && c.Rip; ++i) {
        if (c.Rip >= t.game_lo && c.Rip < t.game_hi) return Who::game;
        if (c.Rip >= t.rt_lo && c.Rip < t.rt_hi) return Who::self;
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
    return Who::self;
}

// Whether `protect` allows an access of kind `access` (an access violation's first parameter: 0 read, 1 write, 8 run)
inline bool allows(DWORD protect, ULONG_PTR access) {
    if (!protect || (protect & (PAGE_NOACCESS | PAGE_GUARD))) return false;
    constexpr DWORD kWrite = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    constexpr DWORD kRun = PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    if (access == 1) return protect & kWrite;
    if (access == 8) return protect & kRun;
    return true;
}

inline LONG CALLBACK handle_fault(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    if (r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->NumberParameters < 2) return EXCEPTION_CONTINUE_SEARCH;
    if (t_holding) return EXCEPTION_CONTINUE_SEARCH;
    const std::uintptr_t page = r->ExceptionInformation[1] & ~(kPage - 1);
    Touch& t = touch();
    const Locked lock(t);
    const auto it = t.pages.find(page);
    if (it == t.pages.end()) return EXCEPTION_CONTINUE_SEARCH;
    if (it->second.state != kGuarded) {
        // Another thread's fault (or unguard) opened the page between this access and the lock: retried, unless
        // its protection still refuses the access (then it is not this check's fault)
        if (it->second.state != kTouched && it->second.state != kOpenSelf) return EXCEPTION_CONTINUE_SEARCH;
        MEMORY_BASIC_INFORMATION m{};
        if (!VirtualQuery(reinterpret_cast<void*>(page), &m, sizeof(m)) || !allows(m.Protect, r->ExceptionInformation[0]))
            return EXCEPTION_CONTINUE_SEARCH;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    DWORD was = 0;
    VirtualProtect(reinterpret_cast<void*>(page), kPage, it->second.old, &was);
    if (who(*info->ContextRecord) == Who::game) {
        it->second.state = kTouched;
        t.game_faults.fetch_add(1, std::memory_order_relaxed);
    } else {
        it->second.state = kOpenSelf;
        t.self_faults.fetch_add(1, std::memory_order_relaxed);
    }
    return EXCEPTION_CONTINUE_EXECUTION;  // retried with the old protection: a write tracker guard still faults
}

// After `path` copied title memory [src, src + bytes): guard its pages that are not settled yet
inline void guard(int path, std::uintptr_t src, std::uint64_t bytes) {
    Touch& t = touch();
    // Registered at the first guard, as the write tracker's: by then the title has added its own handler, which takes
    // every access violation as its crash, and a handler added later runs ahead of it
    static const bool handler = AddVectoredExceptionHandler(1, &handle_fault) != nullptr;
    (void)handler;
    // New pages are settled in three steps, so that the ownership checks, which take XMem's and the write tracker's
    // locks, run outside this one
    std::vector<std::uintptr_t> fresh_pages;
    {
        const Locked lock(t);
        for (std::uintptr_t page = src & ~(kPage - 1); page < src + bytes; page += kPage) {
            const std::uint64_t part = std::min(src + bytes, page + kPage) - std::max(src, page);
            auto [it, fresh] = t.pages.try_emplace(page);
            Page& g = it->second;
            g.copied += part;
            if (fresh) {
                g.path = std::uint8_t(path);
                g.state = kNew;
                fresh_pages.push_back(page);
            } else if (g.state == kOpenSelf) {
                DWORD was = 0;
                if (VirtualProtect(reinterpret_cast<void*>(page), kPage, PAGE_NOACCESS, &was)) g.state = kGuarded;
            }
        }
    }
    if (fresh_pages.empty()) return;
    std::vector<PageState> verdict(fresh_pages.size());
    std::vector<std::uintptr_t> allocation(fresh_pages.size());
    std::vector<Allocation> allocation_info(fresh_pages.size());
    for (std::size_t i = 0; i < fresh_pages.size(); ++i) {
        const std::uintptr_t page = fresh_pages[i];
        verdict[i] = page >= t.game_lo && page < t.game_hi        ? kSkipImage
                     : !rt::memory::title_allocated(page, kPage) ? kSkipForeign
                     : write_tracker::watched(page)              ? kSkipWatched
                     : write_tracker::excluded(page)             ? kSkipImported
                                                                 : kGuarded;
        MEMORY_BASIC_INFORMATION m{};
        if (verdict[i] == kSkipForeign && VirtualQuery(reinterpret_cast<void*>(page), &m, sizeof(m))) {
            allocation[i] = reinterpret_cast<std::uintptr_t>(m.AllocationBase);
            allocation_info[i] = {m.Type, m.AllocationProtect};
        }
    }
    const Locked lock(t);
    for (std::size_t i = 0; i < fresh_pages.size(); ++i) {
        Page& g = t.pages[fresh_pages[i]];
        if (g.state != kNew) continue;
        g.state = verdict[i];
        g.allocation = allocation[i];
        if (allocation[i]) t.foreign.try_emplace(allocation[i], allocation_info[i]);
        if (g.state == kGuarded && !VirtualProtect(reinterpret_cast<void*>(fresh_pages[i]), kPage, PAGE_NOACCESS, &g.old))
            g.state = kSkipProtect;
    }
}

// Before a system call writes [address, address + size): open its guarded pages (counted as the runtime's)
inline void unguard(const void* address, std::size_t size) {
    if (!touch_on() || !size) return;
    Touch& t = touch();
    const auto begin = reinterpret_cast<std::uintptr_t>(address);
    const Locked lock(t);
    for (std::uintptr_t page = begin & ~(kPage - 1); page < begin + size; page += kPage) {
        const auto it = t.pages.find(page);
        if (it == t.pages.end() || it->second.state != kGuarded) continue;
        DWORD was = 0;
        VirtualProtect(reinterpret_cast<void*>(page), kPage, it->second.old, &was);
        it->second.state = kOpenSelf;
    }
}

// ---- by owner: who allocated the title memory each path copies from (COPY_LEDGER=owners, and =touch) ----

inline bool owners_on() {
    static const bool on = !sw::get(sw::COPY_LEDGER).empty();
    return on;
}

struct Owners {
    std::atomic<std::uint64_t> bytes[kPaths][rt::memory::kOwners] = {};
    SRWLOCK lock = SRWLOCK_INIT;
    std::unordered_map<std::uintptr_t, std::uint64_t> by_caller[kPaths];  // recorded memory: allocating call -> bytes
    std::unordered_map<std::uintptr_t, std::uint64_t> by_base[kPaths];    // unrecorded: host allocation -> bytes
    std::unordered_map<std::uintptr_t, std::uintptr_t> base_of;           // 64 KiB page -> host allocation base
    std::unordered_set<std::uintptr_t> xmem_reserved;                     // bases XMem calls reserved, not mapped
};

inline Owners& owners() {
    static Owners* o = new Owners;
    return *o;
}

inline void note_owner(int path, std::uint64_t bytes, std::uintptr_t src) {
    const rt::memory::OwnerInfo info = rt::memory::title_owner(src);
    Owners& o = owners();
    o.bytes[path][int(info.owner)].fetch_add(bytes, std::memory_order_relaxed);
    if (info.owner == rt::memory::Owner::physical) return;
    std::uintptr_t base = 0;
    if (info.owner == rt::memory::Owner::none) {
        const std::uintptr_t page = src & ~std::uintptr_t(0xFFFF);
        AcquireSRWLockShared(&o.lock);
        const auto it = o.base_of.find(page);
        const bool known = it != o.base_of.end();
        if (known) base = it->second;
        ReleaseSRWLockShared(&o.lock);
        bool reserved = false;
        if (!known) {
            MEMORY_BASIC_INFORMATION m{};
            base = VirtualQuery(reinterpret_cast<void*>(src), &m, sizeof(m))
                       ? reinterpret_cast<std::uintptr_t>(m.AllocationBase)
                       : 0;
            reserved = rt::memory::query_mapped(src, 1) == 0;
        }
        AcquireSRWLockExclusive(&o.lock);
        if (!known) o.base_of[page] = base;
        if (reserved) o.xmem_reserved.insert(base);
        o.by_base[path][base] += bytes;
        ReleaseSRWLockExclusive(&o.lock);
        return;
    }
    AcquireSRWLockExclusive(&o.lock);
    o.by_caller[path][info.caller ? info.caller : std::uintptr_t(info.owner)] += bytes;  // no call: by owner
    ReleaseSRWLockExclusive(&o.lock);
}

template <class Map>
std::vector<std::pair<std::uint64_t, std::uintptr_t>> top(const Map& map, std::size_t n) {
    std::vector<std::pair<std::uint64_t, std::uintptr_t>> out;
    for (const auto& [key, bytes] : map) out.push_back({bytes, key});
    std::sort(out.rbegin(), out.rend());
    if (out.size() > n) out.resize(n);
    return out;
}

// Per path: the bytes by owner, the allocating calls of the recorded memory and the host allocations of the rest
inline void report_owners() {
    Owners& o = owners();
    std::vector<std::pair<std::uint64_t, std::uintptr_t>> callers[kPaths], bases[kPaths];
    std::unordered_set<std::uintptr_t> reserved;
    AcquireSRWLockShared(&o.lock);
    for (int p = 0; p < kPaths; ++p) {
        callers[p] = top(o.by_caller[p], 6);
        bases[p] = top(o.by_base[p], 6);
    }
    reserved = o.xmem_reserved;
    ReleaseSRWLockShared(&o.lock);
    for (int p = 0; p < kPaths; ++p) {
        std::string text;
        char line[192];
        for (int w = 0; w < rt::memory::kOwners; ++w)
            if (const std::uint64_t b = o.bytes[p][w].load(std::memory_order_relaxed)) {
                std::snprintf(line, sizeof(line), " %s %.1f MB,", rt::memory::owner_name(rt::memory::Owner(w)),
                              b / 1048576.0);
                text += line;
            }
        if (text.empty()) continue;
        if (!callers[p].empty()) {
            text += " allocated by:";
            for (const auto& [b, caller] : callers[p]) {
                std::snprintf(line, sizeof(line), " %s %.1f MB,",
                              caller >= std::uintptr_t(rt::memory::kOwners)
                                  ? rt::shims::module_offset(caller).c_str()
                                  : rt::memory::owner_name(rt::memory::Owner(caller)),
                              b / 1048576.0);
                text += line;
            }
        }
        if (!bases[p].empty()) {
            text += " unrecorded allocations:";
            for (const auto& [b, base] : bases[p]) {
                std::snprintf(line, sizeof(line), " 0x%llx %.1f MB%s,", static_cast<unsigned long long>(base),
                              b / 1048576.0, reserved.count(base) ? " (an XMem reservation, unmapped)" : "");
                text += line;
            }
        }
        BT_INFO("copy ledger", "%s by owner:%s\n", name(p), text.c_str());
    }
}

// ---- counting ----

inline void note(int path, std::uint64_t bytes) {
    if (!bytes) return;
    Counters& c = counters();
    c.calls[path]->fetch_add(1, std::memory_order_relaxed);
    c.bytes[path]->fetch_add(std::int64_t(bytes), std::memory_order_relaxed);
}

// A copy out of title memory at `src`: counted, and with =touch its pages guarded
inline void note(int path, std::uint64_t bytes, std::uintptr_t src) {
    note(path, bytes);
    if (owners_on() && src) note_owner(path, bytes, src);
    if (touch_on() && src) guard(path, src, bytes);
}

// Logs the counts (and with =touch, per path the bytes copied from pages the title touched again or never did), and
// publishes the touch totals as copy.<path>.untouched_bytes / .touched_bytes for the run summary
inline void report() {
    Counters& c = counters();
    std::string text;
    for (int p = 0; p < kPaths; ++p) {
        const std::int64_t b = c.bytes[p]->load(std::memory_order_relaxed);
        if (!b) continue;
        char line[96];
        std::snprintf(line, sizeof(line), " %s %.1f MB/%lld", name(p), b / 1048576.0,
                      static_cast<long long>(c.calls[p]->load(std::memory_order_relaxed)));
        text += line;
    }
    BT_INFO("copy ledger", "copied so far:%s\n", text.c_str());
    if (owners_on()) report_owners();
    if (!touch_on()) return;
    std::uint64_t touched[kPaths] = {}, untouched[kPaths] = {}, pages[kPaths] = {};
    std::uint64_t skipped[kPaths][kSkipReasons + 1] = {};  // the last: not settled yet
    std::unordered_map<std::uintptr_t, std::uint64_t> foreign_bytes[kPaths];  // allocation -> bytes copied from it
    std::unordered_map<std::uintptr_t, std::uint64_t> foreign_pages[kPaths];
    std::unordered_map<std::uintptr_t, Allocation> foreign;
    {
        Touch& t = touch();
        const Locked lock(t);
        foreign = t.foreign;
        for (const auto& [at, g] : t.pages) {
            ++pages[g.path];
            if (g.state == kSkipForeign) {
                foreign_bytes[g.path][g.allocation] += g.copied;
                ++foreign_pages[g.path][g.allocation];
            }
            if (g.state == kTouched) touched[g.path] += g.copied;
            else if (g.state == kGuarded || g.state == kOpenSelf) untouched[g.path] += g.copied;
            else if (g.state >= kSkipImage) skipped[g.path][g.state - kSkipImage] += g.copied;
            else skipped[g.path][kSkipReasons] += g.copied;
        }
    }
    text.clear();
    for (int p = 0; p < kPaths; ++p) {
        if (!pages[p]) continue;
        static std::string keep[kPaths * 2];
        if (keep[2 * p].empty()) {
            keep[2 * p] = std::string("copy.") + name(p) + ".untouched_bytes";
            keep[2 * p + 1] = std::string("copy.") + name(p) + ".touched_bytes";
        }
        stats::named(keep[2 * p].c_str()).store(std::int64_t(untouched[p]), std::memory_order_relaxed);
        stats::named(keep[2 * p + 1].c_str()).store(std::int64_t(touched[p]), std::memory_order_relaxed);
        char line[160];
        std::snprintf(line, sizeof(line), " %s: %llu pages (%.1f MB), never touched again %.1f MB, touched %.1f MB",
                      name(p), static_cast<unsigned long long>(pages[p]), pages[p] * double(kPage) / 1048576.0,
                      untouched[p] / 1048576.0, touched[p] / 1048576.0);
        text += line;
        for (int r = 0; r <= kSkipReasons; ++r)
            if (skipped[p][r]) {
                std::snprintf(line, sizeof(line), ", not guarded (%s) %.1f MB",
                              r < kSkipReasons ? skip_name(r) : "pending", skipped[p][r] / 1048576.0);
                text += line;
            }
        if (!foreign_bytes[p].empty()) {
            std::vector<std::pair<std::uint64_t, std::uintptr_t>> top;
            for (const auto& [base, n] : foreign_bytes[p]) top.push_back({n, base});
            std::sort(top.rbegin(), top.rend());
            text += " (not the title's, by allocation:";
            for (std::size_t i = 0; i < top.size() && i < 8; ++i) {
                const Allocation& a = foreign[top[i].second];
                std::snprintf(line, sizeof(line), " 0x%llx type 0x%lx protect 0x%lx %.1f MB over %llu pages,",
                              static_cast<unsigned long long>(top[i].second), a.type, a.protect,
                              top[i].first / 1048576.0,
                              static_cast<unsigned long long>(foreign_pages[p][top[i].second]));
                text += line;
            }
            if (top.size() > 8) text += " ...";
            text += ")";
        }
        text += ";";
    }
    BT_INFO("copy ledger", "touch check (%lld game touches, %lld runtime reads):%s\n",
            static_cast<long long>(touch().game_faults.load()), static_cast<long long>(touch().self_faults.load()),
            text.c_str());
}

// Before the title runs: the image ranges the touch check tells apart, its handler, and the 10 s report
inline void install(const std::uint8_t* game_base) {
    const bool reports = sw::get(sw::REPORTS);
    if (touch_on()) {
        Touch& t = touch();
        t.game_lo = reinterpret_cast<std::uintptr_t>(game_base);
        t.game_hi = image_end(t.game_lo);
        t.rt_lo = reinterpret_cast<std::uintptr_t>(GetModuleHandleW(nullptr));
        t.rt_hi = image_end(t.rt_lo);
        BT_INFO("copy ledger", "touch check on: copied title pages are guarded until the title touches them\n");
    }
    if (reports || owners_on())
        std::thread([] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::seconds(10));
                report();
            }
        }).detach();
}

}  // namespace bootytrap::copy_ledger
