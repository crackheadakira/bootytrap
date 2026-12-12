#pragma once

// Which pages of title memory the title wrote since a consumer last copied them, so per-submit copies of title
// memory (the descriptor heaps, title textures) move only what changed. Title GPU memory is mostly physical-page views
// (file-mapping sections), which Windows' write watching cannot watch, so pages are guarded instead (as VIctory's
// victory-gpu watch.rs does for its views): after a consumer copies a page it becomes read-only, and the first write
// to it faults; a vectored exception handler then counts the write, makes the page writable again and resumes the
// write. Each page faults at most once between two copies.
//
// Consumers keep the counter value they last copied per page (Cursor), so several consumers of one range each see
// every write. A page is protected before it is copied, so a write during the copy faults and is seen next time.
//
// A system call cannot take the fault: one that writes into a guarded page fails. Writers the runtime knows about
// (DirectStorage requests) call prepare_write on their destination first.
//
// Pages the GPU also has imported as host memory (a title buffer placed in its own pages, an existing heap opened from
// an address) are never guarded: the kernel driver checks such pages on every command submission, and a read-only one
// made it reject the submission (RADV: "The CS has been rejected", the device then lost). exclude() names them; they
// are copied at every sync instead.

#include "os/win32_types.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>
#include "os/fault.h"
#include "os/vm.h"
#include "core/log.h"
#include "core/switches.h"
#include "os/process.h"

namespace bootytrap::write_tracker {

inline constexpr std::uintptr_t kPage = 4096;
inline constexpr int kMaxRegions = 4096;  // every title texture takes one (run fps6: 256 ran out in the menus)

struct Region {
    std::uintptr_t base = 0;  // page-aligned
    std::size_t pages = 0;
    std::unique_ptr<std::atomic<std::uint32_t>[]> version;  // writes seen (starts at 1)
    std::unique_ptr<std::atomic<std::uint8_t>[]> guarded;   // 1 while the page is read-only for us
    std::unique_ptr<std::atomic<std::uint8_t>[]> excluded;  // 1: imported by the GPU, never guarded (exclude)
};

struct State {
    std::mutex mutex;  // registration only; the handler reads published regions without it
    Region regions[kMaxRegions];
    std::atomic<int> count{0};
    PVOID handler = nullptr;
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> exclusions;  // [begin, end), under mutex
};

inline State& state() {
    static State* s = new State;  // never destroyed: the handler may run during process exit
    return *s;
}

inline LONG CALLBACK handle_fault(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* r = info->ExceptionRecord;
    if (r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->NumberParameters < 2 || r->ExceptionInformation[0] != 1)
        return EXCEPTION_CONTINUE_SEARCH;
    const std::uintptr_t address = r->ExceptionInformation[1];
    State& s = state();
    const int n = s.count.load(std::memory_order_acquire);
    // Regions are widened to whole pages, so two can share a page (small textures side by side): every region holding
    // the page records the write, and the page is made writable once. Two threads can fault on the same page: the
    // second finds it unguarded everywhere and only retries the write.
    bool ours = false, guarded = false;
    for (int i = 0; i < n; ++i) {
        Region& g = s.regions[i];
        if (address < g.base || address >= g.base + g.pages * kPage) continue;
        ours = true;
        const std::size_t page = (address - g.base) / kPage;
        if (g.guarded[page].exchange(0, std::memory_order_acq_rel)) {
            g.version[page].fetch_add(1, std::memory_order_acq_rel);
            guarded = true;
        }
    }
    if (!ours) return EXCEPTION_CONTINUE_SEARCH;
    if (guarded) {
        rt::os::vm::protect(reinterpret_cast<void*>(address & ~(std::uintptr_t(kPage) - 1)), kPage,
                            rt::os::vm::kReadWrite);
    }
    return EXCEPTION_CONTINUE_EXECUTION;
}

// Registers [base, base + size) (widened to whole pages); -1 when full. Nothing is guarded until a consumer copies.
inline int track(std::uintptr_t base, std::size_t size) {
    State& s = state();
    // BOOTYTRAP_WRITE_TRACK=0: nothing is tracked and every sync copies its whole range, as before the tracker.
    static const bool off = !sw::get(sw::WRITE_TRACK);
    if (off) return -1;
    std::lock_guard lock(s.mutex);
    if (!s.handler) s.handler = rt::os::fault::add_handler(&handle_fault);
    const int n = s.count.load(std::memory_order_relaxed);
    if (n >= kMaxRegions || !size) return -1;
    Region& g = s.regions[n];
    g.base = base & ~(kPage - 1);
    g.pages = (base + size - g.base + kPage - 1) / kPage;
    g.version = std::make_unique<std::atomic<std::uint32_t>[]>(g.pages);
    g.guarded = std::make_unique<std::atomic<std::uint8_t>[]>(g.pages);
    g.excluded = std::make_unique<std::atomic<std::uint8_t>[]>(g.pages);
    for (std::size_t p = 0; p < g.pages; ++p) g.version[p].store(1, std::memory_order_relaxed);
    for (const auto& [begin, end] : s.exclusions)
        for (std::size_t p = 0; p < g.pages; ++p) {
            const std::uintptr_t at = g.base + p * kPage;
            if (at < end && at + kPage > begin) g.excluded[p].store(1, std::memory_order_relaxed);
        }
    s.count.store(n + 1, std::memory_order_release);
    return n;
}

// What one consumer copied of one region.
struct Cursor {
    int region = -1;
    std::vector<std::uint32_t> copied;  // per page; 0 = never
};

inline Cursor cursor(int region) {
    Cursor c;
    c.region = region;
    if (region >= 0) c.copied.assign(state().regions[region].pages, 0);
    return c;
}

// Calls copy(begin, end) for each run of pages written since this cursor last copied them, inside [from, to), after
// guarding them (the whole range when the cursor's region is not tracked). Returns whether anything was copied.
// Pages that are never guarded (untracked or excluded) are copied on every call, so only [need_from, need_to) of them:
// the bytes the caller reads, not its page-rounded range (sp394: whole pages of GPU-imported descriptor heaps read
// over the bus for every table, 21 s of the replay thread in 90 s)
template <class Copy>
bool sync(Cursor& c, std::uintptr_t from, std::uintptr_t to, Copy&& copy, std::uintptr_t need_from = 0,
          std::uintptr_t need_to = ~std::uintptr_t(0)) {
    const auto every_time = [&](std::uintptr_t b, std::uintptr_t e) {
        b = std::max(b, need_from);
        e = std::min(e, need_to);
        if (b >= e) return false;
        copy(b, e);
        return true;
    };
    if (c.region < 0) return every_time(from, to);   // not tracked (switched off, or no region left)
    Region& g = state().regions[c.region];
    const std::uintptr_t end_of_region = g.base + g.pages * kPage;
    if (from < g.base) from = g.base;
    if (to > end_of_region) to = end_of_region;
    if (from >= to) return false;
    bool any = false;
    std::size_t p = (from - g.base) / kPage;
    const std::size_t last = (to - g.base + kPage - 1) / kPage;
    while (p < last) {
        if (g.excluded[p].load(std::memory_order_acquire)) {   // imported by the GPU: copied every time, never guarded
            any |= every_time(std::max(from, g.base + p * kPage), std::min(to, g.base + (p + 1) * kPage));
            ++p;
            continue;
        }
        if (g.version[p].load(std::memory_order_acquire) == c.copied[p]) {
            ++p;
            continue;
        }
        std::size_t q = p;
        std::vector<std::uint32_t> seen;
        while (q < last && !g.excluded[q].load(std::memory_order_acquire) &&
               g.version[q].load(std::memory_order_acquire) != c.copied[q]) {
            seen.push_back(g.version[q].load(std::memory_order_acquire));
            g.guarded[q].store(1, std::memory_order_release);
            ++q;
        }
        if (!rt::os::vm::protect(reinterpret_cast<void*>(g.base + p * kPage), (q - p) * kPage, rt::os::vm::kRead)) {
            // Memory whose protection cannot change (the title's own GPU allocations, say) never faults on a write,
            // so a copy here would be the last one: such pages are copied every time instead, as excluded ones.
            const std::uint32_t error = rt::os::last_error();
            const auto region = rt::os::vm::query(reinterpret_cast<void*>(g.base + p * kPage));
            BT_WARN_FIRST(4, "write tracker", "pages at %p (+%zu) cannot be made read-only (error %lu, %s); they "
                                  "are copied at every sync\n", reinterpret_cast<void*>(g.base + p * kPage),
                                  (q - p) * kPage, static_cast<unsigned long>(error),
                                  region ? rt::os::vm::describe(*region).c_str() : "no region");
            for (std::size_t i = p; i < q; ++i) {
                g.guarded[i].store(0, std::memory_order_release);
                g.excluded[i].store(1, std::memory_order_release);
                // The failed call may have changed part of the range (it spans several XMem views): undo page by page.
                rt::os::vm::protect(reinterpret_cast<void*>(g.base + i * kPage), kPage, rt::os::vm::kReadWrite);
            }
        }
        copy(std::max(from, g.base + p * kPage), std::min(to, g.base + q * kPage));
        for (std::size_t i = p; i < q; ++i) c.copied[i] = seen[i - p];
        any = true;
        p = q;
    }
    return any;
}

// [address, address + size) is imported by the GPU: never guard it, and unguard what is guarded now (counted as
// written). Applies to regions tracked later too.
inline void exclude(const void* address, std::size_t size) {
    State& s = state();
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(address), end = begin + size;
    std::lock_guard lock(s.mutex);
    s.exclusions.emplace_back(begin, end);
    const int n = s.count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        Region& g = s.regions[i];
        const std::uintptr_t region_end = g.base + g.pages * kPage;
        if (end <= g.base || begin >= region_end) continue;
        const std::size_t first = (std::max(begin, g.base) - g.base) / kPage;
        const std::size_t last = (std::min(end, region_end) - g.base + kPage - 1) / kPage;
        for (std::size_t p = first; p < last; ++p) {
            g.excluded[p].store(1, std::memory_order_release);
            if (!g.guarded[p].exchange(0, std::memory_order_acq_rel)) continue;
            g.version[p].fetch_add(1, std::memory_order_acq_rel);
            rt::os::vm::protect(reinterpret_cast<void*>(g.base + p * kPage), kPage, rt::os::vm::kReadWrite);
        }
    }
}

// Whether some region watches the page holding `address`
inline bool watched(std::uintptr_t address) {
    State& s = state();
    const int n = s.count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        const Region& g = s.regions[i];
        if (address >= g.base && address < g.base + g.pages * kPage) return true;
    }
    return false;
}

// Whether `address` lies in memory the GPU imports (exclude())
inline bool excluded(std::uintptr_t address) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    for (const auto& [begin, end] : s.exclusions)
        if (address >= begin && address < end) return true;
    return false;
}

// Makes [address, address + size) writable before a write the fault cannot catch (a system call), counting it as
// written.
inline std::size_t prepare_write(const void* address, std::size_t size) {
    std::size_t opened = 0;
    State& s = state();
    const std::uintptr_t begin = reinterpret_cast<std::uintptr_t>(address), end = begin + size;
    const int n = s.count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        Region& g = s.regions[i];
        const std::uintptr_t region_end = g.base + g.pages * kPage;
        if (end <= g.base || begin >= region_end) continue;
        const std::size_t first = (std::max(begin, g.base) - g.base) / kPage;
        const std::size_t last = (std::min(end, region_end) - g.base + kPage - 1) / kPage;
        for (std::size_t p = first; p < last; ++p) {
            if (!g.guarded[p].exchange(0, std::memory_order_acq_rel)) continue;
            g.version[p].fetch_add(1, std::memory_order_acq_rel);
            rt::os::vm::protect(reinterpret_cast<void*>(g.base + p * kPage), kPage, rt::os::vm::kReadWrite);
            ++opened;
        }
    }
    return opened;
}

}  // namespace bootytrap::write_tracker
