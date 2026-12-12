// DEBUG (BOOTYTRAP_WAIT_CENSUS=1): where the title's threads wait, and who woke them.
//
// sp633's late cutscene ran at ~6 fps with the GPU busy 34 ms of a 169 ms frame and no CPU thread above ~38%: a
// chain of waits, not work. A sampling profile shows that a thread waits, not on what. These shims sit in front of
// the title's synchronisation imports (by their api-ms-win-core-synch names, as it imports them): every wait is timed
// by the call site in the title that made it, and every SetEvent / ReleaseSemaphore by the title remembers its call
// site per handle, so a finished wait names the title code that signalled it last. A wait with no title signaller
// was ended by something else: the runtime, the driver, a timeout. Every 10 s the census logs the call sites that
// waited longest, with their signallers, as module+offset for Ghidra.
//
// Locks (critical sections, exclusive SRW locks, msvcp140's _Mtx_lock) are tried first; only an acquisition that
// would block is timed, by its call site, with the call site that took that lock last (the holder it waited for, as
// far as a racy per-lock slot can tell). The title's scene draw-list builder (scene_BuildViewDrawLists) is timed at
// its one direct call, with the entity count of the view it builds.
//
// Off, the shims only forward and the builder is not hooked.

#include "os/win32_types.h"


#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "os/vm.h"
#include "os/win32_host.h"
#include "diag/wait_census.h"

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/shims.h"
#include "core/switches.h"
#include "os/thread.h"

namespace {

bool census_on() {
    static const bool on = bootytrap::sw::get(bootytrap::sw::WAIT_CENSUS);
    return on;
}

struct Site {
    std::int64_t ns = 0;
    std::uint64_t calls = 0;
    std::uint64_t timeouts = 0;
    DWORD thread = 0;  // the last thread that waited here
    std::unordered_map<std::uintptr_t, std::uint64_t> signallers;  // title call site (0: not the title) -> wakes
};

std::mutex g_mutex;
std::unordered_map<std::uintptr_t, Site> g_sites;          // waiting call site -> totals since the last report
std::unordered_map<HANDLE, std::uintptr_t> g_last_signal;  // handle -> the title call site that signalled it last

struct LockSite {
    std::int64_t ns = 0;
    std::int64_t max_ns = 0;
    std::uint64_t calls = 0;
    DWORD thread = 0;
    std::unordered_map<std::uintptr_t, std::uint64_t> holders;  // the call site that took the lock last -> waits
};
std::unordered_map<std::uintptr_t, LockSite> g_lock_sites;  // waiting call site -> contended acquisitions

// The call site that took each lock last, in slots by the lock's address: a diagnostic guess, racy by design.
struct Taker {
    std::atomic<std::uintptr_t> lock{0};
    std::atomic<std::uintptr_t> site{0};
};
Taker g_takers[8192];

Taker& taker(const void* lock) {
    const auto a = reinterpret_cast<std::uintptr_t>(lock);
    return g_takers[((a >> 3) * 0x9E3779B97F4A7C15ull) >> 51];
}

void note_taken(const void* lock, std::uintptr_t site) {
    Taker& t = taker(lock);
    t.lock.store(reinterpret_cast<std::uintptr_t>(lock), std::memory_order_relaxed);
    t.site.store(site, std::memory_order_relaxed);
}

std::uintptr_t last_taker(const void* lock) {
    Taker& t = taker(lock);
    const std::uintptr_t site = t.site.load(std::memory_order_relaxed);
    return t.lock.load(std::memory_order_relaxed) == reinterpret_cast<std::uintptr_t>(lock) ? site : 0;
}

struct Builder {
    std::int64_t ns = 0;
    std::int64_t max_ns = 0;
    std::uint64_t calls = 0;
    std::uint64_t entities = 0;
    std::uint64_t max_entities = 0;
    DWORD thread = 0;
};
Builder g_builder;

std::string where(std::uintptr_t address) {
    return address ? rt::shims::module_offset(address) : std::string("(not the title: runtime, driver or timeout)");
}

void report_loop() {
    for (;;) {
        std::this_thread::sleep_for(std::chrono::seconds(10));
        std::vector<std::pair<std::uintptr_t, Site>> sites;
        {
            std::lock_guard lock(g_mutex);
            sites.assign(g_sites.begin(), g_sites.end());
            g_sites.clear();
        }
        std::sort(sites.begin(), sites.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
        std::string text;
        char line[512];
        for (std::size_t i = 0; i < sites.size() && i < 16; ++i) {
            const Site& s = sites[i].second;
            std::vector<std::pair<std::uintptr_t, std::uint64_t>> by(s.signallers.begin(), s.signallers.end());
            std::sort(by.begin(), by.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            std::uint64_t wakes = 0;
            for (const auto& w : by) wakes += w.second;
            std::string woken;
            for (std::size_t k = 0; k < by.size() && k < 2; ++k) {
                std::snprintf(line, sizeof(line), "%s %s %.0f%%", k ? ";" : " woken by", where(by[k].first).c_str(),
                              wakes ? 100.0 * double(by[k].second) / double(wakes) : 0.0);
                woken += line;
            }
            std::snprintf(line, sizeof(line), "\n    %s (thread %lu): %.1f ms/s waiting, %llu waits, %llu timed out;%s",
                          where(sites[i].first).c_str(), static_cast<unsigned long>(s.thread), double(s.ns) / 1e7,
                          static_cast<unsigned long long>(s.calls), static_cast<unsigned long long>(s.timeouts),
                          woken.c_str());
            text += line;
        }
        BT_INFO("wait census", "the title's longest waits over 10 s:%s\n", text.c_str());

        std::vector<std::pair<std::uintptr_t, LockSite>> locks;
        Builder builder;
        {
            std::lock_guard lock(g_mutex);
            locks.assign(g_lock_sites.begin(), g_lock_sites.end());
            g_lock_sites.clear();
            builder = g_builder;
            g_builder = Builder{};
        }
        std::sort(locks.begin(), locks.end(), [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
        text.clear();
        for (std::size_t i = 0; i < locks.size() && i < 16; ++i) {
            const LockSite& s = locks[i].second;
            std::vector<std::pair<std::uintptr_t, std::uint64_t>> by(s.holders.begin(), s.holders.end());
            std::sort(by.begin(), by.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
            std::string held;
            for (std::size_t k = 0; k < by.size() && k < 2; ++k) {
                std::snprintf(line, sizeof(line), "%s %s %.0f%%", k ? ";" : " last taken at",
                              by[k].first ? rt::shims::module_offset(by[k].first).c_str() : "(unknown)",
                              s.calls ? 100.0 * double(by[k].second) / double(s.calls) : 0.0);
                held += line;
            }
            std::snprintf(line, sizeof(line), "\n    %s (thread %lu): %.1f ms/s blocked, %llu contended, worst %.2f ms;%s",
                          where(locks[i].first).c_str(), static_cast<unsigned long>(s.thread), double(s.ns) / 1e7,
                          static_cast<unsigned long long>(s.calls), double(s.max_ns) / 1e6, held.c_str());
            text += line;
        }
        BT_INFO("wait census", "the title's contended locks over 10 s:%s\n", text.empty() ? " none" : text.c_str());
        if (builder.calls)
            BT_INFO("wait census",
                    "scene_BuildViewDrawLists over 10 s: %llu calls (thread %lu), %.1f ms/s, %.2f ms each, worst %.2f "
                    "ms; entities %.0f each, most %llu\n",
                    static_cast<unsigned long long>(builder.calls), static_cast<unsigned long>(builder.thread),
                    double(builder.ns) / 1e7, double(builder.ns) / 1e6 / double(builder.calls),
                    double(builder.max_ns) / 1e6, double(builder.entities) / double(builder.calls),
                    static_cast<unsigned long long>(builder.max_entities));
    }
}

void start_reporter() {
    static std::once_flag once;
    std::call_once(once, [] { std::thread(rt::os::named("bt-wait-census", report_loop)).detach(); });
}

std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void note_wait(std::uintptr_t site, const HANDLE* handles, DWORD count, DWORD result, std::int64_t ns) {
    start_reporter();
    std::lock_guard lock(g_mutex);
    Site& s = g_sites[site];
    s.ns += ns;
    ++s.calls;
    s.thread = rt::os::host::GetCurrentThreadId();
    if (result == WAIT_TIMEOUT || !count) {
        ++s.timeouts;
        return;
    }
    std::uintptr_t signaller = 0;
    if (result >= WAIT_OBJECT_0 && result < WAIT_OBJECT_0 + count) {
        const auto it = g_last_signal.find(handles[result - WAIT_OBJECT_0]);
        if (it != g_last_signal.end()) signaller = it->second;
    }
    ++s.signallers[signaller];
}

void note_signal(HANDLE handle, std::uintptr_t site) {
    std::lock_guard lock(g_mutex);
    g_last_signal[handle] = site;
}

DWORD WINAPI wait_single(HANDLE handle, DWORD ms) {
    if (!census_on()) return rt::os::host::WaitForSingleObject(handle, ms);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    const std::int64_t t0 = now_ns();
    const DWORD r = rt::os::host::WaitForSingleObject(handle, ms);
    note_wait(site, &handle, 1, r, now_ns() - t0);
    return r;
}

DWORD WINAPI wait_single_ex(HANDLE handle, DWORD ms, BOOL alertable) {
    if (!census_on()) return rt::os::host::WaitForSingleObjectEx(handle, ms, alertable);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    const std::int64_t t0 = now_ns();
    const DWORD r = rt::os::host::WaitForSingleObjectEx(handle, ms, alertable);
    note_wait(site, &handle, 1, r, now_ns() - t0);
    return r;
}

DWORD WINAPI wait_multiple(DWORD count, const HANDLE* handles, BOOL all, DWORD ms) {
    if (!census_on()) return rt::os::host::WaitForMultipleObjects(count, handles, all, ms);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    const std::int64_t t0 = now_ns();
    const DWORD r = rt::os::host::WaitForMultipleObjects(count, handles, all, ms);
    note_wait(site, handles, count, r, now_ns() - t0);
    return r;
}

VOID WINAPI sleep_shim(DWORD ms) {
    if (!census_on()) return rt::os::host::Sleep(ms);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    const std::int64_t t0 = now_ns();
    rt::os::host::Sleep(ms);
    note_wait(site, nullptr, 0, WAIT_TIMEOUT, now_ns() - t0);
}

BOOL WINAPI set_event(HANDLE handle) {
    if (census_on()) note_signal(handle, reinterpret_cast<std::uintptr_t>(_ReturnAddress()));
    return rt::os::host::SetEvent(handle);
}

BOOL WINAPI release_semaphore(HANDLE handle, LONG count, LPLONG previous) {
    if (census_on()) note_signal(handle, reinterpret_cast<std::uintptr_t>(_ReturnAddress()));
    return rt::os::host::ReleaseSemaphore(handle, count, previous);
}

void note_lock(std::uintptr_t site, std::uintptr_t holder, std::int64_t ns) {
    start_reporter();
    std::lock_guard lock(g_mutex);
    LockSite& s = g_lock_sites[site];
    s.ns += ns;
    s.max_ns = std::max(s.max_ns, ns);
    ++s.calls;
    s.thread = rt::os::host::GetCurrentThreadId();
    ++s.holders[holder];
}

VOID WINAPI enter_critical_section(LPCRITICAL_SECTION cs) {
    if (!census_on()) return rt::os::host::EnterCriticalSection(cs);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    if (!rt::os::host::TryEnterCriticalSection(cs)) {
        const std::uintptr_t holder = last_taker(cs);
        const std::int64_t t0 = now_ns();
        rt::os::host::EnterCriticalSection(cs);
        note_lock(site, holder, now_ns() - t0);
    }
    note_taken(cs, site);
}

VOID WINAPI acquire_srw_exclusive(PSRWLOCK srw) {
    if (!census_on()) return rt::os::host::AcquireSRWLockExclusive(srw);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    if (!rt::os::host::TryAcquireSRWLockExclusive(srw)) {
        const std::uintptr_t holder = last_taker(srw);
        const std::int64_t t0 = now_ns();
        rt::os::host::AcquireSRWLockExclusive(srw);
        note_lock(site, holder, now_ns() - t0);
    }
    note_taken(srw, site);
}

// msvcp140's own: the host copy the loader binds the title to (pe_loader.cpp, prefer_host_copy)
using MtxFn = int(RT_CALLBACK*)(void*);
MtxFn msvcp(const char* name) { return reinterpret_cast<MtxFn>(rt::os::host::proc("msvcp140.dll", name)); }

int RT_CALLBACK mtx_lock(void* mtx) {
    static const MtxFn lock = msvcp("_Mtx_lock");
    static const MtxFn trylock = msvcp("_Mtx_trylock");
    if (!census_on() || !trylock) return lock(mtx);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    int r = trylock(mtx);  // _Thrd_success (0) when taken, _Thrd_busy otherwise
    if (r != 0) {
        const std::uintptr_t holder = last_taker(mtx);
        const std::int64_t t0 = now_ns();
        r = lock(mtx);
        note_lock(site, holder, now_ns() - t0);
    }
    note_taken(mtx, site);
    return r;
}

using BuildFn = void(RT_CALLBACK*)(std::uint64_t view);
BuildFn g_build_original = nullptr;

void RT_CALLBACK timed_build(std::uint64_t view) {
    const std::int64_t t0 = now_ns();
    g_build_original(view);
    const std::int64_t ns = now_ns() - t0;
    const std::uint64_t entities = std::uint64_t(*reinterpret_cast<const std::uint32_t*>(view + 0x9c)) +
                                   *reinterpret_cast<const std::uint32_t*>(view + 0xac);
    start_reporter();
    std::lock_guard lock(g_mutex);
    g_builder.ns += ns;
    g_builder.max_ns = std::max(g_builder.max_ns, ns);
    ++g_builder.calls;
    g_builder.entities += entities;
    g_builder.max_entities = std::max(g_builder.max_entities, entities);
    g_builder.thread = rt::os::host::GetCurrentThreadId();
}

}  // namespace

namespace bootytrap::wait_census {

void install(std::uint8_t* base) {
    if (!census_on() || !base) return;
    constexpr std::uint32_t kBuildRva = 0x3261fd0;
    static const std::uint8_t prologue[] = {0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53};
    if (std::memcmp(base + kBuildRva, prologue, sizeof(prologue)) != 0) {
        BT_WARN("wait census", "RVA 0x3261FD0 is not scene_BuildViewDrawLists (another build?), not timed\n");
        return;
    }
    g_build_original = reinterpret_cast<BuildFn>(base + kBuildRva);
    // the image's call goes to a near jump to timed_build, which calls the original
    const auto r = hooks::redirect_image_calls(base, kBuildRva, [](std::uint8_t* target) -> std::uint8_t* {
        std::uint8_t* t = hooks::alloc_near(target, 4096);
        if (!t) return nullptr;
        const auto to = reinterpret_cast<std::uint64_t>(&timed_build);
        t[0] = 0x48;
        t[1] = 0xB8;  // mov rax, timed_build
        std::memcpy(t + 2, &to, 8);
        t[10] = 0xFF;
        t[11] = 0xE0;  // jmp rax
        rt::os::vm::protect(t, 4096, rt::os::vm::kReadExecute);
        rt::os::vm::flush_code(t, 12);
        return t;
    });
    BT_INFO("wait census", "scene_BuildViewDrawLists timer: %s, %zu direct call(s)\n", r.ok ? "hooked" : r.error,
            r.redirected);
}

}  // namespace bootytrap::wait_census

SHIM_TABLE(wait_census,
    {"api-ms-win-core-synch-l1-1-0.dll", "WaitForSingleObject", reinterpret_cast<void*>(&wait_single)},
    {"api-ms-win-core-synch-l1-1-0.dll", "WaitForSingleObjectEx", reinterpret_cast<void*>(&wait_single_ex)},
    {"api-ms-win-core-synch-l1-1-0.dll", "SetEvent", reinterpret_cast<void*>(&set_event)},
    {"api-ms-win-core-synch-l1-1-0.dll", "ReleaseSemaphore", reinterpret_cast<void*>(&release_semaphore)},
    {"api-ms-win-core-synch-l1-2-1.dll", "WaitForMultipleObjects", reinterpret_cast<void*>(&wait_multiple)},
    {"api-ms-win-core-synch-l1-2-0.dll", "Sleep", reinterpret_cast<void*>(&sleep_shim)},
    {"api-ms-win-core-synch-l1-1-0.dll", "EnterCriticalSection", reinterpret_cast<void*>(&enter_critical_section)},
    {"api-ms-win-core-synch-l1-1-0.dll", "AcquireSRWLockExclusive", reinterpret_cast<void*>(&acquire_srw_exclusive)},
    {"msvcp140.dll", "_Mtx_lock", reinterpret_cast<void*>(&mtx_lock)},
);
