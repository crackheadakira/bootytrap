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
// Off, the shims only forward.

#include <windows.h>

#include <intrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "core/log.h"
#include "core/shims.h"
#include "core/switches.h"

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
    }
}

void start_reporter() {
    static std::once_flag once;
    std::call_once(once, [] { std::thread(report_loop).detach(); });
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
    s.thread = GetCurrentThreadId();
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
    if (!census_on()) return WaitForSingleObject(handle, ms);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    const std::int64_t t0 = now_ns();
    const DWORD r = WaitForSingleObject(handle, ms);
    note_wait(site, &handle, 1, r, now_ns() - t0);
    return r;
}

DWORD WINAPI wait_single_ex(HANDLE handle, DWORD ms, BOOL alertable) {
    if (!census_on()) return WaitForSingleObjectEx(handle, ms, alertable);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    const std::int64_t t0 = now_ns();
    const DWORD r = WaitForSingleObjectEx(handle, ms, alertable);
    note_wait(site, &handle, 1, r, now_ns() - t0);
    return r;
}

DWORD WINAPI wait_multiple(DWORD count, const HANDLE* handles, BOOL all, DWORD ms) {
    if (!census_on()) return WaitForMultipleObjects(count, handles, all, ms);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    const std::int64_t t0 = now_ns();
    const DWORD r = WaitForMultipleObjects(count, handles, all, ms);
    note_wait(site, handles, count, r, now_ns() - t0);
    return r;
}

VOID WINAPI sleep(DWORD ms) {
    if (!census_on()) return Sleep(ms);
    const auto site = reinterpret_cast<std::uintptr_t>(_ReturnAddress());
    const std::int64_t t0 = now_ns();
    Sleep(ms);
    note_wait(site, nullptr, 0, WAIT_TIMEOUT, now_ns() - t0);
}

BOOL WINAPI set_event(HANDLE handle) {
    if (census_on()) note_signal(handle, reinterpret_cast<std::uintptr_t>(_ReturnAddress()));
    return SetEvent(handle);
}

BOOL WINAPI release_semaphore(HANDLE handle, LONG count, LPLONG previous) {
    if (census_on()) note_signal(handle, reinterpret_cast<std::uintptr_t>(_ReturnAddress()));
    return ReleaseSemaphore(handle, count, previous);
}

}  // namespace

SHIM_TABLE(wait_census,
    {"api-ms-win-core-synch-l1-1-0.dll", "WaitForSingleObject", reinterpret_cast<void*>(&wait_single)},
    {"api-ms-win-core-synch-l1-1-0.dll", "WaitForSingleObjectEx", reinterpret_cast<void*>(&wait_single_ex)},
    {"api-ms-win-core-synch-l1-1-0.dll", "SetEvent", reinterpret_cast<void*>(&set_event)},
    {"api-ms-win-core-synch-l1-1-0.dll", "ReleaseSemaphore", reinterpret_cast<void*>(&release_semaphore)},
    {"api-ms-win-core-synch-l1-2-1.dll", "WaitForMultipleObjects", reinterpret_cast<void*>(&wait_multiple)},
    {"api-ms-win-core-synch-l1-2-0.dll", "Sleep", reinterpret_cast<void*>(&sleep)},
);
