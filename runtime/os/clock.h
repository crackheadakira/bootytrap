#pragma once
// The clocks the runtime reads. Callers use these instead of the Win32 timer calls, so the same code builds for Linux.

#include <chrono>
#include <cstdint>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#else
#include <cerrno>
#include <sched.h>
#include <time.h>
#endif

namespace rt::os {

// Milliseconds on a monotonic clock, for intervals and deadlines (the role GetTickCount64 had).
inline std::uint64_t tick_ms() {
    using namespace std::chrono;
    return std::uint64_t(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
}

// The title's performance counter: what its QueryPerformanceCounter returns, so values can be compared with the
// title's own (D3D12 timestamps, PresentX statistics, GameInput readings). Wine and larp-win32-linux both serve it
// as CLOCK_MONOTONIC in 100 ns ticks.
inline std::int64_t qpc() {
#if defined(_WIN32)
    LARGE_INTEGER v;
    QueryPerformanceCounter(&v);
    return v.QuadPart;
#else
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return std::int64_t(t.tv_sec) * 10'000'000 + t.tv_nsec / 100;
#endif
}

inline std::int64_t qpc_frequency() {
#if defined(_WIN32)
    static const std::int64_t f = [] {
        LARGE_INTEGER v;
        QueryPerformanceFrequency(&v);
        return v.QuadPart;
    }();
    return f;
#else
    return 10'000'000;
#endif
}

inline double qpc_seconds(std::int64_t ticks) { return double(ticks) / double(qpc_frequency()); }

// 0 gives up the rest of the time slice, as Sleep(0) did.
inline void sleep_ms(std::uint64_t ms) {
    if (ms == 0) {
#if defined(_WIN32)
        Sleep(0);
#else
        sched_yield();
#endif
        return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

// A short sleep that keeps its length (a poll interval of a few ms): on Windows a high-resolution waitable timer per
// thread, since Sleep rounds to the timer tick; natively clock_nanosleep, which already does.
inline void sleep_us(std::uint64_t us) {
#if defined(_WIN32)
    thread_local HANDLE timer = [] {
        HANDLE t = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        return t ? t : CreateWaitableTimerW(nullptr, FALSE, nullptr);
    }();
    LARGE_INTEGER due;
    due.QuadPart = -static_cast<LONGLONG>(us * 10);  // 100 ns units, relative
    if (timer && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer, INFINITE);
    else Sleep(DWORD(us / 1000 ? us / 1000 : 1));
#else
    timespec t{time_t(us / 1'000'000), long(us % 1'000'000) * 1000};
    while (clock_nanosleep(CLOCK_MONOTONIC, 0, &t, &t) == EINTR) {}
#endif
}

[[noreturn]] inline void sleep_forever() {
    for (;;) std::this_thread::sleep_for(std::chrono::hours(24));
}

}  // namespace rt::os
