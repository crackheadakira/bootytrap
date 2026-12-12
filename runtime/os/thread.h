#pragma once
// The runtime's own helper threads (watchers, reporters, samplers), and start_title_thread for the few runtime threads
// that call into the title (callbacks it registered). The title's own threads are made by the loader and process code.

#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <thread>
#include <utility>

#if !defined(_WIN32)
#include <pthread.h>
extern "C" void bt_host_thread_teb();  // runtime/host: larp's TEB for the calling thread (gs, static TLS)
#endif

namespace rt::os {

// Names the calling thread (15 characters at most natively; nothing on Windows). Every runtime thread takes a "bt-"
// name: one left unnamed keeps its creator's, and under larp that is the title's "title-main", which the performance
// overlay counts as the title's own work.
inline void name_this_thread(const char* name) {
#if defined(_WIN32)
    (void)name;
#else
    pthread_setname_np(pthread_self(), name);
#endif
}

// `fn` run on a thread that first names itself: for std::thread(named("bt-x", f), args...)
template <class F>
auto named(const char* name, F fn) {
    return [name, fn = std::move(fn)](auto&&... args) mutable {
        name_this_thread(name);
        return fn(std::forward<decltype(args)>(args)...);
    };
}

// Runs fn on a detached thread; false when no thread could be made.
inline bool start_thread(std::function<void()> fn) {
    try {
        std::thread(std::move(fn)).detach();
        return true;
    } catch (...) {
        return false;
    }
}

// Runs fn on a detached thread that may call title code: natively it first gets larp's TEB, which title code reads
// through gs (on Windows every thread already has one). False when no thread could be made.
inline bool start_title_thread(std::function<void()> fn) {
#if defined(_WIN32)
    return start_thread(std::move(fn));
#else
    return start_thread([fn = std::move(fn)] {
        bt_host_thread_teb();
        fn();
    });
#endif
}

enum class Waited { done, timed_out, not_started };

// Runs fn on its own thread and waits up to `ms` for it. On a timeout the thread keeps running.
inline Waited run_with_timeout(std::function<void()> fn, std::uint64_t ms) {
    auto finished = std::make_shared<std::promise<void>>();
    std::future<void> done = finished->get_future();
    if (!start_thread([fn = std::move(fn), finished] {
            fn();
            finished->set_value();
        }))
        return Waited::not_started;
    return done.wait_for(std::chrono::milliseconds(ms)) == std::future_status::ready ? Waited::done
                                                                                     : Waited::timed_out;
}

}  // namespace rt::os
