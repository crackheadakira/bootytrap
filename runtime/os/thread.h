#pragma once
// The runtime's own helper threads (watchers, reporters, samplers). Threads that run title code are made by the
// loader and process code, not here.

#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <thread>
#include <utility>

namespace rt::os {

// Runs fn on a detached thread; false when no thread could be made.
inline bool start_thread(std::function<void()> fn) {
    try {
        std::thread(std::move(fn)).detach();
        return true;
    } catch (...) {
        return false;
    }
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
