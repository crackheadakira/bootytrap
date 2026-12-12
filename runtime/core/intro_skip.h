// The movies the title opens, and BOOTYTRAP_INTRO_SKIP: one movie of the start-screen flow (the Rockstar stinger
// after the A press) left out.
//
// game_scarlett_master 1.0.2.1. A movie of a flow is a task (two vtables, 0x1461b42b0 and 0x1461bd3c0, both with
// MovieTask_update 0x142348ed0 at slot 7): +0x30 its owner node, +0x60 its movie key, +0x78.. its flags. When its
// movie ends, the update posts a message (vtable 0x1461bb4a0) to the owner (0x1423490aa: FUN_14530dc70 owner ->
// node, FUN_1405910f0 builds the message, FUN_140591110 sends it), and the flow moves on (the stinger's: the loading
// screen).
//
// INTRO_SKIP=0x<key>: the task with that movie key posts that message on its first update, never asking for its
// movie, so the flow goes straight on. INTRO_SKIP=<name part>: the title's own developer skip (-skipToIIS:
// g_skipToIIS 0x1474fc238, read by MovieTask_update) while that movie is the one last opened, which ends it at its
// last frame once it has started. The log names each movie as movie_open (0x14199ef20, descriptor: name at +0,
// device at +0x100) opens it, with the key of the task updating when it did.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/switches.h"
#include "os/fault.h"
#include "os/vm.h"

namespace bootytrap::intro_skip {

inline constexpr std::uint32_t kMovieOpenRva = 0x199ef20;
inline constexpr std::uint32_t kSkipFlagRva = 0x74fc238;
inline constexpr std::uint32_t kPrefixOffset = 0x100;
inline constexpr std::uint32_t kTaskVtableRvas[] = {0x61b42b0, 0x61bd3c0};
inline constexpr std::uint32_t kUpdateSlot = 7;
inline constexpr std::uint32_t kUpdateRva = 0x2348ed0;
inline constexpr std::uint32_t kOwnerNodeRva = 0x530dc70, kMessageInitRva = 0x5910f0, kMessageSendRva = 0x591110;
inline constexpr std::uint32_t kDoneMessageVtableRva = 0x61bb4a0;

inline std::uint8_t* g_base = nullptr;
inline std::uint32_t g_skip_key = 0;  // INTRO_SKIP=0x<key>
inline thread_local std::uintptr_t g_updating = 0;  // the task in MovieTask_update on this thread

using UpdateFn = void(RT_CALLBACK*)(std::uintptr_t task);
using NodeFn = std::uintptr_t(RT_CALLBACK*)(std::uintptr_t owner);
using MessageFn = void(RT_CALLBACK*)(void* a, void* b);

inline std::uint32_t task_key(std::uintptr_t task) {
    std::uint32_t key = 0;
    return rt::os::fault::copy(&key, reinterpret_cast<const void*>(task + 0x60), sizeof(key)) ? key : 0;
}

// The movie-ended message MovieTask_update posts to the task's owner (0x1423490aa)
inline void post_done(std::uintptr_t task) {
    std::uintptr_t owner = 0;
    std::memcpy(&owner, reinterpret_cast<const void*>(task + 0x30), sizeof(owner));
    const auto node = reinterpret_cast<NodeFn>(g_base + kOwnerNodeRva)(owner);
    alignas(16) void* message[4] = {};
    reinterpret_cast<MessageFn>(g_base + kMessageInitRva)(message, reinterpret_cast<void*>(node));
    message[0] = g_base + kDoneMessageVtableRva;
    reinterpret_cast<MessageFn>(g_base + kMessageSendRva)(reinterpret_cast<void*>(node), message);
}

inline void RT_CALLBACK on_update(std::uintptr_t task) {
    const std::uint32_t key = task_key(task);
    static std::atomic<std::uintptr_t> last_logged{0};
    if (last_logged.exchange(task) != task) {
        std::uint8_t flags[8] = {};
        rt::os::fault::copy(flags, reinterpret_cast<const void*>(task + 0x78), sizeof(flags));
        BT_INFO_FIRST(64, "movie", "movie task %p updates: key 0x%08x, flags %02x %02x %02x %02x %02x %02x%s\n",
                      reinterpret_cast<void*>(task), key, flags[0], flags[1], flags[2], flags[4], flags[5], flags[6],
                      g_skip_key && key == g_skip_key ? ": skipped (INTRO_SKIP), its flow moves on" : "");
    }
    if (g_skip_key && key == g_skip_key) {
        post_done(task);
        return;
    }
    const std::uintptr_t was = g_updating;
    g_updating = task;
    reinterpret_cast<UpdateFn>(g_base + kUpdateRva)(task);
    g_updating = was;
}

inline void RT_CALLBACK on_movie_open(std::uint64_t, std::uint64_t descriptor) {
    char name[256] = {}, prefix[64] = {};
    if (!descriptor || !rt::os::fault::copy(name, reinterpret_cast<const void*>(descriptor), sizeof(name) - 1) ||
        !rt::os::fault::copy(prefix, reinterpret_cast<const void*>(descriptor + kPrefixOffset), sizeof(prefix) - 1))
        return;
    name[sizeof(name) - 1] = 0, prefix[sizeof(prefix) - 1] = 0;
    static const std::string wanted = bootytrap::sw::get(bootytrap::sw::INTRO_SKIP);
    const bool by_name = !wanted.empty() && !g_skip_key && std::strstr(name, wanted.c_str());
    if (g_base && !g_skip_key) g_base[kSkipFlagRva] = by_name ? 1 : 0;
    BT_INFO_FIRST(64, "movie", "the title opens movie \"%s%s\" (task %p, key 0x%08x)%s\n",
                  std::strchr(name, ':') ? "" : prefix, name, reinterpret_cast<void*>(g_updating),
                  g_updating ? task_key(g_updating) : 0u, by_name ? ": skipped to its end (INTRO_SKIP)" : "");
}

// Before any image code runs
inline void install(std::uint8_t* base) {
    g_base = base;
    const std::string wanted = bootytrap::sw::get(bootytrap::sw::INTRO_SKIP);
    if (wanted.rfind("0x", 0) == 0) g_skip_key = std::uint32_t(std::strtoul(wanted.c_str() + 2, nullptr, 16));
    const auto r = bootytrap::hooks::hook_image_observe(base, kMovieOpenRva, &on_movie_open);
    if (!r.ok) BT_WARN("movie", "movie_open at RVA 0x%X not observed: %s\n", kMovieOpenRva, r.error);
    const void* update = reinterpret_cast<const void*>(&on_update);
    unsigned slots = 0;
    for (const std::uint32_t vtable : kTaskVtableRvas) {
        auto* slot = reinterpret_cast<std::uintptr_t*>(base + vtable) + kUpdateSlot;
        if (*slot != reinterpret_cast<std::uintptr_t>(base + kUpdateRva)) {
            BT_WARN("movie", "movie task vtable at RVA 0x%X: slot %u is not MovieTask_update, left as is\n", vtable,
                    kUpdateSlot);
            continue;
        }
        if (rt::os::vm::patch_code(slot, &update, sizeof(update))) ++slots;
    }
    BT_INFO("movie", "movie_open observed (%zu direct calls), movie task updates hooked in %u vtables%s\n",
            r.redirected, slots, g_skip_key ? " (INTRO_SKIP by task key)" : "");
}

}  // namespace bootytrap::intro_skip
