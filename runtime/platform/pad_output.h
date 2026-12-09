// The title's pad output commands, which the Xbox build drops, sent to a DualSense: adaptive-trigger effects and the
// light bar colour (rt::gameinput::set_title_trigger_effect / set_title_lightbar).
//
// The pad class's ApplyOutputCommands (FUN_140c16250, vtable slot 0x1465f1cf0) takes (pad, {command**, u32 count}).
// A command is {vtable, i32 target, payload at +0x10}; its type comes from vtable +8. The Xbox build handles types
// 0 and 10 (rumble) and 2 (stop) on targets 0/1 and ignores the rest. The PS5 build (eboot 0x01685c30) turns those
// into scePadSetTriggerEffect modes on targets 2 (L2) and 3 (R2):
//   1 light bar (u32 0x00BBGGRR), 2 on target 2/3 trigger off, on target 4 light bar reset,
//   3 feedback {position, strength}, 4 weapon {start, end, strength}, 5 vibration {position, amplitude, frequency},
//   7 multi-position feedback {strength[10]}, 8 slope feedback {start, end, start strength, end strength},
//   9 multi-position vibration {frequency, amplitude[10]}
// The SDK parameters become the DualSense's raw effect blocks the way the public trigger-effect generators encode
// them (feedback/multi-position 0x21, weapon 0x25, vibration 0x26, off 0x05).
// The first payloads of each (type, target) are logged; BOOTYTRAP_REPORTS adds a periodic histogram.
// BOOTYTRAP_PAD_TEST forwards made-up commands every frame, to try the DualSense side without the gameplay that
// sends them. The title builds them with explicit targets, e.g. vibration on L2/R2 in FUN_1441c2fb0.
// For game_scarlett_master.exe 1.0.2.1
#pragma once

#include "os/win32_types.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/code_hooks.h"
#include "core/log.h"
#include "core/switches.h"
#include "platform/gameinput.h"
#include "os/clock.h"

namespace bootytrap::pad_output {

constexpr uint32_t kApplyRva = 0xc16250;
constexpr uint32_t kApplySlotRva = 0x65f1cf0;
constexpr uint8_t kApplyPrologue[] = {0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30};
constexpr int kTypes = 16;
constexpr int kTargets = 8;
constexpr int kLoggedPayloads = 3;
constexpr uint64_t kReportMs = 30'000;

struct CommandList {
    void** items;
    uint32_t count;
};

using ApplyFn = void(RT_CALLBACK*)(void* pad, CommandList* list);  // the title's, Win64
using TypeFn = int(RT_CALLBACK*)(void* command);

inline ApplyFn g_apply = nullptr;
inline std::atomic<uint32_t> g_counts[kTypes][kTargets];
inline std::atomic<uint64_t> g_reported_at{0};

// Zones `from`..9 (or the ones with a nonzero level) as the 0x21/0x26 blocks pack them: a 10-bit zone mask and 3 bits
// of level - 1 per zone
inline void pack_zones(uint8_t mode, const uint8_t level[10], uint8_t out[11]) {
    uint16_t active = 0;
    uint32_t levels = 0;
    for (int i = 0; i < 10; ++i)
        if (level[i]) {
            active |= 1 << i;
            levels |= uint32_t((std::min<uint8_t>(level[i], 8) - 1) & 7) << (3 * i);
        }
    std::memset(out, 0, 11);
    if (!active) {
        out[0] = 0x05;
        return;
    }
    out[0] = mode;
    out[1] = active & 0xff;
    out[2] = active >> 8;
    std::memcpy(out + 3, &levels, 4);
}

// The DualSense block for one SDK trigger command, false for a type that is not one
inline bool encode_effect(int type, const uint8_t* p, uint8_t out[11]) {
    uint8_t level[10] = {};
    std::memset(out, 0, 11);
    switch (type) {
        case 2:  // off
            out[0] = 0x05;
            return true;
        case 3:  // feedback: position, strength
            for (int i = std::min<int>(p[0], 9); i < 10; ++i) level[i] = p[1];
            pack_zones(0x21, level, out);
            return true;
        case 4: {  // weapon: start, end, strength
            const int start = std::clamp<int>(p[0], 2, 7), end = std::clamp<int>(p[1], start + 1, 8);
            if (!p[2]) {
                out[0] = 0x05;
                return true;
            }
            const uint16_t zones = uint16_t(1 << start | 1 << end);
            out[0] = 0x25;
            out[1] = zones & 0xff;
            out[2] = zones >> 8;
            out[3] = uint8_t(std::min<uint8_t>(p[2], 8) - 1);
            return true;
        }
        case 5:  // vibration: position, amplitude, frequency
            for (int i = std::min<int>(p[0], 9); i < 10; ++i) level[i] = p[1];
            pack_zones(0x26, level, out);
            out[9] = p[2];
            if (out[0] != 0x26 || !p[2]) std::memset(out, 0, 11), out[0] = 0x05;
            return true;
        case 7:  // multi-position feedback: strength per zone
            std::memcpy(level, p, 10);
            pack_zones(0x21, level, out);
            return true;
        case 8: {  // slope feedback: start, end, start strength, end strength
            const int start = std::min<int>(p[0], 8), end = std::clamp<int>(p[1], start + 1, 9);
            const float slope = float(p[3] - p[2]) / float(end - start);
            for (int i = start; i < 10; ++i)
                level[i] = i <= end ? uint8_t(std::lround(p[2] + slope * (i - start))) : p[3];
            pack_zones(0x21, level, out);
            return true;
        }
        case 9:  // multi-position vibration: frequency, amplitude per zone
            std::memcpy(level, p + 1, 10);
            pack_zones(0x26, level, out);
            out[9] = p[0];
            if (out[0] != 0x26 || !p[0]) std::memset(out, 0, 11), out[0] = 0x05;
            return true;
    }
    return false;
}

inline void note(int type, int target, const uint8_t* payload) {
    if (type < 0 || type >= kTypes || target < 0 || target >= kTargets) {
        BT_WARN_FIRST(8, "pad-output", "command type %d target %d out of range\n", type, target);
        return;
    }
    const uint32_t n = g_counts[type][target].fetch_add(1, std::memory_order_relaxed);
    if (n < kLoggedPayloads) {
        char hex[3 * 16 + 1] = {};
        for (int i = 0; i < 16; ++i) std::snprintf(hex + 3 * i, 4, "%02x ", payload[i]);
        BT_INFO("pad-output", "type %d target %d #%u: %s\n", type, target, n + 1, hex);
    }
}

inline void report() {
    if (!sw::get(sw::REPORTS)) return;
    const uint64_t now = rt::os::tick_ms();
    uint64_t last = g_reported_at.load(std::memory_order_relaxed);
    if (now - last < kReportMs || !g_reported_at.compare_exchange_strong(last, now)) return;
    std::string line;
    for (int t = 0; t < kTypes; ++t)
        for (int g = 0; g < kTargets; ++g)
            if (const uint32_t n = g_counts[t][g].load(std::memory_order_relaxed))
                line += " " + std::to_string(t) + "/" + std::to_string(g) + ":" + std::to_string(n);
    if (!line.empty()) BT_INFO("pad-output", "histogram (type/target:count, periodic):%s\n", line.c_str());
}

inline void forward(int type, int target, const uint8_t* payload) {
    if (type == 1) {
        rt::gameinput::set_title_lightbar(true, payload[0], payload[1], payload[2]);
    } else if (type == 2 && target == 4) {
        rt::gameinput::set_title_lightbar(false, 0, 0, 0);
    } else if (target == 2 || target == 3) {
        uint8_t effect[11];
        if (encode_effect(type, payload, effect)) rt::gameinput::set_title_trigger_effect(target - 2, effect);
    }
}

struct TestCommand {
    int type, target;
    uint8_t payload[16];
};

// BOOTYTRAP_PAD_TEST=<type>,<target>,<byte>,...[;...]: commands forwarded every frame as if the title sent them
inline const std::vector<TestCommand>& test_commands() {
    static const std::vector<TestCommand> list = [] {
        std::vector<TestCommand> out;
        const std::string& all = sw::get(sw::PAD_TEST);
        for (size_t start = 0; start < all.size();) {
            size_t end = all.find(';', start);
            if (end == std::string::npos) end = all.size();
            TestCommand c{-1, -1, {}};
            int field = 0;
            for (const char* p = all.c_str() + start; p < all.c_str() + end; ++field) {
                char* next = nullptr;
                const long v = std::strtol(p, &next, 0);
                if (next == p) break;
                if (field == 0) c.type = int(v);
                else if (field == 1) c.target = int(v);
                else if (field - 2 < 16) c.payload[field - 2] = uint8_t(v);
                p = *next == ',' ? next + 1 : next;
            }
            if (c.type >= 0 && c.target >= 0) {
                out.push_back(c);
                BT_INFO("pad-output", "test command: type %d target %d, %d payload byte(s)\n", c.type, c.target,
                        std::max(field - 2, 0));
            } else {
                BT_WARN("pad-output", "BOOTYTRAP_PAD_TEST item '%s' is not <type>,<target>,<byte>,...\n",
                        all.substr(start, end - start).c_str());
            }
            start = end + 1;
        }
        return out;
    }();
    return list;
}

// A test command: type 0 on target 0/1 is a rumble level (byte 0..255) for that motor, the rest go as the title's
inline void forward_test(const TestCommand& c) {
    if (c.type == 0 && (c.target == 0 || c.target == 1)) rt::gameinput::set_title_rumble(c.target, c.payload[0] / 255.0f);
    else forward(c.type, c.target, c.payload);
}

inline void RT_CALLBACK apply(void* pad, CommandList* list) {  // the title calls it
    g_apply(pad, list);
    if (list)
        for (uint32_t i = 0; i < list->count; ++i) {
            auto* command = static_cast<uint8_t*>(list->items[i]);
            if (!command) continue;
            const int type = (*reinterpret_cast<TypeFn const*>(*reinterpret_cast<uint8_t**>(command) + 8))(command);
            int target;
            std::memcpy(&target, command + 8, 4);
            note(type, target, command + 0x10);
            forward(type, target, command + 0x10);
        }
    for (const TestCommand& c : test_commands()) forward_test(c);
    report();
}

// Before any image code runs
inline void install(uint8_t* base) {
    uint8_t* fn = base + kApplyRva;
    if (std::memcmp(fn, kApplyPrologue, sizeof(kApplyPrologue))) {
        BT_WARN("pad-output", "not installed: ApplyOutputCommands differs from 1.0.2.1\n");
        return;
    }
    g_apply = reinterpret_cast<ApplyFn>(fn);
    const bool slot = hooks::patch_slot(base, kApplySlotRva, fn, reinterpret_cast<const void*>(&apply));
    BT_INFO("pad-output", "ApplyOutputCommands %s\n", slot ? "hooked" : "not hooked: the vtable slot differs");
    // The title sends pad output only from the first load on; the shim keeps these and applies them from the start
    for (const TestCommand& c : test_commands()) forward_test(c);
}

}  // namespace bootytrap::pad_output
