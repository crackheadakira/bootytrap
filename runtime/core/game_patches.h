// Small fixed patches to game_scarlett_master.exe 1.0.2.1, each applied only when its bytes match
#pragma once

#include <windows.h>

#include <cstdint>
#include <cstring>

#include "core/log.h"

namespace bootytrap::game_patches {

// FUN_14247ad10 creates the back buffers from a fixed budget (64 MiB, sized for 3840x2160) and traps unless less than
// 2 MiB of it is left over. Any smaller output resolution leaves more, so its `jbe` over the int3 becomes a `jmp`
constexpr uint32_t kBackBufferBudgetCheckRva = 0x247af2b;
constexpr uint8_t kBackBufferBudgetCheck[] = {0x76, 0x01, 0xCC};

inline void relax_back_buffer_budget(uint8_t* base) {
    uint8_t* at = base + kBackBufferBudgetCheckRva;
    if (std::memcmp(at, kBackBufferBudgetCheck, sizeof(kBackBufferBudgetCheck))) {
        BT_WARN("patch", "back-buffer budget check not patched: the bytes differ from 1.0.2.1\n");
        return;
    }
    DWORD old = 0;
    if (!VirtualProtect(at, 1, PAGE_EXECUTE_READWRITE, &old)) return;
    at[0] = 0xEB;
    DWORD ignored = 0;
    VirtualProtect(at, 1, old, &ignored);
    FlushInstructionCache(GetCurrentProcess(), at, 1);
    BT_INFO("patch", "back-buffer budget check relaxed: output resolutions below 3840x2160 no longer trap\n");
}

// Before any image code runs
inline void install(uint8_t* base) { relax_back_buffer_budget(base); }

}  // namespace bootytrap::game_patches
