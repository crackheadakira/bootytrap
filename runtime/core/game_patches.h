// Small fixed patches to game_scarlett_master.exe 1.0.2.1, each applied only when its bytes match
#pragma once

#include "os/win32_types.h"

#include <cstdint>
#include <cstring>

#include "os/vm.h"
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
    const std::uint8_t jmp = 0xEB;
    if (!rt::os::vm::patch_code(at, &jmp, 1)) return;
    BT_INFO("patch", "back-buffer budget check relaxed: output resolutions below 3840x2160 no longer trap\n");
}

// The back buffers' budget itself (FUN_14247ad10: mov eax, 82 MiB; mov ecx, 64 MiB; one is picked) is a bump
// allocator (0x1456a2a60) that traps when a buffer does not fit. 64 MiB holds two 3840x2160 buffers and no more: with
// the title's UI plane on (core/title_settings.h) its two 2160-line buffers come out of it too, before the picture's
// (2560x1440: 66.8 + 29.5 MB; 3440x1440 with a 5160x2160 plane: 129 MB). Both become 160 MiB.
constexpr uint32_t kBackBufferBudgetRva = 0x247ad45;
constexpr uint8_t kBackBufferBudget[] = {0xB8, 0x00, 0x00, 0x20, 0x05, 0xB9, 0x00, 0x00, 0x00, 0x04};
constexpr uint8_t kBackBufferBudgetLarger[] = {0xB8, 0x00, 0x00, 0x00, 0x0A, 0xB9, 0x00, 0x00, 0x00, 0x0A};

inline void enlarge_back_buffer_budget(uint8_t* base) {
    uint8_t* at = base + kBackBufferBudgetRva;
    if (std::memcmp(at, kBackBufferBudget, sizeof(kBackBufferBudget))) {
        BT_WARN("patch", "back-buffer budget not enlarged: the bytes differ from 1.0.2.1\n");
        return;
    }
    if (!rt::os::vm::patch_code(at, kBackBufferBudgetLarger, sizeof(kBackBufferBudgetLarger))) return;
    BT_INFO("patch", "back-buffer budget 160 MiB (room for the UI plane's buffers)\n");
}

// Before any image code runs
inline void install(uint8_t* base) {
    relax_back_buffer_budget(base);
    enlarge_back_buffer_budget(base);
}

}  // namespace bootytrap::game_patches
