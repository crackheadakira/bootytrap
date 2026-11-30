#pragma once

// What a new resource or heap reads before anything writes it, by where its memory comes from: the D3D12 rules in
// one place (a heap zeroed unless CREATE_NOT_ZEROED, a placed resource keeps what the heap held), and with
// BOOTYTRAP_ZERO_RULES=legacy the layer's earlier ones (a placed buffer always zeroed, a heap never).

#include <cstdint>

namespace rt::memory {

enum class Initial : std::uint8_t {
    zero,
    title_bytes,       // the title's bytes at the same memory
    keep_aliased,      // whatever the memory held before (another resource, a released range)
    driver_undefined,  // memory the driver handed out, never cleared
};

enum class Origin : std::uint8_t {
    xmem_section,           // a fresh XMem section: zero from the OS
    xmem_slab_page,         // a fresh slab run, a reused page, slab_virtual_alloc: cleared by XMem
    committed_arena_buffer,
    committed_host_buffer,
    committed_device_buffer,
    heap,
    placed_buffer,
    texture,                // placed or committed
    shared_target,          // a texture on title slab pages (bind_shared_target)
    shared_target_tail,     // its own memory past the title's pages
    reserved_image,
    descriptor_heap,
    lazy_arena_chunk,
};

enum class Rules : std::uint8_t { d3d12, legacy };

// D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
inline constexpr std::uint32_t kHeapNotZeroed = 0x1000;

// `shared_target_zero`: BOOTYTRAP_SHARED_TARGET_ZERO, read for Origin::shared_target only
constexpr Initial initial_contents(Origin origin, std::uint32_t heap_flags, bool shared_target_zero, Rules rules) {
    const bool not_zeroed = (heap_flags & kHeapNotZeroed) != 0;
    const bool legacy = rules == Rules::legacy;
    switch (origin) {
    case Origin::xmem_section:
    case Origin::xmem_slab_page:
    case Origin::descriptor_heap: return Initial::zero;
    case Origin::committed_arena_buffer:  // legacy: CREATE_NOT_ZEROED ignored
        return not_zeroed && !legacy ? Initial::keep_aliased : Initial::zero;
    case Origin::committed_host_buffer:
        return not_zeroed && !legacy ? Initial::driver_undefined : Initial::zero;
    case Origin::committed_device_buffer:
    case Origin::texture: return not_zeroed ? Initial::driver_undefined : Initial::zero;
    case Origin::shared_target:
        return not_zeroed ? Initial::driver_undefined : shared_target_zero ? Initial::zero : Initial::title_bytes;
    case Origin::shared_target_tail:
        return legacy || not_zeroed ? Initial::driver_undefined : Initial::zero;
    case Origin::heap:  // legacy: the arena range is not cleared, a released one reused as it is
        return legacy || not_zeroed ? Initial::keep_aliased : Initial::zero;
    case Origin::placed_buffer:  // the heap was zeroed at creation; legacy: zeroed even over an aliased resource
        return legacy ? Initial::zero : Initial::keep_aliased;
    case Origin::reserved_image: return Initial::keep_aliased;
    case Origin::lazy_arena_chunk: return legacy ? Initial::driver_undefined : Initial::zero;
    }
    return Initial::zero;
}

}  // namespace rt::memory
