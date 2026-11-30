#pragma once

// What a new resource or heap reads before anything writes it, by where its memory comes from: today's rules in one
// place, including the ones D3D12 would decide otherwise (a placed buffer always zeroed, a heap never).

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
    reserved_image,
    descriptor_heap,
    lazy_arena_chunk,
};

// D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
inline constexpr std::uint32_t kHeapNotZeroed = 0x1000;

// `shared_target_zero`: BOOTYTRAP_SHARED_TARGET_ZERO, read for Origin::shared_target only
constexpr Initial initial_contents(Origin origin, std::uint32_t heap_flags, bool shared_target_zero) {
    const bool not_zeroed = (heap_flags & kHeapNotZeroed) != 0;
    switch (origin) {
    case Origin::xmem_section:
    case Origin::xmem_slab_page:
    case Origin::committed_arena_buffer:  // CREATE_NOT_ZEROED ignored
    case Origin::committed_host_buffer:   // CREATE_NOT_ZEROED ignored
    case Origin::placed_buffer:           // even over an aliased resource's bytes
    case Origin::descriptor_heap: return Initial::zero;
    case Origin::committed_device_buffer:
    case Origin::texture: return not_zeroed ? Initial::driver_undefined : Initial::zero;
    case Origin::shared_target:
        return not_zeroed ? Initial::driver_undefined : shared_target_zero ? Initial::zero : Initial::title_bytes;
    case Origin::heap:  // whatever flags: the arena range is not cleared, a released one reused as it is
    case Origin::reserved_image: return Initial::keep_aliased;
    case Origin::lazy_arena_chunk: return Initial::driver_undefined;
    }
    return Initial::zero;
}

}  // namespace rt::memory
