#include "core/title_device.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "core/log.h"
#include "d3d12/com/d3d12_com.h"
#include "d3d12/xs/d3d12_xs_device.h"
#include "memory/xmem_gpu.h"

namespace rt::title_device {
namespace {

using TitleXMemAlloc = void*(__stdcall*)(SIZE_T, unsigned long long);
TitleXMemAlloc g_title_xmem_alloc = nullptr;

void* place_descriptor_heap(std::size_t bytes) {
    constexpr unsigned long long kD3dHeapAttributes = (0x80ull << 16) | 4;
    void* const p = g_title_xmem_alloc(bytes, kD3dHeapAttributes);
    static int logged = 0;
    if (logged < 8) {
        ++logged;
        BT_INFO("d3d12", "shader-visible descriptor heap of %zu bytes placed by the title's XMemAlloc "
                     "hook at %p\n", bytes, p);
    }
    return p;
}

}  // namespace

void place_heaps_through(void* const* hooks, const char* module) {
    if (!hooks || !hooks[0]) return;
    g_title_xmem_alloc = reinterpret_cast<TitleXMemAlloc>(hooks[0]);
    rt::d3d12::set_descriptor_heap_placement(&place_descriptor_heap);
    rt::d3d12_xs::set_title_xmem_alloc([](std::size_t size, std::uint64_t attributes) -> void* {
        return g_title_xmem_alloc(size, attributes);
    });
    BT_INFO("d3d12", "%s exports __XMemAllocationHooks__; shader-visible descriptor heaps take their "
                 "memory from its XMemAlloc hook\n", module);
}

void make_before_entry() {
    if (FAILED(rt::d3d12::create_vulkan_core(rt::d3d12::QueueTestSettings::apply)))
        std::fprintf(stderr, "warning: the Vulkan device could not be made at startup\n");
    else if (const rt::xmem::TitleSlabs slabs = rt::d3d12::title_slab_api(); slabs.allocate)
        rt::xmem::set_title_slabs(slabs);
}

}  // namespace rt::title_device
