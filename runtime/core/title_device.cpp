#include "core/title_device.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "core/log.h"
#include "d3d12/com/d3d12_com.h"
#include "d3d12/xs/d3d12_xs_device.h"
#include "memory/readable.h"
#include "memory/xmem_gpu.h"

namespace rt::xmem {
int range_mapped(std::uint64_t va, std::uint64_t size);
bool title_written(std::uint64_t va, std::uint64_t size);
bool pages_io(const ULONG_PTR* pages, std::size_t offset, void* data, std::size_t size, bool write);
void note_va_written(std::uint64_t va, std::size_t size);
bool va_write(std::uint64_t va, const void* data, std::size_t size);
}  // namespace rt::xmem
namespace rt::dstorage {
using PagesIo = bool (*)(const ULONG_PTR* pages, std::size_t offset, void* data, std::size_t size, bool write);
void set_pages_io(PagesIo io);
using VaWritten = void (*)(std::uint64_t va, std::size_t size);
void set_va_written(VaWritten written);
using VaWrite = bool (*)(std::uint64_t va, const void* data, std::size_t size);
void set_va_write(VaWrite write);
using GpuViewMapped = bool (*)(std::uint64_t va, std::size_t size);
void set_gpu_view_mapped(GpuViewMapped mapped);
using GpuViewDiffers = std::uint64_t (*)(std::uint64_t va, std::size_t size);
void set_gpu_view_differs(GpuViewDiffers differs);
}  // namespace rt::dstorage
namespace rt::d3d12_xs::xsd {
bool gpu_view_mapped(std::uint64_t va, std::size_t size);
std::uint64_t gpu_view_backing_differs(std::uint64_t va, std::size_t size);
}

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

void connect_title_memory() {
    rt::memory::set_mapped_query(&rt::xmem::range_mapped);
    rt::d3d12::set_written_query(&rt::xmem::title_written);
    rt::dstorage::set_pages_io(&rt::xmem::pages_io);
    rt::dstorage::set_va_written(&rt::xmem::note_va_written);
    rt::dstorage::set_va_write(&rt::xmem::va_write);
    rt::dstorage::set_gpu_view_mapped(&rt::d3d12_xs::xsd::gpu_view_mapped);
    rt::dstorage::set_gpu_view_differs(&rt::d3d12_xs::xsd::gpu_view_backing_differs);
    rt::d3d12_xs::set_gpu_pages({&rt::xmem::take_gpu_events, &rt::xmem::section_view, &rt::xmem::backing,
                                 &rt::xmem::take_gpu_written, &rt::xmem::slab_backed, &rt::xmem::pool_gpu_map,
                                 &rt::xmem::pool_gpu_unmap, &rt::xmem::move_slab_run_to_gtt});
}

void make_before_entry() {
    rt::d3d12::reserve_layer_range_before_title();
    if (FAILED(rt::d3d12::create_vulkan_core(rt::d3d12::QueueTestSettings::apply)))
        std::fprintf(stderr, "warning: the Vulkan device could not be made at startup\n");
    else if (const rt::xmem::TitleSlabs slabs = rt::d3d12::title_slab_api(); slabs.allocate)
        rt::xmem::set_title_slabs(slabs);
}

}  // namespace rt::title_device
