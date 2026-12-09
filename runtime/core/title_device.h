#pragma once
// The Vulkan device's start-up steps around the title's entry point, shared by both mains (main.cpp under Wine,
// main_native.cpp natively).

namespace rt::title_device {

// Xbox titles may hook XMemAlloc through an exported table, __XMemAllocationHooks__ ({alloc, free, ...}; the retail
// executable exports it at RVA 0x6844380). The console's D3D12 takes a shader-visible descriptor heap's memory from
// XMemAlloc, and the title uses its hook to place the heap at an address of its own (registered per thread right
// before CreateDescriptorHeap, matched by allocator id 0x80 in attribute bits 16..23, object type 4 in bits 0..13 and
// the size), then checks that GetCPUDescriptorHandleForHeapStart returns that address. ASSUMPTION: the remaining
// attribute bits the console's D3D12 sets are unknown and passed as 0; the hook reads only these.
// `hooks` is the export's address (null: the title has none), `module` its executable's name for the log.
void place_heaps_through(void* const* hooks, const char* module);

// XMem (memory/xmem.cpp) to its readers: the mapped-range and written queries, DirectStorage's page I/O and written
// ranges, and the D3D12 layer's GPU page source (the window binds title pages as XMem maps them). First thing in main.
void connect_title_memory();

// The title commits GPU-visible memory before it creates its device: the Vulkan device it will get is made now, so
// title memory can live in GPU memory slabs from the first allocation (docs/sparse_gpu_va.md).
void make_before_entry();

}  // namespace rt::title_device
