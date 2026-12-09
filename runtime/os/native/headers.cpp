// Native build check: the Windows types, D3D12 and DXGI declarations compile together, with the sizes and calling
// convention the title expects. Nothing here runs.
#include "os/win32_types.h"

#include <d3d12.h>
#include <dxgi1_6.h>

static_assert(sizeof(WCHAR) == 2, "the title's wide strings are UTF-16");
static_assert(sizeof(LONG) == 4 && sizeof(ULONG) == 4 && sizeof(DWORD) == 4, "LLP64 widths, as on Windows");
static_assert(sizeof(GUID) == 16);
static_assert(sizeof(D3D12_RESOURCE_DESC) == 56, "D3D12 struct layout as the Windows SDK's");
static_assert(sizeof(DXGI_ADAPTER_DESC1) == 312, "DXGI struct layout as the Windows SDK's");

#include "os/fault.h"
#include "os/vm.h"

// Not called: makes the compiler check the os/ backends against their native provider (os/native/larp.h).
// The storage of the one interface ID that is a variable (unknwnbase.h's DEFINE_GUID, which a Windows build gets
// from uuid.lib); the D3D12/DXGI IIDs are __uuidof constants (os/native/include/d3d12.h).
extern "C" const IID IID_IUnknown = {0x00000000, 0x0000, 0x0000, {0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46}};

extern "C" bool bt_native_os_check() {
    namespace vm = rt::os::vm;
    void* p = vm::allocate(nullptr, vm::page_size(), vm::kReadWrite);
    vm::Protect old;
    bool ok = p && vm::protect(p, vm::granularity(), vm::kRead, &old) && vm::query(p).has_value();
    void* pages[4];
    std::size_t count = 4;
    ok = ok && vm::written_pages(p, 4096, false, pages, count) && vm::memory_status().total_physical;
    const vm::Section s = vm::create_section(1 << 16);
    void* view = vm::map_view(s, 0, 0);
    ok = ok && vm::unmap_view(view) && vm::has_placeholders() && vm::reserve_placeholder(nullptr, 1 << 16);
    ok = ok && vm::win32::virtual_alloc_aligned(1 << 21, 1 << 21, MEM_RESERVE, PAGE_READWRITE);
    vm::patch_code(p, pages, 8);
    ok = ok && rt::os::fault::copy(pages, p, 8) && rt::os::fault::add_handler(nullptr);
    CONTEXT c{};
    ok = ok && rt::os::unwind::step(c) && rt::os::unwind::capture(0, pages, 4) > 0;
    vm::release(p);
    return ok;
}
