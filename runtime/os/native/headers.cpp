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
