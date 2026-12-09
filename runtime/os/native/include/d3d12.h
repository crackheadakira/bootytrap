#pragma once
// DirectX-Headers' d3d12.h, then its IIDs: off Windows, __uuidof(ID3D12...) is a template specialisation that
// dxguids.h defines for the headers already included, so every file that names a D3D12 interface gets both.
// The patched copy (tools/patch_d3d12_struct_returns.py) declares struct-returning methods in MSVC's convention when
// this is set, as the MSVC-compiled title calls them; code implementing them tests it too (d3d12_com_object.h).
#define RT_EXPLICIT_STRUCT_RETURNS 1
#include_next <d3d12.h>
#include <dxguids.h>

// d3dcommon.h's ID3D10Blob (ID3DBlob, what D3D12SerializeRootSignature returns), which dxguids.h leaves out
__CRT_UUID_DECL(ID3D10Blob, 0x8ba5fb08, 0x5195, 0x40e2, 0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02)
