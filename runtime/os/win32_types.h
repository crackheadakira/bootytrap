#pragma once
// The Windows types, COM basics and D3D12/DXGI declarations the runtime is written against. On Windows they are the
// SDK's; natively they come from DirectX-Headers (D3D12) and Wine's DXGI IDL (generated with widl at build time),
// over os/native/include's stubs, which keep every call the title makes into the runtime on the Win64 ABI
// (STDMETHODCALLTYPE, WINAPI, __stdcall are ms_abi) and WCHAR at 2 bytes. CALLBACK and NTAPI follow them.

#if defined(_WIN32)
#include <windows.h>
#else
#include <unknwn.h>
#ifndef CALLBACK
#define CALLBACK __attribute__((ms_abi))
#endif
#ifndef NTAPI
#define NTAPI __attribute__((ms_abi))
#endif
#endif
