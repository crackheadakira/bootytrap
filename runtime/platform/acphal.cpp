// C ABI implemented by the Foxhound-derived audio runtime.
#include "os/win32_types.h"

#include "core/shims.h"

extern "C" {
HRESULT WINAPI bt_audio_AcpHalAllocateShapeContexts(void*);
HRESULT WINAPI bt_audio_AcpHalCreate(void**);
HRESULT WINAPI bt_audio_AcpHalReleaseShapeContexts();
HRESULT WINAPI bt_audio_ApuAlloc(void**, uint32_t*, uint32_t, uint32_t, uint32_t);
HRESULT WINAPI bt_audio_ApuCreateHeap(uint32_t, uint32_t);
void WINAPI bt_audio_ApuFree(void*);
bool WINAPI bt_audio_ApuIsVirtualAddressValid(const void*, uint32_t);
void* WINAPI bt_audio_ApuMapApuAddress(uint32_t);
uint32_t WINAPI bt_audio_ApuMapVirtualAddress(const void*);
}

SHIM_TABLE(acphal,
    {"acphal.dll", "AcpHalAllocateShapeContexts", reinterpret_cast<void*>(&bt_audio_AcpHalAllocateShapeContexts)},
    {"acphal.dll", "AcpHalCreate", reinterpret_cast<void*>(&bt_audio_AcpHalCreate)},
    {"acphal.dll", "AcpHalReleaseShapeContexts", reinterpret_cast<void*>(&bt_audio_AcpHalReleaseShapeContexts)},
    {"acphal.dll", "ApuAlloc", reinterpret_cast<void*>(&bt_audio_ApuAlloc)},
    {"acphal.dll", "ApuCreateHeap", reinterpret_cast<void*>(&bt_audio_ApuCreateHeap)},
    {"acphal.dll", "ApuFree", reinterpret_cast<void*>(&bt_audio_ApuFree)},
    {"acphal.dll", "ApuIsVirtualAddressValid", reinterpret_cast<void*>(&bt_audio_ApuIsVirtualAddressValid)},
    {"acphal.dll", "ApuMapApuAddress", reinterpret_cast<void*>(&bt_audio_ApuMapApuAddress)},
    {"acphal.dll", "ApuMapVirtualAddress", reinterpret_cast<void*>(&bt_audio_ApuMapVirtualAddress)},
);
