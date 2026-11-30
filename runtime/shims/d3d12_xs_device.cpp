// Xbox-ABI proxy around a PC ID3D12Device. See d3d12_xs_device.h for the measured slots and the limits.
//
// How forwarding works: the proxy object's first word is a vtable built once from one thunk per slot. A thunk
// receives the proxy in RCX, replaces it with the PC device pointer from offset 8, and tail-calls the PC method at
// the same index through a 15-argument integer prototype. Every PC D3D12 device method takes integer/pointer
// arguments only, so the x64 registers and stack words line up exactly; methods that return a struct keep their
// hidden return pointer in RDX, which is passed through as the first argument unchanged. The measured exceptions
// are IUnknown (0-2), slot 14 (which wraps the heap), 62 and 76, plus the heap proxy's 9/10 conversion from the
// PC hidden-pointer form to the Xbox RAX form. Slots 8/75 (command queues), 36 (fences) and 32 (a shared fence) wrap
// what they create in queue and fence proxies built the same way, and slots 31/34/35/45/46/50 hand the real objects
// behind heap, queue and fence proxies to the real device (see the command queue and fence section).
//
// A thunk declares 14 argument words, but the title passes only as many as the method takes, so the caller's frame
// may end right after the four register homes. The compiler owns a function's incoming stack-argument slots and may
// write them, a tail call included. Every function a thunk hands its words to therefore takes them in the same
// positions (slot 8: desc, riid, out as a1-a3; slot 50: a1-a5; and so on). A tail call then writes back only the
// values it read from those slots. A helper that moved a word to another stack position would overwrite the title's
// frame. xs_proxy_mock_test's mock hit this in an optimized build, and its thunks now pass their words by pointer.
//
// The public HLE Freminet/ScarlettX reports five more Xbox device slots (a third-party observation, not a Microsoft
// ABI); the generic thunk routes them before it forwards anything: 48 CreateCommandQueueX, 73 CreateCommandListX,
// 78 SetFrameIntervalX, 79 ScheduleFrameEventX and 80 WaitFrameEventX. The slots can be moved with BOOTYTRAP_XS_*_SLOT
// for a trace that disagrees. The frame-event calls answer from a per-device token counter: there is no vblank source
// behind the device before a presenter exists, so WaitFrameEventX returns at once with a fresh non-zero token.
#include "d3d12_xs_device.h"
#include "d3d12_trace.h"
#include "xbox_present.h"
#include "../src/pe_sampler.h"
#include "../src/bvh_probe.h"
#include "../src/copy_heaps.h"
#include "../src/gpu_markers.h"
#include "../src/memory_report.h"
#include "../src/shader_library.h"  // bootytrap::fspx_payload_from_parts for slot 67
#include "../src/dstorage_trace.h"
#include "../src/overlay_stats.h"

#include <windows.h>
#include <dxgi1_4.h>

#include "../src/frame_pacer.h"
#include "../src/gfx10_descriptors.h"
#include "../src/diag_log.h"
#include "../src/write_tracker.h"
#include "d3d12_xs_alloc_size.h"

#include <algorithm>
#include <array>
#include <bit>
#include <unordered_set>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <intrin.h>
#include <iterator>
#include <list>
#include <new>
#include <memory>
#include <map>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <thread>
#include <utility>
#include <vector>
#include "../src/log.h"

namespace rt::xg {
bool linear_subresource(const D3D12_RESOURCE_DESC& desc, std::uint32_t sub, std::uint64_t& offset,
                        std::uint32_t& row_pitch, std::uint32_t& slice_pitch, std::uint64_t& total);
std::uint64_t tiled_size(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle);
bool tiled_subresource(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t sub,
                       const std::uint8_t* base, std::uint64_t size, std::vector<std::uint8_t>& linear,
                       std::uint32_t& row_pitch, std::uint32_t& slice_pitch);
struct PageRect {
    std::uint32_t mip, x, y, width, height;
    std::size_t offset;
    std::uint32_t row_pitch;
};
bool detile_page(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t page, const std::uint8_t* bytes,
                 std::vector<PageRect>& rects, std::vector<std::uint8_t>& storage, bool& tail, std::uint32_t& mip,
                 std::uint32_t& tile_x, std::uint32_t& tile_y);
}

namespace rt::d3d12 {
void copy_readable(std::uint8_t* destination, std::uint64_t source, std::uint64_t size);
bool import_title_page(void* section, std::uint64_t offset, std::uint64_t& memory, std::uint64_t& memory_offset);
}

namespace rt::d3d12_xs {
// DEBUG (BOOTYTRAP_BVH_SNAPSHOT): the geometry record count of each LeafRehydration records block, by its VA
std::mutex g_bvh_records_mutex;
std::unordered_map<std::uint64_t, std::uint32_t> g_bvh_records;
void note_bvh_records(std::uint64_t va, std::uint32_t count) {
    std::lock_guard lock(g_bvh_records_mutex);
    if (g_bvh_records.size() > 65536) g_bvh_records.clear();
    g_bvh_records[va] = count;
}
std::uint32_t bvh_record_count(std::uint64_t va) {
    std::lock_guard lock(g_bvh_records_mutex);
    const auto it = g_bvh_records.find(va);
    return it == g_bvh_records.end() ? 0 : it->second;
}
}  // namespace rt::d3d12_xs

namespace rt::d3d12_xs {
namespace {

// The retail title calls device slots well past ID3D12Device14 (slot 133 at least); every slot past the PC device's
// vtable goes through the generic thunk and is refused with E_NOTIMPL, so the table must outlast the highest one.
constexpr unsigned kMaxSlots = 192;
static_assert(kMaxSlots > 133, "the proxy table must cover the slots the retail title calls (up to 133)");
static_assert(kMaxSlots > 83, "the proxy table must cover ID3D12Device14 (83 slots)");
static_assert(sizeof(void*) == 8, "the Xbox-ABI proxy is x64-only");
static_assert(sizeof(D3D12_CPU_DESCRIPTOR_HANDLE) == 8,
              "the Xbox handle ABI is an 8-byte value in RAX; the heap thunk converts the PC hidden-pointer form");
static_assert(sizeof(D3D12_RESOURCE_DESC) == 56, "the measured Xbox description prefix is 56 bytes");

struct DeviceProxy {
    void** vtable;          // offset 0: the caller's ID3D12Device* points here
    ID3D12Device* real;     // offset 8: the PC device every thunk forwards to
    void** real_vtable;
    unsigned slot_count;    // number of valid entries in real_vtable
    std::atomic<unsigned long> refs;
    // The device's IDXGIDevice1 (see "IDXGIDevice1 on the device" below): a title's IDXGIDevice1* points here.
    void** dxgi_vtable;
    DxgiAdapterProvider adapter_provider;
    std::atomic<int> gpu_thread_priority;
    std::atomic<unsigned> max_frame_latency;
    // The first-frame subset of SetFrameIntervalX/ScheduleFrameEventX/WaitFrameEventX. Tokens were never measured;
    // they start at 1 and only have to be fresh and non-zero for the boot sequence. Waiting returns at once: there is
    // no vblank source until a presenter exists, and a bounded zero wait cannot stall the first frame.
    std::atomic<std::uint32_t> frame_interval_us{0};
    std::atomic<std::uint32_t> frame_latency{1};
    std::atomic<bool> frame_event_scheduled{false};
    std::atomic<std::uint64_t> frame_next_token{1};
};

constexpr unsigned kHeapSlots = 11;  // IUnknown + ID3D12Object + DeviceChild + Pageable + GetDesc + 2 handles

struct HeapProxy {
    void** vtable;          // offset 0: the caller's ID3D12DescriptorHeap* points here
    ID3D12DescriptorHeap* real;
    DeviceProxy* device;    // keeps the Xbox-ABI device alive; GetDevice returns it
    void** real_vtable;
    std::atomic<unsigned long> refs;
};

std::atomic<std::uint64_t> g_hits[kMaxSlots];
std::atomic<bool> g_first[kMaxSlots];
std::atomic<bool> g_beyond_warned[kMaxSlots];
std::atomic<std::uint64_t> g_heap_hits[kHeapSlots];
std::atomic<bool> g_heap_first[kHeapSlots];
// The hit counters are for tests. They count from the first call of a *_slot_hits reader or of
// reset_device_proxy_stats, so the calls of a title, which reads no counter, write no shared counter.
std::atomic<bool> g_count_hits{false};

// For the readers and the reset. The flag is written one time only.
void start_hit_counts() {
    if (!g_count_hits.load(std::memory_order_relaxed)) g_count_hits.store(true, std::memory_order_relaxed);
}

void count_hit(std::atomic<std::uint64_t>& hits) {
    if (g_count_hits.load(std::memory_order_relaxed)) hits.fetch_add(1, std::memory_order_relaxed);
}

// True for the first call of a slot only. The flag is read first: a compare-exchange takes the cache line for
// writing also when it fails, and the flags of all slots share one or two lines.
bool first_call(std::atomic<bool>& seen) {
    if (seen.load(std::memory_order_relaxed)) return false;
    bool expected = false;
    return seen.compare_exchange_strong(expected, true, std::memory_order_relaxed);
}

bool trace_enabled() {
    static const bool enabled = [] {
        char value[8] = {};
        const DWORD length = GetEnvironmentVariableA("XS_TRACE", value, sizeof(value));
        return length > 0 && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

const char* slot_name(unsigned slot) {
    switch (slot) {
        case 0: return "QueryInterface";
        case 1: return "AddRef";
        case 2: return "Release";
        case 8: return "CreateCommandQueue -> queue proxy";
        case 9: return "CreateCommandAllocator (PC slot 9)";
        case 10: return "CreateGraphicsPipelineState (PC slot 10)";
        case 11: return "CreateComputePipelineState (PC slot 11)";
        case 14: return "CreateDescriptorHeap";
        case 16: return "CreateRootSignature";
        case 25: return "GetResourceAllocationInfo";
        case 27: return "CreateCommittedResource (PC slot 27)";
        case 31: return "CreateSharedHandle (proxies unwrapped)";
        case 32: return "OpenSharedHandle (a fence comes back wrapped)";
        case 34: return "MakeResident (proxies unwrapped)";
        case 35: return "Evict (proxies unwrapped)";
        case 36: return "CreateFence -> fence proxy";
        case 43: return "GetAdapterLuid";
        case 45: return "SetEventOnMultipleFenceCompletion (fence proxies unwrapped)";
        case 46: return "SetResidencyPriority (proxies unwrapped)";
        case 48: return "Xbox CreateCommandQueueX -> queue proxy";
        case 50: return "EnqueueMakeResident (proxies unwrapped)";
        case 55: return "Xbox derived pipeline (state records)";
        case 57: return "Xbox console graphics pipeline";
        case 62: return "Xbox CreateComputePipelineState";
        case 67: return "Xbox DeserializeComputePipelineStateX";
        case 73: return "Xbox CreateCommandListX -> PC CreateCommandList";
        case 75: return "CreateCommandQueue1 -> queue proxy";
        case 76: return "Xbox resource creation";
        case 78: return "Xbox SetFrameIntervalX";
        case 79: return "Xbox ScheduleFrameEventX";
        case 80: return "Xbox WaitFrameEventX";
        case 133: return "Xbox CreatePlacedResourceX (a buffer on the title's pages)";
        default: return "forwarded";
    }
}

void note_slot(unsigned slot) {
    if (slot >= kMaxSlots) return;
    count_hit(g_hits[slot]);
    const bool first = first_call(g_first[slot]);
    if (first) {
        BT_INFO("d3d12_xs", "device slot %u (%s) first call\n", slot, slot_name(slot));
    } else if (slot >= 3 && trace_enabled()) {
        BT_INFO("d3d12_xs", "device slot %u (%s) call\n", slot, slot_name(slot));
    }
}

// Xbox device slots (public HLE Freminet/ScarlettX, an observation, not Microsoft documentation). The defaults are
// the HLE's; an environment variable that names another slot in 3..127 replaces one (a whole-table move for a trace
// that disagrees). A value outside that range is logged once and ignored. The table is read once, on the first
// generic slot call, so a test that wants other slots sets the variables before it creates a device.
struct XboxDeviceSlotRoutes {
    unsigned frame_interval = 78;  // SetFrameIntervalX(output, interval_us, latency, flags)
    unsigned schedule_event = 79;  // ScheduleFrameEventX(event, offset_us, reserved, flags)
    unsigned wait_event = 80;      // WaitFrameEventX(event, timeout_ms, reserved, flags, &token)
    unsigned queue_x = 48;         // CreateCommandQueueX(desc, riid, out)
    unsigned list_x = 73;          // CreateCommandListX(desc, allocator, initial_state, riid, out)
};

unsigned env_device_slot(const char* name, unsigned fallback) {
    char value[32] = {};
    const DWORD length = GetEnvironmentVariableA(name, value, sizeof(value));
    if (length == 0) return fallback;
    if (length >= sizeof(value)) {
        BT_INFO("d3d12_xs", "%s is too long for a device slot; the default is kept\n", name);
        return fallback;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long slot = std::strtoul(value, &end, 0);
    if (errno != 0 || end == value || *end != '\0' || slot < 3 || slot > 127) {
        BT_INFO("d3d12_xs", "%s=%s is not a device slot in 3..127; the default is kept\n", name,
                     value);
        return fallback;
    }
    return static_cast<unsigned>(slot);
}

const XboxDeviceSlotRoutes& xbox_device_slot_routes() {
    static const XboxDeviceSlotRoutes routes = [] {
        XboxDeviceSlotRoutes r;
        const unsigned frame_interval = env_device_slot("BOOTYTRAP_XS_FRAME_INTERVAL_SLOT", r.frame_interval);
        const unsigned schedule_event = env_device_slot("BOOTYTRAP_XS_SCHEDULE_EVENT_SLOT", r.schedule_event);
        const unsigned wait_event = env_device_slot("BOOTYTRAP_XS_WAIT_EVENT_SLOT", r.wait_event);
        const unsigned queue_x = env_device_slot("BOOTYTRAP_XS_QUEUE_X_SLOT", r.queue_x);
        const unsigned list_x = env_device_slot("BOOTYTRAP_XS_LIST_X_SLOT", r.list_x);
        const bool moved = frame_interval != r.frame_interval || schedule_event != r.schedule_event ||
                           wait_event != r.wait_event || queue_x != r.queue_x || list_x != r.list_x;
        r.frame_interval = frame_interval;
        r.schedule_event = schedule_event;
        r.wait_event = wait_event;
        r.queue_x = queue_x;
        r.list_x = list_x;
        if (moved)
            BT_INFO("d3d12_xs", "Xbox device slots: SetFrameIntervalX=%u ScheduleFrameEventX=%u "
                         "WaitFrameEventX=%u CreateCommandQueueX=%u CreateCommandListX=%u\n",
                         r.frame_interval, r.schedule_event, r.wait_event, r.queue_x, r.list_x);
        return r;
    }();
    return routes;
}

// The public HLE call shapes. SetFrameIntervalX's output and flags are unused while there is no output or pacing;
// ScheduleFrameEventX's reserved event pointer is a3 in the console call and a4 is its flags. The logged words are the
// caller's, so a trace names the slot even when an override moved it.
void log_xbox_route_once(unsigned slot, const char* name, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                         std::uint64_t a4, std::uint64_t a5) {
    static std::atomic<bool> logged[kMaxSlots];
    if (slot >= kMaxSlots) return;
    bool expected = false;
    if (!logged[slot].compare_exchange_strong(expected, true, std::memory_order_relaxed)) return;
    BT_INFO("d3d12_xs", "device slot %u routed to %s (args 0x%llx 0x%llx 0x%llx 0x%llx 0x%llx)\n", slot,
                 name, static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2),
                 static_cast<unsigned long long>(a3), static_cast<unsigned long long>(a4),
                 static_cast<unsigned long long>(a5));
}

const char* heap_slot_name(unsigned slot) {
    switch (slot) {
        case 0: return "QueryInterface";
        case 1: return "AddRef";
        case 2: return "Release";
        case 7: return "GetDevice";
        case 8: return "GetDesc";
        case 9: return "GetCPUDescriptorHandleForHeapStart";
        case 10: return "GetGPUDescriptorHandleForHeapStart";
        default: return "forwarded";
    }
}

void note_heap_slot(unsigned slot) {
    if (slot >= kHeapSlots) return;
    count_hit(g_heap_hits[slot]);
    const bool first = first_call(g_heap_first[slot]);
    if (first) {
        BT_INFO("d3d12_xs", "heap slot %u (%s) first call\n", slot, heap_slot_name(slot));
    } else if (slot >= 3 && trace_enabled()) {
        BT_INFO("d3d12_xs", "heap slot %u (%s) call\n", slot, heap_slot_name(slot));
    }
}

std::uint64_t hr_to_u64(HRESULT hr) {
    return static_cast<std::uint64_t>(static_cast<std::uint32_t>(hr));
}

unsigned long proxy_add_ref(DeviceProxy* self) {
    note_slot(1);
    return self->refs.fetch_add(1, std::memory_order_relaxed) + 1;
}

unsigned long proxy_release(DeviceProxy* self) {
    note_slot(2);
    const unsigned long refs = self->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (refs == 0) {
        ID3D12Device* real = self->real;
        delete self;
        if (real) real->Release();
    }
    return refs;
}

bool is_device_iid(const IID& iid) {
    if (IsEqualIID(iid, __uuidof(ID3D12Device))) return true;
#ifdef __ID3D12Device14_INTERFACE_DEFINED__
    if (IsEqualIID(iid, __uuidof(ID3D12Device14))) return true;
#endif
#ifdef __ID3D12Device13_INTERFACE_DEFINED__
    if (IsEqualIID(iid, __uuidof(ID3D12Device13))) return true;
#endif
#ifdef __ID3D12Device12_INTERFACE_DEFINED__
    if (IsEqualIID(iid, __uuidof(ID3D12Device12))) return true;
#endif
#ifdef __ID3D12Device11_INTERFACE_DEFINED__
    if (IsEqualIID(iid, __uuidof(ID3D12Device11))) return true;
#endif
#ifdef __ID3D12Device10_INTERFACE_DEFINED__
    if (IsEqualIID(iid, __uuidof(ID3D12Device10))) return true;
#endif
#ifdef __ID3D12Device9_INTERFACE_DEFINED__
    if (IsEqualIID(iid, __uuidof(ID3D12Device9))) return true;
#endif
    if (IsEqualIID(iid, __uuidof(ID3D12Device8))) return true;
    if (IsEqualIID(iid, __uuidof(ID3D12Device7))) return true;
    if (IsEqualIID(iid, __uuidof(ID3D12Device6))) return true;
    if (IsEqualIID(iid, __uuidof(ID3D12Device5))) return true;
    if (IsEqualIID(iid, __uuidof(ID3D12Device4))) return true;
    if (IsEqualIID(iid, __uuidof(ID3D12Device3))) return true;
    if (IsEqualIID(iid, __uuidof(ID3D12Device2))) return true;
    if (IsEqualIID(iid, __uuidof(ID3D12Device1))) return true;
    return false;
}

HRESULT proxy_query_interface(DeviceProxy* self, const IID* riid, void** out) {
    note_slot(0);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!riid) return E_POINTER;
    if (IsEqualIID(*riid, __uuidof(IUnknown)) || IsEqualIID(*riid, __uuidof(ID3D12Object))) {
        *out = self;
        proxy_add_ref(self);
        return S_OK;
    }
    if (IsEqualIID(*riid, __uuidof(IDXGIObject)) || IsEqualIID(*riid, __uuidof(IDXGIDevice)) ||
        IsEqualIID(*riid, __uuidof(IDXGIDevice1))) {
        *out = &self->dxgi_vtable;
        proxy_add_ref(self);
        return S_OK;
    }
    if (!is_device_iid(*riid)) return E_NOINTERFACE;

    // Only claim an interface the PC device really implements; the proxy vtable covers its slots.
    void* supported = nullptr;
    HRESULT hr = self->real->QueryInterface(*riid, &supported);
    if (FAILED(hr)) return hr;
    if (!supported) return E_NOINTERFACE;
    static_cast<IUnknown*>(supported)->Release();
    *out = self;
    proxy_add_ref(self);
    return S_OK;
}

// ---- IDXGIDevice1 on the device ---------------------------------------------------------------------------------
//
// A GDKX title finds its output through the device: QueryInterface for IDXGIDevice1, GetAdapter, EnumOutputs(0),
// and hands that output to SetFrameIntervalX (docs/d3d12_vulkan.md section 4.5, from the public samples). A PC
// ID3D12Device has no IDXGIDevice, so the proxy answers it itself: a second vtable pointer inside the proxy object,
// with the proxy's reference count and QueryInterface, so the two pointers are one COM object. Only IDXGIDevice and
// IDXGIDevice1 are answered (what the samples ask for). The 14 slots are the public dxgi.h order; that the console
// keeps it is the same assumption as for the queue and the fence.
//
// GetAdapter and GetParent hand out the adapter of the device behind the proxy. The provider says how: the default
// asks the host's DXGI for the adapter with the device's LUID (the host backend); set_device_adapter_provider puts
// the Vulkan layer's own adapter there, so that backend never loads the host's dxgi.dll for it.
constexpr unsigned kDxgiDeviceSlots = 14;  // IUnknown 3, IDXGIObject 4, IDXGIDevice 5, IDXGIDevice1 2

DeviceProxy* dxgi_owner(void* self) {
    return reinterpret_cast<DeviceProxy*>(static_cast<char*>(self) - offsetof(DeviceProxy, dxgi_vtable));
}

HRESULT host_adapter(ID3D12Device* real, REFIID riid, void** out) {
    using CreateFactoryFn = HRESULT(WINAPI*)(REFIID, void**);
    static const CreateFactoryFn create_factory = [] {
        const HMODULE dxgi = LoadLibraryExA("dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return dxgi ? reinterpret_cast<CreateFactoryFn>(
                          reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")))
                    : nullptr;
    }();
    if (!create_factory) return DXGI_ERROR_NOT_FOUND;
    IDXGIFactory4* factory = nullptr;
    HRESULT hr = create_factory(__uuidof(IDXGIFactory4), reinterpret_cast<void**>(&factory));
    if (FAILED(hr) || !factory) return FAILED(hr) ? hr : DXGI_ERROR_NOT_FOUND;
    hr = factory->EnumAdapterByLuid(real->GetAdapterLuid(), riid, out);
    factory->Release();
    return hr;
}

HRESULT dxgi_adapter(DeviceProxy* self, REFIID riid, void** out) {
    if (!out) return E_POINTER;
    *out = nullptr;
    const DxgiAdapterProvider provider = self->adapter_provider ? self->adapter_provider : &host_adapter;
    const HRESULT hr = provider(self->real, riid, out);
    if (FAILED(hr)) *out = nullptr;
    return hr;
}

void note_dxgi(const char* method) {
    d3d12_trace::record(method);
}

HRESULT WINAPI dxgi_query_interface(void* self, const IID* riid, void** out) {
    return proxy_query_interface(dxgi_owner(self), riid, out);
}
ULONG WINAPI dxgi_add_ref(void* self) { return proxy_add_ref(dxgi_owner(self)); }
ULONG WINAPI dxgi_release(void* self) { return proxy_release(dxgi_owner(self)); }

// IDXGIObject's private data is the device's: ID3D12Object has the same three methods with the same arguments.
HRESULT WINAPI dxgi_set_private_data(void* self, const GUID* name, UINT size, const void* data) {
    if (!name) return E_INVALIDARG;
    return dxgi_owner(self)->real->SetPrivateData(*name, size, data);
}
HRESULT WINAPI dxgi_set_private_data_interface(void* self, const GUID* name, const IUnknown* object) {
    if (!name) return E_INVALIDARG;
    return dxgi_owner(self)->real->SetPrivateDataInterface(*name, object);
}
HRESULT WINAPI dxgi_get_private_data(void* self, const GUID* name, UINT* size, void* data) {
    if (!name) return E_INVALIDARG;
    return dxgi_owner(self)->real->GetPrivateData(*name, size, data);
}
HRESULT WINAPI dxgi_get_parent(void* self, const IID* riid, void** out) {
    note_dxgi("XboxIDXGIDevice::GetParent");
    if (!riid) return E_POINTER;
    return dxgi_adapter(dxgi_owner(self), *riid, out);
}
HRESULT WINAPI dxgi_get_adapter(void* self, IDXGIAdapter** out) {
    note_dxgi("XboxIDXGIDevice::GetAdapter");
    return dxgi_adapter(dxgi_owner(self), __uuidof(IDXGIAdapter), reinterpret_cast<void**>(out));
}
// CreateSurface and QueryResourceResidency are D3D10/11-era methods no D3D12 title has a use for; what the console
// answers is not measured, so they are refused and say so once.
HRESULT WINAPI dxgi_create_surface(void*, const DXGI_SURFACE_DESC*, UINT, DXGI_USAGE, const DXGI_SHARED_RESOURCE*,
                                   IDXGISurface** out) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed))
        BT_INFO("d3d12_xs", "IDXGIDevice::CreateSurface is not implemented; returning E_NOTIMPL\n");
    if (out) *out = nullptr;
    return E_NOTIMPL;
}
HRESULT WINAPI dxgi_query_resource_residency(void*, IUnknown* const*, DXGI_RESIDENCY*, UINT) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed))
        BT_INFO("d3d12_xs", "IDXGIDevice::QueryResourceResidency is not implemented; returning E_NOTIMPL\n");
    return E_NOTIMPL;
}
// The priority and the frame latency are kept and read back; nothing acts on them (the Xbox presenter's latency is
// SetFrameIntervalX's). The ranges are the documented ones: -7..7, and 1..16 with 0 for the default of 3.
HRESULT WINAPI dxgi_set_gpu_thread_priority(void* self, INT priority) {
    if (priority < -7 || priority > 7) return E_INVALIDARG;
    dxgi_owner(self)->gpu_thread_priority.store(priority, std::memory_order_relaxed);
    return S_OK;
}
HRESULT WINAPI dxgi_get_gpu_thread_priority(void* self, INT* priority) {
    if (!priority) return E_POINTER;
    *priority = dxgi_owner(self)->gpu_thread_priority.load(std::memory_order_relaxed);
    return S_OK;
}
HRESULT WINAPI dxgi_set_maximum_frame_latency(void* self, UINT latency) {
    if (latency > 16) return DXGI_ERROR_INVALID_CALL;
    dxgi_owner(self)->max_frame_latency.store(latency ? latency : 3, std::memory_order_relaxed);
    return S_OK;
}
HRESULT WINAPI dxgi_get_maximum_frame_latency(void* self, UINT* latency) {
    if (!latency) return E_POINTER;
    *latency = dxgi_owner(self)->max_frame_latency.load(std::memory_order_relaxed);
    return S_OK;
}

void** get_dxgi_vtable() {
    static void* table[kDxgiDeviceSlots] = {
        reinterpret_cast<void*>(&dxgi_query_interface),          // 0
        reinterpret_cast<void*>(&dxgi_add_ref),                  // 1
        reinterpret_cast<void*>(&dxgi_release),                  // 2
        reinterpret_cast<void*>(&dxgi_set_private_data),         // 3  IDXGIObject
        reinterpret_cast<void*>(&dxgi_set_private_data_interface),
        reinterpret_cast<void*>(&dxgi_get_private_data),
        reinterpret_cast<void*>(&dxgi_get_parent),
        reinterpret_cast<void*>(&dxgi_get_adapter),              // 7  IDXGIDevice
        reinterpret_cast<void*>(&dxgi_create_surface),
        reinterpret_cast<void*>(&dxgi_query_resource_residency),
        reinterpret_cast<void*>(&dxgi_set_gpu_thread_priority),
        reinterpret_cast<void*>(&dxgi_get_gpu_thread_priority),
        reinterpret_cast<void*>(&dxgi_set_maximum_frame_latency),  // 12 IDXGIDevice1
        reinterpret_cast<void*>(&dxgi_get_maximum_frame_latency),
    };
    return table;
}

unsigned long heap_add_ref(HeapProxy* self) {
    note_heap_slot(1);
    return self->refs.fetch_add(1, std::memory_order_relaxed) + 1;
}

unsigned long heap_release(HeapProxy* self) {
    note_heap_slot(2);
    const unsigned long refs = self->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (refs == 0) {
        ID3D12DescriptorHeap* real = self->real;
        DeviceProxy* device = self->device;
        delete self;
        if (real) real->Release();
        if (device) proxy_release(device);
    }
    return refs;
}

bool is_heap_iid(const IID& iid) {
    return IsEqualIID(iid, __uuidof(ID3D12DescriptorHeap)) || IsEqualIID(iid, __uuidof(ID3D12Pageable)) ||
           IsEqualIID(iid, __uuidof(ID3D12DeviceChild)) || IsEqualIID(iid, __uuidof(ID3D12Object)) ||
           IsEqualIID(iid, __uuidof(IUnknown));
}

HRESULT heap_query_interface(HeapProxy* self, const IID* riid, void** out) {
    note_heap_slot(0);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!riid) return E_POINTER;
    if (!is_heap_iid(*riid)) return E_NOINTERFACE;
    *out = self;
    heap_add_ref(self);
    return S_OK;
}

// ID3D12DeviceChild::GetDevice on the heap must hand back the Xbox-ABI device, not the raw PC device.
HRESULT heap_get_device(HeapProxy* self, const IID* riid, void** out) {
    note_heap_slot(7);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!riid) return E_POINTER;
    if (!self->device) return E_NOINTERFACE;
    return proxy_query_interface(self->device, riid, out);
}

// The PC methods write through the hidden return pointer (RDX) on the measured runtime; the Xbox ABI wants the
// 8-byte value in RAX. Call with both conventions and keep whichever produced a value, so a runtime that really
// returns in RAX also works. The extra register is harmless when the callee ignores it.
D3D12_CPU_DESCRIPTOR_HANDLE heap_get_cpu_handle(HeapProxy* self) {
    note_heap_slot(9);
    constexpr SIZE_T kUnset = ~static_cast<SIZE_T>(0);
    D3D12_CPU_DESCRIPTOR_HANDLE handle{};
    handle.ptr = kUnset;
    using Fn = D3D12_CPU_DESCRIPTOR_HANDLE(WINAPI*)(ID3D12DescriptorHeap*, D3D12_CPU_DESCRIPTOR_HANDLE*);
    const D3D12_CPU_DESCRIPTOR_HANDLE returned =
        reinterpret_cast<Fn>(self->real_vtable[9])(self->real, &handle);
    return handle.ptr != kUnset ? handle : returned;
}

D3D12_GPU_DESCRIPTOR_HANDLE heap_get_gpu_handle(HeapProxy* self) {
    note_heap_slot(10);
    constexpr UINT64 kUnset = ~static_cast<UINT64>(0);
    D3D12_GPU_DESCRIPTOR_HANDLE handle{};
    handle.ptr = kUnset;
    using Fn = D3D12_GPU_DESCRIPTOR_HANDLE(WINAPI*)(ID3D12DescriptorHeap*, D3D12_GPU_DESCRIPTOR_HANDLE*);
    const D3D12_GPU_DESCRIPTOR_HANDLE returned =
        reinterpret_cast<Fn>(self->real_vtable[10])(self->real, &handle);
    return handle.ptr != kUnset ? handle : returned;
}

template <unsigned Slot>
std::uint64_t WINAPI heap_slot(HeapProxy* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                               std::uint64_t a4, std::uint64_t a5, std::uint64_t a6, std::uint64_t a7,
                               std::uint64_t a8, std::uint64_t a9, std::uint64_t a10, std::uint64_t a11,
                               std::uint64_t a12, std::uint64_t a13, std::uint64_t a14) {
    if constexpr (Slot == 0) {
        return hr_to_u64(heap_query_interface(self, reinterpret_cast<const IID*>(a1),
                                              reinterpret_cast<void**>(a2)));
    } else if constexpr (Slot == 1) {
        return heap_add_ref(self);
    } else if constexpr (Slot == 2) {
        return heap_release(self);
    } else if constexpr (Slot == 7) {
        return hr_to_u64(heap_get_device(self, reinterpret_cast<const IID*>(a1),
                                         reinterpret_cast<void**>(a2)));
    } else if constexpr (Slot == 9) {
        return static_cast<std::uint64_t>(heap_get_cpu_handle(self).ptr);
    } else if constexpr (Slot == 10) {
        return static_cast<std::uint64_t>(heap_get_gpu_handle(self).ptr);
    } else {
        note_heap_slot(Slot);
        using ForwardFn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t);
        auto fn = reinterpret_cast<ForwardFn>(self->real_vtable[Slot]);
        return fn(self->real, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14);
    }
}

template <std::size_t... I>
void fill_heap_vtable(void** vtable, std::index_sequence<I...>) {
    ((vtable[I] = reinterpret_cast<void*>(&heap_slot<static_cast<unsigned>(I)>) ), ...);
}

void** get_heap_vtable() {
    static void** vtable = [] {
        static void* storage[kHeapSlots];
        fill_heap_vtable(storage, std::make_index_sequence<kHeapSlots>{});
        return storage;
    }();
    return vtable;
}

HRESULT create_heap_proxy(ID3D12DescriptorHeap* real, DeviceProxy* device, REFIID riid, void** out) {
    if (!real || !device) return E_POINTER;
    if (!out) return E_POINTER;
    *out = nullptr;

    HeapProxy* proxy = new (std::nothrow) HeapProxy;
    if (!proxy) return E_OUTOFMEMORY;
    proxy->vtable = get_heap_vtable();
    proxy->real = real;
    proxy->device = device;
    proxy->real_vtable = *reinterpret_cast<void***>(real);
    proxy->refs.store(1, std::memory_order_relaxed);
    proxy_add_ref(device);  // the heap keeps its Xbox-ABI device alive for GetDevice

    const HRESULT hr = heap_query_interface(proxy, &riid, out);
    if (FAILED(hr)) {
        // No reference escaped, and the caller still owns its references to `real` and `device`.
        delete proxy;
        proxy_release(device);
        return hr;
    }
    if (!d3d12_trace::enabled())
        BT_INFO("d3d12_xs", "heap proxy %p wraps PC heap %p (device proxy %p)\n",
                     static_cast<void*>(proxy), static_cast<void*>(real), static_cast<void*>(device));
    heap_release(proxy);
    return S_OK;
}

// ---- Command queue and fence proxies --------------------------------------------------------------------------
//
// Device slots 8 (CreateCommandQueue), 75 (CreateCommandQueue1), 36 (CreateFence) and 32 (OpenSharedHandle, for a
// fence) wrap what they create, so a title never holds a PC or Vulkan-layer queue or fence. The proxies forward
// the public chain in PC order, exactly like the device proxy, and a slot past the PC vtable is logged and refused
// with E_NOTIMPL. PresentX, SuspendX and ResumeX are queue methods past the public chain
// (docs/d3d12_command_objects.md §5.3). Their slots are not known and nothing is guessed: the first run of the
// executable names them in the log.
//
// Slot numbers are those of the Windows SDK 10.0.26100 d3d12.h: ID3D12CommandQueue has 19, ID3D12Fence 11 and
// ID3D12Fence1 12. That the console keeps these public slots, and keeps device slots 8/32/36/75, is an assumption
// the shipped binaries cannot test (§3.5: the package has no queue or fence client). Every queue and fence method
// takes integer and pointer arguments only; GetDesc returns its struct through the hidden pointer in RDX, which is
// forwarded unchanged (no Xbox variant is measured, §6).
//
// The refused range is the proxy's own table: 128 queue slots and 64 fence slots, every one a thunk. The table sits
// at the end of the first page of a 64 KiB reservation whose other pages are never committed, so a slot index past
// the table makes the vtable read itself fault, at an address that names the slot (a vectored handler logs it and
// lets the fault continue), instead of jumping through whatever memory follows. A title whose vtable read lands
// further away than that reservation is not covered.
//
// Objects cross back into the real runtime wherever a device or queue method takes them, and the real object is
// passed there: queue Signal/Wait (14/15) take a fence; device CreateSharedHandle (31) a device child,
// MakeResident/Evict (34/35), SetResidencyPriority (46) and EnqueueMakeResident (50) pageables, and
// SetEventOnMultipleFenceCompletion (45) and EnqueueMakeResident fences. The heap proxies of slot 14 are pageables
// and device children too and are unwrapped in the same places. Command lists are not wrapped yet, so
// ExecuteCommandLists passes them through, and a heap proxy still reaches the real runtime through the list's
// SetDescriptorHeaps. A command-list proxy (docs/d3d12_command_objects.md §3.5a) adds its vtable to
// proxy_real_object, which every unwrap goes through, and a queue slot 10 branch in child_slot that unwraps the list
// array (UnwrappedArray) before forwarding, and unwraps heap proxies in its own SetDescriptorHeaps.
//
// QueryInterface answers only the interfaces the proxy models (the base chain and its own interface, Fence1 when
// the real fence has it), like the device and heap proxies, so the COM identity holds and no real object leaks to
// the title. Bootytrap's own code reaches the real object through queue_proxy_real_queue / fence_proxy_real_fence /
// allocator_proxy_real_allocator.
//
// Command allocators (device slot 9) are the third kind: their public chain is 9 slots (Reset at 8). Slot 9 wraps
// only an allocator that answers kBootytrapCommandAllocatorTag, because a list takes the title's allocator in
// CreateCommandList and Reset and only the Vulkan layer's lists resolve a proxy there (CommandAllocator::from);
// a PC runtime allocator is handed out unchanged until a command-list proxy unwraps it at Reset.

enum class ChildKind { queue, fence, allocator };

constexpr unsigned kQueueSlots = 128;        // the table: 19 public slots plus a refused tail
constexpr unsigned kFenceSlots = 64;         // the table: 12 public slots plus a refused tail
constexpr unsigned kQueuePublicSlots = 19;   // ID3D12CommandQueue
constexpr unsigned kFencePublicSlots = 11;   // ID3D12Fence
constexpr unsigned kFence1PublicSlots = 12;  // ID3D12Fence1
constexpr unsigned kAllocatorSlots = 64;     // the table: 9 public slots plus a refused tail
constexpr unsigned kAllocatorPublicSlots = 9;  // ID3D12CommandAllocator: the base chain and Reset (slot 8)
constexpr SIZE_T kTableRegion = 64 * 1024;   // one allocation granule: the table page plus 15 never-committed pages
static_assert(kQueueSlots > kQueuePublicSlots && kFenceSlots > kFence1PublicSlots &&
                  kAllocatorSlots > kAllocatorPublicSlots,
              "the tables need a tail");
static_assert(kQueueSlots * sizeof(void*) <= 4096 && kFenceSlots * sizeof(void*) <= 4096 &&
                  kAllocatorSlots * sizeof(void*) <= 4096,
              "a table must fit in the first page of its reservation");

constexpr unsigned kQueueSignal = 14, kQueueWait = 15;  // (ID3D12Fence*, UINT64)

struct ChildProxy {
    void** vtable;          // offset 0: the caller's ID3D12CommandQueue* / ID3D12Fence* points here
    IUnknown* real;         // offset 8: the PC or Vulkan-layer object every thunk forwards to
    DeviceProxy* device;    // keeps the Xbox-ABI device alive; GetDevice returns it
    void** real_vtable;
    unsigned slot_count;    // public slots the real object implements; the rest of the table is refused
    std::atomic<unsigned long> refs;
};

template <ChildKind K>
struct ChildStats {
    static constexpr unsigned kSlots = K == ChildKind::queue   ? kQueueSlots
                                       : K == ChildKind::fence ? kFenceSlots
                                                               : kAllocatorSlots;
    static inline std::atomic<std::uint64_t> hits[kSlots];
    static inline std::atomic<bool> first[kSlots];
    static inline std::atomic<bool> beyond_warned[kSlots];
    static inline std::atomic<std::uint64_t> overruns{0};
    // Where the table and its reservation are: written once, before the table is handed out.
    static inline std::atomic<std::uintptr_t> table_begin{0}, table_end{0}, region_end{0};
};

template <ChildKind K>
constexpr const char* child_kind_name() {
    return K == ChildKind::queue ? "queue" : K == ChildKind::fence ? "fence" : "allocator";
}

template <ChildKind K>
const char* child_public_name(unsigned slot) {
    static constexpr const char* object[] = {"QueryInterface", "AddRef", "Release", "GetPrivateData",
                                             "SetPrivateData", "SetPrivateDataInterface", "SetName", "GetDevice"};
    static constexpr const char* queue[] = {"UpdateTileMappings", "CopyTileMappings", "ExecuteCommandLists",
                                            "SetMarker", "BeginEvent", "EndEvent", "Signal", "Wait",
                                            "GetTimestampFrequency", "GetClockCalibration", "GetDesc"};
    static constexpr const char* fence[] = {"GetCompletedValue", "SetEventOnCompletion", "Signal",
                                            "GetCreationFlags"};
    if (slot < 8) return object[slot];
    if constexpr (K == ChildKind::queue) {
        if (slot < kQueuePublicSlots) return queue[slot - 8];
    } else if constexpr (K == ChildKind::fence) {
        if (slot < kFence1PublicSlots) return fence[slot - 8];
    } else {
        if (slot == 8) return "Reset";
    }
    return nullptr;
}

// Fixed names for the trace channel (d3d12_trace::record takes fixed strings): one per table slot, built once, in
// the trace grammar of runtime/README.md and check_d3d12_trace.py (an identifier with `::`, no spaces):
// XboxID3D12CommandQueue::Signal, and XboxID3D12CommandQueue::Slot40 for a slot past the public chain.
template <ChildKind K>
const char* child_trace_name(unsigned slot) {
    static const auto names = [] {
        static char storage[ChildStats<K>::kSlots][64];
        const char* iface = K == ChildKind::queue   ? "XboxID3D12CommandQueue"
                            : K == ChildKind::fence ? "XboxID3D12Fence"
                                                    : "XboxID3D12CommandAllocator";
        for (unsigned s = 0; s < ChildStats<K>::kSlots; ++s) {
            const char* method = child_public_name<K>(s);
            if (method)
                std::snprintf(storage[s], sizeof(storage[s]), "%s::%s", iface, method);
            else
                std::snprintf(storage[s], sizeof(storage[s]), "%s::Slot%u", iface, s);
        }
        return &storage;
    }();
    return (*names)[slot < ChildStats<K>::kSlots ? slot : 0];
}

template <ChildKind K>
void note_child_slot(unsigned slot) {
    using S = ChildStats<K>;
    if (slot >= S::kSlots) return;
    count_hit(S::hits[slot]);
    const bool first = first_call(S::first[slot]);
    const char* method = child_public_name<K>(slot);
    if (first) {
        BT_INFO("d3d12_xs", "%s slot %u (%s) first call\n", child_kind_name<K>(), slot,
                     method ? method : "past the public chain");
    } else if (slot >= 3 && trace_enabled()) {
        BT_INFO("d3d12_xs", "%s slot %u (%s) call\n", child_kind_name<K>(), slot,
                     method ? method : "past the public chain");
    }
}

// The counters reset_device_proxy_stats clears for one kind: per-slot hits, first-call and beyond-table flags, and
// the faulted reads past the table.
template <ChildKind K>
void reset_child_stats() {
    using S = ChildStats<K>;
    for (unsigned slot = 0; slot < S::kSlots; ++slot) {
        S::hits[slot].store(0, std::memory_order_relaxed);
        S::first[slot].store(false, std::memory_order_relaxed);
        S::beyond_warned[slot].store(false, std::memory_order_relaxed);
    }
    S::overruns.store(0, std::memory_order_relaxed);
}

// Frees a proxy whose last reference is gone, with the real object and the device reference it held.
void destroy_child(ChildProxy* self) {
    IUnknown* real = self->real;
    DeviceProxy* device = self->device;
    delete self;
    if (real) real->Release();
    if (device) proxy_release(device);
}

template <ChildKind K>
unsigned long child_add_ref(ChildProxy* self) {
    note_child_slot<K>(1);
    return self->refs.fetch_add(1, std::memory_order_relaxed) + 1;
}

template <ChildKind K>
unsigned long child_release(ChildProxy* self) {
    note_child_slot<K>(2);
    const unsigned long refs = self->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (refs == 0) destroy_child(self);
    return refs;
}

// The interfaces the proxy answers: the base chain and the object's own interface.
template <ChildKind K>
bool is_child_iid(const IID& iid) {
    if (IsEqualIID(iid, __uuidof(IUnknown)) || IsEqualIID(iid, __uuidof(ID3D12Object)) ||
        IsEqualIID(iid, __uuidof(ID3D12DeviceChild)) || IsEqualIID(iid, __uuidof(ID3D12Pageable)))
        return true;
    if constexpr (K == ChildKind::queue) {
        return IsEqualIID(iid, __uuidof(ID3D12CommandQueue));
    } else if constexpr (K == ChildKind::fence) {
        return IsEqualIID(iid, __uuidof(ID3D12Fence)) || IsEqualIID(iid, __uuidof(ID3D12Fence1));
    } else {
        return IsEqualIID(iid, __uuidof(ID3D12CommandAllocator));
    }
}

bool supports_iid(IUnknown* real, REFIID iid) {
    void* found = nullptr;
    const HRESULT hr = real->QueryInterface(iid, &found);
    if (FAILED(hr) || !found) return false;
    static_cast<IUnknown*>(found)->Release();
    return true;
}

// An interface the real object implements but the proxy does not model is refused where the PC runtime would answer:
// logged once per interface (the first 32 of them), so a title that stops after such a refusal shows what it asked
// for. Also reached from wrap_child, for the interface a title creates a queue or fence as.
void log_refused_iid(const char* kind, const IID& iid) {
    static SRWLOCK lock = SRWLOCK_INIT;
    static IID seen[32];
    static unsigned count = 0;
    AcquireSRWLockExclusive(&lock);
    bool known = false;
    for (unsigned i = 0; i < count && !known; ++i) known = IsEqualIID(seen[i], iid) != 0;
    const bool log = !known && count < std::size(seen);
    if (log) seen[count++] = iid;
    ReleaseSRWLockExclusive(&lock);
    if (!log) return;
    BT_INFO("d3d12_xs", "%s proxy refuses {%08lX-%04X-%04X-%02X%02X-%02X%02X%02X%02X%02X%02X}, which the real "
                 "object implements; E_NOINTERFACE\n",
                 kind, iid.Data1, iid.Data2, iid.Data3, iid.Data4[0], iid.Data4[1], iid.Data4[2], iid.Data4[3],
                 iid.Data4[4], iid.Data4[5], iid.Data4[6], iid.Data4[7]);
}

template <ChildKind K>
HRESULT child_query_interface(ChildProxy* self, const IID* riid, void** out) {
    note_child_slot<K>(0);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!riid) return E_POINTER;
    // Only what the proxy models, and of that only what the real object implements (ID3D12Fence1 is optional).
    if (!is_child_iid<K>(*riid)) {
        if (supports_iid(self->real, *riid)) log_refused_iid(child_kind_name<K>(), *riid);
        return E_NOINTERFACE;
    }
    if (!supports_iid(self->real, *riid)) return E_NOINTERFACE;
    *out = self;
    child_add_ref<K>(self);
    return S_OK;
}

// ID3D12DeviceChild::GetDevice hands back the Xbox-ABI device, not the real one. Without an output it is the real
// object's own answer (what the PC runtime returns for a null pointer).
template <ChildKind K>
HRESULT child_get_device(ChildProxy* self, const IID* riid, void** out) {
    note_child_slot<K>(7);
    if (out) *out = nullptr;  // _COM_Outptr_: NULL on every failure (bc59ef46)
    if (!riid) return E_POINTER;
    if (!out) {
        using Fn = HRESULT(WINAPI*)(IUnknown*, const IID*, void**);
        return reinterpret_cast<Fn>(self->real_vtable[7])(self->real, riid, nullptr);
    }
    if (!self->device) return E_NOINTERFACE;
    return proxy_query_interface(self->device, riid, out);
}

template <ChildKind K>
void** get_child_vtable();

template <ChildKind K>
bool is_child_proxy(const void* object) {
    return object && *reinterpret_cast<void* const*>(object) == reinterpret_cast<void*>(get_child_vtable<K>());
}

// The real object behind a heap, queue or fence proxy, or null when `object` is none of them.
IUnknown* proxy_real_object(const void* object) {
    if (!object) return nullptr;
    void* const vtable = *reinterpret_cast<void* const*>(object);
    if (vtable == reinterpret_cast<void*>(get_heap_vtable())) return static_cast<const HeapProxy*>(object)->real;
    if (vtable == reinterpret_cast<void*>(get_child_vtable<ChildKind::queue>()) ||
        vtable == reinterpret_cast<void*>(get_child_vtable<ChildKind::fence>()) ||
        vtable == reinterpret_cast<void*>(get_child_vtable<ChildKind::allocator>()))
        return static_cast<const ChildProxy*>(object)->real;
    return nullptr;
}

// `object` with a proxy replaced by its real object; anything else (a real object, null) unchanged.
std::uint64_t unwrap_object(std::uint64_t object) {
    IUnknown* real = proxy_real_object(reinterpret_cast<const void*>(object));
    return real ? reinterpret_cast<std::uint64_t>(real) : object;
}

// A copy of an array of interface pointers with every proxy replaced by its real object. Nothing here throws, since
// an exception must not leave a thunk for the title's code: up to 16 entries are kept inline (no allocation, which
// also suits a per-frame ExecuteCommandLists), a longer array is allocated with new (std::nothrow).
class UnwrappedArray {
public:
    // Copies `count` entries (a UINT in every PC prototype) of `objects`. False on allocation failure.
    bool fill(std::uint64_t objects, std::uint64_t count) {
        const auto n = static_cast<std::uint32_t>(count);
        if (!objects || !n) return true;
        std::uint64_t* copy = inline_;
        if (n > std::size(inline_)) {
            heap_.reset(new (std::nothrow) std::uint64_t[n]);
            if (!heap_) return false;
            copy = heap_.get();
        }
        const auto* in = reinterpret_cast<const std::uint64_t*>(objects);
        for (std::uint32_t i = 0; i < n; ++i) copy[i] = unwrap_object(in[i]);
        data_ = copy;
        return true;
    }
    // The copy to pass on, or 0 when there was no array (the caller's argument then goes on unchanged).
    std::uint64_t data() const { return reinterpret_cast<std::uint64_t>(data_); }

private:
    std::uint64_t inline_[16];
    std::unique_ptr<std::uint64_t[]> heap_;
    std::uint64_t* data_ = nullptr;
};

// The vtable read for a slot past a table faults in the reservation behind it; name the slot. Only reads the
// exception record and writes with WriteFile, so it is safe whatever the faulting thread holds.
template <ChildKind K>
void report_table_overrun(std::uintptr_t address) {
    using S = ChildStats<K>;
    const std::uintptr_t begin = S::table_begin.load(std::memory_order_acquire);
    const std::uintptr_t end = S::table_end.load(std::memory_order_acquire);
    const std::uintptr_t limit = S::region_end.load(std::memory_order_acquire);
    if (!end || address < end || address >= limit) return;
    S::overruns.fetch_add(1, std::memory_order_relaxed);
    char line[160];
    unsigned long long slot = (address - begin) / sizeof(void*);
    char digits[24];
    int d = 0;
    do {
        digits[d++] = static_cast<char>('0' + slot % 10);
        slot /= 10;
    } while (slot && d < 23);
    int n = 0;
    const auto put = [&](const char* text) {
        while (*text && n < static_cast<int>(sizeof(line)) - 1) line[n++] = *text++;
    };
    put("[rt] d3d12_xs: ");
    put(child_kind_name<K>());
    put(" slot ");
    while (d > 0 && n < static_cast<int>(sizeof(line)) - 1) line[n++] = digits[--d];
    put(" is past the proxy table; the vtable read faults\n");
    DWORD written = 0;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), line, static_cast<DWORD>(n), &written, nullptr);
}

LONG CALLBACK table_overrun_handler(EXCEPTION_POINTERS* info) {
    const EXCEPTION_RECORD* record = info ? info->ExceptionRecord : nullptr;
    if (record && record->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && record->NumberParameters >= 2) {
        const auto address = static_cast<std::uintptr_t>(record->ExceptionInformation[1]);
        report_table_overrun<ChildKind::queue>(address);
        report_table_overrun<ChildKind::fence>(address);
        report_table_overrun<ChildKind::allocator>(address);
    }
    return EXCEPTION_CONTINUE_SEARCH;  // diagnostics only: the fault goes on to the title's handlers or the crash
}

// The title's XMemAlloc (its __XMemAllocationHooks__ entry), set by gta6rt (set_title_xmem_alloc). Null otherwise.
std::atomic<void* (*)(std::size_t, std::uint64_t)> g_title_xmem_alloc{nullptr};


// ---- Frame events on the device (measured slots) ---------------------------------------------------------------
//
// Device slot 78 is SetFrameIntervalX(output, interval, latency, flags): the retail executable (RVA 0x247abd8) passes
// a null output, 0x8235 (33333 us, a 30 Hz period, from a table indexed by the display mode), latency 3 (or 2) and 0.
// Slot 79 is ScheduleFrameEventX(event, offset, reserved pointer, flags): event 0 with an offset (RVA 0x247abfc,
// right after slot 78) and event 2 with offset 0 (RVA 0x2478dea); four arguments as in docs/d3d12_vulkan.md 4.5.
// Both go to one device-wide FramePacer, the model the Xbox presentation core uses. The pacer only models the origin
// event (0); other events are recorded and accepted, logged once per value.
bootytrap::FramePacer& device_pacer() {
    static bootytrap::SteadyFrameClock clock;
    static bootytrap::FramePacer pacer(clock);
    return pacer;
}

// GetFrameStatisticsX(token, types, &count, statistics): the device pacer's origin, present and display times of the
// token, as the console's D3D12XBOX_FRAME_STATISTICS (56 bytes: the type, then a union aligned to 8) with
// QueryPerformanceCounter times. A requested type with no statistics is left out, as the docs describe for one that
// is not available yet; RENDER, INPUT, interval and power-scaling entries are never produced here (noted). S_OK with
// one or more entries, S_FALSE with none.
HRESULT xs_get_frame_statistics(std::uint64_t token, std::uint32_t types, UINT* count, std::uint8_t* out) {
    constexpr std::uint32_t kEvent = 0x2, kPresent = 0x1000, kDisplay = 0x10000;
    constexpr std::size_t kEntry = 56, kUnion = 8;
    if (!count) return E_INVALIDARG;
    // BOOTYTRAP_NO_FRAME_STATS=1: none available (S_FALSE), as before the statistics were answered
    static const bool none = [] {
        const char* v = std::getenv("BOOTYTRAP_NO_FRAME_STATS");
        return v && *v == '1';
    }();
    if (none) {
        *count = 0;
        return S_FALSE;
    }
    if (types & ~(kEvent | kPresent | kDisplay)) {
        const std::string key = "GetFrameStatisticsX types never produced: 0x" +
                                [&] { char t[16]; std::snprintf(t, sizeof(t), "%x", types & ~(kEvent | kPresent | kDisplay)); return std::string(t); }();
        const std::string line = "[rt] d3d12_xs: " + key + " (no render, input, interval or power-scaling timing here)";
        if (bootytrap::errors::note("d3d12_xs", key, line.c_str())) BT_INFO("d3d12_xs", "%s\n", line.c_str() + 15);
    }
    std::uint32_t mask = 0;
    if (types & kEvent) mask |= bootytrap::stat_frame_event;
    if (types & kPresent) mask |= bootytrap::stat_present;
    if (types & kDisplay) mask |= bootytrap::stat_display;
    bootytrap::FrameStatistic found[3];
    std::uint32_t n = 3;
    device_pacer().get_frame_statistics(token, mask, &n, found);
    if (!out) {
        *count = n;
        return n ? S_OK : S_FALSE;
    }
    LARGE_INTEGER qpc, frequency;
    QueryPerformanceCounter(&qpc);
    QueryPerformanceFrequency(&frequency);
    const std::uint64_t now_us = device_pacer().now_us();
    const auto to_qpc = [&](std::uint64_t us) {
        const double back = double(now_us > us ? now_us - us : 0) * double(frequency.QuadPart) / 1e6;
        return std::uint64_t(double(qpc.QuadPart) - back);
    };
    const UINT written = std::min<UINT>(n, *count);
    for (UINT i = 0; i < written; ++i) {
        std::uint8_t* e = out + i * kEntry;
        std::memset(e, 0, kEntry);
        const std::uint64_t t = to_qpc(found[i].time_us);
        const auto put64 = [&](std::size_t at, std::uint64_t v) { std::memcpy(e + kUnion + at, &v, 8); };
        std::uint32_t type;
        if (found[i].type == bootytrap::stat_frame_event) {  // EventType 0 (the origin), wait call, signal, return
            type = kEvent;
            put64(8, t), put64(16, t), put64(24, t);
        } else if (found[i].type == bootytrap::stat_present) {  // one plane, one view; call, queue, return, GPU
            type = kPresent;
            e[kUnion + 1] = 1, e[kUnion + 2] = 1;
            put64(8, t), put64(16, t), put64(24, t), put64(32, t);
            const std::uint16_t swap_mask = 1;
            std::memcpy(e + kUnion + 42, &swap_mask, 2);
        } else {  // vsync, flip, percent scanned
            type = kDisplay;
            put64(8, t), put64(16, t);
            std::memcpy(e + kUnion + 24, &found[i].percent_scanned, 4);
        }
        std::memcpy(e, &type, 4);
    }
    *count = written;
    return written ? S_OK : S_FALSE;
}

HRESULT xs_set_frame_interval(std::uint64_t output, std::uint32_t period_us, std::uint32_t latency,
                              std::uint32_t flags) {
    const HRESULT hr = HRESULT(device_pacer().set_frame_interval(period_us, latency, flags));
    static std::atomic<bool> shown{false};
    if (!shown.exchange(true)) {
        BT_INFO("d3d12_xs", "SetFrameIntervalX (slot 78) output 0x%llx period %u us latency %u flags "
                     "0x%x -> 0x%08lx\n", static_cast<unsigned long long>(output), period_us, latency, flags,
                     static_cast<unsigned long>(hr));
    }
    return hr;
}

HRESULT xs_schedule_frame_event(std::uint32_t event, std::uint32_t offset_us, std::uint64_t reserved,
                                std::uint32_t flags) {
    static std::atomic<std::uint32_t> seen{0};  // bit per event value below 32
    const std::uint32_t bit = event < 32 ? (1u << event) : 0u;
    const bool first = bit && !(seen.fetch_or(bit) & bit);
    HRESULT hr = S_OK;
    if (event == bootytrap::frame_event_origin) {
        hr = HRESULT(device_pacer().schedule_frame_event(event, offset_us, flags));
    }
    if (first || FAILED(hr)) {
        BT_INFO("d3d12_xs", "ScheduleFrameEventX (slot 79) event %u offset %u us reserved 0x%llx flags "
                     "0x%x -> 0x%08lx%s\n", event, offset_us, static_cast<unsigned long long>(reserved), flags,
                     static_cast<unsigned long>(hr),
                     event == bootytrap::frame_event_origin ? "" : " (not the origin event: recorded, not paced)");
    }
    return hr;
}

// ---- Console command-list probe (measurement only) -------------------------------------------------------------
//
// Device slot 73 with IID {c3827890-4024-474c-98cf-645b51dc4874} creates the console's command list (retail
// executable, RVA 0x2478b71: RDX = a 16-byte description, R8 = the slot 9 allocator, R9 = 0, then riid and the output
// on the stack). Its vtable is wider than any PC list (the first call after creation is slot 132) and its order past
// slot 26 is not the PC one (docs/d3d12_command_objects.md section 3.5a), so no slot is forwarded on a guess. Until
// the slots are mapped, slot 73 hands out this probe: every slot is a thunk that records the slot, the argument words
// and the caller, and returns 0 (S_OK for an HRESULT, nothing for void). That makes the title's recording run on with
// nothing drawn, which is what the measurement needs; a slot whose result the title uses (a pointer, a count) will
// still stop it, at a place the log names.
//
//   BOOTYTRAP_LIST_PROBE=stop   end the process (exit code 0x4C495354, "LIST") at the first call of a slot not seen
//                             before past IUnknown, after logging it: one new slot per run.
//   BOOTYTRAP_LIST_PROBE=off    slot 73 goes to the PC method as before.
// Logged per slot: the first 4 calls, then the 10th, 100th, 1000th, ... A summary of every slot's count is printed
// at process exit and every 4096 probe calls. Queue slot 10 (ExecuteCommandLists) drops probes from its array and
// logs them; with only probes in it, nothing reaches the real queue.
// The input layout a console pipeline was made with (slot 57/55), for RECTLIST draws (list slot 12).
bool console_pipeline_layout(void* pipeline, std::vector<D3D12_INPUT_ELEMENT_DESC>& out);
std::string pipeline_origin(void* pipeline);

bool diag_xmem_backing(std::uint64_t va, void*& section, std::uint64_t& offset);
bool diag_gpu_view_backing(std::uint64_t va, void*& section, std::uint64_t& offset);
void bvh_watch_bind(std::uint32_t list, void* pipeline, UINT param, std::uint64_t va);
void bvh_watch_dispatch(std::uint32_t list, void* pipeline);
void bvh_coherent_bind(void* pipeline, std::uint64_t va);
std::string describe_bvh_page(std::uint64_t gpu_va);
namespace list_probe {

// {c3827890-4024-474c-98cf-645b51dc4874}
constexpr GUID kConsoleListIid = {0xc3827890, 0x4024, 0x474c, {0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74}};
constexpr unsigned kSlots = 512;
constexpr DWORD kStopExitCode = 0x4C495354;

struct Probe {
    void** vtable;
    std::atomic<unsigned long> refs;
    unsigned id;
    // The title's inline command-buffer state lives in the list object: the write pointer at +0x18, the ends it is
    // compared with at +0x28 (draws) and +0x30 (state), flags at +0x140..+0x143, a register table at +0x144 and cached
    // pipeline words at +0x544 (RVAs 0x32520, 0xbfa70). All stay zero here, so no command fits inline and every one
    // reaches the list's methods.
    std::uint64_t title_fields[(0x1000 - 0x10) / 8];
    std::uint32_t desc[4];
    IID iid;  // the interface slot 73 was asked for; QueryInterface answers it too
    ID3D12GraphicsCommandList* real = nullptr;  // what the console methods are forwarded to (forward() below)
    bool open = false;                          // recording, so a Reset must close it first
    ID3D12GraphicsCommandList6* real6 = nullptr;  // `real` as GCL6, not counted (list6)
    // List lifecycle for the run summary: commands recorded since the last Reset, and whether an ExecuteCommandLists
    // took the list since (a list reset with commands it never executed dropped them)
    std::uint32_t recorded = 0;
    std::uint32_t recorded_work = 0;  // draws and dispatches among them
    bool executed = false;
    bool stop_here = false;  // BOOTYTRAP_STOP_AT=bvh: this list binds a bvh/ pipeline (stop_at_bvh)
    // DEBUG (BOOTYTRAP_LABEL_TRACE=1): label writes recorded since the last Reset, (address, value), and when the list
    // closed (ms, 0 while open), for the fork write that never reaches a submission
    std::vector<std::pair<std::uint64_t, std::uint64_t>> label_writes;
    long long closed_ms = 0;
    // Descriptor tables bound this time, with the descriptors their root parameter reaches: on submit they are copied
    // from the title-placed heap and the buffers their descriptors name are brought up to date.
    struct Table {
        std::uint32_t va;
        std::uint32_t count;
    };
    std::vector<Table> tables;
    // The table each root parameter has bound now, per bind point: its index in `tables` and the user SGPR its
    // pointer is in (a draw or dispatch raises that table's count to what the bound pipeline reads, table_reach).
    struct Bound {
        std::uint64_t params = 0;  // bit per root parameter with a table bound
        std::uint64_t set = 0;     // DEBUG: bit per root parameter set by any slot (table, constants, root view)
        std::array<std::uint32_t, 64> table{};
        std::array<std::uint32_t, 64> sgpr{};
    };
    Bound compute_bound, graphics_bound;
    // Slot 148's upload memory: blocks from d3d12::title_upload_block, bump-allocated, given back at Reset (the
    // window copies what a submission references at its submit, so the bytes are no longer needed by then).
    struct UploadBlock {
        std::uint8_t* base;
        std::size_t size;
    };
    std::vector<UploadBlock> upload_blocks;
    std::size_t upload_used = 0;  // in the last block
    std::uint64_t upload_last = 0, upload_last_bytes = 0;  // the last slot-148 allocation (geometry records)
    ID3D12CommandAllocator* allocator = nullptr;  // the one recorded into now: upload_blocks go back with its Reset
    ID3D12RootSignature* graphics_root = nullptr;  // the last slot 34
    ID3D12RootSignature* compute_root = nullptr;   // the last slot 33
    bool rect = false;                 // topology 0x11 (RECTLIST) is set
    bool force_z_order = false;        // SetPixelShaderDepthForceZOrderX(TRUE) is in effect
    void* pipeline = nullptr;          // the last SetPipelineState
    D3D12_VERTEX_BUFFER_VIEW vb0{};    // the vertex buffer in slot 0
    bool diag = false;                 // recorded during a frame the diagnostic run logs (src/diag_log.h)
    // render and depth targets a diag list bound with the subresource their view writes, snapshot at its Close
    std::vector<std::pair<ID3D12Resource*, UINT>> diag_targets;
    ID3D12Resource* diag_rt0 = nullptr;  // the render target in slot 0, snapshot after each draw (diag_snapshot_draw)
    UINT diag_rt0_sub = 0;
    std::array<std::pair<ID3D12Resource*, UINT>, 8> diag_rts{};  // every render target slot (BOOTYTRAP_CAPTURE_DRAW_RT)
    D3D12_INDEX_BUFFER_VIEW diag_ib{};   // the views small indexed draws print their vertices from
    D3D12_VERTEX_BUFFER_VIEW diag_vb0{};
    unsigned diag_draws = 0;             // draws this diag list recorded
    bool diag_steps = false;             // BOOTYTRAP_CAPTURE_STEPS matched a pipeline in this list
    unsigned diag_step_snaps = 0;
    bool snap_forced = false;            // BOOTYTRAP_SNAPSHOT_FIRST picked this list (snapshot_first)
    bool snap_only_hit = false;          // a BOOTYTRAP_CAPTURE_ONLY pipeline ran in this list
    std::vector<ID3D12Resource*> diag_images;          // images this diag list's steps read (references), snapshot at close
    std::unordered_set<std::uint64_t> diag_seen_images;  // their image addresses
    std::unordered_map<std::uint64_t, unsigned> diag_seen_tables;  // table VA -> the step that logged it
    unsigned diag_steps_done = 0;                      // draws and dispatches of this diag list so far
    std::unordered_set<std::uint64_t> diag_step_images;  // images snapshot before the current step (exact inputs)
    unsigned diag_exact_steps = 0;                     // steps given exact inputs (BOOTYTRAP_CAPTURE_EXACT_STEPS)
};

// The descriptors copied for a table `parameter` of `root` binds: what its ranges reach, and at least
// kMinTableDescriptors. A console shader reads its table at offsets compiled into it, past what the root signature
// declares (the UI and blit shaders read 4-6 descriptors from a table whose signature holds one CBV), and the arena is
// a mirror of the title's heap, so copying past a table's end is never wrong.
constexpr std::uint32_t kMinTableDescriptors = 64;
std::uint32_t table_count(ID3D12RootSignature* root, UINT parameter) {
    return std::max(d3d12::root_table_descriptors(root, parameter), kMinTableDescriptors);
}

// DEBUG (BOOTYTRAP_FIND_VA=<hex>): draws and dispatches whose bound tables hold a buffer descriptor covering that
// address, or whose root views start at most 64 KiB below it: the pipeline, list, table and slot, the first 64
// different (pipeline, place) pairs. Hunts the GPU writer of the sky constants' NaNs (sp304: no CPU write).
std::uint64_t find_va_target() {
    static const std::uint64_t va = [] {
        const char* v = std::getenv("BOOTYTRAP_FIND_VA");
        return v ? std::strtoull(v, nullptr, 16) : 0ull;
    }();
    return va;
}

void find_va_report(Probe* self, const std::string& where) {
    static std::mutex mutex;
    static std::unordered_set<std::string> told;
    const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
    {
        std::lock_guard lock(mutex);
        const std::string key = name + where.substr(0, where.find(" 0x"));
        if (told.size() >= 256 || !told.insert(key).second) return;
    }
    BT_INFO("find va", "L%u %s: %s\n", self->id, where.c_str(), name.substr(0, 160).c_str());
}

void find_va_root_view(Probe* self, const char* kind, std::uint64_t param, std::uint64_t view) {
    const std::uint64_t target = find_va_target();
    if (!target || view > target || target - view >= 0x10000) return;
    char where[96];
    std::snprintf(where, sizeof(where), "root %s [%llu] = 0x%llx (+0x%llx)", kind, (unsigned long long)param,
                  (unsigned long long)view, (unsigned long long)(target - view));
    find_va_report(self, where);
}

void find_va_tables(Probe* self, const Probe::Bound& bound) {
    const std::uint64_t target = find_va_target();
    if (!target || !self->pipeline) return;
    std::vector<std::uint32_t> words;
    for (std::uint64_t m = bound.params; m; m &= m - 1) {
        const unsigned p = unsigned(std::countr_zero(m));
        const auto& t = self->tables[bound.table[p]];
        // Both views: the placed heap's title memory (what the GPU reads where the heap is bound to its slab pages)
        // and the arena copy (a heap not on a slab, copied per submit)
        const std::size_t n = std::size_t(t.count) * d3d12::descriptor_size / 4;
        words.assign(2 * n, 0);
        std::uint64_t heap_va = 0, heap_bytes = 0;
        const void* title = nullptr;
        if (!d3d12::diag_read_placed_title(t.va, words.data(), n * 4, &heap_va, &heap_bytes, &title)) {
            // Not in a placed heap: the title's memory at the table's VA, a descriptor at a time (a 2 KiB read that
            // runs into an unreadable page fails whole)
            for (std::size_t d = 0; d < n; d += d3d12::descriptor_size / 4) {
                SIZE_T got = 0;
                if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(std::uintptr_t(t.va) + d * 4),
                                       words.data() + d, d3d12::descriptor_size, &got))
                    break;
            }
        }
        const bool arena = d3d12::diag_read_arena(t.va, words.data() + n, n * 4);
        static std::atomic<int> checked{0};
        if (checked.fetch_add(1) < 6) {
            const auto title_words = std::count_if(words.begin(), words.begin() + n, [](std::uint32_t w) { return w; });
            const auto arena_words = std::count_if(words.begin() + n, words.end(), [](std::uint32_t w) { return w; });
            BT_INFO("find va", "self-check: L%u table [%u] 0x%x x%u: placed heap %s (heap 0x%llx), %lld nonzero title "
                    "words, arena %s with %lld\n", self->id, p, t.va, t.count, title ? "yes" : "no",
                    (unsigned long long)heap_va, (long long)title_words, arena ? "read" : "not readable",
                    (long long)arena_words);
        }
        for (std::size_t at = 0; at + 4 <= words.size(); at += 4) {
            const std::uint64_t base = words[at] | (std::uint64_t(words[at + 1] & 0xffff) << 32);
            const std::uint32_t stride = (words[at + 1] >> 16) & 0x3fff, records = words[at + 2];
            const std::uint64_t size = stride ? std::uint64_t(records) * stride : records;
            // A real V#: a range under 256 MiB, and DST_SEL/format bits that are not a float (UI constants of 1.0f
            // read as V#s with gigantic ranges, sp307)
            if (!base || !words[at + 3] || size > (256u << 20) || (words[at + 3] & 0xff800000u) == 0x3f800000u ||
                target < base || target - base >= size)
                continue;
            char where[128];
            std::snprintf(where, sizeof(where), "table [%u] (s%u) 0x%x +0x%zx%s: V# 0x%llx stride %u records %u dst_sel %08x",
                          p, bound.sgpr[p], t.va, (at % n) * 4, at >= n ? " (arena)" : " (title)", (unsigned long long)base, stride, records, words[at + 3]);
            find_va_report(self, where);
        }
        // T#s (sampled or storage images) whose memory holds the address: an image's first 64 MiB from its base
        for (std::size_t at = 0; at + 8 <= words.size(); at += 8) {
            bootytrap::gfx10::ImageWords tsharp{};
            std::copy(words.begin() + std::ptrdiff_t(at), words.begin() + std::ptrdiff_t(at) + 8, tsharp.begin());
            bootytrap::gfx10::Image image{};
            if (!bootytrap::gfx10::decode(tsharp, image) || !image.address || target < image.address ||
                target - image.address >= (64u << 20))
                continue;
            char where[160];
            std::snprintf(where, sizeof(where), "table [%u] (s%u) 0x%x +0x%zx%s: T# 0x%llx format %u %ux%u type %u",
                          p, bound.sgpr[p], t.va, (at % n) * 4, at >= n ? " (arena)" : " (title)",
                          (unsigned long long)image.address, image.format, image.width, image.height,
                          unsigned(image.type));
            find_va_report(self, where);
        }
    }
}

ID3D12Resource* diag_target(std::uint64_t handle);

// BOOTYTRAP_FIND_VA: a render target bound by OMSetRenderTargets whose memory (its title VA) holds the address
void find_va_targets(Probe* self, UINT count, const std::uint64_t* handles, BOOL single) {
    const std::uint64_t target = find_va_target();
    if (!target || !handles) return;
    for (UINT i = 0; i < count; ++i) {
        const std::uint64_t h = single ? handles[0] + i * d3d12::descriptor_size : handles[i];
        ID3D12Resource* r = diag_target(h);
        if (!r) continue;
        const std::uint64_t va = r->GetGPUVirtualAddress();
        if (!va || target < va || target - va >= (64u << 20)) continue;
        const D3D12_RESOURCE_DESC d = r->GetDesc();
        char where[160];
        std::snprintf(where, sizeof(where), "RENDER TARGET %u = 0x%llx %llux%u format %d", i, (unsigned long long)va,
                      (unsigned long long)d.Width, d.Height, int(d.Format));
        find_va_report(self, where);
    }
}

// At a draw or dispatch: each bound table is copied at least as far as the bound pipeline's shaders read it at fixed
// offsets (the index's table_extents), for a shader reading past kMinTableDescriptors. Raised only: draws this list
// does not see (forwarded slots) may read the same table, so the fallback stays the floor.
void table_reach(Probe* self, const Probe::Bound& bound) {
    if (!self->pipeline) return;
    find_va_tables(self, bound);
    std::array<std::int32_t, 32> extents{};
    if (!d3d12::pipeline_table_extents(self->pipeline, extents)) return;
    {   // DEBUG: a table the pipeline reads through a user SGPR no bound table fills (sp72: s6 never written, the
        // shader indexed a table at address 0 and the GPU faulted). Once per pipeline.
        const bool compute = &bound == &self->compute_bound;
        const unsigned base = compute ? 4 : 8;
        for (unsigned r = base; r < extents.size(); ++r) {
            if (!extents[r]) continue;
            bool filled = false;
            for (std::uint64_t m = bound.params; m && !filled; m &= m - 1)
                filled = bound.sgpr[std::countr_zero(m)] == r;
            if (filled) continue;
            static std::mutex mutex;
            static std::unordered_set<void*> told;
            {
                std::lock_guard lock(mutex);
                if (told.size() > 64 || !told.insert(self->pipeline).second) break;
            }
            BT_WARN("console list", "%s pipeline %p (%s) reads a table through s%u (%d bytes), which no bound table "
                    "fills; parameters set 0x%llx; root signature %s\n", compute ? "compute" : "graphics",
                    self->pipeline, bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline)).c_str(), r, extents[r],
                    (unsigned long long)bound.set,
                    d3d12::root_signature_summary(compute ? self->compute_root : self->graphics_root, compute).c_str());
            break;
        }
    }
    if (!bound.params) return;
    for (std::uint64_t m = bound.params; m; m &= m - 1) {
        const unsigned p = unsigned(std::countr_zero(m));
        const std::uint32_t sgpr = bound.sgpr[p];
        if (sgpr >= extents.size() || extents[sgpr] <= 0) continue;
        const std::uint32_t need = (std::uint32_t(extents[sgpr]) + d3d12::descriptor_size - 1) / d3d12::descriptor_size;
        auto& t = self->tables[bound.table[p]];
        t.count = std::max(t.count, need);
    }
}

// DEBUG (BOOTYTRAP_CAPTURE_DISPATCH, see VulkanQueue::capture_and_stop): the first time a dispatch of the captured
// pipeline is recorded, the game code on the recording thread's stack (words in the executable's text range, nearest
// first). The pass that dispatched it is a caller of the shared Dispatch helper the call site names (FUN_1402951a0).
void trace_captured_dispatch(Probe* self) {
    static const std::string prefix = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_DISPATCH");
        std::string p = v ? v : "";
        return p.substr(0, p.find('@'));
    }();
    static std::atomic<bool> done{false};
    if (prefix.empty() || !self->pipeline || done.load(std::memory_order_relaxed)) return;
    if (bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline)).rfind(prefix, 0) != 0)
        return;
    if (done.exchange(true)) return;
    volatile std::uint64_t marker = 0;
    const auto* sp = reinterpret_cast<const std::uint64_t*>(const_cast<std::uint64_t*>(&marker));
    std::string frames;
    for (int i = 0, found = 0; i < 2048 && found < 16; ++i) {
        const std::uint64_t w = sp[i];
        if (w < 0x140001000ull || w >= 0x146000000ull) continue;
        char one[24];
        std::snprintf(one, sizeof(one), " 0x%llx", (unsigned long long)w);
        frames += one;
        ++found;
    }
    BT_WARN("capture", "dispatch of %s recorded on list %u; game code on the stack:%s\n", prefix.c_str(), self->id,
            frames.c_str());
}

void bind_table(Probe* self, Probe::Bound& bound, ID3D12RootSignature* root, UINT parameter, std::uint32_t va,
                bool compute) {
    self->tables.push_back({va, table_count(root, parameter)});
    if (parameter >= 64) return;
    bound.params |= std::uint64_t(1) << parameter;
    bound.set |= std::uint64_t(1) << parameter;
    bound.table[parameter] = std::uint32_t(self->tables.size() - 1);
    bound.sgpr[parameter] = d3d12::root_table_user_sgpr(root, parameter, compute);
}

static_assert(offsetof(Probe, title_fields) == 0x10 && sizeof(Probe) >= 0x1000, "the title's fields come first");

enum class Mode { log, stop, off };

Mode mode() {
    static const Mode m = [] {
        char value[16] = {};
        const DWORD n = GetEnvironmentVariableA("BOOTYTRAP_LIST_PROBE", value, sizeof(value));
        if (n == 0 || n >= sizeof(value)) return Mode::log;
        if (_stricmp(value, "stop") == 0) return Mode::stop;
        if (_stricmp(value, "off") == 0) return Mode::off;
        return Mode::log;
    }();
    return m;
}

std::atomic<std::uint64_t> g_hits[kSlots];
thread_local const void* t_caller = nullptr;  // the title's call site of the slot being forwarded (label trace)
std::atomic<std::uint64_t> g_total{0};
std::atomic<unsigned> g_next_id{0};

void** get_vtable();

bool is_probe(const void* object) {
    return object && *reinterpret_cast<void* const*>(object) == reinterpret_cast<void*>(get_vtable());
}

// "base+0xRVA" for an address inside a mapped image (the loader maps each image as one allocation), else the address.
void format_caller(const void* address, char* out, std::size_t size) {
    MEMORY_BASIC_INFORMATION info{};
    if (address && VirtualQuery(address, &info, sizeof(info)) == sizeof(info) && info.AllocationBase) {
        std::snprintf(out, size, "%p+0x%llx", info.AllocationBase,
                      static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(address) -
                                                      reinterpret_cast<std::uintptr_t>(info.AllocationBase)));
    } else {
        std::snprintf(out, size, "%p", address);
    }
}

void print_summary(const char* when) {
    std::string line;
    char item[40];
    for (unsigned s = 0; s < kSlots; ++s) {
        const std::uint64_t n = g_hits[s].load(std::memory_order_relaxed);
        if (!n) continue;
        std::snprintf(item, sizeof(item), " %u:%llu", s, static_cast<unsigned long long>(n));
        line += item;
    }
    BT_INFO("list-probe", "summary (%s, %llu calls, %u lists): slot:count%s", when,
                 static_cast<unsigned long long>(g_total.load(std::memory_order_relaxed)),
                 g_next_id.load(std::memory_order_relaxed), line.c_str());
    std::fflush(stderr);
}

bool should_log(std::uint64_t n) {
    if (n <= 4) return true;
    while (n % 10 == 0) n /= 10;
    return n == 1;
}

// BOOTYTRAP_LIST_TRACE=<first>,<count>: every list call whose global sequence number is in that window is logged,
// so whole frames can be read in order.
bool in_trace_window(std::uint64_t total) {
    static const std::pair<std::uint64_t, std::uint64_t> window = [] {
        char value[64] = {};
        std::uint64_t first = 0, count = 0;
        if (GetEnvironmentVariableA("BOOTYTRAP_LIST_TRACE", value, sizeof(value)))
            std::sscanf(value, "%llu,%llu", reinterpret_cast<unsigned long long*>(&first),
                        reinterpret_cast<unsigned long long*>(&count));
        return std::pair{first, count};
    }();
    return window.second && total >= window.first && total < window.first + window.second;
}

void record(unsigned slot, const Probe* self, const std::uint64_t (&a)[8], const void* caller) {
    const std::uint64_t n = g_hits[slot].fetch_add(1, std::memory_order_relaxed) + 1;
    const std::uint64_t total = g_total.fetch_add(1, std::memory_order_relaxed) + 1;
    if (in_trace_window(total)) {
        char where[48];
        format_caller(caller, where, sizeof(where));
        BT_INFO("list-trace",
                     "#%llu list %u slot %u from %s args 0x%llx 0x%llx 0x%llx | 0x%llx 0x%llx 0x%llx "
                     "0x%llx 0x%llx",
                     static_cast<unsigned long long>(total), is_probe(self) ? self->id : ~0u, slot, where,
                     static_cast<unsigned long long>(a[0]), static_cast<unsigned long long>(a[1]),
                     static_cast<unsigned long long>(a[2]), static_cast<unsigned long long>(a[3]),
                     static_cast<unsigned long long>(a[4]), static_cast<unsigned long long>(a[5]),
                     static_cast<unsigned long long>(a[6]), static_cast<unsigned long long>(a[7]));
    } else if (should_log(n)) {
        char where[48];
        format_caller(caller, where, sizeof(where));
        BT_INFO("list-probe", "list %u slot %u (+0x%x) call %llu from %s args 0x%llx 0x%llx 0x%llx "
                     "| stack 0x%llx 0x%llx 0x%llx 0x%llx 0x%llx\n",
                     is_probe(self) ? self->id : ~0u, slot, slot * 8u, static_cast<unsigned long long>(n), where,
                     static_cast<unsigned long long>(a[0]), static_cast<unsigned long long>(a[1]),
                     static_cast<unsigned long long>(a[2]), static_cast<unsigned long long>(a[3]),
                     static_cast<unsigned long long>(a[4]), static_cast<unsigned long long>(a[5]),
                     static_cast<unsigned long long>(a[6]), static_cast<unsigned long long>(a[7]));
    }
    if (total % 4096 == 0) print_summary("periodic");
    if (n == 1 && slot > 2 && mode() == Mode::stop) {
        print_summary("stop at a new slot");
        TerminateProcess(GetCurrentProcess(), kStopExitCode);
    }
}

// The console list's methods, by slot, on the PC list behind the probe. The full map is the Ghidra struct
// /bootytrap/XboxCommandList_vtbl: the PC order up to 58 (the queries at 28-30, the root bindings four slots later),
// console methods from 59 with two inserted before ExecuteIndirect (61), then the PC versions 1-6 from 107. The
// barriers (26, 146) are full barriers, the waits (73, 74) hold the queue's later work on the CPU until the label holds, CopyMemoryX (62) is a GPU copy by
// address, and console states (75, 101, 126, 131, 132, 142) are dropped.
// ---- the diagnostic run: command lists of the selected frames, call by call ----

struct DiagDump {
    ID3D12Resource* resource;  // a reference
    std::string name;
    std::uint64_t due;  // the present count at which it is read back
    // A render or depth target's snapshot, copied by its list (diag_snapshot_targets) into the capture's readback
    // arena at footprint.Offset: the target as that list left it, read back on the CPU without waiting for the queue.
    ID3D12Resource* readback = nullptr;  // the arena (diag_arena), not a reference
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint{};
    UINT rows = 0;
    UINT64 row_bytes = 0;
    UINT width = 0, height = 0;  // a cropped snapshot's size (0: the whole resource)
    std::string when = "snapshot at the list's end";
    // The capture pool (diag_pool_*): the list that records the copy, and the fence value its submission signals
    // (0 until submitted); the readback's bytes, counted against BOOTYTRAP_CAPTURE_POOL_MB until written
    unsigned list = 0;
    std::uint64_t submitted = 0;
    std::uint64_t bytes = 0;
};

// Writes a snapshot's bytes (tightly packed rows) to `file` and summarises them as diag_dump_resource does.
bool diag_write_snapshot(const DiagDump& d, const std::string& file, std::string& summary) {
    void* mapped = nullptr;
    // The last row is not padded to the pitch: a range of pitch x rows ends past a cropped snapshot's buffer.
    const D3D12_RANGE read{0, SIZE_T(d.footprint.Offset + SIZE_T(d.footprint.Footprint.RowPitch) * (d.rows - 1) + d.row_bytes)};
    if (FAILED(d.readback->Map(0, &read, &mapped)) || !mapped) {
        summary = "snapshot could not be mapped";
        return false;
    }
    std::vector<std::uint8_t> bytes(std::size_t(d.row_bytes * d.rows));
    for (UINT r = 0; r < d.rows; ++r)
        std::memcpy(bytes.data() + r * d.row_bytes,
                    static_cast<const std::uint8_t*>(mapped) + d.footprint.Offset + std::size_t(r) * d.footprint.Footprint.RowPitch,
                    std::size_t(d.row_bytes));
    const D3D12_RANGE none{0, 0};
    d.readback->Unmap(0, &none);
    std::uint64_t sum = 1469598103934665603ull, nonzero = 0;
    for (const std::uint8_t b : bytes) {
        sum = (sum ^ b) * 1099511628211ull;
        nonzero += b != 0;
    }
    const D3D12_RESOURCE_DESC desc = d.resource->GetDesc();
    const std::size_t texel =
        std::max<std::size_t>(1, std::size_t(d.row_bytes / std::max<UINT64>(1, d.width ? d.width : desc.Width)));
    bool uniform = true;
    for (std::size_t i = texel; i < bytes.size() && uniform; i += texel)
        uniform = std::memcmp(bytes.data(), bytes.data() + i, texel) == 0;
    if (std::FILE* f = std::fopen(file.c_str(), "wb")) {
        std::fwrite(bytes.data(), 1, bytes.size(), f);
        std::fclose(f);
    }
    std::string first;
    for (std::size_t i = 0; i < std::min<std::size_t>(texel, 16) && i < bytes.size(); ++i) {
        char b[4];
        std::snprintf(b, sizeof(b), "%02x", bytes[i]);
        first += b;
    }
    char text[320];
    std::snprintf(text, sizeof(text),
                  "%llux%u format %u row %llu rows %u: checksum %016llx, %.1f%% nonzero bytes, %s (first texel %s), %s",
                  (unsigned long long)(d.width ? d.width : desc.Width), d.width ? d.height : desc.Height,
                  unsigned(desc.Format), (unsigned long long)d.row_bytes,
                  d.rows, (unsigned long long)sum, bytes.empty() ? 0.0 : 100.0 * double(nonzero) / double(bytes.size()),
                  uniform ? "UNIFORM" : "varied", first.c_str(), d.when.c_str());
    summary = text;
    return true;
}
std::mutex g_diag_mutex;

std::vector<DiagDump> g_diag_dumps;

// The capture pool: readback snapshots are written as soon as the GPU has run the submission that holds their copies
// (a fence the queue signals after each ExecuteCommandLists with captured lists, diag_pool_submitted), and their
// range of the arena given back; a new snapshot waits for room while written-to-be snapshots are in flight, then is
// skipped. One readback buffer of BOOTYTRAP_CAPTURE_POOL_MB (default 1024), made at the first snapshot and kept,
// bounds the readback memory whatever the capture's size: sp326, sp329, sp330 ran out of memory holding every
// snapshot until three frames later, and sp337 with a buffer per snapshot, whose memory a release only queues for
// deletion (buffers host +3 GiB in 25 s with at most 1 GiB of snapshots counted).
ID3D12Fence* g_diag_pool_fence = nullptr;
std::uint64_t g_diag_pool_value = 0;
std::condition_variable g_diag_pool_cv;
std::uint64_t diag_pool_limit() {
    static const std::uint64_t limit = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_POOL_MB");
        return std::uint64_t(v ? std::strtoull(v, nullptr, 10) : 1024) << 20;
    }();
    return limit;
}

struct DiagArena {
    ID3D12Resource* buffer = nullptr;
    bool failed = false;
    std::map<std::uint64_t, std::uint64_t> free;  // offset -> bytes, coalesced
    std::uint64_t used = 0;
};
DiagArena g_diag_arena;  // g_diag_mutex

// With g_diag_mutex held: the first free range that fits, placement-aligned. ~0 when none does.
std::uint64_t diag_arena_take_locked(std::uint64_t bytes) {
    constexpr std::uint64_t align = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    bytes = (bytes + align - 1) / align * align;
    for (auto it = g_diag_arena.free.begin(); it != g_diag_arena.free.end(); ++it) {
        if (it->second < bytes) continue;
        const std::uint64_t offset = it->first, left = it->second - bytes;
        g_diag_arena.free.erase(it);
        if (left) g_diag_arena.free[offset + bytes] = left;
        g_diag_arena.used += bytes;
        return offset;
    }
    return ~0ull;
}

void diag_arena_give(std::uint64_t offset, std::uint64_t bytes) {
    constexpr std::uint64_t align = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    bytes = (bytes + align - 1) / align * align;
    {
        std::lock_guard lock(g_diag_mutex);
        auto it = g_diag_arena.free.emplace(offset, bytes).first;
        if (const auto next = std::next(it); next != g_diag_arena.free.end() && it->first + it->second == next->first) {
            it->second += next->second;
            g_diag_arena.free.erase(next);
        }
        if (it != g_diag_arena.free.begin())
            if (const auto previous = std::prev(it); previous->first + previous->second == it->first) {
                previous->second += it->second;
                g_diag_arena.free.erase(it);
            }
        g_diag_arena.used -= std::min(bytes, g_diag_arena.used);
    }
    g_diag_pool_cv.notify_all();
}

// A written snapshot: its arena range back, its resource released
void diag_snapshot_done(const DiagDump& d) {
    if (d.readback && d.bytes) diag_arena_give(d.footprint.Offset, d.bytes);
    d.resource->Release();
}

// A range of the arena for `bytes`, waiting while submitted snapshots are being written (up to
// BOOTYTRAP_CAPTURE_POOL_WAIT_S, default 10: a capture is slow anyway, a skipped snapshot is lost). ~0 when skipped.
std::uint64_t diag_arena_take(ID3D12Device* device, std::uint64_t bytes) {
    std::unique_lock lock(g_diag_mutex);
    if (!g_diag_arena.buffer && !g_diag_arena.failed) {
        D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC buffer{};
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        buffer.Width = diag_pool_limit();
        buffer.Height = 1;
        buffer.DepthOrArraySize = 1;
        buffer.MipLevels = 1;
        buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &buffer, D3D12_RESOURCE_STATE_COPY_DEST,
                                                      nullptr, IID_PPV_ARGS(&g_diag_arena.buffer)))) {
            g_diag_arena.free[0] = buffer.Width;
        } else {
            g_diag_arena.failed = true;
            BT_WARN("capture", "readback arena of %llu MiB not made: no snapshots\n",
                    (unsigned long long)(buffer.Width >> 20));
        }
    }
    if (!g_diag_arena.buffer || bytes > diag_pool_limit()) return ~0ull;
    const auto in_flight = [] {
        for (const DiagDump& x : g_diag_dumps)
            if (x.readback && x.submitted) return true;
        return false;
    };
    static const auto pool_wait = std::chrono::milliseconds([] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_POOL_WAIT_S");
        return std::int64_t((v ? std::atof(v) : 10.0) * 1000);
    }());
    std::uint64_t offset = ~0ull;
    g_diag_pool_cv.wait_for(lock, pool_wait, [&] {
        offset = diag_arena_take_locked(bytes);
        return offset != ~0ull || !in_flight();
    });
    return offset;
}

// Writes the readback snapshots whose submissions the GPU has finished, and frees their pool memory
void diag_pool_writer() {
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!g_diag_pool_fence) continue;
        const std::uint64_t done = g_diag_pool_fence->GetCompletedValue();
        std::vector<DiagDump> ready;
        {
            std::lock_guard lock(g_diag_mutex);
            for (auto it = g_diag_dumps.begin(); it != g_diag_dumps.end();)
                if (it->readback && it->submitted && it->submitted <= done) ready.push_back(*it), it = g_diag_dumps.erase(it);
                else ++it;
        }
        if (ready.empty()) continue;
        const std::string dir = bootytrap::diag::state().dir;
        for (const DiagDump& d : ready) {
            std::string summary;
            diag_write_snapshot(d, dir + "\\" + d.name + ".raw", summary);
            bootytrap::diag::log("DUMP %s: %s", d.name.c_str(), summary.c_str());
            diag_snapshot_done(d);
        }
    }
}

// After an ExecuteCommandLists that holds captured lists: the queue signals the pool fence, and those lists'
// snapshots wait for that value
void diag_pool_submitted(ID3D12CommandQueue* queue, const std::vector<unsigned>& lists) {
    if (!queue || lists.empty()) return;
    static std::mutex signal_mutex;
    std::lock_guard sl(signal_mutex);
    if (!g_diag_pool_fence) {
        // On the real device behind the Xbox proxy: the real queue cannot signal a proxy fence (sp332: "fence proxy
        // refuses ...", Signal failed, nothing was ever written)
        ID3D12Device* device = nullptr;
        if (FAILED(queue->GetDevice(IID_PPV_ARGS(&device))) || !device) return;
        ID3D12Device* real = rt::d3d12_xs::device_proxy_real_device(device);
        const HRESULT hr = (real ? real : device)->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_diag_pool_fence));
        device->Release();
        if (FAILED(hr)) BT_WARN("capture", "pool fence not created (0x%08lx): snapshots wait for the dump queue\n", (unsigned long)hr);
        if (FAILED(hr)) return;
        std::thread(diag_pool_writer).detach();
    }
    const std::uint64_t value = ++g_diag_pool_value;
    if (FAILED(queue->Signal(g_diag_pool_fence, value))) {
        static std::atomic<bool> told{false};
        if (!told.exchange(true)) BT_WARN("capture", "pool fence Signal failed: snapshots wait for the dump queue\n");
        return;
    }
    std::lock_guard lock(g_diag_mutex);
    for (DiagDump& d : g_diag_dumps)
        if (d.readback && !d.submitted && std::find(lists.begin(), lists.end(), d.list) != lists.end())
            d.submitted = value;
}
std::atomic<std::uint64_t> g_diag_draw_bytes{0};  // readback memory the current capture's draw snapshots took
std::vector<void*> g_diag_queued;  // resources queued for the current selected frame

std::string diag_resource(ID3D12Resource* r) {
    if (!r) return "null";
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    char text[128];
    std::snprintf(text, sizeof(text), "%p %s %llux%ux%u fmt %u mips %u flags 0x%x", static_cast<void*>(r),
                  d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? "buffer" : "texture",
                  (unsigned long long)d.Width, d.Height, unsigned(d.DepthOrArraySize), unsigned(d.Format), d.MipLevels,
                  unsigned(d.Flags));
    return text;
}

// BOOTYTRAP_CAPTURE_MB (default 1024): the readback memory one capture's title-texture dumps may take, and
// separately its target snapshots. Every target of two frames was more than the run's memory (sp278: host memory up
// 130-300 MB every 250 ms until the run was killed; sp283/sp285: 1.8 GB of snapshots, out of memory, nothing written)
std::uint64_t diag_capture_budget() {
    static const std::uint64_t budget = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_MB");
        return std::uint64_t(v && *v ? std::strtoull(v, nullptr, 10) : 1024) << 20;
    }();
    return budget;
}

void diag_queue_dump(ID3D12Resource* r, const char* kind) {
    if (!r) return;
    const std::uint64_t budget = diag_capture_budget();
    static std::uint64_t queued_bytes = 0;
    std::lock_guard lock(g_diag_mutex);
    for (void* q : g_diag_queued)
        if (q == r) return;
    if (g_diag_queued.empty()) queued_bytes = 0;  // a new capture
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    const std::uint64_t bytes = d.Width * std::max<std::uint64_t>(1, d.Height) *
                                std::max<std::uint64_t>(1, d.DepthOrArraySize) * 8;  // up to 8 bytes a texel
    if (queued_bytes + bytes > budget) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            BT_INFO("capture", "readbacks over BOOTYTRAP_CAPTURE_MB (%llu MiB): the remaining targets are not dumped\n",
                    (unsigned long long)(budget >> 20));
        return;
    }
    queued_bytes += bytes;
    g_diag_queued.push_back(r);
    r->AddRef();
    char name[96];
    std::snprintf(name, sizeof(name), "f%llu_%s_%p", (unsigned long long)bootytrap::diag::frame(), kind,
                  static_cast<void*>(r));
    g_diag_dumps.push_back({r, name, bootytrap::diag::frame() + 3});
}

ID3D12Resource* diag_target(std::uint64_t handle) {
    if (!handle) return nullptr;
    bootytrap::TargetView view{};
    std::memcpy(&view, reinterpret_cast<const void*>(handle), sizeof(view));
    return reinterpret_cast<ID3D12Resource*>(view.resource);
}

// The subresource a render or depth target view writes (mip + first layer x mips), and " mip M layer L" for the log
UINT diag_target_sub(std::uint64_t handle, std::string* text = nullptr) {
    if (!handle) return 0;
    bootytrap::TargetView view{};
    std::memcpy(&view, reinterpret_cast<const void*>(handle), sizeof(view));
    auto* r = reinterpret_cast<ID3D12Resource*>(view.resource);
    if (!r) return 0;
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    if (text) {
        char t[64];
        std::snprintf(t, sizeof(t), " view mip %u layer %u+%u", view.mip, view.first_layer, view.layer_count);
        *text = t;
    }
    const UINT layers = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : d.DepthOrArraySize;
    if (view.mip >= d.MipLevels || view.first_layer >= layers) return 0;
    return view.mip + view.first_layer * d.MipLevels;
}

ID3D12Resource* resource(std::uint64_t object);

void diag_call(Probe* self, unsigned slot, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3, std::uint64_t a4,
               std::uint64_t a5) {
    namespace dg = bootytrap::diag;
    switch (slot) {
    // Copies, so a capture shows what writes a resource besides draws and dispatches (the lit scene reached the HDR
    // target through a step the query tool could not see, sp331)
    case 15:
        dg::log("L%u COPY buffer %p +0x%llx <- %p +0x%llx, 0x%llx bytes", self->id, static_cast<void*>(resource(a1)),
                a2, static_cast<void*>(resource(a3)), a4, a5);
        break;
    case 16:
    case 85: {
        const auto* d = reinterpret_cast<const D3D12_TEXTURE_COPY_LOCATION*>(a1);
        const auto* src = reinterpret_cast<const D3D12_TEXTURE_COPY_LOCATION*>(a5);
        if (!d || !src) break;
        dg::log("L%u COPY region %p (%s %u) at %llu,%llu,%llu <- %p (%s %u)", self->id,
                static_cast<void*>(resource(reinterpret_cast<std::uint64_t>(d->pResource))),
                d->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? "footprint" : "sub",
                d->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? unsigned(d->PlacedFootprint.Footprint.Format)
                                                                    : d->SubresourceIndex,
                a2, a3, a4, static_cast<void*>(resource(reinterpret_cast<std::uint64_t>(src->pResource))),
                src->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? "footprint" : "sub",
                src->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT ? unsigned(src->PlacedFootprint.Footprint.Format)
                                                                      : src->SubresourceIndex);
        break;
    }
    case 17:
    case 86:
        dg::log("L%u COPY resource %p <- %p", self->id, static_cast<void*>(resource(a1)), static_cast<void*>(resource(a2)));
        break;
    case 19:
        dg::log("L%u COPY resolve %p sub %llu <- %p sub %llu", self->id, static_cast<void*>(resource(a1)), a2,
                static_cast<void*>(resource(a3)), a4);
        break;
    case 139: dg::log("L%u reset", self->id); break;
    case 9: dg::log("L%u close", self->id); break;
    case 12: dg::log("L%u DRAW %llu verts x %llu inst (first %llu)%s", self->id, a1, a2, a3, self->rect ? " RECTLIST" : ""); break;
    case 13: {
        dg::log("L%u DRAW INDEXED %llu idx x %llu inst (first index %llu, base vertex %lld)", self->id, a1, a2, a3,
                (long long)std::int32_t(a4));
        // DEBUG: a small draw's indices and vertices (sp26: Scaleform's 6-index mask quad drew a hollow frame).
        const auto& ib = self->diag_ib;
        const auto& vb = self->diag_vb0;
        if (a1 > 12 || !ib.BufferLocation || !vb.BufferLocation || !vb.StrideInBytes) break;
        const unsigned isize = ib.Format == DXGI_FORMAT_R32_UINT ? 4 : 2;
        if ((a3 + a1) * isize > ib.SizeInBytes) break;
        std::string text, gpu_text;
        for (std::uint64_t i = 0; i < a1; ++i) {
            std::uint32_t index = 0, gpu_index = 0;
            std::memcpy(&index, reinterpret_cast<const std::uint8_t*>(ib.BufferLocation) + (a3 + i) * isize, isize);
            char g[24];
            if (rt::d3d12::diag_read_arena(ib.BufferLocation + (a3 + i) * isize, &gpu_index, isize))
                std::snprintf(g, sizeof(g), " %u", gpu_index);
            else
                std::snprintf(g, sizeof(g), " ?");
            gpu_text += g;
            const std::uint64_t vertex = std::uint64_t(std::int64_t(index) + std::int32_t(a4));
            char b[48];
            std::snprintf(b, sizeof(b), " %u", index);
            text += b;
            if ((vertex + 1) * vb.StrideInBytes > vb.SizeInBytes) {
                dg::log("L%u   index %u: vertex past the buffer", self->id, index);
                continue;
            }
            const auto* w = reinterpret_cast<const std::uint32_t*>(vb.BufferLocation + vertex * vb.StrideInBytes);
            std::string words;
            for (unsigned k = 0; k < vb.StrideInBytes / 4 && k < 8; ++k) {
                float f;
                std::memcpy(&f, &w[k], 4);
                char c[40];
                std::snprintf(c, sizeof(c), " %08x(%g)", w[k], f);
                words += c;
            }
            std::uint32_t gpu[8] = {};
            const unsigned n = std::min(vb.StrideInBytes / 4, 8u);
            std::string gpu_words = " (no arena copy)";
            if (rt::d3d12::diag_read_arena(vb.BufferLocation + vertex * vb.StrideInBytes, gpu, n * 4)) {
                gpu_words = std::memcmp(gpu, w, n * 4) == 0 ? " (arena copy identical)" : " ARENA DIFFERS:";
                if (std::memcmp(gpu, w, n * 4) != 0)
                    for (unsigned k = 0; k < n; ++k) {
                        char c[16];
                        std::snprintf(c, sizeof(c), " %08x", gpu[k]);
                        gpu_words += c;
                    }
            }
            dg::log("L%u   vertex %llu:%s%s", self->id, (unsigned long long)vertex, words.c_str(), gpu_words.c_str());
        }
        dg::log("L%u   indices:%s; in the arena:%s", self->id, text.c_str(), gpu_text.c_str());
        break;
    }
    case 20: dg::log("L%u topology %llu", self->id, a1); break;
    case 21: {
        const auto* v = reinterpret_cast<const D3D12_VIEWPORT*>(a2);
        if (v) dg::log("L%u viewport %.0f,%.0f %.0fx%.0f depth %.2f..%.2f", self->id, v->TopLeftX, v->TopLeftY, v->Width,
                       v->Height, v->MinDepth, v->MaxDepth);
        break;
    }
    case 22: {
        const auto* r = reinterpret_cast<const D3D12_RECT*>(a2);
        if (r) dg::log("L%u scissor %ld,%ld..%ld,%ld", self->id, r->left, r->top, r->right, r->bottom);
        break;
    }
    case 23: dg::log("L%u blend factor", self->id); break;
    case 24: dg::log("L%u stencil ref %llu", self->id, a1); break;
    case 25: dg::log("L%u PIPELINE %p: %s", self->id, reinterpret_cast<void*>(a1), pipeline_origin(reinterpret_cast<void*>(a1)).c_str()); break;
    case 32: dg::log("L%u descriptor heaps x%llu", self->id, a1); break;
    case 34: dg::log("L%u root signature %p", self->id, reinterpret_cast<void*>(a1)); break;
    case 36:
        dg::log("L%u table [%llu] = 0x%llx (%u descriptors from root signature %p)", self->id, a1, a2 & 0xffffffffull,
                table_count(self->graphics_root, UINT(a1)), static_cast<void*>(self->graphics_root));
        break;
    case 40: {
        std::string values;
        const auto* v = reinterpret_cast<const std::uint32_t*>(a3);
        for (std::uint64_t i = 0; v && i < a2 && i < 16; ++i) {
            float f;
            std::memcpy(&f, &v[i], sizeof(f));
            char b[40];
            std::snprintf(b, sizeof(b), " 0x%08x(%g)", v[i], f);
            values += b;
        }
        dg::log("L%u constants [%llu] x%llu at %llu:%s", self->id, a1, a2, a4, values.c_str());
        break;
    }
    case 44: dg::log("L%u root CBV [%llu] = 0x%llx: %s", self->id, a1, a2, rt::d3d12::diag_describe_va(a2).c_str()); break;
    case 47: {
        const auto* v = reinterpret_cast<const D3D12_INDEX_BUFFER_VIEW*>(a1);
        self->diag_ib = v ? *v : D3D12_INDEX_BUFFER_VIEW{};
        if (v) dg::log("L%u index buffer 0x%llx size %u fmt %u: %s", self->id, (unsigned long long)v->BufferLocation,
                       v->SizeInBytes, unsigned(v->Format), v->BufferLocation ? rt::d3d12::diag_describe_va(v->BufferLocation).c_str() : "-");
        else dg::log("L%u index buffer null", self->id);
        break;
    }
    case 48:
        for (UINT i = 0; a3 && i < UINT(a2); ++i) {
            const auto& v = reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(a3)[i];
            if (a1 + i == 0) self->diag_vb0 = v;
            dg::log("L%u vertex buffer [%llu] 0x%llx stride %u size %u: %s", self->id, a1 + i,
                    (unsigned long long)v.BufferLocation, v.StrideInBytes, v.SizeInBytes,
                    v.BufferLocation ? rt::d3d12::diag_describe_va(v.BufferLocation).c_str() : "-");
        }
        break;
    case 50: {
        const auto* handles = reinterpret_cast<const std::uint64_t*>(a2);
        for (UINT i = 0; handles && i < UINT(a1); ++i) {
            const std::uint64_t h = BOOL(a3) ? handles[0] + i * rt::d3d12::descriptor_size : handles[i];
            ID3D12Resource* r = diag_target(h);
            std::string view;
            const UINT sub = diag_target_sub(h, &view);
            dg::log("L%u RENDER TARGET %u: %s%s", self->id, i, diag_resource(r).c_str(), view.c_str());
            if (i == 0) self->diag_rt0 = r, self->diag_rt0_sub = sub;
            if (i < 8) self->diag_rts[i] = {r, sub};
            const std::pair<ID3D12Resource*, UINT> key{r, sub};
            if (r && std::find(self->diag_targets.begin(), self->diag_targets.end(), key) == self->diag_targets.end())
                self->diag_targets.push_back(key);
        }
        for (UINT i = UINT(a1); i < 8; ++i) self->diag_rts[i] = {};
        if (!a1) self->diag_rt0 = nullptr;
        if (a4) {
            const std::uint64_t h = *reinterpret_cast<const std::uint64_t*>(a4);
            ID3D12Resource* r = diag_target(h);
            std::string view;
            const UINT sub = diag_target_sub(h, &view);
            dg::log("L%u DEPTH: %s%s", self->id, diag_resource(r).c_str(), view.c_str());
            const std::pair<ID3D12Resource*, UINT> key{r, sub};
            if (r && std::find(self->diag_targets.begin(), self->diag_targets.end(), key) == self->diag_targets.end())
                self->diag_targets.push_back(key);
        }
        break;
    }
    case 52: {
        const auto* c = reinterpret_cast<const float*>(a2);
        std::string view;
        diag_target_sub(a1, &view);
        dg::log("L%u slot 52 (ClearRenderTargetView) on %s%s color %.3f %.3f %.3f %.3f", self->id,
                diag_resource(diag_target(a1)).c_str(), view.c_str(), c ? c[0] : 0.f, c ? c[1] : 0.f, c ? c[2] : 0.f,
                c ? c[3] : 0.f);
        break;
    }
    case 71: dg::log("L%u label32 @0x%llx = 0x%llx", self->id, a1, a2); break;
    case 72: dg::log("L%u timestamp @0x%llx", self->id, a1); break;
    case 74: dg::log("L%u wait64 @0x%llx func %llu ref 0x%llx", self->id, a1, a2, a3); break;
    default:
        dg::log("L%u slot %u args 0x%llx 0x%llx 0x%llx 0x%llx 0x%llx", self->id, slot, a1, a2, a3, a4, a5);
        break;
    }
}

// The tables a selected frame's list bound: every descriptor of their first 16 slots, decoded, with what backs it.
void diag_tables(const Probe& probe) {
    namespace dg = bootytrap::diag;
    static std::mutex mutex;
    static std::uint64_t seen_frame = ~0ull;
    static std::vector<std::uint32_t> seen;
    std::lock_guard lock(mutex);
    if (seen_frame != dg::frame()) seen.clear(), seen_frame = dg::frame();
    for (const auto& [table, count] : probe.tables) {
        if (std::find(seen.begin(), seen.end(), table) != seen.end()) continue;
        seen.push_back(table);
        {  // DEBUG, uncommitted: both sides of the table's first 16 descriptors
            std::uint32_t arena[16 * 8] = {}, title[16 * 8] = {};
            const std::size_t bytes = 16 * rt::d3d12::descriptor_size;
            const bool have_arena = bytes <= sizeof(arena) && rt::d3d12::diag_read_arena(table, arena, bytes);
            std::uint64_t heap_va = 0, heap_bytes = 0;
            const void* title_base = nullptr;
            const bool placed = bytes <= sizeof(title) &&
                                rt::d3d12::diag_read_placed_title(table, title, bytes, &heap_va, &heap_bytes, &title_base);
            unsigned arena_nonzero = 0, title_nonzero = 0, differ = 0;
            for (std::size_t w = 0; w < bytes / 4; ++w) {
                arena_nonzero += arena[w] != 0;
                title_nonzero += title[w] != 0;
                differ += arena[w] != title[w];
            }
            std::string nonzero;  // DEBUG: which words of the 16 descriptors the title wrote
            for (std::size_t w = 0; w < bytes / 4; ++w)
                if (title[w]) nonzero += " " + std::to_string(w / 8) + "." + std::to_string(w % 8);
            dg::log("  table 0x%x: title nonzero words (descriptor.word):%s", table, nonzero.c_str());
            dg::log("  table 0x%x: arena %s, %u nonzero words; %s heap 0x%llx+0x%llx (title %p): %u nonzero words, %u differ;"
                    " title words %08x %08x %08x %08x %08x %08x %08x %08x",
                    table, have_arena ? "read" : "unreadable", arena_nonzero, placed ? "placed" : "NO placed",
                    (unsigned long long)heap_va, (unsigned long long)(table - heap_va), title_base, title_nonzero,
                    differ, title[0], title[1], title[2], title[3], title[4], title[5], title[6], title[7]);
        }
        for (unsigned i = 0; i < 16; ++i) {
            std::uint32_t w[8];
            if (!rt::d3d12::diag_read_arena(table + i * rt::d3d12::descriptor_size, w, sizeof(w))) break;
            if (!w[0] && !w[1] && !w[2] && !w[3]) continue;
            if ((w[3] >> 28) >= 8) {
                const std::uint64_t base = (std::uint64_t(w[0]) | std::uint64_t(w[1] & 0xff) << 32) << 8;
                const unsigned format = (w[1] >> 20) & 0x1ff;
                const unsigned width = ((w[1] >> 30) | ((w[2] & 0xfff) << 2)) + 1, height = ((w[2] >> 14) & 0x3fff) + 1;
                const int status = rt::d3d12::diag_tsharp_status(w);
                dg::log("  table 0x%x[%u] T# type %u fmt %u %ux%u base 0x%llx: %s", table, i, w[3] >> 28, format,
                        width, height, (unsigned long long)base,
                        status == 1 ? "registered image" : status == 0 ? "NOT REGISTERED (samples the zero fallback)" : "?");
            } else {
                const std::uint64_t base = std::uint64_t(w[0]) | std::uint64_t(w[1] & 0xffff) << 32;
                const unsigned stride = (w[1] >> 16) & 0x3fff;
                dg::log("  table 0x%x[%u] V# 0x%llx stride %u records %u: %s", table, i, (unsigned long long)base,
                        stride, w[2], rt::d3d12::diag_describe_va(base).c_str());
                float f[16] = {};  // DEBUG, uncommitted: what the GPU reads there (the arena at that VA)
                if (rt::d3d12::diag_read_arena(base, f, sizeof(f)))
                    dg::log("    data: %g %g %g %g | %g %g %g %g | %g %g %g %g | %g %g %g %g", f[0], f[1], f[2], f[3],
                            f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15]);
            }
        }
    }
}

void diag_queue_title_textures();

// Swizzled 3D and array title textures with no console layout here (make_title_texture copies them as linear): each
// capture writes their bytes as the first fill read them (the title releases the pages later: sp288 faulted reading
// them at the capture), raw_title_<va>_<w>x<h>x<d>_f<format>_m<mips>_s<swizzle>_<bytes>.bin, for working the layout
// out offline.
struct UnlaidTitle {
    std::uint64_t va, size;
    D3D12_RESOURCE_DESC desc;
    std::uint32_t swizzle;
    std::shared_ptr<const std::vector<std::uint8_t>> bytes;  // from the first fill
};
std::mutex g_unlaid_mutex;
std::vector<UnlaidTitle> g_unlaid_titles;

void note_unlaid_title_bytes(std::uint64_t va, const std::uint8_t* bytes, std::uint64_t size) {
    std::lock_guard lock(g_unlaid_mutex);
    for (UnlaidTitle& t : g_unlaid_titles)
        if (t.va == va && !t.bytes)
            t.bytes = std::make_shared<const std::vector<std::uint8_t>>(
                bytes, bytes + std::min<std::uint64_t>(size, 64ull << 20));
}

void diag_write_unlaid_titles(const std::string& dir) {
    std::vector<UnlaidTitle> titles;
    {
        std::lock_guard lock(g_unlaid_mutex);
        titles = g_unlaid_titles;
    }
    for (const UnlaidTitle& t : titles) {
        char name[200];
        std::snprintf(name, sizeof(name), "raw_title_%llx_%llux%ux%u_f%u_m%u_s%u_%llu.bin", (unsigned long long)t.va,
                      (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.DepthOrArraySize),
                      unsigned(t.desc.Format), unsigned(t.desc.MipLevels), t.swizzle, (unsigned long long)t.size);
        if (!t.bytes) {
            bootytrap::diag::log("RAW %s: not filled yet", name);
            continue;
        }
        if (FILE* f = std::fopen((dir + "\\" + name).c_str(), "wb")) {
            std::fwrite(t.bytes->data(), 1, t.bytes->size(), f);
            std::fclose(f);
        }
        bootytrap::diag::log("RAW %s written", name);
    }
}

// DEBUG, uncommitted: the 1.0.2.1 executable's movie manager (FUN_143a1ac50): instances at 0x149165b98, 0x940
// bytes each, their count at 0x149187418; per instance the player (+8), active (+0x694), request (+0x698, the movie
// name at +0x100 in it) and the player's state byte (+0x1c4).
// DEBUG, uncommitted: the image lookup behind Scaleform's img:// URLs (FUN_141a2fed0 in 1.0.2.1). An image id is a
// 64-bit key in a hash map (buckets 0x14ab42f18, bucket count 0x14ab42f20, 16-byte entries at 0x14ab42f08: key, slot,
// next), the slot an entry of the store at 0x14ab42e88 (+0x38 entries, +0x40 entry size, +0x60 occupancy bitmap; the
// entry's first qword the dictionary), and a dictionary +0x20 sorted name hashes, +0x28 count, +0x30 textures. Every
// read goes through ReadProcessMemory: a fault would reach the title's crash handler.
template <typename T>
bool peek(std::uint64_t at, T& out) {
    SIZE_T got = 0;
    return at && ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(at), &out, sizeof(T), &got) &&
           got == sizeof(T);
}
std::vector<std::uint64_t> g_logo_objects, g_logo_records;
void diag_image_store() {
    constexpr std::uint64_t kLogo = 0xbc02a0000ull, kViewBegin = 0x7800E0000ull, kViewEnd = 0x7800E0000ull + (24ull << 30);
    std::uint64_t buckets = 0, entries = 0, store_entries = 0, bitmap = 0;
    std::uint32_t bucket_count = 0, stride = 0;
    if (!peek(0x14ab42f18ull, buckets) || !peek(0x14ab42f20ull, bucket_count) || !peek(0x14ab42f08ull, entries) ||
        !peek(0x14ab42e88ull + 0x38, store_entries) || !peek(0x14ab42e88ull + 0x40, stride) ||
        !peek(0x14ab42e88ull + 0x60, bitmap) || bucket_count > (1u << 24)) {
        BT_DEBUG("image store", "unreadable\n");
        return;
    }
    unsigned keys = 0, no_slot = 0, unoccupied = 0, unloaded = 0, loaded = 0, gpu_view_textures = 0;
    for (std::uint32_t b = 0; b < bucket_count; ++b) {
        std::uint32_t index = 0;
        if (!peek(buckets + b * 4ull, index)) break;
        for (int guard = 0; index != 0xffffffffu && guard < 4096; ++guard) {
            std::uint64_t key = 0;
            std::uint32_t slot = 0, next = 0;
            const std::uint64_t e = entries + std::uint64_t(index) * 16;
            if (!peek(e, key) || !peek(e + 8, slot) || !peek(e + 12, next)) break;
            ++keys;
            index = next;
            slot &= 0x3fffff;
            if (slot == 0x3fffff) {
                ++no_slot;
                continue;
            }
            std::uint8_t bits = 0;
            if (!peek(bitmap + (slot >> 3), bits) || !((bits >> (slot & 7)) & 1)) {
                ++unoccupied;
                continue;
            }
            std::uint64_t dict = 0;
            if (!peek(store_entries + std::uint64_t(slot) * stride, dict) || !dict) {
                ++unloaded;
                continue;
            }
            ++loaded;
            std::uint16_t count = 0;
            std::uint64_t textures = 0, hashes = 0;
            if (!peek(dict + 0x28, count) || !peek(dict + 0x30, textures) || !peek(dict + 0x20, hashes)) continue;
            for (unsigned t = 0; t < count && t < 4096; ++t) {
                std::uint64_t tex = 0;
                std::uint32_t name = 0;
                if (!peek(textures + t * 8ull, tex) || !tex) continue;
                peek(hashes + t * 4ull, name);
                std::uint64_t words[64] = {};
                SIZE_T got = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(tex), words, sizeof(words), &got);
                static int layouts = 0;  // the first textures' first 0x100 bytes, to learn the layout
                if (layouts < 4 && got >= 0x100) {
                    ++layouts;
                    std::string text;
                    char word[24];
                    for (unsigned w = 0; w < 32; ++w) {
                        std::snprintf(word, sizeof(word), "%s%llx", w % 4 ? " " : " | ", (unsigned long long)words[w]);
                        text += word;
                    }
                    BT_DEBUG("image store", "texture %p (dictionary %p #%u):%s\n", (void*)tex, (void*)dict,
                                 t, text.c_str());
                }
                // A full address, or one shifted right by 8 in a 32-bit word (an image descriptor's base).
                const auto* dwords = reinterpret_cast<const std::uint32_t*>(words);
                for (unsigned w = 0; w < got / 4; ++w) {
                    std::uint64_t va = 0;
                    if (w % 2 == 0 && w + 1 < got / 4) {
                        const std::uint64_t q = words[w / 2] & ~0xffull;
                        if (q >= kViewBegin && q < kViewEnd) va = q;
                    }
                    if (!va && dwords[w] >= (kViewBegin >> 8) && dwords[w] < (kViewEnd >> 8))
                        va = std::uint64_t(dwords[w]) << 8;
                    if (!va) continue;
                    ++gpu_view_textures;
                    const bool logo = (va & ~0xffffull) == kLogo;
                    if (logo || gpu_view_textures <= 6)
                        BT_DEBUG("image store", "id 0x%llx slot %u dictionary %p texture %u name 0x%08x at "
                                     "%p +0x%x -> 0x%llx%s\n", (unsigned long long)key, slot, (void*)dict, t, name,
                                     (void*)tex, w * 4, (unsigned long long)va, logo ? "  <== the logo" : "");
                    break;
                }
            }
        }
    }
    {  // the logo's texture object anywhere in committed memory below 64 GiB: +0x18 holds its data address
        static bool scanned = false;
        static ULONGLONG first = GetTickCount64();
        if (!scanned && GetTickCount64() - first > 75000) {
            scanned = true;
            std::vector<std::uint64_t> buffer(1 << 17);
            std::uint64_t hits = 0;
            for (std::uint64_t at = 0x10000; at < (64ull << 30);) {
                MEMORY_BASIC_INFORMATION mbi{};
                if (!VirtualQuery(reinterpret_cast<void*>(at), &mbi, sizeof(mbi))) break;
                const std::uint64_t base = reinterpret_cast<std::uint64_t>(mbi.BaseAddress), end = base + mbi.RegionSize;
                if (mbi.State == MEM_COMMIT && !(mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) && mbi.RegionSize < (8ull << 30))
                    for (std::uint64_t p = base; p < end; p += buffer.size() * 8) {
                        SIZE_T got = 0;
                        const std::size_t want = std::size_t(std::min<std::uint64_t>(buffer.size() * 8, end - p));
                        if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(p), buffer.data(), want, &got))
                            continue;
                        for (std::size_t i = 0; i + 4 < got / 8; ++i) {  // texture objects with data in the GPU-only view
                            static unsigned textures_seen = 0;
                            if (buffer[i] == 0x1461ecdb0ull && buffer[i + 3] >= kViewBegin && buffer[i + 3] < kViewEnd)
                                ++textures_seen;
                            if (buffer[i] == 0x1461ecdb0ull && (buffer[i + 3] & ~0xffffull) == kLogo) {
                                g_logo_objects.push_back(p + i * 8);
                                BT_DEBUG("image store", "texture object %p: %llx %llx data 0x%llx%s\n",
                                             (void*)(p + i * 8), (unsigned long long)buffer[i + 1],
                                             (unsigned long long)buffer[i + 2], (unsigned long long)buffer[i + 3],
                                             (buffer[i + 3] & ~0xffffull) == kLogo ? "  <== the logo" : "");
                            }
                            if (p + 8 * buffer.size() >= end && i + 5 >= got / 8 && base == 0)
                                BT_DEBUG("image store", "%u GPU-view texture objects\n", textures_seen);
                        }
                        for (std::size_t i = 0; i < got / 8; ++i) {
                            if (buffer[i] != kLogo || hits >= 12) continue;
                            ++hits;
                            const std::uint64_t object = p + i * 8 - 0x18;
                            if (mbi.AllocationBase != reinterpret_cast<void*>(0x101900000ull)) g_logo_records.push_back(object);
                            std::uint64_t head[16] = {};
                            SIZE_T n = 0;
                            ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(object), head, sizeof(head), &n);
                            BT_DEBUG("image store", "logo address at %p (region %p+0x%llx, type 0x%lx): "
                                         "%llx %llx %llx %llx %llx %llx %llx %llx\n", (void*)(p + i * 8),
                                         mbi.AllocationBase, (unsigned long long)(p + i * 8 - base), mbi.Type,
                                         (unsigned long long)head[0], (unsigned long long)head[1],
                                         (unsigned long long)head[2], (unsigned long long)head[3],
                                         (unsigned long long)head[4], (unsigned long long)head[5],
                                         (unsigned long long)head[6], (unsigned long long)head[7]);
                            // who points at that object: a dictionary's texture array
                            for (std::uint64_t q = base; q < end && hits < 12; q += buffer.size() * 8) {
                                std::vector<std::uint64_t> b2(buffer.size());
                                SIZE_T g2 = 0;
                                const std::size_t w2 = std::size_t(std::min<std::uint64_t>(b2.size() * 8, end - q));
                                if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(q), b2.data(), w2, &g2))
                                    continue;
                                for (std::size_t j = 0; j < g2 / 8; ++j)
                                    if (b2[j] == object)
                                        BT_DEBUG("image store", "  object %p is named at %p\n", (void*)object,
                                                     (void*)(q + j * 8));
                            }
                        }
                    }
                if (end <= at) break;
                at = end;
            }
            for (const std::uint64_t record : g_logo_records) {  // the allocator record: dump what it points at
                std::uint64_t rec[8] = {};
                SIZE_T n = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(record), rec, sizeof(rec), &n);
                for (int f = 1; f < 8; ++f) {
                    const std::uint64_t target = rec[f];
                    if (target < 0x10000 || target >= (64ull << 30) || (target & 7)) continue;
                    std::uint64_t obj[32] = {};
                    SIZE_T got = 0;
                    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(target), obj, sizeof(obj), &got)) continue;
                    std::string text;
                    char word[40];
                    for (unsigned w = 0; w < got / 8; ++w) {
                        const bool image = obj[w] >= 0x140000000ull && obj[w] < 0x14b000000ull;
                        std::snprintf(word, sizeof(word), "%s%llx%s", w % 4 ? " " : " | ", (unsigned long long)obj[w], image ? "*" : "");
                        text += word;
                    }
                    BT_DEBUG("image store", "record %p field %d -> %p:%s\n", (void*)record, f, (void*)target, text.c_str());
                }
            }
            {  // the record's second address against the GPU view's page: the same physical page?
                for (const std::uint64_t record : g_logo_records) {
                    std::uint64_t rec[6] = {};
                    SIZE_T n = 0;
                    ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(record), rec, sizeof(rec), &n);
                    const std::uint64_t cpu = rec[5], gpu = rec[3];
                    MEMORY_BASIC_INFORMATION m{};
                    VirtualQuery(reinterpret_cast<void*>(cpu), &m, sizeof(m));
                    void* cpu_section = nullptr;
                    std::uint64_t cpu_offset = 0;
                    const bool cpu_mapped = diag_xmem_backing(cpu, cpu_section, cpu_offset);
                    std::pair<void*, std::uint64_t> gpu_backing{nullptr, 0};
                    diag_gpu_view_backing(gpu, gpu_backing.first, gpu_backing.second);
                    BT_DEBUG("image store", "page 0x%llx (GPU view: section %p +0x%llx) vs 0x%llx (state 0x%lx "
                                 "type 0x%lx protect 0x%lx, allocation %p; XMem: %s section %p +0x%llx)\n",
                                 (unsigned long long)gpu, gpu_backing.first, (unsigned long long)gpu_backing.second,
                                 (unsigned long long)cpu, m.State, m.Type, m.Protect, m.AllocationBase,
                                 cpu_mapped ? "mapped" : "not mapped", cpu_section, (unsigned long long)cpu_offset);
                }
            }
            BT_DEBUG("image store", "logo scan done, %llu hit(s), %zu logo texture object(s)\n",
                         (unsigned long long)hits, g_logo_objects.size());
            for (const std::uint64_t object : g_logo_objects) {  // who names the object: its dictionary's texture array
                std::uint64_t head[14] = {};
                SIZE_T n = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(object), head, sizeof(head), &n);
                BT_DEBUG("image store", "logo object %p: %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx %llx\n",
                             (void*)object, (unsigned long long)head[0], (unsigned long long)head[1], (unsigned long long)head[2],
                             (unsigned long long)head[3], (unsigned long long)head[4], (unsigned long long)head[5],
                             (unsigned long long)head[6], (unsigned long long)head[7], (unsigned long long)head[8],
                             (unsigned long long)head[9], (unsigned long long)head[10], (unsigned long long)head[11],
                             (unsigned long long)head[12], (unsigned long long)head[13]);
                MEMORY_BASIC_INFORMATION mbi{};
                VirtualQuery(reinterpret_cast<void*>(object), &mbi, sizeof(mbi));
                const std::uint64_t rb = reinterpret_cast<std::uint64_t>(mbi.AllocationBase);
                for (std::uint64_t q = rb; q < rb + (256ull << 20);) {
                    MEMORY_BASIC_INFORMATION m2{};
                    if (!VirtualQuery(reinterpret_cast<void*>(q), &m2, sizeof(m2)) || m2.AllocationBase != mbi.AllocationBase) break;
                    const std::uint64_t e2 = reinterpret_cast<std::uint64_t>(m2.BaseAddress) + m2.RegionSize;
                    if (m2.State == MEM_COMMIT)
                        for (std::uint64_t r = q; r < e2; r += buffer.size() * 8) {
                            SIZE_T g = 0;
                            const std::size_t w = std::size_t(std::min<std::uint64_t>(buffer.size() * 8, e2 - r));
                            if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(r), buffer.data(), w, &g)) continue;
                            for (std::size_t j = 0; j < g / 8; ++j) {
                                if (buffer[j] != object) continue;
                                // a dictionary's array: the dictionary has the array pointer at +0x30
                                const std::uint64_t at = r + j * 8;
                                BT_DEBUG("image store", "  named at %p\n", (void*)at);
                            }
                        }
                    q = e2;
                }
            }
            // raw store entries of every slot, grouped by their non-pointer fields
            std::map<std::string, std::pair<unsigned, unsigned>> patterns;
            for (std::uint32_t slot = 0; slot < 4096; ++slot) {
                std::uint8_t bits = 0;
                if (!peek(bitmap + (slot >> 3), bits) || !((bits >> (slot & 7)) & 1)) continue;
                std::uint8_t raw[64] = {};
                SIZE_T n = 0;
                ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(store_entries + std::uint64_t(slot) * stride),
                                  raw, std::min<std::uint32_t>(stride, 64), &n);
                std::string key;
                char hex[4];
                for (std::uint32_t b = 8; b < std::min<std::uint32_t>(stride, 64); ++b) {
                    std::snprintf(hex, sizeof(hex), "%02x", raw[b]);
                    key += hex;
                }
                std::uint64_t obj = 0;
                std::memcpy(&obj, raw, 8);
                auto& pt = patterns[std::string(obj ? "L " : "- ") + key];
                if (!pt.first++) pt.second = slot;
            }
            BT_DEBUG("image store", "entry size %u, %zu patterns\n", stride, patterns.size());
            unsigned shown = 0;
            for (const auto& [k, v] : patterns)
                if (shown++ < 40) BT_DEBUG("image store", "  %4u x %s (e.g. slot %u)\n", v.first, k.c_str(), v.second);
        }
    }
    BT_DEBUG("image store", "%u ids: %u without a slot, %u slots unoccupied, %u dictionaries not loaded, "
                 "%u loaded; %u textures in the GPU-only view\n", keys, no_slot, unoccupied, unloaded, loaded,
                 gpu_view_textures);
}

void diag_movies() {
    namespace dg = bootytrap::diag;
    const int count = *reinterpret_cast<const volatile int*>(0x149187418ull);
    dg::log("MOVIES count %d", count);
    for (int i = 0; i < count && i < 8; ++i) {
        const auto* m = reinterpret_cast<const std::uint8_t*>(0x149165b98ull + std::uint64_t(i) * 0x940);
        std::uint64_t player = 0;
        std::memcpy(&player, m + 8, 8);
        char name[65] = {};
        std::memcpy(name, m + 0x698 + 0x100, 64);
        for (char& c : name) if (c && (c < 32 || c > 126)) c = '?';
        int f5f4 = 0;
        std::memcpy(&f5f4, m + 0x5f4, 4);
        dg::log("  movie %d: player 0x%llx active %u name \"%s\" +0x5f4 %d +0x520 %u +0x50e %u +0x5f0 %u state %d", i,
                (unsigned long long)player, m[0x694], name, f5f4, unsigned(*reinterpret_cast<const std::uint16_t*>(m + 0x520)),
                m[0x50e], m[0x5f0], player ? int(*reinterpret_cast<const std::uint8_t*>(player + 0x1c4)) : -1);
    }
}

bool g_diag_titles_dumped = false;  // this diagnostic run's or capture's title textures are queued
// BOOTYTRAP_CAPTURE_TEXTURES=<N> (1 or "on": 256): a capture also dumps the N largest live title textures
bool diag_title_textures_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_TEXTURES");
        return v && *v && *v != '0';
    }();
    return on;
}

// At each present: the dumps that are due are read back and summarised; F11 starts a capture of the next two frames
// (bootytrap::diag::begin_capture), whose folder closes once their dumps are written.
void diag_capture_key() {
    namespace dg = bootytrap::diag;
    static bool down = false;
    // F11 is watched every 10 ms on its own thread and a press latched until the next present takes it: read only
    // at presents, a tap at 1-2 fps fell between them and had to be held or spammed (sp323)
    static std::atomic<bool> latched{false};
    static const bool watcher = [] {
        std::thread([] {
            bool was = false;
            for (;;) {
                const bool now = (GetAsyncKeyState(VK_F11) & 0x8000) != 0;
                if (now && !was) {
                    latched.store(true, std::memory_order_relaxed);
                    BT_INFO("capture", "F11 down (frame %llu)\n", (unsigned long long)bootytrap::diag::frame());
                }
                was = now;
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }).detach();
        return true;
    }();
    (void)watcher;
    bool pressed = latched.exchange(false, std::memory_order_relaxed);
    // BOOTYTRAP_CAPTURE_AT=<seconds>: one capture that many seconds after the first present, as if F11 were pressed.
    static const ULONGLONG first_present = GetTickCount64();
    static const double capture_at = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_AT");
        return v ? std::atof(v) : -1.0;
    }();
    static bool timed_done = false;
    if (!timed_done && capture_at >= 0 && double(GetTickCount64() - first_present) / 1000.0 >= capture_at) {
        timed_done = true;
        pressed = true;
        down = false;
    }
    if (pressed && !down) {
        const std::uint64_t first = dg::frame() + 1;
        if (dg::begin_capture(first)) {
            g_diag_titles_dumped = false;
            g_diag_draw_bytes = 0;
            BT_INFO("capture", "frames %llu and %llu into %s\n", (unsigned long long)first,
                         (unsigned long long)first + 1, dg::state().dir.c_str());
        } else {
            BT_INFO("capture", "not started (no BOOTYTRAP_CAPTURE_DIR, or one still open)\n");
        }
    }
    down = pressed;
}

std::atomic<int> g_diag_dumps_pending{0};

// BOOTYTRAP_CAPTURE_HOLD_S: seconds the present thread holds after a capture's last frame before writing what is left
// (default 0: the capture pool writes snapshots as their submissions finish)
double capture_hold_s() {
    static const double hold = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_HOLD_S");
        return v ? std::atof(v) : 0.0;
    }();
    return hold;
}

void diag_after_present() {
    diag_capture_key();
    // Once the capture's last frame is presented, this thread holds BOOTYTRAP_CAPTURE_HOLD_S (default 5) seconds for
    // the GPU to finish the captured lists, then writes their readback snapshots here and releases them before the
    // game records another frame: frames after the capture kept allocating on top of gigabytes of snapshots and the
    // runs went out of memory before anything was written (sp326, sp329). Snapshots without a readback buffer (a
    // resource read on the queue) stay with the dump queue, which can wait on the title.
    {
        namespace dg = bootytrap::diag;
        static std::uint64_t held_for = ~0ull;
        const auto& frames = dg::state().frames;
        if (capture_hold_s() > 0 && dg::state().capture_end && !frames.empty() && dg::frame() == frames.back() + 1 &&
            held_for != frames.back()) {
            held_for = frames.back();
            const double hold_s = capture_hold_s();
            BT_INFO("capture", "holding %.1f s for the GPU, then writing the snapshots\n", hold_s);
            std::this_thread::sleep_for(std::chrono::milliseconds(std::int64_t(hold_s * 1000)));
            std::vector<DiagDump> ready;
            {
                std::lock_guard lock(g_diag_mutex);
                for (auto it = g_diag_dumps.begin(); it != g_diag_dumps.end();)
                    if (it->readback) ready.push_back(*it), it = g_diag_dumps.erase(it);
                    else ++it;
            }
            const std::string dir = dg::state().dir;
            for (const DiagDump& d : ready) {
                std::string summary;
                diag_write_snapshot(d, dir + "\\" + d.name + ".raw", summary);
                dg::log("DUMP %s: %s", d.name.c_str(), summary.c_str());
                diag_snapshot_done(d);
            }
            BT_INFO("capture", "%zu snapshots written, the game continues\n", ready.size());
        }
    }
    if (bootytrap::diag::end_capture_if_done(g_diag_dumps_pending.load() != 0)) {
        BT_INFO("capture", "complete\n");
        // BOOTYTRAP_CAPTURE_EXIT=1: the run ends with its first capture.
        if (const char* v = std::getenv("BOOTYTRAP_CAPTURE_EXIT"); v && *v == '1') {
            BT_INFO("capture", "exiting (BOOTYTRAP_CAPTURE_EXIT=1)\n");
            std::fflush(stderr);
            TerminateProcess(GetCurrentProcess(), 0);
        }
    }
    if constexpr (BT_DEBUG_ON) {  // BOOTYTRAP_DIAG_IMAGES=1: the image store, every 15 s
        static const bool images = [] {
            const char* v = std::getenv("BOOTYTRAP_DIAG_IMAGES");
            return v && *v == '1';
        }();
        static ULONGLONG last = GetTickCount64();
        if (images && GetTickCount64() - last >= 15000) {
            last = GetTickCount64();
            diag_image_store();
        }
    }
    namespace dg = bootytrap::diag;
    if (!dg::on()) return;
    if (dg::frame() % 300 == 0) diag_movies();
    std::vector<DiagDump> due;
    {
        std::lock_guard lock(g_diag_mutex);
        const std::uint64_t now = dg::frame();
        if (!dg::selected(now)) g_diag_queued.clear();
        static std::string unlaid_dir;
        if (dg::selected(now) && unlaid_dir != dg::state().dir) {
            unlaid_dir = dg::state().dir;
            g_diag_mutex.unlock();
            diag_write_unlaid_titles(unlaid_dir);
            g_diag_mutex.lock();
        }
        if (dg::selected(now) && !g_diag_titles_dumped && diag_title_textures_wanted()) {
            g_diag_titles_dumped = true;
            g_diag_mutex.unlock();
            diag_queue_title_textures();
            g_diag_mutex.lock();
        }
        // A snapshot in the arena waits for its list's submission while the pool fence works (its range is reused once
        // written), 30 presents at most: a list that is never executed
        for (auto it = g_diag_dumps.begin(); it != g_diag_dumps.end();)
            if (it->due <= now && (!it->readback || (!it->submitted && (!g_diag_pool_fence || now >= it->due + 30))))
                due.push_back(*it), it = g_diag_dumps.erase(it);
            else
                ++it;
    }
    // Read back on a worker: a GPU texture's readback waits for the queue, and the queue can be waiting on a fence the
    // title signals only after this present returns (a capture in play hung the title at the first render target).
    if (due.empty()) return;
    g_diag_dumps_pending += int(due.size());
    std::thread([due = std::move(due), dir = dg::state().dir] {
        for (const DiagDump& d : due) {
            std::string summary;
            if (d.readback)
                diag_write_snapshot(d, dir + "\\" + d.name + ".raw", summary);
            else
                rt::d3d12::diag_dump_resource(d.resource, dir + "\\" + d.name + ".raw", summary);
            dg::log("DUMP %s: %s", d.name.c_str(), summary.c_str());
            diag_snapshot_done(d);
            --g_diag_dumps_pending;
        }
    }).detach();
}

// A captured list's render and depth targets as it leaves them: each copied into a readback buffer by the list itself
// (its last commands), read and written by the dump queue a few presents later. A readback of the target itself
// after the frame would show it much later, cleared or drawn over by then.
// Subresource 0 of `resource` copied by the list into a readback buffer here (so it shows the resource as it is at this
// point of the list), read back and written by the dump queue a few presents later as <name>.raw. `budget` names the
// byte budget it counts against: the capture's (BOOTYTRAP_CAPTURE_MB) or the step inputs' (BOOTYTRAP_CAPTURE_INPUTS_MB).
// False when it was skipped.
bool diag_snapshot_resource(Probe* self, ID3D12GraphicsCommandList* l, ID3D12Resource* resource, const std::string& name,
                            const char* when, bool inputs_budget, UINT sub = 0) {
    const D3D12_RESOURCE_DESC desc = resource->GetDesc();
    if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) return false;
    ID3D12Device* device = nullptr;
    if (FAILED(resource->GetDevice(IID_PPV_ARGS(&device))) || !device) return false;
    DiagDump d{};
    UINT64 total = 0;
    device->GetCopyableFootprints(&desc, sub, 1, 0, &d.footprint, &d.rows, &d.row_bytes, &total);
    if (sub) d.width = d.footprint.Footprint.Width, d.height = d.footprint.Footprint.Height;
    // The capture's snapshot memory (diag_capture_budget, or the inputs' own): later snapshots are skipped and named in
    // the log
    bool room = true;
    {
        static std::uint64_t used[2] = {0, 0}, capture[2] = {~0ull, ~0ull};
        static const std::uint64_t inputs_budget_bytes = [] {
            const char* v = std::getenv("BOOTYTRAP_CAPTURE_INPUTS_MB");
            return std::uint64_t(v ? std::strtoull(v, nullptr, 10) : 4096) << 20;
        }();
        const int k = inputs_budget ? 1 : 0;
        const auto& frames = bootytrap::diag::state().frames;
        const std::uint64_t first = frames.empty() ? 0 : frames.front();
        std::lock_guard lock(g_diag_mutex);
        if (capture[k] != first) capture[k] = first, used[k] = 0;
        room = used[k] + total <= (inputs_budget ? inputs_budget_bytes : diag_capture_budget());
        if (room) used[k] += total;
    }
    if (!room) {
        bootytrap::diag::log("SKIP L%u %s: %llu bytes over BOOTYTRAP_CAPTURE_%s", self->id, name.c_str(),
                             (unsigned long long)total, inputs_budget ? "INPUTS_MB" : "MB");
        device->Release();
        return false;
    }
    const std::uint64_t offset = total ? diag_arena_take(device, total) : ~0ull;
    device->Release();
    if (offset == ~0ull) {
        bootytrap::diag::log("SKIP L%u %s: %llu bytes, BOOTYTRAP_CAPTURE_POOL_MB full", self->id, name.c_str(),
                             (unsigned long long)total);
        return false;
    }
    d.readback = g_diag_arena.buffer;
    d.footprint.Offset = offset;
    d.list = self->id;
    d.bytes = total;
    D3D12_TEXTURE_COPY_LOCATION dst{d.readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint = d.footprint;
    D3D12_TEXTURE_COPY_LOCATION src{resource, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    src.SubresourceIndex = sub;
    l->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    resource->AddRef();
    d.resource = resource;
    d.name = name;
    d.when = when;
    d.due = bootytrap::diag::frame() + 3;
    std::lock_guard lock(g_diag_mutex);
    g_diag_dumps.push_back(std::move(d));
    return true;
}

// BOOTYTRAP_CAPTURE_ONLY=<part of a pipeline name>[,...]: image snapshots (list-end targets and images, step inputs)
// only in lists where such a pipeline runs, the inputs from its first draw or dispatch on; the log stays complete.
// The pool fills with the lists recorded first before the frame's submit can drain it (sp339, sp340: the post chain's
// scene image skipped every time).
const std::vector<std::string>& capture_only_parts() {
    static const std::vector<std::string> parts = [] {
        std::vector<std::string> out;
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_ONLY");
        for (std::string rest = v ? v : ""; !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    return parts;
}

bool diag_snap_allowed(const Probe* self) { return capture_only_parts().empty() || self->snap_only_hit; }

// The indirect argument and count ranges ExecuteIndirect reads in BOOTYTRAP_CAPTURE_ONLY lists, any frame: a captured
// list whose tables name one (the pass writing a filtered pass's draw counts) is captured too
std::mutex g_capture_watch_mutex;
std::vector<std::pair<std::uint64_t, std::uint64_t>> g_capture_watch;  // [begin, end) VAs

void capture_watch_add(std::uint64_t va, std::uint64_t bytes) {
    if (!va || !bytes) return;
    std::lock_guard lock(g_capture_watch_mutex);
    for (const auto& [b, e] : g_capture_watch)
        if (b == va && e == va + bytes) return;
    if (g_capture_watch.size() < 4096) g_capture_watch.emplace_back(va, va + bytes);
}

bool capture_watched(std::uint64_t base, std::uint64_t size) {
    std::lock_guard lock(g_capture_watch_mutex);
    for (const auto& [b, e] : g_capture_watch)
        if (b < base + size && base < e) return true;
    return false;
}

// `bytes` of a buffer from `offset`, copied by the list into the readback arena here (as diag_snapshot_resource does
// for images); written as <name>.raw
bool diag_snapshot_buffer(Probe* self, ID3D12GraphicsCommandList* l, ID3D12Resource* buffer, std::uint64_t offset,
                          std::uint64_t bytes, const std::string& name, const char* when) {
    if (!buffer || !bytes) return false;
    const D3D12_RESOURCE_DESC desc = buffer->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || offset >= desc.Width) return false;
    bytes = std::min<std::uint64_t>(bytes, desc.Width - offset);
    ID3D12Device* device = nullptr;
    if (FAILED(buffer->GetDevice(IID_PPV_ARGS(&device))) || !device) return false;
    const std::uint64_t at = diag_arena_take(device, bytes);
    device->Release();
    if (at == ~0ull) {
        bootytrap::diag::log("SKIP L%u %s: %llu bytes, BOOTYTRAP_CAPTURE_POOL_MB full", self->id, name.c_str(),
                             (unsigned long long)bytes);
        return false;
    }
    DiagDump d{};
    d.readback = g_diag_arena.buffer;
    d.footprint.Offset = at;
    d.footprint.Footprint.RowPitch = UINT(bytes);
    d.rows = 1;
    d.row_bytes = bytes;
    d.width = UINT(bytes);
    d.height = 1;
    d.list = self->id;
    d.bytes = bytes;
    l->CopyBufferRegion(d.readback, at, buffer, offset, bytes);
    buffer->AddRef();
    d.resource = buffer;
    d.name = name;
    d.when = when;
    d.due = bootytrap::diag::frame() + 3;
    std::lock_guard lock(g_diag_mutex);
    g_diag_dumps.push_back(std::move(d));
    return true;
}

void diag_snapshot_targets(Probe* self, ID3D12GraphicsCommandList* l) {
    if (!diag_snap_allowed(self)) {
        for (ID3D12Resource* image : self->diag_images) image->Release();
        self->diag_images.clear();
        self->diag_seen_images.clear();
        self->diag_targets.clear();
        return;
    }
    for (const auto& [target, sub] : self->diag_targets) {
        const bool depth = (target->GetDesc().Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0;
        char name[96];
        std::snprintf(name, sizeof(name), "f%llu_L%u_%s_%p%s", (unsigned long long)bootytrap::diag::frame(), self->id,
                      depth ? "ds" : "rt", static_cast<void*>(target), sub ? ("_s" + std::to_string(sub)).c_str() : "");
        diag_snapshot_resource(self, l, target, name, "snapshot at the list's end", false, sub);
    }
    // The images the list's steps read (diag_step_inputs), as the list leaves them: a compute's outputs among them
    for (ID3D12Resource* image : self->diag_images) {
        char name[96];
        std::snprintf(name, sizeof(name), "f%llu_L%u_end_img_%p", (unsigned long long)bootytrap::diag::frame(),
                      self->id, static_cast<void*>(image));
        diag_snapshot_resource(self, l, image, name, "input image at the list's end", true);
        image->Release();
    }
    self->diag_images.clear();
    self->diag_seen_images.clear();
    self->diag_targets.clear();
}

// DEBUG: a captured list's render target 0 after each of its draws, copied by the list itself like
// diag_snapshot_targets. BOOTYTRAP_CAPTURE_RECT=x,y,w,h crops it (default the whole target) and BOOTYTRAP_CAPTURE_DRAW_MB
// (default 768, 0 off) caps the readback memory one capture's draw snapshots take.
// BOOTYTRAP_CAPTURE_STEPS=<part of a pipeline name>[,...]: only lists where such a pipeline runs, from its first draw or
// dispatch on, every draw and dispatch after it, at most BOOTYTRAP_CAPTURE_STEPS_PER_LIST (default 24) per list.
// `step` names a dispatch or an indirect command, snapshot only with BOOTYTRAP_CAPTURE_STEPS
void diag_snapshot_draw(Probe* self, ID3D12GraphicsCommandList* l, const char* step = nullptr) {
    namespace dg = bootytrap::diag;
    static const std::vector<std::string> steps = [] {
        std::vector<std::string> out;
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_STEPS");
        for (std::string rest = v ? v : ""; !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    static const unsigned per_list = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_STEPS_PER_LIST");
        return v ? unsigned(std::strtoul(v, nullptr, 10)) : 24u;
    }();
    if (step && steps.empty() && !self->snap_forced) return;
    const char* kind = step ? step : "draw";
    const unsigned draw = self->diag_draws++;
    if (self->snap_forced) {
        if (self->diag_step_snaps++ >= per_list) return;
    } else if (!steps.empty()) {
        if (!self->diag_steps) {
            const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
            if (std::none_of(steps.begin(), steps.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; }))
                return;
            self->diag_steps = true;
            dg::log("L%u step snapshots from %s %u (%s)", self->id, kind, draw,
                    name.substr(0, 120).c_str());
        }
        if (self->diag_step_snaps++ >= per_list) return;
    }
    // BOOTYTRAP_CAPTURE_DRAW_RT=<index>[,...] (default 0): the render targets snapshot after each draw (4: the G-buffer's
    // velocity, sp358)
    static const std::vector<unsigned> draw_rts = [] {
        std::vector<unsigned> out;
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_DRAW_RT");
        for (std::string rest = v ? v : "0"; !rest.empty();) {
            const std::size_t comma = rest.find(',');
            const unsigned k = unsigned(std::strtoul(rest.substr(0, comma).c_str(), nullptr, 10));
            if (k < 8) out.push_back(k);
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    for (const unsigned rt_index : draw_rts) {
        ID3D12Resource* target = rt_index ? self->diag_rts[rt_index].first : self->diag_rt0;
        const UINT rt_sub = rt_index ? self->diag_rts[rt_index].second : self->diag_rt0_sub;
        if (!target) continue;
        static const std::uint64_t budget = [] {
            const char* v = std::getenv("BOOTYTRAP_CAPTURE_DRAW_MB");
            return std::uint64_t(v ? std::strtoull(v, nullptr, 10) : 768) << 20;
        }();
        static const D3D12_BOX rect = [] {
            D3D12_BOX b{0, 0, 0, ~0u, ~0u, 1};
            unsigned x = 0, y = 0, w = 0, h = 0;
            if (const char* v = std::getenv("BOOTYTRAP_CAPTURE_RECT"); v && std::sscanf(v, "%u,%u,%u,%u", &x, &y, &w, &h) == 4)
                b = {x, y, 0, x + w, y + h, 1};
            return b;
        }();
        const D3D12_RESOURCE_DESC desc = target->GetDesc();
        if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D) continue;
        const UINT sub = rt_sub, mip = sub % std::max<UINT>(1, desc.MipLevels);
        const UINT mip_w = std::max<UINT>(1, UINT(desc.Width) >> mip), mip_h = std::max<UINT>(1, desc.Height >> mip);
        D3D12_BOX box = rect;
        box.right = std::min<UINT>(box.right, mip_w);
        box.bottom = std::min<UINT>(box.bottom, mip_h);
        if (box.left >= box.right || box.top >= box.bottom) continue;
        ID3D12Device* device = nullptr;
        if (FAILED(target->GetDevice(IID_PPV_ARGS(&device))) || !device) continue;
        D3D12_RESOURCE_DESC crop = desc;
        crop.Width = box.right - box.left;
        crop.Height = box.bottom - box.top;
        crop.MipLevels = 1;
        crop.DepthOrArraySize = 1;
        DiagDump d{};
        UINT64 total = 0;
        device->GetCopyableFootprints(&crop, 0, 1, 0, &d.footprint, &d.rows, &d.row_bytes, &total);
        if (!total || g_diag_draw_bytes.fetch_add(total) + total > budget) {
            device->Release();
            static std::atomic<bool> said{false};
            if (!said.exchange(true)) dg::log("L%u draw %u: draw snapshots over BOOTYTRAP_CAPTURE_DRAW_MB, no more", self->id, draw);
            continue;
        }
        const std::uint64_t offset = diag_arena_take(device, total);
        device->Release();
        if (offset == ~0ull) {
            dg::log("SKIP L%u draw %u: %llu bytes, BOOTYTRAP_CAPTURE_POOL_MB full", self->id, draw, (unsigned long long)total);
            continue;
        }
        d.readback = g_diag_arena.buffer;
        d.footprint.Offset = offset;
        d.list = self->id;
        d.bytes = total;
        D3D12_TEXTURE_COPY_LOCATION dst{d.readback, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        dst.PlacedFootprint = d.footprint;
        D3D12_TEXTURE_COPY_LOCATION src{target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        src.SubresourceIndex = sub;
        l->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
        target->AddRef();
        d.resource = target;
        d.width = box.right - box.left;
        d.height = box.bottom - box.top;
        char name[96], when[96];
        std::snprintf(name, sizeof(name), "f%llu_L%u_d%03u_rt%s_%p%s", (unsigned long long)dg::frame(), self->id, draw,
                      rt_index ? std::to_string(rt_index).c_str() : "", static_cast<void*>(target),
                      sub ? ("_s" + std::to_string(sub)).c_str() : "");
        std::snprintf(when, sizeof(when), "after %s %u, rect %u,%u %ux%u", kind, draw, box.left,
                      box.top, d.width, d.height);
        d.name = name;
        d.when = when;
        d.due = dg::frame() + 3;
        dg::log("L%u   -> %s %u snapshot %s", self->id, kind, draw, name);
        std::lock_guard lock(g_diag_mutex);
        g_diag_dumps.push_back(std::move(d));
    }
}

// DEBUG (BOOTYTRAP_SNAPSHOT_FIRST=<part of a pipeline name>[,...], BOOTYTRAP_SNAPSHOT_LISTS=N, default 3): the first N
// lists where such a pipeline draws or dispatches get render-target snapshots after it and every later draw and
// dispatch, without a capture: the first frames of a pass (the sky's first paraboloid map, before the ambient loop is
// poisoned, sp314), which F11 cannot reach. Needs the diag log on (BOOTYTRAP_DIAG_DIR, with BOOTYTRAP_DIAG_FRAMES
// set past the run so no frame is captured) for the dump writer.
const std::vector<std::string>& snapshot_first_parts() {
    static const std::vector<std::string> parts = [] {
        std::vector<std::string> out;
        const char* v = std::getenv("BOOTYTRAP_SNAPSHOT_FIRST");
        for (std::string rest = v ? v : ""; !rest.empty();) {
            const std::size_t comma = rest.find(',');
            if (comma) out.push_back(rest.substr(0, comma));
            rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        }
        return out;
    }();
    return parts;
}

void snapshot_first(Probe* self, ID3D12GraphicsCommandList* l, const char* step) {
    if (self->diag || snapshot_first_parts().empty() || !bootytrap::diag::on()) return;
    if (!self->snap_forced) {
        static const unsigned lists = [] {
            const char* v = std::getenv("BOOTYTRAP_SNAPSHOT_LISTS");
            return v ? unsigned(std::strtoul(v, nullptr, 10)) : 3u;
        }();
        static std::atomic<unsigned> taken{0};
        const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
        const auto& parts = snapshot_first_parts();
        if (std::none_of(parts.begin(), parts.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; }))
            return;
        if (taken.fetch_add(1) >= lists) return;
        self->snap_forced = true;
        self->diag_draws = 0;
        self->diag_step_snaps = 0;
        bootytrap::diag::log("L%u forced snapshots from %s (%s), frame %llu", self->id, step ? step : "draw",
                             name.substr(0, 120).c_str(), (unsigned long long)bootytrap::diag::frame());
    }
    diag_snapshot_draw(self, l, step);
}

ID3D12Resource* resource(std::uint64_t object) { return reinterpret_cast<ID3D12Resource*>(unwrap_object(object)); }

// BOOTYTRAP_STOP_AT=bvh: the run ends before the first list that binds a bvh/ pipeline is submitted, with a package
// (<capture>\stop\). The BVH builds start where the loading screen hands over to gameplay, and they are what hangs the
// GPU today (sp111-sp124): runs stopped here cover boot to the end of loading, the same span each time, without a
// GPU reset
bool stop_at_bvh() {
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_STOP_AT");
        return v && !std::strcmp(v, "bvh");
    }();
    return on;
}

// A buffer range a copy or an indirect command reads or writes: brought up to date and bound like a root view's
void sync_buffer(ID3D12Resource* r, std::uint64_t offset, std::uint64_t size) {
    if (!r) return;
    const D3D12_RESOURCE_DESC desc = r->GetDesc();
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || offset >= desc.Width) return;
    d3d12::sync_title_mirror(r->GetGPUVirtualAddress() + offset, std::min(size, desc.Width - offset));
}

D3D12_TEXTURE_COPY_LOCATION unwrap_location(const D3D12_TEXTURE_COPY_LOCATION& in) {
    D3D12_TEXTURE_COPY_LOCATION out = in;
    out.pResource = resource(reinterpret_cast<std::uint64_t>(in.pResource));
    if (out.Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT) {
        const auto& f = out.PlacedFootprint;
        sync_buffer(out.pResource, f.Offset, std::uint64_t(f.Footprint.RowPitch) * f.Footprint.Height * f.Footprint.Depth);
    }
    return out;
}

// Both copy-texture slots: PC 16 (dst, x, y, z, src, box) and console 85, the same with flags after
void copy_texture_region(ID3D12GraphicsCommandList* l, std::uint64_t dst, std::uint64_t x, std::uint64_t y,
                         std::uint64_t z, std::uint64_t src, std::uint64_t box) {
    if (!dst || !src) return;
    const D3D12_TEXTURE_COPY_LOCATION d = unwrap_location(*reinterpret_cast<const D3D12_TEXTURE_COPY_LOCATION*>(dst));
    const D3D12_TEXTURE_COPY_LOCATION s = unwrap_location(*reinterpret_cast<const D3D12_TEXTURE_COPY_LOCATION*>(src));
    l->CopyTextureRegion(&d, UINT(x), UINT(y), UINT(z), &s, reinterpret_cast<const D3D12_BOX*>(box));
}

void copy_resource(ID3D12GraphicsCommandList* l, std::uint64_t dst, std::uint64_t src) {
    ID3D12Resource* d = resource(dst);
    ID3D12Resource* s = resource(src);
    sync_buffer(s, 0, ~std::uint64_t(0));
    sync_buffer(d, 0, ~std::uint64_t(0));
    l->CopyResource(d, s);
}

void full_barrier(ID3D12GraphicsCommandList* l) {
    D3D12_RESOURCE_BARRIER full{};
    full.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
    l->ResourceBarrier(1, &full);
}

// ---- Depth twins ----
// A depth texture's UAVs write colour twins of its planes (d3d12::depth_twin). The title's barriers move the plane
// in and out of UAV use: entering it copies the plane into its twin, leaving it copies the twin back. The copies sit
// between the full barrier the title's barrier became and one more.

bool uav_use(std::uint32_t layout, std::uint32_t access) {
    if (layout == D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS || layout == D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS ||
        layout == D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS)
        return true;
    return access != D3D12_BARRIER_ACCESS_NO_ACCESS && (access & D3D12_BARRIER_ACCESS_UNORDERED_ACCESS);
}

bool has_depth_twin(ID3D12Resource* r) { return r && (d3d12::depth_twin(r, 0) || d3d12::depth_twin(r, 1)); }

// Copies every subresource of `range` (NumMipLevels 0: IndexOrFirstMipLevel is one subresource index, or all)
// between the depth texture and its twins: into the twins when `into`, back otherwise. The number of copies.
unsigned copy_depth_twins(ID3D12GraphicsCommandList* l, ID3D12Resource* depth,
                          const D3D12_BARRIER_SUBRESOURCE_RANGE& range, bool into) {
    const D3D12_RESOURCE_DESC desc = depth->GetDesc();
    const UINT mips = desc.MipLevels, slices = desc.DepthOrArraySize;
    UINT mip = 0, mip_count = mips, slice = 0, slice_count = slices, plane = 0, plane_count = 2;
    if (!range.NumMipLevels) {
        if (range.IndexOrFirstMipLevel != D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES) {
            const UINT index = range.IndexOrFirstMipLevel;
            mip = index % mips;
            slice = index / mips % slices;
            plane = index / (mips * slices);
            mip_count = slice_count = plane_count = 1;
        }
    } else {
        mip = range.IndexOrFirstMipLevel;
        mip_count = range.NumMipLevels;
        slice = range.FirstArraySlice;
        slice_count = range.NumArraySlices;
        plane = range.FirstPlane;
        plane_count = range.NumPlanes;
    }
    unsigned copies = 0;
    for (UINT p = plane; p < plane + plane_count && p < 2; ++p) {
        ID3D12Resource* twin = d3d12::depth_twin(depth, p);
        if (!twin) continue;
        for (UINT s = slice; s < slice + slice_count && s < slices; ++s) {
            for (UINT m = mip; m < mip + mip_count && m < mips; ++m) {
                D3D12_TEXTURE_COPY_LOCATION plane_location{depth, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                plane_location.SubresourceIndex = m + s * mips + p * mips * slices;
                D3D12_TEXTURE_COPY_LOCATION twin_location{twin, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {}};
                twin_location.SubresourceIndex = m + s * mips;
                if (into) l->CopyTextureRegion(&twin_location, 0, 0, 0, &plane_location, nullptr);
                else l->CopyTextureRegion(&plane_location, 0, 0, 0, &twin_location, nullptr);
                ++copies;
            }
        }
    }
    return copies;
}

// The first barriers of each kind on a twinned texture, and the copies, for the run log
void note_twin_barrier(const char* kind, std::uint32_t before, std::uint32_t after, std::uint32_t access_before,
                       std::uint32_t access_after, unsigned copies) {
    static std::mutex mutex;
    static std::vector<std::array<std::uint32_t, 5>> seen;
    static std::atomic<std::uint64_t> total{0}, syncs{0};
    if (copies) {
        const std::uint64_t n = syncs.fetch_add(1, std::memory_order_relaxed) + 1;
        total.fetch_add(copies, std::memory_order_relaxed);
        if ((n & (n - 1)) == 0)
            BT_INFO("d3d12_xs", "depth twins: %llu syncs, %llu copies\n", (unsigned long long)n,
                    (unsigned long long)total.load(std::memory_order_relaxed));
    }
    const std::array<std::uint32_t, 5> key{kind[0] == 'l' ? 1u : 0u, before, after, access_before, access_after};
    std::lock_guard lock(mutex);
    if (seen.size() >= 32 || std::find(seen.begin(), seen.end(), key) != seen.end()) return;
    seen.push_back(key);
    BT_INFO("d3d12_xs", "depth twin barrier (%s): %u -> %u, access 0x%x -> 0x%x: %u copies\n", kind, before, after,
            access_before, access_after, copies);
}

// The title's enhanced Barrier(groups, D3D12_BARRIER_GROUP*): the console's structures are the PC ones
void sync_depth_twins(ID3D12GraphicsCommandList* l, std::uint64_t count, std::uint64_t groups) {
    const auto* g = reinterpret_cast<const D3D12_BARRIER_GROUP*>(groups);
    if (!g) return;
    unsigned copies = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
        if (g[i].Type != D3D12_BARRIER_TYPE_TEXTURE || !g[i].pTextureBarriers) continue;
        for (UINT32 b = 0; b < g[i].NumBarriers; ++b) {
            const D3D12_TEXTURE_BARRIER& t = g[i].pTextureBarriers[b];
            ID3D12Resource* depth = resource(reinterpret_cast<std::uint64_t>(t.pResource));
            if (!has_depth_twin(depth)) continue;
            const bool before = uav_use(t.LayoutBefore, t.AccessBefore), after = uav_use(t.LayoutAfter, t.AccessAfter);
            const unsigned n = before != after ? copy_depth_twins(l, depth, t.Subresources, after) : 0;
            note_twin_barrier("enhanced", t.LayoutBefore, t.LayoutAfter, t.AccessBefore, t.AccessAfter, n);
            copies += n;
        }
    }
    if (copies) full_barrier(l);
}

// The title's ResourceBarrier(count, D3D12_RESOURCE_BARRIER*): transitions by state
void sync_depth_twins_legacy(ID3D12GraphicsCommandList* l, std::uint64_t count, std::uint64_t barriers) {
    const auto* b = reinterpret_cast<const D3D12_RESOURCE_BARRIER*>(barriers);
    if (!b) return;
    unsigned copies = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
        if (b[i].Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION) continue;
        const auto& t = b[i].Transition;
        ID3D12Resource* depth = resource(reinterpret_cast<std::uint64_t>(t.pResource));
        if (!has_depth_twin(depth)) continue;
        const bool before = t.StateBefore & D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        const bool after = t.StateAfter & D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        D3D12_BARRIER_SUBRESOURCE_RANGE range{};
        range.IndexOrFirstMipLevel = t.Subresource;
        const unsigned n = before != after ? copy_depth_twins(l, depth, range, after) : 0;
        note_twin_barrier("legacy", t.StateBefore, t.StateAfter, 0, 0, n);
        copies += n;
    }
    if (copies) full_barrier(l);
}

ID3D12GraphicsCommandList6* list6(Probe* self) {
    if (!self->real6 && self->real &&
        SUCCEEDED(self->real->QueryInterface(__uuidof(ID3D12GraphicsCommandList6),
                                             reinterpret_cast<void**>(&self->real6))))
        self->real6->Release();  // lives as long as `real`
    return self->real6;
}

// The console command list's methods by slot, from slot 9: its function tables in order (CommandList, then the 1-6
// extensions, DispatchMesh at 129)
constexpr const char* kListSlotNames[] = {
    "Close", "Reset", "ClearState", "DrawInstanced", "DrawIndexedInstanced", "Dispatch", "CopyBufferRegion",
    "CopyTextureRegion", "CopyResource", "CopyTiles", "ResolveSubresource", "IASetPrimitiveTopology",
    "RSSetViewports", "RSSetScissorRects", "OMSetBlendFactor", "OMSetStencilRef", "SetPipelineState",
    "ResourceBarrier", "ExecuteBundle", "BeginQuery", "EndQuery", "ResolveQueryData", "SetPredication",
    "SetDescriptorHeaps", "SetComputeRootSignature", "SetGraphicsRootSignature", "SetComputeRootDescriptorTable",
    "SetGraphicsRootDescriptorTable", "SetComputeRoot32BitConstant", "SetGraphicsRoot32BitConstant",
    "SetComputeRoot32BitConstants", "SetGraphicsRoot32BitConstants", "SetComputeRootConstantBufferView",
    "SetGraphicsRootConstantBufferView", "SetComputeRootShaderResourceView", "SetGraphicsRootShaderResourceView",
    "SetComputeRootUnorderedAccessView", "SetGraphicsRootUnorderedAccessView", "IASetIndexBuffer",
    "IASetVertexBuffers", "SOSetTargets", "OMSetRenderTargets", "ClearDepthStencilView", "ClearRenderTargetView",
    "ClearUnorderedAccessViewUint", "ClearUnorderedAccessViewFloat", "DiscardResource", "SetMarker", "BeginEvent",
    "EndEvent", "InsertGpuMarker", "InsertTimingMarker", "ExecuteIndirect", "CopyMemoryToMemoryX",
    "FillMemoryWith32BitValueX", "FillMemoryWith64BitValueX", "FillMemoryWith128BitValueX",
    "SetOcclusionQueryControlX", "SetPerfectOcclusionQueriesX", "SetHiStencilControlX", "FlushPipelineX",
    "OMSetDepthBoundsX", "Write32BitValueBottomOfPipeX", "Write64BitValueBottomOfPipeX", "Wait32BitValueX",
    "Wait64BitValueX", "SetPixelShaderDepthForceZOrderX", "ExecuteIndirectBundleX", "SetupOrderedAppendCounterX",
    "WriteGDSX", "ReadGDSX", "DispatchX", "SetHiStencilStateX", "RSSetMSAAParametersX", "DrawIndexedX", "NopX",
    "CopyTextureRegionX", "CopyResourceX", "Deprecated_SetPredicationBufferX", "Deprecated_AdvancePredicationX",
    "ExecuteCommandListsX", "Write32BitValueTopOfPipeX", "Write64BitValueTopOfPipeX",
    "Write32BitValueBottomOfShaderX", "GetExecutionCommandSizeX", "CloseBundleX", "KickoffX", "RSSetDepthBiasX",
    "SetGraphicsShaderLimitsX", "SetComputeShaderLimitsX", "SetResourceCompressionStateX", "DispatchMeshX",
    "DriverHintX", "StartCountersX", "SampleCountersX", "StopCountersX", "SetDeferredPrimitiveBatchBinningX",
    "DeferredPrimitiveBreakBatchX", "AtomicCopyBufferUINT", "AtomicCopyBufferUINT64", "OMSetDepthBounds",
    "SetSamplePositions", "ResolveSubresourceRegion", "SetViewInstanceMask", "WriteBufferImmediate",
    "SetProtectedResourceSession", "BeginRenderPass", "EndRenderPass", "InitializeMetaCommand", "ExecuteMetaCommand",
    "BuildRaytracingAccelerationStructure", "EmitRaytracingAccelerationStructurePostbuildInfo",
    "CopyRaytracingAccelerationStructure", "SetPipelineState1", "DispatchRays", "CpuValidateResultX",
    "BuildRaytracingAccelerationStructureFromCanonicalBVH", "RSSetShadingRate", "RSSetShadingRateImage",
    "RSSetShadingRateX", "DispatchMesh", "BuildRaytracingAccelerationStructureBatchedX", "SyncTopOfPipeX",
    "SyncBottomOfPipeX", "BuildRaytracingAccelerationStructureBatched2X", "DispatchRaysX", "PrefetchMemoryX",
    "PrefetchPipelineStateX", "Write32BitValueBottomOfPipe2X", "Write64BitValueBottomOfPipe2X", "ResetX",
    "ResourceBarrierX", "SetShaderScratchSpaceX", "OMSetSampleMaskX", "WritePRTLODStatisticsX",
    "EnableLiveDebuggingX",
};

const char* list_slot_name(unsigned slot) {
    return slot >= 9 && slot - 9 < std::size(kListSlotNames) ? kListSlotNames[slot - 9] : "unknown";
}

// A slot this layer does not forward: never silent. The first call of each slot, with its arguments, goes to the log
// and errors.log (its own kind there), every call to the error counts.
void note_unforwarded(unsigned slot, const char* why, std::uint64_t a1 = 0, std::uint64_t a2 = 0, std::uint64_t a3 = 0,
                      std::uint64_t a4 = 0) {
    char key[96], line[320];
    std::snprintf(key, sizeof(key), "list slot %u (%s) not forwarded", slot, list_slot_name(slot));
    std::snprintf(line, sizeof(line), "[rt] console list: %s: %s; first args 0x%llx 0x%llx 0x%llx 0x%llx", key, why,
                  (unsigned long long)a1, (unsigned long long)a2, (unsigned long long)a3, (unsigned long long)a4);
    if (bootytrap::errors::note("console list", key, line)) BT_INFO("console list", "%s\n", line + 19);  // without its "[rt] console list: "
}

// A pipeline drawn under SetPixelShaderDepthForceZOrderX(TRUE): its pixel shader's own Z-order directive (late Z,
// early Z then late Z, re-Z, early Z then re-Z) picks when the depth test runs. The image is the same under every
// order unless the pixel shader has side effects (stores, image writes, atomics): only those pipelines are noted.
void note_force_z_order(Probe* self) {
    static std::mutex mutex;
    static std::unordered_set<void*> seen;
    {
        std::lock_guard lock(mutex);
        if (!seen.insert(self->pipeline).second) return;
    }
    if (!d3d12::pipeline_pixel_side_effects(self->pipeline)) return;
    const std::string origin = pipeline_origin(self->pipeline);
    const std::string key = "ForceOrder TRUE draws with " + origin.substr(0, origin.find(" | "));
    const std::string line = "[rt] console list: " + key + " (a pixel shader with side effects; its Z order is not applied)";
    if (bootytrap::errors::note("console list", key, line.c_str())) BT_INFO("console list", "%s\n", line.c_str() + 19);
}

// DEBUG (diag capture): before each draw or dispatch of a captured list, what it reads: every descriptor of its bound
// tables, decoded from the title's bytes (what the GPU reads where a heap is on slab pages), logged as "STEP" lines; the
// image behind each T# snapshot here, before the step, once per list ("_in_img"), and again at the list's end
// (diag_snapshot_targets); the bytes of each V#'s buffer as the CPU sees them now, written once per distinct content
// (BOOTYTRAP_CAPTURE_BUFFERS_MB, default 256, caps them). BOOTYTRAP_CAPTURE_INPUTS=0 turns it off.
void diag_step_inputs(Probe* self, ID3D12GraphicsCommandList* l, unsigned slot) {
    namespace dg = bootytrap::diag;
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_INPUTS");
        return !(v && *v == '0');
    }();
    if (!on || !l) return;
    const bool compute = slot == 14 || slot == 80;
    const unsigned step = self->diag_steps_done++;
    self->diag_step_images.clear();
    // Before the exact-step decision: the matching step is the first exact one (sp353: STEP 49 matched, 50.. exact)
    if (!self->snap_only_hit && !capture_only_parts().empty()) {
        const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
        const auto& parts = capture_only_parts();
        if (std::any_of(parts.begin(), parts.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; })) {
            self->snap_only_hit = true;
            dg::log("L%u capture-only match at step %u: %s", self->id, step, name.substr(0, 120).c_str());
        }
    }
    static const unsigned exact_steps = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_EXACT_STEPS");
        return v ? unsigned(std::strtoul(v, nullptr, 10)) : 8u;
    }();
    const bool exact_step = self->snap_only_hit && self->diag_exact_steps < exact_steps;
    if (exact_step) ++self->diag_exact_steps;
    // What the list's render target holds before its first filtered step: against the draw snapshots, the areas the
    // pass leaves unwritten
    if (exact_step && self->diag_exact_steps == 1 && self->diag_rt0 && !compute) {
        char name[96];
        std::snprintf(name, sizeof(name), "f%llu_L%u_s%03u_rt_before_%p%s", (unsigned long long)dg::frame(), self->id,
                      step, static_cast<void*>(self->diag_rt0),
                      self->diag_rt0_sub ? ("_s" + std::to_string(self->diag_rt0_sub)).c_str() : "");
        diag_snapshot_resource(self, l, self->diag_rt0, name, "render target before the first filtered step", false,
                               self->diag_rt0_sub);
    }
    static std::mutex buffers_mutex;
    static std::unordered_map<std::uint64_t, std::string> written;  // content hash -> file
    static std::uint64_t buffer_bytes = 0;
    static const std::uint64_t buffer_budget = [] {
        const char* v = std::getenv("BOOTYTRAP_CAPTURE_BUFFERS_MB");
        return std::uint64_t(v ? std::strtoull(v, nullptr, 10) : 256) << 20;
    }();
    for (const Probe::Bound* bound : {compute ? &self->compute_bound : &self->graphics_bound}) {
        for (std::uint64_t m = bound->params; m; m &= m - 1) {
            const unsigned p = unsigned(std::countr_zero(m));
            const auto& t = self->tables[bound->table[p]];
            // A table this list's steps already logged: a reference (its descriptors were decoded and its images
            // snapshot at that step)
            // BOOTYTRAP_CAPTURE_ONLY lists, from their first match on: every step's tables and images, the exact inputs
            // an offline replay of that step needs
            const bool exact = exact_step;
            if (auto [it, fresh] = self->diag_seen_tables.try_emplace(t.va, step); !fresh && !exact) {
                dg::log("L%u STEP %u table[%u] (s%u) 0x%x: as at step %u", self->id, step, p, bound->sgpr[p], t.va,
                        it->second);
                continue;
            }
            const std::size_t n = std::size_t(t.count) * d3d12::descriptor_size / 4;
            std::vector<std::uint32_t> w(n, 0);
            std::uint64_t heap_va = 0, heap_bytes = 0;
            const void* title = nullptr;
            if (!d3d12::diag_read_placed_title(t.va, w.data(), n * 4, &heap_va, &heap_bytes, &title)) {
                for (std::size_t d = 0; d < n; d += d3d12::descriptor_size / 4) {
                    SIZE_T got = 0;
                    if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(std::uintptr_t(t.va) + d * 4),
                                           w.data() + d, d3d12::descriptor_size, &got))
                        break;
                }
            }
            // The raw words, for an offline replay of the step (the decoded lines below drop fields it needs)
            {
                std::uint64_t h = 1469598103934665603ull;
                for (const std::uint32_t x : w) h = (h ^ x) * 1099511628211ull;
                char nm[96];
                std::snprintf(nm, sizeof(nm), "tbl_%x_%016llx.bin", t.va, (unsigned long long)h);
                bool fresh = false;
                {
                    std::lock_guard lock(buffers_mutex);
                    fresh = written.emplace(h, nm).second;
                }
                if (fresh)
                    if (std::FILE* f = std::fopen(dg::path(nm).c_str(), "wb")) {
                        std::fwrite(w.data(), 4, w.size(), f);
                        std::fclose(f);
                    }
                dg::log("L%u STEP %u table[%u] (s%u) 0x%x words %zu: %s", self->id, step, p, bound->sgpr[p], t.va, w.size(),
                        nm);
            }
            for (std::size_t q = 0; q + 4 <= n; q += 4) {
                const std::uint32_t* v = w.data() + q;
                if (!v[0] && !v[1] && !v[2] && !v[3]) continue;
                if (q % 8 == 4 && bootytrap::gfx10::is_image({v[-4], v[-3], v[-2], v[-1], v[0], v[1], v[2], v[3]}))
                    continue;  // the second half of a T#
                const unsigned off = unsigned(q * 4);
                if (q % 8 == 0 && q + 8 <= n) {
                    bootytrap::gfx10::ImageWords tw{};
                    std::copy(v, v + 8, tw.begin());
                    bootytrap::gfx10::Image image{};
                    if (bootytrap::gfx10::is_image(tw)) {
                        if (!bootytrap::gfx10::decode(tw, image)) {
                            dg::log("L%u STEP %u table[%u] (s%u) +0x%x T# undecodable %08x %08x %08x %08x", self->id,
                                    step, p, bound->sgpr[p], off, v[0], v[1], v[2], v[3]);
                            continue;
                        }
                        ID3D12Resource* res = d3d12::diag_image_resource(image.address);
                        dg::log("L%u STEP %u table[%u] (s%u) +0x%x T# image 0x%llx format %u %ux%u type %u mips %u..%u "
                                "-> %p", self->id, step, p, bound->sgpr[p], off, (unsigned long long)image.address,
                                image.format, image.width, image.height, unsigned(image.type), image.first_mip,
                                image.first_mip + image.mip_count - 1, static_cast<void*>(res));
                        // Once per frame across all lists (a list-end snapshot of the target or compute list that
                        // wrote it stands for later states)
                        bool first_in_frame = false;
                        if (exact) {
                            first_in_frame = self->diag_step_images.insert(image.address).second;
                        } else if (diag_snap_allowed(self)) {
                            static std::mutex frame_mutex;
                            static std::unordered_set<std::uint64_t> frame_images;
                            static std::uint64_t frame_of = ~0ull;
                            std::lock_guard fl(frame_mutex);
                            if (frame_of != dg::frame()) frame_of = dg::frame(), frame_images.clear();
                            first_in_frame = frame_images.insert(image.address).second;
                        }
                        // Only images the GPU can write: a static texture's snapshots took most of the pool (sp339:
                        // 1790 of 1890 skips were input images, the scene image's every snapshot among them)
                        constexpr auto writable = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
                                                  D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                                  D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                        if (res && !(res->GetDesc().Flags & writable)) first_in_frame = false;
                        if (res && (res->GetDesc().Flags & writable) && self->diag_seen_images.insert(image.address).second &&
                            compute) {
                            res->AddRef();
                            self->diag_images.push_back(res);  // a compute list's images, snapshot at its end
                        }
                        if (res && first_in_frame) {
                            char name[96];
                            std::snprintf(name, sizeof(name), "f%llu_L%u_s%03u_in_img_%p",
                                          (unsigned long long)dg::frame(), self->id, step, static_cast<void*>(res));
                            diag_snapshot_resource(self, l, res, name, "input image before the step", true);
                        }
                        if (res) res->Release();
                        continue;
                    }
                }
                const std::uint64_t base = v[0] | (std::uint64_t(v[1] & 0xffff) << 32);
                const std::uint32_t stride = (v[1] >> 16) & 0x3fff, records = v[2];
                const bool raw = ((v[3] >> 28) & 3) == 3;
                const std::uint64_t size = stride && !raw ? std::uint64_t(stride) * records : records;
                static const bool follow_args = [] {
                    const char* v = std::getenv("BOOTYTRAP_CAPTURE_FOLLOW_ARGS");
                    return v && *v == '1';
                }();
                // sp352: garbage V#s (inline constants) and the 174 MiB shared pool buffer matched ~140 lists
                if (follow_args && !self->snap_only_hit && base && records && size <= (16u << 20) &&
                    !capture_only_parts().empty() && capture_watched(base, size)) {
                    self->snap_only_hit = true;
                    dg::log("L%u capture-only match at step %u: V# 0x%llx (0x%llx bytes) covers indirect arguments a "
                            "filtered list reads", self->id, step, (unsigned long long)base, (unsigned long long)size);
                }
                if (!base || !records || size > (256u << 20)) {
                    dg::log("L%u STEP %u table[%u] (s%u) +0x%x words %08x %08x %08x %08x", self->id, step, p,
                            bound->sgpr[p], off, v[0], v[1], v[2], v[3]);
                    continue;
                }
                std::string file = "-";
                const std::size_t bytes = std::size_t(std::min<std::uint64_t>(size, 64u << 10));
                // Read once per (address, size) per capture: the same constants are bound by many steps
                static std::unordered_map<std::uint64_t, std::string> by_range;
                static std::uint64_t by_range_capture = ~0ull;
                const std::uint64_t range_key = base * 0x9e3779b97f4a7c15ull ^ bytes;
                {
                    const auto& frames = dg::state().frames;
                    const std::uint64_t capture = frames.empty() ? 0 : frames.front();
                    std::lock_guard lock(buffers_mutex);
                    if (by_range_capture != capture) by_range_capture = capture, by_range.clear();
                    if (auto it = by_range.find(range_key); it != by_range.end()) file = it->second;
                }
                if (file != "-") {
                    dg::log("L%u STEP %u table[%u] (s%u) +0x%x V# 0x%llx stride %u records %u = 0x%llx bytes: %s", self->id,
                            step, p, bound->sgpr[p], off, (unsigned long long)base, stride, records,
                            (unsigned long long)size, file.c_str());
                    continue;
                }
                std::vector<std::uint8_t> data(bytes);
                SIZE_T got = 0;
                if (ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(base), data.data(), bytes, &got) &&
                    got == bytes) {
                    std::uint64_t h = 1469598103934665603ull;
                    for (std::uint8_t b : data) h = (h ^ b) * 1099511628211ull;
                    std::lock_guard lock(buffers_mutex);
                    if (auto it = written.find(h); it != written.end()) {
                        file = it->second;
                    } else if (buffer_bytes + bytes <= buffer_budget) {
                        char nm[96];
                        std::snprintf(nm, sizeof(nm), "buf_%llx_%016llx.bin", (unsigned long long)base,
                                      (unsigned long long)h);
                        if (std::FILE* f = std::fopen(dg::path(nm).c_str(), "wb")) {
                            std::fwrite(data.data(), 1, bytes, f);
                            std::fclose(f);
                            file = nm;
                            written[h] = nm;
                            buffer_bytes += bytes;
                        }
                    } else {
                        file = "(over BOOTYTRAP_CAPTURE_BUFFERS_MB)";
                    }
                } else {
                    file = "(CPU cannot read)";
                }
                {
                    std::lock_guard lock(buffers_mutex);
                    by_range[range_key] = file;
                }
                dg::log("L%u STEP %u table[%u] (s%u) +0x%x V# 0x%llx stride %u records %u = 0x%llx bytes: %s", self->id,
                        step, p, bound->sgpr[p], off, (unsigned long long)base, stride, records,
                        (unsigned long long)size, file.c_str());
            }
        }
    }
}

std::uint64_t forward(unsigned slot, Probe* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                      std::uint64_t a4, std::uint64_t a5, std::uint64_t a6, std::uint64_t a7, std::uint64_t a8,
                      std::uint64_t a9) {
    if (self->diag && slot != 139 && slot != 10) diag_call(self, slot, a1, a2, a3, a4, a5);
    ID3D12GraphicsCommandList* l = self->real;
    if (self->diag && (slot == 12 || slot == 13 || slot == 14 || slot == 80 || slot == 61 || slot == 100 || slot == 129))
        diag_step_inputs(self, l, slot);
    if (!l) return 0;
    switch (slot) {
    case 9: {  // Close
        if (!self->open) return hr_to_u64(S_OK);
        self->open = false;
        if (bootytrap::label_trace_lists() && !self->label_writes.empty()) {
            self->closed_ms = bootytrap::label_trace_ms();
            static std::atomic<int> told{0};
            if (told.fetch_add(1, std::memory_order_relaxed) < 200000)
                BT_INFO("label trace", "L%u closed with %zu label write(s), first 0x%llx = 0x%llx, on thread %lu at %lld ms\n",
                        self->id, self->label_writes.size(), (unsigned long long)self->label_writes[0].first,
                        (unsigned long long)self->label_writes[0].second, GetCurrentThreadId(), self->closed_ms);
        }
        if (self->diag) diag_snapshot_targets(self, l);
        return hr_to_u64(l->Close());
    }
    case 10:     // Reset(allocator, initial state), as on the PC
    case 139: {  // ResetX(allocator, initial state, flags)
        self->diag_targets.clear();
        self->diag_rt0 = nullptr;
        self->diag_rts = {};
        self->diag_draws = 0;
        self->diag_steps = false;
        self->diag_step_snaps = 0;
        self->snap_forced = false;
        self->snap_only_hit = false;
        for (ID3D12Resource* image : self->diag_images) image->Release();
        self->diag_images.clear();
        self->diag_seen_images.clear();
        self->diag_seen_tables.clear();
        self->diag_step_images.clear();
        self->diag_exact_steps = 0;
        self->diag_steps_done = 0;
        if (self->open) l->Close();
        auto* allocator = allocator_proxy_real_allocator(reinterpret_cast<void*>(a1));
        if (!allocator) allocator = reinterpret_cast<ID3D12CommandAllocator*>(a1);
        {
            static auto& resets = bootytrap::stats::named("lists.reset");
            static auto& dropped = bootytrap::stats::named("lists.reset_without_execute");
            static auto& dropped_commands = bootytrap::stats::named("lists.dropped_commands");
            static auto& dropped_work = bootytrap::stats::named("lists.dropped_draws_dispatches");
            resets.fetch_add(1, std::memory_order_relaxed);
            if (self->recorded && !self->executed) {
                const std::int64_t n = dropped.fetch_add(1, std::memory_order_relaxed) + 1;
                dropped_commands.fetch_add(self->recorded, std::memory_order_relaxed);
                dropped_work.fetch_add(self->recorded_work, std::memory_order_relaxed);
                if (n <= 8 || std::has_single_bit(std::uint64_t(n)))
                    BT_WARN("list-probe", "list %u reset with %u commands (%u draws/dispatches) it never executed (%lld "
                            "such resets so far)\n", self->id, self->recorded, self->recorded_work, (long long)n);
            }
            if (bootytrap::label_trace_on() && !self->label_writes.empty() && !self->executed)
                BT_WARN("label trace", "L%u reset with %zu label write(s) never executed, first 0x%llx = 0x%llx\n",
                        self->id, self->label_writes.size(), (unsigned long long)self->label_writes[0].first,
                        (unsigned long long)self->label_writes[0].second);
            self->label_writes.clear();
            self->closed_ms = 0;
            self->recorded = self->recorded_work = 0;
            self->executed = false;
            self->stop_here = false;
        }
        const HRESULT hr = l->Reset(allocator, reinterpret_cast<ID3D12PipelineState*>(a2));
        self->tables.clear();
        self->compute_bound.params = self->graphics_bound.params = 0;
        self->compute_bound.set = self->graphics_bound.set = 0;
        for (const auto& b : self->upload_blocks)
            if (!d3d12::retire_upload_blocks(self->allocator, b.base, b.size))
                d3d12::release_title_upload_block(b.base, b.size);
        self->upload_blocks.clear();
        if (allocator) allocator->AddRef();  // retire_upload_blocks reaches it at the next Reset
        if (self->allocator) self->allocator->Release();
        self->allocator = allocator;
        self->upload_used = 0;
        self->graphics_root = self->compute_root = nullptr;
        self->rect = false;
        self->force_z_order = false;
        self->pipeline = nullptr;
        self->vb0 = {};
        self->diag = bootytrap::diag::frame_active();
        if (self->diag) bootytrap::diag::log("L%u reset", self->id);
        self->open = SUCCEEDED(hr);
        return hr_to_u64(hr);
    }
    }
    if (!self->open) {
        static auto& closed = bootytrap::stats::named("lists.calls_while_closed");
        if (closed.fetch_add(1, std::memory_order_relaxed) < 8)
            BT_WARN("list-probe", "list %u: slot %u called while the list is closed: dropped\n", self->id, slot);
        return 0;
    }
    if (self->executed) {
        static auto& after = bootytrap::stats::named("lists.commands_after_execute");
        if (after.fetch_add(1, std::memory_order_relaxed) < 8)
            BT_WARN("list-probe", "list %u: slot %u recorded after the list was executed, before its Reset\n",
                    self->id, slot);
    }
    ++self->recorded;
    if (slot == 12 || slot == 13 || slot == 14 || slot == 61 || slot == 80 || slot == 100 || slot == 129)
        ++self->recorded_work;
    if (self->force_z_order && (slot == 12 || slot == 13 || slot == 61 || slot == 100 || slot == 129))
        note_force_z_order(self);
    switch (slot) {
    case 12:
        table_reach(self, self->graphics_bound);
        l->DrawInstanced(UINT(a1), UINT(a2), UINT(a3), UINT(a4));
        if (self->diag) diag_snapshot_draw(self, l);
        else snapshot_first(self, l, nullptr);
        break;
    case 13:
        table_reach(self, self->graphics_bound);
        l->DrawIndexedInstanced(UINT(a1), UINT(a2), UINT(a3), INT(a4), UINT(a5));
        if (self->diag) diag_snapshot_draw(self, l);
        else snapshot_first(self, l, nullptr);
        break;
    // The compute group (docs/d3d12_command_objects.md, "the compute root-binding group keeps its PC order four slots
    // later"): console 33/35/37/39/41/43/45 are PC 29/31/33/35/37/39/41. Console 80 is a Dispatch with one more word.
    case 14:
        table_reach(self, self->compute_bound);
        trace_captured_dispatch(self);
        bvh_watch_dispatch(self->id, self->pipeline);
        l->Dispatch(UINT(a1), UINT(a2), UINT(a3));
        if (self->diag) diag_snapshot_draw(self, l, "dispatch");
        else snapshot_first(self, l, "dispatch");
        break;
    case 80: {
        // DispatchX(x, y, z, initiator): the last word holds COMPUTE_DISPATCH_INITIATOR bits. USE_THREAD_DIMENSIONS
        // (bit 5) makes x, y, z thread counts, launched as whole groups without PARTIAL_TG_EN (bit 1):
        // XboxBvhBuilder's DecompressHeader (0x8020) and Box16/Box32Rehydration (0x20) count threads, and dispatching
        // them as groups ran 32 or 64 times their threads over the BVH they rewrite in place (h14, h15)
        table_reach(self, self->compute_bound);
        trace_captured_dispatch(self);
        bvh_watch_dispatch(self->id, self->pipeline);
        UINT x = UINT(a1), y = UINT(a2), z = UINT(a3);
        if (a4 & 0x20) {
            std::array<std::uint32_t, 3> group{};
            bool partial = false;
            if (d3d12::pipeline_local_size(self->pipeline, group, &partial) && group[0] && group[1] && group[2]) {
                // The hardware runs the last group of each dimension partial, with only the threads asked for:
                // Box16/Box32Rehydration have no guard of their own (h14-h20: extra threads wrote nodes past the BVH)
                const std::array<std::uint32_t, 3> threads{x, y, z};
                x = (x + group[0] - 1) / group[0];
                y = (y + group[1] - 1) / group[1];
                z = (z + group[2] - 1) / group[2];
                const bool whole = threads[0] % group[0] == 0 && threads[1] % group[1] == 0 && threads[2] % group[2] == 0;
                if (!whole && partial && d3d12::dispatch_threads(l, {x, y, z}, threads)) break;
                if (!whole && !partial) {
                    static std::atomic<bool> told{false};
                    if (!told.exchange(true))
                        BT_WARN("console list", "DispatchX of %u x %u x %u threads for a pipeline translated without "
                                "--thread-limit: its last groups run whole\n", threads[0], threads[1], threads[2]);
                }
            } else {
                static std::atomic<bool> told{false};
                if (!told.exchange(true))
                    BT_WARN("console list", "DispatchX with thread dimensions (0x%llx) for a pipeline without a known "
                            "group size: dispatched as groups\n", (unsigned long long)a4);
            }
        }
        if (a4 & 0x2) {
            static std::atomic<bool> told{false};
            if (!told.exchange(true))
                BT_WARN("console list", "DispatchX with PARTIAL_TG_EN (0x%llx): the last group runs whole\n",
                        (unsigned long long)a4);
        }
        l->Dispatch(x, y, z);
        if (self->diag) diag_snapshot_draw(self, l, "dispatch");
        else snapshot_first(self, l, "dispatch");
        break;
    }
    case 33:
        if (self->compute_root != reinterpret_cast<ID3D12RootSignature*>(a1))
            self->compute_bound.params = self->compute_bound.set = 0;
        self->compute_root = reinterpret_cast<ID3D12RootSignature*>(a1);
        l->SetComputeRootSignature(self->compute_root);
        break;
    case 35:  // 32-bit on the console, as the graphics table (slot 36)
        bind_table(self, self->compute_bound, self->compute_root, UINT(a1), std::uint32_t(a2), true);
        l->SetComputeRootDescriptorTable(UINT(a1), D3D12_GPU_DESCRIPTOR_HANDLE{a2 & 0xffffffffull});
        break;
    case 37:
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        l->SetComputeRoot32BitConstant(UINT(a1), UINT(a2), UINT(a3));
        break;
    case 39:
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        l->SetComputeRoot32BitConstants(UINT(a1), UINT(a2), reinterpret_cast<const void*>(a3), UINT(a4));
        break;
    case 41:
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        d3d12::sync_title_mirror(a2, 64 * 1024);
        find_va_root_view(self, "CBV", a1, a2);
        l->SetComputeRootConstantBufferView(UINT(a1), a2);
        break;
    case 43:
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        d3d12::sync_title_mirror(a2, 4u << 20);
        // The BVH builder's geometry records (slot 148 memory, D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC): LeafRehydration
        // reads their index and vertex buffers at raw VAs no root view names, so they are referenced here (crash A,
        // sp141/sp142: unreferenced pages read as stale window bytes, the indices sent the vertex fetch off the heap)
        if (a2 && a2 == self->upload_last && self->upload_last_bytes % 0x30 == 0 &&
            bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline)) ==
                "bvh/LeafRehydration") {
            note_bvh_records(a2, std::uint32_t(self->upload_last_bytes / 0x30));
            const auto* r = reinterpret_cast<const std::uint64_t*>(a2);
            for (std::size_t i = 0; i < self->upload_last_bytes / 0x30; ++i, r += 6) {
                const std::uint64_t index_count = r[2] & 0xffffffffull, vertex_count = r[2] >> 32;
                if (r[3] && index_count) d3d12::sync_title_mirror(r[3], index_count * 4);
                if (r[4] && vertex_count) d3d12::sync_title_mirror(r[4], vertex_count * std::max<std::uint64_t>(r[5], 12));
            }
        }
        find_va_root_view(self, "SRV", a1, a2);
        l->SetComputeRootShaderResourceView(UINT(a1), a2);
        break;
    case 45:  // referenced like the root CBV and SRV: the window binds title pages on reference (sp102: the BVH
              // builder's root UAVs were never bound, so its passes read zeros)
        self->compute_bound.set |= UINT(a1) < 64 ? std::uint64_t(1) << UINT(a1) : 0;
        d3d12::sync_title_mirror(a2, 4u << 20);  // a root view has no size: the table buffers' 4 MiB cap
        bvh_coherent_bind(self->pipeline, a2);
        bvh_watch_bind(self->id, self->pipeline, UINT(a1), a2);
        if (bootytrap::bvh_probe::on() && a2 && self->pipeline) {
            const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
            if (name.rfind("bvh/", 0) == 0)
                bootytrap::bvh_probe::note(a2, 4u << 20, (name + " [" + describe_bvh_page(a2) + "]").c_str(), self->id,
                                           UINT(a1));
        }
        find_va_root_view(self, "UAV", a1, a2);
        l->SetComputeRootUnorderedAccessView(UINT(a1), a2);
        break;
    case 20: {
        // RECTLIST (0x11) goes through as is: the replay draws it as a triangle list through a geometry shader that
        // completes each rectangle (bootytrap::kRectListTopology)
        auto topology = static_cast<D3D12_PRIMITIVE_TOPOLOGY>(a1);
        if (a1 > D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ && a1 < D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST &&
            a1 != 0x11) {
            note_unforwarded(slot, "a console-only topology, drawn as a triangle list", a1);
            topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        }
        self->rect = a1 == 0x11;
        l->IASetPrimitiveTopology(topology);
        break;
    }
    case 21: l->RSSetViewports(UINT(a1), reinterpret_cast<const D3D12_VIEWPORT*>(a2)); break;
    case 22: l->RSSetScissorRects(UINT(a1), reinterpret_cast<const D3D12_RECT*>(a2)); break;
    case 23: l->OMSetBlendFactor(reinterpret_cast<const FLOAT*>(a1)); break;
    case 24: l->OMSetStencilRef(UINT(a1)); break;
    case 25:
        if (stop_at_bvh() && !self->stop_here &&
            bootytrap::gpu_markers::pipeline_name(std::uintptr_t(a1)).rfind("bvh/", 0) == 0)
            self->stop_here = true;
        self->pipeline = reinterpret_cast<void*>(a1);
        l->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(a1));
        break;
    case 32: {
        ID3D12DescriptorHeap* heaps[2] = {};
        const auto* in = reinterpret_cast<const std::uint64_t*>(a2);
        const UINT n = UINT(a1) > 2 ? 2 : UINT(a1);
        for (UINT i = 0; i < n; ++i) heaps[i] = reinterpret_cast<ID3D12DescriptorHeap*>(unwrap_object(in[i]));
        l->SetDescriptorHeaps(n, heaps);
        break;
    }
    case 34:
        if (self->graphics_root != reinterpret_cast<ID3D12RootSignature*>(a1))
            self->graphics_bound.params = self->graphics_bound.set = 0;
        self->graphics_root = reinterpret_cast<ID3D12RootSignature*>(a1);
        l->SetGraphicsRootSignature(self->graphics_root);
        break;
    case 36:  // 32-bit on the console
        bind_table(self, self->graphics_bound, self->graphics_root, UINT(a1), std::uint32_t(a2), false);
        l->SetGraphicsRootDescriptorTable(UINT(a1), D3D12_GPU_DESCRIPTOR_HANDLE{a2});
        break;
    case 40: l->SetGraphicsRoot32BitConstants(UINT(a1), UINT(a2), reinterpret_cast<const void*>(a3), UINT(a4)); break;
    // The enhanced Barrier (146: group count, D3D12_BARRIER_GROUP*) and ResourceBarrier (26: count, barriers) are each
    // one full barrier, every write before every later access. Without them nothing ordered dependent passes (sp110:
    // XboxBvhBuilder's rehydration read initial boxes where an earlier pass writes node headers)
    case 146:
        full_barrier(l);
        sync_depth_twins(l, a1, a2);
        break;
    case 26:
        full_barrier(l);
        sync_depth_twins_legacy(l, a1, a2);
        break;
    // The graphics root views keep the PC order four slots later, as the compute ones (VA, sized like those)
    case 38: l->SetGraphicsRoot32BitConstant(UINT(a1), UINT(a2), UINT(a3)); break;
    case 42:
        d3d12::sync_title_mirror(a2, 64 * 1024);
        find_va_root_view(self, "gfx CBV", a1, a2);
        l->SetGraphicsRootConstantBufferView(UINT(a1), a2);
        break;
    case 44:
        d3d12::sync_title_mirror(a2, 4u << 20);
        find_va_root_view(self, "gfx SRV", a1, a2);
        l->SetGraphicsRootShaderResourceView(UINT(a1), a2);
        break;
    case 46:
        d3d12::sync_title_mirror(a2, 4u << 20);
        find_va_root_view(self, "gfx UAV", a1, a2);
        l->SetGraphicsRootUnorderedAccessView(UINT(a1), a2);
        break;
    case 11: l->ClearState(reinterpret_cast<ID3D12PipelineState*>(a1)); break;
    case 15: {  // CopyBufferRegion(dst, dst offset, src, src offset, bytes)
        ID3D12Resource* dst = resource(a1);
        ID3D12Resource* src = resource(a3);
        sync_buffer(src, a4, a5);
        sync_buffer(dst, a2, a5);
        l->CopyBufferRegion(dst, a2, src, a4, a5);
        break;
    }
    case 16:
    case 85: copy_texture_region(l, a1, a2, a3, a4, a5, a6); break;
    case 17:
    case 86: copy_resource(l, a1, a2); break;
    case 18: {  // CopyTiles(tiled, start, size, linear, linear offset, flags)
        ID3D12Resource* linear = resource(a4);
        sync_buffer(linear, a5, ~std::uint64_t(0));
        l->CopyTiles(resource(a1), reinterpret_cast<const D3D12_TILED_RESOURCE_COORDINATE*>(a2),
                     reinterpret_cast<const D3D12_TILE_REGION_SIZE*>(a3), linear, a5, D3D12_TILE_COPY_FLAGS(a6));
        break;
    }
    case 19:
        l->ResolveSubresource(resource(a1), UINT(a2), resource(a3), UINT(a4), DXGI_FORMAT(a5));
        break;
    case 28: l->BeginQuery(reinterpret_cast<ID3D12QueryHeap*>(unwrap_object(a1)), D3D12_QUERY_TYPE(a2), UINT(a3)); break;
    case 29: l->EndQuery(reinterpret_cast<ID3D12QueryHeap*>(unwrap_object(a1)), D3D12_QUERY_TYPE(a2), UINT(a3)); break;
    case 30: {  // ResolveQueryData(heap, type, start, count, destination, offset)
        ID3D12Resource* dst = resource(a5);
        sync_buffer(dst, a6, std::uint64_t(UINT(a4)) * 8);
        l->ResolveQueryData(reinterpret_cast<ID3D12QueryHeap*>(unwrap_object(a1)), D3D12_QUERY_TYPE(a2), UINT(a3),
                            UINT(a4), dst, a6);
        break;
    }
    case 49:
        l->SOSetTargets(UINT(a1), UINT(a2), reinterpret_cast<const D3D12_STREAM_OUTPUT_BUFFER_VIEW*>(a3));
        break;
    case 52:  // ClearRenderTargetView(view, colour, rect count, rects); 51 has its own thunk (the depth is a float)
        l->ClearRenderTargetView(D3D12_CPU_DESCRIPTOR_HANDLE{a1}, reinterpret_cast<const FLOAT*>(a2), UINT(a3),
                                 reinterpret_cast<const D3D12_RECT*>(a4));
        break;
    case 53:    // ClearUnorderedAccessViewUint/Float(GPU view, CPU view, resource, values, rect count, rects); the GPU
    case 54: {  // view is a 32-bit table address on the console, as for slot 35
        self->tables.push_back({std::uint32_t(a1), 1});
        const D3D12_GPU_DESCRIPTOR_HANDLE gpu{a1 & 0xffffffffull};
        ID3D12Resource* r = resource(a3);
        sync_buffer(r, 0, ~std::uint64_t(0));
        if (slot == 53)
            l->ClearUnorderedAccessViewUint(gpu, D3D12_CPU_DESCRIPTOR_HANDLE{a2}, r, reinterpret_cast<const UINT*>(a4),
                                            UINT(a5), reinterpret_cast<const D3D12_RECT*>(a6));
        else
            l->ClearUnorderedAccessViewFloat(gpu, D3D12_CPU_DESCRIPTOR_HANDLE{a2}, r,
                                             reinterpret_cast<const FLOAT*>(a4), UINT(a5),
                                             reinterpret_cast<const D3D12_RECT*>(a6));
        break;
    }
    case 55: break;  // DiscardResource: the contents may stay
    case 61: {  // ExecuteIndirect(signature, max count, arguments, offset, count buffer, offset)
        table_reach(self, self->compute_bound);
        table_reach(self, self->graphics_bound);
        ID3D12Resource* arguments = resource(a3);
        ID3D12Resource* count = resource(a5);
        sync_buffer(arguments, a4, 64 * 1024);
        sync_buffer(count, a6, 4);
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 48) {
            const std::uint64_t va = arguments ? arguments->GetGPUVirtualAddress() : 0;
            const std::uint64_t width = arguments ? arguments->GetDesc().Width : 0;
            const std::uint64_t count_va = count ? count->GetGPUVirtualAddress() + a6 : 0;
            std::uint32_t w[8]{}, n = 0;
            if (va) d3d12::copy_readable(reinterpret_cast<std::uint8_t*>(w), va + a4, sizeof(w));
            if (count_va) d3d12::copy_readable(reinterpret_cast<std::uint8_t*>(&n), count_va, 4);
            BT_INFO("d3d12_xs",
                    "slot 61 ExecuteIndirect: signature %p max %llu arguments va %011llx width %llx offset %llx count "
                    "va %011llx (%u) first %08x %08x %08x %08x %08x %08x %08x %08x\n",
                    unwrap_object(a1), (unsigned long long)a2, (unsigned long long)va, (unsigned long long)width,
                    (unsigned long long)a4, (unsigned long long)count_va, n, w[0], w[1], w[2], w[3], w[4], w[5], w[6],
                    w[7]);
        }
        if (!capture_only_parts().empty() && arguments) {
            const auto& parts = capture_only_parts();
            const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(self->pipeline));
            if (std::any_of(parts.begin(), parts.end(), [&](const std::string& p) { return name.find(p) != std::string::npos; })) {
                const std::uint64_t width = arguments->GetDesc().Width;
                capture_watch_add(arguments->GetGPUVirtualAddress() + a4, a4 < width ? std::min<std::uint64_t>(width - a4, 64u << 10) : 0);
                if (count) capture_watch_add(count->GetGPUVirtualAddress() + a6, 4);
            }
        }
        // The arguments and count as this ExecuteIndirect reads them (GPU-written: the CPU's view is stale)
        if (self->diag && self->snap_only_hit && arguments) {  // filtered lists only: 64 KiB each filled sp356's pool
            const unsigned step = self->diag_steps_done ? self->diag_steps_done - 1 : 0;
            char name[96];
            std::snprintf(name, sizeof(name), "f%llu_L%u_s%03u_ei_args_%p", (unsigned long long)bootytrap::diag::frame(),
                          self->id, step, static_cast<void*>(arguments));
            if (diag_snapshot_buffer(self, l, arguments, a4, 64u << 10, name, "indirect arguments before the step"))
                bootytrap::diag::log("L%u STEP %u indirect: signature %p max %llu arguments %p +0x%llx count %p +0x%llx "
                                     "-> %s", self->id, step, unwrap_object(a1), (unsigned long long)a2,
                                     static_cast<void*>(arguments), (unsigned long long)a4, static_cast<void*>(count),
                                     (unsigned long long)a6, name);
            if (count) {
                std::snprintf(name, sizeof(name), "f%llu_L%u_s%03u_ei_count_%p", (unsigned long long)bootytrap::diag::frame(),
                              self->id, step, static_cast<void*>(count));
                diag_snapshot_buffer(self, l, count, a6, 4, name, "indirect count before the step");
            }
        }
        l->ExecuteIndirect(reinterpret_cast<ID3D12CommandSignature*>(unwrap_object(a1)), UINT(a2), arguments, a4,
                           count, a6);
        if (self->diag) diag_snapshot_draw(self, l, "indirect");
        else snapshot_first(self, l, "indirect");
        break;
    }
    case 62:  // CopyMemoryX(dst VA, src VA, bytes, flags). sp112: a CPU copy faulted, its source being DirectStorage
              // section pages the CPU does not map
        d3d12::sync_title_mirror(a2, a3);
        d3d12::sync_title_mirror(a1, a3);
        if (!d3d12::copy_memory(l, a1, a2, a3)) note_unforwarded(slot, "CopyMemoryX on a list of another module");
        break;
    case 100:    // DispatchMeshX(x, y, z, flags)
    case 129:    // DispatchMesh(x, y, z)
        table_reach(self, self->graphics_bound);
        if (auto* l6 = list6(self)) l6->DispatchMesh(UINT(a1), UINT(a2), UINT(a3));
        if (self->diag) diag_snapshot_draw(self, l, "mesh");
        break;
    case 107:
    case 108: note_unforwarded(slot, "AtomicCopyBufferUINT/UINT64"); break;
    case 110:
        if (auto* l6 = list6(self))
            l6->SetSamplePositions(UINT(a1), UINT(a2), reinterpret_cast<D3D12_SAMPLE_POSITION*>(a3));
        break;
    case 111:  // ResolveSubresourceRegion(dst, dst sub, x, y, src, src sub, rect, format, mode)
        if (auto* l6 = list6(self))
            l6->ResolveSubresourceRegion(resource(a1), UINT(a2), UINT(a3), UINT(a4), resource(a5), UINT(a6),
                                         reinterpret_cast<D3D12_RECT*>(a7), DXGI_FORMAT(a8), D3D12_RESOLVE_MODE(a9));
        break;
    case 112:
        if (auto* l6 = list6(self)) l6->SetViewInstanceMask(UINT(a1));
        break;
    case 113: {  // WriteBufferImmediate(count, parameters, modes)
        const auto* p = reinterpret_cast<const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER*>(a2);
        for (UINT i = 0; p && i < UINT(a1); ++i) d3d12::sync_title_mirror(p[i].Dest, 4);
        if (auto* l6 = list6(self))
            l6->WriteBufferImmediate(UINT(a1), p, reinterpret_cast<const D3D12_WRITEBUFFERIMMEDIATE_MODE*>(a3));
        break;
    }
    case 101: return 0;  // DriverHintX(feature, value)
    // A Z-order hint (early, re or late Z): the driver picks the order, the image is the same
    case 75:
        // SetPixelShaderDepthForceZOrderX(ForceOrder): FALSE is the default ordering Vulkan has. TRUE lets the pixel
        // shader's own directive pick late Z, early Z then late Z, re-Z or early Z then re-Z: when the depth test
        // runs, which changes the image only for shaders with side effects
        self->force_z_order = (a1 & 0xffffffffu) != 0;
        break;
    case 126: {
        // RSSetShadingRate(base rate, combiners[2]): full rate is exact while the base is 1x1 and both combiners pass
        // it through (no shader exports a rate, no shading-rate image is set)
        std::uint32_t combiners[2] = {};
        if (a2) std::memcpy(combiners, reinterpret_cast<const void*>(a2), sizeof(combiners));
        if ((a1 & 0xffffffffu) != 0 || combiners[0] != 0 || combiners[1] != 0)
            note_unforwarded(slot, "a coarse shading rate (base, combiners): drawn at full rate", a1, combiners[0],
                             combiners[1]);
        break;
    }
    // SyncTopOfPipeX / SyncBottomOfPipeX(sync flags, control flags, VA, size): partial flushes and cache writebacks or
    // invalidations, the console's own barriers between passes. A full barrier orders at least as much.
    case 131:
    case 132: full_barrier(l); break;
    case 142:  // OMSetSampleMaskX(16-bit mask per pixel of a 2x2 quad): overrides the pipeline's until the next one
        if (!d3d12::set_quad_sample_mask(l, a1)) note_unforwarded(slot, "a list of another module", a1);
        break;
    case 47:
        if (const auto* v = reinterpret_cast<const D3D12_INDEX_BUFFER_VIEW*>(a1))
            d3d12::sync_title_mirror(v->BufferLocation, v->SizeInBytes);
        l->IASetIndexBuffer(reinterpret_cast<const D3D12_INDEX_BUFFER_VIEW*>(a1));
        break;
    case 48:
        for (UINT i = 0; a3 && i < UINT(a2); ++i) {
            const auto& v = reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(a3)[i];
            d3d12::sync_title_mirror(v.BufferLocation, v.SizeInBytes);
        }
        if (UINT(a1) == 0 && a2 && a3) self->vb0 = *reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(a3);
        l->IASetVertexBuffers(UINT(a1), UINT(a2), reinterpret_cast<const D3D12_VERTEX_BUFFER_VIEW*>(a3));
        break;
    case 148: {
        // DEBUG (crash A): who asks the BVH builder to rehydrate: the call chain from here up into the game, for
        // the first calls (the game's caller of the rehydrate interface slot is reached through a vtable)
        static std::atomic<unsigned> traced{0};
        void* frames[40] = {};
        const USHORT n = traced.load(std::memory_order_relaxed) < 6 ? RtlCaptureStackBackTrace(0, 40, frames, nullptr) : 0;
        bool rehydrate = false;  // a frame in XboxBvhBuilder::RehydrateBatched (0x180014700..0x18001548a)
        for (USHORT f = 0; f < n; ++f) {
            const auto a = reinterpret_cast<std::uintptr_t>(frames[f]);
            rehydrate = rehydrate || (a >= 0x180014700 && a < 0x18001548a);
        }
        if (rehydrate && traced.fetch_add(1, std::memory_order_relaxed) < 6) {
            std::string chain;
            for (USHORT f = 0; f < n; ++f) {
                HMODULE module = nullptr;
                char name[MAX_PATH] = "?";
                if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                       static_cast<LPCSTR>(frames[f]), &module) && module) {
                    GetModuleFileNameA(module, name, MAX_PATH);
                    const char* base = std::strrchr(name, '\\');
                    char text[160];
                    std::snprintf(text, sizeof(text), " %s+0x%llx", base ? base + 1 : name,
                                  (unsigned long long)(reinterpret_cast<std::uintptr_t>(frames[f]) -
                                                       reinterpret_cast<std::uintptr_t>(module)));
                    chain += text;
                } else {
                    char text[40];
                    std::snprintf(text, sizeof(text), " %p", frames[f]);
                    chain += text;
                }
            }
            BT_WARN("bvh caller", "slot 148 from RehydrateBatched (%llu bytes) call chain:%s\n", (unsigned long long)a1, chain.c_str());
        }
        // (bytes, alignment) -> CPU memory the GPU reads at the same address: the BVH builder's upload buffer
        // (docs/d3d12_command_objects.md 3.3a), passed on as a root SRV address (slot 43). It throws E_FAIL on null.
        const std::size_t bytes = std::size_t(a1);
        const std::size_t align = a2 && !(a2 & (a2 - 1)) ? std::size_t(a2) : 16;
        std::size_t at = self->upload_blocks.empty() ? 0 : (self->upload_used + align - 1) & ~(align - 1);
        if (self->upload_blocks.empty() || at + bytes > self->upload_blocks.back().size) {
            const std::size_t size = std::max<std::size_t>(bytes + align, std::size_t(64) << 10);
            auto* block = static_cast<std::uint8_t*>(d3d12::title_upload_block(size));
            if (!block) return 0;
            self->upload_blocks.push_back({block, (size + 0xffff) & ~std::size_t(0xffff)});
            at = 0;
        }
        self->upload_used = at + bytes;
        self->upload_last = reinterpret_cast<std::uint64_t>(self->upload_blocks.back().base + at);
        self->upload_last_bytes = bytes;
        return self->upload_last;
    }
    case 71:  // (address, value): a 32-bit label
        d3d12::label_write(l, {a1, a2 & 0xffffffffull, 4, false});
        bootytrap::label_trace_recorded(a1, a2, t_caller, self->id, self->desc[0], GetCurrentThreadId());
        if (bootytrap::label_trace_on()) self->label_writes.push_back({a1, a2 & 0xffffffffull});
        break;
    // Write64BitValueX(address, value, flush, flags): flags 1 is a timestamp (the query path, RVA 0x2482ae0); else
    // the value, e.g. the frame label FUN_1406c6630 writes (address, frame counter, 0x800, 0) that slot 74 waits for
    case 72:
        d3d12::label_write(l, {a1, a2, 8, (a4 & 1) != 0});
        if (!(a4 & 1)) {
            bootytrap::label_trace_recorded(a1, a2, t_caller, self->id, self->desc[0], GetCurrentThreadId());
            if (bootytrap::label_trace_on()) self->label_writes.push_back({a1, a2});
        }
        break;
    // Wait32BitValueX(address, comparison, reference, mask, flags) and Wait64BitValueX(address, comparison,
    // reference, flags). Before, 74 was a label write, which wrote the reference the title waits for (RVA 0x2484ad0)
    case 73: d3d12::label_wait(l, {a1, std::uint32_t(a3), a4 & 0xffffffffull, std::uint32_t(a2), 4}); break;
    case 74: d3d12::label_wait(l, {a1, a3, ~std::uint64_t(0), std::uint32_t(a2), 8}); break;
    case 50:
        find_va_targets(self, UINT(a1), reinterpret_cast<const std::uint64_t*>(a2), BOOL(a3));
        if (!self->diag && !snapshot_first_parts().empty()) {
            const std::uint64_t h = a1 && a2 ? reinterpret_cast<const std::uint64_t*>(a2)[0] : 0;
            self->diag_rt0 = diag_target(h);
            self->diag_rt0_sub = diag_target_sub(h);
        }
        l->OMSetRenderTargets(UINT(a1), reinterpret_cast<const D3D12_CPU_DESCRIPTOR_HANDLE*>(a2), BOOL(a3),
                              reinterpret_cast<const D3D12_CPU_DESCRIPTOR_HANDLE*>(a4));
        break;
    default: note_unforwarded(slot, "no case in the forwarding switch", a1, a2, a3, a4); break;
    }
    return 0;
}

template <unsigned Slot>
std::uint64_t WINAPI probe_slot(Probe* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                                std::uint64_t a4, std::uint64_t a5, std::uint64_t a6, std::uint64_t a7,
                                std::uint64_t a8, std::uint64_t a9, std::uint64_t a10, std::uint64_t a11,
                                std::uint64_t a12, std::uint64_t a13, std::uint64_t a14) {
    // a4.. are the caller's stack words; they are read only (never written), whatever the method's real arity.
    record(Slot, self, {a1, a2, a3, a4, a5, a6, a7, a8}, _ReturnAddress());
    (void)a9, (void)a10, (void)a11, (void)a12, (void)a13, (void)a14;
    if constexpr (Slot == 0) {
        const auto* riid = reinterpret_cast<const IID*>(a1);
        auto** out = reinterpret_cast<void**>(a2);
        if (!out) return hr_to_u64(E_POINTER);
        if (riid && (*riid == kConsoleListIid || *riid == self->iid || *riid == __uuidof(IUnknown))) {
            self->refs.fetch_add(1, std::memory_order_relaxed);
            *out = self;
            return hr_to_u64(S_OK);
        }
        *out = nullptr;
        return hr_to_u64(E_NOINTERFACE);
    } else if constexpr (Slot == 1) {
        return self->refs.fetch_add(1, std::memory_order_relaxed) + 1;
    } else if constexpr (Slot == 2) {
        const unsigned long left = self->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
        return left;  // probes are never freed: a stale pointer must still find the vtable
    } else {
        t_caller = _ReturnAddress();
        bootytrap::recording_call_site = t_caller;
        return forward(Slot, self, a1, a2, a3, a4, a5, a6, a7, a8, a9);
    }
}

// Slots with float arguments, which the integer thunks cannot read: the floats arrive in XMM registers
// OMSetDepthBounds(min, max): slot 70 (the console's OMSetDepthBoundsX) and GCL1's 109. The bounds apply to the
// draws of pipelines whose DB_DEPTH_CONTROL enables the test (SavedPipeline::depth_bounds)
template <unsigned Slot>
void WINAPI probe_depth_bounds(Probe* self, float min, float max) {
    record(Slot, self, {std::bit_cast<std::uint32_t>(min), std::bit_cast<std::uint32_t>(max)}, _ReturnAddress());
    if (!self->open || !self->real) return;
    if (!d3d12::set_depth_bounds(self->real, min, max))
        note_unforwarded(Slot, "a list of another module (bounds as float bits)", std::bit_cast<std::uint32_t>(min),
                         std::bit_cast<std::uint32_t>(max));
}

// ClearDepthStencilView(view, flags, depth, stencil, rect count, rects): the depth in XMM3
void WINAPI probe_clear_depth_stencil(Probe* self, std::uint64_t view, std::uint64_t flags, float depth,
                                      std::uint64_t stencil, std::uint64_t count, std::uint64_t rects) {
    record(51, self, {view, flags, std::bit_cast<std::uint32_t>(depth), stencil, count, rects}, _ReturnAddress());
    if (!self->open || !self->real) return;
    self->real->ClearDepthStencilView(D3D12_CPU_DESCRIPTOR_HANDLE{view}, D3D12_CLEAR_FLAGS(flags), depth,
                                      UINT8(stencil), UINT(count), reinterpret_cast<const D3D12_RECT*>(rects));
}

template <std::size_t... I>
void fill(void** vtable, std::index_sequence<I...>) {
    ((vtable[I] = reinterpret_cast<void*>(&probe_slot<static_cast<unsigned>(I)>)), ...);
}

void** get_vtable() {
    static void** vtable = [] {
        static void* storage[kSlots];
        fill(storage, std::make_index_sequence<kSlots>{});
        storage[51] = reinterpret_cast<void*>(&probe_clear_depth_stencil);
        storage[70] = reinterpret_cast<void*>(&probe_depth_bounds<70>);
        storage[109] = reinterpret_cast<void*>(&probe_depth_bounds<109>);
        return storage;
    }();
    return vtable;
}

HRESULT create(const std::uint32_t* desc, REFIID iid, void** out, ID3D12Device* device, void* allocator_word) {
    if (!out) return E_POINTER;
    auto* probe = new (std::nothrow) Probe{get_vtable(), {1}, 0, {}, {}, iid};
    if (!probe) return E_OUTOFMEMORY;
    probe->id = g_next_id.fetch_add(1, std::memory_order_relaxed);
    if (desc) std::memcpy(probe->desc, desc, sizeof(probe->desc));
    if (device) {
        auto type = static_cast<D3D12_COMMAND_LIST_TYPE>(probe->desc[0]);
        if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_COMPUTE &&
            type != D3D12_COMMAND_LIST_TYPE_COPY)
            type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        auto* allocator = allocator_proxy_real_allocator(allocator_word);
        if (!allocator) allocator = static_cast<ID3D12CommandAllocator*>(allocator_word);
        probe->allocator = allocator;
        if (allocator) allocator->AddRef();
        const HRESULT hr = device->CreateCommandList(0, type, allocator, nullptr, IID_PPV_ARGS(&probe->real));
        probe->open = SUCCEEDED(hr) && probe->real;
        if (FAILED(hr)) BT_WARN("console list", "%u: no PC list (0x%08lx)", probe->id, static_cast<unsigned long>(hr));
    }
    static std::atomic<bool> registered{false};
    if (!registered.exchange(true)) std::atexit([] { print_summary("exit"); });
    BT_INFO("list-probe", "device slot 73 -> probe list %u (%s, desc %08x %08x %08x %08x)\n",
                 probe->id, iid == kConsoleListIid ? "console list IID" : "IID_ID3D12GraphicsCommandList",
                 probe->desc[0], probe->desc[1], probe->desc[2], probe->desc[3]);
    *out = probe;
    return S_OK;
}

}  // namespace list_probe

// Fence slot 12 on the console returns the address of the fence's value: the title spins on it with MONITORX/MWAITX
// until it reaches the target, and UINT64_MAX there means device lost. The PC fence has no such word, so one per fence
// is kept current by a thread that sleeps on SetEventOnCompletion(value + 1). The mirror and its thread hold a
// reference on the fence and live as long as the process.
struct FenceMirror {
    std::atomic<std::uint64_t> value{0};
    long long changed_ms = 0;  // label trace: when the value last changed
    ID3D12Fence* fence = nullptr;
    HANDLE event = nullptr;
};

DWORD WINAPI fence_mirror_thread(void* param) {
    auto* m = static_cast<FenceMirror*>(param);
    for (;;) {
        const std::uint64_t v = m->fence->GetCompletedValue();
        if (bootytrap::label_trace_on() && v != m->value.load(std::memory_order_relaxed)) {
            const long long now = bootytrap::label_trace_ms();
            if (now - m->changed_ms >= 50)  // only after a stall: at frame rate every fence moves each frame
                BT_INFO("label trace", "fence %p reaches %llu for the title at %lld ms, %lld ms after its last change\n",
                        d3d12::fence_semaphore_of(m->fence), (unsigned long long)v, now, now - m->changed_ms);
            m->changed_ms = now;
        }
        m->value.store(v, std::memory_order_release);
        if (v == UINT64_MAX) return 0;
        if (SUCCEEDED(m->fence->SetEventOnCompletion(v + 1, m->event))) WaitForSingleObject(m->event, 100);
        else Sleep(1);
    }
}

std::uint64_t* fence_value_address(ChildProxy* self) {
    static std::mutex mutex;
    static std::unordered_map<ChildProxy*, FenceMirror*> mirrors;
    std::lock_guard lock(mutex);
    if (auto it = mirrors.find(self); it != mirrors.end())
        return reinterpret_cast<std::uint64_t*>(&it->second->value);
    ID3D12Fence* fence = nullptr;
    if (FAILED(self->real->QueryInterface(IID_PPV_ARGS(&fence))) || !fence) return nullptr;
    auto* m = new FenceMirror;
    m->fence = fence;
    m->value.store(fence->GetCompletedValue(), std::memory_order_relaxed);
    m->event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (HANDLE t = CreateThread(nullptr, 0, fence_mirror_thread, m, 0, nullptr)) CloseHandle(t);
    mirrors.emplace(self, m);
    BT_INFO("d3d12_xs", "fence slot 12: value address %p for fence %p (mirror #%zu)\n",
                 static_cast<void*>(&m->value), static_cast<void*>(self), mirrors.size());
    return reinterpret_cast<std::uint64_t*>(&m->value);
}

// Queue slot 32 is PresentX(plane count, planes, parameters) on the console: the retail title calls it once per frame
// with (1, planes, parameters), as often as allocator slot 9. The presenter is made on the first call that finds the
// title's window, which the title creates itself before the device.
HWND find_title_window() {
    HWND found = nullptr;
    EnumWindows(
        [](HWND h, LPARAM out) -> BOOL {
            DWORD pid = 0;
            GetWindowThreadProcessId(h, &pid);
            if (pid != GetCurrentProcessId() || !IsWindowVisible(h) || GetWindow(h, GW_OWNER)) return TRUE;
            *reinterpret_cast<HWND*>(out) = h;
            return FALSE;
        },
        reinterpret_cast<LPARAM>(&found));
    return found;
}

HRESULT queue_present_x(ChildProxy* self, std::uint64_t count, std::uint64_t planes, std::uint64_t params) {
    BT_SECTION("present");
    static std::mutex mutex;
    static std::unique_ptr<d3d12::XboxPresentation> presentation;
    {
        std::lock_guard lock(mutex);
        if (!presentation) {
            const HWND window = find_title_window();
            if (!window) return S_OK;
            auto presenter = d3d12::create_window_presenter(reinterpret_cast<ID3D12Device*>(self->device), window);
            if (!presenter) return E_FAIL;
            presentation = std::make_unique<d3d12::XboxPresentation>(std::move(presenter));
            BT_INFO("d3d12_xs", "queue slot 32 is PresentX: presenting to window %p\n",
                         static_cast<void*>(window));
        }
    }
    const auto* plane = reinterpret_cast<const d3d12::XboxPresentPlaneParameters*>(planes);
    if (plane && count) presentation->note_issued_token(plane->Token);
    HRESULT hr = presentation->PresentX(static_cast<UINT>(count), plane,
                                        reinterpret_cast<const d3d12::XboxPresentParameters*>(params));
    if (SUCCEEDED(hr) && plane && count && plane->Token) device_pacer().note_present(plane->Token);
    {
        const std::int64_t before = bootytrap::stats::present_x.last_ns.load(std::memory_order_relaxed);
        bootytrap::stats::present_x.hit();
        const std::int64_t at = bootytrap::stats::present_x.last_ns.load(std::memory_order_relaxed);
        bootytrap::stats::frame_histogram().add(before ? at - before : 0, at);
        bootytrap::pe_sampler::note_frame(bootytrap::stats::present_x.count.load(std::memory_order_relaxed));
    }
    bootytrap::stats::present_x_thread.store(GetCurrentThreadId(), std::memory_order_relaxed);
    {  // DEBUG: the boot timeline at the first presents (and every 1000th), seconds since the process started
        namespace st = bootytrap::stats;
        const std::uint64_t n = st::present_x.count.load(std::memory_order_relaxed);
        if (n <= 3 || n % 1000 == 0) {
            const auto at = [](std::int64_t ns) { return ns ? double(ns - st::process_start_ns) / 1e9 : -1.0; };
            BT_INFO("timeline", "present %llu at %.1f s; DirectStorage %llu requests, the first at %.1f s, the last at "
                    "%.1f s\n", (unsigned long long)n, at(st::now_ns()),
                    (unsigned long long)st::dstorage_requests.count.load(), at(st::dstorage_first_ns.load()),
                    at(st::dstorage_requests.last_ns.load()));
        }
    }
    bootytrap::stats::present_x_last_hr.store(static_cast<std::uint32_t>(hr), std::memory_order_relaxed);
    // A refused frame still shows something (and the debug overlay with it): a blank present.
    if (FAILED(hr)) presentation->PresentX(0, nullptr, reinterpret_cast<const d3d12::XboxPresentParameters*>(params));
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 4)
        BT_INFO("d3d12_xs", "PresentX(%llu) token %llu resources %u first %p -> 0x%08lx\n",
                     static_cast<unsigned long long>(count), plane ? static_cast<unsigned long long>(plane->Token) : 0ull,
                     plane ? plane->ResourceCount : 0u,
                     plane && plane->ppResources ? static_cast<void*>(plane->ppResources[0]) : nullptr,
                     static_cast<unsigned long>(hr));
    return hr;
}

void refresh_title_textures();
void release_retired_textures();

// Queue slot 31's arguments (game+0xF2C470 builds them): a batch maps consecutive 64 KiB pages from `va`, range by
// range. Range kind 1 maps `count` pool pages from `pool_page`; kind 2 unmaps `count` pages.
struct GpuPageRange {
    std::uint32_t kind;
    std::uint32_t pool_page;
    std::uint32_t count;
};
static_assert(sizeof(GpuPageRange) == 12);
struct GpuPageBatch {
    std::uint64_t va;
    std::uint32_t range_count;
    const GpuPageRange* ranges;
};
static_assert(sizeof(GpuPageBatch) == 24);

std::mutex g_gpu_pages_mutex;
rt::xmem::GpuPages g_gpu_pages{};
bool g_gpu_pages_listening = false;
std::vector<rt::xmem::GpuPageEvent> g_gpu_view_events;  // slot 31's, in call order
// What slot 31 maps now, page VA -> (section, offset), for title textures in the GPU-only view, and a count of its
// changes so a texture over them knows to look again.
std::unordered_map<std::uint64_t, std::pair<void*, std::uint64_t>> g_gpu_view_pages;
bool diag_xmem_backing(std::uint64_t va, void*& section, std::uint64_t& offset) {  // DEBUG, uncommitted
    return g_gpu_pages.backing && g_gpu_pages.backing(va, section, offset);
}
bool diag_gpu_view_backing(std::uint64_t va, void*& section, std::uint64_t& offset) {  // DEBUG, uncommitted
    std::lock_guard lock(g_gpu_pages_mutex);
    const auto it = g_gpu_view_pages.find(va);
    if (it == g_gpu_view_pages.end()) return false;
    section = it->second.first;
    offset = it->second.second;
    return true;
}
// DEBUG (crash A, BOOTYTRAP_BVH_WATCH=1): XboxBvhBuilder's in-place passes, watched as their lists are recorded.
// A LeafRehydration of a structure already rehydrated (its header word read through the title's CPU view, and the
// DirectStorage writes into its pages since the first time), the pages the bvh/ passes write through root UAVs, and
// DirectStorage writes into those pages, whose window copies are then copied again over what the GPU wrote.
namespace bvh_watch {
bool on() {
    static const bool v = [] {
        const char* e = std::getenv("BOOTYTRAP_BVH_WATCH");
        return e && e[0] == '1';
    }();
    return v;
}
std::mutex mutex;
using Key = std::pair<void*, std::uint64_t>;  // the page's section and offset: what DirectStorage's writes name
std::map<Key, std::uint64_t> pages;           // pages bvh/ passes write -> DirectStorage writes into them since
std::set<std::uint64_t> page_vas;
std::uint64_t ds_over = 0;
struct Structure {
    std::uint32_t passes = 0;
    std::uint32_t first_list = 0;
    std::uint64_t ds_at_first = 0;
    std::uint64_t first_va = 0;
};
// By the header's physical page and its offset in it: window copies belong to pages, which the title can map at
// several VAs
std::map<Key, Structure> rehydrated;
std::size_t next_report = 64;

bool page_key(std::uint64_t page, Key& key) {
    void* section = nullptr;
    std::uint64_t offset = 0;
    if (!diag_gpu_view_backing(page, section, offset) && !diag_xmem_backing(page, section, offset)) return false;
    key = {section, offset};
    return true;
}

// The first two words of the header at `va` as the title's CPU reads them (XboxBvhBuilder reads the raw VA), zeros
// where nothing is readable
bool header(std::uint64_t va, std::uint32_t (&w)[2]) {
    std::uint8_t bytes[8] = {};
    rt::d3d12::copy_readable(bytes, va, 8);
    std::memcpy(w, bytes, 8);
    return w[0] || w[1];
}
std::unordered_map<std::uint32_t, std::uint64_t> source;  // list -> root UAV 1 last bound by a bvh/ pass
}  // namespace bvh_watch

void bvh_watch_bind(std::uint32_t list, void* pipeline, UINT param, std::uint64_t va) {
    if (!bvh_watch::on() || !va || !pipeline) return;
    const std::string name = bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(pipeline));
    if (name.rfind("bvh/", 0) != 0) return;
    std::uint32_t w[2] = {};
    const bool have = bvh_watch::header(va, w);
    // An XboxBvh4Header (version 6 in the low half of flags) gives the structure's size; else one page
    const std::uint64_t bytes = have && (w[0] & 0xFFFF) == 6 ? 64 * (std::uint64_t(w[1]) + 1) : 0x10000;
    std::vector<std::pair<std::uint64_t, bvh_watch::Key>> keys;
    for (std::uint64_t page = va & ~std::uint64_t(0xFFFF); page < va + bytes; page += 0x10000) {
        bvh_watch::Key key;
        if (bvh_watch::page_key(page, key)) keys.push_back({page, key});
    }
    std::lock_guard lock(bvh_watch::mutex);
    std::uint64_t ds = 0;
    for (const auto& [page, key] : keys) {
        bvh_watch::page_vas.insert(page);
        ds += bvh_watch::pages.emplace(key, 0).first->second;
    }
    if (param == 1) bvh_watch::source[list] = va;
    if (bvh_watch::page_vas.size() >= bvh_watch::next_report) {
        bvh_watch::next_report *= 2;
        std::size_t runs = 0;
        std::uint64_t last = 0;
        for (const std::uint64_t page : bvh_watch::page_vas) {
            if (!runs || page != last + 0x10000) ++runs;
            last = page;
        }
        BT_WARN("bvh watch", "%zu pages (%zu MiB) written by bvh/ passes in %zu runs of contiguous VAs, %zu section "
                "pages; %zu structures rehydrated; DirectStorage wrote into those pages %llu times\n",
                bvh_watch::page_vas.size(), bvh_watch::page_vas.size() >> 4, runs, bvh_watch::pages.size(),
                bvh_watch::rehydrated.size(), (unsigned long long)bvh_watch::ds_over);
    }
}

// A LeafRehydration dispatch: its Source (root UAV 1) rehydrated by an earlier one is the in-place double pass
void bvh_watch_dispatch(std::uint32_t list, void* pipeline) {
    if (!bvh_watch::on() || !pipeline) return;
    if (bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(pipeline)) != "bvh/LeafRehydration")
        return;
    std::uint64_t va = 0;
    {
        std::lock_guard lock(bvh_watch::mutex);
        const auto it = bvh_watch::source.find(list);
        if (it == bvh_watch::source.end()) return;
        va = it->second;
    }
    std::uint32_t w[2] = {};
    const bool have = bvh_watch::header(va, w);
    std::vector<bvh_watch::Key> keys;
    const std::uint64_t bytes = have && (w[0] & 0xFFFF) == 6 ? 64 * (std::uint64_t(w[1]) + 1) : 0x10000;
    for (std::uint64_t page = va & ~std::uint64_t(0xFFFF); page < va + bytes; page += 0x10000) {
        bvh_watch::Key key;
        if (bvh_watch::page_key(page, key)) keys.push_back(key);
    }
    std::lock_guard lock(bvh_watch::mutex);
    std::uint64_t ds = 0;
    for (const bvh_watch::Key& key : keys)
        if (const auto p = bvh_watch::pages.find(key); p != bvh_watch::pages.end()) ds += p->second;
    if (keys.empty()) return;
    const bvh_watch::Key at{keys.front().first, keys.front().second + (va & 0xFFFF)};
    bvh_watch::Structure& st = bvh_watch::rehydrated[at];
    if (st.passes++ == 0) {
        st.first_list = list;
        st.ds_at_first = ds;
        st.first_va = va;
        return;
    }
    static std::atomic<int> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) < 64)
        BT_WARN("bvh watch", "L%u rehydrates the structure at section %p + 0x%llx again (pass %u, VA 0x%llx, first at "
                "VA 0x%llx in L%u): title header flags 0x%08x (%s), DirectStorage wrote its pages %llu times since\n",
                list, at.first, (unsigned long long)at.second, st.passes, (unsigned long long)va,
                (unsigned long long)st.first_va, st.first_list, w[0],
                have ? ((w[0] & 0x1000000) ? "dehydrated" : "rehydrated") : "unreadable",
                (unsigned long long)(ds - st.ds_at_first));
}

// DirectStorage's writes into pages bvh/ passes write: the window copies them again over the GPU's results
void bvh_watch_written(const rt::xmem::GpuPageEvent* events, std::size_t n) {
    if (!bvh_watch::on() || !n) return;
    std::lock_guard lock(bvh_watch::mutex);
    for (std::size_t i = 0; i < n; ++i) {
        const auto it = bvh_watch::pages.find({events[i].section, events[i].offset});
        if (it == bvh_watch::pages.end()) continue;
        ++it->second;
        if (++bvh_watch::ds_over <= 32)
            BT_WARN("bvh watch", "DirectStorage wrote a page bvh/ passes write (section %p + 0x%llx): its window copy "
                    "is copied again over the GPU's writes\n", events[i].section, (unsigned long long)events[i].offset);
    }
}

// Slot 31's pages the GPU writes in place, bound to the title's own memory (bvh_coherent_bind): (section, offset) ->
// (imported VkDeviceMemory, offset), and the VAs bound so
std::map<std::pair<void*, std::uint64_t>, std::pair<void*, std::uint64_t>> g_gpu_view_imported;
std::unordered_set<std::uint64_t> g_gpu_view_direct;

std::string describe_bvh_page(std::uint64_t gpu_va) {
    constexpr std::uint64_t kPage = 0x10000;
    const std::uint64_t page = gpu_va & ~(kPage - 1);
    char text[512];
    int at = 0;
    {
        std::lock_guard lock(g_gpu_pages_mutex);
        const auto it = g_gpu_view_pages.find(page);
        if (it == g_gpu_view_pages.end()) {
            at += std::snprintf(text + at, sizeof(text) - at, "GPU page not slot-31 mapped");
        } else {
            const auto imp = g_gpu_view_imported.find(it->second);
            at += std::snprintf(text + at, sizeof(text) - at, "GPU page = section %p + 0x%llx, %s", it->second.first,
                                (unsigned long long)it->second.second,
                                g_gpu_view_direct.count(page) ? (imp != g_gpu_view_imported.end() ? "bound to title memory"
                                                                                                    : "direct, not imported?")
                                                              : "WINDOW COPY");
        }
    }
    const std::uint8_t* image = bootytrap::bvh_probe::image();
    if (!image) return text;
    std::uint64_t cpu_view = 0, view_size = 0, gpu_view = 0;
    std::memcpy(&cpu_view, image + 0x9e1dac0, 8);
    std::memcpy(&view_size, image + 0x9e1dac8, 8);
    std::memcpy(&gpu_view, image + 0x9e1dad0, 8);
    if (gpu_va < gpu_view || gpu_va >= gpu_view + view_size) {
        std::snprintf(text + at, sizeof(text) - at, "; outside the stream view 0x%llx + 0x%llx (CPU reads the same VA)",
                      (unsigned long long)gpu_view, (unsigned long long)view_size);
        return text;
    }
    const std::uint64_t cpu = gpu_va - gpu_view + cpu_view;
    std::uint8_t word[4] = {};
    rt::d3d12::copy_readable(word, cpu, 4);
    std::uint32_t w = 0;
    std::memcpy(&w, word, 4);
    void* section = nullptr;
    std::uint64_t offset = 0;
    const bool mapped = diag_xmem_backing(cpu & ~(kPage - 1), section, offset);
    std::snprintf(text + at, sizeof(text) - at, "; CPU alias 0x%llx = %s%p + 0x%llx, header word 0 there 0x%08x (bit 24 %s)",
                  (unsigned long long)cpu, mapped ? "section " : "UNMAPPED ", section, (unsigned long long)offset, w,
                  (w >> 24 & 1) ? "set: dehydrated" : "clear");
    return text;
}

// A bvh/ pass's root UAV over slot 31's pages: XboxBvhBuilder rehydrates and copies BVHs in place there, and the game
// reads their headers on the CPU to pick what to rehydrate (gfx::Bvh_RehydrateDehydrated, crash A). Those pages are
// bound to the title's own memory from now on, imported (rt::d3d12::import_title_page), instead of a window copy the
// CPU never sees: the structure the header at `va` gives, else the 4 MiB a root view is taken to reach.
// BOOTYTRAP_BVH_COHERENT=0 keeps the copies.
void bvh_coherent_bind(void* pipeline, std::uint64_t va) {
    static const bool on = [] {
        const char* v = std::getenv("BOOTYTRAP_BVH_COHERENT");
        return !(v && v[0] == '0');
    }();
    if (!on || !va || !pipeline) return;
    if (bootytrap::gpu_markers::pipeline_name(reinterpret_cast<std::uintptr_t>(pipeline)).rfind("bvh/", 0) != 0) return;
    constexpr std::uint64_t kPage = 0x10000;
    std::vector<std::pair<std::uint64_t, std::pair<void*, std::uint64_t>>> todo;
    {
        std::lock_guard lock(g_gpu_pages_mutex);
        const auto first = g_gpu_view_pages.find(va & ~(kPage - 1));
        if (first == g_gpu_view_pages.end()) return;  // not slot 31's: slab memory or the arena, already shared
        // The whole streamed object: the run of slot-31 pages from the view on, contiguous in one section. The
        // header gives no total size (64 * (word 1 + 1) is where its level table sits, so binding that much left the
        // leaf pages as window copies: sp141-sp143, LeafRehydration read stale geometry indices)
        constexpr std::uint64_t kMaxBytes = 64ull << 20;
        for (std::uint64_t step = 0; step < kMaxBytes; step += kPage) {
            const auto it = g_gpu_view_pages.find(first->first + step);
            if (it == g_gpu_view_pages.end() || it->second.first != first->second.first ||
                it->second.second != first->second.second + step)
                break;
            if (!g_gpu_view_direct.count(it->first)) todo.push_back({it->first, it->second});
        }
    }
    if (todo.empty()) return;
    // Imported outside the lock: the import takes the section view, which takes g_gpu_pages_mutex
    std::vector<std::pair<std::uint64_t, std::uint64_t>> imported(todo.size());
    std::vector<bool> ok(todo.size());
    for (std::size_t i = 0; i < todo.size(); ++i)
        ok[i] = rt::d3d12::import_title_page(todo[i].second.first, todo[i].second.second, imported[i].first,
                                             imported[i].second);
    std::lock_guard lock(g_gpu_pages_mutex);
    std::size_t bound = 0;
    for (std::size_t i = 0; i < todo.size(); ++i) {
        if (!ok[i]) continue;
        const auto it = g_gpu_view_pages.find(todo[i].first);
        if (it == g_gpu_view_pages.end() || it->second != todo[i].second || g_gpu_view_direct.count(todo[i].first))
            continue;  // slot 31 changed it meanwhile
        void* const memory = reinterpret_cast<void*>(imported[i].first);
        g_gpu_view_imported[todo[i].second] = {memory, imported[i].second};
        g_gpu_view_events.push_back({todo[i].first, memory, imported[i].second, true});
        g_gpu_view_direct.insert(todo[i].first);
        ++bound;
    }
    static std::size_t next_report = 64;
    if (g_gpu_view_direct.size() >= next_report) {
        next_report *= 2;
        BT_INFO("d3d12_xs", "BVH pages bound to the title's own memory: %zu\n", g_gpu_view_direct.size());
    }
    (void)bound;
}

std::atomic<std::uint64_t> g_gpu_view_epoch{0};
// The page VAs slot 31 mapped or unmapped since the textures last looked (under g_gpu_pages_mutex): the refresh looks
// up again only the title textures over them.
std::vector<std::uint64_t> g_view_changed_for_textures;
// Pages DirectStorage wrote (rt::xmem::take_gpu_written), for the two that need them: the window's copies of GPU-view
// pages and the title textures read from them.
std::vector<rt::xmem::GpuPageEvent> g_written_for_window, g_written_for_textures;
void pull_written_locked() {
    if (!g_gpu_pages_listening || !g_gpu_pages.take_written) return;
    const std::size_t first = g_written_for_window.size();
    g_gpu_pages.take_written(g_written_for_window);
    bvh_watch_written(g_written_for_window.data() + first, g_written_for_window.size() - first);
    g_written_for_textures.insert(g_written_for_textures.end(), g_written_for_window.begin() + std::ptrdiff_t(first),
                                  g_written_for_window.end());
}
// Device slot 74's page pools: the title maps the whole pool there for the CPU, and the GPU reads its pages through
// slot 31's view, so the window does not bind it (binding imports, and an import commits every page of the slice).
std::vector<std::pair<std::uint64_t, std::uint64_t>> g_gpu_unbound_ranges;  // begin, end

// A pool page is the page the title maps at pool_va + index * 64 KiB (it maps the whole pool there at setup), so the
// GPU-only mapping shows that page's memory.
void map_gpu_pages(std::uint32_t batch_count, const GpuPageBatch* batches, std::uint64_t pool_va,
                   std::uint32_t pool_pages, std::uint32_t flags) {
    constexpr std::uint64_t kPage = 0x10000;
    std::lock_guard lock(g_gpu_pages_mutex);
    if (!g_gpu_pages_listening || !g_gpu_pages.backing || !batches) return;
    std::uint64_t mapped = 0, unmapped = 0, missing = 0;
    const std::size_t first_event = g_gpu_view_events.size();
    for (std::uint32_t b = 0; b < batch_count; ++b) {
        std::uint64_t va = batches[b].va;
        for (std::uint32_t r = 0; r < batches[b].range_count; ++r) {
            const GpuPageRange range = batches[b].ranges[r];
            if (range.kind <= 1 && range.count > 1) {  // DEBUG: how often the range type decides what is mapped
                static std::atomic<std::uint64_t> seen[2]{};
                const std::uint64_t n = seen[range.kind].fetch_add(1, std::memory_order_relaxed) + 1;
                if ((n & (n - 1)) == 0)
                    BT_INFO("d3d12_xs", "queue slot 31: %llu %s ranges of more than one page so far (this one: pool page "
                            "%u x %u at VA 0x%llx)\n", (unsigned long long)n,
                            range.kind ? "constant-page" : "incrementing", range.pool_page, range.count,
                            (unsigned long long)va);
            }
            for (std::uint32_t i = 0; i < range.count; ++i, va += kPage) {
                if (range.kind == 2) {
                    // a page bound to the title's own memory (bvh_coherent) is unbound as a slab page is
                    g_gpu_view_events.push_back({va, nullptr, 0, g_gpu_view_direct.erase(va) != 0});
                    g_view_changed_for_textures.push_back(va);
                    g_gpu_view_pages.erase(va);
                    ++unmapped;
                    continue;
                }
                void* section = nullptr;
                std::uint64_t offset = 0;
                // D3D12XBOX_PAGE_MAPPING_RANGE_TYPE: 0 incrementing pool pages, 1 the same pool page for
                // every destination page, 2 null pages (above), 3 a range to skip. Type 1 was taken as incrementing
                // before: a constant range longer than a page mapped the pool pages after its own (other data)
                const std::uint64_t page = std::uint64_t(range.pool_page) + (range.kind == 0 ? i : 0);
                if ((range.kind != 0 && range.kind != 1) || page >= pool_pages ||
                    !g_gpu_pages.backing(pool_va + page * kPage, section, offset)) {
                    ++missing;
                    continue;
                }
                if (const auto d = g_gpu_view_imported.find({section, offset}); d != g_gpu_view_imported.end()) {
                    g_gpu_view_events.push_back({va, d->second.first, d->second.second, true});
                    g_gpu_view_direct.insert(va);
                } else {
                    if (g_gpu_view_direct.erase(va)) g_gpu_view_events.push_back({va, nullptr, 0, true});
                    g_gpu_view_events.push_back({va, section, offset});
                }
                g_view_changed_for_textures.push_back(va);
                g_gpu_view_pages[va] = {section, offset};
                ++mapped;
            }
        }
    }
    static const bool hazards = [] {
        const char* v = std::getenv("BOOTYTRAP_PAGE_HAZARD");
        return !(v && v[0] == '0');
    }();
    if (hazards && !(flags & 1))  // D3D12XBOX_PAGE_MAPPING_FLAG_NO_HAZARD
        for (std::size_t i = first_event; i < g_gpu_view_events.size(); ++i) g_gpu_view_events[i].hazard = true;
    if (mapped || unmapped) g_gpu_view_epoch.fetch_add(1, std::memory_order_release);
    static std::atomic<int> logged{0}, odd{0};
    if (missing ? odd.fetch_add(1, std::memory_order_relaxed) < 20 : logged.fetch_add(1, std::memory_order_relaxed) < 4)
        BT_INFO("d3d12_xs", "queue slot 31: %llu pages mapped, %llu unmapped, %llu not understood\n",
                         (unsigned long long)mapped, (unsigned long long)unmapped, (unsigned long long)missing);
}

using GpuBacking = std::pair<void*, std::uint64_t>;  // (section, offset) of a 64 KiB page

// The page behind every 64 KiB of [va, va + size) in slot 31's view, {null, 0} where none is; false when none at all
// is. Streamed textures are partly resident: the title maps the pages of the small mips (first in the console's
// layout) and maps the large ones later, sampling what is there.
bool gpu_view_backings(std::uint64_t va, std::uint64_t size, std::vector<GpuBacking>& out) {
    constexpr std::uint64_t kPage = 0x10000;
    std::lock_guard lock(g_gpu_pages_mutex);
    out.clear();
    if (g_gpu_view_pages.empty()) return false;
    bool any = false;
    for (std::uint64_t page = va & ~(kPage - 1); page < va + size; page += kPage) {
        const auto it = g_gpu_view_pages.find(page);
        out.push_back(it == g_gpu_view_pages.end() ? GpuBacking{nullptr, 0} : it->second);
        any |= it != g_gpu_view_pages.end();
    }
    return any;
}

void take_view_changes(std::vector<std::uint64_t>& out) {
    std::lock_guard lock(g_gpu_pages_mutex);
    out.swap(g_view_changed_for_textures);
    g_view_changed_for_textures.clear();
}

// The pages DirectStorage wrote since the last call.
void take_streamed_writes(std::vector<rt::xmem::GpuPageEvent>& out) {
    std::lock_guard lock(g_gpu_pages_mutex);
    pull_written_locked();
    out.insert(out.end(), g_written_for_textures.begin(), g_written_for_textures.end());
    g_written_for_textures.clear();
}

// [va, va + size) read out of the pages `backings` names, through XMem's section views: the bytes a texture in the
// GPU-only view has, which no CPU address shows.
bool read_gpu_view(std::uint64_t va, std::uint64_t size, const std::vector<GpuBacking>& backings,
                   std::vector<std::uint8_t>& out) {
    constexpr std::uint64_t kPage = 0x10000;
    out.resize(std::size_t(size));
    std::map<void*, const std::uint8_t*> views;
    std::uint64_t done = 0, at = va % kPage;
    for (std::size_t i = 0; done < size; ++i, at = 0) {
        if (i >= backings.size()) return false;
        const std::uint64_t n = std::min(kPage - at, size - done);
        if (!backings[i].first) {  // not resident: zeros
            std::memset(out.data() + done, 0, std::size_t(n));
            done += n;
            continue;
        }
        auto [it, fresh] = views.try_emplace(backings[i].first, nullptr);
        if (fresh) {
            std::uint64_t section_size = 0;
            it->second = static_cast<const std::uint8_t*>(rt::d3d12_xs::gpu_section_view(backings[i].first, section_size));
        }
        if (!it->second) return false;
        std::memcpy(out.data() + done, it->second + backings[i].second + at, std::size_t(n));
        done += n;
    }
    return true;
}

template <ChildKind K, unsigned Slot>
std::uint64_t WINAPI child_slot(ChildProxy* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                                std::uint64_t a4, std::uint64_t a5, std::uint64_t a6, std::uint64_t a7,
                                std::uint64_t a8, std::uint64_t a9, std::uint64_t a10, std::uint64_t a11,
                                std::uint64_t a12, std::uint64_t a13, std::uint64_t a14) {
    if constexpr (Slot == 0) {
        d3d12_trace::record(child_trace_name<K>(Slot));
        return hr_to_u64(child_query_interface<K>(self, reinterpret_cast<const IID*>(a1),
                                                  reinterpret_cast<void**>(a2)));
    } else if constexpr (Slot == 1) {
        return child_add_ref<K>(self);
    } else if constexpr (Slot == 2) {
        return child_release<K>(self);
    } else if constexpr (Slot == 7) {
        d3d12_trace::record(child_trace_name<K>(Slot));
        return hr_to_u64(child_get_device<K>(self, reinterpret_cast<const IID*>(a1),
                                             reinterpret_cast<void**>(a2)));
    } else if constexpr (K == ChildKind::queue && Slot == 32) {
        note_child_slot<K>(Slot);
        d3d12_trace::record("XboxID3D12CommandQueue::PresentX");
        const HRESULT presented = queue_present_x(self, a1, a2, a3);
        list_probe::diag_after_present();
        release_retired_textures();
        {  // DEBUG, uncommitted: presents every 2 s, next to the compile-wait line
            static std::atomic<ULONGLONG> last{0};
            static std::atomic<std::uint64_t> at_last{0};
            const ULONGLONG now = GetTickCount64();
            ULONGLONG before = last.load();
            const std::uint64_t count = bootytrap::stats::present_x.count.load(std::memory_order_relaxed);
            if (now - before >= 2000 && last.compare_exchange_strong(before, now)) {
                const std::uint64_t previous = at_last.exchange(count);
                BT_DEBUG("presents", "%llu in total, %.1f per second\n", (unsigned long long)count,
                             before ? double(count - previous) * 1000.0 / double(now - before) : 0.0);
            }
        }
        {  // DEBUG: the layer's device memory every 5 s (src/memory_report.h)
            static std::atomic<ULONGLONG> last{0};
            const ULONGLONG now = GetTickCount64();
            ULONGLONG before = last.load();
            if (now - before >= 5000 && last.compare_exchange_strong(before, now)) bootytrap::memory_report::report();
        }
        static const bool residency = [] {  // DEBUG: BOOTYTRAP_RESIDENCY_REPORT=1, every 10 s (sparse_gpu_va.md 6)
            const char* v = std::getenv("BOOTYTRAP_RESIDENCY_REPORT");
            return v && *v && *v != '0';
        }();
        if (residency) {
            static std::atomic<ULONGLONG> last{0};
            const ULONGLONG now = GetTickCount64();
            ULONGLONG before = last.load();
            if (now - before >= 10000 && last.compare_exchange_strong(before, now)) d3d12::residency_report();
        }
        return hr_to_u64(presented);
    } else if constexpr (K == ChildKind::fence && Slot == 12) {
        note_child_slot<K>(Slot);
        d3d12_trace::record(child_trace_name<K>(Slot));
        return reinterpret_cast<std::uint64_t>(fence_value_address(self));
    } else {
        note_child_slot<K>(Slot);
        // Queue slot 35 is the console's ExecuteCommandLists(count, lists, ...) (PR #7286; the retail title submits
        // its first frame's lists with (1, lists, 1, 0x100000000), the last two words unread here). It takes slot
        // 10's path, so probes are dropped and placed descriptor heaps synced as for slot 10.
        // Queue slot 18 is GetTimestampFrequency(UINT64*) on the console, not GetDesc (measured at the retail
        // executable's RVA 0x24841a6: an 8-byte out and an HRESULT, the value used as 1 / frequency); PC GetDesc
        // wrote 16 bytes there, over the caller's saved RBX. It goes to the PC's slot 16.
        // Queue slots 16 and 17 are Signal and Wait (fence, value) on the console. The retail title signals a fence
        // through slot 16 with 1, 2, ... and then waits on it. Forwarded to PC slot 16 (GetTimestampFrequency), the
        // frequency overwrote the fence's vtable pointer and the wait crashed at RVA 0x4fb0aec.
        constexpr unsigned Fwd = (K == ChildKind::queue && Slot == 35)   ? 10u
                                 : (K == ChildKind::queue && Slot == 18) ? 16u
                                 : (K == ChildKind::queue && Slot == 16) ? kQueueSignal
                                 : (K == ChildKind::queue && Slot == 17) ? kQueueWait
                                                                         : Slot;
        // Queue slot 31 (count, ?, base VA, pages): the retail title passes 1 and the page pool device slot 74
        // registered (0xe09a00000, 99,776 pages). ASSUMPTION: it makes the pool's pages available to the GPU; they
        // are mapped on the host already, so it succeeds without work.
        // Allocator slot 9 (callback, context, 0, ?): the retail title hands its command allocators an allocation
        // function (RVA 0x555df10: allocates size R9 at an alignment, frees the previous block and keeps the new one
        // at context+0x12798), for the console runtime to take command memory from. Command lists here never record
        // into title memory (the probe's inline-packet fields stay zero), so the callback is accepted and never called.
        if constexpr (K == ChildKind::allocator && Slot == 9) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed))
                BT_DEBUG("d3d12_xs", "allocator slot 9: allocation callback 0x%llx (context 0x%llx) "
                             "accepted; command memory stays the layer's\n",
                             static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2));
            d3d12_trace::record(child_trace_name<K>(Slot), "ok");
            return hr_to_u64(S_OK);
        }
        if constexpr (K == ChildKind::queue && Slot == 31) {
            // The console's batched GPU page mapping (docs/sparse_gpu_va.md section 3): (batch count, batches, pool
            // VA, pool pages, flags), the pool being device slot 74's. The sparse GPU window binds the pages.
            map_gpu_pages(std::uint32_t(a1), reinterpret_cast<const GpuPageBatch*>(a2), a3, std::uint32_t(a4),
                          std::uint32_t(a5));
            d3d12_trace::record(child_trace_name<K>(Slot), "ok");
            return hr_to_u64(S_OK);
        }
        if (Fwd >= self->slot_count) {
            bool expected = false;
            if (ChildStats<K>::beyond_warned[Slot].compare_exchange_strong(expected, true,
                                                                            std::memory_order_relaxed)) {
                BT_DEBUG("d3d12_xs", "%s slot %u is beyond the PC %s vtable (%u slots); returning E_NOTIMPL "
                             "(args 0x%llx 0x%llx 0x%llx 0x%llx)\n",
                             child_kind_name<K>(), Slot, child_kind_name<K>(), self->slot_count,
                             static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2),
                             static_cast<unsigned long long>(a3), static_cast<unsigned long long>(a4));
            }
            d3d12_trace::record(child_trace_name<K>(Slot), "unsupported");
            return hr_to_u64(E_NOTIMPL);
        }
        d3d12_trace::record(child_trace_name<K>(Slot));  // "called": the real object's result is not inspected
        if constexpr (K == ChildKind::queue && Fwd == kQueueSignal) {
            bootytrap::stats::fence_signals.hit();
            bootytrap::stats::fence_last_value.store(a2, std::memory_order_relaxed);
        }
        if constexpr (K == ChildKind::queue && Fwd == 10) bootytrap::stats::execute_lists.hit();
        if constexpr (K == ChildKind::queue && (Fwd == kQueueSignal || Fwd == kQueueWait)) a1 = unwrap_object(a1);
        if constexpr (K == ChildKind::queue && (Fwd == kQueueSignal || Fwd == kQueueWait)) {  // DEBUG, uncommitted
            if (bootytrap::diag::on() && a1) {
                static std::atomic<unsigned> logged{0};
                const std::uint64_t done = reinterpret_cast<ID3D12Fence*>(a1)->GetCompletedValue();
                const bool waits_ahead = Fwd == kQueueWait && a2 > done;
                if (logged.fetch_add(1) < 400 || waits_ahead)
                    bootytrap::diag::log("QUEUE %p %s fence %p value %llu (completed %llu)%s", static_cast<void*>(self),
                                       Fwd == kQueueSignal ? "signal" : "WAIT", reinterpret_cast<void*>(a1),
                                       static_cast<unsigned long long>(a2), static_cast<unsigned long long>(done),
                                       waits_ahead ? "  <- waits for a value not reached yet" : "");
            }
        }
        // ExecuteCommandLists(count, lists): command-list probes never reach the real queue.
        std::uint64_t kept[64];
        std::vector<unsigned> diag_submitted;  // captured lists in this ExecuteCommandLists (diag_pool_submitted)
        struct UploadScope {
            bool on = false;
            ~UploadScope() {
                if (on) d3d12::end_deferred_uploads();
            }
        } uploads;
        if constexpr (K == ChildKind::queue && Fwd == 10) {
            BT_SECTION("probe.execute_lists (title sync, tables)");
            bootytrap::copy_heaps::note_execute();
            if (const char* v = std::getenv("BOOTYTRAP_SYNC_UPLOADS"); !v || *v != '1') {
                d3d12::begin_deferred_uploads();
                uploads.on = true;
            }
            refresh_title_textures();
            release_retired_textures();
            const auto count = static_cast<std::uint32_t>(a1);
            const auto* lists = reinterpret_cast<void* const*>(a2);
            if (lists && count && bootytrap::diag::on()) {
                std::string order;
                for (std::uint32_t i = 0; i < count; ++i)
                    if (list_probe::is_probe(lists[i]))
                        order += " L" + std::to_string(static_cast<const list_probe::Probe*>(lists[i])->id);
                bootytrap::diag::log("QUEUE %p execute%s", static_cast<void*>(self), order.c_str());
            }
            if (lists && count) {
                std::uint32_t probes = 0, n = 0;
                // Every table the lists bind, once: a table bound in many lists or many times is walked once
                // (its reads go through the BAR-mapped arena, sp89)
                std::unordered_map<std::uint64_t, std::uint32_t> tables;
                for (std::uint32_t i = 0; i < count; ++i) {
                    if (list_probe::is_probe(lists[i])) {
                        ++probes;
                        const auto* probe = static_cast<const list_probe::Probe*>(lists[i]);
                        if (probe->stop_here) {
                            const std::string dir = bootytrap::run_report::write_package(
                                "stop", "stopped before the first BVH build was submitted (BOOTYTRAP_STOP_AT=bvh)");
                            BT_INFO("list-probe", "first BVH build reached: run ended before submitting it; package in "
                                    "%s\n", dir.c_str());
                            std::fflush(stdout);
                            std::fflush(stderr);
                            TerminateProcess(GetCurrentProcess(), 0x53544F50);  // "STOP"
                        }
                        if (bootytrap::label_trace_lists() && !probe->label_writes.empty()) {
                            static std::atomic<int> told{0};
                            if (told.fetch_add(1, std::memory_order_relaxed) < 200000)
                                BT_INFO("label trace", "L%u executed on queue %p (real %p) (closed at %lld ms, now %lld ms) with %zu label "
                                        "write(s), first 0x%llx = 0x%llx, on thread %lu\n", probe->id,
                                        static_cast<void*>(self), static_cast<void*>(self->real), probe->closed_ms,
                                        bootytrap::label_trace_ms(), probe->label_writes.size(),
                                        (unsigned long long)probe->label_writes[0].first,
                                        (unsigned long long)probe->label_writes[0].second, GetCurrentThreadId());
                        }
                        if (probe->open) {
                            static auto& open_exec = bootytrap::stats::named("lists.executed_while_open");
                            if (open_exec.fetch_add(1, std::memory_order_relaxed) < 8)
                                BT_WARN("list-probe", "list %u executed while still open: not submitted\n", probe->id);
                        }
                        if (probe->executed) {
                            static auto& again = bootytrap::stats::named("lists.executed_again_before_reset");
                            again.fetch_add(1, std::memory_order_relaxed);
                        }
                        const_cast<list_probe::Probe*>(probe)->executed = true;
                        static auto& executed = bootytrap::stats::named("lists.executed");
                        executed.fetch_add(1, std::memory_order_relaxed);
                        for (const auto& [table, count] : probe->tables) {
                            auto& most = tables[table];
                            most = std::max<std::uint32_t>(most, count);
                        }
                        if (probe->diag) {
                            diag_tables(*probe);
                            diag_submitted.push_back(probe->id);
                        }
                        if (probe->real && !probe->open && n < std::size(kept))
                            kept[n++] = reinterpret_cast<std::uint64_t>(probe->real);
                    } else if (n < std::size(kept)) {
                        kept[n++] = reinterpret_cast<std::uint64_t>(lists[i]);
                    }
                }
                std::vector<std::pair<std::uint64_t, unsigned>> buffer_tables;
                buffer_tables.reserve(tables.size());
                for (const auto& [table, most] : tables) {
                    d3d12::sync_table_descriptors(table, most);
                    // as far as its descriptors are copied: FSPX 519dbd1b reads its loop count through descriptor 60,
                    // whose buffer kept stale bytes when only the first 16 were synced (h10-h13)
                    buffer_tables.push_back({table, most});
                }
                d3d12::sync_tables_buffers(buffer_tables);
                if (probes) d3d12::diff_placed_heaps();
                if (probes) {
                    static std::atomic<std::uint64_t> executes{0};
                    const std::uint64_t e = executes.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (e <= 4 || e % 1000 == 0) {
                        BT_INFO("list-probe", "queue ExecuteCommandLists #%llu with %u probe list(s) "
                                     "of %u: not submitted\n", static_cast<unsigned long long>(e), probes, count);
                    }
                    if (n == 0) return 0;
                    a1 = n;
                    a2 = reinterpret_cast<std::uint64_t>(kept);
                }
            }
        }

        // The PC vtable entry with the real object as `this`; integer/pointer arguments, the hidden struct-return
        // pointer and stack arguments keep their positions, as in the device proxy.
        using ForwardFn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t);
        auto fn = reinterpret_cast<ForwardFn>(self->real_vtable[Fwd]);
        if constexpr (K == ChildKind::queue && Fwd == 10) {
            const std::uint64_t result =
                Slot == 35 ? fn(self->real, static_cast<std::uint32_t>(a1), a2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                           : fn(self->real, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14);
            if (!diag_submitted.empty())
                list_probe::diag_pool_submitted(static_cast<ID3D12CommandQueue*>(self->real), diag_submitted);
            return result;
        }
        return fn(self->real, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14);
    }
}

template <ChildKind K, std::size_t... I>
void fill_child_vtable(void** vtable, std::index_sequence<I...>) {
    ((vtable[I] = reinterpret_cast<void*>(&child_slot<K, static_cast<unsigned>(I)>)), ...);
}

// True when the fault logger is installed (once per process; a failure is logged once).
bool install_table_overrun_handler() {
    static const bool installed = [] {
        if (AddVectoredExceptionHandler(0, &table_overrun_handler)) return true;
        BT_WARN("d3d12_xs", "AddVectoredExceptionHandler failed (error %lu); a slot past a queue or "
                     "fence proxy table faults without being named\n", GetLastError());
        return false;
    }();
    return installed;
}

template <ChildKind K>
void** get_child_vtable() {
    static void** vtable = [] {
        using S = ChildStats<K>;
        constexpr std::size_t bytes = S::kSlots * sizeof(void*);
        SYSTEM_INFO system{};
        GetSystemInfo(&system);
        const SIZE_T page = system.dwPageSize;
        if (void* base = page >= bytes ? VirtualAlloc(nullptr, kTableRegion, MEM_RESERVE, PAGE_NOACCESS) : nullptr) {
            if (VirtualAlloc(base, page, MEM_COMMIT, PAGE_READWRITE)) {
                auto* table = reinterpret_cast<void**>(static_cast<char*>(base) + page - bytes);
                fill_child_vtable<K>(table, std::make_index_sequence<S::kSlots>{});
                DWORD old = 0;
                if (!VirtualProtect(base, page, PAGE_READONLY, &old))  // the table works, but stays writable
                    BT_WARN("d3d12_xs", "%s proxy table stays writable (VirtualProtect error %lu)\n",
                                 child_kind_name<K>(), GetLastError());
                S::table_begin.store(reinterpret_cast<std::uintptr_t>(table), std::memory_order_release);
                S::region_end.store(reinterpret_cast<std::uintptr_t>(base) + kTableRegion, std::memory_order_release);
                // table_end is what "guarded" means (command_object_tables_guarded, the fault logger): set only when
                // a fault past the table will be named. Without the logger the region still faults, unnamed.
                if (install_table_overrun_handler())
                    S::table_end.store(reinterpret_cast<std::uintptr_t>(base) + page, std::memory_order_release);
                return table;
            }
            VirtualFree(base, 0, MEM_RELEASE);
        }
        // No reservation: the table still works, but a slot past it is not caught.
        BT_INFO("d3d12_xs", "%s proxy table without a guard region\n", child_kind_name<K>());
        static void* storage[S::kSlots];
        fill_child_vtable<K>(storage, std::make_index_sequence<S::kSlots>{});
        return storage;
    }();
    return vtable;
}

// Wraps `created` (one reference, owned by the proxy on success, released on failure) and returns `riid` from the
// proxy through `out`.
template <ChildKind K>
HRESULT wrap_child(IUnknown* created, DeviceProxy* device, const IID* riid, void** out) {
    if (!created) return E_FAIL;
    ChildProxy* proxy = new (std::nothrow) ChildProxy;
    if (!proxy) {
        created->Release();
        return E_OUTOFMEMORY;
    }
    proxy->vtable = get_child_vtable<K>();
    proxy->real = created;
    proxy->device = device;
    proxy->real_vtable = *reinterpret_cast<void***>(created);
    if constexpr (K == ChildKind::queue) {
        proxy->slot_count = kQueuePublicSlots;
    } else if constexpr (K == ChildKind::fence) {
        proxy->slot_count = supports_iid(created, __uuidof(ID3D12Fence1)) ? kFence1PublicSlots : kFencePublicSlots;
    } else {
        proxy->slot_count = kAllocatorPublicSlots;
    }
    proxy->refs.store(1, std::memory_order_relaxed);
    proxy_add_ref(device);  // the object keeps its Xbox-ABI device alive for GetDevice

    const HRESULT hr = child_query_interface<K>(proxy, riid, out);
    if (FAILED(hr)) {
        destroy_child(proxy);  // no reference escaped
        return hr;
    }
    // Titles create fences at run time: the first proxy of each kind is logged, every one only with XS_TRACE.
    static std::atomic<bool> logged{false};
    if (!d3d12_trace::enabled() && (!logged.exchange(true, std::memory_order_relaxed) || trace_enabled()))
        BT_INFO("d3d12_xs", "%s proxy %p wraps %p (device proxy %p, %u public slots)\n",
                     child_kind_name<K>(), static_cast<void*>(proxy), static_cast<void*>(created),
                     static_cast<void*>(device), proxy->slot_count);
    proxy->refs.fetch_sub(1, std::memory_order_relaxed);  // drop the creation reference; `out` holds the caller's
    return S_OK;
}

// Calls the real device's slot `Slot` with these five words in the positions the thunk received them (see "A thunk
// declares 14 argument words" at the top: no word may move to another stack position on the way).
template <unsigned Slot>
std::uint64_t forward_device(DeviceProxy* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                             std::uint64_t a4, std::uint64_t a5) {
    using Fn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                      std::uint64_t);
    return reinterpret_cast<Fn>(self->real_vtable[Slot])(self->real, a1, a2, a3, a4, a5);
}

// The console device's methods by slot (its function tables in order, after IUnknown and ID3D12Object) and the PC
// device's slot of the method with that name, -1 where the PC has none (the console's own methods)
struct XboxDeviceMethod {
    const char* name;
    int pc;
};
constexpr XboxDeviceMethod kXboxDeviceMethods[] = {
    {"QueryInterface", 0},
    {"AddRef", 1},
    {"Release", 2},
    {"GetPrivateData", 3},
    {"SetPrivateData", 4},
    {"SetPrivateDataInterface", 5},
    {"SetName", 6},
    {"GetNodeCount", 7},
    {"CreateCommandQueue", 8},
    {"CreateCommandAllocator", 9},
    {"CreateGraphicsPipelineState", 10},
    {"CreateComputePipelineState", 11},
    {"CreateCommandList", 12},
    {"CheckFeatureSupport", 13},
    {"CreateDescriptorHeap", 14},
    {"GetDescriptorHandleIncrementSize", 15},
    {"CreateRootSignature", 16},
    {"CreateConstantBufferView", 17},
    {"CreateShaderResourceView", 18},
    {"CreateUnorderedAccessView", 19},
    {"CreateRenderTargetView", 20},
    {"CreateDepthStencilView", 21},
    {"CreateSampler", 22},
    {"CopyDescriptors", 23},
    {"CopyDescriptorsSimple", 24},
    {"GetResourceAllocationInfo", 25},
    {"GetCustomHeapProperties", 26},
    {"CreateCommittedResource", 27},
    {"CreateHeap", 28},
    {"CreatePlacedResource", 29},
    {"CreateReservedResource", 30},
    {"CreateSharedHandle", 31},
    {"OpenSharedHandle", 32},
    {"OpenSharedHandleByName", 33},
    {"MakeResident", 34},
    {"Evict", 35},
    {"CreateFence", 36},
    {"GetDeviceRemovedReason", 37},
    {"GetCopyableFootprints", 38},
    {"CreateQueryHeap", 39},
    {"SetStablePowerState", 40},
    {"CreateCommandSignature", 41},
    {"GetResourceTiling", 42},
    {"GetAdapterLuid", 43},
    {"CreatePlacedResourceX", -1},
    {"CreateComponentPlacedResourceX", -1},
    {"CreatePlacedShaderResourceViewX", -1},
    {"CreatePlacedUnorderedAccessViewX", -1},
    {"CreateCommandQueueX", -1},
    {"SetDriverHintX", -1},
    {"SetHangCallbacksX", -1},
    {"ReportGpuHangX", -1},
    {"SetDebugFlagsX", -1},
    {"GetDebugFlagsX", -1},
    {"SetDebugCallbackX", -1},
    {"CreateDerivedGraphicsPipelineStateX", -1},
    {"SerializeGraphicsPipelineStateX", -1},
    {"DeserializeGraphicsPipelineStateX", -1},
    {"EnableManualGraphicsTLBInvalidationX", -1},
    {"GetDefaultMSAAParametersX", -1},
    {"CreateGraphicsPipelineStateX", -1},
    {"CreateSamplerX", -1},
    {"CreateComputePipelineStateX", -1},
    {"CreateDerivedComputePipelineStateX", -1},
    {"RegisterCustomFenceLocationX", -1},
    {"UnregisterCustomFenceLocationX", -1},
    {"SerializeComputePipelineStateX", -1},
    {"DeserializeComputePipelineStateX", -1},
    {"GetGpuHardwareConfigurationX", -1},
    {"SetDebugErrorFilterX", -1},
    {"CreatePlacedRawShaderResourceViewX", -1},
    {"CreatePlacedRawUnorderedAccessViewX", -1},
    {"SetGpuMemoryPriorityX", -1},
    {"CreateCommandListX", -1},
    {"RegisterPagePoolX", -1},
    {"UnregisterPagePoolX", -1},
    {"CreateCommittedResourceX", -1},
    {"CreateComponentPlacedResourceX1", -1},
    {"SetFrameIntervalX", -1},
    {"ScheduleFrameEventX", -1},
    {"WaitFrameEventX", -1},
    {"GetFrameStatisticsX", -1},
    {"CreateCounterSetX", -1},
    {"CreatePipelineLibrary", 44},
    {"SetEventOnMultipleFenceCompletion", 45},
    {"SetResidencyPriority", 46},
    {"CreatePipelineState", 47},
    {"OpenExistingHeapFromAddress", 48},
    {"OpenExistingHeapFromFileMapping", 49},
    {"EnqueueMakeResident", 50},
    {"CreateCommandList1", 51},
    {"CreateProtectedResourceSession", 52},
    {"CreateCommittedResource1", 53},
    {"CreateHeap1", 54},
    {"CreateReservedResource1", 55},
    {"GetResourceAllocationInfo1", 56},
    {"CreateLifetimeTracker", 57},
    {"RemoveDevice", 58},
    {"EnumerateMetaCommands", 59},
    {"EnumerateMetaCommandParameters", 60},
    {"CreateMetaCommand", 61},
    {"CreateStateObject", 62},
    {"GetRaytracingAccelerationStructurePrebuildInfo", 63},
    {"CheckDriverMatchingIdentifier", 64},
    {"StoreDXRStateObjectDescX_DeprecatedUnused", -1},
    {"SetBackgroundProcessingMode", 65},
    {"GetResourceAllocationInfo2", 68},
    {"CreateCommittedResource2", 69},
    {"CreatePlacedResource1", 70},
    {"CreateSamplerFeedbackUnorderedAccessViewX", -1},
    {"GetCopyableFootprints1", 72},
    {"CreateMinMipShaderResourceViewX", -1},
    {"GetRaytracingAccelerationStructurePrebuildInfoX", -1},
    {"GetShaderResourceViewPRTLODIndexX", -1},
    {"SetShaderResourceViewPRTLODIndexX", -1},
    {"AddBlobToGpuHangDumpX", -1},
    {"RegisterPagePool2X", -1},
    {"SetShaderRecompileCallbackX", -1},
    {"SetCompileTimeShaderPdbPathX", -1},
    {"XboxReserved1", -1},
};

int xbox_device_pc_slot(unsigned slot) {
    return slot < std::size(kXboxDeviceMethods) ? kXboxDeviceMethods[slot].pc : -1;
}

// A device slot this layer does not forward: never silent. The first call of each, with its arguments, goes to the
// log and errors.log (its own kind there), every call to the error counts.
void note_device_unforwarded(unsigned slot, const char* why, std::uint64_t a1, std::uint64_t a2) {
    const char* name = slot < std::size(kXboxDeviceMethods) ? kXboxDeviceMethods[slot].name : "unknown";
    char key[112], line[320];
    std::snprintf(key, sizeof(key), "device slot %u (%s) not forwarded", slot, name);
    std::snprintf(line, sizeof(line), "[rt] d3d12_xs: %s: %s; first args 0x%llx 0x%llx", key, why,
                  (unsigned long long)a1, (unsigned long long)a2);
    if (bootytrap::errors::note("d3d12_xs", key, line)) BT_INFO("d3d12_xs", "%s\n", line + 15);
}

// A device slot past the PC device's vtable (the real device predates the interface): E_NOTIMPL, logged once per
// slot. The generic thunk and the slots the proxy handles itself (31/34/35/45/46/50, 75) log the same line.
HRESULT refuse_beyond_device(unsigned slot, unsigned slot_count) {
    bool expected = false;
    if (slot < kMaxSlots && g_beyond_warned[slot].compare_exchange_strong(expected, true, std::memory_order_relaxed))
        BT_INFO("d3d12_xs", "device slot %u (%s) is beyond the PC device vtable (%u slots); returning "
                     "E_NOTIMPL\n",
                     slot, slot_name(slot), slot_count);
    return E_NOTIMPL;
}

// Device slot 8: CreateCommandQueue(desc, riid, out). Without an output it is the device's own capability answer
// (S_FALSE for a valid description on the PC), as #558 does for slot 14.
HRESULT proxy_create_command_queue(DeviceProxy* self, const D3D12_COMMAND_QUEUE_DESC* desc, const IID* riid,
                                   void** out) {
    note_slot(8);
    if (out) *out = nullptr;  // _COM_Outptr_: NULL on every failure, as slots 14/62/76
    if (!riid) return E_POINTER;
    // The caller's null output goes to the real device on purpose: its answer (S_FALSE, E_UNEXPECTED, ...) is the
    // one to give, although the SDK annotates the parameter as required.
#pragma warning(suppress : 6387)
    if (!out) return self->real->CreateCommandQueue(desc, *riid, nullptr);
    // Console queue flags beyond the PC's one (DISABLE_GPU_TIMEOUT, 0x1): the retail executable asks for a compute
    // queue with flags 0x2 through slot 48 (RVA 0x2478853). ASSUMPTION: a console scheduling hint with no PC
    // counterpart; the PC runtime refuses unknown flags with E_INVALIDARG, so they are dropped (logged once per value).
    D3D12_COMMAND_QUEUE_DESC pc_desc{};
    if (desc) {
        pc_desc = *desc;
        const auto console_flags = static_cast<unsigned>(desc->Flags) &
                                   ~static_cast<unsigned>(D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT);
        if (console_flags) {
            static std::atomic<unsigned> logged{0};
            if ((logged.fetch_or(console_flags, std::memory_order_relaxed) & console_flags) != console_flags) {
                BT_INFO("d3d12_xs", "CreateCommandQueue: dropping console queue flags 0x%x (type %d)\n",
                             console_flags, static_cast<int>(desc->Type));
            }
            pc_desc.Flags = static_cast<D3D12_COMMAND_QUEUE_FLAGS>(static_cast<unsigned>(desc->Flags) & ~console_flags);
        }
        desc = &pc_desc;
    }
    void* created = nullptr;
    const HRESULT hr = self->real->CreateCommandQueue(desc, __uuidof(ID3D12CommandQueue), &created);
    if (FAILED(hr)) return hr;
    return wrap_child<ChildKind::queue>(static_cast<IUnknown*>(created), self, riid, out);
}

// Xbox device slot 78 (public HLE): SetFrameIntervalX(output, interval_us, latency, flags). The output and flags are
// not used before a presenter exists. The period is a vblank period in microseconds in the public samples (16667 for
// 60 Hz), and latency is the allowed frames in flight. S_OK even for 0: a boot must not abort here, and nothing paces.
HRESULT proxy_set_frame_interval_x(DeviceProxy* self, std::uint64_t output, std::uint64_t interval_us,
                                   std::uint64_t latency, std::uint64_t flags) {
    (void)output;
    (void)flags;
    self->frame_interval_us.store(static_cast<std::uint32_t>(interval_us), std::memory_order_relaxed);
    self->frame_latency.store(static_cast<std::uint32_t>(latency ? latency : 1), std::memory_order_relaxed);
    return S_OK;
}

// Xbox device slot 79 (public HLE): ScheduleFrameEventX(event, offset_us, pEvent, flags); our pacer has only the origin.
HRESULT proxy_schedule_frame_event_x(DeviceProxy* self, std::uint64_t event, std::uint64_t offset_us,
                                     std::uint64_t flags) {
    (void)event;
    (void)offset_us;
    (void)flags;
    self->frame_event_scheduled.store(true, std::memory_order_relaxed);
    return S_OK;
}

// Xbox device slot 80: WaitFrameEventX(event, timeout_ms, reserved, flags, &token). The retail executable calls it in
// its present function (FUN_142481e90) twice: right after PresentX for the next frame's token, as (0 = the origin
// event, timeout 0, 0, flags 2, &token) with an int3 on a failed HRESULT (RVA 0x2482448); and on another path as
// (2, INFINITE, 0, 0, &local) (RVA 0x2482405). So the origin call must succeed, and it is where the frame is paced: it
// waits on the device pacer (SetFrameIntervalX's period, 33333 us from the title, so 30 frames a second) for the next
// origin and hands out that token. Without an interval yet, or for any other event, it returns at once with a fresh
// token as before. A null token pointer is E_POINTER, as a _Out_ parameter.
HRESULT proxy_wait_frame_event_x(DeviceProxy* self, std::uint64_t event, std::uint64_t timeout_ms,
                                 std::uint64_t flags, std::uint64_t token_word) {
    (void)timeout_ms;
    auto* token = reinterpret_cast<std::uint64_t*>(token_word);
    if (!token) return E_POINTER;
    {   // which waits the title makes, by (event, flags): logged at 1, 2, 4, ... calls of each
        static std::mutex mutex;
        static std::map<std::uint64_t, std::uint64_t> calls;
        std::lock_guard lock(mutex);
        const std::uint64_t n = ++calls[(event << 32) | (flags & 0xffffffffu)];
        if ((n & (n - 1)) == 0)
            BT_INFO("d3d12_xs", "WaitFrameEventX event %llu flags 0x%llx timeout %llu: call %llu\n",
                         static_cast<unsigned long long>(event), static_cast<unsigned long long>(flags),
                         static_cast<unsigned long long>(timeout_ms), static_cast<unsigned long long>(n));
    }
    if (event == bootytrap::frame_event_origin && device_pacer().registered()) {
        std::uint64_t paced = 0;
        if (device_pacer().wait_frame_event(bootytrap::frame_event_origin, bootytrap::infinite_timeout_ms,
                                            static_cast<std::uint32_t>(flags), &paced) == bootytrap::pacer_hr::ok) {
            *token = paced;
            return S_OK;
        }
    }
    std::uint64_t value = self->frame_next_token.fetch_add(1, std::memory_order_relaxed);
    if (value == 0) value = self->frame_next_token.fetch_add(1, std::memory_order_relaxed);  // skip the null token
    *token = value;
    return S_OK;
}

// Xbox device slot 73 (public HLE): CreateCommandListX(desc, allocator, initial_state, riid, out). The console call is
// not the PC six-argument form: the type is the first word of D3D12XBOX_COMMAND_LIST_DESC and there is no node mask
// (the HLE passes 0). The second desc word is logged, not interpreted: its public layout is not established.
HRESULT proxy_create_command_list_x(DeviceProxy* self, std::uint64_t desc_word, std::uint64_t allocator_word,
                                    std::uint64_t initial_state_word, const IID* riid, void** out) {
    if (out) *out = nullptr;
    if (!desc_word || !allocator_word) return E_INVALIDARG;
    if (!riid) return E_POINTER;
    if (!out) return E_POINTER;

    std::uint32_t words[2] = {};
    std::memcpy(words, reinterpret_cast<const void*>(desc_word), sizeof(words));
    auto type = static_cast<D3D12_COMMAND_LIST_TYPE>(words[0]);
    if (type != D3D12_COMMAND_LIST_TYPE_DIRECT && type != D3D12_COMMAND_LIST_TYPE_BUNDLE &&
        type != D3D12_COMMAND_LIST_TYPE_COMPUTE && type != D3D12_COMMAND_LIST_TYPE_COPY)
        type = D3D12_COMMAND_LIST_TYPE_DIRECT;  // as the public HLE does

    static std::atomic<bool> logged{false};
    if (first_call(logged))
        BT_INFO("d3d12_xs", "slot 73 CreateCommandListX desc words 0x%08x 0x%08x -> node mask 0, type %d\n",
                     words[0], words[1], static_cast<int>(type));

    // Bootytrap wraps its Vulkan allocators; a PC allocator comes back unwrapped and is passed as it is. Pipeline states
    // are not wrapped by this proxy, so initial_state is already the real object (a proxy there is passed through too).
    auto* allocator = allocator_proxy_real_allocator(reinterpret_cast<void*>(allocator_word));
    if (!allocator) allocator = reinterpret_cast<ID3D12CommandAllocator*>(allocator_word);
    auto* initial_state = reinterpret_cast<ID3D12PipelineState*>(initial_state_word);
    return self->real->CreateCommandList(0, type, allocator, initial_state, *riid, out);
}

// Device slot 36: CreateFence(initial_value, flags, riid, out).
HRESULT proxy_create_fence(DeviceProxy* self, std::uint64_t initial_value, std::uint64_t flags, const IID* riid,
                           void** out) {
    note_slot(36);
    if (out) *out = nullptr;  // as slot 8
    if (!riid) return E_POINTER;
    const auto fence_flags = static_cast<D3D12_FENCE_FLAGS>(static_cast<std::uint32_t>(flags));
#pragma warning(suppress : 6387)  // the caller's null output, on purpose (see slot 8)
    if (!out) return self->real->CreateFence(initial_value, fence_flags, *riid, nullptr);
    void* created = nullptr;
    const HRESULT hr = self->real->CreateFence(initial_value, fence_flags, __uuidof(ID3D12Fence), &created);
    if (FAILED(hr)) return hr;
    return wrap_child<ChildKind::fence>(static_cast<IUnknown*>(created), self, riid, out);
}

// True when `allocator` is one whose consumers resolve allocator proxies: Bootytrap's own Vulkan-layer allocator,
// whose lists (CreateCommandList, Reset) find the real allocator through allocator_proxy_real_allocator. A PC
// runtime allocator does not answer the tag, and its lists would take a proxy for their own allocator.
bool resolves_allocator_proxies(IUnknown* allocator) {
    void* found = nullptr;
    // The tag query adds no reference (d3d12_com_object.h, Object::QueryInterface): nothing to release
    return SUCCEEDED(allocator->QueryInterface(kBootytrapCommandAllocatorTag, &found)) && found;
}

// Device slot 9: CreateCommandAllocator(type, riid, out). An allocator proxy where the list side resolves it (see
// resolves_allocator_proxies); any other allocator goes back unchanged, logged once, so the host runtime's lists
// never see a proxy. Null output and null IID as slot 8.
HRESULT proxy_create_command_allocator(DeviceProxy* self, std::uint64_t type, const IID* riid, void** out) {
    note_slot(9);
    if (out) *out = nullptr;  // as slot 8
    if (!riid) return E_POINTER;
    const auto list_type = static_cast<D3D12_COMMAND_LIST_TYPE>(static_cast<std::uint32_t>(type));
#pragma warning(suppress : 6387)  // the caller's null output, on purpose (see slot 8)
    if (!out) return self->real->CreateCommandAllocator(list_type, *riid, nullptr);
    void* created = nullptr;
    const HRESULT hr = self->real->CreateCommandAllocator(list_type, __uuidof(ID3D12CommandAllocator), &created);
    if (FAILED(hr)) return hr;
    if (!created) return E_FAIL;
    auto* allocator = static_cast<IUnknown*>(created);
    if (!resolves_allocator_proxies(allocator)) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed))
            BT_INFO("d3d12_xs", "allocators of this device are not wrapped: its command lists "
                                 "cannot resolve an allocator proxy\n");
        const HRESULT asked = allocator->QueryInterface(*riid, out);
        allocator->Release();
        return asked;
    }
    return wrap_child<ChildKind::allocator>(allocator, self, riid, out);
}

// Device slot 32: OpenSharedHandle(handle, riid, out). The object is opened as asked; when it is a fence (whatever
// interface was asked for, IUnknown included) the title gets a fence proxy, anything else (heaps, resources) is
// returned unchanged.
HRESULT proxy_open_shared_handle(DeviceProxy* self, std::uint64_t handle, const IID* riid, void** out) {
    note_slot(32);
    if (out) *out = nullptr;  // as slot 8
    if (!riid) return E_POINTER;
    const auto shared = reinterpret_cast<HANDLE>(handle);
    if (!out) return self->real->OpenSharedHandle(shared, *riid, nullptr);
    void* opened = nullptr;
    HRESULT hr = self->real->OpenSharedHandle(shared, *riid, &opened);
    if (FAILED(hr) || !opened) return FAILED(hr) ? hr : E_FAIL;
    void* fence = nullptr;
    if (FAILED(static_cast<IUnknown*>(opened)->QueryInterface(__uuidof(ID3D12Fence), &fence)) || !fence) {
        *out = opened;  // not a fence
        return hr;
    }
    static_cast<IUnknown*>(opened)->Release();
    return wrap_child<ChildKind::fence>(static_cast<IUnknown*>(fence), self, riid, out);
}

// Device slots that take heap, queue or fence objects: the real runtime gets the real objects.
//   31 CreateSharedHandle(object, attributes, access, name, handle)
//   34 MakeResident(count, objects)      35 Evict(count, objects)
//   45 SetEventOnMultipleFenceCompletion(fences, values, count, flags, event)            (ID3D12Device1)
//   46 SetResidencyPriority(count, objects, priorities)                                  (ID3D12Device1)
//   50 EnqueueMakeResident(flags, count, objects, fence, value)                          (ID3D12Device3)
template <unsigned Slot>
HRESULT proxy_unwrapping_call(DeviceProxy* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                              std::uint64_t a4, std::uint64_t a5) {
    note_slot(Slot);
    if (Slot >= self->slot_count) return refuse_beyond_device(Slot, self->slot_count);  // predates the interface
    UnwrappedArray objects;
    std::uint64_t r1 = a1, r2 = a2, r3 = a3, r4 = a4;
    if constexpr (Slot == 31) {
        r1 = unwrap_object(a1);
    } else if constexpr (Slot == 34 || Slot == 35 || Slot == 46) {
        if (!objects.fill(a2, a1)) return E_OUTOFMEMORY;
        if (objects.data()) r2 = objects.data();
    } else if constexpr (Slot == 45) {
        if (!objects.fill(a1, a3)) return E_OUTOFMEMORY;
        if (objects.data()) r1 = objects.data();
    } else if constexpr (Slot == 50) {
        if (!objects.fill(a3, a2)) return E_OUTOFMEMORY;
        if (objects.data()) r3 = objects.data();
        r4 = unwrap_object(a4);
    }
    // r1-r4 differ from a1-a4 only in a position the method takes, so the title's frame has that word.
    return static_cast<HRESULT>(static_cast<std::uint32_t>(forward_device<Slot>(self, r1, r2, r3, r4, a5)));
}

HRESULT proxy_create_descriptor_heap(DeviceProxy* self, const D3D12_DESCRIPTOR_HEAP_DESC* desc, const IID* riid,
                                     void** out) {
    note_slot(14);
    if (out) *out = nullptr;  // _COM_Outptr_: NULL on every failure, as the PC device does
    if (!riid) return E_POINTER;
    // No output: a capability check, answered by the device (S_FALSE, as on the PC).
    if (!out) return self->real->CreateDescriptorHeap(desc, *riid, nullptr);

    void* created = nullptr;
    HRESULT hr = self->real->CreateDescriptorHeap(desc, __uuidof(ID3D12DescriptorHeap), &created);
    if (FAILED(hr) || !created) return FAILED(hr) ? hr : E_FAIL;

    ID3D12DescriptorHeap* heap = static_cast<ID3D12DescriptorHeap*>(created);
    hr = create_heap_proxy(heap, self, *riid, out);
    if (FAILED(hr)) heap->Release();
    return hr;
}

// The Xbox slot 62 takes two more words between the description and the IID: (desc, w2, w3, riid, out). Measured
// on the package's XboxBvhBuilder.dll (its constructor passes w2 = w3 = 0 and IID_ID3D12PipelineState in the fourth
// argument), as the prior art had recorded. Their meaning is unknown; non-zero values are logged once.
HRESULT proxy_create_compute_pipeline_state(DeviceProxy* self, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                            std::uint64_t w2, std::uint64_t w3, const IID* riid, void** out) {
    note_slot(62);
    if (w2 || w3) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed))
            BT_INFO("d3d12_xs", "slot 62 extra words 0x%llx 0x%llx (ignored)\n",
                         static_cast<unsigned long long>(w2), static_cast<unsigned long long>(w3));
    }
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!riid) return E_POINTER;
    return self->real->CreateComputePipelineState(desc, *riid, out);
}

// The Xbox slot 67 creates a compute pipeline from native GPU code: (desc, riid, out), named
// DeserializeComputePipelineStateX in amd_fidelityfx_upscaler_xbox.dll's messages (call at RVA 0x56d9). The desc
// passes the root signature at +0x00, followed by pointer/size pairs for the shader's FSPX entries (docs/fspx.md):
// kind 0 (dispatch state) at +0x08/+0x10, kind 1 at +0x18/+0x20, kind 6 (the RDNA2 program) at +0x28/+0x30, and
// kind 7 (records) at +0x38/+0x40. Translates the console description to a standard D3D12_COMPUTE_PIPELINE_STATE_DESC
// with CS bytecode pointing at kind 6 and routes it to CreateComputePipelineState on the PC device (slot 11), which
// on the Vulkan device resolves through the translator. The PC slot 67 is CreateProtectedResourceSession1.
// DEBUG, uncommitted: with BOOTYTRAP_FSPX_DUMP, the title's whole native compute program store, once: the
// std::unordered_map whose pointer is at 0x1475ddb90 (made by FUN_140938790, read by FUN_142480050), list sentinel at
// +0x128 and size at +0x130, each node {next, prev, key, description at +0x18}. Every program is written as
// <dir>\store\<sha256>.fspx, and <dir>\store.tsv lists key, payload name and the parts' sizes: what a static extractor
// of shaders.rpf must reproduce.
// A console resource's flags as PC D3D12 flags: the PC bits only (the console's above 0x400 are not PC flags), and
// without ALLOW_UNORDERED_ACCESS on a depth-stencil resource. The console allows both on one texture (a 768x768x6 D16
// shadow cube at boot); PC D3D12 refuses the pair and a Vulkan depth image cannot be a storage image, so the depth use
// is kept and a UAV of it, if the title makes one, is what fails.
D3D12_RESOURCE_FLAGS pc_resource_flags(std::uint32_t xbox_flags) {
    std::uint32_t flags = xbox_flags & 0x7ffu;
    if ((flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) && (flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
        flags &= ~std::uint32_t(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
            BT_DEBUG("d3d12_xs", "a depth-stencil resource that also allows UAVs is made without UAV use\n");
    }
    return static_cast<D3D12_RESOURCE_FLAGS>(flags);
}

void dump_native_store(const std::wstring& dir) {
    struct Desc {
        void* root_signature;
        const void* part[8];  // kind0, size, kind1, size, kind6, size, kind7, size
    };
    const auto store = *reinterpret_cast<const std::uint8_t* const*>(0x1475ddb90ull);
    if (!store) {
        BT_DEBUG("native store", "not created yet\n");
        return;
    }
    const auto head = *reinterpret_cast<const std::uint8_t* const*>(store + 0x128);
    const auto count = *reinterpret_cast<const std::uint64_t*>(store + 0x130);
    BT_DEBUG("native store", "at %p: %llu programs", static_cast<const void*>(store),
                 static_cast<unsigned long long>(count));
    if (!head || count > 1000000) return;
    CreateDirectoryW((dir + L"\\store").c_str(), nullptr);
    std::FILE* tsv = _wfopen((dir + L"\\store.tsv").c_str(), L"w");
    std::uint64_t written = 0, refused = 0;
    const std::uint8_t* node = *reinterpret_cast<const std::uint8_t* const*>(head);
    for (std::uint64_t i = 0; node && node != head && i < count + 1; ++i) {
        const std::uint64_t key = *reinterpret_cast<const std::uint64_t*>(node + 0x10);
        const auto* d = reinterpret_cast<const Desc*>(node + 0x18);
        const auto size = [&](int k) { return reinterpret_cast<std::uint64_t>(d->part[2 * k + 1]); };
        const bootytrap::FspxPart parts[] = {{0, d->part[0], size(0)}, {1, d->part[2], size(1)},
                                           {6, d->part[4], size(2)}, {7, d->part[6], size(3)}};
        const std::vector<std::uint8_t> payload = bootytrap::fspx_payload_from_parts(parts);
        if (payload.empty()) {
            ++refused;
        } else {
            const std::string name = bootytrap::sha256_hex(payload);
            const std::wstring path = dir + L"\\store\\" + std::wstring(name.begin(), name.end()) + L".fspx";
            if (std::FILE* f = _wfopen(path.c_str(), L"wb")) {
                std::fwrite(payload.data(), 1, payload.size(), f);
                std::fclose(f);
                ++written;
            }
            if (tsv)
                std::fprintf(tsv, "%016llx\t%s\t%llu\t%llu\t%llu\t%llu\n", static_cast<unsigned long long>(key),
                             name.c_str(), static_cast<unsigned long long>(size(0)),
                             static_cast<unsigned long long>(size(1)), static_cast<unsigned long long>(size(2)),
                             static_cast<unsigned long long>(size(3)));
        }
        node = *reinterpret_cast<const std::uint8_t* const*>(node);
    }
    if (tsv) std::fclose(tsv);
    BT_INFO("native store", "%llu programs written to store\\, %llu refused\n",
                 static_cast<unsigned long long>(written), static_cast<unsigned long long>(refused));
}

HRESULT proxy_create_compute_pipeline_from_native_code(DeviceProxy* self, const void* desc,
                                                       const IID* riid, void** out) {
    note_slot(67);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!desc) return E_INVALIDARG;
    if (!riid) return E_POINTER;

    // FSPX description layout (docs/fspx.md §How the DLL reads it):
    struct XboxNativeComputePipelineStateDesc {
        ID3D12RootSignature* root_signature;  // +0x00
        const void* kind0;                    // +0x08: dispatch state
        std::uint64_t kind0_size;             // +0x10: 28 bytes
        const void* kind1;                    // +0x18: unknown
        std::uint64_t kind1_size;             // +0x20: 20 bytes
        const void* kind6;                    // +0x28: RDNA2 program code
        std::uint64_t kind6_size;             // +0x30: program size in bytes
        const void* kind7;                    // +0x38: resource/hash records
        std::uint64_t kind7_size;             // +0x40: records size in bytes
    };
    const auto* xbox_desc = static_cast<const XboxNativeComputePipelineStateDesc*>(desc);

    D3D12_COMPUTE_PIPELINE_STATE_DESC pc_desc{};
    pc_desc.pRootSignature = xbox_desc->root_signature;
    pc_desc.CS.pShaderBytecode = xbox_desc->kind6;
    pc_desc.CS.BytecodeLength = static_cast<SIZE_T>(xbox_desc->kind6_size);
    // With kind 0 (the DLL always passes it: its reader refuses a payload without one), the four pairs go on as one
    // FSPX payload, so the device matches the program by its kind-6 and kind-0 keys (docs/fspx.md, "Build and run-time
    // lookup"): two programs with the same code and different dispatch state stay apart. Every pair is checked before
    // it is read (bootytrap::fspx_payload_from_parts); an inconsistent one refuses the call. Without kind 0 the kind-6
    // bytes go on alone, as before.
    std::vector<std::uint8_t> payload;
    if (xbox_desc->kind0 || xbox_desc->kind0_size) {
        const bootytrap::FspxPart parts[] = {{0, xbox_desc->kind0, xbox_desc->kind0_size},
                                           {1, xbox_desc->kind1, xbox_desc->kind1_size},
                                           {6, xbox_desc->kind6, xbox_desc->kind6_size},
                                           {7, xbox_desc->kind7, xbox_desc->kind7_size}};
        payload = bootytrap::fspx_payload_from_parts(parts);
        if (payload.empty()) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed))
                BT_INFO("d3d12_xs", "slot 67 refused: a pointer/size pair is inconsistent or too large "
                             "(kind0 %llu B, kind1 %llu B, kind6 %llu B, kind7 %llu B)\n",
                             static_cast<unsigned long long>(xbox_desc->kind0_size),
                             static_cast<unsigned long long>(xbox_desc->kind1_size),
                             static_cast<unsigned long long>(xbox_desc->kind6_size),
                             static_cast<unsigned long long>(xbox_desc->kind7_size));
            return E_INVALIDARG;
        }
        pc_desc.CS.pShaderBytecode = payload.data();
        pc_desc.CS.BytecodeLength = payload.size();
        // BOOTYTRAP_FSPX_DUMP=<dir>: each distinct payload as <dir>/<sha256>.fspx, for tools/fspx_unpack.py: the title
        // passes native programs from its data files here, which the build's corpus does not see.
        static const std::wstring dump_dir = [] {
            wchar_t text[MAX_PATH] = {};
            const DWORD n = GetEnvironmentVariableW(L"BOOTYTRAP_FSPX_DUMP", text, MAX_PATH);
            return n && n < MAX_PATH ? std::wstring(text) : std::wstring();
        }();
        if (!dump_dir.empty()) {
            static std::once_flag store_once;
            std::call_once(store_once, [] {
                wchar_t text[MAX_PATH] = {};
                if (GetEnvironmentVariableW(L"BOOTYTRAP_FSPX_DUMP", text, MAX_PATH)) dump_native_store(text);
            });
            static std::mutex dumped_mutex;
            static std::set<std::string> dumped;
            const std::string name = bootytrap::sha256_hex(payload);
            bool fresh = false;
            {
                std::lock_guard lock(dumped_mutex);
                fresh = dumped.insert(name).second;
            }
            if (fresh) {
                const std::wstring path = dump_dir + L"\\" + std::wstring(name.begin(), name.end()) + L".fspx";
                if (std::FILE* f = _wfopen(path.c_str(), L"wb")) {
                    std::fwrite(payload.data(), 1, payload.size(), f);
                    std::fclose(f);
                }
            }
            if (fresh) {
                // Where the program's code was loaded from: the request whose destination holds it, and for a request
                // that copied from memory, the one that filled that memory.
                static std::mutex sources_mutex;
                std::lock_guard lock(sources_mutex);
                static std::FILE* sources = _wfopen((dump_dir + L"\\sources.tsv").c_str(), L"w");
                if (sources) {
                    const auto code = reinterpret_cast<std::uintptr_t>(xbox_desc->kind6);
                    bootytrap::dstorage_trace::Record hit, from;
                    const auto narrow = [](const std::wstring& w) {
                        char text[520] = {};
                        WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, text, sizeof(text) - 1, nullptr, nullptr);
                        return std::string(text);
                    };
                    if (bootytrap::dstorage_trace::find(code, hit)) {
                        std::string origin = "-";
                        if (hit.source && bootytrap::dstorage_trace::find(hit.source, from))
                            origin = narrow(from.file) + "@0x" + std::to_string(from.offset) + "+" +
                                     std::to_string(hit.source - from.dest) + " opt 0x" + std::to_string(from.options);
                        std::fprintf(sources, "%s\t%s\t%llu\t%u\t%llu\t0x%llx\t%llu\t%s\n", name.c_str(),
                                     hit.file.empty() ? "memory" : narrow(hit.file).c_str(),
                                     static_cast<unsigned long long>(hit.offset), hit.source_size,
                                     static_cast<unsigned long long>(hit.dest_end - hit.dest),
                                     static_cast<unsigned long long>(hit.options),
                                     static_cast<unsigned long long>(code - hit.dest), origin.c_str());
                    } else {
                        std::fprintf(sources, "%s\tnot-from-dstorage\t0x%llx\n", name.c_str(),
                                     static_cast<unsigned long long>(code));
                    }
                    // The other parts: kind 0 (dispatch state), 1 and 7, each as file@offset+within, size.
                    const std::pair<int, std::pair<const void*, std::uint64_t>> others[] = {
                        {0, {xbox_desc->kind0, xbox_desc->kind0_size}},
                        {1, {xbox_desc->kind1, xbox_desc->kind1_size}},
                        {7, {xbox_desc->kind7, xbox_desc->kind7_size}}};
                    for (const auto& [kind, part] : others) {
                        const auto at = reinterpret_cast<std::uintptr_t>(part.first);
                        bootytrap::dstorage_trace::Record r;
                        if (at && bootytrap::dstorage_trace::find(at, r))
                            std::fprintf(sources, "%s\tkind%d\t%s\t%llu\t%u\t%llu\t0x%llx\t%llu\t%llu\n",
                                         name.c_str(), kind, r.file.empty() ? "memory" : narrow(r.file).c_str(),
                                         static_cast<unsigned long long>(r.offset), r.source_size,
                                         static_cast<unsigned long long>(r.dest_end - r.dest),
                                         static_cast<unsigned long long>(r.options),
                                         static_cast<unsigned long long>(at - r.dest),
                                         static_cast<unsigned long long>(part.second));
                        else
                            std::fprintf(sources, "%s\tkind%d\tnot-from-dstorage\t0x%llx\t%llu\n", name.c_str(), kind,
                                         static_cast<unsigned long long>(at),
                                         static_cast<unsigned long long>(part.second));
                    }
                    std::fflush(sources);
                }
            }
        }
    }

    pc_desc.NodeMask = 0;
    pc_desc.CachedPSO = {nullptr, 0};
    pc_desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;

    // Every failed call is logged with its number: the DLL creates its pipelines one after the other, and only the
    // first call of a slot is announced, so a miss on a later program would otherwise read as the first call's.
    static std::atomic<std::uint64_t> calls{0};
    const std::uint64_t call = calls.fetch_add(1, std::memory_order_relaxed) + 1;
    const HRESULT hr = self->real->CreateComputePipelineState(&pc_desc, *riid, out);
    if (FAILED(hr))
        BT_WARN("d3d12_xs", "slot 67 call %llu failed with 0x%08lx (kind 0 %llu B, kind 1 %llu B, kind 6 %llu B, "
                     "kind 7 %llu B)\n",
                     static_cast<unsigned long long>(call), static_cast<unsigned long>(hr),
                     static_cast<unsigned long long>(xbox_desc->kind0_size),
                     static_cast<unsigned long long>(xbox_desc->kind1_size),
                     static_cast<unsigned long long>(xbox_desc->kind6_size),
                     static_cast<unsigned long long>(xbox_desc->kind7_size));
    return hr;
}

// The Xbox slot 57 creates a graphics pipeline from the console's own description, which the game builds for every
// pipeline it draws with (FUN_1424774c0, call at RVA 0x247757e). Thirteen qwords, pointer/size pairs after the root
// signature:
//   +0x00 root signature (this layer's)
//   +0x08/+0x10 register state, 0x17c + 8 * k bytes (k = PS inputs over two)
//   +0x18/+0x20 input layout: element count at +0x4c, then per element {u32 name length, name, u32 semantic index,
//               u32 DXGI format, u32 slot, u32 offset, u32 class, u32 step rate}
//   +0x28/+0x30 PS code at its GPU address, +0x38/+0x40 its records
//   +0x48/+0x50 VS code, +0x58/+0x60 its records
//   +0x68/+0x70 MS code, +0x78/+0x80 its records (a mesh pipeline, whose VS fields are zero)
// The programs are the console's own compiles; their first 24 bytes (two VOP3 words with literals) are the shader's
// 128-bit hash, which the FSSM blob the translator read starts with too (tools/fssm_program_keys.py). So each stage
// becomes that FSSM blob and the state becomes a PC description. The state holds no attachment formats (the console
// takes them from the bound views), so the pipeline takes the formats of the targets each draw binds.
namespace console_pipeline {

struct Desc {
    ID3D12RootSignature* root_signature;
    const std::uint8_t* state;
    std::uint64_t state_size;
    const std::uint8_t* layout;
    std::uint64_t layout_size;
    const std::uint8_t* ps;
    std::uint64_t ps_size;
    const void* ps_records;
    std::uint64_t ps_records_size;
    const std::uint8_t* vs;
    std::uint64_t vs_size;
    const void* vs_records;
    std::uint64_t vs_records_size;
    // A mesh pipeline (no VS: +0x48..+0x60 are zero) carries its mesh program here, +0x68/+0x70, and its records at
    // +0x78/+0x80 (sp20: the MS_/MSNC_/MST_ shaders of the corpus, about half of the title's console pipelines).
    const std::uint8_t* ms;
    std::uint64_t ms_size;
    const void* ms_records;
    std::uint64_t ms_records_size;
};

std::filesystem::path fssm_directory() {
    if (const char* dir = std::getenv("BOOTYTRAP_FSSM")) return dir;
    if (const char* shaders = std::getenv("BOOTYTRAP_SHADERS"))
        return std::filesystem::path(shaders).parent_path() / "dxbc" / "fssm";
    return {};
}

// The whole file in one read; an istreambuf_iterator read goes through MSVC's per-character _Fgetc.
std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::vector<std::uint8_t> data;
    std::FILE* f = _wfopen(path.c_str(), L"rb");
    if (!f) return data;
    if (std::fseek(f, 0, SEEK_END) == 0) {
        const long size = std::ftell(f);
        if (size > 0 && std::fseek(f, 0, SEEK_SET) == 0) {
            data.resize(std::size_t(size));
            if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
        }
    }
    std::fclose(f);
    return data;
}

// The FSSM blob whose program starts with the same 24 bytes as `code`, or null. Blobs stay loaded: pipelines keep
// pointers into them through the layer's recipe. Read outside the lock: the title creates these pipelines on several
// job workers at once, and a read under it queued them all.
const std::vector<std::uint8_t>* fssm_for(const std::uint8_t* code, std::uint64_t size, std::string* found = nullptr) {
    static std::mutex mutex;
    static std::once_flag loaded;
    static std::unordered_map<std::string, std::string> names;
    static std::unordered_map<std::string, std::filesystem::path> folders;   // name -> folder of its .fssm
    static std::unordered_map<std::string, std::unique_ptr<std::vector<std::uint8_t>>> blobs;
    if (!code || size < 24) return nullptr;
    const std::filesystem::path dir = fssm_directory();
    std::call_once(loaded, [&] {
        // The shaders.rpf corpus (<shaders>/dxbc/fssm), then the ones the executable embeds (<shaders>/exe/fssm,
        // make_game.py's exe_shaders); a key in both keeps the corpus blob.
        for (const std::filesystem::path& folder : {dir, dir.parent_path().parent_path() / "exe" / "fssm"}) {
            std::ifstream table(folder / "program_keys.tsv");
            std::string line;
            std::size_t added = 0;
            while (std::getline(table, line)) {
                if (line.find('\t') != 48) continue;
                const std::string name = line.substr(49);
                if (names.emplace(line.substr(0, 48), name).second) {
                    folders.emplace(name, folder);
                    ++added;
                }
            }
            BT_INFO("d3d12_xs", "slot 57 program keys: %zu from %s\n", added,
                    (folder / "program_keys.tsv").string().c_str());
        }
    });
    char key[49];
    for (int i = 0; i < 24; ++i) std::snprintf(key + 2 * i, 3, "%02x", code[i]);
    const auto name = names.find(key);
    if (name == names.end()) return nullptr;
    if (found) *found = name->second;
    {
        std::lock_guard lock(mutex);
        if (const auto it = blobs.find(name->second); it != blobs.end()) return it->second->empty() ? nullptr : it->second.get();
    }
    const auto folder = folders.find(name->second);
    auto blob = std::make_unique<std::vector<std::uint8_t>>(
        folder == folders.end() ? std::vector<std::uint8_t>{} : read_file(folder->second / (name->second + ".fssm")));
    std::lock_guard lock(mutex);
    auto& slot = blobs[name->second];
    if (!slot) slot = std::move(blob);  // else another thread read it first
    return slot->empty() ? nullptr : slot.get();
}

std::uint32_t reg(const Desc& d, std::size_t offset) {
    std::uint32_t v = 0;
    if (offset + 4 <= d.state_size) std::memcpy(&v, d.state + offset, 4);
    return v;
}

D3D12_BLEND blend_factor(std::uint32_t amd) {
    static constexpr D3D12_BLEND table[] = {
        D3D12_BLEND_ZERO,           D3D12_BLEND_ONE,           D3D12_BLEND_SRC_COLOR,     D3D12_BLEND_INV_SRC_COLOR,
        D3D12_BLEND_SRC_ALPHA,      D3D12_BLEND_INV_SRC_ALPHA, D3D12_BLEND_DEST_ALPHA,    D3D12_BLEND_INV_DEST_ALPHA,
        D3D12_BLEND_DEST_COLOR,     D3D12_BLEND_INV_DEST_COLOR, D3D12_BLEND_SRC_ALPHA_SAT, D3D12_BLEND_ONE,
        D3D12_BLEND_ONE,            D3D12_BLEND_BLEND_FACTOR,  D3D12_BLEND_INV_BLEND_FACTOR, D3D12_BLEND_SRC1_COLOR,
        D3D12_BLEND_INV_SRC1_COLOR, D3D12_BLEND_SRC1_ALPHA,    D3D12_BLEND_INV_SRC1_ALPHA, D3D12_BLEND_ALPHA_FACTOR,
        D3D12_BLEND_INV_ALPHA_FACTOR};
    return amd < std::size(table) ? table[amd] : D3D12_BLEND_ONE;
}

D3D12_BLEND_OP blend_op(std::uint32_t amd) {
    static constexpr D3D12_BLEND_OP table[] = {D3D12_BLEND_OP_ADD, D3D12_BLEND_OP_SUBTRACT, D3D12_BLEND_OP_MIN,
                                               D3D12_BLEND_OP_MAX, D3D12_BLEND_OP_REV_SUBTRACT};
    return amd < std::size(table) ? table[amd] : D3D12_BLEND_OP_ADD;
}

D3D12_STENCIL_OP stencil_op(std::uint32_t amd) {
    switch (amd) {
    case 1: return D3D12_STENCIL_OP_ZERO;
    case 3: case 4: return D3D12_STENCIL_OP_REPLACE;
    case 5: return D3D12_STENCIL_OP_INCR_SAT;
    case 6: return D3D12_STENCIL_OP_DECR_SAT;
    case 7: return D3D12_STENCIL_OP_INVERT;
    case 8: return D3D12_STENCIL_OP_INCR;
    case 9: return D3D12_STENCIL_OP_DECR;
    default: return D3D12_STENCIL_OP_KEEP;
    }
}

// The serialized input layout, or false when it does not parse. Names point into `names`.
bool input_layout(const Desc& d, std::vector<D3D12_INPUT_ELEMENT_DESC>& out, std::vector<std::string>& names) {
    if (!d.layout || d.layout_size < 0x50) return d.layout_size == 0;
    std::uint32_t count;
    std::memcpy(&count, d.layout + 0x4c, 4);
    std::size_t at = 0x50;
    const auto u32 = [&](std::uint32_t& v) {
        if (at + 4 > d.layout_size) return false;
        std::memcpy(&v, d.layout + at, 4);
        at += 4;
        return true;
    };
    names.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        std::uint32_t length, index, format, slot, offset, klass, step;
        if (!u32(length) || !length || at + length > d.layout_size) return false;
        names.emplace_back(reinterpret_cast<const char*>(d.layout + at), length - 1);
        at += length;
        if (!u32(index) || !u32(format) || !u32(slot) || !u32(offset) || !u32(klass) || !u32(step)) return false;
        out.push_back({nullptr, index, DXGI_FORMAT(format), slot, offset, D3D12_INPUT_CLASSIFICATION(klass), step});
    }
    for (std::size_t i = 0; i < out.size(); ++i) out[i].SemanticName = names[i].c_str();
    return true;
}

}  // namespace console_pipeline

// The PC description each console pipeline was made from (slots 57 and 55), so slot 55 can derive others from it.
struct SavedPipeline {
    std::string origin;  // for the diagnostic run: which slot made it, from what
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    D3D12_SHADER_BYTECODE ms{};  // a mesh pipeline's mesh shader (desc.VS is then empty)
    std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
    std::vector<std::string> names;
    bool depth_bounds = false;  // DB_DEPTH_CONTROL.DEPTH_BOUNDS_ENABLE: the draws test OMSetDepthBoundsX's bounds

    void fix() {  // the pointers into this object's own storage
        for (std::size_t i = 0; i < elements.size(); ++i) elements[i].SemanticName = names[i].c_str();
        desc.InputLayout = {elements.empty() ? nullptr : elements.data(), UINT(elements.size())};
    }
};
std::mutex g_saved_pipelines_mutex;
std::unordered_map<void*, std::shared_ptr<SavedPipeline>> g_saved_pipelines;

void save_pipeline(void* pipeline, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc,
                   const std::vector<D3D12_INPUT_ELEMENT_DESC>& elements, const std::vector<std::string>& names,
                   std::string origin, D3D12_SHADER_BYTECODE ms = {}, bool depth_bounds = false) {
    auto saved = std::make_shared<SavedPipeline>();
    saved->origin = std::move(origin);
    saved->depth_bounds = depth_bounds;
    saved->desc = desc;
    saved->ms = ms;
    saved->elements = elements;
    saved->names = names;
    saved->fix();
    std::lock_guard lock(g_saved_pipelines_mutex);
    g_saved_pipelines[pipeline] = std::move(saved);
}

// A graphics pipeline from a PC description, or, with `ms`, a mesh pipeline: the same state with the mesh shader in
// place of the VS, made through a pipeline state stream (the D3D12 layer's mesh path, parse_pipeline_stream).
HRESULT create_pipeline(ID3D12Device* device, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& pc, D3D12_SHADER_BYTECODE ms,
                        REFIID riid, void** out) {
    if (!ms.pShaderBytecode) return device->CreateGraphicsPipelineState(&pc, riid, out);
    ID3D12Device2* device2 = nullptr;
    if (FAILED(device->QueryInterface(__uuidof(ID3D12Device2), reinterpret_cast<void**>(&device2))) || !device2)
        return E_NOINTERFACE;
    std::vector<std::uint8_t> stream;
    const auto add = [&](D3D12_PIPELINE_STATE_SUBOBJECT_TYPE type, const auto& value) {
        using T = std::decay_t<decltype(value)>;
        const auto round_up = [](std::size_t v, std::size_t a) { return (v + a - 1) / a * a; };
        const std::size_t at = round_up(stream.size(), sizeof(void*));
        const std::size_t payload = round_up(at + sizeof(type), alignof(T));
        stream.resize(round_up(payload + sizeof(T), sizeof(void*)));
        std::memcpy(stream.data() + at, &type, sizeof(type));
        std::memcpy(stream.data() + payload, &value, sizeof(T));
    };
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, pc.pRootSignature);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms);
    if (pc.PS.pShaderBytecode) add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, pc.PS);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, pc.BlendState);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, pc.SampleMask);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, pc.RasterizerState);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, pc.DepthStencilState);
    D3D12_RT_FORMAT_ARRAY formats{};
    formats.NumRenderTargets = pc.NumRenderTargets;
    for (UINT i = 0; i < 8; ++i) formats.RTFormats[i] = pc.RTVFormats[i];
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, formats);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, pc.DSVFormat);
    add(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, pc.SampleDesc);
    const D3D12_PIPELINE_STATE_STREAM_DESC desc{stream.size(), stream.data()};
    const HRESULT hr = device2->CreatePipelineState(&desc, riid, out);
    device2->Release();
    return hr;
}

std::string pipeline_origin(void* pipeline) {
    std::lock_guard lock(g_saved_pipelines_mutex);
    const auto it = g_saved_pipelines.find(pipeline);
    if (it == g_saved_pipelines.end())
        // The runtime's own name too: an FSPX compute pipeline has no stage names but fspx/<hash> (sp333)
        // Only the registered name (fspx/<hash>, pipeline_info), not pipeline_name's describe fallback: that comes back
        // here and locked g_saved_pipelines_mutex a second time, an abort under Wine (sp334)
        return "not slot 57/55: " + bootytrap::gpu_markers::pipeline_info(reinterpret_cast<std::uintptr_t>(pipeline)).shader +
               " " + d3d12::pipeline_stage_names(pipeline) + " | " + d3d12::pipeline_depth_summary(pipeline);
    // DEBUG: the rest of the state, for the mask quad that draws a hollow frame (sp26-sp28)
    const auto& d = it->second->desc;
    const auto& r = d.RasterizerState;
    char text[400];
    std::snprintf(text, sizeof(text), " | raster fill %d cull %d ccw %d clip %d msaa %d aa %d forced %u conservative %d; "
                  "samples %u mask 0x%x; rt0 format %d of %u; ds depth %d write %d func %d stencil %d masks %x/%x front "
                  "%d/%d/%d/%d back %d/%d/%d/%d; elements",
                  int(r.FillMode), int(r.CullMode), r.FrontCounterClockwise, r.DepthClipEnable, r.MultisampleEnable,
                  r.AntialiasedLineEnable, r.ForcedSampleCount, int(r.ConservativeRaster), d.SampleDesc.Count,
                  d.SampleMask, int(d.RTVFormats[0]), d.NumRenderTargets, d.DepthStencilState.DepthEnable,
                  d.DepthStencilState.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL, int(d.DepthStencilState.DepthFunc),
                  d.DepthStencilState.StencilEnable, d.DepthStencilState.StencilReadMask,
                  d.DepthStencilState.StencilWriteMask, int(d.DepthStencilState.FrontFace.StencilFailOp),
                  int(d.DepthStencilState.FrontFace.StencilDepthFailOp), int(d.DepthStencilState.FrontFace.StencilPassOp),
                  int(d.DepthStencilState.FrontFace.StencilFunc), int(d.DepthStencilState.BackFace.StencilFailOp),
                  int(d.DepthStencilState.BackFace.StencilDepthFailOp), int(d.DepthStencilState.BackFace.StencilPassOp),
                  int(d.DepthStencilState.BackFace.StencilFunc));
    std::string out = it->second->origin;
    if (out.rfind("slot 86", 0) == 0)
        out += " " + d3d12::pipeline_stage_names(pipeline) + " | " + d3d12::pipeline_depth_summary(pipeline);
    out += text;
    for (const auto& e : it->second->elements) {
        std::snprintf(text, sizeof(text), " %s%u fmt %d slot %u @%u", e.SemanticName, e.SemanticIndex, int(e.Format),
                      e.InputSlot, e.AlignedByteOffset);
        out += text;
    }
    return out;
}

// DEBUG: the device-lost report of BOOTYTRAP_GPU_MARKERS names pipelines by their origin.
const bool g_gpu_markers_describe = (bootytrap::gpu_markers::describe = [](std::uintptr_t p) {
    return pipeline_origin(reinterpret_cast<void*>(p));
}, true);

bool console_pipeline_layout(void* pipeline, std::vector<D3D12_INPUT_ELEMENT_DESC>& out) {
    std::lock_guard lock(g_saved_pipelines_mutex);
    const auto it = g_saved_pipelines.find(pipeline);
    if (it == g_saved_pipelines.end()) return false;
    out = it->second->elements;
    return true;
}

// DEBUG, uncommitted: where slot 57's time goes. Thread-summed seconds per phase, wall time since the first call, and
// how many calls repeat a description already seen (same root signature, state, layout and program keys).
struct Slot57Profile {
    std::atomic<std::uint64_t> calls{0}, repeats{0}, fssm_ns{0}, create_ns{0}, save_ns{0}, total_ns{0};
    std::atomic<std::int64_t> first{0};
    std::mutex mutex;
    std::unordered_map<std::uint64_t, int> seen;
};
Slot57Profile g_slot57;

std::int64_t qpc_ns() {
    static const std::int64_t freq = [] {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return f.QuadPart;
    }();
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return std::int64_t(double(c.QuadPart) * 1e9 / double(freq));
}

std::uint64_t fnv(std::uint64_t h, const void* data, std::size_t size) {
    const auto* b = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < size; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

HRESULT proxy_create_console_graphics_pipeline_inner(DeviceProxy* self, const void* raw, const IID* riid, void** out);

HRESULT proxy_create_console_graphics_pipeline(DeviceProxy* self, const void* raw, const IID* riid, void** out) {
    const std::int64_t start = qpc_ns();
    std::int64_t expected = 0;
    g_slot57.first.compare_exchange_strong(expected, start);
    bool repeat = false;
    if (raw) {
        const auto& d = *static_cast<const console_pipeline::Desc*>(raw);
        std::uint64_t h = fnv(0xcbf29ce484222325ull, &d.root_signature, 8);
        if (d.state && d.state_size <= 0x1000) h = fnv(h, d.state, d.state_size);
        if (d.layout && d.layout_size <= 0x10000) h = fnv(h, d.layout, d.layout_size);
        if (d.vs && d.vs_size >= 24) h = fnv(h, d.vs, 24);
        if (d.ps && d.ps_size >= 24) h = fnv(h, d.ps, 24);
        std::lock_guard lock(g_slot57.mutex);
        repeat = g_slot57.seen[h]++ > 0;
    }
    const HRESULT hr = proxy_create_console_graphics_pipeline_inner(self, raw, riid, out);
    g_slot57.total_ns += std::uint64_t(qpc_ns() - start);
    if (repeat) ++g_slot57.repeats;
    const std::uint64_t n = ++g_slot57.calls;
    if (n % 1000 == 0) {
        std::size_t distinct;
        {
            std::lock_guard lock(g_slot57.mutex);
            distinct = g_slot57.seen.size();
        }
        BT_DEBUG("slot57 profile", "%llu calls (%llu repeats, %zu distinct) over %.1f s wall; thread-summed "
                     "%.1f s: fssm %.1f, create %.1f, save %.1f\n",
                     (unsigned long long)n, (unsigned long long)g_slot57.repeats.load(), distinct,
                     double(qpc_ns() - g_slot57.first.load()) / 1e9, double(g_slot57.total_ns.load()) / 1e9,
                     double(g_slot57.fssm_ns.load()) / 1e9, double(g_slot57.create_ns.load()) / 1e9,
                     double(g_slot57.save_ns.load()) / 1e9);
    }
    return hr;
}

HRESULT proxy_create_console_graphics_pipeline_inner(DeviceProxy* self, const void* raw, const IID* riid, void** out) {
    note_slot(57);
    using namespace console_pipeline;
    if (!out || !riid) return E_POINTER;
    *out = nullptr;
    if (!raw) return E_INVALIDARG;
    const Desc& d = *static_cast<const Desc*>(raw);
    static std::atomic<int> logged{0};
    // The first 32 refusals name the stage's program key (its first 24 bytes, tools/fssm_program_keys.py), so a
    // missing program can be looked up; every 256th gives the running total.
    const auto refuse = [&](const char* why, const std::uint8_t* code = nullptr, std::uint64_t size = 0) {
        const int n = logged.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 32) {
            char key[49] = "-";
            if (code && size >= 24)
                for (int i = 0; i < 24; ++i) std::snprintf(key + 2 * i, 3, "%02x", code[i]);
            BT_INFO("d3d12_xs", "slot 57 refused: %s (key %s, %llu bytes)\n", why, key, (unsigned long long)size);
        } else if (n % 256 == 0) {
            BT_INFO("d3d12_xs", "slot 57 refused %d pipelines so far\n", n);
        }
        return E_INVALIDARG;
    };
    if (d.state_size < 0x17c || d.state_size > 0x1000) return refuse("register state size");
    std::string vs_name, ps_name;
    const std::int64_t t0 = qpc_ns();
    const std::vector<std::uint8_t>* vs = fssm_for(d.vs, d.vs_size, &vs_name);
    const std::vector<std::uint8_t>* ps = fssm_for(d.ps, d.ps_size, &ps_name);
    g_slot57.fssm_ns += std::uint64_t(qpc_ns() - t0);
    if (!vs && !d.vs) {
        // About half the title's console pipelines arrive with no VS pointer (sp19: 12,032 of ~25,000). The first
        // ones are dumped whole, field by field, to find where their vertex stage is.
        static std::atomic<int> dumped{0};
        if (dumped.fetch_add(1, std::memory_order_relaxed) < 6) {
            const auto* q = static_cast<const std::uint64_t*>(raw);
            for (int i = 0; i < 16; ++i) {
                char peek[3 * 32 + 1] = "";
                const std::uint64_t v = q[i];
                const std::uint64_t next = i + 1 < 16 ? q[i + 1] : 0;
                MEMORY_BASIC_INFORMATION mbi{};
                if (v >= 0x10000 && VirtualQuery(reinterpret_cast<void*>(v), &mbi, sizeof(mbi)) && mbi.State == MEM_COMMIT &&
                    (mbi.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE)))
                    for (int b = 0; b < 32; ++b)
                        std::snprintf(peek + 3 * b, 4, "%02x ", reinterpret_cast<const std::uint8_t*>(v)[b]);
                BT_INFO("d3d12_xs", "slot 57 VS-less desc %d +0x%02x = 0x%016llx (next 0x%llx) %s\n",
                        dumped.load(), 8 * i, (unsigned long long)v, (unsigned long long)next, peek);
            }
        }
    }
    std::string ms_name;
    const std::vector<std::uint8_t>* ms = !d.vs && d.ms ? fssm_for(d.ms, d.ms_size, &ms_name) : nullptr;
    if (!d.vs && d.ms && !ms) return refuse("no FSSM blob for the MS", d.ms, d.ms_size);
    if (!vs && !ms) return refuse("no FSSM blob for the VS", d.vs, d.vs_size);
    if (d.ps && !ps) return refuse("no FSSM blob for the PS", d.ps, d.ps_size);

    D3D12_GRAPHICS_PIPELINE_STATE_DESC pc{};
    pc.pRootSignature = d.root_signature;
    D3D12_SHADER_BYTECODE ms_code{};
    if (ms) ms_code = {ms->data(), ms->size()};
    else pc.VS = {vs->data(), vs->size()};
    if (ps) pc.PS = {ps->data(), ps->size()};
    std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
    std::vector<std::string> names;
    if (!ms && !input_layout(d, elements, names)) return refuse("input layout");   // a mesh pipeline has none
    pc.InputLayout = {elements.data(), UINT(elements.size())};

    // The fixed-function registers sit 0x54 bytes later in a mesh pipeline's block (0x1d8/0x1e8 bytes, against 0x17c):
    // its GS/mesh shader registers before them take 21 more dwords (sp270: CB_TARGET_MASK at 0xcc, PA_SC_AA_MASK at
    // 0x144). Read at the vertex layout, a mesh pipeline's sample mask was 0x80000 and no sample survived.
    const std::size_t fixed = ms ? 0x54 : 0;
    const auto state = [&](std::size_t offset) { return reg(d, offset + fixed); };
    // CB_TARGET_MASK: four bits per target; the highest target written sets the count.
    const std::uint32_t target_mask = state(0x78);
    UINT targets = 0;
    for (UINT i = 0; i < 8; ++i)
        if (target_mask >> (4 * i) & 0xf) targets = i + 1;
    pc.NumRenderTargets = targets;
    for (UINT i = 0; i < targets; ++i) pc.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;  // placeholder, see above
    pc.DSVFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;                                   // placeholder too

    pc.BlendState.IndependentBlendEnable = TRUE;
    for (UINT i = 0; i < 8; ++i) {
        const std::uint32_t c = state(0xd0 + 4 * i);  // CB_BLENDi_CONTROL
        auto& rt = pc.BlendState.RenderTarget[i];
        rt.BlendEnable = (c >> 30 & 1) != 0;
        rt.SrcBlend = blend_factor(c & 0x1f);
        rt.BlendOp = blend_op(c >> 5 & 7);
        rt.DestBlend = blend_factor(c >> 8 & 0x1f);
        const bool separate = (c >> 29 & 1) != 0;
        rt.SrcBlendAlpha = separate ? blend_factor(c >> 16 & 0x1f) : rt.SrcBlend;
        rt.BlendOpAlpha = separate ? blend_op(c >> 21 & 7) : rt.BlendOp;
        rt.DestBlendAlpha = separate ? blend_factor(c >> 24 & 0x1f) : rt.DestBlend;
        rt.LogicOp = D3D12_LOGIC_OP_NOOP;
        rt.RenderTargetWriteMask = UINT8(target_mask >> (4 * i) & 0xf);
    }
    pc.SampleMask = state(0xf0);

    const std::uint32_t mode = state(0xa0);  // PA_SU_SC_MODE_CNTL
    pc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pc.RasterizerState.CullMode = (mode & 2) ? D3D12_CULL_MODE_BACK : (mode & 1) ? D3D12_CULL_MODE_FRONT
                                                                                 : D3D12_CULL_MODE_NONE;
    pc.RasterizerState.FrontCounterClockwise = (mode & 4) ? FALSE : TRUE;
    pc.RasterizerState.DepthClipEnable = TRUE;

    const std::uint32_t depth = state(0xb8);    // DB_DEPTH_CONTROL
    const std::uint32_t stencil = state(0xbc);  // DB_STENCIL_CONTROL
    const std::uint32_t masks = state(0xc0);    // DB_STENCILREFMASK
    auto& ds = pc.DepthStencilState;
    ds.DepthEnable = (depth >> 1 & 1) != 0;
    ds.DepthWriteMask = (depth >> 2 & 1) ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    ds.DepthFunc = D3D12_COMPARISON_FUNC((depth >> 4 & 7) + 1);
    ds.StencilEnable = (depth & 1) != 0;
    const bool depth_bounds = (depth >> 3 & 1) != 0;  // DEPTH_BOUNDS_ENABLE
    ds.StencilReadMask = UINT8(masks >> 8);
    ds.StencilWriteMask = UINT8(masks >> 16);
    ds.FrontFace = {stencil_op(stencil & 0xf), stencil_op(stencil >> 8 & 0xf), stencil_op(stencil >> 4 & 0xf),
                    D3D12_COMPARISON_FUNC((depth >> 8 & 7) + 1)};
    ds.BackFace = (depth >> 7 & 1)
                      ? D3D12_DEPTH_STENCILOP_DESC{stencil_op(stencil >> 12 & 0xf), stencil_op(stencil >> 20 & 0xf),
                                                   stencil_op(stencil >> 16 & 0xf),
                                                   D3D12_COMPARISON_FUNC((depth >> 20 & 7) + 1)}
                      : ds.FrontFace;
    // DEBUG: GFX10 stencil ops D3D12 has no exact form for (ONES, REPLACE_OP and ADD/SUB_OP_CLAMP with STENCILOPVAL,
    // AND..XNOR), once per register combination with the stages: the hair visibility pass drew nothing (sp358)
    if (ds.StencilEnable) {
        const std::uint32_t opval = masks >> 24;
        bool inexact = false;
        for (int k = 0; k < 6; ++k) {
            if (k >= 3 && !(depth >> 7 & 1)) break;
            const std::uint32_t op = stencil >> (4 * k) & 0xf;
            inexact |= op == 2 || op >= 10 || (op == 4 && opval != (masks & 0xff)) || ((op == 5 || op == 6) && opval != 1);
        }
        static std::mutex said_mutex;
        static std::set<std::uint64_t> said;
        const std::uint64_t key = std::uint64_t(stencil) << 32 ^ masks ^ std::uint64_t(depth & 0x7ff) << 48;
        bool fresh = false;
        {
            std::lock_guard lock(said_mutex);
            fresh = inexact && said.size() < 512 && said.insert(key).second;
        }
        if (fresh)
            BT_INFO("d3d12_xs", "stencil ops not exact: DB_DEPTH_CONTROL 0x%x DB_STENCIL_CONTROL 0x%x DB_STENCILREFMASK 0x%x "
                    "(ops fail/pass/zfail %u/%u/%u, opval 0x%x, func %u) for %s %s\n", depth, stencil, masks,
                    stencil & 0xf, stencil >> 4 & 0xf, stencil >> 8 & 0xf, opval, depth >> 8 & 7,
                    ms ? ms_name.c_str() : vs_name.c_str(), ps ? ps_name.c_str() : "-");
    }

    pc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pc.SampleDesc = {1, 0};

    rt::d3d12::t_formats_from_targets = true;
    rt::d3d12::t_depth_bounds = depth_bounds;
    const std::int64_t t1 = qpc_ns();
    const HRESULT hr = create_pipeline(self->real, pc, ms_code, *riid, out);
    const std::int64_t t2 = qpc_ns();
    g_slot57.create_ns += std::uint64_t(t2 - t1);
    rt::d3d12::t_formats_from_targets = false;
    rt::d3d12::t_depth_bounds = false;
    if (SUCCEEDED(hr) && *out)
        save_pipeline(*out, pc, elements, names,
                      (ms ? "slot57 ms=" + ms_name : "slot57 vs=" + vs_name) + " ps=" + (ps ? ps_name : std::string("-")),
                      ms_code, depth_bounds);
    g_slot57.save_ns += std::uint64_t(qpc_ns() - t2);
    static std::atomic<int> failures{0};
    if (FAILED(hr) && failures.fetch_add(1, std::memory_order_relaxed) < 8)
        BT_WARN("d3d12_xs", "slot 57 pipeline failed with 0x%08lx\n", static_cast<unsigned long>(hr));
    return hr;
}

// Console slot 55 (base pipeline, record count, records, riid, out): a pipeline derived from one slot 57 or 55 made
// (the retail title's FUN_142479f40, call at RVA 0x247a5c8). Each record is 0x14c bytes, a u32 kind and a D3D12
// structure from the title's state tables, read from their logged fields: kind 0 a D3D12_DEPTH_STENCIL_DESC (depth
// off, ALWAYS, masks 0xff/0x00, KEEP/KEEP/KEEP/ALWAYS), kind 1 a D3D12_RASTERIZER_DESC (SOLID, BACK, CCW, depth clip),
// kind 2 a D3D12_BLEND_DESC (enable, SRC_ALPHA, INV_SRC_ALPHA, ADD, ...). Kind 5 is not decoded yet: it is logged and
// the base's state kept.
HRESULT proxy_create_derived_pipeline(DeviceProxy* self, void* base, std::uint32_t count, const std::uint8_t* records,
                                      const IID* riid, void** out) {
    note_slot(55);
    if (!out || !riid) return E_POINTER;
    *out = nullptr;
    if (!base || (count && !records) || count > 8) return E_INVALIDARG;
    std::shared_ptr<SavedPipeline> saved;
    {
        std::lock_guard lock(g_saved_pipelines_mutex);
        if (const auto it = g_saved_pipelines.find(base); it != g_saved_pipelines.end()) saved = it->second;
    }
    if (!saved) {
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 4)
            BT_INFO("d3d12_xs", "slot 55 base %p is not a console pipeline; the base is returned\n", base);
        return static_cast<IUnknown*>(base)->QueryInterface(*riid, out);
    }
    SavedPipeline derived = *saved;
    derived.fix();
    constexpr std::size_t kRecord = 0x14c;
    std::string kinds;  // DEBUG: what each record set, for the diagnostic run's PIPELINE lines
    char note[200];
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint8_t* r = records + i * kRecord;
        std::uint32_t kind;
        std::memcpy(&kind, r, 4);
        if (kind == 0) {
            std::memcpy(&derived.desc.DepthStencilState, r + 4, sizeof(D3D12_DEPTH_STENCIL_DESC));
            const auto& d = derived.desc.DepthStencilState;
            std::snprintf(note, sizeof(note), " [ds depth %d write %d func %d stencil %d masks %x/%x front %d/%d/%d/%d]",
                          d.DepthEnable, int(d.DepthWriteMask), int(d.DepthFunc), d.StencilEnable, d.StencilReadMask,
                          d.StencilWriteMask, int(d.FrontFace.StencilFailOp), int(d.FrontFace.StencilDepthFailOp),
                          int(d.FrontFace.StencilPassOp), int(d.FrontFace.StencilFunc));
            kinds += note;
            continue;
        }
        if (kind == 1) {
            std::memcpy(&derived.desc.RasterizerState, r + 4, sizeof(D3D12_RASTERIZER_DESC));
            const auto& d = derived.desc.RasterizerState;
            std::snprintf(note, sizeof(note), " [raster fill %d cull %d ccw %d bias %d clip %d msaa %d aa %d forced %u conservative %d]",
                          int(d.FillMode), int(d.CullMode), d.FrontCounterClockwise, d.DepthBias, d.DepthClipEnable,
                          d.MultisampleEnable, d.AntialiasedLineEnable, d.ForcedSampleCount, int(d.ConservativeRaster));
            kinds += note;
            continue;
        }
        if (kind == 2) {
            static_assert(4 + sizeof(D3D12_BLEND_DESC) == kRecord);
            std::memcpy(&derived.desc.BlendState, r + 4, sizeof(D3D12_BLEND_DESC));
            const auto& d = derived.desc.BlendState;
            const auto& t = d.RenderTarget[0];
            std::snprintf(note, sizeof(note), " [blend a2c %d indep %d rt0 en %d logic %d src %d dst %d op %d asrc %d adst %d aop %d lop %d mask %x]",
                          d.AlphaToCoverageEnable, d.IndependentBlendEnable, t.BlendEnable, t.LogicOpEnable,
                          int(t.SrcBlend), int(t.DestBlend), int(t.BlendOp), int(t.SrcBlendAlpha),
                          int(t.DestBlendAlpha), int(t.BlendOpAlpha), int(t.LogicOp), unsigned(t.RenderTargetWriteMask));
            kinds += note;
            continue;
        }
        std::snprintf(note, sizeof(note), " [kind %u kept]", kind);
        kinds += note;
        static std::atomic<int> logged[8]{};
        if (kind < 8 && logged[kind].fetch_add(1, std::memory_order_relaxed) < 3) {
            std::string words;
            char word[12];
            for (int w = 1; w < 24; ++w) {
                std::uint32_t v;
                std::memcpy(&v, r + 4 * w, 4);
                std::snprintf(word, sizeof(word), " %08x", v);
                words += word;
            }
            BT_INFO("d3d12_xs", "slot 55 record kind %u kept as the base's:%s", kind, words.c_str());
        }
    }
    rt::d3d12::t_formats_from_targets = true;
    rt::d3d12::t_depth_bounds = derived.depth_bounds;  // records replace a desc without bounds: the base's stays
    const HRESULT hr = create_pipeline(self->real, derived.desc, derived.ms, *riid, out);
    rt::d3d12::t_formats_from_targets = false;
    rt::d3d12::t_depth_bounds = false;
    if (SUCCEEDED(hr) && *out) {
        char from[64];
        std::snprintf(from, sizeof(from), "slot55 from %p (%u records", base, count);
        save_pipeline(*out, derived.desc, derived.elements, derived.names, from + kinds + "): " + saved->origin,
                      derived.ms, derived.depth_bounds);
    }
    static std::atomic<int> failures{0};
    if (FAILED(hr) && failures.fetch_add(1, std::memory_order_relaxed) < 32)
        BT_WARN("d3d12_xs", "slot 55 pipeline failed with 0x%08lx: topology type %d, strip cut %d, %u targets (rt0 %d), "
                "ds format %d, samples %u, ms %s; base %s; records%s\n", static_cast<unsigned long>(hr),
                int(derived.desc.PrimitiveTopologyType), int(derived.desc.IBStripCutValue),
                derived.desc.NumRenderTargets, int(derived.desc.RTVFormats[0]), int(derived.desc.DSVFormat),
                derived.desc.SampleDesc.Count, derived.ms.pShaderBytecode ? "yes" : "no", saved->origin.c_str(),
                kinds.c_str());
    return hr;
}

HRESULT proxy_create_resource(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap_properties,
                              D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                              D3D12_RESOURCE_STATES initial_state, const D3D12_CLEAR_VALUE* clear_value,
                              const IID* riid, void** out) {
    note_slot(76);
    if (!out) return E_POINTER;
    *out = nullptr;
    if (!xbox_desc) return E_POINTER;
    if (!riid) return E_POINTER;

    // The measured description is 56 bytes plus Xbox extension words; D3D12_RESOURCE_DESC is exactly 56 bytes.
    // The Xbox layout word is 0x101 (tiled) or 0x1 (row-major buffer), and is not a PC layout value. Committed
    // resources take ROW_MAJOR for buffers and UNKNOWN for everything else, so the word is ignored and replaced.
    D3D12_RESOURCE_DESC pc_desc = *xbox_desc;
    const auto xbox_layout = static_cast<std::uint32_t>(pc_desc.Layout);
    pc_desc.Layout = pc_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                                                         : D3D12_TEXTURE_LAYOUT_UNKNOWN;

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        BT_INFO("d3d12_xs", "slot 76 resource: dimension=%d xbox layout=0x%x -> PC layout=0x%x\n",
                     static_cast<int>(pc_desc.Dimension), xbox_layout, static_cast<unsigned>(pc_desc.Layout));
    }
    return self->real->CreateCommittedResource(heap_properties, heap_flags, &pc_desc, initial_state, clear_value,
                                               *riid, out);
}

// Title VA ranges made by slot 133 and the layer resource that stands for each (held: the title may release its
// reference, the range stays valid for views made from addresses in it).
struct PlacedRange {
    std::uint64_t base;
    std::uint64_t size;
    ID3D12Resource* resource;
};
std::mutex g_placed_ranges_mutex;
std::vector<PlacedRange> g_placed_ranges;

bool find_placed_range(std::uint64_t va, PlacedRange& out) {
    std::lock_guard lock(g_placed_ranges_mutex);
    for (const PlacedRange& r : g_placed_ranges) {
        if (va >= r.base && va - r.base < r.size) {
            out = r;
            return true;
        }
    }
    return false;
}

// Bytes per element of a buffer view: the stride for structured views, 4 for raw (R32_TYPELESS) views, else the
// format's size for the formats a typed buffer view commonly uses; 0 when unknown.
std::uint32_t buffer_view_element_size(const D3D12_SHADER_RESOURCE_VIEW_DESC& v) {
    if (v.Buffer.StructureByteStride) return v.Buffer.StructureByteStride;
    switch (v.Format) {
    case DXGI_FORMAT_R32G32B32A32_TYPELESS: case DXGI_FORMAT_R32G32B32A32_FLOAT: case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32A32_SINT: return 16;
    case DXGI_FORMAT_R32G32B32_TYPELESS: case DXGI_FORMAT_R32G32B32_FLOAT: case DXGI_FORMAT_R32G32B32_UINT:
    case DXGI_FORMAT_R32G32B32_SINT: return 12;
    case DXGI_FORMAT_R32G32_TYPELESS: case DXGI_FORMAT_R32G32_FLOAT: case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32_SINT: case DXGI_FORMAT_R16G16B16A16_TYPELESS: case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM: case DXGI_FORMAT_R16G16B16A16_UINT: case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_R16G16B16A16_SINT: return 8;
    case DXGI_FORMAT_R32_TYPELESS: case DXGI_FORMAT_R32_FLOAT: case DXGI_FORMAT_R32_UINT: case DXGI_FORMAT_R32_SINT:
    case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UINT:
    case DXGI_FORMAT_R8G8B8A8_SNORM: case DXGI_FORMAT_R8G8B8A8_SINT: case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16G16_UINT: case DXGI_FORMAT_R16G16_SINT:
    case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R10G10B10A2_UINT: case DXGI_FORMAT_R11G11B10_FLOAT: return 4;
    case DXGI_FORMAT_R16_TYPELESS: case DXGI_FORMAT_R16_FLOAT: case DXGI_FORMAT_R16_UINT: case DXGI_FORMAT_R16_SINT:
    case DXGI_FORMAT_R16_UNORM: case DXGI_FORMAT_R8G8_UNORM: case DXGI_FORMAT_R8G8_UINT: return 2;
    case DXGI_FORMAT_R8_TYPELESS: case DXGI_FORMAT_R8_UNORM: case DXGI_FORMAT_R8_UINT: case DXGI_FORMAT_R8_SINT: return 1;
    default: return 0;
    }
}

// Textures the title lays out itself in its own memory (through xg_xs, linear) and views with device slot 70. Each is
// a CPU-writable layer texture filled from the title's bytes, again whenever they change by the next submit.
struct TitleTexture {
    std::uint64_t va;
    std::uint64_t size;
    D3D12_RESOURCE_DESC desc;
    ID3D12Resource* resource;
    // The title's writes to its bytes (src/write_tracker.h): a texture is filled again only when one of its pages was
    // written since the last fill.
    std::shared_ptr<bootytrap::write_tracker::Cursor> written;
    // Its bytes were all mapped once and it was filled. The title makes views of textures whose pages it maps later
    // (XMem), so until then the texture waits, unfilled, and refresh_title_textures looks again at each submit.
    bool ready = false;
    // The swizzle mode of the title's layout word (0x100 | mode): its bytes are in the console's tiled layout
    // (rt::xg::tiled_subresource) and are detiled on upload. 0: linear rows.
    std::uint32_t swizzle = 0;
    // Times it was filled (the debug report lists the most refilled ones: a texture refilled while its pages change
    // shows as flashing blocks).
    mutable std::uint32_t uploads = 0;
    // Its pages are mapped only in queue slot 31's GPU view: their backing, read through XMem's section views, and
    // the slot 31 epoch it was taken at. Empty for a texture in CPU-mapped memory.
    std::vector<GpuBacking> gpu_pages;
    std::uint64_t gpu_epoch = 0;
    std::uint32_t origin = 0;   // DEBUG, uncommitted: the device slot that made it (70 or 133)
    bool owned = false;         // `resource` holds a reference of the layer's (slot 70's textures; slot 133's are the title's)
    std::uint32_t view_mip = 0;  // DEBUG: the most detailed mip slot 70's view reads (mip streaming: the rest unused)
    // A sparse image (docs/sparse_gpu_va.md section 6): a tile has memory only while its page is in slot 31's view.
    // `bound` is the page each index was last filled from (null: unbound), `page_tile` its D3D12 tile index;
    // `tilings` and `packed_start` are the image's GetResourceTiling.
    bool sparse = false;
    mutable std::vector<GpuBacking> bound;
    mutable std::vector<std::uint32_t> page_tile;
    std::vector<D3D12_SUBRESOURCE_TILING> tilings;
    std::uint32_t packed_start = 0, packed_tiles = 0;
    ULONGLONG made_ms = 0;      // DEBUG, uncommitted: when
};

// The swizzle mode of a title texture's layout word, 0x100 | mode (FUN_144ecc940); 0 for any other word.
std::uint32_t title_swizzle(const D3D12_RESOURCE_DESC& title_desc) {
    const auto word = static_cast<std::uint32_t>(title_desc.Layout);
    return (word & ~0xFFu) == 0x100 ? word & 0xFF : 0;
}
// The live title textures, indexed by address and by resource: the slot 70 lookup, the overlap check and the
// watch's erase each scanned all of them (s11b: ~14,500) under the lock.
class TitleTextureList {
public:
    using List = std::list<TitleTexture>;
    using iterator = List::iterator;

    iterator begin() { return list_.begin(); }
    iterator end() { return list_.end(); }
    std::size_t size() const { return list_.size(); }

    void push_back(const TitleTexture& t) {
        const iterator it = list_.insert(list_.end(), t);
        by_va_.emplace(t.va, it);
        by_resource_.emplace(t.resource, it);
        index_pages(it);
        sort_in(it);
        max_size_ = std::max(max_size_, t.size);
    }

    void erase(iterator it) {
        unindex(by_va_, it->va, it);
        unindex(by_resource_, it->resource, it);
        unindex_pages(it);
        waiting_.erase(&*it);
        cpu_.erase(&*it);
        list_.erase(it);
    }

    // The textures still waiting for their pages, and the ready ones in CPU memory: the refresh walks only these.
    std::vector<iterator> waiting() const { return values(waiting_); }
    std::vector<iterator> cpu() const { return values(cpu_); }
    std::size_t waiting_count() const { return waiting_.size(); }
    // After a waiting texture became ready.
    void became_ready(iterator it) {
        waiting_.erase(&*it);
        index_pages(it);
        sort_in(it);
    }

    // Changing a texture's slot 31 pages goes through here, to keep the page index.
    void set_gpu_pages(iterator it, const std::vector<GpuBacking>& pages) {
        unindex_pages(it);
        it->gpu_pages = pages;
        index_pages(it);
    }
    // The textures reading the page `backing`.
    template<class F>
    void with_page(const GpuBacking& backing, F f) {
        const auto [first, last] = by_page_.equal_range(backing);
        for (auto i = first; i != last; ++i) f(i->second);
    }

    template<class Pred>
    void erase_if(Pred pred) {
        for (iterator it = list_.begin(); it != list_.end();) {
            const iterator next = std::next(it);
            if (pred(*it)) erase(it);
            it = next;
        }
    }

    // The entries at `va`, oldest first.
    template<class F>
    void at(std::uint64_t va, F f) {
        const auto [first, last] = by_va_.equal_range(va);
        for (auto i = first; i != last; ++i) f(i->second);
    }

    // The entries using `resource`.
    template<class F>
    void with_resource(ID3D12Resource* resource, F f) {
        std::vector<iterator> found;
        const auto [first, last] = by_resource_.equal_range(resource);
        for (auto i = first; i != last; ++i) found.push_back(i->second);
        for (const iterator it : found) f(it);
    }

    // The entries whose bytes overlap [va, va + size).
    std::vector<iterator> overlapping(std::uint64_t va, std::uint64_t size) {
        std::vector<iterator> out;
        const std::uint64_t from = va > max_size_ ? va - max_size_ : 0;
        for (auto i = by_va_.lower_bound(from); i != by_va_.end() && i->first < va + size; ++i)
            if (i->first + i->second->size > va) out.push_back(i->second);
        return out;
    }

private:
    template<class Map, class Key>
    static void unindex(Map& map, const Key& key, iterator it) {
        const auto [first, last] = map.equal_range(key);
        for (auto i = first; i != last; ++i)
            if (i->second == it) {
                map.erase(i);
                return;
            }
    }

    void index_pages(iterator it) {
        for (const GpuBacking& page : it->gpu_pages)
            if (page.first) by_page_.emplace(page, it);
    }
    void sort_in(iterator it) {
        if (!it->ready) waiting_.emplace(&*it, it);
        else if (it->gpu_pages.empty()) cpu_.emplace(&*it, it);
    }
    static std::vector<iterator> values(const std::unordered_map<const TitleTexture*, iterator>& map) {
        std::vector<iterator> out;
        out.reserve(map.size());
        for (const auto& [key, it] : map) out.push_back(it);
        return out;
    }

    void unindex_pages(iterator it) {
        for (const GpuBacking& page : it->gpu_pages)
            if (page.first) unindex(by_page_, page, it);
    }

    List list_;
    std::multimap<std::uint64_t, iterator> by_va_;
    std::multimap<GpuBacking, iterator> by_page_;  // slot 31 page -> the textures reading it
    std::unordered_map<const TitleTexture*, iterator> waiting_, cpu_;
    std::unordered_multimap<ID3D12Resource*, iterator> by_resource_;
    std::uint64_t max_size_ = 0;  // bounds how far below `va` an overlapping entry can start
};

// Recursive: a texture the title releases can be destroyed on a thread that holds it (TitleTextureWatch).
std::recursive_mutex g_title_textures_mutex;
TitleTextureList g_title_textures;

// Title textures whose memory a newer one took: the title streams through pooled memory, and each texture it places
// over an evicted one's pages made a new image here while the old one stayed (sp36/sp37: 30,000 live images, 10 GiB,
// until the run was killed). The old one is dropped from the list and released some presents later, when no frame the
// GPU still runs can name it (releasing at once lost the device for GPU textures, run ds1).
struct RetiredTexture {
    ID3D12Resource* resource;
    std::uint64_t after_present, after_execute, after_ms;
};
std::vector<RetiredTexture> g_retired_textures;  // under g_title_textures_mutex
// Presents alone are too slow a clock while loading (sp39: 0.2 to 0.9 a second, so retired textures waited up to 40 s
// and filled VRAM): a texture also goes after 64 submissions and half a second. The layer defers destroying its image
// until the GPU is done with it; the wait covers lists recorded but not yet submitted.
constexpr std::uint64_t kRetireAfterPresents = 8, kRetireAfterExecutes = 64, kRetireAfterMs = 500;

// With g_title_textures_mutex held: the entries a texture at [va, va + size) replaces.
void retire_overlapping_textures(std::uint64_t va, std::uint64_t size) {
    const std::uint64_t now = bootytrap::stats::present_x.count.load(std::memory_order_relaxed);
    const std::uint64_t executes = bootytrap::stats::execute_lists.count.load(std::memory_order_relaxed);
    const std::uint64_t ms = GetTickCount64();
    // The same address, or page-sized textures overlapping: small ones sit packed closer than their linear sizes here
    // (sp38: 128x1 colour ramps 0x220 apart retired each other, and the legal screen's background and the spinner
    // went white or away once their images were released).
    constexpr std::uint64_t kPage = 64 * 1024;
    for (const TitleTextureList::iterator it : g_title_textures.overlapping(va, size)) {
        const TitleTexture& t = *it;
        if (t.va != va && (t.size < kPage || size < kPage)) continue;
        if (t.resource && t.owned)
            g_retired_textures.push_back({t.resource, now + kRetireAfterPresents, executes + kRetireAfterExecutes,
                                          ms + kRetireAfterMs});
        g_title_textures.erase(it);
    }
}

// Called at each present and submission: the retired textures old enough are released.
void release_retired_textures() {
    const std::uint64_t now = bootytrap::stats::present_x.count.load(std::memory_order_relaxed);
    const std::uint64_t executes = bootytrap::stats::execute_lists.count.load(std::memory_order_relaxed);
    const std::uint64_t ms = GetTickCount64();
    std::vector<ID3D12Resource*> release;
    {
        std::lock_guard lock(g_title_textures_mutex);
        std::erase_if(g_retired_textures, [&](const RetiredTexture& r) {
            if (r.after_present > now && (r.after_execute > executes || r.after_ms > ms)) return false;
            release.push_back(r.resource);
            return true;
        });
    }
    for (ID3D12Resource* r : release) r->Release();
    static std::atomic<std::uint64_t> released{0};
    if (!release.empty()) {
        const std::uint64_t total = released.fetch_add(release.size()) + release.size();
        static std::atomic<std::uint64_t> logged_at{0};
        if (total >= logged_at.load() + 1000) {
            logged_at = total;
            BT_INFO("d3d12_xs", "%llu replaced title textures released\n", (unsigned long long)total);
        }
    }
}

// Guards the texture's bytes and says whether any page was written since the last call (true on the first).
bool title_texture_written(TitleTexture& t) {
    if (!t.written || t.written->region < 0) return true;
    return bootytrap::write_tracker::sync(*t.written, t.va, t.va + t.size, [](std::uintptr_t, std::uintptr_t) {});
}

void upload_title_texture(const TitleTexture& t);

std::atomic<MappedQuery> g_mapped_query{nullptr};

// Unmapped runs one refresh pass found (VirtualQuery's region for an uncommitted address): later textures in them are
// not asked about again in that pass.
using Holes = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

// Every page of [va, va + size) is committed: the range may span several XMem views. XMem's records answer for its
// regions; VirtualQuery only for other memory, as it walks a whole unmapped reservation in Wine (run fps3: 65k calls
// a minute from the waiting textures took the menus from 30 to 5 fps).
bool title_range_mapped(std::uint64_t va, std::uint64_t size, Holes* holes = nullptr) {
    if (const MappedQuery query = g_mapped_query.load(std::memory_order_acquire)) {
        const int mapped = query(va, size);
        if (mapped >= 0) return mapped == 1;
    }
    for (std::uint64_t at = va; at < va + size;) {
        if (holes)
            for (const auto& [begin, end] : *holes)
                if (at >= begin && at < end) return false;
        MEMORY_BASIC_INFORMATION mbi{};
        if (!VirtualQuery(reinterpret_cast<void*>(at), &mbi, sizeof(mbi))) return false;
        const auto base = reinterpret_cast<std::uint64_t>(mbi.BaseAddress);
        const std::uint64_t next = base + mbi.RegionSize;
        if (next <= at) return false;
        if (mbi.State != MEM_COMMIT) {
            if (holes) holes->emplace_back(base, next);
            return false;
        }
        at = next;
    }
    return true;
}

// New title textures are filled on workers instead of the creating thread, the game's render thread (sp124: about 10 s
// of a loading screen detiling there). Each submission first waits for the fills queued so far, helping with the
// queued ones. BOOTYTRAP_SYNC_TEXTURE_FILL=1 fills in line as before.
class TitleFillPool {
public:
    static TitleFillPool& get() {
        static TitleFillPool* pool = new TitleFillPool;
        return *pool;
    }

    static bool enabled() {
        static const bool on = [] {
            const char* v = std::getenv("BOOTYTRAP_SYNC_TEXTURE_FILL");
            return !(v && *v == '1');
        }();
        return on;
    }

    // Holds a reference until the fill is done: the title may release the texture meanwhile.
    void queue(const TitleTexture& t) {
        t.resource->AddRef();
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back(t);
            ++pending_;
        }
        bootytrap::stats::named("title_fill.async").fetch_add(1, std::memory_order_relaxed);
        wake_.notify_one();
    }

    void drain() {
        if (pending_.load(std::memory_order_acquire) == 0) return;
        BT_SECTION("title texture fill wait");
        for (;;) {
            TitleTexture t;
            {
                std::unique_lock lock(mutex_);
                if (jobs_.empty()) {
                    done_.wait(lock, [&] { return pending_.load(std::memory_order_acquire) == 0 || !jobs_.empty(); });
                    if (jobs_.empty()) return;
                }
                t = std::move(jobs_.front());
                jobs_.pop_front();
            }
            run(t);
        }
    }

private:
    TitleFillPool() {
        for (int i = 0; i < kWorkers; ++i) std::thread([this] { work(); }).detach();
    }

    void work() {
        for (;;) {
            TitleTexture t;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return !jobs_.empty(); });
                t = std::move(jobs_.front());
                jobs_.pop_front();
            }
            run(t);
        }
    }

    // The title can unmap the bytes before a worker gets to them: such a texture is not filled, as it is dead.
    // Slot 31 may have remapped a GPU-view texture's pages since: they are looked up again (the refresh after the
    // drain sees the epoch change too, and fills it again).
    void run(TitleTexture& t) {
        bool live = true;
        if (t.gpu_pages.empty()) {
            live = title_range_mapped(t.va, t.size);
        } else if (const std::uint64_t epoch = g_gpu_view_epoch.load(std::memory_order_acquire); epoch != t.gpu_epoch) {
            t.gpu_epoch = epoch;
            live = gpu_view_backings(t.va, t.size, t.gpu_pages);
        }
        if (live) upload_title_texture(t);
        else bootytrap::stats::named("title_fill.unmapped").fetch_add(1, std::memory_order_relaxed);
        ID3D12Resource* resource = t.resource;
        {
            std::lock_guard lock(mutex_);
            --pending_;
        }
        done_.notify_all();
        resource->Release();
    }

    static constexpr int kWorkers = 4;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::deque<TitleTexture> jobs_;
    std::atomic<std::uint64_t> pending_{0};
};

// Guards the texture's bytes and fills it once they are all mapped; false while they are not. `async`: a texture in
// CPU-mapped memory is filled by TitleFillPool.
bool make_title_texture_ready(TitleTexture& t, Holes* holes = nullptr, bool async = false) {
    namespace wt = bootytrap::write_tracker;
    if (t.ready) return true;
    if (!title_range_mapped(t.va, t.size, holes)) {
        if (!gpu_view_backings(t.va, t.size, t.gpu_pages)) return false;
        t.gpu_epoch = g_gpu_view_epoch.load(std::memory_order_acquire);
        t.ready = true;
        if (async && !t.sparse && TitleFillPool::enabled()) {
            TitleFillPool::get().queue(t);
            ++t.uploads;
        } else {
            upload_title_texture(t);
        }
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 12)
            BT_INFO("d3d12_xs", "title texture at 0x%llx (%llux%u format %u) filled from slot 31's GPU "
                         "view, %zu pages\n", static_cast<unsigned long long>(t.va),
                         static_cast<unsigned long long>(t.desc.Width), t.desc.Height, unsigned(t.desc.Format),
                         t.gpu_pages.size());
        return true;
    }
    t.written = std::make_shared<wt::Cursor>(wt::cursor(wt::track(t.va, t.size)));
    title_texture_written(t);  // guarded before the first fill, so a write during it is seen
    t.ready = true;
    if (async && !t.sparse && TitleFillPool::enabled()) {
        TitleFillPool::get().queue(t);
        ++t.uploads;
    } else {
        upload_title_texture(t);
    }
    if (t.made_ms && GetTickCount64() - t.made_ms > 1000) {  // DEBUG, uncommitted: a texture that had to wait
        static std::atomic<int> said{0};
        if (said.fetch_add(1) < 40)
            BT_DEBUG("d3d12_xs", "title texture ready after %.1f s: slot %u at 0x%llx %llux%u format %u mips %u",
                         double(GetTickCount64() - t.made_ms) / 1000.0, t.origin, (unsigned long long)t.va,
                         (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.Format), t.desc.MipLevels);
    }
    return true;
}

TitleTexture make_title_texture(std::uint64_t va, std::uint64_t size, const D3D12_RESOURCE_DESC& desc,
                                ID3D12Resource* resource, std::uint32_t swizzle) {
    BT_SECTION("title texture create");
    if (const std::uint64_t tiled = rt::xg::tiled_size(desc, swizzle)) size = tiled;
    else {
        if (swizzle && (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || desc.DepthOrArraySize > 1)) {
            static std::atomic<int> said{0};
            if (said.fetch_add(1, std::memory_order_relaxed) < 8)
                BT_WARN("d3d12_xs", "3D/array title texture 0x%llx %llux%ux%u format %u mips %u: swizzle %u has no layout, "
                        "copied as linear (%llu bytes)\n", (unsigned long long)va, (unsigned long long)desc.Width,
                        desc.Height, unsigned(desc.DepthOrArraySize), unsigned(desc.Format), desc.MipLevels, swizzle,
                        (unsigned long long)size);
            std::lock_guard lock(list_probe::g_unlaid_mutex);
            if (list_probe::g_unlaid_titles.size() < 64) list_probe::g_unlaid_titles.push_back({va, size, desc, swizzle, nullptr});
        }
        swizzle = 0;
    }
    TitleTexture t{va, size, desc, resource, nullptr};
    t.swizzle = swizzle;
    if ((swizzle == 9 || swizzle == 10) && rt::d3d12::sparse_texture(resource)) {
        ID3D12Device* device = nullptr;
        if (SUCCEEDED(resource->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&device))) && device) {
            UINT total = 0, count = desc.MipLevels;
            D3D12_PACKED_MIP_INFO packed{};
            D3D12_TILE_SHAPE shape{};
            t.tilings.resize(count);
            device->GetResourceTiling(resource, &total, &packed, &shape, &count, 0, t.tilings.data());
            device->Release();
            t.tilings.resize(count);
            t.packed_start = packed.StartTileIndexInOverallResource;
            t.packed_tiles = packed.NumTilesForPackedMips;
            t.sparse = total != 0;
        }
    }
    t.made_ms = GetTickCount64();
    make_title_texture_ready(t, nullptr, true);
    return t;
}

unsigned subresource_count(const D3D12_RESOURCE_DESC& d) {
    const unsigned slices = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : std::max<unsigned>(d.DepthOrArraySize, 1);
    return std::max<unsigned>(d.MipLevels, 1) * slices;
}

// A sparse title texture follows slot 31's view page by page: an unmapped page's tile is unbound; a page mapped, moved
// or written (`written`, DirectStorage) is detiled on its own (rt::xg::detile_page) and its tile bound and filled.
// `written` null: every mapped page that is not bound yet.
void sync_sparse_texture(const TitleTexture& t, const std::set<GpuBacking>* written) {
    const std::size_t n = t.gpu_pages.size();
    if (t.bound.size() != n) {
        t.bound.resize(n, GpuBacking{nullptr, 0});
        t.page_tile.resize(n, ~0u);
    }
    std::vector<std::uint32_t> unmap;
    std::vector<std::uint32_t> fill;
    for (std::uint32_t p = 0; p < n; ++p) {
        const GpuBacking& now = t.gpu_pages[p];
        if (!now.first) {
            if (t.bound[p].first && t.page_tile[p] != ~0u) unmap.push_back(t.page_tile[p]);
            t.bound[p] = {nullptr, 0};
            continue;
        }
        if (t.bound[p] != now || (written && written->count(now))) fill.push_back(p);
    }
    if (!unmap.empty()) rt::d3d12::title_tiles(t.resource, nullptr, 0, unmap.data(), unmap.size());
    // Texels per block side: 4 for the block-compressed formats (BC1-BC5 70-84, BC6H/BC7 94-99), else 1.
    const UINT f = UINT(t.desc.Format);
    const struct { UINT dim; } block{(f >= 70 && f <= 84) || (f >= 94 && f <= 99) ? 4u : 1u};
    constexpr std::size_t kBatch = 256;
    for (std::size_t first = 0; first < fill.size(); first += kBatch) {
        struct Page {
            std::uint32_t index;
            std::vector<rt::xg::PageRect> rects;
            std::vector<std::uint8_t> storage;
        };
        std::vector<Page> pages;
        std::vector<std::uint32_t> map;
        for (std::size_t i = first; i < fill.size() && i < first + kBatch; ++i) {
            const std::uint32_t p = fill[i];
            std::uint64_t section_size = 0;
            const auto* view = static_cast<const std::uint8_t*>(gpu_section_view(t.gpu_pages[p].first, section_size));
            if (!view || t.gpu_pages[p].second + 0x10000 > section_size) continue;
            Page page{p, {}, {}};
            bool tail = false;
            std::uint32_t mip = 0, tx = 0, ty = 0;
            if (!rt::xg::detile_page(t.desc, t.swizzle, p, view + t.gpu_pages[p].second, page.rects, page.storage, tail,
                                     mip, tx, ty))
                continue;
            std::uint32_t tile = ~0u;
            if (tail) {
                if (t.packed_tiles) tile = t.packed_start;
            } else if (mip < t.tilings.size() && t.tilings[mip].StartTileIndexInOverallResource != D3D12_PACKED_TILE) {
                tile = t.tilings[mip].StartTileIndexInOverallResource + ty * t.tilings[mip].WidthInTiles + tx;
            }
            if (tile == ~0u) continue;
            t.page_tile[p] = tile;
            map.push_back(tile);
            pages.push_back(std::move(page));
        }
        if (map.empty()) continue;
        if (!rt::d3d12::title_tiles(t.resource, map.data(), map.size(), nullptr, 0)) return;
        std::vector<rt::d3d12::TextureWrite> writes;
        for (const Page& page : pages) {
            for (const rt::xg::PageRect& r : page.rects) {
                const UINT width = std::max<UINT>(1, UINT(t.desc.Width >> r.mip)), height = std::max<UINT>(1, t.desc.Height >> r.mip);
                D3D12_BOX box{r.x * block.dim, r.y * block.dim, 0, std::min(width, (r.x + r.width) * block.dim),
                              std::min(height, (r.y + r.height) * block.dim), 1};
                if (box.left >= box.right || box.top >= box.bottom) continue;
                writes.push_back({r.mip, box, page.storage.data() + r.offset, r.row_pitch});
            }
            t.bound[page.index] = t.gpu_pages[page.index];
        }
        if (!writes.empty() && !rt::d3d12::write_texture_regions(t.resource, writes.data(), writes.size()))
            for (const rt::d3d12::TextureWrite& w : writes)
                t.resource->WriteToSubresource(w.subresource, &w.box, w.data, w.row_pitch, 0);
    }
    ++t.uploads;
}

void upload_title_texture(const TitleTexture& t) {
    BT_SECTION("title texture fill (detile, upload)");
    if (t.sparse && !t.gpu_pages.empty()) {
        sync_sparse_texture(t, nullptr);
        return;
    }
    ++t.uploads;
    std::vector<std::uint8_t> gathered;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(t.va);
    if (!t.gpu_pages.empty()) {
        if (!read_gpu_view(t.va, t.size, t.gpu_pages, gathered)) return;
        bytes = gathered.data();
    }
    if (t.uploads == 1 && !t.swizzle && (t.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || t.desc.DepthOrArraySize > 1))
        list_probe::note_unlaid_title_bytes(t.va, bytes, t.size);
    // 3D textures and arrays: console_layout (xg_xs.cpp) detiles only single-slice 2D textures, so their swizzle mode
    // and size are logged for the work on their layout (sp22: the 17x17x17 colour-grading LUTs came out in Z order).
    if ((t.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D || t.desc.DepthOrArraySize > 1) && t.desc.Width > 1 &&
        (t.uploads == 1 || t.uploads == 4 || t.uploads == 16)) {
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 48) {
            std::vector<std::uint8_t> probe;
            std::uint32_t row = 0, slice = 0;
            const bool detiled = t.swizzle && rt::xg::tiled_subresource(t.desc, t.swizzle, 0,
                                                                         bytes,
                                                                         t.size, probe, row, slice);
            BT_INFO("d3d12_xs", "title texture 0x%llx: %s %llux%ux%u format %u mips %u, swizzle %u, %llu bytes, %s\n",
                    (unsigned long long)t.va, t.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? "3D" : "array",
                    (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.DepthOrArraySize),
                    unsigned(t.desc.Format), t.desc.MipLevels, t.swizzle, (unsigned long long)t.size,
                    !t.swizzle ? "linear" : detiled ? "detiled" : "NOT detiled (no console layout)");
            // The console bytes as the title wrote them, for finding the 3D swizzle offline (tools/amd_swizzle.py).
            char path[200];
            std::snprintf(path, sizeof(path),
                          "Z:\\home\\akira\\Games\\leonida-work\\runs\\texdump\\tiled_%llx_%llux%ux%u_d%u_f%u_s%u_u%u.bin",
                          (unsigned long long)t.va, (unsigned long long)t.desc.Width, t.desc.Height,
                          unsigned(t.desc.DepthOrArraySize), unsigned(t.desc.Dimension), unsigned(t.desc.Format),
                          t.swizzle, t.uploads);
            if (FILE* f = std::fopen(path, "wb")) {
                std::fwrite(bytes, 1, std::size_t(t.size), f);
                std::fclose(f);
            }
        }
    }
    if (t.swizzle) {
        std::vector<std::uint8_t> linear;
        for (unsigned sub = 0; sub < subresource_count(t.desc); ++sub) {
            std::uint32_t row = 0, slice = 0;
            if (!rt::xg::tiled_subresource(t.desc, t.swizzle, sub, bytes, t.size, linear, row, slice))
                break;
            t.resource->WriteToSubresource(sub, nullptr, linear.data(), row, slice);
            // BOOTYTRAP_TEXDUMP=1: the first 512x512 GPU-view textures, detiled. =2: the first 64 fills of any
            // texture (mip 0), named with size, format, swizzle mode and fill count, to find a mis-tiled one.
            static const char mode = [] {
                const char* v = std::getenv("BOOTYTRAP_TEXDUMP");
                return BT_DEBUG_ON && v ? *v : '0';
            }();
            const bool wanted = mode == '2' || (mode == '1' && !t.gpu_pages.empty() && t.desc.Width == 512 &&
                                                t.desc.Height == 512);
            if (wanted && sub == 0) {
                static std::atomic<int> dumped{0};
                const int n = dumped.fetch_add(1, std::memory_order_relaxed);
                if (n < (mode == '2' ? 64 : 24)) {
                    char path[200];
                    std::snprintf(path, sizeof(path), "Z:\\home\\akira\\Games\\leonida-work\\runs\\texdump\\%02d_%llx_%llux%u_f%u_s%u_u%u_r%u.bin",
                                  n, (unsigned long long)t.va, (unsigned long long)t.desc.Width, t.desc.Height,
                                  unsigned(t.desc.Format), t.swizzle, t.uploads, row);
                    if (FILE* f = std::fopen(path, "wb")) {
                        std::fwrite(linear.data(), 1, linear.size(), f);
                        std::fclose(f);
                    }
                }
            }
        }
        return;
    }
    for (unsigned sub = 0; sub < subresource_count(t.desc); ++sub) {
        std::uint64_t offset = 0, total = 0;
        std::uint32_t row = 0, slice = 0;
        if (!rt::xg::linear_subresource(t.desc, sub, offset, row, slice, total) || offset >= t.size) break;
        t.resource->WriteToSubresource(sub, nullptr, bytes + offset, row, slice);
    }
}

// Called before every ExecuteCommandLists: textures whose bytes the title wrote are filled again.
void report_texture_breakdown();  // DEBUG: below, with the sparse refusal counts

void refresh_title_textures() {
    // Outside the registry lock: a worker's last Release of a texture destroys it, and its watch takes the lock.
    TitleFillPool::get().drain();
    BT_SECTION("title textures refresh");
    std::lock_guard lock(g_title_textures_mutex);
    // Textures still waiting for their pages are looked at every 250 ms, not at every submit.
    static ULONGLONG polled = 0;
    const ULONGLONG now = GetTickCount64();
    const bool poll = now - polled >= 250;
    if (poll) polled = now;
    Holes holes;
    std::int64_t ready = 0;
    // GPU-view textures are filled again when DirectStorage wrote one of their pages, or slot 31 remapped one.
    std::vector<rt::xmem::GpuPageEvent> written_events;
    take_streamed_writes(written_events);
    std::set<GpuBacking> written;
    for (const auto& e : written_events) written.insert({e.section, e.offset});
    const std::uint64_t epoch = g_gpu_view_epoch.load(std::memory_order_acquire);
    std::vector<GpuBacking> now_pages;
    if (poll) {  // DEBUG: live title textures by origin, every 5 s
        static ULONGLONG said = 0;
        if (now - said >= 5000) {
            said = now;
            std::size_t streamed = 0, view_mip_above0 = 0;
            std::set<std::uint64_t> view_vas;
            std::uint64_t view_bytes = 0, view_used = 0;
            std::uint64_t streamed_bytes = 0, streamed_in_view = 0, streamed_mapped = 0;
            for (const TitleTexture& t : g_title_textures) {
                if (t.origin == 133) {
                    ++streamed;
                    streamed_bytes += t.size;
                    // In slot 31's view: the 64 KiB pages mapped now (the console's tiles cost only where mapped).
                    if (!t.gpu_pages.empty()) {
                        streamed_in_view += t.size;
                        for (const GpuBacking& page : t.gpu_pages) streamed_mapped += page.first ? 0x10000 : 0;
                    }
                    continue;
                }
                view_vas.insert(t.va);
                view_mip_above0 += t.view_mip > 0;
                // Mip chain bytes from mip 0 and from the view's first mip (BC: 4x4 blocks; close enough).
                std::uint64_t all = 0, used = 0;
                std::uint64_t w = t.desc.Width, h = t.desc.Height;
                for (unsigned m = 0; m < std::max<unsigned>(t.desc.MipLevels, 1); ++m) {
                    const std::uint64_t mip = std::max<std::uint64_t>(w >> m, 1) * std::max<std::uint64_t>(h >> m, 1);
                    all += mip;
                    if (m >= t.view_mip) used += mip;
                }
                const std::uint64_t per = all ? t.size / all : 0;
                view_bytes += t.size;
                view_used += per * used;
            }
            BT_INFO("d3d12_xs", "streamed textures (slot 133): %llu MiB allocated; %llu MiB of them in slot 31's view, of "
                    "which %llu MiB mapped now\n", (unsigned long long)(streamed_bytes >> 20),
                    (unsigned long long)(streamed_in_view >> 20), (unsigned long long)(streamed_mapped >> 20));
            BT_INFO("d3d12_xs", "title textures live: %zu streamed (slot 133), %zu from views (slot 70) at %zu addresses, "
                    "%zu viewed from a mip > 0, %llu MiB of which their views use %llu MiB; %zu waiting to be freed\n",
                    streamed, g_title_textures.size() - streamed, view_vas.size(), view_mip_above0,
                    (unsigned long long)(view_bytes >> 20), (unsigned long long)(view_used >> 20),
                    g_retired_textures.size());
            report_texture_breakdown();
        }
    }
    std::vector<const TitleTexture*> unmapped;
    // GPU-view textures are visited only when slot 31 remapped one of their pages (looked at every 250 ms) or
    // DirectStorage wrote one: walking all of them at every submission (~14,500 while loading) took ~2 ms of it.
    std::unordered_map<TitleTexture*, TitleTextureList::iterator> remapped, rewritten;
    if (poll) {
        std::vector<std::uint64_t> changed;
        take_view_changes(changed);
        std::sort(changed.begin(), changed.end());
        changed.erase(std::unique(changed.begin(), changed.end()), changed.end());
        for (const std::uint64_t page : changed)
            for (const TitleTextureList::iterator it : g_title_textures.overlapping(page, 0x10000))
                if (it->ready && !it->gpu_pages.empty()) remapped.emplace(&*it, it);
    }
    for (const GpuBacking& page : written)
        g_title_textures.with_page(page, [&](TitleTextureList::iterator it) { rewritten.emplace(&*it, it); });
    for (auto& [ptr, it] : remapped) {
        TitleTexture& t = *it;
        t.gpu_epoch = epoch;
        if (!gpu_view_backings(t.va, t.size, now_pages)) {
            // None of its pages is in slot 31's view any more: a sparse texture's tiles are unbound, and a view texture
            // (slot 70) is dead (sp41: 2,800 of them stayed live, the title never releases them as it owns none).
            if (t.sparse) {
                g_title_textures.set_gpu_pages(it, now_pages);
                sync_sparse_texture(t, nullptr);
            }
            if (t.origin == 70) unmapped.push_back(&t);
            rewritten.erase(ptr);
            continue;
        }
        if (now_pages == t.gpu_pages) continue;
        g_title_textures.set_gpu_pages(it, now_pages);
        rewritten.erase(ptr);
        if (t.sparse) sync_sparse_texture(t, &written);
        else upload_title_texture(t);
    }
    for (auto& [ptr, it] : rewritten) {
        if (it->sparse) sync_sparse_texture(*it, &written);
        else upload_title_texture(*it);
    }
    if (poll)
        for (const TitleTextureList::iterator it : g_title_textures.waiting())
            if (make_title_texture_ready(*it, &holes)) g_title_textures.became_ready(it);
    for (const TitleTextureList::iterator it : g_title_textures.cpu())
        if (title_texture_written(*it)) upload_title_texture(*it);
    ready = std::int64_t(g_title_textures.size() - g_title_textures.waiting_count());
    if (!unmapped.empty()) {
        const std::uint64_t presents = bootytrap::stats::present_x.count.load(std::memory_order_relaxed);
        const std::uint64_t executes = bootytrap::stats::execute_lists.count.load(std::memory_order_relaxed);
        std::set<const TitleTexture*> dead(unmapped.begin(), unmapped.end());
        g_title_textures.erase_if([&](const TitleTexture& t) {
            if (!dead.count(&t)) return false;
            if (t.resource && t.owned)
                g_retired_textures.push_back({t.resource, presents + kRetireAfterPresents,
                                              executes + kRetireAfterExecutes, now + kRetireAfterMs});
            return true;
        });
    }
    bootytrap::stats::title_textures_ready = ready;
    if constexpr (BT_DEBUG_ON) {  // the textures still waiting for their pages, grouped, every 10 s
        static ULONGLONG reported = now;
        if (now - reported >= 10000) {
            reported = now;
            std::vector<const TitleTexture*> busy;
            for (const TitleTexture& t : g_title_textures)
                if (t.uploads > 2) busy.push_back(&t);
            std::sort(busy.begin(), busy.end(), [](auto* a, auto* b) { return a->uploads > b->uploads; });
            for (std::size_t i = 0; i < busy.size() && i < 5; ++i)
                BT_DEBUG("refilled title textures", "0x%llx %llux%u format %u swizzle %u: %u fills%s\n",
                         (unsigned long long)busy[i]->va, (unsigned long long)busy[i]->desc.Width, busy[i]->desc.Height,
                         unsigned(busy[i]->desc.Format), busy[i]->swizzle, busy[i]->uploads,
                         busy[i]->gpu_pages.empty() ? " (CPU pages)" : " (slot 31 pages)");
            std::map<std::string, std::pair<int, std::uint64_t>> groups;
            for (const TitleTexture& t : g_title_textures) {
                if (t.ready) continue;
                char key[96];
                std::snprintf(key, sizeof(key), "slot %u %llux%u format %u mips %u", t.origin,
                              (unsigned long long)t.desc.Width, t.desc.Height, unsigned(t.desc.Format), t.desc.MipLevels);
                auto& g = groups[key];
                if (!g.first++) g.second = t.va;
            }
            std::vector<std::pair<int, std::string>> top;
            for (const auto& [k, v] : groups) top.emplace_back(v.first, k);
            std::sort(top.rbegin(), top.rend());
            for (std::size_t i = 0; i < top.size() && i < 8; ++i) {
                const std::uint64_t va = groups[top[i].second].second;
                MEMORY_BASIC_INFORMATION mbi{};
                VirtualQuery(reinterpret_cast<void*>(va), &mbi, sizeof(mbi));
                std::uint64_t size = 0, have = 0, total = 0, missing = 0;
                g_title_textures.at(va, [&](TitleTextureList::iterator it) { size = it->size; });
                {
                    std::lock_guard gl(g_gpu_pages_mutex);
                    for (std::uint64_t pg = va & ~0xFFFFull; pg < va + size; pg += 0x10000, ++total) {
                        if (g_gpu_view_pages.count(pg)) ++have;
                        else if (!missing) missing = pg;
                    }
                }
                BT_DEBUG("waiting title textures", "%d x %s, e.g. 0x%llx size 0x%llx (state 0x%lx, "
                             "allocation %p), %llu of %llu pages in slot 31's view, first missing 0x%llx, %zu mapped there\n",
                             top[i].first, top[i].second.c_str(), (unsigned long long)va, (unsigned long long)size,
                             mbi.State, mbi.AllocationBase, (unsigned long long)have, (unsigned long long)total,
                             (unsigned long long)missing, g_gpu_view_pages.size());
            }
        }
    }
    bootytrap::stats::title_textures_waiting = std::int64_t(g_title_textures.size()) - ready;
}

// A title texture as a sparse image (docs/sparse_gpu_va.md section 6): a 2D single-slice texture in a 64 KiB console
// layout whose pages are not mapped on the CPU (slot 31's view holds them) is made a reserved resource, whose tiles
// sync_sparse_texture binds page by page. E_NOTIMPL when it does not qualify; BOOTYTRAP_SPARSE_TEXTURES=0 turns it off.
// DEBUG: why title textures were not made sparse, as counts and console bytes (the texture breakdown report)
enum SparseRefusal { kRefuseOff, kRefuseSwizzle, kRefuseShape, kRefuseGpuWritten, kRefuseCpuMapped, kRefuseCreate,
                     kRefuseCount };
const char* const kRefusalNames[kRefuseCount] = {"off", "not 64 KiB", "array/3D/MSAA", "GPU-written", "CPU-mapped",
                                                 "create failed"};
std::atomic<std::uint64_t> g_refusals[kRefuseCount], g_refusal_bytes[kRefuseCount];
void note_refusal(SparseRefusal why, const D3D12_RESOURCE_DESC& title_desc, std::uint32_t swizzle) {
    ++g_refusals[why];
    D3D12_RESOURCE_DESC desc = title_desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    if (swizzle) g_refusal_bytes[why] += rt::xg::tiled_size(desc, swizzle);
}

// DEBUG (every 5 s with the live textures report, the caller holding g_title_textures_mutex): title texture memory by
// origin (slot 133 streamed, slot 70 views), console tiling (64 KiB: modes 9/10; 4 KiB; linear) and dense or sparse,
// as console bytes and, for streamed ones, the bytes of their pages slot 31 maps now; the sparse tile pool; why
// textures were not made sparse. What 5b's budget (docs/sparse_gpu_va.md) needs: where the texture VRAM goes.
void report_texture_breakdown() {
    struct Sum {
        std::uint64_t count = 0, bytes = 0, mapped = 0;
    };
    std::map<std::string, Sum> sums;
    for (const TitleTexture& t : g_title_textures) {
        const std::uint32_t sw = t.swizzle;
        const char* tiling = sw == 9 || sw == 10 ? "64K" : sw == 0 ? "linear" : sw <= 8 ? "4K" : "other";
        char key[64];
        std::snprintf(key, sizeof key, "%u/%s/%s/sw%u", t.origin, tiling, t.sparse ? "sparse" : "dense", sw);
        Sum& sum = sums[key];
        ++sum.count;
        sum.bytes += t.size;
        for (const GpuBacking& page : t.gpu_pages) sum.mapped += page.first ? 0x10000 : 0;
    }
    std::string text;
    for (const auto& [key, sum] : sums) {
        char one[128];
        std::snprintf(one, sizeof one, " %s: %llu, %llu MiB (%llu MiB mapped);", key.c_str(),
                      (unsigned long long)sum.count, (unsigned long long)(sum.bytes >> 20),
                      (unsigned long long)(sum.mapped >> 20));
        text += one;
    }
    std::uint64_t pool = 0, free_tiles = 0;
    rt::d3d12::title_tile_pool_stats(pool, free_tiles);
    std::string refusals;
    for (int i = 0; i < kRefuseCount; ++i) {
        if (!g_refusals[i]) continue;
        char one[96];
        std::snprintf(one, sizeof one, " %s %llu (%llu MiB);", kRefusalNames[i], (unsigned long long)g_refusals[i].load(),
                      (unsigned long long)(g_refusal_bytes[i].load() >> 20));
        refusals += one;
    }
    BT_INFO("texture breakdown", "origin/tiling/kind/swizzle: count, console MiB (mapped):%s | tile pool %llu MiB, %llu "
            "MiB free | not sparse (since start):%s\n", text.c_str(), (unsigned long long)(pool >> 20),
            (unsigned long long)((free_tiles * 0x10000) >> 20), refusals.c_str());
    std::uint64_t account_bytes[5], account_count[5];
    const char* const* names = nullptr;
    rt::d3d12::texture_accounting(account_bytes, account_count, names);
    std::string accounts;
    for (int i = 0; i < 5; ++i) {
        char one[96];
        std::snprintf(one, sizeof one, " %s %llu, %llu MiB;", names[i], (unsigned long long)account_count[i],
                      (unsigned long long)(account_bytes[i] >> 20));
        accounts += one;
    }
    BT_INFO("texture breakdown", "texture memory live, Vulkan sizes:%s\n", accounts.c_str());
    // The same for the overlay, a line each
    std::string lines;
    char one[160];
    for (const auto& [key, sum] : sums) {
        std::snprintf(one, sizeof one, "%-24s %6llu  %6llu MiB  (%llu MiB mapped)\n", key.c_str(),
                      (unsigned long long)sum.count, (unsigned long long)(sum.bytes >> 20),
                      (unsigned long long)(sum.mapped >> 20));
        lines += one;
    }
    std::snprintf(one, sizeof one, "tile pool %llu MiB, %llu MiB free\n", (unsigned long long)(pool >> 20),
                  (unsigned long long)((free_tiles * 0x10000) >> 20));
    lines += one;
    for (int i = 0; i < 5; ++i) {
        if (!account_count[i]) continue;
        std::snprintf(one, sizeof one, "%-30s %6llu  %6llu MiB\n", names[i], (unsigned long long)account_count[i],
                      (unsigned long long)(account_bytes[i] >> 20));
        lines += one;
    }
    if (!refusals.empty()) lines += "not sparse:" + refusals + "\n";
    {
        bootytrap::stats::TextBlock& block = bootytrap::stats::texture_summary();
        std::lock_guard lock(block.mutex);
        block.text = std::move(lines);
        block.at_ns = bootytrap::stats::now_ns();
    }
}

HRESULT create_sparse_title_texture(ID3D12Device* real, const D3D12_RESOURCE_DESC& title_desc, std::uint64_t va,
                                    REFIID riid, void** out) {
    static const bool enabled = [] {
        const char* v = std::getenv("BOOTYTRAP_SPARSE_TEXTURES");
        return !v || *v != '0';
    }();
    constexpr std::uint32_t kGpuWritten = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const std::uint32_t swizzle = title_swizzle(title_desc);
    const auto refuse = [&](SparseRefusal why) {
        note_refusal(why, title_desc, swizzle);
        return E_NOTIMPL;
    };
    if (!enabled || !real) return refuse(kRefuseOff);
    if (swizzle != 9 && swizzle != 10) return refuse(kRefuseSwizzle);
    if (title_desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || title_desc.DepthOrArraySize != 1 ||
        title_desc.SampleDesc.Count > 1)
        return refuse(kRefuseShape);
    if (static_cast<std::uint32_t>(title_desc.Flags) & kGpuWritten) return refuse(kRefuseGpuWritten);
    D3D12_RESOURCE_DESC desc = title_desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    const std::uint64_t size = rt::xg::tiled_size(desc, swizzle);
    if (!size || title_range_mapped(va, size)) return refuse(kRefuseCpuMapped);
    desc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
    desc.Alignment = 0;
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    const HRESULT hr = real->CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, nullptr, riid, out);
    if (FAILED(hr)) note_refusal(kRefuseCreate, title_desc, swizzle);
    // Its console address, as slot 133's handler records it for the committed textures it makes.
    if (SUCCEEDED(hr) && out && *out) d3d12::set_resource_title_va(static_cast<ID3D12Resource*>(*out), va);
    return hr;
}

// Attached to a streamed texture as private data: released when the texture is destroyed, which is when the title
// has freed it, and its entry goes then (sp40/sp41: an extra reference kept evicted textures alive, 6 GiB).
// {7c1d2e44-5a9b-4f1e-b3a2-0d6e8c41f5a7}
constexpr GUID kTitleTextureWatchKey{0x7c1d2e44, 0x5a9b, 0x4f1e, {0xb3, 0xa2, 0x0d, 0x6e, 0x8c, 0x41, 0xf5, 0xa7}};
class TitleTextureWatch final : public IUnknown {
public:
    explicit TitleTextureWatch(ID3D12Resource* resource, void (*on_destroy)(ID3D12Resource*) = nullptr)
        : resource_(resource), on_destroy_(on_destroy) {}
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override {
        if (!out) return E_POINTER;
        if (riid != __uuidof(IUnknown)) {
            *out = nullptr;
            return E_NOINTERFACE;
        }
        *out = this;
        AddRef();
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG left = --refs_;
        if (left == 0) {
            if (on_destroy_) {
                on_destroy_(resource_);
            } else {
                std::lock_guard lock(g_title_textures_mutex);
                g_title_textures.with_resource(resource_, [](TitleTextureList::iterator it) {
                    if (!it->owned) g_title_textures.erase(it);
                });
            }
            delete this;
        }
        return left;
    }

private:
    std::atomic<ULONG> refs_{1};
    ID3D12Resource* resource_;
    void (*on_destroy_)(ID3D12Resource*);
};

// A slot-133 texture: tracked (no reference: TitleTextureWatch) and filled like a slot-70 one.
void track_title_texture(std::uint64_t va, const D3D12_RESOURCE_DESC& title_desc, ID3D12Resource* resource) {
    D3D12_RESOURCE_DESC desc = title_desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    std::uint64_t offset = 0, size = 0;
    std::uint32_t row = 0, slice = 0;
    if (!rt::xg::linear_subresource(desc, 0, offset, row, slice, size)) return;
    TitleTexture t = make_title_texture(va, size, desc, resource, title_swizzle(title_desc));
    t.origin = 133;
    // No reference of ours: the title frees the texture by releasing it, and the watch drops the entry then.
    if (auto* watch = new (std::nothrow) TitleTextureWatch(resource)) {
        resource->SetPrivateDataInterface(kTitleTextureWatchKey, watch);
        watch->Release();  // the resource holds the only reference now
    }
    // The 1024x1024 BC7 / BC5 textures whose pages never arrive (sp18/sp19): the first ones name the game code on the
    // stack (words in the image's text range, nearest first), the start of the static search for their loader.
    if (desc.Width == 1024 && desc.Height == 1024 &&
        (desc.Format == DXGI_FORMAT_BC7_UNORM || desc.Format == DXGI_FORMAT_BC7_UNORM_SRGB ||
         desc.Format == DXGI_FORMAT_BC5_UNORM)) {
        static std::atomic<int> traced{0};
        if (traced.fetch_add(1, std::memory_order_relaxed) < 12) {
            volatile std::uint64_t marker = 0;
            const auto* sp = reinterpret_cast<const std::uint64_t*>(const_cast<std::uint64_t*>(&marker));
            std::string frames;
            int found = 0;
            for (int i = 0; i < 1024 && found < 10; ++i) {
                const std::uint64_t w = sp[i];
                if (w >= 0x140001000ull && w < 0x146000000ull) {
                    char one[24];
                    std::snprintf(one, sizeof(one), " 0x%llx", (unsigned long long)w);
                    frames += one;
                    ++found;
                }
            }
            BT_INFO("d3d12_xs", "slot 133 title texture 0x%llx format %u: game code on the stack%s\n",
                    (unsigned long long)va, unsigned(desc.Format), frames.c_str());
        }
    }
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 12)
        BT_DEBUG("d3d12_xs", "slot 133 texture at 0x%llx: %llux%u format %u mips %u layout 0x%x%s, %s\n",
                     static_cast<unsigned long long>(va), static_cast<unsigned long long>(desc.Width), desc.Height,
                     static_cast<unsigned>(desc.Format), desc.MipLevels, static_cast<unsigned>(title_desc.Layout),
                     t.swizzle ? " (detiled)" : "", t.ready ? "filled from the title" : "filled once its pages are mapped");
    std::lock_guard lock(g_title_textures_mutex);
    retire_overlapping_textures(t.va, t.size);
    g_title_textures.push_back(t);
}

// The largest live title textures, BOOTYTRAP_CAPTURE_TEXTURES of them (1 or "on": 256). All of them, 13,755 in sp274,
// stalled the frame that queued their readbacks, and the capture was never written.
void list_probe::diag_queue_title_textures() {
    std::vector<ID3D12Resource*> textures;
    {
        std::lock_guard lock(g_title_textures_mutex);
        for (const TitleTexture& t : g_title_textures) textures.push_back(t.resource);
    }
    const std::size_t live = textures.size();
    std::size_t limit = 256;
    if (const char* v = std::getenv("BOOTYTRAP_CAPTURE_TEXTURES"); v && std::strtoull(v, nullptr, 10) > 1)
        limit = std::size_t(std::strtoull(v, nullptr, 10));
    const auto texels = [](ID3D12Resource* r) {
        const D3D12_RESOURCE_DESC d = r->GetDesc();
        return d.Width * d.Height * d.DepthOrArraySize;
    };
    std::stable_sort(textures.begin(), textures.end(),
                     [&](ID3D12Resource* a, ID3D12Resource* b) { return texels(a) > texels(b); });
    if (textures.size() > limit) textures.resize(limit);
    bootytrap::diag::log("title textures: %zu of %zu live, the largest", textures.size(), live);
    for (ID3D12Resource* r : textures) {
        bootytrap::diag::log("  title texture %s", diag_resource(r).c_str());
        diag_queue_dump(r, "title");
    }
}

// Textures the GPU writes that have a console address (slot 127's committed targets, slot 133's placed ones): a view
// the title makes at that address (slot 70) is a view of the texture itself, as on the console, where both are the
// same memory. A texture filled from the title's bytes would be overwritten by the CPU's view of that memory (run
// fps8: bloom targets re-uploaded every frame, 1.4 GiB per 2 s, 2 fps menus). A later texture at the same address
// takes its place here. The layer holds no reference: releasing its own while descriptors still named the texture
// lost the device (run ds1), and keeping one kept every replaced texture alive (sp43); the title's release decides.
std::mutex g_gpu_textures_mutex;
std::unordered_map<std::uint64_t, ID3D12Resource*> g_gpu_textures;

// No reference of ours (sp43: each texture the title placed again at an address stayed alive behind the map, the bulk
// of 7 GiB): the title's release ends it, as on a PC, and the watch drops its entry then.
// DEBUG: every live GPU-written texture at a console address, for the aliasing figure of the residency report.
std::unordered_map<ID3D12Resource*, std::uint64_t> g_gpu_textures_live;  // under g_gpu_textures_mutex

void register_gpu_texture(std::uint64_t va, ID3D12Resource* resource) {
    if (!va || !resource) return;
    {
        std::lock_guard lock(g_gpu_textures_mutex);
        g_gpu_textures[va] = resource;
        g_gpu_textures_live[resource] = va;
    }
    constexpr GUID kGpuTextureWatchKey{0x3b8e6f12, 0x9d47, 0x4c2a, {0x81, 0x5e, 0x26, 0xa9, 0x0c, 0x7d, 0xe4, 0x13}};
    if (auto* watch = new (std::nothrow) TitleTextureWatch(resource, [](ID3D12Resource* gone) {
            std::lock_guard lock(g_gpu_textures_mutex);
            std::erase_if(g_gpu_textures, [&](const auto& entry) { return entry.second == gone; });
            g_gpu_textures_live.erase(gone);
        })) {
        resource->SetPrivateDataInterface(kGpuTextureWatchKey, watch);
        watch->Release();
    }
}

}  // namespace (reopened below)

std::string bvh_probe_describe(std::uint64_t gpu_va) { return describe_bvh_page(gpu_va); }
bool bvh_probe_backing(std::uint64_t gpu_va, void*& section, std::uint64_t& offset) {
    return diag_gpu_view_backing(gpu_va & ~std::uint64_t(0xFFFF), section, offset);
}

// DEBUG: the live GPU-written textures at console addresses: how many, the bytes the layer allocates for them (each its
// own image), and the footprint of their address ranges (what they take where overlapping ones share memory, as on
// the console). docs/sparse_gpu_va.md section 6.
void gpu_texture_aliasing(std::uint64_t& count, std::uint64_t& allocated, std::uint64_t& footprint) {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    {
        std::lock_guard lock(g_gpu_textures_mutex);
        for (const auto& [resource, va] : g_gpu_textures_live) {
            const D3D12_RESOURCE_DESC desc = resource->GetDesc();
            ID3D12Device* device = nullptr;
            std::uint64_t size = 0;
            if (SUCCEEDED(resource->GetDevice(__uuidof(ID3D12Device), reinterpret_cast<void**>(&device))) && device) {
                const D3D12_RESOURCE_ALLOCATION_INFO info = device->GetResourceAllocationInfo(0, 1, &desc);
                size = info.SizeInBytes == ~0ull ? 0 : info.SizeInBytes;
                device->Release();
            }
            ranges.push_back({va, size});
        }
    }
    count = ranges.size();
    allocated = footprint = 0;
    std::sort(ranges.begin(), ranges.end());
    std::uint64_t end = 0;
    for (const auto& [va, size] : ranges) {
        allocated += size;
        const std::uint64_t start = std::max(va, end);
        if (va + size > start) footprint += va + size - start;
        end = std::max(end, va + size);
    }
}

void title_texture_ranges(std::vector<std::pair<std::uint64_t, std::uint64_t>>& out) {
    out.clear();
    {
        std::lock_guard lock(g_title_textures_mutex);
        for (const TitleTexture& t : g_title_textures) out.push_back({t.va, t.size});
    }
    std::lock_guard lock(g_gpu_textures_mutex);
    for (const auto& [va, resource] : g_gpu_textures) {
        D3D12_RESOURCE_DESC desc = resource->GetDesc();
        desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
        std::uint64_t offset = 0, size = 0;
        std::uint32_t row = 0, slice = 0;
        if (rt::xg::linear_subresource(desc, 0, offset, row, slice, size)) out.push_back({va, size});
    }
}

namespace {

ID3D12Resource* gpu_texture_at(std::uint64_t va, const D3D12_RESOURCE_DESC& desc) {
    std::lock_guard lock(g_gpu_textures_mutex);
    const auto it = g_gpu_textures.find(va);
    if (it == g_gpu_textures.end()) return nullptr;
    const D3D12_RESOURCE_DESC have = it->second->GetDesc();
    return have.Dimension == desc.Dimension && have.Width == desc.Width && have.Height == desc.Height &&
                   have.DepthOrArraySize == desc.DepthOrArraySize
               ? it->second
               : nullptr;
}

bool texture_view_at_address(DeviceProxy* self, const D3D12_RESOURCE_DESC& title_desc,
                             const D3D12_SHADER_RESOURCE_VIEW_DESC& srv, std::uint64_t va, std::uint64_t handle) {
    D3D12_RESOURCE_DESC desc = title_desc;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Alignment = 0;
    desc.Flags = D3D12_RESOURCE_FLAGS(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    std::uint64_t offset = 0, size = 0;
    std::uint32_t row = 0, slice = 0;
    if (ID3D12Resource* target = gpu_texture_at(va, desc)) {
        self->real->CreateShaderResourceView(target, &srv, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
        return true;
    }
    if (!rt::xg::linear_subresource(desc, 0, offset, row, slice, size)) return false;
    const auto find = [&] {
        ID3D12Resource* found = nullptr;
        g_title_textures.at(va, [&](TitleTextureList::iterator it) {
            const TitleTexture& t = *it;
            if (t.desc.Width == desc.Width && t.desc.Height == desc.Height && t.desc.Format == desc.Format &&
                t.desc.MipLevels == desc.MipLevels && t.desc.DepthOrArraySize == desc.DepthOrArraySize)
                found = t.resource;
        });
        return found;
    };
    ID3D12Resource* resource = nullptr;
    {
        std::lock_guard lock(g_title_textures_mutex);
        resource = find();
    }
    // Made outside the lock, which every submission's refresh takes; a thread that made the same texture meanwhile
    // wins, and this one is dropped.
    if (!resource) {
        D3D12_RESOURCE_DESC sparse_desc = desc;
        sparse_desc.Layout = title_desc.Layout;  // the Xbox layout word: its swizzle mode
        HRESULT hr = create_sparse_title_texture(self->real, sparse_desc, va, IID_PPV_ARGS(&resource));
        if (FAILED(hr)) {
            resource = nullptr;
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_CUSTOM;
            heap.CPUPageProperty = D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
            heap.MemoryPoolPreference = D3D12_MEMORY_POOL_L0;
            hr = self->real->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
                                                     nullptr, IID_PPV_ARGS(&resource));
        }
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 24)
            BT_INFO("d3d12_xs", "slot 70 texture at 0x%llx: %llux%u format %u mips %u layout 0x%x -> 0x%08lx\n",
                         static_cast<unsigned long long>(va), static_cast<unsigned long long>(desc.Width), desc.Height,
                         static_cast<unsigned>(desc.Format), desc.MipLevels, static_cast<unsigned>(title_desc.Layout),
                         static_cast<unsigned long>(hr));
        if (FAILED(hr)) return false;
        TitleTexture t = make_title_texture(va, size, desc, resource, title_swizzle(title_desc));
        t.origin = 70;
        t.owned = true;
        switch (srv.ViewDimension) {
        case D3D12_SRV_DIMENSION_TEXTURE2D: t.view_mip = srv.Texture2D.MostDetailedMip; break;
        case D3D12_SRV_DIMENSION_TEXTURE2DARRAY: t.view_mip = srv.Texture2DArray.MostDetailedMip; break;
        case D3D12_SRV_DIMENSION_TEXTURECUBE: t.view_mip = srv.TextureCube.MostDetailedMip; break;
        case D3D12_SRV_DIMENSION_TEXTURE3D: t.view_mip = srv.Texture3D.MostDetailedMip; break;
        default: break;
        }
        if (!t.ready) {
            static std::atomic<int> waiting{0};
            if (waiting.fetch_add(1, std::memory_order_relaxed) < 12)
                BT_INFO("d3d12_xs", "slot 70 texture at 0x%llx (%llu bytes): pages not all mapped yet, "
                             "filled once they are\n", static_cast<unsigned long long>(va),
                             static_cast<unsigned long long>(size));
        }
        std::lock_guard lock(g_title_textures_mutex);
        if (ID3D12Resource* other = find()) {
            resource->Release();
            resource = other;
        } else {
            retire_overlapping_textures(t.va, t.size);
            g_title_textures.push_back(t);
        }
    }
    self->real->CreateShaderResourceView(resource, &srv, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
    return true;
}

// Device slot 70: a shader-resource view of a buffer named by address, with no resource object (measured: the retail
// executable's wrapper at RVA 0x4ecc800, called from 0x5bdba67 and five other sites, passes RCX = a buffer
// D3D12_RESOURCE_DESC {BUFFER, width = stride * count}, RDX = a 0x40-byte view description that is a
// D3D12_SHADER_RESOURCE_VIEW_DESC (copied field by field by 0x4ecc890; format R32_TYPELESS, BUFFER, mapping 0x1688 at
// that site) followed at +0x28 by the buffer's GPU address, and R8 = the destination CPU descriptor handle).
// An address inside a slot-133 range is made a view of that range's resource, FirstElement moved by the offset; any
// other address gets a null view (logged), since the layer has no buffer there.
void proxy_buffer_view_at_address(DeviceProxy* self, const D3D12_RESOURCE_DESC* resource_desc,
                                  const std::uint8_t* view, std::uint64_t handle) {
    note_slot(70);
    if (!view || !handle) return;
    D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
    std::memcpy(&srv, view, sizeof(srv));
    std::uint64_t va = 0;
    std::memcpy(&va, view + 0x28, sizeof(va));
    static std::atomic<unsigned> logged{0};
    const bool log = logged.fetch_add(1, std::memory_order_relaxed) < 12;
    if (srv.ViewDimension != D3D12_SRV_DIMENSION_BUFFER && resource_desc && va &&
        texture_view_at_address(self, *resource_desc, srv, va, handle))
        return;
    PlacedRange range{};
    const std::uint32_t element = buffer_view_element_size(srv);
    if (srv.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && va && find_placed_range(va, range) && element &&
        (va - range.base) % element == 0) {
        srv.Buffer.FirstElement += (va - range.base) / element;
        self->real->CreateShaderResourceView(range.resource, &srv, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
        if (log)
            BT_INFO("d3d12_xs", "slot 70 buffer view at 0x%llx (+0x%llx in a slot-133 range), format "
                         "%u, %u elements of %u bytes\n", static_cast<unsigned long long>(va),
                         static_cast<unsigned long long>(va - range.base), static_cast<unsigned>(srv.Format),
                         srv.Buffer.NumElements, element);
        return;
    }
    // A buffer view of memory no placed resource covers (stream pool pages slot 31 maps, upload memory): the console
    // views any GPU VA, so the V# is written from the VA itself, as slot 71's UAVs are
    if (srv.ViewDimension == D3D12_SRV_DIMENSION_BUFFER && va) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.Format = srv.Format;
        uav.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uav.Buffer.FirstElement = srv.Buffer.FirstElement;
        uav.Buffer.NumElements = srv.Buffer.NumElements;
        uav.Buffer.StructureByteStride = srv.Buffer.StructureByteStride;
        uav.Buffer.Flags = (srv.Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) ? D3D12_BUFFER_UAV_FLAG_RAW
                                                                          : D3D12_BUFFER_UAV_FLAG_NONE;
        const bool written = d3d12::write_buffer_uav_at(uav, va, resource_desc ? resource_desc->Width : 0,
                                                        D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
        static std::atomic<std::uint64_t> at_va{0}, refused{0};
        const std::uint64_t n = (written ? at_va : refused).fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n & (n - 1)) == 0)
            BT_INFO("d3d12_xs", "slot 70 buffer views outside the placed resources: %llu written from the VA, %llu "
                    "refused (this one 0x%llx, format %u, %u elements, stride %u -> %s)\n",
                    (unsigned long long)at_va.load(), (unsigned long long)refused.load(), (unsigned long long)va,
                    unsigned(srv.Format), srv.Buffer.NumElements, srv.Buffer.StructureByteStride,
                    written ? "written" : "refused");
        if (written) return;
    }
    // Not a buffer the layer has: a null view of the same kind keeps the slot defined.
    D3D12_SHADER_RESOURCE_VIEW_DESC null_desc = srv;
    null_desc.Buffer.FirstElement = 0;
    if (null_desc.Format == DXGI_FORMAT_UNKNOWN && !null_desc.Buffer.StructureByteStride)
        null_desc.Format = DXGI_FORMAT_R32_UINT;
    self->real->CreateShaderResourceView(nullptr, &null_desc, D3D12_CPU_DESCRIPTOR_HANDLE{SIZE_T(handle)});
    if (log)
        BT_INFO("d3d12_xs", "slot 70 view at 0x%llx (dimension %u, format %u, width %llu): not in a "
                     "slot-133 range, null view written\n", static_cast<unsigned long long>(va),
                     static_cast<unsigned>(srv.ViewDimension), static_cast<unsigned>(srv.Format),
                     resource_desc ? static_cast<unsigned long long>(resource_desc->Width) : 0ull);
}

// Device slot 74: (base VA, page count, out). Measured at the retail executable's RVA 0x1e6c2bb: the title allocates
// 99,776 physical pages (XMemAllocatePhysicalPages attributes 0x380), reserves a large-page range for them
// (XMemVirtualAlloc 0x20402000), maps them (XMemMapPhysicalPages) and passes the range here with the page count and a
// global that nothing else reads; a failure stops the title (int3 at 0x1e6c2c5).
// ASSUMPTION: it registers the mapped range as a pool the GPU may take pages from (as a page pool for tiled
// resources). The pages are already mapped on the host, so the range is recorded and an opaque 8-byte cookie (the
// base address) is written. Unmeasured: what the console writes there and the page size of the count.
struct PagePool {
    std::uint64_t va;
    std::uint64_t pages;
};
std::mutex g_page_pools_mutex;
std::vector<PagePool> g_page_pools;

HRESULT proxy_register_page_pool(DeviceProxy* /*self*/, std::uint64_t va, std::uint64_t pages, std::uint64_t* out) {
    note_slot(74);
    if (!va || !pages) return E_INVALIDARG;
    {
        std::lock_guard lock(g_page_pools_mutex);
        g_page_pools.push_back({va, pages});
    }
    if (out) *out = va;
    {
        std::lock_guard lock(g_gpu_pages_mutex);
        g_gpu_unbound_ranges.push_back({va, va + pages * 0x10000});
        if (g_gpu_pages_listening)  // in case a flush took the pool's mapping before this call
            for (std::uint64_t page = 0; page < pages; ++page) g_gpu_view_events.push_back({va + page * 0x10000, nullptr, 0});
    }
    BT_INFO("d3d12_xs", "slot 74 page pool at 0x%llx, %llu pages, recorded\n",
                 static_cast<unsigned long long>(va), static_cast<unsigned long long>(pages));
    return S_OK;
}

// Device slot 61: the console's CreateSampler (desc, CPU descriptor handle). The retail title builds an 0x54-byte
// description (RVA 0x12b96b0, called through 0x12b9800); the fields below are read from that code, not from a header:
//   +0x04 min, +0x08 mag, +0x0c mip filter (1 = point, 2 = linear), +0x10 a fourth filter word (unused here),
//   +0x14 reduction (0 standard, 1 comparison, 2 minimum, 3 maximum), +0x18/+0x1c/+0x20 address U/V/W (copied bytes),
//   +0x24 MinLOD, +0x28 MaxLOD, +0x30 MipLODBias, +0x34 MaxAnisotropy (5 bits), +0x40 ComparisonFunc (1 = NEVER by
//   default), +0x44 the border colour (float4).
// ASSUMPTION: the filter, reduction and address values use these encodings; anything out of the PC's range is clamped
// (address to WRAP, comparison to NEVER) and logged. Unmeasured against the console.
HRESULT proxy_create_sampler_x(DeviceProxy* self, const std::uint8_t* x, D3D12_CPU_DESCRIPTOR_HANDLE handle) {
    note_slot(61);
    if (!x || !handle.ptr) return E_INVALIDARG;
    auto u32 = [&](std::size_t o) { std::uint32_t v; std::memcpy(&v, x + o, 4); return v; };
    auto f32 = [&](std::size_t o) { float v; std::memcpy(&v, x + o, 4); return v; };
    auto filter_type = [](std::uint32_t v) { return v >= 2 ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT; };
    auto address = [](std::uint32_t v) {
        return v >= 1 && v <= 5 ? static_cast<D3D12_TEXTURE_ADDRESS_MODE>(v) : D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    };
    const std::uint32_t reduction_word = u32(0x14);
    const auto reduction = static_cast<D3D12_FILTER_REDUCTION_TYPE>(reduction_word <= 3 ? reduction_word : 0);
    D3D12_SAMPLER_DESC desc{};
    desc.MaxAnisotropy = std::clamp<UINT>(u32(0x34), 1, 16);
    desc.Filter = desc.MaxAnisotropy > 1
                      ? D3D12_ENCODE_ANISOTROPIC_FILTER(reduction)
                      : D3D12_ENCODE_BASIC_FILTER(filter_type(u32(0x04)), filter_type(u32(0x08)),
                                                  filter_type(u32(0x0c)), reduction);
    desc.AddressU = address(u32(0x18));
    desc.AddressV = address(u32(0x1c));
    desc.AddressW = address(u32(0x20));
    desc.MipLODBias = std::isfinite(f32(0x30)) ? std::clamp(f32(0x30), -16.0f, 15.99f) : 0.0f;
    const std::uint32_t cmp = u32(0x40);
    desc.ComparisonFunc = cmp >= 1 && cmp <= 8 ? static_cast<D3D12_COMPARISON_FUNC>(cmp) : D3D12_COMPARISON_FUNC_NEVER;
    for (int i = 0; i < 4; ++i) desc.BorderColor[i] = f32(0x44 + 4 * i);
    desc.MinLOD = std::isfinite(f32(0x24)) ? f32(0x24) : 0.0f;
    desc.MaxLOD = std::isnan(f32(0x28)) ? D3D12_FLOAT32_MAX : f32(0x28);
    if (desc.MaxLOD < desc.MinLOD) desc.MaxLOD = desc.MinLOD;
    self->real->CreateSampler(&desc, handle);
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 12)
        BT_INFO("d3d12_xs", "slot 61 sampler: filters %u/%u/%u/%u reduction %u address %u/%u/%u lod %g..%g "
                     "bias %g aniso %u cmp %u -> filter 0x%x\n",
                     u32(0x04), u32(0x08), u32(0x0c), u32(0x10), reduction_word, u32(0x18), u32(0x1c), u32(0x20),
                     f32(0x24), f32(0x28), f32(0x30), u32(0x34), cmp, static_cast<unsigned>(desc.Filter));
    return S_OK;
}

// Device slot 41: CreateCommandSignature (desc, root signature, riid, out), as on the PC. The retail renderer's init
// (RVA 0x2479430) makes five: DRAW (stride 16), DRAW_INDEXED (20), an argument of type 0x69 (stride 12), DISPATCH
// (12) and DISPATCH_MESH (12), and stops at the first failure. Type 0x69 is not a PC type.
// ASSUMPTION: type 0x69 is a console dispatch whose 12 argument bytes are a D3D12_DISPATCH_ARGUMENTS (its stride is
// exactly that); it is created as DISPATCH. Not measured against a command list that executes it.
constexpr UINT kXboxIndirectDispatch69 = 0x69;

HRESULT proxy_create_command_signature(DeviceProxy* self, const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                       ID3D12RootSignature* root, const IID* riid, void** out) {
    note_slot(41);
    if (!desc || !riid) return E_INVALIDARG;
    std::vector<D3D12_INDIRECT_ARGUMENT_DESC> args;
    if (desc->pArgumentDescs && desc->NumArgumentDescs <= 64)
        args.assign(desc->pArgumentDescs, desc->pArgumentDescs + desc->NumArgumentDescs);
    std::string types;
    for (auto& arg : args) {
        if (!types.empty()) types += ",";
        types += std::to_string(static_cast<unsigned>(arg.Type));
        if (static_cast<UINT>(arg.Type) == kXboxIndirectDispatch69) arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    }
    D3D12_COMMAND_SIGNATURE_DESC pc = *desc;
    pc.pArgumentDescs = args.empty() ? desc->pArgumentDescs : args.data();
    const HRESULT hr = self->real->CreateCommandSignature(&pc, root, *riid, out);
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 16 || FAILED(hr))
        BT_INFO("d3d12_xs", "slot 41 CreateCommandSignature: stride %u types [%s] -> 0x%08lx %p\n",
                     desc->ByteStride, types.c_str(), static_cast<unsigned long>(hr), out ? *out : nullptr);
    return hr;
}

// Device slot 127: CreateCommittedResource3 with the console's argument order (measured: the retail executable's
// RVA 0x193e1b4: RDX = D3D12_HEAP_PROPERTIES {DEFAULT, 0, 0, 1, 1}, R8 = heap flags 8, R9 = the resource description,
// then on the stack the initial barrier layout (0 or 0x1c), a D3D12_CLEAR_VALUE, null, 0, null, IID_ID3D12Resource and
// the out pointer: ten arguments, as ID3D12Device10::CreateCommittedResource3). The description is the console's
// 56-byte one (as slot 76's), copied into a D3D12_RESOURCE_DESC1 with no sampler-feedback region and the layout word
// made ROW_MAJOR for buffers and UNKNOWN otherwise; Xbox resource flag bits above the PC ones are dropped.
std::atomic<PlacedAtVaHandler> g_placed_at_va{nullptr};
std::atomic<TitleVaHandler> g_title_va{nullptr};

HRESULT proxy_create_committed_resource3(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap,
                                         std::uint32_t heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                                         std::uint32_t layout, const D3D12_CLEAR_VALUE* clear, std::uint64_t session,
                                         std::uint32_t castable_count, const DXGI_FORMAT* castable, const IID* riid,
                                         void** out) {
    note_slot(127);
    if (!out || !xbox_desc || !riid || !heap) return E_POINTER;
    *out = nullptr;
    D3D12_RESOURCE_DESC1 desc{};
    std::memcpy(&desc, xbox_desc, sizeof(D3D12_RESOURCE_DESC));
    const auto xbox_layout = static_cast<std::uint32_t>(desc.Layout);
    desc.Layout = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                                                     : D3D12_TEXTURE_LAYOUT_UNKNOWN;
    const auto xbox_flags = static_cast<std::uint32_t>(desc.Flags);
    desc.Flags = pc_resource_flags(xbox_flags);
    // A texture's memory on the console is the block the title's XMemAlloc hook hands out (below), and the title uses
    // that address: GetGPUVirtualAddress is a CPU pointer to it there. One the GPU only reads is made at the block the
    // way device slot 133 makes a texture at a title address (filled from the block's bytes whenever the title writes
    // them); one the GPU writes is made as before and only reports the block as its address.
    constexpr std::uint32_t kGpuWritten = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    const bool texture = desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER;
    const auto title_alloc = g_title_xmem_alloc.load(std::memory_order_acquire);
    const auto account = [&]() -> void* {
        if (!title_alloc) return nullptr;
        D3D12_RESOURCE_DESC pc{};
        std::memcpy(&pc, &desc, sizeof(pc));
        UINT64 size = console_render_target_size(pc);
        // DEBUG, uncommitted: BOOTYTRAP_ACCOUNT_DOUBLE=1 takes twice the PC size and 64 KiB more (render targets keep
        // their console size: the title's budget check counts them), to test whether the title writes a texture's
        // console layout past a block sized by the PC (the heap assert at game+0x187fb).
        static const bool doubled = std::getenv("BOOTYTRAP_ACCOUNT_DOUBLE") != nullptr;
        if (!size) {
            size = self->real->GetResourceAllocationInfo(0, 1, &pc).SizeInBytes;
            if (doubled && size != ~0ull) size = size * 2 + 0x10000;
        }
        if (size == ~0ull) return nullptr;
        size = (size + 0xffff) & ~UINT64{0xffff};
        void* const block = title_alloc(static_cast<std::size_t>(size), (std::uint64_t{0x80} << 16) | 0x8000);
        static std::atomic<unsigned> shown{0};
        if (shown.fetch_add(1, std::memory_order_relaxed) < 8)
            BT_DEBUG("d3d12_xs", "slot 127 accounted %llu bytes through the title's XMemAlloc "
                         "hook -> %p\n", static_cast<unsigned long long>(size), block);
        return block;
    };
    const PlacedAtVaHandler placed = g_placed_at_va.load(std::memory_order_acquire);
    if (texture && placed && title_alloc && !(static_cast<std::uint32_t>(desc.Flags) & kGpuWritten)) {
        if (void* const block = account()) {
            D3D12_RESOURCE_DESC pc{};
            std::memcpy(&pc, &desc, sizeof(pc));
            const HRESULT at = placed(self->real, block, pc, *riid, out);
            if (SUCCEEDED(at) && *out) {
                track_title_texture(reinterpret_cast<std::uint64_t>(block), pc, static_cast<ID3D12Resource*>(*out));
                return at;
            }
        }
    }
    ID3D12Device10* device10 = nullptr;
    if (FAILED(self->real->QueryInterface(IID_PPV_ARGS(&device10))) || !device10) return E_NOTIMPL;
    HRESULT hr = device10->CreateCommittedResource3(heap, static_cast<D3D12_HEAP_FLAGS>(heap_flags), &desc,
                                                    static_cast<D3D12_BARRIER_LAYOUT>(layout), clear,
                                                    reinterpret_cast<ID3D12ProtectedResourceSession*>(session),
                                                    castable_count, castable, *riid, out);
    if (FAILED(hr) && layout != 0) {
        // A layout the PC refuses for this resource: start it in COMMON rather than stop the title.
        hr = device10->CreateCommittedResource3(heap, static_cast<D3D12_HEAP_FLAGS>(heap_flags), &desc,
                                                D3D12_BARRIER_LAYOUT_COMMON, clear,
                                                reinterpret_cast<ID3D12ProtectedResourceSession*>(session),
                                                castable_count, castable, *riid, out);
    }
    // On the console the runtime takes a committed resource's memory from XMemAlloc with allocator id 0x80 and the
    // memory bits 0x8000 (bits 14..15), and the retail title hooks that to sub-allocate its first full-screen targets
    // from a fixed budget, asserting when more than 2 MiB is left (hook at RVA 0x56a2a60, registered at 0x247ad64, check
    // at 0x247af25). The layer's resource has its own memory, so the hook is called for the accounting only, with the
    // console's size (d3d12_xs_alloc_size.h; the PC size when that rule does not apply), and the block is not used.
    // ASSUMPTION: attribute bits other than the id and 0x8000 are unknown and passed as 0.
    if (SUCCEEDED(hr)) {
        void* const block = account();
        if (block && texture && *out) {
            if (const TitleVaHandler set_va = g_title_va.load(std::memory_order_acquire))
                set_va(static_cast<ID3D12Resource*>(*out), reinterpret_cast<std::uint64_t>(block));
            register_gpu_texture(reinterpret_cast<std::uint64_t>(block), static_cast<ID3D12Resource*>(*out));
        }
    }
    device10->Release();
    static std::atomic<unsigned> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8 || FAILED(hr)) {
        BT_DEBUG("d3d12_xs", "slot 127 CreateCommittedResource3: heap %d flags 0x%x dimension %d %llux%ux%u "
                     "format %u mips %u xbox layout 0x%x xbox flags 0x%x barrier layout 0x%x -> 0x%08lx\n",
                     static_cast<int>(heap->Type), heap_flags, static_cast<int>(desc.Dimension),
                     static_cast<unsigned long long>(desc.Width), desc.Height, static_cast<unsigned>(desc.DepthOrArraySize),
                     static_cast<unsigned>(desc.Format), static_cast<unsigned>(desc.MipLevels), xbox_layout, xbox_flags,
                     layout, static_cast<unsigned long>(hr));
    }
    return hr;
}

void** get_vtable();

// Device methods that return a struct larger than 8 bytes (slot 25 GetResourceAllocationInfo, 16 bytes; slot 26
// GetCustomHeapProperties, 20 bytes). The PC/MSVC member-function ABI passes `this` in RCX and the hidden return
// pointer in RDX. The Xbox headers declare the methods as free functions with an explicit `This`, so the title passes
// the return pointer in RCX and `this` in RDX, then the method's arguments from R8 (measured: the retail executable's
// slot 26 calls at RVAs 0x247870d and 0x2478731 load RCX = a stack buffer, RDX = the device, R8 = 1 (node mask),
// R9 = 1 or 2 (heap type), the heap-handle thunk's RAX return is the same ABI for 8-byte structs). Which register
// holds the proxy tells the two apart: its first word is the proxy vtable. Returns the device and the return pointer
// and shifts the method's arguments into `args` (PC order), or null when neither register is a device proxy.
DeviceProxy* struct_return_call(DeviceProxy* rcx, std::uint64_t rdx, const std::uint64_t (&words)[4], void** ret,
                                std::uint64_t (&args)[3], bool& xbox_order) {
    void** const vtable = get_vtable();
    if (rcx && *reinterpret_cast<void***>(rcx) == vtable) {  // PC order: this, ret, a2, a3, a4
        *ret = reinterpret_cast<void*>(rdx);
        args[0] = words[0];
        args[1] = words[1];
        args[2] = words[2];
        xbox_order = false;
        return rcx;
    }
    auto* const device = reinterpret_cast<DeviceProxy*>(rdx);
    if (device && *reinterpret_cast<void***>(device) == vtable) {  // Xbox order: ret, this, a2, a3, a4
        *ret = rcx;
        args[0] = words[0];
        args[1] = words[1];
        args[2] = words[2];
        xbox_order = true;
        return device;
    }
    return nullptr;
}

void note_struct_return_order(unsigned slot, bool xbox_order) {
    static std::atomic<bool> logged[2][2];
    const unsigned which = slot == 25 ? 0 : 1;
    if (!logged[which][xbox_order ? 1 : 0].exchange(true, std::memory_order_relaxed)) {
        BT_INFO("d3d12_xs", "device slot %u called in %s struct-return order\n", slot,
                     xbox_order ? "the Xbox (RCX = return, RDX = this)" : "the PC (RCX = this, RDX = return)");
    }
}

// Device slot 133 is the console's CreatePlacedResourceX: (va, desc, state, clear, riid, out), measured on the retail
// executable (docs/retail_boot_chain.md, section 3.4). `va` is the start of a physical-page range the title has just
// mapped, `desc` a 56-byte description with Xbox bits above the PC resource flags and an Xbox layout word, and
// `state` is 0xFFFFFFFF, which is no PC state. The resource is a buffer on those pages, made by the handler the
// device behind the proxy registered (set_placed_at_va_handler), with the PC flags kept and the layout made
// ROW_MAJOR, as slot 76 does.

HRESULT proxy_create_placed_resource_x(DeviceProxy* self, void* va, const D3D12_RESOURCE_DESC* xbox_desc,
                                       std::uint32_t state, const IID* riid, void** out) {
    note_slot(133);
    if (out) *out = nullptr;
    // Without a handler (a PC device behind the proxy, or none registered) the slot refuses like any slot past the
    // PC vtable, whatever its arguments.
    const PlacedAtVaHandler handler = g_placed_at_va.load(std::memory_order_acquire);
    if (!handler) return E_NOTIMPL;
    if (!out || !xbox_desc || !riid) return E_POINTER;
    D3D12_RESOURCE_DESC pc_desc = *xbox_desc;
    const auto xbox_flags = static_cast<std::uint32_t>(pc_desc.Flags);
    pc_desc.Flags = pc_resource_flags(xbox_flags);
    if (pc_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) pc_desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        BT_INFO("d3d12_xs", "slot 133 CreatePlacedResourceX: va=%p dimension=%d width=%llu xbox flags=0x%x "
                     "state=0x%x -> a buffer on the title's pages\n",
                     va, static_cast<int>(pc_desc.Dimension), static_cast<unsigned long long>(pc_desc.Width),
                     xbox_flags, state);
    }
    if (pc_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
        SUCCEEDED(create_sparse_title_texture(self->real, pc_desc, reinterpret_cast<std::uint64_t>(va), *riid, out)) && *out) {
        track_title_texture(reinterpret_cast<std::uint64_t>(va), pc_desc, static_cast<ID3D12Resource*>(*out));
        return S_OK;
    }
    const HRESULT hr = handler(self->real, va, pc_desc, *riid, out);
    if (FAILED(hr)) {
        static std::atomic<unsigned> failed{0};
        if (failed.fetch_add(1, std::memory_order_relaxed) < 8)
            BT_WARN("d3d12_xs", "slot 133 failed 0x%08lx: va=%p dimension %d %llux%ux%u mips %u format %u "
                         "samples %u xbox layout 0x%x xbox flags 0x%x\n",
                         static_cast<unsigned long>(hr), va, static_cast<int>(pc_desc.Dimension),
                         static_cast<unsigned long long>(pc_desc.Width), pc_desc.Height,
                         static_cast<unsigned>(pc_desc.DepthOrArraySize), static_cast<unsigned>(pc_desc.MipLevels),
                         static_cast<unsigned>(pc_desc.Format), pc_desc.SampleDesc.Count,
                         static_cast<unsigned>(xbox_desc->Layout), xbox_flags);
    }
    // A texture the GPU only reads is filled from the title's bytes now and whenever they change (TitleTexture):
    // movie frames, streamed textures and glyph atlases the title writes itself.
    constexpr std::uint32_t kGpuWritten = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                          D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    if (SUCCEEDED(hr) && *out && pc_desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER) {
        if (static_cast<std::uint32_t>(pc_desc.Flags) & kGpuWritten)
            register_gpu_texture(reinterpret_cast<std::uint64_t>(va), static_cast<ID3D12Resource*>(*out));
        else
            track_title_texture(reinterpret_cast<std::uint64_t>(va), pc_desc, static_cast<ID3D12Resource*>(*out));
    }
    // Slot 70 makes buffer views from addresses in this range (proxy_buffer_view_at_address).
    if (SUCCEEDED(hr) && *out && pc_desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        auto* const resource = static_cast<ID3D12Resource*>(*out);  // riid is IID_ID3D12Resource
        resource->AddRef();
        std::lock_guard lock(g_placed_ranges_mutex);
        g_placed_ranges.push_back({reinterpret_cast<std::uint64_t>(va), pc_desc.Width, resource});
    }
    return hr;
}

template <unsigned Slot>
std::uint64_t WINAPI proxy_slot(DeviceProxy* self, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                                std::uint64_t a4, std::uint64_t a5, std::uint64_t a6, std::uint64_t a7,
                                std::uint64_t a8, std::uint64_t a9, std::uint64_t a10, std::uint64_t a11,
                                std::uint64_t a12, std::uint64_t a13, std::uint64_t a14) {
    if constexpr (Slot == 0) {
        return hr_to_u64(proxy_query_interface(self, reinterpret_cast<const IID*>(a1),
                                               reinterpret_cast<void**>(a2)));
    } else if constexpr (Slot == 1) {
        return proxy_add_ref(self);
    } else if constexpr (Slot == 2) {
        return proxy_release(self);
    } else if constexpr (Slot == 8) {
        return hr_to_u64(proxy_create_command_queue(self, reinterpret_cast<const D3D12_COMMAND_QUEUE_DESC*>(a1),
                                                    reinterpret_cast<const IID*>(a2), reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 48) {
        // On the PC slot 48 is ID3D12Device3::OpenExistingHeapFromAddress(address, riid, out). The retail executable
        // calls it right after slot 8 with the same shape as slot 8 (RVA 0x2478813): RDX points at a 16-byte
        // D3D12_COMMAND_QUEUE_DESC {Type 2 (compute), Priority 0, Flags 1 (DISABLE_GPU_TIMEOUT), NodeMask 0},
        // R8 at IID_ID3D12CommandQueue and R9 at the output, and breaks unless the result is a success. So on the
        // console's device this slot creates a command queue too. ASSUMPTION: it is CreateCommandQueue with the same
        // description (the console vtable differs from the PC one here, as at slots 62 and 76). Any other IID still
        // goes to the PC method.
        const auto* const riid = reinterpret_cast<const IID*>(a2);
        if (riid && *riid == __uuidof(ID3D12CommandQueue) && a1 != 0) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                const auto* desc = reinterpret_cast<const D3D12_COMMAND_QUEUE_DESC*>(a1);
                BT_INFO("d3d12_xs", "device slot 48 with IID_ID3D12CommandQueue: creating a queue "
                             "(type %d, priority %d, flags 0x%x, node mask 0x%x)\n",
                             static_cast<int>(desc->Type), desc->Priority, static_cast<unsigned>(desc->Flags),
                             desc->NodeMask);
            }
            return hr_to_u64(proxy_create_command_queue(self, reinterpret_cast<const D3D12_COMMAND_QUEUE_DESC*>(a1),
                                                        riid, reinterpret_cast<void**>(a3)));
        }
        note_slot(Slot);
        if (Slot >= self->slot_count) return hr_to_u64(refuse_beyond_device(Slot, self->slot_count));
        using ForwardFn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t);
        return reinterpret_cast<ForwardFn>(self->real_vtable[Slot])(self->real, a1, a2, a3, a4, a5);
    } else if constexpr (Slot == 78) {
        note_slot(Slot);
        return hr_to_u64(xs_set_frame_interval(a1, static_cast<std::uint32_t>(a2), static_cast<std::uint32_t>(a3),
                                               static_cast<std::uint32_t>(a4)));
    } else if constexpr (Slot == 79) {
        note_slot(Slot);
        return hr_to_u64(xs_schedule_frame_event(static_cast<std::uint32_t>(a1), static_cast<std::uint32_t>(a2), a3,
                                                 static_cast<std::uint32_t>(a4)));
    } else if constexpr (Slot == 73) {
        // The console command list (see list_probe): RDX desc, R8 allocator, R9 0, then riid and out on the stack.
        const auto* const riid = reinterpret_cast<const IID*>(a4);
        // The executable asks for two interfaces here: the console list IID and IID_ID3D12GraphicsCommandList
        // (RVA 0x17f6d3b). On the console both are the console-ordered list, so both get a probe.
        if (list_probe::mode() != list_probe::Mode::off && riid &&
            (*riid == list_probe::kConsoleListIid || *riid == __uuidof(ID3D12GraphicsCommandList))) {
            note_slot(73);
            return hr_to_u64(list_probe::create(reinterpret_cast<const std::uint32_t*>(a1), *riid,
                                                reinterpret_cast<void**>(a5), self->real,
                                                reinterpret_cast<void*>(a2)));
        }
        {
            char where[48];
            list_probe::format_caller(_ReturnAddress(), where, sizeof(where));
            BT_INFO("list-probe", "device slot 73 not a console list, from %s, args 0x%llx 0x%llx "
                         "0x%llx 0x%llx 0x%llx 0x%llx: forwarded\n", where,
                         static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2),
                         static_cast<unsigned long long>(a3), static_cast<unsigned long long>(a4),
                         static_cast<unsigned long long>(a5), static_cast<unsigned long long>(a6));
            if (riid && !IsBadReadPtr(riid, sizeof(IID))) {
                BT_INFO("list-probe", "  a4 as IID {%08lx-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x}\n",
                             riid->Data1, riid->Data2, riid->Data3, riid->Data4[0], riid->Data4[1], riid->Data4[2],
                             riid->Data4[3], riid->Data4[4], riid->Data4[5], riid->Data4[6], riid->Data4[7]);
            }
        }
        note_slot(Slot);
        if (Slot >= self->slot_count) return hr_to_u64(refuse_beyond_device(Slot, self->slot_count));
        using ForwardFn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t);
        return reinterpret_cast<ForwardFn>(self->real_vtable[Slot])(self->real, a1, a2, a3, a4, a5, a6);
    } else if constexpr (Slot == 9) {
        return hr_to_u64(proxy_create_command_allocator(self, a1, reinterpret_cast<const IID*>(a2),
                                                        reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 36) {
        return hr_to_u64(proxy_create_fence(self, a1, a2, reinterpret_cast<const IID*>(a3),
                                            reinterpret_cast<void**>(a4)));
    } else if constexpr (Slot == 32) {
        return hr_to_u64(proxy_open_shared_handle(self, a1, reinterpret_cast<const IID*>(a2),
                                                  reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 26) {
        note_slot(26);
        void* ret = nullptr;
        std::uint64_t args[3] = {};
        bool xbox_order = false;
        DeviceProxy* const device = struct_return_call(self, a1, {a2, a3, a4, a5}, &ret, args, xbox_order);
        if (!device || !ret) return 0;
        note_struct_return_order(26, xbox_order);
        *static_cast<D3D12_HEAP_PROPERTIES*>(ret) = device->real->GetCustomHeapProperties(
            static_cast<UINT>(args[0]), static_cast<D3D12_HEAP_TYPE>(static_cast<std::uint32_t>(args[1])));
        return reinterpret_cast<std::uint64_t>(ret);
    } else if constexpr (Slot == 25) {
        // GetResourceAllocationInfo(visibleMask, numResourceDescs, pResourceDescs). The descriptions are Xbox ones:
        // their layout word is not a PC value (see slot 76), so each is copied with the PC layout slot 76 uses.
        // ASSUMPTION: the array stride is sizeof(D3D12_RESOURCE_DESC) (56); only the 56-byte prefix is measured.
        note_slot(25);
        void* ret = nullptr;
        std::uint64_t args[3] = {};
        bool xbox_order = false;
        DeviceProxy* const device = struct_return_call(self, a1, {a2, a3, a4, a5}, &ret, args, xbox_order);
        if (!device || !ret) return 0;
        note_struct_return_order(25, xbox_order);
        const auto count = static_cast<UINT>(args[1]);
        const auto* const xbox_descs = reinterpret_cast<const D3D12_RESOURCE_DESC*>(args[2]);
        auto* const info = static_cast<D3D12_RESOURCE_ALLOCATION_INFO*>(ret);
        if (count == 0 || !xbox_descs) {
            *info = {0, 0};
            return reinterpret_cast<std::uint64_t>(ret);
        }
        std::unique_ptr<D3D12_RESOURCE_DESC[]> pc_descs(new (std::nothrow) D3D12_RESOURCE_DESC[count]);
        if (!pc_descs) {
            *info = {~0ull, 0};
            return reinterpret_cast<std::uint64_t>(ret);
        }
        for (UINT i = 0; i < count; ++i) {
            pc_descs[i] = xbox_descs[i];
            pc_descs[i].Layout = pc_descs[i].Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                                     ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                     : D3D12_TEXTURE_LAYOUT_UNKNOWN;
            // Console flag bits above the PC's (0x100000, 0x200000, ... as slot 127 sees) are not PC flags.
            pc_descs[i].Flags =
                pc_resource_flags(static_cast<std::uint32_t>(pc_descs[i].Flags));
        }
        *info = device->real->GetResourceAllocationInfo(static_cast<UINT>(args[0]), count, pc_descs.get());
        if (info->SizeInBytes == ~0ull) {
            // A console texture format the PC device cannot make a UAV of (B5G5R5A1 on NVIDIA): ask without UAV, as
            // the layer cannot make such a texture with storage usage either.
            bool any = false;
            for (UINT i = 0; i < count; ++i)
                if (pc_descs[i].Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
                    (pc_descs[i].Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
                    pc_descs[i].Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                    any = true;
                }
            if (any) *info = device->real->GetResourceAllocationInfo(static_cast<UINT>(args[0]), count, pc_descs.get());
        }
        // One texture with a console layout (word 0, which the streamer's 4 KiB textures carry, or 0x100 | mode): the
        // console's size. The streamer reads such a texture whole, this many bytes (FUN_140343e80 via
        // TexStream_RegisterTexture path B), from a chunk the archive compressed whole. sp32/sp33: the PC's linear
        // size read one page of a four-page chunk (game+0x4ffd879).
        // Only plain textures: render targets, depth and UAV textures are the layer's own, made at the PC size
        // (sp34: 3840x2160 targets got a smaller console size than the PC image needs).
        constexpr auto kTargetFlags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL |
                                      D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (count == 1 && xbox_descs[0].Dimension != D3D12_RESOURCE_DIMENSION_BUFFER &&
            !(pc_descs[0].Flags & kTargetFlags)) {
            const auto word = static_cast<std::uint32_t>(xbox_descs[0].Layout);
            const std::uint32_t mode = word == 0 ? 5 : (word & ~0xFFu) == 0x100 ? word & 0xFF : 0;
            D3D12_RESOURCE_DESC desc = xbox_descs[0];
            desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            if (const std::uint64_t size = mode ? rt::xg::tiled_size(desc, mode) : 0) {
                const std::uint64_t alignment = mode == 5 ? 4096 : 65536;
                static std::atomic<unsigned> said{0};
                if (said.fetch_add(1, std::memory_order_relaxed) < 16)
                    BT_INFO("d3d12_xs", "slot 25: %llux%ux%u format %u mips %u layout 0x%x: 0x%llx console, 0x%llx PC\n",
                            (unsigned long long)desc.Width, desc.Height, unsigned(desc.DepthOrArraySize),
                            unsigned(desc.Format), unsigned(desc.MipLevels), word, (unsigned long long)size,
                            (unsigned long long)info->SizeInBytes);
                *info = {size, alignment};
            }
        }
        if (info->SizeInBytes == ~0ull) {
            static std::atomic<unsigned> refused{0};
            if (refused.fetch_add(1, std::memory_order_relaxed) < 8)
                BT_INFO("d3d12_xs", "slot 25 refused: dimension %d %llux%ux%u mips %u format %u samples %u "
                                     "xbox layout 0x%x xbox flags 0x%x\n",
                             static_cast<int>(xbox_descs[0].Dimension),
                             static_cast<unsigned long long>(xbox_descs[0].Width), xbox_descs[0].Height,
                             static_cast<unsigned>(xbox_descs[0].DepthOrArraySize),
                             static_cast<unsigned>(xbox_descs[0].MipLevels),
                             static_cast<unsigned>(xbox_descs[0].Format), xbox_descs[0].SampleDesc.Count,
                             static_cast<unsigned>(xbox_descs[0].Layout),
                             static_cast<unsigned>(xbox_descs[0].Flags));
        }
        return reinterpret_cast<std::uint64_t>(ret);
    } else if constexpr (Slot == 108) {
        // ID3D12Device8::GetResourceAllocationInfo2(visibleMask, numResourceDescs, pResourceDescs,
        // pResourceAllocationInfo1), a struct return in the Xbox order (measured at the retail executable's RVA
        // 0xabfda9/0xabfe07: RCX = a 16-byte return, RDX = the device, R8 = 1, R9 = 1, then the descriptions and a
        // D3D12_RESOURCE_ALLOCATION_INFO1 out). The title first asks with Alignment 0x1000 and asks again with 0 when
        // the answer is not 4 KiB aligned. The descriptions are D3D12_RESOURCE_DESC1, 72 bytes each (the 0x38-byte
        // description, then a sampler-feedback mip region), as VIctory's device method 0x360 has them: read at that
        // stride, a second description was garbage and the size came back invalid (the title's int3 at RVA 0xabfe1b).
        // Each description's first 0x38 bytes are converted as slot 25 does.
        note_slot(108);
        void* ret = nullptr;
        std::uint64_t args[3] = {};
        bool xbox_order = false;
        DeviceProxy* const device = struct_return_call(self, a1, {a2, a3, a4, a5}, &ret, args, xbox_order);
        if (!device || !ret) return 0;
        auto* const each = reinterpret_cast<D3D12_RESOURCE_ALLOCATION_INFO1*>(a5);
        const auto count = static_cast<UINT>(args[1]);
        const auto* const xbox_descs = reinterpret_cast<const D3D12_RESOURCE_DESC*>(args[2]);
        auto* const info = static_cast<D3D12_RESOURCE_ALLOCATION_INFO*>(ret);
        if (count == 0 || !xbox_descs || count > 4096) {
            *info = {0, 0};
            return reinterpret_cast<std::uint64_t>(ret);
        }
        constexpr std::size_t kDesc1Size = 72;  // sizeof(D3D12_RESOURCE_DESC1)
        std::vector<D3D12_RESOURCE_DESC> pc_descs(count);
        for (UINT i = 0; i < count; ++i)
            std::memcpy(&pc_descs[i], reinterpret_cast<const std::uint8_t*>(xbox_descs) + kDesc1Size * i,
                        sizeof(D3D12_RESOURCE_DESC));
        for (auto& d : pc_descs) {
            d.Layout = d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? D3D12_TEXTURE_LAYOUT_ROW_MAJOR
                                                                      : D3D12_TEXTURE_LAYOUT_UNKNOWN;
            d.Flags = pc_resource_flags(static_cast<std::uint32_t>(d.Flags));
        }
        ID3D12Device4* device4 = nullptr;
        if (FAILED(device->real->QueryInterface(IID_PPV_ARGS(&device4))) || !device4) {
            *info = device->real->GetResourceAllocationInfo(static_cast<UINT>(args[0]), count, pc_descs.data());
        } else {
            *info = device4->GetResourceAllocationInfo1(static_cast<UINT>(args[0]), count, pc_descs.data(), each);
            if (info->SizeInBytes == ~0ull) {
                // As slot 25: a console texture format the device cannot make a UAV of is asked for again without UAV.
                bool any = false;
                for (auto& d : pc_descs)
                    if (d.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER && (d.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
                        d.Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                        any = true;
                    }
                if (any) *info = device4->GetResourceAllocationInfo1(static_cast<UINT>(args[0]), count, pc_descs.data(), each);
            }
            device4->Release();
        }
        if (info->SizeInBytes == ~0ull) {
            static std::atomic<unsigned> refused{0};
            if (refused.fetch_add(1, std::memory_order_relaxed) < 8)
                BT_INFO("d3d12_xs", "slot 108 refused: dimension %d %llux%ux%u mips %u format %u samples %u "
                                     "flags 0x%x\n",
                             static_cast<int>(xbox_descs[0].Dimension), static_cast<unsigned long long>(xbox_descs[0].Width),
                             xbox_descs[0].Height, static_cast<unsigned>(xbox_descs[0].DepthOrArraySize),
                             static_cast<unsigned>(xbox_descs[0].MipLevels), static_cast<unsigned>(xbox_descs[0].Format),
                             xbox_descs[0].SampleDesc.Count, static_cast<unsigned>(xbox_descs[0].Flags));
        }
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 4)
            BT_INFO("d3d12_xs", "slot 108 GetResourceAllocationInfo1 (%s order): %u desc(s), first "
                                 "dimension %d width %llu alignment 0x%llx -> %llu bytes, alignment 0x%llx\n",
                         xbox_order ? "Xbox" : "PC", count, static_cast<int>(xbox_descs[0].Dimension),
                         static_cast<unsigned long long>(xbox_descs[0].Width),
                         static_cast<unsigned long long>(xbox_descs[0].Alignment),
                         static_cast<unsigned long long>(info->SizeInBytes),
                         static_cast<unsigned long long>(info->Alignment));
        return reinterpret_cast<std::uint64_t>(ret);
    } else if constexpr (Slot == 31 || Slot == 34 || Slot == 35) {
        return hr_to_u64(proxy_unwrapping_call<Slot>(self, a1, a2, a3, a4, a5));
    } else if constexpr (Slot == 84 || Slot == 85 || Slot == 89) {
        // SetEventOnMultipleFenceCompletion, SetResidencyPriority, EnqueueMakeResident: the PC's slots 45, 46 and 50
        // (the console's Device1+ methods come after its own 44-82)
        return hr_to_u64(proxy_unwrapping_call<Slot == 84 ? 45u : Slot == 85 ? 46u : 50u>(self, a1, a2, a3, a4, a5));
    } else if constexpr (Slot == 81) {
        note_slot(Slot);
        return hr_to_u64(xs_get_frame_statistics(a1, std::uint32_t(a2), reinterpret_cast<UINT*>(a3),
                                                 reinterpret_cast<std::uint8_t*>(a4)));
    } else if constexpr (Slot == 14) {
        return hr_to_u64(proxy_create_descriptor_heap(
            self, reinterpret_cast<const D3D12_DESCRIPTOR_HEAP_DESC*>(a1),
            reinterpret_cast<const IID*>(a2), reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 62) {
        return hr_to_u64(proxy_create_compute_pipeline_state(
            self, reinterpret_cast<const D3D12_COMPUTE_PIPELINE_STATE_DESC*>(a1), a2, a3,
            reinterpret_cast<const IID*>(a4), reinterpret_cast<void**>(a5)));
    } else if constexpr (Slot == 67) {
        return hr_to_u64(proxy_create_compute_pipeline_from_native_code(
            self, reinterpret_cast<const void*>(a1), reinterpret_cast<const IID*>(a2),
            reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 74) {
        return hr_to_u64(proxy_register_page_pool(self, a1, static_cast<std::uint32_t>(a2),
                                                  reinterpret_cast<std::uint64_t*>(a3)));
    } else if constexpr (Slot == 61) {
        proxy_create_sampler_x(self, reinterpret_cast<const std::uint8_t*>(a1), D3D12_CPU_DESCRIPTOR_HANDLE{a2});
        return 0;
    } else if constexpr (Slot == 41) {
        return hr_to_u64(proxy_create_command_signature(self, reinterpret_cast<const D3D12_COMMAND_SIGNATURE_DESC*>(a1),
                                                        reinterpret_cast<ID3D12RootSignature*>(a2),
                                                        reinterpret_cast<const IID*>(a3), reinterpret_cast<void**>(a4)));
    } else if constexpr (Slot == 127) {
        return hr_to_u64(proxy_create_committed_resource3(
            self, reinterpret_cast<const D3D12_HEAP_PROPERTIES*>(a1), static_cast<std::uint32_t>(a2),
            reinterpret_cast<const D3D12_RESOURCE_DESC*>(a3), static_cast<std::uint32_t>(a4),
            reinterpret_cast<const D3D12_CLEAR_VALUE*>(a5), a6, static_cast<std::uint32_t>(a7),
            reinterpret_cast<const DXGI_FORMAT*>(a8), reinterpret_cast<const IID*>(a9), reinterpret_cast<void**>(a10)));
    } else if constexpr (Slot == 55) {
        return hr_to_u64(proxy_create_derived_pipeline(self, reinterpret_cast<void*>(a1), static_cast<std::uint32_t>(a2),
                                                       reinterpret_cast<const std::uint8_t*>(a3),
                                                       reinterpret_cast<const IID*>(a4), reinterpret_cast<void**>(a5)));
    } else if constexpr (Slot == 57) {
        return hr_to_u64(proxy_create_console_graphics_pipeline(self, reinterpret_cast<const void*>(a1),
                                                                reinterpret_cast<const IID*>(a2),
                                                                reinterpret_cast<void**>(a3)));
    } else if constexpr (Slot == 71) {
        // Console slot 71: a buffer UAV straight from a GPU VA, no resource (FUN_14511f160 at RVA 0x511f267):
        // (D3D12_RESOURCE_DESC* of the buffer, D3D12_UNORDERED_ACCESS_VIEW_DESC* with the VA at +0x28, destination
        // CPU handle). Forwarded, it reached the PC device's CreateSamplerFeedbackUnorderedAccessView and wrote
        // nothing (sp70: 372 calls), so the descriptors held whatever the slot had before.
        note_slot(Slot);
        const auto* resource = reinterpret_cast<const D3D12_RESOURCE_DESC*>(a1);
        const auto* view = reinterpret_cast<const D3D12_UNORDERED_ACCESS_VIEW_DESC*>(a2);
        const std::uint64_t va = view ? *reinterpret_cast<const std::uint64_t*>(reinterpret_cast<const std::uint8_t*>(view) + 0x28) : 0;
        const bool ok = view && d3d12::write_buffer_uav_at(*view, va, resource ? resource->Width : 0,
                                                           D3D12_CPU_DESCRIPTOR_HANDLE{std::size_t(a3)});
        static std::atomic<int> logged{0}, failed{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 3 || (!ok && failed.fetch_add(1, std::memory_order_relaxed) < 8))
            BT_INFO("d3d12_xs", "device slot 71 (buffer UAV at a VA): format %d, %u elements of %u bytes, flags 0x%x, VA "
                    "0x%llx, buffer of %llu bytes, flags 0x%x -> %s\n", view ? int(view->Format) : -1,
                    view ? view->Buffer.NumElements : 0u, view ? view->Buffer.StructureByteStride : 0u,
                    view ? unsigned(view->Buffer.Flags) : 0u, (unsigned long long)va,
                    resource ? (unsigned long long)resource->Width : 0ull, resource ? unsigned(resource->Flags) : 0u,
                    ok ? "written" : "NOT written");
        return 0;
    } else if constexpr (Slot == 86) {
        // Console slot 86 is CreatePipelineState(stream desc, riid, out): the retail title's graphics pipeline compile
        // (RVA 0x2479a7f) passes a {size, pointer} stream. Forwarded to PC slot 86 it reached an unrelated method and
        // every graphics pipeline failed, so no draw was ever issued.
        note_slot(Slot);
        constexpr unsigned kPcCreatePipelineState = 47;  // ID3D12Device2
        using CreateFn = HRESULT(STDMETHODCALLTYPE*)(void*, const void*, const IID*, void**);
        // A stream the layer refused is refused again without another attempt: the title asks for the same pipelines
        // every frame until they exist.
        std::uint64_t key = 0xcbf29ce484222325ull;
        if (a1) {
            const auto* d = reinterpret_cast<const std::uint64_t*>(a1);
            const auto* bytes = reinterpret_cast<const std::uint8_t*>(d[1]);
            for (std::uint64_t i = 0; bytes && i < d[0]; ++i) key = (key ^ bytes[i]) * 0x100000001b3ull;
        }
        static std::mutex refused_mutex;
        static std::unordered_map<std::uint64_t, HRESULT> refused;
        {
            std::lock_guard lock(refused_mutex);
            if (const auto it = refused.find(key); it != refused.end()) {
                if (a3) *reinterpret_cast<void**>(a3) = nullptr;
                return hr_to_u64(it->second);
            }
        }
        const HRESULT hr = reinterpret_cast<CreateFn>(self->real_vtable[kPcCreatePipelineState])(
            self->real, reinterpret_cast<const void*>(a1), reinterpret_cast<const IID*>(a2), reinterpret_cast<void**>(a3));
        if (SUCCEEDED(hr) && a1 && a3 && *reinterpret_cast<void**>(a3)) {
            // Its input layout, for RECTLIST draws with it (draw_rects), as slots 57/55 keep theirs.
            std::vector<D3D12_INPUT_ELEMENT_DESC> elements;
            std::vector<std::string> names;
            if (d3d12::stream_input_layout(*reinterpret_cast<const D3D12_PIPELINE_STATE_STREAM_DESC*>(a1), elements,
                                           names) && !elements.empty())
                save_pipeline(*reinterpret_cast<void**>(a3), D3D12_GRAPHICS_PIPELINE_STATE_DESC{}, elements, names,
                              "slot 86 stream");
        }
        if (FAILED(hr)) {
            std::lock_guard lock(refused_mutex);
            refused.emplace(key, hr);
            // DEBUG: the first refused streams' bytes (sp70: one with a topology type 19, which D3D12 does not have:
            // a console value or a subobject the parse does not know).
            static int dumped = 0;
            if (a1 && dumped++ < 2) {
                const auto* d = reinterpret_cast<const std::uint64_t*>(a1);
                const auto* words = reinterpret_cast<const std::uint32_t*>(d[1]);
                std::string text;
                for (std::uint64_t i = 0; words && i < d[0] / 4; ++i) {
                    char w[12];
                    std::snprintf(w, sizeof(w), "%s%08x", i % 8 ? " " : "\n    ", words[i]);
                    text += w;
                }
                BT_INFO("d3d12_xs", "refused pipeline stream (%llu bytes):%s\n", (unsigned long long)d[0], text.c_str());
            }
        }
        static std::atomic<int> logged{0}, failed{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 3 ||
            (FAILED(hr) && failed.fetch_add(1, std::memory_order_relaxed) < 10))
            BT_INFO("d3d12_xs", "device slot 86 CreatePipelineState (stream of %llu bytes) -> 0x%08lx\n",
                         a1 ? static_cast<unsigned long long>(*reinterpret_cast<const std::uint64_t*>(a1)) : 0ull,
                         static_cast<unsigned long>(hr));
        return hr_to_u64(d3d12_trace::result("Xbox CreatePipelineState (device slot 86)", hr));
    } else if constexpr (Slot == 70) {
        proxy_buffer_view_at_address(self, reinterpret_cast<const D3D12_RESOURCE_DESC*>(a1),
                                     reinterpret_cast<const std::uint8_t*>(a2), a3);
        return 0;
    } else if constexpr (Slot == 133) {
        return hr_to_u64(proxy_create_placed_resource_x(self, reinterpret_cast<void*>(a1),
                                                        reinterpret_cast<const D3D12_RESOURCE_DESC*>(a2),
                                                        static_cast<std::uint32_t>(a3), reinterpret_cast<const IID*>(a5),
                                                        reinterpret_cast<void**>(a6)));
    } else if constexpr (Slot == 76) {
        return hr_to_u64(proxy_create_resource(
            self, reinterpret_cast<const D3D12_HEAP_PROPERTIES*>(a1),
            static_cast<D3D12_HEAP_FLAGS>(static_cast<std::uint32_t>(a2)),
            reinterpret_cast<const D3D12_RESOURCE_DESC*>(a3),
            static_cast<D3D12_RESOURCE_STATES>(static_cast<std::uint32_t>(a4)),
            reinterpret_cast<const D3D12_CLEAR_VALUE*>(a5), reinterpret_cast<const IID*>(a6),
            reinterpret_cast<void**>(a7)));
    } else {
        note_slot(Slot);
        {
            // First call of a generically forwarded slot: its argument words and caller, so a console slot that
            // lands on the wrong PC method can be told apart from the right one.
            static std::atomic<bool> shown{false};
            if (!shown.exchange(true, std::memory_order_relaxed)) {
                char where[48];
                list_probe::format_caller(_ReturnAddress(), where, sizeof(where));
                BT_INFO("d3d12_xs", "device slot %u forwarded, from %s, rcx %p args 0x%llx 0x%llx "
                             "0x%llx | stack 0x%llx 0x%llx 0x%llx 0x%llx\n", Slot, where, static_cast<void*>(self),
                             static_cast<unsigned long long>(a1), static_cast<unsigned long long>(a2),
                             static_cast<unsigned long long>(a3), static_cast<unsigned long long>(a4),
                             static_cast<unsigned long long>(a5), static_cast<unsigned long long>(a6),
                             static_cast<unsigned long long>(a7));
            }
        }
        // Xbox device slots, before the PC vtable is indexed: the public HLE's 78/79/80 would otherwise reach
        // CreateReservedResource2/CreateSampler2 or fall past an 80-slot table, and 48/73 would reach unrelated PC
        // methods. The check is before the slot-count refusal because slot 80 is outside a PC ID3D12Device11 table.
        const XboxDeviceSlotRoutes& routes = xbox_device_slot_routes();
        if (Slot == routes.frame_interval) {
            log_xbox_route_once(Slot, "SetFrameIntervalX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_set_frame_interval_x(self, a1, a2, a3, a4));
        }
        if (Slot == routes.schedule_event) {
            log_xbox_route_once(Slot, "ScheduleFrameEventX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_schedule_frame_event_x(self, a1, a2, a4));
        }
        if (Slot == routes.wait_event) {
            log_xbox_route_once(Slot, "WaitFrameEventX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_wait_frame_event_x(self, a1, a2, a4, a5));
        }
        if (Slot == routes.queue_x) {
            log_xbox_route_once(Slot, "CreateCommandQueueX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_create_command_queue(self, reinterpret_cast<const D3D12_COMMAND_QUEUE_DESC*>(a1),
                                                        reinterpret_cast<const IID*>(a2),
                                                        reinterpret_cast<void**>(a3)));
        }
        if (Slot == routes.list_x) {
            log_xbox_route_once(Slot, "CreateCommandListX", a1, a2, a3, a4, a5);
            return hr_to_u64(proxy_create_command_list_x(self, a1, a2, a3, reinterpret_cast<const IID*>(a4),
                                                         reinterpret_cast<void**>(a5)));
        }
        // The PC method of the same name: the console's own methods (44-82) have none, and its Device1+ methods sit 39
        // slots later than on the PC. Forwarding by index called unrelated PC methods (slot 81, GetFrameStatisticsX,
        // went to OpenExistingHeapFromAddress1).
        const int pc = xbox_device_pc_slot(Slot);
        if (pc < 0) {
            note_device_unforwarded(Slot, "no PC method of this name", a1, a2);
            return hr_to_u64(E_NOTIMPL);
        }
        if (unsigned(pc) >= self->slot_count) return hr_to_u64(refuse_beyond_device(Slot, self->slot_count));

        // The PC vtable entry, called with the PC device as `this`. Integer/pointer arguments, the hidden
        // struct-return pointer and any stack arguments keep their positions; XMM registers are untouched.
        using ForwardFn = std::uint64_t(WINAPI*)(void*, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                                 std::uint64_t, std::uint64_t, std::uint64_t);
        auto fn = reinterpret_cast<ForwardFn>(self->real_vtable[pc]);
        return fn(self->real, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14);
    }
}

template <std::size_t... I>
void fill_vtable(void** vtable, std::index_sequence<I...>) {
    ((vtable[I] = reinterpret_cast<void*>(&proxy_slot<static_cast<unsigned>(I)>) ), ...);
}

void** get_vtable() {
    static void** vtable = [] {
        static void* storage[kMaxSlots];
        fill_vtable(storage, std::make_index_sequence<kMaxSlots>{});
        return storage;
    }();
    return vtable;
}

bool supports(ID3D12Device* real, REFIID iid) {
    void* found = nullptr;
    const HRESULT hr = real->QueryInterface(iid, &found);
    if (FAILED(hr) || !found) return false;
    static_cast<IUnknown*>(found)->Release();
    return true;
}

// Highest device interface the PC runtime exposes; its cumulative slot count (from d3d12.h) bounds forwarding.
// Windows SDK 10.0.26100 defines ID3D12Device through ID3D12Device14 only; there is no Device15/Device16 header.
unsigned detect_slot_count(ID3D12Device* real) {
#ifdef __ID3D12Device14_INTERFACE_DEFINED__
    if (supports(real, __uuidof(ID3D12Device14))) return 83;
#endif
#ifdef __ID3D12Device13_INTERFACE_DEFINED__
    if (supports(real, __uuidof(ID3D12Device13))) return 82;
#endif
#ifdef __ID3D12Device12_INTERFACE_DEFINED__
    if (supports(real, __uuidof(ID3D12Device12))) return 81;
#endif
#ifdef __ID3D12Device11_INTERFACE_DEFINED__
    if (supports(real, __uuidof(ID3D12Device11))) return 80;
#endif
#ifdef __ID3D12Device10_INTERFACE_DEFINED__
    if (supports(real, __uuidof(ID3D12Device10))) return 79;
#endif
#ifdef __ID3D12Device9_INTERFACE_DEFINED__
    if (supports(real, __uuidof(ID3D12Device9))) return 76;
#endif
    if (supports(real, __uuidof(ID3D12Device8))) return 73;
    if (supports(real, __uuidof(ID3D12Device7))) return 68;
    if (supports(real, __uuidof(ID3D12Device6))) return 66;
    if (supports(real, __uuidof(ID3D12Device5))) return 65;
    if (supports(real, __uuidof(ID3D12Device4))) return 57;
    if (supports(real, __uuidof(ID3D12Device3))) return 51;
    if (supports(real, __uuidof(ID3D12Device2))) return 48;
    if (supports(real, __uuidof(ID3D12Device1))) return 47;
    return 44;
}

}  // namespace

HRESULT create_device_proxy(ID3D12Device* real, REFIID riid, void** out) {
    if (!real) return E_POINTER;
    if (!out) return E_POINTER;
    *out = nullptr;

    DeviceProxy* proxy = new (std::nothrow) DeviceProxy;
    if (!proxy) return E_OUTOFMEMORY;
    proxy->vtable = get_vtable();
    proxy->real = real;
    proxy->real_vtable = *reinterpret_cast<void***>(real);
    proxy->slot_count = detect_slot_count(real);
    proxy->refs.store(1, std::memory_order_relaxed);
    proxy->dxgi_vtable = get_dxgi_vtable();
    proxy->adapter_provider = nullptr;
    proxy->gpu_thread_priority.store(0, std::memory_order_relaxed);
    proxy->max_frame_latency.store(3, std::memory_order_relaxed);

    const unsigned slot_count = proxy->slot_count;
    HRESULT hr = proxy_query_interface(proxy, &riid, out);
    if (FAILED(hr)) {
        // No reference escaped, and the caller still owns its reference to `real`.
        delete proxy;
        return hr;
    }
    if (!d3d12_trace::enabled())
        BT_INFO("d3d12_xs", "device proxy %p wraps PC device %p (%u PC vtable slots)\n",
                     static_cast<void*>(proxy), static_cast<void*>(real), slot_count);
    proxy_release(proxy);  // drop the creation reference; `out` holds the caller's reference
    return S_OK;
}

bool is_device_proxy(const void* device) {
    return device && *reinterpret_cast<void* const*>(device) == reinterpret_cast<void*>(get_vtable());
}

void* device_proxy_from_dxgi_device(void* dxgi_device) {
    if (!dxgi_device || *static_cast<void***>(dxgi_device) != get_dxgi_vtable()) return nullptr;
    return dxgi_owner(dxgi_device);
}

void* device_proxy_primary(void* device) {
    if (is_device_proxy(device)) return device;
    return device_proxy_from_dxgi_device(device);
}

bool set_device_adapter_provider(void* device, DxgiAdapterProvider provider) {
    auto* proxy = static_cast<DeviceProxy*>(device_proxy_primary(device));
    if (!proxy) {
        // Not installing one silently would leave the host's adapter in its place.
        BT_INFO("d3d12_xs", "set_device_adapter_provider: %p is not a device proxy; no provider set\n",
                     device);
        return false;
    }
    proxy->adapter_provider = provider;
    return true;
}

bool is_heap_proxy(const void* heap) {
    return heap && *reinterpret_cast<void* const*>(heap) == reinterpret_cast<void*>(get_heap_vtable());
}

ID3D12DescriptorHeap* heap_proxy_real_heap(const void* heap) {
    if (!is_heap_proxy(heap)) return nullptr;
    return static_cast<const HeapProxy*>(heap)->real;
}

unsigned device_proxy_slot_count(const void* device) {
    if (!is_device_proxy(device)) return 0;
    return static_cast<const DeviceProxy*>(device)->slot_count;
}

void set_title_va_handler(TitleVaHandler handler) { g_title_va.store(handler, std::memory_order_release); }
void set_mapped_query(MappedQuery query) { g_mapped_query.store(query, std::memory_order_release); }

int query_mapped(std::uint64_t va, std::uint64_t size) {
    const MappedQuery query = g_mapped_query.load(std::memory_order_acquire);
    return query ? query(va, size) : -1;
}

void set_gpu_pages(const rt::xmem::GpuPages& pages) {
    std::lock_guard lock(g_gpu_pages_mutex);
    g_gpu_pages = pages;
}

bool listen_gpu_pages() {
    std::lock_guard lock(g_gpu_pages_mutex);
    g_gpu_pages_listening = g_gpu_pages.take != nullptr;
    return g_gpu_pages_listening;
}

void take_gpu_page_events(std::vector<rt::xmem::GpuPageEvent>& out) {
    std::lock_guard lock(g_gpu_pages_mutex);
    if (!g_gpu_pages_listening) return;
    // XMem's section mappings are not bound: the window's pages are copies, and the title's CPU writes through them
    // would go unseen (the arena keeps copying those below 4 GiB). Its slab pages are: the window binds the slab's
    // memory itself, the bytes the title writes. Taking the rest keeps XMem recording DirectStorage's writes.
    static std::vector<rt::xmem::GpuPageEvent> cpu_mappings;
    cpu_mappings.clear();
    g_gpu_pages.take(cpu_mappings);
    for (const auto& e : cpu_mappings)
        if (e.slab) out.push_back(e);
    out.insert(out.end(), g_gpu_view_events.begin(), g_gpu_view_events.end());
    g_gpu_view_events.clear();
    pull_written_locked();
    for (const auto& e : g_written_for_window)
        out.push_back({~std::uint64_t(0), e.section, e.offset, false, e.begin, e.end});
    g_written_for_window.clear();
}

bool title_slab_backed(std::uint64_t va, std::uint64_t size) {
    static const bool copies = [] {
        const char* v = std::getenv("BOOTYTRAP_TITLE_COPIES");
        return v && *v == '1';
    }();
    return !copies && g_gpu_pages.slab_backed && g_gpu_pages.slab_backed(va, size);
}

bool title_slab_page(std::uint64_t va, std::uint64_t& memory, std::uint64_t& offset) {
    if (!title_slab_backed(va, 0x10000) || !g_gpu_pages.backing) return false;
    void* section = nullptr;
    if (!g_gpu_pages.backing(va, section, offset)) return false;
    memory = reinterpret_cast<std::uint64_t>(section);
    return memory != 0;
}

void* gpu_section_view(void* section, std::uint64_t& size) {
    std::lock_guard lock(g_gpu_pages_mutex);
    return g_gpu_pages.section_view ? g_gpu_pages.section_view(section, size) : nullptr;
}

void set_placed_at_va_handler(PlacedAtVaHandler handler) {
    g_placed_at_va.store(handler, std::memory_order_release);
}

ID3D12Device* device_proxy_real_device(const void* device) {
    if (!is_device_proxy(device)) return nullptr;
    return static_cast<const DeviceProxy*>(device)->real;
}

bool device_slot_overridden(unsigned slot) {
    if (slot <= 2 || slot == 8 || slot == 9 || slot == 14 || slot == 31 || slot == 32 || slot == 34 || slot == 35 ||
        slot == 36 || slot == 45 || slot == 46 || slot == 50 || slot == 62 || slot == 67 ||
        slot == 75 || slot == 76)
        return true;
    const XboxDeviceSlotRoutes& routes = xbox_device_slot_routes();
    return slot == routes.frame_interval || slot == routes.schedule_event || slot == routes.wait_event ||
           slot == routes.queue_x || slot == routes.list_x;
}

bool is_queue_proxy(const void* queue) { return is_child_proxy<ChildKind::queue>(queue); }
bool is_fence_proxy(const void* fence) { return is_child_proxy<ChildKind::fence>(fence); }
bool is_allocator_proxy(const void* allocator) { return is_child_proxy<ChildKind::allocator>(allocator); }

ID3D12CommandAllocator* allocator_proxy_real_allocator(const void* allocator) {
    if (!is_allocator_proxy(allocator)) return nullptr;
    return reinterpret_cast<ID3D12CommandAllocator*>(static_cast<const ChildProxy*>(allocator)->real);
}

ID3D12CommandQueue* queue_proxy_real_queue(const void* queue) {
    if (!is_queue_proxy(queue)) return nullptr;
    return reinterpret_cast<ID3D12CommandQueue*>(static_cast<const ChildProxy*>(queue)->real);
}

ID3D12Fence* fence_proxy_real_fence(const void* fence) {
    if (!is_fence_proxy(fence)) return nullptr;
    return reinterpret_cast<ID3D12Fence*>(static_cast<const ChildProxy*>(fence)->real);
}

unsigned queue_proxy_slot_count(const void* queue) {
    return is_queue_proxy(queue) ? static_cast<const ChildProxy*>(queue)->slot_count : 0;
}

unsigned fence_proxy_slot_count(const void* fence) {
    return is_fence_proxy(fence) ? static_cast<const ChildProxy*>(fence)->slot_count : 0;
}

unsigned queue_proxy_table_size() { return kQueueSlots; }
unsigned fence_proxy_table_size() { return kFenceSlots; }
unsigned allocator_proxy_table_size() { return kAllocatorSlots; }
unsigned allocator_proxy_slot_count(const void* allocator) {
    return is_allocator_proxy(allocator) ? static_cast<const ChildProxy*>(allocator)->slot_count : 0;
}

unsigned long command_object_proxy_ref_count(const void* object) {
    if (!is_queue_proxy(object) && !is_fence_proxy(object) && !is_allocator_proxy(object)) return 0;
    return static_cast<const ChildProxy*>(object)->refs.load(std::memory_order_relaxed);
}

std::uint64_t queue_slot_hits(unsigned slot) {
    using S = ChildStats<ChildKind::queue>;
    start_hit_counts();
    return slot < S::kSlots ? S::hits[slot].load(std::memory_order_relaxed) : 0;
}

bool queue_slot_first_call_seen(unsigned slot) {
    using S = ChildStats<ChildKind::queue>;
    return slot < S::kSlots && S::first[slot].load(std::memory_order_relaxed);
}

std::uint64_t fence_slot_hits(unsigned slot) {
    using S = ChildStats<ChildKind::fence>;
    start_hit_counts();
    return slot < S::kSlots ? S::hits[slot].load(std::memory_order_relaxed) : 0;
}

bool fence_slot_first_call_seen(unsigned slot) {
    using S = ChildStats<ChildKind::fence>;
    return slot < S::kSlots && S::first[slot].load(std::memory_order_relaxed);
}

std::uint64_t queue_table_overruns() {
    return ChildStats<ChildKind::queue>::overruns.load(std::memory_order_relaxed);
}

std::uint64_t fence_table_overruns() {
    return ChildStats<ChildKind::fence>::overruns.load(std::memory_order_relaxed);
}

bool command_object_tables_guarded() {
    get_child_vtable<ChildKind::queue>();
    get_child_vtable<ChildKind::fence>();
    get_child_vtable<ChildKind::allocator>();
    return ChildStats<ChildKind::queue>::table_end.load(std::memory_order_acquire) &&
           ChildStats<ChildKind::fence>::table_end.load(std::memory_order_acquire) &&
           ChildStats<ChildKind::allocator>::table_end.load(std::memory_order_acquire);
}

std::uint64_t allocator_slot_hits(unsigned slot) {
    using S = ChildStats<ChildKind::allocator>;
    start_hit_counts();
    return slot < S::kSlots ? S::hits[slot].load(std::memory_order_relaxed) : 0;
}

bool allocator_slot_first_call_seen(unsigned slot) {
    using S = ChildStats<ChildKind::allocator>;
    return slot < S::kSlots && S::first[slot].load(std::memory_order_relaxed);
}

std::uint64_t allocator_table_overruns() {
    return ChildStats<ChildKind::allocator>::overruns.load(std::memory_order_relaxed);
}

bool heap_slot_overridden(unsigned slot) {
    return slot <= 2 || slot == 7 || slot == 9 || slot == 10;
}

std::uint64_t device_slot_hits(unsigned slot) {
    start_hit_counts();
    return slot < kMaxSlots ? g_hits[slot].load(std::memory_order_relaxed) : 0;
}

bool device_slot_first_call_seen(unsigned slot) {
    return slot < kMaxSlots && g_first[slot].load(std::memory_order_relaxed);
}

unsigned long device_proxy_ref_count(const void* device) {
    if (!is_device_proxy(device)) return 0;
    return static_cast<const DeviceProxy*>(device)->refs.load(std::memory_order_relaxed);
}

std::uint64_t heap_slot_hits(unsigned slot) {
    start_hit_counts();
    return slot < kHeapSlots ? g_heap_hits[slot].load(std::memory_order_relaxed) : 0;
}

bool heap_slot_first_call_seen(unsigned slot) {
    return slot < kHeapSlots && g_heap_first[slot].load(std::memory_order_relaxed);
}

void reset_device_proxy_stats() {
    start_hit_counts();
    for (unsigned slot = 0; slot < kMaxSlots; ++slot) {
        g_hits[slot].store(0, std::memory_order_relaxed);
        g_first[slot].store(false, std::memory_order_relaxed);
        g_beyond_warned[slot].store(false, std::memory_order_relaxed);
    }
    for (unsigned slot = 0; slot < kHeapSlots; ++slot) {
        g_heap_hits[slot].store(0, std::memory_order_relaxed);
        g_heap_first[slot].store(false, std::memory_order_relaxed);
    }
    reset_child_stats<ChildKind::queue>();
    reset_child_stats<ChildKind::fence>();
    reset_child_stats<ChildKind::allocator>();
}


void set_title_xmem_alloc(void* (*alloc)(std::size_t, std::uint64_t)) {
    g_title_xmem_alloc.store(alloc, std::memory_order_release);
}

}  // namespace rt::d3d12_xs
