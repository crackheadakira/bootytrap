// Shared internals of the console device proxy's files: includes, the device, heap and child proxy types, the
// child proxy templates, and the helpers and globals more than one file uses.
#pragma once
#include "d3d12/xs/d3d12_xs_device.h"
#include "d3d12/com/d3d12_trace.h"
#include "d3d12/xs/xbox_present.h"
#include "diag/pe_sampler.h"
#include "diag/bvh_probe.h"
#include "diag/copy_heaps.h"
#include "diag/gpu_markers.h"
#include "memory/memory_report.h"
#include "shaders/shader_library.h"  // bootytrap::fspx_payload_from_parts for slot 67
#include "diag/dstorage_trace.h"
#include "core/overlay_stats.h"

#include <windows.h>
#include <dxgi1_4.h>

#include "d3d12/xs/frame_pacer.h"
#include "d3d12/com/gfx10_descriptors.h"
#include "diag/diag_log.h"
#include "memory/write_tracker.h"
#include "d3d12/xs/d3d12_xs_alloc_size.h"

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
#include <type_traits>
#include <utility>
#include <vector>
#include "core/log.h"
#include "core/switches.h"

namespace sw = bootytrap::sw;

namespace rt::xg {
bool linear_subresource(const D3D12_RESOURCE_DESC& desc, std::uint32_t sub, std::uint64_t& offset,
                        std::uint32_t& row_pitch, std::uint32_t& slice_pitch, std::uint64_t& total);
std::uint64_t tiled_size(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle);
// The bytes from a tiled texture's address holding its mips from `first_mip` on (the tail-first chain's resident part)
std::uint64_t resident_size(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t first_mip);
// The bytes a linear texture's data spans (the end of its last subresource), without the 64 KiB its size is rounded to
std::uint64_t linear_extent(const D3D12_RESOURCE_DESC& desc);
bool tiled_subresource(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t sub,
                       const std::uint8_t* base, std::uint64_t size, std::vector<std::uint8_t>& linear,
                       std::uint32_t& row_pitch, std::uint32_t& slice_pitch);
// Where subresource `sub` of a 2D tiled texture lies for the GPU detiler (title_detile.comp): from `offset` bytes past
// the texture's address, `width` x `height` elements of a surface `tiles_x` tiles wide, at (origin_x, origin_y) in it
// for a tail mip. False for layouts it does not cover (volumes, no console layout).
struct GpuDetile {
    std::uint64_t offset = 0;
    std::uint32_t width = 0, height = 0, origin_x = 0, origin_y = 0, tiles_x = 0, log_bytes = 0;
    bool four_k = false;
    bool linear = false;  // rows `tiles_x` bytes apart (gpu_linear)
};
bool gpu_detile(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t sub, std::uint64_t size,
                GpuDetile& out);
// A subresource of a linear 2D texture as the GPU detiler's linear mode reads it: false for a layout it cannot
bool gpu_linear(const D3D12_RESOURCE_DESC& desc, std::uint32_t sub, std::uint64_t size, GpuDetile& out);
struct PageRect {
    std::uint32_t mip, x, y, width, height;
    std::size_t offset;
    std::uint32_t row_pitch;
};
bool detile_page(const D3D12_RESOURCE_DESC& desc, std::uint32_t swizzle, std::uint32_t page, const std::uint8_t* bytes,
                 std::vector<PageRect>& rects, std::vector<std::uint8_t>& storage, bool& tail, std::uint32_t& mip,
                 std::uint32_t& tile_x, std::uint32_t& tile_y);
}  // namespace rt::xg

namespace rt::d3d12 {
void copy_readable(std::uint8_t* destination, std::uint64_t source, std::uint64_t size);
bool import_title_page(void* section, std::uint64_t offset, std::uint64_t& memory, std::uint64_t& memory_offset);
}  // namespace rt::d3d12

namespace rt::d3d12_xs {
void note_bvh_records(std::uint64_t va, std::uint32_t count);

namespace xsd {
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
    std::atomic<std::uint32_t> refs;  // COM reference count: ULONG, 32 bits on both ABIs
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

struct HeapProxy {
    void** vtable;          // offset 0: the caller's ID3D12DescriptorHeap* points here
    ID3D12DescriptorHeap* real;
    DeviceProxy* device;    // keeps the Xbox-ABI device alive; GetDevice returns it
    void** real_vtable;
    std::atomic<std::uint32_t> refs;  // COM reference count: ULONG, 32 bits on both ABIs
};
extern std::atomic<std::uint64_t> g_hits[kMaxSlots];
extern std::atomic<bool> g_beyond_warned[kMaxSlots];
void start_hit_counts();
void count_hit(std::atomic<std::uint64_t>& hits);
bool first_call(std::atomic<bool>& seen);

// vtable[i] = make(std::integral_constant<unsigned, i>{}) for every slot below N.
template <std::size_t N, class Make>
void fill_slots(void** vtable, Make make) {
    [&]<std::size_t... I>(std::index_sequence<I...>) {
        ((vtable[I] = make(std::integral_constant<unsigned, static_cast<unsigned>(I)>{})), ...);
    }(std::make_index_sequence<N>{});
}
bool trace_enabled();
const char* slot_name(unsigned slot);
void note_slot(unsigned slot);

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
const XboxDeviceSlotRoutes& xbox_device_slot_routes();
void log_xbox_route_once(unsigned slot, const char* name, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
                         std::uint64_t a4, std::uint64_t a5);
std::uint64_t hr_to_u64(HRESULT hr);
unsigned long proxy_add_ref(DeviceProxy* self);
unsigned long proxy_release(DeviceProxy* self);

// Device interfaces after ID3D12Device, newest first, with their cumulative slot counts (from d3d12.h).
#ifdef __ID3D12Device14_INTERFACE_DEFINED__
#define XS_DEVICE14(X) X(ID3D12Device14, 83)
#else
#define XS_DEVICE14(X)
#endif
#ifdef __ID3D12Device13_INTERFACE_DEFINED__
#define XS_DEVICE13(X) X(ID3D12Device13, 82)
#else
#define XS_DEVICE13(X)
#endif
#ifdef __ID3D12Device12_INTERFACE_DEFINED__
#define XS_DEVICE12(X) X(ID3D12Device12, 81)
#else
#define XS_DEVICE12(X)
#endif
#ifdef __ID3D12Device11_INTERFACE_DEFINED__
#define XS_DEVICE11(X) X(ID3D12Device11, 80)
#else
#define XS_DEVICE11(X)
#endif
#ifdef __ID3D12Device10_INTERFACE_DEFINED__
#define XS_DEVICE10(X) X(ID3D12Device10, 79)
#else
#define XS_DEVICE10(X)
#endif
#ifdef __ID3D12Device9_INTERFACE_DEFINED__
#define XS_DEVICE9(X) X(ID3D12Device9, 76)
#else
#define XS_DEVICE9(X)
#endif
#define XS_DEVICE_VERSIONS(X)                                                                                \
    XS_DEVICE14(X) XS_DEVICE13(X) XS_DEVICE12(X) XS_DEVICE11(X) XS_DEVICE10(X) XS_DEVICE9(X)                 \
    X(ID3D12Device8, 73) X(ID3D12Device7, 68) X(ID3D12Device6, 66) X(ID3D12Device5, 65) X(ID3D12Device4, 57) \
    X(ID3D12Device3, 51) X(ID3D12Device2, 48) X(ID3D12Device1, 47)
HRESULT proxy_query_interface(DeviceProxy* self, const IID* riid, void** out);
void** get_heap_vtable();
HRESULT create_heap_proxy(ID3D12DescriptorHeap* real, DeviceProxy* device, REFIID riid, void** out);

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
    std::atomic<std::uint32_t> refs;  // COM reference count: ULONG, 32 bits on both ABIs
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
std::uint64_t child_slot_hits(unsigned slot) {
    using S = ChildStats<K>;
    start_hit_counts();
    return slot < S::kSlots ? S::hits[slot].load(std::memory_order_relaxed) : 0;
}

template <ChildKind K>
bool child_slot_first_call_seen(unsigned slot) {
    using S = ChildStats<K>;
    return slot < S::kSlots && S::first[slot].load(std::memory_order_relaxed);
}

template <ChildKind K>
std::uint64_t child_table_overruns() {
    return ChildStats<K>::overruns.load(std::memory_order_relaxed);
}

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
void destroy_child(ChildProxy* self);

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
bool supports_iid(IUnknown* real, REFIID iid);
void log_refused_iid(const char* kind, const IID& iid);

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
std::uint64_t unwrap_object(std::uint64_t object);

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
extern std::atomic<void* (*)(std::size_t, std::uint64_t)> g_title_xmem_alloc;
bootytrap::FramePacer& device_pacer();
HRESULT xs_get_frame_statistics(std::uint64_t token, std::uint32_t types, UINT* count, std::uint8_t* out);
HRESULT xs_set_frame_interval(std::uint64_t output, std::uint32_t period_us, std::uint32_t latency,
                              std::uint32_t flags);
HRESULT xs_schedule_frame_event(std::uint32_t event, std::uint32_t offset_us, std::uint64_t reserved,
                                std::uint32_t flags);
}  // namespace xsd

using namespace xsd;
}  // namespace rt::d3d12_xs
