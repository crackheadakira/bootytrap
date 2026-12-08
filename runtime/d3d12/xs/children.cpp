// Queue, fence and allocator proxies, frame events and the pacer, the fence mirror and the queue's PresentX.
#include "d3d12/xs/proxy.h"

namespace rt::d3d12_xs {
namespace xsd {
// Frees a proxy whose last reference is gone, with the real object and the device reference it held.
void destroy_child(ChildProxy* self) {
    IUnknown* real = self->real;
    DeviceProxy* device = self->device;
    delete self;
    if (real) real->Release();
    if (device) proxy_release(device);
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

// The title's XMemAlloc (its __XMemAllocationHooks__ entry), set by bootytrap (set_title_xmem_alloc). Null otherwise.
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
    if (sw::get(sw::NO_FRAME_STATS)) {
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
    BT_INFO_FIRST(1, "d3d12_xs", "SetFrameIntervalX (slot 78) output 0x%llx period %u us latency %u flags "
                 "0x%x -> 0x%08lx\n", static_cast<unsigned long long>(output), period_us, latency, flags,
                 static_cast<unsigned long>(hr));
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
    // DEBUG: the boot timeline at the first presents (and every 1000th), seconds since the process started
    if (sw::get(sw::REPORTS)) {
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
    BT_INFO_FIRST(4, "d3d12_xs", "PresentX(%llu) token %llu resources %u first %p -> 0x%08lx\n",
                 static_cast<unsigned long long>(count), plane ? static_cast<unsigned long long>(plane->Token) : 0ull,
                 plane ? plane->ResourceCount : 0u,
                 plane && plane->ppResources ? static_cast<void*>(plane->ppResources[0]) : nullptr,
                 static_cast<unsigned long>(hr));
    return hr;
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
}  // namespace xsd
}  // namespace rt::d3d12_xs
