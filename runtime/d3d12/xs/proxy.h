// Declarations shared across the proxy's files: GPU page mapping, the child slot dispatch templates, and the
// creation calls the device slots route to.
#pragma once

#include "os/vm.h"
#include "d3d12/xs/list_probe.h"
#include "diag/submit_timeline.h"
#include "os/clock.h"
#include "os/process.h"

namespace rt::d3d12_xs {
namespace xsd {
std::uint64_t* fence_value_address(ChildProxy* self);
HRESULT queue_present_x(ChildProxy* self, std::uint64_t count, std::uint64_t planes, std::uint64_t params);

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
extern std::mutex g_gpu_pages_mutex;
extern rt::xmem::GpuPages g_gpu_pages;
extern bool g_gpu_pages_listening;
extern std::vector<rt::xmem::GpuPageEvent> g_gpu_view_events;
extern std::unordered_map<std::uint64_t, std::pair<void*, std::uint64_t>> g_gpu_view_pages;
extern std::atomic<std::uint64_t> g_gpu_view_epoch;
extern std::vector<rt::xmem::GpuPageEvent> g_written_for_window, g_written_for_textures;
void pull_written_locked();
extern std::vector<std::pair<std::uint64_t, std::uint64_t>> g_gpu_unbound_ranges;
void map_gpu_pages(std::uint32_t batch_count, const GpuPageBatch* batches, std::uint64_t pool_va,
                   std::uint32_t pool_pages, std::uint32_t flags);

using GpuBacking = std::pair<void*, std::uint64_t>;  // (section, offset) of a 64 KiB page
bool gpu_view_backings(std::uint64_t va, std::uint64_t size, std::vector<GpuBacking>& out);
void take_view_changes(std::vector<std::uint64_t>& out);
void take_streamed_writes(std::vector<rt::xmem::GpuPageEvent>& out);
bool gpu_view_mapped(std::uint64_t va, std::size_t size);
std::uint64_t gpu_view_backing_differs(std::uint64_t va, std::size_t size);
std::string gpu_page_history(std::uint64_t va);
bool read_gpu_view(std::uint64_t va, std::uint64_t size, const std::vector<GpuBacking>& backings,
                   std::vector<std::uint8_t>& out);
void gpu_view_bind_direct(std::uint64_t va, std::uint64_t size);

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
        if (sw::get(sw::REPORTS)) {  // DEBUG: presents every 2 s, next to the compile-wait line
            static std::atomic<ULONGLONG> last{0};
            static std::atomic<std::uint64_t> at_last{0};
            const ULONGLONG now = rt::os::tick_ms();
            ULONGLONG before = last.load();
            const std::uint64_t count = bootytrap::stats::present_x.count.load(std::memory_order_relaxed);
            if (now - before >= 2000 && last.compare_exchange_strong(before, now)) {
                const std::uint64_t previous = at_last.exchange(count);
                BT_DEBUG("presents", "%llu in total, %.1f per second\n", (unsigned long long)count,
                             before ? double(count - previous) * 1000.0 / double(now - before) : 0.0);
            }
        }
        if (sw::get(sw::REPORTS)) {  // DEBUG: the layer's device memory every 5 s (memory/memory_report.h)
            static std::atomic<ULONGLONG> last{0};
            const ULONGLONG now = rt::os::tick_ms();
            ULONGLONG before = last.load();
            if (now - before >= 5000 && last.compare_exchange_strong(before, now)) bootytrap::memory_report::report();
        }
        if (sw::get(sw::RESIDENCY_REPORT)) {  // DEBUG: BOOTYTRAP_RESIDENCY_REPORT=1, every 10 s (sparse_gpu_va.md 6)
            static std::atomic<ULONGLONG> last{0};
            const ULONGLONG now = rt::os::tick_ms();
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
            BT_DEBUG_FIRST(1, "d3d12_xs", "allocator slot 9: allocation callback 0x%llx (context 0x%llx) "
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
        }
        if constexpr (K == ChildKind::queue && Fwd == 10) bootytrap::stats::execute_lists.hit();
        if constexpr (K == ChildKind::queue && (Fwd == kQueueSignal || Fwd == kQueueWait)) a1 = unwrap_object(a1);
        if constexpr (K == ChildKind::queue && (Fwd == kQueueSignal || Fwd == kQueueWait)) {  // DEBUG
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
        // GPU_TIME=timeline: when this ExecuteCommandLists entered and left the layer, and when its lists closed
        std::int64_t ecl_enter = 0, ecl_first_close = 0, ecl_last_close = 0;
        if constexpr (K == ChildKind::queue && Fwd == 10) {
            if (bootytrap::submit_timeline::on()) ecl_enter = bootytrap::submit_timeline::now_ns();
            BT_SECTION("probe.execute_lists (title sync, tables)");
            bootytrap::copy_heaps::note_execute();
            if (!sw::get(sw::SYNC_UPLOADS)) {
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
                d3d12::title_sync_begin_submit();
                // the buffer scans run only on a check (TITLE_SYNC); the tables' own descriptors are synced always
                const bool scan_buffers = d3d12::title_sync_now();
                std::uint32_t probes = 0, n = 0;
                // Every table the lists bind, once: a table bound in many lists or many times is walked once
                // (its reads go through the BAR-mapped arena, sp89)
                std::unordered_map<std::uint64_t, d3d12::TableBufferScan> tables;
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
                            rt::os::terminate_process(0x53544F50);  // "STOP"
                        }
                        if (bootytrap::label_trace_lists() && !probe->label_writes.empty()) {
                            BT_INFO_FIRST(200000, "label trace", "L%u executed on queue %p (real %p) (closed at %lld "
                                    "ms, now %lld ms) with %zu label write(s), first 0x%llx = 0x%llx, on thread %lu\n",
                                    probe->id,
                                    static_cast<void*>(self), static_cast<void*>(self->real), probe->closed_ms,
                                    bootytrap::label_trace_ms(), probe->label_writes.size(),
                                    (unsigned long long)probe->label_writes[0].first,
                                    (unsigned long long)probe->label_writes[0].second,
                                    static_cast<unsigned long>(rt::os::thread_id()));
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
                        if (probe->closed_ns) {
                            if (!ecl_first_close || probe->closed_ns < ecl_first_close) ecl_first_close = probe->closed_ns;
                            ecl_last_close = std::max(ecl_last_close, probe->closed_ns);
                        }
                        static auto& executed = bootytrap::stats::named("lists.executed");
                        executed.fetch_add(1, std::memory_order_relaxed);
                        for (const auto& t : probe->tables) {
                            auto [it, fresh] = tables.try_emplace(t.va);
                            d3d12::TableBufferScan& scan = it->second;
                            if (fresh) {
                                scan.table = t.va;
                                scan.all = t.scan != list_probe::Probe::Table::kScanOffsets;
                                if (!scan.all && scan_buffers) scan.offsets = t.offsets;
                            } else if (!scan.all && scan_buffers) {
                                if (t.scan != list_probe::Probe::Table::kScanOffsets) {
                                    scan.all = true;
                                    scan.offsets.clear();
                                } else if (!t.offsets.empty()) {
                                    std::vector<std::uint32_t> merged;
                                    std::set_union(scan.offsets.begin(), scan.offsets.end(), t.offsets.begin(),
                                                   t.offsets.end(), std::back_inserter(merged));
                                    scan.offsets.swap(merged);
                                }
                            }
                            scan.count = std::max<unsigned>(scan.count, t.count);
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
                std::vector<d3d12::TableBufferScan> buffer_tables;
                buffer_tables.reserve(tables.size());
                for (auto& [table, scan] : tables) {
                    d3d12::sync_table_descriptors(table, scan.count);
                    // as far as its descriptors are copied: FSPX 519dbd1b reads its loop count through descriptor 60,
                    // whose buffer kept stale bytes when only the first 16 were synced (h10-h13)
                    buffer_tables.push_back(std::move(scan));
                }
                if (scan_buffers) d3d12::sync_tables_buffers(buffer_tables);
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
            if (ecl_enter)
                bootytrap::submit_timeline::line("ecl\t%p\t%lld\t%lld\t%u\t%lld\t%lld\n", static_cast<void*>(self->real),
                                                 (long long)ecl_enter, (long long)bootytrap::submit_timeline::now_ns(),
                                                 unsigned(a1), (long long)ecl_first_close, (long long)ecl_last_close);
            return result;
        }
        return fn(self->real, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14);
    }
}

template <ChildKind K>
void fill_child_vtable(void** vtable) {
    fill_slots<ChildStats<K>::kSlots>(
        vtable, [](auto i) { return reinterpret_cast<void*>(&child_slot<K, decltype(i)::value>); });
}
bool install_table_overrun_handler();

template <ChildKind K>
void** get_child_vtable() {
    static void** vtable = [] {
        using S = ChildStats<K>;
        constexpr std::size_t bytes = S::kSlots * sizeof(void*);
        const std::size_t page = rt::os::vm::page_size();
        if (void* base = page >= bytes ? rt::os::vm::reserve(nullptr, kTableRegion) : nullptr) {
            if (rt::os::vm::commit(base, page, rt::os::vm::kReadWrite)) {
                auto* table = reinterpret_cast<void**>(static_cast<char*>(base) + page - bytes);
                fill_child_vtable<K>(table);
                if (!rt::os::vm::protect(base, page, rt::os::vm::kRead))  // the table works, but stays writable
                    BT_WARN("d3d12_xs", "%s proxy table stays writable (error %lu)\n",
                                 child_kind_name<K>(), static_cast<unsigned long>(rt::os::last_error()));
                S::table_begin.store(reinterpret_cast<std::uintptr_t>(table), std::memory_order_release);
                S::region_end.store(reinterpret_cast<std::uintptr_t>(base) + kTableRegion, std::memory_order_release);
                // table_end is what "guarded" means (command_object_tables_guarded, the fault logger): set only when
                // a fault past the table will be named. Without the logger the region still faults, unnamed.
                if (install_table_overrun_handler())
                    S::table_end.store(reinterpret_cast<std::uintptr_t>(base) + page, std::memory_order_release);
                return table;
            }
            rt::os::vm::release(base);
        }
        // No reservation: the table still works, but a slot past it is not caught.
        BT_INFO("d3d12_xs", "%s proxy table without a guard region\n", child_kind_name<K>());
        static void* storage[S::kSlots];
        fill_child_vtable<K>(storage);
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
D3D12_RESOURCE_FLAGS pc_resource_flags(std::uint32_t xbox_flags);
HRESULT proxy_create_compute_pipeline_from_native_code(DeviceProxy* self, const void* desc,
                                                       const IID* riid, void** out);
void save_pipeline(void* pipeline, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& desc,
                   const std::vector<D3D12_INPUT_ELEMENT_DESC>& elements, const std::vector<std::string>& names,
                   std::string origin, D3D12_SHADER_BYTECODE ms = {}, bool depth_bounds = false);
HRESULT proxy_create_console_graphics_pipeline(DeviceProxy* self, const void* raw, const IID* riid, void** out);
HRESULT proxy_create_derived_pipeline(DeviceProxy* self, void* base, std::uint32_t count, const std::uint8_t* records,
                                      const IID* riid, void** out);
HRESULT proxy_create_resource(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap_properties,
                              D3D12_HEAP_FLAGS heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                              D3D12_RESOURCE_STATES initial_state, const D3D12_CLEAR_VALUE* clear_value,
                              const IID* riid, void** out);
std::uint32_t title_swizzle(const D3D12_RESOURCE_DESC& title_desc);
HRESULT create_sparse_title_texture(ID3D12Device* real, const D3D12_RESOURCE_DESC& title_desc, std::uint64_t va,
                                    REFIID riid, void** out);
void track_title_texture(std::uint64_t va, const D3D12_RESOURCE_DESC& title_desc, ID3D12Resource* resource,
                         bool in_place = false);
bool gpu_view_pool_backed(std::uint64_t va, std::uint64_t size);
HRESULT create_in_place_title_texture(ID3D12Device* real, const D3D12_RESOURCE_DESC& title_desc, std::uint64_t va,
                                      REFIID riid, void** out);
void register_gpu_texture(std::uint64_t va, ID3D12Resource* resource);
bool texture_view_at_address(DeviceProxy* self, const D3D12_RESOURCE_DESC& title_desc,
                             const D3D12_SHADER_RESOURCE_VIEW_DESC& srv, std::uint64_t va, std::uint64_t handle);
void proxy_buffer_view_at_address(DeviceProxy* self, const D3D12_RESOURCE_DESC* resource_desc,
                                  const std::uint8_t* view, std::uint64_t handle);
HRESULT proxy_register_page_pool(DeviceProxy* /*self*/, std::uint64_t va, std::uint64_t pages, std::uint64_t* out);
HRESULT proxy_create_sampler_x(DeviceProxy* self, const std::uint8_t* x, D3D12_CPU_DESCRIPTOR_HANDLE handle);
HRESULT proxy_create_command_signature(DeviceProxy* self, const D3D12_COMMAND_SIGNATURE_DESC* desc,
                                       ID3D12RootSignature* root, const IID* riid, void** out);
extern std::atomic<PlacedAtVaHandler> g_placed_at_va;
extern std::atomic<TitleVaHandler> g_title_va;
HRESULT proxy_create_committed_resource3(DeviceProxy* self, const D3D12_HEAP_PROPERTIES* heap,
                                         std::uint32_t heap_flags, const D3D12_RESOURCE_DESC* xbox_desc,
                                         std::uint32_t layout, const D3D12_CLEAR_VALUE* clear, std::uint64_t session,
                                         std::uint32_t castable_count, const DXGI_FORMAT* castable, const IID* riid,
                                         void** out);

void** get_vtable();
DeviceProxy* struct_return_call(DeviceProxy* rcx, std::uint64_t rdx, const std::uint64_t (&words)[4], void** ret,
                                std::uint64_t (&args)[3], bool& xbox_order);
void note_struct_return_order(unsigned slot, bool xbox_order);
HRESULT proxy_create_placed_resource_x(DeviceProxy* self, void* va, const D3D12_RESOURCE_DESC* xbox_desc,
                                       std::uint32_t state, const IID* riid, void** out);
unsigned detect_slot_count(ID3D12Device* real);
}  // namespace xsd
}  // namespace rt::d3d12_xs
