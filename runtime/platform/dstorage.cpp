// Xbox DirectStorage for a mapped title: DStorageGetFactory and the IDStorageFactoryX2 / IDStorageQueueX2 /
// IDStorageFileX / IDStorageStatusArrayX objects of the console API (dstorage_xs_abi.h).
//
// Served as dstorage_xs.dll, xcrdapi.dll and dstorage.dll!DStorageGetFactory; docs/directstorage.md has the evidence
// for those names, the console ABI and what each method does here. In short:
//   - OpenFile maps a GAME: path as the title's own reads are mapped (rt::fs::resolve_read, file_system.cpp: the
//     overlay first, then the package) and opens it with an os::Reader: reads at offsets from any thread, no shared
//     position and no lock (natively no larp handle either, whose reads take a lock per handle).
//   - Reads run on a pool of reader threads (pread), or natively through io_uring (BOOTYTRAP_DSTORAGE_IO=uring,
//     os/io_ring.h), when the pool threads only decode.
//   - Each queue has one worker thread that runs its submitted entries in order: a request reads a file range or
//     copies a memory range into the destination, a status entry, fence signal or event runs when every entry before
//     it has. Completion is therefore in queue order, as the API guarantees.
//   - zlib, BCPack, swizzle and physical-page requests fail with E_NOTIMPL for now (later PRs: they become stages
//     between execute_request's read and its destination write).
// Nothing here goes online or touches the GPU.
#include "os/win32_types.h"
#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <list>
#include <d3d12.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <functional>
#include <new>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "os/fault.h"
#include "platform/dstorage_memory.h"
#include "platform/dstorage_xs_abi.h"
#include <libdeflate.h>
#include "diag/dstorage_trace.h"
#include "diag/bvh_probe.h"
#include "core/overlay_stats.h"
#include "diag/diag_log.h"
#include "diag/pool_access.h"
#include "memory/pool_writes.h"
#include "platform/bcpack.h"
#include "platform/virtual_reads.h"
#include "diag/copy_ledger.h"
#include "memory/write_tracker.h"
#include "core/shims.h"
#include "core/log.h"
#include "core/switches.h"
#include "os/file.h"
#include "os/handle.h"
#include "os/io_ring.h"
#include "os/process.h"
#include "platform/file_system.h"
#include "os/thread.h"
#include "diag/tracy.h"

using namespace dsx;

namespace rt::dstorage {
using PagesIo = bool (*)(const ULONG_PTR* pages, std::size_t offset, void* data, std::size_t size, bool write);
void set_pages_io(PagesIo io);
using VaWritten = void (*)(std::uint64_t va, std::size_t size);
void set_va_written(VaWritten written);
using VaWrite = bool (*)(std::uint64_t va, const void* data, std::size_t size);
void set_va_write(VaWrite write);
// BOOTYTRAP_FILL_CHECK: whether queue slot 31 maps any page of [va, va + size) for the GPU (set by main)
using GpuViewMapped = bool (*)(std::uint64_t va, std::size_t size);
void set_gpu_view_mapped(GpuViewMapped mapped);
using GpuViewDiffers = std::uint64_t (*)(std::uint64_t va, std::size_t size);
void set_gpu_view_differs(GpuViewDiffers differs);
}  // namespace rt::dstorage

namespace {

// Physical-page I/O for requests whose destination or source is a page array (rt::xmem::pages_io, set by main).
std::atomic<rt::dstorage::PagesIo> g_pages_io{nullptr};
// Told about every memory-destination write (rt::xmem::note_va_written, set by main): the D3D12 layer's copies of the
// pages written must follow
std::atomic<rt::dstorage::VaWritten> g_va_written{nullptr};
// Writes through XMem's own view of title pages, announcing them (rt::xmem::va_write, set by main)
std::atomic<rt::dstorage::VaWrite> g_va_write{nullptr};
std::atomic<rt::dstorage::GpuViewMapped> g_gpu_view_mapped{nullptr};
std::atomic<rt::dstorage::GpuViewDiffers> g_gpu_view_differs{nullptr};

// A request owns its title-memory ranges from EnqueueRequest until the worker has
// finished accessing them. The pager consults this without taking a queue lock.
struct MemoryRange {
    std::uint64_t va = 0;
    std::size_t bytes = 0;

    bool overlaps(MemoryRange other) const {
        if (!bytes || !other.bytes) return false;
        return va <= other.va ? other.va - va < bytes : va - other.va < other.bytes;
    }
};

struct MemoryRequests {
    std::mutex mutex;
    MemoryRange tracked;
    std::uint64_t next = 0;
    std::unordered_map<std::uint64_t, std::array<MemoryRange, 2>> pending;
};

std::atomic<MemoryRequests*> g_memory_requests{nullptr};

std::uint64_t track_request(const DSTORAGE_REQUEST& request) {
    auto* state = g_memory_requests.load(std::memory_order_acquire);
    if (!state) return 0;
    const auto flags = request.Options.AsUINT64;
    std::array<MemoryRange, 2> ranges{};
    if (!(flags & options::kDestinationPages) && request.Destination)
        ranges[0] = {reinterpret_cast<std::uint64_t>(request.Destination), request.DestinationSize};
    if (options::source_type(flags) == DSTORAGE_REQUEST_SOURCE_MEMORY && !(flags & options::kSourcePages) &&
        request.Source)
        ranges[1] = {reinterpret_cast<std::uint64_t>(request.Source), request.SourceSize};

    if (!state->tracked.overlaps(ranges[0]) && !state->tracked.overlaps(ranges[1])) return 0;
    std::lock_guard lock(state->mutex);
    const auto id = ++state->next;
    state->pending.emplace(id, ranges);
    return id;
}

void untrack_request(std::uint64_t id) {
    if (!id) return;
    auto* state = g_memory_requests.load(std::memory_order_acquire);
    std::lock_guard lock(state->mutex);
    state->pending.erase(id);
}

// ---- Logging ------------------------------------------------------------------------------------------------------

// Process-lifetime state is allocated once and never freed: a worker thread may still run while statics are destroyed
// at exit.
std::mutex& log_mutex() {
    static auto* m = new std::mutex;
    return *m;
}

void log_once(const std::string& key, const std::string& line) { bootytrap::log::once("dstorage", key, line); }

std::string guid_text(const GUID& g) {
    char b[48];
    std::snprintf(b, sizeof b, "{%08lx-%04x-%04x-%02x%02x-%02x%02x%02x%02x%02x%02x}",
                  static_cast<unsigned long>(g.Data1), g.Data2, g.Data3,
                  g.Data4[0], g.Data4[1], g.Data4[2], g.Data4[3], g.Data4[4], g.Data4[5], g.Data4[6], g.Data4[7]);
    return b;
}

bool same_guid(const GUID& a, const GUID& b) { return std::memcmp(&a, &b, sizeof(GUID)) == 0; }

std::string hr_text(HRESULT hr) {
    char b[16];
    std::snprintf(b, sizeof b, "0x%08lx", static_cast<unsigned long>(hr));
    return b;
}

// ---- Interface ids ------------------------------------------------------------------------------------------------
//
// The X interfaces' ids are not public. A creating call (DStorageGetFactory, CreateQueue*, OpenFile,
// CreateStatusArray) accepts an id it has not seen for the kind of object it hands out and logs it the first time, so
// the first boot records the console's ids. It refuses an id seen for another kind, a PC DirectStorage id of another
// shape, and the system COM interfaces (IMarshal, IAgileObject, ...), which a DirectStorage object never implements.
// QueryInterface is stricter (docs/d3d12_vulkan.md: an unknown id is E_NOINTERFACE): it accepts IUnknown, the
// declared ids (dstorage_xs_abi.h) and the ids a creating call accepted for that kind, and logs anything else. This is
// a policy, not a fact; it lives here so a measured id list can replace it.

enum class Kind { Factory, Queue, File, StatusArray };

const char* kind_name(Kind k) {
    switch (k) {
        case Kind::Factory: return "factory";
        case Kind::Queue: return "queue";
        case Kind::File: return "file";
        case Kind::StatusArray: return "status array";
    }
    return "?";
}

// System interfaces: the COM base range {xxxxxxxx-0000-0000-C000-000000000046} (IClassFactory, IMarshal,
// IStdMarshalInfo, IExternalConnection, IMultiQI, IClientSecurity, IServerSecurity, IRpcOptions, IMarshal2,
// IWeakReferenceSource, IDispatch, IPersist, ...) and these others.
constexpr GUID kSystemInterfaceIds[] = {
    {0x94ea2b94, 0xe9cc, 0x49e0, {0xc0, 0xff, 0xee, 0x64, 0xca, 0x8f, 0x5b, 0x90}},  // IAgileObject
    {0xecc8691b, 0xc1db, 0x4dc0, {0x85, 0x5e, 0x65, 0xf6, 0xc5, 0x51, 0xaf, 0x49}},  // INoMarshal
    {0x1c733a30, 0x2a1c, 0x11ce, {0xad, 0xe5, 0x00, 0xaa, 0x00, 0x44, 0x77, 0x3d}},  // ICallFactory
    {0xaf86e2e0, 0xb12d, 0x4c6a, {0x9c, 0x5a, 0xd7, 0xaa, 0x65, 0x10, 0x1e, 0x90}},  // IInspectable
    {0xdf0b3d60, 0x548f, 0x101b, {0x8e, 0x65, 0x08, 0x00, 0x2b, 0x2b, 0xd1, 0x19}},  // ISupportErrorInfo
    {0xb196b283, 0xbab4, 0x101a, {0xb6, 0x9c, 0x00, 0xaa, 0x00, 0x34, 0x1d, 0x07}},  // IProvideClassInfo
    {0xb196b284, 0xbab4, 0x101a, {0xb6, 0x9c, 0x00, 0xaa, 0x00, 0x34, 0x1d, 0x07}},  // IConnectionPointContainer
    {0xfc4801a3, 0x2ba9, 0x11cf, {0xa2, 0x29, 0x00, 0xaa, 0x00, 0x3d, 0x73, 0x52}},  // IObjectWithSite
};

bool system_interface(const GUID& g) {
    static const uint8_t kComBase[8] = {0xc0, 0, 0, 0, 0, 0, 0, 0x46};
    if (g.Data2 == 0 && g.Data3 == 0 && std::memcmp(g.Data4, kComBase, 8) == 0) return true;
    for (const GUID& s : kSystemInterfaceIds)
        if (same_guid(g, s)) return true;
    return false;
}

// The ids declared for a kind: the PC IDStorageStatusArray id, whose interface has the console one's shape (console
// D3D12 binaries reuse the PC SDK's ids). No other X interface id is known.
bool declared(const GUID& g, Kind kind) {
    for (const GUID& id : kStatusArrayIds)
        if (same_guid(g, id)) return kind == Kind::StatusArray;
    return false;
}

bool declared_for_any(const GUID& g) {
    for (const GUID& id : kStatusArrayIds)
        if (same_guid(g, id)) return true;
    return false;
}

class IidPolicy {
public:
    bool accept_creating(REFIID riid, Kind kind, const char* caller) {
        if (same_guid(riid, __uuidof(IUnknown)) || declared(riid, kind)) return true;
        if (system_interface(riid)) return refuse(riid, caller, "a system COM interface");
        if (declared_for_any(riid)) return refuse(riid, caller, "an id declared for another kind of object");
        for (const GUID& pc : kPcInterfaceIds)
            if (same_guid(riid, pc))
                return refuse(riid, caller, "a PC DirectStorage interface; only the console ABI is served");
        std::lock_guard lock(mutex_);
        for (const auto& [id, k] : learned_)
            if (same_guid(id, riid)) {
                if (k == kind) return true;
                return refuse(riid, caller, std::string("seen before as a ") + kind_name(k) + " interface");
            }
        learned_.push_back({riid, kind});
        log_once("learn" + guid_text(riid), std::string(caller) + " asked for " + guid_text(riid) + ": serving the " +
                                                kind_name(kind) + " interface");
        return true;
    }

    bool accept_query(REFIID riid, Kind kind, const char* caller) {
        if (same_guid(riid, __uuidof(IUnknown)) || declared(riid, kind)) return true;
        {
            std::lock_guard lock(mutex_);
            for (const auto& [id, k] : learned_)
                if (same_guid(id, riid) && k == kind) return true;
        }
        return refuse(riid, caller, std::string("not an id a ") + kind_name(kind) + " was created with");
    }

private:
    static bool refuse(REFIID riid, const char* caller, const std::string& why) {
        log_once(std::string("refuse") + caller + guid_text(riid),
                 std::string(caller) + " asked for " + guid_text(riid) + ": " + why + " (E_NOINTERFACE)");
        return false;
    }

    std::mutex mutex_;
    std::vector<std::pair<GUID, Kind>> learned_;
};

IidPolicy& iid_policy() {
    static auto* p = new IidPolicy;
    return *p;
}

// A bad argument to a factory or queue method, logged once per method and kind: a wrong vtable guess for the console
// interfaces would show up here first, as arguments that make no sense for the method.
HRESULT bad_call(const char* method, HRESULT hr, const char* what) {
    log_once(std::string("bad") + method + what,
             std::string(method) + ": " + what + " (" + hr_text(hr) +
                 "; logged once; a wrong vtable slot guess would show up like this)");
    return hr;
}

// ---- Statistics (IDStorageFactoryX1::GetStats) --------------------------------------------------------------------

struct Stats {
    std::mutex mutex;
    DSTORAGE_STATS s{};
    std::array<std::atomic<uint32_t>, 4> pending{};
    uint32_t live_queues = 0;  // all priorities; SetStagingBufferSize is refused while queues or files exist
};

Stats& stats() {
    static auto* s = new Stats;
    return *s;
}

DSTORAGE_PRIORITY_STATS& priority_stats(DSTORAGE_STATS& s, DSTORAGE_PRIORITY p) {
    switch (p) {
        case DSTORAGE_PRIORITY_LOW: return s.LowPriorityStats;
        case DSTORAGE_PRIORITY_HIGH: return s.HighPriorityStats;
        case DSTORAGE_PRIORITY_REALTIME: return s.RealtimePriorityStats;
        default: return s.NormalPriorityStats;
    }
}

void count_error() {
    std::lock_guard lock(stats().mutex);
    ++stats().s.ErrorCount;
}

// ---- Live objects ---------------------------------------------------------------------------------------------------
//
// A request names its file and a status entry its array by pointer. Only objects this shim made and that are still
// alive are used; anything else is an error in the request, never a call through a stranger's vtable.

std::mutex& live_mutex() {
    static auto* m = new std::mutex;
    return *m;
}
// One set per kind, so a status array passed as a file (or the other way round) is not found.
std::unordered_set<const void*>& live_files() {
    static auto* s = new std::unordered_set<const void*>;
    return *s;
}
std::unordered_set<const void*>& live_status_arrays() {
    static auto* s = new std::unordered_set<const void*>;
    return *s;
}

// AddRef only if the count has not reached zero (an object being released is not revived).
bool add_ref_if_live(std::atomic<ULONG>& refs) {
    ULONG r = refs.load();
    while (r != 0)
        if (refs.compare_exchange_weak(r, r + 1)) return true;
    return false;
}

// ---- Status arrays ------------------------------------------------------------------------------------------------

class StatusArray final : public IDStorageStatusArrayX {
public:
    StatusArray(uint32_t capacity, std::unique_ptr<std::atomic<HRESULT>[]> entries)
        : capacity_(capacity), entries_(std::move(entries)) {
        for (uint32_t i = 0; i < capacity_; ++i) entries_[i].store(S_OK, std::memory_order_relaxed);
        std::lock_guard lock(live_mutex());
        live_status_arrays().insert(static_cast<IDStorageStatusArrayX*>(this));
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (!iid_policy().accept_query(riid, Kind::StatusArray, "IDStorageStatusArrayX::QueryInterface"))
            return E_NOINTERFACE;
        AddRef();
        *ppv = static_cast<IDStorageStatusArrayX*>(this);
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r;
        {
            std::lock_guard lock(live_mutex());
            r = --refs_;
            if (r == 0) live_status_arrays().erase(static_cast<IDStorageStatusArrayX*>(this));
        }
        if (r == 0) delete this;
        return r;
    }

    // IsComplete is GetHResult(index) != E_PENDING (the reference says so); an index past the array is not pending.
    bool STDMETHODCALLTYPE IsComplete(UINT32 index) override { return GetHResult(index) != E_PENDING; }
    HRESULT STDMETHODCALLTYPE GetHResult(UINT32 index) override {
        if (index >= capacity_) return E_DSTORAGE_INDEX_BOUND;
        return entries_[index].load(std::memory_order_acquire);
    }

    uint32_t capacity() const { return capacity_; }
    void set_pending(uint32_t index) { entries_[index].store(E_PENDING, std::memory_order_release); }
    void complete(uint32_t index, HRESULT hr) { entries_[index].store(hr, std::memory_order_release); }
    std::atomic<ULONG>& refs() { return refs_; }

private:
    std::atomic<ULONG> refs_{1};
    const uint32_t capacity_;
    std::unique_ptr<std::atomic<HRESULT>[]> entries_;
};

// ---- Files --------------------------------------------------------------------------------------------------------

HANDLE open_for_title(const WCHAR* path);  // the title's own CreateFileW (the factory, below)

// Inflated zlib requests (BOOTYTRAP_DSTORAGE_CACHE_MB): the title streams the same assets out and in again (aiming
// at a weapon: 98% of the zlib requests repeats, test109), which the console inflates in hardware; here a repeat is a
// copy. Keyed by the file's path, offset and both sizes; least recently used out past the budget.
class InflateCache {
public:
    static constexpr std::uint32_t kMaxEntry = 16u << 20;
    struct Key {
        std::uint64_t file;
        std::uint64_t offset;
        std::uint32_t source, size;
        bool operator==(const Key&) const = default;
    };
    using Data = std::shared_ptr<const std::vector<std::uint8_t>>;

    static bool on() {
        static const bool enabled = budget() > 0;
        return enabled;
    }
    static InflateCache& get() {
        static InflateCache* cache = new InflateCache;  // never destroyed: readers may run while the process exits
        return *cache;
    }
    Data find(const Key& k) {
        std::lock_guard lock(mutex_);
        const auto it = map_.find(k);
        if (it == map_.end()) return nullptr;
        lru_.splice(lru_.begin(), lru_, it->second.lru);
        static auto& hits = bootytrap::stats::named("ds.cache.hits");
        static auto& hit_bytes = bootytrap::stats::named("ds.cache.hit_bytes");
        hits.fetch_add(1, std::memory_order_relaxed);
        hit_bytes.fetch_add(k.size, std::memory_order_relaxed);
        return it->second.data;
    }
    void put(const Key& k, const std::uint8_t* bytes, std::uint32_t size) {
        put(k, std::vector<std::uint8_t>(bytes, bytes + size));
    }
    void put(const Key& k, std::vector<std::uint8_t>&& bytes) {
        const std::uint32_t size = std::uint32_t(bytes.size());
        auto data = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
        std::lock_guard lock(mutex_);
        if (map_.count(k)) return;
        while (bytes_ + size > budget() && !lru_.empty()) {
            const auto old = map_.find(lru_.back());
            bytes_ -= old->second.data->size();
            map_.erase(old);
            lru_.pop_back();
        }
        lru_.push_front(k);
        map_.emplace(k, Entry{std::move(data), lru_.begin()});
        bytes_ += size;
    }

private:
    struct Hash {
        std::size_t operator()(const Key& k) const {
            return std::size_t(k.file ^ (k.offset * 0x9E3779B97F4A7C15ull) ^ (std::uint64_t(k.size) << 32 | k.source));
        }
    };
    struct Entry {
        Data data;
        std::list<Key>::iterator lru;
    };
    static std::uint64_t budget() {
        static const std::uint64_t b = std::uint64_t(bootytrap::sw::get(bootytrap::sw::DSTORAGE_CACHE_MB)) << 20;
        return b;
    }
    std::mutex mutex_;
    std::unordered_map<Key, Entry, Hash> map_;
    std::list<Key> lru_;
    std::uint64_t bytes_ = 0;
};

class File final : public IDStorageFileX {
public:
    // `path` is the title's; the reader is open on the host file it names. The size is read once at open, not per
    // request: the game's archives do not change while it runs.
    File(rt::os::wstring path) : path_(std::move(path)) {
        {
            std::lock_guard lock(live_mutex());
            live_files().insert(static_cast<IDStorageFileX*>(this));
        }
        std::lock_guard lock(stats().mutex);
        auto& s = stats().s;
        ++s.CurrentOpenFileCount;
        ++s.CumulativeOpenFileCount;
        s.MaxOpenFileCount = std::max(s.MaxOpenFileCount, s.CurrentOpenFileCount);
    }
    ~File() {
        Close();
        std::lock_guard lock(stats().mutex);
        --stats().s.CurrentOpenFileCount;
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (!iid_policy().accept_query(riid, Kind::File, "IDStorageFileX::QueryInterface")) return E_NOINTERFACE;
        AddRef();
        *ppv = static_cast<IDStorageFileX*>(this);
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r;
        {
            std::lock_guard lock(live_mutex());
            r = --refs_;
            if (r == 0) live_files().erase(static_cast<IDStorageFileX*>(this));
        }
        if (r == 0) delete this;
        return r;
    }

    // Waits for the submitted requests that read this file, then closes the handle. A request submitted later fails
    // with E_DSTORAGE_FILE_NOT_OPEN. Waiting only for submitted requests keeps a Close from blocking forever on a
    // request that sits unsubmitted in a queue with auto-submit disabled.
    void STDMETHODCALLTYPE Close() override {
        std::unique_lock lock(mutex_);
        closed_ = true;
        idle_.wait(lock, [&] { return pending_ == 0; });
        reader_.close();
    }

    // A new handle the caller closes (GENERIC_READ, FILE_SHARE_READ, as the reference describes it): the title's own
    // CreateFileW on its path, a handle of its own with its own position (the reader has none to share).
    HANDLE STDMETHODCALLTYPE GetHandle() override {
        {
            std::lock_guard lock(mutex_);
            if (closed_ || !reader_.is_open()) {
                rt::os::set_last_error(ERROR_INVALID_HANDLE);
                return INVALID_HANDLE_VALUE;
            }
        }
        return open_for_title(path_.c_str());
    }

    // Opens the reader on the host file; false with the Win32 error in `error`.
    bool open(const std::filesystem::path& host, std::uint32_t& error) {
        if (reader_.open(host, bootytrap::sw::get(bootytrap::sw::DSTORAGE_RANDOM_READS))) return true;
        error = reader_.error();
        return false;
    }

    // Called when a request naming this file is submitted. False once the file is closed.
    bool add_pending() {
        std::lock_guard lock(mutex_);
        if (closed_) return false;
        ++pending_;
        return true;
    }
    void finish_pending() {
        std::lock_guard lock(mutex_);
        if (--pending_ == 0) idle_.notify_all();
    }
    // Valid while the caller holds a pending count: Close does not close the reader before it drops to zero.
    const rt::os::Reader& reader() const { return reader_; }
    uint64_t size() const { return reader_.size(); }  // UINT64_MAX when unknown
    const rt::os::wstring& path() const { return path_; }
    // The path's hash: the inflate cache's file key (the archives do not change while the game runs)
    std::uint64_t path_key() const { return path_key_; }
    std::atomic<ULONG>& refs() { return refs_; }

private:
    std::atomic<ULONG> refs_{1};
    std::mutex mutex_;
    std::condition_variable idle_;
    rt::os::Reader reader_;
    const rt::os::wstring path_;
    const std::uint64_t path_key_ = [this] {
        std::uint64_t h = 0xcbf29ce484222325ull;
        for (const auto c : path_) h = (h ^ std::uint64_t(c)) * 0x100000001b3ull;
        return h;
    }();
    uint32_t pending_ = 0;
    bool closed_ = false;
};

StatusArray* live_status_array(IDStorageStatusArrayX* p) {
    std::lock_guard lock(live_mutex());
    if (!p || !live_status_arrays().count(p)) return nullptr;
    auto* a = static_cast<StatusArray*>(p);
    return add_ref_if_live(a->refs()) ? a : nullptr;
}

File* live_file(IDStorageFileX* p) {
    std::lock_guard lock(live_mutex());
    if (!p || !live_files().count(p)) return nullptr;
    auto* f = static_cast<File*>(p);
    return add_ref_if_live(f->refs()) ? f : nullptr;
}

// ---- Reads --------------------------------------------------------------------------------------------------------

// memmove that turns an access violation into an error instead of ending the process.
bool guarded_move(void* destination, const void* source, size_t size) {
    return rt::os::fault::copy(destination, source, size);
}

// Reads one byte of every page of the range. A page that XMem is remapping faults into its remap handler, which waits
// for the remap and resumes. False when a page is really not mapped.
bool touch_pages(const void* start, size_t size) {
    return rt::os::fault::guarded([&] {
        const auto* p = static_cast<const volatile uint8_t*>(start);
        const size_t to_next_page = 0x1000 - (reinterpret_cast<uintptr_t>(start) & 0xfff);
        if (size) (void)p[0];
        for (size_t i = to_next_page; i < size; i += 0x1000) (void)p[i];
    });
}

// Reads exactly "size" bytes at "offset" of a file into "destination".
HRESULT read_file_range_untimed(const rt::os::Reader& file, uint64_t offset, void* destination, uint32_t size);
// DEBUG (census): time in file reads, including the size check before them
void note_read(std::int64_t ns) {
    static auto& reads = bootytrap::stats::named("ds.reads");
    static auto& read_ns = bootytrap::stats::named("ds.read_ns");
    reads.fetch_add(1, std::memory_order_relaxed);
    read_ns.fetch_add(ns, std::memory_order_relaxed);
}
HRESULT read_file_range(const rt::os::Reader& file, uint64_t offset, void* destination, uint32_t size) {
    const std::int64_t t0 = bootytrap::stats::now_ns();
    const HRESULT hr = read_file_range_untimed(file, offset, destination, size);
    note_read(bootytrap::stats::now_ns() - t0);
    return hr;
}

// A worker's write into title memory, for the census (vk_census.h): its page faults and user and kernel CPU time, to
// tell slow memory from faults from waiting (the wall time is ds.write.copy_ns / ds.decode_ns)
struct WriteUsage {
#if !defined(_WIN32)
    rusage before{};
    WriteUsage() { getrusage(RUSAGE_THREAD, &before); }
    ~WriteUsage() {
        rusage after{};
        getrusage(RUSAGE_THREAD, &after);
        static auto& faults = bootytrap::stats::named("ds.write.minflt");
        static auto& user = bootytrap::stats::named("ds.write.user_ns");
        static auto& sys = bootytrap::stats::named("ds.write.sys_ns");
        static auto& wall = bootytrap::stats::named("ds.write.wall_ns");
        const auto ns = [](const timeval& a, const timeval& b) {
            return (std::int64_t(b.tv_sec) - a.tv_sec) * 1'000'000'000 + (std::int64_t(b.tv_usec) - a.tv_usec) * 1000;
        };
        faults.fetch_add(after.ru_minflt - before.ru_minflt, std::memory_order_relaxed);
        user.fetch_add(ns(before.ru_utime, after.ru_utime), std::memory_order_relaxed);
        sys.fetch_add(ns(before.ru_stime, after.ru_stime), std::memory_order_relaxed);
        wall.fetch_add(bootytrap::stats::now_ns() - t0, std::memory_order_relaxed);
    }
#endif
    const std::int64_t t0 = bootytrap::stats::now_ns();
};

// Opens the guards on a range before it is written: a read from the kernel, which a guarded page would refuse with no
// fault the runtime sees (memory/write_tracker.h), and the workers' own copies and inflates, which would otherwise
// fault once per guarded 4 KiB page (aiming: ~20 faults a request, most of a request's time, test111)
void open_for_kernel_write(void* destination, size_t size) {
    static auto& opened = bootytrap::stats::named("ds.write.opened");
    opened.fetch_add(std::int64_t(bootytrap::write_tracker::prepare_write(destination, size)), std::memory_order_relaxed);
    bootytrap::copy_ledger::unguard(destination, size);
    bootytrap::pool_access::unguard(destination, size);
    static auto& pool_opened = bootytrap::stats::named("ds.write.pool_opened");
    pool_opened.fetch_add(std::int64_t(bootytrap::pool_writes::open_for_write(destination, size)),
                          std::memory_order_relaxed);
}

HRESULT read_file_range_untimed(const rt::os::Reader& file, uint64_t offset, void* destination, uint32_t size) {
    switch (bootytrap::virtual_reads::read(offset, destination, size, guarded_move)) {
        case bootytrap::virtual_reads::Result::NotVirtual: break;
        case bootytrap::virtual_reads::Result::Ok: return S_OK;
        case bootytrap::virtual_reads::Result::Unmapped: return E_DSTORAGE_END_OF_FILE;
        case bootytrap::virtual_reads::Result::Fault: return E_DSTORAGE_ACCESS_VIOLATION;
    }
    const uint64_t file_size = file.size();
    if (file_size != UINT64_MAX && (offset > file_size || size > file_size - offset)) return E_DSTORAGE_END_OF_FILE;
    auto* out = static_cast<uint8_t*>(destination);
    uint32_t done = 0;
    int retries = 0;
    while (done < size) {
        const rt::os::Reader::Result r = file.read_at(offset + done, out + done, size - done);
        switch (r.status) {
            case rt::os::Reader::Status::ok: done += r.bytes; break;
            case rt::os::Reader::Status::end_of_file: return E_DSTORAGE_END_OF_FILE;  // shrank since the size check
            case rt::os::Reader::Status::access:
                // A destination page XMem is remapping fails the kernel's write with no fault for remap_fault to
                // catch (run pad6: the title asserted at +0x9dfc18 on the access violation). Wait the remap out and
                // read again.
                if (retries++ < 8 && touch_pages(out + done, size - done)) {
                    open_for_kernel_write(out + done, size - done);
                    break;
                }
                return E_DSTORAGE_ACCESS_VIOLATION;
            case rt::os::Reader::Status::failed: return HRESULT_FROM_WIN32(r.error);
        }
    }
    return S_OK;
}

// ---- Buffers ------------------------------------------------------------------------------------------------------
//
// A compressed source or a decoded result lives in one of these between the read and the destination write. They are
// handed between requests instead of allocated per request: a fresh multi-MiB block every request was paid again as
// page faults on its first touch. Up to kKept stay around; a buffer over kKeptBytes is freed after use.
class BufferPool {
public:
    struct Buffer {
        std::unique_ptr<uint8_t[]> bytes;
        size_t capacity = 0;
    };
    Buffer take(size_t size) {
        {
            std::lock_guard lock(mutex_);
            for (auto it = free_.begin(); it != free_.end(); ++it)
                if (it->capacity >= size) {
                    Buffer b = std::move(*it);
                    free_.erase(it);
                    return b;
                }
        }
        Buffer b;
        b.bytes.reset(new (std::nothrow) uint8_t[std::max<size_t>(size, 1)]);
        b.capacity = b.bytes ? std::max<size_t>(size, 1) : 0;
        return b;
    }
    void give(Buffer&& b) {
        if (!b.bytes || b.capacity > kKeptBytes) return;
        std::lock_guard lock(mutex_);
        if (free_.size() >= kKept) return;
        free_.push_back(std::move(b));
    }

private:
    static constexpr size_t kKept = 64;
    static constexpr size_t kKeptBytes = 64u << 20;
    std::mutex mutex_;
    std::vector<Buffer> free_;
};

BufferPool& buffers() {
    static auto* pool = new BufferPool;  // never destroyed: reader threads may still run at exit
    return *pool;
}

// A pooled buffer for one request's bytes, given back when it goes out of scope.
class Bytes {
public:
    Bytes() = default;
    explicit Bytes(size_t size) : buffer_(buffers().take(size)), size_(buffer_.bytes ? size : 0) {}
    Bytes(Bytes&& o) noexcept : buffer_(std::move(o.buffer_)), size_(std::exchange(o.size_, 0)) {}
    Bytes& operator=(Bytes&& o) noexcept {
        if (this != &o) {
            buffers().give(std::move(buffer_));
            buffer_ = std::move(o.buffer_);
            size_ = std::exchange(o.size_, 0);
        }
        return *this;
    }
    ~Bytes() { buffers().give(std::move(buffer_)); }
    uint8_t* data() const { return buffer_.bytes.get(); }
    size_t size() const { return size_; }
    explicit operator bool() const { return buffer_.bytes != nullptr; }

private:
    BufferPool::Buffer buffer_;
    size_t size_ = 0;
};

// A request's file range already read (by io_uring), handed to the part that decodes and writes: `bytes` for a source
// read into a buffer, nothing for a plain request read straight into its destination.
struct Preread {
    Bytes bytes;
};

// ---- The reader pool ------------------------------------------------------------------------------------------------
//
// The threads every queue's requests run on, so reads overlap (one queue read synchronously, one request at a time, and
// the title's boot took ~10x as long as on hardware; VIctory measured ~10 busy readers). run(n, f) calls f(0..n-1) on
// the pool and the calling thread and returns when all have returned.
constexpr size_t kParallelBatch = 64;
// With io_uring a queue's requests in flight are mostly reads waiting on the disk, not threads: the ring's depth.
constexpr size_t kParallelReads = 256;
// BOOTYTRAP_DSTORAGE_READERS: the pool's threads (default 24). They read and decode; a thread waiting on the disk
// decodes nothing, and the disk only sees as many reads in flight as there are threads.
inline unsigned reader_threads() {
    static const unsigned n = static_cast<unsigned>(
        std::clamp<std::uint64_t>(bootytrap::sw::get(bootytrap::sw::DSTORAGE_READERS), 1, 64));
    return n;
}

class ReaderPool {
public:
    ReaderPool() {
        for (unsigned i = 0; i < reader_threads(); ++i)
            threads_.emplace_back([this] {
                rt::os::name_this_thread("bt-ds-read");
#if !defined(_WIN32)
                static const int nice = int(std::min<std::uint64_t>(bootytrap::sw::get(bootytrap::sw::DSTORAGE_NICE), 19));
                if (nice > 0) setpriority(PRIO_PROCESS, pid_t(syscall(SYS_gettid)), nice);
#endif
                loop();
            });
    }

    // Runs `task` on a pool thread and returns at once (a queue's requests: see Queue::run). Tasks of a higher
    // DirectStorage queue priority go first, in the order posted within a priority: as one FIFO, a cutscene's
    // realtime or high-priority reads waited behind thousands of bulk texture reads (sp618: 27-96 ms average,
    // ~1 s worst, with readers idle half the time; pop-in and characters left in bind pose).
    void post(std::function<void()> task, int priority) {
        const std::size_t level = std::size_t(std::clamp(priority + 1, 0, int(kLevels) - 1));
        {
            std::lock_guard lock(mutex_);
            tasks_[level].push_back(std::move(task));
        }
        wake_.notify_one();
    }

    template <class F> void run(size_t n, F&& f) {
        if (n <= 1) {
            if (n) f(0);
            return;
        }
        Job job;
        job.n = n;
        job.call = [&f](size_t i) { f(i); };
        {
            std::lock_guard lock(mutex_);
            jobs_.push_back(&job);
        }
        wake_.notify_all();
        work(job);
        std::unique_lock lock(mutex_);
        jobs_.erase(std::find(jobs_.begin(), jobs_.end(), &job));  // no pool thread joins it from here on
        done_.wait(lock, [&] { return job.finished == job.n && job.helpers == 0; });
    }

private:
    struct Job {
        size_t n = 0;
        std::function<void(size_t)> call;
        std::atomic<size_t> next{0};
        size_t finished = 0;  // under mutex_
        unsigned helpers = 0;  // pool threads inside work(*this), under mutex_
    };

    void work(Job& job) {
        for (size_t i; (i = job.next.fetch_add(1)) < job.n;) {
            job.call(i);
            std::lock_guard lock(mutex_);
            if (++job.finished == job.n) done_.notify_all();
        }
    }

    void loop() {
        for (;;) {
            Job* job = nullptr;
            std::function<void()> task;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] {
                    for (const auto& level : tasks_)
                        if (!level.empty()) return true;
                    for (Job* j : jobs_)
                        if (j->next.load() < j->n) return (job = j) != nullptr;
                    return false;
                });
                if (!job) {
                    for (std::size_t l = kLevels; l-- > 0;)
                        if (!tasks_[l].empty()) {
                            task = std::move(tasks_[l].front());
                            tasks_[l].pop_front();
                            break;
                        }
                } else {
                    ++job->helpers;
                }
            }
            if (task) {
                task();
                continue;
            }
            work(*job);
            std::lock_guard lock(mutex_);
            --job->helpers;
            done_.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::vector<Job*> jobs_;
    static constexpr std::size_t kLevels = 4;  // DSTORAGE_PRIORITY_LOW..REALTIME (-1..2)
    std::array<std::deque<std::function<void()>>, kLevels> tasks_;
    std::vector<std::thread> threads_;
};

// BOOTYTRAP_DSTORAGE_IO=uring (native): file reads go through io_uring (os/io_ring.h) and the pool only decodes.
// Started on the first queue; false (with a warning) where the kernel refuses, and then the pool reads as before.
bool uring_reads() {
    static const bool on = [] {
        const std::string& io = bootytrap::sw::get(bootytrap::sw::DSTORAGE_IO);
        if (io != "uring") {
            if (io != "pread") BT_WARN("dstorage", "BOOTYTRAP_DSTORAGE_IO=%s is not pread or uring: pread\n",
                                       io.c_str());
            return false;
        }
        const auto depth = unsigned(std::clamp<std::uint64_t>(bootytrap::sw::get(bootytrap::sw::DSTORAGE_IO_DEPTH),
                                                              16, 4096));
        return rt::os::io_ring::start(depth);
    }();
    return on;
}

ReaderPool& reader_pool() {
    static ReaderPool* pool = new ReaderPool;  // never destroyed: its threads live as long as the process
    return *pool;
}

// ---- Queues -------------------------------------------------------------------------------------------------------

struct Entry {
    enum class Type { Request, Status, Signal, Event } type = Type::Request;
    DSTORAGE_REQUEST request{};
    File* file = nullptr;          // a reference, for a file request naming a live file
    bool file_counted = false;     // the file's pending count was raised at submit
    bool cancelled = false;        // CancelRequestsWithTag matched it before it started
    bool counted = false;          // a request the title passed: counted in the statistics when it is submitted
    HRESULT enqueue_error = S_OK;  // found at enqueue: reported when the entry is reached, in order
    StatusArray* status = nullptr;  // a reference
    IDStorageStatusArrayX* status_as_given = nullptr;
    uint32_t index = 0;
    ID3D12Fence* fence = nullptr;  // a reference
    uint64_t value = 0;
    HANDLE event = nullptr;  // a duplicate the entry owns
    std::uint64_t memory_request = 0;
    std::int64_t enqueued_ns = 0;  // DEBUG: EnqueueRequest's time, for the census latency
};

// DEBUG: the census's DirectStorage line (vk_census.h): per request kind the count, decode/read time and bytes, and
// the latency from EnqueueRequest to the request's completion in its queue
namespace ds_census {
inline void note_run(int kind, std::int64_t ns, std::uint64_t bytes) {
    static std::atomic<std::int64_t>* const n[] = {&bootytrap::stats::named("ds.plain.n"),
                                                   &bootytrap::stats::named("ds.zlib.n"),
                                                   &bootytrap::stats::named("ds.bcpack.n"),
                                                   &bootytrap::stats::named("ds.pages.n")};
    static std::atomic<std::int64_t>* const t[] = {&bootytrap::stats::named("ds.plain.ns"),
                                                   &bootytrap::stats::named("ds.zlib.ns"),
                                                   &bootytrap::stats::named("ds.bcpack.ns"),
                                                   &bootytrap::stats::named("ds.pages.ns")};
    static std::atomic<std::int64_t>* const b[] = {&bootytrap::stats::named("ds.plain.bytes"),
                                                   &bootytrap::stats::named("ds.zlib.bytes"),
                                                   &bootytrap::stats::named("ds.bcpack.bytes"),
                                                   &bootytrap::stats::named("ds.pages.bytes")};
    n[kind]->fetch_add(1, std::memory_order_relaxed);
    t[kind]->fetch_add(ns, std::memory_order_relaxed);
    b[kind]->fetch_add(std::int64_t(bytes), std::memory_order_relaxed);
}
inline void note_done(std::int64_t latency_ns, int priority) {
    static std::atomic<std::int64_t>* const per[4][2] = {
        {&bootytrap::stats::named("ds.p0.done"), &bootytrap::stats::named("ds.p0.latency_ns")},
        {&bootytrap::stats::named("ds.p1.done"), &bootytrap::stats::named("ds.p1.latency_ns")},
        {&bootytrap::stats::named("ds.p2.done"), &bootytrap::stats::named("ds.p2.latency_ns")},
        {&bootytrap::stats::named("ds.p3.done"), &bootytrap::stats::named("ds.p3.latency_ns")}};
    const int level = std::clamp(priority + 1, 0, 3);
    per[level][0]->fetch_add(1, std::memory_order_relaxed);
    per[level][1]->fetch_add(latency_ns, std::memory_order_relaxed);
    static auto& done = bootytrap::stats::named("ds.done");
    static auto& total = bootytrap::stats::named("ds.latency_ns");
    static auto& slow = bootytrap::stats::named("ds.slow");  // over 100 ms
    static auto& worst = bootytrap::stats::named("ds.latency_max_ns");  // the census resets it
    done.fetch_add(1, std::memory_order_relaxed);
    total.fetch_add(latency_ns, std::memory_order_relaxed);
    if (latency_ns > 100'000'000) slow.fetch_add(1, std::memory_order_relaxed);
    std::int64_t seen = worst.load(std::memory_order_relaxed);
    while (latency_ns > seen && !worst.compare_exchange_weak(seen, latency_ns, std::memory_order_relaxed)) {
    }
}
}  // namespace ds_census

class Queue final : public IDStorageQueueX2 {
public:
    explicit Queue(const DSTORAGE_QUEUE_DESC1& desc) : desc_(desc) {
        error_event_ = rt::os::handle::create_event(true, false);
        BT_INFO("dstorage", "queue %p: priority %d, capacity %u, source %d, name %s\n", static_cast<void*>(this),
                int(desc.Priority), unsigned(desc.Capacity), int(desc.SourceType),
                desc.Name ? desc.Name : "(none)");
        clear_record_locked();
        std::lock_guard lock(stats().mutex);
        auto& p = priority_stats(stats().s, desc_.Priority);
        ++p.CurrentQueueCount;
        ++p.CumulativeQueueCount;
        p.MaxQueueCount = std::max(p.MaxQueueCount, p.CurrentQueueCount);
        ++stats().live_queues;
    }
    // Separate from the constructor so a failure to start the thread can be reported.
    bool start() {
        if (!error_event_) return false;
        try {
            worker_ = std::thread([this] { rt::os::name_this_thread("bt-dstorage"); run(); });
        } catch (...) {
            return false;
        }
        return true;
    }
    ~Queue() {
        Close();
        if (error_event_) rt::os::handle::close(error_event_);
        std::lock_guard lock(stats().mutex);
        --priority_stats(stats().s, desc_.Priority).CurrentQueueCount;
        --stats().live_queues;
    }

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (!iid_policy().accept_query(riid, Kind::Queue, "IDStorageQueueX::QueryInterface")) return E_NOINTERFACE;
        AddRef();
        *ppv = static_cast<IDStorageQueueX2*>(this);
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    // The last Release closes the queue, which runs everything enqueued first.
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG r = --refs_;
        if (r == 0) delete this;
        return r;
    }

    void STDMETHODCALLTYPE EnqueueRequest(const DSTORAGE_REQUEST* request) override {
        Entry e;
        e.type = Entry::Type::Request;
        if (!request) {
            e.enqueue_error = bad_call("IDStorageQueueX::EnqueueRequest", E_INVALIDARG, "null request");
        } else {
            e.request = *request;  // the title may reuse its structure as soon as this returns
            const uint64_t o = e.request.Options.AsUINT64;
            if (options::source_type(o) == DSTORAGE_REQUEST_SOURCE_FILE &&
                desc_.SourceType == DSTORAGE_REQUEST_SOURCE_FILE && e.request.File) {
                e.file = live_file(e.request.File);
                if (!e.file) e.enqueue_error = E_DSTORAGE_INVALID_FILE_HANDLE;
            }
            e.counted = true;  // TotalRequestCount is "submitted requests" (DSTORAGE_PRIORITY_STATS): see submit_locked
            e.enqueued_ns = bootytrap::stats::now_ns();
            if (SUCCEEDED(e.enqueue_error)) e.memory_request = track_request(e.request);
        }
        enqueue(std::move(e));
    }

    void STDMETHODCALLTYPE EnqueueStatus(IDStorageStatusArrayX* status_array, UINT32 index) override {
        Entry e;
        e.type = Entry::Type::Status;
        e.status_as_given = status_array;
        e.index = index;
        e.status = live_status_array(status_array);
        if (!e.status) {
            e.enqueue_error = E_DSTORAGE_INVALID_STATUS_ARRAY;
        } else if (index >= e.status->capacity()) {
            e.enqueue_error = E_DSTORAGE_INDEX_BOUND;
        } else {
            e.status->set_pending(index);  // polling after this call sees E_PENDING until the entry is reached
        }
        {
            std::lock_guard lock(stats().mutex);
            ++priority_stats(stats().s, desc_.Priority).TotalStatusCount;
        }
        enqueue(std::move(e));
    }

    void STDMETHODCALLTYPE EnqueueSignal(ID3D12Fence* fence, UINT64 value) override {
        Entry e;
        e.type = Entry::Type::Signal;
        e.fence = fence;
        e.value = value;
        if (fence) {
            fence->AddRef();
        } else {
            e.enqueue_error = E_DSTORAGE_INVALID_FENCE;
        }
        {
            std::lock_guard lock(stats().mutex);
            ++priority_stats(stats().s, desc_.Priority).TotalFenceCount;
        }
        enqueue(std::move(e));
    }

    // The handle is duplicated here and the duplicate closed once it has been set (or dropped), so an event the
    // title closes, and whose handle value is then reused for another object, is never the one set.
    void STDMETHODCALLTYPE EnqueueSetEvent(HANDLE handle) override {
        Entry e;
        e.type = Entry::Type::Event;
        if (!handle) {
            e.enqueue_error = bad_call("IDStorageQueueX1::EnqueueSetEvent", HRESULT_FROM_WIN32(ERROR_INVALID_HANDLE),
                                       "null event handle");
        } else if (!(e.event = rt::os::handle::duplicate(handle))) {
            e.enqueue_error = HRESULT_FROM_WIN32(rt::os::last_error());
        }
        enqueue(std::move(e));
    }

    void STDMETHODCALLTYPE Submit() override {
        std::lock_guard lock(mutex_);
        bootytrap::diag::log("DSTORAGE queue %p submit %zu entries", static_cast<void*>(this), entries_.size() - submitted_);
        submit_locked();
    }

    // Marks the requests enqueued before this call that have not started. A cancelled request completes as a success
    // without being read (the overview: the title may no longer use its result).
    void STDMETHODCALLTYPE CancelRequestsWithTag(UINT64 mask, UINT64 value) override {
        std::lock_guard lock(mutex_);
        for (Entry& e : entries_)
            if (e.type == Entry::Type::Request && (e.request.CancellationTag & mask) == value) e.cancelled = true;
    }

    // Submits what is enqueued, waits until the worker has run all of it and stops the worker. Later enqueues are
    // dropped and recorded as E_DSTORAGE_QUEUE_CLOSED.
    void STDMETHODCALLTYPE Close() override {
        std::lock_guard close_lock(close_mutex_);
        {
            std::unique_lock lock(mutex_);
            if (closed_) return;
            closing_ = true;
            submit_locked();
            space_.notify_all();  // an enqueue waiting for space gives up (the queue is closing)
            idle_.wait(lock, [&] { return entries_.empty() && outstanding_ == 0; });
            closed_ = true;
            work_.notify_all();
        }
        if (worker_.joinable()) worker_.join();
    }

    HANDLE STDMETHODCALLTYPE GetErrorEvent() override {
        return error_event_ ? rt::os::handle::duplicate(error_event_) : nullptr;  // the reference: the title closes it
    }

    void STDMETHODCALLTYPE RetrieveErrorRecord(DSTORAGE_ERROR_RECORD* record) override {
        if (!record) {
            bad_call("IDStorageQueueX::RetrieveErrorRecord", E_POINTER, "null record");
            return;
        }
        std::lock_guard lock(error_mutex_);
        *record = record_;
        clear_record_locked();
        if (error_event_) rt::os::handle::reset_event(error_event_);
    }

    void STDMETHODCALLTYPE Query(DSTORAGE_QUEUE_INFO* info) override {
        if (!info) {
            bad_call("IDStorageQueueX::Query", E_POINTER, "null info");
            return;
        }
        DSTORAGE_QUEUE_INFO1 full{};
        Query1(&full);
        info->Desc.SourceType = full.Desc.SourceType;
        info->Desc.Capacity = full.Desc.Capacity;
        info->Desc.Priority = full.Desc.Priority;
        info->Desc.Name = full.Desc.Name;
        info->EmptySlotCount = full.EmptySlotCount;
        info->RequestCountUntilAutoSubmit = full.RequestCountUntilAutoSubmit;
    }

    // An empty queue has capacity - 1 empty slots (one slot tells empty from full). The automatic submit happens when
    // the entries enqueued since the last submit reach half the capacity; with it disabled the count is 0.
    void STDMETHODCALLTYPE Query1(DSTORAGE_QUEUE_INFO1* info) override {
        if (!info) {
            bad_call("IDStorageQueueX2::Query1", E_POINTER, "null info");
            return;
        }
        std::lock_guard lock(mutex_);
        info->Desc = desc_;
        info->EmptySlotCount = static_cast<UINT16>(usable() - used_locked());
        const size_t unsubmitted = entries_.size() - submitted_;
        info->RequestCountUntilAutoSubmit =
            auto_submit() ? static_cast<UINT16>(half() > unsubmitted ? half() - unsubmitted : 0) : 0;
    }

private:
    size_t usable() const { return desc_.Capacity - 1u; }
    size_t half() const { return desc_.Capacity / 2u; }
    bool auto_submit() const { return !desc_.Options.AutoSubmitDisabled; }
    size_t used_locked() const { return entries_.size() + (outstanding_ ? 1 : 0); }

    void enqueue(Entry&& e) {
        {
            std::unique_lock lock(mutex_);
            // A full queue waits for the worker to free a slot. With auto-submit on, half the queue is always
            // submitted by then; with it off, only a Submit from another thread frees one (as the reference warns).
            space_.wait(lock, [&] { return closing_ || used_locked() < usable(); });
            if (!closing_) {
                entries_.push_back(std::move(e));
                if (auto_submit() && entries_.size() - submitted_ >= half()) submit_locked();
                return;
            }
        }
        DSTORAGE_ERROR_FIRST_FAILURE f{};
        f.HResult = E_DSTORAGE_QUEUE_CLOSED;
        describe(e, f);
        record_failure(f);
        log_once("closed", "an entry was enqueued on a closed queue (E_DSTORAGE_QUEUE_CLOSED); it never completes");
        release_references(e);
    }

    void submit_locked() {
        uint32_t requests = 0;
        uint64_t source_bytes = 0, destination_bytes = 0;
        const std::int64_t submitted_at = bootytrap::stats::now_ns();
        for (size_t i = submitted_; i < entries_.size(); ++i) {
            Entry& e = entries_[i];
            if (e.type == Entry::Type::Status) e.enqueued_ns = submitted_at;  // DEBUG: Submit to status completion
            if (e.file) e.file_counted = e.file->add_pending();
            if (e.counted) {
                ++requests;
                source_bytes += e.request.SourceSize;
                destination_bytes += e.request.DestinationSize;
            }
        }
        if (requests) {
            std::lock_guard stats_lock(stats().mutex);
            auto& p = priority_stats(stats().s, desc_.Priority);
            p.TotalRequestCount += requests;
            p.TotalRequestSourceByteCount += source_bytes;
            p.TotalRequestDestinationByteCount += destination_bytes;
        }
        if (entries_.size() > submitted_) {
            submitted_ = entries_.size();
            work_.notify_one();
        }
    }

    // Takes the submitted entries in order. Each request goes to the shared reader pool on its own and completes
    // there (process under process_mutex_), up to kParallelBatch at once per queue; a status, fence or event entry
    // waits until every request before it has completed, then runs here. Requests between two notifications may
    // complete in any order, as DirectStorage allows; a notification never passes a request submitted before it.
    // Until 12-04 a run of up to 64 requests ran as one batch and the next waited for its slowest (a BCPack texture
    // held up the small reads behind it): sp605 averaged 54 ms from enqueue to completion with under 2 of 8 readers
    // busy.
    void run() {
        for (;;) {
            auto e = std::make_shared<Entry>();
            {
                std::unique_lock lock(mutex_);
                work_.wait(lock, [&] { return submitted_ > 0 || closed_; });
                if (submitted_ == 0) return;  // closed and drained
                const bool request = entries_.front().type == Entry::Type::Request;
                {
                    // DEBUG (census): how often and how long this worker waits before handing on an entry; a
                    // notification waits for every request before it, which leaves the readers idle meanwhile
                    static auto& drains = bootytrap::stats::named("ds.notify_drains");
                    static auto& drain_ns = bootytrap::stats::named("ds.notify_wait_ns");
                    static auto& full_ns = bootytrap::stats::named("ds.full_wait_ns");
                    const std::int64_t t0 = bootytrap::stats::now_ns();
                    if (!request) drains.fetch_add(1, std::memory_order_relaxed);
                    const size_t cap = uring_reads() ? kParallelReads : kParallelBatch;
                    drained_.wait(lock, [&] { return request ? outstanding_ < cap : outstanding_ == 0; });
                    (request ? full_ns : drain_ns).fetch_add(bootytrap::stats::now_ns() - t0, std::memory_order_relaxed);
                }
                *e = std::move(entries_.front());
                entries_.pop_front();
                --submitted_;
                ++outstanding_;
            }
            if (e->type == Entry::Type::Request) {
                if (uring_reads() && queue_read(e)) continue;
                reader_pool().post([this, e] {
                    const HRESULT hr = run_request(*e);
                    {
                        std::lock_guard lock(process_mutex_);
                        process(*e, &hr);
                    }
                    release_references(*e);
                    finish_one();  // last: Close (and ~Queue) may go on once it returns
                }, desc_.Priority);
            } else {
                {
                    std::lock_guard lock(process_mutex_);
                    process(*e);
                }
                release_references(*e);
                finish_one();
            }
        }
    }

    void finish_one() {
        std::lock_guard lock(mutex_);
        --outstanding_;
        drained_.notify_all();
        space_.notify_all();
        if (entries_.empty() && outstanding_ == 0) idle_.notify_all();
    }

    // io_uring (uring_reads): the request's file range is read without holding a pool thread, then decoded and written
    // on the pool. Only the common kinds go this way (a plain read into title memory, a zlib or BCPack source, a copy
    // to physical pages); any other request, and one whose read fails or comes back short, takes the synchronous
    // path, which has every check and the retries a guarded or remapped destination needs.
    bool queue_read(const std::shared_ptr<Entry>& e) {
        const DSTORAGE_REQUEST& r = e->request;
        const uint64_t o = r.Options.AsUINT64;
        if (e->cancelled || FAILED(e->enqueue_error) || !e->file || !e->file_counted) return false;
        if (desc_.SourceType != DSTORAGE_REQUEST_SOURCE_FILE || options::source_type(o) != DSTORAGE_REQUEST_SOURCE_FILE)
            return false;
        if ((o & options::kReservedMask) || options::swizzle(o) != 0 || (o & options::kSourcePages)) return false;
        if (r.SourceSize == 0 || r.FileOffset >= bootytrap::virtual_reads::kBase) return false;
        const uint64_t file_size = e->file->size();
        if (file_size == UINT64_MAX || r.FileOffset > file_size || r.SourceSize > file_size - r.FileOffset)
            return false;
        const bool zlib = options::zlib(o), bc = options::bcpack(o) != 0;
        if (zlib && bc) return false;
        auto pre = std::make_shared<Preread>();
        void* out = nullptr;
        if (!zlib && !bc && !(o & options::kDestinationPages)) {  // plain: straight into the title's memory
            if (r.IntermediateSize || r.DestinationSize != r.SourceSize ||
                r.DestinationSize > kMax4kPageDestinationSize || !r.Destination)
                return false;
            open_for_kernel_write(r.Destination, r.SourceSize);
            bootytrap::copy_ledger::note(bootytrap::copy_ledger::kDStorage, r.SourceSize);
            out = r.Destination;
        } else {
            if (r.SourceSize > kMaxRequestBytes) return false;
            pre->bytes = Bytes(r.SourceSize);
            if (!pre->bytes) return false;
            out = pre->bytes.data();
        }
        const std::int64_t t0 = bootytrap::stats::now_ns();
        const int priority = int(desc_.Priority);
        rt::os::io_ring::read(e->file->reader(), r.FileOffset, out, r.SourceSize, priority,
                              [this, e, pre, t0, priority](std::int64_t got) {
                                  note_read(bootytrap::stats::now_ns() - t0);
                                  const bool whole = got == std::int64_t(e->request.SourceSize);
                                  reader_pool().post([this, e, pre, whole] {
                                      const HRESULT hr = run_request(*e, whole ? pre.get() : nullptr);
                                      {
                                          std::lock_guard lock(process_mutex_);
                                          process(*e, &hr);
                                      }
                                      release_references(*e);
                                      finish_one();
                                  }, priority);
                              });
        return true;
    }

    // Runs on the worker. since_notify_ is the first failure since the last status entry or fence signal: the
    // HRESULT a status entry reports.
    // The part of a request that may run on any thread (run() executes a run of requests in parallel): its result.
    // `pre`: its file range was already read (queue_read).
    HRESULT run_request(Entry& e, Preread* pre = nullptr) {
        // A cancelled request is a success whatever else is wrong with it (the GDK: not counted as a failure).
        if (e.cancelled) return S_OK;
        if (FAILED(e.enqueue_error)) return e.enqueue_error;
        // Pending: processing has started and not completed (DSTORAGE_PRIORITY_STATS).
        set_pending(+1);
        const std::int64_t started = bootytrap::stats::now_ns();
        const HRESULT hr = execute_request(e, pre);
        {
            const uint64_t o = e.request.Options.AsUINT64;
            const int kind = options::zlib(o) ? 1
                             : options::bcpack(o) ? 2
                             : (o & (options::kDestinationPages | options::kSourcePages)) ? 3
                                                                                           : 0;
            ds_census::note_run(kind, bootytrap::stats::now_ns() - started, e.request.DestinationSize);
        }
        set_pending(-1);
        if (FAILED(hr)) {  // DEBUG: which requests fail
            BT_DEBUG_FIRST(60, "dstorage", "request failed 0x%08lx: options 0x%016llx source %u bytes "
                                   "destination %u bytes intermediate %u\n", static_cast<unsigned long>(hr),
                                   static_cast<unsigned long long>(e.request.Options.AsUINT64), e.request.SourceSize,
                                   e.request.DestinationSize, e.request.IntermediateSize);
        }
        return hr;
    }

    // On the queue's worker, in submission order. `executed`: a request's result when run_request already ran.
    void process(Entry& e, const HRESULT* executed = nullptr) {
        HRESULT hr = e.enqueue_error;
        switch (e.type) {
            case Entry::Type::Request:
                hr = executed ? *executed : run_request(e);
                if (FAILED(hr))
                    bootytrap::diag::log("DSTORAGE request failed 0x%08lx: options 0x%llx offset 0x%llx source %u dest %u "
                                       "dest-type %llu", static_cast<unsigned long>(hr),
                                       static_cast<unsigned long long>(e.request.Options.AsUINT64),
                                       static_cast<unsigned long long>(e.request.FileOffset), e.request.SourceSize,
                                       e.request.DestinationSize,
                                       static_cast<unsigned long long>((e.request.Options.AsUINT64 >> 1) & 0x7f));
                if (e.file && e.file_counted) e.file->finish_pending();
                if (e.enqueued_ns) ds_census::note_done(bootytrap::stats::now_ns() - e.enqueued_ns, desc_.Priority);
                if (FAILED(hr) && SUCCEEDED(since_notify_)) since_notify_ = hr;
                break;
            case Entry::Type::Status:
                bootytrap::diag::log("DSTORAGE queue %p status [%u] reports 0x%08lx", static_cast<void*>(this), e.index,
                                   static_cast<unsigned long>(SUCCEEDED(hr) ? since_notify_ : hr));
                if (SUCCEEDED(hr)) {
                    e.status->complete(e.index, since_notify_);
                    since_notify_ = S_OK;
                }
                if (e.enqueued_ns) {  // DEBUG (census): what the title's submit-and-spin waits for
                    static auto& batches = bootytrap::stats::named("ds.batches");
                    static auto& batch_ns = bootytrap::stats::named("ds.batch_ns");
                    static auto& batch_max = bootytrap::stats::named("ds.batch_max_ns");
                    const std::int64_t took = bootytrap::stats::now_ns() - e.enqueued_ns;
#if defined(TRACY_ENABLE)
                    // Tracy: what the title waits for at its IsComplete spin, plotted, and named past 50 ms
                    TracyPlot("dstorage batch ms", double(took) / 1e6);
                    if (took > 50'000'000) {
                        char text[64];
                        const int n = std::snprintf(text, sizeof(text), "dstorage batch %.0f ms", double(took) / 1e6);
                        TracyMessage(text, std::size_t(n));
                    }
#endif
                    batches.fetch_add(1, std::memory_order_relaxed);
                    batch_ns.fetch_add(took, std::memory_order_relaxed);
                    std::int64_t seen = batch_max.load(std::memory_order_relaxed);
                    while (took > seen && !batch_max.compare_exchange_weak(seen, took, std::memory_order_relaxed)) {
                    }
                }
                break;
            case Entry::Type::Signal:
                if (SUCCEEDED(hr)) hr = e.fence->Signal(e.value);
                bootytrap::diag::log("DSTORAGE queue %p signal %llu -> 0x%08lx", static_cast<void*>(this),
                                   static_cast<unsigned long long>(e.value), static_cast<unsigned long>(hr));
                since_notify_ = S_OK;
                break;
            case Entry::Type::Event:
                if (SUCCEEDED(hr) && !rt::os::handle::set_event(e.event)) hr = HRESULT_FROM_WIN32(rt::os::last_error());
                break;
        }
        if (FAILED(hr)) {
            DSTORAGE_ERROR_FIRST_FAILURE f{};
            f.HResult = hr;
            describe(e, f);
            record_failure(f);
        }
    }

    // The request's source bytes, SourceSize of them: a file range, title memory or physical pages. `pre`: the file
    // range was read already (io_uring), and its buffer is taken over.
    HRESULT read_source(const Entry& e, Bytes& out, Preread* pre) {
        const DSTORAGE_REQUEST& r = e.request;
        const uint64_t o = r.Options.AsUINT64;
        if (pre && pre->bytes) {
            out = std::move(pre->bytes);
            return S_OK;
        }
        out = Bytes(r.SourceSize);
        if (!out) return E_OUTOFMEMORY;
        if (desc_.SourceType == DSTORAGE_REQUEST_SOURCE_MEMORY) {
            if (o & options::kSourcePages) {
                const rt::dstorage::PagesIo io = g_pages_io.load(std::memory_order_acquire);
                if (!r.SourcePageArray || !io) return E_INVALIDARG;
                return io(r.SourcePageArray, r.SourcePageOffset, out.data(), out.size(), false)
                           ? S_OK
                           : E_DSTORAGE_ACCESS_VIOLATION;
            }
            if (!r.Source) return E_INVALIDARG;
            return guarded_move(out.data(), r.Source, out.size()) ? S_OK : E_DSTORAGE_ACCESS_VIOLATION;
        }
        if (!r.File) return E_INVALIDARG;
        if (!e.file_counted) return E_DSTORAGE_FILE_NOT_OPEN;
        return read_file_range(e.file->reader(), r.FileOffset, out.data(), r.SourceSize);
    }

    // Stores the result in the request's destination: title memory or physical pages.
    HRESULT write_destination(const Entry& e, const uint8_t* data, std::size_t size) {
        // The census's write split (vk_census.h): physical-page writes, the copy, and XMem's written-page note
        static auto& n_pages = bootytrap::stats::named("ds.write.pages_ns");
        static auto& n_copy = bootytrap::stats::named("ds.write.copy_ns");
        static auto& n_writes = bootytrap::stats::named("ds.write.n");
        n_writes.fetch_add(1, std::memory_order_relaxed);
        const DSTORAGE_REQUEST& r = e.request;
        if (r.Options.AsUINT64 & options::kDestinationPages) {
            const rt::dstorage::PagesIo io = g_pages_io.load(std::memory_order_acquire);
            if (!r.DestinationPageArray || !io) return E_INVALIDARG;
            log_once("pages", "physical-page destinations are written through XMem's page sections");
            bootytrap::copy_ledger::note(bootytrap::copy_ledger::kDStorage, size);
            const std::int64_t t0 = bootytrap::stats::now_ns();
            const bool ok = io(r.DestinationPageArray, r.DestinationPageOffset, const_cast<uint8_t*>(data), size, true);
            n_pages.fetch_add(bootytrap::stats::now_ns() - t0, std::memory_order_relaxed);
            return ok ? S_OK : E_DSTORAGE_ACCESS_VIOLATION;
        }
        bootytrap::copy_ledger::note(bootytrap::copy_ledger::kDStorage, size);
        const std::int64_t t0 = bootytrap::stats::now_ns();
        open_for_kernel_write(r.Destination, size);
        const auto va = reinterpret_cast<std::uint64_t>(r.Destination);
        // Through XMem's long-lived view of the pages: the title's own view is mapped afresh as it streams, and each
        // first touch of it faulted on the kernel's mapping lock (test113). Else into the title's view.
        static auto& through = bootytrap::stats::named("ds.write.through");
        bool done = false;
        {
            const WriteUsage usage;
            if (const rt::dstorage::VaWrite write = g_va_write.load(std::memory_order_acquire))
                done = write(va, data, size);
            if (done) {
                through.fetch_add(1, std::memory_order_relaxed);
                // FILL_CHECK: XMem's views took the write, but slot 31 shows the GPU another page at that address
                static const bool check = bootytrap::sw::get(bootytrap::sw::FILL_CHECK);
                if (check)
                    if (const rt::dstorage::GpuViewDiffers differs = g_gpu_view_differs.load(std::memory_order_acquire))
                        if (const std::uint64_t page = differs(va, size))
                            BT_INFO_FIRST(500, "fill check", "DirectStorage writes 0x%llx+%zu through XMem's view, but "
                                          "queue slot 31 maps page 0x%llx to another backing: the GPU's page does not "
                                          "get the data\n", (unsigned long long)va, size, (unsigned long long)page);
            } else {
                // FILL_CHECK: a write XMem's views did not take, to an address slot 31 maps for the GPU, goes to the
                // CPU's memory at that address, not the page the GPU reads there (texture mips streamed into
                // GPU-only pages: TexStream_RequestMips)
                static const bool check = bootytrap::sw::get(bootytrap::sw::FILL_CHECK);
                if (check)
                    if (const rt::dstorage::GpuViewMapped mapped = g_gpu_view_mapped.load(std::memory_order_acquire);
                        mapped && mapped(va, size))
                        BT_INFO_FIRST(500, "fill check", "DirectStorage writes 0x%llx+%zu through its CPU address, but "
                                      "queue slot 31 maps it for the GPU: the GPU's page there does not get the data\n",
                                      (unsigned long long)va, size);
                if (!guarded_move(r.Destination, data, size)) return E_DSTORAGE_ACCESS_VIOLATION;
            }
        }
        n_copy.fetch_add(bootytrap::stats::now_ns() - t0, std::memory_order_relaxed);
        if (done) bootytrap::bvh_probe::note(va, size, "dstorage");
        else note_written(e, size);
        return S_OK;
    }

    // After a request's bytes are in its (virtual address) destination: the BVH probe and XMem's written pages
    static void note_written(const Entry& e, std::size_t size) {
        static auto& n_note = bootytrap::stats::named("ds.write.note_ns");
        const std::int64_t t0 = bootytrap::stats::now_ns();
        const auto va = reinterpret_cast<std::uint64_t>(e.request.Destination);
        bootytrap::bvh_probe::note(va, size, "dstorage");
        if (const rt::dstorage::VaWritten written = g_va_written.load(std::memory_order_acquire)) written(va, size);
        n_note.fetch_add(bootytrap::stats::now_ns() - t0, std::memory_order_relaxed);
    }

    // An uncompressed request with a physical-page source or destination, through a buffer.
    HRESULT execute_page_copy(const Entry& e, Preread* pre) {
        const DSTORAGE_REQUEST& r = e.request;
        if (r.IntermediateSize != 0) return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE;
        if (r.DestinationSize != r.SourceSize) return E_DSTORAGE_INVALID_DESTINATION_SIZE;
        if (uint64_t(r.SourceSize) * 2 > kMaxRequestBytes) return E_DSTORAGE_REQUEST_TOO_LARGE;
        if (r.SourceSize == 0) return S_OK;
        Bytes bytes;
        if (const HRESULT hr = read_source(e, bytes, pre); FAILED(hr)) return hr;
        return write_destination(e, bytes.data(), r.SourceSize);
    }

    // BOOTYTRAP_BCPACK_DUMP=N: the first N requests of each BC format, packed input and decoded blocks, into
    // <BOOTYTRAP_CAPTURE_DIR>/bcpack/bc<format>_<n>.{packed,blocks}, to check the decoder against others offline
    static void dump_bcpack(int codec, const Bytes& packed, size_t packed_size, const Bytes& blocks, size_t blocks_size,
                            bool ok) {
        static const int wanted = int(std::min<std::uint64_t>(bootytrap::sw::get(bootytrap::sw::BCPACK_DUMP), INT_MAX));
        if (wanted <= 0) return;
        static std::atomic<int> counts[8];
        const int n = counts[codec & 7].fetch_add(1, std::memory_order_relaxed);
        if (n >= wanted) return;
        if (!bootytrap::sw::is_set(bootytrap::sw::CAPTURE_DIR)) return;
        const std::string dir = bootytrap::sw::get(bootytrap::sw::CAPTURE_DIR) + bootytrap::log::kSeparator + "bcpack";
        rt::os::make_dir(dir);
        const std::string base =
            dir + bootytrap::log::kSeparator + "bc" + std::to_string(codec) + "_" + std::to_string(n);
        const std::pair<const Bytes*, size_t> parts[] = {{&packed, packed_size}, {&blocks, blocks_size}};
        const char* const ext[] = {".packed", ok ? ".blocks" : ".failed"};
        for (int i = 0; i < 2; ++i)
            if (std::FILE* f = std::fopen((base + ext[i]).c_str(), "wb")) {
                std::fwrite(parts[i].first->data(), 1, parts[i].second, f);
                std::fclose(f);
            }
    }

    // A BCPack request (BC1, BC3, BC4, BC5, BC6H, BC7): the chunk is rebuilt into standard BCn blocks on the CPU
    // (platform/bcpack.h).
    HRESULT execute_bcpack_request(const Entry& e, Preread* pre) {
        ZoneScopedN("dstorage bcpack");
        const DSTORAGE_REQUEST& r = e.request;
        const int codec = int(options::bcpack(r.Options.AsUINT64));
        if (codec != 1 && codec != 3 && codec != 4 && codec != 5 && codec != 6 && codec != 7) {
            static std::atomic<unsigned> said{0};
            if (!(said.fetch_or(1u << codec) & (1u << codec)))
                BT_INFO("dstorage", "BCPack mode %d is not decoded yet (E_NOTIMPL)\n", codec);
            return E_NOTIMPL;
        }
        if (r.IntermediateSize != 0) return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE;
        if (r.SourceSize > kMaxRequestBytes) return E_DSTORAGE_REQUEST_TOO_LARGE;
        if (r.DestinationSize == 0) return S_OK;
        Bytes packed;
        if (const HRESULT hr = read_source(e, packed, pre); FAILED(hr)) return hr;
        Bytes blocks(r.DestinationSize);
        if (!blocks) return E_OUTOFMEMORY;
        const std::int64_t decode_t0 = bootytrap::stats::now_ns();
        const bootytrap::bcpack::Result result =
            bootytrap::bcpack::decode(packed.data(), r.SourceSize, codec, blocks.data(), r.DestinationSize);
        bootytrap::stats::named("ds.decode_ns").fetch_add(bootytrap::stats::now_ns() - decode_t0,
                                                          std::memory_order_relaxed);
        dump_bcpack(codec, packed, r.SourceSize, blocks, r.DestinationSize, result.ok);
        if (!result.ok) {
            log_once("bcpack-error", "a BCPack chunk did not decode (E_FAIL)");
            return E_FAIL;
        }
        log_once("bcpack", "BCPack BC1/BC3/BC4/BC5/BC6H/BC7 requests are decoded on the CPU");
        return write_destination(e, blocks.data(), r.DestinationSize);
    }

    // The census's zlib repeat figures: a file request whose (file, offset, size) came before, and its inflated bytes,
    // to judge a cache of inflated results (aim hitches: bursts of zlib requests, tracy108)
    static void note_zlib_repeat(const DSTORAGE_REQUEST& r) {
        struct Key {
            std::uintptr_t file;
            std::uint64_t offset;
            std::uint32_t size;
            bool operator==(const Key&) const = default;
        };
        struct Hash {
            std::size_t operator()(const Key& k) const {
                return std::hash<std::uint64_t>()(k.offset * 0x9E3779B97F4A7C15ull ^ k.file ^ (std::uint64_t(k.size) << 40));
            }
        };
        static std::mutex mutex;
        static std::unordered_set<Key, Hash> seen;
        static auto& n = bootytrap::stats::named("ds.zlib.file_n");
        static auto& bytes = bootytrap::stats::named("ds.zlib.file_bytes");
        static auto& rn = bootytrap::stats::named("ds.zlib.repeat_n");
        static auto& rbytes = bootytrap::stats::named("ds.zlib.repeat_bytes");
        n.fetch_add(1, std::memory_order_relaxed);
        bytes.fetch_add(r.DestinationSize, std::memory_order_relaxed);
        bool repeat = false;
        {
            std::lock_guard lock(mutex);
            const Key k{reinterpret_cast<std::uintptr_t>(r.File), r.FileOffset, r.SourceSize};
            if (seen.count(k)) repeat = true;
            else if (seen.size() < 4'000'000) seen.insert(k);
        }
        if (repeat) {
            rn.fetch_add(1, std::memory_order_relaxed);
            rbytes.fetch_add(r.DestinationSize, std::memory_order_relaxed);
        }
    }

    HRESULT execute_zlib_request(const Entry& e, Preread* pre) {
        ZoneScopedN("dstorage zlib");
        const DSTORAGE_REQUEST& r = e.request;
        const bool pages = (r.Options.AsUINT64 & options::kDestinationPages) != 0;
        if (r.IntermediateSize != 0) return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE;
        // A 4 KiB-page destination holds at most 32 MiB; a physical-page one only the request limit.
        if ((!pages && r.DestinationSize > kMax4kPageDestinationSize) || r.SourceSize > kMaxRequestBytes)
            return E_DSTORAGE_REQUEST_TOO_LARGE;
        if (pages ? !r.DestinationPageArray : !r.Destination) return E_INVALIDARG;
        if (r.DestinationSize == 0) return S_OK;
        if (desc_.SourceType == DSTORAGE_REQUEST_SOURCE_FILE && r.File) note_zlib_repeat(r);
        // A request inflated before (same file, offset and sizes): its bytes again, with no read or inflate
        const bool cacheable = desc_.SourceType == DSTORAGE_REQUEST_SOURCE_FILE && e.file && InflateCache::on() &&
                               r.DestinationSize <= InflateCache::kMaxEntry;
        const InflateCache::Key key{cacheable ? e.file->path_key() : 0, r.FileOffset, r.SourceSize, r.DestinationSize};
        if (cacheable) {
            const std::int64_t t0 = bootytrap::stats::now_ns();
            const auto hit = InflateCache::get().find(key);
            static auto& n_find = bootytrap::stats::named("ds.cache.find_ns");
            n_find.fetch_add(bootytrap::stats::now_ns() - t0, std::memory_order_relaxed);
            if (hit) {
                ZoneTextF("cached");
                return write_destination(e, hit->data(), r.DestinationSize);
            }
        }
        Bytes packed;
        if (const HRESULT hr = read_source(e, packed, pre); FAILED(hr)) return hr;
        using Decoder = std::unique_ptr<libdeflate_decompressor, decltype(&libdeflate_free_decompressor)>;
        thread_local Decoder decoder(libdeflate_alloc_decompressor(), libdeflate_free_decompressor);
        if (!decoder) return E_OUTOFMEMORY;
        static auto& decode_ns = bootytrap::stats::named("ds.decode_ns");
        Bytes plain(r.DestinationSize);
        if (!plain) return E_OUTOFMEMORY;
        const std::int64_t inflate_t0 = bootytrap::stats::now_ns();
        const auto result = libdeflate_zlib_decompress(decoder.get(), packed.data(), r.SourceSize,
                                                       plain.data(), r.DestinationSize, nullptr);
        decode_ns.fetch_add(bootytrap::stats::now_ns() - inflate_t0, std::memory_order_relaxed);
        if (result != LIBDEFLATE_SUCCESS) {
            log_once("zlib-error", "a zlib request did not inflate to its destination size (E_FAIL)");
            return E_FAIL;
        }
        log_once("zlib", "zlib requests are inflated on the CPU");
        if (cacheable) InflateCache::get().put(key, plain.data(), r.DestinationSize);
        return write_destination(e, plain.data(), r.DestinationSize);
    }

    // `pre`: the file range was already read (io_uring), into the destination itself for a plain request.
    HRESULT execute_request(const Entry& e, Preread* pre = nullptr) {
        const DSTORAGE_REQUEST& r = e.request;
        const uint64_t o = r.Options.AsUINT64;
        bootytrap::stats::dstorage_requests.hit_timed();
        if (!bootytrap::stats::dstorage_first_ns.load(std::memory_order_relaxed)) {
            std::int64_t unset = 0;
            bootytrap::stats::dstorage_first_ns.compare_exchange_strong(unset, bootytrap::stats::now_ns(),
                                                                        std::memory_order_relaxed);
        }
        bootytrap::stats::dstorage_bytes.hit(r.DestinationSize);
        if (bootytrap::dstorage_trace::on()) {
            bootytrap::dstorage_trace::Record t;
            t.dest = reinterpret_cast<std::uintptr_t>(r.Destination);
            t.dest_end = t.dest + r.DestinationSize;
            if (e.file) t.file = e.file->path();
            t.offset = r.FileOffset;
            t.source_size = r.SourceSize;
            t.options = o;
            if (desc_.SourceType == DSTORAGE_REQUEST_SOURCE_MEMORY) t.source = reinterpret_cast<std::uintptr_t>(r.Source);
            bootytrap::dstorage_trace::note(std::move(t));
        }
        if (o & options::kReservedMask) return E_DSTORAGE_RESERVED_FIELDS;
        if (options::source_type(o) != desc_.SourceType) return E_DSTORAGE_INVALID_SOURCE_TYPE;
        if (options::bcpack(o) > DSTORAGE_BCPACK_MODE_BC7) return E_DSTORAGE_INVALID_BCPACK_MODE;
        if (options::swizzle(o) > DSTORAGE_SWIZZLE_MODE_4K_12K_4K_12K) return E_DSTORAGE_INVALID_SWIZZLE_MODE;
        if (options::zlib(o) && options::bcpack(o) == 0 && options::swizzle(o) == 0) return execute_zlib_request(e,
                                                                                                                 pre);
        if (!options::zlib(o) && options::bcpack(o) != 0 && options::swizzle(o) == 0)
            return execute_bcpack_request(e, pre);
        if (!options::zlib(o) && options::bcpack(o) == 0 && options::swizzle(o) == 0 &&
            (o & (options::kDestinationPages | options::kSourcePages)))
            return execute_page_copy(e, pre);
        if (options::zlib(o) || options::bcpack(o) != 0 || options::swizzle(o) != 0) {
            log_once("decompress", "zlib, BCPack and swizzle requests are not implemented yet (E_NOTIMPL)");
            return E_NOTIMPL;
        }
        if (r.IntermediateSize != 0) return E_DSTORAGE_INVALID_INTERMEDIATE_SIZE;  // only zlib + BCPack use it
        if (r.DestinationSize != r.SourceSize) return E_DSTORAGE_INVALID_DESTINATION_SIZE;
        const bool memory = desc_.SourceType == DSTORAGE_REQUEST_SOURCE_MEMORY;
        const uint64_t total = static_cast<uint64_t>(r.DestinationSize) + (memory ? r.SourceSize : 0u);
        if (total > kMaxRequestBytes) return E_DSTORAGE_REQUEST_TOO_LARGE;
        // DSTORAGE_REQUEST: a destination over 32 MiB is allowed only with 64 KiB or 2 MiB pages, which are not
        // implemented yet (refused above). The source equals the destination here, so this covers both buffers.
        if (r.DestinationSize > kMax4kPageDestinationSize) return E_DSTORAGE_REQUEST_TOO_LARGE;
        if (!r.Destination) return E_INVALIDARG;
        if (memory) {
            if (!r.Source) return E_INVALIDARG;
        } else {
            if (!r.File) return E_INVALIDARG;
            if (!e.file_counted) return E_DSTORAGE_FILE_NOT_OPEN;
        }
        if (r.SourceSize == 0) return S_OK;  // nothing to move; the reference does not say this fails
        HRESULT hr = S_OK;
        if (memory) {
            hr = guarded_move(r.Destination, r.Source, r.SourceSize) ? S_OK : E_DSTORAGE_ACCESS_VIOLATION;
        } else if (!pre) {
            // The read writes the destination from the kernel (open_for_kernel_write); an io_uring read did both
            // before it was queued (queue_read)
            open_for_kernel_write(r.Destination, r.SourceSize);
            bootytrap::copy_ledger::note(bootytrap::copy_ledger::kDStorage, r.SourceSize);
            hr = read_file_range(e.file->reader(), r.FileOffset, r.Destination, r.SourceSize);
        }
        if (SUCCEEDED(hr))
            if (const rt::dstorage::VaWritten written = g_va_written.load(std::memory_order_acquire))
                written(reinterpret_cast<std::uint64_t>(r.Destination), r.SourceSize);
        return hr;
    }

    void set_pending(int delta) {
        stats().pending[int(desc_.Priority) - int(DSTORAGE_PRIORITY_FIRST)]
            .fetch_add(static_cast<uint32_t>(delta), std::memory_order_relaxed);
    }

    void describe(const Entry& e, DSTORAGE_ERROR_FIRST_FAILURE& f) const {
        switch (e.type) {
            case Entry::Type::Request: {
                f.CommandType = DSTORAGE_COMMAND_TYPE_REQUEST;
                auto& q = f.Request;
                const DSTORAGE_REQUEST& r = e.request;
                q.Options = r.Options;
                q.Destination = r.Destination;
                q.DestinationSize = r.DestinationSize;
                q.SourceSize = r.SourceSize;
                q.CancellationTag = r.CancellationTag;
                if (options::source_type(r.Options.AsUINT64) == DSTORAGE_REQUEST_SOURCE_MEMORY) {
                    q.Source = r.Source;
                } else {
                    q.FileOffset = r.FileOffset;
                    if (e.file) {
                        const rt::os::wstring& name = e.file->path();
                        const size_t n = std::min(name.size(), std::size(q.Filename) - 1);
                        std::copy_n(name.data(), n, q.Filename);
                        q.Filename[n] = 0;
                    }
                }
                // The reference says the name stays readable until the request completes.
                if (r.Name)
                    for (size_t i = 0; i + 1 < kRequestMaxName && r.Name[i]; ++i) q.Name[i] = r.Name[i];
                break;
            }
            case Entry::Type::Status:
                f.CommandType = DSTORAGE_COMMAND_TYPE_STATUS;
                f.Status.StatusArray = e.status_as_given;
                f.Status.Index = e.index;
                break;
            case Entry::Type::Signal:
                f.CommandType = DSTORAGE_COMMAND_TYPE_SIGNAL;
                f.Signal.Fence = e.fence;
                f.Signal.Value = e.value;
                break;
            case Entry::Type::Event:
                f.CommandType = kCommandTypeEvent;
                break;
        }
    }

    void record_failure(const DSTORAGE_ERROR_FIRST_FAILURE& f) {
        count_error();
        {
            std::lock_guard lock(error_mutex_);
            if (record_.FailureCount++ == 0) record_.FirstFailure = f;
            if (error_event_) rt::os::handle::set_event(error_event_);
        }
        log_once("fail" + hr_text(f.HResult) + std::to_string(f.CommandType),
                 "an entry failed with " + hr_text(f.HResult) + " (command type " + std::to_string(f.CommandType) +
                     "; logged once per code)");
    }

    void clear_record_locked() {
        record_ = DSTORAGE_ERROR_RECORD{};
        record_.FirstFailure.CommandType = DSTORAGE_COMMAND_TYPE_NONE;
    }

    static void release_references(Entry& e) {
        untrack_request(e.memory_request);
        e.memory_request = 0;
        if (e.file) e.file->Release();
        if (e.status) e.status->Release();
        if (e.fence) e.fence->Release();
        if (e.event) rt::os::handle::close(e.event);
        e.event = nullptr;
        e.file = nullptr;
        e.status = nullptr;
        e.fence = nullptr;
    }

    std::atomic<ULONG> refs_{1};
    const DSTORAGE_QUEUE_DESC1 desc_;
    std::mutex close_mutex_;  // one Close at a time
    std::mutex mutex_;        // entries_, submitted_, outstanding_, closing_, closed_
    std::condition_variable work_, space_, idle_, drained_;
    std::deque<Entry> entries_;
    size_t submitted_ = 0;  // the first submitted_ entries are submitted
    size_t outstanding_ = 0;  // taken from entries_ and not completed yet
    std::mutex process_mutex_;  // process(): since_notify_ and the error record, from the pool's threads
    bool closing_ = false;
    bool closed_ = false;
    std::thread worker_;
    HRESULT since_notify_ = S_OK;  // under process_mutex_
    std::mutex error_mutex_;
    DSTORAGE_ERROR_RECORD record_{};
    HANDLE error_event_ = nullptr;
};

// ---- The factory ----------------------------------------------------------------------------------------------------

HRESULT validate_queue_desc(const DSTORAGE_QUEUE_DESC1& d) {
    if (d.SourceType != DSTORAGE_REQUEST_SOURCE_FILE && d.SourceType != DSTORAGE_REQUEST_SOURCE_MEMORY)
        return E_DSTORAGE_INVALID_SOURCE_TYPE;
    if (d.Capacity < kMinQueueCapacity || d.Capacity > kMaxQueueCapacity) return E_DSTORAGE_INVALID_QUEUE_CAPACITY;
    if (d.Priority < DSTORAGE_PRIORITY_FIRST || d.Priority > DSTORAGE_PRIORITY_LAST)
        return E_DSTORAGE_INVALID_QUEUE_PRIORITY;
    if (d.SourceType == DSTORAGE_REQUEST_SOURCE_MEMORY && d.Priority != DSTORAGE_PRIORITY_REALTIME)
        return E_DSTORAGE_INVALID_MEMORY_QUEUE_PRIORITY;
    if (d.Options.Reserved) return E_DSTORAGE_RESERVED_FIELDS;
    return S_OK;
}

using CreateFileWFn = HANDLE(WINAPI*)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);

// IDStorageFileX::GetHandle's handle: the title's own CreateFileW (the GAME: mapping and overlay, file_system.cpp).
HANDLE open_for_title(const WCHAR* path) {
    void* fn = rt::shims::find("kernel32.dll", "CreateFileW");
    if (!fn) {
        rt::os::set_last_error(ERROR_FILE_NOT_FOUND);
        return INVALID_HANDLE_VALUE;
    }
    return reinterpret_cast<CreateFileWFn>(fn)(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                               FILE_ATTRIBUTE_NORMAL, nullptr);
}

class Factory final : public IDStorageFactoryX2 {
public:
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (!iid_policy().accept_query(riid, Kind::Factory, "IDStorageFactoryX::QueryInterface")) return E_NOINTERFACE;
        AddRef();
        *ppv = static_cast<IDStorageFactoryX2*>(this);
        return S_OK;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs_; }
    // One factory for the process; its count never drops below one, so it is never freed.
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = refs_.load();
        while (r > 1 && !refs_.compare_exchange_weak(r, r - 1)) {}
        return r > 1 ? r - 1 : 1;
    }

    HRESULT STDMETHODCALLTYPE CreateQueue(const DSTORAGE_QUEUE_DESC* desc, REFIID riid, void** ppv) override {
        if (!ppv) return bad_call("IDStorageFactoryX::CreateQueue", E_POINTER, "null ppv");
        *ppv = nullptr;
        if (!desc) return bad_call("IDStorageFactoryX::CreateQueue", E_INVALIDARG, "null desc");
        DSTORAGE_QUEUE_DESC1 d{};
        d.SourceType = desc->SourceType;
        d.Capacity = desc->Capacity;
        d.Priority = desc->Priority;
        d.Name = desc->Name;
        return create_queue(d, riid, ppv, "IDStorageFactoryX::CreateQueue");
    }

    HRESULT STDMETHODCALLTYPE CreateQueue1(const DSTORAGE_QUEUE_DESC1* desc, REFIID riid, void** ppv) override {
        if (!ppv) return bad_call("IDStorageFactoryX2::CreateQueue1", E_POINTER, "null ppv");
        *ppv = nullptr;
        if (!desc) return bad_call("IDStorageFactoryX2::CreateQueue1", E_INVALIDARG, "null desc");
        return create_queue(*desc, riid, ppv, "IDStorageFactoryX2::CreateQueue1");
    }

    HRESULT STDMETHODCALLTYPE OpenFile(const WCHAR* path, REFIID riid, void** ppv) override {
        if (!ppv) return bad_call("IDStorageFactoryX::OpenFile", E_POINTER, "null ppv");
        *ppv = nullptr;
        if (!path || !*path) return bad_call("IDStorageFactoryX::OpenFile", E_INVALIDARG, "null or empty path");
        if (!iid_policy().accept_creating(riid, Kind::File, "IDStorageFactoryX::OpenFile")) return E_NOINTERFACE;
        // The title's read of `path`, mapped as its own CreateFileW would (the overlay copy, else the package)
        std::uint32_t error = 0;
        std::filesystem::path host;
        if (!rt::fs::resolve_read(path, host, error)) {
            bootytrap::diag::note_file("DStorage OpenFile", path, error, _ReturnAddress());
            return HRESULT_FROM_WIN32(error ? error : ERROR_FILE_NOT_FOUND);
        }
        File* f = new (std::nothrow) File(rt::os::wstring(path));
        if (!f) return E_OUTOFMEMORY;
        if (!f->open(host, error)) {
            f->Release();
            bootytrap::diag::note_file("DStorage OpenFile", path, error, _ReturnAddress());
            return HRESULT_FROM_WIN32(error ? error : ERROR_FILE_NOT_FOUND);
        }
        bootytrap::diag::note_file("DStorage OpenFile", path, 0, _ReturnAddress());
        *ppv = static_cast<IDStorageFileX*>(f);
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE CreateStatusArray(UINT32 capacity, PCSTR, REFIID riid, void** ppv) override {
        if (!ppv) return bad_call("IDStorageFactoryX::CreateStatusArray", E_POINTER, "null ppv");
        *ppv = nullptr;
        if (capacity == 0) return bad_call("IDStorageFactoryX::CreateStatusArray", E_INVALIDARG, "capacity 0");
        if (!iid_policy().accept_creating(riid, Kind::StatusArray, "IDStorageFactoryX::CreateStatusArray"))
            return E_NOINTERFACE;
        std::unique_ptr<std::atomic<HRESULT>[]> entries(new (std::nothrow) std::atomic<HRESULT>[capacity]);
        if (!entries) return E_OUTOFMEMORY;
        auto* a = new (std::nothrow) StatusArray(capacity, std::move(entries));
        if (!a) return E_OUTOFMEMORY;
        *ppv = static_cast<IDStorageStatusArrayX*>(a);
        return S_OK;
    }

    // DirectStorage's own worker work would be pinned to these cores on the console. The mask names console cores,
    // so it is stored and not applied to the host's.
    HRESULT STDMETHODCALLTYPE SetCpuAffinity(UINT64 affinity) override {
        cpu_affinity_.store(affinity);
        return S_OK;
    }
    void STDMETHODCALLTYPE SetDebugFlags(UINT32 flags) override { debug_flags_.store(flags); }

    HRESULT STDMETHODCALLTYPE SetStagingBufferSize(UINT32 size) override {
        if (std::find(std::begin(kStagingBufferSizes), std::end(kStagingBufferSizes), size) ==
            std::end(kStagingBufferSizes))
            return bad_call("IDStorageFactoryX::SetStagingBufferSize", E_DSTORAGE_INVALID_STAGING_BUFFER_SIZE,
                            "not one of 0, 16, 20, 24, 28 or 32 MiB");
        std::lock_guard lock(stats().mutex);
        if (stats().live_queues || stats().s.CurrentOpenFileCount) return E_DSTORAGE_STAGING_BUFFER_LOCKED;
        staging_size_ = size;  // there is no staging buffer here; the size is only kept
        return S_OK;
    }

    void STDMETHODCALLTYPE GetStats(DSTORAGE_STATS* out) override {
        if (!out) {
            bad_call("IDStorageFactoryX1::GetStats", E_POINTER, "null stats");
            return;
        }
        std::lock_guard lock(stats().mutex);
        *out = stats().s;
        for (int p = DSTORAGE_PRIORITY_FIRST; p <= DSTORAGE_PRIORITY_LAST; ++p)
            priority_stats(*out, static_cast<DSTORAGE_PRIORITY>(p)).PendingRequestCount =
                stats().pending[p - DSTORAGE_PRIORITY_FIRST].load(std::memory_order_relaxed);
    }

private:
    HRESULT create_queue(const DSTORAGE_QUEUE_DESC1& desc, REFIID riid, void** ppv, const char* caller) {
        if (const HRESULT hr = validate_queue_desc(desc); FAILED(hr)) return bad_call(caller, hr, "invalid queue desc");
        if (!iid_policy().accept_creating(riid, Kind::Queue, caller)) return E_NOINTERFACE;
        auto* q = new (std::nothrow) Queue(desc);
        if (!q) return E_OUTOFMEMORY;
        if (!q->start()) {
            q->Release();
            return E_OUTOFMEMORY;
        }
        *ppv = static_cast<IDStorageQueueX2*>(q);
        return S_OK;
    }

    std::atomic<ULONG> refs_{1};
    std::atomic<uint64_t> cpu_affinity_{~0ull};
    std::atomic<uint32_t> debug_flags_{0};
    uint32_t staging_size_ = 32u << 20;  // under stats().mutex
};

Factory& factory() {
    static auto* f = new Factory;
    return *f;
}

HRESULT WINAPI dstorage_get_factory(REFIID riid, void** ppv) {
    if (!ppv) return bad_call("DStorageGetFactory", E_POINTER, "null ppv");
    *ppv = nullptr;
    if (!iid_policy().accept_creating(riid, Kind::Factory, "DStorageGetFactory")) return E_NOINTERFACE;
    Factory& f = factory();
    f.AddRef();
    *ppv = static_cast<IDStorageFactoryX2*>(&f);
    return S_OK;
}

}  // namespace

void rt::dstorage::set_pages_io(PagesIo io) { g_pages_io.store(io, std::memory_order_release); }
void rt::dstorage::track_memory_range(std::uint64_t va, std::size_t bytes) {
    auto state = std::make_unique<MemoryRequests>();
    state->tracked = {va, bytes};
    MemoryRequests* expected = nullptr;
    if (g_memory_requests.compare_exchange_strong(expected, state.get(), std::memory_order_release,
                                                  std::memory_order_relaxed))
        state.release();
}

bool rt::dstorage::memory_in_use(std::uint64_t va, std::size_t bytes) {
    auto* state = g_memory_requests.load(std::memory_order_acquire);
    if (!state) return false;
    const MemoryRange range{va, bytes};
    std::lock_guard lock(state->mutex);
    for (const auto& entry : state->pending)
        if (range.overlaps(entry.second[0]) || range.overlaps(entry.second[1])) return true;
    return false;
}

void rt::dstorage::set_va_written(VaWritten written) { g_va_written.store(written, std::memory_order_release); }
void rt::dstorage::set_va_write(VaWrite write) { g_va_write.store(write, std::memory_order_release); }
void rt::dstorage::set_gpu_view_differs(GpuViewDiffers differs) {
    g_gpu_view_differs.store(differs, std::memory_order_release);
}
void rt::dstorage::set_gpu_view_mapped(GpuViewMapped mapped) {
    g_gpu_view_mapped.store(mapped, std::memory_order_release);
}

// The console module names; docs/directstorage.md has the evidence and the confidence for each.
SHIM_TABLE(dstorage,
    {"dstorage_xs.dll", "DStorageGetFactory", reinterpret_cast<void*>(&dstorage_get_factory)},
    {"xcrdapi.dll", "DStorageGetFactory", reinterpret_cast<void*>(&dstorage_get_factory)},
    {"dstorage.dll", "DStorageGetFactory", reinterpret_cast<void*>(&dstorage_get_factory)},
);
