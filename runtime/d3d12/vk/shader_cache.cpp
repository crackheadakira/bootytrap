// Pipeline libraries and shader cache sessions.
#include "d3d12/vk/device.h"
#include "os/file.h"
#include "os/process.h"
#include "os/wide.h"

namespace rt::d3d12 {
namespace vkd {
// In-memory pipeline library (docs/d3d12_vulkan.md sections 3.6 and 4). D3D12 cached blobs are driver-specific
// and ignored across runs; Serialize writes a versioned header so CreatePipelineLibrary recognizes our own blobs.
// As on the host runtime (d3d12_pipeline_library_host_test), a foreign, truncated or corrupt blob is E_INVALIDARG;
// one of ours from another version is D3D12_ERROR_DRIVER_VERSION_MISMATCH. A pipeline library is a device child,
// not a pageable object: the host answers E_NOINTERFACE for ID3D12Pageable.
class PipelineLibrary final
    : public Child<PipelineLibrary, ID3D12PipelineLibrary1Stubs, ID3D12Object, ID3D12DeviceChild,
                   ID3D12PipelineLibrary, ID3D12PipelineLibrary1> {
public:
    // {6e2a9d41-7b5f-4c83-8e14-2a9d6f3c5b10}
    static constexpr GUID kTag{0x6e2a9d41, 0x7b5f, 0x4c83, {0x8e, 0x14, 0x2a, 0x9d, 0x6f, 0x3c, 0x5b, 0x10}};

    struct Header {
        std::uint32_t magic;
        std::uint32_t version;
        std::uint32_t count;
        std::uint32_t reserved;
    };
    static constexpr std::uint32_t kMagic = 0x314C504Cu;  // "LPL1"
    static constexpr std::uint32_t kVersion = 1;

    ~PipelineLibrary() override {
        std::lock_guard lock(mutex_);
        for (auto& [name, pso] : entries_)
            if (pso) pso->Release();
        entries_.clear();
    }

    // S_OK for a blob of ours, D3D12_ERROR_DRIVER_VERSION_MISMATCH for one of ours from another version,
    // E_INVALIDARG for anything else (foreign, truncated or corrupt).
    static HRESULT check_blob(const void* data, SIZE_T size) {
        if (!data || size < sizeof(Header)) return E_INVALIDARG;
        Header h{};
        std::memcpy(&h, data, sizeof(h));
        if (h.magic != kMagic || h.reserved != 0) return E_INVALIDARG;
        return h.version == kVersion ? S_OK : D3D12_ERROR_DRIVER_VERSION_MISMATCH;
    }

    HRESULT STDMETHODCALLTYPE StorePipeline(LPCWSTR name, ID3D12PipelineState* pipeline) override {
        if (!name || !*name || !pipeline) return E_INVALIDARG;
        if (!PipelineState::from<PipelineState>(pipeline)) return E_INVALIDARG;
        std::lock_guard lock(mutex_);
        auto [it, inserted] = entries_.emplace(name, pipeline);
        if (!inserted) return E_INVALIDARG;
        pipeline->AddRef();
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE LoadGraphicsPipeline(LPCWSTR name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC* desc,
                                                   REFIID riid, void** out) override {
        if (!out) return E_INVALIDARG;  // the host runtime's answer (not E_POINTER)
        *out = nullptr;
        if (!name || !*name || !desc) return E_INVALIDARG;
        return load_entry(name, false, true, riid, out);
    }

    HRESULT STDMETHODCALLTYPE LoadComputePipeline(LPCWSTR name, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
                                                  REFIID riid, void** out) override {
        if (!out) return E_INVALIDARG;  // the host runtime's answer (not E_POINTER)
        *out = nullptr;
        if (!name || !*name || !desc) return E_INVALIDARG;
        return load_entry(name, true, false, riid, out);
    }

    HRESULT STDMETHODCALLTYPE LoadPipeline(LPCWSTR name, const D3D12_PIPELINE_STATE_STREAM_DESC* desc,
                                           REFIID riid, void** out) override {
        if (!out) return E_INVALIDARG;  // the host runtime's answer (not E_POINTER)
        *out = nullptr;
        if (!name || !*name || !desc || !desc->SizeInBytes || !desc->pPipelineStateSubobjectStream) return E_INVALIDARG;
        return load_entry(name, false, false, riid, out);
    }

    SIZE_T STDMETHODCALLTYPE GetSerializedSize() override { return sizeof(Header); }

    HRESULT STDMETHODCALLTYPE Serialize(void* data, SIZE_T size) override {
        if (!data || size < sizeof(Header)) return E_INVALIDARG;
        std::lock_guard lock(mutex_);
        const Header h{kMagic, kVersion, static_cast<std::uint32_t>(entries_.size()), 0};
        std::memcpy(data, &h, sizeof(h));
        return S_OK;
    }

private:
    HRESULT load_entry(LPCWSTR name, bool require_compute, bool require_graphics, REFIID riid, void** out) {
        std::lock_guard lock(mutex_);
        const auto it = entries_.find(name);
        if (it == entries_.end()) return E_INVALIDARG;
        PipelineState* ps = PipelineState::from<PipelineState>(it->second);
        if (!ps) return E_INVALIDARG;
        if (require_compute && !ps->compute()) return E_INVALIDARG;
        if (require_graphics && !ps->graphics()) return E_INVALIDARG;
        return it->second->QueryInterface(riid, out);
    }

    std::mutex mutex_;
    std::unordered_map<rt::os::wstring, ID3D12PipelineState*> entries_;
};

// Process-wide backing for ID3D12Device9::CreateShaderCacheSession and ID3D12ShaderCacheSession (D3D-34).
// Sessions in the same process sharing (Identifier, Mode, disk_path) share their entries; a live session with a
// different Version returns DXGI_ERROR_ALREADY_EXISTS, while reopening after all sessions close clears and recreates
// the cache. MODE_MEMORY discards its entries when the final session is released; MODE_DISK persists entries to a
// versioned binary file via unique per-writer temp files and atomic replacement.
struct ShaderCacheKey {
    GUID identifier{};
    D3D12_SHADER_CACHE_MODE mode = D3D12_SHADER_CACHE_MODE_MEMORY;
    std::wstring disk_path;  // empty for MODE_MEMORY

    bool operator<(const ShaderCacheKey& other) const {
        const int cmp = std::memcmp(&identifier, &other.identifier, sizeof(GUID));
        if (cmp != 0) return cmp < 0;
        if (mode != other.mode) return mode < other.mode;
        return disk_path < other.disk_path;
    }
};

struct ShaderCacheStore {
    static constexpr std::uint32_t kDiskMagic = 0x3143534Cu;  // "LSC1"
    static constexpr std::uint32_t kDiskFormatVersion = 2;
    static constexpr UINT kDefaultMaxMemoryBytes = 1024u;
    static constexpr UINT kDefaultMaxMemoryEntries = 128u;
    static constexpr UINT kDefaultMaxValueFileBytes = 128u * 1024u * 1024u;

    struct DiskHeader {
        std::uint32_t magic;
        std::uint32_t format_version;
        std::uint32_t entry_count;
        std::uint32_t reserved;
        std::uint64_t cache_version;
    };

    std::mutex mutex;
    std::map<std::string, std::vector<std::uint8_t>> entries;
    std::size_t total_bytes = 0;
    std::uint32_t live_sessions = 0;
    UINT64 version = 0;
    bool delete_on_destroy = false;
    std::filesystem::path disk_path;

    void load_from_disk_locked(UINT64 expected_version, UINT max_file_bytes) {
        if (disk_path.empty()) return;
        std::error_code ec;
        const std::uintmax_t file_size = std::filesystem::file_size(disk_path, ec);
        if (ec || file_size < sizeof(DiskHeader)) return;
        std::ifstream in(disk_path, std::ios::binary);
        if (!in) return;
        DiskHeader header{};
        if (!in.read(reinterpret_cast<char*>(&header), sizeof(header))) return;
        if (header.magic != kDiskMagic || header.format_version != kDiskFormatVersion || header.reserved != 0) return;
        if (header.cache_version != expected_version) {
            in.close();
            std::filesystem::remove(disk_path, ec);
            return;
        }
        std::uint64_t remaining = static_cast<std::uint64_t>(file_size) - sizeof(DiskHeader);
        if (header.entry_count > remaining / 8u) return;
        std::map<std::string, std::vector<std::uint8_t>> loaded;
        std::size_t bytes = 0;
        for (std::uint32_t i = 0; i < header.entry_count; ++i) {
            if (remaining < 8u) return;
            std::uint32_t lens[2]{};
            if (!in.read(reinterpret_cast<char*>(lens), sizeof(lens))) return;
            remaining -= 8u;
            const std::uint64_t key_len = lens[0];
            const std::uint64_t val_len = lens[1];
            if (!key_len || !val_len || key_len > remaining || val_len > remaining - key_len) return;
            if (val_len > max_file_bytes || bytes > max_file_bytes - val_len) return;
            std::string k(static_cast<std::size_t>(key_len), '\0');
            std::vector<std::uint8_t> v(static_cast<std::size_t>(val_len));
            if (!in.read(k.data(), static_cast<std::streamsize>(key_len)) ||
                !in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(val_len)))
                return;
            remaining -= key_len + val_len;
            loaded.emplace(std::move(k), std::move(v));
            bytes += static_cast<std::size_t>(val_len);
        }
        entries = std::move(loaded);
        total_bytes = bytes;
    }

    bool save_to_disk_locked() const {
        if (disk_path.empty()) return true;
        std::error_code ec;
        std::filesystem::create_directories(disk_path.parent_path(), ec);
        static std::atomic<std::uint64_t> write_seq{0};
        const std::uint64_t seq = write_seq.fetch_add(1, std::memory_order_relaxed);
        char suffix[64]{};
        std::snprintf(suffix, std::size(suffix), ".%lu.%lu.%llu.tmp", static_cast<unsigned long>(rt::os::process_id()),
                      static_cast<unsigned long>(rt::os::thread_id()), static_cast<unsigned long long>(seq));
        std::filesystem::path tmp = disk_path;
        tmp += suffix;
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out) return false;
            const DiskHeader header{kDiskMagic, kDiskFormatVersion, static_cast<std::uint32_t>(entries.size()), 0,
                                    version};
            out.write(reinterpret_cast<const char*>(&header), sizeof(header));
            for (const auto& [k, v] : entries) {
                const std::uint32_t lens[2] = {static_cast<std::uint32_t>(k.size()),
                                               static_cast<std::uint32_t>(v.size())};
                out.write(reinterpret_cast<const char*>(lens), sizeof(lens));
                out.write(k.data(), static_cast<std::streamsize>(k.size()));
                out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size()));
            }
            if (!out.good()) return false;
        }
        if (!rt::os::replace_file(tmp, disk_path)) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
        return true;
    }

    void clear() {
        std::lock_guard lock(mutex);
        entries.clear();
        total_bytes = 0;
        if (!disk_path.empty()) {
            std::error_code ec;
            std::filesystem::remove(disk_path, ec);
        }
    }
};

std::filesystem::path default_shader_cache_dir() {
    std::error_code ec;
    const auto tmp = std::filesystem::temp_directory_path(ec);
    if (ec || tmp.empty()) return {};
    return tmp / L"bootytrap_shader_cache";
}

struct ShaderCacheRegistry {
    std::mutex mutex;
    std::map<ShaderCacheKey, std::shared_ptr<ShaderCacheStore>> stores;
    std::atomic<bool> disabled{false};

    HRESULT acquire(const ShaderCacheKey& key, UINT64 version, UINT max_file_bytes,
                    std::shared_ptr<ShaderCacheStore>& out) {
        if (disabled.load(std::memory_order_relaxed)) return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
        std::lock_guard lock(mutex);
        if (disabled.load(std::memory_order_relaxed)) return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
        auto it = stores.find(key);
        if (it != stores.end()) {
            if (it->second->version != version) return DXGI_ERROR_ALREADY_EXISTS;
            ++it->second->live_sessions;
            out = it->second;
            return S_OK;
        }
        auto store = std::make_shared<ShaderCacheStore>();
        store->version = version;
        if (key.mode == D3D12_SHADER_CACHE_MODE_DISK && !key.disk_path.empty()) {
            store->disk_path = key.disk_path;
            std::lock_guard store_lock(store->mutex);
            store->load_from_disk_locked(version, max_file_bytes);
        }
        store->live_sessions = 1;
        stores.emplace(key, store);
        out = std::move(store);
        return S_OK;
    }

    void mark_delete_on_destroy(const std::shared_ptr<ShaderCacheStore>& store) {
        std::lock_guard lock(mutex);
        if (store) store->delete_on_destroy = true;
    }

    void release(const ShaderCacheKey& key, const std::shared_ptr<ShaderCacheStore>& store) {
        std::lock_guard lock(mutex);
        if (!store) return;
        if (store->live_sessions > 0) --store->live_sessions;
        if (store->live_sessions == 0) {
            if (store->delete_on_destroy && !store->disk_path.empty()) {
                std::error_code ec;
                std::filesystem::remove(store->disk_path, ec);
            }
            // Discard both idle MEMORY stores (per D3D12 spec) and idle DISK stores (so reopening reloads from disk).
            const auto it = stores.find(key);
            if (it != stores.end() && it->second == store) stores.erase(it);
        }
    }

    void clear_all() {
        std::vector<std::shared_ptr<ShaderCacheStore>> snapshot;
        {
            std::lock_guard lock(mutex);
            snapshot.reserve(stores.size());
            for (const auto& [k, v] : stores) snapshot.push_back(v);
        }
        for (const auto& store : snapshot) store->clear();
        // Also remove inactive and prior-run disk caches stored in the default cache directory (non-USE_WORKING_DIR).
        const auto default_dir = default_shader_cache_dir();
        if (!default_dir.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(default_dir, ec)) {
                for (const auto& entry : std::filesystem::directory_iterator(default_dir, ec)) {
                    if (ec) break;
                    if (!entry.is_regular_file(ec)) continue;
                    const auto fname = entry.path().filename().wstring();
                    if (fname.rfind(L"bootytrap_sc_", 0) == 0) std::filesystem::remove(entry.path(), ec);
                }
            }
        }
    }
};

ShaderCacheRegistry& process_shader_cache_registry() {
    static auto* registry = new ShaderCacheRegistry();
    return *registry;
}

std::filesystem::path shader_cache_disk_path(const D3D12_SHADER_CACHE_SESSION_DESC& desc,
                                             const VkPhysicalDeviceProperties& gpu_props) {
    std::error_code ec;
    std::filesystem::path dir = (desc.Flags & D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR)
                                    ? std::filesystem::current_path(ec)
                                    : default_shader_cache_dir();
    if (ec || dir.empty()) return {};
    wchar_t name[160]{};
    const auto& g = desc.Identifier;
    if (desc.Flags & D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED) {
        std::swprintf(name, std::size(name),
                      L"bootytrap_sc_%08lx%04x%04x%02x%02x%02x%02x%02x%02x%02x%02x_d%04x_%04x_%08x.bin",
                      static_cast<unsigned long>(g.Data1), g.Data2, g.Data3, g.Data4[0], g.Data4[1], g.Data4[2],
                      g.Data4[3], g.Data4[4], g.Data4[5], g.Data4[6], g.Data4[7], gpu_props.vendorID,
                      gpu_props.deviceID, gpu_props.driverVersion);
    } else {
        std::swprintf(name, std::size(name), L"bootytrap_sc_%08lx%04x%04x%02x%02x%02x%02x%02x%02x%02x%02x.bin",
                      static_cast<unsigned long>(g.Data1), g.Data2, g.Data3, g.Data4[0], g.Data4[1], g.Data4[2],
                      g.Data4[3], g.Data4[4], g.Data4[5], g.Data4[6], g.Data4[7]);
    }
    return dir / name;
}

class ShaderCacheSession final
    : public Child<ShaderCacheSession, ID3D12ShaderCacheSessionStubs, ID3D12Object, ID3D12DeviceChild,
                   ID3D12ShaderCacheSession> {
public:
    // {9a4f1b2c-8d6e-43a7-b152-7e3c9f0d4a81}
    static constexpr GUID kTag{0x9a4f1b2c, 0x8d6e, 0x43a7, {0xb1, 0x52, 0x7e, 0x3c, 0x9f, 0x0d, 0x4a, 0x81}};

    ShaderCacheSession(const D3D12_SHADER_CACHE_SESSION_DESC& desc, const ShaderCacheKey& key,
                       ShaderCacheRegistry& registry, std::shared_ptr<ShaderCacheStore> store)
        : desc_(desc), key_(key), registry_(&registry), store_(std::move(store)) {}

    ~ShaderCacheSession() override {
        if (registry_) registry_->release(key_, store_);
    }

    HRESULT STDMETHODCALLTYPE FindValue(const void* key, UINT key_size, void* value, UINT* value_size) override {
        if (!key || !key_size || !value_size) return E_INVALIDARG;
        if (registry_ && registry_->disabled.load(std::memory_order_relaxed))
            return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
        std::lock_guard lock(store_->mutex);
        const std::string k(static_cast<const char*>(key), key_size);
        const auto it = store_->entries.find(k);
        if (it == store_->entries.end()) return DXGI_ERROR_NOT_FOUND;
        const UINT stored_size = static_cast<UINT>(it->second.size());
        if (!value) {
            *value_size = stored_size;
            return S_OK;
        }
        if (*value_size < stored_size) {
            *value_size = stored_size;
            return DXGI_ERROR_MORE_DATA;
        }
        std::memcpy(value, it->second.data(), stored_size);
        *value_size = stored_size;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE StoreValue(const void* key, UINT key_size, const void* value, UINT value_size) override {
        if (!key || !key_size || !value || !value_size) return E_INVALIDARG;
        if (registry_ && registry_->disabled.load(std::memory_order_relaxed))
            return DXGI_ERROR_NOT_CURRENTLY_AVAILABLE;
        std::lock_guard lock(store_->mutex);
        const std::string k(static_cast<const char*>(key), key_size);
        if (store_->entries.find(k) != store_->entries.end()) return DXGI_ERROR_ALREADY_EXISTS;
        if (desc_.Mode == D3D12_SHADER_CACHE_MODE_MEMORY) {
            const UINT max_entries = desc_.MaximumInMemoryCacheEntries ? desc_.MaximumInMemoryCacheEntries
                                                                       : ShaderCacheStore::kDefaultMaxMemoryEntries;
            const UINT max_bytes = desc_.MaximumInMemoryCacheSizeBytes ? desc_.MaximumInMemoryCacheSizeBytes
                                                                       : ShaderCacheStore::kDefaultMaxMemoryBytes;
            if (store_->entries.size() >= max_entries || value_size > max_bytes ||
                store_->total_bytes > max_bytes - value_size)
                return DXGI_ERROR_CACHE_FULL;
        } else {
            const UINT max_file_bytes = desc_.MaximumValueFileSizeBytes ? desc_.MaximumValueFileSizeBytes
                                                                        : ShaderCacheStore::kDefaultMaxValueFileBytes;
            if (value_size > max_file_bytes || store_->total_bytes > max_file_bytes - value_size)
                return DXGI_ERROR_CACHE_FULL;
        }
        const auto* bytes = static_cast<const std::uint8_t*>(value);
        auto [it, inserted] = store_->entries.emplace(k, std::vector<std::uint8_t>(bytes, bytes + value_size));
        store_->total_bytes += value_size;
        if (desc_.Mode == D3D12_SHADER_CACHE_MODE_DISK && !store_->save_to_disk_locked()) {
            store_->total_bytes -= value_size;
            store_->entries.erase(it);
            return E_FAIL;
        }
        return S_OK;
    }

    void STDMETHODCALLTYPE SetDeleteOnDestroy() override {
        if (registry_) registry_->mark_delete_on_destroy(store_);
    }

#if defined(_MSC_VER) || !defined(_WIN32)
    D3D12_SHADER_CACHE_SESSION_DESC STDMETHODCALLTYPE GetDesc() override { return desc_; }
#else
    D3D12_SHADER_CACHE_SESSION_DESC* STDMETHODCALLTYPE GetDesc(D3D12_SHADER_CACHE_SESSION_DESC* out) override {
        *out = desc_;
        return out;
    }
#endif

private:
    D3D12_SHADER_CACHE_SESSION_DESC desc_{};
    ShaderCacheKey key_{};
    ShaderCacheRegistry* registry_ = nullptr;
    std::shared_ptr<ShaderCacheStore> store_;
};

HRESULT STDMETHODCALLTYPE Device::CreatePipelineLibrary(const void* blob, SIZE_T size, REFIID riid, void** out) {
    constexpr auto method = "ID3D12Device1::CreatePipelineLibrary";
    // A refused blob leaves *out as it was, as the host runtime does; a wrong interface nulls it (hand_out).
    if (size > 0) {
        const HRESULT checked = PipelineLibrary::check_blob(blob, size);
        if (FAILED(checked)) return d3d12_trace::result(method, checked);
    }
    if (!out) return d3d12_trace::result(method, S_FALSE);
    *out = nullptr;
    auto* lib = new PipelineLibrary();
    lib->attach_device(identity());
    return d3d12_trace::result(method, hand_out(lib, riid, out));
}

HRESULT STDMETHODCALLTYPE Device::CreateShaderCacheSession(const D3D12_SHADER_CACHE_SESSION_DESC* desc, REFIID riid,
                                                           void** out) {
    constexpr auto method = "ID3D12Device9::CreateShaderCacheSession";
    if (out) *out = nullptr;
    if (!desc) return d3d12_trace::result(method, E_INVALIDARG);
    const GUID zero_guid{};
    if (std::memcmp(&desc->Identifier, &zero_guid, sizeof(GUID)) == 0)
        return d3d12_trace::result(method, E_INVALIDARG);
    if (desc->Mode != D3D12_SHADER_CACHE_MODE_MEMORY && desc->Mode != D3D12_SHADER_CACHE_MODE_DISK)
        return d3d12_trace::result(method, E_INVALIDARG);
    constexpr UINT kKnownFlags = D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED | D3D12_SHADER_CACHE_FLAG_USE_WORKING_DIR;
    if (UINT(desc->Flags) & ~kKnownFlags) return d3d12_trace::result(method, E_INVALIDARG);
    if (!out) return d3d12_trace::result(method, S_FALSE);
    std::wstring disk_path;
    if (desc->Mode == D3D12_SHADER_CACHE_MODE_DISK) {
        VkPhysicalDeviceProperties props{};
        if (state_.info.get_instance_proc && state_.info.instance && state_.info.physical) {
            if (const auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(
                    state_.info.get_instance_proc(state_.info.instance, "vkGetPhysicalDeviceProperties")))
                get_props(state_.info.physical, &props);
        }
        const auto path = shader_cache_disk_path(*desc, props);
        if (path.empty()) return d3d12_trace::result(method, E_FAIL);
        disk_path = path.wstring();
    }
    const ShaderCacheKey key{desc->Identifier, desc->Mode, std::move(disk_path)};
    auto& registry = process_shader_cache_registry();
    const UINT max_file_bytes = desc->MaximumValueFileSizeBytes ? desc->MaximumValueFileSizeBytes
                                                                : ShaderCacheStore::kDefaultMaxValueFileBytes;
    std::shared_ptr<ShaderCacheStore> store;
    if (const HRESULT hr = registry.acquire(key, desc->Version, max_file_bytes, store); FAILED(hr))
        return d3d12_trace::result(method, hr);
    auto* session = new ShaderCacheSession(*desc, key, registry, std::move(store));
    session->attach_device(identity());
    return d3d12_trace::result(method, hand_out(session, riid, out));
}

HRESULT STDMETHODCALLTYPE Device::ShaderCacheControl(D3D12_SHADER_CACHE_KIND_FLAGS kinds,
                                                     D3D12_SHADER_CACHE_CONTROL_FLAGS control) {
    constexpr auto method = "ID3D12Device9::ShaderCacheControl";
    constexpr UINT kKnownKinds = D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER |
                                 D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CONVERSIONS |
                                 D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED |
                                 D3D12_SHADER_CACHE_KIND_FLAG_APPLICATION_MANAGED;
    constexpr UINT kKnownControls = D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE |
                                    D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE | D3D12_SHADER_CACHE_CONTROL_FLAG_CLEAR;
    if (!kinds || (UINT(kinds) & ~kKnownKinds) || !control || (UINT(control) & ~kKnownControls))
        return d3d12_trace::result(method, E_INVALIDARG);
    if ((control & D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE) && (control & D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE))
        return d3d12_trace::result(method, E_INVALIDARG);
    auto& registry = process_shader_cache_registry();
    if (kinds & D3D12_SHADER_CACHE_KIND_FLAG_APPLICATION_MANAGED) {
        if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_CLEAR) registry.clear_all();
        if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE)
            registry.disabled.store(true, std::memory_order_relaxed);
        if (control & D3D12_SHADER_CACHE_CONTROL_FLAG_ENABLE)
            registry.disabled.store(false, std::memory_order_relaxed);
    }
    return d3d12_trace::result(method, S_OK);
}
}  // namespace vkd
}  // namespace rt::d3d12
