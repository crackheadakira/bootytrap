// The Vulkan pipeline cache: seeding, leases, saving, and eviction of idle compute pipelines.
#include "d3d12/vk/device.h"
#include "os/clock.h"

namespace rt::d3d12 {
namespace vkd {
// The pipelines build stage writes its cache beside bootytrap.exe, independently of the working directory.
std::filesystem::path pipeline_cache_path() {
    std::wstring path(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
    if (!length || length >= path.size()) return {};
    path.resize(length);
    return std::filesystem::path(path).parent_path() / L"pipeline_cache.bin";
}

// A corpus cache may be several GiB. Keep the read-only view alive through vkCreatePipelineCache
// and deny writers while the view is in use.
class PipelineCacheSeed {
public:
    explicit PipelineCacheSeed(const std::filesystem::path& path) {
        if (path.empty()) return;
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) return;
        LARGE_INTEGER length{};
        constexpr auto header_size = static_cast<LONGLONG>(sizeof(VkPipelineCacheHeaderVersionOne));
        if (!GetFileSizeEx(file_, &length) || length.QuadPart < header_size)
            return;
        const HANDLE mapping = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) return;
        data_ = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);
        if (data_) size_ = static_cast<std::size_t>(length.QuadPart);
    }

    ~PipelineCacheSeed() {
        if (data_) UnmapViewOfFile(data_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
    }

    PipelineCacheSeed(const PipelineCacheSeed&) = delete;
    PipelineCacheSeed& operator=(const PipelineCacheSeed&) = delete;

    const void* data() const { return data_; }
    std::size_t size() const { return size_; }

    bool compatible(const bootytrap::cached_pso::Identity& identity) const {
        static_assert(sizeof(VkPipelineCacheHeaderVersionOne) == 32);
        VkPipelineCacheHeaderVersionOne header{};
        // The header is little-endian, like the host. The driver interprets the opaque payload.
        std::memcpy(&header, data_, sizeof(header));
        return header.headerSize == sizeof(header) && header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
               header.vendorID == identity.vendor && header.deviceID == identity.device &&
               std::memcmp(header.pipelineCacheUUID, identity.cache_uuid, VK_UUID_SIZE) == 0;
    }

private:
    HANDLE file_ = INVALID_HANDLE_VALUE;
    const void* data_ = nullptr;
    std::size_t size_ = 0;
};

VkPipelineCache create_seeded_pipeline_cache(PFN_vkCreatePipelineCache create_cache, VkDevice device,
                                             const bootytrap::cached_pso::Identity& identity) {
    const PipelineCacheSeed seed(pipeline_cache_path());
    if (!seed.data()) return VK_NULL_HANDLE;
    if (!seed.compatible(identity)) {
        BT_INFO("d3d12", "pipeline_cache.bin does not match this Vulkan device\n");
        return VK_NULL_HANDLE;
    }
    const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                                           nullptr, 0, seed.size(), seed.data()};
    VkPipelineCache cache = VK_NULL_HANDLE;
    if (create_cache(device, &create, nullptr, &cache) != VK_SUCCESS) {
        BT_INFO("d3d12", "Vulkan declined the pipeline cache seed\n");
        return VK_NULL_HANDLE;
    }
    BT_INFO("d3d12", "loaded %zu bytes from pipeline_cache.bin\n", seed.size());
    return cache;
}

VkPipelineCache DeviceState::pipeline_cache() {
    std::call_once(pipeline_cache_once, [this] {
        const auto& vk = context->vk;
        if (!vk.vkCreatePipelineCache || !vk.vkDestroyPipelineCache) return;
        pipeline_cache_handle = create_seeded_pipeline_cache(vk.vkCreatePipelineCache, info.device, pso_identity);
        if (pipeline_cache_handle) {
            start_cache_saver();
            return;
        }
        const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &pipeline_cache_handle) != VK_SUCCESS)
            pipeline_cache_handle = VK_NULL_HANDLE;
        else
            start_cache_saver();
    });
    // Without EXTERNALLY_SYNCHRONIZED_BIT the driver synchronizes concurrent pipeline creation using this cache.
    return pipeline_cache_handle;
}

void DeviceState::track_compute_pipeline(const std::shared_ptr<bootytrap::DeferredCompile>& deferred) {
    if (evict_idle_ms() <= 0) return;
    std::lock_guard lock(compute_tracked_mutex);
    compute_tracked.push_back(deferred);
    if (!compute_sweeper.joinable())
        compute_sweeper = std::thread([this] {
            while (!compute_sweeper_stop.load()) {
                for (int i = 0; i < 300 && !compute_sweeper_stop.load(); ++i) rt::os::sleep_ms(100);
                sweep_compute_pipelines();
            }
        });
}

void DeviceState::sweep_compute_pipelines() {
    std::vector<std::shared_ptr<bootytrap::DeferredCompile>> live;
    {
        std::lock_guard lock(compute_tracked_mutex);
        std::erase_if(compute_tracked, [](const auto& w) { return w.expired(); });
        for (const auto& w : compute_tracked)
            if (auto d = w.lock()) live.push_back(std::move(d));
    }
    const std::int64_t now = bootytrap::DeferredCompile::now_ms();
    std::size_t compiled = 0, evicted = 0;
    for (const auto& d : live) {
        if (const VkPipeline p = d->evict_if_idle(now, evict_idle_ms())) {
            context->vk.vkDestroyPipeline(info.device, p, nullptr);
            bootytrap::stats::compute_evictions.hit();
            ++evicted;
        } else {
            std::lock_guard lock(d->mutex);
            compiled += d->done && d->pipeline;
        }
    }
    bootytrap::stats::compute_described = std::int64_t(live.size());
    bootytrap::stats::compute_compiled = std::int64_t(compiled);
    if (evicted)
        BT_DEBUG("d3d12", "compute pipelines: %zu described, %zu compiled, %zu evicted now\n",
                     live.size(), compiled, evicted);
}

DeviceState::PipelineCacheRef DeviceState::lease_pipeline_cache() {
    if (pipeline_cache_from_file()) return PipelineCacheRef(pipeline_cache(), [](VkPipelineCache) {});
    const auto& vk = context->vk;
    if (!vk.vkCreatePipelineCache || !vk.vkDestroyPipelineCache) return {};
    std::lock_guard lock(pipeline_cache_mutex);
    if (!pipeline_cache_current || pipeline_cache_uses >= kPipelinesPerCache) {
        const VkPipelineCacheCreateInfo create{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        VkPipelineCache cache = VK_NULL_HANDLE;
        if (vk.vkCreatePipelineCache(info.device, &create, nullptr, &cache) != VK_SUCCESS) return pipeline_cache_current;
        const auto destroy = vk.vkDestroyPipelineCache;
        const VkDevice dev = info.device;
        pipeline_cache_current = PipelineCacheRef(cache, [destroy, dev](VkPipelineCache c) { destroy(dev, c, nullptr); });
        pipeline_cache_uses = 0;
    }
    ++pipeline_cache_uses;
    return pipeline_cache_current;
}

void DeviceState::start_cache_saver() {
    if (!sw::get(sw::PIPELINE_CACHE_SAVE) || !context->vk.vkGetPipelineCacheData || pipeline_cache_path().empty())
        return;
    cache_saver = std::thread([this] {
        std::size_t saved = 0;
        std::unique_lock lock(cache_saver_mutex);
        while (!cache_saver_wake.wait_for(lock, std::chrono::seconds(60), [this] { return cache_saver_stop; })) {
            lock.unlock();
            saved = save_pipeline_cache(saved);
            lock.lock();
        }
    });
}

void DeviceState::stop_cache_saver() {
    if (!cache_saver.joinable()) return;
    {
        std::lock_guard lock(cache_saver_mutex);
        cache_saver_stop = true;
    }
    cache_saver_wake.notify_all();
    cache_saver.join();
}

std::size_t DeviceState::save_pipeline_cache(std::size_t saved) {
    const auto& vk = context->vk;
    std::size_t size = 0;
    if (vk.vkGetPipelineCacheData(info.device, pipeline_cache_handle, &size, nullptr) != VK_SUCCESS || size <= saved)
        return saved;
    std::vector<std::uint8_t> data(size);
    const VkResult got = vk.vkGetPipelineCacheData(info.device, pipeline_cache_handle, &size, data.data());
    if (got != VK_SUCCESS && got != VK_INCOMPLETE) return saved;
    data.resize(size);
    const std::filesystem::path path = pipeline_cache_path();
    std::filesystem::path temp = path;
    temp += L".tmp";
    if (std::FILE* f = _wfopen(temp.c_str(), L"wb")) {
        const bool written = std::fwrite(data.data(), 1, data.size(), f) == data.size();
        const bool closed = std::fclose(f) == 0;
        if (written && closed && MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            BT_DEBUG("d3d12", "pipeline cache saved (%zu MiB)\n", data.size() >> 20);
            return data.size();
        }
        DeleteFileW(temp.c_str());
    }
    return saved;
}
}  // namespace vkd
}  // namespace rt::d3d12
