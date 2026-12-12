// DeviceState: the Vulkan state a Device shares with its resources, heaps and pipelines.
#pragma once

#include "d3d12/vk/internal.h"
#include "memory/write_tracker.h"

#include <deque>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace rt::d3d12 {
namespace vkd {
// What a device's children need from it, kept apart from the COM class so children can hold a plain pointer.
struct DeviceState {
    VulkanDeviceInfo info;
    std::vector<std::uint32_t> families;

    template<typename CreateInfo>
    void share(CreateInfo& create) const {
        if (families.size() < 2) return;
        create.sharingMode = VK_SHARING_MODE_CONCURRENT;
        create.queueFamilyIndexCount = std::uint32_t(families.size());
        create.pQueueFamilyIndices = families.data();
    }
    std::unique_ptr<bootytrap::VulkanContext> context;
    VkPhysicalDeviceMemoryProperties memory{};
    // D3D-96: upload-heap buffers prefer DEVICE_LOCAL | HOST_VISIBLE memory, so the GPU reads them from VRAM. Only
    // with Resizable BAR (bootytrap::resizable_bar); BOOTYTRAP_UPLOAD_SYSMEM=1 keeps them in system memory to compare.
    bool upload_in_vram = false;
    // D3D-299: the first texture or default-heap buffer that lands outside device-local memory is logged, once.
    mutable std::once_flag spill_logged;

    // What D3D12_OPTIONS1 answers with: the physical device's own subgroup facts, read on first use.
    struct SubgroupFacts {
        UINT lane_min = 0;
        UINT lane_max = 0;
        bool wave_ops = false;
    };
    SubgroupFacts subgroups;
    std::once_flag subgroups_once;
    // VkPhysicalDeviceMeshShaderPropertiesEXT, read on first use by a mesh PSO; zeros when it cannot be asked.
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
    bool mesh_properties_read = false;
    std::mutex mesh_properties_mutex;
    PFN_vkGetPhysicalDeviceFormatProperties format_properties = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties image_format_properties = nullptr;
    PFN_vkGetPhysicalDeviceImageFormatProperties2 image_format_properties2 = nullptr;
    PFN_vkGetDeviceImageMemoryRequirements image_requirements = nullptr;  // Vulkan 1.3 or VK_KHR_maintenance4
    LUID luid{};       // VkPhysicalDeviceIDProperties::deviceLUID; zero when the driver reports none
    bootytrap::cached_pso::Identity pso_identity;  // what GetCachedBlob records and CachedPSO is checked against
    std::once_flag pipeline_cache_once;
    VkPipelineCache pipeline_cache_handle = VK_NULL_HANDLE;

    VkPipelineCache pipeline_cache();

    // The pipeline cache a creation uses, held until it is done. By default a fresh in-memory cache that is replaced
    // every kPipelinesPerCache creations: RADV keeps every shader a cache has seen until the cache is destroyed, and
    // the title creates 25,000+ pipelines at boot and more variants in play, so one cache for the whole run grew the
    // process past 27 GiB in two minutes (run mem6; 5.9 GiB flat with RADV_DEBUG=nocache, run mem7). A replaced
    // cache is destroyed when its last creation returns, and RADV frees the shaders no live pipeline holds. Runs
    // reuse compiles through Mesa's disk cache. BOOTYTRAP_PIPELINE_CACHE=file keeps the one cache seeded from and saved
    // to pipeline_cache.bin instead.
    // Compute pipelines that compile on use, swept every 30 s: one no dispatch needed for kEvictIdle (default 180 s,
    // BOOTYTRAP_PIPELINE_EVICT_S, 0 off) is destroyed and compiled again if it is needed later, from Mesa's disk cache.
    std::mutex compute_tracked_mutex;
    std::vector<std::weak_ptr<bootytrap::DeferredCompile>> compute_tracked;
    std::thread compute_sweeper;
    std::atomic<bool> compute_sweeper_stop{false};

    static std::int64_t evict_idle_ms() { return std::int64_t(sw::get(sw::PIPELINE_EVICT_S)) * 1000; }

    void track_compute_pipeline(const std::shared_ptr<bootytrap::DeferredCompile>& deferred);

    void sweep_compute_pipelines();

    void stop_compute_sweeper() {
        compute_sweeper_stop = true;
        if (compute_sweeper.joinable()) compute_sweeper.join();
    }

    using PipelineCacheRef = std::shared_ptr<std::remove_pointer_t<VkPipelineCache>>;
    static constexpr unsigned kPipelinesPerCache = 2048;
    std::mutex pipeline_cache_mutex;
    PipelineCacheRef pipeline_cache_current;
    unsigned pipeline_cache_uses = 0;

    static bool pipeline_cache_from_file() { return sw::get(sw::PIPELINE_CACHE) == "file"; }

    PipelineCacheRef lease_pipeline_cache();

    // The pipeline cache goes back to pipeline_cache.bin (where it was seeded from) once a minute while it grows, so
    // the pipelines a run compiled are cache hits in the next one. Written to a temporary file and moved over the old
    // one, so a run that is killed mid-write keeps the previous cache. BOOTYTRAP_PIPELINE_CACHE_SAVE=0 turns it off.
    std::thread cache_saver;
    std::mutex cache_saver_mutex;
    std::condition_variable cache_saver_wake;
    bool cache_saver_stop = false;

    void start_cache_saver();

    void stop_cache_saver();

    // Writes the cache when it is larger than `saved` bytes; returns the size it now has on disk.
    std::size_t save_pipeline_cache(std::size_t saved);

    QueueClock clock;  // what every queue's GetClockCalibration uses
    PFN_vkGetPhysicalDeviceFormatProperties2 format_properties2 = nullptr;
    // True when VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 lacks native STORAGE_IMAGE but mutable R32_UINT+{R32_UINT,E5B9G9R9}
    // is supported, so R9G9B9E5_SHAREDEXP UAV textures are backed by R32_UINT with separate storage/sampled views.
    bool r9g9b9e5_uav_emulated = false;

    // Cached physical-device no-attachment sample counts for D3D12_OPTIONS19.
    UINT no_output_sample_counts = 0;
    float max_sampler_lod_bias = 0;
    D3D12_CONSERVATIVE_RASTERIZATION_TIER conservative_raster_tier = D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED;
    bool conservative_post_depth_coverage = false;
    // VkPhysicalDeviceDepthStencilResolveProperties: the modes a depth or stencil ResolveSubresourceRegion can use.
    VkResolveModeFlags depth_resolve_modes = 0;
    VkResolveModeFlags stencil_resolve_modes = 0;

    // VK_EXT_host_image_copy; null unless the device enabled it and its copies accept GENERAL.
    PFN_vkCopyMemoryToImageEXT copy_memory_to_image = nullptr;
    PFN_vkCopyImageToMemoryEXT copy_image_to_memory = nullptr;
    PFN_vkTransitionImageLayoutEXT transition_image_layout = nullptr;
    // VK_EXT_external_memory_host; null unless info.host_pointer_alignment is set and the entry point loaded.
    PFN_vkGetMemoryHostPointerPropertiesEXT get_host_pointer_properties = nullptr;

    // WriteToSubresource/ReadFromSubresource without host image copy: one staging copy at a time, submitted to
    // the device's VkQueue and waited for. Created on first use.
    std::mutex staging_mutex;
    // The memory an in-place image's bind names (Resource::create_in_place_image): an unpatched Wine reads the
    // handle, and an unpatched RADV refuses the bind as too small for the image
    VkDeviceMemory in_place_memory = VK_NULL_HANDLE;
    // Device-local 64 KiB tiles for title textures (title_tiles): blocks of kBlock, each one TileHeapAllocation;
    // a freed tile waits kQuarantine title_tiles calls before it is handed out again (a game queue may still read it).
    struct TilePool {
        static constexpr VkDeviceSize kBlock = VkDeviceSize(64) << 20;
        static constexpr std::uint64_t kQuarantine = 512;
        std::vector<std::shared_ptr<const bootytrap::TileHeapAllocation>> blocks;
        std::vector<std::pair<std::uint32_t, std::uint32_t>> free;  // (block, tile)
        std::deque<std::pair<std::uint64_t, std::pair<std::uint32_t, std::uint32_t>>> quarantine;
        std::uint64_t calls = 0;
        std::uint32_t memory_type = UINT32_MAX;
    } tile_pool;  // under staging_mutex
    std::unique_ptr<bootytrap::VulkanQueue> staging_queue;

    // The GPU address arena (docs/d3d12_vulkan.md section 3.3): one host-visible, device-addressable VkBuffer that
    // stands in for the console's GPU address space. A console VA is an offset in it, and heap_base (push-constant
    // dwords 32-33) is its device address. It is at most 4 GiB, so every VA fits the 32-bit descriptor-table
    // pointers some shaders use, and no larger than the device's maxBufferSize and maxMemoryAllocationSize
    // (memory/arena_size.h). The first 64 KiB are never handed out, so no resource has VA 0.
    struct Arena {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint8_t* mapped = nullptr;
        VkDeviceAddress address = 0;
        VkDeviceSize size = 0;
        std::uint32_t memory_type = 0;
        std::mutex mutex;
        std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> size, inside `runtime` only
        // The layer's own ranges (reserve_runtime_blocks): process address space reserved so the title's allocator
        // never maps there. Every other arena offset is a title VA, which mirrors the title's memory at that address.
        std::vector<std::pair<VkDeviceSize, VkDeviceSize>> runtime;  // offset, size

        // The high-water mark (D3D-55, open question 5): the arena's size is a guess until a run measures it.
        // `peak_end` is the highest end offset ever handed out, the size the arena must have; `peak_in_use` is the
        // most bytes live at once, which differs from it by fragmentation.
        bool log = false;  // BOOTYTRAP_ARENA_LOG=1: one line per VA handed out
        VkDeviceSize in_use = 0, peak_in_use = 0, peak_end = 0;
        VkDeviceSize use_in_use[4] = {}, use_peak[4] = {};
        std::uint64_t allocations = 0, failures = 0;

        // Backed on demand (docs/sparse_gpu_va.md, the arena inside the window): with the window and placed mapping,
        // `mapped` is reserved process address space and each 64 MiB chunk gets its memory when a range in it is first
        // handed out, placed-mapped at its offset there and bound into the window's first buffer by the next flush.
        // sp36-sp38: the whole 4 GiB in VRAM up front left too little for the streamed textures.
        static constexpr VkDeviceSize kChunk = VkDeviceSize(64) << 20;
        bool lazy = false;
        std::vector<VkDeviceMemory> chunks;
        std::vector<std::size_t> unbound_chunks;  // chunks the window has not bound yet (flush_window)
    } arena;

    std::uint32_t sparse_buffer_memory_types = 0;
    bool sparse_image_tiles = false;

    // The sparse GPU window (docs/sparse_gpu_va.md): the console's GPU address space from VA 0 as sparse buffers of
    // kBuffer bytes at consecutive device addresses (bufferDeviceAddressCaptureReplay), so console VA v is at base + v
    // and one pointer reaches across the buffers. BOOTYTRAP_WINDOW=1 creates it; BOOTYTRAP_WINDOW_GB sizes it (default
    // 72: the retail title reserves up to about 0x1100000000). The arena's memory is bound at [0, arena size) and its
    // buffer becomes buffers[0], so every arena use and every heap_base + VA reach the same pages; the title's physical
    // pages queue slot 31 maps for the GPU are bound over it, and above it, as copies of XMem's pages in slices
    // (window_slice), kept current from DirectStorage's writes.
    // A title page (an XMem section and the offset of its 64 KiB page in it): the one GPU copy all its VAs share.
    struct SectionPage {
        void* section = nullptr;
        std::uint64_t offset = 0;
        bool operator==(const SectionPage&) const = default;
    };
    struct SectionPageHash {
        std::size_t operator()(const SectionPage& p) const {
            return std::hash<std::uint64_t>()(reinterpret_cast<std::uintptr_t>(p.section) * 0x9E3779B97F4A7C15ull ^ p.offset);
        }
    };
    struct WindowBlock {  // kBlock bytes of page slots, host-visible (VRAM through Resizable BAR when the device has it)
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::uint8_t* mapped = nullptr;
    };
    struct Backed {
        std::uint32_t slot;
        std::uint32_t vas;  // window VAs bound to it
    };
    struct Window {
        static constexpr VkDeviceSize kBuffer = 0xFFC00000;  // below maxBufferSize, a multiple of the 4 MiB RADV needs
        static constexpr VkDeviceSize kPage = 0x10000;
        static constexpr VkDeviceSize kBlock = VkDeviceSize(64) << 20;  // page slots are allocated in blocks of this
        static constexpr std::uint32_t kSlotsPerBlock = std::uint32_t(kBlock / kPage);
        static constexpr std::uint64_t kSlotQuarantine = 256;  // flushes before a freed slot is reused
        std::vector<VkBuffer> buffers;
        VkDeviceAddress base = 0;
        VkDeviceSize size = 0;
        std::uint32_t memory_types = 0;              // what its buffers can bind
        VkSemaphore progress = VK_NULL_HANDLE;       // timeline: one value per vkQueueBindSparse
        std::uint64_t value = 0;
        VkDeviceSize arena_bound = 0;                // [0, arena_bound) shows the arena's memory where no title page is
        bool arena_pending = false;                  // the arena's bind, made by the first flush
        VkBuffer arena_own_buffer = VK_NULL_HANDLE;  // the arena's own buffer, replaced by buffers[0]
        // Bind on reference (docs/sparse_gpu_va.md section 6): a map event records where a VA's page lives; the page
        // gets a slot, a copy and its bind only when a submission reads that VA as memory. BOOTYTRAP_WINDOW_BIND_ALL=1
        // binds every mapped page, as before (the check mode).
        bool bind_all = false;
        std::unordered_map<std::uint64_t, SectionPage> mapped;  // VA -> the title page slot 31 / XMem mapped there
        std::unordered_map<std::uint64_t, SectionPage> bound;   // VA -> the title page bound there
        std::unordered_map<SectionPage, Backed, SectionPageHash> backed;
        // Title memory in GPU memory slabs (title_memory.h): VA -> the slab memory and offset bound there itself, no
        // slot and no copy (XMem's slab events)
        std::unordered_map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>> direct;
        std::uint64_t direct_bound = 0;
        std::vector<WindowBlock> blocks;
        std::vector<std::uint32_t> free_slots;
        std::deque<std::pair<std::uint64_t, std::uint32_t>> quarantine;  // (flush it was freed at, slot)
        std::uint64_t flushes = 0;
        // Title-placed buffers whose pages could not be imported, as window ranges (mirrors): their pages are copied
        // from the title's memory each time a submission references them, like sync_title_mirror's mirrors were.
        std::mutex mirrors_mutex;
        std::map<std::uint64_t, std::uint64_t> mirrors;  // start -> size
        std::unordered_map<std::uint64_t, std::uint32_t> mirror_pages;  // page -> mirrors that touch it
        // Title CPU memory submissions read that no mirror or GPU page map covers (a constant ring in XMem memory,
        // sp60): bound as mirror pages, page -> the flush that last referenced it. Frees are not seen, so a page
        // unreferenced for kCpuPageIdle flushes is unbound.
        static constexpr std::uint64_t kCpuPageIdle = 1024;
        std::unordered_map<std::uint64_t, std::uint64_t> cpu_pages;
        std::unordered_set<std::uint64_t> cpu_unreadable;  // referenced pages with nothing readable, retried later
        std::vector<std::pair<std::uint64_t, std::uint64_t>> mirrors_gone;  // ranges to unbind at the next flush
        // Pages below arena_bound bound to title memory, not the arena: a bit per 64 KiB page (a std::set was a third of
        // flush_window's own time with the stream pool's page churn, sp523)
        struct PageBits {
            std::vector<std::uint64_t> words;
            void insert(std::uint64_t va) {
                const std::uint64_t i = va / kPage;
                if (i / 64 >= words.size()) words.resize(i / 64 + 1);
                words[i / 64] |= std::uint64_t(1) << (i % 64);
            }
            void erase(std::uint64_t va) {
                const std::uint64_t i = va / kPage;
                if (i / 64 < words.size()) words[i / 64] &= ~(std::uint64_t(1) << (i % 64));
            }
            bool count(std::uint64_t va) const {
                const std::uint64_t i = va / kPage;
                return i / 64 < words.size() && (words[i / 64] >> (i % 64)) & 1;
            }
        } title_pages;
        // Placed descriptor heaps whose title memory is on slabs: their arena pages bound to that slab memory itself
        // (no copies), or back to the arena (null memory) when the heap goes; drained by the next flush
        std::mutex heap_binds_mutex;
        std::vector<std::tuple<std::uint64_t, VkDeviceMemory, VkDeviceSize>> heap_binds;
        std::mutex bound_mutex;               // DEBUG: every page bound to title memory, for the residency report
        std::unordered_set<std::uint64_t> bound_pages;
        std::vector<rt::xmem::GpuPageEvent> events;
        // ASYNC_SUBMIT: page events cut at each held queue operation (stage_window), bound by the flush of the
        // submission they belong to and no earlier one
        struct Stage {
            std::uint64_t id;
            std::vector<rt::xmem::GpuPageEvent> events;
        };
        std::mutex stage_mutex;
        std::deque<Stage> stages;
        std::uint64_t stage_id = 0;
        // Opaque binds of shared render targets (Resource::bind_shared_target), made by the next flush
        struct ImageBinds {
            VkImage image;
            std::vector<VkSparseMemoryBind> binds;
        };
        std::mutex image_binds_mutex;
        std::vector<ImageBinds> image_binds;
        // Slab-backed buffers the window cannot hold in one of its buffers (Resource::create_mirror_buffer), under
        // image_binds_mutex
        struct BufferBinds {
            VkBuffer buffer;
            std::vector<VkSparseMemoryBind> binds;
        };
        std::vector<BufferBinds> buffer_binds;
        std::uint64_t pages_bound = 0, pages_unbound = 0, pages_copied = 0, bind_calls = 0, failed = 0;
        std::uint64_t hazard_binds = 0, hazard_waits = 0;  // slot-31 remaps bound after all earlier GPU work
        std::uint64_t cpu_pages_bound = 0;
    } window;

    // A free page slot: from the free list, else a new block. Blocks are host-visible (VRAM first) so pages are copied
    // in by the CPU. Imports of the sections themselves were tried first (run prof2): amdgpu validates every page of a
    // user-pointer allocation at each submission, which took 85% of the game's time in the kernel.
    bool window_slot(std::uint32_t& slot);

    std::pair<VkDeviceMemory, VkDeviceSize> slot_backing(std::uint32_t slot) const {
        return {window.blocks[slot / Window::kSlotsPerBlock].memory, VkDeviceSize(slot % Window::kSlotsPerBlock) * Window::kPage};
    }
    std::uint8_t* slot_mapped(std::uint32_t slot) const {
        return window.blocks[slot / Window::kSlotsPerBlock].mapped + VkDeviceSize(slot % Window::kSlotsPerBlock) * Window::kPage;
    }

    // Copies the title's page into its slot.
    // DEBUG (BOOTYTRAP_GPU_MARKERS): a mirror page about to be copied again from the title, whose GPU copy changed
    // since the last copy: what the GPU wrote there is lost (sp61: the hung shader keeps an allocator in such a
    // buffer). A hash of each slot's last copy tells the GPU's writes (slot changed) from the title's (title changed).
    std::uint64_t mirror_recopies = 0, mirror_overwrites = 0, mirror_cpu_changes = 0, mirror_both = 0;
    std::unordered_set<std::uint64_t> overwritten_pages;
    std::unordered_map<std::uint32_t, std::uint64_t> slot_copy_hash;
    bool recopy_check = false;
    // DEBUG: BOOTYTRAP_RECOPY_CHECK=1 hashes every window page copy, reading the slot back from VRAM through the BAR
    // (uncached: sp118's submits took up to 6 s with it), to tell GPU writes a recopy overwrites. Was part of
    // BOOTYTRAP_GPU_MARKERS, whose breadcrumbs are cheap enough to be on by default
    static bool recopy_check_on() { return sw::get(sw::RECOPY_CHECK); }
    static std::uint64_t page_hash(const std::uint8_t* p);
    void note_mirror_overwrite(std::uint64_t va, std::uint32_t slot);
    void note_mirror_copied(std::uint32_t slot) {
        if (recopy_check_on()) slot_copy_hash[slot] = page_hash(slot_mapped(slot));
    }

    // Mirror pages: the title bytes each slot was last filled from, as (VA, hash). A reference copies a page again only
    // when the title has changed it since, so what the GPU wrote there survives (sp70: 121 copies over GPU writes in
    // 48 pages, the GPU's 0xffffffff replaced by the title's stale zeros) and an unchanged page costs no VRAM write.
    std::unordered_map<std::uint32_t, std::pair<std::uint64_t, std::uint64_t>> mirror_source;
    std::uint64_t mirror_unchanged = 0;

    void copy_window_page(const SectionPage& page, std::uint32_t slot);

    // The bytes [begin, end) of a section page, written by DirectStorage, into its slot: the rest of the slot keeps what
    // the GPU wrote there
    void copy_window_bytes(const SectionPage& page, std::uint32_t slot, std::uint32_t begin, std::uint32_t end);

    // DEBUG (BOOTYTRAP_GPU_MARKERS): a section page (title memory XMem maps for the GPU) copied into its slot again,
    // as DirectStorage's writes are, while the slot holds GPU writes made since its last copy: they are lost (sp107:
    // BVH node headers a pass wrote read back as the buffer's initial boxes)
    std::uint64_t section_recopies = 0, section_overwrites = 0;
    bool section_recopy_check = false;  // set around DirectStorage's re-copies: the only copy over a page in place
    std::unordered_set<std::uint64_t> overwritten_sections;
    void note_section_overwrite(const SectionPage& page, std::uint32_t slot, const std::uint8_t* title);

    // DEBUG (BOOTYTRAP_GPU_MARKERS): what the GPU reads at `va` (up to the page end, at most `n` bytes into `gpu`)
    // and what the title holds there (`cpu`); the source as text. The caller holds the submit mutex.
    std::string diag_view(std::uint64_t va, std::uint32_t* gpu, std::uint32_t* cpu, std::size_t n);
    // DEBUG: [va, va + n) of the window as the GPU reads it, copied on the GPU into host memory and waited for (memory
    // the CPU cannot read, e.g. GPU-only slab pages in VRAM). For dumps only: one submission and wait a call.
    bool gpu_read(std::uint64_t va, void* out, std::size_t n);
    // DEBUG: a whole dump range copied on the GPU once (one submission), which diag_view's GPU fallback reads from
    std::uint64_t prefetch_va = 0;
    std::vector<std::uint8_t> prefetch;
    void gpu_prefetch(std::uint64_t va, std::uint64_t bytes) {
        prefetch.resize(std::size_t(bytes));
        prefetch_va = gpu_read(va, prefetch.data(), prefetch.size()) ? va : 0;
        if (!prefetch_va) prefetch.clear();
    }
    void gpu_prefetch_end() {
        prefetch.clear();
        prefetch.shrink_to_fit();
        prefetch_va = 0;
    }

    // The slot of `page`, made (and filled) on first use; one more VA uses it.
    bool acquire_page(const SectionPage& page, std::uint32_t& slot);

    // Whether [va, va + bytes) can be a window mirror: the window exists and the range stays in one of its buffers.
    bool window_mirror_fits(std::uint64_t va, std::uint64_t bytes) const {
        return !window.buffers.empty() && bytes && va + bytes <= window.size &&
               va / Window::kBuffer == (va + bytes - 1) / Window::kBuffer && va >= window.arena_bound;
    }
    void count_mirror_pages(std::uint64_t va, std::uint64_t bytes, int delta);
    void add_window_mirror(std::uint64_t va, std::uint64_t bytes) {
        std::lock_guard lock(window.mirrors_mutex);
        if (const auto it = window.mirrors.find(va); it != window.mirrors.end()) count_mirror_pages(va, it->second, -1);
        window.mirrors[va] = bytes;
        count_mirror_pages(va, bytes, +1);
    }
    void remove_window_mirror(std::uint64_t va);
    // Whether any mirror covers part of the page holding `va` (sp60: a mirror starting inside its first page was
    // missed when only the page's start was looked up, and that page was never bound).
    bool in_window_mirror(std::uint64_t va) {  // window.mirrors_mutex held
        return window.mirror_pages.count(va & ~(Window::kPage - 1)) != 0;
    }
    // Whether the title has CPU memory it could have written in the page at `page`.
    static bool title_cpu_page(std::uint64_t page);

    // One VA fewer uses `page`'s slot; the last one frees it after the quarantine.
    void release_page(const SectionPage& page);

    // Binds the page changes since the last call (queue slot 31's and XMem's) into the window on `queue`; the
    // caller holds the submit mutex. Returns the progress value a submit waits for.
    std::uint64_t flush_window(VkQueue queue);
    std::uint64_t stage_window();

    // The shared render targets' binds (window.image_binds) on the window's queue and timeline, so a submission that
    // waits for the window's progress finds them bound
    void flush_image_binds(VkQueue queue);

    bool tiles_share_arena() const { return (sparse_buffer_memory_types & (1u << arena.memory_type)) != 0; }

    VkBufferCreateInfo sparse_buffer_info(VkDeviceSize bytes) const;

    // What an arena range holds, for the high-water report (D3D-55).
    enum ArenaUse { arena_buffer, arena_descriptor_heap, arena_shader, arena_heap };
    static constexpr const char* kArenaUseNames[4] = {"buffer", "descriptor heap", "shader", "heap"};

    bool in_runtime_block(VkDeviceSize start, VkDeviceSize bytes) const {
        for (const auto& [offset, size] : arena.runtime)
            if (start < offset + size && start + bytes > offset) return true;
        return false;
    }

    // With arena.mutex held: every chunk of [start, start + bytes) has memory (a lazy arena; a full one always has).
    bool ensure_backed(VkDeviceSize start, VkDeviceSize bytes);

    // Whether [va, va + bytes) can be read through arena.mapped (a lazy arena's chunks without memory fault).
    bool arena_backed(VkDeviceSize va, VkDeviceSize bytes);

    // The chunk memory that backs arena offset `va`, and `va`'s offset in it; null when it has none.
    std::pair<VkDeviceMemory, VkDeviceSize> arena_backing(VkDeviceSize va) const {
        if (!arena.lazy) return {arena.memory, va};
        const std::size_t k = std::size_t(va / Arena::kChunk);
        if (k >= arena.chunks.size() || !arena.chunks[k]) return {VK_NULL_HANDLE, 0};
        return {arena.chunks[k], va - VkDeviceSize(k) * Arena::kChunk};
    }

    // A range whose VA the title chose (a title-placed buffer or title page mirrored in the arena): it is the title's
    // wherever it lies outside the layer's own blocks, which the title's allocator can never hand out. False inside
    // one (not title memory), or outside the arena.
    bool arena_reserve(VkDeviceSize start, VkDeviceSize bytes);

    // The layer's arena ranges come from process address space it reserves, so no title VA ever lands on them (a
    // runtime range at a title VA hid the title's bytes there: the UI's vertex and index buffers read the layer's
    // shader code and drew as giant flat shapes). Free regions inside the arena, highest first, up to `want` bytes.
    void reserve_runtime_blocks(VkDeviceSize want);

    // A zero-size range is refused: it would share its offset with the next range, and its release would collide
    // with that range's free entry. The fit test cannot wrap: free blocks lie inside the arena (below 4 GiB).
    bool arena_allocate(VkDeviceSize bytes, VkDeviceSize alignment, VkDeviceSize& out, ArenaUse use);

    // A console VA outside the arena (an upload or readback buffer: its device address minus heap_base).
    void log_va(const char* what, std::uint64_t va, VkDeviceSize bytes) {
        if (arena.log)
            BT_INFO("d3d12", "%s VA 0x%llx + 0x%llx (outside the arena)\n", what,
                         (unsigned long long)va, (unsigned long long)bytes);
    }

    // Printed once at device release, so a run reports the size the arena needs.
    void report_arena();
    // DEBUG (BOOTYTRAP_ADDR_CHECK): the debug page of translated shaders' out-of-window accesses
    void addr_check_setup();
    void addr_check_report(const char* when);
    bool addr_check_on = false;
    std::uint32_t addr_check_seen = 0;

    void arena_release(VkDeviceSize offset, VkDeviceSize bytes, ArenaUse use);

    // The translator's output, loaded on first use.
    std::mutex library_mutex;
    bool library_tried = false;
    bootytrap::ShaderLibrary shader_library;

    const bootytrap::ShaderLibrary* library();

    bool depth_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }

    bool color_attachment_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) != 0;
    }

    bool storage_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    }

    bool sampled_usable(VkFormat format) const {
        VkFormatProperties properties{};
        format_properties(info.physical, format, &properties);
        return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    }

    // Whether the GPU needs and supports backing R9G9B9E5_SHAREDEXP UAV textures with a mutable R32_UINT image.
    bool probe_r9g9b9e5_uav_emulation() const {
        return !storage_usable(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) && r32_uint_lists_e5();
    }

    // Whether a storage R32_UINT image can be mutable with sampled E5B9G9R9 views.
    bool r32_uint_lists_e5() const;

    // The limits apply to this exact combination of format, type, tiling, usage, create flags and pNext format list.
    HRESULT check_image_support(const VkImageCreateInfo& create) const;

    // D3D12_OPTIONS1's wave facts, from the physical device: which subgroup operations exist and what wave sizes it
    // can run. Zeros and false when the device cannot be asked, which the query then reports as unsupported.
    // Read once: std::call_once makes a concurrent first caller wait until the facts are complete.
    const SubgroupFacts& subgroup_facts() {
        std::call_once(subgroups_once, [this] { read_subgroup_facts(); });
        return subgroups;
    }
    void read_subgroup_facts();

    // The device's mesh-shader limits (output vertices and primitives, workgroup size), for mesh PSO creation.
    const VkPhysicalDeviceMeshShaderPropertiesEXT& mesh_limits();

    // Integer sampled images need not support multisampling. Pick a supported count for the
    // zero image in the corresponding set-0 bindings; one means that class is unavailable.
    VkSampleCountFlagBits ms_fallback_samples(VkFormat format) const;

    // The format a texture description is created with, D24S8 and R9G9B9E5 UAV fallbacks included.
    Format texture_format(const D3D12_RESOURCE_DESC& desc) const;

    // The memory an image made from `create` needs, or false if the device can't make that image.
    bool memory_requirements(const VkImageCreateInfo& create, VkMemoryRequirements& out) const;

    // Set 0 of the translated shaders (vulkan_bindless.h, docs section 3.4) and what has been put in it. A shader
    // finds a T# or S# by its bytes (the descriptor hash table), so one entry serves every heap slot that holds
    // those bytes: a copied descriptor needs nothing more. An image's entries live until its texture is
    // destroyed, samplers until the device is.
    struct ImageEntry {
        bootytrap::ImageDimension dimension;
        std::uint32_t index;
        VkImageView sampled;
        VkImageView storage;  // the same range without a component mapping, for the storage bindings; or null
        std::uint64_t address;
        VkImageView storage64 = VK_NULL_HANDLE;  // R64_UINT view of an R32G32_UINT storage view: 64-bit atomics
    };
    std::unique_ptr<bootytrap::BindlessSet> bindless;
    std::mutex descriptor_mutex;  // the set and the containers below
    // vkDeviceWaitIdle calls made for the bindless set (none, unless BOOTYTRAP_BINDLESS_IDLE_WAIT restores the old wait).
    std::atomic<std::uint64_t> bindless_idle_waits{0};
    bool bindless_legacy_idle = false;
    std::atomic<bool> bindless_cap_logged{false};
    std::map<bootytrap::DescriptorKey, ImageEntry> image_entries;
    std::multimap<std::uint64_t, bootytrap::DescriptorKey> image_keys;  // by the texture's address
    // keys of released textures pointed at another texture's index (alias_image), by that texture's address
    std::multimap<std::uint64_t, std::pair<bootytrap::DescriptorKey, bootytrap::ImageDimension>> alias_keys;
    std::vector<ImageEntry> replaced_images;  // kept until their texture goes: work in flight may still use them
    std::map<bootytrap::DescriptorKey, VkSampler> sampler_entries;
    // BOOTYTRAP_RAW_DESCRIPTORS: the heap slots holding RADV's bytes for an image view, with the synthetic T# that
    // names it here (CPU decoders and the registry keep working on those), and the views by texture address. A slot
    // the title overwrote since is noticed by its bytes (raw_slot_holds) and left alone.
    struct RawSlot {
        bootytrap::gfx10::ImageWords synthetic;
        bootytrap::gfx10::ImageWords real;  // what was written: a slot holding something else is the title's now
        std::uint64_t address;               // the texture's (image_keys)
        bootytrap::ImageDimension dimension;
        bool storage;
    };
    std::unordered_map<std::uintptr_t, RawSlot> raw_slots;
    // The slots that show each texture now (raw_rewrite's work list), kept exact by raw_slot_set/raw_slot_erase: an
    // entry per copy made it a multimap of duplicates (CopyDescriptors every frame, ~5 M a run) whose rehash held
    // descriptor_mutex 100+ ms and stalled the submission thread's bindless prepare (tracy119)
    std::unordered_map<std::uint64_t, std::unordered_set<std::uintptr_t>> raw_slot_images;
    void raw_slot_set(std::uintptr_t slot, const RawSlot& value) {  // descriptor_mutex held
        auto [it, added] = raw_slots.try_emplace(slot, value);
        if (!added) {
            if (it->second.address != value.address) raw_slot_unindex(it->second.address, slot);
            it->second = value;
        }
        raw_slot_images[value.address].insert(slot);
    }
    void raw_slot_erase(std::uintptr_t slot) {  // descriptor_mutex held
        const auto it = raw_slots.find(slot);
        if (it == raw_slots.end()) return;
        raw_slot_unindex(it->second.address, slot);
        raw_slots.erase(it);
    }
    void raw_slot_unindex(std::uint64_t address, std::uintptr_t slot) {
        const auto images = raw_slot_images.find(address);
        if (images == raw_slot_images.end()) return;
        images->second.erase(slot);
        if (images->second.empty()) raw_slot_images.erase(images);
    }
    std::map<bootytrap::DescriptorKey, bootytrap::gfx10::SamplerWords> raw_samplers;  // synthetic S# -> RADV's

    // RADV's S# for a synthetic one bind_sampler registered
    bool raw_sampler(const bootytrap::gfx10::SamplerWords& words, bootytrap::gfx10::SamplerWords& out);
    // RADV's hardware descriptor of an entry's sampled (SRV) or storage (UAV) view; false without one
    bool raw_image_words(const ImageEntry& entry, bool storage, bootytrap::gfx10::ImageWords& out) const;
    // Writes RADV's descriptor of the view `synthetic` names into `slot` and records it (descriptor_mutex held);
    // false (and a null descriptor) when there is no such view
    bool raw_write_image(std::uintptr_t slot, const bootytrap::gfx10::ImageWords& synthetic, bool storage);
    // The slots `count` descriptors copied from `from` to `to` follow their sources' records
    void raw_copy(std::uintptr_t to, std::uintptr_t from, std::size_t count);
    // The synthetic T# of a slot holding RADV bytes, for CPU decoders (UAV clears)
    bool raw_synthetic(std::uintptr_t slot, bootytrap::gfx10::ImageWords& out);
    // Rewrites the slots still holding `address`'s views: with `to`'s view (alias) or a null descriptor (forget)
    void raw_rewrite(std::uint64_t address, const std::function<const ImageEntry*(bootytrap::ImageDimension)>& to);
    struct CustomBorderColor {
        bool is_int = false;
        VkClearColorValue value{};
        bool operator==(const CustomBorderColor& o) const {
            return is_int == o.is_int && std::memcmp(&value, &o.value, sizeof(value)) == 0;
        }
    };
    std::vector<CustomBorderColor> border_color_table;

    std::uint32_t register_border_color(bool is_int, const void* components);
    // A T# names a texture by an address of its own: above 4 GiB, which the GPU address arena for buffers (docs
    // section 3.3) stays below, and 256 bytes apart (the T# keeps addresses in 256-byte units). Nothing
    // dereferences it.
    std::atomic<std::uint64_t> next_image_address{std::uint64_t(1) << 32};

    // 0 float, 1 unsigned integer, 2 signed integer: which of the three storage-image arrays a view belongs in.
    static int numeric_class(VkFormat format);

    void release(const ImageEntry& entry);
    void report_full_bindless();  // DEBUG: what fills set 0 (descriptors.cpp)

    // Gives the T# `words` a view in set 0 and an entry in the hash table, unless it has them. `storage`: shaders
    // write through it too (an unordered-access view), so it also goes into the storage arrays, which are
    // shorter. False when set 0 cannot show the image; the descriptor then finds the fallback at index 0.
    bool bind_image(const bootytrap::gfx10::ImageWords& words, const bootytrap::gfx10::Image& image, VkImage vk_image,
                    VkFormat image_format, VkImageAspectFlags aspects, bool storage,
                    bool allow_channel_cast = false, bool r9g9b9e5_as_r32_uint = false, bool e5_views = false);

    // The texture at `address` is gone: its views leave set 0 and its T#s the hash table.
    void forget_image(std::uint64_t address);

    // The T#s of the texture at `old_address` find the one at `new_address` from now on, per dimension (a title
    // texture replaced at its console address: the console's T# reads whatever is there now). False when the
    // replacement has no view of a matching dimension yet.
    bool alias_image(std::uint64_t old_address, std::uint64_t new_address);

    // Gives the S# `words` a sampler in set 0 and an entry in the hash table, unless it has them.
    bool bind_sampler(const bootytrap::gfx10::SamplerWords& words);

    // An optimal-tiling image of this format can take VK_IMAGE_USAGE_HOST_TRANSFER_BIT_EXT.
    bool host_transfer_format(VkFormat format) const;

    // A memory type with `required`, preferring one that also has `preferred`, in a heap large enough for the
    // allocation (bootytrap::memory_type_order). `chosen`, when given, receives the property flags of the type the
    // memory came from.
    VkDeviceMemory allocate(const VkMemoryRequirements& requirements, VkMemoryPropertyFlags required,
                            VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags* chosen = nullptr,
                            bool device_address = false, std::uint32_t* chosen_type = nullptr) const;

    // Committed textures up to kMaxPooled bytes come from shared device-local blocks, not one allocation each (sp124:
    // the loading screen's render thread spent 405 samples in vkAllocateMemory for textures, and libdrm's VA manager
    // was 2.5% of sp122). Only optimal-tiling images are pooled, so bufferImageGranularity does not apply between
    // neighbours. Blocks are 64 KiB pages: a texture up to kSlabMax takes a slot of a slab, a run of pages holding
    // slots of one size class; a larger one takes a run of pages of its own. A best-fit byte allocator left 0.8-1.9 GB
    // of holes the next wave of textures did not fit (s17/s18: 2 GB used in 2.8-4 GB of blocks), and no block ever
    // emptied; same-sized slots are reused exactly, and a slab with no slot in use gives its pages back. Blocks are
    // small so a wave's few survivors pin little (s19, 64 MiB blocks with slabs: still 1.15 GB unused). A range goes
    // back once the GPU is done with it (VulkanContext::defer_call); one empty block is kept, others are freed.
    struct ImagePool {
        static constexpr VkDeviceSize kBlock = VkDeviceSize(8) << 20;
        static constexpr VkDeviceSize kPage = VkDeviceSize(64) << 10;
        static constexpr std::uint32_t kPages = std::uint32_t(kBlock / kPage);
        static constexpr VkDeviceSize kMaxPooled = VkDeviceSize(4) << 20;
        static constexpr VkDeviceSize kSlabMax = VkDeviceSize(256) << 10;
        static constexpr std::uint32_t kSlabPages = 16;  // 1 MiB: at least 4 slots of the largest class, 8 a block
        static constexpr VkDeviceSize kAlign = 256;      // the least any image needs
        struct Block;
        struct Slab {
            Block* block = nullptr;
            std::uint32_t first_page = 0;
            VkDeviceSize slot = 0;
            std::vector<std::uint32_t> free;  // slot indices
            std::uint32_t used = 0;
        };
        struct Block {
            VkDeviceMemory memory = VK_NULL_HANDLE;
            std::uint32_t type = 0;
            VkMemoryPropertyFlags flags = 0;
            std::map<std::uint32_t, std::uint32_t> free;  // first page -> pages
            std::uint32_t used_pages = 0;
        };
        std::mutex mutex;
        std::vector<std::unique_ptr<Block>> blocks;
        // Slabs with a free slot, by (memory type, slot size); every slab is owned here until it empties.
        std::map<std::pair<std::uint32_t, VkDeviceSize>, std::vector<Slab*>> partial;
        std::vector<std::unique_ptr<Slab>> slabs;
    };
    struct PoolAllocation {
        ImagePool::Block* block = nullptr;
        VkDeviceSize offset = 0, size = 0;
        ImagePool::Slab* slab = nullptr;  // null: a run of `size / kPage` pages
    };
    mutable ImagePool image_pool;

    // Four classes per power of two: a slot is at most a quarter larger than the texture.
    static VkDeviceSize pool_class(VkDeviceSize size) {
        VkDeviceSize top = ImagePool::kAlign;
        while (top * 2 <= size) top *= 2;
        const VkDeviceSize step = std::max<VkDeviceSize>(top / 4, 1);
        return (size + step - 1) / step * step;
    }

    // The smallest run of free pages that holds `pages`, taken out of the block's free list; false when none does
    static bool pool_take_pages(ImagePool::Block& b, std::uint32_t pages, std::uint32_t& first);

    static void pool_give_pages(ImagePool::Block& b, std::uint32_t first, std::uint32_t pages);

    // With the pool's mutex held: pages from the fullest block of a usable type that has room, else a new block
    ImagePool::Block* pool_pages(std::uint32_t type_bits, const VkMemoryRequirements& requirements, std::uint32_t pages,
                                 std::uint32_t& first) const;

    // False when the request is too large to pool or no device-local block can be had: the caller allocates it
    bool pool_allocate(const VkMemoryRequirements& requirements, PoolAllocation& out, VkMemoryPropertyFlags* chosen) const;

    // Once the GPU is done with the range (defer_call)
    void pool_release(const PoolAllocation& a) const;
};
extern DeviceState* g_arena_state;
extern std::mutex g_title_arena_mutex;
extern std::unordered_map<std::uint64_t, bool> g_title_arena_pages;
}  // namespace vkd
void save_dump_pages(const std::string& dir, const std::vector<std::uint64_t>& pages);
}  // namespace rt::d3d12

namespace rt::d3d12_xs {
std::uint32_t bvh_record_count(std::uint64_t va);
}  // namespace rt::d3d12_xs

namespace rt::d3d12 {
namespace vkd {
bool bvh_snapshot_on();
void bvh_snapshot_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs, std::uint32_t slot,
                         std::uint32_t command);

// DEBUG (BOOTYTRAP_TABLE_SNAPSHOT): the tables of the matching dispatches, as the GPU holds them just before each, in
// a 64 MiB host ring; the hang dump of one of them saves these bytes in place of the tables' state when it runs
struct TableSnapshot {
    std::uint64_t serial = 0;
    std::uint32_t command = 0;
    std::uint64_t va = 0, bytes = 0, offset = 0;
};
const std::vector<std::string>& table_snapshot_prefixes();
void tree_readback_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs);
void table_snapshot_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs, std::uint32_t slot,
                           std::uint32_t command);
std::vector<std::pair<TableSnapshot, std::vector<std::uint8_t>>> table_snapshots_of(std::uint64_t serial,
                                                                                     std::uint32_t command);
extern std::mutex g_image_ids_mutex;
extern std::unordered_map<std::uint64_t, ID3D12Resource*> g_image_ids;
const std::vector<std::string>& draw_probe_parts();

rt::memory::Source read_placed_title(std::uint64_t va, std::uint8_t* out, std::size_t bytes);
std::uint64_t draw_probe_record(VkCommandBuffer cb, std::uintptr_t pipeline, const std::uint32_t* sgprs);
void copy_snapshot_record(std::uint64_t src, std::uint64_t dst, std::uint64_t size, std::uint32_t slot,
                          std::uint32_t command);
void bvh_snapshot_check(bool stalled);
}  // namespace vkd
void dump_hung_dispatch(const std::array<std::uint32_t, 35>& user_data, std::uintptr_t pipeline);
// DEBUG: the GPU VAs acceleration-structure views name (CreateShaderResourceView), saved whole by a hang dump
void note_acceleration_structure_view(std::uint64_t va);
void serve_capture_images(const std::string& dir, const std::vector<std::uint32_t>& values);

bool diag_read_placed_title(std::uint64_t va, void* out, std::size_t bytes, std::uint64_t* heap_va, std::uint64_t* heap_bytes,
                            const void** title);
rt::memory::ReadResult read_table_view(std::uint64_t table_va, void* out, std::size_t n, rt::memory::TableSide side,
                                       rt::memory::PlacedHeapRange* heap);
void probe_dispatch(const std::array<std::uint32_t, 35>& user_data, std::uintptr_t pipeline);

namespace vkd {
Format texture_format(const DeviceState& device, const D3D12_RESOURCE_DESC& desc);
HRESULT castable_view_formats(const Format& format, UINT32 count, const DXGI_FORMAT* castable,
                              std::vector<VkFormat>& out);
DXGI_FORMAT format_family(DXGI_FORMAT format);
bool depth_stencil_family(DXGI_FORMAT format);
bool render_target_family(DXGI_FORMAT format);
const char* heap_desc_refusal(const D3D12_HEAP_DESC& desc);
const char* committed_resource_refusal(const D3D12_HEAP_PROPERTIES& heap, D3D12_HEAP_FLAGS heap_flags,
                                       const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state,
                                       const D3D12_CLEAR_VALUE* clear, bool acceleration_structures);
const char* barrier_layout_refusal(const D3D12_RESOURCE_DESC& desc, D3D12_BARRIER_LAYOUT layout);
std::shared_ptr<const std::vector<std::uint32_t>> intern_spirv(std::vector<std::uint32_t>&& words);

// Title-placed shader-visible heaps (set_descriptor_heap_placement): CPU bytes in title memory, mirrored to the arena.
struct PlacedHeap {
    const std::uint8_t* cpu;
    std::uint8_t* arena;
    std::size_t bytes;
    // What the arena holds, in RAM: the arena is BAR-mapped, so a sync compares here and writes only what changed
    std::shared_ptr<std::uint8_t[]> shadow;
    // The heap's arena pages are bound to its title memory's slab pages: the GPU reads what the title wrote, nothing
    // is copied, and the shadow (kept by mirror_placed) is only read for the V#s a submit's tables name
    bool direct = false;
    // Direct heaps: the pages of `cpu` the title wrote since the shadow last copied them (write tracker), so the
    // shadow also takes descriptors the title writes itself, not only the layer's (mirror_placed)
    std::shared_ptr<bootytrap::write_tracker::Cursor> written;
    // Direct heaps whose title memory is on a GTT slab, host-cached: read where the title wrote, no shadow and no
    // write tracker (sp524: the tracker's re-protection was most of the table scan, and faults on the game's threads)
    bool cached = false;
    // Direct heaps, for BOOTYTRAP_HEAP_DIFF: the slab page (memory, offset) each 64 KiB heap page was bound to
    std::vector<std::pair<std::uint64_t, std::uint64_t>> bound;
};
extern std::atomic<DescriptorHeapPlacement> g_heap_placement;
extern std::mutex g_placed_heaps_mutex;
extern std::vector<PlacedHeap> g_placed_heaps;
void mirror_placed(std::uintptr_t cpu, std::size_t bytes);
bool place_direct(DeviceState& device, VkDeviceSize arena_va, const std::uint8_t* title, std::size_t bytes);
}  // namespace vkd
}  // namespace rt::d3d12
