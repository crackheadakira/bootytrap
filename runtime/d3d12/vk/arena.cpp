// DeviceState's window over the GPU address arena, the arena allocator and the image memory pool.
#include "os/vm.h"
#include "d3d12/vk/device.h"
#include "memory/readable.h"
#include "diag/copy_ledger.h"
#include "diag/submit_timeline.h"
#include "diag/gpu_idle.h"
#include "diag/tracy.h"
#include <atomic>
#include <chrono>
#include <thread>

namespace rt::d3d12 {
namespace vkd {
bool DeviceState::window_slot(std::uint32_t& slot) {
    while (!window.quarantine.empty() && window.quarantine.front().first + Window::kSlotQuarantine <= window.flushes) {
        window.free_slots.push_back(window.quarantine.front().second);
        window.quarantine.pop_front();
    }
    if (window.free_slots.empty()) {
        auto& vk = context->vk;
        WindowBlock block;
        for (const VkMemoryPropertyFlags want :
             {VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
              VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)}) {
            for (std::uint32_t i = 0; i < memory.memoryTypeCount && !block.memory; ++i) {
                if (!(window.memory_types & (1u << i)) || (memory.memoryTypes[i].propertyFlags & want) != want)
                    continue;
                VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
                allocate.allocationSize = Window::kBlock;
                allocate.memoryTypeIndex = i;
                const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::gpu_window);
                if (vk.vkAllocateMemory(info.device, &allocate, nullptr, &block.memory) != VK_SUCCESS)
                    block.memory = VK_NULL_HANDLE;
            }
            if (block.memory) break;
        }
        void* mapped = nullptr;
        if (!block.memory || vk.vkMapMemory(info.device, block.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
            if (block.memory) vk.vkFreeMemory(info.device, block.memory, nullptr);
            BT_WARN_FIRST(8, "d3d12", "GPU window: no memory for another block of page slots\n");
            return false;
        }
        block.mapped = static_cast<std::uint8_t*>(mapped);
        const std::uint32_t first = std::uint32_t(window.blocks.size()) * Window::kSlotsPerBlock;
        window.blocks.push_back(block);
        for (std::uint32_t i = Window::kSlotsPerBlock; i-- > 0;) window.free_slots.push_back(first + i);
    }
    slot = window.free_slots.back();
    window.free_slots.pop_back();
    return true;
}

std::uint64_t DeviceState::page_hash(const std::uint8_t* p) {
    std::uint64_t h[4] = {0x9E3779B97F4A7C15ull, 0xC2B2AE3D27D4EB4Full, 0x165667B19E3779F9ull, 0x27D4EB2F165667C5ull};
    for (std::size_t i = 0; i < Window::kPage; i += 32)
        for (int k = 0; k < 4; ++k) {
            std::uint64_t w;
            std::memcpy(&w, p + i + 8 * k, 8);
            h[k] = (h[k] ^ w) * 0xff51afd7ed558ccdull;
            h[k] ^= h[k] >> 32;
        }
    return ((h[0] * 31 + h[1]) * 31 + h[2]) * 31 + h[3];
}

void DeviceState::note_mirror_overwrite(std::uint64_t va, std::uint32_t slot) {
    if (!recopy_check) return;
    const auto last = slot_copy_hash.find(slot);
    if (last == slot_copy_hash.end()) return;
    ++mirror_recopies;
    static thread_local std::vector<std::uint8_t> title;
    title.assign(Window::kPage, 0);
    copy_readable(title.data(), va, Window::kPage);
    const std::uint8_t* gpu = slot_mapped(slot);
    const bool gpu_wrote = page_hash(gpu) != last->second, cpu_wrote = page_hash(title.data()) != last->second;
    mirror_cpu_changes += cpu_wrote;
    if (!gpu_wrote) return;
    ++mirror_overwrites;
    mirror_both += cpu_wrote;
    std::size_t differ = 0, first = Window::kPage;
    for (std::size_t i = 0; i < Window::kPage; i += 4)
        if (std::memcmp(title.data() + i, gpu + i, 4)) {
            ++differ;
            first = std::min(first, i);
        }
    if (overwritten_pages.insert(va).second && overwritten_pages.size() <= 32) {
        std::uint32_t t = 0, g = 0;
        if (first < Window::kPage) {
            std::memcpy(&t, title.data() + first, 4);
            std::memcpy(&g, gpu + first, 4);
        }
        BT_WARN("gpu markers", "mirror page 0x%llx copied again over GPU writes%s: %zu words differ from the title, "
                "first at +0x%zx (GPU %08x, title %08x)\n", (unsigned long long)va,
                cpu_wrote ? " (the title changed it too)" : "", differ, first, g, t);
    }
}

void DeviceState::copy_window_page(const SectionPage& page, std::uint32_t slot) {
    if (!page.section) {  // a mirror page: the title's own memory at that VA, zeros where none is readable
        const auto previous = mirror_source.find(slot);
        const bool holds_it = previous != mirror_source.end() && previous->second.first == page.offset;
        if (watch_path(2) && !title_written(page.offset, Window::kPage) && holds_it) {
            ++mirror_unchanged;
            return;
        }
        bootytrap::copy_heaps::note(bootytrap::copy_heaps::kMirrorChecked, page.offset, Window::kPage);
        static thread_local std::vector<std::uint8_t> title;
        title.assign(Window::kPage, 0);
        namespace ledger = bootytrap::copy_ledger;
        ledger::unguard(reinterpret_cast<const void*>(page.offset), Window::kPage);
        copy_readable(title.data(), page.offset, Window::kPage);
        ledger::note(ledger::kWindowChecked, Window::kPage, page.offset);
        const std::uint64_t hash = page_hash(title.data());
        if (const auto it = mirror_source.find(slot);
            it != mirror_source.end() && it->second.first == page.offset && it->second.second == hash) {
            ++mirror_unchanged;
            return;
        }
        if (recopy_check_on()) note_mirror_overwrite(page.offset, slot);
        std::memcpy(slot_mapped(slot), title.data(), Window::kPage);
        ledger::note(ledger::kWindowCopied, Window::kPage);
        bootytrap::copy_heaps::note(bootytrap::copy_heaps::kMirrorCopied, page.offset, Window::kPage);
        mirror_source[slot] = {page.offset, hash};
        note_mirror_copied(slot);
        ++window.pages_copied;
        return;
    }
    mirror_source.erase(slot);
    std::uint64_t size = 0;
    const auto* view = static_cast<const std::uint8_t*>(rt::d3d12_xs::gpu_section_view(page.section, size));
    if (!view || page.offset + Window::kPage > size) return;
    if (section_recopy_check) note_section_overwrite(page, slot, view + page.offset);
    std::memcpy(slot_mapped(slot), view + page.offset, Window::kPage);
    bootytrap::copy_ledger::note(bootytrap::copy_ledger::kWindowSection, Window::kPage);
    if (recopy_check_on()) slot_copy_hash[slot] = page_hash(slot_mapped(slot));
    ++window.pages_copied;
}

void DeviceState::copy_window_bytes(const SectionPage& page, std::uint32_t slot, std::uint32_t begin, std::uint32_t end) {
    end = std::min<std::uint32_t>(end, Window::kPage);
    if (!page.section || begin >= end) return;
    std::uint64_t size = 0;
    const auto* view = static_cast<const std::uint8_t*>(rt::d3d12_xs::gpu_section_view(page.section, size));
    if (!view || page.offset + Window::kPage > size) return;
    std::memcpy(slot_mapped(slot) + begin, view + page.offset + begin, end - begin);
    bootytrap::copy_ledger::note(bootytrap::copy_ledger::kWindowSection, end - begin);
    ++window.pages_copied;
}

void DeviceState::note_section_overwrite(const SectionPage& page, std::uint32_t slot, const std::uint8_t* title) {
    const auto last = slot_copy_hash.find(slot);
    if (last == slot_copy_hash.end()) return;
    ++section_recopies;
    const std::uint8_t* gpu = slot_mapped(slot);
    if (page_hash(gpu) == last->second) return;
    ++section_overwrites;
    std::size_t differ = 0, first = Window::kPage;
    for (std::size_t i = 0; i < Window::kPage; i += 4)
        if (std::memcmp(title + i, gpu + i, 4)) {
            ++differ;
            first = std::min(first, i);
        }
    const std::uint64_t key = reinterpret_cast<std::uint64_t>(page.section) ^ (page.offset << 1);
    if (!overwritten_sections.insert(key).second || overwritten_sections.size() > 32) return;
    std::uint64_t va = 0;
    for (const auto& [v, p] : window.bound)
        if (p.section == page.section && p.offset == page.offset) {
            va = v;
            break;
        }
    std::uint32_t t = 0, g = 0;
    if (first < Window::kPage) {
        std::memcpy(&t, title + first, 4);
        std::memcpy(&g, gpu + first, 4);
    }
    BT_WARN("gpu markers", "section page (VA 0x%llx, offset 0x%llx) copied again over GPU writes: %zu words differ "
            "from the title, first at +0x%zx (GPU %08x, title %08x)\n", (unsigned long long)va,
            (unsigned long long)page.offset, differ, first, g, t);
}

std::string DeviceState::diag_view(std::uint64_t va, std::uint32_t* gpu, std::uint32_t* cpu, std::size_t n) {
    const std::uint64_t page = va & ~(Window::kPage - 1);
    n = std::min<std::size_t>(n, std::size_t(page + Window::kPage - va));
    std::memset(gpu, 0, n);
    std::memset(cpu, 0, n);
    const auto cpu_of = [&](const SectionPage& p) {
        if (!p.section) {
            copy_readable(reinterpret_cast<std::uint8_t*>(cpu), va, n);
            return;
        }
        std::uint64_t size = 0;
        const auto* view = static_cast<const std::uint8_t*>(rt::d3d12_xs::gpu_section_view(p.section, size));
        if (view && p.offset + Window::kPage <= size) std::memcpy(cpu, view + p.offset + (va - page), n);
    };
    if (const auto it = window.direct.find(page); it != window.direct.end()) {
        // gpu_section_view has no view of slab memory (it read zeros): the title's own VA, the same memory
        copy_readable(reinterpret_cast<std::uint8_t*>(cpu), va, n);
        std::memcpy(gpu, cpu, n);  // the same bytes: the slab is what the window binds there
        // A GPU-only slab page (VRAM, not mapped for the CPU) reads as zeros there: copied out on the GPU instead
        // (cap2: every meshlet header the culler read came out zero)
        bool zero = true;
        for (std::size_t k = 0; zero && k < n / 4; ++k) zero = cpu[k] == 0;
        const bool cached = zero && prefetch_va && va >= prefetch_va && va + n <= prefetch_va + prefetch.size();
        if (cached) std::memcpy(gpu, prefetch.data() + (va - prefetch_va), n);
        if (zero && (cached || gpu_read(va, gpu, n))) {
            for (std::size_t k = 0; k < n / 4; ++k)
                if (gpu[k]) return "slab page (GPU copy)";
        }
        return "slab page";
    }
    if (const auto it = window.bound.find(page); it != window.bound.end()) {
        cpu_of(it->second);
        if (const auto b = window.backed.find(it->second); b != window.backed.end()) {
            std::memcpy(gpu, slot_mapped(b->second.slot) + (va - page), n);
            return it->second.section ? "bound title page" : "bound mirror page";
        }
        return "bound, no slot";
    }
    const bool in_arena = page < window.arena_bound;
    if (const auto it = window.mapped.find(page); it != window.mapped.end()) {
        cpu_of(it->second);
        return in_arena ? "MAPPED TITLE PAGE NOT BOUND (GPU reads the arena)" : "MAPPED TITLE PAGE NOT BOUND (GPU reads 0)";
    }
    bool mirror = false;
    {
        std::lock_guard lock(window.mirrors_mutex);
        mirror = in_window_mirror(va);
    }
    if (mirror) {
        cpu_of({nullptr, va});
        return "MIRROR PAGE NOT BOUND";
    }
    if (va + n <= arena.size && arena.mapped) {
        if (arena_backed(va, n)) {  // takes arena.mutex
            std::memcpy(gpu, arena.mapped + va, n);
            copy_readable(reinterpret_cast<std::uint8_t*>(cpu), va, n);  // the title's memory at that VA
            return "arena";
        }
        return "ARENA NOT BACKED (GPU reads 0)";
    }
    char text[300] = "UNMAPPED (GPU reads 0), no host region";
    if (const auto region = rt::os::vm::query(reinterpret_cast<void*>(va)))
        std::snprintf(text, sizeof(text), "UNMAPPED (GPU reads 0); host: %s, XMem %d",
                      rt::os::vm::describe(*region).c_str(), rt::memory::query_mapped(page, Window::kPage));
    return text;
}

bool DeviceState::gpu_read(std::uint64_t va, void* out, std::size_t n) {
    if (!context || window.buffers.empty() || !n || va + n > window.size ||
        va / Window::kBuffer != (va + n - 1) / Window::kBuffer)
        return false;
    auto& vk = context->vk;
    const VkDevice dev = info.device;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory host = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkSemaphore done = VK_NULL_HANDLE;
    bool ok = false;
    do {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = n;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vk.vkCreateBuffer(dev, &bi, nullptr, &buffer) != VK_SUCCESS) break;
        VkMemoryRequirements req{};
        vk.vkGetBufferMemoryRequirements(dev, buffer, &req);
        const std::uint32_t type = bootytrap::first_memory_type(
            this->memory, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (type == UINT32_MAX) break;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type;
        if (vk.vkAllocateMemory(dev, &ai, nullptr, &host) != VK_SUCCESS) break;
        if (vk.vkBindBufferMemory(dev, buffer, host, 0) != VK_SUCCESS) break;
        VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pi.queueFamilyIndex = info.queue_family;
        if (vk.vkCreateCommandPool(dev, &pi, nullptr, &pool) != VK_SUCCESS) break;
        VkCommandBufferAllocateInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ci.commandPool = pool;
        ci.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ci.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        if (vk.vkAllocateCommandBuffers(dev, &ci, &cb) != VK_SUCCESS) break;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk.vkBeginCommandBuffer(cb, &begin);
        VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0,
                                nullptr, 0, nullptr);
        VkBufferCopy copy{va % Window::kBuffer, 0, n};
        vk.vkCmdCopyBuffer(cb, window.buffers[std::size_t(va / Window::kBuffer)], buffer, 1, &copy);
        if (vk.vkEndCommandBuffer(cb) != VK_SUCCESS) break;
        VkSemaphoreTypeCreateInfo timeline{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        timeline.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &timeline};
        if (vk.vkCreateSemaphore(dev, &sci, nullptr, &done) != VK_SUCCESS) break;
        const std::uint64_t one = 1;
        VkTimelineSemaphoreSubmitInfo ts{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        ts.signalSemaphoreValueCount = 1;
        ts.pSignalSemaphoreValues = &one;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &ts};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &done;
        // The caller holds the submit lock (diag_view's contract: save_dump_pages, dump_hung_dispatch). Waiting for it
        // here only ever timed out, 200 ms a read (test74: a capture of 308 ranges took ~2 minutes)
        if (vk.vkQueueSubmit(info.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) break;
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wi.semaphoreCount = 1;
        wi.pSemaphores = &done;
        wi.pValues = &one;
        if (vk.vkWaitSemaphores(dev, &wi, 10'000'000'000ull) != VK_SUCCESS) break;
        void* mapped = nullptr;
        if (vk.vkMapMemory(dev, host, 0, n, 0, &mapped) != VK_SUCCESS) break;
        std::memcpy(out, mapped, n);
        vk.vkUnmapMemory(dev, host);
        ok = true;
    } while (false);
    if (done) vk.vkDestroySemaphore(dev, done, nullptr);
    if (pool) vk.vkDestroyCommandPool(dev, pool, nullptr);
    if (buffer) vk.vkDestroyBuffer(dev, buffer, nullptr);
    if (host) vk.vkFreeMemory(dev, host, nullptr);
    return ok;
}

bool DeviceState::acquire_page(const SectionPage& page, std::uint32_t& slot) {
    if (const auto it = window.backed.find(page); it != window.backed.end()) {
        ++it->second.vas;
        slot = it->second.slot;
        return true;
    }
    if (!window_slot(slot)) return false;
    copy_window_page(page, slot);
    window.backed[page] = {slot, 1};
    return true;
}

void DeviceState::count_mirror_pages(std::uint64_t va, std::uint64_t bytes, int delta) {  // window.mirrors_mutex held
    for (std::uint64_t page = va & ~(Window::kPage - 1); page < va + bytes; page += Window::kPage) {
        if (delta > 0) {
            ++window.mirror_pages[page];
        } else if (const auto it = window.mirror_pages.find(page); it != window.mirror_pages.end() && !--it->second) {
            window.mirror_pages.erase(it);
        }
    }
}

void DeviceState::remove_window_mirror(std::uint64_t va) {
    std::lock_guard lock(window.mirrors_mutex);
    if (const auto it = window.mirrors.find(va); it != window.mirrors.end()) {
        count_mirror_pages(it->first, it->second, -1);
        window.mirrors_gone.push_back(*it);
        window.mirrors.erase(it);
    }
}

bool DeviceState::title_cpu_page(std::uint64_t page) {
    return rt::memory::readable(page, Window::kPage, rt::memory::Need::any);
}

void DeviceState::release_page(const SectionPage& page) {
    const auto it = window.backed.find(page);
    if (it == window.backed.end()) return;
    if (--it->second.vas) return;
    window.quarantine.push_back({window.flushes, it->second.slot});
    window.backed.erase(it);
}

// The residency report's list of bound pages (window.bound_pages), kept only while it is on
static bool residency_report() {
    static const bool on = sw::get(sw::RESIDENCY_REPORT);
    return on;
}

std::uint64_t DeviceState::stage_window() {
    std::lock_guard lock(window.stage_mutex);
    Window::Stage stage{++window.stage_id, {}};
    rt::d3d12_xs::take_gpu_page_events(stage.events);
    window.stages.push_back(std::move(stage));
    return window.stage_id;
}

std::uint64_t DeviceState::flush_window(VkQueue queue) {
    ZoneScopedN("flush_window");
#if defined(TRACY_ENABLE)
    // Tracy: what this flush did (the stutter hunt: flushes up to 196 ms, tracy102)
    const std::uint64_t copied_before = window.pages_copied;
    std::size_t tracy_pages = 0, tracy_events = 0;
    struct TracyNote {
        const std::uint64_t& copied;
        std::uint64_t before;
        std::size_t& pages;
        std::size_t& events;
        tracy::ScopedZone& zone;
        ~TracyNote() {
            char text[96];
            const int n = std::snprintf(text, sizeof(text), "%zu page events, %zu pages bound, %llu pages copied", events,
                                        pages, (unsigned long long)(copied - before));
            zone.Text(text, std::size_t(n));
        }
    } tracy_note{window.pages_copied, copied_before, tracy_pages, tracy_events, ___tracy_scoped_zone};
#endif
    auto& vk = context->vk;
    bool hazard = false;  // set below: the page changes include a slot-31 remap the console idles the GPU for
    // `pages`: (VA, memory and offset) sorted by VA, one each (a map, or the vector below)
    const auto bind = [&](const auto& pages) {
        std::vector<std::vector<VkSparseMemoryBind>> per_buffer(window.buffers.size());
        for (const auto& [va, backing] : pages) {
            const std::size_t k = std::size_t(va / Window::kBuffer);
            const VkDeviceSize at = va % Window::kBuffer;
            auto& binds = per_buffer[k];
            if (!binds.empty()) {
                auto& last = binds.back();
                if (last.resourceOffset + last.size == at && last.memory == backing.first &&
                    (!last.memory || last.memoryOffset + last.size == backing.second)) {
                    last.size += Window::kPage;
                    continue;
                }
            }
            binds.push_back({at, Window::kPage, backing.first, backing.second, 0});
        }
        {  // on the trace: what this bind maps and unmaps (an unmapped page reads zero: a texture on it reads black)
            std::size_t mapped = 0, unmapped = 0;
            char ranges[400];
            int used = 0;
            std::uint64_t run_start = 0, run_end = 0;
            std::size_t runs = 0;
            const auto flush = [&] {
                if (run_end > run_start && runs < 8 && used < int(sizeof ranges) - 40)
                    used += std::snprintf(ranges + used, sizeof ranges - std::size_t(used), " 0x%llx+%llu",
                                          (unsigned long long)run_start,
                                          (unsigned long long)((run_end - run_start) / Window::kPage));
                if (run_end > run_start) ++runs;
            };
            ranges[0] = 0;
            for (const auto& [va, backing] : pages) {
                if (backing.first) {
                    ++mapped;
                    continue;
                }
                ++unmapped;
                if (va != run_end) {
                    flush();
                    run_start = va;
                }
                run_end = va + Window::kPage;
            }
            flush();
            if (unmapped)
                bootytrap::tracy_cpu::message("window bind: %zu pages mapped, %zu unmapped in %zu ranges:%s%s", mapped,
                                              unmapped, runs, ranges, runs > 8 ? " ..." : "");
        }
        std::vector<VkSparseBufferMemoryBindInfo> infos;
        for (std::size_t k = 0; k < per_buffer.size(); ++k)
            if (!per_buffer[k].empty())
                infos.push_back({window.buffers[k], std::uint32_t(per_buffer[k].size()), per_buffer[k].data()});
        if (infos.empty()) return;
        // the census' sparse bind figures (vk_census.h): each range is one page-table operation in the kernel (two on
        // RDNA2, RADV's null-PRT alias), which the next submission waits for
        std::int64_t ranges = 0;
        for (const auto& b : per_buffer) ranges += std::int64_t(b.size());
        {
            static auto& n = bootytrap::stats::named("window.bind.calls");
            static auto& r = bootytrap::stats::named("window.bind.ranges");
            static auto& pg = bootytrap::stats::named("window.bind.pages");
            static auto& hn = bootytrap::stats::named("window.bind.hazard_calls");
            static auto& hr = bootytrap::stats::named("window.bind.hazard_ranges");
            static auto& hp = bootytrap::stats::named("window.bind.hazard_pages");
            n.fetch_add(1, std::memory_order_relaxed);
            r.fetch_add(ranges, std::memory_order_relaxed);
            pg.fetch_add(std::int64_t(pages.size()), std::memory_order_relaxed);
            if (hazard) {
                hn.fetch_add(1, std::memory_order_relaxed);
                hr.fetch_add(ranges, std::memory_order_relaxed);
                hp.fetch_add(std::int64_t(pages.size()), std::memory_order_relaxed);
            }
        }
        const std::uint64_t signal = window.value + 1;
        std::vector<VkSemaphore> wait_semaphores;
        std::vector<std::uint64_t> wait_values;
        if (window.value) {
            wait_semaphores.push_back(window.progress);
            wait_values.push_back(window.value);
        }
        // CopyPageMappingsBatchX without NO_HAZARD: every queue's earlier work finishes on the old mapping first
        if (hazard)
            for (const auto& [semaphore, value] : context->last_submitted_locked()) {
                wait_semaphores.push_back(semaphore);
                wait_values.push_back(value);
                ++window.hazard_waits;
            }
        VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
        timeline.waitSemaphoreValueCount = std::uint32_t(wait_values.size());
        timeline.pWaitSemaphoreValues = wait_values.data();
        timeline.signalSemaphoreValueCount = 1;
        timeline.pSignalSemaphoreValues = &signal;
        VkBindSparseInfo sparse{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, &timeline};
        sparse.waitSemaphoreCount = std::uint32_t(wait_semaphores.size());
        sparse.pWaitSemaphores = wait_semaphores.data();
        sparse.bufferBindCount = std::uint32_t(infos.size());
        sparse.pBufferBinds = infos.data();
        sparse.signalSemaphoreCount = 1;
        sparse.pSignalSemaphores = &window.progress;
        if (bootytrap::submit_timeline::on())
            bootytrap::submit_timeline::line("bind\t%lld\t%d\t%zu\t%zu\n", (long long)bootytrap::submit_timeline::now_ns(),
                                             int(hazard), wait_semaphores.size(), pages.size());
        if (hazard && bootytrap::gpu_idle::on()) bootytrap::gpu_idle::hazard_bind(bootytrap::submit_timeline::now_ns());
        const std::int64_t bind_start = bootytrap::stats::now_ns();
        const VkResult result = vk.vkQueueBindSparse(queue, 1, &sparse, VK_NULL_HANDLE);
        {
            static auto& us = bootytrap::stats::named("window.bind.cpu_us");
            us.fetch_add((bootytrap::stats::now_ns() - bind_start) / 1000, std::memory_order_relaxed);
        }
        ++window.bind_calls;
        if (result == VK_SUCCESS) {
            window.value = signal;
        } else {
            ++window.failed;
            if (result == VK_ERROR_DEVICE_LOST) context->mark_device_lost();
            BT_DEBUG_FIRST(8, "d3d12", "GPU window: vkQueueBindSparse of %zu pages failed (%d)\n", pages.size(),
                           int(result));
        }
    };
    std::map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>> heap_pages;
    {
        std::vector<std::tuple<std::uint64_t, VkDeviceMemory, VkDeviceSize>> heap_binds;
        {
            std::lock_guard lock(window.heap_binds_mutex);
            heap_binds.swap(window.heap_binds);
        }
        for (const auto& [va, memory, offset] : heap_binds) {
            if (memory) {
                window.title_pages.insert(va);
                heap_pages[va] = {memory, offset};
            } else {
                window.title_pages.erase(va);
                std::lock_guard lock(arena.mutex);
                heap_pages[va] = arena_backing(va);
            }
        }
    }
    if (arena.lazy) {
        std::vector<std::size_t> chunks;
        {
            std::lock_guard lock(arena.mutex);
            chunks.swap(arena.unbound_chunks);
        }
        std::map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>> chunk_pages;
        for (const std::size_t k : chunks) {
            const VkDeviceSize at = VkDeviceSize(k) * Arena::kChunk;
            const VkDeviceSize end = std::min(at + Arena::kChunk, window.arena_bound);
            for (VkDeviceSize va = at; va < end; va += Window::kPage)
                if (!window.title_pages.count(va)) chunk_pages[va] = {arena.chunks[k], va - at};
        }
        bind(chunk_pages);
    }
    bind(heap_pages);
    if (window.arena_pending && !arena.lazy) {
        window.arena_pending = false;
        std::map<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>> arena_pages;
        // One entry per page coalesces into one bind; the map keeps the code path single.
        for (VkDeviceSize va = 0; va < window.arena_bound; va += Window::kPage)
            arena_pages[va] = {arena.memory, va};
        bind(arena_pages);
    }
    ++window.flushes;
    window.events.clear();
    {
        // Async: the stages up to the one this submission was held with. Otherwise everything up to now.
        const std::uint64_t limit = bootytrap::window_stage_limit;
        std::lock_guard lock(window.stage_mutex);
        while (!window.stages.empty() && (!limit || window.stages.front().id <= limit)) {
            auto& staged = window.stages.front().events;
            window.events.insert(window.events.end(), staged.begin(), staged.end());
            window.stages.pop_front();
        }
        if (!limit) rt::d3d12_xs::take_gpu_page_events(window.events);
    }
    // The pages whose own change replaces or removes a mapping (gpu_pages.cpp marks those): only they wait for the
    // GPU work before them; the flush's other pages bind ahead of that wait, as in a flush without a hazard
    std::vector<std::uint64_t> hazard_vas;
    for (const auto& e : window.events)
        if (e.hazard) {
            hazard = true;
            if (e.va != ~std::uint64_t(0)) hazard_vas.push_back(e.va);
        }
    std::sort(hazard_vas.begin(), hazard_vas.end());
#if defined(TRACY_ENABLE)
    tracy_events = window.events.size();
#endif
    {  // the census line's window figures (vk_census.h)
        static auto& slab = bootytrap::stats::named("window.events_slab");
        static auto& written = bootytrap::stats::named("window.events_written");
        static auto& remap = bootytrap::stats::named("window.events_remap");
        std::int64_t n_slab = 0, n_written = 0;
        for (const auto& e : window.events) {
            if (e.slab && e.va != ~std::uint64_t(0)) ++n_slab;
            else if (e.va == ~std::uint64_t(0)) ++n_written;
        }
        slab.fetch_add(n_slab, std::memory_order_relaxed);
        written.fetch_add(n_written, std::memory_order_relaxed);
        remap.fetch_add(std::int64_t(window.events.size()) - n_slab - n_written, std::memory_order_relaxed);
    }
    if (hazard && (++window.hazard_binds & (window.hazard_binds - 1)) == 0)
        BT_INFO("d3d12", "GPU window: %llu slot-31 remaps bound after all earlier GPU work (%llu queue waits)\n",
                (unsigned long long)window.hazard_binds, (unsigned long long)window.hazard_waits);
    // Each page's changes in order; the last one per page is bound (a map here was a share of flush_window's own time)
    std::vector<std::pair<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>>> pages;
    // Where a VA goes when no title page is bound there: the arena's chunk below its end, else nothing.
    const auto fallback = [&](std::uint64_t va) -> std::pair<VkDeviceMemory, VkDeviceSize> {
        if (va >= window.arena_bound) return {VK_NULL_HANDLE, 0};
        std::lock_guard lock(arena.mutex);
        return arena_backing(va);
    };
    const auto unbind = [&](std::uint64_t va) {
        const auto it = window.bound.find(va);
        if (it == window.bound.end()) return;
        release_page(it->second);
        window.bound.erase(it);
        if (va < window.arena_bound) window.title_pages.erase(va);
        if (residency_report()) {
            std::lock_guard lock(window.bound_mutex);
            window.bound_pages.erase(va);
        }
        pages.push_back({va, fallback(va)});
    };
    std::vector<std::uint64_t> referenced;  // pages, sorted and unique before use
    for (const auto& e : window.events) {
        if (e.slab && e.va != ~std::uint64_t(0)) {
            if (e.va % Window::kPage || e.va >= window.size) {
                BT_WARN_FIRST(8, "d3d12", "GPU window: slab page at 0x%llx is outside it\n",
                              static_cast<unsigned long long>(e.va));
                continue;
            }
            unbind(e.va);
            window.mapped.erase(e.va);
            if (e.section) {
                const auto memory = reinterpret_cast<VkDeviceMemory>(e.section);
                window.direct[e.va] = {memory, e.offset};
                pages.push_back({e.va, {memory, e.offset}});
                if (e.va < window.arena_bound) window.title_pages.insert(e.va);
                if (residency_report()) {
                    std::lock_guard lock(window.bound_mutex);
                    window.bound_pages.insert(e.va);
                }
                ++window.direct_bound;
            } else if (window.direct.erase(e.va)) {
                if (e.va < window.arena_bound) window.title_pages.erase(e.va);
                if (residency_report()) {
                    std::lock_guard lock(window.bound_mutex);
                    window.bound_pages.erase(e.va);
                }
                pages.push_back({e.va, fallback(e.va)});
            }
            continue;
        }
        if (e.va == ~std::uint64_t(0)) {  // DirectStorage wrote the page: its copy, if it has one, follows
            if (const auto it = window.backed.find({e.section, e.offset}); it != window.backed.end()) {
                if (e.begin == 0 && e.end >= Window::kPage) {
                    section_recopy_check = recopy_check_on();
                    copy_window_page({e.section, e.offset}, it->second.slot);
                    section_recopy_check = false;
                } else {
                    copy_window_bytes({e.section, e.offset}, it->second.slot, e.begin, e.end);
                }
            }
            continue;
        }
        if (e.va % Window::kPage || e.va >= window.size) {
            BT_DEBUG_FIRST(8, "d3d12", "GPU window: page 0x%llx is outside it\n",
                           static_cast<unsigned long long>(e.va));
            continue;
        }
        if (const auto d = window.direct.find(e.va); d != window.direct.end()) {  // slab memory bound there
            if (!e.section) continue;  // not slot 31's page to unmap
            window.direct.erase(d);
            if (e.va < window.arena_bound) window.title_pages.erase(e.va);
        }
        unbind(e.va);  // a remap or an unmap ends what was bound there
        if (e.section) {
            window.mapped[e.va] = {e.section, e.offset};
            ++window.pages_bound;
            if (window.bind_all) referenced.push_back(e.va);
        } else {
            window.mapped.erase(e.va);
            ++window.pages_unbound;
        }
    }
    // The mapped pages submissions read since the last flush get their copy and their bind; mirror pages are
    // copied again at every reference (the title writes them on the CPU).
    {
        take_pending_references(referenced);
        std::sort(referenced.begin(), referenced.end());
        referenced.erase(std::unique(referenced.begin(), referenced.end()), referenced.end());
    }
    std::lock_guard mirrors_lock(window.mirrors_mutex);
    for (const auto& [start, bytes] : window.mirrors_gone)
        for (std::uint64_t va = start & ~(Window::kPage - 1); va < start + bytes; va += Window::kPage)
            if (const auto it = window.bound.find(va); it != window.bound.end() && !it->second.section) unbind(va);
    window.mirrors_gone.clear();
    if (window.flushes % 512 == 0) {
        if (recopy_check_on() && mirror_recopies && window.flushes % 4096 == 0)
            BT_WARN("gpu markers", "mirror references kept as they were (title unchanged): %llu; recopies: %llu; "
                    "%llu over GPU writes (%llu of them changed by the title too) in %zu pages; %llu changed by the "
                    "title\n", (unsigned long long)mirror_unchanged, (unsigned long long)mirror_recopies,
                    (unsigned long long)mirror_overwrites, (unsigned long long)mirror_both,
                    overwritten_pages.size(), (unsigned long long)mirror_cpu_changes);
        if (window.direct_bound && window.flushes % 4096 == 0)
            BT_INFO("d3d12", "GPU window: %zu slab pages bound now (%llu MiB), %zu slot pages\n",
                    window.direct.size(), static_cast<unsigned long long>(window.direct.size() >> 4),
                    window.bound.size());
        if (window.cpu_pages_bound && window.flushes % 4096 == 0)
            BT_INFO("d3d12", "GPU window: %zu title CPU pages bound as mirror pages now (%llu bound in all)\n",
                    window.cpu_pages.size(), static_cast<unsigned long long>(window.cpu_pages_bound));
        window.cpu_unreadable.clear();
        for (auto it = window.cpu_pages.begin(); it != window.cpu_pages.end();) {
            if (window.flushes - it->second > Window::kCpuPageIdle) {
                const std::uint64_t va = it->first;
                it = window.cpu_pages.erase(it);
                if (const auto b = window.bound.find(va); b != window.bound.end() && !b->second.section) unbind(va);
            } else {
                ++it;
            }
        }
    }
    for (const std::uint64_t va : referenced) {
        if (va >= window.size || window.direct.count(va)) continue;
        if (const auto it = window.bound.find(va); it != window.bound.end()) {
            if (!it->second.section) {
                if (const auto b = window.backed.find(it->second); b != window.backed.end()) {
                    recopy_check = true;
                    copy_window_page(it->second, b->second.slot);
                    recopy_check = false;
                }
                if (const auto c = window.cpu_pages.find(va); c != window.cpu_pages.end()) c->second = window.flushes;
            }
            continue;
        }
        SectionPage page;
        if (const auto it = window.mapped.find(va); it != window.mapped.end()) {
            page = it->second;
        } else if (in_window_mirror(va)) {
            page = {nullptr, va};
        } else if (va >= window.arena_bound && !window.cpu_unreadable.count(va)) {
            // GPU_VISIBLE_ONLY: CPU-only memory (VirtualAlloc, CPU heap, the image) is not in the console GPU's
            // page tables, so a reference to it is a guess that went wrong; kept with the unreadable pages
            static const bool visible_only = sw::get(sw::GPU_VISIBLE_ONLY);
            if (visible_only && !rt::memory::gpu_visible_extent(va, Window::kPage)) {
                window.cpu_unreadable.insert(va);
                bootytrap::copy_ledger::note(bootytrap::copy_ledger::kSkippedInvisible, Window::kPage, va);
                continue;
            }
            if (!title_cpu_page(va)) {
                window.cpu_unreadable.insert(va);
                continue;
            }
            page = {nullptr, va};
            window.cpu_pages[va] = window.flushes;
            ++window.cpu_pages_bound;
            note_title_copy("a title CPU page bound as a mirror page");
        } else {
            continue;
        }
        std::uint32_t slot = 0;
        const bool fresh = !window.backed.count(page);
        if (!acquire_page(page, slot)) continue;
        if (!page.section && !fresh) {
            recopy_check = true;
            copy_window_page(page, slot);
            recopy_check = false;
        }
        if (page.section) note_title_copy("a mapped page bound on reference");
        window.bound[va] = page;
        if (va < window.arena_bound) window.title_pages.insert(va);
        if (residency_report()) {
            std::lock_guard lock(window.bound_mutex);
            window.bound_pages.insert(va);
        }
        pages.push_back({va, slot_backing(slot)});
    }
    {
        static auto& refs = bootytrap::stats::named("window.referenced");
        static auto& unchanged = bootytrap::stats::named("window.mirror_unchanged");
        static auto& copied = bootytrap::stats::named("window.pages_copied");
        refs.fetch_add(std::int64_t(referenced.size()), std::memory_order_relaxed);
        unchanged.store(std::int64_t(mirror_unchanged), std::memory_order_relaxed);
        copied.store(std::int64_t(window.pages_copied), std::memory_order_relaxed);
    }
    if (!pages.empty()) {
        std::stable_sort(pages.begin(), pages.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::size_t kept = 0;  // the last change of each page
        for (std::size_t i = 0; i < pages.size(); ++i) {
            if (i + 1 < pages.size() && pages[i + 1].first == pages[i].first) continue;
            pages[kept++] = pages[i];
        }
        pages.resize(kept);
#if defined(TRACY_ENABLE)
        tracy_pages = pages.size();
#endif
        if (hazard) {
            std::vector<std::pair<std::uint64_t, std::pair<VkDeviceMemory, VkDeviceSize>>> replaced, rest;
            for (const auto& page : pages)
                (std::binary_search(hazard_vas.begin(), hazard_vas.end(), page.first) ? replaced : rest).push_back(page);
            hazard = false;
            bind(rest);
            hazard = true;
            bind(replaced);
        } else {
            bind(pages);
        }
    }
    flush_image_binds(queue);
    return window.value;
}

void DeviceState::flush_image_binds(VkQueue queue) {
    std::vector<Window::ImageBinds> pending;
    std::vector<Window::BufferBinds> buffers;
    {
        std::lock_guard lock(window.image_binds_mutex);
        pending.swap(window.image_binds);
        buffers.swap(window.buffer_binds);
    }
    if (pending.empty() && buffers.empty()) return;
    std::vector<VkSparseImageOpaqueMemoryBindInfo> infos;
    for (const auto& p : pending) infos.push_back({p.image, std::uint32_t(p.binds.size()), p.binds.data()});
    std::vector<VkSparseBufferMemoryBindInfo> buffer_infos;
    for (const auto& b : buffers) buffer_infos.push_back({b.buffer, std::uint32_t(b.binds.size()), b.binds.data()});
    const std::uint64_t wait = window.value, signal = window.value + 1;
    VkTimelineSemaphoreSubmitInfo timeline{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    timeline.waitSemaphoreValueCount = wait ? 1 : 0;
    timeline.pWaitSemaphoreValues = &wait;
    timeline.signalSemaphoreValueCount = 1;
    timeline.pSignalSemaphoreValues = &signal;
    VkBindSparseInfo sparse{VK_STRUCTURE_TYPE_BIND_SPARSE_INFO, &timeline};
    sparse.waitSemaphoreCount = wait ? 1 : 0;
    sparse.pWaitSemaphores = &window.progress;
    sparse.imageOpaqueBindCount = std::uint32_t(infos.size());
    sparse.pImageOpaqueBinds = infos.data();
    sparse.bufferBindCount = std::uint32_t(buffer_infos.size());
    sparse.pBufferBinds = buffer_infos.data();
    sparse.signalSemaphoreCount = 1;
    sparse.pSignalSemaphores = &window.progress;
    const VkResult result = context->vk.vkQueueBindSparse(queue, 1, &sparse, VK_NULL_HANDLE);
    ++window.bind_calls;
    if (result == VK_SUCCESS) {
        window.value = signal;
    } else {
        ++window.failed;
        if (result == VK_ERROR_DEVICE_LOST) context->mark_device_lost();
        BT_WARN("d3d12", "shared render targets: vkQueueBindSparse of %zu images, %zu buffers failed (%d)\n",
                pending.size(), buffers.size(), int(result));
    }
}

VkBufferCreateInfo DeviceState::sparse_buffer_info(VkDeviceSize bytes) const {
    VkBufferCreateInfo result{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    result.size = bytes;
    result.flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT |
                   VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
    result.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                   VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                   VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                   VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (info.conditional_rendering) result.usage |= VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT;
    // D3D12 reserved buffers are visible to DIRECT, COPY and COMPUTE queues without exposing Vulkan
    // queue-family ownership. Their tile bindings and accesses may use distinct families, so match the
    // CONCURRENT sharing policy used for ordinary buffers and the GPU address arena.
    share(result);
    return result;
}

bool DeviceState::ensure_backed(VkDeviceSize start, VkDeviceSize bytes) {
    if (!arena.lazy) return true;
    if (!bytes) return true;
    auto& vk = context->vk;
    for (std::size_t k = start / Arena::kChunk; k <= (start + bytes - 1) / Arena::kChunk && k < arena.chunks.size(); ++k) {
        if (arena.chunks[k]) continue;
        const VkDeviceSize at = VkDeviceSize(k) * Arena::kChunk;
        VkMemoryAllocateInfo allocate{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocate.allocationSize = std::min(Arena::kChunk, arena.size - at);
        allocate.memoryTypeIndex = arena.memory_type;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        {
            const bootytrap::memory_report::Scope memory_tag(bootytrap::memory_report::arena);
            if (vk.vkAllocateMemory(info.device, &allocate, nullptr, &memory) != VK_SUCCESS) memory = VK_NULL_HANDLE;
        }
        VkMemoryMapPlacedInfoEXT placed{VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT};
        placed.pPlacedAddress = arena.mapped + at;
        VkMemoryMapInfoKHR map{VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, &placed};
        map.flags = VK_MEMORY_MAP_PLACED_BIT_EXT;
        map.memory = memory;
        map.size = VK_WHOLE_SIZE;
        void* mapped = nullptr;
        if (!memory || !vk.vkMapMemory2KHR || vk.vkMapMemory2KHR(info.device, &map, &mapped) != VK_SUCCESS ||
            mapped != arena.mapped + at) {
            if (memory) vk.vkFreeMemory(info.device, memory, nullptr);
            BT_WARN_FIRST(8, "d3d12", "GPU address arena: chunk %zu could not be backed\n", k);
            return false;
        }
        if (rt::memory::initial_contents(rt::memory::Origin::lazy_arena_chunk, 0, false, zero_rules()) ==
            rt::memory::Initial::zero)
            std::memset(arena.mapped + at, 0, std::size_t(allocate.allocationSize));
        arena.chunks[k] = memory;
        arena.unbound_chunks.push_back(k);
    }
    return true;
}

bool DeviceState::arena_backed(VkDeviceSize va, VkDeviceSize bytes) {
    if (!arena.lazy) return true;
    if (!bytes || va + bytes > arena.size) return false;
    std::lock_guard lock(arena.mutex);
    for (std::size_t k = va / Arena::kChunk; k <= (va + bytes - 1) / Arena::kChunk; ++k)
        if (!arena.chunks[k]) return false;
    return true;
}

bool DeviceState::arena_reserve(VkDeviceSize start, VkDeviceSize bytes) {
    if (!bytes || start > arena.size || bytes > arena.size - start) return false;
    std::lock_guard lock(arena.mutex);
    if (in_runtime_block(start, bytes)) return false;
    if (!ensure_backed(start, bytes)) return false;
    arena.peak_end = std::max(arena.peak_end, start + bytes);
    return true;
}

namespace {
constexpr VkDeviceSize kEarlyLayerBytes = VkDeviceSize(512) << 20;
constexpr VkDeviceSize kEarlyLayerAt = DeviceState::Window::kBuffer - kEarlyLayerBytes;  // [0xdfc00000, 0xffc00000)
std::atomic<bool> g_early_layer{false};
}  // namespace

void DeviceState::reserve_runtime_blocks(VkDeviceSize want) {
    constexpr VkDeviceSize kGranule = 64 * 1024;
    VkDeviceSize got = 0;
    // The block reserved before the title ran (reserve_layer_range_before_title), when it is inside this arena
    if (g_early_layer.exchange(false)) {
        if (kEarlyLayerAt + kEarlyLayerBytes <= arena.size && want >= kEarlyLayerBytes) {
            arena.runtime.push_back({kEarlyLayerAt, kEarlyLayerBytes});
            arena.free[kEarlyLayerAt] = kEarlyLayerBytes;
            got = kEarlyLayerBytes;
            BT_INFO("d3d12", "GPU address arena: layer range [0x%llx, 0x%llx), reserved before the title ran\n",
                    (unsigned long long)kEarlyLayerAt, (unsigned long long)(kEarlyLayerAt + kEarlyLayerBytes));
        } else {
            rt::os::vm::release(reinterpret_cast<void*>(kEarlyLayerAt));
        }
    }
    std::vector<std::pair<VkDeviceSize, VkDeviceSize>> free_regions;
    for (VkDeviceSize at = kArenaReserved; at < arena.size;) {
        const auto region = rt::os::vm::query(reinterpret_cast<void*>(at));
        if (!region) break;
        const VkDeviceSize base = region->base;
        const VkDeviceSize end = std::min<VkDeviceSize>(base + region->size, arena.size);
        if (region->state == rt::os::vm::State::free) {
            const VkDeviceSize b = (std::max(base, at) + kGranule - 1) / kGranule * kGranule;
            const VkDeviceSize e = end / kGranule * kGranule;
            if (e > b && e - b >= (1u << 20)) free_regions.push_back({b, e - b});
        }
        if (end <= at) break;
        at = end;
    }
    for (auto it = free_regions.rbegin(); it != free_regions.rend() && got < want; ++it) {
        const VkDeviceSize size = std::min(it->second, want - got);
        const VkDeviceSize offset = it->first + it->second - size;  // the top of the region
        if (!rt::os::vm::reserve(reinterpret_cast<void*>(offset), size)) continue;
        arena.runtime.push_back({offset, size});
        BT_INFO("d3d12", "GPU address arena: layer range [0x%llx, 0x%llx)\n", (unsigned long long)offset,
                     (unsigned long long)(offset + size));
        arena.free[offset] = size;
        got += size;
    }
    BT_INFO("d3d12", "GPU address arena: %llu MiB of process address space reserved for the layer's "
                 "own ranges in %zu block(s)\n", (unsigned long long)(got >> 20), arena.runtime.size());
}

bool DeviceState::arena_allocate(VkDeviceSize bytes, VkDeviceSize alignment, VkDeviceSize& out, ArenaUse use) {
    if (!bytes || bytes > arena.size) return false;
    std::lock_guard lock(arena.mutex);
    for (auto it = arena.free.begin(); it != arena.free.end(); ++it) {
        VkDeviceSize start = (it->first + alignment - 1) / alignment * alignment;
        const VkDeviceSize end = it->first + it->second;
        // A heap's tiles name one memory object (TileHeapAllocation): in a lazy arena it stays inside one chunk.
        if (arena.lazy && use == arena_heap && bytes <= Arena::kChunk &&
            start / Arena::kChunk != (start + bytes - 1) / Arena::kChunk)
            start = (start / Arena::kChunk + 1) * Arena::kChunk;
        if (start >= end || bytes > end - start) continue;
        if (arena.lazy && use == arena_heap && bytes > Arena::kChunk) break;
        if (!ensure_backed(start, bytes)) break;
        const VkDeviceSize block = it->first;
        arena.free.erase(it);
        if (start > block) arena.free[block] = start - block;
        if (start + bytes < end) arena.free[start + bytes] = end - (start + bytes);
        out = start;
        ++arena.allocations;
        arena.in_use += bytes;
        arena.peak_in_use = std::max(arena.peak_in_use, arena.in_use);
        arena.peak_end = std::max(arena.peak_end, start + bytes);
        arena.use_in_use[use] += bytes;
        arena.use_peak[use] = std::max(arena.use_peak[use], arena.use_in_use[use]);
        if (arena.log)
            BT_INFO("d3d12", "arena %s VA 0x%llx + 0x%llx\n", kArenaUseNames[use],
                         (unsigned long long)start, (unsigned long long)bytes);
        return true;
    }
    ++arena.failures;
    if (arena.log)
        BT_INFO("d3d12", "arena %s: no room for 0x%llx bytes\n", kArenaUseNames[use],
                     (unsigned long long)bytes);
    return false;
}

// DEBUG (BOOTYTRAP_ADDR_CHECK): rdna2spirv emit/compute.rs ADDR_CHECK_PAGE, the top 64 KiB of the runtime's range
static constexpr VkDeviceSize kAddrCheckPage = 0xffbf0000, kAddrCheckBytes = 0x10000;

void DeviceState::addr_check_setup() {
    if (!sw::get(sw::ADDR_CHECK)) return;
    std::lock_guard lock(arena.mutex);
    for (auto it = arena.free.begin(); it != arena.free.end(); ++it) {
        const VkDeviceSize block = it->first, end = it->first + it->second;
        if (block > kAddrCheckPage || kAddrCheckPage + kAddrCheckBytes > end) continue;
        if (!ensure_backed(kAddrCheckPage, kAddrCheckBytes)) break;
        arena.free.erase(it);
        if (kAddrCheckPage > block) arena.free[block] = kAddrCheckPage - block;
        if (kAddrCheckPage + kAddrCheckBytes < end) arena.free[kAddrCheckPage + kAddrCheckBytes] = end - kAddrCheckPage - kAddrCheckBytes;
        std::memset(arena.mapped + kAddrCheckPage, 0, kAddrCheckBytes);
        addr_check_on = true;
        BT_WARN("addr check", "debug page at console 0x%llx\n", (unsigned long long)kAddrCheckPage);
        return;
    }
    BT_WARN("addr check", "the debug page at console 0x%llx is not free in the runtime's range: off\n",
            (unsigned long long)kAddrCheckPage);
}

void DeviceState::addr_check_report(const char* when) {
    if (!addr_check_on) return;
    const auto* w = reinterpret_cast<const volatile std::uint32_t*>(arena.mapped + kAddrCheckPage);
    const std::uint32_t count = w[0];
    if (count == addr_check_seen) return;
    const std::uint32_t kept = std::min<std::uint32_t>(count, 4000);
    // per (instruction, kind): how often and the first VA
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::pair<std::uint32_t, std::uint64_t>> by;
    for (std::uint32_t i = 0; i < kept; ++i) {
        const volatile std::uint32_t* r = w + 4 + 4 * i;
        auto& e = by[{r[0], r[3]}];
        if (!e.first++) e.second = r[1] | (std::uint64_t(r[2]) << 32);
    }
    static const char* const kKinds[] = {"?", "global", "s_load", "bvh node", "buffer emulation", "native V#"};
    BT_WARN("addr check", "%s: %u out-of-window accesses so far (%u recorded)\n", when, count, kept);
    for (const auto& [key, e] : by)
        BT_WARN("addr check", "  instruction +0x%x (%s): %u times, first VA 0x%llx\n", key.first,
                key.second < 6 ? kKinds[key.second] : "?", e.first, (unsigned long long)e.second);
    addr_check_seen = count;
}

void DeviceState::report_arena() {
    std::lock_guard lock(arena.mutex);
    if (!arena.size) return;
    const double mib = 1.0 / (1 << 20);
    BT_INFO("d3d12", "GPU address arena: peak end %.1f of %.1f MiB (%.1f%%), peak live %.1f MiB "
                 "(buffers %.1f, descriptor heaps %.1f, shaders %.1f, heaps %.1f), %llu allocations, %llu refused\n",
                 arena.peak_end * mib, arena.size * mib, 100.0 * double(arena.peak_end) / double(arena.size),
                 arena.peak_in_use * mib, arena.use_peak[arena_buffer] * mib,
                 arena.use_peak[arena_descriptor_heap] * mib, arena.use_peak[arena_shader] * mib,
                 arena.use_peak[arena_heap] * mib,
                 (unsigned long long)arena.allocations, (unsigned long long)arena.failures);
}

void DeviceState::arena_release(VkDeviceSize offset, VkDeviceSize bytes, ArenaUse use) {
    if (!bytes) return;
    std::lock_guard lock(arena.mutex);
    if (!in_runtime_block(offset, bytes)) return;  // a title range (arena_reserve): never layer space
    if (arena.log)
        BT_INFO("d3d12", "arena %s VA 0x%llx + 0x%llx released\n", kArenaUseNames[use],
                     (unsigned long long)offset, (unsigned long long)bytes);
    arena.in_use -= bytes;
    arena.use_in_use[use] -= bytes;
    auto it = arena.free.emplace(offset, bytes).first;
    if (auto next = std::next(it); next != arena.free.end() && it->first + it->second == next->first) {
        it->second += next->second;
        arena.free.erase(next);
    }
    if (it != arena.free.begin()) {
        if (auto previous = std::prev(it); previous->first + previous->second == it->first) {
            previous->second += it->second;
            arena.free.erase(it);
        }
    }
}

bool DeviceState::pool_take_pages(ImagePool::Block& b, std::uint32_t pages, std::uint32_t& first) {
    auto best = b.free.end();
    for (auto it = b.free.begin(); it != b.free.end(); ++it)
        if (it->second >= pages && (best == b.free.end() || it->second < best->second)) best = it;
    if (best == b.free.end()) return false;
    first = best->first;
    const std::uint32_t left = best->second - pages;
    b.free.erase(best);
    if (left) b.free[first + pages] = left;
    b.used_pages += pages;
    return true;
}

void DeviceState::pool_give_pages(ImagePool::Block& b, std::uint32_t first, std::uint32_t pages) {
    auto it = b.free.emplace(first, pages).first;
    if (const auto next = std::next(it); next != b.free.end() && it->first + it->second == next->first) {
        it->second += next->second;
        b.free.erase(next);
    }
    if (it != b.free.begin()) {
        const auto previous = std::prev(it);
        if (previous->first + previous->second == it->first) {
            previous->second += it->second;
            b.free.erase(it);
        }
    }
    b.used_pages -= pages;
}

DeviceState::ImagePool::Block* DeviceState::pool_pages(std::uint32_t type_bits, const VkMemoryRequirements& requirements, std::uint32_t pages,
                                                       std::uint32_t& first) const {
    std::vector<ImagePool::Block*> order;
    for (auto& b : image_pool.blocks)
        if ((type_bits >> b->type) & 1) order.push_back(b.get());
    // Fullest first, so emptier blocks drain and can be freed
    std::sort(order.begin(), order.end(), [](auto* x, auto* y) { return x->used_pages > y->used_pages; });
    for (ImagePool::Block* b : order)
        if (pool_take_pages(*b, pages, first)) return b;
    VkMemoryRequirements block = requirements;
    block.size = ImagePool::kBlock;
    auto b = std::make_unique<ImagePool::Block>();
    b->memory = allocate(block, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &b->flags, false, &b->type);
    if (!b->memory) return nullptr;
    b->free[0] = ImagePool::kPages;
    static auto& blocks = bootytrap::stats::named("image_pool.blocks");
    blocks.fetch_add(1, std::memory_order_relaxed);
    if (!pool_take_pages(*b, pages, first)) {
        context->vk.vkFreeMemory(info.device, b->memory, nullptr);
        return nullptr;
    }
    image_pool.blocks.push_back(std::move(b));
    return image_pool.blocks.back().get();
}

bool DeviceState::pool_allocate(const VkMemoryRequirements& requirements, PoolAllocation& out, VkMemoryPropertyFlags* chosen) const {
    if (requirements.size > ImagePool::kMaxPooled || requirements.alignment > ImagePool::kPage) return false;
    BT_SECTION("vk allocate (pooled)");
    const VkDeviceSize align = std::max<VkDeviceSize>(requirements.alignment, ImagePool::kAlign);
    VkDeviceSize size = (requirements.size + align - 1) / align * align;
    std::lock_guard lock(image_pool.mutex);
    if (size > ImagePool::kSlabMax) {
        const auto pages = std::uint32_t((size + ImagePool::kPage - 1) / ImagePool::kPage);
        std::uint32_t first = 0;
        ImagePool::Block* b = pool_pages(requirements.memoryTypeBits, requirements, pages, first);
        if (!b) return false;
        out = {b, VkDeviceSize(first) * ImagePool::kPage, VkDeviceSize(pages) * ImagePool::kPage, nullptr};
    } else {
        // A multiple of the alignment, so every slot of a slab (page-aligned) is aligned
        size = (pool_class(size) + align - 1) / align * align;
        ImagePool::Slab* slab = nullptr;
        for (auto& [key, list] : image_pool.partial) {
            if (key.second != size || !((requirements.memoryTypeBits >> key.first) & 1) || list.empty()) continue;
            slab = list.back();
            break;
        }
        if (!slab) {
            std::uint32_t first = 0;
            ImagePool::Block* b = pool_pages(requirements.memoryTypeBits, requirements, ImagePool::kSlabPages, first);
            if (!b) return false;
            auto made = std::make_unique<ImagePool::Slab>();
            made->block = b;
            made->first_page = first;
            made->slot = size;
            const auto slots = std::uint32_t(ImagePool::kSlabPages * ImagePool::kPage / size);
            for (std::uint32_t i = slots; i-- > 0;) made->free.push_back(i);
            slab = made.get();
            image_pool.slabs.push_back(std::move(made));
            image_pool.partial[{b->type, size}].push_back(slab);
        }
        const std::uint32_t index = slab->free.back();
        slab->free.pop_back();
        ++slab->used;
        if (slab->free.empty()) std::erase(image_pool.partial[{slab->block->type, size}], slab);
        out = {slab->block, VkDeviceSize(slab->first_page) * ImagePool::kPage + index * size, size, slab};
    }
    static auto& pooled_bytes = bootytrap::stats::named("image_pool.bytes_used");
    pooled_bytes.fetch_add(std::int64_t(out.size), std::memory_order_relaxed);
    if (chosen) *chosen = out.block->flags;
    return true;
}

void DeviceState::pool_release(const PoolAllocation& a) const {
    std::lock_guard lock(image_pool.mutex);
    ImagePool::Block& b = *a.block;
    if (ImagePool::Slab* slab = a.slab) {
        const auto key = std::make_pair(b.type, slab->slot);
        if (slab->free.empty()) image_pool.partial[key].push_back(slab);
        slab->free.push_back(std::uint32_t((a.offset - VkDeviceSize(slab->first_page) * ImagePool::kPage) / slab->slot));
        if (--slab->used == 0) {
            std::erase(image_pool.partial[key], slab);
            pool_give_pages(b, slab->first_page, ImagePool::kSlabPages);
            std::erase_if(image_pool.slabs, [&](const auto& s) { return s.get() == slab; });
        }
    } else {
        pool_give_pages(b, std::uint32_t(a.offset / ImagePool::kPage), std::uint32_t(a.size / ImagePool::kPage));
    }
    static auto& pooled_bytes = bootytrap::stats::named("image_pool.bytes_used");
    pooled_bytes.fetch_sub(std::int64_t(a.size), std::memory_order_relaxed);
    if (b.used_pages) return;
    // Empty: keep it when it is the only empty block
    std::size_t empty = 0;
    for (const auto& other : image_pool.blocks) empty += other->used_pages == 0;
    if (empty < 2) return;
    for (auto i = image_pool.blocks.begin(); i != image_pool.blocks.end(); ++i)
        if (i->get() == &b) {
            context->vk.vkFreeMemory(info.device, b.memory, nullptr);
            image_pool.blocks.erase(i);
            static auto& freed = bootytrap::stats::named("image_pool.blocks_freed");
            freed.fetch_add(1, std::memory_order_relaxed);
            break;
        }
}
}  // namespace vkd

void reserve_layer_range_before_title() {
    using vkd::kEarlyLayerAt;
    using vkd::kEarlyLayerBytes;
    if (rt::os::vm::reserve(reinterpret_cast<void*>(kEarlyLayerAt), kEarlyLayerBytes) ==
        reinterpret_cast<void*>(kEarlyLayerAt)) {
        vkd::g_early_layer.store(true);
    } else {
        BT_WARN("d3d12", "GPU address arena: [0x%llx, 0x%llx) is taken before the title ran; the layer range is found "
                "when the device is made\n", (unsigned long long)kEarlyLayerAt,
                (unsigned long long)(kEarlyLayerAt + kEarlyLayerBytes));
    }
}
}  // namespace rt::d3d12
