#include "diag/debug_overlay.h"
#include "diag/tracy.h"
#include "diag/perf_overlay.h"
#include "os/window.h"

#include "core/overlay_stats.h"
#include "memory/memory_report.h"
#include "core/prof.h"

#include "os/win32_types.h"

#include <cfloat>

#include "imgui.h"
#include "imgui_impl_vulkan.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "core/log.h"
#include "core/switches.h"
#include "platform/keys.h"
#include "memory/pool_roles.h"
#include "os/clock.h"
#include "os/process.h"

namespace bootytrap {

namespace {

PFN_vkVoidFunction load(const char* name, void* user) {
    const auto* d = static_cast<const OverlayDevice*>(user);
    auto find = [&](const char* n) -> PFN_vkVoidFunction {
        if (PFN_vkVoidFunction f = d->get_device_proc(d->device, n)) return f;
        return d->get_instance_proc(d->instance, n);
    };
    if (PFN_vkVoidFunction f = find(name)) return f;
    // Dynamic rendering is core in Vulkan 1.3, where the KHR names are not exposed without the extension.
    const std::size_t length = std::strlen(name);
    if (length > 3 && std::strcmp(name + length - 3, "KHR") == 0) return find(std::string(name, length - 3).c_str());
    return nullptr;
}

double ms(std::int64_t ns) { return static_cast<double>(ns) / 1e6; }

}  // namespace
}  // namespace bootytrap

// JetBrains Mono Regular, embedded by CMakeLists.txt (generated/overlay_font.cpp)
extern const unsigned char kOverlayFont[];
extern const unsigned int kOverlayFontSize;
constexpr float kOverlayFontPx = 22.0f;  // the overlay font's size at 1440p

namespace bootytrap {

struct DebugOverlay::State {
    bool ready = false;
    bool failed = false;
    VkFormat format = VK_FORMAT_UNDEFINED;
    PFN_vkCreateImageView create_view = nullptr;
    PFN_vkCmdPipelineBarrier barrier = nullptr;
    PFN_vkCmdBeginRendering begin = nullptr;
    PFN_vkCmdEndRendering end = nullptr;
    PFN_vkDestroyImageView destroy_view = nullptr;
    // Views of the current swapchain's images. A new swapchain may reuse an old image's handle, so they go with it.
    std::unordered_map<VkImage, VkImageView> views;
    std::uint64_t swapchain = 0;

    std::int64_t last_ns = 0;

};

bool DebugOverlay::enabled() {
    static const bool on = sw::get(sw::OVERLAY);
    return on;
}

bool DebugOverlay::shown() {
    static bool hidden = true;
    if (rt::keys::pressed(rt::keys::Hotkey::overlay)) {
        hidden = !hidden;
        BT_INFO("overlay", "%s (%s)\n", hidden ? "hidden" : "shown", rt::keys::name(rt::keys::Hotkey::overlay));
    }
    rt::os::window::want_relative_mouse(rt::os::window::kPointerUi, !hidden);  // the overlay's mouse needs the pointer
    return !hidden;
}

void DebugOverlay::draw(const OverlayDevice& device, VkCommandBuffer commands, const OverlayFrame& frame, bool debug,
                        bool perf) {
    if (!state_) state_ = new State;
    State& s = *state_;
    if (s.failed || !frame.image || frame.extent.width == 0 || frame.extent.height == 0) return;

    if (!s.ready) {
        s.format = frame.format;
        s.create_view = reinterpret_cast<PFN_vkCreateImageView>(device.get_device_proc(device.device, "vkCreateImageView"));
        s.destroy_view =
            reinterpret_cast<PFN_vkDestroyImageView>(device.get_device_proc(device.device, "vkDestroyImageView"));
        s.barrier =
            reinterpret_cast<PFN_vkCmdPipelineBarrier>(device.get_device_proc(device.device, "vkCmdPipelineBarrier"));
        s.begin = reinterpret_cast<PFN_vkCmdBeginRendering>(load("vkCmdBeginRendering", const_cast<OverlayDevice*>(&device)));
        s.end = reinterpret_cast<PFN_vkCmdEndRendering>(load("vkCmdEndRendering", const_cast<OverlayDevice*>(&device)));
        if (!s.create_view || !s.destroy_view || !s.barrier || !s.begin || !s.end) {
            BT_INFO("overlay", "Vulkan entry points missing, overlay off\n");
            s.failed = true;
            return;
        }
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        ImGui::StyleColorsDark();
        {
            // Loaded at its 1440p size; each frame scales it to the window's height (FontGlobalScale)
            ImFontConfig config;
            config.FontDataOwnedByAtlas = false;  // static data
            config.OversampleH = config.OversampleV = 2;  // stays crisp scaled down
            if (!io.Fonts->AddFontFromMemoryTTF(const_cast<unsigned char*>(kOverlayFont), int(kOverlayFontSize),
                                                kOverlayFontPx, &config))
                io.Fonts->AddFontDefault();
            perf_overlay::add_fonts(*io.Fonts);
        }
        perf_overlay::set_device(device.instance, device.physical, device.get_instance_proc);
        if (!ImGui_ImplVulkan_LoadFunctions(load, const_cast<OverlayDevice*>(&device))) {
            BT_WARN("overlay", "ImGui could not load its Vulkan functions, overlay off\n");
            s.failed = true;
            return;
        }
        ImGui_ImplVulkan_InitInfo init{};
        init.Instance = device.instance;
        init.PhysicalDevice = device.physical;
        init.Device = device.device;
        init.QueueFamily = device.queue_family;
        init.Queue = device.queue;
        init.DescriptorPoolSize = 16;
        init.MinImageCount = 2;
        init.ImageCount = std::max<std::uint32_t>(2, frame.image_count);
        init.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        init.UseDynamicRendering = true;
        init.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
        init.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
        init.PipelineRenderingCreateInfo.pColorAttachmentFormats = &s.format;
        if (!ImGui_ImplVulkan_Init(&init)) {
            BT_WARN("overlay", "ImGui_ImplVulkan_Init failed, overlay off\n");
            s.failed = true;
            return;
        }
        {
            // The font upload submits on the presenter's queue and waits for it.
            std::lock_guard lock(*device.submit_mutex);
            ImGui_ImplVulkan_CreateFontsTexture();
        }
        s.last_ns = stats::now_ns();
        s.ready = true;
        BT_INFO("overlay", "on: performance overlay (F2), debug window (F1, hidden at boot)\n");
    }
    if (frame.format != s.format) return;  // the pipeline was made for the first swapchain's format

    if (frame.swapchain != s.swapchain) {  // the presenter waited for the old swapchain's work before replacing it
        for (const auto& [image, old] : s.views) s.destroy_view(device.device, old, nullptr);
        s.views.clear();
        s.swapchain = frame.swapchain;
    }
    VkImageView& view = s.views[frame.image];
    if (!view) {
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = frame.image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = frame.format;
        info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (s.create_view(device.device, &info, nullptr, &view) != VK_SUCCESS) {
            view = VK_NULL_HANDLE;
            return;
        }
    }

    // ---- Numbers -----------------------------------------------------------------------------------------------
    const std::int64_t now = stats::now_ns();
    const float frame_time = static_cast<float>(ms(now - s.last_ns));
    s.last_ns = now;

    const rt::os::MemoryUse memory = rt::os::memory_use();

    // ---- Window ------------------------------------------------------------------------------------------------
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(frame.extent.width), float(frame.extent.height));
    // Text at a size proportional to the window: the 1440p size there, half of it at 720p
    io.FontGlobalScale = std::clamp(float(frame.extent.height) / 1440.0f, 0.45f, 2.0f);
    io.DeltaTime = std::max(frame_time / 1000.0f, 1e-4f);
    if (debug) {  // The mouse, while the game window has focus and the pointer is over it. The overlay keeps the pointer free
       // while it is shown (shown()), and the system cursor is drawn over the window, so ImGui draws none of its own.
        int x = 0, y = 0;
        std::uint32_t width = 0, height = 0;
        if (rt::os::window::has_focus() && rt::os::window::pointer(x, y) && rt::os::window::client_size(width, height) &&
            width > 0 && height > 0) {
            io.AddMousePosEvent(float(x) * float(frame.extent.width) / float(width),
                                float(y) * float(frame.extent.height) / float(height));
            io.AddMouseButtonEvent(0, rt::keys::down(VK_LBUTTON));
        } else {
            io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
            io.AddMouseButtonEvent(0, false);
        }
        io.MouseDrawCursor = false;
    }
    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();
    if (perf) perf_overlay::draw(frame);
    if (debug) draw_debug_window(frame, now, memory);
    if (frame.banner) {
        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x * 0.5f, io.DisplaySize.y * 0.06f), ImGuiCond_Always,
                                ImVec2(0.5f, 0.0f));
        ImGui::SetNextWindowBgAlpha(0.85f);
        ImGui::Begin("##compiling", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs);
        ImGui::TextUnformatted(frame.banner);
        ImGui::End();
    }
    ImGui::Render();

    // ---- Recording ---------------------------------------------------------------------------------------------
    record(s, commands, frame, view);
}

void DebugOverlay::poll_mark(std::uint64_t frame) {
    if (!rt::keys::pressed(rt::keys::Hotkey::mark)) return;
    static std::uint32_t marks = 0;
    ++marks;
    const double seconds = rt::os::seconds_since_start();
    tracy_cpu::message("MARK %u (F6) at frame %llu, %.3f s", marks, static_cast<unsigned long long>(frame), seconds);
    BT_INFO("mark", "MARK %u (F6) at frame %llu, %.3f s since launch\n", marks,
            static_cast<unsigned long long>(frame), seconds);
}

// The debug window: time since launch, the swapchain, memory, the layer's CPU sections, pipelines, compiles
void DebugOverlay::draw_debug_window(const OverlayFrame& frame, std::int64_t now, const rt::os::MemoryUse& memory) {
    ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.78f);
    // At most 45% of the window's width and its height less the margins: wider content scrolls
    ImGui::SetNextWindowSizeConstraints(ImVec2(0, 0), ImVec2(io.DisplaySize.x * 0.45f, io.DisplaySize.y - 24.0f));
    ImGui::Begin("Bootytrap", nullptr,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_HorizontalScrollbar);

    {  // time since the process started, which is when the title's own boot clock starts too
        const double seconds = rt::os::seconds_since_start();
        ImGui::Text("Time %d:%04.1f since launch   frame %llu", int(seconds / 60), seconds - 60.0 * int(seconds / 60),
                    static_cast<unsigned long long>(stats::present_x.count.load()));
    }
    ImGui::Text("Swapchain %ux%u  format %d%s  images %u  presented %llu", frame.extent.width, frame.extent.height,
                int(frame.format), frame.hdr ? " (HDR10)" : "", frame.image_count,
                static_cast<unsigned long long>(frame.presented));
    ImGui::Text("Memory: working set %.0f MiB, private %.0f MiB", double(memory.resident) / 1048576.0,
                double(memory.private_bytes) / 1048576.0);
    if (bootytrap::pool_roles::mode() == bootytrap::pool_roles::Mode::roles) {
        auto& flag = bootytrap::pool_roles::both_vram_flag();
        bool vram = flag.load(std::memory_order_relaxed);
        if (ImGui::Checkbox("Streamed CPU+GPU pool pages in VRAM (pages placed from now on)", &vram)) {
            flag.store(vram, std::memory_order_relaxed);
            BT_INFO("pool slabs", "CPU+GPU pool pages now go to %s (overlay)\n", vram ? "VRAM" : "GTT");
        }
        std::uint64_t backed_vram = 0, backed_gtt = 0;
        rt::xmem::pool_backed_pages(backed_vram, backed_gtt);
        ImGui::Text("Pool backed: %llu MiB VRAM, %llu MiB GTT", (unsigned long long)(backed_vram >> 4),
                    (unsigned long long)(backed_gtt >> 4));
    }

    if (ImGui::CollapsingHeader("Where the CPU goes (ms per second)", ImGuiTreeNodeFlags_DefaultOpen)) {
        // The layer's coarse sections (prof.h), over the last second: on all threads, so a total can pass 1000
        struct Rate {
            const char* name;
            double ms_per_s;
            double max_ms;
        };
        static std::unordered_map<const void*, std::int64_t> last_ns;
        static std::vector<Rate> rates;
        static std::int64_t taken_at = 0;
        if (now - taken_at >= 1'000'000'000) {
            const double seconds = taken_at ? double(now - taken_at) / 1e9 : 0.0;
            rates.clear();
            prof::SectionList& list = prof::sections();
            std::lock_guard lock(list.mutex);
            for (const prof::Section& section : list.list) {
                const std::int64_t total = section.ns.load();
                std::int64_t& before = last_ns[&section];
                if (seconds > 0 && total > before)
                    rates.push_back({section.name, double(total - before) / 1e6 / seconds,
                                     double(section.max_ns.load()) / 1e6});
                before = total;
            }
            std::sort(rates.begin(), rates.end(), [](const Rate& a, const Rate& b) { return a.ms_per_s > b.ms_per_s; });
            taken_at = now;
        }
        if (rates.empty()) ImGui::TextUnformatted("nothing timed in the last second");
        for (std::size_t i = 0; i < rates.size() && i < 7; ++i)
            ImGui::TextColored(rates[i].ms_per_s > 100 ? ImVec4(1, 0.6f, 0.3f, 1) : ImVec4(0.85f, 0.85f, 0.85f, 1),
                               "%7.1f  %s  (longest %.0f ms)", rates[i].ms_per_s, rates[i].name, rates[i].max_ms);
    }
    if (ImGui::CollapsingHeader("Pipelines & compiles", ImGuiTreeNodeFlags_DefaultOpen)) {
        // Compute pipelines compile when a dispatch first needs them and go after minutes unused; the compiled count
        // is the last sweep's (every 30 s).
        ImGui::Text("pipeline objects %lld   compute: %lld described, %lld compiled, %llu evicted",
                    static_cast<long long>(stats::pipelines_alive.load()),
                    static_cast<long long>(stats::compute_described.load()),
                    static_cast<long long>(stats::compute_compiled.load()),
                    static_cast<unsigned long long>(stats::compute_evictions.count.load()));
        const double waited = double(stats::compile_wait_ns.load()) / 1e9;
        const std::int64_t wait_at = stats::compile_waits.last_ns.load();
        const double last_wait = wait_at ? ms(now - wait_at) / 1000.0 : -1.0;
        const ImVec4 colour = last_wait >= 0 && last_wait < 2.0 ? ImVec4(1, 0.6f, 0.3f, 1) : ImVec4(0.85f, 0.85f, 0.85f, 1);
        ImGui::TextColored(colour, "compile waits %llu, %.1f s in all%s",
                           static_cast<unsigned long long>(stats::compile_waits.count.load()), waited,
                           last_wait >= 0 && last_wait < 2.0 ? "   (waiting now)" : "");
        // A submission compiles the pipelines it needs before it takes its queue lock; while it does, nothing it
        // carries reaches the GPU (h34: a 30 s pass held a label write and ended the run)
        stats::Compiles& c = stats::compiles();
        std::vector<stats::CompileEvent> running, slow;
        std::uint64_t pass_count = 0, pass_running = 0;
        double pass_ms = 0;
        std::int64_t pass_at = 0, pass_start = 0;
        {
            std::lock_guard lock(c.mutex);
            running.assign(c.running.begin(), c.running.end());
            for (std::uint64_t i = 0; i < c.slow.size() && i < c.slow_total; ++i)
                slow.push_back(c.slow[(c.slow_total - 1 - i) % c.slow.size()]);
            pass_count = c.pass_count;
            pass_running = c.pass_running;
            pass_ms = c.pass_ms;
            pass_at = c.pass_at_ns;
            pass_start = c.pass_start_ns;
        }
        {
            stats::CompileHolds& ch = stats::compile_holds();
            std::size_t waiting = 0;
            {
                std::lock_guard lock(ch.mutex);
                waiting = ch.held.size();
            }
            ImGui::TextColored(waiting ? ImVec4(1, 0.6f, 0.3f, 1) : ImVec4(0.85f, 0.85f, 0.85f, 1),
                               "batches held for compiles: %zu (Queues)   queued %lld, %lld of them for held batches",
                               waiting, (long long)stats::compile_queued.load(),
                               (long long)stats::compile_queued_urgent.load());
        }
        if (pass_running)
            ImGui::TextColored(ImVec4(1, 0.5f, 0.3f, 1), "a submission is compiling %llu pipelines, %.1f s so far",
                               (unsigned long long)pass_running, ms(now - pass_start) / 1000.0);
        else if (pass_at)
            ImGui::Text("last pass before a submission: %llu pipelines in %.0f ms, %.1f s ago",
                        (unsigned long long)pass_count, pass_ms, ms(now - pass_at) / 1000.0);
        std::sort(running.begin(), running.end(),
                  [](const stats::CompileEvent& a, const stats::CompileEvent& b) { return a.start_ns < b.start_ns; });
        ImGui::Text("running now: %zu", running.size());
        for (std::size_t i = 0; i < running.size() && i < 4; ++i) {
            const double age = ms(now - running[i].start_ns) / 1000.0;
            ImGui::TextColored(age > 2.0 ? ImVec4(1, 0.6f, 0.3f, 1) : ImVec4(0.85f, 0.85f, 0.85f, 1), "  %5.1f s  %s",
                               age, running[i].name);
        }
        if (!slow.empty()) ImGui::TextUnformatted("slow lately (0.5 s or more):");
        for (std::size_t i = 0; i < slow.size() && i < 5; ++i)
            ImGui::Text("  %5.1f s  %s  (%.0f s ago)", slow[i].ms / 1000.0, slow[i].name,
                        ms(now - slow[i].start_ns) / 1000.0 - slow[i].ms / 1000.0);
    }
    if (ImGui::CollapsingHeader("Memory", ImGuiTreeNodeFlags_DefaultOpen)) {
        // amdgpu's own counts once a second (sysfs through Z:), the layer's by tag every frame (memory_report.h).
        static ULONGLONG read_at = 0;
        static long long vram = -1, vram_total = -1, gtt = -1;
        const ULONGLONG tick = rt::os::tick_ms();
        if (tick - read_at >= 1000) {
            read_at = tick;
            vram = memory_report::sysfs_mib("mem_info_vram_used");
            vram_total = memory_report::sysfs_mib("mem_info_vram_total");
            gtt = memory_report::sysfs_mib("mem_info_gtt_used");
        }
        if (vram >= 0 && vram_total > 0) {
            const float used = float(vram) / float(vram_total);
            // run-game.sh's guard ends a run past VRAM 11,500 / GTT 6,000 MiB; the coherent slab heaps alone keep
            // GTT near 2.5 GB
            const ImVec4 colour = vram > 11000 || gtt > 5500 ? ImVec4(1, 0.4f, 0.3f, 1)
                                  : vram > 9500 || gtt > 4500 ? ImVec4(1, 0.8f, 0.3f, 1) : ImVec4(0.5f, 1, 0.5f, 1);
            ImGui::TextColored(colour, "VRAM %lld / %lld MiB   GTT %lld MiB", vram, vram_total, gtt);
            char label[32];
            std::snprintf(label, sizeof(label), "%.0f%%", used * 100.0f);
            ImGui::ProgressBar(used, ImVec2(-1, 0), label);
        } else {
            ImGui::TextDisabled("VRAM: amdgpu's counts not readable");
        }
        std::uint64_t local = 0, host = 0;
        for (int t = 0; t < memory_report::kTags; ++t) {
            local += memory_report::bytes[t][1].load();
            host += memory_report::bytes[t][0].load();
        }
        ImGui::Text("layer: %llu MiB VRAM, %llu MiB host", (unsigned long long)(local >> 20),
                    (unsigned long long)(host >> 20));
        // The title memory slabs are allocated outside the layer's count; the rest of amdgpu's VRAM is the desktop,
        // other programs and the driver's own
        const std::uint64_t slab_vram = stats::slab_vram_bytes.load() >> 20, slab_gtt = stats::slab_gtt_bytes.load() >> 20;
        ImGui::Text("title memory slabs: %llu MiB VRAM, %llu MiB GTT", (unsigned long long)slab_vram,
                    (unsigned long long)slab_gtt);
        if (vram >= 0) {
            const long long other = vram - (long long)(local >> 20) - (long long)slab_vram;
            ImGui::TextDisabled("other VRAM (desktop, other programs, driver): %lld MiB", other);
        }
        for (int t = 0; t < memory_report::kTags; ++t) {
            const std::uint64_t l = memory_report::bytes[t][1].load(), h = memory_report::bytes[t][0].load();
            if (l < (1u << 20) && h < (1u << 20)) continue;
            ImGui::Text("  %-13s %6llu MiB  (%llu)", memory_report::tag_name(memory_report::Tag(t)),
                        (unsigned long long)((l + h) >> 20),
                        (unsigned long long)(memory_report::count[t][1].load() + memory_report::count[t][0].load()));
        }
        if (ImGui::TreeNode("Textures")) {
            ImGui::Text("from title memory: %lld filled, %lld waiting for their pages",
                        static_cast<long long>(stats::title_textures_ready.load()),
                        static_cast<long long>(stats::title_textures_waiting.load()));
            // The texture breakdown report's lines (every 5 s): title textures by origin/tiling/kind, the sparse
            // tile pool, texture memory by how it was made, why textures were not made sparse
            stats::TextBlock& block = stats::texture_summary();
            std::string text;
            std::int64_t at = 0;
            {
                std::lock_guard lock(block.mutex);
                text = block.text;
                at = block.at_ns;
            }
            if (text.empty()) {
                ImGui::TextUnformatted("no report yet");
            } else {
                ImGui::TextDisabled("as of %.0f s ago", ms(now - at) / 1000.0);
                ImGui::TextUnformatted(text.c_str());
            }
            ImGui::TreePop();
        }
    }
    ImGui::End();
}

void DebugOverlay::record(State& s, VkCommandBuffer commands, const OverlayFrame& frame, VkImageView view) {
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageMemoryBarrier to_target{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_target.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_target.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    to_target.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_target.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    to_target.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_target.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_target.image = frame.image;
    to_target.subresourceRange = range;
    s.barrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr,
              0, nullptr, 1, &to_target);

    VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    attachment.imageView = view;
    attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea = {{0, 0}, frame.extent};
    rendering.layerCount = 1;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &attachment;
    s.begin(commands, &rendering);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), commands);
    s.end(commands);

    VkImageMemoryBarrier back = to_target;
    back.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    back.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    back.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    back.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    s.barrier(commands, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
              nullptr, 1, &back);
}

}  // namespace bootytrap
