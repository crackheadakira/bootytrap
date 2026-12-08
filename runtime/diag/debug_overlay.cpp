#include "diag/debug_overlay.h"

#include "core/overlay_stats.h"
#include "memory/memory_report.h"
#include "core/prof.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <cfloat>
#define PSAPI_VERSION 2
#include <psapi.h>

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
namespace {

struct Rates {
    std::int64_t at_ns = 0;
    std::unordered_map<const char*, std::uint64_t> calls;
};

struct Row {
    const char* method;
    stats::MethodCount count;
    double per_second;
};

}  // namespace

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
    std::array<float, 240> frame_ms{};
    std::size_t frame_slot = 0;
    std::uint64_t frames = 0;

    // Per-frame deltas of the GPU work counters.
    std::uint64_t prev_draws = 0, prev_mesh = 0, prev_indirect = 0, prev_dispatch = 0, prev_indirect_dispatch = 0,
                  prev_lists = 0, prev_calls = 0;
    std::uint64_t frame_draws = 0, frame_mesh = 0, frame_indirect = 0, frame_dispatch = 0,
                  frame_indirect_dispatch = 0, frame_lists = 0, frame_calls = 0;

    // Per-second method rates, refreshed twice a second.
    Rates rates;
    std::vector<Row> rows;
    std::int64_t dstorage_prev_bytes = 0;
    double dstorage_mb_s = 0.0;
    std::uint64_t calls_prev_total = 0;
    double calls_per_second = 0.0;
};

bool DebugOverlay::enabled() {
    static const bool on = sw::get(sw::OVERLAY);
    return on;
}

bool DebugOverlay::shown() {
    static bool hidden = false;
    if (rt::keys::pressed(rt::keys::Hotkey::overlay)) {
        hidden = !hidden;
        BT_INFO("overlay", "%s (%s)\n", hidden ? "hidden" : "shown", rt::keys::name(rt::keys::Hotkey::overlay));
    }
    return !hidden;
}

void DebugOverlay::draw(const OverlayDevice& device, VkCommandBuffer commands, const OverlayFrame& frame) {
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
        }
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
        BT_INFO("overlay", "on (BOOTYTRAP_OVERLAY=0 turns it off)\n");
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
    s.frame_ms[s.frame_slot++ % s.frame_ms.size()] = frame_time;
    ++s.frames;
    auto delta = [](std::uint64_t value, std::uint64_t& prev, std::uint64_t& out) {
        out = value - prev;
        prev = value;
    };
    delta(stats::draws.count.load(), s.prev_draws, s.frame_draws);
    delta(stats::mesh_draws.count.load(), s.prev_mesh, s.frame_mesh);
    delta(stats::indirect_draws.count.load(), s.prev_indirect, s.frame_indirect);
    delta(stats::dispatches.count.load(), s.prev_dispatch, s.frame_dispatch);
    delta(stats::indirect_dispatches.count.load(), s.prev_indirect_dispatch, s.frame_indirect_dispatch);
    delta(stats::execute_lists.count.load(), s.prev_lists, s.frame_lists);

    std::uint64_t total_calls = 0;
    {
        stats::Calls& c = stats::calls();
        std::lock_guard lock(c.mutex);
        total_calls = c.total;
        if (now - s.rates.at_ns >= 500'000'000) {
            const double seconds = s.rates.at_ns ? ms(now - s.rates.at_ns) / 1000.0 : 0.0;
            s.rows.clear();
            for (const auto& [method, count] : c.methods) {
                const auto it = s.rates.calls.find(method);
                const std::uint64_t before = it == s.rates.calls.end() ? count.calls : it->second;
                s.rows.push_back({method, count, seconds > 0 ? double(count.calls - before) / seconds : 0.0});
                s.rates.calls[method] = count.calls;
            }
            std::sort(s.rows.begin(), s.rows.end(), [](const Row& a, const Row& b) {
                return a.per_second != b.per_second ? a.per_second > b.per_second : a.count.calls > b.count.calls;
            });
            const std::int64_t bytes = static_cast<std::int64_t>(stats::dstorage_bytes.count.load());
            if (seconds > 0) {
                s.dstorage_mb_s = double(bytes - s.dstorage_prev_bytes) / (1024.0 * 1024.0) / seconds;
                s.calls_per_second = double(total_calls - s.calls_prev_total) / seconds;
            }
            s.dstorage_prev_bytes = bytes;
            s.calls_prev_total = total_calls;
            s.rates.at_ns = now;
        }
    }
    delta(total_calls, s.prev_calls, s.frame_calls);

    float lo = 1e9f, hi = 0;
    const std::size_t filled = static_cast<std::size_t>(std::min<std::uint64_t>(s.frames, s.frame_ms.size()));
    for (std::size_t i = 0; i < filled; ++i) {
        lo = std::min(lo, s.frame_ms[i]);
        hi = std::max(hi, s.frame_ms[i]);
    }
    // FPS over the newest ~0.5 s of frames, not all 240: a 240-frame mean lagged MangoHud by seconds and one stall
    // dragged it down for 240 frames after
    float recent_ms = 0;
    std::size_t recent = 0;
    while (recent < filled && recent_ms < 500.0f) {
        const std::size_t slot = (s.frame_slot - 1 - recent + s.frame_ms.size()) % s.frame_ms.size();
        recent_ms += s.frame_ms[slot];
        ++recent;
    }
    const float avg = recent ? recent_ms / float(recent) : 0;

    PROCESS_MEMORY_COUNTERS_EX memory{};
    memory.cb = sizeof(memory);
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory), sizeof(memory));

    // ---- Window ------------------------------------------------------------------------------------------------
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(frame.extent.width), float(frame.extent.height));
    // Text at a size proportional to the window: the 1440p size there, half of it at 720p
    io.FontGlobalScale = std::clamp(float(frame.extent.height) / 1440.0f, 0.45f, 2.0f);
    io.DeltaTime = std::max(frame_time / 1000.0f, 1e-4f);
    {  // The mouse, while the title's window (this process's foreground window) has focus. The OS cursor is shown
       // over the window (gameinput's show_cursor_over), so ImGui draws none of its own.
        HWND window = GetForegroundWindow();
        DWORD process = 0;
        if (window) GetWindowThreadProcessId(window, &process);
        POINT cursor{};
        RECT client{};
        if (window && process == GetCurrentProcessId() && GetCursorPos(&cursor) && ScreenToClient(window, &cursor) &&
            GetClientRect(window, &client) && client.right > 0 && client.bottom > 0) {
            io.AddMousePosEvent(float(cursor.x) * float(frame.extent.width) / float(client.right),
                                float(cursor.y) * float(frame.extent.height) / float(client.bottom));
            io.AddMouseButtonEvent(0, rt::keys::down(VK_LBUTTON));
        } else {
            io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
            io.AddMouseButtonEvent(0, false);
        }
        io.MouseDrawCursor = false;
    }
    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.78f);
    // At most 45% of the window's width and its height less the margins: wider content scrolls
    ImGui::SetNextWindowSizeConstraints(ImVec2(0, 0), ImVec2(io.DisplaySize.x * 0.45f, io.DisplaySize.y - 24.0f));
    ImGui::Begin("Bootytrap", nullptr,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                     ImGuiWindowFlags_HorizontalScrollbar);

    const auto since = [&](const stats::Counter& counter) {
        const std::int64_t last = counter.last_ns.load();
        return last ? ms(now - last) / 1000.0 : -1.0;
    };
    const auto stall_text = [&](const char* label, const stats::Counter& counter) {
        const double seconds = since(counter);
        const ImVec4 colour = seconds < 0 ? ImVec4(0.6f, 0.6f, 0.6f, 1) : seconds > 1.0 ? ImVec4(1, 0.35f, 0.3f, 1)
                                                                                         : ImVec4(0.5f, 1, 0.5f, 1);
        if (seconds < 0)
            ImGui::TextColored(colour, "%-18s never", label);
        else
            ImGui::TextColored(colour, "%-18s %8llu   %.2fs ago", label,
                               static_cast<unsigned long long>(counter.count.load()), seconds);
    };

    {  // time since the process started, which is when the title's own boot clock starts too
        FILETIME created{}, exited{}, kernel{}, user{}, now_time{};
        GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
        GetSystemTimeAsFileTime(&now_time);
        const auto ticks = [](const FILETIME& t) { return (std::uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
        const double seconds = double(ticks(now_time) - ticks(created)) / 1e7;
        ImGui::Text("Time %d:%04.1f since launch   frame %llu", int(seconds / 60), seconds - 60.0 * int(seconds / 60),
                    static_cast<unsigned long long>(stats::present_x.count.load()));
    }
    ImGui::Text("FPS %d   frame %.2f ms (min %.2f, max %.2f over %zu frames)", avg > 0 ? int(1000.0f / avg) : 0,
                frame_time, lo, hi, filled);
    char overlay_text[32];
    std::snprintf(overlay_text, sizeof(overlay_text), "%.2f ms", frame_time);
    ImGui::PlotLines("##frames", s.frame_ms.data(), int(s.frame_ms.size()), int(s.frame_slot % s.frame_ms.size()),
                     overlay_text, 0.0f, std::max(33.4f, hi), ImVec2(420, 70));
    ImGui::Text("Swapchain %ux%u  format %d%s  images %u  presented %llu", frame.extent.width, frame.extent.height,
                int(frame.format), frame.hdr ? " (HDR10)" : "", frame.image_count,
                static_cast<unsigned long long>(frame.presented));
    ImGui::Text("Memory: working set %.0f MiB, private %.0f MiB", memory.WorkingSetSize / 1048576.0,
                memory.PrivateUsage / 1048576.0);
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
    if (ImGui::CollapsingHeader("Activity (count, last)", ImGuiTreeNodeFlags_DefaultOpen)) {
        stall_text("PresentX", stats::present_x);
        ImGui::SameLine();
        ImGui::Text("  last 0x%08x", stats::present_x_last_hr.load());
        stall_text("ExecuteCommandLists", stats::execute_lists);
        stall_text("Draws", stats::draws);
        stall_text("Dispatches", stats::dispatches);
        ImGui::Text("this frame: draws %llu (mesh %llu, indirect %llu), dispatches %llu (indirect %llu), lists %llu",
                    static_cast<unsigned long long>(s.frame_draws), static_cast<unsigned long long>(s.frame_mesh),
                    static_cast<unsigned long long>(s.frame_indirect), static_cast<unsigned long long>(s.frame_dispatch),
                    static_cast<unsigned long long>(s.frame_indirect_dispatch),
                    static_cast<unsigned long long>(s.frame_lists));
        ImGui::Text("D3D12 calls %llu total, %.0f/s, %llu this frame", static_cast<unsigned long long>(total_calls),
                    s.calls_per_second, static_cast<unsigned long long>(s.frame_calls));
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
        const double last_wait = since(stats::compile_waits);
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
    if (ImGui::CollapsingHeader("Queues", ImGuiTreeNodeFlags_DefaultOpen)) {
        stall_text("Fence signals", stats::fence_signals);
        ImGui::SameLine();
        ImGui::Text("  value %llu", static_cast<unsigned long long>(stats::fence_last_value.load()));
        // Queue work held on the CPU for a console label or a fence; a label hold that lasts is a write that never
        // came (or one stuck behind a compile pass)
        stats::LabelHolds& h = stats::label_holds();
        std::vector<stats::LabelHold> held;
        {
            std::lock_guard lock(h.mutex);
            held.assign(h.held.begin(), h.held.end());
        }
        std::sort(held.begin(), held.end(),
                  [](const stats::LabelHold& a, const stats::LabelHold& b) { return a.since_ns < b.since_ns; });
        const double oldest = held.empty() ? 0.0 : ms(now - held.front().since_ns) / 1000.0;
        ImGui::TextColored(oldest > 1.0 ? ImVec4(1, 0.4f, 0.3f, 1) : ImVec4(0.85f, 0.85f, 0.85f, 1),
                           "held operations %lld, on a label %zu%s", (long long)h.operations.load(), held.size(),
                           held.empty() ? "" : "  (oldest below)");
        for (std::size_t i = 0; i < held.size() && i < 4; ++i)
            ImGui::Text("  %6.2f s  label 0x%llx >= 0x%llx", ms(now - held[i].since_ns) / 1000.0,
                        (unsigned long long)held[i].address, (unsigned long long)held[i].reference);
        // Batches waiting for their compute pipelines to compile (VulkanQueue::execute holds them instead of compiling
        // on the title's submission thread); what queues behind them on the same queue waits too
        stats::CompileHolds& ch = stats::compile_holds();
        std::vector<stats::CompileHold> compiling;
        {
            std::lock_guard lock(ch.mutex);
            compiling.assign(ch.held.begin(), ch.held.end());
        }
        std::sort(compiling.begin(), compiling.end(),
                  [](const stats::CompileHold& a, const stats::CompileHold& b) { return a.since_ns < b.since_ns; });
        const double oldest_compile = compiling.empty() ? 0.0 : ms(now - compiling.front().since_ns) / 1000.0;
        ImGui::TextColored(oldest_compile > 1.0 ? ImVec4(1, 0.6f, 0.3f, 1) : ImVec4(0.85f, 0.85f, 0.85f, 1),
                           "held on pipeline compiles %zu", compiling.size());
        for (std::size_t i = 0; i < compiling.size() && i < 4; ++i)
            ImGui::Text("  %6.2f s  %u pipeline(s): %s", ms(now - compiling[i].since_ns) / 1000.0,
                        compiling[i].pipelines, compiling[i].names);
    }
    if (ImGui::CollapsingHeader("Streaming", ImGuiTreeNodeFlags_DefaultOpen)) {
        stall_text("DirectStorage", stats::dstorage_requests);
        ImGui::SameLine();
        ImGui::Text("  %.1f MiB/s", s.dstorage_mb_s);
        ImGui::Text("plain %llu   zlib %llu   BCPack %llu   into pages %llu",
                    static_cast<unsigned long long>(stats::ds_plain.count.load()),
                    static_cast<unsigned long long>(stats::ds_zlib.count.load()),
                    static_cast<unsigned long long>(stats::ds_bcpack.count.load()),
                    static_cast<unsigned long long>(stats::ds_pages.count.load()));
        const std::uint64_t unimplemented = stats::ds_unimplemented.count.load(), failed = stats::ds_failed.count.load();
        ImGui::TextColored(unimplemented || failed ? ImVec4(1, 0.5f, 0.35f, 1) : ImVec4(0.5f, 1, 0.5f, 1),
                           "requests not implemented %llu   failed %llu", static_cast<unsigned long long>(unimplemented),
                           static_cast<unsigned long long>(failed));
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
    {
        stats::Files& files = stats::files();
        std::array<stats::FileEvent, 16> recent{};
        std::uint64_t total = 0, reads = 0;
        {
            std::lock_guard lock(files.mutex);
            recent = files.recent;
            total = files.total;
            reads = files.reads;
        }
        char header[96];
        std::snprintf(header, sizeof(header), "Files: %llu DirectStorage requests###files", (unsigned long long)reads);
        if (ImGui::CollapsingHeader(header)) {
            if (!total) ImGui::TextUnformatted("none yet");
            for (std::uint64_t i = 0; i < recent.size() && i < total; ++i) {  // newest first
                const stats::FileEvent& e = recent[(total - 1 - i) % recent.size()];
                if (e.error)
                    ImGui::TextColored(ImVec4(1, 0.45f, 0.35f, 1), "-%7.1fs  open  %s  (error %lu)", ms(now - e.ns) / 1000.0,
                                       e.path, e.error);
                else if (e.read)
                    ImGui::Text("-%7.1fs  read  %s  x%llu", ms(now - e.ns) / 1000.0, e.path, (unsigned long long)e.reads);
                else
                    ImGui::Text("-%7.1fs  open  %s", ms(now - e.ns) / 1000.0, e.path);
            }
        }
    }
    if (const std::vector<errors::Kind> kinds = errors::snapshot();
        ImGui::CollapsingHeader(("Errors: " + std::to_string(kinds.size()) + " kinds###errors").c_str(),
                                ImGuiTreeNodeFlags_DefaultOpen)) {
        // What errors.log holds: every kind of warning, refusal and unforwarded call, the newest kind first. Whole
        // lines in a region of the window's width that scrolls sideways, so a long one does not widen the window.
        if (kinds.empty()) ImGui::TextUnformatted("none");
        const std::size_t shown = std::min<std::size_t>(kinds.size(), 20);
        if (shown) {
            const float height = ImGui::GetTextLineHeightWithSpacing() * float(shown) + ImGui::GetStyle().ScrollbarSize +
                                 ImGui::GetStyle().WindowPadding.y;
            ImGui::BeginChild("errors", ImVec2(0, height), ImGuiChildFlags_None, ImGuiWindowFlags_HorizontalScrollbar);
            for (std::size_t i = kinds.size(); i-- > 0 && kinds.size() - i <= 20;) {
                std::string text = kinds[i].first;
                if (text.rfind("[rt] ", 0) == 0) text.erase(0, 5);
                ImGui::TextColored(ImVec4(1, 0.6f, 0.4f, 1), "%7llu  %6.1fs  %s",
                                   static_cast<unsigned long long>(kinds[i].count), kinds[i].first_s, text.c_str());
            }
            ImGui::EndChild();
        }
        if (kinds.size() > 20) ImGui::TextDisabled("%zu older kinds in errors.log", kinds.size() - 20);
    }
    if (ImGui::CollapsingHeader("Failures", ImGuiTreeNodeFlags_DefaultOpen)) {
        // Methods with failed or unsupported calls, most first, then the latest such calls.
        std::vector<const Row*> bad;
        for (const Row& r : s.rows)
            if (r.count.failed || r.count.unsupported) bad.push_back(&r);
        std::sort(bad.begin(), bad.end(), [](const Row* a, const Row* b) {
            return a->count.failed + a->count.unsupported > b->count.failed + b->count.unsupported;
        });
        if (bad.empty()) ImGui::TextUnformatted("none");
        for (const Row* r : bad)
            ImGui::TextColored(ImVec4(1, 0.5f, 0.35f, 1), "%6llu failed  %6llu unsupported  %s",
                               static_cast<unsigned long long>(r->count.failed),
                               static_cast<unsigned long long>(r->count.unsupported), r->method);
        std::array<stats::Call, 16> latest{};
        std::uint64_t latest_total = 0;
        {
            stats::Calls& c = stats::calls();
            std::lock_guard lock(c.mutex);
            latest = c.failures;
            latest_total = c.failure_total;
        }
        for (std::uint64_t i = 0; i < latest.size() && i < latest_total && i < 8; ++i) {
            const stats::Call& call = latest[(latest_total - 1 - i) % latest.size()];
            ImGui::TextColored(ImVec4(0.9f, 0.6f, 0.5f, 1), "  -%7.2fs  %s  %s", ms(now - call.ns) / 1000.0,
                               call.method ? call.method : "?", call.outcome ? call.outcome : "");
        }
    }
    ImGui::End();
    ImGui::Render();

    // ---- Recording ---------------------------------------------------------------------------------------------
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
