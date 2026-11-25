#include "debug_overlay.h"

#include "overlay_stats.h"
#include "memory_report.h"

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
#include "log.h"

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
    std::unordered_map<VkImage, VkImageView> views;  // views of replaced swapchains are not destroyed (debug tool)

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
    static const bool on = [] {
        const char* value = std::getenv("BOOTYTRAP_OVERLAY");
        return !value || std::strcmp(value, "0") != 0;
    }();
    return on;
}

void DebugOverlay::draw(const OverlayDevice& device, VkCommandBuffer commands, const OverlayFrame& frame) {
    if (!state_) state_ = new State;
    State& s = *state_;
    if (s.failed || !frame.image || frame.extent.width == 0 || frame.extent.height == 0) return;

    if (!s.ready) {
        s.format = frame.format;
        s.create_view = reinterpret_cast<PFN_vkCreateImageView>(device.get_device_proc(device.device, "vkCreateImageView"));
        s.barrier =
            reinterpret_cast<PFN_vkCmdPipelineBarrier>(device.get_device_proc(device.device, "vkCmdPipelineBarrier"));
        s.begin = reinterpret_cast<PFN_vkCmdBeginRendering>(load("vkCmdBeginRendering", const_cast<OverlayDevice*>(&device)));
        s.end = reinterpret_cast<PFN_vkCmdEndRendering>(load("vkCmdEndRendering", const_cast<OverlayDevice*>(&device)));
        if (!s.create_view || !s.barrier || !s.begin || !s.end) {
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
        if (frame.extent.height >= 1440) io.FontGlobalScale = 1.5f;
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

    float avg = 0, lo = 1e9f, hi = 0;
    const std::size_t filled = static_cast<std::size_t>(std::min<std::uint64_t>(s.frames, s.frame_ms.size()));
    for (std::size_t i = 0; i < filled; ++i) {
        avg += s.frame_ms[i];
        lo = std::min(lo, s.frame_ms[i]);
        hi = std::max(hi, s.frame_ms[i]);
    }
    avg = filled ? avg / float(filled) : 0;

    PROCESS_MEMORY_COUNTERS_EX memory{};
    memory.cb = sizeof(memory);
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory), sizeof(memory));

    // ---- Window ------------------------------------------------------------------------------------------------
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(frame.extent.width), float(frame.extent.height));
    io.DeltaTime = std::max(frame_time / 1000.0f, 1e-4f);
    {  // The mouse, while the title's window (this process's foreground window) has focus. The title hides the OS
       // cursor, so ImGui draws its own while the pointer is over the overlay.
        HWND window = GetForegroundWindow();
        DWORD process = 0;
        if (window) GetWindowThreadProcessId(window, &process);
        POINT cursor{};
        RECT client{};
        if (window && process == GetCurrentProcessId() && GetCursorPos(&cursor) && ScreenToClient(window, &cursor) &&
            GetClientRect(window, &client) && client.right > 0 && client.bottom > 0) {
            io.AddMousePosEvent(float(cursor.x) * float(frame.extent.width) / float(client.right),
                                float(cursor.y) * float(frame.extent.height) / float(client.bottom));
            io.AddMouseButtonEvent(0, (GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0);
        } else {
            io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
            io.AddMouseButtonEvent(0, false);
        }
        io.MouseDrawCursor = io.WantCaptureMouse;  // last frame's: over or dragging the overlay
    }
    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.78f);
    ImGui::Begin("Bootytrap", nullptr,
                 ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                     ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);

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
    ImGui::Text("FPS %.1f   frame %.2f ms (min %.2f, max %.2f)", avg > 0 ? 1000.0f / avg : 0.0f, avg, lo, hi);
    char overlay_text[32];
    std::snprintf(overlay_text, sizeof(overlay_text), "%.2f ms", frame_time);
    ImGui::PlotLines("##frames", s.frame_ms.data(), int(s.frame_ms.size()), int(s.frame_slot % s.frame_ms.size()),
                     overlay_text, 0.0f, std::max(33.4f, hi), ImVec2(420, 70));
    ImGui::Text("Swapchain %ux%u  format %d%s  images %u  presented %llu", frame.extent.width, frame.extent.height,
                int(frame.format), frame.hdr ? " (HDR10)" : "", frame.image_count,
                static_cast<unsigned long long>(frame.presented));
    ImGui::Text("Memory: working set %.0f MiB, private %.0f MiB", memory.WorkingSetSize / 1048576.0,
                memory.PrivateUsage / 1048576.0);

    if (ImGui::CollapsingHeader("This frame", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("draws %llu   mesh %llu   indirect %llu", static_cast<unsigned long long>(s.frame_draws),
                    static_cast<unsigned long long>(s.frame_mesh), static_cast<unsigned long long>(s.frame_indirect));
        ImGui::Text("dispatches %llu   indirect %llu", static_cast<unsigned long long>(s.frame_dispatch),
                    static_cast<unsigned long long>(s.frame_indirect_dispatch));
        ImGui::Text("ExecuteCommandLists %llu   D3D12 calls %llu", static_cast<unsigned long long>(s.frame_lists),
                    static_cast<unsigned long long>(s.frame_calls));
    }
    if (ImGui::CollapsingHeader("Activity (count, last)", ImGuiTreeNodeFlags_DefaultOpen)) {
        stall_text("PresentX", stats::present_x);
        ImGui::SameLine();
        ImGui::Text("  last 0x%08x", stats::present_x_last_hr.load());
        stall_text("ExecuteCommandLists", stats::execute_lists);
        stall_text("Fence signals", stats::fence_signals);
        ImGui::SameLine();
        ImGui::Text("  value %llu", static_cast<unsigned long long>(stats::fence_last_value.load()));
        stall_text("Draws", stats::draws);
        stall_text("Dispatches", stats::dispatches);
        stall_text("DirectStorage", stats::dstorage_requests);
        ImGui::SameLine();
        ImGui::Text("  %.1f MiB/s", s.dstorage_mb_s);
        ImGui::Text("D3D12 calls %llu total, %.0f/s", static_cast<unsigned long long>(total_calls), s.calls_per_second);
    }
    if (ImGui::CollapsingHeader("Pipelines", ImGuiTreeNodeFlags_DefaultOpen)) {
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
    }
    if (ImGui::CollapsingHeader("Streaming", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::Text("DirectStorage %.1f MiB/s: plain %llu   zlib %llu   BCPack %llu   into pages %llu", s.dstorage_mb_s,
                    static_cast<unsigned long long>(stats::ds_plain.count.load()),
                    static_cast<unsigned long long>(stats::ds_zlib.count.load()),
                    static_cast<unsigned long long>(stats::ds_bcpack.count.load()),
                    static_cast<unsigned long long>(stats::ds_pages.count.load()));
        const std::uint64_t unimplemented = stats::ds_unimplemented.count.load(), failed = stats::ds_failed.count.load();
        ImGui::TextColored(unimplemented || failed ? ImVec4(1, 0.5f, 0.35f, 1) : ImVec4(0.5f, 1, 0.5f, 1),
                           "requests not implemented %llu   failed %llu", static_cast<unsigned long long>(unimplemented),
                           static_cast<unsigned long long>(failed));
        ImGui::Text("textures from title memory: %lld filled, %lld waiting for their pages",
                    static_cast<long long>(stats::title_textures_ready.load()),
                    static_cast<long long>(stats::title_textures_waiting.load()));
    }
    if (ImGui::CollapsingHeader("Memory", ImGuiTreeNodeFlags_DefaultOpen)) {
        // amdgpu's own counts once a second (sysfs through Z:), the layer's by tag every frame (memory_report.h).
        static ULONGLONG read_at = 0;
        static long long vram = -1, vram_total = -1, gtt = -1;
        const ULONGLONG now = GetTickCount64();
        if (now - read_at >= 1000) {
            read_at = now;
            vram = memory_report::sysfs_mib("mem_info_vram_used");
            vram_total = memory_report::sysfs_mib("mem_info_vram_total");
            gtt = memory_report::sysfs_mib("mem_info_gtt_used");
        }
        if (vram >= 0 && vram_total > 0) {
            const float used = float(vram) / float(vram_total);
            const ImVec4 colour = vram > 11000 || gtt > 1500 ? ImVec4(1, 0.4f, 0.3f, 1)
                                  : vram > 9500 ? ImVec4(1, 0.8f, 0.3f, 1) : ImVec4(0.5f, 1, 0.5f, 1);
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
        for (int t = 0; t < memory_report::kTags; ++t) {
            const std::uint64_t l = memory_report::bytes[t][1].load(), h = memory_report::bytes[t][0].load();
            if (l < (1u << 20) && h < (1u << 20)) continue;
            ImGui::Text("  %-13s %6llu MiB  (%llu)", memory_report::tag_name(memory_report::Tag(t)),
                        (unsigned long long)((l + h) >> 20),
                        (unsigned long long)(memory_report::count[t][1].load() + memory_report::count[t][0].load()));
        }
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
        if (ImGui::CollapsingHeader(header, ImGuiTreeNodeFlags_DefaultOpen)) {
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
