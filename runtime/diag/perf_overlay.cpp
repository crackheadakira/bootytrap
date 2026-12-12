#include "diag/perf_overlay.h"
#include "diag/debug_overlay.h"

#include "core/log.h"
#include "core/overlay_stats.h"
#include "core/settings_file.h"
#include "core/switches.h"
#include "core/title_settings.h"
#include "diag/gpu_idle.h"
#include "diag/gpu_kinds.h"
#include "memory/memory_report.h"
#include "os/process.h"
#include "os/window.h"
#include "platform/keys.h"

#include "imgui.h"
#include <cfloat>
#include <cmath>

#if !defined(_WIN32)
#include <dirent.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "os/thread.h"

#if __has_include("build_commit.h")
#include "build_commit.h"
#include "diag/pso_feedback.h"
#else
#define BOOTYTRAP_BUILD_COMMIT "unknown"
#endif

// The overlay fonts, embedded by CMakeLists.txt
extern const unsigned char kOverlayFont[];
extern const unsigned int kOverlayFontSize;
extern const unsigned char kOverlayFontBold[];
extern const unsigned int kOverlayFontBoldSize;

namespace rt::d3d12::vkd {
std::filesystem::path configured_shader_directory();  // d3d12/vk/shaders.cpp
}

namespace bootytrap::perf_overlay {
namespace {

// ---- Look (the agreed design: compact column, work cool / idle warm) ------------------------------------------------
constexpr ImU32 rgb(std::uint32_t hex, float alpha = 1.0f) {
    return IM_COL32((hex >> 16) & 0xff, (hex >> 8) & 0xff, hex & 0xff, int(alpha * 255.0f + 0.5f));
}
constexpr std::uint32_t kText = 0xe8eaed, kDim = 0x8b929c, kFaint = 0x5a616b;
constexpr std::uint32_t kOk = 0x4dff9a, kWarn = 0xffb02e, kBad = 0xff4d5e;
constexpr std::uint32_t kLine = 0x4dff9a, kCap = 0xf4f6f8, kColumn = 0x4a5a70;
constexpr std::uint32_t kGameCpu = 0x7cc4ff, kSubmit = 0xffcf70, kJobs = 0x9bd8ff;
// GPU work by kind (gpu_kinds.h order: compute, ray tracing, raster, copies and barriers), then idle
constexpr std::uint32_t kKindColour[gpu_kinds::kCount] = {0x3d7bf2, 0x5f9cff, 0x2bb8c9, 0x5a7391};
// GPU idle by cause (gpu_idle.h order: remap binds, our submission, the game, other waits)
constexpr std::uint32_t kIdleColour[gpu_idle::kCount] = {0xff7a2e, 0xffb347, 0xff5466, 0xd99a6c};
constexpr int kSegments = gpu_kinds::kCount + gpu_idle::kCount;

// Sizes at 1440p and 100% (the design's px); everything scales by the window height and PERF_OVERLAY_SCALE
constexpr float kWidth = 300, kPad = 12, kBody = 11.5f, kSmall = 10.0f, kBig = 38.0f, kGraph = 84;
// 100% is the design's px times this at 1440p (the design's 300 px read small in the game, test85)
constexpr float kBase = 1.45f;
ImFont* g_body = nullptr;
ImFont* g_bold = nullptr;

constexpr std::size_t kHistory = 1024;  // frame times for the 1% low
constexpr std::size_t kGraphFrames = 72;
constexpr float kGraphCeilingMs = 120.0f;

// ---- Sampled from /proc and sysfs on a thread of its own (twice a second; GPU busy every 50 ms) ---------------------
struct Sample {
    double cpu_cores = 0;           // the process, in cores busy
    double main_cores = 0;          // the thread that presents (the title's main thread)
    double job_cores = 0;           // the busiest other title thread, not the submitting one
    unsigned job_tid = 0;           // which one (the log line names it)
    double own_cores = 0;           // the busiest thread that is not the title's (ours, the driver's, SDL's)
    std::string own_name;
    double gpu_busy = -1;           // percent, averaged
    double gpu_ghz = -1, gpu_temp = -1, gpu_watts = -1;
    double vram_used = -1, vram_total = -1;  // GiB
    double ram_used = -1, ram_total = -1;    // GiB
};

std::mutex g_sample_mutex;
Sample g_sample;
std::string g_cpu_name, g_gpu_name, g_driver, g_footer;

#if !defined(_WIN32)
std::string read_text(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

double read_number(const std::string& path) {
    const std::string t = read_text(path);
    if (t.empty()) return -1;
    return std::strtod(t.c_str(), nullptr);
}

// The amdgpu card's device folder and its hwmon folder
struct Card {
    std::string device, hwmon;
};
Card find_card() {
    Card c;
    for (int i = 0; i < 4 && c.device.empty(); ++i) {
        const std::string d = "/sys/class/drm/card" + std::to_string(i) + "/device";
        if (std::filesystem::exists(d + "/gpu_busy_percent")) c.device = d;
    }
    if (c.device.empty()) return c;
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(c.device + "/hwmon", ec))
        if (std::filesystem::exists(e.path() / "temp1_input")) c.hwmon = e.path().string();
    return c;
}

// utime + stime of a /proc stat line, in clock ticks, and the name in its parentheses
bool thread_stat(const std::string& path, unsigned long long& ticks, std::string& name) {
    const std::string t = read_text(path);
    const std::size_t open = t.find('('), close = t.rfind(')');
    if (open == std::string::npos || close == std::string::npos) return false;
    name = t.substr(open + 1, close - open - 1);
    // fields after the name: state is field 3; utime and stime are fields 14 and 15
    unsigned long long utime = 0, stime = 0;
    const char* p = t.c_str() + close + 2;
    for (int field = 3; field < 14 && *p; ++field) {
        while (*p && *p != ' ') ++p;
        while (*p == ' ') ++p;
    }
    if (std::sscanf(p, "%llu %llu", &utime, &stime) != 2) return false;
    ticks = utime + stime;
    return true;
}

void sampler() {
    const Card card = find_card();
    const double hz = double(sysconf(_SC_CLK_TCK));
    const double mem_total = [] {
        const std::string t = read_text("/proc/meminfo");
        unsigned long long kb = 0;
        if (const std::size_t at = t.find("MemTotal:"); at != std::string::npos) std::sscanf(t.c_str() + at, "MemTotal: %llu", &kb);
        return double(kb) / (1024.0 * 1024.0);
    }();
    const long page = sysconf(_SC_PAGESIZE);
    std::map<unsigned, unsigned long long> last_ticks;
    unsigned long long last_process = 0;
    auto last_at = std::chrono::steady_clock::now();
    double busy_sum = 0;
    int busy_n = 0;
    for (int tick = 0;; ++tick) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (!card.device.empty()) {
            const double b = read_number(card.device + "/gpu_busy_percent");
            if (b >= 0) busy_sum += b, ++busy_n;
        }
        if (tick % 10) continue;
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(now - last_at).count();
        last_at = now;
        Sample s;
        s.gpu_busy = busy_n ? busy_sum / busy_n : -1;
        busy_sum = 0, busy_n = 0;
        // the process and its threads
        unsigned long long process = 0;
        std::string name;
        if (thread_stat("/proc/self/stat", process, name) && last_process && seconds > 0)
            s.cpu_cores = double(process - last_process) / hz / seconds;
        last_process = process;
        const unsigned main = stats::present_x_thread.load(std::memory_order_relaxed);
        const unsigned submit = stats::submit_thread.load(std::memory_order_relaxed);
        std::map<unsigned, unsigned long long> ticks;
        if (DIR* dir = opendir("/proc/self/task")) {
            while (const dirent* e = readdir(dir)) {
                const unsigned tid = unsigned(std::strtoul(e->d_name, nullptr, 10));
                if (!tid) continue;
                unsigned long long t = 0;
                if (!thread_stat("/proc/self/task/" + std::string(e->d_name) + "/stat", t, name)) continue;
                ticks[tid] = t;
                const auto before = last_ticks.find(tid);
                if (before == last_ticks.end() || seconds <= 0) continue;
                const double cores = double(t - before->second) / hz / seconds;
                if (tid == main) s.main_cores = cores;
                // the title's threads are all named after its main thread; ours have names of their own
                else if (tid != submit && name.rfind("title", 0) == 0) {
                    if (cores > s.job_cores) s.job_cores = cores, s.job_tid = tid;
                } else if (tid != submit && cores > s.own_cores) {
                    s.own_cores = cores, s.own_name = name;
                }
            }
            closedir(dir);
        }
        last_ticks.swap(ticks);
        // memory
        if (!card.device.empty()) {
            const double used = read_number(card.device + "/mem_info_vram_used");
            const double total = read_number(card.device + "/mem_info_vram_total");
            if (used >= 0 && total > 0) s.vram_used = used / 1073741824.0, s.vram_total = total / 1073741824.0;
        }
        {
            unsigned long long size = 0, resident = 0;
            if (std::sscanf(read_text("/proc/self/statm").c_str(), "%llu %llu", &size, &resident) == 2)
                s.ram_used = double(resident) * double(page) / 1073741824.0;
            s.ram_total = mem_total;
        }
        // the GPU's clock, temperature and power
        if (!card.hwmon.empty()) {
            if (const double f = read_number(card.hwmon + "/freq1_input"); f > 0) s.gpu_ghz = f / 1e9;
            if (const double t = read_number(card.hwmon + "/temp1_input"); t > 0) s.gpu_temp = t / 1000.0;
            double p = read_number(card.hwmon + "/power1_average");
            if (p <= 0) p = read_number(card.hwmon + "/power1_input");
            if (p > 0) s.gpu_watts = p / 1e6;
        }
        std::lock_guard lock(g_sample_mutex);
        g_sample = s;
    }
}

// "AMD Ryzen 5 5600X 6-Core Processor" -> "R5 5600X"; "Intel(R) Core(TM) i7-12700K" -> "i7-12700K"
std::string short_cpu(std::string n) {
    for (const char* cut : {"(R)", "(TM)", "(tm)", " Processor", " CPU"}) {
        for (std::size_t at; (at = n.find(cut)) != std::string::npos;) n.erase(at, std::strlen(cut));
    }
    if (const std::size_t at = n.find("-Core"); at != std::string::npos) {
        std::size_t start = n.rfind(' ', at);
        n.erase(start == std::string::npos ? 0 : start, n.find(' ', at) == std::string::npos ? std::string::npos
                                                                                               : n.find(' ', at) - start);
    }
    if (const std::size_t at = n.find(" @"); at != std::string::npos) n.erase(at);
    if (n.rfind("AMD Ryzen ", 0) == 0 && n.size() > 11) n = "R" + n.substr(10, 1) + n.substr(11);
    if (n.rfind("Intel Core ", 0) == 0) n = n.substr(11);
    while (!n.empty() && n.back() == ' ') n.pop_back();
    return n;
}
#endif

// "AMD Radeon RX 6750 XT (RADV NAVI22)" -> "RX 6750 XT"
std::string short_gpu(std::string n) {
    if (const std::size_t at = n.find(" ("); at != std::string::npos) n.erase(at);
    for (const char* prefix : {"AMD Radeon ", "NVIDIA GeForce ", "Intel(R) "})
        if (n.rfind(prefix, 0) == 0) n = n.substr(std::strlen(prefix));
    return n;
}

// The run's name (run-game.sh's log file, else the capture folder), the runtime's commit and the shaders' (the
// launcher's translator_commit.txt beside them, when it wrote one)
std::string footer_line() {
    std::string run;
    if (const std::string log = sw::get(sw::LOG_FILE); !log.empty())
        run = std::filesystem::path(log).stem().string();
    else if (const std::string cap = sw::get(sw::CAPTURE_DIR); !cap.empty())
        run = std::filesystem::path(cap).filename().string();
    std::string shaders = "-";
    if (const std::filesystem::path dir = rt::d3d12::vkd::configured_shader_directory(); !dir.empty()) {
        for (const auto& p : {dir / "translator_commit.txt", dir.parent_path() / "translator_commit.txt"}) {
            std::ifstream f(p);
            std::string line;
            if (f && std::getline(f, line) && !line.empty()) {
                shaders = line;
                break;
            }
        }
    }
    std::string out = run.empty() ? "" : run + " \xC2\xB7 ";
    return out + BOOTYTRAP_BUILD_COMMIT + " \xC2\xB7 " + shaders;
}

// ---- Per present -----------------------------------------------------------------------------------------------------
struct State {
    std::array<float, kHistory> frames{};
    std::size_t slot = 0, filled = 0;
    std::int64_t last_ns = 0;
    // the numbers, refreshed twice a second so they can be read
    std::int64_t numbers_at = 0;
    std::uint64_t frames_at_numbers = 0, frame_count = 0;
    std::int64_t submit_at = 0;
    std::uint64_t draws_at = 0, lists_at = 0;
    std::int64_t remaps_at = 0;
    float avg_ms = 0, low_ms = 0;
    double submit_ms = 0, draws = 0, submits = 0, remaps_s = 0;
    Sample sample;
    // each frame's column: GPU work by kind, then idle (ms, adding up to the frame)
    std::array<std::array<float, kSegments>, kHistory> segments{};
    std::int64_t kind_last[gpu_kinds::kCount]{};
    double share[gpu_kinds::kCount]{0.45, 0.2, 0.25, 0.1};  // the latest shares of GPU work, kept when none finished
    std::int64_t idle_last[gpu_idle::kCount]{};
    double idle_share[gpu_idle::kCount]{0, 0, 0, 1};  // the latest shares of idle time by cause
    double rows[kSegments]{};  // the columns' average over the half second (the GPU rows)
    std::int64_t log_at = 0, log_submit_from = 0;  // the 10 s log line's window
    std::uint64_t log_frames_from = 0;
};
State g;

float frame_cap_ms() {
    std::uint32_t fps = rt::title_settings::frame_rate_limit();
    if (!fps) {  // Auto: the display's refresh divided by the VSync setting, 30 with VSync off
        const std::uint32_t vsync = rt::title_settings::vsync();
        std::uint32_t refresh = 60;
        std::vector<rt::os::window::Display> displays;
        if (rt::os::window::displays(displays)) {
            const std::uint32_t id = rt::os::window::title_display();
            for (const auto& d : displays)
                if ((id && d.id == id) || (!id && d.primary)) refresh = d.refresh_hz ? d.refresh_hz : refresh;
        }
        fps = vsync == 0 ? 30 : vsync == 2 ? refresh / 2 : refresh;
    }
    return fps ? 1000.0f / float(fps) : 33.333f;
}

ImU32 severity(float ms, float cap) { return rgb(ms <= cap ? kOk : ms <= 2 * cap ? kWarn : kBad); }

// Whole pixels: text at a fractional position is resampled and reads soft
void text(ImDrawList* d, ImFont* font, float size, ImVec2 at, ImU32 colour, const char* s) {
    d->AddText(font, size, ImVec2(std::round(at.x), std::round(at.y)), colour, s);
}
float text_width(ImFont* font, float size, const char* s) {
    return font->CalcTextSizeA(size, FLT_MAX, 0.0f, s).x;
}
void right(ImDrawList* d, ImFont* font, float size, float x_right, float y, ImU32 colour, const char* s) {
    text(d, font, size, ImVec2(x_right - text_width(font, size, s), y), colour, s);
}

}  // namespace

// The /proc and sysfs sampler and the CPU's name, once: from the first update or the overlay's first draw
void start_sampler() {
#if !defined(_WIN32)
    static std::once_flag started;
    std::call_once(started, [] {
        const std::string info = read_text("/proc/cpuinfo");
        if (const std::size_t at = info.find("model name"); at != std::string::npos) {
            const std::size_t colon = info.find(':', at), end = info.find('\n', at);
            if (colon != std::string::npos) g_cpu_name = short_cpu(info.substr(colon + 2, end - colon - 2));
        }
        std::thread(rt::os::named("bt-perf", sampler)).detach();
    });
#endif
}

bool stats_on() {
    static const bool on = sw::get(sw::PERF_STATS);
    return on;
}

bool enabled() {
    static const bool on = sw::get(sw::PERF_OVERLAY);
    return on;
}

// Full, compact (the frame rate, 1% low and CPU and GPU busy) or hidden; F2 steps through them in that order
enum class Mode { full, compact, hidden };
std::atomic<Mode> g_mode{Mode::full};
std::atomic<int> g_position{2}, g_scale{100}, g_opacity{92};

// settings.toml's [overlay] (what the Settings screen saved), else the switches
void load_settings() {
    static std::once_flag once;
    std::call_once(once, [] {
        const auto number = [](const char* key, std::uint64_t fallback) {
            if (const auto v = bootytrap::settings_file::value(key)) return int(std::strtol(v->c_str(), nullptr, 10));
            return int(fallback);
        };
        std::string mode = sw::get(sw::PERF_OVERLAY_MODE);
        if (const auto v = bootytrap::settings_file::value("overlay.mode")) {
            mode = *v;
            mode.erase(std::remove(mode.begin(), mode.end(), '"'), mode.end());
        }
        g_mode = mode == "off" ? Mode::hidden : mode == "compact" ? Mode::compact : Mode::full;
        g_position = std::clamp(number("overlay.position", sw::get(sw::PERF_OVERLAY_POSITION)), 0, 8);
        g_scale = std::clamp(number("overlay.scale", sw::get(sw::PERF_OVERLAY_SCALE)), 25, 400);
        g_opacity = std::clamp(number("overlay.opacity", sw::get(sw::PERF_OVERLAY_OPACITY)), 0, 100);
    });
}

bool shown() {
    load_settings();
    if (rt::keys::pressed(rt::keys::Hotkey::perf_overlay)) {
        g_mode = g_mode == Mode::full ? Mode::compact : g_mode == Mode::compact ? Mode::hidden : Mode::full;
        BT_INFO("overlay", "performance overlay %s (%s)\n",
                g_mode == Mode::full ? "full" : g_mode == Mode::compact ? "compact" : "hidden",
                rt::keys::name(rt::keys::Hotkey::perf_overlay));
    }
    return g_mode != Mode::hidden;
}

void add_fonts(ImFontAtlas& atlas) {
    // Rasterized at their size at 1440p and 100%, oversampled sideways: drawn near that size they stay sharp
    ImFontConfig config;
    config.FontDataOwnedByAtlas = false;
    config.OversampleH = 3;
    config.OversampleV = 1;
    g_body = atlas.AddFontFromMemoryTTF(const_cast<unsigned char*>(kOverlayFont), int(kOverlayFontSize),
                                        std::round(kBody * kBase), &config);
    config.OversampleH = 2;
    g_bold = atlas.AddFontFromMemoryTTF(const_cast<unsigned char*>(kOverlayFontBold), int(kOverlayFontBoldSize),
                                        std::round(kBig * kBase), &config);
    start_sampler();
    g_footer = footer_line();
}

void set_device(VkInstance instance, VkPhysicalDevice physical, PFN_vkGetInstanceProcAddr get_instance_proc) {
    const auto properties2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
        get_instance_proc(instance, "vkGetPhysicalDeviceProperties2"));
    if (!properties2 || !physical) return;
    VkPhysicalDeviceDriverProperties driver{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver};
    properties2(physical, &props);
    g_gpu_name = short_gpu(props.properties.deviceName);
    // "Mesa 26.2.7-arch1.1" -> "Mesa 26.2.7"
    std::string info = driver.driverInfo;
    if (const std::size_t at = info.find('-'); at != std::string::npos) info.erase(at);
    g_driver = info.empty() ? driver.driverName : info;
}

void update() {
    start_sampler();
    const std::int64_t now = stats::now_ns();
    // ---- this present's frame time, and the numbers twice a second
    if (g.last_ns) {
        const float ms = float(double(now - g.last_ns) / 1e6);
        g.frames[g.slot] = ms;
        // the GPU work finished since the last present, by kind: its shares split the part of the frame the GPU was
        // busy (its own busy figure), the rest is idle
        double delta[gpu_kinds::kCount], sum = 0;
        for (int k = 0; k < gpu_kinds::kCount; ++k) {
            const std::int64_t t = gpu_kinds::ns[k].load(std::memory_order_relaxed);
            delta[k] = double(t - g.kind_last[k]);
            g.kind_last[k] = t;
            sum += delta[k];
        }
        if (sum > 0)
            for (int k = 0; k < gpu_kinds::kCount; ++k) g.share[k] = delta[k] / sum;
        const double busy = g.sample.gpu_busy >= 0 ? std::clamp(g.sample.gpu_busy / 100.0, 0.0, 1.0) : 1.0;
        auto& seg = g.segments[g.slot];
        for (int k = 0; k < gpu_kinds::kCount; ++k) seg[k] = float(double(ms) * busy * g.share[k]);
        // the idle part by cause: the analyser's newest stretch (it runs 250 ms behind, gpu_idle.h)
        gpu_idle::analyze(now);
        double idle_delta[gpu_idle::kCount], idle_sum = 0;
        for (int k = 0; k < gpu_idle::kCount; ++k) {
            const std::int64_t t = gpu_idle::ns[k].load(std::memory_order_relaxed);
            idle_delta[k] = double(t - g.idle_last[k]);
            g.idle_last[k] = t;
            idle_sum += idle_delta[k];
        }
        if (idle_sum > 0)
            for (int k = 0; k < gpu_idle::kCount; ++k) g.idle_share[k] = idle_delta[k] / idle_sum;
        for (int k = 0; k < gpu_idle::kCount; ++k)
            seg[gpu_kinds::kCount + k] = float(double(ms) * (1.0 - busy) * g.idle_share[k]);
        g.slot = (g.slot + 1) % kHistory;
        g.filled = std::min(g.filled + 1, kHistory);
        ++g.frame_count;
    }
    g.last_ns = now;
    if (now - g.numbers_at >= 500'000'000 && g.filled) {
        const double seconds = g.numbers_at ? double(now - g.numbers_at) / 1e9 : 0.0;
        const std::uint64_t frames = g.frame_count - g.frames_at_numbers;
        // frame rate over the newest half second
        float sum = 0;
        std::size_t n = 0;
        while (n < g.filled && sum < 500.0f) sum += g.frames[(g.slot + kHistory - 1 - n++) % kHistory];
        g.avg_ms = n ? sum / float(n) : 0;
        std::vector<float> sorted(g.frames.begin(), g.frames.begin() + std::ptrdiff_t(g.filled));
        const std::size_t k = std::max<std::size_t>(1, g.filled / 100);
        std::nth_element(sorted.begin(), sorted.begin() + std::ptrdiff_t(k - 1), sorted.end(), std::greater<float>());
        g.low_ms = sorted[k - 1];
        const std::int64_t submit = stats::submit_ns.load(std::memory_order_relaxed);
        const std::uint64_t draws = stats::draws.count.load() + stats::mesh_draws.count.load() + stats::indirect_draws.count.load();
        const std::uint64_t lists = stats::execute_lists.count.load();
        const std::int64_t remaps = std::int64_t(stats::remaps.count.load());
        if (frames && seconds > 0) {
            g.submit_ms = double(submit - g.submit_at) / 1e6 / double(frames);
            g.draws = double(draws - g.draws_at) / double(frames);
            g.submits = double(lists - g.lists_at) / double(frames);
            g.remaps_s = double(remaps - g.remaps_at) / seconds;
        }
        g.submit_at = submit, g.draws_at = draws, g.lists_at = lists, g.remaps_at = remaps;
        // the GPU rows: the graph's own columns averaged over the frames of the frame rate (the newest half second)
        for (int k = 0; k < kSegments; ++k) {
            double total = 0;
            for (std::size_t f = 0; f < n; ++f) total += g.segments[(g.slot + kHistory - 1 - f) % kHistory][k];
            g.rows[k] = n ? total / double(n) : 0;
        }
        g.frames_at_numbers = g.frame_count;
        g.numbers_at = now;
        std::lock_guard lock(g_sample_mutex);
        g.sample = g_sample;
    }


    // ---- every 10 s, with BOOTYTRAP_PERF_STATS: the same numbers into the log, averaged over the 10 s
    if (!g.log_at) g.log_at = now, g.log_frames_from = g.frame_count, g.log_submit_from = stats::submit_ns.load();
    if (stats_on() && now - g.log_at >= 10'000'000'000 && g.frame_count > g.log_frames_from) {
        const std::uint64_t frames = std::min<std::uint64_t>(g.frame_count - g.log_frames_from, g.filled);
        double ms = 0, seg[kSegments]{};
        std::vector<float> window;
        window.reserve(frames);
        for (std::uint64_t f = 0; f < frames; ++f) {
            const std::size_t at = (g.slot + kHistory - 1 - f) % kHistory;
            ms += g.frames[at];
            window.push_back(g.frames[at]);
            for (int k = 0; k < kSegments; ++k) seg[k] += g.segments[at][k];
        }
        const double n = double(frames);
        const double avg = ms / n;
        const std::size_t k1 = std::max<std::size_t>(1, window.size() / 100);
        std::nth_element(window.begin(), window.begin() + std::ptrdiff_t(k1 - 1), window.end(), std::greater<float>());
        double work = 0;
        for (int k = 0; k < gpu_kinds::kCount; ++k) work += seg[k] / n;
        const std::int64_t submit = stats::submit_ns.load();
        const double submit_ms = double(submit - g.log_submit_from) / 1e6 / double(g.frame_count - g.log_frames_from);
        const Sample& s = g.sample;
        const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
        BT_INFO("perf",
                "%.1f fps (%.1f ms, 1%% low %.1f) | GPU %.0f%% busy: compute %.1f RT %.1f raster %.1f copies %.1f | idle "
                "remap %.1f submit %.1f game %.1f other %.1f | CPU %.0f%% %.1f cores: main %.1f submit %.1f jobs %.1f (tid %u) %s %.1f | "
                "GPU %.2f GHz %.0f C %.0f W | VRAM %.1f/%.1fG RAM %.1f/%.1fG | draws %.0f remaps %.0f/s\n",
                1000.0 / avg, avg, double(window[k1 - 1]), avg > 0 ? work / avg * 100.0 : 0.0, seg[0] / n, seg[1] / n,
                seg[2] / n, seg[3] / n, seg[4] / n, seg[5] / n, seg[6] / n, seg[7] / n, s.cpu_cores / threads * 100.0,
                s.cpu_cores, s.main_cores * avg, submit_ms, s.job_cores * avg, s.job_tid,
                s.own_name.empty() ? "-" : s.own_name.c_str(), s.own_cores * avg, s.gpu_ghz, s.gpu_temp, s.gpu_watts,
                s.vram_used, s.vram_total, s.ram_used, s.ram_total, g.draws, g.remaps_s);
        {  // pipelines the runtime created since the last line, by kind: cache hits and compiles, the driver's time
            namespace pf = pso_feedback;
            static std::int64_t was[pf::kCount][4] = {};
            std::string line;
            for (int k = 0; k < pf::kCount; ++k) {
                const pf::Totals& t = pf::totals[k];
                const std::int64_t now_v[4] = {t.hit.load(), t.miss.load(), t.hit_ns.load(), t.miss_ns.load()};
                char one[160];
                std::snprintf(one, sizeof(one), "%s%s %lld app-cached (%.0f ms) %lld not (%.0f ms)", k ? " | " : "",
                              pf::kNames[k], (long long)(now_v[0] - was[k][0]), double(now_v[2] - was[k][2]) / 1e6,
                              (long long)(now_v[1] - was[k][1]), double(now_v[3] - was[k][3]) / 1e6);
                line += one;
                for (int i = 0; i < 4; ++i) was[k][i] = now_v[i];
            }
            BT_INFO("perf", "pipelines: %s\n", line.c_str());
        }
        {  // our ExecuteCommandLists from the kernel's side (core/overlay_stats.h SubmitTimer), per frame
            static std::int64_t was[5] = {}, frames_was = 0;
            const std::int64_t v[5] = {stats::submit_cpu_ns.load(), stats::submit_minflt.load(),
                                       stats::submit_majflt.load(), stats::submit_nvcsw.load(),
                                       stats::submit_nivcsw.load()};
            const double f = double(std::max<std::int64_t>(1, std::int64_t(g.frame_count) - frames_was));
            BT_INFO("perf", "in submit: %.1f ms on CPU of %.1f ms; faults %.0f minor %.1f major; switches %.1f blocked "
                    "%.1f preempted (per frame)\n",
                    double(v[0] - was[0]) / 1e6 / f, submit_ms, double(v[1] - was[1]) / f, double(v[2] - was[2]) / f,
                    double(v[3] - was[3]) / f, double(v[4] - was[4]) / f);
            for (int i = 0; i < 5; ++i) was[i] = v[i];
            frames_was = std::int64_t(g.frame_count);
        }
        g.log_at = now, g.log_frames_from = g.frame_count, g.log_submit_from = submit;
    }
}

void draw(const OverlayFrame& frame) {
    if (!g_body || !g_bold) return;
    // ---- placement: a 3x3 grid of corners and edges, scaled with the window height
    const ImGuiIO& io = ImGui::GetIO();
    const float scale = kBase * float(frame.extent.height) / 1440.0f * float(g_scale.load()) / 100.0f;
    const float opacity = float(g_opacity.load()) / 100.0f;
    const unsigned position = unsigned(g_position.load());
    const float S = scale, W = kWidth * S, pad = kPad * S, body = kBody * S, small = kSmall * S, big = kBig * S;
    const float row = body * 1.35f, rule = 7 * S;
    const float cap = frame_cap_ms();
    const Sample& s = g.sample;
    const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    const float margin = 16 * S;
    const auto place = [&](float w, float h) {
        return ImVec2(position % 3 == 0 ? margin : position % 3 == 1 ? (io.DisplaySize.x - w) / 2 : io.DisplaySize.x - w - margin,
                      position / 3 == 0 ? margin : position / 3 == 1 ? (io.DisplaySize.y - h) / 2 : io.DisplaySize.y - h - margin);
    };
    const auto panel = [&](ImDrawList* dl, ImVec2 at, float w, float h) {
        dl->AddRectFilled(at, ImVec2(at.x + w, at.y + h), rgb(0x0d0f13, opacity), 6 * S);
        dl->AddRect(at, ImVec2(at.x + w, at.y + h), IM_COL32(255, 255, 255, 20), 6 * S, 0, std::max(1.0f, S));
    };
    const int fps = g.avg_ms > 0 ? int(1000.0f / g.avg_ms + 0.5f) : 0;

    // ---- compact: one row, wide and short: the frame rate, 1% low, CPU busy and GPU busy, on one baseline
    if (g_mode == Mode::compact) {
        const float num = big * 0.62f;  // the frame rate, bold, at a size the row can hold
        char f[16], low[16], cpu[16], gpu[16];
        std::snprintf(f, sizeof(f), "%d", fps);
        std::snprintf(low, sizeof(low), "%.1f", g.low_ms);
        std::snprintf(cpu, sizeof(cpu), "%.0f%%", s.cpu_cores / threads * 100.0);
        if (s.gpu_busy >= 0) std::snprintf(gpu, sizeof(gpu), "%.0f%%", s.gpu_busy);
        else std::snprintf(gpu, sizeof(gpu), "-");
        struct Item {
            ImFont* font;
            float size;
            ImU32 colour;
            const char* text;
            float after;  // space after it
        };
        const float sp = 5 * S, sep = 22 * S;  // a word space; the space around a divider
        const Item items[] = {
            {g_bold, num, severity(g.avg_ms, cap), f, sp}, {g_body, body, rgb(kDim), "fps", sep},
            {g_body, body, rgb(kDim), "1% low", sp},      {g_body, body, rgb(kText), low, sep},
            {g_body, body, rgb(kDim), "CPU", sp},         {g_body, body, rgb(kText), cpu, sep},
            {g_body, body, rgb(kDim), "GPU", sp},         {g_body, body, rgb(kText), gpu, 0},
        };
        float content = 0;
        for (const Item& it : items) content += text_width(it.font, it.size, it.text) + it.after;
        const float H = pad * 1.2f + num * 0.95f, W = content + pad * 2;
        const ImVec2 at = place(W, H);
        ImDrawList* d = ImGui::GetForegroundDrawList();
        panel(d, at, W, H);
        // a shared baseline: each font's ascent above it
        const float baseline = at.y + H / 2 + num * 0.36f;
        float x = at.x + pad;
        for (const Item& it : items) {
            const float ascent = it.font->Ascent * it.size / it.font->FontSize;
            text(d, it.font, it.size, ImVec2(x, baseline - ascent), it.colour, it.text);
            x += text_width(it.font, it.size, it.text) + it.after;
            // a thin divider in the middle of each wide gap
            if (it.after == sep)
                d->AddLine(ImVec2(std::round(x - sep / 2) + 0.5f, at.y + H * 0.28f),
                           ImVec2(std::round(x - sep / 2) + 0.5f, at.y + H * 0.72f), IM_COL32(255, 255, 255, 34),
                           std::max(1.0f, S));
        }
        return;
    }

    // the panel's height, from the rows it holds
    const float top_h = 30 * S, graph_h = kGraph * S;
    const float gpu_h = small * 1.6f + 4 * row;
    const float cpu_h = small * 1.6f + 3 * row;
    const float stats_h = 3 * row;
    const float foot_h = 2 * small * 1.35f;
    const float H = pad + top_h + 8 * S + graph_h + 8 * S + gpu_h + rule * 2 + cpu_h + rule * 2 + stats_h + rule * 2 + foot_h + pad;

    const ImVec2 origin = place(W, H);
    const float x0 = origin.x, y0 = origin.y;
    ImDrawList* d = ImGui::GetForegroundDrawList();
    panel(d, origin, W, H);
    const float L = x0 + pad, R = x0 + W - pad;
    float y = y0 + pad;
    char buf[160];

    // ---- header: the frame rate left; frame time and 1% low right, both exactly the number's height
    {
        std::snprintf(buf, sizeof(buf), "%d", fps);
        const float bigw = text_width(g_bold, big, buf);
        // the digits' cap height is ~0.73 of the font size; place them so their top is the row's top
        const float digits_top = y - big * 0.22f;
        text(d, g_bold, big, ImVec2(L, digits_top), rgb(kText), buf);
        text(d, g_body, body, ImVec2(L + bigw + 4 * S, y + top_h - body), rgb(kDim), "fps");
        std::snprintf(buf, sizeof(buf), "%.1f", g.avg_ms);
        const float msw = text_width(g_body, body, " ms");
        right(d, g_body, body, R, y - body * 0.1f, rgb(kDim), " ms");
        right(d, g_body, body, R - msw, y - body * 0.1f, severity(g.avg_ms, cap), buf);
        std::snprintf(buf, sizeof(buf), "%.1f", g.low_ms);
        const float loww = text_width(g_body, body, buf);
        right(d, g_body, body, R, y + top_h - body, rgb(kText), buf);
        right(d, g_body, body, R - loww, y + top_h - body, rgb(kDim), "1% low ");
        y += top_h + 8 * S;
    }

    // ---- the frame-time graph: a column per frame, the frame time as a line, missed frames as red dots, the cap
    {
        const float gx = L, gw = R - L, gy = y, gh = graph_h;
        const std::size_t n = std::min(g.filled, kGraphFrames);
        float peak = 0;
        for (std::size_t i = 0; i < n; ++i) peak = std::max(peak, g.frames[(g.slot + kHistory - n + i) % kHistory]);
        // grows with the frames shown up to 120 ms, so one long spike does not flatten the rest (it is clipped at the
        // top, its red dot on the edge); never below twice the cap, so the target line stays inside
        const float max_ms = std::max(cap * 2, std::min(peak * 1.08f, kGraphCeilingMs));
        const float gap = std::max(1.0f, S), bw = (gw - gap * float(kGraphFrames - 1)) / float(kGraphFrames);
        const auto ypos = [&](float ms) { return gy + gh - std::min(ms, max_ms) / max_ms * gh; };
        const float first = gx + float(kGraphFrames - n) * (bw + gap);
        std::vector<ImVec2> line;
        line.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            const float ms = g.frames[(g.slot + kHistory - n + i) % kHistory];
            const float x = first + float(i) * (bw + gap);
            // GPU work by kind from the bottom, idle on top, the parts adding up to the frame
            const auto& seg = g.segments[(g.slot + kHistory - n + i) % kHistory];
            float at = 0;
            for (int k = 0; k < kSegments; ++k) {
                if (seg[k] <= 0) continue;
                const float y_low = ypos(at), y_high = ypos(at + seg[k]);
                at += seg[k];
                const bool idle = k >= gpu_kinds::kCount;
                d->AddRectFilled(ImVec2(x, y_high), ImVec2(x + bw, y_low),
                                 rgb(idle ? kIdleColour[k - gpu_kinds::kCount] : kKindColour[k], idle ? 0.85f : 0.75f));
            }
            if (at <= 0) d->AddRectFilled(ImVec2(x, ypos(ms)), ImVec2(x + bw, gy + gh), rgb(kColumn, 0.85f));
            line.push_back(ImVec2(x + bw / 2, ypos(ms)));
        }
        if (line.size() > 1) {
            d->AddPolyline(line.data(), int(line.size()), IM_COL32(0, 0, 0, 140), 0, 3.2f * S);
            d->AddPolyline(line.data(), int(line.size()), rgb(kLine), 0, 1.4f * S);
        }
        const float r = std::clamp(bw * 0.55f, 1.6f * S, 2.6f * S);
        for (std::size_t i = 0; i < n; ++i) {
            if (g.frames[(g.slot + kHistory - n + i) % kHistory] <= cap) continue;
            d->AddCircleFilled(line[i], r, rgb(kBad));
            d->AddCircle(line[i], r, IM_COL32(0, 0, 0, 180), 0, std::max(1.0f, S));
        }
        // the cap's target: a dotted white line with its ms
        const float ty = std::floor(ypos(cap)) + 0.5f;
        for (float x = gx; x < gx + gw; x += 9 * S) {
            const float x1 = std::min(x + 7 * S, gx + gw);
            d->AddLine(ImVec2(x, ty), ImVec2(x1, ty), IM_COL32(0, 0, 0, 190), 4 * S);
            d->AddLine(ImVec2(x, ty), ImVec2(x1, ty), rgb(kCap), 2 * S);
        }
        std::snprintf(buf, sizeof(buf), "%.1f ms", cap);
        const float lw = text_width(g_body, small * 0.95f, buf);
        d->AddRectFilled(ImVec2(gx + gw - lw - 6 * S, ty - small * 1.45f), ImVec2(gx + gw - 2 * S, ty - small * 0.25f),
                         rgb(0x0d0f13, 0.8f), 3 * S);
        right(d, g_body, small * 0.95f, gx + gw - 4 * S, ty - small * 1.4f, rgb(kCap), buf);
        y += gh + 8 * S;
    }

    // ---- GPU: clock, temperature and power between the label and the busy percent
    {
        text(d, g_body, small, ImVec2(L, y), rgb(kFaint), "GPU");
        if (s.gpu_busy >= 0) {
            std::snprintf(buf, sizeof(buf), "%.0f%% busy", s.gpu_busy);
            right(d, g_body, small, R, y, rgb(kDim), buf);
        }
        if (s.gpu_ghz > 0) {
            char a[32], t[24], w[24];
            std::snprintf(a, sizeof(a), "%.2f GHz \xC2\xB7 ", s.gpu_ghz);
            std::snprintf(t, sizeof(t), "%.0f \xC2\xB0" "C", s.gpu_temp);
            std::snprintf(w, sizeof(w), " \xC2\xB7 %.0f W", s.gpu_watts);
            const float fs = small * 1.05f;
            const float total = text_width(g_body, fs, a) + text_width(g_body, fs, t) + text_width(g_body, fs, w);
            float x = L + (R - L - total) / 2;
            text(d, g_body, fs, ImVec2(x, y - S), rgb(kDim), a);
            x += text_width(g_body, fs, a);
            const std::uint32_t tc = s.gpu_temp < 80 ? kOk : s.gpu_temp < 90 ? kWarn : kBad;
            text(d, g_body, fs, ImVec2(x, y - S), rgb(tc), t);
            x += text_width(g_body, fs, t);
            text(d, g_body, fs, ImVec2(x, y - S), rgb(kDim), w);
        }
        y += small * 1.6f;
        // two to a row: compute and ray tracing, raster and copies; then idle: remap binds and our submission, the
        // game and other waits
        struct Item {
            const char* name;
            std::uint32_t colour;
            double ms;
        };
        const Item items[] = {{"Compute", kKindColour[0], g.rows[0]}, {"RT", kKindColour[1], g.rows[1]},
                              {"Raster", kKindColour[2], g.rows[2]},  {"Copies", kKindColour[3], g.rows[3]},
                              {"Remap", kIdleColour[0], g.rows[4]},   {"Submit", kIdleColour[1], g.rows[5]},
                              {"Game", kIdleColour[2], g.rows[6]},    {"Other", kIdleColour[3], g.rows[7]}};
        const float mid = L + (R - L) / 2, gapx = 10 * S, sq = 8 * S;
        for (std::size_t i = 0; i < std::size(items); ++i) {
            const float l = i % 2 ? mid + gapx : L, r = i % 2 ? R : mid - gapx;
            const float yy = y + float(i / 2) * row;
            d->AddRectFilled(ImVec2(l, yy + (body - sq) / 2 + S), ImVec2(l + sq, yy + (body + sq) / 2 + S),
                             rgb(items[i].colour), 2 * S);
            text(d, g_body, body, ImVec2(l + sq + 6 * S, yy), rgb(kDim), items[i].name);
            std::snprintf(buf, sizeof(buf), "%.1f", items[i].ms);
            right(d, g_body, body, r, yy, rgb(kText), buf);
        }
        y += 4 * row;
    }
    y += rule;
    d->AddLine(ImVec2(L, y), ImVec2(R, y), IM_COL32(255, 255, 255, 20), std::max(1.0f, S));
    y += rule;

    // ---- CPU: busy and cores, then three threads in ms per frame and % of the frame
    {
        text(d, g_body, small, ImVec2(L, y), rgb(kFaint), "CPU");
        std::snprintf(buf, sizeof(buf), "%.0f%% busy \xC2\xB7 %.1f cores", s.cpu_cores / threads * 100.0, s.cpu_cores);
        right(d, g_body, small, R, y, rgb(kDim), buf);
        y += small * 1.6f;
        const float frame_ms = g.avg_ms > 0 ? g.avg_ms : 1;
        struct Row {
            const char* name;
            std::uint32_t colour;
            double ms;
        } rows[] = {{"Game main thread", kGameCpu, s.main_cores * frame_ms},
                    {"Our submission", kSubmit, g.submit_ms},
                    {"Game job threads", kJobs, s.job_cores * frame_ms}};
        for (const Row& r : rows) {
            const float sq = 8 * S;
            d->AddRectFilled(ImVec2(L, y + (body - sq) / 2 + S), ImVec2(L + sq, y + (body + sq) / 2 + S), rgb(r.colour), 2 * S);
            text(d, g_body, body, ImVec2(L + sq + 6 * S, y), rgb(kDim), r.name);
            std::snprintf(buf, sizeof(buf), "%.0f%%", r.ms / frame_ms * 100.0);
            right(d, g_body, body, R, y, rgb(kFaint), buf);
            std::snprintf(buf, sizeof(buf), "%.1f", r.ms);
            right(d, g_body, body, R - 42 * S, y, rgb(kText), buf);
            y += row;
        }
    }
    y += rule;
    d->AddLine(ImVec2(L, y), ImVec2(R, y), IM_COL32(255, 255, 255, 20), std::max(1.0f, S));
    y += rule;

    // ---- stats: memory (coloured by how full), draws and remaps, compiles and submits
    {
        const float mid = L + (R - L) / 2, gapx = 10 * S;
        const auto pair = [&](float l, float r, const char* key, const char* value, ImU32 colour) {
            text(d, g_body, body, ImVec2(l, y), rgb(kDim), key);
            right(d, g_body, body, r, y, colour, value);
        };
        const auto fullness = [](double used, double total) {
            return rgb(total <= 0 ? kDim : used / total < 0.75 ? kOk : used / total < 0.9 ? kWarn : kBad);
        };
        char a[32], b[32];
        std::snprintf(a, sizeof(a), "%.1f/%.1fG", s.vram_used, s.vram_total);
        std::snprintf(b, sizeof(b), "%.1f/%.1fG", s.ram_used, s.ram_total);
        pair(L, mid - gapx, "VRAM", s.vram_total > 0 ? a : "-", fullness(s.vram_used, s.vram_total));
        pair(mid + gapx, R, "RAM", s.ram_total > 0 ? b : "-", fullness(s.ram_used, s.ram_total));
        y += row;
        std::snprintf(a, sizeof(a), "%.0f", g.draws);
        std::snprintf(b, sizeof(b), "%.0f/s", g.remaps_s);
        pair(L, mid - gapx, "Draws", a, rgb(kText));
        pair(mid + gapx, R, "Remaps", b, rgb(kText));
        y += row;
        std::size_t compiling = 0;
        {
            stats::Compiles& c = stats::compiles();
            std::lock_guard lock(c.mutex);
            compiling = c.running.size();
        }
        compiling += std::size_t(std::max<std::int64_t>(0, stats::compile_queued.load()));
        std::snprintf(a, sizeof(a), "%zu", compiling);
        std::snprintf(b, sizeof(b), "%.0f/f", g.submits);
        pair(L, mid - gapx, "Compiling", a, rgb(compiling ? kWarn : kText));
        pair(mid + gapx, R, "Submits", b, rgb(kText));
        y += row;
    }
    y += rule;
    d->AddLine(ImVec2(L, y), ImVec2(R, y), IM_COL32(255, 255, 255, 20), std::max(1.0f, S));
    y += rule;

    // ---- footer: hardware, then the run and the builds
    {
        std::string hw = g_gpu_name;
        if (!g_cpu_name.empty()) hw += (hw.empty() ? "" : " \xC2\xB7 ") + g_cpu_name;
        if (!g_driver.empty()) hw += (hw.empty() ? "" : " \xC2\xB7 ") + g_driver;
        text(d, g_body, small * 1.05f, ImVec2(L, y), rgb(kFaint), hw.c_str());
        text(d, g_body, small * 1.05f, ImVec2(L, y + small * 1.35f), rgb(kFaint), g_footer.c_str());
    }
}

Settings settings() {
    load_settings();
    const Mode m = g_mode.load();
    return {m == Mode::hidden ? 0 : m == Mode::compact ? 2 : 1, g_position.load(), g_scale.load(), g_opacity.load()};
}

void set_settings(const Settings& s) {
    load_settings();
    g_mode = s.mode == 0 ? Mode::hidden : s.mode == 2 ? Mode::compact : Mode::full;
    g_position = std::clamp(s.position, 0, 8);
    g_scale = std::clamp(s.scale, 25, 400);
    g_opacity = std::clamp(s.opacity, 0, 100);
    const char* mode = s.mode == 0 ? "\"off\"" : s.mode == 2 ? "\"compact\"" : "\"full\"";
    bootytrap::settings_file::write_values("overlay", {{"mode", mode},
                                                      {"position", std::to_string(g_position.load())},
                                                      {"scale", std::to_string(g_scale.load())},
                                                      {"opacity", std::to_string(g_opacity.load())}});
}

}  // namespace bootytrap::perf_overlay
