// DEBUG: the per-level tables some graphics settings index (BOOTYTRAP_SETTINGS_TABLES=1). They live in `.data` with no
// bytes in the file, so the title fills them while it runs (docs/title_settings.md, "Which levels differ"). Every 15 s
// a thread reads them and logs each table whose bytes changed since its last line: one row per level, each dword as
// a float and in hex, to tell which levels hold the same values.
#include "diag/settings_tables.h"

#include "core/log.h"
#include "core/switches.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace bootytrap::settings_tables {
namespace {

struct Table {
    const char* name;
    std::size_t rva, stride, rows;
};

// the setting, its table, the bytes per level and the levels it indexes
constexpr Table kTables[] = {
    {"ambientLightingQuality", 0x87674b8, 0x10, 4},
    {"volumetricsRaymarchQuality", 0x8420c40, 0x50, 4},
    {"volumetricsLightingQuality", 0x8420d80, 0x28, 4},
    {"terrainQuality", 0x84db710, 0x28, 3},
    {"particleQuality (budgets)", 0xa9246f8, 0xc, 6},
    {"particleLightingQuality", 0xa924774, 0x2c, 4},
};

void log_table(const std::uint8_t* image, const Table& t) {
    BT_INFO("settings tables", "%s at +0x%zx, %zu levels of %zu bytes:\n", t.name, t.rva, t.rows, t.stride);

    for (std::size_t row = 0; row < t.rows; ++row) {
        std::string line;

        for (std::size_t at = 0; at < t.stride; at += 4) {
            std::uint32_t raw;
            float value;
            std::memcpy(&raw, image + t.rva + row * t.stride + at, 4);
            std::memcpy(&value, &raw, 4);
            char item[40];
            std::snprintf(item, sizeof item, " %g/%08x", value, raw);
            line += item;
        }

        BT_INFO("settings tables", "  [%zu]%s\n", row, line.c_str());
    }
}

void watch(const std::uint8_t* image) {
    std::vector<std::vector<std::uint8_t>> last(std::size(kTables));

    for (;;) {
        for (std::size_t i = 0; i < std::size(kTables); ++i) {
            const auto& t = kTables[i];
            const auto* at = image + t.rva;
            std::vector<std::uint8_t> now(at, at + t.stride * t.rows);

            if (now != last[i]) {
                log_table(image, t);
                last[i] = std::move(now);
            }
        }

        std::this_thread::sleep_for(std::chrono::seconds(15));
    }
}

}  // namespace

void install(std::uint8_t* image) {
    if (!sw::get(sw::SETTINGS_TABLES)) {
        return;
    }

    std::thread(watch, image).detach();
    BT_INFO("settings tables", "on: the runtime-filled settings level tables are logged when they change\n");
}

}  // namespace bootytrap::settings_tables
