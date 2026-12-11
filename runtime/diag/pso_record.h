#pragma once

// BOOTYTRAP_PSO_RECORD: every pipeline the title describes, as it describes it, under CAPTURE_DIR/pso/:
//   console.tsv   one line per console graphics pipeline (device slot 57): the pipeline object, its register state,
//                 input layout, and per stage (VS, PS, MS) the program key (first 24 bytes, the FSSM key), the
//                 corpus name and the stage's records
//   derived.tsv   one line per derived pipeline (slot 55): base and new pipeline object and the 0x14c-byte records
//   variants.tsv  one line per graphics variant first built for the formats a draw binds: the pipeline object, colour
//                 formats, depth format, aspects, quad mask, rect list (VkFormat numbers)
// What a warm-up needs to build every pipeline before the title asks, and what the per-effect blocks of shaders.rpf
// are matched against. Bytes are hex; lines are flushed as written, so a run that ends badly keeps what it saw.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>

#include "core/run_report.h"
#include "core/switches.h"
#include "os/file.h"

namespace bootytrap::pso_record {

enum class File { console, derived, variants };

inline bool on() {
    static const bool enabled = sw::get(sw::PSO_RECORD) && !run_report::capture_dir().empty();
    return enabled;
}

inline std::string hex(const void* data, std::uint64_t size) {
    static constexpr char digits[] = "0123456789abcdef";
    if (!data || !size) return "-";
    std::string out;
    out.reserve(2 * size);
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::uint64_t i = 0; i < size; ++i) {
        out += digits[p[i] >> 4];
        out += digits[p[i] & 15];
    }
    return out;
}

inline void write(File file, const std::string& line) {
    if (!on()) return;
    static std::mutex mutex;
    static std::FILE* files[3] = {};
    static bool opened = false;
    std::lock_guard lock(mutex);
    if (!opened) {
        opened = true;
        const std::filesystem::path dir = std::filesystem::path(run_report::capture_dir()) / "pso";
        rt::os::make_dir(run_report::capture_dir());
        rt::os::make_dir(dir);
        static constexpr const char* names[3] = {"console.tsv", "derived.tsv", "variants.tsv"};
        static constexpr const char* heads[3] = {
            "pipeline\tstate\tlayout\tvs_key\tvs_name\tvs_records\tps_key\tps_name\tps_records\tms_key\tms_name\t"
            "ms_records\n",
            "base\tpipeline\tcount\trecords\n",
            "pipeline\tcolors\tdepth\taspects\tquad_mask\trect\n"};
        for (int i = 0; i < 3; ++i) {
            files[i] = rt::os::open_file(dir / names[i], "w");
            if (files[i]) std::fputs(heads[i], files[i]);
        }
    }
    std::FILE* f = files[static_cast<int>(file)];
    if (!f) return;
    std::fputs(line.c_str(), f);
    std::fputc('\n', f);
    std::fflush(f);
}

}  // namespace bootytrap::pso_record
