// bootytrap, native Linux: larp-loader (runtime/host, Rust) maps and runs the title; this side drives it.
//
//   bootytrap --run <exe> [--game-dir DIR] [--cache DIR] [--execute] [--return-zero]
//
// Without --execute it maps the executable and the DLLs it ships, binds every import (Bootytrap's shims first, then
// larp-win32-linux, then the title's DLLs) and prints what is missing: the list the native port works through.
// --execute then runs the entry point; a call to a missing import stops the run with its name, or returns 0 with
// --return-zero. No shim is compiled into the native build yet (docs/native_linux.md, step 6).
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

extern "C" {
using ShimFind = const void* (*)(const char* dll, const char* name);
void bt_host_set_shims(ShimFind find);
std::uint64_t bt_host_load(const char* exe, const char* game_dir, const char* cache_dir);
std::int64_t bt_host_bind(std::int32_t trap);
std::int64_t bt_host_run();
}

namespace {

int usage() {
    std::fprintf(stderr, "usage: bootytrap --run <exe> [--game-dir DIR] [--cache DIR] [--execute] [--return-zero]\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path exe, game_dir, cache_dir;
    bool execute = false, trap = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--run" && i + 1 < argc) exe = argv[++i];
        else if (a == "--game-dir" && i + 1 < argc) game_dir = argv[++i];
        else if (a == "--cache" && i + 1 < argc) cache_dir = argv[++i];
        else if (a == "--execute") execute = true;
        else if (a == "--return-zero") trap = false;
        else return usage();
    }
    if (exe.empty()) return usage();
    if (game_dir.empty()) game_dir = exe.parent_path();
    if (cache_dir.empty()) cache_dir = std::filesystem::temp_directory_path() / "bootytrap-native";

    bt_host_set_shims(nullptr);
    if (!bt_host_load(exe.c_str(), game_dir.c_str(), cache_dir.c_str())) return 1;
    const std::int64_t missing = bt_host_bind(trap ? 1 : 0);
    if (missing < 0) return 1;
    std::printf("[native] %lld imports served by nobody\n", static_cast<long long>(missing));
    if (!execute) {
        std::printf("[native] not executing (pass --execute to start the title)\n");
        return 0;
    }
    std::fflush(stdout);
    const std::int64_t code = bt_host_run();
    std::printf("[native] the title returned %lld\n", static_cast<long long>(code));
    return code < 0 ? 1 : static_cast<int>(code);
}
