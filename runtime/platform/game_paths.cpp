// The game and overlay folders (platform/file_system.h): set once by main, read by the file system shim, XGameRuntime
// and the save shim. Kept apart from file_system.cpp so the code that only reads them needs no file system shim.
#include "platform/file_system.h"

#include <mutex>

namespace rt::fs {
namespace {

std::mutex g_mutex;
std::filesystem::path g_game_dir;
std::filesystem::path g_overlay_dir;

}  // namespace

void configure(const std::filesystem::path& game_dir, const std::filesystem::path& overlay_dir) {
    std::lock_guard lock(g_mutex);
    g_game_dir = game_dir;
    g_overlay_dir = overlay_dir;
}

std::filesystem::path game_dir() {
    std::lock_guard lock(g_mutex);
    return g_game_dir;
}

std::filesystem::path overlay_dir() {
    std::lock_guard lock(g_mutex);
    return g_overlay_dir;
}

}  // namespace rt::fs
