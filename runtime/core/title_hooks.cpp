#include "core/title_hooks.h"

#include <algorithm>
#include <initializer_list>

#include "core/game_patches.h"
#include "core/intro_skip.h"
#include "core/switches.h"
#include "core/settings_menu.h"
#include "core/title_settings.h"
#include "core/log.h"
#include "d3d12/xs/d3d12_xs_device.h"
#include "diag/bvh_probe.h"
#include "diag/copy_heaps.h"
#include "diag/copy_ledger.h"
#include "diag/file_watch.h"
#include "diag/pool2_census.h"
#include "diag/ui_census.h"
#include "diag/settings_tables.h"
#include "diag/ui_ghost.h"
#include "diag/pool_access.h"
#include "diag/wait_census.h"
#include "memory/pool_roles.h"
#include "memory/pool_writes.h"
#include "memory/readable.h"
#include "memory/stream_pager.h"
#include "os/vm.h"
#include "platform/pad_output.h"
#include "platform/rpf_replace.h"

namespace rt::title_hooks {
namespace {

void patch_code(std::uint8_t* base, std::uint32_t rva, std::initializer_list<std::uint8_t> expect,
                std::initializer_list<std::uint8_t> with, const char* what) {
    std::uint8_t* at = base + rva;
    if (!std::equal(expect.begin(), expect.end(), at)) {
        BT_WARN("hang watchdog", "unexpected bytes at RVA 0x%x, %s left as is\n", rva, what);
        return;
    }
    if (!rt::os::vm::patch_code(at, with.begin(), with.size())) return;
    BT_INFO("hang watchdog", "%s disabled (BOOTYTRAP_HANG_WATCHDOG=1 keeps it)\n", what);
}

// The title's hang watchdog crashes the game on purpose (a write to address 0 at game+0x2215c35) when a thread runs
// past its time limit or the main loop misses its heartbeat: a long pipeline-compile stall did that to native runs
// opt1 and spw10, where this patch was not yet applied (it lived in main.cpp only)
void disable_hang_watchdog(std::uint8_t* base) {
    if (bootytrap::sw::get(bootytrap::sw::HANG_WATCHDOG)) return;
    patch_code(base, 0x2215bd6, {0x74, 0x06}, {0xEB}, "thread time limit");
    patch_code(base, 0x2215c70, {0x74, 0x04}, {0x66, 0x90}, "main-loop heartbeat");
}

}  // namespace

bool install(std::uint8_t* base, std::size_t size) {
    bootytrap::file_watch::install(base);
    bootytrap::rpf_replace::install(base);
    bootytrap::pad_output::install(base);
    bootytrap::copy_ledger::install(base);
    bootytrap::pool_access::install(base);
    bootytrap::pool_writes::install(base);
    if (!rt::memory::stream_pager::install(base, size)) {
        BT_ERROR("stream pager", "the experimental title hooks could not be installed\n");
        return false;
    }
    bootytrap::pool_roles::install(base);
    bootytrap::pool2_census::install(base);
    bootytrap::ui_census::install(base);
    bootytrap::ui_ghost::install(base);
    bootytrap::settings_tables::install(base);
    rt::memory::note_title_allocation(base, size, rt::memory::Owner::image);
    bootytrap::game_patches::install(base);
    bootytrap::intro_skip::install(base);
    rt::title_settings::install(base);
    rt::settings_menu::install(base);
    rt::d3d12_xs::install_streamer_hooks(base);
    bootytrap::wait_census::install(base);
    disable_hang_watchdog(base);
    bootytrap::copy_heaps::set_image_base(base);
    bootytrap::bvh_probe::image() = base;
    return true;
}

void report() { bootytrap::copy_ledger::report(); }

}  // namespace rt::title_hooks
