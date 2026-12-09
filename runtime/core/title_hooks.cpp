#include "core/title_hooks.h"

#include "core/game_patches.h"
#include "core/log.h"
#include "d3d12/xs/d3d12_xs_device.h"
#include "diag/bvh_probe.h"
#include "diag/copy_heaps.h"
#include "diag/copy_ledger.h"
#include "diag/file_watch.h"
#include "diag/pool_access.h"
#include "diag/wait_census.h"
#include "memory/pool_roles.h"
#include "memory/pool_writes.h"
#include "memory/readable.h"
#include "memory/stream_pager.h"
#include "platform/pad_output.h"
#include "platform/rpf_replace.h"

namespace rt::title_hooks {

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
    rt::memory::note_title_allocation(base, size, rt::memory::Owner::image);
    bootytrap::game_patches::install(base);
    rt::d3d12_xs::install_streamer_hooks(base);
    bootytrap::wait_census::install(base);
    bootytrap::copy_heaps::set_image_base(base);
    bootytrap::bvh_probe::image() = base;
    return true;
}

void report() { bootytrap::copy_ledger::report(); }

}  // namespace rt::title_hooks
