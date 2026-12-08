#!/bin/sh
# qrenderdoc.sh [capture.rdc]: the system qrenderdoc 1.46 on the patched library, which reads Bootytrap captures
# (placed maps, host imports), replaying on the patched RADV the game ran on (the console-layout image structures:
# the system Mesa sizes in-place images as its own layouts and refuses the binds). RENDERDOC_TREE: the patched source
# tree (default ~/Games/leonida-work/renderdoc); VK_ICD_FILENAMES overrides the driver.
tree=${RENDERDOC_TREE:-$HOME/Games/leonida-work/renderdoc}
if [ ! -f "$tree/build/lib/librenderdoc.so" ]; then
    echo "no patched librenderdoc.so in $tree/build/lib (see docs/renderdoc.md, Building)" >&2
    exit 1
fi
# RADV_DEBUG=nofmask as runs/run-game.sh sets it: MSAA images are sized without FMASK at capture, and replay must
# size them the same or their binds do not fit ("... the reported size of 0x21010 won't fit the 0x10000 bytes")
case ",${RADV_DEBUG:-}," in *,nofmask,*) ;; *) export RADV_DEBUG="${RADV_DEBUG:+$RADV_DEBUG,}nofmask" ;; esac
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-$HOME/Games/leonida-work/radv/install/share/vulkan/icd.d/radeon_icd.x86_64.json}"
# RDOC_INIT_CACHE: the replay's packed initial contents in a file beside the capture, read back by range, instead
# of all in RAM (an in-world capture's ~16 GB of initial contents does not fit in 16 GB of RAM and swaps)
case "${1:-}" in *.rdc) [ -n "${RDOC_INIT_CACHE:-}" ] || export RDOC_INIT_CACHE="${1%.rdc}.initcache" ;; esac
LD_LIBRARY_PATH="$tree/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec qrenderdoc "$@"
