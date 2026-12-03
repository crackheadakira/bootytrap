#!/bin/sh
# qrenderdoc.sh [capture.rdc]: the system qrenderdoc 1.46 on the patched library, which reads Bootytrap captures
# (placed maps, host imports). RENDERDOC_TREE: the patched source tree (default ~/Games/leonida-work/renderdoc).
tree=${RENDERDOC_TREE:-$HOME/Games/leonida-work/renderdoc}
if [ ! -f "$tree/build/lib/librenderdoc.so" ]; then
    echo "no patched librenderdoc.so in $tree/build/lib (see docs/renderdoc.md, Building)" >&2
    exit 1
fi
LD_LIBRARY_PATH="$tree/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec qrenderdoc "$@"
