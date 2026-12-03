# Patched RenderDoc 1.46

The files to build and use the RenderDoc that can capture Bootytrap. How to build, capture, open and export a capture,
and read it with `rdc_frame`: [docs/renderdoc.md](../../docs/renderdoc.md).

- `bootytrap-renderdoc.patch`: the patch against RenderDoc tag `v1.46` (`git apply`).
  - Adds `VK_EXT_map_memory_placed`, `VK_EXT_external_memory_host` and the patched RADV's console-layout image
    structures (in-place title textures).
  - Diffs persistent maps by page hash.
  - Packs replay initial contents.
  - Trims buffers in XML exports.
- `renderdoc_capture.json`: the layer manifest, for `<tree>/layer/`. It names `../build/lib/librenderdoc.so`.
- `qrenderdoc.sh`: the system qrenderdoc 1.46 on the patched library (`RENDERDOC_TREE`, default
  `~/Games/leonida-work/renderdoc`).
