# libdrm patch

## 0001: let amdgpu userptr BOs use file-backed memory

RADV imports host memory (`VK_EXT_external_memory_host`) through libdrm's `amdgpu_create_bo_from_user_mem`, which
always passes `AMDGPU_GEM_USERPTR_ANONONLY`: the kernel then refuses any memory with a file behind it, and Wine's
sections (`CreateFileMapping`, what XMem's physical pages are) are memfd/file mappings, so their views cannot be
imported (`VK_ERROR_OUT_OF_HOST_MEMORY`). Without the flag the kernel accepts them. The sparse GPU address space
(docs/sparse_gpu_va.md, section 3a) imports XMem's sections this way.

Checked with libdrm 2.4.134, Mesa 26.2.7 RADV, Linux 7.3: a memfd mapping and a 1 GiB Wine section view import, and
GPU writes through a window page bound to the import show in a second view of the same section.

### Building

Only `libdrm_amdgpu` changes; it is loaded for the game alone through `LD_LIBRARY_PATH` (the run script does this):

```sh
git clone --depth 1 --branch libdrm-2.4.134 https://gitlab.freedesktop.org/mesa/libdrm.git
cd libdrm && git apply <bootytrap>/patches/libdrm/0001-amdgpu-userptr-allow-file-backed-memory.patch
meson setup ../libdrm-build --prefix=/usr -Damdgpu=enabled -Dradeon=disabled -Dintel=disabled -Dnouveau=disabled \
    -Dvmwgfx=disabled -Dtests=false -Dman-pages=disabled -Dvalgrind=disabled -Dcairo-tests=disabled
ninja -C ../libdrm-build
cp -L ../libdrm-build/amdgpu/libdrm_amdgpu.so.1 <folder on LD_LIBRARY_PATH>/
```

`--prefix=/usr` makes it read the system's `/usr/share/libdrm/amdgpu.ids`. Use the tag of the installed libdrm.
