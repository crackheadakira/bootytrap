# Wine patches

## 0001: expose VK_EXT_map_memory_placed to 64-bit applications

Wine uses `VK_EXT_map_memory_placed` itself, to keep WoW64 programs' mappings below 4 GiB (win32u's
`win32u_vkMapMemory2KHR`), and lists it in `make_vulkan`'s `UNEXPOSED_EXTENSIONS`, so applications never get it:
requesting it fails with `VK_ERROR_EXTENSION_NOT_PRESENT`. For a 64-bit application a Windows address is the Unix
address, so taking it off that list is all it needs: the application's `VkMemoryMapPlacedInfoEXT` reaches the driver
unchanged. The sparse GPU address space (docs/sparse_gpu_va.md) maps title memory this way.

Checked under Proton 11.0-2e (Wine `e60892cc2398`) on RADV: Vulkan memory mapped at an address the program reserved
with `VirtualAlloc(MEM_RESERVE)`, then bound into a sparse buffer; GPU writes appear at that address, and Wine keeps the
range reserved (a second reservation there is refused).

### Building a patched Proton

`winevulkan`, `win32u` and `winex11.drv` are replaced. The patch adds a member to `struct vulkan_device_extensions`
(`include/wine/vulkan.h`, generated from `make_vulkan`), which `win32u` shares with the display driver: a `winex11.so`
built without the patch sets the wrong members, and `VK_KHR_external_memory_win32` disappears among others. From the
Wine commit the Proton release names (its `wine` submodule):

```sh
git init wine-proton && cd wine-proton
git remote add origin https://github.com/ValveSoftware/wine.git
git fetch --depth 1 origin <commit>          # proton-11.0-2e: e60892cc2398b0a83c332a2078c7b85e47bdb42b
git checkout FETCH_HEAD
git apply <bootytrap>/patches/wine/0001-winevulkan-expose-VK_EXT_map_memory_placed.patch
./tools/make_requests && ./tools/make_specfiles && autoreconf -f
mkdir ../wine-proton-build && cd ../wine-proton-build
../wine-proton/configure --enable-archs=x86_64 --disable-tests --without-wayland --without-gstreamer \
    --without-cups --without-sane --without-gphoto --without-pcap --without-krb5 --without-netapi --without-capi \
    --without-v4l2 --without-pulse --without-alsa --without-oss --without-usb --without-udev --without-dbus \
    --without-opencl --without-osmesa
make -j6 dlls/winevulkan/all dlls/win32u/all dlls/winex11.drv/all
```

Then copy the Proton release (`cp -a`, not the Steam install itself) and replace, after `chmod u+w`:

| Built file | In the Proton copy |
|---|---|
| `dlls/winevulkan/winevulkan.so` | `files/lib/wine/x86_64-unix/winevulkan.so` |
| `dlls/win32u/win32u.so` | `files/lib/wine/x86_64-unix/win32u.so` |
| `dlls/winevulkan/x86_64-windows/winevulkan.dll` | `files/lib/wine/x86_64-windows/winevulkan.dll` |
| `dlls/win32u/x86_64-windows/win32u.dll` | `files/lib/wine/x86_64-windows/win32u.dll` |
| `dlls/winex11.drv/winex11.so` | `files/lib/wine/x86_64-unix/winex11.so` |
| `dlls/winex11.drv/x86_64-windows/winex11.drv` | `files/lib/wine/x86_64-windows/winex11.drv` |

## 0002: alias maps of exportable memory

The title memory slabs (docs/sparse_gpu_va.md, "Title memory slabs") need one memory object mapped at several CPU
addresses, as the console maps one physical page at several. Placed mapping maps a whole memory object once. With this
patch, win32u's `vkMapMemory2KHR` takes a private structure in its `pNext` chain, `VkBootytrapMemoryAliasInfo`
(`sType` 0x42545401; address, offset, size): it commits the address for Wine, as the placed path does, and maps that
range of the memory's dma-buf there with `mmap(MAP_SHARED | MAP_FIXED)`, any number of times. The memory must be
exportable (`VkExportMemoryAllocateInfo`, KMT handles are enough). The same structure on `vkUnmapMemory2KHR` puts zero
pages back and decommits the range, which stays reserved.

Checked with a throwaway program on RADV (RX 6750 XT), GTT and host-visible VRAM memory: CPU writes at one alias read
back at the other, GPU writes through a sparse buffer the memory is bound to show at both, `VirtualQuery` reports the
range committed read-write, and unmapping one alias leaves the other intact. 52 exportable allocations cost 0.02 ms per
submit.

Only `win32u` changes: apply 0001 and 0002, `make dlls/win32u/all`, and replace `files/lib/wine/x86_64-unix/win32u.so`
in the Proton copy (run-game.sh uses `~/Games/leonida-work/proton-11-alias`).

## 0003: section views over a placeholder without a zero window

`MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)` reused the placeholder's anonymous pages: `map_view` made them accessible
(`set_vprot` → `mprotect`) before `map_file_into_view` mapped the section over them with `mmap(MAP_FIXED)`. In between,
another thread reading the range got zeros instead of a fault. The runtime remaps title memory runs this way
(memory/xmem.cpp `unmap_range` / `map_run`, every page of the run, changed or not), and its `remap_fault` handler only
covers reads that fault: a game thread read a vtable or pointer as 0 and crashed (sp432 and sp446 at
`game+0x4e8b4be`, the object on a page being remapped at that moment). With the patch, a section view's placeholder
keeps its protection until the file is mapped (`set_vprot_table` updates Wine's page table only); the existing
`mprotect_range` after the mmap applies it.

Checked with a throwaway program under Proton 11.0-2e: four threads reading a qword of a 4-page run while another
unmaps the run to a placeholder and maps it again (whole, or split as `map_run` does), 20,000 cycles. Before: 5.2 to
11.3 million of 67 to 232 million reads returned 0. After: none, every read in the window faulted instead.

Only `ntdll`'s Unix side changes: apply 0003, `make dlls/ntdll/all`, and replace `files/lib/wine/x86_64-unix/ntdll.so`
in the Proton copy (`proton-11-alias`; the original is kept beside it as `ntdll.so.orig-0826`).

## 0004: Bootytrap image structures reach the driver

winevulkan rebuilds `pNext` chains from the structures it knows and drops the rest ("Unhandled sType"), and it
dereferences the memory handle of `VkBindImageMemoryInfo` even when it is null. patches/mesa/0001's two structures
(0x42545402, 0x42545403; no Wine handles inside) are copied through as they are, a null memory handle stays null, and
win32u's `vkCreateImage` accepts the swizzle structure without a FIXME. `make_vulkan` changes, so run
`cd dlls/winevulkan && python3 make_vulkan -x vk.xml -X video.xml` before building and replace
all six files of 0001's table (the regenerated `include/wine/vulkan.h` is shared with win32u and winex11).

Checked 2026-12-02: the mesa/0001 test program built for Windows reads back the same bytes under Proton as natively.
The patched Proton copy is `~/Games/leonida-work/proton-11-inplace` (proton-11-alias + 0004).
