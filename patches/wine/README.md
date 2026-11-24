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
