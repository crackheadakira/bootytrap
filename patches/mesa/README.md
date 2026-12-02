# Mesa patches

## 0001: console-layout images placed in a buffer (RADV)

Title textures are sampled where the title put them (the stream pool's GPU view in the sparse window), in the
console's own tiling, with no copy or detile. Two private structures, declared in `src/amd/vulkan/radv_bootytrap.h`:

- `VkImageCreateInfo` pNext, `sType` 0x42545402 `{swizzle_mode}`: the image's surface in that Gfx9+ swizzle mode
  (`RADEON_SURF_FORCE_SWIZZLE_MODE`, as RADV does for video planes), without DCC, HTILE or FMASK.
- `VkBindImageMemoryInfo` pNext, `sType` 0x42545403 `{VkBuffer, offset}`: the image bound at the buffer's device
  address + offset (its memory handle is ignored). A sparse buffer works: the image reads whatever is bound there.

The console's layouts are addrlib's Gfx10 RB+ non-XOR modes (SW_4KB_S = 5, SW_64KB_D = 10). Checked 2026-12-02 on the
RX 6750 XT with a throwaway program: 2D (RGBA8, BC1, BC7, mipmapped), arrays, single-mip 64 KiB arrays and volumes,
placed at 4 KiB- and 64 KiB-aligned offsets in a sparse buffer whose pages were bound out of order, read back with
`vkCmdCopyImageToBuffer` and compared with addrlib's element addresses: 688,000 elements, all equal (a shifted
expectation fails every case). Not covered by the console layout: mipmapped 64 KiB arrays (the console stores them mip
by mip, addrlib slice by slice).

Applied to Mesa 26.2.7 (`~/Games/leonida-work/radv/mesa-26.2.7`, built with `ninja -C build install`). Under Wine it
needs patches/wine/0004.
