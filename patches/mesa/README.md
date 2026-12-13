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

## The Bootytrap.AMD instructions: hardware BVH test, raw descriptors and fixes

About 64 of the game's shaders (`sr_tracing_*`, `rtdirectionalshadows_*`, `indirect_diffuse_lighting_*` ...) walk
Microsoft's XDXR traversal loop and test each BVH node with `image_bvh64_intersect_ray`. SPIR-V has no such
instruction, so `rdna2spirv` emulates it over buffer reads (`rdna2spirv/src/emit/bvh.rs`). RADV already emits the
hardware instruction for its own ray tracing, from the NIR intrinsic `bvh64_intersect_ray_amd`.

`bootytrap-bvh.patch` (against Mesa 26.2.7) adds an extended instruction set, `Bootytrap.AMD`, to `spirv_to_nir`:

| opcode | form | NIR |
|---|---|---|
| 1 | `uvec4 BvhIntersectRay(uvec4 descriptor, uvec2 node, float extent, vec3 origin, vec3 dir, vec3 inv_dir)` | `bvh64_intersect_ray_amd`, descriptor through `read_first_invocation` |
| 2 | `uint ImageDescriptor(uvec4 T# words 0-3, uvec4 words 4-7)` (`bootytrap-raw-descriptors.patch`) | `bootytrap_descriptor_amd`: an index into an image array whose element's descriptor is the T# |
| 3 | `uint SamplerDescriptor(uvec4 S#)` (`bootytrap-raw-descriptors.patch`) | the same for a sampler array |
| 4 | `uintN BufferLoad(uvec4 V#, voffset, soffset, vindex, const base, const access)` | `load_buffer_amd` (MUBUF `buffer_load_dword*`; access bit 0 = glc) |
| 5 | `uintN BufferLoadFormat(...)`, same operands | `load_buffer_amd` with `ACCESS_USES_FORMAT_AMD` (`buffer_load_format_*`) |
| 6 | `uintN TypedBufferLoad(..., const gfx10 format)` | `load_typed_buffer_amd` (`tbuffer_load_format_*`; 7 GFX10 formats mapped) |
| 7 | `void BufferStore(data, uvec4 V#, voffset, soffset, vindex, const base, const access)` | `store_buffer_amd` |
| 8 | `uintN SBufferLoad(uvec4 V#, uint byte offset)` | `load_ubo` on the V#, `s_buffer_load_dword*` when uniform |
| 9 | `uint WorkgroupIndex()` (`bootytrap-mesh-index.patch`, `rdna2spirv2 --ms-workgroup-index`) | `load_workgroup_index`: the mesh stage's linear group index, without the divisions RADV uses to make WorkgroupId from it |
| 10 | `void BufferStoreFormat(data, uvec4 V#, voffset, soffset, vindex, const base, const access, const channels)` (`bootytrap-format-buffers.patch`) | `store_buffer_amd` with `ACCESS_USES_FORMAT_AMD`; ACO picks `buffer_store_format_*` (`_d16_*` for 16-bit data) and does not split it. access bit 1 = d16: the data is dwords of two 16-bit values, low first |
| 11 | `uintN BufferLoadFormatD16(uvec4 V#, voffset, soffset, vindex, const base, const access, const channels)` (`bootytrap-format-buffers.patch`) | a 16-bit `load_buffer_amd` with `ACCESS_USES_FORMAT_AMD` (`buffer_load_format_d16_*`), repacked into dwords of two (an odd last one in the low half) |
| 12 | `float MulLegacy(float a, float b)` (`bootytrap-mul-legacy.patch`) | `fmulz` (`v_mul_legacy_f32`): +0 when either operand is +-0, else a * b |

`rdna2spirv2 --bvh-native` emits that call with the console's own operands (descriptor, node pointer, ray), so the
game's BVH data and builder stay as they are and only the node test moves onto the GPU's ray accelerators. spirv-val
does not know the set: the translator validates a twin of each module with every call replaced by `OpUndef`.

This is for one machine (an RDNA2+ AMD card on Linux); a stock driver refuses the modules.

`bootytrap-raw-descriptors.patch` (on top of `bootytrap-bvh.patch`) is the raw-descriptor ABI: `rdna2spirv2
--raw-descriptors` hands each image instruction the T#/S# words it read, and `radv_nir_lower_descriptors.c` uses
them as the descriptor instead of loading one from a set. With `BOOTYTRAP_RAW_DESCRIPTORS=1` the runtime writes RADV's
own descriptors (`vkGetDescriptorEXT`) into the game's heap slots, so those words are RADV's. Run with
`RADV_DEBUG=nofmask`: a T# carries no FMASK words. Opcodes 4-8 are `rdna2spirv2 --native-buffers`: the console's
MUBUF/MTBUF loads and stores and `s_buffer_load` on its own V# (base moved by `heap_base`), so bounds, stride, swizzle
and format conversion are the hardware's. A scalar load is reorderable: it does not see a vector store of the same
dispatch (no title shader expects it to; none has `s_dcache_inv`), which the GPU suite's cs_smem_sconst_off and
cs_smem_soffset_imm do.

## Build

`bootytrap-aco-precise.patch` keeps ACO from folding an f32 FMA and the f16 conversion of its result into one
`v_fma_mixlo_f16` when either is precise (SPIR-V NoContraction): the console rounds twice there, and the fused form
rounds once (`tools/native_calibrate.py`, "cvt -> fma -> cvt").

`bootytrap-capture-replay-low-va.patch` lets explicitly capture-replay sparse buffers reserve the exact low or high VA
they request. It uses a separate libdrm VA manager for required addresses and avoids RADV's bit-46 sparse alias for
these fully bound replay buffers. Normal game buffers do not request capture-replay addresses and keep the regular
allocator and sparse-residency behavior.

```sh
tar xf mesa-26.2.7.tar.xz && cd mesa-26.2.7
patch -p1 < .../patches/mesa/0001-radv-console-layout-images-in-a-buffer.patch
patch -p1 < .../patches/mesa/bootytrap-bvh.patch
patch -p1 < .../patches/mesa/bootytrap-raw-descriptors.patch
patch -p1 < .../patches/mesa/bootytrap-aco-precise.patch
patch -p1 < .../patches/mesa/bootytrap-mesh-index.patch
patch -p1 < .../patches/mesa/bootytrap-capture-replay-low-va.patch
meson setup build --prefix=<work>/radv/install -Dbuildtype=release -Dvulkan-drivers=amd -Dgallium-drivers= \
  -Dplatforms=x11,wayland -Dllvm=disabled -Dvideo-codecs= -Dglx=disabled -Degl=disabled -Dgbm=disabled \
  -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dvulkan-layers= -Dtools=
ninja -C build install
```

Runs then take `VK_ICD_FILENAMES=<work>/radv/install/share/vulkan/icd.d/radeon_icd.x86_64.json`. The driver's
shader caches are keyed by its build, so the first boot with it compiles every pipeline again.
