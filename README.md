<h1 align="center">
  <img src="assets/logo.png" alt="Bootytrap" width="200">
  <br>
  Bootytrap
</h1>

Bootytrap is a compatibility layer that runs the Xbox Series build of Grand Theft Auto VI on Linux, from your own copy
of the game: the game's x86-64 code runs natively, the console's system software (D3D12 for Xbox, XMem,
DirectStorage, GameInput, audio, saves...) is reimplemented, and its RDNA2 GPU programs are translated to SPIR-V and
run on Vulkan.

This repository contains no game files, keys or executables. Everything the build produces comes from your copy and
stays on your machine.

## What is here

| Folder | What it is |
|---|---|
| [`runtime/`](runtime/README.md) | `bootytrap`: the larp-loader host, the system-software shims and the D3D12-on-Vulkan layer (C++, Rust) |
| `rdna2spirv/` | the RDNA2 to SPIR-V translator, plus `rdc_frame` (capture replay and oracle comparison) (Rust) |
| `launcher/` | builds the runtime and prepares the shaders from your copy of the game (Rust) |
| [`patches/`](patches) | Mesa (RADV), libdrm and RenderDoc patches; Wine/Proton patches for the legacy Wine build |
| [`docs/`](docs/README.md) | design notes and measured behaviour |
| `tools/` | the few scripts of the build and the run/debug workflow (D3D12 stub generator, switch docs, profiling, BVH and hang-dump tools, hardware oracle) |

## Requirements (today)

An AMD RDNA2 GPU on Linux, and:

- Mesa 26.2.7 with the patches in [patches/mesa](patches/mesa/README.md) (console-tiled textures in place, the
  `Bootytrap.AMD` SPIR-V instructions: hardware BVH test, raw descriptors), and libdrm with
  [patches/libdrm](patches/libdrm/README.md);
- `llvm-mc` with the AMDGPU target (the shader disassembly), a Rust toolchain, CMake + Ninja, clang, Python 3;
- for the native runtime: SDL3, liburing, zlib, and Wine's `widl` with its IDL files at build time only (the DXGI
  headers are generated from them; nothing of Wine runs).

`bootytrap` is a native Linux program: [larp-loader](https://github.com/UMCEKO/vesuvite) maps and runs the game's
executable, larp-win32-linux serves the Win32 calls Bootytrap does not, and the rest is Bootytrap's
([docs/native_linux.md](docs/native_linux.md)). No Wine or Proton and no prefix. The Windows build run under patched
Proton (`--wine` below, [patches/wine](patches/wine/README.md), the xwin MSVC SDK) is the legacy path, kept buildable
for now.

Planned: stock-driver fallbacks for every Mesa patch.

## Building

```sh
cargo build --release --manifest-path launcher/Cargo.toml
# the runtime: runtime/build/linux/bootytrap (--wine: runtime/build/windows/bootytrap.exe, the legacy Wine build)
./launcher/target/release/launcher runtime --repo . --jobs 12
# the shaders from your copy: <work>/shaders (about 11 minutes on 12 threads)
./launcher/target/release/launcher shaders --repo . --game <game folder> --work <work folder> \
    --shader-profile raw --jobs 12
```

`setup` does both and saves the settings (`configure` saves them only); later runs need no arguments.

## Running

With the shaders the launcher wrote:

```sh
BOOTYTRAP_SHADERS=<work>/shaders/spirv BOOTYTRAP_WINDOW=1 \
    runtime/build/linux/bootytrap --run <game>/game_scarlett_master.exe --game-dir <game> \
    --overlay <writable folder> --cache <cache folder> --execute
```

`--overlay` takes what the game writes (its game folder stays read-only); without `--execute` it maps the game, binds
every import and lists any that nothing serves. Every `BOOTYTRAP_*` switch is listed in
[docs/switches.md](docs/switches.md).

## Credits

- [vesuvite](https://github.com/UMCEKO/vesuvite) for larp-loader, which maps and runs the game natively, and
  larp-win32-linux, the Win32 layer that serves the calls Bootytrap does not (pinned cargo dependencies of
  `runtime/host`).
- [VIctory](https://github.com/Marvisak/VIctory) for the shader IR the translator is built on
  (`rdna2spirv/vendor/victory-shader`).
- Foxhound for the audio work.
- Leonida, which Bootytrap started from.

Third-party code keeps its own license: libHttpClient's XTaskQueue (`third_party/xtaskqueue`), the `xma` decoder
crate (LGPL-2.1, `third_party/xma`), Mesa, LLVM and SPIRV-Tools. Grand Theft Auto and related names are trademarks of
their owners; this project is not affiliated with or endorsed by them.

Bootytrap is licensed under GPLv3 or later, see [LICENSE](LICENSE).
