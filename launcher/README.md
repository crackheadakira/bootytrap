# Launcher

This Cargo project builds a terminal frontend and exposes the same operations
through the `launcher_core` Rust library for a GTK frontend.

From the repository root, initialize the configuration and run both stages:

```sh
cargo run --manifest-path launcher/Cargo.toml -- setup \
  --game /path/to/game --work /path/to/work --shader-profile raw --jobs 6
```

Later runs can use `setup`, `runtime`, or `shaders` without repeating those
arguments. Use `configure` to save settings without building. The config
defaults to `$XDG_CONFIG_HOME/bootytrap-launcher/config.json` (or
`~/.config/bootytrap-launcher/config.json` on Linux). Set
`BOOTYTRAP_LAUNCHER_CONFIG` to use a different file.

The runtime stage configures a fresh Ninja build using CMake, then builds
`bootytrap` and `bootytrap_tls_host`. It reuses existing configured directories.
On Linux it uses the repository's Windows cross toolchain and looks for
the xwin SDK in `XWIN_DIR` or `~/.local/share/xwin-sdk`.

The shader stage carves the archive and executable in Rust and calls the
`rdna2spirv` batch library directly. It still invokes the individual Python
tools for FSSM unpacking, disassembly, BVH/FSPX extraction and SPIR-V stubs.
It does not invoke `make_game.py`.

The first launcher build prepares and validates a new shader tree in a staging
directory. It keeps existing outputs in a `.launcher-previous-*` directory
when migrating an old work folder. Subsequent builds reuse matching outputs.
Allow disk space for both trees during the first build.

Installing a toolchain, patching RADV and Proton, and launching the game are
outside the current setup implementation.
