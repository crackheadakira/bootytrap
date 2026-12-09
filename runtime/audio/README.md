# Console audio runtime

Both runtimes link this crate into `bootytrap`: the Windows one (run under Wine) and the
native Linux one. The C++ shim registry routes the existing `AcpHal.dll`, `xapu.dll`, and
`chad.dll` imports to its exports, which use the Win64 calling convention on both
(`extern "win64"`), as the title calls them. XApu's result event is a host event handle:
Windows' through `windows-sys`, natively larp-win32-linux's (`src/host.rs`).

| Import | Emulation |
| --- | --- |
| `xapu.dll` | Stateful mono and stereo Opus decode to 48 kHz float PCM. Per-stream queue limits, result events, resets, frame trimming, and planar output are supported. Decode-and-convert and PCM rate conversion are outside this port. |
| `AcpHal.dll` | APU address translation and SHAPE context allocation. Immediate command completion and registered messages. A worker decodes enabled mono and stereo XMA contexts into PCM16 rings, including input switching, looping, and ring read advancement. Other SHAPE units and flowgraph processing are outside this port. |
| `chad.dll` | XDSP stream lifetime and command status, plus Foxhound's CPU convolution of mono 1,024-frame blocks. Stereo and 512-frame convolution and standalone FFT operations still produce silent output, as in Foxhound. |

The convolution uses Foxhound's impulse-response layout. It applies the GDK
begin/end scale ramp. `BOOTYTRAP_DSP_CONVOLVE=0` disables the CPU convolution.
`BOOTYTRAP_DSP_GAIN` overrides Foxhound's default gain of 2. These shims feed
decoded samples and effect output back to the title. Final mixing and playback
remain the responsibility of the title and its host audio path.

The ABI was checked against the October 2026 Xbox GDK audio reference and
headers, including packed XApu and XDSP commands, IAcpHal slot order and command
IDs, and the SHAPE context sizes and XMA register fields. The SDK is a reference
only. It is not a build dependency.

Run the fixture-free tests with:

```sh
cargo test --manifest-path runtime/audio/Cargo.toml --locked
cmake --build runtime/build/windows --target audio_shims_test
ctest --test-dir runtime/build/windows -R '^audio_shims$' --output-on-failure
```

The Windows runtime build uses the `x86_64-pc-windows-msvc` Rust target. The
C++ smoke test uses Leonida's import registry to exercise the actual Windows ABI
and runs under Wine when using the cross-build toolchain.

## Source attribution

The ACP, XApu, XDSP, convolution, and frame-level XMA implementations were ported
from [Foxhound](https://github.com/readmet3xt-lab/foxhound) at
`7281175102a5c5347380e3fb550962dfe6b73986`, by the Foxhound contributors,
under GPL-3.0. Foxhound's XMA decoder follows FFmpeg's `wmaprodec.c`, under
LGPL-2.1-or-later. The original decoder is copyright 2007 Baptiste Coudurier,
Benjamin Larsson, and Ulion, and 2008–2011 Sascha Sommer and Benjamin Larsson.
The [LGPL license text](../../third_party/xma/COPYING.LGPLv2.1) is included in this
repository. The older `runtime/xma_decoder` crate remains a separate packet-buffer API.
