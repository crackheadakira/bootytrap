<h1 align="center">
  <img src="assets/logo.png" alt="Bootytrap" width="200">
  <br>
  Bootytrap
</h1>

Bootytrap is a compatibility layer designed for AMD+AMD systems on Linux. It runs the Xbox Series build of Grand Theft
Auto VI from your own copy of the game: the game's x86-64 code runs natively, the console's system software is
reimplemented, and its RDNA2 GPU programs are translated to SPIR-V and run through a patched RADV.

This repository contains no game files, keys or executables. Everything the build produces comes from your copy and
stays on your machine.

## Building and running

You need an AMD CPU and an RDNA2 GPU on Linux, Mesa 26.2.7 with the Bootytrap patches built from
[patches/mesa](patches/mesa/README.md), and your copy of the game on disk. Then:

```sh
python3 -I make_game.py --game <game folder> --work <work folder> --out <output folder> --shader-profile raw
```

`make_game.py --help` lists the stages and options.

## Credits

- [VIctory](https://github.com/Marvisak/VIctory) for the base shader work (`rdna2spirv/vendor/victory-shader`).
- Foxhound for the audio work.
- Leonida for the documents and tools.

Third-party code keeps its own license: rpf9-explorer (`tools/rpf9dump`), libHttpClient's XTaskQueue
(`third_party/xtaskqueue`), Mesa, LLVM and SPIRV-Tools. Grand Theft Auto and related names are trademarks of their
owners; this project is not affiliated with or endorsed by them.

Bootytrap is licensed under GPLv3 or later, see [LICENSE](LICENSE).
