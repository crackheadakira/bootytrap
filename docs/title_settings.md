# The title's settings block

GTA VI keeps its settings in one 0x6F8-byte structure: a profile part at +0x10 (controls, audio, gameplay) and a system
part at +0x450 (graphics at +0x460, advanced graphics at +0x4E0, video at +0x628, then AI, audio, population and
physics). `runtime/core/title_settings_block.h` declares it as C++ structs, generated from the game's own parser
metadata, so every member has the game's name, its offset and its type, and a `static_assert` checks each offset.

## Where the layout comes from

`presets.zmt` (data.rpf entry 0x1e4) is an RBF0 parser tree with plain-text member names; the game reads it with its
RAGE parser by member-name hash (case-sensitive joaat). The parser describes the structure (hash `0x35087c61`) in the
executable: per member a name hash, an offset and a type, nested structures and base classes. That description,
decoded once (2026-11-26), is `tree_raw.txt`; `names.txt` holds candidate names (every element name of the game's
settings XML, larp's option keys in camelCase). Both live outside the repository, read from the game:

    python -I tools/gen_title_settings.py <tree_raw.txt> <names.txt> > runtime/core/title_settings_block.h

A member whose hash matches no name keeps its hash (`m_606ae898`). 375 members, 141 in the system part, 114 of those
named; every field `presets-custom.xml` sets is among them but `video.pauseOnFocusLoss`, which the game does not have.

Cross-checks: larp's settings table (larp-linux `crates/larp-game/src/settings.rs`, made by reading the game's code)
puts its fields at the same offsets (`directionalShadowQuality` 0x4A0, `taa` 0x4CC, `motionBlur` 0x56C,
`frameRateLimit` 0x660, `vSync` 0x664, `uiResolution` 0x63C, `resolutionFullscreen` 0x654 ...), and the game's graphics
apply (`FUN_1422434a0`, given the system part) reads the resolution at +0x204/+0x208 and the frame cap at +0x210.

## The settings manager (verified in the executable)

| What | Where | Notes |
|---|---|---|
| `frame_settings_mgr_apply(mgr, block, flag)` | RVA 0x1D70C40, entry `41 57 41 56 41 55 41 54 56 57 55 53` | the only writer of the current block (mgr +0x848); then calls the graphics apply on mgr +0xC98 |
| `update(mgr)`, vtable +0x18 | RVA 0xCAB420 | commits a pending block (flag mgr +0x2488) |
| `needs_update(mgr)`, vtable +0x20 | RVA 0x4F6C90, entry `8B 91 40 08 00 00 B0 01` | asked every frame |
| `set(mgr, block)`, vtable +0x40 | `0x142244bf0` | differs from current: pending block +0xF40 and flag +0x2488, or, for a change that needs a restart, block +0x1638, flag +0x248B and a frame-reset request |

The manager's vtable is at `0x146194CC0`.
