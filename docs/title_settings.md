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

## Setting it from settings.toml

`settings.toml`'s `[game]` table sets members by their path in the game's settings XML, without `system.`
(`graphics.taa`, `video.frameRateLimit`, `video.resolutionFullscreen.width`; `profile.*` for the profile part):

    [game]
    graphics.taa = "High"
    video.frameRateLimit = 60

`runtime/core/title_settings.cpp` hooks `frame_settings_mgr_apply` (natively, through the host's verified detour) and
writes every set member into the boot's apply, its first, logging each change (`title settings: video.frameRateLimit:
30 -> 60`). A value the member cannot hold, or a key that is no member, is reported and left to the game. After that
the game owns the values: `settings_mgr_set` (RVA 0x2244BF0), which every later change goes through (the Settings
screen commits when it closes), is hooked too, and each field that differs from the current block is written back into
`[game]`: every `system.*` field, a profile field only when the file already sets it (the game's profile save keeps the
others). The write keeps the rest of the file, comments included, replaces a key where it stands (also under a
`[game.graphics]` style table), appends new keys to `[game]`, and goes through a temporary file and a rename.

Enumerations take a value's name, as the game's XML writes it, or its number. The names come from the game's enum
descriptions (each enumeration member of the parser tree points at one: values, name hashes, and the names as
obfuscated strings); they are matched by case-sensitive joaat against every value the game's preset XML uses
(`enums.tsv`, the generator's third input). The quality enumeration, used by 62 members, is complete: Low, Medium,
High, Ultra, Custom, Special. Values no preset uses keep their number only.

`video.uiResolution` is not a setting: every apply sets it to `video.resolutionFullscreen` (the UI follows the game
resolution), so `[game]` refuses it and it is never written back.

This replaces serving a hand-edited presets.zmt (`presets-custom.xml` through `BOOTYTRAP_FILE_REPLACE`): the game reads
its own presets, and `[game]` holds only what differs.
