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

`video.uiOverlay` and `video.uiResolution` are not settings: every apply sets the title's UI plane. Below 2160 lines
the title draws its interface into a plane of its own at the 2160-line size of the output's aspect (2560x1440 ->
3840x2160; the size is the first apply's, the plane's back buffers are made once), and the presenter
(`d3d12/xs/xbox_present.cpp`) stretches the present's second plane over the picture, blended premultiplied; at 2160
lines and up the plane is off and the interface is drawn into the picture. So the interface keeps the console's
proportions at any output size. `[game]` refuses both keys and they are never written back.

This replaces serving a hand-edited presets.zmt (`presets-custom.xml` through `BOOTYTRAP_FILE_REPLACE`): the game reads
its own presets, and `[game]` holds only what differs.

## Which settings do something

The title reads its live settings through `settings_current_system` (RVA 0x504C1B0, the current block's system part,
80 callers) and the graphics apply. A dataflow scan of those (the pointer and its copies, into callees two deep; the
scan and its result are kept with the parser tree as `system_reads.{py,tsv}`) finds 78 system fields read. Nothing
reads these: `graphics.graphicsQualityPreset`, `textureQuality`, `volumetricsQuality`, `waterQuality`, the two unnamed
graphics members at +0x48/+0x4C, and in `advancedGraphics` `grassLod`, `hairGpuMemoryBudget`,
`pedMaxTextureQuality`, `POMQuality`, `rtLODLightShadows`, `scatteringVolumeQuality`, `shadowLongShadows`,
`sharpenIntensity`, `ssroSampleCount`, `terrainShadowQuality`, `waterReflectionSSR`, `waterSurfaceWaveSimQuality`,
`mapMSAA`, `asyncComputeEnabled`, `transferQueuesEnabled`; `hdr`, `ai.*`, `audio.*` and `population.*` only go into a
whole-part copy registered through a data table (0x143356B80), no gameplay code. A static scan can miss a read that
bypasses the getter: a run that changes one of them is the last word. These are not written back to `settings.toml`
and not offered in the Settings screen.

## Settings screen

The title's Settings app builds its tabs in `settings_page_build_tabs` (0x1423A5590) through `settings_page_add_tab`
(0x1423A5790: id, name hash, page id, layout; the tab bar shows the text of the page id). When a tab opens, its rows
come from a walk over the block's parser members: a member is taken when its attribute object (member +8 -> description,
whose first qword is the object; vtable has/get/third) answers the tab attribute with the tab's id, goes into the section
its section attribute names, and gets the row kind its type gives (bool switch, enum choice, number slider with the
integer range attributes). The Graphics tab (id `joaat("Graphics")`, page 0x9A46CDB1) exists in the title's data, 19
members name it, but the console build never adds it.

`runtime/core/settings_menu.cpp` adds Video (ours, `joaat("Video")`) and Graphics before Controls, through the title's
adder, and hooks the walk's per-member callback (0x14239DEB0): for each member it places, decided by the value's offset
in the page's edited block (so `resolutionFullscreen` and `uiResolution`, which share their member descriptions, are
told apart), the description points at an attribute object of ours while the title decides and makes the row, then back
at its own (the descriptions are packed records in the image's read-only data: a page holding one is made writable the
first time). Ours answers the tab and the section (and an integer range where a member has none) and passes every other
attribute to the member's own object. Video: resolution, frame rate limit, vSync, triple buffering, FSR quality, scaling
mode. Graphics: the title's members less those nothing reads, plus the read `advancedGraphics` members and
`physics.quality` in an "Advanced" section. A change is committed when the Settings screen closes (`settings_page_close`
-> `settings_mgr_set`); `settings_needs_restart` (0x1422448C0) sends resolution, refresh, vSync, triple buffering, TAA, FSR,
most graphics qualities, HDR and about 17 advanced members through the title's in-process reset (applied by
`settings_mgr_apply_restart_pending`, manager vtable +0xA8), the rest apply at the next update.

The console build's text tables have no strings for these rows (test30: every Graphics row blank). settings_menu also
answers each placed member's label attribute with an id of its own (`joaat("bootytrap.label.<member>")`) and hooks
the title's one text find (`0x1437580D0(&table, hash, exact, handle)`, which TheText's lookup and the UI's text handles
both end in): for one of its ids it returns an entry whose vtable +8 writes the string at record +0x18, and points a
handle at the "any table" id (global 0x14AB444D8) so the handle does not read back empty. Labels are the member names
in words, a few set by hand; section and page ids get "Video", "Graphics", "Advanced" (Video and Advanced answered with the title's own texts 0x25DAFF82 and 0x87104D67, found in the pt-BR text dump, so they follow the game's language; ours if the title's are missing; Graphics and the row labels have no title text and stay English) (the tab bar may not take its
names through the find).

Number rows read their range whenever they update, from the attributes of their kind (u32: 0x1498D4AC0/AC4/AD0 min,
max, step; i32 and enum: 0x1498D4AB8/ABC/AD4; float: 0x1498D4AC8/ACC), so a range of ours stays on the member's
description for good, in an object in front of the member's own. A number row also looks up a text for its value, with
the value as the text id: the resolution picker uses that. Its row is the width member's, pointed at a value of ours
that steps through the display's fullscreen sizes (SDL, largest first; the common 16:9 sizes up to native when the
display reports fewer than three, as Wayland does), each value `0x42540000 + mode` and each served as "2560 x 1440";
`settings_page_value_changed` (0x1423A7A20) writes the chosen width and height into the page's edited block and goes on
as for a width change.

Choice rows name their values the same way: the row's value is one of ours (place i's choice j is `0x42600000 + i *
0x100 + j`, also its text id) and the value-changed hook writes the chosen value into the member (a value the list does
not name, the block's current one, is added as a number). An enum row cannot do this: it shows only "n / count"
(0x1423A3770 publishes value, index and count) and re-reads its member's type on every update (0x140592930), so the
render scale (`advancedGraphics.scalingMode`) is offered on the height's row, a u32 row the picker leaves unused, and
its own row comes off the tab. What the choices mean, from the game's code:

- Frame Rate Limit: the game paces to the limit when it is not 0 (0x142241FD0); at 0 ("Auto") to the display's refresh
  rate divided by `vSync`, and to 30 FPS when `vSync` is 0 or the refresh rate is unknown. There is no unlimited.
- VSync: a swap interval: Off, On (every refresh), Half Refresh Rate (2).
- FSR: read as zero or not; On keeps a non-zero value, or writes the stock 2.
- Render Scale: every render size request goes through the platform's upscaler (0x1407E92F0; Series X: kind 6 at
  0x147B99040), which renders at the output size times its scale +0x90, clamped to 0.2..1.0 (0x1407E9440). The title's
  update (0x1428F1E70) fixes that scale at 2/3 on Series X (0x141FB4300; 1 on Series S), so `scalingMode` never reached
  the render size: 1440 lines rendered at 960 and were upscaled. `core/title_settings.cpp` hooks the update and sets the
  scale to the mode's fraction (0x143E3FBF0: `Mode1o2` 50% ... `Mode1o1` 100%); a change goes through the title's reset
  (`settings_needs_restart` compares `scalingMode`). The menu's row is a stepped slider over the modes from 50% to 100% (the modes above 1 do
  not render larger): its value is the percentage, a step goes to the next mode in its direction, and the value-changed
  hook writes the mode.
- Decoration Resolution Shift: a right shift of 2048 (and 300, 50, 25) for some render targets (0x141DBDD70), range
  0..3; a negative shift is masked to 31 and makes the targets 0 wide.

A row's template follows its kind attribute (0x1498D5378: a kind byte and a word, read by the row base 0x1423A4E10),
or its member's type without one: floats get the slider (0x80F3187A), integers the stepper that shows "n / count"
(test62: water reflection resolution 385 / 1921). The game's own integer sliders (camera sensitivities) answer kind 1,
word 0, and so do ours for the Advanced integer settings (texture upgrades per frame, vehicle HD count, water
reflection resolution, lens flare divisor, decoration resolution shift). The title's data gives two quality enums the slider,
`bvhQuality` and `waterSimulationQuality`, which then show no value (test64): ours answer kind 2 with the word
the row maker gives quality rows (0xFF1C2A78), the stepper every other quality row has. `graphics.waterQuality`, which
nothing reads, is tagged for the Graphics tab too and comes off it (it showed unnamed, its value Custom past its range).

Value names of the quality rows: the row maker writes a value-name list id at row +0x58 (0xFF1C2A78 for the quality
enum), after the row base has read the kind attribute, so no attribute changes it; another id written there shows that
list's names (test70). The lists are `platform:/data/ui/loose/valueConversions.zmt` (data.rpf entry 505, PSIN: a
64 KiB zlib chunk and 0x788 bytes stored). 0xFF1C2A78 names all six values: Low 0xD4F738DF, Medium 0x5C989DF7, High
0x9C1CC48D, Ultra 0x50A5E9C8, Custom 0xC7506FEE, Special 0x1A2C3409; the console's text tables have only the first
three. The text find answers Ultra and Custom with the title's own texts of those words (0xA6D3122A, 0x4B6C82F5), and
all three with English where those are missing.

Rows can also have no member of the title's block at all: the walk's callback (0x14239DEB0) reads only the member's
description (`**(member + 8)`, the attribute object; byte 0x1C, the type) and hands the row maker (0x1423A1050) a copy
of the reference `{member, structure, value}`, so a member and description of our own make a real row. `inject_rows`
copies the frame rate limit's (an integer member, so the same row kinds), puts our attribute object first in the copied
description and points the value at our storage, right after the frame rate limit's row: the performance overlay's
Mode, Position, Scale and Background Opacity in a "Performance Overlay" section of the Video tab. Their changes come back
through `settings_page_value_changed` like the other rows of ours and go to the overlay (and `settings.toml`'s
`[overlay]`), never to the block, so the title's commit, restart checks and save do not see them.

Rows of ours also answer the help attribute (0x1498D534C, read by the row base 0x1423A4E10 into row +0x20) with a
text of ours where the setting's effect is known from the code.

The start screen's Triangle ("Account Picker", text 0x52F60F96) opens the Settings app instead: its handler in the start
node's update (0x1427ED654: message 0x069B5B5B -> FUN_14220F510 -> account service 0x143DCC850, result kept as the
node's busy flag) is answered, for that call only (return address 0x1427ED6F6), by launching app 0x72417E17
(settings_menu) through the title's launcher (0x1423098A0) as the pause menu does, with the start screen's app
(boot_flow 0xBAAB6434) as the opener in place of pause_menu (0x01C46AD2) and 0xD174B801 at params +0x18 and returning "not busy". The
prompt reads "Settings" (text 0x52F60F96 answered always, with the title's own `IB_SETTINGS` 0xDA7BC039, the prompt bar's "Settings" in the game's language: the start screen asks again while Settings closes). The Settings screen waits on its background picture (asset
0x0FEC7BA40B8B26DA), which streams through an asset store the title starts only at the session init (0x141DB2820 mode
8 -> 0x14586E500 -> store start 0x14586E550): before that the store's pump (0x1401B2B30, run by the streaming thread)
skips it and the request stays queued (test57: record state 0 for good; in game state 2 within 0.4 s). So the Triangle
calls the title's store start first; it takes the store's lock, starts once per process, needs the store's archive
mounted (0x1498CC2A5), and makes the session init's own call a no-op. The title's last tab (0x5926D505, credits and info) is left
out while the object at 0x1499AA6B8 does not exist (before the game is in session): one of its rows (0x14239F700) asks
a service that reads that object unchecked (0x142F203D0 -> 0x14292E770; test60 crashed there on reaching the tab). larp saw only the prompt bar of a Settings app opened
during the boot's load hold (the loading art over the rest); the start screen comes before that hold.
