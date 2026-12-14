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

The title reaches the current block through the settings service (global 0x14AAD3CE0): its vtable +0x48 (also called
through service +8, devirtualized to 0x145073A10) returns the block, and `settings_current_system` (RVA 0x504C1B0,
with thunks at 0x143285ED0 and 0x145A2A010) returns its system part. Many callers inline that call. The graphics apply
(`settings_graphics_apply`, 0x1422434A0) takes the system part and passes each value on to the renderer.

The scan (2026-12-13, `reads.py` and `report.py`, kept with the parser tree; the result is `report.tsv`) starts from
every function that touches the service or a getter (283 of them) and the graphics apply. It walks whole function
bodies (bounds from `.pdata`) and follows the pointer through registers, stack slots, `lea`/`add` offsets and direct
calls three deep. Reads by functions that only copy or compare blocks do not count:
- `settings_needs_restart` (0x1422448C0) compares;
- `settings_commit_block` (0x1423A5B40), the manager's apply and `set` copy;
- so do the Settings app's whole-part copies, found as functions whose vector loads cover more than 30 offsets.

Of the 119 graphics, advanced graphics and video members, 89 are read.

Nothing reads these (`kUnread` in `runtime/core/title_settings.cpp`):
- `advancedGraphics`: `asyncComputeEnabled`, `grassLod`, `pedMaxTextureQuality`, `POMQuality`, `rtLODLightShadows`,
  `shadowLongShadows`, `sharpenIntensity`, `ssroSampleCount`, `transferQueuesEnabled`, `waterReflectionSSR`,
  `mapMSAA`, and the unnamed `0x60aa515d`;
- the sharpening the game applies is `profile.display.sharpenIntensity`, read at 0x1404506E0.

These are only copied or compared:
- `graphics`: `graphicsQualityPreset`, `textureQuality`, `volumetricsQuality`, `waterQuality`;
- `anisotropicFiltering` (+0x498, `m_c46ab757` in the header), which `settings_needs_restart` compares;
- `hdrPeakBrightness` and the HDR calibration members around it (+0x474 to +0x48C), which `settings_commit_block`
  copies;
- `advancedGraphics`: `scatteringVolumeQuality`, `terrainShadowQuality`, `0x9f9f7544`, `0x0726d16d`;
- the refresh rate's numerator.

`graphics.hdr`, `hairGpuMemoryBudget` (it sizes the hair GPU buffers, 0x145701E00) and `waterSurfaceWaveSimQuality`
(the water configuration, 0x145B83070) are read. The 12-10 scan missed them.

Read but unnamed:
- the 13 floats at `advancedGraphics` +0x48 to +0x78 (block 0x528 to 0x558) are LOD distance multipliers: the apply
  stores them at 0x147453E20, and 0x144FD0680 scales squared LOD distances by them, per LOD level and object type;
- `video` `0x7c9e4cac`, `0xe6667002` and `0xf4df495e` (a refresh rate's numerator and denominator) look like the
  console's display output, display mode and refresh rate.

"Restart" is a renderer reset in the running game, not a process restart. `settings_mgr_set` keeps such a block in
`restart_pending` and calls slot +0x98 of the reset object at global 0x1475DE450 (vtable 0x1461ECC90), which sets
the flag 0x1475DE420. At the next render-thread sync point (slot +0x80, 0x142473560) the flag runs the registered reset
callbacks (table 0x1475DDC38, 0x20 bytes each) and `Transient_RebuildViews`, and
`settings_mgr_apply_restart_pending` (manager vtable +0xA8, not yet traced to one of those callbacks) applies the
block. `settings_needs_restart` names the
members whose change needs that reset:
- `video`: the display mode, resolution, refresh rate, `vSync` and `tripleBuffered`;
- `graphics`: `taa`, `fsrQuality`, ambient lighting, global illumination, anisotropic filtering, both shadow
  qualities, reflections, mirrors, subsurface scattering, hair, `hdr`;
- `advancedGraphics`: `decorationResolutionShift`, `scalingMode`, `motionBlur`, `terrainQuality`,
  `deepsurfaceQuality`, the volumetrics members, `scatteringVolumeQuality`, `particleLightingQuality`,
  `shadowSoftShadows`, `terrainShadowQuality`, the water lighting and simulation members, `0x9f9f7544`, `0x0726d16d`.

One path is open. 0x143356B80 copies the whole system part (same layout) for its caller. It is slot +0x108 of the
interface at global 0x146B16378 (vtable 0x1463F9CD0), and no code calls that slot near a load of the interface:
scripts may. (The 12-10 notes called it a data-table registration; 0x14AD75AF0 is its `.pdata` entry.) A copy-only
member read through it would be missed, so a run that changes one is the last word.

`kUnread` members are not written back to `settings.toml` and not offered in the Settings screen.

### Which levels differ

A second pass (2026-12-14) follows each read value to what it changes: through the setters the graphics apply calls,
the globals they write, the getters over those and the tables they index. The settings types are applied in the
Ghidra database (`TS_Quality` = Low, Medium, High, Ultra, Custom, Special; `TS_ScalingMode`), with names for the
setters and globals (`Trees_SetQuality`, `g_decalQuality` and so on). Tooling, in the parser tree next to `reads.py`:
- `deps.py`: where each setting goes, and whether code that reads it can run (calls, pointers in data, `lea`);
- `ghidra_mcp.py` and `decompile_all.py`: the readers decompiled into `decomp/` through the Ghidra MCP server;
- `sweep.py`: per setting, the lines of those readers that use it (`sweep/<setting>.txt`).

Every function that reads a setting, or a global the apply leaves it in, can run: it is called, jumped to, pointed to
from data, or its address is taken with `lea` (registered as a callback). Not one setting is dead that way, so the
question is which levels differ.

All four levels differ:
- `graphics`:
  - `directionalShadowQuality`: map size 1536, 1280, 2048, 4096 (0x1463DEFF8, through 0x141CE8BB0); Low is larger
    than Medium;
  - `globalIlluminationQuality`: presets of 0x100 bytes at 0x146B4D760, each pair differing in 20 to 44 dwords;
  - `hairQuality`: -1, 0, 1, 1.25 (0x14633DEAC), and a flag set at Ultra only;
  - `localShadowQuality`: map size 384, 512, 512, 1024 (0x1463DEF88); High is set apart by tests above Medium and
    above High, and Ultra by its own flag;
  - `mirrorQuality`: rows of 7 values at 0x1468BEC10 (scale 0.5, 0.75, 1, 1; the other fields differ at every level);
  - `tessellation`: a branch per level in `Tessellation_SetQuality`;
- `advancedGraphics`:
  - `bvhQuality`: a case per level in 0x145C137B0;
  - `deepsurfaceQuality`: pairs 0.5/0.25, 0.5/0.5, 1/1, 2/2 (0x1465223C0, 0x1465223D0);
  - `hairSimulationQuality`: step counts 40, 80, 100, 120 and 6, 7, 8, 10;
  - `shadowSoftShadows`: 2, 7, 11, 12;
  - `textureStreamingQuality`: `TexStream_SetQuality` sets about 20 flags, apart for 0, 1, 2 and 3;
  - `treeQuality`: 0.075, 0.075, 0.225, 0.3 and 1, 1, 1.5, 2 (`Trees_SetQuality`), 0.1, 0.4, 1, 1
    (`Trees_SetQualityB`), and a flag above Low;
  - `waterTessellationQuality`, `waterSimulationQuality`, `waterSurfaceWaveSimQuality`, `volumetricsLightingQuality`,
    `volumetricsRaymarchQuality` (below);
- `ambientLightingQuality` (its table, below).

Fewer levels than the menu offers:
- two (Low, and the rest): `lightingQuality`, `reflectionQuality`, `alphaTransmission`, `rtDirectionalShadows`,
  `rtLocalShadows`, `shadowGrassShadows`, `waterLightingQuality`, `particleLightingQuality` (its table, below);
- two (Low and Medium, High and Ultra): `subsurfaceScatterQuality`, `decalQuality` (High stretches the decal distance
  by 1.5), `furDisplayQuality`;
- three: `taa` (Low is off, Medium its own mode, High and Ultra the same), `terrainQuality` (clamped to High),
  `imposterQuality` (Low and Medium the same), `particleQuality`'s effect lists (`_lo`, the default, `_hi` from High
  on; taken once, at startup);
- `fsrQuality`: the upscaler apply only tests it against 0.

Live, without levels to compare:
- values: `gamma` (brightness 1.6 + gamma × 0.0533), `lodScale`, `smallCullThreshold`, `maxTexUpgradesPerFrame`,
  `lensFlaresScreenResDivExponent`, `motionBlurLimit`, `motionBlurScale`, `decorationResolutionShift`,
  `vehicleLodBias`, `manualMipBias`, `worldHeightShadowQuality` and `directionalScreenSpaceShadowQuality` (both 0 to 1,
  blending about ten parameters), `waterReflectionResX` and `waterReflectionResY`;
- switches: `damageModelsEnabled`, `motionBlur`, `rtDynamicShadows`, `shadowAlphaTintedShadows`,
  `shadowParticleShadows`, `sharpenEnabled`, `treeTessellationEnabled`, `vrsEnabled`,
  `volumetricsRaymarchResolutionUnclamped`;
- read, levels not followed: `shadowAlphaShadowQuality` (a resolution shift, 0x14328F660), `hairGpuMemoryBudget`
  (buffer sizes, 0x140CBD480 and 0x140CBD460), `pedPropMaxTextureQuality` (one reader, 0x142789F70),
  `timecycleQuality` (one reader, 0x1452A9E6B).

`graphics.textureQuality`, `volumetricsQuality` and `waterQuality` have no reader past the copies: they are group
settings, which the game's own menu probably expands into the advanced members. They do nothing written alone.

What else writes the apply's globals:
- startup defaults, before the apply: ambient lighting Medium (`AmbientLighting_StaticInit`), `lodScale` 1.0
  (`LodScale_StaticInit`), particles (`Particles_StaticInit`);
- `g_treeQualityParamA` is also set from a tunable (hash 0xB6698708) in `Trees_LoadTunables`, 0x1457816B0; whether
  that runs before or after the apply is not known.

The apply's copy of `deepsurfaceQuality` (`g_deepsurfaceQualityCopy`) goes in a circle: its only readers pass it back
to `Tessellation_SetQuality`, which only stores it. The setting works through its direct readers,
`DeepSurface_ApplyQuality` (0x1457DB5E0) and 0x1415EA180.

In the Ghidra database, 11 functions the block reaches through a call take `TS_System *` (0x140CC38A0, 0x145701E00,
0x145B83070 and others), so their reads show as members.

Some level tables are `.data` with no file bytes. Static code fills them about 15 s into a run and they do not change
after (`BOOTYTRAP_SETTINGS_TABLES=1`, `runtime/diag/settings_tables.cpp`, run 2026-12-14):
- `ambientLightingQuality` (0x1487674B8): four distinct rows;
- `volumetricsRaymarchQuality` (0x148420C40) and `volumetricsLightingQuality` (0x148420D80, 0x200 to 0x800 first):
  four distinct rows each;
- `terrainQuality` (0x1484DB710): three distinct rows, Ultra clamped to High;
- `particleLightingQuality` (0x14A924774, 0x2C per level): Low differs, and Medium, High and Ultra hold the same
  values in every field the readers use (0x144E6BF80, 0x14578A760), so two levels;
- `particleQuality` (0x14A9246F8): each row holds its own level number.

Water, followed from the configuration 0x145B83070 fills (copied to 0x1476B8994):
- `waterSimulationQuality` sizes its grid 64 << (level + 1), 128 to 1024 (0x1406EE020);
- `waterSurfaceWaveSimQuality` sizes its grid 64 << (level + 2), 256 to 2048 (0x145ECD810).

`vehicleMaxTextureQuality`, `vehicleHDCount` and `weaponMaxTextureQuality` go into streaming request configurations of
one type (the texture cap at +0x28): the vehicle one at 0x14908F6D0, the weapon one at 0x14A9E89E8, inside the weapon
requests at 0x14A9E89A8. The streaming code reads them through a pointer, so no read by address shows which levels
differ. `vehicleHDCount` has direct readers (0x1456B5089, 0x14581440E).

### The console presets

`presets.zmt` holds five presets, named by their `videoCardDescription`:

| Key | Preset |
|---|---|
| 0xCAFED00D | PlayStation5 |
| 0xDEADBEEF | Xbox Series S |
| 0xBEEFBABE | Xbox Series X; the only key in the executable, at 0x145B56BD4 |
| 0xCAFEBABE | PlayStation5 Pro |
| 0x7C3F7B63 | SafeMode |

The PlayStation5 and Series X presets differ only in that name. Series S has lower textures: `textureQuality` Medium,
but what applies them is what it sets with it:
- `textureStreamingQuality` Low, which the apply passes to 0x1421F9650;
- vehicle and weapon maximum texture quality, each one step lower;
- `manualMipBias` -1.5.

No code reads `textureQuality` itself, by offset or by its member hash (0x8605863E is only in the parser's
descriptor).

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

Quality rows offer the levels the game tells apart ("Which levels differ"), with a range on the member and a help line:
- Low and High (range 0..2, step 2): lighting, reflections, alpha transmission, both ray traced shadows, grass
  shadows, water lighting, particle lighting, subsurface scattering, decals, fur;
- up to High (0..2): TAA, terrain, particles;
- the title's data gives the float slider (kind 1, float range 0..1) to `alphaTransmission`, `deepsurfaceQuality`,
  `furDisplayQuality`, `hairSimulationQuality`, `imposterQuality` and `weaponMaxTextureQuality`; those rows never
  showed. Ours answer kind 2, the stepper, as for `bvhQuality` and `waterSimulationQuality`, and five of them show now.

Open, parked: `imposterQuality` never shows. The walk visits it, its enum is the quality enum (description 0x146C3812D,
enum at +0x2C = 0x146D70D18, which the row factory 0x1423A1050 handles), its attributes match `deepsurfaceQuality`'s,
which shows, and answering kind 2 or hiding the float range changed nothing. Next: whether the factory returns a row
for it, and if so why the page never binds it.

When its row is made, a level the row does not offer becomes its equal among those offered (`Place::snap`: Medium to
High where only Low differs, Medium to Low and Ultra to High where they pair), which the game draws the same. The
stepper's "n / count" comes from 0x1423A3770 as value - min and max - min, without the step: its two calls of
0x1423A38E0 (index hash 0x3DBCF2F4, count 0x3790F4F2) go through `publish_in_steps`, which divides both by the step on
rows whose range is ours. It finds the range from row +0x40, the member reference (row +0x50 is the enum's type data),
whose +8 is the member's description; its first field is our range object on those rows.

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
