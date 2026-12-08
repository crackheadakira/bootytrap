# TTPF arrays, cubemaps, and 3D volumes

Measured across all 57 retail Xbox Series RDS5 texture pools (1.0.2.1; 357,115 TTPF descriptors,
1,026,833 chunks) via `python -I attic/tools/ttpf_mips.py scan`. The layouts and decoders described
below are implemented in `tools/tex_headers.py` (archived) and `tools/ttpf_mips.py` (archived). No texture bytes, DDS
files, or carved payloads are included; every number below is an aggregate, a descriptor field,
a byte offset, or a validation metric.

## Outcome

| | Records |
|---|---:|
| TTPF descriptors scanned | 357,115 |
| multi-slice descriptors (`dimension != 1` or `depth > 1`) | 697 |
| 2D arrays (`dimension = 1`, `depth > 1`, `mode = 1`) | 127 |
| cubemaps (`dimension = 2`, `depth = 6`, `mode = 18/20/22/24`) | 567 |
| 3D volumes (`dimension = 3`, `depth > 1`, `mode = 2`, `mips = 1`) | 3 |
| **layout-validated (byte-exact span)** | **697 / 697 (0 mismatches)** |
| **complete / partial / skipped (zlib/raw only)** | **690 / 4 / 3** |
| **complete / partial / skipped (with BCPack BC1/BC3/BC4/BC5)** | **694 / 3 / 0** |
| **43-bit `(meta, extra)` chunk-page metadata validated** | **357,115 / 357,115 (0 failures)** |

All 697 multi-slice descriptors — the 678 formerly flagged as arrays/volumes plus the 19
two-slice 2D arrays formerly miscounted as unknown-format 2D records — have exact, validated
layouts and DX10 DDS export support (`Texture2DArray`, `TextureCube`, and float16 `Texture3D`)
in `tools/ttpf_mips.py` (archived).

## Descriptor word `b` bitfields

The 16-byte ETPF descriptor record is decoded by `parse_etpf_texture_record` in
`tools/tex_headers.py` (archived). Word `b` packs five fields:

| Field | Expression | Bits | Meaning |
|---|---|---:|---|
| `non_tail` | `b & 7` | 0..2 (3) | streaming snapshot count (cubemaps) / non-tail mip count |
| `format` | `(b >> 3) & 0x7F` | 3..9 (7) | DXGI format ID (`0..127`) |
| `depth` | `((b >> 10) & 0x7FF) + 1` | 10..20 (11) | slice count, face count (`6`), or volume depth |
| `dimension` | `(b >> 21) & 3` | 21..22 (2) | `1` = 2D / 2D array, `2` = cubemap, `3` = 3D volume |
| `mode` | `b >> 23` | 23..31 (9) | low flag bit plus 4-bit Gfx10 tile mode `(mode >> 1) & 0xF` |

### Why the earlier reading saw `format >= 128` and halved depths

An earlier reading took 8 bits for `format` (`(b >> 3) & 0xFF`) and started `depth` at bit 11,
which stole bit 10 (bit 0 of `depth - 1`). Whenever the true `depth` was even (`depth - 1` odd,
bit 10 = `1`), `format` gained `+128` and `depth` was halved:

- **19 two-slice 2D arrays** (`depth = 2`, `depth - 1 = 1`) appeared as `depth = 1` with raw
  formats `156/199/211/226` (`28/71/83/98 | 0x80`).
- **99 three-slice 2D arrays** (`depth = 3`, `depth - 1 = 2`) appeared as `depth = 2` with low
  formats (`28/71/83`) and "3 chains".
- **9 even-depth 2D arrays** (`depth` in `{8, 16, 32, 48, 64}`) appeared as `depth` in
  `{4, 8, 16, 24, 32}` with `format >= 128` and `2 * depth` chains.
- **567 cubemaps** (`depth = 6`, `depth - 1 = 5`) appeared as `depth = 3` with `format >= 128`.
- **3 volumes** (`depth = 8` or `32`) appeared as `depth = 4` or `16` with `format >= 128`.

With the 7-bit `format` and 11-bit `depth` fields, every multi-slice descriptor carries a valid
DXGI format ID in `0..127` and its true slice/face/depth count.

The observed `(mode >> 1) & 0xF` tile modes partition the 697 multi-slice descriptors cleanly:

| `(mode >> 1) & 0xF` | `mode` | Shape | Records |
|---:|---:|---|---:|
| 0 | 1 | 2D array (`dimension = 1`, `depth` in `{2, 3, 8, 16, 32, 48, 64}`) | 127 |
| 1 | 2 | 3D volume (`dimension = 3`, `depth` in `{8, 32}`, `mips = 1`) | 3 |
| 9 | 18 | cubemap (`dimension = 2`, `depth = 6`, `non_tail = 0`) | 90 |
| 10 | 20 | cubemap (`dimension = 2`, `depth = 6`, `non_tail = 1`) | 75 |
| 11 | 22 | cubemap (`dimension = 2`, `depth = 6`, `non_tail = 2`) | 122 |
| 12 | 24 | cubemap (`dimension = 2`, `depth = 6`, `non_tail = 3`) | 280 |

## 2D arrays (`dimension = 1`, `depth > 1`, `mode = 1`) — 127 records

### Layout

Implemented in `array_surface_layout` (`tools/tex_headers.py` (archived)):

- Tile mode is `SW_64KB_D` (64 KiB tiles), in **mip-major** order.
- Total allocation span is exact `depth * single_slice_size` (127 / 127 byte-exact, 0
  mismatches).
- When `first_tail < mips`, the packed mip tail sits at offset `0` and occupies `depth * 65536`
  bytes, with slice `s` at `s * 65536`.
- Standalone mips follow from `first_tail - 1` down to `0`. Each standalone mip occupies
  `depth * region` bytes, with slice `s` at `mip_offset + s * region`.

## Cubemaps (`dimension = 2`, `depth = 6`, `mode = 18 + 2 * non_tail`) — 567 records

### Layout

Implemented in `cubemap_surface_layout` (`tools/tex_headers.py` (archived)):

- Each cubemap stores `non_tail + 1` self-contained full-mip cubemap snapshots back-to-back in
  the RDS5 chunk stream. Earlier chunks hold lower-resolution streaming snapshots.
- The **final chunk** holds the full-resolution 6-face cubemap in **slice-major `SW_4KB_S`**
  order: face `f` (`0..5`) starts at `data_offset + f * face_size`.
- When `non_tail > 0` and `6 * face_size >= 36 * 4096`, the final chunk is zero-padded to a
  64 KiB boundary; otherwise its size is exact `6 * face_size`.
- All 567 cubemap spans are byte-exact (567 / 567, 0 mismatches), and **567 / 567 are 100%
  zlib/raw (0 BCPack)**.

| `mode` | `non_tail` | Tile mode | Snapshots | Records |
|---:|---:|---:|---:|---:|
| 18 | 0 | 9 | 1 | 90 |
| 20 | 1 | 10 | 2 | 75 |
| 22 | 2 | 11 | 3 | 122 |
| 24 | 3 | 12 | 4 | 280 |
| **Total** | | | | **567** |

An earlier note mistakenly argued that 512×512 mode-24 cubemaps could not fit six full faces
because it overcounted BC7 and BC1 top-mip sizes by 4×. A 512×512 BC7 top mip is
`128 * 128 * 16 = 262,144` bytes (not `1,048,576`), and a 512×512 BC1 top mip is
`128 * 128 * 8 = 131,072` bytes (not `524,288`). Six full 512×512 BC7 mip chains take
`6 * 352,256 = 2,113,536` bytes (padded to `2,162,688` bytes = 528 4 KiB pages) plus `835,584`
bytes of earlier snapshots, totaling `2,998,272` bytes exact.

## 3D volumes (`dimension = 3`, `depth > 1`, `mode = 2`, `mips = 1`) — 3 records

### Layout

Implemented in `volume_surface_layout` (`tools/tex_headers.py` (archived)) and `detile_volume`
(`tools/ttpf_mips.py` (archived)):

- Standard AMD Gfx10 3D `SW_4KB_S` micro-tiling with a single mip level (`mips = 1`).
- **3 / 3 are 100% zlib/raw (0 BCPack)** and **3 / 3 match their allocation spans byte-exact**.

## 43-bit `(meta, extra)` streaming chunk-page metadata

Decoded by `decode_etpf_chunk_pages` and `etpf_streaming_padding` in `tools/tex_headers.py` (archived), and
verified across all **357,115 / 357,115** descriptors (`chunk_metadata_ok = 357,115`,
`chunk_metadata_fail = 0`):

- Combine `val43 = (extra << 11) | meta`.
- The low 20 bits pack up to four zero-terminated 5-bit chunk page-count codes (in 4 KiB pages):

| Code | Pages | Code | Pages | Code | Pages |
|---:|---:|---:|---:|---:|---:|
| 1..8 | 1..8 | 14 | 48 | 23 | 96 |
| 10 | 12 | 15 | 64 | 24 | 144 |
| 11 | 16 | 16 | 128 | 26 | 272 |
| 12 | 24 | 21 | 18 | 27 | 384 |
| 13 | 32 | 22 | 80 | 28 | 528 |

- Bits `9..18` of `extra` are always `0`.
- The upper bits `extra >> 19` encode `(align_group, pad_pages) = ((extra >> 19) & 3, extra >> 21)`
  for `non_tail == 3` compact 2D textures:
  - `align_group == 1`: `pages[0] + pad_pages == 16`
  - `align_group == 2`: `pages[0] + pages[1] + pad_pages == 16`
  - `align_group == 3`: `pages[0] + pages[1] + pad_pages == 8`
  - `0` for cubemaps and `non_tail == 1`.
