// Layout from the game's TOC view (game_scarlett_master.exe 1.0.2.1): FUN_14087aff0 computes the main block,
// FUN_14087b0f0 the second block, FUN_14087aec0 picks where the second block lives. Header fields used:
//   +0x08 u32  second block offset         +0x1A u16  directory entries      +0x1C u32  blob size
//   +0x20 u16  columns                     +0x22 u16  columns in the second block
//   +0x24 u32  entries (files)             +0x2C u8   row index width (1, 2 or 4)
//   +0x2D bit0 16-byte alignment (else 4 / 8)
//
// Main block, from 0x40:
//   directory   {u32 tag, u32 offset} x (+0x1A); offsets are into the blob
//   blob        (+0x1C) bytes; seen: tags 1 and 5 = {u32 id, u16 len, data[len], u16 0}, tag 6 = u16 1, u16 1,
//               256 bytes, tag 0x10009 = the rest
//   columns     0x18-byte descriptors x (+0x20): u64 attribute hash (FUN_1428cd240 matches it linearly),
//               u32 +0x0C data offset, u16 +0x10 cell stride (FUN_1455b2600)
//   row index   entries x main columns cells of (+0x2C) bytes, row-major (cell = entry * ncols + column);
//               all-ones = the entry has no value in that column (FUN_144db6600)
//   cell data   from here to the second block; a cell = data + offset + stride * row
// Second block, at +0x08: the row index of the last (+0x22) columns, then their cell data (same rules).
//
// Packfile_FindEntryByPath (0x145305880) consumes the virtual mount prefix. It removes the final suffix only
// if ExtensionToId (0x14056ee50) recognizes it. The path hash uses ASCII lowercase and maps backslash to slash.
// 0xb7076b6245d35fb5: JOAAT32 (0x144fc21d0). 0x73bcb72dce74f11f: MurmurHash3 x64_128 first word (0x144f66de0).
// Entry locators, in order (0x1400c6950): 0xba180afb232d1b4b u32 offset at +0xC, extension ID at +0x10;
// 0x33f70dfaf2c50989 low 40-bit offset, extension ID at +5; 0x4eaa16dd829995bc u32 offset at +4,
// extension ID at +0xE. Offsets are in 16-byte units. See tools/rpf9/match_toc_paths.py.

#pragma description RPF9 header plus decrypted TOC: directory, blob, columns, row index, cell data
#pragma endian little
#pragma magic [ 39 46 50 52 ] @ 0x00

import std.mem;
import std.sys;
import std.string;

fn align_up(u64 value, u64 alignment) {
    return (value + alignment - 1) / alignment * alignment;
};

// `fn` bodies can only compute values / control flow; they cannot emit
// pattern fields. So alignment padding has to be written inline in each
// struct body as `padding[pad_to(alignment)];` instead of being a
// freestanding statement — this helper just returns the gap size.
fn pad_to(u64 alignment) {
    return align_up($, alignment) - $;
};

struct Header {
    char magic[4];
    u32 data_offset;
    u32 second_block_offset;
    u32 trailer_size;
    u64 u64_10;
    u16 u16_18;
    u16 directory_count;
    u32 blob_size;
    u16 column_count;
    u16 second_block_columns;
    u32 entry_count;
    u32 u32_28;
    u8 row_index_width [[comment("1, 2, or 4 bytes per row-index cell")]];
    u8 flags_2d [[comment("bit 0: 16-byte alignment, else 4/8-byte")]];
    u8 metadata_selector;
    u8 u8_2f;
    u32 secondary_blob_tail_size;
    padding[12];
} [[static]];

struct DirEntry {
    u32 tag;
    u32 offset [[comment("into the blob")]];
};

fn format_attribute(u64 a) {
    if (a == 0xb7076b6245d35fb5) return "path hash (JOAAT32)";
    if (a == 0x73bcb72dce74f11f) return "path hash (Murmur64)";
    if (a == 0xba180afb232d1b4b || a == 0x33f70dfaf2c50989 || a == 0x4eaa16dd829995bc)
        return "file locator (offset and extension ID)";
    if (a == 0xcbb68ff7b7078db7) return "read by FUN_144f60ab0";
    return std::format("0x{:016X}", a);
};

struct Column {
    u64 attribute [[format("format_attribute")]];
    u32 u32_08;
    u32 data_offset [[comment("from the cell data of its block")]];
    u16 stride;
    u8 bytes_12[6];
};

struct RowIndex<auto Width, auto Count> {
    if (Width == 1)      u8  cells[Count];
    else if (Width == 2) u16 cells[Count];
    else                 u32 cells[Count];
};

// One block's worth of {row index, cell data}, parameterised so the main
// block and the second block share one definition instead of duplicating
// the layout logic twice.
struct Block<auto ColumnCount, auto RowWidth, auto EntryCount, auto BlockEnd> {
    RowIndex<RowWidth, ColumnCount * EntryCount> row_index;
    padding[pad_to(8)];

    u64 cells_start = $;
    std::assert(cells_start <= BlockEnd, "row index ran past this block's end");
    u8 cells[BlockEnd - cells_start];
};

struct Rpf9Toc {
    Header header;
    std::assert(header.data_offset <= std::mem::size(), "the file stops before the data offset");
    std::assert(header.row_index_width == 1 || header.row_index_width == 2 || header.row_index_width == 4,
                "unknown row index width");

    bool wide = (header.flags_2d & 1) != 0;
    u8 align = wide ? 16 : 4;

    padding[pad_to(align)];
    DirEntry directory[header.directory_count];

    padding[pad_to(wide ? 16 : 8)];
    u8 blob[header.blob_size];

    padding[pad_to(wide ? 16 : 8)];
    Column columns[header.column_count];

    padding[pad_to(header.row_index_width)];
    u32 main_columns = header.column_count - header.second_block_columns;
    Block<main_columns, header.row_index_width, header.entry_count, header.second_block_offset> main_block;

    // The second block isn't necessarily contiguous with the first, so this
    // is the one place a seek is actually required rather than optional.
    // Assigning to $ moves the cursor directly; there's no std::mem::seek.
    $ = align_up(header.second_block_offset, header.row_index_width);
    Block<header.second_block_columns, header.row_index_width, header.entry_count, header.data_offset>
    second_block;
};

Rpf9Toc toc @ 0x00;
