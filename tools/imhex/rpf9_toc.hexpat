// ImHex pattern for an RPF9 header followed by its decrypted table of contents: the archive's first 0x40 bytes plus
// the decrypted bytes from 0x40 to the data offset, as one file (offsets here are archive offsets):
//   { head -c 64 archive.rpf; cat toc.bin; } > toc_with_header.bin
//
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
// Attributes whose readers were seen: 0xb7076b6245d35fb5 u32 path hash, joaat-style final mix of the path without
// its extension (FUN_145305ee0, FUN_14056ec70); 0xba180afb232d1b4b u32 at +0x0C, 0x33f70dfaf2c50989 low 40 bits,
// 0x4eaa16dd829995bc u32 at +4: an offset in 16-byte units, tried in that order (FUN_1400c6950);
// 0xcbb68ff7b7078db7 u32 (FUN_144f60ab0).

#pragma description RPF9 header plus decrypted TOC: directory, blob, column descriptors, row index, cell data
#pragma endian little
#pragma magic [ 39 46 50 52 ] @ 0x00

import std.mem;
import std.sys;
import std.string;

fn align_up(u64 value, u64 alignment) {
    return (value + alignment - 1) / alignment * alignment;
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
    u8 row_index_width;
    u8 flags_2d [[comment("bit 0: 16-byte alignment")]];
    u8 u8_2e;
    u8 u8_2f;
    u32 u32_30;
    padding[12];
};

Header header @ 0x00;
std::assert(header.data_offset <= std::mem::size(), "the file stops before the data offset");
std::assert(header.row_index_width == 1 || header.row_index_width == 2 || header.row_index_width == 4,
            "unknown row index width");

bool wide = (header.flags_2d & 1) != 0;
u64 dir_start = align_up(0x40, wide ? 16 : 4);
u64 blob_start = align_up(dir_start + header.directory_count * 8, wide ? 16 : 8);
u64 columns_start = align_up(blob_start + header.blob_size, wide ? 16 : 8);
u64 rows_start = align_up(columns_start + header.column_count * 0x18, header.row_index_width);
u32 main_columns = header.column_count - header.second_block_columns;
u64 rows_size = u64(main_columns) * header.entry_count * header.row_index_width;
u64 cells_start = align_up(rows_start + rows_size, 8);
u64 second_rows_start = align_up(header.second_block_offset, header.row_index_width);
u64 second_rows_size = u64(header.second_block_columns) * header.entry_count * header.row_index_width;
u64 second_cells_start = align_up(second_rows_start + second_rows_size, 8);

struct DirEntry {
    u32 tag;
    u32 offset [[comment("into the blob")]];
};

struct Column {
    u64 attribute [[format("format_attribute")]];
    u32 u32_08;
    u32 data_offset [[comment("from the cell data of its block")]];
    u16 stride;
    u8 bytes_12[6];
};

fn format_attribute(u64 a) {
    if (a == 0xb7076b6245d35fb5) return "path hash";
    if (a == 0xba180afb232d1b4b || a == 0x33f70dfaf2c50989 || a == 0x4eaa16dd829995bc) return "offset (16-byte units)";
    if (a == 0xcbb68ff7b7078db7) return "read by FUN_144f60ab0";
    return std::format("0x{:016X}", a);
};

DirEntry directory[header.directory_count] @ dir_start;
u8 blob[header.blob_size] @ blob_start;
Column columns[header.column_count] @ columns_start;

struct RowIndex<auto Width, auto Count> {
    if (Width == 1) u8 cells[Count];
    else if (Width == 2) u16 cells[Count];
    else u32 cells[Count];
};

RowIndex<header.row_index_width, main_columns * header.entry_count> row_index @ rows_start;
RowIndex<header.row_index_width, header.second_block_columns * header.entry_count> second_row_index
    @ second_rows_start;

std::assert(cells_start <= header.second_block_offset && second_cells_start <= header.data_offset,
            "the computed layout runs past a block end");
u8 cells[header.second_block_offset - cells_start] @ cells_start;
u8 second_cells[header.data_offset - second_cells_start] @ second_cells_start;
