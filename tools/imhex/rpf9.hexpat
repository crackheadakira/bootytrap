// ImHex pattern for the header of an RPF9 archive.
//
// The header is 0x40 bytes: in all 22 RPF9 archives of the 1.0.2.1 package the words up to 0x33 are plain (constants
// or small values), 0x34..0x3F is zero, and the opaque table of contents starts at 0x40. Only measured fields are
// named (docs/rpf.md "What is readable"); the others are named by offset, with the values observed in the 22:
//   0x00  "9FPR"        RPF9 stored little-endian
//   0x04  data offset   u32, where the data area (zlib streams laid end to end) starts
//   0x08  u32           meaning not established
//   0x0C  trailer size  u32, the size of the block that ends the file (docs/rpf.md, The trailer at EOF)
//   0x10  u64           different in every archive
//   0x18  u32           0x00047A00 in all 22
//   0x1C  u32           0x150 in all 22
//   0x20  u16           3 to 7
//   0x22  u16           1 in all 22
//   0x24  u32           2 to 0x81E
//   0x28  u32           one of four values
//   0x2C  u8[4]         01 or 02, then 0F 09 00
//   0x30  u32           0x10 in all 22
//   0x34  u8[12]        zero
// From 0x40 to the data offset is the table of contents. It is encrypted/packed: this pattern shows it as opaque
// bytes and decodes nothing in it (no keys, no decryption).
//
// This describes the archive's own header at offset 0. Nested RPF9 headers occur inside the data area
// (docs/story.md); their offsets are not covered here.

#pragma description RPF9 archive header, opaque TOC and data area start (docs/rpf.md)
#pragma endian little
#pragma magic [ 39 46 50 52 ] @ 0x00

import std.mem;
import std.sys;

struct Rpf9Header {
    char magic[4] [[comment("\"9FPR\": RPF9 stored little-endian")]];
    u32 data_offset [[comment("start of the data area (docs/rpf.md)")]];
    u32 u32_08 [[comment("meaning not established")]];
    u32 trailer_size [[comment("size of the block at EOF (docs/rpf.md)")]];
    u64 u64_10 [[comment("different in every archive")]];
    u32 u32_18 [[comment("0x00047A00 in all 22 archives")]];
    u32 u32_1c [[comment("0x150 in all 22 archives")]];
    u16 u16_20 [[comment("3 to 7")]];
    u16 u16_22 [[comment("1 in all 22 archives")]];
    u32 u32_24 [[comment("2 to 0x81E")]];
    u32 u32_28 [[comment("one of four values")]];
    u8 bytes_2c[4] [[comment("01 or 02, then 0F 09 00")]];
    u32 u32_30 [[comment("0x10 in all 22 archives")]];
    padding[12];
};

u32 data_offset_probe = std::mem::read_unsigned(0x04, 4);
std::assert(data_offset_probe >= 0x40 && data_offset_probe <= std::mem::size(), "the data offset is outside the file");
Rpf9Header header @ 0x00;
u8 toc[header.data_offset - sizeof(header)] @ sizeof(header)
    [[comment("table of contents: encrypted/packed, not decoded")]];
