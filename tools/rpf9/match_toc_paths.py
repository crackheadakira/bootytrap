#!/usr/bin/env python3
"""Match candidate archive-relative paths against decrypted Scarlett RPF9 TOCs."""

import argparse
import json
import re
import struct
from collections import defaultdict
from pathlib import Path


PATH_HASH32 = 0xB7076B6245D35FB5
PATH_HASH64 = 0x73BCB72DCE74F11F
# Attribute, offset of the extension ID, offset and width of the file offset (16-byte units).
LOCATORS = (
    (0xBA180AFB232D1B4B, 0x10, 0xC, 4),
    (0x33F70DFAF2C50989, 5, 0, 5),
    (0x4EAA16DD829995BC, 0xE, 4, 4),
)
EXTENSIONS = b"rpf zmf zdr zft zdd ztd zbn zbd zpd zbs zsd zmt zsc zcs zdatb zbdr zbdd zbft zvert".split()
EXTENSION_IDS = {
    alias: index
    for index, suffix in enumerate(EXTENSIONS)
    for alias in ((suffix,) if index == 0 else (suffix, b"i" + suffix[1:], b"#" + suffix[1:]))
}
HASH64_EXTENSIONS = {0, 2, 3, 4, 5, 6, 15, 16, 17, 18}
FOLD = bytes.maketrans(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ\\", b"abcdefghijklmnopqrstuvwxyz/")
MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
PATH_STRING = re.compile(rb"[A-Za-z0-9_#./\\:-]{1,250}\.[A-Za-z0-9#]{1,12}(?![A-Za-z0-9#])")
PATH_SEPARATOR = re.compile(rb"[:/\\]")


def path_hash32(path):
    """Game VA 0x144FC21D0: seeded JOAAT wrapper, called with seed zero."""
    path = path.split(b"\0", 1)[0].translate(FOLD)
    if path.startswith(b'"'):
        path = path[1:].split(b'"', 1)[0]
    value = 0
    for byte in path:
        value = (value + byte) * 1025 & MASK32
        value ^= value >> 6
    value = value * 9 & MASK32
    return (value ^ (value >> 11)) * 32769 & MASK32


def rotate64(value, bits):
    return ((value << bits) | (value >> (64 - bits))) & MASK64


def fmix64(value):
    value = (value ^ (value >> 33)) * 0xFF51AFD7ED558CCD & MASK64
    value = (value ^ (value >> 33)) * 0xC4CEB9FE1A85EC53 & MASK64
    return value ^ (value >> 33)


def path_hash64(path):
    """Game VA 0x144F66DE0: first word of MurmurHash3 x64_128, with an 8-bit final length."""
    path = path.split(b"\0", 1)[0].translate(FOLD)
    c1, c2 = 0x87C37B91114253D5, 0x4CF5AD432745937F
    h1 = h2 = 0
    end = len(path) & ~15
    for k1, k2 in struct.iter_unpack("<QQ", path[:end]):
        h1 ^= rotate64(k1 * c1 & MASK64, 31) * c2 & MASK64
        h1 = ((rotate64(h1, 27) + h2) * 5 + 0x52DCE729) & MASK64
        h2 ^= rotate64(k2 * c2 & MASK64, 33) * c1 & MASK64
        h2 = ((rotate64(h2, 31) + h1) * 5 + 0x38495AB5) & MASK64
    k1 = int.from_bytes(path[end:end + 8], "little")
    k2 = int.from_bytes(path[end + 8:], "little")
    h1 ^= rotate64(k1 * c1 & MASK64, 31) * c2 & MASK64
    h2 ^= rotate64(k2 * c2 & MASK64, 33) * c1 & MASK64
    length = len(path) & 255
    h1 = ((h1 ^ length) + (h2 ^ length)) & MASK64
    h2 = (h2 ^ length) + h1 & MASK64
    return (fmix64(h1) + fmix64(h2)) & MASK64


def path_key(path):
    """Game VA 0x145305880 after the virtual mount prefix has been consumed."""
    stem, dot, extension = path.rpartition(b".")
    extension_id = EXTENSION_IDS.get(extension, 255) if dot else 255
    payload = path if extension_id == 255 else stem
    return extension_id, path_hash32(payload), path_hash64(payload)


def align(value, alignment):
    return (value + alignment - 1) & -alignment


def get_uint(data, offset, width):
    return int.from_bytes(data[offset:offset + width], "little")


def toc_entries(data):
    """Read lookup keys and payload offsets from a decrypted header and its two TOC blocks."""
    if len(data) < 0x40 or data[:4] != b"9FPR":
        raise ValueError("expected an RPF9 TOC")
    end, split = struct.unpack_from("<II", data, 4)
    dirs, blob_size, columns, second, count = struct.unpack_from("<HIHHI", data, 0x1A)
    width = data[0x2C]
    if width not in (1, 2, 4) or not 0x40 <= split <= end <= len(data) or second > columns:
        raise ValueError("invalid TOC header")
    alignment = 16 if data[0x2D] & 1 else 8
    descriptors = align(align(0x40 + dirs * 8, alignment) + blob_size, alignment)
    first_rows = align(descriptors + columns * 24, width)
    first = columns - second
    second_rows = align(split, width)
    blocks = {}
    for start, ncols, stop in ((first_rows, first, split), (second_rows, second, end)):
        cells = align(start + count * ncols * width, 8)
        if cells > stop:
            raise ValueError("row index exceeds its block")
        blocks[start] = cells, stop
    attributes = {}
    for column in range(columns):
        attr, _, offset, stride = struct.unpack_from("<QIIH", data, descriptors + column * 24)
        if column < first:
            table, ncols, index = first_rows, first, column
        else:
            table, ncols, index = second_rows, second, column - first
        attributes.setdefault(attr, (table, ncols, index, offset, stride))

    absent = (1 << (width * 8)) - 1
    for entry in range(count):
        def cell(attribute, offset, size):
            if attribute not in attributes:
                return None
            table, ncols, index, data_offset, stride = attributes[attribute]
            row = get_uint(data, table + width * (entry * ncols + index), width)
            if row == absent:
                return None
            cells, stop = blocks[table]
            address = cells + data_offset + stride * row + offset
            if offset + size > stride or address + size > stop:
                raise ValueError(f"entry {entry} cell exceeds its block")
            return get_uint(data, address, size)

        hash32 = cell(PATH_HASH32, 0, 4)
        hash64 = cell(PATH_HASH64, 0, 8)
        for attribute, extension_byte, file_offset, offset_width in LOCATORS:
            extension_id = cell(attribute, extension_byte, 1)
            if extension_id is not None:
                offset = cell(attribute, file_offset, offset_width)
                yield entry, extension_id, hash32, hash64, offset * 16
                break
        else:
            raise ValueError(f"entry {entry} has no file locator")


def executable_paths(data):
    """Yield candidate spellings from ASCII strings and their directory suffixes."""
    for match in PATH_STRING.finditer(data):
        path = match[0]
        yield path
        for separator in PATH_SEPARATOR.finditer(path):
            if separator.end() < len(path):
                yield path[separator.end():]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("toc", type=Path, help="a decrypted TOC file or directory of *_toc.bin files")
    parser.add_argument("paths", nargs="*", help="candidate paths relative to their RPF mount")
    parser.add_argument("--paths-file", type=Path, help="newline-delimited candidate paths")
    parser.add_argument("--exe-strings", type=Path, help="also try ASCII path candidates in this local executable")
    args = parser.parse_intermixed_args()
    candidates = {path.encode("utf-8") for path in args.paths}
    if args.paths_file is not None:
        candidates.update(path for path in args.paths_file.read_bytes().splitlines() if path)
    if args.exe_strings is not None:
        candidates.update(executable_paths(args.exe_strings.read_bytes()))
    if not candidates:
        parser.error("provide a candidate path, --paths-file or --exe-strings")
    keys = defaultdict(list)
    for path in sorted(candidates):
        ext, hash32, hash64 = path_key(path)
        key = hash64 if ext in HASH64_EXTENSIONS else hash32
        keys[ext, key].append((path, hash32, hash64))
    files = sorted(args.toc.rglob("*_toc.bin")) if args.toc.is_dir() else [args.toc]
    if not files:
        parser.error("no decrypted TOCs found")
    for toc in files:
        for index, ext, hash32, hash64, offset in toc_entries(toc.read_bytes()):
            key = hash64 if ext in HASH64_EXTENSIONS else hash32
            for path, want32, want64 in keys.get((ext, key), ()):
                print(json.dumps({
                    "toc": str(toc), "index": index,
                    "path": path.decode("utf-8", "backslashreplace"),
                    "extension_id": ext, "archive_offset": f"0x{offset:x}",
                    "hash32": None if hash32 is None else f"{hash32:08x}",
                    "hash64": None if hash64 is None else f"{hash64:016x}",
                    "matching_bits": [bits for bits, actual, want in ((32, hash32, want32), (64, hash64, want64))
                                      if actual == want],
                }))


if __name__ == "__main__":
    main()
