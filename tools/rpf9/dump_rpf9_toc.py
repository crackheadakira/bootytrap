
#!/usr/bin/env python3
"""
Recursively decrypt selector-9 metadata regions from Scarlett RPF9 archives.

Usage:
    python dump_rpf9_toc.py GAME.exe INPUT_DIR OUTPUT_DIR

Each input archive is written to:
    OUTPUT_DIR/<relative path>/<archive name>_toc.bin

Requires:
    pip install pefile

The executable must match the supported build.
"""

import argparse
import hashlib
import struct
from pathlib import Path

import pefile


# Executable locations (preferred-image virtual addresses).
GLOBAL_TABLES_VA = 0x146036F30
STATIC_IV_VA = 0x1462FD470
REGISTRY_VA = 0x1466E5900

GLOBAL_TABLES_SIZE = 0x5000
REGISTRY_ENTRIES = 24
REGISTRY_ENTRY_SIZE = 0x18

CIPHER_BLOB_SIZE = 0x10F4
EXPECTED_MAGIC = 0x4E3B9B8E
INITIAL_CIPHER_ID = 0x10000001

EXE_LEN = 120_181_760
EXE_SHA256 = bytes.fromhex(
    "e95020b2fa4a721db3df59fdecf75621"
    "730ac559d8835252f6c3b658d5a08993"
)

MAX_METADATA = 256 * 1024 * 1024
MASK32 = 0xFFFFFFFF


def extract_va(pe, va: int, size: int) -> bytes:
    """Read bytes at a preferred-image virtual address from a PE file."""
    rva = va - pe.OPTIONAL_HEADER.ImageBase

    if rva < 0:
        raise ValueError(
            f"VA {va:#x} is below PE image base "
            f"{pe.OPTIONAL_HEADER.ImageBase:#x}"
        )

    data = pe.get_data(rva, size)

    if len(data) != size:
        raise ValueError(
            f"Short PE read at VA {va:#x}: got {len(data):#x}, "
            f"expected {size:#x}"
        )

    return data


def load_global_tables(pe):
    global_data = extract_va(
        pe, GLOBAL_TABLES_VA, GLOBAL_TABLES_SIZE
    )

    byte_tables = [
        global_data[i * 0x100:(i + 1) * 0x100]
        for i in range(16)
    ]

    round_tables = [
        struct.unpack(
            "<256I",
            global_data[
                0x1000 + i * 0x400:
                0x1000 + (i + 1) * 0x400
            ]
        )
        for i in range(16)
    ]

    return byte_tables, round_tables


def load_cipher_registry(pe):
    data = extract_va(
        pe,
        REGISTRY_VA,
        REGISTRY_ENTRIES * REGISTRY_ENTRY_SIZE
    )

    registry = {}

    for i in range(REGISTRY_ENTRIES):
        handle, blob_va, blob_size = struct.unpack_from(
            "<QQQ", data, i * REGISTRY_ENTRY_SIZE
        )

        if handle in registry:
            raise ValueError(
                f"Duplicate cipher registry handle {handle:#x}"
            )

        registry[handle] = (blob_va, blob_size)

    return registry


def load_cipher_data(pe, registry, cipher_id):
    handle = (cipher_id << 32) | 0x02000000

    if handle not in registry:
        raise ValueError(
            f"Cipher ID {cipher_id:#x} not present in executable registry"
        )

    blob_va, blob_size = registry[handle]

    if blob_size != CIPHER_BLOB_SIZE:
        raise ValueError(
            f"Unexpected cipher blob size {blob_size:#x} "
            f"for ID {cipher_id:#x}"
        )

    blob = extract_va(pe, blob_va, blob_size)

    magic = struct.unpack_from("<I", blob, 0)[0]

    if magic != EXPECTED_MAGIC:
        raise ValueError(
            f"Unexpected cipher blob magic {magic:#010x}; "
            f"expected {EXPECTED_MAGIC:#010x}"
        )

    schedule = struct.unpack("<60I", blob[4:4 + 0xF0])

    local_tables = [
        blob[
            4 + 0xF0 + i * 0x100:
            4 + 0xF0 + (i + 1) * 0x100
        ]
        for i in range(16)
    ]

    return schedule, local_tables


def block_decrypt(block, schedule, byte_tables, round_tables, local_tables):
    """Exact translation of FUN_145642c50."""
    if len(block) != 16:
        raise ValueError("Block transform requires exactly 16 bytes")

    def pack4(values):
        return (
            (values[0] << 24)
            | (values[1] << 16)
            | (values[2] << 8)
            | values[3]
        ) & MASK32

    s0 = pack4([byte_tables[i][block[i]] for i in range(4)]) ^ schedule[0]
    s1 = pack4([byte_tables[i + 4][block[i + 4]] for i in range(4)]) ^ schedule[1]
    s2 = pack4([byte_tables[i + 8][block[i + 8]] for i in range(4)]) ^ schedule[2]
    s3 = pack4([byte_tables[i + 12][block[i + 12]] for i in range(4)]) ^ schedule[3]

    key = 4
    round_index = 0

    while True:
        a = (
            round_tables[10][(s2 >> 8) & 0xFF]
            ^ round_tables[13][(s3 >> 16) & 0xFF]
            ^ round_tables[0][(s0 >> 24) & 0xFF]
            ^ round_tables[7][s1 & 0xFF]
            ^ schedule[key]
        )
        b = (
            round_tables[1][(s0 >> 16) & 0xFF]
            ^ round_tables[14][(s3 >> 8) & 0xFF]
            ^ round_tables[4][(s1 >> 24) & 0xFF]
            ^ round_tables[11][s2 & 0xFF]
            ^ schedule[key + 1]
        )
        c = (
            round_tables[5][(s1 >> 16) & 0xFF]
            ^ round_tables[2][(s0 >> 8) & 0xFF]
            ^ round_tables[8][(s2 >> 24) & 0xFF]
            ^ round_tables[15][s3 & 0xFF]
            ^ schedule[key + 2]
        )
        d = (
            round_tables[9][(s2 >> 16) & 0xFF]
            ^ round_tables[6][(s1 >> 8) & 0xFF]
            ^ round_tables[12][(s3 >> 24) & 0xFF]
            ^ round_tables[3][s0 & 0xFF]
            ^ schedule[key + 3]
        )

        s0, s1, s2, s3 = a & MASK32, b & MASK32, c & MASK32, d & MASK32

        bvar1 = (s2 >> 8) & 0xFF
        bvar2 = (s3 >> 8) & 0xFF
        bvar3 = (s3 >> 16) & 0xFF
        bvar4 = (s0 >> 8) & 0xFF
        bvar5 = (s0 >> 16) & 0xFF
        bvar6 = (s1 >> 16) & 0xFF

        if round_index == 12:
            break

        e = (
            round_tables[10][bvar1]
            ^ round_tables[13][bvar3]
            ^ round_tables[0][(s0 >> 24) & 0xFF]
            ^ round_tables[7][s1 & 0xFF]
            ^ schedule[key + 4]
        )
        f = (
            round_tables[1][bvar5]
            ^ round_tables[14][bvar2]
            ^ round_tables[4][(s1 >> 24) & 0xFF]
            ^ round_tables[11][s2 & 0xFF]
            ^ schedule[key + 5]
        )
        g = (
            round_tables[2][bvar4]
            ^ round_tables[5][bvar6]
            ^ round_tables[8][(s2 >> 24) & 0xFF]
            ^ round_tables[15][s3 & 0xFF]
            ^ schedule[key + 6]
        )
        h = (
            round_tables[6][(s1 >> 8) & 0xFF]
            ^ round_tables[9][(s2 >> 16) & 0xFF]
            ^ round_tables[12][(s3 >> 24) & 0xFF]
            ^ round_tables[3][s0 & 0xFF]
            ^ schedule[key + 7]
        )

        s0, s1, s2, s3 = e & MASK32, f & MASK32, g & MASK32, h & MASK32
        round_index += 2
        key += 8

    return bytes((
        local_tables[0][(s0 >> 24) & 0xFF],
        local_tables[1][bvar3],
        local_tables[2][bvar1],
        local_tables[3][s1 & 0xFF],
        local_tables[4][(s1 >> 24) & 0xFF],
        local_tables[5][bvar5],
        local_tables[6][bvar2],
        local_tables[7][s2 & 0xFF],
        local_tables[8][(s2 >> 24) & 0xFF],
        local_tables[9][bvar6],
        local_tables[10][bvar4],
        local_tables[11][s3 & 0xFF],
        local_tables[12][(s3 >> 24) & 0xFF],
        local_tables[13][(s2 >> 16) & 0xFF],
        local_tables[14][(s1 >> 8) & 0xFF],
        local_tables[15][s0 & 0xFF],
    ))


def cbc_decrypt_in_place(data, start, end, iv, schedule, byte_tables, round_tables, local_tables):
    """Decrypt a CBC range in place, using only one block of temporary memory."""
    if len(iv) != 16:
        raise ValueError("IV must be exactly 16 bytes")

    length = end - start
    if length < 0 or length % 16:
        raise ValueError(
            f"Ciphertext range length {length:#x} is not a multiple of 16"
        )

    previous = iv
    for offset in range(start, end, 16):
        ciphertext_block = bytes(data[offset:offset + 16])
        transformed = block_decrypt(
            ciphertext_block, schedule, byte_tables, round_tables, local_tables
        )
        data[offset:offset + 16] = bytes(
            a ^ b for a, b in zip(transformed, previous)
        )
        previous = ciphertext_block


def u16(data, offset):
    return struct.unpack_from("<H", data, offset)[0]


def u32(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


def align(value, alignment):
    return (value + alignment - 1) & ~(alignment - 1)


def parse_layout(header, archive_size):
    if len(header) < 0x40:
        raise ValueError("Truncated RPF9 header")

    if header[:4] != b"9FPR":
        raise ValueError("Invalid RPF9 magic")

    data = u32(header, 4)
    split = u32(header, 8)

    if not 0x40 <= split <= data:
        raise ValueError("Invalid split offset")

    if data > archive_size or data > MAX_METADATA:
        raise ValueError("Metadata exceeds archive or size limit")

    count = u16(header, 0x1A)
    arena_len = u32(header, 0x1C)

    cols = u16(header, 0x20)
    split_cols = u16(header, 0x22)
    width = header[0x2C]

    if split_cols > cols or width not in (1, 2, 4):
        raise ValueError("Invalid column counts or index width")

    if header[0x2D] & 1 == 0:
        raise ValueError("Expected aligned metadata")

    arena = 0x40 + align(count * 8, 16)
    arena_end = arena + arena_len

    if arena_end % 16:
        raise ValueError("Unaligned section arena")

    tail = u32(header, 0x30)

    if tail > arena_len:
        raise ValueError("Tail size exceeds arena")

    column_end = arena_end + cols * 24

    if column_end > split:
        raise ValueError("Columns exceed split offset")

    return {
        "data": data,
        "split": split,
        "count": count,
        "arena": arena,
        "arena_end": arena_end,
        "initial_end": arena_end - tail,
    }


def parse_directory(prefix, count, arena, arena_end):
    ids = set()
    sections = []

    for i in range(count):
        at = 0x40 + i * 8
        section_id = u16(prefix, at)

        if section_id == 0 or section_id in ids:
            raise ValueError("Zero or duplicate section ID")

        ids.add(section_id)

        start = arena + u32(prefix, at + 4)

        if start >= arena_end:
            raise ValueError("Section outside arena")

        sections.append((start, section_id))

    sections.sort()

    if any(
        sections[i][0] == sections[i + 1][0]
        for i in range(len(sections) - 1)
    ):
        raise ValueError("Duplicate section offset")

    return sections


def decrypt_archive(pe, registry, byte_tables, round_tables, archive_file, archive_size):
    """Read and decrypt only the TOC prefix, never the full archive payload."""
    archive_file.seek(0)
    header = archive_file.read(0x40)

    if len(header) < 0x40 or header[:4] != b"9FPR":
        raise ValueError("Invalid or truncated RPF9 archive")
    if header[0x2E] != 9:
        raise ValueError("Expected selector-9 metadata")

    layout = parse_layout(header, archive_size)
    data = layout["data"]
    split = layout["split"]
    initial_end = layout["initial_end"]

    if not 0x40 <= initial_end <= split <= data:
        raise ValueError("Invalid metadata region boundaries")
    for offset in (initial_end, split, data):
        if offset % 16:
            raise ValueError(
                f"Encrypted metadata boundary {offset:#x} is unaligned"
            )

    # Only [0, data_offset) is metadata. The archive's potentially huge
    # payload after data_offset is never read.
    prefix = bytearray(header)
    remaining = data - len(header)
    while remaining:
        chunk = archive_file.read(min(1024 * 1024, remaining))
        if not chunk:
            raise ValueError("Archive ended while reading metadata prefix")
        prefix.extend(chunk)
        remaining -= len(chunk)

    # Stage 1: static initial IV and cipher ID.
    initial_iv = extract_va(pe, STATIC_IV_VA, 16)
    initial_schedule, initial_local_tables = load_cipher_data(
        pe, registry, INITIAL_CIPHER_ID
    )
    cbc_decrypt_in_place(
        prefix, 0x40, initial_end, initial_iv,
        initial_schedule, byte_tables, round_tables, initial_local_tables,
    )

    # Stage 2: find the secondary cipher descriptor in decrypted directory.
    sections = parse_directory(
        prefix, layout["count"], layout["arena"], layout["arena_end"]
    )
    index = next(
        (i for i, (_, section_id) in enumerate(sections) if section_id == 1),
        None,
    )
    if index is None:
        raise ValueError("Secondary metadata cipher section absent")

    start = sections[index][0]
    stop = (
        min(sections[index + 1][0], initial_end)
        if index + 1 < len(sections)
        else initial_end
    )
    if stop - start < 22:
        raise ValueError("Truncated secondary cipher section")

    section = prefix[start:stop]
    cipher_id = u32(section, 0)
    cipher_type = u16(section, 4)
    secondary_iv = section[6:22]
    if cipher_type != 0x10:
        raise ValueError(
            f"Unsupported secondary cipher type {cipher_type:#x}"
        )

    secondary_schedule, secondary_local_tables = load_cipher_data(
        pe, registry, cipher_id
    )

    # Stage 3: decrypt both ranges independently, resetting CBC for each.
    for region_start, region_end in ((initial_end, split), (split, data)):
        cbc_decrypt_in_place(
            prefix, region_start, region_end, secondary_iv,
            secondary_schedule, byte_tables, round_tables, secondary_local_tables,
        )

    return prefix, {
        "data": data,
        "initial_end": initial_end,
        "split": split,
        "cipher_id": cipher_id,
        "secondary_iv": secondary_iv,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Recursively decrypt selector-9 RPF9 TOCs"
    )
    parser.add_argument("exe", type=Path, help="Supported game executable")
    parser.add_argument("input", type=Path, help="Directory to scan for .rpf files")
    parser.add_argument("output", type=Path, help="Output directory")
    args = parser.parse_args()

    exe_path = args.exe.resolve()
    input_root = args.input.resolve()
    output_root = args.output.resolve()

    if not exe_path.is_file():
        parser.error(f"Executable not found: {exe_path}")
    if not input_root.is_dir():
        parser.error(f"Input directory not found: {input_root}")
    if (
        input_root == output_root
        or input_root in output_root.parents
        or output_root in input_root.parents
    ):
        parser.error("Input and output directories must not overlap")

    try:
        exe_bytes = exe_path.read_bytes()
        if len(exe_bytes) != EXE_LEN:
            raise ValueError(
                f"Unrecognized executable size: {len(exe_bytes):,} bytes"
            )
        if hashlib.sha256(exe_bytes).digest() != EXE_SHA256:
            raise ValueError("Unrecognized executable SHA-256")

        pe = pefile.PE(data=exe_bytes, fast_load=True)
        registry = load_cipher_registry(pe)
        byte_tables, round_tables = load_global_tables(pe)
    except (OSError, ValueError, struct.error, pefile.PEFormatError) as exc:
        parser.error(f"Could not load supported executable: {exc}")

    archives = sorted(
        path for path in input_root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".rpf"
    )
    if not archives:
        print(f"No .rpf files found under {input_root}")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(archives)} .rpf file(s).")

    succeeded = 0
    failed = 0
    for archive_path in archives:
        relative_path = archive_path.relative_to(input_root)
        output_file = (
            output_root / relative_path.parent / f"{archive_path.stem}_toc.bin"
        )

        try:
            archive_size = archive_path.stat().st_size
            with archive_path.open("rb") as archive_file:
                prefix, info = decrypt_archive(
                    pe, registry, byte_tables, round_tables,
                    archive_file, archive_size,
                )

            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_bytes(prefix[:info["data"]])
            succeeded += 1
            print(
                f"[OK]   {relative_path} -> "
                f"{output_file.relative_to(output_root)} "
                f"({info['data']:#x} bytes; "
                f"secondary cipher {info['cipher_id']:#010x})"
            )
        except (OSError, ValueError, struct.error, pefile.PEFormatError) as exc:
            failed += 1
            print(f"[FAIL] {relative_path}: {exc}")

    print(f"Finished: {succeeded} succeeded, {failed} failed, {len(archives)} total.")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
