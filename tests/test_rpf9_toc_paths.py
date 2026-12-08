"""Synthetic TOCs for the archive-relative path matcher."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

TOOL_DIR = Path(__file__).resolve().parents[1] / "tools" / "rpf9"
sys.path.insert(0, str(TOOL_DIR))

from match_toc_paths import (  # noqa: E402
    HASH64_EXTENSIONS,
    LOCATORS,
    PATH_HASH32,
    PATH_HASH64,
    align,
    path_hash32,
    path_hash64,
    path_key,
    toc_entries,
)


def make_toc(width, wide, path_hashes=(0x5428BBA4, 0x5978FB5D632DB827), locator=1):
    """One file, with its extension and 32-bit hash in the main block and its 64-bit hash in the second."""
    desc_end = 0x40 + 3 * 24
    main_cells = align(desc_end + width * 2, 8)
    split = align(main_cells + 32, 16)
    second_cells = align(split + width, 8)
    end = align(second_cells + 8, 16)
    data = bytearray(end)
    data[:4] = b"9FPR"
    struct.pack_into("<II", data, 4, end, split)
    struct.pack_into("<HIHHI", data, 0x1A, 0, 0, 3, 1, 1)
    data[0x2C] = width
    data[0x2D] = wide
    attr, extension_at, offset_at, offset_width = LOCATORS[locator]
    struct.pack_into("<QIIH", data, 0x40, attr, 0, 0, 24)
    struct.pack_into("<QIIH", data, 0x40 + 24, PATH_HASH32, 0, 24, 4)
    struct.pack_into("<QIIH", data, 0x40 + 48, PATH_HASH64, 0, 0, 8)
    data[main_cells + offset_at:main_cells + offset_at + offset_width] = (0x1234).to_bytes(offset_width, "little")
    data[main_cells + extension_at] = 11 if path_hashes[0] is not None else 0
    if path_hashes[0] is None:
        data[desc_end + width:desc_end + 2 * width] = b"\xff" * width
    else:
        struct.pack_into("<I", data, main_cells + 24, path_hashes[0])
    struct.pack_into("<Q", data, second_cells, path_hashes[1])
    return data


class Rpf9PathTests(unittest.TestCase):
    def test_hashes_and_normalization(self):
        self.assertEqual(path_hash32(b"foo"), 0x238678DD)
        self.assertEqual(path_hash64(b"foo"), 0xE271865701F54561)
        self.assertEqual(path_hash64(b"0123456789abcdefXYZ"), 0x02B3AB84A9F51726F)
        self.assertEqual(path_hash32(b'"FOO" tail'), path_hash32(b"foo"))
        self.assertEqual(path_key(b"SETTINGS\\Sample.zmt"), (11, 0x5428BBA4, 0x5978FB5D632DB827))
        self.assertEqual(path_key(b"settings/sample.#mt"), path_key(b"settings/sample.imt"))
        self.assertEqual(path_key(b"foo.xml")[1], path_hash32(b"foo.xml"))
        self.assertEqual(path_key(b"foo.ZMT")[0], 255)
        self.assertIn(path_key(b"foo.rpf")[0], HASH64_EXTENSIONS)
        self.assertNotIn(path_key(b"foo.zmt")[0], HASH64_EXTENSIONS)

    def test_columns_and_extension_id(self):
        for width in (1, 2, 4):
            for locator in range(len(LOCATORS)):
                with self.subTest(width=width, locator=locator):
                    data = make_toc(width, width == 2, locator=locator)
                    self.assertEqual(list(toc_entries(data)),
                                     [(0, 11, 0x5428BBA4, 0x5978FB5D632DB827, 0x12340)])

    def test_absent_hash32(self):
        data = make_toc(2, True, (None, 0xE271865701F54561))
        self.assertEqual(list(toc_entries(data)), [(0, 0, None, 0xE271865701F54561, 0x12340)])

    def test_bad_cell_rejected(self):
        data = make_toc(1, True)
        data[0x40 + 3 * 24] = 0xFE
        with self.assertRaisesRegex(ValueError, "cell exceeds its block"):
            list(toc_entries(data))

    def test_cli_executable_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            toc = path / "sample_toc.bin"
            toc.write_bytes(make_toc(1, True))
            exe = path / "example.exe"
            exe.write_bytes(b"\0platform:/settings/sample.zmt\0")
            result = subprocess.run(
                [sys.executable, str(TOOL_DIR / "match_toc_paths.py"), str(toc), "--exe-strings", str(exe)],
                check=True, capture_output=True, text=True,
            )
        match = json.loads(result.stdout)
        self.assertEqual((match["index"], match["path"], match["matching_bits"]),
                         (0, "settings/sample.zmt", [32, 64]))


if __name__ == "__main__":
    unittest.main()
