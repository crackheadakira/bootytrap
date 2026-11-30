"""Write <history dir>/bc7_history.bin from the local bc7.json (and bc6h_history.bin from bc6h.json) (tools/bcpack_history_calib.py) for the runtime's BCPack
decoder (runtime/platform/bcpack.h), which reads it from BOOTYTRAP_BCPACK_HISTORY. The tables go through
bcpack_tables_bptc.load_bc7, so the runtime decodes with exactly the history the Python decoder uses (mid-range fill of
partly known endpoints included). The file stays in the work folder: it is derived from the player's own game files.

Layout: b"BC7H", then 256 x 24 endpoint bytes, then 256 x 32 index values (one byte each).
BC6H: b"BC6H", 256 x 3 x 4 endpoint values (u16), 256 x 16 index values, 256 endpoint and 256 index classes (bytes).

Usage: python3 -I tools/bcpack_history_bin.py <history dir>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bcpack_tables_bptc as b  # noqa: E402


def main():
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[-1])
        return 2
    folder = sys.argv[1]
    table = b.load_bc7(folder)
    out = bytearray(b"BC7H")
    for row in table["history_endpoints"]:
        out += bytes(int(v) & 255 for v in row)
    for row in table["history_indices"]:
        out += bytes(int(v) & 255 for v in row)
    assert len(out) == 4 + 256 * 24 + 256 * 32
    path = os.path.join(folder, "bc7_history.bin")
    with open(path, "wb") as f:
        f.write(out)
    print("wrote", path)
    if os.path.exists(os.path.join(folder, "bc6h.json")):
        eh, ih, ec, ic = b.load_bc6h(folder)
        out = bytearray(b"BC6H")
        for entry in eh:
            for channel in entry:
                out += b"".join(int(v & 0xFFFF).to_bytes(2, "little") for v in channel)
        for entry in ih:
            out += bytes(int(v) & 255 for v in entry)
        out += bytes(int(v) & 255 for v in ec)
        out += bytes(int(v) & 255 for v in ic)
        assert len(out) == 4 + 256 * 24 + 256 * 16 + 512
        path = os.path.join(folder, "bc6h_history.bin")
        with open(path, "wb") as f:
            f.write(out)
        print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
