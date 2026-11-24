#!/bin/sh
# compare.sh <ir|prelude|masks|cfg|module|ctx> <dir of .s listings> [scratch dir]: run the Rust and the Python digests and diff them.
# Progress goes to stderr; the last line says how many programs differ.
set -eu
what=$1; dir=$2; out=${3:-${TMPDIR:-/tmp}/rdna2spirv-parity}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
"$here/../target/release/rdna2spirv" "$what-digest" "$dir" > "$out/rust.txt"
python3 "$here/py_${what}_digest.py" "$dir" > "$out/python.txt"
if [ "$what" = module ] || [ "$what" = ctx ]; then
    python3 "$here/module_cmp.py" "$out/rust.txt" "$out/python.txt"
else
    echo "$what: $(diff "$out/rust.txt" "$out/python.txt" | grep -c '^<' || true) of $(wc -l < "$out/python.txt") differ"
fi
