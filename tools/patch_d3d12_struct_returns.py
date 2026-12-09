"""Copy DirectX-Headers' d3d12.h for the native build with its struct-returning methods in MSVC's convention.

The title is MSVC-compiled: a COM method returning a struct (GetDesc, GetCPUDescriptorHandleForHeapStart, ...) gets
`this` in RCX and a hidden return pointer in RDX, even for an 8-byte struct. Clang outside Windows (Itanium C++ ABI)
puts the return pointer first and returns small structs in RAX, so by-value methods would read the title's return
buffer as `this` and write the result over the object (step6c9g2: a resource's vtable overwritten by its own
D3D12_RESOURCE_DESC). d3d12.h already declares each such method a second way, for MinGW: `T* Name(T* RetVal, ...)`,
which with ms_abi is exactly MSVC's convention. This takes that branch when RT_EXPLICIT_STRUCT_RETURNS is defined
(os/native/include/d3d12.h defines it) and adds a by-value inline wrapper next to each, so callers keep writing
`resource->GetDesc()`.

    python -I tools/patch_d3d12_struct_returns.py <d3d12.h> <out>
"""
import os
import re
import sys

CONDITION = "#if defined(_MSC_VER) || !defined(_WIN32)"
PATCHED = "#if defined(_MSC_VER) || (!defined(_WIN32) && !defined(RT_EXPLICIT_STRUCT_RETURNS))"
EXPLICIT = re.compile(
    r"(?P<indent>[ \t]*)virtual\s+(?P<type>\w+)\s*\*\s*STDMETHODCALLTYPE\s+(?P<name>\w+)\(\s*"
    r"(?P<params>[^;]*?)\)\s*=\s*0\s*;")


def split_params(text):
    out, depth, current = [], 0, ""
    for c in text:
        if c in "(<":
            depth += 1
        elif c in ")>":
            depth -= 1
        if c == "," and depth == 0:
            out.append(current.strip())
            current = ""
        else:
            current += c
    if current.strip():
        out.append(current.strip())
    return out


def wrapper(match):
    params = split_params(" ".join(match.group("params").split()))
    if not params or not params[0].endswith("RetVal"):
        raise SystemExit(f"{match.group('name')}: the first parameter is not RetVal: {params}")
    rest = params[1:]
    names = []
    for p in rest:
        ident = re.findall(r"\w+", re.sub(r"_\w+\([^)]*\)", "", p))  # SAL annotations with arguments out
        names.append(ident[-1])
    t, name, indent = match.group("type"), match.group("name"), match.group("indent")
    args = ", ".join(["&RetVal_"] + names)
    return (f"{match.group(0)}\n{indent}{t} STDMETHODCALLTYPE {name}({', '.join(rest)}) "
            f"{{ {t} RetVal_; return *{name}({args}); }}")


def main():
    source, out = sys.argv[1], sys.argv[2]
    with open(source, encoding="utf-8") as f:
        text = f.read()
    count = text.count(CONDITION)
    if not count:
        raise SystemExit(f"{source}: no struct-returning methods found ({CONDITION!r})")
    # Only inside the blocks: their #else side holds the explicit declaration (other methods return pointers too)
    block = re.compile(re.escape(CONDITION) + r"(?P<msvc>.*?)#else(?P<explicit>.*?)#endif", re.S)
    wrapped = 0

    def patch_block(m):
        nonlocal wrapped
        explicit, n = EXPLICIT.subn(wrapper, m.group("explicit"))
        wrapped += n
        return PATCHED + m.group("msvc") + "#else" + explicit + "#endif"

    text = block.sub(patch_block, text)
    if wrapped != count:
        raise SystemExit(f"{source}: {count} conditional blocks but {wrapped} explicit declarations")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


if __name__ == "__main__":
    main()
