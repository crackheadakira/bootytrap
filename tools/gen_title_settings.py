"""The title's settings block as C++ (runtime/core/title_settings_block.h), from the game's own parser metadata.

    python -I tools/gen_title_settings.py <tree_raw.txt> <names.txt> <enums.tsv> > runtime/core/title_settings_block.h

tree_raw.txt is the parser tree of the settings structure (hash 0x35087c61, 0x6f8 bytes) as decoded from the executable:
one line per structure ("struct 0x<hash> size=0x<n> ...") and per member ("+0x<offset> 0x<name hash> type=<n> ...",
offsets relative to the member's structure), nested by indentation, a structure's base class under "base:".
names.txt lists candidate member names, one per line; a member whose case-sensitive joaat hash matches one gets that
name, any other keeps its hash. enums.tsv describes the enumerations the members use, one per line: the enumeration's
address, its name hash, how many members use it, its values ("0=Low;1=Medium;..." or a hash for a value whose name is
not known) and the hashes of the members that use it. None of the inputs is in the repository: all are read from the
game (docs/title_settings.md).

Every structure becomes a struct with its members at their offsets (a base class's members folded in at theirs), gaps
as explicit padding, and a static_assert on every offset and size; plus kFields, every named leaf member with its dotted
path, offset in the block and parser type.
"""
import re
import sys

# parser member type -> (C++ type, size); others become bytes up to the next member
TYPES = {0: ("bool", 1), 4: ("std::uint16_t", 2), 5: ("std::int32_t", 4), 6: ("std::uint32_t", 4), 7: ("float", 4),
         14: ("std::int32_t", 4)}
TYPE_NAMES = {0: "boolean", 4: "u16", 5: "i32", 6: "u32", 7: "f32", 14: "enumeration"}


def joaat(text):
    h = 0
    for c in text.encode():
        h = (h + c) & 0xFFFFFFFF
        h = (h + (h << 10)) & 0xFFFFFFFF
        h ^= h >> 6
    h = (h + (h << 3)) & 0xFFFFFFFF
    h ^= h >> 11
    return (h + (h << 15)) & 0xFFFFFFFF


STRUCT = re.compile(r"(\s*)struct 0x([0-9a-f]{8}) size=0x([0-9a-f]+)")
MEMBER = re.compile(r"(\s*)\+0x([0-9a-f]+) 0x([0-9a-f]{8})\s+type=\s*(\d+)")


def parse(lines):
    """[(indent, kind, fields)] -> the root structure: {hash, size, base, members: [{offset, hash, type, child}]}"""
    pos = 0

    def structure():
        nonlocal pos
        m = STRUCT.match(lines[pos])
        indent = len(m.group(1))
        node = {"hash": int(m.group(2), 16), "size": int(m.group(3), 16), "base": None, "members": []}
        pos += 1
        while pos < len(lines):
            line = lines[pos]
            depth = len(line) - len(line.lstrip())
            if depth <= indent:
                break
            if line.strip() == "base:":
                pos += 1
                node["base"] = structure()
                continue
            mm = MEMBER.match(line)
            if not mm:
                pos += 1
                continue
            member = {"offset": int(mm.group(2), 16), "hash": int(mm.group(3), 16), "type": int(mm.group(4)),
                      "child": None}
            pos += 1
            if member["type"] == 12 and pos < len(lines) and STRUCT.match(lines[pos]):
                member["child"] = structure()
            node["members"].append(member)
        return node

    while not STRUCT.match(lines[pos]):
        pos += 1
    return structure()


def flatten(node):
    """The structure with its base's members (and theirs, recursively) as its own: a base starts at offset 0"""
    members = []
    if node["base"]:
        members += flatten(node["base"])["members"]
    members += node["members"]
    return {"hash": node["hash"], "size": node["size"], "base": None, "members": members}


def share_definitions(root):
    """The tree prints a structure's members once: every occurrence takes the fullest description of its hash"""
    best = {}

    def collect(node):
        if node is None:
            return
        if len(node["members"]) > len(best.get(node["hash"], {"members": []})["members"]):
            best[node["hash"]] = node
        collect(node["base"])
        for m in node["members"]:
            collect(m["child"])

    def fill(node):
        if node is None:
            return None
        full = best.get(node["hash"], node)
        node = dict(full)
        node["base"] = fill(full["base"])
        node["members"] = [dict(m, child=fill(m["child"])) for m in full["members"]]
        return node

    collect(root)
    return fill(root)


def flatten_all(node):
    node = flatten(node)
    for m in node["members"]:
        if m["child"]:
            m["child"] = flatten_all(m["child"])
    return node


def main(argv):
    if len(argv) != 4:
        sys.exit(__doc__)
    lines = [l.rstrip("\n") for l in open(argv[1], encoding="utf-8") if l.strip()]
    names = {joaat(n.strip()): n.strip() for n in open(argv[2], encoding="utf-8") if n.strip()}
    root = flatten_all(share_definitions(parse(lines)))
    # member hash -> (table name, [(value, name)]) for the enumerations whose values have names
    enum_of = {}
    tables = []
    for row in open(argv[3], encoding="utf-8"):
        if not row.strip():
            continue
        address, _, _, values, members = row.rstrip("\n").split("\t")
        named = [(int(v), n) for v, n in (item.split("=", 1) for item in values.split(";")) if not n.startswith("0x")]
        if not named:
            continue
        table = f"kEnum_{int(address, 16):x}"
        tables.append((table, named))
        for h in members.split(","):
            enum_of.setdefault(int(h, 16), table)

    def name_of(h):
        return names.get(h)

    def ident(h):
        n = name_of(h)
        return n if n else f"m_{h:08x}"

    # one C++ type per structure hash, named after the first named member that holds it
    types = {}
    order = []

    def visit(node, holder_name):
        for m in node["members"]:
            if m["child"]:
                visit(m["child"], name_of(m["hash"]))
        if node["hash"] not in types:
            base = holder_name[:1].upper() + holder_name[1:] if holder_name else f"S_{node['hash']:08x}"
            used = {t for t in types.values()}
            name = base if base not in used else f"{base}_{node['hash']:08x}"
            types[node["hash"]] = name
            order.append(node)

    visit(root, "Block")
    types[root["hash"]] = "Block"

    out = ["// Generated by tools/gen_title_settings.py from the game's parser metadata (docs/title_settings.md): do not",
           "// edit. The title's settings block (parser structure 0x35087c61), as frame_settings_mgr_apply takes it.",
           "#pragma once", "", "#include <cstddef>", "#include <cstdint>", "", "namespace rt::title_settings {", ""]
    for node in order:
        tname = types[node["hash"]]
        out.append(f"// parser structure 0x{node['hash']:08x}")
        out.append(f"struct {tname} {{")
        at = 0
        asserts = []
        if node["base"]:
            out.append(f"    std::uint8_t base_[0x{node['base']['size']:x}];  // base structure 0x{node['base']['hash']:08x}")
            at = node["base"]["size"]
        members = sorted(node["members"], key=lambda m: m["offset"])
        for i, m in enumerate(members):
            if m["offset"] > at:
                out.append(f"    std::uint8_t pad_{at:x}[0x{m['offset'] - at:x}];")
                at = m["offset"]
            nxt = members[i + 1]["offset"] if i + 1 < len(members) else node["size"]
            field = ident(m["hash"])
            if m["child"]:
                ctype, size = types[m["child"]["hash"]], m["child"]["size"]
                out.append(f"    {ctype} {field};")
            elif m["type"] in TYPES:
                ctype, size = TYPES[m["type"]]
                note = "  // enumeration" if m["type"] == 14 else ""
                out.append(f"    {ctype} {field};{note}")
            else:
                size = nxt - m["offset"]
                out.append(f"    std::uint8_t {field}[0x{size:x}];  // parser type {m['type']}")
            asserts.append(f"static_assert(offsetof({tname}, {field}) == 0x{m['offset']:x});")
            at = m["offset"] + size
        if at < node["size"]:
            out.append(f"    std::uint8_t pad_{at:x}[0x{node['size'] - at:x}];")
        out.append("};")
        out.append(f"static_assert(sizeof({tname}) == 0x{node['size']:x});")
        out += asserts
        out.append("")

    # every named leaf member, by dotted path from the block
    leaves = []

    def walk(node, path, base):
        for m in node["members"]:
            n = name_of(m["hash"])
            p = (path + "." if path else "") + (n if n else f"0x{m['hash']:08x}")
            if m["child"]:
                walk(m["child"], p, base + m["offset"])
            elif n and m["type"] in TYPE_NAMES and "0x" not in p:
                leaves.append((p, base + m["offset"], m["type"], enum_of.get(m["hash"]) if m["type"] == 14 else None))

    walk(root, "", 0)
    out += ["enum class Kind : std::uint8_t { boolean, u16, i32, u32, f32, enumeration };", "",
            "// An enumeration's value by its name in the game's settings XML (values without a known name are left out:",
            "// they are still set by number)",
            "struct EnumValue {", "    const char* name;", "    std::int32_t value;", "};", ""]
    for table, named in tables:
        items = ", ".join(f'{{"{n}", {v}}}' for v, n in named)
        out.append(f"inline constexpr EnumValue {table}[] = {{{items}}};")
    out += ["", "struct Field {", "    const char* path;  // dotted, as in the game's settings XML",
            "    std::uint16_t offset;  // in the block", "    Kind kind;",
            "    const EnumValue* values = nullptr;  // an enumeration's named values", "    std::uint8_t value_count = 0;",
            "};", "", "inline constexpr Field kFields[] = {"]
    for p, off, t, table in leaves:
        tail = f", {table}, sizeof({table}) / sizeof(EnumValue)" if table else ""
        out.append(f'    {{"{p}", 0x{off:x}, Kind::{TYPE_NAMES[t]}{tail}}},')
    out += ["};", "", "}  // namespace rt::title_settings", ""]
    sys.stdout.write("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
