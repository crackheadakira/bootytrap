"""The runtime's switch definitions (runtime/core/switches.def) and the checks around them.

    python -I tools/switches.py docs     # rewrite docs/switches.md from the definitions
    python -I tools/switches.py check    # raw environment reads outside switches.h, undefined names, stale docs

Every BOOTYTRAP_* variable the runtime reads is defined once in switches.def and read through runtime/core/switches.h.
`check` fails on a getenv / getenv_s / GetEnvironmentVariable of a BOOTYTRAP_ name anywhere else in the runtime's
source folders (the allowed exceptions are listed in RAW_READS_ALLOWED), on a sw::NAME or BOOTYTRAP_NAME literal that has
no definition, and on a docs/switches.md that the definitions no longer produce.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEF = os.path.join(ROOT, "runtime", "core", "switches.def")
DOCS = os.path.join(ROOT, "docs", "switches.md")
CODE_DIRS = ("runtime/core", "runtime/memory", "runtime/d3d12", "runtime/vulkan", "runtime/shaders", "runtime/diag",
             "runtime/platform")
STRING = r'"((?:[^"\\]|\\.)*)"'
ENTRY = re.compile(r"SWITCH\(\s*(\w+)\s*,\s*(\w+)\s*,\s*" + STRING + r"\s*,\s*(\w+)\s*,\s*" + STRING + r"\s*\)", re.S)
# SWITCH_CHOICE(NAME, "default", category, "a|b/alias", "description")
CHOICE = re.compile(r"SWITCH_CHOICE\(\s*(\w+)\s*,\s*" + STRING + r"\s*,\s*(\w+)\s*,\s*" + STRING + r"\s*,\s*" + STRING
                    + r"\s*\)", re.S)
CATEGORIES = ("capture", "diag", "probe", "memory", "pipeline", "shaders", "queue", "present", "platform", "input",
              "internal")
TYPES = ("flag", "u64", "f64", "hex", "str")
# Reads that stay raw: log.h bootstraps the log the registry warns through, and the internal handshakes are read by the
# runtime before or around its own environment setup.
RAW_READS_ALLOWED = {
    "runtime/core/switches.h": None,
    "runtime/core/log.h": {"BOOTYTRAP_LOG", "BOOTYTRAP_LOG_FILE", "BOOTYTRAP_CAPTURE_DIR"},
    "runtime/core/settings_file.h": {"BOOTYTRAP_SETTINGS"},  # the file cannot name itself
    "runtime/core/base_reservation.h": {"BOOTYTRAP_BASE_RESERVED"},
    "runtime/core/process.cpp": {"BOOTYTRAP_RT_ENV_INIT"},
    "runtime/core/runtime_allocator.cpp": {"BOOTYTRAP_MIMALLOC"},  # read at the first allocation, before the registry
}
# BOOTYTRAP_ names in the code that are neither switches nor macros
NOT_SWITCHES = {"BOOTYTRAP_AGGREGATE_DEVICE_ID"}  # gameinput's aggregate device id string
RAW_READ = re.compile(r"\b(?:std::)?(?:getenv|_wgetenv|getenv_s|_wgetenv_s|_dupenv_s|_wdupenv_s|GetEnvironmentVariable[AW]?)\s*\(")
LITERAL = re.compile(r'L?"(BOOTYTRAP_[A-Z0-9_]+)"')
TOKEN = re.compile(r"\bBOOTYTRAP_[A-Z0-9_]+")
SW_USE = re.compile(r"\bsw::([A-Z][A-Z0-9_]+)\b")


def definitions(path=DEF):
    """[(name, type, default, category, description)] in file order."""
    with open(path, encoding="utf-8") as f:
        text = re.sub(r"//[^\n]*", "", f.read())
    out = []
    for m in ENTRY.finditer(text):
        name, kind, default, category, description = m.groups()
        out.append((m.start(), name, kind, default.encode().decode("unicode_escape"), category,
                    description.encode().decode("unicode_escape")))
    for m in CHOICE.finditer(text):
        name, default, category, choices, description = m.groups()
        out.append((m.start(), name, f"choice({choices})", default.encode().decode("unicode_escape"), category,
                    description.encode().decode("unicode_escape")))
    return [d[1:] for d in sorted(out)]


def shown_type(kind):
    """A choice switch's type cell: one of its values, aliases in parentheses."""
    if not kind.startswith("choice("):
        return kind
    values = []
    for choice in kind[len("choice("):-1].split("|"):
        first, *aliases = choice.split("/")
        values.append(f"`{first}`" + (f" ({', '.join(f'`{a}`' for a in aliases)})" if aliases else ""))
    return "one of " + ", ".join(values)


def render(defs):
    lines = ["# Runtime switches", "",
             "Generated from `runtime/core/switches.def` by `python -I tools/switches.py docs`; edit the definitions, "
             "not this page.", "",
             "Flags are on when set to anything but empty, `0`, `false` or `off`; an empty value counts as unset. "
             "Numbers are decimal unless the type is `hex`.", "",
             "## Settings file", "",
             "Every switch can also be set in `~/.config/bootytrap/settings.toml` (`$XDG_CONFIG_HOME` when set; "
             "`BOOTYTRAP_SETTINGS` names another file, `none` for no file), by its name without `BOOTYTRAP_` in lower "
             "case: `gameinput_merge = true`, `ds_triggers = \"game\"`. An environment variable wins over the file. The "
             "file is a TOML subset: comments, `[table]` headers, booleans, integers (decimal or `0x` hex), floats and "
             "\"double-quoted strings\"; a line outside it is reported and skipped. The `[game]` table holds the "
             "title's own settings. The log's own switches (`LOG`, `LOG_FILE`, `CAPTURE_DIR`), `SETTINGS` and the "
             "allocator's are read from the environment only.", ""]
    for category in CATEGORIES:
        rows = [d for d in defs if d[3] == category]
        if not rows:
            continue
        lines += [f"## {category}", "", "| Switch | Type | Default | What it does |", "|---|---|---|---|"]
        for name, kind, default, _, description in sorted(rows):
            shown = f"`{default}`" if default != "" else "unset"
            lines.append(f"| `BOOTYTRAP_{name}` | {shown_type(kind)} | {shown} | {description.replace('|', '\\|')} |")
        lines.append("")
    return "\n".join(lines)


def code_files():
    for d in CODE_DIRS:
        for root, dirs, files in os.walk(os.path.join(ROOT, d)):
            dirs[:] = [x for x in dirs if x not in ("build", "third_party", "xtaskqueue")]
            for f in files:
                if f.endswith((".cpp", ".h", ".c", ".hpp")):
                    path = os.path.join(root, f)
                    yield os.path.relpath(path, ROOT).replace(os.sep, "/"), path


def compile_macros():
    """BOOTYTRAP_ names that are preprocessor or CMake definitions, not switches."""
    macros = set()
    cmake = os.path.join(ROOT, "runtime", "cmake")
    paths = [os.path.join(ROOT, "runtime", "CMakeLists.txt")] + [os.path.join(cmake, f) for f in os.listdir(cmake)]
    paths += [p for _, p in code_files()]
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if path.endswith((".txt", ".cmake")) or line.lstrip().startswith("#"):
                    macros.update(TOKEN.findall(line))
    return macros


def problems_in(rel, lines, defs, macros=frozenset()):
    """Raw reads, undefined BOOTYTRAP_ names and undefined sw:: names in one file's lines."""
    names = {d[0] for d in defs}
    allowed = RAW_READS_ALLOWED.get(rel, set())
    found = []
    for number, line in enumerate(lines, 1):
        code = line.split("//", 1)[0]
        if code.lstrip().startswith("#"):
            continue
        for token in dict.fromkeys(TOKEN.findall(code)):
            if token.endswith("_") or token in NOT_SWITCHES:
                continue
            if token[len("BOOTYTRAP_"):] not in names and token not in macros:
                found.append(f"{rel}:{number}: {token} is not defined in switches.def")
        for use in SW_USE.findall(code):
            if use not in names and use not in ("Type", "Key", "Id", "Def"):
                found.append(f"{rel}:{number}: sw::{use} is not defined in switches.def")
        if allowed is None or not RAW_READ.search(code):
            continue
        # A raw read with a BOOTYTRAP literal on this line or the next (the call may wrap)
        window = code + " " + (lines[number].split("//", 1)[0] if number < len(lines) else "")
        for literal in LITERAL.findall(window):
            if literal not in allowed:
                found.append(f"{rel}:{number}: raw read of {literal}; use switches.h")
    return sorted(found, key=lambda p: int(p.split(":")[1]))


def problems(defs):
    found = []
    seen = set()
    for d in defs:
        if d[0] in seen:
            found.append(f"switches.def: {d[0]} is defined twice")
        seen.add(d[0])
        if d[1] not in TYPES and not d[1].startswith("choice("):
            found.append(f"switches.def: {d[0]} has unknown type {d[1]}")
        if d[3] not in CATEGORIES:
            found.append(f"switches.def: {d[0]} has unknown category {d[3]}")
    macros = compile_macros()
    for rel, path in code_files():
        with open(path, encoding="utf-8", errors="replace") as f:
            found += problems_in(rel, f.read().splitlines(), defs, macros)
    try:
        with open(DOCS, encoding="utf-8") as f:
            if f.read() != render(defs):
                found.append("docs/switches.md is stale: python -I tools/switches.py docs")
    except FileNotFoundError:
        found.append("docs/switches.md is missing: python -I tools/switches.py docs")
    return found


def main(argv):
    defs = definitions()
    if len(argv) > 1 and argv[1] == "docs":
        with open(DOCS, "w", encoding="utf-8", newline="\n") as f:
            f.write(render(defs))
        print(f"wrote {os.path.relpath(DOCS, ROOT)}: {len(defs)} switches")
        return 0
    found = problems(defs)
    for p in found:
        print(p)
    print(f"{len(defs)} switches, {len(found)} problem(s)")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
