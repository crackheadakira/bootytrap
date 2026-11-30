"""Every BOOTYTRAP_* switch the runtime reads is defined in runtime/core/switches.def and read through switches.h.

    python -I tests/test_docs_env_vars.py

Runs tools/switches.py's checks:
- no raw getenv / GetEnvironmentVariable of a BOOTYTRAP_ name outside switches.h, apart from the internal handshakes;
- every BOOTYTRAP_ literal and sw:: name in the runtime has a definition;
- docs/switches.md is what the definitions produce.

Also checks that every GTA6RT_* / BOOTYTRAP_* name make_game.py reads is named in a tracked Markdown file. Sources
and Markdown only: no build, no GPU, no game files.
"""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import switches  # noqa: E402

LITERAL = re.compile(r"""["']((?:BOOTYTRAP|GTA6RT)_[A-Z0-9_]+)["']""")


class SwitchesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.defs = switches.definitions()

    def test_the_definitions_parse(self):
        # A changed SWITCH(...) shape must not turn the checks below into no-ops
        names = {d[0] for d in self.defs}
        self.assertGreaterEqual(len(names), 100)
        for known in ("UNIMPLEMENTED", "D3D12", "DEVICE_TYPE", "SHARED_TARGETS"):
            self.assertIn(known, names)

    def test_the_runtime_reads_switches_only_through_the_registry(self):
        found = switches.problems(self.defs)
        self.assertEqual(found, [], "\n".join(found))

    def test_a_raw_read_and_an_undefined_name_are_reported(self):
        defs = [("ONE", "flag", "0", "diag", "x")]
        text = ('const char* v = std::getenv("BOOTYTRAP_ONE");\n'
                'if (sw::get(sw::TWO)) {}\n'
                'BT_INFO("x", "set BOOTYTRAP_THREE=1\\n");\n')
        found = switches.problems_in("runtime/shims/x.cpp", text.splitlines(), defs)
        self.assertEqual(found, ["runtime/shims/x.cpp:1: raw read of BOOTYTRAP_ONE; use switches.h",
                                 "runtime/shims/x.cpp:2: sw::TWO is not defined in switches.def",
                                 "runtime/shims/x.cpp:3: BOOTYTRAP_THREE is not defined in switches.def"])

    def test_make_game_names_are_documented(self):
        with open(os.path.join(ROOT, "make_game.py"), encoding="utf-8") as f:
            names = set(LITERAL.findall(f.read()))
        defined = {"BOOTYTRAP_" + d[0] for d in self.defs}
        pages = []
        for root, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", "build", "third_party", "node_modules", "target")]
            pages += [os.path.join(root, f) for f in files if f.endswith(".md")]
        text = "\n".join(open(p, encoding="utf-8", errors="replace").read() for p in pages)
        missing = sorted(n for n in names - defined if not re.search(rf"(?<![A-Z0-9_]){n}(?![A-Z0-9_])", text))
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
