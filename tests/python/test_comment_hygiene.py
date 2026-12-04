"""Comment hygiene: tools/lint_comments.py on the real tree reports nothing, and it flags slop in a seeded tree."""
from __future__ import annotations

import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import lint_comments  # noqa: E402

SEEDED = {
    "a.py": '''
        """Module."""
        URL = "http://x/#for now"   # string, not a comment
        TAG = "A4"


        def f(x):
            """Five
            lines
            of
            doc
            string."""
            # one
            # two
            # three
            # four
            return x  # the earlier MPC did this, A2 found it (docs/10 section 15.8)


        def g():
            # EXT(Windows): timer resolution is 15.6 ms unless timeBeginPeriod raises it; the loop below
            # sleeps in 1 ms steps, so it needs the raised resolution for the whole run
            # and restores it on exit
            # last line
            # EXT(Mars): unknown boundary
            return "L2 norm"   # F1 score, L2 norm, skidpad laps R2 + L2, is used to compute A4
        ''',
    "b.cpp": '''
        const char* s = "// G2b in a string";
        const long n = 1'000'000;  // rounded, as before

        /* line one
           line two
           line three
           line four */
        int x = 0;  // x
        ''',
    "c.lua": '''
        local s = "-- K1 in a string"
        local t = [[ -- R3 in a long string ]]
        --[[ block
        nothing fitted here
        ]]
        local u = 1 -- fine
        ''',
}
EXPECTED = {
    ("a.py", 7, "docstring"), ("a.py", 12, "comment-run"), ("a.py", 16, "phrase"), ("a.py", 16, "code-name"),
    ("a.py", 16, "doc-section"), ("a.py", 24, "ext-boundary"), ("b.cpp", 2, "phrase"), ("b.cpp", 4, "comment-run"),
    ("c.lua", 4, "phrase"),
}


class CommentHygiene(unittest.TestCase):
    def test_tree_is_clean(self):
        violations = lint_comments.lint_tree(ROOT)
        self.assertEqual([], [str(v) for v in violations],
                         "comments state only external constraints (CLAUDE.md); fix or shorten these")

    def test_lint_flags_seeded_slop(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            for name, src in SEEDED.items():
                (root / name).write_text(textwrap.dedent(src).lstrip("\n"), encoding="utf-8")
            got = {(v.path, v.line, v.rule) for v in lint_comments.lint_tree(root)}
        self.assertEqual(EXPECTED, got)


if __name__ == "__main__":
    unittest.main()
