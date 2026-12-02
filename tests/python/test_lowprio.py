"""apps/laplab lowprio.py: pool workers run at below-normal priority on Windows."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import lowprio  # noqa: E402


class LowPrioTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "win32", "Windows priority classes")
    def test_pool_workers_are_below_normal(self):
        with lowprio.low_priority_pool(1) as ex:
            self.assertEqual(ex.submit(lowprio.priority_class).result(), lowprio.BELOW_NORMAL_PRIORITY_CLASS)


if __name__ == "__main__":
    unittest.main()
