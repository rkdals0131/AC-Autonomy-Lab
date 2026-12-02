"""The generated Python bindings of ac_msgs must import (a field named after a Python keyword breaks them)."""
from __future__ import annotations

import importlib
import importlib.util
import unittest


@unittest.skipIf(importlib.util.find_spec("ac_msgs") is None, "ac_msgs not built (pixi run build)")
class TestRosMsgsImport(unittest.TestCase):
    def test_import_all(self) -> None:
        for mod in ("ac_msgs.msg", "ac_msgs.srv"):
            importlib.import_module(mod)


if __name__ == "__main__":
    unittest.main()
