"""Verify field-for-field ABI parity between bridge/common/ac_ipc_layout.hpp and ipc_defs.lua."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CPP_HEADER = REPO_ROOT / "bridge" / "common" / "ac_ipc_layout.hpp"
LUA_DEFS = REPO_ROOT / "ac_app" / "ac_autonomy_bridge" / "ipc_defs.lua"

FIELD_RE = re.compile(
    r"^\s*(uint64_t|uint32_t|int32_t|float|double|char|AcWheelSample|AcCameraStreamSlot|AcCameraConfigSlot)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*(?:\[[A-Za-z0-9_]+\])*)\s*;"
)


def extract_cpp_struct_fields(text: str, struct_name: str) -> list[tuple[str, str]]:
    m = re.search(rf"struct\s+{struct_name}\s*\{{(.*?)\}};", text, re.S)
    assert m, f"Missing C++ struct {struct_name}"
    fields = []
    for line in m.group(1).splitlines():
        line = line.split("//", 1)[0].strip()
        fm = FIELD_RE.match(line)
        if fm:
            name = fm.group(2)
            name = name.replace("[kMaxCameras]", "[4]")
            name = name.replace("[kMaxOverlayPathPoints]", "[256]")
            name = name.replace("[kMaxOverlayMarkers]", "[128]")
            fields.append((fm.group(1), name))
    return fields


def extract_lua_block_fields(text: str, pattern: str) -> list[tuple[str, str]]:
    m = re.search(pattern, text, re.S)
    assert m, f"Missing Lua block matching {pattern}"
    fields = []
    for line in m.group(1).splitlines():
        line = line.split("--", 1)[0].strip()
        fm = FIELD_RE.match(line)
        if fm:
            fields.append((fm.group(1), fm.group(2)))
    return fields


class TestIpcLuaParity(unittest.TestCase):
    def setUp(self) -> None:
        self.cpp = CPP_HEADER.read_text(encoding="utf-8")
        self.lua = LUA_DEFS.read_text(encoding="utf-8")

    def test_nested_structs_match(self) -> None:
        for name in ("AcWheelSample", "AcCameraStreamSlot", "AcCameraConfigSlot"):
            cpp_f = extract_cpp_struct_fields(self.cpp, name)
            lua_f = extract_lua_block_fields(self.lua, rf"typedef\s+struct\s+{name}\s*\{{(.*?)\}}\s*{name};")
            self.assertEqual(cpp_f, lua_f, f"Mismatch in {name}")

    def test_top_level_shm_layouts_match(self) -> None:
        pairs = [
            ("AcStateShm", r"M\.STATE_LAYOUT\s*=\s*\[\[(.*?)\]\]"),
            ("AcControlShm", r"M\.CONTROL_LAYOUT\s*=\s*\[\[(.*?)\]\]"),
            ("AcOverlayShm", r"M\.OVERLAY_LAYOUT\s*=\s*\[\[(.*?)\]\]"),
        ]
        for cpp_name, lua_pat in pairs:
            cpp_f = extract_cpp_struct_fields(self.cpp, cpp_name)
            lua_f = extract_lua_block_fields(self.lua, lua_pat)
            self.assertEqual(cpp_f, lua_f, f"Mismatch in {cpp_name}")


if __name__ == "__main__":
    unittest.main()
