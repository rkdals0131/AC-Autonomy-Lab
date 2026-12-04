"""Verify field-for-field ABI parity between bridge/common/ac_ipc_layout.hpp and ipc_defs.lua.

Checks (no Lua interpreter needed):
  * every shared-memory struct has the same field list (type, name, array dims) on both sides;
  * the Lua field lists, laid out with ctypes (natural x64 alignment == LuaJIT FFI == MSVC x64),
    reproduce every offsetof/sizeof static_assert in the C++ header;
  * magic numbers, ABI versions, flags, enum values and mapping names match.
"""
from __future__ import annotations

import ctypes
import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CPP_HEADER = REPO_ROOT / "bridge" / "common" / "ac_ipc_layout.hpp"
LUA_DEFS = REPO_ROOT / "ac_app" / "ac_autonomy_bridge" / "ipc_defs.lua"

NESTED = ("AcWheelSample", "AcCameraStreamSlot", "AcCameraConfigSlot")
FIELD_RE = re.compile(
    r"^\s*(uint64_t|uint32_t|int32_t|float|double|char|" + "|".join(NESTED) + r")\s+"
    r"([A-Za-z_][A-Za-z0-9_]*(?:\[[A-Za-z0-9_]+\])*)\s*;"
)
ARRAY_CONSTANTS = {
    "kMaxCameras": "4",
    "kMaxOverlayPathPoints": "256",
    "kMaxOverlayMarkers": "128",
    "kSimCmdMessageLen": "96",
}

TOP_LEVEL = [
    ("AcStateShm", r"M\.STATE_LAYOUT\s*=\s*\[\[(.*?)\]\]"),
    ("AcControlShm", r"M\.CONTROL_LAYOUT\s*=\s*\[\[(.*?)\]\]"),
    ("AcOverlayShm", r"M\.OVERLAY_LAYOUT\s*=\s*\[\[(.*?)\]\]"),
    ("AcSimCmdShm", r"M\.SIMCMD_LAYOUT\s*=\s*\[\[(.*?)\]\]"),
    ("AcSimCmdExtShm", r"M\.SIMCMD_EXT_LAYOUT\s*=\s*\[\[(.*?)\]\]"),
]

# C++ constexpr name -> Lua M.<name>
CONST_PAIRS = {
    "kMagicState": "MAGIC_STATE",
    "kMagicControl": "MAGIC_CONTROL",
    "kMagicOverlay": "MAGIC_OVERLAY",
    "kAbiVersion": "ABI_VERSION",
    "kMaxCameras": "MAX_CAMERAS",
    "kMaxOverlayPathPoints": "MAX_OVERLAY_PATH",
    "kMaxOverlayMarkers": "MAX_OVERLAY_MARKERS",
    "kFlagPaused": "FLAG_PAUSED",
    "kFlagReplay": "FLAG_REPLAY",
    "kFlagPhysicsAvailable": "FLAG_PHYSICS_AVAILABLE",
    "kFlagArmed": "FLAG_ARMED",
    "kFlagOverrideActive": "FLAG_OVERRIDE_ACTIVE",
    "kAxisSteer": "AXIS_STEER",
    "kAxisPedals": "AXIS_PEDALS",
    "kAxisGear": "AXIS_GEAR",
    "kCmdFlagStampProducerClock": "CMD_FLAG_STAMP_PRODUCER_CLOCK",
    "kSimReqFlagStampProducerClock": "SIMREQ_FLAG_STAMP_PRODUCER_CLOCK",
    "kSimReqFlagExtension": "SIMREQ_FLAG_EXTENSION",
    "kSimApiRequestExtension": "SIMAPI_REQUEST_EXTENSION",
    "kMagicSimCmdExt": "MAGIC_SIMCMD_EXT",
    "kSimCmdExtAbiVersion": "SIMCMD_EXT_ABI_VERSION",
    "kSimExtFlagVelocity": "SIMEXT_FLAG_VELOCITY",
    "kMagicSimCmdRequest": "MAGIC_SIMCMD_REQUEST",
    "kMagicSimCmdAck": "MAGIC_SIMCMD_ACK",
    "kSimCmdAbiVersion": "SIMCMD_ABI_VERSION",
    "kSimCmdMessageLen": "SIMCMD_MESSAGE_LEN",
    "kSimApiSetCarPosition": "SIMAPI_SET_CAR_POSITION",
    "kSimApiSetCarVelocity": "SIMAPI_SET_CAR_VELOCITY",
    "kSimApiResetCarState": "SIMAPI_RESET_CAR_STATE",
    "kSimApiResetCar": "SIMAPI_RESET_CAR",
    "kSimApiTryToRestartSession": "SIMAPI_TRY_TO_RESTART_SESSION",
    "kSimApiTryToTeleportToPits": "SIMAPI_TRY_TO_TELEPORT_TO_PITS",
    "kSimApiIsCarResetAllowed": "SIMAPI_IS_CAR_RESET_ALLOWED",
    "kSimApiPhysicsAllowed": "SIMAPI_PHYSICS_ALLOWED",
    "kSimApiOnCarJumped": "SIMAPI_ON_CAR_JUMPED",
    "kSimApiOnSessionStart": "SIMAPI_ON_SESSION_START",
    "kSimApiRestartAssettoCorsa": "SIMAPI_RESTART_ASSETTO_CORSA",
}

# (C++ enum class, enumerator) -> Lua M.<name>
ENUM_PAIRS = {
    ("DisarmReason", "None"): "DISARM_NONE",
    ("DisarmReason", "LeaseTimeout"): "DISARM_TIMEOUT",
    ("DisarmReason", "UserBrake"): "DISARM_USER_BRAKE",
    ("DisarmReason", "UserSteer"): "DISARM_USER_STEER",
    ("DisarmReason", "PanicKeyF11"): "DISARM_PANIC_F11",
    ("DisarmReason", "GamePaused"): "DISARM_PAUSED",
    ("DisarmReason", "HostDisarm"): "DISARM_HOST",
    ("DisarmReason", "ReplayMode"): "DISARM_REPLAY",
    ("DisarmReason", "SimCommand"): "DISARM_SIM_COMMAND",
    ("SimCommand", "None"): "SIMCMD_NONE",
    ("SimCommand", "Teleport"): "SIMCMD_TELEPORT",
    ("SimCommand", "ResetToTrack"): "SIMCMD_RESET_TO_TRACK",
    ("SimCommand", "RestartSession"): "SIMCMD_RESTART_SESSION",
    ("SimCommand", "TeleportToPits"): "SIMCMD_TELEPORT_TO_PITS",
    ("SimCommand", "SetVelocity"): "SIMCMD_SET_VELOCITY",
    ("SimCommandResult", "Pending"): "SIMRES_PENDING",
    ("SimCommandResult", "Ok"): "SIMRES_OK",
    ("SimCommandResult", "NotAvailable"): "SIMRES_NOT_AVAILABLE",
    ("SimCommandResult", "Error"): "SIMRES_ERROR",
    ("SimCommandResult", "NotVerified"): "SIMRES_NOT_VERIFIED",
    ("SimCommandResult", "Rejected"): "SIMRES_REJECTED",
}

SHM_NAME_PAIRS = {
    "kShmNameState": "SHM_STATE_NAME",
    "kShmNameControl": "SHM_CONTROL_NAME",
    "kShmNameOverlay": "SHM_OVERLAY_NAME",
    "kShmNameSimCmd": "SHM_SIMCMD_NAME",
    "kShmNameSimCmdExt": "SHM_SIMCMD_EXT_NAME",
}

CTYPE_MAP = {
    "uint64_t": ctypes.c_uint64,
    "uint32_t": ctypes.c_uint32,
    "int32_t": ctypes.c_int32,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "char": ctypes.c_char,
}


def extract_cpp_struct_fields(text: str, struct_name: str) -> list[tuple[str, str]]:
    m = re.search(rf"struct\s+{struct_name}\s*\{{(.*?)\}};", text, re.S)
    assert m, f"Missing C++ struct {struct_name}"
    fields = []
    for line in m.group(1).splitlines():
        line = line.split("//", 1)[0].strip()
        fm = FIELD_RE.match(line)
        if fm:
            name = fm.group(2)
            for const, value in ARRAY_CONSTANTS.items():
                name = name.replace(f"[{const}]", f"[{value}]")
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


def parse_int(expr: str) -> int:
    expr = expr.strip()
    shift = re.fullmatch(r"(\w+?)u?\s*<<\s*(\d+)", expr)
    if shift:
        return parse_int(shift.group(1)) << int(shift.group(2))
    return int(expr.rstrip("uU"), 0)


def cpp_constants(text: str) -> dict[str, int]:
    out = {}
    for m in re.finditer(r"constexpr\s+(?:uint32_t|size_t|uint64_t)\s+(k\w+)\s*=\s*([^;]+);", text):
        out[m.group(1)] = parse_int(m.group(2))
    return out


def cpp_enums(text: str) -> dict[tuple[str, str], int]:
    out = {}
    for m in re.finditer(r"enum\s+class\s+(\w+)\s*:\s*uint32_t\s*\{(.*?)\};", text, re.S):
        for line in m.group(2).splitlines():
            line = line.split("//", 1)[0].strip()
            em = re.match(r"(\w+)\s*=\s*([^,]+),?", line)
            if em:
                out[(m.group(1), em.group(1))] = parse_int(em.group(2))
    return out


def lua_constants(text: str) -> dict[str, int]:
    return {m.group(1): int(m.group(2), 0) for m in re.finditer(r"^M\.(\w+)\s*=\s*(0x[0-9A-Fa-f]+|\d+)\s*$", text, re.M)}


def build_ctypes_struct(name: str, fields: list[tuple[str, str]], nested: dict[str, type]) -> type:
    cfields = []
    for ftype, fname in fields:
        base = CTYPE_MAP.get(ftype) or nested[ftype]
        dims = [int(d) for d in re.findall(r"\[(\d+)\]", fname)]
        ident = fname.split("[", 1)[0]
        ctype = base
        for d in reversed(dims):
            ctype = ctype * d
        cfields.append((ident, ctype))
    return type(name, (ctypes.Structure,), {"_fields_": cfields})


class TestIpcLuaParity(unittest.TestCase):
    def setUp(self) -> None:
        self.cpp = CPP_HEADER.read_text(encoding="utf-8")
        self.lua = LUA_DEFS.read_text(encoding="utf-8")

    def test_nested_structs_match(self) -> None:
        for name in NESTED:
            cpp_f = extract_cpp_struct_fields(self.cpp, name)
            lua_f = extract_lua_block_fields(self.lua, rf"typedef\s+struct\s+{name}\s*\{{(.*?)\}}\s*{name};")
            self.assertEqual(cpp_f, lua_f, f"Mismatch in {name}")

    def test_top_level_shm_layouts_match(self) -> None:
        for cpp_name, lua_pat in TOP_LEVEL:
            cpp_f = extract_cpp_struct_fields(self.cpp, cpp_name)
            lua_f = extract_lua_block_fields(self.lua, lua_pat)
            self.assertTrue(cpp_f, f"No fields parsed for {cpp_name}")
            self.assertEqual(cpp_f, lua_f, f"Mismatch in {cpp_name}")

    def test_lua_layouts_reproduce_cpp_static_asserts(self) -> None:
        nested: dict[str, type] = {}
        for name in NESTED:
            fields = extract_lua_block_fields(self.lua, rf"typedef\s+struct\s+{name}\s*\{{(.*?)\}}\s*{name};")
            nested[name] = build_ctypes_struct(name, fields, nested)
        structs = dict(nested)
        for cpp_name, lua_pat in TOP_LEVEL:
            structs[cpp_name] = build_ctypes_struct(cpp_name, extract_lua_block_fields(self.lua, lua_pat), nested)

        checked = 0
        for m in re.finditer(r"static_assert\(\s*offsetof\((\w+),\s*(\w+)\)\s*==\s*(\d+)", self.cpp):
            struct, field, off = m.group(1), m.group(2), int(m.group(3))
            self.assertEqual(getattr(structs[struct], field).offset, off, f"{struct}.{field} offset")
            checked += 1
        for m in re.finditer(r"static_assert\(\s*sizeof\((\w+)\)\s*==\s*(\d+)", self.cpp):
            self.assertEqual(ctypes.sizeof(structs[m.group(1)]), int(m.group(2)), f"sizeof({m.group(1)})")
            checked += 1
        self.assertGreaterEqual(checked, 20)
        # The sim-command sections must keep each seqlock word 8-byte aligned.
        for field in ("req_seq_begin", "req_seq_end", "ack_seq_begin", "ack_seq_end"):
            self.assertEqual(getattr(structs["AcSimCmdShm"], field).offset % 8, 0, field)
        for field in ("seq_begin", "seq_end"):
            self.assertEqual(getattr(structs["AcSimCmdExtShm"], field).offset % 8, 0, field)

    def test_constants_and_enums_match(self) -> None:
        cpp_c = cpp_constants(self.cpp)
        cpp_e = cpp_enums(self.cpp)
        lua_c = lua_constants(self.lua)
        for cpp_name, lua_name in CONST_PAIRS.items():
            self.assertIn(cpp_name, cpp_c, f"C++ constant {cpp_name} missing")
            self.assertIn(lua_name, lua_c, f"Lua constant {lua_name} missing")
            self.assertEqual(cpp_c[cpp_name], lua_c[lua_name], f"{cpp_name} != M.{lua_name}")
        for key, lua_name in ENUM_PAIRS.items():
            self.assertIn(key, cpp_e, f"C++ enum {key} missing")
            self.assertIn(lua_name, lua_c, f"Lua constant {lua_name} missing")
            self.assertEqual(cpp_e[key], lua_c[lua_name], f"{key} != M.{lua_name}")
        # every enumerator of the shared enums has a Lua mirror
        for key in cpp_e:
            if key[0] in ("DisarmReason", "SimCommand", "SimCommandResult"):
                self.assertIn(key, ENUM_PAIRS, f"Enumerator {key} has no Lua mirror")

    def test_shm_names_match(self) -> None:
        for cpp_name, lua_name in SHM_NAME_PAIRS.items():
            cm = re.search(rf'{cpp_name}\s*=\s*L"Local\\\\(\w+)"', self.cpp)
            lm = re.search(rf"M\.{lua_name}\s*=\s*'(\w+)'", self.lua)
            self.assertTrue(cm, f"C++ {cpp_name} missing")
            self.assertTrue(lm, f"Lua {lua_name} missing")
            self.assertEqual(cm.group(1), lm.group(1), f"{cpp_name} != {lua_name}")


if __name__ == "__main__":
    unittest.main()
