"""Independent .kn5 reader used by the validator and the tests.

Deliberately shares no code with kn5.py: it walks the byte stream with its own cursor and returns plain
dicts, so a layout mistake in the writer is not mirrored by the reader. Supports versions 5 and 6, dummy
nodes (class 1) and static meshes (class 2); skinned meshes (class 3) are rejected (tracks do not need them).
"""
from __future__ import annotations

import struct

import numpy as np


class Kn5FormatError(ValueError):
    pass


class _Cursor:
    def __init__(self, data: bytes):
        self.buf = memoryview(data)
        self.pos = 0

    def take(self, n: int) -> memoryview:
        if n < 0 or self.pos + n > len(self.buf):
            raise Kn5FormatError(f"truncated: wanted {n} bytes at offset {self.pos} of {len(self.buf)}")
        chunk = self.buf[self.pos:self.pos + n]
        self.pos += n
        return chunk

    def i32(self) -> int:
        return struct.unpack_from("<i", self.take(4))[0]

    def u8(self) -> int:
        return self.take(1)[0]

    def flag(self) -> bool:
        b = self.u8()
        if b not in (0, 1):
            raise Kn5FormatError(f"boolean byte {b} at offset {self.pos - 1}")
        return bool(b)

    def floats(self, n: int) -> tuple[float, ...]:
        return struct.unpack_from(f"<{n}f", self.take(4 * n))

    def text(self) -> str:
        n = self.i32()
        if not 0 <= n <= 4096:
            raise Kn5FormatError(f"implausible string length {n} at offset {self.pos - 4}")
        return bytes(self.take(n)).decode("utf-8")


def read_kn5(data: bytes) -> dict:
    cur = _Cursor(data)
    if bytes(cur.take(6)) != b"sc6969":
        raise Kn5FormatError("bad magic")
    version = cur.i32()
    if version not in (5, 6):
        raise Kn5FormatError(f"unsupported version {version}")
    extra = cur.i32() if version == 6 else None

    textures = []
    for _ in range(cur.i32()):
        active = cur.i32()
        name = cur.text()
        size = cur.i32()
        textures.append({"active": active, "name": name, "data": bytes(cur.take(size))})

    materials = []
    for _ in range(cur.i32()):
        mat = {"name": cur.text(), "shader": cur.text(), "blend": cur.u8(), "alpha_tested": cur.flag(),
               "depth_mode": cur.i32(), "properties": {}, "textures": []}
        for _ in range(cur.i32()):
            pname = cur.text()
            vals = cur.floats(10)
            mat["properties"][pname] = {"A": vals[0], "B": vals[1:3], "C": vals[3:6], "D": vals[6:10]}
        for _ in range(cur.i32()):
            mat["textures"].append({"slot_name": cur.text(), "slot": cur.i32(), "texture": cur.text()})
        materials.append(mat)

    def node() -> dict:
        cls = cur.i32()
        name = cur.text()
        n_children = cur.i32()
        active = cur.flag()
        out = {"class": cls, "name": name, "active": active, "children": []}
        if cls == 1:
            out["matrix"] = np.array(cur.floats(16), dtype=float).reshape(4, 4)
        elif cls == 2:
            out["cast_shadows"], out["visible"], out["transparent"] = cur.flag(), cur.flag(), cur.flag()
            nv = cur.i32()
            if not 0 < nv <= 65535:
                raise Kn5FormatError(f"mesh {name}: vertex count {nv}")
            raw = np.frombuffer(bytes(cur.take(nv * 44)), dtype="<f4").reshape(nv, 11).astype(float)
            out["position"], out["normal"] = raw[:, 0:3], raw[:, 3:6]
            out["uv"], out["tangent"] = raw[:, 6:8], raw[:, 8:11]
            ni = cur.i32()
            out["indices"] = np.frombuffer(bytes(cur.take(ni * 2)), dtype="<u2").astype(np.int64)
            out["material"] = cur.i32()
            out["layer"] = cur.i32()
            out["lod_in"], out["lod_out"] = cur.floats(2)
            sphere = cur.floats(4)
            out["sphere_centre"], out["sphere_radius"] = np.array(sphere[:3]), sphere[3]
            out["renderable"] = cur.flag()
        else:
            raise Kn5FormatError(f"node {name}: unsupported class {cls}")
        for _ in range(n_children):
            out["children"].append(node())
        return out

    root = node()
    if cur.pos != len(cur.buf):
        raise Kn5FormatError(f"{len(cur.buf) - cur.pos} trailing bytes")
    return {"version": version, "extra": extra, "textures": textures, "materials": materials, "root": root}


def read_kn5_file(path) -> dict:
    with open(path, "rb") as f:
        return read_kn5(f.read())


def walk(node: dict, parent_world: np.ndarray | None = None):
    """Yields (node, world matrix) depth-first; matrices compose in the row-vector convention."""
    world = np.eye(4) if parent_world is None else parent_world
    if node["class"] == 1:
        world = node["matrix"] @ world
    yield node, world
    for c in node["children"]:
        yield from walk(c, world)
