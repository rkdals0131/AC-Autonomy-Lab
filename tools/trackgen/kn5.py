"""Minimal writer for the Assetto Corsa .kn5 model container (static track geometry only).

Written from the community-documented layout of the format (as used by open-source kn5 readers and
exporters); no game or mod file was decoded to build it. All values are little-endian:

    header      : b"sc6969", int32 version (5; version 6 adds one extra int32)
    textures    : int32 count, then per texture: int32 active(1), str name, int32 size, bytes[size]
    materials   : int32 count, then per material:
                  str name, str shader, u8 blend mode, u8 alpha tested, int32 depth mode,
                  int32 property count, per property: str name, f32 A, f32[2] B, f32[3] C, f32[4] D,
                  int32 texture-mapping count, per mapping: str slot name, int32 slot, str texture name
    nodes       : one root node, children follow their parent depth-first:
                  int32 class (1 = dummy, 2 = static mesh), str name, int32 child count, u8 active,
                  class 1: f32[16] local matrix (row-major, DirectX row-vector convention:
                           rows 0..2 = local X/Y/Z axes in parent space, row 3 = translation)
                  class 2: u8 cast shadows, u8 visible, u8 transparent,
                           int32 vertex count, per vertex f32[3] pos, f32[3] normal, f32[2] uv, f32[3] tangent,
                           int32 index count, u16 indices, int32 material id, int32 layer,
                           f32 lod in, f32 lod out, f32[3] bounding-sphere centre, f32 radius, u8 renderable
    str         : int32 byte length + UTF-8 bytes (no terminator)

Coordinates are AC world coordinates (X east, Y up, Z south; see docs/01). Triangles are written so that
cross(p1 - p0, p2 - p0) points along the vertex normals (counter-clockwise seen from the front side); the
generator can flip this with --winding cw if a test in the game shows the opposite convention.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

KN5_MAGIC = b"sc6969"
KN5_VERSION = 5
NODE_DUMMY = 1
NODE_MESH = 2
MAX_MESH_VERTICES = 65535  # indices are uint16


@dataclass
class Texture:
    name: str
    data: bytes


@dataclass
class ShaderProperty:
    name: str
    a: float = 0.0
    b: tuple[float, float] = (0.0, 0.0)
    c: tuple[float, float, float] = (0.0, 0.0, 0.0)
    d: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class TextureMapping:
    name: str      # shader resource, e.g. "txDiffuse"
    slot: int
    texture: str   # Texture.name


@dataclass
class Material:
    name: str
    shader: str = "ksPerPixel"
    blend_mode: int = 0        # 0 opaque, 1 alpha blend, 2 alpha to coverage
    alpha_tested: bool = False
    depth_mode: int = 0        # 0 normal, 1 read-only, 2 off
    properties: list[ShaderProperty] = field(default_factory=list)
    mappings: list[TextureMapping] = field(default_factory=list)


def ks_per_pixel(name: str, texture: str, ambient: float = 0.45, diffuse: float = 0.45, specular: float = 0.1,
                 specular_exp: float = 20.0) -> Material:
    """Plain lit, textured material with the standard ksPerPixel property set."""
    return Material(
        name=name, shader="ksPerPixel",
        properties=[ShaderProperty("ksAmbient", ambient), ShaderProperty("ksDiffuse", diffuse),
                    ShaderProperty("ksSpecular", specular), ShaderProperty("ksSpecularEXP", specular_exp),
                    ShaderProperty("ksEmissive", c=(0.0, 0.0, 0.0)), ShaderProperty("ksAlphaRef", 0.0)],
        mappings=[TextureMapping("txDiffuse", 0, texture)])


@dataclass
class Node:
    """Dummy (class 1) when `mesh` is None, otherwise a static mesh (class 2)."""
    name: str
    matrix: np.ndarray | None = None                  # 4x4, row-major, DirectX row-vector convention
    children: list["Node"] = field(default_factory=list)
    active: bool = True
    mesh: "MeshData | None" = None


@dataclass
class MeshData:
    vertices: np.ndarray       # (n, 11) float32: pos3, normal3, uv2, tangent3
    indices: np.ndarray        # (m,) uint16, m % 3 == 0
    material: int
    cast_shadows: bool = True
    visible: bool = True
    transparent: bool = False
    renderable: bool = True
    layer: int = 0
    lod_in: float = 0.0
    lod_out: float = 0.0       # 0 = no distance limit


def dummy(name: str, matrix: np.ndarray | None = None, children: list[Node] | None = None) -> Node:
    return Node(name=name, matrix=np.eye(4) if matrix is None else np.asarray(matrix, dtype=float),
                children=list(children or []))


def mesh_node(name: str, mesh: MeshData) -> Node:
    return Node(name=name, mesh=mesh)


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<i", len(raw)) + raw


def _bounding_sphere(pos: np.ndarray) -> tuple[np.ndarray, float]:
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    centre = 0.5 * (lo + hi)
    radius = float(np.sqrt(((pos - centre) ** 2).sum(axis=1)).max())
    return centre, radius


class Kn5Writer:
    def __init__(self, version: int = KN5_VERSION):
        if version not in (5, 6):
            raise ValueError("kn5 version must be 5 or 6")
        self.version = version

    def to_bytes(self, textures: list[Texture], materials: list[Material], root: Node) -> bytes:
        out = bytearray(KN5_MAGIC)
        out += struct.pack("<i", self.version)
        if self.version == 6:
            out += struct.pack("<i", 0)
        names = [t.name for t in textures]
        if len(set(names)) != len(names):
            raise ValueError("duplicate texture names")
        out += struct.pack("<i", len(textures))
        for t in textures:
            out += struct.pack("<i", 1) + _s(t.name) + struct.pack("<i", len(t.data)) + t.data
        out += struct.pack("<i", len(materials))
        for m in materials:
            for tm in m.mappings:
                if tm.texture not in names:
                    raise ValueError(f"material {m.name} maps missing texture {tm.texture}")
            out += _s(m.name) + _s(m.shader) + struct.pack("<BBi", m.blend_mode, int(m.alpha_tested), m.depth_mode)
            out += struct.pack("<i", len(m.properties))
            for p in m.properties:
                out += _s(p.name) + struct.pack("<10f", p.a, *p.b, *p.c, *p.d)
            out += struct.pack("<i", len(m.mappings))
            for tm in m.mappings:
                out += _s(tm.name) + struct.pack("<i", tm.slot) + _s(tm.texture)
        self._node(out, root, len(materials))
        return bytes(out)

    def _node(self, out: bytearray, n: Node, n_materials: int) -> None:
        if n.mesh is None:
            out += struct.pack("<i", NODE_DUMMY) + _s(n.name) + struct.pack("<iB", len(n.children), int(n.active))
            mat = np.asarray(n.matrix if n.matrix is not None else np.eye(4), dtype="<f4").reshape(4, 4)
            out += mat.tobytes(order="C")
        else:
            if n.children:
                raise ValueError("mesh nodes cannot have children here")
            m = n.mesh
            v = np.ascontiguousarray(m.vertices, dtype="<f4")
            idx = np.ascontiguousarray(m.indices, dtype="<u2")
            if v.ndim != 2 or v.shape[1] != 11:
                raise ValueError(f"{n.name}: vertices must be (n, 11)")
            if len(v) > MAX_MESH_VERTICES or len(v) == 0:
                raise ValueError(f"{n.name}: {len(v)} vertices (1..{MAX_MESH_VERTICES})")
            if len(idx) % 3 or len(idx) == 0 or int(idx.max()) >= len(v):
                raise ValueError(f"{n.name}: bad index buffer")
            if not 0 <= m.material < n_materials:
                raise ValueError(f"{n.name}: material id {m.material} out of range")
            centre, radius = _bounding_sphere(v[:, 0:3].astype(float))
            out += struct.pack("<i", NODE_MESH) + _s(n.name) + struct.pack("<iB", 0, int(n.active))
            out += struct.pack("<BBB", int(m.cast_shadows), int(m.visible), int(m.transparent))
            out += struct.pack("<i", len(v)) + v.tobytes(order="C")
            out += struct.pack("<i", len(idx)) + idx.tobytes(order="C")
            out += struct.pack("<iiff", m.material, m.layer, m.lod_in, m.lod_out)
            out += struct.pack("<4f", *centre, radius) + struct.pack("<B", int(m.renderable))
            return
        for c in n.children:
            self._node(out, c, n_materials)

    def write(self, path, textures: list[Texture], materials: list[Material], root: Node) -> int:
        data = self.to_bytes(textures, materials, root)
        with open(path, "wb") as f:
            f.write(data)
        return len(data)
