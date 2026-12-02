"""Mesh builders. Geometry is built in the lab's ENU frame (x east, y north, z up) with triangles wound
counter-clockwise about their outward normal, then converted to AC world coordinates
(X_ac, Y_ac, Z_ac) = (x, z, -y), a proper rotation that keeps the winding/normal relation.
"""
from __future__ import annotations

import math

import numpy as np

from kn5 import MAX_MESH_VERTICES, MeshData


def enu_to_ac(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.stack([v[..., 0], v[..., 2], -v[..., 1]], axis=-1)


def heading_matrix(x: float, y: float, z: float, heading: float) -> np.ndarray:
    """Dummy transform (row-major, row-vector convention) for an object at ENU (x, y, z) whose local +Z axis
    (forward) points along `heading` (rad from east, counter-clockwise) and local +Y is up. Local +X is then
    the left side (X = Y x Z). For heading pi/2 (north) the rotation is diag(-1, 1, -1): symmetric, so it reads
    the same whether a tool treats the stored matrix as rows or columns."""
    c, s = math.cos(heading), math.sin(heading)
    fwd = np.array([c, 0.0, -s])           # AC
    up = np.array([0.0, 1.0, 0.0])
    left = np.cross(up, fwd)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = left, up, fwd
    m[3, :3] = enu_to_ac(np.array([x, y, z]))
    m[np.abs(m) < 1e-12] = 0.0
    return m


class MeshBuilder:
    """Collects primitives (vertex groups + triangles) and splits them into uint16-indexable chunks."""

    def __init__(self):
        self._chunks: list[tuple[list[np.ndarray], list[np.ndarray], int]] = []
        self._new_chunk()

    def _new_chunk(self):
        self._chunks.append(([], [], 0))

    def add(self, pos: np.ndarray, normal: np.ndarray, uv: np.ndarray, tangent: np.ndarray, tris: np.ndarray) -> None:
        pos, normal = np.asarray(pos, float).reshape(-1, 3), np.asarray(normal, float).reshape(-1, 3)
        uv, tangent = np.asarray(uv, float).reshape(-1, 2), np.asarray(tangent, float).reshape(-1, 3)
        tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
        n = len(pos)
        if n > MAX_MESH_VERTICES:
            raise ValueError("primitive too large for one mesh")
        verts, idx, count = self._chunks[-1]
        if count + n > MAX_MESH_VERTICES:
            self._new_chunk()
            verts, idx, count = self._chunks[-1]
        nrm = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        tan = tangent / np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        verts.append(np.hstack([enu_to_ac(pos), enu_to_ac(nrm), uv, enu_to_ac(tan)]))
        idx.append(tris + count)
        self._chunks[-1] = (verts, idx, count + n)

    @property
    def empty(self) -> bool:
        return self._chunks[0][2] == 0

    def build(self, material: int, flip_winding: bool = False, **flags) -> list[MeshData]:
        out = []
        for verts, idx, count in self._chunks:
            if count == 0:
                continue
            tris = np.vstack(idx)
            if flip_winding:
                tris = tris[:, [0, 2, 1]]
            out.append(MeshData(vertices=np.vstack(verts).astype(np.float32), indices=tris.reshape(-1).astype(np.uint16),
                                material=material, **flags))
        return out


# ------------------------------------------------------------------ ground
def grid(builder: MeshBuilder, x0: float, x1: float, y0: float, y1: float, cell: float, uv_m: float,
         keep=None, z: float = 0.0) -> int:
    """Flat, upward-facing grid of square cells; `keep(cx, cy)` selects cells by centre. Only used vertices
    are emitted. Returns the number of cells."""
    nx, ny = int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))
    xs, ys = x0 + cell * np.arange(nx + 1), y0 + cell * np.arange(ny + 1)
    cells = [(i, j) for j in range(ny) for i in range(nx)
             if keep is None or keep(x0 + (i + 0.5) * cell, y0 + (j + 0.5) * cell)]
    if not cells:
        return 0
    # split into row bands so a chunk never exceeds the vertex limit
    band_rows = max(1, (MAX_MESH_VERTICES // (nx + 1)) - 2)
    for jb in range(0, ny, band_rows):
        band = [(i, j) for i, j in cells if jb <= j < jb + band_rows]
        if not band:
            continue
        used = sorted({(i + di, j + dj) for i, j in band for di in (0, 1) for dj in (0, 1)})
        index = {k: n for n, k in enumerate(used)}
        pos = np.array([[xs[i], ys[j], z] for i, j in used])
        tris = []
        for i, j in band:
            a, b, c, d = index[(i, j)], index[(i + 1, j)], index[(i + 1, j + 1)], index[(i, j + 1)]
            tris += [(a, b, c), (a, c, d)]
        n = len(pos)
        builder.add(pos, np.tile([0.0, 0.0, 1.0], (n, 1)), np.stack([pos[:, 0] / uv_m, -pos[:, 1] / uv_m], axis=1),
                    np.tile([1.0, 0.0, 0.0], (n, 1)), np.array(tris))
    return len(cells)


def frame_ring(builder: MeshBuilder, inner: tuple[float, float, float, float], outer: float, uv_m: float,
               z: float = 0.0) -> None:
    """Large flat square of half size `outer` with the rectangle `inner` (x0, x1, y0, y1) cut out."""
    x0, x1, y0, y1 = inner
    o = outer
    pos = np.array([[-o, -o, z], [o, -o, z], [o, o, z], [-o, o, z],
                    [x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    # outer corners 0..3 (SW, SE, NE, NW), inner corners 4..7 (SW, SE, NE, NW); four trapezoids, CCW from above
    tris = [(0, 1, 5), (0, 5, 4),   # south band
            (1, 2, 6), (1, 6, 5),   # east band
            (2, 3, 7), (2, 7, 6),   # north band
            (3, 0, 4), (3, 4, 7)]   # west band
    n = len(pos)
    builder.add(pos, np.tile([0.0, 0.0, 1.0], (n, 1)), np.stack([pos[:, 0] / uv_m, -pos[:, 1] / uv_m], axis=1),
                np.tile([1.0, 0.0, 0.0], (n, 1)), np.array(tris))


def paint_line(builder: MeshBuilder, a, b, width: float, z: float = 0.01) -> None:
    """Flat painted stripe from a to b (ENU xy), `width` across, slightly above the road."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    n = np.array([-d[1], d[0]]) * 0.5 * width
    quad = [a - n, b - n, b + n, a + n]
    pos = np.array([[p[0], p[1], z] for p in quad])
    builder.add(pos, np.tile([0.0, 0.0, 1.0], (4, 1)), np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float),
                np.tile([d[0], d[1], 0.0], (4, 1)), np.array([(0, 1, 2), (0, 2, 3)]))


# ------------------------------------------------------------------ cones
CONE_SIZES = {
    # height, base plate side, body radius at the plate, body radius at the tip
    "small": (0.325, 0.228, 0.090, 0.018),
    "large": (0.505, 0.285, 0.115, 0.022),
}


def cone(builder: MeshBuilder, x: float, y: float, size: str = "small", segments: int = 12) -> None:
    """Traffic cone standing on (x, y): square base plate plus a frustum and a small top cap.
    UV v runs from 0 at the tip to 1 at the ground, u around the body."""
    H, side, r0, r1 = CONE_SIZES[size]
    t = 0.02                       # plate thickness
    hs = 0.5 * side
    pos, nrm, uv, tan, tris = [], [], [], [], []

    def quad(p, n_, u_dir, v_val):
        base = len(pos)
        pos.extend(p)
        nrm.extend([n_] * 4)
        tan.extend([u_dir] * 4)
        uv.extend([(0.0, v_val), (1.0, v_val), (1.0, v_val), (0.0, v_val)])
        tris.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])

    # plate top (normal up) and four sides (outward), counter-clockwise seen from outside
    quad([(x - hs, y - hs, t), (x + hs, y - hs, t), (x + hs, y + hs, t), (x - hs, y + hs, t)], (0, 0, 1), (1, 0, 0), 1.0)
    quad([(x - hs, y - hs, 0), (x + hs, y - hs, 0), (x + hs, y - hs, t), (x - hs, y - hs, t)], (0, -1, 0), (1, 0, 0), 1.0)
    quad([(x + hs, y - hs, 0), (x + hs, y + hs, 0), (x + hs, y + hs, t), (x + hs, y - hs, t)], (1, 0, 0), (0, 1, 0), 1.0)
    quad([(x + hs, y + hs, 0), (x - hs, y + hs, 0), (x - hs, y + hs, t), (x + hs, y + hs, t)], (0, 1, 0), (-1, 0, 0), 1.0)
    quad([(x - hs, y + hs, 0), (x - hs, y - hs, 0), (x - hs, y - hs, t), (x - hs, y + hs, t)], (-1, 0, 0), (0, -1, 0), 1.0)

    # body: rings at the plate and at the tip, seam duplicated for the texture wrap
    slope = (r0 - r1) / (H - t)
    base = len(pos)
    for k in range(segments + 1):
        a = 2.0 * math.pi * k / segments
        ca, sa = math.cos(a), math.sin(a)
        n_ = (ca, sa, slope)
        for r, z, v in ((r0, t, 1.0 - t / H), (r1, H, 0.0)):
            pos.append((x + r * ca, y + r * sa, z))
            nrm.append(n_)
            tan.append((-sa, ca, 0.0))
            uv.append((k / segments, v))
    for k in range(segments):
        b0, t0, b1, t1 = base + 2 * k, base + 2 * k + 1, base + 2 * k + 2, base + 2 * k + 3
        tris.extend([(b0, b1, t1), (b0, t1, t0)])

    # top cap (fan, normal up)
    centre = len(pos)
    pos.append((x, y, H))
    nrm.append((0, 0, 1))
    tan.append((1, 0, 0))
    uv.append((0.5, 0.0))
    for k in range(segments):
        a = 2.0 * math.pi * k / segments
        pos.append((x + r1 * math.cos(a), y + r1 * math.sin(a), H))
        nrm.append((0, 0, 1))
        tan.append((1, 0, 0))
        uv.append((k / segments, 0.0))
    for k in range(segments):
        tris.append((centre, centre + 1 + k, centre + 1 + (k + 1) % segments))

    builder.add(np.array(pos), np.array(nrm), np.array(uv), np.array(tan), np.array(tris))
