"""Open reference path (start -> finish) with the same interface the driver uses on a closed Track.

Built from primitives (lines and arcs) for courses defined by geometry, such as the skidpad figure-8.
Self-crossing routes are fine: projection searches a window after the previous index first.
"""
from __future__ import annotations

import math

import numpy as np

from track import Projection, wrap_pi


class Route:
    closed = False

    def __init__(self, xy: np.ndarray, curvature: np.ndarray | None = None, name: str = "route"):
        xy = np.asarray(xy, dtype=float)
        keep = np.concatenate([[True], np.hypot(*np.diff(xy, axis=0).T) > 1e-6])
        xy = xy[keep]
        self.name = name
        self.xy = xy
        self.n = len(xy)
        seg = np.diff(xy, axis=0)
        seg = np.vstack([seg, seg[-1:]])  # last point continues straight (index n-1 is a 1-point stub)
        self.seg_len = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)
        self.seg_dir = seg / self.seg_len[:, None]
        self.seg_heading = np.arctan2(seg[:, 1], seg[:, 0])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len[:-1])])
        self.length = float(self.s[-1])
        self.curvature = (np.asarray(curvature, dtype=float)[keep] if curvature is not None
                          else self._curvature())
        self.width_l = np.full(self.n, 50.0)
        self.width_r = np.full(self.n, 50.0)
        # (param, s0, s1, after_only): where the driver ramps its lateral acceleration (see PathDriver._profile)
        self.ramp_windows: list[tuple[str, float, float, bool]] = []

    def _curvature(self) -> np.ndarray:
        h = self.seg_heading
        k = np.zeros(self.n)
        k[1:-1] = [wrap_pi(h[i] - h[i - 1]) / max(0.5 * (self.seg_len[i] + self.seg_len[i - 1]), 1e-6)
                   for i in range(1, self.n - 1)]
        return k

    def wrap_s(self, s: float) -> float:
        return min(max(s, 0.0), self.length)

    def index_at(self, s: float) -> int:
        return int(min(max(np.searchsorted(self.s, self.wrap_s(s), side="right") - 1, 0), self.n - 2))

    def point_at(self, s: float) -> tuple[float, float]:
        if s > self.length:  # beyond the end: continue straight
            x, y = self.xy[-1] + (s - self.length) * self.seg_dir[-1]
            return float(x), float(y)
        s = self.wrap_s(s)
        i = self.index_at(s)
        t = (s - self.s[i]) / self.seg_len[i]
        p = self.xy[i] + t * (self.xy[i + 1] - self.xy[i])
        return float(p[0]), float(p[1])

    def pose_at(self, s: float) -> tuple[float, float, float]:
        x, y = self.point_at(s)
        return x, y, float(self.seg_heading[self.index_at(s)])

    def interp(self, values: np.ndarray, s: float) -> float:
        s = self.wrap_s(s)
        i = self.index_at(s)
        t = (s - self.s[i]) / self.seg_len[i]
        return float(values[i] + t * (values[i + 1] - values[i]))

    def project(self, x: float, y: float, hint: int | None = None, window: tuple[int, int] = (-10, 80)) -> Projection:
        if hint is not None:
            lo, hi = max(0, hint + window[0]), min(self.n - 1, hint + window[1])
            pr = self._project_on(np.arange(lo, hi), x, y)
            if abs(pr.d) < 6.0:
                return pr
        return self._project_on(np.arange(self.n - 1), x, y)

    def _project_on(self, idx: np.ndarray, x: float, y: float) -> Projection:
        p = self.xy[idx]
        u = self.seg_dir[idx]
        L = self.seg_len[idx]
        rel = np.stack([x - p[:, 0], y - p[:, 1]], axis=1)
        t = np.clip((rel * u).sum(axis=1), 0.0, L)
        d2 = (x - p[:, 0] - u[:, 0] * t) ** 2 + (y - p[:, 1] - u[:, 1] * t) ** 2
        j = int(np.argmin(d2))
        i = int(idx[j])
        d = float(u[j, 0] * rel[j, 1] - u[j, 1] * rel[j, 0])
        return Projection(index=i, s=float(self.s[i] + t[j]), d=d, heading=float(self.seg_heading[i]),
                          width_l=50.0, width_r=50.0)

    def normals(self) -> np.ndarray:
        return np.stack([-self.seg_dir[:, 1], self.seg_dir[:, 0]], axis=1)


def clothoid(h0: float, k0: float, k1: float, length: float, n: int = 2000):
    """Clothoid from the origin with heading h0, curvature linear from k0 to k1 over `length`.
    Returns (s, x, y, heading, curvature) sampled at n + 1 points (trapezoidal integration)."""
    s = np.linspace(0.0, length, n + 1)
    dk = (k1 - k0) / length if length > 0 else 0.0
    h = h0 + k0 * s + 0.5 * dk * s * s
    ds = length / n
    c, sn = np.cos(h), np.sin(h)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * ds)])
    y = np.concatenate([[0.0], np.cumsum(0.5 * (sn[1:] + sn[:-1]) * ds)])
    return s, x, y, h, k0 + dk * s


def clothoid_end(h0: float, k0: float, k1: float, length: float) -> tuple[np.ndarray, float]:
    _, x, y, h, _ = clothoid(h0, k0, k1, length)
    return np.array([x[-1], y[-1]]), float(h[-1])


class RouteBuilder:
    """Concatenates lines, arcs and clothoids sampled every `step` metres, keeping the exact curvature of each
    piece."""

    def __init__(self, x: float, y: float, step: float = 0.25):
        self.pts = [(x, y)]
        self.kappa = [0.0]
        self.step = step

    @property
    def end(self) -> np.ndarray:
        return np.array(self.pts[-1])

    @property
    def length(self) -> float:
        p = np.array(self.pts)
        return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0

    def line_to(self, x: float, y: float) -> "RouteBuilder":
        p0 = self.end
        L = float(np.hypot(x - p0[0], y - p0[1]))
        n = max(1, int(math.ceil(L / self.step)))
        for k in range(1, n + 1):
            self.pts.append(tuple(p0 + (np.array([x, y]) - p0) * k / n))
            self.kappa.append(0.0)
        return self

    def arc(self, cx: float, cy: float, sweep_rad: float) -> "RouteBuilder":
        """Arc around (cx, cy) from the current end point; sweep > 0 counter-clockwise, < 0 clockwise."""
        p0 = self.end
        r = float(np.hypot(p0[0] - cx, p0[1] - cy))
        a0 = math.atan2(p0[1] - cy, p0[0] - cx)
        n = max(1, int(math.ceil(abs(sweep_rad) * r / self.step)))
        kap = math.copysign(1.0 / r, sweep_rad)
        for k in range(1, n + 1):
            a = a0 + sweep_rad * k / n
            self.pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
            self.kappa.append(kap)
        return self

    def clothoid(self, h0: float, k0: float, k1: float, length: float) -> "RouteBuilder":
        """Clothoid from the current end point with heading h0 and curvature linear from k0 to k1."""
        p0 = self.end
        s, x, y, _, k = clothoid(h0, k0, k1, length)
        n = max(1, int(math.ceil(length / self.step)))
        for j in range(1, n + 1):
            sj = length * j / n
            self.pts.append((p0[0] + float(np.interp(sj, s, x)), p0[1] + float(np.interp(sj, s, y))))
            self.kappa.append(float(np.interp(sj, s, k)))
        return self

    def build(self, name: str = "route") -> Route:
        return Route(np.array(self.pts), np.array(self.kappa), name=name)
