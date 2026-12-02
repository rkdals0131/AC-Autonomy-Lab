"""Driving lines from the cones: corridor, slalom sides, centred and minimum-curvature paths.

The path is a lateral offset n(s) (+left) from the reference centerline at every centerline point:
    P_i = C_i + n_i * N_i
Bounds come from the boundary cones (interpolated along s) minus the car's half width and a clearance.
'center' cones (slaloms) are obstacles: consecutive ones are passed on alternating sides.
Both paths minimise the squared second difference (~ curvature^2) of P under these bounds; the centred
path also pulls towards the middle of the free interval. Any blend of the two stays feasible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from track import Track


@dataclass
class Obstacle:
    s0: float
    s1: float
    dmin: float
    dmax: float
    cones: list[int]
    side: int = 0      # +1 pass on the left, -1 on the right
    group: int = 0


@dataclass
class Lines:
    lo: np.ndarray                 # lower bound of n (right side)
    hi: np.ndarray                 # upper bound of n (left side)
    cone_left: np.ndarray          # left cone line offset at each point (corridor)
    cone_right: np.ndarray         # right cone line offset (negative)
    n_center: np.ndarray
    n_mincurv: np.ndarray
    obstacles: list[Obstacle] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def offsets(self, blend: float) -> np.ndarray:
        b = min(max(blend, 0.0), 1.0)
        return (1.0 - b) * self.n_center + b * self.n_mincurv


def cone_frame(track: Track) -> tuple[np.ndarray, np.ndarray]:
    s = np.zeros(len(track.cones_xy))
    d = np.zeros(len(track.cones_xy))
    for i, (x, y) in enumerate(track.cones_xy):
        pr = track.project(float(x), float(y))
        s[i], d[i] = pr.s, pr.d
    return s, d


def _periodic_interp(track: Track, s: np.ndarray, v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    if len(s) < 2:
        return fallback.copy()
    o = np.argsort(s)
    return np.interp(track.s, s[o], v[o], period=track.length)


def _corridor_side(track: Track, s: np.ndarray, d: np.ndarray, width: np.ndarray, sign: int,
                   warnings: list[str], name: str, near_m: float = 3.0) -> np.ndarray:
    """Signed offset of one boundary at every point. The track JSON width runs parallel to the cone line plus a
    constant padding (cone2track: ~1 m); the padding is measured near the cones and removed, so stretches
    without boundary cones (slaloms, long sweeps) still get a sensible edge."""
    if len(s) == 0:
        return sign * width.copy()
    interp = sign * _periodic_interp(track, s, d, width)
    ss = np.sort(s)
    pos = np.searchsorted(ss, track.s) % len(ss)
    gap = np.minimum(np.abs((ss[pos] - track.s + track.length / 2) % track.length - track.length / 2),
                     np.abs((ss[pos - 1] - track.s + track.length / 2) % track.length - track.length / 2))
    near = gap < near_m
    if near.sum() < 10:
        return sign * interp
    pad = float(np.median(width[near] - interp[near]))
    spread = float(np.percentile(width[near] - interp[near], 90) - np.percentile(width[near] - interp[near], 10))
    if spread > 0.5:
        warnings.append(f"{name} edge: JSON width vs cone line varies by {spread:.2f} m; using the cone line")
        return sign * interp
    return sign * (width - pad)


def find_obstacles(track: Track, s: np.ndarray, d: np.ndarray, merge_gap: float = 3.0,
                   group_gap: float = 16.0) -> list[Obstacle]:
    idx = [i for i, side in enumerate(track.cone_sides) if side == "center"]
    if not idx:
        return []
    idx.sort(key=lambda i: s[i])
    obs: list[Obstacle] = []
    for i in idx:
        if obs and s[i] - obs[-1].s1 < merge_gap:
            o = obs[-1]
            o.s1 = max(o.s1, s[i])
            o.dmin, o.dmax = min(o.dmin, d[i]), max(o.dmax, d[i])
            o.cones.append(i)
        else:
            obs.append(Obstacle(s0=s[i], s1=s[i], dmin=d[i], dmax=d[i], cones=[i]))
    g = 0
    for k, o in enumerate(obs):
        if k > 0 and o.s0 - obs[k - 1].s1 > group_gap:
            g += 1
        o.group = g
    return obs


def box_qp(H: np.ndarray, f: np.ndarray, lo: np.ndarray, hi: np.ndarray, x0: np.ndarray,
           iters: int = 200, tol: float = 1e-9) -> np.ndarray:
    """min 0.5 x'Hx - f'x  s.t. lo <= x <= hi  (H symmetric positive definite). Projected Newton."""
    x = np.clip(x0, lo, hi)

    def obj(v):
        return 0.5 * v @ H @ v - f @ v

    fx = obj(x)
    for _ in range(iters):
        g = H @ x - f
        at_lo = (x <= lo + 1e-12) & (g > 0)
        at_hi = (x >= hi - 1e-12) & (g < 0)
        free = ~(at_lo | at_hi)
        if not free.any():
            break
        d = np.zeros_like(x)
        d[free] = -np.linalg.solve(H[np.ix_(free, free)], g[free])
        t = 1.0
        while t > 1e-6:
            xn = np.clip(x + t * d, lo, hi)
            fn = obj(xn)
            if fn <= fx - 1e-12 or np.allclose(xn, x):
                break
            t *= 0.5
        if fx - fn < tol * max(1.0, abs(fx)):
            x, fx = xn, fn
            break
        x, fx = xn, fn
    return x


def plan_lines(track: Track, half_width_m: float, clearance_m: float = 0.25, cone_radius_m: float = 0.12,
               front_m: float = 2.1, rear_m: float = 0.45, slalom: str = "alternate",
               center_weight: float = 0.05) -> Lines:
    warnings: list[str] = []
    s, d = cone_frame(track)
    sides = np.array(track.cone_sides)
    left_m, right_m = sides == "left", sides == "right"
    cone_left = _corridor_side(track, s[left_m], d[left_m], track.width_l, +1, warnings, "left")
    cone_right = _corridor_side(track, s[right_m], d[right_m], track.width_r, -1, warnings, "right")
    margin = half_width_m + cone_radius_m + clearance_m
    hi = cone_left - margin
    lo = cone_right + margin
    narrow = lo > hi
    if narrow.any():
        mid = 0.5 * (lo + hi)
        lo[narrow] = hi[narrow] = mid[narrow]
        warnings.append(f"{int(narrow.sum())} points narrower than the car + clearance (path pinned to the middle)")

    obstacles = find_obstacles(track, s, d) if slalom != "ignore" else []
    prev_group, prev_side = -1, 0
    for o in obstacles:
        win = _s_window(track, o.s0 - front_m - clearance_m, o.s1 + rear_m + clearance_m)
        room_l = float(np.min(hi[win])) - (o.dmax + cone_radius_m + clearance_m + half_width_m)
        room_r = (o.dmin - cone_radius_m - clearance_m - half_width_m) - float(np.max(lo[win]))
        if o.group == prev_group and prev_side != 0:
            side = -prev_side
        else:
            side = 1 if room_l >= room_r else -1
        o.side = side
        prev_group, prev_side = o.group, side
        if side > 0:
            new_lo = o.dmax + cone_radius_m + clearance_m + half_width_m
            lo[win] = np.maximum(lo[win], new_lo)
        else:
            new_hi = o.dmin - cone_radius_m - clearance_m - half_width_m
            hi[win] = np.minimum(hi[win], new_hi)
        bad = lo[win] > hi[win]
        if bad.any():
            warnings.append(f"obstacle at s={o.s0:.0f} m: not enough room on the {'left' if side > 0 else 'right'}")
            m = 0.5 * (lo[win] + hi[win])
            lo[win] = np.where(bad, m, lo[win])
            hi[win] = np.where(bad, m, hi[win])

    n_center = _smooth_path(track, lo, hi, center_weight)
    n_mincurv = _smooth_path(track, lo, hi, 1e-6)
    return Lines(lo=lo, hi=hi, cone_left=cone_left, cone_right=cone_right, n_center=n_center,
                 n_mincurv=n_mincurv, obstacles=obstacles, warnings=warnings)


def _s_window(track: Track, s0: float, s1: float) -> np.ndarray:
    rel = (track.s - s0) % track.length
    return rel <= (s1 - s0) % track.length


def _smooth_path(track: Track, lo: np.ndarray, hi: np.ndarray, center_weight: float) -> np.ndarray:
    n = track.n
    N = track.normals()
    C = track.xy
    A = np.zeros((n, n))
    i = np.arange(n)
    A[i, (i - 1) % n] = 1.0
    A[i, i] = -2.0
    A[i, (i + 1) % n] = 1.0
    Mx = A * N[:, 0][None, :]
    My = A * N[:, 1][None, :]
    ACx, ACy = A @ C[:, 0], A @ C[:, 1]
    mid = 0.5 * (lo + hi)
    H = 2.0 * (Mx.T @ Mx + My.T @ My + center_weight * np.eye(n))
    f = -2.0 * (Mx.T @ ACx + My.T @ ACy) + 2.0 * center_weight * mid
    return box_qp(H, f, lo, hi, mid)


def path_track(track: Track, offsets: np.ndarray) -> Track:
    """A Track along the offset path (driver reference). Widths are not meaningful for it."""
    xy = track.xy + offsets[:, None] * track.normals()
    w = np.full(track.n, 2.0)
    return Track(xy, w, w, track.cones_xy, track.name + " (line)", track.track_id, track.cone_sides,
                 curv_window_m=1.5, curv_smooth_m=2.0)
