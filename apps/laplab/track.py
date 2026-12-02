"""Track geometry for lap episodes: centerline in the driving direction, progress, corridor and cones.

All coordinates are the ROS world frame (ENU, metres) used by ac_relay: the same frame as the x/y of
tracks/<id>.json. Index 0 of the centerline is the start/finish line, points run in the driving direction.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TRACKS_DIR = REPO / "tracks"


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class Projection:
    """Closest point of the centerline to a position."""
    index: int        # segment start index (segment index -> index + 1)
    s: float          # arc length from the start line along the driving direction, [0, length)
    d: float          # signed lateral offset, + left of the driving direction
    heading: float    # segment heading (rad, ENU)
    width_l: float    # corridor half width to the left edge at this point
    width_r: float


class Track:
    def __init__(self, xy: np.ndarray, width_l: np.ndarray, width_r: np.ndarray, cones_xy: np.ndarray,
                 name: str = "", track_id: str = "", cone_sides: list[str] | None = None,
                 curv_window_m: float = 3.0, curv_smooth_m: float = 4.0):
        xy = np.asarray(xy, dtype=float)
        if len(xy) > 2 and np.hypot(*(xy[-1] - xy[0])) < 0.05:
            xy, width_l, width_r = xy[:-1], width_l[:-1], width_r[:-1]
        if len(xy) < 4:
            raise ValueError("centerline needs at least 4 points")
        self.name = name
        self.track_id = track_id
        self.xy = xy
        self.n = len(xy)
        self.width_l = np.asarray(width_l, dtype=float)
        self.width_r = np.asarray(width_r, dtype=float)
        self.cones_xy = np.asarray(cones_xy, dtype=float).reshape(-1, 2)
        # 'left' / 'right' / 'center' relative to the driving direction ('' = unknown)
        self.cone_sides = list(cone_sides) if cone_sides is not None else [""] * len(self.cones_xy)
        nxt = np.roll(xy, -1, axis=0)
        seg = nxt - xy
        self.seg_len = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-6)
        self.seg_dir = seg / self.seg_len[:, None]
        self.seg_heading = np.arctan2(seg[:, 1], seg[:, 0])
        self.s = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
        self.length = float(self.seg_len.sum())
        self.curvature = self._curvature(curv_window_m, curv_smooth_m)

    # ---------------------------------------------------------------- loading
    @staticmethod
    def from_json_dict(j: dict, track_id: str = "", reverse: bool | None = None) -> "Track":
        """Builds the track from a cone2track JSON (tracks/<id>.json). meta.start.reverse flips the point order."""
        proj = j.get("projection", {})
        lat0, lng0 = proj.get("lat0", 0.0), proj.get("lng0", 0.0)
        mlat, mlng = proj.get("mlat", 110540.0), proj.get("mlng", 1.0)
        cl = j["centerline"]
        if not cl.get("closed", False):
            raise ValueError("only closed tracks are supported for lap episodes")
        pts = cl["points"]
        xy = np.array([[p["x"], p["y"]] for p in pts], dtype=float)
        wl = np.array([p.get("widthL", p.get("width", 5.0) / 2.0) for p in pts], dtype=float)
        wr = np.array([p.get("widthR", p.get("width", 5.0) / 2.0) for p in pts], dtype=float)
        start = (j.get("meta") or {}).get("start") or {}
        if reverse is None:
            reverse = bool(start.get("reverse", False))
        if "lat" in start and "lng" in start:
            sx, sy = (start["lng"] - lng0) * mlng, (start["lat"] - lat0) * mlat
            i0 = int(np.argmin(np.hypot(xy[:, 0] - sx, xy[:, 1] - sy)))
        else:
            i0 = 0
        xy, wl, wr = np.roll(xy, -i0, axis=0), np.roll(wl, -i0), np.roll(wr, -i0)
        if reverse:
            # Driving direction is against the point order: keep the start point at index 0, swap sides.
            xy = np.roll(xy[::-1], 1, axis=0)
            wl, wr = np.roll(wr[::-1], 1), np.roll(wl[::-1], 1)
        cones = np.array([[(c["lng"] - lng0) * mlng, (c["lat"] - lat0) * mlat] for c in j.get("cones", [])],
                         dtype=float).reshape(-1, 2)
        flip = {"left": "right", "right": "left"} if reverse else {}
        sides = [flip.get(c.get("side", ""), c.get("side", "")) for c in j.get("cones", [])]
        return Track(xy, wl, wr, cones, name=j.get("name", track_id), track_id=track_id, cone_sides=sides)

    def with_widths(self, width_l: np.ndarray, width_r: np.ndarray) -> "Track":
        return Track(self.xy, width_l, width_r, self.cones_xy, self.name, self.track_id, self.cone_sides)

    def normals(self) -> np.ndarray:
        """Unit left normals at the points (average of the adjacent segment directions)."""
        d = self.seg_dir + np.roll(self.seg_dir, 1, axis=0)
        d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
        return np.stack([-d[:, 1], d[:, 0]], axis=1)

    @staticmethod
    def load(track_id: str, tracks_dir: Path = TRACKS_DIR, reverse: bool | None = None) -> "Track":
        path = Path(tracks_dir) / f"{track_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found (install the track data: scripts/install_tracks.py)")
        return Track.from_json_dict(json.loads(path.read_text(encoding="utf-8")), track_id=track_id, reverse=reverse)

    # ---------------------------------------------------------------- geometry
    def _curvature(self, half_window_m: float = 3.0, smooth_m: float = 4.0) -> np.ndarray:
        """Signed curvature (+left) from heading change over +/- half_window_m, then a moving average."""
        step = float(np.median(self.seg_len))
        k = max(1, int(round(half_window_m / step)))
        h = self.seg_heading
        dh = np.array([wrap_pi(h[(i + k) % self.n] - h[(i - k) % self.n]) for i in range(self.n)])
        ds = np.array([self.seg_len[[(i + j) % self.n for j in range(-k, k)]].sum() for i in range(self.n)])
        kappa = dh / np.maximum(ds, 1e-6)
        w = max(1, int(round(smooth_m / step)))
        if w > 1:
            ker = np.ones(2 * w + 1) / (2 * w + 1)
            kappa = np.convolve(np.concatenate([kappa[-w:], kappa, kappa[:w]]), ker, mode="valid")
        return kappa

    def wrap_s(self, s: float) -> float:
        return s % self.length

    def index_at(self, s: float) -> int:
        return int(np.searchsorted(self.s, self.wrap_s(s), side="right") - 1)

    def point_at(self, s: float) -> tuple[float, float]:
        s = self.wrap_s(s)
        i = self.index_at(s)
        t = (s - self.s[i]) / self.seg_len[i]
        p = self.xy[i] + t * (self.xy[(i + 1) % self.n] - self.xy[i])
        return float(p[0]), float(p[1])

    def pose_at(self, s: float) -> tuple[float, float, float]:
        x, y = self.point_at(s)
        return x, y, float(self.seg_heading[self.index_at(s)])

    def interp(self, values: np.ndarray, s: float) -> float:
        s = self.wrap_s(s)
        i = self.index_at(s)
        t = (s - self.s[i]) / self.seg_len[i]
        return float(values[i] + t * (values[(i + 1) % self.n] - values[i]))

    def project(self, x: float, y: float, hint: int | None = None, window: tuple[int, int] = (-15, 60)) -> Projection:
        """Closest centerline segment; searches a window after `hint` first (figure-8/self-close safe)."""
        if hint is not None:
            idx = (np.arange(window[0], window[1]) + hint) % self.n
            pr = self._project_on(idx, x, y)
            if abs(pr.d) < 15.0:
                return pr
        return self._project_on(np.arange(self.n), x, y)

    def _project_on(self, idx: np.ndarray, x: float, y: float) -> Projection:
        p = self.xy[idx]
        u = self.seg_dir[idx]
        L = self.seg_len[idx]
        rel = np.stack([x - p[:, 0], y - p[:, 1]], axis=1)
        t = np.clip((rel * u).sum(axis=1), 0.0, L)
        cx, cy = p[:, 0] + u[:, 0] * t, p[:, 1] + u[:, 1] * t
        dist2 = (x - cx) ** 2 + (y - cy) ** 2
        j = int(np.argmin(dist2))
        i = int(idx[j])
        d = float(u[j, 0] * rel[j, 1] - u[j, 1] * rel[j, 0])
        frac = t[j] / L[j]
        wl = self.width_l[i] + frac * (self.width_l[(i + 1) % self.n] - self.width_l[i])
        wr = self.width_r[i] + frac * (self.width_r[(i + 1) % self.n] - self.width_r[i])
        return Projection(index=i, s=float(self.s[i] + t[j]), d=d, heading=float(self.seg_heading[i]),
                          width_l=float(wl), width_r=float(wr))

    def signed_area(self) -> float:
        """> 0 when the driving direction is counter-clockwise."""
        x, y = self.xy[:, 0], self.xy[:, 1]
        return float(0.5 * (x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


def oval_track(straight_m: float = 60.0, radius_m: float = 15.0, half_width_m: float = 2.5,
               step_m: float = 1.0, cone_spacing_m: float = 5.0) -> Track:
    """Synthetic counter-clockwise stadium track (tests and dry runs). Start line in the middle of the bottom straight."""
    pts = []
    # bottom straight (y = -R) heading +x, from x=0 to x=straight/2, then arc, top straight, arc, back to x=0
    segs = []
    n_half = int(round(straight_m / 2 / step_m))
    segs += [(i * step_m, -radius_m) for i in range(n_half)]
    n_arc = int(round(math.pi * radius_m / step_m))
    cx = straight_m / 2
    segs += [(cx + radius_m * math.cos(-math.pi / 2 + math.pi * i / n_arc),
              radius_m * math.sin(-math.pi / 2 + math.pi * i / n_arc)) for i in range(n_arc)]
    n_full = int(round(straight_m / step_m))
    segs += [(cx - i * step_m, radius_m) for i in range(n_full)]
    cx2 = -straight_m / 2
    segs += [(cx2 + radius_m * math.cos(math.pi / 2 + math.pi * i / n_arc),
              radius_m * math.sin(math.pi / 2 + math.pi * i / n_arc)) for i in range(n_arc)]
    segs += [(cx2 + i * step_m, -radius_m) for i in range(n_half)]
    pts = np.array(segs, dtype=float)
    n = len(pts)
    wl = np.full(n, half_width_m)
    wr = np.full(n, half_width_m)
    base = Track(pts, wl, wr, np.zeros((0, 2)), name="oval", track_id="oval")
    cones, sides = [], []
    s = 0.0
    while s < base.length:
        x, y, h = base.pose_at(s)
        for side in (1.0, -1.0):
            cones.append((x - side * math.sin(h) * half_width_m, y + side * math.cos(h) * half_width_m))
            sides.append("left" if side > 0 else "right")
        s += cone_spacing_m
    return Track(pts, wl, wr, np.array(cones), name="oval", track_id="oval", cone_sides=sides)
