"""Reference data along a driver path for the MPC: curvature, corridor, speed target, as arrays over arc length.

    ref = PathRef.build(path, vehicle, params, course)
    stage = ref.stage(s_abs0, s_rel)       # (N+1, 6): kappa0, dkappa, s_hat, c, hw, v_ref per shooting node

Corridor: course.corridor(path) (cone lines relative to the path, + left; courses.py) when the course has it,
else a local stand-in (path half widths). The MPC keeps its centre of gravity inside the cone lines minus
`margin` = half width + cone radius + clearance, plus the front overhang swinging out on the outside of a turn;
the cone lines are the tightest over the body's length around each point.
Speed target: the path driver's profile (driver.PathDriver._profile: a_lat / a_acc / a_brake / v_max, the course's
ramp windows and friction-circle flag) from the candidate's params, with mpc_* overrides (mpc_a_lat, ...).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

CONE_RADIUS_M = 0.12


def course_corridor(course, path) -> tuple[np.ndarray, np.ndarray, str]:
    """(left, right) cone-line offsets at the path points and where they came from."""
    if course is not None and hasattr(course, "corridor"):
        try:
            c = course.corridor(path)
            left = np.interp(path.s, c.s, c.left)
            right = np.interp(path.s, c.s, c.right)
            return left, right, "course"
        except Exception:  # noqa: BLE001 - fall back to the local stand-in
            pass
    # local stand-in: the path's own half widths (Track: meaningful only for centerline paths; Route: wide)
    wl = np.asarray(getattr(path, "width_l", np.full(path.n, 2.0)), float)
    wr = np.asarray(getattr(path, "width_r", np.full(path.n, 2.0)), float)
    return np.minimum(wl, 5.0), -np.minimum(wr, 5.0), "path"


@dataclass
class PathRef:
    s: np.ndarray           # arc length of the path points
    kappa: np.ndarray
    left: np.ndarray        # cone-line offsets (+ left)
    right: np.ndarray
    v_ref: np.ndarray
    length: float
    closed: bool
    margin: float           # half width + cone radius + clearance (m)
    overhang: float         # front of the car ahead of the centre of gravity (m)
    source: str = ""

    @staticmethod
    def build(path, vehicle, params: dict, course=None, lr: float = 0.75, clearance: float | None = None,
              v_scale: float | None = None, ay_table: np.ndarray | None = None) -> "PathRef":
        """ay_table: (2, k) speed -> lateral acceleration limit; the profile's a_lat is capped at it (a fixed
        point over the profile speeds)."""
        from driver import PathDriver
        p = dict(params)
        for k in ("a_lat", "a_acc", "a_brake", "v_max"):
            if f"mpc_{k}" in p:
                p[k] = p[f"mpc_{k}"]
        prof = PathDriver._profile(path, p)
        if ay_table is not None:
            a0 = float(p["a_lat"])
            for _ in range(3):
                p["a_lat"] = np.minimum(a0, np.interp(prof, ay_table[0], ay_table[1]))
                prof = PathDriver._profile(path, p)
        prof = prof * float(v_scale if v_scale is not None else p.get("mpc_v_scale", 1.0))
        left, right, src = course_corridor(course, path)
        # the body spans [s - back, s + ahead] around the centre of gravity: a cone anywhere along it bounds the
        # centre's offset (the nodes sample the corridor ~1 m apart, a slalom gate is only a few metres long)
        ahead = max(vehicle.front_m - lr, 0.5)
        back = lr + float(getattr(vehicle, "rear_m", 0.45))
        left, right = _body_window(np.asarray(path.s, float), left, right, ahead, back, not hasattr(path, "closed")
                                   or bool(getattr(path, "closed", True)), float(path.length))
        clear = float(clearance if clearance is not None else p.get("mpc_clearance", 0.10))
        return PathRef(s=np.asarray(path.s, float), kappa=np.asarray(path.curvature, float), left=left, right=right,
                       v_ref=np.asarray(prof, float), length=float(path.length), closed=not hasattr(path, "closed")
                       or bool(getattr(path, "closed", True)), margin=vehicle.half_width_m + CONE_RADIUS_M + clear,
                       overhang=max(vehicle.front_m - lr, 0.5), source=src)

    def _q(self, s: np.ndarray) -> np.ndarray:
        if self.closed:
            return np.mod(s, self.length)
        return np.clip(s, 0.0, self.s[-1])

    def _interp(self, arr: np.ndarray, s: np.ndarray) -> np.ndarray:
        q = self._q(s)
        if self.closed:
            return np.interp(q, self.s, arr, period=self.length)
        return np.interp(q, self.s, arr)

    def kappa_at(self, s: np.ndarray) -> np.ndarray:
        k = self._interp(self.kappa, s)
        if not self.closed:
            k = np.where(s > self.s[-1], 0.0, k)
        return k

    def stage(self, s0: float, s_rel: np.ndarray, ds: float = 0.5) -> np.ndarray:
        """Track part of the OCP parameters at the nodes: s_rel = predicted arc length of each node relative to
        the current projection s0."""
        s_abs = s0 + s_rel
        k0 = self.kappa_at(s_abs)
        dk = (self.kappa_at(s_abs + ds) - self.kappa_at(s_abs - ds)) / (2.0 * ds)
        left = self._interp(self.left, s_abs)
        right = self._interp(self.right, s_abs)
        # the front overhang swings out on the outside of a turn: ~ a^2 |kappa| / 2
        swing = 0.5 * self.overhang ** 2 * np.abs(k0)
        lo = right + self.margin + np.where(k0 > 0, swing, 0.0)
        hi = left - self.margin - np.where(k0 < 0, swing, 0.0)
        c = 0.5 * (lo + hi)
        hw = np.maximum(0.5 * (hi - lo), 0.05)
        v = self._interp(self.v_ref, s_abs)
        return np.stack([k0, dk, s_rel, c, hw, v], axis=1)

    def v_at(self, s: float) -> float:
        return float(self._interp(self.v_ref, np.array([s]))[0])


def _body_window(s: np.ndarray, left: np.ndarray, right: np.ndarray, ahead: float, back: float, closed: bool,
                 length: float, step: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Tightest cone lines over [s - back, s + ahead] at every path point."""
    lo_l, hi_r = left.copy(), right.copy()
    for d in np.arange(-back, ahead + 1e-9, step):
        q = s + d
        if closed:
            l2 = np.interp(np.mod(q, length), s, left, period=length)
            r2 = np.interp(np.mod(q, length), s, right, period=length)
        else:
            l2 = np.interp(np.clip(q, s[0], s[-1]), s, left)
            r2 = np.interp(np.clip(q, s[0], s[-1]), s, right)
        lo_l = np.minimum(lo_l, l2)
        hi_r = np.maximum(hi_r, r2)
    return lo_l, hi_r


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi
