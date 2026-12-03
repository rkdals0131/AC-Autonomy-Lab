"""Skidpad: geometry from the cones, figure-8 route, timing and penalties.

Run: start -> through the crossing -> right circle 2 laps (clockwise) -> crossover -> left circle 2 laps
(counter-clockwise) -> exit. The timing line goes through both circle centres at the crossing. The whole car
outside the lanes is a DNF; a cone inside the car footprint counts as down/out.

Scoring (`scoring`):
- "fs" (FS rules): standing start at the route marker M1; the 2nd (right) and 4th (left) laps are timed and the
  result is their mean; +0.2 s per cone.
- "ksae" (2026 KSAE autonomous formula rules, art. 40, as we read them): the front of the car stands 15 m before
  the start line, the time runs from the start line to the finish line, +0.125 s per cone. Here start and finish
  line are both the timing line, so the time is all four laps (first crossing to fifth).
- "ksae_gates": as "ksae", but the start line is the entry gate (marker M1) and the finish line the exit gate
  (marker M5): entry straight + four laps + exit straight.
The rules' layout figure is not in the documents we have, so which of the two KSAE readings is right is open.
Lines are crossed by base_link (rear axle), not the car's front; with similar speeds at both lines the offset
cancels.

Driving line: concentric circles of radius r_p in both lanes (needs r_p < half the centre distance). Transitions
(`transitions`):
- "tangent": the internal common tangent through the crossing, tangent entry and exit lines. The curvature jumps
  (0 -> -1/r at the entry, -1/r -> +1/r at the crossover), which a car cannot follow: its yaw rate needs time to
  reverse, so it runs wide after each transition.
- "clothoid": the curvature changes linearly with distance. Entry: straight along the axis, then a clothoid
  0 -> -1/r into the right circle; crossover: one S-shaped clothoid -1/r -> +1/r with its inflection on the
  crossing; exit: clothoid +1/r -> 0 onto the axis. The lengths follow from the gap between the circles (or the
  axis and a circle): about 6 m per half for r = 8.7 m.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from corridor import Corridor
from driver import Obs, VehicleInfo
from route import Route, RouteBuilder, clothoid_end
from track import TRACKS_DIR, wrap_pi


@dataclass
class SkidpadGeometry:
    c_right: np.ndarray
    c_left: np.ndarray
    r_inner: float          # largest inner-cone radius (both circles)
    r_outer: float          # smallest outer-cone radius
    start: np.ndarray       # standing start point (route marker M1)
    finish: np.ndarray      # finish marker (M5)
    cones_xy: np.ndarray
    cone_sides: list[str]
    entry_half_width: float = 1.4
    track_id: str = ""

    @property
    def crossing(self) -> np.ndarray:
        return 0.5 * (self.c_right + self.c_left)

    @property
    def half_d(self) -> float:
        return 0.5 * float(np.linalg.norm(self.c_right - self.c_left))

    @property
    def u_gate(self) -> np.ndarray:
        u = self.c_right - self.c_left
        return u / np.linalg.norm(u)

    @property
    def forward(self) -> np.ndarray:
        """Driving direction through the crossing (perpendicular to the gate, from start to finish side)."""
        u = self.u_gate
        d = np.array([-u[1], u[0]])
        return d if float((self.finish - self.start) @ d) > 0 else -d

    @staticmethod
    def from_json(j: dict, track_id: str = "") -> "SkidpadGeometry":
        P = j["projection"]

        def xy(lat, lng):
            return np.array([(lng - P["lng0"]) * P["mlng"], (lat - P["lat0"]) * P["mlat"]])

        M = {m["label"]: xy(m["lat"], m["lng"]) for m in j.get("route_markers", [])}
        cones = np.array([xy(c["lat"], c["lng"]) for c in j["cones"]])
        sides = [c.get("side", "") for c in j["cones"]]
        if not {"M1", "M2", "M3", "M4", "M5"} <= set(M):
            raise ValueError("skidpad JSON needs route markers M1..M5 (start, crossing, right, left, finish)")
        centres = []
        rin, rout = [], []
        for far in ("M3", "M4"):
            c = 0.5 * (M["M2"] + M[far])
            for _ in range(15):  # Gauss-Newton on the centre with the inner and outer cone rings
                d = np.linalg.norm(cones - c, axis=1)
                inner, outer = (d > 6.0) & (d < 8.8), (d > 9.4) & (d < 12.0)
                rows, res = [], []
                for m in (inner, outer):
                    if m.sum() < 3:
                        continue
                    u = (cones[m] - c) / d[m][:, None]
                    rows.append(-u)
                    res.append(d[m] - d[m].mean())
                step = np.linalg.lstsq(np.vstack(rows), -np.concatenate(res), rcond=None)[0]
                c = c + step
            d = np.linalg.norm(cones - c, axis=1)
            inner, outer = (d > 6.0) & (d < 8.8), (d > 9.4) & (d < 12.0)
            centres.append(c)
            rin.append(float(d[inner].max()))
            rout.append(float(d[outer].min()))
        return SkidpadGeometry(c_right=centres[0], c_left=centres[1], r_inner=max(rin), r_outer=min(rout),
                               start=M["M1"], finish=M["M5"], cones_xy=cones, cone_sides=sides, track_id=track_id)

    @staticmethod
    def load(track_id: str = "FSK-2026-Skidpad", tracks_dir: Path = TRACKS_DIR) -> "SkidpadGeometry":
        path = Path(tracks_dir) / f"{track_id}.json"
        return SkidpadGeometry.from_json(json.loads(path.read_text(encoding="utf-8")), track_id)

    @staticmethod
    def standard(track_id: str = "skidpad_std") -> "SkidpadGeometry":
        """FS rulebook layout (inner diameter 15.25 m, lane 3 m, centres 18.25 m apart), crossing at the origin,
        driving +y. Cones every ~2.2 m on the rings (no entry/exit lane cones)."""
        cR, cL = np.array([9.125, 0.0]), np.array([-9.125, 0.0])
        cones = []
        for c in (cR, cL):
            for r, n in ((7.625, 16), (10.625, 13)):
                for k in range(n):
                    a = 2 * math.pi * (k + 0.5) / n
                    p = c + r * np.array([math.cos(a), math.sin(a)])
                    if np.linalg.norm(p - (cL if c is cR else cR)) > 10.4:  # skip cones inside the other lane
                        cones.append(p)
        return SkidpadGeometry(c_right=cR, c_left=cL, r_inner=7.625, r_outer=10.625, start=np.array([0.0, -15.0]),
                               finish=np.array([0.0, 15.0]), cones_xy=np.array(cones),
                               cone_sides=["ring"] * len(cones), track_id=track_id)


def _tangent_point(c: np.ndarray, r: float, p: np.ndarray, ccw: bool, arriving: bool) -> np.ndarray:
    """Point T on circle (c, r) where the line through p is tangent and travelling the circle in the given sense
    continues the line: arriving (p -> T, then the circle) or departing (circle, then T -> p)."""
    v = p - c
    dist = float(np.linalg.norm(v))
    if dist <= r:
        raise ValueError("point inside the circle")
    base = math.atan2(v[1], v[0])
    off = math.acos(r / dist)
    best, best_dot = None, -2.0
    for phi in (base + off, base - off):
        t = c + r * np.array([math.cos(phi), math.sin(phi)])
        tan = np.array([-math.sin(phi), math.cos(phi)]) if ccw else np.array([math.sin(phi), -math.cos(phi)])
        line = (t - p) if arriving else (p - t)
        dot = float(tan @ line / max(np.linalg.norm(line), 1e-9))
        if dot > best_dot:
            best, best_dot = t, dot
    return best


def _ang(c: np.ndarray, p: np.ndarray) -> float:
    return math.atan2(p[1] - c[1], p[0] - c[0])


def _left(h: float) -> np.ndarray:
    return np.array([-math.sin(h), math.cos(h)])


def _entry_clothoid(start: np.ndarray, h: float, c: np.ndarray, r: float, sense: float) -> tuple[float, float]:
    """Straight from `start` with heading h, then a clothoid 0 -> sense/r (sense +1 ccw, -1 cw) that ends on the
    circle (c, r) with its heading. Returns (straight length, clothoid length)."""
    fwd, lat = np.array([math.cos(h), math.sin(h)]), _left(h)
    want = float((c - start) @ lat)   # lateral offset of the centre from the straight (sense side)

    def centre(L: float) -> np.ndarray:
        p, he = clothoid_end(h, 0.0, sense / r, L)
        return p + sense * r * _left(he)

    lo, hi = 1e-6, math.pi * r            # lateral offset grows with L from sense*r
    if sense * (float(centre(lo) @ lat) - want) > 0:
        raise ValueError("circle too close to the straight for a clothoid entry")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if sense * (float(centre(mid) @ lat) - want) < 0:
            lo = mid
        else:
            hi = mid
    L = 0.5 * (lo + hi)
    straight = float((c - start) @ fwd) - float(centre(L) @ fwd)
    return straight, L


def _s_clothoid(X: np.ndarray, c_to: np.ndarray, r: float, h_guess: float) -> tuple[float, float]:
    """Point-symmetric S clothoid with its inflection on X: half length L and inflection heading h such that the
    half from X (curvature 0 -> +1/r, counter-clockwise) ends tangent to the circle (c_to, r)."""
    def err(v):
        h, L = v
        p, he = clothoid_end(h, 0.0, 1.0 / r, L)
        return X + p + r * _left(he) - c_to

    v = np.array([h_guess, math.sqrt(max(24.0 * r * max(float(np.linalg.norm(c_to - X)) - r, 1e-4), 1e-6))])
    for _ in range(40):
        e = err(v)
        if float(np.linalg.norm(e)) < 1e-9:
            break
        J = np.zeros((2, 2))
        for k in range(2):
            dv = np.zeros(2)
            dv[k] = 1e-6
            J[:, k] = (err(v + dv) - e) / 1e-6
        v = v - np.linalg.solve(J, e)
        v[1] = max(v[1], 1e-3)
    if float(np.linalg.norm(err(v))) > 1e-6:
        raise ValueError("no S clothoid through the crossing")
    return float(v[0]), float(v[1])


class SkidpadCourse:
    kind = "skidpad"
    param_names = ["line", "a_lat", "ramp0", "dip0", "t_preview", "la_min", "la_gain", "k_cte", "kp_speed", "k_us",
                   "k_dv", "dv_band"]
    RAMP_END = 0.75   # ramps end this far into the first (untimed) lap of each circle

    TRIM_PARAMS = ["line", "a_lat", "alpha_cap", "k_alpha", "tr_lambda", "tr_zeta", "tr_ki", "tr_preview", "k_us",
                   "tr_off0", "dip0"]
    # whole run timed: the entry and transition laps count, so the entry speed and the ramps are tuned too
    KSAE_TRIM_PARAMS = ["line", "a_lat", "alpha_cap", "k_alpha", "tr_lambda", "tr_preview", "k_us", "tr_off0",
                        "ramp0", "dip0", "a_acc"]
    SCORINGS = ("fs", "ksae", "ksae_gates")
    STAGE_M = 15.0    # ksae: front of the car this far before the start line

    def __init__(self, geo: SkidpadGeometry, vehicle: VehicleInfo, clearance_m: float = 0.10,
                 cone_radius_m: float = 0.12, run_out_m: float = 25.0, driver: str = "path", scoring: str = "fs",
                 transitions: str = "tangent"):
        if scoring not in self.SCORINGS:
            raise ValueError(f"scoring must be one of {self.SCORINGS}")
        if transitions not in ("tangent", "clothoid"):
            raise ValueError("transitions must be 'tangent' or 'clothoid'")
        self.transitions = transitions
        self.geo, self.vehicle = geo, vehicle
        self.driver = driver
        self.scoring = scoring
        X, fwd = geo.crossing, geo.forward
        if scoring == "fs":
            self.start_line = self.finish_line = None
            self.start_pt = geo.start
            self.cone_penalty = 0.2
        else:
            # start/finish lines as distances along the driving direction from the crossing
            if scoring == "ksae":
                self.start_line, self.finish_line = 0.0, 0.0
            else:
                self.start_line = float((geo.start - X) @ fwd)
                self.finish_line = float((geo.finish - X) @ fwd)
            self.start_pt = X + (self.start_line - self.STAGE_M - vehicle.front_m) * fwd
            self.cone_penalty = 0.125
        if driver == "trim":
            self.param_names = list(self.KSAE_TRIM_PARAMS if scoring != "fs" else self.TRIM_PARAMS)
        elif scoring != "fs":
            self.param_names = list(self.param_names) + ["a_acc"]
        self.track_id = geo.track_id
        margin = vehicle.half_width_m + cone_radius_m + clearance_m
        self.r_min = geo.r_inner + margin
        self.r_max = min(0.5 * (geo.r_inner + geo.r_outer), geo.half_d - 0.05, geo.r_outer - margin)
        self.warnings: list[str] = []
        if self.r_max < self.r_min:
            self.warnings.append(f"lane too narrow for the car: r_min {self.r_min:.2f} > r_max {self.r_max:.2f}")
            self.r_min = self.r_max
        self.run_out_m = run_out_m
        self._cache: dict[float, Route] = {}
        self.length = self.path({"line": 0.0}).length

    def radius(self, line: float) -> float:
        line = min(max(line, 0.0), 1.0)
        return self.r_max + line * (self.r_min - self.r_max)

    def path(self, params: dict) -> Route:
        r = round(self.radius(params.get("line", 0.0)), 4)
        if r in self._cache:
            return self._cache[r]
        if self.transitions == "clothoid":
            route = self._clothoid_path(r)
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[r] = route
            return route
        g = self.geo
        cR, cL, X, F = g.c_right, g.c_left, g.crossing, g.finish
        t_in = _tangent_point(cR, r, self.start_pt, ccw=False, arriving=True)
        q1 = _tangent_point(cR, r, X, ccw=False, arriving=False)
        q2 = _tangent_point(cL, r, X, ccw=True, arriving=True)
        t_out = _tangent_point(cL, r, F, ccw=True, arriving=False)
        def two_laps(a: float) -> float:
            """Sweep from the join to the leave tangent point that holds two full laps past the timing line: the
            join and leave points both lie near the line, on either side of it or both before it."""
            return a + (2 * math.pi if a > math.pi else 4 * math.pi)

        b = RouteBuilder(*self.start_pt, step=0.25)
        b.line_to(*t_in)
        s_right = b.length
        b.arc(cR[0], cR[1], -two_laps((_ang(cR, t_in) - _ang(cR, q1)) % (2 * math.pi)))
        s_cross = b.length + 0.5 * float(np.linalg.norm(q2 - q1))  # the crossing: end of the 2nd right lap
        b.line_to(*q2)
        b.arc(cL[0], cL[1], two_laps((_ang(cL, t_out) - _ang(cL, q2)) % (2 * math.pi)))
        b.line_to(*F)
        d = (F - t_out) / np.linalg.norm(F - t_out)
        end = F + self.run_out_m * d
        b.line_to(*end)
        route = b.build(name=f"skidpad r={r:.2f}")
        lap = 2 * math.pi * r
        route.ramp_windows = [("ramp0", s_right, s_right + self.RAMP_END * lap, False),
                              ("dip0", s_cross, s_cross + self.RAMP_END * lap, True)]
        if len(self._cache) > 64:
            self._cache.clear()
        self._cache[r] = route
        return route

    def _clothoid_path(self, r: float) -> Route:
        g = self.geo
        cR, cL, X, F, fwd = g.c_right, g.c_left, g.crossing, g.finish, g.forward
        hf = math.atan2(fwd[1], fwd[0])
        S = X + float((self.start_pt - X) @ fwd) * fwd          # start, on the axis
        Fa = X + float((F - X) @ fwd) * fwd                     # finish, on the axis
        # entry: straight along the axis, clothoid 0 -> -1/r into the right circle (clockwise)
        ls_in, L_in = _entry_clothoid(S, hf, cR, r, -1.0)
        # exit, built backwards: from the finish against the axis, clockwise into the left circle
        ls_out, L_out = _entry_clothoid(Fa, hf + math.pi, cL, r, -1.0)
        p_rev, h_rev = clothoid_end(hf + math.pi, 0.0, -1.0 / r, L_out)
        e_out = Fa - ls_out * fwd + p_rev                       # where the exit clothoid leaves the left circle
        h_out = h_rev + math.pi
        # crossover: S clothoid with its inflection on X; guess = direction of the internal tangent
        q1 = _tangent_point(cR, r, X, ccw=False, arriving=False)
        q2 = _tangent_point(cL, r, X, ccw=True, arriving=True)
        h_x, L_x = _s_clothoid(X, cL, r, math.atan2(*(q2 - q1)[::-1]))
        p_half, h_half = clothoid_end(h_x, 0.0, 1.0 / r, L_x)
        s1, h_s1 = X - p_half, h_half                           # start of the S (point reflection of its end)
        e_in, _ = clothoid_end(hf, 0.0, -1.0 / r, L_in)
        e_in = S + ls_in * fwd + e_in                           # end of the entry clothoid, on the right circle

        def two_laps(a: float) -> float:
            return a + (2 * math.pi if a > math.pi else 4 * math.pi)

        b = RouteBuilder(*S, step=0.25)
        b.line_to(*(S + ls_in * fwd))
        s_right = b.length
        b.clothoid(hf, 0.0, -1.0 / r, L_in)
        b.arc(cR[0], cR[1], -two_laps((_ang(cR, e_in) - _ang(cR, s1)) % (2 * math.pi)))
        s_cross = b.length + L_x
        b.clothoid(h_s1, -1.0 / r, 1.0 / r, 2.0 * L_x)
        b.arc(cL[0], cL[1], two_laps((_ang(cL, e_out) - _ang(cL, X + p_half)) % (2 * math.pi)))
        b.clothoid(h_out, 1.0 / r, 0.0, L_out)
        b.line_to(*Fa)
        b.line_to(*(Fa + self.run_out_m * fwd))
        route = b.build(name=f"skidpad r={r:.2f} clothoid")
        lap = 2 * math.pi * r
        route.ramp_windows = [("ramp0", s_right, s_right + self.RAMP_END * lap, False),
                              ("dip0", s_cross, s_cross + self.RAMP_END * lap, True)]
        route.clothoid_lengths = (L_in, 2.0 * L_x, L_out)
        route.friction_circle = True     # speed profile: brake/accelerate within the friction circle
        return route

    def start_pose(self, path: Route) -> tuple[float, float, float]:
        x, y, yaw = path.pose_at(0.0)
        return x, y, yaw

    def make_driver(self, path: Route, vehicle: VehicleInfo, params: dict):
        if self.driver == "trim":
            from trim import TrimDriver
            return TrimDriver(path, vehicle, params)
        from driver import PathDriver
        return PathDriver(path, vehicle, params)

    def make_timer(self, path: Route) -> "SkidpadTimer":
        return SkidpadTimer(self, path)

    def meta(self) -> dict:
        g = self.geo
        return {"event": "skidpad", "driver": self.driver, "scoring": self.scoring, "transitions": self.transitions, "start_line_m": self.start_line,
                "finish_line_m": self.finish_line, "cone_penalty_s": self.cone_penalty, "c_right": g.c_right.round(3).tolist(), "c_left": g.c_left.round(3).tolist(),
                "r_inner": round(g.r_inner, 3), "r_outer": round(g.r_outer, 3), "half_d": round(g.half_d, 3),
                "r_path_range": [round(self.r_min, 3), round(self.r_max, 3)]}

    def inside_lanes_vec(self, p: np.ndarray, slack: float = 0.0) -> np.ndarray:
        """inside_lanes for an (N, 2) array of points."""
        g = self.geo
        p = np.asarray(p, dtype=float).reshape(-1, 2)
        ok = np.zeros(len(p), dtype=bool)
        for c in (g.c_right, g.c_left):
            rho = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1])
            ok |= (rho >= g.r_inner - slack) & (rho <= g.r_outer + slack)
        X, fwd, u = g.crossing, g.forward, g.u_gate
        for a, b_ in ((self.start_pt, X), (X, g.finish + self.run_out_m * fwd)):
            ab = b_ - a
            t = np.clip((p - a) @ ab / float(ab @ ab), 0.0, 1.0)
            q = a + t[:, None] * ab
            ok |= np.hypot(p[:, 0] - q[:, 0], p[:, 1] - q[:, 1]) <= g.entry_half_width + slack
        sigma, tau = (p - X) @ fwd, (p - X) @ u
        ok |= (np.abs(tau) < g.entry_half_width + slack) & (sigma > -3.0) & (sigma < 3.0)
        return ok

    def corridor(self, path: Route, max_m: float = 6.0, step_m: float = 0.02) -> Corridor:
        """Distance from each path point along its left / right normal to the first lane edge (the lane cones:
        r_inner / r_outer of the circle it is on, the entry and exit lanes, the union near the crossing), the
        same lanes that inside_lanes() scores."""
        xy = np.asarray(path.xy, dtype=float)
        nrm = np.stack([-path.seg_dir[:, 1], path.seg_dir[:, 0]], axis=1)
        offs = np.arange(0.0, max_m + 1e-9, step_m)
        out = []
        for sign in (1.0, -1.0):
            pts = xy[:, None, :] + sign * offs[None, :, None] * nrm[:, None, :]
            ins = self.inside_lanes_vec(pts.reshape(-1, 2)).reshape(len(xy), len(offs))
            first_out = np.where(ins.all(axis=1), len(offs), np.argmin(ins, axis=1))
            edge = np.where(first_out > 0, (first_out - 0.5) * step_m, 0.0)
            out.append(sign * np.minimum(edge, max_m))
        return Corridor(s=np.asarray(path.s, dtype=float).copy(), left=out[0], right=out[1], closed=False,
                        length=float(path.length))

    def inside_lanes(self, x: float, y: float, slack: float) -> bool:
        """True while base_link is within `slack` of a lane (annulus around either centre, entry or exit lane)."""
        g = self.geo
        p = np.array([x, y])
        for c in (g.c_right, g.c_left):
            rho = float(np.linalg.norm(p - c))
            if g.r_inner - slack <= rho <= g.r_outer + slack:
                return True
        X, fwd, u = g.crossing, g.forward, g.u_gate
        sigma, tau = float((p - X) @ fwd), float((p - X) @ u)
        for a, b_ in ((self.start_pt, X), (X, g.finish + self.run_out_m * fwd)):
            ab = b_ - a
            t = float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
            if np.linalg.norm(p - (a + t * ab)) <= g.entry_half_width + slack:
                return True
        return abs(tau) < g.entry_half_width + slack and -3.0 < sigma < 3.0


class SkidpadTimer:
    def __init__(self, course: SkidpadCourse, path: Route, gate_half_m: float = 4.0, max_time_s: float = 60.0,
                 stuck_s: float = 6.0):
        self.c, self.path = course, path
        self.g = course.geo
        self.veh = course.vehicle
        self.gate_half = gate_half_m
        self.max_time = max_time_s
        self.stuck_s = stuck_s
        self.crossings: list[float] = []
        self.status, self.reason = "running", ""
        self.t0 = None
        self.prev = None          # (t, sigma, tau)
        self.hint = 0
        self.best_s, self.best_s_t = 0.0, 0.0
        self.hit: list[int] = []
        self.angle = {"R": 0.0, "L": 0.0}
        self.prev_ang = None
        self.angle_at_cross: list[tuple[float, float]] = []
        self.v_max = 0.0
        self.lat_acc_max = 0.0
        self.circle_ay: list[float] = []
        self.t_start: float | None = None     # ksae: start / finish line crossings
        self.t_finish: float | None = None
        self.laps_ok = False

    @property
    def done(self) -> bool:
        return self.status != "running"

    def lateral(self, o: Obs) -> float:
        return self.path.project(o.x, o.y, self.hint).d

    def update(self, o: Obs) -> None:
        g = self.g
        if self.t0 is None:
            self.t0 = o.t
            self.best_s_t = o.t
        pr = self.path.project(o.x, o.y, self.hint)
        self.hint = pr.index
        if pr.s > self.best_s + 0.3:
            self.best_s, self.best_s_t = pr.s, o.t
        self.v_max = max(self.v_max, o.speed)
        ay = abs(o.vx * o.yaw_rate)
        self.lat_acc_max = max(self.lat_acc_max, ay)
        # unwrapped angle around each centre (lap sense checks)
        p = np.array([o.x, o.y])
        angs = (_ang(g.c_right, p), _ang(g.c_left, p))
        if self.prev_ang is not None:
            self.angle["R"] += wrap_pi(angs[0] - self.prev_ang[0])
            self.angle["L"] += wrap_pi(angs[1] - self.prev_ang[1])
        self.prev_ang = angs
        if len(self.crossings) in (2, 4):  # timed laps: steady-state lateral acceleration
            self.circle_ay.append(ay)

        X, fwd, u = g.crossing, g.forward, g.u_gate
        sigma, tau = float((p - X) @ fwd), float((p - X) @ u)
        if self.prev is not None:
            t0, s0, ta0 = self.prev
            if s0 < 0.0 <= sigma:
                f = -s0 / max(sigma - s0, 1e-9)
                if abs(ta0 + f * (tau - ta0)) <= self.gate_half:
                    self.crossings.append(t0 + f * (o.t - t0))
                    self.angle_at_cross.append((self.angle["R"], self.angle["L"]))
            if self.c.scoring != "fs":
                # start line: crossed going forward on the entry (before the first lap), finish line on the exit
                for line, attr, before in ((self.c.start_line, "t_start", len(self.crossings) <= 1),
                                           (self.c.finish_line, "t_finish", len(self.crossings) >= 5)):
                    if getattr(self, attr) is None and before and s0 < line <= sigma:
                        f = (line - s0) / max(sigma - s0, 1e-9)
                        if abs(ta0 + f * (tau - ta0)) <= self.gate_half:
                            setattr(self, attr, t0 + f * (o.t - t0))
        self.prev = (o.t, sigma, tau)
        self._cones(o)

        if len(self.crossings) >= 5 and not self.laps_ok:
            self._finish()
            if self.status != "running":
                return
        if self.laps_ok and (self.c.scoring == "fs" or self.t_finish is not None):
            self.status, self.reason = "ok", "finished"
            return
        if not self.c.inside_lanes(o.x, o.y, slack=self.veh.half_width_m):
            self._dnf("off_course")
        elif o.speed > 2.0 and abs(wrap_pi(o.yaw - pr.heading)) > math.radians(100.0):
            self._dnf("spun")
        elif o.t - self.best_s_t > self.stuck_s:
            self._dnf("stuck")
        elif o.t - self.t0 > self.max_time:
            self._dnf("timeout")

    def _finish(self) -> None:
        a = self.angle_at_cross
        right = a[2][0] - a[1][0]   # clockwise: about -2 pi
        left = a[4][1] - a[3][1]    # counter-clockwise: about +2 pi
        if not (-2.4 * math.pi < right < -1.6 * math.pi and 1.6 * math.pi < left < 2.4 * math.pi):
            self._dnf(f"wrong_laps (right {math.degrees(right):.0f} deg, left {math.degrees(left):.0f} deg)")
            return
        self.laps_ok = True

    def _dnf(self, reason: str) -> None:
        self.status, self.reason = "dnf", reason

    def _cones(self, o: Obs) -> None:
        c = self.g.cones_xy
        dx, dy = c[:, 0] - o.x, c[:, 1] - o.y
        near = np.nonzero(dx * dx + dy * dy < 9.0)[0]
        if len(near) == 0:
            return
        cy, sy = math.cos(o.yaw), math.sin(o.yaw)
        r = 0.12
        for i in near:
            bx = cy * dx[i] + sy * dy[i]
            by = -sy * dx[i] + cy * dy[i]
            if (-self.veh.rear_m - r <= bx <= self.veh.front_m + r and abs(by) <= self.veh.half_width_m + r
                    and int(i) not in self.hit):
                self.hit.append(int(i))

    def result(self) -> dict:
        cr = self.crossings
        laps = [cr[2] - cr[1], cr[4] - cr[3]] if len(cr) >= 5 else []
        pen = self.c.cone_penalty * len(self.hit)
        total = (self.t_finish - self.t_start) if (self.t_start is not None and self.t_finish is not None) else None
        if self.status == "ok" and self.c.scoring == "fs":
            cost = 0.5 * (laps[0] + laps[1]) + pen
        elif self.status == "ok":
            cost = total + pen
        else:
            frac = min(1.0, self.best_s / max(self.path.length - self.c.run_out_m, 1.0))
            cost = 1000.0 + 1000.0 * (1.0 - frac)
        ay = sorted(self.circle_ay)
        return {"status": self.status, "reason": self.reason,
                "lap_times": [round(t, 4) for t in laps], "lap_penalties": [round(pen, 3)] if laps else [],
                "crossings": [round(t - self.t0, 3) for t in cr] if self.t0 is not None else [],
                "laps4": [round(b - a, 4) for a, b in zip(cr[:4], cr[1:5])],
                "total_time": round(total, 4) if total is not None else None, "scoring": self.c.scoring,
                "cones_hit": self.hit, "off_course": int(self.reason == "off_course"),
                "progress_m": round(self.best_s, 2), "elapsed_s": round((self.prev[0] - self.t0) if self.prev else 0, 3),
                "v_max": round(self.v_max, 3), "lat_acc_max": round(self.lat_acc_max, 3),
                "lat_acc_circle_median": round(float(np.median(ay)), 3) if ay else None,
                "cost": round(cost, 4)}
