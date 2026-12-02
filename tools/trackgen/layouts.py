"""Pad and event geometry for the ACL Proving Ground, in the lab's ENU frame (x east, y north, metres).

All events run north (+y), so every spawn dummy has the symmetric rotation diag(-1, 1, -1) (see meshes.py).

Pad (480 x 320 m asphalt) arrangement used by every layout (the single-event layouts keep the same
positions, so one event's lab JSON is also valid on the 'all' layout):

    x: -240 ........ -200 ............. -30 . -10 ................................ 240
       | accel lane | skidpad (south) /    |   open area 250 x 320 m (sysid)      |
       | (x = -220) | endurance (north)    |                                      |
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

import endurance as endu

# ------------------------------------------------------------------ fixed arrangement
PAD = {"x_min": -240.0, "x_max": 240.0, "y_min": -160.0, "y_max": 160.0}
APRON_M = 60.0                                  # grass (physical) around the pad
CELL_M = 10.0                                   # physics/visual grid cell
ACCEL_START = np.array([-220.0, -130.0])        # start line centre
SKIDPAD_CROSSING = np.array([-170.0, -105.0])   # crossing of the figure 8
ENDURANCE_ZONE = {"x_min": -195.0, "x_max": -30.0, "y_min": -45.0, "y_max": 150.0}
OPEN_AREA = {"x_min": -10.0, "x_max": 240.0, "y_min": -160.0, "y_max": 160.0}
NORTH = math.pi / 2

# FS rulebook skidpad / acceleration dimensions
SKID_CENTRE_DIST = 18.25
SKID_INNER_D = 15.25
SKID_OUTER_D = 21.25
SKID_LANE_W = 3.0
ACCEL_LENGTH = 75.0
ACCEL_WIDTH = 3.0
ACCEL_CONE_SPACING = 5.0
ACCEL_RUNOFF = 125.0           # free asphalt beyond the finish line (>= 100 m)

# spawn offsets of the car origin (AC places the car's reference point, near the CG, on the dummy)
CG_AHEAD_OF_REAR_AXLE_M = 0.7


@dataclass
class Cone:
    x: float
    y: float
    colour: str          # visual: blue | yellow | orange | orange_large
    side: str            # lab JSON 'side' label
    event: str
    id: int = 0


@dataclass
class Event:
    name: str
    cones: list[Cone]
    paint: list[tuple[np.ndarray, np.ndarray, float]]      # (a, b, width)
    start: tuple[float, float, float]                      # AC spawn of the car origin (x, y, heading)
    gate: tuple[np.ndarray, np.ndarray]                    # timing line (left end, right end) w.r.t. driving direction
    data: dict = field(default_factory=dict)               # event geometry for the lab JSON


def _rot(v: np.ndarray, heading: float) -> np.ndarray:
    """Local (forward, left) -> ENU for a frame whose forward axis has `heading`."""
    c, s = math.cos(heading), math.sin(heading)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


# ------------------------------------------------------------------ acceleration
def accel_event(start=ACCEL_START, length=ACCEL_LENGTH, width=ACCEL_WIDTH, spacing=ACCEL_CONE_SPACING,
                runoff=ACCEL_RUNOFF, stop_zone_m=100.0, stop_width=5.0) -> Event:
    """Straight lane heading north: big orange cones on the start and finish lines, blue (left) and yellow
    (right) cones every `spacing` metres between them, small orange cones at the staging area and along a
    `stop_zone_m` braking zone after the finish; `runoff` metres of open pad past the finish line."""
    start = np.asarray(start, dtype=float)
    fwd, left = np.array([0.0, 1.0]), np.array([-1.0, 0.0])
    hw = 0.5 * width
    cones: list[Cone] = []

    def add(s, lat, colour, side):
        p = start + s * fwd + lat * left
        cones.append(Cone(float(p[0]), float(p[1]), colour, side, "accel"))

    for s in (0.0, length):
        add(s, hw, "orange_large", "orange_large")
        add(s, -hw, "orange_large", "orange_large")
    for s in np.arange(spacing, length - 1e-6, spacing):
        add(s, hw, "blue", "blue")
        add(s, -hw, "yellow", "yellow")
    for s in (-5.0, -10.0):
        add(s, hw, "orange", "orange")
        add(s, -hw, "orange", "orange")
    for s in np.arange(length + 10.0, length + stop_zone_m + 1e-6, 10.0):
        add(s, 0.5 * stop_width, "orange", "orange")
        add(s, -0.5 * stop_width, "orange", "orange")
    finish = start + length * fwd
    paint = [(start + hw * left, start - hw * left, 0.10), (finish + hw * left, finish - hw * left, 0.10)]
    spawn = start - (0.30 + 2.1 - CG_AHEAD_OF_REAR_AXLE_M + 0.6) * fwd   # front of the car ~0.9 m behind the line
    s_cl = np.arange(-12.0, length + runoff + 1e-6, 1.0)
    cl_xy = start[None, :] + s_cl[:, None] * fwd[None, :]
    cl_w = np.where(s_cl <= length + 5.0, width, stop_width)
    data = {"start_line": start, "finish_line": finish, "direction": fwd, "length_m": length, "lane_width_m": width,
            "cone_spacing_m": spacing, "stage_gap_m": 0.30, "run_off_m": runoff, "stop_zone_m": stop_zone_m,
            "stop_zone_width_m": stop_width, "centerline_xy": cl_xy, "centerline_width": cl_w}
    return Event("accel", cones, paint, (float(spawn[0]), float(spawn[1]), NORTH),
                 (start + hw * left, start - hw * left), data)


# ------------------------------------------------------------------ skidpad
def skidpad_event(crossing=SKIDPAD_CROSSING, centre_dist=SKID_CENTRE_DIST, inner_d=SKID_INNER_D,
                  outer_d=SKID_OUTER_D, n_inner=16, n_outer=13, outer_arc_deg=130.0, inner_gap_deg=30.0,
                  lane_w=SKID_LANE_W,
                  lane_cones=(9.5, 12.5, 15.5, 18.5, 21.5), start_dist=15.0, finish_dist=15.0) -> Event:
    """FS skidpad: two pairs of concentric circles, centres `centre_dist` apart on an east-west line through
    the crossing; the car enters from the south, drives the right (east) circle clockwise twice, then the
    left circle counter-clockwise twice and leaves to the north.

    Cone centres sit on the circles: 16 per inner circle (one of them, on the crossing side, is the big orange
    timing cone), 13 per outer circle spread over +-`outer_arc_deg` around the side away from the crossing
    (the rest of the outer circle is open for the other lane and the entry/exit lanes), small orange cones
    along the entry/exit lanes. Colours follow the driving side: right circle inner yellow / outer blue,
    left circle inner blue / outer yellow."""
    X = np.asarray(crossing, dtype=float)
    east = np.array([1.0, 0.0])
    fwd = np.array([0.0, 1.0])
    half = 0.5 * centre_dist
    cR, cL = X + half * east, X - half * east
    r_in, r_out = 0.5 * inner_d, 0.5 * outer_d
    cones: list[Cone] = []

    def ring(c, r, angles, colour, side):
        for a in angles:
            p = c + r * np.array([math.cos(a), math.sin(a)])
            cones.append(Cone(float(p[0]), float(p[1]), colour, side, "skidpad"))

    # Inner circle: the big orange timing cone on the crossing side, the other 15 spread evenly over the
    # rest of the circle leaving `inner_gap_deg` either side of it (21.4 deg apart instead of 22.5). With an
    # even 22.5 deg pattern the cones next to the timing cone fall inside the other circle's outer-ring
    # distance window of SkidpadGeometry.from_json and bias its centre fit by ~0.12 m; with the gap the
    # fit recovers the rulebook geometry exactly.
    g = math.radians(inner_gap_deg)
    inner = np.linspace(g, 2 * math.pi - g, n_inner - 1)
    ring(cR, r_in, [math.pi], "orange_large", "orange_large")      # right circle: crossing side is west
    ring(cR, r_in, (math.pi + inner), "yellow", "yellow")
    ring(cL, r_in, [0.0], "orange_large", "orange_large")
    ring(cL, r_in, inner, "blue", "blue")
    a_max = math.radians(outer_arc_deg)
    outer = np.linspace(-a_max, a_max, n_outer)
    ring(cR, r_out, outer, "blue", "blue")
    ring(cL, r_out, math.pi + outer, "yellow", "yellow")
    for d in lane_cones:
        for sgn in (-1.0, 1.0):          # entry (south) and exit (north)
            for lat in (-0.5 * lane_w, 0.5 * lane_w):
                p = X + sgn * d * fwd + lat * east
                cones.append(Cone(float(p[0]), float(p[1]), "orange", "orange", "skidpad"))

    markers = {"M1": X - start_dist * fwd, "M2": X.copy(), "M3": cR + half * east, "M4": cL - half * east,
               "M5": X + finish_dist * fwd}
    gate = (X - 0.5 * lane_w * east, X + 0.5 * lane_w * east)
    paint = [(gate[0], gate[1], 0.10)]
    spawn = markers["M1"] + CG_AHEAD_OF_REAR_AXLE_M * fwd   # base_link (rear axle) on M1

    # nominal driving line (lane centre radius = half the centre distance, so both circles touch the
    # entry/exit axis at the crossing): entry, right x2 (cw), left x2 (ccw), exit
    rc = half
    pts = [X - start_dist * fwd + t * fwd for t in np.arange(0.0, start_dist, 1.0)]
    n_lap = int(round(2 * math.pi * rc / 1.0))
    for c, sense in ((cR, -1.0), (cL, 1.0)):
        a0 = math.atan2(*(X - c)[::-1])
        for k in range(2 * n_lap):
            a = a0 + sense * 2 * math.pi * k / n_lap
            pts.append(c + rc * np.array([math.cos(a), math.sin(a)]))
    pts += [X + t * fwd for t in np.arange(0.0, finish_dist + 1e-6, 1.0)]
    data = {"c_right": cR, "c_left": cL, "r_inner": r_in, "r_outer": r_out, "lane_width_m": lane_w,
            "markers": markers, "centerline_xy": np.array(pts), "centerline_width": np.full(len(pts), lane_w)}
    return Event("skidpad", cones, paint, (float(spawn[0]), float(spawn[1]), NORTH), gate, data)


# ------------------------------------------------------------------ endurance
def endurance_event(seed: int, cfg: endu.EnduranceConfig | None = None, zone=ENDURANCE_ZONE) -> Event:
    cfg = cfg or endu.EnduranceConfig()
    cfg.zone_w_m = min(cfg.zone_w_m, zone["x_max"] - zone["x_min"])
    cfg.zone_h_m = min(cfg.zone_h_m, zone["y_max"] - zone["y_min"])
    lay = endu.generate(seed, cfg)
    local = lay.centerline()["xy"]
    lo, hi = local.min(axis=0), local.max(axis=0)
    zc = np.array([0.5 * (zone["x_min"] + zone["x_max"]), 0.5 * (zone["y_min"] + zone["y_max"])])
    lay.offset = np.round(zc - 0.5 * (lo + hi), 1)
    return _circuit_event(lay, "endurance")


def _circuit_event(lay: endu.EnduranceLayout, name: str) -> Event:
    cl = lay.centerline()
    bxy, bsides = endu.boundary_cones(cl)
    cones = [Cone(float(p[0]), float(p[1]), "blue" if s == "left" else "yellow", s, name) for p, s in zip(bxy, bsides)]
    for p in lay.slalom_cones():
        cones.append(Cone(float(p[0]), float(p[1]), "orange_large", "center", name))
    sl, h = lay.start_line()
    left = np.array([-math.sin(h), math.cos(h)])
    fwd = np.array([math.cos(h), math.sin(h)])
    hw = 0.5 * float(cl["width"][0])
    for ds in (-0.6, 0.6):
        for sgn in (1.0, -1.0):
            p = sl + ds * fwd + sgn * hw * left
            cones.append(Cone(float(p[0]), float(p[1]), "orange_large", "orange_large", name))
    x, y, hh = lay.pose_at_start_offset(-6.0 + CG_AHEAD_OF_REAR_AXLE_M)   # base_link 6 m behind the line
    paint = [(sl + hw * left, sl - hw * left, 0.10)]
    data = {"layout": lay, "centerline": cl, "start_line": sl, "heading": h}
    return Event(name, cones, paint, (x, y, hh), (sl + hw * left, sl - hw * left), data)


def imported_circuit_event(j: dict, name: str = "endurance_import", target_centre=(115.0, 0.0)) -> Event:
    """Local-only option: a closed cone course from a cone2track JSON (e.g. tracks/FSK-2026-Endurance.json),
    translated to the open area. Nothing derived from it may enter tracked files."""
    P = j["projection"]

    def xy(c):
        return np.array([(c["lng"] - P["lng0"]) * P["mlng"], (c["lat"] - P["lat0"]) * P["mlat"]])

    pts = j["centerline"]["points"]
    cl_xy = np.array([[p["x"], p["y"]] for p in pts], dtype=float)
    lo, hi = cl_xy.min(axis=0), cl_xy.max(axis=0)
    off = np.round(np.asarray(target_centre) - 0.5 * (lo + hi), 1)
    start = (j.get("meta") or {}).get("start") or {}
    reverse = bool(start.get("reverse", False))
    i0 = int(np.argmin(np.hypot(*(cl_xy - xy(start)).T))) if "lat" in start else 0
    cl_xy = np.roll(cl_xy, -i0, axis=0)
    wl = np.roll(np.array([p.get("widthL", p.get("width", 5.0) / 2) for p in pts]), -i0)
    wr = np.roll(np.array([p.get("widthR", p.get("width", 5.0) / 2) for p in pts]), -i0)
    if reverse:
        cl_xy = np.roll(cl_xy[::-1], 1, axis=0)
        wl, wr = np.roll(wr[::-1], 1), np.roll(wl[::-1], 1)
    cl_xy = cl_xy + off
    flip = {"left": "right", "right": "left"} if reverse else {}
    cones = []
    for c in j["cones"]:
        p = xy(c) + off
        side = flip.get(c.get("side", ""), c.get("side", ""))
        colour = {"left": "blue", "right": "yellow"}.get(side, "orange_large")
        cones.append(Cone(float(p[0]), float(p[1]), colour, side, name))
    d = np.roll(cl_xy, -1, axis=0) - cl_xy
    heading = np.arctan2(d[:, 1], d[:, 0])
    h0 = float(heading[0])
    back = np.array([math.cos(h0), math.sin(h0)])
    spawn = cl_xy[0] - (6.0 - CG_AHEAD_OF_REAR_AXLE_M) * back
    left = np.array([-math.sin(h0), math.cos(h0)])
    gate = (cl_xy[0] + wl[0] * left, cl_xy[0] - wr[0] * left)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*d.T))[:-1]])
    cl = {"xy": cl_xy, "heading": heading, "width": wl + wr, "width_l": wl, "width_r": wr, "curvature": np.zeros(len(s)),
          "s": s, "length": float(np.hypot(*d.T).sum())}
    data = {"layout": None, "centerline": cl, "start_line": cl_xy[0], "heading": h0, "offset": off,
            "source_name": j.get("name", "")}
    return Event(name, cones, [], (float(spawn[0]), float(spawn[1]), h0), gate, data)


# ------------------------------------------------------------------ layouts
LAYOUTS = ("accel", "skidpad", "endurance", "all", "open")

LAYOUT_TITLES = {
    "accel": "Acceleration",
    "skidpad": "Skidpad",
    "endurance": "Endurance",
    "all": "All Events",
    "open": "Open Pad",
    "endurance_import": "Endurance (local import)",
}


def open_spawns(n: int = 4) -> list[tuple[float, float, float]]:
    """Spawn row in the south of the open area, heading north."""
    return [(40.0 + 8.0 * k, -135.0, NORTH) for k in range(n)]


def overlap_report(events: list[Event], min_gap_m: float = 15.0) -> list[str]:
    """Pairs of events whose cones come closer than `min_gap_m` (they must not share the pad space)."""
    out = []
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            a = np.array([[c.x, c.y] for c in events[i].cones])
            b = np.array([[c.x, c.y] for c in events[j].cones])
            if len(a) and len(b):
                d = float(np.min(np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])))
                if d < min_gap_m:
                    out.append(f"{events[i].name}/{events[j].name}: cones {d:.1f} m apart")
    return out


def inside_pad(x: float, y: float, margin: float = 0.0) -> bool:
    return PAD["x_min"] + margin <= x <= PAD["x_max"] - margin and PAD["y_min"] + margin <= y <= PAD["y_max"] - margin
