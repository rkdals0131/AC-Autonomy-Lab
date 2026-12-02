"""Lab track JSONs (tracks/<id>.json) for the generated layouts, in the cone2track format the relay and
apps/laplab read (see tracks/FSK-2026-*.json):

- every file: name, projection {lat0, lng0, mlat, mlng}, cones [{id, lat, lng, alt, side, x, y, z, event}]
  (x/y are the ENU metres the relay uses directly; lat/lng are the same points through the projection,
  which is what laplab reads), elevation, export, meta.
- skidpad: route_markers M1..M5 (start, crossing, right far point, left far point, finish), an open
  centreline along the nominal figure-8 run.
- endurance (circuit): closed centreline in the driving direction, index 0 on the start line, widths
  widthL/widthR equal to the cone lines, edges, meta.start.
- accel: an "accel" block (start/finish line, direction, length, lane width, run-off) and an open centreline.
- all: union of the above (endurance centreline, skidpad markers, accel block) plus an "events" index.
- open: projection, pad and open-area rectangles, no cones.

Side labels: circuit cones use left/right/center (laplab corridor + slalom logic); start-line cones and all
skidpad/accel cones use colour names (blue/yellow/orange/orange_large), which the relay colours the same way
but laplab's circuit planner ignores, so the 'all' file still plans the endurance lap cleanly.

Track ids: AC reports the track folder via ac.getTrackID() and the layout via ac.getTrackLayout(); the ids
here follow ac.getTrackFullID() with its default '-' separator: <folder>-<layout>.
"""
from __future__ import annotations

import math

import numpy as np

import layouts as L

TRACK_FOLDER = "acl_proving_ground"
TRACK_NAME = "ACL Proving Ground"
# Fictional geodetic anchor for the synthetic GNSS (round numbers, not a surveyed site).
LAT0, LNG0 = 36.0, 127.5
MLAT = 110540.0
MLNG = 111320.0 * math.cos(math.radians(LAT0))
ALT0 = 50.0


def track_id(layout: str) -> str:
    return f"{TRACK_FOLDER}-{layout}"


def projection() -> dict:
    return {"lat0": LAT0, "lng0": LNG0, "mlat": MLAT, "mlng": MLNG}


def latlng(x: float, y: float) -> tuple[float, float]:
    return LAT0 + y / MLAT, LNG0 + x / MLNG


def _pt(p) -> dict:
    lat, lng = latlng(float(p[0]), float(p[1]))
    return {"lat": lat, "lng": lng, "x": round(float(p[0]), 4), "y": round(float(p[1]), 4)}


def _cones(events: list[L.Event]) -> list[dict]:
    out = []
    for ev in events:
        for c in ev.cones:
            lat, lng = latlng(c.x, c.y)
            out.append({"id": c.id, "lat": lat, "lng": lng, "alt": ALT0, "side": c.side, "x": round(c.x, 4),
                        "y": round(c.y, 4), "z": 0.0, "event": c.event})
    return out


def _open_centerline(xy: np.ndarray, width: np.ndarray) -> dict:
    d = np.hypot(*np.diff(xy, axis=0).T)
    pts = []
    for p, w in zip(xy, width):
        q = _pt(p)
        q.update({"z": 0.0, "width": float(w), "widthL": 0.5 * float(w), "widthR": 0.5 * float(w)})
        pts.append(q)
    return {"closed": False, "length_m": round(float(d.sum()), 1), "step_m": 1, "count": len(pts), "points": pts}


def _closed_centerline(cl: dict) -> tuple[dict, dict]:
    xy, h = cl["xy"], cl["heading"]
    wl = cl.get("width_l", 0.5 * cl["width"])
    wr = cl.get("width_r", 0.5 * cl["width"])
    nl = np.stack([-np.sin(h), np.cos(h)], axis=1)
    pts, left, right = [], [], []
    for i, p in enumerate(xy):
        q = _pt(p)
        q.update({"z": 0.0, "width": float(wl[i] + wr[i]), "widthL": float(wl[i]), "widthR": float(wr[i]), "bank": 0.0})
        pts.append(q)
        a = _pt(p + nl[i] * wl[i])
        a["z"] = 0.0
        b = _pt(p - nl[i] * wr[i])
        b["z"] = 0.0
        left.append(a)
        right.append(b)
    seg = np.hypot(*(np.roll(xy, -1, axis=0) - xy).T)
    return ({"closed": True, "length_m": round(float(seg.sum()), 1), "step_m": round(float(np.median(seg)), 3),
             "count": len(pts), "points": pts}, {"left": left, "right": right})


def _base(name: str, events: list[L.Event], seed: int | None, extra_meta: dict | None = None) -> dict:
    return {"name": name, "cones": _cones(events),
            "export": {"tool": "acl-trackgen", "pipeline": "tools/trackgen", "schema": 1, "seed": seed,
                       "generatedAt": None},
            "projection": projection(), "elevation": {"present": False, "relief_m": 0.0},
            "pad": {**L.PAD, "surface": "asphalt"}, "meta": dict(extra_meta or {})}


def _accel_block(ev: L.Event) -> dict:
    d = ev.data
    return {"start_line": _pt(d["start_line"]), "finish_line": _pt(d["finish_line"]),
            "direction": [round(float(v), 6) for v in d["direction"]],
            "heading_rad": round(math.atan2(d["direction"][1], d["direction"][0]), 6), "length_m": d["length_m"],
            "lane_width_m": d["lane_width_m"], "cone_spacing_m": d["cone_spacing_m"], "stage_gap_m": d["stage_gap_m"],
            "run_off_m": d["run_off_m"], "stop_zone_m": d["stop_zone_m"], "stop_zone_width_m": d["stop_zone_width_m"]}


def _skidpad_block(ev: L.Event) -> tuple[list[dict], dict]:
    d = ev.data
    markers = []
    for label in ("M1", "M2", "M3", "M4", "M5"):
        q = _pt(d["markers"][label])
        q["label"] = label
        markers.append(q)
    info = {"c_right": _pt(d["c_right"]), "c_left": _pt(d["c_left"]), "r_inner": d["r_inner"], "r_outer": d["r_outer"],
            "lane_width_m": d["lane_width_m"], "run": "right circle x2 clockwise, left circle x2 counter-clockwise"}
    return markers, info


def _circuit_meta(ev: L.Event) -> dict:
    cl = ev.data["centerline"]
    w = cl["width"]
    sl = ev.data["start_line"]
    lat, lng = latlng(*sl)
    area = 0.5 * float((cl["xy"][:, 0] * np.roll(cl["xy"][:, 1], -1) - np.roll(cl["xy"][:, 0], -1) * cl["xy"][:, 1]).sum())
    return {"medianWidth_m": float(np.median(w)), "minWidth_m": float(np.min(w)),
            "run": "counterclockwise" if area > 0 else "clockwise",
            "start": {"lat": lat, "lng": lng, "reverse": False}}


def number_cones(events: list[L.Event]) -> None:
    """Stable ids: accel 1000+, skidpad 2000+, endurance 3000+, import 4000+ (same id in every layout)."""
    base = {"accel": 1000, "skidpad": 2000, "endurance": 3000, "endurance_import": 4000}
    for ev in events:
        for k, c in enumerate(ev.cones):
            c.id = base.get(ev.name, 5000) + k


def build(layout: str, events: dict[str, L.Event], seed: int | None) -> dict:
    """Lab JSON for one AC layout."""
    name = f"{TRACK_NAME} - {L.LAYOUT_TITLES.get(layout, layout)}"
    if layout == "accel":
        ev = events["accel"]
        j = _base(name, [ev], seed)
        j["accel"] = _accel_block(ev)
        j["centerline"] = _open_centerline(ev.data["centerline_xy"], ev.data["centerline_width"])
        j["meta"]["start"] = {**{k: v for k, v in _pt(ev.data["start_line"]).items() if k in ("lat", "lng")}, "reverse": False}
        return j
    if layout == "skidpad":
        ev = events["skidpad"]
        j = _base(name, [ev], seed)
        j["route_markers"], j["skidpad"] = _skidpad_block(ev)
        j["centerline"] = _open_centerline(ev.data["centerline_xy"], ev.data["centerline_width"])
        m1, m5 = j["route_markers"][0], j["route_markers"][4]
        j["meta"].update({"start": {"lat": m1["lat"], "lng": m1["lng"], "reverse": False},
                          "finish": {"lat": m5["lat"], "lng": m5["lng"]}})
        return j
    if layout in ("endurance", "endurance_import"):
        ev = events[layout]
        j = _base(name, [ev], seed)
        j["centerline"], j["edges"] = _closed_centerline(ev.data["centerline"])
        j["meta"].update(_circuit_meta(ev))
        if ev.data.get("layout") is not None:
            j["endurance"] = {"features": ev.data["layout"].features(), "attempts": ev.data["layout"].attempts}
        return j
    if layout == "all":
        evs = [events["accel"], events["skidpad"], events["endurance"]]
        j = _base(name, evs, seed)
        j["centerline"], j["edges"] = _closed_centerline(events["endurance"].data["centerline"])
        j["meta"].update(_circuit_meta(events["endurance"]))
        j["route_markers"], j["skidpad"] = _skidpad_block(events["skidpad"])
        j["accel"] = _accel_block(events["accel"])
        j["events"] = {"circuit": "endurance (centerline)", "skidpad": "route_markers + skidpad",
                       "accel": "accel", "open_area": dict(L.OPEN_AREA)}
        return j
    if layout == "open":
        j = _base(name, [], seed)
        j["open_area"] = dict(L.OPEN_AREA)
        return j
    raise ValueError(layout)


# ------------------------------------------------------------------ laplab hook prototype
def accel_course_from_json(j: dict, vehicle, track_id: str = "", run_out_m: float | None = None):
    """Prototype of the AccelCourse.from_json hook (to be moved into apps/laplab/accel.py by its owner):
    builds an AccelCourse from the "accel" block and the accel cones of a lab JSON. Needs apps/laplab on
    sys.path."""
    from accel import AccelCourse

    P = j["projection"]

    def xy(p):
        return np.array([(p["lng"] - P["lng0"]) * P["mlng"], (p["lat"] - P["lat0"]) * P["mlat"]])

    a = j["accel"]
    start, finish = xy(a["start_line"]), xy(a["finish_line"])
    direction = (finish - start) / np.linalg.norm(finish - start)
    cones = np.array([xy(c) for c in j.get("cones", []) if c.get("event", "accel") == "accel"]).reshape(-1, 2)
    run_out = float(a.get("run_off_m", 60.0)) if run_out_m is None else run_out_m
    return AccelCourse(start, direction, vehicle, length_m=float(np.linalg.norm(finish - start)),
                       half_width_m=0.5 * float(a["lane_width_m"]), cones_xy=cones,
                       stage_gap_m=float(a.get("stage_gap_m", 0.30)), run_out_m=min(run_out, 60.0),
                       track_id=track_id, event="accel")
