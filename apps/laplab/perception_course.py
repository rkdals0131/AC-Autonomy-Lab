"""Course node: cone map + course fit + refits in their own process (P1, docs/17 section 10.9).

The real car runs mapping and course estimation beside the controller, not inside it. This node takes the cone
detections (ac_msgs/ConeArray, base_link, capture stamps) and the pose (--odom: GT odom in the game, an INS or an
estimated odom on the car), keeps the map, fits the event's course and publishes it; the driver
(drive.py --perception ...,remote=1) only builds the path from it and swaps it in at its safe point
(perception_live.RemoteRefit). Topics (contract v1, docs/16 section 2, contract.py):

  /ac/perception/course_cmd  ac_msgs/CourseCommand   driver -> node  CMD_RESET, episode, header.stamp = the time from
                                                     which the car stands at the start (a new map)
  /ac/perception/course      ac_msgs/CourseEstimate  node -> driver  episode, seq, phase (static|online|failed), kind,
                                                     the event geometry (skidpad | accel block + cones), reference line
                                                     and lane edges, quality (fit rms, cones, scans), limited, pose0
  /ac/perception/map         ac_msgs/ConeArray       node -> anyone  map cones in the odom frame (2 Hz),
                                                     confidence = hits / scans since the reset
  /ac/viz/perception/map     MarkerArray             the same map for Foxglove (2 Hz): a cylinder per cone in its
                                                     colour, opacity from the confidence (docs/20)
  /diagnostics               DiagnosticArray         heartbeat (1 Hz; WARN while an episode runs without poses)

Inside, a course is a payload dict (CourseServer.step(): "episode", "seq", "phase", "stamp", "kind", "geo" (course
parameters), "fit", "quality" {"rms_m", "n", "map_cones", "scans"}, "limited", "pose0"); payload_to_msg /
msg_to_payload convert it at the topic. --transport json keeps the old std_msgs/String JSON topics (one release,
for an install without the new messages; auto picks json only when ac_msgs has no CourseEstimate).

Protocol: after a reset the node maps the scans stamped after it; once look_s of pose time has passed (and
min_scans scans) it publishes the static course (cones seen in >= static_frac of the scans). Then every refit_s
it refits the growing map and publishes only when a course parameter moved by >= min_change_m (each refit is
limited to max_step_m from the last published course), so the driver rebuilds its path only for real changes.

  pixi run python apps/laplab/perception_course.py --event skidpad:acl_proving_ground-all:ksae
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import perception as P  # noqa: E402
import perception_live as LV  # noqa: E402

COLOR_OF_LABEL = {"blue": 1, "yellow": 2, "orange": 3, "orange_large": 4}
KIND_CODE = {"skidpad": 1, "accel": 2}          # CourseEstimate.KIND_*
PHASE_CODE = {"static": 0, "online": 1, "failed": 2}   # CourseEstimate.PHASE_*
CMD_RESET = 1                                   # CourseCommand.CMD_RESET


# ----------------------------------------------------------------------------------------------- payloads
def course_to_geo(course) -> dict:
    """The fitted course's parameters as plain JSON values."""
    if isinstance(course, P.SkidpadCourse):
        g = course.geo
        return {"kind": "skidpad", "c_right": [float(v) for v in g.c_right], "c_left": [float(v) for v in g.c_left],
                "r_inner": float(g.r_inner), "r_outer": float(g.r_outer), "start": [float(v) for v in g.start],
                "finish": [float(v) for v in g.finish], "entry_half_width": float(g.entry_half_width),
                "track_id": g.track_id, "cones_xy": np.asarray(g.cones_xy, float).round(4).tolist(),
                "cone_sides": list(g.cone_sides)}
    if isinstance(course, P.AccelCourse):
        return {"kind": "accel", "start_line": [float(v) for v in course.start_line], "dir": [float(v) for v in course.dir],
                "length_m": float(course.length_m), "half_width_m": float(course.half_width_m),
                "stage_gap_m": float(course.stage_gap_m), "run_out_m": float(course.run_out_m),
                "track_id": course.track_id, "event": course.event,
                "cones_xy": np.asarray(course.cones_xy, float).round(4).tolist()}
    raise ValueError(f"no payload for {type(course).__name__}")


def course_from_geo(geo: dict, est: P.CourseEstimator):
    """The driver's course from a payload's geo, with the driver's own event options (est.gt: driver, scoring,
    transitions, run-out) and vehicle."""
    g = est.gt
    if geo["kind"] == "skidpad":
        sg = P.SkidpadGeometry(c_right=np.array(geo["c_right"]), c_left=np.array(geo["c_left"]),
                               r_inner=geo["r_inner"], r_outer=geo["r_outer"], start=np.array(geo["start"]),
                               finish=np.array(geo["finish"]), cones_xy=np.asarray(geo["cones_xy"], float).reshape(-1, 2),
                               cone_sides=list(geo["cone_sides"]), entry_half_width=geo["entry_half_width"],
                               track_id=geo["track_id"])
        return P.SkidpadCourse(sg, est.vehicle, driver=g.driver, scoring=g.scoring, transitions=g.transitions,
                               run_out_m=g.run_out_m)
    if geo["kind"] == "accel":
        return P.AccelCourse(np.array(geo["start_line"]), np.array(geo["dir"]), est.vehicle, geo["length_m"],
                             half_width_m=geo["half_width_m"], cones_xy=np.asarray(geo["cones_xy"], float).reshape(-1, 2),
                             stage_gap_m=geo["stage_gap_m"], run_out_m=geo["run_out_m"], track_id=geo["track_id"],
                             event=geo["event"])
    raise ValueError(f"unknown course kind {geo.get('kind')}")


def _stop_end(geo: dict) -> float:
    """End of a skidpad geo's stop area along the exit axis (SkidpadGeometry.stop_area)."""
    g = P.SkidpadGeometry(c_right=np.array(geo["c_right"]), c_left=np.array(geo["c_left"]), r_inner=geo["r_inner"],
                          r_outer=geo["r_outer"], start=np.array(geo["start"]), finish=np.array(geo["finish"]),
                          cones_xy=np.asarray(geo.get("cones_xy") or [], float).reshape(-1, 2), cone_sides=[],
                          entry_half_width=geo["entry_half_width"])
    return g.stop_area()[1]


def geo_change(a: dict | None, b: dict) -> float:
    """Largest movement of a course parameter between two geos (m; inf without a previous one)."""
    if a is None or a.get("kind") != b.get("kind"):
        return math.inf
    if b["kind"] == "skidpad":
        d = [np.linalg.norm(np.subtract(a[k], b[k])) for k in ("c_right", "c_left", "start", "finish")]
        d += [abs(a[k] - b[k]) for k in ("r_inner", "r_outer")]
        # the stop area's end comes from the exit-lane cones the map has seen so far (skidpad.py)
        d.append(abs(_stop_end(a) - _stop_end(b)))
    else:
        d = [np.linalg.norm(np.subtract(a["start_line"], b["start_line"])), abs(a["half_width_m"] - b["half_width_m"]),
             50.0 * float(np.linalg.norm(np.subtract(a["dir"], b["dir"])))]     # heading: as the offset 50 m out
    return float(max(d))


def fit_quality(course, cones: np.ndarray) -> dict:
    """RMS distance of the map cones that belong to the fitted course from its cone lines (skidpad rings within
    0.5 m; accel lane edges within 0.5 m): how well the course explains the map."""
    xy = np.asarray(cones, float).reshape(-1, 2)
    if not len(xy):
        return {"rms_m": None, "n": 0}
    if isinstance(course, P.SkidpadCourse):
        g = course.geo
        e = []
        for c in (g.c_right, g.c_left):
            r = np.linalg.norm(xy - c, axis=1)
            e.append(np.minimum(np.abs(r - g.r_inner), np.abs(r - g.r_outer)))
        e = np.minimum(e[0], e[1])
    else:
        rel = xy - course.start_line
        lat = rel @ course.normal
        e = np.abs(np.abs(lat) - course.half_width_m)
    m = e < 0.5
    return {"rms_m": round(float(np.sqrt(np.mean(e[m] ** 2))), 4) if m.any() else None, "n": int(m.sum())}


# ----------------------------------------------------------------------------------------------- topic messages
def course_lines(course, params: dict | None = None, step_m: float = 1.0):
    """(centerline, left, right) as (N, 2) arrays: the course's path with the default driving options (or params)
    and its corridor edges (the cone lines), about step_m apart."""
    from types import SimpleNamespace
    from driver import default_params
    path = course.path(params or default_params())
    xy = np.asarray(path.xy, float)
    s = np.asarray(path.s, float)
    k = max(1, int(round(step_m / max(float(np.median(np.diff(s))) if len(s) > 1 else step_m, 1e-3))))
    idx = np.unique(np.r_[np.arange(0, len(xy), k), len(xy) - 1])
    seg = np.asarray(path.seg_dir, float)
    sub = SimpleNamespace(xy=xy[idx], seg_dir=seg[np.minimum(idx, len(seg) - 1)], s=s[idx], length=float(path.length))
    if isinstance(course, P.SkidpadCourse):
        from mpc.refs import skidpad_corridor_fast      # same values as course.corridor, ~10x faster
        cor = skidpad_corridor_fast(course, sub)
    else:
        cor = course.corridor(sub)
    nrm = np.stack([-sub.seg_dir[:, 1], sub.seg_dir[:, 0]], axis=1)
    return sub.xy, sub.xy + cor.left[:, None] * nrm, sub.xy + cor.right[:, None] * nrm


def _stamp_msg(t: float, stamp) -> None:
    sec = math.floor(t)
    stamp.sec, stamp.nanosec = int(sec), int(round((t - sec) * 1e9)) % 1_000_000_000


def _points(Point, xy) -> list:
    out = []
    for x, y in np.asarray(xy, float).reshape(-1, 2):
        p = Point()
        p.x, p.y = float(x), float(y)
        out.append(p)
    return out


def payload_to_msg(p: dict, M, frame_id: str = "odom", lines=None):
    """A payload dict -> ac_msgs/CourseEstimate. M: namespace with CourseEstimate, Cone, Point (the message classes);
    lines: (centerline, left, right) arrays or None."""
    import contract
    m = M.CourseEstimate()
    m.header.frame_id = frame_id
    _stamp_msg(float(p.get("stamp") or 0.0), m.header.stamp)
    m.contract_version = contract.CONTRACT_VERSION
    m.episode = str(p.get("episode") or "")
    m.seq = int(p.get("seq") or 0)
    m.phase = PHASE_CODE[p.get("phase", "failed")]
    m.reason = str(p.get("reason") or "")
    m.fit_rms_m = float("nan")
    if m.phase == PHASE_CODE["failed"]:
        return m
    g = p["geo"]
    m.kind = KIND_CODE[g["kind"]]
    m.limited = bool(p.get("limited"))
    m.pose0 = [float(v) for v in p["pose0"]]
    m.track_id = str(g.get("track_id") or "")
    if g["kind"] == "skidpad":
        k = m.skidpad
        k.c_right, k.c_left = [float(v) for v in g["c_right"]], [float(v) for v in g["c_left"]]
        k.r_inner, k.r_outer = float(g["r_inner"]), float(g["r_outer"])
        k.start, k.finish = [float(v) for v in g["start"]], [float(v) for v in g["finish"]]
        k.entry_half_width = float(g["entry_half_width"])
        labels = list(g.get("cone_sides") or [])
    else:
        a = m.accel
        a.start_line, a.dir = [float(v) for v in g["start_line"]], [float(v) for v in g["dir"]]
        a.length_m, a.half_width_m = float(g["length_m"]), float(g["half_width_m"])
        a.stage_gap_m, a.run_out_m = float(g["stage_gap_m"]), float(g["run_out_m"])
        a.event = str(g.get("event") or "accel")
        labels = []
    xy = np.asarray(g.get("cones_xy") or [], float).reshape(-1, 2)
    cones = []
    for i, (x, y) in enumerate(xy):
        c = M.Cone()
        c.id = i
        c.color = COLOR_OF_LABEL.get(labels[i] if i < len(labels) else "", 0)
        c.position.x, c.position.y = float(x), float(y)
        c.confidence = 1.0
        cones.append(c)
    m.cones = cones
    if lines is not None:
        m.centerline, m.left, m.right = (_points(M.Point, v) for v in lines)
    q = p.get("quality") or {}
    m.fit_rms_m = float("nan") if q.get("rms_m") is None else float(q["rms_m"])
    m.fit_cones, m.map_cones, m.scans = int(q.get("n") or 0), int(q.get("map_cones") or 0), int(q.get("scans") or 0)
    fit = dict(p.get("fit") or {})
    m.fit_gate = str(fit.pop("gate", fit.pop("rows", "")) or "")
    m.diag_json = json.dumps(fit)
    return m


def msg_to_payload(m) -> dict:
    """ac_msgs/CourseEstimate -> the payload dict the driver side (CourseClient, course_from_geo) uses."""
    phase = {v: k for k, v in PHASE_CODE.items()}.get(int(m.phase), "failed")
    p = {"episode": m.episode, "seq": int(m.seq), "phase": phase,
         "stamp": m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, "contract_version": int(m.contract_version)}
    if phase == "failed":
        p["reason"] = m.reason
        return p
    kind = {v: k for k, v in KIND_CODE.items()}[int(m.kind)]
    xy = [[c.position.x, c.position.y] for c in m.cones]
    if kind == "skidpad":
        k = m.skidpad
        geo = {"kind": "skidpad", "c_right": [float(v) for v in k.c_right], "c_left": [float(v) for v in k.c_left],
               "r_inner": float(k.r_inner), "r_outer": float(k.r_outer), "start": [float(v) for v in k.start],
               "finish": [float(v) for v in k.finish], "entry_half_width": float(k.entry_half_width),
               "track_id": m.track_id, "cones_xy": xy,
               "cone_sides": [LV.LABEL_OF_COLOR.get(int(c.color), "") for c in m.cones]}
    else:
        a = m.accel
        geo = {"kind": "accel", "start_line": [float(v) for v in a.start_line], "dir": [float(v) for v in a.dir],
               "length_m": float(a.length_m), "half_width_m": float(a.half_width_m),
               "stage_gap_m": float(a.stage_gap_m), "run_out_m": float(a.run_out_m), "track_id": m.track_id,
               "event": a.event, "cones_xy": xy}
    try:
        fit = json.loads(m.diag_json) if m.diag_json else {}
    except ValueError:
        fit = {}
    if m.fit_gate:
        fit["gate" if kind == "skidpad" else "rows"] = m.fit_gate
    rms = float(m.fit_rms_m)
    p.update({"kind": kind, "geo": geo, "fit": fit,
              "quality": {"rms_m": None if rms != rms else rms, "n": int(m.fit_cones), "map_cones": int(m.map_cones),
                          "scans": int(m.scans)},
              "limited": bool(m.limited), "pose0": [float(v) for v in m.pose0],
              "lines": {"centerline": [[q.x, q.y] for q in m.centerline], "left": [[q.x, q.y] for q in m.left],
                        "right": [[q.x, q.y] for q in m.right]}})
    return p


def command_to_msg(cmd: dict, M):
    """{"cmd": "reset", "episode", "stamp"} -> ac_msgs/CourseCommand."""
    import contract
    m = M.CourseCommand()
    _stamp_msg(float(cmd["stamp"]), m.header.stamp)
    m.contract_version = contract.CONTRACT_VERSION
    m.cmd = CMD_RESET if cmd.get("cmd") == "reset" else 0
    m.episode = str(cmd.get("episode", ""))
    return m


def msg_to_command(m) -> dict:
    return {"cmd": "reset" if int(m.cmd) == CMD_RESET else str(int(m.cmd)), "episode": m.episode,
            "stamp": m.header.stamp.sec + m.header.stamp.nanosec * 1e-9}


def course_messages(transport: str = "auto"):
    """(namespace of the message classes, "msg") or (None, "json"). auto: msg when ac_msgs has CourseEstimate."""
    from types import SimpleNamespace
    if transport not in ("auto", "msg", "json"):
        raise ValueError(f"transport {transport}: auto, msg or json")
    if transport != "json":
        try:
            from ac_msgs.msg import Cone, CourseCommand, CourseEstimate
            from geometry_msgs.msg import Point
            return SimpleNamespace(CourseEstimate=CourseEstimate, CourseCommand=CourseCommand, Cone=Cone,
                                   Point=Point), "msg"
        except ImportError:
            if transport == "msg":
                raise
    return None, "json"


# ----------------------------------------------------------------------------------------------- core (no ROS)
class CourseServer:
    """The node's logic without ROS: feed (ConeFeed) in, payloads out (step())."""

    def __init__(self, gt_course, vehicle, look_s: float = 2.0, refit_s: float = 1.0, static_frac: float = 0.5,
                 max_step_m: float = 0.03, min_change_m: float = 0.005, min_scans: int = 5, mapper: str = "ghost",
                 sensor_x_m: float = 0.5):
        self.gt, self.vehicle = gt_course, vehicle
        self.look_s, self.refit_s, self.static_frac = look_s, refit_s, static_frac
        self.max_step, self.min_change, self.min_scans = max_step_m, min_change_m, min_scans
        self.mapper_kind, self.sensor_x = mapper, sensor_x_m
        self.feed = LV.ConeFeed(LV.make_mapper(mapper, sensor_x_m=sensor_x_m))
        self.episode: str | None = None
        self.t0 = self.t_reset = None
        self.est = None
        self.course = None
        self.geo = None
        self.seq = 0
        self.last_refit = None
        self.n_cones = -1
        self.pose0 = None
        self.stats = {"published": 0, "refits": 0, "skipped_small": 0, "failures": 0, "limited": 0}

    # inputs ------------------------------------------------------------------------------------------------
    def reset(self, episode: str, stamp: float) -> None:
        self.feed.mapper = LV.make_mapper(self.mapper_kind, sensor_x_m=self.sensor_x)
        self.feed.scans = 0
        self.feed.pending = []
        self.episode, self.t0 = str(episode), float(stamp)
        self.t_reset = self.t0
        self.est = P.CourseEstimator(self.gt, self.vehicle)
        self.course = self.geo = self.pose0 = self.last_refit = None
        self.seq, self.n_cones = 0, -1

    def pose(self, t: float, x: float, y: float, yaw: float) -> None:
        self.feed.pose(t, x, y, yaw)

    def cones(self, stamp: float, xy: np.ndarray, labels: list[str]) -> None:
        if self.t0 is not None and stamp >= self.t0:
            self.feed.push(stamp, xy, labels)

    # output --------------------------------------------------------------------------------------------------
    def step(self) -> dict | None:
        """Pump the feed; a payload when there is a course to publish, else None."""
        if self.t0 is None:
            return None
        self.feed.pump()
        now = self.feed.poses.newest
        if now is None:
            return None
        if self.course is None:
            if now - self.t0 < self.look_s or self.feed.scans < self.min_scans:
                return None
            p = self.feed.poses.at(self.t_reset) or self.feed.poses.at(now)   # the car stood at the start then
            self.pose0 = tuple(float(v) for v in p)
            mh = max(int(getattr(self.feed.mapper, "min_hits", 3)), math.ceil(self.static_frac * self.feed.scans))
            xy, labs, _ = self.feed.mapper.cones(min_hits=mh)
            try:
                course, diag = self.est.build(xy, labs, self.pose0, **P.map_cov_kw(self.feed.mapper, mh))
            except (ValueError, np.linalg.LinAlgError) as e:
                self.stats["failures"] += 1
                self.t0 = now - self.look_s + 0.5             # try again in 0.5 s with more scans
                return {"episode": self.episode, "seq": 0, "phase": "failed", "stamp": now, "reason": str(e)}
            self.last_refit = now
            return self._publish(course, diag, xy, "static", False)
        if now - self.last_refit < self.refit_s:
            return None
        self.last_refit = now
        xy, labs, _ = self.feed.mapper.cones()
        if len(xy) == self.n_cones:
            return None
        self.n_cones = len(xy)
        try:
            course, diag = self.est.build(xy, labs, self.pose0, refine=True, **P.map_cov_kw(self.feed.mapper))
        except (ValueError, np.linalg.LinAlgError):
            self.stats["failures"] += 1
            return None
        self.stats["refits"] += 1
        course, lim = LV.limit_course_change(self.est, self.course, course, self.max_step)
        if geo_change(self.geo, course_to_geo(course)) < self.min_change:
            self.stats["skipped_small"] += 1
            return None
        return self._publish(course, diag, xy, "online", lim)

    def _publish(self, course, diag: dict, xy: np.ndarray, phase: str, limited: bool) -> dict:
        self.course, self.geo = course, course_to_geo(course)
        self.seq += 1
        self.stats["published"] += 1
        self.stats["limited"] += int(limited)
        return {"episode": self.episode, "seq": self.seq, "phase": phase, "stamp": self.feed.poses.newest,
                "kind": self.geo["kind"], "geo": self.geo,
                "fit": {k: v for k, v in diag.items() if isinstance(v, (int, float, str)) or v is None},
                "quality": {**fit_quality(course, xy), "map_cones": int(len(xy)), "scans": self.feed.scans},
                "limited": bool(limited), "pose0": list(self.pose0)}

    def map_cones(self):
        xy, labs, n = self.feed.mapper.cones()
        return xy, labs, n / max(self.feed.scans, 1)


# ----------------------------------------------------------------------------------------------- ROS node
def gt_course_for(event: str, vehicle):
    """The GT course of an event spec (drive.py's), whose layout is the fit's prior."""
    import bench
    import drive
    kind, _, rest = event.partition(":")
    track, _, scoring = rest.partition(":")
    _, course, _ = drive.build_drivers(bench.Candidate.from_spec("name=p,driver=path"), [], kind, track,
                                       scoring or "fs", vehicle, None)
    return course


VIZ_RGB = {1: (0.10, 0.40, 1.00), 2: (1.00, 0.85, 0.05), 3: (1.00, 0.45, 0.05), 4: (1.00, 0.45, 0.05),
           0: (0.60, 0.60, 0.60)}             # Cone.COLOR_*: the relay's GT cone marker colours, grey unknown


def map_markers(arr):
    """visualization_msgs/MarkerArray of a ConeArray map: DELETEALL, then a cylinder per cone (opacity 0.3 + 0.7 x
    confidence); ns perception_map, id = the cone's index."""
    from visualization_msgs.msg import Marker, MarkerArray
    out = MarkerArray()
    clear = Marker()
    clear.header = arr.header
    clear.ns, clear.action = "perception_map", Marker.DELETEALL
    out.markers.append(clear)
    for c in arr.cones:
        m = Marker()
        m.header = arr.header
        m.ns, m.id, m.type, m.action = "perception_map", int(c.id), Marker.CYLINDER, Marker.ADD
        big = int(c.color) == 4
        m.scale.x = m.scale.y = 0.28 if big else 0.22
        m.scale.z = 0.5 if big else 0.32
        m.pose.position.x, m.pose.position.y, m.pose.position.z = c.position.x, c.position.y, 0.5 * m.scale.z
        m.pose.orientation.w = 1.0
        m.color.r, m.color.g, m.color.b = VIZ_RGB.get(int(c.color), VIZ_RGB[0])
        m.color.a = float(0.3 + 0.7 * min(1.0, max(0.0, c.confidence)))
        out.markers.append(m)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", required=True, help="skidpad:<track>:<scoring> or accel:<track> (the layout prior)")
    ap.add_argument("--cones", default="/ac/perception/cones")
    ap.add_argument("--odom", default="/ac/ground_truth/ego/odom")
    ap.add_argument("--look-s", type=float, default=2.0)
    ap.add_argument("--refit-s", type=float, default=1.0)
    ap.add_argument("--static-frac", type=float, default=0.5)
    ap.add_argument("--max-step", type=float, default=0.03)
    ap.add_argument("--min-change", type=float, default=0.005)
    ap.add_argument("--mapper", default="ghost")
    ap.add_argument("--min-conf", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0: run until Ctrl+C)")
    ap.add_argument("--log", default="", help="append every published payload (without the cones) as JSON lines")
    ap.add_argument("--below-normal", action="store_true")
    ap.add_argument("--transport", default="auto", choices=["auto", "msg", "json"],
                    help="course topics: ac_msgs CourseEstimate / CourseCommand (msg), the old std_msgs/String JSON "
                         "(json, one release), auto = msg when built")
    ap.add_argument("--no-lines", action="store_true", help="leave CourseEstimate centerline / left / right empty")
    ap.add_argument("--vehicle", default="", help="vehicle spec or sensor fragment JSON (default: the game car's "
                    "defaults)")
    a = ap.parse_args(argv)
    if a.below_normal:
        from lowprio import below_normal
        below_normal()
    import time
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from ac_msgs.msg import Cone, ConeArray
    from nav_msgs.msg import Odometry
    from driver import VehicleInfo
    import contract

    M, transport = course_messages(a.transport)
    veh = VehicleInfo()
    if a.vehicle:
        import vehicle_spec
        veh = vehicle_spec.vehicle_info_file(a.vehicle)
    rclpy.init()
    node = rclpy.create_node("perception_course")
    srv = CourseServer(gt_course_for(a.event, veh), veh, look_s=a.look_s, refit_s=a.refit_s,
                       static_frac=a.static_frac, max_step_m=a.max_step, min_change_m=a.min_change, mapper=a.mapper)
    rel = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub_course = node.create_publisher(M.CourseEstimate if M else String, "/ac/perception/course", latched)
    hb = contract.Heartbeat(node, "perception_course", period_s=0.2, stale_s=0.5,
                            values=lambda: {"transport": transport, "episode": srv.episode or "", "seq": srv.seq,
                                            "scans": srv.feed.scans, **srv.stats})
    node.get_logger().info(f"course topics: {transport} (contract v{contract.CONTRACT_VERSION}), odom {a.odom}")
    pub_map = node.create_publisher(ConeArray, "/ac/perception/map", rel)
    from visualization_msgs.msg import MarkerArray
    pub_viz = node.create_publisher(MarkerArray, "/ac/viz/perception/map", QoSProfile(depth=2))
    frame = {"id": "odom"}

    def t_of(h):
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    def on_cones(m):
        xy = np.array([[c.position.x, c.position.y] for c in m.cones], float).reshape(-1, 2)
        keep = np.array([c.confidence >= a.min_conf for c in m.cones], bool)
        labs = [LV.LABEL_OF_COLOR.get(int(c.color), "") for c in m.cones]
        srv.cones(t_of(m.header), xy[keep], [lab for lab, k in zip(labs, keep) if k])

    def on_odom(m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        frame["id"] = m.header.frame_id or frame["id"]
        srv.pose(t_of(m.header), m.pose.pose.position.x, m.pose.pose.position.y, yaw)
        hb.tick()

    def on_cmd(m):
        if M is not None:
            c = msg_to_command(m)
        else:
            try:
                c = json.loads(m.data)
            except ValueError:
                return
        if c.get("cmd") == "reset":
            hb.expect = True
            srv.reset(c.get("episode", ""), float(c["stamp"]))
            node.get_logger().info(f"reset: episode {c.get('episode')} at {c['stamp']:.2f}")

    # best effort matches both a reliable detector (perception_node) and the relay's best-effort /ac/sensing/cones
    node.create_subscription(ConeArray, a.cones, on_cones, QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT))
    node.create_subscription(Odometry, a.odom, on_odom, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(M.CourseCommand if M else String, "/ac/perception/course_cmd", on_cmd, rel)
    logf = open(a.log, "a") if a.log else None
    t_map = [0.0]
    proc_ms: list[float] = []

    def tick():
        t1 = time.perf_counter()
        out = srv.step()
        if out is not None:
            proc_ms.append((time.perf_counter() - t1) * 1e3)
            if M is not None:
                lines = None
                if not a.no_lines and out.get("phase") != "failed" and srv.course is not None:
                    try:
                        lines = course_lines(srv.course)
                    except Exception as e:  # noqa: BLE001  (information only: never block the course)
                        node.get_logger().warn(f"course lines: {e}")
                pub_course.publish(payload_to_msg(out, M, frame["id"], lines))
            else:
                pub_course.publish(String(data=json.dumps(out)))
            if logf is not None:
                logf.write(json.dumps({**{k: v for k, v in out.items() if k != "geo"},
                                       "geo": {k: v for k, v in (out.get("geo") or {}).items()
                                               if k not in ("cones_xy", "cone_sides")},
                                       "ms": round(proc_ms[-1], 1)}) + "\n")
                logf.flush()
        if time.monotonic() - t_map[0] > 0.5 and srv.t0 is not None:
            t_map[0] = time.monotonic()
            xy, labs, conf = srv.map_cones()
            arr = ConeArray()
            arr.header.frame_id = frame["id"]
            arr.header.stamp = node.get_clock().now().to_msg()
            for i, (p, lab) in enumerate(zip(xy, labs)):
                c = Cone()
                c.id = i
                c.color = COLOR_OF_LABEL.get(lab, 0)
                c.position.x, c.position.y = float(p[0]), float(p[1])
                c.confidence = float(min(1.0, conf[i]))
                arr.cones.append(c)
            pub_map.publish(arr)
            pub_viz.publish(map_markers(arr))

    node.create_timer(0.02, tick)
    t_end = time.monotonic() + a.seconds if a.seconds > 0 else math.inf
    try:
        while rclpy.ok() and time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        print(json.dumps({"stats": srv.stats, "fit_ms_p50": round(float(np.median(proc_ms)), 1) if proc_ms else None,
                          "fit_ms_max": round(float(max(proc_ms)), 1) if proc_ms else None}), flush=True)
        if logf is not None:
            logf.close()
        node.destroy_node()
        if rclpy.ok():                  # Ctrl+C: rclpy's handler has shut the context down already
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
