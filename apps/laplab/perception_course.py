"""Course node: cone map + course fit + refits in their own process (P1, docs/17 section 10.9).

The real car runs mapping and course estimation beside the controller, not inside it. This node takes the cone
detections (ac_msgs/ConeArray, base_link, capture stamps) and the pose (GT odom here), keeps the map, fits the
event's course and publishes it; the driver (drive.py --perception ...,remote=1) only builds the path from it and
swaps it in at its safe point (perception_live.RemoteRefit). No new message types:

  /ac/perception/course_cmd  std_msgs/String JSON  driver -> node  {"cmd": "reset", "episode": id, "stamp": t}
                                                   (the car stands at the start from t on: a new map)
  /ac/perception/course      std_msgs/String JSON  node -> driver  {"episode", "seq", "phase": static|online,
                                                   "stamp", "kind", "geo" (course parameters), "fit" (fit diag),
                                                   "quality" {"rms_m", "n", "map_cones"}, "limited", "pose0"}
  /ac/perception/map         ac_msgs/ConeArray     node -> anyone  map cones in the odom frame (2 Hz),
                                                   confidence = hits / scans since the reset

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


def geo_change(a: dict | None, b: dict) -> float:
    """Largest movement of a course parameter between two geos (m; inf without a previous one)."""
    if a is None or a.get("kind") != b.get("kind"):
        return math.inf
    if b["kind"] == "skidpad":
        d = [np.linalg.norm(np.subtract(a[k], b[k])) for k in ("c_right", "c_left", "start", "finish")]
        d += [abs(a[k] - b[k]) for k in ("r_inner", "r_outer")]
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
                course, diag = self.est.build(xy, labs, self.pose0)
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
            course, diag = self.est.build(xy, labs, self.pose0, refine=True)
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

    rclpy.init()
    node = rclpy.create_node("perception_course")
    srv = CourseServer(gt_course_for(a.event, VehicleInfo()), VehicleInfo(), look_s=a.look_s, refit_s=a.refit_s,
                       static_frac=a.static_frac, max_step_m=a.max_step, min_change_m=a.min_change, mapper=a.mapper)
    rel = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub_course = node.create_publisher(String, "/ac/perception/course", latched)
    pub_map = node.create_publisher(ConeArray, "/ac/perception/map", rel)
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

    def on_cmd(m):
        try:
            c = json.loads(m.data)
        except ValueError:
            return
        if c.get("cmd") == "reset":
            srv.reset(c.get("episode", ""), float(c["stamp"]))
            node.get_logger().info(f"reset: episode {c.get('episode')} at {c['stamp']:.2f}")

    node.create_subscription(ConeArray, a.cones, on_cones, rel)
    node.create_subscription(Odometry, a.odom, on_odom, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(String, "/ac/perception/course_cmd", on_cmd, rel)
    logf = open(a.log, "a") if a.log else None
    t_map = [0.0]
    proc_ms: list[float] = []

    def tick():
        t1 = time.perf_counter()
        out = srv.step()
        if out is not None:
            proc_ms.append((time.perf_counter() - t1) * 1e3)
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
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
