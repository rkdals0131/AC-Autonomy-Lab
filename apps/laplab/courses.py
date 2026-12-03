"""Courses: what to drive and how it is scored. Every course offers

    path(params) -> reference path for the driver     start_pose(path) -> (x, y, yaw)
    make_timer(path) -> timer (update/done/result)    meta() -> dict, warnings, length, track_id
    make_driver(path, vehicle, params) -> driver      corridor(path) -> Corridor(s, left, right)

Corridor: the drivable band around a reference path, sampled at the path's own points (s = path.s), as signed
lateral offsets in metres from the path (+ = left of the driving direction): left > 0 > right normally. The
edges are the cone lines (cone centres; on circuits, slalom cones narrow the side the path passes them on), so
a consumer subtracts the car's half width, the cone radius and its own margin. Corridor.at(s) interpolates.
"""
from __future__ import annotations

import numpy as np

from accel import AccelCourse
from corridor import Corridor
from driver import CIRCUIT_PARAMS, Obs, VehicleInfo
from line import Lines, path_track, plan_lines
from skidpad import SkidpadCourse, SkidpadGeometry
from timing import LapTimer, TimingConfig, episode_cost
from track import Track, oval_track


CIRCUIT_TRIM_PARAMS = ["line", "a_lat", "a_acc", "a_brake", "v_max", "t_preview", "tr_lambda", "tr_zeta", "tr_ki",
                       "tr_kr", "tr_preview", "alpha_cap", "k_alpha", "rear_cap", "kp_speed", "k_us"]
FRICTION_CIRCLE = ("auto", "on", "off")
LINE_CLEARANCE_M, CONE_RADIUS_M = 0.25, 0.12     # line.plan_lines defaults (the corridor undoes this margin)


class CircuitCourse:
    """Closed track (endurance/trackdrive style): timed lap(s) from a standing start behind the line.

    driver: 'path' (PathDriver) or 'trim' (trim.TrimDriver: curvature-level steering, front-slip speed governor,
    pedal friction circle, rear guard). friction_circle: speed profile that brakes / accelerates only within what
    the friction circle leaves while cornering (driver.speed_profile); 'auto' = on for trim, off for path (the
    path driver's tuned sessions predate it)."""
    kind = "circuit"
    param_names = CIRCUIT_PARAMS

    def __init__(self, track: Track, vehicle: VehicleInfo, laps: int = 1, objective: str = "sum",
                 start_offset_m: float = 6.0, slalom: str = "alternate", driver: str = "path",
                 friction_circle: str | bool = "auto"):
        if driver not in ("path", "trim"):
            raise ValueError("circuit driver must be 'path' or 'trim'")
        if isinstance(friction_circle, bool):
            friction_circle = "on" if friction_circle else "off"
        if friction_circle not in FRICTION_CIRCLE:
            raise ValueError(f"friction_circle must be one of {FRICTION_CIRCLE}")
        self.driver = driver
        self.friction_circle = (driver == "trim") if friction_circle == "auto" else friction_circle == "on"
        if driver == "trim":
            self.param_names = list(CIRCUIT_TRIM_PARAMS)
        self.centerline = track
        self.vehicle = vehicle
        self.track_id = track.track_id
        self.length = track.length
        self.laps, self.objective, self.start_offset_m = laps, objective, start_offset_m
        self.lines: Lines = plan_lines(track, vehicle.half_width_m, front_m=vehicle.front_m, rear_m=vehicle.rear_m,
                                       slalom=slalom, clearance_m=LINE_CLEARANCE_M, cone_radius_m=CONE_RADIUS_M)
        self._margin = vehicle.half_width_m + LINE_CLEARANCE_M + CONE_RADIUS_M
        self.warnings = list(self.lines.warnings)
        self.timing = track.with_widths(self.lines.cone_left, -self.lines.cone_right)
        self._paths: dict[float, Track] = {}

    def path(self, params: dict) -> Track:
        key = round(float(params.get("line", 0.0)), 4)
        if key not in self._paths:
            if len(self._paths) > 64:
                self._paths.clear()
            p = path_track(self.centerline, self.lines.offsets(key))
            p.friction_circle = self.friction_circle
            p.line_offsets = self.lines.offsets(key)      # n from the centerline, same point index
            self._paths[key] = p
        return self._paths[key]

    def make_driver(self, path: Track, vehicle: VehicleInfo, params: dict):
        if self.driver == "trim":
            from trim import TrimDriver
            return TrimDriver(path, vehicle, params)
        from driver import PathDriver
        return PathDriver(path, vehicle, params)

    def corridor(self, path: Track) -> Corridor:
        """Cone lines relative to a path of this course (it has the centerline's point index). Slalom cones
        narrow the side the lines pass them on (line.plan_lines bounds plus the margin they were built with)."""
        ln = self.lines
        n = getattr(path, "line_offsets", None)
        if n is None or len(n) != self.centerline.n:
            n = _offsets_from(self.centerline, path)
        left = np.minimum(ln.cone_left, ln.hi + self._margin) - n
        right = np.maximum(ln.cone_right, ln.lo - self._margin) - n
        return Corridor(s=np.asarray(path.s, dtype=float).copy(), left=left, right=right, closed=True,
                        length=float(path.length))

    def start_pose(self, path: Track) -> tuple[float, float, float]:
        i0 = self.centerline.index_at(-self.start_offset_m)
        return float(path.xy[i0, 0]), float(path.xy[i0, 1]), float(path.seg_heading[i0])

    def make_timer(self, path: Track) -> "CircuitTimer":
        return CircuitTimer(self, self.centerline.index_at(-self.start_offset_m))

    def meta(self) -> dict:
        return {"event": "circuit", "driver": self.driver, "friction_circle": self.friction_circle,
                "laps": self.laps, "objective": self.objective,
                "direction": "ccw" if self.centerline.signed_area() > 0 else "cw",
                "obstacles": [{"s": round(o.s0, 1), "side": "left" if o.side > 0 else "right", "cones": len(o.cones)}
                              for o in self.lines.obstacles]}


class CircuitTimer:
    def __init__(self, course: CircuitCourse, hint: int):
        self.course = course
        self.timer = LapTimer(course.timing, course.vehicle, TimingConfig(laps=course.laps))
        self.hint = hint
        self.pr = None

    @property
    def done(self) -> bool:
        return self.timer.done

    def update(self, o: Obs) -> None:
        self.pr = self.course.timing.project(o.x, o.y, self.hint)
        self.hint = self.pr.index
        self.timer.update(o, self.pr)

    def lateral(self, o: Obs) -> float:
        return self.pr.d if self.pr is not None else 0.0

    def result(self) -> dict:
        out = self.timer.res.to_dict()
        out["cost"] = round(episode_cost(self.timer.res, self.course.length, self.course.laps, self.course.objective), 4)
        return out


EVENTS = ("auto", "circuit", "skidpad", "accel", "launch")


def make_course(track_id: str, vehicle: VehicleInfo, laps: int = 1, objective: str = "sum",
                start_offset_m: float = 6.0, slalom: str = "alternate", reverse: bool | None = None,
                event: str = "auto", accel_length_m: float | None = None, driver: str = "path",
                scoring: str = "fs", transitions: str = "tangent", friction_circle: str | bool = "auto"):
    """track_id: a tracks/<id>.json, or synthetic 'oval', 'skidpad_std', 'accel_std'.
    event 'auto' picks from the id; 'launch' is a short straight sprint on a skidpad map's entry axis.
    driver: 'path' or 'trim' (skidpad and circuit); friction_circle: circuit speed profile (CircuitCourse)."""
    tid = track_id.lower()
    if event == "auto":
        event = ("accel" if "accel" in tid else "skidpad" if "skidpad" in tid else "circuit")
    if event == "accel":
        if tid == "accel_std":
            return AccelCourse.standard(vehicle, length_m=accel_length_m or 75.0)
        return AccelCourse.load(track_id, vehicle, length_m=accel_length_m)
    if event in ("skidpad", "launch"):
        geo = SkidpadGeometry.standard() if tid == "skidpad_std" else SkidpadGeometry.load(track_id)
        if event == "launch":
            return AccelCourse.launch_on_skidpad(geo, vehicle, length_m=accel_length_m or 20.0)
        return SkidpadCourse(geo, vehicle, driver=driver, scoring=scoring, transitions=transitions)
    track = oval_track() if tid == "oval" else Track.load(track_id, reverse=reverse)
    return CircuitCourse(track, vehicle, laps, objective, start_offset_m, slalom,
                         driver=driver if driver in ("path", "trim") else "path", friction_circle=friction_circle)


def _offsets_from(centerline: Track, path) -> np.ndarray:
    """Signed offset of a path's points from the centerline points (same index) along the centerline normals."""
    xy = np.asarray(path.xy, dtype=float)
    if len(xy) != centerline.n:
        raise ValueError("corridor: the path does not have the centerline's points (not a path of this course)")
    return ((xy - centerline.xy) * centerline.normals()).sum(axis=1)
