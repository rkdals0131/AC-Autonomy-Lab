"""Courses: what to drive and how it is scored. Every course offers

    path(params) -> reference path for the driver     start_pose(path) -> (x, y, yaw)
    make_timer(path) -> timer (update/done/result)    meta() -> dict, warnings, length, track_id
"""
from __future__ import annotations

from driver import Obs, VehicleInfo
from line import Lines, path_track, plan_lines
from skidpad import SkidpadCourse, SkidpadGeometry
from timing import LapTimer, TimingConfig, episode_cost
from track import Track, oval_track


class CircuitCourse:
    """Closed track (endurance/trackdrive style): timed lap(s) from a standing start behind the line."""
    kind = "circuit"

    def __init__(self, track: Track, vehicle: VehicleInfo, laps: int = 1, objective: str = "sum",
                 start_offset_m: float = 6.0, slalom: str = "alternate"):
        self.centerline = track
        self.vehicle = vehicle
        self.track_id = track.track_id
        self.length = track.length
        self.laps, self.objective, self.start_offset_m = laps, objective, start_offset_m
        self.lines: Lines = plan_lines(track, vehicle.half_width_m, front_m=vehicle.front_m, rear_m=vehicle.rear_m,
                                       slalom=slalom)
        self.warnings = list(self.lines.warnings)
        self.timing = track.with_widths(self.lines.cone_left, -self.lines.cone_right)
        self._paths: dict[float, Track] = {}

    def path(self, params: dict) -> Track:
        key = round(float(params.get("line", 0.0)), 4)
        if key not in self._paths:
            if len(self._paths) > 64:
                self._paths.clear()
            self._paths[key] = path_track(self.centerline, self.lines.offsets(key))
        return self._paths[key]

    def start_pose(self, path: Track) -> tuple[float, float, float]:
        i0 = self.centerline.index_at(-self.start_offset_m)
        return float(path.xy[i0, 0]), float(path.xy[i0, 1]), float(path.seg_heading[i0])

    def make_timer(self, path: Track) -> "CircuitTimer":
        return CircuitTimer(self, self.centerline.index_at(-self.start_offset_m))

    def meta(self) -> dict:
        return {"event": "circuit", "laps": self.laps, "objective": self.objective,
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


def make_course(track_id: str, vehicle: VehicleInfo, laps: int = 1, objective: str = "sum",
                start_offset_m: float = 6.0, slalom: str = "alternate", reverse: bool | None = None):
    tid = track_id.lower()
    if tid == "oval":
        return CircuitCourse(oval_track(), vehicle, laps, objective, start_offset_m, slalom)
    if tid == "skidpad_std":
        return SkidpadCourse(SkidpadGeometry.standard(), vehicle)
    if "skidpad" in tid:
        return SkidpadCourse(SkidpadGeometry.load(track_id), vehicle)
    return CircuitCourse(Track.load(track_id, reverse=reverse), vehicle, laps, objective, start_offset_m, slalom)
