"""Acceleration event (FS-style): standing start, front of the car 0.30 m behind the start line, timed from the
start line to the finish line (75 m), cone down/out +2 s, the whole car outside the lane is a DNF.

Courses:
- AccelCourse.standard(): the rulebook layout (75 m, 3 m wide, cones every 5 m), synthetic; for offline runs.
- AccelCourse.from_json() / load(): a track JSON with an "accel" block (start_line, finish_line, lane_width_m,
  stage_gap_m, run_off_m; points as lat/lng in the file's projection) and cones tagged "event": "accel", e.g.
  the generated tools/trackgen tracks.
- AccelCourse.launch_on_skidpad(): a short sprint on the skidpad's entry -> exit axis, so launch control can be
  tuned in the game while the skidpad map is loaded (the first 20 m decide most of an acceleration run).

The launch driver keeps the path follower's steering and replaces the speed controller: throttle ramp from
`launch_thr` to 1 over `launch_ramp_s`, then traction control on the driven wheels' slip ratio. Optional staging
before that (`launch_hold_s`, `launch_pre_s`, `launch_pre_thr`): brake held in gear 1, the last part with throttle
against the brake, so the game's automatic clutch starts the launch from a known state.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from corridor import Corridor
from driver import Command, Obs, PathDriver, VehicleInfo
from route import Route, RouteBuilder
from track import TRACKS_DIR, wrap_pi

ACCEL_PARAMS = ["launch_thr", "launch_ramp_s", "tc_slip", "tc_gain", "la_min", "k_cte"]


class LaunchDriver(PathDriver):
    def reset(self) -> None:
        super().reset()
        self.t0: float | None = None
        self.t_stage: float | None = None
        self.tc_cut = 0.0

    def act(self, o: Obs) -> Command:
        cmd = super().act(o)  # steering along the path, gear request, stop mode braking
        if self.stop_mode:
            return cmd
        p = self.params
        # staging (launch_hold_s > 0): brake held in gear 1, the last launch_pre_s with throttle against the brake
        if getattr(self, "t_stage", None) is None:
            self.t_stage = o.t
        hold = float(p.get("launch_hold_s", 0.0))
        if hold > 0.0 and self.t0 is None and o.t - self.t_stage < hold - 1e-6:
            pre = float(p.get("launch_pre_s", 0.0))
            thr = float(p.get("launch_pre_thr", 0.6)) if o.t - self.t_stage >= hold - pre - 1e-6 else 0.0
            return Command(steer=cmd.steer, throttle=thr, brake=1.0, gear=1 if o.gear <= 0 else -2)
        if getattr(self, "t0", None) is None:
            self.t0, self.tc_cut = o.t, 0.0
        el = o.t - self.t0
        ramp = p["launch_ramp_s"]
        thr = 1.0 if ramp <= 1e-3 else min(1.0, p["launch_thr"] + (1.0 - p["launch_thr"]) * el / ramp)
        if p["tc_gain"] > 0.0 and o.slip_ratio:
            slip = max(abs(s) for s in o.slip_ratio)
            target_cut = min(1.0, p["tc_gain"] * max(0.0, slip - p["tc_slip"]))
            # cut fast, give back over ~0.1 s
            self.tc_cut = target_cut if target_cut > self.tc_cut else self.tc_cut + 0.3 * (target_cut - self.tc_cut)
            thr *= 1.0 - self.tc_cut
        return Command(steer=cmd.steer, throttle=max(0.0, min(1.0, thr)), brake=0.0, gear=cmd.gear)


class AccelCourse:
    kind = "accel"
    param_names = ACCEL_PARAMS
    CONE_PENALTY_S = 2.0

    def __init__(self, start_line: np.ndarray, direction: np.ndarray, vehicle: VehicleInfo, length_m: float = 75.0,
                 half_width_m: float = 1.5, cones_xy: np.ndarray | None = None, stage_gap_m: float = 0.30,
                 run_out_m: float = 60.0, track_id: str = "accel_std", event: str = "accel"):
        d = np.asarray(direction, dtype=float)
        self.dir = d / np.linalg.norm(d)
        self.normal = np.array([-self.dir[1], self.dir[0]])
        self.start_line = np.asarray(start_line, dtype=float)
        self.vehicle = vehicle
        self.length_m = length_m
        self.half_width_m = half_width_m
        self.cones_xy = np.zeros((0, 2)) if cones_xy is None else np.asarray(cones_xy, dtype=float)
        self.stage_gap_m = stage_gap_m
        self.run_out_m = run_out_m
        self.track_id = track_id
        self.event = event
        self.warnings: list[str] = []
        start = self.start_line - (vehicle.front_m + stage_gap_m) * self.dir
        end = self.start_line + (length_m + run_out_m) * self.dir
        self._path = RouteBuilder(*start, step=0.25).line_to(*end).build(name=f"{event} {length_m:g} m")
        self.length = self._path.length

    # ---------------------------------------------------------------- layouts
    @staticmethod
    def standard(vehicle: VehicleInfo, length_m: float = 75.0, width_m: float = 3.0) -> "AccelCourse":
        cones = [(x, s * width_m / 2) for x in np.arange(0.0, length_m + 0.1, 5.0) for s in (-1, 1)]
        return AccelCourse(np.zeros(2), np.array([1.0, 0.0]), vehicle, length_m, width_m / 2, np.array(cones))

    @staticmethod
    def from_json(j: dict, vehicle: VehicleInfo, track_id: str = "", length_m: float | None = None,
                  run_out_m: float = 60.0) -> "AccelCourse":
        """Course from the "accel" block of a track JSON. length_m: timed length (default: start to finish line);
        run_out_m: braking distance after the finish, at most the file's run_off_m."""
        P = j["projection"]

        def xy(p: dict) -> np.ndarray:
            return np.array([(p["lng"] - P["lng0"]) * P["mlng"], (p["lat"] - P["lat0"]) * P["mlat"]])

        a = j["accel"]
        start, finish = xy(a["start_line"]), xy(a["finish_line"])
        full = float(np.linalg.norm(finish - start))
        cones = np.array([xy(c) for c in j.get("cones", []) if c.get("event") == "accel"]).reshape(-1, 2)
        run_out = min(run_out_m, float(a.get("run_off_m", run_out_m)) + full - (length_m or full))
        return AccelCourse(start, (finish - start) / full, vehicle, length_m or full,
                           half_width_m=0.5 * float(a["lane_width_m"]), cones_xy=cones,
                           stage_gap_m=float(a.get("stage_gap_m", 0.30)), run_out_m=run_out, track_id=track_id)

    @staticmethod
    def load(track_id: str, vehicle: VehicleInfo, tracks_dir: Path = TRACKS_DIR, **kw) -> "AccelCourse":
        path = Path(tracks_dir) / f"{track_id}.json"
        return AccelCourse.from_json(json.loads(path.read_text(encoding="utf-8")), vehicle, track_id, **kw)

    @staticmethod
    def launch_on_skidpad(geo, vehicle: VehicleInfo, length_m: float = 20.0) -> "AccelCourse":
        fwd = geo.forward
        start_line = geo.start + (vehicle.front_m + 0.30) * fwd  # base_link starts on the start marker
        return AccelCourse(start_line, fwd, vehicle, length_m, half_width_m=1.4, cones_xy=geo.cones_xy,
                           run_out_m=25.0, track_id=geo.track_id, event="launch")

    # ---------------------------------------------------------------- course interface
    def path(self, params: dict) -> Route:
        return self._path

    def start_pose(self, path: Route) -> tuple[float, float, float]:
        return path.pose_at(0.0)

    def make_driver(self, path: Route, vehicle: VehicleInfo, params: dict) -> LaunchDriver:
        return LaunchDriver(path, vehicle, params)

    def make_timer(self, path: Route) -> "AccelTimer":
        return AccelTimer(self)

    def corridor(self, path: Route) -> Corridor:
        """The lane (half_width_m either side of the start/finish axis) relative to the path, which runs on it."""
        d = (np.asarray(path.xy, dtype=float) - self.start_line) @ self.normal
        return Corridor(s=np.asarray(path.s, dtype=float).copy(), left=self.half_width_m - d,
                        right=-self.half_width_m - d, closed=False, length=float(path.length))

    def meta(self) -> dict:
        return {"event": self.event, "timed_length_m": self.length_m, "lane_half_width_m": self.half_width_m,
                "start_line": self.start_line.round(3).tolist(), "direction": self.dir.round(4).tolist()}


class AccelTimer:
    def __init__(self, course: AccelCourse, max_time_s: float = 30.0, stuck_s: float = 4.0):
        self.c = course
        self.veh = course.vehicle
        self.max_time, self.stuck_s = max_time_s, stuck_s
        self.status, self.reason = "running", ""
        self.t0 = self.t_start = self.t_finish = None
        self.prev: tuple[float, float] | None = None   # (t, front_s)
        self.best_s, self.best_t = -1e9, 0.0
        self.hit: list[int] = []
        self.v_max = 0.0
        self.v_finish = None
        self.splits: dict[str, float] = {}

    @property
    def done(self) -> bool:
        return self.status != "running"

    def _frame(self, o: Obs) -> tuple[float, float]:
        rel = np.array([o.x, o.y]) - self.c.start_line
        return float(rel @ self.c.dir), float(rel @ self.c.normal)

    def lateral(self, o: Obs) -> float:
        return self._frame(o)[1]

    def update(self, o: Obs) -> None:
        if self.t0 is None:
            self.t0, self.best_t = o.t, o.t
        s, lat = self._frame(o)
        front = s + self.veh.front_m * math.cos(wrap_pi(o.yaw - math.atan2(self.c.dir[1], self.c.dir[0])))
        self.v_max = max(self.v_max, o.speed)
        if front > self.best_s + 0.05:
            self.best_s, self.best_t = front, o.t
        if self.prev is not None:
            t0, f0 = self.prev
            for mark in (0.0, 10.0, 20.0, 40.0, 60.0, self.c.length_m):
                if f0 < mark <= front:
                    tc = t0 + (mark - f0) / max(front - f0, 1e-9) * (o.t - t0)
                    if mark == 0.0:
                        self.t_start = tc
                    elif self.t_start is not None and mark < self.c.length_m:
                        self.splits[f"{mark:g}m"] = round(tc - self.t_start, 4)
                    if mark == self.c.length_m and self.t_start is not None:
                        self.t_finish, self.v_finish = tc, o.speed
        self.prev = (o.t, front)
        self._cones(o)
        if self.t_finish is not None:
            self.status, self.reason = "ok", "finished"
        elif abs(lat) > self.c.half_width_m + self.veh.half_width_m:
            self.status, self.reason = "dnf", "off_course"
        elif o.speed > 2.0 and abs(wrap_pi(o.yaw - math.atan2(self.c.dir[1], self.c.dir[0]))) > math.radians(60):
            self.status, self.reason = "dnf", "spun"
        elif o.t - self.best_t > self.stuck_s:
            self.status, self.reason = "dnf", "stuck"
        elif o.t - self.t0 > self.max_time:
            self.status, self.reason = "dnf", "timeout"

    def _cones(self, o: Obs) -> None:
        c = self.c.cones_xy
        if len(c) == 0:
            return
        dx, dy = c[:, 0] - o.x, c[:, 1] - o.y
        cy, sy = math.cos(o.yaw), math.sin(o.yaw)
        for i in np.nonzero(dx * dx + dy * dy < 9.0)[0]:
            bx = cy * dx[i] + sy * dy[i]
            by = -sy * dx[i] + cy * dy[i]
            if (-self.veh.rear_m - 0.12 <= bx <= self.veh.front_m + 0.12 and abs(by) <= self.veh.half_width_m + 0.12
                    and int(i) not in self.hit):
                self.hit.append(int(i))

    def result(self) -> dict:
        ok = self.status == "ok"
        t = (self.t_finish - self.t_start) if ok else None
        pen = self.c.CONE_PENALTY_S * len(self.hit)
        if ok:
            cost = t + pen
        else:
            frac = min(1.0, max(0.0, self.best_s) / self.c.length_m)
            cost = 1000.0 + 1000.0 * (1.0 - frac)
        return {"status": self.status, "reason": self.reason,
                "lap_times": [round(t, 4)] if ok else [], "lap_penalties": [round(pen, 3)] if ok else [],
                "splits": self.splits, "v_finish": round(self.v_finish, 3) if self.v_finish is not None else None,
                "cones_hit": self.hit, "off_course": int(self.reason == "off_course"),
                "progress_m": round(max(self.best_s, 0.0), 2), "v_max": round(self.v_max, 3), "lat_acc_max": 0.0,
                "cost": round(cost, 4)}
