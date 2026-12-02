"""Lap timing and penalties from ground truth.

- Timing starts when the car first crosses the start/finish line (s = 0) and each later crossing ends a lap.
  Crossing times are interpolated between frames on the sim clock.
- Cone hits (DOO): a GT cone inside the car footprint (rectangle around base_link, inflated by the cone
  radius). Each cone is counted once per episode. This is a geometric estimate: the game may not move the cone.
- Off course (OC): the whole car beyond a corridor edge (centre offset > edge + half width), counted once
  per excursion.
- DNF: far off the corridor, spun round, stuck, or out of time.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from driver import Obs, VehicleInfo
from track import Projection, Track, wrap_pi


@dataclass
class TimingConfig:
    laps: int = 1
    cone_penalty_s: float = 2.0
    off_course_penalty_s: float = 10.0
    cone_radius_m: float = 0.12
    dnf_offset_m: float = 6.0        # beyond an edge by more than this (plus half width) -> DNF
    dnf_heading_deg: float = 100.0   # heading error vs. the track direction -> spun
    stuck_s: float = 6.0             # no progress for this long (after the start) -> DNF
    max_lap_s: float = 240.0         # per lap; the episode ends as DNF after laps * max_lap_s + 20 s


@dataclass
class LapResult:
    status: str = "running"          # running / ok / dnf
    reason: str = ""
    lap_times: list[float] = field(default_factory=list)
    lap_penalties: list[float] = field(default_factory=list)
    cones_hit: list[int] = field(default_factory=list)   # cone indices
    off_course: int = 0
    progress_m: float = 0.0          # timed distance (from the line)
    elapsed_s: float = 0.0           # since the episode start
    v_max: float = 0.0
    lat_acc_max: float = 0.0

    def to_dict(self) -> dict:
        return {
            "status": self.status, "reason": self.reason,
            "lap_times": [round(t, 4) for t in self.lap_times],
            "lap_penalties": self.lap_penalties,
            "cones_hit": self.cones_hit, "off_course": self.off_course,
            "progress_m": round(self.progress_m, 2), "elapsed_s": round(self.elapsed_s, 3),
            "v_max": round(self.v_max, 3), "lat_acc_max": round(self.lat_acc_max, 3),
        }


class LapTimer:
    def __init__(self, track: Track, vehicle: VehicleInfo, cfg: TimingConfig):
        self.trk, self.veh, self.cfg = track, vehicle, cfg
        self.res = LapResult()
        self.total: float | None = None   # unwrapped progress (m), 0 at the first line crossing
        self.prev_total = 0.0
        self.prev_t = 0.0
        self.t0: float | None = None
        self.crossings: list[float] = []
        self.hit_set: set[int] = set()
        self.hits_this_lap = 0
        self.oc_this_lap = 0
        self.outside = False
        self.best_total = -1e9
        self.best_total_t = 0.0

    @property
    def done(self) -> bool:
        return self.res.status != "running"

    def update(self, o: Obs, pr: Projection) -> LapResult:
        trk, cfg, res = self.trk, self.cfg, self.res
        if self.t0 is None:
            self.t0 = o.t
            # start behind the line: s close to the length -> negative progress
            self.total = pr.s - trk.length if pr.s > trk.length / 2 else pr.s
            self.prev_total, self.prev_t = self.total, o.t
            self.best_total, self.best_total_t = self.total, o.t
            return res
        ds = pr.s - (self.total % trk.length)
        if ds < -trk.length / 2:
            ds += trk.length
        elif ds > trk.length / 2:
            ds -= trk.length
        self.total += ds
        res.elapsed_s = o.t - self.t0

        # line crossings (upward through k * length)
        k_next = len(self.crossings)
        line = k_next * trk.length
        if self.prev_total < line <= self.total and self.total > self.prev_total:
            f = (line - self.prev_total) / (self.total - self.prev_total)
            tc = self.prev_t + f * (o.t - self.prev_t)
            self.crossings.append(tc)
            if len(self.crossings) >= 2:
                res.lap_times.append(self.crossings[-1] - self.crossings[-2])
                res.lap_penalties.append(self.hits_this_lap * cfg.cone_penalty_s
                                         + self.oc_this_lap * cfg.off_course_penalty_s)
                self.hits_this_lap = 0
                self.oc_this_lap = 0
            if len(res.lap_times) >= cfg.laps:
                res.status, res.reason = "ok", "finished"
        self.prev_total, self.prev_t = self.total, o.t
        res.progress_m = max(0.0, self.total)
        res.v_max = max(res.v_max, o.speed)
        res.lat_acc_max = max(res.lat_acc_max, abs(o.vx * o.yaw_rate))
        if self.total > self.best_total + 0.5:
            self.best_total, self.best_total_t = self.total, o.t

        timing = len(self.crossings) >= 1 and res.status == "running"
        if timing:
            self._cones(o)
            self._off_course(pr)
        if res.status != "running":
            return res

        # DNF checks
        hw = self.veh.half_width_m
        if pr.d > pr.width_l + hw + cfg.dnf_offset_m or pr.d < -(pr.width_r + hw + cfg.dnf_offset_m):
            return self._dnf("off_track")
        if o.speed > 2.0 and abs(wrap_pi(o.yaw - pr.heading)) > math.radians(cfg.dnf_heading_deg):
            return self._dnf("spun")
        if o.t - self.best_total_t > cfg.stuck_s:
            return self._dnf("stuck")
        if res.elapsed_s > cfg.laps * cfg.max_lap_s + 20.0:
            return self._dnf("timeout")
        return res

    def _dnf(self, reason: str) -> LapResult:
        self.res.status, self.res.reason = "dnf", reason
        return self.res

    def _cones(self, o: Obs) -> None:
        c = self.trk.cones_xy
        if len(c) == 0:
            return
        dx, dy = c[:, 0] - o.x, c[:, 1] - o.y
        near = np.nonzero(dx * dx + dy * dy < 9.0)[0]
        if len(near) == 0:
            return
        cy, sy = math.cos(o.yaw), math.sin(o.yaw)
        r = self.cfg.cone_radius_m
        for i in near:
            bx = cy * dx[i] + sy * dy[i]
            by = -sy * dx[i] + cy * dy[i]
            if -self.veh.rear_m - r <= bx <= self.veh.front_m + r and abs(by) <= self.veh.half_width_m + r:
                if int(i) not in self.hit_set:
                    self.hit_set.add(int(i))
                    self.res.cones_hit.append(int(i))
                    self.hits_this_lap += 1

    def _off_course(self, pr: Projection) -> None:
        hw = self.veh.half_width_m
        out = pr.d > pr.width_l + hw or pr.d < -(pr.width_r + hw)
        if out and not self.outside:
            self.res.off_course += 1
            self.oc_this_lap += 1
        self.outside = out


def episode_cost(res: LapResult, track_length: float, laps: int, objective: str = "sum") -> float:
    """Lower is better. Finished: lap time(s) + penalties. DNF ranks below every finish, more progress first."""
    if res.status == "ok" and res.lap_times:
        times = [t + p for t, p in zip(res.lap_times, res.lap_penalties)]
        return float(min(times)) if objective == "best" else float(sum(times))
    frac = min(1.0, res.progress_m / (track_length * max(1, laps))) if track_length > 0 else 0.0
    return 1000.0 + 1000.0 * (1.0 - frac)
