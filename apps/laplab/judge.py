"""Event judge: the officials' timing system of a sim event, independent of the driving stack.

    # the game (relay running, domain 43): arm it from the launcher UI or here
    pixi run python apps/laplab/judge.py --event skidpad --track acl_proving_ground-all \
        --vehicle data/notes/s2/game_sensors.json
    ros2 topic pub --once /ac/event/select std_msgs/msg/String \
        "{data: '{\"event\": \"skidpad\", \"track\": \"acl_proving_ground-all\", \"driver\": \"manual\"}'}"

It sees only the game's ground truth (/ac/ground_truth/ego/odom, /ac/ground_truth/cones) and the track layout
(tracks/<id>.json), never the stack's topics, so it times any driver: the real-car stack, drive.py or a person.
Timing, cone hits and the stop check are the courses' own (skidpad.SkidpadTimer / SkidpadCourse.stop_check,
accel.AccelTimer), by import: the judge adds the run's life cycle around them (staging, start, phases, reset,
standstill, log). docs/19_event_judge.md has the rules it applies and the topic schema (laplab-event/1).

Selection: std_msgs/String JSON on /ac/event/select (reliable; volatile or transient local), e.g.
    {"event": "skidpad" | "acceleration" | "none", "track": "acl_proving_ground-all", "driver": "stack" | "manual",
     "scoring": "ksae"}                       (scoring: skidpad only, SkidpadCourse.SCORINGS, default ksae)
The same selection again while a run is in progress changes nothing; any other selection (or the same one after a
finished / DNF run) re-arms: phase staging, a new run_id.

Output: /ac/event/state, std_msgs/String JSON (reliable + transient local, depth 1: the last state is latched), at
10 Hz and at once on every phase change. Log: one JSON line per finished or DNF run in data/events/<date>.jsonl.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from accel import AccelCourse, AccelTimer  # noqa: E402
from driver import Obs, VehicleInfo  # noqa: E402
from skidpad import SkidpadCourse, SkidpadGeometry  # noqa: E402
from track import TRACKS_DIR, wrap_pi  # noqa: E402

SCHEMA = "laplab-event/1"
REPO = HERE.parents[1]
LOG_DIR = REPO / "data" / "events"
GT_ODOM = "/ac/ground_truth/ego/odom"
GT_CONES = "/ac/ground_truth/cones"
SELECT_TOPIC = "/ac/event/select"
STATE_TOPIC = "/ac/event/state"

START_AREA_M = 3.0          # base_link within this of the staging pose (and heading within START_HEADING_DEG)
START_HEADING_DEG = 60.0
MOVE_MPS = 0.3              # the run starts when the car moves faster than this inside the start area
STANDSTILL_MPS = 0.3        # standstill after the scored part (episode.py's stop rule)
TELEPORT_M = 2.0            # a jump between two frames this much longer than the speed explains: a teleport
NO_STOP_S = 30.0            # no standstill this long after the scored part: DNF no_stop
RULES = {"stop_fail": "dnf", "stop_penalty_s": 2.0, "cone_penalty_s": 2.0}
STOP_FAIL_MODES = ("dnf", "penalty")
ESTOP_OWNER = "launcher_estop"
DISARM_ESTOP = {1: "lease_timeout", 4: "panic", 9: "res", 10: "fault"}
AS_EMERGENCY = 5
EVENTS = {"skidpad": "skidpad", "acceleration": "acceleration", "accel": "acceleration", "none": "none"}
SKID_PHASES = ("entry", "right_1", "right_2", "left_1", "left_2")
LAP_NAMES = ("right_1", "right_2", "left_1", "left_2")
TIMED_LAPS = {"ksae": {"right_2", "left_2"}, "fs": {"right_2", "left_2"}, "laps4": set(LAP_NAMES)}
RUNNING = ("entry", "right_1", "right_2", "left_1", "left_2", "exit", "stopping", "run", "braking")


def _r(v, n: int = 4):
    return None if v is None else round(float(v), n)


def _xy(cones, ids) -> list:
    c = np.asarray(cones, float).reshape(-1, 2)
    return [[round(float(c[i, 0]), 2), round(float(c[i, 1]), 2)] for i in ids]


# ----------------------------------------------------------------------------------------------- one run
class SkidpadRun:
    """A skidpad run on SkidpadTimer: phases from its timing-line crossings, after the 5th (the score) exit until
    the car's rear passes the finish marker, then stopping; at the first standstill SkidpadCourse.stop_check."""
    event = "skidpad"

    def __init__(self, course: SkidpadCourse, rules: dict):
        self.course = course
        self.rules = rules
        self.path = course.path({"line": 0.0})
        self.timer = course.make_timer(self.path)
        self.t_begin: float | None = None
        self.exit_off = False
        self.stop: dict | None = None    # stop_check at the standstill
        self.live_stop: dict | None = None
        self.detail = ""
        self.stop_penalty = 0.0

    def staging_pose(self) -> tuple[float, float, float]:
        return self.course.start_pose(self.path)

    def update(self, o: Obs) -> tuple[str, str]:
        """Feeds one frame; returns (phase, dnf reason or '')."""
        tm = self.timer
        if self.t_begin is None:
            self.t_begin = o.t
        tm.update(o)
        if tm.status == "dnf":
            return "dnf", tm.reason
        n = len(tm.crossings)
        if tm.status != "ok":
            return SKID_PHASES[min(n, 4)], ""
        if not self.course.inside_lanes(o.x, o.y, slack=self.course.vehicle.half_width_m):
            self.exit_off = True
        sc = self.course.stop_check(o.x, o.y, o.yaw, exit_off=self.exit_off)
        self.live_stop = sc
        if o.speed <= STANDSTILL_MPS:
            self.stop = sc
            return ("finished", "") if sc["in"] else stop_verdict(self, self._stop_reason(sc))
        if o.t - tm.crossings[4] > NO_STOP_S:
            return "dnf", "no_stop"
        return ("stopping" if sc["rear_past_finish_m"] > 0.0 else "exit"), ""

    @staticmethod
    def _stop_reason(sc: dict) -> str:
        if sc["nose_to_last_cone_m"] < 0.0:
            return "stop_past_last_cone"
        if sc["exit_off"]:
            return "exit_off_course"
        if sc["rear_past_finish_m"] < 0.0:
            return "stop_before_finish"
        return "stop_out_of_lane"

    def current_s(self, t: float, phase: str) -> float | None:
        cr = self.timer.crossings
        if phase == "entry":
            return t - self.t_begin
        if phase in LAP_NAMES and cr:
            return t - cr[-1]
        if phase in ("exit", "stopping"):
            return t - cr[4]
        return None

    def fields(self, phase: str) -> dict:
        tm, c = self.timer, self.course
        cr = tm.crossings
        timed = TIMED_LAPS[c.scoring]
        laps = [{"name": LAP_NAMES[i], "t_s": _r(cr[i + 1] - cr[i]), "timed": LAP_NAMES[i] in timed}
                for i in range(min(len(cr) - 1, 4))]
        cones = len(tm.hit)
        official = None
        if tm.status == "ok" and phase != "dnf":
            official = _r(tm.result()["record_s"] + self.stop_penalty, 4)
        stop = self.stop or self.live_stop
        return {"laps": laps, "timed_sum_s": _r(sum(l["t_s"] for l in laps if l["timed"])) if laps else None,
                "cones": cones, "cone_ids": list(tm.hit), "cones_hit_xy": _xy(c.geo.cones_xy, tm.hit),
                "penalty_s": _r(c.cone_penalty * cones, 3),
                "official_s": official, "record_rule": c.RECORD_RULE[c.scoring],
                "stop_penalty_s": self.stop_penalty,
                "stop": {"standstill": bool(self.stop is not None),
                         "nose_to_last_cone_m": stop["nose_to_last_cone_m"] if stop else None,
                         "in_lane": stop["in_lane"] if stop else None,
                         "in_area": stop["in"] if self.stop else None,
                         "rear_past_finish_m": stop["rear_past_finish_m"] if stop else None,
                         "area_m": [round(float(a), 2) for a in c.stop_area[:2]], "area_source": c.stop_area[2]}}


class AccelRun:
    """An acceleration run on AccelTimer: timed from the nose crossing the start line to the nose crossing the
    finish line (AccelCourse.length_m); braking after it until the standstill, the stop judged against the cones
    past the finish line."""
    event = "acceleration"

    def __init__(self, course: AccelCourse, rules: dict):
        self.course = course
        self.rules = rules
        self.path = course.path({})
        self.timer = AccelTimer(self.course)
        self.t_begin: float | None = None
        self.stop: dict | None = None
        self.live_stop: dict | None = None
        self.exit_off = False
        self.detail = ""
        self.stop_penalty = 0.0
        cones = np.asarray(course.cones_xy, float).reshape(-1, 2)
        al = (cones - course.start_line) @ course.dir if len(cones) else np.zeros(0)
        past = al[al > course.length_m + 0.5]
        self.zone_end = float(past.max()) if len(past) else None

    def staging_pose(self) -> tuple[float, float, float]:
        return self.course.start_pose(self.path)

    def stop_check(self, o: Obs) -> dict:
        """Nose to the last cone past the finish line along the axis (None: no such cones), footprint in the lane."""
        c, v = self.course, self.course.vehicle
        h = np.array([math.cos(o.yaw), math.sin(o.yaw)])
        n = np.array([-h[1], h[0]])
        p = np.array([o.x, o.y])
        corners = [p + bx * h + by * n for bx in (-v.rear_m, v.front_m) for by in (-v.half_width_m, v.half_width_m)]
        al = [float((q - c.start_line) @ c.dir) for q in corners]
        la = [float((q - c.start_line) @ c.normal) for q in corners]
        end = self.zone_end
        return {"nose_to_last_cone_m": None if end is None else round(end - max(al), 2),
                "in_lane": bool(max(abs(x) for x in la) <= c.half_width_m)}

    def update(self, o: Obs) -> tuple[str, str]:
        tm = self.timer
        if self.t_begin is None:
            self.t_begin = o.t
        tm.update(o)
        if tm.status == "dnf":
            return "dnf", tm.reason
        if tm.status != "ok":
            return "run", ""
        self.live_stop = sc = self.stop_check(o)
        if self.zone_end is not None and not sc["in_lane"]:
            self.exit_off = True
        if o.speed <= STANDSTILL_MPS:
            self.stop = sc
            if self.zone_end is None:
                return "finished", ""
            if sc["nose_to_last_cone_m"] < 0.0:
                return stop_verdict(self, "stop_past_last_cone")
            if self.exit_off:
                return stop_verdict(self, "exit_off_course")
            return "finished", ""
        if o.t - tm.t_finish > NO_STOP_S:
            return "dnf", "no_stop"
        return "braking", ""

    def current_s(self, t: float, phase: str) -> float | None:
        if phase == "run":
            return t - self.timer.t_start if self.timer.t_start is not None else 0.0
        if phase == "braking" and self.timer.t_finish is not None:
            return t - self.timer.t_finish
        return None

    def fields(self, phase: str) -> dict:
        tm = self.timer
        res = tm.result()
        laps = [{"name": "run", "t_s": res["lap_times"][0], "timed": True}] if res["lap_times"] else []
        cones = len(tm.hit)
        stop = self.stop or self.live_stop
        return {"laps": laps, "timed_sum_s": laps[0]["t_s"] if laps else None, "cones": cones,
                "cone_ids": list(tm.hit), "cones_hit_xy": _xy(self.course.cones_xy, tm.hit),
                "penalty_s": _r(self.course.CONE_PENALTY_S * cones, 3),
                "official_s": _r(res["cost"] + self.stop_penalty, 4) if tm.status == "ok" and phase != "dnf" else None,
                "record_rule": f"start -> finish line ({self.course.length_m:g} m, nose) "
                               f"+ {self.course.CONE_PENALTY_S:g} s/cone",
                "stop_penalty_s": self.stop_penalty,
                "splits": res["splits"], "v_finish_mps": res["v_finish"],
                "stop": {"standstill": bool(self.stop is not None),
                         "nose_to_last_cone_m": stop["nose_to_last_cone_m"] if stop else None,
                         "in_lane": stop["in_lane"] if stop else None, "in_area": None,
                         "zone_end_m": _r(self.zone_end, 2), "exit_off": self.exit_off}}


def stop_verdict(run, why: str) -> tuple[str, str]:
    """A failed stop: DNF stop_fail, or finished with stop_penalty_s in "penalty" mode; before the finish: DNF."""
    if why == "stop_before_finish":
        return "dnf", why
    run.detail = why
    if run.rules["stop_fail"] == "penalty":
        run.stop_penalty = float(run.rules["stop_penalty_s"])
        return "finished", ""
    return "dnf", "stop_fail"


# ----------------------------------------------------------------------------------------------- the judge
class EventJudge:
    """The judge without ROS: select(selection), set_cones(xy), set_vehicle(info), update(obs) per GT frame
    (returns True on a phase change), state() -> the laplab-event/1 dict. Finished / DNF runs go to `sink`
    (a callable taking the final state; the node writes them to data/events/<date>.jsonl)."""

    def __init__(self, vehicle: VehicleInfo | None = None, tracks_dir: Path = TRACKS_DIR, sink=None,
                 vehicle_source: str = "default"):
        self.vehicle = vehicle or VehicleInfo()
        self.vehicle_source = vehicle_source
        self.tracks_dir = Path(tracks_dir)
        self.sink = sink
        self.cones_xy: np.ndarray | None = None
        self.sel = {"event": "none", "track": "", "driver": "", "scoring": "", "rules": dict(RULES)}
        self.run = None
        self.course = None
        self.phase, self.reason = "idle", ""
        self.run_id = ""
        self.n_runs = 0
        self.last: Obs | None = None
        self.last_in_area = False
        self.frames = 0
        self.wall_start: float | None = None
        self.logged: list[dict] = []
        self.detail = ""
        self.estop: dict | None = None
        self.discarded = ""
        self._as_prev: int | None = None
        self._car_prev: bool | None = None
        self._ds_prev: tuple | None = None

    # ------------------------------------------------------------------ inputs
    def set_vehicle(self, vehicle: VehicleInfo, source: str) -> None:
        """A new footprint (the course's staging pose, stop line for the nose, cone footprint)."""
        self.vehicle, self.vehicle_source = vehicle, source
        self._rebuild()

    def set_cones(self, xy) -> None:
        """The game's cones (GT topic): the cone hits and the skidpad stop line come from them, not the file's."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        if self.cones_xy is not None and self.cones_xy.shape == xy.shape and np.allclose(self.cones_xy, xy):
            return
        self.cones_xy = xy
        self._rebuild()

    def _rebuild(self) -> None:
        """The course again for new inputs while no run is in progress (else from the next run on)."""
        if self.course is None or self.phase not in ("staging", "finished", "dnf"):
            return
        try:
            self.course = self._course(self.sel)
        except (OSError, ValueError, KeyError) as e:
            self._idle(self.sel, f"bad selection: {type(e).__name__}: {e}")
            return
        if self.phase == "staging":
            self.run = self._new_run()

    def select(self, sel: dict) -> bool:
        """Arms the judge for a selection; returns True if the state changed."""
        ev = EVENTS.get(str(sel.get("event", "none")).lower())
        new = {"event": ev or str(sel.get("event")), "track": str(sel.get("track") or ""),
               "driver": str(sel.get("driver") or ""), "scoring": str(sel.get("scoring") or "")}
        if new["event"] == "skidpad" and not new["scoring"]:
            new["scoring"] = "ksae"
        rules, bad = dict(RULES), ""
        try:
            rules["stop_fail"] = str(sel.get("stop_fail") or RULES["stop_fail"]).lower()
            for k in ("stop_penalty_s", "cone_penalty_s"):
                rules[k] = float(sel[k]) if sel.get(k) is not None else RULES[k]
                if not (math.isfinite(rules[k]) and rules[k] >= 0.0):
                    bad = f"{k} must be >= 0"
        except (TypeError, ValueError) as e:
            bad = f"bad rule value: {e}"
        if rules["stop_fail"] not in STOP_FAIL_MODES:
            bad = f"stop_fail must be one of {STOP_FAIL_MODES}"
        new["rules"] = rules
        if new == self.sel and (self.phase in RUNNING + ("staging",) or (ev == "none" and self.phase == "idle")):
            return False
        if ev == "none":
            dropped = self.run_id if self.phase in RUNNING else ""
            self._idle(new, "measure_off")
            self.discarded = dropped
            return True
        if self.phase in RUNNING:
            self._end("dnf", "reselected")
        if ev is None:
            self._idle(new, f"unknown event {sel.get('event')!r}")
            return True
        if bad:
            self._idle(new, f"bad selection: {bad}")
            return True
        return self._arm(new)

    def _idle(self, sel: dict, reason: str) -> None:
        self.sel, self.run, self.course = sel, None, None
        self.phase, self.reason, self.run_id = "idle", reason, ""
        self.detail, self.estop, self.discarded = "", None, ""

    def _arm(self, sel: dict) -> bool:
        try:
            self.course = self._course(sel)
        except (OSError, ValueError, KeyError) as e:
            self._idle(sel, f"bad selection: {type(e).__name__}: {e}")
            return True
        self.sel = sel
        self._staging()
        return True

    def _course(self, sel: dict):
        """The course from the track file (markers, lanes, timing lines); with the game's cones (GT topic) those
        replace the file's: the cone hits and the skidpad stop line (the end of the exit lane's cone rows)."""
        tid, v, gt = sel["track"], self.vehicle, self.cones_xy
        gt = gt if gt is not None and len(gt) else None
        if sel["event"] == "skidpad":
            geo = (SkidpadGeometry.standard() if tid in ("", "skidpad_std")
                   else SkidpadGeometry.load(tid, self.tracks_dir))
            if gt is not None:
                geo = dataclasses.replace(geo, cones_xy=gt, cone_sides=[""] * len(gt))
            return SkidpadCourse(geo, v, scoring=sel["scoring"])
        course = (AccelCourse.standard(v) if tid in ("", "accel_std")
                  else AccelCourse.load(tid, v, tracks_dir=self.tracks_dir))
        course.CONE_PENALTY_S = float(sel["rules"]["cone_penalty_s"])
        if gt is not None:      # the GT topic has every cone of the map: those along this lane
            rel = gt - course.start_line
            al, la = rel @ course.dir, rel @ course.normal
            course.cones_xy = gt[(al > -10.0) & (al < course.length_m + course.run_out_m)
                                 & (np.abs(la) < course.half_width_m + 1.0)]
        return course

    def _new_run(self):
        if self.sel["event"] == "skidpad":
            return SkidpadRun(self.course, self.sel["rules"])
        return AccelRun(self.course, self.sel["rules"])

    def _staging(self) -> None:
        self.n_runs += 1
        self.run_id = f"{dt.datetime.now():%Y%m%d-%H%M%S}-{self.sel['event'][:5]}-{self.n_runs}"
        self.run = self._new_run()
        self.phase, self.reason = "staging", ""
        self.detail, self.estop, self.discarded = "", None, ""
        self.frames = 0
        self.wall_start = None

    def in_start_area(self, o: Obs) -> bool:
        if self.run is None:
            return False
        x, y, yaw = self.run.staging_pose()
        return (math.hypot(o.x - x, o.y - y) <= START_AREA_M
                and abs(wrap_pi(o.yaw - yaw)) <= math.radians(START_HEADING_DEG))

    def _teleported(self, o: Obs) -> bool:
        p = self.last
        if p is None:
            return False
        dt_ = o.t - p.t
        if dt_ < 0.0:
            return True                     # the clock went back: a new session
        jump = math.hypot(o.x - p.x, o.y - p.y)
        return jump > TELEPORT_M + 1.5 * max(o.speed, p.speed) * dt_

    def update(self, o: Obs) -> bool:
        before = (self.phase, self.run_id)
        if self.run is not None:
            self._step(o)
        self.last = o
        return (self.phase, self.run_id) != before

    def _step(self, o: Obs) -> None:
        in_area = self.in_start_area(o)
        if self._teleported(o):
            if self.phase in RUNNING:
                self._end("dnf", "teleport")
            if self.phase != "staging":
                self._staging()
            self.last_in_area = in_area
            return
        if self.phase in ("finished", "dnf"):
            if in_area and o.speed <= MOVE_MPS:     # driven (or put) back to the start and standing: the next run
                self._staging()
        elif self.phase == "staging":
            if in_area and self.last_in_area and o.speed > MOVE_MPS and self.last is not None:
                self.wall_start = time.time()
                self._feed(self.last)       # the standing frame: the timers interpolate their lines from it
                if self.phase == "staging":
                    self._feed(o)
        elif self.phase in RUNNING:
            if in_area and self.phase not in ("entry", "run"):
                self._end("dnf", "reset")   # back at the start mid-run
                self._staging()
            else:
                self._feed(o)
        self.last_in_area = in_area

    def _feed(self, o: Obs) -> None:
        self.frames += 1
        phase, why = self.run.update(o)
        if phase in ("finished", "dnf"):
            self.detail = self.run.detail
            self._end(phase, why, o)
        else:
            self.phase = phase

    def _end(self, phase: str, reason: str, o: Obs | None = None) -> None:
        self.phase, self.reason = phase, reason
        st = self.state(o or self.last)
        self.logged.append(st)
        if self.sink is not None:
            self.sink(st)

    # ------------------------------------------------------------------ safety signals
    def _emergency(self, cause: str, source: str, detail: str = "") -> bool:
        """A run in progress ends DNF "emergency" at once."""
        if self.phase not in RUNNING:
            return False
        o = self.last
        self.estop = {"cause": cause, "source": source, "detail": detail, "stamp": _r(o.t if o else None, 4),
                      "wall": round(time.time(), 3), "phase": self.phase}
        self.detail = cause
        self._end("dnf", "emergency")
        return True

    def on_as_state(self, state: int, reason: str = "") -> bool:
        """/ac/as/state: the change to EMERGENCY."""
        prev, self._as_prev = self._as_prev, int(state)
        if int(state) == AS_EMERGENCY and prev is not None and prev != AS_EMERGENCY:
            return self._emergency("as_emergency", "/ac/as/state", reason)
        return False

    def on_as_car(self, emergency_stop: bool) -> bool:
        """/ac/as/car: emergency_stop rising."""
        prev, self._car_prev = self._car_prev, bool(emergency_stop)
        if emergency_stop and prev is False:
            return self._emergency("res", "/ac/as/car", "emergency_stop")
        return False

    def on_drive_state(self, armed: bool, owner: str, disarm_reason: int) -> bool:
        """/ac/drive/state: a disarm in DISARM_ESTOP, or the drive taken by ESTOP_OWNER."""
        prev, self._ds_prev = self._ds_prev, (bool(armed), str(owner))
        if prev is None:
            return False
        if prev[0] and not armed and int(disarm_reason) in DISARM_ESTOP:
            return self._emergency(DISARM_ESTOP[int(disarm_reason)], "/ac/drive/state",
                                   f"disarm_reason {int(disarm_reason)}, owner {prev[1]}")
        if armed and owner == ESTOP_OWNER and (not prev[0] or prev[1] != ESTOP_OWNER):
            return self._emergency("launcher_estop", "/ac/drive/state", f"owner {ESTOP_OWNER}")
        return False

    # ------------------------------------------------------------------ output
    def state(self, o: Obs | None = None) -> dict:
        o = o or self.last
        t = o.t if o is not None else None
        out = {"schema": SCHEMA, "stamp": _r(t, 4), "wall": round(time.time(), 3), "event": self.sel["event"],
               "track": self.sel["track"], "scoring": self.sel["scoring"] if self.sel["event"] == "skidpad"
               else ("accel" if self.sel["event"] == "acceleration" else ""),
               "driver": self.sel["driver"], "run_id": self.run_id, "phase": self.phase,
               "laps": [], "current_s": None, "timed_sum_s": None, "cones": 0, "cone_ids": [], "penalty_s": 0.0,
               "official_s": None, "stop": {"standstill": False, "nose_to_last_cone_m": None, "in_lane": None},
               "dnf": self.phase == "dnf", "reason": self.reason, "reason_detail": self.detail,
               "estop": self.estop, "rules": dict(self.sel["rules"]),
               "v_mps": _r(o.speed, 2) if o is not None else None,
               "vehicle": {"front_m": self.vehicle.front_m, "rear_m": self.vehicle.rear_m,
                           "half_width_m": self.vehicle.half_width_m, "source": self.vehicle_source},
               "cones_source": "gt" if self.cones_xy is not None and len(self.cones_xy) else "track"}
        if self.discarded:
            out["discarded_run_id"] = self.discarded
        if self.run is not None and self.phase != "staging":
            out.update(self.run.fields(self.phase))
            if t is not None and self.run.t_begin is not None:
                cs = self.run.current_s(t, self.phase)
                out["current_s"] = _r(cs, 3)
            out["frames"] = self.frames
        elif self.run is not None:
            out["record_rule"] = (self.course.RECORD_RULE[self.course.scoring] if self.sel["event"] == "skidpad"
                                  else None)
            out["at_start"] = self.last_in_area
        return out


# ----------------------------------------------------------------------------------------------- ROS node
def jsonl_sink(log_dir: Path):
    def write(st: dict) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        f = log_dir / f"{dt.datetime.now():%Y-%m-%d}.jsonl"
        with f.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(st, separators=(",", ":")) + "\n")
    return write


def obs_from_odom(m) -> Obs:
    q = m.pose.pose.orientation
    tw = m.twist.twist
    return Obs(t=m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, x=m.pose.pose.position.x,
               y=m.pose.pose.position.y,
               yaw=math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)),
               vx=tw.linear.x, vy=tw.linear.y, yaw_rate=tw.angular.z)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", default="none", help="initial selection: skidpad, acceleration or none")
    ap.add_argument("--track", default="", help="tracks/<id>.json (skidpad_std / accel_std: the rule layouts)")
    ap.add_argument("--driver", default="", help="stack or manual (reported only)")
    ap.add_argument("--scoring", default="", help="skidpad: ksae (default), fs or laps4")
    ap.add_argument("--stop-fail", default=RULES["stop_fail"], choices=STOP_FAIL_MODES,
                    help="a failed stop (past the last exit-lane cone / out of the lane after the finish): DNF "
                         "(default) or a time penalty")
    ap.add_argument("--stop-penalty-s", type=float, default=RULES["stop_penalty_s"], help="stop_fail penalty, s")
    ap.add_argument("--cone-penalty-s", type=float, default=RULES["cone_penalty_s"],
                    help="Acceleration: s per cone")
    ap.add_argument("--vehicle", default="", help="vehicle spec / sensor fragment for the footprint (default: "
                                                  "/ac/sensors/config's vehicle block)")
    ap.add_argument("--odom", default=GT_ODOM)
    ap.add_argument("--tracks-dir", default=str(TRACKS_DIR))
    ap.add_argument("--log-dir", default=str(LOG_DIR))
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--domain", type=int, default=None, help="ROS domain (default: ROS_DOMAIN_ID)")
    ap.add_argument("--runs", type=int, default=0, help="exit 2 s after this many logged runs (0: never)")
    ap.add_argument("--seconds", type=float, default=0.0, help="exit after this long (0: never)")
    a = ap.parse_args(argv)

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String

    vehicle, vsrc = VehicleInfo(), "default"
    if a.vehicle:
        from vehicle_spec import vehicle_info_file
        vehicle, vsrc = vehicle_info_file(a.vehicle), f"file:{Path(a.vehicle).name}"
    judge = EventJudge(vehicle, Path(a.tracks_dir), jsonl_sink(Path(a.log_dir)), vsrc)

    rclpy.init(domain_id=a.domain) if a.domain is not None else rclpy.init()
    node = rclpy.create_node("event_judge")
    print(f"event_judge: domain {node.context.get_domain_id()}, odom {a.odom}, log {a.log_dir}", flush=True)
    rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(String, STATE_TOPIC, latched)

    def publish() -> None:
        pub.publish(String(data=json.dumps(judge.state(), separators=(",", ":"))))

    def on_select(m) -> None:
        try:
            sel = json.loads(m.data)
        except ValueError:
            node.get_logger().warning(f"bad selection JSON: {m.data[:200]}")
            return
        if isinstance(sel, dict) and judge.select(sel):
            print(f"event_judge: selected {judge.sel} -> {judge.phase} {judge.reason}"
                  + (f" (dropped run {judge.discarded}, not logged)" if judge.discarded else ""), flush=True)
            publish()

    def on_odom(m) -> None:
        if judge.update(obs_from_odom(m)):
            publish()

    def on_cones(m) -> None:
        judge.set_cones([(c.position.x, c.position.y) for c in m.cones])

    def on_as_state(m) -> None:
        if judge.on_as_state(m.state, m.reason):
            publish()

    def on_as_car(m) -> None:
        if judge.on_as_car(m.emergency_stop):
            publish()

    def on_drive_state(m) -> None:
        if judge.on_drive_state(m.armed, m.owner, m.disarm_reason):
            publish()

    def on_config(m) -> None:
        if a.vehicle:
            return
        try:
            from vehicle_spec import vehicle_from_config
            judge.set_vehicle(vehicle_from_config(json.loads(m.data).get("vehicle", {})), "sensors_config")
        except (ValueError, TypeError, AttributeError):
            pass

    node.create_subscription(String, SELECT_TOPIC, on_select, QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(String, SELECT_TOPIC, on_select, latched)   # a latched selection made before we started
    node.create_subscription(Odometry, a.odom, on_odom, rel)
    try:
        from ac_msgs.msg import AsCarSignals, AsState, ConeArray, DriveState
        node.create_subscription(ConeArray, GT_CONES, on_cones, latched)
        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(AsState, "/ac/as/state", on_as_state,
                                 QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        node.create_subscription(AsCarSignals, "/ac/as/car", on_as_car, be)
        node.create_subscription(DriveState, "/ac/drive/state", on_drive_state, be)
    except ImportError:
        print("event_judge: no ac_msgs: no GT cones, no emergency-stop inputs", flush=True)
    node.create_subscription(String, "/ac/sensors/config", on_config, latched)
    node.create_timer(1.0 / a.hz, publish)
    if a.event != "none":
        judge.select({"event": a.event, "track": a.track, "driver": a.driver, "scoring": a.scoring,
                      "stop_fail": a.stop_fail, "stop_penalty_s": a.stop_penalty_s, "cone_penalty_s": a.cone_penalty_s})
        print(f"event_judge: selected {judge.sel} -> {judge.phase} {judge.reason}", flush=True)
    publish()
    t_end = time.monotonic() + a.seconds if a.seconds > 0 else None
    seen = 0
    t_runs = None
    try:
        bad_takes = 0
        while rclpy.ok():
            try:
                rclpy.spin_once(node, timeout_sec=0.05)
            except (TypeError, RuntimeError) as e:
                # EXT(rclpy): take_message raises "Unable to convert call argument" when a message does not
                # deserialize into our type (a publisher built against another ac_msgs); drop it, keep judging
                bad_takes += 1
                if bad_takes <= 5 or bad_takes % 1000 == 0:
                    print(f"event_judge: dropped a message ({bad_takes}): {type(e).__name__}: {e}", flush=True)
                continue
            if len(judge.logged) > seen:
                for st in judge.logged[seen:]:
                    print("event_judge: run " + json.dumps({k: st.get(k) for k in (
                        "run_id", "phase", "reason", "reason_detail", "estop", "laps", "cones", "penalty_s",
                        "stop_penalty_s", "official_s", "stop")}), flush=True)
                seen = len(judge.logged)
            if a.runs and seen >= a.runs:
                if t_runs is None:
                    t_runs = time.monotonic()
                elif time.monotonic() - t_runs > 2.0:      # the state after the last run goes out too
                    break
            if t_end is not None and time.monotonic() > t_end:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():               # EXT(rclpy): its SIGINT handler has already shut the context down
            publish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
