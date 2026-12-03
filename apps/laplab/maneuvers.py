"""System-identification maneuvers in an open area, on any episode environment (game, DynEnv, kinematic).

  # in the game (relay running, Practice on a map with an open area, e.g. ACL Proving Ground `all` / `open`)
  pixi run python apps/laplab/maneuvers.py --session sysid_open1
  pixi run python apps/laplab/maneuvers.py --session sysid_open1 --only circle,launch --repeats 2
  # offline check of the plan (no game)
  pixi run python apps/laplab/maneuvers.py --env dyn --dyn-model bridge/recordings/models/<car>.json --session t

Each run: teleport to the maneuver's start pose inside the open area, standing start, the maneuver, brake to a
standstill, release. The data itself is what the relay publishes (recorded by the bag recorder); this tool writes
bridge/recordings/sysid/<session>/runs.jsonl with one line per run: kind, parameters, status, sim-time window,
DriveControl epoch (to find the run in the bag) and a summary (speeds, accelerations, slip angles), plus a
10 Hz trajectory in traj/<run>.json. Rerunning with the same --session skips the runs already done.

Maneuvers (`PLAN` lists the default set):
- circle:       constant radius R, speed ramped from v0 at `rate` m/s^2 until the car cannot hold the radius
                (runs wide by > `wide_m` or body slip > `beta_lim_deg`), then held just below that speed for
                `hold_s`. Steady-state cornering map up to the limit.
- circle_pedal: steady on a circle at v, then the steering is frozen and a pedal step applied (throttle level,
                lift-off, or brake level) for `dur_s`: combined slip, rear slip angles past the linear range.
- step_steer:   straight at v, throttle frozen, steering step of `amp` (normalized) held for `hold_s`.
- ramp_steer:   straight at v (speed held by the PI), steering ramped at `rate` per second up to `max`.
- launch:       standing start with a fixed throttle (no traction control) to `v_end` or `dist_m`.
- throttle_off: straight at v, then throttle and brake 0 for `off_s` (coast / regen at low speed).
- brake:        straight at v, then a fixed brake level to a standstill.
- coast:        straight at v, then pedals 0 until `v_end` (or the area ends: status truncated).
The runner brakes to a stop early when the car would otherwise leave the area (status truncated) or spins
(body slip > 35 deg: aborted). A human takeover stops everything (exit code 2).
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from driver import Command, Obs, VehicleInfo  # noqa: E402
from envs import Interrupted  # noqa: E402
from track import REPO, TRACKS_DIR, wrap_pi  # noqa: E402

EXIT_HUMAN = 2
EXIT_NOT_READY = 3


# ============================================================================ geometry
@dataclass
class Area:
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def centre(self) -> tuple[float, float]:
        return 0.5 * (self.x_min + self.x_max), 0.5 * (self.y_min + self.y_max)

    def inside(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (self.x_min + margin <= x <= self.x_max - margin) and (self.y_min + margin <= y <= self.y_max - margin)

    def room_ahead(self, x: float, y: float, yaw: float) -> float:
        """Distance along the heading to the area's edge (inf when parallel)."""
        c, s = math.cos(yaw), math.sin(yaw)
        d = math.inf
        if c > 1e-6:
            d = min(d, (self.x_max - x) / c)
        elif c < -1e-6:
            d = min(d, (self.x_min - x) / c)
        if s > 1e-6:
            d = min(d, (self.y_max - y) / s)
        elif s < -1e-6:
            d = min(d, (self.y_min - y) / s)
        return d

    @staticmethod
    def from_track(track_id: str, tracks_dir: Path = TRACKS_DIR) -> "Area":
        """events.open_area of a track JSON (ACL Proving Ground), else its pad."""
        j = json.loads((Path(tracks_dir) / f"{track_id}.json").read_text(encoding="utf-8"))
        a = (j.get("events") or {}).get("open_area") or j.get("pad")
        if not isinstance(a, dict):
            raise ValueError(f"{track_id}: no events.open_area or pad in the track JSON")
        return Area(float(a["x_min"]), float(a["x_max"]), float(a["y_min"]), float(a["y_max"]))


@dataclass
class LineRef:
    x0: float
    y0: float
    heading: float

    def errors(self, o: Obs) -> tuple[float, float, float]:
        """(lateral error + left, heading error, path curvature)."""
        c, s = math.cos(self.heading), math.sin(self.heading)
        e_y = -(o.x - self.x0) * s + (o.y - self.y0) * c
        return e_y, wrap_pi(o.yaw - self.heading), 0.0


@dataclass
class CircleRef:
    cx: float
    cy: float
    radius: float
    direction: int  # +1 counter-clockwise (left turn), -1 clockwise

    def errors(self, o: Obs) -> tuple[float, float, float]:
        rho = math.hypot(o.x - self.cx, o.y - self.cy)
        ang = math.atan2(o.y - self.cy, o.x - self.cx)
        heading = ang + self.direction * 0.5 * math.pi
        e_y = self.direction * (self.radius - rho)       # + left of the path
        return e_y, wrap_pi(o.yaw - heading), self.direction / self.radius

    def start_pose(self) -> tuple[float, float, float]:
        """The point of the circle with the smallest y, heading along the circle."""
        return self.cx, self.cy - self.radius, 0.0 if self.direction > 0 else math.pi

    def wide(self, o: Obs) -> float:
        """How far the car is outside the circle (m, + = wide)."""
        return math.hypot(o.x - self.cx, o.y - self.cy) - self.radius


# ============================================================================ low-level control
@dataclass
class Gains:
    lam: float = 7.0          # lateral error decays over about this distance (m)
    zeta: float = 0.8
    k_us: float = 0.003       # understeer feedforward (rad per m/s^2 of asked lateral acceleration)
    kp: float = 0.5           # speed PI
    ki: float = 0.06
    pedal_rate: float = 3.0   # pedal slew (1/s) in the closed-loop phases


class Control:
    """Path-following steering (curvature level, as trim.py) and a speed PI with pedal slew."""

    def __init__(self, vehicle: VehicleInfo, gains: Gains | None = None):
        self.veh = vehicle
        self.g = gains or Gains()
        self.integ = 0.0
        self.thr = 0.0
        self.brk = 0.0
        self.last_t: float | None = None
        self.dt = 0.0

    def tick(self, o: Obs) -> None:
        self.dt = 0.0 if self.last_t is None else min(max(o.t - self.last_t, 0.0), 0.1)
        self.last_t = o.t

    def steer(self, o: Obs, ref) -> float:
        e_y, e_psi, kappa = ref.errors(o)
        g, v = self.g, max(o.vx, 0.0)
        kd = kappa - e_y / (g.lam * g.lam) - 2.0 * g.zeta * e_psi / g.lam
        delta = math.atan(self.veh.wheelbase_m * kd) + g.k_us * v * v * kd
        return max(-1.0, min(1.0, delta / self.veh.max_wheel_steer_rad))

    def speed(self, o: Obs, v_t: float) -> tuple[float, float]:
        err = v_t - max(o.vx, 0.0)
        if 0.0 < self.dt < 0.2:
            self.integ = min(max(self.integ + err * self.dt, -5.0), 8.0)
        u = self.g.kp * err + self.g.ki * self.integ
        thr_t, brk_t = (min(u, 1.0), 0.0) if u >= 0.0 else (0.0, min(-u, 1.0))
        return self.pedals(thr_t, brk_t)

    def pedals(self, thr_t: float, brk_t: float, slew: bool = True) -> tuple[float, float]:
        if slew:
            step = self.g.pedal_rate * self.dt if self.dt > 0.0 else 1.0
            self.thr += max(-step, min(step, thr_t - self.thr))
            self.brk += max(-step, min(step, brk_t - self.brk))
        else:
            self.thr, self.brk = thr_t, brk_t
        return self.thr, self.brk


def body_slip_deg(o: Obs) -> float:
    return math.degrees(math.atan2(o.vy, max(abs(o.vx), 0.5)))


# ============================================================================ maneuvers
@dataclass
class Maneuver:
    """Base: a phase machine. act() returns (command, done)."""
    kind: str = ""
    params: dict = field(default_factory=dict)

    def name(self) -> str:
        return self.kind + "".join(f"_{k}{v:g}" if isinstance(v, (int, float)) else f"_{k}{v}"
                                   for k, v in sorted(self.params.items()))

    def setup(self, area: Area, vehicle: VehicleInfo, gains: Gains | None = None) -> tuple[float, float, float]:
        self.area, self.ctl = area, Control(vehicle, gains)
        self.phase = "approach"
        self.t_phase = None
        self.mark: dict = {}
        return self.start_pose()

    # --- helpers
    def enter(self, phase: str, o: Obs) -> None:
        self.phase, self.t_phase = phase, o.t
        self.mark.setdefault(phase, round(o.t, 3))

    def in_phase(self, o: Obs) -> float:
        if self.t_phase is None:
            self.t_phase = o.t
        return o.t - self.t_phase

    def straight_start(self) -> tuple[float, float, float]:
        cx, _ = self.area.centre
        x = cx + float(self.params.get("lane", 0.0))
        return x, self.area.y_min + 12.0, 0.5 * math.pi

    def gear(self, o: Obs) -> int:
        return 1 if o.gear <= 0 else -2

    def start_pose(self) -> tuple[float, float, float]:
        raise NotImplementedError

    def act(self, o: Obs) -> tuple[Command, bool]:
        raise NotImplementedError


class StraightManeuver(Maneuver):
    """Approach phase shared by the straight-line maneuvers: hold the line at speed v until steady."""
    STEADY_S = 1.0
    APPROACH_MAX_S = 20.0

    def start_pose(self):
        x, y, yaw = self.straight_start()
        self.ref = LineRef(x, y, yaw)
        return x, y, yaw

    def approach(self, o: Obs, v: float) -> tuple[Command, bool]:
        """Returns (command, steady)."""
        t = self.in_phase(o)
        thr, brk = self.ctl.speed(o, v)
        if abs(o.vx - v) < max(0.25, 0.03 * v):
            self.steady_since = getattr(self, "steady_since", None) or o.t
        else:
            self.steady_since = None
        steady = (self.steady_since is not None and o.t - self.steady_since >= self.STEADY_S) or \
            t > self.APPROACH_MAX_S
        return Command(steer=self.ctl.steer(o, self.ref), throttle=thr, brake=brk, gear=self.gear(o)), steady


class StepSteer(StraightManeuver):
    """params: v, amp (normalized steer, + left), hold_s."""

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            cmd, steady = self.approach(o, p["v"])
            if not steady:
                return cmd, False
            self.thr0, self.steer0 = self.ctl.thr, cmd.steer
            self.enter("step", o)
        t = self.in_phase(o)
        if t >= p.get("hold_s", 2.5):
            return Command(), True
        steer = self.steer0 + p["amp"] * min(1.0, t / 0.05)
        return Command(steer=steer, throttle=self.thr0, brake=0.0, gear=self.gear(o)), False


class RampSteer(StraightManeuver):
    """params: v, dir (+1 left, -1 right), rate (normalized steer per s), max."""

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            cmd, steady = self.approach(o, p["v"])
            if not steady:
                return cmd, False
            self.steer0 = cmd.steer
            self.enter("ramp", o)
        t = self.in_phase(o)
        steer = self.steer0 + p["dir"] * p.get("rate", 0.05) * t
        if abs(steer) >= p.get("max", 0.7) or abs(body_slip_deg(o)) > p.get("beta_lim_deg", 15.0):
            return Command(), True
        thr, brk = self.ctl.speed(o, p["v"])
        return Command(steer=steer, throttle=thr, brake=brk, gear=self.gear(o)), False


class Launch(StraightManeuver):
    """params: thr (fixed throttle), v_end, dist_m."""

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            self.x0, self.y0 = o.x, o.y
            self.enter("launch", o)
        if o.vx >= p.get("v_end", 25.0) or math.hypot(o.x - self.x0, o.y - self.y0) >= p.get("dist_m", 130.0):
            return Command(), True
        return Command(steer=self.ctl.steer(o, self.ref), throttle=p["thr"], brake=0.0, gear=self.gear(o)), False


class PedalStep(StraightManeuver):
    """throttle_off / brake / coast: approach at v, then fixed pedals. params: v, brake (0 = pedals off),
    off_s (max time in the step), v_end (end speed)."""

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            cmd, steady = self.approach(o, p["v"])
            if not steady:
                return cmd, False
            self.enter("step", o)
        t = self.in_phase(o)
        if t >= p.get("off_s", 60.0) or o.vx <= p.get("v_end", 0.3):
            return Command(), True
        return Command(steer=self.ctl.steer(o, self.ref), throttle=0.0, brake=p.get("brake", 0.0),
                       gear=self.gear(o)), False


class Circle(Maneuver):
    """params: r, dir, v0, rate, v_end, wide_m, beta_lim_deg, stall_mps, hold_s. The limit is reached when
    the car runs wide, slides, or stops following the speed ramp."""

    def start_pose(self):
        cx, cy = self.area.centre
        self.ref = CircleRef(cx, cy, self.params["r"], int(self.params["dir"]))
        return self.ref.start_pose()

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        t = self.in_phase(o)
        if self.phase == "approach":            # get up to v0 and settle on the circle
            self.v_t = p["v0"]
            if t > p.get("settle_s", 6.0):
                self.enter("ramp", o)
                self.wide_since = None
        elif self.phase == "ramp":
            self.v_t += p.get("rate", 0.2) * self.ctl.dt
            limit = (self.ref.wide(o) > p.get("wide_m", 1.0) or abs(body_slip_deg(o)) > p.get("beta_lim_deg", 12.0)
                     or self.v_t - o.vx > p.get("stall_mps", 1.5))   # cannot speed up any more
            self.wide_since = (self.wide_since or o.t) if limit else None
            if self.wide_since is not None and o.t - self.wide_since > 0.3:
                self.mark["v_limit"] = round(o.vx, 3)
                self.v_t = max(o.vx - p.get("back_off", 0.6), 0.6 * o.vx)
                self.enter("hold", o)
            elif self.v_t >= p.get("v_end", 30.0):
                self.mark["v_limit"] = None
                return Command(), True
        elif self.phase == "hold":
            if t >= p.get("hold_s", 4.0):
                return Command(), True
        thr, brk = self.ctl.speed(o, self.v_t)
        return Command(steer=self.ctl.steer(o, self.ref), throttle=thr, brake=brk, gear=self.gear(o)), False


class CirclePedal(Circle):
    """params: r, dir, v, pedal ('thr' | 'lift' | 'brk'), level, dur_s."""

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        t = self.in_phase(o)
        if self.phase == "approach":
            thr, brk = self.ctl.speed(o, p["v"])
            steer = self.ctl.steer(o, self.ref)
            if t > p.get("settle_s", 8.0) and abs(o.vx - p["v"]) < 0.4:
                self.steer0, self.thr0 = steer, self.ctl.thr
                self.enter("step", o)
            else:
                return Command(steer=steer, throttle=thr, brake=brk, gear=self.gear(o)), False
        t = self.in_phase(o)
        if t >= p.get("dur_s", 1.5) or abs(body_slip_deg(o)) > 30.0:
            return Command(), True
        pedal, lvl = p["pedal"], float(p.get("level", 1.0))
        thr, brk = (lvl, 0.0) if pedal == "thr" else (0.0, lvl) if pedal == "brk" else (0.0, 0.0)
        return Command(steer=self.steer0, throttle=thr, brake=brk, gear=self.gear(o)), False


KINDS = {"circle": Circle, "circle_pedal": CirclePedal, "step_steer": StepSteer, "ramp_steer": RampSteer,
         "launch": Launch, "throttle_off": PedalStep, "brake": PedalStep, "coast": PedalStep}


def make(kind: str, **params) -> Maneuver:
    m = KINDS[kind]()
    m.kind, m.params = kind, params
    return m


def v_limit_guess(r: float, a_lat: float = 13.5) -> float:
    return math.sqrt(a_lat * r)


def default_plan() -> list[Maneuver]:
    """The default identification set: about 110 runs, 40-45 min per pass in the game. Both directions, several
    speeds and radii, up to and past the grip limit, and pedal steps while cornering (combined slip)."""
    out: list[Maneuver] = []
    steer_max = math.radians(22.34)
    for r in (8.0, 12.0, 20.0, 35.0):
        for d in (1, -1):
            out.append(make("circle", r=r, dir=d, v0=round(0.55 * v_limit_guess(r), 1), rate=0.2, v_end=30.0))
    for r in (10.0, 20.0):
        for d in (1, -1):
            for frac in (0.75, 0.92):
                v = round(frac * v_limit_guess(r), 1)
                for pedal, lvl, dur in (("thr", 0.5, 1.5), ("thr", 1.0, 1.5), ("lift", 0.0, 1.5), ("brk", 0.3, 1.0),
                                        ("brk", 0.6, 1.0)):
                    out.append(make("circle_pedal", r=r, dir=d, v=v, pedal=pedal, level=lvl, dur_s=dur))
    for v in (6.0, 10.0, 14.0, 18.0):
        for ay in (6.0, 10.0, 15.0):   # kinematic steady-state lateral acceleration of the step (+ understeer)
            amp = round((1.55 * ay / (v * v) + 0.003 * ay) / steer_max, 3)
            for sgn in (1, -1):
                m = make("step_steer", v=v, amp=sgn * min(amp, 0.9), hold_s=2.5)
                if all(x.name() != m.name() for x in out):    # low speed: large steps clip to the same amplitude
                    out.append(m)
    for v in (6.0, 10.0, 14.0, 18.0):
        for d in (1, -1):
            out.append(make("ramp_steer", v=v, dir=d, rate=0.05 if v < 12 else 0.03, max=0.8))
    for thr in (0.3, 0.5, 0.7, 0.85, 1.0):
        out.append(make("launch", thr=thr, v_end=25.0, dist_m=130.0))
    for v in (2.0, 3.0, 5.0, 8.0, 12.0):
        out.append(make("throttle_off", v=v, brake=0.0, off_s=5.0, v_end=0.3))
    for v in (8.0, 14.0, 20.0):
        for b in (0.15, 0.3, 0.5, 0.7, 1.0):
            out.append(make("brake", v=v, brake=b, v_end=0.3))
    for v in (15.0, 22.0):
        out.append(make("coast", v=v, brake=0.0, off_s=60.0, v_end=1.5))
    return out


# ============================================================================ runner
@dataclass
class RunConfig:
    margin_m: float = 8.0          # keep this far inside the area
    brake_decel: float = 7.0       # assumed braking for the room-ahead check (m/s^2)
    spin_deg: float = 35.0         # body slip that aborts the run
    max_s: float = 150.0           # per run
    stop_brake: float = 0.6
    traj_hz: float = 10.0


def run_maneuver(env, man: Maneuver, area: Area, vehicle: VehicleInfo, cfg: RunConfig | None = None,
                 gains: Gains | None = None) -> dict:
    """One run. Returns a JSON-able record; raises Interrupted for a human takeover / failed reset."""
    cfg = cfg or RunConfig()
    wall0 = time.time()
    pose = man.setup(area, vehicle, gains)
    obs = env.reset(*pose)
    t0 = obs.t
    status, reason = "ok", "done"
    traj, next_s = [], -1.0
    st = {"v_max": 0.0, "ax_min": 0.0, "ay_max": 0.0, "beta_max": 0.0, "sa_f_max": 0.0, "sa_r_max": 0.0,
          "sr_max": 0.0}
    last_v, last_t = obs.vx, obs.t
    cmd = Command()
    while True:
        if cfg.traj_hz > 0 and obs.t >= next_s:
            next_s = obs.t + 1.0 / cfg.traj_hz
            traj.append([round(obs.t - t0, 3), round(obs.x, 2), round(obs.y, 2), round(obs.yaw, 4), round(obs.vx, 3),
                         round(obs.vy, 3), round(obs.yaw_rate, 4), round(cmd.steer, 3), round(cmd.throttle, 3),
                         round(cmd.brake, 3), man.phase])
        dt = obs.t - last_t
        if dt > 1e-4:
            st["ax_min"] = min(st["ax_min"], (obs.vx - last_v) / dt) if obs.t - t0 > 0.5 else st["ax_min"]
        last_v, last_t = obs.vx, obs.t
        st["v_max"] = max(st["v_max"], obs.vx)
        st["ay_max"] = max(st["ay_max"], abs(obs.vx * obs.yaw_rate))
        st["beta_max"] = max(st["beta_max"], abs(body_slip_deg(obs)) if obs.vx > 3.0 else 0.0)
        if obs.slip_angle_deg:
            a = obs.slip_angle_deg
            st["sa_f_max"] = max(st["sa_f_max"], abs(a[0]), abs(a[1]))
            st["sa_r_max"] = max(st["sa_r_max"], abs(a[2]), abs(a[3]))
        if obs.slip_ratio:
            st["sr_max"] = max(st["sr_max"], *(abs(k) for k in obs.slip_ratio))
        # guards
        if obs.vx > 3.0 and abs(body_slip_deg(obs)) > cfg.spin_deg:
            status, reason = "aborted", "spin"
            break
        if not area.inside(obs.x, obs.y, 0.5 * cfg.margin_m):
            status, reason = "aborted", "left_area"
            break
        room = area.room_ahead(obs.x, obs.y, obs.yaw) - cfg.margin_m
        if obs.vx > 2.0 and room < obs.vx ** 2 / (2.0 * cfg.brake_decel) + 0.5 * obs.vx:
            status, reason = "truncated", "area_edge"
            break
        if obs.t - t0 > cfg.max_s:
            status, reason = "truncated", "timeout"
            break
        cmd, done = man.act(obs)
        if done:
            break
        obs = env.step(cmd)
    t_end = obs.t
    # stop: brake straight ahead (a run that ended on a guard brakes harder)
    brake = 1.0 if status == "aborted" else cfg.stop_brake
    t_stop = obs.t
    post = ""
    try:
        while obs.vx > 0.3 and obs.t - t_stop < 15.0:
            obs = env.step(Command(steer=0.0, throttle=0.0, brake=brake))
        hold = obs.t + 0.3
        while obs.t < hold:
            obs = env.step(Command(steer=0.0, throttle=0.0, brake=1.0))
    except Interrupted as e:
        if e.human:
            raise
        post = e.reason
    env.release()
    rec = {"kind": man.kind, "name": man.name(), "params": man.params, "status": status, "reason": reason,
           "t0": round(t0, 3), "t_end": round(t_end, 3), "t_stopped": round(obs.t, 3),
           "duration_s": round(t_end - t0, 2), "epoch": int(getattr(env, "epoch", 0) or 0), "marks": man.mark,
           **{k: round(v, 3) for k, v in st.items()}, "wall_s": round(time.time() - wall0, 2)}
    if post:
        rec["post_issue"] = post
    if traj:
        rec["traj_fields"] = ["t", "x", "y", "yaw", "vx", "vy", "r", "steer", "throttle", "brake", "phase"]
        rec["traj"] = traj
    return rec


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=["ros", "dyn", "kinematic"], default="ros")
    ap.add_argument("--dyn-model", default="")
    ap.add_argument("--track", default="", help="track id with an open area (default: the game's track; offline "
                                                "acl_proving_ground-all)")
    ap.add_argument("--session", required=True)
    ap.add_argument("--output-root", default=str(REPO / "bridge" / "recordings" / "sysid"))
    ap.add_argument("--only", default="", help="comma-separated kinds to run (default: all)")
    ap.add_argument("--repeats", type=int, default=1, help="passes over the plan (pass index in the run id)")
    ap.add_argument("--max-runs", type=int, default=0)
    ap.add_argument("--hours", type=float, default=0.0)
    ap.add_argument("--list", action="store_true", help="print the plan and exit")
    ap.add_argument("--agent", default="", help="--env ros: name written into the game lock file (gamelock.py)")
    args = ap.parse_args(argv)

    plan = default_plan()
    if args.only:
        kinds = {k.strip() for k in args.only.split(",") if k.strip()}
        bad = kinds - set(KINDS)
        if bad:
            ap.error(f"unknown kinds {sorted(bad)}")
        plan = [m for m in plan if m.kind in kinds]
    if args.list:
        for m in plan:
            print(m.name())
        print(f"{len(plan)} runs")
        return 0
    if args.env != "ros":
        return _run(args, plan)
    from gamelock import GameLock, GameLockHeld
    lock = GameLock(args.agent or f"maneuvers.py {args.session}")
    try:
        lock.acquire()
    except GameLockHeld as e:
        print(f"{e}; not starting", file=sys.stderr)
        return EXIT_NOT_READY
    try:
        return _run(args, plan)
    finally:
        lock.release()


def _run(args, plan: list) -> int:
    """Run the plan (in the game the caller holds the game lock)."""
    if args.env == "ros":
        from ros_env import AcRosEnv
        env = AcRosEnv(owner="sysid")
        try:
            info = env.wait_ready()
        except TimeoutError as e:
            print(f"relay not ready: {e}", file=sys.stderr)
            return EXIT_NOT_READY
        track_id = args.track or info["track_id"]
        vehicle = env.vehicle
    elif args.env == "dyn":
        from dynenv import DynEnv
        env = DynEnv(args.dyn_model or None)
        track_id = args.track or "acl_proving_ground-all"
        vehicle = env.vehicle
    else:
        from envs import KinematicConfig, KinematicEnv
        env = KinematicEnv(cfg=KinematicConfig(a_drive_max=12.0, traction_mps2=8.0))
        track_id = args.track or "acl_proving_ground-all"
        vehicle = env.vehicle
    area = Area.from_track(track_id)

    root = Path(args.output_root) / args.session
    (root / "traj").mkdir(parents=True, exist_ok=True)
    runs_path = root / "runs.jsonl"
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["run"])
    meta = {"session": args.session, "env": args.env, "track_id": track_id, "area": area.__dict__,
            "started": now_iso(), "plan": [m.name() for m in plan], "repeats": args.repeats}
    if not (root / "meta.json").exists():
        (root / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"session {root} | {len(plan)} maneuvers x {args.repeats} | area {area}", flush=True)
    t_end = time.time() + args.hours * 3600.0 if args.hours > 0 else math.inf
    n = 0
    try:
        for rep, (i, m) in itertools.product(range(args.repeats), enumerate(plan)):
            rid = f"p{rep}_{i:03d}_{m.name()}"
            if rid in done:
                continue
            if time.time() >= t_end or (args.max_runs and n >= args.max_runs):
                break
            for attempt in range(3):
                try:
                    rec = run_maneuver(env, m, area, vehicle)
                    break
                except Interrupted as e:
                    if e.human:
                        raise
                    print(f"  {rid}: interrupted ({e.reason}), retrying", flush=True)
                    try:
                        env.release()
                    except Exception:  # noqa: BLE001
                        pass
                    if hasattr(env, "spin_for"):
                        env.spin_for(2.0)
            else:
                print(f"  {rid}: gave up", flush=True)
                continue
            n += 1
            traj = {k: rec.pop(k) for k in ("traj_fields", "traj") if k in rec}
            rec = {"run": rid, "pass": rep, "time": now_iso(), **rec}
            if traj:
                (root / "traj" / f"{rid}.json").write_text(json.dumps(traj), encoding="utf-8")
            with runs_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"  {rid}: {rec['status']} ({rec['reason']}) {rec['duration_s']:.1f} s  vmax {rec['v_max']:.1f}  "
                  f"ay {rec['ay_max']:.1f}  ax_min {rec['ax_min']:.1f}  beta {rec['beta_max']:.1f}  "
                  f"sa_f {rec['sa_f_max']:.1f} sa_r {rec['sa_r_max']:.1f}  marks {rec['marks']}", flush=True)
    except Interrupted as e:
        print(f"human takeover ({e.reason}): stopping", flush=True)
        return EXIT_HUMAN
    except KeyboardInterrupt:
        return 130
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    print(f"done: {n} runs -> {runs_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
