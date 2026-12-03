"""State estimation between the observation and any driver: latency compensation, unmeasured signals, smoothing.

    est = StateEstimator(vehicle, model_params, estimator_config("st+filt"))
    drv = EstimatedDriver(inner_driver, est)        # any driver with reset() / act(obs) -> Command
    # or, inside an MPC / a learned policy:
    seen = est.update(obs)          # compensated Obs for this frame
    cmd = policy(seen); est.commit(cmd)
    traj = est.rollout_from_now(future_cmds)        # model rollout for an MPC horizon

What a real stack gets is old and noisy: the pose estimate is `latency` old when the controller reads it, and the
command it sends now is applied `delay_frames` later (DynEnv: steering.delay_frames, powertrain.delay_frames; the
game: whatever the pipeline adds). The controller should therefore act on the state at the time its command takes
effect. With the measurement from frame m = n - a (a = age in frames) and the commands already sent, the state at
frame n + d_steer is predicted by rolling a vehicle model forward, step k applying the commands sent at k - d:

    obs_m --(cmd_{m-d}, ..., cmd_{n-1})--> state at n + d   (the frame where the command sent now is applied)

None of those commands is unknown: everything up to cmd_{n-1} has been sent. With d = 0 and a = 0 this is the
identity.

Measurement age: from Obs.stamp (the time the state was measured; noise.NoisyEnv sets it, a ROS stack has the
header stamp) or, without it, a configured latency; then a measurement that repeats the previous one exactly
while moving (held through a dropout) counts as one frame older.

Prediction models (`model`):
- none: no prediction (pass-through; slip angles can still be filled in);
- kin: constant body velocities and yaw rate (CTRV), ignores the commands - the baseline;
- st: single-track kinematics (one slip angle per axle) with the fitted tyres of the DynEnv model JSON: per-wheel
  loads (regressed load transfer) and Magic Formula lateral forces with load sensitivity, the track-width yaw
  moment of unequal wheel forces, longitudinal force from the powertrain / brake maps (quasi-static, no wheel-spin
  state), friction ellipse; steering through the fitted steering polynomial;
- dt: the full double-track DynModel (the plant itself in DynEnv: an upper bound that a real car never has; slow).

Unmeasured signals: front/rear slip angles (single-track kinematics from the predicted state and the steering
that is applied then; generalizes noise.py's slip_est) and, with vy='model', the lateral velocity from a lateral
force observer (vy integrated with the single-track forces, vx and the yaw rate pinned to their measurements).

Filter (optional, `filt`): a complementary filter on the pose. Between measurements the pose is dead-reckoned
with the measured body velocities and yaw rate, then pulled toward the measured pose with gain 1 - exp(-dt/tau).
That removes most of the WHITE pose noise; a slowly drifting or constant BIAS of the pose is not observable from
these signals (velocities say nothing about absolute position) and passes through unchanged - it needs another
sensor (cone map matching, GNSS).

The estimator is frame based (fixed dt, the model's sim dt; 60 Hz) like DynEnv. A game or ROS stack with jittery
frames would need time-stamped command histories instead.

CLI: prediction error vs horizon (no game; a recorded DynEnv run):
  pixi run python apps/laplab/estimator.py --dyn-model bridge/recordings/models/ucm_2016_dyn_v0.json \
      --track FSK-2026-Skidpad --driver trim --scoring ksae --transitions clothoid \
      --params bridge/recordings/laptune/ksae_cl1/best.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from driver import Command, Obs, VehicleInfo  # noqa: E402

MODELS = ("none", "kin", "st", "dt")
_ALIASES = {"kinematic": "kin", "ctrv": "kin", "single_track": "st", "bicycle": "st", "double_track": "dt",
            "dyn": "dt", "off": "none"}
SLIP_MIN_VX = 2.0       # below this the slip-angle estimate is 0 (as noise.py)
KIN_BELOW_VX = 3.0      # the single-track model integrates kinematically below this speed


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def single_track_slip(vx: float, vy_ref: float, r: float, delta: float, wheelbase: float,
                      p_ref: float) -> tuple[float, float]:
    """Front and rear slip angles (deg, game sign) of a single-track model. vy_ref is measured p_ref ahead of the
    rear axle; delta is the front wheel angle (rad). 0 below SLIP_MIN_VX."""
    if vx < SLIP_MIN_VX:
        return 0.0, 0.0
    a_f = math.degrees(delta - math.atan2(vy_ref + r * (wheelbase - p_ref), vx))
    a_r = math.degrees(-math.atan2(vy_ref - r * p_ref, vx))
    return a_f, a_r


# ----------------------------------------------------------------------------------------------- config
@dataclass
class EstimatorConfig:
    model: str = "st"                  # none | kin | st | dt
    latency_s: float | None = None     # None: from Obs.stamp (0 without stamps); a number: assume this latency
    steer_delay_frames: int | None = None   # actuator dead time; None: the model JSON's (0 without a model)
    pedal_delay_frames: int | None = None
    comp_latency: bool = True          # predict over the measurement age
    comp_actuator: bool = True         # ... and over the actuator dead time
    filter_tau_s: float = 0.0          # complementary pose filter time constant (0 = off)
    vy: str = "measured"               # measured | model (lateral force observer)
    slip: str = "auto"                 # auto: fill in when the obs has none | model: always | off
    substeps: int = 2                  # single-track integration steps per frame

    @property
    def label(self) -> str:
        if self.model == "none" and self.slip == "off":
            return "none"
        s = [self.model]
        if self.filter_tau_s > 0:
            s.append(f"filt{self.filter_tau_s:g}")
        if self.vy == "model":
            s.append("vymodel")
        if self.slip != "auto":
            s.append(f"slip{self.slip}")
        if not self.comp_latency:
            s.append("nolat")
        if not self.comp_actuator:
            s.append("noact")
        if self.latency_s is not None:
            s.append(f"lat{self.latency_s:g}")
        if self.steer_delay_frames is not None:
            s.append(f"act{self.steer_delay_frames}")
        return "+".join(s)


def estimator_config(spec) -> EstimatorConfig | None:
    """None / '' / 'none' -> None (no estimator). A dict of EstimatorConfig fields, an EstimatorConfig, or tokens
    joined by '+': a model (none, kin, st, dt) and options
      filt | filt=<tau s>   complementary pose filter (default tau 0.15 s)
      vymodel               lateral velocity from the force observer instead of the measurement
      slipmodel | noslip    always replace / never fill in slip angles
      nolat | noact         do not compensate the measurement age / the actuator dead time
      lat=<s>               assume this latency instead of the stamps
      act=<frames>          assume this actuator dead time (steering and pedals)
    e.g. 'st', 'st+filt', 'kin+noact', 'none+slipmodel'."""
    if spec is None or isinstance(spec, EstimatorConfig):
        return spec
    if isinstance(spec, dict):
        return EstimatorConfig(**spec) if spec else None
    s = str(spec).strip()
    if not s or s.lower() == "none":
        return None
    c = EstimatorConfig()
    for tok in (t.strip() for t in s.split("+") if t.strip()):
        k, _, v = tok.partition("=")
        k = k.lower()
        if k in MODELS or k in _ALIASES:
            c.model = _ALIASES.get(k, k)
        elif k == "filt":
            c.filter_tau_s = float(v) if v else 0.15
        elif k == "vymodel":
            c.vy = "model"
        elif k == "slipmodel":
            c.slip = "model"
        elif k == "noslip":
            c.slip = "off"
        elif k == "nolat":
            c.comp_latency = False
        elif k == "noact":
            c.comp_actuator = False
        elif k == "lat":
            c.latency_s = float(v)
        elif k == "act":
            c.steer_delay_frames = c.pedal_delay_frames = int(v)
        else:
            raise ValueError(f"unknown estimator option '{tok}' in '{spec}'")
    return c


# ----------------------------------------------------------------------------------------------- state, models
@dataclass
class VState:
    """Planar state at the centre of gravity: pose (X, Y, psi), body velocities, low-passed accelerations."""
    X: float
    Y: float
    psi: float
    vx: float
    vy: float
    r: float
    ax: float = 0.0
    ay: float = 0.0

    def copy(self) -> "VState":
        return replace(self)


class VehicleGeom:
    """What the conversions need: wheelbase, CG position, where Obs.vy is measured, steering map."""

    def __init__(self, vehicle: VehicleInfo, params: dict | None):
        self.L = vehicle.wheelbase_m
        self.max_steer = vehicle.max_wheel_steer_rad
        self.poly = None
        if params:
            c = params["chassis"]
            self.L = float(c["wheelbase"])
            self.lf = float(c["lf"])
            self.p_ref = float(c.get("obs_vy_ref_m", self.L - self.lf))
            self.poly = [float(a) for a in params["steering"]["poly_fl"]]
            self.dt = float(params["sim"]["dt"])
        else:
            self.lf = 0.5 * self.L
            self.p_ref = 0.0
            self.dt = 1.0 / 60.0
        self.lr = self.L - self.lf

    def delta(self, u: float) -> float:
        """Mean front wheel angle (rad) for steering command u (the polynomial's even term cancels L/R)."""
        u = max(-1.0, min(1.0, u))
        if self.poly is None:
            return u * self.max_steer
        a = self.poly
        return a[0] * u + a[2] * u ** 3

    def from_obs(self, o: Obs, vy_obs: float | None = None) -> VState:
        vy_o = o.vy if vy_obs is None else vy_obs
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        vy = vy_o - o.yaw_rate * (self.p_ref - self.lr)
        return VState(o.x + self.lr * c, o.y + self.lr * s, o.yaw, o.vx, vy, o.yaw_rate, 0.0, o.vx * o.yaw_rate)

    def to_xy(self, s: VState) -> tuple[float, float]:
        return s.X - self.lr * math.cos(s.psi), s.Y - self.lr * math.sin(s.psi)

    def vy_obs(self, s: VState) -> float:
        return s.vy + s.r * (self.p_ref - self.lr)

    def slip(self, s: VState, u: float) -> tuple[float, float]:
        return single_track_slip(s.vx, self.vy_obs(s), s.r, self.delta(u), self.L, self.p_ref)


class KinModel:
    """Constant body velocities and yaw rate (CTRV): ignores the commands."""

    def __init__(self, geom: VehicleGeom):
        self.g = geom

    def frame(self, s: VState, u: float, thr: float, brk: float, dt: float) -> None:
        _ctrv(s, dt)


def _ctrv(s: VState, dt: float) -> None:
    pm = s.psi + 0.5 * s.r * dt
    c, sn = math.cos(pm), math.sin(pm)
    s.X += (s.vx * c - s.vy * sn) * dt
    s.Y += (s.vx * sn + s.vy * c) * dt
    s.psi = wrap(s.psi + s.r * dt)


def _mf(s: float, b: float, c: float, e: float) -> float:
    bs = b * s
    return math.sin(c * math.atan(bs - e * (bs - math.atan(bs))))


class SingleTrackModel:
    """Single-track (bicycle) model with the DynEnv model's fitted tyres, loads, powertrain and brakes."""

    def __init__(self, params: dict, geom: VehicleGeom, substeps: int = 2):
        from dynenv import DynModel, mf_b_for_peak
        self.g, self.n_sub = geom, max(1, int(substeps))
        self.dm = DynModel(params)            # tables (powertrain) and constants
        d = self.dm
        self.m, self.iz, self.lf, self.lr = d.m, d.iz, d.lf, d.lr
        self.grip = d.grip
        self.fz0, self.k_ax, self.k_ay, self.k_v2 = (list(map(float, a)) for a in (d.fz0, d.k_ax, d.k_ay, d.k_v2))
        self.fz_min, self.load_tau = d.fz_min, d.load_tau
        tf, tr = params["tyre_front"], params["tyre_rear"]
        self.ty = []
        for t in (tf, tf, tr, tr):
            self.ty.append((float(t["mu_y"]), float(t["fz_ref"]), float(t["ls_y"]), math.radians(t["alpha_pk_deg"]),
                            mf_b_for_peak(t["c_y"], t["e_y"]), float(t["c_y"]), float(t["e_y"]),
                            float(t["mu_x"]), float(t["ls_x"])))
        self.R = d.R
        self.tb_f, self.tb_r = float(d.tb[0]), float(d.tb[2])
        self.c_drag, self.f_roll = d.c_drag, d.f_roll
        self.wx = [float(v) for v in d.wx]
        self.wy = [float(v) for v in d.wy]

    def loads(self, s: VState) -> list[float]:
        v2 = s.vx * s.vx
        return [max(self.fz_min, self.fz0[i] + self.k_ax[i] * s.ax + self.k_ay[i] * s.ay + self.k_v2[i] * v2)
                for i in range(4)]

    def _fy(self, i: int, alpha: float, fz: float) -> tuple[float, float]:
        """Lateral force of wheel i and its longitudinal friction capacity."""
        mu, fzr, ls, apk, b, c, e, mux, lsx = self.ty[i]
        fzp = max(fz, 1.0)
        mu_eff = mu * (fzp / fzr) ** (ls - 1.0) * self.grip
        sy = abs(alpha) / apk
        f = mu_eff * max(fz, 0.0) * _mf(sy, b, c, e)
        cap = mux * (fzp / fzr) ** (lsx - 1.0) * self.grip * max(fz, 0.0)
        return math.copysign(f, alpha), cap

    def long_forces(self, s: VState, thr: float, brk: float) -> tuple[float, float]:
        """Front and rear axle longitudinal force demand (N) from the pedals (quasi-static, before the friction
        limit)."""
        d = self.dm
        tf, tr = d.drive_torques(np.array([thr]), np.array([s.vx]), np.array([True]))
        fx_f, fx_r = 2.0 * float(tf[0]) / self.R, float(tr[0]) / self.R
        if brk > 0.0 and s.vx > 0.05:
            fx_f -= 2.0 * self.tb_f * brk / self.R
            fx_r -= 2.0 * self.tb_r * brk / self.R
        return fx_f, fx_r

    def frame(self, s: VState, u: float, thr: float, brk: float, dt: float) -> None:
        delta = self.g.delta(u)
        thr = min(max(thr, 0.0), 1.0)
        brk = min(max(brk, 0.0), 1.0)
        fx_f, fx_r = self.long_forces(s, thr, brk)
        h = dt / self.n_sub
        for _ in range(self.n_sub):
            self._sub(s, delta, fx_f, fx_r, h)
        s.psi = wrap(s.psi)

    def body_forces(self, s: VState, delta: float, fx_f: float, fx_r: float) -> tuple[float, float, float]:
        """Body-frame force and yaw moment. One slip angle per axle (single-track kinematics) but per-wheel loads
        and forces: the steered front wheels carry very different loads at the limit, and the body-x component of
        their lateral force (F_y sin delta) times the half track is a yaw moment of ~200 Nm that a pure bicycle
        model misses (it biases the predicted yaw rate by ~1 deg/s per frame)."""
        fz = self.loads(s)
        vx = max(s.vx, 0.5)
        cd, sd = math.cos(delta), math.sin(delta)
        vyf = s.vy + s.r * self.lf
        vl = vx * cd + vyf * sd
        vt = -vx * sd + vyf * cd
        a_f = -math.atan2(vt, max(abs(vl), 1.0))
        a_r = -math.atan2(s.vy - s.r * self.lr, max(vx, 1.0))
        fx_b = fy_b = mz = 0.0
        for i in range(4):
            front = i < 2
            fy, cap = self._fy(i, a_f if front else a_r, fz[i])
            fx = 0.5 * (fx_f if front else fx_r)
            if cap > 1.0:      # friction ellipse: the longitudinal force (at most the capacity) leaves this much
                fx = max(-cap, min(cap, fx))
                fy *= math.sqrt(max(0.0, 1.0 - (fx / cap) ** 2))
            else:
                fx = fy = 0.0
            if front:
                fxb, fyb = fx * cd - fy * sd, fx * sd + fy * cd
            else:
                fxb, fyb = fx, fy
            fx_b += fxb
            fy_b += fyb
            mz += self.wx[i] * fyb - self.wy[i] * fxb
        return fx_b, fy_b, mz

    def _sub(self, s: VState, delta: float, fx_f: float, fx_r: float, h: float) -> None:
        if s.vx < KIN_BELOW_VX:        # low speed: kinematic bicycle plus the longitudinal force
            fz = self.loads(s)
            cap = sum(self._fy(i, 0.0, fz[i])[1] for i in range(4))
            fx = max(-cap, min(cap, fx_f + fx_r)) - self.f_roll * math.tanh(s.vx / 0.5)
            ax = fx / self.m
            vx = max(0.0, s.vx + h * ax)
            s.r = vx * math.tan(delta) / self.g.L
            s.vy = s.r * self.lr
            s.vx = vx
            s.ax, s.ay = ax, vx * s.r
            _ctrv(s, h)
            return
        fxb, fyb, mz = self.body_forces(s, delta, fx_f, fx_r)
        drag = self.c_drag * s.vx * abs(s.vx) + self.f_roll * math.tanh(s.vx / 0.5)
        ax = (fxb - drag) / self.m
        ay = fyb / self.m
        s.vx += h * (ax + s.vy * s.r)
        s.vy += h * (ay - s.vx * s.r)
        s.r += h * mz / self.iz
        c, sn = math.cos(s.psi), math.sin(s.psi)
        s.X += h * (s.vx * c - s.vy * sn)
        s.Y += h * (s.vx * sn + s.vy * c)
        s.psi += h * s.r
        k = min(1.0, h / self.load_tau) if self.load_tau > 0 else 1.0
        s.ax += k * (ax - s.ax)
        s.ay += k * (ay - s.ay)

    def vy_observer_step(self, vy: float, vx: float, r: float, u: float, thr: float, brk: float,
                         dt: float) -> float:
        """Lateral velocity (CG) one frame on, with vx and the yaw rate held at their measured values."""
        if vx < KIN_BELOW_VX:
            return r * self.lr
        s = VState(0.0, 0.0, 0.0, vx, vy, r, 0.0, vx * r)
        delta = self.g.delta(u)
        fx_f, fx_r = self.long_forces(s, min(max(thr, 0.0), 1.0), min(max(brk, 0.0), 1.0))
        h = dt / self.n_sub
        for _ in range(self.n_sub):
            _fx, fy, _mz = self.body_forces(s, delta, fx_f, fx_r)
            ay = fy / self.m
            s.vy += h * (ay - vx * r)
            s.ay = ay
        return s.vy


class DoubleTrackModel:
    """The DynEnv plant model itself (dynenv.DynModel, batch of one). Wheel speeds start free-rolling."""

    def __init__(self, params: dict, geom: VehicleGeom):
        from dynenv import DynModel, State
        self.g, self.dm, self._State = geom, DynModel(params), State

    def frame(self, s: VState, u: float, thr: float, brk: float, dt: float) -> None:
        st = getattr(s, "_dt_state", None)
        if st is None:
            st = self._State(1)
            st.X[:], st.Y[:], st.psi[:] = s.X, s.Y, s.psi
            st.vx[:], st.vy[:], st.r[:] = s.vx, s.vy, s.r
            st.ax_f[:], st.ay_f[:] = s.ax, s.ay
            st.thr_f[:] = thr
            self.dm.settle_omega(st)
            st.gear_on[:] = True
            s._dt_state = st
        self.dm.frame(st, np.array([u]), np.array([thr]), np.array([brk]))
        s.X, s.Y, s.psi = float(st.X[0]), float(st.Y[0]), float(st.psi[0])
        s.vx, s.vy, s.r = float(st.vx[0]), float(st.vy[0]), float(st.r[0])
        s.ax, s.ay = float(st.ax_f[0]), float(st.ay_f[0])


def make_model(name: str, geom: VehicleGeom, params: dict | None, substeps: int = 2):
    if name == "kin" or name == "none":
        return KinModel(geom)
    if params is None:
        from dynenv import default_params
        params = default_params()
    if name == "st":
        return SingleTrackModel(params, geom, substeps)
    if name == "dt":
        return DoubleTrackModel(params, geom)
    raise ValueError(f"unknown prediction model '{name}' (have {', '.join(MODELS)})")


# ----------------------------------------------------------------------------------------------- estimator
HOLD = (0.0, 0.0, 1.0)    # what DynEnv applies before the first command arrives (steer, throttle, brake)


class StateEstimator:
    """Driver-agnostic estimator. Per frame: update(obs) -> compensated Obs, then commit(cmd) with the command
    that was sent. vehicle: VehicleInfo; params: DynEnv model JSON dict (nominal; None = synthetic defaults for
    st/dt, geometry from the VehicleInfo)."""

    def __init__(self, vehicle: VehicleInfo, params: dict | None = None, cfg: EstimatorConfig | None = None):
        self.cfg = cfg = cfg or EstimatorConfig()
        self.vehicle = vehicle
        self.params = params
        self.geom = VehicleGeom(vehicle, params)
        self.dt = self.geom.dt
        if params is not None:
            ds = int(params["steering"].get("delay_frames", 1))
            dp = int(params["powertrain"].get("delay_frames", 1))
        else:
            ds = dp = 0
        self.d_steer = ds if cfg.steer_delay_frames is None else int(cfg.steer_delay_frames)
        self.d_pedal = dp if cfg.pedal_delay_frames is None else int(cfg.pedal_delay_frames)
        self.model = make_model(cfg.model, self.geom, params, cfg.substeps)
        self.st = self.model if isinstance(self.model, SingleTrackModel) else (
            make_model("st", self.geom, params, cfg.substeps) if cfg.vy == "model" else None)
        self.reset()

    # ------------------------------------------------------------------ interface
    def reset(self) -> None:
        self.n = -1                     # frame index of the current update
        self.cmds: list[tuple[float, float, float]] = []     # sent commands, index = frame
        self.t0: float | None = None
        self.last_meas: Obs | None = None
        self.last_meas_frame: int | None = None
        self.filt: VState | None = None
        self.vy_est: float | None = None
        self.age = 0
        self.horizon = 0
        self.pred: VState | None = None
        self.stats = {"frames": 0, "age_sum": 0, "age_max": 0}

    def update(self, o: Obs) -> Obs:
        """The compensated observation for this frame (call once per frame, then commit())."""
        self.n += 1
        if self.t0 is None:
            self.t0 = o.t
        if len(self.cmds) < self.n:       # commit() was not called: assume the last command was repeated
            self.cmds.extend([self.cmds[-1] if self.cmds else HOLD] * (self.n - len(self.cmds)))
        age, fresh = self._age(o)
        m = self.n - age
        if fresh:
            self._measure(o, m)
        self.age = age
        s = self.filt.copy() if self.filt is not None else self.geom.from_obs(o)
        h = 0
        if self.cfg.model != "none":
            target = self.n + (self.d_steer if self.cfg.comp_actuator else 0) - (0 if self.cfg.comp_latency else age)
            h = max(0, target - m)
            self.rollout(s, m, m + h)
        self.horizon = h
        self.pred = s
        st = self.stats
        st["frames"] += 1
        st["age_sum"] += age
        st["age_max"] = max(st["age_max"], age)
        return self._to_obs(o, s, m + h)

    def commit(self, cmd: Command) -> None:
        c = (float(cmd.steer), float(cmd.throttle), float(cmd.brake))
        if len(self.cmds) == self.n:
            self.cmds.append(c)
        elif len(self.cmds) == self.n + 1:
            self.cmds[self.n] = c

    def applied(self, k: int) -> tuple[float, float, float]:
        """Steering and pedals applied in the step that produces frame k + 1 (sent at k - delay)."""
        js, jp = k - self.d_steer, k - self.d_pedal
        cs = self._cmd(js)
        cp = self._cmd(jp)
        return cs[0], cp[1], cp[2]

    def rollout(self, s: VState, k0: int, k1: int) -> VState:
        """Advances s (the state at frame k0) to frame k1 with the applied commands; in place."""
        for k in range(k0, k1):
            u, thr, brk = self.applied(k)
            self.model.frame(s, u, thr, brk, self.dt)
        if hasattr(s, "_dt_state"):
            del s._dt_state
        return s

    def rollout_from_now(self, future: list[Command], extra_frames: int = 0) -> list[VState]:
        """For an MPC: the predicted states at frames n+d .. as the given future commands (sent from now on) take
        effect. Returns one state per future command (+ extra_frames holding the last)."""
        if self.pred is None:
            return []
        s = self.pred.copy()
        out = []
        cmds = [(float(c.steer), float(c.throttle), float(c.brake)) for c in future]
        cmds += [cmds[-1]] * extra_frames if cmds else []
        for u, thr, brk in cmds:       # beyond the dead time the given commands apply in order
            self.model.frame(s, u, thr, brk, self.dt)
            out.append(s.copy())
        return out

    def summary(self) -> dict:
        st = self.stats
        n = max(1, st["frames"])
        return {"model": self.cfg.label, "mean_age_frames": round(st["age_sum"] / n, 3), "max_age_frames": st["age_max"],
                "d_steer": self.d_steer, "d_pedal": self.d_pedal}

    # ------------------------------------------------------------------ internals
    def _cmd(self, j: int) -> tuple[float, float, float]:
        if j < 0:
            return HOLD
        if j < len(self.cmds):
            return self.cmds[j]
        return self.cmds[-1] if self.cmds else HOLD

    def _age(self, o: Obs) -> tuple[int, bool]:
        stamp = getattr(o, "stamp", None)
        prev = self.last_meas
        if self.cfg.latency_s is None and stamp is not None:
            age = max(0, int(round((o.t - stamp) / self.dt)))
            fresh = prev is None or getattr(prev, "stamp", None) != stamp
            return min(age, self.n), fresh
        lat = int(math.ceil((self.cfg.latency_s or 0.0) / self.dt - 1e-6))
        if (prev is not None and self.n > 0 and abs(o.vx) > 0.5
                and (o.x, o.y, o.yaw, o.vx, o.yaw_rate) == (prev.x, prev.y, prev.yaw, prev.vx, prev.yaw_rate)):
            return min(self.age + 1, self.n), False      # held through a dropout: one frame older
        return min(lat, self.n), True

    def _measure(self, o: Obs, m: int) -> None:
        """A new measurement of frame m: lateral velocity observer, complementary pose filter."""
        g = self.geom
        vy_obs = None
        if self.cfg.vy == "model" and self.st is not None:
            if self.vy_est is None or self.last_meas_frame is None:
                self.vy_est = o.yaw_rate * self.st.lr if o.vx < KIN_BELOW_VX else 0.0
            else:
                vy = self.vy_est
                for k in range(self.last_meas_frame, m):
                    u, thr, brk = self.applied(k)
                    vy = self.st.vy_observer_step(vy, o.vx, o.yaw_rate, u, thr, brk, self.dt)
                self.vy_est = vy
            vy_obs = self.vy_est + o.yaw_rate * (g.p_ref - g.lr)
        meas = g.from_obs(o, vy_obs)
        tau = self.cfg.filter_tau_s
        if tau > 0.0 and self.filt is not None and self.last_meas_frame is not None and m > self.last_meas_frame:
            # dead-reckon the filtered pose with the body velocities (mean of the two measurements)
            f = self.filt
            dt = (m - self.last_meas_frame) * self.dt
            vx = 0.5 * (f.vx + meas.vx)
            vy = 0.5 * (f.vy + meas.vy)
            r = 0.5 * (f.r + meas.r)
            pm = f.psi + 0.5 * r * dt
            c, s = math.cos(pm), math.sin(pm)
            X = f.X + (vx * c - vy * s) * dt
            Y = f.Y + (vx * s + vy * c) * dt
            psi = f.psi + r * dt
            k = 1.0 - math.exp(-dt / tau)
            meas.X = X + k * (meas.X - X)
            meas.Y = Y + k * (meas.Y - Y)
            meas.psi = wrap(psi + k * wrap(meas.psi - psi))
        self.filt = meas
        self.last_meas = o
        self.last_meas_frame = m

    def _to_obs(self, o: Obs, s: VState, frame: int) -> Obs:
        g = self.geom
        x, y = g.to_xy(s)
        slip = o.slip_angle_deg
        mode = self.cfg.slip
        if mode == "model" or (mode == "auto" and not slip):
            u = self.applied(frame)[0]
            a_f, a_r = g.slip(s, u)
            slip = (a_f, a_f, a_r, a_r)
        out = replace(o, x=x, y=y, yaw=wrap(s.psi), vx=s.vx, vy=g.vy_obs(s), yaw_rate=s.r, slip_angle_deg=slip)
        if hasattr(out, "stamp"):
            out.stamp = o.t + (frame - self.n) * self.dt
        return out


class EstimatedDriver:
    """Driver wrapper: the inner driver sees the estimator's output instead of the raw observation.

    By default act() commits the inner driver's own command to the estimator (it is the command that gets
    executed). A shadow driver's command is NOT executed: with external_commit=True act() leaves the commit to
    the caller, which calls commit_executed(cmd) with the command that was actually sent (drive.py does this),
    so the estimator's command history matches what the car did. commit_executed is also forwarded to an inner
    driver that has its own (e.g. mpc.driver.MpcDriver with an internal estimator): it then plans from the command
    that was really executed, not its own. last_seen: the estimate of the last act()."""

    def __init__(self, inner, estimator: StateEstimator, external_commit: bool = False):
        self.inner, self.est = inner, estimator
        self.external_commit = external_commit
        self.last_seen: Obs | None = None

    def commit_executed(self, cmd: Command) -> None:
        self.est.commit(cmd)
        inner = getattr(self.inner, "commit_executed", None)   # the inner itself, not this class's __getattr__
        if callable(inner):
            inner(cmd)

    @property
    def stop_mode(self):
        return self.inner.stop_mode

    @stop_mode.setter
    def stop_mode(self, v):
        self.inner.stop_mode = v

    def reset(self) -> None:
        self.inner.reset()
        self.est.reset()

    def predicted_time(self) -> float:
        return self.inner.predicted_time()

    def act(self, o: Obs) -> Command:
        self.last_seen = self.est.update(o)
        cmd = self.inner.act(self.last_seen)
        if not self.external_commit:
            self.est.commit(cmd)
        return cmd

    def __getattr__(self, name):      # trace, log, refits, ... of the wrapped driver
        if name in ("inner", "est"):  # not set yet (copy / unpickling): no recursion through __getattr__
            raise AttributeError(name)
        return getattr(self.inner, name)


def with_estimator(driver, vehicle: VehicleInfo, params: dict | None, spec):
    """driver wrapped with an estimator built from spec (estimator_config), or driver itself for no spec."""
    cfg = estimator_config(spec)
    if cfg is None:
        return driver
    return EstimatedDriver(driver, StateEstimator(vehicle, params, cfg))


# ----------------------------------------------------------------------------------------------- evaluation
def record_run(env, driver, timer, start, max_frames: int = 6000) -> tuple[list[Obs], list[Command]]:
    """Drives one scored run and returns the true observations obs_0..obs_N and the sent commands cmd_0..."""
    obs = env.reset(*start)
    driver.reset()
    see = getattr(env, "observe", None) or (lambda x: x)
    true_obs, cmds = [obs], []
    while not timer.done and len(cmds) < max_frames:
        timer.update(obs)
        if timer.done:
            break
        c = driver.act(see(obs))
        cmds.append(c)
        obs = env.step(c)
        true_obs.append(obs)
    return true_obs, cmds


def prediction_errors(true_obs: list[Obs], cmds: list[Command], vehicle: VehicleInfo, params: dict | None,
                      models=("none", "kin", "st", "dt"), horizons=(1, 2, 3, 4, 6, 8, 10), inputs: list[Obs] | None =
                      None, min_vx: float = 5.0, stride: int = 3) -> dict:
    """Open-loop prediction error vs horizon: from (inputs or the true) obs at frame m, predict frame m + h with the
    commands that were sent, compare with the true obs. Returns {model: {h: {pos_m, yaw_deg, vy, r_dps,
    alpha_f_deg}}} (RMS over the frames with vx > min_vx)."""
    inputs = inputs or true_obs
    out: dict = {}
    hmax = max(horizons)
    for name in models:
        est = StateEstimator(vehicle, params, EstimatorConfig(model=name if name != "none" else "kin"))
        est.cmds = [(float(c.steer), float(c.throttle), float(c.brake)) for c in cmds]
        g = est.geom
        acc = {h: [] for h in horizons}
        for m in range(0, len(true_obs) - hmax - 1, stride):
            if true_obs[m].vx < min_vx:
                continue
            for h in horizons:
                s = g.from_obs(inputs[m])
                if name != "none":
                    est.rollout(s, m, m + h)
                tr = true_obs[m + h]
                x, y = g.to_xy(s)
                a_f = g.slip(s, est.applied(m + h if name != "none" else m)[0])[0]
                a_true = 0.5 * (tr.slip_angle_deg[0] + tr.slip_angle_deg[1]) if tr.slip_angle_deg else float("nan")
                acc[h].append((math.hypot(x - tr.x, y - tr.y), math.degrees(wrap(s.psi - tr.yaw)),
                               g.vy_obs(s) - tr.vy, math.degrees(s.r - tr.yaw_rate), a_f - a_true))
        res = {}
        for h, rows in acc.items():
            a = np.array(rows)
            if not len(a):
                continue
            rms = np.sqrt(np.nanmean(a ** 2, axis=0))
            res[h] = {"pos_m": round(float(rms[0]), 4), "yaw_deg": round(float(rms[1]), 3),
                      "vy_mps": round(float(rms[2]), 4), "r_dps": round(float(rms[3]), 3),
                      "alpha_f_deg": round(float(rms[4]), 3), "n": len(rows)}
        out[name] = res
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dyn-model", default="", help="DynEnv model JSON (default: synthetic defaults)")
    ap.add_argument("--plant", default="nominal", help="robust.SCENARIOS perturbation of the plant (the "
                    "predictor keeps the nominal model)")
    ap.add_argument("--track", default="skidpad_std")
    ap.add_argument("--driver", choices=["path", "trim"], default="trim")
    ap.add_argument("--scoring", default="ksae")
    ap.add_argument("--transitions", default="clothoid")
    ap.add_argument("--params", default="", help="best.json of the driver")
    ap.add_argument("--loc", default="none", help="noise.py spec for the prediction inputs (latency ignored)")
    ap.add_argument("--models", default="none,kin,st,dt")
    ap.add_argument("--horizons", default="1,2,3,4,5,6,8,10")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    import robust
    from courses import make_course
    from driver import default_params
    from dynenv import DynEnv, default_params as dyn_defaults, load_params
    from noise import LocalizationNoise, loc_noise

    model = load_params(args.dyn_model) if args.dyn_model else dyn_defaults()
    plant, off = robust.perturbed(model, args.plant)
    env = DynEnv(plant)
    p = {**default_params(), **(json.loads(Path(args.params).read_text(encoding="utf-8"))["params"]
                                 if args.params else {})}
    course = make_course(args.track, env.vehicle, event="skidpad" if "skid" in args.track.lower() else "auto",
                         driver=args.driver, scoring=args.scoring, transitions=args.transitions)
    path = course.path(p)
    true_obs, cmds = record_run(env, course.make_driver(path, env.vehicle, p), course.make_timer(path),
                                robust.shifted(course.start_pose(path), off))
    inputs = None
    if args.loc != "none":
        cfg = replace(loc_noise(args.loc), latency_s=0.0, dropout_p=0.0)
        ln = LocalizationNoise(cfg, np.random.default_rng(0))
        inputs = [ln.estimate(o) for o in true_obs]
    hs = [int(h) for h in args.horizons.split(",")]
    res = prediction_errors(true_obs, cmds, env.vehicle, model, models=args.models.split(","), horizons=hs,
                            inputs=inputs)
    print(f"{len(true_obs)} frames, plant {args.plant}, inputs loc {args.loc}")
    for k in ("pos_m", "yaw_deg", "vy_mps", "r_dps", "alpha_f_deg"):
        print(f"\n{k} RMS vs horizon (frames): " + " ".join(f"{h:>7d}" for h in hs))
        for name, r in res.items():
            print(f"  {name:5s}" + " " * 22 + " ".join(f"{r[h][k]:7.3f}" if h in r else "      -" for h in hs))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
