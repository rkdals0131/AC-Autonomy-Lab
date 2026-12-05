"""Parametric centerline driver: speed profile from grip/accel limits + pure pursuit with cross-track damping.

The tunable parameters are listed in PARAM_SPACE; the optimizer works in a normalized [0, 1] box.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from track import Track, wrap_pi


@dataclass(frozen=True)
class ParamSpec:
    name: str
    lo: float
    hi: float
    default: float
    log: bool = False
    doc: str = ""

    def to_unit(self, v: float) -> float:
        v = min(max(v, self.lo), self.hi)
        if self.log:
            return (math.log(v) - math.log(self.lo)) / (math.log(self.hi) - math.log(self.lo))
        return (v - self.lo) / (self.hi - self.lo)

    def from_unit(self, u: float) -> float:
        u = min(max(u, 0.0), 1.0)
        if self.log:
            return math.exp(math.log(self.lo) + u * (math.log(self.hi) - math.log(self.lo)))
        return self.lo + u * (self.hi - self.lo)


PARAM_SPACE: list[ParamSpec] = [
    ParamSpec("line", 0.0, 1.0, 0.0, doc="driving line (course specific): circuit 0 = centred .. 1 = minimum "
                                         "curvature; skidpad 0 = lane centre .. 1 = tightest radius"),
    ParamSpec("a_lat", 4.0, 22.0, 8.0, doc="speed profile: lateral acceleration limit (m/s^2)"),
    ParamSpec("a_acc", 2.0, 14.0, 5.0, doc="speed profile: acceleration limit (m/s^2)"),
    ParamSpec("a_brake", 3.0, 20.0, 8.0, doc="speed profile: braking limit (m/s^2)"),
    ParamSpec("v_max", 8.0, 35.0, 18.0, doc="speed profile: top speed cap (m/s)"),
    ParamSpec("t_preview", 0.0, 1.0, 0.3, doc="speed target taken this far ahead in time (s)"),
    ParamSpec("la_min", 1.5, 6.0, 2.5, doc="pure pursuit: minimum lookahead (m)"),
    ParamSpec("la_gain", 0.05, 0.6, 0.22, doc="pure pursuit: lookahead per speed (s)"),
    ParamSpec("k_cte", 0.0, 3.0, 1.0, doc="cross-track damping gain"),
    ParamSpec("kp_speed", 0.1, 1.5, 0.4, log=True, doc="speed PI proportional gain (1/(m/s))"),
    ParamSpec("k_us", 0.0, 0.006, 0.0, doc="understeer feedforward: extra steer per lateral accel (rad/(m/s^2))"),
    ParamSpec("k_dv", 0.0, 6.0, 0.0, doc="limit governor: speed target cut (m/s) per m the car runs wide of the path "
                                         "beyond dv_band in a corner"),
    ParamSpec("dv_band", 0.0, 0.6, 0.2, doc="limit governor: running wide by less than this is tolerated (m)"),
    ParamSpec("ramp0", 0.5, 1.0, 1.0, doc="limit seeking: lateral acceleration starts at this fraction of a_lat "
                                         "and ramps to 1 over the course's ramp window (skidpad: first right lap)"),
    ParamSpec("dip0", 0.5, 1.0, 1.0, doc="speed dip after a transition (skidpad: from the crossing into the first "
                                        "left lap): lateral acceleration drops to this fraction and ramps back"),
    # limit-cornering driver (trim.py)
    ParamSpec("tr_lambda", 2.0, 15.0, 6.0, doc="trim: lateral error decays over about this distance (m)"),
    ParamSpec("tr_zeta", 0.3, 1.5, 0.8, doc="trim: damping ratio of the lateral error"),
    ParamSpec("tr_ki", 0.0, 0.06, 0.02, doc="trim: integral of lateral error into the curvature (1/(m^2 s))"),
    ParamSpec("tr_kr", 0.0, 0.15, 0.04, doc="trim: yaw-rate feedback (rad of steer per rad/s)"),
    ParamSpec("tr_preview", 0.0, 0.3, 0.08, doc="trim: path curvature taken this far ahead in time (s)"),
    ParamSpec("alpha_cap", 4.0, 10.0, 7.0, doc="trim: front slip angle above which speed is cut and steer not added "
                                              "(deg)"),
    ParamSpec("k_alpha", 0.0, 2.0, 0.3, doc="trim: speed target cut per degree of front slip above the cap (m/s)"),
    ParamSpec("rear_cap", 3.0, 12.0, 7.0, doc="trim: rear slip angle above which the throttle is cut (deg)"),
    ParamSpec("tr_off0", 0.0, 0.6, 0.0, doc="trim: outward shift of the line at the start of a transition lap (m)"),
    # straight-line launch (acceleration event)
    ParamSpec("launch_thr", 0.2, 1.0, 1.0, doc="launch: throttle at the start of the ramp"),
    ParamSpec("launch_ramp_s", 0.0, 1.5, 0.0, doc="launch: time to ramp the throttle to 1 (s)"),
    ParamSpec("tc_slip", 0.03, 0.4, 0.15, doc="traction control: target slip ratio of the driven wheels"),
    ParamSpec("tc_gain", 0.0, 20.0, 0.0, doc="traction control: throttle cut per unit slip above the target "
                                              "(0 = off)"),
    # launch staging (game): AC's automatic clutch starts its engagement ramp (~1/s) from a state left over from
    # the gear engagement, so a gear request in the same frame as the throttle launches from clutch 0 / 0.13 / 0.31
    # at random. Holding the brake in gear 1 first makes the start state deterministic (clutch 0); throttle against
    # the brake for the last launch_pre_s of the hold pre-engages the clutch (~0.5 after 0.5 s at 0.6).
    ParamSpec("launch_hold_s", 0.0, 2.0, 0.0, doc="launch: brake held in gear 1 before the launch (s, 0 = off)"),
    ParamSpec("launch_pre_s", 0.0, 0.8, 0.0, doc="launch: throttle against the brake at the end of the hold (s)"),
    ParamSpec("launch_pre_thr", 0.0, 1.0, 0.6, doc="launch: throttle during launch_pre_s"),
]
CIRCUIT_PARAMS = ["line", "a_lat", "a_acc", "a_brake", "v_max", "t_preview", "la_min", "la_gain", "k_cte",
                  "kp_speed", "k_us"]
PARAM_BY_NAME = {p.name: p for p in PARAM_SPACE}


def default_params() -> dict[str, float]:
    return {p.name: p.default for p in PARAM_SPACE}


@dataclass
class VehicleInfo:
    wheelbase_m: float = 1.55
    max_wheel_steer_rad: float = math.radians(22.34)
    gear_count: int = 1
    auto_shift: bool = False
    shift_up_rpm: float = 11500.0
    shift_down_rpm: float = 6000.0
    # footprint around base_link (rear-axle ground point) for cone-hit checks
    front_m: float = 2.1
    rear_m: float = 0.45
    half_width_m: float = 0.70

    @staticmethod
    def from_config(v: dict) -> "VehicleInfo":
        vi = VehicleInfo()
        vi.wheelbase_m = float(v.get("wheelbase_m", vi.wheelbase_m))
        if "max_wheel_steer_deg" in v:
            vi.max_wheel_steer_rad = math.radians(float(v["max_wheel_steer_deg"]))
        vi.gear_count = int(v.get("gear_count", vi.gear_count))
        vi.auto_shift = bool(v.get("auto_shift", vi.auto_shift))
        vi.shift_up_rpm = float(v.get("shift_up_rpm", vi.shift_up_rpm))
        vi.shift_down_rpm = float(v.get("shift_down_rpm", vi.shift_down_rpm))
        vi.front_m = vi.wheelbase_m + 0.55
        return vi


@dataclass
class Obs:
    t: float            # sim seconds (AC paused-sim clock in the game)
    x: float
    y: float
    yaw: float
    vx: float
    vy: float = 0.0
    yaw_rate: float = 0.0
    gear: int = 1
    rpm: float = 0.0
    # wheels FL, FR, RL, RR (None when the environment has no wheel data)
    slip_ratio: tuple | None = None
    slip_angle_deg: tuple | None = None
    wheel_load_n: tuple | None = None
    # time the state was measured (None: now, t). noise.NoisyEnv sets it for delayed / held estimates; the
    # estimator (estimator.py) uses it to know how old the state is, as a ROS stack would use the header stamp
    stamp: float | None = None
    # applied (measured) steering in command units [-1, 1], + left: the steering encoder on the real car, the game's
    # applied steering angle / steer lock, DynEnv's plant input after its actuator and delay (None: not measured)
    steer_meas: float | None = None
    vy_sd: float | None = None
    pos_sd: float | None = None

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass
class Command:
    steer: float = 0.0     # [-1, 1], + left
    throttle: float = 0.0
    brake: float = 0.0
    gear: int = -2         # -2 keep, 0 neutral, 1..N


@dataclass
class DriverState:
    hint: int | None = None
    integ: float = 0.0
    last_t: float | None = None
    proj: object = None
    v_target: float = 0.0
    stop_plan: tuple | None = None     # stop phase: (decel, margin), fixed when it starts


FC_FLOOR = 0.2   # friction-circle profile: at least this share of a_brake / a_acc stays available


def speed_profile(track, a_lat, a_acc: float, a_brake: float, v_max: float,
                  v_min: float = 3.0, friction_circle: bool = False) -> np.ndarray:
    """Speed profile: grip limit sqrt(a_lat/|k|), then braking (backward) and acceleration (forward) passes.
    Closed tracks wrap around; open routes start from v_min and end free.
    friction_circle: while cornering, braking and acceleration only get what the friction circle leaves,
    a * sqrt(1 - (v^2 |k| / a_lat)^2) (at least FC_FLOOR * a). Matters where the curvature builds up gradually
    (clothoids): without it the profile brakes late, at full a_brake, inside the turn-in."""
    k = np.abs(track.curvature)
    v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(k, 1e-6)))
    v = np.maximum(v, v_min)
    n, ds = track.n, track.seg_len
    a_lat_arr = np.broadcast_to(np.asarray(a_lat, dtype=float), (n,))

    def share(vj: float, j: int) -> float:
        if not friction_circle:
            return 1.0
        u = min(1.0, vj * vj * k[j] / max(a_lat_arr[j], 1e-6))
        return max(FC_FLOOR, math.sqrt(max(0.0, 1.0 - u * u)))

    closed = getattr(track, "closed", True)
    for _ in range(2 if closed else 1):  # twice around so the wrap-around is consistent
        for i in range(n - 1 if closed else n - 2, -1, -1):
            j = (i + 1) % n
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2.0 * a_brake * share(v[j], j) * ds[i]))
    if not closed:
        v[0] = min(v[0], v_min)
    for _ in range(2 if closed else 1):
        for i in (range(n) if closed else range(1, n)):
            j = (i - 1) % n
            v[i] = min(v[i], math.sqrt(v[j] ** 2 + 2.0 * a_acc * share(v[j], j) * ds[j]))
    return v


def stop_cap(track, prof: np.ndarray, a_brake: float) -> np.ndarray:
    """A route with a standstill target (route.stop_s, e.g. the skidpad stop area): the speed comes to zero there,
    braking at the route's stop_decel (else a_brake), and stays zero beyond. Unchanged without one."""
    s_stop = getattr(track, "stop_s", None)
    if s_stop is None:
        return prof
    a = float(getattr(track, "stop_decel", None) or a_brake)
    left = np.maximum(float(s_stop) - np.asarray(track.s, dtype=float), 0.0)
    return np.minimum(prof, np.sqrt(2.0 * a * left))


class PathDriver:
    """Follows a reference path (line.path_track) at the profile speed: pure pursuit + cross-track damping and a
    speed PI, the same structure as bridge/core/path_follower.hpp."""

    LOOKAHEAD_MAX_M = 14.0
    KI_SPEED = 0.06
    CTE_BLEND = 0.55

    def __init__(self, track: Track, vehicle: VehicleInfo, params: dict[str, float] | None = None):
        self.track = track
        self.vehicle = vehicle
        self.params = {**default_params(), **(params or {})}
        p = self.params
        self.profile = self._profile(track, p)
        self.state = DriverState()
        self.stop_mode = False

    @staticmethod
    def _profile(track, p: dict) -> np.ndarray:
        """Speed profile with the course's ramp windows: (param, s0, s1, after_only). The lateral acceleration
        limit is scaled from p[param] at s0 to 1 at s1. after_only: the slowdown must not reach back before s0
        (it starts there as a step, e.g. right after a timing line), so the part before s0 ignores the window."""
        windows = [w for w in (getattr(track, "ramp_windows", None) or []) if p.get(w[0], 1.0) < 1.0]

        def a_lat_with(ws):
            a = np.full(track.n, p["a_lat"])
            for name, s0, s1, after_only in ws:
                f = np.clip((track.s - s0) / max(s1 - s0, 1e-6), 0.0, 1.0)
                scale = p[name] + (1.0 - p[name]) * f
                if after_only:
                    scale = np.where(track.s >= s0, scale, 1.0)
                a = np.minimum(a, p["a_lat"] * scale)
            return a

        fc = bool(getattr(track, "friction_circle", False))
        prof = speed_profile(track, a_lat_with(windows), p["a_acc"], p["a_brake"], p["v_max"], friction_circle=fc)
        for w in windows:
            if w[3]:
                free = speed_profile(track, a_lat_with([x for x in windows if x is not w]), p["a_acc"], p["a_brake"],
                                     p["v_max"], friction_circle=fc)
                prof = np.where(track.s < w[1], free, prof)
        return stop_cap(track, prof, p["a_brake"])

    def reset(self) -> None:
        self.state = DriverState()
        self.stop_mode = False

    # grip for the stop phase (MpcDriver sets it from its posterior when the stop phase starts): the planned grip
    # as an acceleration (mu_eff x the model's limit, m/s^2), mu_hat, mu_sd, k; None: route.stop_decel and the
    # prior's relative sd (0.2, k 1.5)
    stop_grip: tuple[float, float, float, float] | None = None
    STOP_CREEP_MPS, STOP_CREEP_U = 3.0, 0.15

    def stop_speed(self, s: float, v: float, dpsi: float = 0.0, pos_sd: float | None = None) -> tuple[float, float]:
        """Stop phase: (speed target, upper bound of the pedal command u). Without a stop line on the route: zero
        and at least 0.6 brake. With one (route.stop_s, e.g. where the nose reaches the skidpad's last exit cone):
        no throttle (u <= 0; rolling forward below STOP_CREEP_MPS, heading along the path (dpsi: yaw - path heading),
        before the line: at most STOP_CREEP_U) and the target follows a braking curve at
        a = min(route.stop_decel, route.stop_grip_frac * planned grip acceleration) to the line minus a margin, fixed when the
        stop phase starts at speed v0: the braking distance's uncertainty at the grip in use,
        k * (sd / mu_hat) * v0^2 / (2 a) (the decel the brakes get scales with the grip), plus route.stop_pos_tol,
        plus k * pos_sd (an estimated state's position sigma along its heading, Obs.pos_sd)."""
        trk, p, st = self.track, self.params, self.state
        s_stop = getattr(trk, "stop_s", None)
        if s_stop is None:
            return 0.0, -0.6
        if getattr(st, "stop_plan", None) is None:
            a_grip, mu_hat, sd, k = self.stop_grip or (math.inf, 1.0, 0.2, 1.5)
            a = float(getattr(trk, "stop_decel", None) or p["a_brake"])
            frac = getattr(trk, "stop_grip_frac", None)
            if frac and math.isfinite(a_grip):
                a = max(min(a, float(frac) * float(a_grip)), 1.0)
            margin = (k * (sd / max(mu_hat, 0.2)) * v * v / (2.0 * a) + float(getattr(trk, "stop_pos_tol", 0.0) or 0.0)
                      + k * (float(pos_sd) if pos_sd is not None and math.isfinite(pos_sd) else 0.0))
            st.stop_plan = (a, margin)
            st.integ = 0.0          # no speed-PI memory from driving into the stop
        a, margin = st.stop_plan
        # pedal bound: no throttle while braking down to the line; below STOP_CREEP_MPS a little, so a stop line
        # that a refit moved further (more of the exit lane mapped) is approached instead of crept towards
        # (never after a spin or a stop off the route: the car must roll forward along the path, short of the line)
        creep = 0.3 < v < self.STOP_CREEP_MPS and abs(dpsi) < 0.35 and s < float(s_stop) - margin
        u_max = self.STOP_CREEP_U if creep else 0.0
        return math.sqrt(2.0 * a * max(float(s_stop) - margin - s - v * p["t_preview"], 0.0)), u_max

    def predicted_time(self) -> float:
        v = np.maximum(self.profile, 0.5)
        return float((self.track.seg_len / v).sum())

    def act(self, o: Obs) -> Command:
        p, st, trk, veh = self.params, self.state, self.track, self.vehicle
        pr = trk.project(o.x, o.y, st.hint)
        st.hint, st.proj = pr.index, pr
        v = max(o.vx, 0.0)

        # steering: pure pursuit from the rear axle + cross-track damping
        ld = min(max(p["la_min"] + p["la_gain"] * v, p["la_min"]), self.LOOKAHEAD_MAX_M)
        tx, ty = trk.point_at(pr.s + ld)
        alpha = wrap_pi(math.atan2(ty - o.y, tx - o.x) - o.yaw)
        dist = max(0.5, math.hypot(tx - o.x, ty - o.y))
        delta = math.atan2(2.0 * veh.wheelbase_m * math.sin(alpha), dist)
        delta += self.CTE_BLEND * math.atan2(-p["k_cte"] * pr.d, v + 1.5)
        if p["k_us"] > 0.0:  # understeer compensation: more steer for the lateral acceleration asked here
            delta += p["k_us"] * v * v * trk.interp(trk.curvature, pr.s + 0.5 * ld)
        steer = max(-1.0, min(1.0, delta / veh.max_wheel_steer_rad))

        # speed: profile value a little ahead (actuator/latency preview), PI to throttle/brake
        v_t, u_max = self.stop_speed(pr.s, v, wrap_pi(o.yaw - pr.heading), o.pos_sd) if self.stop_mode else (
            trk.interp(self.profile, pr.s + v * p["t_preview"]), 1.0)
        if p["k_dv"] > 0.0 and not self.stop_mode:
            k_here = trk.interp(trk.curvature, pr.s)
            if abs(k_here) > 1e-3:  # running wide in a corner: the car is past its grip at this speed
                e_out = -math.copysign(1.0, k_here) * pr.d
                v_t = max(v_t - p["k_dv"] * max(0.0, e_out - p["dv_band"]), 0.5 * v_t)
        st.v_target = v_t
        dt = 0.0 if st.last_t is None else o.t - st.last_t
        st.last_t = o.t
        err = v_t - v
        if 0.0 < dt < 0.2:
            # stop phase: no positive integral (it held the brake off past the line after a slow approach)
            st.integ = min(max(st.integ + err * dt, -4.0), 0.0 if self.stop_mode else 4.0)
        u = p["kp_speed"] * err + self.KI_SPEED * st.integ
        u = min(u, u_max)
        throttle, brake = (min(u, 1.0), 0.0) if u >= 0.0 else (0.0, min(-u, 1.0))

        gear = -2
        want_motion = v_t > 0.2
        if veh.auto_shift and veh.gear_count > 1:
            if o.gear <= 0 and want_motion:
                gear = 1
            elif 1 <= o.gear < veh.gear_count and o.rpm >= veh.shift_up_rpm:
                gear = o.gear + 1
            elif o.gear > 1 and 100.0 < o.rpm <= veh.shift_down_rpm:
                gear = o.gear - 1
        elif o.gear <= 0 and want_motion:
            gear = 1
        return Command(steer=steer, throttle=throttle, brake=brake, gear=gear)


def params_from_unit(u: np.ndarray, names: list[str], base: dict[str, float] | None = None) -> dict[str, float]:
    out = dict(base or default_params())
    for ui, n in zip(u, names):
        out[n] = PARAM_BY_NAME[n].from_unit(float(ui))
    return out


def unit_from_params(params: dict[str, float], names: list[str]) -> np.ndarray:
    return np.array([PARAM_BY_NAME[n].to_unit(params[n]) for n in names], dtype=float)
