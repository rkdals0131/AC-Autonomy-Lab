"""Actuator layer: the steering motor / EPS and the pedal actuators of a real car, modelled OUTSIDE the game.

Assetto Corsa's own steering is nearly ideal (1 frame transport delay, a ~1 frame compliance lag while moving, no
rate limit; docs/12), and so are its pedals. A real driverless car is not: the steering actuator has a transport
delay, a 1st/2nd-order position loop, a rate limit that drops with load (aligning torque grows with speed and
lateral force; dry-park torque at standstill), backlash and a deadband; the pedals have motor / hydraulic lag and
rate limits. This module models that chain on the NORMALIZED commands (steer [-1, 1], throttle / brake [0, 1], the
game's units), so the same model sits in front of the game, in front of DynEnv, inside DynEnv (an optional
`actuator` block of the model JSON) and in the MPC's input bounds. docs/14_actuators.md.

    cmd (steer, throttle, brake)  ->  Actuator.step()  ->  applied (steer, throttle, brake)  ->  plant (game / DynEnv)

Steering channel (per frame, sub-stepped):
    u_d = u_cmd delayed by round(delay_s / frame_dt) frames
    e   = u_d - x,  deadband: e <- sign(e) max(|e| - deadzone, 0)
    model 'none':          x <- x + e                        (only the rate limit acts)
          'first_order':   x <- x + (1 - exp(-h / tau_s)) e
          'second_order':  xd <- xd + h (wn^2 e - 2 zeta wn xd),  x <- x + h xd   (semi-implicit)
    rate limit |dx/dt| <= rate_max * frac(v, ay),
        frac = max(min_frac, table(|v|) * (1 - k_v |v| - k_ay |ay|))     (rate_derate block; no block: frac = 1)
    |x| <= limit;  backlash (total play b): y <- clip(y, x - b/2, x + b/2);  output y.
Pedal channels (throttle, brake): delay, first order (tau_s), rate limits rate_up / rate_down (1/s), clip [0, 1].
Every channel starts at its first command (no start transient). Zero / absent parameters switch a stage off; an
empty block is the identity, and Actuator.apply() then returns the command object itself (bit for bit).

All banks are batched (n cars, like dynenv.State(n)); parameters may be scalars or (n,) arrays (the identification
grid search runs one parameter set per column).

Vehicle profile (`laplab-vehicle-profile/1`, JSON): {"format", "name", "notes", "frame_dt", "actuator": {"steer",
"throttle", "brake"}, "dr": {"<channel>.<param>[.<sub>]": {"scale"|"add"|"range": [lo, hi], "log": bool}}}.
Consumers: ActuatedDriver (bench / drive / robust candidates with act_profile=<json>), DynEnv (attach() puts the
block into a model), mpc_limits() (ddelta_max / dfx_max for the NMPC), trim_steer_rate() (TrimDriver
tr_steer_rate), sample_profile() (domain randomization), identify_* (real-car identification from logs).

CLI:
    pixi run python apps/laplab/actuator.py show docs/profiles/fs_eps_example.json [--model <dyn model.json>]
    pixi run python apps/laplab/actuator.py ident --npz <bag npz ...> --model <dyn model.json> --out prof.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from driver import Command  # noqa: E402

PROFILE_FORMAT = "laplab-vehicle-profile/1"
FRAME_DT = 1.0 / 60.0
CHANNELS = ("steer", "throttle", "brake")
STEER_MODELS = ("none", "first_order", "second_order")
STEER_KEYS = {"delay_s", "model", "tau_s", "wn_rad_s", "zeta", "rate_max", "rate_derate", "backlash", "deadzone",
              "limit", "notes"}
DERATE_KEYS = {"k_v", "k_ay", "min_frac", "v_knots", "v_scale", "notes"}
PEDAL_KEYS = {"delay_s", "tau_s", "rate_up", "rate_down", "notes"}
PROFILE_KEYS = {"format", "name", "notes", "frame_dt", "actuator", "dr", "sampled_from", "source"}
DR_OPS = ("scale", "add", "range")


# ============================================================================ validation / IO
def _num(x, what: str, lo: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: not a number ({x!r})") from None
    if not math.isfinite(v) or v < lo:
        raise ValueError(f"{what}: must be a finite number >= {lo:g} ({x!r})")
    return v


def validate_block(block: dict | None) -> dict:
    """Checks an actuator block ({"steer": {...}, "throttle": {...}, "brake": {...}}); returns it. Unknown keys are
    errors (typos would otherwise silently mean 'off')."""
    if block is None:
        return {}
    if not isinstance(block, dict):
        raise ValueError("actuator block must be an object")
    bad = set(block) - set(CHANNELS) - {"notes"}
    if bad:
        raise ValueError(f"actuator: unknown channels {sorted(bad)} (have {', '.join(CHANNELS)})")
    st = block.get("steer")
    if st:
        bad = set(st) - STEER_KEYS
        if bad:
            raise ValueError(f"actuator.steer: unknown keys {sorted(bad)}")
        m = st.get("model", "none")
        if m not in STEER_MODELS:
            raise ValueError(f"actuator.steer.model must be one of {STEER_MODELS}: {m!r}")
        for k in ("delay_s", "tau_s", "wn_rad_s", "zeta", "rate_max", "backlash", "deadzone"):
            if k in st and st[k] is not None:
                _num(st[k], f"actuator.steer.{k}")
        if m == "first_order" and _num(st.get("tau_s", 0.0), "actuator.steer.tau_s") <= 0.0:
            raise ValueError("actuator.steer: model first_order needs tau_s > 0")
        if m == "second_order":
            if _num(st.get("wn_rad_s", 0.0), "actuator.steer.wn_rad_s") <= 0.0:
                raise ValueError("actuator.steer: model second_order needs wn_rad_s > 0")
            if _num(st.get("zeta", 1.0), "actuator.steer.zeta") <= 0.0:
                raise ValueError("actuator.steer: model second_order needs zeta > 0")
        if "limit" in st and not (0.0 < _num(st["limit"], "actuator.steer.limit") <= 1.0):
            raise ValueError("actuator.steer.limit must be in (0, 1]")
        dr = st.get("rate_derate")
        if dr:
            bad = set(dr) - DERATE_KEYS
            if bad:
                raise ValueError(f"actuator.steer.rate_derate: unknown keys {sorted(bad)}")
            for k in ("k_v", "k_ay"):
                _num(dr.get(k, 0.0), f"actuator.steer.rate_derate.{k}")
            mf = _num(dr.get("min_frac", 0.2), "actuator.steer.rate_derate.min_frac")
            if not 0.0 < mf <= 1.0:
                raise ValueError("actuator.steer.rate_derate.min_frac must be in (0, 1]")
            vk, vs = dr.get("v_knots"), dr.get("v_scale")
            if (vk is None) != (vs is None):
                raise ValueError("actuator.steer.rate_derate: v_knots and v_scale go together")
            if vk is not None:
                vk, vs = np.asarray(vk, float), np.asarray(vs, float)
                if vk.ndim != 1 or vk.shape != vs.shape or len(vk) < 2 or np.any(np.diff(vk) <= 0) \
                        or np.any(vs <= 0) or not np.all(np.isfinite(vs)):
                    raise ValueError("actuator.steer.rate_derate: v_knots increasing, v_scale > 0, same length >= 2")
    for ch in ("throttle", "brake"):
        pb = block.get(ch)
        if pb:
            bad = set(pb) - PEDAL_KEYS
            if bad:
                raise ValueError(f"actuator.{ch}: unknown keys {sorted(bad)}")
            for k in ("delay_s", "tau_s", "rate_up", "rate_down"):
                if k in pb and pb[k] is not None:
                    _num(pb[k], f"actuator.{ch}.{k}")
    return block


def validate_profile(p: dict) -> dict:
    if not isinstance(p, dict) or p.get("format") != PROFILE_FORMAT:
        raise ValueError(f"not a {PROFILE_FORMAT} profile")
    bad = set(p) - PROFILE_KEYS
    if bad:
        raise ValueError(f"profile: unknown keys {sorted(bad)}")
    if "frame_dt" in p:
        if _num(p["frame_dt"], "frame_dt") <= 0.0:
            raise ValueError("frame_dt must be > 0")
    validate_block(p.get("actuator") or {})
    for key, spec in (p.get("dr") or {}).items():
        _dr_target(p.get("actuator") or {}, key)          # the parameter must exist in the schema
        if not isinstance(spec, dict):
            raise ValueError(f"dr.{key}: must be an object")
        ops = [o for o in DR_OPS if o in spec]
        if len(ops) != 1 or set(spec) - set(DR_OPS) - {"log", "notes"}:
            raise ValueError(f"dr.{key}: exactly one of {DR_OPS} (+ optional log)")
        lo, hi = (float(v) for v in spec[ops[0]])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ValueError(f"dr.{key}: [lo, hi] with lo <= hi")
        if spec.get("log") and (lo <= 0.0 or ops[0] == "add"):
            raise ValueError(f"dr.{key}: log sampling needs scale/range with lo > 0")
    return p


def load_profile(path: str | Path) -> dict:
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        return validate_profile(p)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def as_block(profile_or_block) -> dict:
    """The actuator block of a profile (or a block passed as is; None -> {})."""
    if not profile_or_block:
        return {}
    if isinstance(profile_or_block, (str, Path)):
        profile_or_block = load_profile(profile_or_block)
    if profile_or_block.get("format") == PROFILE_FORMAT:
        return profile_or_block.get("actuator") or {}
    return validate_block(profile_or_block)


def frame_dt_of(profile: dict | None, default: float = FRAME_DT) -> float:
    return float((profile or {}).get("frame_dt", default) or default)


def steer_active(st: dict | None) -> bool:
    if not st:
        return False
    m = st.get("model", "none")
    return bool(float(st.get("delay_s", 0.0) or 0.0) > 0.0 or m != "none"
                or float(st.get("rate_max", 0.0) or 0.0) > 0.0 or float(st.get("backlash", 0.0) or 0.0) > 0.0
                or float(st.get("deadzone", 0.0) or 0.0) > 0.0 or float(st.get("limit", 1.0) or 1.0) < 1.0)


def pedal_active(pb: dict | None) -> bool:
    if not pb:
        return False
    return any(float(pb.get(k, 0.0) or 0.0) > 0.0 for k in ("delay_s", "tau_s", "rate_up", "rate_down"))


def is_identity(profile_or_block) -> bool:
    b = as_block(profile_or_block)
    return not (steer_active(b.get("steer")) or pedal_active(b.get("throttle")) or pedal_active(b.get("brake")))


# ============================================================================ banks
def _arr(x, n: int, default: float = 0.0) -> np.ndarray:
    x = default if x is None else x
    return np.broadcast_to(np.asarray(x, float), (n,)).astype(float).copy()


class Delay:
    """Per-column dead time in frames (ring buffer); filled with the first input on first use."""

    def __init__(self, frames, n: int):
        self.n = n
        self.d = np.broadcast_to(np.asarray(frames, int), (n,)).copy()
        self.D = int(self.d.max()) if n else 0
        self.cols = np.arange(n)
        self.reset()

    def reset(self) -> None:
        self.buf = None
        self.k = 0

    def __call__(self, u: np.ndarray) -> np.ndarray:
        if self.D == 0:
            return u
        if self.buf is None:
            self.buf = np.repeat(u[None, :], self.D + 1, axis=0)
            self.k = 0
        self.k = (self.k + 1) % (self.D + 1)
        self.buf[self.k] = u
        return self.buf[(self.k - self.d) % (self.D + 1), self.cols]


def delay_frames(delay_s, dt: float):
    return np.rint(np.asarray(delay_s, float) / dt).astype(int)


class SteerBank:
    """Steering actuator for n cars / parameter sets (see the module docstring)."""
    H_MAX_WN = 0.15          # sub-step so that wn * h <= this (semi-implicit Euler well inside its stable range)

    def __init__(self, st: dict, n: int = 1, dt: float = FRAME_DT):
        self.n, self.dt = n, float(dt)
        model = st.get("model", "none")
        order = {"none": 0, "first_order": 1, "second_order": 2}
        self.order = np.broadcast_to(np.asarray(st.get("order", order.get(model, 0)), int), (n,)).copy()
        self.tau = _arr(st.get("tau_s"), n)
        self.wn = _arr(st.get("wn_rad_s"), n)
        self.zeta = _arr(st.get("zeta"), n, 1.0)
        r = _arr(st.get("rate_max"), n)
        self.rate = np.where(r > 0.0, r, np.inf)
        dr = st.get("rate_derate") or {}
        self.k_v = _arr(dr.get("k_v"), n)
        self.k_ay = _arr(dr.get("k_ay"), n)
        self.min_frac = _arr(dr.get("min_frac"), n, 0.2)
        self.v_knots = np.asarray(dr["v_knots"], float) if dr.get("v_knots") is not None else None
        self.v_scale = np.asarray(dr["v_scale"], float) if dr.get("v_scale") is not None else None
        self.derate = bool(dr) and bool(np.any(self.k_v) or np.any(self.k_ay) or self.v_knots is not None)
        self.backlash = _arr(st.get("backlash"), n)
        self.dz = _arr(st.get("deadzone"), n)
        self.dz_on = bool(np.any(self.dz > 0.0))
        self.limit = _arr(st.get("limit"), n, 1.0)
        self.delay = Delay(delay_frames(_arr(st.get("delay_s"), n), self.dt), n)
        wmax = float(np.max(np.where(self.order == 2, self.wn, 0.0))) if n else 0.0
        self.nsub = max(2, int(math.ceil(wmax * self.dt / self.H_MAX_WN)))
        self.reset()

    def reset(self) -> None:
        self.x = self.xd = self.y = None
        self.delay.reset()

    def rate_at(self, v=0.0, ay=0.0) -> np.ndarray:
        """Rate limit (normalized steer per second) at speed v (m/s) and lateral acceleration ay (m/s^2)."""
        if not self.derate:
            return self.rate
        v = np.abs(np.broadcast_to(np.asarray(v, float), (self.n,)))
        ay = np.abs(np.broadcast_to(np.asarray(ay, float), (self.n,)))
        f = 1.0 - self.k_v * v - self.k_ay * ay
        if self.v_knots is not None:
            f = f * np.interp(v, self.v_knots, self.v_scale)
        return self.rate * np.maximum(f, self.min_frac)

    def step(self, u, v=0.0, ay=0.0, dt: float | None = None) -> np.ndarray:
        dt = self.dt if dt is None else float(dt)
        ud = self.delay(np.broadcast_to(np.asarray(u, float), (self.n,)).astype(float))
        if self.x is None:
            self.x, self.xd, self.y = ud.copy(), np.zeros(self.n), ud.copy()
        R = self.rate_at(v, ay)
        h = dt / self.nsub
        a1 = np.where(self.tau > 0.0, -np.expm1(-h / np.maximum(self.tau, 1e-9)), 1.0)
        o1, o2 = self.order == 1, self.order == 2
        x, xd = self.x, self.xd
        for _ in range(self.nsub):
            e = ud - x
            if self.dz_on:
                e = np.sign(e) * np.maximum(np.abs(e) - self.dz, 0.0)
            xd2 = np.clip(xd + h * (self.wn * self.wn * e - 2.0 * self.zeta * self.wn * xd), -R, R)
            dx = np.where(o2, h * xd2, np.where(o1, a1 * e, e))
            dx = np.clip(dx, -R * h, R * h)
            xn = np.clip(x + dx, -self.limit, self.limit)
            xd = np.where(o2, np.where(xn != x + dx, 0.0, xd2), dx / h)
            x = xn
        self.x, self.xd = x, xd
        half = 0.5 * self.backlash
        self.y = np.clip(self.y, x - half, x + half)
        return self.y.copy()


class PedalBank:
    """Pedal actuator (throttle or brake) for n cars / parameter sets: delay, first order, rate limits, [0, 1]."""

    def __init__(self, pb: dict, n: int = 1, dt: float = FRAME_DT):
        self.n, self.dt = n, float(dt)
        self.tau = _arr(pb.get("tau_s"), n)
        up, dn = _arr(pb.get("rate_up"), n), _arr(pb.get("rate_down"), n)
        self.up = np.where(up > 0.0, up, np.inf)
        self.dn = np.where(dn > 0.0, dn, np.inf)
        self.delay = Delay(delay_frames(_arr(pb.get("delay_s"), n), self.dt), n)
        self.reset()

    def reset(self) -> None:
        self.y = None
        self.delay.reset()

    def step(self, u, dt: float | None = None) -> np.ndarray:
        dt = self.dt if dt is None else float(dt)
        ud = self.delay(np.broadcast_to(np.asarray(u, float), (self.n,)).astype(float))
        if self.y is None:
            self.y = np.clip(ud, 0.0, 1.0)
        a = np.where(self.tau > 0.0, -np.expm1(-dt / np.maximum(self.tau, 1e-9)), 1.0)
        dy = np.clip(a * (ud - self.y), -self.dn * dt, self.up * dt)
        self.y = np.clip(self.y + dy, 0.0, 1.0)
        return self.y.copy()


class Actuator:
    """The whole actuator (steer + throttle + brake) for n cars. block: an actuator block or a profile (None or an
    identity block: no stage at all, step() / apply() return their inputs)."""

    def __init__(self, block=None, n: int = 1, dt: float | None = None):
        prof = block if isinstance(block, dict) and block.get("format") == PROFILE_FORMAT else None
        self.block = validate_block(as_block(block))
        self.n = int(n)
        self.dt = float(dt) if dt is not None else frame_dt_of(prof)
        b = self.block
        self.steer = SteerBank(b["steer"], n, self.dt) if steer_active(b.get("steer")) else None
        self.thr = PedalBank(b["throttle"], n, self.dt) if pedal_active(b.get("throttle")) else None
        self.brk = PedalBank(b["brake"], n, self.dt) if pedal_active(b.get("brake")) else None

    @property
    def identity(self) -> bool:
        return self.steer is None and self.thr is None and self.brk is None

    def reset(self) -> None:
        for c in (self.steer, self.thr, self.brk):
            if c is not None:
                c.reset()

    def rate_at(self, v=0.0, ay=0.0) -> np.ndarray:
        return self.steer.rate_at(v, ay) if self.steer is not None else np.full(self.n, np.inf)

    def step(self, steer, thr, brk, v=0.0, ay=0.0, dt: float | None = None):
        """Commanded -> applied (arrays (n,) or scalars). Channels without a stage pass through unchanged."""
        s = self.steer.step(steer, v, ay, dt) if self.steer is not None else steer
        t = self.thr.step(thr, dt) if self.thr is not None else thr
        b = self.brk.step(brk, dt) if self.brk is not None else brk
        return s, t, b

    def apply(self, cmd: Command, v: float = 0.0, ay: float = 0.0, dt: float | None = None) -> Command:
        """One car (n = 1): the applied Command (the same object when there is no stage)."""
        if self.identity:
            return cmd
        s, t, b = self.step(float(cmd.steer), float(cmd.throttle), float(cmd.brake), v, ay, dt)
        return Command(steer=float(np.asarray(s).reshape(-1)[0]), throttle=float(np.asarray(t).reshape(-1)[0]),
                       brake=float(np.asarray(b).reshape(-1)[0]), gear=cmd.gear)


# ============================================================================ the virtual actuator in a driver stack
class ActuatedDriver:
    """Driver wrapper: the inner driver's command goes through the profile's actuator before it reaches the plant
    (the game or DynEnv), identically everywhere bench.driver_stack builds the candidate (bench, robust, drive.py:
    DynEnv and the game). This is "the real car's actuator"; the plant's own (game / DynEnv model) stays as is.

    The load-dependent rate uses the observation the stack receives (v = vx, ay = vx * yaw_rate): the true state in
    the game and in noise-free conditions. The executed (post-actuator) command is what the harness records as the
    command; the commanded one is in the log (act_cmd_steer / act_cmd_throttle / act_cmd_brake, act_rate).
    Inner drivers (through the usual wrappers) that define set_actuator(profile) are told the profile once (the MPC
    can take its input bounds from it). Other attributes pass through to the inner driver (est, last_seen, ...)."""

    def __init__(self, inner, profile: dict, source: str = ""):
        self.inner = inner
        self.profile = profile
        self.source = source
        self.frame_dt = frame_dt_of(profile)
        self.actuator = Actuator(profile, 1, self.frame_dt)
        notify_actuator(inner, profile)
        self._log: dict = {}
        self._reset_stats()

    def __getattr__(self, name):
        if name in ("inner", "__setstate__", "__getstate__"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    @property
    def stop_mode(self):
        return getattr(self.inner, "stop_mode", False)

    @stop_mode.setter
    def stop_mode(self, v):
        self.inner.stop_mode = v

    def _reset_stats(self) -> None:
        self.last_t = None
        self.last_cmd = None
        self.st = {"frames": 0, "e2": 0.0, "e_max": 0.0, "sat": 0}

    def reset(self) -> None:
        self.inner.reset()
        self.actuator.reset()
        self._reset_stats()
        self._log = {}

    def predicted_time(self) -> float:
        f = getattr(self.inner, "predicted_time", None)
        return f() if callable(f) else float("nan")

    @property
    def log(self) -> dict:
        out = dict(getattr(self.inner, "log", None) or {})
        out.update(self._log)
        return out

    def act(self, o) -> Command:
        c = self.inner.act(o)
        dt = self.frame_dt
        if self.last_t is not None:
            gap = o.t - self.last_t
            if gap > 1.5 * self.frame_dt:          # skipped frames (game): integrate over the real gap
                dt = min(gap, 0.1)
        ay = float(o.vx) * float(o.yaw_rate)
        out = self.actuator.apply(c, v=float(o.vx), ay=ay, dt=dt)
        rate = float(self.actuator.rate_at(o.vx, ay)[0])
        e = float(c.steer) - float(out.steer)
        st = self.st
        st["frames"] += 1
        st["e2"] += e * e
        st["e_max"] = max(st["e_max"], abs(e))
        if self.last_cmd is not None and math.isfinite(rate) and abs(c.steer - self.last_cmd) > rate * dt * 1.0001:
            st["sat"] += 1
        self.last_t, self.last_cmd = o.t, float(c.steer)
        self._log = {"act_cmd_steer": float(c.steer), "act_cmd_throttle": float(c.throttle),
                     "act_cmd_brake": float(c.brake), "act_rate": rate if math.isfinite(rate) else float("nan")}
        return out

    def act_summary(self) -> dict:
        st = self.st
        n = max(st["frames"], 1)
        return {"profile": self.profile.get("name", ""), "source": self.source, "frames": st["frames"],
                "steer_lag_rms": round(math.sqrt(st["e2"] / n), 4), "steer_lag_max": round(st["e_max"], 4),
                "rate_sat_share": round(st["sat"] / n, 4)}


def notify_actuator(drv, profile: dict) -> int:
    """Calls set_actuator(profile) on every driver in the wrapper chain that defines it; returns how many."""
    k, seen = 0, set()
    while drv is not None and id(drv) not in seen:
        seen.add(id(drv))
        f = getattr(type(drv), "set_actuator", None)
        if callable(f):
            f(drv, profile)
            k += 1
        d = vars(drv) if hasattr(drv, "__dict__") else {}
        drv = d.get("inner") or d.get("d") or d.get("primary")
    return k


def bypass_plant_block(env) -> dict:
    """With an act_profile candidate, the profile IS the car's actuator: a DynEnv whose model carries its own
    `actuator` block (the plant's) has that block switched off, so the actuator is applied exactly once. Walks
    env wrappers (.env). Returns {"plant_block": "bypassed" | "none"}."""
    e, seen = env, set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        d = vars(e) if hasattr(e, "__dict__") else {}
        if "actuator" in d and type(e).__name__ == "DynEnv":
            if d["actuator"] is not None:
                e.actuator = None
                return {"plant_block": "bypassed"}
            return {"plant_block": "none"}
        e = d.get("env")
    return {"plant_block": "none"}


def profile_meta(path: str) -> dict | None:
    """What a results / frame-log meta records about a candidate's act_profile (None without one)."""
    if not path:
        return None
    p = load_profile(path)
    return {"path": str(path), "name": p.get("name", ""), "frame_dt": frame_dt_of(p), "actuator": p.get("actuator")}


# ============================================================================ DynEnv model block, DR
def attach(model_params: dict, profile_or_block) -> dict:
    """A copy of a DynEnv model with the actuator block (the plant's actuator; DynEnv applies it to every command
    before its own transport delay). An identity / empty block removes it."""
    m = copy.deepcopy(model_params)
    b = copy.deepcopy(as_block(profile_or_block))
    if is_identity(b):
        m.pop("actuator", None)
    else:
        m["actuator"] = b
    return m


def _dr_target(block: dict, key: str) -> tuple[dict, str]:
    parts = key.split(".")
    if parts[0] not in CHANNELS or len(parts) not in (2, 3):
        raise ValueError(f"dr key '{key}': <channel>.<param> or steer.rate_derate.<param>")
    ok = STEER_KEYS if parts[0] == "steer" else PEDAL_KEYS
    if len(parts) == 3:
        if parts[0] != "steer" or parts[1] != "rate_derate" or parts[2] not in DERATE_KEYS - {"v_knots", "v_scale"}:
            raise ValueError(f"dr key '{key}': unknown parameter")
        return block.setdefault("steer", {}).setdefault("rate_derate", {}), parts[2]
    if parts[1] not in ok - {"model", "rate_derate", "notes"}:
        raise ValueError(f"dr key '{key}': unknown parameter")
    return block.setdefault(parts[0], {}), parts[1]


def sample_profile(profile: dict, rng: np.random.Generator) -> dict:
    """One domain-randomization draw: a copy of the profile with every `dr` entry applied (scale: x factor, add:
    + offset, range: replaced; log: log-uniform), clipped to valid values; `dr` removed, the draw recorded in
    `sampled_from`. Deterministic in rng; entries are drawn in sorted key order."""
    p = copy.deepcopy(profile)
    dr = p.pop("dr", None) or {}
    blk = p.setdefault("actuator", {})
    draw = {}
    for key in sorted(dr):
        spec = dr[key]
        op = next(o for o in DR_OPS if o in spec)
        lo, hi = (float(v) for v in spec[op])
        u = math.exp(rng.uniform(math.log(lo), math.log(hi))) if spec.get("log") else float(rng.uniform(lo, hi))
        tgt, name = _dr_target(blk, key)
        default = 1.0 if name in ("zeta", "limit") else (0.2 if name == "min_frac" else 0.0)
        cur = float(tgt.get(name, default) or default)
        val = cur * u if op == "scale" else cur + u if op == "add" else u
        if name in ("limit", "min_frac"):
            val = min(max(val, 1e-3), 1.0)
        val = max(val, 0.0)
        tgt[name] = val
        draw[key] = round(val, 6)
    p["sampled_from"] = {"name": profile.get("name", ""), "draw": draw}
    return validate_profile(p)


def dr_ranges(profile: dict) -> dict:
    return copy.deepcopy(profile.get("dr") or {})


# ============================================================================ consumers: MPC, trim
def steer_rate(profile_or_block, v: float = 0.0, ay: float = 0.0) -> float:
    """Steering rate limit (normalized steer / s) at (v, ay); inf without one."""
    b = as_block(profile_or_block)
    if not steer_active(b.get("steer")):
        return math.inf
    return float(SteerBank(b["steer"], 1).rate_at(v, ay)[0])


def steer_slope(model_params: dict, u_range: float = 1.0) -> tuple[float, float]:
    """(smallest, at-centre) slope of the mean front wheel angle over |u| <= u_range, rad per unit command. The
    mean of FL and FR of dynenv's map: delta(u) = a1 u + a3 u^3 (the Ackermann term a2 cancels), as the MPC's
    model_st.StParams.steer_delta."""
    a = model_params["steering"]["poly_fl"]
    a1, a3 = float(a[0]), float(a[2])
    u = np.linspace(0.0, max(0.0, min(1.0, u_range)), 201)
    s = np.abs(a1 + 3.0 * a3 * u * u)
    return float(s.min()), abs(a1)


def mpc_limits(profile, model_params: dict, v: float = 0.0, ay: float = 0.0, u_range: float = 1.0,
               margin: float = 1.0) -> dict:
    """Input-rate bounds for the NMPC (apps/laplab/mpc/ocp.py OcpConfig.ddelta_max / dfx_max) from a profile:
    - ddelta_max (rad/s of the mean front wheel angle) = margin x steer rate(v, ay) x the smallest slope of the
      model's steering map over |u| <= u_range (conservative: never more than the actuator can deliver);
    - dfx_max (N/s of the total longitudinal tyre force) = margin x min(throttle rate x full-throttle drive force
      at v, brake rate x full brake force), each rate the slower of up / down;
    - the actuator's dead times in frames (to add to the MPC's own input delay) and its bandwidth.
    None for a bound the profile does not limit (keep the solver's own value)."""
    from dynenv import DynModel
    b = as_block(profile)
    dt = frame_dt_of(profile if isinstance(profile, dict) else None)
    r = steer_rate(b, v, ay)
    smin, s0 = steer_slope(model_params, u_range)
    ddelta = margin * r * smin if math.isfinite(r) else None
    dm = DynModel(model_params)
    tf, tr = dm.drive_torques(np.array([1.0]), np.array([max(float(v), 0.0)]), np.array([True]))
    f_drive = float((2.0 * tf[0] + tr[0]) / dm.R)
    f_brake = float(2.0 * (dm.tb[0] + dm.tb[2]) / dm.R)
    rates = []
    for ch, f in (("throttle", f_drive), ("brake", f_brake)):
        pb = b.get(ch) or {}
        rr = [float(pb.get(k, 0.0) or 0.0) for k in ("rate_up", "rate_down")]
        rr = [x for x in rr if x > 0.0]
        if rr:
            rates.append(min(rr) * f)
    dfx = margin * min(rates) if rates else None
    st = b.get("steer") or {}
    pd = [int(round(float((b.get(ch) or {}).get("delay_s", 0.0) or 0.0) / dt)) for ch in ("throttle", "brake")]
    bw = None
    if st.get("model") == "second_order":
        bw = float(st.get("wn_rad_s", 0.0))
    elif st.get("model") == "first_order" and float(st.get("tau_s", 0.0) or 0.0) > 0.0:
        bw = 1.0 / float(st["tau_s"])
    return {"ddelta_max": ddelta, "dfx_max": dfx, "steer_rate": r if math.isfinite(r) else None,
            "steer_slope_min": smin, "steer_slope_0": s0,
            "steer_delay_frames": int(round(float(st.get("delay_s", 0.0) or 0.0) / dt)),
            "pedal_delay_frames": max(pd), "steer_bw_rad_s": bw, "f_drive_n": f_drive, "f_brake_n": f_brake,
            "v": float(v), "ay": float(ay), "margin": margin}


def trim_steer_rate(profile, v: float = 0.0, ay: float = 0.0, margin: float = 0.9) -> float:
    """TrimDriver's tr_steer_rate (normalized steer / s) for a profile: margin x the rate limit at (v, ay); 0 (off)
    when the profile has no steering rate limit."""
    r = steer_rate(profile, v, ay)
    return round(margin * r, 4) if math.isfinite(r) else 0.0


# ============================================================================ identification (real car / game logs)
def _segments(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _sim_bank(make, segs, u_cmd, v, ay, dt, pedal: bool) -> np.ndarray:
    """Simulated output (N, n) of a bank over the segments (state reset per segment)."""
    first = make()
    out = np.full((len(u_cmd), first.n), np.nan)
    for i0, i1 in segs:
        bank = make()
        for k in range(i0, i1):
            out[k] = bank.step(u_cmd[k], dt) if pedal else bank.step(u_cmd[k], v[k], ay[k], dt)
    return out


def identify_channel(u_cmd, u_meas, dt: float = FRAME_DT, v=None, ay=None, mask=None, channel: str = "steer",
                     order: int = 1, delays=range(0, 7), taus=(0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15),
                     wns=(8.0, 12.0, 18.0, 25.0, 35.0, 50.0, 70.0), zetas=(0.5, 0.7, 0.9, 1.1),
                     backlash=(0.0, 0.002, 0.005, 0.01), min_seg: int = 30) -> dict:
    """Grid fit of one channel from logs: commanded vs measured (both normalized; frames at dt). Every parameter
    set of the grid runs as one column of a bank (batched), the best RMS wins. The rate limit candidates come from
    the data (high percentiles of the measured rate; inf = none), so a log without a saturated ramp identifies no
    rate limit. Steering also gets a load model of the rate from the saturated segments (see identify_rate_load).
    Returns the channel block (profile schema) and the fit diagnostics (keys starting with '_')."""
    u_cmd, u_meas = np.asarray(u_cmd, float), np.asarray(u_meas, float)
    n = len(u_cmd)
    v = np.zeros(n) if v is None else np.asarray(v, float)
    ay = np.zeros(n) if ay is None else np.asarray(ay, float)
    ok = np.isfinite(u_cmd) & np.isfinite(u_meas) & (np.ones(n, bool) if mask is None else np.asarray(mask, bool))
    segs = _segments(ok, min_seg)
    if not segs:
        raise ValueError("identify: no usable segment")
    dm = np.concatenate([np.abs(np.diff(u_meas[a:b])) / dt for a, b in segs])
    r_hi = float(np.percentile(dm, 99.5)) if len(dm) else 0.0
    rates = [0.0] + ([r_hi * f for f in (0.9, 1.0, 1.1, 1.25)] if r_hi > 1e-6 else [])
    pedal = channel != "steer"
    grid = []
    dyn = [{"tau_s": t} for t in taus] if (order == 1 or pedal) else [{"wn_rad_s": w, "zeta": z} for w in wns
                                                                      for z in zetas]
    for d in delays:
        for r in rates:
            for g in dyn:
                for bl in ((0.0,) if pedal else backlash):
                    grid.append({"delay_s": d * dt, "rate": r, "bl": bl, **g})
    cols = {k: np.array([gi.get(k, 0.0) for gi in grid]) for k in ("delay_s", "rate", "bl", "tau_s", "wn_rad_s",
                                                                     "zeta")}
    m = len(grid)
    if pedal:
        def make():
            return PedalBank({"delay_s": cols["delay_s"], "tau_s": cols["tau_s"], "rate_up": cols["rate"],
                              "rate_down": cols["rate"]}, m, dt)
    else:
        mdl = 1 if order == 1 else 2

        def make():
            return SteerBank({"delay_s": cols["delay_s"], "order": np.where(
                (cols["tau_s"] > 0) | (mdl == 2), mdl, 0), "tau_s": cols["tau_s"], "wn_rad_s": cols["wn_rad_s"],
                "zeta": np.where(cols["zeta"] > 0, cols["zeta"], 1.0), "rate_max": cols["rate"],
                "backlash": cols["bl"]}, m, dt)
    sim = _sim_bank(make, segs, u_cmd, v, ay, dt, pedal)
    use = np.zeros(n, bool)
    for a, b in segs:
        use[a + max(delays) + 1:b] = True
    err = sim[use] - u_meas[use][:, None]
    rms = np.sqrt(np.mean(err * err, axis=0))
    i = int(np.argmin(rms))
    g = grid[i]
    if pedal:
        blk = {"delay_s": round(g["delay_s"], 5), "tau_s": g["tau_s"]}
        if g["rate"] > 0:
            blk.update(rate_up=round(g["rate"], 4), rate_down=round(g["rate"], 4))
    else:
        blk = {"delay_s": round(g["delay_s"], 5)}
        if order == 1:
            blk.update(model="first_order", tau_s=g["tau_s"]) if g["tau_s"] > 0 else blk.update(model="none")
        else:
            blk.update(model="second_order", wn_rad_s=g["wn_rad_s"], zeta=g["zeta"])
        if g["rate"] > 0:
            blk["rate_max"] = round(g["rate"], 4)
        if g["bl"] > 0:
            blk["backlash"] = g["bl"]
    blk["_rms"] = round(float(rms[i]), 5)
    blk["_rms_identity"] = round(float(np.sqrt(np.mean((u_cmd[use] - u_meas[use]) ** 2))), 5)
    blk["_frames"] = int(use.sum())
    blk["_segments"] = len(segs)
    return blk


def identify_rate_load(u_cmd, u_meas, dt: float, v, ay, mask=None, min_seg: int = 30, sat_ratio: float = 1.3) -> dict:
    """Rate limit vs load from rate-limited ramps: per segment whose commanded rate exceeds the measured one by
    sat_ratio (saturated), the measured rate (98th percentile) against mean |v| and |ay|; least squares
    r = r0 (1 - k_v |v| - k_ay |ay|). {} when fewer than 3 saturated segments."""
    u_cmd, u_meas = np.asarray(u_cmd, float), np.asarray(u_meas, float)
    ok = np.isfinite(u_cmd) & np.isfinite(u_meas) & (np.ones(len(u_cmd), bool) if mask is None else mask)
    rows = []
    for a, b in _segments(ok, min_seg):
        rc = float(np.percentile(np.abs(np.diff(u_cmd[a:b])) / dt, 98))
        rm = float(np.percentile(np.abs(np.diff(u_meas[a:b])) / dt, 98))
        if rm > 1e-6 and rc > sat_ratio * rm:
            rows.append((float(np.mean(np.abs(v[a:b]))), float(np.mean(np.abs(ay[a:b]))), rm))
    if len(rows) < 3:
        return {}
    A = np.array([[1.0, -r[0], -r[1]] for r in rows])
    y = np.array([r[2] for r in rows])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    r0 = float(c[0])
    if r0 <= 0:
        return {}
    return {"rate_max": round(r0, 4), "rate_derate": {"k_v": round(max(float(c[1]) / r0, 0.0), 5),
                                                      "k_ay": round(max(float(c[2]) / r0, 0.0), 5),
                                                      "min_frac": 0.2},
            "_saturated_segments": len(rows)}


def wheel_to_norm(model_params: dict, delta_mean) -> np.ndarray:
    """Mean front wheel angle (rad) -> normalized steer through the model's map (inverse of a1 u + a3 u^3)."""
    a = model_params["steering"]["poly_fl"]
    a1, a3 = float(a[0]), float(a[2])
    d = np.asarray(delta_mean, float)
    u = d / a1
    for _ in range(12):
        u = u - (a1 * u + a3 * u ** 3 - d) / (a1 + 3.0 * a3 * u * u)
    return np.clip(u, -1.0, 1.0)


def _cli_ident(args) -> int:
    from dynenv import load_params
    model = load_params(args.model) if args.model else None
    kinds = {k for k in args.kinds.split(",") if k}
    cols = {k: [] for k in ("cmd_steer", "meas_steer", "cmd_throttle", "throttle", "cmd_brake", "brake", "vx", "ay",
                            "mask")}
    for f in args.npz:
        with np.load(f, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        n = len(d["t"])
        if "w_steering_angle_rad" in d and model is not None:
            ms = wheel_to_norm(model, 0.5 * (d["w_steering_angle_rad"][:, 0] + d["w_steering_angle_rad"][:, 1]))
        elif args.steer_lock_deg > 0 and "steer_deg" in d:
            ms = d["steer_deg"] / args.steer_lock_deg
        else:
            raise SystemExit(f"{f}: need w_steering_angle_rad + --model, or steer_deg + --steer-lock-deg")
        m = np.ones(n, bool)
        if kinds and "man_kind" in d:
            m &= np.isin(d["man_kind"].astype(str), sorted(kinds))
        if "paused" in d:
            m &= ~d["paused"].astype(bool)
        m[-1] = False          # segments never join across files
        cols["cmd_steer"].append(d["cmd_steer"])
        cols["meas_steer"].append(ms)
        for k in ("cmd_throttle", "throttle", "cmd_brake", "brake"):
            cols[k].append(d.get(k, np.full(n, np.nan)))
        cols["vx"].append(d.get("vx", np.zeros(n)))
        cols["ay"].append(d.get("vx", np.zeros(n)) * d.get("r", np.zeros(n)))
        cols["mask"].append(m)
    c = {k: np.concatenate(v) for k, v in cols.items()}
    dt = args.dt
    st = identify_channel(c["cmd_steer"], c["meas_steer"], dt, c["vx"], c["ay"], c["mask"], "steer",
                          order=args.order)
    load = identify_rate_load(c["cmd_steer"], c["meas_steer"], dt, c["vx"], c["ay"], c["mask"])
    if load:
        st.update({k: v for k, v in load.items()})
    blk = {"steer": st}
    for ch, meas in (("throttle", "throttle"), ("brake", "brake")):
        if np.isfinite(c[f"cmd_{ch}"]).any() and np.isfinite(c[meas]).any():
            blk[ch] = identify_channel(c[f"cmd_{ch}"], c[meas], dt, mask=c["mask"], channel=ch)
    diag = {ch: {k: v for k, v in b.items() if k.startswith("_")} for ch, b in blk.items()}
    clean = {ch: {k: v for k, v in b.items() if not k.startswith("_")} for ch, b in blk.items()}
    prof = {"format": PROFILE_FORMAT, "name": args.name, "frame_dt": dt, "actuator": clean,
            "notes": "identified by actuator.py ident", "source": {"npz": [str(f) for f in args.npz],
                                                                   "kinds": sorted(kinds), "fit": diag}}
    validate_profile(prof)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(prof, indent=1), encoding="utf-8")
    print(json.dumps(prof, indent=1))
    return 0


def _cli_show(args) -> int:
    from dynenv import default_params, load_params
    p = load_profile(args.profile)
    model = load_params(args.model) if args.model else default_params()
    print(f"{p.get('name', '')}: {p.get('notes', '')}")
    print(json.dumps(p.get("actuator"), indent=1))
    for v, ay in ((0.0, 0.0), (10.0, 0.0), (15.0, 10.0)):
        lim = mpc_limits(p, model, v=v, ay=ay)
        print(f"v {v:4.1f} ay {ay:4.1f}: steer rate {lim['steer_rate']} /s -> ddelta_max {lim['ddelta_max']} rad/s, "
              f"dfx_max {lim['dfx_max']} N/s, trim tr_steer_rate {trim_steer_rate(p, v, ay)}")
    if p.get("dr"):
        print("dr:", json.dumps(p["dr"]))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("show", help="validate a profile and print its MPC / trim limits")
    s.add_argument("profile")
    s.add_argument("--model", default="", help="DynEnv model JSON (steering map, pedal forces; default synthetic)")
    s = sub.add_parser("ident", help="identify an actuator profile from bag npz logs (bagdata.py)")
    s.add_argument("--npz", nargs="+", required=True)
    s.add_argument("--model", default="", help="DynEnv model JSON: wheel angle -> normalized steer")
    s.add_argument("--steer-lock-deg", type=float, default=0.0, help="without --model: steer_deg at full command")
    s.add_argument("--kinds", default="act_ramp,act_chirp", help="man_kind labels to use (empty: every frame)")
    s.add_argument("--order", type=int, choices=[1, 2], default=1, help="steering model order")
    s.add_argument("--dt", type=float, default=FRAME_DT)
    s.add_argument("--name", default="identified")
    s.add_argument("--out", default="")
    args = ap.parse_args(argv)
    return _cli_show(args) if args.cmd == "show" else _cli_ident(args)


if __name__ == "__main__":
    sys.exit(main())
