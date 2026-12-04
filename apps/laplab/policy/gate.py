"""Gated policy control (docs/09_policy_contract.md section 8): the policy drives, a reference driver (trim or MPC)
runs alongside every frame, and every policy command is checked before it is sent.

    gate per frame (the policy's proposal cmd_p, the reference's cmd_r, the estimator output seen):
      1. hold cmd_p for HORIZON frames (0.5 s) and predict with the single-track model from seen (the estimator
         output is already latency-compensated): no closed-loop policy rollout (too expensive);
      2. every predicted pose inside the corridor with a margin relative to the course: car edge to the corridor edge
         >= clip(path clearance - MARGIN_DEV, MARGIN_FLOOR, MARGIN) where the path clearance is the reference path's
         own room at that point (corridor width - half width; Skidpad racing line ~0.23 m, so a fixed 0.10 m left
         the policy 0.13 m); defaults 0.20 m / 0.0 m / 0.10 m;
      2b. no predicted footprint touching a known cone (clearance >= CONE_MARGIN, 0 m; the timing's cone-hit box
         test as a distance): the course's cones (make(): course_cones), or a perception map via set_cones; the
         corridor alone missed cones at the Skidpad crossing (G2b, docs/11 11.5–11.7);
      3. slip under the limit: |front slip| <= alpha_pk_front + 1 deg, |rear slip| <= alpha_pk_rear + 1 deg (v > 3 m/s);
      4. close to the reference: |steer_p - steer_r| <= 0.15, |long_p - long_r| <= 0.5;
      5. any violation: the reference's command is sent; after a trip at least HOLD frames (0.25 s) of reference,
         then after RETURN consecutive passes the command is blended back to the policy over BLEND frames
         (cmd = (1-w) ref + w policy, w rising linearly; a failed check during the blend goes back to the reference).
         Trips, the policy share (sum of w) and the reasons are counted.
After the scored part (stop_mode) the reference drives. The executed command goes into the policy's action history
(and the reference's actuator memory: collect.sync_state), so both stay consistent with what the car did.

Bench / drive.py candidate (module:attr; the reference is the trim driver with the candidate's params, or
LAPLAB_GATE_REF='mpc' for the MPC with them (then params= is an MPC params file, e.g. A4's skid_mpc_grip_hi_store);
the model from model=; the prediction model from LAPLAB_GATE_MODEL or the v3c DynEnv model; GateConfig overrides
from LAPLAB_GATE_CFG (JSON, e.g. '{"margin_dev_m": 0, "blend": 0}' = the G2 gate); the policy is checked
against LAPLAB_POLICY_CONTRACT / _STEER_RATE / _PROFILE as policy.driver.make does). set_actuator (actuator.
notify_actuator, a virtual actuator) is passed on to the reference.
    --cand "name=gated,driver=policy.gate:make,est=st,model=<x.onnx>,params=<teacher params.json>,transitions=clothoid"
The candidate's est= must be the model's obs_source spec (bench checks it: GatedDriver.obs_source).
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from policy import contract as C
from policy.driver import PolicyDriver

ENV_REF = "LAPLAB_GATE_REF"
ENV_MODEL = "LAPLAB_GATE_MODEL"
ENV_CFG = "LAPLAB_GATE_CFG"            # JSON object of GateConfig fields to override, e.g. {"blend": 0}
DEFAULT_MODEL = "bridge/recordings/models/ucm_2016_dyn_v3c.json"
CONE_RADIUS_M = 0.12                   # the timing's cone-hit radius (skidpad / accel / timing)


@dataclass(frozen=True)
class GateConfig:
    horizon: int = 30              # frames the policy command is held in the prediction
    stride: int = 3                # check every stride-th predicted state (and the last)
    margin_m: float = 0.10         # the most margin asked for (wide courses)
    margin_dev_m: float = 0.20     # how far the policy may move from the reference path's clearance towards the edge
    margin_floor_m: float = 0.0    # the least margin asked for (narrow courses)
    cone_margin_m: float = 0.0     # least predicted footprint-to-cone clearance (the cone-hit box test); < 0: off
    alpha_extra_deg: float = 1.0
    min_v_slip: float = 3.0
    steer_dev: float = 0.15
    long_dev: float = 0.5
    hold: int = 15
    ret: int = 6
    blend: int = 12                # frames of the blended hand-back (0: switch at once)


class GatedDriver:
    external_commit = False

    def __init__(self, policy: PolicyDriver, reference, model_params: dict, cfg: GateConfig = GateConfig(),
                 cones=None):
        from estimator import VehicleGeom, make_model
        self.policy, self.ref, self.cfg = policy, reference, cfg
        self.path, self.corridor, self.vehicle = policy.path, policy.corridor, policy.vehicle
        self.obs_source = policy.obs_source
        self.geom = VehicleGeom(self.vehicle, model_params)
        self.model = make_model("st", self.geom, model_params)
        apk = _alpha_pk(model_params)
        self.alpha_max = (apk[0] + math.radians(cfg.alpha_extra_deg), apk[1] + math.radians(cfg.alpha_extra_deg))
        self.half_w = float(getattr(self.vehicle, "half_width_m", 0.70))
        self.box = (float(getattr(self.vehicle, "front_m", 2.1)), float(getattr(self.vehicle, "rear_m", 0.45)),
                    self.half_w)
        self.set_cones(cones)
        self._stop = False
        self.reset()

    # ------------------------------------------------------------------------------------------ driver API
    def reset(self) -> None:
        self.policy.reset()
        self.ref.reset()
        self.on_ref_left = 0          # frames of reference still to go after a trip
        self.passes = 0
        self.using_policy = True
        self.w = 1.0                  # policy weight of the sent command (blended hand-back)
        self.st = {"frames": 0, "policy_frames": 0.0, "trips": 0, "reasons": {}}
        self.log: dict = {}
        self.trace: list = []         # (t, policy weight, check passed) per frame: the gate over a time window

    @property
    def stop_mode(self) -> bool:
        return self._stop

    @stop_mode.setter
    def stop_mode(self, v: bool) -> None:
        self._stop = bool(v)
        self.policy.stop_mode = bool(v)
        self.ref.stop_mode = bool(v)

    def predicted_time(self) -> float:
        f = getattr(self.ref, "predicted_time", None)
        return float(f()) if callable(f) else float("nan")

    def set_cones(self, xy) -> None:
        """The cone positions the gate keeps the footprint clear of (world frame, (n, 2)); None or empty: no cone
        check. make() passes the course's cones; a perception stack calls this with its map as it updates."""
        a = None if xy is None else np.asarray(xy, dtype=float).reshape(-1, 2)
        self.cones = a if a is not None and len(a) else None

    def set_actuator(self, profile) -> None:
        """actuator.notify_actuator: the reference (an actuator-aware MPC) learns the car's actuator."""
        from actuator import notify_actuator
        notify_actuator(self.ref, profile)

    def act(self, seen):
        from policy.collect import sync_state
        cmd_p, a, _ = self.policy.propose(seen)
        cmd_r = self.ref.act(seen)
        ok, reason, info = (True, "", {}) if self._stop else self.check(seen, cmd_p, cmd_r)
        nb = max(0, int(self.cfg.blend))
        if self._stop:
            self.w = 0.0
        elif not ok:
            if self.w > 0.0:
                self.st["trips"] += 1
                self.st["reasons"][reason] = self.st["reasons"].get(reason, 0) + 1
            self.using_policy, self.on_ref_left, self.passes, self.w = False, self.cfg.hold, 0, 0.0
        else:
            self.passes += 1
            self.on_ref_left = max(0, self.on_ref_left - 1)
            if not self.using_policy and self.on_ref_left == 0 and self.passes >= self.cfg.ret:
                self.using_policy = True
            if self.using_policy:
                self.w = 1.0 if nb == 0 else min(1.0, self.w + 1.0 / nb)
        w = self.w
        if w >= 1.0:
            cmd = cmd_p
        elif w <= 0.0:
            cmd = cmd_r
        else:
            cmd = _blend(cmd_r, cmd_p, w)
        self.policy.executed(cmd)
        sync_state(self.ref, cmd)
        self.st["frames"] += 1
        self.st["policy_frames"] += w
        self.trace.append((float(getattr(seen, "t", 0.0)), w, bool(ok)))
        self.log = {"gate_ok": float(ok), "gate_policy": float(w), "gate_reason": reason, "act_steer": float(a[0]),
                    "act_long": float(a[1]), "ref_steer": float(cmd_r.steer), **info}
        return cmd

    def summary(self) -> dict:
        """bench.driver_summary / drive.py results: the gate's counts."""
        return {"gate": self.gate_summary()}

    def gate_summary(self) -> dict:
        n = max(1, self.st["frames"])
        return {"frames": self.st["frames"], "policy_share": round(self.st["policy_frames"] / n, 4),
                "trips": self.st["trips"], "trip_rate_per_100f": round(100.0 * self.st["trips"] / n, 3),
                "reasons": dict(self.st["reasons"])}

    # ------------------------------------------------------------------------------------------ the gate
    def check(self, seen, cmd_p, cmd_r) -> tuple[bool, str, dict]:
        c = self.cfg
        lp = float(cmd_p.throttle) - float(cmd_p.brake)
        lr = float(cmd_r.throttle) - float(cmd_r.brake)
        dsteer, dlong = abs(float(cmd_p.steer) - float(cmd_r.steer)), abs(lp - lr)
        info = {"steer_dev": round(dsteer, 4), "long_dev": round(dlong, 4)}
        if dsteer > c.steer_dev:
            return False, "steer_dev", info
        if dlong > c.long_dev:
            return False, "long_dev", info
        s = self.geom.from_obs(seen)
        u, thr, brk = float(cmd_p.steer), float(cmd_p.throttle), float(cmd_p.brake)
        hint = self.policy.hist.hint
        margin_min, af_max, ar_max, worst = math.inf, 0.0, 0.0, math.inf
        dt = self.geom.dt
        near = self._near_cones(s, dt * c.horizon) if c.cone_margin_m >= 0.0 else None
        cone_min = math.inf
        for k in range(1, c.horizon + 1):
            self.model.frame(s, u, thr, brk, dt)
            if k % c.stride and k != c.horizon:
                continue
            x, y = self.geom.to_xy(s)
            pr = self.path.project(x, y, hint)
            hint = pr.index
            wl, wr = C.corridor_widths(self.corridor, self.path, np.array([pr.s]))
            m = min(float(wl[0]) - pr.d, float(wr[0]) + pr.d) - self.half_w
            margin_min = min(margin_min, m)
            worst = min(worst, m - self.required_margin(float(wl[0]), float(wr[0])))
            if near is not None:
                cone_min = min(cone_min, cone_clearance(near, x, y, s.psi, self.box))
            if s.vx > c.min_v_slip:
                af, ar = self.geom.slip(s, u)            # degrees (estimator.single_track_slip)
                af_max, ar_max = max(af_max, math.radians(abs(af))), max(ar_max, math.radians(abs(ar)))
        info.update({"margin_min_m": round(margin_min, 3), "margin_excess_m": round(worst, 3),
                     "alpha_f_max_deg": round(math.degrees(af_max), 2), "alpha_r_max_deg": round(math.degrees(ar_max), 2)})
        if near is not None:
            info["cone_clear_m"] = round(cone_min, 3)
            if cone_min < c.cone_margin_m:
                return False, "cones", info
        if worst < 0.0:
            return False, "corridor", info
        if af_max > self.alpha_max[0]:
            return False, "slip_front", info
        if ar_max > self.alpha_max[1]:
            return False, "slip_rear", info
        return True, "", info


    def _near_cones(self, s, horizon_s: float):
        """The cones the predicted footprint can reach within the horizon (None: none)."""
        if self.cones is None:
            return None
        x, y = self.geom.to_xy(s)
        reach = math.hypot(s.vx, s.vy) * horizon_s + self.box[0] + 1.0
        d2 = (self.cones[:, 0] - x) ** 2 + (self.cones[:, 1] - y) ** 2
        sel = self.cones[d2 < reach * reach]
        return sel if len(sel) else None

    def required_margin(self, wl: float, wr: float) -> float:
        """The corridor margin asked for where the path has wl / wr to the edges (relative to the course)."""
        c = self.cfg
        clear = min(wl, wr) - self.half_w
        return min(c.margin_m, max(c.margin_floor_m, clear - c.margin_dev_m))


def cone_clearance(cones: np.ndarray, x: float, y: float, psi: float, box: tuple) -> float:
    """Least clearance from the footprint box (front, rear, half width around the rear axle at x, y, heading psi)
    to the cones: max(bx - front, -rear - bx, |by| - half width) - cone radius, the cone-hit test of the timing
    (skidpad / accel / timing._cones) as a distance (< 0: touching)."""
    front, rear, half_w = box
    dx, dy = cones[:, 0] - x, cones[:, 1] - y
    cp, sp = math.cos(psi), math.sin(psi)
    bx, by = cp * dx + sp * dy, -sp * dx + cp * dy
    d = np.maximum(np.maximum(bx - front, -rear - bx), np.abs(by) - half_w) - CONE_RADIUS_M
    return float(d.min())


def course_cones(course):
    """The course's cone positions (n, 2) for the cone check: SkidpadCourse.geo, AccelCourse, CircuitCourse's
    centerline track (None: a course without cones)."""
    for obj in (course, getattr(course, "geo", None), getattr(course, "centerline", None)):
        xy = getattr(obj, "cones_xy", None) if obj is not None else None
        if xy is not None and len(xy):
            return np.asarray(xy, dtype=float).reshape(-1, 2)
    return None


def _blend(cr, cp, w: float):
    """(1 - w) cr + w cp on steering and the signed pedal (throttle - brake); the policy's gear request."""
    from driver import Command
    lr = float(cr.throttle) - float(cr.brake)
    lp = float(cp.throttle) - float(cp.brake)
    lg = (1.0 - w) * lr + w * lp
    return Command(steer=(1.0 - w) * float(cr.steer) + w * float(cp.steer), throttle=max(0.0, lg),
                   brake=max(0.0, -lg), gear=cp.gear if getattr(cp, "gear", -2) != -2 else cr.gear)


def _alpha_pk(model_params: dict) -> tuple[float, float]:
    """Peak slip angles (rad) of the front and rear tyres of a DynEnv model JSON (tyre_front / tyre_rear)."""
    out = []
    for k in ("tyre_front", "tyre_rear"):
        t = model_params.get(k) or {}
        out.append(math.radians(float(t.get("alpha_pk_deg", 7.0))))
    return out[0], out[1]


def make(path, vehicle, params, course=None, model=None):
    """Bench factory: policy from model= (or $LAPLAB_POLICY_ONNX), reference trim (or $LAPLAB_GATE_REF=mpc) with
    the candidate's params, prediction model $LAPLAB_GATE_MODEL (default the v3c DynEnv model)."""
    import bench
    from policy.collect import model_json
    model = model or os.environ.get("LAPLAB_POLICY_ONNX")
    if not model:
        raise RuntimeError("give the candidate model=<.onnx>")
    from policy.driver import ENV_CONTRACT, ENV_PROFILE, ENV_STEER_RATE
    ver, rate = os.environ.get(ENV_CONTRACT), os.environ.get(ENV_STEER_RATE)
    pol = PolicyDriver(model, path, vehicle, course=course, expect_version=int(ver) if ver else None,
                       expect_steer_rate=float(rate) if rate else None, profile=os.environ.get(ENV_PROFILE) or None)
    ref_name = os.environ.get(ENV_REF, "trim")
    ref_name = "mpc.driver:make" if ref_name == "mpc" else ref_name
    ref = bench.make_factory(ref_name)(path, vehicle, params, course=course)
    return GatedDriver(pol, ref, model_json(os.environ.get(ENV_MODEL, DEFAULT_MODEL)), gate_config(),
                       cones=course_cones(course))


def gate_config(text: str | None = None) -> GateConfig:
    """GateConfig with the overrides of $LAPLAB_GATE_CFG (or text): a JSON object of field values."""
    import json
    from dataclasses import fields, replace
    text = os.environ.get(ENV_CFG, "") if text is None else text
    if not text.strip():
        return GateConfig()
    d = json.loads(text)
    known = {f.name: f.type for f in fields(GateConfig)}
    bad = sorted(set(d) - set(known))
    if bad:
        raise ValueError(f"{ENV_CFG}: unknown gate fields {bad} (have {sorted(known)})")
    return replace(GateConfig(), **{k: (int(v) if known[k] in (int, "int") else float(v)) for k, v in d.items()})
