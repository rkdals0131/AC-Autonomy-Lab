"""Gated policy control (docs/09_policy_contract.md section 8): the policy drives, a reference driver (trim or MPC)
runs alongside every frame, and every policy command is checked before it is sent.

    gate per frame (the policy's proposal cmd_p, the reference's cmd_r, the estimator output seen):
      1. hold cmd_p for HORIZON frames (0.5 s) and predict with the single-track model from seen (the estimator
         output is already latency-compensated): no closed-loop policy rollout (too expensive);
      2. every predicted pose inside the corridor: |offset| <= corridor width - half width - MARGIN (0.10 m);
      3. slip under the limit: |front slip| <= alpha_pk_front + 1 deg, |rear slip| <= alpha_pk_rear + 1 deg (v > 3 m/s);
      4. close to the reference: |steer_p - steer_r| <= 0.15, |long_p - long_r| <= 0.5;
      5. any violation: the reference's command is sent; after a trip at least HOLD frames (0.25 s) of reference,
         back to the policy after RETURN consecutive passes. Trips and the reference share are counted.
After the scored part (stop_mode) the reference drives. The executed command goes into the policy's action history
(and the reference's actuator memory: collect.sync_state), so both stay consistent with what the car did.

Bench / drive.py candidate (module:attr; the reference is the trim driver with the candidate's params, or
LAPLAB_GATE_REF='mpc' for the MPC with them; the model from model=; the prediction model from LAPLAB_GATE_MODEL
or the v3c DynEnv model):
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
DEFAULT_MODEL = "bridge/recordings/models/ucm_2016_dyn_v3c.json"


@dataclass(frozen=True)
class GateConfig:
    horizon: int = 30              # frames the policy command is held in the prediction
    stride: int = 3                # check every stride-th predicted state (and the last)
    margin_m: float = 0.10
    alpha_extra_deg: float = 1.0
    min_v_slip: float = 3.0
    steer_dev: float = 0.15
    long_dev: float = 0.5
    hold: int = 15
    ret: int = 6


class GatedDriver:
    external_commit = False

    def __init__(self, policy: PolicyDriver, reference, model_params: dict, cfg: GateConfig = GateConfig()):
        from estimator import VehicleGeom, make_model
        self.policy, self.ref, self.cfg = policy, reference, cfg
        self.path, self.corridor, self.vehicle = policy.path, policy.corridor, policy.vehicle
        self.obs_source = policy.obs_source
        self.geom = VehicleGeom(self.vehicle, model_params)
        self.model = make_model("st", self.geom, model_params)
        apk = _alpha_pk(model_params)
        self.alpha_max = (apk[0] + math.radians(cfg.alpha_extra_deg), apk[1] + math.radians(cfg.alpha_extra_deg))
        self.half_w = float(getattr(self.vehicle, "half_width_m", 0.70))
        self._stop = False
        self.reset()

    # ------------------------------------------------------------------------------------------ driver API
    def reset(self) -> None:
        self.policy.reset()
        self.ref.reset()
        self.on_ref_left = 0          # frames of reference still to go after a trip
        self.passes = 0
        self.using_policy = True
        self.st = {"frames": 0, "policy_frames": 0, "trips": 0, "reasons": {}}
        self.log: dict = {}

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

    def act(self, seen):
        from policy.collect import sync_state
        cmd_p, a, _ = self.policy.propose(seen)
        cmd_r = self.ref.act(seen)
        ok, reason, info = (True, "", {}) if self._stop else self.check(seen, cmd_p, cmd_r)
        if self._stop:
            use = False
        elif not ok:
            if self.using_policy:
                self.st["trips"] += 1
                self.st["reasons"][reason] = self.st["reasons"].get(reason, 0) + 1
            self.using_policy, self.on_ref_left, self.passes = False, self.cfg.hold, 0
            use = False
        else:
            self.passes += 1
            self.on_ref_left = max(0, self.on_ref_left - 1)
            if not self.using_policy and self.on_ref_left == 0 and self.passes >= self.cfg.ret:
                self.using_policy = True
            use = self.using_policy
        cmd = cmd_p if use else cmd_r
        self.policy.executed(cmd)
        sync_state(self.ref, cmd)
        self.st["frames"] += 1
        self.st["policy_frames"] += int(use)
        self.log = {"gate_ok": float(ok), "gate_policy": float(use), "gate_reason": reason, "act_steer": float(a[0]),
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
        margin_min, af_max, ar_max = math.inf, 0.0, 0.0
        dt = self.geom.dt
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
            if s.vx > c.min_v_slip:
                af, ar = self.geom.slip(s, u)            # degrees (estimator.single_track_slip)
                af_max, ar_max = max(af_max, math.radians(abs(af))), max(ar_max, math.radians(abs(ar)))
        info.update({"margin_min_m": round(margin_min, 3), "alpha_f_max_deg": round(math.degrees(af_max), 2),
                     "alpha_r_max_deg": round(math.degrees(ar_max), 2)})
        if margin_min < c.margin_m:
            return False, "corridor", info
        if af_max > self.alpha_max[0]:
            return False, "slip_front", info
        if ar_max > self.alpha_max[1]:
            return False, "slip_rear", info
        return True, "", info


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
    pol = PolicyDriver(model, path, vehicle, course=course)
    ref_name = os.environ.get(ENV_REF, "trim")
    ref_name = "mpc.driver:make" if ref_name == "mpc" else ref_name
    ref = bench.make_factory(ref_name)(path, vehicle, params, course=course)
    return GatedDriver(pol, ref, model_json(os.environ.get(ENV_MODEL, DEFAULT_MODEL)))
