"""PolicyDriver: an ONNX policy of contract `ac-drive-policy` (docs/09_policy_contract.md) as a laplab driver.

    drv = PolicyDriver("bridge/recordings/models/policy/x.onnx", path, vehicle, course=course)
    drv.reset(); cmd = drv.act(seen)            # seen: the ESTIMATOR output (bench: est=<the model's spec>)

Bench candidate (bench.make_factory 'module:attr'; the model path from the candidate's model= field, or else
from the environment):
    --cand name=pol,driver=policy.driver:make,est=st,events=skidpad,model=bridge/recordings/models/policy/x.onnx
    set LAPLAB_POLICY_ONNX=bridge/recordings/models/policy/x.onnx      (instead of model=)
`est=` must be the model's obs_source spec (contract.estimator_spec_of(drv.meta)); make() checks it when
LAPLAB_POLICY_EST is set too (the bench does not tell the factory its estimator).

The model's metadata is checked against contract.py at load: any mismatch rejects the model (ContractError).
v2 models carry act_steer_rate: propose() moves the steering at most that x dt from the last EXECUTED steering
(contract.slew_steer); v1 models run unlimited. A deployment states what it runs with expect_version= /
expect_steer_rate= (or the vehicle profile: profile=) - bench candidates through $LAPLAB_POLICY_CONTRACT,
$LAPLAB_POLICY_STEER_RATE or $LAPLAB_POLICY_PROFILE - and a model that differs is refused, as for obs_source.
onnxruntime runs on the CPU with one thread by default (gpu=True puts CUDA first; not worth it for a small MLP).
Shadow use: propose(seen) -> (Command, action, obs) without side effects on the action history, then
executed(cmd) with the command that was actually sent.
"""
from __future__ import annotations

import os

import numpy as np

from policy import contract as C

ENV_MODEL = "LAPLAB_POLICY_ONNX"
ENV_EST = "LAPLAB_POLICY_EST"
ENV_CONTRACT = "LAPLAB_POLICY_CONTRACT"          # the contract version the deployment runs (1-4)
ENV_STEER_RATE = "LAPLAB_POLICY_STEER_RATE"      # the car's steering slew limit, normalized steer / s (0: none)
ENV_PROFILE = "LAPLAB_POLICY_PROFILE"            # or the car's vehicle profile (laplab-vehicle-profile/1 JSON)


def profile_steer_rate(profile) -> float:
    """The v2 slew limit of a vehicle profile (path or dict): the fastest the actuator can steer anywhere, i.e.
    the largest actuator.steer_rate(profile, v, ay=0) over v = 0..40 m/s (normalized steer / s, 3 significant
    digits); 0 when the profile does not limit the steering rate. The policy never asks for more than the actuator
    can deliver; the load-dependent derating stays the plant's. Training (dagger / train --steer-profile) and
    deployment use this same function."""
    import math

    import actuator as A
    prof = A.load_profile(profile) if not isinstance(profile, dict) else profile
    r = max(A.steer_rate(prof, float(v), 0.0) for v in range(0, 41))
    return float(f"{r:.3g}") if math.isfinite(r) else 0.0


def make_session(model_path, gpu: bool = False, threads: int = 1):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = max(1, int(threads))
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    providers = ["CPUExecutionProvider"]
    if gpu:
        providers = [p for p in ("CUDAExecutionProvider",) if p in ort.get_available_providers()] + providers
    return ort.InferenceSession(str(model_path), sess_options=so, providers=providers)


class PolicyDriver:
    # drive.py shadow (and estimator.EstimatedDriver.commit_executed): the command that was really sent replaces
    # the policy's own in the action history (docs/09 section 8)
    external_commit = True
    def __init__(self, model_path, path, vehicle, course=None, event: str | None = None, corridor="auto",
                 estimator=None, gpu: bool = False, threads: int = 1, stop_brake: float = 0.6,
                 expect_version: int | None = None, expect_steer_rate: float | None = None, profile=None):
        self.model_path = str(model_path)
        self.sess = make_session(model_path, gpu=gpu, threads=threads)
        if profile is not None and expect_steer_rate is None:
            expect_steer_rate = profile_steer_rate(profile)
        self.meta = C.check_metadata(dict(self.sess.get_modelmeta().custom_metadata_map),
                                     expect_version=expect_version, expect_steer_rate=expect_steer_rate)
        self.contract_version = C.version_of(self.meta)
        self.steer_rate = C.act_steer_rate_of(self.meta)      # 0: no slew limit (v1, or a v2 car without one)
        self.obs_size = C.obs_size(self.contract_version)      # v1/v2: 74 inputs, v3: 76 (+ measured steering), v4: 92
        ins, outs = self.sess.get_inputs(), self.sess.get_outputs()
        names = ([i.name for i in ins], [o.name for o in outs])
        if (names != ([C.ONNX_OBS], [C.ONNX_ACT]) or ins[0].shape[-1] != self.obs_size
                or outs[0].shape[-1] != C.ACT_SIZE):
            raise C.ContractError([f"graph interface {names} {[i.shape for i in ins]} -> {[o.shape for o in outs]}"])
        self.obs_source = self.meta["obs_source"]
        self.estimator_spec = C.estimator_spec_of(self.meta)
        self.path, self.vehicle, self.course = path, vehicle, course
        if event is None:
            event = getattr(course, "kind", None) or "circuit"
        C.event_index(event)
        self.event = event
        if isinstance(corridor, str) and corridor == "auto":
            corridor = course.corridor(path) if course is not None and hasattr(course, "corridor") else None
        self.corridor = corridor
        self.est = estimator          # optional StateEstimator updated / committed here (else: already applied)
        self.stop_brake = float(stop_brake)
        self.hist = C.ObsHistory(event=event)
        self._x = np.zeros((1, self.obs_size), dtype=np.float32)
        self.stop_mode = False
        self.log: dict = {}

    def reset(self) -> None:
        self.hist.reset()
        self.stop_mode = False
        self.log = {}
        if self.est is not None:
            self.est.reset()

    def predicted_time(self) -> float:
        return float("nan")

    def infer(self, x: np.ndarray) -> np.ndarray:
        """Raw network output for one observation (float32[obs_size]) -> float32[ACT_SIZE]."""
        self._x[0] = x
        (y,) = self.sess.run([C.ONNX_ACT], {C.ONNX_OBS: self._x})
        return y[0]

    def propose(self, seen):
        """(Command, action, obs) for the estimator output seen; updates only the per-frame observation state
        (projection hint, derivative filter), not the action history."""
        x = C.build_obs(seen, self.path, self.corridor, self.hist, self.contract_version)
        a = self.infer(x)
        if not np.all(np.isfinite(a)):
            a = np.array([0.0, -1.0], dtype=np.float32)      # a broken output brakes in a straight line
        if self.steer_rate > 0.0:                              # v2: slew limit from the last executed steering
            a = np.array([C.slew_steer(a[0], self.hist.actions[0][0], self.steer_rate), a[1]], dtype=np.float32)
        cmd = C.action_to_command(a, int(getattr(seen, "gear", 1)), self.vehicle, float(getattr(seen, "rpm", 0.0)))
        if self.stop_mode:
            cmd.throttle, cmd.brake = 0.0, max(cmd.brake, self.stop_brake)
        return cmd, a, x

    def executed(self, cmd) -> None:
        """Record the command that was actually sent this frame."""
        self.hist.push(cmd)

    def replace_executed(self, cmd) -> None:
        """After act(): another driver's command was sent instead of ours (DAgger mixture, shadow use of act());
        the newest action-history entry becomes the command that was actually sent."""
        self.hist.actions[0] = tuple(float(v) for v in C.command_to_action(cmd))

    def commit_executed(self, cmd) -> None:
        """drive.py shadow / DAgger: the command that was actually sent this frame (after act())."""
        self.replace_executed(cmd)

    def act(self, o):
        seen = self.est.update(o) if self.est is not None else o
        cmd, a, _ = self.propose(seen)
        self.executed(cmd)
        if self.est is not None:
            self.est.commit(cmd)
        self.log = {"act_steer": float(a[0]), "act_long": float(a[1]), "s": round(self.hist.s, 3),
                    "stop_mode": self.stop_mode}
        return cmd

    def summary(self) -> dict:
        """Per-episode facts for the bench result (driver_summary): contract version and, for v3, the frames
        without a steering measurement (the last executed steer was used instead)."""
        out = {"contract_version": self.contract_version}
        if self.contract_version >= 3:
            out["steer_meas_missing"] = int(self.hist.meas_missing)
        if self.contract_version >= 4:
            out["slip_ratio_missing"] = int(self.hist.sr_missing)
        return out


def factory(model_path, **kw):
    """factory(path, vehicle, params, course=None) for a given model file (Python API)."""
    def f(path, vehicle, params, course=None):
        return PolicyDriver(model_path, path, vehicle, course=course, **kw)
    return f


def make(path, vehicle, params, course=None, model=None):
    """Bench factory: the model from the candidate's model= field (bench passes it as model=), else from
    $LAPLAB_POLICY_ONNX; if $LAPLAB_POLICY_EST is set it must equal the model's estimator spec (the bench
    candidate's est=; bench.driver_stack checks est= against the model's obs_source anyway); $LAPLAB_POLICY_CONTRACT,
    $LAPLAB_POLICY_STEER_RATE / $LAPLAB_POLICY_PROFILE: the version / slew limit the deployment runs."""
    model = model or os.environ.get(ENV_MODEL)
    if not model:
        raise RuntimeError(f"give the candidate model=<.onnx> or set {ENV_MODEL}")
    ver = os.environ.get(ENV_CONTRACT)
    rate = os.environ.get(ENV_STEER_RATE)
    d = PolicyDriver(model, path, vehicle, course=course, expect_version=int(ver) if ver else None,
                     expect_steer_rate=float(rate) if rate else None, profile=os.environ.get(ENV_PROFILE) or None)
    want = os.environ.get(ENV_EST)
    if want is not None and want.strip() != d.estimator_spec:
        raise C.ContractError([f"bench estimator '{want}' != model obs_source '{d.obs_source}'"])
    return d
