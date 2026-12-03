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
    def __init__(self, model_path, path, vehicle, course=None, event: str | None = None, corridor="auto",
                 estimator=None, gpu: bool = False, threads: int = 1, stop_brake: float = 0.6):
        self.model_path = str(model_path)
        self.sess = make_session(model_path, gpu=gpu, threads=threads)
        self.meta = C.check_metadata(dict(self.sess.get_modelmeta().custom_metadata_map))
        ins, outs = self.sess.get_inputs(), self.sess.get_outputs()
        names = ([i.name for i in ins], [o.name for o in outs])
        if names != ([C.ONNX_OBS], [C.ONNX_ACT]) or ins[0].shape[-1] != C.OBS_SIZE or outs[0].shape[-1] != C.ACT_SIZE:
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
        self._x = np.zeros((1, C.OBS_SIZE), dtype=np.float32)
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
        """Raw network output for one observation (float32[OBS_SIZE]) -> float32[ACT_SIZE]."""
        self._x[0] = x
        (y,) = self.sess.run([C.ONNX_ACT], {C.ONNX_OBS: self._x})
        return y[0]

    def propose(self, seen):
        """(Command, action, obs) for the estimator output seen; updates only the per-frame observation state
        (projection hint, derivative filter), not the action history."""
        x = C.build_obs(seen, self.path, self.corridor, self.hist)
        a = self.infer(x)
        if not np.all(np.isfinite(a)):
            a = np.array([0.0, -1.0], dtype=np.float32)      # a broken output brakes in a straight line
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

    def act(self, o):
        seen = self.est.update(o) if self.est is not None else o
        cmd, a, _ = self.propose(seen)
        self.executed(cmd)
        if self.est is not None:
            self.est.commit(cmd)
        self.log = {"act_steer": float(a[0]), "act_long": float(a[1]), "s": round(self.hist.s, 3),
                    "stop_mode": self.stop_mode}
        return cmd


def factory(model_path, **kw):
    """factory(path, vehicle, params, course=None) for a given model file (Python API)."""
    def f(path, vehicle, params, course=None):
        return PolicyDriver(model_path, path, vehicle, course=course, **kw)
    return f


def make(path, vehicle, params, course=None, model=None):
    """Bench factory: the model from the candidate's model= field (bench passes it as model=), else from
    $LAPLAB_POLICY_ONNX; if $LAPLAB_POLICY_EST is set it must equal the model's estimator spec (the bench
    candidate's est=; bench.driver_stack checks est= against the model's obs_source anyway)."""
    model = model or os.environ.get(ENV_MODEL)
    if not model:
        raise RuntimeError(f"give the candidate model=<.onnx> or set {ENV_MODEL}")
    d = PolicyDriver(model, path, vehicle, course=course)
    want = os.environ.get(ENV_EST)
    if want is not None and want.strip() != d.estimator_spec:
        raise C.ContractError([f"bench estimator '{want}' != model obs_source '{d.obs_source}'"])
    return d
