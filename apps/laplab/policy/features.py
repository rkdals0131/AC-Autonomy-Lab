"""Research inputs and action semantics beyond contract v1 (docs/11_imitation.md section 8): is the label noise of DAgger data hidden
teacher state, and would an estimator-derived input recover it? NOT part of the contract: a model that uses them is
an experimental 'ac-drive-policy-x' ONNX (XPolicyDriver below), never a v1 policy.

Recorded per frame as dataset extras x_<name> (policy/dataset.py), the same code builds them at deployment:
  deployable (from the estimator output and the executed-action history only):
    af, ar      single-track front / rear slip angle (deg) from the estimated vx, vy, r and the last executed steer
    beta        body slip angle (deg) at the vy reference point
    rerr        yaw-rate error r - vx * kappa(path at the car) (rad/s)
    af_f, ar_f  |af| low-passed with 0.25 s, |ar| with 0.05 s (the trim teacher's slip filters)
    hist        executed actions 4..10 back (steer, long; 14 values; actions 1..3 are in the v1 observation)
  oracle / privileged (diagnosis only, not available at deployment):
    t_alpha_f, t_alpha_r, t_ie, t_v_t, t_thr, t_brk, t_integ, t_turn   the teacher's internal state (trim)
    true_af, true_ar   the simulator's true mean front / rear slip angle (deg)
Groups (FEATURE_GROUPS) are the unit of the feature test: --extra slip,slipf ...

Action semantics (metadata act_mode, act_steer_rate R in normalized steer per s; XPolicyDriver applies them, the
same code in training rollouts and deployment):
  abs  + R > 0   the steering output is a target; the driver moves the steering towards it by at most R * dt
  rate (R > 0)   the steering output u in [-1, 1] is a rate: steer = last executed steer + u * R * dt
The long action is absolute in both (the pedals have their own lags in the car).
"""
from __future__ import annotations

import json
import math
import sys
from collections import deque
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if __name__ == "__main__":               # run as a script: policy/ must not shadow laplab's modules
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _HERE]
    sys.path.insert(0, str(_HERE.parent))

import numpy as np  # noqa: E402

from policy import contract as C  # noqa: E402

X_CONTRACT = "ac-drive-policy-x"          # experimental, never accepted by PolicyDriver
N_HIST_X = 10
FEATURE_GROUPS: dict[str, list[tuple[str, int]]] = {
    "slip": [("af", 1), ("ar", 1), ("beta", 1)],
    "slipf": [("af_f", 1), ("ar_f", 1)],
    "rerr": [("rerr", 1)],
    "hist10": [("hist", 2 * (N_HIST_X - C.N_HIST))],
    "oracle": [(k, 1) for k in ("t_alpha_f", "t_alpha_r", "t_ie", "t_v_t", "t_thr", "t_brk", "t_integ", "t_turn")],
    "trueslip": [("true_af", 1), ("true_ar", 1)],
    # the oracle split by teacher component (which hidden state explains which label)
    "t_pedal": [("t_thr", 1), ("t_brk", 1)],
    "t_path": [("t_ie", 1)],
    "t_slip": [("t_alpha_f", 1), ("t_alpha_r", 1)],
    "t_speed": [("t_v_t", 1), ("t_integ", 1), ("t_turn", 1)],
}
DEPLOYABLE = ("slip", "slipf", "rerr", "hist10")
TEACHER_KEYS = ("alpha_f", "alpha_r", "ie", "v_t")


def group_width(groups) -> int:
    return sum(n for g in groups for _, n in FEATURE_GROUPS[g])


def matrix(x: dict, groups, mask=None) -> np.ndarray:
    """[F, width] extra input columns from a Dataset's extras (NaN -> 0)."""
    cols = []
    for g in groups:
        for name, n in FEATURE_GROUPS[g]:
            if name not in x:
                raise KeyError(f"dataset has no extra '{name}' (group {g}); collect with the feature recorder")
            v = x[name] if mask is None else x[name][mask]
            cols.append(v.reshape(len(v), n))
    if not cols:
        return np.zeros((0, 0), np.float32)
    return np.nan_to_num(np.concatenate(cols, axis=1).astype(np.float32))


class FeatureBuilder:
    """Per-episode builder (reset() at the start; frame() before acting; executed() after)."""

    def __init__(self, vehicle, oracle: bool = True):
        self.vehicle = vehicle
        self.oracle = oracle
        self.reset()

    def reset(self) -> None:
        self.hist = deque([(0.0, 0.0)] * N_HIST_X, maxlen=N_HIST_X)
        self.af_f = 0.0
        self.ar_f = 0.0

    def executed(self, act) -> None:
        if hasattr(act, "steer"):
            act = C.command_to_action(act)
        self.hist.appendleft((float(act[0]), float(act[1])))

    def deployable(self, seen, x) -> dict:
        from estimator import single_track_slip
        vx, vy, r = float(seen.vx), float(seen.vy), float(seen.yaw_rate)
        veh = self.vehicle
        delta = self.hist[0][0] * float(getattr(veh, "max_wheel_steer_rad", 0.35))
        af, ar = single_track_slip(vx, vy, r, delta, float(getattr(veh, "wheelbase_m", 1.6)), 0.0)
        beta = math.degrees(math.atan2(vy, vx)) if vx > 1.0 else 0.0
        kappa0 = float(x[C.OBS_PREVIEW_AT + 2])
        self.af_f += (abs(af) - self.af_f) * min(1.0, C.DT / 0.25)
        self.ar_f += (abs(ar) - self.ar_f) * min(1.0, C.DT / 0.05)
        h = [v for a in list(self.hist)[C.N_HIST:] for v in a]
        return {"af": af, "ar": ar, "beta": beta, "rerr": r - vx * kappa0, "af_f": self.af_f, "ar_f": self.ar_f,
                "hist": np.asarray(h, np.float32)}

    def frame(self, seen, obs_true, x, driver_log=None) -> dict:
        out = self.deployable(seen, x)
        if self.oracle:
            log = driver_log or {}
            for k in FEATURE_GROUPS["oracle"]:
                if k[0] in log:
                    out[k[0]] = float(log[k[0]])
            a = getattr(obs_true, "slip_angle_deg", None)
            if a:
                out["true_af"] = 0.5 * (a[0] + a[1])
                out["true_ar"] = 0.5 * (a[2] + a[3])
        return out

    def vector(self, seen, x, groups) -> np.ndarray:
        d = self.deployable(seen, x)
        return np.concatenate([np.asarray(d[name], np.float32).reshape(n) for g in groups
                               for name, n in FEATURE_GROUPS[g]]) if groups else np.zeros(0, np.float32)


def teacher_state(teacher, t: float) -> dict:
    """The (trim) teacher's internal state for the oracle features, from the innermost driver."""
    from policy.collect import _unwrap
    d = _unwrap(teacher)
    out = {}
    log = getattr(d, "log", None) or {}
    for k in TEACHER_KEYS:
        if k in log:
            out[f"t_{k}"] = float(log[k])
    for k in ("thr", "brk"):
        if hasattr(d, k):
            out[f"t_{k}"] = float(getattr(d, k))
    st = getattr(d, "state", None)
    if st is not None and hasattr(st, "integ"):
        out["t_integ"] = float(st.integ)
    if hasattr(d, "t_turn"):
        out["t_turn"] = float(min(max(t - d.t_turn, 0.0), 5.0))
    return out


# ----------------------------------------------------------------------------------------------- export, driver
def export_x(net, path, mean, std, obs_source: str, groups, extra: dict | None = None):
    """ONNX of Normalized(net) with input obs [N, 74 + width] and experimental metadata."""
    import warnings
    import onnx
    import torch
    from policy.export import Normalized, _cpu
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n_in = len(np.asarray(mean).reshape(-1))
    base = n_in - group_width(groups)                 # the dataset's observation: 74 (v1/v2), 76 (v3), 92 (v4)
    sizes = {C.obs_size(v): v for v in (2, 3, 4)}
    if base not in sizes:
        raise ValueError(f"{n_in} inputs - {group_width(groups)} extras is not a contract observation")
    bv = sizes[base]
    wrapper = Normalized(_cpu(net), mean, std).eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(wrapper, (torch.zeros(2, n_in),), str(path), input_names=[C.ONNX_OBS],
                          output_names=[C.ONNX_ACT], dynamic_axes={C.ONNX_OBS: {0: "N"}, C.ONNX_ACT: {0: "N"}},
                          opset_version=C.ONNX_OPSET, dynamo=False, verbose=False)
    model = onnx.load(str(path))
    del model.metadata_props[:]
    extra = dict(extra or {})
    meta = {"contract": X_CONTRACT, "base_contract": C.CONTRACT, "base_contract_version": str(bv),
            "obs_layout": C.obs_layout_hash(bv), "obs_size": str(n_in), "x_groups": ",".join(groups),
            "obs_source": obs_source, "obs_mean": json.dumps([float(v) for v in mean]),
            "obs_std": json.dumps([float(v) for v in std]), **{k: str(v) for k, v in (extra or {}).items()}}
    for k, v in meta.items():
        e = model.metadata_props.add()
        e.key, e.value = k, v
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def parity_x(net, path, mean, std, inputs: np.ndarray, tolerance: float = 1e-5) -> dict:
    import onnxruntime as ort
    import torch
    from policy.export import Normalized, _cpu
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    w = Normalized(_cpu(net), mean, std).eval()
    x = np.ascontiguousarray(inputs, dtype=np.float32)
    (y,) = sess.run([C.ONNX_ACT], {C.ONNX_OBS: x})
    with torch.no_grad():
        yt = w(torch.from_numpy(x)).numpy()
    worst = float(np.abs(y - yt).max())
    return {"ok": worst <= tolerance, "max_abs": worst, "inputs": len(x)}


class XPolicyDriver:
    """An experimental policy with extra inputs (export_x). Same interface as PolicyDriver (bench factory make)."""

    def __init__(self, model_path, path, vehicle, course=None, stop_brake: float = 0.6):
        from policy.driver import make_session
        self.sess = make_session(model_path)
        meta = dict(self.sess.get_modelmeta().custom_metadata_map)
        try:
            bv = int(meta.get("base_contract_version", "0"))
            self.base_version = 4 if bv >= 4 else 3 if bv == 3 else 2
        except ValueError:
            self.base_version = 0
        if (meta.get("contract") != X_CONTRACT or not self.base_version
                or meta.get("obs_layout") != C.obs_layout_hash(self.base_version)):
            raise C.ContractError([f"not an {X_CONTRACT} model of a known contract layout"])
        self.meta = meta
        self.groups = [g for g in meta.get("x_groups", "").split(",") if g]
        self.obs_source = meta["obs_source"]
        self.path, self.vehicle, self.course = path, vehicle, course
        self.event = getattr(course, "kind", None) or "circuit"
        self.corridor = course.corridor(path) if course is not None and hasattr(course, "corridor") else None
        self.hist = C.ObsHistory(event=self.event)
        self.fb = FeatureBuilder(vehicle, oracle=False)
        self.stop_brake = float(stop_brake)
        self.stop_mode = False
        self.log: dict = {}
        self.n_in = int(meta["obs_size"])
        self.act_mode = meta.get("act_mode", "abs")
        self.steer_rate = float(meta.get("act_steer_rate", "0") or 0.0)
        if self.act_mode not in ("abs", "rate") or (self.act_mode == "rate" and self.steer_rate <= 0):
            raise C.ContractError([f"bad action semantics {self.act_mode} / {self.steer_rate}"])

    def reset(self) -> None:
        self.hist.reset()
        self.fb.reset()
        self.stop_mode = False

    def predicted_time(self) -> float:
        return float("nan")

    def act(self, seen):
        x = C.build_obs(seen, self.path, self.corridor, self.hist, self.base_version)
        z = np.concatenate([x, self.fb.vector(seen, x, self.groups)]).astype(np.float32)[None, :]
        (a,) = self.sess.run([C.ONNX_ACT], {C.ONNX_OBS: z})
        a = a[0]
        if not np.all(np.isfinite(a)):
            a = np.array([0.0, -1.0], np.float32)
        a = self.shape_action(a)
        cmd = C.action_to_command(a, int(getattr(seen, "gear", 1)), self.vehicle, float(getattr(seen, "rpm", 0.0)))
        if self.stop_mode:
            cmd.throttle, cmd.brake = 0.0, max(cmd.brake, self.stop_brake)
        self.hist.push(cmd)
        self.fb.executed(cmd)
        return cmd

    def shape_action(self, a) -> np.ndarray:
        """Network output -> [steer, long] (act_mode, slew limit; module docstring)."""
        a = np.asarray(a, np.float64).copy()
        prev = float(self.hist.actions[0][0])
        step = self.steer_rate * C.DT
        if self.act_mode == "rate":
            a[0] = prev + float(np.clip(a[0], -1.0, 1.0)) * step
        elif step > 0:
            a[0] = prev + float(np.clip(a[0] - prev, -step, step))
        a[0] = float(np.clip(a[0], -1.0, 1.0))
        return a

    def replace_executed(self, cmd) -> None:
        a = C.command_to_action(cmd)
        self.hist.actions[0] = (float(a[0]), float(a[1]))
        self.fb.hist[0] = (float(a[0]), float(a[1]))


def make(path, vehicle, params, course=None, model=None):
    """Bench factory (driver=policy.features:make,model=<x.onnx>,est=<obs_source spec>)."""
    if not model:
        raise RuntimeError("give the candidate model=<x.onnx>")
    return XPolicyDriver(model, path, vehicle, course=course)


# ----------------------------------------------------------------------------------------------- feature test
def label_rmse_by(net, mean, std, X, Y, keys, mask) -> dict:
    """Label RMSE (steer, long) of net on X[mask] per key value (+ 'all')."""
    import torch
    x = torch.from_numpy(((X[mask] - mean.astype(np.float32)) / std.astype(np.float32)).astype(np.float32))
    with torch.no_grad():
        p = np.concatenate([net(x[i:i + 65536]).numpy() for i in range(0, len(x), 65536)])
    e2 = (p - np.clip(Y[mask], -1, 1)) ** 2
    k = np.asarray(keys)[mask]
    out = {"all": [round(float(v), 4) for v in np.sqrt(e2.mean(0))]}
    for v in np.unique(k):
        out[str(v)] = [round(float(a), 4) for a in np.sqrt(e2[k == v].mean(0))]
    return out


def feature_test(data, variants, cfg, name: str, val: bool = True, workers: int = 2, verbose: bool = True) -> dict:
    """Same student (cfg) with each extra-input variant on the same episodes; label RMSE on held-out episodes
    per condition group, and (val) the closed-loop validation score of each."""
    from dataclasses import replace
    from policy.train import export_policy, inputs_of, load_many, split_episodes, train
    ds = load_many(data)
    cnames = np.array([c.split("/", 1)[-1] for c in ds.conds])
    keys = cnames[ds.cond]
    _, va = split_episodes(ds.ep, cfg.val_frac, cfg.seed)
    out = {"data": list(data), "frames": len(ds), "config": {"hidden": list(cfg.hidden), "epochs": cfg.epochs},
           "variants": {}}
    for v in variants:
        groups = tuple(g for g in v.split("+") if g and g != "base")
        net, mean, std, rep = train(ds, replace(cfg, extra=groups), verbose=False)
        r = {"groups": list(groups), "n_in": rep["n_in"], "train_s": rep["train_s"],
             "label_rmse": label_rmse_by(net, mean, std, inputs_of(ds, groups), ds.act_teacher, keys, va)}
        deployable = all(g in DEPLOYABLE for g in groups)
        if val and deployable:
            from policy.evaluate import validate
            path, par = export_policy(net, mean, std, f"{name}_{v.replace('+', '_')}", ds, rep, verbose=False)
            r["parity_max_abs"] = par["max_abs"]
            vr = validate(str(path), workers=workers)
            r["val"] = {k: vr[k] for k in ("all", "acl", "fsk")}
        out["variants"][v] = r
        if verbose:
            print(f"{v:28s} rmse {r['label_rmse']['all']} nominal {r['label_rmse'].get('nominal')} "
                  f"loc high {r['label_rmse'].get('loc high')}" + (f" | val {r['val']['all']}" if 'val' in r else ""),
                  flush=True)
    return out


def main(argv=None) -> int:
    import argparse
    from policy.collect import budget
    from policy.train import TrainConfig
    ap = argparse.ArgumentParser(description="feature test (docs/11 section 8)")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--variants", default="base,slip,slipf,rerr,hist10,slip+slipf+rerr+hist10,oracle,trueslip")
    ap.add_argument("--name", default="feat")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-val", dest="val", action="store_false")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    from lowprio import below_normal
    below_normal()
    w, _, _ = budget(4)
    cfg = TrainConfig(epochs=args.epochs, seed=args.seed)
    r = feature_test(args.data, args.variants.split(","), cfg, args.name, val=args.val, workers=w)
    Path(args.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
