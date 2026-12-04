"""Torch policy -> ONNX (contract `ac-drive-policy`, docs/09_policy_contract.md) and a torch vs onnxruntime parity check.

    from policy.export import PolicyMLP, export, parity
    net = PolicyMLP()                      # takes NORMALIZED obs, returns [steer, long] in [-1, 1]
    export(net, "bridge/recordings/models/policy/x.onnx", mean, std, obs_source="estimator:st")
    parity(net, path, mean, std)           # max |onnx - torch| <= 1e-5

The exported graph is Normalized(net): input `obs` float32 [N, OBS_SIZE] in raw units, (obs - mean) / std inside
the graph, output `act` float32 [N, 2]; opset 17; metadata_props from contract.onnx_metadata. The TorchScript
exporter (dynamo=False, verbose=False: the dynamo exporter's progress print fails on a cp949 console). Export
and parity run on the CPU. ONNX files live under bridge/recordings/models/, never in git.
"""
from __future__ import annotations

import copy
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from policy import contract as C


class PolicyMLP(nn.Module):
    """Small MLP policy: normalized obs -> tanh -> [steer, long]."""

    def __init__(self, obs_size: int = C.OBS_SIZE, hidden: tuple[int, ...] = (256, 256), act_size: int = C.ACT_SIZE):
        super().__init__()
        layers, n = [], obs_size
        for h in hidden:
            layers += [nn.Linear(n, h), nn.ELU()]
            n = h
        layers.append(nn.Linear(n, act_size))
        self.body = nn.Sequential(*layers)
        self.hidden = tuple(hidden)

    def forward(self, x):
        return torch.tanh(self.body(x))


class Normalized(nn.Module):
    """net((obs - mean) / std): the graph that is exported."""

    def __init__(self, net: nn.Module, mean, std):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.as_tensor(np.asarray(mean, dtype=np.float32)).reshape(1, -1))
        self.register_buffer("std", torch.as_tensor(np.asarray(std, dtype=np.float32)).reshape(1, -1))

    def forward(self, obs):
        return self.net((obs - self.mean) / self.std)


def _cpu(net: nn.Module) -> nn.Module:
    try:
        on_cpu = next(net.parameters()).device.type == "cpu"
    except StopIteration:
        on_cpu = True
    return net if on_cpu else copy.deepcopy(net).cpu()


def export(net: nn.Module, path, mean, std, obs_source: str, extra: dict | None = None,
           act_steer_rate: float = 0.0, version: int = C.CONTRACT_VERSION) -> Path:
    """Writes the ONNX file with the contract metadata (v2+: act_steer_rate, the steering slew limit the driver
    applies, normalized steer / s, 0: none; version: the layout of mean/std, 2 for 74 inputs); returns its path."""
    meta = C.onnx_metadata(obs_source, mean, std, extra, act_steer_rate=act_steer_rate, version=version)
    wrapper = Normalized(_cpu(net), mean, std).eval()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(2, C.obs_size(version))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(wrapper, (dummy,), str(path), input_names=[C.ONNX_OBS], output_names=[C.ONNX_ACT],
                          dynamic_axes={C.ONNX_OBS: {0: "N"}, C.ONNX_ACT: {0: "N"}}, opset_version=C.ONNX_OPSET,
                          dynamo=False, verbose=False)
    import onnx
    model = onnx.load(str(path))
    del model.metadata_props[:]
    for k, v in meta.items():
        e = model.metadata_props.add()
        e.key, e.value = k, v
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def random_obs(n: int, rng: np.random.Generator, size: int = C.OBS_SIZE) -> np.ndarray:
    """Observations in the contract's value ranges (for parity checks); size 74 / 76: the v1/v2 / v3 layout."""
    x = np.zeros((n, C.OBS_SIZE), dtype=np.float32)
    x[:, 0] = rng.uniform(0.0, 30.0, n)
    x[:, 1:5] = rng.normal(0.0, [0.5, 0.6, 3.0, 8.0], (n, 4))
    x[:, C.OBS_HIST_AT:C.OBS_PREVIEW_AT] = rng.uniform(-1.0, 1.0, (n, C.OBS_PREVIEW_AT - C.OBS_HIST_AT))
    nf = len(C.PREVIEW_FEATURES)
    pv = x[:, C.OBS_PREVIEW_AT:C.OBS_EVENT_AT].reshape(n, len(C.PREVIEW_M), nf)
    pv[:, :, 0] = rng.normal(0.0, 3.0, (n, len(C.PREVIEW_M)))
    pv[:, :, 1] = rng.uniform(-np.pi, np.pi, (n, len(C.PREVIEW_M)))
    pv[:, :, 2] = rng.normal(0.0, 0.05, (n, len(C.PREVIEW_M)))
    pv[:, :, 3:] = rng.uniform(0.5, 4.0, (n, len(C.PREVIEW_M), 2))
    x[np.arange(n), C.OBS_EVENT_AT + rng.integers(0, len(C.EVENTS), n)] = 1.0
    x[:, C.OBS_MEAS_AT] = rng.uniform(-1.0, 1.0, n)
    x[:, C.OBS_MEAS_AT + 1] = rng.normal(0.0, 2.0, n)
    x[:, C.OBS_V4_AT:C.OBS_V4_AT + 4] = rng.normal(0.0, 0.1, (n, 4))
    x[:, C.OBS_V4_AT + 4:] = np.tile(x[:, 1:5], len(C.HIST_LAGS)) + rng.normal(0.0, 0.2, (n, C.OBS_SIZE - C.OBS_V4_AT - 4))
    return np.ascontiguousarray(x[:, :size])


def parity(net: nn.Module, path, mean, std, extra_obs=None, seed: int = 0, tolerance: float = 1e-5,
           verbose: bool = True) -> dict:
    """Compares torch and onnxruntime (CPU) at batch sizes 1, 7, 256 (+ extra_obs); checks names, shapes,
    opset and metadata. Returns {"ok", "max_abs", "inputs", ...}."""
    import onnx
    import onnxruntime as ort
    wrapper = Normalized(_cpu(net), mean, std).eval()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    names = ([i.name for i in sess.get_inputs()], [o.name for o in sess.get_outputs()])
    shapes = ([i.shape for i in sess.get_inputs()], [o.shape for o in sess.get_outputs()])
    ok = names == ([C.ONNX_OBS], [C.ONNX_ACT])
    meta = dict(sess.get_modelmeta().custom_metadata_map)
    n_obs = C.obs_size(C.version_of(meta) or C.CONTRACT_VERSION)
    ok &= shapes == ([["N", n_obs]], [["N", C.ACT_SIZE]])
    opset = max(o.version for o in onnx.load(str(path)).opset_import if o.domain in ("", "ai.onnx"))
    ok &= opset == C.ONNX_OPSET
    problems = C.metadata_problems(meta)
    ok &= not problems
    rng = np.random.default_rng(seed)
    batches = [random_obs(n, rng, n_obs) for n in (1, 7, 256)]
    if extra_obs is not None and len(extra_obs):
        batches.append(np.ascontiguousarray(extra_obs, dtype=np.float32))
    worst, total = 0.0, 0
    for x in batches:
        (y,) = sess.run([C.ONNX_ACT], {C.ONNX_OBS: x})
        with torch.no_grad():
            yt = wrapper(torch.from_numpy(x)).numpy()
        ok &= y.shape == (len(x), C.ACT_SIZE) and y.dtype == np.float32
        worst = max(worst, float(np.abs(y - yt).max()))
        total += len(x)
    ok &= worst <= tolerance
    res = {"ok": bool(ok), "max_abs": worst, "inputs": total, "opset": opset, "names": names, "problems": problems}
    if verbose:
        print(f"parity: {total} inputs, max |onnx - torch| {worst:.2e} (tolerance {tolerance:.0e}), opset {opset}, "
              f"names {names}, metadata {'ok' if not problems else problems}: {'PASS' if ok else 'FAIL'}")
    return res
