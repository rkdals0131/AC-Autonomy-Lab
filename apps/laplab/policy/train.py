"""Behaviour cloning of a driving teacher (contract ac-drive-policy, docs/09 and docs/11_imitation.md).

  pixi run python apps/laplab/policy/train.py --data skid_bc0 --name skid_bc0_mlp
  pixi run python apps/laplab/policy/train.py --data skid_bc0 skid_dg1 skid_dg2 --name skid_dg2_mlp   # DAgger aggregate

Small MLP (PolicyMLP, default 2 x 256, ELU, tanh output) on the normalized observation; normalization from
Dataset.stats() of the training data (inside the exported graph). Loss: mean squared action error with a weight on
steering (steer_w). Validation: 10 % of the episodes (by episode, never frames of a training episode).
Labels: act_teacher (the teacher's command, executed or in shadow).
Output: bridge/recordings/models/policy/<name>.onnx (+ <name>.train.json), ONNX parity checked (<= 1e-5).
Device: CUDA when available and no live process holds the game lock; otherwise the CPU with 2 threads.

Stabilizers (docs/11 section 8): --recency r weights the frames of the k-th newest dataset by r^k (1: uniform);
--ensemble n trains n nets (seeds seed..seed+n-1) and exports their mean action as one graph; --checkpoints
10,20,30 keeps copies at those epochs (dagger.py picks one on the validation set).
Research inputs: --extra slip,slipf,... appends policy/features.py groups from the dataset extras and exports an
experimental 'ac-drive-policy-x' ONNX (not a v1 policy).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAPLAB = HERE.parent
REPO = LAPLAB.parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
if str(LAPLAB) not in sys.path:
    sys.path.insert(0, str(LAPLAB))

import numpy as np  # noqa: E402

from policy import contract as C  # noqa: E402
from policy.dataset import Dataset, load_dataset  # noqa: E402

DATASETS = REPO / "bridge" / "recordings" / "datasets"
POLICY_DIR = REPO / "bridge" / "recordings" / "models" / "policy"


@dataclass
class TrainConfig:
    hidden: tuple = (256, 256)
    epochs: int = 40
    batch: int = 1024
    lr: float = 1e-3
    lr_min: float = 3e-5            # cosine decay to this
    weight_decay: float = 1e-5
    steer_w: float = 4.0            # loss weight of the steering error (long: 1)
    val_frac: float = 0.1           # fraction of episodes held out
    hist_noise: float = 0.0         # std of noise on the action-history inputs during training (raw units)
    seed: int = 0
    device: str = "auto"            # auto | cpu | cuda
    threads: int = 0                # torch CPU threads (0: 2 while the game runs, else 4)
    max_frames: int = 0             # subsample to this many training frames (0: all)
    recency: float = 1.0            # weight of the k-th newest dataset's frames: recency^k
    ensemble: int = 1               # nets averaged in the exported graph
    checkpoints: tuple = ()         # epochs at which a copy is kept (besides the last)
    extra: tuple = ()               # policy/features.py groups appended to the observation
    act_mode: str = "abs"           # abs: action = [steer, long]; rate: action[0] = steering rate / steer_rate
    steer_rate: float = 0.0         # steering slew limit (normalized steer per s) in the driver; 0: none


def resolve_dataset(name_or_path) -> Path:
    p = Path(name_or_path)
    if (p / "dataset.json").exists():
        return p
    q = DATASETS / str(name_or_path)
    if (q / "dataset.json").exists():
        return q
    raise FileNotFoundError(f"no dataset '{name_or_path}' (looked in {p} and {q})")


def load_many(names) -> Dataset:
    """Concatenates datasets (same contract and obs_source); episode ids are made unique across them."""
    parts = [load_dataset(resolve_dataset(n)) for n in names]
    srcs = {d.meta["obs_source"] for d in parts}
    if len(srcs) > 1:
        raise C.ContractError([f"datasets disagree on obs_source: {sorted(srcs)}"], "dataset")
    vers = {d.version for d in parts}
    if len(vers) > 1:              # v1/v2 (74 inputs) and v3 (76) never mix
        raise C.ContractError([f"datasets disagree on the observation layout: v{sorted(vers)}"], "dataset")
    conds: list[str] = []
    for d in parts:
        conds += [c for c in d.conds if c not in conds]
    off = 0
    cols: dict[str, list] = {k: [] for k in ("obs", "act_teacher", "act_exec", "ep", "cond", "done", "t")}
    xkeys = set.intersection(*[set(d.x) for d in parts]) if parts else set()
    xs: dict[str, list] = {k: [] for k in xkeys}
    src = []
    for i, d in enumerate(parts):
        src.append(np.full(len(d), i, np.int16))
        for k in xkeys:
            xs[k].append(d.x[k])
        remap = np.array([conds.index(c) for c in d.conds], dtype=np.int16)
        ep = d.ep.astype(np.int64)
        u, inv = np.unique(ep, return_inverse=True)
        cols["ep"].append((inv + off).astype(np.int32))
        off += len(u)
        cols["cond"].append(remap[d.cond])
        for k in ("obs", "act_teacher", "act_exec", "done", "t"):
            cols[k].append(getattr(d, k))
    arr = {k: np.concatenate(v) for k, v in cols.items()}
    meta = {**parts[0].meta, "datasets": [str(n) for n in names],
            "teachers": sorted({json.dumps(d.meta.get("teacher")) for d in parts})}
    x = {k: np.concatenate(v) for k, v in xs.items()}
    x["_src"] = np.concatenate(src)                 # dataset index of each frame (recency weighting)
    return Dataset(conds=conds, meta=meta, x=x, **arr)


class Ensemble:
    """Mean action of several nets (built lazily as a torch Module)."""

    @staticmethod
    def make(nets):
        import torch
        from torch import nn

        class _Ens(nn.Module):
            def __init__(self, members):
                super().__init__()
                self.members = nn.ModuleList(members)

            def forward(self, x):
                return torch.stack([m(x) for m in self.members], 0).mean(0)
        return nets[0] if len(nets) == 1 else _Ens(nets).eval()


def action_labels(ds: Dataset, cfg: TrainConfig) -> np.ndarray:
    """Training targets. abs: the teacher's action. rate: steering = the rate that takes the last EXECUTED
    steering (observation history) to the teacher's steering in one frame, as a fraction of steer_rate (clipped
    to [-1, 1]: the driver integrates it, so the student learns to move at most at the limit)."""
    y = np.clip(ds.act_teacher, -1.0, 1.0).astype(np.float32)
    if cfg.act_mode == "abs":
        return y
    if cfg.act_mode != "rate" or cfg.steer_rate <= 0:
        raise ValueError("act_mode 'rate' needs steer_rate > 0")
    prev = ds.obs[:, C.OBS_HIST_AT]
    y = y.copy()
    y[:, 0] = np.clip((y[:, 0] - prev) / (cfg.steer_rate * C.DT), -1.0, 1.0)
    return y


def inputs_of(ds: Dataset, groups) -> np.ndarray:
    """The network input: the v1 observation (+ research extras)."""
    if not groups:
        return ds.obs
    from policy.features import matrix
    return np.concatenate([ds.obs, matrix(ds.x, groups)], axis=1)


def split_episodes(ep: np.ndarray, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (train, val) by episode."""
    u = np.unique(ep)
    rng = np.random.default_rng(seed)
    n_val = int(round(frac * len(u))) if len(u) > 1 else 0
    n_val = min(max(n_val, 1 if frac > 0 and len(u) > 1 else 0), len(u) - 1)
    val_eps = rng.choice(u, size=n_val, replace=False) if n_val else np.array([], dtype=u.dtype)
    val = np.isin(ep, val_eps)
    return ~val, val


def pick_device(cfg: TrainConfig) -> tuple[str, int]:
    from policy.collect import budget
    _, dev, h = budget()
    if cfg.device != "auto":
        dev = cfg.device
        if dev == "cuda" and h is not None:
            print("game lock held: training on the CPU instead of CUDA", flush=True)
            dev = "cpu"
    threads = cfg.threads or (2 if h is not None else 4)
    return dev, threads


def train(ds: Dataset, cfg: TrainConfig, verbose: bool = True):
    """Returns (net on the CPU, mean, std, report dict)."""
    net, mean, std, rep, _ = train_full(ds, cfg, verbose)
    return net, mean, std, rep


def train_full(ds: Dataset, cfg: TrainConfig, verbose: bool = True):
    """(net or ensemble on the CPU, mean, std, report, {epoch: net} checkpoints)."""
    dev, threads = pick_device(cfg)
    tr, va = split_episodes(ds.ep, cfg.val_frac, cfg.seed)
    if cfg.max_frames and tr.sum() > cfg.max_frames:
        idx = np.flatnonzero(tr)
        keep = np.random.default_rng(cfg.seed).choice(idx, cfg.max_frames, replace=False)
        tr = np.zeros_like(tr)
        tr[keep] = True
    sub = Dataset(obs=ds.obs[tr], act_teacher=ds.act_teacher[tr], act_exec=ds.act_exec[tr], ep=ds.ep[tr],
                  cond=ds.cond[tr], done=ds.done[tr], t=ds.t[tr], conds=ds.conds, meta=ds.meta)
    mean, std = sub.stats()
    X = inputs_of(ds, cfg.extra)
    Y = action_labels(ds, cfg)
    n_obs = ds.obs.shape[1]
    if X.shape[1] > n_obs:
        xe = X[tr, n_obs:].astype(np.float64)
        mean = np.concatenate([mean, xe.mean(0)])
        std = np.concatenate([std, np.maximum(xe.std(0), 1e-3)])
    wts = np.ones(len(ds), np.float32)
    if cfg.recency != 1.0 and "_src" in ds.x:
        srcs = ds.x["_src"].astype(np.int64)
        wts = (cfg.recency ** (srcs.max() - srcs)).astype(np.float32)
        wts /= wts[tr].mean()
    nets, ckpts, curves = [], {}, []
    for k in range(max(1, cfg.ensemble)):
        net_k, curve, ck = _fit(X, Y, wts, tr, va, mean, std, cfg, cfg.seed + k, dev, threads,
                                verbose and k == 0)
        nets.append(net_k)
        curves.append(curve)
        for e, m in ck.items():
            ckpts.setdefault(e, []).append(m)
    net = Ensemble.make(nets)
    ckpts = {e: Ensemble.make(ms) for e, ms in ckpts.items()}
    curve = curves[0]
    rep = {"config": asdict(cfg), "device": dev, "threads": threads, "frames_train": int(tr.sum()),
           "frames_val": int(va.sum()), "episodes_train": int(len(np.unique(ds.ep[tr]))),
           "episodes_val": int(len(np.unique(ds.ep[va]))), "train_s": round(sum(c[-1]["t"] for c in curves), 1),
           "final": curve[-1] if curve else {}, "curve": curve, "n_in": int(X.shape[1])}
    return net, mean, std, rep, ckpts


def _fit(X, Y, wts, tr, va, mean, std, cfg, seed, dev, threads, verbose):
    """One net; returns (net on the CPU, curve, {epoch: copy})."""
    import copy
    import torch
    from policy.export import PolicyMLP
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    m32, s32 = mean.astype(np.float32), std.astype(np.float32)

    def tensors(mask):
        x = torch.from_numpy(((X[mask] - m32) / s32).astype(np.float32))
        y = torch.from_numpy(np.clip(Y[mask], -1.0, 1.0).astype(np.float32))
        return x.to(dev), y.to(dev)

    wtr = torch.from_numpy(wts[tr]).to(dev)

    xtr, ytr = tensors(tr)
    xva, yva = tensors(va) if va.any() else (None, None)
    hist = slice(C.OBS_HIST_AT, C.OBS_PREVIEW_AT)
    hist_sd = torch.from_numpy((cfg.hist_noise / s32[hist]).astype(np.float32)).to(dev) if cfg.hist_noise > 0 else None
    w = torch.tensor([cfg.steer_w, 1.0], device=dev)
    net = PolicyMLP(obs_size=X.shape[1], hidden=tuple(cfg.hidden)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = xtr.shape[0]
    steps = max(1, (n + cfg.batch - 1) // cfg.batch) * cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=cfg.lr_min)
    g = torch.Generator(device="cpu").manual_seed(seed)
    ckpts = {}
    t0 = time.time()
    curve = []

    def evaluate(x, y):
        net.eval()
        with torch.no_grad():
            se = torch.zeros(2, device=dev)
            for i in range(0, x.shape[0], 65536):
                p = net(x[i:i + 65536])
                se += ((p - y[i:i + 65536]) ** 2).sum(0)
        net.train()
        mse = (se / x.shape[0]).cpu().numpy()
        return float((mse * w.cpu().numpy()).sum() / w.sum().item()), np.sqrt(mse)

    for epoch in range(cfg.epochs):
        perm = torch.randperm(n, generator=g).to(dev)
        tot = 0.0
        for i in range(0, n, cfg.batch):
            b = perm[i:i + cfg.batch]
            xb = xtr[b]
            if hist_sd is not None:
                xb = xb.clone()
                xb[:, hist] += torch.randn_like(xb[:, hist]) * hist_sd
            loss = ((((net(xb) - ytr[b]) ** 2) * w).sum(1) * wtr[b]).mean() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach().item() * len(b)
        row = {"epoch": epoch + 1, "train_loss": tot / n, "t": round(time.time() - t0, 1)}
        if epoch + 1 in cfg.checkpoints and epoch + 1 < cfg.epochs:
            ckpts[epoch + 1] = copy.deepcopy(net).cpu().eval()
        if xva is not None:
            vl, vr = evaluate(xva, yva)
            row.update({"val_loss": vl, "val_rmse_steer": float(vr[0]), "val_rmse_long": float(vr[1])})
        curve.append(row)
        if verbose and (epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == cfg.epochs):
            print(f"  epoch {epoch + 1:3d} train {row['train_loss']:.5f}" + (
                f" val {row['val_loss']:.5f} rmse steer {row['val_rmse_steer']:.4f} long {row['val_rmse_long']:.4f}"
                if xva is not None else "") + f"  {time.time() - t0:5.1f} s", flush=True)
    return net.cpu().eval(), curve, ckpts


def export_policy(net, mean, std, name: str, ds: Dataset, rep: dict, out_dir: Path | None = None,
                  extra: dict | None = None, verbose: bool = True) -> tuple[Path, dict]:
    """ONNX with the contract metadata + training provenance; parity on random and held-out observations."""
    from policy.export import export, parity
    out_dir = Path(out_dir) if out_dir is not None else POLICY_DIR
    path = out_dir / f"{name}.onnx"
    meta = ds.meta
    ex = {"run": name, "teacher": json.dumps(meta.get("teacher")), "datasets": ",".join(meta.get("datasets", [])),
          "hidden": ",".join(str(h) for h in rep["config"]["hidden"]),
          "est_delay_frames": json.dumps(meta.get("est_delay_frames")),
          "estimator_label": str(meta.get("estimator_label", "")),
          "frames_train": str(rep["frames_train"])}
    ex.update(extra or {})
    groups = tuple(rep["config"].get("extra") or ())
    rng = np.random.default_rng(1)
    idx = rng.choice(len(ds), size=min(4096, len(ds)), replace=False)
    act_mode = rep["config"].get("act_mode", "abs")
    rate = float(rep["config"].get("steer_rate", 0.0) or 0.0)
    if groups or act_mode != "abs":                 # experimental contract ac-drive-policy-x (features.py)
        ex.update({"act_mode": act_mode, "act_steer_rate": repr(rate)})
        from policy.features import export_x, parity_x
        export_x(net, path, mean, std, meta["obs_source"], groups, extra=ex)
        par = parity_x(net, path, mean, std, inputs_of(ds, groups)[idx])
        if verbose:
            print(f"parity (x): max {par['max_abs']:.2e}: {'PASS' if par['ok'] else 'FAIL'}", flush=True)
        return path, par
    ver = ds.version if ds.obs.shape[1] == C.obs_size(ds.version) else C.CONTRACT_VERSION
    if ds.obs.shape[1] != C.obs_size(ver):
        raise C.ContractError([f"dataset has {ds.obs.shape[1]} inputs, v{ver} has {C.obs_size(ver)}"], "dataset")
    export(net, path, mean, std, obs_source=meta["obs_source"], extra=ex, act_steer_rate=rate, version=ver)
    par = parity(net, path, mean, std, extra_obs=ds.obs[idx], verbose=verbose)
    return path, par


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="dataset names or directories (aggregated)")
    ap.add_argument("--name", required=True, help="model name (bridge/recordings/models/policy/<name>.onnx)")
    ap.add_argument("--hidden", default="256,256")
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--batch", type=int, default=TrainConfig.batch)
    ap.add_argument("--lr", type=float, default=TrainConfig.lr)
    ap.add_argument("--steer-w", type=float, default=TrainConfig.steer_w)
    ap.add_argument("--hist-noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--recency", type=float, default=1.0)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--extra", default="", help="research feature groups (policy/features.py), e.g. slip,slipf")
    ap.add_argument("--act-mode", choices=["abs", "rate"], default="abs")
    ap.add_argument("--steer-rate", type=float, default=0.0, help="steering slew limit, normalized steer per s")
    ap.add_argument("--steer-profile", default="", help="take --steer-rate from this vehicle profile (contract v2)")
    args = ap.parse_args(argv)
    if args.steer_profile and not args.steer_rate:
        from policy.driver import profile_steer_rate
        args.steer_rate = profile_steer_rate(args.steer_profile)
    from lowprio import below_normal
    below_normal()
    cfg = TrainConfig(hidden=tuple(int(h) for h in args.hidden.split(",")), epochs=args.epochs, batch=args.batch,
                      lr=args.lr, steer_w=args.steer_w, hist_noise=args.hist_noise, seed=args.seed,
                      device=args.device, recency=args.recency, ensemble=args.ensemble,
                      extra=tuple(g for g in args.extra.split(",") if g), act_mode=args.act_mode,
                      steer_rate=args.steer_rate)
    ds = load_many(args.data)
    print(f"{len(ds)} frames, {len(np.unique(ds.ep))} episodes from {args.data}", flush=True)
    net, mean, std, rep = train(ds, cfg)
    path, par = export_policy(net, mean, std, args.name, ds, rep, Path(args.out_dir) if args.out_dir else None)
    rep.update({"onnx": str(path), "parity": par, "datasets": args.data})
    path.with_suffix(".train.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(f"wrote {path}", flush=True)
    return 0 if par["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
