"""Behaviour cloning of a driving teacher (contract ac-drive-policy, docs/09 and docs/11_imitation.md).

  pixi run python apps/laplab/policy/train.py --data skid_bc0 --name skid_bc0_mlp
  pixi run python apps/laplab/policy/train.py --data skid_bc0 skid_dg1 skid_dg2 --name skid_dg2_mlp   # DAgger aggregate

Small MLP (PolicyMLP, default 2 x 256, ELU, tanh output) on the normalized observation; normalization from
Dataset.stats() of the training data (inside the exported graph). Loss: mean squared action error with a weight on
steering (steer_w). Validation: 10 % of the episodes (by episode, never frames of a training episode).
Labels: act_teacher (the teacher's command, executed or in shadow).
Output: bridge/recordings/models/policy/<name>.onnx (+ <name>.train.json), ONNX parity checked (<= 1e-5).
Device: CUDA when available and no live process holds the game lock; otherwise the CPU with 2 threads.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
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
    conds: list[str] = []
    for d in parts:
        conds += [c for c in d.conds if c not in conds]
    off = 0
    cols: dict[str, list] = {k: [] for k in ("obs", "act_teacher", "act_exec", "ep", "cond", "done", "t")}
    for d in parts:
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
    return Dataset(conds=conds, meta=meta, **arr)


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
    import torch
    from policy.export import PolicyMLP
    dev, threads = pick_device(cfg)
    torch.set_num_threads(threads)
    torch.manual_seed(cfg.seed)
    tr, va = split_episodes(ds.ep, cfg.val_frac, cfg.seed)
    if cfg.max_frames and tr.sum() > cfg.max_frames:
        idx = np.flatnonzero(tr)
        keep = np.random.default_rng(cfg.seed).choice(idx, cfg.max_frames, replace=False)
        tr = np.zeros_like(tr)
        tr[keep] = True
    sub = Dataset(obs=ds.obs[tr], act_teacher=ds.act_teacher[tr], act_exec=ds.act_exec[tr], ep=ds.ep[tr],
                  cond=ds.cond[tr], done=ds.done[tr], t=ds.t[tr], conds=ds.conds, meta=ds.meta)
    mean, std = sub.stats()
    m32, s32 = mean.astype(np.float32), std.astype(np.float32)

    def tensors(mask):
        x = torch.from_numpy(((ds.obs[mask] - m32) / s32).astype(np.float32))
        y = torch.from_numpy(np.clip(ds.act_teacher[mask], -1.0, 1.0).astype(np.float32))
        return x.to(dev), y.to(dev)

    xtr, ytr = tensors(tr)
    xva, yva = tensors(va) if va.any() else (None, None)
    hist = slice(C.OBS_HIST_AT, C.OBS_PREVIEW_AT)
    hist_sd = torch.from_numpy((cfg.hist_noise / s32[hist]).astype(np.float32)).to(dev) if cfg.hist_noise > 0 else None
    w = torch.tensor([cfg.steer_w, 1.0], device=dev)
    net = PolicyMLP(hidden=tuple(cfg.hidden)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    n = xtr.shape[0]
    steps = max(1, (n + cfg.batch - 1) // cfg.batch) * cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=cfg.lr_min)
    g = torch.Generator(device="cpu").manual_seed(cfg.seed)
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
            loss = (((net(xb) - ytr[b]) ** 2) * w).sum(1).mean() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach().item() * len(b)
        row = {"epoch": epoch + 1, "train_loss": tot / n}
        if xva is not None:
            vl, vr = evaluate(xva, yva)
            row.update({"val_loss": vl, "val_rmse_steer": float(vr[0]), "val_rmse_long": float(vr[1])})
        curve.append(row)
        if verbose and (epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == cfg.epochs):
            print(f"  epoch {epoch + 1:3d} train {row['train_loss']:.5f}" + (
                f" val {row['val_loss']:.5f} rmse steer {row['val_rmse_steer']:.4f} long {row['val_rmse_long']:.4f}"
                if xva is not None else "") + f"  {time.time() - t0:5.1f} s", flush=True)
    net = net.cpu().eval()
    rep = {"config": asdict(cfg), "device": dev, "threads": threads, "frames_train": int(tr.sum()),
           "frames_val": int(va.sum()), "episodes_train": int(len(np.unique(ds.ep[tr]))),
           "episodes_val": int(len(np.unique(ds.ep[va]))), "train_s": round(time.time() - t0, 1),
           "final": curve[-1] if curve else {}, "curve": curve}
    return net, mean, std, rep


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
    export(net, path, mean, std, obs_source=meta["obs_source"], extra=ex)
    rng = np.random.default_rng(1)
    sample = ds.obs[rng.choice(len(ds), size=min(4096, len(ds)), replace=False)]
    par = parity(net, path, mean, std, extra_obs=sample, verbose=verbose)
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
    args = ap.parse_args(argv)
    from lowprio import below_normal
    below_normal()
    cfg = TrainConfig(hidden=tuple(int(h) for h in args.hidden.split(",")), epochs=args.epochs, batch=args.batch,
                      lr=args.lr, steer_w=args.steer_w, hist_noise=args.hist_noise, seed=args.seed,
                      device=args.device)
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
