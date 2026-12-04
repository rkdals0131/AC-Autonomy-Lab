"""Imitation datasets of the driving policy (contract `ac-drive-policy`, docs/09_policy_contract.md section 6).

    bridge/recordings/datasets/<name>/
        dataset.json        format, contract + version, obs_size, obs_source, teacher spec, conds, shard list
        shard_<prefix>_<k>.npz
            obs          float32 [F, obs_size]   contract.build_obs of the ESTIMATOR output (v4: 92, v3: 76, v1/v2: 74)
            act_teacher  float32 [F, 2]          what the teacher would do ([steer, long])
            act_exec     float32 [F, 2]          what was executed (BC: = teacher; DAgger: the student / mix)
            ep           int32   [F]             episode id (unique within the dataset)
            cond         int16   [F]             index into cond_names of this shard
            done         uint8   [F]             1 on the last frame of an episode
            t            float32 [F]             time since the episode start (s)
            cond_names   str     [C]
            meta         str     []              JSON: the writer's header (contract, teacher, obs_source, prefix)
            x_<name>     float32 [F] or [F, k]   optional per-frame extras (NOT part of the contract: research
                                                 features, teacher internals; docs/11). Missing values are NaN.

Workers write their own shards (unique prefix, an episode never spans two shards); the parent process calls
index_dataset() once they are done. Datasets never go into git (bridge/recordings/ is ignored).

Recording inside an episode (episode.run_episode(..., recorder=...), plan section 3.3):
    rec = DatasetRecorder(writer, path, corridor, event="skidpad", vehicle=veh, model_params=nominal_json,
                          estimator="st", cond="nominal", ep=17, teacher="exec")
    run_episode(env, driver, timer, start, recorder=rec); rec.finish()
The recorder runs its OWN estimator (same spec and nominal model as the driver's) on obs_seen and commits the
executed command, so the observation is the estimator output whatever the driver does internally.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from policy import contract as C

FORMAT = "laplab-dataset/1"
SHARD_GLOB = "shard_*.npz"


class DatasetWriter:
    """Buffers frames and writes a shard when an episode ends with >= shard_frames buffered."""

    def __init__(self, root, teacher: str, obs_source: str, prefix: str = "s", shard_frames: int = 50000,
                 extra: dict | None = None, version: int = C.CONTRACT_VERSION):
        """version: always CONTRACT_VERSION for recordings; 2 only for tests of v2 compatibility (74 inputs)."""
        if not obs_source.startswith(C.OBS_SOURCE_PREFIX):
            raise ValueError(f"obs_source must be '{C.OBS_SOURCE_PREFIX}<spec>'")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.prefix = str(prefix)
        self.shard_frames = int(shard_frames)
        self.n_obs = C.obs_size(version)
        self.header = {"format": FORMAT, "contract": C.CONTRACT, "contract_version": int(version),
                       "obs_size": self.n_obs, "act_size": C.ACT_SIZE, "obs_layout": C.obs_layout_hash(version),
                       "obs_source": obs_source, "teacher": teacher, "prefix": self.prefix, **(extra or {})}
        self.k = len(list(self.root.glob(f"shard_{self.prefix}_*.npz")))
        self._clear()
        self._ep: int | None = None
        self._t0 = 0.0
        self.frames_written = 0

    def _clear(self) -> None:
        self.obs, self.a_t, self.a_e, self.ep, self.cond, self.done, self.t = [], [], [], [], [], [], []
        self.cond_names: list[str] = []
        self.x: dict[str, list] = {}

    def begin_episode(self, ep: int, cond: str, t0: float = 0.0) -> None:
        if self._ep is not None:
            self.end_episode()
        self._ep, self._t0 = int(ep), float(t0)
        if cond not in self.cond_names:
            self.cond_names.append(cond)
        self._cond = self.cond_names.index(cond)

    def add(self, obs, act_teacher, act_exec, t: float = 0.0, extra: dict | None = None) -> None:
        if self._ep is None:
            raise RuntimeError("begin_episode() first")
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (self.n_obs,):
            raise ValueError(f"obs must be [{self.n_obs}]")
        self.obs.append(obs)
        self.a_t.append(np.asarray(act_teacher, dtype=np.float32).reshape(C.ACT_SIZE))
        self.a_e.append(np.asarray(act_exec, dtype=np.float32).reshape(C.ACT_SIZE))
        self.ep.append(self._ep)
        self.cond.append(self._cond)
        self.done.append(0)
        self.t.append(float(t) - self._t0)
        n = len(self.obs)
        for k, v in (extra or {}).items():
            v = np.asarray(v, dtype=np.float32).reshape(-1)
            col = self.x.get(k)
            if col is None:
                col = self.x[k] = [np.full(v.shape, np.nan, np.float32)] * (n - 1)
            col.append(v)
        for k, col in self.x.items():          # an extra missing in this frame
            if len(col) < n:
                col.append(np.full(col[0].shape, np.nan, np.float32))

    def end_episode(self) -> None:
        if self._ep is not None and self.done and self.ep[-1] == self._ep:
            self.done[-1] = 1
        self._ep = None
        if len(self.obs) >= self.shard_frames:
            self.flush()

    def flush(self) -> Path | None:
        if self._ep is not None:
            raise RuntimeError("flush() inside an episode (end_episode() first)")
        if not self.obs:
            return None
        path = self.root / f"shard_{self.prefix}_{self.k:05d}.npz"
        self.k += 1
        tmp = self.root / f"tmp_{path.name}"
        np.savez_compressed(tmp, obs=np.stack(self.obs), act_teacher=np.stack(self.a_t), act_exec=np.stack(self.a_e),
                            ep=np.asarray(self.ep, np.int32), cond=np.asarray(self.cond, np.int16),
                            done=np.asarray(self.done, np.uint8), t=np.asarray(self.t, np.float32),
                            cond_names=np.asarray(self.cond_names, dtype=str), meta=np.asarray(json.dumps(self.header)),
                            **{f"x_{k}": _stack_x(v) for k, v in self.x.items()})
        tmp.replace(path)
        self.frames_written += len(self.obs)
        self._clear()
        return path

    def close(self, index: bool = False) -> None:
        if self._ep is not None:
            self.end_episode()
        self.flush()
        if index:
            index_dataset(self.root)


def _stack_x(col: list) -> np.ndarray:
    a = np.stack(col).astype(np.float32)
    return a[:, 0] if a.shape[1] == 1 else a


def _shard_meta(z) -> dict:
    return json.loads(str(z["meta"]))


def index_dataset(root, teacher: str | None = None, extra: dict | None = None) -> dict:
    """Writes dataset.json from the shards (call once, after every writer has closed). The shards must agree on
    contract, version, layout, obs_source (and teacher, unless given here)."""
    root = Path(root)
    shards = sorted(root.glob(SHARD_GLOB))
    if not shards:
        raise FileNotFoundError(f"no {SHARD_GLOB} in {root}")
    conds: list[str] = []
    rows, heads = [], []
    eps: set[int] = set()
    frames = 0
    for p in shards:
        with np.load(p, allow_pickle=False) as z:
            h = _shard_meta(z)
            heads.append(h)
            n = int(z["obs"].shape[0])
            e = set(np.unique(z["ep"]).tolist())
            for c in z["cond_names"].tolist():
                if c not in conds:
                    conds.append(c)
        rows.append({"file": p.name, "frames": n, "episodes": len(e)})
        eps |= e
        frames += n
    h0 = heads[0]
    for k in ("contract", "contract_version", "obs_size", "act_size", "obs_layout", "obs_source"):
        vals = {json.dumps(h.get(k)) for h in heads}
        if len(vals) > 1:
            raise C.ContractError([f"shards disagree on {k}: {sorted(vals)}"], "dataset")
    teachers = sorted({h.get("teacher", "") for h in heads})
    out = {k: h0[k] for k in ("format", "contract", "contract_version", "obs_size", "act_size", "obs_layout",
                              "obs_source")}
    out.update({"teacher": teacher if teacher is not None else (teachers[0] if len(teachers) == 1 else teachers),
                "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                "frames": frames, "episodes": len(eps), "conds": conds, "shards": rows, **(extra or {})})
    (root / "dataset.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def dataset_problems(meta: dict) -> list[str]:
    p = []
    if meta.get("format") != FORMAT:
        p.append(f"format '{meta.get('format')}' != '{FORMAT}'")
    if meta.get("contract") != C.CONTRACT:
        p.append(f"contract '{meta.get('contract')}' != '{C.CONTRACT}'")
    ver = meta.get("contract_version")
    if ver not in C.SUPPORTED_VERSIONS:      # v1 / v2: the same observation and labels; v3: + measured steering
        p.append(f"contract_version {ver} not in {C.SUPPORTED_VERSIONS}")
        ver = C.CONTRACT_VERSION
    n = C.obs_size(ver)
    if meta.get("obs_size") != n or meta.get("act_size") != C.ACT_SIZE:
        p.append(f"sizes {meta.get('obs_size')}/{meta.get('act_size')} != {n}/{C.ACT_SIZE} (v{ver})")
    if meta.get("obs_layout") != C.obs_layout_hash(ver):
        p.append(f"obs_layout {meta.get('obs_layout')} != {C.obs_layout_hash(ver)} (v{ver})")
    return p


def layout_version(meta: dict) -> int:
    """The observation layout a dataset has: 4 for v4 (92 inputs), 3 for v3 (76), 2 for v1/v2 (74; their models
    export as v2)."""
    v = int(meta.get("contract_version", C.CONTRACT_VERSION))
    return 4 if v >= 4 else 3 if v == 3 else 2


@dataclass
class Dataset:
    obs: np.ndarray
    act_teacher: np.ndarray
    act_exec: np.ndarray
    ep: np.ndarray
    cond: np.ndarray          # index into conds
    done: np.ndarray
    t: np.ndarray
    conds: list[str]
    meta: dict
    x: dict = field(default_factory=dict)       # optional extras present in every shard (x_<name> -> name)

    def __len__(self) -> int:
        return int(self.obs.shape[0])

    @property
    def version(self) -> int:
        """The contract version a model trained on this dataset is exported with (layout_version)."""
        return layout_version(self.meta)

    def stats(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-dimension mean and std of obs (std floored at 1e-3; the event one-hot keeps mean 0 / std 1)."""
        mean = self.obs.mean(axis=0, dtype=np.float64)
        std = np.maximum(self.obs.std(axis=0, dtype=np.float64), 1e-3)
        ev = slice(C.OBS_EVENT_AT, C.OBS_EVENT_AT + len(C.EVENTS))
        mean[ev], std[ev] = 0.0, 1.0
        return mean, std


def load_dataset(root) -> Dataset:
    """All shards of a dataset (rejects another contract version / layout)."""
    root = Path(root)
    meta = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    p = dataset_problems(meta)
    if p:
        raise C.ContractError(p, "dataset")
    conds = list(meta["conds"])
    parts: dict[str, list] = {k: [] for k in ("obs", "act_teacher", "act_exec", "ep", "cond", "done", "t")}
    xs: dict[str, list] | None = None
    for row in meta["shards"]:
        with np.load(root / row["file"], allow_pickle=False) as z:
            names = z["cond_names"].tolist()
            remap = np.array([conds.index(c) for c in names], dtype=np.int16)
            for k in parts:
                v = z[k]
                parts[k].append(remap[v] if k == "cond" else v)
            keys = {k[2:] for k in z.files if k.startswith("x_")}
            if xs is None:
                xs = {k: [] for k in keys}
            for k in list(xs):                 # keep only extras that every shard has
                if k in keys:
                    xs[k].append(z[f"x_{k}"])
                else:
                    del xs[k]
    arr = {k: np.concatenate(v) for k, v in parts.items()}
    x = {k: np.concatenate(v) for k, v in (xs or {}).items()}
    return Dataset(conds=conds, meta=meta, x=x, **arr)


# ---------------------------------------------------------------------------------------------- recorder
class DatasetRecorder:
    """Frame recorder for run_episode(..., recorder=...) (plan section 3.3):
    on_frame(t, obs_true, obs_seen, cmd, shadows, driver_log).

    teacher: 'exec' (the executed command is the label: BC from the driving teacher) or the name of a shadow
    driver in `shadows` (DAgger: the student or a mix drives, the teacher runs in shadow; a frame where that
    shadow has no command (None) is skipped). Frames after on_phase('stop') or with driver_log['stop_mode'] true
    are skipped unless record_stop. on_episode_end / on_episode_abort (run_episode hooks) call finish(); a
    recorder records one episode."""

    def __init__(self, writer: DatasetWriter, path, corridor, event: str, vehicle=None, model_params: dict | None = None,
                 estimator: str | None = "st", cond: str = "nominal", ep: int = 0, teacher: str = "exec",
                 record_stop: bool = False, features=None):
        from estimator import StateEstimator, estimator_config
        self.writer, self.path, self.corridor = writer, path, corridor
        self.teacher, self.record_stop = teacher, record_stop
        self.features = features      # optional: features.frame(seen, obs_true, a_exec_prev_hist, driver_log) -> dict
        self.cond, self.ep = cond, int(ep)
        self.hist = C.ObsHistory(event=event)
        C.event_index(event)
        cfg = estimator_config(estimator)
        src = C.obs_source(estimator)
        if src != writer.header["obs_source"]:
            raise ValueError(f"recorder obs_source {src} != dataset {writer.header['obs_source']}")
        self.est = StateEstimator(vehicle, model_params, cfg) if cfg is not None else None
        self.frames = 0
        self.skipped = 0
        self.started = False
        self.stopped = False

    def on_episode_start(self, start_pose=None) -> None:
        self.stopped = False
        if self.features is not None:
            self.features.reset()

    def on_phase(self, phase: str) -> None:
        if phase == "stop":
            self.stopped = True

    def on_frame(self, t, obs_true, obs_seen, cmd, shadows=None, driver_log=None) -> None:
        if not self.started:
            self.writer.begin_episode(self.ep, self.cond, t0=float(t))
            self.started = True
        seen = self.est.update(obs_seen) if self.est is not None else obs_seen
        x = C.build_obs(seen, self.path, self.corridor, self.hist)
        a_exec = C.command_to_action(cmd)
        a_t = a_exec
        if self.teacher != "exec":
            shadows = shadows or {}
            if self.teacher not in shadows:
                raise KeyError(f"teacher shadow '{self.teacher}' missing (have {sorted(shadows)})")
            sh = shadows[self.teacher]
            a_t = None if sh is None else C.command_to_action(sh)     # None: the shadow had no command
        stop = self.stopped or bool((driver_log or {}).get("stop_mode", False))
        extra = self.features.frame(seen, obs_true, x, driver_log) if self.features is not None else None
        if a_t is not None and (self.record_stop or not stop):
            self.writer.add(x, a_t, a_exec, float(t), extra=extra)
            self.frames += 1
        else:
            self.skipped += 1
        self.hist.push(a_exec)
        if self.features is not None:
            self.features.executed(a_exec)
        if self.est is not None:
            self.est.commit(cmd)

    def on_episode_end(self, result=None) -> None:
        self.finish()

    def on_episode_abort(self, reason=None) -> None:
        """Interrupted (game paused, human takeover): the frames so far stay, the episode ends here."""
        self.finish()

    def finish(self) -> None:
        if self.started:
            self.writer.end_episode()
            self.started = False
