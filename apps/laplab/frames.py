"""Per-frame log of episodes: what the car did, what the driver saw, what it and its shadows commanded.

    rec = FrameRecorder("endu_trim_shadow", meta={"candidate": ..., "env": ..., "model": ...})
    res = run_episode(env, drv, timer, start, cfg, recorder=rec)     # one npz per episode
    rec.close()

Layout: bridge/recordings/frames/<name>/ (git-ignored) with
- meta.json: format, name, created, the caller's meta (candidate spec, shadows, env, model, condition, seed,
  contract version, ...) and one entry per episode (file, frames, result summary, shadow agreement);
- ep0000.npz, ep0001.npz, ...: arrays with one row per frame where a command was computed (60 Hz):
    t (N,)                       sim time (s)
    phase (N,) int8              0 scored part, 1 stopping after it
    true (N, 6), seen (N, 6)     x, y, yaw, vx, vy, yaw_rate (STATE_FIELDS); true = ground truth, seen = what the
                                 env delivered to the driver (noise.NoisyEnv estimate / the game's frame)
    seen_stamp (N,)              Obs.stamp of the seen frame (NaN: none)
    true_slip_angle, true_slip_ratio, true_wheel_load, seen_slip_angle (N, 4)   per wheel FL FR RL RR (NaN: none)
    cmd (N, 3), cmd_gear (N,)    executed command: steer, throttle, brake (CMD_FIELDS); gear request
    shadow__<name> (N, 3)        each shadow driver's command (NaN where it failed or gave none)
    log__<key> (N,)              numeric driver_log entries (NaN where missing)
Aborted episodes (Interrupted) are kept with result {"status": "aborted", "reason": ...}.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FRAMES_DIR = REPO / "bridge" / "recordings" / "frames"
FORMAT = "laplab-frames/1"
STATE_FIELDS = ("x", "y", "yaw", "vx", "vy", "yaw_rate")
CMD_FIELDS = ("steer", "throttle", "brake")
_NAN4 = (math.nan,) * 4


def _state(o) -> tuple:
    return (o.x, o.y, o.yaw, o.vx, o.vy, o.yaw_rate)


def _wheels(v) -> tuple:
    return tuple(float(a) for a in v) if v else _NAN4


def _cmd(c) -> tuple:
    return (float(c.steer), float(c.throttle), float(c.brake)) if c is not None else (math.nan,) * 3


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "x"


class FrameRecorder:
    def __init__(self, name: str, meta: dict | None = None, root: Path | str | None = None,
                 overwrite: bool = False):
        self.name = safe_name(name)
        self.dir = Path(root or FRAMES_DIR) / self.name
        if self.dir.exists() and any(self.dir.glob("ep*.npz")) and not overwrite:
            raise FileExistsError(f"{self.dir} already has episodes (pick another name or overwrite=True)")
        self.dir.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for f in self.dir.glob("ep*.npz"):
                f.unlink()
        self.meta = {"format": FORMAT, "name": self.name,
                     "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                     "state_fields": list(STATE_FIELDS), "cmd_fields": list(CMD_FIELDS),
                     **(meta or {}), "episodes": []}
        self.episode = 0
        self._rows: list | None = None
        self._write_meta()

    # ------------------------------------------------------------------ run_episode hooks
    def on_episode_start(self, start_pose=None) -> None:
        self._rows = []
        self._phase = 0
        self._start = [float(v) for v in start_pose] if start_pose is not None else None

    def on_phase(self, name: str) -> None:
        self._phase = 1 if name == "stop" else 0

    def on_frame(self, t, obs_true, obs_seen, cmd, shadows: dict, driver_log) -> None:
        if self._rows is None:          # used without on_episode_start
            self.on_episode_start()
        stamp = getattr(obs_seen, "stamp", None)
        log = {k: float(v) for k, v in (driver_log or {}).items()
               if isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool)}
        self._rows.append((float(t), self._phase, _state(obs_true), _state(obs_seen),
                           math.nan if stamp is None else float(stamp),
                           _wheels(obs_true.slip_angle_deg), _wheels(obs_true.slip_ratio),
                           _wheels(obs_true.wheel_load_n), _wheels(obs_seen.slip_angle_deg), _cmd(cmd),
                           int(getattr(cmd, "gear", -2)), {k: _cmd(c) for k, c in (shadows or {}).items()}, log))

    def on_episode_end(self, result: dict) -> None:
        self._flush(result)

    def on_episode_abort(self, reason: str) -> None:
        self._flush({"status": "aborted", "reason": reason})

    # ------------------------------------------------------------------ files
    def set_meta(self, **kw) -> None:
        self.meta.update(kw)
        self._write_meta()

    def close(self) -> None:
        if self._rows:
            self._flush({"status": "aborted", "reason": "recorder closed"})
        self._write_meta()

    def _flush(self, result: dict) -> None:
        rows, self._rows = self._rows or [], None
        n = len(rows)
        arr: dict[str, np.ndarray] = {
            "t": np.array([r[0] for r in rows], dtype=np.float64),
            "phase": np.array([r[1] for r in rows], dtype=np.int8),
            "true": np.array([r[2] for r in rows], dtype=np.float64).reshape(n, 6),
            "seen": np.array([r[3] for r in rows], dtype=np.float64).reshape(n, 6),
            "seen_stamp": np.array([r[4] for r in rows], dtype=np.float64),
            "true_slip_angle": np.array([r[5] for r in rows], dtype=np.float32).reshape(n, 4),
            "true_slip_ratio": np.array([r[6] for r in rows], dtype=np.float32).reshape(n, 4),
            "true_wheel_load": np.array([r[7] for r in rows], dtype=np.float32).reshape(n, 4),
            "seen_slip_angle": np.array([r[8] for r in rows], dtype=np.float32).reshape(n, 4),
            "cmd": np.array([r[9] for r in rows], dtype=np.float32).reshape(n, 3),
            "cmd_gear": np.array([r[10] for r in rows], dtype=np.int8),
        }
        shadow_names = sorted({k for r in rows for k in r[11]})
        agree = {}
        for k in shadow_names:
            a = np.array([r[11].get(k, (math.nan,) * 3) for r in rows], dtype=np.float32).reshape(n, 3)
            arr[f"shadow__{safe_name(k)}"] = a
            ok = np.isfinite(a).all(axis=1) & (arr["phase"] == 0)
            d = (a - arr["cmd"])[ok]
            agree[k] = {"frames": int(ok.sum()), "missing": int((~np.isfinite(a).all(axis=1)).sum()),
                        "steer_rmse": round(float(np.sqrt(np.mean(d[:, 0] ** 2))), 5) if len(d) else None,
                        "throttle_rmse": round(float(np.sqrt(np.mean(d[:, 1] ** 2))), 5) if len(d) else None,
                        "brake_rmse": round(float(np.sqrt(np.mean(d[:, 2] ** 2))), 5) if len(d) else None}
        log_keys = sorted({k for r in rows for k in r[12]})
        for k in log_keys:
            arr[f"log__{safe_name(k)}"] = np.array([r[12].get(k, math.nan) for r in rows], dtype=np.float64)
        fname = f"ep{self.episode:04d}.npz"
        np.savez_compressed(self.dir / fname, **arr)
        keep = ("status", "reason", "cost", "record_s", "record_rule", "lap_times", "timed_sum", "laps4",
                "total_time", "progress_m", "v_max", "lat_acc_max", "off_course", "predicted_s", "stop_m", "stopped",
                "stop_area", "crossings", "post_issue")
        summ = {k: result[k] for k in keep if k in result}
        if "cones_hit" in result:
            summ["cones"] = len(result["cones_hit"])
        entry = {"episode": self.episode, "file": fname, "frames": n, "start_pose": getattr(self, "_start", None),
                 "result": summ, "shadows": agree, "log_keys": log_keys}
        for k in ("condition", "seed", "attempts", "frames_skipped"):
            if k in result:
                entry[k] = result[k]
        self.meta["episodes"].append(entry)
        self.episode += 1
        self._write_meta()

    def _write_meta(self) -> None:
        tmp = self.dir / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=1, default=_json_default), encoding="utf-8")
        tmp.replace(self.dir / "meta.json")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_episode(path: Path | str) -> dict:
    """The arrays of one episode file as a dict."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
