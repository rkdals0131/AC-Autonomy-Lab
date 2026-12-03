"""Sim-gap metrics: how far DynEnv (a fitted model, optionally with a residual) is from the game, in closed loop.

  pixi run python apps/laplab/gapeval.py --model bridge/recordings/models/<car>_v1.json
      [--residual r.npz] [--sessions default | a,b,c] [--maneuver-session sysid_map1] [--workers 3]
      [-o bridge/recordings/models/gap/<model>.json]

Every logged trial of the given laptune sessions (bridge/recordings/laptune/<session>/trials.jsonl, written by the
game tuner) is driven again in DynEnv with the same course, driver and parameters, and the two results are
compared. The course is rebuilt from the session's meta.json (every meta key that is a make_course argument is
passed on, e.g. driver, scoring, transitions); the driver is course.make_driver when the course has one, else
PathDriver. The circle maneuvers of an identification session (maneuvers.py, bridge/recordings/sysid/) are driven
in DynEnv too, for the limit lateral acceleration per radius. Workers run at below-normal priority (lowprio.py).

Every later model change (structured grip refit, NN residual) is judged with this one tool and this schema.

gap.json (format "laplab-gap/1"):
  format, created, tool, seconds
  model     {file, name, format, sha256}          residual  {file, sha256, applied} | null
  config    {sessions, maneuver_session, radii, max_trials, workers, transfer}
  sessions  {<session>: {event, track_id, driver (class actually used), driver_requested, n, metrics, note, trials[]}}
  events    {<event>: metrics over all trials of that event (+ note)}   (events: skidpad, launch, accel, circuit)
  maneuver_limit_ay  {session, rows[{radius_m, game_ay_max_median, game_ay_max_min, game_ay_max_max,
                      game_v_limit_median, game_sa_f_max_median, model_ay_max, model_v_limit, model_sa_f_max,
                      model_status, ay_error}], max_abs_ay_error} | null
  transfer  {<name>: {sessions, groups[{label, n, game_cost_mean, model_cost_mean, game_cones_mean,
             model_cones_mean, game_rank, model_rank}], ranking_match, kendall_tau}}
  endurance {game_dnf, reproduced (model DNF too), reproduced_located (and within location_tol_m of the game's DNF
             progress), rate (= located / game_dnf; valid needs >= 2/3), rate_any, false_dnf, game_finishers,
             dnf_locations[], valid, verdict}
  summary   flat dict of headline numbers (see summarize())
metrics (per session and per event):
  n, game_dnf, model_dnf, dnf_tp, dnf_tp_located (same place, +-25 m progress), dnf_precision, dnf_recall, false_dnf_rate,
  spearman_cost (all trials, DNF costs included), spearman_cost_finishers (both finished),
  n_lap, lap_err_median_s, lap_err_abs_median_s, lap_err_abs_p90_s (model - game, mean timed lap, both finished),
  cost_err_median_s (both finished, cone penalties included),
  n_traj, d_corr_median, d_rmse_median_m (lateral offset d(s) from the course reference, resampled on the
  distance travelled, game vs model), peak_sa_f_game_median, peak_sa_f_model_median, peak_sa_f_err_median_deg,
  peak_sa_f_corr (largest |front slip angle| per trial, degrees), circle_ay_err_median (skidpad).
trial rows: trial, kind, game_status, model_status, game_reason, model_reason, game_cost, model_cost, game_laps,
  model_laps, lap_err_s, game_cones, model_cones, game_progress_m, model_progress_m, game_ay, model_ay, d_corr,
  d_rmse_m, peak_sa_f_game, peak_sa_f_model, driver.
Null means "not defined" (no DNF to recall, no trajectory, fewer than 3 points for a rank correlation).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import inspect
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

REPO = HERE.parents[1]
LAPTUNE = REPO / "bridge" / "recordings" / "laptune"
SYSID = REPO / "bridge" / "recordings" / "sysid"
GAP_DIR = REPO / "bridge" / "recordings" / "models" / "gap"
FORMAT = "laplab-gap/1"

DEFAULT_SESSIONS = ("skid_night1", "skid_night2", "trim_night1", "launch_night1", "map_skid_game1",
                    "map_skid_transfer", "map_skid_game_fromC", "map_accel_game1", "map_circuit2",
                    "map_circuit2_replay", "map_circuit2_replay8")
DEFAULT_RADII = (8.0, 12.0, 20.0, 35.0)
# transfer comparisons: sets of parameters replayed alternately in the game. Labels come from the sources
# (session, trial id or "best") when their parameters match, else set1, set2, ... in order of appearance.
DEFAULT_TRANSFER = {
    "skidpad_ABC": {"sessions": ["map_skid_transfer"],
                    "labels": {"A": ["map_skid_game1", "best"], "B": ["map_skid_dyn1", "best"],
                               "C": ["map_skid_dynrob1", "best"]}},
    "circuit_replays": {"sessions": ["map_circuit2_replay", "map_circuit2_replay8"],
                        "labels": {"t00004": ["map_circuit2", "t00004"], "t00008": ["map_circuit2", "t00008"]}},
}
ENDURANCE_MIN_RATE = 2.0 / 3.0
DNF_LOCATION_TOL_M = 25.0
# known caveats of logged sessions, copied into gap.json (sessions.<name>.note and events.<event>.note)
SESSION_NOTES = {
    "launch_night1": "AC auto-clutch start value was random (0 / 0.13 / 0.31) before the fix: three launch modes "
                     "mixed in the game results, not logged per trial; cost ranks are not meaningful",
    "map_accel_game1": "AC auto-clutch start value was random (0 / 0.13 / 0.31) before the fix: three launch modes "
                       "mixed in the game results (4.35 / 4.58 s bimodality), not logged per trial; cost ranks are "
                       "not meaningful",
}
EVENT_NOTES = {"accel": SESSION_NOTES["map_accel_game1"], "launch": SESSION_NOTES["launch_night1"]}
D_STEP_M = 0.5


# ============================================================================ helpers
def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spearman(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def pearson(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() < 1e-9 or b.std() < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def load_session(sess: str | Path) -> tuple[Path, dict, list[dict]]:
    sdir = Path(sess) if Path(sess).is_dir() else LAPTUNE / str(sess)
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    trials = [json.loads(l) for l in (sdir / "trials.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return sdir, meta, [t for t in trials if "cost" in t and "params" in t]


def course_kwargs(meta: dict) -> dict:
    """make_course arguments from a session's meta.json: every meta key that is a make_course parameter
    (so new course options recorded by the tuner are picked up), plus timed_length_m -> accel_length_m."""
    from courses import make_course
    names = set(inspect.signature(make_course).parameters) - {"track_id", "vehicle"}
    kw = {k: v for k, v in meta.items() if k in names}
    if meta.get("timed_length_m") is not None and "accel_length_m" in names:
        kw["accel_length_m"] = meta["timed_length_m"]
    return kw


def traj_columns(traj: dict | None) -> dict[str, np.ndarray] | None:
    if not traj or not traj.get("traj"):
        return None
    a = np.asarray(traj["traj"], dtype=float)
    if a.ndim != 2 or len(a) < 2:
        return None
    return {f: a[:, i] for i, f in enumerate(traj["traj_fields"]) if i < a.shape[1]}


def offset_trace_metrics(game: dict | None, model: dict | None, step: float = D_STEP_M) -> dict:
    """d(s) of game and model resampled on the distance travelled from the common start; Pearson r and RMSE."""
    g, m = traj_columns(game), traj_columns(model)
    out = {"d_corr": None, "d_rmse_m": None}
    if g is None or m is None or "d" not in g or "d" not in m:
        return out
    sg = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(g["x"]), np.diff(g["y"])))])
    sm = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(m["x"]), np.diff(m["y"])))])
    s_end = min(sg[-1], sm[-1])
    if s_end < 10 * step:
        return out
    grid = np.arange(0.0, s_end, step)
    dg = np.interp(grid, sg, g["d"])
    dm = np.interp(grid, sm, m["d"])
    out["d_corr"] = _r(pearson(dg, dm), 4)
    out["d_rmse_m"] = _r(float(np.sqrt(np.mean((dg - dm) ** 2))), 4)
    return out


def peak_front_slip(traj: dict | None) -> float | None:
    c = traj_columns(traj)
    if c is None or "sa_f" not in c:
        return None
    return _r(float(np.max(np.abs(c["sa_f"]))), 3)


def mean_lap(laps) -> float | None:
    return float(np.mean(laps)) if laps else None


# ============================================================================ worker side
_W: dict = {}


def _worker_init(params_json: str) -> None:
    from lowprio import below_normal
    below_normal()
    _W.clear()
    _W["params"] = json.loads(params_json)


def _env(vehicle=None):
    from dynenv import DynEnv
    return DynEnv(copy.deepcopy(_W["params"]), vehicle)


def make_episode_driver(course, path, vehicle, params):
    """The driver the tuner used: the course's own driver when it has one, else PathDriver."""
    from driver import PathDriver
    if hasattr(course, "make_driver"):
        return course.make_driver(path, vehicle, params)
    return PathDriver(path, vehicle, params)


def replay_trial(env, course, vehicle, tr: dict, traj_hz: float = 10.0) -> tuple[dict, dict | None]:
    """One logged trial driven again in `env`. Returns (row in dynfit's closed-loop format + driver, model traj)."""
    from driver import default_params as drv_defaults
    from episode import EpisodeConfig, run_episode
    p = {**drv_defaults(), **tr["params"]}
    path = course.path(p)
    drv = make_episode_driver(course, path, vehicle, p)
    res = run_episode(env, drv, course.make_timer(path), course.start_pose(path), EpisodeConfig(traj_hz=traj_hz))
    traj = {k: res.pop(k) for k in ("traj_fields", "traj") if k in res} or None
    row = {"trial": tr["trial"], "kind": tr.get("kind"), "game_status": tr["status"], "game_cost": tr["cost"],
           "game_laps": tr.get("lap_times", []), "game_reason": tr.get("reason"),
           "model_status": res["status"], "model_cost": res["cost"],
           "model_laps": res.get("lap_times", []), "model_reason": res.get("reason"),
           "game_ay": tr.get("lat_acc_circle_median"), "model_ay": res.get("lat_acc_circle_median"),
           "game_cones": len(tr.get("cones_hit", [])), "model_cones": len(res.get("cones_hit", [])),
           "game_progress_m": tr.get("progress_m"), "model_progress_m": res.get("progress_m"),
           "driver": type(drv).__name__}
    return row, traj


def _course_for(meta: dict):
    from courses import make_course
    from driver import VehicleInfo
    kw = course_kwargs(meta)
    key = json.dumps([meta["track_id"], kw], sort_keys=True, default=str)
    if _W.get("course_key") != key:
        vehicle = VehicleInfo()
        _W["course_key"] = key
        _W["course"] = (vehicle, make_course(meta["track_id"], vehicle, **kw), _env(vehicle))
    return _W["course"]


def _trial_job(job) -> dict:
    meta, tr, game_traj_path = job
    vehicle, course, env = _course_for(meta)
    row, mtraj = replay_trial(env, course, vehicle, tr)
    gtraj = None
    if game_traj_path and Path(game_traj_path).exists():
        gtraj = json.loads(Path(game_traj_path).read_text(encoding="utf-8"))
    row.update(offset_trace_metrics(gtraj, mtraj))
    row["peak_sa_f_game"] = peak_front_slip(gtraj)
    row["peak_sa_f_model"] = peak_front_slip(mtraj)
    gl, ml = mean_lap(row["game_laps"]), mean_lap(row["model_laps"])
    both = row["game_status"] == "ok" and row["model_status"] == "ok"
    row["lap_err_s"] = _r(ml - gl, 4) if both and gl is not None and ml is not None else None
    return row


def _maneuver_job(job) -> dict:
    import maneuvers as mv
    area_d, params = job
    env = _env()
    man = mv.make("circle", **params)
    rec = mv.run_maneuver(env, man, mv.Area(**area_d), env.vehicle, mv.RunConfig(traj_hz=0.0))
    return {"r": float(params["r"]), "dir": int(params["dir"]), "status": rec["status"],
            "ay_max": rec["ay_max"], "v_limit": rec["marks"].get("v_limit"), "sa_f_max": rec["sa_f_max"]}


# ============================================================================ metrics
def trial_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    gc = np.array([r["game_cost"] for r in rows], float)
    mc = np.array([r["model_cost"] for r in rows], float)
    g_dnf = np.array([r["game_status"] != "ok" for r in rows])
    m_dnf = np.array([r["model_status"] != "ok" for r in rows])
    both = ~g_dnf & ~m_dnf
    tp = int((g_dnf & m_dnf).sum())
    lap = np.array([r["lap_err_s"] for r in rows if r.get("lap_err_s") is not None], float)
    cost_err = mc[both] - gc[both]
    dc = np.array([r["d_corr"] for r in rows if r.get("d_corr") is not None], float)
    dr = np.array([r["d_rmse_m"] for r in rows if r.get("d_rmse_m") is not None], float)
    sa = np.array([(r["peak_sa_f_game"], r["peak_sa_f_model"]) for r in rows
                   if r.get("peak_sa_f_game") is not None and r.get("peak_sa_f_model") is not None], float)
    ay = np.array([(r["game_ay"], r["model_ay"]) for r in rows if r.get("game_ay") and r.get("model_ay")], float)
    med = lambda a: _r(float(np.median(a))) if len(a) else None  # noqa: E731
    out = {"n": len(rows), "game_dnf": int(g_dnf.sum()), "model_dnf": int(m_dnf.sum()), "dnf_tp": tp,
           "dnf_tp_located": int(sum(dnf_located(r) for r in rows)),
           "dnf_precision": _r(tp / m_dnf.sum(), 3) if m_dnf.sum() else None,
           "dnf_recall": _r(tp / g_dnf.sum(), 3) if g_dnf.sum() else None,
           "false_dnf_rate": _r((m_dnf & ~g_dnf).sum() / max((~g_dnf).sum(), 1), 3),
           "spearman_cost": _r(spearman(gc, mc)),
           "spearman_cost_finishers": _r(spearman(gc[both], mc[both])) if both.sum() >= 3 else None,
           "n_lap": int(len(lap)), "lap_err_median_s": med(lap), "lap_err_abs_median_s": med(np.abs(lap)),
           "lap_err_abs_p90_s": _r(float(np.percentile(np.abs(lap), 90))) if len(lap) else None,
           "cost_err_median_s": med(cost_err),
           "n_traj": int(len(dc)), "d_corr_median": med(dc), "d_rmse_median_m": med(dr),
           "peak_sa_f_game_median": med(sa[:, 0]) if len(sa) else None,
           "peak_sa_f_model_median": med(sa[:, 1]) if len(sa) else None,
           "peak_sa_f_err_median_deg": med(sa[:, 1] - sa[:, 0]) if len(sa) else None,
           "peak_sa_f_corr": _r(pearson(sa[:, 0], sa[:, 1])) if len(sa) else None,
           "circle_ay_err_median": med(ay[:, 1] - ay[:, 0]) if len(ay) else None}
    return out


def game_limit_table(runs: list[dict], radii=DEFAULT_RADII) -> dict[float, dict]:
    """Game circle-ramp runs grouped by radius: median / range of the peak lateral acceleration (|vx r|)."""
    out = {}
    for R in radii:
        rs = [r for r in runs if r.get("kind") == "circle" and abs(float(r["params"]["r"]) - R) < 1e-6
              and r.get("status") == "ok"]
        if not rs:
            continue
        ay = np.array([r["ay_max"] for r in rs], float)
        vl = np.array([r["marks"].get("v_limit") for r in rs if r.get("marks", {}).get("v_limit")], float)
        out[R] = {"n": len(rs), "ay_med": float(np.median(ay)), "ay_min": float(ay.min()), "ay_max": float(ay.max()),
                  "v_limit_med": float(np.median(vl)) if len(vl) else None,
                  "sa_f_med": float(np.median([r["sa_f_max"] for r in rs])),
                  "params": [dict(r["params"]) for r in rs]}
    return out


def limit_ay_rows(game: dict[float, dict], model_runs: list[dict]) -> dict:
    rows = []
    for R, g in game.items():
        ms = [m for m in model_runs if abs(m["r"] - R) < 1e-6]
        ok = [m for m in ms if m["status"] == "ok"] or ms
        may = float(np.median([m["ay_max"] for m in ok])) if ok else None
        mvl = [m["v_limit"] for m in ok if m.get("v_limit")]
        rows.append({"radius_m": R, "game_n": g["n"], "game_ay_max_median": _r(g["ay_med"], 3),
                     "game_ay_max_min": _r(g["ay_min"], 3), "game_ay_max_max": _r(g["ay_max"], 3),
                     "game_v_limit_median": _r(g["v_limit_med"], 3) if g["v_limit_med"] else None,
                     "game_sa_f_max_median": _r(g["sa_f_med"], 2),
                     "model_ay_max": _r(may, 3) if may is not None else None,
                     "model_v_limit": _r(float(np.median(mvl)), 3) if mvl else None,
                     "model_sa_f_max": _r(float(np.median([m["sa_f_max"] for m in ok])), 2) if ok else None,
                     "model_status": sorted({m["status"] for m in ms}),
                     "ay_error": _r(may - g["ay_med"], 3) if may is not None else None})
    errs = [abs(r["ay_error"]) for r in rows if r["ay_error"] is not None]
    return {"rows": rows, "max_abs_ay_error": _r(max(errs), 3) if errs else None}


def _params_key(p: dict, names) -> tuple:
    return tuple(round(float(p.get(k, 0.0)), 6) for k in names)


def _source_params(spec) -> dict | None:
    sess, which = spec
    sdir = LAPTUNE / sess
    try:
        if which == "best":
            return json.loads((sdir / "best.json").read_text(encoding="utf-8"))["params"]
        for t in load_session(sdir)[2]:
            if t["trial"] == which:
                return t["params"]
    except (OSError, KeyError, ValueError):
        return None
    return None


def transfer_ranking(rows: list[dict], params_by_trial: dict[str, dict], names, labels: dict | None = None) -> dict:
    """Parameter sets replayed alternately: mean game and model cost per set, ranks, and whether they agree."""
    labels = labels or {}
    src = {lab: _source_params(spec) for lab, spec in labels.items()}
    groups: dict[tuple, dict] = {}
    for r in rows:
        k = _params_key(params_by_trial[r["trial"]], names)
        g = groups.setdefault(k, {"rows": []})
        g["rows"].append(r)
    out = []
    for i, (k, g) in enumerate(groups.items()):
        lab = next((lab for lab, p in src.items() if p is not None and _params_key(p, names) == k), f"set{i + 1}")
        rs = g["rows"]
        out.append({"label": lab, "n": len(rs),
                    "game_cost_mean": _r(np.mean([r["game_cost"] for r in rs])),
                    "model_cost_mean": _r(np.mean([r["model_cost"] for r in rs])),
                    "game_cones_mean": _r(np.mean([r["game_cones"] for r in rs]), 2),
                    "model_cones_mean": _r(np.mean([r["model_cones"] for r in rs]), 2),
                    "game_dnf": sum(r["game_status"] != "ok" for r in rs),
                    "model_dnf": sum(r["model_status"] != "ok" for r in rs)})
    gc = np.array([g["game_cost_mean"] for g in out], float)
    mc = np.array([g["model_cost_mean"] for g in out], float)
    gr, mr = np.argsort(np.argsort(gc)), np.argsort(np.argsort(mc))
    for g, a, b in zip(out, gr, mr):
        g["game_rank"], g["model_rank"] = int(a) + 1, int(b) + 1
    tau = None
    if len(out) >= 2:
        from scipy.stats import kendalltau
        tau = _r(float(kendalltau(gc, mc).statistic)) if np.ptp(gc) > 0 and np.ptp(mc) > 0 else None
    return {"groups": sorted(out, key=lambda g: g["label"]), "ranking_match": bool(len(out) >= 2 and (gr == mr).all()),
            "kendall_tau": tau}


def dnf_located(r: dict, tol_m: float = DNF_LOCATION_TOL_M) -> bool:
    """Both DNF, and the model went off within tol_m of the progress where the game did."""
    if r["game_status"] == "ok" or r["model_status"] == "ok":
        return False
    gp, mp = r.get("game_progress_m"), r.get("model_progress_m")
    return gp is not None and mp is not None and abs(mp - gp) <= tol_m


def endurance_verdict(rows: list[dict], tol_m: float = DNF_LOCATION_TOL_M) -> dict:
    """Endurance DNF reproduction. `reproduced`: the model also DNFs; `reproduced_located`: and at the same place
    (progress within tol_m). Validity uses the located rate: a model DNF in another corner is not a reproduction."""
    g = [r for r in rows if r["game_status"] != "ok"]
    rep = sum(r["model_status"] != "ok" for r in g)
    loc = sum(dnf_located(r, tol_m) for r in g)
    false = sum(r["model_status"] != "ok" and r["game_status"] == "ok" for r in rows)
    base = {"game_dnf": len(g), "reproduced": rep, "reproduced_located": loc, "location_tol_m": tol_m,
            "false_dnf": false, "game_finishers": len(rows) - len(g),
            "dnf_locations": [{"trial": r["trial"], "game_progress_m": r.get("game_progress_m"),
                               "model_status": r["model_status"], "model_progress_m": r.get("model_progress_m")}
                              for r in g]}
    if not rows:
        return {**base, "rate": None, "rate_any": None, "valid": None, "verdict": "no endurance sessions evaluated"}
    if not g:
        return {**base, "rate": None, "rate_any": None, "valid": None, "verdict": "no game DNF to reproduce"}
    rate = loc / len(g)
    valid = rate >= ENDURANCE_MIN_RATE - 1e-9
    head = "endurance DNFs reproduced" if valid else "ENDURANCE IN DYNENV INVALID: game DNFs reproduced"
    verdict = (f"{head} {loc}/{len(g)} at the same place (+-{tol_m:g} m), {rep}/{len(g)} anywhere"
               + ("" if valid else " (< 2/3)") + f"; false DNFs {false}/{len(rows) - len(g)} game finishers")
    return {**base, "rate": _r(rate, 3), "rate_any": _r(rep / len(g), 3), "valid": bool(valid), "verdict": verdict}


def summarize(gap: dict) -> dict:
    s = {}
    for ev, m in gap["events"].items():
        for k in ("spearman_cost", "dnf_recall", "dnf_precision", "lap_err_abs_median_s", "d_corr_median",
                  "peak_sa_f_err_median_deg"):
            s[f"{ev}.{k}"] = m.get(k)
    lim = gap.get("maneuver_limit_ay")
    if lim:
        s["limit_ay.max_abs_error"] = lim["max_abs_ay_error"]
        for r in lim["rows"]:
            s[f"limit_ay.r{r['radius_m']:g}.error"] = r["ay_error"]
    for name, t in gap.get("transfer", {}).items():
        s[f"transfer.{name}.ranking_match"] = t["ranking_match"]
    e = gap.get("endurance") or {}
    s["endurance.dnf_reproduction_rate"] = e.get("rate")
    s["endurance.dnf_reproduction_rate_any"] = e.get("rate_any")
    s["endurance.valid"] = e.get("valid")
    return s


# ============================================================================ driver
def evaluate(params: dict, sessions=DEFAULT_SESSIONS, maneuver_session: str | Path | None = "sysid_map1",
             radii=DEFAULT_RADII, max_trials: int = 0, workers: int = 3, transfer=None, log=print) -> dict:
    """Runs everything and returns the gap dict without the model/residual header (see main)."""
    from lowprio import below_normal
    transfer = DEFAULT_TRANSFER if transfer is None else transfer
    pj = json.dumps(params)
    t0 = time.time()
    jobs, index, metas, params_by = [], [], {}, {}
    for sess in sessions:
        try:
            sdir, meta, trials = load_session(sess)
        except OSError as e:
            log(f"  skip {sess}: {e}")
            continue
        if max_trials:
            trials = trials[:max_trials]
        metas[sdir.name] = meta
        for tr in trials:
            tp = sdir / "traj" / f"{tr['trial']}.json"
            jobs.append(("trial", (meta, tr, str(tp) if tp.exists() else None)))
            index.append(sdir.name)
            params_by[(sdir.name, tr["trial"])] = tr["params"]
    game_lim, man_jobs, man_meta = {}, [], None
    if maneuver_session:
        mdir = Path(maneuver_session) if Path(maneuver_session).is_dir() else SYSID / str(maneuver_session)
        try:
            man_meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
            runs = [json.loads(l) for l in (mdir / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            game_lim = game_limit_table(runs, radii)
            seen = set()
            for R, g in game_lim.items():
                for p in g["params"]:
                    k = (p["r"], p["dir"])
                    if k not in seen:
                        seen.add(k)
                        man_jobs.append(("maneuver", (man_meta["area"], p)))
        except OSError as e:
            log(f"  no maneuver data: {e}")
    # long jobs first (maneuvers, circuits) so that the pool stays busy to the end
    order = sorted(range(len(jobs)), key=lambda i: -{"circuit": 3, "skidpad": 2}.get(metas[index[i]].get("event"), 1))
    all_jobs = man_jobs + [jobs[i] for i in order]
    log(f"gapeval: {len(jobs)} trials from {len(metas)} sessions + {len(man_jobs)} maneuvers, {workers} workers")
    results: list = [None] * len(all_jobs)
    fn = {"trial": _trial_job, "maneuver": _maneuver_job}
    if workers <= 0:
        _worker_init(pj)
        for i, (kind, j) in enumerate(all_jobs):
            results[i] = fn[kind](j)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        below_normal()
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(pj,)) as ex:
            futs = {ex.submit(fn[kind], j): i for i, (kind, j) in enumerate(all_jobs)}
            done = 0
            for f in as_completed(futs):
                results[futs[f]] = f.result()
                done += 1
                if done % 50 == 0 or done == len(all_jobs):
                    log(f"  {done}/{len(all_jobs)} jobs, {time.time() - t0:.0f} s")
    man_res = results[:len(man_jobs)]
    trial_res = {}
    for i, r in zip(order, results[len(man_jobs):]):
        trial_res[i] = r
    by_sess: dict[str, list] = {s: [] for s in metas}
    for i in range(len(jobs)):
        by_sess[index[i]].append(trial_res[i])
    out_s, by_event = {}, {}
    for s, rows in by_sess.items():
        meta = metas[s]
        ev = meta.get("event", "auto")
        drivers = sorted({r["driver"] for r in rows})
        out_s[s] = {"event": ev, "track_id": meta.get("track_id"), "driver": drivers[0] if len(drivers) == 1 else drivers,
                    "driver_requested": meta.get("driver", "path"), "n": len(rows),
                    "metrics": trial_metrics(rows), "note": SESSION_NOTES.get(s), "trials": rows}
        by_event.setdefault(ev, []).extend(rows)
        log(f"  {s}: {json.dumps({k: out_s[s]['metrics'].get(k) for k in ('n', 'spearman_cost', 'dnf_recall', 'dnf_precision', 'lap_err_abs_median_s', 'd_corr_median')})}")
    events = {ev: trial_metrics(rows) for ev, rows in by_event.items()}
    for ev, m in events.items():
        if ev in EVENT_NOTES and any(SESSION_NOTES.get(s) for s in by_sess if metas[s].get("event") == ev):
            m["note"] = EVENT_NOTES[ev]
    gap = {"sessions": out_s, "events": events,
           "maneuver_limit_ay": None, "transfer": {}, "endurance": endurance_verdict(by_event.get("circuit", []))}
    if game_lim:
        gap["maneuver_limit_ay"] = {"session": man_meta.get("session") if man_meta else str(maneuver_session),
                                    **limit_ay_rows(game_lim, man_res)}
    for name, spec in transfer.items():
        rows_u, pbt_u, names = [], {}, None
        for s in spec["sessions"]:          # trial ids repeat across sessions: key rows by session/trial
            names = names or metas.get(s, {}).get("params")
            for r in by_sess.get(s, []):
                u = f"{s}/{r['trial']}"
                rows_u.append({**r, "trial": u})
                pbt_u[u] = params_by[(s, r["trial"])]
        if rows_u:
            names = names or sorted(next(iter(pbt_u.values())))
            gap["transfer"][name] = {"sessions": spec["sessions"],
                                     **transfer_ranking(rows_u, pbt_u, names, spec.get("labels"))}
    gap["summary"] = summarize(gap)
    gap["seconds"] = round(time.time() - t0, 1)
    return gap


def apply_residual(params: dict, residual: Path | None) -> tuple[dict, dict | None]:
    """Attaches a residual file to the model parameters (hybrid model, format laplab-dynenv/2). Whether DynModel
    actually uses it is checked and reported as `applied`."""
    if residual is None:
        return params, None
    from dynenv import DynModel
    p = copy.deepcopy(params)
    if not isinstance(p.get("residual"), dict):
        p["residual"] = {}
    p["residual"]["file"] = str(Path(residual).resolve())
    applied = getattr(DynModel(p), "residual", None) is not None
    return p, {"file": str(residual), "sha256": sha256(residual), "applied": bool(applied)}


def write_markdown(gap: dict, path: Path) -> None:
    L = [f"# Sim gap: {gap['model']['name']}" + (f" + {Path(gap['residual']['file']).name}" if gap.get("residual") else ""),
         "", f"- {gap['created']}, {gap['seconds']} s, format {gap['format']}", "",
         "| session | event | n | game DNF | model DNF | Spearman | DNF recall | DNF precision | lap err abs med (s) "
         "| d(s) corr | peak alpha_f err (deg) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in list(gap["sessions"].items()) + [(f"_{k}", {"event": k, "metrics": v}) for k, v in gap["events"].items()]:
        m = s["metrics"]
        L.append(f"| {name} | {s['event']} | {m.get('n')} | {m.get('game_dnf')} | {m.get('model_dnf')} | "
                 f"{m.get('spearman_cost')} | {m.get('dnf_recall')} | {m.get('dnf_precision')} | "
                 f"{m.get('lap_err_abs_median_s')} | {m.get('d_corr_median')} | {m.get('peak_sa_f_err_median_deg')} |")
    lim = gap.get("maneuver_limit_ay")
    if lim:
        L += ["", "| radius (m) | game ay max (median) | model ay max | error |", "|---:|---:|---:|---:|"]
        L += [f"| {r['radius_m']:g} | {r['game_ay_max_median']} | {r['model_ay_max']} | {r['ay_error']} |" for r in lim["rows"]]
    for name, t in gap["transfer"].items():
        L += ["", f"Transfer {name}: ranking match {t['ranking_match']} (Kendall {t['kendall_tau']})", "",
              "| set | game cost | model cost | game rank | model rank |", "|---|---:|---:|---:|---:|"]
        L += [f"| {g['label']} | {g['game_cost_mean']} | {g['model_cost_mean']} | {g['game_rank']} | {g['model_rank']} |"
              for g in t["groups"]]
    L += ["", f"Endurance: {gap['endurance']['verdict']}", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="DynEnv model JSON")
    ap.add_argument("--residual", default="", help="residual npz (hybrid model)")
    ap.add_argument("--sessions", default="default", help="comma-separated laptune sessions (default: the standard set)")
    ap.add_argument("--maneuver-session", default="sysid_map1", help="sysid session with circle runs ('' = skip)")
    ap.add_argument("--max-trials", type=int, default=0, help="at most this many trials per session (0 = all)")
    ap.add_argument("--workers", type=int, default=3, help="worker processes (below-normal priority; 0 = in-process)")
    ap.add_argument("-o", "--out", default="", help="gap.json path (default bridge/recordings/models/gap/<model>.json)")
    args = ap.parse_args(argv)

    from dynenv import load_params
    model_path = Path(args.model)
    params = load_params(model_path)
    residual = Path(args.residual) if args.residual else None
    params, res_info = apply_residual(params, residual)
    if res_info and not res_info["applied"]:
        print("warning: DynModel does not use the residual block yet; results are for the base model", flush=True)
    sessions = DEFAULT_SESSIONS if args.sessions == "default" else [s.strip() for s in args.sessions.split(",") if s.strip()]
    gap = {"format": FORMAT, "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
           "tool": "apps/laplab/gapeval.py",
           "model": {"file": str(model_path), "name": params.get("meta", {}).get("model", model_path.stem),
                     "format": params.get("format"), "sha256": sha256(model_path)},
           "residual": res_info,
           "config": {"sessions": list(sessions), "maneuver_session": args.maneuver_session or None,
                      "radii": list(DEFAULT_RADII), "max_trials": args.max_trials, "workers": args.workers,
                      "transfer": DEFAULT_TRANSFER}}
    gap.update(evaluate(params, sessions, args.maneuver_session or None, DEFAULT_RADII, args.max_trials,
                        args.workers))
    out = Path(args.out) if args.out else GAP_DIR / (model_path.stem + (f"_{residual.stem}" if residual else "") + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(gap, indent=1), encoding="utf-8")
    write_markdown(gap, out.with_suffix(".md"))
    print(json.dumps(gap["summary"], indent=1))
    print(gap["endurance"]["verdict"])
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
