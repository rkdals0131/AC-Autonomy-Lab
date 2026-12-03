"""How far is a spec-built DynEnv model from the game (and from identified models)? Sensitivity of the model to the
spec's uncertain items, and which spec blocks explain the gap (block substitution from an identified model).

  pixi run python apps/laplab/spec_eval.py --spec <spec.json> --ref bridge/recordings/models/<identified>.json
      [--ref ...] [--limit-session sysid_map1] [--holdout <npz> ...] [--sens] [--subst] [--workers 2]
      [-o bridge/recordings/vehicle_spec/eval_<name>.json]

Metrics per model (the same for the spec model, its variants and the identified references):
  limit_ay   the identification session's circle ramps driven in DynEnv (dynfit.limit_table_game / model_limit_table,
             gapeval's definition), error vs the game's median per radius (m/s^2)
  holdout    open-loop rollouts with the recorded commands on held-out game data (dynfit.validate_rollouts): position
             error after 2 s, median per episode kind (m)
  accel_s    75 m from standstill in DynEnv with a fixed slip-limiting launch control (model-to-model only; the
             game's accel runs use a tuned launch staging)
Sensitivity (--sens): every DR leaf of the spec set to its range ends, one at a time; rank by the change of the
limit-ay error and the 2 s rollout error. Substitution (--subst): each block of the spec model replaced by the first
reference model's block; the share of the gap it closes.

Data policy: with a proxy spec from game files the output holds game-derived numbers -> keep it under
bridge/recordings/ (git-ignored); report relative errors only.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import vehicle_spec as VS  # noqa: E402

REPO = HERE.parents[1]
OUT_DIR = REPO / "bridge" / "recordings" / "vehicle_spec"
DEFAULT_HOLDOUT = ("sysid_map1_p1.npz", "bag_002430_6.npz")

# model blocks for the substitution analysis: name -> list of (section, key | None = whole section)
BLOCKS = {
    "tyre friction (mu_y, mu_x)": [("tyre_front", "mu_y"), ("tyre_front", "mu_x"), ("tyre_rear", "mu_y"),
                                   ("tyre_rear", "mu_x")],
    "tyre slip stiffness / shape (alpha_pk, kappa_pk, C, E, load exps, drive scale)": [
        (t, k) for t in ("tyre_front", "tyre_rear")
        for k in ("alpha_pk_deg", "kappa_pk", "c_y", "e_y", "c_x", "e_x", "ls_y", "ls_x", "mu_x_drive")],
    "tyre relaxation": [("tyre_front", "relax_m"), ("tyre_rear", "relax_m")],
    "speed grip (game tyre warm-up proxy)": [("tyre_front", "mu_y_v2"), ("tyre_rear", "mu_y_v2")],
    "load transfer (k_ax, k_ay, tau)": [("loads", "k_ax"), ("loads", "k_ay"), ("loads", "tau_s")],
    "aero (downforce k_v2, drag, rolling)": [("loads", "k_v2"), ("aero", None)],
    "static loads + lf": [("loads", "fz0"), ("chassis", "lf")],
    "yaw inertia": [("chassis", "iz")],
    "steering map + compliance": [("steering", None)],
    "powertrain (maps, inertia, LSD)": [("powertrain", None)],
    "brakes": [("brakes", None)],
    "sim interface (slip obs lag, vy ref)": [("sim", None), ("chassis", "obs_vy_ref_m")],
}


def substitute(model: dict, ref: dict, block: list) -> dict:
    m = copy.deepcopy(model)
    for sec, key in block:
        if key is None:
            m[sec] = copy.deepcopy(ref[sec])
        elif key in ref.get(sec, {}):
            m[sec][key] = copy.deepcopy(ref[sec][key])
        else:
            m[sec].pop(key, None)
    return m


# ============================================================================ metrics
def accel_time(params: dict, dist: float = 75.0, slip_target: float = 0.12, t_max: float = 12.0) -> float:
    """75 m from standstill, straight, with a proportional slip limiter on the reported slip ratio."""
    from driver import Command
    from dynenv import DynEnv
    env = DynEnv(copy.deepcopy(params))
    o = env.reset(0.0, 0.0, 0.0)
    thr = 1.0
    for i in range(int(t_max * 60)):
        o = env.step(Command(steer=0.0, throttle=thr, brake=0.0, gear=1))
        s = max(o.slip_ratio) if o.vx > 0.5 else 0.0
        thr = float(np.clip(thr + 0.08 * (1.0 if s < slip_target else -3.0 * (s / slip_target - 1.0)), 0.2, 1.0))
        if o.x >= dist:
            return round((i + 1) / 60.0, 4)
    return float("nan")


class Evaluator:
    def __init__(self, limit_session: str = "sysid_map1", holdout=DEFAULT_HOLDOUT, workers: int = 2,
                 max_starts: int = 600, log=print):
        import dynfit
        self.F = dynfit
        self.log = log
        self.workers = workers
        self.max_starts = max_starts
        self.lt = dynfit.limit_table_game(limit_session) if limit_session else None
        self.limit_session = limit_session
        self.datas = None
        if holdout:
            paths = [str(h if Path(h).exists() else REPO / "bridge" / "recordings" / "models" / "data" / h)
                     for h in holdout]
            paths = [p for p in paths if Path(p).exists()]
            if paths:
                self.datas = dynfit.load_data(paths)
                dynfit.split(self.datas, 0.0, {Path(p).name for p in paths})
            self.holdout = [Path(p).name for p in paths]

    def metrics(self, params: dict, limit: bool = True, holdout: bool = True) -> dict:
        out: dict = {}
        if limit and self.lt:
            mod = self.F.model_limit_table(params, self.lt, workers=self.workers)
            rows = {}
            for R, g in self.lt["game"].items():
                rows[str(R)] = round(mod[R] - g["ay_med"], 3) if math.isfinite(mod[R]) else None
            out["limit_ay_err"] = rows
            errs = [abs(v) for v in rows.values() if v is not None]
            out["limit_ay_err_max_abs"] = round(max(errs), 3) if errs else None
            out["limit_ay_err_mean"] = round(float(np.mean([v for v in rows.values() if v is not None])), 3) if errs else None
        if holdout and self.datas is not None:
            vr = self.F.validate_rollouts(params, self.datas, part="test", max_n=self.max_starts)
            out["holdout_pos2s_median"] = {k: _pos2(v) for k, v in vr.items()}
        out["accel_s"] = accel_time(params)
        return out


def _pos2(e: dict):
    v = e.get("pos_err_2s_median_m")
    return None if v is None else round(float(v), 4)


def gap_score(m: dict) -> float:
    """One number for ranking: mean |limit-ay error| (m/s^2) + 2 s all-kind rollout median (m)."""
    la = m.get("limit_ay_err") or {}
    a = float(np.mean([abs(v) for v in la.values() if v is not None])) if la else 0.0
    h = (m.get("holdout_pos2s_median") or {}).get("all") or 0.0
    return round(a + h, 4)


# ============================================================================ parameter comparison (relative only)
def param_compare(model: dict, ref: dict) -> list[dict]:
    rows = []

    def rel(name, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if b.size == 0:
            return
        e = (a - b) / np.where(np.abs(b) > 1e-9, np.abs(b), np.nan) * 100.0
        rows.append({"quantity": name, "rel_err_pct": [None if not np.isfinite(x) else round(float(x), 1)
                                                       for x in np.atleast_1d(e)]})

    c, cr = model["chassis"], ref["chassis"]
    for k in ("mass", "lf", "iz"):
        rel(f"chassis.{k}", c[k], cr[k])
    for k in ("fz0", "k_ax", "k_ay"):
        rel(f"loads.{k}", model["loads"][k], ref["loads"][k])
    rel("loads.k_v2 sum (downforce)", np.sum(model["loads"]["k_v2"]), np.sum(ref["loads"]["k_v2"]))
    rel("loads.k_v2 front share", np.sum(model["loads"]["k_v2"][:2]) / max(np.sum(model["loads"]["k_v2"]), 1e-9),
        np.sum(ref["loads"]["k_v2"][:2]) / max(np.sum(ref["loads"]["k_v2"]), 1e-9))
    for t in ("tyre_front", "tyre_rear"):
        for k in ("mu_y", "mu_x", "ls_y", "ls_x", "alpha_pk_deg", "kappa_pk", "relax_m"):
            if k in ref[t]:
                rel(f"{t}.{k} (at 700 N)", model[t][k], ref[t][k])
    rel("steering full-lock mean angle", sum(model["steering"]["poly_fl"][::2]), sum(ref["steering"]["poly_fl"][::2]))
    pt, pr = model["powertrain"], ref["powertrain"]
    rel("powertrain max front wheel torque", np.max(pt["front_wheel_nm"]), np.max(pr["front_wheel_nm"]))
    rel("powertrain max rear axle torque", np.max(pt["rear_axle_nm"]), np.max(pr["rear_axle_nm"]))
    for k in ("wheel_inertia_f", "wheel_inertia_r", "wheel_radius"):
        rel(f"powertrain.{k}", pt[k], pr[k])
    rel("brakes.front_nm", model["brakes"]["front_nm"], ref["brakes"]["front_nm"])
    rel("brakes.rear_nm", model["brakes"]["rear_nm"], ref["brakes"]["rear_nm"])
    rel("aero.drag_n_per_v2", model["aero"]["drag_n_per_v2"], ref["aero"]["drag_n_per_v2"])
    return rows


# ============================================================================ runs
def sensitivity(ev: Evaluator, spec: dict, base_metrics: dict, log=print, on_row=None,
                reverse: bool = False) -> list[dict]:
    """Dimensions (footprint only) are skipped: they do not enter the dynamics."""
    ranges = {k: v for k, v in VS.dr_ranges(spec).items() if not k.startswith("dimensions.")}
    if reverse:                      # a second process can work from the other end (merge the rows by leaf)
        ranges = dict(reversed(list(ranges.items())))
    rows = []
    t0 = time.time()
    for i, (path, r) in enumerate(ranges.items()):
        res = {}
        for end in ("lo", "hi"):
            m = VS.build_model(VS.with_value(spec, path, r[end]))
            res[end] = ev.metrics(m, limit=True, holdout=True)
        la = {e: res[e].get("limit_ay_err_mean") for e in res}
        ho = {e: (res[e].get("holdout_pos2s_median") or {}).get("all") for e in res}
        row = {"leaf": path, "unit": r["unit"], "given": r["given"],
               "range_rel_pct": round(100 * (r["hi"] - r["lo"]) / 2 / max(abs(r["nominal"]), 1e-9), 1),
               "d_limit_ay_mean": round(abs((la["hi"] or 0) - (la["lo"] or 0)), 3),
               "d_holdout_2s": round(abs((ho["hi"] or 0) - (ho["lo"] or 0)), 4),
               "d_accel_s": round(abs(res["hi"]["accel_s"] - res["lo"]["accel_s"]), 4),
               "gap_lo": gap_score(res["lo"]), "gap_hi": gap_score(res["hi"]), "lo": res["lo"], "hi": res["hi"]}
        rows.append(row)
        if on_row is not None:
            on_row(rows)
        log(f"  sens {i + 1}/{len(ranges)} {path}: d_ay {row['d_limit_ay_mean']} d_2s {row['d_holdout_2s']} "
            f"d_acc {row['d_accel_s']} ({time.time() - t0:.0f} s)")
    rows.sort(key=lambda r: -(r["d_limit_ay_mean"] + 2.0 * r["d_holdout_2s"] + r["d_accel_s"]))
    return rows


def substitution(ev: Evaluator, model: dict, ref: dict, base_metrics: dict, ref_metrics: dict, log=print) -> list[dict]:
    g0, g1 = gap_score(base_metrics), gap_score(ref_metrics)
    rows = []
    for name, blk in BLOCKS.items():
        m = substitute(model, ref, blk)
        met = ev.metrics(m)
        g = gap_score(met)
        rows.append({"block": name, "gap": g, "gap_closed_share": round((g0 - g) / (g0 - g1), 3) if g0 != g1 else None,
                     "metrics": met})
        log(f"  subst {name}: gap {g0} -> {g} (ref {g1})")
    rows.sort(key=lambda r: -(r["gap_closed_share"] or 0))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--ref", action="append", default=[], help="identified model JSON (repeatable; first = substitution source)")
    ap.add_argument("--limit-session", default="sysid_map1", help="gapeval's circle session (comparable with docs/12)")
    ap.add_argument("--holdout", action="append", default=[], help="held-out npz (default: v3's hold-out files)")
    ap.add_argument("--max-starts", type=int, default=600)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--sens", action="store_true")
    ap.add_argument("--sens-radii", default="8,20,35", help="circle radii of the limit table in the sensitivity runs")
    ap.add_argument("--sens-max-starts", type=int, default=300)
    ap.add_argument("--sens-reverse", action="store_true", help="sensitivity leaves in reverse order")
    ap.add_argument("--subst", action="store_true")
    ap.add_argument("-o", "--out", default="")
    args = ap.parse_args(argv)
    from lowprio import below_normal
    below_normal()
    from dynenv import load_params
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    VS.validate(spec)
    name = spec.get("name", Path(args.spec).stem)
    out = Path(args.out) if args.out else OUT_DIR / f"eval_{name}.json"
    t0 = time.time()
    ev = Evaluator(args.limit_session, tuple(args.holdout) or DEFAULT_HOLDOUT, args.workers, args.max_starts)
    model = VS.build_model(spec)
    res = {"format": "laplab-spec-eval/1", "spec": name, "limit_session": args.limit_session,
           "holdout": getattr(ev, "holdout", None), "models": {}, "param_compare": {}}

    def save():
        res["seconds"] = round(time.time() - t0, 1)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    res["models"]["spec"] = ev.metrics(model)
    print("spec", json.dumps(res["models"]["spec"]))
    refs = {}
    for r in args.ref:
        refs[Path(r).stem] = load_params(r)
        res["models"][Path(r).stem] = ev.metrics(refs[Path(r).stem])
        res["param_compare"][Path(r).stem] = param_compare(model, refs[Path(r).stem])
        print(Path(r).stem, json.dumps(res["models"][Path(r).stem]))
        save()
    if args.subst and refs:
        first = next(iter(refs))
        res["substitution"] = {"ref": first, "rows": substitution(ev, model, refs[first], res["models"]["spec"],
                                                                 res["models"][first])}
        save()
    if args.sens:
        radii = [float(x) for x in args.sens_radii.split(",") if x]
        if ev.lt and radii:
            ev.lt = {**ev.lt, "game": {R: g for R, g in ev.lt["game"].items() if any(abs(R - r) < 1e-6 for r in radii)}}
        ev.max_starts = args.sens_max_starts
        base = ev.metrics(model)
        res["sensitivity_base"] = base
        def partial(rows):
            res["sensitivity"] = rows
            save()
        res["sensitivity"] = sensitivity(ev, spec, base, on_row=partial, reverse=args.sens_reverse)
        save()
    save()
    print(f"-> {out} ({res['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
