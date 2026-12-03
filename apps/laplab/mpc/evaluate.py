"""Offline checks of the MPC in DynEnv (no game): model fit, scenarios with solve timing, slip and fallbacks.

  pixi run python apps/laplab/mpc/evaluate.py fit --models bridge/recordings/models/ucm_2016_dyn_v1.json ...
  pixi run python apps/laplab/mpc/evaluate.py scen --dyn-model bridge/recordings/models/ucm_2016_dyn_v0.json \
      --track FSK-2026-Skidpad --scoring ksae --transitions clothoid \
      --params bridge/recordings/laptune/dyn_robust1/best.json --driver mpc --est st --scenarios nominal
  pixi run python apps/laplab/mpc/evaluate.py scen --dyn-model ..._v1.json --track acl_proving_ground-all \
      --event circuit --params bridge/recordings/laptune/map_circuit2/trials.jsonl:t00008 --scenarios check

A scenario run mirrors robust.run_scenario (robust.SCENARIOS perturbation of the DynEnv model, shifted start);
the driver stack is built here: 'mpc' (mpc.driver.MpcDriver), 'trim' or 'path', optionally behind a
StateEstimator that knows the NOMINAL model (as bench.py does). Each row adds the peak front slip angle of the
scored part (true per-wheel values, mean of the two fronts), and for the MPC its timing / fallback summary.
Workers (<= 3) run at below-normal priority; the solver is built once in the parent.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAPLAB = HERE.parent
if str(LAPLAB) not in sys.path:
    sys.path.insert(0, str(LAPLAB))

import numpy as np  # noqa: E402

MAX_WORKERS = 3


class SlipProbe:
    """Env proxy that records the true front slip angle (deg) while the car is above 5 m/s."""

    def __init__(self, env):
        self.env = env
        self.peak_front = 0.0
        self.peak_rear = 0.0
        self.vehicle = env.vehicle

    def reset(self, *a):
        self.peak_front = self.peak_rear = 0.0
        return self.env.reset(*a)

    def step(self, cmd):
        o = self.env.step(cmd)
        if o.slip_angle_deg and o.vx > 5.0:
            a = o.slip_angle_deg
            self.peak_front = max(self.peak_front, 0.5 * (abs(a[0]) + abs(a[1])))
            self.peak_rear = max(self.peak_rear, 0.5 * (abs(a[2]) + abs(a[3])))
        return o

    def __getattr__(self, k):
        return getattr(self.env, k)


def load_driver_params(spec: str) -> dict:
    """best.json, or trials.jsonl:<trial id>."""
    from driver import default_params
    if not spec:
        return default_params()
    if ":" in spec and spec.rsplit(":", 1)[0].endswith(".jsonl"):
        f, trial = spec.rsplit(":", 1)
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            j = json.loads(line)
            if j.get("trial") == trial and "params" in j:
                return {**default_params(), **j["params"]}
        raise KeyError(f"{trial} not in {f}")
    j = json.loads(Path(spec).read_text(encoding="utf-8"))
    return {**default_params(), **j.get("params", j)}


def run_case(job: dict) -> dict:
    """One episode. job: scenario, dyn_model, course_kw, params (dict), driver, est, overrides."""
    import robust
    from courses import make_course
    from dynenv import DynEnv, default_params as dyn_defaults, load_params
    from episode import EpisodeConfig, run_episode
    from estimator import EstimatedDriver, StateEstimator, estimator_config
    w0 = time.time()
    model = load_params(job["dyn_model"]) if job.get("dyn_model") else dyn_defaults()
    m, off = robust.perturbed(model, job["scenario"])
    env = SlipProbe(DynEnv(m))
    kind = job["driver"]
    ckw = dict(job["course_kw"])
    ckw["driver"] = "trim" if kind in ("trim", "mpc") else "path"
    try:
        course = make_course(vehicle=env.vehicle, **ckw)
    except TypeError:
        ckw.pop("friction_circle", None)
        course = make_course(vehicle=env.vehicle, **ckw)
    params = {**job["params"], **job.get("overrides", {})}
    path = course.path(params)
    if kind == "mpc":
        from mpc.driver import make
        inner = make(path, env.vehicle, params, course=course)
    elif kind == "trim":
        from trim import TrimDriver
        inner = TrimDriver(path, env.vehicle, params)
    else:
        from driver import PathDriver
        inner = PathDriver(path, env.vehicle, params)
    ecfg = estimator_config(job.get("est"))
    drv = EstimatedDriver(inner, StateEstimator(env.vehicle, model, ecfg)) if ecfg is not None else inner
    res = run_episode(env, drv, course.make_timer(path), robust.shifted(course.start_pose(path), off),
                      EpisodeConfig(traj_hz=0.0))
    row = {"scenario": job["scenario"], "status": res["status"], "reason": res.get("reason", ""),
           "cost": res["cost"], "cones": len(res.get("cones_hit", [])),
           "time": res.get("total_time") or (round(sum(res.get("lap_times", [])), 4) if res.get("lap_times") else None),
           "progress_m": res.get("progress_m"), "v_max": res.get("v_max"),
           "peak_alpha_f_deg": round(env.peak_front, 2), "peak_alpha_r_deg": round(env.peak_rear, 2),
           "wall_s": round(time.time() - w0, 1)}
    if kind == "mpc":
        row["mpc"] = inner.summary()
        row["mpc"]["alim_f_deg"] = round(math.degrees(inner.limits.alim_f), 2)
        row["mpc"]["corridor"] = inner.ref.source
        if job.get("keep_frames"):
            row["frames"] = inner.frames
    return row


def _parse_set(s: str) -> dict:
    out = {}
    for kv in filter(None, (x.strip() for x in s.split(","))):
        k, v = kv.split("=")
        out[k.strip()] = float(v)
    return out


def cmd_fit(args) -> int:
    """Fits (and caches, as the driver would: run it before a game slot so the driver does not fit on its first
    frame) the single-track model of each DynEnv model JSON and prints the fit quality. 'driver': the models the
    driver will use (mpc.driver.DEFAULT_MODEL or LAPLAB_MPC_MODEL, + LAPLAB_MPC_LIMIT_MODELS)."""
    from dynenv import default_params as dyn_defaults, load_params
    from mpc.driver import _default_model_paths, fitted
    models = []
    for m in args.models:
        if m == "driver":
            nom, lim = _default_model_paths()
            models += [nom] + lim
        else:
            models.append(m)
    for m in models:
        dyn = dyn_defaults() if m == "default" else load_params(m)
        t0 = time.time()
        st = fitted(dyn, speed_grip=args.speed_grip)
        print(f"{Path(m).name}: fitted in {time.time() - t0:.1f} s")
        print(json.dumps(st.fit, indent=1))
    return 0


def cmd_scen(args) -> int:
    import robust
    from lowprio import below_normal, low_priority_pool
    below_normal()
    if args.driver == "mpc":
        from mpc.driver import model_bundle
        from mpc.ocp import MpcConfig, ensure_built
        t0 = time.time()
        info = ensure_built(MpcConfig())
        model_bundle()                  # fits (cached on disk) before the workers start
        print(f"solver {info['name']} (codegen {info.get('codegen_s')} s when built), ready in "
              f"{time.time() - t0:.1f} s", flush=True)
    names = (robust.CHECK_SET if args.scenarios == "check" else robust.TUNE_SET if args.scenarios == "tune"
             else [n.strip() for n in args.scenarios.split(",") if n.strip()])
    ckw = {"track_id": args.track, "event": args.event, "scoring": args.scoring, "transitions": args.transitions}
    if args.friction_circle != "auto":
        ckw["friction_circle"] = args.friction_circle
    params = load_driver_params(args.params)
    jobs = [{"scenario": n, "dyn_model": args.dyn_model, "course_kw": ckw, "params": params,
             "driver": args.driver, "est": args.est or None, "overrides": _parse_set(args.set),
             "keep_frames": args.keep_frames} for n in names]
    t0 = time.time()
    if args.workers > 1 and len(jobs) > 1:
        with low_priority_pool(min(args.workers, MAX_WORKERS)) as ex:
            rows = list(ex.map(run_case, jobs))
    else:
        rows = [run_case(j) for j in jobs]
    for r in rows:
        m = r.get("mpc", {})
        extra = (f" solve p50/p99/max {m.get('solve_ms_p50')}/{m.get('solve_ms_p99')}/{m.get('solve_ms_max')} ms"
                 f" wall p99 {m.get('wall_ms_p99')} fb {m.get('fallback_frames')}/{m.get('frames')}") if m else ""
        print(f"  {r['scenario']:18s} {r['status']:3s} {r['cost']:9.3f} cones {r['cones']} "
              f"aF {r['peak_alpha_f_deg']:5.2f} aR {r['peak_alpha_r_deg']:5.2f} {r['reason'] if r['status'] != 'ok' else ''}"
              f"{extra}", flush=True)
    ok = [r for r in rows if r["status"] == "ok"]
    summ = {"runs": len(rows), "dnf": len(rows) - len(ok), "cones": sum(r["cones"] for r in rows),
            "mean_cost": round(float(np.mean([r["cost"] for r in rows])), 4),
            "peak_alpha_f_deg": max(r["peak_alpha_f_deg"] for r in rows), "wall_s": round(time.time() - t0, 1)}
    if args.driver == "mpc":
        ms = [r["mpc"] for r in rows if r.get("mpc", {}).get("frames")]
        if ms:
            summ["solve_ms_p99_max"] = max(m["solve_ms_p99"] for m in ms)
            summ["solve_ms_max"] = max(m["solve_ms_max"] for m in ms)
            summ["fallback_share_max"] = max(m["fallback_share"] for m in ms)
            summ["alim_f_deg"] = ms[0].get("alim_f_deg")
    print("  => " + json.dumps(summ), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"args": vars(args), "summary": summ, "rows": rows}, indent=1,
                                             default=float), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--models", nargs="+", default=["default"], help="model JSONs, 'default' (synthetic) or 'driver'")
    f.add_argument("--speed-grip", action="store_true", help="the fit for mpc_speed_grip=1 (A3, docs/10 section 10)")
    s = sub.add_parser("scen")
    s.add_argument("--dyn-model", default="")
    s.add_argument("--track", default="skidpad_std")
    s.add_argument("--event", default="auto")
    s.add_argument("--scoring", default="ksae")
    s.add_argument("--transitions", default="clothoid")
    s.add_argument("--friction-circle", default="auto")
    s.add_argument("--params", default="")
    s.add_argument("--driver", choices=["mpc", "trim", "path"], default="mpc")
    s.add_argument("--est", default="st")
    s.add_argument("--set", default="")
    s.add_argument("--scenarios", default="nominal", help="check | tune | comma-separated robust.SCENARIOS names")
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--keep-frames", action="store_true")
    s.add_argument("--out", default="")
    args = ap.parse_args(argv)
    return {"fit": cmd_fit, "scen": cmd_scen}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
