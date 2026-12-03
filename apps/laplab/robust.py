"""Robustness check of a parameter set in the fitted lightweight simulator (DynEnv): the same run under perturbed
grip, delays and start pose.

  pixi run python apps/laplab/robust.py --params <best.json> --dyn-model <model.json> --track FSK-2026-Skidpad \
      --driver trim --scoring ksae --transitions clothoid

The game is nearly deterministic, so a parameter set tuned there can sit right at an edge that a real car (or the
same car on another day) does not share. Each scenario changes one thing:
- grip: all tyre friction coefficients x0.95 / x1.05; front or rear only x0.95 / x1.05 (balance);
- delay: steering and pedals one frame later;
- start: base_link 0.10 m to either side, yaw +-1 deg.
Prints one line per scenario and a summary (DNFs, cones, worst and mean cost); --out writes the results as JSON.
tune.py --env dyn --robust uses the TUNE_SET scenarios and their mean cost as the cost of a candidate.

Any bench.py candidate instead of the course's own driver (a 'module:attr' factory, an estimator, ...):
  pixi run python apps/laplab/robust.py --cand "name=mpc,driver=mpc.driver:make,est=st,params=<best.json>" --dyn-model <model.json> --track acl_proving_ground-all --event circuit
The candidate's driver is built by bench.driver_stack, so the nominal run equals bench.py's nominal run.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from courses import EVENTS, make_course  # noqa: E402
from driver import default_params  # noqa: E402
from dynenv import DynEnv, load_params  # noqa: E402
from episode import EpisodeConfig, result_line, run_episode  # noqa: E402
from lowprio import below_normal, low_priority_pool  # noqa: E402

TYRE_MU = ("mu_y", "mu_x", "mu_x_drive")
DEG = math.radians(1.0)
# name: (front mu factor, rear mu factor, extra delay frames, start offset (lateral m, forward m, yaw rad))
SCENARIOS = {
    "nominal": (1.0, 1.0, 0, (0.0, 0.0, 0.0)),
    "grip x0.95": (0.95, 0.95, 0, (0.0, 0.0, 0.0)),
    "grip x1.05": (1.05, 1.05, 0, (0.0, 0.0, 0.0)),
    "front grip x0.95": (0.95, 1.0, 0, (0.0, 0.0, 0.0)),
    "front grip x1.05": (1.05, 1.0, 0, (0.0, 0.0, 0.0)),
    "rear grip x0.95": (1.0, 0.95, 0, (0.0, 0.0, 0.0)),
    "rear grip x1.05": (1.0, 1.05, 0, (0.0, 0.0, 0.0)),
    "delay +1 frame": (1.0, 1.0, 1, (0.0, 0.0, 0.0)),
    "start 0.1 m left": (1.0, 1.0, 0, (0.10, 0.0, 0.0)),
    "start 0.1 m right": (1.0, 1.0, 0, (-0.10, 0.0, 0.0)),
    "start yaw +1 deg": (1.0, 1.0, 0, (0.0, 0.0, DEG)),
    "start yaw -1 deg": (1.0, 1.0, 0, (0.0, 0.0, -DEG)),
}
CHECK_SET = list(SCENARIOS)
TUNE_SET = ["nominal", "grip x0.95", "grip x1.05", "front grip x0.95", "front grip x1.05", "rear grip x0.95",
            "rear grip x1.05", "delay +1 frame"]


def scale_mu(model: dict, front: float, rear: float) -> dict:
    m = copy.deepcopy(model)
    for axle, f in (("tyre_front", front), ("tyre_rear", rear)):
        for k in TYRE_MU:
            if k in m[axle]:
                m[axle][k] *= f
    return m


def add_delay(model: dict, frames: int) -> dict:
    m = copy.deepcopy(model)
    m["steering"]["delay_frames"] = int(m["steering"].get("delay_frames", 1)) + frames
    m["powertrain"]["delay_frames"] = int(m["powertrain"].get("delay_frames", 1)) + frames
    return m


def perturbed(model: dict, name: str) -> tuple[dict, tuple[float, float, float]]:
    front, rear, delay, off = SCENARIOS[name]
    m = scale_mu(model, front, rear) if (front, rear) != (1.0, 1.0) else model
    return (add_delay(m, delay) if delay else m), off


def shifted(pose: tuple[float, float, float], off: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, yaw = pose
    lat, fwd, dyaw = off
    return (x + fwd * math.cos(yaw) - lat * math.sin(yaw), y + fwd * math.sin(yaw) + lat * math.cos(yaw), yaw + dyaw)


def run_scenario(job: tuple) -> dict:
    """One episode (top-level so worker processes can run it).
    job = (name, params, model, course_kw, traj_hz[, cand]); cand: a bench Candidate (or its dict / spec string):
    its driver stack (factory, estimator with the NOMINAL model) and course options replace course.make_driver."""
    name, params, model, course_kw, traj_hz = job[:5]
    cand = job[5] if len(job) > 5 else None
    m, off = perturbed(model, name)
    env = DynEnv(m)
    if cand is not None:
        import bench
        course_kw = {**course_kw, **bench.course_options(cand)}
    course = make_course(vehicle=env.vehicle, **course_kw)
    path = course.path(params)
    if cand is not None:
        drv, ecfg = bench.driver_stack(cand, path, env.vehicle, params, course, model)
    else:
        drv, ecfg = course.make_driver(path, env.vehicle, params), None
    res = run_episode(env, drv, course.make_timer(path), shifted(course.start_pose(path), off),
                      EpisodeConfig(traj_hz=traj_hz))
    out = {"scenario": name, **res}
    if ecfg is not None:
        out["est"] = drv.est.summary()
    if cand is not None:
        dsum = bench.driver_summary(drv)
        if dsum is not None:
            out["driver"] = dsum
    return out


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    return {"scenarios": len(rows), "dnf": len(rows) - len(ok),
            "cones": sum(len(r.get("cones_hit", [])) for r in rows),
            "nominal_cost": rows[0]["cost"] if rows and rows[0]["status"] == "ok" else None,
            "worst_cost": max((r["cost"] for r in ok), default=None),
            "mean_cost": round(sum(r["cost"] for r in rows) / len(rows), 4) if rows else None}


def check(params: dict | None, model: dict, course_kw: dict, names: list[str] | None = None, workers: int = 1,
          pool: ProcessPoolExecutor | None = None, traj_hz: float = 0.0, verbose: bool = True, cand=None) -> dict:
    """Runs the scenarios (names, default CHECK_SET; the first should be 'nominal'). mean_cost counts DNFs at
    their (large) DNF cost. cand: a bench Candidate (or dict / spec string) driving instead of the course's own
    driver; params None: the candidate's parameters over the defaults."""
    if cand is not None:
        import bench
        from dataclasses import asdict
        cand = asdict(bench.as_candidate(cand))          # picklable for worker processes
        if params is None:
            params = {**default_params(), **cand["params"]}
    if params is None:
        raise ValueError("robust.check: params or cand needed")
    tail = (cand,) if cand is not None else ()
    jobs = [(n, params, model, course_kw, traj_hz if n == "nominal" else 0.0, *tail) for n in (names or CHECK_SET)]
    if pool is not None:
        rows = list(pool.map(run_scenario, jobs))
    elif workers > 1:
        with low_priority_pool(workers) as ex:
            rows = list(ex.map(run_scenario, jobs))
    else:
        rows = [run_scenario(j) for j in jobs]
    if verbose:
        for r in rows:
            print(f"  {r['scenario']:18s} {result_line(r)}", flush=True)
    return {"summary": summarize(rows), "rows": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", nargs="+", default=[], help="JSON(s) with 'params' (e.g. best.json)")
    ap.add_argument("--cand", action="append", default=[], help="bench.py candidate spec instead of --params "
                    "(name=..,driver=path|trim|module:attr,params=<json>,est=st,fc=on; repeat)")
    ap.add_argument("--set", default="", help="overrides for all, e.g. 'ramp0=1,dip0=1'")
    ap.add_argument("--dyn-model", required=True, help="model JSON written by dynfit.py")
    ap.add_argument("--track", default="FSK-2026-Skidpad")
    ap.add_argument("--event", choices=EVENTS, default="auto")
    ap.add_argument("--driver", choices=["path", "trim"], default="path")
    ap.add_argument("--scoring", choices=["fs", "ksae", "ksae_gates"], default="fs")
    ap.add_argument("--transitions", choices=["tangent", "clothoid"], default="tangent")
    ap.add_argument("--friction-circle", choices=["auto", "on", "off"], default="auto",
                    help="circuits: friction-circle speed profile (auto: on for trim)")
    ap.add_argument("--scenarios", choices=["check", "tune"], default="check",
                    help="'check': all 12; 'tune': the 8 that tune.py --robust uses")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="", help="write the results as JSON")
    args = ap.parse_args(argv)

    model = load_params(args.dyn_model)
    course_kw = {"track_id": args.track, "event": args.event, "driver": args.driver, "scoring": args.scoring,
                 "transitions": args.transitions, "friction_circle": args.friction_circle}
    if not args.params and not args.cand:
        ap.error("--params or --cand needed")
    over = {}
    for kv in filter(None, (x.strip() for x in args.set.split(","))):
        k, v = kv.split("=")
        over[k.strip()] = float(v)
    names = CHECK_SET if args.scenarios == "check" else TUNE_SET
    out = {}
    below_normal()
    with low_priority_pool(args.workers) as pool:
        for f in args.params:
            params = {**default_params(), **json.loads(Path(f).read_text(encoding="utf-8"))["params"], **over}
            print(f"{f}{' ' + args.set if args.set else ''}", flush=True)
            r = check(params, model, course_kw, names, pool=pool)
            s = r["summary"]
            print(f"  => DNF {s['dnf']}/{s['scenarios']}, cones {s['cones']}, nominal {s['nominal_cost']}, "
                  f"worst {s['worst_cost']}, mean {s['mean_cost']}", flush=True)
            out[f] = r
        for spec in args.cand:
            import bench
            cand = bench.Candidate.from_spec(spec)
            cand.params = {**cand.params, **over}
            print(f"{cand.spec()}{' ' + args.set if args.set else ''}", flush=True)
            r = check(None, model, course_kw, names, pool=pool, cand=cand)
            s = r["summary"]
            print(f"  => DNF {s['dnf']}/{s['scenarios']}, cones {s['cones']}, nominal {s['nominal_cost']}, "
                  f"worst {s['worst_cost']}, mean {s['mean_cost']}", flush=True)
            out[cand.name] = r
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
