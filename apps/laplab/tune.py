"""Automatic lap-time tuning: CMA-ES over the driver's parameters, one episode per candidate.

  # offline dry run (no game): kinematic stand-in
  pixi run tune-dry -- --track FSK-2026-Skidpad --generations 10
  pixi run tune-dry -- --track FSK-2026-Endurance --generations 10
  # in the game (relay running, Practice on the track, no other driver armed); the track comes from the game
  pixi run tune -- --hours 8
  # drive the best parameters found so far, e.g. to watch them
  pixi run tune -- --replay bridge/recordings/laptune/<session>/best.json --repeats 3
  pixi run tune -- --replay <best.json> --repeats 10 --set launch_hold_s=1.5       # with overrides

Courses: closed tracks (timed lap(s) from a standing start) and the FS skidpad (mean of the two timed laps).
Noise-robust tuning in the fitted model (--env dyn --robust --robust-set mix): the cost of a candidate is the mean
(or CVaR) over bench.py conditions that mix model perturbations with sensing noise, the seeds fixed per condition
so that every candidate sees the same noise; --estimator st puts estimator.py between the observation and the
driver (in every mode).

Circuits: --driver trim drives trim.TrimDriver (default: path); --friction-circle sets the speed profile (auto: on
for trim). In the game (--env ros) the tuner takes the game lock (gamelock.py) and refuses to start while another
live process holds it.

Output: bridge/recordings/laptune/<session>/ with trials.jsonl (every evaluation), traj/<trial>.json,
cma_state.json (resume), best.json and REPORT.md. Rerunning with the same --session resumes.
A human takeover stops the tuner (exit code 2); run the same command again to continue.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cmaes import CMAES  # noqa: E402
from courses import EVENTS, make_course  # noqa: E402
from driver import (PARAM_BY_NAME, PARAM_SPACE, PathDriver, VehicleInfo, default_params,  # noqa: E402
                    params_from_unit, unit_from_params)
from envs import Interrupted, KinematicConfig, KinematicEnv  # noqa: E402
from episode import EpisodeConfig, result_line, run_episode  # noqa: E402
from track import REPO, TRACKS_DIR  # noqa: E402

EXIT_HUMAN = 2
EXIT_NOT_READY = 3


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def find_track_file(track_id: str, tracks_dir: Path) -> str | None:
    for p in Path(tracks_dir).glob("*.json"):
        if p.stem.lower() == track_id.lower():
            return p.stem
    return None


class Session:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        (root / "traj").mkdir(exist_ok=True)
        self.trials_path = root / "trials.jsonl"
        self.trials: list[dict] = []
        if self.trials_path.exists():
            for line in self.trials_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.trials.append(json.loads(line))

    def add(self, rec: dict, traj: dict | None) -> None:
        if traj:
            (self.root / "traj" / f"{rec['trial']}.json").write_text(json.dumps(traj), encoding="utf-8")
        self.trials.append(rec)
        with self.trials_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def find(self, gen: int, idx: int) -> dict | None:
        for r in self.trials:
            if r.get("gen") == gen and r.get("idx") == idx and r.get("kind") == "candidate":
                return r
        return None

    def write_json(self, name: str, obj) -> None:
        tmp = self.root / (name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        tmp.replace(self.root / name)


def evaluate(env, course, vehicle, params, ep_cfg, retries: int = 3, estimator=None, est_model=None) -> dict:
    """One scored episode. Retries non-human interruptions; re-raises a human takeover.
    estimator: estimator.py spec (None: the driver sees the raw observation); est_model: its model JSON dict."""
    last = ""
    for attempt in range(retries):
        path = course.path(params)
        drv = (course.make_driver(path, vehicle, params) if hasattr(course, "make_driver")
               else PathDriver(path, vehicle, params))
        if estimator:
            from estimator import with_estimator
            drv = with_estimator(drv, vehicle, est_model, estimator)
        try:
            fs0 = getattr(env, "frames_skipped", 0)
            res = run_episode(env, drv, course.make_timer(path), course.start_pose(path), ep_cfg)
            res["attempts"] = attempt + 1
            if hasattr(env, "frames_skipped"):
                res["frames_skipped"] = env.frames_skipped - fs0
            return res
        except Interrupted as e:
            if e.human:
                raise
            last = e.reason
            print(f"    interrupted ({e.reason}), retrying", flush=True)
            try:
                env.release()
            except Exception:  # noqa: BLE001
                pass
            if hasattr(env, "spin_for"):
                env.spin_for(2.0)
    raise Interrupted(f"gave_up: {last}")


def write_report(sess: Session, meta: dict, names: list[str]) -> None:
    trials = [t for t in sess.trials if "cost" in t]
    if not trials:
        return
    base = next((t for t in trials if t.get("kind") == "baseline"), None)
    scored = [t for t in trials if t.get("kind") in ("baseline", "candidate")]
    best = min(scored or trials, key=lambda t: t["cost"])
    ok = [t for t in trials if t.get("status") == "ok"]
    lines = [f"# Lap-time tuning: {meta['session']}", "",
             f"- Course: {meta['track_id']} ({meta.get('event', '?')}, path {meta.get('length_m', 0.0):.1f} m), "
             f"car: {meta.get('car_id') or '?'}, env: {meta['env']}",
             f"- Started {meta['started']}, report {now_iso()}",
             f"- Episodes: {len(trials)} ({len(ok)} finished, {len(trials) - len(ok)} DNF)",
             f"- Tuned parameters: {', '.join(names)}", ""]
    if base:
        lines.append(f"- Baseline (defaults): {result_line(base)}")
    lines.append(f"- Best: trial {best['trial']} (gen {best.get('gen')}): {result_line(best)}")
    if base and base.get("status") == "ok" and best.get("status") == "ok":
        lines.append(f"- Improvement: {base['cost'] - best['cost']:.3f} s "
                     f"({100 * (base['cost'] - best['cost']) / base['cost']:.1f} %)")
    lines += ["", "## Best cost per generation", "", "| gen | best so far | gen best | gen median | finished |",
              "|---:|---:|---:|---:|---:|"]
    gens = sorted({t["gen"] for t in trials if isinstance(t.get("gen"), int) and t["gen"] >= 0})
    run_best = math.inf
    for g in gens:
        cs = [t["cost"] for t in trials if t.get("gen") == g and t.get("kind") == "candidate"]
        if not cs:
            continue
        run_best = min(run_best, min(cs))
        fin = sum(1 for t in trials if t.get("gen") == g and t.get("status") == "ok" and t.get("kind") == "candidate")
        lines.append(f"| {g} | {run_best:.3f} | {min(cs):.3f} | {float(np.median(cs)):.3f} | {fin}/{len(cs)} |")
    lines += ["", "## Best parameters", "", "| parameter | default | best | range | meaning |", "|---|---:|---:|---|---|"]
    d = default_params()
    for p in PARAM_SPACE:
        mark = "" if p.name in names else " (fixed)"
        lines.append(f"| {p.name}{mark} | {d[p.name]:.4g} | {best['params'].get(p.name, d[p.name]):.4g} | "
                     f"{p.lo:g}..{p.hi:g} | {p.doc} |")
    rev = [t for t in trials if t.get("kind") == "reeval"]
    if rev:
        lines += ["", "## Re-evaluations of the best candidate", ""]
        lines += [f"- trial {t['trial']} (of {t.get('of_trial')}): {result_line(t)}" for t in rev]
    rep = [t for t in trials if t.get("kind") == "replay"]
    if rep:
        lines += ["", "## Replays", ""] + [f"- trial {t['trial']}: {result_line(t)}" for t in rep]
    lines += ["", "Penalties are estimated from ground truth (cone inside the car footprint, whole car outside the "
              "lanes); the game itself does not report them.", ""]
    (sess.root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """--env ros (the default) holds the game lock for the whole run."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--env", default="ros")
    pre.add_argument("--agent", default="")
    known, _ = pre.parse_known_args(argv)
    if known.env != "ros" or any(a in ("-h", "--help") for a in (argv if argv is not None else sys.argv[1:])):
        return _main(argv)
    from gamelock import GameLock, GameLockHeld
    try:
        with GameLock(known.agent or "tune.py"):
            return _main(argv)
    except GameLockHeld as e:
        print(f"{e}; not starting", file=sys.stderr)
        return EXIT_NOT_READY


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=["ros", "kinematic", "dyn"], default="ros",
                    help="dyn: the fitted dynamics model (dynenv.py, needs --dyn-model); like kinematic, no game")
    ap.add_argument("--dyn-model", default="", help="--env dyn: model JSON written by dynfit.py")
    ap.add_argument("--robust", action="store_true",
                    help="--env dyn: cost = mean over perturbed models (grip, balance, delay; robust.py TUNE_SET)")
    ap.add_argument("--robust-workers", type=int, default=4, help="--robust: parallel processes (at most 6)")
    ap.add_argument("--robust-set", default="", help="--robust: bench.py conditions instead of robust.py's model "
                    "perturbations, a bench.ROBUST_SETS name (model, mix, noise) or 'cond a,cond b,...'")
    ap.add_argument("--robust-seeds", type=int, default=2, help="--robust-set: runs per stochastic condition")
    ap.add_argument("--robust-objective", default="mean", help="--robust-set: 'mean' or 'cvar<percent>' (e.g. "
                    "cvar20: mean of the worst 20 %% of the runs)")
    ap.add_argument("--estimator", default="", help="estimator.py spec between the observation and the driver, "
                    "e.g. 'st' or 'st+filt' (its model: --dyn-model; the game: synthetic defaults without it)")
    ap.add_argument("--track", default="", help="track id (tracks/<id>.json), or synthetic 'oval', 'skidpad_std', "
                                                "'accel_std' (kinematic only); ros: defaults to the game's track")
    ap.add_argument("--event", choices=EVENTS, default="auto",
                    help="auto: from the track id; launch: short sprint on a skidpad map's entry axis")
    ap.add_argument("--accel-length", type=float, default=0.0, help="accel/launch: timed length (m)")
    ap.add_argument("--driver", choices=["path", "trim"], default="path",
                    help="skidpad and circuits: 'path' (pure pursuit + speed profile) or 'trim' (limit cornering, "
                         "trim.py)")
    ap.add_argument("--friction-circle", choices=["auto", "on", "off"], default="auto",
                    help="circuits: friction-circle speed profile (auto: on with --driver trim)")
    ap.add_argument("--agent", default="", help="--env ros: name written into the game lock file")
    ap.add_argument("--scoring", choices=["fs", "ksae", "ksae_gates"], default="fs",
                    help="skidpad: 'fs' (mean of the 2nd laps) or the KSAE whole-run time (skidpad.py)")
    ap.add_argument("--transitions", choices=["tangent", "clothoid"], default="tangent",
                    help="skidpad: curvature jumps at entry/crossover/exit, or clothoids (skidpad.py)")
    ap.add_argument("--session", default="")
    ap.add_argument("--output-root", default=str(REPO / "bridge" / "recordings" / "laptune"))
    ap.add_argument("--params", default="auto", help="'auto' (the course's own list), 'all', or a comma-separated "
                                                     "subset of: " + ", ".join(PARAM_BY_NAME))
    ap.add_argument("--init", default="", help="JSON file with starting parameters (e.g. a previous best.json)")
    ap.add_argument("--set", default="", help="fixed overrides, e.g. 'v_max=20,k_cte=1.2'")
    ap.add_argument("--popsize", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--generations", type=int, default=0, help="stop after this many generations (0 = no limit)")
    ap.add_argument("--hours", type=float, default=0.0, help="stop starting new episodes after this (0 = no limit)")
    ap.add_argument("--laps", type=int, default=1, help="circuits: timed laps per episode")
    ap.add_argument("--objective", choices=["sum", "best"], default="sum")
    ap.add_argument("--start-offset", type=float, default=6.0)
    ap.add_argument("--reeval-every", type=int, default=5, help="re-drive the best candidate every N generations")
    ap.add_argument("--replay", default="", help="drive the parameters of this JSON file (best.json) instead")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--reverse", choices=["auto", "yes", "no"], default="auto",
                    help="circuits: driving direction vs. the centerline point order (auto: meta.start.reverse)")
    ap.add_argument("--slalom", choices=["alternate", "ignore"], default="alternate",
                    help="circuits: 'center' cones passed on alternating sides, or ignored")
    ap.add_argument("--no-traj", action="store_true")
    args = ap.parse_args(argv)

    reverse = None if args.reverse == "auto" else args.reverse == "yes"
    if args.env != "ros":           # offline: keep out of the way of a game running on the same PC
        from lowprio import below_normal
        below_normal()

    # ---- environment and course
    car_id = ""
    if args.env == "ros":
        from ros_env import AcRosEnv
        env = AcRosEnv()
        try:
            info = env.wait_ready()
        except TimeoutError as e:
            print(f"relay not ready: {e}", file=sys.stderr)
            return EXIT_NOT_READY
        car_id = info["car_id"]
        game_track = find_track_file(info["track_id"], TRACKS_DIR) if info["track_id"] else None
        track_id = args.track or game_track or ""
        if not track_id:
            print(f"game track '{info['track_id']}' has no tracks/<id>.json", file=sys.stderr)
            return EXIT_NOT_READY
        if game_track and track_id.lower() != game_track.lower():
            print(f"--track {track_id} but the game is on {info['track_id']}", file=sys.stderr)
            return EXIT_NOT_READY
        vehicle = env.vehicle
    elif args.env == "dyn":
        from dynenv import DynEnv
        if not args.dyn_model:
            print("--env dyn needs --dyn-model <json>", file=sys.stderr)
            return 2
        env = DynEnv(args.dyn_model)
        car_id = env.params.get("meta", {}).get("car_id", "")
        track_id = args.track or "oval"
        vehicle = env.vehicle
    else:
        track_id = args.track or "oval"
        accel = args.event in ("accel", "launch") or (args.event == "auto" and "accel" in track_id.lower())
        env = KinematicEnv(cfg=KinematicConfig(a_drive_max=12.0, traction_mps2=8.0) if accel else None)
        vehicle = env.vehicle
    course = make_course(track_id, vehicle, laps=args.laps, objective=args.objective,
                         start_offset_m=args.start_offset, slalom=args.slalom, reverse=reverse, event=args.event,
                         accel_length_m=args.accel_length or None, driver=args.driver, scoring=args.scoring,
                         transitions=args.transitions, friction_circle=args.friction_circle)
    if args.params == "auto":
        names = list(getattr(course, "param_names", PARAM_BY_NAME))
    elif args.params == "all":
        names = list(PARAM_BY_NAME)
    else:
        names = [n.strip() for n in args.params.split(",") if n.strip()]
    bad = [n for n in names if n not in PARAM_BY_NAME]
    if bad:
        ap.error(f"unknown parameters: {bad}")
    for w in course.warnings:
        print(f"course: {w}", flush=True)
    ep_cfg = EpisodeConfig(start_offset_m=args.start_offset, traj_hz=0.0 if args.no_traj else 10.0)
    if args.robust and args.env != "dyn":
        ap.error("--robust needs --env dyn")
    course_kw = {"track_id": track_id, "laps": args.laps, "objective": args.objective,
                 "start_offset_m": args.start_offset, "slalom": args.slalom, "reverse": reverse, "event": args.event,
                 "accel_length_m": args.accel_length or None, "driver": args.driver, "scoring": args.scoring,
                 "transitions": args.transitions, "friction_circle": args.friction_circle}
    pool = None
    if args.robust:
        from lowprio import low_priority_pool
        pool = low_priority_pool(min(6, args.robust_workers))     # below-normal priority: the game may share the CPU
    est_model = None
    if args.estimator:
        from estimator import estimator_config
        estimator_config(args.estimator)          # fail early on a bad spec
        if args.dyn_model:
            from dynenv import load_params
            est_model = load_params(args.dyn_model)
    bench_set = None                               # (bench module, event, env, condition names)
    if args.robust and (args.robust_set or args.estimator):
        import bench
        try:
            names_c = bench.scenario_names(args.robust_set or "model")
        except ValueError as e:
            ap.error(str(e))
        kind = course.meta()["event"]
        ev = {"name": f"{kind}/{track_id}" + (f"/{args.scoring}" if kind == "skidpad" else ""), "kind": kind,
              "track": track_id, "scoring": args.scoring}
        bench_set = (bench, ev, bench.parse_env(f"dyn:{args.dyn_model}"), names_c)

    session = args.session or (dt.datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{track_id}_{args.env}")
    sess = Session(Path(args.output_root) / session)
    meta_path = sess.root / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("params") and meta["params"] != names:  # resuming: the CMA-ES state has these dimensions
            print(f"resuming with the session's parameters: {', '.join(meta['params'])}", flush=True)
            names = list(meta["params"])
    else:
        meta = {"session": session, "started": now_iso(), "env": args.env, "track_id": track_id,
                "length_m": course.length, "car_id": car_id, "params": names, **course.meta()}
        if bench_set is not None:
            meta["robust"] = {"conditions": bench_set[3], "seeds": args.robust_seeds, "cost": args.robust_objective,
                              "dyn_model": args.dyn_model, "via": "bench"}
        elif args.robust:
            import robust
            meta["robust"] = {"scenarios": robust.TUNE_SET, "cost": "mean", "dyn_model": args.dyn_model}
        if args.estimator:
            meta["estimator"] = args.estimator
    base_params = default_params()
    if args.init:
        base_params.update({k: float(v) for k, v in json.loads(Path(args.init).read_text(encoding="utf-8"))
                            .get("params", {}).items() if k in PARAM_BY_NAME})
    for kv in filter(None, (s.strip() for s in args.set.split(","))):
        k, v = kv.split("=")
        if k.strip() not in PARAM_BY_NAME:
            ap.error(f"--set: unknown parameter {k}")
        base_params[k.strip()] = float(v)
    meta.setdefault("base_params", base_params)
    base_params = {**default_params(), **meta["base_params"]}
    sess.write_json("meta.json", meta)
    print(f"session {sess.root}\ncourse {track_id} ({meta.get('event')}): path {course.length:.1f} m | env {args.env}"
          f" | car {car_id or '-'}", flush=True)
    t_end = time.time() + args.hours * 3600.0 if args.hours > 0 else math.inf
    trial_no = len(sess.trials)

    def submit(params: dict) -> list:
        """bench mode: the runs of one candidate, submitted to the pool (futures)."""
        bm, ev, envd, names_c = bench_set
        cand = bm.Candidate(name="tune", driver=args.driver, params=dict(params), transitions=args.transitions,
                            estimator=args.estimator or None, friction_circle=args.friction_circle)
        return [pool.submit(bm.run_job, j) for j in bm.scenario_jobs(cand, ev, envd, names_c, args.robust_seeds)]

    def run_trial(kind: str, params: dict, gen: int | None = None, idx: int | None = None, futures=None,
                  **extra) -> dict:
        nonlocal trial_no
        trial_no += 1
        tid = f"t{trial_no:05d}"
        if bench_set is not None:
            w0 = time.time()
            rows = [f.result() for f in (futures if futures is not None else submit(params))]
            agg = bench_set[0].scenario_cost(rows, args.robust_objective)
            nom = agg["nominal"]
            res = {"status": nom["status"], "reason": nom.get("reason", ""), "progress_m": nom.get("progress_m"),
                   "lap_times": nom.get("laps") or [], "cones_hit": list(range(nom.get("cones", 0))),
                   "v_max": nom.get("v_max") or 0.0, "nominal_cost": nom["cost"], "cost": agg["cost"],
                   "robust": {k: agg[k] for k in ("mean", "cvar20", "dnf", "cones", "runs")}}
            res["robust"]["runs_detail"] = {f"{r['condition']}#{r['seed']}": [r["status"], r["cost"],
                                                                              r.get("cones", 0)]
                                            for r in rows if r.get("status") != "n/a"}
            res["wall_s"] = round(time.time() - w0, 2)
        elif pool is not None:
            import robust
            w0 = time.time()
            r = robust.check(params, env.params, course_kw, robust.TUNE_SET, pool=pool, traj_hz=ep_cfg.traj_hz,
                             verbose=False)
            res = dict(r["rows"][0])               # the nominal run, with its trajectory
            res.pop("scenario", None)
            res["nominal_cost"] = res["cost"]
            res["cost"] = r["summary"]["mean_cost"]
            res["robust"] = {**r["summary"], "runs": {x["scenario"]: [x["status"], x["cost"], len(x.get("cones_hit", []))]
                                                      for x in r["rows"]}}
            res["wall_s"] = round(time.time() - w0, 2)
        else:
            res = evaluate(env, course, vehicle, params, ep_cfg, estimator=args.estimator or None,
                           est_model=est_model)
        traj = {k: res.pop(k) for k in ("traj_fields", "traj") if k in res}
        rec = {"trial": tid, "kind": kind, "gen": gen, "idx": idx, "time": now_iso(), "params": params, **extra, **res}
        sess.add(rec, traj or None)
        rob = (f" | robust: DNF {res['robust']['dnf']}, cones {res['robust']['cones']}, nominal "
               f"{res['nominal_cost']:.3f}" if "robust" in res else "")
        print(f"  {tid} {kind:9s} gen {gen if gen is not None else '-':>3} #{idx if idx is not None else '-'}: "
              f"{result_line(res)}{rob}  ({res['wall_s']:.0f} s)", flush=True)
        if res.get("post_human"):
            raise Interrupted(f"after {tid}: {res.get('post_issue')}", human=True)
        return rec

    try:
        if args.replay:
            params = {**default_params(), **json.loads(Path(args.replay).read_text(encoding="utf-8"))["params"]}
            for kv in filter(None, (s.strip() for s in args.set.split(","))):     # --set overrides the replay too
                k, v = kv.split("=")
                params[k.strip()] = float(v)
            for _ in range(args.repeats):
                run_trial("replay", params)
            write_report(sess, meta, names)
            return 0

        if not any(t.get("kind") == "baseline" for t in sess.trials):
            run_trial("baseline", dict(base_params), gen=-1)

        state_path = sess.root / "cma_state.json"
        if state_path.exists():
            es = CMAES.from_dict(json.loads(state_path.read_text(encoding="utf-8")))
        else:
            es = CMAES(unit_from_params(base_params, names), args.sigma, args.popsize or None, args.seed)
        gen_limit = es.gen + args.generations if args.generations > 0 else math.inf
        print(f"CMA-ES: {len(names)} parameters, population {es.lam}, sigma {es.sigma:.3f}, generation {es.gen}",
              flush=True)

        while es.gen < gen_limit and time.time() < t_end:
            gen = es.gen
            xs = es.ask()
            costs = []
            pre = {}
            if bench_set is not None and time.time() < t_end:    # the whole generation at once (no idle workers)
                pre = {i: submit(params_from_unit(x, names, base_params)) for i, x in enumerate(xs)
                       if sess.find(gen, i) is None}
            for i, x in enumerate(xs):
                done = sess.find(gen, i)
                if done is None:
                    if time.time() >= t_end and i not in pre:
                        break
                    done = run_trial("candidate", params_from_unit(x, names, base_params), gen=gen, idx=i,
                                     futures=pre.get(i), unit=[round(float(v), 5) for v in x])
                costs.append(done["cost"])
            if len(costs) < len(xs):
                break
            es.tell(xs, costs)
            sess.write_json("cma_state.json", es.to_dict())
            best = min((t for t in sess.trials if t.get("kind") in ("candidate", "baseline")), key=lambda t: t["cost"])
            sess.write_json("best.json", {"trial": best["trial"], "cost": best["cost"], "params": best["params"],
                                          "lap_times": best.get("lap_times"), "track_id": track_id})
            print(f"gen {gen}: best {min(costs):.3f} (overall {best['cost']:.3f} {best['trial']}), "
                  f"median {float(np.median(costs)):.3f}, sigma {es.sigma:.3f}", flush=True)
            write_report(sess, meta, names)
            if args.reeval_every > 0 and es.gen % args.reeval_every == 0 and time.time() < t_end:
                run_trial("reeval", best["params"], gen=gen, of_trial=best["trial"])
                write_report(sess, meta, names)
    except Interrupted as e:
        write_report(sess, meta, names)
        if e.human:
            print(f"human takeover ({e.reason}): stopping. Run the same command again to continue "
                  f"(--session {session}).", flush=True)
            return EXIT_HUMAN
        print(f"stopped: {e.reason}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("interrupted by Ctrl+C", flush=True)
        write_report(sess, meta, names)
        return 130
    finally:
        if pool is not None:
            pool.shutdown()
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    write_report(sess, meta, names)
    print(f"done: {sess.root / 'REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
