"""Automatic lap-time tuning: CMA-ES over the centerline driver's parameters, one lap episode per candidate.

  # offline dry run (no game): kinematic stand-in on the real track or a synthetic oval
  pixi run tune-dry -- --track FSK-2026-Endurance --generations 10
  # in the game (relay running, Practice on the track, no other driver armed)
  pixi run tune -- --hours 8
  # drive the best parameters found so far, e.g. to watch them
  pixi run tune -- --replay bridge/recordings/laptune/<session>/best.json --repeats 3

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
from driver import (PARAM_BY_NAME, PARAM_SPACE, PathDriver, default_params, params_from_unit,  # noqa: E402
                    unit_from_params)
from envs import Interrupted, KinematicEnv  # noqa: E402
from episode import EpisodeConfig, lap_line, run_lap_episode  # noqa: E402
from line import Lines, path_track, plan_lines  # noqa: E402
from timing import TimingConfig  # noqa: E402
from track import REPO, TRACKS_DIR, Track, oval_track  # noqa: E402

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
            if r.get("gen") == gen and r.get("idx") == idx and r.get("counted", True):
                return r
        return None

    def write_json(self, name: str, obj) -> None:
        tmp = self.root / (name + ".tmp")
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        tmp.replace(self.root / name)


class Course:
    """Timing reference (centerline + cone corridor) and the planned lines the driver can follow."""

    def __init__(self, track: Track, vehicle, slalom: str = "alternate"):
        self.centerline = track
        self.lines: Lines = plan_lines(track, vehicle.half_width_m, front_m=vehicle.front_m, rear_m=vehicle.rear_m,
                                       slalom=slalom)
        self.timing = track.with_widths(self.lines.cone_left, -self.lines.cone_right)
        self._paths: dict[float, Track] = {}

    def path(self, blend: float) -> Track:
        key = round(float(blend), 4)
        if key not in self._paths:
            if len(self._paths) > 64:
                self._paths.clear()
            self._paths[key] = path_track(self.centerline, self.lines.offsets(key))
        return self._paths[key]


def evaluate(env, course: Course, vehicle, params, timing, ep_cfg, retries: int = 3) -> dict:
    """One scored episode. Retries non-human interruptions; re-raises a human takeover."""
    last = ""
    track = course.timing
    for attempt in range(retries):
        drv = PathDriver(course.path(params["line"]), vehicle, params)
        try:
            res = run_lap_episode(env, track, drv, timing, ep_cfg)
            res["attempts"] = attempt + 1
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
            if e.reason == "game_paused" and hasattr(env, "spin_for"):
                env.spin_for(2.0)
    raise Interrupted(f"gave_up: {last}")


def write_report(sess: Session, meta: dict, names: list[str]) -> None:
    trials = [t for t in sess.trials if "cost" in t]
    if not trials:
        return
    base = next((t for t in trials if t.get("kind") == "baseline"), None)
    best = min(trials, key=lambda t: t["cost"])
    ok = [t for t in trials if t.get("status") == "ok"]
    lines = [f"# Lap-time tuning: {meta['session']}", "",
             f"- Track: {meta['track_id']} ({meta['track_length_m']:.1f} m), car: {meta.get('car_id', '?')}, "
             f"env: {meta['env']}",
             f"- Started {meta['started']}, report {now_iso()}",
             f"- Episodes: {len(trials)} ({len(ok)} finished, {len(trials) - len(ok)} DNF), laps per episode: "
             f"{meta['laps']}, objective: {meta['objective']}",
             f"- Tuned parameters: {', '.join(names)}", ""]
    if base:
        lines.append(f"- Baseline (defaults): {lap_line(base)}")
    lines.append(f"- Best: trial {best['trial']} (gen {best.get('gen')}): {lap_line(best)}")
    if base and base.get("status") == "ok" and best.get("status") == "ok":
        lines.append(f"- Improvement: {base['cost'] - best['cost']:.3f} s "
                     f"({100 * (base['cost'] - best['cost']) / base['cost']:.1f} %)")
    lines += ["", "## Best cost per generation", "", "| gen | best | gen median | finished |", "|---:|---:|---:|---:|"]
    gens = sorted({t["gen"] for t in trials if isinstance(t.get("gen"), int) and t["gen"] >= 0})
    run_best = math.inf
    for g in gens:
        cs = [t["cost"] for t in trials if t.get("gen") == g and t.get("kind") == "candidate"]
        if not cs:
            continue
        run_best = min(run_best, min(cs))
        fin = sum(1 for t in trials if t.get("gen") == g and t.get("status") == "ok" and t.get("kind") == "candidate")
        lines.append(f"| {g} | {run_best:.3f} | {float(np.median(cs)):.3f} | {fin}/{len(cs)} |")
    lines += ["", "## Best parameters", "", "| parameter | default | best | range | meaning |", "|---|---:|---:|---|---|"]
    d = default_params()
    for p in PARAM_SPACE:
        mark = "" if p.name in names else " (fixed)"
        lines.append(f"| {p.name}{mark} | {d[p.name]:.3f} | {best['params'][p.name]:.3f} | {p.lo:g}..{p.hi:g} | {p.doc} |")
    rev = [t for t in trials if t.get("kind") == "reeval"]
    if rev:
        lines += ["", "## Re-evaluations of the best candidate", ""]
        lines += [f"- trial {t['trial']} (of {t.get('of_trial')}): {lap_line(t)}" for t in rev]
    lines += ["", "Penalties are estimated from ground truth (cone inside the car footprint, whole car outside the "
              "corridor); the game itself does not report them.", ""]
    (sess.root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=["ros", "kinematic"], default="ros")
    ap.add_argument("--track", default="", help="track id (tracks/<id>.json) or 'oval' (kinematic only); "
                                                "ros: defaults to the game's track")
    ap.add_argument("--session", default="")
    ap.add_argument("--output-root", default=str(REPO / "bridge" / "recordings" / "laptune"))
    ap.add_argument("--params", default="all", help="comma-separated subset of: " + ", ".join(PARAM_BY_NAME))
    ap.add_argument("--init", default="", help="JSON file with starting parameters (e.g. a previous best.json)")
    ap.add_argument("--popsize", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--generations", type=int, default=0, help="stop after this many generations (0 = no limit)")
    ap.add_argument("--hours", type=float, default=0.0, help="stop starting new episodes after this (0 = no limit)")
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--objective", choices=["sum", "best"], default="sum")
    ap.add_argument("--start-offset", type=float, default=6.0)
    ap.add_argument("--reeval-every", type=int, default=5, help="re-drive the best candidate every N generations")
    ap.add_argument("--replay", default="", help="drive the parameters of this JSON file (best.json) instead")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--reverse", choices=["auto", "yes", "no"], default="auto",
                    help="driving direction vs. the centerline point order (auto: meta.start.reverse)")
    ap.add_argument("--slalom", choices=["alternate", "ignore"], default="alternate",
                    help="'center' cones: pass consecutive ones on alternating sides, or ignore them")
    ap.add_argument("--no-traj", action="store_true")
    args = ap.parse_args(argv)

    names = list(PARAM_BY_NAME) if args.params == "all" else [n.strip() for n in args.params.split(",") if n.strip()]
    bad = [n for n in names if n not in PARAM_BY_NAME]
    if bad:
        ap.error(f"unknown parameters: {bad}")
    reverse = None if args.reverse == "auto" else args.reverse == "yes"

    # ---- environment and track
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
    else:
        env = KinematicEnv()
        track_id = args.track or "oval"
        vehicle = env.vehicle
    track = oval_track() if track_id == "oval" else Track.load(track_id, reverse=reverse)
    course = Course(track, vehicle, args.slalom)
    for w in course.lines.warnings:
        print(f"line planning: {w}", flush=True)
    timing = TimingConfig(laps=args.laps)
    ep_cfg = EpisodeConfig(start_offset_m=args.start_offset, traj_hz=0.0 if args.no_traj else 10.0)

    session = args.session or (dt.datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{track_id}_{args.env}")
    sess = Session(Path(args.output_root) / session)
    meta_path = sess.root / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {
        "session": session, "started": now_iso(), "env": args.env, "track_id": track_id,
        "track_length_m": track.length, "car_id": car_id, "laps": args.laps, "objective": args.objective,
        "params": names, "direction": "ccw" if track.signed_area() > 0 else "cw", "slalom": args.slalom,
        "obstacles": [{"s": round(o.s0, 1), "side": "left" if o.side > 0 else "right", "cones": len(o.cones)}
                      for o in course.lines.obstacles]}
    sess.write_json("meta.json", meta)
    print(f"session {sess.root}\ntrack {track_id}: {track.length:.1f} m, {meta['direction']}, "
          f"{len(track.cones_xy)} cones | env {args.env} | car {car_id or '-'}", flush=True)

    base_params = default_params()
    if args.init:
        base_params.update({k: float(v) for k, v in json.loads(Path(args.init).read_text(encoding="utf-8"))
                            .get("params", {}).items() if k in PARAM_BY_NAME})
    t_end = time.time() + args.hours * 3600.0 if args.hours > 0 else math.inf
    trial_no = len(sess.trials)

    def run_trial(kind: str, params: dict, gen: int | None = None, idx: int | None = None, **extra) -> dict:
        nonlocal trial_no
        trial_no += 1
        tid = f"t{trial_no:05d}"
        res = evaluate(env, course, vehicle, params, timing, ep_cfg)
        traj = {k: res.pop(k) for k in ("traj_fields", "traj") if k in res}
        rec = {"trial": tid, "kind": kind, "gen": gen, "idx": idx, "time": now_iso(), "params": params, **extra, **res}
        sess.add(rec, traj or None)
        print(f"  {tid} {kind:9s} gen {gen if gen is not None else '-':>3} #{idx if idx is not None else '-'}: "
              f"{lap_line(res)}  ({res['wall_s']:.0f} s)", flush=True)
        if res.get("post_human"):
            raise Interrupted(f"after {tid}: {res.get('post_issue')}", human=True)
        return rec

    try:
        if args.replay:
            params = {**default_params(), **json.loads(Path(args.replay).read_text(encoding="utf-8"))["params"]}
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
            for i, x in enumerate(xs):
                done = sess.find(gen, i)
                if done is None:
                    if time.time() >= t_end:
                        break
                    done = run_trial("candidate", params_from_unit(x, names, base_params), gen=gen, idx=i,
                                     unit=[round(float(v), 5) for v in x])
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
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    write_report(sess, meta, names)
    print(f"done: {sess.root / 'REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
