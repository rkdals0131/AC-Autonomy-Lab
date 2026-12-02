"""Iterative learning control (ILC) for a course driven again and again (skidpad): a curvature feedforward
correction dk(s) for the trim driver, learned from the lateral error of the previous runs.

    dk_{j+1}(s) = clip( Q[ dk_j(s) - gain * e_j(s + v(s) * lead_s) / lam^2 ], +-dk_max )

- e_j(s): the trim driver's lateral error (m, + left of the reference) at path position s in run j.
- lead: the error shows up about lead_s seconds after the curvature that caused it.
- Q: moving average over +-q_m metres, so the correction stays smooth and does not learn frame noise.
- On a steady circle the trim driver's P term holds e = -dk * lam^2, so gain 0.5 halves the error per run.

The game is close to deterministic (the same parameters give lap times within ~0.003 s), which is what ILC
needs: the error it saw last run is the error it will see next run.

  # learn 8 runs in the game from a tuned parameter set (trim driver), then replay the best table 3 times
  pixi run python apps/laplab/ilc.py --env ros --params bridge/recordings/laptune/<session>/best.json --iters 8 \\
      --session ilc1
  pixi run python apps/laplab/ilc.py --env ros --params <best.json> --table <session>/ilc_best.json --iters 0 \\
      --repeats 3 --session ilc1_check
  # offline check of the loop (kinematic stand-in)
  pixi run python apps/laplab/ilc.py --env kin --params <best.json> --iters 6 --session ilc_dry

Output in bridge/recordings/laptune/<session>/: trials.jsonl (kind "ilc", iteration, table stats),
traj/<trial>.json, ilc_<k>.json (the table used in run k) and ilc_best.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from courses import make_course  # noqa: E402
from driver import default_params  # noqa: E402
from envs import Interrupted, KinematicEnv  # noqa: E402
from episode import EpisodeConfig, result_line, run_episode  # noqa: E402
from tune import EXIT_HUMAN, EXIT_NOT_READY, Session, find_track_file, now_iso  # noqa: E402
from track import REPO, TRACKS_DIR  # noqa: E402


def empty_table(path) -> dict:
    return {"s": np.asarray(path.s, dtype=float), "dk": np.zeros(len(path.s))}


def table_to_json(tab: dict, **meta) -> dict:
    return {"s": [round(float(x), 4) for x in tab["s"]], "dk": [round(float(x), 6) for x in tab["dk"]], **meta}


def table_from_json(d: dict) -> dict:
    return {"s": np.asarray(d["s"], dtype=float), "dk": np.asarray(d["dk"], dtype=float)}


def ilc_update(tab: dict, trace: list, lam: float, gain: float = 0.5, lead_s: float = 0.3, q_m: float = 1.5,
               dk_max: float = 0.03) -> tuple[dict, dict]:
    """New table from the old one and the trace [(s, e_y, v), ...] of one run. Returns (table, stats)."""
    s_grid, dk = tab["s"], tab["dk"].copy()
    tr = np.asarray(trace, dtype=float)
    if len(tr) < 10:
        return tab, {"n": len(tr)}
    order = np.argsort(tr[:, 0], kind="stable")
    s_r, e_r, v_r = tr[order, 0], tr[order, 1], tr[order, 2]
    s_r, keep = np.unique(s_r, return_index=True)
    e_r, v_r = e_r[keep], v_r[keep]
    covered = (s_grid >= s_r[0]) & (s_grid <= s_r[-1])
    e_g = np.where(covered, np.interp(s_grid, s_r, e_r), 0.0)
    v_g = np.interp(s_grid, s_r, v_r)
    e_lead = np.interp(s_grid + v_g * lead_s, s_grid, e_g)
    dk = dk - gain * e_lead / (lam * lam)
    ds = float(np.median(np.diff(s_grid)))
    n = max(1, int(round(q_m / ds)))
    kern = np.ones(2 * n + 1) / (2 * n + 1)
    dk = np.convolve(np.pad(dk, n, mode="edge"), kern, mode="valid")
    dk = np.clip(dk, -dk_max, dk_max)
    stats = {"n": int(len(tr)), "e_rms": round(float(np.sqrt(np.mean(e_r ** 2))), 4),
             "e_max": round(float(np.abs(e_r).max()), 4), "dk_rms": round(float(np.sqrt(np.mean(dk ** 2))), 5),
             "dk_max": round(float(np.abs(dk).max()), 5)}
    return {"s": s_grid, "dk": dk}, stats


def run_once(env, course, vehicle, params, table, ep_cfg, retries: int = 3):
    last = ""
    for _ in range(retries):
        path = course.path(params)
        drv = course.make_driver(path, vehicle, params)
        drv.ilc = table
        try:
            res = run_episode(env, drv, course.make_timer(path), course.start_pose(path), ep_cfg)
            return res, drv.trace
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", choices=["ros", "kin"], default="kin")
    ap.add_argument("--track", default="", help="kin: track id (default FSK-2026-Skidpad); ros: from the game")
    ap.add_argument("--params", required=True, help="JSON with 'params' (e.g. a best.json of a trim session)")
    ap.add_argument("--set", default="", help="overrides, e.g. 'k_us=0.004'")
    ap.add_argument("--table", default="", help="start from this ILC table (ilc_best.json)")
    ap.add_argument("--iters", type=int, default=6, help="learning runs (0: only drive the table)")
    ap.add_argument("--repeats", type=int, default=1, help="with --iters 0: runs of the fixed table")
    ap.add_argument("--gain", type=float, default=0.5)
    ap.add_argument("--lead", type=float, default=0.3, help="lead (s)")
    ap.add_argument("--q", type=float, default=1.5, help="smoothing half-width (m)")
    ap.add_argument("--dk-max", type=float, default=0.03, help="max |dk| (1/m)")
    ap.add_argument("--session", default="")
    ap.add_argument("--output-root", default=str(REPO / "bridge" / "recordings" / "laptune"))
    args = ap.parse_args(argv)

    params = {**default_params(), **json.loads(Path(args.params).read_text(encoding="utf-8"))["params"]}
    for kv in filter(None, (x.strip() for x in args.set.split(","))):
        k, v = kv.split("=")
        params[k.strip()] = float(v)

    if args.env == "ros":
        from ros_env import AcRosEnv
        env = AcRosEnv()
        try:
            info = env.wait_ready()
        except TimeoutError as e:
            print(f"relay not ready: {e}", file=sys.stderr)
            return EXIT_NOT_READY
        track_id = find_track_file(info["track_id"], TRACKS_DIR) or ""
        if not track_id:
            print(f"game track '{info['track_id']}' has no tracks/<id>.json", file=sys.stderr)
            return EXIT_NOT_READY
    else:
        env = KinematicEnv()
        track_id = args.track or "FSK-2026-Skidpad"
    vehicle = env.vehicle
    course = make_course(track_id, vehicle, laps=1, objective="sum", start_offset_m=6.0, slalom="alternate",
                         reverse=None, event="auto", driver="trim")
    path = course.path(params)
    table = table_from_json(json.loads(Path(args.table).read_text(encoding="utf-8"))) if args.table \
        else empty_table(path)
    if len(table["s"]) != len(path.s):
        print("the table does not match the path of these parameters", file=sys.stderr)
        return 1

    session = args.session or ("ilc_" + now_iso().replace(":", "").replace("-", "")[:15])
    sess = Session(Path(args.output_root) / session)
    sess.write_json("meta.json", {"session": session, "started": now_iso(), "env": args.env, "track_id": track_id,
                                  "params": params, "gain": args.gain, "lead_s": args.lead, "q_m": args.q,
                                  "dk_max": args.dk_max, "start_table": args.table or None})
    print(f"session {sess.root}\ncourse {track_id}: path {path.length:.1f} m | env {args.env}", flush=True)
    ep_cfg = EpisodeConfig(traj_hz=10.0)
    best = None
    runs = args.iters if args.iters > 0 else args.repeats
    k0 = len(sess.trials)
    try:
        for k in range(runs):
            tid = f"t{k0 + k + 1:05d}"
            sess.write_json(f"ilc_{k0 + k + 1:03d}.json", table_to_json(table, params=params))
            res, trace = run_once(env, course, vehicle, params, table, ep_cfg)
            new_table, stats = ilc_update(table, trace, params["tr_lambda"], args.gain, args.lead, args.q,
                                          args.dk_max)
            traj = {key: res.pop(key) for key in ("traj_fields", "traj") if key in res}
            rec = {"trial": tid, "kind": "ilc", "iter": k0 + k, "time": now_iso(), "params": params,
                   "table": f"ilc_{k0 + k + 1:03d}.json", "trace_stats": stats, **res}
            sess.add(rec, traj or None)
            print(f"  {tid} ilc {k0 + k:2d}: {result_line(res)} | e_rms {stats.get('e_rms')} e_max "
                  f"{stats.get('e_max')} | dk_rms {stats.get('dk_rms')}", flush=True)
            if best is None or res["cost"] < best[0]:
                best = (res["cost"], tid)
                sess.write_json("ilc_best.json", table_to_json(table, params=params, trial=tid, cost=res["cost"]))
            if res.get("post_human"):
                raise Interrupted(f"after {tid}: {res.get('post_issue')}", human=True)
            if args.iters > 0 and res["status"] == "ok":
                table = new_table
            elif args.iters > 0:
                print("    DNF: the table is not updated from this run", flush=True)
    except Interrupted as e:
        print(f"stopped: {e.reason}", flush=True)
        return EXIT_HUMAN if e.human else 1
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001
            pass
    print(f"done: best {best[0]:.3f} ({best[1]})" if best else "done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
