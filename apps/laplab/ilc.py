"""Iterative learning control (ILC) for a course driven again and again (skidpad): a curvature feedforward
correction dk(s) and a speed correction dv(s) for the trim driver, learned from the previous runs.

    w(s)        = clip((alpha_cap - alpha_f(s)) / SAT_BAND_DEG, 0, 1)     1: front tyres below their peak
    dk_{j+1}(s) = clip( Q[ dk_j(s) - gain * w * e_j(s + v lead_s) / lam^2 ], +-dk_max )
    dv_{j+1}(s) = clip( Q[ dv_j(s) - gain_v * (1 - w) * max(0, e_out(s + v lead_v_s))
                               + probe * w * [|e(s + v lead_v_s)| < PROBE_BAND] ], +-dv_max )

- e_j(s): the trim driver's lateral error (m, + left of the reference) at path position s in run j;
  e_out = the part of it towards the outside of the corner.
- Steering is learned only where the front tyres have grip to give. In game at the front limit more curvature
  only scrubs and a steering-only ILC wound dk up run after run while the car still ran 0.2-0.4 m wide.
- Where the front is saturated and the car runs wide, the speed target is lowered there (lead_v_s earlier);
  with `probe` > 0 it is raised a little where the tyres are below the peak and the line is held, so the
  speed profile creeps towards the limit run by run.
- lead: the error shows up about lead_s (steering) / lead_v_s (speed) seconds after its cause.
- Q: moving average over +-q_m metres, so the corrections stay smooth and do not learn frame noise.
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


SAT_BAND_DEG = 1.5    # steering learning fades out over this band below alpha_cap
PROBE_BAND_M = 0.10   # the speed probe only where the line is held this well
NO_ALPHA_WIDE_M = 0.15  # without slip angles: running wide by more than this counts as saturated


def empty_table(path) -> dict:
    n = len(path.s)
    return {"s": np.asarray(path.s, dtype=float), "dk": np.zeros(n), "dv": np.zeros(n)}


def table_to_json(tab: dict, **meta) -> dict:
    return {"s": [round(float(x), 4) for x in tab["s"]], "dk": [round(float(x), 6) for x in tab["dk"]],
            "dv": [round(float(x), 4) for x in tab.get("dv", np.zeros(len(tab["s"])))], **meta}


def table_from_json(d: dict) -> dict:
    s = np.asarray(d["s"], dtype=float)
    return {"s": s, "dk": np.asarray(d["dk"], dtype=float),
            "dv": np.asarray(d["dv"], dtype=float) if "dv" in d else np.zeros(len(s))}


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    kern = np.ones(2 * n + 1) / (2 * n + 1)
    return np.convolve(np.pad(x, n, mode="edge"), kern, mode="valid")


def ilc_update(tab: dict, trace: list, lam: float, gain: float = 0.5, lead_s: float = 0.3, q_m: float = 1.5,
               dk_max: float = 0.03, curvature: np.ndarray | None = None, alpha_cap: float = 99.0,
               gain_v: float = 0.0, lead_v_s: float = 0.8, probe: float = 0.0,
               dv_max: float = 1.5) -> tuple[dict, dict]:
    """New table from the old one and the trace [(s, e_y, v[, alpha_f]), ...] of one run. Returns (table, stats).

    `curvature` (path curvature on the table's grid) is needed for the speed part (which side is outside)."""
    s_grid, dk = tab["s"], tab["dk"].copy()
    dv = tab.get("dv", np.zeros(len(s_grid))).copy()
    tr = np.asarray(trace, dtype=float)
    if len(tr) < 10:
        return tab, {"n": len(tr)}
    order = np.argsort(tr[:, 0], kind="stable")
    tr = tr[order]
    s_r, keep = np.unique(tr[:, 0], return_index=True)
    tr = tr[keep]
    e_r, v_r = tr[:, 1], tr[:, 2]
    a_r = tr[:, 3] if tr.shape[1] > 3 else np.zeros(len(tr))
    covered = (s_grid >= s_r[0]) & (s_grid <= s_r[-1])
    e_g = np.where(covered, np.interp(s_grid, s_r, e_r), 0.0)
    v_g = np.interp(s_grid, s_r, v_r)
    a_g = np.where(covered, np.interp(s_grid, s_r, a_r), 0.0)
    has_alpha = bool(np.any(a_r > 0.0))
    if curvature is not None:
        side = np.where(np.abs(curvature) > 1e-3, -np.sign(curvature), 0.0)   # outward direction (+ left)
    else:
        side = np.zeros(len(s_grid))
    if has_alpha:
        w = np.clip((alpha_cap - a_g) / SAT_BAND_DEG, 0.0, 1.0)
    else:   # no wheel data: running wide by more than NO_ALPHA_WIDE_M counts as saturated
        w = 1.0 - (e_g * side > NO_ALPHA_WIDE_M).astype(float)
    e_lead = np.interp(s_grid + v_g * lead_s, s_grid, e_g)
    w_lead = np.interp(s_grid + v_g * lead_s, s_grid, w)
    dk = dk - gain * w_lead * e_lead / (lam * lam)
    ds = float(np.median(np.diff(s_grid)))
    n = max(1, int(round(q_m / ds)))
    dk = np.clip(_smooth(dk, n), -dk_max, dk_max)
    if curvature is not None and (gain_v > 0.0 or probe > 0.0):
        s_l = s_grid + v_g * lead_v_s
        e_v = np.interp(s_l, s_grid, e_g)
        w_v = np.interp(s_l, s_grid, w)
        e_out = np.maximum(0.0, e_v * np.interp(s_l, s_grid, side))
        sat_v = 1.0 - w_v
        upd = -gain_v * sat_v * e_out + probe * (1.0 - sat_v) * (np.abs(e_v) < PROBE_BAND_M) * (side != 0.0)
        dv = np.clip(_smooth(dv + np.where(covered, upd, 0.0), n), -dv_max, dv_max)
    stats = {"n": int(len(tr)), "e_rms": round(float(np.sqrt(np.mean(e_r ** 2))), 4),
             "e_max": round(float(np.abs(e_r).max()), 4), "dk_rms": round(float(np.sqrt(np.mean(dk ** 2))), 5),
             "dk_max": round(float(np.abs(dk).max()), 5), "dv_mean": round(float(dv[covered].mean()), 4),
             "dv_min": round(float(dv.min()), 4), "dv_max": round(float(dv.max()), 4),
             "sat_frac": round(float(np.mean(a_r > alpha_cap)), 3)}
    return {"s": s_grid, "dk": dk, "dv": dv}, stats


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
    ap.add_argument("--env", choices=["ros", "kin", "dyn"], default="kin")
    ap.add_argument("--dyn-model", default="", help="--env dyn: model JSON written by dynfit.py")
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
    ap.add_argument("--gain-v", type=float, default=1.0, help="speed cut per metre run wide at the front limit "
                                                            "((m/s)/m per run)")
    ap.add_argument("--lead-v", type=float, default=0.8, help="speed lead (s)")
    ap.add_argument("--probe", type=float, default=0.0, help="speed raise per run where the line is held and the "
                                                            "front is below its peak (m/s)")
    ap.add_argument("--dv-max", type=float, default=1.5, help="max |dv| (m/s)")
    ap.add_argument("--scoring", choices=["fs", "ksae", "ksae_gates"], default="fs")
    ap.add_argument("--transitions", choices=["tangent", "clothoid"], default="tangent")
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
    elif args.env == "dyn":
        from dynenv import DynEnv
        if not args.dyn_model:
            print("--env dyn needs --dyn-model <json>", file=sys.stderr)
            return 2
        env = DynEnv(args.dyn_model)
        track_id = args.track or "FSK-2026-Skidpad"
    else:
        env = KinematicEnv()
        track_id = args.track or "FSK-2026-Skidpad"
    vehicle = env.vehicle
    course = make_course(track_id, vehicle, laps=1, objective="sum", start_offset_m=6.0, slalom="alternate",
                         reverse=None, event="auto", driver="trim", scoring=args.scoring,
                         transitions=args.transitions)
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
                                  "dk_max": args.dk_max, "gain_v": args.gain_v, "lead_v_s": args.lead_v,
                                  "probe": args.probe, "dv_max": args.dv_max, "start_table": args.table or None})
    print(f"session {sess.root}\ncourse {track_id}: path {path.length:.1f} m | env {args.env}", flush=True)
    ep_cfg = EpisodeConfig(traj_hz=10.0)
    best = None          # (cost, trial, table)
    probe = args.probe
    runs = args.iters if args.iters > 0 else args.repeats
    k0 = len(sess.trials)
    try:
        for k in range(runs):
            tid = f"t{k0 + k + 1:05d}"
            sess.write_json(f"ilc_{k0 + k + 1:03d}.json", table_to_json(table, params=params))
            res, trace = run_once(env, course, vehicle, params, table, ep_cfg)
            new_table, stats = ilc_update(table, trace, params["tr_lambda"], args.gain, args.lead, args.q,
                                          args.dk_max, curvature=np.asarray(path.curvature, dtype=float),
                                          alpha_cap=params["alpha_cap"], gain_v=args.gain_v, lead_v_s=args.lead_v,
                                          probe=probe, dv_max=args.dv_max)
            traj = {key: res.pop(key) for key in ("traj_fields", "traj") if key in res}
            rec = {"trial": tid, "kind": "ilc", "iter": k0 + k, "time": now_iso(), "params": params,
                   "table": f"ilc_{k0 + k + 1:03d}.json", "trace_stats": stats, **res}
            sess.add(rec, traj or None)
            print(f"  {tid} ilc {k0 + k:2d}: {result_line(res)} | e_rms {stats.get('e_rms')} e_max "
                  f"{stats.get('e_max')} | dk_rms {stats.get('dk_rms')} dv {stats.get('dv_min')}.."
                  f"{stats.get('dv_max')} sat {stats.get('sat_frac')}", flush=True)
            if best is None or res["cost"] < best[0]:
                best = (res["cost"], tid, table)
                sess.write_json("ilc_best.json", table_to_json(table, params=params, trial=tid, cost=res["cost"]))
            if res.get("post_human"):
                raise Interrupted(f"after {tid}: {res.get('post_issue')}", human=True)
            if args.iters > 0 and res["status"] == "ok":
                table = new_table
            elif args.iters > 0:
                table = best[2]
                probe *= 0.5
                print(f"    DNF: back to the best table ({best[1]}), probe {probe:.3f}", flush=True)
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
