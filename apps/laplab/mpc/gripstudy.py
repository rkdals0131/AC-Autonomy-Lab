"""Unknown-grip start study (A4, docs/10 section 13): how should the MPC start when its grip prior is wrong?

A driver starts conservative, probes, feels the limit and then pushes. This runs that question offline on DynEnv:
the plant is a DynEnv model scaled in friction (the truth), the MPC's single-track model is fitted to a base model
(its prior), and each (truth, layout, candidate) is a sequence of attempts as the rules give them (KSAE autonomous
formula: skidpad 4 attempts timed start to finish, best corrected time; autocross 2; acceleration 4). The driver
object lives across the attempts, so a candidate that carries its grip posterior learns run to run.

Candidates are bench candidate specs plus parameter overrides; an 'oracle' candidate plans with the true grip.
Results: bridge/recordings/bench/<out>/results.json (gitignored), one row per attempt; `report` prints the
distributions (gap of the best corrected time to the oracle, first-attempt gap, cones, DNF, attempts to converge)
over truths and layouts, split into optimistic / exact / pessimistic priors.

    pixi run python apps/laplab/mpc/gripstudy.py run --out a4_grip_skid --event skid --layouts 201-203 \
        --plants v3:0.71,0.83,1,1.2,1.4 --attempts 4
    pixi run python apps/laplab/mpc/gripstudy.py report bridge/recordings/bench/a4_grip_skid/results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (HERE.parent,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

MODELS = REPO / "bridge" / "recordings" / "models"
OUT_DIR = REPO / "bridge" / "recordings" / "bench"
R = "bridge/recordings"
SKID_C = f"{R}/mpc/a2/skid_mpc.json"
ENDU = f"{R}/mpc/a2/endu_mpc.json"

# name -> (parameter overrides, probe on the first attempt); every candidate may raise its speed target up to
# sqrt(1.6) when it believes in more grip than the model (mpc_grip_vref_max), except 'a2' (the A2 default: never)
# every candidate and the oracle: traction control (without it a full-throttle launch below ~0.85 grip spins
# the driven wheels, the front loses its lateral force and even the oracle leaves the course)
COMMON = {"mpc_tc_slip": 0.3}
CANDIDATES = {
    "fixed": ({"mpc_grip_tau": 0.0, "mpc_grip_vref_max": 1.6}, 0.0),
    "a2": ({}, 0.0),
    "a2_up": ({"mpc_grip_vref_max": 1.6}, 0.0),
    "bayes": ({"mpc_grip_bayes": 1.0, "mpc_grip_vref_max": 1.6}, 0.0),
    "bayes_probe": ({"mpc_grip_bayes": 1.0, "mpc_grip_vref_max": 1.6}, 1.0),
}


def model_path(name: str) -> str:
    return str(MODELS / f"ucm_2016_dyn_{name}.json")


def _mpc_of(drv):
    """The MpcDriver under the harness wrappers (estimator, actuator)."""
    for _ in range(10):
        if type(drv).__name__ == "MpcDriver":
            return drv
        nxt = vars(drv).get("inner")
        if nxt is None:
            break
        drv = nxt
    return None


def run_seq(job: dict) -> list[dict]:
    """One (truth, layout, candidate): `attempts` episodes with the same driver object."""
    import bench
    import robust
    from courses import make_course
    from dynenv import DynEnv
    from episode import EpisodeConfig, run_episode
    from mpc import randeval
    randeval._patch()
    base = bench._model(model_path(job["plant"]))
    g = float(job["g"])
    env = DynEnv(robust.scale_mu(base, g, g))
    cand = bench.Candidate.from_spec(job["cand"])
    cand.params.update(job["over"])
    params = {**bench.default_params(), **cand.params}
    veh = env.vehicle
    gt = make_course(job["track"], veh, event=job["kind"], scoring=job["scoring"], **bench.course_options(cand))
    path = gt.path(params)
    # the state estimator knows the prior model (v3), as the car would
    drv, _ = bench.driver_stack(cand, path, veh, params, gt, bench._model(model_path("v3")))
    mpc = _mpc_of(drv)
    rows = []
    for k in range(int(job["attempts"])):
        if mpc is not None:
            mpc.params["mpc_grip_probe"] = float(job["probe"]) if k == 0 else 0.0
        w0 = time.time()
        res = run_episode(env, drv, gt.make_timer(path), gt.start_pose(path), EpisodeConfig(traj_hz=0.0))
        ds = bench.driver_summary(drv) or {}
        fr = [f for f in (mpc.frames if mpc is not None else []) if f.get("mode") == "mpc"]
        rows.append({"name": job["name"], "plant": job["plant"], "g": g, "layout": job["track"], "kind": job["kind"],
                     "attempt": k, "status": res["status"], "reason": res.get("reason", ""), "cost": res["cost"],
                     "cones": len(res.get("cones_hit", [])), "progress_m": res.get("progress_m"),
                     "fallback": ds.get("fallback_share"), "hangs": ds.get("hangs"),
                     "grip_mean": round(float(np.mean([f["grip"] for f in fr])), 4) if fr else None,
                     "grip_end": ds.get("grip_end"), "mu_hat": ds.get("mu_hat"), "mu_sd": ds.get("mu_sd"),
                     "mu_low": ds.get("mu_low"), "t_sure": ds.get("t_sure"), "wall_s": round(time.time() - w0, 1)})
    return rows


def _range(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def make_jobs(event: str, layouts: list[str], plants: dict[str, list[float]], attempts: int,
              names: list[str], oracle: bool = True) -> list[dict]:
    kind, scoring, src = {"skid": ("skidpad", "ksae", SKID_C), "endu": ("circuit", "fs", ENDU),
                          "accel": ("accel", "fs", ENDU)}[event]
    extra = {"skid": ",transitions=clothoid", "endu": ",fc=on", "accel": ""}[event]
    jobs = []
    for plant, gs in plants.items():
        for g in gs:
            for track in layouts:
                common = {"plant": plant, "g": g, "track": track, "kind": kind, "scoring": scoring,
                          "attempts": 1}
                for n in names:
                    over, probe = CANDIDATES[n]
                    # only a carried posterior changes from attempt to attempt (no noise: the rest repeat exactly)
                    k = attempts if float(over.get("mpc_grip_bayes", 0)) > 0 else 1
                    spec = f"name={n},driver=mpc.driver:make,est=st,events={kind},params={src},model=" \
                           f"{model_path('v3')}{extra}"
                    jobs.append({**common, "name": n, "cand": spec, "over": {**COMMON, **over}, "probe": probe,
                                 "attempts": k})
                if oracle:          # the MPC fitted to the truth's base model, planning with the true scale
                    spec = f"name=oracle,driver=mpc.driver:make,est=st,events={kind},params={src},model=" \
                           f"{model_path(plant)}{extra}"
                    jobs.append({**common, "name": "oracle", "cand": spec, "probe": 0.0,
                                 "over": {**COMMON, "mpc_grip_tau": 0.0, "mpc_grip0": g,
                                          "mpc_grip_vref_max": 1.6}})
    return jobs


def cmd_run(a) -> int:
    from lowprio import below_normal, low_priority_pool
    from mpc import model_st
    from mpc.driver import _load_dyn, fitted
    below_normal()
    plants = {}
    for part in a.plants.split(";"):
        name, _, gs = part.partition(":")
        plants[name] = [float(x) for x in gs.split(",")]
    for n in set(plants) | {"v3"}:      # fit once here (cached on disk), not in every worker
        fitted(_load_dyn(model_path(n)))
    if a.event == "skid":
        layouts = [f"rand_skid_s{s}_j10" for s in _range(a.layouts)] + (["acl_proving_ground-all"] if a.acl else [])
    elif a.event == "endu":
        layouts = [f"rand_endu_s{s}_j10" for s in _range(a.layouts)] + (["acl_proving_ground-all"] if a.acl else [])
    else:
        layouts = ["accel_std"]
    names = [n for n in a.cand.split(",") if n]
    jobs = make_jobs(a.event, layouts, plants, a.attempts, names, oracle=not a.no_oracle)
    # the truths' grip relative to the prior model (v3): steady lateral limit at 12 m/s, for the report
    rel = {}
    st3 = fitted(_load_dyn(model_path("v3")))
    for n in plants:
        st = fitted(_load_dyn(model_path(n)))
        rel[n] = model_st.steady_ay_max(st, 12.0, st.apk_f, st.apk_r, 1.0) / \
            model_st.steady_ay_max(st3, 12.0, st3.apk_f, st3.apk_r, 1.0)
    print(f"{len(jobs)} sequences x {a.attempts} attempts, {a.workers} workers; base grip vs v3: "
          + ", ".join(f"{k} {v:.3f}" for k, v in rel.items()), flush=True)
    rows, t0 = [], time.time()
    with low_priority_pool(max(1, a.workers)) as ex:
        futs = [ex.submit(run_seq, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            rs = f.result()
            rows += rs
            r = rs[0]
            print(f"  [{i + 1}/{len(jobs)} {time.time() - t0:6.0f}s] {r['name']:12s} {r['plant']:4s} x{r['g']:.2f} "
                  f"{r['layout']:22s} " + " ".join(f"{x['status']}:{x['cost']:.2f}/{x['cones']}" for x in rs),
                  flush=True)
    out = OUT_DIR / a.out
    out.mkdir(parents=True, exist_ok=True)
    meta = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": a.event, "plants": plants, "rel_grip": rel,
            "attempts": a.attempts, "candidates": {n: CANDIDATES.get(n) for n in names}, "common": COMMON, "wall_s": round(time.time() - t0)}
    (out / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1, default=str),
                                      encoding="utf-8")
    print(f"written to {out}")
    print(report(rows, rel))
    return 0


def report(rows: list[dict], rel: dict | None = None) -> str:
    """Per candidate and prior class (optimistic: the prior grip above the truth by > 5 %, pessimistic: below):
    best corrected time over the attempts and the first attempt against the oracle on the same truth and layout,
    cones per attempt, DNF attempts, the attempt from which the time stays within 1 % of the oracle's
    (converged), the end-of-run grip error of the posterior mean, and the time into the run until it was sure.
    Then the gap per prior error (one row per truth)."""
    rel = rel or {}
    seqs = defaultdict(list)
    for r in rows:
        seqs[(r["name"], r["plant"], r["g"], r["layout"])].append(r)
    for v in seqs.values():
        v.sort(key=lambda r: r["attempt"])
    n_rules = max((r["attempt"] + 1 for r in rows), default=1)
    for k, v in seqs.items():          # deterministic candidates ran once: the same run for every attempt
        if len(v) == 1 and n_rules > 1:
            seqs[k] = [{**v[0], "attempt": i} for i in range(n_rules)]

    def best(rs):
        ok = [r["cost"] for r in rs if r["status"] == "ok"]
        return min(ok) if ok else None

    def err(plant, g):                             # prior error, + optimistic (the prior grip above the truth)
        return 1.0 / (g * rel.get(plant, 1.0)) - 1.0

    def cls(plant, g):
        e = err(plant, g)
        return "optimistic" if e > 0.05 else "pessimistic" if e < -0.05 else "exact"

    def stats(n, keep):
        gb, g1, cones, dnf, n_att, conv, mu_e, t_s, ns = [], [], [], 0, 0, [], [], [], 0
        for (name, plant, g, lay), rs in seqs.items():
            if name != n or not keep(plant, g):
                continue
            orc = seqs.get(("oracle", plant, g, lay))
            ob = best(orc) if orc else None
            ns += 1
            b = best(rs)
            if ob is not None and b is not None:
                gb.append(100 * (b / ob - 1))
            if ob is not None and rs[0]["status"] == "ok":
                g1.append(100 * (rs[0]["cost"] / ob - 1))
            cones += [r["cones"] for r in rs]
            dnf += sum(r["status"] != "ok" for r in rs)
            n_att += len(rs)
            if ob is not None:
                good = [r["status"] == "ok" and r["cost"] <= 1.01 * ob for r in rs]
                conv.append(next((k + 1 for k in range(len(rs)) if all(good[k:])), None))
            if rs[-1].get("mu_hat") is not None and n.startswith("bayes"):
                mu_e.append(100 * (rs[-1]["mu_hat"] / (g * rel.get(plant, 1.0)) - 1))
            if rs[0].get("t_sure") is not None:
                t_s.append(rs[0]["t_sure"])
        return gb, g1, cones, dnf, n_att, conv, mu_e, t_s, ns

    f = lambda xs: f"{np.mean(xs):+.1f} / {np.max(xs):+.1f} %" if xs else "-"  # noqa: E731
    out = [f"attempts per sequence: {n_rules}",
           "| candidate | prior | seq | best gap to oracle mean / max | 1st attempt gap mean / max | cones per attempt | "
           "DNF attempts | converged (attempt, median) | mu end error mean | sure after (s, median, 1st run) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    names = sorted({k[0] for k in seqs} - {"oracle"})
    for n in names:
        for c in ("optimistic", "exact", "pessimistic"):
            gb, g1, cones, dnf, n_att, conv, mu_e, t_s, ns = stats(n, lambda p, g: cls(p, g) == c)
            if not ns:
                continue
            cv = [x for x in conv if x]
            mu_txt = f"{np.mean(mu_e):+.1f} %" if mu_e else "-"
            ts_txt = f"{np.median(t_s):.1f} ({len(t_s)}/{ns})" if t_s else "-"
            out.append(f"| {n} | {c} | {ns} | {f(gb)} | {f(g1)} | {np.mean(cones):.2f} | {dnf}/{n_att} | "
                       f"{len(cv)}/{len(conv)} ({np.median(cv) if cv else '-'}) | {mu_txt} | {ts_txt} |")
    truths = sorted({(k[1], k[2]) for k in seqs}, key=lambda t: -err(*t))
    out += ["", "best / 1st attempt gap to oracle (%, mean over layouts that finished; DNF attempts in brackets) per prior error",
            "| truth | prior error | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for plant, g in truths:
        cells = []
        for n in names:
            gb, g1, _, dnf, n_att, _, _, _, ns = stats(n, lambda p, gg: (p, gg) == (plant, g))
            cell = f"{np.mean(gb):+.1f} / {np.mean(g1):+.1f}" if gb and g1 else "-"
            cells.append(cell + (f" (DNF {dnf}/{n_att})" if dnf else ""))
        out.append(f"| {plant} x{g:.2f} | {100 * err(plant, g):+.0f} % | " + " | ".join(cells) + " |")
    return "\n".join(out)


def cmd_report(a) -> int:
    j = json.loads(Path(a.results).read_text(encoding="utf-8"))
    print(report(j["rows"], j["meta"].get("rel_grip")))
    return 0


# ----------------------------------------------------------------------------------------------- acceleration
ACCEL_PARAMS = f"{R}/laptune/map_accel_stage1/best.json"
SLIP_GRID = (0.05, 0.08, 0.12, 0.16, 0.2, 0.28, 0.36, 0.45)
THR_GRID = (0.4, 0.64, 0.85, 1.0)


def run_accel(job: dict) -> list[dict]:
    """One (grip, start parameters, driver): `attempts` acceleration runs with the same driver object."""
    import bench
    import robust
    from accel import LaunchDriver
    from courses import make_course
    from dynenv import DynEnv
    from episode import EpisodeConfig, run_episode
    from launchlearn import LearningLaunch
    env = DynEnv(robust.scale_mu(bench._model(model_path(job["plant"])), job["g"], job["g"]))
    params = {**bench.default_params(), **job["params"]}
    gt = make_course("accel_std", env.vehicle, event="accel")
    path = gt.path(params)
    drv = (LearningLaunch if job["learn"] else LaunchDriver)(path, env.vehicle, params)
    rows = []
    for k in range(int(job["attempts"])):
        res = run_episode(env, drv, gt.make_timer(path), gt.start_pose(path), EpisodeConfig(traj_hz=0.0))
        rows.append({**{x: job[x] for x in ("name", "plant", "g", "slip0", "thr0")}, "attempt": k,
                     "status": res["status"], "cost": res["cost"], "cones": len(res.get("cones_hit", [])),
                     "tc_slip": float(drv.params["tc_slip"]), "launch_thr": float(drv.params["launch_thr"])})
    if job["learn"]:
        drv.reset()                                          # learn from the last run too (reported)
        rows[-1]["history"] = drv.history
    return rows


def cmd_accel(a) -> int:
    """Acceleration with a wrong traction-control slip target: fixed vs run-to-run learning, against the best
    of a (tc_slip x launch_thr) grid per grip (the oracle)."""
    from lowprio import below_normal, low_priority_pool
    below_normal()
    base = json.loads((REPO / ACCEL_PARAMS).read_text(encoding="utf-8"))["params"]
    grips = [float(x) for x in a.grips.split(",")]
    slips = [float(x) for x in a.slip0.split(",")]
    jobs = []
    for g in grips:
        for s in SLIP_GRID:
            for th in THR_GRID:
                jobs.append({"name": "grid", "plant": a.plant, "g": g, "slip0": s, "thr0": th, "learn": False,
                             "attempts": 1, "params": {**base, "tc_slip": s, "launch_thr": th}})
        for s in slips:
            common = {"plant": a.plant, "g": g, "slip0": s, "thr0": base["launch_thr"],
                      "params": {**base, "tc_slip": s}}
            jobs.append({**common, "name": "fixed", "learn": False, "attempts": 1})
            jobs.append({**common, "name": "learn", "learn": True, "attempts": a.attempts})
    print(f"{len(jobs)} sequences, {a.workers} workers", flush=True)
    rows, t0 = [], time.time()
    with low_priority_pool(max(1, a.workers)) as ex:
        for f in as_completed([ex.submit(run_accel, j) for j in jobs]):
            rows += f.result()
    out = OUT_DIR / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"meta": {"plant": a.plant, "grips": grips, "slip0": slips,
                                                           "wall_s": round(time.time() - t0)}, "rows": rows},
                                                 indent=1, default=str), encoding="utf-8")
    print(f"written to {out}")
    print(accel_report(rows))
    return 0


def accel_report(rows: list[dict]) -> str:
    out = ["| grip | grid best (tc_slip, thr) | start tc_slip | fixed gap | learn gap per attempt | learn best gap | "
           "learned tc_slip |", "|---|---|---|---|---|---|---|"]
    for g in sorted({r["g"] for r in rows}):
        grid = [r for r in rows if r["g"] == g and r["name"] == "grid" and r["status"] == "ok"]
        if not grid:
            continue
        b = min(grid, key=lambda r: r["cost"])
        for s in sorted({r["slip0"] for r in rows if r["g"] == g and r["name"] == "learn"}):
            fx = [r for r in rows if r["g"] == g and r["name"] == "fixed" and r["slip0"] == s]
            ln = sorted([r for r in rows if r["g"] == g and r["name"] == "learn" and r["slip0"] == s],
                        key=lambda r: r["attempt"])
            gap = lambda r: f"{100 * (r['cost'] / b['cost'] - 1):+.1f}" if r["status"] == "ok" else "DNF"  # noqa
            ok = [r["cost"] for r in ln if r["status"] == "ok"]
            out.append(f"| x{g:.2f} | {b['cost']:.3f} s ({b['slip0']:.2f}, {b['thr0']:.2f}) | {s:.2f} | "
                       f"{gap(fx[0]) if fx else '-'} % | {' / '.join(gap(r) for r in ln)} % | "
                       f"{100 * (min(ok) / b['cost'] - 1):+.1f} % | "
                       f"{' > '.join(f'{r['tc_slip']:.3f}' for r in ln)} |" if ok else "")
    return "\n".join(x for x in out if x)


def cmd_accel_report(a) -> int:
    print(accel_report(json.loads(Path(a.results).read_text(encoding="utf-8"))["rows"]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--event", choices=("skid", "endu"), default="skid")
    r.add_argument("--layouts", default="201-203")
    r.add_argument("--acl", action="store_true", help="also the ACL Proving Ground layout")
    r.add_argument("--plants", default="v3:0.71,0.83,1,1.2,1.4;v3c:0.83,1,1.2",
                   help="'<model>:<grip scales>;...' (models/ucm_2016_dyn_<model>.json)")
    r.add_argument("--attempts", type=int, default=4)
    r.add_argument("--cand", default=",".join(CANDIDATES))
    r.add_argument("--no-oracle", action="store_true")
    r.add_argument("--workers", type=int, default=2)
    p = sub.add_parser("report")
    p.add_argument("results")
    c = sub.add_parser("accel")
    c.add_argument("--out", required=True)
    c.add_argument("--plant", default="v3")
    c.add_argument("--grips", default="0.71,0.85,1,1.2,1.4")
    c.add_argument("--slip0", default="0.05,0.12,0.28,0.45", help="start tc_slip values (wrong priors)")
    c.add_argument("--attempts", type=int, default=4)
    c.add_argument("--workers", type=int, default=2)
    q = sub.add_parser("accel-report")
    q.add_argument("results")
    a = ap.parse_args(argv)
    return {"run": cmd_run, "report": cmd_report, "accel": cmd_accel, "accel-report": cmd_accel_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
