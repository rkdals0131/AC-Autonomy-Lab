"""Closed-loop evaluation of an imitation student against its teacher with bench.py (docs/11_imitation.md).

  pixi run python apps/laplab/policy/evaluate.py --onnx bridge/recordings/models/policy/skid_bc0_mlp.onnx

Runs = {teacher, student} x event x env (v0, v1) x conditions, through bench.run_bench, so the numbers are the
bench's (the timer and cone penalties on the GT course, the student behind its estimator est=<obs_source spec>,
the teacher as bench runs it: on what the car sensed, NOT privileged).
Condition sets: 'accept' = nominal + the model group (robust.CHECK_SET: grip, balance, delay, start pose; the
acceptance set of B2), 'noise' = loc mid, loc high, latency 3f with `seeds` seeds (bench seeds start at 0; the
training data uses seeds >= 10000).
Gap = student cost - teacher cost, paired per run (same env, condition, seed); DNF runs count at their DNF cost
(1000 + ...), so the mean gap is dominated by DNFs; gap_ok is the mean over pairs where both finished.
The teacher's runs are cached (bridge/recordings/imitation/eval_cache/) by teacher spec, events, envs, conditions
and seeds.

Validation (model selection, never the acceptance set): validate() drives the student alone on VAL_SETS, randomized
episodes like the training data (collect.sample_specs) from seed streams no training run uses: 16 on the ACL KSAE
skidpad and 8 on the FSK 2026 skidpad (a track the students never trained on). The reference is the privileged
teacher on the same episodes (cached). Score = mean student cost (DNF at its DNF cost).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAPLAB = HERE.parent
REPO = LAPLAB.parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
if str(LAPLAB) not in sys.path:
    sys.path.insert(0, str(LAPLAB))

import numpy as np  # noqa: E402

from policy.collect import DEFAULT_EVENT, DEFAULT_TEACHER, MODELS, abs_spec, budget, resolve, student_spec  # noqa: E402

CACHE = REPO / "bridge" / "recordings" / "imitation" / "eval_cache"
NOISE_CONDS = ("loc mid", "loc high", "latency 3f")


VAL_SETS = (("acl", DEFAULT_EVENT, 900, 16), ("fsk", "skidpad:FSK-2026-Skidpad:ksae", 901, 8))


def val_specs(sets=VAL_SETS, models=("v0", "v1"), grip=(0.92, 1.08)):
    """Episodes of validation sets (name, event spec or tuple of them, seed stream, n[, act_profile])."""
    from policy.collect import sample_specs
    out, ep0 = [], 0
    for st in sets:
        _, event, seed, n = st[:4]
        out += sample_specs(n, seed=seed, events=tuple(event) if isinstance(event, (tuple, list)) else (event,),
                            ep0=ep0, models=tuple(models), grip=tuple(grip))
        ep0 += n
    return out


def set_act_profiles(sets, act_profile: str = "") -> list[str]:
    """The actuator profile of every validation episode: the set's own 5th field, else act_profile ('' = none;
    a set may say '-' for none)."""
    out = []
    for st in sets:
        own = st[4] if len(st) > 4 else None
        prof = act_profile if own is None else ("" if own == "-" else own)
        out += [resolve(prof) if prof else ""] * int(st[3])
    return out


def _run_jobs(jobs, workers):
    from policy.collect import run_job
    if workers <= 1:
        return [run_job(j) for j in jobs]
    from lowprio import low_priority_pool
    with low_priority_pool(workers) as ex:
        return list(ex.map(run_job, jobs))


def validate(onnx: str, teacher: str = DEFAULT_TEACHER, workers: int = 4, est: str | None = None,
             refresh_teacher: bool = False, act_profile: str = "", sets=VAL_SETS, models=("v0", "v1"),
             grip=(0.92, 1.08)) -> dict:
    """Student-alone runs on the validation episodes; returns {"score", "dnf", "cones", "gap", per track, rows}."""
    from dataclasses import asdict
    from policy import contract as C
    spec_est = est or C.estimator_spec_of(C.read_onnx_metadata(resolve(onnx)))
    from policy.layouts import resolve_teacher
    teacher = abs_spec(resolve_teacher(teacher))
    stud = student_spec(onnx, teacher, est=spec_est)
    specs = val_specs(sets, models, grip)
    t0 = time.time()
    aps = set_act_profiles(sets, act_profile)
    key = hashlib.sha1(json.dumps([teacher, [asdict(s) for s in specs], "smooth"] + (
        [aps[0]] if len(set(aps)) == 1 and aps[0] else [aps] if any(aps) else [])).encode()).hexdigest()[:12]
    cpath = CACHE / f"val_teacher_{key}.json"
    if cpath.exists() and not refresh_teacher:
        trows = json.loads(cpath.read_text(encoding="utf-8"))
    else:
        trows = _run_jobs([{"spec": asdict(s), "teacher": teacher, "beta": 1.0, "root": None, "est": spec_est,
                            "act_profile": a} for s, a in zip(specs, aps)], workers)
        CACHE.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(trows, indent=1), encoding="utf-8")
    srows = _run_jobs([{"spec": asdict(s), "teacher": teacher, "student": stud, "student_only": True, "root": None,
                        "est": spec_est, "act_profile": a} for s, a in zip(specs, aps)], workers)
    tmap = {r["ep"]: r for r in trows}

    def summ(rows):
        if not rows:
            return {}
        sc = np.array([r["cost"] for r in rows])
        tc = np.array([tmap[r["ep"]]["cost"] for r in rows])
        out = {"n": len(rows), "score": round(float(sc.mean()), 4), "teacher": round(float(tc.mean()), 4),
               "gap": round(float((sc - tc).mean()), 4), "dnf": sum(r["status"] != "ok" for r in rows),
               "teacher_dnf": sum(tmap[r["ep"]]["status"] != "ok" for r in rows),
               "cones": sum(r["cones"] for r in rows)}
        sm = [r.get("smooth") or {} for r in rows]
        for k in ("steer_rate_p99", "steer_acc_p99", "long_rate_p99", "lat_jerk_p99"):
            v = [m[k] for m in sm if k in m]
            if v:
                out[k] = round(float(np.median(v)), 3)        # median over runs of the per-run p99
        if any("steer_rate_max" in m for m in sm):
            out["steer_rate_max"] = round(max(m.get("steer_rate_max", 0.0) for m in sm), 3)
        return out
    out = {"onnx": str(onnx), "all": summ(srows), "teacher_smooth": _smooth_of(trows),
           "wall_s": round(time.time() - t0, 1),
           "rows": [{k: r.get(k) for k in ("ep", "tag", "status", "cost", "cones", "smooth")} for r in srows]}
    ep0 = 0
    for st in sets:
        name, n = st[0], st[3]
        out[name] = summ([r for r in srows if ep0 <= r["ep"] < ep0 + n])
        ep0 += n
    out["sets"] = [x[0] for x in sets]
    hs = [x[0] for x in sets if x[0].endswith("_heldout")]
    for h in [x[0] for x in sets if x[0].endswith("_heldout_act")]:   # actuator penalty on held-out layouts
        if out.get(h) and out.get(h[:-4]):
            out[h + "_gap"] = round(out[h]["gap"] - out[h[:-4]]["gap"], 4)
    for h in hs:                    # generalization gap per family: held-out gap - train gap
        tr = h[:-len("_heldout")] + "_train"
        if out.get(h) and out.get(tr):
            out[h[:-len("_heldout")] + "_gen_gap"] = round(out[h]["gap"] - out[tr]["gap"], 4)
    return out


def _smooth_of(rows) -> dict:
    sm = [r.get("smooth") or {} for r in rows]
    out = {}
    for k in ("steer_rate_p99", "steer_acc_p99", "long_rate_p99", "lat_jerk_p99"):
        v = [m[k] for m in sm if k in m]
        if v:
            out[k] = round(float(np.median(v)), 3)
    return out


def condition_sets(sets=("accept", "noise")) -> dict[str, list[str]]:
    import robust
    out = {}
    if "accept" in sets:
        out["accept"] = list(robust.CHECK_SET)
    if "noise" in sets:
        out["noise"] = list(NOISE_CONDS)
    return out


def _run(cands, events, envs, conds, seeds, workers, verbose):
    import bench
    conditions = {c: bench.CONDITIONS[c] for c in conds}
    return bench.run_bench(cands, events, envs, conditions, seeds=seeds, workers=workers, verbose=verbose, seed0=0)


def teacher_rows(teacher: str, events, envs, conds, seeds, workers, verbose=False, refresh=False) -> list[dict]:
    key = hashlib.sha1(json.dumps([teacher, events, envs, conds, seeds]).encode()).hexdigest()[:12]
    path = CACHE / f"teacher_{key}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))["rows"]
    res = _run([teacher], events, envs, conds, seeds, workers, verbose)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"teacher": teacher, "events": events, "envs": envs, "conds": conds, "seeds": seeds,
                                "rows": res["rows"]}, indent=1), encoding="utf-8")
    return res["rows"]


def gap_table(student: list[dict], teacher: list[dict], groups: dict[str, list[str]]) -> dict:
    """Per condition set: teacher / student mean cost, DNFs, cones, paired gap (all and both-finished)."""
    def key(r):
        return (r["event"], r["env"], r["condition"], r["seed"])
    tmap = {key(r): r for r in teacher if r.get("status") != "n/a"}
    out = {}
    for g, conds in groups.items():
        pairs = [(s, tmap[key(s)]) for s in student if s["condition"] in conds and key(s) in tmap
                 and s.get("status") != "n/a"]
        if not pairs:
            continue
        sc = np.array([s["cost"] for s, _ in pairs])
        tc = np.array([t["cost"] for _, t in pairs])
        both = [(s, t) for s, t in pairs if s["status"] == "ok" and t["status"] == "ok"]
        out[g] = {"runs": len(pairs),
                  "teacher_mean": round(float(tc.mean()), 4), "student_mean": round(float(sc.mean()), 4),
                  "teacher_dnf": sum(t["status"] != "ok" for _, t in pairs),
                  "student_dnf": sum(s["status"] != "ok" for s, _ in pairs),
                  "teacher_cones": sum(t.get("cones", 0) for _, t in pairs),
                  "student_cones": sum(s.get("cones", 0) for s, _ in pairs),
                  "gap": round(float((sc - tc).mean()), 4),
                  "gap_ok": round(float(np.mean([s["cost"] - t["cost"] for s, t in both])), 4) if both else None,
                  "gap_ok_max": round(float(max(s["cost"] - t["cost"] for s, t in both)), 4) if both else None,
                  "both_ok": len(both)}
    return out


def evaluate(onnx: str, teacher: str = DEFAULT_TEACHER, events=(DEFAULT_EVENT,), models=("v0", "v1"),
             sets=("accept", "noise"), seeds: int = 3, workers: int = 4, est: str | None = None,
             verbose: bool = False) -> dict:
    """Bench of the student (and the cached teacher) on the condition sets; returns {"gaps", "rows", ...}."""
    from policy import contract as C
    teacher = abs_spec(teacher)
    spec_est = est or C.estimator_spec_of(C.read_onnx_metadata(resolve(onnx)))
    stud = student_spec(onnx, teacher, est=spec_est)
    envs = [f"dyn:{resolve(MODELS.get(m, m))}" for m in models]
    groups = condition_sets(sets)
    conds = [c for g in groups.values() for c in g]
    conds = list(dict.fromkeys(conds))
    t0 = time.time()
    trows = teacher_rows(teacher, list(events), envs, conds, seeds, workers, verbose)
    res = _run([stud], list(events), envs, conds, seeds, workers, verbose)
    for r in trows:
        r["candidate"] = "teacher"
    gaps = gap_table(res["rows"], trows, groups)
    return {"onnx": str(onnx), "student": stud, "teacher": teacher, "events": list(events), "envs": envs,
            "conds": conds, "seeds": seeds, "gaps": gaps, "rows": res["rows"], "teacher_rows": trows,
            "wall_s": round(time.time() - t0, 1)}


def gap_lines(name: str, gaps: dict) -> list[str]:
    out = []
    for g, s in gaps.items():
        out.append(f"| {name} | {g} | {s['runs']} | {s['teacher_mean']:.3f} | {s['student_mean']:.3f} | "
                   f"{s['teacher_dnf']}/{s['student_dnf']} | {s['teacher_cones']}/{s['student_cones']} | "
                   f"{s['gap']:+.3f} | {s['gap_ok'] if s['gap_ok'] is None else format(s['gap_ok'], '+.3f')} |")
    return out


GAP_HEADER = ["| model | set | runs | teacher mean | student mean | DNF T/S | cones T/S | gap | gap (both ok) |",
              "| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", nargs="+", required=True)
    ap.add_argument("--teacher", default=DEFAULT_TEACHER)
    ap.add_argument("--event", action="append", default=[])
    ap.add_argument("--models", default="v0,v1")
    ap.add_argument("--sets", default="accept,noise")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="", help="write the results as JSON")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--val", action="store_true", help="the validation set instead of the bench sets")
    args = ap.parse_args(argv)
    from lowprio import below_normal
    below_normal()
    workers, _, h = budget(args.workers)
    if h is not None:
        print(f"game lock held by PID {h.get('pid')}: {workers} workers", flush=True)
    out = {}
    lines = list(GAP_HEADER)
    for f in args.onnx:
        if args.val:
            r = validate(f, args.teacher, workers)
            out[f] = r
            print(f"{Path(f).stem}: " + " | ".join(f"{k} {r[k]}" for k in ["all"] + [v[0] for v in VAL_SETS]),
                  flush=True)
            continue
        r = evaluate(f, args.teacher, tuple(args.event or [DEFAULT_EVENT]), tuple(args.models.split(",")),
                     tuple(args.sets.split(",")), args.seeds, workers, verbose=args.verbose)
        out[f] = r
        lines += gap_lines(Path(f).stem, r["gaps"])
        print("\n".join(lines), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
