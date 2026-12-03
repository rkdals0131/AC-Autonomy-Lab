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
    args = ap.parse_args(argv)
    from lowprio import below_normal
    below_normal()
    workers, _, h = budget(args.workers)
    if h is not None:
        print(f"game lock held by PID {h.get('pid')}: {workers} workers", flush=True)
    out = {}
    lines = list(GAP_HEADER)
    for f in args.onnx:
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
