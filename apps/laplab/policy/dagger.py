"""BC -> DAgger loop in DynEnv (docs/11_imitation.md).

  pixi run python apps/laplab/policy/dagger.py --run skid_dg --bc-data skid_bc0 --iters 4 --episodes 100

Iteration 0: train on the BC data (the teacher drove) and evaluate (bench, evaluate.py).
Iteration i >= 1: collect --episodes randomized episodes where policy i-1 drives a beta_i mixture (segments of
--hold frames driven by the teacher with probability beta_i) and the teacher labels every frame in shadow
(collect.py; --sync: the teacher's actuator memory follows the executed command; --twin: also measure the label
difference to a teacher that keeps its own memory), aggregate with all earlier data, retrain from scratch, evaluate.
The teacher is any bench.py candidate spec (--teacher): the NMPC teacher is
  --teacher "name=mpc,driver=mpc.driver:make,est=st,params=<mpc.json>".
Output: bridge/recordings/imitation/<run>/dagger.json (per iteration: data, training, gaps) and table.md; models
bridge/recordings/models/policy/<run>_it<i>.onnx; datasets bridge/recordings/datasets/<run>_d<i>/.
Resources are re-checked before every phase (collect.budget: the game lock -> 2 workers, CPU training).
"""
from __future__ import annotations

import argparse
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

from policy.collect import DEFAULT_EVENT, DEFAULT_TEACHER, budget, collect, sample_specs, student_spec  # noqa: E402
from policy.evaluate import GAP_HEADER, evaluate, gap_lines  # noqa: E402
from policy.train import TrainConfig, export_policy, load_many, train  # noqa: E402

OUT = REPO / "bridge" / "recordings" / "imitation"


def _phase(msg: str, max_workers: int) -> int:
    w, dev, h = budget(max_workers)
    lock = f", game lock PID {h.get('pid')} ({h.get('agent')})" if h else ""
    print(f"== {msg} [{w} workers, torch {dev}{lock}] {time.strftime('%H:%M:%S')}", flush=True)
    return w


def train_eval(name: str, data: list[str], cfg: TrainConfig, args, teacher: str) -> dict:
    _phase(f"train {name} on {data}", args.workers)
    ds = load_many(data)
    if args.frames0 is None:
        args.frames0 = len(ds)
    # aggregated data: about as many gradient steps as the BC run (at least 10 epochs), not epochs x growing data
    from dataclasses import replace
    ep = max(10, int(round(cfg.epochs * min(1.0, 1.5 * args.frames0 / len(ds)))))
    net, mean, std, rep = train(ds, replace(cfg, epochs=ep))
    path, par = export_policy(net, mean, std, name, ds, rep)
    rep.update({"onnx": str(path), "parity": par, "datasets": data})
    path.with_suffix(".train.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    w = _phase(f"evaluate {name}", args.workers)
    ev = evaluate(str(path), teacher, tuple(args.event or [DEFAULT_EVENT]), tuple(args.models.split(",")),
                  tuple(args.sets.split(",")), args.seeds, w)
    print("\n".join(GAP_HEADER + gap_lines(name, ev["gaps"])), flush=True)
    return {"name": name, "onnx": str(path), "frames": len(ds), "train": {k: rep[k] for k in (
        "frames_train", "frames_val", "train_s", "device", "final")}, "parity_max_abs": par["max_abs"],
            "parity_ok": par["ok"], "gaps": ev["gaps"], "eval_wall_s": ev["wall_s"],
            "eval_rows": [{k: r.get(k) for k in ("env", "condition", "seed", "status", "cost", "cones", "reason", "laps", "v_max")}
                          for r in ev["rows"]]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--teacher", default=DEFAULT_TEACHER)
    ap.add_argument("--bc-data", nargs="+", required=True, help="dataset(s) the teacher drove (iteration 0)")
    ap.add_argument("--iters", type=int, default=4, help="DAgger iterations after BC")
    ap.add_argument("--episodes", type=int, default=100, help="episodes collected per iteration")
    ap.add_argument("--betas", default="0.5,0.25,0,0", help="beta per iteration (last value repeats)")
    ap.add_argument("--hold", type=int, default=30)
    ap.add_argument("--sync", choices=["exec", "own"], default="own")
    ap.add_argument("--twin", action="store_true")
    ap.add_argument("--est", default="st")
    ap.add_argument("--models", default="v0,v1")
    ap.add_argument("--event", action="append", default=[])
    ap.add_argument("--sets", default="accept,noise")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hidden", default="256,256")
    ap.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    ap.add_argument("--steer-w", type=float, default=TrainConfig.steer_w)
    ap.add_argument("--hist-noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-iter", type=int, default=0, help="resume: iterations below this are read from "
                    "dagger.json (their datasets and models must exist)")
    args = ap.parse_args(argv)
    args.frames0 = None
    from lowprio import below_normal
    below_normal()
    cfg = TrainConfig(hidden=tuple(int(h) for h in args.hidden.split(",")), epochs=args.epochs,
                      steer_w=args.steer_w, hist_noise=args.hist_noise, seed=args.seed)
    betas = [float(b) for b in args.betas.split(",")]
    out_dir = OUT / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "dagger.json"
    log = {"run": args.run, "teacher": args.teacher, "args": vars(args), "iters": []}
    if args.start_iter > 0 and log_path.exists():
        old = json.loads(log_path.read_text(encoding="utf-8"))
        log["iters"] = old["iters"][:args.start_iter]
        if log["iters"]:
            args.frames0 = log["iters"][0]["frames"]      # epoch scaling relative to the BC data, as before
    data = list(args.bc_data)
    for it in log["iters"]:
        if it.get("dataset"):
            data.append(it["dataset"])
    t_run = time.time()
    for i in range(len(log["iters"]), args.iters + 1):
        t0 = time.time()
        entry: dict = {"iter": i}
        if i > 0:
            prev = log["iters"][-1]["onnx"]
            beta = betas[min(i - 1, len(betas) - 1)]
            dname = f"{args.run}_d{i}"
            w = _phase(f"collect {dname} (student {Path(prev).stem}, beta {beta})", args.workers)
            specs = sample_specs(args.episodes, seed=100 + 10 * args.seed + i, models=tuple(args.models.split(",")),
                                 events=tuple(args.event or [DEFAULT_EVENT]))
            col = collect(dname, specs, teacher=args.teacher, student=student_spec(prev, args.teacher, args.est),
                          est=args.est, beta=beta, hold=args.hold, sync=args.sync, twin=args.twin, workers=w,
                          overwrite=True, verbose=False)
            print(f"  {dname}: {col['summary']}", flush=True)
            data.append(dname)
            entry.update({"dataset": dname, "beta": beta, "collect": col["summary"],
                          "collect_wall_s": col["dataset"].get("wall_s")})
        entry.update(train_eval(f"{args.run}_it{i}", list(data), cfg, args, args.teacher))
        entry["wall_s"] = round(time.time() - t0, 1)
        log["iters"].append(entry)
        log["wall_s"] = round(time.time() - t_run, 1)
        log_path.write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
        write_table(out_dir, log)
    return 0


def write_table(out_dir: Path, log: dict) -> None:
    L = [f"# {log['run']}", "", f"teacher: `{log['teacher']}`", "",
         "| iter | data frames | beta | collect DNF | label RMSE student (steer, long) | label RMSE twin |"
         " parity | wall s |", "| ---: | ---: | ---: | --- | --- | --- | ---: | ---: |"]
    for it in log["iters"]:
        c = it.get("collect", {})
        L.append(f"| {it['iter']} | {it['frames']} | {it.get('beta', 1.0)} | "
                 f"{c.get('dnf', '-')}/{c.get('episodes', '-')} | {c.get('label_rmse_student')} | "
                 f"{c.get('label_rmse_twin')} | {it['parity_max_abs']:.1e} | {it['wall_s']} |")
    L += ["", *GAP_HEADER]
    for it in log["iters"]:
        L += gap_lines(f"it{it['iter']}", it["gaps"])
    (out_dir / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
