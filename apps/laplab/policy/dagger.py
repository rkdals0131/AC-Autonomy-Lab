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
from policy.evaluate import GAP_HEADER, VAL_SETS, evaluate, gap_lines, validate  # noqa: E402
from policy.layouts import parse_layouts, resolve_teacher, val_sets, with_fixed  # noqa: E402
from policy.train import TrainConfig, export_policy, load_many, train_full  # noqa: E402

OUT = REPO / "bridge" / "recordings" / "imitation"


def fixed_val_sets(events) -> tuple:
    """Validation sets of fixed events: the ACL KSAE and FSK skidpads keep their streams (VAL_SETS), others get
    8 episodes on streams 930+."""
    known = {e: (n, e, s, k) for n, e, s, k in VAL_SETS}
    out = []
    for i, e in enumerate(events):
        if e in known:
            out.append(known[e])
        else:
            track = e.split(":")[1] if ":" in e else e
            out.append((f"{e.split(':')[0][:4]}_{track.split('-')[0][:12]}", e, 930 + i, 8))
    return tuple(out)


def _phase(msg: str, max_workers: int) -> int:
    w, dev, h = budget(max_workers)
    lock = f", game lock PID {h.get('pid')} ({h.get('agent')})" if h else ""
    print(f"== {msg} [{w} workers, torch {dev}{lock}] {time.strftime('%H:%M:%S')}", flush=True)
    return w


def train_eval(name: str, data: list[str], cfg: TrainConfig, args, teacher: str) -> dict:
    """Train (+ checkpoints), pick the checkpoint on the VALIDATION set (evaluate.validate), optionally run the
    bench acceptance sets on the chosen one. The chosen model is <name>.onnx (the next iteration's student)."""
    import shutil
    from dataclasses import replace
    _phase(f"train {name} on {data}", args.workers)
    ds = load_many(data)
    if args.frames0 is None:
        args.frames0 = len(ds)
    # aggregated data: about as many gradient steps as the BC run (at least 10 epochs), not epochs x growing data
    ep = max(10, int(round(cfg.epochs * min(1.0, 1.5 * args.frames0 / len(ds)))))
    fr = [float(f) for f in args.ckpt_fracs.split(",") if f.strip()] if args.ckpt_fracs else []
    ck_epochs = tuple(sorted({max(1, int(round(ep * f))) for f in fr if f < 1.0}))
    net, mean, std, rep, ckpts = train_full(ds, replace(cfg, epochs=ep, checkpoints=ck_epochs))
    cands = {ep: net, **ckpts}
    paths, pars, vals = {}, {}, {}
    for e in sorted(cands):
        nm = name if e == ep else f"{name}_e{e}"
        paths[e], pars[e] = export_policy(cands[e], mean, std, nm, ds, rep, verbose=False)
    chosen = ep
    if args.val:
        w = _phase(f"validate {name} ({len(cands)} checkpoint(s): epochs {sorted(cands)})", args.workers)
        for e in sorted(cands):
            vals[e] = validate(str(paths[e]), teacher, w, act_profile=args.val_act_profile, sets=args.val_sets,
                               models=tuple(args.models.split(",")),
                               grip=tuple(float(x) for x in args.grip.split(",")))
            print(f"  epoch {e}: val {vals[e]['all']}", flush=True)
        chosen = min(vals, key=lambda e: (vals[e]["all"]["dnf"], vals[e]["all"]["score"]))
        if chosen != ep:                      # the chosen checkpoint becomes <name>.onnx
            shutil.copyfile(paths[chosen], paths[ep].with_name(f"{name}.onnx"))
    path = paths[ep].with_name(f"{name}.onnx")
    rep.update({"onnx": str(path), "parity": pars[chosen], "datasets": data, "chosen_epoch": chosen})
    path.with_suffix(".train.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    out = {"name": name, "onnx": str(path), "frames": len(ds), "epochs": ep, "chosen_epoch": chosen,
           "train": {k: rep[k] for k in ("frames_train", "frames_val", "train_s", "device", "final")},
           "parity_max_abs": pars[chosen]["max_abs"], "parity_ok": pars[chosen]["ok"],
           "val": {str(e): {k: v[k] for k in ["all"] + v["sets"] + [x for x in v if x.endswith("_gen_gap")]}
                   for e, v in vals.items()},
           "val_chosen": vals[chosen]["all"] if vals else None, "gaps": {}}
    if args.accept:
        w = _phase(f"evaluate {name} (acceptance sets)", args.workers)
        ev = evaluate(str(path), teacher, tuple(args.event or [DEFAULT_EVENT]), tuple(args.models.split(",")),
                      tuple(args.sets.split(",")), args.seeds, w)
        print("\n".join(GAP_HEADER + gap_lines(name, ev["gaps"])), flush=True)
        out.update({"gaps": ev["gaps"], "eval_wall_s": ev["wall_s"],
                    "eval_rows": [{k: r.get(k) for k in ("env", "condition", "seed", "status", "cost", "cones",
                                                         "reason", "laps", "v_max")} for r in ev["rows"]]})
    return out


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
    ap.add_argument("--hist-noise", type=float, default=-1.0, help="action-history noise in training; < 0 (default): "
                    "layouts.MPC_HIST_NOISE for an MPC teacher, else 0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recency", type=float, default=1.0, help="weight of the k-th newest dataset: r^k")
    ap.add_argument("--ensemble", type=int, default=1, help="nets averaged in each exported policy")
    ap.add_argument("--ckpt-fracs", default="", help="also keep checkpoints at these fractions of the epochs "
                    "(e.g. 0.5,0.75) and pick on the validation set")
    ap.add_argument("--act-mode", choices=["abs", "rate"], default="abs",
                    help="rate: the student outputs a steering rate (policy/features.py, experimental)")
    ap.add_argument("--steer-rate", type=float, default=0.0,
                    help="steering slew limit of the student (normalized steer per s; train = deploy)")
    ap.add_argument("--steer-profile", default="", help="take --steer-rate from this vehicle profile "
                    "(policy.driver.profile_steer_rate; contract v2 act_steer_rate)")
    ap.add_argument("--act-profile", default="", help="vehicle profile: actuator DR in the plant while collecting "
                    "(collect.py --act-profile) and validating (all sets; with --layouts: only the extra *_act sets)")
    ap.add_argument("--act-frac", type=float, default=1.0, help="share of the collected episodes with the actuator "
                    "DR (by episode seed)")
    ap.add_argument("--grip", default="0.92,1.08", help="front tyre friction factor range of the collection")
    ap.add_argument("--layouts", default="", help="a layout distribution (with --event: added to it), e.g. skid=40,endu=40 "
                    "(policy/layouts.py; validation on train and held-out layouts). --teacher trim|mpc picks the "
                    "per-event-kind teacher set")
    ap.add_argument("--no-val", dest="val", action="store_false", help="skip the validation set")
    ap.add_argument("--accept", action="store_true", help="also run the bench acceptance sets every iteration")
    ap.add_argument("--start-iter", type=int, default=0, help="resume: iterations below this are read from "
                    "dagger.json (their datasets and models must exist)")
    args = ap.parse_args(argv)
    args.frames0 = None
    if args.steer_profile and not args.steer_rate:
        from policy.driver import profile_steer_rate
        args.steer_rate = profile_steer_rate(args.steer_profile)
    from lowprio import below_normal
    below_normal()
    if args.hist_noise < 0:
        from policy.layouts import MPC_HIST_NOISE, is_mpc_teacher
        args.hist_noise = MPC_HIST_NOISE if is_mpc_teacher(args.teacher) else 0.0
    cfg = TrainConfig(hidden=tuple(int(h) for h in args.hidden.split(",")), epochs=args.epochs,
                      steer_w=args.steer_w, hist_noise=args.hist_noise, seed=args.seed, recency=args.recency,
                      ensemble=args.ensemble, act_mode=args.act_mode, steer_rate=args.steer_rate)
    betas = [float(b) for b in args.betas.split(",")]
    out_dir = OUT / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "dagger.json"
    args.teacher = resolve_teacher(args.teacher)
    args.events = tuple(parse_layouts(args.layouts) if args.layouts else (args.event or [DEFAULT_EVENT]))
    args.val_sets = val_sets(args.layouts) if args.layouts else VAL_SETS
    args.val_act_profile = args.act_profile
    if args.layouts:
        # fixed events (--event) join the layout distribution and get validation sets of their own; with an
        # actuator profile, the held-out layouts are validated once more with it (*_heldout_act; the other sets
        # without: the actuator's cost is <fam>_heldout_act_gap)
        fixed = list(args.event)
        if fixed:
            args.events = tuple(with_fixed(args.events, fixed))
            args.val_sets = tuple(args.val_sets) + fixed_val_sets(fixed)
        if args.act_profile:
            args.val_sets = tuple(args.val_sets) + tuple(
                (s[0] + "_act", s[1], s[2] + 20, 8, args.act_profile) for s in val_sets(args.layouts)
                if s[0].endswith("_heldout"))
            args.val_act_profile = ""
    log = {"run": args.run, "teacher": args.teacher, "args": {k: v for k, v in vars(args).items() if k != "events"},
           "iters": []}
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
                                 events=args.events, grip=tuple(float(x) for x in args.grip.split(",")))
            col = collect(dname, specs, teacher=args.teacher, student=student_spec(prev, args.teacher, args.est),
                          est=args.est, beta=beta, hold=args.hold, sync=args.sync, twin=args.twin, workers=w,
                          overwrite=True, verbose=False, act_profile=args.act_profile, act_frac=args.act_frac)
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
    L += ["", "| iter | epochs (chosen) | val score | val gap | val DNF | val cones | gap per set | generalization gap |",
          "| ---: | --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for it in log["iters"]:
        v = it.get("val", {}).get(str(it.get("chosen_epoch")), {})
        a = v.get("all") or {}
        if a:
            per = ", ".join(f"{k} {v[k]['gap']:+.3f}" for k in v if k != "all" and isinstance(v[k], dict) and v[k])
            gen = ", ".join(f"{k[:-8]} {v[k]:+.3f}" for k in v if k.endswith("_gen_gap"))
            L.append(f"| {it['iter']} | {it.get('epochs')} ({it.get('chosen_epoch')}) | {a['score']:.3f} | "
                     f"{a['gap']:+.3f} | {a['dnf']} | {a['cones']} | {per} | {gen or '-'} |")
    if any(it.get("gaps") for it in log["iters"]):
        L += ["", *GAP_HEADER]
        for it in log["iters"]:
            L += gap_lines(f"it{it['iter']}", it.get("gaps") or {})
    (out_dir / "table.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
