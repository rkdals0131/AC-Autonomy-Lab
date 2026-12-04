"""Privileged distillation, phase 1 (docs/10 section 16): a privileged teacher (the real-car MPC, mpc_new, given the
plant's true grip; recovery.py's 'teacher') teaches a student policy (contract ac-drive-policy v4, docs/09: the
estimator output, wheel slip ratios, measured steering, executed commands, a short ego history, the path ahead) to
drive and to recover from slides. The student only sees what the car senses.

    # BC: the teacher drives with DART noise; recovery disturbances mixed with nominal runs; domain randomization
    pixi run python apps/laplab/policy/distill.py collect --name p2_bc --episodes 40 --car v2
    # train + ONNX (policy/train.py, contract v4)
    pixi run python apps/laplab/policy/train.py --data p2_bc --name p2_it0 --out-dir data/recordings/models/p2
    # DAgger: the student drives (beta: share of 0.5 s segments the teacher drives), the teacher labels in shadow
    pixi run python apps/laplab/policy/distill.py collect --name p2_dg1 --episodes 30 --student <it0.onnx> --beta 0.5

Episodes (sample): the benchmark's synthetic KSAE courses (skidpad_std / accel_std, recovery.py), one disturbance of
recovery.py's kinds with a random size and place (or none: a nominal run), the surface grip x U(0.85, 1.1), the mass
(and yaw inertia) x U(0.95, 1.05), a sensing condition (localization noise; the wheel signals stay), the start pose.
The plant chain is TrueTap(NoisyEnv(PerturbEnv(DynEnv))): the disturbance hits the plant's state, the car senses it
through the noise, the teacher sees the true frame. The teacher is told the plant's true grip (surface x patch) every
frame (MpcDriver.mu_truth) and nothing about the mass. Labels are the teacher's commands (clean); with beta < 1 the
student drives, the teacher labels in shadow (collect.ImitationDriver, --sync exec as for every MPC teacher).
Output: bridge/recordings/datasets/<name>/ (never in git). CPU: <= 4 workers, below-normal priority.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAPLAB = HERE.parent
REPO = LAPLAB.parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
if str(LAPLAB) not in sys.path:
    sys.path.insert(0, str(LAPLAB))

import numpy as np  # noqa: E402

from policy import contract as C  # noqa: E402

DATASETS = REPO / "bridge" / "recordings" / "datasets"
CARS = {"v2": "bridge/recordings/models/ucm_2016_dyn_v2.json", "syn": ""}     # '' = the synthetic test car
SEED0 = 20000                      # distillation episodes (bench seeds are small, imitation's start at 10000)
# disturbance mix: kind -> weight (none = a nominal run)
KINDS = {"none": 0.25, "beta_ring": 0.25, "beta_straight": 0.12, "yawkick": 0.1, "patch": 0.1, "overspeed": 0.08,
         "throttle": 0.1}
CONDS = {"nominal": 0.5, "loc low": 0.3, "loc mid": 0.2}
DART = (0.02, 0.0)                  # steering AR(1) noise on the teacher's executed command (docs/11 11.1)


@dataclass
class DistSpec:
    ep: int
    car: str = "v2"
    scenario: dict = field(default_factory=dict)       # recovery.Scenario fields
    seed_inj: float = 0.0          # injection offset along the path (m)
    grip: float = 1.0              # surface grip scale (the plant; the teacher knows it)
    mass: float = 1.0              # mass and yaw inertia scale (nobody knows it)
    cond: str = "nominal"
    start: tuple = (0.0, 0.0, 0.0)
    seed: int = 0


def sample(n: int, seed: int = 0, cars=("v2",), ep0: int = 0) -> list[DistSpec]:
    """n randomized episodes (deterministic in seed)."""
    import recovery as R
    rng = np.random.default_rng([SEED0, int(seed)])
    kinds, kw = list(KINDS), np.array(list(KINDS.values()), float)
    conds, cw = list(CONDS), np.array(list(CONDS.values()), float)
    out = []
    for i in range(n):
        k = kinds[int(rng.choice(len(kinds), p=kw / kw.sum()))]
        if k == "none":
            ev = "skidpad" if rng.random() < 0.6 else "accel"
            sc = R.Scenario(f"nominal_{ev}", ev, "none")
        elif k == "beta_ring":
            b = float(rng.uniform(4.0, 16.0)) * (1 if rng.random() < 0.6 else -1)
            sc = R.Scenario("beta", "skidpad", "beta", float(rng.uniform(30.0, 230.0)), beta_deg=b)
        elif k == "beta_straight":
            b = float(rng.uniform(4.0, 16.0)) * (1 if rng.random() < 0.5 else -1)
            sc = R.Scenario("beta_s", "accel", "beta", float(rng.uniform(15.0, 60.0)), beta_deg=b)
        elif k == "yawkick":
            sc = R.Scenario("yawkick", "skidpad", "yawkick", float(rng.uniform(30.0, 230.0)),
                            dr=float(rng.uniform(0.3, 0.8)) * (1 if rng.random() < 0.75 else -1))
        elif k == "patch":
            sc = R.Scenario("patch", "skidpad", "patch", float(rng.uniform(30.0, 230.0)),
                            grip_scale=float(rng.uniform(0.55, 0.9)), patch_m=float(rng.uniform(8.0, 25.0)))
        elif k == "overspeed":
            sc = R.Scenario("overspeed", "skidpad", "overspeed", float(rng.uniform(6.0, 10.0)),
                            v_scale=float(rng.uniform(1.1, 1.3)))
        else:
            sc = R.Scenario("throttle", "skidpad", "throttle", float(rng.uniform(30.0, 230.0)),
                            hold_s=float(rng.uniform(0.1, 0.35)))
        out.append(DistSpec(
            ep=ep0 + i, car=cars[i % len(cars)], scenario=asdict(sc), seed_inj=float(rng.uniform(0.0, 10.0)),
            grip=round(float(rng.uniform(0.85, 1.1)), 4), mass=round(float(rng.uniform(0.95, 1.05)), 4),
            cond=conds[int(rng.choice(len(conds), p=cw / cw.sum()))],
            start=(float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.1, 0.1)), math.radians(float(rng.uniform(-1, 1)))),
            seed=SEED0 + 1000 * int(seed) + i))
    return out


def car_json(car: str) -> tuple[str, dict]:
    """(model path or '', the nominal model JSON dict) of a car key or a model path."""
    from dynenv import default_params as dyn_defaults, load_params
    p = CARS.get(car, car)
    if not p:
        return "", dyn_defaults()
    p = str((REPO / p).resolve()) if not Path(p).is_absolute() else p
    return p, load_params(p)


def plant_of(base: dict, grip: float, mass: float) -> dict:
    import copy
    m = copy.deepcopy(base)
    m["surface_grip"] = float(base.get("surface_grip", 1.0)) * grip
    ch = m.get("chassis", {})
    for k in ("mass", "iz"):
        if k in ch:
            ch[k] = float(ch[k]) * mass
    return m


def run_job(job: dict) -> dict:
    """One episode (pool worker). job: spec (DistSpec dict), root, prefix, student (onnx or None), beta, dart."""
    from recovery import CTRLS, PerturbEnv, SIM_TIMING, Scenario, blas_one_thread, inner_driver
    blas_one_thread()
    import bench
    import robust
    from courses import make_course
    from driver import default_params
    from dynenv import DynEnv
    from episode import EpisodeConfig, run_episode
    from envs import Interrupted
    from noise import NoisyEnv, loc_noise
    from policy.collect import ImitationDriver, TrueTap, smoothness
    from policy.dataset import DatasetRecorder, DatasetWriter
    w0 = time.time()
    sp = DistSpec(**{**job["spec"], "start": tuple(job["spec"]["start"])})
    mpath, base = car_json(sp.car)
    os.environ["LAPLAB_MPC_MODEL"] = mpath or "synthetic"
    sc = Scenario(**sp.scenario)
    env0 = DynEnv(plant_of(base, sp.grip, sp.mass))
    grip_nom = float(base.get("surface_grip", 1.0))
    params = {**CTRLS["mpc_new"][1], **SIM_TIMING, **sc.params}
    tcand = bench.Candidate(name="teacher", driver="mpc.driver:make", params=params, estimator="st",
                            transitions="clothoid" if sc.event == "skidpad" else "tangent")
    p0 = {**default_params(), **params}
    course = make_course("skidpad_std" if sc.event == "skidpad" else "accel_std", env0.vehicle, event=sc.event,
                         **bench.course_options(tcand))
    path = course.path(p0)
    est_model = base if mpath else None
    teacher, _ = bench.driver_stack(tcand, path, env0.vehicle, p0, course, est_model, external_commit=True)
    s_inj = sc.s_inj + sp.seed_inj if sc.s_inj > 0 else 0.0
    pe = PerturbEnv(env0, path, sc, s_inj)
    inner_driver(teacher).mu_truth = lambda: float(pe.env.model.grip) / grip_nom
    ss = np.random.SeedSequence([sp.seed, zlib.crc32(sp.cond.encode())])
    r_env, r_mix = (np.random.default_rng(s) for s in ss.spawn(2))
    cond = {"nominal": None, "loc low": "low", "loc mid": "mid"}[sp.cond]
    env = NoisyEnv(pe, loc_noise(cond), privileged=True, seed=r_env) if cond else pe
    tap = TrueTap(env, trace=True)
    student = None
    if job.get("student"):
        scand = bench.Candidate(name="student", driver="policy.driver:make", params={}, estimator="st",
                                model=job["student"], transitions=tcand.transitions)
        student, _ = bench.driver_stack(scand, path, env0.vehicle, p0, course, est_model, external_commit=True)
    drv = ImitationDriver(teacher, student, tap, beta=float(job.get("beta", 1.0)), hold=30, rng=r_mix, sync="exec",
                          teacher_obs="true", dart=tuple(job.get("dart", DART)))
    drv.oracle = False
    writer = DatasetWriter(job["root"], teacher=f"recovery:teacher ({sp.car})", obs_source=C.obs_source("st"),
                           prefix=f"{job['prefix']}{sp.ep:05d}", shard_frames=10 ** 9,
                           extra={"episode": asdict(sp), "student": job.get("student"), "beta": job.get("beta", 1.0)})
    rec = DatasetRecorder(writer, path, None if not hasattr(course, "corridor") else course.corridor(path),
                          event=sc.event, vehicle=env0.vehicle, model_params=est_model, estimator="st",
                          cond=f"{sp.car}/{sc.kind}/{sp.cond}", ep=sp.ep, teacher="teacher")
    try:
        res = run_episode(tap, drv, course.make_timer(path), robust.shifted(course.start_pose(path), sp.start),
                          EpisodeConfig(traj_hz=0.0), recorder=rec)
    except Interrupted as e:
        res = {"status": "interrupted", "reason": e.reason, "cost": None}
    writer.close()
    return {"ep": sp.ep, "car": sp.car, "kind": sc.kind, "event": sc.event, "cond": sp.cond, "grip": sp.grip,
            "mass": sp.mass, "status": res.get("status"), "reason": res.get("reason", ""),
            "cones": len(res.get("cones_hit", []) or []), "frames": rec.frames, **drv.stats(),
            "smooth": smoothness(tap.trace), "t_inj": pe.t_inj, "wall_s": round(time.time() - w0, 1)}


def collect(name: str, specs: list[DistSpec], student: str | None = None, beta: float = 1.0, dart=DART,
            workers: int = 4, prefix: str = "d") -> dict:
    from lowprio import below_normal, low_priority_pool
    from policy.dataset import index_dataset
    below_normal()
    root = DATASETS / name
    root.mkdir(parents=True, exist_ok=True)
    jobs = [{"spec": asdict(s), "root": str(root), "prefix": prefix, "student": student, "beta": beta,
             "dart": list(dart)} for s in specs]
    rows = []
    with low_priority_pool(max(1, min(workers, 4))) as ex, open(root / "episodes.jsonl", "a", encoding="utf-8") as f:
        futs = {ex.submit(run_job, j): j for j in jobs}
        for fu in as_completed(futs):
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001 - a crashed episode is a reported row, and fails the run
                r = {"ep": futs[fu]["spec"]["ep"], "status": "crash", "reason": f"{type(e).__name__}: {e}"}
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"ep {r['ep']:4d} {r.get('car', '')} {r.get('kind', ''):9s} {r.get('status')} cones={r.get('cones')} "
                  f"frames={r.get('frames')} teacher={r.get('teacher_frac')} wall={r.get('wall_s')}", flush=True)
    meta = index_dataset(root, teacher="recovery:teacher")
    return {"rows": rows, "frames": meta.get("frames"), "episodes": meta.get("episodes")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--name", required=True)
    c.add_argument("--episodes", type=int, default=40)
    c.add_argument("--seed", type=int, default=0, help="seed stream of the episode sampler")
    c.add_argument("--cars", default="v2,syn")
    c.add_argument("--student", default=None, help="student ONNX: DAgger (it drives where the teacher does not)")
    c.add_argument("--beta", type=float, default=1.0, help="share of 0.5 s segments the teacher drives")
    c.add_argument("--dart", default="0.02,0", help="steer,long AR(1) noise on the teacher's executed command")
    c.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    specs = sample(a.episodes, a.seed, tuple(a.cars.split(",")))
    out = collect(a.name, specs, a.student, a.beta, tuple(float(x) for x in a.dart.split(",")), a.workers,
                  prefix=f"s{a.seed}_")
    bad = [r for r in out["rows"] if r.get("status") == "crash"]
    print(json.dumps({"frames": out["frames"], "episodes": out["episodes"], "crashed": len(bad),
                      "dnf": sum(r.get("status") not in ("ok", "crash") for r in out["rows"])}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
