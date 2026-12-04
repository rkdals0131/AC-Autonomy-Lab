"""Compute budget of the autonomy stack: every node's per-cycle cost at its deployment rate, one process per node
(docs/18_sensor_compute_requirements.md §4). Runs without the game and without ROS (the nodes' logic in-process),
so the same command measures a candidate computer (x86 mini-PC, Jetson-class ARM) as this PC.

  pixi run python apps/laplab/compute_prof.py all --out <dir> [--cam-model <cone_cam.onnx>] [--policy <x.onnx>]
      [--mpc-params <skid_mpc.json>] [--model <dynenv.json>] [--only perc_lidar64,...]
  pixi run python apps/laplab/compute_prof.py one <name> --out <dir> ...        # one node (what `all` spawns)

Nodes (rate = the deployment rate the budget is computed at):
  perc_lidar64 / perc_lidar128   LiDAR cone detector (perception_lidar, odometry deskew) on 360-degree sweeps of a
                                 64 / 128-beam class sensor cast by sensor_req (skidpad at 13 m/s), 10 Hz
  perc_cam_cpu / perc_cam_gpu    camera cone detector (perception_cam ONNX, 1280x720 -> 640x384) on rendered frames,
                                 CPU / CUDA execution provider, 10 Hz
  course                         map + course fit (perception_course.CourseServer: ghost mapper, static fit,
                                 refit 1 Hz) fed by the `lidar` table detector along the skidpad route, 10 Hz scans
  estimator                      StateEstimator (`st`) update + commit, 60 Hz, inside a DynEnv skidpad run
  mpc                            MpcDriver.act (acados RTI, internal estimator), 60 Hz, DynEnv skidpad
  policy_gate                    gated policy (policy.gate: ONNX student + trim reference + 0.5 s prediction), 60 Hz
Per node: wall time per cycle p50 / p99 / max (one cycle back to back, the cost a dedicated core sees), the
process CPU time over the run per cycle (all threads: BLAS / ONNX runtime threads count), resident memory (after the
run and the peak) and the thread count. The relay and recording are not included.

Data: the camera model, the policy and the MPC parameters are local files (data/, not in git); a node whose file
is missing is skipped. Timings are machine-dependent; report them with the machine (`machine` in the output).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

RATES = {"perc_lidar64": 10.0, "perc_lidar128": 10.0, "perc_cam_cpu": 10.0, "perc_cam_gpu": 10.0, "course": 10.0,
         "estimator": 60.0, "mpc": 60.0, "policy_gate": 60.0}
NODES = list(RATES)


def machine() -> dict:
    import psutil
    return {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
            "logical_cpus": psutil.cpu_count(), "physical_cpus": psutil.cpu_count(logical=False),
            "cpu_freq_mhz": getattr(psutil.cpu_freq(), "max", None)}


class Meter:
    """Per-cycle wall times + whole-run process CPU, memory, threads."""

    def __init__(self):
        import psutil
        self.p = psutil.Process()
        self.wall: list[float] = []
        self.extra: dict[str, list[float]] = {}
        self.cpu0 = None

    def start(self):
        import psutil
        psutil.cpu_percent(interval=None)          # the whole machine's load over the run (shared PC)
        self.cpu0 = time.process_time()
        self.t0 = time.perf_counter()

    def add(self, dt: float, **kw):
        self.wall.append(dt)
        for k, v in kw.items():
            self.extra.setdefault(k, []).append(v)

    def result(self, name: str, rate: float, skip: int = 0) -> dict:
        import psutil
        cpu = time.process_time() - self.cpu0
        span = time.perf_counter() - self.t0
        w = 1e3 * np.asarray(self.wall[skip:] or self.wall, float)
        mi = self.p.memory_info()
        out = {"node": name, "rate_hz": rate, "cycles": len(self.wall),
               "wall_ms_p50": round(float(np.percentile(w, 50)), 3), "wall_ms_p99": round(float(np.percentile(w, 99)), 3),
               "wall_ms_max": round(float(w.max()), 3), "wall_ms_mean": round(float(w.mean()), 3),
               "cpu_ms_per_cycle": round(1e3 * cpu / max(1, len(self.wall)), 3),
               "cpu_share_of_run": round(cpu / max(span, 1e-9), 3),
               "rss_mb": round(mi.rss / 2 ** 20, 1),
               "peak_mb": round(getattr(mi, "peak_wset", mi.rss) / 2 ** 20, 1),
               "threads": self.p.num_threads(), "machine_load_pct": psutil.cpu_percent(interval=None),
               "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS") or "default"}
        out["core_share_p50"] = round(out["wall_ms_p50"] * rate / 1e3, 4)
        out["core_share_p99"] = round(out["wall_ms_p99"] * rate / 1e3, 4)
        out["deadline_ms"] = round(1e3 / rate, 2)
        for k, v in self.extra.items():
            a = np.asarray(v, float)
            out[f"{k}_p50"] = round(float(np.percentile(a, 50)), 3)
            out[f"{k}_p99"] = round(float(np.percentile(a, 99)), 3)
        return out


# ----------------------------------------------------------------------------------------------- nodes
def node_perc_lidar(beams: str, cycles: int = 300) -> dict:
    import perception_lidar as L
    import perception_sim as S
    import sensor_req as R
    el, azr, sig, rmax, hfov = S.LIDAR_MODELS["os1_64" if beams == "64" else "os1_128"]
    cfg = R.LidarCfg(f"os{beams}", list(el), azr, max_range_m=rmax, range_sigma_m=sig)
    rng = np.random.default_rng(0)
    scans = []
    for cones, pose, tw in R.scene_frames("skid", rng, 12, 13.0, 13.0 / 9.125):
        scans.append((R.cast_lidar(cfg, cones, pose, tw, rng), R.sensor_twist(cfg, tw)))
    det = L.LidarConeDetector(cfg.detector_cfg(), cfg.mount, 0)
    m = Meter()
    m.start()
    for k in range(cycles):
        pts, tw = scans[k % len(scans)]
        t = time.perf_counter()
        out = det.detect(pts, twist=tw)
        m.add(time.perf_counter() - t, points=len(pts), cones=len(out))
    return m.result(f"perc_lidar{beams}", 10.0, skip=5)


def _front_frames(n: int = 8):
    import perception_sim as S
    cam = S.CameraModel(1280, 720, 70.0, S.Mount((0.45, 0.0, 1.05), (0.0, 6.0, 0.0)), far_m=80.0)
    rng = np.random.default_rng(0)
    cones = S.skidpad_scene()
    frames = []
    for k in range(n):
        _, rgb, _ = S.render_scene(cam, cones, (-15.0 + 2.0 * k, float(rng.normal(0, 0.2)), 0.0))
        frames.append(rgb)
    return frames


def node_perc_cam(model: str, gpu: bool, cycles: int = 200) -> dict:
    import perception_cam as K
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
    det = K.CamDetector(model, providers=prov)
    used = det.sess.get_providers()[0]
    if gpu and used != "CUDAExecutionProvider":
        return {"node": "perc_cam_gpu", "skipped": f"no CUDA provider ({used})"}
    frames = _front_frames()
    m = Meter()
    for k in range(5):
        det(frames[k % len(frames)])
    m.start()
    for k in range(cycles):
        rgb = frames[k % len(frames)]
        t = time.perf_counter()
        x = K.preprocess(rgb)
        t1 = time.perf_counter()
        heat, wh, off = det.sess.run(None, {"image": x[None]})
        t2 = time.perf_counter()
        K.decode(heat[0], wh[0], off[0], det.thr)
        t3 = time.perf_counter()
        m.add(t3 - t, pre_ms=1e3 * (t1 - t), run_ms=1e3 * (t2 - t1), decode_ms=1e3 * (t3 - t2))
    r = m.result("perc_cam_gpu" if gpu else "perc_cam_cpu", 10.0)
    r["provider"] = used
    return r


def node_course(scans: int = 400) -> dict:
    import perception as P
    from courses import make_course
    from driver import VehicleInfo, default_params
    from perception_course import CourseServer
    veh = VehicleInfo()
    gt = make_course("skidpad_std", veh, event="skidpad", scoring="ksae")
    path = gt.path(default_params())
    cones, labels = P.gt_cones(gt)
    det = P.ConeDetector(P.perc_noise("lidar"), cones, labels, np.random.default_rng(0))
    start = gt.start_pose(path)
    poses = P.static_poses(start, 2.5, 10.0) + [(2.5 + t, x, y, h) for t, x, y, h in P.route_poses(path, 13.0, 10.0)]
    poses = [(t - poses[0][0], x, y, h) for t, x, y, h in poses]
    srv = CourseServer(gt, veh, sensor_x_m=P.perc_noise("lidar").sensor_x_m)
    srv.reset("prof", 0.0)
    m = Meter()
    m.start()
    refit = []
    for k in range(min(scans, len(poses))):
        t, x, y, h = poses[k]
        xy, labs = det.detect(x, y, h)
        t0 = time.perf_counter()
        srv.pose(t, x, y, h)
        srv.cones(t, xy, labs)
        before = srv.stats["refits"] + srv.stats["published"] + srv.stats["failures"]
        srv.step()
        dt = time.perf_counter() - t0
        did = srv.stats["refits"] + srv.stats["published"] + srv.stats["failures"] > before
        m.add(dt)
        if did:
            refit.append(1e3 * dt)
    r = m.result("course", 10.0)
    r["fit_cycles"] = len(refit)
    if refit:
        r["fit_ms_p50"], r["fit_ms_max"] = round(float(np.median(refit)), 3), round(float(max(refit)), 3)
    r["stats"] = srv.stats
    return r


class Timed:
    """Driver proxy that times act()."""

    def __init__(self, inner):
        object.__setattr__(self, "inner", inner)
        object.__setattr__(self, "wall", [])

    def act(self, o):
        t = time.perf_counter()
        c = self.inner.act(o)
        self.wall.append(time.perf_counter() - t)
        return c

    def __getattr__(self, n):
        return getattr(object.__getattribute__(self, "inner"), n)

    def __setattr__(self, n, v):
        setattr(self.inner, n, v)


def _episode(cand_spec: str, model: str, episodes: int = 2, setup=None):
    import bench as B
    from courses import make_course
    from driver import default_params
    from dynenv import DynEnv
    from episode import EpisodeConfig, run_episode
    cand = B.Candidate.from_spec(cand_spec)
    mj = json.loads(Path(model).read_text(encoding="utf-8"))
    env = DynEnv(mj)
    veh = env.vehicle
    params = {**default_params(), **cand.params}
    gt = make_course("skidpad_std", veh, event="skidpad", scoring="ksae", **B.course_options(cand))
    path = gt.path(params)
    drv, _ = B.driver_stack(cand, path, veh, params, gt, mj)
    if setup is not None:
        setup(drv)
    td = Timed(drv)
    res = []
    for _ in range(episodes):
        res.append(run_episode(env, td, gt.make_timer(path), gt.start_pose(path), EpisodeConfig(traj_hz=0.0)))
    return drv, td, res


def node_estimator(model: str) -> dict:
    m = Meter()
    holder = {}

    def setup(drv):
        est = drv.est
        up, cm = est.update, est.commit

        def update(o):
            t = time.perf_counter()
            r = up(o)
            holder["t"] = time.perf_counter() - t
            return r

        def commit(c):
            t = time.perf_counter()
            r = cm(c)
            m.add(holder.pop("t", 0.0) + time.perf_counter() - t)
            return r
        est.update, est.commit = update, commit
    m.start()
    _episode("name=trim_st,driver=trim,transitions=clothoid,est=st", model, 2, setup)
    r = m.result("estimator", 60.0, skip=10)
    r["note"] = "update + commit only; process CPU includes the DynEnv plant and the trim driver"
    return r


def node_mpc(model: str, params: str) -> dict:
    p = json.loads(Path(params).read_text(encoding="utf-8")).get("params", {})
    p = {k: v for k, v in p.items() if not k.startswith("mpc_grip_store") and k != "mpc_grip_session"}
    tmp = Path(os.environ.get("TEMP", "/tmp")) / "compute_prof_mpc_params.json"
    tmp.write_text(json.dumps({"params": p}), encoding="utf-8")
    m = Meter()
    m.start()
    drv, td, res = _episode(f"name=mpc,driver=mpc.driver:make,params={tmp},transitions=clothoid", model, 2)
    for w in td.wall:
        m.add(w)
    r = m.result("mpc", 60.0, skip=30)
    s = drv.summary() if hasattr(drv, "summary") else {}
    r.update({k: s.get(k) for k in ("solve_ms_p50", "solve_ms_p99", "solve_ms_max", "fallback_share", "qp_iter_p99")})
    r["cost"] = [x.get("cost") for x in res]
    return r


def node_policy_gate(model: str, policy: str, params: str) -> dict:
    m = Meter()
    m.start()
    drv, td, res = _episode(f"name=gated,driver=policy.gate:make,est=st,model={policy},params={params},"
                            "transitions=clothoid", model, 2)
    for w in td.wall:
        m.add(w)
    r = m.result("policy_gate", 60.0, skip=30)
    r["cost"] = [x.get("cost") for x in res]
    r["note"] = "policy ONNX + trim reference + gate prediction + estimator (the whole act)"
    return r


def run_one(name: str, a) -> dict:
    if name in ("perc_lidar64", "perc_lidar128"):
        return node_perc_lidar("128" if name.endswith("128") else "64")
    if name in ("perc_cam_cpu", "perc_cam_gpu"):
        if not a.cam_model or not Path(a.cam_model).exists():
            return {"node": name, "skipped": "no --cam-model"}
        return node_perc_cam(a.cam_model, name.endswith("gpu"))
    if name == "course":
        return node_course()
    if name == "estimator":
        return node_estimator(a.model)
    if name == "mpc":
        if not a.mpc_params or not Path(a.mpc_params).exists():
            return {"node": name, "skipped": "no --mpc-params"}
        return node_mpc(a.mpc_model or a.model, a.mpc_params)
    if name == "policy_gate":
        if not a.policy or not Path(a.policy).exists():
            return {"node": name, "skipped": "no --policy"}
        return node_policy_gate(a.mpc_model or a.model, a.policy, a.gate_params or a.mpc_params)
    raise ValueError(name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["all", "one"])
    ap.add_argument("name", nargs="?", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--model", default=str(REPO / "docs" / "profiles" / "fs_spec_example.json"),
                    help="DynEnv model JSON for estimator / mpc / policy runs (a spec is built on the fly)")
    ap.add_argument("--mpc-model", default="", help="DynEnv model for the MPC and policy runs (default --model)")
    ap.add_argument("--cam-model", default="")
    ap.add_argument("--policy", default="")
    ap.add_argument("--mpc-params", default="")
    ap.add_argument("--gate-params", default="")
    ap.add_argument("--threads", type=int, default=0, help="BLAS / OpenMP threads of the node processes (0: library default)")
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.model.endswith(".json") and "laplab-vehicle-spec" in Path(a.model).read_text(encoding="utf-8")[:200]:
        import vehicle_spec as VS
        built = VS.build_all(json.loads(Path(a.model).read_text(encoding="utf-8")), out / "spec_model")
        a.model = str(built["model"])
    if a.cmd == "one":
        r = run_one(a.name, a)
        r["machine"] = machine()
        (out / f"{a.name}.json").write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        print(json.dumps(r, default=float), flush=True)
        return 0
    names = [n for n in (a.only.split(",") if a.only else NODES) if n]
    rows = []
    for rep in range(a.repeat):
        for n in names:
            cmd = [sys.executable, str(Path(__file__).resolve()), "one", n, "--out", str(out / f"rep{rep}"),
                   "--model", a.model]
            for k in ("mpc_model", "cam_model", "policy", "mpc_params", "gate_params"):
                if getattr(a, k):
                    cmd += [f"--{k.replace('_', '-')}", getattr(a, k)]
            if a.threads:
                cmd += ["--threads", str(a.threads)]
            t = time.time()
            env = dict(os.environ)
            if a.threads:              # BLAS / OpenMP pools are sized at import: set them for the child process
                for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    env[k] = str(a.threads)
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=env)
            f = out / f"rep{rep}" / f"{n}.json"
            r = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"node": n, "error": p.stderr[-2000:]}
            r["rep"] = rep
            rows.append(r)
            print(f"{n:15s} {time.time() - t:6.1f}s " + json.dumps({k: r.get(k) for k in (
                "wall_ms_p50", "wall_ms_p99", "cpu_ms_per_cycle", "rss_mb", "threads", "skipped", "error")}), flush=True)
    (out / "compute.json").write_text(json.dumps({"machine": machine(), "rows": rows}, indent=1, default=float),
                                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
