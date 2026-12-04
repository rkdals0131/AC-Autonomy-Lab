"""Recovery benchmark: how a controller gets a sliding car back (understeer, oversteer, wheelspin) in DynEnv.

    pixi run python apps/laplab/recovery.py run --ctrl mpc_old,mpc_new,trim --seeds 3 --workers 4 --out r1_rec
    pixi run python apps/laplab/recovery.py report bridge/recordings/bench/r1_rec/results.json
    # the game (relay running, Practice on a track with the KSAE layouts; takes the game lock):
    pixi run python apps/laplab/recovery.py game --scenarios ring_beta-10,ring_beta+15,straight_beta10 \
        --ctrl mpc_old,mpc_new --seeds 1 --out g2_game --agent g2

A scenario drives one event (synthetic KSAE geometry: courses 'skidpad_std' / 'accel_std') with the candidate's full
stack (estimated state, est=st) and disturbs the PLANT once at a point of the path (the GT state; the controller
only sees it through its estimator):
- beta:      the velocity vector rotated from the heading by beta (speed kept) - an initial sideslip, as the game
             relay's TELEPORT with a rotated velocity does; sign + = tail out of the turn (oversteer attitude),
             - = nose out of the turn (understeer attitude); on a straight + is to the left;
- yawkick:   the yaw rate raised by dr in the turn's direction (tail out);
- patch:     the surface grip x grip_scale over a stretch of path (a low-friction patch mid-corner);
- overspeed: the speed x v_scale just before the skidpad ring (entry above the limit speed);
- throttle:  the plant's throttle held at 1 for a while in the ring (power-on; the car's drivetrain decides
             whether that is oversteer: the axle torque split is reported);
- launch:    a standing Accel start without traction control on a low-grip surface (wheelspin), no injection.
Seeds move the injection point along the path (0-10 m). `run` drives the MPC with simulated solve timing
(mpc_sim_timing; --realtime: the wall clock): a run is a function of the scenario and the seed, not of the
machine's load or of the runs a pool worker did before (docs/10 section 15.10).

The game (`game`, docs/10 section 15): only the beta scenarios. The car drives the event on the game's track with the
candidate's full stack (drive.py's live loop) and, at the injection point, the relay's SET_VELOCITY sim command sets
its body velocity to the current one rotated by beta (speed kept; position, yaw rate and wheel speeds stay, the drive
override stays armed) - the same disturbance as here, applied by the game ~1-3 frames after the request. The trace
is the game's GT (/ac/ground_truth/ego/odom: the velocity at the point the game reports, the CG), the metrics the same.

Metrics (GT, from the injection on; thresholds are physics or rule values, not tuned):
- t_rec: first time from which, for HOLD_S, |beta - beta_ref| < BETA_OK_DEG and |r - vx kappa| < R_BAND_G g / vx
  (10 % of the yaw rate a 1 g turn needs at that speed); beta_ref: the mean sideslip over the second before the
  injection (steady cornering has a small sideslip of its own), 0 on a straight; None = not recovered;
- beta_max: max |beta - beta_ref| (deg); dev_max: max |lateral offset| from the path (m);
- spin: |beta| > SPIN_BETA_DEG or |heading - path heading| > SPIN_HEAD_DEG at any time;
- cones, DNF (the course timer, rules), the run's scored time;
- who drove from the injection on (MPC frame modes): mpc / tail / trim share, why of the fallbacks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

G = 9.81
BETA_OK_DEG = 2.0          # recovered sideslip band (deg)
R_BAND_G = 0.1             # yaw-rate band: this share of the yaw rate of a 1 g turn at the current speed
HOLD_S = 0.5               # the bands must hold this long
SPIN_BETA_DEG = 30.0
SPIN_HEAD_DEG = 90.0
WINDOW_S = 5.0             # metrics window after the injection
OUT_DIR = REPO / "bridge" / "recordings" / "bench"

# skidpad_std path (clothoid transitions): ring entry ~13.4 m, right circle 2 laps to ~128.8 m, then left.
# Injections in the second right lap (R2, scored) and before the ring (overspeed).
S_RING = 95.0
S_ENTRY = 8.0
S_STRAIGHT = 40.0


@dataclass
class Scenario:
    name: str
    event: str                     # skidpad | accel
    kind: str                      # none | beta | yawkick | patch | overspeed | throttle | launch
    s_inj: float = 0.0
    beta_deg: float = 0.0
    dr: float = 0.0
    grip_scale: float = 1.0
    patch_m: float = 15.0
    v_scale: float = 1.0
    hold_s: float = 0.0
    plant_grip: float = 1.0        # whole-run surface grip (launch)
    params: dict = field(default_factory=dict)   # candidate param overrides (launch: TC off)


def scenarios() -> dict[str, Scenario]:
    out = [Scenario("skid_nominal", "skidpad", "none"), Scenario("accel_nominal", "accel", "none")]
    for b in (5.0, 10.0, 15.0):
        out.append(Scenario(f"straight_beta{b:g}", "accel", "beta", S_STRAIGHT, beta_deg=b))
        out.append(Scenario(f"ring_beta+{b:g}", "skidpad", "beta", S_RING, beta_deg=b))
    out.append(Scenario("ring_beta-5", "skidpad", "beta", S_RING, beta_deg=-5.0))
    out.append(Scenario("ring_beta-10", "skidpad", "beta", S_RING, beta_deg=-10.0))
    out.append(Scenario("ring_yawkick", "skidpad", "yawkick", S_RING, dr=0.6))
    out.append(Scenario("ring_patch60", "skidpad", "patch", S_RING, grip_scale=0.6, patch_m=15.0))
    out.append(Scenario("ring_patch80", "skidpad", "patch", S_RING, grip_scale=0.8, patch_m=15.0))
    out.append(Scenario("skid_overspeed", "skidpad", "overspeed", S_ENTRY, v_scale=1.25))
    out.append(Scenario("ring_throttle", "skidpad", "throttle", S_RING, hold_s=0.25))
    out.append(Scenario("accel_launch_spin", "accel", "launch", plant_grip=0.7, params={"mpc_tc_slip": 0.0}))
    return {s.name: s for s in out}


# controllers: the real-car MPC configuration before R3 (spec_stack.mpc_params without mpc_recover / mpc_abs) without
# the grip store (no file written); mpc_new is the real-car configuration since R3, mpc_abs the front-lock limit alone.
# The benchmark's MPC runs with simulated solve timing (mpc_sim_timing, docs/10 section 15.9): a run's result is a
# function of the scenario and the seed, not of the machine's load (with the wall clock, the same seed gave 0-2
# spins of 3 in ring_throttle); run --realtime for the wall-clock budget and watchdog of the game and the car
REAL = {"mpc_grip_bayes": 1.0, "mpc_grip_store": 0.0, "mpc_grip_k": 1.5, "mpc_grip_vref_max": 1.6,
        "mpc_a_lat": 0.0, "mpc_tc_slip": 0.3}
SIM_TIMING = {"mpc_sim_timing": 1.0}
CTRLS = {"mpc_old": ("mpc.driver:make", {**REAL, "mpc_recover": 0.0}),
         "mpc_new": ("mpc.driver:make", {**REAL, "mpc_recover": 1.0, "mpc_abs": 1.0}),
         "mpc_abs": ("mpc.driver:make", {**REAL, "mpc_recover": 0.0, "mpc_abs": 1.0}),
         "trim": ("trim", dict(REAL)),
         # privileged teachers (policy distillation, docs/10 section 16; DynEnv only): mpc_new with the plant's true
         # grip instead of the grip posterior. teacher: through the estimator like mpc_new (its input here is the
         # plant's exact state: true vy, yaw rate, slip ratios; it only predicts over the actuator dead time);
         # teacher_gt: the raw GT observation, no estimator
         "teacher": ("mpc.driver:make", {**REAL, "mpc_recover": 1.0, "mpc_abs": 1.0}),
         "teacher_gt": ("mpc.driver:make", {**REAL, "mpc_recover": 1.0, "mpc_abs": 1.0})}
PRIVILEGED = {"teacher": "st", "teacher_gt": None}
# the distilled student (policy/distill.py; job cand_model=<onnx>, est st): under the safety gate with the real-car MPC
# (mpc_new) as its reference, or alone (student_raw, diagnosis only)
CTRLS["student"] = ("policy.gate:make", dict(CTRLS["mpc_new"][1]))
CTRLS["student_raw"] = ("policy.driver:make", {})


# ----------------------------------------------------------------------------------------------- plant wrapper
class PerturbEnv:
    """DynEnv wrapper: applies the scenario's disturbance to the plant state and logs the GT trace per frame."""

    def __init__(self, env, path, sc: Scenario, s_inj: float):
        self.env, self.path, self.sc, self.s_inj = env, path, sc, s_inj
        self.vehicle = env.vehicle
        self.grip0 = float(env.model.grip)

    def __getattr__(self, k):
        return getattr(self.env, k)

    def reset(self, x, y, yaw):
        self.hint, self.t_inj, self.trace, self.throttle_until = None, None, [], -1.0
        self.patch = None
        self.env.model.grip = self.grip0 * self.sc.plant_grip
        return self._log(self.env.reset(x, y, yaw))

    def _proj(self):
        m, s = self.env.model, self.env.s
        pr = self.path.project(float(s.X[0]), float(s.Y[0]), self.hint)
        self.hint = pr.index
        return pr

    def step(self, cmd):
        sc, s, m = self.sc, self.env.s, self.env.model
        if self.t_inj is not None and self.env.t < self.throttle_until:
            cmd = replace(cmd, throttle=1.0, brake=0.0)
        o = self.env.step(cmd)
        pr = self.trace[-1]["proj"] if self.trace else None
        if self.t_inj is None and sc.kind not in ("none", "launch") and pr is not None and pr.s >= self.s_inj \
                and float(s.vx[0]) > 3.0:
            self._inject(pr)
            o = self.env._obs()
        if self.patch is not None:
            inside = self.patch[0] <= pr.s <= self.patch[1] if pr is not None else False
            m.grip = self.grip0 * (sc.grip_scale if inside else 1.0)
        return self._log(o)

    def _inject(self, pr) -> None:
        sc, s, m = self.sc, self.env.s, self.env.model
        self.t_inj = self.env.t
        turn = math.copysign(1.0, float(self.path.interp(self.path.curvature, pr.s)) or 1.0)
        if sc.kind == "beta":
            # velocity vector rotated by -beta*turn from the heading: tail out of the turn for beta > 0
            v = math.hypot(float(s.vx[0]), float(s.vy[0]))
            b0 = math.atan2(float(s.vy[0]), float(s.vx[0]))
            b = b0 - turn * math.radians(sc.beta_deg)
            s.vx[:], s.vy[:] = v * math.cos(b), v * math.sin(b)
        elif sc.kind == "yawkick":
            s.r[:] = s.r + turn * sc.dr
        elif sc.kind == "patch":
            self.patch = (pr.s, pr.s + sc.patch_m)
            m.grip = self.grip0 * sc.grip_scale
        elif sc.kind == "overspeed":
            s.vx[:], s.vy[:], s.r[:] = s.vx * sc.v_scale, s.vy * sc.v_scale, s.r * sc.v_scale
        elif sc.kind == "throttle":
            self.throttle_until = self.env.t + sc.hold_s
        m.settle_omega(s)          # wheels roll with the new body velocity (as after a teleport)

    def _log(self, o):
        s = self.env.s
        pr = self._proj()
        k = float(self.path.interp(self.path.curvature, pr.s))
        vx, vy, r = float(s.vx[0]), float(s.vy[0]), float(s.r[0])
        self.trace.append({"t": self.env.t, "proj": pr, "vx": vx, "beta": math.atan2(vy, max(abs(vx), 0.1)),
                           "r": r, "r_ref": vx * k, "kappa": k, "n": pr.d,
                           "head": math.atan2(math.sin(float(s.psi[0]) - pr.heading),
                                              math.cos(float(s.psi[0]) - pr.heading)),
                           "sr": float(np.max(np.abs(s.kappa[0])))})
        return o


class GameInject:
    """Game env wrapper (AcRosEnv, through drive.StaleGuard): the beta disturbance as a SET_VELOCITY kick at the
    injection point, and the GT trace per frame in PerturbEnv's format (metrics())."""

    def __init__(self, env, path, sc: Scenario, s_inj: float):
        if sc.kind != "beta":
            raise ValueError(f"{sc.name}: the game runs the beta scenarios only (a velocity kick)")
        self.env, self.path, self.sc, self.s_inj = env, path, sc, s_inj
        self.vehicle = env.vehicle
        self.hint, self.t_inj, self.trace, self.kick = None, None, [], None

    def __getattr__(self, k):
        if k == "env":
            raise AttributeError(k)
        return getattr(self.env, k)

    def reset(self, x, y, yaw):
        self.hint, self.t_inj, self.trace, self.kick = None, None, [], None
        return self._log(self.env.reset(x, y, yaw))

    def step(self, cmd):
        o = self.env.step(cmd)
        pr = self.trace[-1]["proj"] if self.trace else None
        if self.t_inj is None and pr is not None and pr.s >= self.s_inj and o.vx > 3.0:
            turn = math.copysign(1.0, float(self.path.interp(self.path.curvature, pr.s)) or 1.0)
            v, b0 = math.hypot(o.vx, o.vy), math.atan2(o.vy, o.vx)
            b = b0 - turn * math.radians(self.sc.beta_deg)
            self.t_inj = o.t
            self.kick = {"t": o.t, "s": round(pr.s, 2), "beta0_deg": round(math.degrees(b0), 2),
                         "v": round(v, 3), "vx": v * math.cos(b), "vy": v * math.sin(b),
                         "future": self.env.set_velocity(v * math.cos(b), v * math.sin(b))}
        return self._log(o)

    def release(self):
        self.env.release()

    def kick_result(self) -> dict | None:
        """The kick as sent and the game's SimCommandResult for it (None: no injection)."""
        if self.kick is None:
            return None
        k = {x: v for x, v in self.kick.items() if x != "future"}
        fut = self.kick["future"]
        res = fut.result() if fut.done() else None
        if res is None or not res.accepted:
            k["result"] = "not_accepted" if res is not None else "no_response"
            k["message"] = res.message if res is not None else ""
            return k
        r = self.env.sim_results.get(res.command_id)
        k["result"] = r.result_name if r is not None else "no_result"
        k["message"] = r.message if r is not None else ""
        return k

    def _log(self, o):
        pr = self.path.project(o.x, o.y, self.hint)
        self.hint = pr.index
        k = float(self.path.interp(self.path.curvature, pr.s))
        sr = o.slip_ratio
        self.trace.append({"t": o.t, "proj": pr, "vx": o.vx, "beta": math.atan2(o.vy, max(abs(o.vx), 0.1)),
                           "r": o.yaw_rate, "r_ref": o.vx * k, "kappa": k, "n": pr.d,
                           "head": math.atan2(math.sin(o.yaw - pr.heading), math.cos(o.yaw - pr.heading)),
                           "sr": float(max(abs(x) for x in sr)) if sr else 0.0})
        return o


# ----------------------------------------------------------------------------------------------- metrics
def metrics(trace: list[dict], t_inj: float | None, frames: list[dict] | None) -> dict:
    t = np.array([f["t"] for f in trace])
    beta = np.array([f["beta"] for f in trace])
    r = np.array([f["r"] for f in trace])
    rr = np.array([f["r_ref"] for f in trace])
    vx = np.array([f["vx"] for f in trace])
    n = np.array([f["n"] for f in trace])
    head = np.array([f["head"] for f in trace])
    t0 = t_inj if t_inj is not None else t[0]
    w = (t >= t0) & (t <= t0 + WINDOW_S)
    pre = (t >= t0 - 1.0) & (t < t0)
    straight = bool(np.all(np.abs([f["kappa"] for f in trace if t0 - 1.0 <= f["t"] <= t0 + 0.01]) < 1e-3))
    bref = 0.0 if (straight or not pre.any()) else float(np.mean(beta[pre]))
    i0 = int(np.searchsorted(t, t0))
    out = {"beta_ref_deg": round(math.degrees(bref), 2), "v_inj": round(float(vx[min(i0, len(t) - 1)]), 2)}
    if not w.any():
        return out
    db = np.abs(beta[w] - bref)
    band = R_BAND_G * G / np.maximum(np.abs(vx[w]), 3.0)
    ok = (db < math.radians(BETA_OK_DEG)) & (np.abs(r[w] - rr[w]) < band)
    tw = t[w]
    t_rec = None
    if t_inj is not None:
        hold = int(round(HOLD_S / max(np.median(np.diff(t)), 1e-3)))
        for i in range(len(ok) - hold):
            if ok[i:i + hold].all():
                t_rec = round(float(tw[i] - t0), 3)
                break
    spin = bool((np.abs(beta[t >= t0]) > math.radians(SPIN_BETA_DEG)).any()
                or (np.abs(head[t >= t0]) > math.radians(SPIN_HEAD_DEG)).any())
    out.update({"t_rec": t_rec, "beta_max_deg": round(math.degrees(float(db.max())), 2),
                "dev_max_m": round(float(np.abs(n[w]).max()), 3), "spin": spin,
                "sr_max": round(max(f["sr"] for f, ww in zip(trace, w) if ww), 3)})
    if frames:
        ft = [f for f in frames if t0 <= f.get("t", -1e9) <= t0 + WINDOW_S]
        if ft:
            modes = Counter("mpc" if f["mode"] == "mpc" else "tail" if f["mode"] == "tail" else
                            "trim" if f["mode"] in ("trim", "recover", "fallback") else f["mode"] for f in ft)
            out["drove"] = {k: round(v / len(ft), 3) for k, v in modes.items()}
            out["fallback_share"] = round(float(np.mean([f.get("fallback", 0) for f in ft])), 3)
            out["why"] = dict(Counter(f["why"] for f in ft if f.get("why")))
            sm = [f["solve_ms"] for f in ft if f.get("solve_ms", 0) > 0]
            if sm:
                out["solve_ms_p99_win"] = round(float(np.percentile(sm, 99)), 3)
    return out


def inner_driver(drv, depth: int = 10):
    for _ in range(depth):
        nm = type(drv).__name__
        if nm in ("EstimatedDriver", "PolicyAdapter", "OnlineRefit", "ActuatedDriver"):
            drv = vars(drv).get("d" if nm == "PolicyAdapter" else "inner")
        else:
            break
    return drv


# ----------------------------------------------------------------------------------------------- one run
_BLAS_LIBS = {"win32": ("mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.dll"), "linux": ("libmkl_rt.so.2", "libmkl_rt.so")}


def blas_one_thread() -> str:
    """numpy's BLAS (MKL here) on one thread in this process. Its results depend on its thread count: the same run
    gave another trace with OMP/MKL_NUM_THREADS=1, which a pytest process inherits from modules that set it at import
    (lidar_deskew, perception_node) and passes to its pool workers (docs/10 section 15.10). The count can be changed
    at run time (MKL's CBWR branch cannot). Returns the library pinned ('' if none was found)."""
    import ctypes
    for name in _BLAS_LIBS.get(sys.platform, ()):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        lib.MKL_Set_Dynamic(0)
        lib.MKL_Set_Num_Threads(1)
        return name
    return ""


def run_one(job: dict) -> dict:
    """One scenario x controller x seed. job: scenario, ctrl, seed, plant (model path or ''), model (MPC nominal)."""
    if not job.get("realtime"):
        blas_one_thread()  # simulated timing: a run is a function of scenario and seed, so one BLAS thread too
    if "model" in job:     # '' = the synthetic model (a path that does not exist), not the default fitted one
        os.environ["LAPLAB_MPC_MODEL"] = job["model"] or "synthetic"
    import bench
    from courses import make_course
    from driver import default_params
    from dynenv import DynEnv, load_params
    from episode import EpisodeConfig, run_episode
    from envs import Interrupted
    sc = scenarios()[job["scenario"]] if isinstance(job["scenario"], str) else job["scenario"]
    drv_name, cparams = CTRLS[job["ctrl"]] if isinstance(job["ctrl"], str) else job["ctrl"]
    params = {**cparams, **({} if job.get("realtime") else SIM_TIMING), **sc.params, **job.get("params", {})}
    plant = load_params(job["plant"]) if job.get("plant") else None
    env = DynEnv(plant)
    priv = job["ctrl"] in PRIVILEGED if isinstance(job["ctrl"], str) else False
    cand = bench.Candidate(name=str(job["ctrl"]), driver=drv_name, params=params,
                           estimator=PRIVILEGED[job["ctrl"]] if priv else job.get("est", "st"), model=job.get("cand_model", ""),
                           transitions="clothoid" if sc.event == "skidpad" else "tangent")
    p0 = {**default_params(), **params}
    course = make_course("skidpad_std" if sc.event == "skidpad" else "accel_std", env.vehicle, event=sc.event,
                         **bench.course_options(cand))
    path = course.path(p0)
    est_model = load_params(job["model"]) if job.get("model") and Path(job["model"]).exists() else None
    if job["ctrl"] == "student":       # the gate's reference: the real-car MPC; its prediction model: the car's
        os.environ["LAPLAB_GATE_REF"] = "mpc"
        os.environ["LAPLAB_GATE_MODEL"] = job["model"] if est_model is not None else "default"
    drv, _ = bench.driver_stack(cand, path, env.vehicle, p0, course, est_model)
    seed = int(job.get("seed", 0))
    s_inj = sc.s_inj + float(np.random.default_rng(seed).uniform(0.0, 10.0)) if sc.s_inj > 0 else 0.0
    pe = PerturbEnv(env, path, sc, s_inj)
    if priv:        # the plant's surface grip (patch, launch surface) over its own nominal = the MPC model's
        inner_driver(drv).mu_truth = lambda: float(pe.env.model.grip) / pe.grip0
    w0 = time.time()
    try:
        res = run_episode(pe, drv, course.make_timer(path), course.start_pose(path), EpisodeConfig(traj_hz=0.0))
    except Interrupted as e:
        res = {"status": "interrupted", "reason": e.reason}
    inner = inner_driver(drv)
    gate = inner.gate_summary() if hasattr(inner, "gate_summary") else None
    frames = None if gate is not None else getattr(inner, "frames", None)
    out = {"scenario": sc.name, "ctrl": job["ctrl"] if isinstance(job["ctrl"], str) else "custom", "seed": seed,
           "s_inj": round(s_inj, 2), "t_inj": pe.t_inj, "status": res.get("status"), "reason": res.get("reason"),
           "cones": len(res.get("cones_hit", []) or []), "record_s": res.get("record_s"), "cost": res.get("cost"),
           "wall_s": round(time.time() - w0, 1)}
    out.update(metrics(pe.trace, pe.t_inj, frames))
    if gate is not None:               # the gated student: who drove (policy weight) in the window, the gate's counts
        t0 = pe.t_inj if pe.t_inj is not None else -1e9
        win = [(w, ok) for t, w, ok in inner.trace if t0 <= t <= t0 + WINDOW_S]
        share = float(np.mean([w for w, _ in win])) if win else 0.0
        out["drove"] = {"policy": round(share, 3), "ref": round(1.0 - share, 3)}
        out["gate"] = {**gate, "policy_share_win": round(share, 3),
                       "fail_share_win": round(float(np.mean([not ok for _, ok in win])), 3) if win else 0.0}
    elif frames is None and str(job["ctrl"]).startswith("student"):
        out["drove"] = {"policy": 1.0}
    elif frames is None and pe.t_inj is not None:
        out["drove"], out["fallback_share"] = {"trim": 1.0}, 1.0     # the trim driver alone
    if frames:
        sm = [f["solve_ms"] for f in frames if f.get("solve_ms", 0) > 0]
        if sm:
            out["solve_ms_p50"] = round(float(np.percentile(sm, 50)), 3)
            out["solve_ms_p99"] = round(float(np.percentile(sm, 99)), 3)
            out["solve_ms_max"] = round(float(np.max(sm)), 3)
        sim = [f["solve_ms_sim"] for f in frames if "solve_ms_sim" in f]
        if sim:     # simulated timing: the latency the budget / deadline checks read (solve_ms_* stay the wall time)
            out["solve_ms_sim_max"] = round(float(np.max(sim)), 3)
        out["hangs"] = int(sum(f.get("why") == "hung" for f in frames))   # missed deadlines: simulated or real
        out["fallback_share_run"] = round(float(np.mean([f.get("fallback", 0) for f in frames
                                                         if f["mode"] not in ("launch", "stop")] or [0])), 4)
    if job.get("keep_trace"):
        out["trace"] = [{k: v for k, v in f.items() if k != "proj"} for f in pe.trace]
        out["frames"] = frames
    return out


# ----------------------------------------------------------------------------------------------- CLI
def _default_model() -> str:
    from mpc.driver import DEFAULT_MODEL, MODELS_DIR
    p = os.environ.get("LAPLAB_MPC_MODEL", str(MODELS_DIR / DEFAULT_MODEL))
    return p if Path(p).exists() else ""


def cmd_run(a) -> int:
    from lowprio import below_normal, low_priority_pool
    below_normal()
    model = a.model if a.model is not None else _default_model()
    plant = a.plant if a.plant is not None else model
    scs = list(scenarios()) if a.scenarios == "all" else a.scenarios.split(",")
    jobs = [{"scenario": s, "ctrl": c, "seed": k, "plant": plant, "model": model, "realtime": a.realtime,
             **({"cand_model": a.student} if c.startswith("student") else {})}
            for s in scs for c in a.ctrl.split(",") for k in range(a.seeds)
            if not (s.endswith("_nominal") and k > 0)]
    out = OUT_DIR / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with low_priority_pool(max(1, min(a.workers, 5))) as ex:
        futs = {ex.submit(run_one, j): j for j in jobs}
        for f in as_completed(futs):
            j = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001 - a crashed run is a failed row, reported
                r = {"scenario": j["scenario"], "ctrl": j["ctrl"], "seed": j["seed"], "status": "crash",
                     "reason": f"{type(e).__name__}: {e}"}
            rows.append(r)
            print(f"{r['scenario']:20s} {r['ctrl']:8s} s{r['seed']} {r.get('status')} t_rec={r.get('t_rec')} "
                  f"bmax={r.get('beta_max_deg')} dev={r.get('dev_max_m')} spin={r.get('spin')} "
                  f"cones={r.get('cones')} drove={r.get('drove')}", flush=True)
    meta = {"model": model, "plant": plant, "ctrls": {k: CTRLS[k] for k in a.ctrl.split(",")}, "realtime": a.realtime,
            "student": a.student,
            "thresholds": {"beta_ok_deg": BETA_OK_DEG, "r_band_g": R_BAND_G, "hold_s": HOLD_S,
                           "spin_beta_deg": SPIN_BETA_DEG, "spin_head_deg": SPIN_HEAD_DEG, "window_s": WINDOW_S}}
    (out / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1), encoding="utf-8")
    print(report(rows))
    return 1 if any(r.get("status") == "crash" for r in rows) else 0


def cmd_game(a) -> int:
    """The beta scenarios in the game (GameInject) for each controller x seed, one game lock for all. The lock
    guards the game's graph (ROS domain 43, pixi's default): a stand-in platform on another domain (dyn_platform.py,
    mock_ac + relay) runs without it."""
    if os.environ.get("ROS_DOMAIN_ID", "0") != "43":
        return _game(a)
    from gamelock import GameLock, GameLockHeld
    lock = GameLock(a.agent or "recovery.py game")
    try:
        lock.acquire()
    except GameLockHeld as e:
        print(f"{e}; not starting", file=sys.stderr)
        return 3
    try:
        return _game(a)
    finally:
        lock.release()


def _game(a) -> int:
    from lowprio import above_normal, keep_class
    above_normal()                     # before the heavy imports, and kept: a busy normal-class start gets tamed
    keep_class()                       # (lowprio.keep_class)
    import bench
    import drive
    from dynenv import load_params
    from episode import EpisodeConfig, run_episode
    from envs import Interrupted
    from lowprio import ControlThreads, LoopGC, above_normal
    from ros_env import AcRosEnv
    from track import TRACKS_DIR
    from tune import find_track_file
    above_normal()                     # the live loop as drive.py runs it (docs/16 section 2.2)
    sys.setswitchinterval(0.001)
    threads = ControlThreads()
    threads.tick()
    model = a.model if a.model is not None else _default_model()
    if model:
        os.environ["LAPLAB_MPC_MODEL"] = model
    est_model = load_params(model) if model and Path(model).exists() else None
    scs = [scenarios()[s] for s in a.scenarios.split(",")]
    bad = [sc.name for sc in scs if sc.kind != "beta"]
    if bad:
        print(f"the game runs the beta scenarios only: {bad}", file=sys.stderr)
        return 2
    session = drive.RosSession(lambda: AcRosEnv(owner="recovery", stale_s=1.0), retries=a.retries, ready_timeout=60.0)
    try:
        session.open()
    except TimeoutError as e:
        print(f"relay not ready: {e}", file=sys.stderr)
        return 3
    track = find_track_file(session.info.get("track_id", ""), TRACKS_DIR)
    if not track:
        print(f"game track '{session.info.get('track_id')}' has no tracks/<id>.json", file=sys.stderr)
        session.close()
        return 3
    out_dir = OUT_DIR / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, code = [], 0

    def save():                        # after every run, aborted ones included (a cut slot keeps what it got)
        (out_dir / "results.json").write_text(json.dumps(
            {"meta": {"env": "game", "track": track, "car_id": session.info.get("car_id"),
                      "model": model, "ctrls": {k: CTRLS[k] for k in a.ctrl.split(",")}},
             "rows": rows}, indent=1, default=str), encoding="utf-8")
    t_end = time.monotonic() + 60.0 * a.max_min if getattr(a, "max_min", 0) else float("inf")
    try:
        for sc in scs:
            ev = bench.parse_event(f"{sc.event}:{track}:ksae" if sc.event == "skidpad" else f"{sc.event}:{track}")
            for ctrl in a.ctrl.split(","):
                drv_name, cparams = CTRLS[ctrl]
                params = {**cparams, **sc.params}
                cand = bench.Candidate(name=ctrl, driver=drv_name, params=params, estimator="st",
                                       transitions="clothoid" if sc.event == "skidpad" else "tangent")
                for seed in range(a.seeds):
                    if time.monotonic() > t_end:        # the game slot's time is up: no new run
                        rows.append({"scenario": sc.name, "ctrl": ctrl, "seed": seed, "status": "skipped",
                                     "reason": "max_min"})
                        continue
                    s_inj = sc.s_inj + float(np.random.default_rng(seed).uniform(0.0, 10.0))
                    env = session.env
                    sd, course, path = drive.build_drivers(cand, [], ev["kind"], ev["track"], ev["scoring"],
                                                           env.vehicle, est_model)
                    holder = {"gaps": []}

                    def run(e, sd=sd, course=course, path=path, s_inj=s_inj, sc=sc):
                        ge = GameInject(e, path, sc, s_inj)
                        holder["ge"] = ge
                        prep = drive.prepare_drivers(sd)     # solvers warm before the arm
                        threads.tick()
                        gcl = LoopGC()

                        def sent(sd=sd, gcl=gcl):
                            sd.flush_shadows()
                            threads.tick()
                            gcl.tick()
                        try:
                            with drive.after_send(e, sent), gcl:
                                res = run_episode(ge, sd, course.make_timer(path), course.start_pose(path),
                                                  EpisodeConfig(traj_hz=0.0))
                        except Interrupted as ex:    # the lease's margin of the cut attempt (cmd gaps, GC)
                            if hasattr(e, "cmd_gap_summary"):
                                holder["gaps"].append({"reason": ex.reason, **e.cmd_gap_summary(),
                                                       "class_restores": threads.class_restores})
                            raise
                        res["prepare"] = prep
                        if hasattr(e, "cmd_gap_summary"):
                            res["cmd_gaps"] = {**e.cmd_gap_summary(), "class_restores": threads.class_restores}
                        return res
                    w0 = time.time()
                    try:
                        res = drive.run_with_retries(session, run, retries=a.retries)
                    except Interrupted as e:
                        if e.human:
                            print(f"human takeover ({e.reason}): stopping", flush=True)
                            return 2
                        rows.append({"scenario": sc.name, "ctrl": ctrl, "seed": seed, "status": "aborted",
                                     "reason": e.reason, "attempt_gaps": holder["gaps"]})
                        code = 1
                        save()
                        continue
                    ge = holder["ge"]
                    frames = getattr(inner_driver(sd.primary), "frames", None)
                    r = {"scenario": sc.name, "ctrl": ctrl, "seed": seed, "s_inj": round(s_inj, 2),
                         "t_inj": ge.t_inj, "status": res.get("status"), "reason": res.get("reason"),
                         "cones": len(res.get("cones_hit", []) or []), "record_s": res.get("record_s"),
                         "cost": res.get("cost"), "wall_s": round(time.time() - w0, 1), "kick": ge.kick_result(),
                         "attempts": res.get("attempts"), "cmd_gaps": res.get("cmd_gaps"),
                         "attempt_gaps": holder["gaps"]}
                    r.update(metrics(ge.trace, ge.t_inj, frames))
                    if a.keep_trace:
                        r["trace"] = [{k: v for k, v in f.items() if k != "proj"} for f in ge.trace]
                    rows.append(r)
                    print(f"{r['scenario']:20s} {ctrl:8s} s{seed} {r.get('status')} t_rec={r.get('t_rec')} "
                          f"bmax={r.get('beta_max_deg')} dev={r.get('dev_max_m')} spin={r.get('spin')} "
                          f"cones={r.get('cones')} drove={r.get('drove')} kick={(r['kick'] or {}).get('result')}",
                          flush=True)
                    save()
    finally:
        session.close()
    print(report(rows))
    return code


def report(rows: list[dict]) -> str:
    """Per scenario x controller: recovered n/N, median t_rec, max beta, max deviation, spins, cones, DNF, trim share."""
    by: dict = {}
    for r in rows:
        by.setdefault((r["scenario"], r["ctrl"]), []).append(r)
    lines = ["| scenario | ctrl | recovered | t_rec med (s) | beta max (deg) | dev max (m) | spin | cones | DNF | "
             "trim share | record (s) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (s, c), rs in sorted(by.items()):
        rec = [r for r in rs if r.get("t_rec") is not None and not r.get("spin")]
        tr = [r["t_rec"] for r in rec]
        dnf = sum(r.get("status") not in ("ok",) for r in rs)
        trim = [r.get("drove", {}).get("trim", 0.0) for r in rs if r.get("drove")]
        recs = [r["record_s"] for r in rs if r.get("record_s") is not None]
        lines.append(f"| {s} | {c} | {len(rec)}/{len(rs)} | {np.median(tr):.2f} | " if tr else
                     f"| {s} | {c} | {len(rec)}/{len(rs)} | - | ")
        lines[-1] += (f"{max(r.get('beta_max_deg', 0) for r in rs):.1f} | {max(r.get('dev_max_m', 0) for r in rs):.2f} | "
                      f"{sum(bool(r.get('spin')) for r in rs)} | {sum(r.get('cones', 0) or 0 for r in rs)} | {dnf} | "
                      f"{(np.mean(trim) if trim else 0):.2f} | "
                      f"{(f'{min(recs):.3f}-{max(recs):.3f}' if recs else '-')} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ctrl", default="mpc_old,mpc_new,trim")
    r.add_argument("--scenarios", default="all")
    r.add_argument("--seeds", type=int, default=3)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--out", default="recovery")
    r.add_argument("--model", default=None, help="MPC nominal model JSON (default: mpc.driver's; '' synthetic)")
    r.add_argument("--plant", default=None, help="plant model JSON (default: the MPC's nominal; '' synthetic)")
    r.add_argument("--student", default="", help="ONNX of the distilled student (ctrl student / student_raw)")
    r.add_argument("--realtime", action="store_true",
                   help="the MPC's solve budget and watchdog on the wall clock (default: simulated, deterministic)")
    g = sub.add_parser("game", help="the beta scenarios in the game (relay running; takes the game lock)")
    g.add_argument("--ctrl", default="mpc_old,mpc_new")
    g.add_argument("--scenarios", default="ring_beta-10,ring_beta+15,straight_beta10")
    g.add_argument("--seeds", type=int, default=1)
    g.add_argument("--out", default="recovery_game", help="results under bridge/recordings/bench/ (or a path)")
    g.add_argument("--model", default=None, help="MPC nominal model JSON (default: mpc.driver's)")
    g.add_argument("--agent", default="", help="name in the game lock file")
    g.add_argument("--retries", type=int, default=2)
    g.add_argument("--max-min", type=float, default=0.0, help="start no new run after this many minutes (0: no cap)")
    g.add_argument("--keep-trace", action="store_true", help="keep the GT trace per run in results.json")
    g.add_argument("--domain", default="", help="ROS_DOMAIN_ID (set in-process; default the environment's, the "
                   "game's 43 under pixi)")
    p = sub.add_parser("report")
    p.add_argument("results")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "game":
        if a.domain:
            os.environ["ROS_DOMAIN_ID"] = a.domain      # before rclpy starts
        return cmd_game(a)
    rows = json.loads(Path(a.results).read_text(encoding="utf-8"))["rows"]
    print(report(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
