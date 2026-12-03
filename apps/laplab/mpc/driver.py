"""MPC driver: the Frenet tracking NMPC (ocp.py) behind the laplab driver interface, with a trim driver in shadow.

    bench candidate:  driver=mpc.driver:make,est=st,params=<best.json of the trim/path driver>,transitions=clothoid
    drv = make(path, vehicle, params, course=None)       # factory (bench.make_factory signature)

Per frame (act):
- the trim driver (trim.TrimDriver, same path and params) always runs in shadow, so its integrators and pedal
  slews are warm for a bumpless fallback; it also drives the launch (below `mpc_v_on`, default 4 m/s) and the
  stop after the scored part;
- initial state: the observation as given. With an estimator in front (bench est=st) that is the StateEstimator's
  prediction at frame n + d_steer, where the command sent now takes effect; delta and Fx are the previous executed
  command (inverse steering polynomial / pedal map);
- one SQP-RTI iteration warm-started with the previous solution shifted by the measured frame period (5 iterations
  after a reset or a handover); stage data from mpc.refs (curvature, corridor, speed profile);
- frame timing: the frame period is measured from the observation clock (o.t differences, low-passed and clipped
  to [0.25, 4] x 1/60 s), never assumed: the game's frame rate is not locked (seen at 160 Hz) and the relay
  publishes at 100 Hz. The warm-start shift, the disturbance observer and the command sample use it;
- delay: transport is a configuration, not a constant. With bench est=st the estimator in front predicts over its
  own delay_frames (the DynEnv models' value, 2, an effective figure from the rollout fit that also absorbs
  compliance/relaxation). Alone, `mpc_est_act` >= 0 runs an internal StateEstimator that predicts over that
  many frames (the game: 1 frame transport + compute time, docs/07 section 7); -1 (default) = none;
- command = the plan one (measured) frame ahead: steering via the inverse steering map, Fx to
  throttle/brake via the inverse DynEnv powertrain/brake map (model_st.Pedals);
- fallback: solver status not in {0, 2}, over the time budget, a large slack of the vehicle constraints (friction,
  slip, bounds, power; not the corridor) in the first 0.4 s, or a non-finite result -> the previous plan's
  shifted tail for at most 3 frames, then the trim driver until the MPC has been
  healthy again for `RECOVER_FRAMES` frames (the MPC keeps solving in shadow).
Per-frame `log` (and `frames`, a list of them): solve time (acados time_tot), wall time of act, status, slack,
fallback flag, mode; summary() aggregates them.

The MPC's own model: model_st.fit_st of the nominal DynEnv model (default bridge/recordings/models/
ucm_2016_dyn_v1.json, env LAPLAB_MPC_MODEL), constraint limits the minimum over the limit models (default v1 and
v0, env LAPLAB_MPC_LIMIT_MODELS, ';'-separated). Without those files (CI, other PCs): the synthetic
dynenv.default_params(). Fits are cached under bridge/recordings/models/mpc/ (gitignored).

Params (float, from the candidate's params; defaults below): mpc_v_on, mpc_lam, mpc_alpha_k (slip limit = k x the
peak slip angle), mpc_clearance, mpc_v_scale, mpc_a_lat / mpc_a_acc / mpc_a_brake / mpc_v_max (speed profile
overrides), mpc_ay_frac (factor on the steady-state lateral limit that caps the speed profile), mpc_budget_ms,
mpc_slack_max, mpc_est_act, and runtime cost weights mpc_w_n / mpc_w_chi / mpc_w_v / mpc_w_r / mpc_w_ddelta /
mpc_w_dfx / mpc_w_term / mpc_ddelta_max / mpc_dfx_max (same compiled solver).
"""
from __future__ import annotations

import atexit
import hashlib
import inspect
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAPLAB = HERE.parent
REPO = LAPLAB.parents[1]
if str(LAPLAB) not in sys.path:
    sys.path.insert(0, str(LAPLAB))

import numpy as np  # noqa: E402

from driver import Command, Obs, VehicleInfo, default_params  # noqa: E402
from mpc import model_st  # noqa: E402
from mpc.model_st import Pedals, StParams  # noqa: E402
from mpc.ocp import IX, NU, NX, MpcConfig, MpcLimits, MpcSolver  # noqa: E402
from mpc.refs import PathRef, wrap_pi  # noqa: E402

MODELS_DIR = REPO / "bridge" / "recordings" / "models"
CACHE_DIR = MODELS_DIR / "mpc"
DEFAULTS = {"mpc_v_on": 4.0, "mpc_lam": 1.0, "mpc_alpha_k": 1.0, "mpc_clearance": 0.10, "mpc_v_scale": 1.0,
            "mpc_ay_frac": 1.08, "mpc_budget_ms": 12.0, "mpc_slack_max": 0.6, "mpc_est_act": -1.0}
_DEFAULT_CFG: MpcConfig | None = None    # process-wide override of MpcConfig() (experiments)
RUNTIME_W = ("w_n", "w_chi", "w_v", "w_r", "w_ddelta", "w_dfx", "w_term", "ddelta_max", "dfx_max")
TAIL_FRAMES = 3
RECOVER_FRAMES = 10


# ----------------------------------------------------------------------------------------------- models
def _default_model_paths() -> tuple[str, list[str]]:
    nom = os.environ.get("LAPLAB_MPC_MODEL", str(MODELS_DIR / "ucm_2016_dyn_v1.json"))
    lim = os.environ.get("LAPLAB_MPC_LIMIT_MODELS",
                         ";".join(str(MODELS_DIR / f"ucm_2016_dyn_{v}.json") for v in ("v1", "v0")))
    return nom, [p for p in lim.split(";") if p.strip()]


def _load_dyn(path: str | None) -> dict:
    from dynenv import default_params as dyn_defaults, load_params
    if not path or not Path(path).exists():
        return dyn_defaults()
    return load_params(path)


_FITS: dict[str, StParams] = {}


def fitted(dyn: dict, cache: bool = True) -> StParams:
    """fit_st with an on-disk cache keyed by the model content and the model_st source."""
    src = "".join(inspect.getsource(f) for f in (model_st.fit_st, model_st.st_terms, model_st.simulate_dt,
                                                    model_st.make_programs, model_st._program_inputs,
                                                    model_st._axle_force, model_st.initial_st, model_st._features))
    blob = json.dumps(dyn, sort_keys=True) + src
    key = hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]
    if key in _FITS:
        return _FITS[key]
    path = CACHE_DIR / f"st_{dyn.get('meta', {}).get('model', 'model')}_{key}.json"
    st = None
    if cache and path.exists():
        try:
            st = StParams.from_json(json.loads(path.read_text(encoding="utf-8")))
        except Exception:  # noqa: BLE001
            st = None
    if st is None:
        st = model_st.fit_st(dyn)
        if cache and dyn.get("meta", {}).get("car_id") != "synthetic":
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(st.to_json(), indent=1), encoding="utf-8")
            tmp.replace(path)
    _FITS[key] = st
    return st


def model_bundle(nominal: str | dict | None = None, limit_models: list | None = None
                 ) -> tuple[StParams, dict, dict]:
    """(nominal StParams, nominal DynEnv dict, limit info) - limits are the minimum over the limit models."""
    if nominal is None and limit_models is None:
        nominal, limit_models = _default_model_paths()
    dyn = nominal if isinstance(nominal, dict) else _load_dyn(nominal)
    st = fitted(dyn)
    sts = [st]
    for m in (limit_models or []):
        d = m if isinstance(m, dict) else (_load_dyn(m) if Path(m).exists() else None)
        if d is not None and d is not dyn:
            sts.append(fitted(d))
    # peak slip angle: the smaller of the fitted axle peak and the DynEnv wheel peak, over all models
    apk_f = min(min(s.apk_f for s in sts), math.radians(dyn["tyre_front"]["alpha_pk_deg"]))
    apk_r = min(min(s.apk_r for s in sts), math.radians(dyn["tyre_rear"]["alpha_pk_deg"]))
    # friction: peak axle force at the static load relative to the nominal model's
    def peak(s: StParams, ax: str) -> float:
        fz = getattr(s, f"fz0_{ax}")
        return getattr(s, f"mu_y_{ax}") * fz * (fz / getattr(s, f"fzref_{ax}")) ** (getattr(s, f"ls_y_{ax}") - 1.0)
    mu_f = min(1.0, min(peak(s, "f") / peak(st, "f") for s in sts))
    mu_r = min(1.0, min(peak(s, "r") / peak(st, "r") for s in sts))
    return st, dyn, {"apk_f": apk_f, "apk_r": apk_r, "mu_scale_f": mu_f, "mu_scale_r": mu_r, "n_models": len(sts),
                     "models": sts}


# ----------------------------------------------------------------------------------------------- solvers
_SOLVERS: dict[str, MpcSolver] = {}


def shared_solver(cfg: MpcConfig | None = None) -> MpcSolver:
    """One loaded solver per process and structure (drivers in one process run one at a time)."""
    from mpc.ocp import structure_hash
    cfg = cfg or _DEFAULT_CFG or MpcConfig()
    h = structure_hash(cfg)
    if h not in _SOLVERS:
        _SOLVERS[h] = MpcSolver(cfg)
    return _SOLVERS[h]


@atexit.register
def release_solvers() -> None:
    """Unloads every solver DLL of this process (Windows locks a loaded DLL)."""
    for k in list(_SOLVERS):
        _SOLVERS.pop(k).close()


# ----------------------------------------------------------------------------------------------- driver
class MpcDriver:
    def __init__(self, path, vehicle: VehicleInfo, params: dict | None = None, course=None,
                 st: StParams | None = None, dyn: dict | None = None, limits: dict | None = None,
                 cfg: MpcConfig | None = None, solver: MpcSolver | None = None):
        from trim import TrimDriver
        self.path, self.vehicle, self.course = path, vehicle, course
        self.params = {**default_params(), **DEFAULTS, **(params or {})}
        p = self.params
        if st is None or dyn is None:
            st, dyn, limits = model_bundle()
        self.lim_info = limits or {"apk_f": st.apk_f, "apk_r": st.apk_r, "mu_scale_f": 1.0, "mu_scale_r": 1.0}
        self.st, self.dyn = st, dyn
        self.pedals = Pedals(dyn)
        self.cfg = cfg or _DEFAULT_CFG or MpcConfig()
        self.sol = solver or shared_solver(self.cfg)
        # runtime cost weights from the params (mpc_w_v, mpc_w_n, ...): a copy of the config, same structure
        over = {k: float(p[f"mpc_{k}"]) for k in RUNTIME_W if f"mpc_{k}" in p}
        if over:
            self.cfg = replace(self.cfg, **over)
        k = float(p["mpc_alpha_k"])
        self.limits = MpcLimits(lam=float(p["mpc_lam"]),
                                alim_f=k * self.lim_info["apk_f"], alim_r=k * self.lim_info["apk_r"],
                                delta_max=st.delta_max, fx_drive_max=st.fx_drive_max, fx_brake_max=st.fx_brake_max,
                                p_drive=st.p_drive)
        # speed target: the driver profile with its lateral acceleration capped at the smallest steady-state limit
        # of the limit models at that speed (min(v0, v1)), within the slip and friction limits
        self.ay_tab = self._ay_table()
        self.ref = PathRef.build(path, vehicle, p, course, lr=st.lr, ay_table=self.ay_tab)
        self.trim = TrimDriver(path, vehicle, p)
        # optional internal state estimator (when no estimator wraps the driver): mpc_est_act = actuator transport
        # delay in frames to predict over (the game: 1 frame + compute time; DynEnv models: their delay_frames)
        self.est = None
        if float(p.get("mpc_est_act", -1.0)) >= 0.0:
            from estimator import EstimatorConfig, StateEstimator
            k_act = int(round(float(p["mpc_est_act"])))
            self.est = StateEstimator(vehicle, dyn, EstimatorConfig(model="st", steer_delay_frames=k_act,
                                                                    pedal_delay_frames=k_act))
        self.t_nodes = self.cfg.node_times()
        self.dt = st.dt
        self.stop_mode = False
        self.reset()

    def _ay_table(self) -> np.ndarray:
        v = np.arange(2.0, 36.0, 2.0)
        frac = float(self.params.get("mpc_ay_frac", 1.0))
        sts = self.lim_info.get("models") or [self.st]
        ay = [frac * min(model_st.steady_ay_max(s, vv, self.limits.alim_f, self.limits.alim_r, self.limits.lam)
                         for s in sts) for vv in v]
        return np.stack([v, np.array(ay)])

    # ------------------------------------------------------------------ interface
    def reset(self) -> None:
        self.trim.reset()
        if getattr(self, "est", None) is not None:
            self.est.reset()
        self.last_t = None
        self.dt_meas = self.st.dt
        self.stop_mode = False
        self.mode = "launch"
        self.X = None
        self.U = None
        self.hint = None
        self.tail = 0
        self.healthy = 0
        self.last = Command(steer=0.0, throttle=0.0, brake=1.0)
        self.first = True
        self.dist = np.zeros(3)
        self.frames: list[dict] = []
        self.log: dict = {}

    def predicted_time(self) -> float:
        return self.trim.predicted_time()

    @property
    def stop_mode(self) -> bool:
        return self._stop

    @stop_mode.setter
    def stop_mode(self, v: bool) -> None:
        self._stop = bool(v)
        if hasattr(self, "trim"):
            self.trim.stop_mode = bool(v)

    def act(self, o: Obs) -> Command:
        if self.est is not None:
            cmd = self._act(self.est.update(o))
            self.est.commit(cmd)
            return cmd
        return self._act(o)

    def _act(self, o: Obs) -> Command:
        w0 = time.perf_counter()
        # frame period from the observation clock (the game's frame rate is not locked; DynEnv: exactly dt)
        if self.last_t is not None and o.t > self.last_t:
            step = min(max(o.t - self.last_t, 0.25 * self.st.dt), 4.0 * self.st.dt)
            self.dt_meas += 0.2 * (step - self.dt_meas)
        self.last_t = o.t
        trim_cmd = self.trim.act(o)
        log = {"t": o.t, "mode": self.mode, "status": -1, "solve_ms": 0.0, "slack": 0.0, "fallback": 0}
        if self.stop_mode or (self.mode == "launch" and o.vx < self.params["mpc_v_on"]):
            cmd = trim_cmd
            log["mode"] = "stop" if self.stop_mode else "launch"
        else:
            if self.mode == "launch":
                self.mode, self.first = "mpc", True
                log["mode"] = "mpc"
            cmd = self._mpc(o, trim_cmd, log)
        self.last = cmd
        log["wall_ms"] = (time.perf_counter() - w0) * 1e3
        self.log = log
        self.frames.append(log)
        return cmd

    # ------------------------------------------------------------------ MPC step
    def x0_from(self, o: Obs) -> tuple[np.ndarray, float]:
        st = self.st
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        X, Y = o.x + st.lr * c, o.y + st.lr * s
        pr = self.path.project(X, Y, self.hint)
        self.hint = pr.index
        vy = o.vy - o.yaw_rate * (st.obs_ref - st.lr)
        delta = st.steer_delta(self.last.steer)
        fx = self.pedals.force(self.last.throttle, self.last.brake, max(o.vx, 0.0))
        x0 = np.array([0.0, pr.d, wrap_pi(o.yaw - pr.heading), o.vx, vy, o.yaw_rate, delta, fx])
        return x0, pr.s

    def _guess(self, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        N = self.cfg.N
        if self.X is None or self.first:
            Xg = np.tile(x0, (N + 1, 1))
            Xg[:, IX["s"]] = max(x0[IX["vx"]], 1.0) * self.t_nodes
            Xg[:, IX["n"]] = x0[IX["n"]] * np.exp(-self.t_nodes / 0.5)
            Xg[:, IX["mu"]] = x0[IX["mu"]] * np.exp(-self.t_nodes / 0.5)
            return Xg, np.zeros((N, NU))
        t = self.t_nodes + self.dt_meas
        Xg = np.empty_like(self.X)
        for j in range(NX):
            Xg[:, j] = np.interp(t, self.t_nodes, self.X[:, j])
        # beyond the horizon: extrapolate s with the last speed
        over = t > self.t_nodes[-1]
        Xg[over, IX["s"]] = self.X[-1, IX["s"]] + (t[over] - self.t_nodes[-1]) * self.X[-1, IX["vx"]]
        Xg[:, IX["s"]] -= Xg[0, IX["s"]]
        Xg[0] = x0
        tu = self.t_nodes[:-1] + self.dt_meas
        Ug = np.empty_like(self.U)
        for j in range(NU):
            Ug[:, j] = np.interp(tu, self.t_nodes[:-1], self.U[:, j])
        return Xg, Ug

    def _cmd_from(self, delta: float, fx: float, v: float, o: Obs) -> Command:
        thr, brk = self.pedals.invert(fx, max(v, 0.0))
        steer = self.st.steer_cmd(delta)
        gear = 1 if o.gear <= 0 else -2
        return Command(steer=steer, throttle=thr, brake=brk, gear=gear)

    def _mpc(self, o: Obs, trim_cmd: Command, log: dict) -> Command:
        if self.first:
            self.sol.set_model(self.st, self.limits, self.cfg)
        x0, s_abs = self.x0_from(o)
        self._observe(x0)
        self.sol.dist = self.dist
        Xg, Ug = self._guess(x0)
        stage = self.ref.stage(s_abs, Xg[:, IX["s"]])
        iters = 5 if self.first else 1
        try:
            status = self.sol.solve(x0, stage, Xg, Ug, iters=iters)
            ok_num = bool(np.isfinite(self.sol.x).all() and np.isfinite(self.sol.u).all())
        except Exception:  # noqa: BLE001
            status, ok_num = -2, False
        stats = self.sol.stats
        self.log = log
        slack_early = self._early_slack() if ok_num else float("inf")
        solve_ms = stats.get("time_s", 0.0) * 1e3
        log.update({"status": int(status), "solve_ms": solve_ms, "slack": slack_early,
                    "slack_max": stats.get("slack_max", 0.0), "iters": iters, "s": s_abs,
                    "n": float(x0[IX["n"]]), "v_ref": float(stage[0, 5]), "vx": float(x0[IX["vx"]]),
                    "alpha_f0": self._alpha_f(x0), "delta0": float(x0[IX["delta"]]),
                    "dax": float(self.dist[0]), "day": float(self.dist[1]), "dr": float(self.dist[2])})
        why = ("nan" if not ok_num else "status" if status not in (0, 2) else
               "time" if solve_ms > self.params["mpc_budget_ms"] * iters else
               "slack" if slack_early > self.params["mpc_slack_max"] else "")
        healthy = not why
        if why:
            log["why"] = why
        self.first = False
        if healthy:
            self.healthy += 1
        else:
            self.healthy = 0
        if healthy and (self.mode == "mpc" or self.healthy >= RECOVER_FRAMES):
            self.mode = "mpc"
            self.tail = 0
            self.X, self.U = self.sol.x.copy(), self.sol.u.copy()
            # the command holds for one frame: the plan at the end of the (measured) frame period
            x1 = np.array([np.interp(self.dt_meas, self.t_nodes, self.X[:, j]) for j in range(NX)])
            log["alpha_f_pred"] = self._alpha_f(x1)
            return self._cmd_from(x1[IX["delta"]], x1[IX["Fx"]], o.vx, o)
        log["fallback"] = 1
        if healthy:                       # recovering: keep the trim driver until the streak is long enough
            self.X, self.U = self.sol.x.copy(), self.sol.u.copy()
            log["mode"] = "recover"
            return trim_cmd
        if self.mode == "mpc" and self.X is not None and self.tail < TAIL_FRAMES:
            self.tail += 1
            t = (self.tail + 1) * self.dt_meas
            d = float(np.interp(t, self.t_nodes, self.X[:, IX["delta"]]))
            f = float(np.interp(t, self.t_nodes, self.X[:, IX["Fx"]]))
            log["mode"] = "tail"
            return self._cmd_from(d, f, o.vx, o)
        self.mode = "fallback"
        self.X = None                     # restart the MPC from a fresh guess
        self.first = True
        log["mode"] = "trim"
        return trim_cmd

    DIST_GAIN = (0.08, 0.04, 0.04)          # per frame, on (vx, vy, r) one-frame prediction errors
    DIST_MAX = (3.0, 2.0, 2.0)               # m/s^2, m/s^2, rad/s^2

    def _observe(self, x0: np.ndarray) -> None:
        """Offset-free tracking: low-passed one-frame prediction error of vx, vy, r as constant accelerations."""
        if self.X is None or self.first or self.mode != "mpc" or x0[IX["vx"]] < 6.0:
            self.dist *= 0.95
            return
        pred = np.array([np.interp(self.dt_meas, self.t_nodes, self.X[:, j]) for j in (3, 4, 5)])
        err = x0[3:6] - pred
        for i in range(3):
            self.dist[i] = float(np.clip(self.dist[i] + self.DIST_GAIN[i] * err[i] / self.dt_meas,
                                         -self.DIST_MAX[i], self.DIST_MAX[i]))

    def _early_slack(self, horizon_s: float = 0.4) -> float:
        """Largest slack of the vehicle constraints (bounds, friction, slip, power; normalized, the Fx bound in kN)
        in the first horizon_s of the plan. The corridor is left out: a plan that cuts a cone line is still the
        best way back, the trim driver (which only follows the path) does worse from there (logged as corr)."""
        sl, su = self.sol.slacks()
        # intermediate nodes carry 2 bound + 6 h slacks each (node 0 none)
        ns = 8
        k_max = int(np.searchsorted(self.t_nodes, horizon_s))
        n_int = min(k_max, self.cfg.N - 1)
        a = np.maximum(sl[:ns * n_int], su[:ns * n_int]).reshape(-1, ns) if n_int > 0 else np.zeros((1, ns))
        a = a.copy()
        a[:, 1] /= 1000.0                 # Fx bound slack N -> kN
        self.log["corr_slack"] = float(a[:, 2].max(initial=0.0))
        a[:, 2] = 0.0
        return float(a.max(initial=0.0))

    def _alpha_f(self, x: np.ndarray) -> float:
        vx = max(x[IX["vx"]], 1.0)
        return math.degrees(x[IX["delta"]] - math.atan((x[IX["vy"]] + self.st.lf * x[IX["r"]]) / vx))

    # ------------------------------------------------------------------ diagnostics
    def summary(self) -> dict:
        fr = [f for f in self.frames if f["mode"] not in ("launch", "stop")]
        if not fr:
            return {"frames": 0}
        solve = np.array([f["solve_ms"] for f in fr])
        wall = np.array([f["wall_ms"] for f in fr])
        return {"frames": len(fr), "fallback_frames": int(sum(f["fallback"] for f in fr)),
                "fallback_share": round(float(np.mean([f["fallback"] for f in fr])), 4),
                "solve_ms_p50": round(float(np.percentile(solve, 50)), 3),
                "solve_ms_p99": round(float(np.percentile(solve, 99)), 3),
                "solve_ms_max": round(float(solve.max()), 3),
                "wall_ms_p50": round(float(np.percentile(wall, 50)), 3),
                "wall_ms_p99": round(float(np.percentile(wall, 99)), 3),
                "status_bad": int(sum(f["status"] not in (0, 2) for f in fr)),
                "slack_p99": round(float(np.percentile([f["slack"] for f in fr], 99)), 4)}


def make(path, vehicle: VehicleInfo, params: dict, course=None) -> MpcDriver:
    """Bench factory (bench.make_factory 'mpc.driver:make')."""
    return MpcDriver(path, vehicle, params, course=course)
