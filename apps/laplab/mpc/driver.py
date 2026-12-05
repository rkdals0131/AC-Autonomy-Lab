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
  healthy again for `RECOVER_FRAMES` frames (the MPC keeps solving in shadow);
- solver watchdog: a solve that does not return within mpc_deadline_s retires the instance (it is never freed). A
  spare instance, loaded on a worker thread when the driver is made, is swapped in at the next frame; it solves in
  shadow and takes over after mpc_rearm_s of clean solves; at most mpc_rearm_max re-arms per episode (0 = trim
  until the next reset, as before A4). The next spare loads in the background after each swap.
Per-frame `log` (and `frames`, a list of them): solve time (acados time_tot), wall time of act, status, slack,
fallback flag, mode; summary() aggregates them.

The MPC's own model: model_st.fit_st of the nominal DynEnv model (default bridge/recordings/models/
DEFAULT_MODEL = ucm_2016_dyn_v2.json, env LAPLAB_MPC_MODEL), constraint limits the minimum over the nominal model
and the limit models (default none, env LAPLAB_MPC_LIMIT_MODELS, ';'-separated; e.g. v2;v1 for the A2 setting). Without those files (CI, other PCs): the synthetic
dynenv.default_params(). Fits are cached under bridge/recordings/models/mpc/ (gitignored).

Params (float, from the candidate's params; defaults below): mpc_v_on, mpc_lam, mpc_alpha_k (slip limit = k x the
peak slip angle), mpc_clearance, mpc_v_scale, mpc_a_lat / mpc_a_acc / mpc_a_brake / mpc_v_max (speed profile
overrides), mpc_ay_frac (factor on the steady-state lateral limit that caps the speed profile), mpc_budget_ms,
mpc_slack_max, mpc_est_act, mpc_dist_k (disturbance observer speed), mpc_grip_tau / mpc_grip_vref_max (online grip
estimate), mpc_slide_deg, mpc_deadline_s (solver watchdog), mpc_fb_slew (steering rate on the fallback to trim, x
ddelta_max), mpc_speed_grip (1: the single-track tyres carry the model's speed-dependent grip, a separate fit; default
0, docs/10 section 10), mpc_steer_tau (steering lag state time constant, s; < 0 auto: actuator profile / model
compliance, 0 off), mpc_exec_band (the plan's steering state from the own last command within this band, rad, of
the executed one; 0 the executed), mpc_warmup (dummy solves on a fresh solver; docs/10 section 13.10), mpc_rate_frac
(speed cap where the path's steering needs more than this share of the rate limit,
0 off), mpc_vref_reach (speed target capped at the speed reachable at full throttle + this, m/s; 0 off) (A4,
docs/10 section 11), and runtime cost weights mpc_w_n / mpc_w_chi / mpc_w_v / mpc_w_r / mpc_w_ddelta /
mpc_w_dfx / mpc_w_term / mpc_ddelta_max / mpc_dfx_max (same compiled solver); recovery (docs/10 section 15):
mpc_recover, mpc_recover_tau, mpc_recover_max_deg, mpc_front_band, mpc_front_trim, the front-lock limit mpc_abs, and
mpc_sim_timing (benchmarks: simulated solve latency instead of the wall clock).
"""
from __future__ import annotations

import atexit
import hashlib
import inspect
import json
import math
import os
import sys
import threading
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAPLAB = HERE.parent
REPO = LAPLAB.parents[1]
if str(LAPLAB) not in sys.path:
    sys.path.insert(0, str(LAPLAB))

import numpy as np  # noqa: E402

from contract import SOLVE_DEADLINE_MAX_S  # noqa: E402
from driver import Command, Obs, PathDriver, VehicleInfo, default_params  # noqa: E402
from mpc import model_st  # noqa: E402
from mpc.model_st import NP, Pedals, StParams, st_terms  # noqa: E402
from mpc.ocp import IX, LAG_OFF, NU, NX, P_NAMES, STATUS_HUNG, MpcConfig, MpcLimits, MpcSolver  # noqa: E402
from mpc.refs import PathRef, path_profile, wrap_pi  # noqa: E402

MODELS_DIR = REPO / "bridge" / "recordings" / "models"
CACHE_DIR = MODELS_DIR / "mpc"
# A2 choices (docs/10 section 7): slow disturbance observer (mpc_dist_k 0.3), online grip estimate (1 s, speed target
# never raised by it), rear/front slip limit at 90 % of the fitted peak
DEFAULTS = {"mpc_v_on": 4.0, "mpc_lam": 1.0, "mpc_alpha_k": 0.9, "mpc_clearance": 0.10, "mpc_v_scale": 1.0,
            "mpc_ay_frac": 1.08, "mpc_budget_ms": 12.0, "mpc_slack_max": 0.6, "mpc_est_act": -1.0,
            "mpc_dist_k": 0.3, "mpc_grip_tau": 1.0, "mpc_grip_vref_max": 1.0, "mpc_slide_deg": 3.0,
            # solver watchdog: half the drive lease (contract.SOLVE_DEADLINE_MAX_S), so a missed deadline still leaves
            # the frame, the trim command and the transport inside it; a hung call that returns late is revived
            # (memory reset) at most mpc_revive_max times per episode, a spare loaded before the arm swaps in for one
            # that does not (mpc_rearm_max); either drives again after mpc_rearm_s of healthy shadow solves
            "mpc_deadline_s": SOLVE_DEADLINE_MAX_S, "mpc_fb_slew": 1.0, "mpc_speed_grip": 0.0, "mpc_rearm_max": 3.0,
            "mpc_rearm_s": 0.5, "mpc_hang_at": -1.0, "mpc_hang_s": 0.2, "mpc_revive_max": 3.0,
            "mpc_vref_reach": 1.0, "mpc_rate_frac": 0.7, "mpc_steer_tau": -1.0,
            # A4 unknown-grip start (docs/10 section 13): prior grip scale, posterior estimate (off by default)
            "mpc_grip0": 1.0, "mpc_grip_bayes": 0.0, "mpc_grip_sigma0": 0.2, "mpc_grip_k": 1.5, "mpc_grip_r": 0.3,
            "mpc_grip_q": 0.01, "mpc_grip_probe": 0.0, "mpc_grip_probe_s": 8.0, "mpc_grip_sigma_done": 0.04,
            "mpc_grip_carry": 1.0,
            # grip posterior kept between driver objects / runs / days: a JSON store keyed by car | track |
            # session (grip_store_path); a stored entry is trusted less with the hours since it was written
            # (sd mpc_grip_forget_h per sqrt(hour)) and once more from another session (sd mpc_grip_forget_session).
            # Bench params are numbers: mpc_grip_store 1 = the default store (or a path, given as a string),
            # mpc_grip_session a number (or a string); the car is LAPLAB_CAR or mpc_grip_car
            "mpc_grip_store": 0.0, "mpc_grip_car": "", "mpc_grip_session": 0.0, "mpc_grip_forget_h": 0.01,
            "mpc_grip_forget_session": 0.1,
            # the grip measurement's lateral acceleration: 1 = measured (vx r + dvy/dt of the state, low-passed
            # mpc_grip_ay_tau s, the model's the same), 0 = the model at the grip in use + the observer's lateral
            # disturbance (before 13.11: the observer lags and clips at 2 m/s^2, so the measurement followed the grip
            # in use, which is mean - k sd: the store ratcheted down run over run)
            "mpc_grip_ay": 1.0, "mpc_grip_ay_tau": 0.1,
            # no grip evidence while a wheel spins or locks (largest slip ratio above this; NaN = not known): the
            # single-track's lateral forces have no combined slip, so a spinning launch read as a low mu (13.12:
            # x0.7 plant, slip ratio 6-30 at 8-11 m/s without TC, mu 1.0 -> 0.53 in 0.3 s, stored for the next run)
            "mpc_grip_sr_max": 0.25,
            # traction control on the executed throttle (0 = off): cut when the largest wheel slip ratio passes
            # mpc_tc_slip (the car drives all four wheels; at low grip a full-throttle launch spins them for
            # seconds and the front loses its lateral force - the unknown-grip study's x0.7 DNFs)
            "mpc_tc_slip": 0.0, "mpc_tc_gain": 5.0,
            # front-lock limit (ABS) on the executed brake (0 = off; docs/10 section 15.9): the brake is cut while a
            # front wheel's braking slip ratio is past mpc_abs x the front tyre's peak slip ratio (the DynEnv model's
            # kappa_pk; on the car the measured slip ratio, slipmeas.py), by the excess over that peak (all of it at
            # twice the peak), at once, and given back with ABS_TAU_S. A locked front wheel has no lateral force:
            # the trim's and the MPC's braking in an understeer locked it (docs/10 section 15.8)
            "mpc_abs": 0.0,
            # A4 command noise (docs/10 section 13.10): the OCP's steering state starts from this driver's own
            # last command, kept within mpc_exec_band (rad of wheel angle) of the command that was really executed
            # (commit_executed); the wheel-angle lag state follows the executed one. 0 = the executed command
            # (noise added to the executed command is then integrated by the plan: with the example EPS the loop
            # lost the car from 0.02 noise)
            "mpc_exec_band": 0.05,
            # cold start (13.10): dummy solves when a driver gets a solver that has not solved yet (the first solves
            # in a fresh process were slow in the game: fallbacks to trim in the first run); 0 = off
            "mpc_warmup": 5.0,
            # recovery (docs/10 section 15): plan through and out of a slide instead of handing it to the trim driver.
            # 1: a measured state beyond the slip / friction limits opens them at the first nodes and closes them
            # with time constant mpc_recover_tau (s; the yaw / lateral dynamics' order of magnitude), and the solve
            # is only cut off (STATUS_SLIDE, trim) beyond a rear slip angle of mpc_recover_max_deg (a spin, the
            # benchmark's 30 deg). 0: the earlier behaviour (cut off mpc_slide_deg beyond the rear slip limit)
            "mpc_recover": 0.0, "mpc_recover_tau": 0.3, "mpc_recover_max_deg": 30.0,
            # recovery with the front past its peak slip angle (an understeer): the plan's front slip angle is held
            # between this share of the peak and the peak (0 = off: the funnel as for the other axle)
            # and an understeer (a front-only slide in a corner, the car turning less than the path) is left to the
            # trim driver (mpc_front_trim 1; docs/10 section 15.10)
            "mpc_front_band": 0.9, "mpc_front_trim": 1.0,
            # simulated solve timing (benchmarks; docs/10 section 15.9): 1 = the solve runs on the calling thread and
            # the time budget / deadline checks read a latency computed from the work the solve did (SQP and QP
            # iterations, SIM_MS_*), not the wall clock, so a closed loop in DynEnv gives the same result whatever
            # the machine's load. 0 (default; the game and the car): the wall clock and the watchdog thread
            "mpc_sim_timing": 0.0}
_DEFAULT_CFG: MpcConfig | None = None    # process-wide override of MpcConfig() (experiments)
GRIP_MIN, GRIP_MAX = 0.80, 1.15                # A2 estimate
MU_MIN, MU_MAX = 0.5, 1.7                      # posterior estimate (mpc_grip_bayes)
STATUS_SLIDE = -5                        # not solved: the car slides far beyond the rear slip limit
RUNTIME_W = ("w_n", "w_chi", "w_v", "w_r", "w_ddelta", "w_dfx", "w_term", "ddelta_max", "dfx_max")
TAIL_FRAMES = 3
RECOVER_FRAMES = 10


# ----------------------------------------------------------------------------------------------- models
DEFAULT_MODEL = "ucm_2016_dyn_v2.json"   # the one line to change for a new model (or env LAPLAB_MPC_MODEL)


def _default_model_paths() -> tuple[str, list[str]]:
    nom = os.environ.get("LAPLAB_MPC_MODEL", str(MODELS_DIR / DEFAULT_MODEL))
    lim = os.environ.get("LAPLAB_MPC_LIMIT_MODELS", "")    # default: the nominal model's own limits
    return nom, [p for p in lim.split(";") if p.strip()]


def _load_dyn(path: str | None) -> dict:
    from dynenv import default_params as dyn_defaults, load_params
    if not path or not Path(path).exists():
        return dyn_defaults()
    return load_params(path)


_FITS: dict[str, StParams] = {}


def grip_measure(mu: float, var: float, z: float, r2: float) -> tuple[float, float]:
    """Kalman update of the grip posterior N(mu, var) with a measurement z of variance r2."""
    k = var / (var + r2)
    return mu + k * (z - mu), (1.0 - k) * var


def grip_at_least(mu: float, var: float, low: float) -> tuple[float, float]:
    """The grip posterior N(mu, var) given grip >= low (the moments of the truncated normal, matched back to a
    normal). A bound far below the mean (3 sd) changes nothing."""
    sd = math.sqrt(var)
    a = (low - mu) / sd
    if a <= -3.0:
        return mu, var
    lam = math.exp(-0.5 * a * a) / math.sqrt(2 * math.pi) / max(1e-300, 0.5 * math.erfc(a / math.sqrt(2)))
    return mu + sd * lam, var * max(1e-4, 1.0 + a * lam - lam * lam)


GRIP_STORE = REPO / "data" / "grip" / "grip_store.json"     # gitignored local data root


def grip_store_path(p: dict) -> str:
    """mpc_grip_store: a path (string), or a number > 0 for LAPLAB_GRIP_STORE / the default store; "" / 0 = off."""
    v = p.get("mpc_grip_store", 0.0)
    if isinstance(v, str):
        return v
    return str(os.environ.get("LAPLAB_GRIP_STORE") or GRIP_STORE) if float(v or 0.0) > 0 else ""


def course_kind(course) -> str:
    """'skidpad' / 'circuit' / 'accel' from the course object ('' when unknown)."""
    name = type(course).__name__.lower() if course is not None else ""
    for k in ("skidpad", "circuit", "accel"):
        if k in name:
            return k
    return str(getattr(course, "kind", "") or "")


def grip_key(car: str, track: str, session: str) -> str:
    return f"{car}|{track}|{session}"


def load_grip(path: str, parts: tuple[str, str, str], now: float, sd_per_sqrt_h: float, sd_session: float,
              var_max: float, legacy: tuple[str, str, str] | None = None) -> tuple[float, float, dict] | None:
    """(mean, variance, info) from a grip store, or None. The entry of this car | track | session if there is
    one, else the newest of this car | track from another session (variance + sd_session^2). Forgetting: the
    variance grows by sd_per_sqrt_h^2 per hour since the entry was written; never above var_max (the prior)."""
    try:
        store = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    got = _grip_entry(store, parts)
    if got is None and legacy is not None:
        # nothing under the key with the event kind (13.11): a store written before, keyed car | track | session
        got = _grip_entry(store, legacy)
        if got is not None:
            got[2]["legacy_key"] = True
    if got is None:
        return None
    e, other, info = got
    hours = max(0.0, now - float(e.get("t_wall", now))) / 3600.0
    var = float(e["var"]) + sd_per_sqrt_h ** 2 * hours + (sd_session ** 2 if other else 0.0)
    info.update({"mu": float(e["mu"]), "sd_stored": round(math.sqrt(float(e["var"])), 4), "hours": round(hours, 3),
                 "other_session": other, "session": e.get("session", ""), "runs": int(e.get("runs", 0))})
    return float(e["mu"]), float(min(var, var_max)), info


def _grip_entry(store: dict, parts: tuple[str, str, str]) -> tuple[dict, bool, dict] | None:
    """(entry, from another session, info) of car | track | session, else the newest of car | track; None."""
    car, track, session = parts
    e = store.get(grip_key(car, track, session))
    other = e is None
    if other:
        same = [v for k, v in store.items() if isinstance(v, dict) and k.startswith(f"{car}|{track}|")]
        if not same:
            return None
        e = max(same, key=lambda v: float(v.get("t_wall", 0.0)))
    return e, other, {}


def save_grip(path: str, parts: tuple[str, str, str], mu: float, var: float, now: float) -> None:
    """Write one entry (read, update, replace: a crash never leaves half a file)."""
    f = Path(path)
    try:
        store = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        store = {}
    k = grip_key(*parts)
    runs = int((store.get(k) or {}).get("runs", 0)) + 1
    store[k] = {"mu": round(mu, 5), "var": round(var, 8), "t_wall": now, "session": parts[2], "runs": runs}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(store, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, f)


def fitted(dyn: dict, cache: bool = True, speed_grip: bool = False) -> StParams:
    """fit_st with an on-disk cache keyed by the model content, the model_st source and speed_grip."""
    src = "".join(inspect.getsource(f) for f in (model_st.fit_st, model_st.st_terms, model_st.simulate_dt,
                                                    model_st.make_programs, model_st._program_inputs,
                                                    model_st._axle_force, model_st.initial_st, model_st._features))
    blob = json.dumps(dyn, sort_keys=True) + src + ("|speed_grip" if speed_grip else "")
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
        st = model_st.fit_st(dyn, speed_grip=speed_grip)
        if cache and dyn.get("meta", {}).get("car_id") != "synthetic":
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(st.to_json(), indent=1), encoding="utf-8")
            tmp.replace(path)
    _FITS[key] = st
    return st


def model_bundle(nominal: str | dict | None = None, limit_models: list | None = None, speed_grip: bool = False
                 ) -> tuple[StParams, dict, dict]:
    """(nominal StParams, nominal DynEnv dict, limit info) - limits are the minimum over the limit models.
    speed_grip: the single-track tyres carry the model's speed-dependent lateral grip (mpc_speed_grip, A3)."""
    if nominal is None and limit_models is None:
        nominal, limit_models = _default_model_paths()
    dyn = nominal if isinstance(nominal, dict) else _load_dyn(nominal)
    st = fitted(dyn, speed_grip=speed_grip)
    sts = [st]
    for m in (limit_models or []):
        d = m if isinstance(m, dict) else (_load_dyn(m) if Path(m).exists() else None)
        if d is not None and d is not dyn:
            sts.append(fitted(d, speed_grip=speed_grip))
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
    if h not in _SOLVERS or _SOLVERS[h].dead:
        _SOLVERS[h] = MpcSolver(cfg)      # a dead (hung) instance is dropped, never freed
    return _SOLVERS[h]


_SPARES: dict[str, dict] = {}


def prefetch_spare(cfg: MpcConfig) -> dict:
    """Starts loading a spare solver instance for this structure on a worker thread (once per structure until it is
    taken). Returns the spare record: {"done": Event, "sol": MpcSolver | None, "err": str}."""
    from mpc.ocp import structure_hash
    h = structure_hash(cfg)
    sp = _SPARES.get(h)
    if sp is None:
        sp = _SPARES[h] = {"done": threading.Event(), "sol": None, "err": ""}

        def load():
            try:
                sp["sol"] = MpcSolver(cfg, chdir=False)
            except Exception as e:  # noqa: BLE001 - reported in the frame log
                sp["err"] = repr(e)
            sp["done"].set()
        threading.Thread(target=load, name="mpc-spare", daemon=True).start()
    return sp


def take_spare(cfg: MpcConfig) -> MpcSolver | None:
    """The loaded spare (it becomes the shared solver of its structure), or None while it is still loading / failed
    (a failed one is dropped, so the next prefetch retries)."""
    from mpc.ocp import structure_hash
    h = structure_hash(cfg)
    sp = _SPARES.get(h)
    if sp is None or not sp["done"].is_set():
        return None
    _SPARES.pop(h)
    if sp["sol"] is not None:
        _SOLVERS[h] = sp["sol"]
    return sp["sol"]


def _revive(sol) -> bool:
    """sol.revive() (MpcSolver: a hung instance whose call has come back) where the solver has it."""
    f = getattr(sol, "revive", None)
    return bool(f is not None and f())


@atexit.register
def release_solvers() -> None:
    """Unloads every solver DLL of this process (Windows locks a loaded DLL)."""
    for k in list(_SOLVERS):
        _SOLVERS.pop(k).close()
    for k in list(_SPARES):
        sp = _SPARES.pop(k)
        if sp["done"].is_set() and sp["sol"] is not None:
            sp["sol"].close()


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
            st, dyn, limits = model_bundle(speed_grip=bool(float(p["mpc_speed_grip"])))
        self.lim_info = limits or {"apk_f": st.apk_f, "apk_r": st.apk_r, "mu_scale_f": 1.0, "mu_scale_r": 1.0}
        self.st, self.dyn = st, dyn
        self.pedals = Pedals(dyn)
        self.cfg = cfg or _DEFAULT_CFG or MpcConfig()
        self.own_solver = solver is None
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
        self.steer_rate = None             # wheel-angle rate limit v -> rad/s (set_actuator); None: cfg.ddelta_max
        self.act_tau = 0.0                 # the actuator profile's steering lag (set_actuator), s
        self.lag = self._lag()
        self.ref = self._build_ref()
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
        self.actp = None                  # actuator profile (set_actuator): input-rate bounds per solve
        self.cfg0 = self.cfg
        self.stop_mode = False
        self.post = None                  # grip posterior [mean, variance, best unsaturated bound] (mpc_grip_bayes)
        self.grip_loaded = None
        if float(p["mpc_grip_bayes"]) > 0 and grip_store_path(p):
            got = load_grip(grip_store_path(p), self._grip_key_parts(), time.time(),
                            float(p["mpc_grip_forget_h"]), float(p["mpc_grip_forget_session"]),
                            float(p["mpc_grip_sigma0"]) ** 2, legacy=self._grip_key_parts(kind=False))
            if got is not None:
                mu, var, self.grip_loaded = got
                self.post = [mu, var, 0.0]   # the unsaturated bound is a fact of one run: not carried
        # the front tyre's peak slip ratio (ABS): the model's tyre (a real car: its tyre data in the model JSON)
        self.kappa_pk_f = float((dyn or {}).get("tyre_front", {}).get("kappa_pk", 0.10) or 0.10)
        self.ay_cap1 = np.stack([self.ay_tab[0], [model_st.steady_ay_max(st, float(v), st.apk_f, st.apk_r, 1.0)
                                                  for v in self.ay_tab[0]]])   # lateral limit at grip 1, full slip
        self.warm_ms = self.warm_up(int(round(float(p["mpc_warmup"]))))
        if self.own_solver and float(p["mpc_rearm_max"]) > 0:
            prefetch_spare(self.sol.cfg)   # a spare for the watchdog (loads in the background; prepare() waits)
        self.revivals = 0
        self.prepared: dict = {}
        self.mu_truth = None
        self.reset()

    def prepare(self, timeout_s: float = 30.0) -> dict:
        """Before the arm (drive.py calls it while the car is disarmed): everything that loads or warms a solver
        happens here and never inside the drive lease. A retired solver is revived or replaced (loading one if need
        be), the solver is warm, and the spare for the watchdog (mpc_rearm_max > 0) is loaded and warm. Once armed,
        a hang only revives the hung instance or swaps in this spare (reset() and the watchdog never load one)."""
        w0 = time.perf_counter()
        n = int(round(float(self.params["mpc_warmup"])))
        if self.own_solver and self.sol.dead and not _revive(self.sol):
            self.sol = take_spare(self.sol.cfg) or shared_solver(self.sol.cfg)
            self.first = True
        self.warm_up(n)
        spare = None
        if self.own_solver and float(self.params["mpc_rearm_max"]) > 0:
            sp = prefetch_spare(self.sol.cfg)
            sp["done"].wait(timeout_s)
            spare = sp["sol"]
            if spare is not None:
                self.warm_up(n, spare)
        self.prepared = {"prepare_ms": round((time.perf_counter() - w0) * 1e3, 1), "spare": spare is not None,
                         "warm": bool(getattr(self.sol, "warm", False))}
        return self.prepared

    def warm_up(self, n: int, sol=None) -> float | None:
        """Cold start: n solves on a stand-in state (straight, 10 m/s, at the start of the path) through the guarded
        path (it also starts the solver thread), then the solver memory is reset, so the first real solve starts as
        from a fresh instance. Once per solver instance (default this driver's, or a spare); returns the wall time
        (ms), None if nothing was done."""
        sol = self.sol if sol is None else sol
        if n <= 0 or not isinstance(sol, MpcSolver) or sol.dead or getattr(sol, "warm", False):
            return None
        w0 = time.perf_counter()
        N = self.cfg.N
        x0 = np.zeros(NX)
        x0[IX["vx"]] = 10.0
        Xg = np.tile(x0, (N + 1, 1))
        Xg[:, IX["s"]] = 10.0 * self.t_nodes
        stage = self.ref.stage(0.0, Xg[:, IX["s"]])
        try:
            sol.set_model(self.st, self.limits, self.cfg)
            for _ in range(n):
                sol.solve(x0, stage, Xg, np.zeros((N, NU)), iters=1, deadline_s=self._deadline())
                if sol.dead:
                    return (time.perf_counter() - w0) * 1e3
            sol.solver.reset(reset_qp_solver_mem=True)
        except Exception:  # noqa: BLE001 - a warm-up is optional
            return None
        sol.x[:] = 0.0
        sol.u[:] = 0.0
        sol.stats = {}
        sol.warm = True
        return (time.perf_counter() - w0) * 1e3

    def _ay_table(self) -> np.ndarray:
        v = np.arange(2.0, 36.0, 2.0)
        frac = float(self.params.get("mpc_ay_frac", 1.0))
        sts = self.lim_info.get("models") or [self.st]
        ay = [frac * min(model_st.steady_ay_max(s, vv, self.limits.alim_f, self.limits.alim_r, self.limits.lam)
                         for s in sts) for vv in v]
        return np.stack([v, np.array(ay)])

    # ------------------------------------------------------------------ interface
    def reset(self) -> None:
        # run_episode resets the driver after the env's reset, i.e. armed: nothing may load here. A retired solver
        # is revived (its late call came back) or replaced by the spare loaded in prepare(); else it stays retired
        # (trim) until the next prepare() of a disarmed car. The hung one is dropped, never freed.
        if self.sol.dead and self.own_solver and not _revive(self.sol):
            sol = take_spare(self.sol.cfg)
            if sol is not None:
                self.sol = sol
        if self._sim_timing() and isinstance(self.sol, MpcSolver) and not self.sol.dead:
            # simulated timing (a benchmark): every run starts from the same solver memory, whichever runs this
            # process (a pool worker) did before
            self.sol.solver.reset(reset_qp_solver_mem=True)
        self.rearms = 0
        self.revivals = 0
        self.retired = []
        self.late_returns: list = []     # how late the revived calls came back (s from the call)
        self.recover_frames = RECOVER_FRAMES
        self.rearm_pending = False
        self.hang_done = False
        self.trim.reset()
        if getattr(self, "est", None) is not None:
            self.est.reset()
        self._pending = None
        self.last_t = None
        self.dt_meas = self.st.dt
        self.dt_step = self.st.dt
        self.stop_mode = False
        self.mode = "launch"
        self.X = None
        self.U = None
        self.hint = None
        self.tail = 0
        self.healthy = 0
        self.last = Command(steer=0.0, throttle=0.0, brake=1.0)    # executed (own or commit_executed's)
        self.own = None                   # this driver's own last command (mpc_exec_band)
        self.first = True
        self.funnel_on = False            # the recovery funnel was open last frame (mpc_recover)
        self.band_lo = None               # the front slip band's floor per node (mpc_front_band)
        self.front_hold = False           # front-slide state (mpc_front_band): past the peak, until under the limit
        self.understeer = False           # the front-slide state is an understeer (mpc_front_trim)
        self.front_only = False           # the front-slide state began with the rear under its peak
        self.dist = np.zeros(3)
        self.delta_a = None               # actual wheel angle estimate (steering lag, A4)
        p = self.params
        if self.post is None or not (float(p["mpc_grip_bayes"]) > 0 and float(p["mpc_grip_carry"]) > 0):
            self.post = [float(p["mpc_grip0"]), float(p["mpc_grip_sigma0"]) ** 2, 0.0]
        self.t_mpc0 = None
        self.grip_saved = False
        self.tc_cut = 0.0
        self.abs_cut = 0.0
        self.ay_f = None                  # (t, vy, a_meas low-passed, a_model low-passed) for mpc_grip_ay
        self.yaw_off_n = 0                # grip updates made with the yaw disturbance at its bound
        self.t_sure = None                # time into the run when the grip sd first reached mpc_grip_sigma_done
        self.grip = self._mu_cmd(0.0) if float(p["mpc_grip_bayes"]) > 0 else float(p["mpc_grip0"])
        self.frames: list[dict] = []
        self.log: dict = {}

    def predicted_time(self) -> float:
        return self.trim.predicted_time()

    def set_actuator(self, profile: dict) -> None:
        """A real car's actuator in front of the plant (actuator.ActuatedDriver calls this once, docs/14):
        - input-rate bounds ddelta_max / dfx_max from actuator.mpc_limits (None = keep the solver's), updated
          every solve with the current speed and lateral acceleration (the EPS rate drops with load);
        - the actuator's dead times are added to the internal estimator's prediction (mpc_est_act); an estimator
          that wraps this driver (bench est=...) does not learn them here (see self.actp["delay_unmodelled"]);
        - the trim fallback slews its steering at actuator.trim_steer_rate, from the executed steer;
        - the steering position lag (first order tau_s, second order ~ 2 zeta / wn) is the OCP's delta_a state
          time constant (mpc_steer_tau < 0, auto), and the speed target respects the steering rate (mpc_rate_frac)
          (A4, docs/10 section 11)."""
        import actuator as A
        # actuator.mpc_limits on a (v, ay) grid once (it costs ~1 ms a call); bilinear lookup per solve
        vg, ag = np.arange(0.0, 37.0, 3.0), np.array([0.0, 5.0, 10.0, 15.0, 20.0])
        tab = {k: np.full((len(vg), len(ag)), np.nan) for k in ("ddelta_max", "dfx_max", "trim")}
        lim = {}
        for i, v in enumerate(vg):
            for j, ay in enumerate(ag):
                lim = A.mpc_limits(profile, self.dyn, float(v), float(ay))
                for k in ("ddelta_max", "dfx_max"):
                    if lim.get(k) is not None and math.isfinite(lim[k]):
                        tab[k][i, j] = float(lim[k])
                tab["trim"][i, j] = float(A.trim_steer_rate(profile, float(v), float(ay)))
        d_s, d_p = int(lim.get("steer_delay_frames", 0)), int(lim.get("pedal_delay_frames", 0))
        # steering position lag for the OCP's delta_a state: first order tau_s, second order ~ 2 zeta / wn
        sb = A.as_block(profile).get("steer") or {}
        m = sb.get("model", "none")
        self.act_tau = (float(sb.get("tau_s", 0.0) or 0.0) if m == "first_order" else
                        2.0 * float(sb.get("zeta", 0.0) or 0.0) / max(float(sb.get("wn_rad_s", 0.0) or 0.0), 1e-6)
                        if m == "second_order" else 0.0)
        self.lag = self._lag()
        unmodelled = 0
        if self.est is not None and (d_s or d_p):
            from estimator import EstimatorConfig, StateEstimator
            k_act = int(round(float(self.params["mpc_est_act"])))
            self.est = StateEstimator(self.vehicle, self.dyn, EstimatorConfig(
                model="st", steer_delay_frames=k_act + d_s, pedal_delay_frames=k_act + d_p))
        elif d_s or d_p:
            unmodelled = max(d_s, d_p)

        def look(k: str, v: float, ay: float) -> float | None:
            t = tab[k]
            if np.isnan(t).all():
                return None
            x = float(np.clip(v, vg[0], vg[-1])), float(np.clip(abs(ay), ag[0], ag[-1]))
            i = min(int(np.searchsorted(vg, x[0], side="right")) - 1, len(vg) - 2)
            j = min(int(np.searchsorted(ag, x[1], side="right")) - 1, len(ag) - 2)
            fv, fa = (x[0] - vg[i]) / (vg[i + 1] - vg[i]), (x[1] - ag[j]) / (ag[j + 1] - ag[j])
            q = ((1 - fv) * (1 - fa) * t[i, j] + fv * (1 - fa) * t[i + 1, j] + (1 - fv) * fa * t[i, j + 1]
                 + fv * fa * t[i + 1, j + 1])
            return float(q) if math.isfinite(q) else None

        if not np.isnan(tab["ddelta_max"]).all():    # the speed target respects the actuator's steering rate
            self.steer_rate = lambda v: min(look("ddelta_max", v, 0.0) or self.cfg0.ddelta_max, self.cfg0.ddelta_max)
            self.ref = self._build_ref()
        self.actp = {"name": profile.get("name", ""), "ddelta": lambda v, ay: look("ddelta_max", v, ay),
                     "dfx": lambda v, ay: look("dfx_max", v, ay), "delay_steer": d_s, "delay_pedal": d_p,
                     "delay_unmodelled": unmodelled, "trim_rate": lambda v, ay: look("trim", v, ay) or 0.0}

    def _actuator_bounds(self, o: Obs) -> None:
        """Input-rate bounds of the actuator at the current state; pushed to the solver when they move > 2 %."""
        v, ay = float(o.vx), float(o.vx * o.yaw_rate)
        dd, df = self.actp["ddelta"](v, ay), self.actp["dfx"](v, ay)
        new = {"ddelta_max": min(dd, self.cfg0.ddelta_max) if dd else self.cfg0.ddelta_max,
               "dfx_max": min(df, self.cfg0.dfx_max) if df else self.cfg0.dfx_max}
        if all(abs(new[k] - getattr(self.cfg, k)) <= 0.02 * getattr(self.cfg, k) for k in new):
            return
        self.cfg = replace(self.cfg, **new)
        self.sol.set_input_bounds(self.cfg.ddelta_max, self.cfg.dfx_max)

    def set_path(self, path, course=None) -> None:
        """New driver path mid-episode (perception.OnlineRefit after a map refit). The plan is relative to the
        car's arc length, so it stays a valid warm start; the references are rebuilt and the projection hint moves to the
        same arc length on the new path.
        course: the course the path was built from (its corridor); None keeps the current course, whose corridor
        course_corridor re-expresses relative to the new path (or the path width without one)."""
        if course is not None:
            self.course = course
        if self.hint is not None:
            # keep the projection local: a skidpad path drives each circle twice and a global search would jump
            # to the first copy (the paths of two maps of one course have nearly the same arc length)
            s_old = float(self.path.s[min(self.hint, len(self.path.s) - 1)])
            self.hint = int(min(np.searchsorted(path.s, s_old), path.n - 1))
        self.path = path
        self.ref = self._build_ref()
        self.trim.track = path
        # the trim's profile: PathDriver._profile unless a subclass changed it (refs.path_profile: same values)
        same = type(self.trim)._profile is PathDriver._profile
        self.trim.profile = path_profile(path, self.trim.params) if same else self.trim._profile(path,
                                                                                                  self.trim.params)

    @property
    def stop_mode(self) -> bool:
        return self._stop

    @stop_mode.setter
    def stop_mode(self, v: bool) -> None:
        self._stop = bool(v)
        if hasattr(self, "trim"):
            self.trim.stop_mode = bool(v)
        if v:                              # past the finish: what this run learned about the grip is kept
            self.save_grip(wait=False)     # this is a drive-loop frame: the file I/O goes to a worker thread
            if hasattr(self, "trim") and hasattr(self, "post"):   # the stop phase brakes within the grip in use
                self.trim.stop_grip = (float(self.grip) * float(np.max(self.ay_tab[1])), float(self.post[0]),
                                       math.sqrt(float(self.post[1])), float(self.params["mpc_grip_k"]))

    def _grip_key_parts(self, kind: bool = True) -> tuple[str, str, str]:
        """(car, track, session) of the grip store; the track part carries the event kind (track:skidpad, 13.11:
        skidpad and circuit on one map are different surfaces / loads); kind=False: the key before 13.11."""
        p = self.params
        track = getattr(self.course, "track_id", "") or getattr(getattr(self.course, "geo", None), "track_id", "")
        k = course_kind(self.course) if kind else ""
        track = f"{track or 'unknown'}:{k}" if k else track
        car = str(p.get("mpc_grip_car") or os.environ.get("LAPLAB_CAR", "") or "car")
        ses = p.get("mpc_grip_session", "")
        ses = ses if isinstance(ses, str) else f"{float(ses):g}"
        return car, str(track or "unknown"), ses

    def save_grip(self, wait: bool = True) -> None:
        """Write the grip posterior to mpc_grip_store (once per run; at the finish, or from summary()). The values
        are taken now; wait=False (the stop-entry frame, inside the drive loop) writes the file on a worker thread
        (read, update, replace: file I/O the loop must not wait for), which summary() joins (drive.py calls it at
        the end of every episode, before the next driver loads the store)."""
        p = getattr(self, "params", None)
        if (p is None or getattr(self, "grip_saved", True) or self.post is None or float(p["mpc_grip_bayes"]) <= 0
                or not grip_store_path(p) or getattr(self, "t_mpc0", None) is None):
            return
        self.grip_saved = True
        args = (grip_store_path(p), self._grip_key_parts(), float(self.post[0]), float(self.post[1]), time.time())
        if wait:
            save_grip(*args)
            return
        self.grip_writer = threading.Thread(target=self._save_grip_bg, args=args, name="grip-store")
        self.grip_writer.start()           # not a daemon: an exit right after the finish still writes the file

    def _save_grip_bg(self, *args) -> None:
        try:
            save_grip(*args)
        except OSError as e:               # reported by summary(); the run itself is not affected
            self.grip_save_error = f"{type(e).__name__}: {e}"

    def join_grip_writer(self, timeout_s: float = 5.0) -> None:
        th = getattr(self, "grip_writer", None)
        if th is not None:
            th.join(timeout_s)
            self.grip_writer = None

    # drive.py calls commit_executed(cmd) on a shadow that has external_commit: the MPC then starts its next plan
    # from the command the car really got (delta, Fx in x0; the internal estimator's history), not its own
    external_commit = True

    def commit_executed(self, cmd: Command) -> None:
        """The command that was actually sent this frame (a shadow MPC: the primary's)."""
        self.last = cmd
        self._pending = cmd

    def act(self, o: Obs) -> Command:
        if self.est is not None:
            # commit the previous frame's executed command (own, or the primary's via commit_executed) first
            if self._pending is not None:
                self.est.commit(self._pending)
            cmd = self._act(self.est.update(o))
            self._pending = cmd
            return cmd
        return self._act(o)

    def _act(self, o: Obs) -> Command:
        w0 = time.perf_counter()
        # frame period from the observation clock (the game's frame rate is not locked; DynEnv: exactly dt)
        if self.last_t is not None and o.t > self.last_t:
            step = min(max(o.t - self.last_t, 0.25 * self.st.dt), 4.0 * self.st.dt)
            self.dt_meas += 0.2 * (step - self.dt_meas)
            self.dt_step = step
        self.last_t = o.t
        if self.actp is not None:          # the trim (shadow / fallback) slews from what was really executed
            self.trim.steer_prev = float(self.last.steer)
            self.trim.params["tr_steer_rate"] = self.actp["trim_rate"](o.vx, o.vx * o.yaw_rate)
        trim_cmd = self.trim.act(o)
        log = {"t": o.t, "mode": self.mode, "status": -1, "solve_ms": 0.0, "slack": 0.0, "fallback": 0}
        if self.stop_mode or (self.mode == "launch" and o.vx < self.params["mpc_v_on"]):
            cmd = trim_cmd
            log["mode"] = "stop" if self.stop_mode else "launch"
            if self.stop_mode:      # the stop phase's braking curve (PathDriver.stop_speed)
                ts = self.trim.state
                log["v_ref"] = float(ts.v_target)
                log["s"] = float(getattr(ts.proj, "s", float("nan")))
                log["stop_line_s"] = float(getattr(self.trim.track, "stop_s", None) or float("nan"))
                log["stop_margin"] = float(ts.stop_plan[1]) if ts.stop_plan else float("nan")
        else:
            if self.mode == "launch":
                self.mode, self.first = "mpc", True
                self.t_mpc0 = o.t
                log["mode"] = "mpc"
            cmd = self._mpc(o, trim_cmd, log)
            if log.get("fallback") and log.get("mode") in ("trim", "recover"):
                cmd = self._slew(cmd, log)
        if float(self.params["mpc_tc_slip"]) > 0.0 and not self.stop_mode:
            cmd = self._tc(cmd, o, log)
        if float(self.params["mpc_abs"]) > 0.0:
            cmd = self._abs(cmd, o, log)
        self.last = self.own = cmd
        log["wall_ms"] = (time.perf_counter() - w0) * 1e3
        self.log = log
        self.frames.append(log)
        return cmd

    def _tc(self, cmd: Command, o: Obs, log: dict) -> Command:
        """Traction control (mpc_tc_slip > 0), as accel.LaunchDriver's: the throttle is cut by
        mpc_tc_gain x (slip ratio - mpc_tc_slip), cut at once, given back over ~0.1 s."""
        slip = max((float(k) for k in (o.slip_ratio or ())), default=0.0)
        target = min(1.0, float(self.params["mpc_tc_gain"]) * max(0.0, slip - float(self.params["mpc_tc_slip"])))
        self.tc_cut = target if target > self.tc_cut else self.tc_cut + 0.3 * (target - self.tc_cut)
        log["tc_slip"] = round(slip, 4)             # the largest wheel slip ratio the traction control saw
        if target > 0.0:
            log["tc_req"] = round(target, 3)        # this frame's request (the slip is past the target)
        if self.tc_cut <= 1e-3 or cmd.throttle <= 0.0:
            return cmd
        log["tc"] = round(self.tc_cut, 3)
        return replace(cmd, throttle=float(cmd.throttle * (1.0 - self.tc_cut)))

    ABS_TAU_S = 0.05                     # the brake is given back with this time constant (a wheel's spin-up)

    def _abs(self, cmd: Command, o: Obs, log: dict) -> Command:
        """Front-lock limit (mpc_abs > 0) on the executed brake, whichever driver made it (MPC, tail, trim, stop):
        the braking slip ratio of the more locked front wheel (wheel speeds and the estimated speed: the game's /
        DynEnv's channel, on the car slipmeas.py) past mpc_abs x the front peak slip ratio cuts the brake by the
        excess over the peak in units of the peak (all of it at twice the peak), at once; the cut is given back
        with ABS_TAU_S. One brake pedal: the cut takes the rear brake with it."""
        sr = [float(k) for k in (o.slip_ratio or ())[:2] if k == k]
        if not sr:
            return cmd
        lock = max(0.0, -min(sr))
        kpk = max(self.kappa_pk_f * float(self.params["mpc_abs"]), 1e-3)
        target = min(1.0, max(0.0, lock - kpk) / kpk)
        a = 1.0 - math.exp(-self.dt_step / self.ABS_TAU_S)
        self.abs_cut = target if target > self.abs_cut else self.abs_cut + a * (target - self.abs_cut)
        if target > 0.0:
            log["abs_req"] = round(target, 3)
        if self.abs_cut <= 1e-3 or cmd.brake <= 0.0:
            return cmd
        log["abs"] = round(self.abs_cut, 3)
        return replace(cmd, brake=float(cmd.brake * (1.0 - self.abs_cut)))

    def _slew(self, cmd: Command, log: dict) -> Command:
        """Fallback to trim: the wheel angle moves at most mpc_fb_slew x the MPC's own rate limit (ddelta_max) per
        frame from the last executed command, so the handover does not jump the steering (0 = off)."""
        k = float(self.params.get("mpc_fb_slew", 0.0))
        if k <= 0.0:
            return cmd
        d_last, d_new = self.st.steer_delta(self.last.steer), self.st.steer_delta(cmd.steer)
        step = k * self.cfg.ddelta_max * self.dt_step
        if abs(d_new - d_last) <= step:
            return cmd
        d = d_last + math.copysign(step, d_new - d_last)
        log["slew"] = 1
        return replace(cmd, steer=float(np.clip(self.st.steer_cmd(d), -1.0, 1.0)))

    # ------------------------------------------------------------------ MPC step
    def x0_from(self, o: Obs) -> tuple[np.ndarray, float]:
        st = self.st
        c, s = math.cos(o.yaw), math.sin(o.yaw)
        X, Y = o.x + st.lr * c, o.y + st.lr * s
        pr = self.path.project(X, Y, self.hint)
        self.hint = pr.index
        vy = o.vy - o.yaw_rate * (st.obs_ref - st.lr)
        self.vy_sd = float(o.vy_sd) if o.vy_sd is not None and math.isfinite(o.vy_sd) else 0.0
        d_exec = st.steer_delta(self.last.steer)
        delta = d_exec
        band = float(self.params["mpc_exec_band"])
        if band > 0.0 and self.own is not None:
            # the plan continues this driver's own command (an executed command that differs by noise is not
            # integrated); a larger difference (another driver drove, a hand-back) is followed to within the band
            delta = d_exec + min(max(st.steer_delta(self.own.steer) - d_exec, -band), band)
        fx = self.pedals.force(self.last.throttle, self.last.brake, max(o.vx, 0.0))
        # actual wheel angle: the executed commands through the lag (first order, k_lag), the command itself
        # without a lag
        if self.lag[0] <= 0.0 or self.delta_a is None:
            self.delta_a = delta
        else:
            self.delta_a += (1.0 - math.exp(-self.dt_step * self.lag[1])) * (d_exec - self.delta_a)
        x0 = np.array([0.0, pr.d, wrap_pi(o.yaw - pr.heading), o.vx, vy, o.yaw_rate, delta, fx, self.delta_a])
        return x0, pr.s

    TAU_MIN_S = 0.025                    # below: no lag state (the OCP's 0.05 s RK4 steps need k_lag h < 2.8)

    def _lag(self) -> np.ndarray:
        """(w_lag, k_lag) from mpc_steer_tau: > 0 that time constant (s), 0 off, < 0 auto: the actuator profile's
        (set_actuator: first order tau_s, second order 2 zeta / wn) or the DynEnv model's steering compliance.
        Time constants below TAU_MIN_S: off (the game's steering is near ideal; v2's compliance is ~1 frame)."""
        tau = float(self.params["mpc_steer_tau"])
        if tau < 0.0:
            tau = self.act_tau or float(self.dyn.get("steering", {}).get("compliance_tau_s", 0.0) or 0.0)
        if tau < self.TAU_MIN_S:
            return np.array(LAG_OFF)
        return np.array([1.0, 1.0 / tau])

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

    def _build_ref(self) -> PathRef:
        """References along the path; the speed is capped where the path's steering would need more than
        mpc_rate_frac of the wheel-angle rate limit (the actuator's, or ddelta_max)."""
        rate = self.steer_rate if self.steer_rate is not None else float(self.cfg.ddelta_max)
        return PathRef.build(self.path, self.vehicle, self.params, self.course, lr=self.st.lr, ay_table=self.ay_tab,
                             steer_rate=rate, rate_frac=float(self.params["mpc_rate_frac"]))

    def _v_reach(self, v0: float) -> np.ndarray:
        """Speed the car can reach at each node from v0 at full throttle (the model's drive force less drag) plus
        mpc_vref_reach m/s: the profile is a flying-lap one, so after the standing start (or a slowdown) its target
        can be far out of reach, and the plan then trades the corridor and the slip limit for speed (A4, the
        t00080 start: front-slip slack on full-rate steering reversals at 5-15 m/s)."""
        st, t = self.st, self.t_nodes
        v = np.empty(len(t))
        v[0] = max(v0, 0.0)
        for k in range(1, len(t)):
            vk = v[k - 1]
            a = (float(self.pedals.drive(1.0, max(vk, 0.0))[0]) - st.c_drag * vk * vk - st.f_res) / st.m
            v[k] = vk + max(a, 0.0) * (t[k] - t[k - 1])
        return v + float(self.params["mpc_vref_reach"])

    def _cmd_from(self, delta: float, fx: float, v: float, o: Obs) -> Command:
        thr, brk = self.pedals.invert(fx, max(v, 0.0))
        steer = self.st.steer_cmd(delta)
        gear = 1 if o.gear <= 0 else -2
        return Command(steer=steer, throttle=thr, brake=brk, gear=gear)

    def _shadow_restart(self) -> None:
        """A revived or swapped-in solver: it solves in shadow (the trim drives) and takes over after mpc_rearm_s of
        healthy solves in a row (status ok, inside the time budget, early slack under mpc_slack_max)."""
        self.first, self.X, self.U, self.healthy, self.mode = True, None, None, 0, "fallback"
        self.recover_frames = max(RECOVER_FRAMES, int(round(float(self.params["mpc_rearm_s"]) / self.st.dt)))
        self.rearm_pending = True

    def _revive(self, log: dict) -> bool:
        """The hung call has come back (a transient miss: the machine was busy, not HPIPM stuck): the same instance,
        memory reset, solves in shadow again; at most mpc_revive_max per episode. Nothing is loaded."""
        if self.revivals >= int(float(self.params["mpc_revive_max"])) or not _revive(self.sol):
            return False
        self.revivals += 1
        hr = getattr(self.sol, "hung_return", None)
        if hr:
            self.late_returns.append(hr["wall_s"])
        self._shadow_restart()
        log["revive"] = self.revivals
        return True

    def _rearm(self, log: dict) -> bool:
        """The solver was retired and its call has not come back (or a NaN QP retired it): swap in the spare that
        prepare() loaded and warmed before the arm (then it solves in shadow until mpc_rearm_s of clean solves);
        False while there is none (or the re-arms are used up). Never loads one: that waits for the next
        prepare() of a disarmed car."""
        if not self.own_solver or self.rearms >= int(float(self.params["mpc_rearm_max"])):
            return False
        if self._sim_timing():
            # simulated timing: the run must not depend on how far the spare's loader thread got on a loaded
            # machine; waiting here costs no simulated time
            prefetch_spare(self.sol.cfg)["done"].wait(self.SPARE_WAIT_S)
        sol = take_spare(self.sol.cfg)
        if sol is None:
            return False
        self.retired.append(self.sol)    # diagnostics: did the retired call come back, and how late (summary)
        self.sol = sol
        self.rearms += 1
        self._shadow_restart()
        log["rearm"] = self.rearms
        return True

    def _mpc(self, o: Obs, trim_cmd: Command, log: dict) -> Command:
        if getattr(self, "sim_revive", False):   # a simulated missed deadline last frame (mpc_sim_timing): revived
            self.sim_revive = False
            self.revivals += 1
            self._shadow_restart()
            log["revive"] = self.revivals
        if self.sol.dead and not (self._revive(log) or self._rearm(log)):
            # a solve hung earlier this episode and there is no spare (yet / any more): trim
            log.update({"mode": "trim", "why": "dead", "fallback": 1, "status": STATUS_HUNG})
            self.mode = "trim"
            return trim_cmd
        if self.actp is not None:
            self._actuator_bounds(o)
        if self.first:
            self.sol.set_model(self.st, self.limits, self.cfg)
        x0, s_abs = self.x0_from(o)
        self._observe(x0)
        if self.mu_truth is not None:      # EXT(DynEnv): the plant's true grip; no real car can measure it
            self.grip = float(np.clip(self.mu_truth(), MU_MIN, MU_MAX))
            self.post = [self.grip, 0.0, 0.0]
        elif float(self.params["mpc_grip_bayes"]) > 0:
            sr = [abs(float(k)) for k in (o.slip_ratio or ()) if k == k]
            self._grip_bayes(x0, o.t, spin=bool(sr) and max(sr) > float(self.params["mpc_grip_sr_max"]))
        else:
            self._grip_update(x0)
        self.sol.dist = self.dist
        self.sol.lag = self.lag
        self.sol.fxsat = 0.0
        self.sol.grip = self.grip
        Xg, Ug = self._guess(x0)
        stage = self.ref.stage(s_abs, Xg[:, IX["s"]])
        if self.grip != 1.0:              # lateral limit ~ grip: speed target ~ sqrt(grip)
            stage[:, 5] *= math.sqrt(min(self.grip, float(self.params["mpc_grip_vref_max"])))
        if float(self.params["mpc_vref_reach"]) > 0.0:
            stage[:, 5] = np.minimum(stage[:, 5], self._v_reach(float(x0[IX["vx"]])))
        iters = 5 if self.first else 1
        alpha_r = abs(math.atan2(x0[IX["vy"]] - self.st.lr * x0[IX["r"]], max(x0[IX["vx"]], 1.0)))
        recover = float(self.params["mpc_recover"]) > 0.0
        self.sol.lim_nodes = self._funnel(x0, stage, log) if recover else None
        self.sol.slip_f_lo = self.band_lo if self.sol.lim_nodes is not None else None
        if self.sol.lim_nodes is not None and not self.funnel_on and not self.first and self.X is not None:
            # a slide begins (a disturbance the plan did not predict): the warm start is shifted by the measured
            # minus predicted state, fading with the funnel, and the step gets the iterations of a fresh start
            tau = max(float(self.params["mpc_recover_tau"]), 1e-3)
            fade = np.exp(-self.t_nodes / tau)
            for j in (IX["vx"], IX["vy"], IX["r"]):
                pred = float(np.interp(self.dt_meas, self.t_nodes, self.X[:, j]))
                Xg[1:, j] += (x0[j] - pred) * fade[1:]
            iters = 5
            log["funnel_onset"] = 1
        elif self.sol.lim_nodes is not None:
            iters = max(iters, 2)          # far from the warm start's linearization while the slide lasts
        self.funnel_on = self.sol.lim_nodes is not None
        # the friction-limited longitudinal force only in a slide: normal driving keeps the model it was tuned with
        # (a launch or a braking zone near the friction limit would otherwise plan with a different car)
        self.sol.fxsat = 1.0 if self.funnel_on else 0.0
        gate = (math.radians(float(self.params["mpc_recover_max_deg"])) if recover else
                self.limits.alim_r + math.radians(float(self.params["mpc_slide_deg"])))
        # an understeer (_funnel): the trim driver steers it. The model's tyre past its peak is where the plan
        # was least reliable (docs/10 section 15.10); the trim holds the path's steering and slows the car, the
        # front-lock limit (mpc_abs) keeps its braking off a locked front
        understeer = recover and float(self.params["mpc_front_trim"]) > 0.0 and self.understeer
        if alpha_r > gate or understeer:
            # sliding far beyond the rear slip limit: outside the model's range, and the QPs from such states
            # failed (max iterations, then NaN). Leave it to the trim driver; solve again once back in range.
            status, ok_num = STATUS_SLIDE, False
            self.sol.stats = {"status": STATUS_SLIDE, "time_s": 0.0, "slack_max": 0.0}
        else:
            deadline = self._deadline()
            if not self._sim_timing() and 0.0 <= float(self.params["mpc_hang_at"]) <= o.t and not self.hang_done:
                # test hook: a real missed deadline; the call comes back mpc_hang_s after it
                self.sol.stall_next, self.hang_done = deadline + float(self.params["mpc_hang_s"]), True
            try:
                status = self.sol.solve(x0, stage, Xg, Ug, iters=iters, deadline_s=deadline)
                ok_num = bool(np.isfinite(self.sol.x).all() and np.isfinite(self.sol.u).all())
            except Exception:  # noqa: BLE001
                status, ok_num = -2, False
        stats = self.sol.stats
        self.log = log
        solve_ms = stats.get("time_s", 0.0) * 1e3      # the wall time the solve took (acados time_tot): logged
        t_dec = solve_ms                               # the time the budget check reads
        if self._sim_timing() and status not in (STATUS_SLIDE, STATUS_HUNG):
            # the budget and deadline checks read the simulated latency; a simulated miss of the deadline is a hang
            # whose call came back at once: the result is dropped and the instance solves in shadow (as _revive)
            t_dec = log["solve_ms_sim"] = (self.SIM_MS_PER_SQP * iters
                                           + self.SIM_MS_PER_QP_ITER * int(stats.get("qp_iter", 0)))
            if t_dec > float(self.params["mpc_deadline_s"]) * 1e3:
                status, ok_num = STATUS_HUNG, False
                self.sim_revive = True
        slack_early = self._early_slack() if ok_num else float("inf")
        log.update({"status": int(status), "solve_ms": solve_ms, "slack": slack_early, "qp_iter": int(stats.get("qp_iter", 0)),
                    "slack_max": stats.get("slack_max", 0.0), "iters": iters, "s": s_abs,
                    "n": float(x0[IX["n"]]), "v_ref": float(stage[0, 5]), "vx": float(x0[IX["vx"]]),
                    "alpha_f0": self._alpha_f(x0), "alpha_r0": math.degrees(alpha_r), "delta0": float(x0[IX["delta"]]),
                    "dax": float(self.dist[0]), "day": float(self.dist[1]), "dr": float(self.dist[2]),
                    "grip": float(self.grip), "mu_hat": float(self.post[0]), "mu_sd": math.sqrt(self.post[1]),
                    "vy_sd": float(getattr(self, "vy_sd", 0.0))})
        why = ("hung" if status == STATUS_HUNG else "slide" if status == STATUS_SLIDE else "nan" if not ok_num else "status" if status not in (0, 2) else
               "time" if t_dec > self.params["mpc_budget_ms"] * iters else
               "slack" if slack_early > self.params["mpc_slack_max"] and not self.funnel_on else "")
        healthy = not why
        if why:
            log["why"] = why
        self.first = False
        if healthy:
            self.healthy += 1
        else:
            self.healthy = 0
        if healthy and (self.mode == "mpc" or self.healthy >= self.recover_frames):
            if self.rearm_pending:
                log["rearmed"] = 1         # back on a re-armed solver
            self.recover_frames, self.rearm_pending = RECOVER_FRAMES, False
            self.mode = log["mode"] = "mpc"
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
        # recovery: no tail while the front is past its peak slip angle: the previous plan was linearized on the
        # tyre's falling side, and repeating it unwound the steering (docs/10 section 15.8)
        front_slide = recover and math.radians(abs(self._alpha_f(x0))) - self._slip_sd(x0) > self.lim_info["apk_f"]
        if self.mode == "mpc" and self.X is not None and self.tail < TAIL_FRAMES and not front_slide:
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

    # simulated solve latency (mpc_sim_timing): a fixed cost per SQP iteration (linearization, condensing) plus one
    # per QP (HPIPM) iteration, the least-squares fit of acados time_tot on this repo's solver on an idle PC
    # (docs/10 section 15.9). Only the budget / deadline decisions read it; the logged solve_ms stays the wall time
    SIM_MS_PER_SQP = 0.9
    SIM_MS_PER_QP_ITER = 0.1

    def _sim_timing(self) -> bool:
        return float(self.params.get("mpc_sim_timing", 0.0)) > 0.0

    SIM_HANG_S = 5.0                     # simulated timing: the watchdog only catches a call that never returns
    SPARE_WAIT_S = 60.0                  # simulated timing: the longest wait for the spare after such a hang

    def _deadline(self) -> float:
        """The watchdog's wall-clock deadline (s) for a solve. With simulated timing the simulated latency is
        checked against mpc_deadline_s instead, and the watchdog keeps only SIM_HANG_S, a hundred times any solve
        seen under load: it catches HPIPM stuck for good (synthetic benchmark: ring_beta-5, and ring_throttle
        mpc_old seed 1), which is then retired as in the real-time path; _rearm waits for the spare."""
        return self.SIM_HANG_S if self._sim_timing() else float(self.params["mpc_deadline_s"])

    FUNNEL_HEADROOM = 1.2                   # the measured excess x this at the first node (the slide may still grow)
    FUNNEL_Z = 2.0

    def _slip_sd(self, x0: np.ndarray) -> float:
        """FUNNEL_Z x the slip angles' sigma (rad) from the state's vy sigma (Obs.vy_sd): sigma_alpha = sigma_vy / vx
        on either axle. 0 for an exact state. The funnel and the front-slide / understeer tests use the slip angles
        less this, so estimate noise within FUNNEL_Z sigma of a limit is not taken for a slide."""
        return self.FUNNEL_Z * float(getattr(self, "vy_sd", 0.0)) / max(float(x0[IX["vx"]]), 1.0)

    def _funnel(self, x0: np.ndarray, stage: np.ndarray, log: dict) -> np.ndarray | None:
        """Recovery funnel (mpc_recover, docs/10 section 15): when the measured state is already beyond the slip or
        friction-ellipse limits (a slide: understeer, oversteer, a low-grip patch), the limits at node k become
        limit + headroom x excess x exp(-t_k / mpc_recover_tau) for the friction ellipse and the rear slip angle (the
        chassis must turn the car back), and closing linearly at the steering rate limit for the front slip angle
        (the steering sets it directly): the plan starts where the car is and must bring the tyres back inside. Without it the constraints are violated from the first node,
        the L1 slack grows with the slide (23 at a hand-over) and the step was cut off to the trim driver
        (mpc_slide_deg). The model (post-peak tyre, combined slip, load transfer) decides how: less steering at
        the front, countersteer and less drive force at the rear, braking that loads the front. None when the car
        is not sliding (the solve is then unchanged)."""
        lim = self.sol._lim_stage                   # [lam, alim_f, alim_r, p_drive]
        P = dict(zip(P_NAMES, self.sol.params(stage)[0]))
        T = st_terms(x0, np.zeros(NU), P, float(stage[0, 0]), NP)
        lam2 = lim[0] * lim[0]
        sa = self._slip_sd(x0)
        af_s, ar_s = max(0.0, abs(float(T["alpha_f"])) - sa), max(0.0, abs(float(T["alpha_r"])) - sa)
        ex = np.array([max(0.0, max(float(T["ell_f"]), float(T["ell_r"])) - lam2),
                       max(0.0, af_s - lim[1]), max(0.0, ar_s - lim[2])])
        # open only in a slide: a tyre past its peak slip angle or an axle outside its friction ellipse. Between the
        # planning limit (mpc_alpha_k x the peak) and the peak the car is still on the rising part of the curve:
        # normal driving at the limit, unchanged
        self.band_lo = None
        apk_f = float(self.lim_info["apk_f"])
        a0 = abs(float(T["alpha_f"]))
        front = af_s > apk_f
        slide = (front or ar_s > self.lim_info["apk_r"]
                 or max(float(T["ell_f"]), float(T["ell_r"])) > 1.0)
        band = float(self.params["mpc_front_band"]) > 0.0
        if band or float(self.params["mpc_front_trim"]) > 0.0:
            # front-slide state: from past the peak until back under the planning limit (hysteresis). In between,
            # the plan linearizes the tyre at its peak, where the force barely depends on the slip angle: released
            # to the symmetric limit there, one RTI step swung the plan's front slip to the other side
            if front and not self.front_hold:
                # a front-only slide: at its onset the rear is still under its peak (else the whole car slides: a
                # sideslip step, an oversteer)
                self.front_only = ar_s <= float(self.lim_info["apk_r"])
            self.front_hold = front or (self.front_hold and af_s > float(lim[1]))
        hold = band and self.front_hold and not front
        # an understeer: a front-only slide in a corner, the front's slip angle on the corner's side (not a
        # countersteer) and the car turning less than the path (yaw rate under vx kappa). A whole-car sideslip, on
        # a straight or in the ring, and an oversteer the plan countersteers stay with the MPC
        kap = float(stage[0, 0])
        under = kap * (float(x0[IX["r"]]) - float(x0[IX["vx"]]) * kap) < 0.0
        self.understeer = bool(self.front_hold and self.front_only and abs(kap) > 1e-3
                               and float(T["alpha_f"]) * kap > 0.0 and under)
        if (not slide or not (ex > 0.0).any()) and not hold:
            return None
        g = self.FUNNEL_HEADROOM * np.exp(-self.t_nodes / max(float(self.params["mpc_recover_tau"]), 1e-3))
        L = np.tile(lim, (len(self.t_nodes), 1))
        L[:, 0] = np.sqrt(lam2 + ex[0] * g)
        # the front slip angle follows the steering: its excess closes as fast as the wheel-angle rate allows (in
        # understeer: steer back toward the peak, never more lock), not with the chassis time constant
        t_f = max(float(ex[1]) / max(float(self.cfg.ddelta_max), 1e-3), float(self.t_nodes[1]))
        if front and float(self.params["mpc_front_band"]) > 0.0:
            # front past its peak slip angle: the plan holds the front's lateral force instead of the funnel. Its slip
            # angle stays between mpc_front_band x the peak and the peak (from the measured one down at the steering
            # rate: what the actuator can reach), for the time that takes plus the chassis time constant; beyond,
            # the planning limit. The model's tyre falls past the peak, and its linearization there reads less slip
            # as more force: without a floor the plan unwound the steering far below the peak, with the funnel's
            # 1.2 x headroom it held the front past the peak frame after frame (docs/10 section 15.8)
            a0 = abs(float(T["alpha_f"]))
            t_hold = max(t_f, float(self.params["mpc_recover_tau"]))
            on = self.t_nodes <= t_hold
            up = np.maximum(apk_f, a0 - float(self.cfg.ddelta_max) * self.t_nodes)
            L[on, 1] = up[on]
            lo = np.zeros(len(self.t_nodes))
            lo[on] = float(self.params["mpc_front_band"]) * apk_f / up[on]
            self.band_lo = math.copysign(1.0, float(T["alpha_f"])) * lo     # signed, in units of the node's alim_f
            log["front_band"] = 1
        elif hold:
            # back under the peak, still above the planning limit: the peak bounds the front for the chassis time
            # constant, and its slip angle keeps the corner's sign (floor 0)
            on = self.t_nodes <= float(self.params["mpc_recover_tau"])
            L[on, 1] = apk_f
            self.band_lo = np.where(on, math.copysign(1e-6, float(T["alpha_f"])), 0.0)
            log["front_band"] = 2
        else:
            L[:, 1] += ex[1] * self.FUNNEL_HEADROOM * np.clip(1.0 - self.t_nodes / t_f, 0.0, 1.0)
        L[:, 2] += ex[2] * g
        log["funnel"] = [round(float(ex[0]), 3), round(math.degrees(ex[1]), 2), round(math.degrees(ex[2]), 2)]
        return L

    DIST_TAU_S = (0.21, 0.42, 0.42)        # time constants of the (vx, vy, r) disturbance estimates (s)
    DIST_DECAY_S = 0.33                      # decay time constant while the observer is off (s)
    DIST_MAX = (3.0, 2.0, 2.0)               # m/s^2, m/s^2, rad/s^2

    def _observe(self, x0: np.ndarray) -> None:
        """Offset-free tracking: the one-step prediction error of vx, vy, r over the step actually elapsed,
        as an acceleration, low-passed with time constants DIST_TAU_S (frame-rate independent: the game's
        frame rate is not locked)."""
        h = self.dt_step
        if self.X is None or self.first or self.mode != "mpc" or x0[IX["vx"]] < 6.0:
            self.dist *= math.exp(-h / self.DIST_DECAY_S)
            return
        pred = np.array([np.interp(h, self.t_nodes, self.X[:, j]) for j in (3, 4, 5)])
        acc_err = (x0[3:6] - pred) / h
        for i in range(3):
            a = 1.0 - math.exp(-h * float(self.params["mpc_dist_k"]) / self.DIST_TAU_S[i])
            self.dist[i] = float(np.clip(self.dist[i] + a * acc_err[i], -self.DIST_MAX[i], self.DIST_MAX[i]))

    def _grip_update(self, x0: np.ndarray) -> None:
        """Online grip (friction scale) estimate, mpc_grip_tau > 0 (time constant, s): near the friction limit the
        measured lateral acceleration (model + the observer's lateral disturbance) over the model's tells how much
        of the modelled grip there is. One scale for both axles; it scales the runtime friction parameters and the
        speed target (sqrt). Off (1.0) by default."""
        tau = float(self.params["mpc_grip_tau"])
        if tau <= 0.0 or self.X is None or self.first or self.mode != "mpc" or x0[IX["vx"]] < 6.0:
            return
        P = self.st.as_dict()
        for k in ("mu_y_f", "mu_y_r", "mu_x_f", "mu_x_r"):
            P[k] = P[k] * self.grip
        P["w_lag"], P["k_lag"] = float(self.lag[0]), float(self.lag[1])
        T = st_terms(x0, (0.0, 0.0), P, 0.0, NP)
        d = float(T["delta_t"])
        a_lat = float((T["fy_r"] + T["fx_f"] * math.sin(d) + T["fy_f"] * math.cos(d)) / P["m"])
        ell = max(float(T["ell_f"]), float(T["ell_r"]))
        w = min(max((ell - 0.7) / 0.25, 0.0), 1.0)
        if w <= 0.0 or abs(a_lat) < 3.0:
            return
        target = self.grip * (a_lat + self.dist[1]) / a_lat
        a = 1.0 - math.exp(-self.dt_step * w / tau)
        self.grip = float(np.clip(self.grip + a * (target - self.grip), GRIP_MIN, GRIP_MAX))

    def _mu_cmd(self, t_run: float) -> float:
        """The grip scale the MPC plans with (mpc_grip_bayes): mu_eff = max(mean - k sd, the best grip already
        reached without saturating). While probing (mpc_grip_probe > 0, sd above mpc_grip_sigma_done) it ramps over
        mpc_grip_probe_s from mu_eff to mean + probe x sd: deliberate excitation, so the tyres show their limit."""
        p = self.params
        mu, var, low = self.post
        sd = math.sqrt(var)
        m = max(mu - float(p["mpc_grip_k"]) * sd, low)
        probe = float(p["mpc_grip_probe"])
        if probe > 0.0 and sd > float(p["mpc_grip_sigma_done"]):
            frac = min(max(t_run / max(float(p["mpc_grip_probe_s"]), 1e-3), 0.0), 1.0)
            m = max(m, m + frac * (mu + probe * sd - m))
        return float(np.clip(m, MU_MIN, MU_MAX))

    def _grip_bayes(self, x0: np.ndarray, t: float, spin: bool = False) -> None:
        """Grip posterior (mean, variance) of one friction scale for both axles; the variance only shrinks with
        informative excitation:
        - near the limit (model utilisation at the grip in use > 0.7): the measured lateral acceleration (model +
          the observer's lateral disturbance) over the model's, a Kalman update with noise mpc_grip_r / weight;
        - below the limit (both slip angles under 85 % of the peak slip): the lateral acceleration reached without
          saturating bounds the grip from below (x 0.95 margin), a truncated-normal update, once per new best bound.
        Neither while a wheel spins or locks (spin: slip ratio above mpc_grip_sr_max). With the yaw disturbance at
        its bound (the model's axle balance is off): the lateral acceleration reached over the model's limit at grip
        1, read as the limit (a DR plant with a 14 % weaker rear spun otherwise; never seen on the game car).
        Random-walk drift mpc_grip_q per sqrt(s). The MPC plans with _mu_cmd (friction parameters and the speed
        target, sqrt, up to mpc_grip_vref_max)."""
        p = self.params
        mu, var, low = self.post
        var += float(p["mpc_grip_q"]) ** 2 * self.dt_step
        vx = float(x0[IX["vx"]])
        # recovery (mpc_recover): no grip evidence while the funnel is open (the car is beyond its slip / friction
        # limits: what it reaches in a slide is not the limit the posterior is about)
        slide = float(p["mpc_recover"]) > 0.0 and self.funnel_on
        if not (self.X is None or self.first or self.mode != "mpc" or vx < 6.0 or spin or slide):
            P = self.st.as_dict()
            for k in ("mu_y_f", "mu_y_r", "mu_x_f", "mu_x_r"):
                P[k] = P[k] * self.grip
            P["w_lag"], P["k_lag"] = float(self.lag[0]), float(self.lag[1])
            T = st_terms(x0, (0.0, 0.0), P, 0.0, NP)
            d = float(T["delta_t"])
            a_lat = float((T["fy_r"] + T["fx_f"] * math.sin(d) + T["fy_f"] * math.cos(d)) / P["m"])
            a_meas = a_lat + float(self.dist[1])
            if float(p["mpc_grip_ay"]) > 0:
                a_meas, a_lat = self._ay_measured(x0, t, a_lat)
            ell = max(float(T["ell_f"]), float(T["ell_r"]))
            w = min(max((ell - 0.7) / 0.25, 0.0), 1.0)
            # the yaw disturbance at its bound: the model no longer explains the car's yaw (its axle balance is off,
            # e.g. a weaker rear than modelled). Its utilisation then says nothing; the lateral acceleration reached
            # is read as the limit instead (z = a / the model's limit at grip 1), and no lower-bound evidence.
            yaw_off = abs(float(self.dist[2])) >= 0.95 * self.DIST_MAX[2]
            if yaw_off and a_meas is not None and abs(a_meas) >= 3.0:
                z = abs(a_meas) / float(np.interp(vx, self.ay_cap1[0], self.ay_cap1[1]))
                mu, var = grip_measure(mu, var, z, float(p["mpc_grip_r"]) ** 2)
                self.yaw_off_n += 1
                w, a_meas = 0.0, None
            if a_meas is None:
                w = 0.0
            elif w > 0.0 and abs(a_lat) >= 3.0:
                z = self.grip * a_meas / a_lat
                R = (float(p["mpc_grip_r"]) / w) ** 2
                mu, var = grip_measure(mu, var, z, R)
            af = abs(d - math.atan((x0[IX["vy"]] + self.st.lf * x0[IX["r"]]) / vx))
            ar = abs(math.atan((x0[IX["vy"]] - self.st.lr * x0[IX["r"]]) / vx))
            if a_meas is not None and af < 0.85 * self.st.apk_f and ar < 0.85 * self.st.apk_r and abs(a_meas) >= 3.0:
                L = 0.95 * abs(a_meas) / float(np.interp(vx, self.ay_cap1[0], self.ay_cap1[1]))
                if L > low + 0.005:
                    low = L
                    mu, var = grip_at_least(mu, var, L)
        else:
            self.ay_f = None
        self.post = [float(np.clip(mu, MU_MIN, MU_MAX)), float(min(var, 1.0)), float(low)]
        if self.t_sure is None and var <= float(p["mpc_grip_sigma_done"]) ** 2 and self.t_mpc0 is not None:
            self.t_sure = t - self.t_mpc0
        self.grip = self._mu_cmd(0.0 if self.t_mpc0 is None else t - self.t_mpc0)

    def _ay_measured(self, x0: np.ndarray, t: float, a_model: float) -> tuple[float | None, float]:
        """The lateral acceleration of the state (vx r + dvy/dt, the frame difference of vy) and the model's, both
        low-passed with mpc_grip_ay_tau (the same phase). (None, model) on the first frame of a stretch."""
        vx, vy, r = float(x0[IX["vx"]]), float(x0[IX["vy"]]), float(x0[IX["r"]])
        prev = self.ay_f
        if prev is not None and t <= prev[0]:        # the same frame again (the game's clock): no new information
            return None, prev[3]
        if prev is None or t - prev[0] > 0.1:
            self.ay_f = (t, vy, None, a_model)
            return None, a_model
        a_now = vx * r + (vy - prev[1]) / (t - prev[0])
        if float(self.params["mpc_recover"]) > 0.0 and abs(a_now) > 2.0 * float(np.interp(vx, self.ay_cap1[0],
                                                                                            self.ay_cap1[1])):
            # twice the model's lateral limit at grip 1: no tyre force does that in one frame (a jump of the state:
            # an estimate reset, a kick, the game's teleport). Not evidence; a new stretch starts here
            self.ay_f = (t, vy, None, a_model)
            return None, a_model
        k = 1.0 - math.exp(-(t - prev[0]) / max(float(self.params["mpc_grip_ay_tau"]), 1e-3))
        a_f = a_now if prev[2] is None else prev[2] + k * (a_now - prev[2])
        m_f = prev[3] + k * (a_model - prev[3])
        self.ay_f = (t, vy, a_f, m_f)
        return (a_f if prev[2] is not None else None), m_f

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
        if a.size and a.max() > 0.0:            # which constraint (diagnostics)
            k, j = np.unravel_index(int(np.argmax(a)), a.shape)
            self.log["slack_at"] = ("delta", "fx", "corr", "fric_f", "fric_r", "slip_f", "slip_r", "power")[j] + f"@{k + 1}"
        return float(a.max(initial=0.0))

    def _alpha_f(self, x: np.ndarray) -> float:
        vx = max(x[IX["vx"]], 1.0)
        d = x[IX["delta"]] + self.lag[0] * (x[IX["delta_a"]] - x[IX["delta"]])     # the angle the tyre sees
        return math.degrees(d - math.atan((x[IX["vy"]] + self.st.lf * x[IX["r"]]) / vx))

    # ------------------------------------------------------------------ diagnostics
    def summary(self) -> dict:
        self.join_grip_writer()
        self.save_grip()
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
                "slack_p99": round(float(np.percentile([f["slack"] for f in fr], 99)), 4),
                "why": dict(Counter(f["why"] for f in fr if f.get("fallback") and f.get("why"))),
                "hangs": int(sum(f.get("why") == "hung" for f in fr)), "rearms": int(sum(1 for f in fr if f.get("rearm"))),
                "rearmed": int(sum(1 for f in fr if f.get("rearmed"))),
                "revivals": int(sum(1 for f in fr if f.get("revive"))),
                "late_returns_s": [round(float(x), 3) for x in self.late_returns], "prepared": dict(self.prepared),
                "qp_iter_p99": int(np.percentile([f.get("qp_iter", 0) for f in fr], 99)),
                "qp_iter_max": int(max(f.get("qp_iter", 0) for f in fr)),
                "hung_late": [(round(r.hung_return["wall_s"], 3), r.hung_return.get("qp_iter"))
                              if getattr(r, "hung_return", None) else None for r in self.retired if getattr(r, "hung", False)],
                **({"grip_save_error": self.grip_save_error} if getattr(self, "grip_save_error", None) else {}),
                "grip_end": round(float(self.grip), 4), "mu_hat": round(float(self.post[0]), 4),
                "mu_sd": round(math.sqrt(self.post[1]), 4), "mu_low": round(float(self.post[2]), 4),
                "t_sure": None if self.t_sure is None else round(float(self.t_sure), 2),
                "grip_loaded": self.grip_loaded,
                "tc_share": round(float(np.mean([1.0 if f.get("tc") else 0.0 for f in self.frames])), 4)}


def make(path, vehicle: VehicleInfo, params: dict, course=None, model: str | None = None) -> MpcDriver:
    """Bench factory (bench.make_factory 'mpc.driver:make'). model: the DynEnv model JSON the MPC's single-track
    model is fitted to (bench candidate 'model='; default LAPLAB_MPC_MODEL / v2)."""
    if model:
        p = {**DEFAULTS, **(params or {})}
        st, dyn, limits = model_bundle(nominal=model, speed_grip=bool(float(p["mpc_speed_grip"])))
        return MpcDriver(path, vehicle, params, course=course, st=st, dyn=dyn, limits=limits)
    return MpcDriver(path, vehicle, params, course=course)
