"""Common benchmark ("exam"): any driver / policy, the same events, perturbations and sensing noise, one report.

  pixi run python apps/laplab/bench.py --suite standard --seeds 5 --workers 6 \
      --cand name=trim_cl1,driver=trim,params=bridge/recordings/laptune/ksae_cl1/best.json,transitions=clothoid \
      --cand name=path_n2,driver=path,params=bridge/recordings/laptune/skid_night2/best.json \
      --event skidpad:FSK-2026-Skidpad:ksae --env dyn:bridge/recordings/models/ucm_2016_dyn_v0.json \
      --out bridge/recordings/bench/<name>

A run = candidate x event x environment x condition x seed. Each run is one episode (episode.run_episode); the
timer and the cone-hit penalties always use the GT course and the true state, the driver gets what the condition
gives it (noise.NoisyEnv) and drives a path built from the GT or the ESTIMATED cone map (perception.py).

Candidates (`Candidate`): a driver factory + parameters (+ course options of its own planner: `transitions`,
  `friction_circle` (circuits: auto | on | off)).
  driver: 'path' (PathDriver), 'trim' (TrimDriver), 'launch' (accel.LaunchDriver), 'course' (the course's own
  choice), or 'module:attr' - any importable callable (apps/laplab is on sys.path)
      factory(path, vehicle, params, course=None) -> driver     (course is passed only if accepted)
  driver_stack() builds the same driver (+ estimator) for bench.py, robust.py (--cand) and drive.py.
  model=<path>: passed to a 'module:attr' factory that takes a `model` keyword (a policy's ONNX file, ...).
  A driver that declares `obs_source` ('estimator:<spec>', policy contract docs/09) must get exactly that
  observation: driver_stack refuses a candidate whose est= differs (est none <-> 'estimator:none').
  est_delay=<frames>: the estimator's actuator dead time (steering and pedals) for this run instead of the model
  JSON's delay_frames (an effective value: plant dead time; the measured game transport delay is 1 frame, docs/07).
  Equivalent to the estimator option act=<frames>; recorded in the candidate (results meta) and in row["est"].
  A driver with summary() (e.g. mpc.driver.MpcDriver: solve times, fallback share) adds row["driver"].
  act_profile=<profile.json>: the real car's actuator (actuator.py, docs/14) between the driver stack and the plant
  (actuator.ActuatedDriver, outermost): steering delay / dynamics / rate limit / backlash, pedal lags. A DynEnv
  model's own `actuator` block is then bypassed (applied once). row["act"]: lag / rate saturation summary.
  A driver needs reset() and act(obs) -> Command; optional stop_mode (bool attribute; without it the harness
  brakes after the scored part) and predicted_time(). An MPC, an imitation or RL policy, or an e2e net plugs in
  as such a factory; with `privileged: false` conditions it gets no per-wheel signals, so it must not need them.
Events: 'skidpad:<track>:<scoring>', 'accel:<track>', 'circuit:<track>' (perception is skidpad/accel only).
Environments: 'dyn:<model.json>' (DynEnv, the fitted model; robust.py's model perturbations apply), 'kinematic'.
Conditions (`CONDITIONS`, one dict; `SUITES` lists them): model perturbation (robust.SCENARIOS name),
  localization noise (noise.LOC_LEVELS spec), privileged on/off (+ slip estimate), perception level
  (perception.PERC_LEVELS) and protocol. Stochastic conditions run `seeds` times; the seeds are shared between
  candidates (common random numbers: the same noise for everyone).
Estimator (estimator.py): a candidate may put a state estimator between the observation and its driver
  (`est=st+filt`, see estimator.estimator_config). It uses the NOMINAL model JSON of the environment (it does not
  know the perturbation) and the measurement stamps (as a ROS stack would use header stamps). Conditions with
  slip_est then get the estimator's slip angles (from the predicted state) instead of noise.py's.
Localization without GT (localization.py, docs/07 section 8): conditions with `fusion` (gnss | cones | dr, '*2'
  = twice realcar.NOISE) give the driver the EKF estimate from emulated real-car sensors (localization.FusionEnv)
  instead of GT + noise; the run's frame is the start pose, the car stands at the start for the static look (gyro
  calibration), the perception map and the landmarks (package cones: the static course) use the same cone scans.
Output: results.json (every run) and REPORT.md (per condition and aggregate: mean, worst, DNF rate, CVaR 20 %).
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
import inspect
import json
import math
import sys
import time
import zlib
from concurrent.futures import as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from courses import make_course  # noqa: E402
from estimator import EstimatedDriver, StateEstimator, estimator_config  # noqa: E402
from driver import Command, PathDriver, default_params  # noqa: E402
from envs import KinematicConfig, KinematicEnv  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402
from noise import LocalizationNoise, NoisyEnv, loc_noise  # noqa: E402
import perception as P  # noqa: E402
import robust  # noqa: E402
from lowprio import below_normal, low_priority_pool  # noqa: E402

MAX_WORKERS = 6
DNF_NO_COURSE = 2000.0       # cost when no course could be fitted (nothing driven)

# ----------------------------------------------------------------------------------------------- conditions
# One dict: name -> condition. Fields (all optional): group, model (robust.SCENARIOS name), loc (noise spec),
# perc (perception level / spec or None = GT map), protocol (static | survey | online), privileged, slip_est,
# look_s (static look), survey_mps, refit_s.
CONDITIONS: dict[str, dict] = {"nominal": {"group": "nominal"}}
for _n in robust.CHECK_SET[1:]:
    CONDITIONS[_n] = {"group": "model", "model": _n}
for _l in ("low", "mid", "high"):
    CONDITIONS[f"loc {_l}"] = {"group": "loc", "loc": _l}
for _c in ("pos", "yaw", "speed", "yaw_rate", "latency", "dropout"):
    CONDITIONS[f"loc high:{_c}"] = {"group": "loc_part", "loc": f"high:{_c}"}
CONDITIONS["no wheel signals"] = {"group": "priv", "privileged": False}
CONDITIONS["no wheel signals + slip est"] = {"group": "priv", "privileged": False, "slip_est": True}
for _l in ("perfect", "low", "mid", "high"):
    CONDITIONS[f"perc {_l}"] = {"group": "perc", "perc": _l}
for _l in ("mid", "high"):
    for _p in ("survey", "online"):
        CONDITIONS[f"perc {_l} {_p}"] = {"group": "perc_proto", "perc": _l, "protocol": _p}
for _l in ("low", "mid", "high"):
    CONDITIONS[f"real {_l}"] = {"group": "real", "loc": _l, "perc": _l, "privileged": False, "slip_est": True,
                                "protocol": "online"}
CONDITIONS["real mid + grip x0.95"] = {"group": "real", "model": "grip x0.95", "loc": "mid", "perc": "mid",
                                       "privileged": False, "slip_est": True, "protocol": "online"}
CONDITIONS["real mid + delay +1 frame"] = {"group": "real", "model": "delay +1 frame", "loc": "mid", "perc": "mid",
                                           "privileged": False, "slip_est": True, "protocol": "online"}
# sensor latency alone, in whole frames at 60 Hz (the delivered state is the newest at least this old; the
# latency_s is set half a frame below N frames so the frame count is exact)
LATENCY_FRAMES = (1, 2, 3, 4, 5, 6, 7, 8)
for _f in LATENCY_FRAMES:
    CONDITIONS[f"latency {_f}f"] = {"group": "latency", "loc": {"latency_s": round((_f - 0.5) / 60.0, 5)}}
# the same without wheel signals: the slip angles must come from an estimate (noise.py's slip_est or estimator)
for _f in (3, 5, 8):
    CONDITIONS[f"latency {_f}f + no wheel signals + slip est"] = {
        "group": "latency", "loc": {"latency_s": round((_f - 0.5) / 60.0, 5)}, "privileged": False, "slip_est": True}
# no lateral-velocity measurement either (vy = 0 in the observation)
CONDITIONS["real mid + no vy"] = {"group": "real", "loc": "mid", "perc": "mid", "privileged": False, "slip_est": True,
                                 "protocol": "online", "vy": False}

# state from real-car sensors (localization.py): the perception course (calibrated `lidar` table, ghost mapper,
# online refits), GT state as the reference, then each sensor package at 1x and 2x realcar.NOISE
CONDITIONS["perc lidar online"] = {"group": "fusion", "perc": "lidar", "protocol": "online", "mapper": "ghost"}
for _pk in ("gnss", "cones", "dr"):
    for _k in (1, 2):
        CONDITIONS[f"fusion {_pk}" + (f" x{_k}" if _k != 1 else "")] = {
            "group": "fusion", "perc": "lidar", "protocol": "online", "mapper": "ghost", "fusion": f"{_pk}*{_k}",
            "privileged": False}

SUITES: dict[str, list[str]] = {
    "smoke": ["nominal", "loc mid", "perc mid", "real mid"],
    "standard": (["nominal"] + robust.CHECK_SET[1:] + ["loc low", "loc mid", "loc high", "no wheel signals",
                 "no wheel signals + slip est", "perc low", "perc mid", "perc high", "real low", "real mid",
                 "real high", "real mid + grip x0.95"]),
    "noise": ["nominal", "loc low", "loc mid", "loc high"] + [f"loc high:{c}" for c in
              ("pos", "yaw", "speed", "yaw_rate", "latency", "dropout")],
    "perception": ["nominal", "perc perfect", "perc low", "perc mid", "perc high", "perc mid survey",
                   "perc mid online", "perc high survey", "perc high online"],
    "latency": ["nominal"] + [f"latency {f}f" for f in LATENCY_FRAMES],
    # what the estimator is for: latency, the realistic mixes, no wheel signals
    "estimator": (["nominal", "delay +1 frame", "grip x0.95", "loc mid", "loc high", "loc high:pos", "loc high:latency",
                   "no wheel signals", "no wheel signals + slip est", "perc high", "real low", "real mid",
                   "real high", "real mid + grip x0.95", "real mid + delay +1 frame", "real mid + no vy"]
                  + [f"latency {f}f" for f in LATENCY_FRAMES]
                  + [f"latency {f}f + no wheel signals + slip est" for f in (3, 5, 8)]),
}
SUITES["fusion"] = ["perc lidar online", "fusion gnss", "fusion gnss x2", "fusion cones", "fusion cones x2",
                     "fusion dr", "fusion dr x2"]
SUITES["full"] = list(CONDITIONS)

GROUP_ORDER = ["nominal", "model", "loc", "loc_part", "priv", "perc", "perc_proto", "real", "latency", "fusion"]


def is_stochastic(c: dict) -> bool:
    """Seeds matter: some random localization component (latency alone is deterministic), perception noise or
    emulated sensors (fusion)."""
    loc = loc_noise(c.get("loc"))
    return ((not replace(loc, latency_s=0.0).is_zero) or P.perc_noise(c.get("perc")) is not None
            or bool(c.get("fusion")))


# ----------------------------------------------------------------------------------------------- candidates
@dataclass
class Candidate:
    name: str
    driver: str = "path"                 # path | trim | launch | course | module:attr
    params: dict = field(default_factory=dict)
    transitions: str = "tangent"         # skidpad planner option
    events: list | None = None           # event kinds it runs (None: by driver)
    source: str = ""
    estimator: str | dict | None = None  # estimator.estimator_config spec (None: the driver sees the raw obs)
    friction_circle: str = "auto"        # circuit speed profile (courses.CircuitCourse): auto | on | off
    model: str = ""                      # passed as model= to factories that accept it (e.g. an ONNX policy)
    est_delay: int | None = None         # estimator actuator dead time (frames) instead of the model's delay_frames
    act_profile: str = ""                # actuator.py vehicle profile: the real car's actuator in front of the plant

    def runs(self, kind: str) -> bool:
        if self.events is not None:
            return kind in self.events
        if self.driver == "launch":
            return kind in ("accel", "launch")
        if self.driver in ("path", "trim"):
            return kind in ("skidpad", "circuit")
        return True

    @staticmethod
    def from_spec(spec) -> "Candidate":
        """dict, or 'name=..,driver=..,params=<json>,transitions=..,events=skidpad+accel'."""
        if isinstance(spec, str):
            d = dict(kv.split("=", 1) for kv in spec.split(",") if kv.strip())
        else:
            d = dict(spec)
        params, src = d.get("params", {}), ""
        if isinstance(params, str):
            src = params
            j = json.loads(Path(params).read_text(encoding="utf-8"))
            params = j.get("params", j)
        ev = d.get("events")
        if isinstance(ev, str):
            ev = [e for e in ev.replace("+", " ").split() if e]
        est = d.get("estimator", d.get("est"))
        if est is not None:
            estimator_config(est)              # fail early on a bad spec
        fc = d.get("friction_circle", d.get("fc", "auto"))
        if isinstance(fc, bool):
            fc = "on" if fc else "off"
        if fc not in ("auto", "on", "off"):
            raise ValueError(f"friction_circle must be auto, on or off: '{fc}'")
        return Candidate(name=d.get("name") or Path(src).parent.name or d.get("driver", "path"),
                         driver=d.get("driver", "path"), params={k: float(v) for k, v in params.items()},
                         transitions=d.get("transitions", "tangent"), events=ev, source=src,
                         estimator=None if est in (None, "", "none") else est, friction_circle=fc,
                         model=str(d.get("model", "") or ""),
                         est_delay=None if d.get("est_delay") in (None, "", "none") else int(d["est_delay"]),
                         act_profile=str(d.get("act_profile", d.get("act", "")) or ""))

    def spec(self) -> str:
        """Compact one-line description (meta files, logs)."""
        s = f"name={self.name},driver={self.driver}"
        if self.source:
            s += f",params={self.source}"
        if self.estimator:
            s += f",est={self.estimator}"
        if self.transitions != "tangent":
            s += f",transitions={self.transitions}"
        if self.friction_circle != "auto":
            s += f",fc={self.friction_circle}"
        if self.model:
            s += f",model={self.model}"
        if self.est_delay is not None:
            s += f",est_delay={self.est_delay}"
        if self.act_profile:
            s += f",act_profile={self.act_profile}"
        return s


def as_candidate(c) -> Candidate:
    """A Candidate from a Candidate, its asdict() form, a dict spec or a 'name=..,driver=..' string."""
    if isinstance(c, Candidate):
        return c
    if isinstance(c, dict) and "params" in c and isinstance(c.get("params"), dict) and "source" in c:
        return Candidate(**{k: v for k, v in c.items() if k in Candidate.__dataclass_fields__})
    return Candidate.from_spec(c)


def course_options(cand) -> dict:
    """make_course keyword options that belong to the candidate (its own planner)."""
    c = as_candidate(cand)
    return {"driver": "trim" if c.driver == "trim" else "path", "transitions": c.transitions,
            "friction_circle": c.friction_circle}


def driver_stack(cand, path, vehicle, params: dict, course, est_model: dict | None, wrap=None,
                 external_commit: bool = False, own_estimator: bool = True):
    """The candidate's driver as every harness runs it: factory -> PolicyAdapter (if needed) -> wrap(drv)
    (e.g. perception.OnlineRefit) -> EstimatedDriver (if the candidate has an estimator; est_model: the NOMINAL
    model JSON dict or None for synthetic defaults). own_estimator=False: no EstimatedDriver (the caller feeds
    the driver a shared estimate of the same spec; drive.py). Returns (driver, EstimatorConfig or None)."""
    c = as_candidate(cand)
    raw = make_factory(c.driver, model=c.model or None)(path, vehicle, params, course=course)
    check_obs_source(raw, candidate_estimator(c))
    drv = _adapt(raw)
    if wrap is not None:
        drv = wrap(drv)
    ecfg = candidate_estimator(c)
    if ecfg is not None and own_estimator:
        drv = EstimatedDriver(drv, StateEstimator(vehicle, est_model, ecfg), external_commit=external_commit)
    if c.act_profile:
        from actuator import ActuatedDriver, load_profile
        drv = ActuatedDriver(drv, load_profile(c.act_profile), source=c.act_profile)
    return drv, ecfg


class ObsSourceMismatch(ValueError):
    pass


def candidate_estimator(cand):
    """The candidate's effective EstimatorConfig (est= with est_delay applied) or None."""
    c = as_candidate(cand)
    ecfg = estimator_config(c.estimator)
    if ecfg is not None and c.est_delay is not None:
        ecfg = replace(ecfg, steer_delay_frames=int(c.est_delay), pedal_delay_frames=int(c.est_delay))
    return ecfg


WRAPPERS = ("EstimatedDriver", "PolicyAdapter", "OnlineRefit", "ShadowedDriver", "ActuatedDriver")


def driver_summary(drv) -> dict | None:
    """summary() of the innermost driver under the harness wrappers (estimator, PolicyAdapter, OnlineRefit,
    drive.ShadowedDriver -> primary), or None when it has none."""
    for _ in range(10):
        name = type(drv).__name__
        if name not in WRAPPERS:
            break
        drv = vars(drv).get({"PolicyAdapter": "d", "ShadowedDriver": "primary"}.get(name, "inner"))
    f = getattr(drv, "summary", None)
    if not callable(f):
        return None
    try:
        out = f()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    return out if isinstance(out, dict) else {"summary": out}


def check_obs_source(driver, estimator_spec) -> None:
    """A driver with an `obs_source` attribute ('estimator:<spec>') must run behind that estimator: the
    candidate's est= must parse to the same estimator configuration ('estimator:none' = no estimator)."""
    src = getattr(driver, "obs_source", None)
    if not src:
        return
    src = str(src)
    if not src.startswith("estimator:"):
        raise ObsSourceMismatch(f"driver obs_source '{src}' is not 'estimator:<spec>'")
    want = src[len("estimator:"):]
    if estimator_config(want) != estimator_config(estimator_spec):
        raise ObsSourceMismatch(f"candidate est='{estimator_spec or 'none'}' but the driver expects "
                                f"obs_source '{src}'")


def make_factory(name: str, model: str | None = None):
    """Driver factory by name: factory(path, vehicle, params, course=None) -> driver. A 'module:attr' callable
    may take (path, vehicle, params) or (path, vehicle, params, course=...); model (the candidate's model=) is
    passed as model= to a callable that takes it, and is an error for one that does not."""
    if model and ":" not in name:
        raise ValueError(f"driver '{name}' takes no model= (candidate model={model})")
    if name == "path":
        return lambda path, veh, params, course=None: PathDriver(path, veh, params)
    if name == "trim":
        from trim import TrimDriver
        return lambda path, veh, params, course=None: TrimDriver(path, veh, params)
    if name == "launch":
        from accel import LaunchDriver
        return lambda path, veh, params, course=None: LaunchDriver(path, veh, params)
    if name == "course":
        return lambda path, veh, params, course=None: course.make_driver(path, veh, params)
    if ":" in name:
        mod, attr = name.split(":", 1)
        obj = getattr(importlib.import_module(mod), attr)
        try:
            sig = inspect.signature(obj).parameters
        except (TypeError, ValueError):
            sig = {}
        kw = {}
        if model:
            if "model" not in sig:
                raise ValueError(f"driver '{name}' takes no model= (candidate model={model})")
            kw["model"] = model
        if "course" in sig:
            return lambda path, veh, params, course=None: obj(path, veh, params, course=course, **kw)
        return lambda path, veh, params, course=None: obj(path, veh, params, **kw)
    raise ValueError(f"unknown driver '{name}' (path, trim, launch, course or module:attr)")


class PolicyAdapter:
    """Gives a driver without stop_mode / predicted_time what run_episode expects: after the scored part it
    keeps the policy's steering and brakes."""

    def __init__(self, d):
        self.d = d
        self._stop = False

    @property
    def stop_mode(self):
        return self._stop

    @stop_mode.setter
    def stop_mode(self, v):
        self._stop = bool(v)

    def reset(self):
        self._stop = False
        self.d.reset()

    def predicted_time(self) -> float:
        return float("nan")

    @property
    def log(self):
        return getattr(self.d, "log", None)

    def act(self, o):
        c = self.d.act(o)
        return Command(steer=c.steer, throttle=0.0, brake=1.0, gear=c.gear) if self._stop else c


def _adapt(d):
    return d if (hasattr(d, "stop_mode") and hasattr(d, "predicted_time")) else PolicyAdapter(d)


# ----------------------------------------------------------------------------------------------- events, envs
def parse_event(spec: str) -> dict:
    parts = spec.split(":")
    kind = parts[0]
    if kind not in ("skidpad", "accel", "circuit", "launch"):
        raise ValueError(f"event kind must be skidpad, accel, circuit or launch: '{spec}'")
    track = parts[1] if len(parts) > 1 and parts[1] else {"skidpad": "skidpad_std", "accel": "accel_std",
                                                          "circuit": "oval", "launch": "skidpad_std"}[kind]
    scoring = parts[2] if len(parts) > 2 else "fs"
    name = f"{kind}/{track}" + (f"/{scoring}" if kind == "skidpad" else "")
    return {"name": name, "kind": kind, "track": track, "scoring": scoring}


def parse_env(spec: str) -> dict:
    if spec == "kinematic":
        return {"name": "kinematic", "kind": "kinematic", "model": None}
    if spec.startswith("dyn"):
        model = spec.split(":", 1)[1] if ":" in spec else ""
        return {"name": "dyn" + (f":{Path(model).stem}" if model else ":default"), "kind": "dyn", "model": model}
    raise ValueError(f"env must be 'kinematic' or 'dyn[:<model.json>]': '{spec}'")


_MODEL_CACHE: dict[str, dict] = {}


def _model(path: str) -> dict:
    from dynenv import default_params as dyn_defaults, load_params
    if not path:
        return dyn_defaults()
    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = load_params(path)
    return _MODEL_CACHE[path]


def make_env(env: dict, kind: str, scenario: str):
    """(env, start offset) for a robust.SCENARIOS perturbation, or (None, None) when it does not apply."""
    front, rear, delay, off = robust.SCENARIOS[scenario]
    if env["kind"] == "dyn":
        from dynenv import DynEnv
        m, off = robust.perturbed(_model(env["model"]), scenario)
        return DynEnv(m), off
    if (front != rear) or delay:
        return None, None             # the kinematic stand-in has no axle balance or actuator delay model
    accel = kind in ("accel", "launch")
    cfg = KinematicConfig(a_drive_max=12.0, traction_mps2=8.0) if accel else KinematicConfig()
    cfg.grip_mps2 *= front
    return KinematicEnv(cfg=cfg), off


# ----------------------------------------------------------------------------------------------- one run
def _seeds(seed: int, cond_name: str, event_name: str) -> list[np.random.Generator]:
    ss = np.random.SeedSequence([seed, zlib.crc32(cond_name.encode()), zlib.crc32(event_name.encode())])
    return [np.random.default_rng(s) for s in ss.spawn(3)]


def run_job(job: dict) -> dict:
    """One episode (top level so worker processes can run it)."""
    w0 = time.time()
    cand, ev, envd, cname, cond, seed = (job["candidate"], job["event"], job["env"], job["cond_name"],
                                         job["cond"], job["seed"])
    row = {"candidate": cand["name"], "event": ev["name"], "env": envd["name"], "condition": cname,
           "group": cond.get("group", ""), "seed": seed}
    env, off = make_env(envd, ev["kind"], cond.get("model", "nominal"))
    if env is None:
        return {**row, "status": "n/a"}
    act_plant = None
    if cand.get("act_profile"):
        from actuator import bypass_plant_block
        act_plant = bypass_plant_block(env)
    veh = env.vehicle
    params = {**default_params(), **cand["params"]}
    gt = make_course(ev["track"], veh, event=ev["kind"], scoring=ev["scoring"], **course_options(cand))
    gt_path = gt.path(params)
    start = robust.shifted(gt.start_pose(gt_path), off)
    r_loc, r_det, r_env = _seeds(seed, cname, ev["name"])
    lcfg = loc_noise(cond.get("loc"))
    pcfg = P.perc_noise(cond.get("perc"))
    proc = LocalizationNoise(lcfg, r_loc)
    course, path, refit, mapping = gt, gt_path, None, None
    if pcfg is not None:
        protocol = cond.get("protocol", "static")
        cones, labels = P.gt_cones(gt)
        det = P.ConeDetector(pcfg, cones, labels, r_det)
        if cond.get("mapper") == "ghost":          # perception_map.GhostAwareMapper (cone-on-ray ghosts)
            from perception_map import GhostAwareMapper
            mapper = GhostAwareMapper(sensor_x_m=pcfg.sensor_x_m)
        else:
            mapper = P.ConeMapper()
        if protocol == "survey":
            poses = P.route_poses(gt_path, cond.get("survey_mps", 5.0), pcfg.hz)
        else:
            poses = P.static_poses(start, cond.get("look_s", 1.0), pcfg.hz)
        P.build_map(det, mapper, proc, poses)
        est = P.CourseEstimator(gt, veh)
        pose0 = proc.pose(*start, 0.0)             # the car's own estimate of where it stands
        xy, labs, _ = mapper.cones()
        try:
            course, diag = est.build(xy, labs, pose0, **P.map_cov_kw(mapper))
            path = course.path(params)
        except (ValueError, np.linalg.LinAlgError) as e:
            return {**row, "status": "dnf", "reason": f"no_course: {e}", "cost": DNF_NO_COURSE, "cones": 0,
                    "time": None, "progress_m": 0.0, "map": {"cones": int(len(xy))}, "wall_s": round(time.time() - w0, 2)}
        row["map"] = {**diag, **est.errors(course, params), "protocol": protocol}
        if protocol == "online":
            mapping = P.OnlineMapping(det, mapper)
            refit = (est, mapper, pose0, cond.get("refit_s", 1.0))
    wrap = None
    if refit is not None:
        est, mapper, pose0, refit_s = refit
        wrap = lambda d: P.OnlineRefit(d, est, mapper, params, pose0, refit_s)  # noqa: E731
    # the estimator knows the nominal model (not the perturbation); kinematic env: synthetic DynEnv defaults
    drv, ecfg = driver_stack(cand, path, veh, params, course, _model(envd["model"]) if envd["kind"] == "dyn" else None,
                             wrap=wrap)
    noisy = ((not lcfg.is_zero) or (not cond.get("privileged", True)) or mapping is not None
             or not cond.get("vy", True))
    fus = cond.get("fusion")
    if fus:
        from localization import CourseLandmarks, FusionEnv, fusion_spec
        fdet = det if pcfg is not None else None
        if fdet is None and fusion_spec(fus).package == "cones":     # GT course: the calibrated detector for scans
            cones, labels = P.gt_cones(gt)
            fdet = P.ConeDetector(P.perc_noise("lidar"), cones, labels, r_det)
        env = FusionEnv(env, fus, _model(envd["model"]) if envd["kind"] == "dyn" else None, seed=r_env,
                        detector=fdet, mapping=mapping, landmarks=CourseLandmarks.from_course(course),
                        privileged=cond.get("privileged", False), slip=cond.get("slip"))
    elif noisy:
        # with an estimator, the estimator makes the slip-angle estimate (from its predicted state) instead of
        # noise.py's single-track estimate at the measurement time
        slip_est = cond.get("slip_est", False) and (ecfg is None or ecfg.slip == "off")
        env = NoisyEnv(env, lcfg, privileged=cond.get("privileged", True), slip_est=slip_est,
                       seed=r_env, perception=mapping, loc_process=proc, vy=cond.get("vy", True))
    res = run_episode(env, drv, gt.make_timer(gt_path), start, EpisodeConfig(traj_hz=0.0))
    laps = res.get("laps4") or res.get("lap_times") or []
    row.update({"status": res["status"], "reason": res.get("reason", ""), "cost": res["cost"],
                "cones": len(res.get("cones_hit", [])),
                "time": res.get("total_time") if res.get("total_time") is not None else
                (round(sum(res.get("lap_times", [])), 4) if res["status"] == "ok" and res.get("lap_times") else None),
                "laps": laps, "progress_m": res.get("progress_m"), "v_max": res.get("v_max")})
    if noisy or fus:
        row["loc"] = env.summary()
    if ecfg is not None:
        row["est"] = drv.est.summary()
    dsum = driver_summary(drv)
    if dsum is not None:
        row["driver"] = dsum
    if act_plant is not None:
        row["act"] = {**drv.act_summary(), **act_plant}
    if refit is not None:
        row["refits"] = drv.refits
        row["refit_failures"] = drv.failures
        if drv.course is not None:
            row["map_final"] = est.errors(drv.course, params)
    row["wall_s"] = round(time.time() - w0, 2)
    return row


# ----------------------------------------------------------------------------------------------- harness
def make_jobs(candidates: list[Candidate], events: list[dict], envs: list[dict], conditions: dict[str, dict],
              seeds: int, seed0: int = 0) -> list[dict]:
    jobs = []
    for ev in events:
        for envd in envs:
            for cand in candidates:
                if not cand.runs(ev["kind"]):
                    continue
                for cname, cond in conditions.items():
                    if cond.get("perc") and ev["kind"] not in ("skidpad", "accel"):
                        continue
                    for s in range(seed0, seed0 + (seeds if is_stochastic(cond) else 1)):
                        jobs.append({"candidate": asdict(cand), "event": ev, "env": envd, "cond_name": cname,
                                     "cond": cond, "seed": s})
    return jobs


def run_bench(candidates: list[Candidate], events: list[dict], envs: list[dict], conditions: dict[str, dict],
              seeds: int = 5, workers: int = 4, verbose: bool = True, seed0: int = 0) -> dict:
    """Python API: runs everything, returns {"meta", "rows", "summary"}. seed0: first seed number (e.g. to check
    a candidate tuned on seeds 0..k-1 on noise it has not seen)."""
    candidates = [c if isinstance(c, Candidate) else Candidate.from_spec(c) for c in candidates]
    events = [parse_event(e) if isinstance(e, str) else e for e in events]
    envs = [parse_env(e) if isinstance(e, str) else e for e in envs]
    jobs = make_jobs(candidates, events, envs, conditions, seeds, seed0)
    workers = max(1, min(int(workers), MAX_WORKERS))
    t0 = time.time()
    rows: list[dict] = []
    if verbose:
        print(f"{len(jobs)} runs, {workers} workers", flush=True)
    if workers == 1:
        for i, j in enumerate(jobs):
            rows.append(run_job(j))
            if verbose:
                _progress(i + 1, len(jobs), rows[-1], t0)
    else:
        with low_priority_pool(workers) as ex:    # below-normal priority: the game may share the CPU
            futs = [ex.submit(run_job, j) for j in jobs]
            for i, f in enumerate(as_completed(futs)):
                rows.append(f.result())
                if verbose:
                    _progress(i + 1, len(jobs), rows[-1], t0)
    order = {id(j): k for k, j in enumerate(jobs)}
    key = {(j["candidate"]["name"], j["event"]["name"], j["env"]["name"], j["cond_name"], j["seed"]): order[id(j)]
           for j in jobs}
    rows.sort(key=lambda r: key.get((r["candidate"], r["event"], r["env"], r["condition"], r["seed"]), 0))
    meta = {"created": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "seeds": seeds, "seed0": seed0,
            "wall_s": round(time.time() - t0, 1), "candidates": [asdict(c) for c in candidates], "events": events,
            "envs": envs, "conditions": conditions}
    return {"meta": meta, "rows": rows, "summary": summarize(rows, list(conditions))}


# ----------------------------------------------------------------------------------------------- scenario cost
# Scenario sets for noise-robust tuning (tune.py --env dyn --robust --robust-set <name or a,b,c>): model
# perturbations mixed with sensing-noise conditions. The seeds are fixed per condition and event (common random
# numbers), so every candidate of a tuning run sees the same noise.
ROBUST_SETS: dict[str, list[str]] = {
    "model": list(robust.TUNE_SET),
    "mix": ["nominal", "grip x0.95", "front grip x0.95", "rear grip x0.95", "delay +1 frame", "loc mid",
            "loc high", "loc high:pos", "real mid", "latency 5f"],
    "noise": ["nominal", "loc mid", "loc high", "loc high:pos", "real mid", "real mid + grip x0.95", "latency 5f"],
}


def scenario_names(spec: str) -> list[str]:
    names = ROBUST_SETS.get(spec) or [n.strip() for n in spec.split(",") if n.strip()]
    bad = [n for n in names if n not in CONDITIONS]
    if bad:
        raise ValueError(f"unknown conditions {bad} (sets: {', '.join(ROBUST_SETS)})")
    return names


def scenario_jobs(cand: Candidate, event: dict, env: dict, names: list[str], seeds: int) -> list[dict]:
    """The runs of one candidate over the named conditions (stochastic ones `seeds` times)."""
    return make_jobs([cand], [event], [env], {n: CONDITIONS[n] for n in names}, seeds)


def scenario_cost(rows: list[dict], objective: str = "mean") -> dict:
    """Aggregate of one candidate's runs: cost (mean or cvar20 of the run costs), DNFs, cones, the nominal run."""
    rows = [r for r in rows if r.get("status") != "n/a"]
    costs = [r["cost"] for r in rows]
    if objective == "mean":
        cost = float(np.mean(costs))
    elif objective.startswith("cvar"):
        cost = cvar(costs, float(objective[4:] or 20) / 100.0)
    else:
        raise ValueError(f"objective must be mean or cvar<percent>: {objective}")
    nom = next((r for r in rows if r["condition"] == "nominal"), rows[0])
    return {"cost": round(cost, 4), "mean": round(float(np.mean(costs)), 4), "cvar20": round(cvar(costs), 4),
            "dnf": sum(r["status"] != "ok" for r in rows), "cones": sum(r.get("cones", 0) for r in rows),
            "runs": len(rows), "nominal": nom}


def _progress(i: int, n: int, r: dict, t0: float) -> None:
    if r.get("status") == "n/a":
        return
    c = r.get("cost")
    print(f"  [{i}/{n} {time.time() - t0:6.0f}s] {r['candidate']:14s} {r['event']:28s} {r['condition']:28s} "
          f"s{r['seed']} {r['status']:3s} {c if c is not None else '-':>9} cones {r.get('cones', '-')} "
          f"{r.get('reason', '') if r['status'] != 'ok' else ''}", flush=True)


def cvar(costs: list[float], frac: float = 0.2) -> float | None:
    if not costs:
        return None
    k = max(1, math.ceil(frac * len(costs)))
    return float(np.mean(sorted(costs)[-k:]))


def _stats(rows: list[dict]) -> dict:
    rows = [r for r in rows if r.get("status") != "n/a"]
    if not rows:
        return {}
    costs = [r["cost"] for r in rows]
    ok = [r for r in rows if r["status"] == "ok"]
    out = {"n": len(rows), "dnf": len(rows) - len(ok), "dnf_rate": round((len(rows) - len(ok)) / len(rows), 3),
           "mean": round(float(np.mean(costs)), 4), "worst": round(max(costs), 4), "cvar20": round(cvar(costs), 4),
           "ok_mean": round(float(np.mean([r["cost"] for r in ok])), 4) if ok else None,
           "ok_worst": round(max(r["cost"] for r in ok), 4) if ok else None,
           "cones_mean": round(float(np.mean([r.get("cones", 0) for r in rows])), 3),
           "reasons": sorted({r.get("reason", "") for r in rows if r["status"] != "ok"})}
    maps = [r["map"] for r in rows if r.get("map")]
    if maps:
        for k in ("c_err_m", "r_path_err_m", "heading_err_deg", "lat_err_finish_m"):
            v = [abs(m[k]) for m in maps if k in m]
            if v:
                out[f"map_{k}_mean"] = round(float(np.mean(v)), 4)
    locs = [r["loc"] for r in rows if r.get("loc")]
    if locs:
        out["loc_pos_rms_m"] = round(float(np.mean([x["pos_rms_m"] for x in locs])), 4)
        out["loc_est_rms_m"] = round(float(np.mean([x.get("est_pos_rms_m", 0.0) for x in locs])), 4)
    return out


def summarize(rows: list[dict], cond_order: list[str]) -> dict:
    """{(event, env): {candidate: {"overall", "groups": {g: stats}, "conditions": {c: stats}}}} as nested dicts."""
    out: dict = {}
    for r in rows:
        out.setdefault(r["event"], {}).setdefault(r["env"], {}).setdefault(r["candidate"], []).append(r)
    for ev, by_env in out.items():
        for envn, by_c in by_env.items():
            for cn, rs in by_c.items():
                conds = {}
                for c in cond_order:
                    cr = [r for r in rs if r["condition"] == c]
                    if cr:
                        conds[c] = _stats(cr)
                groups = {}
                for g in GROUP_ORDER:
                    gr = [r for r in rs if r.get("group") == g]
                    if gr:
                        groups[g] = _stats(gr)
                by_c[cn] = {"overall": _stats(rs), "groups": groups, "conditions": conds}
    return out


# ----------------------------------------------------------------------------------------------- report
def _fmt(s: dict | None, key: str = "mean") -> str:
    if not s:
        return "-"
    v = s.get(key)
    if v is None:
        return "-"
    txt = f"{v:.3f}" if v < 1000 else f"{v:.0f}"
    if s.get("dnf"):
        txt += f" ({s['dnf']}/{s['n']} DNF)"
    return txt


def report_md(result: dict, title: str = "Benchmark") -> str:
    meta, summ = result["meta"], result["summary"]
    L = [f"# {title}", "", f"- Created {meta['created']}, {len(result['rows'])} runs, {meta['wall_s']} s wall, "
         f"seeds per stochastic condition: {meta['seeds']}",
         "- Cost: the event's own score (time + cone penalties); DNF = 1000 + 1000 x (share not driven), "
         f"no course from the map = {DNF_NO_COURSE:g}. CVaR20 = mean of the worst 20 % of runs.", ""]
    L.append("## Candidates\n")
    L.append("| name | driver | transitions | estimator | params |")
    L.append("| --- | --- | --- | --- | --- |")
    for c in meta["candidates"]:
        e = estimator_config(c.get("estimator"))
        el = (e.label + (f" (delay {c['est_delay']} f)" if c.get("est_delay") is not None else "")) if e else "-"
        L.append(f"| {c['name']} | {c['driver']} | {c['transitions']} | {el} | "
                 f"{c['source'] or '-'} |")
    L.append("")
    for ev, by_env in summ.items():
        for envn, by_c in by_env.items():
            cands = list(by_c)
            L.append(f"## {ev} / {envn}\n")
            L.append("| candidate | nominal | mean | worst | DNF rate | CVaR20 | mean (finished) | cones/run |")
            L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
            for cn in cands:
                s = by_c[cn]
                o, nom = s["overall"], s["conditions"].get("nominal")
                L.append(f"| {cn} | {_fmt(nom)} | {_fmt(o)} | {_fmt(o, 'worst')} | {o['dnf_rate'] * 100:.0f} % | "
                         f"{_fmt(o, 'cvar20')} | {_fmt(o, 'ok_mean')} | {o['cones_mean']:.2f} |")
            L.append("")
            L.append("Per group (mean cost; DNF count):\n")
            L.append("| group | " + " | ".join(cands) + " |")
            L.append("| --- |" + " --- |" * len(cands))
            for g in GROUP_ORDER:
                if any(g in by_c[c]["groups"] for c in cands):
                    L.append(f"| {g} | " + " | ".join(_fmt(by_c[c]["groups"].get(g)) for c in cands) + " |")
            L.append("")
            L.append("Per condition (mean cost over seeds; DNF count; mean cones):\n")
            L.append("| condition | " + " | ".join(cands) + " |")
            L.append("| --- |" + " --- |" * len(cands))
            conds = [c for c in meta["conditions"] if any(c in by_c[x]["conditions"] for x in cands)]
            for c in conds:
                cells = []
                for x in cands:
                    s = by_c[x]["conditions"].get(c)
                    cells.append("-" if not s else f"{_fmt(s)} c{s['cones_mean']:.1f}")
                L.append(f"| {c} | " + " | ".join(cells) + " |")
            L.append("")
            # map / localization diagnostics (candidate independent up to the path it drives)
            diag = []
            for c in conds:
                s = by_c[cands[0]]["conditions"].get(c, {})
                keys = [k for k in s if k.startswith("map_") or k.startswith("loc_")]
                if keys:
                    diag.append(f"| {c} | " + ", ".join(f"{k.replace('map_', '').replace('_mean', '')} "
                                                       f"{s[k]:.3f}" for k in keys) + " |")
            if diag:
                L.append(f"Map / localization errors ({cands[0]}'s runs, mean of |error|):\n")
                L.append("| condition | errors |")
                L.append("| --- | --- |")
                L.extend(diag)
                L.append("")
            reasons = {cn: by_c[cn]["overall"].get("reasons") for cn in cands if by_c[cn]["overall"].get("reasons")}
            if reasons:
                L.append("DNF reasons: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in reasons.items()))
                L.append("")
    return "\n".join(L)


def write_outputs(result: dict, out_dir: Path, title: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    (out_dir / "REPORT.md").write_text(report_md(result, title), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", action="append", default=[], help="candidate: name=..,driver=..,params=<json>,"
                    "transitions=..,events=skidpad+accel (repeat)")
    ap.add_argument("--candidates", default="", help="JSON file with a list of candidate dicts")
    ap.add_argument("--event", action="append", default=[], help="skidpad:<track>:<fs|ksae|laps4>, "
                    "accel:<track>, circuit:<track> (repeat)")
    ap.add_argument("--env", action="append", default=[], help="dyn:<model.json> or kinematic (repeat)")
    ap.add_argument("--suite", default="smoke", help=f"condition suite: {', '.join(SUITES)}")
    ap.add_argument("--only", default="", help="comma-separated condition names instead of the suite")
    ap.add_argument("--conditions", default="", help="JSON file with extra conditions {name: {...}} (added to "
                    "the suite)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0, help="first seed (fresh noise for a candidate tuned on 0..k-1)")
    ap.add_argument("--workers", type=int, default=4, help=f"processes (at most {MAX_WORKERS})")
    ap.add_argument("--out", default="", help="output directory (default bridge/recordings/bench/<time>)")
    ap.add_argument("--title", default="")
    ap.add_argument("--list", action="store_true", help="print the suites and conditions and exit")
    args = ap.parse_args(argv)
    below_normal()

    if args.list:
        for s, cs in SUITES.items():
            print(f"{s}: {', '.join(cs)}")
        for c, d in CONDITIONS.items():
            print(f"  {c}: {d}")
        return 0
    cands = [Candidate.from_spec(c) for c in args.cand]
    if args.candidates:
        cands += [Candidate.from_spec(c) for c in json.loads(Path(args.candidates).read_text(encoding="utf-8"))]
    if not cands:
        ap.error("no candidates (--cand / --candidates)")
    allc = dict(CONDITIONS)
    if args.conditions:
        extra = json.loads(Path(args.conditions).read_text(encoding="utf-8"))
        allc.update(extra)
    if args.only:
        names = [n.strip() for n in args.only.split(",") if n.strip()]
    else:
        if args.suite not in SUITES:
            ap.error(f"unknown suite {args.suite}")
        names = list(SUITES[args.suite]) + ([n for n in extra if n not in SUITES[args.suite]]
                                            if args.conditions else [])
    bad = [n for n in names if n not in allc]
    if bad:
        ap.error(f"unknown conditions: {bad}")
    conditions = {n: allc[n] for n in names}
    events = [parse_event(e) for e in (args.event or ["skidpad:skidpad_std:ksae"])]
    envs = [parse_env(e) for e in (args.env or ["dyn"])]
    result = run_bench(cands, events, envs, conditions, seeds=args.seeds, workers=args.workers, seed0=args.seed0)
    out = Path(args.out) if args.out else REPO / "bridge" / "recordings" / "bench" / dt.datetime.now().strftime(
        "%Y%m%d_%H%M%S")
    write_outputs(result, out, args.title or f"Benchmark: {args.suite if not args.only else 'custom'}")
    print(report_md(result, args.title or "Benchmark"))
    print(f"\nwritten to {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
