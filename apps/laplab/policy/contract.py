"""The driving policy's inputs and outputs in one place: contract `ac-drive-policy`, docs/09_policy_contract.md.
Change that document first, then this file, and bump CONTRACT_VERSION on ANY change of the observation, the
action, the timing or the ONNX interface (a model with another version is rejected, never adapted).
Loadable versions: SUPPORTED_VERSIONS (v1: 74 inputs, no steering slew limit; v2: v1 + the policy-side steering
slew limit act_steer_rate from the vehicle profile, docs/09 section 11; v3: v2 + the measured (applied) steering and
its rate as inputs 74-75, docs/09 section 12; v4: v3 + the wheel slip ratios and a short history of the ego state as
inputs 76-91, docs/09 section 13). A v1/v2 model gets the first 74 inputs, a v3 model the first 76
(obs_size(version)). A
deployment that states the version or the slew limit it runs (expect_version / expect_steer_rate) refuses a model
that differs.

    hist = ObsHistory(event="skidpad")
    seen = est.update(obs)                          # ALWAYS the estimator output (train = deploy)
    x = build_obs(seen, path, corridor, hist)       # float32[OBS_SIZE] (v3), once per frame; version=2: [74]
    cmd = action_to_command(policy(x), seen.gear, vehicle)
    hist.push(command_to_action(executed_cmd))      # the EXECUTED command (shadow mode: the other driver's)
    est.commit(executed_cmd)

Observation (raw physical units; the model normalizes inside its graph with the mean/std in its metadata):
  0-4   ego: vx, vy (m/s, body frame, as Obs), r (rad/s), ax, ay (m/s^2, body frame, from the history filter)
  5-10  last 3 executed actions, newest first: steer_1, long_1, steer_2, long_2, steer_3, long_3
  11-.. path preview at PREVIEW_M (m ahead of the car's projection on the path), per point:
        e_y (m, path point in the car frame, + = left of the car), e_psi (rad, path heading - car yaw),
        kappa (1/m, + = left), w_left, w_right (m, path to the left / right corridor edge, positive inside)
  71-73 event one-hot (EVENTS)
  74    v3: steer_meas, the applied steering in command units (Obs.steer_meas: the steering encoder; missing: the
        last executed steer, counted in hist.meas_missing)
  75    v3: steer_meas_rate (1/s), its frame difference (no low-pass)
  76-79 v4: sr_fl, sr_fr, sr_rl, sr_rr, the wheel slip ratios (Obs.slip_ratio: wheel speeds against the estimated
        speed; the car: slipmeas.py; missing: 0, counted in hist.sr_missing)
  80-91 v4: vy, r, ax, ay of HIST_LAGS frames ago (6, 12, 24: 0.1, 0.2, 0.4 s; before the start: the oldest frame)
The car's reference point is the Obs pose (base_link: rear-axle ground point).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

CONTRACT = "ac-drive-policy"
CONTRACT_VERSION = 4
SUPPORTED_VERSIONS = (1, 2, 3, 4)           # metadata / datasets of these versions load; exports write CONTRACT_VERSION
DT = 1.0 / 60.0                       # one decision per sim frame

# ---------------------------------------------------------------------------------------------- observation
EGO_NAMES = ("vx", "vy", "r", "ax", "ay")
N_HIST = 3
HIST_NAMES = tuple(f"{a}_{k}" for k in range(1, N_HIST + 1) for a in ("steer", "long"))
PREVIEW_M = (0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 19.0, 25.0, 32.0, 40.0)
PREVIEW_FEATURES = ("e_y", "e_psi", "kappa", "w_left", "w_right")
EVENTS = ("circuit", "skidpad", "accel")
EVENT_ALIASES = {"launch": "accel", "endurance": "circuit", "trackdrive": "circuit", "autocross": "circuit"}

OBS_EGO_AT = 0
OBS_HIST_AT = OBS_EGO_AT + len(EGO_NAMES)
OBS_PREVIEW_AT = OBS_HIST_AT + len(HIST_NAMES)
OBS_EVENT_AT = OBS_PREVIEW_AT + len(PREVIEW_M) * len(PREVIEW_FEATURES)
OBS_MEAS_AT = OBS_EVENT_AT + len(EVENTS)          # v3 inputs start here (= the v1/v2 size)
MEAS_NAMES = ("steer_meas", "steer_meas_rate")
OBS_V4_AT = OBS_MEAS_AT + len(MEAS_NAMES)        # v4 inputs start here (= the v3 size)
SR_NAMES = ("sr_fl", "sr_fr", "sr_rl", "sr_rr")
HIST_LAGS = (6, 12, 24)                           # frames ago of the ego history (0.1, 0.2, 0.4 s)
EGO_HIST_FEATURES = ("vy", "r", "ax", "ay")
EGO_HIST_NAMES = tuple(f"{f}@-{k}" for k in HIST_LAGS for f in EGO_HIST_FEATURES)
OBS_SIZE = OBS_V4_AT + len(SR_NAMES) + len(EGO_HIST_NAMES)
OBS_NAMES_V2 = (EGO_NAMES + HIST_NAMES
                + tuple(f"{f}@{d:g}" for d in PREVIEW_M for f in PREVIEW_FEATURES)
                + tuple(f"event_{e}" for e in EVENTS))
OBS_NAMES_V3 = OBS_NAMES_V2 + MEAS_NAMES
OBS_NAMES = OBS_NAMES_V3 + SR_NAMES + EGO_HIST_NAMES
assert len(OBS_NAMES_V2) == OBS_MEAS_AT == 74 and len(OBS_NAMES_V3) == OBS_V4_AT == 76
assert len(OBS_NAMES) == OBS_SIZE == 92

# clipping of the raw values (non-finite inputs become 0 first)
CLIP = {"vx": (-10.0, 60.0), "vy": (-20.0, 20.0), "r": (-5.0, 5.0), "ax": (-40.0, 40.0), "ay": (-40.0, 40.0),
        "e_y": (-25.0, 25.0), "kappa": (-0.5, 0.5), "w": (-10.0, 10.0)}
CLIP_V3 = {"steer_meas": (-1.0, 1.0), "steer_meas_rate": (-20.0, 20.0)}      # in the v3 layout hash only
CLIP_V4 = {"sr": (-1.0, 1.0)}                     # in the v4 layout hash only (the history uses CLIP's)
ACC_TAU_S = 0.05                      # low-pass of the velocity derivatives behind ax / ay
FRAME_GAP_MAX = 12                    # a longer gap between frames (s > 0.2) restarts the derivative filter

# ---------------------------------------------------------------------------------------------- action
ACT_NAMES = ("steer", "long")         # steer + left; long > 0 throttle, < 0 brake; both in [-1, 1]
ACT_SIZE = len(ACT_NAMES)
# v2: the driver moves the steering at most act_steer_rate x DT (normalized steer per frame) from the steering it
# EXECUTED last frame (the newest action-history entry; the history holds the limited command). 0: no limit.
# The labels stay the teacher's absolute steering; long is not limited.
ACT_STEER_RATE_KEY = "act_steer_rate"

# ---------------------------------------------------------------------------------------------- ONNX
ONNX_OBS = "obs"                      # float32 [N, OBS_SIZE], raw (normalization is inside the graph)
ONNX_ACT = "act"                      # float32 [N, ACT_SIZE]
ONNX_OPSET = 17
OBS_SOURCE_PREFIX = "estimator:"


def obs_size(version: int = CONTRACT_VERSION) -> int:
    """Number of observation inputs of a contract version (v1/v2: 74, v3: 76, v4: 92)."""
    v = int(version)
    return OBS_SIZE if v >= 4 else OBS_V4_AT if v == 3 else OBS_MEAS_AT


def obs_names(version: int = CONTRACT_VERSION) -> tuple:
    v = int(version)
    return OBS_NAMES if v >= 4 else OBS_NAMES_V3 if v == 3 else OBS_NAMES_V2


def obs_layout_hash(version: int = CONTRACT_VERSION) -> str:
    """Fingerprint of a version's layout (names, preview spacing, events, dt): catches a layout change made without
    a version bump. v1/v2 keep their old value."""
    parts = [",".join(obs_names(version)), ",".join(ACT_NAMES), f"{DT:.9f}", f"{ACC_TAU_S:g}",
             json.dumps(CLIP, sort_keys=True)]
    if int(version) >= 3:
        parts.append(json.dumps(CLIP_V3, sort_keys=True))
    if int(version) >= 4:
        parts.append(json.dumps({"clip": CLIP_V4, "lags": HIST_LAGS}, sort_keys=True))
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------------------------- history
@dataclass
class ObsHistory:
    """What build_obs needs from earlier frames: the event, the projection hint, the derivative filter and the
    last executed actions. One per episode (reset() at the start)."""
    event: str = "circuit"
    hint: int | None = None
    prev_t: float | None = None
    prev_v: tuple[float, float] | None = None
    dv: tuple[float, float] = (0.0, 0.0)
    actions: list = field(default_factory=lambda: [(0.0, 0.0)] * N_HIST)
    s: float = 0.0                    # last projection (arc length on the path), for logs
    prev_meas: float | None = None    # v3: last steer_meas and its rate
    meas_rate: float = 0.0
    meas_missing: int = 0             # frames without Obs.steer_meas (the last executed steer was used)
    ego: list = field(default_factory=list)   # v4: (vy, r, ax, ay) per new frame, newest last (HIST_LAGS[-1] + 1)
    sr_missing: int = 0               # v4: frames without Obs.slip_ratio (zeros were used)

    def reset(self) -> None:
        self.hint, self.prev_t, self.prev_v, self.dv, self.s = None, None, None, (0.0, 0.0), 0.0
        self.actions = [(0.0, 0.0)] * N_HIST
        self.prev_meas, self.meas_rate, self.meas_missing = None, 0.0, 0
        self.ego, self.sr_missing = [], 0

    def push(self, act) -> None:
        """Record the action that was EXECUTED this frame ([steer, long] or a Command)."""
        if hasattr(act, "steer"):
            act = command_to_action(act)
        a = (_clip(_fin(float(act[0])), -1.0, 1.0), _clip(_fin(float(act[1])), -1.0, 1.0))
        self.actions = [a] + self.actions[:N_HIST - 1]


def event_index(event: str) -> int:
    e = EVENT_ALIASES.get(str(event).lower(), str(event).lower())
    if e not in EVENTS:
        raise ValueError(f"unknown event '{event}' (have {', '.join(EVENTS)})")
    return EVENTS.index(e)


# ---------------------------------------------------------------------------------------------- builder
def _fin(v: float) -> float:
    return v if math.isfinite(v) else 0.0


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def sample_path(path, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """x, y, heading, curvature of the path at arc lengths s (vectorized). Closed tracks wrap around; an open
    route (closed = False) continues straight beyond its end and is clamped at its start."""
    xy, ps, sl, n = path.xy, path.s, path.seg_len, path.n
    closed = bool(getattr(path, "closed", True))
    s = np.asarray(s, dtype=float)
    if closed:
        sw = np.mod(s, path.length)
        i = np.clip(np.searchsorted(ps, sw, side="right") - 1, 0, n - 1)
        j = (i + 1) % n
        t = (sw - ps[i]) / sl[i]
        beyond = np.zeros_like(sw)
    else:
        sw = np.clip(s, 0.0, path.length)
        i = np.clip(np.searchsorted(ps, sw, side="right") - 1, 0, n - 2)
        j = i + 1
        t = np.clip((sw - ps[i]) / sl[i], 0.0, 1.0)
        beyond = np.maximum(s - path.length, 0.0)
    p = xy[i] + t[:, None] * (xy[j] - xy[i])
    if not closed:
        p = p + beyond[:, None] * path.seg_dir[-1]
    k = path.curvature[i] + t * (path.curvature[j] - path.curvature[i])
    return p[:, 0], p[:, 1], path.seg_heading[i], k


def corridor_widths(corridor, path, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distances from the path to the left and right corridor edges at s (positive inside).
    corridor: course.corridor(path) -> Corridor(s, left, right) (metres from the path, + = left); None: the
    path's own width_l / width_r (a Track's corridor; open routes carry a 50 m placeholder, clipped to 10 m)."""
    closed = bool(getattr(path, "closed", True))
    s = np.asarray(s, dtype=float)
    if corridor is None:
        cs, left, right = path.s, path.width_l, -np.asarray(path.width_r)
    else:
        cs, left, right = np.asarray(corridor.s), np.asarray(corridor.left), np.asarray(corridor.right)
    if closed:
        sq = np.mod(s, path.length)
        wl = np.interp(sq, cs, left, period=path.length)
        wr = -np.interp(sq, cs, right, period=path.length)
    else:
        wl = np.interp(s, cs, left)
        wr = -np.interp(s, cs, right)
    lo, hi = CLIP["w"]
    return np.clip(wl, lo, hi), np.clip(wr, lo, hi)


_PREVIEW = np.array(PREVIEW_M)


def build_obs(seen, path, corridor, hist: ObsHistory, version: int = CONTRACT_VERSION) -> np.ndarray:
    """The observation of this frame (float32[obs_size(version)]). seen: the estimator's Obs (only t, x, y, yaw, vx,
    vy, yaw_rate, steer_meas and, v4, slip_ratio are read: no gear, rpm or stamp, so DynEnv and the game give the
    same vector). Updates hist (projection hint, derivative filter, steering measurement, ego history): call exactly
    once per frame. A v1/v2 vector is the first 74 values of the v4 one, a v3 vector the first 76."""
    x, y, yaw = _fin(float(seen.x)), _fin(float(seen.y)), _fin(float(seen.yaw))
    vx, vy, r = _fin(float(seen.vx)), _fin(float(seen.vy)), _fin(float(seen.yaw_rate))
    t = _fin(float(seen.t))

    # accelerations: low-passed body-velocity derivative + the rotating-frame term; frame-count based dt
    frames = 0
    if hist.prev_t is not None:
        frames = int(round((t - hist.prev_t) / DT))
    if hist.prev_v is not None and 1 <= frames <= FRAME_GAP_MAX:
        h = frames * DT
        a = h / (ACC_TAU_S + h)
        dvx = (vx - hist.prev_v[0]) / h
        dvy = (vy - hist.prev_v[1]) / h
        hist.dv = (hist.dv[0] + a * (dvx - hist.dv[0]), hist.dv[1] + a * (dvy - hist.dv[1]))
    elif frames != 0 or hist.prev_v is None:
        hist.dv = (0.0, 0.0)
    # v3: measured steering (the last executed steer when not measured) and its frame difference
    sm = getattr(seen, "steer_meas", None)
    sm = None if sm is None else float(sm)
    if sm is None or not math.isfinite(sm):
        sm = float(hist.actions[0][0])
        hist.meas_missing += 1
    sm = _clip(sm, *CLIP_V3["steer_meas"])
    if hist.prev_meas is not None and 1 <= frames <= FRAME_GAP_MAX:
        hist.meas_rate = (sm - hist.prev_meas) / (frames * DT)
    elif frames != 0 or hist.prev_meas is None:
        hist.meas_rate = 0.0
    if frames != 0 or hist.prev_meas is None:
        hist.prev_meas = sm
    if frames != 0 or hist.prev_v is None:      # a repeated frame (same t) keeps the filter state
        hist.prev_t, hist.prev_v = t, (vx, vy)
    ax = hist.dv[0] - r * vy
    ay = hist.dv[1] + r * vx

    out = np.zeros(OBS_SIZE, dtype=np.float64)
    ego = (_clip(vy, *CLIP["vy"]), _clip(r, *CLIP["r"]), _clip(ax, *CLIP["ax"]), _clip(ay, *CLIP["ay"]))
    out[OBS_EGO_AT:OBS_HIST_AT] = [_clip(vx, *CLIP["vx"]), *ego]
    out[OBS_HIST_AT:OBS_PREVIEW_AT] = [v for a in hist.actions for v in a]

    pr = path.project(x, y, hist.hint)
    hist.hint, hist.s = pr.index, pr.s
    sq = pr.s + _PREVIEW
    px, py, ph, pk = sample_path(path, sq)
    c, s_ = math.cos(yaw), math.sin(yaw)
    e_y = np.clip(-s_ * (px - x) + c * (py - y), *CLIP["e_y"])
    e_psi = _wrap(ph - yaw)
    wl, wr = corridor_widths(corridor, path, sq)
    pv = np.stack([e_y, e_psi, np.clip(pk, *CLIP["kappa"]), wl, wr], axis=1)
    out[OBS_PREVIEW_AT:OBS_EVENT_AT] = pv.reshape(-1)
    out[OBS_EVENT_AT + event_index(hist.event)] = 1.0
    out[OBS_MEAS_AT:OBS_V4_AT] = [sm, _clip(hist.meas_rate, *CLIP_V3["steer_meas_rate"])]
    # v4: wheel slip ratios (wheel speeds; FL, FR, RL, RR) and the ego history (a repeated frame adds no entry)
    sr = getattr(seen, "slip_ratio", None)
    sr = [float(v) for v in sr][:4] if sr is not None else []
    if len(sr) < 4:
        hist.sr_missing += 1
        sr = [0.0] * 4
    out[OBS_V4_AT:OBS_V4_AT + 4] = [_clip(_fin(v), *CLIP_V4["sr"]) for v in sr]
    if frames != 0 or not hist.ego:
        hist.ego.append(ego)
        del hist.ego[:-(HIST_LAGS[-1] + 1)]
    else:
        hist.ego[-1] = ego
    eh = [hist.ego[max(0, len(hist.ego) - 1 - k)] for k in HIST_LAGS]
    out[OBS_V4_AT + 4:] = [v for e in eh for v in e]
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out[:obs_size(version)].astype(np.float32)


# ---------------------------------------------------------------------------------------------- action <-> Command
def slew_steer(steer: float, prev_steer: float, rate: float, dt: float = DT) -> float:
    """The steering after the v2 slew limit (rate in normalized steer / s; <= 0 or non-finite: no limit)."""
    st = _clip(_fin(float(steer)), -1.0, 1.0)
    if rate > 0.0 and math.isfinite(rate):
        step = rate * dt
        st = _clip(st, float(prev_steer) - step, float(prev_steer) + step)
    return _clip(st, -1.0, 1.0)


def command_to_action(cmd) -> np.ndarray:
    """[steer, long] of a Command: long = throttle - brake (clipped)."""
    st = _clip(_fin(float(cmd.steer)), -1.0, 1.0)
    lg = _clip(_fin(float(cmd.throttle)) - _fin(float(cmd.brake)), -1.0, 1.0)
    return np.array([st, lg], dtype=np.float32)


def action_to_command(act, gear_now: int = 1, vehicle=None, rpm: float = 0.0):
    """Command for an action [steer, long]: long >= 0 is throttle, < 0 brake; gear as PathDriver (first gear
    from neutral when asked to move; up/down shifts by rpm when the vehicle shifts automatically)."""
    from driver import Command
    st = _clip(_fin(float(act[0])), -1.0, 1.0)
    lg = _clip(_fin(float(act[1])), -1.0, 1.0)
    thr, brk = (lg, 0.0) if lg >= 0.0 else (0.0, -lg)
    gear = -2
    if vehicle is not None and getattr(vehicle, "auto_shift", False) and vehicle.gear_count > 1 and gear_now >= 1:
        if gear_now < vehicle.gear_count and rpm >= vehicle.shift_up_rpm:
            gear = gear_now + 1
        elif gear_now > 1 and 100.0 < rpm <= vehicle.shift_down_rpm:
            gear = gear_now - 1
    if gear_now <= 0 and thr > 0.05:
        gear = 1
    return Command(steer=st, throttle=thr, brake=brk, gear=gear)


# ---------------------------------------------------------------------------------------------- metadata
REQUIRED_META = ("contract", "contract_version", "obs_size", "act_size", "dt", "preview_m", "events",
                 "obs_layout", "obs_source", "obs_norm", "obs_mean", "obs_std")


class ContractError(ValueError):
    """A model or dataset that does not match this contract version (the reasons are in .problems)."""

    def __init__(self, problems: list[str], what: str = "model"):
        self.problems = list(problems)
        super().__init__(f"{what} rejected ({CONTRACT} v{CONTRACT_VERSION}): " + "; ".join(self.problems))


def obs_source(estimator_spec) -> str:
    """'estimator:<spec>' for an estimator spec string as estimator.estimator_config parses it ('st',
    'st+filt', ...); 'estimator:none' for none. The spec is kept as given so that it can be rebuilt."""
    from estimator import estimator_config
    if estimator_spec is None or str(estimator_spec).strip().lower() in ("", "none"):
        return OBS_SOURCE_PREFIX + "none"
    if not isinstance(estimator_spec, str):
        raise ValueError("obs_source needs the estimator spec as a string (e.g. 'st+filt')")
    estimator_config(estimator_spec)             # fail early on a bad spec
    return OBS_SOURCE_PREFIX + estimator_spec.strip()


def onnx_metadata(source: str, mean, std, extra: dict | None = None, act_steer_rate: float = 0.0,
                  version: int = CONTRACT_VERSION) -> dict[str, str]:
    """metadata_props of an exported model (all strings). source: obs_source(...). act_steer_rate: the v2 steering
    slew limit (normalized steer / s, 0: none; from the vehicle profile, actuator.steer_rate). version=1 writes a
    v1 model (no slew limit; kept for tests and comparisons)."""
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"contract version {version} not in {SUPPORTED_VERSIONS}")
    n_obs = obs_size(version)
    mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    std = np.asarray(std, dtype=np.float64).reshape(-1)
    if mean.shape != (n_obs,) or std.shape != (n_obs,):
        raise ValueError(f"mean/std must have {n_obs} values (v{version})")
    if not source.startswith(OBS_SOURCE_PREFIX):
        raise ValueError(f"obs_source must start with '{OBS_SOURCE_PREFIX}' (the observation is the estimator's)")
    m = {"contract": CONTRACT, "contract_version": str(version), "obs_size": str(n_obs),
         "act_size": str(ACT_SIZE), "act_names": ",".join(ACT_NAMES), "dt": f"{DT:.9f}",
         "preview_m": ",".join(f"{d:g}" for d in PREVIEW_M), "events": ",".join(EVENTS),
         "obs_layout": obs_layout_hash(version), "obs_source": source, "obs_norm": "in_graph",
         "obs_mean": json.dumps([float(f"{v:.7g}") for v in mean]),
         "obs_std": json.dumps([float(f"{v:.7g}") for v in std])}
    if version >= 2:
        r = float(act_steer_rate)
        if not (math.isfinite(r) and r >= 0.0):
            raise ValueError(f"act_steer_rate must be finite and >= 0 (0: no limit), got {act_steer_rate}")
        m[ACT_STEER_RATE_KEY] = f"{r:.6g}"
    elif act_steer_rate:
        raise ValueError("a v1 model has no steering slew limit")
    for k, v in (extra or {}).items():
        if k in m:
            raise ValueError(f"extra metadata key '{k}' is a contract key")
        m[str(k)] = str(v)
    return m


def version_of(meta: dict) -> int:
    """The model's contract version (0 when missing or not a number)."""
    try:
        return int(meta.get("contract_version", "0"))
    except (TypeError, ValueError):
        return 0


def act_steer_rate_of(meta: dict) -> float:
    """The model's steering slew limit (normalized steer / s); 0 for none and for v1 models."""
    if version_of(meta) < 2:
        return 0.0
    return float(meta[ACT_STEER_RATE_KEY])


def metadata_problems(meta: dict, expect_version: int | None = None,
                      expect_steer_rate: float | None = None) -> list[str]:
    """Why a model's metadata does not match this contract (empty: it matches). expect_version: the version the
    deployment runs (another one is refused); expect_steer_rate: the deploying car's slew limit (normalized steer
    / s from its vehicle profile; 0 or inf: none): a model with another limit is refused, a v1 model too when the
    car has one."""
    p = []
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        p.append(f"missing keys {missing}")
    if meta.get("contract", CONTRACT) != CONTRACT:
        p.append(f"contract '{meta.get('contract')}' != '{CONTRACT}'")
    ver = version_of(meta)
    if "contract_version" in meta and ver not in SUPPORTED_VERSIONS:
        p.append(f"contract_version {meta.get('contract_version')} not in {SUPPORTED_VERSIONS}")
    if expect_version is not None and "contract_version" in meta and ver != int(expect_version):
        p.append(f"contract_version {meta.get('contract_version')} != expected {int(expect_version)}")
    rate = None
    if ver >= 2:
        if ACT_STEER_RATE_KEY not in meta:
            p.append(f"v{ver} model without {ACT_STEER_RATE_KEY}")
        else:
            try:
                rate = float(meta[ACT_STEER_RATE_KEY])
                if not (math.isfinite(rate) and rate >= 0.0):
                    p.append(f"{ACT_STEER_RATE_KEY} {meta[ACT_STEER_RATE_KEY]} is not finite >= 0")
                    rate = None
            except ValueError:
                p.append(f"{ACT_STEER_RATE_KEY} '{meta[ACT_STEER_RATE_KEY]}' is not a number")
    elif ver == 1:
        rate = 0.0
    if expect_steer_rate is not None and rate is not None:
        want = float(expect_steer_rate)
        want = 0.0 if not math.isfinite(want) or want <= 0.0 else want
        if abs(rate - want) > 1e-3 * max(1.0, want):
            p.append(f"steering slew limit {rate:g} /s (v{ver}) != the car's {want:g} /s")
    vl = ver if ver in SUPPORTED_VERSIONS else CONTRACT_VERSION       # the layout this model claims
    n_obs = obs_size(vl)
    for k, want in (("obs_size", n_obs), ("act_size", ACT_SIZE)):
        if k in meta and meta[k] != str(want):
            p.append(f"{k} {meta[k]} != {want}")
    if "dt" in meta:
        try:
            if abs(float(meta["dt"]) - DT) > 1e-6:
                p.append(f"dt {meta['dt']} != {DT:.9f}")
        except ValueError:
            p.append(f"dt '{meta['dt']}' is not a number")
    if "preview_m" in meta:
        try:
            pm = tuple(float(v) for v in meta["preview_m"].split(","))
        except ValueError:
            pm = ()
        if len(pm) != len(PREVIEW_M) or any(abs(a - b) > 1e-9 for a, b in zip(pm, PREVIEW_M)):
            p.append(f"preview_m '{meta['preview_m']}' != {','.join(f'{d:g}' for d in PREVIEW_M)}")
    if "events" in meta and meta["events"] != ",".join(EVENTS):
        p.append(f"events '{meta['events']}' != '{','.join(EVENTS)}'")
    if "obs_layout" in meta and meta["obs_layout"] != obs_layout_hash(vl):
        p.append(f"obs_layout {meta['obs_layout']} != {obs_layout_hash(vl)} (v{vl})")
    if "obs_source" in meta and not meta["obs_source"].startswith(OBS_SOURCE_PREFIX):
        p.append(f"obs_source '{meta['obs_source']}' is not '{OBS_SOURCE_PREFIX}<spec>'")
    if "obs_norm" in meta and meta["obs_norm"] != "in_graph":
        p.append(f"obs_norm '{meta['obs_norm']}' != 'in_graph'")
    for k in ("obs_mean", "obs_std"):
        if k in meta:
            try:
                v = json.loads(meta[k])
                if len(v) != n_obs:
                    p.append(f"{k} has {len(v)} values, not {n_obs}")
            except (ValueError, TypeError):
                p.append(f"{k} is not a JSON list")
    return p


def check_metadata(meta: dict, what: str = "model", expect_version: int | None = None,
                   expect_steer_rate: float | None = None) -> dict:
    """meta itself when it matches, else ContractError (reject on mismatch: never adapt a model)."""
    p = metadata_problems(meta, expect_version, expect_steer_rate)
    if p:
        raise ContractError(p, what)
    return meta


def read_onnx_metadata(path) -> dict[str, str]:
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    return {e.key: e.value for e in m.metadata_props}


def estimator_spec_of(meta: dict) -> str:
    """The estimator spec a model was trained with ('st', 'none', ...)."""
    return meta["obs_source"][len(OBS_SOURCE_PREFIX):]
