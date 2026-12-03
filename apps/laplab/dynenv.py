"""Data-driven lightweight vehicle simulator (planar double-track), fitted to logged game data by dynfit.py.

DynEnv has the same interface as KinematicEnv / AcRosEnv:

    obs = env.reset(x, y, yaw)   # standstill there
    obs = env.step(cmd)          # one game frame (sub-stepped inside)
    env.release(); env.close()

Model (all numpy, batch-vectorized so dynfit can roll out many start points at once):
- planar rigid body at the centre of gravity: vx, vy (body), yaw rate r; aero drag + rolling resistance;
- quasi-static wheel loads: Fz_i = fz0_i + k_ax_i ax + k_ay_i ay + k_v2_i vx^2 (regressed), ax/ay low-passed;
- tyres: normalized combined slip (sx = kappa/kappa_pk, sy = alpha/alpha_pk, s = |(sx, sy)|) with a Magic Formula
  shape per direction and power-law load sensitivity of the friction coefficient (friction ellipse);
- wheel spin: one rotational state per wheel, semi-implicit (linearized tyre stiffness) so wheelspin is stable at
  the frame rate; brakes lock a wheel when they can stop it within the sub-step;
- powertrain: front wheels each get the front-wheel torque map, the rear axle gets the rear map through a
  torque-sensitive viscous limited-slip differential; maps are bilinear tables over (throttle, speed);
- steering: applied command -> per-wheel angle (odd polynomial, Ackermann via the inner/outer asymmetry),
  dead time in frames (no rate limit observed);
- Obs.slip_ratio is the slip ratio as the game reports it: a relaxation-length lag of the wheel-speed slip
  (sim.slip_obs_relax_m; the tyre forces use the wheel-speed slip). Traction-control drivers react to it.
- optional throttle response lag (powertrain.throttle_tau_s, default 0: the fit found it hurts closed-loop
  agreement of traction-control launches).

Optional terms of format laplab-dynenv/2 (absent or zero = the /1 behaviour, bit for bit):
- steering.compliance_tau_s: the wheel angle follows the applied angle with a first-order lag while the car moves
  (full lag above steering.compliance_v_full, none at standstill): the game's wheel angle reaches ~76 % of a step
  one frame after the command is applied when driving, 100 % when standing;
- tyre_*.relax_m: lateral relaxation length; the slip angle the tyre force uses (and Obs.slip_angle_deg reports)
  follows the geometric one like d alpha/dx = (alpha_geo - alpha) / sigma;
- tyre_*.mu_y_v2: lateral friction rises with speed at constant load, mu_y * (1 + mu_y_v2 vx^2) (the reported
  wheel loads already include the downforce, see loads.k_v2; the rest is a grip-vs-speed effect);
- residual: a bounded MLP correction of (vx_dot, vy_dot, r_dot) per sub-step (ResidualMLP, numpy inference),
  weights in a separate .npz next to the model ("residual": {"file": ...}).
- thermal: a tyre temperature state per wheel (State.t_tyre, deg C) heated by the tyre's slip power and cooled
  toward the ambient temperature (faster with speed), and a friction factor of that temperature on mu_x and mu_y
  (thermal_grip(); docs/12 section 10). Block "thermal": t_amb_c, t_init_c (start value; default t_amb_c),
  heat_k_per_kj (K per kJ of slip work), cool_per_s, cool_per_s_v (extra cooling per m/s), grip_t_ref_c, grip_k1
  (per K), grip_k2 (per K^2), grip_k0 (default 1), grip_min, grip_max. thermal.enabled false (or no block) = off.

Optional plant actuator block (any format; absent or identity = unchanged, bit for bit): "actuator" (actuator.py,
docs/14): the commands go through actuator.Actuator (steering motor / pedal dynamics on the normalized commands,
load from vx and the filtered ay) before the transport delay queues. DynEnv.step only; dynfit's rollouts ignore it.

Sign conventions follow the game's logs: slip angle > 0 gives a positive (leftward) lateral force; slip ratio is
(omega R - v_long) / |v_long|. Obs x, y are the rear-axle point (base_link); Obs.vy is reported at the point the
game reports it (chassis "obs_vy_ref_m" ahead of the rear axle; the game's odom twist is not at base_link).
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from driver import Command, Obs, VehicleInfo

FORMAT = "laplab-dynenv/1"          # format of default_params() and of every model without the optional terms
FORMAT_V2 = "laplab-dynenv/2"       # hybrid / structured models (optional terms and residual block)
FORMATS = (FORMAT, FORMAT_V2)
RESIDUAL_FORMAT = "laplab-dynres/1"
G = 9.81


# ----------------------------------------------------------------------------------------------- tyre shape
def mf_b_for_peak(c: float, e: float) -> float:
    """B such that sin(C atan(B s - E (B s - atan(B s)))) peaks at s = 1."""
    c = min(max(c, 1.01), 1.99)
    target = math.tan(math.pi / (2.0 * c))
    lo, hi = 1e-4, 1e4
    for _ in range(200):  # g(B) = B - E (B - atan B) is increasing for E < 1
        mid = math.sqrt(lo * hi)
        g = mid - e * (mid - math.atan(mid))
        lo, hi = (mid, hi) if g < target else (lo, mid)
    return math.sqrt(lo * hi)


def mf_shape(s: np.ndarray, b, c, e) -> tuple[np.ndarray, np.ndarray]:
    """Normalized force f(s) (peak 1 at s = 1) and df/ds for s >= 0."""
    bs = b * s
    u = bs - e * (bs - np.arctan(bs))
    phi = np.arctan(u)
    f = np.sin(c * phi)
    du = b - e * (b - b / (1.0 + bs * bs))
    df = np.cos(c * phi) * c / (1.0 + u * u) * du
    return f, df


@dataclass
class TyreVec:
    """Tyre parameters, each a scalar or an array broadcastable against the wheel axis."""
    mu_y: np.ndarray
    mu_x: np.ndarray
    fz_ref: np.ndarray
    ls_y: np.ndarray
    ls_x: np.ndarray
    a_pk: np.ndarray      # rad
    k_pk: np.ndarray
    b_y: np.ndarray
    c_y: np.ndarray
    e_y: np.ndarray
    b_x: np.ndarray
    c_x: np.ndarray
    e_x: np.ndarray
    x_drive: np.ndarray = 1.0   # friction scale for driving slip (kappa > 0); the game's tyre is asymmetric

    @staticmethod
    def from_axle(t: dict) -> "TyreVec":
        return TyreVec(t["mu_y"], t["mu_x"], t["fz_ref"], t["ls_y"], t["ls_x"], math.radians(t["alpha_pk_deg"]),
                       t["kappa_pk"], mf_b_for_peak(t["c_y"], t["e_y"]), t["c_y"], t["e_y"],
                       mf_b_for_peak(t["c_x"], t["e_x"]), t["c_x"], t["e_x"], t.get("mu_x_drive", 1.0))


def tyre_eval(alpha, kappa, fz, grip, tv: TyreVec, grip_y=None):
    """Normalized combined slip with Magic Formula shapes and power-law load sensitivity.
    Returns wheel-frame (F_long, F_lat, dF_long/dkappa). alpha in rad (game sign: alpha > 0 -> F_lat > 0).
    grip_y: optional extra lateral friction factor (speed grip of format /2)."""
    fzp = np.maximum(fz, 1.0)
    rel = fzp / tv.fz_ref
    muy = tv.mu_y * rel ** (tv.ls_y - 1.0) * grip
    if grip_y is not None:
        muy = muy * grip_y
    mux = tv.mu_x * rel ** (tv.ls_x - 1.0) * grip * np.where(kappa > 0.0, tv.x_drive, 1.0)
    sx = kappa / tv.k_pk
    sy = alpha / tv.a_pk
    s = np.sqrt(sx * sx + sy * sy)
    small = s < 1e-6
    s_safe = np.maximum(s, 1e-6)
    fy_s, _ = mf_shape(s_safe, tv.b_y, tv.c_y, tv.e_y)
    fx_s, dfx_s = mf_shape(s_safe, tv.b_x, tv.c_x, tv.e_x)
    gx = np.where(small, tv.b_x * tv.c_x, fx_s / s_safe)   # f(s)/s, finite at s = 0
    gy = np.where(small, tv.b_y * tv.c_y, fy_s / s_safe)
    fz_pos = np.maximum(fz, 0.0)
    fl = mux * fz_pos * gx * sx
    ft = muy * fz_pos * gy * sy
    cx2 = np.where(small, 1.0, (sx / s_safe) ** 2)
    dfl = mux * fz_pos / tv.k_pk * (np.where(small, tv.b_x * tv.c_x, dfx_s) * cx2 + gx * (1.0 - cx2))
    return fl, ft, dfl


# ----------------------------------------------------------------------------------------------- defaults
def default_params() -> dict:
    """Synthetic, round-number parameters of a generic ~280 kg formula-student-like car (loads from textbook
    statics). Used by the unit tests and as dynfit's starting point; NOT fitted to any data."""
    m, L, lf, h, tw = 280.0, 1.55, 0.80, 0.30, 1.20
    lr = L - lf
    fzf, fzr = m * G * lr / (2.0 * L), m * G * lf / (2.0 * L)
    kx = m * h / (2.0 * L)                  # per wheel, N per m/s^2 of ax
    ky = m * h / tw / 2.0                   # per wheel, N per m/s^2 of ay (half per axle)
    tyre = {"mu_y": 1.5, "mu_x": 1.5, "fz_ref": 700.0, "ls_y": 0.8, "ls_x": 0.8, "alpha_pk_deg": 7.0,
            "kappa_pk": 0.10, "c_y": 1.45, "e_y": -0.5, "c_x": 1.55, "e_x": 0.0, "mu_x_drive": 1.0}
    return {
        "format": FORMAT,
        "meta": {"model": "v0", "car_id": "synthetic", "fit_date": None, "data": [], "notes": "synthetic defaults"},
        "chassis": {"mass": m, "iz": 150.0, "lf": lf, "wheelbase": L, "track_f": tw, "track_r": tw,
                    "obs_vy_ref_m": lr},
        "loads": {"fz0": [fzf, fzf, fzr, fzr], "k_ax": [-kx, -kx, kx, kx], "k_ay": [-ky, ky, -ky, ky],
                  "k_v2": [0.2, 0.2, 0.3, 0.3], "tau_s": 0.02, "fz_min": 0.0},
        "tyre_front": dict(tyre),
        "tyre_rear": dict(tyre),
        "surface_grip": 1.0,
        "steering": {"poly_fl": [math.radians(25.0), 0.0, 0.0], "delay_frames": 1},
        "powertrain": {
            "thr_knots": [0.0, 1.0],
            "v_knots": [0.0, 30.0],
            "front_wheel_nm": [[0.0, 0.0], [100.0, 100.0]],   # [thr][v], per front wheel
            "rear_axle_nm": [[0.0, 0.0], [200.0, 200.0]],     # [thr][v], whole rear axle
            "power_limit_w": 80000.0,
            "lsd_c0": 0.5, "lsd_c1": 0.05,
            "wheel_inertia_f": 0.4, "wheel_inertia_r": 0.6,
            "wheel_radius": 0.23,
            "rolling_nm": 3.0,
            "delay_frames": 1,
            "throttle_tau_s": 0.0,
        },
        "brakes": {"front_nm": 500.0, "rear_nm": 100.0},
        "aero": {"drag_n_per_v2": 0.6, "rolling_n": 30.0},
        "sim": {"dt": 1.0 / 60.0, "substeps": 5, "v_eps": 1.0, "slip_obs_relax_m": 0.0, "slip_obs_relax_v0": 0.0},
        "validation": {},
    }


def load_params(path: str | Path) -> dict:
    """Reads a model file of format /1 or /2. A relative residual file is resolved against the model's folder."""
    path = Path(path)
    p = json.loads(path.read_text(encoding="utf-8"))
    if p.get("format") not in FORMATS:
        raise ValueError(f"{path}: not a {' / '.join(FORMATS)} model file")
    res = p.get("residual")
    if isinstance(res, dict) and res.get("file") and not Path(res["file"]).is_absolute():
        res["file"] = str((path.resolve().parent / res["file"]).resolve())
    return p


def uses_v2(p: dict) -> bool:
    """True when the parameters use any of the optional terms of format /2."""
    st, tf, tr = p.get("steering", {}), p.get("tyre_front", {}), p.get("tyre_rear", {})
    res = p.get("residual")
    return bool(float(st.get("compliance_tau_s", 0.0) or 0.0) > 0.0
                or any(float(t.get(k, 0.0) or 0.0) != 0.0 for t in (tf, tr) for k in ("relax_m", "mu_y_v2"))
                or (isinstance(res, dict) and res.get("enabled", True) and (res.get("file") or res.get("weights"))))


def save_params(p: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(p, indent=1), encoding="utf-8")
    tmp.replace(path)


# ----------------------------------------------------------------------------------------------- model
class Table2:
    """Bilinear table z[thr][v] with clamped ends."""

    def __init__(self, thr_knots, v_knots, z):
        self.t = np.asarray(thr_knots, dtype=float)
        self.v = np.asarray(v_knots, dtype=float)
        self.z = np.asarray(z, dtype=float).reshape(len(self.t), len(self.v))

    def __call__(self, thr: np.ndarray, v: np.ndarray) -> np.ndarray:
        it, ft = _locate(self.t, thr)
        iv, fv = _locate(self.v, v)
        z = self.z
        return ((1 - ft) * ((1 - fv) * z[it, iv] + fv * z[it, iv + 1])
                + ft * ((1 - fv) * z[it + 1, iv] + fv * z[it + 1, iv + 1]))


def _locate(knots: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(knots) == 1:
        raise ValueError("table needs two knots per axis")
    x = np.clip(x, knots[0], knots[-1])
    i = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    f = (x - knots[i]) / (knots[i + 1] - knots[i])
    return i, f


# ----------------------------------------------------------------------------------------------- residual
RES_FEATURES = ("vx", "vy", "r", "delta_f", "thr", "brk", "alpha_f", "alpha_r", "kappa_f", "kappa_r", "ax", "ay")
RES_ODD_IN = np.array([0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1], dtype=float)   # sign flips under the left/right mirror
RES_OUTPUTS = ("vx_dot", "vy_dot", "r_dot")
RES_ODD_OUT = np.array([0, 1, 1], dtype=float)


class ResidualMLP:
    """Bounded MLP correction of the body accelerations, numpy only (no torch in the simulation workers).

    y(x) = fade(x) * 0.5 (g(x) + M g(M x)),   g(x) = cap * tanh(MLP((x - mean) / std))
    M flips the odd features / outputs (left/right mirror): y is exactly mirror symmetric. fade is 1 inside the
    training-support box [lo, hi] (per feature), falls linearly to 0 over `margin` outside it, and goes from 0 at
    |vx| <= v_off to 1 at v_on (no correction at standstill). cap <= 15 % of the channel's max acceleration."""

    def __init__(self, w: dict):
        self.Ws = [np.asarray(w[f"W{i}"], float) for i in range(int(w["n_layers"]))]
        self.bs = [np.asarray(w[f"b{i}"], float) for i in range(int(w["n_layers"]))]
        self.mean = np.asarray(w["in_mean"], float)
        self.std = np.asarray(w["in_std"], float)
        self.lo = np.asarray(w["box_lo"], float)
        self.hi = np.asarray(w["box_hi"], float)
        self.margin = np.asarray(w["box_margin"], float)
        self.cap = np.asarray(w["cap"], float)
        self.v_off = float(w.get("v_off", 1.0))
        self.v_on = float(w.get("v_on", 3.0))
        self.s_in = 1.0 - 2.0 * RES_ODD_IN
        self.s_out = 1.0 - 2.0 * RES_ODD_OUT

    @staticmethod
    def from_file(path: str | Path) -> "ResidualMLP":
        with np.load(path, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        fmt = str(d.get("format", ""))
        if fmt != RESIDUAL_FORMAT:
            raise ValueError(f"{path}: not a {RESIDUAL_FORMAT} residual file")
        return ResidualMLP(d)

    def _g(self, x: np.ndarray) -> np.ndarray:
        h = (x - self.mean) / self.std
        n = len(self.Ws)
        for i in range(n):
            h = h @ self.Ws[i] + self.bs[i]
            if i < n - 1:
                h = np.tanh(h)
        return self.cap * np.tanh(h)

    def fade(self, x: np.ndarray) -> np.ndarray:
        out = np.maximum(np.maximum(self.lo - x, x - self.hi), 0.0) / self.margin
        f = np.clip(1.0 - out, 0.0, 1.0).prod(axis=-1)
        sv = np.clip((np.abs(x[..., 0]) - self.v_off) / max(self.v_on - self.v_off, 1e-6), 0.0, 1.0)
        return f * sv

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = 0.5 * (self._g(x) + self.s_out * self._g(x * self.s_in))
        return y * self.fade(x)[..., None]


def residual_features(vx, vy, r, delta, thr, brk, alpha, kappa, ax, ay) -> np.ndarray:
    """(B, 12) feature matrix of the residual (order RES_FEATURES); axle means of the per-wheel values."""
    return np.stack([vx, vy, r, 0.5 * (delta[:, 0] + delta[:, 1]), thr, brk,
                     0.5 * (alpha[:, 0] + alpha[:, 1]), 0.5 * (alpha[:, 2] + alpha[:, 3]),
                     0.5 * (kappa[:, 0] + kappa[:, 1]), 0.5 * (kappa[:, 2] + kappa[:, 3]), ax, ay], axis=1)


def load_residual(res) -> ResidualMLP | None:
    if not isinstance(res, dict) or not res.get("enabled", True):
        return None
    if res.get("weights"):
        return ResidualMLP({k: (np.asarray(v) if isinstance(v, list) else v) for k, v in res["weights"].items()})
    if res.get("file"):
        return ResidualMLP.from_file(res["file"])
    return None


class State:
    """Batch state (B cars). Positions/velocities at the centre of gravity, body frame velocities."""

    def __init__(self, n: int):
        z = lambda: np.zeros(n)  # noqa: E731
        self.X, self.Y, self.psi = z(), z(), z()
        self.vx, self.vy, self.r = z(), z(), z()
        self.omega = np.zeros((n, 4))
        self.ax_f, self.ay_f = z(), z()
        self.thr_f = z()          # throttle after the powertrain's response lag
        # format /2 lag states; NaN = not started (set to the target on first use)
        self.delta_c = np.full((n, 4), np.nan)    # wheel angles after the steering compliance lag
        self.alpha_rel = np.full((n, 4), np.nan)  # relaxed slip angles
        self.t_tyre = np.full((n, 4), np.nan)     # tyre temperatures (thermal block), deg C
        self.gear_on = np.ones(n, dtype=bool)
        # diagnostics of the last sub-step
        self.fz = np.zeros((n, 4))
        self.kappa = np.zeros((n, 4))
        self.kappa_obs = np.zeros((n, 4))   # slip ratio as the game reports it (relaxed)
        self.alpha = np.zeros((n, 4))
        self.fl = np.zeros((n, 4))
        self.ft = np.zeros((n, 4))
        self.delta = np.zeros((n, 4))

    def copy(self) -> "State":
        s = State.__new__(State)
        for k, v in self.__dict__.items():
            setattr(s, k, v.copy())
        return s


class DynModel:
    def __init__(self, params: dict):
        self.p = params
        c = params["chassis"]
        self.m = float(c["mass"])
        self.iz = float(c["iz"])
        self.L = float(c["wheelbase"])
        self.lf = float(c["lf"])
        self.lr = self.L - self.lf
        tf, tr = float(c["track_f"]), float(c["track_r"])
        self.wx = np.array([self.lf, self.lf, -self.lr, -self.lr])
        self.wy = np.array([tf / 2, -tf / 2, tr / 2, -tr / 2])
        self.obs_ref = float(c.get("obs_vy_ref_m", self.lr))
        ld = params["loads"]
        self.fz0 = np.asarray(ld["fz0"], float)
        self.k_ax = np.asarray(ld["k_ax"], float)
        self.k_ay = np.asarray(ld["k_ay"], float)
        self.k_v2 = np.asarray(ld["k_v2"], float)
        self.load_tau = float(ld.get("tau_s", 0.0))
        self.fz_min = float(ld.get("fz_min", 0.0))
        self.grip = float(params.get("surface_grip", 1.0))
        # per-wheel tyre parameter vectors (front, front, rear, rear)
        tf_, tr_ = params["tyre_front"], params["tyre_rear"]

        def vec(key):
            return np.array([tf_[key], tf_[key], tr_[key], tr_[key]], dtype=float)

        self.mu_y, self.mu_x = vec("mu_y"), vec("mu_x")
        self.fz_ref = vec("fz_ref")
        self.ls_y, self.ls_x = vec("ls_y"), vec("ls_x")
        self.a_pk = np.radians(vec("alpha_pk_deg"))
        self.k_pk = vec("kappa_pk")
        self.c_y, self.e_y = vec("c_y"), vec("e_y")
        self.c_x, self.e_x = vec("c_x"), vec("e_x")
        self.b_y = np.array([mf_b_for_peak(c_, e_) for c_, e_ in zip(self.c_y, self.e_y)])
        self.b_x = np.array([mf_b_for_peak(c_, e_) for c_, e_ in zip(self.c_x, self.e_x)])
        self.x_drive = np.array([tf_.get("mu_x_drive", 1.0)] * 2 + [tr_.get("mu_x_drive", 1.0)] * 2)
        self.tyre_vec = TyreVec(self.mu_y, self.mu_x, self.fz_ref, self.ls_y, self.ls_x, self.a_pk, self.k_pk,
                                self.b_y, self.c_y, self.e_y, self.b_x, self.c_x, self.e_x, self.x_drive)
        st = params["steering"]
        self.steer_poly = np.asarray(st["poly_fl"], float)  # FL angle = a1 u + a2 u^2 + a3 u^3
        # format /2 optional terms (zero = off; then the /1 code path runs unchanged)
        self.steer_tau = float(st.get("compliance_tau_s", 0.0) or 0.0)
        self.steer_tau_v = float(st.get("compliance_v_full", 2.0) or 2.0)
        self.relax = np.array([float(tf_.get("relax_m", 0.0) or 0.0)] * 2 + [float(tr_.get("relax_m", 0.0) or 0.0)] * 2)
        self.relax_on = bool((self.relax > 0.0).any())
        self.mu_y_v2 = np.array([float(tf_.get("mu_y_v2", 0.0) or 0.0)] * 2
                                + [float(tr_.get("mu_y_v2", 0.0) or 0.0)] * 2)
        self.speed_grip_on = bool((self.mu_y_v2 != 0.0).any())
        self.residual = load_residual(params.get("residual"))
        th = params.get("thermal") or {}
        self.thermal_on = bool(th) and bool(th.get("enabled", True))
        if self.thermal_on:
            self.t_amb = float(th.get("t_amb_c", 20.0))
            self.t_init = float(th.get("t_init_c", self.t_amb))
            self.th_heat = float(th.get("heat_k_per_kj", 0.0)) * 1e-3          # K per J
            self.th_cool = float(th.get("cool_per_s", 0.0))
            self.th_cool_v = float(th.get("cool_per_s_v", 0.0))
            self.th_tref = float(th.get("grip_t_ref_c", self.t_amb))
            self.th_k0 = float(th.get("grip_k0", 1.0))
            self.th_k1 = float(th.get("grip_k1", 0.0))
            self.th_k2 = float(th.get("grip_k2", 0.0))
            self.th_gmin = float(th.get("grip_min", 0.5))
            self.th_gmax = float(th.get("grip_max", 1.5))
        pt = params["powertrain"]
        self.tq_f = Table2(pt["thr_knots"], pt["v_knots"], pt["front_wheel_nm"])
        self.tq_r = Table2(pt["thr_knots"], pt["v_knots"], pt["rear_axle_nm"])
        self.p_lim = float(pt.get("power_limit_w", 0.0) or 0.0)
        self.thr_tau = float(pt.get("throttle_tau_s", 0.0) or 0.0)
        self.lsd_c0, self.lsd_c1 = float(pt.get("lsd_c0", 0.0)), float(pt.get("lsd_c1", 0.0))
        self.J = np.array([pt["wheel_inertia_f"]] * 2 + [pt["wheel_inertia_r"]] * 2, dtype=float)
        self.R = float(pt["wheel_radius"])
        self.t_roll = float(pt.get("rolling_nm", 0.0))
        br = params["brakes"]
        self.tb = np.array([br["front_nm"]] * 2 + [br["rear_nm"]] * 2, dtype=float)
        ae = params["aero"]
        self.c_drag = float(ae["drag_n_per_v2"])
        self.f_roll = float(ae.get("rolling_n", 0.0))
        sim = params["sim"]
        self.dt = float(sim["dt"])
        self.n_sub = int(sim["substeps"])
        self.v_eps = float(sim["v_eps"])
        # the game's reported slip ratio lags the wheel-speed slip like a relaxation length (m); 0 = no lag
        self.slip_obs_sigma = float(sim.get("slip_obs_relax_m", 0.0) or 0.0)
        self.slip_obs_v0 = float(sim.get("slip_obs_relax_v0", 0.0) or 0.0)

    # ------------------------------------------------------------------ pieces
    def wheel_angles(self, u: np.ndarray) -> np.ndarray:
        """Applied steering command u (B,) -> wheel angles (B, 4), + left. FR(u) = -FL(-u) by symmetry."""
        a = self.steer_poly
        u = np.clip(u, -1.0, 1.0)
        fl = a[0] * u + a[1] * u * u + a[2] * u ** 3
        fr = a[0] * u - a[1] * u * u + a[2] * u ** 3
        z = np.zeros_like(u)
        return np.stack([fl, fr, z, z], axis=1)

    def loads(self, s: State) -> np.ndarray:
        fz = (self.fz0 + self.k_ax * s.ax_f[:, None] + self.k_ay * s.ay_f[:, None]
              + self.k_v2 * (s.vx * s.vx)[:, None])
        return np.maximum(fz, self.fz_min)

    def tyre(self, alpha, kappa, fz, vx=None):
        """Wheel-frame forces (F_long, F_lat) and dF_long/dkappa. alpha (rad, game sign), kappa, fz (N).
        vx (B,): body speed for the speed grip of format /2 (ignored when the model has none)."""
        gy = self.speed_grip(vx) if (self.speed_grip_on and vx is not None) else None
        return tyre_eval(alpha, kappa, fz, self.grip, self.tyre_vec, gy)

    def thermal_grip(self, t_tyre) -> np.ndarray:
        """Friction factor of the tyre temperature (thermal block): k0 + k1 dT + k2 dT^2, dT = T - grip_t_ref_c."""
        d = np.asarray(t_tyre, float) - self.th_tref
        return np.clip(self.th_k0 + self.th_k1 * d + self.th_k2 * d * d, self.th_gmin, self.th_gmax)

    def speed_grip(self, vx) -> np.ndarray:
        """Lateral friction factor (B, 4) of the speed grip term (1 without it)."""
        v2 = (np.asarray(vx, float) ** 2)[..., None]
        return np.maximum(1.0 + self.mu_y_v2 * v2, 0.2)

    def drive_torques(self, thr: np.ndarray, vx: np.ndarray, gear_on: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = np.abs(vx)
        tf = self.tq_f(thr, v)
        tr = self.tq_r(thr, v)
        # coast/regen torque (negative table values) fades out near standstill instead of reversing the car
        fade = np.clip(vx / 0.3, 0.0, 1.0)
        tf = np.where(tf < 0.0, tf * fade, tf)
        tr = np.where(tr < 0.0, tr * fade, tr)
        if self.p_lim > 0.0:
            p = (2.0 * tf + tr) * np.maximum(v, 1.0) / self.R
            scale = np.minimum(1.0, self.p_lim / np.maximum(p, 1.0))
            tf, tr = tf * scale, tr * scale
        on = gear_on.astype(float)
        return tf * on, tr * on

    # ------------------------------------------------------------------ integration
    def substep(self, s: State, delta: np.ndarray, thr: np.ndarray, brk: np.ndarray, dt: float) -> None:
        veps = self.v_eps
        fz = self.loads(s)
        # wheel-point velocities, wheel frame
        vxw = s.vx[:, None] - s.r[:, None] * self.wy
        vyw = s.vy[:, None] + s.r[:, None] * self.wx
        cd, sd = np.cos(delta), np.sin(delta)
        vl = vxw * cd + vyw * sd
        vt = -vxw * sd + vyw * cd
        den = np.maximum(np.abs(vl), veps)
        alpha = -np.arctan2(vt, den)
        kappa = (s.omega * self.R - vl) / den
        if self.relax_on:      # lateral relaxation length (format /2): the force follows a lagged slip angle
            ar = np.where(np.isnan(s.alpha_rel), alpha, s.alpha_rel)
            a_rel = np.where(self.relax > 0.0, np.minimum(1.0, dt * den / np.maximum(self.relax, 1e-6)), 1.0)
            alpha = ar + a_rel * (alpha - ar)
            s.alpha_rel = alpha
        if self.thermal_on:
            s.t_tyre = np.where(np.isnan(s.t_tyre), self.t_init, s.t_tyre)
            grip = self.grip * self.thermal_grip(s.t_tyre)
            gy = self.speed_grip(s.vx) if self.speed_grip_on else None
            fl, ft, dfl = tyre_eval(alpha, kappa, fz, grip, self.tyre_vec, gy)
        else:
            grip = self.grip
            fl, ft, dfl = self.tyre(alpha, kappa, fz, s.vx)
        # wheel spin first: semi-implicit with the linearized tyre stiffness (only its stabilizing part)
        tf, tr = self.drive_torques(thr, s.vx, s.gear_on)
        dw_r = s.omega[:, 2] - s.omega[:, 3]
        c_lsd = np.minimum(self.lsd_c0 + self.lsd_c1 * np.abs(tr), 0.8 * min(self.J[2:]) / dt)
        t_drive = np.stack([tf, tf, 0.5 * tr - c_lsd * dw_r, 0.5 * tr + c_lsd * dw_r], axis=1)
        t_roll = self.t_roll * np.tanh(s.omega / 2.0)
        net = t_drive - self.R * fl - t_roll
        k_force = np.maximum(dfl, 0.0) * self.R / den          # dF_long / d omega
        jeff = self.J + dt * self.R * k_force
        w_free = s.omega + dt * net / jeff
        tb = self.tb * np.clip(brk, 0.0, 1.0)[:, None]
        dw_b = dt * tb / jeff
        # brake opposes the rotation; a wheel the brake can stop within the step stays at zero
        sign = np.sign(w_free)
        w_new = np.where(np.abs(w_free) <= dw_b, 0.0, w_free - sign * dw_b)
        # the body gets the tyre force consistent with the updated wheel speed (as implicit Euler would);
        # using the pre-update force lags it by k_force * d_omega while the car accelerates
        fl_cap = 1.2 * self.mu_x * np.maximum(self.x_drive, 1.0) * np.maximum(fz, 0.0) * (np.maximum(fz, 1.0) / self.fz_ref) ** (self.ls_x - 1.0)             * grip
        fl = np.clip(fl + k_force * (w_new - s.omega), -fl_cap, fl_cap)
        # body forces
        fxb = fl * cd - ft * sd
        fyb = fl * sd + ft * cd
        v = s.vx
        drag = self.c_drag * v * np.abs(v) + self.f_roll * np.tanh(v / 0.5)
        fx_sum = fxb.sum(1) - drag
        fy_sum = fyb.sum(1)
        mz = (self.wx * fyb - self.wy * fxb).sum(1)
        ax = fx_sum / self.m
        ay = fy_sum / self.m
        # body integration (semi-implicit Euler)
        vx_dot = ax + s.vy * s.r
        vy_dot = ay - s.vx * s.r
        r_dot = mz / self.iz
        if self.residual is not None:      # bounded learned correction (format /2)
            feat = residual_features(s.vx, s.vy, s.r, delta, thr, np.clip(brk, 0.0, 1.0), alpha, kappa,
                                     s.ax_f, s.ay_f)
            d = self.residual(feat)
            vx_dot, vy_dot, r_dot = vx_dot + d[:, 0], vy_dot + d[:, 1], r_dot + d[:, 2]
            ax, ay = ax + d[:, 0], ay + d[:, 1]
        s.vx = s.vx + dt * vx_dot
        s.vy = s.vy + dt * vy_dot
        s.r = s.r + dt * r_dot
        # standstill: no creeping from rolling resistance
        stop = (np.abs(s.vx) < 0.02) & (thr <= 0.0) & (np.abs(s.vy) < 0.02)
        s.vx = np.where(stop, 0.0, s.vx)
        s.vy = np.where(stop, 0.0, s.vy)
        s.r = np.where(stop & (np.abs(s.r) < 0.02), 0.0, s.r)
        w_new = np.where(stop[:, None] & (np.abs(w_new) < 0.1), 0.0, w_new)
        s.omega = w_new
        c, sn = np.cos(s.psi), np.sin(s.psi)
        s.X = s.X + dt * (s.vx * c - s.vy * sn)
        s.Y = s.Y + dt * (s.vx * sn + s.vy * c)
        s.psi = s.psi + dt * s.r
        if self.load_tau > 0.0:
            a = min(1.0, dt / self.load_tau)
            s.ax_f = s.ax_f + a * (ax - s.ax_f)
            s.ay_f = s.ay_f + a * (ay - s.ay_f)
        else:
            s.ax_f, s.ay_f = ax, ay
        s.fz, s.kappa, s.alpha, s.fl, s.ft, s.delta = fz, kappa, alpha, fl, ft, delta
        if self.thermal_on:    # slip power heats the tyre, cooling toward ambient (faster with speed)
            p_slip = np.abs(fl * (w_new * self.R - vl)) + np.abs(ft * vt)
            cool = (self.th_cool + self.th_cool_v * np.abs(s.vx))[:, None]
            s.t_tyre = s.t_tyre + dt * (self.th_heat * p_slip - cool * (s.t_tyre - self.t_amb))
        if self.slip_obs_sigma > 0.0:
            a = np.minimum(1.0, dt * (np.abs(vl) + self.slip_obs_v0) / self.slip_obs_sigma)
            s.kappa_obs = s.kappa_obs + a * (kappa - s.kappa_obs)
        else:
            s.kappa_obs = kappa

    def frame(self, s: State, steer_u: np.ndarray, thr: np.ndarray, brk: np.ndarray) -> None:
        """One game frame with the applied (already delayed) inputs."""
        delta = self.wheel_angles(steer_u)
        thr = np.clip(thr, 0.0, 1.0)
        h = self.dt / self.n_sub
        a = min(1.0, h / self.thr_tau) if self.thr_tau > 0.0 else 1.0
        if self.steer_tau > 0.0:       # steering compliance (format /2): lagged wheel angle while moving
            tau = self.steer_tau * np.clip(np.abs(s.vx) / self.steer_tau_v, 0.0, 1.0)
            a_s = np.where(tau > 1e-6, np.minimum(1.0, h / np.maximum(tau, 1e-6)), 1.0)[:, None]
            dc = np.where(np.isnan(s.delta_c), delta, s.delta_c)
            for _ in range(self.n_sub):
                s.thr_f = s.thr_f + a * (thr - s.thr_f)
                dc = dc + a_s * (delta - dc)
                self.substep(s, dc, s.thr_f, brk, h)
            s.delta_c = dc
        else:
            for _ in range(self.n_sub):
                s.thr_f = s.thr_f + a * (thr - s.thr_f)
                self.substep(s, delta, s.thr_f, brk, h)
        s.psi = (s.psi + math.pi) % (2.0 * math.pi) - math.pi

    # ------------------------------------------------------------------ conversions
    def rear_axle_xy(self, s: State) -> tuple[np.ndarray, np.ndarray]:
        return s.X - self.lr * np.cos(s.psi), s.Y - self.lr * np.sin(s.psi)

    def set_rear_axle_pose(self, s: State, x, y, yaw) -> None:
        s.psi = np.asarray(yaw, float) + 0.0 * s.psi
        s.X = np.asarray(x, float) + self.lr * np.cos(s.psi)
        s.Y = np.asarray(y, float) + self.lr * np.sin(s.psi)

    def obs_vy(self, s: State) -> np.ndarray:
        """Lateral velocity at the point the game reports it (obs_ref ahead of the rear axle)."""
        return s.vy + s.r * (self.obs_ref - self.lr)

    def set_from_obs_vy(self, s: State, vy_obs, r) -> None:
        s.r = np.asarray(r, float) + 0.0 * s.r
        s.vy = np.asarray(vy_obs, float) - s.r * (self.obs_ref - self.lr)

    def settle_omega(self, s: State) -> None:
        """Free-rolling wheel speeds for the current body velocity (used when a state is set from data)."""
        vxw = s.vx[:, None] - s.r[:, None] * self.wy
        s.omega = vxw / self.R


# ----------------------------------------------------------------------------------------------- environment
class DynEnv:
    """Fitted double-track model behind the episode-environment interface (no game, no ROS)."""

    def __init__(self, params: dict | str | Path | None = None, vehicle: VehicleInfo | None = None):
        if params is None:
            params = default_params()
        elif not isinstance(params, dict):
            params = load_params(params)
        self.params = params
        self.model = DynModel(params)
        self.vehicle = vehicle or VehicleInfo(wheelbase_m=self.model.L)
        st, pt = params["steering"], params["powertrain"]
        self.steer_delay = int(st.get("delay_frames", 1))
        self.pedal_delay = int(pt.get("delay_frames", 1))
        self.t = 0.0
        self.s = State(1)
        self.gear = 0
        self.frames = 0
        self._q_steer: deque = deque()
        self._q_pedal: deque = deque()
        self._applied = Command(steer=0.0, throttle=0.0, brake=1.0, gear=0)
        self._steer_meas = 0.0               # steering the plant applied last frame (Obs.steer_meas)
        self.actuator = None              # plant actuator block (docs/14); None: commands go straight to the queues
        if params.get("actuator"):
            from actuator import Actuator
            act = Actuator(params["actuator"], 1, self.model.dt)
            self.actuator = None if act.identity else act

    def reset(self, x: float, y: float, yaw: float) -> Obs:
        self.s = State(1)
        self.model.set_rear_axle_pose(self.s, np.array([x]), np.array([y]), np.array([yaw]))
        self.s.fz[:] = self.model.loads(self.s)
        self.gear = 0  # the game puts the car in neutral after a teleport; the driver asks for gear 1
        self.s.gear_on[:] = False
        self.t += 1.0
        self.frames = 0
        hold = Command(steer=0.0, throttle=0.0, brake=1.0, gear=-2)
        self._q_steer = deque([hold] * self.steer_delay)
        self._q_pedal = deque([hold] * self.pedal_delay)
        if self.actuator is not None:
            self.actuator.reset()
        self._steer_meas = 0.0
        return self._obs()

    def step(self, cmd: Command) -> Obs:
        if self.actuator is not None:
            cmd = self.actuator.apply(cmd, v=float(self.s.vx[0]), ay=float(self.s.ay_f[0]), dt=self.model.dt)
        self._q_steer.append(cmd)
        self._q_pedal.append(cmd)
        cs = self._q_steer.popleft()
        cp = self._q_pedal.popleft()
        if cp.gear is not None and cp.gear >= 0:
            self.gear = min(int(cp.gear), max(1, self.vehicle.gear_count))
        self.s.gear_on[:] = self.gear >= 1
        self.model.frame(self.s, np.array([float(cs.steer)]), np.array([float(cp.throttle)]),
                         np.array([float(cp.brake)]))
        if not (np.isfinite(self.s.vx).all() and np.isfinite(self.s.X).all() and np.isfinite(self.s.omega).all()):
            # should not happen; keep the episode alive as a stopped car (the timer will call it stuck)
            x, y = self.model.rear_axle_xy(self.s)
            yaw = self.s.psi
            self.s = State(1)
            self.model.set_rear_axle_pose(self.s, np.nan_to_num(x), np.nan_to_num(y), np.nan_to_num(yaw))
        self._applied = cp
        self._steer_meas = max(-1.0, min(1.0, float(cs.steer)))
        self.t += self.model.dt
        self.frames += 1
        return self._obs()

    def release(self) -> None:
        pass

    def close(self) -> None:
        pass

    def _obs(self) -> Obs:
        s, m = self.s, self.model
        x, y = m.rear_axle_xy(s)
        rpm = float(s.omega[0, 2:].mean() * 60.0 / (2.0 * math.pi)) if self.gear >= 1 else 0.0
        return Obs(t=self.t, x=float(x[0]), y=float(y[0]), yaw=float(s.psi[0]), vx=float(s.vx[0]),
                   vy=float(m.obs_vy(s)[0]), yaw_rate=float(s.r[0]), gear=self.gear, rpm=rpm,
                   slip_ratio=tuple(float(k) for k in s.kappa_obs[0]),
                   slip_angle_deg=tuple(float(math.degrees(a)) for a in s.alpha[0]),
                   wheel_load_n=tuple(float(f) for f in s.fz[0]), steer_meas=self._steer_meas)
