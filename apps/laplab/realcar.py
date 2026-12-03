"""Real-car sensor mode for dynfit (`dynfit.py --sensors realcar`).

The default dynfit stages read per-wheel loads, slip angles, slip ratios and tyre forces straight from the game's
telemetry. A real formula-student car has none of those. This module
  1. emulates the sensors a real car has from a logged game run (`emulate`), with realistic noise and biases, and
     removes every privileged channel (the arrays are set to NaN, so an accidental use fails loudly);
  2. fits the model from those signals only (`fit`), with physically structured stages and rollout error.

Signals in realcar mode (what a car with an IMU, a GNSS/INS, wheel-speed sensors, a steering encoder, inverters
and brake pressure sensors measures):
  measured   IMU ax, ay, yaw rate (white noise + a residual bias after the standstill calibration);
             INS position, heading, vx, vy (vy: white noise + a slow AR(1) estimator error);
             four wheel speeds; steering encoder (mean front road-wheel angle, ratio error + noise);
             motor torque per axle (inverter estimate: gain error + noise); brake command;
             corner weights on scales at standstill (mass, static axle loads).
  inverter   motor torque per axle: emulated from the privileged model's torque maps (see emulate()), so the
             realcar fit does not test the torque maps themselves.
  design     data a team has from its own CAD / spec sheets, emulated here from a privileged reference model
             with an error: wheel + motor rotating inertia, limited-slip coupling, front/rear brake torque ratio
             (pressure sensors x caliper geometry). The realcar fit does not validate these.
  not used   wheel loads, slip angles, slip ratios, tyre forces, suspension travel, the surface grip.

Fit stages (realcar): statics from the scales; free-rolling wheel radius; steering map + compliance from the
encoder; drive torque tables from the inverter torque; drag and rolling resistance from the longitudinal balance
(IMU ax, inverter torque); total brake torque from braking decelerations (split by the design ratio); quasi-static
loads from the textbook statics with a CG-height prior (no load sensor: load transfer and downforce are not
observable from loads); tyres and the downforce per axle from axle forces reconstructed from the IMU (m ay, Iz r_dot)
and the inverter torques, against kinematic slips from the INS + gyro + wheel speeds (load sensitivity <= 1); the drive-side friction scale by
the speed error of launch rollouts; then Iz and the relaxation length by rollout error (lf stays at the scales), the tyres again with the new Iz;
the limit-table calibration then adds the lateral speed grip (as in --structured).
"""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np

from dynenv import FORMAT_V2, DynModel, State, Table2, default_params

FRAME = 1.0 / 60.0

# default noise model (1-sigma); --sensor-noise scales all of it
NOISE = {
    "acc": 0.05, "acc_bias": 0.03,             # m/s^2: IMU white noise per 60 Hz sample, residual bias per run
    "gyro": 0.003, "gyro_bias": 0.001,         # rad/s
    "pos": 0.02, "yaw": 0.003,                 # m, rad (RTK GNSS, dual antenna)
    "vx": 0.03, "vy": 0.03, "vy_slow": 0.05, "vy_slow_tau": 1.0,   # m/s; vy estimator error AR(1), s
    "wheel": 0.1,                              # rad/s
    "steer": math.radians(0.05), "steer_scale": 0.01,   # rad; ratio error (one draw)
    "torque": 2.0, "torque_gain": 0.03,        # N m per axle; inverter gain error per axle (one draw)
    "scales": 0.005,                           # corner weights, relative
    "design": 0.10, "brake_ratio": 0.05,       # design data (inertia, LSD), front/rear brake ratio: relative
}
PRIVILEGED = ("w_load_n", "w_fx", "w_fy", "w_mz", "w_slip_angle_deg", "w_slip_ratio", "w_loaded_radius_m",
              "w_suspension_travel_m", "w_surface_grip", "fl", "ft", "kappa", "alpha", "drive_torque", "rpm")


def _seed(name: str, seed: int) -> int:
    return int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:8], 16)


def _seg_gradient(x: np.ndarray, t: np.ndarray, seg: np.ndarray, smooth: int = 0) -> np.ndarray:
    """d/dt within segments (columns independently); optional centred moving average first."""
    x2 = x.reshape(len(x), -1)
    out = np.zeros_like(x2, dtype=float)
    for s in np.unique(seg[seg >= 0]):
        idx = np.nonzero(seg == s)[0]
        if len(idx) < 5:
            continue
        xs = x2[idx]
        if smooth > 1:
            k = np.ones(smooth) / smooth
            pad = smooth // 2
            xs = np.stack([np.convolve(np.pad(c, pad, mode="edge"), k, mode="valid") for c in xs.T], axis=1)
        out[idx] = np.gradient(xs, t[idx], axis=0)
    return out.reshape(x.shape)


def _ar1(n: int, sigma: float, tau: float, rng) -> np.ndarray:
    if sigma <= 0 or n == 0:
        return np.zeros(n)
    from scipy.signal import lfilter
    a = math.exp(-FRAME / tau)
    return lfilter([sigma * math.sqrt(1 - a * a)], [1.0, -a], rng.normal(0.0, 1.0, n))


def design_draws(ref: dict, noise: float, seed: int) -> dict:
    """Design data of the car (one draw for the whole data set), emulated from the privileged reference model."""
    rng = np.random.default_rng(_seed("design", seed))
    e = lambda k: 1.0 + noise * NOISE[k] * rng.normal()  # noqa: E731
    pt, br = ref["powertrain"], ref["brakes"]
    return {"wheel_inertia_f": pt["wheel_inertia_f"] * e("design"), "wheel_inertia_r": pt["wheel_inertia_r"] * e("design"),
            "lsd_c0": pt.get("lsd_c0", 0.0) * e("design"), "lsd_c1": pt.get("lsd_c1", 0.0) * e("design"),
            "brake_ratio": br["front_nm"] / max(br["rear_nm"], 1e-6) * e("brake_ratio"),
            "steer_scale": 1.0 + noise * NOISE["steer_scale"] * rng.normal(),
            "torque_gain": 1.0 + noise * NOISE["torque_gain"] * rng.normal(size=2)}


def corner_scales(truth: list[dict], noise: float, seed: int) -> np.ndarray:
    """Static corner weights (N), as a workshop measurement: standstill wheel loads with a scale error."""
    rng = np.random.default_rng(_seed("scales", seed))
    fz = np.concatenate([d["w_load_n"][(np.abs(d["vx"]) < 0.05) & (np.abs(d["r"]) < 0.01)
                                       & (d["w_load_n"].sum(1) > 1000)] for d in truth])
    return np.median(fz, axis=0) * (1.0 + noise * NOISE["scales"] * rng.normal(size=4))


def emulate(d: dict, ref: dict, draws: dict, noise: float = 1.0, seed: int = 0) -> dict:
    """Real-car view of one prepared data file (dynfit.prepare output): noisy measured channels, privileged channels
    replaced by NaN. `ref`: a privileged model of the same car (plays the inverter and the design data)."""
    rng = np.random.default_rng(_seed(d["src"], seed))
    n = len(d["t"])
    N = {k: (v * noise if isinstance(v, float) and k != "vy_slow_tau" else v) for k, v in NOISE.items()}
    e = dict(d)
    e["sensors"] = "realcar"
    acc = np.array(d["acc"], float)
    acc[:, :2] += rng.normal(0.0, N["acc_bias"], 2) + rng.normal(0.0, N["acc"], (n, 2))
    e["acc"] = acc
    e["r"] = d["r"] + rng.normal(0.0, N["gyro_bias"]) + rng.normal(0.0, N["gyro"], n)
    e["x"] = d["x"] + rng.normal(0.0, N["pos"], n)
    e["y"] = d["y"] + rng.normal(0.0, N["pos"], n)
    e["yaw"] = d["yaw"] + rng.normal(0.0, N["yaw"], n)
    e["vx"] = d["vx"] + rng.normal(0.0, N["vx"], n)
    e["vy"] = d["vy"] + rng.normal(0.0, N["vy"], n) + _ar1(n, N["vy_slow"], NOISE["vy_slow_tau"], rng)
    w = np.array(d["w_angular_velocity_radps"], float)
    e["w_angular_velocity_radps"] = w + rng.normal(0.0, N["wheel"], w.shape)
    enc = 0.5 * (d["w_steering_angle_rad"][:, 0] + d["w_steering_angle_rad"][:, 1])
    enc = np.nan_to_num(enc) * draws["steer_scale"] + rng.normal(0.0, N["steer"], n)
    e["w_steering_angle_rad"] = np.c_[enc, enc, np.zeros(n), np.zeros(n)]
    # inverter torque per axle. The game does not log its motor torque, and reconstructing it from the reported wheel
    # forces (R F + J w_dot) fails below ~3 m/s, where the game's transient tyre model makes the reported forces lag
    # (measured: 40-80 % of the launch torque). A real inverter reports the torque it makes; the closest stand-in is
    # the privileged model's torque maps (fitted jointly with the wheel inertias, validated by launch rollouts).
    rm = DynModel(ref)
    tf, tr = rm.drive_torques(np.asarray(d["throttle"], float), np.asarray(d["vx"], float), d["gear"] >= 1)
    tq = np.c_[2.0 * tf, tr]
    e["motor_torque"] = np.nan_to_num(tq) * draws["torque_gain"] + rng.normal(0.0, N["torque"], (n, 2))
    for k in PRIVILEGED:
        if k in e:
            e[k] = np.full(np.shape(e[k]), np.nan)
    return e


# ============================================================================ fit stages
THR_KNOTS = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9, 1.0]
V_KNOTS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]


def fit_table(thr, v, y, wt, lam=40.0, ridge=1e-3) -> np.ndarray:
    """Bilinear table T(thr, v) by weighted least squares with second-difference smoothing (as dynfit's)."""
    from dynfit import bilinear_weights
    nt, nv = len(THR_KNOTS), len(V_KNOTS)
    nc = nt * nv
    ti, tf_ = bilinear_weights(THR_KNOTS, thr)
    vi, vf = bilinear_weights(V_KNOTS, v)
    cells = [(ti * nv + vi, (1 - tf_) * (1 - vf)), (ti * nv + vi + 1, (1 - tf_) * vf),
             (((ti + 1) * nv + vi), tf_ * (1 - vf)), ((ti + 1) * nv + vi + 1, tf_ * vf)]
    ATA = np.zeros(nc * nc)
    ATb = np.zeros(nc)
    for ci, wi in cells:
        ATb += np.bincount(ci, wt * wi * y, nc)
        for cj, wj in cells:
            ATA += np.bincount(ci * nc + cj, wt * wi * wj, nc * nc)
    ATA = ATA.reshape(nc, nc)
    reg = []
    for i in range(nt):
        for j in range(1, nv - 1):
            row = np.zeros(nc)
            row[i * nv + j - 1], row[i * nv + j], row[i * nv + j + 1] = 1, -2, 1
            reg.append(row)
    for j in range(nv):
        for i in range(1, nt - 1):
            row = np.zeros(nc)
            row[(i - 1) * nv + j], row[i * nv + j], row[(i + 1) * nv + j] = 1, -2, 1
            reg.append(row)
    Rg = np.array(reg)
    ATA += lam * Rg.T @ Rg + ridge * np.eye(nc)
    return np.linalg.solve(ATA, ATb).reshape(nt, nv)


def fit_wheel_radius(datas) -> float:
    """Free-rolling radius: vx / wheel speed on straight coasting frames (all four wheels)."""
    vals = []
    for d in datas:
        m = (d["train"] & (d["vx"] > 5.0) & (np.abs(d["r"]) < 0.03) & (d["throttle"] < 0.03)
             & (d["brake"] < 0.005) & (np.abs(d["motor_torque"]).sum(1) < 20.0))
        w = d["w_angular_velocity_radps"][m]
        vals.append((d["vx"][m][:, None] / np.maximum(w, 1.0)).ravel())
    v = np.concatenate(vals)
    return float(np.median(v)) if len(v) > 50 else 0.23


def wheel_acc(d) -> np.ndarray:
    if "_wd" not in d:
        d["_wd"] = _seg_gradient(d["w_angular_velocity_radps"], d["t"], d["seg"], smooth=5)
    return d["_wd"]


def fit_powertrain_rc(datas, R: float, design: dict) -> tuple[dict, dict]:
    thr, v, yf, yr, wt = [], [], [], [], []
    for d in datas:
        m = d["train"] & (d["gear"] >= 1)
        thr.append(d["throttle"][m]); v.append(np.abs(d["vx"][m]))
        yf.append(d["motor_torque"][m, 0] / 2.0); yr.append(d["motor_torque"][m, 1])
    thr, v, yf, yr = map(np.concatenate, (thr, v, yf, yr))
    wt = np.where(v < 6.0, 5.0, np.where(thr > 0.5, 3.0, 1.0))
    tf, tr = fit_table(thr, v, yf, wt), fit_table(thr, v, yr, wt)
    pt = {"thr_knots": THR_KNOTS, "v_knots": V_KNOTS, "front_wheel_nm": tf.round(2).tolist(),
          "rear_axle_nm": tr.round(2).tolist(), "power_limit_w": 0.0,
          "wheel_inertia_f": round(float(design["wheel_inertia_f"]), 4),
          "wheel_inertia_r": round(float(design["wheel_inertia_r"]), 4), "wheel_radius": round(R, 4),
          "rolling_nm": 0.0, "lsd_c0": round(float(design["lsd_c0"]), 4), "lsd_c1": round(float(design["lsd_c1"]), 5)}
    return pt, {"frames": int(len(thr))}


def axle_fx(d, pt: dict, br: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """Longitudinal tyre force per axle (wheel frame) from the inverter torque, wheel acceleration and brake."""
    wd = wheel_acc(d)
    R = pt["wheel_radius"]
    w = d["w_angular_velocity_radps"]
    tf = d["motor_torque"][:, 0] - pt["wheel_inertia_f"] * wd[:, :2].sum(1)
    tr = d["motor_torque"][:, 1] - pt["wheel_inertia_r"] * wd[:, 2:].sum(1)
    if br is not None:
        b = np.clip(d["brake"], 0, 1)
        tf = tf - br["front_nm"] * b * np.sign(w[:, :2]).sum(1)
        tr = tr - br["rear_nm"] * b * np.sign(w[:, 2:]).sum(1)
    return tf / R, tr / R


def fit_drag_rc(datas, mass: float, pt: dict) -> dict:
    Y, V = [], []
    for d in datas:
        # nearly straight: the wheel-frame forces are body-x forces only when the wheels point ahead
        m = (d["train"] & (d["vx"] > 3.0) & (np.abs(d["r"]) < 0.1) & (d["brake"] < 0.005) & (d["gear"] >= 1)
             & (np.abs(d["w_steering_angle_rad"][:, 0]) < math.radians(1.0)) & (np.abs(d["acc"][:, 1]) < 1.5))
        ff, fr = axle_fx(d, pt, None)
        Y.append((ff + fr - mass * d["acc"][:, 0])[m]); V.append(d["vx"][m])
    Y, V = np.concatenate(Y), np.concatenate(V)
    from scipy.optimize import nnls
    co = nnls(np.c_[V * V, np.ones_like(V)], Y)[0]
    return {"drag_n_per_v2": round(float(co[0]), 4), "rolling_n": round(float(co[1]), 2), "_n": int(len(V))}


def fit_brakes_rc(datas, mass: float, pt: dict, aero: dict, ratio: float) -> tuple[dict, dict]:
    """Total brake torque gain from decelerations without locked wheels; split by the design front/rear ratio."""
    Y, B = [], []
    R = pt["wheel_radius"]
    for d in datas:
        w = d["w_angular_velocity_radps"]
        m = (d["train"] & (d["vx"] > 3.0) & (d["brake"] > 0.05) & (d["throttle"] < 0.02)
             & (w * R > 0.7 * d["vx"][:, None]).all(1) & (np.abs(d["w_steering_angle_rad"][:, 0]) < math.radians(2.0)))
        ff, fr = axle_fx(d, pt, None)
        v = d["vx"]
        drag = aero["drag_n_per_v2"] * v * v + aero["rolling_n"]
        Y.append((mass * d["acc"][:, 0] + drag - ff - fr)[m]); B.append(d["brake"][m])
    Y, B = np.concatenate(Y), np.concatenate(B)
    # sum over the wheels of brake torque per unit pedal: median of the per-frame ratios (a least-squares slope
    # through the origin follows the hard-braking frames near wheel lock and comes out 30-40 % low)
    k = float(np.median(-Y * R / B)) if len(B) else 0.0
    rear = k / 2.0 / (1.0 + ratio)
    return {"front_nm": round(ratio * rear, 2), "rear_nm": round(rear, 2)}, {"frames": int(len(B)),
                                                                           "total_nm": round(k, 1)}


def physical_loads(mass: float, static_fz: np.ndarray, L: float, track: float, h: float = 0.30,
                   roll_front: float = 0.5, tau: float = 0.02) -> dict:
    """Quasi-static load model from the statics (scales) and a CG-height prior; no downforce term."""
    kx = mass * h / (2.0 * L)
    ky_tot = mass * h / track
    kf, kr = ky_tot * roll_front, ky_tot * (1.0 - roll_front)      # per wheel: front + rear = m h / track
    fz0 = np.array([0.5 * (static_fz[0] + static_fz[1])] * 2 + [0.5 * (static_fz[2] + static_fz[3])] * 2)
    return {"fz0": fz0.round(2).tolist(), "k_ax": [round(-kx, 3)] * 2 + [round(kx, 3)] * 2,
            "k_ay": [round(-kf, 3), round(kf, 3), round(-kr, 3), round(kr, 3)], "k_v2": [0.0] * 4,
            "tau_s": tau, "fz_min": 0.0, "_h_prior_m": h, "_roll_front_prior": roll_front}


def axle_samples(datas, params: dict, max_n: int = 60000, seed: int = 0) -> dict:
    """Per frame: kinematic per-wheel slips (INS vy, gyro, encoder, wheel speeds), modelled loads and the axle
    forces reconstructed from the IMU and the inverter torques."""
    from dynfit import ema
    model = DynModel(params)
    m_, L, lf, lr, iz = model.m, model.L, model.lf, model.lr, model.iz
    cols = {k: [] for k in ("alpha", "kappa", "fz", "delta", "v", "fxf", "fxr", "fyf", "fyr")}
    for d in datas:
        r_s = d["r"]
        rdot = _seg_gradient(r_s, d["t"], d["seg"], smooth=5)
        ff, fr = axle_fx(d, params["powertrain"], params["brakes"])
        w = d["w_angular_velocity_radps"]
        m = d["train"] & (d["vx"] > 3.0) & np.isfinite(rdot) & ~((d["brake"] > 0.01) & (w.min(1) < 1.0))
        idx = np.nonzero(m)[0]
        if len(idx) == 0:
            continue
        s = State(len(idx))
        s.vx = d["vx"][idx]
        model.set_from_obs_vy(s, d["vy"][idx], r_s[idx])
        s.ax_f = ema(d["acc"][:, 0], d["seg"], model.load_tau)[idx]
        s.ay_f = ema(d["acc"][:, 1], d["seg"], model.load_tau)[idx]
        fz = model.loads(s)
        delta = np.c_[d["w_steering_angle_rad"][idx, :2], np.zeros((len(idx), 2))]
        vxw = s.vx[:, None] - s.r[:, None] * model.wy
        vyw = s.vy[:, None] + s.r[:, None] * model.wx
        cd, sd = np.cos(delta), np.sin(delta)
        vl, vt = vxw * cd + vyw * sd, -vxw * sd + vyw * cd
        den = np.maximum(np.abs(vl), model.v_eps)
        alpha = -np.arctan2(vt, den)
        kappa = (w[idx] * model.R - vl) / den
        ay = d["acc"][idx, 1]
        cols["alpha"].append(alpha); cols["kappa"].append(kappa); cols["fz"].append(fz)
        cols["delta"].append(delta[:, 0]); cols["v"].append(s.vx)
        cols["fxf"].append(ff[idx]); cols["fxr"].append(fr[idx])
        cols["fyf"].append((m_ * ay * lr + iz * rdot[idx]) / L)
        cols["fyr"].append((m_ * ay * lf - iz * rdot[idx]) / L)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    ok = (np.isfinite(out["alpha"]).all(1) & np.isfinite(out["kappa"]).all(1) & (np.abs(out["kappa"]) < 3.0).all(1)
          & (np.abs(out["alpha"]) < math.radians(30)).all(1) & np.isfinite(out["fyf"]) & np.isfinite(out["fxf"]))
    out = {k: v[ok] for k, v in out.items()}
    if max_n and len(out["v"]) > max_n:
        rng = np.random.default_rng(seed)
        big = (np.abs(out["kappa"]).max(1) > 0.15) | (np.abs(out["alpha"]).max(1) > math.radians(6))
        keep = np.nonzero(big)[0]
        if len(keep) > max_n // 2:
            keep = rng.choice(keep, size=max_n // 2, replace=False)
        rest = np.nonzero(~big)[0]
        keep = np.r_[keep, rng.choice(rest, size=min(max(0, max_n - len(keep)), len(rest)), replace=False)]
        out = {k: v[keep] for k, v in out.items()}
    return out


LS_MAX = 1.0          # load sensitivity exponent: friction never grows with load (physics; dynfit allows 1.3)
KV2_MAX = 1.5         # downforce per wheel, N per (m/s)^2


def fit_tyre_axle_rc(smp: dict, axle: int, fz_ref: float, shared_lat_shape: dict | None = None,
                     speed_grip: bool | float = False, x0: dict | None = None,
                     downforce: bool = True, prior: dict | None = None, n_eff: float = 0.0,
                     prior_weight: float = 1.0) -> tuple[dict, dict]:
    """One axle's tyre from axle-sum forces: longitudinal (wheel frame) and lateral (body frame).
    downforce: also fits this axle's downforce (per-wheel load + k v^2): without load sensors the speed effect
    shows only as more force at speed; as load it acts on both directions (braking, traction, cornering), which
    separates it from a lateral-only grip term. The returned dict carries it as `_k_v2`.
    prior: {q: (value, sigma)} with q in mu_y700 / mu_x700 (friction at 700 N), ls_y, ls_x, alpha_pk_deg, k_v2
    (dynfit.load_spec_prior()['tyre'][axle]): residuals sqrt(prior_weight n_eff s2) (q - value) / sigma are added,
    s2 = the mean squared data residual at x0 (the prior's weight is that of n_eff independent samples)."""
    from scipy.optimize import least_squares
    from dynfit import SHAPE_Y, TYRE_HI, TYRE_KEYS, TYRE_LO, V2_HI, V2_LO, r2, tyre_from_vec, tyre_predict
    wh = slice(0, 2) if axle == 0 else slice(2, 4)
    a, k, fz = smp["alpha"][:, wh], smp["kappa"][:, wh], smp["fz"][:, wh]
    v = smp["v"]
    dl = smp["delta"] if axle == 0 else np.zeros_like(v)
    flat = {"alpha": a.ravel(), "kappa": k.ravel(), "fz": fz.ravel(), "grip": np.ones(a.size),
            "v": np.repeat(v, 2)}
    yx = smp["fxf"] if axle == 0 else smp["fxr"]
    yy = smp["fyf"] if axle == 0 else smp["fyr"]
    keys = list(TYRE_KEYS) + (["mu_y_v2"] if speed_grip is not False else [])
    nk = len(keys)
    x = np.array([(x0 or {}).get(kk, vv) for kk, vv in zip(keys, [1.5, 0.75, 7.0, 1.4, -0.5, 1.5, 0.75, 0.1,
                                                                  1.5, 0.0, 1.0, 0.0])]
                 + ([(x0 or {}).get("_k_v2", 0.3)] if downforce else []))
    shared = set(SHAPE_Y) if shared_lat_shape else set()
    if speed_grip is not False and speed_grip is not True:
        x[keys.index("mu_y_v2")] = float(speed_grip)
        shared.add("mu_y_v2")
    if shared_lat_shape:
        for i, kk in enumerate(keys):
            if kk in SHAPE_Y:
                x[i] = shared_lat_shape[kk]
    free = [i for i, kk in enumerate(keys) if kk not in shared] + ([nk] if downforce else [])
    v2rep = np.repeat(v, 2) ** 2
    fz_flat = flat["fz"].copy()
    sl, st = 1.0 / max(np.std(yx), 1.0), 1.0 / max(np.std(yy), 1.0)
    ak, aa = np.abs(k).max(1), np.abs(a).max(1)
    wl = 1.0 + 3.0 * ((ak > 0.06) & (ak < 0.6))
    wt = 1.0 + 3.0 * ((aa > math.radians(5.0)) & (aa < math.radians(12.0)))
    if speed_grip is True:
        wt = wt * (1.0 + 3.0 * ((v > 16.0) & (aa > math.radians(4.0))))
    cd, sd = np.cos(dl), np.sin(dl)

    def full(xf):
        xv = x.copy()
        xv[free] = xf
        return xv

    def pred(t, kv2=0.0):
        flat["fz"] = fz_flat + kv2 * v2rep
        fl, ft = tyre_predict(t, flat)
        fl, ft = fl.reshape(-1, 2), ft.reshape(-1, 2)
        return fl.sum(1), (fl.sum(1) * sd + ft.sum(1) * cd)

    def split_x(xv):
        return tyre_from_vec(xv[:nk], fz_ref, keys), (float(xv[nk]) if downforce else 0.0)

    prior = dict(prior or {})
    pw = [0.0]

    def prior_res(t, kv2):
        if not prior:
            return np.zeros(0)
        q = {"mu_y700": t["mu_y"] * (700.0 / fz_ref) ** (t["ls_y"] - 1.0),
             "mu_x700": t["mu_x"] * (700.0 / fz_ref) ** (t["ls_x"] - 1.0),
             "ls_y": t["ls_y"], "ls_x": t["ls_x"], "alpha_pk_deg": t["alpha_pk_deg"], "k_v2": kv2}
        return np.array([pw[0] * (q[k] - xp) / max(sp, 1e-12) for k, (xp, sp) in prior.items()
                         if k in q and (k != "k_v2" or downforce)])

    def res(xf):
        t_, kv2_ = split_x(full(xf))
        px, py = pred(t_, kv2_)
        return np.r_[(px - yx) * sl * wl, (py - yy) * st * wt, prior_res(t_, kv2_)]

    lo_all, hi_all = list(TYRE_LO) + [V2_LO], list(TYRE_HI) + [V2_HI]
    lo_all, hi_all = lo_all[:nk] + ([0.0] if downforce else []), hi_all[:nk] + ([KV2_MAX] if downforce else [])
    for kk in ("ls_y", "ls_x"):
        hi_all[keys.index(kk)] = LS_MAX
    x = np.minimum(x, np.array(hi_all) - 1e-6)
    lo, hi = np.array(lo_all)[free], np.array(hi_all)[free]
    if prior:
        r0 = res(np.clip(x[free], lo, hi))
        n_d = len(r0)
        s2 = float(np.mean(r0[:n_d] ** 2))
        pw[0] = math.sqrt(max(prior_weight * (n_eff or len(v) / 30.0) * s2, 0.0))
    sol = least_squares(res, np.clip(x[free], lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=0.3,
                        max_nfev=300, x_scale="jac")
    t, kv2 = split_x(full(sol.x))
    px, py = pred(t, kv2)
    flat["fz"] = fz_flat
    info = {"n": int(len(v)), "r2_axle_long_train": round(r2(yx, px), 4), "r2_axle_lat_train": round(r2(yy, py), 4),
            "nfev": int(sol.nfev), "k_v2_per_wheel": round(kv2, 4)}
    if prior:
        info["prior_z"] = {k: round(float(z) / max(pw[0], 1e-12), 2) for k, z in
                           zip([k for k in prior if k != "k_v2" or downforce], prior_res(t, kv2))}
    out = {kk: (round(vv, 8) if kk == "mu_y_v2" else round(vv, 5)) for kk, vv in t.items()}
    out["_k_v2"] = round(kv2, 4)
    return out, info


def launch_starts(datas, horizon_f: int, max_n: int = 300):
    """Rollout starts at the beginning of training launches (standing or rolling starts below 3 m/s)."""
    out = []
    for di, d in enumerate(datas):
        for sgi in range(len(d["seg_kind"])):
            if d["seg_kind"][sgi] != "launch":
                continue
            idx = np.nonzero((d["seg"] == sgi) & d["train"])[0]
            if len(idx) < horizon_f + 8:
                continue
            go = idx[(d["throttle"][idx] > 0.3) & (d["brake"][idx] < 0.01)]
            if len(go) and go[0] - 3 >= idx[0] and go[0] + horizon_f <= idx[-1]:
                out.append((di, int(go[0])))
    return out[:max_n]


def fit_traction(params: dict, datas, horizon_s: float = 2.0,
                 grid=(0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0)) -> tuple[dict, dict]:
    """Drive-side longitudinal friction scale (both axles' mu_x_drive; braking keeps mu_x) by the speed error of
    launch rollouts. Traction-limited driving happens mostly below the speeds the axle-force stage uses (3 m/s),
    and the per-axle longitudinal force there is the least accurate (inverter torque minus wheel inertia x
    acceleration while the wheels spin up)."""
    import dynfit as F
    H = int(round(horizon_s / FRAME))
    st = launch_starts(datas, H)
    if len(st) < 5:
        return params, {"launch_starts": len(st), "note": "too few launches: unchanged"}
    base = {ax: params[ax].get("mu_x_drive", 1.0) for ax in ("tyre_front", "tyre_rear")}

    def p_of(c):
        return F.with_values(params, {f"{ax}.mu_x_drive": round(md * c, 5) for ax, md in base.items()})

    loss = {}
    for c in grid:
        pr, tr = F.simulate(p_of(c), datas, st, H)
        e = (pr["vx"] - tr["vx"]) / 0.2
        loss[c] = float(np.mean(e ** 2)) if np.isfinite(e).all() else 1e9
    g = sorted(grid)
    c0 = min(g, key=lambda c: loss[c])
    k = g.index(c0)
    if 0 < k < len(g) - 1:
        xs = np.array(g[k - 1:k + 2])
        a, b, _ = np.polyfit(xs, [loss[x] for x in xs], 2)
        if a > 0:
            c0 = float(np.clip(-b / (2 * a), xs[0], xs[-1]))
    return p_of(c0), {"launch_starts": len(st), "scale": round(c0, 4),
                      "loss_by_scale": {str(c): round(v, 3) for c, v in loss.items()}}


def fit(datas, truth, ref: dict, args, log=print) -> tuple[dict, dict]:
    """The realcar fit (format /2). `datas`: emulated views (fit input); `truth`: only for the corner-weight
    emulation (the scales measurement)."""
    import dynfit as F
    noise, seed = float(args.sensor_noise), int(args.sensor_seed)
    draws = design_draws(ref, noise, seed)
    info = {"sensors": "realcar", "noise_scale": noise, "seed": seed, "noise": NOISE}
    spec = getattr(args, "spec_prior", None)          # dynfit.load_spec_prior() of --prior-spec, or None
    pw = float(spec["weight"]) if spec else 1.0
    if spec:                       # design values from the spec instead of the emulated design data
        draws = {**draws, **{k: spec["design"][k] for k in ("wheel_inertia_f", "wheel_inertia_r", "lsd_c0",
                                                             "lsd_c1", "brake_ratio") if k in spec["design"]}}
        info["prior_spec"] = spec["source"]
    params = default_params()
    params["format"] = FORMAT_V2
    fz_static = corner_scales(truth, noise, seed)
    mass = float(fz_static.sum() / 9.81)
    L, tw = (spec["geometry"]["wheelbase"], spec["geometry"]["track_width"]) if spec else (args.wheelbase,
                                                                                         args.track_width)
    lf = float(L * (fz_static[2] + fz_static[3]) / fz_static.sum())
    params["chassis"].update({"mass": round(mass, 2), "lf": round(lf, 4), "wheelbase": L, "track_f": tw,
                              "track_r": tw, "iz": round(mass * lf * (L - lf), 2)})
    params["chassis"]["obs_vy_ref_m"] = F.fit_obs_ref(datas)
    params["surface_grip"] = 1.0
    if spec:
        params["loads"] = physical_loads(mass, fz_static, L, tw, h=spec["load"]["cg_height_m"][0],
                                         roll_front=spec["load"]["roll_front"][0])
        params["chassis"]["iz"] = round(float(spec["rollout"]["chassis.iz"][0]), 2)
        params["tyre_front"]["relax_m"] = params["tyre_rear"]["relax_m"] = float(spec["rollout"]["tyre_front.relax_m"][0])
    else:
        params["loads"] = physical_loads(mass, fz_static, L, tw)
    log("realcar statics from the corner scales; Iz prior m lf lr; loads from the statics + a CG height prior"
        + (f" (spec {spec['source']})" if spec else ""))
    params["steering"] = F.fit_steering_compliance(datas, delay=1)
    params["powertrain"]["delay_frames"] = 1
    log(f"steering (encoder) {params['steering']}")
    R = fit_wheel_radius(datas)
    pt, pinfo = fit_powertrain_rc(datas, R, draws)
    pt["delay_frames"] = 1
    params["powertrain"] = pt
    params["aero"] = fit_drag_rc(datas, mass, pt)
    br, binfo = fit_brakes_rc(datas, mass, pt, params["aero"], draws["brake_ratio"])
    params["brakes"] = br
    info.update({"powertrain": pinfo, "brakes": binfo, "aero": params["aero"]})
    log(f"realcar wheel radius {R:.4f} aero {params['aero']} brakes {binfo}")
    rinfo_all, tinfo_all, trinfo_all = [], [], []
    n_eff = sum(float(d["train"].sum()) for d in datas) / 30.0     # one independent sample per 0.5 s of driving
    for it in range(int(args.realcar_iters)):
        params["loads"]["k_v2"] = [0.0] * 4          # the samples' loads without downforce; each axle fits its own
        smp = axle_samples(datas, params)
        tf_, ti_f = fit_tyre_axle_rc(smp, 0, 700.0)
        if spec:
            tf_, ti_f = _tyre_with_prior(smp, 0, tf_, spec, n_eff, pw, info, it)
        kf = tf_.pop("_k_v2")
        params["tyre_front"] = {**tf_, "relax_m": params["tyre_front"].get("relax_m", 0.0)}
        tr_, ti_r = fit_tyre_axle_rc(smp, 1, 700.0, shared_lat_shape=params["tyre_front"])
        if spec:
            tr_, ti_r = _tyre_with_prior(smp, 1, tr_, spec, n_eff, pw, info, it, shared=params["tyre_front"])
        kr = tr_.pop("_k_v2")
        params["tyre_rear"] = {**tr_, "relax_m": params["tyre_rear"].get("relax_m", 0.0)}
        params["loads"]["k_v2"] = [kf, kf, kr, kr]
        tinfo_all.append({"front": ti_f, "rear": ti_r})
        log(f"realcar tyres (iteration {it + 1}) front {ti_f} rear {ti_r}")
        params, trinfo = fit_traction(params, datas)
        trinfo_all.append(trinfo)
        log(f"realcar traction scale from launch rollouts (iteration {it + 1}) {trinfo}")
        if args.no_rollout_fit:
            break
        rp = dict(spec["rollout"]) if spec else None
        params, rinfo = F.fit_rollout_structured(params, datas, fit_lf=False, prior=rp, prior_weight=pw)
        rinfo_all.append(rinfo)
        log(f"realcar rollout fit (iteration {it + 1}) {rinfo['fitted']} loss {rinfo['loss_final']}")
    if spec and rinfo_all:   # rollout priors: flagged (not refitted) when the penalized result still sits > 3 sigma away
        from vehicle_spec import IDENT_SIGMA_REL
        fin = {"chassis.iz": params["chassis"]["iz"], "tyre_front.relax_m": params["tyre_front"]["relax_m"]}
        bad = prior_conflicts_rollout(fin, spec["rollout"], IDENT_SIGMA_REL)
        if bad:
            info.setdefault("prior_conflicts", {}).update({f"rollout.{q}": z for q, z in bad.items()})
    info.update({"tyres": tinfo_all, "rollout_fit": rinfo_all, "traction": trinfo_all,
                 "categories": {"measured": ["mass (scales)", "static axle loads (scales)", "wheel radius",
                                             "steering map", "drive torque tables", "drag", "total brake torque"],
                                "design (emulated)": ["wheel inertias", "limited-slip coupling", "brake ratio"],
                                "prior": ["CG height", "roll stiffness split"],
                                "identified": ["tyres + downforce per axle (axle forces)",
                                               "drive-side friction scale (launch rollouts)",
                                               "Iz, relaxation (rollouts; lf stays at the scales' value)",
                                               "lateral speed grip (limit table)"]}})
    return params, info


TYRE_IDENT_REL = {"mu_y700": 0.03, "mu_x700": 0.05, "alpha_pk_deg": 0.10}   # vehicle_spec.IDENT_SIGMA_REL; ls, k_v2: none


def _tyre_with_prior(smp, axle: int, unpen: dict, spec: dict, n_eff: float, pw: float, info: dict, it: int,
                     shared: dict | None = None):
    """Penalized axle tyre fit started at the unpenalized one; priors in conflict with the unpenalized value
    (dynfit.prior_conflicts: V1's 3-sigma rule) are dropped and flagged."""
    import dynfit as F
    name = "front" if axle == 0 else "rear"
    pr = dict(spec["tyre"][name])
    ls_y, ls_x = unpen["ls_y"], unpen["ls_x"]
    fitted = {"mu_y700": unpen["mu_y"], "mu_x700": unpen["mu_x"],                # the axle fit's fz_ref is 700 N
              "alpha_pk_deg": unpen["alpha_pk_deg"], "ls_y": ls_y, "ls_x": ls_x, "k_v2": unpen.get("_k_v2", 0.0)}
    if shared is not None:            # the rear shares the front's lateral shape (peak slip angle): no prior on it
        pr.pop("alpha_pk_deg", None)
    bad = F.prior_conflicts(fitted, pr, TYRE_IDENT_REL)
    for q in bad:
        pr.pop(q)
    if bad:
        info.setdefault("prior_conflicts", {}).update({f"tyre_{name}.{q}": z for q, z in bad.items()})
    x0 = dict(unpen)
    out, ti = fit_tyre_axle_rc(smp, axle, 700.0, shared_lat_shape=shared, x0=x0, prior=pr, n_eff=n_eff, prior_weight=pw)
    ti["unpenalized"] = {k: unpen[k] for k in ("mu_y", "mu_x", "ls_y", "ls_x", "alpha_pk_deg")} | {"k_v2": unpen.get("_k_v2")}
    return out, ti


def prior_conflicts_rollout(prev: dict, prior: dict, ident_rel: dict) -> dict:
    import dynfit as F
    rel = {"chassis.iz": ident_rel.get("iz"), "tyre_front.relax_m": ident_rel.get("relax_front")}
    return F.prior_conflicts(prev, prior, rel)


def emulate_all(truth: list[dict], ref: dict, noise: float, seed: int) -> list[dict]:
    draws = design_draws(ref, noise, seed)
    return [emulate(d, ref, draws, noise, seed) for d in truth]


def ref_params(path: str) -> dict:
    from dynenv import load_params
    return copy.deepcopy(load_params(path))
