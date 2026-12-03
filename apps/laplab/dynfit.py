"""Fit the DynEnv vehicle model (dynenv.py) to logged game data and validate it.

  pixi run python apps/laplab/dynfit.py <a.npz> [<b.npz> ...] -o bridge/recordings/models/<car>_v0.json
      [--holdout <c.npz>] [--holdout-tail 0.25] [--closed-loop skid_night1,skid_night2,launch_night1]
  pixi run python apps/laplab/dynfit.py --validate-only <model.json> <a.npz> ... --closed-loop ...

Inputs are bagdata.py outputs (one row per game frame). Episodes are the armed stretches; the last
--holdout-tail of each kind of episode (skidpad laps, launch sprints) in every file is held out, as are whole
--holdout files. Fit order:
  1. chassis statics (mass, axle loads), quasi-static per-wheel load model, steering map and delay;
  2. tyres per axle, directly from per-wheel slip angle / slip ratio / load -> forces;
  3. drag, powertrain maps (front wheels, rear axle), wheel inertias, brakes, rear limited-slip coupling;
  4. CG position (lf), yaw inertia and the input delays by minimizing open-loop multi-step rollout error.
Validation (held-out data): per-wheel force R^2, load R^2, open-loop rollouts from many start points, the
steady-state cornering map, and optionally closed-loop replays of logged tuning trials (PathDriver in DynEnv on
the same course) compared with the game's results.
Outputs: the model JSON (parameters + meta + validation) and a markdown report next to it.

--structured (format laplab-dynenv/2, the "v2" fit): the input delays are fixed at the measured transport delay
(1 frame, docs/07 section 7) and what the fitted 2-frame delay absorbed is modelled physically instead: a
steering compliance lag (from the logged wheel angles), a lateral tyre relaxation length (rollout fit), and a
lateral speed grip term mu_y (1 + k vx^2) fitted with the tyres from the per-wheel forces (rear shares the
front's k: the rear never reaches its peak at speed). --limit-session then calibrates k (both axles) on the
circle-ramp limit table of an identification session (bridge/recordings/sysid/<session>), the same maneuvers
gapeval uses.

--sensors realcar (with --sensor-ref <privileged model>): fit only from signals a real car has (realcar.py emulates
IMU, GNSS/INS, wheel speeds, steering encoder, inverter torque and brake from the log, with noise, and hides wheel
loads, slip angles, slip ratios and tyre forces); validation still runs on the game's own channels.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dynenv import (FORMAT, FORMAT_V2, DynEnv, DynModel, State, TyreVec, default_params,  # noqa: E402
                    mf_b_for_peak, save_params, tyre_eval, uses_v2)

REPO = Path(__file__).resolve().parents[2]
FRAME = 1.0 / 60.0
# episode kinds: tuning runs longer than 12 s ("skidpad": also circuits), short sprints ("launch"), and the
# identification maneuvers of maneuvers.py ("maneuver", from bagdata.py --runs labels)
EPISODE_KINDS = ("skidpad", "launch", "maneuver")


# ============================================================================ data
def load_data(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        d = dict(np.load(p))
        d["src"] = Path(p).name
        out.append(prepare(d))
    return out


def prepare(d: dict) -> dict:
    """Sign conventions, validity mask and episode segments."""
    n = len(d["t"])
    t = d["t"]
    dtp = np.r_[np.nan, np.diff(t)]
    jump = np.r_[0.0, np.hypot(np.diff(d["x"]), np.diff(d["y"]))]
    ok = (d["armed"].astype(bool) & ~d["paused"].astype(bool) & np.isfinite(d["cmd_steer"])
          & np.isfinite(d["cmd_throttle"]) & np.isfinite(d["cmd_brake"]) & (np.abs(d["acc"]).max(1) < 60.0))
    seg = np.full(n, -1, dtype=int)
    sid = -1
    for i in range(n):
        if not ok[i]:
            continue
        cont = (i > 0 and seg[i - 1] >= 0 and d["epoch"][i] == d["epoch"][i - 1] and 0.008 < dtp[i] < 0.058
                and jump[i] < 1.5)
        if not cont:
            sid += 1
        seg[i] = sid
    d["seg"] = seg
    # game frames between this sample and the previous one (dropped frames show as 2 or 3)
    d["nfr"] = np.clip(np.round(np.nan_to_num(dtp, nan=FRAME) / FRAME), 1, 3).astype(int)
    d["fl"] = -d["w_fx"]          # the game's wheel Fx is negative under drive: flip to + forward
    d["ft"] = d["w_fy"]
    d["alpha"] = np.radians(d["w_slip_angle_deg"])
    d["kappa"] = d["w_slip_ratio"]
    nseg = sid + 1
    kinds, t0s, durs = [], [], []
    for s in range(nseg):
        idx = np.nonzero(seg == s)[0]
        dur = t[idx[-1]] - t[idx[0]]
        kind = "launch" if dur < 12.0 else "skidpad"
        if "man_kind" in d:            # maneuvers.py runs (bagdata.py --runs): launches stay launches
            labs = d["man_kind"][idx]
            labs = labs[labs != ""]
            if len(labs):
                vals, cnt = np.unique(labs, return_counts=True)
                kind = "launch" if vals[np.argmax(cnt)] == "launch" else "maneuver"
        kinds.append(kind)
        t0s.append(t[idx[0]])
        durs.append(dur)
    d["seg_kind"] = np.array(kinds)
    d["seg_t0"] = np.array(t0s)
    d["seg_dur"] = np.array(durs)
    return d


def split(datas: list[dict], tail: float, holdout_srcs: set[str]) -> None:
    """Marks d['train'] / d['test'] frame masks: the last `tail` of each episode kind is held out."""
    for d in datas:
        nseg = len(d["seg_kind"])
        test_seg = np.zeros(nseg, dtype=bool)
        if d["src"] in holdout_srcs:
            test_seg[:] = True
        else:
            for kind in EPISODE_KINDS:
                ids = [s for s in range(nseg) if d["seg_kind"][s] == kind and d["seg_dur"][s] > 1.0]
                ids.sort(key=lambda s: d["seg_t0"][s])
                k = int(math.ceil(tail * len(ids))) if len(ids) >= 2 else 0
                for s in ids[len(ids) - k:]:
                    test_seg[s] = True
        d["test_seg"] = test_seg
        valid = d["seg"] >= 0
        d["test"] = valid & test_seg[np.maximum(d["seg"], 0)]
        d["train"] = valid & ~d["test"]


def cat(datas: list[dict], key: str, mask_key: str) -> np.ndarray:
    return np.concatenate([d[key][d[mask_key]] for d in datas], axis=0)


def summary(datas: list[dict]) -> dict:
    out = []
    for d in datas:
        for part in ("train", "test"):
            segs = np.unique(d["seg"][d[part]])
            kinds = d["seg_kind"][segs] if len(segs) else np.array([])
            out.append({"file": d["src"], "part": part, "frames": int(d[part].sum()),
                        "episodes_skidpad": int((kinds == "skidpad").sum()),
                        "episodes_launch": int((kinds == "launch").sum()),
                        "episodes_maneuver": int((kinds == "maneuver").sum())})
    return {"files": out}


# ============================================================================ fits
def r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    v = np.var(y)
    return float(1.0 - np.mean((y - yhat) ** 2) / v) if v > 0 else float("nan")


def fit_statics(datas: list[dict]) -> dict:
    fz, v, r = [], [], []
    for d in datas:
        m = (np.abs(d["vx"]) < 0.05) & (np.abs(d["r"]) < 0.01) & (d["w_load_n"].sum(1) > 1000)
        fz.append(d["w_load_n"][m])
    fz = np.concatenate(fz)
    st = np.median(fz, axis=0)
    mass = float(st.sum() / 9.81)
    L = 1.55
    lf = float(L * (st[2] + st[3]) / st.sum())
    return {"static_fz": st.round(1).tolist(), "mass": round(mass, 2), "lf_static": round(lf, 4), "frames": len(fz)}


def ema(x: np.ndarray, seg: np.ndarray, tau: float) -> np.ndarray:
    if tau <= 0:
        return x.copy()
    a = 1.0 - math.exp(-FRAME / tau)
    o = x.copy()
    for i in range(1, len(x)):
        if seg[i] == seg[i - 1]:
            o[i] = o[i - 1] + a * (x[i] - o[i - 1])
    return o


def load_design(ax, ay, v):
    """Columns per wheel: 1, ax, ay, v^2. Coefficients symmetric left/right for ax, ay (sign) and v^2."""
    return np.c_[np.ones_like(ax), ax, ay, v * v]


def fit_loads(datas: list[dict]) -> dict:
    best = None
    for tau in (0.0, 0.015, 0.03, 0.05):
        X, Y = [], []
        for d in datas:
            m = d["train"] & (np.abs(d["vx"]) > 0.5)
            ax = ema(d["acc"][:, 0], d["seg"], tau)
            ay = ema(d["acc"][:, 1], d["seg"], tau)
            X.append(np.c_[ax, ay, d["vx"] ** 2][m])
            Y.append(d["w_load_n"][m])
        X, Y = np.concatenate(X), np.concatenate(Y)
        # unknowns: fz0[4], kax_f, kax_r, kay_f, kay_r, kv2_f, kv2_r  (left/right symmetric)
        n = len(X)
        A = np.zeros((4 * n, 10))
        b = np.zeros(4 * n)
        for w in range(4):
            rows = slice(w * n, (w + 1) * n)
            A[rows, w] = 1.0
            ax_ = 4 if w < 2 else 5
            ay_ = 6 if w < 2 else 7
            v2_ = 8 if w < 2 else 9
            A[rows, ax_] = X[:, 0]
            A[rows, ay_] = X[:, 1] * (1.0 if w % 2 else -1.0)  # left wheels lose load in a left turn (ay > 0)
            A[rows, v2_] = X[:, 2]
            b[rows] = Y[:, w]
        co = np.linalg.lstsq(A, b, rcond=None)[0]
        res = b - A @ co
        rms = float(np.sqrt(np.mean(res ** 2)))
        if best is None or rms < best[0]:
            best = (rms, tau, co)
    rms, tau, co = best
    sgn = np.array([-1.0, 1.0, -1.0, 1.0])
    return {"fz0": co[:4].round(2).tolist(),
            "k_ax": [round(co[4], 3)] * 2 + [round(co[5], 3)] * 2,
            "k_ay": (sgn * np.array([co[6], co[6], co[7], co[7]])).round(3).tolist(),
            "k_v2": [round(co[8], 4)] * 2 + [round(co[9], 4)] * 2,
            "tau_s": tau, "fz_min": 0.0, "_fit_rms_n": round(rms, 1)}


def fit_steering(datas: list[dict]) -> dict:
    """Applied wheel angle of FL/FR vs the command `delay` frames earlier (same frame index convention as the
    rollouts: physics frame j -> j+1 uses cmd[j + 1 - delay], whose wheel angle shows at frame j + 1)."""
    best = None
    for delay in (0, 1, 2, 3):
        U, A = [], []
        for d in datas:
            u = d["cmd_steer"]
            idx = np.nonzero(d["train"])[0]
            idx = idx[idx - delay >= 0]
            idx = idx[d["seg"][idx - delay] == d["seg"][idx]]
            U.append(u[idx - delay])
            A.append(d["w_steering_angle_rad"][idx, :2])
        U, A = np.concatenate(U), np.concatenate(A)
        # FL = a1 u + a2 u^2 + a3 u^3 ; FR = a1 u - a2 u^2 + a3 u^3
        M = np.vstack([np.c_[U, U * U, U ** 3], np.c_[U, -U * U, U ** 3]])
        y = np.r_[A[:, 0], A[:, 1]]
        co = np.linalg.lstsq(M, y, rcond=None)[0]
        rms = float(np.sqrt(np.mean((y - M @ co) ** 2)))
        if best is None or rms < best[0]:
            best = (rms, delay, co)
    rms, delay, co = best
    return {"poly_fl": [float(c) for c in co], "delay_frames": int(delay),
            "_fit_rms_deg": round(math.degrees(rms), 4),
            "_wheel_deg_at_full_lock": round(math.degrees(co[0] + co[2]), 3)}


def _lag(x: np.ndarray, seg: np.ndarray, a: np.ndarray | float) -> np.ndarray:
    o = x.copy()
    a = np.broadcast_to(np.asarray(a, float), x.shape[:1])
    for i in range(1, len(x)):
        if seg[i] == seg[i - 1]:
            o[i] = o[i - 1] + a[i] * (x[i] - o[i - 1])
    return o


def fit_steering_compliance(datas: list[dict], delay: int = 1, v_full: float = 2.0,
                            taus=(0.0, 0.004, 0.008, 0.010, 0.012, 0.014, 0.016, 0.020)) -> dict:
    """Steering map with the transport delay fixed and a first-order lag of the wheel angle while moving
    (time constant tau * min(1, |vx| / v_full)): logged FL/FR wheel angle vs lag(poly(cmd delayed)). The lag is
    linear, so lag(poly(u)) = a1 lag(u) + a2 lag(u^2) + a3 lag(u^3): least squares per tau on a grid.
    The model applies the lag per sub-step; the frame-level filter here uses the same per-frame decay."""
    best = None
    rows = {}
    for tau in taus:
        U, A = [], []
        for d in datas:
            u = np.nan_to_num(d["cmd_steer"])
            seg = d["seg"]
            ud = np.r_[np.zeros(delay), u[:len(u) - delay]] if delay else u
            sd = np.r_[np.full(delay, -9), seg[:len(seg) - delay]] if delay else seg
            if tau > 0:
                te = tau * np.clip(np.abs(d["vx"]) / v_full, 0.0, 1.0)
                h = FRAME / 5.0
                a = np.where(te > 1e-6, 1.0 - (1.0 - np.minimum(1.0, h / np.maximum(te, 1e-6))) ** 5, 1.0)
            else:
                a = 1.0
            feats = np.stack([_lag(ud ** k, seg, a) for k in (1, 2, 3)], 1)
            m = d["train"] & (sd == seg) & (seg >= 0) & np.isfinite(d["w_steering_angle_rad"][:, :2]).all(1)
            U.append(feats[m])
            A.append(d["w_steering_angle_rad"][m, :2])
        U, A = np.concatenate(U), np.concatenate(A)
        M = np.vstack([U, U * np.array([1.0, -1.0, 1.0])])
        y = np.r_[A[:, 0], A[:, 1]]
        co = np.linalg.lstsq(M, y, rcond=None)[0]
        rms = float(np.sqrt(np.mean((y - M @ co) ** 2)))
        rows[f"{tau * 1000:.0f}ms"] = round(math.degrees(rms), 4)
        if best is None or rms < best[0]:
            best = (rms, tau, co)
    rms, tau, co = best
    return {"poly_fl": [float(c) for c in co], "delay_frames": int(delay), "compliance_tau_s": float(tau),
            "compliance_v_full": float(v_full), "_fit_rms_deg": round(math.degrees(rms), 4),
            "_rms_by_tau_deg": rows, "_wheel_deg_at_full_lock": round(math.degrees(co[0] + co[2]), 3)}


def fit_pedal_delay(datas: list[dict]) -> int:
    best = None
    for delay in (0, 1, 2, 3):
        e = []
        for d in datas:
            idx = np.nonzero(d["train"])[0]
            idx = idx[idx - delay >= 0]
            idx = idx[d["seg"][idx - delay] == d["seg"][idx]]
            e.append(d["throttle"][idx] - d["cmd_throttle"][idx - delay])
            e.append(d["brake"][idx] - d["cmd_brake"][idx - delay])
        rms = float(np.sqrt(np.mean(np.concatenate(e) ** 2)))
        if best is None or rms < best[0]:
            best = (rms, delay)
    return best[1]


TYRE_KEYS = ["mu_y", "ls_y", "alpha_pk_deg", "c_y", "e_y", "mu_x", "ls_x", "kappa_pk", "c_x", "e_x", "mu_x_drive"]
TYRE_LO = [0.5, 0.2, 2.0, 1.05, -4.0, 0.5, 0.2, 0.02, 1.05, -4.0, 0.7]
TYRE_HI = [3.5, 1.3, 25.0, 1.95, 0.9, 3.5, 1.3, 0.8, 1.95, 0.9, 1.3]


V2_LO, V2_HI = -3.0e-4, 6.0e-4      # bounds of the lateral speed grip coefficient (1/(m/s)^2)


def tyre_samples(datas, part: str, axle: int, max_n: int = 0, seed: int = 0):
    wheels = (0, 1) if axle == 0 else (2, 3)
    cols = {k: [] for k in ("alpha", "kappa", "fz", "grip", "fl", "ft", "v")}
    for d in datas:
        m = d[part] & (d["vx"] > 2.0)   # below ~2 m/s the game's slip ratio lags (transient slip)
        for w in wheels:
            mw = m & (d["w_load_n"][:, w] > 30.0) & (np.abs(d["w_slip_angle_deg"][:, w]) < 30.0) \
                & (np.abs(d["w_slip_ratio"][:, w]) < 6.0)
            cols["alpha"].append(d["alpha"][mw, w])
            cols["kappa"].append(d["kappa"][mw, w])
            cols["fz"].append(d["w_load_n"][mw, w])
            cols["grip"].append(d["w_surface_grip"][mw, w])
            cols["fl"].append(d["fl"][mw, w])
            cols["ft"].append(d["ft"][mw, w])
            cols["v"].append(d["vx"][mw])
    out = {k: np.concatenate(v) for k, v in cols.items()}
    if max_n and len(out["fz"]) > max_n:
        rng = np.random.default_rng(seed)
        # over-represent large-slip samples (rare, informative) but at most half of the set: some sessions have
        # long stretches of locked or spinning wheels that would otherwise crowd out the small-slip range
        big = (np.abs(out["kappa"]) > 0.15) | (np.abs(out["alpha"]) > math.radians(6))
        keep = np.nonzero(big)[0]
        if len(keep) > max_n // 2:
            keep = rng.choice(keep, size=max_n // 2, replace=False)
        rest = np.nonzero(~big)[0]
        k = max(0, max_n - len(keep))
        keep = np.r_[keep, rng.choice(rest, size=min(k, len(rest)), replace=False)]
        out = {kk: vv[keep] for kk, vv in out.items()}
    return out


def tyre_from_vec(x, fz_ref, keys=TYRE_KEYS) -> dict:
    t = {k: float(v) for k, v in zip(keys, x)}
    t["fz_ref"] = float(fz_ref)
    return t


def tyre_predict(t: dict, smp: dict):
    tv = TyreVec.from_axle(t)
    k = float(t.get("mu_y_v2", 0.0) or 0.0)
    gy = np.maximum(1.0 + k * smp["v"] ** 2, 0.2) if k != 0.0 else None
    fl, ft, _ = tyre_eval(smp["alpha"], smp["kappa"], smp["fz"], smp["grip"], tv, gy)
    return fl, ft


SHAPE_Y = ("alpha_pk_deg", "c_y", "e_y")


def fit_slip_obs(datas, v_eps: float = 1.0) -> dict:
    """The game's reported slip ratio lags the wheel-speed slip (w R - v) / max(|v|, v_eps) like a relaxation length:
    k_obs += min(1, dt (|v| + v0) / sigma) (k_geo - k_obs). Grid fit on the starts of training launches (straight,
    so the wheel's longitudinal speed is vx). Drivers with traction control see this value."""
    segs = []
    for d in datas:
        for sgi in range(len(d["seg_kind"])):
            if d["seg_kind"][sgi] != "launch":
                continue
            idx = np.nonzero((d["seg"] == sgi) & d["train"])[0]
            if len(idx) > 30 and abs(d["vx"][idx[0]]) < 0.1:
                segs.append((d, idx[:150]))
    if not segs:
        return {"slip_obs_relax_m": 0.0, "slip_obs_relax_v0": 0.0, "_note": "no training launches"}
    best = None
    for sigma in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5):
        for v0 in (0.0, 0.5, 1.0):
            if sigma == 0.0 and v0 > 0.0:
                continue
            err = []
            for d, idx in segs:
                vv = np.abs(d["vx"][idx])
                dtt = np.r_[FRAME, np.diff(d["t"][idx])]
                kg = (d["w_angular_velocity_radps"][idx] * d["w_loaded_radius_m"][idx] - d["vx"][idx][:, None])                     / np.maximum(vv, v_eps)[:, None]
                k = np.zeros(4)
                ko = np.zeros_like(kg)
                for j in range(len(idx)):
                    a = 1.0 if sigma == 0.0 else min(1.0, dtt[j] * (vv[j] + v0) / sigma)
                    k = k + a * (kg[j] - k)
                    ko[j] = k
                err.append((ko - d["w_slip_ratio"][idx]) ** 2)
            e = float(np.sqrt(np.mean(np.concatenate(err))))
            if best is None or e < best[0]:
                best = (e, sigma, v0)
            if sigma == 0.0:
                e_none = e
    return {"slip_obs_relax_m": best[1], "slip_obs_relax_v0": best[2], "_rmse": round(best[0], 4),
            "_rmse_without_lag": round(e_none, 4), "_launches": len(segs)}


def fit_tyre_axle(datas, axle: int, fz_ref: float, x0: dict | None = None,
                  shared_lat_shape: dict | None = None, speed_grip: bool | float = False) -> tuple[dict, dict]:
    """shared_lat_shape: take alpha_pk, C_y, E_y from this axle (same tyre construction; the rear never runs past
    its peak in the data, so its own peak would be an extrapolation).
    speed_grip: True fits the lateral speed grip mu_y_v2 too (format /2); a number fixes it (shared value)."""
    from scipy.optimize import least_squares
    smp = tyre_samples(datas, "train", axle, max_n=60000)
    keys = list(TYRE_KEYS) + (["mu_y_v2"] if speed_grip is not False else [])
    x = np.array([(x0 or {}).get(k, v) for k, v in zip(keys, [1.5, 0.75, 7.0, 1.4, -0.5, 1.5, 0.75, 0.1,
                                                              1.5, 0.0, 1.0, 0.0])])
    shared = set(SHAPE_Y) if shared_lat_shape else set()
    if speed_grip is not False and speed_grip is not True:
        x[keys.index("mu_y_v2")] = float(speed_grip)
        shared.add("mu_y_v2")
    free = [i for i, k in enumerate(keys) if k not in shared]
    if shared_lat_shape:
        for i, k in enumerate(keys):
            if k in SHAPE_Y:
                x[i] = shared_lat_shape[k]
    sl = 1.0 / max(np.std(smp["fl"]), 1.0)
    st = 1.0 / max(np.std(smp["ft"]), 1.0)

    def full(xf):
        xv = x.copy()
        xv[free] = xf
        return xv

    # the near/past-peak samples are few but decide wheelspin and the cornering limit: weight them up
    # (only around the peak: locked or spinning wheels are plentiful in some sessions and must not dominate)
    ak, aa = np.abs(smp["kappa"]), np.abs(smp["alpha"])
    wl = 1.0 + 3.0 * ((ak > 0.06) & (ak < 0.6))
    wt = 1.0 + 3.0 * ((aa > math.radians(5.0)) & (aa < math.radians(12.0)))
    if speed_grip is True:   # the few fast near-peak samples identify the speed term: weight them up
        wt = wt * (1.0 + 3.0 * ((smp["v"] > 16.0) & (aa > math.radians(4.0))))

    def res(xf):
        fl, ft = tyre_predict(tyre_from_vec(full(xf), fz_ref, keys), smp)
        return np.r_[(fl - smp["fl"]) * sl * wl, (ft - smp["ft"]) * st * wt]

    lo_all, hi_all = list(TYRE_LO) + [V2_LO], list(TYRE_HI) + [V2_HI]
    lo, hi = np.array(lo_all[:len(keys)])[free], np.array(hi_all[:len(keys)])[free]
    sol = least_squares(res, np.clip(x[free], lo, hi), bounds=(lo, hi), loss="soft_l1", f_scale=0.3, max_nfev=400,
                        x_scale="jac")
    t = tyre_from_vec(full(sol.x), fz_ref, keys)
    fl, ft = tyre_predict(t, smp)
    info = {"n": len(smp["fz"]), "r2_long_train": round(r2(smp["fl"], fl), 4),
            "r2_lat_train": round(r2(smp["ft"], ft), 4), "nfev": int(sol.nfev)}
    return {k: (round(v, 8) if k == "mu_y_v2" else round(v, 5)) for k, v in t.items()}, info


def fit_drag(datas, mass: float, steer: dict) -> dict:
    """Body-x force balance: sum of wheel forces (body frame) - m ax = drag(v) = c v^2 + f0."""
    Y, V = [], []
    for d in datas:
        m = d["train"] & (d["vx"] > 2.0) & (np.abs(d["r"]) < 0.3)
        dl = d["w_steering_angle_rad"]
        fxb = d["fl"] * np.cos(dl) - d["ft"] * np.sin(dl)
        Y.append((fxb.sum(1) - mass * d["acc"][:, 0])[m])
        V.append(d["vx"][m])
    Y, V = np.concatenate(Y), np.concatenate(V)
    A = np.c_[V * V, np.ones_like(V)]
    co = np.linalg.lstsq(A, Y, rcond=None)[0]
    return {"drag_n_per_v2": round(max(float(co[0]), 0.0), 4), "rolling_n": round(max(float(co[1]), 0.0), 2),
            "_raw": [round(float(c), 4) for c in co], "_n": len(V)}


def mass_checks(datas) -> dict:
    """Mass from the lateral and longitudinal force balances (wheel forces in the wheel frame -> body)."""
    ay, fy, ax, fx = [], [], [], []
    for d in datas:
        m = d["train"] & (d["vx"] > 4.0)
        dl = d["w_steering_angle_rad"]
        fyb = (d["fl"] * np.sin(dl) + d["ft"] * np.cos(dl)).sum(1)
        fxb = (d["fl"] * np.cos(dl) - d["ft"] * np.sin(dl)).sum(1)
        ay.append(d["acc"][m, 1]); fy.append(fyb[m]); ax.append(d["acc"][m, 0]); fx.append(fxb[m])
    ay, fy, ax, fx = map(np.concatenate, (ay, fy, ax, fx))
    m_lat = float(np.dot(ay, fy) / np.dot(ay, ay))
    A = np.c_[ax, np.ones_like(ax)]
    m_lon = float(np.linalg.lstsq(A, fx, rcond=None)[0][0])
    return {"mass_from_lateral_balance": round(m_lat, 1), "mass_from_longitudinal_balance": round(m_lon, 1),
            "r2_lateral_balance": round(r2(fy, m_lat * ay), 4)}


THR_KNOTS = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9, 1.0]
V_KNOTS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]


def bilinear_weights(knots, x):
    knots = np.asarray(knots)
    x = np.clip(x, knots[0], knots[-1])
    i = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    f = (x - knots[i]) / (knots[i + 1] - knots[i])
    return i, f


def fit_powertrain(datas, R: float) -> tuple[dict, dict, dict]:
    """Linear least squares for the torque tables (front wheel, rear axle), wheel inertias, brake gains.
    Per front wheel:  T_f(thr, v) - J_f wdot - kb_f brake sgn(w) = R_i F_long_i
    Rear axle:        T_r(thr, v) - J_r (wdot_RL + wdot_RR) - kb_r brake (sgn RL + sgn RR) = sum R_i F_long_i"""
    nt, nv = len(THR_KNOTS), len(V_KNOTS)
    ncell = nt * nv
    n_unk = 2 * ncell + 4        # table_f, table_r, J_f, J_r, kb_f, kb_r
    ATA = np.zeros((n_unk, n_unk))
    ATb = np.zeros(n_unk)
    used = 0
    for d in datas:
        m0 = d["train"] & (d["gear"] >= 1)
        t = d["t"]
        w = d["w_angular_velocity_radps"]
        wd = np.zeros_like(w)
        for s in np.unique(d["seg"][m0]):
            idx = np.nonzero(d["seg"] == s)[0]
            if len(idx) < 5:
                continue
            for k in range(4):
                wd[idx, k] = np.gradient(w[idx, k], t[idx])
        Rl = d["w_loaded_radius_m"]
        thr, brk, v = d["throttle"], d["brake"], np.abs(d["vx"])
        locked = (np.abs(w) < 1.0) & (brk[:, None] > 0.0)
        m = m0 & ~(locked.any(1)) & ~((thr > 0.01) & (brk > 0.01)) & (np.abs(wd).max(1) < 400)
        idx = np.nonzero(m)[0]
        ti, tf_ = bilinear_weights(THR_KNOTS, thr[idx])
        vi, vf = bilinear_weights(V_KNOTS, v[idx])
        n = len(idx)
        cells = [(ti, vi, (1 - tf_) * (1 - vf)), (ti, vi + 1, (1 - tf_) * vf), (ti + 1, vi, tf_ * (1 - vf)),
                 (ti + 1, vi + 1, tf_ * vf)]
        # weight launches (rare, high-information) up, the low-speed part most
        wt = np.where(v[idx] < 6.0, 5.0, np.where(thr[idx] > 0.5, 3.0, 1.0))
        for eq in ("FL", "FR", "R"):
            A = np.zeros((n, n_unk))
            off = 0 if eq != "R" else ncell
            for a, b_, wgt in cells:
                np.add.at(A, (np.arange(n), off + a * nv + b_), wgt)
            if eq == "R":
                A[:, 2 * ncell + 1] = -(wd[idx, 2] + wd[idx, 3])
                A[:, 2 * ncell + 3] = -brk[idx] * (np.sign(w[idx, 2]) + np.sign(w[idx, 3]))
                y = Rl[idx, 2] * d["fl"][idx, 2] + Rl[idx, 3] * d["fl"][idx, 3]
            else:
                k = 0 if eq == "FL" else 1
                A[:, 2 * ncell] = -wd[idx, k]
                A[:, 2 * ncell + 2] = -brk[idx] * np.sign(w[idx, k])
                y = Rl[idx, k] * d["fl"][idx, k]
            Aw = A * wt[:, None]
            ATA += Aw.T @ A
            ATb += Aw.T @ y
        used += n
    # coast prior: the throttle-0 row from frames with neither pedal (few), so braking frames do not leak in
    c_f, c_r = [], []
    for d in datas:
        m = d["train"] & (d["throttle"] < 0.02) & (d["brake"] < 0.005) & (np.abs(d["vx"]) > 2.0) & (d["gear"] >= 1)
        Rl = d["w_loaded_radius_m"]
        c_f.append((Rl[:, :2] * d["fl"][:, :2])[m].ravel())
        c_r.append((Rl[:, 2] * d["fl"][:, 2] + Rl[:, 3] * d["fl"][:, 3])[m])
    c_f, c_r = np.concatenate(c_f), np.concatenate(c_r)
    t0_f = float(np.median(c_f)) if len(c_f) >= 10 else 0.0
    t0_r = float(np.median(c_r)) if len(c_r) >= 10 else 0.0
    reg = []
    rhs = []
    w0 = math.sqrt(2.0e4)
    # only where those frames exist (cornering speeds): at launch speeds the game's throttle-0 torque is a strong
    # regen at low speed in the logs, which the launch frames themselves determine
    for off, t0 in ((0, t0_f), (ncell, t0_r)):
        for j in range(nv):
            if V_KNOTS[j] < 4.0:
                continue
            row = np.zeros(n_unk)
            row[off + j] = w0
            reg.append(row)
            rhs.append(w0 * t0)
    # regularization: smoothness along v and thr (second differences), weak ridge
    lam_v, lam_t, ridge = 40.0, 40.0, 1e-3
    for off in (0, ncell):
        for i in range(nt):
            for j in range(1, nv - 1):
                row = np.zeros(n_unk)
                row[off + i * nv + j - 1], row[off + i * nv + j], row[off + i * nv + j + 1] = 1, -2, 1
                reg.append(row * math.sqrt(lam_v))
        for j in range(nv):
            for i in range(1, nt - 1):
                row = np.zeros(n_unk)
                row[off + (i - 1) * nv + j], row[off + i * nv + j], row[off + (i + 1) * nv + j] = 1, -2, 1
                reg.append(row * math.sqrt(lam_t))
    Rg = np.array(reg)
    rhs = np.r_[np.array(rhs), np.zeros(len(reg) - len(rhs))]
    ATA += Rg.T @ Rg + ridge * np.eye(n_unk)
    ATb += Rg.T @ rhs
    sol = np.linalg.solve(ATA, ATb)
    tab_f = sol[:ncell].reshape(nt, nv)
    tab_r = sol[ncell:2 * ncell].reshape(nt, nv)
    J_f, J_r, kb_f, kb_r = sol[2 * ncell:]
    pt = {"thr_knots": THR_KNOTS, "v_knots": V_KNOTS,
          "front_wheel_nm": tab_f.round(2).tolist(), "rear_axle_nm": tab_r.round(2).tolist(),
          "power_limit_w": 0.0, "wheel_inertia_f": round(float(max(J_f, 0.05)), 4),
          "wheel_inertia_r": round(float(max(J_r / 2.0, 0.05)), 4), "wheel_radius": R, "rolling_nm": 0.0}
    br = {"front_nm": round(float(kb_f), 2), "rear_nm": round(float(kb_r), 2)}
    info = {"frames": used, "J_f": float(J_f), "J_r_axle": float(J_r), "coast_nm_front_wheel": round(t0_f, 2),
            "coast_nm_rear_axle": round(t0_r, 2), "coast_frames": int(len(c_r))}
    return pt, br, info


def fit_lsd(datas, pt: dict) -> dict:
    """Rear coupling: R(Fl_RL - Fl_RR) + J (wdot_RL - wdot_RR) = -2 (c0 + c1 |T_r|) (w_RL - w_RR)."""
    from dynenv import Table2
    tab = Table2(pt["thr_knots"], pt["v_knots"], pt["rear_axle_nm"])
    J = pt["wheel_inertia_r"]
    rows, ys = [], []
    for d in datas:
        m0 = d["train"] & (d["gear"] >= 1) & (d["brake"] < 0.01) & (d["vx"] > 3)
        t = d["t"]
        w = d["w_angular_velocity_radps"]
        wd = np.zeros((len(t), 2))
        for s in np.unique(d["seg"][m0]):
            idx = np.nonzero(d["seg"] == s)[0]
            if len(idx) >= 5:
                wd[idx, 0] = np.gradient(w[idx, 2], t[idx])
                wd[idx, 1] = np.gradient(w[idx, 3], t[idx])
        Rl = d["w_loaded_radius_m"]
        dw = w[:, 2] - w[:, 3]
        tr = tab(d["throttle"], np.abs(d["vx"]))
        y = Rl[:, 2] * d["fl"][:, 2] - Rl[:, 3] * d["fl"][:, 3] + J * (wd[:, 0] - wd[:, 1])
        m = m0 & (np.abs(dw) > 0.5)
        rows.append(np.c_[-2 * dw, -2 * dw * np.abs(tr)][m])
        ys.append(y[m])
    A, y = np.concatenate(rows), np.concatenate(ys)
    co = np.linalg.lstsq(A, y, rcond=None)[0]
    return {"lsd_c0": round(float(max(co[0], 0.0)), 4), "lsd_c1": round(float(max(co[1], 0.0)), 5),
            "_r2": round(r2(y, A @ co), 3), "_n": len(y)}


# ============================================================================ rollouts
def rollout_starts(datas, part: str, horizon_f: int, every_f: int, max_n: int = 0, seed: int = 0,
                   min_speed: float = 1.0):
    """(data index, frame index) of start points with `horizon_f` frames of the same segment after them."""
    out = []
    for di, d in enumerate(datas):
        seg = d["seg"]
        mask = d[part]
        n = len(seg)
        i = 0
        while i < n - horizon_f - 2:
            if mask[i] and seg[i] >= 0 and seg[i + horizon_f] == seg[i] and mask[i + horizon_f] \
                    and i - 3 >= 0 and seg[i - 3] == seg[i] and abs(d["vx"][i]) >= min_speed:
                out.append((di, i))
                i += every_f
            else:
                i += 1
    if max_n and len(out) > max_n:
        rng = np.random.default_rng(seed)
        out = [out[k] for k in sorted(rng.choice(len(out), size=max_n, replace=False))]
    return out


def simulate(params: dict, datas, starts, horizon_f: int):
    """Open-loop rollouts with the recorded commands. Returns predicted and logged arrays (B, H+1)."""
    model = DynModel(params)
    ds = int(params["steering"]["delay_frames"])
    dp = int(params["powertrain"]["delay_frames"])
    B = len(starts)
    s = State(B)
    g = lambda k, off=0: np.array([datas[di][k][i + off] for di, i in starts])  # noqa: E731
    model.set_rear_axle_pose(s, g("x"), g("y"), g("yaw"))
    s.vx = g("vx")
    model.set_from_obs_vy(s, g("vy"), g("r"))
    s.omega = np.array([datas[di]["w_angular_velocity_radps"][i] for di, i in starts])
    s.ax_f = np.array([datas[di]["acc"][i, 0] for di, i in starts])
    s.ay_f = np.array([datas[di]["acc"][i, 1] for di, i in starts])
    s.gear_on = g("gear") >= 1
    s.thr_f = g("throttle")
    if model.steer_tau > 0.0:      # format /2 lag states start at the logged wheel angles / slip angles
        wa = np.array([np.nan_to_num(datas[di]["w_steering_angle_rad"][i]) for di, i in starts])
        s.delta_c = np.c_[wa[:, :2], np.zeros((B, 2))]
    if model.relax_on:     # realcar data has no slip angles: NaN starts the lag at the model's own slip angle
        s.alpha_rel = np.array([datas[di]["alpha"][i] if datas[di].get("sensors") == "realcar"
                                else np.nan_to_num(datas[di]["alpha"][i]) for di, i in starts])
    if model.thermal_on:   # tyre temperatures start at the measured ones (thermal block; NaN: the model's t_init)
        s.t_tyre = np.array([datas[di]["tyre_core_c"][i] if "tyre_core_c" in datas[di] else np.full(4, np.nan)
                             for di, i in starts], dtype=float)
    keys = ("x", "y", "yaw", "vx", "vy", "r")
    pred = {k: np.zeros((B, horizon_f + 1)) for k in keys}
    true = {k: np.zeros((B, horizon_f + 1)) for k in keys}

    def record(j):
        x, y = model.rear_axle_xy(s)
        pred["x"][:, j], pred["y"][:, j], pred["yaw"][:, j] = x, y, s.psi
        pred["vx"][:, j], pred["vy"][:, j], pred["r"][:, j] = s.vx, model.obs_vy(s), s.r
        for k in keys:
            true[k][:, j] = g(k, j)

    record(0)
    for j in range(horizon_f):
        u = g("cmd_steer", j + 1 - ds)
        thr = g("cmd_throttle", j + 1 - dp)
        brk = g("cmd_brake", j + 1 - dp)
        s.gear_on = g("gear", j + 1) >= 1
        nfr = g("nfr", j + 1)
        for k in range(int(nfr.max())):
            if k == 0:
                model.frame(s, u, thr, brk)
            else:  # a dropped frame: only the starts that skipped one advance again (same inputs)
                more = nfr > k
                s2 = s.copy()
                model.frame(s2, u, thr, brk)
                for name, val in s2.__dict__.items():
                    cur = getattr(s, name)
                    m_ = more.reshape((-1,) + (1,) * (cur.ndim - 1))
                    setattr(s, name, np.where(m_, val, cur))
        record(j + 1)
    return pred, true


def rollout_errors(pred, true, horizons_s=(0.5, 1.0, 2.0)) -> dict:
    H = pred["x"].shape[1] - 1
    pos = np.hypot(pred["x"] - true["x"], pred["y"] - true["y"])
    out = {"starts": int(pred["x"].shape[0]), "horizon_s": round(H * FRAME, 3)}
    for h in horizons_s:
        j = min(int(round(h / FRAME)), H)
        out[f"pos_err_{h:g}s_median_m"] = round(float(np.median(pos[:, j])), 4)
        out[f"pos_err_{h:g}s_p90_m"] = round(float(np.percentile(pos[:, j], 90)), 4)
    out["yaw_rate_rmse_radps"] = round(float(np.sqrt(np.mean((pred["r"] - true["r"]) ** 2))), 4)
    out["vy_rmse_mps"] = round(float(np.sqrt(np.mean((pred["vy"] - true["vy"]) ** 2))), 4)
    out["vx_rmse_mps"] = round(float(np.sqrt(np.mean((pred["vx"] - true["vx"]) ** 2))), 4)
    dyaw = (pred["yaw"] - true["yaw"] + np.pi) % (2 * np.pi) - np.pi
    out["yaw_rmse_deg"] = round(float(np.degrees(np.sqrt(np.mean(dyaw ** 2)))), 3)
    return out


def rollout_loss(pred, true) -> float:
    er = (pred["r"] - true["r"]) / 0.05
    ev = (pred["vy"] - true["vy"]) / 0.1
    ex = (pred["vx"] - true["vx"]) / 0.2
    # lateral position error in the logged heading frame
    dx, dy = pred["x"] - true["x"], pred["y"] - true["y"]
    lat = -np.sin(true["yaw"]) * dx + np.cos(true["yaw"]) * dy
    el = lat / 0.2
    tot = np.mean(er ** 2 + ev ** 2 + ex ** 2 + el ** 2)
    return float(tot) if np.isfinite(tot) else 1e9


def with_values(params: dict, values: dict) -> dict:
    p = copy.deepcopy(params)
    for k, v in values.items():
        sec, key = k.split(".")
        p[sec][key] = v
    return p


TRANSIENT_KINDS = ("step_steer", "ramp_steer", "steer_chirp", "steer_prbs", "sine_dwell", "lane_change")


def transient_starts(datas, part: str, horizon_f: int, every_f: int = 6, max_n: int = 400, seed: int = 5):
    """Rollout starts inside steering-transient maneuvers (maneuvers.py / sysid_catalog.py labels)."""
    st = rollout_starts(datas, part, horizon_f, every_f, max_n=0, seed=seed, min_speed=3.0)
    st = [(di, i) for di, i in st if "man_kind" in datas[di] and datas[di]["man_kind"][i] in TRANSIENT_KINDS
          and datas[di]["man_kind"][i + horizon_f] == datas[di]["man_kind"][i]]
    if max_n and len(st) > max_n:
        rng = np.random.default_rng(seed)
        st = [st[k] for k in sorted(rng.choice(len(st), size=max_n, replace=False))]
    return st


# ----------------------------------------------------------------------------------------------- spec priors
def load_spec_prior(path: str, weight: float = 1.0) -> dict:
    """Vehicle spec (vehicle_spec.py, docs/15) -> the priors dynfit uses (--prior-spec): values and 1-sigma for the
    rollout stage (Iz, relaxation length), the axle tyre stage (friction at 700 N, load-sensitivity exponents, peak
    slip angle, downforce per wheel) and the realcar load model (CG height, roll stiffness split), plus the design
    values (wheel inertias, limited slip, brake ratio). Sigma: a quarter of the spec's uncertainty range (as
    vehicle_spec.prior_sigmas)."""
    import vehicle_spec as V
    spec = V.resolve_tyres(json.loads(Path(path).read_text(encoding="utf-8")))
    pri = V.dynfit_priors(spec)
    model = V.build_model(spec)
    rng = V.dr_ranges(spec)

    def rel(leaf, default=0.1):
        r = rng.get(leaf)
        return default if r is None else (r["hi"] - r["lo"]) / 4.0 / max(abs(r["nominal"]), 1e-9)

    tyre = {}
    kv2 = model["loads"]["k_v2"]
    bal = V.val(spec, "aero.balance_front") if rng.get("aero.balance_front") else 0.5
    r_cla, r_bal = rel("aero.cla_m2"), rel("aero.balance_front")
    for ax, key, w in (("front", "tyre_front", 0), ("rear", "tyre_rear", 2)):
        t = pri["init"][key]
        r_b = r_bal if ax == "front" else r_bal * bal / max(1.0 - bal, 1e-6)
        tyre[ax] = {"mu_y700": (t["mu_y"], rel(f"tyres.{ax}.mu_y_peak") * t["mu_y"]),
                    "mu_x700": (t["mu_x"], rel(f"tyres.{ax}.mu_x_peak") * t["mu_x"]),
                    "ls_y": (t["ls_y"], rel(f"tyres.{ax}.load_sens_exp_y") * t["ls_y"]),
                    "ls_x": (t["ls_x"], rel(f"tyres.{ax}.load_sens_exp_x") * t["ls_x"]),
                    "alpha_pk_deg": (t["alpha_pk_deg"], rel(f"tyres.{ax}.alpha_peak_deg") * t["alpha_pk_deg"]),
                    "k_v2": (float(kv2[w]), math.hypot(r_cla, r_b) * abs(float(kv2[w])))}
    ra = pri["realcar_args"]
    return {"source": Path(path).name, "weight": float(weight), "tyre": tyre,
            "rollout": {"chassis.iz": (pri["init"]["iz"], pri["sigma"]["iz"]),
                        "tyre_front.relax_m": (pri["init"]["relax_m"], pri["sigma"]["relax_front"])},
            "load": {"cg_height_m": (ra["cg_height_m"], rel("chassis.cg_height_m") * ra["cg_height_m"]),
                     "roll_front": (ra["roll_front"], rel("suspension.roll_stiffness_front_share") * ra["roll_front"])},
            "geometry": {"wheelbase": ra["wheelbase"], "track_width": ra["track_width"]},
            "design": dict(pri["design"])}


def prior_conflicts(fitted: dict, prior: dict, ident_rel: dict, k: float = 3.0) -> dict:
    """V1's rule (vehicle_spec.fuse): a prior more than k sigma (prior and identification combined) from the value
    the data identified on its own is wrong for this car: dropped and flagged. Quantities without an
    identification sigma (not identifiable from these sensors) keep their prior."""
    out = {}
    for q, (xp, sp) in prior.items():
        if q not in fitted or ident_rel.get(q) is None:
            continue
        si = ident_rel[q] * max(abs(fitted[q]), 1e-9)
        z = abs(fitted[q] - xp) / max(math.hypot(sp, si), 1e-12)
        if z > k:
            out[q] = round(float(z), 2)
    return out


def fit_rollout_structured(params: dict, datas, horizon_s: float = 1.0, n_starts: int = 400,
                           relax_grid=(0.0, 0.1, 0.2, 0.3, 0.45, 0.6), min_transient: int = 50,
                           fit_lf: bool = True, prior: dict | None = None,
                           prior_weight: float = 1.0) -> tuple[dict, dict]:
    """Format /2: the delays stay at the transport delay (1 frame).
    Relaxation length (both axles): when the data has at least `min_transient` start points in steering-transient
    maneuvers (step / ramp / chirp / PRBS / sine-dwell / lane change), it is chosen on those alone (0.5 s rollouts:
    the relaxation length shows in the transient response; long rollouts from fast steady corners otherwise
    dominate the loss), then lf and Iz by the general 1 s rollout loss. Without such data: grid, then lf, Iz and
    the relaxation length together (Nelder-Mead). fit_lf=False keeps lf (measured on scales).
    prior: {param name: (value, sigma)} (load_spec_prior()['rollout']): adds prior_weight * sum(((x - xp) / sp)^2)
    to the rollout loss (the loss is a sum of normalized squared errors, so one prior sigma costs as much as one
    normaliser of error)."""
    from scipy.optimize import minimize
    H = int(round(horizon_s / FRAME))
    starts = rollout_starts(datas, "train", H, every_f=15, max_n=n_starts, seed=1, min_speed=3.0)
    Ht = int(round(0.5 / FRAME))
    tstarts = transient_starts(datas, "train", Ht)
    use_t = len(tstarts) >= min_transient
    info = {"starts": len(starts), "horizon_s": horizon_s, "relax_grid": {}, "transient_starts": len(tstarts),
            "relax_from": "transient maneuvers (0.5 s)" if use_t else "general rollouts"}

    prior = dict(prior or {})

    def penalty(v: dict) -> float:
        return prior_weight * sum(((v[q] - xp) / max(sp, 1e-12)) ** 2 for q, (xp, sp) in prior.items() if q in v)

    def loss_of(p, st=starts, h=H):
        pr, tr = simulate(p, datas, st, h)
        return rollout_loss(pr, tr)

    for sg in relax_grid:
        pv = with_values(params, {"tyre_front.relax_m": sg, "tyre_rear.relax_m": sg})
        info["relax_grid"][str(sg)] = round((loss_of(pv, tstarts, Ht) if use_t else loss_of(pv))
                                            + penalty({"tyre_front.relax_m": sg}), 3)
    sg0 = float(min(relax_grid, key=lambda k: info["relax_grid"][str(k)]))
    if use_t:        # refine on the transient set: parabola through the best grid point and its neighbours
        g = sorted(relax_grid)
        k = g.index(sg0)
        if 0 < k < len(g) - 1:
            xs = np.array(g[k - 1:k + 2])
            ys = np.array([info["relax_grid"][str(v)] for v in xs])
            a, b, _ = np.polyfit(xs, ys, 2)
            if a > 0:
                sg0 = float(np.clip(-b / (2 * a), xs[0], xs[-1]))
        params = with_values(params, {"tyre_front.relax_m": round(sg0, 4), "tyre_rear.relax_m": round(sg0, 4)})
        names = ["chassis.lf", "chassis.iz"]
        x0 = np.array([params["chassis"]["lf"], params["chassis"]["iz"]])
        scale = np.array([0.05, 40.0])
        lo, hi = np.array([0.55, 40.0]), np.array([1.0, 500.0])
    else:
        names = ["chassis.lf", "chassis.iz", "tyre_front.relax_m"]
        x0 = np.array([params["chassis"]["lf"], params["chassis"]["iz"], sg0])
        scale = np.array([0.05, 40.0, 0.1])
        lo, hi = np.array([0.55, 40.0, 0.0]), np.array([1.0, 500.0, 1.0])
    if not fit_lf:
        names, x0, scale, lo, hi = names[1:], x0[1:], scale[1:], lo[1:], hi[1:]
    nd = len(names)

    def f(z):
        x = np.clip(x0 + z * scale, lo, hi)
        v = dict(zip(names, x))
        if "tyre_front.relax_m" in v:
            v["tyre_rear.relax_m"] = v["tyre_front.relax_m"]
        return loss_of(with_values(params, v)) + penalty(v)

    t0 = time.time()
    sol = minimize(f, np.zeros(nd), method="Nelder-Mead",
                   options={"xatol": 0.02, "fatol": 2e-3, "maxfev": 160,
                            "initial_simplex": np.vstack([np.zeros(nd), np.eye(nd)])})
    x = np.clip(x0 + sol.x * scale, lo, hi)
    fitted = {k: float(v) for k, v in zip(names, x)}
    if "tyre_front.relax_m" in fitted:
        fitted["tyre_rear.relax_m"] = fitted["tyre_front.relax_m"]
    else:
        fitted["tyre_front.relax_m"] = fitted["tyre_rear.relax_m"] = sg0
    p_new = with_values(params, {k: round(v, 4) for k, v in fitted.items()})
    info.update({"loss_initial": round(float(f(np.zeros(nd))), 3), "loss_final": round(float(sol.fun), 3),
                 "nfev": int(sol.nfev), "seconds": round(time.time() - t0, 1),
                 "fitted": {k: round(v, 4) for k, v in fitted.items()}, "delay_frames": 1})
    if prior:
        info["prior"] = {q: [round(float(xp), 5), round(float(sp), 5)] for q, (xp, sp) in prior.items()}
    return p_new, info


def limit_table_game(session: str) -> dict:
    """Game circle-ramp limit table of an identification session (gapeval's definition), at every circle radius
    the session has (campaign sessions add large circles to gapeval's 8 / 12 / 20 / 35 m)."""
    import gapeval as ge
    sdir = Path(session) if Path(session).is_dir() else ge.SYSID / session
    runs = [json.loads(l) for l in (sdir / "runs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    ok = [r for r in runs if r.get("kind") == "circle" and r.get("status") == "ok" and r.get("ay_max")]
    radii = sorted({float(r["params"]["r"]) for r in ok})
    # a large circle whose ramp ended at the car's top speed measured the top speed, not the grip: leave it out
    # (campaign sessions store the probed top speed in probe.json)
    dropped = []
    probe = sdir / "probe.json"
    if probe.exists():
        v_top = float(json.loads(probe.read_text(encoding="utf-8")).get("v_top") or 0.0)
        if v_top > 0:
            for R in list(radii):
                vm = np.median([r["v_max"] for r in ok if float(r["params"]["r"]) == R and r.get("v_max")] or [0.0])
                if vm >= 0.93 * v_top:
                    radii.remove(R)
                    dropped.append(R)
    return {"game": ge.game_limit_table(runs, radii or ge.DEFAULT_RADII), "area": meta.get("area"),
            "speed_limited_radii": dropped}


def _limit_job(job):
    import maneuvers as mv
    params, area_d, mp = job
    env = DynEnv(copy.deepcopy(params))
    rec = mv.run_maneuver(env, mv.make("circle", **mp), mv.Area(**area_d), env.vehicle, mv.RunConfig(traj_hz=0.0))
    return float(mp["r"]), rec["status"], rec["ay_max"]


def model_limit_table(params: dict, lt: dict, workers: int = 4) -> dict[float, float]:
    """Model limit lateral acceleration per radius: the game's circle maneuvers driven in DynEnv (median)."""
    from lowprio import low_priority_pool
    seen, jobs = set(), []
    for R, g in lt["game"].items():
        for prm in g["params"]:
            if (prm["r"], prm["dir"]) not in seen:     # repeats of a run are identical in DynEnv
                seen.add((prm["r"], prm["dir"]))
                jobs.append((params, lt["area"], prm))
    with low_priority_pool(workers) as ex:
        res = list(ex.map(_limit_job, jobs))
    out = {}
    for R in lt["game"]:
        ok = [a for r, st, a in res if abs(r - R) < 1e-6 and st == "ok"] or [a for r, st, a in res if abs(r - R) < 1e-6]
        out[R] = float(np.median(ok)) if ok else float("nan")
    return out


def calibrate_speed_grip(params: dict, session: str, workers: int = 4, log=print,
                         peak_range: float = 0.05) -> tuple[dict, dict]:
    """Calibrates the lateral limit on the game's limit table: a common scale c of the peak (mu_y and alpha_pk
    together, both axles: same cornering stiffness) and the speed coefficient k (both axles), by least squares on
    the limit lateral acceleration at every radius (two unknowns, four or more radii). Small changes only (c within
    +-peak_range: 5 % by default; the realcar fit, whose peak comes from reconstructed axle forces, allows more)."""
    lt = limit_table_game(session)
    radii = sorted(lt["game"])
    g = np.array([lt["game"][R]["ay_med"] for R in radii])
    base_f, base_r = params["tyre_front"]["mu_y"], params["tyre_rear"]["mu_y"]
    apk_f, apk_r = params["tyre_front"]["alpha_pk_deg"], params["tyre_rear"]["alpha_pk_deg"]
    k0 = float(params["tyre_front"].get("mu_y_v2", 0.0) or 0.0)
    hist = []

    def p_of(z):
        c, k = 1.0 + 0.05 * float(z[0]), k0 + 1e-4 * float(z[1])
        # c scales the peak friction and the peak slip angle together: the cornering stiffness (initial slope,
        # well identified by the per-wheel forces and the rollouts) stays, only the limit moves
        return with_values(params, {"tyre_front.mu_y": round(base_f * c, 5), "tyre_rear.mu_y": round(base_r * c, 5),
                                    "tyre_front.alpha_pk_deg": round(apk_f * c, 5),
                                    "tyre_rear.alpha_pk_deg": round(apk_r * c, 5),
                                    "tyre_front.mu_y_v2": round(k, 8), "tyre_rear.mu_y_v2": round(k, 8)})

    def res(z):
        m = model_limit_table(p_of(z), lt, workers)
        e = np.array([m[R] for R in radii]) - g
        hist.append({"z": [round(float(v), 4) for v in z], "err": e.round(3).tolist()})
        log(f"  limit calibration z {np.round(z, 3)} ay err {e.round(3)}")
        return e

    # Gauss-Newton with explicit finite steps (the limit of a maneuver is a step function of the parameters at
    # small changes: scipy's relative steps would see a zero Jacobian); 2-3 iterations, damped
    z = np.zeros(2)
    e = res(z)
    steps = np.array([0.4, 0.5])            # 2 % of mu_y, 5e-5 of the speed coefficient
    for _ in range(3):
        if np.max(np.abs(e)) < 0.1:
            break
        J = np.zeros((len(e), 2))
        for j in range(2):
            dz = np.zeros(2)
            dz[j] = steps[j]
            J[:, j] = (res(z + dz) - e) / steps[j]
        dzn = np.linalg.solve(J.T @ J + 0.05 * np.eye(2), -J.T @ e)
        zc = peak_range / 0.05
        z_new = np.clip(z + dzn, [-zc, -3.0], [zc, 4.0])
        e_new = res(z_new)
        if np.sum(e_new ** 2) >= np.sum(e ** 2):
            break
        z, e = z_new, e_new
    best = min(hist, key=lambda h: float(np.sum(np.square(h["err"]))))
    z = np.array(best["z"])
    p = p_of(z)
    return p, {"session": session, "radii": radii, "speed_limited_radii": lt.get("speed_limited_radii", []),
               "game_ay": g.round(3).tolist(), "steps": hist,
               "mu_scale": round(1.0 + 0.05 * float(z[0]), 4), "speed_coef_change": round(1e-4 * float(z[1]), 8),
               "final_err": best["err"]}


def fit_rollout(params: dict, datas, horizon_s: float = 1.0, n_starts: int = 400,
                fit_mu: bool = False) -> tuple[dict, dict]:
    """lf, Iz (and the delays) by multi-step rollout error. fit_mu also scales the axles' lateral friction: it
    lowers the rollout loss, but the scales it finds change direction between sessions (they absorb unmodelled
    balance effects) and contradict the per-wheel force fit, so it is off by default."""
    from scipy.optimize import minimize
    H = int(round(horizon_s / FRAME))
    starts = rollout_starts(datas, "train", H, every_f=15, max_n=n_starts, seed=1, min_speed=3.0)
    names = ["chassis.lf", "chassis.iz", "tyre_front.mu_y", "tyre_rear.mu_y"]
    x0 = np.array([params["chassis"]["lf"], params["chassis"]["iz"], params["tyre_front"]["mu_y"],
                   params["tyre_rear"]["mu_y"]])
    scale = np.array([0.05, 40.0, 0.05, 0.05])
    lo = np.array([0.55, 40.0, x0[2] * 0.85, x0[3] * 0.85])
    hi = np.array([1.0, 500.0, x0[2] * 1.15, x0[3] * 1.15])
    nf = 4 if fit_mu else 2
    names, x0, scale, lo, hi = names[:nf], x0[:nf], scale[:nf], lo[:nf], hi[:nf]
    hist = []

    def f(z, p_base):
        x = np.clip(x0 + z * scale, lo, hi)
        p = with_values(p_base, dict(zip(names, x)))
        pr, tr = simulate(p, datas, starts, H)
        loss = rollout_loss(pr, tr)
        hist.append(loss)
        return loss

    info = {"starts": len(starts), "horizon_s": horizon_s, "delays": {}}
    best = None
    for ds in (0, 1, 2):
        p_base = with_values(params, {"steering.delay_frames": ds, "powertrain.delay_frames": ds})
        loss0 = f(np.zeros(nf), p_base)
        info["delays"][str(ds)] = round(loss0, 3)
        if best is None or loss0 < best[0]:
            best = (loss0, ds)
    ds = best[1]
    p_base = with_values(params, {"steering.delay_frames": ds, "powertrain.delay_frames": ds})
    t0 = time.time()
    simplex = np.vstack([np.zeros(nf), np.eye(nf)])  # unit steps = lf 5 cm, Iz 40 kg m^2, mu 0.05
    sol = minimize(f, np.zeros(nf), args=(p_base,), method="Nelder-Mead",
                   options={"xatol": 0.02, "fatol": 2e-3, "maxfev": 200, "initial_simplex": simplex})
    x = np.clip(x0 + sol.x * scale, lo, hi)
    fitted = dict(zip(names, [float(v) for v in x]))
    p_new = with_values(p_base, fitted)
    # delays again at the fitted parameters
    for ds2 in (0, 1, 2):
        p2 = with_values(p_new, {"steering.delay_frames": ds2, "powertrain.delay_frames": ds2})
        pr, tr = simulate(p2, datas, starts, H)
        info["delays"][f"{ds2}_after"] = round(rollout_loss(pr, tr), 3)
    best_ds = min((0, 1, 2), key=lambda k: info["delays"][f"{k}_after"])
    p_new = with_values(p_new, {"steering.delay_frames": best_ds, "powertrain.delay_frames": best_ds})
    info.update({"loss_initial": round(best[0], 3), "loss_final": round(float(sol.fun), 3), "nfev": int(sol.nfev),
                 "seconds": round(time.time() - t0, 1), "fitted": {k: round(v, 4) for k, v in fitted.items()},
                 "delay_frames": best_ds})
    return p_new, info


# ============================================================================ validation
def validate_tyres(params, datas, part="test") -> dict:
    out = {}
    for axle, name in ((0, "front"), (1, "rear")):
        t = params["tyre_front" if axle == 0 else "tyre_rear"]
        wheels = ("FL", "FR") if axle == 0 else ("RL", "RR")
        for wi, wname in enumerate(wheels):
            cols = {k: [] for k in ("alpha", "kappa", "fz", "grip", "fl", "ft", "v")}
            w = wi + 2 * axle
            for d in datas:
                m = d[part] & (d["vx"] > 3.0) & (d["w_load_n"][:, w] > 30.0)
                cols["alpha"].append(d["alpha"][m, w]); cols["kappa"].append(d["kappa"][m, w])
                cols["fz"].append(d["w_load_n"][m, w]); cols["grip"].append(d["w_surface_grip"][m, w])
                cols["fl"].append(d["fl"][m, w]); cols["ft"].append(d["ft"][m, w]); cols["v"].append(d["vx"][m])
            smp = {k: np.concatenate(v) for k, v in cols.items()}
            if len(smp["fz"]) < 10:
                continue
            fl, ft = tyre_predict(t, smp)
            out[wname] = {"n": len(smp["fz"]), "r2_fy": round(r2(smp["ft"], ft), 4),
                          "r2_fx": round(r2(smp["fl"], fl), 4),
                          "rmse_fy_n": round(float(np.sqrt(np.mean((smp["ft"] - ft) ** 2))), 1),
                          "rmse_fx_n": round(float(np.sqrt(np.mean((smp["fl"] - fl) ** 2))), 1)}
    return out


def validate_loads(params, datas, part="test") -> dict:
    model = DynModel(params)
    out = {}
    for d_i, d in enumerate(datas):
        pass
    Y, P = [], []
    for d in datas:
        m = d[part] & (np.abs(d["vx"]) > 0.5)
        tau = params["loads"]["tau_s"]
        ax = ema(d["acc"][:, 0], d["seg"], tau)
        ay = ema(d["acc"][:, 1], d["seg"], tau)
        fz = (model.fz0 + model.k_ax * ax[:, None] + model.k_ay * ay[:, None] + model.k_v2 * (d["vx"] ** 2)[:, None])
        Y.append(d["w_load_n"][m]); P.append(fz[m])
    Y, P = np.concatenate(Y), np.concatenate(P)
    for w, name in enumerate(("FL", "FR", "RL", "RR")):
        out[name] = {"r2": round(r2(Y[:, w], P[:, w]), 4),
                     "rmse_n": round(float(np.sqrt(np.mean((Y[:, w] - P[:, w]) ** 2))), 1)}
    return out


def validate_rollouts(params, datas, part="test", horizon_s=2.0, every_s=0.5, max_n=1500) -> dict:
    H = int(round(horizon_s / FRAME))
    out = {}
    for kind in (*EPISODE_KINDS, "all"):
        starts = rollout_starts(datas, part, H, every_f=int(round(every_s / FRAME)), max_n=0, min_speed=0.0)
        if kind != "all":
            starts = [(di, i) for di, i in starts if datas[di]["seg_kind"][datas[di]["seg"][i]] == kind]
        if max_n and len(starts) > max_n:
            rng = np.random.default_rng(3)
            starts = [starts[k] for k in sorted(rng.choice(len(starts), size=max_n, replace=False))]
        if not starts:
            continue
        pr, tr = simulate(params, datas, starts, H)
        out[kind] = rollout_errors(pr, tr)
    return out


def game_steady_state(datas, part="test") -> dict:
    """Quasi-steady cornering frames of the game: steer, slip angles vs lateral acceleration."""
    AY, ST, WA, AF, AR, V = [], [], [], [], [], []
    for d in datas:
        t = d["t"]
        r, v = d["r"], d["vx"]
        k = np.ones(15) / 15
        rs = np.convolve(r, k, mode="same")
        vs = np.convolve(v, k, mode="same")
        ay_s = np.convolve(d["acc"][:, 1], np.ones(60) / 60, mode="same")   # 1 s mean: the raw signal has 2-10 Hz
        rd = np.gradient(rs, t)
        vd = np.gradient(vs, t)
        u = d["cmd_steer"]
        m = d[part] & (np.abs(rd) < 0.3) & (np.abs(vd) < 0.5) & (v > 4) & (np.abs(v * r) > 3)
        m &= (np.abs(v / np.where(np.abs(r) > 1e-3, r, 1e-3)) > 7.5) & (np.abs(v / np.where(np.abs(r) > 1e-3, r, 1e-3)) < 10.5)
        sg = np.sign(r)
        AY.append(np.abs(ay_s)[m]); ST.append((sg * u)[m])   # measured (1 s mean), not v r (inflated in slides)
        WA.append((sg * np.degrees(d["w_steering_angle_rad"][:, :2].mean(1)))[m])
        AF.append((sg * np.degrees(d["alpha"][:, :2].mean(1)))[m])
        AR.append((sg * np.degrees(d["alpha"][:, 2:].mean(1)))[m])
        V.append(v[m])
    AY, ST, WA, AF, AR, V = map(np.concatenate, (AY, ST, WA, AF, AR, V))
    bins = np.arange(4.0, 16.5, 1.0)
    rows = []
    for lo in bins:
        q = (AY >= lo) & (AY < lo + 1.0)
        if q.sum() >= 15:
            rows.append({"ay": round(float(np.median(AY[q])), 2), "n": int(q.sum()),
                         "steer_cmd": round(float(np.median(ST[q])), 4),
                         "wheel_deg": round(float(np.median(WA[q])), 3),
                         "alpha_f_deg": round(float(np.median(AF[q])), 3),
                         "alpha_r_deg": round(float(np.median(AR[q])), 3),
                         "v": round(float(np.median(V[q])), 3)})
    a_max = float(np.percentile(AY, 99)) if len(AY) else float("nan")
    return {"bins": rows, "ay_p99": round(a_max, 3), "ay_max": round(float(AY.max()), 3) if len(AY) else None,
            "frames": int(len(AY))}


def _equilibrium(model: DynModel, v: float, radius: float, z: np.ndarray):
    """Residuals of steady cornering at speed v on `radius` for unknowns z = (vy_cg, steer command, throttle).
    Wheel slip ratios solve R F_long = drive torque per wheel (rear torque split equally: LSD ignored)."""
    vy, u, thr = float(z[0]), float(z[1]), float(z[2])
    r = v / radius
    ax, ay = -vy * r, v * r                      # vx_dot = ax + vy r = 0, vy_dot = ay - vx r = 0
    fz = np.maximum(model.fz0 + model.k_ax * ax + model.k_ay * ay + model.k_v2 * v * v, model.fz_min)[None, :]
    delta = model.wheel_angles(np.array([u]))
    vxw = v - r * model.wy
    vyw = vy + r * model.wx
    cd, sd = np.cos(delta), np.sin(delta)
    vl = vxw * cd + vyw * sd
    vt = -vxw * sd + vyw * cd
    den = np.maximum(np.abs(vl), model.v_eps)
    alpha = -np.arctan2(vt, den)
    tf, tr = model.drive_torques(np.array([max(thr, 0.0)]), np.array([v]), np.array([True]))
    brk = max(-thr, 0.0)
    t_w = np.array([[tf[0], tf[0], 0.5 * tr[0], 0.5 * tr[0]]]) - model.tb * brk
    kappa = np.zeros((1, 4))
    for _ in range(12):
        fl, ft, dfl = model.tyre(alpha, kappa, fz, np.array([v]))
        kappa = np.clip(kappa + (t_w / model.R - fl) / np.maximum(dfl, 50.0), -0.5, 0.5)
    fl, ft, _ = model.tyre(alpha, kappa, fz, np.array([v]))
    fxb = fl * cd - ft * sd
    fyb = fl * sd + ft * cd
    drag = model.c_drag * v * v + model.f_roll
    res = np.array([(fyb.sum() - model.m * ay) / 100.0,
                    (model.wx * fyb - model.wy * fxb).sum() / 100.0,
                    (fxb.sum() - drag - model.m * ax) / 100.0])
    long_err = float(np.max(np.abs(t_w / model.R - fl)))
    return res, {"alpha_f_deg": float(np.degrees(alpha[0, :2].mean())), "alpha_r_deg": float(np.degrees(alpha[0, 2:].mean())),
                 "wheel_deg": float(np.degrees(delta[0, :2].mean())), "kappa": kappa[0].round(4).tolist(),
                 "long_err_n": long_err, "fz": fz[0].round(0).tolist()}


def model_steady_state(params, radius: float = 8.7, speeds=None) -> dict:
    """Algebraic steady state of the model on a constant radius over a speed sweep (continuation from the
    previous speed). a_max is the largest lateral acceleration with an equilibrium (residual < 1 N, steer within
    the rack, slip ratios solved)."""
    from scipy.optimize import least_squares
    model = DynModel(params)
    speeds = np.arange(5.0, 14.01, 0.1) if speeds is None else np.asarray(speeds)
    z = np.array([0.0, model.L / radius / params["steering"]["poly_fl"][0], 0.1])
    rows = []
    for v in speeds:
        sol = least_squares(lambda zz: _equilibrium(model, float(v), radius, zz)[0], z,
                            bounds=([-3.0, -1.0, -1.0], [3.0, 1.0, 1.0]), xtol=1e-10, ftol=1e-10)
        res, info = _equilibrium(model, float(v), radius, sol.x)
        ok = bool(np.max(np.abs(res)) * 100.0 < 1.0 and abs(sol.x[1]) < 0.999 and info["long_err_n"] < 5.0)
        rows.append({"v": round(float(v), 2), "ay": round(float(v * v / radius), 3), "converged": ok,
                     "steer_cmd": round(float(sol.x[1]), 4), "throttle": round(float(sol.x[2]), 4),
                     "wheel_deg": round(info["wheel_deg"], 3), "alpha_f_deg": round(info["alpha_f_deg"], 3),
                     "alpha_r_deg": round(info["alpha_r_deg"], 3), "vy_cg": round(float(sol.x[0]), 4)})
        if ok:
            z = sol.x
        else:
            break
    conv = [r_ for r_ in rows if r_["converged"]]
    return {"radius_m": radius, "points": rows[::2] + ([rows[-1]] if len(rows) % 2 == 0 else []),
            "a_max": round(max((r_["ay"] for r_ in conv), default=float("nan")), 3),
            "method": "algebraic equilibrium (no controller); rear LSD ignored"}


def steady_state_compare(params, datas, part="test") -> dict:
    game = game_steady_state(datas, part)
    if not game["bins"]:
        game = game_steady_state(datas, "train")
        game["note"] = "no steady cornering in the held-out part; game map from training data"
    mod = model_steady_state(params)
    conv = [p for p in mod["points"] if p["converged"]]
    cmp_rows = []
    for gb in game["bins"]:
        if not conv:
            break
        ays = np.array([p["ay"] for p in conv])
        if gb["ay"] > ays.max() + 0.25 or gb["ay"] < ays.min() - 0.25:
            cmp_rows.append({"ay": gb["ay"], "game": gb, "model": None})
            continue
        order = np.argsort(ays)
        interp = {k: float(np.interp(gb["ay"], ays[order], np.array([p[k] for p in conv])[order]))
                  for k in ("steer_cmd", "wheel_deg", "alpha_f_deg", "alpha_r_deg")}
        cmp_rows.append({"ay": gb["ay"], "game": gb, "model": {k: round(v, 4) for k, v in interp.items()}})
    return {"game": game, "model": mod, "compare": cmp_rows,
            "a_max_game_p99": game["ay_p99"], "a_max_model": mod["a_max"]}


# ============================================================================ closed loop
_CL_CACHE: dict = {}


def _cl_trial(job) -> dict:
    """One logged trial replayed in DynEnv (runs in a worker process; course and env cached per process).
    The replay itself (course, driver, episode) is gapeval.replay_trial, shared with the sim-gap tool."""
    from courses import make_course
    from driver import VehicleInfo
    from gapeval import course_kwargs, replay_trial
    params_json, meta, tr = job
    kw = course_kwargs(meta)
    key = (params_json, meta.get("track_id"), json.dumps(kw, sort_keys=True, default=str))
    if key not in _CL_CACHE:
        _CL_CACHE.clear()
        vehicle = VehicleInfo()
        course = make_course(meta["track_id"], vehicle, **kw)
        _CL_CACHE[key] = (vehicle, course, DynEnv(json.loads(params_json), vehicle))
    vehicle, course, env = _CL_CACHE[key]
    row, _ = replay_trial(env, course, vehicle, tr, traj_hz=0.0)
    return row


def closed_loop(params, sessions: list[str], max_trials: int = 0, log=print, workers: int = 0) -> dict:
    """Replays the logged trials of laptune sessions with PathDriver (or the course's driver) in DynEnv."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    root = REPO / "bridge" / "recordings" / "laptune"
    pj = json.dumps(params)
    workers = workers or max(1, min(12, (os.cpu_count() or 2) - 2))
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sess in sessions:
            sdir = Path(sess) if Path(sess).is_dir() else root / sess
            meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
            trials = [json.loads(l) for l in (sdir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
                      if l.strip()]
            trials = [t for t in trials if "cost" in t]
            if max_trials:
                trials = trials[:max_trials]
            t0 = time.time()
            rows = list(ex.map(_cl_trial, [(pj, meta, t) for t in trials], chunksize=2))
            out[sdir.name] = {"event": meta.get("event"), "trials": rows, "seconds": round(time.time() - t0, 1),
                              **closed_loop_metrics(rows)}
            log(f"  closed loop {sdir.name}: {len(rows)} trials in {time.time() - t0:.0f} s, "
                f"{closed_loop_metrics(rows)}")
    skid = [r for k, v in out.items() if v["event"] == "skidpad" for r in v["trials"]]
    if skid:
        out["_skidpad_combined"] = closed_loop_metrics(skid)
    return out


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    if len(a) < 3:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def closed_loop_metrics(rows: list[dict]) -> dict:
    if not rows:
        return {}
    gc = np.array([r["game_cost"] for r in rows])
    mc = np.array([r["model_cost"] for r in rows])
    g_dnf = np.array([r["game_status"] != "ok" for r in rows])
    m_dnf = np.array([r["model_status"] != "ok" for r in rows])
    both = ~g_dnf & ~m_dnf
    lap_err = []
    for r, b in zip(rows, both):
        if b and r["game_laps"] and r["model_laps"]:
            lap_err.append(float(np.mean(r["model_laps"]) - np.mean(r["game_laps"])))
    fin_g = ~g_dnf
    ay = np.array([(r.get("game_ay"), r.get("model_ay")) for r in rows if r.get("game_ay") and r.get("model_ay")])
    out = {"n": len(rows), "game_dnf": int(g_dnf.sum()), "model_dnf": int(m_dnf.sum()),
           "spearman_cost": round(spearman(gc, mc), 4),
           "spearman_cost_finishers": round(spearman(gc[both], mc[both]), 4) if both.sum() >= 3 else None,
           "dnf_recall": round(float((g_dnf & m_dnf).sum() / g_dnf.sum()), 3) if g_dnf.sum() else None,
           "dnf_precision": round(float((g_dnf & m_dnf).sum() / m_dnf.sum()), 3) if m_dnf.sum() else None,
           "false_dnf_rate": round(float((m_dnf & fin_g).sum() / max(fin_g.sum(), 1)), 3),
           "lap_time_error_median_s": round(float(np.median(lap_err)), 4) if lap_err else None,
           "lap_time_abs_error_median_s": round(float(np.median(np.abs(lap_err))), 4) if lap_err else None,
           "lap_time_rel_abs_error_median": (round(float(np.median([abs(e) / np.mean(r["game_laps"]) for e, r in
                                                                    zip(lap_err, [r for r, b in zip(rows, both) if b and r["game_laps"] and r["model_laps"]])])), 4)
                                             if lap_err else None)}
    if len(ay):
        out.update({"circle_ay_game_max": round(float(ay[:, 0].max()), 3), "circle_ay_model_max": round(float(ay[:, 1].max()), 3),
                    "circle_ay_error_median": round(float(np.median(ay[:, 1] - ay[:, 0])), 3)})
    return out


# ============================================================================ report
def write_report(params: dict, path: Path) -> None:
    v = params["validation"]
    meta = params["meta"]
    L = [f"# DynEnv model fit: {path.stem}", "",
         f"- Fit {meta['fit_date']}, model {meta['model']}, car {meta['car_id']}",
         f"- Data: {', '.join(meta['data'])}; held out: {meta['holdout']}", ""]
    L += ["## Parameters (summary)", ""]
    c = params["chassis"]
    L.append(f"- mass {c['mass']:.1f} kg, Iz {c['iz']:.1f} kg m^2, lf {c['lf']:.3f} m (static loads: "
             f"{meta.get('fit_info', {}).get('statics', {}).get('lf_static', '?')}), wheelbase {c['wheelbase']} m")
    for ax in ("tyre_front", "tyre_rear"):
        t = params[ax]
        L.append(f"- {ax}: mu_y {t['mu_y']:.3f}, mu_x {t['mu_x']:.3f} at {t['fz_ref']:.0f} N, load exp y "
                 f"{t['ls_y']:.3f} x {t['ls_x']:.3f}, alpha_pk {t['alpha_pk_deg']:.2f} deg, kappa_pk {t['kappa_pk']:.3f}")
    L.append(f"- steering delay {params['steering']['delay_frames']} frame(s), pedal delay "
             f"{params['powertrain']['delay_frames']} frame(s)")
    if uses_v2(params):
        st = params["steering"]
        L.append(f"- format {params.get('format')}: steering compliance tau {st.get('compliance_tau_s', 0) * 1000:.0f} ms, "
                 f"relaxation length {params['tyre_front'].get('relax_m', 0)} m, lateral speed grip at 25 m/s "
                 f"{100 * params['tyre_front'].get('mu_y_v2', 0) * 625:+.1f} % (front) / "
                 f"{100 * params['tyre_rear'].get('mu_y_v2', 0) * 625:+.1f} % (rear)"
                 + (f", residual {Path(params['residual']['file']).name}" if params.get("residual") else ""))
    L += ["", "## Validation (held-out data)", ""]
    if "tyre_r2" in v:
        L += ["### Per-wheel tyre forces (measured slip and load -> model force)", "",
              "| wheel | n | R^2 Fy | R^2 Fx | RMSE Fy (N) | RMSE Fx (N) |", "|---|---:|---:|---:|---:|---:|"]
        for w, r_ in v["tyre_r2"].items():
            L.append(f"| {w} | {r_['n']} | {r_['r2_fy']:.3f} | {r_['r2_fx']:.3f} | {r_['rmse_fy_n']:.0f} | "
                     f"{r_['rmse_fx_n']:.0f} |")
    if "load_r2" in v:
        L += ["", "### Wheel loads (quasi-static model from measured ax, ay, v)", "",
              "| wheel | R^2 | RMSE (N) |", "|---|---:|---:|"]
        for w, r_ in v["load_r2"].items():
            L.append(f"| {w} | {r_['r2']:.3f} | {r_['rmse_n']:.0f} |")
    if "rollouts" in v:
        L += ["", "### Open-loop rollouts with the recorded commands", "",
              "| episodes | starts | yaw-rate RMSE | vy RMSE | vx RMSE | pos 0.5 s (med/p90) | pos 1 s | pos 2 s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k, r_ in v["rollouts"].items():
            L.append(f"| {k} | {r_['starts']} | {r_['yaw_rate_rmse_radps']:.3f} rad/s | {r_['vy_rmse_mps']:.3f} m/s | "
                     f"{r_['vx_rmse_mps']:.3f} m/s | {r_['pos_err_0.5s_median_m']:.2f}/{r_['pos_err_0.5s_p90_m']:.2f} m | "
                     f"{r_['pos_err_1s_median_m']:.2f}/{r_['pos_err_1s_p90_m']:.2f} m | "
                     f"{r_['pos_err_2s_median_m']:.2f}/{r_['pos_err_2s_p90_m']:.2f} m |")
    if "steady_state" in v:
        ss = v["steady_state"]
        L += ["", f"### Steady state (radius {ss['model']['radius_m']} m)", "",
              f"- a_max: game {ss['a_max_game_p99']} m/s^2 (p99 of the 1 s-mean measured ay in quasi-steady cornering), model {ss['a_max_model']} m/s^2",
              "", "| ay | game steer | model steer | game wheel deg | model wheel deg | game alpha_f | model alpha_f | "
              "game alpha_r | model alpha_r |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in ss["compare"]:
            g, m = row["game"], row["model"]
            if m is None:
                L.append(f"| {row['ay']:.1f} | {g['steer_cmd']:.3f} | - | {g['wheel_deg']:.2f} | - | "
                         f"{g['alpha_f_deg']:.2f} | - | {g['alpha_r_deg']:.2f} | - |")
            else:
                L.append(f"| {row['ay']:.1f} | {g['steer_cmd']:.3f} | {m['steer_cmd']:.3f} | {g['wheel_deg']:.2f} | "
                         f"{m['wheel_deg']:.2f} | {g['alpha_f_deg']:.2f} | {m['alpha_f_deg']:.2f} | "
                         f"{g['alpha_r_deg']:.2f} | {m['alpha_r_deg']:.2f} |")
    if "closed_loop" in v:
        L += ["", "### Closed loop: logged tuning trials replayed with PathDriver in DynEnv", "",
              "| session | n | game DNF | model DNF | Spearman cost | DNF recall | DNF precision | lap-time error median "
              "(signed / abs) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k, r_ in v["closed_loop"].items():
            if not r_:
                continue
            L.append(f"| {k} | {r_.get('n')} | {r_.get('game_dnf')} | {r_.get('model_dnf')} | "
                     f"{r_.get('spearman_cost')} | {r_.get('dnf_recall')} | {r_.get('dnf_precision')} | "
                     f"{r_.get('lap_time_error_median_s')} / {r_.get('lap_time_abs_error_median_s')} s |")
        L += ["", "Circle lateral acceleration (lap median of each trial): " + "; ".join(
            f"{k}: game max {r_['circle_ay_game_max']}, model max {r_['circle_ay_model_max']}, median model-game "
            f"{r_['circle_ay_error_median']} m/s^2" for k, r_ in v["closed_loop"].items()
            if r_ and "circle_ay_game_max" in r_)]
    L += ["", "Targets: Spearman >= 0.85 and DNF recall >= 0.8 on the skidpad sessions.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


# ============================================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="bagdata.py .npz files")
    ap.add_argument("-o", "--output", default=str(REPO / "bridge" / "recordings" / "models" / "dyn_v0.json"))
    ap.add_argument("--holdout", action="append", default=[], help="hold out this whole .npz (repeatable)")
    ap.add_argument("--holdout-tail", type=float, default=0.25,
                    help="hold out the last fraction of each episode kind in every other file")
    ap.add_argument("--closed-loop", default="", help="comma-separated laptune sessions to replay in DynEnv")
    ap.add_argument("--closed-loop-max", type=int, default=0, help="at most this many trials per session")
    ap.add_argument("--workers", type=int, default=0, help="closed loop: worker processes (0: CPU count - 2, max 12)")
    ap.add_argument("--validate-only", default="", help="skip fitting; validate this model JSON")
    ap.add_argument("--car-id", default="", help="car id stored in the model meta")
    ap.add_argument("--wheelbase", type=float, default=1.55, help="car geometry (m), not fitted")
    ap.add_argument("--track-width", type=float, default=1.1, help="car geometry (m), front and rear, not fitted")
    ap.add_argument("--no-rollout-fit", action="store_true")
    ap.add_argument("--rollout-mu", action="store_true", help="rollout fit also scales the axles' lateral friction")
    ap.add_argument("--structured", action="store_true",
                    help="format /2: delays fixed at 1 frame + steering compliance, relaxation, speed grip")
    ap.add_argument("--limit-session", default="",
                    help="--structured: calibrate the speed grip on this sysid session's circle limit table")
    ap.add_argument("--prior-car", default="",
                    help="optional car data folder (plain INI/LUT, acdata.py): initial values for the tyre fit, Iz and "
                         "the relaxation length; the fit stays data-driven")
    ap.add_argument("--sensors", choices=["game", "realcar"], default="game",
                    help="realcar: fit only from signals a real car has (realcar.py: emulated IMU / INS / wheel speeds "
                         "/ steering encoder / inverter torque / brake, with noise); validation still uses the game data")
    ap.add_argument("--sensor-ref", default="",
                    help="realcar: privileged model of the same car that plays the inverter and the design data")
    ap.add_argument("--sensor-noise", type=float, default=1.0, help="realcar: scale of the sensor noise model")
    ap.add_argument("--sensor-seed", type=int, default=0)
    ap.add_argument("--realcar-iters", type=int, default=2, help="realcar: tyre / rollout iterations")
    ap.add_argument("--prior-spec", default="",
                    help="vehicle spec JSON (vehicle_spec.py, docs/15): initial values, realcar load model / design "
                         "values and a prior penalty (load_spec_prior); priors > 3 sigma from the data are dropped")
    ap.add_argument("--prior-weight", type=float, default=1.0, help="--prior-spec: weight of the prior penalty")
    ap.add_argument("--rear-shape", choices=["shared", "free"], default="shared",
                    help="rear tyre lateral curve shape (peak slip, C, E): shared with the front, or fitted freely")
    args = ap.parse_args(argv)

    if args.prior_spec and args.sensors != "realcar":
        ap.error("--prior-spec is implemented for --sensors realcar (the real car's day-one path)")
    t_start = time.time()
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    paths = list(args.data) + [h for h in args.holdout if h not in args.data]
    datas = load_data(paths)
    split(datas, args.holdout_tail, {Path(h).name for h in args.holdout})
    data_summary = summary(datas)
    for row in data_summary["files"]:
        log(f"data {row['file']} {row['part']}: {row['frames']} frames, {row['episodes_skidpad']} skidpad + "
            f"{row['episodes_launch']} launch + {row.get('episodes_maneuver', 0)} maneuver episodes")

    truth = datas
    if args.validate_only:
        params = json.loads(Path(args.validate_only).read_text(encoding="utf-8"))
        out_path = Path(args.output) if args.output != ap.get_default("output") else Path(args.validate_only)
    elif args.sensors == "realcar":
        import realcar
        if not args.sensor_ref:
            ap.error("--sensors realcar needs --sensor-ref <privileged model JSON>")
        ref = realcar.ref_params(args.sensor_ref)
        args.spec_prior = load_spec_prior(args.prior_spec, args.prior_weight) if args.prior_spec else None
        datas = realcar.emulate_all(truth, ref, args.sensor_noise, args.sensor_seed)
        params, info = realcar.fit(datas, truth, ref, args, log)
        if args.limit_session:
            params, cinfo = calibrate_speed_grip(params, args.limit_session, workers=args.workers or 4, log=log,
                                                 peak_range=0.15)
            info["limit_calibration"] = cinfo
            log(f"limit calibration {cinfo['mu_scale']} {cinfo['final_err']}")
        params["meta"] = {"model": Path(args.output).stem, "car_id": args.car_id,
                          "fit_date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                          "data": [Path(p).name for p in paths], "holdout":
                              {"files": [Path(h).name for h in args.holdout], "tail_fraction": args.holdout_tail},
                          "data_summary": data_summary, "fit_info": info, "sensors": "realcar",
                          "sensor_ref": Path(args.sensor_ref).name,
                          "notes": "fitted by apps/laplab/dynfit.py --sensors realcar; game-derived, do not publish"}
        out_path = Path(args.output)
    else:
        params = default_params()
        info = {}
        pri = {}
        if args.prior_car:
            import acdata
            pri = acdata.priors(acdata.answer_key(args.prior_car))
            info["priors_used"] = sorted(pri)
        st = fit_statics(datas)
        info["statics"] = st
        info["mass_checks"] = mass_checks(datas)
        log(f"statics {st}  {info['mass_checks']}")
        params["chassis"].update({"mass": st["mass"], "lf": st["lf_static"], "wheelbase": args.wheelbase,
                                  "track_f": args.track_width, "track_r": args.track_width})
        # the game's odom twist is at a point ahead of base_link: locate it from positions vs velocities
        params["chassis"]["obs_vy_ref_m"] = fit_obs_ref(datas)
        log(f"obs vy reference point: {params['chassis']['obs_vy_ref_m']:.3f} m ahead of the rear axle")
        loads = fit_loads(datas)
        params["loads"] = loads
        log(f"loads {loads}")
        if args.structured:
            params["steering"] = fit_steering_compliance(datas, delay=1)
        else:
            params["steering"] = fit_steering(datas)
        log(f"steering {params['steering']}")
        params["powertrain"]["delay_frames"] = 1 if args.structured else fit_pedal_delay(datas)
        so = fit_slip_obs(datas, params["sim"]["v_eps"])
        params["sim"].update({k: v for k, v in so.items() if not k.startswith("_")})
        info["slip_obs"] = so
        log(f"reported slip ratio lag {so}")
        grips = np.concatenate([d["w_surface_grip"][d["train"]].ravel() for d in datas])
        vals, cnt = np.unique(np.round(grips, 3), return_counts=True)
        params["surface_grip"] = float(vals[np.argmax(cnt)])
        info["surface_grip_values"] = {str(v_): int(c_) for v_, c_ in zip(vals, cnt)}
        R = float(np.median(np.concatenate([d["w_loaded_radius_m"][d["train"]].ravel() for d in datas])))
        for axle, key in ((0, "tyre_front"), (1, "tyre_rear")):
            shared = params["tyre_front"] if (axle == 1 and args.rear_shape == "shared") else None
            sg: bool | float = False
            if args.structured:
                sg = True if axle == 0 else float(params["tyre_front"]["mu_y_v2"])
            t, ti = fit_tyre_axle(datas, axle, fz_ref=700.0, shared_lat_shape=shared, speed_grip=sg,
                                  x0=pri.get(key))
            ti["lateral_shape"] = "shared with front" if shared else "own"
            params[key] = t
            info[key] = ti
            log(f"{key}: {t}  {ti}")
        params["aero"] = {k: v for k, v in fit_drag(datas, st["mass"], params["steering"]).items()}
        log(f"aero {params['aero']}")
        pt, br, pinfo = fit_powertrain(datas, round(R, 4))
        pt["delay_frames"] = params["powertrain"]["delay_frames"]
        lsd = fit_lsd(datas, pt)
        pt.update({k: v for k, v in lsd.items() if not k.startswith("_")})
        params["powertrain"], params["brakes"] = pt, br
        info["powertrain"] = {**pinfo, "lsd": lsd}
        log(f"powertrain J_f {pt['wheel_inertia_f']} J_r {pt['wheel_inertia_r']} brakes {br} lsd {lsd}")
        if args.structured:
            params["format"] = FORMAT_V2
            if not args.no_rollout_fit:
                if pri.get("iz"):
                    params["chassis"]["iz"] = round(float(pri["iz"]), 2)
                grid = (0.0, 0.1, 0.2, 0.3, 0.45, 0.6)
                if pri.get("relax_m"):
                    grid = tuple(sorted(set(grid) | {round(float(pri["relax_m"]), 3)}))
                params, rinfo = fit_rollout_structured(params, datas, relax_grid=grid)
                info["rollout_fit"] = rinfo
                log(f"rollout fit (structured) {rinfo}")
            if args.limit_session:
                params, cinfo = calibrate_speed_grip(params, args.limit_session, workers=args.workers or 4, log=log)
                info["limit_calibration"] = cinfo
                log(f"limit calibration {cinfo['mu_scale']} {cinfo['final_err']}")
        elif not args.no_rollout_fit:
            params, rinfo = fit_rollout(params, datas, fit_mu=args.rollout_mu)
            info["rollout_fit"] = rinfo
            log(f"rollout fit {rinfo}")
        params["meta"] = {"model": Path(args.output).stem, "car_id": args.car_id,
                          "fit_date": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                          "data": [Path(p).name for p in paths], "holdout":
                              {"files": [Path(h).name for h in args.holdout], "tail_fraction": args.holdout_tail},
                          "data_summary": data_summary, "fit_info": info,
                          "notes": "fitted by apps/laplab/dynfit.py; game-derived, do not publish"}
        out_path = Path(args.output)

    # ---- validation (always on the game's own data, also for a realcar fit)
    datas = truth
    val = {}
    val["tyre_r2"] = validate_tyres(params, datas, "test")
    val["load_r2"] = validate_loads(params, datas, "test")
    log(f"tyre R2 (held out) {val['tyre_r2']}")
    log(f"load R2 (held out) {val['load_r2']}")
    val["rollouts"] = validate_rollouts(params, datas, "test")
    log(f"rollouts (held out) {val['rollouts']}")
    val["steady_state"] = steady_state_compare(params, datas, "test")
    log(f"steady state a_max game {val['steady_state']['a_max_game_p99']} model {val['steady_state']['a_max_model']}")
    if args.closed_loop:
        sessions = [s.strip() for s in args.closed_loop.split(",") if s.strip()]
        cl = closed_loop(params, sessions, args.closed_loop_max, log, workers=args.workers)
        val["closed_loop"] = {k: ({kk: vv for kk, vv in v_.items() if kk != "trials"} if isinstance(v_, dict) else v_)
                              for k, v_ in cl.items()}
        trials_path = out_path.with_name(out_path.stem + "_closed_loop.json")
        trials_path.write_text(json.dumps(cl, indent=1), encoding="utf-8")
    val["validated"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    params["validation"] = val
    save_params(params, out_path)
    write_report(params, out_path.with_suffix(".md"))
    log(f"wrote {out_path} and {out_path.with_suffix('.md')} ({time.time() - t_start:.0f} s)")
    return 0


def fit_obs_ref(datas) -> float:
    """Distance ahead of the rear axle at which the logged vy is measured: d/dt of the (rear-axle) position in
    the body frame has lateral component vy_obs - r * ref."""
    A, b = [], []
    for d in datas:
        t, x, y, yaw = d["t"], d["x"], d["y"], np.unwrap(d["yaw"])
        dtt = np.diff(t)
        m = (d["train"][1:] & d["train"][:-1] & (d["seg"][1:] == d["seg"][:-1]) & (dtt > 0.008)
             & (np.abs(d["vx"][1:]) > 2.0))
        xd, yd = np.diff(x) / dtt, np.diff(y) / dtt
        ym = 0.5 * (yaw[1:] + yaw[:-1])
        vyb = -np.sin(ym) * xd + np.cos(ym) * yd
        vym = 0.5 * (d["vy"][1:] + d["vy"][:-1])
        rm = 0.5 * (d["r"][1:] + d["r"][:-1])
        A.append(-rm[m]); b.append((vyb - vym)[m])
    A, b = np.concatenate(A), np.concatenate(b)
    return round(float(np.dot(A, b) / np.dot(A, A)), 4)


if __name__ == "__main__":
    sys.exit(main())
