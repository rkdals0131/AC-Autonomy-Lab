"""Tyre-temperature grip term of DynEnv (dynenv.py "thermal" block) fitted to logs with tyre temperatures
(tyretemp.py channels, e.g. a campaign.py --catalog thermal --tyre-temp session). docs/12 section 10.

  pixi run python apps/laplab/thermal.py --base <model.json> <npz with tyre_core_c ...> -o <model_thermal.json>
      [--t-amb air|road|mix] [--holdout-tail 0.25] [--t-init <deg C>]

Two stages on the privileged channels:
1. heat balance per tyre: dT/dt = h P - (c + c_v |vx|) (T - T_amb), with T the core temperature, P the slip power
   |F_long| |kappa| |v| + |F_lat| |tan alpha| |v| from the wheel channels, T_amb the session's air or road
   temperature; linear least squares (non-negative) on the smoothed temperature derivative.
2. friction factor of the temperature: on near-limit frames (|alpha| >= 0.7 alpha_pk or |kappa| >= 0.7 kappa_pk),
   the ratio of the measured to the base model's tyre force (|F| vs |F_model| at the same alpha, kappa, load) is
   regressed on T: g(T) = k0 + k1 (T - T_ref) + k2 (T - T_ref)^2, T_ref = the median temperature of those frames.
The base model's other parameters are unchanged; the result is the base model plus the thermal block. t_init_c
(the start temperature of a DynEnv episode) defaults to the ambient temperature: Assetto Corsa resets the tyres to
ambient when the car is teleported, so every campaign run (and every DynEnv episode after reset) starts cold.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from dynenv import DynModel, load_params, tyre_eval  # noqa: E402


def slip_power(d: dict) -> np.ndarray:
    """(n, 4) slip power (W) from the wheel channels: |F_long| |kappa| |v| + |F_lat| |tan alpha| |v|."""
    v = np.abs(np.asarray(d["vx"], float))[:, None]
    al = np.clip(np.radians(np.asarray(d["w_slip_angle_deg"], float)), -1.2, 1.2)
    ka = np.clip(np.asarray(d["w_slip_ratio"], float), -1.5, 1.5)
    return np.nan_to_num(np.abs(d["w_fx"]) * np.abs(ka) * v + np.abs(d["w_fy"]) * np.abs(np.tan(al)) * v)


def t_ambient(d: dict, mode: str) -> np.ndarray:
    air = np.asarray(d.get("air_temp_c", np.full(len(d["t"]), np.nan)), float)
    road = np.asarray(d.get("road_temp_c", np.full(len(d["t"]), np.nan)), float)
    return {"air": air, "road": road, "mix": 0.5 * (air + road)}[mode]


def _smooth(x: np.ndarray, n: int) -> np.ndarray:
    if n <= 1 or len(x) < n:
        return x
    k = np.ones(n) / n
    return np.convolve(np.pad(x, (n // 2, n - 1 - n // 2), mode="edge"), k, mode="valid")


def _reset_split(seg: np.ndarray, T: np.ndarray, jump_k: float = 2.0) -> np.ndarray:
    """Split segments where a tyre temperature jumps by more than jump_k between frames: the game resets the
    tyres to ambient when the car is teleported (every campaign run starts cold), a jump no heat balance has."""
    seg = np.asarray(seg).copy()
    if len(T) < 2:
        return seg
    dT = np.abs(np.diff(np.asarray(T, float), axis=0))
    jump = np.r_[False, np.nanmax(np.where(np.isfinite(dT), dT, 0.0), axis=1) > jump_k]
    if not jump.any():
        return seg
    new = np.cumsum(jump | np.r_[True, seg[1:] != seg[:-1]]) - 1
    return np.where(seg >= 0, new, -1)


def heat_rows(d: dict, mode: str, step_s: float = 0.5, smooth_s: float = 2.0):
    """Regression rows (dT/dt, P, T - T_amb, (T - T_amb)|vx|) per tyre on a step_s grid of each continuous
    segment (sim time t; segments from dynfit.prepare 'seg' or one segment)."""
    t = np.asarray(d["t"], float)
    T = np.asarray(d["tyre_core_c"], float)
    P = slip_power(d)
    Ta = t_ambient(d, mode)
    vx = np.abs(np.asarray(d["vx"], float))
    seg = _reset_split(np.asarray(d.get("seg", np.zeros(len(t), int))), T)
    rows = []
    for sid in np.unique(seg[seg >= 0]):
        idx = np.nonzero(seg == sid)[0]
        if len(idx) < 3 or t[idx[-1]] - t[idx[0]] < 4 * step_s:
            continue
        tg = np.arange(t[idx[0]], t[idx[-1]], step_s)
        Ta_g = np.interp(tg, t[idx], Ta[idx])
        v_g = np.interp(tg, t[idx], vx[idx])
        for w in range(4):
            Tw = T[idx, w]
            if not np.isfinite(Tw).all() or not np.isfinite(Ta_g).all():
                continue
            # P averaged over each grid cell; T smoothed, its derivative by central differences
            cP = np.r_[0.0, np.cumsum(0.5 * (P[idx[1:], w] + P[idx[:-1], w]) * np.diff(t[idx]))]
            Pg = np.diff(np.interp(np.r_[tg, tg[-1] + step_s], t[idx], cP)) / step_s
            ns = max(1, int(round(smooth_s / step_s)))
            Tg = _smooth(np.interp(tg, t[idx], Tw), ns)
            Pg = _smooth(Pg, ns)              # the same smoothing as the temperature (consistent regression)
            dT = np.gradient(Tg, step_s)
            rows.append(np.c_[dT, Pg, Tg - Ta_g, (Tg - Ta_g) * v_g, np.full(len(tg), w)][2:-2])
    return np.concatenate(rows) if rows else np.zeros((0, 5))


def fit_heat(datas: list[dict], mode: str = "air") -> dict:
    from scipy.optimize import nnls
    R = np.concatenate([heat_rows(d, mode) for d in datas])
    if len(R) < 50:
        raise ValueError("too few frames with tyre temperatures")
    A = np.c_[R[:, 1] * 1e-3, -R[:, 2], -R[:, 3]]
    x, _ = nnls(A, R[:, 0])
    res = R[:, 0] - A @ x
    r2 = 1.0 - np.var(res) / max(np.var(R[:, 0]), 1e-12)
    return {"heat_k_per_kj": round(float(x[0]), 6), "cool_per_s": round(float(x[1]), 7),
            "cool_per_s_v": round(float(x[2]), 8), "_r2_dTdt": round(float(r2), 4), "_n": int(len(R)), "_mode": mode}


def simulate_temperature(d: dict, th: dict, mode: str) -> np.ndarray:
    """Open-loop temperature per segment from the measured start value and slip power (heat-balance check)."""
    t = np.asarray(d["t"], float)
    T = np.asarray(d["tyre_core_c"], float)
    P = slip_power(d)
    Ta = t_ambient(d, mode)
    vx = np.abs(np.asarray(d["vx"], float))
    seg = _reset_split(np.asarray(d.get("seg", np.zeros(len(t), int))), np.asarray(d["tyre_core_c"], float))
    out = np.full_like(T, np.nan)
    h = th["heat_k_per_kj"] * 1e-3
    for sid in np.unique(seg[seg >= 0]):
        idx = np.nonzero(seg == sid)[0]
        x = T[idx[0]].copy()
        out[idx[0]] = x
        for a, b in zip(idx[:-1], idx[1:]):
            dt = t[b] - t[a]
            x = x + dt * (h * P[a] - (th["cool_per_s"] + th["cool_per_s_v"] * vx[a]) * (x - Ta[a]))
            out[b] = x
    return out


def grip_rows(datas: list[dict], params: dict, frac: float = 0.7, max_n: int = 200000):
    """(T, ratio, wheel) of near-limit frames: measured |F| / base-model |F| at the measured alpha, kappa, load."""
    m = DynModel(params)
    rows = []
    for d in datas:
        T = np.asarray(d["tyre_core_c"], float)
        al = np.radians(np.asarray(d["w_slip_angle_deg"], float))
        ka = np.asarray(d["w_slip_ratio"], float)
        fz = np.asarray(d["w_load_n"], float)
        ok = np.asarray(d.get("train", np.ones(len(T), bool)), bool) & np.isfinite(T).all(1)
        ok &= np.abs(np.asarray(d["vx"], float)) > 4.0
        gy = m.speed_grip(np.asarray(d["vx"], float)) if m.speed_grip_on else None
        fl, ft, _ = tyre_eval(al, ka, fz, m.grip, m.tyre_vec, gy)
        f_mod = np.hypot(fl, ft)
        f_meas = np.hypot(np.asarray(d["w_fx"], float), np.asarray(d["w_fy"], float))
        near = (np.abs(al) >= frac * m.a_pk) | (np.abs(ka) >= frac * m.k_pk)
        sel = ok[:, None] & near & (fz > 300.0) & (f_mod > 100.0)
        i, w = np.nonzero(sel)
        rows.append(np.c_[T[i, w], f_meas[i, w] / f_mod[i, w], w])
    R = np.concatenate(rows) if rows else np.zeros((0, 3))
    if len(R) > max_n:
        R = R[np.random.default_rng(0).choice(len(R), max_n, replace=False)]
    return R


def fit_grip(R: np.ndarray, quadratic: bool = True) -> dict:
    if len(R) < 200:
        raise ValueError("too few near-limit frames with tyre temperatures")
    T, y = R[:, 0], R[:, 1]
    keep = (y > 0.3) & (y < 2.5)
    T, y = T[keep], y[keep]
    t_ref = float(np.median(T))
    d = T - t_ref
    A = np.c_[np.ones_like(d), d, d * d] if quadratic else np.c_[np.ones_like(d), d]
    # robust: two passes, drop the worst 5 % residuals
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = np.abs(y - A @ x)
    k = r <= np.percentile(r, 95)
    x, *_ = np.linalg.lstsq(A[k], y[k], rcond=None)
    pred = A @ x
    r2 = 1.0 - np.var(y - pred) / max(np.var(y), 1e-12)
    bins = np.percentile(T, [5, 25, 50, 75, 95])
    return {"grip_t_ref_c": round(t_ref, 2), "grip_k0": round(float(x[0]), 5), "grip_k1": round(float(x[1]), 7),
            "grip_k2": round(float(x[2]), 9) if quadratic else 0.0, "_r2_ratio": round(float(r2), 4),
            "_n": int(len(T)), "_t_percentiles": [round(float(b), 1) for b in bins],
            "_ratio_by_t": {f"{lo:.0f}-{hi:.0f}": round(float(np.median(y[(T >= lo) & (T < hi)])), 4)
                            for lo, hi in zip(bins[:-1], bins[1:]) if ((T >= lo) & (T < hi)).sum() > 20}}


def _grip_bounds(grip: dict, margin: float = 0.02) -> dict:
    """Clip the grip factor to the measured ratio range (+- margin): the quadratic is not extrapolated past the
    temperatures the data covered (hotter tyres than any run reached would otherwise get an invented grip drop)."""
    r = list(grip.get("_ratio_by_t", {}).values())
    if not r:
        return {"grip_min": 0.5, "grip_max": 1.5}
    return {"grip_min": round(min(r) - margin, 4), "grip_max": round(max(r) + margin, 4)}


def fit(params: dict, datas: list[dict], mode: str = "air", t_init: float | None = None, log=print) -> dict:
    heat = fit_heat(datas, mode)
    log(f"heat balance ({mode} ambient): {heat}")
    grip = fit_grip(grip_rows(datas, params))
    log(f"grip vs core temperature: {grip}")
    Ta = np.concatenate([t_ambient(d, mode) for d in datas])
    Ta = Ta[np.isfinite(Ta)]
    th = {"enabled": True, "t_amb_c": round(float(np.median(Ta)), 2),
          "t_init_c": round(float(t_init if t_init is not None else np.median(Ta)), 2),
          **{k: v for k, v in heat.items() if not k.startswith("_")},
          **{k: v for k, v in grip.items() if not k.startswith("_")}, **_grip_bounds(grip)}
    out = copy.deepcopy(params)
    out["format"] = "laplab-dynenv/2"
    out["thermal"] = th
    out.setdefault("meta", {}).setdefault("fit_info", {})["thermal"] = {"heat": heat, "grip": grip}
    return out


def main(argv=None) -> int:
    import dynfit as F
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--base", required=True, help="base DynEnv model JSON")
    ap.add_argument("--t-amb", choices=["air", "road", "mix"], default="air")
    ap.add_argument("--t-init", type=float, default=None)
    ap.add_argument("--holdout-tail", type=float, default=0.25)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    datas = [F.prepare(d) for d in F.load_data(a.npz)]
    datas = [d for d in datas if "tyre_core_c" in d]
    if not datas:
        print("no npz with tyre_core_c (tyretemp.py merge)", file=sys.stderr)
        return 1
    F.split(datas, a.holdout_tail, set())
    base = load_params(a.base)
    out = fit(base, [{**d, "seg": np.where(d["train"], d["seg"], -1)} for d in datas], a.t_amb, a.t_init)
    test = [{**d, "seg": np.where(d["train"], -1, d["seg"])} for d in datas]
    th = out["thermal"]
    errs = []
    for d in test:
        sim = simulate_temperature(d, th, a.t_amb)
        e = sim - d["tyre_core_c"]
        errs.append(e[np.isfinite(e)])
    e = np.concatenate(errs) if errs else np.zeros(0)
    if len(e):
        out["meta"]["fit_info"]["thermal"]["holdout_temp_err"] = {
            "median_abs_k": round(float(np.median(np.abs(e))), 2), "p90_abs_k": round(float(np.percentile(np.abs(e), 90)), 2)}
        print("held-out open-loop temperature error", out["meta"]["fit_info"]["thermal"]["holdout_temp_err"])
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
