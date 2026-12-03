"""Bounded NN residual for the DynEnv model (hybrid DynEnv, format laplab-dynenv/2): training only.

  pixi run python apps/laplab/dynres.py --model bridge/recordings/models/<car>_v2.json <a.npz> ... \
      --holdout <c.npz> -o bridge/recordings/models/<car>_v2_res.npz [--device cpu|cuda] [--threads 2]

The residual (dynenv.ResidualMLP, numpy inference in the simulation) adds d(vx_dot, vy_dot, r_dot) in every
sub-step on top of the structured model. Inputs: vx, vy, r, applied front wheel angle, throttle, brake, axle slip
angles and slip ratios, filtered ax / ay (dynenv.RES_FEATURES). Bounds: cap * tanh (cap = 15 % of the channel's
max acceleration in the data), fade to zero outside the training-support box and at standstill, exact left/right
mirror symmetry (the network is symmetrized, which is mirror augmentation built in).

Training (torch port of DynModel.frame / substep, TorchDyn, same equations; tests check parity):
  1. one-frame targets: from logged states (every training frame), one frame with the logged commands; loss on
     the velocity change of that frame (frame-level targets, physics in the loop so the features are the model's);
  2. unrolled fine-tune: 1-1.5 s open-loop rollouts with the recorded commands from many starts, loss on yaw rate,
     vy, vx and lateral position (dynfit.rollout_loss weights), plus a small penalty on the correction itself.
Writes the residual .npz (format laplab-dynres/1) and a model JSON next to it that points to it
(<output stem>.json, format /2; dynenv.load_params resolves the relative file). Both stay under
bridge/recordings/models/ (git-ignored: fitted to game data).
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

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from dynenv import (FORMAT_V2, RES_FEATURES, RES_ODD_IN, RES_ODD_OUT, RESIDUAL_FORMAT, DynModel,  # noqa: E402
                    load_params, save_params)

CAP_FRACTION = 0.15
HIDDEN = (64, 64)


# ============================================================================ torch port
def _t():
    import torch
    return torch


class TorchResidual:
    """The residual network in torch (same function as dynenv.ResidualMLP)."""

    def __init__(self, n_in: int, hidden=HIDDEN, n_out: int = 3, dtype=None, device="cpu", seed: int = 0):
        torch = _t()
        g = torch.Generator().manual_seed(seed)
        sizes = [n_in, *hidden, n_out]
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            w = torch.randn(sizes[i], sizes[i + 1], generator=g, dtype=torch.float64) / math.sqrt(sizes[i])
            if i == len(sizes) - 2:
                w = w * 0.0           # the correction starts at zero
            self.W.append(w.to(device=device, dtype=dtype).requires_grad_(True))
            self.b.append(torch.zeros(sizes[i + 1], dtype=dtype, device=device).requires_grad_(True))
        self.device, self.dtype = device, dtype
        self.set_norm(np.zeros(n_in), np.ones(n_in), -np.ones(n_in) * 1e9, np.ones(n_in) * 1e9, np.ones(n_in),
                      np.ones(n_out))

    def parameters(self):
        return [*self.W, *self.b]

    def set_norm(self, mean, std, lo, hi, margin, cap, v_off: float = 1.0, v_on: float = 3.0) -> None:
        torch = _t()
        f = lambda a: torch.as_tensor(np.asarray(a, float), dtype=self.dtype, device=self.device)  # noqa: E731
        self.np_norm = {"in_mean": np.asarray(mean, float), "in_std": np.asarray(std, float),
                        "box_lo": np.asarray(lo, float), "box_hi": np.asarray(hi, float),
                        "box_margin": np.asarray(margin, float), "cap": np.asarray(cap, float),
                        "v_off": float(v_off), "v_on": float(v_on)}
        self.mean, self.std, self.lo, self.hi, self.margin, self.cap = map(f, (mean, std, lo, hi, margin, cap))
        self.v_off, self.v_on = float(v_off), float(v_on)
        self.s_in = f(1.0 - 2.0 * RES_ODD_IN)
        self.s_out = f(1.0 - 2.0 * RES_ODD_OUT)

    def _g(self, x):
        torch = _t()
        h = (x - self.mean) / self.std
        for i in range(len(self.W)):
            h = h @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                h = torch.tanh(h)
        return self.cap * torch.tanh(h)

    def fade(self, x):
        torch = _t()
        out = torch.clamp(torch.maximum(self.lo - x, x - self.hi), min=0.0) / self.margin
        f = torch.clamp(1.0 - out, 0.0, 1.0).prod(dim=-1)
        sv = torch.clamp((x[..., 0].abs() - self.v_off) / max(self.v_on - self.v_off, 1e-6), 0.0, 1.0)
        return f * sv

    def __call__(self, x):
        y = 0.5 * (self._g(x) + self.s_out * self._g(x * self.s_in))
        return y * self.fade(x)[..., None]

    def to_npz_dict(self, meta: dict) -> dict:
        d = {"format": np.array(RESIDUAL_FORMAT), "n_layers": np.array(len(self.W)),
             "features": np.array(list(RES_FEATURES)), "meta": np.array(json.dumps(meta))}
        for i, (w, b) in enumerate(zip(self.W, self.b)):
            d[f"W{i}"] = w.detach().cpu().double().numpy()
            d[f"b{i}"] = b.detach().cpu().double().numpy()
        for k, v in self.np_norm.items():
            d[k] = np.asarray(v)
        return d


class TorchDyn:
    """DynModel.frame / substep in torch (batch), for training the residual through the dynamics.
    State: dict of tensors with the keys of STATE_KEYS (same meaning as dynenv.State)."""

    STATE_KEYS = ("X", "Y", "psi", "vx", "vy", "r", "omega", "ax_f", "ay_f", "thr_f", "gear_on", "delta_c",
                  "alpha_rel")

    def __init__(self, params: dict, device="cpu", dtype=None):
        torch = _t()
        self.torch = torch
        dtype = dtype or torch.float64
        self.dtype, self.device = dtype, device
        m = DynModel({**params, "residual": None})
        self.m = m
        f = lambda a: torch.as_tensor(np.asarray(a, float), dtype=dtype, device=device)  # noqa: E731
        self.f = f
        for k in ("wx", "wy", "fz0", "k_ax", "k_ay", "k_v2", "mu_y", "mu_x", "fz_ref", "ls_y", "ls_x", "a_pk",
                  "k_pk", "b_y", "c_y", "e_y", "b_x", "c_x", "e_x", "x_drive", "J", "tb", "relax", "mu_y_v2"):
            setattr(self, k, f(getattr(m, k)))
        self.tf_t, self.tf_v, self.tf_z = f(m.tq_f.t), f(m.tq_f.v), f(m.tq_f.z)
        self.tr_z = f(m.tq_r.z)

    # ---------------------------------------------------------------- pieces
    def wheel_angles(self, u):
        torch = self.torch
        a = self.m.steer_poly
        u = torch.clamp(u, -1.0, 1.0)
        fl = a[0] * u + a[1] * u * u + a[2] * u ** 3
        fr = a[0] * u - a[1] * u * u + a[2] * u ** 3
        z = torch.zeros_like(u)
        return torch.stack([fl, fr, z, z], dim=1)

    def _table(self, z, thr, v):
        torch = self.torch
        kt, kv = self.tf_t, self.tf_v

        def loc(knots, x):
            x = torch.clamp(x, knots[0], knots[-1])
            i = torch.clamp(torch.searchsorted(knots, x.detach().contiguous(), right=True) - 1, 0, len(knots) - 2)
            fr = (x - knots[i]) / (knots[i + 1] - knots[i])
            return i, fr

        it, ft = loc(kt, thr)
        iv, fv = loc(kv, v)
        return ((1 - ft) * ((1 - fv) * z[it, iv] + fv * z[it, iv + 1])
                + ft * ((1 - fv) * z[it + 1, iv] + fv * z[it + 1, iv + 1]))

    def drive_torques(self, thr, vx, gear_on):
        torch = self.torch
        v = vx.abs()
        tf = self._table(self.tf_z, thr, v)
        tr = self._table(self.tr_z, thr, v)
        fade = torch.clamp(vx / 0.3, 0.0, 1.0)
        tf = torch.where(tf < 0.0, tf * fade, tf)
        tr = torch.where(tr < 0.0, tr * fade, tr)
        if self.m.p_lim > 0.0:
            p = (2.0 * tf + tr) * torch.clamp(v, min=1.0) / self.m.R
            scale = torch.clamp(self.m.p_lim / torch.clamp(p, min=1.0), max=1.0)
            tf, tr = tf * scale, tr * scale
        return tf * gear_on, tr * gear_on

    def _mf(self, s, b, c, e):
        torch = self.torch
        bs = b * s
        u = bs - e * (bs - torch.atan(bs))
        phi = torch.atan(u)
        f = torch.sin(c * phi)
        du = b - e * (b - b / (1.0 + bs * bs))
        df = torch.cos(c * phi) * c / (1.0 + u * u) * du
        return f, df

    def tyre(self, alpha, kappa, fz, vx):
        torch = self.torch
        fzp = torch.clamp(fz, min=1.0)
        rel = fzp / self.fz_ref
        muy = self.mu_y * rel ** (self.ls_y - 1.0) * self.m.grip
        if self.m.speed_grip_on:
            muy = muy * torch.clamp(1.0 + self.mu_y_v2 * (vx * vx)[:, None], min=0.2)
        mux = self.mu_x * rel ** (self.ls_x - 1.0) * self.m.grip * torch.where(kappa > 0.0, self.x_drive,
                                                                                torch.ones_like(kappa))
        sx = kappa / self.k_pk
        sy = alpha / self.a_pk
        s2 = sx * sx + sy * sy
        small = s2 < 1e-12
        s_safe = torch.sqrt(torch.clamp(s2, min=1e-12))
        fy_s, _ = self._mf(s_safe, self.b_y, self.c_y, self.e_y)
        fx_s, dfx_s = self._mf(s_safe, self.b_x, self.c_x, self.e_x)
        gx = torch.where(small, self.b_x * self.c_x, fx_s / s_safe)
        gy = torch.where(small, self.b_y * self.c_y, fy_s / s_safe)
        fz_pos = torch.clamp(fz, min=0.0)
        fl = mux * fz_pos * gx * sx
        ft = muy * fz_pos * gy * sy
        cx2 = torch.where(small, torch.ones_like(sx), (sx / s_safe) ** 2)
        dfl = mux * fz_pos / self.k_pk * (torch.where(small, self.b_x * self.c_x, dfx_s) * cx2 + gx * (1.0 - cx2))
        return fl, ft, dfl

    # ---------------------------------------------------------------- integration
    def substep(self, s: dict, delta, thr, brk, dt: float, residual=None, feats_out=None) -> dict:
        torch, m = self.torch, self.m
        veps = m.v_eps
        vx, vy, r = s["vx"], s["vy"], s["r"]
        fz = torch.clamp(self.fz0 + self.k_ax * s["ax_f"][:, None] + self.k_ay * s["ay_f"][:, None]
                         + self.k_v2 * (vx * vx)[:, None], min=m.fz_min)
        vxw = vx[:, None] - r[:, None] * self.wy
        vyw = vy[:, None] + r[:, None] * self.wx
        cd, sd = torch.cos(delta), torch.sin(delta)
        vl = vxw * cd + vyw * sd
        vt = -vxw * sd + vyw * cd
        den = torch.clamp(vl.abs(), min=veps)
        alpha = -torch.atan2(vt, den)
        kappa = (s["omega"] * m.R - vl) / den
        out = dict(s)
        if m.relax_on:
            ar = s["alpha_rel"]
            a_rel = torch.where(self.relax > 0.0, torch.clamp(dt * den / torch.clamp(self.relax, min=1e-6), max=1.0),
                                torch.ones_like(den))
            alpha = ar + a_rel * (alpha - ar)
            out["alpha_rel"] = alpha
        fl, ft, dfl = self.tyre(alpha, kappa, fz, vx)
        tf, tr = self.drive_torques(thr, vx, s["gear_on"])
        om = s["omega"]
        dw_r = om[:, 2] - om[:, 3]
        c_lsd = torch.clamp(m.lsd_c0 + m.lsd_c1 * tr.abs(), max=0.8 * float(min(m.J[2:])) / dt)
        t_drive = torch.stack([tf, tf, 0.5 * tr - c_lsd * dw_r, 0.5 * tr + c_lsd * dw_r], dim=1)
        t_roll = m.t_roll * torch.tanh(om / 2.0)
        net = t_drive - m.R * fl - t_roll
        k_force = torch.clamp(dfl, min=0.0) * m.R / den
        jeff = self.J + dt * m.R * k_force
        w_free = om + dt * net / jeff
        tb = self.tb * torch.clamp(brk, 0.0, 1.0)[:, None]
        dw_b = dt * tb / jeff
        sign = torch.sign(w_free)
        w_new = torch.where(w_free.abs() <= dw_b, torch.zeros_like(w_free), w_free - sign * dw_b)
        fl_cap = (1.2 * self.mu_x * torch.clamp(self.x_drive, min=1.0) * torch.clamp(fz, min=0.0)
                  * (torch.clamp(fz, min=1.0) / self.fz_ref) ** (self.ls_x - 1.0) * m.grip)
        fl = torch.maximum(torch.minimum(fl + k_force * (w_new - om), fl_cap), -fl_cap)
        fxb = fl * cd - ft * sd
        fyb = fl * sd + ft * cd
        drag = m.c_drag * vx * vx.abs() + m.f_roll * torch.tanh(vx / 0.5)
        ax = (fxb.sum(1) - drag) / m.m
        ay = fyb.sum(1) / m.m
        mz = (self.wx * fyb - self.wy * fxb).sum(1)
        vx_dot = ax + vy * r
        vy_dot = ay - vx * r
        r_dot = mz / m.iz
        if residual is not None:
            feat = torch.stack([vx, vy, r, 0.5 * (delta[:, 0] + delta[:, 1]), thr, torch.clamp(brk, 0.0, 1.0),
                                0.5 * (alpha[:, 0] + alpha[:, 1]), 0.5 * (alpha[:, 2] + alpha[:, 3]),
                                0.5 * (kappa[:, 0] + kappa[:, 1]), 0.5 * (kappa[:, 2] + kappa[:, 3]),
                                s["ax_f"], s["ay_f"]], dim=1)
            if feats_out is not None:
                feats_out.append(feat.detach())
            d = residual(feat)
            vx_dot, vy_dot, r_dot = vx_dot + d[:, 0], vy_dot + d[:, 1], r_dot + d[:, 2]
            ax, ay = ax + d[:, 0], ay + d[:, 1]
            out["res_sq"] = s.get("res_sq", 0.0) + (d * d).sum(1)
        elif feats_out is not None:
            feats_out.append(torch.stack([vx, vy, r, 0.5 * (delta[:, 0] + delta[:, 1]), thr,
                                          torch.clamp(brk, 0.0, 1.0), 0.5 * (alpha[:, 0] + alpha[:, 1]),
                                          0.5 * (alpha[:, 2] + alpha[:, 3]), 0.5 * (kappa[:, 0] + kappa[:, 1]),
                                          0.5 * (kappa[:, 2] + kappa[:, 3]), s["ax_f"], s["ay_f"]], dim=1).detach())
        vx2 = vx + dt * vx_dot
        vy2 = vy + dt * vy_dot
        r2 = r + dt * r_dot
        stop = (vx2.abs() < 0.02) & (thr <= 0.0) & (vy2.abs() < 0.02)
        zero = torch.zeros_like(vx2)
        vx2 = torch.where(stop, zero, vx2)
        vy2 = torch.where(stop, zero, vy2)
        r2 = torch.where(stop & (r2.abs() < 0.02), zero, r2)
        w_new = torch.where(stop[:, None] & (w_new.abs() < 0.1), torch.zeros_like(w_new), w_new)
        c, sn = torch.cos(s["psi"]), torch.sin(s["psi"])
        out["X"] = s["X"] + dt * (vx2 * c - vy2 * sn)
        out["Y"] = s["Y"] + dt * (vx2 * sn + vy2 * c)
        out["psi"] = s["psi"] + dt * r2
        out["vx"], out["vy"], out["r"], out["omega"] = vx2, vy2, r2, w_new
        if m.load_tau > 0.0:
            a = min(1.0, dt / m.load_tau)
            out["ax_f"] = s["ax_f"] + a * (ax - s["ax_f"])
            out["ay_f"] = s["ay_f"] + a * (ay - s["ay_f"])
        else:
            out["ax_f"], out["ay_f"] = ax, ay
        out["alpha"] = alpha
        return out

    def frame(self, s: dict, u, thr, brk, residual=None, feats_out=None) -> dict:
        torch, m = self.torch, self.m
        delta = self.wheel_angles(u)
        thr = torch.clamp(thr, 0.0, 1.0)
        h = m.dt / m.n_sub
        a = min(1.0, h / m.thr_tau) if m.thr_tau > 0.0 else 1.0
        if m.steer_tau > 0.0:
            tau = m.steer_tau * torch.clamp(s["vx"].abs() / m.steer_tau_v, 0.0, 1.0)
            a_s = torch.where(tau > 1e-6, torch.clamp(h / torch.clamp(tau, min=1e-6), max=1.0),
                              torch.ones_like(tau))[:, None]
            dc = s["delta_c"]
        for _ in range(m.n_sub):
            s = dict(s)
            s["thr_f"] = s["thr_f"] + a * (thr - s["thr_f"])
            if m.steer_tau > 0.0:
                dc = dc + a_s * (delta - dc)
                s = self.substep(s, dc, s["thr_f"], brk, h, residual, feats_out)
                s["delta_c"] = dc
            else:
                s = self.substep(s, delta, s["thr_f"], brk, h, residual, feats_out)
        s["psi"] = torch.remainder(s["psi"] + math.pi, 2.0 * math.pi) - math.pi
        return s


# ============================================================================ data
def init_state(td: TorchDyn, datas, starts) -> dict:
    """Torch state at the logged frames `starts` [(data index, frame)] (as dynfit.simulate sets it)."""
    torch, m, f = td.torch, td.m, td.f
    g = lambda k: np.array([datas[di][k][i] for di, i in starts])  # noqa: E731
    yaw = g("yaw")
    s = {"psi": f(yaw), "X": f(g("x") + m.lr * np.cos(yaw)), "Y": f(g("y") + m.lr * np.sin(yaw)), "vx": f(g("vx"))}
    r = g("r")
    s["r"] = f(r)
    s["vy"] = f(g("vy") - r * (m.obs_ref - m.lr))
    s["omega"] = f(np.array([datas[di]["w_angular_velocity_radps"][i] for di, i in starts]))
    s["ax_f"] = f(np.array([datas[di]["acc"][i, 0] for di, i in starts]))
    s["ay_f"] = f(np.array([datas[di]["acc"][i, 1] for di, i in starts]))
    s["thr_f"] = f(g("throttle"))
    s["gear_on"] = f((g("gear") >= 1).astype(float))
    wa = np.array([np.nan_to_num(datas[di]["w_steering_angle_rad"][i]) for di, i in starts])
    s["delta_c"] = f(np.c_[wa[:, :2], np.zeros((len(starts), 2))])
    s["alpha_rel"] = f(np.array([np.nan_to_num(datas[di]["alpha"][i]) for di, i in starts]))
    return s


def clean_starts(datas, part: str, horizon_f: int, every_f: int, min_speed: float, max_n: int, seed: int):
    """Starts whose window has no dropped frames (the torch rollout steps exactly one frame per sample)."""
    import dynfit as F
    st = F.rollout_starts(datas, part, horizon_f, every_f, max_n=0, seed=seed, min_speed=min_speed)
    st = [(di, i) for di, i in st if (datas[di]["nfr"][i + 1:i + horizon_f + 1] == 1).all()
          and np.isfinite(datas[di]["w_steering_angle_rad"][i]).all()]
    if max_n and len(st) > max_n:
        rng = np.random.default_rng(seed)
        st = [st[k] for k in sorted(rng.choice(len(st), size=max_n, replace=False))]
    return st


def logged(td: TorchDyn, datas, starts, horizon_f: int, ds: int, dp: int) -> dict:
    """Inputs (H, B) and logged outputs (H+1, B) of the rollouts from `starts`."""
    f, m = td.f, td.m
    idx = np.array(starts)
    out = {}
    for name, key, off in (("u", "cmd_steer", 1 - ds), ("thr", "cmd_throttle", 1 - dp), ("brk", "cmd_brake", 1 - dp),
                           ("gear", "gear", 1)):
        out[name] = f(np.stack([np.array([datas[di][key][i + j + off] for di, i in idx]) for j in range(horizon_f)]))
    out["gear"] = (out["gear"] >= 1).to(td.dtype)
    for key in ("x", "y", "yaw", "vx", "vy", "r"):
        out["log_" + key] = f(np.stack([np.array([datas[di][key][i + j] for di, i in idx])
                                        for j in range(horizon_f + 1)]))
    # CG lateral velocity of the log (vy is reported obs_ref ahead of the rear axle)
    out["log_vy_cg"] = out["log_vy"] - out["log_r"] * (m.obs_ref - m.lr)
    return out


def rollout(td: TorchDyn, s0: dict, inp: dict, horizon_f: int, residual=None) -> dict:
    """Predicted (H+1, B) rear-axle x, y, yaw, vx, CG vy, r and the mean squared correction."""
    torch, m = td.torch, td.m
    s = dict(s0)
    rec = {k: [] for k in ("x", "y", "yaw", "vx", "vy", "r")}

    def put(s):
        rec["x"].append(s["X"] - m.lr * torch.cos(s["psi"]))
        rec["y"].append(s["Y"] - m.lr * torch.sin(s["psi"]))
        rec["yaw"].append(s["psi"])
        rec["vx"].append(s["vx"])
        rec["vy"].append(s["vy"])
        rec["r"].append(s["r"])

    put(s)
    for j in range(horizon_f):
        s["gear_on"] = inp["gear"][j]
        s = td.frame(s, inp["u"][j], inp["thr"][j], inp["brk"][j], residual)
        put(s)
    out = {k: torch.stack(v) for k, v in rec.items()}
    out["res_sq"] = s.get("res_sq", torch.zeros_like(s["vx"])) / max(1, horizon_f * m.n_sub)
    return out


def rollout_loss_t(pred: dict, inp: dict):
    """dynfit.rollout_loss in torch (yaw rate 0.05 rad/s, vy 0.1 m/s, vx 0.2 m/s, lateral position 0.2 m)."""
    torch = _t()
    er = (pred["r"] - inp["log_r"]) / 0.05
    ev = (pred["vy"] - inp["log_vy_cg"]) / 0.1
    ex = (pred["vx"] - inp["log_vx"]) / 0.2
    dx, dy = pred["x"] - inp["log_x"], pred["y"] - inp["log_y"]
    lat = -torch.sin(inp["log_yaw"]) * dx + torch.cos(inp["log_yaw"]) * dy
    el = lat / 0.2
    return (er ** 2 + ev ** 2 + ex ** 2 + el ** 2).mean()


# ============================================================================ training
def support_box(feats: np.ndarray, lo_q: float = 0.5, hi_q: float = 99.5, margin_frac: float = 0.2):
    """Per-feature support box (symmetric for the mirror-odd features), margins, mean and std."""
    lo = np.percentile(feats, lo_q, axis=0)
    hi = np.percentile(feats, hi_q, axis=0)
    odd = RES_ODD_IN > 0
    a = np.percentile(np.abs(feats), hi_q, axis=0)
    lo = np.where(odd, -a, lo)
    hi = np.where(odd, a, hi)
    span = np.maximum(hi - lo, 1e-6)
    margin = np.maximum(margin_frac * span, 1e-3)
    mean = np.where(odd, 0.0, feats.mean(0))
    std = np.where(odd, np.sqrt((feats ** 2).mean(0)), feats.std(0))
    return lo, hi, margin, mean, np.maximum(std, 1e-3)


def channel_caps(datas, part: str = "train", q: float = 99.9) -> tuple[np.ndarray, dict]:
    """cap = CAP_FRACTION x the channel's max acceleration (q-th percentile of |ax|, |ay|, |r_dot| in the data)."""
    ax, ay, rd = [], [], []
    for d in datas:
        m = d[part] & (np.abs(d["vx"]) > 1.0)
        ax.append(np.abs(d["acc"][m, 0]))
        ay.append(np.abs(d["acc"][m, 1]))
        r = d["r"]
        g = np.zeros_like(r)
        for sg in np.unique(d["seg"][m]):
            idx = np.nonzero(d["seg"] == sg)[0]
            if len(idx) >= 5:
                g[idx] = np.gradient(r[idx], d["t"][idx])
        rd.append(np.abs(g[m]))
    mx = np.array([np.percentile(np.concatenate(v), q) for v in (ax, ay, rd)])
    return CAP_FRACTION * mx, {"max_accel": mx.round(3).tolist(), "percentile": q, "fraction": CAP_FRACTION}


def train(params: dict, datas, device="cpu", threads: int = 2, log=print, frame_epochs: int = 4,
          frame_batch: int = 4096, frame_max: int = 120000, unroll_s: float = 1.0, unroll_iters: int = 150,
          unroll_batch: int = 128, lam_res: float = 0.02, seed: int = 0) -> tuple[TorchResidual, dict]:
    torch = _t()
    torch.set_num_threads(max(1, threads))
    torch.manual_seed(seed)
    dtype = torch.float64
    td = TorchDyn(params, device=device, dtype=dtype)
    ds, dp = int(params["steering"]["delay_frames"]), int(params["powertrain"]["delay_frames"])
    info = {"device": str(device), "threads": threads}
    t0 = time.time()
    # ---- support box and normalization from the base model's features at the logged training states
    st_feat = clean_starts(datas, "train", 1, every_f=3, min_speed=0.0, max_n=60000, seed=seed + 1)
    feats = []
    with torch.no_grad():
        inp = logged(td, datas, st_feat, 1, ds, dp)
        s0 = init_state(td, datas, st_feat)
        s0["gear_on"] = inp["gear"][0]
        td.frame(s0, inp["u"][0], inp["thr"][0], inp["brk"][0], None, feats)
    F = torch.cat(feats).cpu().numpy()
    F = F[np.abs(F[:, 0]) > 1.0]
    lo, hi, margin, mean, std = support_box(F)
    cap, cap_info = channel_caps(datas)
    net = TorchResidual(len(RES_FEATURES), dtype=dtype, device=device, seed=seed)
    net.set_norm(mean, std, lo, hi, margin, cap)
    info.update({"support_frames": int(len(F)), "caps": cap.round(4).tolist(), "cap_info": cap_info})
    log(f"support box from {len(F)} frames, caps {cap.round(3)}")

    # ---- phase 1: one-frame targets
    st1 = clean_starts(datas, "train", 1, every_f=1, min_speed=1.0, max_n=frame_max, seed=seed + 2)
    with torch.no_grad():
        inp1 = logged(td, datas, st1, 1, ds, dp)
        s01 = init_state(td, datas, st1)
        base = rollout(td, s01, inp1, 1, None)
        err0 = torch.stack([base["vx"][1] - inp1["log_vx"][1], base["vy"][1] - inp1["log_vy_cg"][1],
                            base["r"][1] - inp1["log_r"][1]], 1) / td.m.dt
    scale = err0.std(0).clamp(min=1e-3)
    info["frame_err_std_base"] = scale.cpu().numpy().round(4).tolist()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    n1 = len(st1)
    hist1 = []
    for ep in range(frame_epochs):
        perm = torch.randperm(n1)
        tot = 0.0
        for k in range(0, n1, frame_batch):
            b = perm[k:k + frame_batch]
            s = {kk: (v[b] if torch.is_tensor(v) and v.dim() >= 1 else v) for kk, v in s01.items()}
            ib = {kk: v[:, b] for kk, v in inp1.items()}
            pr = rollout(td, s, ib, 1, net)
            e = torch.stack([pr["vx"][1] - ib["log_vx"][1], pr["vy"][1] - ib["log_vy_cg"][1],
                             pr["r"][1] - ib["log_r"][1]], 1) / td.m.dt / scale
            loss = (e ** 2).mean() + lam_res * (pr["res_sq"] / (net.cap ** 2).sum()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(b)
        hist1.append(round(tot / n1, 5))
        log(f"  frame epoch {ep}: loss {tot / n1:.4f} (base 1.0 per channel), {time.time() - t0:.0f} s")
    info["frame_loss"] = hist1
    info["frame_starts"] = n1

    # ---- phase 2: unrolled fine-tune
    H = int(round(unroll_s * 60))
    st2 = clean_starts(datas, "train", H, every_f=10, min_speed=3.0, max_n=0, seed=seed + 3)
    log(f"unrolled fine-tune: {len(st2)} starts, horizon {H} frames")
    with torch.no_grad():
        inp2 = logged(td, datas, st2, H, ds, dp)
        s02 = init_state(td, datas, st2)
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    n2 = len(st2)
    hist2 = []
    rng = np.random.default_rng(seed + 4)
    # base loss for reference
    with torch.no_grad():
        b = torch.as_tensor(rng.choice(n2, size=min(n2, 1024), replace=False))
        s = {kk: (v[b] if torch.is_tensor(v) and v.dim() >= 1 else v) for kk, v in s02.items()}
        ib = {kk: v[:, b] for kk, v in inp2.items()}
        info["unroll_loss_base"] = round(float(rollout_loss_t(rollout(td, s, ib, H, None), ib)), 4)
        info["unroll_loss_after_frame_phase"] = round(float(rollout_loss_t(rollout(td, s, ib, H, net), ib)), 4)
        ref_b = b
    log(f"  unroll loss base {info['unroll_loss_base']}, after frame phase {info['unroll_loss_after_frame_phase']}")
    info["frame_phase_reverted"] = False
    if info["unroll_loss_after_frame_phase"] > info["unroll_loss_base"]:
        # one-frame fits can compound over a rollout: start the fine-tune from a zero correction instead
        with torch.no_grad():
            net.W[-1].zero_()
            net.b[-1].zero_()
        info["frame_phase_reverted"] = True
        log("  frame phase made rollouts worse: fine-tune starts from a zero correction")
    best = (info["unroll_loss_base"], [w.detach().clone() for w in net.parameters()])         if info["frame_phase_reverted"] else (float("inf"), None)
    for it in range(unroll_iters):
        b = torch.as_tensor(rng.choice(n2, size=min(n2, unroll_batch), replace=False))
        s = {kk: (v[b] if torch.is_tensor(v) and v.dim() >= 1 else v) for kk, v in s02.items()}
        ib = {kk: v[:, b] for kk, v in inp2.items()}
        pr = rollout(td, s, ib, H, net)
        loss = rollout_loss_t(pr, ib) + lam_res * (pr["res_sq"] / (net.cap ** 2).sum()).mean()
        if not torch.isfinite(loss):
            log("  non-finite loss, skipped")
            continue
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if it % 25 == 0 or it == unroll_iters - 1:
            with torch.no_grad():
                s = {kk: (v[ref_b] if torch.is_tensor(v) and v.dim() >= 1 else v) for kk, v in s02.items()}
                ib = {kk: v[:, ref_b] for kk, v in inp2.items()}
                lv = float(rollout_loss_t(rollout(td, s, ib, H, net), ib))
            hist2.append([it, round(lv, 4)])
            if lv < best[0]:
                best = (lv, [w.detach().clone() for w in net.parameters()])
            log(f"  unroll iter {it}: batch loss {float(loss.detach()):.4f}, reference loss {lv:.4f}, "
                f"{time.time() - t0:.0f} s")
    if best[1] is not None:
        with torch.no_grad():
            for w, wb in zip(net.parameters(), best[1]):
                w.copy_(wb)
    info.update({"unroll_starts": n2, "unroll_horizon_frames": H, "unroll_hist": hist2,
                 "unroll_loss_best": round(best[0], 4), "seconds": round(time.time() - t0, 1)})
    return net, info


# ============================================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="bagdata.py .npz files")
    ap.add_argument("--model", required=True, help="structured base model (format /1 or /2)")
    ap.add_argument("--holdout", action="append", default=[])
    ap.add_argument("--holdout-tail", type=float, default=0.0)
    ap.add_argument("-o", "--output", required=True, help="residual .npz (a model JSON with the same stem is written)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--frame-epochs", type=int, default=4)
    ap.add_argument("--frame-max", type=int, default=120000, help="one-frame targets: at most this many frames")
    ap.add_argument("--unroll-batch", type=int, default=128)
    ap.add_argument("--unroll-s", type=float, default=1.0)
    ap.add_argument("--unroll-iters", type=int, default=150)
    ap.add_argument("--lam-res", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args(argv)
    import dynfit as F
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    params = load_params(args.model)
    params.pop("residual", None)
    paths = list(args.data) + [h for h in args.holdout if h not in args.data]
    datas = F.load_data(paths)
    F.split(datas, args.holdout_tail, {Path(h).name for h in args.holdout})
    net, info = train(params, datas, device=args.device, threads=args.threads, log=log,
                      frame_epochs=args.frame_epochs, frame_max=args.frame_max, unroll_s=args.unroll_s,
                      unroll_iters=args.unroll_iters, unroll_batch=args.unroll_batch,
                      lam_res=args.lam_res, seed=args.seed)
    out = Path(args.output)
    meta = {"base_model": Path(args.model).name, "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "data": [Path(p).name for p in paths], "holdout": [Path(h).name for h in args.holdout],
            "train_info": info, "notes": "fitted by apps/laplab/dynres.py; game-derived, do not publish"}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **net.to_npz_dict(meta))
    hp = copy.deepcopy(params)
    hp["format"] = FORMAT_V2
    hp["residual"] = {"file": out.name, "format": RESIDUAL_FORMAT, "features": list(RES_FEATURES)}
    hp["meta"] = {**hp.get("meta", {}), "model": out.stem, "residual_info": info}
    model_out = out.with_suffix(".json")
    if not args.no_validate:
        hv = copy.deepcopy(hp)
        hv["residual"]["file"] = str(out.resolve())
        val = {"rollouts": F.validate_rollouts(hv, datas, "test")}
        log(f"rollouts (held out) {val['rollouts']}")
        hp["validation"] = {**{k: v for k, v in hp.get("validation", {}).items() if k != "closed_loop"},
                            "rollouts": val["rollouts"], "validated": dt.datetime.now().astimezone().isoformat(timespec="seconds")}
    save_params(hp, model_out)
    log(f"wrote {out} and {model_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
