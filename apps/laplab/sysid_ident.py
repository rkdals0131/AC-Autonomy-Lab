"""Identifiability check of the sysid campaign without the game: synthetic campaign data from DynEnv with known
parameters, fitted with dynfit, parameters compared with the truth; leave-one-group-out ablations show which
maneuver groups matter. Also the answer-key grading of a real campaign fit (metrics only).

  # truth = a model JSON (+ the format /2 terms set below), campaign catalog driven in DynEnv(truth), bag-like npz
  pixi run python apps/laplab/sysid_ident.py gen --truth bridge/recordings/models/<model>.json --out <dir>
  pixi run python apps/laplab/sysid_ident.py gen --truth <model.json> --out <dir> --plan maneuvers   # old 105-run plan
  # fits (dynfit --structured) on all data and with each maneuver group left out, then the recovery table
  pixi run python apps/laplab/sysid_ident.py fit --data <dir> --ablate steady,transient,combined,longitudinal
  pixi run python apps/laplab/sysid_ident.py report --data <dir> [--data <dir2> ...]
  # a real campaign fit against the car's plain data files (acdata.py): relative errors only
  pixi run python apps/laplab/sysid_ident.py grade --model <fit.json> --car-dir <AC>/content/cars/<car>/data

`gen` writes <dir>/truth.json, <dir>/session/ (a campaign session: runs.jsonl, traj, meta, plan, design check) and
<dir>/synth.npz in bagdata.py's format (one row per frame: GT pose/twist, applied pedals, per-wheel forces, loads,
slip angles / ratios, wheel speeds and angles, body accelerations, the commands, armed/epoch, man_kind labels).
`fit` runs dynfit.py as a subprocess per data variant (<dir>/fit_<variant>.json); variants: all, and no_<group>
(the group's frames disarmed). `report` compares every fit with the truth: physical quantities (static loads,
inertia, peak friction at several loads, cornering stiffness, speed grip, relaxation length, steering angles,
compliance, torque maps, brakes, drag, rolling resistance, load transfer, downforce) as relative errors ->
<dir>/ident.json + ident.md.

Data policy: a truth built from a game-fitted model lives under bridge/recordings/ (git-ignored); the tests use
dynenv.default_params only.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import campaign as cp  # noqa: E402
import maneuvers as mv  # noqa: E402
import sysid_catalog as sc  # noqa: E402
from driver import Command  # noqa: E402
import dynenv as _de  # noqa: E402
from dynenv import DynEnv, DynModel, State, default_params, load_params, tyre_eval  # noqa: E402

FORMAT_V2 = getattr(_de, "FORMAT_V2", None)     # the /2 terms (compliance, relaxation, speed grip) come with dynenv v2

V2_TERMS = {"compliance_tau_s": 0.012, "compliance_v_full": 2.0, "relax_m": 0.30, "mu_y_v2": 1.0e-4}
ROW_LEN = 18 + 7 * 4        # SynthRecorder row: 18 scalars + 7 per-wheel quadruples


# ============================================================================ truth
def make_truth(base: dict, terms: dict | None = None) -> dict:
    """A format /2 truth: the base model with transport delays of 1 frame and the optional terms (steering
    compliance, lateral relaxation, speed grip) switched on, no residual."""
    t = copy.deepcopy(base)
    terms = {**V2_TERMS, **(terms or {})}
    if FORMAT_V2 is None:
        raise RuntimeError("the identifiability truth needs dynenv.py format /2 (laplab-dynenv/2)")
    t["format"] = FORMAT_V2
    t.pop("residual", None)
    t["steering"] = {**t["steering"], "delay_frames": 1, "compliance_tau_s": terms["compliance_tau_s"],
                     "compliance_v_full": terms["compliance_v_full"]}
    t["powertrain"] = {**t["powertrain"], "delay_frames": 1}
    for k in ("tyre_front", "tyre_rear"):
        t[k] = {**t[k], "relax_m": terms["relax_m"], "mu_y_v2": terms["mu_y_v2"]}
    t["meta"] = {**t.get("meta", {}), "model": "truth", "notes": "identifiability truth (sysid_ident.py)"}
    t["validation"] = {}
    return t


# ============================================================================ synthetic recorder
class SynthRecorder:
    """DynEnv wrapper that logs every frame like bagdata.py would from the game's topics (armed from reset to
    release, a new DriveControl epoch per reset). noise: relative 1-sigma noise on forces / loads / accelerations
    (0 = clean, like the game's ground truth)."""

    def __init__(self, env: DynEnv, noise: float = 0.0, seed: int = 0):
        self.env, self.noise = env, noise
        self.rng = np.random.default_rng(seed)
        self.vehicle = env.vehicle
        self.epoch = 0
        self.rows: list[np.ndarray] = []
        self._cmd = Command(steer=0.0, throttle=0.0, brake=1.0)

    def reset(self, x, y, yaw):
        obs = self.env.reset(x, y, yaw)
        self.epoch += 1
        self._cmd = Command(steer=0.0, throttle=0.0, brake=1.0)
        self._log(obs)
        return obs

    def step(self, cmd: Command):
        self._cmd = cmd
        obs = self.env.step(cmd)
        self._log(obs)
        return obs

    def release(self):
        self.env.release()

    def close(self):
        self.env.close()

    def _log(self, obs) -> None:
        e, s, m = self.env, self.env.s, self.env.model
        d = s.delta[0]
        fl, ft = s.fl[0].copy(), s.ft[0].copy()
        fxb = fl * np.cos(d) - ft * np.sin(d)
        fyb = fl * np.sin(d) + ft * np.cos(d)
        v = float(s.vx[0])
        drag = m.c_drag * v * abs(v) + m.f_roll * math.tanh(v / 0.5)
        ax, ay = (fxb.sum() - drag) / m.m, fyb.sum() / m.m
        fz = s.fz[0].copy()
        if self.noise > 0:
            n = self.noise
            fl = fl + n * self.rng.normal(size=4) * np.maximum(np.abs(fl), 50.0)
            ft = ft + n * self.rng.normal(size=4) * np.maximum(np.abs(ft), 50.0)
            fz = fz + n * self.rng.normal(size=4) * np.maximum(fz, 100.0)
            ax, ay = ax + n * 3.0 * self.rng.normal(), ay + n * 3.0 * self.rng.normal()
        ap = e._applied
        c = self._cmd
        row = np.empty(ROW_LEN)
        row[:18] = (e.t, obs.x, obs.y, obs.yaw, obs.vx, obs.vy, obs.yaw_rate, ap.throttle, ap.brake, e.gear, obs.rpm,
                    math.degrees(float(d[:2].mean())), self.epoch, c.steer, c.throttle, c.brake, ax, ay)
        row[18:] = np.concatenate([s.omega[0], d, fz, np.degrees(s.alpha[0]), s.kappa_obs[0], -fl, ft])
        self.rows.append(row)

    def arrays(self) -> dict:
        """bagdata.py-format arrays."""
        a = np.vstack(self.rows) if self.rows else np.zeros((0, ROW_LEN))
        n = len(a)
        col = lambda k: a[:, k].copy()  # noqa: E731
        w = lambda j: a[:, 18 + 4 * j: 22 + 4 * j].copy()  # noqa: E731
        out = {"t": col(0), "x": col(1), "y": col(2), "yaw": col(3), "vx": col(4), "vy": col(5), "r": col(6),
               "throttle": col(7), "brake": col(8), "gear": col(9).astype(int), "rpm": col(10), "steer_deg": col(11),
               "epoch": col(12).astype(int), "cmd_steer": col(13), "cmd_throttle": col(14), "cmd_brake": col(15),
               "acc": np.c_[col(16), col(17), np.zeros(n)], "w_angular_velocity_radps": w(0),
               "w_steering_angle_rad": w(1), "w_load_n": w(2), "w_slip_angle_deg": w(3), "w_slip_ratio": w(4),
               "w_fx": w(5), "w_fy": w(6)}
        out["t_rx"] = out["t"].copy()
        out["paused"] = np.zeros(n, bool)
        out["armed"] = np.ones(n, bool)
        out["cmd_age"] = np.zeros(n)
        out["w_loaded_radius_m"] = np.full((n, 4), self.env.model.R)
        out["w_surface_grip"] = np.full((n, 4), self.env.model.grip)
        out["w_suspension_travel_m"] = np.zeros((n, 4))
        out["w_mz"] = np.zeros((n, 4))
        out["vel_base"] = np.c_[out["vx"], out["vy"], np.zeros(n)]
        out["omega_base"] = np.c_[np.zeros(n), np.zeros(n), out["r"]]
        out["drive_torque"] = np.zeros(n)
        return out


# ============================================================================ gen
def generate(truth: dict, out_dir: Path, area: mv.Area, keepout: list, plan: str = "campaign", noise: float = 0.0,
             probe: dict | None = None, only: tuple = (), log=print) -> Path:
    """Drive the plan in DynEnv(truth) with the synthetic recorder; write the session, synth.npz (labelled)."""
    from bagdata import label_runs
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    rec = SynthRecorder(DynEnv(copy.deepcopy(truth)), noise=noise)
    sess_dir = out_dir / "session"
    if plan == "campaign":
        sess = cp.OfflineSession(rec, {"track_id": "synthetic", "car_id": "truth"})
        opts = cp.Options(probe=probe, only=only, env_name="dyn")
        camp = cp.Campaign(sess, sess_dir, area, rec.vehicle, keepout, opts, log=log)
        camp.write_meta(sess.info)
        code, status, detail = cp._drive(camp)
        cp._finish(camp, code, status, detail)
        if code != 0:
            raise RuntimeError(f"campaign in DynEnv ended with {status} ({detail})")
        cp.design_check(sess_dir)
    elif plan == "maneuvers":            # the earlier default plan (maneuvers.py, 105 runs), for comparison
        (sess_dir / "traj").mkdir(parents=True, exist_ok=True)
        runs = []
        for i, m in enumerate(mv.default_plan()):
            r = mv.run_maneuver(rec, m, area, rec.vehicle, mv.RunConfig(traj_hz=0.0))
            runs.append({"run": f"p0_{i:03d}_{m.name()}", "pass": 0, **r})
        (sess_dir / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs), encoding="utf-8")
        (sess_dir / "meta.json").write_text(json.dumps({"session": "maneuvers", "area": area.__dict__}),
                                            encoding="utf-8")
    else:
        raise ValueError(plan)
    d = rec.arrays()
    d["man_kind"] = label_runs(d["t"], [str(sess_dir / "runs.jsonl")])
    np.savez_compressed(out_dir / "synth.npz", **d)
    log(f"gen: {len(d['t'])} frames ({len(d['t']) / 3600 / 60:.2f} h sim) -> {out_dir / 'synth.npz'}")
    return out_dir / "synth.npz"


# ============================================================================ fit
def variant_npz(src: Path, out: Path, drop_kinds: set[str]) -> Path:
    d = dict(np.load(src))
    if drop_kinds:
        drop = np.isin(d["man_kind"], sorted(drop_kinds))
        d["armed"] = d["armed"] & ~drop
    np.savez_compressed(out, **d)
    return out


def fit_variants(data_dir: Path, ablate: list[str], log=print, timeout_s: float = 7200.0,
                 extra: list[str] | None = None, workers: int = 2, with_all: bool = True) -> dict:
    """dynfit --structured per variant (all + no_<group>), at most `workers` at a time, below-normal priority."""
    data_dir = Path(data_dir)
    truth = load_params(data_dir / "truth.json")
    src = data_dir / "synth.npz"
    variants = {"all": set()} if with_all else {}
    for g in ablate:
        variants[f"no_{g}"] = set(sc.GROUPS[g])
    jobs = []
    for name, drop in variants.items():
        npz = src if not drop else variant_npz(src, data_dir / f"synth_{name}.npz", drop)
        outp = data_dir / f"fit_{name}.json"
        tw = float(truth["chassis"]["track_f"])
        cmd = [sys.executable, str(HERE / "dynfit.py"), str(npz), "-o", str(outp), "--structured",
               "--wheelbase", str(truth["chassis"]["wheelbase"]), "--track-width", str(tw), "--workers", "1"]
        rp = data_dir / "session" / "runs.jsonl"
        if rp.exists() and any(r.get("kind") == "circle" for r in cp.read_jsonl(rp)):
            cmd += ["--limit-session", str(data_dir / "session")]
        cmd += list(extra or [])
        jobs.append((name, cmd, data_dir / f"fit_{name}.log"))
    env = {**os.environ, "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    flags = 0x4000 if sys.platform == "win32" else 0
    running: list = []
    res = {}
    pending = list(jobs)
    while pending or running:
        while pending and len(running) < max(1, workers):
            name, cmd, lp = pending.pop(0)
            log(f"fit {name}: {' '.join(cmd[1:4])} ...")
            fh = lp.open("w", encoding="utf-8")
            running.append((name, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                                   creationflags=flags), fh, time.time()))
        time.sleep(2.0)
        for item in list(running):
            name, p, fh, t0 = item
            rc = p.poll()
            if rc is None and time.time() - t0 > timeout_s:
                p.kill()
                rc = -9
            if rc is not None:
                fh.close()
                running.remove(item)
                res[name] = {"rc": rc, "s": round(time.time() - t0)}
                log(f"fit {name}: rc {rc} in {time.time() - t0:.0f} s")
    return res


# ============================================================================ compare
def _tyre(params: dict, axle: str, fz, alpha_deg=0.0, kappa=0.0, vx=None):
    t = params[f"tyre_{axle}"]
    from dynenv import TyreVec
    tv = TyreVec.from_axle(t)
    gy = None
    if vx is not None and t.get("mu_y_v2"):
        gy = max(1.0 + float(t["mu_y_v2"]) * vx * vx, 0.2)
    fl, ft, _ = tyre_eval(np.atleast_1d(math.radians(alpha_deg)), np.atleast_1d(kappa), np.atleast_1d(float(fz)),
                          float(params.get("surface_grip", 1.0)), tv, gy)
    return float(fl[0]), float(ft[0])


def peak_fy(params: dict, axle: str, fz: float, vx: float | None = None) -> float:
    return max(abs(_tyre(params, axle, fz, a, 0.0, vx)[1]) for a in np.linspace(0.5, 25.0, 99))


def peak_fx(params: dict, axle: str, fz: float, sign: float = 1.0) -> float:
    return max(abs(_tyre(params, axle, fz, 0.0, sign * k)[0]) for k in np.linspace(0.005, 0.6, 120))


def corner_stiff(params: dict, axle: str, fz: float) -> float:
    return _tyre(params, axle, fz, 0.5)[1] / math.radians(0.5)


def quantities(p: dict) -> dict:
    """Physical quantities of a model (for the truth / fit comparison)."""
    c, ld, pt = p["chassis"], p["loads"], p["powertrain"]
    fz0 = np.asarray(ld["fz0"], float)
    q = {"mass": c["mass"], "front_static_share": fz0[:2].sum() / fz0.sum(), "lf": c["lf"], "iz": c["iz"],
         "load_transfer_lat_front": abs(ld["k_ay"][1] - ld["k_ay"][0]) / 2,
         "load_transfer_lat_rear": abs(ld["k_ay"][3] - ld["k_ay"][2]) / 2,
         "load_transfer_long": (ld["k_ax"][2] + ld["k_ax"][3] - ld["k_ax"][0] - ld["k_ax"][1]) / 2,
         "downforce_n_per_v2": float(np.sum(ld["k_v2"])),
         "downforce_front_share": float(np.sum(ld["k_v2"][:2]) / max(abs(np.sum(ld["k_v2"])), 1e-9)),
         "drag_n_per_v2": p["aero"]["drag_n_per_v2"], "rolling_n": p["aero"].get("rolling_n", 0.0)}
    fzs = {"front": float(fz0[0]), "rear": float(fz0[2])}
    for axle in ("front", "rear"):
        f0 = fzs[axle]
        t = p[f"tyre_{axle}"]
        for k, fz in (("lo", 0.6 * f0), ("ref", f0), ("hi", 1.5 * f0)):
            q[f"{axle}_peak_fy_{k}"] = peak_fy(p, axle, fz)
            q[f"{axle}_peak_fx_brake_{k}"] = peak_fx(p, axle, fz, -1.0)
        q[f"{axle}_peak_fx_drive_ref"] = peak_fx(p, axle, f0, 1.0)
        q[f"{axle}_cornering_stiffness"] = corner_stiff(p, axle, f0)
        q[f"{axle}_peak_slip_angle_deg"] = t["alpha_pk_deg"]
        q[f"{axle}_speed_grip_35"] = peak_fy(p, axle, f0, 35.0) / max(peak_fy(p, axle, f0, 0.0), 1e-6)
        q[f"{axle}_relax_m"] = float(t.get("relax_m", 0.0) or 0.0)
    m = DynModel(p)
    for u in (0.25, 0.5, 1.0):
        q[f"steer_fl_deg_u{u:g}"] = math.degrees(float(m.wheel_angles(np.array([u]))[0, 0]))
        q[f"steer_fr_deg_u{u:g}"] = math.degrees(float(m.wheel_angles(np.array([u]))[0, 1]))
    q["steer_compliance_tau_s"] = float(p["steering"].get("compliance_tau_s", 0.0) or 0.0)
    q["steer_delay_frames"] = p["steering"].get("delay_frames", 1)
    for v in (2.0, 10.0, 20.0, 30.0):
        q[f"front_wheel_nm_thr1_v{v:g}"] = float(m.tq_f(np.array([1.0]), np.array([v]))[0])
        q[f"rear_axle_nm_thr1_v{v:g}"] = float(m.tq_r(np.array([1.0]), np.array([v]))[0])
        q[f"rear_axle_nm_thr0.5_v{v:g}"] = float(m.tq_r(np.array([0.5]), np.array([v]))[0])
        q[f"coast_nm_thr0_v{v:g}"] = float(m.tq_r(np.array([0.0]), np.array([v]))[0]
                                           + 2 * m.tq_f(np.array([0.0]), np.array([v]))[0])
    q["brake_front_nm"], q["brake_rear_nm"] = p["brakes"]["front_nm"], p["brakes"]["rear_nm"]
    q["wheel_inertia_f"], q["wheel_inertia_r"] = pt["wheel_inertia_f"], pt["wheel_inertia_r"]
    q["lsd_c0"], q["lsd_c1"] = pt.get("lsd_c0", 0.0), pt.get("lsd_c1", 0.0)
    q["power_limit_w"] = float(pt.get("power_limit_w", 0.0) or 0.0)
    return {k: float(v) for k, v in q.items()}


def rel_errors(fit: dict, truth: dict) -> dict:
    qf, qt = quantities(fit), quantities(truth)
    out = {}
    for k, t in qt.items():
        f = qf.get(k)
        if f is None:
            continue
        if abs(t) < 1e-9:
            out[k] = {"abs_err": round(f - t, 5), "rel_err_pct": None}
        else:
            out[k] = {"rel_err_pct": round(100.0 * (f - t) / abs(t), 2)}
    return out


def report(data_dirs: list[Path], log=print) -> dict:
    res = {}
    for dd in data_dirs:
        dd = Path(dd)
        truth = load_params(dd / "truth.json")
        fits = {}
        for fp in sorted(dd.glob("fit_*.json")):
            try:
                fits[fp.stem[4:]] = rel_errors(load_params(fp), truth)
            except Exception as e:  # noqa: BLE001
                fits[fp.stem[4:]] = {"error": str(e)}
        res[dd.name] = fits
    out = Path(data_dirs[0]) / "ident.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    cols = [(d, v) for d, fits in res.items() for v in fits]
    keys = []
    for d, v in cols:
        for k in res[d][v]:
            if k not in keys and k != "error":
                keys.append(k)
    lines = ["# Identifiability: fitted vs truth (relative error %, |abs| for zero-truth terms)", "",
             "| quantity | " + " | ".join(f"{d}/{v}" for d, v in cols) + " |", "|---|" + "---:|" * len(cols)]
    for k in keys:
        cells = []
        for d, v in cols:
            e = res[d][v].get(k)
            if e is None:
                cells.append("-")
            elif e.get("rel_err_pct") is None:
                cells.append(f"abs {e.get('abs_err')}")
            else:
                cells.append(f"{e['rel_err_pct']:+.1f}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    (Path(data_dirs[0]) / "ident.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))
    return res


# ============================================================================ direct (data-level) estimates
def geometric_slip(d: dict, chassis: dict, v_eps: float = 1.0) -> np.ndarray:
    """Per-wheel geometric slip angle (rad, game sign) from the logged body motion and wheel angles (the same
    kinematics as DynModel.substep), CG lateral velocity from the reported one (obs_vy_ref_m)."""
    lf, L = float(chassis["lf"]), float(chassis["wheelbase"])
    lr = L - lf
    tf, tr = float(chassis["track_f"]), float(chassis["track_r"])
    wx = np.array([lf, lf, -lr, -lr])
    wy = np.array([tf / 2, -tf / 2, tr / 2, -tr / 2])
    r = d["r"][:, None]
    vy = (d["vy"] - d["r"] * (float(chassis.get("obs_vy_ref_m", lr)) - lr))[:, None]
    vxw = d["vx"][:, None] - r * wy
    vyw = vy + r * wx
    dl = np.nan_to_num(d["w_steering_angle_rad"])
    vl = vxw * np.cos(dl) + vyw * np.sin(dl)
    vt = -vxw * np.sin(dl) + vyw * np.cos(dl)
    return -np.arctan2(vt, np.maximum(np.abs(vl), v_eps)), np.abs(vl)


def relax_direct(d: dict, chassis: dict, mask: np.ndarray, sigmas=None) -> dict:
    """Lateral relaxation length per axle from the reported slip angle following the geometric one,
    d alpha / dx = (alpha_geo - alpha) / sigma (grid search, front and rear wheels separately), on the frames in
    mask (contiguous runs of the same epoch, vx > 5 m/s). Needs a reported slip angle that is the relaxed one."""
    sigmas = np.r_[0.0, np.linspace(0.05, 1.2, 47)] if sigmas is None else np.asarray(sigmas)
    ag, vl = geometric_slip(d, chassis)
    ar = np.radians(d["w_slip_angle_deg"])
    t = d["t"]
    ok = mask & (d["vx"] > 5.0)
    out = {}
    for axle, wh in (("front", (0, 1)), ("rear", (2, 3))):
        sse = np.zeros(len(sigmas))
        n = 0
        idx = np.nonzero(ok)[0]
        if len(idx) < 100:
            out[axle] = None
            continue
        breaks = np.nonzero((np.diff(idx) != 1) | (np.diff(d["epoch"][idx]) != 0))[0]
        for seg in np.split(idx, breaks + 1):
            if len(seg) < 30:
                continue
            dt_ = np.diff(t[seg], prepend=t[seg[0]])
            w = list(wh)
            a = np.repeat(ar[seg[0], w][None, :], len(sigmas), 0)          # (n_sigma, 2)
            inv = np.where(sigmas > 0, 1.0 / np.maximum(sigmas, 1e-9), 1e9)[:, None]
            for j, i in enumerate(seg):
                gain = 1.0 - np.exp(-dt_[j] * vl[i, w][None, :] * inv)     # exact first-order lag over the frame
                a = a + gain * (ag[i, w][None, :] - a)
                if j >= 5:
                    sse += ((a - ar[i, w][None, :]) ** 2).sum(1)
            n += 2 * (len(seg) - 5)
        k = int(np.argmin(sse))
        rms = np.sqrt(sse / max(n, 1))
        out[axle] = {"sigma_m": float(sigmas[k]), "rms_deg": round(math.degrees(float(rms[k])), 4),
                     "rms_deg_at_0": round(math.degrees(float(rms[0])), 4), "frames": n // 2}
    return out


def direct_estimates(data_dir: Path, log=print) -> dict:
    """Relaxation length from all maneuver frames and from each group alone (which maneuvers excite it)."""
    data_dir = Path(data_dir)
    d = dict(np.load(data_dir / "synth.npz"))
    truth = load_params(data_dir / "truth.json")
    chassis = truth["chassis"]
    res = {"truth_relax_m": {k: truth[f"tyre_{k}"].get("relax_m") for k in ("front", "rear")}, "groups": {}}
    sel = {"all": np.ones(len(d["t"]), bool)}
    for g in ("steady", "transient", "combined", "longitudinal"):
        sel[g] = np.isin(d["man_kind"], sc.GROUPS[g])
    for kind in ("steer_chirp", "steer_prbs", "step_steer", "sine_dwell"):
        sel[kind] = d["man_kind"] == kind
    for name, m in sel.items():
        # subsample long selections (every other run segment is enough for a grid search)
        res["groups"][name] = relax_direct(d, chassis, m & d["armed"].astype(bool))
        log(f"relax direct [{name}]: {res['groups'][name]}")
    (data_dir / "direct.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


# ============================================================================ answer-key grading
def grade(model_paths: list[str], car_dir: str, out: str = "") -> dict:
    """Relative errors of fitted models against the car's plain data files (acdata.py). Values are kept out of the
    printed table; the JSON (with the key's values) must stay under bridge/recordings/ (git-ignored)."""
    import acdata
    key = acdata.answer_key(car_dir)
    res = {"models": {Path(m).stem: acdata.compare(load_params(m), key) for m in model_paths},
           "missing": key.get("missing", [])}
    names = list(res["models"])
    print("| quantity | " + " | ".join(names) + " |")
    print("|---|" + "---:|" * len(names))
    for r in res["models"][names[0]]:
        vals = [next((x["rel_err_pct"] for x in res["models"][n] if x["quantity"] == r["quantity"]), None)
                for n in names]
        print(f"| {r['quantity']} | " + " | ".join("-" if v is None else f"{v:+.1f} %" for v in vals) + " |")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


# ============================================================================ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--truth", default="", help="base model JSON (default: dynenv.default_params)")
    g.add_argument("--out", required=True)
    g.add_argument("--plan", choices=["campaign", "maneuvers"], default="campaign")
    g.add_argument("--track", default="acl_proving_ground-all")
    g.add_argument("--area-box", default="", help="x_min,x_max,y_min,y_max (default: the track's area)")
    g.add_argument("--noise", type=float, default=0.0)
    g.add_argument("--probe", default="", help="fixed probe values (default: probe in DynEnv)")
    g.add_argument("--only", default="")
    g.add_argument("--no-v2", action="store_true", help="truth without the format /2 terms")
    f = sub.add_parser("fit")
    f.add_argument("--data", required=True)
    f.add_argument("--ablate", default="", help="comma-separated groups to leave out one at a time")
    f.add_argument("--workers", type=int, default=2)
    f.add_argument("--only-variants", default="", help="comma-separated variants to (re)fit, e.g. all,no_steady")
    r = sub.add_parser("report")
    r.add_argument("--data", action="append", required=True)
    di = sub.add_parser("direct", help="data-level estimates (relaxation length per maneuver group)")
    di.add_argument("--data", required=True)
    gr = sub.add_parser("grade")
    gr.add_argument("--model", action="append", required=True)
    gr.add_argument("--car-dir", required=True)
    gr.add_argument("-o", "--output", default="")
    a = ap.parse_args(argv)
    from lowprio import below_normal
    below_normal()
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    if a.cmd == "gen":
        base = load_params(a.truth) if a.truth else default_params()
        truth = base if a.no_v2 else make_truth(base)
        if a.area_box:
            x0, x1, y0, y1 = (float(v) for v in a.area_box.split(","))
            area = mv.Area(x0, x1, y0, y1)
        else:
            area = cp.resolve_area(a.track)
        probe = cp.parse_probe(a.probe) if a.probe else None
        only = tuple(k for k in a.only.split(",") if k)
        generate(truth, Path(a.out), area, cp.default_keepout(a.track), a.plan, a.noise, probe, only, log)
        return 0
    if a.cmd == "fit":
        ablate = [x for x in a.ablate.split(",") if x]
        if a.only_variants:
            keep = set(a.only_variants.split(","))
            ablate = [g_ for g_ in ablate if f"no_{g_}" in keep]
        with_all = not a.only_variants or "all" in a.only_variants.split(",")
        res = fit_variants(Path(a.data), ablate, log, workers=a.workers, with_all=with_all)
        log(json.dumps(res))
        return 0 if all(v["rc"] == 0 for v in res.values()) else 1
    if a.cmd == "report":
        report([Path(d) for d in a.data], log)
        return 0
    if a.cmd == "direct":
        direct_estimates(Path(a.data), log)
        return 0
    if a.cmd == "grade":
        grade(a.model, a.car_dir, a.output)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
