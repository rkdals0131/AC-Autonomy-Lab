"""Traction control on measured slip (slipmeas.py, docs/10 section 14): the MPC driver's traction control
(mpc_tc_slip) without the game's slip channel, on what a real car measures.

Feature test on synthetic data only (DynEnv default_params, accel_std): standing-start Accel runs of the MPC driver.
The driver sees localization.py's estimate from emulated real-car sensors (cone landmarks, every sensor sigma x 2)
and slip ratios from the emulated wheel speeds, the estimated vx and the calibrated radius. The truth (the plant's
wheel-speed slip) judges every throttle cut: a cut that starts while the true slip is below the target (and was not
above it in the last 0.15 s) is a false intervention, caused by the vx error.
  - full grip: within +1 % of the reference (true state, the plant's own slip channel), no false interventions;
  - low grip: without traction control the wheels spin; on measured slip it holds the slip down, without false
    interventions, while the same runs with the slip taken at face value (no margin) do cut on the vx error.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from concurrent.futures import ProcessPoolExecutor

import bench  # noqa: E402
import perception as P  # noqa: E402
from courses import make_course  # noqa: E402
from driver import default_params  # noqa: E402
from dynenv import DynEnv, default_params as dyn_defaults  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402
from localization import CourseLandmarks, FusionEnv  # noqa: E402
from robust import scale_mu  # noqa: E402
from slipmeas import SlipConfig  # noqa: E402

TARGET = 0.3
LEGIT_S = 0.15      # the traction control gives the throttle back over ~0.1 s after a real slip


class _Plant:
    """DynEnv that keeps the plant's wheel-speed slip ratio (unrelaxed) per frame: the truth."""

    def __init__(self, env):
        self.env, self.vehicle, self.kappa = env, env.vehicle, {}

    @property
    def s(self):
        return self.env.s

    def _keep(self, o):
        self.kappa[round(o.t, 4)] = float(np.max(self.env.s.kappa[0]))
        return o

    def reset(self, x, y, yaw):
        return self._keep(self.env.reset(x, y, yaw))

    def step(self, cmd):
        return self._keep(self.env.step(cmd))

    def release(self):
        pass


class _Rec:
    def __init__(self):
        self.rows = []

    def on_frame(self, t, o, seen, cmd, shadows, log):
        self.rows.append((t, o.vx, seen.vx, float((log or {}).get("tc", 0.0) or 0.0)))


def _launch(grip: float, fusion: str | None = None, seed: int = 0, tc: float = TARGET, margin: bool = True) -> dict:
    model = dyn_defaults()
    plant = _Plant(DynEnv(scale_mu(model, grip, grip) if grip != 1.0 else model))
    p = {**default_params(), "mpc_tc_slip": tc, "mpc_tc_gain": 5.0}
    cand = bench.Candidate(name="mpc", driver="mpc.driver:make", params=p)
    course = make_course("accel_std", plant.vehicle, event="accel", **bench.course_options(cand))
    path = course.path(p)
    drv, _ = bench.driver_stack(cand, path, plant.vehicle, p, course, model)
    env = plant
    if fusion is not None:
        cones, labels = P.gt_cones(course)
        det = P.ConeDetector(P.perc_noise("lidar"), cones, labels, np.random.default_rng(100 + seed))
        env = FusionEnv(plant, fusion, model, seed=seed, detector=det, landmarks=CourseLandmarks.from_course(course))
        assert env.slip == "measured"          # no privileged signals: the slip ratios are measured
        if not margin:
            env.loc.slip.cfg = SlipConfig(k_sigma=0.0, tau_s=0.0)
    rec = _Rec()
    res = run_episode(env, drv, course.make_timer(path), course.start_pose(path), EpisodeConfig(traj_hz=0.0),
                      recorder=rec)
    t, vx, svx, cut = np.array(rec.rows).T
    kap = np.array([plant.kappa[round(x, 4)] for x in t])
    i0 = int(np.argmax(vx > 0.05))
    launch = (t >= t[i0]) & (t <= t[i0] + 2.0)
    last_over, legit = -1e9, np.zeros(len(t), bool)
    for k in range(len(t)):
        if kap[k] >= tc > 0:
            last_over = t[k]
        legit[k] = t[k] - last_over <= LEGIT_S
    on = cut > 1e-3
    onsets = np.nonzero(on & ~np.r_[False, on[:-1]])[0]
    return {"status": res["status"], "cost": res["cost"], "cones": len(res.get("cones_hit", [])),
            "tc_onsets": len(onsets), "false_onsets": int(sum(not legit[k] for k in onsets)),
            "false_cut_frames": int((on & ~legit).sum()), "slip_mean": float(kap[launch].mean()),
            "vx_err_rms": float(np.sqrt(np.mean((svx - vx)[launch] ** 2)))}


def _job(kw: dict) -> dict:
    return _launch(**kw)


LOW = 0.65          # grip scale at which this car's full-throttle launch spins its wheels


class MeasuredSlipTraction(unittest.TestCase):
    @pytest.mark.slow
    def test_launch_on_estimated_vx(self):
        seeds = range(3)
        jobs = {"ref": {"grip": 1.0}, "off_low": {"grip": LOW, "tc": 0.0}}
        for s in seeds:
            jobs[f"meas{s}"] = {"grip": 1.0, "fusion": "cones*2", "seed": s}
            jobs[f"meas_low{s}"] = {"grip": LOW, "fusion": "cones*2", "seed": s}
            jobs[f"naive_low{s}"] = {"grip": LOW, "fusion": "cones*2", "seed": s, "margin": False}
        with ProcessPoolExecutor(max_workers=4) as ex:      # a worker that dies fails the test (result() raises)
            res = dict(zip(jobs, ex.map(_job, jobs.values())))
        for name, r in res.items():
            self.assertEqual((r["status"], r["cones"]), ("ok", 0), (name, r))
        ref, off = res["ref"], res["off_low"]
        for s in seeds:
            r = res[f"meas{s}"]
            self.assertGreater(r["vx_err_rms"], 0.01, r)                 # the vx really is an estimate
            self.assertLessEqual(r["cost"], 1.01 * ref["cost"], (r, ref))
            self.assertEqual(r["false_onsets"], 0, r)
            low = res[f"meas_low{s}"]
            self.assertGreaterEqual(low["tc_onsets"], 1, low)
            self.assertLess(low["slip_mean"], 0.1 * off["slip_mean"], (low, off))
            self.assertEqual(low["false_onsets"], 0, low)
        # the check has teeth: taken at face value, the same estimated vx makes the traction control cut
        self.assertGreaterEqual(sum(res[f"naive_low{s}"]["false_onsets"] for s in seeds), 1,
                                [res[f"naive_low{s}"] for s in seeds])


if __name__ == "__main__":
    unittest.main()
