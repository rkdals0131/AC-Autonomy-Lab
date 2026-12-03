"""Unknown-grip start (A4, docs/10 section 13): the MPC's grip posterior, traction control, the run-to-run
learning launch and the study report. Synthetic models and data only (dynenv defaults, no fitted files)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from courses import make_course  # noqa: E402
from driver import Command, Obs, default_params  # noqa: E402
from dynenv import DynEnv, default_params as dyn_defaults  # noqa: E402
from mpc.model_st import initial_st  # noqa: E402
from mpc.ocp import MpcConfig  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mpc import FakeSolver  # noqa: E402


def _driver(**params):
    from mpc.driver import MpcDriver
    dyn = dyn_defaults()
    env = DynEnv(dyn)
    course = make_course("oval", env.vehicle, driver="trim")
    p = {**default_params(), "mpc_v_on": -1.0, **params}
    path = course.path(p)
    cfg = MpcConfig()
    drv = MpcDriver(path, env.vehicle, p, course=course, st=initial_st(dyn), dyn=dyn, cfg=cfg,
                    solver=FakeSolver(cfg, 10 ** 6))
    return env, course, path, drv


class TestGripPosterior(unittest.TestCase):
    def test_measure_and_lower_bound(self):
        from mpc.driver import grip_at_least, grip_measure
        mu, var = grip_measure(1.0, 0.04, 1.2, 0.04)          # equal weights: halfway, variance halved
        self.assertAlmostEqual(mu, 1.1)
        self.assertAlmostEqual(var, 0.02)
        # a bound far below the mean says nothing; one at the mean moves it up by sd x phi(0) / (1 - Phi(0))
        self.assertEqual(grip_at_least(1.0, 0.04, 0.3), (1.0, 0.04))
        mu, var = grip_at_least(1.0, 0.04, 1.0)
        self.assertAlmostEqual(mu, 1.0 + 0.2 * math.sqrt(2 / math.pi), places=6)
        self.assertAlmostEqual(var, 0.04 * (1 - 2 / math.pi), places=6)
        # Monte Carlo check of the truncated moments
        x = np.random.default_rng(0).normal(1.0, 0.2, 400000)
        x = x[x >= 1.15]
        mu, var = grip_at_least(1.0, 0.04, 1.15)
        self.assertAlmostEqual(mu, float(x.mean()), places=2)
        self.assertAlmostEqual(var, float(x.var()), places=3)
        # far above the mean: the posterior sits just above the bound (no underflow)
        mu, var = grip_at_least(1.0, 0.0004, 1.3)
        self.assertGreater(mu, 1.3)
        self.assertLess(mu, 1.32)

    def test_conservative_start_probe_and_carry(self):
        env, course, path, drv = _driver(mpc_grip_bayes=1.0, mpc_grip0=1.0, mpc_grip_sigma0=0.2, mpc_grip_k=1.5)
        drv.reset()
        self.assertAlmostEqual(drv.grip, 0.7)                 # mean - 1.5 sd
        self.assertAlmostEqual(drv._mu_cmd(0.0), 0.7)
        drv.post[2] = 0.9                                     # reached 0.9 without saturating: never plan below
        self.assertAlmostEqual(drv._mu_cmd(0.0), 0.9)
        drv.params.update(mpc_grip_probe=1.0, mpc_grip_probe_s=8.0)
        self.assertAlmostEqual(drv._mu_cmd(4.0), 0.9 + 0.5 * (1.2 - 0.9))   # half way to mean + sd
        self.assertAlmostEqual(drv._mu_cmd(20.0), 1.2)
        drv.post[1] = 0.03 ** 2                               # sure: no probing, mean - k sd
        self.assertAlmostEqual(drv._mu_cmd(4.0), 1.0 - 1.5 * 0.03)
        drv.post = [1.3, 0.02 ** 2, 1.2]                      # learned in an earlier run: carried by reset
        drv.reset()
        self.assertEqual(drv.post[0], 1.3)
        self.assertAlmostEqual(drv.grip, 1.3 - 1.5 * 0.02)
        drv.params["mpc_grip_carry"] = 0.0
        drv.reset()
        np.testing.assert_allclose(drv.post, [1.0, 0.04, 0.0])

    def test_runs_with_posterior(self):
        env, course, path, drv = _driver(mpc_grip_bayes=1.0)
        o = env.reset(*course.start_pose(path))
        drv.reset()
        for _ in range(60):
            o = env.step(drv.act(o))
        s = drv.summary()
        for k in ("mu_hat", "mu_sd", "mu_low", "grip_end", "t_sure"):
            self.assertIn(k, s)
        self.assertLessEqual(s["mu_sd"], 0.21)                 # only the slow random walk (mpc_grip_q) adds to it


class TestTractionControl(unittest.TestCase):
    def test_cut_on_wheel_spin(self):
        env, course, path, drv = _driver(mpc_tc_slip=0.3, mpc_tc_gain=5.0)
        drv.reset()
        cmd = Command(steer=0.0, throttle=1.0)
        log = {}
        spin = Obs(t=0.0, x=0.0, y=0.0, yaw=0.0, vx=1.0, slip_ratio=(0.4, 0.4, 0.0, 0.0))
        out = drv._tc(cmd, spin, log)
        self.assertAlmostEqual(out.throttle, 0.5)              # 5 x (0.4 - 0.3) cut
        self.assertAlmostEqual(log["tc"], 0.5)
        grip = Obs(t=0.02, x=0.0, y=0.0, yaw=0.0, vx=1.0, slip_ratio=(0.1, 0.1, 0.1, 0.1))
        out = drv._tc(cmd, grip, {})
        self.assertAlmostEqual(out.throttle, 1.0 - 0.35)       # given back gradually
        for _ in range(40):
            out = drv._tc(cmd, grip, {})
        self.assertGreater(out.throttle, 0.99)


class TestLaunchLearning(unittest.TestCase):
    def test_peak_slip(self):
        from launchlearn import peak_slip
        s = np.linspace(0.0, 0.4, 400)
        a = 10.0 * np.sin(np.pi * s / 0.3) * (s <= 0.15) + 10.0 * (s > 0.15) * (1 - 2 * (s - 0.15))
        s_pk, at_top, a_pk = peak_slip(s, a)
        self.assertAlmostEqual(s_pk, 0.15, delta=0.03)
        self.assertFalse(at_top)
        self.assertAlmostEqual(a_pk, 10.0, delta=0.5)
        s_pk, at_top, _ = peak_slip(s[s < 0.1], a[s < 0.1])     # still rising where the run stopped
        self.assertTrue(at_top)

    def test_search_schedule(self):
        from launchlearn import propose
        f = lambda s: (math.log(s) - math.log(0.12)) ** 2 + 4.0  # noqa: E731 - run time, best at 0.12
        tried = [(0.3, f(0.3))]
        for _ in range(3):
            tried.append((propose(tried, 2.0, 0.02, 0.6), 0.0))
            tried[-1] = (tried[-1][0], f(tried[-1][0]))
        self.assertAlmostEqual(tried[1][0], 0.15)               # down first
        self.assertAlmostEqual(tried[2][0], 0.075)              # further down from the better one
        self.assertAlmostEqual(tried[3][0], 0.12, places=6)     # parabola vertex (exact for a log-quadratic)

    def test_learn_from_run(self):
        from accel import AccelCourse
        from driver import VehicleInfo
        from launchlearn import LearningLaunch
        veh = VehicleInfo()
        course = AccelCourse.standard(veh)
        p = {**default_params(), "launch_thr": 0.6, "launch_ramp_s": 0.1, "tc_slip": 0.2, "tc_gain": 5.0}
        drv = LearningLaunch(course.path(p), veh, p)
        drv.reset()
        t = np.arange(0.0, 3.0, 0.01)
        slip = 0.4 * t / 3.0
        ax = 9.0 - 60.0 * (slip - 0.15) ** 2
        v = np.concatenate([[0.0], np.cumsum(ax[:-1] * 0.01)])
        drv.log = [(ti, vi, si, 0.0, ti) for ti, vi, si in zip(t, v, slip)]
        drv.t_finish = 4.5
        drv.reset()
        rec = drv.history[-1]
        self.assertEqual((rec["tc_slip_was"], rec["run_s"]), (0.2, 4.5))
        self.assertAlmostEqual(drv.params["tc_slip"], 0.1)
        self.assertAlmostEqual(rec["slip_peak"], 0.15, delta=0.03)
        self.assertAlmostEqual(rec["grip_x"], 9.0 / 9.81, delta=0.05)
        self.assertIsNone(drv.t_finish)

class TestGripStudyReport(unittest.TestCase):
    def test_report(self):
        from mpc import gripstudy as GS
        rows = []
        for g, oracle, fixed, bayes in ((0.8, 20.0, None, (20.6, 20.1, 20.1, 20.0)),
                                        (1.2, 18.0, 18.9, (18.5, 18.1, 18.0, 18.0))):
            rows.append({"name": "oracle", "plant": "v3", "g": g, "layout": "L", "attempt": 0, "status": "ok",
                         "cost": oracle, "cones": 0})
            rows.append({"name": "fixed", "plant": "v3", "g": g, "layout": "L", "attempt": 0,
                         "status": "ok" if fixed else "dnf", "cost": fixed or 1000.0, "cones": 1})
            for k, c in enumerate(bayes):
                rows.append({"name": "bayes", "plant": "v3", "g": g, "layout": "L", "attempt": k, "status": "ok",
                             "cost": c, "cones": 0, "mu_hat": g, "t_sure": 5.0 if k == 0 else 0.0})
        txt = GS.report(rows, {"v3": 1.0})
        self.assertIn("| bayes | optimistic | 1 | +0.0 / +0.0 % | +3.0 / +3.0 % | 0.00 | 0/4 | 1/1 (2.0)", txt)
        self.assertIn("| fixed | optimistic | 1 | - | - | 1.00 | 4/4 |", txt)
        self.assertIn("| bayes | pessimistic | 1 | +0.0 / +0.0 % | +2.8 / +2.8 % |", txt)
        self.assertIn("| v3 x0.80 | +25 % |", txt)


if __name__ == "__main__":
    unittest.main()
