"""Unknown-grip start (A4, docs/10 section 13): the MPC's grip posterior, traction control, the run-to-run
learning launch and the study report. Synthetic models and data only (dynenv defaults, no fitted files)."""
from __future__ import annotations

import math
import os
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


class TestGripStore(unittest.TestCase):
    """mpc_grip_store: the posterior kept between driver objects (drive.py builds one per episode) and days."""

    def test_save_load_forget(self):
        import tempfile

        from mpc.driver import load_grip, save_grip
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "sub" / "grip.json")
            self.assertIsNone(load_grip(f, ("car", "acl", "s1"), 0.0, 0.01, 0.1, 0.04))     # no store yet
            save_grip(f, ("car", "acl", "s1"), 1.06, 0.021 ** 2, 1000.0)
            save_grip(f, ("car", "acl", "s1"), 1.07, 0.02 ** 2, 2000.0)                  # same key: replaced
            mu, var, info = load_grip(f, ("car", "acl", "s1"), 2000.0, 0.01, 0.1, 0.04)
            self.assertEqual((mu, info["runs"], info["other_session"]), (1.07, 2, False))
            self.assertAlmostEqual(var, 0.02 ** 2)
            # forgetting with time: + sd_h^2 per hour
            mu, var, info = load_grip(f, ("car", "acl", "s1"), 2000.0 + 24 * 3600.0, 0.01, 0.1, 0.04)
            self.assertAlmostEqual(var, 0.02 ** 2 + 0.01 ** 2 * 24)
            self.assertAlmostEqual(info["hours"], 24.0)
            # another session of the same car and track: the newest entry, plus the session sd
            save_grip(f, ("car", "acl", "s0"), 0.9, 0.02 ** 2, 1500.0)
            mu, var, info = load_grip(f, ("car", "acl", "s2"), 2000.0, 0.01, 0.1, 0.04)
            self.assertEqual((mu, info["other_session"], info["session"]), (1.07, True, "s1"))
            self.assertAlmostEqual(var, 0.02 ** 2 + 0.1 ** 2)
            # never above the prior's variance; other cars and tracks are never used
            _, var, _ = load_grip(f, ("car", "acl", "s2"), 2000.0 + 1e7, 0.01, 0.1, 0.04)
            self.assertEqual(var, 0.04)
            self.assertIsNone(load_grip(f, ("car", "fsk", "s1"), 2000.0, 0.01, 0.1, 0.04))
            self.assertIsNone(load_grip(f, ("other", "acl", "s1"), 2000.0, 0.01, 0.1, 0.04))
            from mpc import driver as D
            self.assertEqual(D.grip_store_path({"mpc_grip_store": 0.0}), "")
            self.assertEqual(D.grip_store_path({"mpc_grip_store": f}), f)           # a path given as a string
            old = os.environ.get("LAPLAB_GRIP_STORE")
            os.environ["LAPLAB_GRIP_STORE"] = f                                      # bench params are numbers
            try:
                self.assertEqual(D.grip_store_path({"mpc_grip_store": 1.0}), f)
            finally:
                os.environ.pop("LAPLAB_GRIP_STORE") if old is None else os.environ.update(LAPLAB_GRIP_STORE=old)
            Path(f).write_text("{broken", encoding="utf-8")
            self.assertIsNone(load_grip(f, ("car", "acl", "s1"), 0.0, 0.01, 0.1, 0.04))   # unreadable = no store

    def test_driver_saves_at_finish_and_next_driver_loads(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "grip.json")
            kw = dict(mpc_grip_bayes=1.0, mpc_grip_store=f, mpc_grip_session="s1", mpc_grip_car="car")
            _, _, _, drv = _driver(**kw)
            drv.stop_mode = True                     # never reached the MPC: nothing learned, nothing written
            self.assertFalse(Path(f).exists())
            drv.reset()
            drv.t_mpc0 = 0.0
            drv.post = [1.06, 0.021 ** 2, 1.04]
            drv.stop_mode = True                     # past the finish
            drv.post = [0.5, 0.04, 0.0]
            drv.summary()                            # once per run: the finish value stays
            _, _, _, nxt = _driver(**kw)
            self.assertAlmostEqual(nxt.post[0], 1.06)
            self.assertAlmostEqual(math.sqrt(nxt.post[1]), 0.021, places=3)
            self.assertEqual(nxt.post[2], 0.0)        # the unsaturated bound is not carried
            self.assertAlmostEqual(nxt.grip, 1.06 - 1.5 * math.sqrt(nxt.post[1]), places=4)
            self.assertEqual(nxt.grip_loaded["session"], "s1")
            _, _, _, new = _driver(**{**kw, "mpc_grip_session": "s2"})   # a new day: less trusted
            self.assertAlmostEqual(new.post[1], 0.021 ** 2 + 0.1 ** 2, places=5)

    def test_key_has_event_kind_with_legacy_fallback(self):
        """13.11: the key carries the event kind (skidpad and circuit on one map); a store written before (car |
        track | session) is still read when there is no entry with the kind."""
        import json
        import tempfile

        from mpc.driver import course_kind, load_grip, save_grip
        _, course, _, drv = _driver()
        self.assertEqual(course_kind(course), "circuit")
        self.assertEqual(course_kind(None), "")
        car, track, ses = drv._grip_key_parts()
        self.assertTrue(track.endswith(":circuit"))
        self.assertEqual(drv._grip_key_parts(kind=False)[1] + ":circuit", track)
        with tempfile.TemporaryDirectory() as d:
            f = str(Path(d) / "grip.json")
            save_grip(f, ("car", "acl", "s1"), 1.07, 0.02 ** 2, 1000.0)                    # the old key
            self.assertIsNone(load_grip(f, ("car", "acl:circuit", "s1"), 1000.0, 0.01, 0.1, 0.04))
            mu, _, info = load_grip(f, ("car", "acl:circuit", "s1"), 1000.0, 0.01, 0.1, 0.04,
                                    legacy=("car", "acl", "s1"))
            self.assertEqual((mu, info["legacy_key"]), (1.07, True))
            save_grip(f, ("car", "acl:skidpad", "s1"), 1.10, 0.02 ** 2, 1100.0)
            save_grip(f, ("car", "acl:circuit", "s1"), 0.95, 0.02 ** 2, 1200.0)
            mu, _, info = load_grip(f, ("car", "acl:circuit", "s1"), 1200.0, 0.01, 0.1, 0.04,
                                    legacy=("car", "acl", "s1"))
            self.assertEqual((mu, info.get("legacy_key", False)), (0.95, False))
            mu, _, info = load_grip(f, ("car", "acl:skidpad", "s2"), 1200.0, 0.01, 0.1, 0.04,
                                    legacy=("car", "acl", "s2"))
            self.assertEqual((mu, info["other_session"]), (1.10, True))           # never the circuit's
            self.assertEqual(len(json.loads(Path(f).read_text())), 3)


class TestGripMeasurement(unittest.TestCase):
    def test_measured_lateral_acceleration(self):
        """13.11: mpc_grip_ay measures vx r + dvy/dt of the state (low-passed, the model's the same), so the
        measurement does not follow the grip the MPC plans with (the observer's lag made it ratchet down)."""
        from mpc.ocp import IX, NX
        _, _, _, drv = _driver(mpc_grip_ay=1.0, mpc_grip_ay_tau=0.1)
        drv.reset()
        x0 = np.zeros(NX)
        x0[IX["vx"]], x0[IX["r"]] = 15.0, 0.8
        a, m = drv._ay_measured(x0, 0.0, 10.0)
        self.assertIsNone(a)                                  # the first frame: no difference yet
        self.assertEqual(m, 10.0)
        for k in range(1, 120):                               # vy grows 0.6 m/s^2: a_y = 12 + 0.6
            x0[IX["vy"]] = 0.6 * k / 60.0
            a, m = drv._ay_measured(x0, k / 60.0, 11.0)
        self.assertAlmostEqual(a, 12.6, places=6)
        self.assertAlmostEqual(m, 11.0, places=3)
        self.assertEqual(drv._ay_measured(x0, (k) / 60.0, 11.0)[0], None)   # the same frame again: nothing new
        a, _ = drv._ay_measured(x0, 5.0, 11.0)               # a gap (> 0.1 s): starts again
        self.assertIsNone(a)
        drv.reset()
        self.assertIsNone(drv.ay_f)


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
