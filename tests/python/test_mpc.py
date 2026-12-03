"""apps/laplab/mpc: single-track distillation, pedal map, driver fallback (no acados needed) and the acados OCP on a
synthetic oval (skipped without acados). Synthetic data only (dynenv.default_params, oval / skidpad_std)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from courses import make_course  # noqa: E402
from driver import Command, default_params  # noqa: E402
from dynenv import DynEnv, default_params as dyn_defaults  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402
from mpc import model_st  # noqa: E402
from mpc.model_st import NP, Pedals, StParams, fit_st, initial_st, st_rhs, steady_ay_max  # noqa: E402
from mpc.ocp import NU, NX, MpcConfig, acados_available  # noqa: E402


class TestModelSt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dyn = dyn_defaults()
        cls.st = fit_st(cls.dyn, seconds=5.0)

    def test_fit_quality(self):
        f = self.st.fit
        self.assertGreater(f["axle_f"]["r2"], 0.98)
        self.assertGreater(f["axle_r"]["r2"], 0.98)
        self.assertLess(f["transient_1s"]["r_dps"]["median"], 3.0)
        for row in f["steady_limit"]:
            if row["ay_max_dt"]:
                self.assertLess(abs(row["ay_max_st"] - row["ay_max_dt"]) / row["ay_max_dt"], 0.15)

    def test_json_round_trip_and_vector(self):
        st2 = StParams.from_json(self.st.to_json())
        np.testing.assert_allclose(st2.vector(), self.st.vector())
        self.assertEqual(len(self.st.vector()), len(model_st.ST_NAMES))

    def test_rhs_straight_and_symmetry(self):
        P = self.st.as_dict()
        x = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0])
        xd = st_rhs(x, [0.0, 0.0], P, 0.0, NP)
        self.assertAlmostEqual(float(xd[0]), 10.0, places=6)
        self.assertLess(float(xd[3]), 0.0)          # drag decelerates with Fx = 0
        self.assertAlmostEqual(float(xd[5]), 0.0, places=9)
        xl, xr = x.copy(), x.copy()
        xl[6], xr[6] = 0.05, -0.05
        yl, yr = st_rhs(xl, [0, 0], P, 0.0, NP), st_rhs(xr, [0, 0], P, 0.0, NP)
        self.assertGreater(float(yl[5]), 0.0)        # steer left -> yaw left
        self.assertAlmostEqual(float(yl[5]), -float(yr[5]), places=9)

    def test_steering_inverse(self):
        for d in (-0.3, -0.05, 0.0, 0.12, 0.3):
            u = self.st.steer_cmd(d)
            if abs(u) < 1.0:
                self.assertAlmostEqual(self.st.steer_delta(u), d, places=6)

    def test_steady_limit(self):
        ay = steady_ay_max(self.st, 10.0, math.radians(20.0), math.radians(20.0))
        self.assertGreater(ay, 5.0)
        self.assertLess(ay, 25.0)
        self.assertLess(steady_ay_max(self.st, 10.0, math.radians(2.0), math.radians(2.0)), ay)


class TestPedals(unittest.TestCase):
    def test_round_trip(self):
        ped = Pedals(dyn_defaults())
        for v in (5.0, 15.0):
            for thr in (0.2, 0.6, 1.0):
                f = ped.force(thr, 0.0, v)
                t2, b2 = ped.invert(f, v)
                self.assertAlmostEqual(t2, thr, places=2)
                self.assertEqual(b2, 0.0)
            f = ped.force(0.0, 0.5, v)
            t2, b2 = ped.invert(f, v)
            self.assertEqual(t2, 0.0)
            self.assertAlmostEqual(b2, 0.5, places=6)


class FakeSolver:
    """Stands in for MpcSolver: succeeds `ok_calls` times (a plan that holds the state), then fails."""

    def __init__(self, cfg: MpcConfig, ok_calls: int):
        self.cfg, self.N, self.ok_calls, self.calls = cfg, cfg.N, ok_calls, 0
        self.x = np.zeros((self.N + 1, NX))
        self.u = np.zeros((self.N, NU))
        self.stats = {}
        self.dist = np.zeros(3)

    def set_model(self, st, lim, cfg=None):
        pass

    def solve(self, x0, stage, x_init=None, u_init=None, iters=1):
        self.calls += 1
        ok = self.calls <= self.ok_calls
        self.x = np.tile(x0, (self.N + 1, 1))
        self.x[:, 0] = x0[3] * self.cfg.node_times()
        self.stats = {"status": 0 if ok else 4, "time_s": 1e-4, "slack_max": 0.0}
        return self.stats["status"]

    def slacks(self):
        n = 8 * (self.N - 1) + 6
        return np.zeros(n), np.zeros(n)


class TestDriverFallback(unittest.TestCase):
    def _driver(self, ok_calls: int):
        from mpc.driver import MpcDriver
        dyn = dyn_defaults()
        env = DynEnv(dyn)
        course = make_course("oval", env.vehicle, driver="trim")
        p = {**default_params(), "mpc_v_on": -1.0}   # no launch phase: the MPC from the first frame
        path = course.path(p)
        st = initial_st(dyn)
        cfg = MpcConfig()
        drv = MpcDriver(path, env.vehicle, p, course=course, st=st, dyn=dyn, cfg=cfg,
                        solver=FakeSolver(cfg, ok_calls))
        return env, course, path, drv

    def test_tail_then_trim(self):
        env, course, path, drv = self._driver(ok_calls=5)
        o = env.reset(*course.start_pose(path))
        drv.reset()
        modes = []
        for _ in range(15):
            cmd = drv.act(o)
            self.assertIsInstance(cmd, Command)
            modes.append(drv.log["mode"])
            o = env.step(cmd)
        self.assertEqual(modes[:5], ["mpc"] * 5)
        self.assertEqual(modes[5:8], ["tail"] * 3)
        self.assertTrue(all(m == "trim" for m in modes[8:]))
        self.assertTrue(all(f["fallback"] for f in drv.frames[5:]))
        s = drv.summary()
        self.assertEqual(s["fallback_frames"], 10)
        self.assertEqual(s["status_bad"], 10)

    def test_trim_from_start_without_plan(self):
        env, course, path, drv = self._driver(ok_calls=0)
        o = env.reset(*course.start_pose(path))
        drv.reset()
        cmd = drv.act(o)
        self.assertEqual(drv.log["mode"], "trim")
        self.assertGreater(cmd.throttle + cmd.brake, -1.0)


@unittest.skipUnless(acados_available(), "acados / acados_template not available")
class TestOcpOval(unittest.TestCase):
    def test_build_and_drive_oval(self):
        from mpc.driver import MpcDriver, shared_solver
        from mpc.ocp import ensure_built
        cfg = MpcConfig()
        info = ensure_built(cfg)
        self.assertEqual(info["N"], cfg.N)
        dyn = dyn_defaults()
        env = DynEnv(dyn)
        course = make_course("oval", env.vehicle, driver="trim")
        p = default_params()
        path = course.path(p)
        st = fit_st(dyn, seconds=4.0, validate=False)
        drv = MpcDriver(path, env.vehicle, p, course=course, st=st, dyn=dyn, cfg=cfg, solver=shared_solver(cfg))
        res = run_episode(env, drv, course.make_timer(path), course.start_pose(path), EpisodeConfig(traj_hz=0.0))
        self.assertEqual(res["status"], "ok", res.get("reason"))
        s = drv.summary()
        self.assertGreater(s["frames"], 200)
        self.assertLess(s["fallback_share"], 0.05)
        self.assertEqual(s["status_bad"], 0)
        self.assertLess(s["solve_ms_p50"], 20.0)


if __name__ == "__main__":
    unittest.main()
