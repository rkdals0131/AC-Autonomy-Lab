"""apps/laplab/mpc: single-track distillation, pedal map, driver fallback (no acados needed) and the acados OCP on a
synthetic oval (skipped without acados). Synthetic data only (dynenv.default_params, oval / skidpad_std)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from courses import make_course  # noqa: E402
from driver import Command, default_params  # noqa: E402
from dynenv import DynEnv, default_params as dyn_defaults  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402
from mpc import model_st  # noqa: E402
from mpc.model_st import NP, Pedals, StParams, fit_st, initial_st, st_rhs, steady_ay_max  # noqa: E402
from mpc.ocp import NU, NX, MpcConfig, acados_available  # noqa: E402


@pytest.mark.slow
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

    def test_speed_grip(self):
        """kvy is taken from the model's mu_y_v2 only with speed_grip; it raises the high-speed limit and the
        lateral force in st_terms, and kvy = 0 leaves both as they are."""
        dyn = dyn_defaults()
        for t in ("tyre_front", "tyre_rear"):
            dyn[t]["mu_y_v2"] = 2e-4
        off, on = initial_st(dyn), initial_st(dyn, speed_grip=True)
        self.assertEqual((off.kvy_f, off.kvy_r), (0.0, 0.0))
        self.assertAlmostEqual(on.kvy_f, 2e-4)
        a = math.radians(8.0)
        self.assertGreater(steady_ay_max(on, 20.0, a, a), steady_ay_max(off, 20.0, a, a) + 0.3)
        x = np.array([0.0, 0.0, 0.0, 20.0, 0.5, 0.3, 0.05, 0.0])
        f_off = st_rhs(x, [0.0, 0.0], off.as_dict(), 0.0, NP)
        f_on = st_rhs(x, [0.0, 0.0], on.as_dict(), 0.0, NP)
        self.assertGreater(abs(f_on[4] - f_off[4]), 1e-3)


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
        self.grip = 1.0
        self.dead = False

    def set_model(self, st, lim, cfg=None):
        pass

    def set_input_bounds(self, ddelta_max, dfx_max):
        self.bounds = (ddelta_max, dfx_max)

    def solve(self, x0, stage, x_init=None, u_init=None, iters=1, deadline_s=None):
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


class TestDriverTiming(unittest.TestCase):
    """Frame-rate independence (the game's frame rate is not locked) and the shadow commit."""

    def _driver(self):
        from mpc.driver import MpcDriver
        dyn = dyn_defaults()
        env = DynEnv(dyn)
        course = make_course("oval", env.vehicle, driver="trim")
        p = {**default_params(), "mpc_v_on": -1.0}
        path = course.path(p)
        cfg = MpcConfig()
        drv = MpcDriver(path, env.vehicle, p, course=course, st=initial_st(dyn), dyn=dyn, cfg=cfg,
                        solver=FakeSolver(cfg, ok_calls=10 ** 6))
        return env, course, path, drv

    def test_observer_frame_rate_independent(self):
        _, _, _, drv = self._driver()
        out = {}
        for hz in (60.0, 160.0):
            drv.reset()
            drv.mode, drv.first, drv.dt_step = "mpc", False, 1.0 / hz
            x = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0])
            drv.X = np.tile(x, (len(drv.t_nodes), 1))       # the plan holds vx = 10 m/s
            for _ in range(int(round(0.5 * hz))):
                x0 = x.copy()
                # the car has 1 m/s^2 the model does not; the plan already carries the current estimate
                x0[3] += (1.0 - drv.dist[0]) / hz
                drv._observe(x0)
            out[hz] = drv.dist[0]
        expect = 1.0 - math.exp(-0.5 * float(drv.params["mpc_dist_k"]) / drv.DIST_TAU_S[0])
        self.assertAlmostEqual(out[60.0], expect, delta=0.01)
        self.assertAlmostEqual(out[160.0], expect, delta=0.01)

    def test_set_path_mid_episode(self):
        """perception.OnlineRefit swaps the path after a map refit: references and the trim shadow follow it."""
        env, course, path, drv = self._driver()
        o = env.reset(*course.start_pose(path))
        drv.reset()
        for _ in range(30):
            o = env.step(drv.act(o))
        new = course.path({**drv.params, "line_margin": float(drv.params.get("line_margin", 0.3)) + 0.05})
        hint0 = drv.hint
        drv.set_path(new)
        self.assertIs(drv.path, new)
        self.assertIs(drv.trim.track, new)
        self.assertLess(abs(float(new.s[drv.hint]) - float(path.s[hint0])), 2.0)
        for _ in range(30):
            cmd = drv.act(o)
            self.assertTrue(all(math.isfinite(v) for v in (cmd.steer, cmd.throttle, cmd.brake)))
            o = env.step(cmd)

    def test_fallback_steering_slew(self):
        """The handover to trim moves the wheel angle at most ddelta_max x dt per frame."""
        _, _, _, drv = self._driver()
        drv.reset()
        drv.dt_step = 1.0 / 60.0
        drv.last = Command(steer=0.0, throttle=0.0, brake=0.0)
        log = {}
        out = drv._slew(Command(steer=0.8, throttle=0.3, brake=0.0), log)
        step = drv.cfg.ddelta_max / 60.0
        self.assertAlmostEqual(drv.st.steer_delta(out.steer), step, places=6)
        self.assertEqual((out.throttle, log.get("slew")), (0.3, 1))
        small = Command(steer=drv.st.steer_cmd(0.5 * step), throttle=0.0, brake=0.2)
        self.assertIs(drv._slew(small, {}), small)

    @pytest.mark.slow
    def test_set_actuator(self):
        """An actuator profile: rate bounds per solve (slower under load), estimator delay, trim slew."""
        import actuator as A
        env, course, path, drv = self._driver()
        drv.params["mpc_est_act"] = 1.0
        from estimator import EstimatorConfig, StateEstimator
        drv.est = StateEstimator(env.vehicle, drv.dyn, EstimatorConfig(model="st", steer_delay_frames=1,
                                                                       pedal_delay_frames=1))
        prof = {"format": A.PROFILE_FORMAT, "name": "test", "frame_dt": 1.0 / 60.0, "actuator": {
            "steer": {"delay_s": 1.0 / 60.0, "model": "first_order", "tau_s": 0.05, "rate_max": 1.0,
                      "rate_derate": {"k_v": 0.02, "min_frac": 0.3}},
            "throttle": {"rate_up": 5.0, "rate_down": 5.0}, "brake": {"rate_up": 4.0, "rate_down": 4.0}}}
        A.validate_profile(prof)
        drv.set_actuator(prof)
        self.assertEqual(drv.actp["delay_steer"], 1)
        self.assertEqual(drv.est.cfg.steer_delay_frames, 2)
        self.assertLess(drv.actp["ddelta"](20.0, 0.0), drv.actp["ddelta"](5.0, 0.0))
        o = env.reset(*course.start_pose(path))
        drv.reset()
        for _ in range(240):
            cmd = drv.act(o)
            o = env.step(cmd)
        self.assertLessEqual(drv.cfg.ddelta_max, drv.cfg0.ddelta_max)
        self.assertEqual(drv.sol.bounds, (drv.cfg.ddelta_max, drv.cfg.dfx_max))
        self.assertGreater(drv.trim.params["tr_steer_rate"], 0.0)
        # first-order steering lag of the profile -> the OCP's delta_a state; the speed target follows the rate
        self.assertEqual(drv.lag[0], 1.0)
        self.assertAlmostEqual(1.0 / drv.lag[1], 0.05)
        self.assertIsNotNone(drv.steer_rate)

    def test_lag_state_and_speed_caps(self):
        """delta_a follows the command (model and driver estimate); rate cap; reachable speed target."""
        from mpc.refs import rate_cap
        st = initial_st(dyn_defaults())
        P = {**st.as_dict(), "w_lag": 1.0, "k_lag": 20.0}
        x = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.1, 0.0, 0.0])
        T = model_st.st_terms(x, [0.0, 0.0], P, 0.0, NP)
        self.assertAlmostEqual(T["xdot"][8], 2.0)              # k_lag (delta - delta_a)
        self.assertAlmostEqual(T["delta_t"], 0.0)              # the tyre sees the actual angle
        P0 = {**P, "w_lag": 0.0}
        self.assertAlmostEqual(model_st.st_terms(x, [0.0, 0.0], P0, 0.0, NP)["delta_t"], 0.1)
        env, course, path, drv = self._driver()
        drv.params["mpc_steer_tau"] = 0.1
        drv.lag = drv._lag()
        drv.reset()
        o = env.reset(*course.start_pose(path))
        drv.last = Command(steer=0.5, throttle=0.0, brake=0.0)
        drv.delta_a = 0.0
        x0, _ = drv.x0_from(o)
        self.assertGreater(x0[8], 0.0)
        self.assertLess(x0[8], x0[6])
        drv.params["mpc_steer_tau"] = 0.01                      # below TAU_MIN_S: no lag
        self.assertEqual(drv._lag()[0], 0.0)
        # rate cap: a tighter rate limit caps more; none where the path is straight
        prof = np.full(path.n, 30.0)
        c_fast, c_slow = rate_cap(path, 3.0, 0.7, 1.5, 0.0, prof), rate_cap(path, 0.3, 0.7, 1.5, 0.0, prof)
        fin = np.isfinite(c_slow)
        self.assertTrue(fin.any())
        self.assertTrue(np.all(np.where(np.isfinite(c_fast), c_fast, 1e9)[fin] >= c_slow[fin] - 1e-6))
        # reachable speed: non-decreasing from v0, + the margin
        v = drv._v_reach(5.0)
        self.assertAlmostEqual(v[0], 5.0 + drv.params["mpc_vref_reach"])
        self.assertTrue(np.all(np.diff(v) >= 0.0))
        self.assertLess(v[-1], 5.0 + 1.0 + 2.05 * 15.0)

    def test_shadow_takes_executed_command(self):
        env, course, path, drv = self._driver()
        drv.params["mpc_exec_band"] = 0.0                  # exactly the executed command
        o = env.reset(*course.start_pose(path))
        drv.reset()
        drv.act(o)
        executed = Command(steer=0.3, throttle=0.0, brake=0.4)
        self.assertTrue(drv.external_commit)
        drv.commit_executed(executed)
        o = env.step(executed)
        x0, _ = drv.x0_from(o)
        self.assertAlmostEqual(x0[6], drv.st.steer_delta(0.3), places=9)
        self.assertAlmostEqual(x0[7], drv.pedals.force(0.0, 0.4, max(o.vx, 0.0)), places=6)

    def test_exec_band(self):
        """With mpc_exec_band the plan's steering state is the own command within the band of the executed one
        (noise is not integrated); the lag state follows the executed command."""
        env, course, path, drv = self._driver()
        o = env.reset(*course.start_pose(path))
        drv.params["mpc_steer_tau"] = 0.1
        drv.lag = drv._lag()
        drv.reset()
        st = drv.st
        own = Command(steer=0.20, throttle=0.0, brake=0.4)
        for band, exe, want in ((0.0, 0.25, 0.25), (0.05, 0.25, 0.20), (0.05, 0.60, None)):
            drv.params["mpc_exec_band"] = band
            drv.last = drv.own = own
            drv.delta_a = st.steer_delta(0.25)
            drv.commit_executed(Command(steer=exe, throttle=0.0, brake=0.4))
            x0, _ = drv.x0_from(o)
            d_exe = st.steer_delta(exe)
            if want is None:                 # far from the executed: followed to within the band
                self.assertAlmostEqual(x0[6], d_exe - 0.05, places=9)
            else:
                self.assertAlmostEqual(x0[6], st.steer_delta(want), places=9)
            # the wheel angle moves toward the executed command (not the own one)
            d0 = st.steer_delta(0.25)
            self.assertGreaterEqual(x0[8], d0 - 1e-12)
            self.assertLessEqual(x0[8], d_exe + 1e-12)
            if exe > 0.25:
                self.assertGreater(x0[8], d0)
        # without an external commit the own command is the executed one
        drv.params["mpc_exec_band"] = 0.05
        drv.reset()
        drv.act(o)
        self.assertIs(drv.own, drv.last)


class TestSolverGuard(unittest.TestCase):
    """HPIPM can stall on a NaN QP and never return: such a solve must not freeze the driver."""

    def test_deadline_marks_dead(self):
        import time as _t
        from mpc.ocp import STATUS_HUNG, MpcSolver
        sol = MpcSolver.__new__(MpcSolver)            # no acados: only the guard
        sol.dead, sol._job, sol.stats = False, None, {}
        sol._solve = lambda *a: (_t.sleep(0.02), 0)[1]
        self.assertEqual(sol.solve(None, None, deadline_s=1.0), 0)
        sol._solve = lambda *a: (_t.sleep(2.0), 0)[1]
        t0 = _t.perf_counter()
        self.assertEqual(sol.solve(None, None, deadline_s=0.1), STATUS_HUNG)
        self.assertLess(_t.perf_counter() - t0, 1.0)
        self.assertTrue(sol.dead and sol.hung)
        self.assertEqual(sol.solve(None, None, deadline_s=0.1), STATUS_HUNG)
        sol.close()                                    # a dead instance is never freed (no exception)

    def test_driver_trims_after_hang(self):
        from mpc.driver import MpcDriver
        from mpc.ocp import STATUS_HUNG
        dyn = dyn_defaults()
        env = DynEnv(dyn)
        course = make_course("oval", env.vehicle, driver="trim")
        p = {**default_params(), "mpc_v_on": -1.0}
        path = course.path(p)
        cfg = MpcConfig()
        fake = FakeSolver(cfg, ok_calls=10 ** 6)
        drv = MpcDriver(path, env.vehicle, p, course=course, st=initial_st(dyn), dyn=dyn, cfg=cfg, solver=fake)
        o = env.reset(*course.start_pose(path))
        drv.reset()
        o = env.step(drv.act(o))
        fake.dead = True
        for _ in range(3):
            o = env.step(drv.act(o))
            self.assertEqual(drv.log["mode"], "trim")
            self.assertEqual(drv.log["status"], STATUS_HUNG)


    def test_rearm_after_hang(self):
        """A spare swaps in after the hang, solves in shadow for mpc_rearm_s, then drives; at most mpc_rearm_max."""
        import mpc.driver as D
        dyn = dyn_defaults()
        env = DynEnv(dyn)
        course = make_course("oval", env.vehicle, driver="trim")
        p = {**default_params(), "mpc_v_on": -1.0, "mpc_rearm_max": 1.0, "mpc_rearm_s": 0.5}
        path = course.path(p)
        cfg = MpcConfig()
        first, spares, asked = FakeSolver(cfg, ok_calls=10 ** 6), [FakeSolver(cfg, ok_calls=10 ** 6)], []
        saved = D.shared_solver, D.prefetch_spare, D.take_spare
        D.shared_solver = lambda c=None: first
        D.prefetch_spare = lambda c: asked.append(1)
        D.take_spare = lambda c: spares.pop() if spares else None
        try:
            drv = D.MpcDriver(path, env.vehicle, p, course=course, st=initial_st(dyn), dyn=dyn, cfg=cfg)
            self.assertTrue(drv.own_solver and asked)
            o = env.reset(*course.start_pose(path))
            drv.reset()
            o = env.step(drv.act(o))
            first.dead = True
            o = env.step(drv.act(o))
            self.assertEqual(drv.log.get("rearm"), 1)
            self.assertIsNot(drv.sol, first)
            need = int(round(0.5 / drv.st.dt))
            modes = []
            for _ in range(need + 5):
                o = env.step(drv.act(o))
                modes.append(drv.log["mode"])
            self.assertNotIn("mpc", modes[:need - 2])            # shadow (recover) for ~mpc_rearm_s
            self.assertEqual(modes[-1], "mpc")
            s = drv.summary()
            self.assertEqual((s["rearms"], s["rearmed"]), (1, 1))
            drv.sol.dead = True                                  # the re-arms are used up: trim until reset
            for _ in range(3):
                o = env.step(drv.act(o))
                self.assertEqual(drv.log.get("why"), "dead")
        finally:
            D.shared_solver, D.prefetch_spare, D.take_spare = saved


@pytest.mark.slow
@unittest.skipUnless(acados_available(), "acados / acados_template not available")
class TestOcpOval(unittest.TestCase):
    # EXT(Windows): a scheduler or full-GC stall of the shared pytest process can outlast the drive's 0.1 s
    # deadline; with this one only the mpc_hang_at call misses it
    HOOK_DEADLINE_S = 1.0

    def test_build_and_drive_oval(self):
        from mpc.driver import MpcDriver, shared_solver
        from mpc.ocp import ensure_built
        cfg = MpcConfig()
        info = ensure_built(cfg)
        self.assertEqual(info["N"], cfg.N)
        dyn = dyn_defaults()
        env = DynEnv(dyn)
        course = make_course("oval", env.vehicle, driver="trim")
        # simulated solve timing: the fallbacks depend on the plan, not the machine's load; the wall time of every
        # solve is still checked against the watchdog deadline below
        p = {**default_params(), "mpc_sim_timing": 1.0}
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
        from contract import SOLVE_DEADLINE_MAX_S
        self.assertLess(s["solve_ms_max"], SOLVE_DEADLINE_MAX_S * 1e3)     # no real deadline miss (wall time)

    def test_warm_up_neutral(self):
        """The cold-start warm-up (dummy solves, then a solver memory reset) does not change the commands."""
        from mpc.driver import MpcDriver
        from mpc.ocp import MpcSolver
        cfg = MpcConfig()
        dyn = dyn_defaults()
        st = fit_st(dyn, seconds=4.0, validate=False)
        out = []
        for n in (0, 5):
            env = DynEnv(dyn)
            course = make_course("oval", env.vehicle, driver="trim")
            p = {**default_params(), "mpc_warmup": float(n)}
            path = course.path(p)
            sol = MpcSolver(cfg)
            try:
                drv = MpcDriver(path, env.vehicle, p, course=course, st=st, dyn=dyn, cfg=cfg, solver=sol)
                self.assertEqual(drv.warm_ms is not None, n > 0)
                self.assertEqual(bool(getattr(sol, "warm", False)), n > 0)
                self.assertIsNone(drv.warm_up(n))           # once per solver
                o = env.reset(*course.start_pose(path))
                drv.reset()
                cmds = []
                for _ in range(200):
                    c = drv.act(o)
                    cmds.append((c.steer, c.throttle, c.brake))
                    o = env.step(c)
                self.assertGreater(sum(1 for f in drv.frames if f["mode"] == "mpc"), 50)
                out.append(np.array(cmds))
            finally:
                sol.close()
        np.testing.assert_array_equal(out[0], out[1])

    def test_hang_rearm_with_real_spare(self):
        """A real missed deadline (mpc_hang_at) on the own solver; the background spare takes over."""
        from mpc.driver import MpcDriver
        cfg = MpcConfig()
        dyn = dyn_defaults()
        env = DynEnv(dyn)
        course = make_course("oval", env.vehicle, driver="trim")
        p = {**default_params(), "mpc_hang_at": 3.0, "mpc_deadline_s": self.HOOK_DEADLINE_S}
        path = course.path(p)
        st = fit_st(dyn, seconds=4.0, validate=False)
        drv = MpcDriver(path, env.vehicle, p, course=course, st=st, dyn=dyn, cfg=cfg)
        sol0 = drv.sol
        res = run_episode(env, drv, course.make_timer(path), course.start_pose(path), EpisodeConfig(traj_hz=0.0))
        self.assertEqual(res["status"], "ok", res.get("reason"))
        s = drv.summary()
        self.assertEqual((s["hangs"], s["rearms"], s["rearmed"]), (1, 1, 1))
        self.assertTrue(sol0.dead and drv.sol is not sol0 and not drv.sol.dead)
        self.assertLess(s["fallback_share"], 0.15)            # ~0.08 alone; CPU load lengthens the shadow phase

    def test_transient_hang_revives_without_spare(self):
        """A solve that misses its deadline but comes back gives the MPC back after the shadow streak, with no spare
        (mpc_rearm_max 0) and nothing loaded; the trim drives meanwhile."""
        from mpc.driver import MpcDriver
        cfg = MpcConfig()
        dyn = dyn_defaults()
        env = DynEnv(dyn)
        course = make_course("oval", env.vehicle, driver="trim")
        p = {**default_params(), "mpc_hang_at": 3.0, "mpc_hang_s": 0.1, "mpc_rearm_max": 0.0,
             "mpc_deadline_s": self.HOOK_DEADLINE_S}
        path = course.path(p)
        st = fit_st(dyn, seconds=4.0, validate=False)
        drv = MpcDriver(path, env.vehicle, p, course=course, st=st, dyn=dyn, cfg=cfg)
        self.assertTrue(drv.prepare()["warm"])
        sol0 = drv.sol
        res = run_episode(env, drv, course.make_timer(path), course.start_pose(path), EpisodeConfig(traj_hz=0.0))
        self.assertEqual(res["status"], "ok", res.get("reason"))
        s = drv.summary()
        self.assertEqual((s["hangs"], s["revivals"], s["rearms"]), (1, 1, 0))
        self.assertIs(drv.sol, sol0)
        self.assertFalse(sol0.dead)
        modes = [f["mode"] for f in drv.frames]
        i_hang = next(i for i, f in enumerate(drv.frames) if f.get("why") == "hung")
        back = next(i for i in range(i_hang + 1, len(modes)) if modes[i] == "mpc")
        self.assertGreaterEqual(back - i_hang, int(0.5 / drv.st.dt))   # mpc_rearm_s of shadow solves first
        self.assertTrue(all(f["fallback"] for f in drv.frames[i_hang + 1:back]))     # the trim drove meanwhile
        self.assertGreater(sum(m == "mpc" for m in modes[back:]), 0.8 * (len(modes) - back))


if __name__ == "__main__":
    unittest.main()


class TestRandEval(unittest.TestCase):
    """randeval: trackgen layouts written to a folder of their own load through make_course; the report
    counts DNFs and cones per candidate. Synthetic layouts only (tools/trackgen), in a temporary folder."""

    def test_layouts_and_report(self):
        import tempfile

        from mpc import randeval as RE
        with tempfile.TemporaryDirectory() as d:
            old = RE.RAND_DIR
            RE.RAND_DIR = Path(d)
            try:
                tid_e = RE.gen_layout("endu", 7, 0.1, Path(d))
                tid_s = RE.gen_layout("skid", 7, 0.1, Path(d))
                RE._patch()
                env = DynEnv(dyn_defaults())
                ce = make_course(tid_e, env.vehicle, event="circuit", driver="trim")
                cs = make_course(tid_s, env.vehicle, event="skidpad", driver="trim")
                self.assertGreater(ce.path(default_params()).length, 300.0)
                self.assertGreater(len(cs.path(default_params()).s), 10)
            finally:
                RE.RAND_DIR = old
        rows = [{"candidate": "a", "layout": "x", "condition": "nominal", "status": "ok", "time": 30.0, "cones": 0},
                {"candidate": "a", "layout": "x", "condition": "grip", "status": "dnf", "reason": "off", "cones": 2}]
        self.assertIn("1 (50 %)", RE.report(rows))
        c = RE.conditions()                    # bench conditions + the table detector (x2) with localization noise
        self.assertIn("nominal", c)
        self.assertTrue(c["real mid table2"]["perc"].startswith("table:") and c["real mid table2"]["perc"].endswith("*2"))
        self.assertEqual(c["real high table2"]["loc"], "high")
