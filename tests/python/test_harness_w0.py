"""W0 harness: corridors, the circuit trim driver, the frame recorder, shadow drivers, robust/bench candidates and
the game lock. Synthetic only (DynEnv default_params, oval, skidpad_std, accel_std)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import bench  # noqa: E402
import drive  # noqa: E402
import gamelock  # noqa: E402
import robust  # noqa: E402
from courses import CircuitCourse, make_course  # noqa: E402
from driver import Obs, PathDriver, VehicleInfo, default_params  # noqa: E402
from dynenv import DynEnv, default_params as dyn_defaults  # noqa: E402
from envs import Interrupted, KinematicEnv  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402
from estimator import EstimatedDriver, StateEstimator, estimator_config  # noqa: E402
from frames import FrameRecorder, load_episode  # noqa: E402
from track import Track, oval_track  # noqa: E402
from trim import TrimDriver  # noqa: E402


def three_arg_factory(path, vehicle, params):
    return PathDriver(path, vehicle, params)


class _Declares(PathDriver):
    obs_source = "estimator:st"


def model_factory(path, vehicle, params, course=None, model=None):
    d = _Declares(path, vehicle, params)
    d.model = model
    return d


class _Summarized(PathDriver):
    def summary(self):
        return {"frames": 7, "fallback_share": 0.0}


def summary_factory(path, vehicle, params, course=None):
    return _Summarized(path, vehicle, params)


def course_factory(path, vehicle, params, course=None):
    d = PathDriver(path, vehicle, params)
    d.got_course = course
    return d


class CorridorTest(unittest.TestCase):
    def test_oval_circuit(self):
        veh = VehicleInfo()
        c = make_course("oval", veh, event="circuit")
        for line in (0.0, 1.0):
            p = c.path({"line": line})
            cor = c.corridor(p)
            self.assertEqual(len(cor.s), p.n)
            self.assertTrue(cor.closed)
            n = p.line_offsets
            np.testing.assert_allclose(cor.left, 2.5 - n, atol=0.05)
            np.testing.assert_allclose(cor.right, -2.5 - n, atol=0.05)
            self.assertTrue((cor.left > 0).all() and (cor.right < 0).all())
            # wraps around a closed path
            self.assertAlmostEqual(cor.at(1.0)[0], cor.at(1.0 + p.length)[0], places=6)

    def test_slalom_cone_narrows_the_passing_side(self):
        base = oval_track()
        x, y, h = base.pose_at(10.0)                     # bottom straight, a cone in the middle of the lane
        cones = np.vstack([base.cones_xy, [[x, y]]])
        trk = Track(base.xy, base.width_l, base.width_r, cones, "oval+cone", "oval", base.cone_sides + ["center"])
        c = CircuitCourse(trk, VehicleInfo())
        self.assertEqual(len(c.lines.obstacles), 1)
        p = c.path({"line": 0.0})
        cor = c.corridor(p)
        i = trk.index_at(10.0)
        side = c.lines.obstacles[0].side
        n = p.line_offsets[i]
        if side > 0:                                     # passing on the left: right edge is the cone
            self.assertAlmostEqual(cor.right[i], 0.0 - n, delta=0.05)
        else:
            self.assertAlmostEqual(cor.left[i], 0.0 - n, delta=0.05)
        self.assertLess(cor.width()[i], 3.0)

    def test_skidpad_lanes(self):
        veh = VehicleInfo()
        c = make_course("skidpad_std", veh, event="skidpad")
        p = c.path(default_params())
        cor = c.corridor(p)
        self.assertEqual(len(cor.s), p.n)
        self.assertFalse(cor.closed)
        r = c.radius(0.0)
        # on the right circle (clockwise): left of the path = outward
        idx = [i for i in range(p.n) if abs(np.hypot(*(p.xy[i] - c.geo.c_right)) - r) < 0.01
               and np.hypot(*(p.xy[i] - c.geo.c_left)) > c.geo.r_outer + 6.0]
        self.assertTrue(len(idx) > 50)
        np.testing.assert_allclose(cor.left[idx], c.geo.r_outer - r, atol=0.03)
        np.testing.assert_allclose(cor.right[idx], -(r - c.geo.r_inner), atol=0.03)
        # the path is inside the lanes everywhere
        self.assertTrue((cor.left >= 0).all() and (cor.right <= 0).all())

    def test_accel_lane(self):
        veh = VehicleInfo()
        c = make_course("accel_std", veh, event="accel")
        p = c.path({})
        cor = c.corridor(p)
        np.testing.assert_allclose(cor.left, 1.5, atol=1e-6)
        np.testing.assert_allclose(cor.right, -1.5, atol=1e-6)
        self.assertEqual(cor.at(30.0), (1.5, -1.5))


class CircuitDriverTest(unittest.TestCase):
    def test_make_driver_honours_trim_and_friction_circle(self):
        veh = VehicleInfo()
        c = make_course("oval", veh, event="circuit", driver="trim")
        p = c.path(default_params())
        self.assertIsInstance(c.make_driver(p, veh, default_params()), TrimDriver)
        self.assertTrue(p.friction_circle)
        self.assertIn("alpha_cap", c.param_names)
        c2 = make_course("oval", veh, event="circuit")
        d2 = c2.make_driver(c2.path(default_params()), veh, default_params())
        self.assertIs(type(d2), PathDriver)
        self.assertFalse(c2.path(default_params()).friction_circle)
        self.assertTrue(make_course("oval", veh, event="circuit", friction_circle="on").path({}).friction_circle)
        # the friction circle slows the profile where braking overlaps cornering, never speeds it up
        pf = PathDriver(make_course("oval", veh, event="circuit", friction_circle="on").path({}), veh, {})
        pn = PathDriver(c2.path({}), veh, {})
        self.assertTrue((pf.profile <= pn.profile + 1e-9).all())
        self.assertLess(pf.profile.sum(), pn.profile.sum())

    def test_trim_finishes_the_oval_in_dynenv(self):
        env = DynEnv(dyn_defaults())
        c = make_course("oval", env.vehicle, event="circuit", driver="trim")
        p = c.path(default_params())
        res = run_episode(env, c.make_driver(p, env.vehicle, default_params()), c.make_timer(p), c.start_pose(p),
                          EpisodeConfig(traj_hz=0))
        self.assertEqual(res["status"], "ok")
        self.assertEqual(len(res["cones_hit"]), 0)


class FactoryTest(unittest.TestCase):
    def test_factory_signatures(self):
        veh = VehicleInfo()
        c = make_course("oval", veh, event="circuit")
        p = c.path({})
        for name in ("path", "trim", "course", "test_harness_w0:three_arg_factory",
                     "test_harness_w0:course_factory"):
            f = bench.make_factory(name)
            if name != "course":                                # 'course' needs the course
                self.assertTrue(hasattr(f(p, veh, default_params()), "act"))     # old call sites: no course
            self.assertTrue(hasattr(f(p, veh, default_params(), course=c), "act"))   # plan section 3.1
        d = bench.make_factory("test_harness_w0:course_factory")(p, veh, {}, course=c)
        self.assertIs(d.got_course, c)

    def test_model_and_obs_source(self):
        veh = VehicleInfo()
        c = make_course("oval", veh, event="circuit")
        p = c.path({})
        ok = bench.Candidate.from_spec("name=m,driver=test_harness_w0:model_factory,model=x.onnx,est=st")
        drv, ecfg = bench.driver_stack(ok, p, veh, default_params(), c, None)
        self.assertEqual(drv.inner.model, "x.onnx")
        self.assertEqual(ecfg.model, "st")
        for bad in ("name=m,driver=test_harness_w0:model_factory,model=x.onnx",
                    "name=m,driver=test_harness_w0:model_factory,est=st+filt"):
            with self.assertRaises(bench.ObsSourceMismatch):
                bench.driver_stack(bench.Candidate.from_spec(bad), p, veh, default_params(), c, None)
        with self.assertRaises(ValueError):            # a factory without a model keyword
            bench.driver_stack(bench.Candidate.from_spec("name=m,driver=path,model=x.onnx"), p, veh, {}, c, None)

    def test_est_delay_override(self):
        veh = VehicleInfo()
        c = make_course("oval", veh, event="circuit")
        p = c.path({})
        model = dyn_defaults()
        d_model = int(model["steering"].get("delay_frames", 1))
        cand = bench.Candidate.from_spec("name=e,driver=path,est=st,est_delay=1")
        self.assertEqual(cand.est_delay, 1)
        self.assertIn("est_delay=1", cand.spec())
        drv, ecfg = bench.driver_stack(cand, p, veh, {}, c, model)
        self.assertEqual((drv.est.d_steer, drv.est.d_pedal), (1, 1))
        self.assertEqual(ecfg.steer_delay_frames, 1)
        drv0, _ = bench.driver_stack(bench.Candidate.from_spec("name=e,driver=path,est=st"), p, veh, {}, c, model)
        self.assertEqual(drv0.est.d_steer, d_model)
        row = robust.check(None, model, {"track_id": "oval", "event": "circuit"}, ["nominal"], verbose=False,
                           cand=cand)["rows"][0]
        self.assertEqual(row["est"]["d_steer"], 1)

    def test_driver_summary_in_rows(self):
        veh = VehicleInfo()
        c = make_course("oval", veh, event="circuit")
        p = c.path({})
        cand = bench.Candidate.from_spec("name=s,driver=test_harness_w0:summary_factory,est=kin")
        drv, _ = bench.driver_stack(cand, p, veh, {}, c, None)
        self.assertEqual(bench.driver_summary(drv), {"frames": 7, "fallback_share": 0.0})
        self.assertIsNone(bench.driver_summary(PathDriver(p, veh, {})))
        self.assertEqual(bench.driver_summary(drive.ShadowedDriver(drv, {}))["frames"], 7)
        model = dyn_defaults()
        row = robust.check(None, model, {"track_id": "oval", "event": "circuit"}, ["nominal"], verbose=False,
                           cand=cand)["rows"][0]
        self.assertEqual(row["driver"]["frames"], 7)
        res = bench.run_bench([cand], ["circuit:oval"], [{"name": "dyn:default", "kind": "dyn", "model": ""}],
                              {"nominal": bench.CONDITIONS["nominal"]}, seeds=1, workers=1, verbose=False)
        self.assertEqual(res["rows"][0]["driver"]["frames"], 7)

    def test_candidate_spec_round_trip(self):
        cand = bench.Candidate.from_spec("name=x,driver=trim,est=st,fc=on")
        self.assertEqual(cand.friction_circle, "on")
        self.assertEqual(bench.course_options(cand), {"driver": "trim", "transitions": "tangent",
                                                      "friction_circle": "on"})
        from dataclasses import asdict
        self.assertEqual(bench.as_candidate(asdict(cand)), cand)
        with self.assertRaises(ValueError):
            bench.Candidate.from_spec("name=x,fc=maybe")

    def test_bench_nominal_equals_robust_nominal(self):
        model = dyn_defaults()
        ck = {"track_id": "oval", "event": "circuit"}
        for spec in ("name=t,driver=trim,est=st", "name=p,driver=path"):
            cand = bench.Candidate.from_spec(spec)
            rb = robust.check(None, model, ck, ["nominal"], verbose=False, cand=cand)["rows"][0]
            res = bench.run_bench([cand], ["circuit:oval"], [{"name": "dyn:default", "kind": "dyn", "model": ""}],
                                  {"nominal": bench.CONDITIONS["nominal"]}, seeds=1, workers=1, verbose=False)
            row = res["rows"][0]
            self.assertEqual(row["status"], "ok")
            self.assertAlmostEqual(rb["cost"], row["cost"], places=9)
        # without a candidate robust uses the course's own driver: the same as the 'path' candidate
        plain = robust.check({**default_params()}, model, ck, ["nominal"], verbose=False)["rows"][0]
        self.assertAlmostEqual(plain["cost"], rb["cost"], places=9)


class ShadowRecorderTest(unittest.TestCase):
    def test_recorder_and_shadows(self):
        env = KinematicEnv()
        sd, course, path = drive.build_drivers("name=main,driver=path",
                                               ["name=sh,driver=trim", "name=est,driver=trim,est=kin"],
                                               "circuit", "oval", "fs", env.vehicle, None)
        self.assertIn("est", sd.shadows)
        self.assertTrue(sd.shadows["est"].external_commit)
        sd2, _, _ = drive.build_drivers("name=main,driver=path,est=kin", ["name=same,driver=trim,est=kin"],
                                        "circuit", "oval", "fs", env.vehicle, None)
        self.assertEqual(sd2.shared, {"same"})
        self.assertNotIsInstance(sd2.shadows["same"], EstimatedDriver)
        with tempfile.TemporaryDirectory() as tmp:
            rec = FrameRecorder("t", meta={"candidate": "main"}, root=tmp)
            res = run_episode(env, sd, course.make_timer(path), course.start_pose(path), EpisodeConfig(traj_hz=0),
                              recorder=rec)
            rec.close()
            self.assertEqual(res["status"], "ok")
            meta = json.loads((Path(tmp) / "t" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["format"], "laplab-frames/1")
            self.assertEqual(len(meta["episodes"]), 1)
            ep = meta["episodes"][0]
            d = load_episode(Path(tmp) / "t" / ep["file"])
            n = ep["frames"]
            self.assertGreater(n, 100)
            for k in ("t", "phase", "seen_stamp", "cmd_gear"):
                self.assertEqual(d[k].shape, (n,))
            for k in ("true", "seen"):
                self.assertEqual(d[k].shape, (n, 6))
            self.assertEqual(d["cmd"].shape, (n, 3))
            self.assertEqual(d["shadow__sh"].shape, (n, 3))
            self.assertTrue(np.isfinite(d["shadow__est"]).all())
            self.assertIn(1, set(d["phase"].tolist()))            # stopping frames recorded too
            self.assertTrue((np.diff(d["t"]) > 0).all())
            self.assertIn("log__sh_sh_alpha_f", d)                # the trim shadow's log is prefixed
            self.assertIn("sh_sh_alpha_f", ep["log_keys"])
            self.assertIsNotNone(ep["shadows"]["sh"]["steer_rmse"])
            # the shadow estimator was committed with the EXECUTED commands, not with its own
            est = sd.shadows["est"].est
            executed = [tuple(float(v) for v in r) for r in d["cmd"]]
            self.assertEqual(len(est.cmds), len(executed))
            np.testing.assert_allclose(np.array(est.cmds), np.array(executed), atol=1e-6)
            self.assertGreater(np.abs(d["shadow__est"][:, 0] - d["cmd"][:, 0]).max(), 0.0)

    def test_aborted_episode_is_kept(self):
        class Breaks(KinematicEnv):
            def step(self, cmd):
                o = super().step(cmd)
                if o.t > 1.0:
                    raise Interrupted("stale_ground_truth")
                return o
        env = Breaks()
        c = make_course("oval", env.vehicle, event="circuit")
        p = c.path({})
        with tempfile.TemporaryDirectory() as tmp:
            rec = FrameRecorder("a", root=tmp)
            with self.assertRaises(Interrupted):
                run_episode(env, PathDriver(p, env.vehicle, {}), c.make_timer(p), c.start_pose(p), recorder=rec)
            rec.close()
            meta = json.loads((Path(tmp) / "a" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["episodes"][0]["result"]["status"], "aborted")
            with self.assertRaises(FileExistsError):
                FrameRecorder("a", root=tmp)

    def test_estimated_driver_commits_its_own_by_default(self):
        veh = VehicleInfo()
        p = make_course("oval", veh, event="circuit").path({})
        d = EstimatedDriver(PathDriver(p, veh, {}), StateEstimator(veh, None, estimator_config("kin")))
        d.reset()
        o = Obs(t=0.0, x=float(p.xy[0, 0]), y=float(p.xy[0, 1]), yaw=float(p.seg_heading[0]), vx=5.0)
        c = d.act(o)
        self.assertEqual(d.est.cmds[0], (c.steer, c.throttle, c.brake))
        self.assertIs(d.last_seen.__class__, Obs)

    def test_shadow_failure_does_not_stop_the_run(self):
        class Boom:
            stop_mode = False

            def reset(self):
                pass

            def act(self, o):
                raise RuntimeError("solver failed")

        env = KinematicEnv()
        c = make_course("oval", env.vehicle, event="circuit")
        p = c.path({})
        sd = drive.ShadowedDriver(PathDriver(p, env.vehicle, {}), {"boom": Boom()})
        res = run_episode(env, sd, c.make_timer(p), c.start_pose(p), EpisodeConfig(traj_hz=0))
        self.assertEqual(res["status"], "ok")
        self.assertGreater(sd.shadow_errors["boom"], 100)
        self.assertIn("solver failed", sd.shadow_last_error["boom"])


class StaleTest(unittest.TestCase):
    def test_stale_clock_and_retry(self):
        class Frozen(KinematicEnv):
            frozen = True

            def step(self, cmd):
                o = super().step(cmd)
                if self.frozen and o.t > 0.5:
                    return Obs(t=0.5, x=o.x, y=o.y, yaw=o.yaw, vx=o.vx)
                return o

            def wait_ready(self, timeout):
                return {"track_id": "oval", "car_id": "x"}

        made = []

        def make():
            e = Frozen()
            e.frozen = not made          # only the first env freezes
            made.append(e)
            return e

        s = drive.RosSession(make, retries=2, stale_frames=10, backoff_s=0.0)
        s.open()
        c = make_course("oval", made[0].vehicle, event="circuit")
        p = c.path({})

        def run(env):
            return run_episode(env, PathDriver(p, env.vehicle, {}), c.make_timer(p), c.start_pose(p),
                               EpisodeConfig(traj_hz=0))

        res = drive.run_with_retries(s, run, retries=2)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(s.restarts, 1)
        s.close()

    def test_relay_stall_on_open(self):
        class Silent:
            vehicle = VehicleInfo()

            def wait_ready(self, timeout):
                raise TimeoutError("no odom")

            def close(self):
                pass

        n = []
        s = drive.RosSession(lambda: n.append(1) or Silent(), retries=2, backoff_s=0.0)
        with self.assertRaises(TimeoutError):
            s.open()
        self.assertEqual(len(n), 3)


class GameLockTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / ".game.lock"

    def tearDown(self):
        self.tmp.cleanup()

    def _sleeper(self):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(lambda: (p.kill(), p.wait(timeout=10)))
        return p

    def test_acquire_release(self):
        with gamelock.GameLock("t", self.path) as lk:
            self.assertTrue(lk.held)
            info = json.loads(self.path.read_text(encoding="utf-8"))
            self.assertEqual(info["pid"], os.getpid())
            self.assertEqual(info["agent"], "t")
            self.assertIsNotNone(gamelock.holder(self.path))
        self.assertFalse(self.path.exists())

    def test_live_pid_refuses_dead_pid_is_taken_over(self):
        p = self._sleeper()
        self.path.write_text(json.dumps({"pid": p.pid, "agent": "other", "started": "x",
                                         "proc_start": gamelock.process_start(p.pid)}), encoding="utf-8")
        self.assertTrue(gamelock.pid_alive(p.pid))
        with self.assertRaises(gamelock.GameLockHeld):
            gamelock.GameLock("me", self.path).acquire()
        p.kill()
        p.wait(timeout=10)
        deadline = time.time() + 10
        while gamelock.pid_alive(p.pid) and time.time() < deadline:
            time.sleep(0.05)
        lk = gamelock.GameLock("me", self.path).acquire()
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["agent"], "me")
        lk.release()
        self.assertFalse(self.path.exists())

    def test_release_keeps_someone_elses_lock(self):
        lk = gamelock.GameLock("me", self.path).acquire()
        p = self._sleeper()
        self.path.write_text(json.dumps({"pid": p.pid, "agent": "other"}), encoding="utf-8")
        lk.release()
        self.assertTrue(self.path.exists())

    def test_tune_ros_refuses_while_held(self):
        import tune
        p = self._sleeper()
        self.path.write_text(json.dumps({"pid": p.pid, "agent": "game agent"}), encoding="utf-8")
        old = gamelock.LOCK_PATH
        gamelock.LOCK_PATH = self.path
        try:
            self.assertEqual(tune.main(["--env", "ros", "--agent", "test"]), tune.EXIT_NOT_READY)
            self.assertEqual(drive.main(["--env", "ros", "--cand", "name=x,driver=path"]), drive.EXIT_NOT_READY)
            import latency
            import maneuvers
            self.assertEqual(latency.main(["--session", "t", "--output-root", self.tmp.name]),
                             latency.EXIT_NOT_READY)
            self.assertEqual(maneuvers.main(["--session", "t", "--output-root", self.tmp.name]),
                             maneuvers.EXIT_NOT_READY)
            self.assertEqual(maneuvers.main(["--session", "t", "--list"]), 0)     # no game, no lock needed
        finally:
            gamelock.LOCK_PATH = old
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["agent"], "game agent")


if __name__ == "__main__":
    unittest.main()
