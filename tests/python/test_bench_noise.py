"""apps/laplab noise.py / perception.py / bench.py: synthetic only (DynEnv default_params, skidpad_std, accel_std)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import bench  # noqa: E402
import perception as P  # noqa: E402
from courses import make_course  # noqa: E402
from driver import Command, PathDriver, VehicleInfo, default_params  # noqa: E402
from dynenv import DynEnv  # noqa: E402
from envs import KinematicEnv  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402
from noise import GaussMarkov, LocalizationNoise, LocNoise, NoisyEnv, loc_noise  # noqa: E402


class RecordingEnv:
    """Wraps an env and remembers every observation object it returned."""

    def __init__(self, env):
        self.env, self.vehicle, self.out = env, env.vehicle, []

    def reset(self, x, y, yaw):
        o = self.env.reset(x, y, yaw)
        self.out.append(o)
        return o

    def step(self, cmd):
        o = self.env.step(cmd)
        self.out.append(o)
        return o

    def release(self):
        pass


class RecordingTimer:
    def __init__(self, inner):
        self.inner, self.seen = inner, []

    @property
    def done(self):
        return self.inner.done

    def update(self, o):
        self.seen.append(o)
        self.inner.update(o)

    def lateral(self, o):
        return self.inner.lateral(o)

    def result(self):
        return self.inner.result()


class RecordingDriver:
    def __init__(self, d):
        self.d, self.seen = d, []

    @property
    def stop_mode(self):
        return self.d.stop_mode

    @stop_mode.setter
    def stop_mode(self, v):
        self.d.stop_mode = v

    def reset(self):
        self.d.reset()

    def predicted_time(self):
        return self.d.predicted_time()

    def act(self, o):
        self.seen.append(o)
        return self.d.act(o)


class LocalizationNoiseTests(unittest.TestCase):
    def test_no_noise_is_transparent(self):
        env = NoisyEnv(DynEnv(), "none", privileged=True, seed=0)
        o = env.reset(1.0, 2.0, 0.3)
        for _ in range(30):
            o = env.step(Command(steer=0.2, throttle=0.5, gear=1))
        s = env.observe(o)
        for k in ("x", "y", "yaw", "vx", "vy", "yaw_rate", "t"):
            self.assertAlmostEqual(getattr(s, k), getattr(o, k), places=9)
        self.assertEqual(s.slip_angle_deg, o.slip_angle_deg)

    def test_timer_gets_truth_driver_gets_estimate(self):
        dyn = RecordingEnv(DynEnv())
        env = NoisyEnv(dyn, "high", seed=3)
        course = make_course("accel_std", dyn.vehicle, event="accel")
        path = course.path(default_params())
        timer = RecordingTimer(course.make_timer(path))
        drv = RecordingDriver(course.make_driver(path, dyn.vehicle, default_params()))
        run_episode(env, drv, timer, course.start_pose(path), EpisodeConfig(traj_hz=0.0))
        true_ids = {id(o) for o in dyn.out}
        self.assertTrue(all(id(o) in true_ids for o in timer.seen))
        self.assertFalse(any(id(o) in true_ids for o in drv.seen))
        moving = [(a, b) for a, b in zip(timer.seen, drv.seen) if a.vx > 3.0]
        self.assertGreater(max(math.hypot(a.x - b.x, a.y - b.y) for a, b in moving), 0.05)

    def test_latency_delivers_old_state_on_current_clock(self):
        kin = KinematicEnv()
        env = NoisyEnv(kin, LocNoise(latency_s=0.1), seed=0)
        o = env.reset(0.0, 0.0, 0.0)
        for _ in range(200):
            o = env.step(Command(throttle=0.6, gear=1))
        s = env.observe(o)
        self.assertEqual(s.t, o.t)
        self.assertAlmostEqual(o.x - s.x, o.vx * 0.1, delta=o.vx * kin.cfg.dt * 1.5)

    def test_gauss_markov_stationary_std(self):
        gm = GaussMarkov(0.3, 2.0, np.random.default_rng(0), dim=1)
        xs = [float(gm.step(0.05)[0]) for _ in range(40000)]
        self.assertAlmostEqual(float(np.std(xs)), 0.3, delta=0.05)
        lag = int(2.0 / 0.05)
        corr = float(np.corrcoef(xs[:-lag], xs[lag:])[0, 1])
        self.assertAlmostEqual(corr, math.exp(-1.0), delta=0.12)

    def test_dropout_holds_the_last_estimate(self):
        env = NoisyEnv(KinematicEnv(), LocNoise(dropout_p=0.2, dropout_mean_frames=4.0), seed=1)
        o = env.reset(0.0, 0.0, 0.0)
        held = 0
        prev = None
        for _ in range(300):
            o = env.step(Command(throttle=0.5, gear=1))
            s = env.observe(o)
            if prev is not None and s.x == prev.x and o.vx > 1.0:
                held += 1
                self.assertEqual(s.t, o.t)
            prev = s
        self.assertGreater(env.summary()["dropped_frac"], 0.1)
        self.assertGreater(held, 20)

    def test_presets_and_specs(self):
        self.assertTrue(loc_noise("none").is_zero)
        only = loc_noise("high:yaw+latency")
        self.assertGreater(only.yaw_bias_deg, 0.0)
        self.assertGreater(only.latency_s, 0.0)
        self.assertEqual(only.pos_bias_m, 0.0)
        self.assertAlmostEqual(loc_noise("mid*2").pos_bias_m, 2 * loc_noise("mid").pos_bias_m)
        self.assertEqual(loc_noise({"base": "low", "latency_s": 0.2}).latency_s, 0.2)
        with self.assertRaises(ValueError):
            loc_noise("huge")

    def test_unprivileged_strips_wheels_and_estimates_slip(self):
        env = NoisyEnv(DynEnv(), "none", privileged=False, slip_est=False, seed=0)
        o = env.reset(0.0, 0.0, 0.0)
        o = env.step(Command(throttle=0.3, gear=1))
        s = env.observe(o)
        self.assertIsNone(s.slip_angle_deg)
        self.assertIsNone(s.slip_ratio)
        self.assertIsNone(s.wheel_load_n)
        # steady circle: the single-track estimate is close to the model's front slip angle
        env = NoisyEnv(DynEnv(), "none", privileged=False, slip_est=True, seed=0)
        o = env.reset(0.0, 0.0, 0.0)
        for i in range(900):
            thr = float(np.clip(0.3 * (11.0 - o.vx) + 0.15, 0.0, 1.0))
            o = env.step(Command(steer=0.25, throttle=thr, gear=1))
        s = env.observe(o)
        a_true = 0.5 * (o.slip_angle_deg[0] + o.slip_angle_deg[1])
        self.assertGreater(abs(a_true), 1.0)
        self.assertAlmostEqual(s.slip_angle_deg[0], a_true, delta=1.0)
        self.assertAlmostEqual(s.slip_angle_deg[2], 0.5 * (o.slip_angle_deg[2] + o.slip_angle_deg[3]), delta=0.5)


class PerceptionTests(unittest.TestCase):
    def _map(self, course, level, poses_kind="survey", seed=0, loc="none"):
        rng = np.random.default_rng(seed)
        cones, labels = P.gt_cones(course)
        det = P.ConeDetector(P.perc_noise(level), cones, labels, rng)
        mapper = P.ConeMapper()
        path = course.path(default_params())
        poses = P.route_poses(path, 5.0, 10.0) if poses_kind == "survey" else P.static_poses(
            course.start_pose(path), 1.0, 10.0)
        P.build_map(det, mapper, LocalizationNoise(loc_noise(loc), rng), poses)
        return mapper

    def test_perfect_perception_reproduces_gt_skidpad(self):
        veh = VehicleInfo()
        for scoring in ("fs", "ksae"):
            gt = make_course("skidpad_std", veh, event="skidpad", scoring=scoring)
            mapper = self._map(gt, "perfect", "static")
            xy, labs, _ = mapper.cones()
            self.assertEqual(len(xy), len(gt.geo.cones_xy))
            est = P.CourseEstimator(gt, veh)
            course, diag = est.build(xy, labs, gt.start_pose(gt.path({})))
            err = est.errors(course, {"line": 0.5})
            self.assertLess(err["c_err_m"], 1e-6)
            self.assertLess(abs(err["r_path_err_m"]), 1e-6)
            self.assertAlmostEqual(float(np.linalg.norm(course.geo.start - gt.geo.start)), 0.0, places=6)

    def test_noisy_skidpad_fit_is_close_and_rejects_ghosts(self):
        veh = VehicleInfo()
        gt = make_course("skidpad_std", veh, event="skidpad", scoring="ksae")
        for seed in range(3):
            mapper = self._map(gt, "mid", "survey", seed)
            xy, labs, _ = mapper.cones()
            est = P.CourseEstimator(gt, veh)
            course, diag = est.build(xy, labs, gt.start_pose(gt.path({})))
            err = est.errors(course, {"line": 0.5})
            self.assertLess(err["c_err_m"], 0.15)
            self.assertLess(abs(err["r_path_err_m"]), 0.15)

    def test_accel_fit(self):
        veh = VehicleInfo()
        gt = make_course("accel_std", veh, event="accel")
        est = P.CourseEstimator(gt, veh)
        pose = gt.start_pose(gt.path({}))
        xy, labs, _ = self._map(gt, "perfect", "static").cones()
        course, diag = est.build(xy, labs, pose)
        err = est.errors(course, {})
        self.assertEqual(diag["rows"], "both")
        for k in ("heading_err_deg", "lat_err_start_m", "lat_err_finish_m", "half_width_err_m"):
            self.assertLess(abs(err[k]), 1e-6, k)
        # rotated pose estimate: the map is built with the same rotation, so the lane is found in that frame
        yaw_bias = math.radians(2.0)
        rng = np.random.default_rng(0)
        det = P.ConeDetector(P.perc_noise("perfect"), *P.gt_cones(gt), rng)
        mapper = P.ConeMapper()
        for t, x, y, yaw in P.static_poses(pose, 1.0, 10.0):
            d, lab = det.detect(x, y, yaw)
            mapper.add(d, lab, (x, y, yaw + yaw_bias))
        course, _ = est.build(*mapper.cones()[:2], (pose[0], pose[1], pose[2] + yaw_bias))
        self.assertAlmostEqual(est.errors(course, {})["heading_err_deg"], 2.0, delta=1e-6)

    def test_detector_limits(self):
        cfg = P.PercNoise(range_m=10.0, fov_deg=90.0, sensor_x_m=0.0)
        cones = np.array([[5.0, 0.0], [12.0, 0.0], [0.0, 5.0], [-5.0, 0.0], [7.0, 6.9]])
        det = P.ConeDetector(cfg, cones, None, np.random.default_rng(0))
        d, lab = det.detect(0.0, 0.0, 0.0)
        self.assertEqual(sorted(map(tuple, np.round(d, 6))), [(5.0, 0.0), (7.0, 6.9)])
        cfg = P.PercNoise(range_m=10.0, fov_deg=90.0, fp_rate=3.0)
        det = P.ConeDetector(cfg, np.zeros((0, 2)), None, np.random.default_rng(1))
        n = [len(det.detect(0.0, 0.0, 0.0)[0]) for _ in range(400)]
        self.assertAlmostEqual(float(np.mean(n)), 3.0, delta=0.3)

    def test_mapper_averages_and_needs_hits(self):
        m = P.ConeMapper(gate_m=0.5, min_hits=3)
        for k in range(4):
            m.add(np.array([[10.0 + 0.1 * (k - 1.5), 0.0], [3.0, 3.0 + 3.0 * k]]), ["blue", "fp"], (0.0, 0.0, 0.0))
        xy, labs, n = m.cones()
        self.assertEqual(len(xy), 1)
        self.assertAlmostEqual(xy[0, 0], 10.0, places=9)
        self.assertEqual(labs, ["blue"])
        self.assertEqual(int(n[0]), 4)


class BenchTests(unittest.TestCase):
    def test_candidate_specs_and_factories(self):
        c = bench.Candidate.from_spec("name=a,driver=trim,transitions=clothoid,events=skidpad")
        self.assertEqual((c.name, c.driver, c.transitions, c.events), ("a", "trim", "clothoid", ["skidpad"]))
        self.assertTrue(bench.Candidate(name="l", driver="launch").runs("accel"))
        self.assertFalse(bench.Candidate(name="l", driver="launch").runs("skidpad"))
        veh = VehicleInfo()
        course = make_course("accel_std", veh, event="accel")
        path = course.path({})
        d = bench.make_factory("driver:PathDriver")(path, veh, default_params(), course=course)
        self.assertIsInstance(d, PathDriver)

        class Bare:   # a policy with only reset/act
            def reset(self):
                pass

            def act(self, o):
                return Command(steer=0.1, throttle=1.0)

        a = bench._adapt(Bare())
        a.stop_mode = True
        self.assertEqual(a.act(None).brake, 1.0)

    def test_metrics(self):
        self.assertAlmostEqual(bench.cvar([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 9.5)
        self.assertEqual(bench.cvar([3.0]), 3.0)
        s = bench._stats([{"status": "ok", "cost": 5.0, "cones": 1}, {"status": "dnf", "cost": 1500.0, "cones": 0},
                          {"status": "n/a"}])
        self.assertEqual((s["n"], s["dnf"]), (2, 1))
        self.assertEqual(s["worst"], 1500.0)

    def test_small_bench_runs_and_shares_noise(self):
        conds = {k: bench.CONDITIONS[k] for k in ("nominal", "loc mid", "perc mid online", "grip x0.95",
                                                    "front grip x0.95")}
        cands = [bench.Candidate(name="a", driver="launch"), bench.Candidate(name="b", driver="launch")]
        res = bench.run_bench(cands, ["accel:accel_std"], ["kinematic"], conds, seeds=2, workers=1, verbose=False)
        rows = res["rows"]
        na = [r for r in rows if r["status"] == "n/a"]
        self.assertEqual({r["condition"] for r in na}, {"front grip x0.95"})   # no axle balance in kinematic
        by = {}
        for r in rows:
            if r["status"] != "n/a":
                by.setdefault((r["condition"], r["seed"]), []).append(r["cost"])
        self.assertEqual(len(by), 1 + 2 + 2 + 1)
        for k, v in by.items():           # identical candidates, common random numbers: identical results
            self.assertEqual(v[0], v[1], k)
        online = [r for r in rows if r["condition"] == "perc mid online"]
        self.assertTrue(all(r.get("refits", 0) > 0 for r in online))
        self.assertTrue(all("heading_err_deg" in r["map"] for r in online))
        nom = [r for r in rows if r["condition"] == "nominal"][0]
        self.assertEqual(nom["status"], "ok")
        md = bench.report_md(res)
        self.assertIn("CVaR20", md)
        self.assertIn("perc mid online", md)

    def test_skidpad_dyn_nominal_matches_plain_episode(self):
        p = default_params()
        conds = {"nominal": bench.CONDITIONS["nominal"], "perc perfect": bench.CONDITIONS["perc perfect"]}
        res = bench.run_bench([bench.Candidate(name="p", driver="path", params=p)], ["skidpad:skidpad_std:ksae"],
                              ["dyn"], conds, seeds=1, workers=1, verbose=False)
        env = DynEnv()
        course = make_course("skidpad_std", env.vehicle, event="skidpad", scoring="ksae")
        path = course.path(p)
        ref = run_episode(env, PathDriver(path, env.vehicle, p), course.make_timer(path), course.start_pose(path),
                          EpisodeConfig(traj_hz=0.0))
        rows = {r["condition"]: r for r in res["rows"]}
        self.assertEqual(rows["nominal"]["cost"], ref["cost"])
        # perfect perception: the same course up to rounding, so the same result
        self.assertAlmostEqual(rows["perc perfect"]["cost"], ref["cost"], delta=0.01)
        self.assertLess(rows["perc perfect"]["map"]["c_err_m"], 1e-6)


if __name__ == "__main__":
    unittest.main()
