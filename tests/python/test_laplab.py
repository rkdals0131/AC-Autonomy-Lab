"""apps/laplab: track geometry, lap timing/penalties, line planning, CMA-ES and the offline tuning loop."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from driver import Obs, PathDriver, VehicleInfo, default_params  # noqa: E402
from envs import KinematicEnv  # noqa: E402
from courses import CircuitCourse, make_course  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402
from line import box_qp, path_track, plan_lines  # noqa: E402
from timing import LapTimer, TimingConfig, episode_cost  # noqa: E402
from track import Track, oval_track  # noqa: E402
import tune  # noqa: E402

ENDURANCE = REPO / "tracks" / "FSK-2026-Endurance.json"


class TrackTests(unittest.TestCase):
    def test_oval_geometry(self):
        t = oval_track()
        self.assertAlmostEqual(t.length, 2 * 60 + 2 * math.pi * 15, delta=1.5)
        self.assertGreater(t.signed_area(), 0)  # counter-clockwise
        pr = t.project(10.0, -15.4)
        self.assertAlmostEqual(pr.s, 10.0, delta=0.6)
        self.assertAlmostEqual(pr.d, -0.4, delta=0.05)
        self.assertAlmostEqual(abs(t.curvature[30 + 23]), 1 / 15, delta=0.01)  # middle of the first arc

    def test_reverse_keeps_start_and_swaps_sides(self):
        j = {"centerline": {"closed": True, "points": [
            {"x": 10 * math.cos(a), "y": 10 * math.sin(a), "widthL": 3.0, "widthR": 2.0}
            for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)]},
            "projection": {"lat0": 0, "lng0": 0, "mlat": 1, "mlng": 1},
            "cones": [{"lat": 0.0, "lng": 13.0, "side": "left"}],
            "meta": {"start": {"lat": 0.0, "lng": 10.0, "reverse": True}}}
        t = Track.from_json_dict(j)
        self.assertAlmostEqual(t.xy[0, 0], 10.0)
        self.assertLess(t.signed_area(), 0)  # driven clockwise
        self.assertEqual(t.cone_sides, ["right"])
        self.assertAlmostEqual(t.width_l[0], 2.0)
        self.assertAlmostEqual(t.width_r[0], 3.0)

    @unittest.skipUnless(ENDURANCE.exists(), "track data not installed")
    def test_endurance_lines(self):
        t = Track.load("FSK-2026-Endurance")
        self.assertAlmostEqual(t.length, 870.1, delta=2.0)
        self.assertLess(t.signed_area(), 0)  # meta: run clockwise
        L = plan_lines(t, half_width_m=0.7)
        self.assertEqual(L.warnings, [])
        self.assertGreaterEqual(len(L.obstacles), 8)
        for o in L.obstacles[1:]:
            prev = L.obstacles[L.obstacles.index(o) - 1]
            if o.group == prev.group:
                self.assertEqual(o.side, -prev.side)
        for n in (L.n_center, L.n_mincurv):
            self.assertLessEqual(float((L.lo - n).max()), 1e-6)
            self.assertLessEqual(float((n - L.hi).max()), 1e-6)


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.t = oval_track()
        self.veh = VehicleInfo()

    def _drive(self, timer, xs, y, t0=0.0, dt=0.1, yaw=0.0):
        hint = None
        for k, x in enumerate(xs):
            pr = self.t.project(x, y, hint)
            hint = pr.index
            timer.update(Obs(t=t0 + k * dt, x=x, y=y, yaw=yaw, vx=5.0), pr)

    def test_line_crossing_is_interpolated(self):
        timer = LapTimer(self.t, self.veh, TimingConfig(laps=1))
        self._drive(timer, [-1.25, -0.75, -0.25, 0.25, 0.75], -15.0)
        self.assertEqual(len(timer.crossings), 1)
        self.assertAlmostEqual(timer.crossings[0], 0.25, delta=0.02)  # x = 0 between t = 0.2 and 0.3

    def test_cone_hit_counted_once(self):
        trk = Track(self.t.xy, self.t.width_l, self.t.width_r, np.array([[3.0, -14.5]]), cone_sides=["center"])
        timer = LapTimer(trk, self.veh, TimingConfig(laps=1))
        self._drive(timer, np.arange(-1.0, 8.0, 0.2), -15.0, dt=0.05)
        self.assertEqual(timer.res.cones_hit, [0])

    def test_off_course_counted_per_excursion(self):
        timer = LapTimer(self.t, self.veh, TimingConfig(laps=1))
        self._drive(timer, [-0.5, 0.5, 1.0, 1.5, 2.0, 2.5], -15.0)
        self._drive(timer, [3.0, 3.5, 4.0], -15.0 - 3.4, t0=1.0)  # whole car beyond the 2.5 m edge
        self._drive(timer, [4.5, 5.0], -15.0, t0=2.0)
        self._drive(timer, [5.5, 6.0], -15.0 - 3.4, t0=3.0)
        self.assertEqual(timer.res.off_course, 2)


class OptimizerTests(unittest.TestCase):
    def test_box_qp_matches_unconstrained_and_clips(self):
        rng = np.random.default_rng(0)
        A = rng.standard_normal((8, 8))
        H = A @ A.T + 8 * np.eye(8)
        f = rng.standard_normal(8)
        free = box_qp(H, f, -np.full(8, 1e3), np.full(8, 1e3), np.zeros(8))
        np.testing.assert_allclose(free, np.linalg.solve(H, f), atol=1e-8)
        x = box_qp(H, f * 50, -np.full(8, 0.1), np.full(8, 0.1), np.zeros(8))
        self.assertTrue(np.all(np.abs(x) <= 0.1 + 1e-12))
        g = H @ x - f * 50  # KKT: at a bound the gradient points outwards, inside it vanishes
        for xi, gi in zip(x, g):
            if abs(xi) < 0.1 - 1e-9:
                self.assertAlmostEqual(gi, 0.0, places=6)
            else:
                self.assertLessEqual(np.sign(xi) * gi, 1e-9)  # upper bound: g <= 0, lower: g >= 0


class EpisodeTests(unittest.TestCase):
    def test_default_driver_finishes_the_oval(self):
        env = KinematicEnv()
        course = CircuitCourse(oval_track(), env.vehicle, laps=2)
        path = course.path(default_params())
        drv = PathDriver(path, env.vehicle, default_params())
        res = run_episode(env, drv, course.make_timer(path), course.start_pose(path), EpisodeConfig(traj_hz=0))
        self.assertEqual(res["status"], "ok", res)
        self.assertEqual(len(res["lap_times"]), 2)
        self.assertEqual(res["cones_hit"], [])
        self.assertTrue(10.0 < res["lap_times"][1] < 30.0, res["lap_times"])
        self.assertLess(res["lap_times"][1], res["lap_times"][0] + 0.5)  # flying lap not slower than the first

    @pytest.mark.slow
    def test_tuning_loop_improves_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--env", "kinematic", "--track", "oval", "--output-root", tmp, "--session", "s",
                    "--popsize", "6", "--no-traj"]
            self.assertEqual(tune.main(args + ["--generations", "3"]), 0)
            root = Path(tmp) / "s"
            trials = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]
            base = next(t for t in trials if t["kind"] == "baseline")
            best = json.loads((root / "best.json").read_text())
            self.assertLess(best["cost"], base["cost"])
            self.assertEqual(json.loads((root / "cma_state.json").read_text())["gen"], 3)
            self.assertTrue((root / "REPORT.md").exists())
            self.assertEqual(tune.main(args + ["--generations", "1"]), 0)  # resume: one more generation
            self.assertEqual(json.loads((root / "cma_state.json").read_text())["gen"], 4)
            n = len((root / "trials.jsonl").read_text().splitlines())
            self.assertEqual(n, 1 + 4 * 6)  # one baseline, no repeated candidates


class SkidpadTests(unittest.TestCase):
    def setUp(self):
        from skidpad import SkidpadCourse, SkidpadGeometry
        self.env = KinematicEnv()
        self.course = SkidpadCourse(SkidpadGeometry.standard(), self.env.vehicle)

    def drive(self, params):
        path = self.course.path(params)
        drv = PathDriver(path, self.env.vehicle, params)
        return run_episode(self.env, drv, self.course.make_timer(path), self.course.start_pose(path),
                           EpisodeConfig(traj_hz=0))

    def test_route_is_a_figure_eight_inside_the_lanes(self):
        from route import Route
        c = self.course
        self.assertLess(c.r_min, c.r_max)
        for line in (0.0, 1.0):
            p = c.path({"line": line})
            self.assertIsInstance(p, Route)
            r = c.radius(line)
            # curvature: clockwise right circle then counter-clockwise left circle, both 1/r
            self.assertAlmostEqual(float(p.curvature.min()), -1.0 / r, places=6)
            self.assertAlmostEqual(float(p.curvature.max()), 1.0 / r, places=6)
            turn = float(np.sum(p.curvature * p.seg_len))
            self.assertLess(abs(turn), 0.5)  # 2 cw + 2 cw-ccw laps cancel (entry/exit add < 1 rad)
            self.assertTrue(all(c.inside_lanes(x, y, slack=0.0) for x, y in p.xy[::4]))

    def test_default_driver_scores_two_timed_laps(self):
        res = self.drive(default_params())
        self.assertEqual(res["status"], "ok", res)
        self.assertEqual(len(res["lap_times"]), 2)
        self.assertEqual(len(res["crossings"]), 5)
        self.assertEqual(res["cones_hit"], [])
        r = self.course.radius(0.0)
        v = math.sqrt(default_params()["a_lat"] * r)
        for lap in res["lap_times"]:  # steady state at the profile speed: 2 pi r / v
            self.assertAlmostEqual(lap, 2 * math.pi * r / v, delta=0.35)
        self.assertAlmostEqual(res["cost"], sum(res["lap_times"]) / 2, places=3)

    def test_ramp_and_dip_windows(self):
        base = {**default_params(), "a_lat": 12.0}
        path = self.course.path(base)
        names = [w[0] for w in path.ramp_windows]
        self.assertEqual(names, ["ramp0", "dip0"])
        free = PathDriver(path, self.env.vehicle, base).profile
        ramp = PathDriver(path, self.env.vehicle, {**base, "ramp0": 0.7}).profile
        dip = PathDriver(path, self.env.vehicle, {**base, "dip0": 0.7}).profile
        _, r0, r1, _ = path.ramp_windows[0]
        _, d0, d1, _ = path.ramp_windows[1]
        s = path.s
        # the ramp slows the entry and the start of the first right lap, nothing after it
        self.assertTrue(np.all(ramp <= free + 1e-9))
        self.assertLess(float(ramp[np.searchsorted(s, r0 + 1.0)]), float(free[np.searchsorted(s, r0 + 1.0)]) - 0.5)
        np.testing.assert_allclose(ramp[s > r1 + 1.0], free[s > r1 + 1.0])
        # the dip starts at the crossing: the timed right lap before it is untouched
        np.testing.assert_allclose(dip[s < d0], free[s < d0])
        self.assertLess(float(dip[np.searchsorted(s, d0 + 5.0)]), float(free[np.searchsorted(s, d0 + 5.0)]) - 0.5)
        np.testing.assert_allclose(dip[s > d1 + 1.0], free[s > d1 + 1.0])

    def test_too_fast_is_a_dnf(self):
        p = {**default_params(), "a_lat": 22.0}  # beyond the kinematic model's grip (13 m/s^2)
        res = self.drive(p)
        self.assertEqual(res["status"], "dnf", res)
        self.assertGreater(res["cost"], 1000.0)
        # the tuner's ranking: any finish < a DNF far along < a DNF early
        from timing import LapResult
        c = [episode_cost(r, 214.0, 1) for r in (LapResult(status="ok", lap_times=[200.0], lap_penalties=[40.0]),
                                                 LapResult(status="dnf", progress_m=200.0),
                                                 LapResult(status="dnf", progress_m=20.0))]
        self.assertLess(c[0], c[1])
        self.assertLess(c[1], c[2])

    def test_tighter_line_is_faster_at_the_same_grip(self):
        a = self.drive({**default_params(), "line": 0.0})
        b = self.drive({**default_params(), "line": 1.0})
        self.assertEqual((a["status"], b["status"]), ("ok", "ok"))
        self.assertLess(sum(b["lap_times"]), sum(a["lap_times"]))  # cones may cost it back: the tuner's trade-off
        self.assertAlmostEqual(b["cost"], sum(b["lap_times"]) / 2 + 0.2 * len(b["cones_hit"]), places=3)

    def test_friction_circle_profile_brakes_before_the_turn(self):
        from driver import speed_profile
        from route import RouteBuilder
        b = RouteBuilder(0.0, 0.0)
        b.line_to(40.0, 0.0)
        b.clothoid(0.0, 0.0, 0.1, 10.0)
        r = b.build("clothoid corner")
        plain = speed_profile(r, 10.0, 6.0, 8.0, 30.0)
        fc = speed_profile(r, 10.0, 6.0, 8.0, 30.0, friction_circle=True)
        self.assertTrue(np.all(fc <= plain + 1e-9))
        end = r.s[-1]
        self.assertAlmostEqual(float(fc[-1]), float(plain[-1]), places=6)          # at the grip limit: the same
        mid = np.searchsorted(r.s, end - 5.0)
        self.assertLess(float(fc[mid]), float(plain[mid]) - 0.05)                # inside the turn-in: slower

    def test_clothoid_transitions_are_continuous(self):
        from skidpad import SkidpadCourse, SkidpadGeometry
        geo = SkidpadGeometry.standard()
        for line in (0.0, 0.5, 1.0):
            c = SkidpadCourse(geo, self.env.vehicle, scoring="ksae", transitions="clothoid")
            p = c.path({"line": line})
            r = c.radius(line)
            gaps = np.hypot(*np.diff(p.xy, axis=0).T)
            self.assertLess(float(gaps.max()), 0.26)
            # heading changes by at most kappa * step between samples: no corners
            dh = np.abs(np.angle(np.exp(1j * np.diff(p.seg_heading))))
            self.assertLess(float(dh.max()), 0.26 / r + 1e-3)
            # curvature: no steps (a tangent join jumps by 1/r at the entry and 2/r at the crossover)
            self.assertLess(float(np.abs(np.diff(p.curvature)).max()), 0.25 / r)
            self.assertAlmostEqual(float(p.curvature.min()), -1.0 / r, places=6)
            self.assertAlmostEqual(float(p.curvature.max()), 1.0 / r, places=6)
            self.assertTrue(all(c.inside_lanes(x, y, slack=0.0) for x, y in p.xy[::4]))
            self.assertTrue(all(L > 1.0 for L in p.clothoid_lengths))
            res = run_episode(self.env, PathDriver(p, self.env.vehicle, default_params()), c.make_timer(p),
                              c.start_pose(p), EpisodeConfig(traj_hz=0))
            self.assertEqual(res["status"], "ok", res)

    def test_ksae_record_is_the_second_laps_and_the_car_stops_in_the_stop_area(self):
        """One run per layout, scored the three ways: ksae = 2nd right lap + 2nd left lap (+0.125 s/cone), fs = their
        mean (+0.2 s/cone), laps4 = all four laps; after the last crossing the car drives out through the exit lane
        and stands in the stop area, its nose behind the last exit-lane cone pair: on the cone-lined exit lane of a
        surveyed layout (from its cones) and on the rule template without lane cones (the documented fallback past the finish marker)."""
        from skidpad import STOP_FALLBACK_M, SkidpadCourse, SkidpadGeometry
        layouts = [("std", SkidpadGeometry.standard(), "fallback")]
        if (REPO / "tracks" / "acl_proving_ground-skidpad.json").exists():
            layouts.append(("acl", SkidpadGeometry.load("acl_proving_ground-skidpad", REPO / "tracks"), "cones"))
        for name, geo, src in layouts:
            with self.subTest(layout=name):
                res = {}
                for scoring in ("ksae", "fs", "laps4"):
                    c = SkidpadCourse(geo, self.env.vehicle, scoring=scoring)
                    path = c.path(default_params())
                    if scoring != "fs":     # front of the car 15 m before the start line (the timing line)
                        x, y, _ = c.start_pose(path)
                        front = (np.array([x, y]) - geo.crossing) @ geo.forward + self.env.vehicle.front_m
                        self.assertAlmostEqual(float(front), -15.0, places=6)
                    res[scoring] = r = run_episode(self.env, PathDriver(path, self.env.vehicle, default_params()),
                                                   c.make_timer(path), c.start_pose(path), EpisodeConfig(traj_hz=0))
                    self.assertEqual(r["status"], "ok", r)
                    self.assertEqual(r["record_s"], r["cost"])
                    sa = r["stop_area"]
                    self.assertTrue(r["stopped"] and sa["in"], sa)
                    self.assertEqual(sa["source"], src)
                    # the nose behind the last exit cone (the stop line), by about the braking margin, not far short
                    self.assertGreaterEqual(sa["nose_to_last_cone_m"], 0.0, sa)
                    self.assertLess(sa["nose_to_last_cone_m"], 5.0, sa)
                    self.assertGreater(sa["rear_past_finish_m"], 0.0, sa)
                    a0, a1 = sa["area_m"]
                    if src == "fallback":
                        self.assertAlmostEqual(a1 - a0, STOP_FALLBACK_M, places=6)
                    else:                    # the end of the cone-lined exit lane, past the finish marker
                        self.assertGreater(a1, a0 + 4.0)
                k, f, l4 = res["ksae"], res["fs"], res["laps4"]
                pen = len(k["cones_hit"])
                self.assertEqual(len(k["lap_times"]), 2)
                self.assertAlmostEqual(k["record_s"], sum(k["lap_times"]) + 0.125 * pen, places=3)
                self.assertAlmostEqual(f["record_s"], sum(f["lap_times"]) / 2 + 0.2 * len(f["cones_hit"]), places=3)
                self.assertAlmostEqual(l4["record_s"], sum(l4["laps4"]) + 0.125 * len(l4["cones_hit"]), places=2)
                # the timed laps are the 2nd lap of each ring: laps4[1] and laps4[3] of the same run
                self.assertAlmostEqual(k["lap_times"][0], k["laps4"][1], places=3)
                self.assertAlmostEqual(k["lap_times"][1], k["laps4"][3], places=3)
                self.assertLess(k["record_s"], l4["record_s"] - 5.0)

    @pytest.mark.slow
    def test_tuner_runs_on_the_skidpad(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["--env", "kinematic", "--track", "skidpad_std", "--output-root", tmp, "--session", "s",
                    "--popsize", "6", "--no-traj", "--generations", "2", "--params", "line,a_lat,k_us"]
            self.assertEqual(tune.main(args), 0)
            best = json.loads((Path(tmp) / "s" / "best.json").read_text())
            meta = json.loads((Path(tmp) / "s" / "meta.json").read_text())
            self.assertEqual(meta["event"], "skidpad")
            self.assertLess(best["cost"], 100.0)


class AccelTests(unittest.TestCase):
    def setUp(self):
        from accel import AccelCourse
        from envs import KinematicConfig
        self.env = KinematicEnv(cfg=KinematicConfig(a_drive_max=12.0, traction_mps2=8.0))
        self.course = AccelCourse.standard(self.env.vehicle)

    def drive(self, **over):
        params = {**default_params(), **over}
        path = self.course.path(params)
        drv = self.course.make_driver(path, self.env.vehicle, params)
        return run_episode(self.env, drv, self.course.make_timer(path), self.course.start_pose(path),
                           EpisodeConfig(traj_hz=0))

    def test_course_from_a_track_json(self):
        from accel import AccelCourse
        P = {"lat0": 36.0, "lng0": 127.0, "mlat": 111000.0, "mlng": 90000.0}

        def ll(x, y):
            return {"lat": P["lat0"] + y / P["mlat"], "lng": P["lng0"] + x / P["mlng"]}

        # heading north-east, 75 m, cones every 5 m on both sides
        d = np.array([0.6, 0.8])
        n = np.array([-0.8, 0.6])
        start = np.array([10.0, -20.0])
        cones = [dict(ll(*(start + s * d + k * 1.5 * n)), event="accel") for s in range(0, 76, 5) for k in (-1, 1)]
        cones.append(dict(ll(*(start + 30 * d + 40 * n)), event="skidpad"))   # another event's cone: ignored
        j = {"projection": P, "cones": cones,
             "accel": {"start_line": ll(*start), "finish_line": ll(*(start + 75 * d)), "lane_width_m": 3.0,
                       "stage_gap_m": 0.3, "run_off_m": 125.0}}
        c = AccelCourse.from_json(j, self.env.vehicle, "test-accel")
        self.assertAlmostEqual(c.length_m, 75.0, places=3)
        np.testing.assert_allclose(c.dir, d, atol=1e-6)
        self.assertEqual(len(c.cones_xy), 32)
        self.course = c
        res = self.drive()
        self.assertEqual(res["status"], "ok", res)
        self.assertEqual(res["cones_hit"], [])

    def test_standing_start_is_timed_from_the_line(self):
        res = self.drive()
        self.assertEqual(res["status"], "ok", res)
        self.assertEqual(res["cones_hit"], [])
        t = res["lap_times"][0]
        self.assertTrue(3.0 < t < 8.0, t)
        self.assertLess(res["splits"]["10m"], res["splits"]["20m"])
        # the car is staged 0.30 m behind the line: the clock starts with some speed already
        start = self.course.start_pose(self.course.path({}))
        self.assertAlmostEqual(float(np.dot(np.array(start[:2]) - self.course.start_line, self.course.dir)),
                               -(self.env.vehicle.front_m + 0.30), places=6)

    def test_traction_control_beats_wheelspin(self):
        spin = self.drive(tc_gain=0.0)
        tc = self.drive(tc_gain=6.0, tc_slip=0.08)
        self.assertEqual((spin["status"], tc["status"]), ("ok", "ok"))
        self.assertLess(tc["cost"], spin["cost"] - 0.05)

    def test_launch_staging_holds_then_preloads(self):
        params = {**default_params(), "launch_hold_s": 0.5, "launch_pre_s": 0.2, "launch_pre_thr": 0.6}
        path = self.course.path(params)
        drv = self.course.make_driver(path, self.env.vehicle, params)
        drv.reset()
        o = self.env.reset(*self.course.start_pose(path))
        cmds = []
        while len(cmds) < 60:
            c = drv.act(o)
            cmds.append((round(o.t, 4), c))
            o = self.env.step(c)
        t0 = cmds[0][0]
        hold = [c for t, c in cmds if t - t0 < 0.5 - 1e-6]
        self.assertTrue(hold and all(c.brake == 1.0 for c in hold))
        self.assertTrue(all(c.throttle == 0.0 for t, c in cmds if t - t0 < 0.3 - 1e-6))
        self.assertTrue(all(c.throttle == 0.6 for t, c in cmds if 0.3 + 1e-6 < t - t0 < 0.5 - 1e-6))
        after = [c for t, c in cmds if t - t0 >= 0.5 + 1e-6]
        self.assertTrue(after and all(c.brake == 0.0 and c.throttle > 0.0 for c in after))
        # off by default: no staging, the result is unchanged
        self.assertEqual(self.drive()["cost"], self.drive(launch_hold_s=0.0, launch_pre_s=0.3)["cost"])
        self.assertEqual(self.drive(launch_hold_s=0.5, launch_pre_s=0.2)["status"], "ok")

    def test_launch_course_on_the_skidpad_axis(self):
        from accel import AccelCourse
        from skidpad import SkidpadGeometry
        geo = SkidpadGeometry.standard()
        c = AccelCourse.launch_on_skidpad(geo, self.env.vehicle, length_m=20.0)
        path = c.path({})
        # straight through the crossing, away from both rings' inner cones
        d = np.abs((path.xy - geo.crossing) @ c.normal)
        self.assertLess(float(d.max()), 1e-6)
        res = run_episode(self.env, c.make_driver(path, self.env.vehicle, default_params()), c.make_timer(path),
                          c.start_pose(path), EpisodeConfig(traj_hz=0))
        self.assertEqual(res["status"], "ok", res)
        self.assertEqual(res["cones_hit"], [])


class TrimIlcTests(unittest.TestCase):
    def setUp(self):
        from skidpad import SkidpadCourse, SkidpadGeometry
        self.env = KinematicEnv()
        self.course = SkidpadCourse(SkidpadGeometry.standard(), self.env.vehicle, driver="trim")

    def test_trim_driver_holds_the_path_radius(self):
        p = default_params()
        path = self.course.path(p)
        drv = self.course.make_driver(path, self.env.vehicle, p)
        res = run_episode(self.env, drv, self.course.make_timer(path), self.course.start_pose(path),
                          EpisodeConfig(traj_hz=20))
        self.assertEqual(res["status"], "ok", res)
        self.assertEqual(res["cones_hit"], [])
        A = np.array(res["traj"])
        t, d = A[:, 0], A[:, res["traj_fields"].index("d")]
        c = res["crossings"]
        timed = (t > c[1]) & (t < c[2])
        self.assertLess(abs(float(d[timed].mean())), 0.05)
        self.assertLess(float(d[timed].std()), 0.05)

    def test_ilc_cuts_speed_where_the_front_is_saturated(self):
        from ilc import ilc_update
        s = np.arange(0.0, 100.0, 0.25)
        kappa = np.where(s > 20.0, -0.1, 0.0)                 # right-hand corner from s = 20 m
        tab = {"s": s, "dk": np.zeros(len(s)), "dv": np.zeros(len(s))}
        # in the corner: 0.3 m left of the line (= outside of a right-hander), front at 9 deg (cap 7)
        trace = [(x, 0.3 if x > 20 else 0.0, 10.0, 9.0 if x > 20 else 2.0) for x in np.arange(0.0, 100.0, 0.17)]
        new, stats = ilc_update(tab, trace, lam=6.0, curvature=kappa, alpha_cap=7.0, gain_v=1.0, lead_v_s=0.8)
        mid = (s > 40) & (s < 80)
        self.assertTrue(np.allclose(new["dk"][mid], 0.0))        # no steering learning past the tyre peak
        self.assertTrue(np.allclose(new["dv"][mid], -0.3, atol=1e-6))
        self.assertTrue(np.allclose(new["dv"][s < 5], 0.0))      # straight: untouched
        # below the peak and on the line: the probe raises the speed in the corner only
        trace = [(x, 0.0, 10.0, 4.0) for x in np.arange(0.0, 100.0, 0.17)]
        new, _ = ilc_update(tab, trace, lam=6.0, curvature=kappa, alpha_cap=7.0, gain_v=1.0, probe=0.1)
        self.assertTrue(np.allclose(new["dv"][mid], 0.1, atol=1e-6))
        self.assertTrue(np.allclose(new["dv"][s < 5], 0.0))

    def test_ilc_learns_a_wrong_understeer_feedforward(self):
        import ilc
        with tempfile.TemporaryDirectory() as tmp:
            pj = Path(tmp) / "p.json"
            pj.write_text(json.dumps({"params": {**default_params(), "k_us": 0.004, "a_lat": 11.0}}))
            args = ["--env", "kin", "--track", "skidpad_std", "--params", str(pj), "--iters", "3",
                    "--output-root", tmp, "--session", "i"]
            self.assertEqual(ilc.main(args), 0)
            rows = [json.loads(x) for x in (Path(tmp) / "i" / "trials.jsonl").read_text().splitlines()]
            e = [r["trace_stats"]["e_rms"] for r in rows]
            self.assertLess(e[-1], 0.6 * e[0])
            self.assertTrue((Path(tmp) / "i" / "ilc_best.json").exists())


if __name__ == "__main__":
    unittest.main()
