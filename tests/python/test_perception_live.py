"""P1 milestone 3: map-stage ghost handling (perception_map), the live cone consumer (perception_live) and the
real-time node's pipeline (perception_node), without ROS or game data."""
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
import perception_live as LV  # noqa: E402
import perception_map as M  # noqa: E402
from courses import make_course  # noqa: E402
from driver import Command, VehicleInfo, default_params  # noqa: E402
from envs import KinematicEnv  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402


class TestShadow(unittest.TestCase):
    def test_shadow_mask(self):
        xy = np.array([[10.0, 0.0], [11.0, 0.05], [10.0, 3.0], [16.0, 0.0], [10.2, 0.0]])
        m = M.shadow_mask(xy, sensor_xy=(0.0, 0.0))
        # behind the first on its ray (1 m), beyond dr_max (6 m) no, another ray no, closer than dr_min no
        self.assertEqual(list(m), [False, True, False, False, False])
        xy2, labs = M.shadow_filter(xy, list("abcde"), sensor_xy=(0.0, 0.0))
        self.assertEqual(labs, ["a", "c", "d", "e"])

    def test_ghost_mapper_drops_ray_ghosts(self):
        rng = np.random.default_rng(0)
        cones = np.array([[x, s * 1.5] for x in np.arange(5.0, 30.0, 5.0) for s in (-1, 1)])
        plain, ghost = P.ConeMapper(), M.GhostAwareMapper(sensor_x_m=0.0)
        for k in range(60):
            pose = (-0.2 * k, 0.1 * math.sin(k), 0.0)            # the car backs off: the ghosts move in the world
            car = cones - [pose[0], pose[1]]
            g = []
            for c in car[rng.random(len(car)) < 0.5]:
                u = c / np.linalg.norm(c)
                g.append(c + u * rng.uniform(0.7, 1.5))
            det = np.vstack([car, np.array(g).reshape(-1, 2)])
            for mp in (plain, ghost):
                mp.add(det, ["blue"] * len(det), pose)
        xy_p, _, _ = plain.cones()
        xy_g, _, _ = ghost.cones()
        d = lambda xy: np.linalg.norm(xy[:, None] - cones[None], axis=2).min(axis=1)  # noqa: E731
        self.assertGreater((d(xy_p) > 0.4).sum(), 0)              # the plain map keeps ghost clusters
        self.assertEqual(int((d(xy_g) > 0.4).sum()), 0)          # the ghost-aware map keeps none
        self.assertEqual(len(xy_g), len(cones))                  # and every real cone


class TestColourVote(unittest.TestCase):
    def test_hsv_fallback_abstains_below_threshold(self):
        import perception_color as C
        import perception_node as N
        self.assertEqual(N.ConePipeline("front").hsv_min_prob, N.HSV_MIN_PROB)
        clf = C.ColourClassifier.__new__(C.ColourClassifier)
        p = np.array([[0.7, 0.2, 0.1], [0.1, 0.85, 0.05]])
        clf.proba = lambda X: p
        k, _ = C.ColourClassifier.predict(clf, np.zeros((2, 4)), min_prob=0.8)
        self.assertEqual(k.tolist(), [-1, 1])
        from perception_map import GhostAwareMapper
        m = GhostAwareMapper(min_hits=1)               # map colour: majority vote, unknown ("") is a vote
        for lab in ("", "", "yellow"):
            m.add(np.array([[5.0, 0.0]]), [lab], (0.0, 0.0, 0.0))
        self.assertEqual(m.cones()[1], [""])


class TestFeed(unittest.TestCase):
    def test_pose_history(self):
        h = LV.PoseHistory()
        h.add(0.0, 0.0, 0.0, math.pi - 0.1)
        h.add(1.0, 2.0, 0.0, -math.pi + 0.1)
        x, y, yaw = h.at(0.5)
        self.assertAlmostEqual(x, 1.0)
        self.assertAlmostEqual(abs(yaw), math.pi, places=6)       # through the wrap, not through 0
        self.assertIsNone(h.at(1.5))

    def test_feed_waits_for_pose_and_drops_old(self):
        mp = P.ConeMapper(min_hits=1)
        f = LV.ConeFeed(mp)
        f.pose(0.0, 0.0, 0.0, 0.0)
        f.push(0.5, np.array([[5.0, 0.0]]), ["blue"])            # newer than the newest pose: waits
        self.assertEqual(f.pump(), 0)
        f.pose(1.0, 1.0, 0.0, 0.0)
        self.assertEqual(f.pump(), 1)
        xy, _, _ = mp.cones()
        self.assertAlmostEqual(float(xy[0, 0]), 5.5, places=6)    # at the interpolated pose x = 0.5
        f.push(-5.0, np.array([[5.0, 0.0]]), ["blue"])           # older than the history: dropped
        f.pump()
        self.assertEqual(f.dropped, 1)


class SimSensorEnv:
    """Kinematic env + a ConeDetector that 'publishes' a scan every 0.1 s into a ConeFeed (as RosConeFeed would),
    with the pose stream: the consumer path of drive.py --perception without ROS."""

    def __init__(self, env, detector, feed: LV.ConeFeed):
        self.env, self.det, self.feed = env, detector, feed
        self.vehicle = env.vehicle
        self.next_t = None

    def _obs(self, o):
        self.feed.pose(o.t, o.x, o.y, o.yaw)
        if self.next_t is None or o.t >= self.next_t - 1e-9:
            self.next_t = o.t + 0.1
            xy, lab = self.det.detect(o.x, o.y, o.yaw)
            self.feed.push(o.t, xy, lab)
        return o

    def reset(self, x, y, yaw):
        self.next_t = None
        return self._obs(self.env.reset(x, y, yaw))

    def step(self, cmd):
        return self._obs(self.env.step(cmd))


class TestConsumerLoop(unittest.TestCase):
    def test_static_then_online_drive(self):
        import drive
        veh = VehicleInfo()
        gt = make_course("skidpad_std", veh, event="skidpad", scoring="ksae")
        params = default_params()
        gt_path = gt.path(params)
        start = gt.start_pose(gt_path)
        setup = LV.PerceptionSetup("ros:/ac/perception/cones,protocol=online,look_s=1.0,refit_s=1.0")
        feed = LV.ConeFeed(LV.make_mapper(setup.mapper_kind, sensor_x_m=1.6))
        det = P.ConeDetector(P.perc_noise("lidar"), *P.gt_cones(gt), np.random.default_rng(0))
        env = LV.FeedEnv(SimSensorEnv(KinematicEnv(), det, feed), feed)
        pose0 = LV.look(env, feed, start, setup.look_s)
        self.assertGreaterEqual(feed.scans, 5)
        course, _, wrap, diag, _ = setup.course(gt, env.vehicle, params, feed, pose0)
        self.assertLess(diag["c_err_m"], 0.2)
        cand = bench.Candidate(name="p", driver="path", params={})
        sd, gcourse, gpath = drive.build_drivers(cand, [], "skidpad", "skidpad_std", "ksae", env.vehicle, None,
                                                 est_course=course, wrap=wrap)
        res = run_episode(env, sd, gcourse.make_timer(gpath), start, EpisodeConfig(traj_hz=0.0))
        self.assertEqual(res["status"], "ok", res.get("reason"))
        rf = LV.find_refit(sd.primary)
        self.assertIsNotNone(rf)
        self.assertGreater(rf.refits, 3)
        self.assertGreater(feed.scans, 100)

    def test_lease_keeper_resends_during_refit(self):
        import time

        class FakeRos:
            vehicle = VehicleInfo()

            def __init__(self):
                self.sent = []

            def _publish(self, c):
                self.sent.append(c)

            def step(self, cmd):
                self._publish(cmd)

        class SlowInner:
            stop_mode = False

            def act(self, o):
                return Command(throttle=0.3)

            def set_path(self, path):
                time.sleep(0.3)                  # an MPC set_path

        class Est:
            def build(self, cones, labs, pose0, refine=False):
                return type("C", (), {"path": lambda self, p: None})(), {}

        ros = FakeRos()
        fenv = LV.FeedEnv(ros, LV.ConeFeed(P.ConeMapper(min_hits=1)))
        fenv.step(Command(throttle=0.5))
        mp = P.ConeMapper(min_hits=1)
        mp.add(np.array([[5.0, 0.0]]), ["blue"], (0.0, 0.0, 0.0))
        rf = LV.LiveRefit(SlowInner(), Est(), mp, {}, (0, 0, 0), 1.0, keeper=LV.LeaseKeeper(fenv),
                          background=False)
        o = type("O", (), {"t": 0.0})()
        rf.act(o)
        o.t = 1.5
        rf.act(o)
        self.assertEqual(rf.refits, 1)
        self.assertGreaterEqual(len(ros.sent) - 1, 3)                  # re-sent while set_path ran
        self.assertTrue(all(c.throttle == 0.5 for c in ros.sent))     # the last command, unchanged

    def test_limit_course_change(self):
        from dataclasses import replace
        veh = VehicleInfo()
        gt = make_course("skidpad_std", veh, event="skidpad", scoring="ksae")
        est = P.CourseEstimator(gt, veh)
        g = gt.geo
        far = P.SkidpadCourse(replace(g, c_right=g.c_right + [0.10, 0.0], r_inner=g.r_inner - 0.01), veh,
                              driver=gt.driver, scoring=gt.scoring, transitions=gt.transitions, run_out_m=gt.run_out_m)
        c, lim = LV.limit_course_change(est, gt, far, 0.03)
        self.assertTrue(lim)
        self.assertAlmostEqual(float(c.geo.c_right[0] - g.c_right[0]), 0.03, places=9)   # clipped
        self.assertAlmostEqual(c.geo.r_inner, g.r_inner - 0.01, places=9)                # within the step
        c2, lim2 = LV.limit_course_change(est, gt, far, 0.0)                              # off
        self.assertIs(c2, far)
        self.assertFalse(lim2)

    def test_prepared_path_swaps_only_what_set_path_changed(self):
        import threading

        class Path:
            def __init__(self, s):
                self.s, self.n = np.asarray(s, float), len(s)

        class Trim:
            def __init__(self):
                self.track, self.profile, self.params, self.v = None, None, {}, 0

        class Drv:
            def __init__(self):
                self.path, self.ref, self.hint, self.X, self.trim = Path(np.arange(0.0, 100.0)), "r0", 10, 0, Trim()

            def act(self, o):
                self.X += 1                      # state the loop changes while the refit runs
                self.hint += 1
                self.trim.v += 1
                return Command()

            def set_path(self, path, course=None):
                self.path, self.ref = path, f"ref{path.n}"
                self.trim.track, self.trim.profile = path, "prof"

        d = Drv()
        pp = LV.PreparedPath(d)                 # control thread
        newp = Path(np.arange(0.0, 200.0, 0.5))
        th = threading.Thread(target=pp.prepare, args=(newp, None))
        th.start()
        th.join()
        for _ in range(5):                       # the loop keeps going meanwhile
            d.act(None)
        self.assertEqual(d.ref, "r0")            # nothing applied yet
        pp.apply()
        self.assertIs(d.path, newp)
        self.assertEqual(d.ref, f"ref{newp.n}")
        self.assertIs(d.trim.track, newp)
        self.assertEqual(d.trim.profile, "prof")
        self.assertEqual((d.X, d.trim.v), (5, 5))  # loop state kept
        self.assertEqual(d.hint, 30)               # s = 15 m on the old path -> index 30 on the new one

    def test_setup_spec(self):
        s = LV.PerceptionSetup("ros:/x,protocol=static,mapper=plain,look_s=3")
        self.assertEqual((s.topic, s.protocol, s.mapper_kind, s.look_s), ("/x", "static", "plain", 3.0))
        with self.assertRaises(ValueError):
            LV.PerceptionSetup("bag:/x")
        with self.assertRaises(ValueError):
            LV.PerceptionSetup("ros:/x,protocol=survey")


class LocalClient(LV.CourseClient):
    def __init__(self, server):
        super().__init__()
        self.server = server

    def send(self, cmd):
        self.server.reset(cmd["episode"], cmd["stamp"])


def topic_round_trip(payload: dict) -> dict:
    """A payload as the driver receives it from /ac/perception/course: through ac_msgs/CourseEstimate when built,
    else through the old JSON topic."""
    import json
    import perception_course as PCo
    M, transport = PCo.course_messages("auto")
    if M is None:
        return json.loads(json.dumps(payload))
    return PCo.msg_to_payload(PCo.payload_to_msg(payload, M, "odom"))


class SimServerEnv:
    """Kinematic env + simulated 10 Hz cone sensor feeding a CourseServer (the course node without ROS); each
    step delivers the server's payloads to the client, through the topic's message round trip."""

    def __init__(self, env, detector, server, client):
        self.env, self.det, self.server, self.client = env, detector, server, client
        self.vehicle = env.vehicle
        self.next_t = None
        self.published = []

    def _obs(self, o):
        self.server.pose(o.t, o.x, o.y, o.yaw)
        if self.next_t is None or o.t >= self.next_t - 1e-9:
            self.next_t = o.t + 0.1
            xy, lab = self.det.detect(o.x, o.y, o.yaw)
            self.server.cones(o.t, xy, lab)
        out = self.server.step()
        if out is not None:
            self.published.append(out)
            self.client.on_payload(topic_round_trip(out))
        return o

    def reset(self, x, y, yaw):
        self.next_t = None
        return self._obs(self.env.reset(x, y, yaw))

    def step(self, cmd):
        return self._obs(self.env.step(cmd))


class TestCourseNode(unittest.TestCase):
    def test_payload_round_trip(self):
        import perception_course as PCo
        veh = VehicleInfo()
        gt = make_course("skidpad_std", veh, event="skidpad", scoring="ksae")
        est = P.CourseEstimator(gt, veh)
        c = PCo.course_from_geo(PCo.course_to_geo(gt), est)
        self.assertEqual(PCo.geo_change(PCo.course_to_geo(gt), PCo.course_to_geo(c)), 0.0)
        self.assertLess(est.errors(c, default_params())["c_err_m"], 1e-9)
        q = PCo.fit_quality(gt, P.gt_cones(gt)[0])
        self.assertLess(q["rms_m"], 0.2)

    def test_server_and_remote_refit_drive(self):
        import drive
        import perception_course as PCo
        veh = VehicleInfo()
        gt = make_course("skidpad_std", veh, event="skidpad", scoring="ksae")
        params = default_params()
        start = gt.start_pose(gt.path(params))
        server = PCo.CourseServer(gt, veh, look_s=1.0, refit_s=1.0, sensor_x_m=1.6)
        client = LocalClient(server)
        det = P.ConeDetector(P.perc_noise("lidar"), *P.gt_cones(gt), np.random.default_rng(0))
        env = LV.ClientEnv(SimServerEnv(KinematicEnv(), det, server, client), client)
        payload = LV.look_remote(env, client, start, "ep0")
        self.assertEqual((payload["phase"], payload["seq"]), ("static", 1))
        setup = LV.PerceptionSetup("ros:/x,protocol=online,remote=1")
        course, _, wrap, diag, _ = setup.remote_course(gt, env.vehicle, params, payload, client)
        self.assertLess(diag["c_err_m"], 0.2)
        cand = bench.Candidate(name="p", driver="path", params={})
        sd, gcourse, gpath = drive.build_drivers(cand, [], "skidpad", "skidpad_std", "ksae", env.vehicle, None,
                                                 est_course=course, wrap=wrap)
        res = run_episode(env, sd, gcourse.make_timer(gpath), start, EpisodeConfig(traj_hz=0.0))
        self.assertEqual(res["status"], "ok", res.get("reason"))
        rf = LV.find_refit(sd.primary)
        rf.finish()
        self.assertIsInstance(rf, LV.RemoteRefit)
        self.assertGreaterEqual(rf.refits, 1)                       # the online payloads were swapped in
        self.assertLessEqual(rf.refits, client.received - 1)       # at most one swap per online payload
        self.assertGreater(server.stats["refits"], rf.refits)       # small changes are not published
        client.reset("ep1", 0.0)                                    # a new episode: the old payloads are ignored
        client.on_payload({**payload, "seq": 99})
        self.assertIsNone(client.latest)


HAVE_COURSE_MSG = False
try:
    from ac_msgs.msg import CourseEstimate  # noqa: F401
    HAVE_COURSE_MSG = True
except ImportError:
    pass


@unittest.skipUnless(HAVE_COURSE_MSG, "ac_msgs without CourseEstimate (pixi run build)")
class TestCourseMessage(unittest.TestCase):
    """The course payload through ac_msgs/CourseEstimate and the reset through CourseCommand (contract v1)."""

    def _round(self, gt, fit, phase="static"):
        import contract
        import perception_course as PCo
        M, transport = PCo.course_messages("msg")
        self.assertEqual(transport, "msg")
        xy = P.gt_cones(gt)[0]
        p = {"episode": "ep7", "seq": 3, "phase": phase, "stamp": 12.345678912, "kind": PCo.course_to_geo(gt)["kind"],
             "geo": PCo.course_to_geo(gt), "fit": fit,
             "quality": {**PCo.fit_quality(gt, xy), "map_cones": len(xy), "scans": 21}, "limited": True,
             "pose0": [1.0, 2.0, 0.3]}
        lines = PCo.course_lines(gt)
        m = PCo.payload_to_msg(p, M, "world", lines)
        self.assertEqual((m.header.frame_id, m.contract_version), ("world", contract.CONTRACT_VERSION))
        q = PCo.msg_to_payload(m)
        self.assertEqual((q["episode"], q["seq"], q["phase"], q["kind"], q["limited"]), ("ep7", 3, phase, p["kind"], True))
        self.assertAlmostEqual(q["stamp"], p["stamp"], places=8)
        self.assertEqual(q["pose0"], p["pose0"])
        self.assertEqual(q["quality"]["map_cones"], len(xy))
        self.assertAlmostEqual(q["quality"]["rms_m"], p["quality"]["rms_m"], places=5)
        self.assertEqual(q["fit"], fit)
        est = P.CourseEstimator(gt, VehicleInfo())
        c = PCo.course_from_geo(q["geo"], est)
        self.assertEqual(PCo.geo_change(p["geo"], PCo.course_to_geo(c)), 0.0)
        self.assertEqual(len(q["lines"]["centerline"]), len(lines[0]))
        return p, q, lines

    def test_skidpad(self):
        gt = make_course("skidpad_std", VehicleInfo(), event="skidpad", scoring="ksae")
        p, q, lines = self._round(gt, {"cones": 80, "inner": 30, "outer": 40, "outliers": 2, "template_score": 1.5,
                                       "gate": "fit"})
        # cone labels travel as Cone.color: colour labels survive, the GT layout's side names ("ring") do not
        import perception_course as PCo
        self.assertEqual(q["geo"]["cone_sides"], [s if s in PCo.COLOR_OF_LABEL else "" for s in p["geo"]["cone_sides"]])
        # the lane edges lie left / right of the centre line, within the lane half widths
        c, left, right = (np.asarray(v) for v in lines)
        self.assertTrue(np.all(np.linalg.norm(left - c, axis=1) < 6.01))
        self.assertGreater(float(np.median(np.linalg.norm(left - right, axis=1))), 2.5)

    def test_accel(self):
        gt = make_course("accel_std", VehicleInfo(), event="accel")
        p, q, lines = self._round(gt, {"cones": 40, "rows": "both"}, phase="online")
        w = np.linalg.norm(np.asarray(lines[1]) - np.asarray(lines[2]), axis=1)
        self.assertTrue(np.allclose(w, 2 * gt.half_width_m, atol=1e-6))

    def test_failed_and_command(self):
        import perception_course as PCo
        M, _ = PCo.course_messages("msg")
        m = PCo.payload_to_msg({"episode": "e", "seq": 0, "phase": "failed", "stamp": 3.5, "reason": "too few"}, M)
        q = PCo.msg_to_payload(m)
        self.assertEqual((q["phase"], q["reason"], q["episode"]), ("failed", "too few", "e"))
        c = PCo.msg_to_command(PCo.command_to_msg({"cmd": "reset", "episode": "ep1", "stamp": 4.25}, M))
        self.assertEqual(c, {"cmd": "reset", "episode": "ep1", "stamp": 4.25})
        with self.assertRaises(ValueError):
            PCo.course_messages("xml")


class TestNodePipeline(unittest.TestCase):
    def test_cone_array_and_twist(self):
        import perception_node as N
        from types import SimpleNamespace

        class Cone(SimpleNamespace):
            def __init__(self):
                super().__init__(id=0, color=0, position=SimpleNamespace(x=0.0, y=0.0, z=0.0), confidence=0.0,
                                 covariance_xy=None)

        class Arr(SimpleNamespace):
            def __init__(self):
                super().__init__(header=None, cones=[])
        hdr = SimpleNamespace(frame_id="", stamp=None)
        a = N.cone_array(Arr, Cone, hdr, np.array([[10.0, 1.0], [5.0, -1.0]]), np.array([0, 3]), np.array([0.9, 2.0]))
        self.assertEqual([c.color for c in a.cones], [1, 4])
        self.assertEqual(a.header.frame_id, "base_link")
        self.assertEqual(a.cones[1].confidence, 1.0)
        self.assertGreater(a.cones[0].covariance_xy[0], a.cones[1].covariance_xy[0])
        vx, vy, wz = N.sensor_twist((10.0, 0.0, 0.0), (0.0, 0.0, 0.5), (0.5, 0.2, 1.0))
        self.assertAlmostEqual(vx, 10.0 - 0.5 * 0.2)
        self.assertAlmostEqual(vy, 0.5 * 0.5)

    def test_pipeline_on_synthetic_depth(self):
        import perception_node as N
        import perception_sim as S
        cam = S.CameraModel(640, 360, 70.0, S.Mount((0.5, 0.0, 1.0), (0.0, 6.0, 0.0)), far_m=80.0)
        cones = [S.SceneCone(x, y, "blue" if y > 0 else "yellow") for x in (6.0, 10.0, 14.0) for y in (-1.5, 1.5)]
        depth, rgb, _ = S.render_scene(cam, cones)
        pipe = N.ConePipeline("front")
        xy, cls, score, tm = pipe.from_depth(depth, rgb, cam, (0.0, 0.0, 0.0))
        self.assertGreaterEqual(len(xy), 4)
        self.assertIn("emulate", tm)


if __name__ == "__main__":
    unittest.main()
