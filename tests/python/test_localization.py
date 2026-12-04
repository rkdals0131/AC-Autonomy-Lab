"""localization.py (docs/07 section 8): the driving stack on state estimated from real-car sensors instead of GT.

Feature tests on synthetic data only (DynEnv default_params, skidpad_std, accel_std):
  - bench: Skidpad and Accel driven on the estimate of each sensor package (RTK GNSS/INS, cone landmarks, dead
    reckoning) finish without cones, within +1 % of the GT-state time, with the estimate's error bounded;
  - the ROS node: fed a streamed run (GT odometry, wheels, pedals, cone scans, the course payload), it publishes
    /ac/estimation/odom in the GT odometry's convention and tracks the run.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import bench  # noqa: E402
from driver import default_params  # noqa: E402

HAVE_ROS = all(importlib.util.find_spec(m) is not None for m in ("rclpy", "ac_msgs", "nav_msgs", "std_msgs"))


class EstimatedStateDriving(unittest.TestCase):
    def test_skidpad_and_accel_on_each_sensor_package(self):
        conds = {"nominal": bench.CONDITIONS["nominal"]}
        for pk in ("gnss", "cones", "dr"):
            conds[pk] = {"fusion": f"{pk}*1", "privileged": False}
        conds["cones x2"] = {"fusion": "cones*2", "privileged": False}
        res = bench.run_bench([bench.Candidate(name="c", driver="course", params=default_params())],
                              ["skidpad:skidpad_std:ksae", "accel:accel_std"], ["dyn"], conds, seeds=2, workers=4,
                              verbose=False)
        rows = res["rows"]
        for ev in ("skidpad", "accel"):
            evr = [r for r in rows if r["event"].startswith(ev)]
            gt = [r for r in evr if r["condition"] == "nominal"][0]
            self.assertEqual(gt["status"], "ok")
            for r in evr:
                if r["condition"] == "nominal":
                    continue
                tag = (ev, r["condition"], r["seed"])
                self.assertEqual(r["status"], "ok", tag)
                self.assertEqual(r["cones"], 0, tag)
                self.assertLessEqual(r["cost"], 1.01 * gt["cost"], tag)
                loc = r["loc"]
                self.assertGreater(loc["frames"], 100, tag)
                if r["condition"] == "dr":
                    # no absolute reference: the lateral drift stays well inside the lane on these short runs
                    self.assertLess(loc["lat_max_m"], 0.5, tag)
                    continue
                self.assertLess(loc["lat_rms_m"], 0.04, tag)       # across the heading: what hits cones
                self.assertLess(loc["yaw_rms_deg"], 0.2, tag)
                self.assertLess(loc["vx_rms_mps"], 0.15, tag)
                if r["condition"] == "gnss":
                    self.assertLess(loc["pos_rms_m"], 0.04, tag)
                if r["condition"].startswith("cones"):
                    self.assertGreater(loc["cone_used"], 100, tag)
                    if ev == "skidpad":                            # two circles: both coordinates observable
                        self.assertLess(loc["pos_rms_m"], 0.05, tag)
                    else:                                          # mapped lane cones bound the along-track drift
                        self.assertLess(loc["lon_max_m"], 0.6, tag)
            # the fusion runs see the same motion: the estimate is calibrated at the start (gyro bias)
            dr = [r["loc"] for r in evr if r["condition"] == "dr"]
            self.assertTrue(all(abs(x["bg_est_dps"] - x["bg_true_dps"]) < 0.05 for x in dr), dr)


def _stream_run(event: str):
    """A run in DynEnv (course driver, GT course): per frame the truth and the wheel signals, the cone scans of
    the calibrated lidar table and the course payload (what perception_course would publish)."""
    import perception as P
    from courses import make_course
    from dynenv import DynEnv
    from episode import EpisodeConfig, run_episode
    from perception_course import course_to_geo

    env = DynEnv()
    p = default_params()
    course = make_course(f"{event}_std", env.vehicle, event=event, **({"scoring": "ksae"} if event == "skidpad" else {}))
    path = course.path(p)
    frames = []

    class Rec:
        vehicle = env.vehicle

        def reset(self, x, y, yaw):
            o = env.reset(x, y, yaw)
            self._rec(o, 0.0, 1.0)
            return o

        def step(self, cmd):
            o = env.step(cmd)
            self._rec(o, cmd.throttle, cmd.brake)
            return o

        def release(self):
            pass

        def _rec(self, o, thr, brk):
            s = env.s
            frames.append((o.t, o.x, o.y, o.yaw, o.vx, o.vy, o.yaw_rate, np.array(s.omega[0], float),
                           float(np.mean(s.delta[0, :2])), thr, brk))

    res = run_episode(Rec(), course.make_driver(path, env.vehicle, p), course.make_timer(path),
                      course.start_pose(path), EpisodeConfig(traj_hz=0.0))
    cones, labels = P.gt_cones(course)
    det = P.ConeDetector(P.perc_noise("lidar"), cones, labels, np.random.default_rng(5))
    scans, nxt = {}, -1.0
    for f in frames:
        if f[0] >= nxt - 1e-9:
            nxt = f[0] + 1.0 / det.cfg.hz
            scans[f[0]] = det.detect(f[1], f[2], f[3])[0]
    return res, frames, scans, {"episode": "t", "seq": 0, "phase": "static", "geo": course_to_geo(course)}


@unittest.skipIf(not HAVE_ROS, "needs the ROS environment with ac_msgs built (pixi run build)")
class LocalizationNode(unittest.TestCase):
    """The node on its own graph (a private ROS domain and namespaced topics, never the game's; UDP only: no
    shared-memory segments), fed a streamed accel run with 2 s standing at the start, as on the start line."""

    DOMAIN = "53"

    def _run_node(self, package: str, event: str) -> tuple[list, dict]:
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from ac_msgs.msg import Cone, ConeArray, VehicleState, WheelState
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String
        from localization import EST_ODOM

        res, frames, scans, payload = _stream_run(event)
        self.assertEqual(res["status"], "ok")
        t0 = frames[0][0]
        stand = [(t0 - (120 - k) / 60.0, *frames[0][1:4], 0.0, 0.0, 0.0, np.zeros(4), 0.0, 0.0, 1.0)
                 for k in range(120)]
        frames = [(f[0] + 10.0, *f[1:]) for f in stand + frames]     # stamps > 0
        scans = {t + 10.0: v for t, v in scans.items()}
        iso = {"FASTDDS_BUILTIN_TRANSPORTS": "UDPv4", "ROS_DOMAIN_ID": self.DOMAIN}
        env = {**os.environ, **iso}
        saved = {k: os.environ.get(k) for k in iso}
        os.environ.update(iso)
        ns = f"/l1test{os.getpid()}"
        summary = Path(os.environ.get("TEMP", "/tmp")) / f"loc_node_{os.getpid()}_{package}.json"
        proc = subprocess.Popen([sys.executable, str(REPO / "apps" / "laplab" / "localization.py"), "node",
                                 "--package", package, "--est-model", "default", "--odom", f"{ns}/gt", "--cones", f"{ns}/cones",
                                 "--out", f"{ns}{EST_ODOM}", "--wheels", f"{ns}/wheels", "--vehicle-state", f"{ns}/vs",
                                 "--course", f"{ns}/course", "--seconds", "150", "--idle-exit", "2",
                                 "--summary", str(summary)],
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        got: dict[float, Odometry] = {}
        rclpy.init()
        node = rclpy.create_node("loc_test_feed")
        try:
            rel = QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE)
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            p_odom = node.create_publisher(Odometry, f"{ns}/gt", rel)
            p_w = node.create_publisher(WheelState, f"{ns}/wheels", rel)
            p_vs = node.create_publisher(VehicleState, f"{ns}/vs", rel)
            p_c = node.create_publisher(ConeArray, f"{ns}/cones", rel)
            p_course = node.create_publisher(String, f"{ns}/course", latched)
            node.create_subscription(Odometry, f"{ns}{EST_ODOM}",
                                     lambda m: got.__setitem__(round(m.header.stamp.sec + m.header.stamp.nanosec
                                                                     * 1e-9, 4), m), rel)
            p_course.publish(String(data=json.dumps(payload)))
            w0 = time.monotonic()                    # the node is up when it has matched our odometry topic
            while p_odom.get_subscription_count() == 0 or p_w.get_subscription_count() == 0:
                rclpy.spin_once(node, timeout_sec=0.05)
                self.assertLess(time.monotonic() - w0, 90.0, "the node did not subscribe")
            for f in frames:
                t, x, y, yaw, vx, vy, r, om, dl, thr, brk = f
                stamp = divmod(int(round(t * 1e9)), 1_000_000_000)
                w = WheelState()
                w.header.stamp.sec, w.header.stamp.nanosec = stamp
                w.angular_velocity_radps = [float(v) for v in om]
                w.steering_angle_rad = [dl, dl, 0.0, 0.0]
                p_w.publish(w)
                vs = VehicleState()
                vs.throttle_applied, vs.brake_applied = float(thr), float(brk)
                p_vs.publish(vs)
                if t in scans and len(scans[t]):
                    ca = ConeArray()
                    ca.header.stamp.sec, ca.header.stamp.nanosec = stamp
                    ca.cones = [Cone(position=_pt(dx, dy)) for dx, dy in scans[t]]
                    p_c.publish(ca)
                o = Odometry()
                o.header.stamp.sec, o.header.stamp.nanosec = stamp
                o.header.frame_id, o.child_frame_id = "map", "base_link"
                o.pose.pose.position.x, o.pose.pose.position.y = float(x), float(y)
                o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
                o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.angular.z = float(vx), float(vy), float(r)
                p_odom.publish(o)
                w1 = time.monotonic()                # pace: twice real time
                while time.monotonic() - w1 < 1.0 / 120.0:
                    rclpy.spin_once(node, timeout_sec=0.002)
            n_last, w1 = -1, time.monotonic()        # until the estimates stop coming
            while len(got) != n_last and time.monotonic() - w1 < 30.0:
                n_last = len(got)
                w2 = time.monotonic()
                while time.monotonic() - w2 < 1.0:
                    rclpy.spin_once(node, timeout_sec=0.02)
        finally:
            node.destroy_node()
            rclpy.shutdown()
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
            out, _ = proc.communicate(timeout=200)         # the node ends by itself (--idle-exit / --seconds)
        self.assertEqual(proc.returncode, 0, out)
        summ = json.loads(summary.read_text())
        summary.unlink()
        self.assertEqual(summ["domain"], self.DOMAIN)          # never the game's graph
        return [(f, got.get(round(f[0], 4))) for f in frames], summ

    def _check(self, pairs, summ, lat_max: float):
        run = [(f, m) for f, m in pairs if f[4] > 0.5]
        missing = sum(m is None for _, m in run)
        self.assertLess(missing, 0.02 * len(run), [round(f[0], 3) for f, m in run if m is None][:20])
        lat, dyaw, dvx = [], [], []
        for f, m in run:
            if m is None:
                continue
            self.assertEqual((m.header.frame_id, m.child_frame_id), ("map", "base_link"))
            c, s = math.cos(f[3]), math.sin(f[3])
            dx, dy = m.pose.pose.position.x - f[1], m.pose.pose.position.y - f[2]
            lat.append(-s * dx + c * dy)
            q = m.pose.pose.orientation
            dyaw.append(math.degrees(math.remainder(2 * math.atan2(q.z, q.w) - f[3], 2 * math.pi)))
            dvx.append(m.twist.twist.linear.x - f[4])
        self.assertLess(float(np.max(np.abs(lat))), lat_max)
        self.assertLess(float(np.sqrt(np.mean(np.square(dyaw)))), 0.2)
        self.assertLess(float(np.sqrt(np.mean(np.square(dvx)))), 0.15)
        self.assertEqual(summ["resets"], 1)                 # one run frame: the standing start

    def test_gnss_package(self):
        pairs, summ = self._run_node("gnss", "accel")
        self._check(pairs, summ, 0.08)
        self.assertGreater(summ["stats"]["gnss_used"], 50)

    def test_cone_package_with_course_payload(self):
        pairs, summ = self._run_node("cones", "accel")
        self._check(pairs, summ, 0.08)
        self.assertGreater(summ["stats"]["cone_used"], 100)


def _pt(x, y):
    from geometry_msgs.msg import Point
    return Point(x=float(x), y=float(y), z=0.0)


if __name__ == "__main__":
    unittest.main()
