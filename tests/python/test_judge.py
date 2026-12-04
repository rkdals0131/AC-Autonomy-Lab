"""The event judge (apps/laplab/judge.py, docs/19): the officials' timing from ground truth only, for any driver.

1. A DynEnv closed loop (the driver + episode path drive.py runs) with its frames streamed through the judge: the
   judge's laps, cones, official record and stop check agree with the episode's own timer within one frame
   (Skidpad KSAE on the rule layout and, when installed, the surveyed ACL layout with its cone-lined exit lane;
   Acceleration on the rule layout).
2. The judge node as a process on its own ROS graph (domain 74, LOCALHOST, never the game's 43), armed over
   /ac/event/select and fed a hand-built manual-driving trajectory as ground-truth odometry: lap times against the
   trajectory's own geometry, a cone hit costs its penalty, a nose past the last exit-lane cone is a failed stop
   (DNF stop_fail; with stop_fail "penalty" a finished run with the stop penalty on its record), a teleport back to
   the start resets the run, the measure-off (event none) mid-run drops the run to idle without a log line, the AS
   node going to EMERGENCY mid-run and the platform's lease TIMEOUT each end the run DNF "emergency" within 0.5 s;
   every finished / DNF run is one line in the log. A judge that dies fails the test.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from driver import Obs, PathDriver, VehicleInfo, default_params  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402
from judge import EventJudge  # noqa: E402
from skidpad import SkidpadCourse, SkidpadGeometry  # noqa: E402

try:
    import rclpy  # noqa: F401
    from nav_msgs.msg import Odometry  # noqa: F401
    HAVE_ROS = True
except ImportError:
    HAVE_ROS = False

TRACKS = REPO / "tracks"
ACL = "acl_proving_ground-skidpad"
DOMAIN = 74


class Tap:
    """The episode's env, keeping every ground-truth frame it returns (what the game's GT topic would carry)."""

    def __init__(self, env):
        self.env, self.frames = env, []

    @property
    def vehicle(self):
        return self.env.vehicle

    def reset(self, *a):
        self.frames.append(self.env.reset(*a))
        return self.frames[-1]

    def step(self, cmd):
        self.frames.append(self.env.step(cmd))
        return self.frames[-1]

    def release(self):
        pass


@pytest.mark.slow
class JudgeAgreesWithTheEpisode(unittest.TestCase):
    def test_skidpad_ksae_and_accel_closed_loop(self):
        from accel import AccelCourse
        from dynenv import DynEnv
        layouts = ["skidpad_std"] + ([ACL] if (TRACKS / f"{ACL}.json").exists() else [])
        for tid in layouts:
            with self.subTest(track=tid):
                env = Tap(DynEnv())
                dt = env.env.model.dt
                geo = SkidpadGeometry.standard() if tid == "skidpad_std" else SkidpadGeometry.load(tid, TRACKS)
                c = SkidpadCourse(geo, env.vehicle, scoring="ksae")
                path = c.path(default_params())
                res = run_episode(env, PathDriver(path, env.vehicle, {**default_params(), "a_lat": 6.0}),
                                  c.make_timer(path), c.start_pose(path), EpisodeConfig(traj_hz=0))
                self.assertEqual(res["status"], "ok", res)
                judge = EventJudge(env.vehicle, TRACKS)
                judge.select({"event": "skidpad", "track": tid, "driver": "stack"})
                seen = [judge.phase]
                for o in env.frames:
                    if judge.update(o):
                        seen.append(judge.phase)
                self.assertEqual(seen, ["staging", "entry", "right_1", "right_2", "left_1", "left_2", "exit",
                                        "stopping", "finished"])
                self.assertEqual(len(judge.logged), 1)
                st = judge.logged[0]
                self.assertEqual((st["schema"], st["scoring"], st["dnf"]), ("laplab-event/1", "ksae", False))
                timed = [lap["t_s"] for lap in st["laps"] if lap["timed"]]
                self.assertEqual([lap["name"] for lap in st["laps"]], ["right_1", "right_2", "left_1", "left_2"])
                np.testing.assert_allclose(timed, res["lap_times"], atol=dt)
                self.assertEqual(st["cone_ids"], res["cones_hit"])
                self.assertAlmostEqual(st["official_s"], res["record_s"], delta=dt)
                self.assertAlmostEqual(st["official_s"], st["timed_sum_s"] + st["penalty_s"], places=3)
                sa = res["stop_area"]
                self.assertTrue(st["stop"]["standstill"])
                self.assertEqual(st["stop"]["in_area"], sa["in"])
                self.assertAlmostEqual(st["stop"]["nose_to_last_cone_m"], sa["nose_to_last_cone_m"], delta=0.3 * dt + 0.01)
                self.assertEqual(st["stop"]["area_source"], sa["source"])

        with self.subTest(track="accel_std"):
            env = Tap(DynEnv())
            dt = env.env.model.dt
            course = AccelCourse.standard(env.vehicle)
            path = course.path({})
            params = default_params()
            res = run_episode(env, course.make_driver(path, env.vehicle, params), course.make_timer(path),
                              course.start_pose(path), EpisodeConfig(traj_hz=0))
            self.assertEqual(res["status"], "ok", res)
            judge = EventJudge(env.vehicle, TRACKS)
            judge.select({"event": "acceleration", "track": "accel_std", "driver": "stack"})
            seen = [judge.phase]
            for o in env.frames:
                if judge.update(o):
                    seen.append(judge.phase)
            self.assertEqual(seen, ["staging", "run", "braking", "finished"])
            st = judge.logged[0]
            self.assertAlmostEqual(st["laps"][0]["t_s"], res["lap_times"][0], delta=dt)
            self.assertAlmostEqual(st["official_s"], res["cost"], delta=dt)
            self.assertEqual(st["cone_ids"], res["cones_hit"])
            self.assertTrue(st["stop"]["standstill"])


# ----------------------------------------------------------------------------------------------- manual driving
def synthetic_track(path: Path) -> tuple[SkidpadGeometry, np.ndarray]:
    """The rule layout as a track JSON (identity projection) without exit-lane cones (its stop line would be the
    fallback, 6 m past the finish marker at 15 m), and the game's cones (what the GT topic carries): the rings plus
    a cone-lined exit lane, pairs at +-1.5 m from 16 m to 25 m past the crossing, so the stop line is at 25 m."""
    std = SkidpadGeometry.standard()
    cones = [{"lat": float(y), "lng": float(x), "side": "ring"} for x, y in std.cones_xy]
    marks = {"M1": (0.0, -15.0), "M2": (0.0, 0.0), "M3": (18.25, 0.0), "M4": (-18.25, 0.0), "M5": (0.0, 15.0)}
    j = {"name": "judge test skidpad", "projection": {"lat0": 0.0, "lng0": 0.0, "mlat": 1.0, "mlng": 1.0},
         "cones": cones, "route_markers": [{"label": k, "lat": v[1], "lng": v[0]} for k, v in marks.items()]}
    path.write_text(json.dumps(j), encoding="utf-8")
    exit_lane = np.array([(s * 1.5, y) for y in (16.0, 19.0, 22.0, 25.0) for s in (-1, 1)])
    return SkidpadGeometry.load(path.stem, path.parent), np.vstack([std.cones_xy, exit_lane])


def drive(route, s_stop: float, t0: float, hz: float = 30.0, v_max: float = 8.0, a_acc: float = 3.0,
          a_dec: float = 4.0, lateral=None, until_s: float | None = None) -> list[Obs]:
    """A person's run along `route`: 0.5 s standing, accelerate, cruise, brake to a standstill at s_stop, stand
    1 s. lateral(s) -> offset to the left of the route (a swerve). until_s: stop the trajectory there (moving)."""
    dt, s, v, t, out = 1.0 / hz, 0.0, 0.0, t0, []

    def pose(s_, v_):
        x, y, yaw = route.pose_at(s_)
        if lateral is not None:
            d = lateral(s_)
            x, y = x - d * math.sin(yaw), y + d * math.cos(yaw)
        return Obs(t=t, x=x, y=y, yaw=yaw, vx=v_)

    for _ in range(int(0.5 * hz)):
        out.append(pose(0.0, 0.0))
        t += dt
    while True:
        v = min(v_max, v + a_acc * dt, math.sqrt(2.0 * a_dec * max(s_stop - s, 0.0)))
        s = min(s + v * dt, s_stop)
        out.append(pose(s, v if s < s_stop - 1e-6 else 0.0))
        t += dt
        if until_s is not None and s >= until_s:
            return out
        if s >= s_stop - 1e-6:
            break
    for _ in range(int(hz)):
        out.append(pose(s, 0.0))
        t += dt
    return out


def crossing_s(route, geo: SkidpadGeometry) -> list[float]:
    """Arc lengths where the route crosses the timing line forwards inside the gate (from the route's geometry)."""
    xy = np.asarray(route.xy, float)
    sig, tau = (xy - geo.crossing) @ geo.forward, (xy - geo.crossing) @ geo.u_gate
    out = []
    for i in range(len(xy) - 1):
        if sig[i] < 0.0 <= sig[i + 1]:
            f = -sig[i] / (sig[i + 1] - sig[i])
            if abs(tau[i] + f * (tau[i + 1] - tau[i])) <= 4.0:
                out.append(float(route.s[i] + f * (route.s[i + 1] - route.s[i])))
    return out


def odom_msg(o: Obs):
    from nav_msgs.msg import Odometry
    m = Odometry()
    m.header.frame_id = "world"
    m.header.stamp.sec, m.header.stamp.nanosec = divmod(int(round(o.t * 1e9)), 1_000_000_000)
    m.pose.pose.position.x, m.pose.pose.position.y = float(o.x), float(o.y)
    m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(0.5 * o.yaw), math.cos(0.5 * o.yaw)
    m.twist.twist.linear.x = float(o.vx)
    return m


@pytest.mark.slow
@unittest.skipIf(not HAVE_ROS, "needs the ROS environment (pixi)")
class JudgeNodeManualDriving(unittest.TestCase):
    def test_penalty_stop_check_teleport_measure_off_and_emergency(self):
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from ac_msgs.msg import AsState, Cone, ConeArray, DriveState
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String

        tmp = Path(tempfile.mkdtemp(prefix="judge_test_"))
        tid = "judge_skid"
        geo_file, gt_cones = synthetic_track(tmp / f"{tid}.json")
        self.assertEqual(SkidpadCourse(geo_file, VehicleInfo()).stop_area[2], "fallback")    # the file alone
        geo = dataclasses.replace(geo_file, cones_xy=gt_cones)
        veh = VehicleInfo()
        course = SkidpadCourse(geo, veh, scoring="ksae")
        route = course.path({"line": 0.0})
        a0, a1, src = course.stop_area
        self.assertEqual((src, round(a1, 3)), ("cones", 25.0))     # the game's cones: the end of the exit lane
        self.assertAlmostEqual(course.stop_along, a1 - veh.front_m)     # route.stop_s: the nose on the stop line
        cs = crossing_s(route, geo)
        self.assertEqual(len(cs), 5)
        v_max = 8.0
        laps_true = [(cs[2] - cs[1]) / v_max, (cs[4] - cs[3]) / v_max]

        # the cone to hit: the right ring's inner cone nearest the route in the middle of the 2nd right lap
        s_mid = 0.5 * (cs[1] + cs[2])
        xm, ym, _ = route.pose_at(s_mid)
        d_in = np.linalg.norm(geo.cones_xy - geo.c_right, axis=1)
        inner = np.nonzero(np.abs(d_in - geo.r_inner) < 0.05)[0]
        target = int(inner[np.argmin(np.hypot(geo.cones_xy[inner, 0] - xm, geo.cones_xy[inner, 1] - ym))])
        s_cone = float(route.project(float(geo.cones_xy[target, 0]), float(geo.cones_xy[target, 1]),
                                     int(np.searchsorted(route.s, s_mid))).s)

        def swerve(s):     # 1.0 m towards the ring's centre (right of a clockwise lap), raised cosine over +-2 m
            u = (s - s_cone) / 2.0
            return -1.0 * 0.5 * (1.0 + math.cos(math.pi * u)) if abs(u) < 1.0 else 0.0

        runs, t = {}, 10.0
        runs["clean"] = drive(route, route.stop_s - 1.0, t)                      # nose 1.0 m before the last cone
        t = runs["clean"][-1].t + 1.0
        runs["cone"] = drive(route, route.stop_s - 1.0, t, lateral=swerve)
        t = runs["cone"][-1].t + 1.0
        runs["overrun"] = drive(route, route.stop_s + 0.5, t)                   # nose 0.5 m past it
        t = runs["overrun"][-1].t + 1.0
        runs["measure_off"] = drive(route, route.stop_s - 1.0, t, until_s=s_mid)
        t = runs["measure_off"][-1].t + 1.0
        runs["teleport"] = drive(route, route.stop_s, t, until_s=0.5 * (cs[0] + cs[1]))   # put back mid right_1
        x0, y0, yaw0 = route.pose_at(0.0)
        t = runs["teleport"][-1].t + 1.0 / 30.0
        runs["teleport"] += [Obs(t=t + k / 30.0, x=x0, y=y0, yaw=yaw0, vx=0.0) for k in range(15)]
        for name in ("estop", "timeout"):
            t = runs[list(runs)[-1]][-1].t + 1.0
            runs[name] = drive(route, route.stop_s - 1.0, t, until_s=s_mid)
        t = runs["timeout"][-1].t + 1.0
        runs["overrun_penalty"] = drive(route, route.stop_s + 0.5, t)

        log_dir = tmp / "events"
        env = {**os.environ, "ROS_DOMAIN_ID": str(DOMAIN), "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
               "FASTDDS_BUILTIN_TRANSPORTS": "UDPv4"}
        self.assertNotEqual(env["ROS_DOMAIN_ID"], "43")
        judge_log = open(tmp / "judge.log", "w")        # EXT(OS): a full pipe would block the judge
        proc = subprocess.Popen([sys.executable, str(REPO / "apps" / "laplab" / "judge.py"), "--domain", str(DOMAIN),
                                 "--tracks-dir", str(tmp), "--log-dir", str(log_dir), "--runs", "7",
                                 "--seconds", "300"],
                                env=env, stdout=judge_log, stderr=subprocess.STDOUT, text=True)
        ctx = rclpy.Context()
        rclpy.init(context=ctx, domain_id=DOMAIN)
        node = rclpy.create_node("judge_test_feed", context=ctx)
        ex = rclpy.executors.SingleThreadedExecutor(context=ctx)
        ex.add_node(node)
        states: list[dict] = []
        try:
            self.assertEqual(node.context.get_domain_id(), DOMAIN)
            self.assertNotEqual(node.context.get_domain_id(), 43)
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            p_sel = node.create_publisher(String, "/ac/event/select", latched)       # as a UI would: latched
            p_odom = node.create_publisher(Odometry, "/ac/ground_truth/ego/odom",
                                           QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
            p_cones = node.create_publisher(ConeArray, "/ac/ground_truth/cones", latched)  # as the relay: latched
            p_as = node.create_publisher(AsState, "/ac/as/state", latched)
            p_ds = node.create_publisher(DriveState, "/ac/drive/state",
                                         QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
            cones_msg = ConeArray()
            for i, (x, y) in enumerate(gt_cones):
                c = Cone()
                c.id, c.position.x, c.position.y = i, float(x), float(y)
                cones_msg.cones.append(c)
            p_cones.publish(cones_msg)
            node.create_subscription(String, "/ac/event/state", lambda m: states.append(json.loads(m.data)),
                                     QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE,
                                                durability=DurabilityPolicy.TRANSIENT_LOCAL))
            w0 = time.monotonic()
            while (p_odom.get_subscription_count() == 0 or p_sel.get_subscription_count() == 0 or not states
                   or p_cones.get_subscription_count() == 0):
                ex.spin_once(timeout_sec=0.05)
                self.assertIsNone(proc.poll(), "the judge exited")
                self.assertLess(time.monotonic() - w0, 60.0, "the judge did not come up")
            sel = {"event": "skidpad", "track": tid, "driver": "manual"}
            p_sel.publish(String(data=json.dumps(sel)))

            def wait(cond, what, timeout=15.0):
                end = time.monotonic() + timeout
                while not cond():
                    ex.spin_once(timeout_sec=0.02)
                    self.assertIsNone(proc.poll(), f"the judge exited waiting for {what}")
                    self.assertLess(time.monotonic(), end, f"timed out waiting for {what}: last state "
                                    f"{ {k: states[-1].get(k) for k in ('phase', 'stamp', 'reason')} if states else None}")

            wait(lambda: states and states[-1]["phase"] == "staging" and states[-1]["track"] == tid
                 and states[-1]["cones_source"] == "gt", "staging on the game's cones")

            def feed(frames):
                for k in range(0, len(frames), 20):
                    for o in frames[k:k + 20]:
                        p_odom.publish(odom_msg(o))
                    last = frames[min(k + 20, len(frames)) - 1].t
                    wait(lambda: states[-1]["stamp"] is not None and states[-1]["stamp"] >= round(last, 4) - 1e-4,
                         f"the frame at {last:.2f}")

            def as_msg(state, reason=""):
                m = AsState()
                m.state, m.reason = state, reason
                return m

            def ds_msg(armed, reason):
                m = DriveState()
                m.armed, m.owner, m.epoch, m.disarm_reason = armed, "stack", 3, reason
                return m

            def signal(publish, what):
                n1 = len(states)
                t0 = time.monotonic()
                publish()
                wait(lambda: any(s["phase"] == "dnf" for s in states[n1:]), what, timeout=5.0)
                return time.monotonic() - t0, next(s for s in states[n1:] if s["phase"] == "dnf")

            p_as.publish(as_msg(3))
            ends, latency = {}, {}
            for name in ("clean", "cone", "overrun", "measure_off", "teleport", "estop", "timeout", "overrun_penalty"):
                n0 = len(states)
                if name == "overrun_penalty":
                    p_sel.publish(String(data=json.dumps({**sel, "stop_fail": "penalty", "stop_penalty_s": 2.0})))
                    wait(lambda: states[-1]["phase"] == "staging" and states[-1]["rules"]["stop_fail"] == "penalty",
                         "staging in penalty mode")
                if name == "timeout":
                    p_ds.publish(ds_msg(True, 0))
                feed(runs[name])
                if name in ("measure_off", "estop", "timeout"):
                    self.assertEqual(states[-1]["phase"], "right_2", name)
                if name == "measure_off":
                    p_sel.publish(String(data=json.dumps({"event": "none", "track": tid, "driver": "manual"})))
                    wait(lambda: states[-1]["phase"] == "idle", "idle after the measure-off")
                    ends[name] = states[-1]
                    p_sel.publish(String(data=json.dumps(sel)))
                    wait(lambda: states[-1]["phase"] == "staging", "staging again")
                elif name == "estop":
                    latency[name], ends[name] = signal(lambda: p_as.publish(as_msg(5, "emergency_stop")), "AS EMERGENCY")
                elif name == "timeout":
                    latency[name], ends[name] = signal(lambda: p_ds.publish(ds_msg(False, 1)), "lease TIMEOUT")
                else:
                    ends[name] = states[-1]
                phases = [s["phase"] for s in states[n0:]]
                if name == "clean":
                    order = ["staging", "entry", "right_1", "right_2", "left_1", "left_2", "exit", "stopping",
                             "finished"]
                    got = [p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]]
                    self.assertEqual([p for p in order if p in got], got)       # in the event's order
                    self.assertTrue({"right_2", "left_2", "exit", "finished"} <= set(got), got)
                if name not in ("teleport", "measure_off", "overrun_penalty"):
                    # put back at the start (a teleport): staging, a new run
                    x0, y0, yaw0 = route.pose_at(0.0)
                    tt = runs[name][-1].t + 0.5
                    feed([Obs(t=tt + k / 30.0, x=x0, y=y0, yaw=yaw0, vx=0.0) for k in range(10)])
                    self.assertEqual(states[-1]["phase"], "staging")
                    self.assertNotEqual(states[-1]["run_id"], ends[name]["run_id"])
            self.assertEqual(states[-1]["phase"], "finished")
            proc.wait(timeout=30)
        finally:
            node.destroy_node()
            rclpy.shutdown(context=ctx)
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)
            judge_log.close()
            out = (tmp / "judge.log").read_text(errors="replace")
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn(f"domain {DOMAIN}", out)

        clean, cone, over = ends["clean"], ends["cone"], ends["overrun"]
        # clean: the timed laps are the trajectory's 2nd laps on each ring, within one frame; no cones
        self.assertEqual((clean["phase"], clean["dnf"], clean["cones"]), ("finished", False, 0))
        np.testing.assert_allclose([lap["t_s"] for lap in clean["laps"] if lap["timed"]], laps_true, atol=1 / 30)
        self.assertAlmostEqual(clean["official_s"], sum(laps_true), delta=2 / 30)
        self.assertTrue(clean["stop"]["standstill"] and clean["stop"]["in_lane"])
        self.assertAlmostEqual(clean["stop"]["nose_to_last_cone_m"], 1.0, delta=0.02)
        self.assertEqual((clean["stop"]["area_source"], clean["stop"]["area_m"][1], clean["cones_source"]),
                         ("cones", 25.0, "gt"))
        # the swerve onto the inner ring: that cone (maybe a neighbour too) costs 0.125 s each
        self.assertEqual((cone["phase"], cone["dnf"]), ("finished", False))
        self.assertIn(target, cone["cone_ids"])
        self.assertIn(cone["cones"], (1, 2, 3))
        self.assertAlmostEqual(cone["penalty_s"], 0.125 * cone["cones"], places=6)
        self.assertAlmostEqual(cone["official_s"], cone["timed_sum_s"] + cone["penalty_s"], places=3)
        self.assertEqual((over["phase"], over["dnf"], over["reason"], over["reason_detail"]),
                         ("dnf", True, "stop_fail", "stop_past_last_cone"))
        self.assertEqual(over["rules"]["stop_fail"], "dnf")
        self.assertAlmostEqual(over["stop"]["nose_to_last_cone_m"], -0.5, delta=0.02)
        self.assertIsNone(over["official_s"])
        self.assertEqual(len([lap for lap in over["laps"] if lap["timed"]]), 2)
        pen = ends["overrun_penalty"]
        self.assertEqual((pen["phase"], pen["dnf"], pen["reason_detail"], pen["stop_penalty_s"]),
                         ("finished", False, "stop_past_last_cone", 2.0))
        self.assertAlmostEqual(pen["official_s"], pen["timed_sum_s"] + pen["penalty_s"] + 2.0, places=3)
        mo = ends["measure_off"]
        self.assertEqual((mo["phase"], mo["reason"], mo["event"]), ("idle", "measure_off", "none"))
        self.assertTrue(mo["discarded_run_id"])
        for name, cause, src in (("estop", "as_emergency", "/ac/as/state"), ("timeout", "lease_timeout", "/ac/drive/state")):
            e = ends[name]
            self.assertLessEqual(latency[name], 0.5, name)
            self.assertEqual((e["phase"], e["reason"], e["reason_detail"]), ("dnf", "emergency", cause))
            self.assertEqual((e["estop"]["cause"], e["estop"]["source"], e["estop"]["phase"]), (cause, src, "right_2"))
            self.assertIsNone(e["official_s"])
        self.assertEqual(ends["estop"]["estop"]["detail"], "emergency_stop")

        lines = [json.loads(x) for f in sorted(log_dir.glob("*.jsonl")) for x in f.read_text().splitlines()]
        self.assertEqual([(x["phase"], x["reason"], x["reason_detail"]) for x in lines],
                         [("finished", "", ""), ("finished", "", ""), ("dnf", "stop_fail", "stop_past_last_cone"),
                          ("dnf", "teleport", ""), ("dnf", "emergency", "as_emergency"),
                          ("dnf", "emergency", "lease_timeout"), ("finished", "", "stop_past_last_cone")])
        self.assertEqual(len({x["run_id"] for x in lines}), 7)
        self.assertNotIn(mo["discarded_run_id"], {x["run_id"] for x in lines})
        self.assertEqual(lines[4]["estop"]["cause"], "as_emergency")
        self.assertEqual(lines[3]["laps"], [])          # put back during right_1: nothing timed
        self.assertEqual(ends["teleport"]["phase"], "staging")
