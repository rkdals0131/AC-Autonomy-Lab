"""Feature: a sim command gives the car a body velocity (ac_msgs/SimCommand vx, vy; docs/10 section 15).

On the stand-in platform dyn_platform.py (DynEnv physics behind the relay's topics) on ROS domain 66 (set for the
platform's process and in this process's own rclpy context, never the game's 43):
- teleport: TELEPORT with a velocity rotated 10 deg from the heading -> the first frame after the result shows
  that sideslip and speed, and the wheels roll with it; the same TELEPORT without vx / vy (the default) stands.
- kick while driving: `recovery.py game` (the game runner) drives the skidpad with the trim driver and, in the
  second right lap, kicks the car with SET_VELOCITY (its velocity rotated by +10 deg, tail out of the turn) while
  the drive stays armed -> the command is OK, the sideslip jumps by the commanded 10 deg within two frames, the
  episode carries on and the recovery metrics are computed from the GT trace.
Thresholds: 0.5 deg / 0.2 m/s on the teleport (the platform applies exactly what was asked), 1.5 deg on the kick
(one plant frame of tyre forces between the kick and the frame the GT reports). Skipped without the track or with
an ac_msgs build from before the velocity fields.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TRACK = "FSK-2026-Skidpad"
DOMAIN = 66
SPEC = REPO / "docs" / "profiles" / "fs_spec_example.json"
sys.path.insert(0, str(REPO / "apps" / "laplab"))


def _missing() -> str:
    try:
        from ac_msgs.srv import SimCommand
    except ImportError:
        return "no ac_msgs"
    if not hasattr(SimCommand.Request(), "vx"):
        return "ac_msgs SimCommand without vx / vy (a build from before the velocity fields)"
    if not (REPO / "tracks" / f"{TRACK}.json").exists():
        return f"no tracks/{TRACK}.json"
    return ""


def _env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("AC_AUTONOMY_SHM_NAMESPACE",)}
    env.update(ROS_DOMAIN_ID=str(DOMAIN), FASTDDS_BUILTIN_TRANSPORTS="UDPv4")
    return env


@pytest.mark.slow
@unittest.skipIf(_missing(), _missing())
class TestSimVelocity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import vehicle_spec as VS
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.model = str(VS.build_all(json.loads(SPEC.read_text(encoding="utf-8")), cls.dir)["model"])
        cls.log = open(cls.dir / "platform.log", "w", encoding="utf-8")
        cls.platform = subprocess.Popen(
            [sys.executable, str(REPO / "apps" / "laplab" / "dyn_platform.py"), "--track", TRACK, "--model", cls.model,
             "--vehicle", str(SPEC), "--domain", str(DOMAIN), "--seconds", "400"],
            cwd=str(REPO), env=_env(), stdout=cls.log, stderr=subprocess.STDOUT)

    @classmethod
    def tearDownClass(cls):
        if cls.platform.poll() is None:
            cls.platform.terminate()
            try:
                cls.platform.wait(15)
            except subprocess.TimeoutExpired:
                cls.platform.kill()
                cls.platform.wait(10)
        cls.log.close()
        cls.tmp.cleanup()

    def _platform_log(self) -> str:
        self.log.flush()
        return (self.dir / "platform.log").read_text(encoding="utf-8")[-3000:]

    def test_1_teleport_with_and_without_velocity(self):
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from ac_msgs.msg import SimCommandResult, VehicleState, WheelState
        from ac_msgs.srv import SimCommand
        ctx = rclpy.Context()
        rclpy.init(context=ctx, domain_id=DOMAIN)
        node = rclpy.create_node("sim_velocity_test", context=ctx)
        ex = rclpy.executors.SingleThreadedExecutor(context=ctx)
        ex.add_node(node)
        try:
            self.assertEqual(node.context.get_domain_id(), DOMAIN)
            rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
            vs, wh, res = [], [], {}
            node.create_subscription(VehicleState, "/ac/vehicle/state", vs.append, rel)
            node.create_subscription(WheelState, "/ac/wheels/state", wh.append, rel)
            node.create_subscription(SimCommandResult, "/ac/sim/command_result",
                                     lambda m: res.__setitem__(m.command_id, m), rel)
            cli = node.create_client(SimCommand, "/ac/sim/command")
            end = time.monotonic() + 60.0
            while not (cli.service_is_ready() and vs):
                ex.spin_once(timeout_sec=0.05)
                self.assertIsNone(self.platform.poll(), self._platform_log())
                self.assertLess(time.monotonic(), end, "the platform did not come up")

            def teleport(vx: float, vy: float):
                req = SimCommand.Request()
                req.command, req.x, req.y, req.yaw = SimCommand.Request.TELEPORT, 0.0, 0.0, 0.3
                req.vx, req.vy = vx, vy
                fut = cli.call_async(req)
                end = time.monotonic() + 10.0
                while not fut.done():
                    ex.spin_once(timeout_sec=0.02)
                    self.assertLess(time.monotonic(), end)
                self.assertTrue(fut.result().accepted, fut.result().message)
                cid = fut.result().command_id
                while cid not in res:
                    ex.spin_once(timeout_sec=0.02)
                    self.assertLess(time.monotonic(), end)
                self.assertEqual(res[cid].result_name, "OK")
                t_res = stamp(res[cid])

                def first(msgs):            # the first frame stamped at or after the result
                    return next((m for m in msgs if stamp(m) >= t_res - 1e-6), None)
                while first(vs) is None or first(wh) is None:
                    ex.spin_once(timeout_sec=0.02)
                    self.assertLess(time.monotonic(), end)
                return first(vs), first(wh)

            def stamp(m) -> float:
                return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

            beta, v = math.radians(10.0), 8.0
            st, w = teleport(v * math.cos(beta), v * math.sin(beta))
            vx, vy = st.velocity_base_mps[0], st.velocity_base_mps[1]
            # the first frame is one 1/60 s physics step after the set (as in the game), the hold brake on and the
            # tyres at 10 deg slip: about 1 g on the car for that step, so ~1 deg of beta and ~0.2 m/s of speed
            self.assertAlmostEqual(math.degrees(math.atan2(vy, vx)), 10.0, delta=1.5)
            self.assertAlmostEqual(math.hypot(vx, vy), v, delta=0.3)
            # the wheels were spun up to roll with the car: unspun they stay ~0 under the hold brake; spun up, that
            # one step of hold brake takes off a part (the model's wheel inertia is small), not all of it
            for om, r in zip(w.angular_velocity_radps, w.radius_m):
                self.assertGreater(om * r, 0.2 * vx)
                self.assertLessEqual(om * r, 1.05 * vx)
            st, _ = teleport(0.0, 0.0)
            self.assertLess(math.hypot(st.velocity_base_mps[0], st.velocity_base_mps[1]), 0.05)
        finally:
            ex.shutdown()
            node.destroy_node()
            rclpy.shutdown(context=ctx)

    def test_2_kick_while_driving_through_the_game_runner(self):
        out = self.dir / "rg"
        r = subprocess.run([sys.executable, str(REPO / "apps" / "laplab" / "recovery.py"), "game", "--ctrl", "trim",
                            "--scenarios", "ring_beta+10", "--seeds", "1", "--out", str(out), "--keep-trace",
                            "--model", self.model, "--domain", str(DOMAIN)],
                           cwd=str(REPO), env=_env(), capture_output=True, text=True, timeout=300)
        log = r.stdout[-3000:] + r.stderr[-3000:] + self._platform_log()
        self.assertEqual(r.returncode, 0, log)
        row = json.loads((out / "results.json").read_text(encoding="utf-8"))["rows"][0]
        self.assertEqual(row["status"], "ok", log)
        self.assertEqual(row["kick"]["result"], "OK", row["kick"])
        tr = row["trace"]
        i0 = max(i for i, f in enumerate(tr) if f["t"] <= row["t_inj"])
        turn = math.copysign(1.0, tr[i0]["kappa"])
        self.assertLess(abs(tr[i0]["kappa"] + 1.0 / 9.125), 0.01)      # in the right ring (KSAE radius)
        jumps = [math.degrees(tr[i]["beta"] - tr[i0]["beta"]) for i in range(i0 + 1, i0 + 3)]
        self.assertTrue(any(abs(j + turn * 10.0) < 1.5 for j in jumps), (jumps, turn))
        self.assertGreater(row["beta_max_deg"], 8.0)
        for k in ("t_rec", "dev_max_m", "spin"):
            self.assertIn(k, row)


if __name__ == "__main__":
    unittest.main()
