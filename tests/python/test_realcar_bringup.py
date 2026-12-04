"""Feature: the real-car stack runs on the contract topics only, without the game, under the autonomous-system state
machine (docs/16 sections 2.2 / 2.3, contract v2).

`realcar_bringup.py --mock` starts mock_ac + ac_relay on ROS_DOMAIN_ID 54 (set in-process: pixi's activation sets
the game's 43; the domain is checked from inside a node) with their own shared-memory names (never the game's), puts
the car at the skidpad start (as people would), and runs the stack as on the car: the AS node (as_state.py), the
course node (typed CourseEstimate) and drive.py --platform realcar --as-gate (MPC + st estimator on the proxy spec's
model, grip store, no teleport, no game lock). A sim car_bridge plays the car's AS signals and the operators: DSMS on,
a start-button press before any mission (must do nothing), the skidpad mission, the go once RTAD shows.

- mission: OFF -> CHECK -> READY (>= 5 s of check) -> DRIVING (the go) -> FINISHED; never armed and no throttle
  before the go; the skidpad finished with no cones, the course node's CourseEstimate (contract version, skidpad,
  the track's layout) driven, commands in range, closed loop, MPC drove; FINISHED at standstill, disarmed, latched;
  the stack nodes used contract topics only.
- res: a RES press while the car drives (> 6 m/s) -> EMERGENCY within 0.3 s, full brake + zero throttle within
  0.3 s and only that until the disarm, standstill within 6 s, EMERGENCY latched after the RES is released.
- heartbeat: the course node stopped while the car drives -> EMERGENCY (heartbeat:perception_course) within the
  heartbeat timeout + 0.5 s, the same braking.
Every other process must stay up (a crash fails the run). Takes a few minutes per run (real time). Skipped where the
ROS build has no AsState (an install from before contract v2) or the track / mock are missing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TRACK = "FSK-2026-Skidpad"


def _missing() -> str:
    try:
        from ac_msgs.msg import AsState  # noqa: F401
    except ImportError:
        return "ac_msgs without AsState (ROS build from before contract v2)"
    if not (REPO / "ros2" / "install" / "lib" / "ac_relay" / "mock_ac.exe").exists():
        return "no mock_ac build"
    if not (REPO / "tracks" / f"{TRACK}.json").exists():
        return f"no tracks/{TRACK}.json"
    return ""


def _run(test: unittest.TestCase, scenario: str, timeout_s: float = 420.0) -> tuple[dict, str, int]:
    sys.path.insert(0, str(REPO / "apps" / "laplab"))
    import realcar_bringup
    test.assertNotIn(realcar_bringup.MOCK_DOMAIN, ("43", "52"), "the mock run joins neither the game's nor 52")
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "report.json"
        env = {k: v for k, v in os.environ.items() if k not in ("AC_AUTONOMY_SHM_NAMESPACE", "ROS_DOMAIN_ID")}
        env["LAPLAB_GRIP_STORE"] = str(Path(tmp) / "grip_store.json")   # a fresh car day, not the game's store
        r = subprocess.run([sys.executable, str(REPO / "apps" / "laplab" / "realcar_bringup.py"),
                            "--mock", TRACK, "--vehicle", str(REPO / "docs" / "profiles" / "fs_spec_example.json"),
                            "--mission", "skidpad", "--scenario", scenario, "--episodes", "1",
                            "--record", f"test_realcar_bringup_{scenario}", "--out", tmp, "--report", str(report),
                            "--timeout-s", str(timeout_s)],
                           cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout_s + 300)
        test.assertTrue(report.exists(), r.stdout[-3000:] + r.stderr[-3000:])
        s = json.loads(report.read_text(encoding="utf-8"))
    test.assertEqual((s["ros_domain_id"], s["node_domain_id"]), ("54", 54))   # seen from inside a node
    return s, r.stdout[-5000:], r.returncode


@pytest.mark.slow
@unittest.skipIf(_missing(), _missing())
class TestRealcarBringup(unittest.TestCase):
    def test_skidpad_mission_through_the_as_states_on_the_mock(self):
        s, out, code = _run(self, "mission")
        failed = [k for k, ok in s["verdict"]["checks"].items() if not ok]
        self.assertEqual(failed, [], out)
        self.assertEqual(code, 0, out)
        ep = s["verdict"]["episodes"][0]
        self.assertEqual((ep["status"], ep["cones"]), ("ok", 0))
        self.assertGreater(ep["distance_m"], 100.0)             # entry + four laps of the 18.25 m circles
        a = s["as"]
        self.assertEqual(a["sequence"][-4:], ["CHECK", "READY", "DRIVING", "FINISHED"], out)
        self.assertGreaterEqual(a["check_s"], 5.0)              # KSAE art. 37 (2)
        self.assertEqual(s["graph"]["violations"], [])
        self.assertEqual(sorted(s["graph"]["nodes"]), ["as_supervisor", "laplab", "perception_course"])

    def test_emergency_while_driving_on_the_mock(self):
        for scenario, reason in (("res", "emergency_stop"), ("heartbeat", "heartbeat:perception_course")):
            with self.subTest(scenario=scenario):
                s, out, code = _run(self, scenario, timeout_s=300.0)
                failed = [k for k, ok in s["verdict"]["checks"].items() if not ok]
                self.assertEqual(failed, [], out)
                self.assertEqual(code, 0, out)
                a = s["as"]
                self.assertEqual(a["sequence"][-2:], ["DRIVING", "EMERGENCY"], out)
                self.assertEqual(a["emergency_reason"], reason)
                self.assertGreater(a["speed_at_trigger"], 1.0)


if __name__ == "__main__":
    unittest.main()
