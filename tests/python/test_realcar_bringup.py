"""Feature: the real-car stack runs on the contract topics only, without the game (docs/16 section 2.2).

`realcar_bringup.py --mock` starts mock_ac + ac_relay on ROS_DOMAIN_ID 52 (set in-process: pixi's activation
sets the game's 43) with their own shared-memory names (never the game's), puts the car at the skidpad start (as people would), and runs the stack as on the car:
the course node (typed CourseEstimate) and drive.py --platform realcar (MPC + st estimator on the proxy spec's
model, grip store, no teleport, no game lock). Its verdict is what is asserted here: every process stayed up and
the drive exited 0; the skidpad was finished with no cones; the course node's CourseEstimate seen on the topic has
the contract version, the skidpad kind and matches the track's layout; the driver's feed received it; the commands
on /ac/drive/command stayed in range and the car drove the course (closed loop); the stack nodes used contract
topics only. Takes a few minutes (real time). Skipped where the ROS build has no CourseEstimate (an install from
before contract v1) or the track / mock are missing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TRACK = "FSK-2026-Skidpad"


def _missing() -> str:
    try:
        from ac_msgs.msg import CourseEstimate  # noqa: F401
    except ImportError:
        return "ac_msgs without CourseEstimate (ROS build from before contract v1)"
    if not (REPO / "ros2" / "install" / "lib" / "ac_relay" / "mock_ac.exe").exists():
        return "no mock_ac build"
    if not (REPO / "tracks" / f"{TRACK}.json").exists():
        return f"no tracks/{TRACK}.json"
    return ""


@unittest.skipIf(_missing(), _missing())
class TestRealcarBringup(unittest.TestCase):
    def test_skidpad_on_the_mock_with_contract_topics_only(self):
        sys.path.insert(0, str(REPO / "apps" / "laplab"))
        import realcar_bringup
        self.assertNotEqual(realcar_bringup.MOCK_DOMAIN, "43", "the mock run must never join the game's domain")
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            env = {k: v for k, v in os.environ.items() if k not in ("AC_AUTONOMY_SHM_NAMESPACE", "ROS_DOMAIN_ID")}
            env["LAPLAB_GRIP_STORE"] = str(Path(tmp) / "grip_store.json")   # a fresh car day, not the game's store
            r = subprocess.run([sys.executable, str(REPO / "apps" / "laplab" / "realcar_bringup.py"),
                                "--mock", TRACK, "--vehicle", str(REPO / "docs" / "profiles" / "fs_spec_example.json"),
                                "--event", "skidpad:skidpad_std:ksae", "--episodes", "1",
                                "--record", "test_realcar_bringup", "--out", tmp, "--report", str(report),
                                "--timeout-s", "420"],
                               cwd=str(REPO), env=env, capture_output=True, text=True, timeout=900)
            self.assertTrue(report.exists(), r.stdout[-3000:] + r.stderr[-3000:])
            s = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual((s["ros_domain_id"], s["node_domain_id"]), ("52", 52))   # seen from inside a node
        failed = [k for k, ok in s["verdict"]["checks"].items() if not ok]
        self.assertEqual(failed, [], r.stdout[-4000:])
        self.assertEqual(r.returncode, 0, r.stdout[-4000:])
        ep = s["verdict"]["episodes"][0]
        self.assertEqual((ep["status"], ep["cones"]), ("ok", 0))
        self.assertGreater(ep["distance_m"], 100.0)             # entry + four laps of the 18.25 m circles
        self.assertEqual(s["graph"]["violations"], [])
        self.assertEqual(sorted(s["graph"]["nodes"]), ["laplab", "perception_course"])


if __name__ == "__main__":
    unittest.main()
