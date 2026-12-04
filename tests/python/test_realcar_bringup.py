"""The real-car stack on the contract topics only, under the AS state machine: `realcar_bringup.py --mock` on ROS
domain 54 (dyn_platform.py, AS node, course node, drive.py --platform realcar --as-gate), a sim car_bridge as the car.

- mission: OFF -> CHECK -> READY -> DRIVING -> FINISHED, no throttle before the go, no cones, stop in the area, grip
  learned on the untimed lap, the KSAE record under the 70 %-grip plan.
- res: EMERGENCY and full brake within 0.3 s, standstill within 6 s, latched. heartbeat: a stopped course node ->
  EMERGENCY. load: LOAD_PROCS busy processes, same verdict, no lease expiry, commands within half the lease.
Every process stays up. Skipped without AsState in the ROS build or without the track.
"""
from __future__ import annotations

import contextlib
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
    if not (REPO / "tracks" / f"{TRACK}.json").exists():
        return f"no tracks/{TRACK}.json"
    return ""


LOAD_PROCS = 4      # busy processes for the load scenario (the dev PC's usual batch-work budget)


@contextlib.contextmanager
def _cpu_load(n: int):
    """n busy-loop processes at normal priority for the duration of the block (stopped and reaped after it)."""
    ps = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(n)]
    try:
        yield
    finally:
        for p in ps:
            p.terminate()
        for p in ps:
            p.wait(timeout=10)


def _run(test: unittest.TestCase, scenario: str, timeout_s: float = 420.0, record: str = "",
         extra: tuple = ()) -> tuple[dict, str, int]:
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
                            "--record", record or f"test_realcar_bringup_{scenario}", "--out", tmp, "--report", str(report),
                            "--timeout-s", str(timeout_s), *extra],
                           cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout_s + 300)
        test.assertTrue(report.exists(), r.stdout[-3000:] + r.stderr[-3000:])
        s = json.loads(report.read_text(encoding="utf-8"))
    dom = realcar_bringup.MOCK_DOMAIN
    test.assertEqual((s["ros_domain_id"], s["node_domain_id"]), (dom, int(dom)))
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
        # the stop: whole car inside the stop area (also a verdict check), at standstill before FINISHED
        self.assertTrue(ep["stopped"] and ep["stop_area"]["in"], ep.get("stop_area"))
        # the record against the 70 %-grip baseline on the layout's lane-centre circle
        import math
        import numpy as np
        sys.path.insert(0, str(REPO / "apps" / "laplab"))
        from driver import VehicleInfo
        from mpc import driver as D, model_st
        from skidpad import SkidpadCourse, SkidpadGeometry
        st, _, lim = D.model_bundle(nominal=s["files"]["model"], limit_models=[])
        r = SkidpadCourse(SkidpadGeometry.load(TRACK, REPO / "tracks"), VehicleInfo(), scoring="ksae").radius(0.0)
        v = 10.0
        for _ in range(40):
            v = math.sqrt(0.7 * model_st.steady_ay_max(st, v, lim["apk_f"], lim["apk_r"], 1.0) * r)
        base70 = 2 * 2 * math.pi * r / v
        self.assertEqual(len(ep["lap_times"]), 2)
        self.assertAlmostEqual(ep["record_s"], sum(ep["lap_times"]), places=3)
        self.assertLess(ep["record_s"], 0.93 * base70, (ep["record_s"], base70))
        # the grip was learned before the timed laps: sd at the 2nd crossing of the timing line (GT frames)
        z = np.load(REPO / "bridge" / "recordings" / "frames" / "test_realcar_bringup_mission" / "ep0000.npz")
        geo = SkidpadGeometry.load(TRACK, REPO / "tracks")
        sig = (z["true"][:, :2] - geo.crossing) @ geo.forward
        cr = np.flatnonzero((sig[:-1] < 0) & (sig[1:] >= 0)) + 1
        self.assertGreaterEqual(len(cr), 5)
        self.assertLessEqual(float(z["log__mu_sd"][cr[1]]), 0.05)

    def test_skidpad_mission_keeps_the_lease_under_cpu_load(self):
        with _cpu_load(LOAD_PROCS):
            s, out, code = _run(self, "mission", record="test_realcar_bringup_load")
        from contract import COMMAND_LEASE_S
        failed = [k for k, ok in s["verdict"]["checks"].items() if not ok]
        self.assertEqual(failed, [], out)                       # processes up, stopped_in_area, AS order, ...
        self.assertEqual(code, 0, out)
        self.assertEqual(s["as"]["sequence"][-2:], ["DRIVING", "FINISHED"], out)
        self.assertEqual(s["platform_stats"]["lease_timeouts"], 0, s["platform_stats"])
        ep = s["verdict"]["episodes"][0]
        self.assertTrue(ep["stopped"] and ep["stop_area"]["in"], ep.get("stop_area"))
        g = ep["cmd_gaps"]
        self.assertGreater(g["n"], 1000, g)                     # the whole mission was driven by commands
        self.assertLess(g["max_ms"], 0.5 * COMMAND_LEASE_S * 1e3, g)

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
