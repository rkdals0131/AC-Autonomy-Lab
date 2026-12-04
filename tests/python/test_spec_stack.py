"""Feature: one command from a vehicle spec to the stack's files and its acceptance (docs/15 section 9).

Runs `spec_stack.py` on the proxy spec (docs/profiles/fs_spec_example.json, invented numbers) with a small DR set:
it must build the DynEnv model, the DR models, the MPC config, the actuator profile and the sensor fragment, pass
Accel and Skidpad (KSAE) in DynEnv with the MPC (grip store, k = 1.5) on the nominal and every DR plant with no
DNF and no cones, and write the Korean report with the policy retraining recipe. Takes a few minutes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


class TestSpecStack(unittest.TestCase):
    @pytest.mark.slow
    def test_proxy_spec_builds_and_passes_accel_and_skidpad(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            r = subprocess.run([sys.executable, str(REPO / "apps" / "laplab" / "spec_stack.py"),
                                str(REPO / "docs" / "profiles" / "fs_spec_example.json"), "-o", str(out),
                                "--dr", "2", "--runs", "1", "--workers", "4"],
                               cwd=str(REPO), capture_output=True, text=True, timeout=1800)
            msg = r.stdout[-4000:] + r.stderr[-4000:]
            acc = json.loads((out / "acceptance.json").read_text(encoding="utf-8"))
            summ, files = acc["summary"], acc["files"]
            for ev in ("accel", "skidpad"):
                self.assertEqual(summ[ev]["runs"], 3, msg)                 # nominal + 2 DR plants
                self.assertEqual((summ[ev]["dnf"], summ[ev]["cones"]), (0, 0), msg)
                self.assertGreater(summ[ev]["time_min"], 0.0)
            self.assertEqual(r.returncode, 0, msg)
            for k in ("model", "mpc", "profile", "sensors", "report"):
                self.assertTrue(Path(files[k]).exists(), k)
            self.assertEqual(len(files["dr"]), 2)
            veh = json.loads(Path(files["sensors"]).read_text(encoding="utf-8"))["vehicle"]
            self.assertGreater(veh["steer_lock_deg"], veh["max_wheel_steer_deg"])   # hand-wheel = road-wheel x ratio
            report = (out / "report.md").read_text(encoding="utf-8")
            self.assertIn("판정: **합격**", report)
            self.assertIn("policy/dagger.py", report)          # the retraining recipe, not a retrained policy


if __name__ == "__main__":
    unittest.main()
