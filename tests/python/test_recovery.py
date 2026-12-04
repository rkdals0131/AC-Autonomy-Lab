"""Recovery from a slide (apps/laplab/recovery.py, docs/10 section 15): the MPC with mpc_recover plans through and
out of it, the earlier MPC (mpc_recover 0) does not; normal Skidpad driving is the same. Synthetic plant and MPC model
(dynenv.default_params), synthetic KSAE skidpad (skidpad_std), the real-car MPC configuration (estimated state,
grip posterior, TC). Thresholds are the benchmark's physics bands (|beta - beta_ref| < 2 deg and the yaw-rate band,
held 0.5 s), the course rules (cones, DNF) and the 0.1 s solve deadline."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from mpc.ocp import acados_available  # noqa: E402


def run(scenario: str, ctrl: str) -> dict:
    import recovery as R
    # synthetic MPC model and plant: a model path that does not exist -> dynenv.default_params
    return R.run_one({"scenario": scenario, "ctrl": ctrl, "seed": 0, "plant": "", "model": "synthetic"})


@pytest.mark.slow
@unittest.skipUnless(acados_available(), "acados / acados_template not available")
class TestRecovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._env = os.environ.get("LAPLAB_MPC_MODEL")

    @classmethod
    def tearDownClass(cls):
        if cls._env is None:
            os.environ.pop("LAPLAB_MPC_MODEL", None)
        else:
            os.environ["LAPLAB_MPC_MODEL"] = cls._env

    def assert_recovered(self, r: dict, t_max: float) -> None:
        self.assertEqual(r["status"], "ok", r.get("reason"))
        self.assertFalse(r["spin"])
        self.assertIsNotNone(r["t_rec"], "never back inside the sideslip / yaw-rate bands")
        self.assertLessEqual(r["t_rec"], t_max)
        self.assertGreaterEqual(r["drove"].get("mpc", 0.0), 0.95, r["drove"])   # the MPC itself, not the trim
        self.assertLess(r["solve_ms_max"], 100.0)                                # the solve deadline

    def test_understeer_attitude(self):
        """Nose 10 deg out of the turn at the limit speed in the ring (front far past its peak slip): the old MPC
        leaves the lane; the new one is back in the bands within 1 s without a cone."""
        old, new = run("ring_beta-10", "mpc_old"), run("ring_beta-10", "mpc_new")
        self.assertTrue(old["status"] != "ok" or old["cones"] > 0 or old["t_rec"] is None, old)
        self.assert_recovered(new, 1.0)
        self.assertEqual(new["cones"], 0)
        self.assertLess(new["dev_max_m"], 0.75)       # inside the 3 m lane with the car's half width

    def test_oversteer_attitude(self):
        """Tail 15 deg out of the turn: the old MPC hands the slide to the trim driver and goes off course; the new
        one stays on the MPC, finishes the run and is back in the bands within the 5 s window."""
        old, new = run("ring_beta+15", "mpc_old"), run("ring_beta+15", "mpc_new")
        self.assertTrue(old["status"] != "ok" or old["t_rec"] is None, old)
        self.assert_recovered(new, 3.0)
        self.assertLessEqual(new["cones"], 2)

    def test_nominal_skidpad_unchanged(self):
        """No slide: the recovery parts never engage, the run is the same (record within 0.5 %, no cones)."""
        old, new = run("skid_nominal", "mpc_old"), run("skid_nominal", "mpc_new")
        for r in (old, new):
            self.assertEqual(r["status"], "ok", r.get("reason"))
            self.assertEqual(r["cones"], 0)
        self.assertAlmostEqual(new["record_s"], old["record_s"], delta=0.005 * old["record_s"])


if __name__ == "__main__":
    unittest.main()
