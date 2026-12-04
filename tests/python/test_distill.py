"""The exported ONNX student under the safety gate (real-car MPC as reference) in the deterministic recovery
benchmark: nominal KSAE Skidpad without a cone and back inside the sideslip / yaw-rate bands after ring_beta-10, on
the synthetic car and the fitted car when its file is present; inference p99 under 2 ms. Skips without the model."""
from __future__ import annotations

import os
import sys
import time
import unittest
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from mpc.ocp import acados_available  # noqa: E402

STUDENT = Path(os.environ.get("LAPLAB_DISTILL_ONNX", REPO / "bridge" / "recordings" / "models" / "p2" / "p2_student.onnx"))


def fitted_model() -> str | None:
    from mpc.driver import DEFAULT_MODEL, MODELS_DIR
    p = MODELS_DIR / DEFAULT_MODEL
    return str(p) if p.exists() else None


def _run(job: tuple) -> dict:
    import recovery as R
    scenario, car = job
    model = "" if car == "synthetic" else car
    r = R.run_one({"scenario": scenario, "ctrl": "student", "seed": 0, "plant": model, "model": model,
                   "cand_model": str(STUDENT)})
    return {**r, "job": job}


@pytest.mark.slow
@unittest.skipUnless(acados_available(), "acados / acados_template not available")
@unittest.skipUnless(STUDENT.exists(), f"no distilled student at {STUDENT} (train it: policy/distill.py, docs/10 16)")
class TestDistilledStudent(unittest.TestCase):
    def test_gated_student_skidpad_and_understeer_recovery(self):
        from lowprio import low_priority_pool
        cars = ["synthetic"] + ([fitted_model()] if fitted_model() else [])
        jobs = [(sc, car) for car in cars for sc in ("skid_nominal", "ring_beta-10")]
        with low_priority_pool(4) as ex:
            rows = list(ex.map(_run, jobs))
        for r in rows:
            name = f"{r['job'][0]} {Path(r['job'][1]).stem}"
            self.assertEqual(r["status"], "ok", (name, r.get("reason")))
            self.assertEqual(r["cones"], 0, name)
            self.assertIn("gate", r, name)
            self.assertGreater(r["gate"]["policy_share"], 0.5, (name, r["gate"]))
            if r["job"][0] == "ring_beta-10":
                self.assertFalse(r["spin"], name)
                self.assertIsNotNone(r["t_rec"], f"{name}: never back inside the sideslip / yaw-rate bands")
                self.assertLess(r["dev_max_m"], 0.75, name)                  # EXT(KSAE rules): 3 m lane, car half width

    def test_inference_fits_the_frame(self):
        import numpy as np
        from policy import contract as C
        from policy.driver import make_session
        sess = make_session(STUDENT)
        meta = C.check_metadata(dict(sess.get_modelmeta().custom_metadata_map))
        self.assertEqual(C.version_of(meta), 4)
        x = np.zeros((1, C.obs_size(4)), np.float32)
        x[0, 0] = 10.0
        ts = []
        for _ in range(600):
            t0 = time.perf_counter()
            sess.run([C.ONNX_ACT], {C.ONNX_OBS: x})
            ts.append(time.perf_counter() - t0)
        self.assertLess(float(np.percentile(ts[100:], 99)) * 1e3, 2.0)


if __name__ == "__main__":
    unittest.main()
