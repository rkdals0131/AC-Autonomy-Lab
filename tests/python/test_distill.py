"""The distilled student (privileged distillation phase 1, docs/10 section 16): the exported ONNX student (contract
ac-drive-policy v4, real-car signals only) driving through the safety gate (policy/gate.py, the real-car MPC as its
reference) in DynEnv completes the nominal KSAE Skidpad without a cone and recovers the ring's understeer attitude
(ring_beta-10) on the synthetic test car and on the fitted car where its model file is present. The runs are the
recovery benchmark's (recovery.run_one, deterministic simulated solve timing); the thresholds are the benchmark's
physics bands (|beta - beta_ref| < 2 deg and the yaw-rate band held 0.5 s, no spin) and the course rules (cones,
DNF). The policy's inference must fit the 60 Hz frame with room for the estimator and the gate (p99 < 2 ms).

The model is trained outside the test suite (policy/distill.py, policy/train.py) and is never in git; without the
file the test skips and says where it looks."""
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
            self.assertEqual(r["status"], "ok", (name, r.get("reason")))      # a crash raises in map()
            self.assertEqual(r["cones"], 0, name)
            self.assertIn("gate", r, name)                                    # the student drove through the gate
            self.assertGreater(r["gate"]["policy_share"], 0.5, (name, r["gate"]))
            if r["job"][0] == "ring_beta-10":
                self.assertFalse(r["spin"], name)
                self.assertIsNotNone(r["t_rec"], f"{name}: never back inside the sideslip / yaw-rate bands")
                self.assertLess(r["dev_max_m"], 0.75, name)                  # inside the 3 m lane

    def test_inference_fits_the_frame(self):
        """The ONNX student itself on the CPU (one thread, as deployed): p99 of one inference well under the 16.7 ms
        frame, < 2 ms (the estimator, the observation and the gate's MPC share the frame)."""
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
