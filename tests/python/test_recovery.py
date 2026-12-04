"""Recovery from a slide (apps/laplab/recovery.py, docs/10 section 15): the MPC with mpc_recover plans through and
out of it, the earlier MPC (mpc_recover 0) does not; normal Skidpad driving is the same. Synthetic plant and MPC model
(dynenv.default_params), synthetic KSAE skidpad (skidpad_std), the real-car MPC configuration (estimated state,
grip posterior, TC). Thresholds are the benchmark's physics bands (|beta - beta_ref| < 2 deg and the yaw-rate band,
held 0.5 s), the course rules (cones, DNF) and the 0.1 s solve deadline (on the simulated latency). The benchmark's
MPC runs with simulated solve timing (mpc_sim_timing): a run is a function of the scenario and the seed, not of the
machine's load or of the runs a worker process did before (docs/10 section 15.10); test_benchmark_deterministic
checks that."""
from __future__ import annotations

import os
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from mpc.ocp import acados_available  # noqa: E402


def run(scenario: str, ctrl: str, seed: int = 0, car: str = "synthetic", keep_trace: bool = False) -> dict:
    import recovery as R
    # synthetic MPC model and plant: a model path that does not exist -> dynenv.default_params; else the fitted
    # model file is both the plant and the MPC's model (the benchmark's default)
    plant = "" if car == "synthetic" else car
    return R.run_one({"scenario": scenario, "ctrl": ctrl, "seed": seed, "plant": plant, "model": car,
                      "keep_trace": keep_trace})


def _run_job(job: tuple) -> dict:
    r = run(*job)
    return {**r, "job": job, "blas_env": os.environ.get("MKL_NUM_THREADS")}


def fitted_model() -> str | None:
    """The fitted DynEnv model the benchmark drives by default (bridge/recordings, this PC only), or None."""
    from mpc.driver import DEFAULT_MODEL, MODELS_DIR
    p = MODELS_DIR / DEFAULT_MODEL
    return str(p) if p.exists() else None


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
        self.assert_in_time(r)

    def assert_in_time(self, r: dict) -> None:
        """The solve deadline on the benchmark's simulated latency (what its budget / deadline checks read), and no
        missed deadline at all (simulated, or a call that never came back). The wall time of a solve on a loaded
        machine is not a property of the run; the oval test of test_mpc checks it against the watchdog deadline."""
        self.assertLess(r["solve_ms_sim_max"], 100.0, r.get("solve_ms_max"))
        self.assertEqual(r["hangs"], 0, r.get("solve_ms_max"))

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

    def test_ring_throttle_no_regression(self):
        """Power-on understeer in the ring (the plant's throttle held at 1 for 0.25 s; on this 4WD car the front
        slides), seeds 0-2, on the synthetic car and on the fitted car where its model file is present: the recovery
        MPC is not worse than the earlier MPC - as many runs recovered (bands held 0.5 s, no spin), no more cones
        on the seeds the earlier MPC finished, no DNF where the earlier MPC had none, and its largest deviation from the path within 5 cm of the earlier's
        (the runs are deterministic: the margin is for the two controllers' different paths, not noise)."""
        from lowprio import low_priority_pool
        cars = ["synthetic"] + ([fitted_model()] if fitted_model() else [])
        jobs = [("ring_throttle", c, k, car) for car in cars for c in ("mpc_old", "mpc_new") for k in range(3)]
        with low_priority_pool(4) as ex:
            rows = list(ex.map(_run_job, jobs))
        for r in rows:
            self.assertNotEqual(r.get("status"), "crash", r)
            self.assertIn(r.get("status"), ("ok", "dnf"), r)
        for car in cars:
            old = [r for r in rows if r["job"][3] == car and r["job"][1] == "mpc_old"]
            new = [r for r in rows if r["job"][3] == car and r["job"][1] == "mpc_new"]

            def rec(rs):
                return sum(r["t_rec"] is not None and not r["spin"] for r in rs)
            name = Path(car).stem
            self.assertGreaterEqual(rec(new), rec(old), (name, [r["t_rec"] for r in old], [r["t_rec"] for r in new]))
            # cones over the seeds the earlier MPC finished: a DNF ends the run, and its cone count with it
            fin = {r["job"][2] for r in old if r["status"] == "ok"}
            self.assertLessEqual(sum(r["cones"] for r in new if r["job"][2] in fin),
                                 sum(r["cones"] for r in old if r["job"][2] in fin), (name, sorted(fin)))
            self.assertLessEqual(sum(r["status"] != "ok" for r in new), sum(r["status"] != "ok" for r in old), name)
            self.assertLessEqual(max(r["dev_max_m"] for r in new), max(r["dev_max_m"] for r in old) + 0.05, name)
            for r in new:
                self.assert_in_time(r)

    def test_benchmark_deterministic(self):
        """The same scenario and seed give the same run (the whole GT trace) in a fresh worker and in one that
        drove other scenarios before (the solver memory of a pool worker, the wall clock of a loaded machine), and
        whatever BLAS thread count the worker inherits: the fresh one gets OMP/MKL_NUM_THREADS=1 as the full suite's
        pytest process passes on once lidar_deskew / perception_node were imported, the other one not (numpy's MKL
        gave another trace with another thread count; docs/10 section 15.10)."""
        from lowprio import low_priority_pool
        with low_priority_pool(1) as ex1, low_priority_pool(1) as ex2:
            with _blas_env("1"):          # a worker process is spawned at its pool's first submit, with this env
                fresh = ex1.submit(_run_job, ("ring_throttle", "mpc_new", 1, "synthetic", True))
            with _blas_env(None):
                after = ex2.submit(_seq_job, [("ring_beta-10", "mpc_new", 0), ("skid_nominal", "mpc_old", 0),
                                              ("ring_throttle", "mpc_new", 1, "synthetic", True)])
            a, b = fresh.result(), after.result()
        self.assertEqual((a["blas_env"], b["blas_env"]), ("1", None))
        self.assertEqual(a["status"], "ok", a.get("reason"))
        self.assertGreater(len(a["trace"]), 300)
        ta = [(f["t"], f["vx"], f["beta"], f["r"], f["n"]) for f in a["trace"]]
        tb = [(f["t"], f["vx"], f["beta"], f["r"], f["n"]) for f in b["trace"]]
        self.assertEqual(ta, tb)

    def test_nominal_skidpad_unchanged(self):
        """No slide: the recovery parts never engage, the run is the same (record within 0.5 %, no cones)."""
        old, new = run("skid_nominal", "mpc_old"), run("skid_nominal", "mpc_new")
        for r in (old, new):
            self.assertEqual(r["status"], "ok", r.get("reason"))
            self.assertEqual(r["cones"], 0)
        self.assertAlmostEqual(new["record_s"], old["record_s"], delta=0.005 * old["record_s"])


def _seq_job(jobs: list) -> dict:
    """Runs the jobs one after the other in this worker; returns the last run."""
    out = None
    for j in jobs:
        out = run(*j)
    return {**out, "blas_env": os.environ.get("MKL_NUM_THREADS")}


_BLAS_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


@contextmanager
def _blas_env(value: str | None):
    """This process's BLAS thread-count variables set to value (None: unset) inside the block, then restored."""
    def put(env: dict) -> None:
        for k, v in env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    old = {k: os.environ.get(k) for k in _BLAS_ENV}
    try:
        put(dict.fromkeys(_BLAS_ENV, value))
        yield
    finally:
        put(old)


if __name__ == "__main__":
    unittest.main()
