"""apps/laplab estimator.py (+ its bench / noise hooks): synthetic only (DynEnv default_params, skidpad_std)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import bench  # noqa: E402
from courses import make_course  # noqa: E402
from driver import Command, default_params  # noqa: E402
from dynenv import DynEnv, default_params as dyn_defaults  # noqa: E402
from estimator import (EstimatedDriver, EstimatorConfig, StateEstimator, estimator_config,  # noqa: E402
                       prediction_errors, record_run, single_track_slip)
from noise import LocNoise, NoisyEnv  # noqa: E402


def manoeuvre(n: int) -> Command:
    """Accelerate, then a slalom-like steering sine with partial throttle (exercises yaw dynamics and pedals)."""
    if n < 120:
        return Command(steer=0.0, throttle=0.8, gear=1)
    return Command(steer=0.35 * math.sin(2 * math.pi * (n - 120) / 90.0), throttle=0.35, gear=1)


def run_loop(env, est, frames: int = 420):
    """Feeds est with env.observe() (or the raw obs) and the manoeuvre; returns (true obs list, estimates)."""
    see = getattr(env, "observe", None) or (lambda o: o)
    o = env.reset(0.0, 0.0, 0.0)
    est.reset()
    truth, outs = [o], []
    for n in range(frames):
        outs.append(est.update(see(o)))
        c = manoeuvre(n)
        est.commit(c)
        o = env.step(c)
        truth.append(o)
    return truth, outs


class ConfigTests(unittest.TestCase):
    def test_specs(self):
        self.assertIsNone(estimator_config(None))
        self.assertIsNone(estimator_config("none"))
        c = estimator_config("st+filt+vymodel+lat=0.05+act=3")
        self.assertEqual((c.model, c.filter_tau_s, c.vy, c.latency_s, c.steer_delay_frames), ("st", 0.15, "model",
                                                                                              0.05, 3))
        self.assertEqual(estimator_config("kinematic+noact").model, "kin")
        self.assertFalse(estimator_config("kin+noact").comp_actuator)
        self.assertEqual(estimator_config({"model": "dt"}).model, "dt")
        self.assertIn("filt", c.label)
        with self.assertRaises(ValueError):
            estimator_config("st+bogus")
        c = bench.Candidate.from_spec("name=a,driver=trim,est=st+filt")
        self.assertEqual(c.estimator, "st+filt")
        self.assertIsNone(bench.Candidate.from_spec("name=a,est=none").estimator)

    def test_slip_formula_matches_noise_py(self):
        # the formula noise.py used before it moved here
        vx, vy, r, d, L, p = 12.0, 0.3, 0.8, 0.2, 1.55, 0.7
        a_f = math.degrees(d - math.atan2(vy + r * (L - p), vx))
        a_r = math.degrees(-math.atan2(vy - r * p, vx))
        self.assertEqual(single_track_slip(vx, vy, r, d, L, p), (a_f, a_r))
        self.assertEqual(single_track_slip(1.0, vy, r, d, L, p), (0.0, 0.0))


class PredictionTests(unittest.TestCase):
    def test_transparent_without_delays(self):
        env = DynEnv()
        est = StateEstimator(env.vehicle, env.params, EstimatorConfig(model="st", steer_delay_frames=0,
                                                                      pedal_delay_frames=0))
        truth, outs = run_loop(env, est, 200)
        for o, e in zip(truth, outs):
            for k in ("x", "y", "yaw", "vx", "vy", "yaw_rate", "t"):
                self.assertAlmostEqual(getattr(e, k), getattr(o, k), places=9)
            self.assertEqual(e.slip_angle_deg, o.slip_angle_deg)       # privileged signals pass through

    def test_latency_and_dead_time_compensation(self):
        """With 4 frames of latency (stamped) and the model's 1-frame steering delay, the estimate at frame n should
        be the true state at n + 1. The plant model itself predicts it almost exactly, the single-track closely,
        constant velocities worse, no prediction far worse."""
        errs = {}
        for model in ("dt", "st", "kin", "none"):
            env = NoisyEnv(DynEnv(), LocNoise(latency_s=3.5 / 60.0), seed=0)
            est = StateEstimator(env.vehicle, env.env.params, EstimatorConfig(model=model))
            self.assertEqual(est.d_steer, 1)
            truth, outs = run_loop(env, est)
            e = [math.hypot(outs[n].x - truth[n + 1].x, outs[n].y - truth[n + 1].y) for n in range(150, 400)]
            r = [abs(outs[n].yaw_rate - truth[n + 1].yaw_rate) for n in range(150, 400)]
            errs[model] = (float(np.sqrt(np.mean(np.square(e)))), float(np.sqrt(np.mean(np.square(r)))))
            if model != "none":
                self.assertEqual(est.summary()["max_age_frames"], 4)
        self.assertLess(errs["dt"][0], 0.005)
        self.assertLess(errs["st"][0], 0.02)
        self.assertLess(errs["st"][1], 0.5 * errs["kin"][1])        # the model knows what the steering will do
        self.assertLess(errs["kin"][0], 0.2 * errs["none"][0])
        self.assertGreater(errs["none"][0], 0.5)                    # ~5 frames at ~13 m/s

    def test_age_from_stamps_and_from_config(self):
        env = NoisyEnv(DynEnv(), LocNoise(latency_s=0.05, dropout_p=0.05, dropout_mean_frames=4.0), seed=2)
        est = StateEstimator(env.vehicle, env.env.params, EstimatorConfig(model="kin"))
        see = env.observe
        o = env.reset(0.0, 0.0, 0.0)
        ages = []
        for n in range(300):
            s = see(o)
            est.update(s)
            ages.append((est.age, round((s.t - s.stamp) * 60.0)))
            c = manoeuvre(n)
            est.commit(c)
            o = env.step(c)
        self.assertTrue(all(a == b for a, b in ages[10:]))
        self.assertGreater(max(a for a, _ in ages), 4)              # dropouts make it older than the latency
        # without stamps: the configured latency (ceil to frames) and held frames while moving count as older
        est = StateEstimator(env.vehicle, env.env.params, EstimatorConfig(model="kin", latency_s=0.03))
        o = env.reset(0.0, 0.0, 0.0)
        held = 0
        prev = None
        for n in range(300):
            s = see(o)
            s = type(s)(**{**s.__dict__, "stamp": None})
            est.update(s)
            if prev is not None and s.x == prev.x and s.vx > 1.0:
                held += 1
                self.assertGreater(est.age, 2)
            elif s.vx > 1.0:
                self.assertEqual(est.age, 2)
            prev = s
            c = manoeuvre(n)
            est.commit(c)
            o = env.step(c)
        self.assertGreater(held, 5)

    def test_filter_smooths_white_pose_noise_but_not_bias(self):
        white = LocNoise(sigma_pos_m=0.10, sigma_yaw_deg=1.0)
        res = {}
        for tau in (0.0, 0.2):
            env = NoisyEnv(DynEnv(), white, seed=4)
            est = StateEstimator(env.vehicle, env.env.params, EstimatorConfig(model="none", filter_tau_s=tau))
            truth, outs = run_loop(env, est)
            res[tau] = float(np.sqrt(np.mean([(outs[n].x - truth[n].x) ** 2 + (outs[n].y - truth[n].y) ** 2
                                              for n in range(100, 400)])))
        self.assertAlmostEqual(res[0.0], 0.10 * math.sqrt(2), delta=0.03)
        self.assertLess(res[0.2], 0.5 * res[0.0])
        bias = LocNoise(pos_bias_m=0.3, bias_tau_s=1000.0)
        env = NoisyEnv(DynEnv(), bias, seed=4)
        est = StateEstimator(env.vehicle, env.env.params, EstimatorConfig(model="none", filter_tau_s=0.2))
        truth, outs = run_loop(env, est)
        b = env.loc.pos_bias.x
        e = [(outs[n].x - truth[n].x, outs[n].y - truth[n].y) for n in range(100, 400)]
        self.assertAlmostEqual(float(np.mean([a for a, _ in e])), float(b[0]), delta=0.02)   # bias passes through

    def test_vy_observer_without_vy_measurement(self):
        """No vy in the observation: the lateral-force observer recovers the slip angles, the plain single-track
        estimate with vy = 0 does not."""
        def steady(env, est=None):
            o = env.reset(0.0, 0.0, 0.0)
            if est:
                est.reset()
            out = None
            for n in range(900):
                s = env.observe(o)
                out = est.update(s) if est else s
                thr = float(np.clip(0.3 * (11.0 - o.vx) + 0.15, 0.0, 1.0))
                c = Command(steer=0.25, throttle=thr, gear=1)
                if est:
                    est.commit(c)
                o = env.step(c)
            return o, out

        env = NoisyEnv(DynEnv(), "none", privileged=False, slip_est=True, seed=0, vy=False)
        o, s = steady(env)
        self.assertEqual(s.vy, 0.0)
        a_true = 0.5 * (o.slip_angle_deg[0] + o.slip_angle_deg[1])
        naive = abs(s.slip_angle_deg[0] - a_true)
        env = NoisyEnv(DynEnv(), "none", privileged=False, slip_est=False, seed=0, vy=False)
        est = StateEstimator(env.vehicle, env.env.params, estimator_config("st+vymodel"))
        o, e = steady(env, est)
        a_true = 0.5 * (o.slip_angle_deg[0] + o.slip_angle_deg[1])
        self.assertLess(abs(e.slip_angle_deg[0] - a_true), 0.6)
        self.assertLess(abs(e.slip_angle_deg[0] - a_true), 0.5 * naive)
        self.assertAlmostEqual(e.vy, o.vy, delta=0.1)

    def test_prediction_error_table(self):
        env = DynEnv()
        p = default_params()
        course = make_course("skidpad_std", env.vehicle, event="skidpad", driver="trim", scoring="ksae",
                             transitions="clothoid")
        path = course.path(p)
        truth, cmds = record_run(env, course.make_driver(path, env.vehicle, p), course.make_timer(path),
                                 course.start_pose(path))
        res = prediction_errors(truth, cmds, env.vehicle, dyn_defaults(), models=("none", "kin", "st"),
                                horizons=(2, 6), stride=5)
        for h in (2, 6):
            self.assertLess(res["st"][h]["pos_m"], res["kin"][h]["pos_m"] + 1e-3)
            self.assertLess(res["kin"][h]["pos_m"], 0.1 * res["none"][h]["pos_m"])
        self.assertLess(res["st"][6]["r_dps"], 0.6 * res["kin"][6]["r_dps"])


class ClosedLoopTests(unittest.TestCase):
    def test_estimated_driver_in_bench(self):
        """Hard trim on the synthetic model with 8 frames of sensor latency: the estimator keeps it clean."""
        p = {"a_lat": 13.0, "line": 0.6}
        conds = {k: bench.CONDITIONS[k] for k in ("nominal", "latency 8f")}
        cands = [bench.Candidate(name="raw", driver="trim", params=p, transitions="clothoid"),
                 bench.Candidate(name="est", driver="trim", params=p, transitions="clothoid", estimator="st")]
        res = bench.run_bench(cands, ["skidpad:skidpad_std:ksae"], ["dyn"], conds, seeds=1, workers=1,
                              verbose=False)
        rows = {(r["candidate"], r["condition"]): r for r in res["rows"]}
        self.assertEqual(len(rows), 4)
        est_lat = rows[("est", "latency 8f")]
        raw_lat = rows[("raw", "latency 8f")]
        self.assertEqual(est_lat["status"], "ok")
        self.assertEqual(est_lat["est"]["max_age_frames"], 8)
        self.assertLess(est_lat["cost"], raw_lat["cost"])
        self.assertLess(abs(est_lat["cost"] - rows[("est", "nominal")]["cost"]), 0.3)
        self.assertIn("| est | trim | clothoid | st |", bench.report_md(res))

    def test_wrapper_forwards(self):
        env = DynEnv()
        course = make_course("skidpad_std", env.vehicle, event="skidpad", driver="trim")
        path = course.path(default_params())
        inner = course.make_driver(path, env.vehicle, default_params())
        d = EstimatedDriver(inner, StateEstimator(env.vehicle, env.params, EstimatorConfig()))
        d.reset()
        d.stop_mode = True
        self.assertTrue(inner.stop_mode)
        self.assertEqual(d.predicted_time(), inner.predicted_time())
        self.assertIs(d.trace, inner.trace)


class RobustSetTests(unittest.TestCase):
    def test_scenario_sets_and_cost(self):
        self.assertFalse([n for n in bench.CONDITIONS if "," in n])    # --only / --robust-set split on commas
        self.assertEqual(bench.scenario_names("model"), bench.ROBUST_SETS["model"])
        self.assertEqual(bench.scenario_names("nominal, loc mid"), ["nominal", "loc mid"])
        for names in bench.ROBUST_SETS.values():
            self.assertTrue(all(n in bench.CONDITIONS for n in names))
        with self.assertRaises(ValueError):
            bench.scenario_names("nominal,bogus")
        rows = [{"condition": "nominal", "status": "ok", "cost": 20.0, "cones": 0},
                {"condition": "loc mid", "status": "ok", "cost": 22.0, "cones": 2},
                {"condition": "loc mid", "status": "dnf", "cost": 1500.0, "cones": 1},
                {"condition": "x", "status": "n/a"}]
        a = bench.scenario_cost(rows, "mean")
        self.assertAlmostEqual(a["cost"], (20 + 22 + 1500) / 3, places=3)
        self.assertEqual((a["dnf"], a["cones"], a["runs"]), (1, 3, 3))
        self.assertEqual(bench.scenario_cost(rows, "cvar50")["cost"], (1500 + 22) / 2)
        jobs = bench.scenario_jobs(bench.Candidate(name="c", driver="trim", estimator="st"),
                                   bench.parse_event("skidpad:skidpad_std:ksae"), bench.parse_env("dyn"),
                                   ["nominal", "loc mid", "latency 5f"], seeds=3)
        self.assertEqual(len(jobs), 1 + 3 + 1)                  # latency alone is deterministic: one run

    def test_tune_with_noise_scenarios(self):
        import json
        import tempfile

        import tune
        from dynenv import save_params
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "m.json"
            save_params(dyn_defaults(), model)
            rc = tune.main(["--env", "dyn", "--dyn-model", str(model), "--track", "skidpad_std", "--driver", "trim",
                            "--scoring", "ksae", "--transitions", "clothoid", "--robust", "--robust-set",
                            "nominal,latency 3f", "--estimator", "st", "--robust-workers", "2", "--generations", "1",
                            "--popsize", "2", "--reeval-every", "0", "--output-root", tmp, "--session", "s"])
            self.assertEqual(rc, 0)
            meta = json.loads((Path(tmp) / "s" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["robust"]["conditions"], ["nominal", "latency 3f"])
            self.assertEqual(meta["estimator"], "st")
            trials = [json.loads(x) for x in (Path(tmp) / "s" / "trials.jsonl").read_text(encoding="utf-8")
                      .splitlines() if x.strip()]
            self.assertEqual(len(trials), 3)
            for t in trials:
                self.assertEqual(set(t["robust"]["runs_detail"]), {"nominal#0", "latency 3f#0"})
                self.assertAlmostEqual(t["cost"], t["robust"]["mean"], places=3)


if __name__ == "__main__":
    unittest.main()
