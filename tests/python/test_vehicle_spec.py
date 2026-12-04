"""apps/laplab vehicle_spec.py (laplab-vehicle-spec/1 -> DynEnv model, actuator profile, MPC config, sensor fragment,
DR, prior fusion) and spec_eval.py helpers: synthetic, invented specs only (no game values)."""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import vehicle_spec as VS  # noqa: E402
from driver import Command  # noqa: E402
from dynenv import DynEnv, DynModel, State, tyre_eval  # noqa: E402

EXAMPLE = REPO / "docs" / "profiles" / "fs_spec_example.json"


def minimal_spec() -> dict:
    """Invented round numbers: the required fields only, one rear motor through a diff."""
    return {
        "format": VS.FORMAT, "name": "synthetic_min",
        "chassis": {"mass_kg": 300.0, "front_weight_fraction": 0.5, "cg_height_m": 0.3, "wheelbase_m": 1.6,
                    "track_front_m": 1.2, "track_rear_m": 1.2},
        "tyres": {ax: {"mu_y_peak": 1.5, "mu_x_peak": 1.5, "fz_ref_n": 700.0, "alpha_peak_deg": 8.0, "radius_m": 0.22}
                  for ax in ("front", "rear")},
        "powertrain": {"rear": {"motors": 1, "motor_on": "axle", "gear_ratio": 4.0, "efficiency": 1.0,
                                "torque_curve_rpm": [0, 4000, 8000], "torque_curve_nm": [100.0, 100.0, 50.0]}},
        "brakes": {"front_nm": 500.0, "rear_nm": 300.0},
        "steering": {"max_wheel_angle_deg": 25.0},
    }


class TestSchema(unittest.TestCase):
    def test_example_validates_and_is_invented(self):
        spec = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        VS.validate(spec)
        self.assertIn("invented", spec["notes"].lower())
        self.assertEqual(spec["source"], "invented")

    def test_minimal_validates_with_warnings(self):
        _, warns = VS.validate(minimal_spec())
        self.assertTrue(any("iz_kgm2" in w for w in warns))

    def test_errors(self):
        cases = {
            "mass in grams": ("chassis.mass_kg", 300000.0),
            "angle in rad": ("steering.max_wheel_angle_deg", 0.43),
            "fraction in percent": ("chassis.front_weight_fraction", 50.0),
        }
        for what, (path, v) in cases.items():
            s = minimal_spec()
            VS._set(s, path, v)
            with self.assertRaises(ValueError, msg=what):
                VS.validate(s)
        s = minimal_spec()
        s["chassis"]["mass"] = 300.0                     # unit suffix missing -> unknown key
        with self.assertRaisesRegex(ValueError, "unknown key chassis.mass"):
            VS.validate(s)
        s = minimal_spec()
        del s["brakes"]["front_nm"]
        with self.assertRaisesRegex(ValueError, "missing required brakes.front_nm"):
            VS.validate(s)
        s = minimal_spec()
        s["chassis"]["mass_kg"] = {"value": 300.0, "unc": {"abs": 1, "rel": 0.1}}
        with self.assertRaisesRegex(ValueError, "unc must be one of"):
            VS.validate(s)
        s = minimal_spec()
        s["powertrain"]["rear"]["torque_curve_rpm"] = [0, 8000, 4000]
        with self.assertRaisesRegex(ValueError, "must increase"):
            VS.validate(s)
        s = minimal_spec()
        s["actuator"] = {"steer": {"model": "second_order", "wn_rad_s": 0.0, "zeta": 0.7}}
        with self.assertRaises(ValueError):
            VS.validate(s)
        with self.assertRaises(ValueError):
            VS.validate({"format": "laplab-vehicle-spec/0"})

    def test_uncertainty_forms(self):
        s = minimal_spec()
        s["chassis"]["mass_kg"] = {"value": 300.0, "unc": {"abs": 6.0}}
        s["chassis"]["cg_height_m"] = {"value": 0.3, "unc": {"range": [0.25, 0.4]}}
        self.assertEqual(VS.unc_range(s, "chassis.mass_kg"), (294.0, 306.0))
        self.assertEqual(VS.unc_range(s, "chassis.cg_height_m"), (0.25, 0.4))
        lo, hi = VS.unc_range(s, "tyres.front.mu_y_peak")          # schema default rel 10 %
        self.assertAlmostEqual(lo, 1.35)
        self.assertAlmostEqual(hi, 1.65)


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.spec = minimal_spec()
        self.m = VS.build_model(self.spec)

    def test_statics_and_load_transfer(self):
        m, ld = self.m, self.m["loads"]
        self.assertAlmostEqual(sum(ld["fz0"]), 300.0 * 9.81, places=1)
        self.assertAlmostEqual(m["chassis"]["lf"], 0.8)
        self.assertAlmostEqual(m["chassis"]["iz"], 300.0 * 0.8 * 0.8, places=2)       # m lf lr default
        # total lateral transfer moment: sum over the right wheels of k_ay * track = m h
        self.assertAlmostEqual(ld["k_ay"][1] * 1.2 + ld["k_ay"][3] * 1.2, 300.0 * 0.3, places=2)
        self.assertAlmostEqual(2 * ld["k_ax"][2] * 1.6, 300.0 * 0.3, places=2)
        s = minimal_spec()
        s["aero"] = {"cla_m2": 3.0, "balance_front": 0.4, "air_density_kg_m3": 1.2}
        ld2 = VS.build_model(s)["loads"]
        self.assertAlmostEqual(sum(ld2["k_v2"]), 0.5 * 1.2 * 3.0, places=3)
        self.assertAlmostEqual((ld2["k_v2"][0] + ld2["k_v2"][1]) / sum(ld2["k_v2"]), 0.4, places=3)

    def test_powertrain_table(self):
        pt = self.m["powertrain"]
        v = np.array(pt["v_knots"])
        full = np.array(pt["rear_axle_nm"][-1])
        self.assertAlmostEqual(full[0], 100.0 * 4.0)
        v_max = 8000 * 2 * math.pi / 60 / 4.0 * 0.22
        self.assertTrue(np.all(full[v > v_max + 1e-6] == 0.0))
        self.assertTrue(np.all(np.array(pt["front_wheel_nm"]) == 0.0))
        self.assertEqual(pt["power_limit_w"], 0.0)
        s = minimal_spec()
        s["powertrain"]["power_limit_kw"] = 50.0
        s["powertrain"]["power_efficiency"] = 0.9
        self.assertAlmostEqual(VS.build_model(s)["powertrain"]["power_limit_w"], 45000.0)

    def test_tyre_from_cornering_stiffness(self):
        s = minimal_spec()
        t = s["tyres"]["rear"]
        del t["alpha_peak_deg"]
        t["fz_ref_n"] = 900.0
        t["cornering_stiffness_n_per_rad"] = 25000.0
        m = VS.build_model(s)
        model = DynModel(m)
        tv = model.tyre_vec
        fz = np.array([[900.0, 900.0, 900.0, 900.0]])
        a = 1e-4
        _, ft, _ = tyre_eval(np.full((1, 4), a), np.zeros((1, 4)), fz, 1.0, tv)
        self.assertAlmostEqual(ft[0, 2] / a, 25000.0, delta=25.0)
        self.assertEqual(m["tyre_rear"]["fz_ref"], VS.FZ_REF)       # re-referenced, same friction at 900 N
        mu900 = m["tyre_rear"]["mu_y"] * (900.0 / VS.FZ_REF) ** (m["tyre_rear"]["ls_y"] - 1.0)
        self.assertAlmostEqual(mu900, 1.5, places=4)

    def test_mf_reduction(self):
        mf = {"FNOMIN": 1000.0, "PCY1": 1.4, "PDY1": 2.0, "PDY2": 0.0, "PEY1": -0.2, "PKY1": -30.0, "PKY2": 2.0,
              "PCX1": 1.6, "PDX1": 2.1, "PDX2": -0.3, "PKX1": 40.0}
        r = VS.mf_to_simple(mf)
        self.assertAlmostEqual(r["mu_y_peak"], 2.0)
        self.assertAlmostEqual(r["load_sens_exp_y"], 1.0, places=6)        # PDY2 = 0: no load sensitivity
        self.assertLess(r["load_sens_exp_x"], 1.0)
        kya = 30.0 * 1000.0 * math.sin(2 * math.atan(0.5))
        b = VS.mf_b_for_peak(1.4, -0.2)
        self.assertAlmostEqual(math.radians(r["alpha_peak_deg"]), 2.0 * 1000.0 * b * 1.4 / kya, places=6)
        s = minimal_spec()
        s["tyres"]["front"] = {"mf": {**mf, "unc_rel": 0.2}, "radius_m": 0.22}
        VS.validate(s)
        rs = VS.resolve_tyres(s)
        self.assertEqual(rs["tyres"]["front"]["mu_y_peak"]["unc"], {"rel": 0.2})

    def test_steering_ackermann(self):
        s = minimal_spec()
        s["steering"]["ackermann_pct"] = 100.0
        poly = VS.build_model(s)["steering"]["poly_fl"]
        di, do = poly[0] + poly[1], poly[0] - poly[1]                     # FL inner on a left turn
        self.assertAlmostEqual(0.5 * (di + do), math.radians(25.0))
        self.assertAlmostEqual(1 / math.tan(do) - 1 / math.tan(di), 1.2 / 1.6, places=6)
        s["steering"]["ackermann_pct"] = 0.0
        self.assertEqual(VS.build_model(s)["steering"]["poly_fl"][1], 0.0)

    @pytest.mark.slow
    def test_dynenv_runs(self):
        env = DynEnv(copy.deepcopy(self.m))
        o = env.reset(0.0, 0.0, 0.0)
        for _ in range(240):
            o = env.step(Command(steer=0.0, throttle=0.6, brake=0.0, gear=1))
        self.assertGreater(o.vx, 5.0)
        self.assertLess(abs(o.y), 0.05)
        for _ in range(120):
            o = env.step(Command(steer=0.3, throttle=0.3, brake=0.0, gear=1))
        self.assertGreater(o.yaw_rate, 0.2)                                # + steer = left = + yaw rate
        for _ in range(240):
            o = env.step(Command(steer=0.0, throttle=0.0, brake=1.0, gear=1))
        self.assertLess(o.vx, 0.5)
        ex = VS.build_model(json.loads(EXAMPLE.read_text(encoding="utf-8")))
        env = DynEnv(ex)
        env.reset(0.0, 0.0, 0.0)
        for _ in range(120):
            o = env.step(Command(steer=0.1, throttle=0.5, brake=0.0, gear=1))
        self.assertTrue(np.isfinite([o.x, o.y, o.vx, o.yaw_rate]).all())

    def test_outputs(self):
        spec = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        prof = VS.actuator_profile(spec)
        self.assertAlmostEqual(prof["actuator"]["steer"]["rate_max"], 50.0 / 25.0)
        self.assertAlmostEqual(prof["actuator"]["steer"]["backlash"], 0.1 / 25.0)
        self.assertEqual(prof["dr"]["steer.rate_max"]["range"], [35.0 / 25.0, 65.0 / 25.0])
        self.assertIsNone(VS.actuator_profile(minimal_spec()))
        vi = VS.vehicle_info(spec)
        self.assertAlmostEqual(vi.half_width_m, 0.70)
        self.assertAlmostEqual(vi.front_m, 1.53 + 0.60)
        frag = VS.sensor_fragment(spec)
        self.assertEqual(frag["sensors"]["lidars"][0]["mount_pos_base_m"], [2.0, 0.0, 0.15])
        self.assertNotIn("mount_unc_m", frag["sensors"])
        self.assertEqual(frag["dr"]["cone_detector.extrinsic_yaw_bias_deg"]["range"], [-0.3, 0.3])
        with tempfile.TemporaryDirectory() as d:
            files = VS.build_all(spec, Path(d))
            for k in ("model", "profile", "mpc", "sensors", "report"):
                self.assertTrue(Path(files[k]).exists(), k)
            mpc = json.loads(Path(files["mpc"]).read_text(encoding="utf-8"))
            self.assertEqual(mpc["format"], VS.MPC_FORMAT)
            self.assertGreater(mpc["candidate_params"]["mpc_ddelta_max"], 0.0)
            self.assertEqual(mpc["env"]["LAPLAB_MPC_MODEL"], files["model"])


class TestDR(unittest.TestCase):
    def test_sampling(self):
        spec = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        rng = VS.dr_ranges(spec)
        self.assertIn("tyres.front.surface_mu_scale", rng)
        self.assertNotIn("simulator.substeps", rng)
        self.assertAlmostEqual(rng["chassis.mass_kg"]["lo"], 265.0)
        a = VS.dr_models(spec, 4, seed=3)
        b = VS.dr_models(spec, 4, seed=3)
        self.assertEqual([m["chassis"]["mass"] for m in a], [m["chassis"]["mass"] for m in b])
        self.assertEqual(len({m["chassis"]["mass"] for m in a}), 4)
        for m in a:
            for path, x in m["meta"]["dr_draw"].items():
                self.assertGreaterEqual(x, rng[path]["lo"] - 1e-9)
                self.assertLessEqual(x, rng[path]["hi"] + 1e-9)
        nominal = VS.build_model(spec)
        z = VS.dr_models(spec, 1, seed=0, scale=0.0)[0]
        self.assertAlmostEqual(z["chassis"]["mass"], nominal["chassis"]["mass"])
        self.assertAlmostEqual(z["tyre_front"]["mu_y"], nominal["tyre_front"]["mu_y"], places=4)
        env = DynEnv(a[0])
        env.reset(0.0, 0.0, 0.0)
        o = env.step(Command(steer=0.0, throttle=1.0, brake=0.0, gear=1))
        self.assertTrue(math.isfinite(o.vx))

    def test_missing_iz_and_alpha_get_wide_ranges(self):
        s = minimal_spec()
        del s["tyres"]["front"]["alpha_peak_deg"]
        rng = VS.dr_ranges(s)
        self.assertAlmostEqual(rng["chassis.iz_kgm2"]["hi"] / rng["chassis.iz_kgm2"]["nominal"], 1.25)
        self.assertEqual((rng["tyres.front.alpha_peak_deg"]["lo"], rng["tyres.front.alpha_peak_deg"]["hi"]), (5.0, 11.0))
        self.assertFalse(rng["chassis.iz_kgm2"]["given"])


class TestFusion(unittest.TestCase):
    def test_precision_weighting(self):
        spec = minimal_spec()
        prior = VS.build_model(spec)
        ident = copy.deepcopy(prior)
        ident["chassis"]["iz"] = prior["chassis"]["iz"] * 1.2
        ident["tyre_front"]["mu_y"] = prior["tyre_front"]["mu_y"] * 0.7
        sp = VS.prior_sigmas(spec, prior)
        post, rows = VS.fuse(prior, sp, ident, {"iz": 0.05, "mu_y_front": None})
        r = rows["iz"]
        w = (1 / r["prior_sigma"] ** 2) / (1 / r["prior_sigma"] ** 2 + 1 / r["ident_sigma"] ** 2)
        self.assertAlmostEqual(r["post"], w * r["prior"] + (1 - w) * r["ident"])
        self.assertLess(r["post_sigma"], min(r["prior_sigma"], r["ident_sigma"]))
        self.assertAlmostEqual(post["chassis"]["iz"], r["post"])
        self.assertAlmostEqual(post["tyre_front"]["mu_y"], prior["tyre_front"]["mu_y"])   # not identified: prior
        self.assertIn("fusion", post["meta"])
        self.assertFalse(r["conflict"])
        far = copy.deepcopy(prior)
        far["chassis"]["iz"] = prior["chassis"]["iz"] * 3.0          # far outside the prior: conflict, prior dropped
        post2, rows2 = VS.fuse(prior, sp, far, {"iz": 0.05})
        self.assertTrue(rows2["iz"]["conflict"])
        self.assertAlmostEqual(post2["chassis"]["iz"], far["chassis"]["iz"])
        self.assertEqual(post2["meta"]["fusion"]["conflicts"], ["iz"])

    def test_coverage(self):
        spec = minimal_spec()
        prior = VS.build_model(spec)
        ident = copy.deepcopy(prior)
        ident["tyre_front"]["mu_y"] *= 0.7                         # 30 % off; the default range is +-10 %
        ident["chassis"]["iz"] *= 1.1                              # inside +-25 %
        cov = VS.coverage(spec, ident)
        self.assertIn("mu_y_front", cov["outside"])
        self.assertNotIn("iz", cov["outside"])
        self.assertAlmostEqual(cov["rows"]["mu_y_front"]["rel_err_pct"], 100.0 * (1 / 0.7 - 1), places=0)

    def test_dynfit_priors(self):
        p = VS.dynfit_priors(minimal_spec())
        self.assertEqual(set(p), {"init", "sigma", "realcar_args", "design"})
        self.assertAlmostEqual(p["init"]["tyre_front"]["mu_y"], 1.5)
        self.assertAlmostEqual(p["realcar_args"]["cg_height_m"], 0.3)


class TestFromAc(unittest.TestCase):
    """from_ac on a synthetic plain folder written here (invented numbers in the game's INI format)."""

    def _folder(self, d: Path) -> Path:
        dd = d / "car" / "data"
        dd.mkdir(parents=True)
        (dd / "car.ini").write_text("[BASIC]\nTOTALMASS=250\nINERTIA=1.0,1.0,2.0\n[CONTROLS]\nSTEER_LOCK=100\n"
                                    "STEER_RATIO=5\n", encoding="utf-8")
        (dd / "suspensions.ini").write_text("[BASIC]\nWHEELBASE=1.5\nCG_LOCATION=0.45\n[FRONT]\nTRACK=1.2\nBASEY=0.05\n"
                                            "SPRING_RATE=30000\n[REAR]\nTRACK=1.2\nBASEY=0.05\nSPRING_RATE=30000\n"
                                            "[ARB]\nFRONT=10000\nREAR=10000\n", encoding="utf-8")
        tyre = "NAME=t\nRADIUS=0.2\nDY_REF=1.6\nDX_REF=1.6\nFZ0=1000\nLS_EXPY=0.8\nLS_EXPX=0.8\n" \
               "FRICTION_LIMIT_ANGLE=9\nRELAXATION_LENGTH=0.1\nANGULAR_INERTIA=0.3\nRATE=100000\n"
        (dd / "tyres.ini").write_text(f"[FRONT]\n{tyre}[REAR]\n{tyre}", encoding="utf-8")
        (dd / "brakes.ini").write_text("[DATA]\nMAX_TORQUE=1000\nFRONT_SHARE=0.6\n", encoding="utf-8")
        (dd / "ers.ini").write_text("[KINETIC]\nTORQUE_CURVE=tq.lut\n", encoding="utf-8")
        (dd / "tq.lut").write_text("0|300\n1000|300\n2000|150\n", encoding="utf-8")
        (dd / "engine.ini").write_text("[ENGINE_DATA]\nINERTIA=0.01\nLIMITER=1500\n", encoding="utf-8")
        (dd / "drivetrain.ini").write_text("[GEARS]\nGEAR_1=1\nFINAL=1\n", encoding="utf-8")
        return dd

    def test_proxy(self):
        with tempfile.TemporaryDirectory() as d:
            dd = self._folder(Path(d))
            spec = VS.from_ac(dd, "synthetic_proxy")
            self.assertAlmostEqual(VS.val(spec, "chassis.cg_height_m"), 0.25)
            self.assertAlmostEqual(VS.val(spec, "brakes.front_nm"), 600.0)
            self.assertAlmostEqual(VS.val(spec, "steering.max_wheel_angle_deg"), 20.0)
            self.assertEqual(spec["powertrain"]["rear"]["torque_curve_rpm"][-1], 1500.0)   # cut at the limiter
            self.assertAlmostEqual(spec["powertrain"]["rear"]["torque_curve_nm"][-1], 225.0)
            m = VS.build_model(spec)
            self.assertAlmostEqual(m["chassis"]["mass"], 250.0)
            # refuses a non-ignored repo path
            rc = VS.main(["from-ac", "--car-dir", str(dd), "-o", str(REPO / "docs" / "_never.json")])
            self.assertEqual(rc, 2)
            self.assertFalse((REPO / "docs" / "_never.json").exists())


class TestSpecEval(unittest.TestCase):
    def test_substitute_and_compare(self):
        import spec_eval as E
        a = VS.build_model(minimal_spec())
        s = minimal_spec()
        s["tyres"]["front"]["mu_y_peak"] = 1.2
        s["chassis"]["iz_kgm2"] = 250.0
        b = VS.build_model(s)
        m = E.substitute(a, b, E.BLOCKS["tyre friction (mu_y, mu_x)"])
        self.assertEqual(m["tyre_front"]["mu_y"], b["tyre_front"]["mu_y"])
        self.assertEqual(m["chassis"]["iz"], a["chassis"]["iz"])
        rows = {r["quantity"]: r["rel_err_pct"] for r in E.param_compare(a, b)}
        self.assertAlmostEqual(rows["tyre_front.mu_y (at 700 N)"][0], 25.0, places=1)
        self.assertAlmostEqual(rows["chassis.iz"][0], 100.0 * (192.0 - 250.0) / 250.0, places=1)
        self.assertTrue(0.0 < E.accel_time(a) < 15.0)
        self.assertEqual(E.gap_score({"limit_ay_err": {"8": 0.5, "20": -0.5}, "holdout_pos2s_median": {"all": 0.3}}), 0.8)


if __name__ == "__main__":
    unittest.main()
