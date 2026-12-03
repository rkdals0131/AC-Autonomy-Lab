"""Hybrid DynEnv (format laplab-dynenv/2): optional structured terms, bounded residual, /1 compatibility, torch port
parity, acdata reader. Synthetic parameters and data only."""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "laplab"))

from driver import Command  # noqa: E402
from dynenv import (FORMAT, FORMAT_V2, RES_ODD_IN, RES_ODD_OUT, RESIDUAL_FORMAT, DynEnv, DynModel,  # noqa: E402
                    ResidualMLP, State, default_params, load_params, save_params, uses_v2)


def program(k: int, sign: float = 1.0) -> Command:
    t = k / 60.0
    return Command(steer=sign * (0.4 * math.sin(1.3 * t) + (0.3 if t > 9 else 0.0)),
                   throttle=min(1.0, 0.2 + 0.1 * t) if (t % 5) < 3.5 else 0.0,
                   brake=0.6 if (t % 5) > 4.2 else 0.0, gear=1)


def run(params, frames=900, sign=1.0, y0=0.0, yaw0=0.3):
    env = DynEnv(params)
    env.reset(0.0, y0, yaw0)
    rows = []
    for k in range(frames):
        o = env.step(program(k, sign))
        rows.append([o.x, o.y, o.yaw, o.vx, o.vy, o.yaw_rate, *o.slip_angle_deg, *o.wheel_load_n])
    return np.array(rows)


def residual_weights(seed=0, cap=(2.0, 2.0, 3.0), hidden=16, scale=0.8) -> dict:
    rng = np.random.default_rng(seed)
    n_in = len(RES_ODD_IN)
    w = {"format": np.array(RESIDUAL_FORMAT), "n_layers": np.array(2),
         "W0": rng.normal(0, 1, (n_in, hidden)) / math.sqrt(n_in), "b0": rng.normal(0, 0.1, hidden),
         "W1": rng.normal(0, scale, (hidden, 3)), "b1": rng.normal(0, 0.3, 3),
         "in_mean": np.zeros(n_in), "in_std": np.full(n_in, 3.0),
         "box_lo": np.where(RES_ODD_IN > 0, -10.0, -1.0), "box_hi": np.full(n_in, 10.0) + 20.0 * (np.arange(n_in) == 0),
         "box_margin": np.full(n_in, 2.0), "cap": np.array(cap), "v_off": np.array(1.0), "v_on": np.array(3.0)}
    w["box_lo"][0] = -30.0
    return w


def v2_params(res_file: str | None = None) -> dict:
    p = default_params()
    p["format"] = FORMAT_V2
    p["steering"]["compliance_tau_s"] = 0.012
    for t in ("tyre_front", "tyre_rear"):
        p[t]["relax_m"] = 0.2
        p[t]["mu_y_v2"] = 1.5e-4
    if res_file:
        p["residual"] = {"file": res_file}
    return p


class TestCompatibility(unittest.TestCase):
    def test_v1_trajectory_unchanged(self):
        """Regression: the /1 code path (default_params) gives the same trajectory as before format /2."""
        last = run(default_params())[-1, :6]
        ref = [86.6175867547329, 48.02810883527989, 1.2970436717014557, 12.997923022860036, -0.010637648660695878,
               -0.01058476152418471]
        np.testing.assert_allclose(last, ref, rtol=0, atol=1e-7)

    def test_neutral_v2_terms_identical(self):
        p1 = default_params()
        p2 = copy.deepcopy(p1)
        p2["format"] = FORMAT_V2
        p2["steering"]["compliance_tau_s"] = 0.0
        for t in ("tyre_front", "tyre_rear"):
            p2[t]["relax_m"] = 0.0
            p2[t]["mu_y_v2"] = 0.0
        p2["residual"] = {"file": "does_not_matter.npz", "enabled": False}
        self.assertFalse(uses_v2(p1))
        self.assertTrue(np.array_equal(run(p1, 300), run(p2, 300)))

    def test_load_params_formats(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            save_params(default_params(), td / "m1.json")
            self.assertEqual(load_params(td / "m1.json")["format"], FORMAT)
            np.savez(td / "r.npz", **residual_weights())
            p2 = v2_params("r.npz")                          # relative to the model file
            save_params(p2, td / "m2.json")
            q = load_params(td / "m2.json")
            self.assertEqual(q["format"], FORMAT_V2)
            self.assertTrue(Path(q["residual"]["file"]).is_absolute())
            self.assertIsNotNone(DynModel(q).residual)
            bad = default_params()
            bad["format"] = "laplab-dynenv/9"
            save_params(bad, td / "bad.json")
            with self.assertRaises(ValueError):
                load_params(td / "bad.json")


class TestResidual(unittest.TestCase):
    def setUp(self):
        self.net = ResidualMLP(residual_weights())
        rng = np.random.default_rng(1)
        n = 2000
        self.x = np.c_[rng.uniform(-5, 30, n), rng.normal(0, 3, (n, 11)) * 3]

    def test_bounded(self):
        y = self.net(self.x)
        self.assertTrue((np.abs(y) <= self.net.cap + 1e-12).all())

    def test_fade(self):
        x = self.x.copy()
        x[:, 0] = 10.0
        far = x.copy()
        far[:, 3] = 20.0 + 3.0                    # beyond box_hi + margin
        self.assertTrue(np.all(self.net(far) == 0.0))
        stand = x.copy()
        stand[:, 0] = 0.5                         # standstill
        self.assertTrue(np.all(self.net(stand) == 0.0))
        inside = np.zeros((1, x.shape[1]))
        inside[0, 0] = 10.0
        self.assertEqual(float(self.net.fade(inside)[0]), 1.0)

    def test_mirror_symmetry(self):
        s_in, s_out = 1 - 2 * RES_ODD_IN, 1 - 2 * RES_ODD_OUT
        np.testing.assert_allclose(self.net(self.x * s_in), self.net(self.x) * s_out, atol=1e-12)

    def test_simulation_mirror_symmetric(self):
        """The hybrid model is left/right symmetric: mirrored inputs from a mirrored pose give mirrored motion."""
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "r.npz"
            np.savez(f, **residual_weights(scale=1.5))
            p = v2_params(str(f))
            a = run(p, 400, 1.0, 0.0, 0.3)
            b = run(p, 400, -1.0, 0.0, -0.3)
        np.testing.assert_allclose(a[:, 1], -b[:, 1], atol=1e-8)      # y
        np.testing.assert_allclose(a[:, 3], b[:, 3], atol=1e-8)       # vx
        np.testing.assert_allclose(a[:, 5], -b[:, 5], atol=1e-8)      # yaw rate
        self.assertGreater(np.abs(a[:, 5]).max(), 0.1)

    def test_residual_changes_and_stays_finite(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "r.npz"
            np.savez(f, **residual_weights(scale=1.5))
            a = run(v2_params(str(f)), 600)
        b = run(v2_params(None), 600)
        self.assertTrue(np.isfinite(a).all())
        self.assertGreater(np.abs(a[:, :2] - b[:, :2]).max(), 0.01)

    def test_bad_residual_file(self):
        with tempfile.TemporaryDirectory() as td:
            w = residual_weights()
            w["format"] = np.array("other/1")
            np.savez(Path(td) / "x.npz", **w)
            with self.assertRaises(ValueError):
                ResidualMLP.from_file(Path(td) / "x.npz")


class TestStructuredTerms(unittest.TestCase):
    def test_speed_grip(self):
        p = v2_params()
        m = DynModel(p)
        g = m.speed_grip(np.array([0.0, 20.0]))
        np.testing.assert_allclose(g[:, 0], [1.0, 1.0 + 1.5e-4 * 400.0])

    def test_lag_states_start_at_target(self):
        """A fresh State (NaN lag states) behaves like a settled one: no artificial transient at the start."""
        p = v2_params()
        m = DynModel(p)
        s1 = State(1)
        s1.vx[:] = 10.0
        m.settle_omega(s1)
        s1.gear_on[:] = True
        s2 = s1.copy()
        s2.delta_c = m.wheel_angles(np.array([0.2]))
        m.frame(s1, np.array([0.2]), np.array([0.3]), np.array([0.0]))
        m.frame(s2, np.array([0.2]), np.array([0.3]), np.array([0.0]))
        np.testing.assert_allclose(s1.vy, s2.vy, atol=1e-15)

    def test_compliance_lags_wheel_angle(self):
        m = DynModel(v2_params())
        s = State(1)
        s.vx[:] = 10.0
        m.settle_omega(s)
        s.gear_on[:] = True
        s.delta_c = np.zeros((1, 4))
        m.frame(s, np.array([0.5]), np.array([0.2]), np.array([0.0]))
        target = m.wheel_angles(np.array([0.5]))[0, 0]
        self.assertTrue(0.5 * target < s.delta_c[0, 0] < 0.99 * target)


class TestTorchParity(unittest.TestCase):
    def test_frame_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from dynres import TorchDyn, TorchResidual
        torch.set_num_threads(1)
        rng = np.random.default_rng(0)
        B = 16
        net = TorchResidual(len(RES_ODD_IN), seed=1, dtype=torch.float64)
        with torch.no_grad():
            net.W[-1].normal_(0, 0.5)
        net.set_norm(np.zeros(12), np.full(12, 3.0), np.full(12, -20.0), np.full(12, 20.0), np.full(12, 2.0),
                     np.array([2.0, 2.0, 3.0]))
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "r.npz"
            np.savez(f, **net.to_npz_dict({}))
            p = v2_params(str(f))
            m = DynModel(p)
        s = State(B)
        s.vx = rng.uniform(2, 25, B)
        s.vy = rng.normal(0, 0.5, B)
        s.r = rng.normal(0, 0.5, B)
        m.settle_omega(s)
        s.omega *= rng.uniform(0.95, 1.08, (B, 4))
        s.ay_f = rng.normal(0, 6, B)
        s.thr_f = rng.uniform(0, 1, B)
        s.delta_c = np.c_[rng.normal(0, 0.1, (B, 2)), np.zeros((B, 2))]
        s.alpha_rel = rng.normal(0, 0.05, (B, 4))
        s.gear_on[:] = True
        tdyn = TorchDyn(p)
        st = {k: torch.as_tensor(np.asarray(getattr(s, k), float)) for k in
              ("X", "Y", "psi", "vx", "vy", "r", "omega", "ax_f", "ay_f", "thr_f", "delta_c", "alpha_rel")}
        st["gear_on"] = torch.ones(B, dtype=torch.float64)
        u, thr = rng.uniform(-0.6, 0.6, B), rng.uniform(0, 1, B)
        brk = np.where(rng.uniform(size=B) < 0.3, rng.uniform(0, 1, B), 0.0)
        for _ in range(10):
            m.frame(s, u, thr, brk)
            st = tdyn.frame(st, torch.as_tensor(u), torch.as_tensor(thr), torch.as_tensor(brk), net)
        for k in ("vx", "vy", "r", "X", "Y", "omega"):
            np.testing.assert_allclose(getattr(s, k), st[k].detach().numpy(), atol=1e-10, err_msg=k)


class TestAcData(unittest.TestCase):
    def test_reader_and_compare(self):
        import acdata
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "car.ini").write_text("[BASIC]\nTOTALMASS=300 ; kg\nINERTIA=1.0,1.0,3.0\n", encoding="utf-8")
            (d / "suspensions.ini").write_text("[BASIC]\nWHEELBASE=1.5\nCG_LOCATION=0.5\n[FRONT]\nTRACK=1.2\n"
                                               "[REAR]\nTRACK=1.2\n", encoding="utf-8")
            tyre = "FZ0=1000\nDY_REF=1.5\nDX_REF=1.5\nLS_EXPY=0.8\nLS_EXPX=0.8\nFRICTION_LIMIT_ANGLE=7\n" \
                   "RELAXATION_LENGTH=0.1\nRADIUS=0.23\nANGULAR_INERTIA=0.4\n"
            (d / "tyres.ini").write_text(f"[FRONT]\n{tyre}[REAR]\n{tyre}", encoding="utf-8")
            (d / "brakes.ini").write_text("[DATA]\nMAX_TORQUE=600\nFRONT_SHARE=0.75\n", encoding="utf-8")
            (d / "aero.ini").write_text("[WING_0]\nNAME=W\nCHORD=1\nSPAN=1\nPOSITION=0,0,0\nLUT_AOA_CL=cl.lut\n"
                                        "LUT_AOA_CD=cd.lut\nANGLE=0\n", encoding="utf-8")
            (d / "cl.lut").write_text("-10|0.5\n10|0.5\n", encoding="utf-8")
            (d / "cd.lut").write_text("-10|0.4\n10|0.4\n", encoding="utf-8")
            key = acdata.answer_key(d)
        self.assertEqual(key["mass_kg"], 300.0)
        self.assertAlmostEqual(key["iz_box_kgm2"], 300 * 10 / 12)
        self.assertAlmostEqual(key["brake_front_nm_per_wheel"], 450.0)
        self.assertTrue(key["aero_complete"])
        pri = acdata.priors(key, fz_ref=1000.0)
        self.assertAlmostEqual(pri["tyre_front"]["mu_y"], 1.5)
        rows = acdata.compare(default_params(), key)
        mass = [r for r in rows if r["quantity"] == "mass"][0]
        self.assertAlmostEqual(mass["rel_err_pct"], round(100 * (280 - 300) / 300, 2))
        self.assertTrue(all("rel_err_pct" in r for r in rows))


if __name__ == "__main__":
    unittest.main()
