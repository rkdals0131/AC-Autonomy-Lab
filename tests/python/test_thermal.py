"""Tyre temperature grip term of DynEnv (dynenv.py thermal block, thermal.py fit) and the tyre-temperature side
channel (tyretemp.py merge). Synthetic parameters and data only."""
from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "laplab"))

import dynfit as F  # noqa: E402
import thermal as TH  # noqa: E402
import tyretemp as TT  # noqa: E402
from dynenv import DynModel, State, default_params  # noqa: E402

TRUTH = {"enabled": True, "t_amb_c": 15.0, "t_init_c": 15.0, "heat_k_per_kj": 0.15, "cool_per_s": 0.004,
         "cool_per_s_v": 0.0002, "grip_t_ref_c": 60.0, "grip_k0": 1.0, "grip_k1": 0.004, "grip_k2": -0.00006,
         "grip_min": 0.5, "grip_max": 1.5}


def base_params() -> dict:
    p = default_params()
    p["loads"]["tau_s"] = 0.0
    p["sim"]["v_eps"] = 1.0
    return p


def thermal_params() -> dict:
    p = base_params()
    p["format"] = "laplab-dynenv/2"
    p["thermal"] = dict(TRUTH)
    return p


def drive(p: dict, seconds: float, seed: int = 0) -> dict:
    """A bagdata-like log (with tyre temperatures) of the synthetic car driven hard in varied circles."""
    model = DynModel(p)
    rng = np.random.default_rng(seed)
    n = int(seconds * 60)
    s = State(1)
    s.vx = np.array([0.5])
    keys = ("x", "y", "yaw", "vx", "vy", "r", "ax", "ay", "u", "thr", "brk", "delta", "omega", "fz", "fl", "ft",
            "alpha", "kappa", "T")
    rows = {k: [] for k in keys}
    f1 = 0.05 + 0.05 * rng.random()
    for k in range(n):
        t = k / 60.0
        u = 0.45 * math.sin(2 * math.pi * f1 * t) + (0.25 if (t % 30.0) < 15.0 else -0.25)
        thr = 0.8 if s.vx[0] < 14.0 else 0.35
        brk = 0.0
        if (t % 40.0) > 37.0:
            thr, brk, u = 0.0, 0.6, 0.0
        model.frame(s, np.array([u]), np.array([thr]), np.array([brk]))
        x, y = model.rear_axle_xy(s)
        for key, val in (("x", x), ("y", y), ("yaw", s.psi), ("vx", s.vx), ("vy", model.obs_vy(s)), ("r", s.r),
                         ("ax", s.ax_f), ("ay", s.ay_f), ("u", [u]), ("thr", [thr]), ("brk", [brk]),
                         ("delta", s.delta), ("omega", s.omega), ("fz", s.fz), ("fl", s.fl), ("ft", s.ft),
                         ("alpha", s.alpha), ("kappa", s.kappa),
                         ("T", s.t_tyre if model.thermal_on else np.full((1, 4), np.nan))):
            rows[key].append(np.array(val, float).reshape(-1))
    a = {k: np.array(v) for k, v in rows.items()}
    a1 = {k: (v[:, 0] if v.shape[1] == 1 else v) for k, v in a.items()}
    th = p.get("thermal", {})
    return {"t": np.arange(n) / 60.0, "t_rx": 1.0e9 + np.arange(n) / 60.0, "x": a1["x"], "y": a1["y"],
            "yaw": a1["yaw"], "vx": a1["vx"], "vy": a1["vy"], "r": a1["r"],
            "acc": np.c_[a1["ax"], a1["ay"], np.zeros(n)], "armed": np.ones(n, bool), "paused": np.zeros(n, bool),
            "epoch": np.zeros(n, int), "gear": np.ones(n, int), "cmd_steer": a1["u"], "cmd_throttle": a1["thr"],
            "cmd_brake": a1["brk"], "throttle": a1["thr"], "brake": a1["brk"], "w_steering_angle_rad": a1["delta"],
            "w_angular_velocity_radps": a1["omega"], "w_load_n": a1["fz"], "w_fx": -a1["fl"], "w_fy": a1["ft"],
            "w_slip_angle_deg": np.degrees(a1["alpha"]), "w_slip_ratio": a1["kappa"],
            "w_loaded_radius_m": np.full((n, 4), p["powertrain"]["wheel_radius"]), "w_surface_grip": np.ones((n, 4)),
            "tyre_core_c": a1["T"], "air_temp_c": np.full(n, th.get("t_amb_c", 15.0)),
            "road_temp_c": np.full(n, th.get("t_amb_c", 15.0)), "src": f"thermal{seed}.npz"}


class TestThermalModel(unittest.TestCase):
    @pytest.mark.slow
    def test_disabled_block_is_bit_identical(self):
        p0 = base_params()
        p1 = copy.deepcopy(p0)
        p1["thermal"] = {**TRUTH, "enabled": False}
        a, b = drive(p0, 5.0), drive(p1, 5.0)
        for k in ("x", "y", "vx", "vy", "r"):
            np.testing.assert_array_equal(a[k], b[k])

    @pytest.mark.slow
    def test_tyres_heat_and_grip_follows(self):
        d = drive(thermal_params(), 120.0)
        T = d["tyre_core_c"]
        self.assertTrue(np.isfinite(T).all())
        self.assertGreater(T[-600:].mean(), TRUTH["t_amb_c"] + 10.0)      # hard driving heats the tyres
        m = DynModel(thermal_params())
        g_cold = m.thermal_grip(np.full(4, TRUTH["t_amb_c"]))
        g_ref = m.thermal_grip(np.full(4, TRUTH["grip_t_ref_c"]))
        self.assertLess(g_cold[0], g_ref[0])

    @pytest.mark.slow
    def test_simulate_starts_at_measured_temperature(self):
        p = thermal_params()
        d = F.prepare(drive(p, 30.0))
        F.split([d], 0.0, set())
        starts = F.rollout_starts([d], "train", 30, 60, max_n=10)
        pred, _ = F.simulate(p, [d], starts, 30)
        self.assertTrue(np.isfinite(pred["x"]).all())


@pytest.mark.slow
class TestThermalFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = thermal_params()
        cls.datas = [F.prepare(drive(p, 200.0, seed=s)) for s in (0, 1)]
        F.split(cls.datas, 0.0, set())

    def test_heat_balance_recovered(self):
        h = TH.fit_heat(self.datas, "air")
        self.assertGreater(h["_r2_dTdt"], 0.8)
        self.assertLess(abs(h["heat_k_per_kj"] / TRUTH["heat_k_per_kj"] - 1.0), 0.15)
        # cooling and its speed term trade off at the program's near-constant speed: check the effective rate
        eff = lambda c, cv: c + cv * 14.0  # noqa: E731
        self.assertLess(abs(eff(h["cool_per_s"], h["cool_per_s_v"]) / eff(TRUTH["cool_per_s"], TRUTH["cool_per_s_v"])
                            - 1.0), 0.15)

    def test_grip_curve_recovered(self):
        R = TH.grip_rows(self.datas, base_params())
        g = TH.fit_grip(R)
        m = DynModel({**thermal_params(), "thermal": {**TRUTH, **{k: g[k] for k in
                                                                ("grip_t_ref_c", "grip_k0", "grip_k1", "grip_k2")}}})
        truth = DynModel(thermal_params())
        T = np.percentile(R[:, 0], [10, 50, 90])
        for t in T:
            self.assertLess(abs(m.thermal_grip(np.array([t]))[0] / truth.thermal_grip(np.array([t]))[0] - 1.0), 0.03)


class TestTyreTempMerge(unittest.TestCase):
    def test_merge_interpolates_and_finds_lag(self):
        n = 3000
        t_rx = 1000.0 + np.arange(n) / 60.0
        om = np.stack([20 + 10 * np.sin(t_rx / 3.0 + i) for i in range(4)], 1)
        d = {"t_rx": t_rx, "w_angular_velocity_radps": om}
        wall = np.arange(t_rx[0] - 5, t_rx[-1] + 5, 0.05)
        lag = 0.12                                  # the sampler's clock runs 0.12 s behind the bag
        s = {"wall": wall - lag, "omega": np.stack([20 + 10 * np.sin(wall / 3.0 + i) for i in range(4)], 1)}
        for k, (_, w) in TT.COLUMNS.items():
            if k not in s:
                s[k] = np.full((len(wall), w), 50.0) if w > 1 else np.full(len(wall), 15.0)
        s["core"] = np.stack([40 + wall - wall[0]] * 4, 1)
        out, info = TT.merge(d, s)
        self.assertAlmostEqual(info["lag_s"], lag, delta=0.02)
        np.testing.assert_allclose(out["tyre_core_c"][:, 0], 40 + t_rx - wall[0], atol=0.05)
        self.assertEqual(info["covered"], 1.0)


if __name__ == "__main__":
    unittest.main()
