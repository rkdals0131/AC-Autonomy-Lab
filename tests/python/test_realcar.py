"""Real-car sensor mode of dynfit (realcar.py): sensor emulation hides every privileged channel, noise-free
emulation reproduces the measured channels, and the structured stages recover a known synthetic car.
Synthetic parameters and data only."""
from __future__ import annotations

import copy
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps" / "laplab"))

import dynfit as F  # noqa: E402
import realcar as RC  # noqa: E402
from dynenv import DynModel, State, default_params  # noqa: E402


def truth_params() -> dict:
    p = default_params()
    p["loads"]["tau_s"] = 0.0
    p["loads"]["k_v2"] = [0.0] * 4
    p["powertrain"]["rolling_nm"] = 0.0
    p["powertrain"]["power_limit_w"] = 0.0
    p["powertrain"]["lsd_c0"] = p["powertrain"]["lsd_c1"] = 0.0
    p["sim"]["v_eps"] = 1.0
    return p


def synth_log(p: dict, seconds: float = 90.0, seed: int = 0) -> dict:
    """A bagdata-like log of the synthetic car driven by a varied open-loop program."""
    model = DynModel(p)
    rng = np.random.default_rng(seed)
    n = int(seconds * 60)
    s = State(1)
    s.vx = np.array([0.5])
    rows = {k: [] for k in ("x", "y", "yaw", "vx", "vy", "r", "ax", "ay", "u", "thr", "brk", "delta", "omega", "fz",
                            "fl", "ft", "alpha", "kappa")}
    f1, f2 = 0.2 + 0.1 * rng.random(), 0.7 + 0.2 * rng.random()
    for k in range(n):
        t = k / 60.0
        u = 0.5 * math.sin(2 * math.pi * f1 * t) + 0.25 * math.sin(2 * math.pi * f2 * t)
        if (t % 20.0) > 13.0:          # straight stretches (drag, brakes)
            u = 0.0
        ph = t % 8.0
        thr = 0.9 if ph < 3.0 else (0.3 if ph < 6.0 else 0.0)
        brk = 0.5 if ph > 6.8 else 0.0
        model.frame(s, np.array([u]), np.array([thr]), np.array([brk]))
        x, y = model.rear_axle_xy(s)
        for key, val in (("x", x), ("y", y), ("yaw", s.psi), ("vx", s.vx), ("vy", model.obs_vy(s)), ("r", s.r),
                         ("ax", s.ax_f), ("ay", s.ay_f), ("u", [u]), ("thr", [thr]), ("brk", [brk]),
                         ("delta", s.delta), ("omega", s.omega), ("fz", s.fz), ("fl", s.fl), ("ft", s.ft),
                         ("alpha", s.alpha), ("kappa", s.kappa)):
            rows[key].append(np.array(val, float).reshape(-1))
    a = {k: np.array(v) for k, v in rows.items()}
    a1 = {k: (v[:, 0] if v.shape[1] == 1 else v) for k, v in a.items()}
    d = {"t": np.arange(n) / 60.0, "x": a1["x"], "y": a1["y"], "yaw": a1["yaw"], "vx": a1["vx"], "vy": a1["vy"],
         "r": a1["r"], "acc": np.c_[a1["ax"], a1["ay"], np.zeros(n)], "armed": np.ones(n, bool),
         "paused": np.zeros(n, bool), "epoch": np.zeros(n, int), "gear": np.ones(n, int),
         "cmd_steer": a1["u"], "cmd_throttle": a1["thr"], "cmd_brake": a1["brk"], "throttle": a1["thr"],
         "brake": a1["brk"], "w_steering_angle_rad": a1["delta"], "w_angular_velocity_radps": a1["omega"],
         "w_load_n": a1["fz"], "w_fx": -a1["fl"], "w_fy": a1["ft"], "w_slip_angle_deg": np.degrees(a1["alpha"]),
         "w_slip_ratio": a1["kappa"], "w_loaded_radius_m": np.full((n, 4), p["powertrain"]["wheel_radius"]),
         "w_surface_grip": np.ones((n, 4)), "src": f"synth{seed}.npz"}
    return d


@pytest.mark.slow
class TestRealcar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = truth_params()
        cls.truth = [F.prepare(synth_log(cls.p, seed=s)) for s in (0, 1)]
        F.split(cls.truth, 0.0, set())

    def test_emulate_hides_privileged_channels(self):
        draws = RC.design_draws(self.p, 1.0, 0)
        e = RC.emulate(self.truth[0], self.p, draws, noise=1.0)
        for k in RC.PRIVILEGED:
            if k in e:
                self.assertTrue(np.isnan(e[k]).all(), k)
        self.assertEqual(e["sensors"], "realcar")
        self.assertFalse(np.allclose(e["vy"], self.truth[0]["vy"]))      # noisy
        self.assertFalse(np.isnan(self.truth[0]["w_load_n"]).any())       # the truth stays untouched

    def test_noise_free_emulation_reproduces_measurements(self):
        d = self.truth[0]
        draws = RC.design_draws(self.p, 0.0, 0)
        e = RC.emulate(d, self.p, draws, noise=0.0)
        for k in ("vx", "vy", "r", "x", "y", "yaw", "w_angular_velocity_radps"):
            np.testing.assert_allclose(e[k], d[k], atol=1e-12)
        np.testing.assert_allclose(e["w_steering_angle_rad"][:, 0],
                                   0.5 * (d["w_steering_angle_rad"][:, 0] + d["w_steering_angle_rad"][:, 1]))
        # the inverter torque is the reference model's drive torque (front axle = two front wheels)
        model = DynModel(self.p)
        tf, tr = model.drive_torques(d["throttle"], d["vx"], d["gear"] >= 1)
        np.testing.assert_allclose(e["motor_torque"][:, 1], tr, atol=1e-9)
        np.testing.assert_allclose(e["motor_torque"][:, 0], 2 * tf, atol=1e-9)
        # and it is the torque that drove the wheels: wheel force x radius + inertia x w_dot (away from braking)
        m = (d["brake"] < 0.01) & (d["vx"] > 3.0)
        wd = RC._seg_gradient(d["w_angular_velocity_radps"], d["t"], d["seg"])
        rec = (self.p["powertrain"]["wheel_radius"] * d["fl"][:, 2:] + self.p["powertrain"]["wheel_inertia_r"] * wd[:, 2:]).sum(1)
        self.assertLess(np.median(np.abs(rec[m] - tr[m])) / np.median(np.abs(tr[m])), 0.05)

    def test_fit_table_recovers_smooth_table(self):
        rng = np.random.default_rng(3)
        thr, v = rng.random(20000), rng.random(20000) * 20
        y = 100 * thr - 2.0 * v * thr
        tab = RC.fit_table(thr, v, y, np.ones_like(y))
        from dynenv import Table2
        pred = Table2(RC.THR_KNOTS, RC.V_KNOTS, tab.tolist())(thr, v)
        self.assertLess(np.sqrt(np.mean((pred - y) ** 2)), 2.0)   # smoothing bias

    def test_physical_loads(self):
        st = np.array([600.0, 600.0, 750.0, 750.0])
        ld = RC.physical_loads(275.0, st, 1.55, 1.2, h=0.3, roll_front=0.4)
        self.assertAlmostEqual(sum(ld["fz0"]), st.sum(), places=6)
        # lateral transfer per wheel: front + rear = m h / track; left loses load in a left turn (ay > 0)
        self.assertAlmostEqual(ld["k_ay"][1] + ld["k_ay"][3], 275.0 * 0.3 / 1.2, places=2)
        self.assertLess(ld["k_ay"][0], 0.0)
        self.assertAlmostEqual(ld["k_ax"][2], -ld["k_ax"][0])
        self.assertEqual(ld["k_v2"], [0.0] * 4)

    def test_noise_free_fit_recovers_synthetic_car(self):
        """With the true loads, Iz and powertrain, the axle-force tyre fit and the longitudinal stages recover
        the synthetic car from realcar signals only."""
        draws = RC.design_draws(self.p, 0.0, 0)
        datas = [RC.emulate(d, self.p, draws, noise=0.0) for d in self.truth]
        R = RC.fit_wheel_radius(datas)
        self.assertLess(abs(R / self.p["powertrain"]["wheel_radius"] - 1.0), 0.03)
        pt, _ = RC.fit_powertrain_rc(datas, self.p["powertrain"]["wheel_radius"], draws)
        aero = RC.fit_drag_rc(datas, self.p["chassis"]["mass"], pt)
        self.assertLess(abs(aero["drag_n_per_v2"] / self.p["aero"]["drag_n_per_v2"] - 1.0), 0.25)
        br, _ = RC.fit_brakes_rc(datas, self.p["chassis"]["mass"], pt, self.p["aero"], draws["brake_ratio"])
        self.assertLess(abs(br["front_nm"] / self.p["brakes"]["front_nm"] - 1.0), 0.15)
        params = copy.deepcopy(self.p)
        smp = RC.axle_samples(datas, params, max_n=20000)
        tf_, info = RC.fit_tyre_axle_rc(smp, 0, 700.0)
        self.assertGreater(info["r2_axle_lat_train"], 0.95)
        self.assertLess(abs(tf_["mu_y"] / self.p["tyre_front"]["mu_y"] - 1.0), 0.10)
        self.assertLess(abs(tf_["alpha_pk_deg"] / self.p["tyre_front"]["alpha_pk_deg"] - 1.0), 0.15)

    def test_spec_prior_from_example_spec(self):
        pr = F.load_spec_prior(str(ROOT / "docs" / "profiles" / "fs_spec_example.json"))
        for ax in ("front", "rear"):
            for q in ("mu_y700", "mu_x700", "ls_y", "ls_x", "alpha_pk_deg", "k_v2"):
                v, s = pr["tyre"][ax][q]
                self.assertTrue(np.isfinite(v) and s > 0.0, (ax, q))
        self.assertGreater(pr["rollout"]["chassis.iz"][1], 0.0)
        self.assertGreater(pr["load"]["cg_height_m"][0], 0.0)

    def test_prior_conflict_rule(self):
        # 10 sigma away with an identification sigma: dropped; without one (not identifiable): kept
        bad = F.prior_conflicts({"a": 1.0, "b": 1.0}, {"a": (2.0, 0.05), "b": (2.0, 0.05)}, {"a": 0.05, "b": None})
        self.assertIn("a", bad)
        self.assertNotIn("b", bad)
        self.assertEqual(F.prior_conflicts({"a": 1.0}, {"a": (1.05, 0.05)}, {"a": 0.05}), {})

    def test_penalized_axle_fit_follows_a_tight_prior(self):
        draws = RC.design_draws(self.p, 0.0, 0)
        datas = [RC.emulate(d, self.p, draws, noise=0.0) for d in self.truth]
        smp = RC.axle_samples(datas, copy.deepcopy(self.p), max_n=8000)
        free, _ = RC.fit_tyre_axle_rc(smp, 0, 700.0)
        target = max(0.6, free["ls_y"] - 0.15)
        pen, info = RC.fit_tyre_axle_rc(smp, 0, 700.0, x0=free, prior={"ls_y": (target, 0.005)}, prior_weight=100.0)
        self.assertLess(abs(pen["ls_y"] - target), abs(free["ls_y"] - target))
        self.assertIn("prior_z", info)

    def test_simulate_starts_relaxation_from_nan(self):
        draws = RC.design_draws(self.p, 0.0, 0)
        datas = [RC.emulate(d, self.p, draws, noise=0.0) for d in self.truth]
        p = copy.deepcopy(self.p)
        p["format"] = "laplab-dynenv/2"
        p["tyre_front"]["relax_m"] = p["tyre_rear"]["relax_m"] = 0.2
        p["steering"]["compliance_tau_s"] = 0.01
        starts = F.rollout_starts(datas, "train", 30, 60, max_n=20)
        pred, true = F.simulate(p, datas, starts, 30)
        self.assertTrue(np.isfinite(pred["x"]).all())


if __name__ == "__main__":
    unittest.main()
