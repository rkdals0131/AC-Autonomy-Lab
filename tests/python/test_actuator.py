"""apps/laplab actuator.py and its consumers (DynEnv block, ActuatedDriver / bench candidates, trim slew, MPC
limits, DR sampler, sysid catalog options, identification): synthetic data and dynenv.default_params only."""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
import unittest
from collections import deque
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import actuator as A  # noqa: E402
import bench  # noqa: E402
import maneuvers as mv  # noqa: E402
import sysid_catalog as sc  # noqa: E402
from courses import make_course  # noqa: E402
from driver import Command, Obs, VehicleInfo, default_params  # noqa: E402
from dynenv import DynEnv, DynModel, State, default_params as dyn_defaults, load_params, save_params  # noqa: E402

DT = 1.0 / 60.0
EXAMPLE = REPO / "docs" / "profiles" / "fs_eps_example.json"
FULL = {"steer": {"delay_s": 0.05, "model": "second_order", "wn_rad_s": 20.0, "zeta": 0.7, "rate_max": 1.5,
                  "rate_derate": {"k_v": 0.01, "k_ay": 0.02, "min_frac": 0.3, "v_knots": [0.0, 5.0],
                                  "v_scale": [0.6, 1.0]},
                  "backlash": 0.01, "deadzone": 0.003},
        "throttle": {"delay_s": 0.0167, "tau_s": 0.05, "rate_up": 5.0, "rate_down": 8.0},
        "brake": {"tau_s": 0.1, "rate_up": 3.0}}


def profile(block=None, **kw) -> dict:
    return {"format": A.PROFILE_FORMAT, "name": "t", "actuator": copy.deepcopy(block if block is not None else FULL),
            **kw}


def cmds(n: int = 360):
    out = []
    for k in range(n):
        t = k * DT
        out.append(Command(steer=0.35 * math.sin(1.7 * t) + (0.25 if k > 180 else 0.0),
                           throttle=min(1.0, t / 2.0) if k < 260 else 0.0, brake=0.6 if k >= 260 else 0.0,
                           gear=1 if k == 0 else -2))
    return out


def ref_run(p: dict, seq, pre=None):
    """DynEnv.step as it was before the actuator block (delay queues -> model.frame), optionally with a
    pre-processing of each command from the current state (pre(cmd, state) -> cmd)."""
    m = DynModel(p)
    s = State(1)
    m.set_rear_axle_pose(s, np.array([0.0]), np.array([0.0]), np.array([0.0]))
    s.fz[:] = m.loads(s)
    s.gear_on[:] = False
    hold = Command(steer=0.0, throttle=0.0, brake=1.0, gear=-2)
    qs = deque([hold] * int(p["steering"].get("delay_frames", 1)))
    qp = deque([hold] * int(p["powertrain"].get("delay_frames", 1)))
    gear, out = 0, []
    for c in seq:
        if pre is not None:
            c = pre(c, s)
        qs.append(c)
        qp.append(c)
        cs, cp = qs.popleft(), qp.popleft()
        if cp.gear is not None and cp.gear >= 0:
            gear = min(int(cp.gear), 1)
        s.gear_on[:] = gear >= 1
        m.frame(s, np.array([cs.steer]), np.array([cp.throttle]), np.array([cp.brake]))
        out.append((s.X[0], s.Y[0], s.psi[0], s.vx[0], s.vy[0], s.r[0]))
    return np.array(out)


def env_run(env: DynEnv, seq):
    env.reset(0.0, 0.0, 0.0)
    out = []
    for c in seq:
        env.step(c)
        s = env.s
        out.append((s.X[0], s.Y[0], s.psi[0], s.vx[0], s.vy[0], s.r[0]))
    return np.array(out)


def v2_params() -> dict:
    p = dyn_defaults()
    p["format"] = "laplab-dynenv/2"
    p["steering"]["compliance_tau_s"] = 0.012
    p["tyre_front"]["relax_m"] = 0.3
    p["tyre_rear"]["mu_y_v2"] = 5e-4
    return p


# ============================================================================ the model
class ActuatorModelTests(unittest.TestCase):
    def test_identity_default(self):
        c = Command(steer=0.3, throttle=0.4, brake=0.1, gear=1)
        for blk in (None, {}, {"steer": {}}, {"steer": {"model": "none"}, "throttle": {}, "brake": {"tau_s": 0}},
                    profile({})):
            a = A.Actuator(blk)
            self.assertTrue(a.identity)
            self.assertIs(a.apply(c, v=10.0, ay=5.0), c)
            u = np.array([0.1, -0.2])
            s, t, b = a.step(u, u, u)
            self.assertIs(s, u)
        self.assertTrue(A.is_identity({"steer": {"limit": 1.0}}))
        self.assertFalse(A.is_identity(FULL))

    def test_rate_limit_and_delay(self):
        a = A.Actuator({"steer": {"rate_max": 2.0}})
        out = [float(a.step(0.0, 0, 0)[0][0])] + [float(a.step(1.0, 0, 0)[0][0]) for _ in range(40)]
        for k, y in enumerate(out):
            self.assertAlmostEqual(y, min(1.0, 2.0 * k * DT), places=9)
        a = A.Actuator({"steer": {"delay_s": 0.05}})            # 3 frames
        u = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        y = [float(a.step(x, 0, 0)[0][0]) for x in u]
        self.assertEqual(y, [0.0, 0.0, 0.0, 0.0, 0.1, 0.2, 0.3])

    def test_rate_derating(self):
        bank = A.SteerBank(FULL["steer"], 1)
        self.assertAlmostEqual(float(bank.rate_at(0.0, 0.0)[0]), 1.5 * 0.6)            # standstill table
        self.assertAlmostEqual(float(bank.rate_at(10.0, 5.0)[0]), 1.5 * (1 - 0.1 - 0.1))
        self.assertAlmostEqual(float(bank.rate_at(10.0, -5.0)[0]), float(bank.rate_at(-10.0, 5.0)[0]))
        self.assertAlmostEqual(float(bank.rate_at(40.0, 30.0)[0]), 1.5 * 0.3)          # floor
        self.assertTrue(math.isinf(float(A.SteerBank({"model": "none"}, 1).rate_at(5, 5)[0])))

    def test_backlash(self):
        a = A.Actuator({"steer": {"backlash": 0.1}})
        up = [float(a.step(x, 0, 0)[0][0]) for x in np.linspace(0.0, 0.5, 11)]
        self.assertAlmostEqual(up[-1], 0.45, places=9)                 # lags by half the play going up
        down = [float(a.step(x, 0, 0)[0][0]) for x in np.linspace(0.5, 0.35, 4)]
        self.assertTrue(all(abs(d - 0.45) < 1e-12 for d in down[:3]))  # reversal: holds through the play
        self.assertAlmostEqual(float(a.step(0.0, 0, 0)[0][0]), 0.05, places=9)

    def test_deadzone(self):
        a = A.Actuator({"steer": {"deadzone": 0.02}})
        a.step(0.0, 0, 0)
        self.assertEqual(float(a.step(0.015, 0, 0)[0][0]), 0.0)
        self.assertAlmostEqual(float(a.step(0.1, 0, 0)[0][0]), 0.08, places=12)

    def test_first_and_second_order(self):
        a = A.Actuator({"steer": {"model": "first_order", "tau_s": 0.1}})
        a.step(0.0, 0, 0)
        y = [float(a.step(0.5, 0, 0)[0][0]) for _ in range(6)]           # 0.1 s
        self.assertAlmostEqual(y[-1], 0.5 * (1 - math.exp(-1.0)), places=6)

        def step_resp(zeta):
            b = A.Actuator({"steer": {"model": "second_order", "wn_rad_s": 20.0, "zeta": zeta}})
            b.step(0.0, 0, 0)
            return np.array([float(b.step(0.4, 0, 0)[0][0]) for _ in range(120)])
        r5, r1 = step_resp(0.5), step_resp(1.0)
        self.assertGreater(r5.max(), 0.4 * 1.10)                        # ~16 % overshoot at zeta 0.5
        self.assertLessEqual(r1.max(), 0.4 + 1e-6)
        self.assertAlmostEqual(r5[-1], 0.4, places=3)
        self.assertAlmostEqual(r1[-1], 0.4, places=3)
        c = A.Actuator({"steer": {"model": "second_order", "wn_rad_s": 60.0, "zeta": 0.8, "rate_max": 1.0}})
        c.step(0.0, 0, 0)
        y = np.array([float(c.step(1.0, 0, 0)[0][0]) for _ in range(30)])
        self.assertLessEqual(np.abs(np.diff(np.r_[0.0, y])).max(), 1.0 * DT + 1e-12)  # rate bound holds

    def test_pedals(self):
        a = A.Actuator({"throttle": {"rate_up": 2.0, "rate_down": 6.0}, "brake": {"tau_s": 0.1}})
        a.step(0.0, 0.0, 0.0)
        t = [float(a.step(0.0, 1.0, 1.0)[1][0]) for _ in range(30)]
        self.assertAlmostEqual(t[9], 10 * 2.0 * DT, places=9)
        self.assertAlmostEqual(t[-1], 1.0, places=9)
        d = [float(a.step(0.0, 0.0, 0.0)[1][0]) for _ in range(5)]
        self.assertAlmostEqual(d[0], 1.0 - 6.0 * DT, places=9)
        b = A.Actuator({"brake": {"tau_s": 0.1}})
        b.step(0.0, 0.0, 0.0)
        y = [float(b.step(0.0, 0.0, 1.5)[2][0]) for _ in range(200)]
        self.assertLessEqual(max(y), 1.0)                                # clipped to [0, 1]

    def test_batch_shapes_and_per_column_params(self):
        n = 5
        a = A.Actuator(FULL, n=n)
        u = np.linspace(-0.5, 0.5, n)
        s, t, b = a.step(u, np.full(n, 0.3), np.zeros(n), v=np.full(n, 5.0), ay=np.zeros(n))
        self.assertEqual((s.shape, t.shape, b.shape), ((n,), (n,), (n,)))
        bank = A.SteerBank({"delay_s": np.array([0.0, DT, 2 * DT]), "rate_max": np.array([0.0, 1.0, 3.0])}, 3)
        bank.step(np.zeros(3))
        y1 = bank.step(np.ones(3))
        y2 = bank.step(np.ones(3))
        self.assertAlmostEqual(float(y1[0]), 1.0)
        self.assertEqual(float(y1[1]), 0.0)                              # one frame of delay
        self.assertAlmostEqual(float(y2[1]), DT, places=12)              # then the 1/s rate
        self.assertEqual(float(y2[2]), 0.0)

    def test_mirror_symmetry(self):
        rng = np.random.default_rng(3)
        u = np.cumsum(rng.normal(0, 0.03, 400)).clip(-0.9, 0.9)
        v = 8.0 + 4.0 * np.sin(np.arange(400) / 50.0)
        ay = 6.0 * np.sin(np.arange(400) / 30.0)
        a, b = A.Actuator(FULL), A.Actuator(FULL)
        ya = np.array([float(a.step(x, 0.0, 0.0, v=vv, ay=aa)[0][0]) for x, vv, aa in zip(u, v, ay)])
        yb = np.array([float(b.step(-x, 0.0, 0.0, v=vv, ay=-aa)[0][0]) for x, vv, aa in zip(u, v, ay)])
        np.testing.assert_array_equal(ya, -yb)
        self.assertGreater(np.abs(ya - u).max(), 0.01)                   # it does something


# ============================================================================ profile
class ProfileTests(unittest.TestCase):
    def test_example_profile_loads(self):
        p = A.load_profile(EXAMPLE)
        self.assertEqual(p["format"], A.PROFILE_FORMAT)
        self.assertIn("ILLUSTRATION", p["notes"])
        self.assertFalse(A.Actuator(p).identity)

    def test_validation(self):
        A.validate_profile(profile())
        bad = [
            {**profile(), "format": "x"},
            profile({"steer": {"model": "third_order"}}),
            profile({"steer": {"rate_mx": 2.0}}),                             # typo
            profile({"wheel": {}}),
            profile({"steer": {"model": "second_order"}}),                    # needs wn
            profile({"steer": {"model": "first_order", "tau_s": 0}}),
            profile({"steer": {"rate_max": -1.0}}),
            profile({"steer": {"rate_derate": {"min_frac": 0.0}}}),
            profile({"steer": {"rate_derate": {"v_knots": [0, 1]}}}),
            profile({"throttle": {"lag": 0.1}}),
            profile(dr={"steer.rate": {"scale": [0.5, 1]}}),
            profile(dr={"steer.rate_max": {"scale": [1.2, 0.5]}}),
            profile(dr={"steer.rate_max": {"scale": [0.5, 1], "range": [0, 1]}}),
            profile(dr={"steer.delay_s": {"add": [0, 0.1], "log": True}}),
            {**profile(), "extra": 1},
        ]
        for p in bad:
            with self.assertRaises(ValueError, msg=json.dumps(p)[:120]):
                A.validate_profile(p)

    def test_sample_profile(self):
        p = A.load_profile(EXAMPLE)
        d1 = A.sample_profile(p, np.random.default_rng(7))
        d2 = A.sample_profile(p, np.random.default_rng(7))
        self.assertEqual(d1, d2)
        self.assertNotIn("dr", d1)
        st0, st1 = p["actuator"]["steer"], d1["actuator"]["steer"]
        self.assertTrue(0.7 * st0["rate_max"] - 1e-9 <= st1["rate_max"] <= 1.3 * st0["rate_max"] + 1e-9)
        self.assertTrue(st0["delay_s"] <= st1["delay_s"] <= st0["delay_s"] + 0.034 + 1e-9)
        self.assertTrue(0.6 <= st1["zeta"] <= 1.0)
        self.assertIn("steer.rate_max", d1["sampled_from"]["draw"])
        self.assertIsNot(p["actuator"], d1["actuator"])
        self.assertEqual(p["actuator"]["steer"]["rate_max"], st0["rate_max"])   # the input is not changed
        draws = [A.sample_profile(p, np.random.default_rng(s))["actuator"]["steer"]["rate_max"] for s in range(20)]
        self.assertGreater(np.std(draws), 0.05)

    def test_attach(self):
        m = dyn_defaults()
        m2 = A.attach(m, profile())
        self.assertIn("actuator", m2)
        self.assertNotIn("actuator", m)
        self.assertNotIn("actuator", A.attach(m2, profile({})))


# ============================================================================ DynEnv block
class DynEnvBlockTests(unittest.TestCase):
    def test_v1_v2_files_unchanged_without_block(self):
        seq = cmds()
        with tempfile.TemporaryDirectory() as td:
            for name, p in (("v1", dyn_defaults()), ("v2", v2_params())):
                f = Path(td) / f"{name}.json"
                save_params(p, f)
                q = load_params(f)
                self.assertEqual(q["format"], p["format"])
                env = DynEnv(q)
                self.assertIsNone(env.actuator)
                ref = ref_run(q, seq)
                np.testing.assert_array_equal(env_run(env, seq), ref)
                # an identity block, saved and loaded, is the same model
                qi = copy.deepcopy(q)
                qi["actuator"] = {"steer": {"model": "none", "rate_max": 0}, "throttle": {}}
                fi = Path(td) / f"{name}_id.json"
                save_params(qi, fi)
                env_i = DynEnv(load_params(fi))
                self.assertIsNone(env_i.actuator)
                np.testing.assert_array_equal(env_run(env_i, seq), ref)

    def test_block_applies_before_the_transport_delay(self):
        seq = cmds()
        for p in (dyn_defaults(), v2_params()):
            pa = A.attach(p, profile())
            act = A.Actuator(FULL, 1, p["sim"]["dt"])
            ref = ref_run(pa, seq, pre=lambda c, s: act.apply(c, v=float(s.vx[0]), ay=float(s.ay_f[0])))
            got = env_run(DynEnv(pa), seq)
            np.testing.assert_array_equal(got, ref)
            self.assertGreater(np.abs(got - ref_run(p, seq)).max(), 0.05)
            # reset() restarts the actuator: a second episode is the same
            env = DynEnv(pa)
            np.testing.assert_array_equal(env_run(env, seq), env_run(env, seq))


# ============================================================================ harness: virtual actuator
class ConstDriver:
    def __init__(self):
        self.stop_mode = False
        self.told = None
        self.log = {"x": 1.0}

    def reset(self):
        self.k = 0

    def predicted_time(self):
        return 1.0

    def set_actuator(self, prof):
        self.told = prof

    def act(self, o):
        self.k += 1
        return Command(steer=0.4 if self.k > 30 else 0.0, throttle=0.5, brake=0.0, gear=1 if o.gear <= 0 else -2)


def drive(env, drv, n=200):
    o = env.reset(0.0, 0.0, 0.0)
    drv.reset()
    out = []
    for _ in range(n):
        c = drv.act(o)
        o = env.step(c)
        out.append((o.x, o.y, o.vx, c.steer, c.throttle))
    return np.array(out)


class HarnessTests(unittest.TestCase):
    def test_actuated_driver(self):
        inner = ConstDriver()
        d = A.ActuatedDriver(inner, profile(), source="x.json")
        self.assertIs(inner.told["actuator"], d.profile["actuator"])
        res = drive(DynEnv(), d)
        self.assertLess(res[31, 3], 0.4)                                  # rate-limited steering
        self.assertAlmostEqual(res[-1, 3], 0.4, places=2)
        lg = d.log
        self.assertEqual((lg["x"], lg["act_cmd_steer"]), (1.0, 0.4))
        s = d.act_summary()
        self.assertGreater(s["steer_lag_max"], 0.1)
        self.assertGreater(s["rate_sat_share"], 0.0)
        d.stop_mode = True
        self.assertTrue(inner.stop_mode)
        self.assertEqual(d.predicted_time(), 1.0)
        self.assertEqual(d.k, inner.k)                                    # attributes pass through
        ident = A.ActuatedDriver(ConstDriver(), profile({}))
        np.testing.assert_array_equal(drive(DynEnv(), ident), drive(DynEnv(), ConstDriver()))

    def test_no_double_apply(self):
        """Profile wrapper = the real car's actuator; a model's own block is bypassed, so a DynEnv with the block
        and a DynEnv without it give the same run behind the same profile."""
        m = A.attach(dyn_defaults(), profile())
        env_b = DynEnv(m)
        self.assertIsNotNone(env_b.actuator)
        self.assertEqual(A.bypass_plant_block(env_b), {"plant_block": "bypassed"})
        self.assertIsNone(env_b.actuator)
        self.assertEqual(A.bypass_plant_block(DynEnv()), {"plant_block": "none"})
        a = drive(env_b, A.ActuatedDriver(ConstDriver(), profile()))
        b = drive(DynEnv(), A.ActuatedDriver(ConstDriver(), profile()))
        np.testing.assert_array_equal(a, b)
        # without the bypass the actuator would apply twice (different run)
        c = drive(DynEnv(m), A.ActuatedDriver(ConstDriver(), profile()))
        self.assertGreater(np.abs(a[:, :3] - c[:, :3]).max(), 1e-3)

        class Wrap:
            def __init__(self, env):
                self.env = env
        self.assertEqual(A.bypass_plant_block(Wrap(DynEnv(m))), {"plant_block": "bypassed"})

    def test_candidate_spec_and_bench_row(self):
        c = bench.Candidate.from_spec(f"name=a,driver=launch,act_profile={EXAMPLE}")
        self.assertEqual(c.act_profile, str(EXAMPLE))
        self.assertIn("act_profile=", c.spec())
        self.assertEqual(bench.as_candidate(asdict(c)).act_profile, str(EXAMPLE))
        self.assertEqual(bench.Candidate.from_spec("name=b,driver=launch").act_profile, "")
        veh = VehicleInfo()
        course = make_course("accel_std", veh, event="accel")
        path = course.path(default_params())
        drv, _ = bench.driver_stack(c, path, veh, default_params(), course, None)
        self.assertEqual(type(drv).__name__, "ActuatedDriver")
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "m.json"
            save_params(A.attach(dyn_defaults(), profile()), f)
            job = {"candidate": asdict(c), "event": bench.parse_event("accel:accel_std"),
                   "env": bench.parse_env(f"dyn:{f}"), "cond_name": "nominal", "cond": bench.CONDITIONS["nominal"],
                   "seed": 0}
            row = bench.run_job(job)
            self.assertEqual(row["act"]["plant_block"], "bypassed")
            self.assertGreater(row["act"]["frames"], 10)
            job["candidate"] = asdict(bench.Candidate(name="b", driver="launch"))
            self.assertNotIn("act", bench.run_job(job))
            bench._MODEL_CACHE.pop(str(f), None)


# ============================================================================ trim slew
class TrimSlewTests(unittest.TestCase):
    def _run(self, params, n=420):
        from trim import TrimDriver
        env = DynEnv()
        course = make_course("skidpad_std", env.vehicle, event="skidpad", scoring="fs", driver="trim")
        path = course.path(params)
        d = TrimDriver(path, env.vehicle, params)
        o = env.reset(*course.start_pose(path))
        d.reset()
        out = []
        for _ in range(n):
            c = d.act(o)
            o = env.step(c)
            out.append((c.steer, c.throttle, c.brake, o.x, o.y))
        return np.array(out)

    def test_off_is_identical_and_on_limits(self):
        p = default_params()
        base = self._run(dict(p))
        np.testing.assert_array_equal(base, self._run({**p, "tr_steer_rate": 0.0}))
        lim = self._run({**p, "tr_steer_rate": 0.3})
        self.assertLessEqual(np.abs(np.diff(lim[:, 0])).max(), 0.3 * DT + 1e-9)
        self.assertGreater(np.abs(np.diff(base[:, 0])).max(), 0.3 * DT)


# ============================================================================ MPC limits
class MpcLimitTests(unittest.TestCase):
    def test_limits(self):
        m = dyn_defaults()
        lim = A.mpc_limits(profile(), m, v=10.0, ay=5.0)
        a1 = m["steering"]["poly_fl"][0]
        r = 1.5 * (1 - 0.1 - 0.1)
        self.assertAlmostEqual(lim["steer_rate"], r)
        self.assertAlmostEqual(lim["ddelta_max"], r * a1)          # a3 = 0: slope a1 everywhere
        self.assertEqual(lim["steer_delay_frames"], 3)
        self.assertEqual(lim["pedal_delay_frames"], 1)
        self.assertAlmostEqual(lim["dfx_max"], min(5.0 * lim["f_drive_n"], 3.0 * lim["f_brake_n"]))
        none = A.mpc_limits(profile({}), m)
        self.assertIsNone(none["ddelta_max"])
        self.assertIsNone(none["dfx_max"])
        m3 = copy.deepcopy(m)
        m3["steering"]["poly_fl"] = [0.5, 0.0, -0.1]
        smin, s0 = A.steer_slope(m3)
        self.assertAlmostEqual(smin, 0.5 - 0.3)
        self.assertAlmostEqual(s0, 0.5)
        self.assertAlmostEqual(A.trim_steer_rate(profile(), 10.0, 5.0, margin=0.9), round(0.9 * r, 4))
        self.assertEqual(A.trim_steer_rate(profile({})), 0.0)


# ============================================================================ sysid options
AREA = mv.Area(-10.0, 240.0, -160.0, 160.0)
PROBE = sc.Probe(v_top=30.0, ay_lim=14.0, ax_brake=11.0, a_launch=5.0)


class SysidActuatorTests(unittest.TestCase):
    def test_default_catalog_unchanged(self):
        veh = VehicleInfo()
        base = sc.build_catalog(PROBE, AREA, veh)
        self.assertEqual(sc.build_catalog_act(PROBE, AREA, veh, act=None), base)
        self.assertEqual(sc.build_catalog_act(PROBE, AREA, veh, act={}), base)
        ids = [r["id"] for r in sc.expand(base)]
        self.assertEqual(ids, [r["id"] for r in sc.expand(sc.build_catalog(PROBE, AREA, veh))])
        self.assertFalse(set(sc.ACT_KINDS) & set(sc.KINDS))
        self.assertTrue(all(len(k) <= 16 for k in sc.ACT_KINDS))

    def test_probe_and_shaping(self):
        veh = VehicleInfo()
        base = sc.build_catalog(PROBE, AREA, veh)
        cat = sc.build_catalog_act(PROBE, AREA, veh, act={"probe": True, "steer_rate": 1.5, "margin": 0.8})
        n_act = sum(e["kind"] in sc.ACT_KINDS for e in cat)
        self.assertGreater(n_act, 10)
        self.assertTrue(all(e["kind"] in sc.ACT_KINDS for e in cat[:n_act]))      # the probe comes first
        self.assertEqual({e["role"] for e in cat[:n_act]}, {"act_probe"})
        rest = cat[n_act:]
        self.assertEqual(len(rest), len(base))
        for a, b in zip(rest, base):
            if a["kind"] in ("step_steer", "steer_prbs"):
                self.assertEqual(a["params"]["slew"], 1.2)
                if a["kind"] == "steer_prbs":
                    self.assertGreaterEqual(a["params"]["tb_s"], 4.0 * a["params"]["amp"] / 1.2 - 1e-9)
            else:
                self.assertEqual(a, b)
        self.assertNotIn("slew", base[[e["kind"] for e in base].index("step_steer")]["params"])   # not mutated
        self.assertTrue(all(sc.excites(e["kind"]) for e in cat))

    def test_act_maneuvers_and_slew_in_dynenv(self):
        import campaign as cp
        env = DynEnv()
        lanes = sc.Lanes.of(AREA)
        cfg = cp.RunConfig()
        e = sc.entry("act_ramp", "actuator", v=0.0, amp=0.5, rate=2.0, fade_s=0.0, dur_s=2.0, settle_s=0.5)
        rec = cp.run_one(env, sc.make(e["kind"], **e["params"]), AREA, env.vehicle, cfg, lanes)
        self.assertEqual(rec["status"], "ok")
        st = np.array([r[7] for r in rec["traj"]])
        self.assertAlmostEqual(np.abs(st).max(), 0.5, delta=0.11)                    # 10 Hz samples of the wave
        self.assertLess(rec["v_max"], 0.3)
        e = sc.entry("act_chirp", "actuator", v=8.0, amp=0.03, f0=0.5, f1=8.0, dur_s=4.0, path="circle", r=60.0,
                     dir=1, lam_weak=30.0)
        rec = cp.run_one(env, sc.make(e["kind"], **e["params"]), AREA, env.vehicle, cfg, lanes)
        self.assertIn(rec["status"], ("ok", "truncated"))
        self.assertIn("excite", rec["marks"])
        # rate-limited step: the step command rises at the slew rate
        m = sc.make("step_steer", v=8.0, amp=0.3, hold_s=1.0, slew=1.0)
        m.setup(AREA, env.vehicle)
        m.lanes_obj = lanes
        o = env.reset(*m.start_pose())
        prev, dmax, t_prev = None, 0.0, None
        for _ in range(900):
            c, done = m.act(o)
            if done:
                break
            if prev is not None and m.phase == "step":
                dmax = max(dmax, abs(c.steer - prev) / (o.t - t_prev))
            prev, t_prev = c.steer, o.t
            o = env.step(c)
        self.assertEqual(m.phase, "step")
        self.assertLessEqual(dmax, 1.0 + 1e-6)

    def test_campaign_act_config(self):
        import campaign as cp
        a = cp.act_config({"probe": True, "profile": str(EXAMPLE)}, PROBE)
        p = A.load_profile(EXAMPLE)
        want = min(A.steer_rate(p, 0, 0), A.steer_rate(p, 0.7 * PROBE.v_top, 0.5 * PROBE.ay_lim))
        self.assertAlmostEqual(a["steer_rate"], round(want, 4))
        self.assertTrue(a["probe"])
        self.assertEqual(cp.act_config({"steer_rate": 2.0}, PROBE)["steer_rate"], 2.0)
        self.assertGreater(cp.estimate_s({"kind": "act_ramp", "params": {"v": 0.0, "dur_s": 4.0}}, PROBE), 4.0)


# ============================================================================ identification
class IdentTests(unittest.TestCase):
    def test_recovers_delay_rate_lag(self):
        true = {"delay_s": 2 * DT, "model": "first_order", "tau_s": 0.04, "rate_max": 1.5}
        rng = np.random.default_rng(1)
        u, mask = [], []
        for rate in (0.5, 1.0, 3.0, 6.0):                 # ramps, some above the rate limit
            amp = 0.4
            n = int(2 * 4 * amp / rate / DT) + 40
            t = np.arange(n) * DT
            x = (t * rate / amp) % 4.0
            u.append(amp * np.where(x < 1, x, np.where(x < 3, 2 - x, x - 4)))
            mask.append(np.r_[np.ones(n - 1, bool), False])
        t = np.arange(400) * DT
        u.append(0.05 * np.sin(2 * np.pi * (0.5 + 0.8 * t) * t))
        mask.append(np.r_[np.ones(399, bool), False])
        u, mask = np.concatenate(u), np.concatenate(mask)
        meas = np.full(len(u), np.nan)
        for a, b in A._segments(mask, 2):
            bank = A.SteerBank(true, 1, DT)
            for k in range(a, b):
                meas[k] = bank.step(u[k])[0]
        meas = meas + rng.normal(0, 2e-4, len(u))
        blk = A.identify_channel(u, meas, DT, mask=mask, channel="steer", order=1, backlash=(0.0, 0.005))
        self.assertAlmostEqual(blk["delay_s"], 2 * DT, places=4)
        self.assertAlmostEqual(blk["rate_max"], 1.5, delta=0.2)
        self.assertLess(abs(blk["tau_s"] - 0.04), 0.025)
        self.assertLess(blk["_rms"], 0.2 * blk["_rms_identity"])
        A.validate_block({"steer": {k: v for k, v in blk.items() if not k.startswith("_")}})

    def test_rate_load_and_pedal(self):
        rows_v, rows_ay = [8.0, 12.0, 4.0, 15.0], [2.0, 8.0, 0.0, 10.0]
        st = {"rate_max": 2.0, "rate_derate": {"k_v": 0.01, "k_ay": 0.03, "min_frac": 0.2}}
        U, M, V, AY = [], [], [], []
        for v, ay in zip(rows_v, rows_ay):
            n = 200
            t = np.arange(n) * DT
            x = (t * 6.0 / 0.4) % 4.0
            U.append(0.4 * np.where(x < 1, x, np.where(x < 3, 2 - x, x - 4)))
            bank = A.SteerBank(st, 1, DT)
            M.append(np.array([bank.step(uu, v, ay)[0] for uu in U[-1]]))
            V.append(np.full(n, v))
            AY.append(np.full(n, ay))
        mask = np.concatenate([np.r_[np.ones(199, bool), False]] * 4)
        res = A.identify_rate_load(np.concatenate(U), np.concatenate(M), DT, np.concatenate(V), np.concatenate(AY),
                                   mask)
        self.assertAlmostEqual(res["rate_max"], 2.0, delta=0.1)
        self.assertAlmostEqual(res["rate_derate"]["k_ay"], 0.03, delta=0.008)
        # pedal: lag + delay
        pb = A.PedalBank({"delay_s": DT, "tau_s": 0.08}, 1, DT)
        cmd = np.r_[np.zeros(30), np.ones(90), 0.3 * np.ones(90)]
        meas = np.array([pb.step(c)[0] for c in cmd])
        blk = A.identify_channel(cmd, meas, DT, channel="throttle")
        self.assertAlmostEqual(blk["delay_s"], DT, places=5)
        self.assertEqual(blk["tau_s"], 0.08)

    def test_wheel_to_norm(self):
        m = dyn_defaults()
        m["steering"]["poly_fl"] = [0.4, 0.01, -0.05]
        u = np.linspace(-1, 1, 21)
        d = 0.4 * u - 0.05 * u ** 3
        np.testing.assert_allclose(A.wheel_to_norm(m, d), u, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
