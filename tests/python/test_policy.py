"""Policy contract (docs/09_policy_contract.md): observation builder, action conversion, ONNX export / metadata /
PolicyDriver, datasets. Synthetic tracks and the synthetic DynEnv defaults only."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from driver import Command, Obs, PathDriver, VehicleInfo, default_params  # noqa: E402
from dynenv import DynEnv  # noqa: E402
from estimator import StateEstimator, estimator_config  # noqa: E402
from policy import contract as C  # noqa: E402
from policy import dataset as D  # noqa: E402
from track import oval_track  # noqa: E402

try:
    import onnxruntime  # noqa: F401
    import torch
    from policy import export as X
    from policy.driver import PolicyDriver, factory
    HAVE_ORT = True
except ImportError:      # pragma: no cover
    HAVE_ORT = False


def game_format(o: Obs, t_offset: float = 1234.5) -> Obs:
    """The same state as the relay's Obs would carry it: another clock origin, the wheel slip ratios (WheelState, as
    plain floats; v4 reads them) but no slip angles or loads, gear/rpm from the vehicle state, plain floats."""
    sr = None if o.slip_ratio is None else tuple(float(v) for v in o.slip_ratio)
    return Obs(t=o.t + t_offset, x=float(np.float64(o.x)), y=float(o.y), yaw=float(o.yaw), vx=float(o.vx),
               vy=float(o.vy), yaw_rate=float(o.yaw_rate), gear=3, rpm=7000.0, slip_ratio=sr, slip_angle_deg=None,
               wheel_load_n=None, stamp=None, steer_meas=o.steer_meas)


def drive_dyn(frames: int = 240):
    """A PathDriver on the oval in DynEnv: (track, obs list, command list, env)."""
    trk = oval_track()
    env = DynEnv()
    drv = PathDriver(trk, env.vehicle, default_params())
    x0, y0 = trk.point_at(0.0)
    o = env.reset(x0, y0, float(trk.seg_heading[0]))
    drv.reset()
    obs, cmds = [], []
    for _ in range(frames):
        c = drv.act(o)
        obs.append(o)
        cmds.append(c)
        o = env.step(c)
    return trk, obs, cmds, env


class ContractTests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(C.OBS_SIZE, 92)
        self.assertEqual(tuple(C.obs_size(v) for v in (1, 2, 3, 4)), (74, 74, 76, 92))
        self.assertEqual(len(C.OBS_NAMES), C.OBS_SIZE)
        self.assertEqual(C.OBS_NAMES[C.OBS_MEAS_AT:C.OBS_V4_AT], ("steer_meas", "steer_meas_rate"))
        self.assertEqual(C.OBS_NAMES[C.OBS_V4_AT:C.OBS_V4_AT + 5], ("sr_fl", "sr_fr", "sr_rl", "sr_rr", "vy@-6"))
        self.assertEqual(C.obs_layout_hash(2), "b4f1433a9e7c")      # the v1/v2 layout as exported before v3
        self.assertEqual(C.obs_layout_hash(3), "cb512676bf6a")      # the v3 layout as exported before v4
        self.assertEqual(C.obs_layout_hash(1), C.obs_layout_hash(2))
        self.assertNotEqual(C.obs_layout_hash(3), C.obs_layout_hash(2))
        self.assertNotEqual(C.obs_layout_hash(4), C.obs_layout_hash(3))
        self.assertEqual(C.OBS_NAMES[C.OBS_PREVIEW_AT], "e_y@0")
        self.assertEqual(C.OBS_NAMES[C.OBS_EVENT_AT], "event_circuit")
        self.assertEqual(len(C.obs_layout_hash()), 12)
        self.assertEqual(C.event_index("launch"), C.EVENTS.index("accel"))
        with self.assertRaises(ValueError):
            C.event_index("drag")

    def test_dyn_and_game_format_give_identical_vectors(self):
        trk, obs, cmds, env = drive_dyn(240)
        for spec in (None, "st"):
            h1, h2 = C.ObsHistory(event="circuit"), C.ObsHistory(event="circuit")
            e1 = StateEstimator(env.vehicle, env.params, estimator_config(spec)) if spec else None
            e2 = StateEstimator(env.vehicle, env.params, estimator_config(spec)) if spec else None
            for o, c in zip(obs, cmds):
                s1 = e1.update(o) if e1 else o
                s2 = e2.update(game_format(o)) if e2 else game_format(o)
                v1 = C.build_obs(s1, trk, None, h1)
                v2 = C.build_obs(s2, trk, None, h2)
                self.assertTrue(np.array_equal(v1, v2), f"{spec}: {np.abs(v1 - v2).max()}")
                self.assertEqual(v1.dtype, np.float32)
                for h, e in ((h1, e1), (h2, e2)):
                    h.push(c)
                    if e:
                        e.commit(c)

    def test_geometry(self):
        trk = oval_track()
        x0, y0 = trk.point_at(10.0)
        h = float(trk.seg_heading[trk.index_at(10.0)])
        o = Obs(t=0.0, x=x0, y=y0, yaw=h, vx=10.0)
        v = C.build_obs(o, trk, None, C.ObsHistory(event="skidpad"))
        pv = v[C.OBS_PREVIEW_AT:C.OBS_EVENT_AT].reshape(len(C.PREVIEW_M), -1)
        self.assertAlmostEqual(float(pv[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(pv[0, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(pv[0, 3]), 2.5, places=5)     # oval half width
        self.assertAlmostEqual(float(pv[0, 4]), 2.5, places=5)
        self.assertGreater(float(pv[-1, 0]), 1.0)                   # the bend ahead turns left (ccw)
        self.assertEqual(v[C.OBS_EVENT_AT + 1], 1.0)
        self.assertEqual(v[C.OBS_EVENT_AT:].sum(), 1.0)
        # 1 m left of the path: the path point is 1 m to the right of the car
        nx, ny = -math.sin(h), math.cos(h)
        v2 = C.build_obs(replace(o, x=x0 + nx, y=y0 + ny), trk, None, C.ObsHistory())
        self.assertAlmostEqual(float(v2[C.OBS_PREVIEW_AT]), -1.0, places=4)
        # a corridor object overrides the path widths (right edge is negative: + = left)
        cor = SimpleNamespace(s=trk.s, left=np.full(trk.n, 1.5), right=np.full(trk.n, -0.5))
        v3 = C.build_obs(o, trk, cor, C.ObsHistory())
        pv3 = v3[C.OBS_PREVIEW_AT:C.OBS_EVENT_AT].reshape(len(C.PREVIEW_M), -1)
        self.assertAlmostEqual(float(pv3[3, 3]), 1.5, places=5)
        self.assertAlmostEqual(float(pv3[3, 4]), 0.5, places=5)
        # non-finite input does not leak
        v4 = C.build_obs(replace(o, vy=float("nan")), trk, None, C.ObsHistory())
        self.assertTrue(np.all(np.isfinite(v4)))

    def test_acceleration_filter(self):
        trk = oval_track()
        h = C.ObsHistory()
        vx, r = 10.0, 0.5
        for k in range(60):
            v = C.build_obs(Obs(t=k * C.DT, x=0.0, y=-15.0, yaw=0.0, vx=vx + 2.0 * k * C.DT, yaw_rate=r), trk, None, h)
        self.assertAlmostEqual(float(v[3]), 2.0, places=3)          # dvx/dt
        self.assertAlmostEqual(float(v[4]), (vx + 2.0 * 59 * C.DT) * r, places=3)

    def test_action_conversion(self):
        c = C.action_to_command([0.3, -0.4], gear_now=1)
        self.assertEqual((c.steer, c.throttle, c.brake, c.gear), (0.3, 0.0, 0.4, -2))
        self.assertEqual(C.action_to_command([0.0, 0.5], gear_now=0).gear, 1)
        self.assertEqual(C.action_to_command([2.0, 2.0]).steer, 1.0)
        np.testing.assert_allclose(C.command_to_action(Command(steer=-0.2, throttle=0.7, brake=0.1)), [-0.2, 0.6],
                                   atol=1e-6)
        h = C.ObsHistory()
        h.push(Command(steer=0.1, throttle=0.2))
        h.push([0.3, -0.4])
        v = C.build_obs(Obs(t=0.0, x=0.0, y=-15.0, yaw=0.0, vx=1.0), oval_track(), None, h)
        np.testing.assert_allclose(v[C.OBS_HIST_AT:C.OBS_PREVIEW_AT], [0.3, -0.4, 0.1, 0.2, 0.0, 0.0], atol=1e-6)

    def test_onnx_metadata_contract(self):
        """The metadata a deployed model is checked against (docs/09): v3 rules, then v3 vs v2 sizes/layouts, then the
        v2 slew key and v1 models without it."""
        m = C.onnx_metadata(C.obs_source("st"), np.zeros(C.OBS_SIZE), np.ones(C.OBS_SIZE))
        self.assertEqual(C.metadata_problems(m), [])
        self.assertEqual(C.estimator_spec_of(m), "st")
        for k, v in (("contract_version", "5"), ("obs_size", "75"), ("preview_m", "0,5,10"), ("dt", "0.01"),
                     ("obs_layout", "deadbeef0000"), ("obs_source", "gt"), ("contract", "x")):
            with self.assertRaises(C.ContractError):
                C.check_metadata({**m, k: v})
        with self.assertRaises(C.ContractError):
            C.check_metadata({k: v for k, v in m.items() if k != "obs_mean"})
        with self.assertRaises(ValueError):
            C.obs_source("st+bogus")
        # v4: 92 inputs and its own layout hash; a v3 header on a v4 model is rejected
        z, o = np.zeros(C.OBS_SIZE), np.ones(C.OBS_SIZE)
        m4 = C.onnx_metadata(C.obs_source("st"), z, o, act_steer_rate=1.9)
        self.assertEqual((C.version_of(m4), m4["obs_size"], m4["obs_layout"]), (4, "92", C.obs_layout_hash(4)))
        for k, v in (("obs_size", "76"), ("obs_layout", C.obs_layout_hash(3)), ("contract_version", "3")):
            with self.assertRaises(C.ContractError):
                C.check_metadata({**m4, k: v})
        # v3: 76 inputs and its own layout hash; a v2 header on a v3 model is rejected
        z, o = np.zeros(C.obs_size(3)), np.ones(C.obs_size(3))
        m3 = C.onnx_metadata(C.obs_source("st"), z, o, act_steer_rate=1.9, version=3)
        self.assertEqual((C.version_of(m3), m3["obs_size"], m3["obs_layout"]), (3, "76", C.obs_layout_hash(3)))
        self.assertEqual(C.metadata_problems(m3, expect_version=3, expect_steer_rate=1.9), [])
        with self.assertRaises(ValueError):           # a v2 model has 74 inputs
            C.onnx_metadata(C.obs_source("st"), z, o, act_steer_rate=1.9, version=2)
        for k, v in (("obs_size", "74"), ("obs_layout", C.obs_layout_hash(2)), ("contract_version", "2")):
            with self.assertRaises(C.ContractError):
                C.check_metadata({**m3, k: v})
        with self.assertRaises(C.ContractError):
            C.check_metadata(m3, expect_version=2)
        # v2 carries the steering slew limit it was trained with; v1 models (no key) stay loadable
        z, o = np.zeros(C.obs_size(2)), np.ones(C.obs_size(2))
        v2 = C.onnx_metadata(C.obs_source("st"), z, o, act_steer_rate=1.2, version=2)
        v1 = C.onnx_metadata(C.obs_source("st"), z, o, version=1)
        self.assertEqual((C.version_of(v2), C.act_steer_rate_of(v2)), (2, 1.2))
        self.assertEqual((C.version_of(v1), C.act_steer_rate_of(v1)), (1, 0.0))
        self.assertNotIn(C.ACT_STEER_RATE_KEY, v1)
        self.assertEqual(C.metadata_problems(v1), [])                 # v1 models stay loadable
        self.assertEqual(C.metadata_problems(v2, expect_version=2, expect_steer_rate=1.2), [])
        self.assertEqual(C.metadata_problems(v1, expect_steer_rate=math.inf), [])   # a car without a limit
        for meta, kw in ((v1, {"expect_version": 2}), (v2, {"expect_version": 1}), (v1, {"expect_steer_rate": 1.2}),
                         (v2, {"expect_steer_rate": 2.0}), (v2, {"expect_steer_rate": 0.0}),
                         ({k: v for k, v in v2.items() if k != C.ACT_STEER_RATE_KEY}, {}),
                         ({**v2, C.ACT_STEER_RATE_KEY: "-1"}, {})):
            with self.assertRaises(C.ContractError):
                C.check_metadata(meta, **kw)
        with self.assertRaises(ValueError):
            C.onnx_metadata(C.obs_source("st"), z, o, act_steer_rate=1.0, version=1)
        self.assertAlmostEqual(C.slew_steer(0.9, 0.0, 1.2), 1.2 * C.DT)
        self.assertAlmostEqual(C.slew_steer(-0.9, 0.1, 6.0), 0.0)
        self.assertEqual(C.slew_steer(0.9, 0.0, 0.0), 0.9)

    def test_v3_measured_steering(self):
        """v3: inputs 74-75 are the applied steering and its frame difference; v1/v2 get the first 74 values; no
        measurement: the last executed steer, counted."""
        trk = oval_track()
        x0, y0 = trk.point_at(5.0)
        h = C.ObsHistory(event="skidpad")
        meas = [0.0, 0.02, 0.05, 0.05, 0.03]
        for k, sm in enumerate(meas):
            o = Obs(t=10.0 + k * C.DT, x=x0, y=y0, yaw=0.1, vx=8.0, steer_meas=sm)
            v3 = C.build_obs(o, trk, None, h, version=3)
            self.assertEqual(v3.shape, (76,))
            self.assertAlmostEqual(float(v3[C.OBS_MEAS_AT]), sm, places=6)
            want = 0.0 if k == 0 else (sm - meas[k - 1]) / C.DT
            self.assertAlmostEqual(float(v3[C.OBS_MEAS_AT + 1]), want, places=3)
            h.push((0.5, 0.1))
        self.assertEqual(h.meas_missing, 0)
        # v2 vector = the first 74 values of v3 (fresh histories fed the same frames)
        ha, hb = C.ObsHistory(event="circuit"), C.ObsHistory(event="circuit")
        o = Obs(t=1.0, x=x0, y=y0, yaw=0.2, vx=5.0, steer_meas=0.3)
        a3, a2 = C.build_obs(o, trk, None, ha), C.build_obs(o, trk, None, hb, version=2)
        self.assertEqual(a2.shape, (74,))
        self.assertTrue(np.array_equal(a3[:74], a2))
        # missing measurement (None / NaN): the last executed steer
        hn = C.ObsHistory(event="circuit")
        hn.push((-0.4, 0.0))
        for sm in (None, float("nan")):
            v = C.build_obs(Obs(t=2.0, x=x0, y=y0, yaw=0.0, vx=5.0, steer_meas=sm), trk, None, hn)
            self.assertAlmostEqual(float(v[C.OBS_MEAS_AT]), -0.4, places=6)
        self.assertEqual(hn.meas_missing, 2)
        hn.reset()
        self.assertEqual((hn.meas_missing, hn.prev_meas), (0, None))
        # DynEnv reports the steering it applied (after the transport delay, before compliance)
        env = DynEnv()
        o = env.reset(x0, y0, 0.0)
        self.assertEqual(o.steer_meas, 0.0)
        seen = [env.step(Command(steer=0.4, throttle=0.2, brake=0.0, gear=1)).steer_meas for _ in range(4)]
        self.assertEqual(seen[0], 0.0 if env.steer_delay >= 1 else 0.4)
        self.assertAlmostEqual(seen[-1], 0.4)

    def test_v4_wheel_slip_and_history(self):
        """v4: inputs 76-79 are the wheel slip ratios of the Obs (missing: zeros, counted), 80-91 the (vy, r, ax, ay)
        of 6 / 12 / 24 frames ago (the oldest frame before that, a repeated frame adds nothing); v3 = the first 76."""
        trk = oval_track()
        x0, y0 = trk.point_at(5.0)
        h, h3 = C.ObsHistory(event="skidpad"), C.ObsHistory(event="skidpad")
        vys = [0.01 * k for k in range(30)]
        for k, vy in enumerate(vys):
            o = Obs(t=3.0 + k * C.DT, x=x0, y=y0, yaw=0.1, vx=8.0, vy=vy, yaw_rate=0.2, steer_meas=0.1,
                    slip_ratio=(0.01, 0.02, 0.05, 0.4 + k))
            v = C.build_obs(o, trk, None, h)
            self.assertTrue(np.array_equal(v[:76], C.build_obs(o, trk, None, h3, version=3)))
            if k == 3:                                    # the history reaches back to the first frame only
                self.assertAlmostEqual(float(v[C.OBS_V4_AT + 4]), vys[0], places=6)
        self.assertEqual(v.shape, (92,))
        np.testing.assert_allclose(v[C.OBS_V4_AT:C.OBS_V4_AT + 4], [0.01, 0.02, 0.05, 1.0], atol=1e-6)  # clipped
        for j, lag in enumerate(C.HIST_LAGS):
            self.assertAlmostEqual(float(v[C.OBS_V4_AT + 4 + 4 * j]), vys[-1 - lag], places=6)
            self.assertAlmostEqual(float(v[C.OBS_V4_AT + 5 + 4 * j]), 0.2, places=6)
        again = C.build_obs(o, trk, None, h)              # the same frame again: the history does not move
        self.assertTrue(np.array_equal(again[C.OBS_V4_AT + 4:], v[C.OBS_V4_AT + 4:]))
        self.assertEqual(h.sr_missing, 0)
        C.build_obs(Obs(t=4.0, x=x0, y=y0, yaw=0.1, vx=8.0), trk, None, h)
        self.assertEqual(h.sr_missing, 1)


@unittest.skipUnless(HAVE_ORT, "torch / onnxruntime missing")
class OnnxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.net = X.PolicyMLP(hidden=(64, 64)).eval()
        rng = np.random.default_rng(1)
        cls.mean = rng.normal(0, 1, C.OBS_SIZE)
        cls.std = rng.uniform(0.5, 2.0, C.OBS_SIZE)
        cls.path = X.export(cls.net, Path(cls.tmp.name) / "p.onnx", cls.mean, cls.std, C.obs_source("none"),
                            extra={"note": "test"})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_parity_and_metadata(self):
        res = X.parity(self.net, self.path, self.mean, self.std, verbose=False)
        self.assertTrue(res["ok"], res)
        self.assertLessEqual(res["max_abs"], 1e-5)
        meta = C.read_onnx_metadata(self.path)
        self.assertEqual(meta["note"], "test")
        self.assertEqual(meta["obs_layout"], C.obs_layout_hash())

    def test_reject_on_mismatch(self):
        import onnx
        for k, v in (("contract_version", str(C.CONTRACT_VERSION + 1)), ("obs_size", "73")):
            m = onnx.load(str(self.path))
            for e in m.metadata_props:
                if e.key == k:
                    e.value = v
            bad = Path(self.tmp.name) / f"bad_{k}.onnx"
            onnx.save(m, str(bad))
            with self.assertRaises(C.ContractError):
                PolicyDriver(bad, oval_track(), VehicleInfo())
        m = onnx.load(str(self.path))
        del m.metadata_props[:]
        bare = Path(self.tmp.name) / "bare.onnx"
        onnx.save(m, str(bare))
        with self.assertRaises(C.ContractError):
            PolicyDriver(bare, oval_track(), VehicleInfo())

    def test_v2_slew_and_v1_compat(self):
        trk = oval_track()
        net2 = X.PolicyMLP(obs_size=74, hidden=(64, 64)).eval()
        p2 = X.export(net2, Path(self.tmp.name) / "v2.onnx", self.mean[:74], self.std[:74], C.obs_source("none"),
                      act_steer_rate=1.2, version=2)
        m1 = C.onnx_metadata(C.obs_source("none"), self.mean[:74], self.std[:74], version=1)
        import onnx
        m = onnx.load(str(p2))
        del m.metadata_props[:]
        for k, v in m1.items():
            e = m.metadata_props.add()
            e.key, e.value = k, v
        p1 = Path(self.tmp.name) / "v1.onnx"
        onnx.save(m, str(p1))
        d1 = PolicyDriver(p1, trk, VehicleInfo())
        self.assertEqual((d1.contract_version, d1.steer_rate, d1.obs_size), (1, 0.0, 74))
        self.assertTrue(X.parity(net2, p2, self.mean[:74], self.std[:74], verbose=False)["ok"])
        d1.act(Obs(t=0.0, x=0.0, y=0.0, yaw=0.0, vx=5.0))          # runs on 74 inputs
        d3 = PolicyDriver(self.path, trk, VehicleInfo())
        self.assertEqual((d3.contract_version, d3.obs_size), (4, 92))
        d3.act(Obs(t=0.0, x=0.0, y=0.0, yaw=0.0, vx=5.0))
        self.assertEqual(d3.summary(), {"contract_version": 4, "steer_meas_missing": 1, "slip_ratio_missing": 1})
        with self.assertRaises(C.ContractError):
            PolicyDriver(self.path, trk, VehicleInfo(), expect_version=2)
        with self.assertRaises(C.ContractError):
            PolicyDriver(p1, trk, VehicleInfo(), expect_version=2)
        with self.assertRaises(C.ContractError):
            PolicyDriver(p1, trk, VehicleInfo(), expect_steer_rate=1.2)
        with self.assertRaises(C.ContractError):
            PolicyDriver(p2, trk, VehicleInfo(), expect_steer_rate=2.0)
        d2 = PolicyDriver(p2, trk, VehicleInfo(), expect_version=2, expect_steer_rate=1.2)
        self.assertEqual((d2.contract_version, d2.steer_rate), (2, 1.2))
        x0, y0 = trk.point_at(0.0)
        prev = 0.0
        for k in range(60):
            seen = Obs(t=k * C.DT, x=x0, y=y0 + 0.5 * math.sin(k / 5.0), yaw=0.3 * math.cos(k / 7.0), vx=8.0)
            cmd, a, _ = d2.propose(seen)
            self.assertLessEqual(abs(cmd.steer - prev), 1.2 * C.DT + 1e-6)
            d2.executed(cmd)
            prev = cmd.steer
            self.assertAlmostEqual(d2.hist.actions[0][0], cmd.steer, places=6)
        # shadow use (drive.py): the executed command replaces the policy's own in the history
        self.assertTrue(d2.external_commit)
        d2.act(Obs(t=2.0, x=x0, y=y0, yaw=0.0, vx=8.0))
        d2.commit_executed(Command(steer=-0.4, throttle=0.0, brake=0.3))
        np.testing.assert_allclose(d2.hist.actions[0], (-0.4, -0.3), atol=1e-6)

    def test_gated_driver(self):
        """policy.gate: the reference takes over on a failed check, holds >= hold frames, returns after ret passes;
        the executed command goes into the policy's action history."""
        from dynenv import default_params as dyn_defaults
        from policy.gate import GateConfig, GatedDriver
        trk = oval_track()
        env = DynEnv()
        pol = PolicyDriver(self.path, trk, env.vehicle)
        ref = PathDriver(trk, env.vehicle, default_params())
        g = GatedDriver(pol, ref, dyn_defaults(), GateConfig(hold=5, ret=3, blend=0))
        x0, y0 = trk.point_at(0.0)
        o = env.reset(x0, y0, float(trk.seg_heading[0]))
        g.reset()
        verdict = iter([True] * 3 + [False] + [True] * 20)
        g.check = lambda seen, cp, cr: (next(verdict), "test", {})
        used = []
        for _ in range(24):
            c = g.act(o)
            used.append(g.log["gate_policy"])
            self.assertAlmostEqual(pol.hist.actions[0][0], c.steer, places=6)
            o = env.step(c)
        self.assertEqual(used[:3], [1.0] * 3)
        self.assertEqual(used[3:8], [0.0] * 5)             # trip + hold 5 (passes 1..4 still on the reference)
        self.assertEqual(used[8], 1.0)
        s = g.summary()["gate"]
        self.assertEqual((s["frames"], s["trips"]), (24, 1))
        g2 = GatedDriver(PolicyDriver(self.path, trk, env.vehicle), PathDriver(trk, env.vehicle, default_params()),
                         dyn_defaults())
        ok, reason, info = g2.check(o, Command(steer=0.0, throttle=0.2), Command(steer=0.9, throttle=0.2))
        self.assertEqual((ok, reason), (False, "steer_dev"))
        ok, reason, info = g2.check(o, Command(steer=0.0, throttle=0.2), Command(steer=0.0, throttle=0.2))
        self.assertIn("margin_min_m", info)
        # margin relative to the course: the path's own clearance minus margin_dev, within [floor, margin_m]
        self.assertAlmostEqual(g2.required_margin(0.93, 2.0), 0.03)          # skidpad racing line: 0.23 m of room
        self.assertAlmostEqual(g2.required_margin(2.0, 2.0), 0.10)
        self.assertAlmostEqual(g2.required_margin(0.75, 2.0), 0.0)
        # blended hand-back: after hold + ret the policy weight rises over `blend` frames
        g3 = GatedDriver(PolicyDriver(self.path, trk, env.vehicle), PathDriver(trk, env.vehicle, default_params()),
                         dyn_defaults(), GateConfig(hold=2, ret=2, blend=4))
        o = env.reset(x0, y0, float(trk.seg_heading[0]))
        g3.reset()
        verdict = iter([False] + [True] * 12)
        g3.check = lambda seen, cp, cr: (next(verdict), "test", {})
        ws = []
        for _ in range(9):
            c = g3.act(o)
            ws.append(g3.log["gate_policy"])
            self.assertAlmostEqual(g3.policy.hist.actions[0][0], c.steer, places=6)
            o = env.step(c)
        np.testing.assert_allclose(ws, [0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.0])
        self.assertEqual(g3.summary()["gate"]["trips"], 1)                    # the first frame trips (policy had it)

    def test_gate_cones(self):
        """policy.gate cone check: the footprint box clearance (the timing's cone-hit test as a distance), the course's
        cones, and a trip on a predicted footprint over a cone; no cones (or cone_margin_m < 0): no cone check."""
        import math
        from types import SimpleNamespace as NS
        from dynenv import default_params as dyn_defaults
        from policy.gate import GateConfig, GatedDriver, cone_clearance, course_cones
        box = (2.1, 0.45, 0.70)
        self.assertAlmostEqual(cone_clearance(np.array([[1.0, 0.82]]), 0.0, 0.0, 0.0, box), 0.0)
        self.assertAlmostEqual(cone_clearance(np.array([[3.0, 0.0], [1.0, 0.82]]), 0.0, 0.0, 0.0, box), 0.0)
        self.assertAlmostEqual(cone_clearance(np.array([[3.0, 0.0]]), 0.0, 0.0, 0.0, box), 0.78)
        self.assertAlmostEqual(cone_clearance(np.array([[0.0, 3.0]]), 0.0, 0.0, math.pi / 2, box), 0.78)
        self.assertLess(cone_clearance(np.array([[1.0, 0.0]]), 0.0, 0.0, 0.0, box), 0.0)
        xy = np.array([[1.0, 2.0], [3.0, 4.0]])
        for c in (NS(cones_xy=xy), NS(geo=NS(cones_xy=xy)), NS(centerline=NS(cones_xy=xy))):
            np.testing.assert_allclose(course_cones(c), xy)
        self.assertIsNone(course_cones(None))
        self.assertIsNone(course_cones(NS(cones_xy=np.zeros((0, 2)))))
        trk = oval_track()
        env = DynEnv()
        x0, y0 = trk.point_at(0.0)
        h = float(trk.seg_heading[0])
        o = env.reset(x0, y0, h)
        ahead = np.array([[x0 + 1.5 * math.cos(h), y0 + 1.5 * math.sin(h)]])
        cmd = Command(steer=0.0, throttle=0.2)

        def gate(cfg=GateConfig(), cones=ahead):
            return GatedDriver(PolicyDriver(self.path, trk, env.vehicle), PathDriver(trk, env.vehicle, default_params()),
                               dyn_defaults(), cfg, cones=cones)
        ok, reason, info = gate().check(o, cmd, cmd)
        self.assertEqual((ok, reason), (False, "cones"))
        self.assertLess(info["cone_clear_m"], 0.0)
        far = np.array([[x0 - 50.0, y0 - 50.0]])
        for g in (gate(cones=None), gate(GateConfig(cone_margin_m=-1.0)), gate(cones=far)):
            ok, reason, info = g.check(o, cmd, cmd)
            self.assertNotEqual(reason, "cones")
            self.assertNotIn("cone_clear_m", info)
        g = gate(cones=None)
        g.set_cones(ahead)                       # e.g. a perception map arriving later
        self.assertEqual(g.check(o, cmd, cmd)[1], "cones")

    def test_inference_timing(self):
        trk = oval_track()
        d = PolicyDriver(self.path, trk, VehicleInfo())
        x = X.random_obs(1, np.random.default_rng(0))[0]
        for _ in range(200):
            d.infer(x)
        ts = []
        for _ in range(2000):
            t0 = time.perf_counter()
            d.infer(x)
            ts.append(time.perf_counter() - t0)
        p99 = float(np.percentile(ts, 99)) * 1e3
        # contract target 0.3 ms; the test allows headroom for a loaded machine
        self.assertLess(p99, 1.0, f"ORT p99 {p99:.3f} ms")

    def test_policy_drives_dynenv(self):
        trk = oval_track()
        env = DynEnv()
        est = StateEstimator(env.vehicle, env.params, estimator_config("st"))
        d = factory(self.path, estimator=est)(trk, env.vehicle, default_params(), course=None)
        x0, y0 = trk.point_at(0.0)
        o = env.reset(x0, y0, float(trk.seg_heading[0]))
        d.reset()
        for _ in range(120):
            c = d.act(o)
            self.assertTrue(all(math.isfinite(v) for v in (c.steer, c.throttle, c.brake)))
            self.assertLessEqual(abs(c.steer), 1.0)
            o = env.step(c)
        self.assertTrue(math.isfinite(o.x) and math.isfinite(o.y))
        self.assertIn("act_steer", d.log)
        d.stop_mode = True
        c = d.act(o)
        self.assertEqual(c.throttle, 0.0)
        self.assertGreaterEqual(c.brake, 0.6)

    def test_bench_factory(self):
        import bench
        f = bench.make_factory("policy.driver:make")
        old = {k: os.environ.get(k) for k in ("LAPLAB_POLICY_ONNX", "LAPLAB_POLICY_EST")}
        try:
            os.environ["LAPLAB_POLICY_ONNX"] = str(self.path)
            os.environ.pop("LAPLAB_POLICY_EST", None)
            d = f(oval_track(), VehicleInfo(), default_params(), course=None)
            self.assertEqual(d.estimator_spec, "none")
            os.environ["LAPLAB_POLICY_EST"] = "st"
            with self.assertRaises(C.ContractError):
                f(oval_track(), VehicleInfo(), default_params(), course=None)
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class DatasetTests(unittest.TestCase):
    def test_record_index_load(self):
        trk, obs, cmds, env = drive_dyn(90)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ds"
            w = D.DatasetWriter(root, teacher="path:default", obs_source=C.obs_source("st"), prefix="w0",
                                shard_frames=100)
            for ep, cond in ((0, "nominal"), (1, "grip x0.95"), (2, "nominal")):
                rec = D.DatasetRecorder(w, trk, None, "circuit", env.vehicle, env.params, "st", cond=cond, ep=ep,
                                        teacher="trim")
                for o, c in zip(obs, cmds):
                    shadow = Command(steer=c.steer * 0.5, throttle=c.throttle, brake=c.brake)
                    rec.on_frame(o.t, o, o, c, {"trim": shadow}, {"stop_mode": False})
                rec.on_frame(obs[-1].t + C.DT, obs[-1], obs[-1], cmds[-1], {"trim": cmds[-1]}, {"stop_mode": True})
                rec.finish()
            w.close()
            self.assertEqual(len(list(root.glob("shard_*.npz"))), 2)      # flushed after episodes 1 and 2
            meta = D.index_dataset(root)
            self.assertEqual((meta["frames"], meta["episodes"]), (270, 3))
            ds = D.load_dataset(root)
            self.assertEqual(len(ds), 270)
            self.assertEqual(ds.obs.shape, (270, C.OBS_SIZE))
            self.assertEqual(int(ds.done.sum()), 3)
            self.assertEqual(sorted(ds.conds), ["grip x0.95", "nominal"])
            self.assertEqual(ds.conds[ds.cond[100]], "grip x0.95")
            np.testing.assert_allclose(ds.act_teacher[:, 0], 0.5 * ds.act_exec[:, 0], atol=1e-6)
            self.assertAlmostEqual(float(ds.t[0]), 0.0)
            mean, std = ds.stats()
            self.assertEqual(mean.shape, (C.OBS_SIZE,))
            # recorded obs = build_obs of the estimator output, as the deployed driver would see it
            est = StateEstimator(env.vehicle, env.params, estimator_config("st"))
            h = C.ObsHistory(event="circuit")
            for k in range(5):
                v = C.build_obs(est.update(obs[k]), trk, None, h)
                h.push(cmds[k])
                est.commit(cmds[k])
                self.assertTrue(np.array_equal(v, ds.obs[k]))
            # another contract version is rejected
            j = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
            j["contract_version"] = C.CONTRACT_VERSION + 1
            (root / "dataset.json").write_text(json.dumps(j), encoding="utf-8")
            with self.assertRaises(C.ContractError):
                D.load_dataset(root)

    @pytest.mark.slow
    def test_run_episode_hook(self):
        import inspect
        from courses import make_course
        from episode import EpisodeConfig, run_episode
        if "recorder" not in inspect.signature(run_episode).parameters:
            self.skipTest("run_episode has no recorder hook yet")
        env = DynEnv()
        course = make_course("oval", env.vehicle)
        path = course.path(default_params())
        cor = course.corridor(path) if hasattr(course, "corridor") else None
        with tempfile.TemporaryDirectory() as tmp:
            w = D.DatasetWriter(Path(tmp) / "ds", teacher="path", obs_source=C.obs_source("st"))
            rec = D.DatasetRecorder(w, path, cor, course.kind, env.vehicle, env.params, "st", ep=0)
            res = run_episode(env, PathDriver(path, env.vehicle, default_params()), course.make_timer(path),
                              course.start_pose(path), EpisodeConfig(traj_hz=0.0), recorder=rec)
            rec.finish()
            w.close(index=True)
            ds = D.load_dataset(Path(tmp) / "ds")
            self.assertEqual(res["status"], "ok")
            self.assertGreater(len(ds), 300)
            self.assertEqual(int(ds.done.sum()), 1)
            self.assertEqual(int(ds.done[-1]), 1)
            self.assertGreater(rec.skipped, 0)           # the stop phase is not recorded
            self.assertTrue(np.all(np.isfinite(ds.obs)))
            self.assertEqual(float(ds.obs[0, C.OBS_EVENT_AT]), 1.0)


if __name__ == "__main__":
    unittest.main()
