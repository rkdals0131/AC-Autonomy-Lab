"""Imitation pipeline (docs/11_imitation.md): training loop on tiny synthetic data, episode split, randomization,
the teacher/student mixing driver, the teacher state sync, one DAgger episode in DynEnv. Synthetic DynEnv defaults
and synthetic tracks only; CPU only; fast."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from driver import Command  # noqa: E402
from policy import contract as C  # noqa: E402
from policy import dataset as D  # noqa: E402
from policy import collect as K  # noqa: E402

try:
    import onnxruntime  # noqa: F401
    import torch  # noqa: F401
    from policy import export as X
    from policy import train as T
    HAVE_TORCH = True
except ImportError:      # pragma: no cover
    HAVE_TORCH = False


def synthetic_dataset(root: Path, episodes: int = 12, frames: int = 150, seed: int = 0, hidden_state=False,
                      version: int = C.CONTRACT_VERSION) -> Path:
    """Random contract observations; the label is a fixed smooth function of a few inputs."""
    rng = np.random.default_rng(seed)
    w = D.DatasetWriter(root, teacher="synthetic", obs_source="estimator:st", prefix="t", version=version)
    n_obs = C.obs_size(version)
    for e in range(episodes):
        w.begin_episode(e, "nominal" if e % 2 else "loc mid")
        x = X.random_obs(frames, rng, n_obs) if HAVE_TORCH else rng.normal(size=(frames, n_obs)).astype(np.float32)
        ey = x[:, C.OBS_PREVIEW_AT + 5 * 6]            # e_y at 7 m
        steer = np.tanh(0.3 * ey)
        lng = np.tanh(0.1 * (15.0 - x[:, 0]))
        h = rng.normal(size=frames).astype(np.float32)        # a 'hidden teacher state' the obs does not carry
        if hidden_state:
            lng = np.tanh(lng + 0.8 * h)
        for k in range(frames):
            a = [steer[k], lng[k]]
            ex = {"rerr": h[k], "hist": np.full(14, 0.1 * k, np.float32)} if hidden_state else None
            w.add(x[k], a, a, t=k / 60.0, extra=ex)
        w.end_episode()
    w.close(index=True)
    return root


class TestSplitAndSpecs(unittest.TestCase):
    def test_split_by_episode(self):
        ep = np.repeat(np.arange(20), 7)
        tr, va = T.split_episodes(ep, 0.2, 0) if HAVE_TORCH else (None, None)
        if tr is None:
            self.skipTest("torch")
        self.assertEqual(len(np.unique(ep[va])), 4)
        self.assertFalse(set(np.unique(ep[tr])) & set(np.unique(ep[va])))
        self.assertTrue((tr ^ va).all())

    def test_sample_specs(self):
        a = K.sample_specs(50, seed=3)
        b = K.sample_specs(50, seed=3)
        c = K.sample_specs(50, seed=4)
        self.assertEqual([s.__dict__ for s in a], [s.__dict__ for s in b])
        self.assertNotEqual([s.front for s in a], [s.front for s in c])
        self.assertEqual({s.model for s in a}, {"v0", "v1"})
        self.assertTrue(all(0.9 <= s.front <= 1.1 and 0.9 <= s.rear <= 1.1 for s in a))
        self.assertTrue(all(s.cond in K.DR_CONDS for s in a))
        self.assertTrue(all(s.seed >= K.SEED0 for s in a))           # never the bench evaluation seeds
        self.assertEqual(len({s.ep for s in a}), 50)

    def test_student_spec_takes_the_teachers_path(self):
        with tempfile.TemporaryDirectory() as d:
            pj = Path(d) / "t.json"
            pj.write_text(json.dumps({"params": {"line": 1.0, "a_lat": 15.0}}), encoding="utf-8")
            t = f"name=t,driver=trim,params={pj.as_posix()},transitions=clothoid"
            s = K.student_spec("x.onnx", t, est="st")
            import bench
            c = bench.Candidate.from_spec(s)
            self.assertEqual(c.driver, "policy.driver:make")
            self.assertEqual(c.transitions, "clothoid")
            self.assertEqual(c.params["line"], 1.0)
            self.assertEqual(c.estimator, "st")
            self.assertTrue(c.model.endswith("x.onnx"))


class _Fixed:
    def __init__(self, steer, thr=0.5, brk=0.0):
        self.c = Command(steer=steer, throttle=thr, brake=brk, gear=-2)
        self.stop_mode = False
        self.n = 0

    def reset(self):
        self.n = 0

    def predicted_time(self):
        return float("nan")

    def act(self, o):
        self.n += 1
        return self.c


class _Trimlike(_Fixed):
    thr = 0.0
    brk = 0.0


class TestImitationDriver(unittest.TestCase):
    def test_beta_one_and_zero(self):
        for beta, want in ((1.0, 0.3), (0.0, -0.2)):
            d = K.ImitationDriver(_Fixed(0.3), _Fixed(-0.2), beta=beta, hold=5)
            d.reset()
            for _ in range(20):
                c = d.act(None)
                self.assertAlmostEqual(c.steer, want)
                self.assertAlmostEqual(d.shadow_cmds["teacher"].steer, 0.3)
            st = d.stats()
            self.assertEqual(st["teacher_frac"], beta)
            self.assertAlmostEqual(st["label_rmse_student"][0], 0.5, places=6)

    def test_mixture_segments(self):
        d = K.ImitationDriver(_Fixed(0.3), _Fixed(-0.2), beta=0.5, hold=10, rng=np.random.default_rng(1))
        d.reset()
        src = [d.act(None).steer > 0 for _ in range(400)]
        for k in range(0, 400, 10):
            self.assertEqual(len(set(src[k:k + 10])), 1)        # one source per segment
        self.assertTrue(0.3 < np.mean(src) < 0.7)

    def test_stop_mode_teacher_drives(self):
        d = K.ImitationDriver(_Fixed(0.3), _Fixed(-0.2), beta=0.0)
        d.reset()
        d.stop_mode = True
        self.assertAlmostEqual(d.act(None).steer, 0.3)
        self.assertTrue(d.teacher.stop_mode and d.student.stop_mode)

    def test_sync_exec_sets_teacher_pedals(self):
        t = _Trimlike(0.3, thr=0.9)
        d = K.ImitationDriver(t, _Fixed(-0.2, thr=0.1, brk=0.0), beta=0.0, sync="exec")
        d.reset()
        d.act(None)
        self.assertAlmostEqual(t.thr, 0.1)                        # the executed (student) throttle
        t2 = _Trimlike(0.3, thr=0.9)
        d2 = K.ImitationDriver(t2, _Fixed(-0.2, thr=0.1), beta=0.0, sync="own")
        d2.reset()
        d2.act(None)
        self.assertEqual(t2.thr, 0.0)                             # untouched

    def test_dart_noise_only_on_execution(self):
        d = K.ImitationDriver(_Fixed(0.3), None, beta=1.0, dart=(0.1, 0.0), rng=np.random.default_rng(0))
        d.reset()
        ex = [d.act(None).steer for _ in range(300)]
        self.assertGreater(np.std(ex), 0.02)
        self.assertAlmostEqual(d.shadow_cmds["teacher"].steer, 0.3)
        # actuator-DR episodes get the DART noise too unless the job turns it off
        self.assertEqual(K.dart_for({"dart": (0.02, 0.0)}, True), (0.02, 0.0))
        self.assertEqual(K.dart_for({"dart": (0.02, 0.0), "dart_act": False}, True), (0.0, 0.0))
        self.assertEqual(K.dart_for({"dart": (0.02, 0.0), "dart_act": False}, False), (0.02, 0.0))


@unittest.skipUnless(HAVE_TORCH, "torch / onnxruntime missing")
class TestTraining(unittest.TestCase):
    @pytest.mark.slow
    def test_train_export_parity(self):
        with tempfile.TemporaryDirectory() as d:
            root = synthetic_dataset(Path(d) / "ds")
            ds = T.load_many([str(root)])
            self.assertEqual(len(np.unique(ds.ep)), 12)
            cfg = T.TrainConfig(hidden=(32, 32), epochs=30, batch=256, lr=3e-3, device="cpu", threads=1,
                                val_frac=0.25)
            net, mean, std, rep = T.train(ds, cfg, verbose=False)
            curve = rep["curve"]
            self.assertLess(curve[-1]["val_loss"], 0.5 * curve[0]["val_loss"])
            self.assertEqual(rep["episodes_val"], 3)
            self.assertEqual(mean.shape, (C.OBS_SIZE,))
            self.assertTrue(np.all(std >= 1e-3))
            path, par = T.export_policy(net, mean, std, "tiny", ds, rep, out_dir=Path(d) / "m", verbose=False)
            self.assertTrue(par["ok"])
            self.assertLessEqual(par["max_abs"], 1e-5)
            meta = C.read_onnx_metadata(path)
            self.assertEqual(meta["obs_source"], "estimator:st")
            self.assertEqual(meta["hidden"], "32,32")
            self.assertEqual(meta["teacher"], json.dumps("synthetic"))

    def test_load_many_unique_episodes(self):
        with tempfile.TemporaryDirectory() as d:
            a = synthetic_dataset(Path(d) / "a", episodes=3, frames=20, seed=1)
            b = synthetic_dataset(Path(d) / "b", episodes=4, frames=20, seed=2)
            ds = T.load_many([str(a), str(b)])
            self.assertEqual(len(ds), 140)
            self.assertEqual(len(np.unique(ds.ep)), 7)

    @pytest.mark.slow
    def test_dagger_episode_in_dynenv(self):
        """A student fitted to the synthetic labels (it pulls away from standstill) drives (beta 0) on the synthetic
        skidpad, the trim teacher labels in shadow along the student's trajectory."""
        with tempfile.TemporaryDirectory() as d:
            root = synthetic_dataset(Path(d) / "ds", episodes=2, frames=30)
            ds = T.load_many([str(root)])
            cfg = T.TrainConfig(hidden=(16,), epochs=100, lr=3e-3, device="cpu", threads=1, val_frac=0.0)
            net, mean, std, rep = T.train(ds, cfg, verbose=False)
            onnx, _ = T.export_policy(net, mean, std, "rnd", ds, rep, out_dir=Path(d) / "m", verbose=False)
            teacher = "name=t,driver=trim,transitions=clothoid"
            spec = K.EpisodeSpec(ep=7, model="default", cond="loc mid", seed=K.SEED0,
                                 event="skidpad:skidpad_std:ksae")
            job = {"spec": spec.__dict__, "teacher": teacher, "student": K.student_spec(str(onnx), teacher),
                   "est": "st", "root": str(Path(d) / "dg"), "prefix": "x", "beta": 0.0, "twin": True}
            r = K.run_job(job)
            self.assertGreater(r["frames"], 10)
            self.assertEqual(r["teacher_frac"], 0.0)
            self.assertIsNotNone(r["label_rmse_student"])
            self.assertIsNotNone(r["label_rmse_twin"])
            D.index_dataset(Path(d) / "dg")
            got = D.load_dataset(Path(d) / "dg")
            self.assertEqual(len(got), r["frames"])
            self.assertEqual(got.conds, ["default/loc mid"])
            self.assertFalse(np.allclose(got.act_teacher, got.act_exec))   # labels = teacher, not the student
            for k in ("af", "ar", "beta", "rerr", "af_f", "hist", "t_ie", "t_alpha_f", "t_thr", "true_af"):
                self.assertIn(k, got.x)
            self.assertGreater(float(got.obs[:, 0].max()), 3.0)
            self.assertFalse(np.all(got.x["t_alpha_f"] == 0.0))
            # validation mode: the student alone, nothing recorded
            v = K.run_job({**job, "student_only": True, "root": None})
            self.assertEqual(v["frames"], 0)
            self.assertIn(v["status"], ("ok", "dnf", "off", "timeout", "stuck", "spin"))


class TestExtras(unittest.TestCase):
    def test_extras_round_trip_and_missing_values(self):
        with tempfile.TemporaryDirectory() as d:
            w = D.DatasetWriter(Path(d), teacher="s", obs_source="estimator:st", prefix="t")
            w.begin_episode(0, "nominal")
            x = np.zeros(C.OBS_SIZE, np.float32)
            w.add(x, [0, 0], [0, 0])                                   # no extras yet
            w.add(x, [0, 0], [0, 0], extra={"af": 1.5, "hist": [1.0, 2.0]})
            w.add(x, [0, 0], [0, 0], extra={"af": 2.5})              # hist missing
            w.end_episode()
            w.close(index=True)
            ds = D.load_dataset(Path(d))
            self.assertEqual(set(ds.x), {"af", "hist"})
            np.testing.assert_array_equal(ds.x["af"][1:], [1.5, 2.5])
            self.assertTrue(np.isnan(ds.x["af"][0]))
            self.assertEqual(ds.x["hist"].shape, (3, 2))
            self.assertTrue(np.all(np.isnan(ds.x["hist"][[0, 2]])))

    def test_feature_builder(self):
        from policy import features as F
        from types import SimpleNamespace
        veh = SimpleNamespace(max_wheel_steer_rad=0.3, wheelbase_m=1.6)
        fb = F.FeatureBuilder(veh)
        fb.executed((0.5, 0.2))
        x = np.zeros(C.OBS_SIZE, np.float32)
        x[C.OBS_PREVIEW_AT + 2] = 0.1                                 # kappa at the car
        seen = SimpleNamespace(vx=10.0, vy=0.2, yaw_rate=0.3)
        d = fb.frame(seen, SimpleNamespace(slip_angle_deg=[1, 3, 2, 2]), x, {"t_ie": 0.4})
        self.assertAlmostEqual(d["rerr"], 0.3 - 10.0 * 0.1, places=5)
        self.assertGreater(d["af"], 0.0)                              # steer 0.15 rad beats the yaw-rate term
        self.assertEqual(d["true_af"], 2.0)
        self.assertEqual(d["t_ie"], 0.4)
        self.assertEqual(d["hist"].shape, (2 * (F.N_HIST_X - C.N_HIST),))
        self.assertEqual(len(fb.vector(seen, x, ("slip", "hist10"))), F.group_width(("slip", "hist10")))


@unittest.skipUnless(HAVE_TORCH, "torch / onnxruntime missing")
class TestStabilizers(unittest.TestCase):
    def test_recency_ensemble_checkpoints(self):
        with tempfile.TemporaryDirectory() as d:
            a = synthetic_dataset(Path(d) / "a", episodes=4, frames=60, seed=1)
            b = synthetic_dataset(Path(d) / "b", episodes=4, frames=60, seed=2)
            ds = T.load_many([str(a), str(b)])
            np.testing.assert_array_equal(np.unique(ds.x["_src"]), [0, 1])
            cfg = T.TrainConfig(hidden=(16,), epochs=4, batch=64, device="cpu", threads=1, val_frac=0.25,
                                recency=0.5, ensemble=3, checkpoints=(2,))
            net, mean, std, rep, ck = T.train_full(ds, cfg, verbose=False)
            self.assertEqual(sorted(ck), [2])
            self.assertEqual(len(net.members), 3)
            path, par = T.export_policy(net, mean, std, "ens", ds, rep, out_dir=Path(d) / "m", verbose=False)
            self.assertTrue(par["ok"])
            path2, par2 = T.export_policy(ck[2], mean, std, "ens_e2", ds, rep, out_dir=Path(d) / "m",
                                          verbose=False)
            self.assertTrue(par2["ok"])

    def test_extra_inputs_recover_hidden_state(self):
        """The label depends on a value only the extras carry: the extra-input model fits it, the v1 one cannot."""
        from policy import features as F
        with tempfile.TemporaryDirectory() as d:
            root = synthetic_dataset(Path(d) / "h", episodes=12, frames=150, hidden_state=True)
            ds = T.load_many([str(root)])
            base = T.TrainConfig(hidden=(32, 32), epochs=25, batch=256, lr=3e-3, device="cpu", threads=1,
                                 val_frac=0.25)
            from dataclasses import replace
            _, _, _, r0 = T.train(ds, base, verbose=False)
            net, mean, std, r1 = T.train(ds, replace(base, extra=("rerr",)), verbose=False)
            self.assertLess(r1["final"]["val_rmse_long"], 0.6 * r0["final"]["val_rmse_long"])
            path, par = T.export_policy(net, mean, std, "x", ds, r1, out_dir=Path(d) / "m", verbose=False)
            self.assertTrue(par["ok"])
            meta = C.read_onnx_metadata(path)
            self.assertEqual(meta["contract"], F.X_CONTRACT)
            self.assertEqual(int(meta["obs_size"]), C.OBS_SIZE + 1)
            self.assertIn("policy.features:make", K.student_spec(str(path), "name=t,driver=trim"))


    def test_action_semantics(self):
        """rate labels from the executed history; the driver's slew limit / integration (train = deploy)."""
        from types import SimpleNamespace
        from policy import features as F
        with tempfile.TemporaryDirectory() as d:
            root = synthetic_dataset(Path(d) / "a", episodes=4, frames=40)
            ds = T.load_many([str(root)])
            ds.obs[:, C.OBS_HIST_AT] = 0.0
            ds.act_teacher[:3, 0] = [0.01, -0.5, 0.0]
            y = T.action_labels(ds, T.TrainConfig(act_mode="rate", steer_rate=3.0))
            np.testing.assert_allclose(y[:3, 0], [0.01 / (3.0 / 60.0), -1.0, 0.0], rtol=1e-5)
            with self.assertRaises(ValueError):
                T.action_labels(ds, T.TrainConfig(act_mode="rate"))
            cfg = T.TrainConfig(hidden=(8,), epochs=1, device="cpu", threads=1, act_mode="rate", steer_rate=3.0)
            net, mean, std, rep = T.train(ds, cfg, verbose=False)
            path, par = T.export_policy(net, mean, std, "r", ds, rep, out_dir=Path(d) / "m", verbose=False)
            self.assertTrue(par["ok"])
            meta = C.read_onnx_metadata(path)
            self.assertEqual((meta["contract"], meta["act_mode"]), (F.X_CONTRACT, "rate"))
            veh = SimpleNamespace(max_wheel_steer_rad=0.3, wheelbase_m=1.6)
            drv = F.XPolicyDriver(path, None, veh)
            drv.hist.actions[0] = (0.2, 0.0)
            np.testing.assert_allclose(drv.shape_action([1.0, 0.3]), [0.25, 0.3])
            np.testing.assert_allclose(drv.shape_action([-0.5, 0.3]), [0.175, 0.3])
            drv.act_mode = "abs"
            np.testing.assert_allclose(drv.shape_action([1.0, 0.3]), [0.25, 0.3])
            np.testing.assert_allclose(drv.shape_action([0.21, 0.3]), [0.21, 0.3])


    def test_v2_export_slew_limit(self):
        """abs + steer_rate exports a contract v2 model (act_steer_rate) that PolicyDriver runs; profile rate."""
        with tempfile.TemporaryDirectory() as d:
            root = synthetic_dataset(Path(d) / "a", episodes=4, frames=40)
            ds = T.load_many([str(root)])
            cfg = T.TrainConfig(hidden=(8,), epochs=1, device="cpu", threads=1, steer_rate=1.9)
            net, mean, std, rep = T.train(ds, cfg, verbose=False)
            path, par = T.export_policy(net, mean, std, "v2", ds, rep, out_dir=Path(d) / "m", verbose=False)
            self.assertTrue(par["ok"])
            meta = C.read_onnx_metadata(path)
            self.assertEqual((meta["contract"], meta["contract_version"], meta[C.ACT_STEER_RATE_KEY], meta["obs_size"]),
                             (C.CONTRACT, "4", "1.9", "92"))
            self.assertIn("policy.driver:make", K.student_spec(str(path), "name=t,driver=trim"))
            # a v2 dataset (74 inputs) still trains and exports a v2 model; v2 and v3 data never mix
            r2 = synthetic_dataset(Path(d) / "b", episodes=4, frames=40, version=2)
            ds2 = T.load_many([str(r2)])
            self.assertEqual((ds2.version, ds2.obs.shape[1]), (2, 74))
            net, mean, std, rep = T.train(ds2, cfg, verbose=False)
            p2, par = T.export_policy(net, mean, std, "v2", ds2, rep, out_dir=Path(d) / "m2", verbose=False)
            self.assertTrue(par["ok"])
            m2 = C.read_onnx_metadata(p2)
            self.assertEqual((m2["contract_version"], m2["obs_size"], m2["obs_layout"]), ("2", "74", C.obs_layout_hash(2)))
            with self.assertRaises(C.ContractError):
                T.load_many([str(root), str(r2)])
        prof = REPO / "docs" / "profiles" / "fs_eps_example.json"
        if prof.exists():
            from policy.driver import profile_steer_rate
            self.assertAlmostEqual(profile_steer_rate(prof), 1.9)


class TestActuatorDR(unittest.TestCase):
    PROFILE = REPO / "docs" / "profiles" / "fs_eps_example.json"

    @pytest.mark.slow
    @unittest.skipUnless((REPO / "apps" / "laplab" / "actuator.py").exists() and PROFILE.exists(),
                         "actuator.py / example vehicle profile not present")
    def test_actuator_draw_in_the_plant(self):
        """--act-profile: one dr draw per episode goes into the DynEnv model and the shard header."""
        with tempfile.TemporaryDirectory() as d:
            spec = K.EpisodeSpec(ep=3, model="default", cond="nominal", seed=K.SEED0 + 3,
                                 event="skidpad:skidpad_std:ksae")
            job = {"spec": spec.__dict__, "teacher": "name=t,driver=trim,transitions=clothoid", "est": "st",
                   "root": str(Path(d) / "a"), "prefix": "x", "beta": 1.0, "act_profile": str(self.PROFILE)}
            r = K.run_job(job)
            self.assertGreater(r["frames"], 10)
            D.index_dataset(Path(d) / "a")
            hdr = json.loads(str(np.load(next((Path(d) / "a").glob("shard_*.npz")))["meta"]))
            self.assertIn("steer.rate_max", hdr["act_draw"])


    def test_actuator_subset_and_validation_sets(self):
        share = np.mean([K.act_pick(K.SEED0 + i, 0.3) for i in range(2000)])
        self.assertTrue(0.25 < share < 0.35, share)
        self.assertTrue(K.act_pick(5, 1.0))
        self.assertFalse(K.act_pick(5, 0.0))
        from policy import evaluate as E
        from policy.dagger import fixed_val_sets
        sets = (("a", "x", 1, 2), ("b", "y", 2, 1, str(self.PROFILE)), ("c", "z", 3, 2, "-"))
        aps = E.set_act_profiles(sets, "")
        self.assertEqual([bool(a) for a in aps], [False, False, True, False, False])
        self.assertEqual([bool(a) for a in E.set_act_profiles(sets, str(self.PROFILE))],
                         [True, True, True, False, False])
        fx = fixed_val_sets([K.DEFAULT_EVENT, "circuit:acl_proving_ground-all"])
        self.assertEqual(fx[0], E.VAL_SETS[0])
        self.assertEqual(fx[1][1:], ("circuit:acl_proving_ground-all", 931, 8))
        sp = E.val_specs(fx, models=("v3", "v3c"), grip=(1.0, 1.1))
        self.assertEqual(len(sp), 24)
        self.assertEqual({s.model for s in sp}, {"v3", "v3c"})
        self.assertTrue(all(1.0 <= s.front <= 1.1 for s in sp))


class TestLayouts(unittest.TestCase):
    """Generated FS layouts (tools/trackgen in memory) for the layout distribution."""

    def test_ids_split_and_sets(self):
        from policy import layouts as LY
        self.assertEqual(LY.parse("gen-skid-12"), ("skid", 12))
        self.assertEqual(LY.split_of("gen-endu-3"), "train")
        self.assertEqual(LY.split_of(f"gen-skid-{LY.HELDOUT_SEED0}"), "heldout")
        ev = LY.parse_layouts("skid=2,endu=1")
        self.assertEqual(ev, ["skidpad:gen-skid-0:ksae", "circuit:gen-endu-0", "skidpad:gen-skid-1:ksae"])
        sets = LY.val_sets("skid=40", n_train=4, n_heldout=3)
        self.assertEqual([x[0] for x in sets], ["skid_train", "skid_heldout"])
        self.assertTrue(all(LY.split_of(e.split(":")[1]) == "heldout" for e in sets[1][1]))
        t = LY.resolve_teacher("trim")
        self.assertIn("driver=trim", LY.teacher_for(t, "circuit:gen-endu-1"))
        self.assertEqual(LY.teacher_for("name=x,driver=trim", "skidpad:a:b"), "name=x,driver=trim")
        with self.assertRaises(KeyError):
            LY.teacher_for({"skidpad": "x"}, "circuit:gen-endu-1")
        self.assertEqual(set(K.student_spec("m.onnx", t)), {"skidpad", "circuit", "accel"})
        self.assertEqual(LY.parse_layouts("accel=1,skid=1"), ["accel:gen-accel-0", "skidpad:gen-skid-0:ksae"])
        self.assertEqual([x[0] for x in LY.val_sets("accel=4", 2, 2)], ["accel_train", "accel_heldout"])
        self.assertTrue(LY.is_mpc_teacher("mpc"))
        self.assertFalse(LY.is_mpc_teacher("trim"))
        self.assertFalse(LY.is_mpc_teacher("name=x,driver=trim"))
        mixed = LY.with_fixed(LY.parse_layouts("skid=40,endu=40"), ["a", "b"])
        self.assertEqual((len(mixed), mixed.count("a"), mixed.count("b")), (90, 5, 5))
        self.assertEqual(LY.with_fixed(["x"], []), ["x"])

    @unittest.skipUnless((REPO / "tools" / "trackgen" / "layouts.py").exists(), "tools/trackgen missing")
    def test_generated_courses(self):
        from dynenv import DynEnv, default_params
        from policy import layouts as LY
        veh = DynEnv(default_params()).vehicle
        a, b = LY.lab_json("gen-skid-5"), LY.lab_json("gen-skid-6")
        self.assertEqual(a["meta"]["generated"]["seed"], 5)
        self.assertNotEqual(a["cones"][0], b["cones"][0])          # randomized
        c = LY.course("gen-skid-5", veh, event="skidpad", scoring="ksae")
        self.assertEqual(type(c).__name__, "SkidpadCourse")
        c = LY.course("gen-endu-1", veh, event="circuit")
        self.assertEqual(type(c).__name__, "CircuitCourse")
        self.assertGreater(c.length, 300.0)
        widths = set()
        for seed in (2, 3):
            c = LY.course(f"gen-accel-{seed}", veh, event="accel")
            self.assertEqual((type(c).__name__, c.kind, round(c.length_m, 3)), ("AccelCourse", "accel", 75.0))
            widths.add(round(2 * c.half_width_m, 4))
            self.assertTrue(2.85 <= 2 * c.half_width_m <= 3.15)
        self.assertEqual(len(widths), 2)                              # randomized width


if __name__ == "__main__":
    unittest.main()
