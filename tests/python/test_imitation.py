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


def synthetic_dataset(root: Path, episodes: int = 12, frames: int = 150, seed: int = 0) -> Path:
    """Random contract observations; the label is a fixed smooth function of a few inputs."""
    rng = np.random.default_rng(seed)
    w = D.DatasetWriter(root, teacher="synthetic", obs_source="estimator:st", prefix="t")
    for e in range(episodes):
        w.begin_episode(e, "nominal" if e % 2 else "loc mid")
        x = X.random_obs(frames, rng) if HAVE_TORCH else rng.normal(size=(frames, C.OBS_SIZE)).astype(np.float32)
        ey = x[:, C.OBS_PREVIEW_AT + 5 * 6]            # e_y at 7 m
        steer = np.tanh(0.3 * ey)
        lng = np.tanh(0.1 * (15.0 - x[:, 0]))
        for k in range(frames):
            a = [steer[k], lng[k]]
            w.add(x[k], a, a, t=k / 60.0)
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

    def test_abs_spec(self):
        s = K.abs_spec("name=a,driver=trim,params=bridge/x.json,transitions=clothoid")
        self.assertIn(K.resolve("bridge/x.json"), s)
        self.assertIn("transitions=clothoid", s)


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


@unittest.skipUnless(HAVE_TORCH, "torch / onnxruntime missing")
class TestTraining(unittest.TestCase):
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

    def test_dagger_episode_in_dynenv(self):
        """A random student drives (beta 0) on the synthetic skidpad, the trim teacher labels in shadow."""
        with tempfile.TemporaryDirectory() as d:
            root = synthetic_dataset(Path(d) / "ds", episodes=2, frames=30)
            ds = T.load_many([str(root)])
            cfg = T.TrainConfig(hidden=(16,), epochs=1, device="cpu", threads=1, val_frac=0.0)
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


if __name__ == "__main__":
    unittest.main()
