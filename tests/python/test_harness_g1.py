"""Harness fixes before the first MPC game slot (G1): the executed command reaches a shadow's own estimator, the
primary's command is sent before the shadows are computed, and a map refit hands the new course to set_path.
Synthetic only (KinematicEnv, oval)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import drive  # noqa: E402
from courses import make_course  # noqa: E402
from driver import Command, Obs, PathDriver, VehicleInfo  # noqa: E402
from envs import KinematicEnv  # noqa: E402
from episode import EpisodeConfig, run_episode  # noqa: E402
from estimator import EstimatedDriver, StateEstimator, estimator_config  # noqa: E402
from frames import FrameRecorder, load_episode  # noqa: E402


def _oval():
    veh = VehicleInfo()
    p = make_course("oval", veh, event="circuit").path({})
    o = Obs(t=0.0, x=float(p.xy[0, 0]), y=float(p.xy[0, 1]), yaw=float(p.seg_heading[0]), vx=5.0)
    return veh, p, o


class _OwnEstimate(PathDriver):
    """A driver with its own command history (like mpc.driver.MpcDriver): records what it is told was executed."""
    external_commit = True

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.executed: list[Command] = []

    def commit_executed(self, cmd):
        self.executed.append(cmd)


class CommitExecutedTest(unittest.TestCase):
    def test_forwarded_to_an_inner_with_its_own(self):
        veh, p, o = _oval()
        inner = _OwnEstimate(p, veh, {})
        d = EstimatedDriver(inner, StateEstimator(veh, None, estimator_config("kin")), external_commit=True)
        d.reset()
        d.act(o)
        ex = Command(steer=0.123, throttle=0.4, brake=0.0)
        d.commit_executed(ex)
        self.assertEqual(inner.executed, [ex])
        self.assertEqual(d.est.cmds[-1], (ex.steer, ex.throttle, ex.brake))

    def test_inner_without_commit_executed(self):
        veh, p, o = _oval()
        d = EstimatedDriver(PathDriver(p, veh, {}), StateEstimator(veh, None, estimator_config("kin")),
                            external_commit=True)
        d.reset()
        d.act(o)
        d.commit_executed(Command(steer=0.2))
        self.assertEqual(d.est.cmds[-1][0], 0.2)


class _Course:
    def __init__(self, tag):
        self.tag = tag

    def path(self, params):
        return ("path", self.tag)


class _Mapper:
    def __init__(self):
        self.n = 0

    def cones(self):
        self.n += 1                   # the map grows every call: every refit_s a refit
        return [(0.0, 0.0)] * self.n, ["b"] * self.n, None


class _Estimator:
    def __init__(self):
        self.k = 0

    def build(self, cones, labs, pose0, refine=True):
        self.k += 1
        return _Course(self.k), None


class _TwoArg:
    stop_mode = False

    def __init__(self):
        self.calls = []

    def set_path(self, path, course=None):
        self.calls.append((path, course))

    def act(self, o):
        return Command()


class _OneArg(_TwoArg):
    def set_path(self, path):
        self.calls.append((path,))


class RefitSwapTest(unittest.TestCase):
    def _run(self, inner):
        from perception import OnlineRefit
        d = OnlineRefit(inner, _Estimator(), _Mapper(), {}, (0.0, 0.0, 0.0), refit_s=0.5)
        for k in range(5):
            d.act(Obs(t=0.5 * k, x=0.0, y=0.0, yaw=0.0, vx=1.0))
        return d

    def test_set_path_gets_the_new_course(self):
        inner = _TwoArg()
        d = self._run(inner)
        self.assertEqual(d.refits, 4)
        self.assertEqual([c[0] for c in inner.calls], [("path", k) for k in range(1, 5)])
        self.assertEqual([c[1].tag for c in inner.calls], [1, 2, 3, 4])
        self.assertIs(inner.calls[-1][1], d.course)

    def test_one_argument_set_path(self):
        inner = _OneArg()
        d = self._run(inner)
        self.assertEqual(d.refits, 4)
        self.assertEqual(inner.calls, [(("path", k),) for k in range(1, 5)])


class _SendEnv(KinematicEnv):
    """KinematicEnv with an AcRosEnv-like after_send hook; events: the order of act / send / shadow."""
    after_send = None

    def __init__(self, events):
        super().__init__()
        self.events = events

    def step(self, cmd):
        self.events.append(("send", cmd.steer))
        if self.after_send is not None:
            self.after_send()
        return super().step(cmd)


class _Tagged:
    """Shadow: steer = the frame time it was given (to check which frame's shadow lands in the log)."""
    stop_mode = False

    def __init__(self, events):
        self.events = events

    def reset(self):
        pass

    def act(self, o):
        self.events.append(("shadow", o.t))
        return Command(steer=float(o.t), throttle=0.1, brake=0.0)

    @property
    def log(self):
        return {"x": 1.0}


class _Primary(PathDriver):
    def __init__(self, events, *a, **k):
        super().__init__(*a, **k)
        self.events = events

    def act(self, o):
        self.events.append(("primary", o.t))
        return super().act(o)


class SendBeforeShadowsTest(unittest.TestCase):
    def _episode(self, hook: bool, tmp: str, name: str):
        events = []
        env = _SendEnv(events)
        c = make_course("oval", env.vehicle, event="circuit")
        p = c.path({})
        sd = drive.ShadowedDriver(_Primary(events, p, env.vehicle, {}), {"tag": _Tagged(events)})
        rec = FrameRecorder(name, meta={}, root=tmp)
        with drive.after_send(env if hook else object(), sd.flush_shadows) as target:
            self.assertIs(target, env if hook else None)
            res = run_episode(env, sd, c.make_timer(p), c.start_pose(p), EpisodeConfig(traj_hz=0), recorder=rec)
        self.assertIsNone(env.after_send)
        rec.close()
        self.assertEqual(res["status"], "ok")
        meta = json.loads((Path(tmp) / name / "meta.json").read_text(encoding="utf-8"))
        return events, load_episode(Path(tmp) / name / meta["episodes"][0]["file"]), sd

    def test_command_sent_before_shadows(self):
        with tempfile.TemporaryDirectory() as tmp:
            events, d, sd = self._episode(True, tmp, "hook")
            kinds = [e[0] for e in events]
            n = kinds.count("primary")
            self.assertGreater(n, 100)
            self.assertEqual(kinds[:3 * n], ["primary", "send", "shadow"] * n)   # stop-phase frames included
            # each frame's shadow saw that frame's observation, and the log holds it on the same row
            self.assertTrue(np.allclose(d["shadow__tag"][:, 0], d["t"]))
            self.assertIn("log__shadow_ms", d)
            self.assertIn("log__sh_tag_wall_ms", d)
            self.assertIn("log__sh_tag_x", d)
            self.assertTrue((d["log__shadow_ms"] >= 0).all())
            st = sd.shadow_ms_stats()
            self.assertEqual(st["frames"], n)
            self.assertLessEqual(st["mean"], st["max"])

    def test_frame_log_same_without_hook(self):
        """Offline (no after_send): the shadows run when the recorder reads them; same frames, same commands."""
        with tempfile.TemporaryDirectory() as tmp:
            _, a, _ = self._episode(True, tmp, "hook")
            events, b, _ = self._episode(False, tmp, "lazy")
            kinds = [e[0] for e in events]
            n = kinds.count("primary")
            self.assertEqual(kinds[:3 * n], ["primary", "send", "shadow"] * n)  # the recorder reads after step
            self.assertEqual(set(a), set(b))
            for k in a:
                if k not in ("log__shadow_ms", "log__sh_tag_wall_ms"):
                    self.assertTrue(np.array_equal(a[k], b[k], equal_nan=True), k)

    def test_flush_without_recorder(self):
        """No recorder, no hook: each frame's shadows still run (at the next act / stop_mode), on their own frame."""
        events = []
        env = KinematicEnv()
        c = make_course("oval", env.vehicle, event="circuit")
        p = c.path({})
        sd = drive.ShadowedDriver(_Primary(events, p, env.vehicle, {}), {"tag": _Tagged(events)})
        run_episode(env, sd, c.make_timer(p), c.start_pose(p), EpisodeConfig(traj_hz=0))
        prim = [e[1] for e in events if e[0] == "primary"]
        shad = [e[1] for e in events if e[0] == "shadow"]
        self.assertEqual(shad, prim[:len(shad)])
        self.assertGreaterEqual(len(shad), len(prim) - 1)
        sd.flush_shadows()
        self.assertEqual(sd.shadow_cmds["tag"].steer, prim[-1])


if __name__ == "__main__":
    unittest.main()
