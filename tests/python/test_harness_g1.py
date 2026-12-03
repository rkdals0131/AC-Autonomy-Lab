"""Harness fixes before the first MPC game slot (G1): the executed command reaches a shadow's own estimator, the
primary's command is sent before the shadows are computed, and a map refit hands the new course to set_path.
Synthetic only (KinematicEnv, oval)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from courses import make_course  # noqa: E402
from driver import Command, Obs, PathDriver, VehicleInfo  # noqa: E402
from estimator import EstimatedDriver, StateEstimator, estimator_config  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
