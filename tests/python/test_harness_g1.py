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


if __name__ == "__main__":
    unittest.main()
