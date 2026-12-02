"""apps/laplab/maneuvers.py: identification maneuvers on the offline kinematic stand-in."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from envs import KinematicConfig, KinematicEnv  # noqa: E402
from maneuvers import Area, CircleRef, default_plan, make, run_maneuver  # noqa: E402
from driver import Obs  # noqa: E402

AREA = Area(-10.0, 240.0, -160.0, 160.0)


def env():
    return KinematicEnv(cfg=KinematicConfig(a_drive_max=12.0, traction_mps2=8.0, grip_mps2=13.0))


class ManeuverTests(unittest.TestCase):
    def test_circle_errors_sign(self):
        c = CircleRef(0.0, 0.0, 10.0, 1)           # counter-clockwise: the centre is on the left
        e_y, e_psi, k = c.errors(Obs(t=0, x=0.0, y=-9.0, yaw=0.0, vx=5.0))
        self.assertAlmostEqual(e_y, 1.0, places=6)
        self.assertAlmostEqual(e_psi, 0.0, places=6)
        self.assertAlmostEqual(k, 0.1)
        c = CircleRef(0.0, 0.0, 10.0, -1)          # clockwise, heading -x at the bottom: centre on the right
        e_y, e_psi, k = c.errors(Obs(t=0, x=0.0, y=-11.0, yaw=math.pi, vx=5.0))
        self.assertAlmostEqual(e_y, 1.0, places=6)
        self.assertAlmostEqual(abs(e_psi), 0.0, places=6)

    def test_circle_finds_the_grip_limit(self):
        rec = run_maneuver(env(), make("circle", r=12.0, dir=1, v0=7.0, rate=0.4, v_end=30.0, hold_s=1.0), AREA,
                           env().vehicle)
        self.assertEqual(rec["status"], "ok")
        self.assertAlmostEqual(rec["marks"]["v_limit"], math.sqrt(13.0 * 12.0), delta=1.2)

    def test_straight_maneuvers_stay_in_the_area(self):
        for m in (make("launch", thr=1.0, v_end=25.0, dist_m=130.0), make("brake", v=14.0, brake=0.5, v_end=0.3),
                  make("step_steer", v=10.0, amp=-0.3, hold_s=2.0), make("ramp_steer", v=10.0, dir=1, rate=0.1,
                                                                         max=0.6)):
            rec = run_maneuver(env(), m, AREA, env().vehicle)
            self.assertEqual(rec["status"], "ok", m.name())
            self.assertTrue(all(AREA.inside(p[1], p[2]) for p in rec["traj"]), m.name())

    def test_long_coast_is_truncated_at_the_area_edge(self):
        rec = run_maneuver(env(), make("coast", v=22.0, brake=0.0, off_s=120.0, v_end=0.5), AREA, env().vehicle)
        self.assertEqual((rec["status"], rec["reason"]), ("truncated", "area_edge"))
        self.assertTrue(all(AREA.inside(p[1], p[2]) for p in rec["traj"]))

    def test_plan_names_are_unique(self):
        names = [m.name() for m in default_plan()]
        self.assertEqual(len(names), len(set(names)))


class LabelTests(unittest.TestCase):
    def test_dynfit_episode_kinds_from_maneuver_labels(self):
        import numpy as np
        import dynfit
        n_seg = (600, 900, 1200)                      # 10 s launch run, 15 s circle run, 20 s unlabelled lap
        n = sum(n_seg)
        t = np.arange(n) / 60.0
        epoch = np.repeat([1, 2, 3], n_seg)
        lab = np.repeat(np.array(["launch", "circle", ""], dtype="<U16"), n_seg)
        z4 = np.zeros((n, 4))
        d = {"t": t, "x": t, "y": np.zeros(n), "armed": np.ones(n, bool), "paused": np.zeros(n, bool),
             "cmd_steer": np.zeros(n), "cmd_throttle": np.zeros(n), "cmd_brake": np.zeros(n), "acc": np.zeros((n, 3)),
             "epoch": epoch, "w_fx": z4, "w_fy": z4, "w_slip_angle_deg": z4, "w_slip_ratio": z4, "man_kind": lab}
        d = dynfit.prepare(d)
        self.assertEqual(list(d["seg_kind"]), ["launch", "maneuver", "skidpad"])
        d["src"] = "x.npz"
        dynfit.split([d], 0.5, set())
        self.assertTrue(d["train"].any())


if __name__ == "__main__":
    unittest.main()
