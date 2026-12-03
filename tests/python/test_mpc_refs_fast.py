"""MpcDriver.set_path cost (A4): refs.path_profile / speed_profile_fast and refs.skidpad_corridor_fast must give
the same values as driver.PathDriver._profile and SkidpadCourse.corridor. Synthetic courses only."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from courses import make_course  # noqa: E402
from driver import PathDriver, VehicleInfo, default_params  # noqa: E402
from mpc import refs  # noqa: E402


def _courses():
    veh = VehicleInfo()
    return [("skidpad clothoid", make_course("skidpad_std", veh, event="skidpad", scoring="ksae",
                                             transitions="clothoid")),
            ("skidpad tangent", make_course("skidpad_std", veh, event="skidpad", scoring="fs")),
            ("skidpad trim", make_course("skidpad_std", veh, event="skidpad", scoring="ksae", driver="trim",
                                         transitions="clothoid")),
            ("accel", make_course("accel_std", veh, event="accel")),
            ("oval", make_course("oval", veh)),
            ("oval fc", make_course("oval", veh, friction_circle="on"))]


class TestFastProfile(unittest.TestCase):
    def test_same_profile(self):
        base = default_params()
        variants = [{}, {"ramp0": 0.8, "dip0": 0.9}, {"a_lat": 9.0, "a_brake": 6.0, "a_acc": 4.0}]
        for name, c in _courses():
            for extra in variants:
                p = {**base, **extra}
                path = c.path(p)
                a = PathDriver._profile(path, p)
                b = refs.path_profile(path, p)
                np.testing.assert_allclose(b, a, rtol=0, atol=1e-12, err_msg=f"{name} {extra}")
                # array a_lat and v_max (the MPC's fixed point and steering-rate cap)
                q = {**p, "a_lat": np.linspace(8.0, 14.0, path.n), "v_max": np.linspace(25.0, 12.0, path.n)}
                np.testing.assert_allclose(refs.path_profile(path, q), PathDriver._profile(path, q), rtol=0,
                                           atol=1e-12, err_msg=f"{name} arrays")


class TestFastCorridor(unittest.TestCase):
    def test_same_corridor(self):
        for name, c in _courses():
            if type(c).__name__ != "SkidpadCourse":
                continue
            for extra in ({}, {"ramp0": 0.8}):
                path = c.path({**default_params(), **extra})
                a = c.corridor(path)
                b = refs.skidpad_corridor_fast(c, path)
                np.testing.assert_array_equal(b.left, a.left, err_msg=name)
                np.testing.assert_array_equal(b.right, a.right, err_msg=name)
                np.testing.assert_array_equal(b.s, a.s)

    def test_rays_beside_the_path(self):
        # points off the path (a refit moves the path a little against the cones): shift the path sideways
        c = make_course("skidpad_std", VehicleInfo(), event="skidpad", scoring="ksae", transitions="clothoid")
        path = c.path(default_params())
        for off in (-0.37, 0.21, 0.9):
            nrm = np.stack([-path.seg_dir[:, 1], path.seg_dir[:, 0]], axis=1)
            moved = type("P", (), {})()
            moved.xy, moved.seg_dir, moved.s, moved.length = path.xy + off * nrm, path.seg_dir, path.s, path.length
            a = c.corridor(moved)
            b = refs.skidpad_corridor_fast(c, moved)
            np.testing.assert_array_equal(b.left, a.left)
            np.testing.assert_array_equal(b.right, a.right)


class TestPathRefSame(unittest.TestCase):
    def test_build_same_as_before(self):
        veh = VehicleInfo()
        ay = np.stack([np.arange(2.0, 36.0, 2.0), np.linspace(15.0, 13.0, 17)])
        for name, c in _courses():
            p = {**default_params(), "mpc_a_lat": 15.0}
            path = c.path(p)
            new = refs.PathRef.build(path, veh, p, c, ay_table=ay, steer_rate=3.0, rate_frac=0.7)
            fast = (refs.path_profile, refs.skidpad_corridor_fast)
            try:                          # the slow originals
                refs.path_profile = PathDriver._profile
                refs.skidpad_corridor_fast = lambda course, pth: course.corridor(pth)
                old = refs.PathRef.build(path, veh, p, c, ay_table=ay, steer_rate=3.0, rate_frac=0.7)
            finally:
                refs.path_profile, refs.skidpad_corridor_fast = fast
            for k in ("v_ref", "left", "right", "kappa", "s"):
                np.testing.assert_allclose(getattr(new, k), getattr(old, k), rtol=0, atol=1e-12,
                                           err_msg=f"{name} {k}")


if __name__ == "__main__":
    unittest.main()
