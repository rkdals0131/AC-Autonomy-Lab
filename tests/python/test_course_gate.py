"""perception.fit_skidpad layout prior (A4): synthetic skidpad_std only."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "apps" / "laplab"))

import perception as P  # noqa: E402
from skidpad import SkidpadGeometry  # noqa: E402


def _setup():
    geo = SkidpadGeometry.standard()
    layout = {**P.skidpad_layout(geo), "stage_m": 2.1}
    pose = (0.0, -17.1, math.pi / 2)           # front at the start line (y = -15), facing the crossing (+y)
    return geo, layout, pose


def test_prior_centres_match_the_layout():
    geo, layout, pose = _setup()
    pR, pL = P.prior_centres(pose, layout)
    assert np.linalg.norm(pR - geo.c_right) < 1e-6 and np.linalg.norm(pL - geo.c_left) < 1e-6
    assert P.prior_check(geo.c_right, geo.c_left, pose, layout, 7.625, 10.625) == ""
    # one ring pitch off along the heading, rotated, or one centre dragged away: rejected
    assert "prior" in P.prior_check(geo.c_right + [0, 12], geo.c_left + [0, 12], pose, layout)
    assert "rotated" in P.prior_check(geo.c_right + [0, 4.5], geo.c_left - [0, 4.5], pose, layout)
    assert "centre" in P.prior_check(geo.c_right + [3.5, 0], geo.c_left, pose, layout)
    assert "radius" in P.prior_check(geo.c_right, geo.c_left, pose, layout, 9.0, 10.6)


def test_sparse_or_misleading_map_falls_back_to_the_prior():
    geo, layout, pose = _setup()
    rng = np.random.default_rng(3)
    cones = geo.cones_xy
    # a few near cones only, plus a decoy ring set one ring pitch further on (what fooled the open search)
    near = cones[cones[:, 1] < -2.0][::3]
    decoy = cones[cones[:, 1] > 2.0] + np.array([0.0, 12.0])
    xy = np.vstack([near, decoy]) + rng.normal(0.0, 0.1, (len(near) + len(decoy), 2))
    est, diag = P.fit_skidpad(xy, [""] * len(xy), pose, layout)
    err = max(np.linalg.norm(est.c_right - geo.c_right), np.linalg.norm(est.c_left - geo.c_left))
    assert err < 1.5 and diag["gate"] in ("fit", "prior_fit", "prior")
    # a refit from the previous centres that lands off the prior is rejected (OnlineRefit keeps the last course)
    with pytest.raises(ValueError, match="refit rejected"):
        P.fit_skidpad(decoy, [""] * len(decoy), pose, layout, init=(geo.c_right + [0, 12], geo.c_left + [0, 12]))


def test_full_map_fit_is_unchanged():
    geo, layout, pose = _setup()
    xy = geo.cones_xy + np.random.default_rng(1).normal(0.0, 0.05, geo.cones_xy.shape)
    est, diag = P.fit_skidpad(xy, [""] * len(xy), pose, layout)
    assert diag["gate"] == "fit"
    assert max(np.linalg.norm(est.c_right - geo.c_right), np.linalg.norm(est.c_left - geo.c_left)) < 0.1
