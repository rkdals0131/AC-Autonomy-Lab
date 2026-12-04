"""The sensor minimums of docs/18 hold end to end: the stack works at the minimum and breaks below it.

- LiDAR at the start line (beam casting -> our cone detector -> ghost-aware map -> skidpad course fit): a 16-beam,
  2 deg class LiDAR fits the skidpad from the staging point; with cones only seen to 9 m it cannot.
- Rotating-sweep deskew: at the Accel end speed the detector with per-point time + odometry deskew keeps its
  precision; without the per-point time the detections fall apart.
- Closed loop (bench, DynEnv, the shipped `lidar` table model): Skidpad needs cones seen to 12 m from the staging
  point; at 10 m there is no course.
- Single scan: the minimum LiDAR detects most cones at 8-12 m; with 1.4 deg columns it does not.
"""
from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import sensor_req as R  # noqa: E402

MIN_LIDAR = replace(R.BASE, name="min", elev_deg=R.band(2.0), az_res_deg=0.35)


class LidarMinimumTest(unittest.TestCase):
    def test_skidpad_fit_from_staging_at_minimum_and_not_below(self):
        ok = R.staging_course(MIN_LIDAR, "skidpad", scans=6)
        self.assertTrue(ok["ok"], ok)
        self.assertLess(ok["c_err_m"], 0.10)
        self.assertLess(abs(ok["r_path_err_m"]), 0.05)
        short = R.staging_course(replace(MIN_LIDAR, max_range_m=9.0), "skidpad", scans=6)
        self.assertFalse(short["ok"], short)

    @pytest.mark.slow
    def test_cones_detected_to_12m_at_minimum_and_not_below(self):
        def recall_8_12(cfg):
            r = R.run_config(cfg, "field", frames=8)
            return next(b["recall"] for b in r["bins"] if b["r_lo"] == 8.0)
        self.assertGreater(recall_8_12(MIN_LIDAR), 0.6)
        self.assertLess(recall_8_12(replace(MIN_LIDAR, az_res_deg=1.4)), 0.45)

    def test_accel_lane_from_staging_at_minimum(self):
        r = R.staging_course(MIN_LIDAR, "accel", scans=6)
        self.assertTrue(r["ok"], r)
        self.assertLess(abs(r["lat_err_finish_m"]), 0.25)       # half the lane margin of a 1.4 m car in 3 m

    def test_deskew_needed_at_accel_speed(self):
        with_t = R.run_config(replace(R.BASE, name="deskew"), "accel", frames=4, speed=30.0)
        no_t = R.run_config(replace(R.BASE, name="no deskew", deskew=False), "accel", frames=4, speed=30.0)
        self.assertGreater(with_t["precision"], 0.9)
        self.assertLess(with_t["pos_p95_cm"], 15.0)
        self.assertLess(no_t["precision"], 0.5)


class ClosedLoopRangeTest(unittest.TestCase):
    def run_cond(self, name):
        import bench as B
        cond = R.bench_conditions()[name]
        cand = B.Candidate.from_spec("name=trim,driver=trim,transitions=clothoid")
        job = {"candidate": B.asdict(cand), "event": B.parse_event("skidpad:skidpad_std:ksae"),
               "env": B.parse_env("kinematic"), "cond_name": name, "cond": cond, "seed": 0}
        return B.run_job(job)

    def test_skidpad_needs_12m(self):
        ok = self.run_cond("range 12")
        self.assertEqual(ok["status"], "ok", ok)
        self.assertEqual(ok["cones"], 0)
        bad = self.run_cond("range 10")
        self.assertEqual(bad["status"], "dnf")
        self.assertIn("no_course", bad["reason"])


if __name__ == "__main__":
    unittest.main()
