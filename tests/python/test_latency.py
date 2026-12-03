"""apps/laplab/latency.py: response detection, step fractions and the state MMF parser (no game needed).

  pixi run python -m pytest -q tests/python/test_latency.py
"""
from __future__ import annotations

import math
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import latency  # noqa: E402


class Detection(unittest.TestCase):
    def test_first_change(self):
        v = np.r_[np.zeros(10), 0.0, 0.0, 1.0, 1.0]
        self.assertEqual(latency.first_change(v, 10, 0.5), 12)
        # a steady drift is not a response, a jump on top of it is
        drift = np.arange(30) * 0.02
        self.assertIsNone(latency.first_change(drift, 15, 0.05))
        drift[20:] += 0.3
        self.assertEqual(latency.first_change(drift, 15, 0.05), 20)
        # noise raises the threshold
        rng = np.random.default_rng(0)
        noisy = rng.normal(0.0, 0.1, 40)
        noisy[25:] += 2.0
        self.assertEqual(latency.first_change(noisy, 20, 0.01), 25)

    def test_step_fractions(self):
        v = np.r_[np.zeros(10), 0.0, 0.0, 0.25, 1.0, np.ones(12)]
        f = latency.step_fractions(v, 10)
        self.assertEqual(f[:5], [0.0, 0.0, 0.25, 1.0, 1.0])
        self.assertEqual(latency.frames_to(f), 3)
        self.assertEqual(latency.frames_to(f, 0.2), 2)
        self.assertIsNone(latency.step_fractions(np.zeros(30), 10))      # no change
        self.assertIsNone(latency.step_fractions(np.ones(12), 5))        # too short

    def test_hz_class(self):
        self.assertEqual(latency.hz_class(16667), 60)
        self.assertEqual(latency.hz_class(16500), 60)
        self.assertEqual(latency.hz_class(6250), 160)
        self.assertEqual(latency.hz_class(0), 0)

    def test_percentiles(self):
        p = latency.percentiles([1, 2, 3, None, float("nan"), 4])
        self.assertEqual((p["n"], p["min"], p["max"], p["median"]), (4, 1.0, 4.0, 2.5))
        self.assertEqual(latency.percentiles([])["n"], 0)


class StateParser(unittest.TestCase):
    def test_parse_state(self):
        b = bytearray(latency.STATE_SIZE)
        struct.pack_into("<6Q", b, 32, 77, 123456789, 5_000_000, 4_000_000, 3, 42)
        struct.pack_into("<3d", b, 352, 0.0, 0.0, -1.0)            # car look: north (AC z = south)
        struct.pack_into("<3d", b, 376, 0.0, 1.0, 0.0)             # up
        struct.pack_into("<3d", b, 472, 0.0, math.radians(10.0), 0.0)
        struct.pack_into("<3d", b, 424, 0.0, 0.0, 0.5)
        struct.pack_into("<2f2i5f", b, 544, 5.0, 3000.0, 1, 1, 0.4, 0.0, 1.0, 0.0, -31.5)
        struct.pack_into("<f", b, 592, 120.0)
        a = math.radians(6.0)
        for i in range(4):
            o = latency.WHEEL_OFF + i * latency.WHEEL_SIZE
            look = (-math.sin(a), 0.0, -math.cos(a)) if i == 0 else (0.0, 0.0, -1.0)   # FL turned 6 deg to the left
            struct.pack_into("<3d", b, o + 48, *look)
            struct.pack_into("<f", b, o + 72, 10.0 + i)
            struct.pack_into("<f", b, o + 100, 100.0 * (i + 1))
        s = latency.parse_state(bytes(b))
        self.assertEqual((s["frame"], s["qpc_ns"], s["psim_us"], s["last_seq"]), (77, 123456789, 4_000_000, 42))
        self.assertAlmostEqual(s["gas"], 0.4, places=6)
        self.assertAlmostEqual(s["steer_deg"], -31.5, places=5)
        self.assertAlmostEqual(s["yaw_rate_dps"], 10.0, places=9)
        self.assertAlmostEqual(s["ax"], 0.5 * 9.80665, places=9)
        self.assertAlmostEqual(abs(s["wsteer_fl_deg"]), 6.0, places=6)
        self.assertAlmostEqual(s["omega_f"], 10.5, places=5)
        self.assertAlmostEqual(s["fx_r"], 700.0, places=3)


if __name__ == "__main__":
    unittest.main()
