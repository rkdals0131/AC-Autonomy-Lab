"""apps/laplab/latency.py: response detection and step fractions (no game needed).

  pixi run python -m pytest -q tests/python/test_latency.py
"""
from __future__ import annotations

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



if __name__ == "__main__":
    unittest.main()
