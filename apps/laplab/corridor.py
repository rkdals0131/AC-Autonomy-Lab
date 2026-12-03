"""Corridor: the drivable band around a reference path, as courses report it (course.corridor(path)).

    cor = course.corridor(path)          # Corridor(s, left, right)
    left, right = cor.at(s)              # interpolated at arc length s of the path

s: the path's own arc length at its points (path.s); left / right: signed lateral offsets in metres from the
path (+ = left of the driving direction), normally left > 0 > right. The edges are the cone lines (cone
centres), so a consumer subtracts the car's half width, the cone radius and its own margin. Closed paths
(circuits) wrap around at `length`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Corridor:
    s: np.ndarray
    left: np.ndarray
    right: np.ndarray
    closed: bool = False
    length: float | None = None      # path length (closed: the wrap period); default s[-1]

    def __post_init__(self):
        self.s = np.asarray(self.s, dtype=float)
        self.left = np.asarray(self.left, dtype=float)
        self.right = np.asarray(self.right, dtype=float)
        if not (len(self.s) == len(self.left) == len(self.right)):
            raise ValueError("corridor: s, left and right must have the same length")
        if self.length is None:
            self.length = float(self.s[-1]) if len(self.s) else 0.0

    def at(self, s: float) -> tuple[float, float]:
        """(left, right) at arc length s, linear between the points (closed: modulo the length)."""
        if self.closed and self.length:
            q = float(s) % self.length
            return (float(np.interp(q, self.s, self.left, period=self.length)),
                    float(np.interp(q, self.s, self.right, period=self.length)))
        return float(np.interp(s, self.s, self.left)), float(np.interp(s, self.s, self.right))

    def width(self) -> np.ndarray:
        return self.left - self.right
