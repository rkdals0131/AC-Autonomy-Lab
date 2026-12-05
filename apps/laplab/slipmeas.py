"""Wheel slip ratios from what a car measures (wheel speeds, encoder, calibrated radius, velocity estimate, IMU ax),
for traction control where the platform reports no slip channel (the car_bridge publishes NaN).

    v_l   = (vx - r wy) cos(delta) + (vy + r wx) sin(delta)          the wheel centre's velocity along the wheel
    m     = k sqrt(sigma_v^2 + (sigma_omega R)^2 + (sigma_R omega R)^2) + |ax| tau
    kappa = sign(omega R - v_l) max(0, |omega R - v_l| - m) / max(|v_l|, v_floor)    (a k-sigma lower bound)

Slip source ('slip' option): game = the platform's channel, measured = this module (default with an estimated state).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

SLIP_SOURCES = ("game", "measured")


def resolve_source(source: str | None, estimated_state: bool) -> str:
    """'game' / 'measured', or the default for the state the driver sees (None / '' / 'auto')."""
    if source in (None, "", "auto"):
        return "measured" if estimated_state else "game"
    if source not in SLIP_SOURCES:
        raise ValueError(f"slip source '{source}': {' or '.join(SLIP_SOURCES)}")
    return source


@dataclass(frozen=True)
class SlipConfig:
    v_floor: float = 1.0          # m/s: slip ratio denominator floor
    k_sigma: float = 3.0          # margin in sigmas
    sigma_v: float = 0.1          # m/s: vx sigma when the estimate gives none
    sigma_wheel: float = 0.1      # rad/s: wheel speed noise (realcar.NOISE['wheel'])
    sigma_radius: float = 0.003   # relative: rolling radius after calibration (localization.SENSORS)
    tau_s: float = 1.0 / 60.0     # s: timing between the wheel speeds and the velocity estimate


class MeasuredSlip:
    """Slip ratios from wheel speeds + velocity estimate + calibrated radius. wx, wy: wheel positions from base_link
    (FL FR RL RR, m); radius: effective rolling radius (m)."""

    def __init__(self, wx, wy, radius: float, cfg: SlipConfig | None = None):
        self.wx, self.wy = tuple(float(v) for v in wx), tuple(float(v) for v in wy)
        self.radius = float(radius)
        self.cfg = cfg or SlipConfig()
        self.stats = {"frames": 0, "masked": 0, "margin_max": 0.0}

    @classmethod
    def from_geometry(cls, geom, cfg: SlipConfig | None = None) -> "MeasuredSlip":
        """From a localization.Geometry (its R already holds the calibrated radius scale)."""
        return cls(geom.wx, geom.wy, geom.R, cfg)

    def margin(self, omega_r: float, ax: float, sigma_v: float | None) -> float:
        c = self.cfg
        sv = c.sigma_v if sigma_v is None or not math.isfinite(sigma_v) or sigma_v <= 0.0 else float(sigma_v)
        sw = c.sigma_wheel * self.radius
        sr = c.sigma_radius * abs(omega_r)
        a = abs(ax) if ax is not None and math.isfinite(ax) else 0.0
        return c.k_sigma * math.sqrt(sv * sv + sw * sw + sr * sr) + a * c.tau_s

    def ratios(self, omega, vx: float, vy: float, yaw_rate: float, delta_front, ax: float | None = None,
               sigma_v: float | None = None, radius_scale: float = 1.0) -> tuple:
        """Per-wheel slip ratios (FL FR RL RR). vy: lateral velocity of base_link; delta_front: front wheel angle
        (rad), one value or (FL, FR); ax: measured longitudinal acceleration (m/s^2); sigma_v: the estimate's vx
        sigma (m/s); radius_scale: a further radius factor (the filter's own radius-scale estimate)."""
        if isinstance(delta_front, (int, float)):
            df = (float(delta_front), float(delta_front))
        else:
            df = (float(delta_front[0]), float(delta_front[1]))
        R = self.radius * float(radius_scale)
        out = []
        masked = 0
        for i in range(4):
            d = df[i] if i < 2 else 0.0
            vl = (vx - yaw_rate * self.wy[i]) * math.cos(d) + (vy + yaw_rate * self.wx[i]) * math.sin(d)
            wr = float(omega[i]) * R
            vs = wr - vl
            m = self.margin(wr, ax, sigma_v)
            self.stats["margin_max"] = max(self.stats["margin_max"], m)
            ex = max(0.0, abs(vs) - m)
            if ex == 0.0 and vs != 0.0:
                masked += 1
            out.append(math.copysign(ex, vs) / max(abs(vl), self.cfg.v_floor))
        self.stats["frames"] += 1
        self.stats["masked"] += masked
        return tuple(out)
