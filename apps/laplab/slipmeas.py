"""Wheel slip ratios from what a car measures, for traction control without the game's slip channel (docs/10 §14).

The game and DynEnv report each wheel's slip ratio. A real car does not: its car_bridge publishes NaN on
WheelState.slip_ratio (contract.py), so the MPC driver's traction control (mpc_tc_slip) would be off. This module
makes the slip ratio from the car's own measurements:

  - the four wheel speeds (rad/s) and the front wheel angles (steering encoder);
  - the effective rolling radius (localization.py calibrate: a loaded tyre rolls on a smaller radius);
  - the vehicle velocity estimate (localization.py's EKF on IMU + wheels + cones / GNSS, or an INS), with its
    1-sigma vx error when the estimate carries one;
  - the measured longitudinal acceleration (IMU).

    v_l   = (vx - r wy) cos(delta) + (vy + r wx) sin(delta)          the wheel centre's velocity along the wheel
    v_s   = omega R - v_l                                              slip velocity
    m     = k sqrt(sigma_v^2 + (sigma_omega R)^2 + (sigma_R omega R)^2) + |ax| tau
    kappa = sign(v_s) max(0, |v_s| - m) / max(|v_l|, v_floor)

Why a margin m. The car drives all four wheels, so no wheel rolls freely and the speed reference is the estimate:
its error enters every wheel's slip at once, divided by the speed. Near standstill a 0.1 m/s error is a slip ratio
of 0.1 at the 1 m/s floor, a third of a typical target. kappa above is the slip the measurements show beyond their
own uncertainty (a k-sigma lower bound): a traction control acting on it does not cut the throttle on estimation
error. Real wheel spin is a slip velocity of metres per second, well beyond m, so it is still caught at once; what
the margin hides is slip of a few tenths of a m/s, which is below any useful target except at walking pace.

The terms, from physics and the sensor model (nothing fitted to the game):
  - sigma_v: the estimate's own vx sigma (localization.py's covariance; an INS's twist covariance), else
    SlipConfig.sigma_v;
  - sigma_omega: wheel speed sensor noise (realcar.NOISE['wheel']);
  - sigma_R: the rolling radius left after calibration (localization.SENSORS['wheel_radius'], relative);
  - |ax| tau: the wheel speeds and the velocity estimate are not sampled at the same instant (separate sensors and
    messages, the estimate's filter lag); during a launch at ax the car's speed changes by ax tau in that time.
    tau = one sensor frame (1/60 s);
  - k = 3: one-sided 3 sigma, 0.13 % of independent samples;
  - v_floor = 1 m/s, as DynEnv's own slip ratio (sim.v_eps) and localization's: below it the slip ratio is the slip
    velocity in m/s.

Slip source option ('slip' in drive.py, bench conditions, FusionEnv, ros_env.AcRosEnv):
  game      the slip ratio the platform reports (the game's / DynEnv's channel; NaN on the car: no traction control)
  measured  this module
Default: game when the driver sees the true state, measured when it sees an estimate (an estimated odom in the
game, localization.FusionEnv without privileged signals, the real car).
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
    """Slip ratios from wheel speeds + velocity estimate + calibrated radius (see the module text).

    wx, wy: wheel positions from base_link (FL FR RL RR, m); radius: effective rolling radius (m)."""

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
