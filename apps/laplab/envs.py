"""Episode environments. Every environment offers the same blocking interface:

    obs = env.reset(x, y, yaw)   # put the car at a standstill there and take control
    obs = env.step(cmd)          # apply a command, return the next frame
    env.release()                # give control back (disarm); the car should already be stopped

`step` raises Interrupted when the episode cannot continue (human takeover, game paused, stale data).
KinematicEnv is an offline stand-in (no game, no ROS) for tests and dry runs of the tuning loop.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from driver import Command, Obs, VehicleInfo


class Interrupted(Exception):
    def __init__(self, reason: str, human: bool = False):
        super().__init__(reason)
        self.reason = reason
        self.human = human


@dataclass
class KinematicConfig:
    dt: float = 0.02               # frame period (s)
    grip_mps2: float = 13.0        # friction circle radius
    a_drive_max: float = 7.0       # at low speed
    power_per_mass: float = 160.0  # W/kg -> a_drive <= P/(m v)
    a_brake_max: float = 13.0
    drag_coef: float = 0.0012      # a_drag = c v^2
    steer_tau_s: float = 0.08      # first-order steering actuator lag
    v_top: float = 33.0
    # toy traction model of the driven (rear) axle: past `traction_mps2` the wheels spin, the slip ratio rises
    # and the drive force falls off (peak at slip 0.1), so launch control and traction control matter
    traction_mps2: float = 9.0


class KinematicEnv:
    """Kinematic bicycle with a friction circle: asking for more lateral acceleration than the grip makes the
    car run wide (understeer), so a too-aggressive driver leaves the corridor."""

    def __init__(self, vehicle: VehicleInfo | None = None, cfg: KinematicConfig | None = None):
        self.vehicle = vehicle or VehicleInfo()
        self.cfg = cfg or KinematicConfig()
        self.t = 0.0
        self.x = self.y = self.yaw = self.v = self.delta = self.r = 0.0
        self.slip = 0.0

    def reset(self, x: float, y: float, yaw: float) -> Obs:
        self.x, self.y, self.yaw = x, y, yaw
        self.v = self.delta = self.r = 0.0
        self.t += 1.0
        return self._obs()

    def step(self, cmd: Command) -> Obs:
        c, veh = self.cfg, self.vehicle
        dt = c.dt
        target = max(-1.0, min(1.0, cmd.steer)) * veh.max_wheel_steer_rad
        self.delta += (target - self.delta) * min(1.0, dt / c.steer_tau_s)
        v = self.v
        r_cmd = v * math.tan(self.delta) / veh.wheelbase_m
        a_y = v * r_cmd
        if abs(a_y) > c.grip_mps2 and v > 0.1:
            r_cmd = math.copysign(c.grip_mps2 / v, r_cmd)
            a_y = math.copysign(c.grip_mps2, a_y)
        usage = min(1.0, abs(a_y) / c.grip_mps2)
        long_avail = c.grip_mps2 * math.sqrt(max(0.0, 1.0 - usage * usage))
        a_drive = min(c.a_drive_max, c.power_per_mass / max(v, 1.0)) * max(0.0, min(1.0, cmd.throttle))
        trac = min(c.traction_mps2, long_avail)
        if a_drive > trac > 0.0:  # wheelspin: past the peak of the tyre curve
            self.slip = 0.1 + 0.5 * (a_drive / trac - 1.0)
            a_drive = trac * max(0.6, 1.0 - 0.8 * (self.slip - 0.1))
        else:
            self.slip = 0.1 * a_drive / trac if trac > 0.0 else 0.0
        a_brk = c.a_brake_max * max(0.0, min(1.0, cmd.brake)) if v > 0.01 else 0.0
        a_x = max(-long_avail, min(long_avail, a_drive - a_brk)) - c.drag_coef * v * v
        self.v = max(0.0, min(c.v_top, v + a_x * dt))
        self.r = r_cmd
        self.yaw = (self.yaw + r_cmd * dt + math.pi) % (2 * math.pi) - math.pi
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt
        self.t += dt
        return self._obs()

    def release(self) -> None:
        pass

    def close(self) -> None:
        pass

    def _obs(self) -> Obs:
        return Obs(t=self.t, x=self.x, y=self.y, yaw=self.yaw, vx=self.v, vy=0.0, yaw_rate=self.r, gear=1, rpm=0.0,
                   slip_ratio=(0.0, 0.0, self.slip, self.slip),
                   steer_meas=self.delta / self.vehicle.max_wheel_steer_rad)
