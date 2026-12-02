"""Limit-cornering driver: curvature-level path following with yaw-rate feedback, and the front slip angle as the
limit signal (the car is front-limited: understeer).

Steering (per frame):
    kappa_des = kappa_path(s + v * tr_preview) - e_y / lam^2 - 2 zeta e_psi / lam - tr_ki * integral(e_y)
    delta     = atan(L kappa_des) + k_us * v^2 kappa_des + tr_kr * (v kappa_des - yaw_rate)
  With the car following kappa_des, the lateral error obeys e'' + 2 zeta (v/lam) e' + (v/lam)^2 e = 0: it decays
  over a distance of about lam metres whatever the speed. The integral removes the steady offset of running wide.
  While the front axle is past its slip cap the yaw-rate term may not add steering (more steer past the tyre peak
  only scrubs).

Speed: the path profile (a_lat, ramp/dip windows) and a speed PI, as in PathDriver, plus a cut of k_alpha m/s per
degree of filtered front slip angle above alpha_cap. At the front limit the radius is held by the speed.

Needs Obs.slip_angle_deg (game, DynEnv); without wheel data the slip cap is inactive.
"""
from __future__ import annotations

import math

from driver import Command, Obs, PathDriver
from track import wrap_pi


class TrimDriver(PathDriver):
    ALPHA_TAU_S = 0.08      # low-pass on the front slip angle
    IE_MAX = 6.0            # integral clamp (m s)

    def reset(self) -> None:
        super().reset()
        self.ie = 0.0
        self.alpha_f = 0.0
        self.last_t = None
        self.last_kappa_sign = 0.0
        self.log: dict[str, float] = {}

    def _front_slip(self, o: Obs) -> float | None:
        a, w = o.slip_angle_deg, o.wheel_load_n
        if not a:
            return None
        if w and (w[0] + w[1]) > 1.0:
            return (abs(a[0]) * w[0] + abs(a[1]) * w[1]) / (w[0] + w[1])
        return 0.5 * (abs(a[0]) + abs(a[1]))

    def act(self, o: Obs) -> Command:
        if not hasattr(self, "ie"):
            self.reset()
        p, st, trk, veh = self.params, self.state, self.track, self.vehicle
        pr = trk.project(o.x, o.y, st.hint)
        st.hint, st.proj = pr.index, pr
        v = max(o.vx, 0.0)
        dt = 0.0 if self.last_t is None else min(max(o.t - self.last_t, 0.0), 0.1)
        self.last_t = o.t

        a_f = self._front_slip(o)
        if a_f is not None and dt > 0.0:
            self.alpha_f += (a_f - self.alpha_f) * min(1.0, dt / self.ALPHA_TAU_S)

        # ---- steering
        e_y = pr.d
        e_psi = wrap_pi(o.yaw - pr.heading)
        kappa = trk.interp(trk.curvature, pr.s + v * p["tr_preview"])
        sgn = math.copysign(1.0, kappa) if abs(kappa) > 1e-3 else 0.0
        if sgn != self.last_kappa_sign:        # new corner direction (or a straight): restart the integral
            self.ie = 0.0
            self.last_kappa_sign = sgn
        if v > 3.0 and not self.stop_mode:
            self.ie = min(max(self.ie + e_y * dt, -self.IE_MAX), self.IE_MAX)
        lam = p["tr_lambda"]
        kappa_des = kappa - e_y / (lam * lam) - 2.0 * p["tr_zeta"] * e_psi / lam - p["tr_ki"] * self.ie
        r_err = v * kappa_des - o.yaw_rate
        fb = p["tr_kr"] * r_err
        if self.alpha_f > p["alpha_cap"] and fb * kappa_des > 0.0:
            fb = 0.0                           # past the front peak: do not ask for more steer
        delta = math.atan(veh.wheelbase_m * kappa_des) + p["k_us"] * v * v * kappa_des + fb
        steer = max(-1.0, min(1.0, delta / veh.max_wheel_steer_rad))

        # ---- speed: profile + PI (base class), with the front-slip cut on the target
        v_t = 0.0 if self.stop_mode else trk.interp(self.profile, pr.s + v * p["t_preview"])
        if not self.stop_mode and self.alpha_f > p["alpha_cap"]:
            v_t = max(v_t - p["k_alpha"] * (self.alpha_f - p["alpha_cap"]), 0.6 * v_t)
        st.v_target = v_t
        err = v_t - v
        if 0.0 < dt < 0.2:
            st.integ = min(max(st.integ + err * dt, -4.0), 4.0)
        u = p["kp_speed"] * err + self.KI_SPEED * st.integ
        if self.stop_mode:
            u = min(u, -0.6)
        throttle, brake = (min(u, 1.0), 0.0) if u >= 0.0 else (0.0, min(-u, 1.0))
        gear = 1 if (o.gear <= 0 and v_t > 0.2) else -2
        self.log = {"alpha_f": self.alpha_f, "kappa_des": kappa_des, "ie": self.ie, "v_t": v_t}
        return Command(steer=steer, throttle=throttle, brake=brake, gear=gear)
