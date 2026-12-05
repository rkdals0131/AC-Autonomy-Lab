"""Limit-cornering driver: curvature-level path following with yaw-rate feedback, and the front slip angle as the
limit signal (the car is front-limited: understeer).

Steering (per frame):
    kappa_des = kappa_path(s + v * tr_preview) - e_y / lam^2 - 2 zeta e_psi / lam - tr_ki * integral(e_y)
    delta     = atan(L kappa_des) + k_us * v^2 kappa_des + tr_kr * (v kappa_des - yaw_rate)
  With the car following kappa_des, the lateral error obeys e'' + 2 zeta (v/lam) e' + (v/lam)^2 e = 0: it decays
  over a distance of about lam metres whatever the speed. The integral removes the steady offset of running wide;
  the error is clipped to +-`IE_BAND` before it is integrated and the integral is held for `IE_HOLD_S` after each
  change of corner direction (no wind-up from the transients after the entry and the crossover, which in game ran
  0.6-0.7 m wide and then overshot into the inner cones).
  Untimed transition laps: the reference is shifted outward by tr_off0 (m) at the start of each ramp window of the
  route (entry, crossover), fading to zero at its end, so the overshoot after a transition stays off the inner
  cones.
  While the front axle is past its slip cap the yaw-rate term may not add steering (more steer past the tyre peak
  only scrubs).

Speed: the path profile (a_lat, ramp/dip windows) and a speed PI, as in PathDriver, plus a cut of k_alpha m/s per
degree of filtered front slip angle above alpha_cap. At the front limit the radius is held by the speed.

Pedals at the limit (in game, bang-bang pedals at the grip limit locked the fronts under braking and then spun the
car on full throttle):
- friction circle: with lateral acceleration a_y the pedals get what is left, |pedal| <= sqrt(1 - (a_y/a_ref)^2)
  (at least `PEDAL_FLOOR`), a_ref = a_lat;
- slew limit on throttle and brake (`PEDAL_RATE` per second);
- rear guard: rear slip angle above `rear_cap` cuts the throttle (power oversteer).

Steering slew (optional): params["tr_steer_rate"] > 0 limits the steering command to that many normalized units
per second (actuator.trim_steer_rate(profile) gives it from a vehicle profile, docs/14); 0 / absent = off, the
command is unchanged. steer_prev is the last command it slews from: a caller that executed something else (the
MPC falling back to trim) sets it to the executed steer before act().

Learned feedforward (ilc.py): `ilc = {"s": [...], "dk": [...], "dv": [...]}` adds dk(s) to the path curvature the
steering reads and dv(s) to the speed target. `trace` keeps (s, e_y, v, alpha_f) of every frame for the next ILC
update.

Needs Obs.slip_angle_deg (game, DynEnv); without wheel data the slip cap is inactive.
"""
from __future__ import annotations

import math

import numpy as np

from driver import Command, Obs, PathDriver
from track import wrap_pi


class TrimDriver(PathDriver):
    ALPHA_TAU_S = 0.25      # low-pass on the front slip angle (per-frame values swing several degrees)
    IE_MAX = 6.0            # integral clamp (m s)
    PEDAL_RATE = 3.0        # max pedal change per second (0 -> 1 in a third of a second)
    PEDAL_FLOOR = 0.25      # pedals always get at least this much
    IE_BAND = 0.25          # the lateral error is clipped to this before it is integrated (m)
    IE_HOLD_S = 1.5         # no integration this long after a change of corner direction (s)
    ilc: dict | None = None  # learned curvature correction {"s": array, "dk": array} (ilc.py)

    def reset(self) -> None:
        super().reset()
        self.ie = 0.0
        self.alpha_f = 0.0
        self.alpha_r = 0.0
        self.thr = 0.0
        self.brk = 0.0
        self.last_t = None
        self.last_kappa_sign = 0.0
        self.t_turn = -1e9
        self.steer_prev = None
        self.trace: list[tuple[float, float, float]] = []
        self.log: dict[str, float] = {}

    def _front_slip(self, o: Obs) -> float | None:
        a, w = o.slip_angle_deg, o.wheel_load_n
        if not a:
            return None
        if w and (w[0] + w[1]) > 1.0:
            return (abs(a[0]) * w[0] + abs(a[1]) * w[1]) / (w[0] + w[1])
        return 0.5 * (abs(a[0]) + abs(a[1]))

    def _ref_offset(self, s: float) -> float:
        """Lateral reference (m, + left): tr_off0 outward at the start of each ramp window, fading out."""
        off0 = self.params.get("tr_off0", 0.0)
        if off0 <= 0.0:
            return 0.0
        trk = self.track
        for _name, s0, s1, _after in getattr(trk, "ramp_windows", ()):
            if s0 <= s < s1:
                k = trk.interp(trk.curvature, s)
                return -math.copysign(off0 * (1.0 - (s - s0) / (s1 - s0)), k) if abs(k) > 1e-3 else 0.0
        return 0.0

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
            k = min(1.0, dt / self.ALPHA_TAU_S)
            self.alpha_f += (a_f - self.alpha_f) * k
            a = o.slip_angle_deg
            self.alpha_r += (0.5 * (abs(a[2]) + abs(a[3])) - self.alpha_r) * min(1.0, dt / 0.05)

        # ---- steering
        e_y = pr.d - self._ref_offset(pr.s)
        e_psi = wrap_pi(o.yaw - pr.heading)
        s_k = pr.s + v * p["tr_preview"]
        kappa = trk.interp(trk.curvature, s_k)
        sgn = math.copysign(1.0, kappa) if abs(kappa) > 1e-3 else 0.0
        if self.ilc is not None:
            kappa += float(np.interp(s_k, self.ilc["s"], self.ilc["dk"], left=0.0, right=0.0))
        if not self.stop_mode:
            self.trace.append((pr.s, e_y, v, self.alpha_f))
        if sgn != self.last_kappa_sign:        # new corner direction (or a straight): restart the integral
            self.ie = 0.0
            self.last_kappa_sign = sgn
            self.t_turn = o.t
        if v > 3.0 and not self.stop_mode and o.t - self.t_turn > self.IE_HOLD_S:
            e_i = max(-self.IE_BAND, min(self.IE_BAND, e_y))
            self.ie = min(max(self.ie + e_i * dt, -self.IE_MAX), self.IE_MAX)
        lam = p["tr_lambda"]
        kappa_des = kappa - e_y / (lam * lam) - 2.0 * p["tr_zeta"] * e_psi / lam - p["tr_ki"] * self.ie
        r_err = v * kappa_des - o.yaw_rate
        fb = p["tr_kr"] * r_err
        if self.alpha_f > p["alpha_cap"] and fb * kappa_des > 0.0:
            fb = 0.0                           # past the front peak: do not ask for more steer
        delta = math.atan(veh.wheelbase_m * kappa_des) + p["k_us"] * v * v * kappa_des + fb
        steer = max(-1.0, min(1.0, delta / veh.max_wheel_steer_rad))
        rate = p.get("tr_steer_rate", 0.0)
        if rate > 0.0 and self.steer_prev is not None and dt > 0.0:
            steer = self.steer_prev + max(-rate * dt, min(rate * dt, steer - self.steer_prev))
        self.steer_prev = steer

        # ---- speed: profile + PI (base class), with the front-slip cut on the target
        v_t, u_max = self.stop_speed(pr.s, v, wrap_pi(o.yaw - pr.heading), o.pos_sd) if self.stop_mode else (
            trk.interp(self.profile, pr.s + v * p["t_preview"]), 1.0)
        if not self.stop_mode and self.ilc is not None and "dv" in self.ilc:
            v_t = max(0.0, v_t + float(np.interp(pr.s + v * p["t_preview"], self.ilc["s"], self.ilc["dv"],
                                                 left=0.0, right=0.0)))
        if not self.stop_mode and self.alpha_f > p["alpha_cap"]:
            v_t = max(v_t - p["k_alpha"] * (self.alpha_f - p["alpha_cap"]), 0.6 * v_t)
        st.v_target = v_t
        err = v_t - v
        if 0.0 < dt < 0.2:
            st.integ = min(max(st.integ + err * dt, -4.0), 0.0 if self.stop_mode else 4.0)
        u = min(p["kp_speed"] * err + self.KI_SPEED * st.integ, u_max)
        thr_t, brk_t = (min(u, 1.0), 0.0) if u >= 0.0 else (0.0, min(-u, 1.0))
        if not self.stop_mode:
            ay = abs(v * o.yaw_rate)
            room = math.sqrt(max(0.0, 1.0 - min(1.0, ay / max(p["a_lat"], 1.0)) ** 2))
            cap = max(self.PEDAL_FLOOR, room)
            thr_t, brk_t = min(thr_t, cap), min(brk_t, cap)
            if self.alpha_r > p["rear_cap"]:
                thr_t = 0.0
        step = self.PEDAL_RATE * dt if dt > 0.0 else 1.0
        self.thr += max(-step, min(step, thr_t - self.thr))
        self.brk += max(-step, min(step, brk_t - self.brk))
        if self.stop_mode and brk_t > self.brk:
            self.brk = brk_t                   # stopping: no slew on the brake
        throttle, brake = self.thr, self.brk
        gear = 1 if (o.gear <= 0 and v_t > 0.2) else -2
        self.log = {"alpha_f": self.alpha_f, "alpha_r": self.alpha_r, "kappa_des": kappa_des, "ie": self.ie,
                    "v_t": v_t}
        return Command(steer=steer, throttle=throttle, brake=brake, gear=gear)
