"""Maneuver catalog of the system-identification campaign (campaign.py, docs/13_sysid_campaign.md).

Builds on maneuvers.py (Area, Control, the circle / pedal / steer primitives) and adds what a complete identification
needs: path geometry (PathRef: lanes, lane changes), large and constant-speed circles, steering chirps / PRBS /
sine-with-dwell, ISO 3888-like double lane changes, trail braking, power-on exits, staged launches (deterministic
auto-clutch start, docs/03 section 5), throttle steps, coast-down bands and a curved coast-down.

Everything is car-agnostic: build_catalog(probe, area, vehicle) scales speeds, radii and amplitudes from three probe
results (probe_scale(): top speed reachable in the area, limit lateral acceleration on a 20 m circle, braking limit)
and from the area. Every entry is tagged with what it excites (EXCITES: dynfit parameter groups and effects).

Actuator-aware options (build_catalog(act=...), campaign.py --act-probe / --act-profile; off by default, the
default catalog and its run ids are unchanged): an actuator probe (ACT_KINDS: rate-limited steering ramps
"act_ramp" and small fast chirps "act_chirp" at standstill, at speed and under lateral load, commanded vs measured
wheel angle in the bag -> actuator.py ident) first in the plan, and rate-limited shaping of the step / PRBS steering
inputs (param slew: at most that many normalized units per second) from the identified steering rate.
docs/14_actuators.md.

Kinds keep maneuvers.py's names where the meaning is the same ("circle", "circle_pedal", "step_steer",
"ramp_steer", "launch", "throttle_off", "brake", "coast"), so bagdata.py --runs labels, dynfit's episode kinds
("launch" stays a launch) and gapeval's circle-limit table read campaign sessions unchanged. Kind names stay
<= 16 characters (bagdata's label dtype).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import maneuvers as mv  # noqa: E402
from driver import Command, Obs, VehicleInfo  # noqa: E402
from track import wrap_pi  # noqa: E402

G = 9.81


# ============================================================================ geometry
class PathRef:
    """Polyline reference path (points every ~0.5 m) with the same errors() interface as maneuvers.LineRef /
    CircleRef: (lateral error + left, heading error, path curvature). The projection searches a window around the
    last match, so a path that comes back near itself is followed in order."""

    def __init__(self, pts, closed: bool = False):
        p = np.asarray(pts, dtype=float)
        if closed and np.hypot(*(p[0] - p[-1])) > 1e-6:
            p = np.vstack([p, p[:1]])
        self.p = p
        self.closed = closed
        d = np.diff(p, axis=0)
        self.seg_len = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
        self.u = d / self.seg_len[:, None]
        self.s = np.r_[0.0, np.cumsum(self.seg_len)]
        self.length = float(self.s[-1])
        h = np.arctan2(d[:, 1], d[:, 0])
        self.heading = h
        # curvature per segment: d(heading)/ds over the segment midpoints
        if len(h) >= 2:
            s_mid = self.s[:-1] + 0.5 * self.seg_len
            self.kappa = np.gradient(np.unwrap(h), s_mid)
        else:
            self.kappa = np.zeros(len(h))
        self.i = None

    @staticmethod
    def line(x0: float, y0: float, heading: float, length: float, ds: float = 0.5) -> "PathRef":
        n = max(2, int(math.ceil(length / ds)) + 1)
        s = np.linspace(0.0, length, n)
        return PathRef(np.c_[x0 + s * math.cos(heading), y0 + s * math.sin(heading)])

    def project(self, x: float, y: float) -> tuple[int, float, float]:
        """(segment index, along-segment fraction, distance along the path)."""
        n = len(self.seg_len)
        if self.i is None:
            lo, hi = 0, n
        else:
            lo, hi = max(0, self.i - 20), min(n, self.i + 400)
        idx = np.arange(lo, hi)
        v = np.c_[x - self.p[idx, 0], y - self.p[idx, 1]]
        t = np.clip((v * self.u[idx]).sum(1) / self.seg_len[idx], 0.0, 1.0)
        q = self.p[idx] + self.u[idx] * (t * self.seg_len[idx])[:, None]
        dist = np.hypot(x - q[:, 0], y - q[:, 1])
        k = int(np.argmin(dist))
        self.i = int(idx[k])
        if self.closed and self.i >= n - 2 and t[k] >= 1.0:
            self.i = 0
        return self.i, float(t[k]), float(self.s[self.i] + t[k] * self.seg_len[self.i])

    def errors(self, o: Obs) -> tuple[float, float, float]:
        i, t, _ = self.project(o.x, o.y)
        ux, uy = self.u[i]
        vx, vy = o.x - self.p[i, 0], o.y - self.p[i, 1]
        e_y = ux * vy - uy * vx
        return e_y, wrap_pi(o.yaw - self.heading[i]), float(self.kappa[i])

    def s_of(self, o: Obs) -> float:
        return self.project(o.x, o.y)[2]

    def remaining(self, o: Obs) -> float:
        return math.inf if self.closed else self.length - self.s_of(o)

    def start_pose(self) -> tuple[float, float, float]:
        return float(self.p[0, 0]), float(self.p[0, 1]), float(self.heading[0])

    def points(self) -> np.ndarray:
        return self.p


def dlc_offset(s: float, h: float = 3.5, s1: float = 15.0, l1: float = 30.0, l2: float = 25.0,
               l3: float = 25.0) -> float:
    """ISO 3888-1-like double lane change: lateral offset at distance s from the entry (entry lane s1, cosine
    transition over l1, offset lane l2, cosine transition back over l3, exit lane)."""
    if s <= s1:
        return 0.0
    if s <= s1 + l1:
        return 0.5 * h * (1.0 - math.cos(math.pi * (s - s1) / l1))
    if s <= s1 + l1 + l2:
        return h
    if s <= s1 + l1 + l2 + l3:
        return 0.5 * h * (1.0 + math.cos(math.pi * (s - s1 - l1 - l2) / l3))
    return 0.0


DLC_PEAK_KAPPA = (math.pi / 25.0) ** 2 * 3.5 / 2.0   # the shorter (25 m) transition of a 3.5 m offset


@dataclass
class Lanes:
    """Straight lanes of an area: `long` (the diagonal farthest from the keep-out segments, for the high-speed
    longitudinal runs) and `axis` (along the longer side through the centre, the most lateral room on both sides,
    for runs that turn). Each is (x0, y0, heading, length)."""
    long: tuple
    axis: tuple

    @staticmethod
    def of(area: mv.Area, margin: float = 12.0, keepout: list | None = None) -> "Lanes":
        x0, x1, y0, y1 = area.x_min + margin, area.x_max - margin, area.y_min + margin, area.y_max - margin
        cands = [((x0, y0), (x1, y1)), ((x1, y1), (x0, y0)), ((x0, y1), (x1, y0)), ((x1, y0), (x0, y1))]

        def clearance(a, b) -> float:
            if not keepout:
                return math.inf
            pts = np.linspace(a, b, 50)
            return min(seg_distance(p, k) for k in keepout for p in pts)

        def start_dist(ab) -> float:
            if not keepout:
                return 0.0
            return min(seg_distance(ab[0], k) for k in keepout)

        # the diagonal farther from the keep-out segments; on it, start at the end nearer to them, so that the fast
        # end of the lane (and the braking) is the far one
        best = max(cands, key=lambda ab: (round(clearance(*ab), 1), -start_dist(ab)))
        (ax, ay), (bx, by) = best
        long = (ax, ay, math.atan2(by - ay, bx - ax), math.hypot(bx - ax, by - ay))
        cx, cy = area.centre
        if (area.x_max - area.x_min) >= (area.y_max - area.y_min):
            axis = (x0, cy, 0.0, x1 - x0)
        else:
            axis = (cx, y0, 0.5 * math.pi, y1 - y0)
        return Lanes(long, axis)


def seg_distance(p, seg) -> float:
    """Distance from point p to the segment seg = ((x1, y1), (x2, y2))."""
    a, b, p = np.asarray(seg[0], float), np.asarray(seg[1], float), np.asarray(p, float)
    d = b - a
    t = 0.0 if float(d @ d) < 1e-12 else float(np.clip((p - a) @ d / (d @ d), 0.0, 1.0))
    return float(np.hypot(*(p - (a + t * d))))


# ============================================================================ maneuvers
class CampaignManeuver(mv.Maneuver):
    """Base of the campaign maneuvers. Optional hooks the campaign runner uses:
    - follows_path: the maneuver tracks self.ref all the way (the runner checks the path deviation instead of the
      straight-line room ahead, and stops by braking along the path);
    - remaining_m(o): path length left (finite lanes), so the runner stops in time."""
    follows_path = False
    path_dev_m = 0.0          # > 0: lateral path deviation (m) the runner tolerates for this maneuver

    def name(self) -> str:
        parts = []
        for k, v in sorted(self.params.items()):
            if isinstance(v, (list, tuple)):
                v = "-".join(f"{x:g}" for x in v)
            parts.append(f"_{k}{v:g}" if isinstance(v, (int, float)) else f"_{k}{v}")
        return self.kind + "".join(parts)

    def remaining_m(self, o: Obs) -> float:
        ref = getattr(self, "ref", None)
        return ref.remaining(o) if isinstance(ref, PathRef) else math.inf

    def lanes(self) -> Lanes:
        """The runner may set self.lanes_obj (area lanes with its keep-out segments); default: the area's lanes."""
        lanes = getattr(self, "lanes_obj", None)
        if lanes is None:
            lanes = self.lanes_obj = Lanes.of(self.area)
        return lanes

    def lane_ref(self, which: str) -> PathRef:
        x0, y0, h, ln = getattr(self.lanes(), which)
        return PathRef.line(x0, y0, h, ln)

    def steady(self, o: Obs, v: float, min_s: float = 1.0) -> bool:
        if abs(o.vx - v) < max(0.25, 0.03 * v):
            self.steady_since = getattr(self, "steady_since", None) or o.t
        else:
            self.steady_since = None
        return self.steady_since is not None and o.t - self.steady_since >= min_s


def lane_of(params: dict, default: str) -> str:
    return str(params.get("lane", default))


class LaneManeuver(CampaignManeuver):
    """Straight-lane maneuvers: start at the lane's start, follow the lane line; approach() holds speed v."""
    APPROACH_MAX_S = 25.0
    default_lane = "long"

    def start_pose(self):
        self.ref = self.lane_ref(lane_of(self.params, self.default_lane))
        return self.ref.start_pose()

    def approach(self, o: Obs, v: float, min_s: float = 1.0) -> tuple[Command, bool]:
        t = self.in_phase(o)
        thr, brk = self.ctl.speed(o, v)
        ok = self.steady(o, v, min_s) or t > self.APPROACH_MAX_S
        return Command(steer=self.ctl.steer(o, self.ref), throttle=thr, brake=brk, gear=self.gear(o)), ok


class CircleX(mv.Circle, CampaignManeuver):
    """maneuvers.Circle (kind "circle": same params, same centre = area centre, so gapeval / dynfit replay it with
    maneuvers.make) plus the cause of the end of the ramp in marks: wide / slip (grip limit), power (the speed
    stopped following the ramp at full throttle), stall (the speed stopped following otherwise), v_end. Past the
    limit at high speed the car runs several metres wide before the back-off takes hold (path_dev_m)."""
    follows_path = True
    path_dev_m = 10.0

    def act(self, o):
        cmd, done = mv.Circle.act(self, o)
        if self.phase == "ramp":
            self._last = (self.ref.wide(o), abs(mv.body_slip_deg(o)), self.v_t - o.vx, self.ctl.thr)
        if self.phase == "hold" and "limit_cause" not in self.mark:
            w, b, lag, thr = getattr(self, "_last", (0.0, 0.0, 0.0, 0.0))
            p = self.params
            self.mark["limit_cause"] = ("wide" if w > p.get("wide_m", 1.0) else "slip" if b > p.get("beta_lim_deg", 12.0)
                                        else "power" if thr > 0.97 else "stall")
        if done and "limit_cause" not in self.mark:
            self.mark["limit_cause"] = "v_end"
        return cmd, done


class CircleStairs(CampaignManeuver):
    """Constant-speed holds on a circle (steady-state points at several speeds). params: r, dir, levels (speeds,
    m/s, increasing), hold_s, max_level_s. marks['levels'] = [[v_target, t_start, t_end, steady], ...]."""
    follows_path = True

    def start_pose(self):
        cx, cy = self.area.centre
        self.ref = mv.CircleRef(cx, cy, float(self.params["r"]), int(self.params["dir"]))
        self.k = 0
        self.levels = []
        return self.ref.start_pose()

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        lv = list(p["levels"])
        if self.phase == "approach":
            self.enter("level0", o)
            self.k, self.t_level, self.t_steady = 0, o.t, None
        v = lv[self.k]
        if abs(o.vx - v) < max(0.3, 0.03 * v):
            self.t_steady = self.t_steady or o.t
        else:
            self.t_steady = None if (self.t_steady and o.t - self.t_steady < 0.5) else self.t_steady
        held = self.t_steady is not None and o.t - self.t_steady >= p.get("hold_s", 4.0)
        timeout = o.t - self.t_level >= p.get("max_level_s", 20.0)
        if held or timeout:
            self.levels.append([v, round(self.t_steady if self.t_steady else self.t_level, 3), round(o.t, 3), held])
            self.mark["levels"] = self.levels
            self.k += 1
            if self.k >= len(lv):
                return Command(), True
            self.enter(f"level{self.k}", o)
            self.t_level, self.t_steady = o.t, None
            v = lv[self.k]
        thr, brk = self.ctl.speed(o, v)
        return Command(steer=self.ctl.steer(o, self.ref), throttle=thr, brake=brk, gear=self.gear(o)), False


class SteerSlow(CampaignManeuver):
    """Very slow driving with a staircase of fixed steering commands (steering map, Ackermann, kinematic
    geometry; low-speed rolling resistance). params: dir, v, levels (|steer| 0..1), hold_s."""

    def start_pose(self):
        cx, cy = self.area.centre
        x0, y0, h, _ = self.lanes().axis
        return cx, cy, h

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            self.enter("steer0", o)
            self.k = 0
        t = self.in_phase(o)
        if t >= p.get("hold_s", 3.0):
            self.k += 1
            if self.k >= len(p["levels"]):
                return Command(), True
            self.enter(f"steer{self.k}", o)
        u = int(p["dir"]) * float(p["levels"][self.k])
        thr, brk = self.ctl.speed(o, float(p["v"]))
        return Command(steer=u, throttle=thr, brake=brk, gear=self.gear(o)), False


def prbs_bits(n_bits: int = 7, seed: int = 1) -> list[int]:
    """Maximum-length sequence of a Fibonacci LFSR (taps for 5..10 bits), values 0/1, length 2^n - 1."""
    taps = {5: (5, 3), 6: (6, 5), 7: (7, 6), 8: (8, 6, 5, 4), 9: (9, 5), 10: (10, 7)}[n_bits]
    state = (seed % ((1 << n_bits) - 1)) + 1
    out = []
    for _ in range((1 << n_bits) - 1):
        out.append(state & 1)
        fb = 0
        for t in taps:
            fb ^= (state >> (n_bits - t)) & 1
        state = (state >> 1) | (fb << (n_bits - 1))
    return out


class SteerExcite(CampaignManeuver):
    """Steering excitation on a path at constant speed: approach on the path (a large circle or the axis lane),
    then steer = weak path feedback (lam_weak) + signal(t) for dur_s, speed held by the PI. Subclasses define the
    signal. params: v, amp (normalized steer), dur_s, path ('circle' | 'lane'), r, dir (circle), lam_weak, fade_s.
    The weak feedback lets the low frequencies move the car several metres off the path (path_dev_m)."""
    follows_path = True
    path_dev_m = 15.0

    def start_pose(self):
        p = self.params
        if p.get("path", "circle") == "circle":
            cx, cy = self.area.centre
            self.ref = mv.CircleRef(cx, cy, float(p["r"]), int(p.get("dir", 1)))
            return self.ref.start_pose()
        self.ref = self.lane_ref("axis")
        return self.ref.start_pose()

    def signal(self, t: float) -> float:
        raise NotImplementedError

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        v = float(p["v"])
        if self.phase == "approach":
            thr, brk = self.ctl.speed(o, v)
            steer = self.ctl.steer(o, self.ref)
            if self.in_phase(o) < p.get("settle_s", 3.0) or not self.steady(o, v, 1.5):
                if self.in_phase(o) < 30.0:
                    return Command(steer=steer, throttle=thr, brake=brk, gear=self.gear(o)), False
            self.weak = mv.Control(self.ctl.veh, mv.Gains(lam=float(p.get("lam_weak", 30.0)), zeta=0.7))
            self.weak.integ, self.weak.thr, self.weak.brk = self.ctl.integ, self.ctl.thr, self.ctl.brk
            self.enter("excite", o)
        t = self.in_phase(o)
        dur = float(p.get("dur_s", 20.0))
        if t >= dur:
            return Command(), True
        fade = float(p.get("fade_s", 0.5))
        w = min(1.0, t / fade, (dur - t) / fade) if fade > 0 else 1.0
        sig = float(p["amp"]) * w * self.signal(t)
        base = self.weak.steer(o, self.ref)
        thr, brk = self.ctl.speed(o, v)
        return Command(steer=max(-1.0, min(1.0, base + sig)), throttle=thr, brake=brk, gear=self.gear(o)), False


class SteerChirp(SteerExcite):
    """Logarithmic sine sweep f0 -> f1 over dur_s (params f0, f1)."""

    def signal(self, t):
        p = self.params
        f0, f1, dur = float(p.get("f0", 0.3)), float(p.get("f1", 4.0)), float(p.get("dur_s", 20.0))
        k = math.log(f1 / f0) / dur
        return math.sin(2.0 * math.pi * f0 * (math.exp(k * t) - 1.0) / k)


def slew_cmd(m: mv.Maneuver, cmd: Command, o: Obs) -> Command:
    """Rate-limited shaping (actuator-aware catalogs): with params['slew'] (normalized steer per second) the
    steering command moves at most slew * dt per frame from the previous command; without it the command is
    returned unchanged (the default catalog)."""
    r = m.params.get("slew")
    if not r:
        return cmd
    last, t_last = getattr(m, "_slew_last", None), getattr(m, "_slew_t", None)
    if last is not None and t_last is not None and o.t > t_last:
        step = float(r) * (o.t - t_last)
        cmd = Command(steer=last + max(-step, min(step, cmd.steer - last)), throttle=cmd.throttle, brake=cmd.brake,
                      gear=cmd.gear)
    m._slew_last, m._slew_t = cmd.steer, o.t
    return cmd


class SteerPrbs(SteerExcite):
    """Pseudo-random binary steering (maximum-length sequence, bit time tb_s, params bits, seed; optional slew:
    rate-limited transitions)."""

    def act(self, o):
        cmd, done = super().act(o)
        return slew_cmd(self, cmd, o), done

    def signal(self, t):
        p = self.params
        if not hasattr(self, "_bits"):
            self._bits = prbs_bits(int(p.get("bits", 7)), int(p.get("seed", 1)))
        i = int(t / float(p.get("tb_s", 0.15))) % len(self._bits)
        return 1.0 if self._bits[i] else -1.0


class SineDwell(LaneManeuver):
    """Sine with dwell (FMVSS 126 / UN R13-H like): straight at v, throttle released, steering
    dir * amp * sin(2 pi f t) to the second peak, held there dwell_s, back to 0, then post_s with zero steering.
    params: v, amp, dir (+1: first to the left), f, dwell_s, post_s."""
    default_lane = "axis"

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            cmd, ok = self.approach(o, float(p["v"]))
            if not ok:
                return cmd, False
            self.steer0 = cmd.steer
            self.enter("sine", o)
        t = self.in_phase(o)
        f, dwell, post = float(p.get("f", 0.7)), float(p.get("dwell_s", 0.5)), float(p.get("post_s", 1.75))
        t_pk2 = 0.75 / f
        if t < t_pk2:
            u = math.sin(2.0 * math.pi * f * t)
        elif t < t_pk2 + dwell:
            u = -1.0
        elif t < 1.0 / f + dwell:
            u = math.sin(2.0 * math.pi * f * (t - dwell))
        elif t < 1.0 / f + dwell + post:
            u = 0.0
        else:
            return Command(), True
        steer = self.steer0 + int(p.get("dir", 1)) * float(p["amp"]) * u
        return Command(steer=max(-1.0, min(1.0, steer)), throttle=0.0, brake=0.0, gear=self.gear(o)), False


class LaneChange(CampaignManeuver):
    """ISO 3888-1-like double lane change, path-following at constant speed (closed loop, like a driver).
    params: v, dir (+1: first to the left), h (offset m), run_m (straight before the entry; 0 = auto)."""
    follows_path = True

    def start_pose(self):
        p = self.params
        x0, y0, hd, ln = self.lanes().axis
        v = float(p["v"])
        run = float(p.get("run_m", 0.0)) or min(max(40.0, v * v / 8.0 + 2.5 * v), ln - 160.0)
        self.s_entry = run
        h = int(p.get("dir", 1)) * float(p.get("h", 3.5))
        s = np.arange(0.0, ln, 0.5)
        off = np.array([dlc_offset(si - run, h) if si > run else 0.0 for si in s])
        c, sn = math.cos(hd), math.sin(hd)
        pts = np.c_[x0 + s * c - off * sn, y0 + s * sn + off * c]
        self.ref = PathRef(pts)
        self.s_exit = run + 15.0 + 30.0 + 25.0 + 25.0 + 15.0
        return x0, y0, hd

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        s = self.ref.s_of(o)
        if self.phase == "approach" and s >= self.s_entry:
            self.enter("dlc", o)
        if self.phase == "dlc" and s >= self.s_exit:
            return Command(), True
        if self.in_phase(o) > 60.0:
            return Command(), True
        thr, brk = self.ctl.speed(o, float(p["v"]))
        return Command(steer=self.ctl.steer(o, self.ref), throttle=thr, brake=brk, gear=self.gear(o)), False


class AxisStepSteer(mv.StepSteer, CampaignManeuver):
    """maneuvers.StepSteer from the start of the axis lane (the most lateral room); optional slew (rate-limited
    step)."""

    def act(self, o):
        cmd, done = super().act(o)
        return slew_cmd(self, cmd, o), done

    def straight_start(self):
        x0, y0, h, _ = self.lanes().axis
        return x0, y0, h


class AxisRampSteer(mv.RampSteer, CampaignManeuver):
    def straight_start(self):
        x0, y0, h, _ = self.lanes().axis
        return x0, y0, h


class CirclePedalX(mv.CirclePedal, CampaignManeuver):
    """maneuvers.CirclePedal (kind "circle_pedal"); the step is applied only after a full settle on the circle."""
    follows_path = False      # the pedal step leaves the circle; straight-line room check


class TrailBrake(LaneManeuver):
    """Corner entry under braking: straight at v, then a fixed brake level and a steering ramp to steer0 + dir * amp
    over ramp_s, held until v_end or dur_s. params: v, brake, amp, dir, ramp_s, v_end, dur_s."""
    default_lane = "axis"

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            cmd, ok = self.approach(o, float(p["v"]))
            if not ok:
                return cmd, False
            self.steer0 = cmd.steer
            self.enter("trail", o)
        t = self.in_phase(o)
        if t >= p.get("dur_s", 6.0) or o.vx <= p.get("v_end", 3.0):
            return Command(), True
        steer = self.steer0 + int(p["dir"]) * float(p["amp"]) * min(1.0, t / max(p.get("ramp_s", 0.8), 1e-3))
        return Command(steer=steer, throttle=0.0, brake=float(p["brake"]), gear=self.gear(o)), False


class ExitThrottle(CampaignManeuver):
    """Power-on corner exit: steady on a circle (centre near one end of the axis lane) at v, then at the point where
    the heading points along the lane: throttle step to `thr` while the steering unwinds linearly to zero over
    unwind_s; then straight until v_end or dur_s. params: r, dir, v, thr, unwind_s, v_end, dur_s."""

    def start_pose(self):
        p = self.params
        x0, y0, hd, _ = self.lanes().axis
        r, d = float(p["r"]), int(p["dir"])
        c, s = math.cos(hd), math.sin(hd)
        # exit point: (x0, y0) moved r + 5 m along the lane; the centre is beside it so that the circle's tangent
        # there points along the lane (left turn: centre on the left of the lane direction)
        ex, ey = x0 + (r + 5.0) * c, y0 + (r + 5.0) * s
        self.exit_heading = hd
        self.ref = mv.CircleRef(ex - d * r * s, ey + d * r * c, r, d)
        # start a quarter circle before the exit point, on the circle
        a_exit = math.atan2(ey - self.ref.cy, ex - self.ref.cx)
        a0 = a_exit - d * 0.5 * math.pi
        sx, sy = self.ref.cx + r * math.cos(a0), self.ref.cy + r * math.sin(a0)
        return sx, sy, a0 + d * 0.5 * math.pi

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        v = float(p["v"])
        if self.phase == "approach":
            thr, brk = self.ctl.speed(o, v)
            steer = self.ctl.steer(o, self.ref)
            settled = self.in_phase(o) > p.get("settle_s", 6.0) and abs(o.vx - v) < max(0.4, 0.04 * v)
            aligned = abs(wrap_pi(o.yaw - self.exit_heading)) < math.radians(8.0)
            if not (settled and aligned) and self.in_phase(o) < 60.0:
                return Command(steer=steer, throttle=thr, brake=brk, gear=self.gear(o)), False
            self.steer0 = steer
            self.enter("exit", o)
        t = self.in_phase(o)
        if t >= p.get("dur_s", 5.0) or o.vx >= p.get("v_end", 99.0) or abs(mv.body_slip_deg(o)) > 30.0:
            return Command(), True
        steer = self.steer0 * max(0.0, 1.0 - t / max(p.get("unwind_s", 1.5), 1e-3))
        return Command(steer=steer, throttle=float(p["thr"]), brake=0.0, gear=self.gear(o)), False


class LaunchStaged(LaneManeuver):
    """Standing start with the launch staging of docs/03 section 5 (kind "launch"): brake held in gear 1 for hold_s,
    the last pre_s of it with pre_thr against the brake (the game's auto clutch then starts from a known state),
    then a fixed throttle (no traction control) along the lane to v_end, until the speed plateaus (plateau_s with
    less than 0.15 m/s^2: the car's top speed) or the runner stops it at the end of the room (truncated: the probe
    of the top speed reachable in the area). params: thr, v_end, hold_s, pre_s, pre_thr, plateau_s."""

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            self.enter("stage", o)
        if self.phase == "stage":
            t = self.in_phase(o)
            hold, pre = float(p.get("hold_s", 1.5)), float(p.get("pre_s", 0.5))
            if t < hold - 1e-6:
                thr = float(p.get("pre_thr", 0.6)) if t >= hold - pre - 1e-6 else 0.0
                return Command(steer=self.ctl.steer(o, self.ref), throttle=thr, brake=1.0, gear=1 if o.gear <= 0 else -2), False
            self.enter("launch", o)
            self.v_hist = []
            self.mark["v_samples"] = []
            self._next_sample = o.t
        self.v_hist.append((o.t, o.vx))
        if o.t >= self._next_sample:
            self._next_sample = o.t + 0.5
            self.mark["v_samples"].append([round(o.t - self.mark["launch"], 2), round(o.vx, 2)])
        while len(self.v_hist) > 2 and self.v_hist[0][0] < o.t - p.get("plateau_s", 2.0):
            self.v_hist.pop(0)
        t = self.in_phase(o)
        if o.vx >= p.get("v_end", 99.0):
            return Command(), True
        if t > p.get("plateau_s", 2.0) + 1.0 and len(self.v_hist) > 2:
            (ta, va), (tb, vb) = self.v_hist[0], self.v_hist[-1]
            if tb - ta > 0.5 * p.get("plateau_s", 2.0) and (vb - va) / (tb - ta) < 0.15:
                self.mark["plateau"] = round(o.vx, 3)
                return Command(), True
        return Command(steer=self.ctl.steer(o, self.ref), throttle=float(p["thr"]), brake=0.0, gear=self.gear(o)), False


class ThrottleStep(LaneManeuver):
    """Cruise at v on the lane, then a fixed throttle level for dur_s or until v_cap. params: v, thr, dur_s, v_cap."""

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            cmd, ok = self.approach(o, float(p["v"]))
            if not ok:
                return cmd, False
            self.enter("step", o)
        t = self.in_phase(o)
        if t >= p.get("dur_s", 4.0) or o.vx >= p.get("v_cap", 99.0):
            return Command(), True
        return Command(steer=self.ctl.steer(o, self.ref), throttle=float(p["thr"]), brake=0.0, gear=self.gear(o)), False


class LanePedal(LaneManeuver):
    """brake / throttle_off / coast on the long lane: approach at v, then fixed pedals (brake level, else pedals
    off) until v_end or off_s. params: v, brake, off_s, v_end. Same params as maneuvers.PedalStep."""

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            cmd, ok = self.approach(o, float(p["v"]))
            if not ok:
                return cmd, False
            self.mark["v_step"] = round(o.vx, 3)
            self.enter("step", o)
        t = self.in_phase(o)
        if t >= p.get("off_s", 60.0) or o.vx <= p.get("v_end", 0.3):
            v0, t0 = self.mark.get("v_step", o.vx), self.mark.get("step", o.t)
            if o.t - t0 > 0.3:
                self.mark["decel_mean"] = round((v0 - o.vx) / (o.t - t0), 3)
            return Command(), True
        return Command(steer=self.ctl.steer(o, self.ref), throttle=0.0, brake=float(p.get("brake", 0.0)),
                       gear=self.gear(o)), False


class CoastCircle(CampaignManeuver):
    """Curved coast-down: up to v on a large circle, then pedals off (steering keeps following the circle) down to
    v_end. The game's wheel forces make the cornering drag explicit (dynfit's drag fit uses them); on a real car use
    the straight bands (kind "coast"). params: r, dir, v, v_end, off_s."""
    follows_path = True

    def start_pose(self):
        cx, cy = self.area.centre
        self.ref = mv.CircleRef(cx, cy, float(self.params["r"]), int(self.params["dir"]))
        return self.ref.start_pose()

    def act(self, o):
        self.ctl.tick(o)
        p = self.params
        if self.phase == "approach":
            thr, brk = self.ctl.speed(o, float(p["v"]))
            steer = self.ctl.steer(o, self.ref)
            if not self.steady(o, float(p["v"]), 2.0) and self.in_phase(o) < 60.0:
                return Command(steer=steer, throttle=thr, brake=brk, gear=self.gear(o)), False
            self.mark["v_step"] = round(o.vx, 3)
            self.enter("coast", o)
        if self.in_phase(o) >= p.get("off_s", 120.0) or o.vx <= p.get("v_end", 3.0):
            return Command(), True
        return Command(steer=self.ctl.steer(o, self.ref), throttle=0.0, brake=0.0, gear=self.gear(o)), False


class ActSteer(SteerExcite):
    """Actuator probe (actuator-aware catalogs only): a steering signal for dur_s, commanded vs measured wheel
    angle logged in the bag (actuator.py ident). v <= 0.5: standstill at the area centre, brake held (the highest
    steering load: dry-park torque); else SteerExcite on a circle (weak path feedback + the signal; on a tight
    circle at speed the rate limit is probed under lateral load). params as SteerExcite + the signal's."""

    def start_pose(self):
        if float(self.params.get("v", 0.0)) <= 0.5:
            cx, cy = self.area.centre
            _, _, h, _ = self.lanes().axis
            self.ref = None
            return cx, cy, h
        return super().start_pose()

    def act(self, o):
        p = self.params
        if float(p.get("v", 0.0)) > 0.5:
            return super().act(o)
        self.ctl.tick(o)
        if self.phase == "approach":
            if self.in_phase(o) < p.get("settle_s", 1.0) or abs(o.vx) > 0.2:
                return Command(steer=0.0, throttle=0.0, brake=1.0, gear=self.gear(o)), False
            self.enter("excite", o)
        t = self.in_phase(o)
        if t >= float(p.get("dur_s", 10.0)):
            return Command(steer=0.0, throttle=0.0, brake=1.0), True
        u = float(p["amp"]) * self.signal(t)
        return Command(steer=max(-1.0, min(1.0, u)), throttle=0.0, brake=1.0, gear=self.gear(o)), False


class ActRamp(ActSteer):
    """Triangle wave of amplitude amp at a commanded rate `rate` (normalized steer / s): above the actuator's
    rate limit the measured angle lags with its own (load-dependent) slope."""

    def signal(self, t):
        x = (t * float(self.params["rate"]) / float(self.params["amp"])) % 4.0
        return x if x < 1.0 else (2.0 - x if x < 3.0 else x - 4.0)


class ActChirp(ActSteer):
    """Small logarithmic sine sweep f0 -> f1 (up to several Hz): actuator bandwidth / phase lag."""

    def signal(self, t):
        return SteerChirp.signal(self, t)


KINDS = {
    "circle": CircleX, "circle_stairs": CircleStairs, "steer_slow": SteerSlow, "steer_chirp": SteerChirp,
    "steer_prbs": SteerPrbs, "sine_dwell": SineDwell, "lane_change": LaneChange, "step_steer": AxisStepSteer,
    "ramp_steer": AxisRampSteer, "circle_pedal": CirclePedalX, "trail_brake": TrailBrake,
    "exit_throttle": ExitThrottle, "launch": LaunchStaged, "thr_step": ThrottleStep, "brake": LanePedal,
    "throttle_off": LanePedal, "coast": LanePedal, "coast_circle": CoastCircle,
}

# what each kind excites: dynfit parameter groups (dynenv.py names) and the effects behind them
EXCITES = {
    "circle": ("tyre_*.mu_y, tyre_*.mu_y_v2 (lateral limit vs speed), loads.k_ay / k_v2 (load transfer, downforce), "
               "steering.poly_fl at speed (understeer gradient), aero.drag (throttle to hold speed)"),
    "circle_stairs": ("steady-state understeer at constant speeds, loads.k_v2 (downforce), aero.drag + cornering drag, "
                      "tyre_*.alpha_pk / c_y (lateral curve below the limit)"),
    "steer_slow": "steering.poly_fl (steering map, Ackermann inner/outer), wheelbase/kinematics, aero.rolling_n",
    "steer_chirp": ("chassis.iz, chassis.lf, cornering stiffness (tyre_*.alpha_pk, c_y), steering.compliance_tau_s, "
                    "tyre_*.relax_m, input delay (frequency response 0.2-4 Hz)"),
    "steer_prbs": "same as steer_chirp, broadband (cross-check, other amplitude distribution)",
    "sine_dwell": "large-slip yaw transient: rear saturation, yaw damping, relax_m at large slip, chassis.iz",
    "lane_change": "closed-loop transient validation (ISO 3888-1-like): lateral/yaw at increasing ay, the whole model",
    "step_steer": "yaw/lateral step response (chassis.iz, lf, cornering stiffness, delay), steady-state gain",
    "ramp_steer": "understeer gradient to the limit at constant speed (slowly increasing steer), limit balance",
    "circle_pedal": ("combined slip (friction ellipse mu_x vs mu_y), loads.k_ax (lift-off / braking load transfer), "
                     "brakes front/rear balance, traction on exit, LSD"),
    "trail_brake": "combined slip under braking at decreasing speed, brake balance with load transfer, yaw stability",
    "exit_throttle": "power-on exit: combined slip under drive, front/rear torque split, LSD coupling, traction limit",
    "launch": ("powertrain torque maps (front/rear) vs speed, wheel inertias, longitudinal slip curve "
               "(kappa_pk, mu_x_drive), loads.k_ax, power limit, auto-clutch start (staged)"),
    "thr_step": "torque maps at speed, throttle response lag (powertrain.throttle_tau_s), drag at speed",
    "brake": "brakes front_nm / rear_nm, lock-up / mu_x braking, loads.k_ax, aero at speed",
    "throttle_off": "coast / regen torque (negative torque map entries) vs speed, rolling resistance",
    "coast": "aero.drag_n_per_v2, aero.rolling_n, coast/regen torque (straight speed bands)",
    "coast_circle": "drag + rolling resistance over the whole speed range (curved), loads.k_v2 vs speed",
}

# actuator probe kinds (actuator-aware catalogs only; not in KINDS so that the default catalog, its tests and the
# sysid_ident group ablations stay as they are)
ACT_KINDS = {"act_ramp": ActRamp, "act_chirp": ActChirp}
ACT_EXCITES = {
    "act_ramp": ("steering actuator: rate limit vs load (standstill / speed / lateral load), transport delay, "
                 "backlash (commanded vs measured wheel angle; actuator.py ident)"),
    "act_chirp": "steering actuator: bandwidth / phase lag (1st / 2nd order), delay (small amplitude, up to 8 Hz)",
}
ACT_GROUP = "actuator"

GROUPS = {
    "probe": ("probe",),
    "steady": ("circle", "circle_stairs", "steer_slow"),
    "transient": ("steer_chirp", "steer_prbs", "sine_dwell", "lane_change", "step_steer", "ramp_steer"),
    "combined": ("circle_pedal", "trail_brake", "exit_throttle"),
    "longitudinal": ("launch", "thr_step", "brake", "throttle_off", "coast", "coast_circle"),
}


def group_of(kind: str) -> str:
    for g, ks in GROUPS.items():
        if kind in ks and g != "probe":
            return g
    return "other"


def make(kind: str, **params) -> CampaignManeuver:
    m = (KINDS[kind] if kind in KINDS else ACT_KINDS[kind])()
    m.kind, m.params = kind, dict(params)
    return m


# ============================================================================ probe and scaling
@dataclass
class Probe:
    """Car scale from the probe runs (all relative: the catalog is built from these three numbers)."""
    v_top: float            # top speed reachable in the area (m/s), staged full-throttle launch on the long lane
    ay_lim: float           # limit lateral acceleration on the probe circle (m/s^2)
    ax_brake: float         # mean deceleration of a full-brake stop (m/s^2)
    a_launch: float = 0.0   # mean acceleration 0 -> 0.8 v_top (m/s^2), for run-up lengths
    r_probe: float = 20.0
    source: str = "probe"
    notes: list = field(default_factory=list)

    @staticmethod
    def fallback(note: str = "") -> "Probe":
        """Conservative defaults (a generic formula-student car) when a probe failed."""
        return Probe(v_top=25.0, ay_lim=13.0, ax_brake=9.0, a_launch=5.0, source="fallback",
                     notes=[note] if note else [])


def probe_entries(area: mv.Area, lanes: Lanes, r_probe: float = 20.0) -> list[dict]:
    """The three probe runs (catalog entries with role 'probe')."""
    return [
        entry("launch", "probe", reps=1, role="probe", thr=1.0, v_end=99.0, hold_s=1.5, pre_s=0.5, pre_thr=0.6,
              plateau_s=2.0, lane="long"),
        entry("circle", "probe", reps=1, role="probe", r=r_probe, dir=1, v0=round(0.45 * math.sqrt(13.0 * r_probe), 1),
              rate=0.25, v_end=60.0, hold_s=2.0),
        # the brake probe's speed is filled in from the launch probe (probe_brake_entry)
    ]


def probe_brake_entry(v_top: float) -> dict:
    return entry("brake", "probe", reps=1, role="probe", v=round(min(0.6 * v_top, 30.0) * 2) / 2, brake=1.0,
                 v_end=0.5, lane="long")


def launch_accel(rec: dict, frac: float = 0.8) -> float:
    """Mean acceleration from the launch to frac * (peak speed) from a launch record's v_samples (0 if unknown)."""
    smp = (rec.get("marks") or {}).get("v_samples") or []
    vmax = float(rec.get("v_max") or 0.0)
    for t, v in smp:
        if v >= frac * vmax and t > 0.2:
            return v / t
    return 0.0


def probe_from_runs(recs: dict[str, dict], r_probe: float = 20.0) -> Probe:
    """Probe from the probe records {'launch': rec, 'circle': rec, 'brake': rec} (missing / failed -> fallback
    values, noted)."""
    fb = Probe.fallback()
    notes = []
    la = recs.get("launch")
    if la and la.get("v_max", 0) > 5.0:
        v_top = float(la["v_max"])
        a_launch = launch_accel(la) or fb.a_launch
    else:
        v_top, a_launch = fb.v_top, fb.a_launch
        notes.append("launch probe failed: v_top fallback")
    ci = recs.get("circle")
    if ci and ci.get("ay_max", 0) > 3.0:
        vl = (ci.get("marks") or {}).get("v_limit")
        ay = min(float(vl) ** 2 / r_probe, float(ci["ay_max"])) if vl else float(ci["ay_max"])
    else:
        ay = fb.ay_lim
        notes.append("circle probe failed: ay_lim fallback")
    br = recs.get("brake")
    dec = ((br or {}).get("marks") or {}).get("decel_mean")
    if dec and dec > 2.0:
        ax = float(dec)
    else:
        ax = fb.ax_brake
        notes.append("brake probe failed: ax_brake fallback")
    return Probe(v_top=round(v_top, 2), ay_lim=round(ay, 2), ax_brake=round(ax, 2), a_launch=round(a_launch, 2),
                 r_probe=r_probe, source="probe" if not notes else "probe+fallback", notes=notes)


def entry(kind: str, group: str, reps: int = 1, role: str = "catalog", **params) -> dict:
    return {"kind": kind, "group": group, "reps": int(reps), "role": role, "params": params}


def q(v: float, step: float = 0.5) -> float:
    """Round to a step (stable names across resumes)."""
    return round(round(v / step) * step, 3)


def steer_for_ay(ay: float, v: float, veh: VehicleInfo, k_us: float = 0.003) -> float:
    """Normalized steer for a steady lateral acceleration (kinematic + an understeer guess), as maneuvers.py."""
    v = max(v, 1.0)
    return (veh.wheelbase_m * ay / (v * v) + k_us * ay) / veh.max_wheel_steer_rad


def lane_v_max(lane_len: float, pr: Probe, extra_m: float = 0.0, settle_s: float = 1.5, brake_frac: float = 0.6,
               margin_m: float = 10.0) -> float:
    """Highest approach speed v such that run-up + settle + `extra_m` + braking fit on a lane of this length."""
    a_up = max(pr.a_launch * 0.8, 2.0)
    a_dn = max(pr.ax_brake * brake_frac, 3.0)
    lo, hi = 0.0, max(pr.v_top, 1.0)
    for _ in range(40):
        v = 0.5 * (lo + hi)
        need = v * v / (2 * a_up) + settle_s * v + extra_m + v * v / (2 * a_dn) + 0.5 * v + margin_m
        lo, hi = (v, hi) if need <= lane_len else (lo, v)
    return lo


def r_max(area: mv.Area, margin: float = 12.0) -> float:
    return 0.5 * min(area.x_max - area.x_min, area.y_max - area.y_min) - margin


def build_catalog(pr: Probe, area: mv.Area, veh: VehicleInfo, lanes: Lanes | None = None,
                  big_radii=(50.0, 70.0, 100.0)) -> list[dict]:
    """The campaign catalog for a car (probe) and an area. Deterministic for given inputs."""
    lanes = lanes or Lanes.of(area)
    L_long, L_axis = lanes.long[3], lanes.axis[3]
    vt, ay = pr.v_top, pr.ay_lim
    rmax = r_max(area)
    out: list[dict] = []

    def vlim(r: float) -> float:
        return math.sqrt(ay * r)

    # ---------------------------------------------------------------- steady state
    radii = [r for r in (8.0, 12.0, 20.0, 35.0) + tuple(big_radii) if r <= rmax]
    r_top = q(vt * vt / (1.25 * ay), 5.0)        # the radius where the limit sits near the top speed
    if r_top <= rmax and all(abs(r_top - r) > 8.0 for r in radii):
        radii.append(r_top)
    radii.sort()
    r_big = max(radii)
    for r in radii:
        rate = round(min(0.5, max(0.2, 0.2 * math.sqrt(r / 20.0))), 2)
        for d in (1, -1):
            out.append(entry("circle", "steady", reps=2 if r <= 35.0 else 1, r=r, dir=d,
                             v0=q(min(0.55 * vlim(r), 0.6 * vt)), rate=rate, v_end=q(vt + 2.0), hold_s=4.0))
    for r in sorted(x for x in {15.0, 35.0, r_big} if x <= rmax):
        lv = sorted({q(min(math.sqrt(f * ay * r), 0.95 * vt)) for f in (0.3, 0.5, 0.7, 0.85)})
        for d in (1, -1):
            out.append(entry("circle_stairs", "steady", r=r, dir=d, levels=lv, hold_s=4.0, max_level_s=15.0))
    lv_slow = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    for d in (1, -1):
        out.append(entry("steer_slow", "steady", dir=d, v=2.5, levels=lv_slow, hold_s=3.0))

    # ---------------------------------------------------------------- transient / frequency response
    exc_r = r_big
    for frac in (0.3, 0.5, 0.7):
        v = q(min(frac * vt, math.sqrt(0.5 * ay * exc_r)))
        amp = round(min(0.5, steer_for_ay(0.25 * ay, v, veh)), 3)
        for d in (1, -1):
            out.append(entry("steer_chirp", "transient", v=v, amp=amp, f0=0.3, f1=4.0, dur_s=20.0, path="circle",
                             r=exc_r, dir=d, lam_weak=30.0))
            out.append(entry("steer_prbs", "transient", v=v, amp=round(0.7 * amp, 3), tb_s=0.15, bits=7,
                             seed=1 + (d > 0), dur_s=15.0, path="circle", r=exc_r, dir=d, lam_weak=20.0))
    v_sd = q(min(0.6 * vt, 25.0, lane_v_max(L_axis, pr, extra_m=4.0 * min(0.6 * vt, 25.0))))
    a_sd = steer_for_ay(0.25 * ay, v_sd, veh)
    amps = sorted({round(min(1.0, k * a_sd), 3) for k in (1.5, 3.0, 5.0, 7.0)})
    for amp in amps:
        for d in (1, -1):
            out.append(entry("sine_dwell", "transient", v=v_sd, amp=amp, dir=d, f=0.7, dwell_s=0.5, post_s=1.75))
    for f in (0.4, 0.6, 0.8, 0.95):
        v = q(min(math.sqrt(f * ay / DLC_PEAK_KAPPA), 0.85 * vt, lane_v_max(L_axis, pr, extra_m=110.0)))
        run = q(min(max(30.0, v * v / (2.0 * max(0.8 * pr.a_launch, 2.0)) + 1.5 * v), L_axis - 160.0), 5.0)
        for d in (1, -1):
            out.append(entry("lane_change", "transient", v=v, dir=d, h=3.5, run_m=run))
    seen = set()
    for frac in (0.25, 0.4, 0.55, 0.7):
        v = q(min(max(frac * vt, 5.0), lane_v_max(L_axis, pr, extra_m=3.0 * frac * vt)))
        for fa in (0.35, 0.65, 0.9):
            amp = round(min(0.9, steer_for_ay(fa * ay, v, veh)), 3)
            for sgn in (1, -1):
                key = (v, sgn * amp)
                if key in seen:
                    continue
                seen.add(key)
                out.append(entry("step_steer", "transient", v=v, amp=sgn * amp, hold_s=2.5))
    for frac in (0.25, 0.45, 0.65):
        v = q(min(max(frac * vt, 5.0), lane_v_max(L_axis, pr, extra_m=6.0 * frac * vt)))
        for d in (1, -1):
            out.append(entry("ramp_steer", "transient", v=v, dir=d, rate=0.05 if v < 12 else 0.03, max=0.8))

    # ---------------------------------------------------------------- combined slip
    for r in (12.0, 20.0, 35.0):
        if r > rmax:
            continue
        for d in (1, -1):
            for frac in (0.7, 0.9):
                v = q(frac * min(vlim(r), vt))
                for pedal, lvl, dur in (("thr", 0.5, 1.5), ("thr", 1.0, 1.5), ("lift", 0.0, 1.5), ("brk", 0.3, 1.0),
                                        ("brk", 0.6, 1.0), ("brk", 1.0, 1.0)):
                    out.append(entry("circle_pedal", "combined", r=r, dir=d, v=v, pedal=pedal, level=lvl, dur_s=dur))
    for frac in (0.4, 0.6):
        v = q(min(frac * vt, lane_v_max(L_axis, pr, extra_m=2.0 * frac * vt)))
        amp = round(min(0.9, steer_for_ay(0.5 * ay, v, veh)), 3)
        for b in (0.3, 0.6, 1.0):
            for d in (1, -1):
                out.append(entry("trail_brake", "combined", v=v, brake=b, amp=amp, dir=d, ramp_s=0.8, v_end=3.0,
                                 dur_s=6.0))
    for r in (15.0, 30.0):
        v = q(0.85 * min(vlim(r), vt))
        for thr in (0.6, 1.0):
            for d in (1, -1):
                out.append(entry("exit_throttle", "combined", r=r, dir=d, v=v, thr=thr, unwind_s=1.5,
                                 v_end=q(0.95 * vt), dur_s=5.0))

    # ---------------------------------------------------------------- longitudinal
    for thr in (0.3, 0.5, 0.7, 0.85, 1.0):
        out.append(entry("launch", "longitudinal", reps=2, thr=thr, v_end=q(0.9 * vt), hold_s=1.5, pre_s=0.5,
                         pre_thr=0.6, plateau_s=2.0, lane="long"))
    for frac in (0.15, 0.35, 0.55):
        v = q(min(max(frac * vt, 3.0), lane_v_max(L_long, pr, extra_m=60.0)))
        for thr in (0.3, 0.6, 1.0):
            out.append(entry("thr_step", "longitudinal", v=v, thr=thr, dur_s=4.0, v_cap=q(0.95 * vt), lane="long"))
    for frac in (0.3, 0.5, 0.75):
        v = q(min(frac * vt, lane_v_max(L_long, pr, extra_m=0.0)))
        for b in (0.15, 0.3, 0.5, 0.7, 1.0):
            out.append(entry("brake", "longitudinal", v=v, brake=b, v_end=0.3, lane="long"))
    for v in sorted({2.0, 3.0, 5.0, 8.0, q(0.4 * vt), q(min(0.6 * vt, lane_v_max(L_long, pr, extra_m=60.0)))}):
        out.append(entry("throttle_off", "longitudinal", v=v, brake=0.0, off_s=6.0, v_end=0.3, lane="long"))
    # coast-down bands on the long lane: from v_hi with pedals off until v_end or the end of the room (status
    # truncated: still a valid band). v_hi: fractions of the highest speed that leaves >= 80 m of coasting
    v_cmax = lane_v_max(L_long, pr, extra_m=80.0, brake_frac=0.5)
    for f in (1.0, 0.75, 0.5, 0.3):
        out.append(entry("coast", "longitudinal", reps=2, v=q(max(f * v_cmax, 4.0)), brake=0.0, off_s=40.0,
                         v_end=q(max(0.1 * vt, 2.0)), lane="long"))
    for d in (1, -1):
        out.append(entry("coast_circle", "longitudinal", r=r_big, dir=d, v=q(min(math.sqrt(0.6 * ay * r_big), 0.95 * vt)),
                         v_end=3.0, off_s=120.0))
    return out


THERMAL_ROLES = ("cold_ref", "warmup", "warm", "cool", "cool_ref")


def build_thermal(pr: Probe, area: mv.Area, veh: VehicleInfo, lanes: Lanes | None = None,
                  radii=(8.0, 12.0, 20.0, 35.0, 50.0), launches=((1.0, 3), (0.7, 3)), warmup_runs: int = 3,
                  cool_runs: int = 3) -> list[dict]:
    """A ~20 min tyre-temperature session (campaign.py --catalog thermal, docs/12 section 10), in this order:
    cold_ref (reference set: circle ramps at 12 and 20 m, a full launch, a full stop), warmup (constant-speed
    circle holds near the limit), warm (circle ramps over `radii`, standstill launches, straight braking), cool
    (gentle constant-speed laps on the big circle) and cool_ref (the reference set again). The same maneuvers at
    different tyre temperatures inside one session separate a temperature grip term from session effects. Roles
    are kept in runs.jsonl; car-agnostic (probe-scaled like build_catalog)."""
    lanes = lanes or Lanes.of(area)
    L_long = lanes.long[3]
    vt, ay = pr.v_top, pr.ay_lim
    rmax = r_max(area)
    radii = [r for r in radii if r <= rmax]
    r_big = max(radii)

    def vlim(r: float) -> float:
        return math.sqrt(ay * r)

    def circle(r: float, d: int, role: str) -> dict:
        rate = round(min(0.5, max(0.2, 0.2 * math.sqrt(r / 20.0))), 2)
        return entry("circle", "steady", role=role, r=r, dir=d, v0=q(min(0.55 * vlim(r), 0.6 * vt)), rate=rate,
                     v_end=q(vt + 2.0), hold_s=4.0)

    v_launch_end = q(min(0.5 * vt, 25.0))
    v_brake = q(min(0.5 * vt, lane_v_max(L_long, pr, extra_m=0.0)))

    def ref_set(role: str) -> list[dict]:
        return [circle(min(12.0, r_big), 1, role), circle(min(20.0, r_big), -1, role),
                entry("launch", "longitudinal", role=role, thr=1.0, v_end=v_launch_end, hold_s=1.0, pre_s=0.5,
                      pre_thr=0.6, plateau_s=1.0, lane="long"),
                entry("brake", "longitudinal", role=role, v=v_brake, brake=1.0, v_end=0.3, lane="long")]

    out = ref_set("cold_ref")
    r_w = min(20.0, r_big)
    lv_w = sorted({q(min(math.sqrt(f * ay * r_w), 0.95 * vt)) for f in (0.5, 0.65, 0.75)})   # below a cold-tyre limit
    for i in range(warmup_runs):
        out.append(entry("circle_stairs", "steady", role="warmup", r=r_w, dir=1 if i % 2 == 0 else -1, levels=lv_w,
                         hold_s=25.0, max_level_s=35.0))
    for i, r in enumerate(radii):
        out.append(circle(r, 1 if i % 2 == 0 else -1, "warm"))
    for thr, n in launches:
        for _ in range(n):
            out.append(entry("launch", "longitudinal", role="warm", thr=thr, v_end=v_launch_end, hold_s=1.0,
                             pre_s=0.5, pre_thr=0.6, plateau_s=1.0, lane="long"))
    for b, n in ((1.0, 2), (0.6, 1)):
        for _ in range(n):
            out.append(entry("brake", "longitudinal", role="warm", v=v_brake, brake=b, v_end=0.3, lane="long"))
    v_cool = q(min(math.sqrt(0.25 * ay * r_big), 0.6 * vt))
    for i in range(cool_runs):
        out.append(entry("circle_stairs", "steady", role="cool", r=r_big, dir=1 if i % 2 == 0 else -1,
                         levels=[v_cool], hold_s=50.0, max_level_s=60.0))
    out += ref_set("cool_ref")
    return out


def actuator_entries(pr: Probe, area: mv.Area, veh: VehicleInfo, lanes: Lanes | None = None,
                     rates=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0), f1: float = 8.0) -> list[dict]:
    """The actuator probe (group 'actuator', role 'act_probe'): steering ramps at increasing commanded rates
    (where the measured slope stops following: the rate limit) and small chirps (bandwidth), at standstill, at two
    speeds on the big circle and on a tight circle at ~0.6 ay_lim (rate under lateral load)."""
    rmax = r_max(area)
    r_big = min(100.0, rmax)
    r_tight = min(20.0, rmax)
    vt, ay = pr.v_top, pr.ay_lim
    out = []
    for amp in (0.5,):                                  # standstill: dry-park load
        for rt in rates:
            out.append(entry("act_ramp", ACT_GROUP, role="act_probe", v=0.0, amp=amp, rate=rt, fade_s=0.0,
                             dur_s=round(max(2.0, 2 * 4.0 * amp / rt), 2), settle_s=1.0))
        out.append(entry("act_chirp", ACT_GROUP, role="act_probe", v=0.0, amp=0.05, f0=0.5, f1=f1, dur_s=15.0,
                         settle_s=1.0))
    cases = [(q(min(0.3 * vt, math.sqrt(0.5 * ay * r_big))), r_big), (q(min(0.5 * vt, math.sqrt(0.5 * ay * r_big))), r_big),
             (q(min(math.sqrt(0.6 * ay * r_tight), 0.6 * vt)), r_tight)]
    for v, r in cases:
        amp = round(min(0.15, max(0.03, steer_for_ay(0.3 * ay, v, veh))), 3)
        for rt in rates[1:]:
            out.append(entry("act_ramp", ACT_GROUP, role="act_probe", v=v, amp=amp, rate=rt, fade_s=0.0,
                             dur_s=round(max(2.0, 3 * 4.0 * amp / rt), 2), path="circle", r=r, dir=1, lam_weak=30.0))
        out.append(entry("act_chirp", ACT_GROUP, role="act_probe", v=v, amp=round(0.5 * amp, 3), f0=0.5, f1=f1,
                         dur_s=15.0, path="circle", r=r, dir=1, lam_weak=30.0))
    return out


def shape_entries(cat: list[dict], steer_rate: float, margin: float = 0.8) -> list[dict]:
    """Rate-limited shaping of the step / PRBS steering inputs: param slew = margin x the actuator's steering
    rate (normalized / s); a PRBS bit lasts at least twice its rate-limited transition. Returns new entries."""
    slew = round(margin * float(steer_rate), 3)
    out = []
    for e in cat:
        if e["kind"] in ("step_steer", "steer_prbs"):
            e = {**e, "params": {**e["params"], "slew": slew}}
            if e["kind"] == "steer_prbs":
                tb = float(e["params"].get("tb_s", 0.15))
                need = 2.0 * 2.0 * float(e["params"]["amp"]) / max(slew, 1e-6)
                e["params"]["tb_s"] = max(tb, round(math.ceil(need / 0.05) * 0.05, 2))
        out.append(e)
    return out


def build_catalog_act(pr: Probe, area: mv.Area, veh: VehicleInfo, lanes: Lanes | None = None,
                      act: dict | None = None, **kw) -> list[dict]:
    """build_catalog plus the actuator options act = {"probe": bool, "steer_rate": normalized/s or None,
    "margin": 0.8}; act None / {} gives exactly build_catalog's list."""
    cat = build_catalog(pr, area, veh, lanes, **kw)
    if not act:
        return cat
    if act.get("steer_rate"):
        cat = shape_entries(cat, float(act["steer_rate"]), float(act.get("margin", 0.8)))
    if act.get("probe"):
        cat = actuator_entries(pr, area, veh, lanes) + cat
    return cat


def excites(kind: str) -> str:
    return EXCITES.get(kind) or ACT_EXCITES.get(kind, "")


def expand(catalog: list[dict], passes: int = 1) -> list[dict]:
    """Run list: each entry `reps` times (in-pass repeats for variance) x `passes`; ids are stable:
    p<pass>_<index>_r<rep>_<name>."""
    out = []
    for pz in range(passes):
        for i, e in enumerate(catalog):
            m = make(e["kind"], **e["params"])
            for r in range(e.get("reps", 1)):
                out.append({**e, "id": f"p{pz}_{i:03d}_r{r}_{m.name()}", "pass": pz, "rep": r, "index": i,
                            "name": m.name()})
    return out
