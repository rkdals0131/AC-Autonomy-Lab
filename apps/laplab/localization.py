"""Localization without ground truth: an EKF on the sensors a real FS car has (docs/07 section 8).

The stack used to read its pose and velocities from the ground truth (/ac/ground_truth/ego/odom). This module
estimates them from real-car sensors instead and publishes the estimate in the same convention, so every consumer
only swaps the topic (or the env wrapper):

    package  sensors
    gnss     IMU (ax, ay, yaw rate) + four wheel speeds + steering encoder + RTK GNSS (dual antenna: antenna
             position, heading, Doppler velocity; 20 Hz, 30 ms latency)
    cones    IMU + wheel speeds + steering encoder + cone detections matched against the course fitted from
             perception (skidpad rings / accel lane cones: the layout the rules fix, placed by the course fit)
    dr       IMU + wheel speeds + steering encoder only (dead reckoning; the lower bound)
  'cones*2' etc.: every realcar.NOISE sigma x 2 (the robustness check).

Sensor emulation (`SensorEmulator`, simulation only): from consecutive true frames, with realcar.NOISE (the
real-sensor noise / bias model of dynfit --sensors realcar) and SENSORS below for what NOISE does not cover
(rates, latencies, the effective rolling radius, gravity leaking into the IMU through body roll and pitch). The
IMU sample of a frame is the mean specific force and yaw rate over the frame interval at base_link (lever arm
known and compensated): from the pose differences in DynEnv, from the simulator's own body acceleration and yaw
rate in the game and its recordings (the game's pose is sampled at a physics step, not at the frame stamp).
The same emulator runs in DynEnv (`FusionEnv`), on recorded bags (`replay`) and in the game (`node`, from the GT
odometry + /ac/wheels/state + /ac/vehicle/state; a real car feeds its sensors instead). The wheel radius is the
calibrated effective rolling radius (`calibrate`: a drive with a reference speed; a loaded tyre rolls on a
smaller radius than its nominal one).

Filter (`Localizer`): EKF, state [X, Y, psi, u, v, b_gyro, k_R] (base_link = rear-axle point, body velocities of
that point, gyro bias, wheel-radius scale error). Prediction with the IMU at base_link (exact rotation over
the frame; a measured acceleration is carried there from its point, Geometry.acc_ref);
per-frame updates:
  - wheel speeds: one wheel per frame, by the sign of the CG's ax (driving: the slowest wheel, braking: the
    fastest, else the median), its rigid-body longitudinal velocity with the encoder's wheel angle; sigma grows
    with the used friction (slip), chi-square gate;
  - lateral velocity: the identified model's tyres (estimator.SingleTrackModel) give the lateral force at the
    filter's slip, measured against the IMU's lateral acceleration (sigma = 0.6 deg of slip angle, docs/07
    section 6, plus FY_FRAC of the force; weighted by its correlation time VY_TAU_S, not per frame); at the
    model's force peak it carries no information; below 3 m/s the rear axle does not slide;
  - standstill (all wheels stopped, IMU quiet): zero velocity and the gyro bias (the car stands at the start line
    before every run: the static look).
GNSS fixes that fail the gate are down-weighted, never dropped (no lock-out once the filter's own error is large).
Delayed measurements (GNSS, cone scans; stamped with the measurement time) are applied at their frame and the
frames after it are filtered again from a buffer of the per-frame inputs (no unknown latency).
Landmarks (`CourseLandmarks`): each detected cone (base_link, capture stamp; with the detector's covariance when it
reports one, else SENSORS['cone_sigma'] by range) becomes a constraint against the
course: its distance from the nearer circle centre = that ring's radius (skidpad); on accel the mapped lane cone it
belongs to (both coordinates: across and along the lane), else its offset from the lane axis = +-half width; the
ring radii are re-measured from the course's own map cones (the fit's r_inner/r_outer are
the conservative extremes). Ambiguous cones (two rings within the gate) and outliers (chi-square) are skipped.

  # offline: DynEnv benchmark conditions 'fusion gnss', 'fusion cones', ... (bench.py) / FusionEnv
  # open-loop on recorded runs (prepared npz from bagdata.py, or a bag):
  pixi run python apps/laplab/localization.py replay --npz <data.npz> [--package gnss] [--noise 2]
  # the game / a bag replay: publishes nav_msgs/Odometry on /ac/estimation/odom (GT frame convention)
  pixi run python apps/laplab/localization.py node --package cones --est-model <model.json> --wheel-cal <cal.json>
  # the effective rolling radius from recordings with a reference speed (local JSON, not committed)
  pixi run python apps/laplab/localization.py calibrate --npz <data.npz> --est-model <model.json> --out <cal.json>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from driver import Obs, VehicleInfo  # noqa: E402
from estimator import KIN_BELOW_VX, SingleTrackModel, VehicleGeom, VState, wrap  # noqa: E402
from realcar import NOISE  # noqa: E402
from slipmeas import MeasuredSlip, SlipConfig, resolve_source  # noqa: E402

PACKAGES = ("gnss", "cones", "dr")
G = 9.81
EST_ODOM = "/ac/estimation/odom"

# What realcar.NOISE does not cover. Data-sheet / FS-practice values, not fitted to the game.
SENSORS = {
    "gnss_hz": 20.0,                 # RTK solution rate (dual-antenna receiver)
    "gnss_latency_s": 0.03,          # solution latency after the measurement epoch
    "gnss_lever_m": (0.8, 0.0),      # antenna baseline centre from base_link (body frame), surveyed
    "cones_latency_s": 0.05,         # cone detector capture -> detections (docs/17 10.2: 33 / 50 ms p50 / p95 live)
    "cone_sigma": (0.015, 0.002),    # detection position sigma a + b * range (perception_node covariance)
    "course_sigma_m": 0.02,          # course fit / cone placement (static map 1 cm, cone placement ~1-2 cm)
    "wheel_radius": 0.003,           # effective rolling radius after a distance calibration (relative, 1 sigma)
    "roll_deg_per_g": 0.8,           # body roll gradient: gravity leaks into the IMU's y axis (no attitude sensor)
    "pitch_deg_per_g": 0.4,          # pitch gradient (squat / dive): leaks into the x axis
}
# filter process noise (per sqrt(s)) from the sensor model: unmodelled body accelerations (attitude leakage, bias)
Q_VEL = 0.2          # m/s / sqrt(s)
Q_POS = 0.002        # m / sqrt(s)
Q_BIAS = 2e-5        # rad/s / sqrt(s): MEMS gyro bias instability
Q_KR = 1e-5          # 1 / sqrt(s)
SLIP_PER_G = 0.05    # wheel slip velocity / speed per g of used friction (the least slipping wheel)
SLIP_DEG = 0.6       # lateral-velocity measurement: slip-angle accuracy (docs/07 section 6)
# The lateral-force measurement's error is tyre-model error: it follows the slip state, so it is correlated over
# the sideslip dynamics, ~0.1 s for an FS car (m u / (C_f + C_r)), not white per 16 ms frame. Weighted per frame it
# would count as 6 independent looks in that time and the filter would follow the model's bias near the limit;
# each frame gets dt / VY_TAU_S of one look's information instead (independent of the frame rate).
VY_TAU_S = 0.1
FY_FRAC = 0.05       # the model's lateral force: accuracy as a fraction of the force (judgement, not a fit)


# ----------------------------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class FusionSpec:
    package: str = "cones"
    noise: float = 1.0

    @property
    def label(self) -> str:
        return self.package + (f"*{self.noise:g}" if self.noise != 1.0 else "")


def fusion_spec(spec) -> FusionSpec | None:
    """None / '' / 'none' -> None; 'gnss', 'cones', 'dr', with an optional noise scale 'cones*2'; a FusionSpec."""
    if spec is None or isinstance(spec, FusionSpec):
        return spec
    s = str(spec).strip()
    if not s or s == "none":
        return None
    pkg, _, k = s.partition("*")
    if pkg not in PACKAGES:
        raise ValueError(f"unknown fusion package '{pkg}' (have {', '.join(PACKAGES)})")
    return FusionSpec(pkg, float(k) if k else 1.0)


def scaled_noise(k: float) -> dict:
    """realcar.NOISE with every sigma x k (as realcar.emulate), plus the scaled SENSORS sigmas."""
    n = {kk: (v * k if isinstance(v, float) and kk != "vy_slow_tau" else v) for kk, v in NOISE.items()}
    n["wheel_radius"] = SENSORS["wheel_radius"] * k
    n["cone_sigma"] = tuple(a * k for a in SENSORS["cone_sigma"])
    return n


class Geometry:
    """What the filter needs of the car: wheel positions from base_link, wheel radius, where Obs.vy is measured,
    and the single-track model (lateral-velocity observer) of the nominal DynEnv model JSON."""

    def __init__(self, params: dict | None, vehicle: VehicleInfo | None = None, radius_scale: float = 1.0):
        """radius_scale: the calibrated effective rolling radius / the model's nominal wheel radius (a loaded
        tyre rolls on a smaller radius than its nominal one; calibrate_radius, wheel_cal)."""
        vehicle = vehicle or VehicleInfo()
        if params:
            c = params["chassis"]
            L, lf = float(c["wheelbase"]), float(c["lf"])
            tf, tr = float(c["track_f"]), float(c["track_r"])
            self.R = float(params["powertrain"]["wheel_radius"])
            self.p_ref = float(c.get("obs_vy_ref_m", L - lf))
            self.st = SingleTrackModel(params, VehicleGeom(vehicle, params), substeps=2)
        else:
            L, lf, tf, tr = vehicle.wheelbase_m, 0.5 * vehicle.wheelbase_m, 1.2, 1.2
            self.R, self.p_ref, self.st = 0.23, 0.0, None
        self.R *= float(radius_scale)
        # where a measured body acceleration refers to, ahead of base_link: the simulator's body motion
        # (/ac/vehicle/state, a recording's acc) is that of its body point, the one whose velocity the odometry
        # reports (p_ref); a car's IMU: its surveyed mount. The emulator carries it to base_link (lever arm).
        self.acc_ref = self.p_ref
        self.L, self.lf, self.lr = L, lf, L - lf
        self.wx = (L, L, 0.0, 0.0)                     # from base_link (rear axle), FL FR RL RR
        self.wy = (0.5 * tf, -0.5 * tf, 0.5 * tr, -0.5 * tr)


# ----------------------------------------------------------------------------------------------- landmarks
class CourseLandmarks:
    """The course as landmark constraints: skidpad rings (centre, radius: radial), accel lane cones (the mapped
    cones as points: lateral and along the lane; the lane lines where no mapped cone is near)."""

    def __init__(self, kind: str, rings=None, origin=None, direction=None, half_width=0.0, length=0.0,
                 points=None):
        self.kind = kind
        self.points = np.zeros((0, 2)) if points is None else np.asarray(points, float).reshape(-1, 2)
        self.rings = rings or []                      # [(centre (2,), radius)]
        self.origin = None if origin is None else np.asarray(origin, float)
        self.dir = None if direction is None else np.asarray(direction, float) / np.linalg.norm(direction)
        self.normal = None if self.dir is None else np.array([-self.dir[1], self.dir[0]])
        self.hw, self.length = float(half_width), float(length)

    @staticmethod
    def _rings(cR, cL, r_in, r_out, cones) -> list:
        cones = np.asarray(cones, float).reshape(-1, 2)
        out = []
        for c in (np.asarray(cR, float), np.asarray(cL, float)):
            for r0 in (float(r_in), float(r_out)):
                r = r0
                if len(cones):        # the ring's own cones: median radius (the fit keeps the extreme cone)
                    d = np.linalg.norm(cones - c, axis=1)
                    near = d[np.abs(d - r0) < 0.4]
                    if len(near) >= 3:
                        r = float(np.median(near))
                out.append((c, r))
        return out

    @classmethod
    def from_course(cls, course) -> "CourseLandmarks":
        from accel import AccelCourse
        from skidpad import SkidpadCourse
        if isinstance(course, SkidpadCourse):
            g = course.geo
            return cls("skidpad", rings=cls._rings(g.c_right, g.c_left, g.r_inner, g.r_outer, g.cones_xy))
        if isinstance(course, AccelCourse):
            return cls("accel", origin=course.start_line, direction=course.dir, half_width=course.half_width_m,
                       length=course.length_m + course.run_out_m, points=course.cones_xy)
        raise ValueError(f"no landmarks for {type(course).__name__}")

    @classmethod
    def from_geo(cls, geo: dict) -> "CourseLandmarks":
        """From perception_course's payload geo."""
        if geo["kind"] == "skidpad":
            return cls("skidpad", rings=cls._rings(geo["c_right"], geo["c_left"], geo["r_inner"], geo["r_outer"],
                                                   geo.get("cones_xy", [])))
        return cls("accel", origin=geo["start_line"], direction=geo["dir"], half_width=geo["half_width_m"],
                   length=geo["length_m"] + geo.get("run_out_m", 0.0), points=geo.get("cones_xy"))

    def match(self, w: np.ndarray, gate: float) -> list[tuple[float, float, np.ndarray]]:
        """[(target z, value h, dh/dw)] constraints of the landmark the world point w belongs to; [] when it is
        near none or near two (ambiguous)."""
        if self.kind == "skidpad":
            best = []
            for c, r in self.rings:
                d = w - c
                n = math.hypot(d[0], d[1])
                if n > 1e-6 and abs(n - r) < gate:
                    best.append((r, n, d / n))
            return best if len(best) == 1 else []
        rel = w - self.origin
        s = float(rel @ self.dir)
        if s < -8.0 or s > self.length + 8.0:
            return []
        lat = float(rel @ self.normal)
        if len(self.points):
            d = np.linalg.norm(self.points - w, axis=1)
            near = np.nonzero(d < gate)[0]
            if len(near) == 1:            # a mapped cone: both coordinates (cones are >= 3 m apart)
                q = self.points[near[0]] - self.origin
                return [(float(q @ self.normal), lat, self.normal), (float(q @ self.dir), s, self.dir)]
            if len(near) > 1:
                return []
        side = self.hw if lat > 0 else -self.hw
        if abs(lat - side) >= gate:
            return []
        return [(side, lat, self.normal)]


# ----------------------------------------------------------------------------------------------- emulator
class SensorEmulator:
    """Real-car sensor samples from consecutive true frames (simulation only)."""

    def __init__(self, geom: Geometry, spec: FusionSpec, rng: np.random.Generator):
        self.g, self.spec, self.rng = geom, spec, rng
        self.N = N = scaled_noise(spec.noise)
        self.b_acc = rng.normal(0.0, N["acc_bias"], 2)
        self.b_gyro = float(rng.normal(0.0, N["gyro_bias"]))
        self.steer_scale = 1.0 + float(rng.normal(0.0, N["steer_scale"]))
        self.radius = 1.0 + float(rng.normal(0.0, N["wheel_radius"]))
        self.reset()

    def reset(self) -> None:
        self.prev = None
        self.next_gnss = None

    def step(self, t: float, x: float, y: float, yaw: float, vx: float, vy_ra: float, omega, delta: float,
             imu_truth: tuple | None = None) -> dict:
        """One frame: (x, y) base_link, vy_ra the lateral velocity of base_link, omega the four wheel speeds
        (rad/s), delta the mean front wheel angle (rad). Returns {'imu': (ax, ay, gz) or None (first frame / a
        jump), 'omega', 'delta', 'gnss': [(t, z)]}.
        imu_truth: the simulator's own body acceleration (ax, ay; at Geometry.acc_ref, carried to base_link here)
        and yaw rate at this frame, when it has them (the game: /ac/vehicle/state). Without them the IMU is the motion between the frame poses, which is exact
        in DynEnv but not in the game: its pose is sampled at the last physics step before the frame (5 or 6
        steps per frame), so pose differences jitter by about 9 % of the motion per frame (docs/07 section 8)."""
        N, rng = self.N, self.rng
        c, s = math.cos(yaw), math.sin(yaw)
        vw = (vx * c - vy_ra * s, vx * s + vy_ra * c)
        imu = None
        gz_true = 0.0
        p = self.prev
        if p is not None:
            dt = t - p[0]
            if 1e-4 < dt < 0.25 and math.hypot(x - p[1], y - p[2]) < 2.0 + 0.25 * abs(vx) * dt * 4:
                if imu_truth is not None:
                    # an IMU frame is the mean over the frame interval (integrated at its own high rate): the
                    # simulator's instantaneous values at both ends (trapezoid)
                    pi = p[5] if p[5] is not None else imu_truth
                    ax, ay, gz = (0.5 * (float(a) + float(b)) for a, b in zip(imu_truth, pi))
                    gz_true = gz
                    # from the measured point (acc_ref ahead) to base_link: centripetal w^2 l, angular w' l
                    lv = self.g.acc_ref
                    r0, r1 = float(pi[2]), float(imu_truth[2])
                    ax += lv * 0.5 * (r0 * r0 + r1 * r1)
                    ay -= lv * (r1 - r0) / dt
                else:
                    dpsi = wrap(yaw - p[3])
                    gz = gz_true = dpsi / dt
                    aw = ((vw[0] - p[4][0]) / dt, (vw[1] - p[4][1]) / dt)
                    pm = p[3] + 0.5 * dpsi
                    cm, sm = math.cos(pm), math.sin(pm)
                    ax, ay = cm * aw[0] + sm * aw[1], -sm * aw[0] + cm * aw[1]
                # gravity through body roll / pitch (flat ground, no attitude estimate): roll outward in a turn
                ay_m = ay + G * math.sin(math.radians(SENSORS["roll_deg_per_g"]) * ay / G)
                ax_m = ax + G * math.sin(math.radians(SENSORS["pitch_deg_per_g"]) * ax / G)
                imu = (ax_m + self.b_acc[0] + rng.normal(0.0, N["acc"]),
                       ay_m + self.b_acc[1] + rng.normal(0.0, N["acc"]),
                       gz + self.b_gyro + rng.normal(0.0, N["gyro"]))
        self.prev = (t, x, y, yaw, vw, imu_truth)
        om = np.asarray(omega, float) * self.radius + rng.normal(0.0, N["wheel"], 4)
        dm = delta * self.steer_scale + rng.normal(0.0, N["steer"])
        gnss = []
        if self.spec.package == "gnss":
            if self.next_gnss is None or t >= self.next_gnss - 1e-9:
                self.next_gnss = (t if self.next_gnss is None else self.next_gnss) + 1.0 / SENSORS["gnss_hz"]
                lx, ly = SENSORS["gnss_lever_m"]
                va = (vx - gz_true * ly, vy_ra + gz_true * lx)
                gnss.append((t, (x + c * lx - s * ly + rng.normal(0.0, N["pos"]),
                                 y + s * lx + c * ly + rng.normal(0.0, N["pos"]),
                                 wrap(yaw + rng.normal(0.0, N["yaw"])),
                                 c * va[0] - s * va[1] + rng.normal(0.0, N["vx"]),
                                 s * va[0] + c * va[1] + rng.normal(0.0, N["vx"]))))
        return {"imu": imu, "omega": om, "delta": dm, "gnss": gnss}


# ----------------------------------------------------------------------------------------------- filter
NX = 7
IX, IY, IPSI, IU, IV, IB, IK = range(7)
WHEEL_STATES = (IX, IY, IU, IV, IK)      # wheel speeds: velocity (and the position it integrates), radius scale


class _Frame:
    __slots__ = ("t", "dt", "imu", "omega", "delta", "thr", "brk", "extras", "x", "P", "r")

    def __init__(self, t, dt, imu, omega, delta, thr, brk):
        self.t, self.dt, self.imu, self.omega, self.delta, self.thr, self.brk = t, dt, imu, omega, delta, thr, brk
        self.extras: list = []
        self.x = self.P = None
        self.r = 0.0


class Localizer:
    """EKF localizer (see the module doc). frame() once per sensor frame; add_gnss() / add_scan() with the
    measurement time (delayed: the frames after it are filtered again)."""

    def __init__(self, geom: Geometry, spec: FusionSpec, landmarks: CourseLandmarks | None = None,
                 buffer_s: float = 1.0):
        self.g, self.spec = geom, spec
        self.N = scaled_noise(spec.noise)
        self.landmarks = landmarks
        self.buffer_s = buffer_s
        # traction control's measured slip (slipmeas.py): this package's wheel noise and radius residual
        self.slip = MeasuredSlip.from_geometry(geom, SlipConfig(sigma_wheel=self.N["wheel"],
                                                                sigma_radius=self.N["wheel_radius"]))
        self.frames: list[_Frame] = []
        self._rerun = False
        self.stats = {k: 0 for k in ("frames", "wheel_used", "wheel_rejected", "gnss_used", "gnss_downweighted",
                                     "gnss_rejected",
                                     "gnss_late", "cone_used", "cone_rejected", "cone_unmatched", "scans",
                                     "scans_late", "zupt")}

    # ------------------------------------------------------------------ interface
    def reset(self, t: float, x: float, y: float, yaw: float, u: float = 0.0, v: float = 0.0) -> None:
        N = self.N
        f = _Frame(t, 0.0, None, np.zeros(4), 0.0, 0.0, 0.0)
        f.x = np.array([x, y, yaw, u, v, 0.0, 0.0])
        f.P = np.diag([0.01 ** 2, 0.01 ** 2, math.radians(0.1) ** 2, 0.05 ** 2, 0.05 ** 2,
                       max(N["gyro_bias"], 1e-5) ** 2, max(N["wheel_radius"], 1e-4) ** 2])
        self.frames = [f]

    @property
    def ready(self) -> bool:
        return bool(self.frames)

    def frame(self, t: float, imu, omega, delta: float, thr: float = 0.0, brk: float = 0.0) -> None:
        """A new sensor frame at time t: IMU sample over the interval since the last frame, wheel speeds,
        encoder wheel angle, pedals (for the lateral observer's longitudinal forces)."""
        last = self.frames[-1]
        f = _Frame(t, max(0.0, t - last.t), imu, np.asarray(omega, float), float(delta), float(thr), float(brk))
        self._run(f, last)
        self.frames.append(f)
        while len(self.frames) > 2 and self.frames[-1].t - self.frames[1].t > self.buffer_s:
            self.frames.pop(0)
        self.stats["frames"] += 1

    def add_gnss(self, t_meas: float, z) -> None:
        self._delayed(t_meas, ("gnss", tuple(float(v) for v in z)), "gnss_late")

    def add_scan(self, t_meas: float, det_xy: np.ndarray, sigma: np.ndarray | None = None) -> None:
        """det_xy: detected cones (base_link, capture time t_meas). sigma: the detector's per-cone covariance
        ((n, 2, 2) or (n, 4), base_link axes) or per-cone sigma (n,); None: SENSORS['cone_sigma'] by range."""
        if self.landmarks is None:
            return
        det = np.asarray(det_xy, float).reshape(-1, 2)
        self.stats["scans"] += 1
        self._delayed(t_meas, ("scan", det, sigma), "scans_late")

    def set_landmarks(self, lm: CourseLandmarks | None) -> None:
        self.landmarks = lm

    def state(self) -> dict:
        f = self.frames[-1]
        x = f.x
        return {"t": f.t, "x": float(x[IX]), "y": float(x[IY]), "yaw": float(wrap(x[IPSI])), "u": float(x[IU]),
                "v": float(x[IV]), "r": float(f.r), "bg": float(x[IB]), "kR": float(x[IK]),
                "sig_pos": float(math.sqrt(max(f.P[IX, IX] + f.P[IY, IY], 0.0))),
                "sig_yaw": float(math.sqrt(max(f.P[IPSI, IPSI], 0.0)))}

    def pose_at(self, t: float) -> tuple[float, float, float] | None:
        k = self._index(t)
        if k is None:
            return None
        x = self.frames[k].x
        return float(x[IX]), float(x[IY]), float(wrap(x[IPSI]))

    def to_obs(self, o: Obs, privileged: bool = False, slip: str = "measured") -> Obs:
        """The estimate as an Obs in the GT convention (base_link pose, Obs.vy at the model's reference point).
        Without privileged signals the slip angles and loads are None. slip: 'measured' = slip ratios from the
        measured wheel speeds, the estimated velocity and the radius (slipmeas.py, what a traction control on the
        car has), 'game' = o's own (the plant's channel)."""
        s = self.state()
        f = self.frames[-1]
        vy = s["v"] + s["r"] * self.g.p_ref
        kw = {}
        if not privileged:
            kw = {"slip_angle_deg": None, "wheel_load_n": None}
        if slip == "measured":
            kw["slip_ratio"] = self.slip_ratios(f)
        c, sn = math.cos(s["yaw"]), math.sin(s["yaw"])
        var_lon = c * c * f.P[IX, IX] + 2.0 * c * sn * f.P[IX, IY] + sn * sn * f.P[IY, IY]
        return replace(o, x=s["x"], y=s["y"], yaw=s["yaw"], vx=s["u"], vy=vy, yaw_rate=s["r"], stamp=f.t,
                       vy_sd=math.sqrt(max(float(f.P[IV, IV]), 0.0)), pos_sd=math.sqrt(max(float(var_lon), 0.0)), **kw)

    def slip_ratios(self, f: _Frame | None = None) -> tuple:
        """Measured slip ratios of frame f (slipmeas.MeasuredSlip): the frame's wheel speeds and encoder angle, the
        filter's velocity, yaw rate, radius scale and vx sigma, the IMU's ax."""
        f = f or self.frames[-1]
        x = f.x
        ax = self._ax_cg(f.imu, float(f.r)) if f.imu is not None else 0.0
        return self.slip.ratios(f.omega, float(x[IU]), float(x[IV]), float(f.r), f.delta, ax=ax,
                                sigma_v=math.sqrt(max(float(f.P[IU, IU]), 0.0)), radius_scale=1.0 - float(x[IK]))

    # ------------------------------------------------------------------ internals
    def _ax_cg(self, imu, r: float) -> float:
        """The body's longitudinal acceleration at the centre of gravity (what the tyre forces do: driving,
        braking, load transfer) from the IMU's at base_link: less the centripetal part of a point lr behind it."""
        return float(imu[0]) - self.g.lr * r * r

    def _index(self, t: float) -> int | None:
        fr = self.frames
        if not fr or t < fr[0].t - 0.02:
            return None
        lo = min(range(len(fr)), key=lambda k: abs(fr[k].t - t))
        return lo

    def _delayed(self, t_meas: float, item, late_key: str) -> None:
        k = self._index(t_meas)
        if k is None:
            self.stats[late_key] += 1
            return
        f = self.frames[k]
        f.extras.append(item)
        if k == 0:            # the oldest frame in the buffer: apply on top of its posterior
            self.x, self.P = f.x.copy(), f.P.copy()
            self._apply_extra(f, item)
            f.x, f.P = self.x, self.P
            k = 1
        for j in range(k, len(self.frames)):      # filter the later frames again
            self._rerun = j < len(self.frames) - 1 or j > k
            self._run(self.frames[j], self.frames[j - 1])
        self._rerun = False

    def _run(self, f: _Frame, prev: _Frame) -> None:
        """f's posterior from prev's: predict, the per-frame updates, the delayed ones stored at f."""
        self.x, self.P = prev.x.copy(), prev.P.copy()
        r = self._predict(f)
        f.r = r
        self._frame_updates(f)
        for item in f.extras:
            self._apply_extra(f, item)
        f.x, f.P = self.x, self.P
        f.r = float(f.imu[2] - self.x[IB]) if f.imu is not None else r

    def _apply_extra(self, f: _Frame, item) -> None:
        if item[0] == "gnss":
            self._gnss(f, item[1])
        elif item[0] == "scan":
            self._scan(f, item[1], item[2])

    # prediction ---------------------------------------------------------------------------------------------
    @staticmethod
    def _f(x, imu, dt):
        X, Y, psi, u, v, bg, kr = x
        ax, ay, gz = imu
        dpsi = (gz - bg) * dt
        c1, s1 = math.cos(-dpsi), math.sin(-dpsi)
        c2, s2 = math.cos(-0.5 * dpsi), math.sin(-0.5 * dpsi)
        u2 = c1 * u - s1 * v + (c2 * ax - s2 * ay) * dt
        v2 = s1 * u + c1 * v + (s2 * ax + c2 * ay) * dt
        c, s = math.cos(psi), math.sin(psi)
        cn, sn = math.cos(psi + dpsi), math.sin(psi + dpsi)
        X2 = X + 0.5 * dt * ((c * u - s * v) + (cn * u2 - sn * v2))
        Y2 = Y + 0.5 * dt * ((s * u + c * v) + (sn * u2 + cn * v2))
        return [X2, Y2, psi + dpsi, u2, v2, bg, kr]

    def _predict(self, f: _Frame) -> float:
        dt = f.dt
        if f.imu is None or dt <= 0.0:
            return float(self.frames[-1].r) if self.frames else 0.0
        x0 = [float(v) for v in self.x]
        x1 = self._f(x0, f.imu, dt)
        F = np.empty((NX, NX))
        for j in range(NX):
            e = 1e-6 if j not in (IX, IY) else 1e-3
            xp = list(x0)
            xp[j] += e
            F[:, j] = (np.array(self._f(xp, f.imu, dt)) - x1) / e
        N = self.N
        q = np.zeros(NX)
        q[IX] = q[IY] = Q_POS ** 2 * dt
        q[IPSI] = (N["gyro"] * dt) ** 2
        q[IU] = q[IV] = (N["acc"] * dt) ** 2 + Q_VEL ** 2 * dt
        q[IB] = Q_BIAS ** 2 * dt
        q[IK] = Q_KR ** 2 * dt
        self.x = np.array(x1)
        self.x[IPSI] = wrap(self.x[IPSI])
        self.P = F @ self.P @ F.T + np.diag(q)
        return float(f.imu[2] - self.x[IB])

    # updates ------------------------------------------------------------------------------------------------
    def _count(self, key: str) -> None:
        if not self._rerun:
            self.stats[key] += 1

    def _update(self, innov: np.ndarray, H: np.ndarray, R: np.ndarray, gate: float | None,
                only: tuple | None = None) -> bool:
        """EKF update (Joseph form). only: the states this measurement may correct (a consider update: the
        others keep their estimate; for pseudo-measurements whose error is slow model error, which would
        otherwise alias into the gyro bias through the cross-covariance)."""
        P = self.P
        if H.shape[0] == 1:                      # scalar measurement: no matrix inverse
            ph = P @ H[0]
            s_ = float(H[0] @ ph + R[0, 0])
            e = float(innov[0])
            if s_ <= 0.0 or (gate is not None and e * e / s_ > gate):
                return False
            K = ph / s_
            if only is not None:
                m = np.zeros(NX)
                m[list(only)] = 1.0
                K = K * m
            self.x = self.x + K * e
            self.x[IPSI] = wrap(self.x[IPSI])
            A = np.eye(NX) - np.outer(K, H[0])
            self.P = A @ P @ A.T + np.outer(K, K) * R[0, 0]
            return True
        S = H @ P @ H.T + R
        try:
            Si = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return False
        if gate is not None and float(innov @ Si @ innov) > gate:
            return False
        K = P @ H.T @ Si
        if only is not None:
            mask = np.zeros((NX, 1))
            mask[list(only)] = 1.0
            K = K * mask
        self.x = self.x + K @ innov
        self.x[IPSI] = wrap(self.x[IPSI])
        A = np.eye(NX) - K @ H
        self.P = A @ P @ A.T + K @ R @ K.T
        return True

    def _frame_updates(self, f: _Frame) -> None:
        if f.imu is None:
            return
        g, N, x = self.g, self.N, self.x
        _ax, ay, gz = f.imu
        r = gz - x[IB]
        ax = self._ax_cg(f.imu, r)           # driving / braking, the used friction: the CG's, not base_link's
        zs = f.omega * g.R
        # standstill: zero velocity, the gyro measures its bias. Stopped wheels alone are not enough (wheels
        # locked under braking while the car slides): the IMU must be quiet too
        if (float(np.max(np.abs(zs))) < 0.1 and abs(x[IU]) < 0.5 and abs(ax) < 0.5 and abs(ay) < 0.5
                and abs(r) < 0.02):
            self._count("zupt")
            H = np.zeros((3, NX))
            H[0, IU] = H[1, IV] = H[2, IB] = 1.0
            self._update(np.array([0.0 - x[IU], 0.0 - x[IV], gz - x[IB]]), H,
                         np.diag([0.005 ** 2, 0.005 ** 2, max(N["gyro"], 1e-4) ** 2]), None)
            return
        # wheel speeds: the least slipping wheel by the sign of the measured longitudinal acceleration
        hs, rows = [], []
        for i in range(4):
            d = f.delta if i < 2 else 0.0
            cd, sd = math.cos(d), math.sin(d)
            vl = (x[IU] - r * g.wy[i]) * cd + (x[IV] + r * g.wx[i]) * sd
            k = 1.0 - x[IK]
            hs.append(vl * k)
            row = np.zeros(NX)
            row[IU], row[IV] = cd * k, sd * k      # the yaw rate is an input here: one wheel's speed cannot
            row[IK] = -vl                          # tell a gyro bias from slip / Ackermann / radius differences
            rows.append(row)
        res = zs - np.array(hs)
        order = np.argsort(res)
        i = int(order[0] if ax > 0.5 else order[-1] if ax < -0.5 else order[1])
        sig = N["wheel"] * g.R + SLIP_PER_G * (abs(ax) + 0.5 * abs(ay)) / G * abs(x[IU])
        if self._update(np.array([res[i]]), rows[i][None, :], np.array([[sig * sig]]), 9.0, only=WHEEL_STATES):
            self._count("wheel_used")
        else:
            self._count("wheel_rejected")
        # lateral velocity: the identified tyres' lateral force at the filter's own slip against the measured
        # lateral acceleration (Newton at the CG), or no rear slip when slow. Where the model's force no longer
        # grows with slip (its peak) the measurement carries no information about vy, instead of a model
        # integrated on its own that runs away once the car holds more force than the model has.
        x = self.x
        u = float(x[IU])
        H = np.zeros((1, NX))
        corr = math.sqrt(max(1.0, VY_TAU_S / max(f.dt, 1e-3)))
        if g.st is not None and u >= KIN_BELOW_VX:
            st = g.st
            s = VState(0.0, 0.0, 0.0, u, float(x[IV]) + r * g.lr, r, ax, ay)
            fx_f, fx_r = st.long_forces(s, min(max(f.thr, 0.0), 1.0), min(max(f.brk, 0.0), 1.0))
            fy0 = st.body_forces(s, f.delta, fx_f, fx_r)[1]
            e = 0.01
            s.vy += e
            dfy = (st.body_forces(s, f.delta, fx_f, fx_r)[1] - fy0) / (st.m * e)
            sig_v = 0.05 + u * math.tan(math.radians(SLIP_DEG))
            sig_f = FY_FRAC * abs(ay) + N["acc"]
            H[0, IV] = dfy
            innov = float(ay) - fy0 / st.m
            R = ((dfy * sig_v) ** 2 + sig_f ** 2) * corr * corr
        else:
            H[0, IV] = 1.0
            innov, R = 0.0 - float(x[IV]), 0.1 ** 2
        self._update(np.array([innov]), H, np.array([[R]]), None, only=(IU, IV))

    def _gnss(self, f: _Frame, z) -> None:
        lx, ly = SENSORS["gnss_lever_m"]
        N = self.N
        r = f.r if f.imu is None else float(f.imu[2] - self.x[IB])

        def h(xv):
            X, Y, psi, u, v = xv[IX], xv[IY], xv[IPSI], xv[IU], xv[IV]
            c, s = math.cos(psi), math.sin(psi)
            rr = (f.imu[2] - xv[IB]) if f.imu is not None else r
            va = (u - rr * ly, v + rr * lx)
            return np.array([X + c * lx - s * ly, Y + s * lx + c * ly, psi, c * va[0] - s * va[1],
                             s * va[0] + c * va[1]])

        h0 = h(self.x)
        H = np.empty((5, NX))
        for j in range(NX):
            xp = self.x.copy()
            e = 1e-6
            xp[j] += e
            H[:, j] = (h(xp) - h0) / e
            H[2, j] = (wrap(h(xp)[2] - h0[2])) / e
        innov = np.array(z) - h0
        innov[2] = wrap(innov[2])
        R = np.diag([N["pos"] ** 2, N["pos"] ** 2, N["yaw"] ** 2, N["vx"] ** 2, N["vx"] ** 2])
        # an inconsistent fix is down-weighted (Huber-like: the covariance grows until it passes the gate), never
        # dropped: a hard gate locks the filter out for good once its own error exceeds the gate
        for k in (1.0, 4.0, 16.0, 64.0, 256.0):
            if self._update(innov, H, R * k, 25.0):
                self.stats["gnss_used" if k == 1.0 else "gnss_downweighted"] += 1
                break
        else:
            self.stats["gnss_rejected"] += 1

    def _scan(self, f: _Frame, det: np.ndarray, sigma) -> None:
        lm = self.landmarks
        if lm is None or not len(det):
            return
        a, b = self.N["cone_sigma"]
        cs2 = SENSORS["course_sigma_m"] ** 2
        cov = None
        if sigma is not None:
            sg = np.asarray(sigma, float)
            if sg.ndim > 1 or sg.size == 4 * len(det):     # the detector's own 2x2 covariance per cone (base_link)
                cov = sg.reshape(-1, 2, 2)
            else:
                cov = sg.reshape(-1)[:, None, None] ** 2 * np.eye(2)
        X, Y, psi = (float(v) for v in self.x[:3])
        c, s = math.cos(psi), math.sin(psi)
        # associate at the prior of this scan, then update one cone at a time
        pairs = []
        for k, (dx, dy) in enumerate(det):
            w = np.array([X + c * dx - s * dy, Y + s * dx + c * dy])
            m = lm.match(w, 0.5)
            if not m:
                self.stats["cone_unmatched"] += 1
                continue
            ck = cov[k] if cov is not None else (a + b * math.hypot(dx, dy)) ** 2 * np.eye(2)
            for j in range(len(m)):
                pairs.append((dx, dy, j, ck))
        for dx, dy, j, ck in pairs:
            X, Y, psi = (float(v) for v in self.x[:3])
            c, s = math.cos(psi), math.sin(psi)
            w = np.array([X + c * dx - s * dy, Y + s * dx + c * dy])
            m = lm.match(w, 0.6)
            if len(m) <= j:
                continue
            target, hval, grad = m[j]
            H = np.zeros((1, NX))
            H[0, IX], H[0, IY] = grad[0], grad[1]
            H[0, IPSI] = grad[0] * (-s * dx - c * dy) + grad[1] * (c * dx - s * dy)
            # the detection's error along this constraint: its covariance seen through the gradient (a range
            # error of a far cone is not a lateral one), plus the map's
            gb = np.array([c * grad[0] + s * grad[1], -s * grad[0] + c * grad[1]])
            var = float(gb @ ck @ gb) + cs2
            if self._update(np.array([target - hval]), H, np.array([[var]]), 9.0):
                self.stats["cone_used"] += 1
            else:
                self.stats["cone_rejected"] += 1


# ----------------------------------------------------------------------------------------------- env wrapper
class ErrStats:
    """RMS / max of the estimate against the truth of the same frame."""

    # pos: planar distance; lat / lon: across / along the true heading (lat is what hits cones)
    KEYS = ("pos_m", "lat_m", "lon_m", "yaw_deg", "vx_mps", "vy_mps", "r_dps")   # summary: pos_rms_m, ...

    def __init__(self):
        self.s2 = {k: 0.0 for k in self.KEYS}
        self.mx = {k: 0.0 for k in self.KEYS}
        self.n = 0

    def add(self, est: Obs, tru: Obs) -> None:
        dx, dy = est.x - tru.x, est.y - tru.y
        c, s = math.cos(tru.yaw), math.sin(tru.yaw)
        e = {"pos_m": math.hypot(dx, dy), "lat_m": -s * dx + c * dy, "lon_m": c * dx + s * dy,
             "yaw_deg": math.degrees(wrap(est.yaw - tru.yaw)),
             "vx_mps": est.vx - tru.vx, "vy_mps": est.vy - tru.vy,
             "r_dps": math.degrees(est.yaw_rate - tru.yaw_rate)}
        for k, v in e.items():
            self.s2[k] += v * v
            self.mx[k] = max(self.mx[k], abs(v))
        self.n += 1

    def summary(self) -> dict:
        n = max(1, self.n)
        name = lambda k, w: "{}_{}_{}".format(*k.split("_", 1)[:1], w, k.split("_", 1)[1])  # noqa: E731
        out = {name(k, "rms"): round(math.sqrt(self.s2[k] / n), 4) for k in self.KEYS}
        out.update({name(k, "max"): round(self.mx[k], 4) for k in self.KEYS})
        out["frames"] = self.n
        return out


class FusionEnv:
    """Env wrapper like noise.NoisyEnv: reset / step return the TRUE observation (timer, cone hits), observe(obs)
    the localizer's estimate of the same frame.

    spec: FusionSpec or 'gnss' / 'cones*2' / ...; params: the NOMINAL DynEnv model JSON (geometry, wheel
    radius, the lateral observer's tyres). detector: perception.ConeDetector (the cone scans; with package
    'cones' the localizer gets them after SENSORS['cones_latency_s']); mapping: perception.OnlineMapping of
    the perception course (its mapper gets the same scans, at the estimated pose of the capture time);
    landmarks: CourseLandmarks (package 'cones'; usually the static course fitted from perception).
    slip: the slip ratios the driver sees (slipmeas.SLIP_SOURCES; default: 'measured' without privileged signals,
    else 'game' = the plant's own channel).
    The truth for the emulator comes from the plant: DynEnv's wheel speeds and wheel angles."""

    def __init__(self, env, spec, params: dict | None, seed=0, detector=None, mapping=None,
                 landmarks: CourseLandmarks | None = None, privileged: bool = False, standstill_s: float = 2.0,
                 slip: str | None = None):
        self.env = env
        self.slip = resolve_source(slip, estimated_state=not privileged)
        self.standstill_s = standstill_s
        self.vehicle = env.vehicle
        self.spec = fusion_spec(spec)
        self.geom = Geometry(params, env.vehicle)
        self.rng = np.random.default_rng(seed)
        self.emu = SensorEmulator(self.geom, self.spec, self.rng)
        self.loc = Localizer(self.geom, self.spec, landmarks if self.spec.package == "cones" else None)
        self.detector = detector if detector is not None else (mapping.det if mapping is not None else None)
        self.mapping = mapping
        self.privileged = privileged
        self.pending: list = []
        self.err = ErrStats()
        self.last_cmd = None
        self._last_true = None
        self._seen = None
        self.next_scan = None

    # env interface -------------------------------------------------------------------------------------------
    def reset(self, x: float, y: float, yaw: float) -> Obs:
        o = self.env.reset(x, y, yaw)
        self.emu.reset()
        self.pending, self.next_scan, self.last_cmd = [], None, None
        # the car stands at the start line before the run (the static look, docs/17 10.3): sensor frames at
        # standstill, which calibrate the gyro bias (the run's frame is the start pose)
        n = int(round(self.standstill_s * 60.0))
        t0 = o.t - n / 60.0
        self.loc.reset(t0, o.x, o.y, o.yaw)
        for k in range(n):
            tk = t0 + k / 60.0
            m = self.emu.step(tk, o.x, o.y, o.yaw, 0.0, 0.0, np.zeros(4), 0.0)
            if m["imu"] is not None:
                self.loc.frame(tk, m["imu"], m["omega"], m["delta"], 0.0, 1.0)
        if n == 0:
            self.loc.reset(o.t, o.x, o.y, o.yaw, o.vx, self._vy_ra(o))
        self.loc.stats = {k: 0 for k in self.loc.stats}
        self._push(o)
        return o

    def step(self, cmd) -> Obs:
        self.last_cmd = cmd
        o = self.env.step(cmd)
        self._push(o)
        return o

    def release(self) -> None:
        self.env.release()

    def close(self) -> None:
        getattr(self.env, "close", lambda: None)()

    def observe(self, o: Obs) -> Obs:
        if o is self._last_true and self._seen is not None:
            return self._seen
        return self.loc.to_obs(o, self.privileged, self.slip)

    def summary(self) -> dict:
        return {"fusion": self.spec.label, **self.err.summary(), **{k: v for k, v in self.loc.stats.items() if v},
                "slip": self.slip, "slip_masked": self.loc.slip.stats["masked"],
                "bg_true_dps": round(math.degrees(self.emu.b_gyro), 4),
                "bg_est_dps": round(math.degrees(self.loc.state()["bg"]), 4)}

    # internals -----------------------------------------------------------------------------------------------
    def _vy_ra(self, o: Obs) -> float:
        return o.vy - o.yaw_rate * self.geom.p_ref

    def _truth_wheels(self, o: Obs) -> tuple[np.ndarray, float]:
        s = getattr(self.env, "s", None)
        if s is not None and hasattr(s, "omega"):
            return np.asarray(s.omega[0], float), float(np.mean(s.delta[0, :2]))
        # no plant state: free-rolling wheels from the true velocities (kinematic)
        g = self.geom
        d = (o.steer_meas or 0.0) * self.vehicle.max_wheel_steer_rad
        vy = self._vy_ra(o)
        om = [((o.vx - o.yaw_rate * g.wy[i]) * math.cos(d if i < 2 else 0.0)
               + (vy + o.yaw_rate * g.wx[i]) * math.sin(d if i < 2 else 0.0)) / g.R for i in range(4)]
        return np.array(om), d

    def _push(self, o: Obs) -> None:
        om, d = self._truth_wheels(o)
        m = self.emu.step(o.t, o.x, o.y, o.yaw, o.vx, self._vy_ra(o), om, d)
        cmd = self.last_cmd
        if m["imu"] is not None:
            self.loc.frame(o.t, m["imu"], m["omega"], m["delta"], cmd.throttle if cmd else 0.0,
                           cmd.brake if cmd else 1.0)
        else:
            self.loc.reset(o.t, o.x, o.y, o.yaw, o.vx, self._vy_ra(o))
        for tm, z in m["gnss"]:
            self.pending.append((tm + SENSORS["gnss_latency_s"], "gnss", tm, z))
        if self.detector is not None and (self.next_scan is None or o.t >= self.next_scan - 1e-9):
            self.next_scan = o.t + 1.0 / self.detector.cfg.hz
            det, lab = self.detector.detect(o.x, o.y, o.yaw)
            if self.mapping is not None:        # the perception course's map, at the estimated pose
                self.mapping.mapper.add(det, lab, self.loc.pose_at(o.t) or (o.x, o.y, o.yaw))
            if self.spec.package == "cones":
                self.pending.append((o.t + SENSORS["cones_latency_s"], "scan", o.t, det))
        due = [p for p in self.pending if p[0] <= o.t + 1e-9]
        if due:
            self.pending = [p for p in self.pending if p[0] > o.t + 1e-9]
            for _, kind, tm, z in sorted(due, key=lambda p: p[2]):
                if kind == "gnss":
                    self.loc.add_gnss(tm, z)
                else:
                    self.loc.add_scan(tm, z)
        seen = self.loc.to_obs(o, self.privileged, self.slip)
        self.err.add(seen, o)
        self._last_true, self._seen = o, seen


# ----------------------------------------------------------------------------------------------- open loop
def replay_arrays(d: dict, spec: FusionSpec, params: dict | None, seed: int = 0, idx: np.ndarray | None = None,
                  landmarks: CourseLandmarks | None = None, scans=None, radius_scale: float = 1.0) -> dict:
    """Run the localizer over recorded frames (dynfit.prepare-style arrays: t, x, y, yaw, vx, vy, r,
    w_angular_velocity_radps, w_steering_angle_rad, throttle, brake), frames idx (one continuous stretch).
    scans: optional [(t, det_xy base_link[, covariance])] cone scans (package cones). Returns the per-frame
    errors."""
    geom = Geometry(params, radius_scale=radius_scale)
    rng = np.random.default_rng(seed)
    emu = SensorEmulator(geom, spec, rng)
    loc = Localizer(geom, spec, landmarks)
    idx = np.arange(len(d["t"])) if idx is None else np.asarray(idx)
    t = d["t"][idx]
    vy_ra = d["vy"][idx] - d["r"][idx] * geom.p_ref
    om = np.nan_to_num(d["w_angular_velocity_radps"][idx])
    dl = np.nan_to_num(0.5 * (d["w_steering_angle_rad"][idx, 0] + d["w_steering_angle_rad"][idx, 1]))
    thr, brk = d["throttle"][idx], d["brake"][idx]
    pending = []
    sc = list(scans or [])
    si = 0
    rows = []
    for k in range(len(idx)):
        it = ((d["acc"][idx[k], 0], d["acc"][idx[k], 1], d["omega_base"][idx[k], 2])
              if "acc" in d and "omega_base" in d else None)
        m = emu.step(t[k], d["x"][idx[k]], d["y"][idx[k]], d["yaw"][idx[k]], d["vx"][idx[k]], vy_ra[k], om[k], dl[k],
                     imu_truth=it)
        if k == 0 or m["imu"] is None:
            loc.reset(t[k], d["x"][idx[k]], d["y"][idx[k]], d["yaw"][idx[k]], d["vx"][idx[k]], vy_ra[k])
        else:
            loc.frame(t[k], m["imu"], m["omega"], m["delta"], thr[k], brk[k])
        for tm, z in m["gnss"]:
            pending.append((tm + SENSORS["gnss_latency_s"], "gnss", tm, z))
        while si < len(sc) and sc[si][0] <= t[k] + 1e-6:
            pending.append((sc[si][0] + SENSORS["cones_latency_s"], "scan", sc[si][0], tuple(sc[si][1:])))
            si += 1
        for p in sorted([p for p in pending if p[0] <= t[k] + 1e-9], key=lambda p: p[2]):
            if p[1] == "gnss":
                loc.add_gnss(p[2], p[3])
            else:
                loc.add_scan(p[2], *p[3])
        pending = [p for p in pending if p[0] > t[k] + 1e-9]
        s = loc.state()
        rows.append((t[k] - t[0], s["x"] - d["x"][idx[k]], s["y"] - d["y"][idx[k]],
                     wrap(s["yaw"] - d["yaw"][idx[k]]), s["u"] - d["vx"][idx[k]], s["v"] - vy_ra[k],
                     s["r"] - d["r"][idx[k]], d["vx"][idx[k]], d["yaw"][idx[k]]))
    a = np.array(rows)
    c, sn = np.cos(a[:, 8]), np.sin(a[:, 8])
    return {"t": a[:, 0], "ex": a[:, 1], "ey": a[:, 2], "eyaw": a[:, 3], "evx": a[:, 4], "evy": a[:, 5],
            "er": a[:, 6], "v": a[:, 7], "elat": -sn * a[:, 1] + c * a[:, 2], "elon": c * a[:, 1] + sn * a[:, 2],
            "stats": dict(loc.stats)}


def err_summary(e: dict, mask: np.ndarray | None = None) -> dict:
    m = np.ones(len(e["t"]), bool) if mask is None else mask
    if not m.any():
        return {}
    pos = np.hypot(e["ex"][m], e["ey"][m])
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))  # noqa: E731
    return {"pos_rms_m": round(rms(pos), 4), "pos_max_m": round(float(pos.max()), 4),
            "lat_rms_m": round(rms(e["elat"][m]), 4), "lat_max_m": round(float(np.abs(e["elat"][m]).max()), 4),
            "lon_rms_m": round(rms(e["elon"][m]), 4),
            "yaw_rms_deg": round(math.degrees(rms(e["eyaw"][m])), 4),
            "vx_rms_mps": round(rms(e["evx"][m]), 4), "vy_rms_mps": round(rms(e["evy"][m]), 4),
            "r_rms_dps": round(math.degrees(rms(e["er"][m])), 4), "pos_end_m": round(float(pos[-1]), 4),
            "frames": int(m.sum())}


# ----------------------------------------------------------------------------------------------- ROS node
def node_main(a) -> int:
    """The localizer in the ROS graph: sensors emulated from the GT odometry + /ac/wheels/state (+ pedals from
    /ac/vehicle/state), cone scans from a ConeArray topic and the course from /ac/perception/course (package
    cones); publishes nav_msgs/Odometry on --out in the GT odometry's frame and convention. A jump of the GT pose
    (teleport) or a course reset command restarts the run frame at the current pose."""
    import time
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from nav_msgs.msg import Odometry
    from ac_msgs.msg import ConeArray, VehicleState, WheelState

    if a.below_normal:
        from lowprio import below_normal
        below_normal()
    spec = fusion_spec(f"{a.package}*{a.noise:g}")
    params = _est_params(a.est_model)
    geom = Geometry(params, radius_scale=wheel_cal(a.wheel_cal))
    emu = SensorEmulator(geom, spec, np.random.default_rng(a.seed))
    loc = Localizer(geom, spec)
    rclpy.init()
    node = rclpy.create_node("localization")
    rel = QoSProfile(depth=600, reliability=ReliabilityPolicy.RELIABLE)     # 10 s of frames: none lost under load
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(Odometry, a.out, rel)
    st = {"wheels": {}, "vs": None, "pending": [], "episode": None, "course_seq": None, "frames": 0, "resets": 0,
          "proc_ms": [], "err": ErrStats(), "last_gt": None, "skipped": 0, "last_wall": None, "gaps": 0,
          "imu": {}, "imu_missing": 0, "odom": {}, "newest": -math.inf}
    wait_s = a.wait_ms * 1e-3

    def keep(buf: dict, k: float, v) -> None:
        buf[k] = v
        while len(buf) > 120:
            buf.pop(next(iter(buf)))
        st["newest"] = max(st["newest"], k)

    def t_of(h):
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    def yaw_of(q):
        return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    def restart(t, x, y, yaw, vx, vy_ra):
        emu.reset()
        loc.reset(t, x, y, yaw, vx, vy_ra)
        st["pending"] = []
        st["resets"] += 1

    # every input is buffered by its header stamp and consumed in stamp order: a frame is processed once its
    # wheel speeds and IMU sample are in, or once any input is wait_ms newer (then with what is there). The
    # relay publishes odometry, wheels and vehicle state per frame in no fixed order; a car's sensors come at
    # their own rates with their own stamps. The IMU is always a measured body motion (the simulator's, here
    # /ac/vehicle/state), never a pose difference.
    def on_wheels(m):
        keep(st["wheels"], round(t_of(m.header), 4),
             (np.array(m.angular_velocity_radps, float),
              0.5 * (float(m.steering_angle_rad[0]) + float(m.steering_angle_rad[1]))))
        drain()

    def on_vs(m):
        st["vs"] = (float(m.throttle_applied), float(m.brake_applied))
        a3, w3 = m.acceleration_base_mps2, m.angular_velocity_base_radps
        keep(st["imu"], round(t_of(m.header), 4), (float(a3[0]), float(a3[1]), float(w3[2])))
        drain()

    def on_odom(m):
        st["last_wall"] = time.monotonic()
        keep(st["odom"], round(t_of(m.header), 4), m)
        drain()

    def drain():
        od = st["odom"]
        while od:
            k = min(od)
            if not ((k in st["wheels"] and k in st["imu"]) or st["newest"] > k + wait_s):
                return
            process(od.pop(k))

    def process(m):
        t1 = time.perf_counter()
        t = t_of(m.header)
        wk = st["wheels"].get(round(t, 4))
        if wk is None:          # the wheel message of this frame has not arrived: use the newest
            if not st["wheels"]:
                st["skipped"] += 1
                return
            wk = st["wheels"][next(reversed(st["wheels"]))]
        p, tw = m.pose.pose, m.twist.twist
        x, y, yaw = p.position.x, p.position.y, yaw_of(p.orientation)
        vx, vy_ra = tw.linear.x, tw.linear.y - tw.angular.z * geom.p_ref
        lg = st["last_gt"]
        # a new run frame only at a teleport (the car moved further than it can drive) or a restarted clock;
        # a gap in the input (frames lost under load) is bridged by the filter, never by the truth
        jump = (lg is None or t <= lg[0]
                or math.hypot(x - lg[1], y - lg[2]) > 1.0 + 1.5 * max(abs(vx), abs(lg[3])) * (t - lg[0]))
        st["last_gt"] = (t, x, y, vx)
        if jump or not loc.ready:
            restart(t, x, y, yaw, vx, vy_ra)
            emu.step(t, x, y, yaw, vx, vy_ra, wk[0], wk[1])
        else:
            it = st["imu"].get(round(t, 4))
            meas = emu.step(t, x, y, yaw, vx, vy_ra, wk[0], wk[1], imu_truth=it)
            thr, brk = st["vs"] or (0.0, 0.0)
            if it is None:                      # no IMU sample of this frame: the estimate holds
                st["imu_missing"] += 1
            elif meas["imu"] is None:           # a gap in the input: the estimate holds until the next frame
                st["gaps"] += 1
            else:
                loc.frame(t, meas["imu"], meas["omega"], meas["delta"], thr, brk)
                for tm, z in meas["gnss"]:
                    st["pending"].append((tm + SENSORS["gnss_latency_s"], "gnss", tm, z))
        due = sorted([q for q in st["pending"] if q[0] <= t + 1e-9], key=lambda q: q[2])
        st["pending"] = [q for q in st["pending"] if q[0] > t + 1e-9]
        for _, kind, tm, z in due:
            if kind == "gnss":
                loc.add_gnss(tm, z)
            else:
                loc.add_scan(tm, *z)
        s = loc.state()
        out = Odometry()
        out.header.stamp = m.header.stamp
        out.header.frame_id = m.header.frame_id
        out.child_frame_id = m.child_frame_id
        out.pose.pose.position.x, out.pose.pose.position.y = s["x"], s["y"]
        out.pose.pose.position.z = p.position.z
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = math.sin(0.5 * s["yaw"]), math.cos(0.5 * s["yaw"])
        out.twist.twist.linear.x = s["u"]
        out.twist.twist.linear.y = s["v"] + s["r"] * geom.p_ref
        out.twist.twist.angular.z = s["r"]
        f = loc.frames[-1]
        cov = [0.0] * 36
        cov[0], cov[1], cov[6], cov[7] = f.P[IX, IX], f.P[IX, IY], f.P[IY, IX], f.P[IY, IY]
        cov[35] = f.P[IPSI, IPSI]
        out.pose.covariance = cov
        tcov = [0.0] * 36                       # body velocities (u, v): traction control's slip margin
        tcov[0], tcov[1], tcov[6], tcov[7] = f.P[IU, IU], f.P[IU, IV], f.P[IV, IU], f.P[IV, IV]
        out.twist.covariance = tcov
        pub.publish(out)
        st["frames"] += 1
        tru = Obs(t=t, x=x, y=y, yaw=yaw, vx=vx, vy=tw.linear.y, yaw_rate=tw.angular.z)
        if not jump and abs(vx) > 0.5:
            st["err"].add(Obs(t=t, x=s["x"], y=s["y"], yaw=s["yaw"], vx=s["u"], vy=out.twist.twist.linear.y,
                              yaw_rate=s["r"]), tru)
        if a.dump:
            st.setdefault("dump", []).append((t, s["x"], s["y"], s["yaw"], s["u"], out.twist.twist.linear.y, s["r"],
                                               x, y, yaw, vx, tw.linear.y, tw.angular.z, math.sqrt(max(tcov[7], 0.0))))
        st["proc_ms"].append((time.perf_counter() - t1) * 1e3)

    def on_cones(m):
        if spec.package != "cones":
            return
        xy = np.array([[c.position.x, c.position.y] for c in m.cones], float).reshape(-1, 2)
        # the detector's covariance of each cone (all zero: it gives none, SENSORS['cone_sigma'] by range)
        cov = np.array([c.covariance_xy for c in m.cones], float).reshape(-1, 2, 2)
        cov = cov if len(cov) and np.all(cov[:, 0, 0] > 0.0) and np.all(cov[:, 1, 1] > 0.0) else None
        tm = t_of(m.header)
        # already late by the detector's own latency: apply at once if the filter has passed the capture time
        st["pending"].append((tm, "scan", tm, (xy, cov)))

    from perception_course import course_messages, msg_to_command, msg_to_payload
    M, transport = course_messages(a.transport)

    def on_course(m):
        if M is not None:
            c = msg_to_payload(m)
        else:
            try:
                c = json.loads(m.data)
            except ValueError:
                return
        if c.get("geo") and (a.follow_refits or c.get("episode") != st["episode"]):
            loc.set_landmarks(CourseLandmarks.from_geo(c["geo"]))
            st["episode"], st["course_seq"] = c.get("episode"), c.get("seq")
            node.get_logger().info(f"landmarks: episode {c.get('episode')} seq {c.get('seq')} ({c['geo']['kind']})")

    def on_cmd(m):
        if M is not None:
            c = msg_to_command(m)
        else:
            try:
                c = json.loads(m.data)
            except ValueError:
                return
        if c.get("cmd") == "reset":         # a new run at the start: the landmarks of the old one are void
            loc.set_landmarks(None)
            st["episode"] = None

    node.create_subscription(Odometry, a.odom, on_odom, rel)
    node.create_subscription(WheelState, a.wheels, on_wheels, rel)
    node.create_subscription(VehicleState, a.vehicle_state, on_vs, rel)
    node.create_subscription(ConeArray, a.cones, on_cones,             # best effort: also the relay's sensor QoS
                             QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT))
    node.create_subscription(M.CourseEstimate if M else String, a.course, on_course, latched)
    node.create_subscription(M.CourseCommand if M else String, a.course + "_cmd", on_cmd,
                             QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE))
    import os
    node.get_logger().info(f"localization {spec.label}: {a.odom} -> {a.out} "
                           f"(course topics {transport}, ROS_DOMAIN_ID {os.environ.get('ROS_DOMAIN_ID', '0')})")
    t_end = time.monotonic() + a.seconds if a.seconds > 0 else math.inf
    try:
        while rclpy.ok() and time.monotonic() < t_end:
            rclpy.spin_once(node, timeout_sec=0.05)
            lw = st["last_wall"]
            if a.idle_exit > 0 and lw is not None and time.monotonic() - lw > a.idle_exit:
                break                       # the input stream has ended (a replay, a test feed)
    except KeyboardInterrupt:
        pass
    finally:
        pm = st["proc_ms"]
        summ = {"package": spec.label, "domain": os.environ.get("ROS_DOMAIN_ID", "0"), "frames": st["frames"], "resets": st["resets"], "skipped": st["skipped"],
                "gaps": st["gaps"], "imu_missing": st["imu_missing"],
                "err_vs_gt": st["err"].summary(), "stats": loc.stats,
                "proc_ms_p50": round(float(np.median(pm)), 3) if pm else None,
                "proc_ms_p99": round(float(np.percentile(pm, 99)), 3) if pm else None}
        print(json.dumps(summ), flush=True)
        if a.summary:
            Path(a.summary).write_text(json.dumps(summ, indent=1), encoding="utf-8")
        if a.dump and st.get("dump"):
            np.savez_compressed(a.dump, frames=np.array(st["dump"], float),
                                cols=np.array(["t", "x", "y", "yaw", "vx", "vy", "r", "gx", "gy", "gyaw", "gvx", "gvy",
                                               "gr", "vy_sd"]))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


# ----------------------------------------------------------------------------------------------- CLI
def replay_main(a) -> int:
    import dynfit as F
    params = _est_params(a.est_model)
    datas = F.load_data(a.npz)
    out = {}
    for pkg in a.package.split(","):
        spec = fusion_spec(f"{pkg}*{a.noise:g}")
        rows = []
        for d in datas:
            for sgi, kind in enumerate(d["seg_kind"]):
                idx = np.nonzero(d["seg"] == sgi)[0]
                if len(idx) < 60 or (a.kind and kind != a.kind):
                    continue
                e = replay_arrays(d, spec, params, seed=a.seed + sgi, idx=idx, radius_scale=wheel_cal(a.wheel_cal))
                rows.append({"src": d["src"], "seg": sgi, "kind": kind, "dur_s": round(float(e["t"][-1]), 2),
                             **err_summary(e, e["v"] > 1.0)})
        out[spec.label] = rows
        if rows:
            keys = [k for k in rows[0] if k.endswith(("_rms_m", "_rms_deg", "_rms_mps", "_rms_dps", "_end_m"))]
            agg = {k: round(float(np.sqrt(np.mean([r[k] ** 2 for r in rows if k in r]))), 4) for k in keys}
            print(f"{spec.label}: {len(rows)} segments, RMS over segments {agg}")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


def calibrate_radius(ds: list[dict], params: dict) -> dict:
    """Effective rolling radius from a calibration drive with a reference speed (GNSS / a measured distance;
    here the recorded ground truth): median of vx / (omega R_nominal) over steady straight driving (|ax| < 0.3,
    |r| < 0.05, vx > 3), all wheels. Returns {'radius_scale', 'n', 'iqr'}."""
    R = Geometry(params).R
    vals = []
    for d in ds:
        t, vx, r = d["t"], d["vx"], d["r"]
        om = np.nan_to_num(d["w_angular_velocity_radps"])
        ax = np.gradient(vx, t)
        ok = (np.abs(np.gradient(t)) < 0.03) & (vx > 3.0) & (np.abs(ax) < 0.3) & (np.abs(r) < 0.05)
        if "seg" in d:
            ok &= d["seg"] >= 0
        w = om[ok] * R
        vals.append((vx[ok, None] / np.where(np.abs(w) > 1e-3, w, np.nan)).ravel())
    v = np.concatenate(vals) if vals else np.zeros(0)
    v = v[np.isfinite(v)]
    if len(v) < 100:
        raise ValueError(f"too few steady straight frames for a radius calibration ({len(v)})")
    q1, q3 = np.percentile(v, [25, 75])
    return {"radius_scale": float(np.median(v)), "n": int(len(v)), "iqr": float(q3 - q1)}


def _est_params(spec: str) -> dict | None:
    """--est-model: a DynEnv model JSON, 'default' (dynenv.default_params, the synthetic car) or '' (none)."""
    from dynenv import default_params as dyn_defaults, load_params
    if spec == "default":
        return dyn_defaults()
    return load_params(spec) if spec else None


def wheel_cal(path: str) -> float:
    """radius_scale of a calibrate_radius JSON (1.0 without one)."""
    return float(json.loads(Path(path).read_text())["radius_scale"]) if path else 1.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="open-loop errors on prepared recordings (bagdata.py npz)")
    r.add_argument("--npz", nargs="+", required=True)
    r.add_argument("--package", default="gnss,dr")
    r.add_argument("--noise", type=float, default=1.0)
    r.add_argument("--kind", default="", help="only segments of this dynfit kind (launch, skidpad, maneuver)")
    r.add_argument("--est-model", default="")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", default="")
    r.add_argument("--wheel-cal", default="", help="calibrate's JSON (effective rolling radius)")
    c = sub.add_parser("calibrate", help="effective rolling radius from recordings with a reference speed")
    c.add_argument("--npz", nargs="+", required=True)
    c.add_argument("--est-model", required=True)
    c.add_argument("--out", required=True)
    n = sub.add_parser("node", help="ROS node: publishes the estimate on --out")
    n.add_argument("--package", choices=PACKAGES, default="cones")
    n.add_argument("--noise", type=float, default=1.0)
    n.add_argument("--est-model", default="", help="nominal DynEnv model JSON (geometry, wheel radius, tyres), or 'default' (the synthetic car)")
    n.add_argument("--odom", default="/ac/ground_truth/ego/odom", help="the truth the sensors are emulated from")
    n.add_argument("--cones", default="/ac/perception/cones")
    n.add_argument("--wheels", default="/ac/wheels/state")
    n.add_argument("--vehicle-state", default="/ac/vehicle/state")
    n.add_argument("--course", default="/ac/perception/course", help="the course estimate (and <course>_cmd)")
    n.add_argument("--transport", default="auto", choices=["auto", "msg", "json"],
                   help="course topics as perception_course.py --transport (auto: ac_msgs CourseEstimate when built)")
    n.add_argument("--out", default=EST_ODOM)
    n.add_argument("--follow-refits", action="store_true", help="landmarks follow every course refit (default: "
                   "the episode's first course only, no map-localization loop)")
    n.add_argument("--seed", type=int, default=0)
    n.add_argument("--seconds", type=float, default=0.0)
    n.add_argument("--summary", default="")
    n.add_argument("--dump", default="", help="per-frame estimate, truth and vy sigma (npz) on exit (diagnostics)")
    n.add_argument("--idle-exit", type=float, default=0.0, help="exit when no GT odometry came for this many s "
                   "(after the first; 0 = never)")
    n.add_argument("--below-normal", action="store_true")
    n.add_argument("--wheel-cal", default="", help="calibrate's JSON (effective rolling radius)")
    n.add_argument("--wait-ms", type=float, default=50.0, help="how long a frame waits for its wheel speeds and "
                   "IMU sample (stamp-ordered buffer)")
    a = ap.parse_args(argv)
    if a.cmd == "calibrate":
        import dynfit
        from dynenv import load_params
        cal = calibrate_radius(dynfit.load_data(a.npz), load_params(a.est_model))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(cal, indent=1))
        print(f"{a.out}: {cal['n']} frames, spread (IQR) {100 * cal['iqr']:.2f} %")
        return 0
    return replay_main(a) if a.cmd == "replay" else node_main(a)


if __name__ == "__main__":
    sys.exit(main())
