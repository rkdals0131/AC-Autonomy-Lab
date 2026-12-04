"""Sensor geometry and a synthetic cone scene for perception work (numpy only).

- Mount / CameraModel: the relay's mount convention (bridge/common/coord_frames.hpp basis_from_rpy_deg: R = Rz(yaw)
  Ry(pitch) Rx(roll) in FLU, pitch + = nose down) and its pinhole model (square pixels, `fov_deg` is the VERTICAL
  field of view, cx = w/2, cy = h/2 as published in camera_info; `pix_center` = -0.5 gives the pixel-centre
  convention where pixel i spans [i - 0.5, i + 0.5]).
- lidar_from_depth: a line-for-line numpy port of bridge/core/depth_lidar.cpp (sample_lidar_from_depth), so recorded
  depth images can be turned into the relay's LiDAR offline and the relay's behaviour can be tested here.
- LidarSpec + emulate_lidar: a more realistic LiDAR from a depth image (any beam table, range noise, dropouts by range,
  beam divergence / mixed pixels, intensity from the RGB image, motion distortion of a spinning sweep). This is the
  prototype of the relay fixes proposed in docs/15_perception.md.
- render_scene: ray-cast depth + RGB of flat ground and FS cones (the trackgen mesh sizes) for tests and for
  detector development without the game.

Frames: base_link FLU (x fwd, y left, z up, origin on the ground under the rear axle); camera link FLU at the mount;
optical frame x right, y down, z forward.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# FS cone shapes as the track generator builds them (tools/trackgen/meshes.py CONE_SIZES, FS rules):
# height, base plate side, body radius at the plate, body radius at the tip
CONE_SHAPES = {"small": (0.325, 0.228, 0.090, 0.018), "large": (0.505, 0.285, 0.115, 0.022)}
PLATE_T = 0.02
CONE_RGB = {"blue": (0.08, 0.25, 0.75), "yellow": (0.95, 0.78, 0.05), "orange": (1.0, 0.42, 0.04),
            "orange_large": (1.0, 0.42, 0.04)}
STRIPE_RGB = {"blue": (0.95, 0.95, 0.95), "yellow": (0.08, 0.08, 0.08), "orange": (0.95, 0.95, 0.95),
              "orange_large": (0.95, 0.95, 0.95)}
STRIPES = {"blue": [(0.45, 0.62)], "yellow": [(0.45, 0.62)], "orange": [(0.45, 0.62)],
           "orange_large": [(0.30, 0.40), (0.55, 0.65)]}     # fractions of the height from the tip


def cone_shape(colour: str) -> tuple[float, float, float, float]:
    return CONE_SHAPES["large" if colour == "orange_large" else "small"]


def cone_radius_at(h: np.ndarray | float, large: bool = False) -> np.ndarray:
    """Body radius of a cone at height h above its base (0 below the plate's top, the plate itself ignored)."""
    H, _, r0, r1 = CONE_SHAPES["large" if large else "small"]
    k = (r0 - r1) / (H - PLATE_T)
    return np.clip(r0 - k * (np.asarray(h, float) - PLATE_T), r1, r0)


# ----------------------------------------------------------------------------------------------- frames
def rot_rpy_deg(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Columns = the mounted frame's fwd, left, up axes in the parent frame (coord_frames.hpp basis_from_rpy_deg)."""
    r, p, y = (math.radians(v) for v in (roll, pitch, yaw))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    fwd = [cy * cp, sy * cp, -sp]
    left = [cy * sp * sr - sy * cr, sy * sp * sr + cy * cr, cp * sr]
    up = [cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr]
    return np.array([fwd, left, up], float).T


def quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw) or 1.0
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass
class Mount:
    """A sensor mount on base_link: p_base = R @ p_sensor + t."""
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def R(self) -> np.ndarray:
        return rot_rpy_deg(*self.rpy_deg)

    @property
    def t(self) -> np.ndarray:
        return np.asarray(self.pos, float)

    def to_base(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(p, float) @ self.R.T + self.t

    def from_base(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p, float) - self.t) @ self.R


@dataclass
class CameraModel:
    width: int = 640
    height: int = 360
    fov_deg: float = 110.0           # vertical, as the relay / GeometryShot use it
    mount: Mount = field(default_factory=Mount)
    pix_center: float = 0.0          # 0: cx = w/2 as camera_info publishes; -0.5: pixel-centre convention
    near_m: float = 0.2
    far_m: float = 60.0

    @property
    def f(self) -> float:
        return 0.5 * self.height / math.tan(0.5 * math.radians(self.fov_deg))

    @property
    def cx(self) -> float:
        return 0.5 * self.width + self.pix_center

    @property
    def cy(self) -> float:
        return 0.5 * self.height + self.pix_center

    @property
    def hfov_deg(self) -> float:
        return 2.0 * math.degrees(math.atan(0.5 * self.width / self.f))

    def scaled(self, k: float) -> "CameraModel":
        """The same camera at k times the resolution (e.g. 0.5 for the half-size JPEG preview)."""
        return CameraModel(int(round(self.width * k)), int(round(self.height * k)), self.fov_deg, self.mount,
                           self.pix_center, self.near_m, self.far_m)

    def project_cam(self, p_flu: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Camera-link FLU points -> (u, v, optical depth z). Points behind the camera get z <= 0."""
        p = np.asarray(p_flu, float).reshape(-1, 3)
        z = p[:, 0]
        zs = np.where(np.abs(z) > 1e-9, z, 1e-9)
        return self.cx + self.f * (-p[:, 1] / zs), self.cy + self.f * (-p[:, 2] / zs), z

    def project_base(self, p_base: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.project_cam(self.mount.from_base(p_base))

    def rays_cam(self) -> np.ndarray:
        """Unit rays (camera FLU) through the pixel centres, shape (h, w, 3). Pixel (i, j) is at u = j, v = i in
        the published convention; the rendered pixel centre is at u = j + 0.5 - (pix_center + 0.5)..., i.e. we
        render with the true D3D centres (j + 0.5 in continuous coordinates where the optical axis is at w/2)."""
        jj, ii = np.meshgrid(np.arange(self.width) + 0.5, np.arange(self.height) + 0.5)
        dy = -(jj - 0.5 * self.width) / self.f
        dz = -(ii - 0.5 * self.height) / self.f
        d = np.stack([np.ones_like(dy), dy, dz], axis=-1)
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


def camera_from_cfg(c: dict) -> CameraModel:
    """A relay preset camera entry (bridge/presets/*.json sensors.cameras[i])."""
    return CameraModel(int(c["width"]), int(c["height"]), float(c["fov_deg"]),
                       Mount(tuple(c["mount_pos_base_m"]), tuple(c.get("mount_rpy_deg", (0, 0, 0)))),
                       near_m=float(c.get("near_m", 0.2)), far_m=float(c.get("far_m", 80.0)))


# ----------------------------------------------------------------------------------------------- relay LiDAR port
@dataclass
class RelayLidarCfg:
    """bridge/core/sensor_synthesizer.hpp LidarMountConfig."""
    rings: int = 16
    min_elev_deg: float = -12.0
    max_elev_deg: float = 8.0
    horiz_fov_deg: float = 110.0
    horiz_samples: int = 320
    min_range_m: float = 0.3
    max_range_m: float = 45.0

    @staticmethod
    def from_cfg(l: dict) -> "RelayLidarCfg":
        return RelayLidarCfg(int(l["rings"]), float(l["min_elev_deg"]), float(l["max_elev_deg"]),
                             float(l["horiz_fov_deg"]), int(l["horiz_samples"]), float(l["min_range_m"]),
                             float(l["max_range_m"]))


def lidar_from_depth(depth: np.ndarray, vfov_deg: float, cfg: RelayLidarCfg, stride: int = 1) -> np.ndarray:
    """numpy port of sample_lidar_from_depth: (N, 5) float array x, y, z, range, ring in the lidar (= source camera
    link) FLU frame, the same points in the same order as the relay publishes."""
    h, w = depth.shape
    fy = 0.5 * h / math.tan(0.5 * math.radians(vfov_deg))
    fx, cx, cy = fy, 0.5 * w, 0.5 * h
    half = 0.5 * math.radians(cfg.horiz_fov_deg)
    rr = np.arange(cfg.rings)
    t_el = rr / (cfg.rings - 1) if cfg.rings > 1 else np.full(1, 0.5)
    el = math.radians(cfg.min_elev_deg) + t_el * (math.radians(cfg.max_elev_deg) - math.radians(cfg.min_elev_deg))
    hh = np.arange(0, cfg.horiz_samples, max(1, stride))
    t_az = hh / (cfg.horiz_samples - 1) if cfg.horiz_samples > 1 else np.full(1, 0.5)
    az = half - t_az * 2.0 * half
    E, A = np.meshgrid(el, az, indexing="ij")
    R = np.broadcast_to(rr[:, None], E.shape)
    dx, dy, dz = np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)
    ok = dx > 1e-3
    u = cx + fx * (-dy / np.where(ok, dx, 1.0))
    v = cy + fy * (-dz / np.where(ok, dx, 1.0))
    ui, vi = _lround(u), _lround(v)
    ok &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    z = np.zeros(E.shape, np.float32)
    z[ok] = depth[vi[ok], ui[ok]]
    ok &= np.isfinite(z) & (z > 0)
    rng = np.where(ok, z / np.where(ok, dx, 1.0), 0.0)
    ok &= (rng >= cfg.min_range_m) & (rng <= cfg.max_range_m)
    out = np.stack([rng * dx, rng * dy, rng * dz, rng, R.astype(float)], axis=-1)[ok]
    return out.astype(np.float32)


def _lround(x: np.ndarray) -> np.ndarray:
    """C++ std::lround: half away from zero."""
    return (np.sign(x) * np.floor(np.abs(x) + 0.5)).astype(np.int64)


# ----------------------------------------------------------------------------------------------- realistic LiDAR
# Beam tables (elevation degrees). Uniform ones are generated; these are typical spinning sensors used in FS.
def uniform_beams(n: int, lo: float, hi: float) -> np.ndarray:
    return np.linspace(lo, hi, n)


LIDAR_MODELS = {
    # name: (elevations, azimuth resolution deg at 10 Hz, range noise sigma m, max range on cones m, h-fov deg)
    "vlp16": (uniform_beams(16, -15.0, 15.0), 0.2, 0.03, 40.0, 360.0),
    "os1_32u": (uniform_beams(32, -22.5, 22.5), 0.35, 0.02, 45.0, 360.0),      # OS1-32 uniform 45 deg
    "os1_64": (uniform_beams(64, -22.5, 22.5), 0.35, 0.02, 45.0, 360.0),
    "os1_128": (uniform_beams(128, -22.5, 22.5), 0.35, 0.02, 45.0, 360.0),
    "os2_128": (uniform_beams(128, -11.25, 11.25), 0.18, 0.025, 120.0, 360.0),  # long range, narrow v-fov
    "hesai_xt32": (uniform_beams(32, -16.0, 15.0), 0.18, 0.01, 60.0, 360.0),
    "relay16": (uniform_beams(16, -12.0, 8.0), 110.0 / 319.0, 0.0, 45.0, 110.0),  # what the relay emits now
}


@dataclass
class LidarSpec:
    elev_deg: np.ndarray
    az_res_deg: float = 0.2
    hfov_deg: float = 360.0
    range_sigma_m: float = 0.02
    range_sigma_per_m: float = 0.0
    min_range_m: float = 0.5
    max_range_m: float = 40.0           # on a cone-like (diffuse, ~0.3-0.5 reflectance) target
    dropout_near: float = 0.01          # random return loss close by ...
    dropout_far: float = 0.3            # ... rising quadratically to this at max_range_m
    divergence_mrad: float = 3.0        # beam footprint; edge returns mix fore/background (mixed pixels)
    rate_hz: float = 10.0
    sweep: bool = True                  # rotating: columns are measured over 1 / rate_hz (motion distortion)

    @staticmethod
    def model(name: str, **kw) -> "LidarSpec":
        el, azr, sig, rmax, hfov = LIDAR_MODELS[name]
        return LidarSpec(np.asarray(el, float), azr, hfov, sig, 0.0, max_range_m=rmax, **kw)


def emulate_lidar(depth: np.ndarray, cam: CameraModel, spec: LidarSpec, rng: np.random.Generator,
                  rgb: np.ndarray | None = None, twist: tuple[float, float, float] | None = None,
                  az_range_deg: tuple[float, float] | None = None) -> np.ndarray:
    """A LiDAR sweep from a depth image (the camera's coverage limits the sweep to its h-fov).
    Returns (N, 7) float32: x, y, z (lidar = camera link FLU), range, ring, intensity (0..1, from the RGB image's
    luminance when given, else NaN: the relay has no intensity), t (s after the sweep's reference time, as a real
    sensor's per-point time field; 0 without a sweep).
    twist = (vx, vy, yaw_rate) of the sensor: a sweep column measured dt after the reference time sees the world from
    where the sensor is then, but is reported in the reference frame (no deskew): motion distortion."""
    h, w = depth.shape
    f, cx, cy = cam.f, 0.5 * w, 0.5 * h
    half_cam = math.atan(0.5 * w / f)
    lo, hi = (-half_cam, half_cam) if az_range_deg is None else tuple(math.radians(a) for a in az_range_deg)
    if spec.hfov_deg < 359.0:
        lo, hi = max(lo, -0.5 * math.radians(spec.hfov_deg)), min(hi, 0.5 * math.radians(spec.hfov_deg))
    az = np.arange(hi, lo, -math.radians(spec.az_res_deg))       # left to right, like a clockwise spinner
    el = np.radians(np.asarray(spec.elev_deg, float))
    E, A = np.meshgrid(el, az, indexing="ij")
    ring = np.broadcast_to(np.arange(len(el))[:, None], E.shape)
    dx, dy, dz = np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)
    u, v = cx + f * (-dy / dx), cy + f * (-dz / dx)
    # beam footprint: sample a small cross of pixels; a return is the nearest surface if most of the footprint
    # hits it, otherwise a mixed range between the near and far surfaces (or nothing)
    rad_px = max(0.0, 0.5 * spec.divergence_mrad * 1e-3 * f)
    offs = [(0.0, 0.0)] if rad_px < 0.5 else [(0.0, 0.0), (rad_px, 0.0), (-rad_px, 0.0), (0.0, rad_px), (0.0, -rad_px)]
    zs = []
    for du, dv in offs:
        ui, vi = np.floor(u + du).astype(int), np.floor(v + dv).astype(int)
        ok = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        z = np.full(E.shape, np.nan)
        z[ok] = depth[vi[ok], ui[ok]]
        z[~(z > 0)] = np.nan
        zs.append(z)
    Z = np.stack(zs)                                      # (k, rings, cols)
    z0 = Z[0]
    zmin, zmax = np.nanmin(np.where(np.isnan(Z), np.inf, Z), axis=0), np.nanmax(np.where(np.isnan(Z), -np.inf, Z), axis=0)
    zmin[~np.isfinite(zmin)] = np.nan
    zmax[~np.isfinite(zmax)] = np.nan
    edge = (zmax - zmin) > 0.3
    near_share = np.nansum(np.abs(Z - zmin) < 0.15, axis=0) / len(offs)
    z_ret = np.where(edge & (near_share >= 0.6), zmin, z0)
    mixed = edge & (near_share > 0.2) & (near_share < 0.6)
    t_mix = rng.random(E.shape)
    z_ret = np.where(mixed, zmin + t_mix * (zmax - zmin), z_ret)
    rng_m = z_ret / dx
    ok = np.isfinite(rng_m) & (rng_m >= spec.min_range_m) & (rng_m <= spec.max_range_m)
    pdrop = spec.dropout_near + (spec.dropout_far - spec.dropout_near) * np.clip(rng_m / spec.max_range_m, 0, 1) ** 2
    ok &= rng.random(E.shape) >= np.nan_to_num(pdrop, nan=1.0)
    sig = spec.range_sigma_m + spec.range_sigma_per_m * np.nan_to_num(rng_m)
    r_meas = rng_m + rng.normal(0.0, 1.0, E.shape) * sig
    P = np.stack([r_meas * dx, r_meas * dy, r_meas * dz], axis=-1)
    if twist is not None and spec.sweep:
        vx, vy, wz = twist
        dt = (az - az[0]) / (2.0 * math.pi) / spec.rate_hz if spec.hfov_deg >= 359.0 else \
            (az[0] - az) / (2.0 * math.pi) / spec.rate_hz
        dt = np.abs(dt)[None, :] * np.ones_like(E)
        t_pt = dt
        # the sensor moved by (vx dt, vy dt) and turned by wz dt: the point (fixed in the world) seen from there
        th = wz * dt
        px, py = P[..., 0] - vx * dt, P[..., 1] - vy * dt
        c, s = np.cos(th), np.sin(th)
        P = np.stack([c * px + s * py, -s * px + c * py, P[..., 2]], axis=-1)
    if not (twist is not None and spec.sweep):
        t_pt = np.zeros(E.shape)
    inten = np.full(E.shape, np.nan)
    if rgb is not None:
        ui, vi = np.clip(np.floor(u).astype(int), 0, w - 1), np.clip(np.floor(v).astype(int), 0, h - 1)
        lum = rgb[vi, ui].astype(float) @ np.array([0.299, 0.587, 0.114]) / 255.0
        inten = np.clip(lum, 0, 1)
    out = np.concatenate([P, r_meas[..., None], ring[..., None].astype(float), inten[..., None], t_pt[..., None]],
                         axis=-1)[ok]
    return out.astype(np.float32)


# ----------------------------------------------------------------------------------------------- synthetic scene
@dataclass
class SceneCone:
    x: float
    y: float
    colour: str = "blue"           # blue / yellow / orange / orange_large


def _ray_cone(o: np.ndarray, d: np.ndarray, c: SceneCone) -> tuple[np.ndarray, np.ndarray]:
    """Distance along unit rays d (N, 3) from origin o (3,) to the cone body (frustum) and the hit height.
    inf where missed."""
    H, side, r0, r1 = cone_shape(c.colour)
    k = (r0 - r1) / (H - PLATE_T)
    za = PLATE_T + r0 / k
    ox, oy, dz_ = o[0] - c.x, o[1] - c.y, za - o[2]
    ux, uy, uz = d[:, 0], d[:, 1], d[:, 2]
    A = ux * ux + uy * uy - k * k * uz * uz
    B = 2.0 * (ox * ux + oy * uy + k * k * dz_ * uz)
    C = ox * ox + oy * oy - k * k * dz_ * dz_
    disc = B * B - 4 * A * C
    s_best = np.full(len(d), np.inf)
    ok = disc >= 0
    sq = np.sqrt(np.where(ok, disc, 0.0))
    As = np.where(np.abs(A) > 1e-12, A, 1e-12)
    for s in ((-B - sq) / (2 * As), (-B + sq) / (2 * As)):
        z = o[2] + s * uz
        hit = ok & (s > 1e-6) & (z >= 0.0) & (z <= H) & (s < s_best)
        s_best = np.where(hit, s, s_best)
    # base plate: a box side x side x PLATE_T (top and sides; approximated by its top face and a vertical slab)
    hs = 0.5 * side
    with np.errstate(divide="ignore", invalid="ignore"):
        s_top = (PLATE_T - o[2]) / uz
        px, py = ox + s_top * ux, oy + s_top * uy
        hit = (s_top > 0) & (np.abs(px) <= hs) & (np.abs(py) <= hs) & (s_top < s_best)
    s_best = np.where(hit, s_top, s_best)
    return s_best, o[2] + s_best * uz


def render_scene(cam: CameraModel, cones: list[SceneCone], pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 ground_rgb=(0.36, 0.36, 0.38), sky_rgb=(0.55, 0.7, 0.9), sun=(0.4, -0.3, 0.85),
                 ground_z: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Depth (optical z, 0 = no hit, as the relay's linearised depth), RGB uint8 and the per-pixel cone index (-1 =
    none) of a flat ground with cones, seen by `cam` on a car at world pose (x, y, yaw). Cones in world coordinates."""
    x0, y0, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    loc = []
    for k in cones:                                   # cones into base_link
        dx, dy = k.x - x0, k.y - y0
        loc.append(SceneCone(c * dx + s * dy, -s * dx + c * dy, k.colour))
    d_cam = cam.rays_cam().reshape(-1, 3)
    R, o = cam.mount.R, cam.mount.t
    d = d_cam @ R.T                                   # rays in base_link
    n = len(d)
    best = np.full(n, np.inf)
    idx = np.full(n, -1)
    hz = np.zeros(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_g = (ground_z - o[2]) / d[:, 2]
    s_g = np.where(s_g > 0, s_g, np.inf)
    best = np.minimum(best, s_g)
    fwd = R[:, 0]
    for i, kc in enumerate(loc):
        rel = np.array([kc.x, kc.y, 0.0]) - o
        dist = float(np.linalg.norm(rel))
        if dist > cam.far_m + 1.0 or rel @ fwd < -1.0:
            continue
        sel = np.nonzero((d @ rel) > dist * math.cos(min(math.pi / 2, 0.75 + math.atan2(0.6, max(dist, 0.1)))))[0]
        if not len(sel):
            continue
        sh, zh = _ray_cone(o, d[sel], kc)
        better = sh < best[sel]
        best[sel[better]] = sh[better]
        idx[sel[better]] = i
        hz[sel[better]] = zh[better]
    z_opt = best * d_cam[:, 0]
    depth = np.where(np.isfinite(best) & (z_opt >= cam.near_m) & (z_opt <= cam.far_m), z_opt, 0.0)
    # colours
    sunv = np.asarray(sun, float) / np.linalg.norm(sun)
    rgb = np.tile(np.asarray(sky_rgb, float), (n, 1))
    g = np.isfinite(best) & (idx < 0)
    rgb[g] = np.asarray(ground_rgb) * (0.75 + 0.25 * sunv[2])
    for i, kc in enumerate(loc):
        m = idx == i
        if not m.any():
            continue
        H = cone_shape(kc.colour)[0]
        frac_from_tip = 1.0 - hz[m] / H
        col = np.tile(np.asarray(CONE_RGB[kc.colour], float), (int(m.sum()), 1))
        for a, b in STRIPES[kc.colour]:
            sm = (frac_from_tip >= a) & (frac_from_tip <= b)
            col[sm] = STRIPE_RGB[kc.colour]
        p = o + best[m, None] * d[m]
        nrm = np.stack([p[:, 0] - kc.x, p[:, 1] - kc.y, np.full(len(p), 0.25)], axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        shade = 0.55 + 0.45 * np.clip(nrm @ sunv, 0, 1)
        rgb[m] = col * shade[:, None]
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8).reshape(cam.height, cam.width, 3)
    return depth.reshape(cam.height, cam.width).astype(np.float32), img, idx.reshape(cam.height, cam.width)


def skidpad_scene(rng: np.random.Generator | None = None, pos_sigma: float = 0.0) -> list[SceneCone]:
    """FS skidpad cones (rule dimensions), crossing at the origin, driving direction +x, plus the entry lane."""
    out = []
    for side, cy in (("right", -9.125), ("left", 9.125)):
        for r, n, col in ((7.625, 16, "blue" if side == "right" else "yellow"),
                          (10.625, 13, "yellow" if side == "right" else "blue")):
            for k in range(n):
                a = 2 * math.pi * k / n
                out.append(SceneCone(r * math.cos(a), cy + r * math.sin(a), col))
    for xg in (-1.5, 1.5):
        out.append(SceneCone(xg, 1.5, "orange_large"))
        out.append(SceneCone(xg, -1.5, "orange_large"))
    for xe in np.arange(-15.0, -3.0, 3.0):
        out.append(SceneCone(float(xe), 1.5, "orange"))
        out.append(SceneCone(float(xe), -1.5, "orange"))
    if rng is not None and pos_sigma > 0:
        out = [SceneCone(c.x + rng.normal(0, pos_sigma), c.y + rng.normal(0, pos_sigma), c.colour) for c in out]
    return out


def accel_scene(length: float = 75.0, half_w: float = 1.5, spacing: float = 5.0) -> list[SceneCone]:
    out = []
    for x in np.arange(0.0, length + 0.1, spacing):
        out.append(SceneCone(float(x), half_w, "yellow"))
        out.append(SceneCone(float(x), -half_w, "blue"))
    for x in (0.0, length):
        for y in (half_w + 0.5, -half_w - 0.5):
            out.append(SceneCone(float(x), y, "orange_large"))
    return out


# ----------------------------------------------------------------------------------------------- rotating sweep
@dataclass
class RotatingSpec:
    """A rotating column LiDAR (the relay's lidar20 model, docs/17 section 11): columns_per_rev columns per
    revolution of period_s, column c at time c * period_s / columns_per_rev after the revolution start and azimuth
    180 - c * 360 / columns_per_rev deg (clockwise from above), rings uniform in [min_elev_deg, max_elev_deg]
    (ring 0 lowest); only azimuths in [az_min_deg, az_max_deg] are emitted."""
    rings: int = 32
    min_elev_deg: float = -22.5
    max_elev_deg: float = 0.0
    columns_per_rev: int = 1024
    period_s: float = 0.05
    az_min_deg: float = -90.0
    az_max_deg: float = 90.0
    min_range_m: float = 0.3
    max_range_m: float = 60.0

    def columns(self) -> tuple[np.ndarray, np.ndarray]:
        c = np.arange(self.columns_per_rev)
        az = (180.0 - 360.0 * c / self.columns_per_rev + 180.0) % 360.0 - 180.0
        az = np.where(az <= -180.0, az + 360.0, az)
        keep = (az >= self.az_min_deg - 1e-9) & (az <= self.az_max_deg + 1e-9)
        return c[keep], az[keep]

    def elevations(self) -> np.ndarray:
        return np.linspace(self.min_elev_deg, self.max_elev_deg, self.rings)


def _ray_cone_multi(o: np.ndarray, d: np.ndarray, c: SceneCone) -> np.ndarray:
    """_ray_cone with one origin per ray: distance along unit rays d (N, 3) from origins o (N, 3), inf if missed."""
    H, side, r0, r1 = cone_shape(c.colour)
    k = (r0 - r1) / (H - PLATE_T)
    za = PLATE_T + r0 / k
    ox, oy, dz_ = o[:, 0] - c.x, o[:, 1] - c.y, za - o[:, 2]
    ux, uy, uz = d[:, 0], d[:, 1], d[:, 2]
    A = ux * ux + uy * uy - k * k * uz * uz
    B = 2.0 * (ox * ux + oy * uy + k * k * dz_ * uz)
    C = ox * ox + oy * oy - k * k * dz_ * dz_
    disc = B * B - 4 * A * C
    s_best = np.full(len(d), np.inf)
    ok = disc >= 0
    sq = np.sqrt(np.where(ok, disc, 0.0))
    As = np.where(np.abs(A) > 1e-12, A, 1e-12)
    for s in ((-B - sq) / (2 * As), (-B + sq) / (2 * As)):
        z = o[:, 2] + s * uz
        hit = ok & (s > 1e-6) & (z >= 0.0) & (z <= H) & (s < s_best)
        s_best = np.where(hit, s, s_best)
    hs = 0.5 * side
    with np.errstate(divide="ignore", invalid="ignore"):
        s_top = (PLATE_T - o[:, 2]) / uz
        px, py = ox + s_top * ux, oy + s_top * uy
        hit = (s_top > 0) & (np.abs(px) <= hs) & (np.abs(py) <= hs) & (s_top < s_best)
    return np.where(hit, s_top, s_best)


def rotating_sweep(cones: list[SceneCone], pose_at, t_rev: float, mount: Mount, spec: RotatingSpec | None = None,
                   ground_z: float = 0.0) -> np.ndarray:
    """One revolution of an ideal rotating LiDAR on a moving car: every column ray-cast from the sensor pose of its
    own time (flat ground + cone bodies, world coordinates). pose_at(t) -> (x, y, yaw) of base_link (arrays ok).
    Returns (N, 7) float32 as perception_data.cloud_to_array: x, y, z (LiDAR frame at the column time), range,
    ring, intensity NaN, time (s after t_rev), column-major."""
    spec = spec or RotatingSpec()
    cols, az = spec.columns()
    tc = cols * spec.period_s / spec.columns_per_rev
    el = np.radians(spec.elevations())
    A, E = np.meshgrid(np.radians(az), el, indexing="ij")                    # (C, R)
    d_l = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    x, y, yaw = (np.asarray(v, float) for v in pose_at(t_rev + tc))
    nr = len(el)
    cy, sy = np.repeat(np.cos(yaw), nr), np.repeat(np.sin(yaw), nr)
    d_b = d_l @ mount.R.T
    d_w = np.stack([cy * d_b[:, 0] - sy * d_b[:, 1], sy * d_b[:, 0] + cy * d_b[:, 1], d_b[:, 2]], 1)
    mt = mount.t
    o_w = np.stack([np.repeat(x, nr) + cy * mt[0] - sy * mt[1], np.repeat(y, nr) + sy * mt[0] + cy * mt[1],
                    np.full(len(d_w), mt[2])], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        best = np.where(d_w[:, 2] < -1e-9, (ground_z - o_w[:, 2]) / d_w[:, 2], np.inf)
    c0 = o_w.mean(axis=0)
    for c in cones:
        if math.hypot(c.x - c0[0], c.y - c0[1]) > spec.max_range_m + 2.0:
            continue
        best = np.minimum(best, _ray_cone_multi(o_w, d_w, c))
    ok = np.isfinite(best) & (best >= spec.min_range_m) & (best <= spec.max_range_m)
    p = d_l * np.where(ok, best, 0.0)[:, None]
    ring = np.tile(np.arange(nr), len(cols))
    t = np.repeat(tc, nr)
    out = np.column_stack([p, best, ring, np.full(len(p), np.nan), t])[ok]
    return out.astype(np.float32)
