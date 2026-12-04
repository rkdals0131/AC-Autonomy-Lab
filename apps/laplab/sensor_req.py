"""Sensor requirements for the FS events (Acceleration, Skidpad): sweeps of LiDAR and camera parameters through the
existing perception pipeline, and the parametric sight-distance needs (docs/18_sensor_compute_requirements.md).

  pixi run python apps/laplab/sensor_req.py lidar  --out <dir> [--workers 4] [--frames 8] [--only base,vres,...]
  pixi run python apps/laplab/sensor_req.py camera --model <cone_cam.onnx> --ds <ds/*.npz> --out <dir>
  pixi run python apps/laplab/sensor_req.py range  [--spec docs/profiles/fs_spec_example.json]
  pixi run python apps/laplab/sensor_req.py conditions --out <conditions.json>       # for bench.py --conditions

LiDAR (`lidar`): no game and no depth image. `cast_lidar` casts every beam of a LiDAR (any beam table, column
  resolution, h-fov, mount, rate) against flat ground and FS cones (perception_sim cone meshes) by exact ray / cone
  intersection, with the realism of perception_sim.emulate_lidar (range noise, range-dependent dropouts, beam
  footprint -> mixed returns at edges) and a true rotating sweep: each column is measured from where the sensor is at
  that column's time (constant twist), reported in the sensor frame of that moment with a per-point time, as a real
  spinning LiDAR does. The points go through the unchanged perception_lidar.LidarConeDetector (odometry deskew with
  a 2 % speed scale error and 0.01 rad/s yaw-rate noise, as perception_bench). Metrics per config: recall / precision
  per range bin, position error, points per cone, and the detection ranges R90 / R50 (recall >= 0.9 / 0.5 in every
  bin from 4 m out to there).
  Scenes: `field` (cones scattered over 3-60 m, +-55 deg, no mutual occlusion: the sensor's own range law), `accel`
  (the rule-book lane seen from the start line and along the run), `skid` (the skidpad seen from the staging point
  and from the circle).
Camera (`camera`): the camera cone detector (perception_cam, ONNX) on held-out recorded frames, degraded the way a
  cheaper camera would see them: lower angular resolution (down- then up-sampling) and motion blur (horizontal box
  blur). Result: recall vs the cone's pixel height in the degraded camera, which turns into the needed pixels per
  degree for a range (`camera_need`).
Range (`range`): the sight distance each event needs as a function of speed, latency and deceleration (closed-form,
  parametric in the spec), see `sight_need`.
Conditions (`conditions`): bench.py conditions that limit the perception range / h-fov / rate of the shipped
  `lidar` table model, for the closed-loop check of the above (static / online protocol, ghost-aware mapper).

Synthetic scenes have no clutter, no rain / dust and a perfect flat ground: the recall numbers are the sensor's
geometry limit with our detector, precision is optimistic. The camera numbers come from game frames (one track,
one light); real lenses add distortion and noise.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import perception_eval as E  # noqa: E402
import perception_lidar as L  # noqa: E402
import perception_sim as S  # noqa: E402

RANGE_EDGES = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0)
SMALL_CONE_H = S.CONE_SHAPES["small"][0]          # 0.325 m
SELF_BOX = (-0.6, 2.5, 0.8)


# ----------------------------------------------------------------------------------------------- LiDAR config
@dataclass
class LidarCfg:
    """One LiDAR to test. Elevations are in the sensor frame (deg); the mount pitch (+ = nose down) tilts them."""
    name: str
    elev_deg: list
    az_res_deg: float = 0.35
    hfov_deg: float = 360.0
    rate_hz: float = 10.0
    range_sigma_m: float = 0.02
    max_range_m: float = 60.0           # on a cone (diffuse, low reflectance)
    dropout_near: float = 0.02
    dropout_far: float = 0.35
    divergence_mrad: float = 3.0
    mount_x_m: float = 0.5
    mount_z_m: float = 1.0
    pitch_deg: float = 0.0
    deskew: bool = True
    veil_filter: bool = True            # drop mixed returns between a near and a far neighbour (`veiling`)

    @property
    def mount(self) -> S.Mount:
        return S.Mount((self.mount_x_m, 0.0, self.mount_z_m), (0.0, self.pitch_deg, 0.0))

    @property
    def v_res_deg(self) -> float:
        e = np.sort(np.asarray(self.elev_deg, float))
        return float(np.median(np.diff(e))) if len(e) > 1 else 2.0

    def spec(self) -> S.LidarSpec:
        return S.LidarSpec(np.asarray(self.elev_deg, float), self.az_res_deg, self.hfov_deg, self.range_sigma_m,
                           0.0, 0.3, self.max_range_m, self.dropout_near, self.dropout_far, self.divergence_mrad,
                           self.rate_hz, True)

    def detector_cfg(self) -> L.DetectorCfg:
        full = self.hfov_deg >= 359.0
        return L.DetectorCfg(x_min_m=-45.0 if full else 0.5, x_max_m=max(45.0, self.max_range_m + 2.0),
                             y_abs_max_m=max(25.0, self.max_range_m), az_res_deg=self.az_res_deg,
                             el_res_deg=self.v_res_deg, h_min_m=0.06, self_box=SELF_BOX)


def band(v_res: float, lo: float = -15.0, hi: float = 5.0) -> list:
    """Uniform beams every v_res degrees from lo to hi (the band that sees the ground and cones from a car)."""
    n = int(round((hi - lo) / v_res)) + 1
    return list(np.round(np.linspace(lo, hi, n), 4))


# Product-class beam tables are in perception_sim.LIDAR_MODELS (examples; check the datasheet of a real sensor).
BASE = LidarCfg("base", band(0.7), 0.35)


def sweep_configs() -> dict[str, list[LidarCfg]]:
    """One-factor-at-a-time sweeps around BASE (0.7 deg rings in -15..+5 deg, 0.35 deg columns, 10 Hz, 1.0 m mount
    at the main hoop, 2 cm range noise)."""
    g: dict[str, list[LidarCfg]] = {"base": [BASE]}
    g["vres"] = [replace(BASE, name=f"vres {v:g}", elev_deg=band(v)) for v in (2.0, 1.33, 1.0, 0.7, 0.35, 0.18)]
    g["hres"] = [replace(BASE, name=f"hres {a:g}", az_res_deg=a) for a in (0.1, 0.2, 0.35, 0.7, 1.4)]
    g["grid"] = [replace(BASE, name=f"grid v{v:g} h{a:g}", elev_deg=band(v), az_res_deg=a)
                 for v in (2.0, 1.0, 0.35) for a in (0.1, 0.35, 1.4)]
    g["mount"] = [replace(BASE, name=f"mount z{z:g}", mount_x_m=x, mount_z_m=z)
                  for x, z in ((2.0, 0.3), (1.6, 0.6), (0.5, 1.0), (0.5, 1.3))]
    g["pitch"] = [replace(BASE, name=f"pitch {p:+g}", pitch_deg=p) for p in (-2.0, -1.0, 1.0, 2.0)]
    g["noise"] = [replace(BASE, name=f"sigma {s * 100:g}cm", range_sigma_m=s) for s in (0.01, 0.03, 0.05, 0.10)]
    g["maxrange"] = [replace(BASE, name=f"rmax {r:g}", max_range_m=r) for r in (20.0, 30.0, 45.0, 100.0)]
    g["veil"] = [replace(BASE, name=f"no veil filter v{v:g} h{a:g}", elev_deg=band(v), az_res_deg=a, veil_filter=False)
                 for v, a in ((0.7, 0.35), (0.18, 0.35), (0.7, 0.1))]
    g["models"] = [LidarCfg(f"model {n}", list(S.LIDAR_MODELS[n][0]), S.LIDAR_MODELS[n][1],
                            max_range_m=S.LIDAR_MODELS[n][3], range_sigma_m=max(0.01, S.LIDAR_MODELS[n][2]))
                   for n in ("vlp16", "os1_32u", "hesai_xt32", "os1_64", "os1_128", "os2_128")]
    return g


# motion cases for the sweep distortion: (name, scene, speed m/s, yaw rate rad/s)
MOTION = [("accel 30 m/s", "accel", 30.0, 0.0), ("skid 13 m/s", "skid", 13.0, 13.0 / 9.125)]


def motion_configs() -> list[LidarCfg]:
    out = []
    for hz in (5.0, 10.0, 20.0):
        for dsk in (True, False):
            out.append(replace(BASE, name=f"rate {hz:g} Hz{'' if dsk else ' no deskew'}", rate_hz=hz, deskew=dsk))
    return out


# ----------------------------------------------------------------------------------------------- ray casting
def _ray_cone_multi(O: np.ndarray, D: np.ndarray, c: S.SceneCone) -> np.ndarray:
    """perception_sim._ray_cone with one origin per ray: distance along unit rays D (N, 3) from O (N, 3) to the cone
    body and its base plate; inf where missed."""
    H, side, r0, r1 = S.cone_shape(c.colour)
    k = (r0 - r1) / (H - S.PLATE_T)
    za = S.PLATE_T + r0 / k
    ox, oy, dz_ = O[:, 0] - c.x, O[:, 1] - c.y, za - O[:, 2]
    ux, uy, uz = D[:, 0], D[:, 1], D[:, 2]
    A = ux * ux + uy * uy - k * k * uz * uz
    B = 2.0 * (ox * ux + oy * uy + k * k * dz_ * uz)
    C = ox * ox + oy * oy - k * k * dz_ * dz_
    disc = B * B - 4 * A * C
    best = np.full(len(D), np.inf)
    ok = disc >= 0
    sq = np.sqrt(np.where(ok, disc, 0.0))
    As = np.where(np.abs(A) > 1e-12, A, 1e-12)
    for s in ((-B - sq) / (2 * As), (-B + sq) / (2 * As)):
        z = O[:, 2] + s * uz
        hit = ok & (s > 1e-6) & (z >= 0.0) & (z <= H) & (s < best)
        best = np.where(hit, s, best)
    hs = 0.5 * side
    with np.errstate(divide="ignore", invalid="ignore"):
        s_top = (S.PLATE_T - O[:, 2]) / uz
        px, py = ox + s_top * ux, oy + s_top * uy
        hit = (s_top > 0) & (np.abs(px) <= hs) & (np.abs(py) <= hs) & (s_top < best)
    return np.where(hit, s_top, best)


def veiling(r: np.ndarray, gap: float = 0.15) -> np.ndarray:
    """Mixed-return ('veiling') points of an organised scan r (rings, cols), NaN = no return: a range strictly
    between its two neighbours along the ring, more than `gap` from both. A cone hit (both
    neighbours farther) and the ground (smooth) stay. Dense sensors need this: the mixed returns behind a cone's
    edge join its cluster and fail the footprint check (docs/18 §2.1)."""
    out = np.zeros(r.shape, bool)
    for ax in (1,):                         # along the ring only: up a column, ground ranges grow anyway
        if r.shape[ax] < 3:
            continue
        a = np.moveaxis(r, ax, 0)
        lo, mid, hi = a[:-2], a[1:-1], a[2:]
        between = (((mid - lo) > gap) & ((hi - mid) > gap)) | (((lo - mid) > gap) & ((mid - hi) > gap))
        o = np.moveaxis(out, ax, 0)
        o[1:-1] |= between
    return out


def cast_lidar(cfg: LidarCfg, cones: list[S.SceneCone], pose: tuple[float, float, float],
               twist: tuple[float, float, float], rng: np.random.Generator) -> np.ndarray:
    """One sweep of `cfg` on a car at world pose (x, y, yaw) at the sweep's reference time, moving with the base
    twist (vx, vy, yaw rate). Returns (N, 7) float32 like emulate_lidar: x, y, z in the sensor frame of the moment
    each point was measured, range, ring, intensity (NaN), t (s after the reference time)."""
    spec = cfg.spec()
    el = np.radians(np.asarray(spec.elev_deg, float))
    full = spec.hfov_deg >= 359.0
    half = math.pi if full else 0.5 * math.radians(spec.hfov_deg)
    az = np.arange(half, -half, -math.radians(spec.az_res_deg))
    ncol, nring = len(az), len(el)
    t_col = (az[0] - az) / (2.0 * math.pi) / spec.rate_hz              # clockwise spinner, reference at az[0]
    # base pose of every column (constant twist, mid-point integration)
    x0, y0, yaw0 = pose
    vx, vy, wz = twist
    yaw_c = yaw0 + wz * t_col
    ym = yaw0 + 0.5 * wz * t_col
    cm, sm = np.cos(ym), np.sin(ym)
    bx = x0 + (cm * vx - sm * vy) * t_col
    by = y0 + (sm * vx + cm * vy) * t_col
    R = cfg.mount.R
    mt = cfg.mount.t
    cy_, sy_ = np.cos(yaw_c), np.sin(yaw_c)
    ox = bx + cy_ * mt[0] - sy_ * mt[1]
    oy = by + sy_ * mt[0] + cy_ * mt[1]
    # sub-rays of the beam footprint: centre + 4 at +-divergence/2 in elevation and azimuth
    dv = 0.5 * spec.divergence_mrad * 1e-3
    offs = [(0.0, 0.0)] + ([(dv, 0.0), (-dv, 0.0), (0.0, dv), (0.0, -dv)] if dv > 0 else [])
    rng_sub = []
    E_, A_ = np.meshgrid(el, az, indexing="ij")                        # (rings, cols)
    for de, da in offs:
        e, a = E_ + de, A_ + da
        d_s = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], axis=-1)   # sensor frame
        d_b = d_s @ R.T                                                # base frame (mount tilt)
        dxw = cy_[None, :] * d_b[..., 0] - sy_[None, :] * d_b[..., 1]
        dyw = sy_[None, :] * d_b[..., 0] + cy_[None, :] * d_b[..., 1]
        dzw = d_b[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(dzw < -1e-6, -mt[2] / dzw, np.inf)            # ground z = 0
        # cones: only the columns near each cone's bearing
        for c in cones:
            relx, rely = c.x - ox, c.y - oy
            dist = np.hypot(relx, rely)
            if dist.min() > spec.max_range_m + 1.0:
                continue
            bear = np.arctan2(rely, relx) - yaw_c                       # per column, base frame bearing
            dif = np.abs((bear - (A_[0] + da) + math.pi) % (2 * math.pi) - math.pi)
            cols = np.nonzero(dif < np.arctan2(0.4, np.maximum(dist, 0.3)) + 2 * math.radians(spec.az_res_deg))[0]
            if not len(cols):
                continue
            O = np.stack([np.broadcast_to(ox[cols], (nring, len(cols))), np.broadcast_to(oy[cols], (nring, len(cols))),
                          np.full((nring, len(cols)), mt[2])], axis=-1).reshape(-1, 3)
            Dw = np.stack([dxw[:, cols], dyw[:, cols], dzw[:, cols]], axis=-1).reshape(-1, 3)
            sc = _ray_cone_multi(O, Dw, c).reshape(nring, len(cols))
            s[:, cols] = np.minimum(s[:, cols], sc)
        rng_sub.append(s)
    Z = np.stack(rng_sub)                                             # (k, rings, cols) ranges
    z0 = Z[0]
    fin = np.isfinite(Z)
    zmin = np.where(fin.any(0), np.min(np.where(fin, Z, np.inf), axis=0), np.nan)
    zmax = np.where(fin.any(0), np.max(np.where(fin, Z, -np.inf), axis=0), np.nan)
    edge = (zmax - zmin) > 0.3
    near_share = np.sum(np.abs(np.where(fin, Z, np.inf) - zmin) < 0.15, axis=0) / len(offs)
    r_true = np.where(edge & (near_share >= 0.6), zmin, z0)
    mixed = edge & (near_share > 0.2) & (near_share < 0.6)
    r_true = np.where(mixed, zmin + rng.random(z0.shape) * (zmax - zmin), r_true)
    ok = np.isfinite(r_true) & (r_true >= spec.min_range_m) & (r_true <= spec.max_range_m)
    pdrop = spec.dropout_near + (spec.dropout_far - spec.dropout_near) * np.clip(
        np.nan_to_num(r_true, posinf=spec.max_range_m) / spec.max_range_m, 0, 1) ** 2
    ok &= rng.random(z0.shape) >= pdrop
    r_meas = r_true + rng.normal(0.0, 1.0, z0.shape) * spec.range_sigma_m
    if cfg.veil_filter:
        ok &= ~veiling(np.where(ok, r_meas, np.nan))
    r_meas = np.where(ok, r_meas, 0.0)
    P = np.stack([np.cos(E_) * np.cos(A_), np.cos(E_) * np.sin(A_), np.sin(E_)], axis=-1) * r_meas[..., None]
    ring = np.broadcast_to(np.arange(nring)[:, None], z0.shape).astype(float)
    tt = np.broadcast_to(t_col[None, :], z0.shape)
    out = np.concatenate([P, r_meas[..., None], ring[..., None], np.full(z0.shape + (1,), np.nan), tt[..., None]],
                         axis=-1)[ok]
    return out.astype(np.float32)


# ----------------------------------------------------------------------------------------------- scenes
def field_scene(rng: np.random.Generator, n: int = 70, r_lo: float = 3.0, r_hi: float = 60.0,
                half_deg: float = 55.0, min_sep_deg: float = 2.5) -> list[S.SceneCone]:
    """Cones at uniform ranges r_lo..r_hi and bearings within +-half_deg of the car's +x, no two closer than
    min_sep_deg in bearing (no mutual occlusion), every 8th a large orange. Car at the origin facing +x."""
    out: list[S.SceneCone] = []
    bears: list[float] = []
    tries = 0
    while len(out) < n and tries < 20000:
        tries += 1
        r = r_lo + (r_hi - r_lo) * rng.random()
        b = math.radians(half_deg) * (2 * rng.random() - 1)
        if any(abs(b - q) < math.radians(min_sep_deg) for q in bears):
            continue
        bears.append(b)
        x0 = BASE.mount_x_m
        out.append(S.SceneCone(x0 + r * math.cos(b), r * math.sin(b),
                               "orange_large" if len(out) % 8 == 7 else ("blue" if b < 0 else "yellow")))
    return out


def scene_frames(scene: str, rng: np.random.Generator, n: int, speed: float = 0.0, yaw_rate: float = 0.0):
    """-> list of (cones, pose, twist). field: a fresh random field per frame; accel: the lane from the staging
    point and at 0..40 m into the run; skid: the staging point 15 m before the crossing and points on the right
    circle (driving radius 9.125 m about the circle centre)."""
    frames = []
    for k in range(n):
        if scene == "field":
            frames.append((field_scene(rng), (0.0, 0.0, float(rng.normal(0, 0.02))), (speed, 0.0, yaw_rate)))
        elif scene == "accel":
            cones = S.accel_scene()
            x = -2.4 if k == 0 else float(rng.uniform(0.0, 40.0))
            frames.append((cones, (x, float(rng.normal(0, 0.1)), float(rng.normal(0, 0.01))), (speed, 0.0, 0.0)))
        elif scene == "skid":
            cones = S.skidpad_scene()
            if k == 0 or speed == 0.0:
                frames.append((cones, (-15.0 + float(rng.normal(0, 0.3)), 0.0, float(rng.normal(0, 0.02))),
                               (speed, 0.0, 0.0)))
            else:                                       # clockwise on the right circle, centre (0, -9.125)
                a = float(rng.uniform(0, 2 * math.pi))
                rc = 9.125
                x, y = rc * math.cos(a), -9.125 + rc * math.sin(a)
                yaw = a - math.pi / 2
                frames.append((cones, (x, y, yaw), (speed, 0.0, -abs(yaw_rate))))
        else:
            raise ValueError(scene)
    return frames


def gt_in_base(cones: list[S.SceneCone], pose) -> np.ndarray:
    x0, y0, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c * (k.x - x0) + s * (k.y - y0), -s * (k.x - x0) + c * (k.y - y0)] for k in cones]).reshape(-1, 2)


def sensor_twist(cfg: LidarCfg, twist) -> tuple[float, float, float]:
    vx, vy, wz = twist
    return vx - wz * 0.0, vy + wz * cfg.mount_x_m, wz


# ----------------------------------------------------------------------------------------------- one config
def run_config(cfg: LidarCfg, scene: str, frames: int = 8, seed: int = 0, speed: float = 0.0,
               yaw_rate: float = 0.0) -> dict:
    """cast -> detect -> match for `frames` frames of a scene; metrics per range bin."""
    rng = np.random.default_rng(seed)
    det = L.LidarConeDetector(cfg.detector_cfg(), cfg.mount, seed)
    ev = E.FrameEval(sensor_xy=(cfg.mount_x_m, 0.0), fov_deg=min(cfg.hfov_deg, 360.0), max_range=RANGE_EDGES[-1])
    npts, t_cast, t_det = [], [], []
    for cones, pose, twist in scene_frames(scene, rng, frames, speed, yaw_rate):
        t0 = time.perf_counter()
        pts = cast_lidar(cfg, cones, pose, twist, rng)
        t1 = time.perf_counter()
        tw = None
        if cfg.deskew:
            vx, vy, wz = sensor_twist(cfg, twist)
            k = 1.0 + rng.normal(0.0, 0.02)
            tw = (vx * k, vy * k, wz + rng.normal(0.0, 0.01))
        else:
            pts = pts.copy()
            pts[:, 6] = 0.0
        out = det.detect(pts, twist=tw)
        t2 = time.perf_counter()
        gt = gt_in_base(cones, pose)
        ev.add(out.xy, gt)
        npts.append(len(pts))
        t_cast.append(t1 - t0)
        t_det.append(1e3 * (t2 - t1))
    return {"config": asdict(cfg), "v_res_deg": cfg.v_res_deg, "scene": scene, "speed": speed, "yaw_rate": yaw_rate,
            "frames": frames, "points_per_scan": float(np.mean(npts)), "detect_ms_p50": float(np.median(t_det)),
            **metrics(ev)}


def metrics(ev: E.FrameEval, edges=RANGE_EDGES) -> dict:
    G, Dd = ev.arrays()
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = G[(G[:, 0] >= lo) & (G[:, 0] < hi)]
        d = Dd[(Dd[:, 0] >= lo) & (Dd[:, 0] < hi)]
        m = g[g[:, 3] == 1]
        pe = np.hypot(m[:, 4], m[:, 0] * m[:, 5]) if len(m) else np.zeros(0)
        bins.append({"r_lo": lo, "r_hi": hi, "n": int(len(g)),
                     "recall": round(float(g[:, 3].mean()), 4) if len(g) else None,
                     "precision": round(float(d[:, 2].mean()), 4) if len(d) else None,
                     "pos_p95_cm": round(100 * float(np.percentile(pe, 95)), 2) if len(pe) else None})
    m = G[G[:, 3] == 1]
    pe = np.hypot(m[:, 4], m[:, 0] * m[:, 5]) if len(m) else np.zeros(0)
    return {"bins": bins, "R90": det_range(bins, 0.9), "R50": det_range(bins, 0.5),
            "recall": round(float(G[:, 3].mean()), 4) if len(G) else None,
            "precision": round(float(Dd[:, 2].mean()), 4) if len(Dd) else None,
            "pos_p50_cm": round(100 * float(np.median(pe)), 2) if len(pe) else None,
            "pos_p95_cm": round(100 * float(np.percentile(pe, 95)), 2) if len(pe) else None}


def det_range(bins: list[dict], thr: float, start: float = 8.0, min_n: int = 5) -> float:
    """Outer edge of the last bin, from `start` outward without a gap, whose recall is >= thr (below 8 m the lower
    edge of the vertical field of view decides, see the 4-8 m bin; bins with fewer
    than min_n cones do not break the run)."""
    r = start
    for b in bins:
        if b["r_hi"] <= start:
            continue
        if b["n"] < min_n or b["recall"] is None:
            continue
        if b["recall"] >= thr:
            r = b["r_hi"]
        else:
            break
    return r


def staging_course(cfg: LidarCfg, event: str = "skidpad", scans: int = 10, seed: int = 0,
                   pose_err: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> dict:
    """What the car does at the start line with this LiDAR: `scans` sweeps from the staging pose of the synthetic
    rule-book course (skidpad_std / accel_std), our detector, the ghost-aware map, the course fit (static protocol,
    perception.CourseEstimator, the rule layout as the prior). pose_err: the car's own pose estimate is off by
    (dx, dy, dyaw rad) (the map and the fit use it). Returns ok, the course errors (perception.CourseEstimator.errors)
    and the map size."""
    import perception as P
    from courses import make_course
    from driver import VehicleInfo, default_params
    from perception_map import GhostAwareMapper
    veh = VehicleInfo()
    gt = make_course(f"{event}_std", veh, event=event, **({"scoring": "ksae"} if event == "skidpad" else {}))
    params = default_params()
    path = gt.path(params)
    xy, labels = P.gt_cones(gt)
    if event == "skidpad":                       # the four start / finish gate cones are the large orange ones
        cols = ["orange_large" if lab != "ring" else "blue" for lab in labels]
    else:
        cols = ["blue"] * len(xy)
    cones = [S.SceneCone(float(x), float(y), c) for (x, y), c in zip(xy, cols)]
    pose = tuple(float(v) for v in gt.start_pose(path))
    est_pose = (pose[0] + pose_err[0], pose[1] + pose_err[1], pose[2] + pose_err[2])
    rng = np.random.default_rng(seed)
    det = L.LidarConeDetector(cfg.detector_cfg(), cfg.mount, seed)
    mapper = GhostAwareMapper(sensor_x_m=cfg.mount_x_m)
    for _ in range(scans):
        out = det.detect(cast_lidar(cfg, cones, pose, (0.0, 0.0, 0.0), rng), twist=(0.0, 0.0, 0.0))
        mapper.add(out.xy, [""] * len(out), est_pose)
    m_xy, m_labs, _ = mapper.cones(min_hits=max(3, scans // 2))
    est = P.CourseEstimator(gt, veh)
    try:
        course, _ = est.build(m_xy, m_labs, est_pose)
    except (ValueError, np.linalg.LinAlgError) as e:
        return {"ok": False, "reason": str(e), "map_cones": int(len(m_xy))}
    return {"ok": True, "map_cones": int(len(m_xy)), **est.errors(course, params)}


def _job(a):
    cfg, scene, frames, seed, speed, yr = a
    if scene.startswith("stage_"):
        return {"config": asdict(cfg), "scene": scene, "speed": 0.0, **staging_course(cfg, scene[6:], seed=seed)}
    return run_config(cfg, scene, frames, seed, speed, yr)


def lidar_sweep(out: Path, frames: int = 8, workers: int = 4, only: list[str] | None = None) -> list[dict]:
    from lowprio import below_normal, low_priority_pool
    below_normal()
    jobs = []
    for grp, cfgs in sweep_configs().items():
        if only and grp not in only:
            continue
        for c in cfgs:
            jobs.append(((c, "field", frames, 0, 0.0, 0.0), grp))
            if grp in ("base", "mount", "models", "vres"):
                jobs.append(((c, "accel", frames, 1, 0.0, 0.0), grp))
                jobs.append(((c, "skid", max(2, frames // 2), 2, 0.0, 0.0), grp))
            if grp in ("base", "mount", "models", "vres", "hres", "grid"):
                for s in range(3):
                    jobs.append(((c, "stage_skidpad", 0, s, 0.0, 0.0), grp))
                    jobs.append(((c, "stage_accel", 0, s, 0.0, 0.0), grp))
    if not only or "motion" in only:
        for c in motion_configs():
            for _, scene, v, yr in MOTION:
                jobs.append(((c, scene, frames, 3, v, yr), "motion"))
    rows = []
    t0 = time.time()
    with low_priority_pool(workers) as ex:
        futs = {ex.submit(_job, a): g for a, g in jobs}
        for i, f in enumerate(futs):
            r = f.result()
            r["group"] = futs[f]
            rows.append(r)
            head = f"[{i + 1}/{len(jobs)} {time.time() - t0:5.0f}s] {r['group']:8s} {r['config']['name']:24s} "
            if r["scene"].startswith("stage_"):
                print(head + f"{r['scene']} " + json.dumps({k: v for k, v in r.items() if k not in
                                                           ("config", "scene", "speed", "group")}), flush=True)
                continue
            print(head + f"{r['scene']:5s} v{r['speed']:4.0f} R90 {r['R90']:4.0f} R50 {r['R50']:4.0f} "
                  f"rec {r['recall']} prec {r['precision']} p95 {r['pos_p95_cm']} cm", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lidar_sweep.json").write_text(json.dumps(rows, indent=1, default=float), encoding="utf-8")
    return rows


# ----------------------------------------------------------------------------------------------- camera
def cone_px(range_m: float, f_px: float, h_m: float = SMALL_CONE_H) -> float:
    """Pixel height of a cone at range_m for a camera with focal length f_px (pixels)."""
    return f_px * h_m / max(range_m, 1e-6)


def camera_need(range_m: float, h_px_need: float, hfov_deg: float, aspect: float = 16 / 9,
                h_m: float = SMALL_CONE_H) -> dict:
    """The focal length, pixels per degree and image width (and height at `aspect`) for which a small cone at
    range_m is h_px_need pixels tall, at the horizontal field of view hfov_deg (pinhole)."""
    f = h_px_need * range_m / h_m
    w = 2.0 * f * math.tan(math.radians(0.5 * hfov_deg))
    return {"f_px": round(f, 1), "px_per_deg": round(f * math.pi / 180.0, 2), "width_px": int(math.ceil(w)),
            "height_px": int(math.ceil(w / aspect))}


def blur_px(f_px: float, exposure_s: float, yaw_rate: float = 0.0, speed: float = 0.0, range_m: float = 10.0,
            bearing_deg: float = 30.0) -> float:
    """Horizontal image motion during the exposure: rotation (f w t) + the translation's parallax at a bearing."""
    b = math.radians(bearing_deg)
    return f_px * exposure_s * (abs(yaw_rate) + speed * math.sin(b) / max(range_m, 1e-6))


def degrade(img: np.ndarray, scale: float = 1.0, blur: int = 0) -> np.ndarray:
    """A (H, W, 3) uint8 image as a camera with `scale` times the angular resolution would see it (box down-sample,
    then back up by pixel repetition / linear interpolation to the detector's input size), with a horizontal box
    motion blur of `blur` pixels (in the input image's pixels) applied first."""
    x = img.astype(np.float32)
    if blur > 1:
        k = int(blur)
        c = np.cumsum(np.pad(x, ((0, 0), (k // 2 + 1, k - k // 2 - 1), (0, 0)), mode="edge"), axis=1)
        x = (c[:, k:] - c[:, :-k]) / k
    if scale < 0.999:
        from scipy import ndimage
        h, w = x.shape[:2]
        sw, sh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
        k = 1.0 / scale                                   # area average over the coarse pixel, then sample it
        kk = max(1, int(round(k)))
        x = ndimage.uniform_filter(x, size=(kk, kk, 1), mode="nearest")
        small = ndimage.zoom(x, (sh / h, sw / w, 1), order=1, mode="nearest")
        x = ndimage.zoom(small, (h / sh, w / sw, 1), order=1, mode="nearest")
        x = x[:h, :w] if x.shape[0] >= h and x.shape[1] >= w else np.pad(
            x, ((0, max(0, h - x.shape[0])), (0, max(0, w - x.shape[1])), (0, 0)), mode="edge")[:h, :w]
    return np.clip(x, 0, 255).astype(np.uint8)


H_EDGES = (0, 4, 6, 8, 10, 12, 16, 24, 40, 1000)


def camera_sweep(model: Path, ds: list[Path], out: Path, scales=(1.0, 0.75, 0.5, 0.375, 0.25),
                 blurs=(0, 2, 4, 8, 16), threads: int = 4, every: int = 2, iou_thr: float = 0.3,
                 vis_min: float = 0.5) -> list[dict]:
    """Recall of the camera detector by the cone's pixel height IN THE DEGRADED CAMERA (half-res input pixels x
    scale), and by range, for every resolution scale (blur 0) and blur (scale 1)."""
    import onnxruntime as ort
    import perception_cam as PC
    from lowprio import below_normal
    below_normal()
    det = PC.CamDetector(model, providers=["CPUExecutionProvider"])
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.log_severity_level = 3
    det.sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
    data = PC.load_ds(ds)[::every]
    cases = [(s, 0) for s in scales] + [(1.0, b) for b in blurs if b > 0]
    rows = []
    for s, b in cases:
        G, P = [], []
        t0 = time.time()
        for img, boxes, cls, rng_m, vis in data:
            im = degrade(img, s, b)
            rgb = np.repeat(np.repeat(im, 2, axis=0), 2, axis=1)
            p = det(rgb)
            g = boxes * 2.0
            pairs = PC.match_boxes(p, g, iou_thr)
            gm = {j: i for i, j in pairs}
            for j in range(len(g)):
                if vis[j] < vis_min:
                    continue
                i = gm.get(j)
                G.append((rng_m[j], (boxes[j, 3] - boxes[j, 1]) * s, i is not None,
                          i is not None and int(p[i, 5]) == int(cls[j])))
            P.append((len(p), len(pairs)))
        G = np.array(G, float).reshape(-1, 4)
        P = np.array(P, float).reshape(-1, 2)
        hb = []
        for lo, hi in zip(H_EDGES[:-1], H_EDGES[1:]):
            g = G[(G[:, 1] >= lo) & (G[:, 1] < hi)]
            hb.append({"h_lo": lo, "h_hi": hi, "n": int(len(g)),
                       "recall": round(float(g[:, 2].mean()), 4) if len(g) else None,
                       "class_acc": round(float(g[g[:, 2] == 1, 3].mean()), 4) if (g[:, 2] == 1).any() else None})
        rb = []
        for lo, hi in zip(PC.RANGE_EDGES[:-1], PC.RANGE_EDGES[1:]):
            g = G[(G[:, 0] >= lo) & (G[:, 0] < hi)]
            rb.append({"r_lo": lo, "r_hi": hi, "n": int(len(g)),
                       "recall": round(float(g[:, 2].mean()), 4) if len(g) else None})
        r = {"scale": s, "blur_px_half": b, "frames": len(data), "gt": int(len(G)),
             "recall": round(float(G[:, 2].mean()), 4), "precision": round(float(P[:, 1].sum() / max(1, P[:, 0].sum())), 4),
             "by_px": hb, "by_range": rb, "wall_s": round(time.time() - t0, 1)}
        rows.append(r)
        print(json.dumps({k: r[k] for k in ("scale", "blur_px_half", "recall", "precision", "wall_s")}), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "camera_sweep.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


# ----------------------------------------------------------------------------------------------- sight need
@dataclass
class SightCase:
    speed: float                    # m/s
    latency_s: float = 0.15         # sensor -> command (capture to actuation)
    decel: float = 10.0             # m/s^2 the car brakes with
    preview_s: float = 1.0          # path-tracking preview (MPC horizon / look-ahead time)
    map_margin_m: float = 5.0       # the newest cone must be this far beyond what the controller uses


def sight_need(c: SightCase) -> dict:
    """Distances (m) a sensor must see a cone at, for a car at c.speed:
    - reactive: preview + latency travel (path from what is in view now, no map): v (t_lat + t_pre) + margin
    - stop: the stopping distance after a cue (e.g. the end of the stop zone or an obstacle): v t_lat + v^2 / 2a
    The map-based stack (a course fitted at the start, refitted while driving) needs neither at speed: the static
    fit at the start line decides (closed loop, docs/18 §3)."""
    v = c.speed
    return {"speed": v, "reactive_m": round(v * (c.latency_s + c.preview_s) + c.map_margin_m, 1),
            "stop_m": round(v * c.latency_s + v * v / (2.0 * c.decel), 1),
            "travel_per_latency_m": round(v * c.latency_s, 2)}


def range_table(speeds=(5.0, 10.0, 13.0, 15.0, 20.0, 25.0, 30.0, 35.0), latencies=(0.1, 0.2),
                decels=(8.0, 12.0)) -> list[dict]:
    rows = []
    for v in speeds:
        for lat in latencies:
            for a in decels:
                rows.append({**sight_need(SightCase(v, lat, a)), "latency_s": lat, "decel": a})
    return rows


# ----------------------------------------------------------------------------------------------- bench conditions
def bench_conditions(ranges=(6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0), fovs=(60.0, 90.0, 120.0, 180.0, 360.0),
                     rates=(2.0, 5.0, 10.0, 20.0)) -> dict:
    """bench.py conditions on the shipped `lidar` table (64-beam hoop LiDAR + our detector, docs/17 §9.3): its range
    limit, h-fov and scan rate changed one at a time (base: 40 m, 120 deg, 10 Hz), online protocol, ghost mapper."""
    base = {"perc": {"base": "lidar", "range_m": 40.0, "fov_deg": 120.0, "hz": 10.0}, "protocol": "online",
            "mapper": "ghost", "look_s": 2.0}
    out = {}

    def add(name, group, **kw):
        c = json.loads(json.dumps(base))
        c["perc"].update(kw)
        c["group"] = group
        out[name] = c
    for r in ranges:
        add(f"range {r:g}", "range", range_m=r)
    for f in fovs:
        add(f"fov {f:g}", "fov", fov_deg=f)
    for h in rates:
        add(f"hz {h:g}", "rate", hz=h)
    for r in (8.0, 12.0, 20.0):           # narrow + short: what a cheap front camera alone sees
        add(f"cam-like fov 90 range {r:g}", "camera_like", fov_deg=90.0, range_m=r)
    return out


# ----------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("lidar")
    a.add_argument("--out", required=True)
    a.add_argument("--frames", type=int, default=8)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--only", default="", help="groups: base,vres,hres,grid,mount,pitch,noise,maxrange,models,motion")
    a = sub.add_parser("camera")
    a.add_argument("--model", required=True)
    a.add_argument("--ds", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--every", type=int, default=2)
    a.add_argument("--threads", type=int, default=4)
    a = sub.add_parser("range")
    a = sub.add_parser("conditions")
    a.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "lidar":
        lidar_sweep(Path(args.out), args.frames, min(8, args.workers),
                    [s for s in args.only.split(",") if s] or None)
    elif args.cmd == "camera":
        camera_sweep(Path(args.model), [Path(p) for p in args.ds], Path(args.out), threads=args.threads,
                     every=args.every)
    elif args.cmd == "range":
        for r in range_table():
            print(json.dumps(r))
    elif args.cmd == "conditions":
        Path(args.out).write_text(json.dumps(bench_conditions(), indent=1), encoding="utf-8")
        print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
