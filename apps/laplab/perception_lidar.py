"""LiDAR cone detector (numpy only, no learned parts): ground removal -> clustering -> cone-shape check -> position;
optional colour from a camera (projection of the cluster + a small classifier, perception_color.py).

    det = LidarConeDetector(DetectorCfg(), mount)        # mount: perception_sim.Mount of the LiDAR on base_link
    out = det.detect(points_xyz)                         # (N, 3+) in the lidar frame
    out.xy (M, 2) base_link, out.height, out.n_pts, out.size ("small"/"large"), out.score, out.timing_ms

Steps (each a function, so a real-car pipeline can swap one):
1. ROI in base_link (ahead, |y| limit, z below 1.2 m).
2. Ground: RANSAC plane z = a + b x + c y on the low points (the plane absorbs body pitch / roll and the mount
   height error), refined by least squares on the inliers; height above ground for every point.
3. Obstacle points: height in [h_min, h_max]; clustered in the ground plane by a grid of `cell_m` cells and
   8-connected components (union-find over occupied cells): O(N), no k-d tree.
4. Cone check: footprint radius (max distance to the cluster centre) <= `max_radius_m`, top height in
   [min_top_m, max_top_m], at least n_min(range) points (fewer far away, where one ring may hit a cone).
5. Position: the centroid of the points sees only the near half of the cone; it is pushed away from the sensor by
   pi/4 times the cone body radius at each point's height (the mean depth of the visible half of a circle).
   Large / small by the top height (FS: 0.505 m vs 0.325 m).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from perception_sim import Mount, cone_radius_at


@dataclass
class DetectorCfg:
    x_min_m: float = 0.5            # ROI in base_link
    x_max_m: float = 45.0
    y_abs_max_m: float = 25.0
    z_max_m: float = 1.2
    ground_seed_z_m: float = 0.25   # RANSAC candidates: |z| below this (base_link, the car's ground is z=0)
    ransac_iters: int = 60
    ransac_tol_m: float = 0.04
    h_min_m: float = 0.04           # obstacle points: height above the fitted ground
    h_max_m: float = 0.80
    cell_m: float = 0.25            # clustering grid
    max_radius_m: float = 0.28      # cone footprint (large cone base ~0.2 m incl. plate; noise)
    min_top_m: float = 0.10
    max_top_m: float = 0.70
    az_res_deg: float = 0.35        # the LiDAR's resolution (sensor spec): sets the expected points on a cone
    el_res_deg: float = 1.33
    min_frac: float = 0.25          # min points = max(n_abs_min, min_frac x expected), capped at n_cap
    n_abs_min: int = 1
    n_cap: int = 8
    large_top_m: float = 0.42       # top height above which a cone is a large orange
    centre_shift: bool = True       # centroid -> cone axis correction
    self_box: tuple | None = None   # own body in base_link (x_lo, x_hi, |y| max): points inside are dropped


@dataclass
class Detections:
    xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    height: np.ndarray = field(default_factory=lambda: np.zeros(0))
    n_pts: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    size: list = field(default_factory=list)
    score: np.ndarray = field(default_factory=lambda: np.zeros(0))
    clusters: list = field(default_factory=list)        # point indices (into the input) of every accepted cone
    ground: tuple = (0.0, 0.0, 0.0)                     # plane a, b, c (z = a + b x + c y, base_link)
    timing_ms: dict = field(default_factory=dict)
    rejected: dict = field(default_factory=dict)
    rejected_clusters: list = field(default_factory=list)   # (x, y, n_pts, reason) base_link, for visualisation

    def __len__(self) -> int:
        return len(self.xy)


# ----------------------------------------------------------------------------------------------- steps
def fit_ground(p: np.ndarray, cfg: DetectorCfg, rng: np.random.Generator) -> tuple[float, float, float]:
    """RANSAC plane z = a + b x + c y on points near z = 0; least-squares refit on the inliers. (0, 0, 0) when too
    few points."""
    cand = p[np.abs(p[:, 2]) < cfg.ground_seed_z_m]
    if len(cand) < 10:
        return 0.0, 0.0, 0.0
    A = np.column_stack([np.ones(len(cand)), cand[:, 0], cand[:, 1]])
    # all hypotheses at once, scored on a subsample (the ground has thousands of points; 1500 decide the plane)
    sub = rng.choice(len(cand), size=min(len(cand), 1500), replace=False) if len(cand) > 1500 else np.arange(len(cand))
    k = rng.integers(0, len(cand), size=(cfg.ransac_iters, 3))
    S = A[k]                                                   # (I, 3, 3)
    ok = np.abs(np.linalg.det(S)) > 1e-6
    best, best_n = np.zeros(3), -1
    if ok.any():
        coef = np.linalg.solve(S[ok], cand[k[ok], 2][..., None])[..., 0]          # (I', 3)
        coef = coef[(np.abs(coef[:, 1]) <= 0.15) & (np.abs(coef[:, 2]) <= 0.15)]  # > ~8.5 deg: not the ground
        if len(coef):
            n = (np.abs(A[sub] @ coef.T - cand[sub, 2][:, None]) < cfg.ransac_tol_m).sum(axis=0)
            j = int(np.argmax(n))
            best, best_n = coef[j], int(n[j]) * len(cand) // len(sub)
    if best_n < 10:
        coef = np.array([float(np.median(cand[:, 2])), 0.0, 0.0])
    else:
        inl = np.abs(A @ best - cand[:, 2]) < cfg.ransac_tol_m
        coef = np.linalg.lstsq(A[inl], cand[inl, 2], rcond=None)[0]
    return float(coef[0]), float(coef[1]), float(coef[2])


def grid_clusters(xy: np.ndarray, cell: float) -> np.ndarray:
    """Cluster label per point: 8-connected components of the occupied cells of a `cell`-sized grid
    (scipy.ndimage.label on the dense occupancy grid of the points' bounding box)."""
    from scipy import ndimage
    if len(xy) == 0:
        return np.zeros(0, int)
    ij = np.floor(xy / cell).astype(np.int64)
    ij -= ij.min(axis=0)
    shape = tuple(int(v) + 1 for v in ij.max(axis=0))
    occ = np.zeros(shape, bool)
    occ[ij[:, 0], ij[:, 1]] = True
    lab, _ = ndimage.label(occ, structure=np.ones((3, 3), bool))
    return lab[ij[:, 0], ij[:, 1]] - 1


def deskew(p: np.ndarray, t: np.ndarray, twist: tuple[float, float, float]) -> np.ndarray:
    """Planar constant-twist deskew: a point measured t seconds after the reference, in the sensor frame of that
    moment, into the sensor frame at the reference time."""
    vx, vy, wz = twist
    th = wz * t
    c, s = np.cos(th), np.sin(th)
    x = c * p[:, 0] - s * p[:, 1] + vx * t
    y = s * p[:, 0] + c * p[:, 1] + vy * t
    return np.column_stack([x, y, p[:, 2]])


def expected_points(r: np.ndarray, cfg: DetectorCfg, height: float = 0.30, width: float = 0.15) -> np.ndarray:
    """Points a small cone at range r gets from a LiDAR with the configured resolution (rings x columns)."""
    r = np.maximum(np.asarray(r, float), 0.1)
    rings = np.maximum(1.0, height / (r * math.radians(cfg.el_res_deg)))
    cols = np.maximum(1.0, width / (r * math.radians(cfg.az_res_deg)))
    return rings * cols


def n_min(r: np.ndarray, cfg: DetectorCfg) -> np.ndarray:
    n = np.maximum(cfg.n_abs_min, np.round(cfg.min_frac * expected_points(r, cfg)))
    return np.minimum(n, cfg.n_cap).astype(int)


class LidarConeDetector:
    def __init__(self, cfg: DetectorCfg | None = None, mount: Mount | None = None, seed: int = 0):
        self.cfg = cfg or DetectorCfg()
        self.mount = mount or Mount()
        self.rng = np.random.default_rng(seed)

    def detect(self, pts_lidar: np.ndarray, twist: tuple[float, float, float] | None = None,
               t_col: int = 6) -> Detections:
        """pts_lidar: (N, 3+) in the lidar frame. twist = (vx, vy, yaw rate) of the sensor from odometry: points
        with a per-point time (column t_col, s after the scan's reference time) are moved back to where they were
        at the reference time (deskew of a rotating sweep)."""
        c = self.cfg
        t0 = time.perf_counter()
        pts = np.asarray(pts_lidar, float)
        q = pts[:, :3]
        if twist is not None and pts.shape[1] > t_col:
            q = deskew(q, pts[:, t_col], twist)
        p = self.mount.to_base(q)
        roi = ((p[:, 0] > c.x_min_m) & (p[:, 0] < c.x_max_m) & (np.abs(p[:, 1]) < c.y_abs_max_m)
               & (p[:, 2] < c.z_max_m) & np.isfinite(p).all(axis=1))
        if c.self_box is not None:
            x0, x1, yb = c.self_box
            roi &= ~((p[:, 0] > x0) & (p[:, 0] < x1) & (np.abs(p[:, 1]) < yb))
        idx_roi = np.nonzero(roi)[0]
        p = p[roi]
        t1 = time.perf_counter()
        a, b, cc = fit_ground(p, c, self.rng)
        hgt = p[:, 2] - (a + b * p[:, 0] + cc * p[:, 1])
        obs = (hgt > c.h_min_m) & (hgt < c.h_max_m)
        po, ho, io = p[obs], hgt[obs], idx_roi[obs]
        t2 = time.perf_counter()
        lab = grid_clusters(po[:, :2], c.cell_m)
        t3 = time.perf_counter()
        out = Detections(ground=(a, b, cc))
        rej = {"radius": 0, "top": 0, "n_pts": 0}
        rej_cl = []
        if len(lab):
            order = np.argsort(lab, kind="stable")
            bounds = np.flatnonzero(np.diff(lab[order])) + 1
            groups = np.split(order, bounds)
            sensor = self.mount.t[:2]
            xs, hs, ns, ss, sc, cl = [], [], [], [], [], []
            for g in groups:
                q, hq = po[g], ho[g]
                ctr = q[:, :2].mean(axis=0)
                rad = float(np.max(np.linalg.norm(q[:, :2] - ctr, axis=1)))
                top = float(hq.max())
                rng_ = float(np.linalg.norm(ctr - sensor))
                reason = ("radius" if rad > c.max_radius_m else "top" if not (c.min_top_m <= top <= c.max_top_m)
                          else "n_pts" if len(g) < n_min(rng_, c) else "")
                if reason:
                    rej[reason] += 1
                    rej_cl.append((float(ctr[0]), float(ctr[1]), len(g), reason))
                    continue
                large = top > c.large_top_m
                if c.centre_shift:
                    rho = cone_radius_at(hq, large)
                    u = (ctr - sensor) / max(rng_, 1e-6)
                    ctr = ctr + u * float(np.mean(rho)) * math.pi / 4.0
                xs.append(ctr)
                hs.append(top)
                ns.append(len(g))
                ss.append("large" if large else "small")
                # score: how cone-like (points vs expectation, top height plausibility)
                sc.append(float(min(1.0, len(g) / max(1, n_min(rng_, c) * 2)) * (1.0 - min(1.0, rad / c.max_radius_m) * 0.3)))
                cl.append(io[g])
            if xs:
                out.xy = np.array(xs)
                out.height = np.array(hs)
                out.n_pts = np.array(ns)
                out.size = ss
                out.score = np.array(sc)
                out.clusters = cl
        t4 = time.perf_counter()
        out.rejected = rej
        out.rejected_clusters = rej_cl
        out.timing_ms = {"roi": 1e3 * (t1 - t0), "ground": 1e3 * (t2 - t1), "cluster": 1e3 * (t3 - t2),
                         "check": 1e3 * (t4 - t3), "total": 1e3 * (t4 - t0)}
        return out
