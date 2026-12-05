"""Cone perception from ground truth: a noisy detector, a mapper, and courses built from the ESTIMATED cone map.

Pipeline (numpy only):
    ConeDetector.detect(true pose)      -> detections in the car frame (range limit, field of view, range-dependent
                                           noise, misses, false positives, ghost objects, colour confusion)
    ConeMapper.add(detections, est pose) -> world-frame map with the ESTIMATED pose (so localization error enters
                                           the map the same way it does in a real car)
    CourseEstimator.build(map)          -> a SkidpadCourse / AccelCourse fitted to the estimated cones

The timer and the cone-hit penalties stay on the GT course; only the driver's path comes from the estimate.

Protocols (`PROTOCOLS`) - when the map is built:
- "static": the car stands at the start pose and looks for `look_s` seconds, then the course is fitted once.
  What a car sees from the staging point is all it gets (default for the benchmark: the strictest honest case).
- "survey": a mapping run along the nominal route before the timed run (as a slow first lap, or a track walk with
  the car's sensors), poses from the GT route through the localization noise.
- "online": "static" first, then the mapper keeps adding detections during the run and the course is refitted
  every `refit_s` seconds; the driver's path is swapped in place (OnlineRefit).

Fits (layout knowledge used: the FS/KSAE rule dimensions as a template and where the start/finish gates are
relative to the crossing; never the GT cone positions):
- skidpad: grid search of the two-circle template (crossing distance along the car's heading, lateral offset,
  rotation) on the estimated cones, then per circle the same Gauss-Newton ring fit as SkidpadGeometry.from_json,
  but with each cone assigned to its nearest ring and outlier trimming (cones more than `ring_tol_m` off their
  ring); r_inner = largest inner-ring cone radius,
  r_outer = smallest outer-ring one (as from_json, so noise moves the line outward: conservative).
- accel: the cones in the car's start frame, split left/right, a trimmed least-squares line per row; the lane
  centre is their mean (or one row shifted by the nominal half width); start line at the staging distance.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np

from accel import AccelCourse
from driver import VehicleInfo
from skidpad import SkidpadCourse, SkidpadGeometry

PROTOCOLS = ("static", "survey", "online")


@dataclass(frozen=True)
class PercNoise:
    range_m: float = 30.0
    fov_deg: float = 360.0
    sigma_r0_m: float = 0.0          # range noise std at 0 m
    sigma_r_per_m: float = 0.0       # + this per metre of range
    sigma_bearing_deg: float = 0.0
    p_miss_near: float = 0.0         # miss probability close by ...
    p_miss_far: float = 0.0          # ... rising (quadratically in range / range_m) to this at range_m
    fp_rate: float = 0.0             # random false positives per frame (Poisson), uniform in the field of view
    ghosts: int = 0                  # persistent false objects near the course (seen like cones)
    p_color: float = 0.0             # colour label confusion
    sensor_x_m: float = 1.6          # sensor ahead of base_link (rear axle)
    hz: float = 10.0
    table: str = ""                  # fitted range/bearing error table (perception_eval.py); replaces the scalars
    table_scale: float = 1.0         # its noise / miss / false-positive multiplier

    def scaled(self, k: float) -> "PercNoise":
        keys = ("sigma_r0_m", "sigma_r_per_m", "sigma_bearing_deg", "p_miss_near", "p_miss_far", "fp_rate",
                "p_color", "table_scale")
        return replace(self, **{n: min(getattr(self, n) * k, 0.95) if n.startswith("p_")
                                else getattr(self, n) * k for n in keys})

    def to_dict(self) -> dict:
        return asdict(self)


# low ~ a 360-degree-ish LiDAR + camera fusion that works well; mid ~ a front LiDAR (120 deg) with a decent
# detector; high ~ a camera-only or degraded detector (90 deg, 20 m). Judgement, not measurements.
PERC_LEVELS: dict[str, PercNoise] = {
    "perfect": PercNoise(range_m=60.0, fov_deg=360.0),
    "low": PercNoise(range_m=30.0, fov_deg=180.0, sigma_r0_m=0.02, sigma_r_per_m=0.002, sigma_bearing_deg=0.2,
                     p_miss_near=0.02, p_miss_far=0.2, fp_rate=0.05),
    "mid": PercNoise(range_m=25.0, fov_deg=120.0, sigma_r0_m=0.05, sigma_r_per_m=0.004, sigma_bearing_deg=0.5,
                     p_miss_near=0.05, p_miss_far=0.4, fp_rate=0.3, ghosts=2, p_color=0.03),
    "high": PercNoise(range_m=20.0, fov_deg=90.0, sigma_r0_m=0.08, sigma_r_per_m=0.01, sigma_bearing_deg=1.0,
                      p_miss_near=0.1, p_miss_far=0.6, fp_rate=1.0, ghosts=5, p_color=0.08),
}


# Fitted error tables shipped with the code (perception_eval.fit_table + fit_temporal of our own detectors; docs/17)
TABLE_LEVELS = {
    # LiDAR cone detector (perception_lidar) on a 64-beam rotating LiDAR at the main hoop, odometry deskew,
    # camera colour classifier; time-correlated errors per cone
    "lidar": str(Path(__file__).resolve().parent / "perception_tables" / "lidar_hoop64.json"),
}


def perc_noise(spec) -> PercNoise | None:
    """None / 'none' (GT map, no perception), a preset name, 'mid*2', a dict (with optional 'base'), or a
    PercNoise."""
    if spec is None or spec == "none":
        return None
    if isinstance(spec, PercNoise):
        return spec
    if isinstance(spec, str) and spec.split("*")[0] in TABLE_LEVELS:   # a shipped table, e.g. 'lidar*2'
        name, _, k = spec.partition("*")
        return perc_noise(f"table:{TABLE_LEVELS[name]}" + (f"*{k}" if k else ""))
    if isinstance(spec, str) and spec.startswith("table:"):   # table:<file>[*k] (perception_eval.fit_table)
        from perception_eval import load_table
        path, _, k = spec[6:].partition("*")
        t = load_table(path)
        return PercNoise(range_m=float(t["range_m"]), fov_deg=float(t["fov_deg"]), sensor_x_m=float(t["sensor_x_m"]),
                         hz=float(t.get("hz", 10.0)), table=path, table_scale=float(k) if k else 1.0)
    if isinstance(spec, dict):
        d = dict(spec)
        base = perc_noise(d.pop("base", "perfect"))
        return replace(base, **{k: (int(v) if k == "ghosts" else float(v)) for k, v in d.items()})
    s, k = str(spec), 1.0
    if "*" in s:
        s, ks = s.split("*", 1)
        k = float(ks)
    if s not in PERC_LEVELS:
        raise ValueError(f"unknown perception level '{s}' (have none, {', '.join(PERC_LEVELS)})")
    return PERC_LEVELS[s].scaled(k) if k != 1.0 else PERC_LEVELS[s]


# ----------------------------------------------------------------------------------------------- detector
class ConeDetector:
    """GT cones -> noisy detections in the car (base_link) frame."""

    def __init__(self, cfg: PercNoise, cones_xy: np.ndarray, labels: list[str] | None, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.cones = np.asarray(cones_xy, dtype=float).reshape(-1, 2)
        self.labels = list(labels) if labels else [""] * len(self.cones)
        self.label_set = sorted({x for x in self.labels if x})
        self.ghosts = np.zeros((0, 2))
        self.table = None
        if cfg.table:
            from perception_eval import TableNoise, load_table
            self.table = TableNoise(load_table(cfg.table), cfg.table_scale)
        if cfg.ghosts > 0 and len(self.cones):
            lo, hi = self.cones.min(axis=0) - 3.0, self.cones.max(axis=0) + 3.0
            self.ghosts = lo + (hi - lo) * rng.random((cfg.ghosts, 2))

    def detect(self, x: float, y: float, yaw: float) -> tuple[np.ndarray, list[str]]:
        c, rng = self.cfg, self.rng
        cy, sy = math.cos(yaw), math.sin(yaw)
        sx, sy_ = x + c.sensor_x_m * cy, y + c.sensor_x_m * sy
        pts = np.vstack([self.cones, self.ghosts])
        labs = self.labels + ["ghost"] * len(self.ghosts)
        dx, dy = pts[:, 0] - sx, pts[:, 1] - sy_
        fx, fy = cy * dx + sy * dy, -sy * dx + cy * dy           # sensor frame
        r = np.hypot(fx, fy)
        b = np.arctan2(fy, fx)
        vis = (r <= c.range_m) & (np.abs(b) <= math.radians(0.5 * c.fov_deg)) & (r > 0.3)
        if self.table is not None:
            idx = np.nonzero(vis)[0]
            rr, bb, out_l = self.table.draw(r[idx], b[idx], [labs[i] for i in idx], self.label_set, rng, ids=idx)
            return np.stack([c.sensor_x_m + rr * np.cos(bb), rr * np.sin(bb)], axis=1).reshape(-1, 2), out_l
        if c.p_miss_near > 0 or c.p_miss_far > 0:
            pm = c.p_miss_near + (c.p_miss_far - c.p_miss_near) * np.clip(r / c.range_m, 0, 1) ** 2
            vis &= rng.random(len(r)) >= pm
        idx = np.nonzero(vis)[0]
        rr, bb = r[idx], b[idx]
        if c.sigma_r0_m > 0 or c.sigma_r_per_m > 0:
            rr = rr + rng.normal(0.0, 1.0, len(rr)) * (c.sigma_r0_m + c.sigma_r_per_m * rr)
        if c.sigma_bearing_deg > 0:
            bb = bb + rng.normal(0.0, math.radians(c.sigma_bearing_deg), len(bb))
        out_l = [labs[i] for i in idx]
        if c.p_color > 0 and len(self.label_set) > 1:
            for j in range(len(out_l)):
                if out_l[j] in self.label_set and rng.random() < c.p_color:
                    out_l[j] = self.label_set[int(rng.integers(len(self.label_set)))]
        nfp = int(rng.poisson(c.fp_rate)) if c.fp_rate > 0 else 0
        if nfp:
            rr = np.concatenate([rr, c.range_m * np.sqrt(rng.random(nfp))])
            bb = np.concatenate([bb, (rng.random(nfp) - 0.5) * math.radians(c.fov_deg)])
            out_l += ["fp"] * nfp
        det = np.stack([c.sensor_x_m + rr * np.cos(bb), rr * np.sin(bb)], axis=1)   # base_link frame
        return det, out_l


# ----------------------------------------------------------------------------------------------- mapper
class ConeMapper:
    """Nearest-neighbour association within `gate_m`, running mean per cone, label votes. A cone counts once it has
    `min_hits` detections (drops most random false positives)."""

    COV_FLOOR_M = 0.02

    def __init__(self, gate_m: float = 0.6, min_hits: int = 3):
        self.gate, self.min_hits = gate_m, min_hits
        self.sum = np.zeros((0, 2))
        self.sq = np.zeros((0, 2, 2))
        self.n = np.zeros(0, dtype=int)
        self.votes: list[dict[str, int]] = []
        self.frames = 0

    def add(self, det_car: np.ndarray, labels: list[str], pose: tuple[float, float, float]) -> None:
        self.frames += 1
        if len(det_car) == 0:
            return
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        w = np.stack([x + c * det_car[:, 0] - s * det_car[:, 1], y + s * det_car[:, 0] + c * det_car[:, 1]], axis=1)
        used = set()
        for p, lab in zip(w, labels):
            j = -1
            if len(self.n):
                mean = self.sum / self.n[:, None]
                d2 = ((mean - p) ** 2).sum(axis=1)
                k = int(np.argmin(d2))
                if d2[k] <= self.gate * self.gate and k not in used:
                    j = k
            if j < 0:
                self.sum = np.vstack([self.sum, p[None, :]])
                self.sq = np.concatenate([self.sq, np.outer(p, p)[None]])
                self.n = np.append(self.n, 1)
                self.votes.append({lab: 1})
                used.add(len(self.n) - 1)
            else:
                self.sum[j] += p
                self.sq[j] += np.outer(p, p)
                self.n[j] += 1
                self.votes[j][lab] = self.votes[j].get(lab, 0) + 1
                used.add(j)

    def _mask(self, min_hits: int | None = None) -> np.ndarray:
        return self.n >= (self.min_hits if min_hits is None else min_hits)

    POOL_PRIOR_N = 5.0

    def cone_cov(self, min_hits: int | None = None) -> np.ndarray:
        """(k, 2, 2) covariance of each map cone's mean, in the order of cones(min_hits): S / n_i + COV_FLOOR_M^2,
        S the cone's detection scatter with the scatter pooled over all cones as a prior worth POOL_PRIOR_N
        detections, S = ((n_i - 1) S_i + k S_pool) / (n_i - 1 + k). A cone of a few hits (a track split off at the
        association gate) then gets the pooled scatter, not its own gate-truncated one."""
        n_all = self.n.astype(float)
        mean_all = self.sum / np.maximum(n_all, 1.0)[:, None]
        scat = self.sq - n_all[:, None, None] * mean_all[:, :, None] * mean_all[:, None, :]
        dof = np.maximum(n_all - 1.0, 0.0)
        if (dof > 0).any():
            pool = scat[dof > 0].sum(axis=0) / float(dof.sum())
        else:
            pool = np.eye(2) * (0.5 * self.gate) ** 2
        m = self._mask(min_hits)
        k = self.POOL_PRIOR_N
        S = (scat[m] + k * pool) / (dof[m] + k)[:, None, None]
        return S / n_all[m][:, None, None] + np.eye(2) * self.COV_FLOOR_M ** 2

    def cones(self, min_hits: int | None = None) -> tuple[np.ndarray, list[str], np.ndarray]:
        m = self._mask(min_hits)
        if not m.any():
            return np.zeros((0, 2)), [], np.zeros(0, dtype=int)
        xy = self.sum[m] / self.n[m][:, None]
        labs = [max(v, key=v.get) for v, keep in zip(self.votes, m) if keep]
        return xy, labs, self.n[m]


# ----------------------------------------------------------------------------------------------- skidpad fit
FS_SKIDPAD = {"half_d": 9.125, "r_in": 7.625, "r_out": 10.625}    # rule-book template
INNER_WIN, OUTER_WIN = (6.0, 8.8), (9.4, 12.0)                    # ring windows, as SkidpadGeometry.from_json


def _right(h: float) -> np.ndarray:
    return np.array([math.sin(h), -math.cos(h)])


def _template_search(cones: np.ndarray, pose: tuple[float, float, float], tpl: dict = FS_SKIDPAD,
                     sigma: float = 0.4, d_range: tuple[float, float] = (3.0, 45.0)) -> tuple[np.ndarray, np.ndarray, float]:
    """Best two-circle template placement in front of the car: crossing at distance d along the heading (d_range),
    lateral offset l, gate rotation th. Returns (c_right, c_left, score)."""
    x, y, yaw = pose
    p0 = np.array([x, y])
    D = np.arange(d_range[0], d_range[1] + 0.01, 0.5)
    Lo = np.arange(-4.0, 4.01, 0.5)
    Th = np.radians(np.arange(-20.0, 20.01, 2.5))
    h0 = np.array([math.cos(yaw), math.sin(yaw)])
    n0 = np.array([-h0[1], h0[0]])
    dd, ll, tt = np.meshgrid(D, Lo, Th, indexing="ij")
    X = p0 + dd[..., None] * h0 + ll[..., None] * n0                      # (nd, nl, nt, 2)
    hh = yaw + tt
    rt = np.stack([np.sin(hh), -np.cos(hh)], axis=-1)
    cR = X + tpl["half_d"] * rt
    cL = X - tpl["half_d"] * rt
    score = np.zeros(dd.shape)
    for c in (cR, cL):
        d = np.linalg.norm(cones[None, None, None, :, :] - c[..., None, :], axis=-1)   # (..., N)
        e = np.minimum(np.abs(d - tpl["r_in"]), np.abs(d - tpl["r_out"]))
        score += np.exp(-0.5 * (e / sigma) ** 2).sum(axis=-1)
    k = np.unravel_index(int(np.argmax(score)), score.shape)
    return cR[k], cL[k], float(score[k])


RING_OUTLIER_SIGMA = 3.0


def ring_radii(d: np.ndarray, var: np.ndarray | None) -> tuple[np.ndarray, float]:
    """Empirical-Bayes radii: each pulled toward the ring's inverse-variance mean by s^2 / (s^2 + var_i), s^2 the
    ring's spread less the cones' noise, both from the cones within RING_OUTLIER_SIGMA (iterated). The ring's extreme
    cone (the course bound) is then not its noisiest one. var None or 0: radii unchanged. Returns (radii, mean)."""
    d = np.asarray(d, float)
    if var is None or len(d) < 2 or not np.any(var > 0.0):
        return d, float(d.mean()) if len(d) else float("nan")
    var = np.maximum(np.asarray(var, float), 1e-8)
    keep = np.ones(len(d), bool)
    mu, s2 = float(np.median(d)), 0.0
    for _ in range(5):
        w = 1.0 / var[keep]
        mu = float((w * d[keep]).sum() / w.sum())
        nk = int(keep.sum())
        spread = float((w * (d[keep] - mu) ** 2).sum() / w.sum()) * nk / max(nk - 1.0, 1.0)
        s2 = max(0.0, spread - float(var[keep].mean()))
        new = np.abs(d - mu) <= RING_OUTLIER_SIGMA * np.sqrt(s2 + var)
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
    return mu + (d - mu) * (s2 / (s2 + var)), mu


def _ring_fit(cones: np.ndarray, cR: np.ndarray, cL: np.ndarray, tol: float, tpl: dict = FS_SKIDPAD,
              iters: int = 20, k_sigma: float | None = None, cov: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Both circles: each cone on the nearest of the four rings, cones `tol` (or k_sigma robust sigmas) off dropped;
    per circle Gauss-Newton on the centre minimizes each ring's radius spread. cov (N, 2, 2, ConeMapper.cone_cov):
    cones weighted by their radial sigma, radii through ring_radii; None: equal weights, raw radii.
    Returns (c_right, c_left, inner radii, outer radii, outliers)."""
    C = [np.array(cR, float), np.array(cL, float)]
    radii = np.array([[tpl["r_in"], tpl["r_out"]], [tpl["r_in"], tpl["r_out"]]])
    keep = np.ones(len(cones), dtype=bool)
    for rnd in range(3):
        d = np.stack([np.linalg.norm(cones - c, axis=1) for c in C])            # (2, N)
        res = np.abs(d[:, None, :] - radii[:, :, None])                         # (2 circles, 2 rings, N)
        flat = res.reshape(4, -1)
        ring = np.argmin(flat, axis=0)                                           # 0..3 = (circle, ring)
        err = flat[ring, np.arange(len(cones))]
        keep = err < (1.0 if rnd == 0 else tol)
        if rnd > 0 and k_sigma:   # robust spread of the residuals to the ring means
            r_act = np.array([d[k // 2, (ring == k) & keep].mean() if ((ring == k) & keep).any() else np.nan
                              for k in range(4)])
            dev = np.array([d[k // 2, i] - r_act[k] for i, k in enumerate(ring)])
            mad = float(np.median(np.abs(dev[keep]))) if keep.any() else tol
            keep &= np.abs(dev) <= min(tol, max(0.15, k_sigma * 1.4826 * mad))
        for ci in range(2):
            c = C[ci]
            for _ in range(iters):
                dc = np.linalg.norm(cones - c, axis=1)
                rows, rr = [], []
                for ri in range(2):
                    m = keep & (ring == 2 * ci + ri)
                    if m.sum() < 3:
                        continue
                    u = (cones[m] - c) / dc[m][:, None]
                    if cov is None:
                        rows.append(-u)
                        rr.append(dc[m] - dc[m].mean())
                    else:
                        sr = np.sqrt(np.maximum(np.einsum("ki,kij,kj->k", u, cov[m], u), 1e-8))
                        mu = float((dc[m] / sr ** 2).sum() / (1.0 / sr ** 2).sum())
                        rows.append(-u / sr[:, None])
                        rr.append((dc[m] - mu) / sr)
                if not rows:
                    break
                step = np.clip(np.linalg.lstsq(np.vstack(rows), -np.concatenate(rr), rcond=None)[0], -1.0, 1.0)
                c = c + step
                if float(np.linalg.norm(step)) < 1e-7:
                    break
            C[ci] = c
            dc = np.linalg.norm(cones - c, axis=1)
            for ri in range(2):
                m = keep & (ring == 2 * ci + ri)
                if m.any():
                    radii[ci, ri] = dc[m].mean()
    d = np.stack([np.linalg.norm(cones - c, axis=1) for c in C])
    rad = []
    for k in range(4):
        m = keep & (ring == k)
        var = None
        if cov is not None and m.any():
            u = (cones[m] - C[k // 2]) / d[k // 2, m][:, None]
            var = np.einsum("ki,kij,kj->k", u, cov[m], u)
        rad.append(ring_radii(d[k // 2, m], var)[0])
    inner = np.concatenate([rad[0], rad[2]])
    outer = np.concatenate([rad[1], rad[3]])
    return C[0], C[1], inner, outer, int((~keep).sum())


def skidpad_layout(geo: SkidpadGeometry) -> dict:
    """Start / finish markers in the crossing frame (along the driving direction, to the right): the part of the
    layout a team knows from the rules / the organisers, not from its sensors."""
    X, f = geo.crossing, geo.forward
    r = np.array([f[1], -f[0]])
    return {"start": (float((geo.start - X) @ f), float((geo.start - X) @ r)),
            "finish": (float((geo.finish - X) @ f), float((geo.finish - X) @ r)),
            "entry_half_width": geo.entry_half_width}


# Layout prior (A4): the car is staged with its front at the start line (layout "stage_m" = vehicle front overhang
# from base_link), and the rules put the start line `-layout["start"][0]` (15 m) before the crossing. The crossing
# is searched for, and accepted, only near that point ahead of the car's start pose: with few cones (a short static
# look) the unconstrained search placed the template one ring pitch off (11-13 m; randomized layouts, real high).
PRIOR_SEARCH_M = 3.0               # template search: crossing distance within +-this of the prior
PRIOR_GATE_M = (3.0, 3.0)          # accepted fit: crossing within (along, lateral) of the prior, m
PRIOR_GATE_DEG = 12.0              # accepted fit: centre line within this of square to the start heading
PRIOR_CENTRE_M = 3.0               # accepted fit: each centre within this of its prior placement
PRIOR_R_TOL_M = 1.0                # accepted fit: ring radii / centre distance within this of the rule template


def prior_crossing(pose: tuple[float, float, float], layout: dict) -> tuple[float, float]:
    """(distance ahead, lateral offset to the left) of the crossing from the start pose, by the layout."""
    st = layout["start"]
    return -float(st[0]) + float(layout.get("stage_m", 0.0)), -float(st[1])


def prior_centres(pose: tuple[float, float, float], layout: dict, tpl: dict = FS_SKIDPAD
                  ) -> tuple[np.ndarray, np.ndarray]:
    """The rule template placed at the prior crossing, gate along the car's heading."""
    d, l = prior_crossing(pose, layout)
    h = np.array([math.cos(pose[2]), math.sin(pose[2])])
    n, r = np.array([-h[1], h[0]]), np.array([h[1], -h[0]])
    X = np.array(pose[:2]) + d * h + l * n
    return X + tpl["half_d"] * r, X - tpl["half_d"] * r


def prior_check(cR: np.ndarray, cL: np.ndarray, pose: tuple[float, float, float], layout: dict,
                r_in: float | None = None, r_out: float | None = None, tpl: dict = FS_SKIDPAD) -> str:
    """'' when the circles agree with the layout prior seen from the start pose, else why not."""
    d0, l0 = prior_crossing(pose, layout)
    h = np.array([math.cos(pose[2]), math.sin(pose[2])])
    rel = 0.5 * (np.asarray(cR) + np.asarray(cL)) - np.array(pose[:2])
    along, lat = float(rel @ h), float(rel @ np.array([-h[1], h[0]]))
    if abs(along - d0) > PRIOR_GATE_M[0] or abs(lat - l0) > PRIOR_GATE_M[1]:
        return f"crossing off the layout prior ({along:.1f} m ahead, {lat:+.1f} m lateral; expected ~{d0:.1f} m)"
    u = np.asarray(cR) - np.asarray(cL)
    rot = math.degrees(math.atan2(float(u @ h), float(u @ np.array([h[1], -h[0]]))))
    if abs(rot) > PRIOR_GATE_DEG:
        return f"gate rotated {rot:+.0f} deg from the start heading"
    pR, pL = prior_centres(pose, layout, tpl)
    e = max(float(np.linalg.norm(np.asarray(cR) - pR)), float(np.linalg.norm(np.asarray(cL) - pL)))
    if e > PRIOR_CENTRE_M:
        return f"a centre {e:.1f} m from its prior placement"
    if abs(float(np.linalg.norm(np.asarray(cR) - np.asarray(cL))) - 2.0 * tpl["half_d"]) > 2.0 * PRIOR_R_TOL_M:
        return "centre distance off the template"
    for r, r0 in ((r_in, tpl["r_in"]), (r_out, tpl["r_out"])):
        if r is not None and abs(r - r0) > PRIOR_R_TOL_M:
            return f"ring radius {r:.2f} m off the template {r0:.2f} m"
    return ""


def fit_skidpad(cones: np.ndarray, labels: list[str], pose: tuple[float, float, float], layout: dict,
                init: tuple[np.ndarray, np.ndarray] | None = None, ring_tol_m: float = 0.5,
                track_id: str = "", cov: np.ndarray | None = None) -> tuple[SkidpadGeometry, dict]:
    """Skidpad geometry from estimated cones. pose: the car's estimated pose at map start (search ahead of it);
    init: previous centres (refits skip the search); cov: the cones' covariances (_ring_fit). A first fit off the
    prior falls back to the template ("prior" in diag["gate"]); a refit off it raises ValueError."""
    if len(cones) < 6:
        raise ValueError(f"too few cones for a skidpad fit ({len(cones)})")
    has_prior = "start" in layout
    if init is None:
        if has_prior:
            d0 = prior_crossing(pose, layout)[0]
            rng = (max(3.0, d0 - PRIOR_SEARCH_M), d0 + PRIOR_SEARCH_M)
        else:
            rng = (3.0, 45.0)
        cR0, cL0, score = _template_search(cones, pose, d_range=rng)
    else:
        (cR0, cL0), score = init, float("nan")

    def attempt(c1, c2):
        a, b, i, o, k = _ring_fit(cones, c1, c2, ring_tol_m, cov=cov)
        why = ("rings not found" if len(i) < 3 or len(o) < 3 else
               prior_check(a, b, pose, layout, float(i.max()), float(o.min())) if has_prior else "")
        return (a, b, i, o, k), why

    (cR, cL, din, dout, n_out), bad = attempt(cR0, cL0)
    gate = "fit"
    if bad and init is not None:
        raise ValueError(f"refit rejected: {bad}")
    if bad and has_prior:
        # the search's placement disagrees with the prior: a ring fit from the prior placement, else the prior itself
        pR, pL = prior_centres(pose, layout)
        (cR2, cL2, din2, dout2, n2), bad2 = attempt(pR, pL)
        if not bad2:
            cR, cL, din, dout, n_out, gate = cR2, cL2, din2, dout2, n2, "prior_fit"
        else:
            cR, cL, gate = pR, pL, "prior"
            din, dout = np.array([FS_SKIDPAD["r_in"]]), np.array([FS_SKIDPAD["r_out"]])
    elif bad:
        raise ValueError(f"rings not found (inner {len(din)}, outer {len(dout)} cones)")
    u = cR - cL
    u = u / np.linalg.norm(u)
    f = np.array([-u[1], u[0]])
    X = 0.5 * (cR + cL)
    if float((X - np.array(pose[:2])) @ f) < 0:   # driving direction: away from where the car stands
        f = -f
    r = np.array([f[1], -f[0]])
    st, fi = layout["start"], layout["finish"]
    geo = SkidpadGeometry(c_right=cR, c_left=cL, r_inner=float(din.max()), r_outer=float(dout.min()),
                          start=X + st[0] * f + st[1] * r, finish=X + fi[0] * f + fi[1] * r,
                          cones_xy=np.asarray(cones), cone_sides=list(labels),
                          entry_half_width=layout.get("entry_half_width", 1.4), track_id=track_id)
    diag = {"cones": int(len(cones)), "inner": int(len(din)), "outer": int(len(dout)), "outliers": n_out,
            "template_score": round(score, 2) if score == score else None, "gate": gate}
    if bad:
        diag["gate_why"] = bad
    return geo, diag


# ----------------------------------------------------------------------------------------------- accel fit
def _trimmed_line(x: np.ndarray, y: np.ndarray, tol: float = 0.3) -> tuple[float, float, int]:
    """y = a + b x, least squares with the points more than tol off dropped (3 rounds). Returns (a, b, n)."""
    keep = np.ones(len(x), dtype=bool)
    a, b = float(np.median(y)) if len(y) else 0.0, 0.0
    for _ in range(3):
        if keep.sum() >= 2 and np.ptp(x[keep]) > 1.0:
            A = np.stack([np.ones(keep.sum()), x[keep]], axis=1)
            a, b = (float(v) for v in np.linalg.lstsq(A, y[keep], rcond=None)[0])
        elif keep.sum() >= 1:
            a, b = float(np.median(y[keep])), 0.0
        res = np.abs(y - (a + b * x))
        new = res <= max(tol, 2.5 * float(np.median(res[keep])) if keep.any() else tol)
        if (new == keep).all():
            break
        keep = new
    return a, b, int(keep.sum())


def fit_accel(cones: np.ndarray, pose: tuple[float, float, float], layout: dict, vehicle: VehicleInfo,
              track_id: str = "", event: str = "accel") -> tuple[AccelCourse, dict]:
    """Accel lane from estimated cones. pose: the car's estimated start pose (staged on the lane axis);
    layout: length_m, half_width_m (nominal), stage_gap_m, run_out_m."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    hw0 = layout["half_width_m"]
    if len(cones):
        rel = np.asarray(cones) - np.array([x, y])
        lx, ly = c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]
        m = (lx > -2.0) & (lx < layout["length_m"] + vehicle.front_m + 10.0) & (np.abs(ly) < hw0 + 1.0)
    else:
        lx = ly = np.zeros(0)
        m = np.zeros(0, dtype=bool)
    rows = {}
    for side, sel in (("left", m & (ly > 0)), ("right", m & (ly < 0))):
        rows[side] = _trimmed_line(lx[sel], ly[sel]) if sel.sum() >= 1 else None
    L, R = rows["left"], rows["right"]
    if L and R and L[2] >= 2 and R[2] >= 2:
        a, b = 0.5 * (L[0] + R[0]), 0.5 * (L[1] + R[1])
        hw = max(0.5, 0.5 * (L[0] - R[0]))
        used = "both"
    elif L and L[2] >= 1:
        a, b, hw, used = L[0] - hw0, L[1], hw0, "left"
    elif R and R[2] >= 1:
        a, b, hw, used = R[0] + hw0, R[1], hw0, "right"
    else:
        a, b, hw, used = 0.0, 0.0, hw0, "none"
    d_loc = np.array([1.0, b]) / math.hypot(1.0, b)
    d = np.array([c * d_loc[0] - s * d_loc[1], s * d_loc[0] + c * d_loc[1]])
    xs = vehicle.front_m + layout["stage_gap_m"]
    p_loc = np.array([xs, a + b * xs])
    start_line = np.array([x + c * p_loc[0] - s * p_loc[1], y + s * p_loc[0] + c * p_loc[1]])
    course = AccelCourse(start_line, d, vehicle, layout["length_m"], half_width_m=hw, cones_xy=np.asarray(cones),
                         stage_gap_m=layout["stage_gap_m"], run_out_m=layout["run_out_m"], track_id=track_id,
                         event=event)
    diag = {"cones": int(len(cones)), "rows": used,
            "row_cones": [L[2] if L else 0, R[2] if R else 0]}
    return course, diag


def accel_layout(course: AccelCourse) -> dict:
    return {"length_m": course.length_m, "half_width_m": course.half_width_m, "stage_gap_m": course.stage_gap_m,
            "run_out_m": course.run_out_m}


# ----------------------------------------------------------------------------------------------- course estimator
def map_cov_kw(mapper, min_hits: int | None = None, est=None) -> dict:
    """{"cov": the map cones' covariances} for CourseEstimator.build when the mapper keeps them (ConeMapper and
    its subclasses) and the estimator's build takes them, else {} (any other mapper / estimator: its plain call)."""
    f = getattr(mapper, "cone_cov", None)
    if not callable(f) or (est is not None and not _takes_kw(getattr(est, "build", None), "cov")):
        return {}
    return {"cov": f(min_hits)}


def _takes_kw(fn, name: str) -> bool:
    import inspect
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(p.kind is p.VAR_KEYWORD for p in ps.values())


def gt_cones(course) -> tuple[np.ndarray, list[str]]:
    if isinstance(course, SkidpadCourse):
        return course.geo.cones_xy, list(course.geo.cone_sides)
    if isinstance(course, AccelCourse):
        return course.cones_xy, [""] * len(course.cones_xy)
    raise ValueError(f"no perception support for {type(course).__name__} yet")


class CourseEstimator:
    """Builds the driver's course from an estimated cone map, with the GT course's event options and layout."""

    def __init__(self, gt_course, vehicle: VehicleInfo):
        self.gt, self.vehicle = gt_course, vehicle
        if isinstance(gt_course, SkidpadCourse):
            self.kind = "skidpad"
            self.layout = {**skidpad_layout(gt_course.geo), "stage_m": vehicle.front_m}   # staged front at the line
        elif isinstance(gt_course, AccelCourse):
            self.kind = "accel"
            self.layout = accel_layout(gt_course)
        else:
            raise ValueError(f"no perception support for {type(gt_course).__name__} yet")
        self.prev_centres = None

    def build(self, cones: np.ndarray, labels: list[str], pose: tuple[float, float, float], refine: bool = False,
              cov: np.ndarray | None = None):
        """(course, diag). refine: start from the previous fit (online refits). cov: ConeMapper.cone_cov."""
        g = self.gt
        if self.kind == "skidpad":
            geo, diag = fit_skidpad(cones, labels, pose, self.layout,
                                    init=self.prev_centres if refine else None, track_id=g.track_id + "~est",
                                    cov=cov if cov is not None and len(cov) == len(cones) else None)
            self.prev_centres = (geo.c_right, geo.c_left)
            course = SkidpadCourse(geo, self.vehicle, driver=g.driver, scoring=g.scoring, transitions=g.transitions,
                                   run_out_m=g.run_out_m)
            return course, diag
        course, diag = fit_accel(cones, pose, self.layout, self.vehicle, track_id=g.track_id + "~est",
                                 event=g.event)
        return course, diag

    def errors(self, est_course, params: dict) -> dict:
        """How far the estimated course is from GT (for the report)."""
        g = self.gt
        if self.kind == "skidpad":
            a, b = g.geo, est_course.geo
            return {"c_err_m": round(max(float(np.linalg.norm(a.c_right - b.c_right)),
                                         float(np.linalg.norm(a.c_left - b.c_left))), 4),
                    "r_in_err_m": round(b.r_inner - a.r_inner, 4), "r_out_err_m": round(b.r_outer - a.r_outer, 4),
                    "r_path_err_m": round(est_course.radius(params.get("line", 0.0))
                                          - g.radius(params.get("line", 0.0)), 4)}
        # accel: the estimated lane axis against GT at the start and the finish line
        cr = float(g.dir[0] * est_course.dir[1] - g.dir[1] * est_course.dir[0])
        out = {"heading_err_deg": round(math.degrees(math.asin(max(-1.0, min(1.0, cr)))), 4)}
        for name, s in (("lat_err_start_m", 0.0), ("lat_err_finish_m", g.length_m)):
            p = g.start_line + s * g.dir
            q = est_course.start_line + float((p - est_course.start_line) @ est_course.dir) * est_course.dir
            out[name] = round(float((q - p) @ g.normal), 4)
        out["half_width_err_m"] = round(est_course.half_width_m - g.half_width_m, 4)
        return out


# ----------------------------------------------------------------------------------------------- protocols
def static_poses(pose: tuple[float, float, float], look_s: float, hz: float) -> list[tuple[float, float, float,
                                                                                           float]]:
    n = max(1, int(round(look_s * hz)))
    return [(-look_s + k / hz, *pose) for k in range(n)]


def route_poses(route, speed_mps: float, hz: float, t_end: float = 0.0) -> list[tuple[float, float, float, float]]:
    """Poses every speed/hz metres along the route, timed to end at t_end."""
    step = speed_mps / hz
    ss = np.arange(0.0, route.length, step)
    T = len(ss) / hz
    return [(t_end - T + k / hz, *route.pose_at(float(s))) for k, s in enumerate(ss)]


def build_map(detector: ConeDetector, mapper: ConeMapper, loc, poses) -> None:
    """Detections from the TRUE poses, put into the map with the ESTIMATED ones (loc: noise.LocalizationNoise;
    its bias processes advance with the pose times)."""
    for t, x, y, yaw in poses:
        det, lab = detector.detect(x, y, yaw)
        mapper.add(det, lab, loc.pose(x, y, yaw, t))


class OnlineMapping:
    """NoisyEnv perception hook: keeps mapping during the run (detections at the sensor rate)."""

    def __init__(self, detector: ConeDetector, mapper: ConeMapper):
        self.det, self.mapper = detector, mapper
        self.next_t: float | None = None

    def on_frame(self, true_obs, est_pose) -> None:
        if self.next_t is not None and true_obs.t < self.next_t - 1e-9:
            return
        self.next_t = true_obs.t + 1.0 / self.det.cfg.hz
        det, lab = self.det.detect(true_obs.x, true_obs.y, true_obs.yaw)
        self.mapper.add(det, lab, est_pose)


def _takes_two(fn) -> bool:
    """True when fn accepts a second positional argument (set_path(path, course) vs set_path(path))."""
    import inspect
    try:
        ps = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(p.kind is p.VAR_POSITIONAL for p in ps):
        return True
    return len([p for p in ps if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]) >= 2


class OnlineRefit:
    """Driver wrapper: every refit_s refits the course on the growing map and swaps the driver's path in place
    (PathDriver family: track + speed profile; other drivers: set_path(path, course) if they have it, so e.g. an
    MPC's corridor follows the new cone map; a set_path that takes one argument gets set_path(path))."""

    def __init__(self, driver, estimator: CourseEstimator, mapper: ConeMapper, params: dict,
                 pose0: tuple[float, float, float], refit_s: float = 1.0):
        self.inner, self.est, self.mapper, self.params = driver, estimator, mapper, params
        self.pose0, self.refit_s = pose0, refit_s
        self.last_t: float | None = None
        self.n_cones = -1
        self.refits = 0
        self.failures = 0
        self.course = None

    @property
    def stop_mode(self):
        return self.inner.stop_mode

    @stop_mode.setter
    def stop_mode(self, v):
        self.inner.stop_mode = v

    def reset(self) -> None:
        self.inner.reset()
        self.last_t = None

    def predicted_time(self) -> float:
        return self.inner.predicted_time()

    def act(self, o):
        if self.last_t is None:
            self.last_t = o.t
        elif o.t - self.last_t >= self.refit_s and not self.inner.stop_mode:
            self.last_t = o.t
            cones, labs, _ = self.mapper.cones()
            if len(cones) != self.n_cones:
                self.n_cones = len(cones)
                try:
                    course, _ = self.est.build(cones, labs, self.pose0, refine=True,
                                               **map_cov_kw(self.mapper, est=self.est))
                    self._swap(course.path(self.params), course)
                    self.course = course
                    self.refits += 1
                except (ValueError, np.linalg.LinAlgError):
                    self.failures += 1
        return self.inner.act(o)

    def _swap(self, path, course=None) -> None:
        d = self.inner
        if hasattr(d, "set_path"):
            if course is not None and _takes_two(d.set_path):
                d.set_path(path, course)
            else:
                d.set_path(path)
            return
        d.track = path
        d.profile = d._profile(path, d.params)

    def __getattr__(self, name):      # trace, log, ... of the wrapped driver
        return getattr(self.inner, name)
