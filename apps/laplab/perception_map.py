"""Map-stage handling of cone-on-ray ghosts (docs/17 section 9.2): a LiDAR cone detector puts a second, spurious
cluster on the sensor ray of a real cone, mostly about +1 m behind it (mixed pixels / beam divergence), at a new
place each frame. In a map those land next to the real cones and pull the ring / lane fits.

Two filters, both GT-free and usable live:
- `shadow_filter` (one scan): of two detections on (nearly) the same sensor ray, between `dr_min` and `dr_max`
  apart, the farther one is dropped. Two real cones that close on one ray mostly occlude each other anyway.
- `GhostAwareMapper` (ConeMapper): every hit records whether, at that moment, the detection lay in the ray shadow
  of a nearer, better established map cone (or of a nearer detection of the same scan). A map cone whose hits are
  mostly shadowed is reported as a ghost and left out of `cones()`; `ghosts()` lists them.
"""
from __future__ import annotations

import math

import numpy as np

from perception import ConeMapper


def shadow_mask(xy: np.ndarray, sensor_xy=(0.5, 0.0), tol_deg: float = 1.5, dr_min: float = 0.25,
                dr_max: float = 3.5, ref_xy: np.ndarray | None = None) -> np.ndarray:
    """True for each point of xy (car frame) lying behind a nearer point of ref_xy (default: xy itself) on the
    same sensor ray: |bearing difference| <= tol_deg (or a lateral offset <= 0.15 m at that range, for near
    cones) and dr_min <= range difference <= dr_max."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    ref = xy if ref_xy is None else np.asarray(ref_xy, float).reshape(-1, 2)
    if len(xy) == 0 or len(ref) == 0:
        return np.zeros(len(xy), bool)
    s = np.asarray(sensor_xy, float)
    d, e = xy - s, ref - s
    r, b = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    rr, br = np.hypot(e[:, 0], e[:, 1]), np.arctan2(e[:, 1], e[:, 0])
    db = np.abs((b[:, None] - br[None, :] + math.pi) % (2 * math.pi) - math.pi)
    lat = db * rr[None, :]
    same_ray = (db <= math.radians(tol_deg)) | (lat <= 0.15)
    dr = r[:, None] - rr[None, :]
    return (same_ray & (dr >= dr_min) & (dr <= dr_max)).any(axis=1)


def shadow_filter(xy: np.ndarray, labels=None, sensor_xy=(0.5, 0.0), **kw):
    """(xy, labels) without the detections in the ray shadow of a nearer detection of the same scan."""
    keep = ~shadow_mask(xy, sensor_xy, **kw)
    xy = np.asarray(xy, float).reshape(-1, 2)[keep]
    return (xy, [lab for lab, k in zip(labels, keep) if k]) if labels is not None else (xy, None)


class GhostAwareMapper(ConeMapper):
    """ConeMapper that also counts, per map cone, the hits made while the detection was in a ray shadow (of a
    nearer detection in the scan or of a nearer map cone with at least `strong_hits` hits). cones() leaves out
    the cones with shadowed_hits / hits > max_shadow_frac; with frame_filter the shadowed detections of a scan
    are not added at all (they still count against the cone they would have joined)."""

    def __init__(self, gate_m: float = 0.6, min_hits: int = 3, sensor_x_m: float = 0.5, max_shadow_frac: float = 0.5,
                 strong_hits: int = 5, frame_filter: bool = True, **shadow_kw):
        super().__init__(gate_m, min_hits)
        self.sensor_x, self.max_shadow_frac, self.strong_hits = sensor_x_m, max_shadow_frac, strong_hits
        self.frame_filter, self.shadow_kw = frame_filter, shadow_kw
        self.shadowed = np.zeros(0, dtype=int)
        self.dropped = 0

    def _to_car(self, w: np.ndarray, pose) -> np.ndarray:
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        d = w - [x, y]
        return np.column_stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]])

    def add(self, det_car: np.ndarray, labels: list[str], pose: tuple[float, float, float]) -> None:
        det = np.asarray(det_car, float).reshape(-1, 2)
        sxy = (self.sensor_x, 0.0)
        sh = shadow_mask(det, sxy, **self.shadow_kw)
        if len(self.n) and len(det):
            strong = self.n >= self.strong_hits
            if strong.any():
                ref = self._to_car(self.sum[strong] / self.n[strong][:, None], pose)
                sh |= shadow_mask(det, sxy, ref_xy=ref, **self.shadow_kw)
        # associate everything (so a shadowed detection still marks the cone it belongs to), then add
        n0 = len(self.n)
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        w = np.column_stack([x + c * det[:, 0] - s * det[:, 1], y + s * det[:, 0] + c * det[:, 1]]) if len(det) else det
        idx = self._associate(w)
        keep = ~sh if self.frame_filter else np.ones(len(det), bool)
        for i in np.nonzero(sh)[0]:
            if idx[i] >= 0:
                self.shadowed[idx[i]] += 1
        self.dropped += int((~keep).sum())
        super().add(det[keep], [lab for lab, k in zip(labels, keep) if k], pose)
        if len(self.n) > len(self.shadowed):
            self.shadowed = np.append(self.shadowed, np.zeros(len(self.n) - len(self.shadowed), int))
        # new cones started by a kept-but-shadowed detection (frame_filter off) carry their shadowed hit
        if not self.frame_filter and len(self.n) > n0:
            w_new = self.sum[n0:] / self.n[n0:, None]
            for k, p in enumerate(w_new):
                j = int(np.argmin(((w - p) ** 2).sum(axis=1)))
                if sh[j]:
                    self.shadowed[n0 + k] += 1

    def _associate(self, w: np.ndarray) -> np.ndarray:
        idx = np.full(len(w), -1)
        if not len(self.n) or not len(w):
            return idx
        mean = self.sum / self.n[:, None]
        d2 = ((w[:, None, :] - mean[None, :, :]) ** 2).sum(axis=2)
        k = d2.argmin(axis=1)
        ok = d2[np.arange(len(w)), k] <= self.gate * self.gate
        idx[ok] = k[ok]
        return idx

    def _ghost(self) -> np.ndarray:
        hits = np.maximum(self.n + self.shadowed * (1 if self.frame_filter else 0), 1)
        return self.shadowed / hits > self.max_shadow_frac

    def _mask(self, min_hits: int | None = None) -> np.ndarray:
        return (self.n >= (self.min_hits if min_hits is None else min_hits)) & ~self._ghost()

    def cones(self, min_hits: int | None = None):
        m = self._mask(min_hits)
        if not m.any():
            return np.zeros((0, 2)), [], np.zeros(0, dtype=int)
        xy = self.sum[m] / self.n[m][:, None]
        labs = [max(v, key=v.get) for v, keep in zip(self.votes, m) if keep]
        return xy, labs, self.n[m]

    def ghosts(self) -> np.ndarray:
        m = self._ghost() & (self.n >= 1)
        return self.sum[m] / self.n[m][:, None] if m.any() else np.zeros((0, 2))
