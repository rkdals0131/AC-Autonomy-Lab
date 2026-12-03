"""Cone colour from a camera image: project a cone (from LiDAR or a label) into the image, crop, describe the crop
with lighting-robust features, classify with a small softmax regression (numpy).

    box = cone_box(cam, xy_base, top_h)              # (u0, v0, u1, v1) or None
    f = patch_features(rgb, box)                     # (F,) or None (too small / off image)
    clf = ColourClassifier.fit(F, y); clf.predict(F) -> class index, prob

Classes: blue, yellow, orange (orange_large is told from orange by the LiDAR height, not by colour).
Features: per horizontal band of the crop (6 bands, tip to base) the chromaticity (r, g, b over their sum) and the
brightness relative to the crop mean (the white / black stripe), plus a 12-bin hue histogram of the saturated
pixels. Robust to exposure, not to strong colour casts (a real camera needs white balance / its own data).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from perception_sim import CameraModel, cone_radius_at

CLASSES = ("blue", "yellow", "orange")
N_BANDS = 6
N_HUE = 12


def colour_class(label: str) -> int:
    """GT colour string -> class index (-1: not a coloured cone)."""
    lab = label.lower()
    if lab.startswith("orange"):
        return 2
    if lab in ("blue", "right"):
        return 0
    if lab in ("yellow", "left"):
        return 1
    return -1


def cone_box(cam: CameraModel, xy_base: np.ndarray, top_h: float = 0.325, ground_z: float = 0.0,
             margin: float = 0.1) -> tuple[int, int, int, int] | None:
    """Pixel box of a cone standing at xy (base_link) with its tip at top_h: the projected corners of its bounding
    cylinder, grown by `margin` of the size. None when behind the camera or off the image."""
    r = float(cone_radius_at(0.0, top_h > 0.42)) + 0.02
    x, y = float(xy_base[0]), float(xy_base[1])
    a = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    pts = np.array([[x + r * math.cos(t), y + r * math.sin(t), z] for t in a for z in (ground_z, ground_z + top_h)])
    u, v, z = cam.project_base(pts)
    if (z <= 0.05).any():
        return None
    u0, u1, v0, v1 = u.min(), u.max(), v.min(), v.max()
    du, dv = margin * (u1 - u0), margin * (v1 - v0)
    u0, u1, v0, v1 = u0 - du, u1 + du, v0 - dv, v1 + dv
    if u1 < 0 or v1 < 0 or u0 >= cam.width or v0 >= cam.height:
        return None
    return (int(max(0, math.floor(u0))), int(max(0, math.floor(v0))), int(min(cam.width, math.ceil(u1))),
            int(min(cam.height, math.ceil(v1))))


def _hue(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    d = mx - mn + 1e-9
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6.0
    s = (mx - mn) / (mx + 1e-9)
    return h, s


def patch_features(rgb: np.ndarray, box, min_px: int = 3, out_hw: tuple[int, int] = (24, 12)) -> np.ndarray | None:
    if box is None:
        return None
    u0, v0, u1, v1 = box
    if u1 - u0 < min_px or v1 - v0 < min_px:
        return None
    crop = rgb[v0:v1, u0:u1].astype(float) / 255.0
    H, W = out_hw
    ii = np.clip(((np.arange(H) + 0.5) * crop.shape[0] / H).astype(int), 0, crop.shape[0] - 1)
    jj = np.clip(((np.arange(W) + 0.5) * crop.shape[1] / W).astype(int), 0, crop.shape[1] - 1)
    p = crop[ii][:, jj]                                     # (H, W, 3)
    # keep the centre columns (the cone body; the sides are background)
    p = p[:, W // 4: W - W // 4]
    s = p.sum(axis=-1, keepdims=True) + 1e-6
    chrom = p / s
    bright = s[..., 0] / (s.mean() + 1e-6)
    feats = []
    for band in np.array_split(np.arange(H), N_BANDS):
        feats.extend(chrom[band].reshape(-1, 3).mean(axis=0))
        feats.append(bright[band].mean())
    h, sat = _hue(p)
    m = sat > 0.35
    hist = np.histogram(h[m], bins=N_HUE, range=(0, 1))[0].astype(float)
    hist /= max(1.0, float(m.size))
    feats.extend(hist)
    return np.asarray(feats, float)


@dataclass
class ColourClassifier:
    W: np.ndarray
    b: np.ndarray
    mu: np.ndarray
    sd: np.ndarray

    @staticmethod
    def fit(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 400, lr: float = 0.5) -> "ColourClassifier":
        X = np.asarray(X, float)
        y = np.asarray(y, int)
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
        Z = (X - mu) / sd
        K = len(CLASSES)
        W, b = np.zeros((Z.shape[1], K)), np.zeros(K)
        Y = np.eye(K)[y]
        # class weights: balanced
        cw = len(y) / (K * np.maximum(1, np.bincount(y, minlength=K)))
        sw = cw[y][:, None]
        for _ in range(iters):
            P = _softmax(Z @ W + b)
            G = (P - Y) * sw
            W -= lr * (Z.T @ G / len(Z) + l2 * W)
            b -= lr * G.mean(axis=0)
        return ColourClassifier(W, b, mu, sd)

    def proba(self, X: np.ndarray) -> np.ndarray:
        return _softmax(((np.asarray(X, float) - self.mu) / self.sd) @ self.W + self.b)

    def predict(self, X: np.ndarray, min_prob: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        P = self.proba(X)
        k = P.argmax(axis=1)
        p = P.max(axis=1)
        return np.where(p >= min_prob, k, -1), p

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"format": "laplab-cone-colour/1", "classes": CLASSES, "W": self.W.tolist(),
                       "b": self.b.tolist(), "mu": self.mu.tolist(), "sd": self.sd.tolist()}, f)

    @staticmethod
    def load(path) -> "ColourClassifier":
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
        return ColourClassifier(np.array(j["W"]), np.array(j["b"]), np.array(j["mu"]), np.array(j["sd"]))


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
