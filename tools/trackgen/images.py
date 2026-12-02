"""PNG and DDS encoders plus a tiny numpy rasterizer (no imaging library in the pixi env).

Images are float arrays (h, w, 4) RGBA in [0, 1], row 0 at the top.
"""
from __future__ import annotations

import struct
import zlib

import numpy as np


# ------------------------------------------------------------------ encoders
def png_bytes(img: np.ndarray) -> bytes:
    """8-bit RGBA PNG."""
    a = np.clip(np.round(np.asarray(img, dtype=float) * 255.0), 0, 255).astype(np.uint8)
    if a.ndim != 3 or a.shape[2] != 4:
        raise ValueError("expected (h, w, 4)")
    h, w = a.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, w * 4)], axis=1).tobytes()

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def png_size(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        raise ValueError("not a PNG")
    return struct.unpack(">II", data[16:24])


def _downsample(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    h2, w2 = max(1, h // 2), max(1, w // 2)
    if h == 1 or w == 1:
        return a.reshape(h2, h // h2, w2, w // w2, 4).mean(axis=(1, 3))
    return a[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2, 4).mean(axis=(1, 3))


def dds_bytes(img: np.ndarray, mipmaps: bool = True) -> bytes:
    """Uncompressed 32-bit BGRA DDS (DDPF_RGB | DDPF_ALPHAPIXELS) with a full box-filtered mip chain.
    Width and height must be powers of two."""
    a = np.clip(np.asarray(img, dtype=float), 0.0, 1.0)
    h, w = a.shape[:2]
    if w & (w - 1) or h & (h - 1):
        raise ValueError("DDS texture size must be a power of two")
    levels = [a]
    while mipmaps and (levels[-1].shape[0] > 1 or levels[-1].shape[1] > 1):
        levels.append(_downsample(levels[-1]))
    flags = 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | (0x20000 if len(levels) > 1 else 0)
    caps = 0x1000 | ((0x8 | 0x400000) if len(levels) > 1 else 0)
    header = struct.pack("<4s7I44x", b"DDS ", 124, flags, h, w, w * 4, 0, len(levels))
    pixel_format = struct.pack("<8I", 32, 0x41, 0, 32, 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
    header += pixel_format + struct.pack("<5I", caps, 0, 0, 0, 0)
    assert len(header) == 128
    body = bytearray()
    for lv in levels:
        q = np.clip(np.round(lv * 255.0), 0, 255).astype(np.uint8)
        body += q[:, :, [2, 1, 0, 3]].tobytes()   # RGBA -> BGRA
    return bytes(header) + bytes(body)


def dds_info(data: bytes) -> dict:
    if data[:4] != b"DDS " or struct.unpack_from("<I", data, 4)[0] != 124:
        raise ValueError("not a DDS file")
    _, flags, h, w, pitch, depth, mips = struct.unpack_from("<7I", data, 4)
    pf_size, pf_flags, fourcc, bits = struct.unpack_from("<4I", data, 76)
    expect = 128 + sum(max(1, w >> i) * max(1, h >> i) * 4 for i in range(max(1, mips)))
    return {"width": w, "height": h, "mips": mips, "bits": bits, "fourcc": fourcc, "pf_flags": pf_flags,
            "size_ok": len(data) == expect}


# ------------------------------------------------------------------ raster
class Canvas:
    """World-to-pixel canvas: x east to the right, y north up."""

    def __init__(self, width: int, height: int, x_min: float, y_max: float, m_per_px: float,
                 background=(0.0, 0.0, 0.0, 0.0)):
        self.w, self.h = width, height
        self.x_min, self.y_max, self.s = x_min, y_max, m_per_px
        self.img = np.empty((height, width, 4), dtype=float)
        self.img[:] = background
        jj, ii = np.meshgrid(np.arange(width), np.arange(height))
        self.wx = x_min + (jj + 0.5) * m_per_px
        self.wy = y_max - (ii + 0.5) * m_per_px

    def _blend(self, mask: np.ndarray, rgba) -> None:
        c = np.asarray(rgba, dtype=float)
        a = (mask * c[3])[..., None]
        out = self.img
        out[..., :3] = out[..., :3] * (1 - a) + c[:3] * a
        out[..., 3:] = out[..., 3:] * (1 - a) + a

    def rect(self, x0: float, y0: float, x1: float, y1: float, rgba) -> None:
        m = (self.wx >= min(x0, x1)) & (self.wx <= max(x0, x1)) & (self.wy >= min(y0, y1)) & (self.wy <= max(y0, y1))
        self._blend(m.astype(float), rgba)

    def disks(self, pts: np.ndarray, radius_m: float, rgba) -> None:
        r = max(radius_m, 0.75 * self.s)
        mask = np.zeros((self.h, self.w))
        for x, y in np.asarray(pts, dtype=float).reshape(-1, 2):
            j0, j1 = int((x - r - self.x_min) / self.s) - 1, int((x + r - self.x_min) / self.s) + 2
            i0, i1 = int((self.y_max - y - r) / self.s) - 1, int((self.y_max - y + r) / self.s) + 2
            j0, i0 = max(j0, 0), max(i0, 0)
            j1, i1 = min(j1, self.w), min(i1, self.h)
            if j0 >= j1 or i0 >= i1:
                continue
            d = np.hypot(self.wx[i0:i1, j0:j1] - x, self.wy[i0:i1, j0:j1] - y)
            mask[i0:i1, j0:j1] = np.maximum(mask[i0:i1, j0:j1], np.clip((r - d) / self.s + 0.5, 0, 1))
        self._blend(mask, rgba)

    def polyline(self, pts: np.ndarray, width_m: float, rgba, closed: bool = False) -> None:
        p = np.asarray(pts, dtype=float).reshape(-1, 2)
        if closed:
            p = np.vstack([p, p[:1]])
        hw = max(0.5 * width_m, 0.6 * self.s)
        mask = np.zeros((self.h, self.w))
        for a, b in zip(p[:-1], p[1:]):
            lo, hi = np.minimum(a, b) - hw, np.maximum(a, b) + hw
            j0, j1 = max(int((lo[0] - self.x_min) / self.s) - 1, 0), min(int((hi[0] - self.x_min) / self.s) + 2, self.w)
            i0, i1 = max(int((self.y_max - hi[1]) / self.s) - 1, 0), min(int((self.y_max - lo[1]) / self.s) + 2, self.h)
            if j0 >= j1 or i0 >= i1:
                continue
            px, py = self.wx[i0:i1, j0:j1], self.wy[i0:i1, j0:j1]
            ab = b - a
            t = np.clip(((px - a[0]) * ab[0] + (py - a[1]) * ab[1]) / max(ab @ ab, 1e-12), 0, 1)
            d = np.hypot(px - (a[0] + t * ab[0]), py - (a[1] + t * ab[1]))
            mask[i0:i1, j0:j1] = np.maximum(mask[i0:i1, j0:j1], np.clip((hw - d) / self.s + 0.5, 0, 1))
        self._blend(mask, rgba)


# ------------------------------------------------------------------ textures
def noise_texture(size: int, base_rgb, amp: float, seed: int, grain: int = 4) -> np.ndarray:
    """Tileable value noise: fine grain plus a softer large-scale variation."""
    rng = np.random.default_rng(seed)
    fine = rng.normal(0.0, 1.0, (size, size))
    coarse = rng.normal(0.0, 1.0, (size // grain, size // grain))
    coarse = np.kron(coarse, np.ones((grain, grain)))
    # wrap-around box blur keeps the texture tileable
    for _ in range(2):
        coarse = 0.25 * (np.roll(coarse, 1, 0) + np.roll(coarse, -1, 0) + np.roll(coarse, 1, 1) + np.roll(coarse, -1, 1))
    n = 0.6 * fine + 0.8 * coarse / max(coarse.std(), 1e-9)
    img = np.empty((size, size, 4))
    img[..., :3] = np.clip(np.asarray(base_rgb, dtype=float) * (1.0 + amp * n[..., None]), 0, 1)
    img[..., 3] = 1.0
    return img


def solid_texture(rgb, size: int = 4) -> np.ndarray:
    img = np.ones((size, size, 4))
    img[..., :3] = rgb
    return img


def cone_texture(body_rgb, stripe_rgb, stripes: list[tuple[float, float]], height_px: int = 64) -> np.ndarray:
    """Vertical colour strip for a cone: v = 0 at the top of the image is the cone tip (see meshes.cone)."""
    img = np.ones((height_px, 4, 4))
    img[..., :3] = body_rgb
    h = 1.0 - (np.arange(height_px) + 0.5) / height_px      # height fraction of each row (1 = tip)
    for lo, hi in stripes:
        img[(h >= lo) & (h <= hi), :, :3] = stripe_rgb
    return img
