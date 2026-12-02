"""Procedural cone course in the style of FS autocross/trackdrive layouts (seeded, deterministic).

The lap is a chain of primitives (straights, constant-radius arcs, a slalom straight) started on a
north-heading start straight. A required set of features (hairpin, slalom, chicane, decreasing-radius turn,
constant turns) is shuffled and joined by short straights; the loop is closed with a Dubins
arc-straight-arc path back to the start pose. Candidates are rejected until every rule holds.

Rules applied (FS rules for autocross/trackdrive and the KSAE driverless rules in docs/formula, art. 41):
- straights <= 80 m (consecutive straights and slalom straights are counted as one run)
- constant turns <= 50 m diameter (radius <= 25 m)
- hairpins >= 9 m outer diameter (FS) and minimum turning radius 9 m (KSAE): every centreline radius >= 9 m
- slalom cones in a straight line, 7.5-12 m apart
- minimum track width 3 m (default 4 m, 6 m through the slalom so a car can pass beside a cone)
- lap length about 200-500 m (generator keeps it in [min_length, max_length])
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

TWO_PI = 2.0 * math.pi


@dataclass
class EnduranceConfig:
    width_m: float = 4.0
    slalom_width_m: float = 6.0
    hairpin_radius_m: float = 9.0
    min_radius_m: float = 9.0
    max_radius_m: float = 25.0          # constant turns <= 50 m diameter
    max_straight_m: float = 80.0
    slalom_spacing_m: tuple[float, float] = (8.0, 11.0)   # inside the 7.5-12 m rule
    slalom_cones: tuple[int, int] = (4, 6)
    min_length_m: float = 330.0
    max_length_m: float = 480.0
    start_straight_m: tuple[float, float] = (32.0, 45.0)
    start_line_s_m: float = 14.0        # start line this far into the start straight
    zone_w_m: float = 160.0             # bounding box the lap must fit into (x)
    zone_h_m: float = 185.0             # (y)
    clearance_m: float = 5.0            # free space between the cone lines of different parts of the lap
    direction: str = "ccw"
    max_attempts: int = 4000


@dataclass
class Seg:
    kind: str                 # 'line' | 'arc'
    length: float             # metres along the centreline
    radius: float = 0.0       # arc radius
    turn: float = 0.0         # signed heading change (rad, + = left)
    width: float = 4.0
    feature: str = ""
    slalom_s: list[float] = field(default_factory=list)   # cone positions from the segment start


def line(L: float, width: float, feature: str = "") -> Seg:
    return Seg("line", L, width=width, feature=feature)


def arc(R: float, turn: float, width: float, feature: str = "") -> Seg:
    return Seg("arc", abs(turn) * R, radius=R, turn=turn, width=width, feature=feature)


def advance(pose: tuple[float, float, float], seg: Seg, s: float | None = None) -> tuple[float, float, float]:
    """Pose after travelling `s` (default: the whole segment) along `seg` from `pose`."""
    x, y, h = pose
    s = seg.length if s is None else s
    if seg.kind == "line":
        return x + s * math.cos(h), y + s * math.sin(h), h
    sgn = 1.0 if seg.turn > 0 else -1.0
    cx, cy = x - sgn * seg.radius * math.sin(h), y + sgn * seg.radius * math.cos(h)
    dh = sgn * s / seg.radius
    h2 = h + dh
    return cx + sgn * seg.radius * math.sin(h2), cy - sgn * seg.radius * math.cos(h2), h2


def _mod(a: float) -> float:
    return a % TWO_PI


def dubins_csc(p0: tuple[float, float, float], p1: tuple[float, float, float], R: float) -> list[tuple]:
    """Arc-straight-arc paths (LSL, RSR, LSR, RSL) from pose p0 to pose p1: [(turn0, straight, turn1)]."""
    x0, y0, h0 = p0
    x1, y1, h1 = p1
    out = []
    for d0 in (1, -1):
        for d1 in (1, -1):
            c0 = np.array([x0 - d0 * R * math.sin(h0), y0 + d0 * R * math.cos(h0)])
            c1 = np.array([x1 - d1 * R * math.sin(h1), y1 + d1 * R * math.cos(h1)])
            v = c1 - c0
            D = float(np.hypot(*v))
            alpha = math.atan2(v[1], v[0])
            if d0 == d1:
                phi, p = alpha, D
            else:
                if D < 2 * R:
                    continue
                p = math.sqrt(D * D - 4 * R * R)
                phi = alpha + d0 * math.asin(2 * R / D)
            t0 = _mod(phi - h0) if d0 > 0 else _mod(h0 - phi)
            t1 = _mod(h1 - phi) if d1 > 0 else _mod(phi - h1)
            out.append((d0 * t0, p, d1 * t1))
    return out


# ------------------------------------------------------------------ features
def _features(rng: np.random.Generator, cfg: EnduranceConfig) -> list[list[Seg]]:
    w = cfg.width_m

    def sign() -> float:
        return 1.0 if rng.random() < 0.72 else -1.0   # mostly left turns for a counter-clockwise lap

    def turn() -> list[Seg]:
        return [arc(rng.uniform(11.0, cfg.max_radius_m), sign() * math.radians(rng.uniform(60, 130)), w, "turn")]

    def hairpin() -> list[Seg]:
        return [line(rng.uniform(10, 20), w), arc(cfg.hairpin_radius_m, sign() * math.pi, w, "hairpin"),
                line(rng.uniform(10, 20), w)]

    def decreasing() -> list[Seg]:
        s = sign()
        radii = sorted([rng.uniform(19, cfg.max_radius_m), rng.uniform(14, 17), rng.uniform(cfg.min_radius_m + 1, 12)],
                       reverse=True)
        return [arc(r, s * math.radians(rng.uniform(30, 50)), w, "decreasing") for r in radii]

    def chicane() -> list[Seg]:
        s = sign()
        r = rng.uniform(11, 15)
        a = math.radians(rng.uniform(35, 55))
        return [arc(r, s * a, w, "chicane"), line(rng.uniform(1.0, 4.0), w, "chicane"), arc(r, -s * a, w, "chicane")]

    def slalom() -> list[Seg]:
        n = int(rng.integers(cfg.slalom_cones[0], cfg.slalom_cones[1] + 1))
        sp = float(rng.uniform(*cfg.slalom_spacing_m))
        seg = line((n + 1) * sp, cfg.slalom_width_m, "slalom")
        seg.slalom_s = [sp * (k + 1) for k in range(n)]
        return [line(rng.uniform(6, 10), w), seg, line(rng.uniform(6, 10), w)]

    def straight() -> list[Seg]:
        return [line(rng.uniform(25, 55), w, "straight")]

    menu = [hairpin(), slalom(), chicane(), decreasing(), turn(), turn()]
    for _ in range(int(rng.integers(0, 2))):
        menu.append(turn())
    for _ in range(int(rng.integers(1, 3))):
        menu.append(straight())
    order = rng.permutation(len(menu))
    return [menu[i] for i in order]


def _candidate(rng: np.random.Generator, cfg: EnduranceConfig) -> list[Seg] | None:
    w = cfg.width_m
    segs = [line(rng.uniform(*cfg.start_straight_m), w, "start")]
    for feat in _features(rng, cfg):
        if rng.random() < 0.6:
            segs.append(line(rng.uniform(4, 15), w))
        segs.extend(feat)
    pose = (0.0, 0.0, math.pi / 2)
    for s in segs:
        pose = advance(pose, s)
    best = None
    for R in (12.0, 15.0, 18.0, 22.0, 25.0):
        for t0, p, t1 in dubins_csc(pose, (0.0, 0.0, math.pi / 2), R):
            if abs(t0) > 1.6 * math.pi or abs(t1) > 1.6 * math.pi or p > cfg.max_straight_m - 5:
                continue
            L = R * (abs(t0) + abs(t1)) + p
            if best is None or L < best[0]:
                best = (L, R, t0, p, t1)
    if best is None:
        return None
    _, R, t0, p, t1 = best
    if abs(t0) > 1e-9:
        segs.append(arc(R, t0, w, "closing"))
    if p > 1e-9:
        segs.append(line(p, w, "closing"))
    if abs(t1) > 1e-9:
        segs.append(arc(R, t1, w, "closing"))
    return segs


# ------------------------------------------------------------------ sampling and checks
@dataclass
class Sampled:
    xy: np.ndarray          # (n, 2)
    heading: np.ndarray
    width: np.ndarray       # cone-to-cone width (tapered between segments)
    curvature: np.ndarray   # signed, from the primitives
    s: np.ndarray
    seg: np.ndarray         # segment index
    length: float


def sample(segs: list[Seg], step: float = 0.25, start=(0.0, 0.0, math.pi / 2), taper_m: float = 6.0) -> Sampled:
    pts, hs, ws, ks, ss, ids = [], [], [], [], [], []
    pose, s0 = start, 0.0
    for i, seg in enumerate(segs):
        n = max(1, int(math.ceil(seg.length / step)))
        for k in range(n):
            d = seg.length * k / n
            x, y, h = advance(pose, seg, d)
            pts.append((x, y))
            hs.append(h)
            ws.append(seg.width)
            ks.append(0.0 if seg.kind == "line" else math.copysign(1.0 / seg.radius, seg.turn))
            ss.append(s0 + d)
            ids.append(i)
        pose = advance(pose, seg)
        s0 += seg.length
    width = np.array(ws)
    # linear width tapers centred on every width change (periodic)
    total = s0
    s = np.array(ss)
    change = [(s[j], width[j - 1], width[j]) for j in range(len(width)) if width[j] != width[j - 1]]
    if change:
        base = width.copy()
        for sc, w_prev, w_next in change:
            d = (s - sc + total / 2) % total - total / 2
            m = np.abs(d) < taper_m / 2
            base[m] = w_prev + (w_next - w_prev) * (d[m] / taper_m + 0.5)
        width = base
    return Sampled(np.array(pts), np.array(hs), width, np.array(ks), s, np.array(ids), total)


def straight_runs(segs: list[Seg]) -> list[float]:
    """Lengths of maximal straight runs (cyclic)."""
    flags = [s.kind == "line" for s in segs]
    if all(flags):
        return [sum(s.length for s in segs)]
    k0 = flags.index(False)
    order = segs[k0:] + segs[:k0]
    runs, cur = [], 0.0
    for s in order:
        if s.kind == "line":
            cur += s.length
        elif cur > 0:
            runs.append(cur)
            cur = 0.0
    if cur > 0:
        runs.append(cur)
    return runs


def check(segs: list[Seg], cfg: EnduranceConfig) -> tuple[bool, str]:
    smp = sample(segs, step=1.0)
    pose = (0.0, 0.0, math.pi / 2)
    for sg in segs:
        pose = advance(pose, sg)
    if math.hypot(pose[0], pose[1]) > 1e-6 or abs((pose[2] - math.pi / 2 + math.pi) % TWO_PI - math.pi) > 1e-6:
        return False, "not closed"
    if not cfg.min_length_m <= smp.length <= cfg.max_length_m:
        return False, f"length {smp.length:.0f}"
    if max(straight_runs(segs)) > cfg.max_straight_m:
        return False, "straight too long"
    for sg in segs:
        if sg.kind == "arc" and not cfg.min_radius_m - 1e-9 <= sg.radius <= cfg.max_radius_m + 1e-9:
            return False, f"radius {sg.radius:.1f}"
    xy = smp.xy
    span = xy.max(axis=0) - xy.min(axis=0)
    if span[0] > cfg.zone_w_m or span[1] > cfg.zone_h_m:
        return False, "too big"
    area = 0.5 * float((xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]).sum())
    if area <= 0:
        return False, "clockwise"
    # clearance between parts of the lap that are far apart along the track
    d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    ds = np.abs(smp.s[:, None] - smp.s[None, :])
    ds = np.minimum(ds, smp.length - ds)
    need = 0.5 * (smp.width[:, None] + smp.width[None, :]) + cfg.clearance_m
    far = ds > 45.0
    if np.any((d < need) & far):
        return False, "parts of the lap too close"
    return True, "ok"


@dataclass
class EnduranceLayout:
    segs: list[Seg]
    seed: int
    attempts: int
    cfg: EnduranceConfig
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))   # translation applied to the local lap
    mirror: bool = False

    # -------------------------------------------------------------- world-frame products
    def _to_world(self, xy: np.ndarray) -> np.ndarray:
        xy = np.array(xy, dtype=float, copy=True)
        if self.mirror:
            xy[..., 0] *= -1.0
        return xy + self.offset

    def _heading_world(self, h: np.ndarray) -> np.ndarray:
        return (math.pi - h) if self.mirror else h

    def centerline(self, step: float = 1.0) -> dict:
        """Driving-direction centreline starting at the start line: xy, heading, width, curvature, s."""
        smp = sample(self.segs, step=0.05)
        L = smp.length
        n = int(round(L / step))
        s_q = (self.cfg.start_line_s_m + np.arange(n) * (L / n)) % L
        idx = np.searchsorted(smp.s, s_q, side="right") - 1
        # exact positions from the primitives
        xy, h = [], []
        for si, i in zip(s_q, idx):
            seg_i = int(smp.seg[i])
            seg_s0 = smp.s[np.argmax(smp.seg == seg_i)]
            pose0 = self._seg_start(seg_i)
            x, y, hh = advance(pose0, self.segs[seg_i], si - seg_s0)
            xy.append((x, y))
            h.append(hh)
        xy = np.array(xy)
        h = np.array(h)
        width = np.interp(s_q, smp.s, smp.width, period=L)
        kappa = smp.curvature[idx]
        if self.mirror:
            kappa = -kappa
        return {"xy": self._to_world(xy), "heading": self._heading_world(h), "width": width, "curvature": kappa,
                "s": np.arange(n) * (L / n), "length": L}

    def _seg_start(self, i: int) -> tuple[float, float, float]:
        pose = (0.0, 0.0, math.pi / 2)
        for sg in self.segs[:i]:
            pose = advance(pose, sg)
        return pose

    def start_line(self) -> tuple[np.ndarray, float]:
        x, y, h = advance((0.0, 0.0, math.pi / 2), self.segs[0], self.cfg.start_line_s_m)
        return self._to_world(np.array([x, y])), float(self._heading_world(np.array(h)))

    def pose_at_start_offset(self, ds: float) -> tuple[float, float, float]:
        """Pose `ds` metres along the start straight from the start line (negative = behind it)."""
        x, y, h = advance((0.0, 0.0, math.pi / 2), self.segs[0], self.cfg.start_line_s_m + ds)
        p = self._to_world(np.array([x, y]))
        return float(p[0]), float(p[1]), float(self._heading_world(np.array(h)))

    def slalom_cones(self) -> np.ndarray:
        out = []
        for i, sg in enumerate(self.segs):
            if sg.slalom_s:
                p0 = self._seg_start(i)
                for d in sg.slalom_s:
                    x, y, _ = advance(p0, sg, d)
                    out.append((x, y))
        return self._to_world(np.array(out).reshape(-1, 2))

    def features(self) -> list[dict]:
        out, s = [], 0.0
        for sg in self.segs:
            out.append({"kind": sg.kind, "feature": sg.feature, "s0": round(s, 2), "length": round(sg.length, 2),
                        "radius": round(sg.radius, 2) if sg.kind == "arc" else None,
                        "turn_deg": round(math.degrees(sg.turn) * (-1 if self.mirror else 1), 1) if sg.kind == "arc" else 0.0,
                        "width": sg.width, "slalom_s": [round(v, 2) for v in sg.slalom_s]})
            s += sg.length
        return out


def generate(seed: int, cfg: EnduranceConfig | None = None) -> EnduranceLayout:
    cfg = cfg or EnduranceConfig()
    rng = np.random.default_rng(seed)
    reasons: dict[str, int] = {}
    for attempt in range(1, cfg.max_attempts + 1):
        segs = _candidate(rng, cfg)
        if segs is None:
            reasons["no closure"] = reasons.get("no closure", 0) + 1
            continue
        ok, why = check(segs, cfg)
        if ok:
            return EnduranceLayout(segs=segs, seed=seed, attempts=attempt, cfg=cfg, mirror=cfg.direction == "cw")
        key = why.split(" ")[0]
        reasons[key] = reasons.get(key, 0) + 1
    raise RuntimeError(f"no valid endurance layout for seed {seed} in {cfg.max_attempts} attempts: {reasons}")


def boundary_cones(cl: dict, start_line_gap_m: float = 1.6) -> tuple[np.ndarray, list[str]]:
    """Blue (left) and yellow (right) cones along both boundaries of a closed centreline: about 5 m apart on
    straights, closer in turns (0.3 x boundary radius, 2-4 m). Cones closer than `start_line_gap_m` to the
    start line (index 0) are left out for the big orange start-line cones."""
    xy, h, w, k = cl["xy"], cl["heading"], cl["width"], cl["curvature"]
    n_l = np.stack([-np.sin(h), np.cos(h)], axis=1)
    cones, sides = [], []
    for sgn, side in ((1.0, "left"), (-1.0, "right")):
        b = xy + sgn * n_l * (0.5 * w)[:, None]
        seg = np.hypot(*(np.roll(b, -1, axis=0) - b).T)
        s_b = np.concatenate([[0.0], np.cumsum(seg)])
        total = s_b[-1]
        placed = []
        s_next = 0.0
        while s_next < total - 1e-6:
            i = min(int(np.searchsorted(s_b, s_next, side="right") - 1), len(b) - 1)
            t = (s_next - s_b[i]) / max(seg[i], 1e-9)
            p = b[i] + t * (b[(i + 1) % len(b)] - b[i])
            placed.append((s_next, p))
            kap = k[i]
            if abs(kap) < 1e-4:
                spacing = 5.0
            else:
                r_b = 1.0 / abs(kap) - sgn * math.copysign(1.0, kap) * 0.5 * w[i]
                spacing = float(np.clip(0.3 * r_b, 2.0, 4.0))
            s_next += spacing
        # avoid a short gap at the loop closure
        if len(placed) > 2 and total - placed[-1][0] < 0.6 * 5.0 and abs(k[-1]) < 1e-4:
            placed.pop()
        for s_c, p in placed:
            if min(s_c, total - s_c) < start_line_gap_m:
                continue
            cones.append(p)
            sides.append(side)
    return np.array(cones), sides
