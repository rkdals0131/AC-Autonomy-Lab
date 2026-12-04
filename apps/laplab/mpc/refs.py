"""Reference data along a driver path for the MPC: curvature, corridor, speed target, as arrays over arc length.

    ref = PathRef.build(path, vehicle, params, course)
    stage = ref.stage(s_abs0, s_rel)       # (N+1, 6): kappa0, dkappa, s_hat, c, hw, v_ref per shooting node

Corridor: course.corridor(path) (cone lines relative to the path, + left; courses.py) when the course has it,
else a local stand-in (path half widths). The MPC keeps its centre of gravity inside the cone lines minus
`margin` = half width + cone radius + clearance, plus the front overhang swinging out on the outside of a turn;
the cone lines are the tightest over the body's length around each point.
Speed target: the path driver's profile (driver.PathDriver._profile: a_lat / a_acc / a_brake / v_max, the course's
ramp windows and friction-circle flag) from the candidate's params, with mpc_* overrides (mpc_a_lat, ...).
Steering-rate cap (A4, `steer_rate`): the wheel angle the path asks for, delta ~ (L + k_us v^2) kappa, changes at
v (L + k_us v^2) |dkappa/ds| (rad/s); where that exceeds rate_frac x the steering rate limit at that speed the speed
is capped (v_max per point of the profile, then the usual braking / acceleration passes), so a slalom is entered at
a speed the steering can reverse at.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

CONE_RADIUS_M = 0.12


def _ray_disc(P, D, c, r):
    """[t0, t1] where |P + t D - c| <= r (D unit), NaN where the line misses."""
    d = P - c
    b = np.einsum("ij,ij->i", d, D)
    disc = b * b - (np.einsum("ij,ij->i", d, d) - r * r)
    sq = np.sqrt(np.where(disc >= 0.0, disc, np.nan))
    return -b - sq, -b + sq


def _ray_slab(P, D, o, axis, lo, hi):
    """[t0, t1] where lo <= (P + t D - o) . axis <= hi (whole line or NaN when parallel)."""
    x0 = (P - o) @ axis
    dv = D @ axis
    with np.errstate(divide="ignore", invalid="ignore"):
        ta, tb = (lo - x0) / dv, (hi - x0) / dv
    t0, t1 = np.minimum(ta, tb), np.maximum(ta, tb)
    par = np.abs(dv) < 1e-12
    inside = (x0 >= lo) & (x0 <= hi)
    t0 = np.where(par, np.where(inside, -np.inf, np.nan), t0)
    t1 = np.where(par, np.where(inside, np.inf, np.nan), t1)
    return t0, t1


def _cap(a, b):
    lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
    bad = ~(lo <= hi)
    return np.where(bad, np.nan, lo), np.where(bad, np.nan, hi)


def skidpad_corridor_fast(course, path, max_m: float = 6.0, step_m: float = 0.02):
    """skidpad.SkidpadCourse.corridor without scanning 300 offsets per point: the lanes (two annuli, the entry
    and exit lanes as capsules, the box at the crossing) cut each normal ray into intervals, the first grid
    offset outside them is found by walking the intervals, and inside_lanes_vec confirms the two grid points
    around it (any ray that disagrees is scanned the original way). Same values as course.corridor(path)."""
    from corridor import Corridor
    g = course.geo
    xy = np.asarray(path.xy, dtype=float)
    nrm = np.stack([-path.seg_dir[:, 1], path.seg_dir[:, 0]], axis=1)
    offs = np.arange(0.0, max_m + 1e-9, step_m)
    n_off = len(offs)
    X, fwd, u = np.asarray(g.crossing, float), np.asarray(g.forward, float), np.asarray(g.u_gate, float)
    out = []
    for sign in (1.0, -1.0):
        D = sign * nrm
        iv = []
        for c in (np.asarray(g.c_right, float), np.asarray(g.c_left, float)):
            a = _ray_disc(xy, D, c, g.r_outer)
            e = _ray_disc(xy, D, c, g.r_inner)
            no_e = np.isnan(e[0])
            iv.append((a[0], np.where(no_e, a[1], np.minimum(a[1], e[0]))))
            iv.append((np.where(no_e, np.nan, np.maximum(a[0], e[1])), np.where(no_e, np.nan, a[1])))
        w = g.entry_half_width
        for a_, b_ in ((np.asarray(course.start_pt, float), X), (X, np.asarray(g.finish, float) + course.run_out_m * fwd)):
            ab = b_ - a_
            L = float(np.hypot(*ab))
            ah = ab / L
            perp = np.array([-ah[1], ah[0]])
            rect = _cap(_ray_slab(xy, D, a_, ah, 0.0, L), _ray_slab(xy, D, a_, perp, -w, w))
            pieces = [rect, _ray_disc(xy, D, a_, w), _ray_disc(xy, D, b_, w)]
            lo = np.fmin(np.fmin(pieces[0][0], pieces[1][0]), pieces[2][0])
            hi = np.fmax(np.fmax(pieces[0][1], pieces[1][1]), pieces[2][1])
            iv.append((lo, hi))
        iv.append(_cap(_ray_slab(xy, D, X, fwd, -3.0, 3.0), _ray_slab(xy, D, X, u, -w, w)))
        LO = np.stack([v[0] for v in iv], axis=1)
        HI = np.stack([v[1] for v in iv], axis=1)
        i = np.zeros(len(xy), dtype=int)
        for _ in range(2 * LO.shape[1] + 2):        # walk: jump past every interval covering the grid point
            t = offs[np.minimum(i, n_off - 1)][:, None]
            cov = (LO <= t) & (t <= HI) & (i < n_off)[:, None]
            if not cov.any():
                break
            hi_c = np.where(cov, np.minimum(HI, max_m + step_m), 0.0)   # inf / NaN never reach the cast
            nxt = np.where(cov, np.floor(hi_c / step_m).astype(np.int64) + 1, 0).max(axis=1)
            i = np.where(cov.any(axis=1), np.maximum(nxt, i + 1), i)
            i = np.minimum(i, n_off)
        while True:                                  # a grid point past hi can still sit at hi (rounding)
            t = offs[np.minimum(i, n_off - 1)][:, None]
            cov = ((LO <= t) & (t <= HI)).any(axis=1) & (i < n_off)
            if not cov.any():
                break
            i = np.where(cov, i + 1, i)
        fo = i
        # confirm with the lanes themselves: offs[fo - 1] inside, offs[fo] outside
        chk_in = fo > 0
        chk_out = fo < n_off
        pin = xy + (D * offs[np.maximum(fo - 1, 0)][:, None])
        pout = xy + (D * offs[np.minimum(fo, n_off - 1)][:, None])
        ok_in = np.where(chk_in, course.inside_lanes_vec(pin), True)
        ok_out = np.where(chk_out, ~course.inside_lanes_vec(pout), True)
        bad = np.flatnonzero(~(ok_in & ok_out))
        fo = fo.copy()
        if bad.size:                  # a boundary on a grid point (a tie): look at the few points around it
            win = np.clip(fo[bad][:, None] + np.arange(-3, 3)[None, :], 0, n_off - 1)
            pts = xy[bad][:, None, :] + offs[win][:, :, None] * D[bad][:, None, :]
            ins = course.inside_lanes_vec(pts.reshape(-1, 2)).reshape(len(bad), win.shape[1])
            k = np.argmin(ins, axis=1)
            # trusted when the window starts inside (all before it is covered by a margin) and leaves it
            good = ins[:, 0] & ~ins.all(axis=1)
            fo[bad[good]] = win[good, k[good]]
            bad = bad[~good]
        if bad.size:
            pts = xy[bad][:, None, :] + offs[None, :, None] * D[bad][:, None, :]
            ins = course.inside_lanes_vec(pts.reshape(-1, 2)).reshape(len(bad), n_off)
            fo[bad] = np.where(ins.all(axis=1), n_off, np.argmin(ins, axis=1))
        edge = np.where(fo > 0, (fo - 0.5) * step_m, 0.0)
        out.append(sign * np.minimum(edge, max_m))
    return Corridor(s=np.asarray(path.s, dtype=float).copy(), left=out[0], right=out[1], closed=False,
                    length=float(path.length))


def course_corridor(course, path) -> tuple[np.ndarray, np.ndarray, str]:
    """(left, right) cone-line offsets at the path points and where they came from."""
    if course is not None and hasattr(course, "corridor"):
        try:
            fast = type(course).__name__ == "SkidpadCourse"
            c = skidpad_corridor_fast(course, path) if fast else course.corridor(path)
            left = np.interp(path.s, c.s, c.left)
            right = np.interp(path.s, c.s, c.right)
            return left, right, "course"
        except Exception:  # noqa: BLE001 - fall back to the local stand-in
            pass
    # local stand-in: the path's own half widths (Track: meaningful only for centerline paths; Route: wide)
    wl = np.asarray(getattr(path, "width_l", np.full(path.n, 2.0)), float)
    wr = np.asarray(getattr(path, "width_r", np.full(path.n, 2.0)), float)
    return np.minimum(wl, 5.0), -np.minimum(wr, 5.0), "path"


@dataclass
class PathRef:
    s: np.ndarray           # arc length of the path points
    kappa: np.ndarray
    left: np.ndarray        # cone-line offsets (+ left)
    right: np.ndarray
    v_ref: np.ndarray
    length: float
    closed: bool
    margin: float           # half width + cone radius + clearance (m)
    overhang: float         # front of the car ahead of the centre of gravity (m)
    source: str = ""

    @staticmethod
    def build(path, vehicle, params: dict, course=None, lr: float = 0.75, clearance: float | None = None,
              v_scale: float | None = None, ay_table: np.ndarray | None = None, steer_rate=None,
              rate_frac: float = 0.0) -> "PathRef":
        """ay_table: (2, k) speed -> lateral acceleration limit; the profile's a_lat is capped at it (a fixed
        point over the profile speeds). steer_rate: wheel-angle rate limit (rad/s), a float or v -> rad/s;
        with rate_frac > 0 the speed is capped where the path's steering would need more than rate_frac of it."""
        p = dict(params)
        # mpc_a_lat <= 0: no lateral limit of its own; the model's steady-state limit (ay_table) sets the speed
        model_lat = ay_table is not None and float(p.get("mpc_a_lat", 1.0)) <= 0.0
        for k in ("a_lat", "a_acc", "a_brake", "v_max"):
            if f"mpc_{k}" in p and not (k == "a_lat" and model_lat):
                p[k] = p[f"mpc_{k}"]
        if model_lat:
            p["a_lat"] = float(np.max(ay_table[1]))
        prof = path_profile(path, p)
        if ay_table is not None:
            a0 = float(p["a_lat"])
            for _ in range(3):
                a_new = np.minimum(a0, np.interp(prof, ay_table[0], ay_table[1]))
                if np.array_equal(np.broadcast_to(p["a_lat"], a_new.shape), a_new):
                    break                 # a fixed point already: the profile would come out the same
                p["a_lat"] = a_new
                prof = path_profile(path, p)
        if steer_rate is not None and rate_frac > 0.0:
            cap = rate_cap(path, steer_rate, rate_frac, vehicle.wheelbase_m, float(p.get("k_us", 0.0)), prof)
            if np.isfinite(cap).any():
                p["v_max"] = np.minimum(float(np.max(np.atleast_1d(p["v_max"]))), cap)
                prof = path_profile(path, p)
        prof = prof * float(v_scale if v_scale is not None else p.get("mpc_v_scale", 1.0))
        left, right, src = course_corridor(course, path)
        # the body spans [s - back, s + ahead] around the centre of gravity: a cone anywhere along it bounds the
        # centre's offset (the nodes sample the corridor ~1 m apart, a slalom gate is only a few metres long)
        ahead = max(vehicle.front_m - lr, 0.5)
        back = lr + float(getattr(vehicle, "rear_m", 0.45))
        left, right = _body_window(np.asarray(path.s, float), left, right, ahead, back, not hasattr(path, "closed")
                                   or bool(getattr(path, "closed", True)), float(path.length))
        clear = float(clearance if clearance is not None else p.get("mpc_clearance", 0.10))
        return PathRef(s=np.asarray(path.s, float), kappa=np.asarray(path.curvature, float), left=left, right=right,
                       v_ref=np.asarray(prof, float), length=float(path.length), closed=not hasattr(path, "closed")
                       or bool(getattr(path, "closed", True)), margin=vehicle.half_width_m + CONE_RADIUS_M + clear,
                       overhang=max(vehicle.front_m - lr, 0.5), source=src)

    def _q(self, s: np.ndarray) -> np.ndarray:
        if self.closed:
            return np.mod(s, self.length)
        return np.clip(s, 0.0, self.s[-1])

    def _interp(self, arr: np.ndarray, s: np.ndarray) -> np.ndarray:
        q = self._q(s)
        if self.closed:
            return np.interp(q, self.s, arr, period=self.length)
        return np.interp(q, self.s, arr)

    def kappa_at(self, s: np.ndarray) -> np.ndarray:
        k = self._interp(self.kappa, s)
        if not self.closed:
            k = np.where(s > self.s[-1], 0.0, k)
        return k

    def stage(self, s0: float, s_rel: np.ndarray, ds: float = 0.5) -> np.ndarray:
        """Track part of the OCP parameters at the nodes: s_rel = predicted arc length of each node relative to
        the current projection s0."""
        s_abs = s0 + s_rel
        k0 = self.kappa_at(s_abs)
        dk = (self.kappa_at(s_abs + ds) - self.kappa_at(s_abs - ds)) / (2.0 * ds)
        left = self._interp(self.left, s_abs)
        right = self._interp(self.right, s_abs)
        # the front overhang swings out on the outside of a turn: ~ a^2 |kappa| / 2
        swing = 0.5 * self.overhang ** 2 * np.abs(k0)
        lo = right + self.margin + np.where(k0 > 0, swing, 0.0)
        hi = left - self.margin - np.where(k0 < 0, swing, 0.0)
        c = 0.5 * (lo + hi)
        hw = np.maximum(0.5 * (hi - lo), 0.05)
        v = self._interp(self.v_ref, s_abs)
        return np.stack([k0, dk, s_rel, c, hw, v], axis=1)

    def v_at(self, s: float) -> float:
        return float(self._interp(self.v_ref, np.array([s]))[0])


def speed_profile_fast(track, a_lat, a_acc: float, a_brake: float, v_max, v_min: float = 3.0,
                       friction_circle: bool = False) -> np.ndarray:
    """driver.speed_profile, the same operations in the same order on Python floats (numpy scalar indexing in
    the passes was most of its time): the same values, 5-10x faster."""
    from driver import FC_FLOOR
    k = np.abs(track.curvature)
    v = np.minimum(v_max, np.sqrt(a_lat / np.maximum(k, 1e-6)))
    v = np.maximum(v, v_min).tolist()
    n = int(track.n)
    ds = np.asarray(track.seg_len, dtype=float).tolist()
    kl = k.tolist()
    al = np.maximum(np.broadcast_to(np.asarray(a_lat, dtype=float), (n,)), 1e-6).tolist()
    sqrt = math.sqrt
    fl = float(FC_FLOOR)
    # share (friction circle) inlined: u = min(1, v^2 k / max(a_lat, 1e-6)), max(FC_FLOOR, sqrt(max(0, 1 - u^2)))
    fc = bool(friction_circle)
    closed = getattr(track, "closed", True)
    ab2, aa2 = 2.0 * a_brake, 2.0 * a_acc
    for _ in range(2 if closed else 1):
        for i in range(n - 1 if closed else n - 2, -1, -1):
            j = i + 1 if i + 1 < n else 0
            vj = v[j]
            v2 = vj * vj
            if fc:
                x = v2 * kl[j] / al[j]
                u = x if x < 1.0 else 1.0
                y = 1.0 - u * u
                r = sqrt(y if y > 0.0 else 0.0)
                c = sqrt(v2 + ab2 * (r if r > fl else fl) * ds[i])
            else:
                c = sqrt(v2 + ab2 * 1.0 * ds[i])
            if c < v[i]:
                v[i] = c
    if not closed:
        v[0] = min(v[0], v_min)
    for _ in range(2 if closed else 1):
        for i in (range(n) if closed else range(1, n)):
            j = i - 1 if i > 0 else n - 1
            vj = v[j]
            v2 = vj * vj
            if fc:
                x = v2 * kl[j] / al[j]
                u = x if x < 1.0 else 1.0
                y = 1.0 - u * u
                r = sqrt(y if y > 0.0 else 0.0)
                c = sqrt(v2 + aa2 * (r if r > fl else fl) * ds[j])
            else:
                c = sqrt(v2 + aa2 * 1.0 * ds[j])
            if c < v[i]:
                v[i] = c
    return np.array(v, dtype=float)


def path_profile(track, p: dict) -> np.ndarray:
    """driver.PathDriver._profile (ramp windows, friction-circle flag) on speed_profile_fast."""
    windows = [w for w in (getattr(track, "ramp_windows", None) or []) if p.get(w[0], 1.0) < 1.0]

    def a_lat_with(ws):
        a = np.full(track.n, p["a_lat"])
        for name, s0, s1, after_only in ws:
            f = np.clip((track.s - s0) / max(s1 - s0, 1e-6), 0.0, 1.0)
            scale = p[name] + (1.0 - p[name]) * f
            if after_only:
                scale = np.where(track.s >= s0, scale, 1.0)
            a = np.minimum(a, p["a_lat"] * scale)
        return a

    fc = bool(getattr(track, "friction_circle", False))
    prof = speed_profile_fast(track, a_lat_with(windows), p["a_acc"], p["a_brake"], p["v_max"], friction_circle=fc)
    for w in windows:
        if w[3]:
            free = speed_profile_fast(track, a_lat_with([x for x in windows if x is not w]), p["a_acc"],
                                      p["a_brake"], p["v_max"], friction_circle=fc)
            prof = np.where(track.s < w[1], free, prof)
    from driver import stop_cap
    return stop_cap(track, prof, p["a_brake"])


def rate_cap(path, steer_rate, rate_frac: float, wheelbase: float, k_us: float, prof: np.ndarray,
             window_m: float = 2.0) -> np.ndarray:
    """Speed cap per path point (inf where none): v (L + k_us v^2) |dkappa/ds| <= rate_frac x steer_rate(v).
    dkappa/ds of the curvature smoothed over window_m (a car length: the steering follows the path's curvature
    over the body, not point by point). steer_rate(v) is evaluated at the profile speed (the cap only lowers it)."""
    s = np.asarray(path.s, float)
    k = np.asarray(path.curvature, float)
    ds = float(np.mean(np.diff(s))) if len(s) > 1 else 1.0
    w = max(1, int(round(window_m / max(ds, 1e-3))))
    closed = not hasattr(path, "closed") or bool(getattr(path, "closed", True))
    if w > 1:
        ker = np.ones(w) / w
        k = np.convolve(np.concatenate([k[-w:], k, k[:w]]), ker, "same")[w:-w] if closed and len(k) > 2 * w             else np.convolve(k, ker, "same")
    dk = np.abs(np.gradient(k, s))
    rate = np.array([float(steer_rate(float(v))) for v in prof]) if callable(steer_rate)         else np.full(len(s), float(steer_rate))
    budget = rate_frac * rate
    # largest v with v (L + k_us v^2) dk <= budget: bisection on [0, 60] m/s (monotonic in v)
    lo, hi = np.zeros(len(s)), np.full(len(s), 60.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        ok = mid * (wheelbase + k_us * mid * mid) * dk <= budget
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    return np.where(dk * (wheelbase + k_us * 3600.0) * 60.0 <= budget, np.inf, np.maximum(lo, 3.0))


def _body_window(s: np.ndarray, left: np.ndarray, right: np.ndarray, ahead: float, back: float, closed: bool,
                 length: float, step: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Tightest cone lines over [s - back, s + ahead] at every path point."""
    lo_l, hi_r = left.copy(), right.copy()
    for d in np.arange(-back, ahead + 1e-9, step):
        q = s + d
        if closed:
            l2 = np.interp(np.mod(q, length), s, left, period=length)
            r2 = np.interp(np.mod(q, length), s, right, period=length)
        else:
            l2 = np.interp(np.clip(q, s[0], s[-1]), s, left)
            r2 = np.interp(np.clip(q, s[0], s[-1]), s, right)
        lo_l = np.minimum(lo_l, l2)
        hi_r = np.maximum(hi_r, r2)
    return lo_l, hi_r


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi
