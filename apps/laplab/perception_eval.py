"""Detector evaluation against GT cones and the fitted error model (range / bearing table).

Per frame: `match(det_xy, gt_xy, gate)` (greedy nearest pairs within the gate), then `FrameEval.add(...)` collects
one row per GT cone (range, bearing, visible fraction, detected?, range / bearing error, colour) and one row per
detection (range, true / false positive). `summary(...)` bins them by range; `fit_table(...)` turns them into the
error model:

    laplab-perc-table/1 = {range_edges, bearing_edges, p_det[r][b] (of ALL GT cones in the field of view: occlusion
    included, as perception.py has no occlusion model), p_det_vis[r][b] (of the cones at least half visible),
    range_bias[r], range_sigma[r], bearing_bias_deg[r], bearing_sigma_deg[r], p_colour_err[r], fp_per_frame[r],
    sensor_x_m, fov_deg, range_m, hz, n_frames, source}

`TableNoise` draws detections from such a table (perception.py's ConeDetector delegates to it when its PercNoise
carries a table: `perc_noise("table:<file>")`). `preset_from_table` fits the relay's parametric cone_detector
block (bridge/presets sensors.cone_detector) to the same table.
Values fitted from game data stay out of git (bridge/recordings/perception/ or D:).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

RANGE_EDGES = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0, 40.0)
BEARING_EDGES = (0.0, 20.0, 40.0, 70.0)          # |bearing| deg


def match(det_xy: np.ndarray, gt_xy: np.ndarray, gate: float = 0.5) -> tuple[list[tuple[int, int]], np.ndarray,
                                                                               np.ndarray]:
    """Greedy one-to-one pairs (det i, gt j) by increasing distance up to `gate`. Returns pairs, unmatched det
    indices, unmatched gt indices."""
    det_xy, gt_xy = np.asarray(det_xy, float).reshape(-1, 2), np.asarray(gt_xy, float).reshape(-1, 2)
    if len(det_xy) == 0 or len(gt_xy) == 0:
        return [], np.arange(len(det_xy)), np.arange(len(gt_xy))
    d = np.linalg.norm(det_xy[:, None, :] - gt_xy[None, :, :], axis=-1)
    ii, jj = np.nonzero(d <= gate)
    order = np.argsort(d[ii, jj], kind="stable")
    ud, ug, pairs = set(), set(), []
    for k in order:
        i, j = int(ii[k]), int(jj[k])
        if i in ud or j in ug:
            continue
        ud.add(i)
        ug.add(j)
        pairs.append((i, j))
    return pairs, np.array(sorted(set(range(len(det_xy))) - ud), int), np.array(sorted(set(range(len(gt_xy))) - ug), int)


def polar(xy: np.ndarray, sensor_xy=(0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(xy, float).reshape(-1, 2) - np.asarray(sensor_xy, float)
    return np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])


def wrap(a):
    return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi


@dataclass
class FrameEval:
    """Accumulates rows over frames. sensor_xy: the sensor position in base_link (polar errors are about it)."""
    sensor_xy: tuple = (0.0, 0.0)
    gate: float = 0.5
    fov_deg: float = 110.0
    max_range: float = 40.0
    gt_rows: list = field(default_factory=list)     # r, b, vis, det, dr, db, col_true, col_pred, n_lidar, frame
    det_rows: list = field(default_factory=list)    # r, b, tp, frame
    lat_ms: list = field(default_factory=list)
    n_frames: int = 0

    def add(self, det_xy, gt_xy, gt_vis=None, det_col=None, gt_col=None, gt_nl=None, latency_ms: float | None = None):
        det_xy = np.asarray(det_xy, float).reshape(-1, 2)
        gt_xy = np.asarray(gt_xy, float).reshape(-1, 2)
        rg, bg = polar(gt_xy, self.sensor_xy)
        inview = (np.abs(bg) <= math.radians(0.5 * self.fov_deg)) & (rg <= self.max_range) & (rg > 0.3)
        gt_xy, rg, bg = gt_xy[inview], rg[inview], bg[inview]
        vis = np.ones(len(gt_xy)) if gt_vis is None else np.asarray(gt_vis, float)[inview]
        gcol = [-1] * len(gt_xy) if gt_col is None else list(np.asarray(gt_col)[inview])
        gnl = np.full(len(gt_xy), -1) if gt_nl is None else np.asarray(gt_nl)[inview]
        pairs, ud, _ = match(det_xy, gt_xy, self.gate)
        rd, bd = polar(det_xy, self.sensor_xy)
        det_of = {j: i for i, j in pairs}
        f = self.n_frames
        for j in range(len(gt_xy)):
            i = det_of.get(j)
            if i is None:
                self.gt_rows.append((rg[j], bg[j], vis[j], 0, np.nan, np.nan, gcol[j], -2, gnl[j], f))
            else:
                pc = -2 if det_col is None else int(det_col[i])
                self.gt_rows.append((rg[j], bg[j], vis[j], 1, rd[i] - rg[j], float(wrap(bd[i] - bg[j])), gcol[j], pc,
                                     gnl[j], f))
        matched = {i for i, _ in pairs}
        for i in range(len(det_xy)):
            # detections outside the evaluated field of view do not count as false positives
            if abs(bd[i]) > math.radians(0.5 * self.fov_deg) or rd[i] > self.max_range:
                continue
            self.det_rows.append((rd[i], bd[i], 1 if i in matched else 0, f))
        if latency_ms is not None:
            self.lat_ms.append(float(latency_ms))
        self.n_frames += 1

    def arrays(self):
        G = np.array(self.gt_rows, float).reshape(-1, 10)
        D = np.array(self.det_rows, float).reshape(-1, 4)
        return G, D


def _robust(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan"), float("nan")
    med = float(np.median(x))
    return med, float(1.4826 * np.median(np.abs(x - med)))


def summary(ev: FrameEval, edges=RANGE_EDGES, vis_min: float = 0.5) -> list[dict]:
    G, D = ev.arrays()
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = G[(G[:, 0] >= lo) & (G[:, 0] < hi)] if len(G) else G
        d = D[(D[:, 0] >= lo) & (D[:, 0] < hi)] if len(D) else D
        gv = g[g[:, 2] >= vis_min] if len(g) else g
        m = g[g[:, 3] == 1] if len(g) else g
        rb, rs = _robust(m[:, 4]) if len(m) else (float("nan"),) * 2
        bb, bs = _robust(np.degrees(m[:, 5])) if len(m) else (float("nan"),) * 2
        pos = np.hypot(m[:, 4], m[:, 0] * m[:, 5]) if len(m) else np.zeros(0)
        cm = m[(m[:, 6] >= 0) & (m[:, 7] > -2)] if len(m) else m
        rows.append({
            "r_lo": lo, "r_hi": hi, "n_gt": int(len(g)), "n_gt_vis": int(len(gv)),
            "recall": round(float(g[:, 3].mean()), 4) if len(g) else None,
            "recall_vis": round(float(gv[:, 3].mean()), 4) if len(gv) else None,
            "n_det": int(len(d)), "precision": round(float(d[:, 2].mean()), 4) if len(d) else None,
            "fp_per_frame": round(float((d[:, 2] == 0).sum()) / max(1, ev.n_frames), 4),
            "range_bias_m": round(rb, 4), "range_sigma_m": round(rs, 4),
            "bearing_bias_deg": round(bb, 4), "bearing_sigma_deg": round(bs, 4),
            "pos_err_p50_m": round(float(np.median(pos)), 4) if len(pos) else None,
            "pos_err_p95_m": round(float(np.percentile(pos, 95)), 4) if len(pos) else None,
            "colour_acc": round(float((cm[:, 6] == cm[:, 7]).mean()), 4) if len(cm) else None,
            "colour_unknown": round(float((cm[:, 7] == -1).mean()), 4) if len(cm) else None,
        })
    return rows


def totals(ev: FrameEval, vis_min: float = 0.5) -> dict:
    G, D = ev.arrays()
    gv = G[G[:, 2] >= vis_min] if len(G) else G
    m = G[G[:, 3] == 1] if len(G) else G
    pos = np.hypot(m[:, 4], m[:, 0] * m[:, 5]) if len(m) else np.zeros(0)
    lat = np.array(ev.lat_ms)
    return {"frames": ev.n_frames, "gt": int(len(G)), "det": int(len(D)),
            "recall": round(float(G[:, 3].mean()), 4) if len(G) else None,
            "recall_vis": round(float(gv[:, 3].mean()), 4) if len(gv) else None,
            "precision": round(float(D[:, 2].mean()), 4) if len(D) else None,
            "pos_err_p50_m": round(float(np.median(pos)), 4) if len(pos) else None,
            "pos_err_p95_m": round(float(np.percentile(pos, 95)), 4) if len(pos) else None,
            "latency_ms_p50": round(float(np.median(lat)), 3) if len(lat) else None,
            "latency_ms_p95": round(float(np.percentile(lat, 95)), 3) if len(lat) else None}


# ----------------------------------------------------------------------------------------------- error table
def fit_table(ev: FrameEval, r_edges=RANGE_EDGES, b_edges=BEARING_EDGES, hz: float = 10.0, vis_min: float = 0.5,
              min_n: int = 20, source: str = "") -> dict:
    """Error model table from the collected rows. Sparse bins borrow from their nearer neighbour (the table never
    has holes); sigma floors keep a bin with few matches from claiming a perfect sensor."""
    G, D = ev.arrays()
    nr, nb = len(r_edges) - 1, len(b_edges) - 1
    p_det = np.full((nr, nb), np.nan)
    p_vis = np.full((nr, nb), np.nan)
    rbias, rsig, bbias, bsig, pcol, fp = (np.full(nr, np.nan) for _ in range(6))
    cnt = np.zeros((nr, nb), int)
    for i, (lo, hi) in enumerate(zip(r_edges[:-1], r_edges[1:])):
        gr = G[(G[:, 0] >= lo) & (G[:, 0] < hi)] if len(G) else G
        for k, (blo, bhi) in enumerate(zip(b_edges[:-1], b_edges[1:])):
            ab = np.degrees(np.abs(gr[:, 1])) if len(gr) else np.zeros(0)
            g = gr[(ab >= blo) & (ab < bhi)] if len(gr) else gr
            cnt[i, k] = len(g)
            if len(g) >= min_n:
                p_det[i, k] = g[:, 3].mean()
            gv = g[g[:, 2] >= vis_min] if len(g) else g
            if len(gv) >= min_n:
                p_vis[i, k] = gv[:, 3].mean()
        m = gr[gr[:, 3] == 1] if len(gr) else gr
        if len(m) >= min_n:
            rbias[i], rsig[i] = _robust(m[:, 4])
            bb, bs = _robust(np.degrees(m[:, 5]))
            bbias[i], bsig[i] = bb, bs
            cm = m[(m[:, 6] >= 0) & (m[:, 7] > -2)]
            if len(cm) >= min_n:
                pcol[i] = float((cm[:, 6] != cm[:, 7]).mean())
        d = D[(D[:, 0] >= lo) & (D[:, 0] < hi)] if len(D) else D
        fp[i] = float((d[:, 2] == 0).sum()) / max(1, ev.n_frames) if len(D) else 0.0
    t = {"format": "laplab-perc-table/1", "range_edges": list(r_edges), "bearing_edges": list(b_edges),
         "p_det": _fill2(p_det), "p_det_vis": _fill2(p_vis), "range_bias": _fill(rbias, 0.0),
         "range_sigma": [max(0.01, v) for v in _fill(rsig, 0.05)],
         "bearing_bias_deg": _fill(bbias, 0.0), "bearing_sigma_deg": [max(0.05, v) for v in _fill(bsig, 0.5)],
         "p_colour_err": _fill(pcol, 0.0), "fp_per_frame": _fill(fp, 0.0), "counts": cnt.tolist(),
         "fov_deg": ev.fov_deg, "range_m": float(r_edges[-1]), "hz": hz, "sensor_x_m": float(ev.sensor_xy[0]),
         "n_frames": ev.n_frames, "source": source}
    return t


def _fill(v: np.ndarray, default: float) -> list[float]:
    v = np.array(v, float)
    ok = np.isfinite(v)
    if not ok.any():
        return [default] * len(v)
    idx = np.arange(len(v))
    return [round(float(x), 5) for x in np.interp(idx, idx[ok], v[ok])]


def _fill2(a: np.ndarray) -> list[list[float]]:
    a = np.array(a, float)
    for k in range(a.shape[1]):                     # along range per bearing column, then across bearings
        col = a[:, k]
        if np.isfinite(col).any():
            a[:, k] = _fill(col, 0.0)
    for i in range(a.shape[0]):
        row = a[i]
        a[i] = _fill(row, 0.0) if np.isfinite(row).any() else 0.0
    return [[round(float(x), 5) for x in r] for r in a]


def save_table(t: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(t, f, indent=1)


def load_table(path) -> dict:
    with open(path, encoding="utf-8") as f:
        t = json.load(f)
    if t.get("format") != "laplab-perc-table/1":
        raise ValueError(f"{path}: not a laplab-perc-table/1 file")
    return t


class TableNoise:
    """Draws noisy detections from GT cones with a fitted table (perception.py ConeDetector delegates here)."""

    def __init__(self, table: dict, scale: float = 1.0):
        self.t, self.k = table, scale
        self.re = np.asarray(table["range_edges"], float)
        self.be = np.radians(np.asarray(table["bearing_edges"], float))

    def _ri(self, r):
        return np.clip(np.searchsorted(self.re, r, side="right") - 1, 0, len(self.re) - 2)

    def _bi(self, b):
        return np.clip(np.searchsorted(self.be, np.abs(b), side="right") - 1, 0, len(self.be) - 2)

    def draw(self, r: np.ndarray, b: np.ndarray, labels: list[str], label_set: list[str],
             rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """True sensor-frame polar coordinates of the cones in view -> measured (r, b, labels) incl. false
        positives."""
        t, k = self.t, self.k
        ri, bi = self._ri(r), self._bi(b)
        pd = np.asarray(t["p_det"], float)[ri, bi]
        pd = 1.0 - np.minimum(0.95, (1.0 - pd) * k)
        keep = rng.random(len(r)) < pd
        r, b, ri = r[keep], b[keep], ri[keep]
        labs = [lab for lab, kk in zip(labels, keep) if kk]
        rr = r + np.asarray(t["range_bias"])[ri] + rng.normal(0, 1, len(r)) * np.asarray(t["range_sigma"])[ri] * k
        bb = b + np.radians(np.asarray(t["bearing_bias_deg"])[ri]
                            + rng.normal(0, 1, len(b)) * np.asarray(t["bearing_sigma_deg"])[ri] * k)
        pc = np.minimum(0.95, np.asarray(t["p_colour_err"])[ri] * k)
        if len(label_set) > 1:
            for j in range(len(labs)):
                if labs[j] in label_set and rng.random() < pc[j]:
                    others = [x for x in label_set if x != labs[j]]
                    labs[j] = others[int(rng.integers(len(others)))]
        half = math.radians(0.5 * t["fov_deg"])
        fr, fb = [], []
        for i, lam in enumerate(t["fp_per_frame"]):
            n = int(rng.poisson(lam * k)) if lam > 0 else 0
            if n:
                lo, hi = self.re[i], self.re[i + 1]
                fr.append(np.sqrt(lo * lo + rng.random(n) * (hi * hi - lo * lo)))
                fb.append((rng.random(n) * 2 - 1) * half)
        if fr:
            fr, fb = np.concatenate(fr), np.concatenate(fb)
            rr, bb = np.concatenate([rr, fr]), np.concatenate([bb, fb])
            labs += ["fp"] * len(fr)
        return rr, bb, labs


# ----------------------------------------------------------------------------------------------- relay preset fit
def preset_from_table(t: dict, max_range_m: float | None = None) -> dict:
    """The relay's parametric cone_detector keys fitted to the table (bin centres weighted by their counts):
    range sigma = max(min, pct r + quad r^2) by least squares; detection p(r) = p0 / (1 + exp((r - r50) / w)) of the
    visible cones by grid search; colour accuracy linear in range; false positives = the per-frame total."""
    re = np.asarray(t["range_edges"], float)
    rc = 0.5 * (re[:-1] + re[1:])
    cnt = np.asarray(t["counts"], float).sum(axis=1)
    w = np.sqrt(np.maximum(cnt, 1.0))
    sig = np.asarray(t["range_sigma"], float)
    A = np.column_stack([rc, rc * rc]) * w[:, None]
    coef = np.linalg.lstsq(A, sig * w, rcond=None)[0]
    pct, quad = max(0.0, float(coef[0])), max(0.0, float(coef[1]))
    pv = np.asarray(t["p_det_vis"], float)
    pr = (pv * np.maximum(np.asarray(t["counts"], float), 1)).sum(axis=1) / np.maximum(
        np.maximum(np.asarray(t["counts"], float), 1).sum(axis=1), 1)
    best = (1e9, 1.0, 0.0, 2.0)
    for p0 in np.linspace(0.6, 1.0, 41):
        for r50 in np.arange(5.0, 60.0, 0.5):
            for fw in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 7.0):
                e = float((w * (p0 / (1 + np.exp((rc - r50) / fw)) - pr) ** 2).sum())
                if e < best[0]:
                    best = (e, p0, r50, fw)
    pc = 1.0 - np.asarray(t["p_colour_err"], float)
    rmax = float(max_range_m or t["range_m"])
    cc = np.polyfit(rc, pc, 1, w=w)
    return {"max_range_m": rmax,
            "range_noise_pct": round(pct, 5), "range_noise_quad_per_m": round(quad, 6),
            "min_range_sigma_m": round(float(max(0.01, sig[0])), 4),
            "bearing_noise_deg": round(float(np.average(t["bearing_sigma_deg"], weights=w)), 4),
            "detect_prob_near": round(best[1], 4), "range_50pct_m": round(best[2], 2),
            "falloff_width_m": round(best[3], 2), "dropout_prob": 0.0,
            "color_accuracy": round(float(np.clip(np.polyval(cc, 0.0), 0, 1)), 4),
            "color_accuracy_at_max_range": round(float(np.clip(np.polyval(cc, rmax), 0, 1)), 4),
            "false_positives_per_scan": round(float(np.sum(t["fp_per_frame"])), 4),
            "_note": "fitted by perception_eval.preset_from_table; range bias is not modelled by the relay"}
