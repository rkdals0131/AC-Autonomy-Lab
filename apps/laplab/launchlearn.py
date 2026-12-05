"""Run-to-run learning launch: acceleration has 4 attempts and the best counts, so each run proposes the next run's
traction-control slip target (tc_slip).

LearningLaunch is accel.LaunchDriver that times its own run and, at reset(), proposes tc_slip by a log-space search
over the attempts (prior, down, up, parabola vertex), keeping the best run's value. The run time is the signal;
the slip-ratio peak and the peak acceleration are only logged. The state lives on the driver object.
"""
from __future__ import annotations

import math

import numpy as np

from accel import LaunchDriver
from driver import Command, Obs

G = 9.81


def peak_slip(slip: np.ndarray, ax: np.ndarray, bins: int = 12, min_n: int = 4) -> tuple[float, bool, float]:
    """(slip ratio of the highest acceleration bin, whether that bin is the highest slip reached, peak accel).
    The bin's acceleration is its 85th percentile."""
    slip, ax = np.asarray(slip, float), np.asarray(ax, float)
    ok = np.isfinite(slip) & np.isfinite(ax)
    slip, ax = slip[ok], ax[ok]
    if slip.size < min_n:
        return float("nan"), False, float("nan")
    edges = np.linspace(slip.min(), slip.max() + 1e-9, bins + 1)
    idx = np.clip(np.digitize(slip, edges) - 1, 0, bins - 1)
    best, best_k, top_k = -np.inf, -1, -1
    for k in range(bins):
        m = idx == k
        if m.sum() < min_n:
            continue
        top_k = k
        a = float(np.percentile(ax[m], 85))
        if a > best:
            best, best_k = a, k
    if best_k < 0:
        return float("nan"), False, float("nan")
    return 0.5 * (edges[best_k] + edges[best_k + 1]), best_k == top_k, best


def propose(tried: list[tuple[float, float]], step: float, lo: float, hi: float) -> float:
    """Next tc_slip from the (tc_slip, run time) pairs so far (log-space search, see the module text)."""
    s0 = tried[0][0]
    clip = lambda s: float(min(max(s, lo), hi))  # noqa: E731
    if len(tried) == 1:
        return clip(s0 / step)
    best = min(tried, key=lambda r: r[1])
    if len(tried) == 2:
        return clip(best[0] * step) if best[0] == s0 else clip(best[0] / step)
    pts = sorted(sorted(tried, key=lambda r: r[1])[:3])
    x = np.log([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    if len(set(np.round(x, 9))) == 3:
        c2, c1, _ = np.polyfit(x, y, 2)
        if c2 > 0:
            return clip(math.exp(min(max(-c1 / (2 * c2), x.min()), x.max())))
    return best[0]


class LearningLaunch(LaunchDriver):
    LEARN = {"learn_step": 2.0, "learn_v_max": 22.0, "learn_slip_min": 0.02, "learn_slip_max": 0.6}

    def __init__(self, path, vehicle, params: dict):
        super().__init__(path, vehicle, {**self.LEARN, **params})
        self.history: list[dict] = []      # one entry per learned run
        self.log: list[tuple] = []
        self.t_finish: float | None = None

    def reset(self) -> None:
        if getattr(self, "log", None):
            self.learn()
        super().reset()
        self.log = []
        self.t_finish = None

    def act(self, o: Obs) -> Command:
        cmd = super().act(o)
        t0 = getattr(self, "t0", None)
        if t0 is None:
            return cmd
        if self.stop_mode:
            if self.t_finish is None:
                self.t_finish = o.t - t0      # the run as the car measures it: launch to the finish
        elif o.slip_ratio and o.vx < float(self.params["learn_v_max"]):
            self.log.append((o.t, o.vx, max(abs(s) for s in o.slip_ratio), self.tc_cut, o.t - t0))
        return cmd

    def learn(self) -> dict:
        p = self.params
        a = np.asarray(self.log, float)
        self.log = []
        if a.shape[0] < 20:
            return {}
        t, v, slip, cut, _ = a.T
        k = max(1, int(round(0.03 / max(np.median(np.diff(t)), 1e-3))))
        ax = np.full_like(v, np.nan)
        ax[k:-k] = (v[2 * k:] - v[:-2 * k]) / (t[2 * k:] - t[:-2 * k])
        free = cut < 0.1                 # cut throttle: that force says nothing of the tyre
        s_pk, at_top, a_pk = peak_slip(slip[free], ax[free])
        was = float(p["tc_slip"])
        run_t = self.t_finish if self.t_finish is not None else float("inf")
        tried = [(h["tc_slip_was"], h["run_s"]) for h in self.history] + [(was, run_t)]
        p["tc_slip"] = propose(tried, float(p["learn_step"]), float(p["learn_slip_min"]), float(p["learn_slip_max"]))
        rec = {"run": len(self.history), "tc_slip_was": was, "run_s": run_t, "tc_slip": p["tc_slip"],
               "slip_peak": None if not np.isfinite(s_pk) else round(float(s_pk), 4), "peak_at_top": bool(at_top),
               "grip_x": None if not np.isfinite(a_pk) else round(float(a_pk) / G, 3)}
        self.history.append(rec)
        return rec

    def summary(self) -> dict:
        return {"tc_slip": float(self.params["tc_slip"]), "history": list(self.history)}


def make(path, vehicle, params: dict, course=None) -> LearningLaunch:
    """Bench factory ('launchlearn:make', events=accel)."""
    return LearningLaunch(path, vehicle, params)
