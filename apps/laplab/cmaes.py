"""Small CMA-ES (Hansen's (mu/mu_w, lambda) with rank-one + rank-mu updates) on the unit box [0, 1]^n.

Deterministic and resumable: the population of generation g is drawn from default_rng([seed, g]), and the
whole state (to_dict / from_dict) is plain JSON, so an interrupted generation can be re-drawn identically.
Box handling: samples are clipped to the box and the clipped points are used in the update.
"""
from __future__ import annotations

import math

import numpy as np


class CMAES:
    def __init__(self, x0, sigma0: float = 0.2, popsize: int | None = None, seed: int = 0):
        x0 = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)
        n = len(x0)
        self.n = n
        self.seed = int(seed)
        self.lam = int(popsize or 4 + int(3 * math.log(n)))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1.0 / (self.w ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.mean = x0
        self.sigma = float(sigma0)
        self.C = np.eye(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.gen = 0

    def ask(self) -> list[np.ndarray]:
        rng = np.random.default_rng([self.seed, self.gen])
        vals, vecs = np.linalg.eigh(self.C)
        D = np.sqrt(np.maximum(vals, 1e-20))
        z = rng.standard_normal((self.lam, self.n))
        y = z * D @ vecs.T
        return [np.clip(self.mean + self.sigma * yi, 0.0, 1.0) for yi in y]

    def tell(self, xs: list[np.ndarray], fs: list[float]) -> None:
        n = self.n
        order = np.argsort(np.asarray(fs, dtype=float), kind="stable")[: self.mu]
        X = np.array([xs[i] for i in order])
        old = self.mean.copy()
        self.mean = self.w @ X
        y = (self.mean - old) / self.sigma
        vals, vecs = np.linalg.eigh(self.C)
        invsqrt = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, 1e-20))) @ vecs.T
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * (invsqrt @ y)
        hsig = (np.linalg.norm(self.ps) / math.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) / self.chin
                < 1.4 + 2 / (n + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * y
        Y = (X - old) / self.sigma
        rank_mu = (Y.T * self.w) @ Y
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (np.outer(self.pc, self.pc) + (not hsig) * self.cc * (2 - self.cc) * self.C)
                  + self.cmu * rank_mu)
        self.C = (self.C + self.C.T) / 2
        self.sigma *= math.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.sigma = float(min(max(self.sigma, 1e-4), 1.0))
        self.gen += 1

    def to_dict(self) -> dict:
        return {"n": self.n, "seed": self.seed, "lam": self.lam, "mean": self.mean.tolist(), "sigma": self.sigma,
                "C": self.C.tolist(), "pc": self.pc.tolist(), "ps": self.ps.tolist(), "gen": self.gen}

    @staticmethod
    def from_dict(d: dict) -> "CMAES":
        es = CMAES(np.asarray(d["mean"]), d["sigma"], d["lam"], d["seed"])
        es.C = np.asarray(d["C"], dtype=float)
        es.pc = np.asarray(d["pc"], dtype=float)
        es.ps = np.asarray(d["ps"], dtype=float)
        es.gen = int(d["gen"])
        return es
