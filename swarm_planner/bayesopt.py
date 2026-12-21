"""Bayesian optimisation with a properly fitted Gaussian process.

Differences from the thesis implementation (``BayesianOptimizer`` in
``Optimizer Integrated.py``):
* inputs are scaled to the unit cube and outputs standardised;
* Matern-5/2 kernel with one length-scale per dimension (ARD), signal variance
  and noise fitted by maximising the log marginal likelihood (multi-start
  L-BFGS-B) after every observation, instead of a fixed length-scale of 1 on
  raw grid counts;
* periodic dimensions (e.g. sweep heading, period 180 deg) are embedded on a
  circle so 0 deg and 179 deg are neighbours;
* Cholesky solves instead of an explicit inverse; seeded RNG (reproducible);
* Expected Improvement maximised by dense random sampling + L-BFGS polishing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm


@dataclass
class Dim:
    name: str
    low: float
    high: float
    periodic: bool = False


def _matern52(r):
    s5 = math.sqrt(5.0)
    return (1.0 + s5 * r + 5.0 / 3.0 * r ** 2) * np.exp(-s5 * r)


class GP:
    def __init__(self, dims: Sequence[Dim], rng: np.random.Generator):
        self.dims = list(dims)
        self.rng = rng
        self.n_feat = sum(2 if d.periodic else 1 for d in self.dims)
        self.log_params = np.concatenate([np.log(np.full(len(self.dims), 0.3)), [0.0, math.log(1e-3)]])

    def _embed(self, U: np.ndarray) -> List[np.ndarray]:
        """Unit-cube inputs -> per-dimension feature blocks."""
        blocks = []
        for j, d in enumerate(self.dims):
            u = U[:, j:j + 1]
            if d.periodic:
                ang = 2 * math.pi * u
                blocks.append(np.hstack([np.cos(ang), np.sin(ang)]) / (2 * math.pi) * 1.0)
            else:
                blocks.append(u)
        return blocks

    def _dist(self, A, B, ls):
        ea, eb = self._embed(A), self._embed(B)
        d2 = np.zeros((A.shape[0], B.shape[0]))
        for j in range(len(self.dims)):
            diff = ea[j][:, None, :] - eb[j][None, :, :]
            d2 += np.sum(diff ** 2, axis=2) / ls[j] ** 2
        return np.sqrt(np.maximum(d2, 0.0))

    def kernel(self, A, B, params=None):
        p = self.log_params if params is None else params
        ls = np.exp(p[:len(self.dims)])
        sv = math.exp(p[len(self.dims)])
        return sv * _matern52(self._dist(A, B, ls))

    def _nll(self, p, X, y):
        try:
            K = self.kernel(X, X, p) + (math.exp(p[-1]) + 1e-8) * np.eye(len(X))
            c, low = cho_factor(K, lower=True)
            alpha = cho_solve((c, low), y)
            nll = 0.5 * y @ alpha + np.sum(np.log(np.diag(c))) + 0.5 * len(X) * math.log(2 * math.pi)
            # weak log-normal priors keep hyper-parameters sensible with few points
            prior = 0.5 * np.sum((p[:len(self.dims)] - math.log(0.3)) ** 2) / 1.5 ** 2
            return float(nll + prior)
        except Exception:
            return 1e10

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y) + 1e-9)
        self.y = (y - self.y_mean) / self.y_std
        nd = len(self.dims)
        bounds = [(math.log(0.03), math.log(5.0))] * nd + [(math.log(0.05), math.log(20.0)), (math.log(1e-6), math.log(0.5))]
        best = (self._nll(self.log_params, X, self.y), self.log_params)
        starts = [self.log_params] + [np.array([self.rng.uniform(lo, hi) for lo, hi in bounds]) for _ in range(4)]
        for x0 in starts:
            res = minimize(self._nll, x0, args=(X, self.y), method="L-BFGS-B", bounds=bounds)
            if res.fun < best[0]:
                best = (res.fun, res.x)
        self.log_params = best[1]
        K = self.kernel(X, X) + (math.exp(self.log_params[-1]) + 1e-8) * np.eye(len(X))
        self._chol = cho_factor(K, lower=True)
        self._alpha = cho_solve(self._chol, self.y)

    def predict(self, U: np.ndarray):
        Ks = self.kernel(U, self.X)
        mu = Ks @ self._alpha
        v = cho_solve(self._chol, Ks.T)
        var = np.exp(self.log_params[len(self.dims)]) - np.sum(Ks * v.T, axis=1)
        sd = np.sqrt(np.maximum(var, 1e-12))
        return mu * self.y_std + self.y_mean, sd * self.y_std

    @property
    def hyperparameters(self) -> Dict[str, float]:
        out = {f"lengthscale_{d.name}": float(math.exp(v)) for d, v in zip(self.dims, self.log_params)}
        out["signal_var"] = float(math.exp(self.log_params[len(self.dims)]))
        out["noise_var"] = float(math.exp(self.log_params[-1]))
        return out


@dataclass
class BOHistory:
    X: List[List[float]] = field(default_factory=list)   # physical units
    y: List[float] = field(default_factory=list)
    phase: List[str] = field(default_factory=list)
    info: List[dict] = field(default_factory=list)
    hyper: List[dict] = field(default_factory=list)

    @property
    def best_index(self) -> int:
        return int(np.argmax(self.y))


class BayesianOptimizer:
    def __init__(self, dims: Sequence[Dim], seed: int = 0, n_init: int = 5, xi: float = 0.01,
                 initial_points: Optional[Sequence[Sequence[float]]] = None):
        self.dims = list(dims)
        self.rng = np.random.default_rng(seed)
        self.n_init = n_init
        self.xi = xi
        self.gp = GP(self.dims, self.rng)
        self.hist = BOHistory()
        self._U: List[np.ndarray] = []
        self.initial_points = [self.to_unit(p) for p in (initial_points or [])]

    def to_unit(self, x):
        return np.array([(xi - d.low) / (d.high - d.low) for xi, d in zip(x, self.dims)])

    def from_unit(self, u):
        return [d.low + ui * (d.high - d.low) for ui, d in zip(u, self.dims)]

    def _lhs(self, n):
        k = len(self.dims)
        U = np.zeros((n, k))
        for j in range(k):
            U[:, j] = (self.rng.permutation(n) + self.rng.uniform(size=n)) / n
        return U

    def ei(self, U):
        mu, sd = self.gp.predict(U)
        best = max(self.hist.y)
        imp = mu - best - self.xi * self.gp.y_std
        z = imp / sd
        return imp * norm.cdf(z) + sd * norm.pdf(z)

    def suggest(self):
        n = len(self.hist.y)
        if n < self.n_init:
            if n < len(self.initial_points):
                return self.initial_points[n], "init"
            if not hasattr(self, "_init_design"):
                self._init_design = self._lhs(self.n_init)
            return self._init_design[n], "init"
        X = np.array(self._U)
        self.gp.fit(X, np.array(self.hist.y))
        C = self.rng.uniform(size=(3000, len(self.dims)))
        a = self.ei(C)
        top = C[np.argsort(-a)[:5]]
        best_u, best_a = top[0], a.max()
        for x0 in top:
            res = minimize(lambda u: -self.ei(u[None, :])[0], x0, method="L-BFGS-B",
                           bounds=[(0.0, 1.0)] * len(self.dims))
            if -res.fun > best_a:
                best_u, best_a = res.x, -res.fun
        return np.clip(best_u, 0, 1), "ei"

    def observe(self, u, y, phase, info=None):
        self._U.append(np.asarray(u, dtype=float))
        self.hist.X.append(self.from_unit(u))
        self.hist.y.append(float(y))
        self.hist.phase.append(phase)
        self.hist.info.append(info or {})
        self.hist.hyper.append(self.gp.hyperparameters if len(self.hist.y) > self.n_init else {})

    def run(self, f: Callable[[List[float]], tuple], n_iter: int, callback=None) -> BOHistory:
        for _ in range(n_iter):
            u, phase = self.suggest()
            x = self.from_unit(u)
            y, info = f(x)
            self.observe(u, y, phase, info)
            if callback:
                callback(self)
        return self.hist

    def surface(self, res: int = 60, i: int = 0, j: int = 1):
        """GP mean/std/EI on a 2-D grid over dims ``i`` and ``j``, the other dims
        held at the best point (for the dashboard)."""
        if len(self.hist.y) <= self.n_init or len(self.dims) < 2:
            return None
        g = np.linspace(0, 1, res)
        A, B = np.meshgrid(g, g)
        U = np.full((res * res, len(self.dims)), 0.5)
        U[:] = self._U[self.hist.best_index]
        U[:, i], U[:, j] = A.ravel(), B.ravel()
        mu, sd = self.gp.predict(U)
        xs = [self.dims[i].low + g * (self.dims[i].high - self.dims[i].low),
              self.dims[j].low + g * (self.dims[j].high - self.dims[j].low)]
        return xs[0], xs[1], mu.reshape(res, res), sd.reshape(res, res), self.ei(U).reshape(res, res)
