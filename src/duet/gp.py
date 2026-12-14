"""Gaussian-process reconstruction of m(z) from SNe Ia with a full covariance.

This replaces the ``gapp`` call if you do not want to use the specific GP package.  The maths is the same:

    K(z, z') = sigma_f^2 (1 + sqrt(3) r / l) exp(-sqrt(3) r / l),   r = |z - z'|
    mean(z*) = K*^T (K + C)^-1 m
    cov(z*)  = K** - K*^T (K + C)^-1 K*

with a zero prior mean (the ``gapp`` default) and the hyperparameters
(sigma_f, l) found by maximising the log marginal likelihood.  The
hyperparameters can also be fixed (e.g. to values from an earlier ``gapp`` run).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def _r(x1, x2):
    return np.abs(np.asarray(x1)[:, None] - np.asarray(x2)[None, :])


def matern32(x1, x2, sigma_f, length):
    s = np.sqrt(3.0) * _r(x1, x2) / length
    return sigma_f**2 * (1.0 + s) * np.exp(-s)


def squared_exponential(x1, x2, sigma_f, length):
    return sigma_f**2 * np.exp(-0.5 * (_r(x1, x2) / length) ** 2)


def matern52(x1, x2, sigma_f, length):
    s = np.sqrt(5.0) * _r(x1, x2) / length
    return sigma_f**2 * (1.0 + s + s**2 / 3.0) * np.exp(-s)


KERNELS = {"matern32": matern32, "matern52": matern52, "squared_exponential": squared_exponential}


@dataclass
class GPReconstruction:
    z: np.ndarray            # prediction redshifts
    mean: np.ndarray
    cov: np.ndarray
    hyperparameters: np.ndarray
    log_marginal_likelihood: float
    kernel: str

    @property
    def sigma(self):
        return np.sqrt(np.clip(np.diag(self.cov), 0, None))


class SNGaussianProcess:
    """GP trained on (z, m, C) once, then evaluated at any set of redshifts."""

    def __init__(self, z, m, cov, kernel: str = "matern32",
                 hyperparameters: Optional[Sequence[float]] = None):
        if kernel not in KERNELS:
            raise ValueError(f"kernel must be one of {list(KERNELS)}")
        self.z, self.m, self.C = np.asarray(z, float), np.asarray(m, float), np.asarray(cov, float)
        self.kernel_name = kernel
        self.kernel = KERNELS[kernel]
        self.trained = hyperparameters is None
        self.theta = None if hyperparameters is None else np.asarray(hyperparameters, float)
        if self.theta is None:
            self.theta = self.optimise()
        self._factorise()

    # -- training ---------------------------------------------------------
    def log_marginal_likelihood(self, theta) -> float:
        A = self.kernel(self.z, self.z, *theta) + self.C
        try:
            c = cho_factor(A, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return -np.inf
        alpha = cho_solve(c, self.m, check_finite=False)
        logdet = 2.0 * np.sum(np.log(np.diag(c[0])))
        return -0.5 * self.m @ alpha - 0.5 * logdet - 0.5 * self.m.size * np.log(2 * np.pi)

    def optimise(self, n_starts: int = 4) -> np.ndarray:
        """Maximise the log marginal likelihood over (log sigma_f, log l)."""
        span = self.z.max() - self.z.min()
        amp = np.max(np.abs(self.m))
        starts = [(amp, span / 2), (2 * amp, span), (amp, span / 5), (amp / 2, span / 10)][:n_starts]

        def nll(logp):
            v = self.log_marginal_likelihood(np.exp(logp))
            return -v if np.isfinite(v) else 1e30

        best = None
        for s in starts:
            res = minimize(nll, np.log(s), method="L-BFGS-B",
                           bounds=[(np.log(1e-3), np.log(1e4)), (np.log(1e-3), np.log(1e2))])
            if best is None or res.fun < best.fun:
                best = res
        return np.exp(best.x)

    # -- prediction -------------------------------------------------------
    def _factorise(self):
        A = self.kernel(self.z, self.z, *self.theta) + self.C
        self._cho = cho_factor(A, lower=True, check_finite=False)
        self._alpha = cho_solve(self._cho, self.m, check_finite=False)

    def predict(self, zstar) -> GPReconstruction:
        zstar = np.atleast_1d(np.asarray(zstar, float))
        Ks = self.kernel(self.z, zstar, *self.theta)          # (n, n*)
        Kss = self.kernel(zstar, zstar, *self.theta)
        mean = Ks.T @ self._alpha
        v = cho_solve(self._cho, Ks, check_finite=False)
        cov = Kss - Ks.T @ v
        cov = 0.5 * (cov + cov.T)
        return GPReconstruction(zstar, mean, cov, self.theta.copy(),
                                float(self.log_marginal_likelihood(self.theta)), self.kernel_name)
