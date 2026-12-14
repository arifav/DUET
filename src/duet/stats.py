"""Summary statistics of 1D sample distributions."""
from __future__ import annotations

import numpy as np


def mode_interval(x, bins: int = 80, level: float = 0.68):
    """Histogram mode and the shortest-around-the-mode interval containing ``level``.

    Recipe: take the histogram peak, then keep the
    ``level`` fraction of samples closest to it.
    Returns (mode, lower, upper).
    """
    x = np.asarray(x)
    hist, edges = np.histogram(x, bins=bins)
    centres = 0.5 * (edges[1:] + edges[:-1])
    peak = centres[np.argmax(hist)]
    v = np.abs(x - peak)
    thr = np.sort(v)[int(level * v.size)]
    inside = x[v <= thr]
    return peak, inside.min(), inside.max()


def summarise(samples, bins: int = 80, level: float = 0.68) -> dict:
    """Mode, asymmetric errors, mean, std and equal-tail interval for each row."""
    samples = np.atleast_2d(samples)
    out = {k: [] for k in ("mode", "err_lo", "err_hi", "mean", "std", "q_lo", "q_hi")}
    tail = 50 * (1 - level)
    for row in samples:
        pk, lo, hi = mode_interval(row, bins, level)
        out["mode"].append(pk)
        out["err_lo"].append(pk - lo)
        out["err_hi"].append(hi - pk)
        out["mean"].append(row.mean())
        out["std"].append(row.std())
        q = np.percentile(row, [tail, 100 - tail])
        out["q_lo"].append(q[0])
        out["q_hi"].append(q[1])
    return {k: np.array(v) for k, v in out.items()}


def gls_constant(samples):
    """Best-fit constant to correlated rows (generalised least squares).

    weights = inverse sample covariance.
    Returns (value, sigma).
    """
    samples = np.atleast_2d(samples)
    w = np.linalg.inv(np.cov(samples))
    mu = samples.mean(axis=1)
    return float(np.sum(mu @ w) / np.sum(w)), float(np.sqrt(1.0 / np.sum(w)))
