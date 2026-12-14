r"""Calibrator-free observables built from m(z) and BAO.

Notation
--------
m(z)         SN apparent magnitude, m = 5 log10(D_L / Mpc) + M + 25
D_A / r_d    from BAO.  2D BAO give theta = r_d / [(1+z) D_A]
eta(z)       distance-duality parameter, D_L = eta (1+z)^2 D_A

1. Distance-duality ratio for a pair z_i > z_j (both M and r_d cancel):

   eta_i / eta_j = (D_A,j / D_A,i) 10^{(m_i - m_j)/5} [(1+z_j)/(1+z_i)]^2

   which for 2D BAO is identical to
   (theta_i / theta_j) 10^{(m_i - m_j)/5} (1+z_j)/(1+z_i).

2. The combination that is constant in z when eta = 1:

   Q(z) = 10^{m/5} 10^{-5} / [(1+z)^2 D_A/r_d]  =  eta(z) * r_d * 10^{M/5}

   Two BAO data sets measuring
   the same observable must give the same constant Q; the tension module
   tests exactly that.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .io import BAOData


# --------------------------------------------------------------------------
# Samples
# --------------------------------------------------------------------------
@dataclass
class Samples:
    """Monte-Carlo realisations at the BAO redshifts (shape: n_z x n_samples)."""

    name: str
    kind: str
    z: np.ndarray
    m: np.ndarray            # SN magnitudes from the GP
    bao: np.ndarray          # BAO observable in its native units (theta in radians)
    DA_rd: np.ndarray        # D_A / r_d derived from ``bao``

    @property
    def n_samples(self):
        return self.m.shape[1]


def bao_to_DA_rd(kind: str, z, values):
    """Convert BAO samples (n_z x N) to D_A / r_d.  theta must be in radians."""
    z = np.asarray(z)[:, None]
    if kind == "theta":
        return 1.0 / ((1.0 + z) * values)
    if kind == "DA_over_rd":
        return values
    if kind == "DM_over_rd":
        return values / (1.0 + z)
    raise ValueError(kind)


def sample_bao(bao: BAOData, n: int, rng: np.random.Generator) -> np.ndarray:
    """Gaussian draws of the BAO observable (theta returned in radians)."""
    mean, cov = bao.value, bao.covariance
    if bao.kind == "theta":
        mean, cov = np.radians(mean), cov * np.radians(1.0) ** 2
    if bao.cov is None:
        return mean[:, None] + np.sqrt(np.diag(cov))[:, None] * rng.standard_normal((mean.size, n))
    return rng.multivariate_normal(mean, cov, n).T


def sample_m(mean, cov, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multivariate_normal(mean, cov, n, method="svd").T


def make_samples(bao: BAOData, m_samples: np.ndarray, rng, n: int) -> Samples:
    b = sample_bao(bao, n, rng)
    return Samples(bao.name, bao.kind, bao.z.copy(), m_samples, b, bao_to_DA_rd(bao.kind, bao.z, b))


# --------------------------------------------------------------------------
# Distance duality
# --------------------------------------------------------------------------
def make_pairs(z, mode: str = "consecutive"):
    """Index pairs (i, j) with z_i > z_j.

    * ``consecutive`` : (1,0), (2,1), (3,2), ...   neighbouring redshifts
    * ``reference``   : (1,0), (2,0), (3,0), ...   every z against the lowest one
    * ``all``         : every combination (j < i)
    """
    n = len(z)
    if mode == "consecutive":
        return [(i + 1, i) for i in range(n - 1)]
    if mode == "reference":
        return [(i, 0) for i in range(1, n)]
    if mode == "all":
        return [(j, i) for i, j in combinations(range(n), 2)]
    raise ValueError("pairs must be 'consecutive', 'reference' or 'all'")


def eta_ratio(s: Samples, pairs):
    """eta(z_i)/eta(z_j) samples for each pair, shape (n_pairs, N)."""
    i = np.array([p[0] for p in pairs])
    j = np.array([p[1] for p in pairs])
    zi, zj = s.z[i][:, None], s.z[j][:, None]
    return (s.DA_rd[j] / s.DA_rd[i]) * 10 ** ((s.m[i] - s.m[j]) / 5.0) * ((1 + zj) / (1 + zi)) ** 2


# --------------------------------------------------------------------------
# r_d * 10^{M/5}
# --------------------------------------------------------------------------
def rd_10M5(s: Samples) -> np.ndarray:
    """Q(z) = eta r_d 10^{M/5} samples, shape (n_z, N)."""
    z = s.z[:, None]
    return 10 ** (s.m / 5.0) * 1e-5 / ((1.0 + z) ** 2 * s.DA_rd)


def error_budget(s: Samples) -> dict:
    """Fractional contribution (%) of SN and BAO to the variance of Q(z)."""
    dm = np.std(s.m, axis=1) * np.log(10) / 5.0
    dd = np.std(s.DA_rd, axis=1) / np.mean(s.DA_rd, axis=1)
    tot = dm**2 + dd**2
    return {"z": s.z, "SN_percent": 100 * dm**2 / tot, "BAO_percent": 100 * dd**2 / tot}
