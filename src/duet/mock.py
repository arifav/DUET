"""Mock SN + BAO data in flat LCDM, to test the pipeline end to end.

The truth is eta = 1 and Q = r_d 10^{M/5} identical for both BAO sets,
unless ``rd_shift_2d`` is non-zero (which injects a tension).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid

C_KMS = 299792.458
TRUTH = {"H0": 70.0, "Om": 0.3, "M": -19.3, "rd": 147.0}

Z_2D = np.array([0.11, 0.235, 0.365, 0.45, 0.47, 0.49, 0.51, 0.53, 0.55, 0.57,
                 0.59, 0.61, 0.63, 0.65, 0.85, 2.225])
Z_3D = np.array([0.51, 0.71, 0.93, 1.32, 2.33])


def comoving_distance(z, H0=TRUTH["H0"], Om=TRUTH["Om"]):
    zg = np.linspace(0, max(3.0, np.max(z) * 1.01), 6000)
    dc = cumulative_trapezoid(C_KMS / (H0 * np.sqrt(Om * (1 + zg) ** 3 + 1 - Om)), zg, initial=0)
    return np.interp(z, zg, dc)


def write_mock(outdir="data/mock", n_sn=900, rd_shift_2d=0.0, seed=0,
               sn_sigma=0.12, sigma_2d=0.03, sigma_3d=0.015):
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    t = TRUTH

    # SNe: log-uniform-ish redshifts, diagonal noise + a small coherent systematic
    z = np.sort(np.concatenate([10 ** rng.uniform(-2, np.log10(1.0), int(0.85 * n_sn)),
                                rng.uniform(1.0, 2.3, n_sn - int(0.85 * n_sn))]))
    dl = (1 + z) * comoving_distance(z)
    m_true = 5 * np.log10(dl) + t["M"] + 25
    syst = 0.02 * np.log1p(z)
    cov = np.diag(np.full(z.size, sn_sigma**2)) + np.outer(syst, syst)
    m = rng.multivariate_normal(m_true, cov)
    np.savetxt(out / "sn_data.txt", np.column_stack([z, z, m, np.sqrt(np.diag(cov))]),
               header="zHD zHEL m sigma_m", fmt="%.6f")
    np.save(out / "sn_cov.npy", cov)

    # 2D BAO: theta in degrees
    rd2 = t["rd"] * (1 + rd_shift_2d)
    da = comoving_distance(Z_2D) / (1 + Z_2D)
    theta = np.degrees(rd2 / ((1 + Z_2D) * da))
    s2 = sigma_2d * theta
    np.savetxt(out / "bao_2d_theta.txt",
               np.column_stack([Z_2D, theta + s2 * rng.standard_normal(Z_2D.size), s2]),
               header="z theta_BAO[deg] sigma[deg]", fmt="%.6f")

    # 3D BAO: D_A / r_d
    da3 = comoving_distance(Z_3D) / (1 + Z_3D) / t["rd"]
    s3 = sigma_3d * da3
    np.savetxt(out / "bao_3d_DA_rd.txt",
               np.column_stack([Z_3D, da3 + s3 * rng.standard_normal(Z_3D.size), s3]),
               header="z D_A/r_d sigma", fmt="%.6f")

    Q = lambda rd: rd * 10 ** (t["M"] / 5)  # noqa: E731
    info = {**t, "rd_shift_2d": rd_shift_2d, "Q_true_2D": Q(rd2), "Q_true_3D": Q(t["rd"]),
            "seed": seed, "n_sn": int(z.size)}
    (out / "truth.json").write_text(json.dumps(info, indent=2))
    return info
