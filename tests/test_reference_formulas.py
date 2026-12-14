"""Check the package against straightforward reference implementations (explicit loops)."""
from itertools import combinations

import numpy as np
import pytest

from duet.gp import SNGaussianProcess, matern32
from duet.io import BAOData
from duet.observables import Samples, bao_to_DA_rd, eta_ratio, make_pairs, rd_10M5
from duet.stats import gls_constant, mode_interval
from duet.tension import SampleLikelihood, edgeworth_reference, pvalue_distribution

rng = np.random.default_rng(0)
N = 4000


def covfunc_m(X_1, X_2, pars):
    sigmaf, l = pars
    r = np.zeros((X_1.shape[0], X_2.shape[0]))
    for i in range(X_1.shape[0]):
        for j in range(X_2.shape[0]):
            r[i, j] = np.abs(X_1[i] - X_2[j])
    return (sigmaf**2) * np.exp(-np.sqrt(3.) * (r / l)) * (1.0 + (np.sqrt(3.) * (r / l)))


def _mock_samples(z, kind):
    m = 20 + 5 * np.log10(z)[:, None] + 0.05 * rng.standard_normal((z.size, N))
    if kind == "theta":
        bao = np.radians(3.0 / (1 + z))[:, None] * (1 + 0.03 * rng.standard_normal((z.size, N)))
    else:
        bao = (5 + 5 * z)[:, None] * (1 + 0.02 * rng.standard_normal((z.size, N)))
    return Samples("x", kind, z, m, bao, bao_to_DA_rd(kind, z, bao))


def test_gp_posterior_matches_reference():
    z = np.sort(rng.uniform(0.01, 2, 60))
    m = 5 * np.log10(z) + 24 + 0.1 * rng.standard_normal(60)
    C = np.diag(np.full(60, 0.01)) + 0.001
    pars = [25.68003562, 0.80736142]
    xs = np.array([0.11, 0.5, 0.85])
    gp = SNGaussianProcess(z, m, C, hyperparameters=pars).predict(xs)

    sig11 = covfunc_m(z, z, pars) + C
    sig12 = covfunc_m(z, xs, pars)
    K = covfunc_m(xs, xs, pars) - sig12.T @ np.linalg.inv(sig11) @ sig12
    mean = sig12.T @ np.linalg.inv(sig11) @ m

    np.testing.assert_allclose(gp.cov, K, rtol=1e-4, atol=1e-7)
    np.testing.assert_allclose(gp.mean, mean, rtol=1e-9)
    np.testing.assert_allclose(matern32(z, xs, *pars), sig12)


def test_eta_2d_matches_reference():
    z = np.array([0.11, 0.235, 0.365, 0.45, 0.85, 2.225])
    s = _mock_samples(z, "theta")
    theta, mz = s.bao, s.m
    pairs1 = np.flip(np.array(list(combinations(z, 2))), axis=1)
    z12, z22 = pairs1[:, 0], pairs1[:, 1]
    ratio = np.zeros((len(pairs1), N))
    diff = np.zeros_like(ratio)
    for i in range(len(pairs1)):
        ratio[i] = theta[z == z12[i]] / theta[z == z22[i]]
        diff[i] = mz[z == z12[i]] - mz[z == z22[i]]
    lhs2 = ((ratio * 10 ** (diff / 5)).T * ((1 + z22) / (1 + z12))).T
    np.testing.assert_allclose(eta_ratio(s, make_pairs(z, "all")), lhs2, rtol=1e-10)


def test_eta_3d_matches_reference():
    z = np.array([0.51, 0.71, 0.93, 1.32, 2.33])
    s = _mock_samples(z, "DA_over_rd")
    DA, mz = s.bao, s.m
    pairs = np.flip(np.array(list(combinations(z, 2))), axis=1)
    z1, z2 = pairs[:, 0], pairs[:, 1]
    ratio = np.zeros((len(pairs), N))
    diff = np.zeros_like(ratio)
    for i in range(len(pairs)):
        ratio[i] = DA[z == z2[i]] / DA[z == z1[i]]
        diff[i] = mz[z == z1[i]] - mz[z == z2[i]]
    lhs = ((ratio * 10 ** (diff / 5)).T * ((1 + z2) / (1 + z1)) ** 2).T
    np.testing.assert_allclose(eta_ratio(s, make_pairs(z, "all")), lhs, rtol=1e-10)
    # indices [0, 4, 7, 9] of the full list are the consecutive pairs
    np.testing.assert_allclose(eta_ratio(s, make_pairs(z, "consecutive")), lhs[[0, 4, 7, 9]])


def test_rd10M5_matches_reference():
    z2 = np.array([0.11, 0.5, 0.85])
    s2 = _mock_samples(z2, "theta")
    ref2 = (10 ** (s2.m / 5)) * s2.bao * 1e-5 / (1 + z2[:, None])
    np.testing.assert_allclose(rd_10M5(s2), ref2, rtol=1e-10)

    z3 = np.array([0.51, 0.71, 0.93])
    s3 = _mock_samples(z3, "DA_over_rd")
    theta3d = (1 / s3.bao) / (1 + z3[:, None])
    ref3 = (10 ** (s3.m / 5)) * theta3d * 1e-5 / (1 + z3[:, None])
    np.testing.assert_allclose(rd_10M5(s3), ref3, rtol=1e-10)


def test_DM_kind():
    z = np.array([0.5, 1.0])
    np.testing.assert_allclose(bao_to_DA_rd("DM_over_rd", z, np.array([[3.0], [4.0]])).ravel(), [2.0, 2.0])


def test_mode_interval_matches_reference():
    x = rng.lognormal(0, 0.3, 10000)
    hist, bins1 = np.histogram(x, bins=80)
    bins = (bins1[1:] + bins1[:-1]) / 2
    peak = bins[np.argmax(hist)]
    v = np.abs(x - peak)
    thr = np.sort(v)[int(0.68 * v.shape[0])]
    assert mode_interval(x, 80) == (peak, np.min(x[v <= thr]), np.max(x[v <= thr]))


def test_gls_matches_wcov():
    d = rng.normal(0.02, 0.001, (4, 3000)) + rng.normal(0, 0.0005, 3000)
    x = d - d.mean(axis=1, keepdims=True)
    w = np.linalg.inv(np.cov(x))
    ref = (np.sum(np.einsum("i, ij->j", d.mean(axis=1), w)) / np.sum(w), np.sqrt(1 / np.sum(w)))
    np.testing.assert_allclose(gls_constant(d), ref)


@pytest.mark.parametrize("n", [3, 7])
def test_edgeworth_fast_equals_reference(n):
    d = 0.02 * rng.lognormal(0, 0.05, (n, 5000))
    like = SampleLikelihood(d, "edgeworth")
    x = d - d.mean(axis=1, keepdims=True)
    kappa = np.zeros((n, n, n))
    for i in range(n):           # explicit third cumulant
        for j in range(n):
            for k in range(n):
                kappa[i, j, k] = np.sum(x[i] * x[j] * x[k]) / d.shape[1]
    np.testing.assert_allclose(like.kappa, kappa, rtol=1e-8, atol=1e-20)
    for c in (0.0199, 0.02, 0.0203):
        theta = np.full(n, c)
        np.testing.assert_allclose(like.loglike(theta),
                                   edgeworth_reference(theta, like.mu, like.Lambda, kappa), rtol=1e-8)


def test_pvalue_distribution_matches_loop():
    a = rng.normal(10, 2, (40, 20))
    b = rng.normal(12, 2, (30, 20))
    chi2_s = np.sort(a)
    r = np.zeros((40, 30))
    for i in range(40):
        for j in range(30):
            r[i, j] = np.array(np.where(chi2_s[i] >= np.min(b[j]))).shape[1] / chi2_s.shape[1]
    np.testing.assert_allclose(pvalue_distribution(a, b), r.ravel(), rtol=1e-6)


def test_bao_cut_and_sort():
    b = BAOData("t", "theta", np.array([0.5, 0.1, 2.2]), np.array([2.0, 5.0, 1.0]), np.ones(3) * 0.1)
    assert np.all(b.z == [0.1, 0.5, 2.2]) and np.all(b.value == [5.0, 2.0, 1.0])
    assert b.cut(z_max=1.0).z.size == 2
