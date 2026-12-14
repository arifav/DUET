r"""Tension between two data sets that measure the same constant.

Given Monte-Carlo samples of Q(z) = eta r_d 10^{M/5} for data set A (n_A
redshifts) and B (n_B redshifts), we compare two models:

* **split**: Q = a for every point of A and Q = b for every point of B,
* **joint**: Q = c for every point of A and B.

The likelihood is built from the sample distribution itself, either as a
Gaussian with the sample covariance, or with its first Edgeworth correction
(the third cumulant), which captures the skewness of Q coming from the
10^{m/5} and 1/theta transformations:

    L(d) = G(x) [1 + kappa_ijk H_ijk(x) / 6],   x = d - <Q>
    H_ijk = y_i y_j y_k - (Lambda_ij y_k + Lambda_ik y_j + Lambda_jk y_i),
    y = Lambda x,  Lambda = Cov^-1.

Both models are sampled with emcee.  The tension is then reported as

* p-value (chi^2 fraction): fraction of split-model chi^2 values that are
  >= the minimum chi^2 of the joint model (and its distribution over
  chain steps),
* Delta chi^2_min = chi^2_min(joint) - chi^2_min(split), with the
  equivalent Gaussian significance for one extra parameter,
* |a - b| / sqrt(sigma_a^2 + sigma_b^2) from the split-model posteriors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import stats as sps


# --------------------------------------------------------------------------
# Likelihood
# --------------------------------------------------------------------------
class SampleLikelihood:
    """Gaussian or Edgeworth likelihood of a constant-per-block model."""

    def __init__(self, samples: np.ndarray, kind: str = "edgeworth"):
        if kind not in ("gaussian", "edgeworth"):
            raise ValueError("likelihood must be 'gaussian' or 'edgeworth'")
        self.kind = kind
        d = np.asarray(samples, float)
        self.mu = d.mean(axis=1)
        x = d - self.mu[:, None]
        self.Lambda = np.linalg.inv(np.cov(d))
        if kind == "edgeworth":
            # third cumulant kappa_ijk = <x_i x_j x_k>
            self.kappa = np.einsum("in,jn,kn->ijk", x, x, x, optimize=True) / d.shape[1]
            # contraction kappa_ijk Lambda_ij, reused for the 3 symmetric terms of H_ijk
            self._kL = np.einsum("ijk,ij->k", self.kappa, self.Lambda)

    def correction(self, d: np.ndarray) -> float:
        """Edgeworth factor 1 + kappa:H/6 at d (1 for a Gaussian likelihood).

        Values far from 1 (or <= 0) mean the truncated expansion is no longer
        a good approximation of the sample distribution at that point.
        """
        if self.kind == "gaussian":
            return 1.0
        y = self.Lambda @ (d - self.mu)
        cubic = np.tensordot(np.tensordot(self.kappa, y, axes=1) @ y, y, axes=1)
        return 1.0 + (cubic - 3.0 * self._kL @ y) / 6.0

    def loglike(self, d: np.ndarray) -> float:
        x = d - self.mu
        chi2 = x @ self.Lambda @ x
        if self.kind == "gaussian":
            return -0.5 * chi2
        expans = self.correction(d)
        if expans <= 0:
            return -np.inf
        return -0.5 * chi2 + np.log(expans)


def edgeworth_reference(d, mu, Lambda, kappa):
    """Explicit (slow) einsum form of the Edgeworth log-likelihood, used in the tests."""
    x = d - mu
    h0 = np.einsum("i,j,k->ijk", Lambda @ x, Lambda @ x, Lambda @ x)
    h1 = (np.einsum("ij,kt,t->ijk", Lambda, Lambda, x) + np.einsum("ik,jt,t->ijk", Lambda, Lambda, x)
          + np.einsum("jk,it,t->ijk", Lambda, Lambda, x))
    G = np.exp(-0.5 * np.einsum("i,ij,j", x, Lambda, x))
    return np.log(G * (1 + np.einsum("ijk,ijk", kappa, h0 - h1) / 6))


# --------------------------------------------------------------------------
# MCMC
# --------------------------------------------------------------------------
@dataclass
class ChainResult:
    model: str
    chain: np.ndarray          # (n_kept, n_params), flattened
    logprob: np.ndarray        # (n_steps_kept, n_walkers)
    burnin: int
    thin: int
    tau: np.ndarray

    @property
    def chi2(self):
        return -2.0 * self.logprob


class _LogProb:
    """Picklable log-probability (needed for multiprocessing)."""

    def __init__(self, like, blocks, prior):
        self.like, self.blocks, self.prior = like, blocks, prior

    def __call__(self, theta):
        if np.any(theta <= self.prior[0]) or np.any(theta >= self.prior[1]):
            return -np.inf
        d = np.repeat(theta, self.blocks)
        lp = self.like.loglike(d)
        return lp if np.isfinite(lp) else -np.inf


def run_mcmc(like: SampleLikelihood, blocks, prior, nwalkers=20, nsteps=10000,
             processes: int = 1, seed: Optional[int] = None, progress=False, model="") -> ChainResult:
    """Sample a model with one constant per block (``blocks`` = sizes of the blocks)."""
    import emcee

    blocks = np.asarray(blocks, int)
    ndim = blocks.size
    rng = np.random.default_rng(seed)
    logp = _LogProb(like, blocks, prior)

    # Start the walkers in a small ball around the block means of the data.
    # (Uniform starts over the prior can land where the
    # Edgeworth density is <= 0 or exp(-chi2/2) underflows, which stalls emcee.)
    edges = np.concatenate([[0], np.cumsum(blocks)])
    centre = np.array([like.mu[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])
    if not np.isfinite(logp(centre)):
        # e.g. the Edgeworth density is negative at the plain average:
        # start from the best of a random scan of the prior instead
        trial = rng.uniform(prior[0], prior[1], (20000, ndim))
        lp = np.array([logp(t) for t in trial])
        if not np.any(np.isfinite(lp)):
            raise RuntimeError(f"{model}: the log-likelihood is -inf everywhere in the prior "
                               f"{prior}; widen the prior or use the gaussian likelihood")
        centre = trial[np.argmax(lp)]
    width = 1e-3 * np.abs(centre)
    p0 = np.empty((nwalkers, ndim))
    for w in range(nwalkers):
        p = centre
        for _ in range(1000):
            q = np.clip(centre + width * rng.standard_normal(ndim), *prior)
            if np.isfinite(logp(q)):
                p = q
                break
        p0[w] = p

    if processes > 1:
        from multiprocessing import Pool
        with Pool(processes) as pool:
            sampler = emcee.EnsembleSampler(nwalkers, ndim, logp, pool=pool)
            sampler.run_mcmc(p0, nsteps, progress=progress)
    else:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, logp)
        sampler.run_mcmc(p0, nsteps, progress=progress)

    tau = np.atleast_1d(sampler.get_autocorr_time(quiet=True))
    if np.all(np.isfinite(tau)) and 2 * np.max(tau) < nsteps:
        burnin = int(2 * np.max(tau))
        thin = max(1, int(0.5 * np.min(tau)))
    else:
        import logging
        logging.getLogger("duet").warning(
            "%s: autocorrelation time not reliable (tau=%s); using burn-in = nsteps/4, thin = 1."
            " Run a longer chain.", model, tau)
        burnin, thin = nsteps // 4, 1
    return ChainResult(model, sampler.get_chain(discard=burnin, flat=True, thin=thin),
                       sampler.get_log_prob(discard=burnin, thin=thin), burnin, thin, tau)


# --------------------------------------------------------------------------
# Tension metrics
# --------------------------------------------------------------------------
def pvalue_simple(chi2_split, chi2_joint) -> float:
    """Fraction of split-model chi^2 values >= min chi^2 of the joint model."""
    return float(np.mean(np.ravel(chi2_split) >= np.min(chi2_joint)))


def pvalue_distribution(chi2_split, chi2_joint, max_steps: int = 2000):
    """p-value distribution.

    For every pair of chain steps (i, j): fraction of walkers at split-step i
    with chi^2 >= min over walkers of the joint chi^2 at step j.
    """
    cs = np.sort(np.asarray(chi2_split), axis=1)
    cj = np.asarray(chi2_joint).min(axis=1)
    cs = cs[np.linspace(0, len(cs) - 1, min(len(cs), max_steps)).astype(int)]
    cj = cj[np.linspace(0, len(cj) - 1, min(len(cj), max_steps)).astype(int)]
    nw = cs.shape[1]
    out = np.empty((cs.shape[0], cj.size), np.float32)
    for i, row in enumerate(cs):
        out[i] = (nw - np.searchsorted(row, cj, side="left")) / nw
    return out.ravel()


@dataclass
class TensionResult:
    names: tuple
    likelihood: str
    split: ChainResult
    joint: ChainResult
    summary: dict = field(default_factory=dict)


def quantify_tension(Q_a, Q_b, names=("A", "B"), likelihood="edgeworth",
                     prior_split=(0.015, 0.03), prior_joint=(0.015, 0.03),
                     nwalkers=20, nsteps=10000, processes=1, seed=None,
                     progress=False, pvalue_max_steps=2000) -> TensionResult:
    """Run split and joint models and compute the tension metrics."""
    Q = np.vstack([Q_a, Q_b])
    na, nb = len(Q_a), len(Q_b)
    like = SampleLikelihood(Q, likelihood)

    split = run_mcmc(like, [na, nb], prior_split, nwalkers, nsteps, processes,
                     seed, progress, "split")
    joint = run_mcmc(like, [na + nb], prior_joint, nwalkers, nsteps, processes,
                     None if seed is None else seed + 1, progress, "joint")

    a, b = split.chain[:, 0], split.chain[:, 1]
    best_split = split.chain[np.argmax(split.logprob.ravel())]
    best_joint = joint.chain[np.argmax(joint.logprob.ravel())]
    corr_split = float(like.correction(np.repeat(best_split, [na, nb])))
    corr_joint = float(like.correction(np.repeat(best_joint, na + nb)))
    if likelihood == "edgeworth" and not (0.5 < corr_joint < 2 and 0.5 < corr_split < 2):
        import logging
        logging.getLogger("duet").warning(
            "Edgeworth correction factor at the best fit is %.3g (split) / %.3g (joint): the "
            "expansion is unreliable there; compare with likelihood: gaussian", corr_split, corr_joint)
    dchi2 = float(joint.chi2.min() - split.chi2.min())
    p_wilks = float(sps.chi2.sf(max(dchi2, 0.0), df=1))
    pdist = pvalue_distribution(split.chi2, joint.chi2, pvalue_max_steps)

    summary = {
        "datasets": list(names),
        "likelihood": likelihood,
        "n_points": [na, nb],
        "split": {
            names[0]: {"mean": float(a.mean()), "std": float(a.std())},
            names[1]: {"mean": float(b.mean()), "std": float(b.std())},
            "chi2_min": float(split.chi2.min()),
        },
        "joint": {"mean": float(joint.chain[:, 0].mean()), "std": float(joint.chain[:, 0].std()),
                  "chi2_min": float(joint.chi2.min())},
        "difference_sigma": float(abs(a.mean() - b.mean()) / np.hypot(a.std(), b.std())),
        "delta_chi2_min": dchi2,
        "p_value_wilks_1dof": p_wilks,
        "sigma_wilks_1dof": float(sps.norm.isf(p_wilks / 2)) if p_wilks > 0 else float("inf"),
        "p_value_chi2_fraction": pvalue_simple(split.chi2, joint.chi2),
        "p_value_distribution": {"median": float(np.median(pdist)),
                                 "q16": float(np.percentile(pdist, 16)),
                                 "q84": float(np.percentile(pdist, 84))},
        "best_fit": {"split": best_split.tolist(), "joint": best_joint.tolist()},
        "edgeworth_correction_at_best_fit": {"split": corr_split, "joint": corr_joint},
        "mcmc": {"split": {"burnin": split.burnin, "thin": split.thin, "tau": split.tau.tolist()},
                 "joint": {"burnin": joint.burnin, "thin": joint.thin, "tau": joint.tau.tolist()}},
    }
    res = TensionResult(tuple(names), likelihood, split, joint, summary)
    res.pvalue_samples = pdist
    return res
