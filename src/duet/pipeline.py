"""End-to-end pipeline driven by a YAML config.

Stages
------
1. ``samples``  : load SN + BAO, train the GP on the SNe, draw N realisations
                  of m(z) and of the BAO observable at the BAO redshifts.
2. ``analysis`` : distance-duality ratios eta_i/eta_j and Q(z) = r_d 10^{M/5}
                  for every BAO data set, with summaries, tables and plots.
3. ``tension``  : split-vs-joint MCMC on Q for two BAO data sets.

Every stage writes to ``<output_dir>/<name>/`` and later stages read from
there, so you can re-run e.g. only the tension stage.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import numpy as np
import yaml

from . import plotting
from .gp import SNGaussianProcess
from .io import load_bao, load_sn
from .observables import (Samples, error_budget, eta_ratio, make_pairs, make_samples,
                          rd_10M5, sample_m)
from .stats import gls_constant, summarise
from .tension import quantify_tension

log = logging.getLogger("duet")
STAGES = ("samples", "analysis", "tension")

DEFAULTS = {
    "seed": None,
    "n_samples": 10000,
    "output_dir": "outputs",
    "base_dir": ".",
    "sn_sampling": "independent",
    "gp": {"kernel": "matern32", "hyperparameters": None},
    "eta": {"enabled": True, "pairs": "consecutive", "bins": 80, "level": 0.68},
    "rd10M5": {"bins": 80, "level": 0.68},
    "tension": {"enabled": False, "datasets": None, "likelihood": "edgeworth",
                "prior_split": [0.015, 0.03], "prior_joint": [0.015, 0.03],
                "nwalkers": 20, "nsteps": 10000, "processes": 1, "progress": True,
                "pvalue_max_steps": 2000},
}


def _merge(base, new):
    out = dict(base)
    for k, v in (new or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_config(path) -> dict:
    with open(path) as f:
        cfg = _merge(DEFAULTS, yaml.safe_load(f))
    for key in ("name", "sn", "bao"):
        if key not in cfg:
            raise ValueError(f"config is missing '{key}'")
    names = [b["name"] for b in cfg["bao"]]
    if len(set(names)) != len(names):
        raise ValueError("BAO data set names must be unique")
    return cfg


def _write_csv(path, columns: dict):
    keys = list(columns)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for row in zip(*[np.atleast_1d(columns[k]) for k in keys]):
            w.writerow([f"{v:.8g}" if isinstance(v, (float, np.floating)) else v for v in row])


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


# --------------------------------------------------------------------------
class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base = Path(cfg["base_dir"])
        self.out = Path(cfg["output_dir"]) / cfg["name"]
        self.fig = self.out / "figures"
        self.fig.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(cfg["seed"])
        self.samples: dict[str, Samples] = {}

    # -- stage 1 ----------------------------------------------------------
    def run_samples(self):
        cfg = self.cfg
        sn = load_sn(cfg["sn"], self.base)
        baos = [load_bao(b, self.base) for b in cfg["bao"]]
        log.info("SN: %s, %d objects, z in [%.4f, %.4f]", sn.name, sn.z.size, sn.z.min(), sn.z.max())
        for b in baos:
            log.info("BAO %s (%s): %d points, z = %s", b.name, b.kind, b.z.size, np.round(b.z, 3))
            if b.z.max() > sn.z.max():
                log.warning("BAO %s has z=%.3f beyond the SN range (z_max=%.3f): the GP extrapolates",
                            b.name, b.z.max(), sn.z.max())

        gp = SNGaussianProcess(sn.z, sn.m, sn.cov, cfg["gp"]["kernel"], cfg["gp"]["hyperparameters"])
        log.info("GP hyperparameters (sigma_f, l) = %s (%s)", np.round(gp.theta, 5),
                 "trained" if gp.trained else "fixed")

        N = cfg["n_samples"]
        recs = {b.name: gp.predict(b.z) for b in baos}
        if cfg["sn_sampling"] == "correlated":
            zall = np.concatenate([b.z for b in baos])
            joint = gp.predict(zall)
            m_all = sample_m(joint.mean, joint.cov, N, self.rng)
            splits = np.cumsum([b.z.size for b in baos])[:-1]
            m_by = dict(zip([b.name for b in baos], np.split(m_all, splits)))
        elif cfg["sn_sampling"] == "independent":
            m_by = {b.name: sample_m(recs[b.name].mean, recs[b.name].cov, N, self.rng) for b in baos}
        else:
            raise ValueError("sn_sampling must be 'independent' or 'correlated'")

        gp_info = {"sn": sn.name, "n_sn": int(sn.z.size), "sn_meta": sn.meta,
                   "hyperparameters": gp.theta, "trained": gp.trained,
                   "log_marginal_likelihood": gp.log_marginal_likelihood(gp.theta),
                   "reconstruction": {}}
        for b in baos:
            r = recs[b.name]
            s = make_samples(b, m_by[b.name], self.rng, N)
            self.samples[b.name] = s
            np.savez_compressed(self.out / f"samples_{b.name}.npz", name=s.name, kind=s.kind,
                                z=s.z, m=s.m, bao=s.bao, DA_rd=s.DA_rd)
            gp_info["reconstruction"][b.name] = {"z": r.z, "m_mean": r.mean, "m_sigma": r.sigma}
            _write_csv(self.out / f"gp_m_at_{b.name}.csv",
                       {"z": r.z, "m_mean": r.mean, "m_sigma": r.sigma})

        with open(self.out / "gp.json", "w") as f:
            json.dump(_jsonable(gp_info), f, indent=2)
        curve = gp.predict(np.geomspace(sn.z.min(), max(sn.z.max(), max(b.z.max() for b in baos)), 300))
        plotting.plot_gp(sn, curve, np.concatenate([b.z for b in baos]),
                         f"{sn.name}: GP reconstruction", self.fig / "gp_reconstruction.png")

    def _load_samples(self):
        for b in self.cfg["bao"]:
            p = self.out / f"samples_{b['name']}.npz"
            if not p.exists():
                raise FileNotFoundError(f"{p} not found: run the 'samples' stage first")
            d = np.load(p)
            self.samples[b["name"]] = Samples(str(d["name"]), str(d["kind"]), d["z"], d["m"],
                                              d["bao"], d["DA_rd"])

    # -- stage 2 ----------------------------------------------------------
    def run_analysis(self):
        cfg = self.cfg
        if not self.samples:
            self._load_samples()
        sn_name = cfg["sn"].get("name", cfg["sn"]["loader"])
        rd_plot, summary = [], {}
        for k, (name, s) in enumerate(self.samples.items()):
            color = plotting.PALETTE[k % len(plotting.PALETTE)]
            entry = {}
            if cfg["eta"]["enabled"] and s.z.size > 1:
                pairs = make_pairs(s.z, cfg["eta"]["pairs"])
                eta = eta_ratio(s, pairs)
                es = summarise(eta, cfg["eta"]["bins"], cfg["eta"]["level"])
                z_hi = s.z[[p[0] for p in pairs]]
                z_lo = s.z[[p[1] for p in pairs]]
                _write_csv(self.out / f"eta_{name}.csv", {"z_i": z_hi, "z_j": z_lo, **es})
                np.save(self.out / f"eta_samples_{name}.npy", eta)
                label = f"{name} + {sn_name}"
                if cfg["eta"]["pairs"] == "consecutive":
                    plotting.plot_eta_boxes(z_lo, z_hi, es, label, color, self.fig / f"eta_boxes_{name}.png")
                plotting.plot_eta_pairs(z_lo, z_hi, es, label, color, self.fig / f"eta_pairs_{name}.png")
                entry["eta"] = {"pairs": cfg["eta"]["pairs"], "z_i": z_hi, "z_j": z_lo, **es}

            Q = rd_10M5(s)
            qs = summarise(Q, cfg["rd10M5"]["bins"], cfg["rd10M5"]["level"])
            gls = gls_constant(Q) if s.z.size > 1 else (float(Q.mean()), float(Q.std()))
            budget = error_budget(s)
            _write_csv(self.out / f"rd10M5_{name}.csv",
                       {"z": s.z, **qs, "SN_var_percent": budget["SN_percent"],
                        "BAO_var_percent": budget["BAO_percent"]})
            rd_plot.append((f"{name} + {sn_name}", s.z, qs, gls))
            entry["rd10M5"] = {"gls_constant": gls[0], "gls_sigma": gls[1]}
            summary[name] = entry
        plotting.plot_rd10M5(rd_plot, self.fig / "rd10M5.png", sn_name)
        with open(self.out / "analysis_summary.json", "w") as f:
            json.dump(_jsonable(summary), f, indent=2)
        return summary

    # -- stage 3 ----------------------------------------------------------
    def run_tension(self):
        t = self.cfg["tension"]
        if not self.samples:
            self._load_samples()
        names = t["datasets"] or list(self.samples)[:2]
        if len(names) != 2:
            raise ValueError("tension.datasets must name exactly two BAO data sets")
        Qa, Qb = (rd_10M5(self.samples[n]) for n in names)
        log.info("Tension %s vs %s (%s likelihood, %d walkers x %d steps)",
                 names[0], names[1], t["likelihood"], t["nwalkers"], t["nsteps"])
        res = quantify_tension(Qa, Qb, tuple(names), t["likelihood"], t["prior_split"],
                               t["prior_joint"], t["nwalkers"], t["nsteps"], t["processes"],
                               self.cfg["seed"], t["progress"], t["pvalue_max_steps"])
        tag = f"{names[0]}_vs_{names[1]}_{t['likelihood']}"
        np.savez_compressed(self.out / f"tension_{tag}.npz",
                            split_chain=res.split.chain, split_logprob=res.split.logprob,
                            joint_chain=res.joint.chain, joint_logprob=res.joint.logprob,
                            pvalue_samples=res.pvalue_samples)
        with open(self.out / f"tension_{tag}.json", "w") as f:
            json.dump(_jsonable(res.summary), f, indent=2)
        plotting.plot_tension(res, self.fig / f"tension_{tag}.png")
        plotting.plot_chi2(res, self.fig / f"chi2_{tag}.png")
        return res

    # ---------------------------------------------------------------------
    def run(self, stages=None):
        stages = list(stages or STAGES)
        with open(self.out / "config_used.yaml", "w") as f:
            yaml.safe_dump(self.cfg, f, sort_keys=False)
        result = {}
        if "samples" in stages:
            self.run_samples()
        if "analysis" in stages:
            result["analysis"] = self.run_analysis()
        if "tension" in stages and self.cfg["tension"]["enabled"]:
            result["tension"] = self.run_tension().summary
        return result
