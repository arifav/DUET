"""Command-line interface:  ``duet run configs/pantheon.yaml``."""
from __future__ import annotations

import argparse
import json
import logging

from .pipeline import STAGES, Pipeline, load_config


def main(argv=None):
    p = argparse.ArgumentParser(prog="duet", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the pipeline from a YAML config")
    r.add_argument("config")
    r.add_argument("--stages", default=",".join(STAGES),
                   help=f"comma-separated subset of {STAGES} (default: all)")
    r.add_argument("--nsteps", type=int, help="override tension.nsteps")
    r.add_argument("--n-samples", type=int, help="override n_samples")
    r.add_argument("--seed", type=int, help="override seed")
    r.add_argument("-q", "--quiet", action="store_true")

    m = sub.add_parser("mock", help="write a mock data set (for testing the pipeline)")
    m.add_argument("outdir", nargs="?", default="data/mock")
    m.add_argument("--rd-shift", type=float, default=0.0,
                   help="fractional shift of r_d in the 2D BAO set, to inject a tension")
    m.add_argument("--seed", type=int, default=0)

    a = p.parse_args(argv)
    if a.cmd == "mock":
        from .mock import write_mock
        print(json.dumps(write_mock(a.outdir, rd_shift_2d=a.rd_shift, seed=a.seed), indent=2))
        return

    logging.basicConfig(level=logging.WARNING if a.quiet else logging.INFO,
                        format="%(levelname)s %(message)s")
    cfg = load_config(a.config)
    if a.nsteps:
        cfg["tension"]["nsteps"] = a.nsteps
    if a.n_samples:
        cfg["n_samples"] = a.n_samples
    if a.seed is not None:
        cfg["seed"] = a.seed
    if a.quiet:
        cfg["tension"]["progress"] = False
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    bad = set(stages) - set(STAGES)
    if bad:
        p.error(f"unknown stages {bad}")
    result = Pipeline(cfg).run(stages)
    if "tension" in result:
        t = result["tension"]
        print(f"\nTension {t['datasets'][0]} vs {t['datasets'][1]} ({t['likelihood']}):")
        for k in ("difference_sigma", "delta_chi2_min", "sigma_wilks_1dof", "p_value_chi2_fraction"):
            print(f"  {k:20s} {t[k]:.4g}")


if __name__ == "__main__":
    main()
