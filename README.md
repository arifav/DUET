# DUET

**DUET** (Distance dUality and tEnsion Test) is a model- and calibrator-independent pipeline for testing
whether two data sets of the **same observable** agree, and whether the
distance-duality relation they rely on holds. It is designed for baryon
acoustic oscillation (BAO) data, with Type Ia supernovae (SNe Ia) as a
redshift interpolator: a Gaussian process reconstructs the SN apparent
magnitude $m(z)$ at the BAO redshifts, so no cosmological model is assumed.
The SN absolute magnitude $M$ and the sound horizon $r_d$ are never fixed:
they either cancel or are kept together as one combination.

DUET has two main uses:

1. **Distance-duality (Etherington) test.** For each pair of BAO redshifts it
   computes $\eta(z_i)/\eta(z_j)$, where $D_L = \eta\,(1+z)^2 D_A$. Both $M$
   and $r_d$ cancel in the ratio, and any deviation from 1 signals a violation
   of the distance-duality relation.
2. **Tension between BAO data sets** (e.g. 2D vs 3D BAO). At each redshift it
   reconstructs $\bar r_d\,10^{M/5}$, which must be the same constant for every
   data set if $\eta = 1$. Fitting one constant per data set against a single
   shared constant measures how far the two data sets disagree.

## Method

With `m = 5 log10(D_L/Mpc) + M + 25`, `D_L = eta (1+z)^2 D_A` and BAO giving
`D_A/r_d`. For 2D BAO, `theta = r_d / [(1+z) D_A]`.

**Distance duality** for z_i > z_j:

```
eta_i / eta_j = (D_A,j / D_A,i) * 10^{(m_i - m_j)/5} * [(1+z_j)/(1+z_i)]^2
```

**Calibrator combination**:

```
Q(z) = 10^{m/5} 10^{-5} / [(1+z)^2 D_A/r_d] = eta(z) * r_d * 10^{M/5}
```

**Tension.** Two models are fitted to the Monte-Carlo samples of Q:
*split* (one constant per data set) and *joint* (one shared constant). The fits
use either a Gaussian likelihood or an Edgeworth-corrected one (the third
cumulant of the samples). Both are sampled with `emcee`. The pipeline reports:

* the chi² fraction p-value: the fraction of split-model chi² ≥ the joint-model chi²_min, plus its distribution,
* Δchi²_min with the equivalent 1-dof significance,
* |a − b| / sqrt(σ_a² + σ_b²).

## Install

```bash
git clone https://github.com/arifav/duet.git && cd duet
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"       # dev adds pytest and getdist (for the contour plots)
pytest                        # ~15 s
```

## Usage

```bash
# 1. try it on mock data (flat LCDM, eta = 1, no tension)
duet mock data/mock                 # --rd-shift 0.1 injects a tension
duet run configs/mock.yaml

# 2. real data: put the files in data/ (see data/README.md), then
duet run configs/pantheon_plus.yaml       # Pantheon+: 2D + DESI DR1, with tension
duet run configs/pantheon_DESIDR1.yaml    # Pantheon+: DESI DR1 only
duet run configs/desy5.yaml

# re-run only some stages (they reuse what is saved on disk)
duet run configs/pantheon_plus.yaml --stages tension --nsteps 20000
```

Each run writes to `outputs/<name>/`:

| file | content |
|---|---|
| `gp.json`, `gp_m_at_<bao>.csv` | GP hyperparameters, m(z) mean and sigma at the BAO redshifts |
| `samples_<bao>.npz` | the N realisations of m, the BAO observable and D_A/r_d |
| `eta_<bao>.csv`, `eta_samples_<bao>.npy` | eta_i/eta_j: mode, asymmetric 68% errors, mean, std, equal-tail interval |
| `rd10M5_<bao>.csv` | r_d 10^{M/5} per redshift, plus the SN vs BAO share of the variance |
| `analysis_summary.json` | all of the above, plus the GLS constant per data set |
| `tension_<A>_vs_<B>_<likelihood>.{json,npz}` | tension metrics, chains and chi² |
| `figures/` | GP reconstruction, eta boxes/pairs, r_d 10^{M/5} vs z, contours, chi² |
| `config_used.yaml` | the exact configuration of the run |

The building blocks can also be used from Python (see `examples/quickstart.ipynb`):

```python
import duet
gp  = duet.SNGaussianProcess(z_sn, m_sn, cov_sn)        # Matern-3/2, trained
rec = gp.predict(z_bao)                                # mean + full covariance
eta = duet.eta_ratio(samples, bt.make_pairs(z_bao))      # (n_pairs, N)
Q   = duet.rd_10M5(samples)
res = duet.quantify_tension(Q_2d, Q_3d, ("2D", "3D"), likelihood="edgeworth")
```

## Configuration

See `configs/pantheon_plus.yaml` for a fully commented example. The main switches are:

* `sn.loader`: `pantheon_prepared`, `pantheon_official`, `desy5` or `npz`.
* `gp.hyperparameters`: fixed `[sigma_f, l]`, or `null` to train them.
* `bao[].kind`: `theta` (degrees), `DA_over_rd` or `DM_over_rd`. `bao[].z_max` drops points beyond the SN range.
* `sn_sampling`: `independent` (separate GP draws per BAO set) or `correlated` (draws m(z) jointly at all BAO redshifts).
* `eta.pairs`: `consecutive`, `reference` (all relative to the lowest z) or `all`.
* `tension.likelihood`: `edgeworth` or `gaussian`. Also set the priors, `nwalkers`, `nsteps` and `processes`.

## Repository layout

```
src/duet/
  io.py           SN and BAO loaders (Pantheon+, DES-Y5, generic tables)
  gp.py           GP reconstruction of m(z) with full covariance
  observables.py  BAO/m samples, eta ratios, r_d 10^{M/5}, error budget
  stats.py        mode + 68% interval, GLS constant
  tension.py      Gaussian / Edgeworth likelihood, emcee, tension metrics
  plotting.py     figures
  pipeline.py     config-driven stages: samples -> analysis -> tension
  cli.py          `duet` command
  mock.py         mock data for testing
configs/          one YAML per analysis
data/             BAO tables (tracked); SN files go in data/sn (git-ignored)
tests/            checks against reference implementations + end-to-end mock run
```



## Reproducing published numbers

The configs fix the GP hyperparameters ([sigma_f, ell]) to the values obtained
with the optimization of the GP likelihood: e.g. Pantheon+ (25.680, 0.807) and DES-Y5 (19.851, 1.432). With
`hyperparameters: null` they are re-trained on the data by maximising the GP marginal
likelihood. Comparing the two is a good first check on the real data.

## Support

Please note that this version is an ongoing version, with a few unfinished features. Use it with care. For any questions or detected bugs, please email me at afavale@roma2.infn.it .


## Citation

If you use this code, please cite:

Favale A., Gómez-Valent A., Migliaccio M., "Quantification of 2D vs 3D BAO tension using SNIa as a redshift interpolator and test of the Etherington relation"
Phys. Lett. B 858 (2024) 139027,
[doi:10.1016/j.physletb.2024.139027](https://doi.org/10.1016/j.physletb.2024.139027)


