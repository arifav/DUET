"""Model- and calibrator-independent tests with SNe Ia and BAO.

* distance-duality (Etherington) ratios eta(z_i)/eta(z_j),
* the combination r_d 10^{M/5} and the tension between two BAO data sets,

using a Gaussian-process reconstruction of the SN apparent magnitude m(z) as a
redshift interpolator, so that neither the SN absolute magnitude M nor the
sound horizon r_d has to be assumed.
"""
from .gp import SNGaussianProcess
from .io import BAOData, SNData, load_bao, load_sn
from .observables import eta_ratio, make_pairs, rd_10M5
from .pipeline import Pipeline, load_config
from .stats import gls_constant, mode_interval, summarise
from .tension import SampleLikelihood, quantify_tension

__version__ = "0.1.0"

__all__ = [
    "SNGaussianProcess", "BAOData", "SNData", "load_bao", "load_sn", "eta_ratio", "make_pairs",
    "rd_10M5", "Pipeline", "load_config", "gls_constant", "mode_interval", "summarise",
    "SampleLikelihood", "quantify_tension",
]
