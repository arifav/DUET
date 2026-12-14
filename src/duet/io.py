"""Data loaders for SNe Ia (the redshift interpolator) and BAO data sets.

Every loader returns a plain container with numpy arrays, so the rest of the
pipeline never needs to know which survey the data came from.

Supported formats
-----------------
SNe Ia
    * ``pantheon_prepared`` : a text table with columns ``zHD zHEL m [sigma_m]``
      plus a covariance matrix (e.g. the ``Pan+_data.dat`` / ``Pan+_cov.dat`` files).
    * ``pantheon_official`` : the public ``Pantheon+SH0ES.dat`` table (read by
      column name) and ``Pantheon+SH0ES_STAT+SYS.cov``.
    * ``desy5``             : the DES-SN5YR Hubble-diagram file, its metadata
      file (for ``mB_corr``) and covariance.

BAO
    * ``theta``       : transverse (2D) BAO angular scale, in degrees.
    * ``DA_over_rd``  : D_A / r_d   (3D BAO).
    * ``DM_over_rd``  : D_M / r_d   (3D BAO, as published by DESI).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

BAO_KINDS = ("theta", "DA_over_rd", "DM_over_rd")


# --------------------------------------------------------------------------
# Containers
# --------------------------------------------------------------------------
@dataclass
class SNData:
    """Apparent magnitudes of SNe Ia, sorted by redshift."""

    name: str
    z: np.ndarray            # redshift used as GP input (zHD)
    m: np.ndarray            # apparent magnitude used as GP target
    cov: np.ndarray          # full covariance of m
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        n = self.z.size
        if self.m.size != n or self.cov.shape != (n, n):
            raise ValueError(
                f"{self.name}: inconsistent sizes z={n}, m={self.m.size}, cov={self.cov.shape}"
            )

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))


@dataclass
class BAOData:
    """A BAO data set with independent (diagonal) Gaussian errors."""

    name: str
    kind: str                # one of BAO_KINDS
    z: np.ndarray
    value: np.ndarray        # degrees for 'theta', dimensionless otherwise
    sigma: np.ndarray
    cov: Optional[np.ndarray] = None   # optional full covariance

    def __post_init__(self):
        if self.kind not in BAO_KINDS:
            raise ValueError(f"BAO kind must be one of {BAO_KINDS}, got {self.kind!r}")
        order = np.argsort(self.z)
        if not np.all(order == np.arange(self.z.size)):
            self.z, self.value, self.sigma = self.z[order], self.value[order], self.sigma[order]
            if self.cov is not None:
                self.cov = self.cov[np.ix_(order, order)]

    @property
    def covariance(self) -> np.ndarray:
        return self.cov if self.cov is not None else np.diag(self.sigma**2)

    def cut(self, z_max: Optional[float] = None, z_min: Optional[float] = None) -> "BAOData":
        """Return a copy keeping only z_min <= z <= z_max."""
        keep = np.ones(self.z.size, bool)
        if z_max is not None:
            keep &= self.z <= z_max
        if z_min is not None:
            keep &= self.z >= z_min
        cov = None if self.cov is None else self.cov[np.ix_(keep, keep)]
        return BAOData(self.name, self.kind, self.z[keep], self.value[keep],
                       self.sigma[keep], cov)


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------
def _load_table(path, layout: str = "columns", **kw) -> np.ndarray:
    """Load a numeric table and return it as (n_rows, n_quantities).

    ``layout='rows'`` is for files written with ``np.savetxt(f, (a, b, c))``,
    i.e. one quantity per *row*.
    """
    arr = np.atleast_2d(np.loadtxt(path, **kw))
    if layout == "rows":
        arr = arr.T
    elif layout != "columns":
        raise ValueError("layout must be 'columns' or 'rows'")
    return arr


def load_covariance(path, n: Optional[int] = None) -> np.ndarray:
    """Load a covariance matrix stored as

    * an N x N text table,
    * a flat list of N*N values (optionally preceded by N, as in the
      official Pantheon+ / DES files), or
    * a ``.npy`` file.
    """
    path = Path(path)
    if path.suffix == ".npy":
        cov = np.load(path)
    else:
        raw = np.loadtxt(path)
        if raw.ndim == 2 and raw.shape[0] == raw.shape[1]:
            cov = raw
        else:
            flat = raw.ravel()
            size = int(round(np.sqrt(flat.size)))
            if size * size != flat.size:          # leading N
                size = int(flat[0])
                flat = flat[1:]
            cov = flat.reshape(size, size)
    if n is not None and cov.shape != (n, n):
        raise ValueError(f"{path.name}: expected a {n}x{n} covariance, got {cov.shape}")
    if not np.allclose(cov, cov.T, rtol=1e-8, atol=1e-12):
        raise ValueError(f"{path.name}: covariance is not symmetric")
    return cov


def _sorted(z, m, cov, extra=None):
    order = np.argsort(z, kind="stable")
    out = (z[order], m[order], cov[np.ix_(order, order)])
    if extra is not None:
        out += (extra[order],)
    return out


def heliocentric_to_hd(m, zhel, zhd):
    """m(zHD) = m(zHEL) - 5 log10[(1+zHEL)/(1+zHD)] (for Pantheon+)."""
    return m - 5.0 * np.log10((1.0 + zhel) / (1.0 + zhd))


# --------------------------------------------------------------------------
# SN loaders
# --------------------------------------------------------------------------
def load_pantheon_prepared(data_file, cov_file, layout="rows",
                           heliocentric_correction=True, name="Pantheon+") -> SNData:
    """Prepared Pantheon+ table with columns zHD, zHEL, m (, sigma)."""
    tab = _load_table(data_file, layout)
    zhd, zhel, m = tab[:, 0], tab[:, 1], tab[:, 2]
    if heliocentric_correction:
        m = heliocentric_to_hd(m, zhel, zhd)
    cov = load_covariance(cov_file, zhd.size)
    z, m, cov = _sorted(zhd, m, cov)
    return SNData(name, z, m, cov, meta={"source": str(data_file),
                                         "heliocentric_correction": heliocentric_correction})


def load_pantheon_official(data_file, cov_file, heliocentric_correction=True,
                           exclude_calibrators=False, name="Pantheon+") -> SNData:
    """Official Pantheon+SH0ES.dat (whitespace table with a header line)."""
    tab = np.genfromtxt(data_file, names=True, dtype=None, encoding="utf-8")
    zhd, zhel = np.asarray(tab["zHD"], float), np.asarray(tab["zHEL"], float)
    m = np.asarray(tab["m_b_corr"], float)
    cov = load_covariance(cov_file, zhd.size)
    keep = np.ones(zhd.size, bool)
    if exclude_calibrators and "IS_CALIBRATOR" in tab.dtype.names:
        keep &= np.asarray(tab["IS_CALIBRATOR"]) == 0
    zhd, zhel, m, cov = zhd[keep], zhel[keep], m[keep], cov[np.ix_(keep, keep)]
    if heliocentric_correction:
        m = heliocentric_to_hd(m, zhel, zhd)
    z, m, cov = _sorted(zhd, m, cov)
    return SNData(name, z, m, cov, meta={"source": str(data_file),
                                         "heliocentric_correction": heliocentric_correction,
                                         "exclude_calibrators": exclude_calibrators})


def load_desy5(hd_file, meta_file, cov_file, hd_columns=None, meta_columns=None,
               hd_delimiter=",", hd_skiprows=0, meta_skiprows=1,
               add_muerr_to_diagonal=True, muerr_cut=2.0, name="DES-Y5") -> SNData:
    """DES-SN5YR.

    * m = ``mB_corr`` from the metadata file (rows must match the HD file),
    * the HD-file ``MUERR`` is added in quadrature to the covariance diagonal,
    * everything is sorted by zHD,
    * SNe with ``MUERR > muerr_cut`` are removed.

    Column indices default to those of the DES-SN5YR release files used in the configs.
    """
    hd_columns = {"zHD": 3, "zHEL": 4, "MUERR": 6, **(hd_columns or {})}
    meta_columns = {"mB_corr": 29, **(meta_columns or {})}

    hd = np.loadtxt(hd_file, delimiter=hd_delimiter, skiprows=hd_skiprows,
                    usecols=(hd_columns["zHD"], hd_columns["MUERR"]))
    zhd, muerr = hd[:, 0], hd[:, 1]
    mb = np.loadtxt(meta_file, delimiter=",", skiprows=meta_skiprows,
                    usecols=(meta_columns["mB_corr"],))
    if mb.size != zhd.size:
        raise ValueError(f"DES-Y5: HD file has {zhd.size} rows, metadata has {mb.size}")
    cov = load_covariance(cov_file, zhd.size)

    z, m, cov, muerr = _sorted(zhd, mb, cov, extra=muerr)
    if add_muerr_to_diagonal:
        cov = cov + np.diag(muerr**2)
    keep = np.ones(z.size, bool) if muerr_cut is None else muerr <= muerr_cut
    return SNData(name, z[keep], m[keep], cov[np.ix_(keep, keep)],
                  meta={"source": str(hd_file), "n_removed_by_cut": int((~keep).sum()),
                        "muerr_cut": muerr_cut})


SN_LOADERS = {
    "pantheon_prepared": load_pantheon_prepared,
    "pantheon_official": load_pantheon_official,
    "desy5": load_desy5,
}


def load_sn(cfg: dict, base_dir: Path = Path(".")) -> SNData:
    cfg = dict(cfg)
    loader = cfg.pop("loader")
    for key in ("data_file", "cov_file", "hd_file", "meta_file"):
        if key in cfg:
            cfg[key] = base_dir / cfg[key]
    if loader == "npz":
        d = np.load(base_dir / cfg["file"])
        return SNData(cfg.get("name", "SN"), d["z"], d["m"], d["cov"])
    if loader not in SN_LOADERS:
        raise ValueError(f"Unknown SN loader {loader!r}; choose from {list(SN_LOADERS)} or 'npz'")
    return SN_LOADERS[loader](**cfg)


# --------------------------------------------------------------------------
# BAO loader
# --------------------------------------------------------------------------
def load_bao(cfg: dict, base_dir: Path = Path(".")) -> BAOData:
    """Load a BAO table with columns ``z value sigma``.

    Config keys: name, kind, file, layout ('columns' | 'rows'), z_min, z_max,
    cov_file (optional full covariance).
    """
    tab = _load_table(base_dir / cfg["file"], cfg.get("layout", "columns"))
    cov = None
    if cfg.get("cov_file"):
        cov = load_covariance(base_dir / cfg["cov_file"], tab.shape[0])
    bao = BAOData(cfg["name"], cfg["kind"], tab[:, 0].copy(), tab[:, 1].copy(),
                  tab[:, 2].copy(), cov)
    return bao.cut(z_max=cfg.get("z_max"), z_min=cfg.get("z_min"))
