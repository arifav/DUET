# Data

Nothing large is tracked in git. Put the files where the configs expect them
(or edit the paths in `configs/*.yaml`).

## SNe Ia (`data/sn/`, not tracked)

| config | files | notes |
|---|---|---|
| `pantheon_plus.yaml` | `Pan+_data.dat`, `Pan+_cov.dat` | prepared table, one quantity per **row**: zHD, zHEL, m, sigma_m (as written by `np.savetxt(f, (zhd, zhel, m, sig))`) |
| `desy5.yaml` | `DES-SN5YR_HD.dat`, `DES-SN5YR_HD+MetaData.csv`, `DES-SN5YR_cov.dat` | HD file: comma separated, no header, zHD in column 3 and MUERR in column 6; metadata: `mB_corr` in column 29, one header line. Both files must list the SNe in the **same order**. |

Instead of the prepared Pantheon+ table you can use the public release directly
with `loader: pantheon_official` (`Pantheon+SH0ES.dat` +
`Pantheon+SH0ES_STAT+SYS.cov`, read by column name).

Covariance files can be an N x N table, a flat list of N^2 numbers (with or
without a leading N), or a `.npy` file.

## BAO (`data/bao/`, tracked)

Three columns `z value sigma` (or one per row with `layout: rows`):

* `desi_dr1_DA_over_rd.txt` — DESI DR1, D_A/r_d (included).
* `bao_2D_2024.dat` — transverse 2D BAO, theta_BAO in **degrees**, one quantity
  per row (copy your file here).

Supported `kind`s: `theta` (degrees), `DA_over_rd`, `DM_over_rd`.
