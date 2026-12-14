"""End-to-end run on mock data: eta = 1 and no tension unless one is injected."""
import json

import numpy as np
import pytest

from duet.io import load_covariance
from duet.mock import write_mock
from duet.pipeline import DEFAULTS, Pipeline, _merge


def _cfg(tmp_path, data):
    return _merge(DEFAULTS, {
        "name": "mock", "seed": 3, "n_samples": 3000, "output_dir": str(tmp_path / "out"),
        "sn": {"loader": "pantheon_prepared", "data_file": str(data / "sn_data.txt"),
               "cov_file": str(data / "sn_cov.npy"), "layout": "columns"},
        "bao": [{"name": "2D", "kind": "theta", "file": str(data / "bao_2d_theta.txt")},
                {"name": "3D", "kind": "DA_over_rd", "file": str(data / "bao_3d_DA_rd.txt")}],
        "tension": {"enabled": True, "nsteps": 1500, "progress": False,
                    "prior_split": [0.01, 0.04], "prior_joint": [0.01, 0.04]},
    })


@pytest.mark.parametrize("shift,likelihood", [(0.0, "edgeworth"), (0.15, "gaussian")])
def test_mock_pipeline(tmp_path, shift, likelihood):
    data = tmp_path / "data"
    truth = write_mock(data, n_sn=500, rd_shift_2d=shift, seed=11)
    cfg = _cfg(tmp_path, data)
    cfg["tension"]["likelihood"] = likelihood
    res = Pipeline(cfg).run()

    eta = res["analysis"]["3D"]["eta"]
    assert np.all(np.abs(np.asarray(eta["mean"]) - 1) < 4 * np.asarray(eta["std"]))

    t = res["tension"]
    assert abs(t["split"]["3D"]["mean"] - truth["Q_true_3D"]) < 4 * t["split"]["3D"]["std"]
    if shift == 0:
        assert t["difference_sigma"] < 3
        c = t["edgeworth_correction_at_best_fit"]
        assert 0.5 < c["split"] < 2 and 0.5 < c["joint"] < 2
    else:
        assert t["difference_sigma"] > 3 and t["sigma_wilks_1dof"] > 3

    out = tmp_path / "out" / "mock"
    for f in ("gp.json", "eta_2D.csv", "rd10M5_3D.csv", "figures/rd10M5.png",
              "figures/eta_boxes_2D.png", "figures/gp_reconstruction.png"):
        assert (out / f).exists(), f
    assert json.loads((out / "gp.json").read_text())["trained"] is True

    # the tension stage alone re-reads the saved samples
    other = "gaussian" if likelihood == "edgeworth" else "edgeworth"
    cfg = _cfg(tmp_path, data)
    cfg["tension"]["likelihood"] = other
    Pipeline(cfg).run(["tension"])
    assert (out / f"tension_2D_vs_3D_{other}.json").exists()


def test_covariance_formats(tmp_path):
    c = np.array([[2.0, 0.5], [0.5, 1.0]])
    np.savetxt(tmp_path / "square.txt", c)
    np.savetxt(tmp_path / "flat.txt", c.ravel())
    np.savetxt(tmp_path / "flat_n.txt", np.concatenate([[2], c.ravel()]))
    for f in ("square.txt", "flat.txt", "flat_n.txt"):
        np.testing.assert_allclose(load_covariance(tmp_path / f, 2), c)
