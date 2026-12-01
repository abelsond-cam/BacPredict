"""P4's store-effect read-out on synthetic score files."""

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa import compare_store_rescores as csr


def _write(path, ids, y, logit, with_logit=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"sample_ids": np.asarray(ids), "y_true": np.asarray(y), "y_prob": 1 / (1 + np.exp(-np.asarray(logit)))}
    if with_logit:
        arrays["score"] = np.asarray(logit, dtype=float)
    np.savez(path, **arrays)


def test_store_effect_is_the_difference_between_the_two_rescores(tmp_path):
    ids = [f"g{i}" for i in range(6)]
    y = [1, 1, 1, 0, 0, 0]
    old = np.array([3.0, 2.0, -0.2, -1.0, -2.0, 0.1])
    new = old + np.array([0.0, 0.5, 0.4, 0.0, 0.0, -0.3])     # g2 and g5 cross p = 0.5
    _write(tmp_path / "models" / "meropenem" / "eval_scores.npz", ids, y, old, with_logit=False)
    _write(tmp_path / "re" / "without_pseudogenes" / "holdout" / "meropenem_holdout_scores.npz", ids, y, old)
    _write(tmp_path / "re" / "with_pseudogenes" / "holdout" / "meropenem_holdout_scores.npz", ids, y, new)
    pd.DataFrame({"Sample": ids, "n_pseudo": [1, 2, 3, 4, 5, 6],
                  "subseq_ok": [True, True, False, True, True, True]}).to_csv(tmp_path / "psc.csv", index=False)
    rc = csr.main(["--recorded", str(tmp_path / "models"), "--rescore-dir", str(tmp_path / "re"),
                   "--protein-store-comparison", str(tmp_path / "psc.csv"), "--drugs", "meropenem",
                   "--out-dir", str(tmp_path / "out")])
    assert rc == 3          # holdout_st was never scored: reported, not silently dropped
    s = pd.read_csv(tmp_path / "out" / "store_effect.csv").set_index("stratum")
    assert s.loc["all", "n"] == 6 and s.loc["x_differs", "n"] == 1
    assert s.loc["all", "n_cross_p05"] == 2
    assert s.loc["all", "max_abs_dprob_vs_recorded"] == pytest.approx(0.0)
    assert s.loc["all", "abs_dlogit_max"] == pytest.approx(0.5)
