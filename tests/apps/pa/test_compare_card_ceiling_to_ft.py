"""Ceiling vs fine-tune, genome for genome: paired on shared genomes, and mismatches reported, not absorbed."""

from __future__ import annotations

import numpy as np
import pandas as pd

from bacpredict.apps.pa.compare_card_ceiling_to_ft import compare


def _write(tmp_path, ft_ids, ceil_ids, seed=0):
    rng = np.random.default_rng(seed)
    y = {s: int(rng.integers(0, 2)) for s in set(ft_ids) | set(ceil_ids)}
    (tmp_path / "models" / "meropenem").mkdir(parents=True)
    np.savez(tmp_path / "models" / "meropenem" / "eval_scores.npz", sample_ids=np.array(ft_ids),
             y_true=np.array([y[s] for s in ft_ids]), y_prob=np.array([y[s] * 0.6 + rng.random() * 0.4 for s in ft_ids]))
    (tmp_path / "ceil" / "meropenem").mkdir(parents=True)
    pd.DataFrame({"row": "__ALL_CARD__", "split": "holdout", "Sample": ceil_ids, "y_true": [y[s] for s in ceil_ids],
                  "y_prob": rng.random(len(ceil_ids))}).to_csv(
        tmp_path / "ceil" / "meropenem" / "card_ceiling_scores_meropenem_allele.csv", index=False)


def test_identical_sets_give_a_paired_delta(tmp_path):
    ids = [f"S{i}" for i in range(200)]
    _write(tmp_path, ids, ids)
    df = compare(tmp_path / "ceil", tmp_path / "models", ["allele"], n_boot=200)
    r = df.iloc[0]
    assert r["sets_identical"] and r["labels_agree"] and r["n_shared"] == 200
    assert r["ft_auroc"] > r["ceiling_auroc"] and r["delta_lo"] > 0 and r["n_boot_valid"] == 200


def test_mismatched_sets_are_flagged_and_scored_on_the_intersection(tmp_path):
    ids = [f"S{i}" for i in range(200)]
    _write(tmp_path, ids, ids[:150] + ["X1", "X2"])
    r = compare(tmp_path / "ceil", tmp_path / "models", ["allele"], n_boot=50).iloc[0]
    assert not r["sets_identical"] and r["n_shared"] == 150 and r["n_ft"] == 200 and r["n_ceiling"] == 152
