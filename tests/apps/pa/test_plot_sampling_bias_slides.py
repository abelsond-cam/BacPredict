"""The ladder reads AUROCs out of artifacts that hold each cell more than once; it must not guess."""

from __future__ import annotations

import pandas as pd
import pytest

from bacpredict.apps.pa.plot_sampling_bias_slides import LADDER, ladder


def _lookups(**overrides: float) -> pd.DataFrame:
    """Two rows per (label, baseline) — as `all_lookup_summary.csv` holds them — agreeing on every metric."""
    rows = []
    for _name, label, baseline, is_model in LADDER:
        if is_model:
            continue
        auroc = overrides.get(baseline, 0.6)
        for before_subset in ("", "758.0"):  # the only column the two runs differ in
            rows.append({
                "label": label.format(d="ciprofloxacin"), "baseline": baseline, "subset": "holdout",
                "auroc": auroc, "auprc": 0.7, "n_samples": 758, "prevalence": 0.617,
                "n_holdout_before_subset": before_subset,
            })  # fmt: skip
    return pd.DataFrame(rows)


def _readout() -> pd.DataFrame:
    return pd.DataFrame([
        {"drug": "ciprofloxacin", "model": "k6", "scored_on": "k6", "auroc": 0.8, "n_samples": 758},
        {"drug": "ciprofloxacin", "model": "unthinned", "scored_on": "k6", "auroc": 0.84, "n_samples": 758},
        {"drug": "ciprofloxacin", "model": "k6", "scored_on": "full", "auroc": 0.82, "n_samples": 1393},
    ])  # fmt: skip


def test_duplicated_rows_that_agree_give_one_value(tmp_path):
    out = ladder(_lookups(), _readout(), "ciprofloxacin", out_png=tmp_path / "l.png")
    assert len(out) == len(LADDER)
    assert out["auroc"].tolist()[:-1] == [0.6] * (len(LADDER) - 1)


def test_the_model_row_is_the_thinned_model_on_the_thinned_test_set(tmp_path):
    out = ladder(_lookups(), _readout(), "ciprofloxacin", out_png=tmp_path / "l.png")
    model = out[out["is_model"]].iloc[0]
    assert (model["auroc"], model["n"]) == (0.8, 758)


def test_duplicated_rows_that_disagree_are_refused(tmp_path):
    lk = _lookups()
    lk.loc[0, "auroc"] = 0.61  # one run of the pair now says something different
    with pytest.raises(ValueError, match="distinct metric rows"):
        ladder(lk, _readout(), "ciprofloxacin", out_png=tmp_path / "l.png")


def test_a_missing_cell_is_refused_rather_than_drawn_empty(tmp_path):
    lk = _lookups()
    with pytest.raises(ValueError, match="distinct metric rows"):
        ladder(lk[lk["baseline"] != "st"], _readout(), "ciprofloxacin", out_png=tmp_path / "l.png")
