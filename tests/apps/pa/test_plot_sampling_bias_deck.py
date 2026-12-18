"""The deck's figures read AUROCs out of artifacts that hold each cell twice, and must not guess.

The second half pins the schematic: it is a drawing, so nothing checks its numbers — but it claims
in the picture that pruning splits a mixed group and that one genome survives per cluster, and
those two claims are checkable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa.plot_sampling_bias_deck import (
    AFTER_LABEL,
    BEFORE_LABEL,
    DRUGS,
    cartoon_world,
    collate_shortcuts,
    collate_thinning,
    read_lookup,
)


def _lookups(**overrides: float) -> pd.DataFrame:
    """Two rows per cell — as ``all_lookup_summary.csv`` holds them — agreeing on every metric."""
    rows = []
    for drug in DRUGS:
        for label, n_train, n_samples in (
            (BEFORE_LABEL.format(drug=drug), 4522, 1393),
            (AFTER_LABEL.format(drug=drug), 2429, 758),
        ):
            for baseline in ("nn", "st"):
                for _before_subset in ("", "758.0"):  # the only column the two runs differ in
                    rows.append({
                        "label": label, "baseline": baseline,
                        "auroc": overrides.get(baseline, 0.7), "n_samples": n_samples, "n_train": n_train,
                    })  # fmt: skip
    return pd.DataFrame(rows)


def _readout(n_samples: int = 1393) -> pd.DataFrame:
    return pd.DataFrame([
        {"drug": drug, "model": "unthinned", "scored_on": "full", "status": "ok",
         "auroc": 0.87, "n_samples": n_samples}
        for drug in DRUGS
    ])  # fmt: skip


def test_duplicated_rows_that_agree_give_one_value():
    cell = read_lookup(_lookups(), BEFORE_LABEL.format(drug="ciprofloxacin"), "nn")
    assert cell == {"auroc": 0.7, "n_samples": 1393, "n_train": 4522}


def test_duplicated_rows_that_disagree_are_refused():
    lookups = _lookups()
    lookups.loc[0, "auroc"] = 0.9
    with pytest.raises(ValueError, match="2 distinct metric rows"):
        read_lookup(lookups, BEFORE_LABEL.format(drug="ciprofloxacin"), "nn")


def test_a_missing_cell_is_refused_rather_than_drawn_empty():
    with pytest.raises(ValueError, match="0 distinct metric rows"):
        read_lookup(_lookups(), "i_tier1_amikacin", "nn")


def test_the_three_bars_must_be_the_same_genomes():
    """A model scored on a different cohort than the lookups is not a comparison, and is refused."""
    with pytest.raises(ValueError, match="different cohorts"):
        collate_shortcuts(_lookups(), _readout(n_samples=1200))


def test_the_shortcut_table_is_the_untouched_holdout():
    table = collate_shortcuts(_lookups(nn=0.70, st=0.73), _readout())
    assert list(table["drug"]) == list(DRUGS)
    assert table["n"].unique().tolist() == [1393]
    assert table["nn"].tolist() == [0.70] * len(DRUGS)


def test_the_thinning_table_pairs_the_untouched_and_thinned_cells():
    table = collate_thinning(_lookups())
    assert table["train_before"].tolist() == [4522] * len(DRUGS)
    assert table["train_after"].tolist() == [2429] * len(DRUGS)


def test_the_schematic_splits_a_mixed_group_and_keeps_one_per_cluster():
    world = cartoon_world()
    group, cluster, call = world["group"], world["cluster"], world["call"]
    assert len(world["xy"]) == 25
    # Pruning the discordant edges splits exactly the two groups that hold both calls.
    split = {int(g) for g in np.unique(group) if len(np.unique(cluster[group == g])) > 1}
    assert split == {2, 9}
    assert len(np.unique(cluster)) == len(np.unique(group)) + len(split)
    # Every surviving cluster is one call, which is what makes "one per cluster" lose no phenotype.
    for c in np.unique(cluster):
        assert len(np.unique(call[cluster == c])) == 1


def test_the_schematic_is_the_same_world_every_time():
    first, second = cartoon_world(), cartoon_world()
    assert np.allclose(first["xy"], second["xy"])
    assert np.array_equal(first["call"], second["call"])
