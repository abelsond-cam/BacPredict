"""The slot-gain measurement: chosen rows only, distance in genes, and the two terms kept apart."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa.slot_gain_by_locus_distance import (
    compare_slots,
    newly_kept_neighbours,
    pa_numbers,
    read_chosen_weights,
)


def _weights(node_ids, solo, kept, rank, *, c1_chosen=True, c1=0.001):
    return pd.DataFrame({"node_id": node_ids, "c1": c1, "c1_chosen": c1_chosen,
                         "solo_train_out_of_fold_auroc": solo, "kept": kept,
                         "rank_by_abs_weight_x_sd": rank})


def _loci(node_ids, pa_nums):
    return pd.DataFrame({"node_id": node_ids, "pa": [f"PA{n:04d}" for n in pa_nums],
                         "pa_num": [float(n) for n in pa_nums]})


def test_read_chosen_weights_takes_only_the_chosen_c1(tmp_path):
    """A weight table holds a block per C1; the unchosen blocks describe no model."""
    path = tmp_path / "w.csv"
    pd.concat([_weights([1, 2], [0.9, 0.5], [True, False], [1, 2], c1_chosen=False, c1=1e-6),
               _weights([1, 2], [0.7, 0.6], [True, True], [1, 2], c1_chosen=True, c1=1e-3)]
              ).to_csv(path, index=False)
    chosen = read_chosen_weights(path)
    assert len(chosen) == 2
    assert set(chosen["c1"]) == {1e-3}


def test_read_chosen_weights_refuses_a_table_with_no_chosen_c1(tmp_path):
    path = tmp_path / "w.csv"
    _weights([1], [0.7], [True], [1], c1_chosen=False).to_csv(path, index=False)
    with pytest.raises(ValueError, match="marks no C1 as chosen"):
        read_chosen_weights(path)


def test_read_chosen_weights_refuses_a_table_missing_the_solo_column(tmp_path):
    path = tmp_path / "w.csv"
    _weights([1], [0.7], [True], [1]).drop(columns=["solo_train_out_of_fold_auroc"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="solo_train_out_of_fold_auroc"):
        read_chosen_weights(path)


def test_pa_numbers_parses_the_locus_tag_and_keeps_one_row_per_node(tmp_path):
    path = tmp_path / "pao1.csv"
    pd.DataFrame({"node_id": [5, 5, 7], "pa": ["PA3168", "PA3169", "PA0958"]}).to_csv(path, index=False)
    out = pa_numbers(path)
    assert list(out["node_id"]) == [5, 7]
    assert list(out["pa_num"]) == [3168.0, 958.0]


def test_distance_is_measured_to_the_nearest_signal_locus():
    """Signal loci come from the baseline's own top genes, and distance is |PA difference|."""
    nodes = [1, 2, 3, 4]
    baseline = _weights(nodes, [0.85, 0.50, 0.50, 0.50], [True, False, False, False], [1, 900, 901, 902])
    other = _weights(nodes, [0.86, 0.70, 0.60, 0.55], [True, True, False, False], [1, 2, 900, 901])
    loci = _loci(nodes, [3168, 3169, 3172, 4000])
    result = compare_slots(baseline, other, loci, top_signal=20)
    assert list(result.signal_pa_numbers) == [3168.0]
    assert dict(zip(result.nodes["node_id"], result.nodes["distance"], strict=True)) == {1: 0, 2: 1, 3: 4, 4: 832}


def test_a_global_lift_shows_in_every_bin_and_a_local_one_only_near():
    """A flat gain everywhere plus a bump beside the signal locus must separate into the two terms."""
    rng = np.random.default_rng(0)
    far_pa = rng.choice(np.arange(1000, 2000), size=40, replace=False)
    pa = [3168, 3169, 3170, *far_pa]
    nodes = list(range(1, len(pa) + 1))
    baseline_solo = [0.85, *[0.50] * (len(pa) - 1)]
    # +0.10 everywhere; the two flanks of the signal locus get +0.10 more.
    other_solo = [0.85 + 0.10, 0.50 + 0.20, 0.50 + 0.20, *[0.60] * len(far_pa)]
    baseline = _weights(nodes, baseline_solo, [True] + [False] * (len(pa) - 1),
                        [1] + list(range(900, 900 + len(pa) - 1)))
    other = _weights(nodes, other_solo, [True, True, True] + [False] * len(far_pa),
                     [1, 2, 3] + list(range(900, 900 + len(far_pa))))
    result = compare_slots(baseline, other, _loci(nodes, pa))
    bins = result.bins.set_index("bin")
    assert bins.loc["more than 20", "mean_gain"] == pytest.approx(0.10)
    assert bins.loc["1-2 genes away", "mean_gain"] == pytest.approx(0.20)
    assert bins.loc["more than 20", "share_gain_over_0.05"] == pytest.approx(1.0)


def test_newly_kept_neighbours_are_the_other_slots_own_additions():
    """A gene both slots keep is not an addition, however close it sits."""
    nodes = [1, 2, 3, 4]
    baseline = _weights(nodes, [0.85, 0.50, 0.50, 0.50], [True, True, False, False], [1, 2, 900, 901])
    other = _weights(nodes, [0.85, 0.70, 0.70, 0.70], [True, True, True, True], [1, 2, 3, 4])
    loci = _loci(nodes, [3168, 3169, 3170, 9000])
    near = newly_kept_neighbours(compare_slots(baseline, other, loci))
    assert list(near["node_id"]) == [3]  # node 2 is kept by both; node 4 is far away


def test_nodes_without_a_pa_number_are_dropped_not_placed_at_zero():
    """An unplaced node has no chromosome distance; counting it as 0 would invent a signal locus hit."""
    nodes = [1, 2]
    baseline = _weights(nodes, [0.85, 0.50], [True, False], [1, 900])
    other = _weights(nodes, [0.86, 0.90], [True, True], [1, 2])
    loci = pd.DataFrame({"node_id": nodes, "pa": ["PA3168", None], "pa_num": [3168.0, np.nan]})
    result = compare_slots(baseline, other, loci)
    assert list(result.nodes["node_id"]) == [1]


def test_tables_that_share_no_node_are_refused():
    baseline = _weights([1], [0.85], [True], [1])
    other = _weights([2], [0.85], [True], [1])
    with pytest.raises(ValueError, match="share no node"):
        compare_slots(baseline, other, _loci([1, 2], [3168, 3169]))
