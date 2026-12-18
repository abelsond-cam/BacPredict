"""Counting how often a gene is chosen first, over resamples.

The count is the whole claim, so these tests pin what it means: the denominator is every resample, a gene
that never entered is counted against, and a gene's frequency cannot be read as its rank in any one fit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from bacpredict.engine.segment_amr_lr import collect_gene_stability as collect

DRUG = "ciprofloxacin"


def _order(ranks: dict[int, int], c1: float = 0.001, chosen: bool = True) -> pd.DataFrame:
    """An order-of-entry frame: ``node_id -> entry_rank``."""
    return pd.DataFrame({
        "entry_rank": list(ranks.values()), "node_id": list(ranks), "entry_path_index": list(ranks.values()),
        "entry_c2": [0.01 * r for r in ranks.values()], "c1": c1, "c1_chosen": chosen,
    })


def test_a_gene_in_every_resample_scores_one_and_a_gene_in_none_is_absent():
    orders = {i: _order({7: 1, 8: 2 + i}) for i in range(4)}
    freq = collect.selection_frequency(orders).set_index("node_id")
    assert freq.loc[7, "frequency_top_10"] == 1.0 and freq.loc[7, "n_resamples"] == 4
    assert 99 not in freq.index, "a gene that never entered any path has no row"


def test_a_gene_missing_from_one_resample_is_counted_against_not_dropped():
    orders = {0: _order({7: 1, 8: 2}), 1: _order({7: 1}), 2: _order({7: 1}), 3: _order({7: 1})}
    freq = collect.selection_frequency(orders).set_index("node_id")
    assert freq.loc[8, "n_entered"] == 1 and freq.loc[8, "frequency_entered"] == 0.25
    assert freq.loc[8, "frequency_top_10"] == 0.25, (
        "the denominator is every resample, so a gene cannot look stable by entering rarely but early"
    )


def test_the_cut_offs_are_nested():
    orders = {i: _order({7: 5, 8: 25, 9: 45}) for i in range(2)}
    freq = collect.selection_frequency(orders).set_index("node_id")
    assert freq.loc[7, "frequency_top_10"] == 1.0
    assert freq.loc[8, "frequency_top_10"] == 0.0 and freq.loc[8, "frequency_top_30"] == 1.0
    assert freq.loc[9, "frequency_top_30"] == 0.0 and freq.loc[9, "frequency_top_50"] == 1.0


def test_the_table_is_ordered_by_the_tightest_cut_off_then_by_rank():
    orders = {0: _order({7: 3, 8: 1, 9: 40}), 1: _order({7: 4, 8: 2, 9: 41})}
    assert list(collect.selection_frequency(orders)["node_id"]) == [8, 7, 9]


def test_only_the_chosen_c1_is_counted(tmp_path: Path):
    both = pd.concat([_order({7: 1, 8: 2}, c1=0.001, chosen=True),
                      _order({9: 1, 8: 2}, c1=0.01, chosen=False)], ignore_index=True)
    path = tmp_path / "r0_entry.csv"
    both.to_csv(path, index=False)
    manifest = collect.run(entry_orders={0: path}, readouts=None, out_dir=tmp_path, drug=DRUG)
    freq = pd.read_csv(collect.frequency_path(tmp_path, DRUG)).set_index("node_id")
    assert 9 not in freq.index, "the C1 validate did not choose must not contribute entries"
    assert manifest["n_resamples"] == 1


def test_a_frame_holding_two_c1s_at_once_is_refused():
    both = pd.concat([_order({7: 1}, c1=0.001, chosen=True), _order({7: 1}, c1=0.01, chosen=True)],
                     ignore_index=True)
    with pytest.raises(ValueError, match="holds a gene twice"):
        collect.selection_frequency({0: both})


def test_the_reference_fit_is_reported_beside_the_frequency(tmp_path: Path):
    orders = {i: _order({7: 1, 8: 2}) for i in range(2)}
    weights = pd.DataFrame({"node_id": [7, 8, 9], "kept": [True, False, True],
                            "rank_by_abs_weight_x_sd": [1, 2, 3], "weight": [0.9, 0.0, 0.2],
                            "n_train_carriers": [100, 90, 80], "c1_chosen": True})
    joined = collect.add_reference(collect.selection_frequency(orders), weights).set_index("node_id")
    assert bool(joined.loc[7, "kept_by_the_single_fit"]) and not bool(joined.loc[8, "kept_by_the_single_fit"])
    assert joined.loc[9, "n_entered"] != joined.loc[9, "n_entered"], (
        "a gene the single fit kept but no resample chose is kept in the table, with no count"
    )


def test_run_writes_both_tables_and_the_readouts_carry_their_resample(tmp_path: Path):
    entry, readout = {}, {}
    for i in range(3):
        entry[i] = tmp_path / f"r{i}_entry.csv"
        _order({7: 1, 8: 2 + i}).to_csv(entry[i], index=False)
        readout[i] = tmp_path / f"r{i}_readout.csv"
        pd.DataFrame({"subset": ["holdout", "heldout_lineages"], "auroc": [0.91, 0.88]}).to_csv(
            readout[i], index=False)
    collect.run(entry_orders=entry, readouts=readout, out_dir=tmp_path / "out", drug=DRUG)
    got = pd.read_csv(collect.readouts_path(tmp_path / "out", DRUG))
    assert sorted(got["resample"].unique()) == [0, 1, 2] and len(got) == 6


def test_an_index_is_required_for_every_path():
    with pytest.raises(ValueError, match="<index>=<path>"):
        collect._indexed(["/some/path.csv"])


def test_no_resamples_at_all_is_refused():
    with pytest.raises(ValueError, match="no resample"):
        collect.selection_frequency({})


# --- the summed ranks: the table's order ----------------------------------------------------------


def test_the_summed_rank_adds_the_rank_from_every_resample():
    orders = {0: _order({7: 1, 8: 2}), 1: _order({7: 3, 8: 4})}
    freq = collect.selection_frequency(orders).set_index("node_id")
    assert freq.loc[7, "sum_of_ranks"] == 4 and freq.loc[8, "sum_of_ranks"] == 6


def test_a_resample_a_gene_never_entered_costs_that_resample_s_last_rank_plus_one():
    # resample 1 admits two genes, so a gene it never admitted is ranked 3rd there.
    orders = {0: _order({7: 1, 8: 2}), 1: _order({7: 1, 9: 2})}
    freq = collect.selection_frequency(orders).set_index("node_id")
    assert freq.loc[8, "sum_of_ranks"] == 2 + 3, "entered 2nd once, then missing from a two-gene path"
    assert freq.loc[9, "sum_of_ranks"] == 3 + 2


def test_the_capped_sum_ignores_how_deep_a_deep_rank_is():
    orders = {0: _order({7: 5, 8: 300}), 1: _order({7: 5, 8: 900})}
    freq = collect.selection_frequency(orders, rank_cap=50).set_index("node_id")
    assert freq.loc[7, "sum_of_capped_ranks"] == 10
    assert freq.loc[8, "sum_of_capped_ranks"] == 100, "300 and 900 both count as 50"
    assert freq.loc[8, "sum_of_ranks"] == 1200, "the uncapped sum still separates them"


def test_the_capped_sum_gives_a_missing_resample_the_cap():
    orders = {0: _order({7: 1, 8: 2}), 1: _order({7: 1})}
    freq = collect.selection_frequency(orders, rank_cap=50).set_index("node_id")
    assert freq.loc[8, "sum_of_capped_ranks"] == 2 + 50


def test_a_gene_near_the_top_of_every_resample_outranks_one_that_was_first_once():
    # The complaint the summed rank answers: a gene that is never in the first ten can still sit high
    # on a frequency table, and a gene just outside the cut-off in every resample reads as unstable.
    orders = {0: _order({7: 11, 8: 1, 9: 40}), 1: _order({7: 11, 8: 600, 9: 41}),
              2: _order({7: 12, 8: 700, 9: 42})}
    ordered = list(collect.selection_frequency(orders)["node_id"])
    assert ordered[0] == 7, "11th in every resample beats first once and 600th twice"
    assert ordered == [7, 9, 8]


def test_the_place_column_counts_from_one_and_the_order_is_the_summed_rank():
    orders = {0: _order({7: 3, 8: 1, 9: 40}), 1: _order({7: 4, 8: 2, 9: 41})}
    freq = collect.selection_frequency(orders)
    assert list(freq["node_id"]) == [8, 7, 9]
    assert list(freq["rank_by_sum_of_ranks"]) == [1, 2, 3]
    assert freq["sum_of_ranks"].is_monotonic_increasing


def test_a_gene_the_single_fit_kept_but_no_resample_entered_sorts_last(tmp_path: Path):
    orders = {0: _order({7: 1}), 1: _order({7: 1})}
    weights = pd.DataFrame({"node_id": [7, 99], "kept": [True, True], "c1_chosen": [True, True],
                            "rank_by_abs_weight_x_sd": [1, 2], "weight": [0.9, 0.4],
                            "n_train_carriers": [100, 100]})
    merged = collect.add_reference(collect.selection_frequency(orders), weights)
    assert list(merged["node_id"]) == [7, 99]
    assert pd.isna(merged.loc[1, "sum_of_ranks"]), "no resample ranked it, so it has no summed rank"
    assert list(merged["rank_by_sum_of_ranks"].dropna()) == [1]
