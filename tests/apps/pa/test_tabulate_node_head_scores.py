"""Unit tests for the two-stratum rank table."""

from __future__ import annotations

import pandas as pd
import pytest

from bacpredict.apps.pa.tabulate_node_head_scores import (
    node_ranks,
    parse_pair,
    rank_within,
    strata,
    stratum_summary,
)

OOF, EV = "lr_auroc_ciprofloxacin", "eval_auroc_ciprofloxacin"

# Two core nodes and three accessory ones. The accessory nodes score higher, which is exactly the
# situation the two strata exist to keep apart.
HEADS = pd.DataFrame({
    "node_id": [1762, 2204, 9001, 9002, 9003],
    "prevalence": [0.998, 0.995, 0.20, 0.15, 0.12],
    OOF: [0.84, 0.77, 0.88, 0.86, 0.85],
    EV: [0.84, 0.77, 0.90, 0.87, 0.85],
    "n_train": [4513, 4507, 900, 680, 540],
    "n_eval": [1392, 1388, 260, 190, 150],
})


def test_the_two_strata_are_different_populations() -> None:
    """Core is a subset of all fitted; conflating them is what makes a rank unquotable."""
    blocks = strata(HEADS, 0.99)
    assert len(blocks["core"]) == 2
    assert len(blocks["all_fitted"]) == 5
    assert set(blocks["core"]["node_id"]) <= set(blocks["all_fitted"]["node_id"])


def test_a_node_ranks_differently_in_the_two_strata() -> None:
    """First among core genes and fourth overall is the same measurement read two ways.

    Quoting only the first would oversell the screen; this test pins that both are produced.
    """
    table = node_ranks(HEADS, [1762], OOF, EV, 0.99).set_index("node_id")
    assert table.loc[1762, "rank_oof_core"] == 1
    assert table.loc[1762, "rank_holdout_core"] == 1
    assert table.loc[1762, "rank_oof_all_fitted"] == 4, "three accessory nodes score higher"
    assert table.loc[1762, "rank_holdout_all_fitted"] == 4
    assert table.loc[1762, "n_core"] == 2
    assert table.loc[1762, "n_all_fitted"] == 5


def test_rank_is_one_based_and_ties_share_the_best_rank() -> None:
    """A fractional average rank would read as a precision the measurement does not have."""
    tied = pd.DataFrame({"node_id": [1, 2, 3], "prevalence": [1.0, 1.0, 1.0], OOF: [0.9, 0.9, 0.5]})
    assert rank_within(tied, OOF, 1) == 1
    assert rank_within(tied, OOF, 2) == 1, "tied with the best, so the same rank"
    assert rank_within(tied, OOF, 3) == 3


def test_a_node_outside_a_stratum_ranks_as_none_not_as_last() -> None:
    """Ranking an absent node last would read as a measured result rather than a missing one."""
    accessory_only = strata(HEADS, 0.99)["core"]
    assert rank_within(accessory_only, OOF, 9001) is None
    table = node_ranks(HEADS, [9001], OOF, EV, 0.99).set_index("node_id")
    assert pd.isna(table.loc[9001, "rank_oof_core"])
    assert table.loc[9001, "rank_oof_all_fitted"] == 1


def test_a_node_absent_from_the_table_is_skipped_not_invented() -> None:
    """A node that was never fitted has no rank at all, and must not appear with blanks."""
    assert node_ranks(HEADS, [4242], OOF, EV, 0.99).empty


def test_the_counts_that_make_a_rank_legible_are_carried_through() -> None:
    """A core head is fitted on thousands of genomes and an accessory head on hundreds.

    Without those two columns beside the rank, the two strata look comparable when they are not.
    """
    table = node_ranks(HEADS, [1762, 9003], OOF, EV, 0.99).set_index("node_id")
    assert table.loc[1762, "n_train"] == 4513
    assert table.loc[9003, "n_train"] == 540


def test_stratum_summary_gives_the_distribution_behind_a_rank() -> None:
    """Rank 4 of 5 means nothing without knowing how tightly packed the scores are."""
    summary = stratum_summary(HEADS, OOF, EV, 0.99).set_index("stratum")
    assert summary.loc["core", "n_nodes"] == 2
    assert summary.loc["all_fitted", "n_nodes"] == 5
    assert summary.loc["all_fitted", "oof_q100"] == pytest.approx(0.88)
    assert summary.loc["core", "oof_q100"] == pytest.approx(0.84)


def test_a_spec_without_a_key_is_refused() -> None:
    """A bare path would otherwise become a store named after the whole path."""
    assert parse_pair("esm=/tmp/h.csv", "heads") == ("esm", "/tmp/h.csv")
    with pytest.raises(Exception, match="takes key=value"):
        parse_pair("/tmp/h.csv", "heads")
