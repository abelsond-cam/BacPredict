"""The call constraint on the k-nearest graph: prune drops discordant edges, halt stops the walk at the first."""

from __future__ import annotations

import numpy as np
import pytest

from bacpredict.engine.splits.genome_knn_cpm import knn_indices, mutual_edges
from bacpredict.engine.splits.thin_population_by_cpm import RULES, accept_matrix, thin

# Four genomes on one line of a toy cohort. The distances are chosen so that genome 0's nearest is the one
# genome with the other call, which is the only arrangement where prune and halt can differ:
#
#   nearest first   0 -> 1, 2, 3 | 1 -> 0, 2, 3 | 2 -> 0, 3, 1 | 3 -> 2, 0, 1
#   calls           0: R   1: S   2: R   3: R
D4 = np.array(
    [
        [0.0, 1.0, 2.0, 4.0],
        [1.0, 0.0, 3.0, 5.0],
        [2.0, 3.0, 0.0, 2.5],
        [4.0, 5.0, 2.5, 0.0],
    ]
)
CALLS4 = np.array([1.0, 0.0, 1.0, 1.0])


def _edges(rule: str, k: int = 2) -> set[tuple[int, int]]:
    ind = knn_indices(D4, k)
    return {tuple(e) for e in mutual_edges(ind, accept_matrix(ind, CALLS4, rule)).tolist()}


def test_the_toy_cohort_orders_its_neighbours_as_the_comment_says():
    np.testing.assert_array_equal(knn_indices(D4, 3), [[1, 2, 3], [0, 2, 3], [0, 3, 1], [2, 0, 1]])


def test_unconstrained_keeps_every_mutual_edge():
    assert _edges("none") == {(0, 1), (0, 2), (2, 3)}


def test_prune_drops_only_the_discordant_edge_and_keeps_the_concordant_one_behind_it():
    """Genome 0 refuses 1 but still reaches 2, which sorts behind it."""
    assert _edges("prune") == {(0, 2), (2, 3)}


def test_halt_also_loses_the_concordant_neighbour_behind_the_discordant_one():
    """Genome 0's walk stops at 1, so it never offers 2 an edge and the mutual rule forms none."""
    assert _edges("halt") == {(2, 3)}


def test_accept_matrix_shapes_and_the_no_constraint_case():
    ind = knn_indices(D4, 2)
    assert accept_matrix(ind, CALLS4, "none") is None
    np.testing.assert_array_equal(accept_matrix(ind, CALLS4, "prune"), [[0, 1], [0, 0], [1, 1], [1, 1]])
    np.testing.assert_array_equal(accept_matrix(ind, CALLS4, "halt"), [[0, 0], [0, 0], [1, 1], [1, 1]])


def test_an_unknown_rule_is_an_error():
    with pytest.raises(ValueError, match="rule must be one of"):
        accept_matrix(knn_indices(D4, 2), CALLS4, "cut")


def test_a_constrained_graph_refuses_a_node_without_a_call():
    calls = CALLS4.copy()
    calls[2] = np.nan
    with pytest.raises(ValueError, match="needs a call for every node"):
        accept_matrix(knn_indices(D4, 2), calls, "prune")
    assert accept_matrix(knn_indices(D4, 2), calls, "none") is None


@pytest.mark.parametrize("rule", ["prune", "halt"])
@pytest.mark.parametrize("gamma", [0.3, 0.8])
def test_every_constrained_cluster_holds_one_call(rule: str, gamma: float):
    """The point of the constraint: no cluster straddles a phenotype boundary, so within concordance is 1."""
    samples = [f"g{i}" for i in range(4)]
    table, labels = thin(samples, D4, CALLS4, [rule], [2], [gamma])
    lab = labels[(rule, 2, gamma)]
    for c in np.unique(lab):
        assert len(set(CALLS4[lab == c])) == 1
    row = table[table["cluster_size"] == "all"].iloc[0]
    assert np.isnan(row["within_concordance"]) or row["within_concordance"] == 1.0


def test_the_table_books_the_edges_the_rule_dropped():
    samples = [f"g{i}" for i in range(4)]
    table, _ = thin(samples, D4, CALLS4, list(RULES), [2], [0.3])
    rows = table[table["cluster_size"] == "all"].set_index("rule")
    assert list(rows["n_edges"]) == [3, 2, 1]
    assert list(rows["n_edges_dropped"]) == [0, 1, 2]
    # the unconstrained edge count is the same k's, not the rule's own
    assert (rows["n_edges"] + rows["n_edges_dropped"] == 3).all()


def test_reduction_counts_one_genome_kept_per_cluster():
    samples = [f"g{i}" for i in range(4)]
    table, labels = thin(samples, D4, CALLS4, ["halt"], [2], [0.3])
    row = table[table["cluster_size"] == "all"].iloc[0]
    n_clusters = len(np.unique(labels[("halt", 2, 0.3)]))
    assert row["n_clusters"] == n_clusters
    assert row["reduction"] == pytest.approx(1 - n_clusters / 4)
