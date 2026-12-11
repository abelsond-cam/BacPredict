"""kNN graph, call-switch walk, CPM, and the within / neighbour concordance, on cases worked by hand."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("leidenalg")

from bacpredict.engine.splits.genome_knn_cpm import (
    call_switch_accept,
    cluster_concordance,
    cpm_labels,
    knn_indices,
    medoids,
    mutual_edges,
    sweep,
)


def _two_groups():
    """Points on a line: 0-3 tight at the left, 4-7 tight at the right."""
    x = np.array([0.0, 0.1, 0.2, 0.3, 10.0, 10.1, 10.2, 10.3])
    return np.abs(x[:, None] - x[None, :])


def test_knn_excludes_self_and_breaks_ties_by_index():
    D = np.array([[0, 1, 1, 2], [1, 0, 3, 3], [1, 3, 0, 3], [2, 3, 3, 0]], dtype=float)
    np.testing.assert_array_equal(knn_indices(D, 2), [[1, 2], [0, 2], [0, 1], [0, 1]])


def test_mutual_edges_keep_only_reciprocal_links():
    ind = np.array([[1], [0], [1]])  # 0<->1 mutual; 2->1 one way
    np.testing.assert_array_equal(mutual_edges(ind), [[0, 1]])


def test_call_switch_stops_at_the_first_different_call():
    ind = np.array([[1, 2, 3], [0, 2, 3], [3, 0, 1], [2, 1, 0]])
    calls = np.array([1, 1, 0, 1])
    np.testing.assert_array_equal(
        call_switch_accept(ind, calls),
        [[True, False, False], [True, False, False], [False, False, False], [False, False, False]],
    )
    # 0 and 1 accept each other; 3 lists 2 first, which differs, so it accepts nothing
    np.testing.assert_array_equal(mutual_edges(ind, call_switch_accept(ind, calls)), [[0, 1]])


def test_cpm_separates_two_cliques():
    D = _two_groups()
    labels = cpm_labels(8, mutual_edges(knn_indices(D, 3)), gamma=0.8)
    assert len(set(labels[:4])) == 1 and len(set(labels[4:])) == 1 and labels[0] != labels[4]


def test_concordance_leaves_the_genome_out_and_reads_the_neighbouring_cluster():
    D = _two_groups()
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    calls = np.array([1, 1, 1, 0, 0, 0, np.nan, 1])
    t = cluster_concordance(labels, calls, D).set_index("cluster_size")
    # cluster 0: three R score 2R:1S of others -> 1 each; the S sees 3R:0S -> 0.  cluster 1 (called 0,0,1):
    # each S sees 1R:1S -> 0.5; the R sees 0R:2S -> 0.  within = (1+1+1+0+0.5+0.5+0)/7
    assert t.loc["all", "within_concordance"] == pytest.approx(4 / 7)
    assert t.loc["all", "n_scored"] == 7
    # neighbour: cluster 0 genomes read cluster 1's called (2S:1R); cluster 1 genomes read cluster 0's (3R:1S)
    # R in 0 -> 0 (x3), S in 0 -> 1; S in 1 -> 0 (x2), R in 1 -> 1
    assert t.loc["all", "neighbour_concordance"] == pytest.approx(2 / 7)
    assert t.loc["3-5", "n_clusters"] == 2


def test_medoid_is_the_most_central_member():
    D = _two_groups()
    keep = medoids(np.array([0, 0, 0, 0, 1, 1, 1, 1]), D)
    assert keep.sum() == 2 and keep[1] and keep[5]  # ties between the two middle points go to the lower index


def test_sweep_reports_reduction_from_one_per_cluster():
    D = _two_groups()
    t = sweep([str(i) for i in range(8)], D, np.array([1, 1, 1, 1, 0, 0, 0, 0.0]), [3], [0.8])
    row = t[t["cluster_size"] == "all"].iloc[0]
    assert row["reduction"] == pytest.approx(1 - 2 / 8)
    assert row["within_concordance"] == 1.0 and row["neighbour_concordance"] == 0.0
