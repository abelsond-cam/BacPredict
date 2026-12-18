"""The slot-coupling measurement: the two terms stay apart, and a flat column says nothing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa.slot_logit_coupling import (
    adjacent_column_pairs,
    lineage_variance_share,
    measure_slot,
    pair_correlations,
)


def _loci(node_ids, pa_nums):
    return pd.DataFrame({"node_id": node_ids, "pa": [f"PA{n:04d}" for n in pa_nums],
                         "pa_num": [float(n) for n in pa_nums]})


def test_lineage_share_is_one_when_a_column_is_the_lineage():
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    x = np.array([[0.0, 1.0], [0.0, -1.0], [5.0, 1.0], [5.0, -1.0], [9.0, 1.0], [9.0, -1.0]])
    r2 = lineage_variance_share(x, groups)
    assert r2[0] == pytest.approx(1.0)      # constant within each unit
    assert r2[1] == pytest.approx(0.0)      # every unit has the same mean


def test_lineage_share_of_a_flat_column_is_nan_not_zero():
    """Nothing was measured, which is not the same as 'nothing to do with lineage'."""
    groups = np.array(["a", "a", "b", "b"])
    r2 = lineage_variance_share(np.zeros((4, 1)), groups)
    assert np.isnan(r2[0])


def test_lineage_share_refuses_a_mismatched_group_vector():
    with pytest.raises(ValueError, match="group labels"):
        lineage_variance_share(np.zeros((4, 2)), np.array(["a", "b"]))


def test_pair_correlations_recover_a_known_sign_free_correlation():
    rng = np.random.default_rng(0)
    a = rng.normal(size=400)
    x = np.column_stack([a, a, -a, rng.normal(size=400)])
    r = pair_correlations(x, np.array([0, 0, 0]), np.array([1, 2, 3]))
    assert r[0] == pytest.approx(1.0)
    assert r[1] == pytest.approx(1.0)       # the sign is dropped: anti-correlated is still coupled
    assert r[2] < 0.2


def test_adjacent_pairs_are_one_locus_apart_and_skip_gaps():
    node_ids = np.array([10, 11, 12, 13])
    loci = _loci(node_ids, [100, 101, 105, 106])
    left, right = adjacent_column_pairs(node_ids, loci)
    assert sorted(zip(left.tolist(), right.tolist(), strict=True)) == [(0, 1), (2, 3)]


def test_unplaced_nodes_are_never_adjacent():
    node_ids = np.array([10, 11, 12])
    loci = pd.DataFrame({"node_id": [10, 12], "pa": ["PA0100", "PA0101"], "pa_num": [100.0, 101.0]})
    left, right = adjacent_column_pairs(node_ids, loci)
    assert left.tolist() == [0] and right.tolist() == [2]


def test_a_global_coupling_raises_the_random_pairs_not_only_the_neighbours():
    """A shared component in every column must show in the random-pair term, which is the point."""
    rng = np.random.default_rng(1)
    shared = rng.normal(size=(300, 1))
    x = shared + 0.2 * rng.normal(size=(300, 40))
    node_ids = np.arange(40)
    result = measure_slot(x, node_ids, np.repeat(["a", "b", "c"], 100),
                          _loci(node_ids, np.arange(100, 140)))
    s = result.summary()
    assert s["random_abs_r_median"] > 0.8
    assert s["local_term"] < 0.1           # neighbours are no more alike than any other pair


def test_a_local_coupling_shows_only_in_the_adjacent_term():
    rng = np.random.default_rng(2)
    n = 400
    cols = []
    for i in range(0, 40, 2):           # each pair shares a driver; pairs are independent
        driver = rng.normal(size=n)
        cols += [driver + 0.1 * rng.normal(size=n), driver + 0.1 * rng.normal(size=n)]
        del i
    x = np.column_stack(cols)
    node_ids = np.arange(40)
    # locus numbers 100, 101, 103, 104, ... so only the within-pair neighbours are one apart
    pa = [100 + 3 * (i // 2) + (i % 2) for i in range(40)]
    result = measure_slot(x, node_ids, np.repeat(["a", "b"], n // 2), _loci(node_ids, pa))
    s = result.summary()
    assert s["adjacent_abs_r_median"] > 0.9
    assert s["random_abs_r_median"] < 0.2
    assert s["local_term"] > 0.7


def test_measure_slot_refuses_a_cohort_with_no_adjacent_pair():
    node_ids = np.arange(3)
    with pytest.raises(ValueError, match="one PAO1 locus apart"):
        measure_slot(np.random.default_rng(0).normal(size=(20, 3)), node_ids,
                     np.repeat(["a", "b"], 10), _loci(node_ids, [100, 200, 300]))


def test_spectrum_separates_one_shared_direction_from_a_low_dimensional_slot():
    """Pairwise |r| cannot tell these apart; the spectrum must."""
    from bacpredict.apps.pa.slot_logit_coupling import logit_spectrum

    rng = np.random.default_rng(3)
    n, p = 400, 60
    shared = rng.normal(size=(n, 1))
    one_direction = shared + 0.5 * rng.normal(size=(n, p))      # one shared PC, rich remainder
    basis = rng.normal(size=(n, 3))
    low_rank = basis @ rng.normal(size=(3, p)) + 0.01 * rng.normal(size=(n, p))

    rich, thin = logit_spectrum(one_direction), logit_spectrum(low_rank)
    assert rich["pc1_share"] > 0.4 and thin["pc1_share"] > 0.4   # both look coupled pairwise
    # what is left once the leading directions are taken is what a lasso has to work with
    assert rich["pcs_to_90"] > 5 * thin["pcs_to_90"]
    assert rich["effective_rank"] > thin["effective_rank"]


def test_spectrum_refuses_an_all_flat_matrix():
    from bacpredict.apps.pa.slot_logit_coupling import logit_spectrum

    with pytest.raises(ValueError, match="no spectrum|flat"):
        logit_spectrum(np.zeros((10, 4)))
