"""The weight split of a concatenated layer-1 head: the block algebra, the fit, and the permutation floor."""

from __future__ import annotations

import numpy as np
import pytest

from bacpredict.apps.pa.concat_head_weight_split import (
    COLUMNS,
    block_bounds,
    block_contributions,
    block_norms,
    fit_head,
    measure_node,
    pc1_shares,
    permute_block_rows,
    variance_shares,
)
from bacpredict.engine.segment_amr_lr.fit_lr import cross_fit_segment_logits


def _two_block_cohort(n=240, width=6, seed=0):
    """A cohort where only the FIRST block carries the label, the second being pure noise."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.repeat([0, 1], n // 2))  # permuted, so every split sees both classes
    x = rng.normal(size=(n, 2 * width)).astype(np.float32)
    x[:, 0] += 2.0 * y  # one informative column, in block 0 only
    split = np.array(["train"] * (n - 80) + ["validate"] * 40 + ["holdout"] * 40)
    carrier = np.ones(n, dtype=bool)
    return x, y, split, carrier


def test_block_bounds_lay_the_stores_end_to_end():
    assert block_bounds((960, 960)) == (slice(0, 960), slice(960, 1920))
    assert block_bounds((3,)) == (slice(0, 3),)


def test_block_bounds_refuses_an_empty_or_zero_width_block():
    with pytest.raises(ValueError, match="positive width"):
        block_bounds(())
    with pytest.raises(ValueError, match="positive width"):
        block_bounds((4, 0))


def test_block_norms_are_the_per_store_l2_norms():
    w = np.array([3.0, 4.0, 0.0, 1.0, 0.0, 0.0])
    assert block_norms(w, (3, 3)) == pytest.approx([5.0, 1.0])


def test_block_norms_refuse_a_weight_vector_of_the_wrong_length():
    with pytest.raises(ValueError, match="weights for blocks"):
        block_norms(np.zeros(5), (3, 3))


def test_block_contributions_sum_to_the_logit_less_its_intercept():
    rng = np.random.default_rng(0)
    z, w = rng.normal(size=(50, 8)), rng.normal(size=8)
    contrib = block_contributions(z, w, (5, 3))
    assert contrib.shape == (50, 2)
    np.testing.assert_allclose(contrib.sum(axis=1), z @ w, rtol=1e-10)


def test_variance_shares_and_the_cross_term_sum_to_one():
    rng = np.random.default_rng(1)
    contrib = rng.normal(size=(300, 2)) @ np.array([[1.0, 0.7], [0.0, 0.5]])
    shares, cov = variance_shares(contrib)
    assert shares.sum() + cov == pytest.approx(1.0, abs=1e-12)


def test_variance_shares_are_nan_when_the_logit_does_not_move():
    shares, cov = variance_shares(np.zeros((20, 2)))
    assert np.isnan(shares).all() and np.isnan(cov)


def test_cancelling_blocks_give_a_negative_cross_term():
    a = np.linspace(-1, 1, 200)
    shares, cov = variance_shares(np.column_stack([a, -0.6 * a]))
    assert cov < 0 and shares.sum() > 1


def test_permute_block_rows_moves_only_that_block_and_only_within_a_group():
    x = np.arange(40, dtype=float).reshape(8, 5)
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    out = permute_block_rows(x, slice(2, 5), groups, np.random.default_rng(3))
    np.testing.assert_array_equal(out[:, :2], x[:, :2])  # block 0 untouched
    for g in (0, 1):
        idx = np.flatnonzero(groups == g)
        assert sorted(out[idx, 2].tolist()) == sorted(x[idx, 2].tolist())  # a group's values are its own


def test_permute_block_rows_leaves_the_minus_one_group_in_place():
    x = np.arange(24, dtype=float).reshape(6, 4)
    groups = np.array([-1, -1, 0, 0, 0, 0])
    out = permute_block_rows(x, slice(0, 4), groups, np.random.default_rng(5))
    np.testing.assert_array_equal(out[:2], x[:2])


def test_permute_block_rows_refuses_a_group_vector_of_the_wrong_length():
    with pytest.raises(ValueError, match="group labels"):
        permute_block_rows(np.zeros((4, 2)), slice(0, 2), np.zeros(3), np.random.default_rng(0))


def test_fit_head_reproduces_layer_ones_full_fit_logits():
    """The gate that ties this module to the arm of record: same head, same scores."""
    x, y, split, _ = _two_block_cohort()
    is_fit = split == "train"
    head = fit_head(x[is_fit], y[is_fit], c=0.01)
    layer1 = cross_fit_segment_logits(x[is_fit], y[is_fit], x[~is_fit], c=0.01, n_folds=5, seed=1)
    np.testing.assert_allclose(head.logit(x[~is_fit]), layer1["score_logit"], rtol=1e-9, atol=1e-9)


def test_pc1_share_is_one_for_a_rank_one_block_and_small_for_noise():
    rng = np.random.default_rng(2)
    a = rng.normal(size=(200, 1))
    z = np.hstack([a * rng.normal(size=(1, 5)), rng.normal(size=(200, 5))])
    shares = pc1_shares(z, (5, 5))
    assert shares[0] == pytest.approx(1.0, abs=1e-6)
    assert shares[1] < 0.5


def test_the_informative_block_takes_the_larger_share():
    x, y, split, carrier = _two_block_cohort()
    rows = measure_node(node_id=7, x=x, y=y, split=split, carrier=carrier, widths=(6, 6),
                        kinds=("esm", "bacformer"), cs=(0.1,), permutation_cs=(), n_permutations=0,
                        seed=1)
    joint = {r["block_kind"]: r for r in rows if r["fit"] == "joint"}
    assert joint["esm"]["penalty_share"] > 0.8
    assert joint["esm"]["var_share"] > joint["bacformer"]["var_share"]
    assert joint["esm"]["half_auroc_holdout"] > 0.8 > joint["bacformer"]["half_auroc_holdout"]


def test_permuting_the_informative_block_hands_its_share_to_the_other():
    """The floor: with block 0's signal destroyed, block 1 must take weight it otherwise does not."""
    x, y, split, carrier = _two_block_cohort()
    rows = measure_node(node_id=7, x=x, y=y, split=split, carrier=carrier, widths=(6, 6),
                        kinds=("esm", "bacformer"), cs=(0.1,), permutation_cs=(0.1,), n_permutations=3,
                        seed=1)
    real = next(r for r in rows if r["fit"] == "joint" and r["block_kind"] == "bacformer")
    floor = [r["penalty_share"] for r in rows
             if r["fit"] == "permuted_esm" and r["block_kind"] == "bacformer"]
    assert len(floor) == 3
    assert np.mean(floor) > real["penalty_share"]


def test_each_store_also_gets_its_own_head_and_a_cosine_against_it():
    x, y, split, carrier = _two_block_cohort()
    rows = measure_node(node_id=7, x=x, y=y, split=split, carrier=carrier, widths=(6, 6),
                        kinds=("esm", "bacformer"), cs=(0.1,), permutation_cs=(), n_permutations=0,
                        seed=1)
    fits = {r["fit"] for r in rows}
    assert {"joint", "esm_only", "bacformer_only"} <= fits
    cos = next(r["cosine_to_solo"] for r in rows if r["fit"] == "joint" and r["block_kind"] == "esm")
    assert 0.0 < cos <= 1.0
    # A store's own head is reported alone, so it carries one block and no cross term.
    solo = [r for r in rows if r["fit"] == "esm_only"]
    assert len(solo) == 1 and solo[0]["cov_share"] == pytest.approx(0.0, abs=1e-12)


def test_measure_node_refuses_a_cohort_with_no_train_genome():
    x, y, split, carrier = _two_block_cohort()
    with pytest.raises(ValueError, match="no train genome"):
        measure_node(node_id=1, x=x, y=y, split=np.full(len(y), "holdout"), carrier=carrier,
                     widths=(6, 6), kinds=("esm", "bacformer"), cs=(0.1,), permutation_cs=(),
                     n_permutations=0, seed=1)


def test_every_scored_split_gets_its_own_auroc_columns_and_is_nan_when_absent():
    """The ST holdout is measured when present, so a store carrying lineage can be caught within a clone."""
    x, y, split, carrier = _two_block_cohort()
    split = split.astype("<U16")  # the fixture's dtype would silently truncate "holdout_st"
    tail = np.flatnonzero(split == "holdout")
    both = np.concatenate([tail[y[tail] == 0][:10], tail[y[tail] == 1][:10]])
    split[both] = "holdout_st"  # carve a two-class clone out of the holdout
    rows = measure_node(node_id=7, x=x, y=y, split=split, carrier=carrier, widths=(6, 6),
                        kinds=("esm", "bacformer"), cs=(0.1,), permutation_cs=(), n_permutations=0,
                        seed=1)
    joint = next(r for r in rows if r["fit"] == "joint" and r["block_kind"] == "esm")
    assert set(COLUMNS) >= {"half_auroc_holdout_st", "head_auroc_holdout_st", "half_auroc_validate"}
    assert not np.isnan(joint["half_auroc_holdout_st"])
    assert not np.isnan(joint["head_auroc_holdout_st"])

    bare = measure_node(node_id=7, x=x, y=y, split=np.where(split == "holdout_st", "holdout", split),
                        carrier=carrier, widths=(6, 6), kinds=("esm", "bacformer"), cs=(0.1,),
                        permutation_cs=(), n_permutations=0, seed=1)
    gone = next(r for r in bare if r["fit"] == "joint" and r["block_kind"] == "esm")
    assert np.isnan(gone["half_auroc_holdout_st"]) and np.isnan(gone["head_auroc_holdout_st"])
