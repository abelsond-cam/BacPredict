"""The three lookup baselines: the tie-vote score, the lineage-rate score, and the within-lineage null."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist
from sklearn.metrics import roc_auc_score

from bacpredict.engine.splits import lookup_baselines as lb


def test_resistant_share_counts_every_tie():
    D = np.array([[0.1, 0.1, 0.5], [0.3, 0.2, 0.2], [0.9, 0.0, 0.4]])
    tied, n_tied = lb.nearest_tie_sets(D)
    np.testing.assert_array_equal(n_tied, [2, 2, 1])
    np.testing.assert_allclose(lb.resistant_share(tied, n_tied, np.array([1, 0, 0])), [0.5, 0.0, 0.0])


def test_tie_tolerance_is_not_exact_equality():
    """Identical genomes give ~1e-16, not 0; a tie rule of `== min` would split them."""
    D = np.array([[0.2, 0.2 + 1e-12, 0.9]])
    _, n_tied = lb.nearest_tie_sets(D)
    assert n_tied[0] == 2


def test_st_rate_scores_unseen_and_untyped_fall_to_the_base_rate():
    st_ref = np.array(["s:1", "s:1", "s:2", "s:-"], dtype=object)
    y_ref = np.array([1, 1, 0, 1])
    st_q = np.array(["s:1", "s:2", "s:99", "s:-"], dtype=object)
    score, n_unseen, n_untyped = lb.st_rate_scores(st_q, st_ref, y_ref)
    base = y_ref.mean()
    np.testing.assert_allclose(score, [1.0, 0.0, base, base])
    assert (n_unseen, n_untyped) == (1, 1)
    # the untyped reference genome is never pooled into a lineage's rate
    assert score[0] == 1.0


def test_shuffle_within_st_preserves_every_lineage_count_and_leaves_untyped_alone():
    rng = np.random.default_rng(0)
    st = np.array(["a"] * 6 + ["b"] * 6 + ["x:-"] * 4, dtype=object)
    y = np.array([1, 1, 1, 0, 0, 0] + [1, 0, 0, 0, 0, 0] + [1, 1, 0, 0])
    for _ in range(20):
        p = lb.shuffle_within_st(y, st, rng)
        for v in ("a", "b"):
            assert p[st == v].sum() == y[st == v].sum()
        np.testing.assert_array_equal(p[st == "x:-"], y[st == "x:-"])
    assert not np.array_equal(lb.shuffle_within_st(y, st, rng), y)  # it does permute something


class _Stub:
    """A distance source with distances we choose, so the baseline's own arithmetic is what is tested."""

    def __init__(self, samples, D):
        self.samples = list(samples)
        self._pos = {s: i for i, s in enumerate(self.samples)}
        self._D = np.asarray(D, dtype=float)

    def distance(self, measure, rows, cols):  # one measure is enough for a stub
        r = [self._pos[s] for s in rows]
        c = [self._pos[s] for s in cols]
        return self._D[np.ix_(r, c)]


@pytest.fixture
def table(tmp_path):
    rows = [
        ("t1", "paeruginosa", "p:1", 1, "train"),
        ("t2", "paeruginosa", "p:1", 1, "train"),
        ("t3", "paeruginosa", "p:2", 0, "train"),
        ("t4", "paeruginosa", "p:2", 0, "train"),
        ("h1", "paeruginosa", "p:1", 1, "holdout"),
        ("h2", "paeruginosa", "p:2", 0, "holdout"),
        ("h3", "paeruginosa", "p:3", 1, "holdout"),
        ("x1", "acinetobacter", "ab:9", 0, "train"),
    ]
    p = tmp_path / "ciprofloxacin_split.csv"
    pd.DataFrame(rows, columns=["Sample", "species", "st_key", "ast_label", "split"]).to_csv(p, index=False)
    return p


def _sources(order):
    # h1 nearest t1 (its own ST, R); h2 nearest t3 (its own ST, S); h3 nearest t2 (another ST, R)
    D = np.full((len(order), len(order)), 9.0)
    np.fill_diagonal(D, 0.0)
    for a, b, d in [("h1", "t1", 0.1), ("h2", "t3", 0.1), ("h3", "t2", 0.1)]:
        i, j = order.index(a), order.index(b)
        D[i, j] = D[j, i] = d
    return {"sketchlib": _Stub(order, D)}


def test_nn_and_st_baselines_on_a_cohort_we_can_check_by_hand(table):
    order = ["t1", "t2", "t3", "t4", "h1", "h2", "h3"]
    s, draws = lb.lookup_baselines(table, species="paeruginosa", sources=_sources(order), n_shuffles=0)
    nn = s[s.baseline == "nn"].iloc[0]
    assert nn.n_samples == 3 and nn.n_train == 4
    assert nn.auroc == pytest.approx(1.0)        # scores 1, 0, 1 against labels 1, 0, 1
    assert nn.share_nearest_own_st == pytest.approx(2 / 3)
    st = s[s.baseline == "st"].iloc[0]
    assert st.n_holdout_unseen_st == 1 and st.n_holdout_untyped == 0
    assert st.n_train_st == 2                    # the Acinetobacter lineage is not read at all
    assert draws.empty


def test_same_and_cross_lineage_arms_partition_the_typed_holdout(table):
    order = ["t1", "t2", "t3", "t4", "h1", "h2", "h3"]
    s, _ = lb.lookup_baselines(table, species="paeruginosa", sources=_sources(order), n_shuffles=0)
    same = s[s.baseline == "nn_same_st"].iloc[0]
    diff = s[s.baseline == "nn_diff_st"].iloc[0]
    assert same.n_samples + diff.n_samples == s[s.baseline == "nn"].iloc[0].n_samples


def test_species_filter_is_the_readers_not_ours(table):
    """Asking for PsA must never let an Acinetobacter genome into train."""
    order = ["t1", "t2", "t3", "t4", "h1", "h2", "h3", "x1"]
    s, _ = lb.lookup_baselines(table, species="paeruginosa", sources=_sources(order), n_shuffles=0)
    assert s[s.baseline == "nn"].iloc[0].n_train == 4


def test_the_null_is_reported_with_an_interval_and_every_draw_passes_the_gate(table):
    order = ["t1", "t2", "t3", "t4", "h1", "h2", "h3"]
    s, draws = lb.lookup_baselines(table, species="paeruginosa", sources=_sources(order),
                                   n_shuffles=50, seed=0)
    assert len(draws) == 50                      # assert_preserves_strata ran on each and did not raise
    for base in ("nn_shuffled", "st_shuffled"):
        row = s[s.baseline == base].iloc[0]
        assert row.auroc_lo <= row.auroc <= row.auroc_hi


def test_the_gate_passes_a_within_lineage_permutation():
    st = np.array(["a", "a", "a", "b", "b", "x:-"], dtype=object)
    y = np.array([1, 1, 0, 1, 0, 1])
    rng = np.random.default_rng(3)
    for _ in range(20):
        lb.assert_preserves_strata(y, lb.shuffle_within_st(y, st, rng), st)   # does not raise


def test_the_gate_catches_a_permutation_that_crossed_a_lineage():
    st = np.array(["a", "a", "b", "b"], dtype=object)
    y = np.array([1, 1, 0, 0])
    with pytest.raises(AssertionError, match="changed the R count of 2 lineage"):
        lb.assert_preserves_strata(y, np.array([1, 0, 1, 0]), st)


def test_the_gate_catches_a_permutation_that_moved_an_untyped_label():
    st = np.array(["a", "a", "x:-", "x:-"], dtype=object)
    y = np.array([1, 0, 1, 0])
    with pytest.raises(AssertionError, match="untyped is not a lineage"):
        lb.assert_preserves_strata(y, np.array([1, 0, 0, 1]), st)


def test_auroc_matches_a_direct_roc_auc_score_on_the_same_vectors(table):
    order = ["t1", "t2", "t3", "t4", "h1", "h2", "h3"]
    sources = _sources(order)
    s, _ = lb.lookup_baselines(table, species="paeruginosa", sources=sources, n_shuffles=0)
    hold, train = ["h1", "h2", "h3"], ["t1", "t2", "t3", "t4"]
    tied, n_tied = lb.nearest_tie_sets(sources["sketchlib"].distance("core_accessory", hold, train))
    score = lb.resistant_share(tied, n_tied, np.array([1, 1, 0, 0]))
    assert s[s.baseline == "nn"].iloc[0].auroc == pytest.approx(roc_auc_score([1, 0, 1], score))


def test_a_real_sketch_npz_round_trips_through_load_sources(tmp_path, table):
    from bacpredict.engine.splits.nearest_neighbour_call_concordance import load_sources

    names = ["t1", "t2", "t3", "t4", "h1", "h2", "h3"]
    rng = np.random.default_rng(1)
    npz = tmp_path / "sketch.npz"
    np.savez(npz, samples=np.array(names),
             core=pdist(rng.random((len(names), 2))).astype(np.float32),
             accessory=pdist(rng.random((len(names), 3))).astype(np.float32))
    s, _ = lb.lookup_baselines(table, species="paeruginosa", sources=load_sources(npz, None),
                               arm="a", n_shuffles=5)
    assert s[s.baseline == "nn"].iloc[0].n_samples == 3
    assert 0.0 <= s[s.baseline == "nn"].iloc[0].auroc <= 1.0


def test_a_genome_with_no_sketch_is_dropped_and_counted(tmp_path, table):
    from bacpredict.engine.splits.nearest_neighbour_call_concordance import load_sources

    names = ["t1", "t2", "t3", "h1", "h2", "h3"]        # t4 has no sketch
    rng = np.random.default_rng(2)
    npz = tmp_path / "sketch.npz"
    np.savez(npz, samples=np.array(names),
             core=pdist(rng.random((len(names), 2))).astype(np.float32),
             accessory=pdist(rng.random((len(names), 3))).astype(np.float32))
    s, _ = lb.lookup_baselines(table, species="paeruginosa", sources=load_sources(npz, None), n_shuffles=0)
    nn = s[s.baseline == "nn"].iloc[0]
    assert nn.n_train == 3 and nn.n_train_dropped == 1


def test_a_holdout_subset_restricts_every_baseline_and_leaves_train_alone(table):
    """Scoring the thinned test set must narrow the holdout and nothing else."""
    order = ["t1", "t2", "t3", "t4", "h1", "h2", "h3"]
    full, _ = lb.lookup_baselines(table, species="paeruginosa", sources=_sources(order), n_shuffles=0)
    sub, _ = lb.lookup_baselines(table, species="paeruginosa", sources=_sources(order), n_shuffles=0,
                                 holdout_subset=["h1", "h3"], holdout_subset_from="somewhere.csv")
    for name in ("nn", "st"):
        assert full[full.baseline == name].iloc[0].n_samples == 3
        row = sub[sub.baseline == name].iloc[0]
        assert row.n_samples == 2                      # h2 is gone
        assert row.n_train == 4                        # the training set is untouched
        assert row.n_holdout_before_subset == 3        # and says what it was
        assert row.holdout_subset_from == "somewhere.csv"
    # the same/cross-ST arms still partition what is left
    assert (sub[sub.baseline == "nn_same_st"].iloc[0].n_samples
            + sub[sub.baseline == "nn_diff_st"].iloc[0].n_samples) == 2


def test_a_holdout_subset_that_selects_nothing_is_refused(table):
    """An empty subset must not read as a holdout that happens to be small."""
    order = ["t1", "t2", "t3", "t4", "h1", "h2", "h3"]
    with pytest.raises(ValueError, match="selects none"):
        lb.lookup_baselines(table, species="paeruginosa", sources=_sources(order), n_shuffles=0,
                            holdout_subset=["t1"])


def test_the_null_under_a_holdout_subset_pools_train_with_that_subset_only(table):
    """The permutation must not move labels through genomes no baseline scores."""
    order = ["t1", "t2", "t3", "t4", "h1", "h2", "h3"]
    s, draws = lb.lookup_baselines(table, species="paeruginosa", sources=_sources(order), n_shuffles=5,
                                   holdout_subset=["h1", "h3"])
    assert len(draws) == 5
    assert s[s.baseline == "nn_shuffled"].iloc[0].n_samples == 2
