"""Tests for the paired bootstrap of two arms' AUROC difference.

The refusals matter more than the arithmetic here. Two arms that scored different genomes produce two
perfectly valid AUROCs whose difference means nothing, and that is the failure the whole
gene-subset comparison is exposed to — so it must be an error, not an intersection.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("sklearn")
np = pytest.importorskip("numpy")

import bacpredict.engine.segment_amr_lr.paired_arm_bootstrap as pab  # noqa: E402


def _write(path: Path, prefix: str, readout: str, ids, prob, label) -> Path:
    np.savez_compressed(
        path,
        **{f"{prefix}__{readout}__ids": np.array(ids, dtype=object).astype(str),
           f"{prefix}__{readout}__prob": np.asarray(prob, dtype=float),
           f"{prefix}__{readout}__label": np.asarray(label, dtype=int)},
    )
    return path


def _cohort(n: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    ids = [f"G{i:04d}" for i in range(n)]
    label = (rng.random(n) < 0.5).astype(int)
    strong = label + rng.normal(scale=0.6, size=n)   # separates well
    weak = label + rng.normal(scale=3.0, size=n)     # barely separates
    return ids, label, strong, weak


def test_the_prefix_is_found_not_assumed(tmp_path: Path):
    """An embedding arm writes `fixed__…`, a catalogue arm `onehot__…`; a caller names neither."""
    ids, label, strong, _ = _cohort(40)
    for prefix in ("fixed", "present", "onehot"):
        path = _write(tmp_path / f"{prefix}.npz", prefix, "holdout", ids, strong, label)
        got_ids, got_prob, got_label = pab.load_arm_scores(path, "holdout")
        assert list(got_ids) == ids
        np.testing.assert_allclose(got_prob, strong)
        np.testing.assert_array_equal(got_label, label)


def test_a_missing_readout_says_which_ones_exist(tmp_path: Path):
    ids, label, strong, _ = _cohort(40)
    path = _write(tmp_path / "a.npz", "fixed", "holdout", ids, strong, label)
    with pytest.raises(KeyError, match="holdout_st"):
        pab.load_arm_scores(path, "holdout_st")


def test_a_real_gap_is_recovered_and_its_interval_excludes_zero(tmp_path: Path):
    ids, label, strong, weak = _cohort()
    a = _write(tmp_path / "a.npz", "fixed", "holdout", ids, strong, label)
    b = _write(tmp_path / "b.npz", "onehot", "holdout", ids, weak, label)

    out = pab.paired_auroc_difference(a, b, "holdout", n_boot=400)
    assert out["auroc_a"] > out["auroc_b"]
    assert out["delta"] == pytest.approx(out["auroc_a"] - out["auroc_b"])
    assert out["ci_low"] > 0, "a large separation gap should not straddle zero"
    assert out["p_two_sided"] < 0.05
    assert out["n"] == len(ids)


def test_two_arms_that_are_the_same_model_give_a_zero_difference(tmp_path: Path):
    ids, label, strong, _ = _cohort()
    a = _write(tmp_path / "a.npz", "fixed", "holdout", ids, strong, label)
    b = _write(tmp_path / "b.npz", "fixed", "holdout", ids, strong, label)

    out = pab.paired_auroc_difference(a, b, "holdout", n_boot=200)
    assert out["delta"] == 0.0
    assert out["ci_low"] == 0.0 and out["ci_high"] == 0.0
    assert out["p_two_sided"] == pytest.approx(1.0)  # every resample sits on zero: both tails are 1, capped


def test_arms_that_scored_different_genomes_are_refused_not_intersected(tmp_path: Path):
    """The failure this exists to catch: two valid AUROCs over different genomes are not comparable."""
    ids, label, strong, weak = _cohort(120)
    a = _write(tmp_path / "a.npz", "fixed", "holdout", ids, strong, label)
    b = _write(tmp_path / "b.npz", "onehot", "holdout", ids[:100], weak[:100], label[:100])

    with pytest.raises(ValueError, match="different genomes"):
        pab.paired_auroc_difference(a, b, "holdout", n_boot=50)


def test_the_same_genomes_in_a_different_order_are_refused_and_say_so(tmp_path: Path):
    ids, label, strong, weak = _cohort(120)
    order = list(range(len(ids)))[::-1]
    a = _write(tmp_path / "a.npz", "fixed", "holdout", ids, strong, label)
    b = _write(tmp_path / "b.npz", "onehot", "holdout", [ids[i] for i in order],
               weak[order], label[order])

    with pytest.raises(ValueError, match="same set, different order"):
        pab.paired_auroc_difference(a, b, "holdout", n_boot=50)


def test_disagreeing_labels_are_refused(tmp_path: Path):
    ids, label, strong, weak = _cohort(120)
    flipped = label.copy()
    flipped[0] = 1 - flipped[0]
    a = _write(tmp_path / "a.npz", "fixed", "holdout", ids, strong, label)
    b = _write(tmp_path / "b.npz", "onehot", "holdout", ids, weak, flipped)

    with pytest.raises(ValueError, match="disagree on the labels"):
        pab.paired_auroc_difference(a, b, "holdout", n_boot=50)


def test_the_result_says_how_many_resamples_it_actually_used(tmp_path: Path):
    """Single-class resamples are skipped, so a tiny read-out's interval is conditioned on fewer."""
    ids = [f"G{i}" for i in range(12)]
    label = np.array([1] * 11 + [0])  # one negative: many resamples will drop it
    rng = np.random.default_rng(1)
    a = _write(tmp_path / "a.npz", "fixed", "holdout_st", ids, rng.random(12), label)
    b = _write(tmp_path / "b.npz", "onehot", "holdout_st", ids, rng.random(12), label)

    out = pab.paired_auroc_difference(a, b, "holdout_st", n_boot=300)
    assert out["n"] == 12
    assert out["n_resamples_used"] < 300
