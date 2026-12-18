"""Lineage units, resamples that drop whole lineages, and the fold grouping they are drawn for.

The point of all three is that a gene must not be able to look stable because its lineage never left.
These tests hold each piece to that: a unit is never split, a drawn-out lineage is wholly out, and a
cross-fit fold never scores a genome with a head that saw another member of its lineage.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from bacpredict.engine.segment_amr_lr import st_resampling as st
from bacpredict.engine.segment_amr_lr.fit_lr import cross_fit_segment_logits


def _st_map(n_per_st: dict[str, int]) -> tuple[dict[str, str], list[str]]:
    """``Sample -> st_key`` and the sample order, from a count per ST."""
    st_of, ids = {}, []
    for key, n in n_per_st.items():
        for i in range(n):
            s = f"{key.replace(':', '_')}_{i}"
            st_of[s] = key
            ids.append(s)
    return st_of, ids


# ---------------------------------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------------------------------

def test_an_untyped_genome_is_a_unit_of_its_own():
    st_of, ids = _st_map({"paeruginosa:235": 3, "paeruginosa:-": 4})
    unit = st.unit_of_genome(st_of, ids)
    typed = [unit[s] for s in ids if st_of[s] != "paeruginosa:-"]
    untyped = [unit[s] for s in ids if st_of[s] == "paeruginosa:-"]
    assert len(set(typed)) == 1, "the three ST235 genomes are one unit"
    assert len(set(untyped)) == 4, "each untyped genome is its own unit, never one 'untyped' lineage"
    assert not set(typed) & set(untyped)


def test_an_empty_st_key_is_untyped_too():
    unit = st.unit_of_genome({"A": "", "B": "paeruginosa:111"}, ["A", "B"])
    assert unit["A"] != unit["B"] and unit["A"].startswith("untyped:")


def test_a_genome_with_no_st_key_is_refused():
    with pytest.raises(ValueError, match="no st_key"):
        st.unit_of_genome({"A": "paeruginosa:1"}, ["A", "B"])


# ---------------------------------------------------------------------------------------------------
# the draw
# ---------------------------------------------------------------------------------------------------

def test_a_unit_is_never_split_between_fit_and_heldout():
    st_of, ids = _st_map({f"paeruginosa:{k}": 7 for k in range(40)})
    unit = st.unit_of_genome(st_of, ids)
    for r in st.draw_resamples(unit, ids, n_resamples=5, seed=0):
        fit_units = {unit[s] for s in r.fit_ids}
        held_units = {unit[s] for s in r.heldout_ids}
        assert not fit_units & held_units, "a lineage in both halves is the leak this draw exists to stop"
        assert sorted(r.fit_ids + r.heldout_ids) == sorted(ids), "every genome is in exactly one half"


def test_the_draw_is_reproducible_and_each_resample_differs():
    st_of, ids = _st_map({f"paeruginosa:{k}": 5 for k in range(60)})
    unit = st.unit_of_genome(st_of, ids)
    again = st.draw_resamples(unit, ids, n_resamples=4, seed=11)
    assert [r.fit_ids for r in st.draw_resamples(unit, ids, n_resamples=4, seed=11)] == [r.fit_ids for r in again]
    assert len({tuple(r.fit_ids) for r in again}) == 4, "four draws, four different cohorts"


def test_resample_i_is_the_same_drawn_alone_as_drawn_in_a_batch():
    st_of, ids = _st_map({f"paeruginosa:{k}": 4 for k in range(50)})
    unit = st.unit_of_genome(st_of, ids)
    batch = st.draw_resamples(unit, ids, n_resamples=3, seed=5)
    assert st.draw_resample(unit, ids, index=2, seed=7).fit_ids == batch[2].fit_ids


def test_a_draw_that_empties_a_side_is_refused():
    st_of, ids = _st_map({"paeruginosa:1": 3})
    unit = st.unit_of_genome(st_of, ids)
    with pytest.raises(ValueError, match="left one side empty"):
        [st.draw_resample(unit, ids, index=i, seed=i) for i in range(40)]


def test_the_masks_round_trip(tmp_path: Path):
    st_of, ids = _st_map({f"paeruginosa:{k}": 6 for k in range(30)})
    unit = st.unit_of_genome(st_of, ids)
    resamples = st.draw_resamples(unit, ids, n_resamples=3, seed=2)
    manifest = st.write_masks(resamples, ids, unit, tmp_path, "ciprofloxacin")
    assert manifest["n_units"] == 30 and manifest["n_resamples"] == 3
    for r in resamples:
        fit, held = st.read_masks(st.masks_path(tmp_path, "ciprofloxacin"), r.index)
        assert fit == r.fit_ids and held == r.heldout_ids


# ---------------------------------------------------------------------------------------------------
# the fold grouping these draws are made for
# ---------------------------------------------------------------------------------------------------

def _clonal(n_st: int = 30, per_st: int = 12, seed: int = 0):
    """A cohort where the label is the lineage: within an ST every genome has the same label."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_st), per_st)
    y = np.repeat(rng.integers(0, 2, n_st), per_st)
    x = rng.normal(size=(len(y), 3)) + np.repeat(rng.normal(size=(n_st, 3)), per_st, axis=0) * 3
    return x, y, groups


def test_ungrouped_folds_are_untouched_by_the_new_argument():
    x, y, _ = _clonal()
    plain = cross_fit_segment_logits(x, y, x[:5], c=0.1, n_folds=5, seed=1)
    explicit_none = cross_fit_segment_logits(x, y, x[:5], c=0.1, n_folds=5, seed=1, groups=None)
    assert np.allclose(plain["oof_logit"], explicit_none["oof_logit"], rtol=0, atol=0), (
        "every layer-1 number of record was fitted without groups; passing None must change nothing"
    )


def test_grouping_keeps_a_lineage_out_of_its_own_training_fold():
    """A lineage-only signal scores near chance out of fold when its lineage is held out whole."""
    x, y, groups = _clonal()
    ungrouped = cross_fit_segment_logits(x, y, np.empty((0, x.shape[1])), c=1.0, n_folds=5, seed=1)
    grouped = cross_fit_segment_logits(x, y, np.empty((0, x.shape[1])), c=1.0, n_folds=5, seed=1, groups=groups)
    from sklearn.metrics import roc_auc_score
    assert roc_auc_score(y, ungrouped["oof_logit"]) > roc_auc_score(y, grouped["oof_logit"]) + 0.05, (
        "random folds let a clonal signal be scored by heads that saw its own lineage"
    )


def test_every_fit_genome_still_gets_an_out_of_fold_logit_when_grouped():
    x, y, groups = _clonal()
    out = cross_fit_segment_logits(x, y, x[:4], c=0.5, n_folds=5, seed=3, groups=groups)
    assert np.isfinite(out["oof_logit"]).all() and len(out["oof_logit"]) == len(y)
    assert len(out["score_logit"]) == 4


def test_groups_of_the_wrong_length_are_refused():
    x, y, groups = _clonal()
    with pytest.raises(ValueError, match="groups has"):
        cross_fit_segment_logits(x, y, x[:2], c=1.0, n_folds=5, seed=0, groups=groups[:-1])


def test_fewer_groups_than_folds_lowers_the_fold_count_rather_than_failing():
    x, y, _ = _clonal(n_st=3, per_st=20)
    groups = np.repeat(np.arange(3), 20)
    out = cross_fit_segment_logits(x, y, np.empty((0, x.shape[1])), c=1.0, n_folds=5, seed=0, groups=groups)
    assert out is None or out["n_fits"] <= 4, "five folds cannot be cut from three groups"


def test_the_fit_id_lists_are_written_one_per_resample(tmp_path: Path):
    st_of, ids = _st_map({f"paeruginosa:{k}": 5 for k in range(40)})
    unit = st.unit_of_genome(st_of, ids)
    resamples = st.draw_resamples(unit, ids, n_resamples=3, seed=1)
    st.write_fit_id_lists(resamples, tmp_path)
    for r in resamples:
        got = st.fit_ids_path(tmp_path, r.index).read_text().split()
        assert got == r.fit_ids, "layer 1 reads this file; it must be exactly the resample's draw"
