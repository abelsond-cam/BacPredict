"""The pairing behind the change figure: which STs are tracked, what is pooled, what the panel says."""

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa.plot_st_resistance_change import (
    build_changes,
    pair_one_drug,
    summarise,
)
from bacpredict.apps.pa.plot_st_size_vs_resistance import DRUGS

BEFORE = ("i/tier1", ["train", "holdout"])
AFTER = ("i/tier3", ["train", "holdout_thinned"])


def _by_st(spec: dict[tuple[str, str], list[tuple[str, int, int]]], drugs=DRUGS) -> pd.DataFrame:
    """``(cell, split) -> (st_key, n_scoreable, n_R)`` rows, repeated for every drug."""
    rows = []
    for (cell, split), triples in spec.items():
        for drug in drugs:
            for key, n, r in triples:
                rows.append({"cell": cell, "drug": drug, "split": split, "st_key": key,
                             "untyped": key.endswith(":-"), "n_scoreable": n, "n_R": r})  # fmt: skip
    return pd.DataFrame(rows)


#: ST 235 shrinks and becomes less resistant, ST 111 shrinks and stays pure, ST 17 is pooled (at the
#: threshold before), ST 3 keeps nothing, and the untyped row is never an ST.
SPEC = {
    ("i/tier1", "train"): [
        ("paeruginosa:235", 30, 27),
        ("paeruginosa:111", 8, 8),
        ("paeruginosa:17", 6, 3),
        ("paeruginosa:3", 4, 0),
        ("paeruginosa:-", 5, 2),
    ],  # fmt: skip
    ("i/tier1", "holdout"): [
        ("paeruginosa:235", 10, 9),
        ("paeruginosa:111", 4, 4),
        ("paeruginosa:17", 4, 1),
        ("paeruginosa:-", 3, 1),
    ],  # fmt: skip
    ("i/tier3", "train"): [
        ("paeruginosa:235", 12, 8),
        ("paeruginosa:111", 5, 5),
        ("paeruginosa:17", 3, 2),
        ("paeruginosa:-", 2, 1),
    ],  # fmt: skip
    ("i/tier3", "holdout_thinned"): [
        ("paeruginosa:235", 8, 4),
        ("paeruginosa:111", 2, 2),
        ("paeruginosa:-", 1, 0),
    ],  # fmt: skip
}


def _paired():
    return pair_one_drug(_by_st(SPEC), DRUGS[0], BEFORE, AFTER, min_samples=10).set_index("st_key")


def test_only_sts_above_the_threshold_before_are_drawn_alone():
    pts = _paired()
    assert list(pts[pts["kind"] == "st"].index) == ["paeruginosa:235", "paeruginosa:111"]


def test_membership_is_fixed_before_so_a_shrunken_st_is_still_drawn():
    """ST 111 holds 12 genomes before and 7 after; it stays its own point rather than joining the pool."""
    pts = _paired()
    assert (pts.loc["paeruginosa:111", "n_before"], pts.loc["paeruginosa:111", "n_after"]) == (12, 7)
    assert pts.loc["paeruginosa:111", "kind"] == "st"


def test_the_pool_holds_the_same_sts_on_both_sides():
    """ST 17 is pooled on size before, and its genomes after are pooled too — not counted as lost."""
    other = _paired().loc["other"]
    assert (other["n_sts_pooled"], other["n_before"], other["n_after"]) == (2, 14, 3)
    assert other["pct_R_before"] == pytest.approx(100 * 4 / 14)


def test_untyped_genomes_are_in_no_point():
    pts = _paired()
    assert "paeruginosa:-" not in pts.index
    assert pts["n_before"].sum() == 30 + 8 + 6 + 4 + 10 + 4 + 4  # every typed genome, no untyped


def test_change_and_mean_are_after_minus_before_and_their_mean():
    r = _paired().loc["paeruginosa:235"]
    assert r["pct_R_before"] == pytest.approx(90.0)  # 36 of 40
    assert r["pct_R_after"] == pytest.approx(60.0)  # 12 of 20
    assert r["change_pp"] == pytest.approx(-30.0)
    assert r["mean_pct_R"] == pytest.approx(75.0)


def test_an_st_that_keeps_nothing_has_no_rate_after_and_is_counted_not_dropped():
    spec = dict(SPEC)
    spec[("i/tier1", "train")] = spec[("i/tier1", "train")] + [("paeruginosa:999", 20, 10)]
    pts = pair_one_drug(_by_st(spec), DRUGS[0], BEFORE, AFTER, min_samples=10).set_index("st_key")
    assert pts.loc["paeruginosa:999", "n_after"] == 0
    assert np.isnan(pts.loc["paeruginosa:999", "change_pp"])
    assert summarise(pts.reset_index())["n_lost"] == 1


def test_build_changes_covers_every_drug_and_keeps_every_typed_genome():
    ch = build_changes(_by_st(SPEC), BEFORE, AFTER, min_samples=10)
    assert set(ch["drug"]) == set(DRUGS)
    for drug in DRUGS:
        sub = ch[ch["drug"] == drug]
        assert sub["n_before"].sum() == 66 and sub["n_after"].sum() == 30


def test_build_changes_refuses_a_split_that_is_not_there():
    with pytest.raises(ValueError, match="holdout_thinned"):
        build_changes(_by_st({k: v for k, v in SPEC.items() if k[1] != "holdout_thinned"}),
                      BEFORE, AFTER, min_samples=10)  # fmt: skip


def test_summarise_reads_the_slope_the_bias_and_the_extremes():
    s = summarise(_paired().reset_index())
    assert s["n_st"] == 2 and s["n_lost"] == 0
    # ST 235: 90 -> 60 (-30); ST 111: 100 -> 100 (0).
    assert s["bias"] == pytest.approx(-15.0)
    assert s["slope"] == pytest.approx((100 - 60) / (100 - 90))  # two points, so the fit runs through both
    # Both STs are at least 90:10 before; only ST 111 still is after.
    assert s["extreme_before"][:2] == (2, 52) and s["extreme_after"][:2] == (1, 7)
    assert s["extreme_before"][2] == pytest.approx(100.0)


def test_summarise_tilt_is_the_fit_of_the_change_on_the_mean_rate():
    pts = _paired().reset_index()
    st = pts[pts["kind"] == "st"]
    assert summarise(pts)["tilt"][0] == pytest.approx(np.polyfit(st["mean_pct_R"], st["change_pp"], 1)[0])
