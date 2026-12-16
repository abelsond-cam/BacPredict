"""The collation behind the ST-size scatter: which STs are drawn alone, what is pooled, what is left out."""

import pandas as pd
import pytest

from bacpredict.apps.pa.plot_st_size_vs_resistance import DRUGS, build_points, collate_st_points


def _rows(spec: list[tuple[str, int, int]]) -> pd.DataFrame:
    """``(st_key, n_scoreable, n_R)`` triples as the rows of one cell, drug and split of ``by_st.csv``."""
    return pd.DataFrame(
        [{"st_key": k, "untyped": k.endswith(":-"), "n_scoreable": n, "n_R": r, "n_S": n - r} for k, n, r in spec]
    )


SPEC = [
    ("paeruginosa:235", 40, 30),
    ("paeruginosa:111", 11, 11),  # one above the threshold: drawn alone
    ("paeruginosa:17", 10, 5),  # exactly at the threshold: pooled, not drawn alone
    ("paeruginosa:3", 4, 0),
    ("paeruginosa:9", 1, 1),
    ("paeruginosa:-", 6, 3),  # untyped: not an ST
]


def test_threshold_is_strictly_greater_than():
    pts = collate_st_points(_rows(SPEC), min_samples=10)
    assert list(pts.loc[pts["kind"] == "st", "st_key"]) == ["paeruginosa:235", "paeruginosa:111"]


def test_other_pools_every_remaining_typed_st():
    pts = collate_st_points(_rows(SPEC), min_samples=10).set_index("kind")
    other = pts.loc["other"]
    assert (other["n_scoreable"], other["n_R"], other["n_sts_pooled"]) == (15, 6, 3)
    assert other["pct_R"] == pytest.approx(40.0)


def test_untyped_is_carried_but_never_pooled_into_other():
    pts = collate_st_points(_rows(SPEC), min_samples=10).set_index("kind")
    assert (pts.loc["untyped", "n_scoreable"], pts.loc["untyped", "n_R"]) == (6, 3)
    assert pts.loc["other", "n_scoreable"] == 15  # 10 + 4 + 1, without the 6 untyped


def test_every_genome_is_in_exactly_one_point():
    pts = collate_st_points(_rows(SPEC), min_samples=10)
    assert pts["n_scoreable"].sum() == sum(n for _, n, _ in SPEC)
    assert pts["n_R"].sum() == sum(r for _, _, r in SPEC)


def test_largest_first_and_pct_r():
    pts = collate_st_points(_rows(SPEC), min_samples=10)
    sts = pts[pts["kind"] == "st"]
    assert sts["n_scoreable"].is_monotonic_decreasing
    assert sts.set_index("st_key").loc["paeruginosa:235", "pct_R"] == pytest.approx(75.0)


def test_no_small_sts_gives_an_empty_other_not_an_error():
    pts = collate_st_points(_rows([("paeruginosa:1", 50, 25)]), min_samples=10).set_index("kind")
    assert pts.loc["other", "n_scoreable"] == 0
    assert pts.loc["other", "n_sts_pooled"] == 0
    assert pd.isna(pts.loc["other", "pct_R"])


def test_a_repeated_st_key_is_refused():
    with pytest.raises(ValueError, match="more than one row per st_key"):
        collate_st_points(_rows([("paeruginosa:1", 5, 1), ("paeruginosa:1", 6, 2)]), min_samples=10)


def test_build_points_picks_the_cell_drug_and_train_split_and_refuses_a_missing_one():
    frames = []
    for drug in DRUGS:
        f = _rows(SPEC)
        f["cell"], f["drug"], f["split"] = "i/tier1", drug, "train"
        frames.append(f)
    other_split = _rows([("paeruginosa:1", 99, 1)])
    other_split["cell"], other_split["drug"], other_split["split"] = "i/tier1", "meropenem", "holdout"
    by_st = pd.concat([*frames, other_split], ignore_index=True)

    pts = build_points(by_st, ["i/tier1"], min_samples=10)
    assert set(pts["drug"]) == set(DRUGS)
    assert 99 not in set(pts["n_scoreable"])  # the holdout row did not leak in
    with pytest.raises(ValueError, match="no train rows"):
        build_points(by_st, ["i/tier3"], min_samples=10)
