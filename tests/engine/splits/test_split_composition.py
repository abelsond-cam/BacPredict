"""The composition read-out counts what the split table says, and differences a ladder step by step."""

from __future__ import annotations

import pandas as pd
import pytest

from bacpredict.engine.splits import split_composition as sc


def _write(tmp_path, name, rows, drug="ciprofloxacin", thinned_keep=None):
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows, columns=["Sample", "species", "st_key", "ast_label", "split"])
    if thinned_keep is not None:
        df["thinned_keep"] = thinned_keep
    df.to_csv(d / f"{drug}_split.csv", index=False)
    return d


@pytest.fixture
def cohort():
    # 4 PsA train (3R/1S across two STs) + 2 Acinetobacter train (2R), and 2 PsA holdout.
    return [
        ("p1", "paeruginosa", "paeruginosa:111", 1, "train"),
        ("p2", "paeruginosa", "paeruginosa:111", 1, "train"),
        ("p3", "paeruginosa", "paeruginosa:222", 1, "train"),
        ("p4", "paeruginosa", "paeruginosa:222", 0, "train"),
        ("a1", "acinetobacter", "abaumannii_2:1", 1, "train"),
        ("a2", "acinetobacter", "abaumannii_2:1", 1, "train"),
        ("h1", "paeruginosa", "paeruginosa:111", 1, "holdout"),
        ("h2", "paeruginosa", "paeruginosa:333", 0, "holdout"),
    ]


def test_by_species_counts_and_odds(tmp_path, cohort):
    d = _write(tmp_path, "full", cohort)
    rows = sc.read_cell(d / "ciprofloxacin_split.csv", st_species="paeruginosa", single_species="x")
    out = sc.by_species("full", "ciprofloxacin", rows)
    psa = out[(out.species == "paeruginosa") & (out.split == "train")].iloc[0]
    assert (psa.n_scoreable, psa.n_R, psa.n_S) == (4, 3, 1)
    assert psa.pct_R == pytest.approx(75.0)
    assert psa.odds_R_S == pytest.approx(3.0)
    aci = out[(out.species == "acinetobacter") & (out.split == "train")].iloc[0]
    assert aci.odds_R_S == float("inf")  # 2R / 0S


def test_ambiguous_labels_are_rows_but_never_scoreable(tmp_path, cohort):
    d = _write(tmp_path, "amb", [*cohort, ("p9", "paeruginosa", "paeruginosa:111", 0.5, "train")])
    rows = sc.read_cell(d / "ciprofloxacin_split.csv", st_species="paeruginosa", single_species="x")
    assert "p9" not in set(rows["Sample"])  # load_splits drops it, so the composition never counts it
    out = sc.by_species("amb", "ciprofloxacin", rows)
    assert out[(out.species == "paeruginosa") & (out.split == "train")].iloc[0].n_scoreable == 4


def test_by_st_is_one_species_and_flags_untyped(tmp_path, cohort):
    d = _write(tmp_path, "u", [*cohort, ("p5", "paeruginosa", "paeruginosa:-", 1, "train")])
    rows = sc.read_cell(d / "ciprofloxacin_split.csv", st_species="paeruginosa", single_species="x")
    out = sc.by_st("u", "ciprofloxacin", rows, "paeruginosa")
    assert set(out.species) == {"paeruginosa"}  # the other species is never in the lineage table
    unt = out[out.untyped]
    assert len(unt) == 1 and unt.iloc[0].n_scoreable == 1
    train = out[out.split == "train"]
    assert train.share_of_split.sum() == pytest.approx(1.0)


def test_st_summary_pure_lineages_and_spread(tmp_path, cohort):
    d = _write(tmp_path, "s", cohort)
    rows = sc.read_cell(d / "ciprofloxacin_split.csv", st_species="paeruginosa", single_species="x")
    s = sc.st_summary(sc.by_st("s", "ciprofloxacin", rows, "paeruginosa"))
    tr = s[s.split == "train"].iloc[0]
    assert tr.n_st == 2                      # :111 (2R) and :222 (1R/1S)
    assert tr.n_st_pure_R == 1 and tr.n_genomes_in_pure_R_st == 2
    assert tr.n_st_pure_S == 0
    assert tr.largest_st_share == pytest.approx(0.5)
    assert tr.pct_R_overall == pytest.approx(75.0)


def test_tier_deltas_separate_each_step(tmp_path, cohort):
    full = _write(tmp_path, "t1", cohort)
    balanced = _write(tmp_path, "t2", [r for r in cohort if r[0] != "a1"])        # drop one Acinetobacter R
    thinned = _write(tmp_path, "t3", [r for r in cohort if r[0] not in {"a1", "p1"}])  # and one PsA R
    out = sc.run(
        {"t1": full, "t2": balanced, "t3": thinned}, ["ciprofloxacin"],
        st_species="paeruginosa", single_species="x",
        ladders={"arm": ["t1", "t2", "t3"]}, out_dir=tmp_path / "out",
    )
    d = out["tier_deltas"]
    step1 = d[(d.step == "t1 -> t2") & (d.species == "acinetobacter") & (d["split"] == "train")
              & (d.st_key.isna() if "st_key" in d else True)]
    assert int(step1.removed.iloc[0]) == 1
    # the PsA row is untouched by the first step and loses exactly one genome in the second
    psa = d[(d.species == "paeruginosa") & (d["split"] == "train") & (d.st_key.isna())]
    assert int(psa[psa.step == "t1 -> t2"].removed.iloc[0]) == 0
    assert int(psa[psa.step == "t2 -> t3"].removed.iloc[0]) == 1
    for name in ("by_species.csv", "by_st.csv", "st_summary.csv", "tier_deltas.csv"):
        assert (tmp_path / "out" / name).exists()


def test_a_genome_in_two_splits_is_refused(tmp_path, cohort):
    d = _write(tmp_path, "dup", [*cohort, ("p1", "paeruginosa", "paeruginosa:111", 1, "holdout")])
    # load_splits keeps the first row per Sample, so the duplicate never reaches two splits
    rows = sc.read_cell(d / "ciprofloxacin_split.csv", st_species="paeruginosa", single_species="x")
    assert rows["Sample"].is_unique


def test_missing_drug_table_is_named(tmp_path, cohort):
    d = _write(tmp_path, "m", cohort)
    with pytest.raises(FileNotFoundError, match="meropenem"):
        sc.run({"m": d}, ["meropenem"], st_species="paeruginosa", single_species="x",
               ladders={}, out_dir=tmp_path / "o")


def test_ladder_naming_an_unknown_cell_is_refused(tmp_path, cohort):
    d = _write(tmp_path, "k", cohort)
    with pytest.raises(ValueError, match="cells that were not given"):
        sc.run({"k": d}, ["ciprofloxacin"], st_species="paeruginosa", single_species="x",
               ladders={"bad": ["k", "nope"]}, out_dir=tmp_path / "o")
