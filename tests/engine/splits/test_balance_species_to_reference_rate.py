"""Balancing a split table's other species to the reference's resistance rate."""

from __future__ import annotations

import json
from fractions import Fraction

import pandas as pd
import pytest

from bacpredict.engine.splits.balance_species_to_reference_rate import (
    accepted_rate_band,
    balance_split_table,
    kept_counts,
    kept_counts_banded,
    kept_counts_in_band,
    kept_counts_in_odds_band,
    main,
    odds_band,
    rate_band,
)
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits


def test_kept_counts_reproduces_the_recorded_sizes():
    # amikacin holdout, 2026-11-25 build: P. aeruginosa 258 R of 1,200; E. coli 302 R / 3,520 S -> 1,405,
    # Salmonella 66 / 1,415 -> 307 (split_manifest.json of cross_species_cabbage_v2/splits_all10_balanced)
    assert sum(kept_counts(302, 3520, 258, 942)) == 1405
    assert sum(kept_counts(66, 1415, 258, 942)) == 307


def test_kept_counts_thins_whichever_class_is_in_excess():
    assert kept_counts(10, 90, 50, 50) == (10, 10)  # too few resistant: susceptible thinned
    assert kept_counts(90, 10, 50, 50) == (10, 10)  # too many resistant: resistant thinned, not left above
    assert kept_counts(30, 70, 300, 700) == (30, 70)  # already at the rate
    assert kept_counts(0, 500, 40, 60) == (0, 0)  # one class only: the species collapses
    assert kept_counts(500, 0, 40, 60) == (0, 0)


def _table(tmp_path, rows, name="drugx_split.csv", extra_column=None):
    df = pd.DataFrame(rows, columns=["Sample", "species", "st_key", "ast_label", "split"])
    if extra_column:
        df[extra_column] = "1"
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def _rows():
    rows = []
    # reference: train 40 % R (8 of 20), holdout 50 % R (4 of 8), validate 1 of 4
    for split, n_r, n_s in (("train", 8, 12), ("holdout", 4, 4), ("validate", 1, 3)):
        rows += [(f"ref_{split}_r{i}", "ref", "ref:1", "1", split) for i in range(n_r)]
        rows += [(f"ref_{split}_s{i}", "ref", "ref:1", "0", split) for i in range(n_s)]
    rows += [(f"low_r{i}", "low", "low:1", "1", "train") for i in range(10)]  # 10 R / 200 S: susceptible in excess
    rows += [(f"low_s{i}", "low", "low:1", "0", "train") for i in range(200)]
    rows += [(f"high_r{i}", "high", "high:1", "1", "train") for i in range(150)]  # 150 R / 30 S: resistant in excess
    rows += [(f"high_s{i}", "high", "high:1", "0", "train") for i in range(30)]
    rows += [(f"none_s{i}", "none", "none:1", "0", "train") for i in range(25)]  # no resistant genome at all
    rows += [("low_ambiguous", "low", "low:1", "0.5", "train")]  # not scoreable: left where it is
    return rows


def test_other_species_end_at_the_reference_train_rate_and_the_reference_is_untouched(tmp_path):
    src = _table(tmp_path, _rows())
    out, report = balance_split_table(src, "drugx", "ref")
    out_path = tmp_path / "out.csv"
    out.to_csv(out_path, index=False)

    for split in ("train", "validate", "holdout"):
        assert load_split_ids(out_path, split, species="ref") == load_split_ids(src, split, species="ref")
    labels, train, _, _ = load_splits(out_path)
    by_species = pd.Series({s: s.split("_")[0] for s in train})
    counts = {sp: (sum(labels[s] for s in ids.index), len(ids)) for sp, ids in by_species.groupby(by_species)}
    assert counts["low"] == (10, 25)  # 10 R kept whole, round(10 * 12 / 8) = 15 S
    assert counts["high"] == (20, 50)  # 30 S kept whole, round(30 * 8 / 12) = 20 R
    assert "none" not in counts
    assert report["train"]["target_pct_R"] == 40.0
    assert report["train"]["units"]["high"] == {"n_before": 180, "n_R_before": 150, "n_after": 50, "n_R_after": 20,
                                                "thinned": "R"}  # fmt: skip
    assert report["train"]["units"]["none"]["n_after"] == 0
    assert "low_ambiguous" in set(out["Sample"])  # never read by load_splits, so never dropped


def test_the_draw_is_seeded_and_ignores_row_order(tmp_path):
    rows = _rows()
    a, _ = balance_split_table(_table(tmp_path, rows, "a_split.csv"), "drugx", "ref", seed=0)
    b, _ = balance_split_table(_table(tmp_path, rows[::-1], "b_split.csv"), "drugx", "ref", seed=0)
    c, _ = balance_split_table(_table(tmp_path, rows, "c_split.csv"), "drugx", "ref", seed=1)
    d, _ = balance_split_table(_table(tmp_path, rows, "d_split.csv"), "another", "ref", seed=0)
    assert set(a["Sample"]) == set(b["Sample"])
    assert set(a["Sample"]) != set(c["Sample"])
    assert set(a["Sample"]) != set(d["Sample"])  # each drug has its own draw
    assert len(a) == len(c) == len(d)


def test_rows_keep_their_text_and_a_thinned_keep_column_is_carried(tmp_path):
    src = _table(tmp_path, _rows(), extra_column="thinned_keep")
    out, _ = balance_split_table(src, "drugx", "ref")
    raw = pd.read_csv(src, dtype=str, keep_default_na=False)
    merged = out.merge(raw, on="Sample", suffixes=("", "_src"))
    assert len(merged) == len(out)
    for col in ("species", "st_key", "ast_label", "split", "thinned_keep"):
        assert (merged[col] == merged[f"{col}_src"]).all()
    assert out["Sample"].tolist() == [s for s in raw["Sample"] if s in set(out["Sample"])]  # source order


def test_refusals(tmp_path):
    rows = _rows()
    with pytest.raises(ValueError, match="no scoreable row"):
        balance_split_table(_table(tmp_path, rows), "drugx", "absent")
    with pytest.raises(ValueError, match="has none"):
        balance_split_table(_table(tmp_path, [*rows, ("x1", "low", "low:1", "1", "holdout_st")]), "drugx", "ref")
    with pytest.raises(ValueError, match="repeats a Sample"):
        balance_split_table(_table(tmp_path, [*rows, rows[0]]), "drugx", "ref")
    no_species = tmp_path / "plain_split.csv"
    pd.DataFrame({"Sample": ["a"], "ast_label": [1], "split": ["train"]}).to_csv(no_species, index=False)
    with pytest.raises(ValueError, match="no species column"):
        balance_split_table(no_species, "drugx", "ref")


def test_main_writes_tables_and_a_manifest_and_refuses_a_different_rebuild(tmp_path):
    src_dir, out_dir = tmp_path / "src", tmp_path / "out"
    src_dir.mkdir()
    _table(src_dir, _rows())
    argv = ["--split-dir", str(src_dir), "--reference", "ref", "--drugs", "drugx", "--out-dir", str(out_dir)]
    assert main(argv) == 0
    manifest = json.loads((out_dir / "split_manifest.json").read_text())
    assert manifest["reference_unit"] == "ref" and manifest["seed"] == 0
    assert manifest["tables"]["drugx"]["splits"]["train"]["units"]["low"]["n_after"] == 25
    before = (out_dir / "drugx_split.csv").read_text()
    assert main(argv) == 0  # identical rebuild: nothing written
    assert (out_dir / "drugx_split.csv").read_text() == before
    with pytest.raises(SystemExit, match="--overwrite"):
        main([*argv, "--seed", "5"])
    assert main([*argv, "--seed", "5", "--overwrite"]) == 0
    assert (out_dir / "drugx_split.csv").read_text() != before


def test_a_band_of_one_is_the_strict_rule_everywhere():
    # the default path must stay bit-identical: every table already built was written by kept_counts
    for ref_r, ref_s in ((8, 12), (258, 942), (1, 999), (999, 1), (0, 50), (50, 0)):
        for n_r in range(0, 40, 7):
            for n_s in range(0, 40, 7):
                assert kept_counts_in_band(n_r, n_s, ref_r, ref_s, Fraction(1)) == kept_counts(n_r, n_s, ref_r, ref_s)


def test_a_band_keeps_a_species_inside_it_whole_and_thins_one_outside_only_to_the_nearer_edge():
    ref_r, ref_s = 8, 12  # p = 40 %R, so a band of 2 accepts 20 % to 80 %
    assert rate_band(ref_r, ref_s, Fraction(2)) == (Fraction(1, 5), Fraction(4, 5))
    assert kept_counts_in_band(30, 70, ref_r, ref_s, Fraction(2)) == (30, 70)  # 30 %: inside, untouched
    assert kept_counts_in_band(20, 80, ref_r, ref_s, Fraction(2)) == (20, 80)  # 20 %: on the edge, untouched
    assert kept_counts_in_band(10, 200, ref_r, ref_s, Fraction(2)) == (10, 40)  # 4.8 %: S thinned to 20 %, not 40 %
    assert kept_counts_in_band(150, 30, ref_r, ref_s, Fraction(2)) == (120, 30)  # 83 %: R thinned to 80 %
    assert kept_counts_in_band(0, 25, ref_r, ref_s, Fraction(2)) == (0, 0)  # no resistant genome: still collapses
    assert kept_counts_in_band(0, 0, ref_r, ref_s, Fraction(2)) == (0, 0)


def test_the_upper_edge_is_unreachable_once_the_band_takes_it_past_every_rate():
    ref_r, ref_s = 8, 12  # p = 40 %R: a band of 2.5 puts the upper edge at 100 %, so nothing is ever too resistant
    assert rate_band(ref_r, ref_s, Fraction(5, 2)) == (Fraction(4, 25), Fraction(1))
    assert kept_counts_in_band(150, 30, ref_r, ref_s, Fraction(5, 2)) == (150, 30)
    assert kept_counts_in_band(999, 0, ref_r, ref_s, Fraction(5, 2)) == (999, 0)
    assert kept_counts_in_band(1, 99, ref_r, ref_s, Fraction(5, 2)) == (1, round(Fraction(1 * 21, 4)))  # 1 % < 16 %


def test_a_band_below_one_is_refused(tmp_path):
    with pytest.raises(ValueError, match="narrower than the target itself"):
        balance_split_table(_table(tmp_path, _rows()), "drugx", "ref", band=Fraction(1, 2))


def test_an_unknown_band_scale_is_refused(tmp_path):
    with pytest.raises(ValueError, match="band_scale is 'logit'"):
        balance_split_table(_table(tmp_path, _rows()), "drugx", "ref", band=2, band_scale="logit")


def test_a_band_of_one_is_the_strict_rule_on_either_scale():
    for ref_r, ref_s in ((8, 12), (258, 942), (1, 999), (999, 1), (0, 50), (50, 0)):
        for n_r in range(0, 40, 7):
            for n_s in range(0, 40, 7):
                strict = kept_counts(n_r, n_s, ref_r, ref_s)
                assert kept_counts_banded(n_r, n_s, ref_r, ref_s, Fraction(1), "odds") == strict
                assert kept_counts_banded(n_r, n_s, ref_r, ref_s, Fraction(1), "rate") == strict


def test_a_band_of_odds_keeps_a_species_inside_it_whole_and_thins_one_outside_to_the_nearer_edge():
    ref_r, ref_s = 8, 12  # o = 2/3, so a band of 2 accepts odds 1/3 to 4/3, i.e. 25 % to 57.14 %R
    assert odds_band(ref_r, ref_s, Fraction(2)) == (Fraction(1, 3), Fraction(4, 3))
    assert accepted_rate_band(ref_r, ref_s, Fraction(2), "odds") == (Fraction(1, 4), Fraction(4, 7))
    assert kept_counts_in_odds_band(30, 70, ref_r, ref_s, Fraction(2)) == (30, 70)  # odds 3/7: inside, untouched
    assert kept_counts_in_odds_band(10, 200, ref_r, ref_s, Fraction(2)) == (10, 30)  # S thinned to odds 1/3
    assert kept_counts_in_odds_band(150, 30, ref_r, ref_s, Fraction(2)) == (40, 30)  # R thinned to odds 4/3
    # the kept odds always land INSIDE the closed interval: nearest-integer rounding would overshoot here
    low, high = odds_band(ref_r, ref_s, Fraction(2))
    for n_r, n_s in ((7, 300), (301, 7), (1, 17), (17, 1), (558 * 2, 558), (13, 29), (29, 13)):
        k_r, k_s = kept_counts_in_odds_band(n_r, n_s, ref_r, ref_s, Fraction(2))
        if k_r and k_s:
            assert low <= Fraction(k_r, k_s) <= high, (n_r, n_s, k_r, k_s)
        assert k_r <= n_r and k_s <= n_s  # never invents a genome
    assert kept_counts_in_odds_band(0, 25, ref_r, ref_s, Fraction(2)) == (0, 0)  # no resistant genome: collapses
    assert kept_counts_in_odds_band(0, 0, ref_r, ref_s, Fraction(2)) == (0, 0)


def test_a_band_of_odds_never_saturates_where_a_band_of_rates_does():
    # p = 40 %R: a rate band of 2.5 puts the upper edge at 100 %, so an all-resistant species is accepted whole
    ref_r, ref_s, band = 8, 12, Fraction(5, 2)
    assert rate_band(ref_r, ref_s, band)[1] == 1
    assert kept_counts_in_band(999, 0, ref_r, ref_s, band) == (999, 0)
    # the odds band's upper edge is a finite odds however wide the band, so the same species always collapses
    assert odds_band(ref_r, ref_s, band) == (Fraction(4, 15), Fraction(5, 3))
    assert accepted_rate_band(ref_r, ref_s, band, "odds")[1] < 1
    assert kept_counts_in_odds_band(999, 0, ref_r, ref_s, band) == (0, 0)
    assert kept_counts_in_odds_band(150, 30, ref_r, ref_s, band) == (50, 30)  # thinned to odds 5/3, not kept whole


def test_a_band_of_odds_is_symmetric_in_r_and_s_where_a_band_of_rates_is_not():
    # swapping which class is "resistant", in both the reference and the species, mirrors the answer exactly
    band = Fraction(2)
    for ref_r, ref_s in ((8, 12), (258, 942), (1, 999)):
        for n_r in range(0, 300, 37):
            for n_s in range(0, 300, 37):
                a = kept_counts_in_odds_band(n_r, n_s, ref_r, ref_s, band)
                b = kept_counts_in_odds_band(n_s, n_r, ref_s, ref_r, band)
                assert a == b[::-1], (n_r, n_s, ref_r, ref_s, a, b)
    assert kept_counts_in_band(150, 30, 8, 12, band) != kept_counts_in_band(30, 150, 12, 8, band)[::-1]


def test_a_reference_with_no_susceptible_genome_has_unbounded_odds():
    with pytest.raises(ValueError, match="odds are unbounded"):
        odds_band(50, 0, Fraction(2))
    # the banded rule still answers, and agrees with the strict one: no species can reach the band
    assert kept_counts_in_odds_band(30, 70, 50, 0, Fraction(2)) == (30, 0) == kept_counts(30, 70, 50, 0)


def test_main_records_an_odds_band_and_what_it_accepts(tmp_path):
    src_dir, out_dir = tmp_path / "src", tmp_path / "odds"
    src_dir.mkdir()
    _table(src_dir, _rows())
    argv = ["--split-dir", str(src_dir), "--reference", "ref", "--drugs", "drugx", "--out-dir", str(out_dir),
            "--odds-band", "2"]  # fmt: skip
    assert main(argv) == 0
    manifest = json.loads((out_dir / "split_manifest.json").read_text())
    assert manifest["band"] == "2" and manifest["band_scale"] == "odds" and "[o/2, o*2]" in manifest["rule"]
    train = manifest["tables"]["drugx"]["splits"]["train"]
    assert train["target_pct_R"] == 40.0 and train["accepted_pct_R"] == [25.0, 57.143]
    assert train["units"]["low"]["n_after"] == 40 and train["units"]["high"]["n_after"] == 70  # 50/150 on rates
    assert train["units"]["none"]["n_after"] == 0  # an all-susceptible species still collapses


def test_the_two_band_flags_are_mutually_exclusive(tmp_path):
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    _table(src_dir, _rows())
    argv = ["--split-dir", str(src_dir), "--reference", "ref", "--drugs", "drugx",
            "--out-dir", str(tmp_path / "out"), "--odds-band", "2", "--rate-band", "2"]  # fmt: skip
    with pytest.raises(SystemExit):
        main(argv)


def test_main_records_the_band_and_the_accepted_interval(tmp_path):
    src_dir, out_dir = tmp_path / "src", tmp_path / "band"
    src_dir.mkdir()
    _table(src_dir, _rows())
    argv = ["--split-dir", str(src_dir), "--reference", "ref", "--drugs", "drugx", "--out-dir", str(out_dir),
            "--rate-band", "2"]  # fmt: skip
    assert main(argv) == 0
    manifest = json.loads((out_dir / "split_manifest.json").read_text())
    assert manifest["band"] == "2" and manifest["band_scale"] == "rate" and "[p/2, p*2]" in manifest["rule"]
    train = manifest["tables"]["drugx"]["splits"]["train"]
    assert train["target_pct_R"] == 40.0 and train["accepted_pct_R"] == [20.0, 80.0]
    assert train["units"]["low"]["n_after"] == 50 and train["units"]["high"]["n_after"] == 150  # 25 and 50 strict
    assert train["units"]["ref"]["n_after"] == 20 and train["units"]["none"]["n_after"] == 0
    kept = pd.read_csv(out_dir / "drugx_split.csv", dtype=str)
    assert len(kept[kept["species"] == "low"]) == 51  # the 50 kept, plus the unscoreable row left where it is
