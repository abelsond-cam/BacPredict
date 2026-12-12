"""Balancing a split table's other species to the reference's resistance rate."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from bacpredict.engine.splits.balance_species_to_reference_rate import balance_split_table, kept_counts, main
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
