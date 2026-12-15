"""Dropping a split table's rows for genomes that have no embedding."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from bacpredict.engine.splits.filter_split_tables_to_embeddable import (
    PROTEIN_SUFFIX,
    embeddable_samples,
    filter_split_table,
    main,
)
from bacpredict.engine.splits.load_splits import load_split_ids


def _store(tmp_path, samples, suffix=PROTEIN_SUFFIX):
    store = tmp_path / "store"
    store.mkdir(exist_ok=True)
    for s in samples:
        (store / f"{s}{suffix}").write_text("x")
    (store / "not_a_genome.txt").write_text("x")  # anything without the suffix is not a genome
    return store


def _table(tmp_path, rows, name="drugx_split.csv"):
    path = tmp_path / name
    pd.DataFrame(rows, columns=["Sample", "species", "ast_label", "split"]).to_csv(path, index=False)
    return path


def _rows():
    return [
        ("keep_train_r", "ecoli", "1", "train"),
        ("gone_train_r", "ecoli", "1", "train"),
        ("keep_train_s", "kpsc", "0", "train"),
        ("gone_train_s", "kpsc", "0", "train"),
        ("gone_train_x", "kpsc", "0.5", "train"),  # unscoreable and unembeddable: still dropped
        ("keep_validate", "paeruginosa", "1", "validate"),
        ("keep_holdout", "paeruginosa", "0", "holdout"),
        ("keep_holdout_st", "paeruginosa", "1", "holdout_st"),
    ]


def _have(tmp_path):
    return embeddable_samples(_store(tmp_path, [r[0] for r in _rows() if r[0].startswith("keep")]), PROTEIN_SUFFIX)


def test_embeddable_samples_reads_the_suffix_off_the_names(tmp_path):
    store = _store(tmp_path, ["a", "b"])
    assert embeddable_samples(store, PROTEIN_SUFFIX) == {"a", "b"}
    assert embeddable_samples(store, "_esm_embeddings.pt") == set()
    with pytest.raises(ValueError, match="not a directory"):
        embeddable_samples(tmp_path / "nowhere", PROTEIN_SUFFIX)


def test_every_unembeddable_row_goes_and_the_rest_keep_their_text_and_order(tmp_path):
    src = _table(tmp_path, _rows())
    out, report = filter_split_table(src, _have(tmp_path))

    assert out["Sample"].tolist() == [r[0] for r in _rows() if r[0].startswith("keep")]  # source order, kept rows
    raw = pd.read_csv(src, dtype=str, keep_default_na=False)
    merged = out.merge(raw, on="Sample", suffixes=("", "_src"))
    for col in ("species", "ast_label", "split"):
        assert (merged[col] == merged[f"{col}_src"]).all()
    assert report["train"] == {"n_before": 5, "n_after": 2, "dropped": 3, "by_species": {"ecoli": 1, "kpsc": 2}}
    assert report["holdout"]["dropped"] == 0 and report["validate"]["dropped"] == 0

    out_path = tmp_path / "out.csv"
    out.to_csv(out_path, index=False)
    assert set(load_split_ids(out_path, "train")) == {"keep_train_r", "keep_train_s"}
    assert load_split_ids(out_path, "holdout") == load_split_ids(src, "holdout")  # the scored set is unchanged


def test_a_holdout_that_is_not_fully_embeddable_is_refused_until_the_limit_is_raised(tmp_path):
    rows = _rows() + [("gone_holdout", "paeruginosa", "1", "holdout")]
    src = _table(tmp_path, rows)
    have = _have(tmp_path)
    with pytest.raises(ValueError, match="holdout rows have no embedding"):
        filter_split_table(src, have)
    out, report = filter_split_table(src, have, max_holdout_loss=1)
    assert report["holdout"] == {"n_before": 2, "n_after": 1, "dropped": 1, "by_species": {"paeruginosa": 1}}
    assert "gone_holdout" not in set(out["Sample"])


def test_a_table_with_nothing_to_drop_is_returned_whole(tmp_path):
    src = _table(tmp_path, _rows())
    have = {r[0] for r in _rows()}
    out, report = filter_split_table(src, have)
    assert out["Sample"].tolist() == [r[0] for r in _rows()]
    assert all(r["dropped"] == 0 for r in report.values())


def test_a_repeated_sample_is_refused(tmp_path):
    src = _table(tmp_path, _rows() + [("keep_train_r", "ecoli", "1", "validate")])
    with pytest.raises(ValueError, match="repeats a Sample"):
        filter_split_table(src, _have(tmp_path))


def test_main_writes_a_manifest_naming_the_store_and_what_went(tmp_path):
    src_dir, out_dir = tmp_path / "src", tmp_path / "out"
    src_dir.mkdir()
    _table(src_dir, _rows())
    store = _store(tmp_path, [r[0] for r in _rows() if r[0].startswith("keep")])
    argv = ["--split-dir", str(src_dir), "--store", str(store), "--drugs", "drugx", "--out-dir", str(out_dir)]
    assert main(argv) == 0

    manifest = json.loads((out_dir / "split_manifest.json").read_text())
    assert manifest["store"]["n_genomes"] == 5 and manifest["store"]["suffix"] == PROTEIN_SUFFIX
    assert manifest["max_holdout_loss"] == 0
    assert manifest["tables"]["drugx"]["splits"]["train"]["by_species"] == {"ecoli": 1, "kpsc": 2}
    assert manifest["tables"]["drugx"]["n_rows"] == 5
    assert main(argv) == 0  # idempotent: identical tables are not rewritten


def test_main_refuses_to_overwrite_a_different_table(tmp_path):
    src_dir, out_dir = tmp_path / "src", tmp_path / "out"
    src_dir.mkdir()
    _table(src_dir, _rows())
    store = _store(tmp_path, [r[0] for r in _rows() if r[0].startswith("keep")])
    argv = ["--split-dir", str(src_dir), "--store", str(store), "--drugs", "drugx", "--out-dir", str(out_dir)]
    assert main(argv) == 0
    (store / f"gone_train_r{PROTEIN_SUFFIX}").write_text("x")  # the store grew: the table would differ
    with pytest.raises(SystemExit, match="pass --overwrite"):
        main(argv)
    assert main([*argv, "--overwrite"]) == 0
    assert len(pd.read_csv(out_dir / "drugx_split.csv")) == 6  # gone_train_r is embeddable now
