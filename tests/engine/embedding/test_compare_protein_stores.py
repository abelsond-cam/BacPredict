"""compare_protein_stores: the pseudogene store must be the old store plus exactly n_pseudo proteins, in order."""

from __future__ import annotations

import pandas as pd
import pytest

from bacpredict.engine.embedding.compare_protein_stores import first_unmatched, main


def _store(d, sample, contigs):
    d.mkdir(exist_ok=True)
    pd.DataFrame({"protein_sequence": [contigs]}).to_parquet(d / f"{sample}_protein_sequences.parquet")


@pytest.mark.parametrize("old, new, expected", [
    (["A", "B", "C"], ["A", "P", "B", "C", "Q"], None),
    (["A", "B", "C"], ["A", "C", "B"], 2),          # order changed
    (["A", "B", "C"], ["A", "X", "C"], 1),          # B changed
    ([], ["P"], None),
])
def test_first_unmatched(old, new, expected):
    assert first_unmatched(old, new) == expected


def test_report_flags_each_kind_of_difference(tmp_path, capsys):
    old, new = tmp_path / "old", tmp_path / "new"
    _store(old, "ok", [["MA", "MB"], ["MC"]])
    _store(new, "ok", [["MA", "MP", "MB"], ["MC", "MQ"]])      # two pseudogenes inserted, contigs kept in order
    _store(old, "count", [["MA"]])
    _store(new, "count", [["MA", "MP", "MR"]])                  # two added, the table says one
    _store(old, "changed", [["MA", "MB"]])
    _store(new, "changed", [["MA", "MX", "MP"]])                # MB lost
    _store(old, "absent", [["MA"]])                              # no new parquet
    pd.DataFrame({"Sample": ["ok", "count", "changed", "absent"], "n_pseudo": [2, 1, 1, 1]}).to_csv(
        tmp_path / "cohort.csv", index=False)
    pd.DataFrame({"Sample": ["changed"]}).to_csv(tmp_path / "reused.csv", index=False)
    rc = main(["--cohort", str(tmp_path / "cohort.csv"), "--old-dir", str(old), "--new-dir", str(new),
               "--reused", str(tmp_path / "reused.csv"), "--workers", "1", "--report", str(tmp_path / "r.csv")])
    r = pd.read_csv(tmp_path / "r.csv").set_index("Sample")
    assert rc == 1
    assert bool(r.loc["ok", "delta_ok"]) and bool(r.loc["ok", "subseq_ok"])
    assert not r.loc["count", "delta_ok"] and r.loc["count", "subseq_ok"]
    assert r.loc["changed", "delta_ok"] and not r.loc["changed", "subseq_ok"]
    assert r.loc["changed", "first_unmatched_old_index"] == 1
    assert r.loc["changed", "old_built_by"] == "another cohort"
    assert r.loc["absent", "status"].startswith("error: FileNotFoundError")
    assert "pass both: 1" in capsys.readouterr().out
