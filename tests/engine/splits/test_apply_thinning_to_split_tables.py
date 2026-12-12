"""A thinned list applied to a split table: train and validate thinned, holdouts whole, representatives flagged."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from bacpredict.engine.splits.apply_thinning_to_split_tables import main, read_thinned_list, thin_split_table
from bacpredict.engine.splits.load_splits import load_split_ids, load_splits, load_thinned_split_ids

# Ten PsA genomes in five clusters. Cluster 0 spans train and holdout with its representative in the holdout, so
# its train genome goes and nothing of the cluster is left in train. 'amb' has an ambiguous label: no reader
# returns it and no list holds it.
TABLE = pd.DataFrame(
    {
        "Sample": ["t1", "t2", "t3", "t4", "v1", "v2", "h1", "h2", "s1", "s2", "amb"],
        "species": ["paeruginosa"] * 11,
        "st_key": ["paeruginosa:1"] * 8 + ["paeruginosa:155"] * 2 + ["paeruginosa:1"],
        "ast_label": ["1.0", "1.0", "0.0", "0.0", "1.0", "1.0", "1.0", "0.0", "0.0", "0.0", "0.5"],
        "split": ["train"] * 4 + ["validate"] * 2 + ["holdout"] * 2 + ["holdout_st"] * 2 + ["train"],
    }
)
LIST = pd.DataFrame(
    {
        "Sample": ["t1", "t2", "t3", "t4", "v1", "v2", "h1", "h2", "s1", "s2"],
        "cluster": [0, 1, 2, 2, 1, 3, 0, 4, 5, 5],
        "call": [1, 1, 0, 0, 1, 1, 1, 0, 0, 0],
        "keep": [0, 1, 1, 0, 0, 1, 1, 1, 1, 0],
    }
)


def _write(tmp_path: Path, table: pd.DataFrame = TABLE, lst: pd.DataFrame = LIST) -> tuple[Path, Path]:
    splits = tmp_path / "splits"
    splits.mkdir(exist_ok=True)
    table.to_csv(splits / "meropenem_split.csv", index=False)
    lst.to_csv(tmp_path / "thin_meropenem_genomes.csv", index=False)
    return splits / "meropenem_split.csv", tmp_path / "thin_meropenem_genomes.csv"


def test_train_and_validate_keep_only_representatives_and_holdouts_stay_whole(tmp_path: Path) -> None:
    table, lst = _write(tmp_path)
    out, counts, unlisted = thin_split_table(table, {"paeruginosa": read_thinned_list(lst)})
    assert out["Sample"].tolist() == ["t2", "t3", "v2", "h1", "h2", "s1", "s2", "amb"]
    assert out["thinned_keep"].tolist() == ["1", "1", "1", "1", "1", "1", "0", "0"]
    assert counts["paeruginosa"]["train"] == {
        "n_source": 4, "n_table": 2, "n_thinned_keep": 2,
        "n_resistant_source": 2, "n_resistant_table": 1, "n_resistant_thinned_keep": 1,
    }  # fmt: skip
    assert counts["paeruginosa"]["holdout_st"]["n_table"] == 2
    assert counts["paeruginosa"]["holdout_st"]["n_thinned_keep"] == 1
    assert unlisted == {}


def test_surviving_rows_keep_the_source_text(tmp_path: Path) -> None:
    table, lst = _write(tmp_path)
    out, _, _ = thin_split_table(table, {"paeruginosa": read_thinned_list(lst)})
    src = pd.read_csv(table, dtype=str, keep_default_na=False).set_index("Sample")
    for _, row in out.iterrows():
        assert row.drop("thinned_keep").tolist() == [row["Sample"], *src.loc[row["Sample"]].tolist()]


def test_the_readers_see_the_same_holdout_and_the_thinned_subset(tmp_path: Path) -> None:
    table, lst = _write(tmp_path)
    out_dir = tmp_path / "thinned"
    assert main(["--split-dir", str(table.parent), "--list", f"paeruginosa={tmp_path}/thin_{{drug}}_genomes.csv",
                 "--drugs", "meropenem", "--out-dir", str(out_dir)]) == 0  # fmt: skip
    thinned = out_dir / "meropenem_split.csv"
    src_labels, _, _, src_holdout = load_splits(table)
    labels, train, validate, holdout = load_splits(thinned)
    assert (train, validate, holdout) == (["t2", "t3"], ["v2"], src_holdout)
    assert all(labels[s] == src_labels[s] for s in labels)
    assert load_split_ids(thinned, "holdout_st") == ["s1", "s2"]
    assert load_thinned_split_ids(thinned, "holdout") == ["h1", "h2"]
    assert load_thinned_split_ids(thinned, "holdout_st") == ["s1"]
    assert load_thinned_split_ids(thinned, "train") == train
    manifest = json.loads((out_dir / "split_manifest.json").read_text())
    assert manifest["tables"]["meropenem"]["counts"]["paeruginosa"]["validate"]["n_table"] == 1
    with pytest.raises(ValueError, match="not a thinned table"):
        load_thinned_split_ids(table, "holdout")


def test_a_rebuild_is_a_no_op_and_a_changed_table_is_refused(tmp_path: Path) -> None:
    table, _ = _write(tmp_path)
    argv = ["--split-dir", str(table.parent), "--list", f"paeruginosa={tmp_path}/thin_{{drug}}_genomes.csv",
            "--drugs", "meropenem", "--out-dir", str(tmp_path / "thinned")]  # fmt: skip
    main(argv)
    before = (tmp_path / "thinned" / "split_manifest.json").stat().st_mtime_ns
    main(argv)
    assert (tmp_path / "thinned" / "split_manifest.json").stat().st_mtime_ns == before
    lst = LIST.copy()
    lst.loc[lst["Sample"].isin(["t3", "t4"]), "keep"] = [0, 1]
    lst.to_csv(tmp_path / "thin_meropenem_genomes.csv", index=False)
    with pytest.raises(SystemExit, match="--overwrite"):
        main(argv)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda lst: lst[lst["Sample"] != "t4"], "not in its thinned list"),
        (lambda lst: pd.concat([lst, pd.DataFrame({"Sample": ["x"], "cluster": [9], "call": [1], "keep": [1]})]),
         "not scoreable"),
        (lambda lst: lst.assign(call=[0, *lst["call"].tolist()[1:]]), "different call"),
        (lambda lst: lst.assign(keep=1), "exactly one representative"),
    ],
)  # fmt: skip
def test_a_list_that_does_not_match_the_table_is_refused(tmp_path: Path, change, message: str) -> None:
    table, lst = _write(tmp_path, lst=change(LIST))
    with pytest.raises(ValueError, match=message):
        thin_split_table(table, {"paeruginosa": read_thinned_list(lst)})


def test_a_species_without_a_list_is_refused(tmp_path: Path) -> None:
    extra = pd.DataFrame({"Sample": ["a1"], "species": ["acinetobacter"], "st_key": ["acinetobacter:2"],
                          "ast_label": ["1.0"], "split": ["train"]})  # fmt: skip
    table, lst = _write(tmp_path, table=pd.concat([TABLE, extra], ignore_index=True))
    with pytest.raises(ValueError, match="no thinned list for species"):
        thin_split_table(table, {"paeruginosa": read_thinned_list(lst)})


def test_unlisted_train_genomes_are_dropped_only_when_allowed(tmp_path: Path) -> None:
    extra = pd.DataFrame({"Sample": ["a1", "a2"], "species": ["acinetobacter"] * 2, "st_key": ["acinetobacter:2"] * 2,
                          "ast_label": ["1.0", "0.0"], "split": ["train", "train"]})  # fmt: skip
    table, lst = _write(tmp_path, table=pd.concat([TABLE, extra], ignore_index=True))
    ac = pd.DataFrame({"Sample": ["a1"], "cluster": [0], "call": [1], "keep": [1]})
    lists = {"paeruginosa": read_thinned_list(lst), "acinetobacter": ac}
    with pytest.raises(ValueError, match="not in its thinned list"):
        thin_split_table(table, lists)
    out, counts, unlisted = thin_split_table(table, lists, frozenset({"acinetobacter"}))
    assert unlisted == {"acinetobacter": 1}
    assert "a1" in out["Sample"].tolist() and "a2" not in out["Sample"].tolist()
    assert counts["acinetobacter"]["train"]["n_table"] == 1
