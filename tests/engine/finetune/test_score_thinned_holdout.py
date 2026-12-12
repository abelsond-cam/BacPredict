"""The model × subset grid: full holdout and each test_thinned, read off a model's saved scores."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bacpredict.engine.finetune.metrics import compute_full_metrics
from bacpredict.engine.finetune.score_thinned_holdout import main, score_grid

HOLDOUT = ["h1", "h2", "h3", "h4", "h5", "h6"]
Y = [1, 1, 1, 0, 0, 0]
PROB = [0.9, 0.2, 0.7, 0.1, 0.8, 0.3]


def _thinned_table(path: Path, keep: list[int]) -> Path:
    """A thinned table: two train rows, and the six holdout genomes with their thinned_keep flags."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "Sample": ["t1", "t2", *HOLDOUT],
            "species": ["paeruginosa"] * 8,
            "ast_label": [1, 0, *Y],
            "split": ["train", "train"] + ["holdout"] * 6,
            "thinned_keep": [1, 1, *keep],
        }
    ).to_csv(path, index=False)
    return path


def _scores(models_dir: Path, drug: str, ids: list[str], y: list[int], prob: list[float]) -> None:
    (models_dir / drug).mkdir(parents=True)
    np.savez(models_dir / drug / "eval_scores.npz", sample_ids=np.asarray(ids, dtype=np.str_),
             y_true=np.asarray(y), y_prob=np.asarray(prob))  # fmt: skip


def test_each_model_is_scored_on_the_full_holdout_and_on_each_thinned_subset(tmp_path: Path) -> None:
    k4 = _thinned_table(tmp_path / "k4" / "meropenem_split.csv", [1, 1, 0, 1, 1, 0])
    k6 = _thinned_table(tmp_path / "k6" / "meropenem_split.csv", [1, 0, 0, 1, 0, 0])
    # the file's row order is not the table's: the subset must be matched by genome, not by position
    order = [5, 3, 1, 0, 2, 4]
    _scores(tmp_path / "a", "meropenem", [HOLDOUT[i] for i in order], [Y[i] for i in order], [PROB[i] for i in order])
    rows = pd.DataFrame(score_grid("meropenem", {"a": tmp_path / "a", "gone": tmp_path / "gone"},
                                   {"k4": k4, "k6": k6})).set_index(["model", "scored_on"])  # fmt: skip
    assert rows.loc[("a", "full"), "n_samples"] == 6 and rows.loc[("a", "full"), "n_resistant"] == 3
    assert rows.loc[("a", "full"), "auroc"] == pytest.approx(compute_full_metrics(Y, PROB)["auroc"])
    # k4 keeps h1 h2 h4 h5: R scores 0.9 0.2, S scores 0.1 0.8 -> 3 of 4 pairs ordered correctly
    assert rows.loc[("a", "k4"), "n_samples"] == 4 and rows.loc[("a", "k4"), "auroc"] == pytest.approx(0.75)
    assert rows.loc[("a", "k4"), "sensitivity"] == pytest.approx(0.5)
    # k6 keeps h1 h4: one R above one S
    assert rows.loc[("a", "k6"), "n_samples"] == 2 and rows.loc[("a", "k6"), "auroc"] == pytest.approx(1.0)
    assert set(rows.loc["gone", "status"]) == {"missing"}


def test_scores_from_another_holdout_or_with_other_labels_are_refused(tmp_path: Path) -> None:
    k4 = _thinned_table(tmp_path / "k4" / "meropenem_split.csv", [1, 1, 0, 1, 1, 0])
    _scores(tmp_path / "short", "meropenem", HOLDOUT[:5], Y[:5], PROB[:5])
    with pytest.raises(ValueError, match="another holdout"):
        score_grid("meropenem", {"short": tmp_path / "short"}, {"k4": k4})
    _scores(tmp_path / "flipped", "meropenem", HOLDOUT, [0, *Y[1:]], PROB)
    with pytest.raises(ValueError, match="label"):
        score_grid("meropenem", {"flipped": tmp_path / "flipped"}, {"k4": k4})


def test_thinned_tables_of_different_holdouts_are_refused(tmp_path: Path) -> None:
    k4 = _thinned_table(tmp_path / "k4" / "meropenem_split.csv", [1, 1, 0, 1, 1, 0])
    other = tmp_path / "k6" / "meropenem_split.csv"
    other.parent.mkdir()
    pd.read_csv(k4).query("Sample != 'h6'").to_csv(other, index=False)
    _scores(tmp_path / "a", "meropenem", HOLDOUT, Y, PROB)
    with pytest.raises(ValueError, match="genome for genome"):
        score_grid("meropenem", {"a": tmp_path / "a"}, {"k4": k4, "k6": other})


def test_main_writes_one_row_per_drug_model_and_subset(tmp_path: Path) -> None:
    _thinned_table(tmp_path / "k4" / "meropenem_split.csv", [1, 1, 0, 1, 1, 0])
    _scores(tmp_path / "a", "meropenem", HOLDOUT, Y, PROB)
    out = tmp_path / "readout.csv"
    assert main(["--models", f"a={tmp_path / 'a'}", "--thinned-splits", f"k4={tmp_path / 'k4'}",
                 "--drugs", "meropenem", "--out", str(out)]) == 0  # fmt: skip
    table = pd.read_csv(out)
    assert table[["model", "scored_on", "status"]].values.tolist() == [["a", "full", "ok"], ["a", "k4", "ok"]]
