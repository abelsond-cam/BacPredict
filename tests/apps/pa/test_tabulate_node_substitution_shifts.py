"""The substitution read-out: every node beside every other, with the swap's own size shown."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from bacpredict.apps.pa.tabulate_node_substitution_shifts import (
    _n_flipped,
    by_group_table,
    main,
    run_paths,
    summarise_run,
)


def _run(deltas, groups, labels, statuses=None, distances=None, flipped=None) -> pd.DataFrame:
    n = len(deltas)
    return pd.DataFrame({
        "Sample": [f"G{i}" for i in range(n)],
        "ast_label": labels,
        "split": ["holdout"] * n,
        "group": groups,
        "status": statuses or ["ok"] * n,
        "base_score": [1.0] * n,
        "substituted_score": [1.0 + d for d in deltas],
        "delta_score": deltas,
        "prediction_flipped": flipped or [False] * n,
        "donor_distance": distances or [0.01] * n,
    })


MANIFEST = {"n_donor_pool": 2669, "n_donors_used": 2663, "link": "mic",
            "checkpoint": "/models/cipro"}


def test_a_string_false_is_not_counted_as_a_flip() -> None:
    """A CSV round trip can make the column text; a truthiness test would score every row a flip."""
    assert _n_flipped(pd.Series(["False", "False", "True"])) == 1
    assert _n_flipped(pd.Series([False, True, True])) == 2
    assert _n_flipped(pd.Series(["false", "1", "0"])) == 1


def test_the_shift_is_reported_for_each_recipient_pool() -> None:
    """The two pools are the recipient labelling; a node's breakdown reads against the next node's."""
    row = summarise_run(_run([0.1, -0.3], ["hit", "none"], [1, 0], distances=[0.5, 0.01]), MANIFEST, {})
    assert row["median_delta_hit"] == pytest.approx(0.1)
    assert row["median_delta_none"] == pytest.approx(-0.3)
    assert row["n_hit"] == 1 and row["n_none"] == 1


def test_the_table_reports_the_shift_and_nothing_derived_from_the_swap_size() -> None:
    """David, 2026-12-13: the run measures the effect on the prediction. Swap-size statistics are
    not that, and reintroducing one here is what this pins."""
    row = summarise_run(_run([0.1, -0.3], ["hit", "none"], [1, 0], distances=[0.5, 0.01]), MANIFEST, {})
    assert {"median_delta", "median_abs_delta", "max_abs_delta", "n_flipped"} <= set(row)
    assert not [k for k in row if "donor_distance" in k or k in {"donor_l2", "donor_pool_rms"}]


def test_rows_that_were_written_but_not_scored_are_counted_not_dropped() -> None:
    """'the gene is absent' and 'the gene is multi-copy' are findings, so they must stay visible."""
    frame = _run([0.1, 0.0, 0.0], ["none"] * 3, [1, 1, 0], statuses=["ok", "absent", "multi_copy"])
    row = summarise_run(frame, MANIFEST, {})
    assert (row["n_rows"], row["n_ok"], row["n_not_ok"]) == (3, 1, 2)
    assert row["median_delta"] == pytest.approx(0.1), "the two unscored rows must not enter the median"


def test_the_base_score_check_compares_against_the_ig_bookkeeping() -> None:
    """The run must be on the model IG attributed, or the two methods are not side by side."""
    frame = _run([0.1, 0.2], ["none", "hit"], [1, 1])
    row = summarise_run(frame, MANIFEST, {"G0": 1.0, "G1": 1.25})
    assert row["n_base_compared"] == 2
    assert row["max_base_gap"] == pytest.approx(0.25)


def test_a_run_missing_a_column_is_refused_not_read_around() -> None:
    """A truncated run must stop the table, not quietly produce one with a column read around."""
    frame = _run([0.1], ["none"], [1]).drop(columns=["delta_score"])
    with pytest.raises(ValueError, match="delta_score"):
        summarise_run(frame, MANIFEST, {})


def test_the_long_table_splits_by_recipient_group_and_phenotype() -> None:
    """One labelling in every node's run, so a node's breakdown is comparable with the next node's."""
    frame = _run([0.5, 0.4, -0.1, 0.0], ["hit", "hit", "none", "none"], [1, 1, 0, 1],
                 flipped=[True, False, False, False])
    out = by_group_table(frame, 1762, "node1762_gyrA")
    hit = out[(out["group"] == "hit") & (out["ast_label"] == 1)].iloc[0]
    assert hit["n"] == 2 and hit["median_delta"] == pytest.approx(0.45) and hit["n_flipped"] == 1
    assert set(out["node_id"]) == {1762}


def test_a_planned_run_with_no_output_is_named_not_skipped_silently(tmp_path) -> None:
    """A missing array task would otherwise read as 'this node did nothing'."""
    plan = pd.DataFrame({"task_id": [0, 1], "node_id": [1762, 785],
                         "label": ["node1762_gyrA", "node785_mtnA"], "donor": ["susceptible"] * 2,
                         "donor_group": ["", ""], "mode": ["nodewt"] * 2,
                         "head_rank": [3, 1], "head_auroc": [0.83, 0.84], "prevalence": [0.99, 0.99]})
    plan_path = tmp_path / "plan.csv"
    plan.to_csv(plan_path, index=False)
    runs = tmp_path / "runs"
    runs.mkdir()
    _run([0.1, 0.2], ["hit", "none"], [1, 0]).to_csv(runs / "node1762_gyrA_nodewt_substitution.csv",
                                                     index=False)
    (runs / "node1762_gyrA_nodewt_substitution_manifest.json").write_text(json.dumps(MANIFEST))

    assert [p[1].name for p in run_paths(plan, runs)] == [
        "node1762_gyrA_nodewt_substitution.csv", "node785_mtnA_nodewt_substitution.csv"]

    out = tmp_path / "out"
    main(["--plan", str(plan_path), "--runs", str(runs), "--out-dir", str(out)])
    manifest = json.loads((out / "node_substitution_shifts_manifest.json").read_text())
    assert manifest["missing_runs"] == ["node785_mtnA"]
    assert manifest["n_planned"] == 2 and manifest["n_read"] == 1
    assert manifest["checkpoints"] == ["/models/cipro"], "which model produced the numbers"
    assert len(pd.read_csv(out / "node_substitution_shifts.csv")) == 1
