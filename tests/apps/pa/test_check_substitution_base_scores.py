"""The gate that says a substitution run is on the model it claims to be."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa.check_substitution_base_scores import (
    bf16_ulp,
    compare,
    load_reference,
    on_bf16_grid,
)


def _run(samples: list[str], base: list[float], statuses: list[str] | None = None) -> pd.DataFrame:
    """A minimal run CSV."""
    return pd.DataFrame({"Sample": samples, "base_score": base,
                         "status": statuses or ["ok"] * len(samples)})


def _reference(samples: list[str], score: list[float]) -> pd.DataFrame:
    """A minimal reference frame."""
    return pd.DataFrame({"Sample": samples, "reference_score": score})


def test_the_ulp_tracks_the_exponent_not_the_value() -> None:
    """A fixed absolute tolerance would be far too tight at 8 and far too loose at 0.01."""
    assert bf16_ulp(1.0) == pytest.approx(2.0 ** -7)
    assert bf16_ulp(8.0) == pytest.approx(0.0625)
    assert bf16_ulp(-8.0) == pytest.approx(0.0625)
    assert bf16_ulp(0.5) == pytest.approx(2.0 ** -8)
    assert bf16_ulp(0.0) > 0.0


def test_a_bf16_reference_is_recognised_as_one() -> None:
    """The report must say which resolution it is comparing at rather than assume bf16."""
    bf16_values = np.array([2.390625, 1.65625, 4.46875, 2.625])
    assert on_bf16_grid(bf16_values) == pytest.approx(1.0)
    assert on_bf16_grid(np.array([2.3901234, 1.6512345])) == pytest.approx(0.0)
    assert on_bf16_grid(np.array([])) == 0.0


def test_a_bf16_rounded_reference_passes_and_a_different_model_does_not() -> None:
    """The whole point: half-ULP rounding is agreement, an O(1) gap is a different checkpoint."""
    rounded = compare(_run(["A", "B"], [2.39, 4.47]), _reference(["A", "B"], [2.390625, 4.46875]))
    assert rounded["n_compared"] == 2
    assert rounded["max_ulp"] < 2.0

    wrong = compare(_run(["A", "B"], [2.39, 4.47]), _reference(["A", "B"], [-1.2, 0.3]))
    assert wrong["max_ulp"] > 100.0
    assert wrong["worst_sample"] in {"A", "B"}


def test_rows_that_were_not_scored_are_not_compared() -> None:
    """An absent gene has no base score to check, and NaN would make the maximum meaningless."""
    frame = _run(["A", "B"], [2.390625, float("nan")], statuses=["ok", "absent"])
    assert compare(frame, _reference(["A", "B"], [2.390625, 9.9]))["n_compared"] == 1


def test_no_overlap_is_a_finding_not_a_pass() -> None:
    """A reference naming different genomes must never read as 'nothing disagreed'."""
    result = compare(_run(["A"], [1.0]), _reference(["Z"], [1.0]))
    assert result["n_compared"] == 0 and result["max_ulp"] is None


def test_the_reference_is_read_from_the_npz_the_trainer_writes(tmp_path) -> None:
    """sample_ids are numpy unicode, so a plain comparison against CSV strings would join nothing."""
    path = tmp_path / "eval_scores.npz"
    np.savez(path, sample_ids=np.array(["SAMD1", "SAMD2"]), score=np.array([2.390625, -1.5]),
             y_true=np.array([1, 0]))
    reference = load_reference(path)
    assert list(reference["Sample"]) == ["SAMD1", "SAMD2"]
    assert compare(_run(["SAMD1"], [2.390625]), reference)["n_compared"] == 1


def test_an_npz_without_a_raw_score_is_refused(tmp_path) -> None:
    """Falling back to y_prob would compare through the link and hide a wrong sigma."""
    path = tmp_path / "eval_scores.npz"
    np.savez(path, sample_ids=np.array(["SAMD1"]), y_prob=np.array([0.9]))
    with pytest.raises(ValueError, match="score"):
        load_reference(path)
