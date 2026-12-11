"""Nearest-neighbour R/S concordance: the tie rule, the six measures, and the table read through load_splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from bacpredict.engine.splits.nearest_neighbour_call_concordance import (
    BacformerMeans,
    SketchDistances,
    cohort_samples,
    concordance_table,
    load_sources,
    nearest_set_scores,
)

SAMPLES = ["h1", "h2", "h3", "t1", "t2", "t3", "t4", "v1"]


def test_nearest_set_scores_share_ties():
    D = np.array([[0.1, 0.1, 0.5], [0.3, 0.2, 0.2], [0.9, 0.0, 0.4]])
    score, n_tied = nearest_set_scores(D, np.array([1, 0, 1]), np.array([1, 0, 0]))
    np.testing.assert_allclose(score, [0.5, 1.0, 0.0])
    np.testing.assert_array_equal(n_tied, [2, 2, 1])


@pytest.fixture
def inputs(tmp_path: Path):
    rng = np.random.default_rng(0)
    split = pd.DataFrame(
        {
            "Sample": SAMPLES + ["h4"],
            "species": ["paeruginosa"] * 9,
            "ast_label": [1, 0, 1, 1, 0, 0, 1, 1, 0.5],  # h4 has no clean call
            "split": ["holdout"] * 3 + ["train"] * 4 + ["validate", "holdout"],
        }
    )
    sd = tmp_path / "splits"
    sd.mkdir()
    split.to_csv(sd / "meropenem_split.csv", index=False)
    split.assign(ast_label=[0, 0, 0, 0, 0, 0, 0, 0, 1]).to_csv(sd / "amikacin_split.csv", index=False)

    core = pdist(rng.random((len(SAMPLES) + 1, 2))).astype(np.float32)
    acc = pdist(rng.random((len(SAMPLES) + 1, 3))).astype(np.float32)
    npz = tmp_path / "sketch.npz"
    np.savez(npz, samples=np.array(SAMPLES + ["h4"]), core=core, accessory=acc)

    md = tmp_path / "means"
    md.mkdir()
    order = SAMPLES[::-1]  # the vectors' own row order differs from the split table's
    pd.DataFrame({"sample_id": order}).to_parquet(md / "genomes.parquet", index=False)
    for s in ("all", "accessory", "core"):
        V = rng.standard_normal((len(order), 5))
        np.save(md / f"bacformer_mean_{s}.npy", V / np.linalg.norm(V, axis=1, keepdims=True))
    return sd, npz, md, core, acc


def test_cohort_is_every_genome_with_a_clean_call_in_any_table(inputs):
    sd, *_ = inputs
    assert cohort_samples(sd, "paeruginosa") == sorted(SAMPLES + ["h4"])


def test_combined_sketch_distance_scales_each_axis_by_its_max(inputs):
    _, npz, _, core, acc = inputs
    sk = SketchDistances(npz)
    got = sk.distance("core_accessory", ["h1"], ["t2"])[0, 0]
    i, j = sk.samples.index("h1"), sk.samples.index("t2")
    c, a = squareform(core)[i, j], squareform(acc)[i, j]
    assert got == pytest.approx(np.hypot(c / core.max(), a / acc.max()), rel=1e-6)
    assert sk.distance("accessory", ["h1"], ["t2"])[0, 0] == pytest.approx(a)


def test_bacformer_distance_is_one_minus_cosine_by_sample_key(inputs):
    _, _, md, *_ = inputs
    bm = BacformerMeans(md)
    V = np.load(md / "bacformer_mean_core.npy")
    order = pd.read_parquet(md / "genomes.parquet")["sample_id"].tolist()
    want = 1 - V[order.index("h2")] @ V[order.index("t3")]
    assert bm.distance("core", ["h2"], ["t3"])[0, 0] == pytest.approx(want)


def test_table_uses_train_and_holdout_only_and_matches_a_hand_count(inputs):
    sd, npz, md, *_ = inputs
    table = concordance_table(sd / "meropenem_split.csv", "paeruginosa", load_sources(npz, md)).set_index("arm")
    assert list(table.index) == ["a", "b", "c", "d", "e", "f"]
    assert set(table["n_holdout"]) == {3} and set(table["n_train"]) == {4}  # h4 (no call) and v1 (validate) out

    bm = BacformerMeans(md)
    hold, train = ["h1", "h2", "h3"], ["t1", "t2", "t3", "t4"]
    y = {"h1": 1, "h2": 0, "h3": 1, "t1": 1, "t2": 0, "t3": 0, "t4": 1}
    D = bm.distance("all", hold, train)
    hits = [y[train[int(np.argmin(D[i]))]] == y[h] for i, h in enumerate(hold)]
    assert table.loc["d", "concordance"] == pytest.approx(np.mean(hits))
    assert table.loc["d", "chance"] == pytest.approx(0.5 * (2 / 3) + 0.5 * (1 / 3))
