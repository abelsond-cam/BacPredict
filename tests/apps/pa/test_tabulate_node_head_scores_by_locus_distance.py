"""The locus-distance tabulation: PA parsing, anchor distance, bands, and the two store contrasts."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bacpredict.apps.pa import tabulate_node_head_scores_by_locus_distance as mod


def test_pa_number_reads_plain_and_decimal_tags() -> None:
    """PAO1's decimal tags sit between their neighbours and must not be rejected."""
    assert mod.pa_number("PA3168") == 3168.0
    assert mod.pa_number("PA0195.1") == pytest.approx(195.1)
    assert mod.pa_number(" PA0001 ") == 1.0
    with pytest.raises(ValueError, match="not a PAO1 locus tag"):
        mod.pa_number("gyrA")


def test_nearest_anchor_signs_upstream_negative() -> None:
    """A node below the anchor in PA order gets a negative signed distance."""
    frame = pd.DataFrame({"pa_number": [3166.0, 3168.0, 3171.0], "pa": ["PA3166", "PA3168", "PA3171"]}, index=[7, 8, 9])
    frame.index.name = "node_id"
    out = mod.nearest_anchor(frame, {"gyrA": 3168.0})
    assert list(out["signed_distance"]) == [-2.0, 0.0, 3.0]
    assert list(out["distance"]) == [2.0, 0.0, 3.0]
    assert set(out["nearest_anchor"]) == {"gyrA"}


def test_nearest_anchor_picks_the_closer_of_two() -> None:
    """With two anchors, each node is assigned to the nearer one."""
    frame = pd.DataFrame({"pa_number": [3170.0, 4960.0], "pa": ["PA3170", "PA4960"]}, index=[1, 2])
    frame.index.name = "node_id"
    out = mod.nearest_anchor(frame, {"gyrA": 3168.0, "parC": 4964.0})
    assert list(out["nearest_anchor"]) == ["gyrA", "parC"]


def _write_heads(tmp_path, store, auroc_by_node, drug="cipro"):
    nodes = sorted(auroc_by_node)
    path = tmp_path / f"{store}.csv"
    pd.DataFrame(
        {
            "node_id": nodes,
            "prevalence": [0.999] * len(nodes),
            f"eval_auroc_{drug}": [auroc_by_node[n] for n in nodes],
            "impute_mode": ["imputed_zero"] * len(nodes),
        }
    ).to_csv(path, index=False)
    return f"{store}={path}"


def test_bands_separate_a_smeared_store_from_a_gene_specific_one(tmp_path) -> None:
    """The point of the module: a store that smears shows a raised band at distance 1-3, one that
    does not shows a peak only at distance 0."""
    #: nodes 100..120 map to PA3160..PA3180; the anchor is PA3170 (node 110).
    nodes = list(range(100, 121))
    pa = pd.DataFrame(
        {
            "sample": ["PAO1"] * len(nodes),
            "node_id": nodes,
            "pa": [f"PA{3160 + i:04d}" for i in range(len(nodes))],
        }
    )
    pa_path = tmp_path / "pa.csv"
    pa.to_csv(pa_path, index=False)

    # gene-specific store: only the anchor is high.
    specific = {n: (0.90 if n == 110 else 0.55) for n in nodes}
    # smeared store: the anchor and its four nearest neighbours are high.
    smeared = {n: (0.85 if abs(n - 110) <= 2 else 0.60) for n in nodes}

    spec = [_write_heads(tmp_path, "specific", specific), _write_heads(tmp_path, "smeared", smeared)]
    mod.main(
        [
            "--heads", *spec,
            "--drug", "cipro",
            "--pa-numbers", str(pa_path),
            "--anchors", "anchor=PA3170",
            "--within", "2",
            "--far", "5",
            "--window", "2",
            "--out-dir", str(tmp_path / "out"),
        ]
    )
    bands = pd.read_csv(tmp_path / "out" / "node_head_scores_by_locus_distance.csv")
    def at(store, band):
        return bands[(bands.store == store) & (bands.distance_band == band)].iloc[0]


    # distance 0 is high in both stores
    assert at("specific", "0 (the anchor gene)").auroc_median == pytest.approx(0.90)
    assert at("smeared", "0 (the anchor gene)").auroc_median == pytest.approx(0.85)
    # distance 1 separates them: the smeared store keeps the signal, the specific one drops to floor
    assert at("specific", "1").auroc_median == pytest.approx(0.55)
    assert at("smeared", "1").auroc_median == pytest.approx(0.85)
    # and the neighbours crowd the top of the smeared store's ranking, not the specific one's
    assert at("smeared", "1").rank_median <= 5
    assert at("specific", "1").rank_median > 5

    near = pd.read_csv(tmp_path / "out" / "determinant_neighbourhood_node_ranks.csv")
    assert set(near["node_id"]) == {108, 109, 110, 111, 112}
    assert list(near.sort_values("signed_distance")["signed_distance"]) == [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert set(near["pa"]) == {"PA3168", "PA3169", "PA3170", "PA3171", "PA3172"}


def test_distribution_reports_the_floor_and_the_autocorrelation(tmp_path) -> None:
    """A store whose every gene scores alike has a high floor; a noisy one has a low one."""
    nodes = list(range(1, 61))
    pa = pd.DataFrame({"node_id": nodes, "pa": [f"PA{1000 + i:04d}" for i in range(len(nodes))]})
    pa_path = tmp_path / "pa.csv"
    pa.to_csv(pa_path, index=False)
    rng = np.random.default_rng(0)
    flat = {n: 0.70 + rng.normal(0, 0.002) for n in nodes}
    noisy = {n: 0.55 + rng.normal(0, 0.05) for n in nodes}
    spec = [_write_heads(tmp_path, "flat", flat), _write_heads(tmp_path, "noisy", noisy)]
    mod.main(
        [
            "--heads", *spec, "--drug", "cipro", "--pa-numbers", str(pa_path),
            "--anchors", "anchor=PA9999", "--far", "5", "--out-dir", str(tmp_path / "out"),
        ]
    )
    dist = pd.read_csv(tmp_path / "out" / "node_head_score_distribution.csv").set_index("store")
    assert dist.loc["flat", "auroc_median"] == pytest.approx(0.70, abs=0.01)
    assert dist.loc["noisy", "auroc_median"] == pytest.approx(0.55, abs=0.02)
    assert dist.loc["flat", "n_at_or_above_0.7"] > dist.loc["noisy", "n_at_or_above_0.7"]
    assert dist.loc["flat", "n_background"] == len(nodes)

    manifest = json.loads((tmp_path / "out" / "node_head_scores_by_locus_distance_manifest.json").read_text())
    assert manifest["anchors"] == {"anchor": "PA9999"}
    assert manifest["n_nodes_per_store"] == len(nodes)
    assert manifest["impute_modes"] == ["imputed_zero"]


def test_mismatched_node_sets_are_refused(tmp_path) -> None:
    """Ranks from two stores are only comparable over the same nodes."""
    spec = [
        _write_heads(tmp_path, "a", {1: 0.6, 2: 0.7}),
        _write_heads(tmp_path, "b", {1: 0.6, 3: 0.7}),
    ]
    with pytest.raises(ValueError, match="do not cover the same node ids"):
        mod.load_heads(spec, "cipro")
