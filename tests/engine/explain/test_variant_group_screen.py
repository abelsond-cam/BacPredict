"""The variant-group screen: the division, the computed gates, and what the summary records."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from bacpredict.engine.explain.variant_group_screen import (
    divide_nodes,
    kmeans2_exact,
    main,
    mantel_haenszel_by_stratum,
    transform_values,
)


def _cohort(rng, n_genomes=300, n_resistant=196):
    """Sample ids and labels for a cohort of the shape the PsA ciprofloxacin screen runs on."""
    samples = [f"S{i:04d}" for i in range(n_genomes)]
    labels = np.r_[np.ones(n_resistant, int), np.zeros(n_genomes - n_resistant, int)]
    rng.shuffle(labels)
    return samples, labels


def _write_table(path, rows, strata=None):
    cols = ["Sample", "node_id", "attr", "label"] + (["ST"] if strata else [])
    df = pd.DataFrame(rows, columns=cols[:4] if not strata else cols[:4])
    if strata:
        df["ST"] = df.Sample.map(strata)
    df.to_parquet(path, index=False)


# ------------------------------------------------------------------ the division


def test_kmeans_never_separates_equal_values():
    assert kmeans2_exact(np.zeros(8)) is None


def test_the_transform_is_monotone_so_the_sort_order_never_changes():
    x = np.array([-3.0, -1e-6, 0.0, 2e-6, 5.0])
    z, s = transform_values(x, "asinh", "1e-5")
    assert s == pytest.approx(1e-5)
    assert np.all(np.diff(z) > 0)


def test_a_signed_log_scale_finds_the_shoulder_where_the_raw_scale_finds_an_outlier():
    """David's diagnosis, as a test: on a distribution spanning decades, raw k-means splits off the
    extreme value and leaves the real second mode in the lower arm.
    """
    carriers = np.r_[np.full(60, 1e-6), np.full(30, 1e-4), [5e-2]]      # background, shoulder, outlier
    df = pd.DataFrame({"node_id": 1, "attr": carriers, "label": 0})
    raw, _ = divide_nodes(df, min_carriers=4, transform="none")
    log, _ = divide_nodes(df, min_carriers=4, transform="asinh", scale_mode="1e-6")
    assert int(raw.n_upper.iat[0]) == 1                                  # the outlier alone
    assert int(log.n_upper.iat[0]) == 31                                 # the shoulder, plus the outlier


def test_a_node_below_the_carrier_prefilter_is_not_divided():
    df = pd.DataFrame({"node_id": [1] * 3, "attr": [0.0, 1.0, 2.0], "label": [0, 1, 1]})
    t, no_split = divide_nodes(df, min_carriers=58)
    assert t.empty and no_split == 0


def test_cluster_means_and_the_cut_are_reported_in_raw_units_whatever_the_scale():
    """So an effect size keeps its meaning and only the division depends on the transform."""
    attr = np.r_[np.full(10, 1e-6), np.full(10, 1e-3)]
    df = pd.DataFrame({"node_id": 1, "attr": attr, "label": [0] * 10 + [1] * 10})
    t, _ = divide_nodes(df, min_carriers=4, transform="asinh", scale_mode="1e-6")
    assert t.low_mean.iat[0] == pytest.approx(1e-6)
    assert t.high_mean.iat[0] == pytest.approx(1e-3)
    assert 1e-6 < t.cut.iat[0] < 1e-3


# ------------------------------------------------------------------ the gates, end to end


def _screen(tmp_path, rows, extra=(), strata=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    src = tmp_path / "per_genome_node.parquet"
    _write_table(src, rows, strata)
    out = tmp_path / "out"
    main(["--per-genome-node", str(src), "--drug", "cipro", "--out-dir", str(out), *extra])
    table = pd.read_csv(out / "cipro_node_variant_group_test.csv")
    summary = json.loads((out / "cipro_variant_group_summary.json").read_text())
    return table, summary


def test_the_gates_are_computed_from_the_cohort_and_recorded(tmp_path):
    """No threshold is chosen: the floor comes from the cohort and the pre-filter from the floor."""
    rng = np.random.default_rng(0)
    samples, labels = _cohort(rng)
    rows = [(s, node, float(rng.normal()), int(y))
            for node in (1, 2) for s, y in zip(samples, labels, strict=True)]
    _, summary = _screen(tmp_path, rows)
    assert summary["n_genomes"] == 300 and summary["n_R"] == 196
    assert summary["n_nodes_carried"] == 2                                       # the node universe
    assert summary["arm_floor"] == 9 and summary["arm_floor_pinned"] is False    # alpha / 2 tests
    assert summary["min_carriers"] == 18 and summary["min_carriers_pinned"] is False
    assert summary["transform"] == "asinh" and summary["asinh_scale"] == "global-median"


def test_a_determinant_shaped_node_is_found_and_an_un_passable_one_is_not_corrected_over(tmp_path):
    """A node whose upper arm is resistant is significant; a node whose arms are too small to ever
    pass leaves the family rather than inflating the correction.
    """
    rng = np.random.default_rng(1)
    samples, labels = _cohort(rng)
    rows = []
    hot = [i for i, y in enumerate(labels) if y == 1][:80]               # the "variant" genomes
    for i, (s, y) in enumerate(zip(samples, labels, strict=True)):
        rows.append((s, 1, 1e-3 if i in hot else 1e-6, int(y)))          # determinant-shaped
        rows.append((s, 2, float(rng.normal(scale=1e-6)), int(y)))       # noise
    rows += [(samples[i], 3, 1.0 if i < 5 else 1e-6, int(labels[i])) for i in range(80)]  # tiny arm
    table, summary = _screen(tmp_path, rows, extra=("--arm-floor", "27"))
    row = table.set_index("node_id")
    assert bool(row.loc[1, "in_family_D"]) and row.loc[1, "padj"] < 0.05
    assert not bool(row.loc[3, "in_family_D"])
    assert np.isnan(row.loc[3, "padj"])                                   # outside the BH family
    assert summary["arm_floor"] == 27 and summary["arm_floor_pinned"] is True


def test_v0_3_is_still_reachable(tmp_path):
    """--transform none --arm-floor 4 --min-carriers 16 is the published method, unchanged."""
    rng = np.random.default_rng(2)
    samples, labels = _cohort(rng)
    rows = [(s, 1, float(rng.normal()), int(y)) for s, y in zip(samples, labels, strict=True)]
    _, summary = _screen(tmp_path, rows,
                         extra=("--transform", "none", "--arm-floor", "4", "--min-carriers", "16"))
    assert summary["transform"] == "none"
    assert summary["arm_floor"] == 4 and summary["min_carriers"] == 16
    assert summary["arm_floor_pinned"] is True and summary["min_carriers_pinned"] is True


def test_two_rows_for_one_genome_and_node_are_refused(tmp_path):
    src = tmp_path / "dup.parquet"
    _write_table(src, [("S1", 1, 0.1, 1), ("S1", 1, 0.2, 1)])
    with pytest.raises(ValueError, match="one row per"):
        main(["--per-genome-node", str(src), "--drug", "cipro", "--out-dir", str(tmp_path / "o")])


def test_a_genome_with_two_different_labels_is_refused(tmp_path):
    src = tmp_path / "bad.parquet"
    _write_table(src, [("S1", 1, 0.1, 1), ("S1", 2, 0.2, 0)])
    with pytest.raises(ValueError, match="one label"):
        main(["--per-genome-node", str(src), "--drug", "cipro", "--out-dir", str(tmp_path / "o")])


# ------------------------------------------------------------------ v0.5: the effect size


def test_the_geometric_mean_resists_the_one_genome_that_carries_the_arithmetic_mean():
    """Why v0.5 changed statistic: *mexS*'s arm held 99.9 % of its total in five genomes."""
    attr = np.r_[np.full(29, 1e-6), [1.0], np.full(30, 1e-9)]     # 30 in the upper arm, one of them huge
    df = pd.DataFrame({"node_id": 1, "attr": attr, "label": 0})
    t, _ = divide_nodes(df, min_carriers=4, transform="asinh", scale_mode="1e-9")
    assert int(t.n_upper.iat[0]) == 30
    assert t.high_mean.iat[0] == pytest.approx(1.0 / 30, rel=1e-3)   # one value sets it
    assert t.high_geomean.iat[0] == pytest.approx(1.6e-06, rel=0.1)  # ~ the 29 that agree


def test_the_geometric_mean_is_undefined_when_the_upper_arm_holds_no_positive_value():
    attr = np.r_[np.full(10, -1e-6), np.full(10, -1.0)]
    df = pd.DataFrame({"node_id": 1, "attr": attr, "label": 0})
    t, _ = divide_nodes(df, min_carriers=4, transform="asinh", scale_mode="1e-6")
    assert np.isnan(t.high_geomean.iat[0])


def test_the_floor_defaults_to_p50_of_the_geometric_mean_over_the_family(tmp_path):
    rng = np.random.default_rng(3)
    samples, labels = _cohort(rng)
    rows = [(s, node, abs(float(rng.normal())), int(y))
            for node in range(1, 9) for s, y in zip(samples, labels, strict=True)]
    table, summary = _screen(tmp_path, rows)
    assert summary["effect_size"] == "geomean" and summary["effect_size_column"] == "high_geomean"
    assert summary["floor_percentile"] == 50.0
    fam = table.in_family_D.to_numpy(dtype=bool)
    assert summary["effect_size_floor"] == pytest.approx(
        float(np.percentile(table.high_geomean.to_numpy()[fam], 50)))
    assert summary["n_above_floor"] == int((fam & (table.high_geomean > summary["effect_size_floor"])).sum())


def test_v0_4_is_still_reachable(tmp_path):
    """--effect-size mean --floor-percentile 95 is v0.4's gate, unchanged."""
    rng = np.random.default_rng(4)
    samples, labels = _cohort(rng)
    rows = [(s, node, abs(float(rng.normal())), int(y))
            for node in range(1, 9) for s, y in zip(samples, labels, strict=True)]
    table, summary = _screen(tmp_path, rows, extra=("--effect-size", "mean", "--floor-percentile", "95"))
    assert summary["effect_size_column"] == "high_mean" and summary["floor_percentile"] == 95.0
    fam = table.in_family_D.to_numpy(dtype=bool)
    assert summary["effect_size_floor"] == pytest.approx(summary["floor_upper_mean"])
    assert summary["effect_size_floor"] == pytest.approx(
        float(np.percentile(table.high_mean.to_numpy()[fam], 95)))


# ------------------------------------------------------------------ v0.5: the lineage diagnostic


def test_the_mantel_haenszel_estimator_is_the_textbook_one_and_counts_its_strata():
    """Two informative strata by hand - sum(ad/n) = 10.5, sum(bc/n) = 3 - and one that carries
    no information because every one of its genomes is in the upper arm.
    """
    up, is_r, st = [], [], []

    def add(label, a, b, c, d):
        up.extend([True] * (a + b) + [False] * (c + d))
        is_r.extend([True] * a + [False] * b + [True] * c + [False] * d)
        st.extend([label] * (a + b + c + d))

    add("A", 20, 5, 5, 20)
    add("B", 10, 10, 10, 10)
    add("C", 9, 9, 0, 0)                                        # one arm only: not informative
    or_mh, p, n = mantel_haenszel_by_stratum(np.array(up), np.array(is_r), np.array(st))
    assert or_mh == pytest.approx(10.5 / 3.0)
    assert n == 2
    assert p < 0.01


def test_a_division_that_only_tracks_lineage_has_an_odds_ratio_of_one_within_it(tmp_path):
    """The *mucA* shape: crude OR 2.66 because the arms follow two lineages of different resistance,
    but exactly 1.00 within lineage. Nothing in ``hit`` moves - the column is a diagnostic.
    """
    rows, strata, i = [], {}, 0
    #           lineage   upper R/S   lower R/S
    for lineage, (ur, us), (lr, ls) in (("A", (56, 14), (24, 6)), ("B", (6, 24), (14, 56))):
        for attr, (n_r, n_s) in ((1e-3, (ur, us)), (1e-6, (lr, ls))):
            for y in [1] * n_r + [0] * n_s:
                sample = f"G{i:04d}"
                strata[sample] = lineage
                rows.append((sample, 1, attr, y))
                i += 1
    plain, _ = _screen(tmp_path / "plain", rows, extra=("--arm-floor", "20"))
    table, summary = _screen(tmp_path / "strat", rows, extra=("--arm-floor", "20", "--stratum-column", "ST"),
                             strata=strata)
    assert summary["stratum_column"] == "ST"
    assert table.upper_R.iat[0] == 62 and table.lower_R.iat[0] == 38
    crude = (62 * 62) / (38 * 38)
    assert crude == pytest.approx(2.662, rel=1e-3)
    assert table.or_within_stratum.iat[0] == pytest.approx(1.0)
    assert table.n_informative_strata.iat[0] == 2
    assert table.p_within_stratum.iat[0] > 0.5
    assert table.hit.tolist() == plain.hit.tolist()              # the diagnostic gates nothing


def test_a_rebuilt_arm_that_disagrees_with_the_table_is_refused(tmp_path):
    """Arm membership is rebuilt from the reported cut, so the rebuild is checked, not trusted."""
    from bacpredict.engine.explain import variant_group_screen as vgs

    df = pd.DataFrame({"node_id": [1] * 20, "Sample": [f"G{i}" for i in range(20)],
                       "attr": np.r_[np.full(10, 1e-6), np.full(10, 1e-3)],
                       "label": [0] * 10 + [1] * 10, "ST": ["A"] * 20})
    t, _ = vgs.divide_nodes(df, min_carriers=4, transform="asinh", scale_mode="1e-6")
    t.loc[0, "upper_R"] = 3                                       # the table no longer matches the cut
    with pytest.raises(AssertionError, match="rebuilt from the cut"):
        vgs.add_stratum_columns(t, df, "ST", np.array([True]))
